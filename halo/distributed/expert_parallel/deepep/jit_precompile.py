"""DeepEP V2's JIT kernels compiled at load into DeepEP's own cache, by nvcc subprocesses running beside the load. DeepEP
builds a kernel inside the dispatch or combine that first launches it, holding the GIL, so step 1 otherwise compiles its
seven kernels one after another (3-5 s each on 8x B200). Each entry reproduces DeepEP's cache key and compile command
(``csrc/jit`` and ``csrc/kernels/elastic`` at the image's pinned commit); a key that differs from DeepEP's is only a
cache miss, and that kernel compiles in step 1 as before."""

from __future__ import annotations

import ctypes
import logging
import math
import os
import re
import shutil
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

import torch

from halo.distributed.expert_parallel.deepep.backends import deep_ep
from halo.distributed.expert_parallel.deepep.capacity import arena_capacity, ep_dispatch_capacity
from halo.distributed.expert_parallel.deepep.settings import (
    DEEPEP_COMBINE_GRAD_NUM_SMS,
    DEEPEP_COMBINE_NUM_SMS,
    DEEPEP_DISPATCH_NUM_SMS,
    DEEPEP_GPU_TIMEOUT_S,
    DEEPEP_NUM_QPS,
    DEEPEP_NUM_SMS,
    EP_MXFP8_BACKWARD_DISPATCH,
    EP_MXFP8_DISPATCH,
    EP_MXFP8_DISPATCH_MIN_TOKENS,
    EP_SYNC_FREE_BUDGETS,
    EP_SYNC_FREE_DISPATCH,
    EP_SYNC_FREE_TOKENS,
    EP_UNPADDED_DISPATCH,
)
from halo.fallbacks import record_fallback
from halo.kernels.lowp.blocked_mxfp8 import PACKED_SCALE_COLUMNS
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# DeepEP's variables that change its compile flags or outputs beyond what this module reproduces: set, nothing is
# precompiled. ``get_env`` reads a set-but-blank integer as garbage, so presence alone counts.
_UNREPRODUCED_ENV = (
    "EP_JIT_DEBUG",
    "EP_JIT_PTXAS_VERBOSE",
    "EP_JIT_WITH_LINEINFO",
    "EP_JIT_PTXAS_CHECK",
    "EP_JIT_DUMP_ASM",
    "EP_JIT_DUMP_PTX",
    "EP_JIT_DUMP_SASS",
    "EP_GIN_GDAKI_DEBUG",
)
_KERNEL_SOURCE = """
#include <deep_ep/impls/{name}.cuh>

using namespace deep_ep::elastic;

static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&{name}_impl<{args}>);
}}
"""
_INCLUDE = re.compile(rb'#\s*include\s*[<"][^>"]+[>"]')
# ``TokenLayout``'s TMA alignment and the mbarrier it reserves per token (``ptx.cuh``).
_TMA_ALIGN = 32
_MBARRIER_BYTES = 8
_NOTIFY_WARPS = 4
# A claim older than this is a crashed compile's, which no longer blocks the kernel.
_STALE_CLAIM_S = 600
_COMPILE_TIMEOUT_S = 600
# nvcc processes per rank: a node's ranks share the kernels through claims, so eight ranks run up to sixteen.
_WORKERS = 2
_MASK = (1 << 64) - 1

# The cache directory, start time and entry names of this process's precompile, until the first step's check reads them.
_planned: tuple[Path, float, frozenset[str]] | None = None


def deepep_hex_digest(data: bytes) -> str:
    """DeepEP's ``get_hex_digest``: two FNV-1a passes of different seeds, each finished by split-mix 64."""

    def fnv1a(seed: int) -> int:
        h = seed
        for byte in data:
            h = ((h ^ byte) * 0x100000001B3) & _MASK
        return h

    def split_mix(z: int) -> int:
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK
        return z ^ (z >> 31)

    return f"{split_mix(fnv1a(0xC6A4A7935BD1E995)):016x}{split_mix(fnv1a(0x9E3779B97F4A7C15)):016x}"


class _IncludeHasher:
    """DeepEP's ``IncludeParser``: a source's hash over the ``<deep_ep/...>`` headers it includes, recursively."""

    def __init__(self, include_dir: Path):
        self.include_dir = include_dir
        self._by_path: dict[Path, str] = {}

    def of_source(self, code: bytes, *, with_code: bool = False) -> str:
        parts = b"".join(self._of_header(self.include_dir / name).encode() + b"$" for name in _deep_ep_includes(code))
        if with_code:
            parts += b"#" + deepep_hex_digest(code).encode()
        return deepep_hex_digest(parts)

    def _of_header(self, path: Path) -> str:
        if path not in self._by_path:
            self._by_path[path] = self.of_source(path.read_bytes(), with_code=True)
        return self._by_path[path]


def _deep_ep_includes(code: bytes) -> list[str]:
    """The ``<deep_ep/...>`` headers ``code`` includes; raises on a form DeepEP's parser refuses."""
    names = []
    for match in _INCLUDE.finditer(code):
        text = match.group()
        if not (
            text.startswith(b"#include <") and text.endswith(b">") and text[10:11] != b" " and text[-2:-1] != b" "
        ):
            raise ValueError(f"DeepEP's include parser refuses {text!r}")
        name = text[10:-1].decode()
        if name.startswith("deep_ep"):
            names.append(name)
    return names


@dataclass(frozen=True)
class DeepEPCompiler:
    """DeepEP's ``NVCCCompiler`` as this process's DeepEP will build it: its cache, signature and flags."""

    cache_dir: Path
    nvcc: str
    signature: str
    flags: str
    include_dir: Path

    def entry(self, name: str, code: str) -> Path:
        """The cache directory DeepEP's ``Compiler::build`` looks ``code`` up in."""
        key = f"{name}$${self.signature}$${self.flags}$${code}".encode()
        return self.cache_dir / "cache" / f"kernel.{name}.{deepep_hex_digest(key)}"

    def compile(self, name: str, code: str) -> bool:
        """Build ``code`` into its cache entry as ``Compiler::build`` does (compiled in a temporary directory, renamed
        into place); False where the entry exists or another process holds its claim."""
        final = self.entry(name, code)
        if final.exists():
            return False
        tmp_root = self.cache_dir / "tmp"
        tmp_root.mkdir(parents=True, exist_ok=True)
        claim = tmp_root / f"halo-precompile.{final.name}"
        if not _take_claim(claim):
            return False
        work = tmp_root / f"halo-{os.getpid()}-{uuid.uuid4().hex}"
        try:
            work.mkdir()
            source, cubin = work / "kernel.cu", work / "kernel.cubin"
            _write_synced(source, code.encode())
            # DeepEP's command, run from its temporary directory so no file there shadows a system header.
            command = f"{self.nvcc} {source} -cubin -o {cubin} {self.flags}"
            done = subprocess.run(
                command, shell=True, cwd=tmp_root, capture_output=True, text=True, timeout=_COMPILE_TIMEOUT_S
            )
            if done.returncode != 0:
                raise RuntimeError(f"nvcc exited {done.returncode}: {(done.stdout + done.stderr)[-2000:]}")
            for path in (source, cubin, work):
                _fsync(path)
            final.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.rename(work, final)
            except OSError:
                # A peer or DeepEP itself renamed the same entry first; theirs is the same build.
                return False
            return True
        finally:
            shutil.rmtree(work, ignore_errors=True)
            claim.unlink(missing_ok=True)


def _take_claim(claim: Path) -> bool:
    """Create ``claim`` exclusively, after clearing one a crashed compile left; False where another holds it."""
    try:
        if time.time() - claim.stat().st_mtime > _STALE_CLAIM_S:
            claim.unlink(missing_ok=True)
    except FileNotFoundError:
        pass
    try:
        os.close(os.open(claim, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
    except FileExistsError:
        return False
    return True


def _write_synced(path: Path, data: bytes) -> None:
    with open(path, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())


def _fsync(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def resolve_deepep_compiler(arch: tuple[int, int]) -> DeepEPCompiler | None:
    """The compiler DeepEP builds on a GPU of compute capability ``arch``, None where its environment asks for flags or
    outputs this module does not reproduce."""
    if any(name in os.environ for name in _UNREPRODUCED_ENV):
        return None
    library = deep_ep()
    include_dir = Path(os.path.dirname(os.path.abspath(library.__file__))) / "include"
    cuda_home = Path(library.find_cuda_home())
    nvcc = os.environ.get("EP_JIT_NVCC_COMPILER") or str(cuda_home / "bin" / "nvcc")
    version = subprocess.run([nvcc, "--version"], capture_output=True, text=True, check=True).stdout
    major, minor = (int(part) for part in re.search(r"release (\d+)\.(\d+)", version).groups())
    family = major > 12 or minor >= 9
    # DeviceRuntime::get_arch: every SM10x but SM101 builds for the 100 family.
    sm = ("100f" if family else "100a") if arch[0] == 10 and arch[1] != 1 else f"{arch[0] * 10 + arch[1]}a"
    flags = (
        f"-std=c++{_deepep_int_env('EP_JIT_CPP_STANDARD', 20)} --diag-suppress=39,161,174,177,186,940,3012 "
        f"--ptxas-options=--register-usage-level=10 -I {library.find_nccl_root()}/include"
    )
    if topk_idx_bits := _deepep_int_env("EP_NUM_TOPK_IDX_BITS", 0):
        flags += f" -DEP_NUM_TOPK_IDX_BITS={topk_idx_bits}"
    flags += (
        f" -I{include_dir} --gpu-architecture=sm_{sm} "
        "--compiler-options=-fPIC,-O3,-fconcepts,-Wno-deprecated-declarations,-Wno-abi "
        "-O3 --expt-relaxed-constexpr --expt-extended-lambda"
    )
    cache_dir = os.environ.get("EP_JIT_CACHE_DIR") or os.path.join(os.environ.get("HOME", ""), ".deep_ep")
    return DeepEPCompiler(Path(cache_dir), nvcc, f"NVCC{major}.{minor}", flags, include_dir)


def _deepep_int_env(name: str, default: int) -> int:
    """DeepEP's ``get_env<int>``: the leading integer ``sscanf`` reads."""
    raw = os.environ.get(name)
    if raw is None:
        return default
    match = re.match(r"\s*[+-]?\d+", raw)
    if match is None:
        raise ValueError(f"{name}={raw!r} is no integer, which DeepEP reads as an undefined value")
    return int(match.group())


@dataclass(frozen=True)
class DeviceFacts:
    """What DeepEP's launch shapes read off the GPU: its SM count, opt-in shared memory per block and clock in Hz."""

    num_sms: int
    smem_bytes: int
    clock_hz: int


def read_device_facts(device: torch.device) -> DeviceFacts:
    """This process's GPU as DeepEP's ``DeviceRuntime`` reads it; the clock through the driver, as torch exposes none."""
    props = torch.cuda.get_device_properties(device)
    driver = ctypes.CDLL("libcuda.so.1")
    handle, rate = ctypes.c_int(), ctypes.c_int()
    # CU_DEVICE_ATTRIBUTE_CLOCK_RATE (13), in kHz as cudaDevAttrClockRate.
    if driver.cuDeviceGet(ctypes.byref(handle), device.index) or driver.cuDeviceGetAttribute(
        ctypes.byref(rate), 13, handle
    ):
        raise RuntimeError("the CUDA driver did not report the GPU's clock rate")
    return DeviceFacts(props.multi_processor_count, props.shared_memory_per_block_optin, rate.value * 1000)


def _token_bytes(hidden_bytes: int, sf_bytes: int, num_topk: int, *, metadata: bool, mbarrier: bool) -> int:
    """``TokenLayout::get_num_bytes``: one token's slot in shared memory and the buffer."""

    def align(n: int) -> int:
        return math.ceil(n / _TMA_ALIGN) * _TMA_ALIGN

    meta = num_topk * 8 + ((1 + num_topk) * 4 if metadata else 0)
    return align(hidden_bytes) + align(sf_bytes) + align(meta) + align(_MBARRIER_BYTES if mbarrier else 0)


@dataclass(frozen=True)
class WirePlan:
    """One dispatch group's kernel arguments as the elastic backend passes them within one NVLink domain."""

    num_ranks: int
    hidden: int
    wire_hidden: int
    num_experts: int
    num_topk: int
    # HALO_DEEPEP_NUM_QPS, 0 leaving each pass's count to DeepEP's model over the buffer's allocated QPs.
    num_qps: int
    num_allocated_qps: int
    timeout_cycles: int
    device: DeviceFacts
    dispatch_sms: int
    combine_sms: int
    combine_grad_sms: int
    dispatch_grad_sms: int

    def dispatch(
        self, rows: tuple[int, int], capacity: int, *, cpu_sync: bool, cached: bool, sms: int, deterministic: bool
    ) -> str:
        """``launch_dispatch``'s kernel for rows of ``(bytes, scale packs)``: a forward, or a handle's replay."""
        notify_warps = 0 if cached else _NOTIFY_WARPS
        notify_bytes = 0 if cached else math.ceil((self.num_ranks + self.num_experts) / 128) * 128 * 4
        token = _token_bytes(rows[0], rows[1] * 4, self.num_topk, metadata=True, mbarrier=True)
        warps = min((self.device.smem_bytes - notify_bytes) // token, 32 - notify_warps, math.ceil(512 / sms))
        return self._source(
            "dispatch",
            True,
            cpu_sync,
            cached or deterministic,
            sms,
            notify_warps,
            warps,
            self.num_ranks,
            rows[0],
            rows[1],
            capacity,
            self.num_experts,
            self.num_topk,
            1,
            self._qps(sms),
            self.timeout_cycles,
        )

    def dispatch_prologue(self, capacity: int) -> str:
        """``launch_dispatch_deterministic_prologue``'s kernel: a deterministic dispatch's slots, placed by prefix sums."""
        return self._source(
            "dispatch_deterministic_prologue",
            self.device.num_sms,
            8,
            self.num_ranks,
            capacity,
            self.num_experts,
            self.num_topk,
        )

    def dispatch_epilogue(self, rows: tuple[int, int], capacity: int, *, cached: bool) -> str:
        token = _token_bytes(rows[0], rows[1] * 4, self.num_topk, metadata=True, mbarrier=True)
        warps = min(self.device.smem_bytes // token, 32)
        return self._source(
            "dispatch_copy_epilogue",
            False,
            cached,
            self.device.num_sms,
            1,
            warps,
            1,
            self.num_ranks,
            rows[0],
            rows[1],
            capacity,
            self.num_experts,
            self.num_topk,
        )

    def combine(self, capacity: int, *, sms: int) -> str:
        token = _token_bytes(self.wire_hidden * 2, 0, self.num_topk, metadata=False, mbarrier=True)
        return self._source(
            "combine",
            True,
            False,
            True,
            sms,
            min(self.device.smem_bytes // token, 32),
            self.num_ranks,
            self.wire_hidden,
            capacity,
            self.num_experts,
            self.num_topk,
            self._qps(sms),
            self.timeout_cycles,
        )

    def combine_epilogue(self, capacity: int) -> str:
        token = _token_bytes(self.wire_hidden * 2, 0, 0, metadata=False, mbarrier=False)
        return self._source(
            "combine_reduce_epilogue",
            False,
            True,
            self.device.num_sms,
            min(self.device.smem_bytes // token, 32),
            1,
            self.num_ranks,
            self.wire_hidden,
            capacity,
            self.num_experts,
            self.num_topk,
        )

    def _qps(self, sms: int) -> int:
        """``ElasticBuffer.get_theoretical_num_qps`` on a hybrid-capable buffer, its default."""
        return self.num_qps or min(sms * 16 + 1, self.num_allocated_qps)

    def _source(self, name: str, *args: bool | int) -> str:
        text = ", ".join(str(a).lower() if isinstance(a, bool) else str(a) for a in args)
        return _KERNEL_SOURCE.format(name=name, args=text)


def plan_kernels(plan: WirePlan, tokens_per_rank: int, *, deterministic: bool = False) -> list[tuple[str, str]]:
    """``(name, generated source)`` of every kernel a forward and backward of ``tokens_per_rank`` tokens per rank may
    build: the sync-free dispatch where its budget admits the capacity, the host-synced dispatch at the arena it builds
    (an unchecked layer's, or every layer's past the budget), each in the row formats its gates allow, and with
    ``deterministic`` the forward dispatch's slot prologue. Sources lack DeepEP's include-hash line, which
    :func:`_with_include_hash` adds."""
    capacity = ep_dispatch_capacity(tokens_per_rank)
    bf16 = ((plan.hidden if EP_UNPADDED_DISPATCH else plan.wire_hidden) * 2, 0)
    mxfp8 = (plan.hidden, plan.hidden // PACKED_SCALE_COLUMNS)
    mxfp8_ok = (
        EP_MXFP8_DISPATCH and plan.hidden % PACKED_SCALE_COLUMNS == 0 and capacity >= EP_MXFP8_DISPATCH_MIN_TOKENS
    )
    budget = EP_SYNC_FREE_TOKENS if EP_SYNC_FREE_TOKENS is not None else max(EP_SYNC_FREE_BUDGETS)
    passes = [(capacity, False, bf16, bf16)] if EP_SYNC_FREE_DISPATCH and capacity <= budget else []
    arena = arena_capacity(capacity, spans_domains=False)
    passes.append((arena, True, bf16, bf16))
    if mxfp8_ok:
        passes.append((arena, True, mxfp8, mxfp8 if EP_MXFP8_BACKWARD_DISPATCH else bf16))
    kernels: dict[tuple[str, str], None] = {}
    for cap, cpu_sync, rows, grad_rows in passes:
        for name, code in (
            *([("dispatch_deterministic_prologue", plan.dispatch_prologue(cap))] if deterministic else []),
            (
                "dispatch",
                plan.dispatch(
                    rows, cap, cpu_sync=cpu_sync, cached=False, sms=plan.dispatch_sms, deterministic=deterministic
                ),
            ),
            ("dispatch_copy_epilogue", plan.dispatch_epilogue(rows, cap, cached=False)),
            ("combine", plan.combine(cap, sms=plan.combine_sms)),
            ("combine_reduce_epilogue", plan.combine_epilogue(cap)),
            ("combine", plan.combine(cap, sms=plan.dispatch_grad_sms)),
            (
                "dispatch",
                plan.dispatch(
                    grad_rows, cap, cpu_sync=False, cached=True, sms=plan.combine_grad_sms, deterministic=deterministic
                ),
            ),
            ("dispatch_copy_epilogue", plan.dispatch_epilogue(grad_rows, cap, cached=True)),
        ):
            kernels[(name, code)] = None
    return list(kernels)


def _with_include_hash(compiler: DeepEPCompiler, kernels: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """``LaunchRuntime::generate``: each source behind its runtime's include-hash line."""
    hasher = _IncludeHasher(compiler.include_dir)
    by_name = {name: hasher.of_source(code.encode()) for name, code in kernels}
    return [(name, f"// Includes' hash value: {by_name[name]}\n{code}") for name, code in kernels]


class _BufferShape:
    """The attributes ``ElasticBuffer.get_theoretical_num_sms`` reads off its buffer; a plain class, as DeepEP
    weak-references the buffer it is given, which a ``SimpleNamespace`` refuses."""

    def __init__(self, **attributes):
        self.__dict__.update(attributes)


def resolve_wire_plan(dispatcher, num_topk: int, device: DeviceFacts) -> WirePlan:
    """The arguments ``dispatcher``'s elastic backend passes DeepEP, as its ``ensure`` and its passes resolve them on a
    group within one NVLink domain; reads DeepEP's own SM model off a stand-in for the buffer it asks."""
    library = deep_ep()
    ranks = dispatcher.dispatch_group.size()
    stand_in = _BufferShape(
        num_ranks=ranks,
        num_scaleout_ranks=1,
        num_scaleup_ranks=ranks,
        num_rdma_ranks=1,
        num_nvlink_ranks=ranks,
        prefer_overlap_with_compute=True,
    )
    resolved = DEEPEP_NUM_SMS or library.ElasticBuffer.get_theoretical_num_sms(
        stand_in, dispatcher.num_experts, num_topk
    )

    def lone(requested: int) -> int:
        return resolved if DEEPEP_NUM_SMS or not requested else requested

    dispatch_sms = lone(DEEPEP_DISPATCH_NUM_SMS)
    return WirePlan(
        num_ranks=ranks,
        hidden=dispatcher.hidden_dim,
        wire_hidden=dispatcher.backend.wire_width,
        num_experts=dispatcher.num_experts,
        num_topk=num_topk,
        num_qps=DEEPEP_NUM_QPS,
        # ElasticBuffer's automatic allocation for its default hybrid mode.
        num_allocated_qps=65 if library.utils.envs.check_fast_rdma_atomic_support() else 129,
        timeout_cycles=DEEPEP_GPU_TIMEOUT_S * device.clock_hz,
        device=device,
        dispatch_sms=dispatch_sms,
        combine_sms=lone(DEEPEP_COMBINE_NUM_SMS),
        combine_grad_sms=lone(DEEPEP_COMBINE_GRAD_NUM_SMS),
        dispatch_grad_sms=resolved,
    )


def precompile_kernels(compiler: DeepEPCompiler, kernels: list[tuple[str, str]], workers: int) -> tuple[int, int]:
    """Compile ``kernels`` (sources with their include-hash line) on ``workers`` threads, each waiting on its nvcc with
    the GIL released → ``(built here, cached or built by a peer)``. A failed compile is an unexpected fallback: DeepEP's
    own then fails alike."""
    pending = list(kernels)
    lock = threading.Lock()
    counts = [0, 0]

    def work() -> None:
        while True:
            with lock:
                if not pending:
                    return
                name, code = pending.pop()
            try:
                built = compiler.compile(name, code)
            except Exception as error:
                record_fallback(
                    "deepep-precompile-failed",
                    "Precompiling DeepEP's %s kernel raised %s: %s; step 1 compiles it",
                    name,
                    type(error).__name__,
                    error,
                    expected=False,
                )
                built = False
            with lock:
                counts[0 if built else 1] += 1

    threads = [threading.Thread(target=work, daemon=True) for _ in range(workers)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return counts[0], counts[1]


def start_deepep_precompile(
    dispatcher, num_topk: int, tokens_per_rank: int, *, deterministic: bool
) -> threading.Thread | None:
    """Start compiling, on a daemon thread beside the load, the kernels ``dispatcher``'s forwards and backwards of
    ``tokens_per_rank`` tokens per rank build, deterministic ones under ``deterministic``. Rank-local and collective-free: it writes DeepEP's node-local cache alone
    and touches no buffer, stream or random state. Where DeepEP's build cannot be reproduced it logs why instead."""
    if dispatcher.spans_domains or tokens_per_rank <= 0:
        record_fallback(
            "deepep-precompile-off:shape",
            "DeepEP's kernels compile in step 1: %s",
            "its group spans NVLink domains" if dispatcher.spans_domains else "the run declares no tokens per forward",
            expected=True,
        )
        return None
    device = torch.device("cuda", torch.cuda.current_device())

    def run() -> None:
        try:
            precompile()
        except Exception as error:
            record_fallback(
                "deepep-precompile-error",
                "DeepEP's load-time precompile raised %s: %s; step 1 compiles what it did not build",
                type(error).__name__,
                error,
                expected=False,
            )

    def precompile() -> None:
        start = time.perf_counter()
        compiler = resolve_deepep_compiler(torch.cuda.get_device_capability(device))
        if compiler is None:
            record_fallback(
                "deepep-precompile-off:env",
                "DeepEP's kernels compile in step 1: an EP_JIT_* debug or dump variable changes its build",
                expected=True,
            )
            return
        with torch.cuda.device(device):
            plan = resolve_wire_plan(dispatcher, num_topk, read_device_facts(device))
        kernels = _with_include_hash(compiler, plan_kernels(plan, tokens_per_rank, deterministic=deterministic))
        global _planned
        _planned = (compiler.cache_dir / "cache", time.time(), frozenset(compiler.entry(*k).name for k in kernels))
        built, cached = precompile_kernels(compiler, kernels, _WORKERS)
        if is_global_main_process():
            logger.info(
                f"DeepEP precompile at {tokens_per_rank} tokens/rank: {len(kernels)} kernels, {built} built by this "
                f"rank, {cached} cached or built by a peer, in {time.perf_counter() - start:.1f} s ({compiler.cache_dir})"
            )

    thread = threading.Thread(target=run, name="deepep-precompile", daemon=True)
    thread.start()
    return thread


def report_unplanned_deepep_kernels() -> None:
    """Once, after the first optimizer step: an unexpected fallback naming each kernel DeepEP compiled since the
    precompile started that it had not planned, where its key or shape model has drifted from this DeepEP. The
    barrier kernel, built at teardown, is not planned. Rank-local."""
    global _planned
    planned, _planned = _planned, None
    if planned is None:
        return
    cache, since, names = planned
    if not cache.is_dir():
        return
    missed = sorted(
        entry.name
        for entry in cache.iterdir()
        if entry.name not in names and not entry.name.startswith("kernel.barrier.") and entry.stat().st_mtime >= since
    )
    if missed:
        record_fallback(
            "deepep-precompile-missed",
            "DeepEP compiled %d kernel(s) in the first step that its load-time precompile had not planned (%s); "
            "they compiled in the step as without it",
            len(missed),
            ", ".join(missed),
            expected=False,
        )
