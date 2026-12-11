#!/usr/bin/env python
"""The load-time DeepEP precompile writes the cache entries DeepEP's own build looks up: its key (name, compiler
signature and flags, generated source) hashes to the directory DeepEP names, the planned sources are the kernels a
run's forwards and backwards build (read off a B200 cache DeepEP filled at Lightning's ep8 shapes), each compiles with
DeepEP's command into a renamed temporary directory, and the first step names any kernel DeepEP compiled unplanned."""

from __future__ import annotations

import importlib.util
import os
import re
import stat
import time
from pathlib import Path

import pytest

from halo import fallbacks
from halo.distributed.expert_parallel.deepep import jit_precompile as jp

# The image's NVCCCompiler on a B200, and a combine DeepEP built at 1,024 tokens per rank into the directory named.
SIGNATURE = "NVCC13.2"
FLAGS = (
    "-std=c++20 --diag-suppress=39,161,174,177,186,940,3012 --ptxas-options=--register-usage-level=10 "
    "-I /usr/local/lib/python3.12/dist-packages/nvidia/nccl/include -I/usr/local/lib/python3.12/dist-packages/deep_ep/"
    "include --gpu-architecture=sm_100f --compiler-options=-fPIC,-O3,-fconcepts,-Wno-deprecated-declarations,-Wno-abi "
    "-O3 --expt-relaxed-constexpr --expt-extended-lambda"
)
COMBINE_SOURCE = (
    "// Includes' hash value: 0681672863a838b58841e3c69b6ca06d\n\n#include <deep_ep/impls/combine.cuh>\n\n"
    "using namespace deep_ep::elastic;\n\nstatic void __instantiate_kernel() {\n"
    "    auto ptr = reinterpret_cast<void*>(&combine_impl<true, false, true, 64, 32, 8, 2816, 1024, 128, 6, 129, "
    "196500000000>);\n}\n"
)
COMBINE_ENTRY = "kernel.combine.0b73d812836a257bd133b1c6d95d8d17"
# Each runtime's include hash over the image's DeepEP headers.
INCLUDE_HASHES = {
    "combine": "0681672863a838b58841e3c69b6ca06d",
    "combine_reduce_epilogue": "8eaccf52c5e572711976fff892ad32d6",
    "dispatch": "34c0e00e84eb49b8c984e4fee7442ac3",
    "dispatch_copy_epilogue": "0350368f69b63f955447a38300bffda1",
}
B200 = jp.DeviceFacts(num_sms=148, smem_bytes=232448, clock_hz=1_965_000_000)
LIGHTNING_EP8 = jp.WirePlan(
    num_ranks=8,
    hidden=2688,
    wire_hidden=2816,
    num_experts=128,
    num_topk=6,
    num_qps=0,
    num_allocated_qps=129,
    timeout_cycles=100 * B200.clock_hz,
    device=B200,
    dispatch_sms=64,
    combine_sms=64,
    combine_grad_sms=64,
    dispatch_grad_sms=26,
)
# The template arguments of every kernel DeepEP built for a cold launch at 1,024 tokens per rank (sync-free) and at
# 4096x11 (45,056 tokens per rank: MXFP8 rows, host-synced at the 67,584-token arena).
BUILT_AT_1024 = {
    ("dispatch", "true, false, false, 64, 4, 8, 8, 5376, 0, 1024, 128, 6, 1, 129, 196500000000"),
    ("dispatch_copy_epilogue", "false, false, 148, 1, 32, 1, 8, 5376, 0, 1024, 128, 6"),
    ("combine", "true, false, true, 64, 32, 8, 2816, 1024, 128, 6, 129, 196500000000"),
    ("combine_reduce_epilogue", "false, true, 148, 32, 1, 8, 2816, 1024, 128, 6"),
    ("combine", "true, false, true, 26, 32, 8, 2816, 1024, 128, 6, 129, 196500000000"),
    ("dispatch", "true, false, true, 64, 0, 8, 8, 5376, 0, 1024, 128, 6, 1, 129, 196500000000"),
    ("dispatch_copy_epilogue", "false, true, 148, 1, 32, 1, 8, 5376, 0, 1024, 128, 6"),
}
BUILT_AT_45056 = {
    ("dispatch", "true, true, false, 64, 4, 8, 8, 2688, 21, 67584, 128, 6, 1, 129, 196500000000"),
    ("dispatch_copy_epilogue", "false, false, 148, 1, 32, 1, 8, 2688, 21, 67584, 128, 6"),
    ("combine", "true, false, true, 64, 32, 8, 2816, 67584, 128, 6, 129, 196500000000"),
    ("combine_reduce_epilogue", "false, true, 148, 32, 1, 8, 2816, 67584, 128, 6"),
    ("combine", "true, false, true, 26, 32, 8, 2816, 67584, 128, 6, 129, 196500000000"),
    ("dispatch", "true, false, true, 64, 0, 8, 8, 2688, 21, 67584, 128, 6, 1, 129, 196500000000"),
    ("dispatch_copy_epilogue", "false, true, 148, 1, 32, 1, 8, 2688, 21, 67584, 128, 6"),
}
# A stand-in for nvcc that records its arguments and working directory, and writes the cubin it is asked for.
FAKE_NVCC = """#!/bin/sh
printf '%s\\n' "$PWD" "$@" > "$(dirname "$0")/argv"
while [ "$1" != "-o" ]; do shift; done
printf cubin > "$2"
"""


def _template_args(kernels: list[tuple[str, str]]) -> set[tuple[str, str]]:
    return {(name, re.search(r"_impl<(.*)>", code).group(1)) for name, code in kernels}


def _compiler(tmp_path: Path, nvcc: str = "nvcc") -> jp.DeepEPCompiler:
    return jp.DeepEPCompiler(tmp_path / "jit", nvcc, SIGNATURE, FLAGS, tmp_path / "include")


@pytest.mark.cpu
def test_a_kernel_hashes_to_the_entry_deepep_built_it_in(tmp_path):
    entry = _compiler(tmp_path).entry("combine", COMBINE_SOURCE)
    assert entry == tmp_path / "jit" / "cache" / COMBINE_ENTRY


@pytest.mark.cpu
@pytest.mark.parametrize(
    ("tokens", "built"), [(1024, BUILT_AT_1024), (45056, BUILT_AT_45056)], ids=["sync_free_1024", "mxfp8_45056"]
)
def test_the_plan_holds_every_kernel_a_cold_launch_built(tokens, built):
    planned = _template_args(jp.plan_kernels(LIGHTNING_EP8, tokens))
    assert built <= planned, sorted(built - planned)


@pytest.mark.cpu
def test_a_sync_free_shape_also_plans_the_host_synced_arena():
    """A layer the recompute plan leaves unchecked dispatches host-synced at the arena (1,536 tokens at 1,024)."""
    planned = _template_args(jp.plan_kernels(LIGHTNING_EP8, 1024))
    assert ("dispatch", "true, true, false, 64, 4, 8, 8, 5376, 0, 1536, 128, 6, 1, 129, 196500000000") in planned
    assert len(planned) == 14


@pytest.mark.cpu
def test_the_include_hashes_match_the_images_deepep():
    spec = importlib.util.find_spec("deep_ep")
    if spec is None:
        pytest.skip("deep_ep is not installed")
    hasher = jp._IncludeHasher(Path(spec.submodule_search_locations[0]) / "include")
    for name, digest in INCLUDE_HASHES.items():
        assert hasher.of_source(f"\n#include <deep_ep/impls/{name}.cuh>\n".encode()) == digest, name


@pytest.mark.cpu
def test_a_compile_runs_deepeps_command_and_renames_its_entry_into_place(tmp_path):
    nvcc = tmp_path / "bin" / "nvcc"
    nvcc.parent.mkdir()
    nvcc.write_text(FAKE_NVCC)
    nvcc.chmod(nvcc.stat().st_mode | stat.S_IEXEC)
    compiler = _compiler(tmp_path, str(nvcc))

    assert compiler.compile("combine", COMBINE_SOURCE)
    entry = compiler.entry("combine", COMBINE_SOURCE)
    assert (entry / "kernel.cu").read_text() == COMBINE_SOURCE
    assert (entry / "kernel.cubin").read_text() == "cubin"
    cwd, source, cubin_flag, out_flag, cubin, *flags = (nvcc.parent / "argv").read_text().splitlines()
    tmp_root = tmp_path / "jit" / "tmp"
    assert Path(cwd) == tmp_root
    assert (Path(source).name, cubin_flag, out_flag, Path(cubin).name) == ("kernel.cu", "-cubin", "-o", "kernel.cubin")
    assert Path(source).parent.parent == tmp_root
    assert flags == FLAGS.split()
    # Nothing is left behind: the work directory was renamed, the claim released.
    assert os.listdir(tmp_root) == []
    # A second compile finds the entry.
    assert not compiler.compile("combine", COMBINE_SOURCE)


@pytest.mark.cpu
def test_a_held_claim_skips_the_kernel_and_a_stale_one_does_not(tmp_path):
    nvcc = tmp_path / "nvcc"
    nvcc.write_text(FAKE_NVCC)
    nvcc.chmod(nvcc.stat().st_mode | stat.S_IEXEC)
    compiler = _compiler(tmp_path, str(nvcc))
    entry = compiler.entry("combine", COMBINE_SOURCE)
    claim = tmp_path / "jit" / "tmp" / f"halo-precompile.{entry.name}"
    claim.parent.mkdir(parents=True)
    claim.touch()
    assert not compiler.compile("combine", COMBINE_SOURCE)
    assert not entry.exists()
    old = time.time() - 2 * jp._STALE_CLAIM_S
    os.utime(claim, (old, old))
    assert compiler.compile("combine", COMBINE_SOURCE)
    assert entry.is_dir()


@pytest.mark.cpu
def test_a_failed_nvcc_leaves_no_entry(tmp_path):
    nvcc = tmp_path / "nvcc"
    nvcc.write_text("#!/bin/sh\necho 'error: no' >&2\nexit 2\n")
    nvcc.chmod(nvcc.stat().st_mode | stat.S_IEXEC)
    compiler = _compiler(tmp_path, str(nvcc))
    with pytest.raises(RuntimeError, match="nvcc exited 2"):
        compiler.compile("combine", COMBINE_SOURCE)
    assert not compiler.entry("combine", COMBINE_SOURCE).exists()
    assert os.listdir(tmp_path / "jit" / "tmp") == []


@pytest.mark.cpu
@pytest.mark.parametrize("name", jp._UNREPRODUCED_ENV)
def test_a_deepep_debug_variable_turns_the_precompile_off(monkeypatch, name):
    monkeypatch.setenv(name, "0")
    assert jp.resolve_deepep_compiler((10, 0)) is None


@pytest.mark.cpu
def test_integer_variables_read_as_deepeps_sscanf_does(monkeypatch):
    monkeypatch.setenv("EP_JIT_CPP_STANDARD", " 17abc")
    assert jp._deepep_int_env("EP_JIT_CPP_STANDARD", 20) == 17
    monkeypatch.delenv("EP_JIT_CPP_STANDARD")
    assert jp._deepep_int_env("EP_JIT_CPP_STANDARD", 20) == 20
    monkeypatch.setenv("EP_JIT_CPP_STANDARD", "")
    with pytest.raises(ValueError, match="no integer"):
        jp._deepep_int_env("EP_JIT_CPP_STANDARD", 20)


@pytest.mark.cpu
def test_the_first_step_names_a_kernel_deepep_compiled_unplanned(tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    for name in (
        "kernel.combine.planned",
        "kernel.dispatch.unplanned",
        "kernel.barrier.teardown",
        "kernel.combine.old",
    ):
        (cache / name).mkdir(parents=True)
    old = time.time() - 3600
    os.utime(cache / "kernel.combine.old", (old, old))
    monkeypatch.setattr(jp, "_planned", (cache, time.time() - 60, frozenset({"kernel.combine.planned"})))
    monkeypatch.setattr(fallbacks, "_tallies", {})
    monkeypatch.setattr(fallbacks, "STRICT", False)
    jp.report_unplanned_deepep_kernels()
    tally = fallbacks._tallies["deepep-precompile-missed"]
    assert not tally.expected
    assert "kernel.dispatch.unplanned" in tally.reason
    for name in ("kernel.barrier.teardown", "kernel.combine.old", "kernel.combine.planned"):
        assert name not in tally.reason
    # Once: the check reads the plan and drops it.
    assert jp._planned is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
