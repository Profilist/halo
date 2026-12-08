"""FSDP2's reduce-scatter copy-in (``fsdp::chunk_cat``) as one Triton pass: each gradient's dim-0 chunks, one per rank,
zero-padded and cast into the rank's row of the flat reduce-scatter input, as ``torch._chunk_cat`` lays them out.
Torch's kernel moves those bytes at about a third of the bandwidth; casting a gradient up is exact."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.kernels.pinned_staging import stage_to_device

_BLOCK = 4096
# The table's binary search covers this many tensors (2^10), more than any FSDP2 group holds; a larger list takes
# torch's kernel.
_LOG2_TABLE = 10
# Elements per 16-byte access of a bf16 source: where every offset is a multiple, the accesses vectorize.
_ALIGNMENT = 8


@triton.jit(do_not_specialize=["num_tensors"])
def _chunk_cat_kernel(
    base_ptr,
    out_ptr,
    table_ptr,
    num_tensors,
    row_width,
    LOG2_TABLE: tl.constexpr,
    ALIGNED: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    # The table's rows: each tensor's first program, source offset from the base, numel, chunk, row offset.
    tensor = 0
    for level in tl.static_range(LOG2_TABLE):
        probe = tensor + (1 << (LOG2_TABLE - 1 - level))
        tensor = tl.where(tl.load(table_ptr + probe, mask=probe < num_tensors, other=pid + 1) <= pid, probe, tensor)
    first = tl.load(table_ptr + tensor)
    source = tl.load(table_ptr + num_tensors + tensor)
    numel = tl.load(table_ptr + 2 * num_tensors + tensor)
    chunk = tl.load(table_ptr + 3 * num_tensors + tensor)
    destination = tl.load(table_ptr + 4 * num_tensors + tensor)
    if ALIGNED:
        source = tl.multiple_of(source, 8)
        numel = tl.multiple_of(numel, 8)
        chunk = tl.multiple_of(chunk, 8)
        destination = tl.multiple_of(destination, 8)
    rank = tl.program_id(1).to(tl.int64)
    offsets = (pid - first).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    taken = rank * chunk + offsets
    live = offsets < chunk
    # Each byte is read and written once, so neither stays in L2 at the cost of the backward's working set.
    values = tl.load(base_ptr + source + taken, mask=live & (taken < numel), other=0, eviction_policy="evict_first")
    tl.store(
        out_ptr + rank * row_width + destination + offsets,
        values.to(out_ptr.dtype.element_ty),
        mask=live,
        eviction_policy="evict_first",
    )


def chunk_cat_into(tensors: list[torch.Tensor], num_chunks: int, out: torch.Tensor) -> bool:
    """``torch._chunk_cat(tensors, 0, num_chunks, out=out)`` in one pass, the same values; whether it ran, False where
    the tensors are not contiguous and of one dtype with at least one dim, ``out`` not their contiguous
    ``[num_chunks, row]`` layout, or the list longer than the table."""
    if not 0 < len(tensors) <= 1 << _LOG2_TABLE:
        return False
    base = tensors[0]
    if not (
        out.is_contiguous()
        and out.dim() == 2
        and out.size(0) == num_chunks
        and all(t.dtype == base.dtype and t.is_contiguous() and t.dim() > 0 and t.numel() > 0 for t in tensors)
    ):
        return False
    itemsize = base.element_size()
    firsts, sources, numels, chunks, destinations = [], [], [], [], []
    programs = row = 0
    for t in tensors:
        chunk = -(-t.size(0) // num_chunks) * (t.numel() // t.size(0))
        firsts.append(programs)
        sources.append((t.data_ptr() - base.data_ptr()) // itemsize)
        numels.append(t.numel())
        chunks.append(chunk)
        destinations.append(row)
        programs += triton.cdiv(chunk, _BLOCK)
        row += chunk
    if row != out.size(1):
        return False
    # Through a reused pinned ring: a fresh pinned table per call (~33 a step) costs a pinned allocation each.
    table = stage_to_device([firsts, sources, numels, chunks, destinations], torch.int64, out.device)
    aligned = all(v % _ALIGNMENT == 0 for v in (*sources, *numels, *chunks))
    _chunk_cat_kernel[(programs, num_chunks)](
        base,
        out,
        table,
        len(tensors),
        row,
        LOG2_TABLE=_LOG2_TABLE,
        ALIGNED=aligned,
        BLOCK=_BLOCK,
    )
    return True
