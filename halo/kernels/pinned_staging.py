"""Small host tables staged to the GPU through reusable pinned buffers, so a launch's argument table neither allocates
pinned memory nor waits on a pageable copy each call; and small device results read back through pinned memory, so the
copy queues on the stream and its reader waits for it alone."""

from __future__ import annotations

from collections.abc import Sequence

import torch

# Buffers per (dtype, rows, column capacity) to start; a slot is rewritten only once the copy out of it has finished.
_PINNED_RING_SLOTS = 16

_pinned_rings: dict[tuple[torch.dtype, int, int], tuple[list[tuple[torch.Tensor, torch.cuda.Event | None]], int]] = {}


def stage_to_device(rows: Sequence[Sequence[int | float]], dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """Copy a small 2D host table to ``device`` asynchronously through a reusable pinned-memory ring."""
    if device.type != "cuda":
        return torch.tensor(rows, dtype=dtype, device=device)
    nrows, ncols = len(rows), len(rows[0])
    cap = 1 << (max(ncols, 1) - 1).bit_length()
    key = (dtype, nrows, cap)
    entry = _pinned_rings.get(key)
    if entry is None:
        slots = [(torch.empty((nrows, cap), dtype=dtype, pin_memory=True), None) for _ in range(_PINNED_RING_SLOTS)]
        cursor = 0
    else:
        slots, cursor = entry
    buf, event = slots[cursor]
    if event is not None and not event.query():
        # Its copy still queued (a stream behind its collectives, as FSDP's reduce-scatter runs): a slot more in its
        # place, not a host wait on that stream, so a ring grows once to the most copies a stream holds queued.
        buf = torch.empty((nrows, cap), dtype=dtype, pin_memory=True)
        slots.insert(cursor, (buf, None))
    # A contiguous prefix, so the copy reads pinned memory: a strided slice goes through a pageable temporary.
    view = buf.view(-1)[: nrows * ncols].view(nrows, ncols)
    view.copy_(torch.tensor(rows, dtype=dtype))
    out = view.to(device, non_blocking=True)
    done = torch.cuda.Event()
    done.record(torch.cuda.current_stream(device))
    slots[cursor] = (buf, done)
    _pinned_rings[key] = (slots, (cursor + 1) % len(slots))
    return out


class PendingRead:
    """``values`` copied to host memory on the current stream without a wait; :meth:`read` waits for that copy alone.
    ``inputs``, tensors another stream allocated that the queued work reads, are recorded on this one, so their memory
    is not handed out under it however early they are dropped."""

    def __init__(self, values: torch.Tensor, inputs: tuple = ()):
        for tensor in inputs:
            if tensor.is_cuda:
                tensor.record_stream(torch.cuda.current_stream(tensor.device))
        # Non-blocking to the CPU lands in pinned memory, so the copy queues on the stream.
        self._host = values.detach().to("cpu", non_blocking=True)
        self._landed = None
        if values.is_cuda:
            self._landed = torch.cuda.Event()
            self._landed.record()

    def read(self) -> list[float] | float:
        if self._landed is not None:
            self._landed.synchronize()
        return self._host.tolist()
