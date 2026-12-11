"""Single-process raw-text tokenization for the offline bake on gigatoken's Rust encoder, its ids checked against the HF
tokenizer's before they are used, and the in-memory read of a local Parquet file it can encode straight from disk."""

from __future__ import annotations

import dataclasses
import os
import weakref
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from datasets import Dataset, DatasetDict

from halo.data.pipeline.coordinated_map import logged_operation
from halo.data.pipeline.rejected_rows import report_rejected_rows
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.sources.paths import parse_dataset_source
from halo.env import env_flag
from halo.fallbacks import FallbackError, record_fallback
from halo.model_loading.tokenizer_backend import equivalence_probes

try:
    import gigatoken
except ImportError:
    gigatoken = None

# Raw-text bakes tokenize on gigatoken in one process and pack in memory where their ids match the HF tokenizer's; 0
# keeps the multi-process map and pack.
FAST_TEXT_PREP = env_flag("HALO_FAST_TEXT_PREP", True)
# Largest text a bake holds in memory: a local Parquet file read whole, or a split's text column encoded at once.
_IN_MEMORY_BYTES = 8 << 30
# Rows of the split itself whose gigatoken ids are checked against the HF tokenizer's, from each end.
_CHECKED_ROWS = 256
# Beyond the HF backend's probe set: text that tokenizers normalize, split or drop differently.
_EDGE_PROBES = (
    "",
    " ",
    "\n\n\t  \r\n",
    "ﬁne Å vs Å, Ⅻ, ① and ＡＢＣ",
    "​‍﻿zero-width",
    "  leading and trailing  ",
    "été \U0001f468‍\U0001f469‍\U0001f467",
    "a" * 3000,
)
_INT32_MAX = 2**31 - 1

_parquet_sources: weakref.WeakKeyDictionary[Dataset, str] = weakref.WeakKeyDictionary()


@dataclasses.dataclass(frozen=True)
class _Decline:
    """Why the gigatoken path is not taken: ``expected`` where a gate declines what it does not cover (a tokenizer it
    cannot load, a column it cannot hold), not where it covers the case and its ids differ or it fails."""

    reason: str
    expected: bool

    def __str__(self) -> str:
        return self.reason


def _is_flat(schema: pa.Schema) -> bool:
    """Every column a string, integer, float or bool: the tables whose in-memory read matches ``load_dataset``'s."""
    return all(
        pa.types.is_string(field.type)
        or pa.types.is_large_string(field.type)
        or pa.types.is_integer(field.type)
        or pa.types.is_floating(field.type)
        or pa.types.is_boolean(field.type)
        for field in schema
    )


def find_in_memory_parquet(source: str) -> str | None:
    """The path of ``source`` where it is a local Parquet file of flat columns small enough to read whole, else None:
    a raw-text corpus's layout, so a chat or image file keeps ``load_dataset``'s read."""
    if not FAST_TEXT_PREP:
        return None
    source_type, _bucket, key = parse_dataset_source(source)
    if source_type != "local" or not key.endswith(".parquet") or not os.path.isfile(key):
        return None
    if os.path.getsize(key) > _IN_MEMORY_BYTES // 4:
        return None
    try:
        flat = _is_flat(pq.read_schema(key))
    except Exception:  # noqa: BLE001 - an unreadable file gets load_dataset's error
        return None
    return key if flat else None


def load_local_parquet_in_memory(path: str) -> DatasetDict:
    """``path`` read whole into a one-split ``DatasetDict``, as ``load_dataset("parquet")`` lays it out (its features
    from the file's HF metadata), with no Arrow cache written; the split remembers its file, which
    :func:`try_fast_tokenize_text` then encodes straight from disk."""
    dataset = Dataset(pq.read_table(path))
    _parquet_sources[dataset] = path
    return DatasetDict({"train": dataset})


def _fall_back(split_name: str, decline: _Decline) -> None:
    """Report ``decline``: an expected gate under ``fast-text-prep-gate``, a check that failed or an error under
    ``fast-text-prep-ids`` (unexpected, raising under ``HALO_FALLBACK_STRICT``)."""
    kind = "fast-text-prep-gate" if decline.expected else "fast-text-prep-ids"
    record_fallback(
        kind, "tokenizing '%s' on the multi-process HF path: %s", split_name, decline, expected=decline.expected
    )


def _encoder(tokenizer: Any) -> Any:
    """gigatoken's encoder of ``tokenizer``'s serialized fast tokenizer, or the :class:`_Decline` where there is none."""
    if gigatoken is None:
        return _Decline("gigatoken is not installed", expected=True)
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is None:
        return _Decline("a slow tokenizer, which gigatoken cannot load", expected=True)
    try:
        return gigatoken.Tokenizer.from_json(backend.to_str())
    except Exception as error:  # noqa: BLE001 - a tokenizer gigatoken does not cover
        return _Decline(f"gigatoken cannot load it ({type(error).__name__}: {error})", expected=True)


def _rows(encoded: Any) -> tuple[np.ndarray, np.ndarray]:
    """``(offsets, ids)`` of gigatoken's ragged batch."""
    return np.asarray(encoded.layout.offsets.data, dtype=np.int64), np.asarray(encoded.layout.content.data)


def _differs(tokenizer: Any, texts: list[str], offsets: np.ndarray, ids: np.ndarray) -> _Decline | None:
    """The first of ``texts`` whose ids differ from the HF tokenizer's (``add_special_tokens=False``, untruncated, as
    the text row map encodes), quoted, or None."""
    expected = tokenizer(texts, add_special_tokens=False, truncation=False)["input_ids"]
    for index, (text, want) in enumerate(zip(texts, expected, strict=True)):
        got = ids[offsets[index] : offsets[index + 1]].tolist()
        if got != list(want):
            return _Decline(
                f"its ids differ from the HF tokenizer's on {text[:60]!r}: {got[:8]} against {list(want)[:8]}",
                expected=False,
            )
    return None


def _token_lists(
    offsets: np.ndarray, ids: np.ndarray, kept: np.ndarray, *, eos_id: int | None, cap: int | None
) -> pa.ChunkedArray:
    """The rows ``kept`` selects, each cut to ``cap`` ids and closed by ``eos_id`` where given, as ``list<int32>``
    chunks of at most 2^31 - 1 ids each, the type the HF path's map writes ``input_ids`` in."""
    lengths = np.diff(offsets)
    starts, taken = offsets[:-1][kept], lengths[kept]
    if cap is not None:
        taken = np.minimum(taken, cap)
    closing = int(eos_id is not None)
    out_offsets = np.zeros(len(taken) + 1, dtype=np.int64)
    np.cumsum(taken + closing, out=out_offsets[1:])
    values = np.empty(int(out_offsets[-1]), dtype=np.int32)
    if kept.all() and np.array_equal(taken, lengths):
        body = np.ones(len(values), dtype=bool)
        body[out_offsets[1:] - 1] = not closing
        values[body] = ids
    else:
        for row, (start, count) in enumerate(zip(starts.tolist(), taken.tolist(), strict=True)):
            values[out_offsets[row] : out_offsets[row] + count] = ids[start : start + count]
    if closing:
        values[out_offsets[1:] - 1] = eos_id
    chunks, row = [], 0
    while row < len(taken):
        end = int(np.searchsorted(out_offsets, out_offsets[row] + _INT32_MAX, side="right")) - 1
        end = min(max(end, row + 1), len(taken))
        row_offsets = (out_offsets[row : end + 1] - out_offsets[row]).astype(np.int32)
        chunk_values = values[out_offsets[row] : out_offsets[end]]
        chunks.append(pa.ListArray.from_arrays(pa.array(row_offsets), pa.array(chunk_values)))
        row = end
    return pa.chunked_array(chunks, type=pa.list_(pa.int32()))


def _encode(encoder: Any, dataset: Dataset, column: pa.ChunkedArray, text_field: str) -> tuple[np.ndarray, np.ndarray]:
    """``(offsets, ids)`` of every row of ``column``: straight from the split's Parquet file where it is one read whole
    (gigatoken encodes a null row as an empty document there), else from the column's strings."""
    source = _parquet_sources.get(dataset)
    if source is not None and os.path.isfile(source):
        return _rows(encoder.encode_files(gigatoken.ParquetFileSource([source], column=text_field)))
    return _rows(encoder.encode_batch(column.fill_null("").to_pylist()))


def _verified_ids(tokenizer: Any, dataset: Dataset, column: pa.ChunkedArray, text_field: str) -> Any:
    """``(offsets, ids)`` of every row on gigatoken where its ids equal the HF tokenizer's on the probe set and on the
    split's first and last :data:`_CHECKED_ROWS` rows, else the :class:`_Decline` that says why they cannot be used."""
    encoder = _encoder(tokenizer)
    if isinstance(encoder, _Decline):
        return encoder
    probes = list(dict.fromkeys([*equivalence_probes(tokenizer), *_EDGE_PROBES]))
    if reason := _differs(tokenizer, probes, *_rows(encoder.encode_batch(probes))):
        return reason
    offsets, ids = _encode(encoder, dataset, column, text_field)
    if len(offsets) != len(column) + 1:
        return _Decline(f"gigatoken encoded {len(offsets) - 1} rows of {len(column)}", expected=False)
    ends = range(max(len(column) - _CHECKED_ROWS, 0), len(column))
    checked = sorted({*range(min(_CHECKED_ROWS, len(column))), *ends})
    counts = np.diff(offsets)[checked]
    check_offsets = np.zeros(len(checked) + 1, dtype=np.int64)
    np.cumsum(counts, out=check_offsets[1:])
    check_ids = np.concatenate([ids[offsets[row] : offsets[row + 1]] for row in checked])
    texts = column.take(pa.array(checked)).fill_null("").to_pylist()
    return _differs(tokenizer, texts, check_offsets, check_ids) or (offsets, ids)


def try_fast_tokenize_text(
    dataset: Dataset, tokenizer: Any, config: PreprocessingConfig, split_name: str
) -> Dataset | None:
    """``tokenize_dataset``'s rows (``input_ids`` and ``attention_mask``) for a raw-text split, encoded in one process
    on gigatoken; None where the HF path must run instead: the knob off, a mode with labels, a text column it cannot
    hold, a tokenizer gigatoken cannot load, ids that differ from the HF tokenizer's on the probe set or on the split's
    first and last rows, any failure, or a split with no row to keep, whose error the HF path raises. Each fallback is
    reported through ``record_fallback``, a gate as expected, differing ids or a failure as unexpected; nothing here
    raises but that report under ``HALO_FALLBACK_STRICT``."""
    if not FAST_TEXT_PREP or config.mode != "text" or config.train_on_completions_only or len(dataset) == 0:
        return None
    if config.text_field not in dataset.column_names:
        return None
    try:
        column = dataset.with_format("arrow", columns=[config.text_field])[:].column(config.text_field)
        if not (pa.types.is_string(column.type) or pa.types.is_large_string(column.type)):
            _fall_back(split_name, _Decline(f"its text column is {column.type}, not strings", expected=True))
            return None
        if column.nbytes > _IN_MEMORY_BYTES:
            decline = _Decline(f"its text column holds {column.nbytes} bytes, past the in-memory limit", expected=True)
            _fall_back(split_name, decline)
            return None
        # Logged as the HF path logs its map, so a reader of those lines (the kit's stage clock) times it alike.
        with logged_operation(f"map operation (tokenizing {split_name})"):
            verified = _verified_ids(tokenizer, dataset, column, config.text_field)
            if isinstance(verified, _Decline):
                _fall_back(
                    split_name,
                    _Decline(f"gigatoken on {tokenizer.name_or_path}: {verified}", expected=verified.expected),
                )
                return None
            offsets, ids = verified
            eos_id = tokenizer.eos_token_id if config.append_eos else None
            # As the text row map: a null or empty text is rejected; any other keeps its ids, or the EOS alone where it
            # encodes to none, and is rejected only where it would hold no id at all.
            non_empty = pc.fill_null(pc.greater(pc.binary_length(column), 0), False).combine_chunks()
            kept = non_empty.to_numpy(zero_copy_only=False) & ((np.diff(offsets) > 0) | (eos_id is not None))
            if not kept.any():
                return None
            # A packed bake leaves the overflow to its strategy; an unpacked one keeps the last slot for the EOS.
            cap = None if config.pack_sequences else config.max_length - (eos_id is not None)
            input_ids = _token_lists(offsets, ids, kept, eos_id=eos_id, cap=cap)
            masks = [pa.array(np.ones(len(chunk.values), dtype=np.int8)) for chunk in input_ids.chunks]
            attention_mask = pa.chunked_array(
                [
                    pa.ListArray.from_arrays(chunk.offsets, mask)
                    for chunk, mask in zip(input_ids.chunks, masks, strict=True)
                ]
            )
    except FallbackError:
        raise
    except Exception as error:  # noqa: BLE001 - the HF path stands behind every failure of this one
        _fall_back(split_name, _Decline(f"the gigatoken path raised {type(error).__name__}: {error}", expected=False))
        return None
    report_rejected_rows(len(dataset), int(kept.sum()), f"tokenization of '{split_name}'")
    return Dataset(pa.table({"input_ids": input_ids, "attention_mask": attention_mask}))
