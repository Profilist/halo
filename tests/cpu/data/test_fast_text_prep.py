#!/usr/bin/env python
"""The raw-text bake on gigatoken (``HALO_FAST_TEXT_PREP``) gives the multi-process HF path's rows bit for bit, with the
same column types, on Nemotron's, gpt-oss's, Gemma 4's and Qwen3's tokenizers: tokenized, unpacked and truncated, and
packed by each strategy at any worker count, over null, empty and blank texts, special-token strings and unicode. A
tokenizer gigatoken cannot load, one whose ids differ, and an encoder that raises fall back to the HF path."""

from __future__ import annotations

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from datasets import load_dataset

from halo import fallbacks
from halo.data.preprocessed import fast_text, preparation
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.preparation import preprocess_dataset
from halo.data.preprocessed.prepare_dataset_tool import PrepareDatasetArguments, load_input_dataset
from halo.data.preprocessed.tokenization import tokenize_dataset
from tests.common.models import GEMMA4_26B_A4B, GPT_OSS_20B, NEMOTRON_3_5_LIGHTNING, QWEN3_0_6B
from tests.common.tokenizers import load_cached_tokenizer

TOKENIZERS = (NEMOTRON_3_5_LIGHTNING, GPT_OSS_20B, GEMMA4_26B_A4B, QWEN3_0_6B)
_WORDS = ("the", "Halo", "naïve", "café", "日本語", "🚀", "\n", "  ", "\t", "x" * 40, "1,234.5", "<tag>", "é")


def _texts(tokenizer, rows: int, seed: int = 0) -> list[str | None]:
    """Raw documents with the cases a corpus holds: nulls, empty and blank texts, a special token's string alone and
    inside text, and unicode in composed and decomposed forms."""
    rng = np.random.default_rng(seed)
    specials = [token for token in tokenizer.all_special_tokens if isinstance(token, str)][:4]
    texts = []
    for row in range(rows):
        kind = row % 11
        if kind == 3:
            texts.append(None)
        elif kind == 5:
            texts.append("")
        elif kind == 7:
            texts.append(" \n ")
        elif kind == 9 and specials:
            texts.append(f"before {specials[row % len(specials)]} after")
        elif kind == 10 and specials:
            texts.append(specials[row % len(specials)])
        else:
            texts.append(" ".join(rng.choice(_WORDS, size=int(rng.integers(1, 60)))))
    return texts


def _config(name: str, **overrides) -> PreprocessingConfig:
    values = {"model_name_or_path": name, "mode": "text", "text_field": "text", "max_length": 64, "num_proc": 1}
    return PreprocessingConfig(**{**values, **overrides})


def _parquet(tmp_path, texts) -> str:
    path = str(tmp_path / "corpus.parquet")
    pq.write_table(pa.table({"text": pa.array(texts, type=pa.string()), "id": pa.array(range(len(texts)))}), path)
    return path


def _both(monkeypatch, run):
    """``run()`` on the gigatoken path and on the HF path, with what each returned."""
    fast = run()
    monkeypatch.setattr(fast_text, "FAST_TEXT_PREP", False)
    monkeypatch.setattr(preparation, "FAST_TEXT_PREP", False)
    try:
        slow = run()
    finally:
        monkeypatch.setattr(fast_text, "FAST_TEXT_PREP", True)
        monkeypatch.setattr(preparation, "FAST_TEXT_PREP", True)
    return fast, slow


def _same(fast, slow, columns) -> None:
    assert len(fast) == len(slow)
    for column in columns:
        assert fast.features[column] == slow.features[column], column
        assert fast[column] == slow[column], column


@pytest.mark.parametrize("name", TOKENIZERS)
@pytest.mark.parametrize("rows", [1, 999, 1001])
def test_tokenized_rows_match_the_hf_path(monkeypatch, tmp_path, name, rows):
    tokenizer = load_cached_tokenizer(name)
    path = _parquet(tmp_path, _texts(tokenizer, rows))
    split = load_input_dataset(PrepareDatasetArguments(input=path, output=str(tmp_path / "out")))["train"]
    for overrides in ({"pack_sequences": True}, {"pack_sequences": False, "max_length": 8}, {"append_eos": False}):
        config = _config(name, **overrides)
        fast, slow = _both(monkeypatch, lambda config=config: tokenize_dataset(split, tokenizer, config))
        _same(fast, slow, ("input_ids", "attention_mask"))


@pytest.mark.parametrize("name", [NEMOTRON_3_5_LIGHTNING, QWEN3_0_6B])
@pytest.mark.parametrize("strategy", ["bfd", "bfd_split", "wrapped"])
@pytest.mark.parametrize("num_proc", [1, 3, 16])
def test_packed_bake_matches_the_hf_path(monkeypatch, tmp_path, name, strategy, num_proc):
    tokenizer = load_cached_tokenizer(name)
    rows = 12345 if num_proc == 16 else 2500
    split = load_input_dataset(PrepareDatasetArguments(input=_parquet(tmp_path, _texts(tokenizer, rows)), output="-"))
    config = _config(name, pack_sequences=True, packing_strategy=strategy, num_proc=num_proc)
    fast, slow = _both(monkeypatch, lambda: preprocess_dataset(split, tokenizer, config)["train"])
    _same(fast, slow, [column for column in slow.column_names if column != "attention_mask"])


def test_a_held_out_split_tokenizes_its_own_rows(monkeypatch, tmp_path):
    """``--test_size`` splits the in-memory file through an index mapping: each split encodes its rows, not the file's."""
    tokenizer = load_cached_tokenizer(QWEN3_0_6B)
    path = _parquet(tmp_path, _texts(tokenizer, 400))
    splits = load_input_dataset(PrepareDatasetArguments(input=path, output="-", test_size=0.25))
    config = _config(QWEN3_0_6B, pack_sequences=True)
    for split in ("train", "test"):
        fast, slow = _both(monkeypatch, lambda split=split: tokenize_dataset(splits[split], tokenizer, config))
        _same(fast, slow, ("input_ids", "attention_mask"))


def test_the_in_memory_read_lays_the_file_out_as_load_dataset(tmp_path):
    path = _parquet(tmp_path, ["a", None, "b"])
    in_memory = load_input_dataset(PrepareDatasetArguments(input=path, output="-"))["train"]
    assert fast_text.find_in_memory_parquet(path) == path
    reference = load_dataset("parquet", data_files=path)["train"]
    assert in_memory.features == reference.features and in_memory.to_dict() == reference.to_dict()


def test_a_file_with_nested_columns_keeps_the_load_dataset_read(tmp_path):
    """A chat or image file's list and struct columns take ``load_dataset``'s read, whose features they need."""
    path = str(tmp_path / "chat.parquet")
    messages = pa.array(
        [[{"role": "user", "content": "hi"}]],
        type=pa.list_(pa.struct([("role", pa.string()), ("content", pa.string())])),
    )
    pq.write_table(pa.table({"messages": messages}), path)
    assert fast_text.find_in_memory_parquet(path) is None


def _shifted(rows):
    """``rows`` (gigatoken's ``(offsets, ids)``) with its first id moved, as a tokenizer encoded differently would be."""

    def shifted(*args):
        offsets, ids = rows(*args)
        ids = ids.astype(np.int64)
        ids[0] += 1
        return offsets, ids

    return shifted


def _raise(*_args):
    raise RuntimeError("an encoder that fails")


# Each failure, what it patches, and the fallback kind it reports with its verdict.
FAILURES = {
    "unloadable": (
        "_encoder",
        lambda _tokenizer: fast_text._Decline("a slow tokenizer, which gigatoken cannot load", expected=True),
        "fast-text-prep-gate",
        True,
    ),
    "different_ids_on_the_probes": ("_rows", _shifted(fast_text._rows), "fast-text-prep-ids", False),
    "different_ids_on_the_rows": ("_encode", _shifted(fast_text._encode), "fast-text-prep-ids", False),
    "raising": ("_encoder", _raise, "fast-text-prep-ids", False),
}


@pytest.mark.parametrize("failure", list(FAILURES))
def test_the_hf_path_stands_behind_a_tokenizer_gigatoken_gets_wrong(monkeypatch, tmp_path, failure):
    tokenizer = load_cached_tokenizer(QWEN3_0_6B)
    split = load_input_dataset(PrepareDatasetArguments(input=_parquet(tmp_path, _texts(tokenizer, 50)), output="-"))
    config = _config(QWEN3_0_6B, pack_sequences=True)
    reference = _both(monkeypatch, lambda: tokenize_dataset(split["train"], tokenizer, config))[1]
    attribute, patched, kind, expected = FAILURES[failure]
    monkeypatch.setattr(fast_text, attribute, patched)
    monkeypatch.setattr(fallbacks, "_tallies", {})
    monkeypatch.setattr(fallbacks, "STRICT", False)
    assert fast_text.try_fast_tokenize_text(split["train"], tokenizer, config, "train") is None
    rows = tokenize_dataset(split["train"], tokenizer, config)
    taken = fallbacks.taken_fallbacks()
    assert list(taken) == [kind] and taken[kind].expected is expected and taken[kind].count == 2
    assert "multi-process HF path" in taken[kind].reason
    _same(rows, reference, ("input_ids", "attention_mask"))


def test_a_strict_run_raises_on_ids_that_differ(monkeypatch, tmp_path):
    tokenizer = load_cached_tokenizer(QWEN3_0_6B)
    split = load_input_dataset(PrepareDatasetArguments(input=_parquet(tmp_path, _texts(tokenizer, 50)), output="-"))
    monkeypatch.setattr(fast_text, "_encode", _shifted(fast_text._encode))
    monkeypatch.setattr(fallbacks, "_tallies", {})
    monkeypatch.setattr(fallbacks, "STRICT", True)
    with pytest.raises(fallbacks.FallbackError, match="fast-text-prep-ids"):
        fast_text.try_fast_tokenize_text(split["train"], tokenizer, _config(QWEN3_0_6B), "train")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
