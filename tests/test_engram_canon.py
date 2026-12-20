"""CPU unit tests for whitespace-preserving Engram canonicalization (M01)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.data.engram_canon import (
    build_engram_canon_table,
    canonicalize_text,
    generate_engram_canon_audit,
)
from src.data.tokenizer import SPECIAL_TOKENS, VOCAB_SIZE, load_tokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
TOKENIZER_PATH = REPO_ROOT / "artifacts" / "tokenizer" / "tokenizer.json"


@pytest.fixture(scope="module")
def tokenizer():
    assert TOKENIZER_PATH.exists(), f"Missing frozen tokenizer artifact: {TOKENIZER_PATH}"
    return load_tokenizer(TOKENIZER_PATH)


@pytest.mark.cpu
def test_canon_table_shape_dtype_and_determinism(tokenizer) -> None:
    table_a, diag_a = build_engram_canon_table(tokenizer)
    table_b, diag_b = build_engram_canon_table(tokenizer)

    assert table_a.shape == (VOCAB_SIZE,)
    assert table_a.dtype == np.int32
    assert np.array_equal(table_a, table_b)
    assert diag_a["unique_canon_ids"] == diag_b["unique_canon_ids"]
    assert 0 < int(diag_a["unique_canon_ids"]) < VOCAB_SIZE
    assert int(table_a.min()) == 0
    assert int(table_a.max()) == int(diag_a["unique_canon_ids"]) - 1


@pytest.mark.cpu
def test_special_tokens_isolated(tokenizer) -> None:
    table, _ = build_engram_canon_table(tokenizer)
    special_cids = [int(table[i]) for i in range(len(SPECIAL_TOKENS))]
    assert len(set(special_cids)) == len(SPECIAL_TOKENS)
    regular_cids = set(table[len(SPECIAL_TOKENS) :].tolist())
    for cid in special_cids:
        assert cid not in regular_cids


@pytest.mark.cpu
def test_canonicalize_preserves_leading_ws_and_collapses_non_leading() -> None:
    # Leading whitespace MUST stay distinct.
    assert canonicalize_text("  foo") != canonicalize_text("    foo")
    assert canonicalize_text("    foo") != canonicalize_text("        foo")
    assert canonicalize_text("    foo") != canonicalize_text("\tfoo")
    assert canonicalize_text("  ") != canonicalize_text("    ")
    assert canonicalize_text("    ") != canonicalize_text("\t")

    # Case folding + NFKC apply cleanly while preserving leading indent.
    assert canonicalize_text("    Hello") == canonicalize_text("    hello")
    assert canonicalize_text("ﬁle") == canonicalize_text("file")

    # Non-leading whitespace runs collapse to a single ASCII space.
    assert canonicalize_text("foo   bar") == canonicalize_text("foo bar")
    assert canonicalize_text("    foo\t  bar") == canonicalize_text("    foo bar")
    assert canonicalize_text("foo  ") == canonicalize_text("foo ")


@pytest.mark.cpu
def test_leading_indents_distinct_in_real_vocab(tokenizer) -> None:
    table, _ = build_engram_canon_table(tokenizer)
    indents = ["  ", "    ", "      ", "        ", "\t", "\t\t"]
    sigs = [tuple(int(table[i]) for i in tokenizer.encode(s).ids) for s in indents]
    assert len(set(sigs)) == len(indents), f"Indent collision detected: {sigs}"


@pytest.mark.cpu
def test_invalid_utf8_byte_tokens_never_collide(tokenizer) -> None:
    table, diag = build_engram_canon_table(tokenizer)
    invalid = diag["invalid_utf8_tokens"]
    assert isinstance(invalid, list)
    invalid_ids = [int(entry["id"]) for entry in invalid]
    # Each distinct invalid UTF-8 raw byte sequence must map to its own unique canon ID.
    cids = [int(table[tid]) for tid in invalid_ids]
    assert len(set(cids)) == len(invalid_ids)


@pytest.mark.cpu
def test_audit_report_schema(tokenizer) -> None:
    report = generate_engram_canon_audit(tokenizer)
    assert report["vocab_size"] == VOCAB_SIZE
    assert 0 < int(report["unique_canon_ids"]) < VOCAB_SIZE
    assert 0.0 < float(report["compression_ratio"]) < 1.0
    assert report["leading_indent_audit"]["all_distinct_zero_collapse"] is True
    assert "case_collision_count" in report
    assert "case_collision_rate" in report
    assert "code_symbol_collision_audit" in report
    assert "invalid_utf8_byte_tokens_count" in report
