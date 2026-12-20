"""CPU unit tests for the frozen V=16,384 Byte-Level BPE tokenizer (M01)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from src.data.tokenizer import (
    BOS_TOKEN_ID,
    EOS_TOKEN_ID,
    PAD_TOKEN_ID,
    SPECIAL_TOKENS,
    VOCAB_SIZE,
    bytes_per_token,
    load_tokenizer,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
TOKENIZER_PATH = REPO_ROOT / "artifacts" / "tokenizer" / "tokenizer.json"

ROUNDTRIP_SAMPLES: tuple[str, ...] = (
    "Hello, world! This is a simple English sentence with punctuation: (a, b; c) — done.",
    "123456789 + 987654321 = 1111111110",
    "def foo(x):\n    if x > 0:\n        return x * 2\n",
    "def bar(x):\n  if x > 0:\n    return x\n      pass\n",
    "grep -rn --include='*.py' 'foo_bar' src/ | head -n 20",
    "\tindented_with_tab = True\r\n\t\tdouble_tab = False\r\nline3\n",
    "Unicode check: café, naïve, α+β=γ, 日本語, 🚀🔥✨, ０１２３",
    "",
    "   ",
    "    ",
    "\n\n\n",
    "trailing spaces   \n",
    "a" * 512,
)


@pytest.fixture(scope="module")
def tokenizer():
    assert TOKENIZER_PATH.exists(), f"Missing frozen tokenizer artifact: {TOKENIZER_PATH}"
    return load_tokenizer(TOKENIZER_PATH)


@pytest.mark.cpu
def test_vocab_size_and_special_tokens(tokenizer) -> None:
    assert tokenizer.get_vocab_size() == VOCAB_SIZE == 16_384
    assert tokenizer.token_to_id("<|pad|>") == PAD_TOKEN_ID == 0
    assert tokenizer.token_to_id("<|bos|>") == BOS_TOKEN_ID == 1
    assert tokenizer.token_to_id("<|eos|>") == EOS_TOKEN_ID == 2
    for idx, tok in enumerate(SPECIAL_TOKENS):
        assert tokenizer.id_to_token(idx) == tok


@pytest.mark.cpu
@pytest.mark.parametrize("text", ROUNDTRIP_SAMPLES)
def test_lossless_roundtrip(tokenizer, text: str) -> None:
    encoded = tokenizer.encode(text)
    decoded = tokenizer.decode(encoded.ids, skip_special_tokens=False)
    assert decoded == text


@pytest.mark.cpu
def test_digit_chunking_max_three_digits(tokenizer) -> None:
    for number in ("123456789", "987654321", "1111111110", "314159265358979"):
        enc = tokenizer.encode(number)
        assert "".join(enc.tokens) == number
        for tok in enc.tokens:
            if re.fullmatch(r"\d+", tok):
                assert 1 <= len(tok) <= 3, f"Digit chunk exceeded 3 digits: {tok!r}"
        assert len(enc.tokens) >= (len(number) + 2) // 3


@pytest.mark.cpu
def test_python_multispace_indent_preserved(tokenizer) -> None:
    # Standalone 4-space indent MUST NOT be shredded into 4 single-space tokens ('Ġ').
    indent4 = tokenizer.encode("    ")
    assert len(indent4.tokens) < 4
    assert all(t != "Ġ" for t in indent4.tokens)

    code = "def foo(x):\n    if x > 0:\n        return x * 2\n"
    enc = tokenizer.encode(code)
    assert "ĠĠ" in enc.tokens
    # Confirm 4-space and 8-space indents use multi-space tokens, not bare 'Ġ' runs.
    assert "Ġ" not in enc.tokens[: enc.tokens.index("if")]


@pytest.mark.cpu
def test_bytes_per_token_sanity(tokenizer) -> None:
    en = (
        "The transformer architecture relies on self-attention mechanisms to model "
        "long-range dependencies across sequences of tokens without recurrence."
    )
    py = "def foo(x):\n    if x > 0:\n        return x * 2\n"
    sh = "grep -rn --include='*.py' 'foo_bar' src/ | head -n 20"

    bpt_en = bytes_per_token(tokenizer, en)
    bpt_py = bytes_per_token(tokenizer, py)
    bpt_sh = bytes_per_token(tokenizer, sh)

    assert bpt_en > 3.0
    assert bpt_py > 1.5
    assert bpt_sh > 1.5
