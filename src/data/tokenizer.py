"""Custom V=16,384 Byte-Level BPE tokenizer builder and loader (M01).

Refs: ADR-002, docs/04_STAGE1_ARCHITECTURE_SPEC.md §1.1, [P15].
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from pathlib import Path

from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

VOCAB_SIZE: int = 16_384
SPECIAL_TOKENS: tuple[str, ...] = ("<|pad|>", "<|bos|>", "<|eos|>")
PAD_TOKEN_ID: int = 0
BOS_TOKEN_ID: int = 1
EOS_TOKEN_ID: int = 2

# Llama-3/Qwen-style Byte-Level BPE regex with two explicit Stage 1 invariants:
#   1. \p{N}{1,3}: splits numbers strictly into 1-3 digit chunks for arithmetic alignment.
#   2. {2,}|\t+: preserves exact multi-space (2/4/6/8) and tab indentation runs for Python/YAML
#      and Engram whitespace-preserving canonicalization (ADR-018), while keeping single-space
#      prose words (" the") as single tokens.
PRETOKENIZE_REGEX: str = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"| {2,}|\t+"
    r"|[^\r\n\p{L}\p{N}]?\p{L}+"
    r"|\p{N}{1,3}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+"
)


def build_tokenizer_skeleton() -> Tokenizer:
    """Create an untrained Byte-Level BPE tokenizer with locked regex and decoder."""
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(PRETOKENIZE_REGEX), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tok.decoder = decoders.ByteLevel()
    return tok


def train_bpe_tokenizer(
    text_iterator: Iterator[str],
    *,
    vocab_size: int = VOCAB_SIZE,
    min_frequency: int = 2,
    show_progress: bool = False,
) -> Tokenizer:
    """Train the Stage 1 Byte-Level BPE tokenizer on an iterator of UTF-8 documents."""
    tok = build_tokenizer_skeleton()
    initial_alphabet = pre_tokenizers.ByteLevel.alphabet()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=list(SPECIAL_TOKENS),
        initial_alphabet=initial_alphabet,
        show_progress=show_progress,
    )
    tok.train_from_iterator(text_iterator, trainer=trainer)
    _assert_locked_contract(tok, expected_vocab_size=vocab_size)
    return tok


def train_bpe_tokenizer_from_files(
    files: list[str],
    *,
    vocab_size: int = VOCAB_SIZE,
    min_frequency: int = 2,
    show_progress: bool = False,
) -> Tokenizer:
    """Train the Stage 1 Byte-Level BPE tokenizer from local UTF-8 text file(s)."""
    tok = build_tokenizer_skeleton()
    initial_alphabet = pre_tokenizers.ByteLevel.alphabet()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=list(SPECIAL_TOKENS),
        initial_alphabet=initial_alphabet,
        show_progress=show_progress,
    )
    tok.train(files=files, trainer=trainer)
    _assert_locked_contract(tok, expected_vocab_size=vocab_size)
    return tok


def _assert_locked_contract(tok: Tokenizer, *, expected_vocab_size: int = VOCAB_SIZE) -> None:
    actual_size = tok.get_vocab_size()
    if actual_size != expected_vocab_size:
        raise ValueError(f"Expected vocab_size={expected_vocab_size}, got {actual_size}")
    for expected_id, token in enumerate(SPECIAL_TOKENS):
        actual_id = tok.token_to_id(token)
        if actual_id != expected_id:
            raise ValueError(
                f"Special token {token!r} expected id={expected_id}, got {actual_id}"
            )


def load_tokenizer(path: str | Path) -> Tokenizer:
    """Load and validate a frozen tokenizer.json artifact."""
    p = Path(path)
    tok = Tokenizer.from_file(str(p))
    _assert_locked_contract(tok, expected_vocab_size=VOCAB_SIZE)
    return tok


def sha256_file(path: str | Path) -> str:
    """Return hex SHA-256 digest of a file."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def bytes_per_token(tok: Tokenizer, text: str) -> float:
    """Compute UTF-8 byte fertility (bytes / token) for a sample string."""
    ids = tok.encode(text).ids
    if not ids:
        return 0.0
    return len(text.encode("utf-8")) / len(ids)
