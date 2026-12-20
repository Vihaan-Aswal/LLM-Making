"""Whitespace-preserving Engram canonicalization table builder and audit (M01).

Maps every token ID in [0..V-1] to a static int32 canonical ID implementing [P02] Eq. 1
with the ADR-018 whitespace-preserving amendment:
  - Special tokens (0..2) keep distinct, non-colliding canonical IDs.
  - Regular Byte-Level tokens decode raw bytes strictly as UTF-8:
      * Valid UTF-8: NFKC + lower(), preserve leading whitespace verbatim (so Python
        2/4/6/8-space and tab indents stay distinct), collapse non-leading whitespace
        runs to a single ASCII space.
      * Invalid UTF-8 partial-byte fragments: keyed by exact raw bytes so unrelated
        byte fragments never collide with each other or with U+FFFD text tokens.

Refs: [P02] Eq. 1, ADR-006, ADR-018, docs/04_STAGE1_ARCHITECTURE_SPEC.md §4.1.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from src.data.tokenizer import SPECIAL_TOKENS, VOCAB_SIZE

_LEADING_WS_RE = re.compile(r"^\s+")
_INTERNAL_WS_RE = re.compile(r"\s+")

_CODE_KEYWORDS: tuple[str, ...] = (
    "def",
    "class",
    "return",
    "if",
    "elif",
    "else",
    "for",
    "while",
    "import",
    "from",
    "try",
    "except",
    "with",
    "as",
    "True",
    "False",
    "None",
    "and",
    "or",
    "not",
    "grep",
    "head",
    "awk",
    "sed",
    "cat",
    "echo",
)

_CODE_SYMBOLS: tuple[str, ...] = (
    "(",
    ")",
    "[",
    "]",
    "{",
    "}",
    ":",
    ";",
    "=",
    "==",
    "!=",
    "<",
    ">",
    "<=",
    ">=",
    "+",
    "-",
    "*",
    "/",
    "|",
    "&&",
    "->",
    "=>",
    "--",
)


def _byte_level_decoder() -> dict[str, int]:
    """Build exact inverse GPT-2 / Llama ByteLevel char -> byte (0..255) map."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs, strict=True)}


_BYTE_DECODER: dict[str, int] = _byte_level_decoder()


def token_to_raw_bytes(tok_str: str) -> bytes:
    """Decode a Byte-Level BPE vocab string back to its exact underlying raw bytes."""
    return bytes(_BYTE_DECODER[ch] for ch in tok_str)


def canonicalize_text(text: str) -> str:
    """Apply NFKC + lowercase, preserving leading whitespace and collapsing non-leading runs."""
    norm = unicodedata.normalize("NFKC", text).lower()
    m = _LEADING_WS_RE.match(norm)
    leading = m.group(0) if m else ""
    rest = norm[len(leading) :]
    if not rest:
        return leading
    collapsed_rest = _INTERNAL_WS_RE.sub(" ", rest)
    return leading + collapsed_rest


def build_engram_canon_table(
    tokenizer: Tokenizer,
) -> tuple[np.ndarray, dict[str, object]]:
    """Build static int32 canon_id[0..V-1] mapping and structured diagnostics."""
    vocab_size = tokenizer.get_vocab_size()
    special_set = set(SPECIAL_TOKENS)
    canon_ids = np.empty(vocab_size, dtype=np.int32)

    key_to_cid: dict[tuple[str, str | bytes], int] = {}
    groups: dict[int, list[dict[str, object]]] = defaultdict(list)
    invalid_utf8_tokens: list[dict[str, object]] = []
    next_cid = 0

    for tid in range(vocab_size):
        tok_str = tokenizer.id_to_token(tid)
        if tok_str is None:
            raise ValueError(f"Missing vocab token at id={tid}")

        if tid < len(SPECIAL_TOKENS) and tok_str in special_set:
            key: tuple[str, str | bytes] = ("special", tok_str)
            kind = "special"
            decoded_repr = tok_str
        else:
            raw = token_to_raw_bytes(tok_str)
            try:
                text = raw.decode("utf-8", errors="strict")
                canon = canonicalize_text(text)
                key = ("text", canon)
                kind = "text"
                decoded_repr = text
            except UnicodeDecodeError:
                key = ("bytes", raw)
                kind = "invalid_utf8_bytes"
                decoded_repr = raw.hex()
                invalid_utf8_tokens.append(
                    {"id": tid, "token": tok_str, "bytes_hex": raw.hex()}
                )

        if key not in key_to_cid:
            key_to_cid[key] = next_cid
            next_cid += 1
        cid = key_to_cid[key]
        canon_ids[tid] = cid
        groups[cid].append(
            {
                "id": tid,
                "token": tok_str,
                "decoded": decoded_repr,
                "kind": kind,
                "canon_key": key[1].hex() if isinstance(key[1], bytes) else key[1],
            }
        )

    diagnostics = {
        "vocab_size": vocab_size,
        "unique_canon_ids": next_cid,
        "groups": groups,
        "invalid_utf8_tokens": invalid_utf8_tokens,
    }
    return canon_ids, diagnostics


def _audit_leading_indents(
    tokenizer: Tokenizer, canon_ids: np.ndarray
) -> dict[str, object]:
    """Verify distinct leading-indent strings map to distinct canonical ID sequences."""
    probes = {
        "space_2": "  ",
        "space_4": "    ",
        "space_6": "      ",
        "space_8": "        ",
        "tab_1": "\t",
        "tab_2": "\t\t",
    }
    results: dict[str, dict[str, object]] = {}
    signatures: dict[str, tuple[int, ...]] = {}
    for label, text in probes.items():
        enc = tokenizer.encode(text)
        cids = tuple(int(canon_ids[i]) for i in enc.ids)
        signatures[label] = cids
        results[label] = {
            "raw_repr": repr(text),
            "tokens": enc.tokens,
            "token_ids": enc.ids,
            "canon_ids": list(cids),
            "single_token": len(enc.ids) == 1,
        }

    collisions: list[list[str]] = []
    labels = list(signatures.keys())
    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            if signatures[labels[i]] == signatures[labels[j]]:
                collisions.append([labels[i], labels[j]])

    # Also check indented code lines ("  x", "    x", "      x", "        x", "\tx").
    line_sigs: dict[str, tuple[int, ...]] = {}
    for label, text in probes.items():
        enc = tokenizer.encode(text + "x")
        line_sigs[label] = tuple(int(canon_ids[i]) for i in enc.ids)
    line_collisions: list[list[str]] = []
    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            if line_sigs[labels[i]] == line_sigs[labels[j]]:
                line_collisions.append([labels[i], labels[j]])

    return {
        "probes": results,
        "distinct_indent_token_collisions": collisions,
        "distinct_indented_line_collisions": line_collisions,
        "all_distinct_zero_collapse": len(collisions) == 0 and len(line_collisions) == 0,
    }


def _audit_code_symbols(
    tokenizer: Tokenizer,
    canon_ids: np.ndarray,
    groups: dict[int, list[dict[str, object]]],
) -> dict[str, object]:
    """Check Python/Bash keywords and operators for unintended canonical collisions."""
    keyword_entries: dict[str, object] = {}
    kw_by_cid: dict[tuple[int, ...], list[str]] = defaultdict(list)
    for kw in _CODE_KEYWORDS:
        enc = tokenizer.encode(kw)
        sig = tuple(int(canon_ids[i]) for i in enc.ids)
        kw_by_cid[sig].append(kw)
        collision_members = []
        if len(enc.ids) == 1:
            cid = int(canon_ids[enc.ids[0]])
            collision_members = [m["decoded"] for m in groups[cid]]
        keyword_entries[kw] = {
            "tokens": enc.tokens,
            "canon_ids": list(sig),
            "collision_group_members": collision_members,
        }

    kw_cross_collisions = [kws for kws in kw_by_cid.values() if len(kws) > 1]

    symbol_entries: dict[str, object] = {}
    sym_by_cid: dict[tuple[int, ...], list[str]] = defaultdict(list)
    for sym in _CODE_SYMBOLS:
        enc = tokenizer.encode(sym)
        sig = tuple(int(canon_ids[i]) for i in enc.ids)
        sym_by_cid[sig].append(sym)
        collision_members = []
        if len(enc.ids) == 1:
            cid = int(canon_ids[enc.ids[0]])
            collision_members = [m["decoded"] for m in groups[cid]]
        symbol_entries[sym] = {
            "tokens": enc.tokens,
            "canon_ids": list(sig),
            "collision_group_members": collision_members,
        }

    sym_cross_collisions = [syms for syms in sym_by_cid.values() if len(syms) > 1]

    return {
        "keyword_cross_collisions": kw_cross_collisions,
        "symbol_cross_collisions": sym_cross_collisions,
        "keywords_sampled": len(_CODE_KEYWORDS),
        "symbols_sampled": len(_CODE_SYMBOLS),
        "keywords": keyword_entries,
        "symbols": symbol_entries,
    }


def generate_engram_canon_audit(
    tokenizer: Tokenizer,
    out_path: str | Path | None = None,
) -> dict[str, object]:
    """Run full Engram canonicalization audit and optionally write JSON report."""
    canon_ids, diag = build_engram_canon_table(tokenizer)
    vocab_size = int(diag["vocab_size"])
    unique_canon_ids = int(diag["unique_canon_ids"])
    groups: dict[int, list[dict[str, object]]] = diag["groups"]  # type: ignore[assignment]
    invalid_utf8_tokens: list[dict[str, object]] = diag["invalid_utf8_tokens"]  # type: ignore[assignment]

    collision_groups = [
        {"canon_id": cid, "canon_key": members[0]["canon_key"], "members": members}
        for cid, members in groups.items()
        if len(members) > 1
    ]
    collision_groups.sort(key=lambda g: (-len(g["members"]), int(g["canon_id"])))

    # Count tokens merged into an already-occupied canonical ID (vocab_size - unique_canon_ids)
    # and distinguish pure case-folding collisions (where lower() alone explains the merge).
    merged_token_count = vocab_size - unique_canon_ids
    case_collision_count = 0
    for grp in collision_groups:
        lower_variants = {str(m["decoded"]).lower() for m in grp["members"]}
        raw_variants = {str(m["decoded"]) for m in grp["members"]}
        if len(lower_variants) < len(raw_variants):
            case_collision_count += len(raw_variants) - len(lower_variants)

    top_15_examples = [
        {
            "canon_id": grp["canon_id"],
            "canon_key": grp["canon_key"],
            "size": len(grp["members"]),
            "tokens": [m["decoded"] for m in grp["members"]],
            "token_ids": [m["id"] for m in grp["members"]],
        }
        for grp in collision_groups[:15]
    ]

    report: dict[str, object] = {
        "vocab_size": vocab_size,
        "expected_vocab_size": VOCAB_SIZE,
        "unique_canon_ids": unique_canon_ids,
        "compression_ratio": round(1.0 - (unique_canon_ids / vocab_size), 6),
        "merged_token_count": merged_token_count,
        "collision_group_count": len(collision_groups),
        "case_collision_count": case_collision_count,
        "case_collision_rate": round(case_collision_count / vocab_size, 6),
        "top_15_collision_groups": top_15_examples,
        "leading_indent_audit": _audit_leading_indents(tokenizer, canon_ids),
        "code_symbol_collision_audit": _audit_code_symbols(tokenizer, canon_ids, groups),
        "invalid_utf8_byte_tokens_count": len(invalid_utf8_tokens),
        "invalid_utf8_mapping_policy": (
            "Keyed as ('bytes', raw_bytes) without U+FFFD replacement so each distinct "
            "partial-byte token keeps a unique non-colliding canonical ID."
        ),
        "invalid_utf8_sample_tokens": invalid_utf8_tokens[:10],
    }

    if out_path is not None:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    return report
