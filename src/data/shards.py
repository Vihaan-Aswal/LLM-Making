"""Pure-Python/NumPy uint16 document-delimited shard writer and manifest verifier (M02).

No torch import required so CPU sharding containers stay lean.
Refs: ADR-003, ADR-016, ADR-017, docs/04_STAGE1_ARCHITECTURE_SPEC.md §1.2.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
from tokenizers import Tokenizer

from src.data.tokenizer import EOS_TOKEN_ID, VOCAB_SIZE, sha256_file

EXPECTED_TOKENIZER_SHA256 = "fe283e53ee35e6daad4e23d01d4fb0304ac3720aa7cfeaab4b8421ffb05c58fd"
UINT16_DTYPE = np.dtype("<u2")  # explicit little-endian uint16 on disk


def verify_frozen_tokenizer(
    tokenizer_path: str | Path,
    *,
    expected_sha256: str = EXPECTED_TOKENIZER_SHA256,
) -> Tokenizer:
    """Load frozen tokenizer.json and enforce SHA-256, vocab size, and EOS ID."""
    p = Path(tokenizer_path)
    actual_sha = sha256_file(p)
    if actual_sha != expected_sha256:
        raise ValueError(
            f"Tokenizer SHA-256 mismatch for {p}: expected {expected_sha256}, got {actual_sha}"
        )
    tok = Tokenizer.from_file(str(p))
    if tok.get_vocab_size() != VOCAB_SIZE:
        raise ValueError(f"Expected vocab_size={VOCAB_SIZE}, got {tok.get_vocab_size()}")
    if tok.get_vocab_size() > 65_535:
        raise ValueError("Tokenizer vocab exceeds uint16 range")
    eos_id = tok.token_to_id("<|eos|>")
    if eos_id != EOS_TOKEN_ID:
        raise ValueError(f"Expected <|eos|> id={EOS_TOKEN_ID}, got {eos_id}")
    return tok


def compute_stage1_token_budget(
    *,
    batch_tokens: int = 262_144,
    phase1_steps: int = 7629,
    phase2_steps: int = 477,
    phase3_steps: int = 1431,
    cooldown_fineweb_ratio: float = 0.55,
) -> dict[str, int]:
    """Compute exact Stage 1 token counts from locked step/batch schedule."""
    total_steps = phase1_steps + phase2_steps + phase3_steps
    p1_tokens = phase1_steps * batch_tokens
    p2_tokens = phase2_steps * batch_tokens
    p3_tokens = phase3_steps * batch_tokens
    p3_fineweb = int(round(p3_tokens * cooldown_fineweb_ratio))
    p3_anneal = p3_tokens - p3_fineweb
    return {
        "total_steps": total_steps,
        "total_train_tokens": total_steps * batch_tokens,
        "phase1_tokens": p1_tokens,
        "phase2_tokens": p2_tokens,
        "phase3_tokens": p3_tokens,
        "phase3_fineweb_tokens": p3_fineweb,
        "phase3_anneal_tokens": p3_anneal,
        "total_fineweb_demand": p1_tokens + p2_tokens + p3_fineweb,
    }


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_verified_existing_shards(pool_dir: Path) -> tuple[list[dict[str, Any]], int, int]:
    """Return (verified_shards, verified_tokens, verified_docs) for idempotent R_D=0 resume."""
    manifest_path = pool_dir / "manifest.json"
    if not manifest_path.exists():
        return [], 0, 0
    existing = json.loads(manifest_path.read_text(encoding="utf-8"))
    verified: list[dict[str, Any]] = []
    verified_tokens = 0
    verified_docs = 0
    for rec in existing.get("shards", []):
        if not rec.get("completed"):
            continue
        shard_path = pool_dir / rec["filename"]
        if not shard_path.exists():
            continue
        if shard_path.stat().st_size != int(rec["byte_size"]):
            continue
        if _file_sha256(shard_path) != rec["sha256"]:
            continue
        verified.append(rec)
        verified_tokens += int(rec["token_count"])
        verified_docs += int(rec["doc_count"])
    return verified, verified_tokens, verified_docs


def write_pool_shards(
    *,
    pool_name: str,
    doc_iterator: Iterator[str],
    tokenizer: Tokenizer,
    out_root: str | Path,
    target_tokens: int,
    tokens_per_shard: int = 100_000_000,
    repo_id: str,
    revision: str,
    license_id: str,
    source_parquets: list[str] | None = None,
    eos_token_id: int = EOS_TOKEN_ID,
    on_shard_complete: Any | None = None,
    encode_batch_size: int = 1024,
) -> dict[str, Any]:
    """Stream docs into little-endian uint16 .bin shards delimited by <|eos|>."""
    if target_tokens <= 0:
        raise ValueError(f"target_tokens must be > 0, got {target_tokens}")
    if tokens_per_shard <= 0:
        raise ValueError(f"tokens_per_shard must be > 0, got {tokens_per_shard}")
    if encode_batch_size <= 0:
        raise ValueError(f"encode_batch_size must be > 0, got {encode_batch_size}")

    pool_dir = Path(out_root) / pool_name
    pool_dir.mkdir(parents=True, exist_ok=True)
    shards, tokens_written, verified_docs = _load_verified_existing_shards(pool_dir)
    shard_idx = len(shards)
    parquets_list = list(source_parquets or [])

    def _persist_manifest() -> dict[str, Any]:
        manifest = {
            "pool_name": pool_name,
            "dtype": "uint16_le",
            "eos_token_id": eos_token_id,
            "repo_id": repo_id,
            "revision": revision,
            "license": license_id,
            "source_parquets": parquets_list,
            "target_tokens": target_tokens,
            "total_tokens": sum(int(s["token_count"]) for s in shards),
            "total_docs": sum(int(s["doc_count"]) for s in shards),
            "shards": shards,
        }
        (pool_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        return manifest

    def _flush_shard(buf: list[np.ndarray], doc_count: int) -> None:
        nonlocal shard_idx
        if not buf:
            return
        arr = np.concatenate(buf).astype(UINT16_DTYPE, copy=False)
        filename = f"shard_{shard_idx:04d}.bin"
        shard_path = pool_dir / filename
        tmp_path = pool_dir / f".{filename}.tmp"
        arr.tofile(tmp_path)
        tmp_path.replace(shard_path)
        rec = {
            "filename": filename,
            "byte_size": shard_path.stat().st_size,
            "token_count": int(arr.size),
            "doc_count": int(doc_count),
            "sha256": _file_sha256(shard_path),
            "eos_token_id": eos_token_id,
            "repo_id": repo_id,
            "revision": revision,
            "license": license_id,
            "source_parquets": parquets_list,
            "completed": True,
        }
        shards.append(rec)
        shard_idx += 1
        _persist_manifest()
        if on_shard_complete is not None:
            on_shard_complete(rec)

    if tokens_written < target_tokens:
        buf: list[np.ndarray] = []
        buf_tokens = 0
        buf_docs = 0
        skipped_docs = 0
        pending_docs: list[str] = []

        def _consume_encoded_batch(docs_chunk: list[str]) -> bool:
            nonlocal buf, buf_tokens, buf_docs, tokens_written
            for enc in tokenizer.encode_batch(docs_chunk):
                ids = enc.ids
                if not ids:
                    continue
                arr_doc = np.empty(len(ids) + 1, dtype=UINT16_DTYPE)
                arr_doc[:-1] = ids
                arr_doc[-1] = eos_token_id
                buf.append(arr_doc)
                buf_tokens += int(arr_doc.size)
                buf_docs += 1
                tokens_written += int(arr_doc.size)

                if buf_tokens >= tokens_per_shard:
                    _flush_shard(buf, buf_docs)
                    buf = []
                    buf_tokens = 0
                    buf_docs = 0

                if tokens_written >= target_tokens:
                    return True
            return False

        done = False
        for doc in doc_iterator:
            if not doc:
                continue
            if skipped_docs < verified_docs:
                skipped_docs += 1
                continue
            pending_docs.append(doc)
            if len(pending_docs) >= encode_batch_size:
                done = _consume_encoded_batch(pending_docs)
                pending_docs = []
                if done:
                    break

        if not done and pending_docs:
            _consume_encoded_batch(pending_docs)

        if buf:
            _flush_shard(buf, buf_docs)

    return _persist_manifest()


def verify_disjoint_splits(
    train_manifest: dict[str, Any],
    val_manifest: dict[str, Any],
) -> dict[str, Any]:
    """Assert zero Parquet filename overlap between train and validation manifests."""
    train_files: set[str] = set(train_manifest.get("source_parquets", []))
    for rec in train_manifest.get("shards", []):
        train_files.update(rec.get("source_parquets", []))

    val_files: set[str] = set(val_manifest.get("source_parquets", []))
    for rec in val_manifest.get("shards", []):
        val_files.update(rec.get("source_parquets", []))

    overlap = sorted(train_files & val_files)
    if overlap:
        raise ValueError(f"Train/val Parquet shard overlap detected: {overlap}")

    return {
        "disjoint": True,
        "train_parquet_count": len(train_files),
        "val_parquet_count": len(val_files),
        "overlap": [],
    }
