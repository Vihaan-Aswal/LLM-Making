"""Stream 2.0 GB of FineWeb-Edu train shards and train the frozen V=16,384 BPE tokenizer.

Strictly reads ONLY train shards from configs/data_splits.yaml (0% overlap with reserved val shard).
Streams Parquet via huggingface_hub + pyarrow inside WSL2 ext4, stages to a temporary file under
data/.tmp_tok_stage/ (gitignored), trains the tokenizer, records SHA-256 metadata, and removes
the temporary staging file cleanly on exit.

Refs: ADR-002, ADR-003, docs/04_STAGE1_ARCHITECTURE_SPEC.md §1.1, M01.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import pyarrow.parquet as pq
import yaml
from huggingface_hub import hf_hub_download

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.tokenizer import (  # noqa: E402
    PRETOKENIZE_REGEX,
    SPECIAL_TOKENS,
    VOCAB_SIZE,
    bytes_per_token,
    sha256_file,
    train_bpe_tokenizer_from_files,
)

BENCH_SNIPPETS: dict[str, str] = {
    "english": (
        "The transformer architecture relies on self-attention mechanisms to model "
        "long-range dependencies across sequences of tokens without recurrence. "
        "By scaling model depth, width, and training data together, neural language "
        "models achieve predictable improvements in cross-entropy loss across diverse "
        "domains including science, mathematics, literature, and software engineering."
    ),
    "arithmetic": "123456789 + 987654321 = 1111111110",
    "python": "def foo(x):\n    if x > 0:\n        return x * 2\n",
    "bash": "grep -rn --include='*.py' 'foo_bar' src/ | head -n 20",
}


def _assert_not_windows_c(path: Path) -> None:
    resolved = str(path.resolve())
    if resolved.startswith("/mnt/c/") or resolved.startswith("C:\\"):
        raise RuntimeError(f"Refusing to write cache/staging data to C:\\ ({resolved})")


def stage_train_text(
    manifest: dict,
    staging_file: Path,
    hf_cache_dir: Path,
    target_bytes: int,
) -> tuple[int, int, list[str]]:
    """Download/read train shards in manifest order and write UTF-8 docs up to target_bytes."""
    _assert_not_windows_c(staging_file)
    _assert_not_windows_c(hf_cache_dir)
    os.environ["HF_HOME"] = str(hf_cache_dir)
    staging_file.parent.mkdir(parents=True, exist_ok=True)
    hf_cache_dir.mkdir(parents=True, exist_ok=True)

    ds = manifest["dataset"]
    repo_id = ds["repo_id"]
    revision = ds["revision"]
    text_col = ds.get("text_column", "text")
    train_shards = [s["path"] for s in manifest["train"]["shards"]]
    val_shards = {s["path"] for s in manifest["val"]["shards"]}

    overlap = set(train_shards) & val_shards
    if overlap:
        raise ValueError(f"Train/val shard overlap detected in manifest: {sorted(overlap)}")

    total_bytes = 0
    total_docs = 0
    used_shards: list[str] = []

    with staging_file.open("wb") as out:
        for shard_rel in train_shards:
            if total_bytes >= target_bytes:
                break
            print(f"[stage] fetching {repo_id}@{revision[:10]}:{shard_rel} ...", flush=True)
            local_pq = hf_hub_download(
                repo_id=repo_id,
                filename=shard_rel,
                repo_type="dataset",
                revision=revision,
                cache_dir=str(hf_cache_dir),
            )
            used_shards.append(shard_rel)
            pf = pq.ParquetFile(local_pq)
            for batch in pf.iter_batches(batch_size=2048, columns=[text_col]):
                col = batch.column(0)
                for val in col.to_pylist():
                    if not val:
                        continue
                    enc = (val + "\n").encode("utf-8")
                    out.write(enc)
                    total_bytes += len(enc)
                    total_docs += 1
                    if total_bytes >= target_bytes:
                        break
                if total_bytes >= target_bytes:
                    break
            print(
                f"[stage] after {shard_rel}: {total_bytes / 1e9:.3f} GB, {total_docs:,} docs",
                flush=True,
            )

    if total_bytes < target_bytes:
        raise RuntimeError(
            f"Streamed only {total_bytes:,} bytes (< target {target_bytes:,}) from train shards."
        )
    return total_bytes, total_docs, used_shards


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Stage 1 V=16,384 BPE tokenizer (M01).")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=REPO_ROOT / "configs" / "data_splits.yaml",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "artifacts" / "tokenizer",
    )
    parser.add_argument(
        "--target-bytes",
        type=int,
        default=None,
        help="Override tokenizer_train.target_utf8_bytes from manifest.",
    )
    parser.add_argument(
        "--hf-cache-dir",
        type=Path,
        default=Path.home() / ".cache" / "huggingface",
    )
    parser.add_argument(
        "--keep-hf-cache",
        action="store_true",
        help="Keep downloaded raw Parquet shard in HF cache after training.",
    )
    parser.add_argument("--min-frequency", type=int, default=2)
    args = parser.parse_args()

    manifest = yaml.safe_load(args.manifest.read_text(encoding="utf-8"))
    target_bytes = (
        args.target_bytes
        if args.target_bytes is not None
        else int(manifest["tokenizer_train"]["target_utf8_bytes"])
    )

    tmp_dir = REPO_ROOT / "data" / ".tmp_tok_stage"
    staging_file = tmp_dir / "fineweb_edu_train_slice.txt"
    t0 = time.perf_counter()

    try:
        total_bytes, total_docs, used_shards = stage_train_text(
            manifest=manifest,
            staging_file=staging_file,
            hf_cache_dir=args.hf_cache_dir,
            target_bytes=target_bytes,
        )
        t_stage = time.perf_counter() - t0
        print(
            f"[train] training V={VOCAB_SIZE} BPE on {total_bytes / 1e9:.3f} GB "
            f"({total_docs:,} docs) ...",
            flush=True,
        )
        t_train_start = time.perf_counter()
        tok = train_bpe_tokenizer_from_files(
            [str(staging_file)],
            vocab_size=VOCAB_SIZE,
            min_frequency=args.min_frequency,
            show_progress=False,
        )
        t_train = time.perf_counter() - t_train_start
    finally:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)
        # Remove empty data/ dir if we created it solely for staging.
        data_dir = REPO_ROOT / "data"
        if data_dir.exists() and not any(data_dir.iterdir()):
            data_dir.rmdir()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tok_path = args.out_dir / "tokenizer.json"
    tok.save(str(tok_path))
    tok_sha = sha256_file(tok_path)
    tok_size_bytes = tok_path.stat().st_size

    sample_tokenizations = {
        name: {
            "text": text,
            "tokens": tok.encode(text).tokens,
            "ids": tok.encode(text).ids,
            "bytes_per_token": round(bytes_per_token(tok, text), 4),
        }
        for name, text in BENCH_SNIPPETS.items()
    }

    meta = {
        "vocab_size": VOCAB_SIZE,
        "special_tokens": {str(i): s for i, s in enumerate(SPECIAL_TOKENS)},
        "min_frequency": args.min_frequency,
        "pretokenize_regex": PRETOKENIZE_REGEX,
        "dataset_repo_id": manifest["dataset"]["repo_id"],
        "dataset_subset": manifest["dataset"]["subset"],
        "dataset_revision": manifest["dataset"]["revision"],
        "dataset_license": manifest["dataset"]["license"],
        "train_shards_used": used_shards,
        "reserved_val_shards": [s["path"] for s in manifest["val"]["shards"]],
        "training_utf8_bytes": total_bytes,
        "training_doc_count": total_docs,
        "stage_seconds": round(t_stage, 2),
        "train_seconds": round(t_train, 2),
        "total_seconds": round(time.perf_counter() - t0, 2),
        "tokenizer_path": str(tok_path.relative_to(REPO_ROOT)),
        "tokenizer_size_bytes": tok_size_bytes,
        "tokenizer_sha256": tok_sha,
        "sample_tokenizations": sample_tokenizations,
    }

    meta_path = args.out_dir / "tokenizer_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    print(f"[done] saved {tok_path} ({tok_size_bytes:,} bytes, sha256={tok_sha})", flush=True)
    print(f"[done] saved {meta_path}", flush=True)
    for name, info in sample_tokenizations.items():
        print(f"  [{name}] {info['bytes_per_token']} B/tok | {info['tokens']}", flush=True)


if __name__ == "__main__":
    main()
