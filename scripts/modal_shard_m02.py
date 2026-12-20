"""M02 Modal CPU sharding entrypoint (~$0.05–$0.17 @ cpu=8, 16 GiB RAM) + local dry-run.

Do NOT execute on Modal without Layer-1 credit cap + human approval (ADR-012 sign-off first).
Writes uint16 shards directly to Modal Volume `tiny-llm-lab-data` at `/vol/shards`,
using `/tmp/hf_cache` for ephemeral Parquet downloads deleted immediately after each shard.

Refs: ADR-003, ADR-012, ADR-016, ADR-017, docs/04_STAGE1_ARCHITECTURE_SPEC.md §1.2.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT, Path("/app")):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from src.data.shards import (  # noqa: E402
    compute_stage1_token_budget,
    verify_disjoint_splits,
    verify_frozen_tokenizer,
    write_pool_shards,
)
from src.train.modal_guards import (  # noqa: E402
    CostWatchdog,
    estimate_all_in_rate_per_sec,
    modal_safe_kwargs,
)

VOLUME_NAME = "tiny-llm-lab-data"
VOLUME_MOUNT = "/vol"
SHARDS_OUT_REMOTE = f"{VOLUME_MOUNT}/shards"
SHARDS_SMOKE_OUT_REMOTE = f"{VOLUME_MOUNT}/shards_smoke"
CPU_CORES = 8
MEMORY_MIB = 16384
TIMEOUT_S = 20 * 60
MAX_JOB_USD = 0.25
SMOKE_TOKENS = 1_000_000
SMOKE_TIMEOUT_S = 300
SMOKE_MAX_JOB_USD = 0.05


def _iter_parquet_docs(
    *,
    repo_id: str,
    revision: str,
    shard_paths: list[str],
    text_column: str,
    hf_cache_dir: Path,
    watchdog: CostWatchdog | None = None,
) -> Iterator[str]:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    os.environ["HF_HOME"] = str(hf_cache_dir)
    hf_cache_dir.mkdir(parents=True, exist_ok=True)
    for rel_path in shard_paths:
        if watchdog is not None:
            watchdog.check()
        local_pq = hf_hub_download(
            repo_id=repo_id,
            filename=rel_path,
            repo_type="dataset",
            revision=revision,
            cache_dir=str(hf_cache_dir),
        )
        try:
            pf = pq.ParquetFile(local_pq)
            for batch in pf.iter_batches(batch_size=2048, columns=[text_column]):
                if watchdog is not None:
                    watchdog.check()
                for val in batch.column(0).to_pylist():
                    if val:
                        yield str(val)
        finally:
            # Remove ephemeral Parquet immediately to keep container/tmp disk lean.
            p = Path(local_pq)
            if p.exists() or p.is_symlink():
                try:
                    real = p.resolve()
                    p.unlink(missing_ok=True)
                    if real != p and real.exists():
                        real.unlink(missing_ok=True)
                except OSError:
                    pass


def run_sharding_core(
    *,
    out_root: Path,
    tokenizer_path: Path,
    splits_cfg: dict[str, Any],
    mix_cfg: dict[str, Any],
    local_dry_run: bool = False,
    dry_run_tokens_per_pool: int = 4096,
    watchdog: CostWatchdog | None = None,
    on_shard_commit: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Execute full or dry-run M02 sharding across all 5 pools."""
    tok = verify_frozen_tokenizer(tokenizer_path)
    tokens_per_shard = 1024 if local_dry_run else int(mix_cfg["shard_sizing"]["tokens_per_shard"])
    hf_cache = Path("/tmp/hf_cache_m02")
    t0 = time.perf_counter()

    summaries: dict[str, dict[str, Any]] = {}
    pool_order = ["fineweb_train", "fineweb_val", "anneal_math", "anneal_synth", "anneal_code"]

    for pool_name in pool_order:
        pcfg = mix_cfg["pools"][pool_name]
        if pool_name == "fineweb_train":
            parquet_list = [s["path"] for s in splits_cfg["train"]["shards"]]
        elif pool_name == "fineweb_val":
            parquet_list = [s["path"] for s in splits_cfg["val"]["shards"]]
        else:
            parquet_list = list(pcfg["shards"])

        target = dry_run_tokens_per_pool if local_dry_run else int(pcfg["target_tokens"])
        if local_dry_run:
            docs: Iterator[str] = (
                f"[{pool_name}] Synthetic doc {i}: def f(x): return x + {i} # 123456\n"
                for i in range(10_000)
            )
            used_parquets = parquet_list[:1]
        else:
            docs = _iter_parquet_docs(
                repo_id=pcfg["repo_id"],
                revision=pcfg["revision"],
                shard_paths=parquet_list,
                text_column=pcfg["text_column"],
                hf_cache_dir=hf_cache,
                watchdog=watchdog,
            )
            used_parquets = parquet_list

        def _log_shard(rec: dict[str, Any], pn: str = pool_name) -> None:
            dt = time.perf_counter() - t0
            est = watchdog.estimated_usd() if watchdog is not None else 0.0
            print(
                f"[{pn}] {rec['filename']}: {rec['token_count']:,} tok, "
                f"{rec['doc_count']:,} docs, elapsed={dt:.1f}s, est=${est:.4f}",
                flush=True,
            )
            if on_shard_commit is not None:
                on_shard_commit()
            if watchdog is not None:
                watchdog.check()

        summaries[pool_name] = write_pool_shards(
            pool_name=pool_name,
            doc_iterator=docs,
            tokenizer=tok,
            out_root=out_root,
            target_tokens=target,
            tokens_per_shard=tokens_per_shard,
            repo_id=pcfg["repo_id"],
            revision=pcfg["revision"],
            license_id=pcfg["license"],
            source_parquets=used_parquets,
            on_shard_complete=_log_shard,
        )

    disjoint_check = verify_disjoint_splits(summaries["fineweb_train"], summaries["fineweb_val"])
    budget = compute_stage1_token_budget()
    top_summary = {
        "local_dry_run": local_dry_run,
        "tokenizer_sha256": mix_cfg["tokenizer"]["sha256"],
        "budget": budget,
        "disjoint_check": disjoint_check,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "estimated_usd": round(watchdog.estimated_usd(), 5) if watchdog is not None else 0.0,
        "pools": {
            name: {
                "total_tokens": m["total_tokens"],
                "total_docs": m["total_docs"],
                "num_shards": len(m["shards"]),
                "license": m["license"],
                "repo_id": m["repo_id"],
                "revision": m["revision"],
            }
            for name, m in summaries.items()
        },
    }
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "manifest.json").write_text(
        json.dumps(top_summary, indent=2) + "\n", encoding="utf-8"
    )
    return top_summary


# Define Modal app and @app.function handlers at module scope whenever `modal` is installed.
# modal.App / Volume.from_name / Image definitions perform zero network/auth calls at import time,
# so pytest and --local-dry-run remain offline while remote containers always find all handlers.
try:
    import modal
except ImportError:
    modal = None  # type: ignore[assignment]

if modal is not None:

    app = modal.App("tiny-llm-lab-shard-m02")
    volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
    image = (
        modal.Image.debian_slim(python_version="3.12")
        .pip_install(
            "numpy>=2.0",
            "pyarrow>=17.0",
            "pyyaml>=6.0",
            "tokenizers>=0.21,<1.0",
            "huggingface-hub>=0.28",
        )
        .add_local_dir(str(REPO_ROOT / "src"), remote_path="/app/src")
        .add_local_dir(str(REPO_ROOT / "configs"), remote_path="/app/configs")
        .add_local_file(
            str(REPO_ROOT / "artifacts" / "tokenizer" / "tokenizer.json"),
            remote_path="/app/artifacts/tokenizer/tokenizer.json",
        )
    )

    @app.function(
        image=image,
        **modal_safe_kwargs(
            gpu=None,
            cpu=CPU_CORES,
            memory=MEMORY_MIB,
            timeout=TIMEOUT_S,
            max_containers=1,
            min_containers=0,
            scaledown_window=5,
            retries=0,
            volumes={VOLUME_MOUNT: volume},
        ),
    )
    def shard_m02_remote() -> dict[str, Any]:
        sys.path.insert(0, "/app")
        os.environ["TOKENIZERS_PARALLELISM"] = "true"
        rate = estimate_all_in_rate_per_sec(gpu=None, cpu=CPU_CORES, memory_mib=MEMORY_MIB)

        def _commit_on_trip(elapsed_s: float, est_usd: float) -> None:
            print(
                f"[WATCHDOG TRIP] elapsed={elapsed_s:.1f}s est=${est_usd:.4f} — committing vol",
                flush=True,
            )
            volume.commit()

        watchdog = CostWatchdog(max_job_usd=MAX_JOB_USD, rate_per_sec=rate, on_trip=_commit_on_trip)
        splits_cfg = yaml.safe_load(Path("/app/configs/data_splits.yaml").read_text())
        mix_cfg = yaml.safe_load(Path("/app/configs/data_mix.yaml").read_text())
        summary = run_sharding_core(
            out_root=Path(SHARDS_OUT_REMOTE),
            tokenizer_path=Path("/app/artifacts/tokenizer/tokenizer.json"),
            splits_cfg=splits_cfg,
            mix_cfg=mix_cfg,
            local_dry_run=False,
            watchdog=watchdog,
            on_shard_commit=volume.commit,
        )
        volume.commit()
        return summary

    @app.function(
        image=image,
        **modal_safe_kwargs(
            gpu=None,
            cpu=CPU_CORES,
            memory=MEMORY_MIB,
            timeout=SMOKE_TIMEOUT_S,
            max_containers=1,
            min_containers=0,
            scaledown_window=5,
            retries=0,
            volumes={VOLUME_MOUNT: volume},
        ),
    )
    def shard_m02_smoke() -> dict[str, Any]:
        sys.path.insert(0, "/app")
        os.environ["TOKENIZERS_PARALLELISM"] = "true"
        t0 = time.perf_counter()
        rate = estimate_all_in_rate_per_sec(gpu=None, cpu=CPU_CORES, memory_mib=MEMORY_MIB)

        def _commit_on_trip(elapsed_s: float, est_usd: float) -> None:
            print(
                f"[SMOKE WATCHDOG TRIP] elapsed={elapsed_s:.1f}s est=${est_usd:.4f}",
                flush=True,
            )
            volume.commit()

        watchdog = CostWatchdog(
            max_job_usd=SMOKE_MAX_JOB_USD, rate_per_sec=rate, on_trip=_commit_on_trip
        )
        splits_cfg = yaml.safe_load(Path("/app/configs/data_splits.yaml").read_text())
        mix_cfg = yaml.safe_load(Path("/app/configs/data_mix.yaml").read_text())
        tok = verify_frozen_tokenizer(Path("/app/artifacts/tokenizer/tokenizer.json"))
        pcfg = mix_cfg["pools"]["fineweb_val"]
        val_parquets = [s["path"] for s in splits_cfg["val"]["shards"]]
        docs = _iter_parquet_docs(
            repo_id=pcfg["repo_id"],
            revision=pcfg["revision"],
            shard_paths=val_parquets,
            text_column=pcfg["text_column"],
            hf_cache_dir=Path("/tmp/hf_cache_m02_smoke"),
            watchdog=watchdog,
        )
        manifest = write_pool_shards(
            pool_name="fineweb_val",
            doc_iterator=docs,
            tokenizer=tok,
            out_root=Path(SHARDS_SMOKE_OUT_REMOTE),
            target_tokens=SMOKE_TOKENS,
            tokens_per_shard=SMOKE_TOKENS,
            repo_id=pcfg["repo_id"],
            revision=pcfg["revision"],
            license_id=pcfg["license"],
            source_parquets=val_parquets,
            on_shard_complete=lambda rec: print(
                f"[smoke/fineweb_val] {rec['filename']}: {rec['token_count']:,} tok, "
                f"{rec['doc_count']:,} docs, est=${watchdog.estimated_usd():.4f}",
                flush=True,
            ),
        )
        volume.commit()
        return {
            "smoke": True,
            "out_root": SHARDS_SMOKE_OUT_REMOTE,
            "total_tokens": manifest["total_tokens"],
            "total_docs": manifest["total_docs"],
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "estimated_usd": round(watchdog.estimated_usd(), 5),
        }

    @app.local_entrypoint()
    def entrypoint(smoke: bool = False) -> None:
        summary = shard_m02_smoke.remote() if smoke else shard_m02_remote.remote()
        print(json.dumps(summary, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="M02 CPU sharding script + local dry-run.")
    parser.add_argument("--local-dry-run", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--dry-run-tokens", type=int, default=4096)
    args = parser.parse_args()

    if not args.local_dry_run:
        rate = estimate_all_in_rate_per_sec(gpu=None, cpu=CPU_CORES, memory_mib=MEMORY_MIB)
        print(
            f"Modal CPU profile: cpu={CPU_CORES}, memory={MEMORY_MIB} MiB, "
            f"rate=${rate * 3600:.3f}/hr, max_job_usd=${MAX_JOB_USD:.2f}, timeout={TIMEOUT_S}s"
        )
        print("Use --local-dry-run locally, or (after human approval) `uv run modal run ...`.")
        return

    out_dir = args.out_dir or (REPO_ROOT / "data" / ".tmp_m02_dryrun")
    splits_cfg = yaml.safe_load((REPO_ROOT / "configs" / "data_splits.yaml").read_text())
    mix_cfg = yaml.safe_load((REPO_ROOT / "configs" / "data_mix.yaml").read_text())
    summary = run_sharding_core(
        out_root=out_dir,
        tokenizer_path=REPO_ROOT / "artifacts" / "tokenizer" / "tokenizer.json",
        splits_cfg=splits_cfg,
        mix_cfg=mix_cfg,
        local_dry_run=True,
        dry_run_tokens_per_pool=args.dry_run_tokens,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
