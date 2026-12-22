"""Modal Stage 1 training & M03 25+25 resume dry-run orchestration (built, NOT executed).

Do NOT launch until local pytest passes 100% AND human approves.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path("/app") if Path("/app/src").is_dir() else Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT, Path("/app")):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from src.train.config import OptimizerChoice, TrainConfig  # noqa: E402
from src.train.modal_common import (  # noqa: E402
    DEFAULT_CPU,
    DEFAULT_MEMORY_MIB,
    H100_GPU,
    INDUCTOR_CACHE_DIR,
    RUNS_DIR,
    SHARDS_DIR,
    TRITON_CACHE_DIR,
    VOLUME_MOUNT,
    VOLUME_NAME,
    build_s1_image,
)
from src.train.modal_guards import (  # noqa: E402
    CostWatchdog,
    estimate_all_in_rate_per_sec,
    modal_safe_kwargs,
)
from src.train.trainer import Stage1Trainer  # noqa: E402

DRYRUN_TIMEOUT_S = 600
DRYRUN_MAX_JOB_USD = 0.50
FULL_TIMEOUT_S = 7200


def prepare_train_run_config(
    config_path: str | Path,
    *,
    adamw_lr: float | None = None,
    muon_lr: float | None = None,
    optimizer: OptimizerChoice | None = None,
    micro_batch_2k: int | None = None,
    micro_batch_8k: int | None = None,
) -> TrainConfig:
    """Load a Stage 1 Arm YAML and apply validated CLI overrides."""
    cfg = TrainConfig.from_yaml(config_path)
    return cfg.with_overrides(
        adamw_lr=adamw_lr,
        muon_lr=muon_lr,
        optimizer=optimizer,
        micro_batch_2k=micro_batch_2k,
        micro_batch_8k=micro_batch_8k,
    )

try:
    import modal
except ImportError:
    modal = None  # type: ignore[assignment]

if modal is not None:
    app = modal.App("tiny-llm-lab-train-s1")
    volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
    image = build_s1_image(modal, REPO_ROOT)

    @app.function(
        image=image,
        **modal_safe_kwargs(
            gpu=H100_GPU,
            cpu=DEFAULT_CPU,
            memory=DEFAULT_MEMORY_MIB,
            timeout=DRYRUN_TIMEOUT_S,
            max_containers=1,
            min_containers=0,
            scaledown_window=5,
            retries=0,
            volumes={VOLUME_MOUNT: volume},
        ),
    )
    def run_m03_dryrun_remote() -> dict[str, Any]:
        """Run 25 steps -> atomic checkpoint -> fresh resume -> 25 steps (total 50)."""
        import torch

        sys.path.insert(0, "/app")
        Path(INDUCTOR_CACHE_DIR).mkdir(parents=True, exist_ok=True)
        Path(TRITON_CACHE_DIR).mkdir(parents=True, exist_ok=True)
        torch.cuda.reset_peak_memory_stats()

        cfg = TrainConfig.from_yaml("/app/configs/m03_dryrun.yaml")
        run_dir = Path(RUNS_DIR) / cfg.run_tag
        rate = estimate_all_in_rate_per_sec(
            gpu=H100_GPU, cpu=DEFAULT_CPU, memory_mib=DEFAULT_MEMORY_MIB
        )
        watchdog = CostWatchdog(
            max_job_usd=DRYRUN_MAX_JOB_USD,
            rate_per_sec=rate,
            on_trip=lambda _e, _u: volume.commit(),
        )

        # Phase A: steps 0..25
        trainer_a = Stage1Trainer(
            cfg,
            shards_root=SHARDS_DIR,
            run_dir=run_dir,
            tokenizer_path="/app/artifacts/tokenizer/tokenizer.json",
            device="cuda",
            cost_watchdog=watchdog,
            on_checkpoint_saved=lambda _p: volume.commit(),
        )
        res_a = trainer_a.train(stop_after_steps=25)
        volume.commit()

        # Phase B: brand-new trainer resumed from latest.pt -> steps 25..50
        trainer_b = Stage1Trainer(
            cfg,
            shards_root=SHARDS_DIR,
            run_dir=run_dir,
            tokenizer_path="/app/artifacts/tokenizer/tokenizer.json",
            device="cuda",
            cost_watchdog=watchdog,
            on_checkpoint_saved=lambda _p: volume.commit(),
        )
        resumed_meta = trainer_b.resume(run_dir / "latest.pt")
        res_b = trainer_b.train(stop_after_steps=25)
        volume.commit()

        peak_vram_gb = round(torch.cuda.max_memory_allocated() / 1e9, 2)
        jsonl_path = run_dir / "metrics.jsonl"
        lines = jsonl_path.read_text(encoding="utf-8").splitlines() if jsonl_path.exists() else []
        return {
            "run_tag": cfg.run_tag,
            "gpu": H100_GPU,
            "peak_vram_gb": peak_vram_gb,
            "resumed_from_step": resumed_meta["step"],
            "phase_a": res_a,
            "phase_b": res_b,
            "jsonl_line_count": len(lines),
            "jsonl_lines": lines,
            "estimated_usd": round(watchdog.estimated_usd(), 5),
        }

    @app.function(
        image=image,
        **modal_safe_kwargs(
            gpu=H100_GPU,
            cpu=DEFAULT_CPU,
            memory=DEFAULT_MEMORY_MIB,
            timeout=FULL_TIMEOUT_S,
            max_containers=1,
            min_containers=0,
            scaledown_window=5,
            retries=0,
            volumes={VOLUME_MOUNT: volume},
        ),
    )
    def run_train_remote(
        config_relpath: str,
        resume_from_latest: bool = True,
        adamw_lr: float | None = None,
        muon_lr: float | None = None,
        optimizer: str = "",
        micro_batch_2k: int | None = None,
        micro_batch_8k: int | None = None,
    ) -> dict[str, Any]:
        """Run or resume a full Stage 1 YAML config on H100 80GB."""
        import torch

        sys.path.insert(0, "/app")
        Path(INDUCTOR_CACHE_DIR).mkdir(parents=True, exist_ok=True)
        Path(TRITON_CACHE_DIR).mkdir(parents=True, exist_ok=True)
        torch.cuda.reset_peak_memory_stats()

        opt_val: OptimizerChoice | None = optimizer or None  # type: ignore[assignment]
        cfg = prepare_train_run_config(
            Path("/app") / config_relpath,
            adamw_lr=adamw_lr,
            muon_lr=muon_lr,
            optimizer=opt_val,
            micro_batch_2k=micro_batch_2k,
            micro_batch_8k=micro_batch_8k,
        )
        run_dir = Path(RUNS_DIR) / cfg.run_tag
        rate = estimate_all_in_rate_per_sec(
            gpu=H100_GPU, cpu=DEFAULT_CPU, memory_mib=DEFAULT_MEMORY_MIB
        )
        watchdog = CostWatchdog(
            max_job_usd=cfg.max_job_usd,
            rate_per_sec=rate,
            on_trip=lambda _e, _u: volume.commit(),
        )
        trainer = Stage1Trainer(
            cfg,
            shards_root=SHARDS_DIR,
            run_dir=run_dir,
            tokenizer_path="/app/artifacts/tokenizer/tokenizer.json",
            device="cuda",
            cost_watchdog=watchdog,
            on_checkpoint_saved=lambda _p: volume.commit(),
        )
        latest = run_dir / "latest.pt"
        resumed_step: int | None = None
        if resume_from_latest and latest.exists():
            meta = trainer.resume(latest)
            resumed_step = meta["step"]
        elif not resume_from_latest:
            trainer.logger.trim_after_step(0)
        summary = trainer.train()
        ema_val_loss: float | None = None
        ema_val_bpb: float | None = None
        if summary["step"] == cfg.total_steps:
            ema_eval = trainer.eval_ema_validation(seq_len=2048)
            if ema_eval is not None:
                ema_val_loss, ema_val_bpb = round(ema_eval[0], 6), round(ema_eval[1], 6)
        else:
            volume.commit()
        peak_vram_gb = round(torch.cuda.max_memory_allocated() / 1e9, 2)
        jsonl_path = run_dir / "metrics.jsonl"
        lines = jsonl_path.read_text(encoding="utf-8").splitlines() if jsonl_path.exists() else []
        return {
            "run_tag": cfg.run_tag,
            "gpu": H100_GPU,
            "resumed_from_step": resumed_step,
            "peak_vram_gb": peak_vram_gb,
            "raw_val_loss": (
                round(float(summary["last_val_loss"]), 6)
                if summary.get("last_val_loss") is not None
                else None
            ),
            "raw_val_bpb": (
                round(float(summary["last_val_bpb"]), 6)
                if summary.get("last_val_bpb") is not None
                else None
            ),
            "ema_val_loss": ema_val_loss,
            "ema_val_bpb": ema_val_bpb,
            "summary": summary,
            "jsonl_line_count": len(lines),
            "jsonl_lines": lines,
            "est_usd": round(watchdog.estimated_usd(), 5),
        }

    @app.local_entrypoint()
    def entrypoint(
        m03_dry_run: bool = False,
        config: str = "",
        adamw_lr: float = -1.0,
        muon_lr: float = -1.0,
        optimizer: str = "",
        micro_batch_2k: int = -1,
        micro_batch_8k: int = -1,
        no_resume: bool = False,
    ) -> None:
        if m03_dry_run:
            result = run_m03_dryrun_remote.remote()
            out_path = REPO_ROOT / "logs" / "m03_dryrun.jsonl"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text("\n".join(result["jsonl_lines"]) + "\n", encoding="utf-8")
            compact = {k: v for k, v in result.items() if k != "jsonl_lines"}
            print(json.dumps(compact, indent=2))
            print(f"Synced JSONL log to {out_path} ({result['jsonl_line_count']} lines)")
            return
        if not config:
            raise ValueError("Pass --m03-dry-run or --config configs/<name>.yaml")
        result = run_train_remote.remote(
            config,
            resume_from_latest=not no_resume,
            adamw_lr=None if adamw_lr < 0 else adamw_lr,
            muon_lr=None if muon_lr < 0 else muon_lr,
            optimizer=optimizer,
            micro_batch_2k=None if micro_batch_2k < 0 else micro_batch_2k,
            micro_batch_8k=None if micro_batch_8k < 0 else micro_batch_8k,
        )
        logs_dir = REPO_ROOT / "logs"
        logs_dir.mkdir(parents=True, exist_ok=True)
        run_tag = result["run_tag"]
        jsonl_path = logs_dir / f"{run_tag}_metrics.jsonl"
        jsonl_path.write_text("\n".join(result["jsonl_lines"]) + "\n", encoding="utf-8")
        compact = {k: v for k, v in result.items() if k != "jsonl_lines"}
        summary_path = logs_dir / f"{Path(config).stem}_summary.json"
        summary_path.write_text(json.dumps(compact, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(compact, indent=2))
        print(f"Synced metrics to {jsonl_path} ({result['jsonl_line_count']} lines)")
        print(f"Synced summary to {summary_path}")
