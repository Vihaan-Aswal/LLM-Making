"""Modal 11-Pilot Gate-1 Sequential Warm-Container Runner (built, NOT executed).

Runs a requested pilot group sequentially inside ONE max_containers=1 warm container
so container boot and Inductor cache load are paid once per group (ADR-004, ADR-010,
ADR-011, ADR-016, ADR-017).

Do NOT execute on Modal until billing is active AND human approves.
"""

from __future__ import annotations

import gc
import json
import math
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path("/app") if Path("/app/src").is_dir() else Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT, Path("/app")):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from src.data.loader import CurriculumConfig, compute_doc_pos_targets  # noqa: E402
from src.model.looped import LoopedTransformerLM  # noqa: E402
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

PILOT_TIMEOUT_S = 3600
HARD_MAX_JOB_USD = 2.75

PILOT_FILES: dict[str, str] = {
    "p0a": "p0a_adamw_1p5e4.yaml",
    "p0b": "p0b_adamw_3e4.yaml",
    "p1": "p1_adamw_6e4.yaml",
    "p2": "p2_adamw_1p5e3.yaml",
    "p3": "p3_adamw_3e3.yaml",
    "p4": "p4_adamw_6e3.yaml",
    "p5_low_a": "p5_low_a_muon_3p75e4.yaml",
    "p5_low_b": "p5_low_b_muon_7p5e4.yaml",
    "p5a": "p5a_muon_1p5e3.yaml",
    "p5b": "p5b_muon_3e3.yaml",
    "p5c": "p5c_muon_6e3.yaml",
    "p5d": "p5d_muon_1p2e2.yaml",
    "p6": "p6_normuon_ns5.yaml",
    "p7a": "p7a_loop_mup.yaml",
    "p7b": "p7b_loop_nrec.yaml",
}

PILOT_GROUPS: dict[str, tuple[str, ...]] = {
    "adamw_low": ("p0a", "p0b"),
    "adamw": ("p1", "p2", "p3", "p4"),
    "muon_low": ("p5_low_a", "p5_low_b"),
    "muon": ("p5a", "p5b", "p5c", "p5d"),
    "normuon": ("p6",),
    "loop": ("p7a", "p7b"),
}

GROUP_MAX_JOB_USD: dict[str, float] = {
    "adamw_low": 1.50,
    "adamw": 2.75,
    "muon_low": 1.50,
    "muon": 2.75,
    "normuon": 0.85,
    "loop": 1.60,
}


def resolve_pilot_configs(
    *,
    group: str = "",
    pilots: str = "",
    adamw_lr: float | None = None,
    muon_lr: float | None = None,
    optimizer: OptimizerChoice | None = None,
    micro_batch_2k: int | None = None,
    configs_dir: Path | None = None,
) -> tuple[str, list[TrainConfig], float]:
    """Load and validate pilot configs, failing loudly on missing upstream overrides."""
    base_dir = configs_dir if configs_dir is not None else (REPO_ROOT / "configs" / "pilots")
    if group and pilots:
        raise ValueError("Specify either --group or --pilots, not both")
    if group:
        if group not in PILOT_GROUPS:
            raise ValueError(f"Unknown pilot group {group!r}; choose from {sorted(PILOT_GROUPS)}")
        keys = list(PILOT_GROUPS[group])
        label = group
        default_cap = GROUP_MAX_JOB_USD[group]
    elif pilots:
        keys = [k.strip().lower() for k in pilots.split(",") if k.strip()]
        if not keys:
            raise ValueError("Empty --pilots list")
        for k in keys:
            if k not in PILOT_FILES:
                raise ValueError(f"Unknown pilot key {k!r}; valid keys: {sorted(PILOT_FILES)}")
        label = "_".join(keys)
        default_cap = min(HARD_MAX_JOB_USD, round(0.65 * len(keys), 2))
    else:
        raise ValueError("Specify --group <adamw|muon|normuon|loop> or --pilots p1,p2")

    resolved: list[TrainConfig] = []
    for k in keys:
        cfg = TrainConfig.from_yaml(base_dir / PILOT_FILES[k])
        if cfg.lr_status == "OVERRIDE_FROM_P1_P4" and adamw_lr is None:
            raise ValueError(
                f"Pilot {k} requires --adamw-lr from the P1-P4 winner (lr_status={cfg.lr_status})"
            )
        if cfg.lr_status == "OVERRIDE_FROM_P1_P5" and (adamw_lr is None or muon_lr is None):
            raise ValueError(
                f"Pilot {k} requires --adamw-lr and --muon-lr from P1-P5 winners "
                f"(lr_status={cfg.lr_status})"
            )
        if cfg.lr_status == "OVERRIDE_FROM_ADR_010" and (
            adamw_lr is None or muon_lr is None or optimizer is None
        ):
            raise ValueError(
                f"Pilot {k} requires --optimizer, --adamw-lr, and --muon-lr from ADR-010 "
                f"(lr_status={cfg.lr_status})"
            )

        cfg = cfg.with_overrides(
            adamw_lr=adamw_lr if cfg.lr_status != "LOCKED" else None,
            muon_lr=muon_lr if cfg.lr_status in ("OVERRIDE_FROM_P1_P5", "OVERRIDE_FROM_ADR_010")
            else None,
            optimizer=optimizer if cfg.lr_status == "OVERRIDE_FROM_ADR_010" else None,
            micro_batch_2k=micro_batch_2k,
            lr_status="OVERRIDDEN" if cfg.lr_status != "LOCKED" else "LOCKED",
        )
        resolved.append(cfg)
    return label, resolved, default_cap


def _loop_diagnostics_step(trainer: Stage1Trainer) -> dict[str, Any]:
    """Run 1 diagnostic fwd+bwd batch on LoopedTransformerLM to record RMS & dL/dC^(1)."""
    model = trainer.model
    if not isinstance(model, LoopedTransformerLM):
        return {}
    was_training = model.training
    model.train()
    model.zero_grad(set_to_none=True)

    if trainer.val_pool is not None:
        saved_state = trainer.val_pool.state_dict()
        trainer.val_pool.load_state_dict({"shard_idx": 0, "token_offset": 0})
        try:
            seq_len = min(trainer.curriculum_cfg.t_short, 2048)
            raw_np = trainer.val_pool.read_seq(seq_len)
        finally:
            trainer.val_pool.load_state_dict(saved_state)
        raw_t = torch.from_numpy(np.expand_dims(raw_np, axis=0)).to(trainer.device)
        inp, tgt, doc, pos = compute_doc_pos_targets(raw_t, eos_token_id=2)
    else:
        seq_len = min(trainer.curriculum_cfg.t_short, 128)
        raw_t = torch.randint(3, 512, (1, seq_len + 1), device=trainer.device, dtype=torch.int64)
        inp, tgt, doc, pos = compute_doc_pos_targets(raw_t, eos_token_id=2)

    captured: list[tuple[int, int, torch.Tensor, torch.Tensor]] = []
    _logits, loss, diag = model(
        inp,
        pos_id=pos,
        doc_id=doc,
        targets=tgt,
        return_diagnostics=True,
        capture_c1_grads=captured,
    )
    assert loss is not None
    loss.backward()
    c1_sq = 0.0
    for _lt, _ci, k_cat, v_cat in captured:
        if k_cat.grad is not None:
            c1_sq += float(k_cat.grad[:, :, :seq_len, :].float().pow(2).sum().item())
        if v_cat.grad is not None:
            c1_sq += float(v_cat.grad[:, :, :seq_len, :].float().pow(2).sum().item())
    c1_norm = c1_sq**0.5
    model.zero_grad(set_to_none=True)
    if not was_training:
        model.eval()
    return {
        "recursion_rms": [round(float(v), 5) for v in diag["recursion_rms"]],
        "c1_grad_norm_loops_2_3": c1_norm,
        "c1_grad_finite_nonzero": bool(math.isfinite(c1_norm) and c1_norm > 0.0),
    }


def _format_markdown_table(ranked: list[dict[str, Any]], label: str) -> str:
    lines = [
        f"# Pilot Summary: `{label}`",
        "",
        "| Rank | Run Tag | Model | Opt | AdamW LR | Muon LR | Val BPB | Val Loss | Est USD |",
        "| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for rank, row in enumerate(ranked, start=1):
        bpb = row.get("val_bpb")
        vloss = row.get("val_loss")
        bpb_s = f"{bpb:.5f}" if isinstance(bpb, (int, float)) else "n/a"
        vl_s = f"{vloss:.5f}" if isinstance(vloss, (int, float)) else "n/a"
        lines.append(
            f"| {rank} | `{row['run_tag']}` | `{row['model']}` | `{row['optimizer']}` | "
            f"{row['adamw_lr']:.2e} | {row['muon_lr']:.2e} | {bpb_s} | {vl_s} | "
            f"${row.get('est_usd', 0.0):.4f} |"
        )
    return "\n".join(lines) + "\n"


def run_pilots_sequential(
    pilot_cfgs: list[TrainConfig],
    *,
    label: str,
    shards_root: str | Path,
    runs_root: str | Path,
    tokenizer_path: str | Path | None = None,
    device: str | torch.device = "cuda",
    max_job_usd: float = 2.75,
    rate_per_sec: float = 0.0,
    on_pilot_complete: Callable[[Path], None] | None = None,
    curriculum_config: CurriculumConfig | None = None,
) -> dict[str, Any]:
    """Execute pilots sequentially, skipping completed ones idempotently."""
    if max_job_usd > HARD_MAX_JOB_USD:
        raise ValueError(f"max_job_usd={max_job_usd} exceeds HARD_MAX_JOB_USD={HARD_MAX_JOB_USD}")

    runs_path = Path(runs_root)
    runs_path.mkdir(parents=True, exist_ok=True)
    group_watchdog = CostWatchdog(
        max_job_usd=max_job_usd,
        rate_per_sec=rate_per_sec,
        on_trip=(
            (lambda _e, _u: on_pilot_complete(runs_path))
            if on_pilot_complete is not None
            else None
        ),
    )

    records: list[dict[str, Any]] = []
    for cfg in pilot_cfgs:
        pilot_dir = runs_path / cfg.run_tag
        summary_file = pilot_dir / "summary.json"
        if summary_file.is_file():
            existing = json.loads(summary_file.read_text(encoding="utf-8"))
            existing["skipped"] = True
            records.append(existing)
            continue

        t0 = time.perf_counter()
        usd_before = group_watchdog.estimated_usd()
        trainer = Stage1Trainer(
            cfg,
            shards_root=shards_root,
            run_dir=pilot_dir,
            tokenizer_path=tokenizer_path,
            device=device,
            curriculum_config=curriculum_config,
            cost_watchdog=group_watchdog,
            on_checkpoint_saved=on_pilot_complete,
        )
        train_res = trainer.train()

        val_loss = None
        val_bpb = None
        if (
            train_res.get("last_val_step") == trainer.step
            and train_res.get("last_val_bpb") is not None
        ):
            val_loss = train_res["last_val_loss"]
            val_bpb = train_res["last_val_bpb"]
        elif trainer.val_pool is not None and trainer.tokenizer is not None:
            val_loss, val_bpb = trainer.eval_validation()

        loop_diag = _loop_diagnostics_step(trainer)
        elapsed_s = time.perf_counter() - t0
        tok_per_s = train_res["tokens_seen"] / max(1e-6, elapsed_s)
        est_usd = max(0.0, group_watchdog.estimated_usd() - usd_before)

        rec: dict[str, Any] = {
            "run_tag": cfg.run_tag,
            "model": cfg.model,
            "optimizer": cfg.optimizer,
            "adamw_lr": cfg.adamw_lr,
            "muon_lr": cfg.muon_lr,
            "total_steps": cfg.total_steps,
            "tokens_seen": train_res["tokens_seen"],
            "last_train_loss": train_res["last_loss"],
            "max_grad_norm": train_res.get("max_grad_norm", 0.0),
            "spike_steps": train_res.get("spike_steps", 0),
            "val_loss": round(float(val_loss), 6) if val_loss is not None else None,
            "val_bpb": round(float(val_bpb), 6) if val_bpb is not None else None,
            "tok_per_s": round(tok_per_s, 1),
            "elapsed_s": round(elapsed_s, 3),
            "est_usd": round(est_usd, 5),
            "skipped": False,
            **loop_diag,
        }
        pilot_dir.mkdir(parents=True, exist_ok=True)
        summary_file.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        if on_pilot_complete is not None:
            on_pilot_complete(summary_file)
        records.append(rec)

        del trainer
        if torch.device(device).type == "cuda":
            torch._dynamo.reset()
            gc.collect()
            torch.cuda.empty_cache()

    ranked = sorted(
        records,
        key=lambda r: (
            r["val_bpb"] if isinstance(r.get("val_bpb"), (int, float)) else float("inf")
        ),
    )
    winner = ranked[0]["run_tag"] if ranked else None
    total_usd = round(sum(float(r.get("est_usd", 0.0)) for r in records), 5)
    summary = {
        "group": label,
        "n_pilots": len(ranked),
        "winner": winner,
        "total_est_usd": total_usd,
        "ranked": ranked,
        "markdown_table": _format_markdown_table(ranked, label),
    }
    return summary


try:
    import modal
except ImportError:
    modal = None  # type: ignore[assignment]

if modal is not None:
    app = modal.App("tiny-llm-lab-pilots")
    volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
    image = build_s1_image(modal, REPO_ROOT)

    @app.function(
        image=image,
        **modal_safe_kwargs(
            gpu=H100_GPU,
            cpu=DEFAULT_CPU,
            memory=DEFAULT_MEMORY_MIB,
            timeout=PILOT_TIMEOUT_S,
            max_containers=1,
            min_containers=0,
            scaledown_window=5,
            retries=0,
            volumes={VOLUME_MOUNT: volume},
        ),
    )
    def run_pilots_remote(
        group: str = "",
        pilots: str = "",
        adamw_lr: float | None = None,
        muon_lr: float | None = None,
        optimizer: str = "",
        micro_batch_2k: int | None = None,
        max_job_usd: float | None = None,
    ) -> dict[str, Any]:
        """Run a Gate-1 pilot group sequentially inside one warm H100 80GB container."""
        sys.path.insert(0, "/app")
        Path(INDUCTOR_CACHE_DIR).mkdir(parents=True, exist_ok=True)
        Path(TRITON_CACHE_DIR).mkdir(parents=True, exist_ok=True)

        opt_val: OptimizerChoice | None = optimizer or None  # type: ignore[assignment]
        label, cfgs, default_cap = resolve_pilot_configs(
            group=group,
            pilots=pilots,
            adamw_lr=adamw_lr,
            muon_lr=muon_lr,
            optimizer=opt_val,
            micro_batch_2k=micro_batch_2k,
            configs_dir=Path("/app/configs/pilots"),
        )
        cap = default_cap if max_job_usd is None else min(HARD_MAX_JOB_USD, float(max_job_usd))
        rate = estimate_all_in_rate_per_sec(
            gpu=H100_GPU, cpu=DEFAULT_CPU, memory_mib=DEFAULT_MEMORY_MIB
        )
        summary = run_pilots_sequential(
            cfgs,
            label=label,
            shards_root=SHARDS_DIR,
            runs_root=Path(RUNS_DIR) / "pilots",
            tokenizer_path="/app/artifacts/tokenizer/tokenizer.json",
            device="cuda",
            max_job_usd=cap,
            rate_per_sec=rate,
            on_pilot_complete=lambda _p: volume.commit(),
        )
        volume.commit()
        return summary

    @app.local_entrypoint()
    def entrypoint(
        group: str = "",
        pilots: str = "",
        adamw_lr: float = -1.0,
        muon_lr: float = -1.0,
        optimizer: str = "",
        micro_batch_2k: int = -1,
        max_job_usd: float = -1.0,
    ) -> None:
        a_lr = None if adamw_lr < 0 else adamw_lr
        m_lr = None if muon_lr < 0 else muon_lr
        mb2k = None if micro_batch_2k < 0 else micro_batch_2k
        cap = None if max_job_usd < 0 else max_job_usd
        summary = run_pilots_remote.remote(
            group=group,
            pilots=pilots,
            adamw_lr=a_lr,
            muon_lr=m_lr,
            optimizer=optimizer,
            micro_batch_2k=mb2k,
            max_job_usd=cap,
        )
        out_dir = REPO_ROOT / "logs" / "pilots"
        out_dir.mkdir(parents=True, exist_ok=True)
        lbl = summary["group"]
        (out_dir / f"{lbl}_summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        (out_dir / f"{lbl}_summary.md").write_text(summary["markdown_table"], encoding="utf-8")
        print(summary["markdown_table"])
        print(f"Winner: {summary['winner']} | Total est USD: ${summary['total_est_usd']:.4f}")
