"""CPU unit tests for the 11-pilot Gate-1 sweep configs & sequential runner."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from scripts.modal_pilots import (
    GROUP_MAX_JOB_USD,
    HARD_MAX_JOB_USD,
    PILOT_FILES,
    PILOT_GROUPS,
    resolve_pilot_configs,
    run_pilots_sequential,
)
from scripts.modal_train_s1 import prepare_train_run_config
from src.data.loader import CurriculumConfig
from src.train.config import TrainConfig
from src.train.trainer import Stage1Trainer

REPO_ROOT = Path(__file__).resolve().parents[1]
PILOTS_DIR = REPO_ROOT / "configs" / "pilots"
TOKENIZER_PATH = REPO_ROOT / "artifacts" / "tokenizer" / "tokenizer.json"


def _write_synthetic_shards(root: Path, *, seq_len: int = 32, n_toks: int = 8192) -> None:
    rng = np.random.default_rng(123)
    for pool in ("fineweb_train", "fineweb_val", "finemath", "cosmopedia", "code"):
        d = root / pool
        d.mkdir(parents=True, exist_ok=True)
        toks = rng.integers(3, 500, size=n_toks, dtype=np.uint16)
        toks[:: max(1, seq_len - 1)] = 2  # <|eos|> boundaries
        toks.tofile(d / "shard_0000.bin")
        manifest = {
            "pool_name": pool,
            "total_tokens": n_toks,
            "shards": [{"filename": "shard_0000.bin", "token_count": n_toks}],
        }
        (d / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


@pytest.mark.cpu
def test_all_11_pilot_yamls_and_override_guards() -> None:
    assert len(PILOT_FILES) == 15
    assert sum(len(v) for v in PILOT_GROUPS.values()) == 15

    # Load all 11 directly and verify exact docs/05 §2.2 pilot schedule.
    for key, fname in PILOT_FILES.items():
        path = PILOTS_DIR / fname
        assert path.is_file(), f"Missing pilot YAML: {path}"
        cfg = TrainConfig.from_yaml(path)
        assert cfg.schedule == "pilot"
        assert cfg.total_steps == 572
        assert cfg.warmup_steps == 30
        assert cfg.cooldown_start == 486
        assert cfg.batch_tokens == 262_144
        if key in ("p7a", "p7b"):
            assert cfg.attn_backend == "flex"
            assert cfg.model == ("arm2_loop_p7a" if key == "p7a" else "arm2_loop_p7b")
        else:
            assert cfg.model == "arm0_dense"

    # Verify updated pilot group watchdog caps.
    assert HARD_MAX_JOB_USD == 2.75
    assert GROUP_MAX_JOB_USD == {
        "adamw_low": 1.50,
        "adamw": 2.75,
        "muon_low": 1.50,
        "muon": 2.75,
        "normuon": 0.85,
        "loop": 1.60,
    }

    # Lower-bracket AdamW probe (adamw_low): exact LR grid, no upstream override needed.
    lbl_low, adamw_low_cfgs, cap_low = resolve_pilot_configs(group="adamw_low")
    assert lbl_low == "adamw_low" and cap_low == GROUP_MAX_JOB_USD["adamw_low"]
    assert [c.adamw_lr for c in adamw_low_cfgs] == [1.5e-4, 3.0e-4]

    # Group A (adamw): exact LR grid, no upstream override needed.
    lbl, adamw_cfgs, cap_a = resolve_pilot_configs(group="adamw")
    assert lbl == "adamw" and cap_a == GROUP_MAX_JOB_USD["adamw"]
    assert [c.adamw_lr for c in adamw_cfgs] == [6e-4, 1.5e-3, 3e-3, 6e-3]

    # Groups B, C, D must FAIL loudly without upstream winner overrides.
    with pytest.raises(ValueError, match="--adamw-lr"):
        resolve_pilot_configs(group="muon_low")
    with pytest.raises(ValueError, match="--adamw-lr"):
        resolve_pilot_configs(group="muon")
    with pytest.raises(ValueError, match="--adamw-lr"):
        resolve_pilot_configs(group="normuon")
    with pytest.raises(ValueError, match="--optimizer"):
        resolve_pilot_configs(group="loop", adamw_lr=1.5e-3, muon_lr=3e-3)

    # Lower-bracket Muon probe (muon_low): exact LR grid with --adamw-lr override.
    lbl_ml, muon_low_cfgs, cap_ml = resolve_pilot_configs(group="muon_low", adamw_lr=6e-4)
    assert lbl_ml == "muon_low" and cap_ml == GROUP_MAX_JOB_USD["muon_low"]
    assert [c.muon_lr for c in muon_low_cfgs] == [3.75e-4, 7.5e-4]
    assert all(c.adamw_lr == 6e-4 for c in muon_low_cfgs)

    # With overrides, all groups resolve cleanly.
    _, muon_cfgs, _ = resolve_pilot_configs(group="muon", adamw_lr=3e-3, micro_batch_2k=64)
    assert [c.muon_lr for c in muon_cfgs] == [1.5e-3, 3e-3, 6e-3, 1.2e-2]
    assert all(c.adamw_lr == 3e-3 and c.micro_batch_2k == 64 for c in muon_cfgs)

    _, normuon_cfgs, _ = resolve_pilot_configs(group="normuon", adamw_lr=3e-3, muon_lr=6e-3)
    assert normuon_cfgs[0].optimizer == "normuon_ns5"

    _, loop_cfgs, _ = resolve_pilot_configs(
        group="loop", optimizer="polar5", adamw_lr=3e-3, muon_lr=6e-3
    )
    assert [c.model for c in loop_cfgs] == ["arm2_loop_p7a", "arm2_loop_p7b"]
    assert all(c.optimizer == "polar5" and c.adamw_lr == 3e-3 for c in loop_cfgs)


@pytest.mark.cpu
def test_pilot_sequential_runner_ranking_diagnostics_and_resume(tmp_path: Path) -> None:
    shards = tmp_path / "shards"
    runs = tmp_path / "runs"
    _write_synthetic_shards(shards)

    ccfg = CurriculumConfig(
        batch_tokens=64,
        t_short=32,
        b_short=2,
        t_long=32,
        b_long=2,
        phase1_steps=4,
        phase2_steps=0,
        phase3_steps=0,
        seed=1337,
    )
    cfgs = [
        TrainConfig(
            run_tag="dry_toy_dense",
            model="toy_12m",
            optimizer="adamw",
            adamw_lr=3e-3,
            schedule="pilot",
            total_steps=4,
            warmup_steps=1,
            cooldown_start=2,
            precision="fp32",
            use_compile=False,
            attn_backend="sdpa",
            batch_tokens=64,
            micro_batch_2k=2,
            micro_batch_8k=2,
            eval_every=4,
            eval_batches=1,
            ckpt_every=0,
            pre_cooldown_step=99,
            ema_start=99,
        ),
        TrainConfig(
            run_tag="dry_toy_loop_p7a",
            model="toy_loop_p7a",
            optimizer="polar5",
            adamw_lr=3e-3,
            muon_lr=6e-3,
            schedule="pilot",
            total_steps=4,
            warmup_steps=1,
            cooldown_start=2,
            precision="fp32",
            use_compile=False,
            attn_backend="sdpa",
            batch_tokens=64,
            micro_batch_2k=2,
            micro_batch_8k=2,
            eval_every=4,
            eval_batches=1,
            ckpt_every=0,
            pre_cooldown_step=99,
            ema_start=99,
        ),
    ]

    summary = run_pilots_sequential(
        cfgs,
        label="dry_test",
        shards_root=shards,
        runs_root=runs,
        tokenizer_path=TOKENIZER_PATH,
        device="cpu",
        max_job_usd=1.0,
        rate_per_sec=1e-4,
        curriculum_config=ccfg,
    )
    assert summary["n_pilots"] == 2
    assert summary["winner"] in ("dry_toy_dense", "dry_toy_loop_p7a")
    assert summary["ranked"][0]["val_bpb"] <= summary["ranked"][1]["val_bpb"]
    assert "| Rank |" in summary["markdown_table"]
    for rec in summary["ranked"]:
        assert isinstance(rec["max_grad_norm"], float) and rec["max_grad_norm"] >= 0.0
        assert isinstance(rec["spike_steps"], int) and rec["spike_steps"] >= 0

    loop_rec = next(r for r in summary["ranked"] if r["run_tag"] == "dry_toy_loop_p7a")
    assert len(loop_rec["recursion_rms"]) == 3
    assert loop_rec["c1_grad_finite_nonzero"] is True
    assert math.isfinite(loop_rec["c1_grad_norm_loops_2_3"])

    # Idempotent skip on re-run.
    summary_rerun = run_pilots_sequential(
        cfgs,
        label="dry_test",
        shards_root=shards,
        runs_root=runs,
        tokenizer_path=TOKENIZER_PATH,
        device="cpu",
        max_job_usd=1.0,
        rate_per_sec=1e-4,
        curriculum_config=ccfg,
    )
    assert all(r["skipped"] is True for r in summary_rerun["ranked"])


@pytest.mark.cpu
def test_modal_train_s1_overrides_and_auto_resume(tmp_path: Path) -> None:
    # Verify all 5 arm YAMLs accept overrides cleanly.
    arm_files = (
        "arm0_dense_adamw.yaml",
        "arm1_dense_muon.yaml",
        "arm2_loop_lpt.yaml",
        "arm3_dense_engram.yaml",
        "arm4_hero_dualspine.yaml",
    )
    for fname in arm_files:
        cfg = prepare_train_run_config(
            REPO_ROOT / "configs" / fname,
            adamw_lr=3e-3,
            muon_lr=6e-3,
            micro_batch_2k=64,
            micro_batch_8k=16,
        )
        assert cfg.adamw_lr == 3e-3
        assert cfg.muon_lr == 6e-3
        assert cfg.micro_batch_2k == 64
        assert cfg.micro_batch_8k == 16

    # Verify auto-resume 2 steps -> latest.pt -> 2 steps.
    shards = tmp_path / "shards"
    run_dir = tmp_path / "run_arm"
    _write_synthetic_shards(shards)
    ccfg = CurriculumConfig(
        batch_tokens=64,
        t_short=32,
        b_short=2,
        t_long=32,
        b_long=2,
        phase1_steps=4,
        phase2_steps=0,
        phase3_steps=0,
        seed=42,
    )
    tcfg = TrainConfig(
        run_tag="resume_test",
        model="toy_12m",
        optimizer="adamw",
        adamw_lr=1e-3,
        schedule="pilot",
        total_steps=4,
        warmup_steps=1,
        cooldown_start=2,
        precision="fp32",
        use_compile=False,
        attn_backend="sdpa",
        batch_tokens=64,
        micro_batch_2k=2,
        micro_batch_8k=2,
        eval_every=4,
        eval_batches=1,
        ckpt_every=2,
        pre_cooldown_step=99,
        ema_start=99,
    )
    tr_a = Stage1Trainer(
        tcfg, shards_root=shards, run_dir=run_dir, device="cpu", curriculum_config=ccfg
    )
    tr_a.train(stop_after_steps=2)
    assert (run_dir / "latest.pt").is_file()

    tr_b = Stage1Trainer(
        tcfg, shards_root=shards, run_dir=run_dir, device="cpu", curriculum_config=ccfg
    )
    meta = tr_b.resume(run_dir / "latest.pt")
    assert meta["step"] == 2
    res_b = tr_b.train()
    assert res_b["step"] == 4
