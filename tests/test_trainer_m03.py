"""CPU & local GTX 1650 Ti (sm_75) tests for M03 trainer, checkpoints, configs, & watchdogs."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from src.data.loader import CurriculumConfig
from src.data.shards import verify_frozen_tokenizer, write_pool_shards
from src.train import (
    BudgetExceededError,
    CostWatchdog,
    Stage1Trainer,
    TrainConfig,
    TrainingAbortError,
    TrainingWatchdog,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
TOKENIZER_PATH = REPO_ROOT / "artifacts" / "tokenizer" / "tokenizer.json"


def _make_tiny_shards(root: Path, *, tokens_per_pool: int = 800) -> None:
    tok = verify_frozen_tokenizer(TOKENIZER_PATH)
    for name in ("fineweb_train", "fineweb_val"):
        docs = (
            f"[{name}] synthetic doc {i}: def f(x): return x + {i} # 12345\n" for i in range(400)
        )
        write_pool_shards(
            pool_name=name,
            doc_iterator=docs,
            tokenizer=tok,
            out_root=root,
            target_tokens=tokens_per_pool,
            tokens_per_shard=400,
            repo_id="test/local",
            revision="deadbeef",
            license_id="ODC-By-1.0",
            source_parquets=[f"{name}_0.parquet"],
        )


def _mini_train_config(
    run_tag: str, *, precision: str = "fp32"
) -> tuple[TrainConfig, CurriculumConfig]:
    tcfg = TrainConfig(
        run_tag=run_tag,
        model="toy_12m",
        optimizer="polar5",
        adamw_lr=1.5e-3,
        muon_lr=3e-3,
        wd=0.1,
        grad_clip=1.0,
        schedule="dryrun",
        total_steps=6,
        warmup_steps=2,
        cooldown_start=4,
        precision=precision,  # type: ignore[arg-type]
        use_compile=False,
        attn_backend="sdpa",
        batch_tokens=64,
        micro_batch_2k=2,
        micro_batch_8k=1,
        eval_every=3,
        eval_batches=1,
        ckpt_every=3,
        pre_cooldown_step=4,
        ema_start=4,
        ema_every=1,
        ema_decay=0.95,
        seed=777,
        max_job_usd=1.0,
        spike_limit=20,
    )
    ccfg = CurriculumConfig(
        batch_tokens=64,
        t_short=16,
        b_short=4,
        t_long=32,
        b_long=2,
        phase1_steps=4,
        phase2_steps=0,
        phase3_steps=2,
        seed=777,
    )
    return tcfg, ccfg


@pytest.mark.cpu
def test_yaml_configs_parse_and_fingerprint() -> None:
    for fname in ("m03_dryrun.yaml", "arm0_dense_adamw.yaml", "arm1_dense_muon.yaml"):
        cfg = TrainConfig.from_yaml(REPO_ROOT / "configs" / fname)
        assert len(cfg.config_sha256()) == 64
        assert cfg.batch_tokens == 262_144
        assert cfg.total_steps > 0
        if "arm0" in fname:
            assert cfg.optimizer == "adamw"
            assert cfg.total_steps == 9537
            assert cfg.adamw_lr == 6e-4
            assert cfg.lr_status == "LOCKED_ADR_010"
        elif "arm1" in fname:
            assert cfg.optimizer == "polar5"
            assert cfg.total_steps == 9537
            assert cfg.adamw_lr == 6e-4
            assert cfg.muon_lr == 1.5e-3
            assert cfg.lr_status == "LOCKED_ADR_010"
        else:
            assert cfg.total_steps == 50
            assert cfg.ckpt_every == 25


def _run_resume_parity(tmp_path: Path, device: str) -> None:
    shards_root = tmp_path / "shards"
    _make_tiny_shards(shards_root, tokens_per_pool=1200)
    tcfg, ccfg = _mini_train_config(f"parity_{device}", precision="fp32")

    # Uninterrupted 6-step reference
    ref = Stage1Trainer(
        tcfg,
        shards_root=shards_root,
        run_dir=tmp_path / "ref",
        tokenizer_path=TOKENIZER_PATH,
        device=device,
        curriculum_config=ccfg,
    )
    ref.train()
    ref_logs = ref.logger.read_all()
    assert len(ref_logs) == 6
    assert (tmp_path / "ref" / "step_000004.pt").exists()
    assert (tmp_path / "ref" / "step_000006.pt").exists()
    assert (tmp_path / "ref" / "ema_final.pt").exists()

    # Split run: 3 steps -> atomic checkpoint -> brand-new trainer -> 3 steps
    part_a = Stage1Trainer(
        tcfg,
        shards_root=shards_root,
        run_dir=tmp_path / "res",
        tokenizer_path=TOKENIZER_PATH,
        device=device,
        curriculum_config=ccfg,
    )
    part_a.train(stop_after_steps=3)
    assert (tmp_path / "res" / "latest.pt").exists()

    part_b = Stage1Trainer(
        tcfg,
        shards_root=shards_root,
        run_dir=tmp_path / "res",
        tokenizer_path=TOKENIZER_PATH,
        device=device,
        curriculum_config=ccfg,
    )
    meta = part_b.resume(tmp_path / "res" / "latest.pt")
    assert meta["step"] == 3
    part_b.train()

    # Assert exact bit-identical weights, EMA, loader pointer, and step 4-6 losses.
    for (k, v_ref), (_, v_res) in zip(
        ref.model.state_dict().items(), part_b.model.state_dict().items(), strict=True
    ):
        assert torch.equal(v_ref.cpu(), v_res.cpu()), f"Model weight mismatch on {k}"

    assert part_b.loader.state_dict()["pools"] == ref.loader.state_dict()["pools"]
    assert part_b.ema.updates == ref.ema.updates
    assert ref.ema.shadow is not None and part_b.ema.shadow is not None
    for k in ref.ema.shadow:
        assert torch.equal(ref.ema.shadow[k], part_b.ema.shadow[k]), f"EMA mismatch on {k}"

    res_logs = part_b.logger.read_all()
    assert len(res_logs) == 6
    for idx in (3, 4, 5):
        assert res_logs[idx]["train_loss"] == ref_logs[idx]["train_loss"]
        assert res_logs[idx]["step"] == ref_logs[idx]["step"]
    print(
        f"\n[M03 Resume {device}] step4_6_losses="
        f"{[res_logs[i]['train_loss'] for i in (3, 4, 5)]} | bit_identical=True"
    )


@pytest.mark.cpu
def test_bit_identical_checkpoint_resume_cpu(tmp_path: Path) -> None:
    _run_resume_parity(tmp_path, "cpu")


@pytest.mark.sm75
def test_bit_identical_checkpoint_resume_sm75(tmp_path: Path) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.cuda.reset_peak_memory_stats()
    _run_resume_parity(tmp_path, "cuda")
    peak_mib = torch.cuda.max_memory_allocated() / (1024**2)
    assert peak_mib <= 3.5 * 1024
    print(f"[M03 Resume sm_75] peak_vram={peak_mib:.1f} MiB")


@pytest.mark.cpu
def test_watchdogs_nan_spikes_and_usd_emergency_ckpt(tmp_path: Path) -> None:
    # 1. NaN loss abort
    wd_nan = TrainingWatchdog(grad_clip=1.0, spike_limit=20)
    with pytest.raises(TrainingAbortError, match="Non-finite loss"):
        wd_nan.check_step(step=1, loss=float("nan"), grad_norm=0.5)

    # 2a. Normal early-training clipping (grad_norm=2.5 <= 5.0 * 1.0) must NOT abort.
    wd_normal = TrainingWatchdog(grad_clip=1.0, spike_limit=20, spike_multiplier=5.0)
    for s in range(30):
        wd_normal.check_step(step=s, loss=1.0, grad_norm=2.5)
    assert wd_normal.consecutive_spikes == 0

    # 2b. >20 consecutive genuine spikes (grad_norm > 5.0 * grad_clip) abort cleanly.
    wd_spike = TrainingWatchdog(grad_clip=1.0, spike_limit=20, spike_multiplier=5.0)
    for s in range(20):
        wd_spike.check_step(step=s, loss=1.0, grad_norm=6.0)
    with pytest.raises(TrainingAbortError, match="Consecutive gradient spikes"):
        wd_spike.check_step(step=20, loss=1.0, grad_norm=6.0)

    # Counter resets cleanly on a non-spike step (even if still clipped <= 5.0 * grad_clip).
    wd_reset = TrainingWatchdog(grad_clip=1.0, spike_limit=20, spike_multiplier=5.0)
    for s in range(15):
        wd_reset.check_step(step=s, loss=1.0, grad_norm=6.0)
    wd_reset.check_step(step=15, loss=1.0, grad_norm=2.5)
    assert wd_reset.consecutive_spikes == 0

    # 3. Fake-clock BudgetExceededError triggers emergency checkpoint in Stage1Trainer
    shards_root = tmp_path / "shards"
    _make_tiny_shards(shards_root, tokens_per_pool=600)
    tcfg, ccfg = _mini_train_config("usd_abort", precision="fp32")
    now = [0.0]

    def fake_clock() -> float:
        val = now[0]
        now[0] += 100.0  # cross $0.90 trip rapidly
        return val

    cw = CostWatchdog(max_job_usd=1.0, rate_per_sec=0.01, trip_fraction=0.90, clock=fake_clock)
    trainer = Stage1Trainer(
        tcfg,
        shards_root=shards_root,
        run_dir=tmp_path / "usd_run",
        tokenizer_path=TOKENIZER_PATH,
        device="cpu",
        curriculum_config=ccfg,
        cost_watchdog=cw,
    )
    with pytest.raises(BudgetExceededError):
        trainer.train()
    emergency_ckpts = list((tmp_path / "usd_run").glob("emergency_step_*.pt"))
    assert len(emergency_ckpts) == 1
    logs = trainer.logger.read_all()
    assert logs and "abort_reason" in logs[-1]


@pytest.mark.sm75
def test_bf16_autocast_keeps_activations_bf16_and_logits_fp32() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")

    from src.model import DenseTransformerLM, LoopedTransformerLM, toy_12m_config, toy_hero_config

    dev = torch.device("cuda")
    x_in = torch.randint(3, 128, (2, 16), device=dev)

    for model in (
        DenseTransformerLM(toy_12m_config()).to(dev),
        LoopedTransformerLM(toy_hero_config("loop_mup")).to(dev),
    ):
        seen: dict[str, torch.dtype] = {}
        blk0 = model.blocks[0] if hasattr(model, "blocks") else model.prelude_blocks[0]

        def _cap(name: str, store: dict[str, torch.dtype] = seen):
            def _h(_m, _inp, out):
                o = out[0] if isinstance(out, tuple) else out
                store[name] = o.dtype

            return _h

        hs = [
            blk0.attn_norm.register_forward_hook(_cap("attn_norm")),
            blk0.attn.q_norm.register_forward_hook(_cap("q_norm")),
            blk0.attn.rope.register_forward_hook(_cap("rope")),
            model.final_norm.register_forward_hook(_cap("final_norm")),
        ]
        try:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits, loss = model(x_in, targets=x_in)
        finally:
            for h in hs:
                h.remove()

        assert seen["attn_norm"] == torch.bfloat16
        assert seen["q_norm"] == torch.bfloat16
        assert seen["rope"] == torch.bfloat16
        assert seen["final_norm"] == torch.bfloat16
        assert logits.dtype == torch.float32
        assert loss is not None and loss.dtype == torch.float32


@pytest.mark.cpu
def test_eval_val_bpb_compiled_flex_block_mask_and_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import src.train.checkpoint as ckpt_mod
    from src.data.loader import ShardPool
    from src.model import DenseTransformerLM, toy_12m_config
    from src.train.checkpoint import eval_val_bpb

    shards_root = tmp_path / "shards"
    _make_tiny_shards(shards_root, tokens_per_pool=400)
    tok = verify_frozen_tokenizer(TOKENIZER_PATH)
    pool = ShardPool(shards_root / "fineweb_val")

    eager_model = DenseTransformerLM(toy_12m_config(attn_backend="sdpa"))
    eager_loss, eager_bpb = eval_val_bpb(
        eager_model,
        pool,
        tok,
        seq_len=16,
        batch_size=2,
        num_batches=2,
        device="cpu",
        precision="fp32",
    )

    # Simulate a compiled flex model wrapper: verify causal_block_mask is pre-built
    # and forwarded verbatim, while returning identical logits/metrics to eager.
    flex_model = DenseTransformerLM(toy_12m_config(attn_backend="flex"))
    flex_model.load_state_dict(eager_model.state_dict())
    sentinel_mask = object()
    monkeypatch.setattr(ckpt_mod, "build_causal_flex_block_mask", lambda **_kw: sentinel_mask)

    seen_masks: list[object] = []

    def fake_compiled_runner(inp: torch.Tensor, **kwargs: object) -> tuple[torch.Tensor, None]:
        assert "causal_block_mask" in kwargs
        seen_masks.append(kwargs["causal_block_mask"])
        return eager_model(inp, pos_id=kwargs["pos_id"], doc_id=kwargs["doc_id"])  # type: ignore[arg-type]

    comp_loss, comp_bpb = eval_val_bpb(
        flex_model,
        pool,
        tok,
        seq_len=16,
        batch_size=2,
        num_batches=2,
        device="cpu",
        precision="fp32",
        compiled_model=fake_compiled_runner,
    )
    assert len(seen_masks) == 2 and all(m is sentinel_mask for m in seen_masks)
    assert comp_loss == eager_loss
    assert comp_bpb == eager_bpb


@pytest.mark.sm75
def test_eval_val_bpb_torch_compile_parity_sm75(tmp_path: Path) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")

    from src.data.loader import ShardPool
    from src.model import DenseTransformerLM, toy_12m_config
    from src.train.checkpoint import eval_val_bpb

    shards_root = tmp_path / "shards"
    _make_tiny_shards(shards_root, tokens_per_pool=400)
    tok = verify_frozen_tokenizer(TOKENIZER_PATH)
    pool = ShardPool(shards_root / "fineweb_val")

    model = DenseTransformerLM(toy_12m_config(attn_backend="sdpa")).to("cuda")
    eager_loss, eager_bpb = eval_val_bpb(
        model,
        pool,
        tok,
        seq_len=32,
        batch_size=2,
        num_batches=2,
        device="cuda",
        precision="fp32",
    )
    compiled = torch.compile(model)
    comp_loss, comp_bpb = eval_val_bpb(
        model,
        pool,
        tok,
        seq_len=32,
        batch_size=2,
        num_batches=2,
        device="cuda",
        precision="fp32",
        compiled_model=compiled,
    )
    assert comp_loss == pytest.approx(eager_loss, rel=1e-5, abs=1e-5)
    assert comp_bpb == pytest.approx(eager_bpb, rel=1e-5, abs=1e-5)


@pytest.mark.cpu
def test_emergency_checkpoint_preserves_loader_step_and_resumes_exact(tmp_path: Path) -> None:
    shards_root = tmp_path / "shards"
    _make_tiny_shards(shards_root, tokens_per_pool=1200)
    tcfg, ccfg = _mini_train_config("emerg_exact", precision="fp32")

    # Uninterrupted 6-step reference
    ref = Stage1Trainer(
        tcfg,
        shards_root=shards_root,
        run_dir=tmp_path / "ref",
        tokenizer_path=TOKENIZER_PATH,
        device="cpu",
        curriculum_config=ccfg,
    )
    ref.train()
    ref_logs = ref.logger.read_all()

    # Trip BudgetExceededError right on step 4 (0-indexed step 3 -> 4th step).
    calls = [0]

    def clock_trip_at_4() -> float:
        calls[0] += 1
        return 100.0 if calls[0] >= 4 else 0.0

    cw = CostWatchdog(max_job_usd=1.0, rate_per_sec=0.01, trip_fraction=0.90, clock=clock_trip_at_4)
    part_a = Stage1Trainer(
        tcfg,
        shards_root=shards_root,
        run_dir=tmp_path / "run",
        tokenizer_path=TOKENIZER_PATH,
        device="cpu",
        curriculum_config=ccfg,
        cost_watchdog=cw,
    )
    with pytest.raises(BudgetExceededError):
        part_a.train()

    emerg_ckpts = list((tmp_path / "run").glob("emergency_step_*.pt"))
    assert len(emerg_ckpts) == 1
    ckpt_payload = torch.load(emerg_ckpts[0], map_location="cpu", weights_only=False)
    assert ckpt_payload["loader"]["step"] == ckpt_payload["step"]

    # Resume in fresh trainer and verify exact 1..6 continuity + weight parity.
    part_b = Stage1Trainer(
        tcfg,
        shards_root=shards_root,
        run_dir=tmp_path / "run",
        tokenizer_path=TOKENIZER_PATH,
        device="cpu",
        curriculum_config=ccfg,
    )
    part_b.resume(emerg_ckpts[0])
    res_b = part_b.train()
    assert res_b["step"] == 6
    logs_b = part_b.logger.read_all()
    assert [r["step"] for r in logs_b] == [1, 2, 3, 4, 5, 6]
    assert all("abort_reason" not in r for r in logs_b)
    for idx in range(6):
        assert logs_b[idx]["train_loss"] == ref_logs[idx]["train_loss"]
    for (k, v_ref), (_, v_res) in zip(
        ref.model.state_dict().items(), part_b.model.state_dict().items(), strict=True
    ):
        assert torch.equal(v_ref.cpu(), v_res.cpu()), f"Weight mismatch on {k}"


@pytest.mark.cpu
def test_legacy_off_by_one_checkpoint_and_dirty_jsonl_resume_clean(tmp_path: Path) -> None:
    import json
    import math

    shards_root = tmp_path / "shards"
    _make_tiny_shards(shards_root, tokens_per_pool=1200)
    tcfg, ccfg = _mini_train_config("legacy_off1", precision="fp32")

    part_a = Stage1Trainer(
        tcfg,
        shards_root=shards_root,
        run_dir=tmp_path / "run",
        tokenizer_path=TOKENIZER_PATH,
        device="cpu",
        curriculum_config=ccfg,
    )
    part_a.train(stop_after_steps=4)
    ckpt_path = tmp_path / "run" / "latest.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    # Inject legacy bug: loader.step == ckpt["step"] + 1
    ckpt["loader"]["step"] = ckpt["step"] + 1
    torch.save(ckpt, ckpt_path)

    # Inject dirty metrics.jsonl rows: abort_reason + duplicate step + future step 5
    metrics_path = tmp_path / "run" / "metrics.jsonl"
    with metrics_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"step": 4, "abort_reason": "legacy trip"}) + "\n")
        f.write(json.dumps({"step": 5, "train_loss": 9.99}) + "\n")

    part_b = Stage1Trainer(
        tcfg,
        shards_root=shards_root,
        run_dir=tmp_path / "run",
        tokenizer_path=TOKENIZER_PATH,
        device="cpu",
        curriculum_config=ccfg,
    )
    with pytest.warns(UserWarning, match="Legacy emergency checkpoint offset"):
        part_b.resume(ckpt_path)
    res_b = part_b.train()
    assert res_b["step"] == 6
    assert (tmp_path / "run" / "ema_final.pt").is_file()
    ema_eval = part_b.eval_ema_validation(seq_len=16)
    assert ema_eval is not None and math.isfinite(ema_eval[0]) and math.isfinite(ema_eval[1])

    logs_b = part_b.logger.read_all()
    assert [r["step"] for r in logs_b] == [1, 2, 3, 4, 5, 6]
    assert all("abort_reason" not in r for r in logs_b)


@pytest.mark.cpu
def test_arm1_to_arm4_spike_config_and_no_resume_jsonl_reset(tmp_path: Path) -> None:
    import json

    from src.train.logging_utils import JSONLLogger

    for fname, expected_cap in (
        ("arm1_dense_muon.yaml", 10.5),
        ("arm2_loop_lpt.yaml", 12.5),
        ("arm3_dense_engram.yaml", 12.5),
        ("arm4_hero_dualspine.yaml", 12.5),
    ):
        cfg = TrainConfig.from_yaml(REPO_ROOT / "configs" / fname)
        assert cfg.spike_limit == 50
        assert cfg.spike_multiplier == 10.0
        assert cfg.max_job_usd == expected_cap

    # Verify JSONLLogger.trim_after_step(0) cleanly resets leftover aborted metrics.jsonl.
    mpath = tmp_path / "metrics.jsonl"
    with mpath.open("w", encoding="utf-8") as f:
        f.write(json.dumps({"step": 1, "train_loss": 9.8}) + "\n")
        f.write(json.dumps({"step": 20, "abort_reason": "spike"}) + "\n")
    logger = JSONLLogger(mpath)
    removed = logger.trim_after_step(0)
    assert removed == 2
    assert logger.read_all() == []


@pytest.mark.cpu
def test_sigterm_deferred_flag_emergency_checkpoint_and_exact_resume(tmp_path: Path) -> None:
    import signal

    shards_root = tmp_path / "shards"
    _make_tiny_shards(shards_root, tokens_per_pool=1200)
    tcfg, ccfg = _mini_train_config("sigterm_exact", precision="fp32")

    # Uninterrupted 6-step reference
    ref = Stage1Trainer(
        tcfg,
        shards_root=shards_root,
        run_dir=tmp_path / "ref",
        tokenizer_path=TOKENIZER_PATH,
        device="cpu",
        curriculum_config=ccfg,
    )
    ref.train()
    ref_logs = ref.logger.read_all()

    def _custom_prev_handler(_signum: int, _frame: object) -> None:
        pass

    orig_handler = signal.signal(signal.SIGTERM, _custom_prev_handler)
    try:
        part_a = Stage1Trainer(
            tcfg,
            shards_root=shards_root,
            run_dir=tmp_path / "run",
            tokenizer_path=TOKENIZER_PATH,
            device="cpu",
            curriculum_config=ccfg,
        )

        # Raise SIGTERM during optimizer.step() on step 2 (0-indexed step 1).
        orig_opt_step = part_a.optimizer.step
        step_calls = [0]

        def _opt_step_with_sigterm() -> None:
            orig_opt_step()
            step_calls[0] += 1
            if step_calls[0] == 2:
                signal.raise_signal(signal.SIGTERM)

        part_a.optimizer.step = _opt_step_with_sigterm  # type: ignore[method-assign]
        res_a = part_a.train()

        # Verify previous SIGTERM handler was restored in finally:.
        assert signal.getsignal(signal.SIGTERM) is _custom_prev_handler
        assert res_a["stopped_early"] is True
        assert res_a["step"] == 2

        emerg_ckpts = list((tmp_path / "run").glob("emergency_sigterm_step_*.pt"))
        assert len(emerg_ckpts) == 1
        assert (tmp_path / "run" / "latest.pt").is_file()
        ckpt_payload = torch.load(emerg_ckpts[0], map_location="cpu", weights_only=False)
        assert ckpt_payload["loader"]["step"] == ckpt_payload["step"] == 2

        # Resume in fresh trainer and verify exact 1..6 continuity + bit-exact weights.
        part_b = Stage1Trainer(
            tcfg,
            shards_root=shards_root,
            run_dir=tmp_path / "run",
            tokenizer_path=TOKENIZER_PATH,
            device="cpu",
            curriculum_config=ccfg,
        )
        part_b.resume(tmp_path / "run" / "latest.pt")
        res_b = part_b.train()
        assert res_b["stopped_early"] is False
        assert res_b["step"] == 6
        logs_b = part_b.logger.read_all()
        assert [r["step"] for r in logs_b] == [1, 2, 3, 4, 5, 6]
        for idx in range(6):
            assert logs_b[idx]["train_loss"] == ref_logs[idx]["train_loss"]
        for (k, v_ref), (_, v_res) in zip(
            ref.model.state_dict().items(), part_b.model.state_dict().items(), strict=True
        ):
            assert torch.equal(v_ref.cpu(), v_res.cpu()), f"Weight mismatch on {k}"
    finally:
        signal.signal(signal.SIGTERM, orig_handler)


@pytest.mark.cpu
def test_save_checkpoint_writes_tmp_before_rotating_latest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.model import DenseTransformerLM, toy_12m_config
    from src.train.checkpoint import save_checkpoint

    model = DenseTransformerLM(toy_12m_config())
    run_dir = tmp_path / "ckpt_atomic"
    p1 = save_checkpoint(
        run_dir,
        model=model,
        optimizer=None,
        ema=None,
        loader=None,
        step=1,
        tokens_seen=128,
        config_sha="abc",
        git_sha="def",
    )
    assert p1.is_file()
    orig_bytes = p1.read_bytes()

    def _boom_save(_payload: object, _path: Path) -> None:
        raise RuntimeError("simulated SIGKILL mid-save")

    monkeypatch.setattr(torch, "save", _boom_save)
    with pytest.raises(RuntimeError, match="simulated SIGKILL"):
        save_checkpoint(
            run_dir,
            model=model,
            optimizer=None,
            ema=None,
            loader=None,
            step=2,
            tokens_seen=256,
            config_sha="abc",
            git_sha="def",
        )
    # latest.pt MUST still exist and remain byte-identical to step 1.
    assert (run_dir / "latest.pt").is_file()
    assert (run_dir / "latest.pt").read_bytes() == orig_bytes
    assert not (run_dir / "prev_latest.pt").exists()
