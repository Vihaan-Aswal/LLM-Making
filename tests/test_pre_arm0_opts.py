"""Exactness tests for Pre-Arm 0 cloud training optimizations (O(blocks) Flex masks,
return_logits=False, GPU compute_doc_pos_targets, Phase-3 bulk reads, os.link ckpt,
cached val_bpb, GPU TailEMA _foreach_lerp_)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.nn.attention.flex_attention import create_block_mask

from src.data.loader import (
    CurriculumConfig,
    CurriculumDataLoader,
    ShardPool,
    compute_doc_pos_targets,
    compute_doc_pos_targets_torch,
)
from src.data.shards import verify_frozen_tokenizer, write_pool_shards
from src.model import DenseTransformerLM, LoopedTransformerLM, toy_12m_config, toy_loop_config
from src.model.layers import build_causal_flex_block_mask
from src.model.looped import build_lpt_flex_block_mask
from src.optim.ema import CPUTailEMA
from src.train.checkpoint import build_val_cache, eval_val_bpb, save_checkpoint
from src.train.config import TrainConfig

REPO_ROOT = Path(__file__).resolve().parents[1]
TOKENIZER_PATH = REPO_ROOT / "artifacts" / "tokenizer" / "tokenizer.json"


def _make_doc_id_edge_cases(bsz: int = 4, seq_len: int = 512, device: str = "cpu") -> torch.Tensor:
    """Randomized packed multi-doc sequences covering all 128-token block boundary edge cases."""
    raw = torch.full((bsz, seq_len + 1), 10, dtype=torch.int64, device=device)
    # Row 0: single doc (no <|eos|>)
    # Row 1: <|eos|> right on 128-token block boundaries (127, 128, 255, 256, 383)
    for pos in (127, 128, 255, 256, 383):
        if pos < seq_len:
            raw[1, pos] = 2
    # Row 2: <|eos|> at token 0 and T-1 + multiple tiny docs inside one 128-token block
    raw[2, 0] = 2
    raw[2, seq_len - 1] = 2
    for pos in (5, 17, 33, 64, 99, 120, 200, 201, 450):
        if pos < seq_len:
            raw[2, pos] = 2
    # Row 3: random docs
    g = torch.Generator(device=device).manual_seed(2026)
    eos_mask = torch.rand((seq_len,), generator=g, device=device) < 0.02
    raw[3, :seq_len][eos_mask] = 2
    _inp, _tgt, doc_id, _pos = compute_doc_pos_targets(raw, eos_token_id=2)
    return doc_id


@pytest.mark.cpu
def test_causal_and_lpt_from_kv_blocks_match_reference_exact() -> None:
    bsz, seq_len, block_size = 4, 512, 128
    doc_id = _make_doc_id_edge_cases(bsz=bsz, seq_len=seq_len, device="cpu")

    # Causal mask parity
    def causal_mod(
        b: torch.Tensor, h: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor
    ) -> torch.Tensor:
        return (q_idx >= kv_idx) & (doc_id[b, q_idx] == doc_id[b, kv_idx])

    ref_c = create_block_mask(
        causal_mod,
        B=bsz,
        H=None,
        Q_LEN=seq_len,
        KV_LEN=seq_len,
        BLOCK_SIZE=block_size,
        device="cpu",
    )
    fast_c = build_causal_flex_block_mask(
        bsz=bsz, t_q=seq_len, t_k=seq_len, doc_id=doc_id, device=torch.device("cpu")
    )
    assert torch.equal(fast_c.kv_num_blocks, ref_c.kv_num_blocks)
    assert torch.equal(fast_c.kv_indices, ref_c.kv_indices)
    assert torch.equal(fast_c.full_kv_num_blocks, ref_c.full_kv_num_blocks)
    assert torch.equal(fast_c.full_kv_indices, ref_c.full_kv_indices)

    # LPT (w=128) mask parity
    lpt_w = 128

    def lpt_mod(
        b: torch.Tensor, h: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor
    ) -> torch.Tensor:
        in_shared = kv_idx < seq_len
        k_pos = torch.where(in_shared, kv_idx, kv_idx - seq_len)
        shared_ok = in_shared & (k_pos <= q_idx)
        local_ok = (~in_shared) & (k_pos <= q_idx) & ((q_idx - k_pos) < lpt_w)
        same_doc = doc_id[b, q_idx] == doc_id[b, k_pos]
        return (shared_ok | local_ok) & same_doc

    ref_l = create_block_mask(
        lpt_mod,
        B=bsz,
        H=None,
        Q_LEN=seq_len,
        KV_LEN=2 * seq_len,
        BLOCK_SIZE=block_size,
        device="cpu",
    )
    fast_l = build_lpt_flex_block_mask(
        bsz=bsz,
        t_q=seq_len,
        lpt_window=lpt_w,
        doc_id=doc_id,
        device=torch.device("cpu"),
    )
    assert torch.equal(fast_l.kv_num_blocks, ref_l.kv_num_blocks)
    assert torch.equal(fast_l.kv_indices, ref_l.kv_indices)
    assert torch.equal(fast_l.full_kv_num_blocks, ref_l.full_kv_num_blocks)
    assert torch.equal(fast_l.full_kv_indices, ref_l.full_kv_indices)


@pytest.mark.sm75
def test_flex_from_kv_blocks_fwd_bwd_zero_diff_sm75() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    from torch.nn.attention.flex_attention import create_block_mask, flex_attention

    dev = torch.device("cuda")
    bsz, n_q, n_kv, seq_len, d_head = 4, 4, 2, 256, 64
    doc_id = _make_doc_id_edge_cases(bsz=bsz, seq_len=seq_len, device="cuda")

    def causal_mod(
        b: torch.Tensor, h: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor
    ) -> torch.Tensor:
        return (q_idx >= kv_idx) & (doc_id[b, q_idx] == doc_id[b, kv_idx])

    ref_c = create_block_mask(
        causal_mod, B=bsz, H=None, Q_LEN=seq_len, KV_LEN=seq_len, BLOCK_SIZE=128, device=dev
    )
    fast_c = build_causal_flex_block_mask(
        bsz=bsz, t_q=seq_len, t_k=seq_len, doc_id=doc_id, device=dev
    )
    assert torch.equal(fast_c.kv_num_blocks, ref_c.kv_num_blocks)
    assert torch.equal(fast_c.full_kv_num_blocks, ref_c.full_kv_num_blocks)

    flex_fn = torch.compile(flex_attention)
    torch.manual_seed(0)
    q = torch.randn(bsz, n_q, seq_len, d_head, device=dev, dtype=torch.float32, requires_grad=True)
    k = torch.randn(bsz, n_kv, seq_len, d_head, device=dev, dtype=torch.float32, requires_grad=True)
    v = torch.randn(bsz, n_kv, seq_len, d_head, device=dev, dtype=torch.float32, requires_grad=True)

    out_ref = flex_fn(q, k, v, block_mask=ref_c, enable_gqa=True)
    g_out = torch.randn_like(out_ref)
    out_ref.backward(g_out)
    dq_ref, dk_ref, dv_ref = q.grad.clone(), k.grad.clone(), v.grad.clone()
    q.grad = k.grad = v.grad = None

    out_fast = flex_fn(q, k, v, block_mask=fast_c, enable_gqa=True)
    out_fast.backward(g_out)
    assert (out_fast - out_ref).abs().max().item() == 0.0
    assert (q.grad - dq_ref).abs().max().item() == 0.0
    assert (k.grad - dk_ref).abs().max().item() == 0.0
    assert (v.grad - dv_ref).abs().max().item() == 0.0


@pytest.mark.cpu
def test_return_logits_false_exact_loss_and_grads() -> None:
    torch.manual_seed(123)
    x = torch.randint(3, 128, (2, 24))
    tgt = x.clone()
    tgt[:, 0] = -100

    for model in (
        DenseTransformerLM(toy_12m_config(attn_backend="sdpa")),
        LoopedTransformerLM(toy_loop_config("loop_mup", attn_backend="sdpa")),
    ):
        model.zero_grad(set_to_none=True)
        logits, loss_ref = model(x, targets=tgt, return_logits=True)
        assert logits is not None and logits.dtype == torch.float32
        assert loss_ref is not None
        loss_ref.backward()
        ref_grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}

        model.zero_grad(set_to_none=True)
        logits_none, loss_fast = model(x, targets=tgt, return_logits=False)
        assert logits_none is None
        assert loss_fast is not None and torch.equal(loss_fast, loss_ref)
        loss_fast.backward()
        for n, p in model.named_parameters():
            if n in ref_grads:
                assert torch.equal(p.grad, ref_grads[n]), f"Grad mismatch on {n}"


@pytest.mark.sm75
def test_compute_doc_pos_targets_gpu_matches_cpu_bit_exact() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")

    raw_cpu = torch.tensor(
        [
            [2, 5, 6, 7, 2, 2, 8, 9, 2],  # eos at 0, consecutive eos, eos at T-1
            [10, 11, 12, 13, 14, 15, 16, 17, 18],  # no eos
            [3, 4, 2, 5, 6, 2, 7, 8, 9],  # mixed docs
        ],
        dtype=torch.uint16,
    )
    cpu_out = compute_doc_pos_targets(raw_cpu, eos_token_id=2)
    gpu_out = compute_doc_pos_targets_torch(raw_cpu.to("cuda"), eos_token_id=2)
    for c_t, g_t in zip(cpu_out, gpu_out, strict=True):
        assert torch.equal(c_t, g_t.cpu())


@pytest.mark.cpu
def test_phase3_bulk_reads_match_sequential_exact(tmp_path: Path) -> None:
    rng = np.random.default_rng(77)
    for pool in ("fineweb_train", "anneal_math", "anneal_synth", "anneal_code"):
        d = tmp_path / pool
        d.mkdir(parents=True, exist_ok=True)
        toks = rng.integers(3, 500, size=2048, dtype=np.uint16)
        toks[::17] = 2
        toks.tofile(d / "shard_0000.bin")
        manifest = {
            "pool_name": pool,
            "total_tokens": 2048,
            "shards": [{"filename": "shard_0000.bin", "token_count": 2048}],
        }
        (d / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    ccfg = CurriculumConfig(
        batch_tokens=128,
        t_short=16,
        b_short=8,
        t_long=16,
        b_long=8,
        phase1_steps=0,
        phase2_steps=0,
        phase3_steps=4,
        seed=99,
    )
    # Reference: manual per-row sequential reads with identical RNG & pool order.
    ref_loader = CurriculumDataLoader(tmp_path, ccfg, return_raw_u16=False)
    bulk_loader = CurriculumDataLoader(tmp_path, ccfg, return_raw_u16=True)

    # Run reference step 0 manually using read_seq_into_u16
    phase, bsz, slen = ccfg.step_shape(0)
    assert phase == 3
    pnames = ref_loader._plan_cooldown_pools(bsz)
    ref_u16 = np.empty((bsz, slen + 1), dtype=np.uint16)
    for i, nm in enumerate(pnames):
        ref_loader.pools[nm].read_seq_into_u16(slen, ref_u16[i])

    bulk_batch = bulk_loader.next_batch()
    assert bulk_batch["pool_names"] == pnames
    assert np.array_equal(bulk_batch["raw_u16"].numpy(), ref_u16)
    assert bulk_loader.state_dict()["pools"] == {
        nm: pool.state_dict() for nm, pool in ref_loader.pools.items()
    }


@pytest.mark.cpu
def test_save_checkpoint_milestone_hardlink(tmp_path: Path) -> None:
    model = DenseTransformerLM(toy_12m_config(attn_backend="sdpa"))
    m_path = save_checkpoint(
        tmp_path / "run",
        model=model,
        optimizer=None,
        ema=None,
        loader=None,
        step=8106,
        tokens_seen=123456,
        config_sha="abc",
        git_sha="def",
        milestone_name="step_008106.pt",
    )
    latest_path = tmp_path / "run" / "latest.pt"
    assert m_path.is_file() and latest_path.is_file()
    assert os.stat(m_path).st_ino == os.stat(latest_path).st_ino


@pytest.mark.cpu
def test_cached_eval_val_bpb_exact_parity(tmp_path: Path) -> None:
    tok = verify_frozen_tokenizer(TOKENIZER_PATH)
    docs = (f"def fn_{i}(x): return x * {i} + 42\n" for i in range(200))
    write_pool_shards(
        pool_name="fineweb_val",
        doc_iterator=docs,
        tokenizer=tok,
        out_root=tmp_path,
        target_tokens=800,
        tokens_per_shard=400,
        repo_id="test/local",
        revision="deadbeef",
        license_id="ODC-By-1.0",
        source_parquets=["val_0.parquet"],
    )
    pool = ShardPool(tmp_path / "fineweb_val")
    model = DenseTransformerLM(toy_12m_config(attn_backend="sdpa"))

    ref_loss, ref_bpb = eval_val_bpb(
        model, pool, tok, seq_len=16, batch_size=2, num_batches=2, device="cpu", precision="fp32"
    )
    cache = build_val_cache(
        model, pool, tok, seq_len=16, batch_size=2, num_batches=2, device="cpu"
    )
    fast_loss, fast_bpb = eval_val_bpb(
        model,
        pool,
        tok,
        seq_len=16,
        batch_size=2,
        num_batches=2,
        device="cpu",
        precision="fp32",
        val_cache=cache,
    )
    assert fast_loss == ref_loss
    assert fast_bpb == ref_bpb


@pytest.mark.sm75
def test_gpu_tail_ema_foreach_lerp_parity_sm75() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    model_cpu = DenseTransformerLM(toy_12m_config(attn_backend="sdpa"))
    model_gpu = DenseTransformerLM(toy_12m_config(attn_backend="sdpa")).to("cuda")
    model_gpu.load_state_dict(model_cpu.state_dict())

    ema_cpu = CPUTailEMA(start_step=1, update_every=1, decay=0.9, use_gpu_shadow=False)
    ema_gpu = CPUTailEMA(start_step=1, update_every=1, decay=0.9, use_gpu_shadow=True)

    ema_cpu.maybe_update(model_cpu, 1)
    ema_gpu.maybe_update(model_gpu, 1)
    with torch.no_grad():
        for p_c, p_g in zip(model_cpu.parameters(), model_gpu.parameters(), strict=True):
            delta = torch.randn_like(p_c) * 0.05
            p_c.add_(delta)
            p_g.add_(delta.to("cuda"))
    ema_cpu.maybe_update(model_cpu, 2)
    ema_gpu.maybe_update(model_gpu, 2)

    exp_c = ema_cpu.export_state_dict()
    exp_g = ema_gpu.export_state_dict()
    for k in exp_c:
        assert exp_g[k].device.type == "cpu"
        assert (exp_c[k] - exp_g[k]).abs().max().item() < 1e-6


@pytest.mark.cpu
def test_arm_yamls_preserve_mb32_8_and_set_ckpt_every_3000() -> None:
    for fname in (
        "arm0_dense_adamw.yaml",
        "arm1_dense_muon.yaml",
        "arm2_loop_lpt.yaml",
        "arm3_dense_engram.yaml",
        "arm4_hero_dualspine.yaml",
    ):
        cfg = TrainConfig.from_yaml(REPO_ROOT / "configs" / fname)
        assert cfg.micro_batch_2k == 32
        assert cfg.micro_batch_8k == 8
        assert cfg.ckpt_every == 3000


@pytest.mark.cpu
def test_final_step_eval_and_ema_validation(tmp_path: Path) -> None:
    import math

    from src.train.trainer import Stage1Trainer

    tok = verify_frozen_tokenizer(TOKENIZER_PATH)
    for pool_name in ("fineweb_train", "fineweb_val"):
        docs = (f"[{pool_name}] def f_{i}(x): return x + {i}\n" for i in range(200))
        write_pool_shards(
            pool_name=pool_name,
            doc_iterator=docs,
            tokenizer=tok,
            out_root=tmp_path / "shards",
            target_tokens=800,
            tokens_per_shard=400,
            repo_id="test/local",
            revision="deadbeef",
            license_id="ODC-By-1.0",
            source_parquets=[f"{pool_name}_0.parquet"],
        )

    tcfg = TrainConfig(
        run_tag="final_eval_ema_test",
        model="toy_12m",
        optimizer="adamw",
        adamw_lr=6e-4,
        schedule="dryrun",
        total_steps=5,
        warmup_steps=1,
        cooldown_start=3,
        precision="fp32",
        use_compile=False,
        attn_backend="sdpa",
        batch_tokens=64,
        micro_batch_2k=2,
        micro_batch_8k=2,
        eval_every=4,  # 5 % 4 != 0 -> must still eval raw val_bpb at step 5!
        eval_batches=1,
        ckpt_every=0,
        pre_cooldown_step=99,
        ema_start=3,
        ema_every=1,
        ema_decay=0.9,
    )
    ccfg = CurriculumConfig(
        batch_tokens=64,
        t_short=16,
        b_short=4,
        t_long=16,
        b_long=4,
        phase1_steps=5,
        phase2_steps=0,
        phase3_steps=0,
        seed=123,
    )
    trainer = Stage1Trainer(
        tcfg,
        shards_root=tmp_path / "shards",
        run_dir=tmp_path / "run",
        tokenizer_path=TOKENIZER_PATH,
        device="cpu",
        curriculum_config=ccfg,
    )
    res = trainer.train()
    assert res["last_val_step"] == 5
    assert res["last_val_bpb"] is not None and math.isfinite(res["last_val_bpb"])
    ema_res = trainer.eval_ema_validation(seq_len=16)
    assert ema_res is not None
    assert math.isfinite(ema_res[0]) and math.isfinite(ema_res[1])
