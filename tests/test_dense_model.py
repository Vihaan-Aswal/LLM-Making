"""Unit & local GTX 1650 Ti (sm_75) invariant tests for DenseTransformerLM (M04)."""

from __future__ import annotations

import math
import time

import pytest
import torch
import torch.nn as nn

from src.data.loader import compute_doc_pos_targets
from src.model import (
    DenseTransformerLM,
    KVCache,
    ModelConfig,
    arm0_dense_config,
    toy_12m_config,
)


@pytest.mark.cpu
def test_arm0_param_accounting_and_split_invariants() -> None:
    cfg = arm0_dense_config()
    torch.manual_seed(0)
    # Build on meta device? We want to check init std too, so build normally on CPU.
    model = DenseTransformerLM(cfg)
    bd = model.param_count_breakdown()

    assert bd["total_unique"] == 111_700_736
    assert bd["non_emb"] == 99_117_824
    assert bd["per_layer"] == 6_194_816
    assert bd["wte"] == 12_582_912
    assert bd["final_norm"] == 768
    assert bd["qk_norm"] == 16 * 128

    # Weight tying: zero separate lm_head parameter tensor.
    assert not hasattr(model, "lm_head")

    # Every nn.Linear must be bias-free with exact split shapes (no fused QKV/SwiGLU).
    for i, block in enumerate(model.blocks):
        assert block.attn.w_q.weight.shape == (768, 768)
        assert block.attn.w_k.weight.shape == (192, 768)
        assert block.attn.w_v.weight.shape == (192, 768)
        assert block.attn.w_o.weight.shape == (768, 768)
        assert block.mlp.w_gate.weight.shape == (2048, 768)
        assert block.mlp.w_up.weight.shape == (2048, 768)
        assert block.mlp.w_down.weight.shape == (768, 2048)
        for mod in block.modules():
            if isinstance(mod, nn.Linear):
                assert mod.bias is None, f"Layer {i} has biased Linear: {mod}"

    # Verify residual projection init std ≈ 0.02 / sqrt(2 * 16).
    expected_resid_std = 0.02 / math.sqrt(2.0 * cfg.init_depth)
    measured_wo_std = model.blocks[0].attn.w_o.weight.std().item()
    measured_wd_std = model.blocks[0].mlp.w_down.weight.std().item()
    assert measured_wo_std == pytest.approx(expected_resid_std, rel=0.05)
    assert measured_wd_std == pytest.approx(expected_resid_std, rel=0.05)

    # Analytic BF16 KV cache bytes/token.
    assert KVCache.analytic_bytes_per_token(cfg, torch.bfloat16) == 12_288
    print(f"\n[M04 Arm0 breakdown] {bd}")
    print(f"[M04 Toy breakdown]  {DenseTransformerLM(toy_12m_config()).param_count_breakdown()}")


@pytest.mark.cpu
def test_intra_document_isolation_fwd_and_bwd() -> None:
    torch.manual_seed(42)
    cfg = ModelConfig(
        vocab_size=256,
        n_layers=2,
        d_model=64,
        d_ff=128,
        n_q_heads=4,
        n_kv_heads=1,
        d_head=16,
        partial_rotary_factor=0.25,
        rope_theta=100_000.0,
        init_depth=2,
    )
    model = DenseTransformerLM(cfg)
    model.eval()

    # Packed 2-doc sequence: doc0=[10,11,12,13,2], doc1=[20,21,22,23,24] (+ target 25)
    raw_a = torch.tensor([[10, 11, 12, 13, 2, 20, 21, 22, 23, 24, 25]], dtype=torch.int64)
    raw_b = raw_a.clone()
    raw_b[:, :4] = torch.tensor([[90, 91, 92, 93]], dtype=torch.int64)  # perturb doc0 completely

    inp_a, _tgt_a, doc_a, pos_a = compute_doc_pos_targets(raw_a, eos_token_id=2)
    inp_b, _tgt_b, doc_b, pos_b = compute_doc_pos_targets(raw_b, eos_token_id=2)
    assert doc_a[0].tolist() == [0, 0, 0, 0, 0, 1, 1, 1, 1, 1]
    assert pos_a[0].tolist() == [0, 1, 2, 3, 4, 0, 1, 2, 3, 4]

    with torch.no_grad():
        logits_a, _ = model(inp_a, pos_id=pos_a, doc_id=doc_a)
        logits_b, _ = model(inp_b, pos_id=pos_b, doc_id=doc_b)
    fwd_diff = (logits_a[:, 5:, :] - logits_b[:, 5:, :]).abs().max().item()
    assert fwd_diff < 1e-6, f"Forward cross-EOS bleed: max_diff={fwd_diff}"

    # Backward check: gradient of loss over doc1 w.r.t. doc0 embeddings MUST be exact 0.0.
    emb = model.wte(inp_a).detach().requires_grad_(True)
    x = emb
    for block in model.blocks:
        x = block(x, pos_id=pos_a, doc_id=doc_a)
    logits = torch.nn.functional.linear(model.final_norm(x), model.wte.weight).float()
    loss_doc1 = logits[:, 5:, :].sum()
    loss_doc1.backward()
    assert emb.grad is not None
    grad_bleed = emb.grad[:, :5, :].abs().max().item()
    assert grad_bleed == 0.0, f"Backward cross-EOS bleed: max_grad={grad_bleed}"
    print(f"\n[M04 Cross-EOS] fwd_max_diff={fwd_diff:.2e} | bwd_doc0_grad_max={grad_bleed:.2e}")


def _run_kv_cache_parity(device: str) -> float:
    torch.manual_seed(7)
    cfg = toy_12m_config()
    model = DenseTransformerLM(cfg).to(device=device, dtype=torch.float32)
    model.eval()

    bsz, t_prefill, t_decode = 2, 20, 12
    t_total = t_prefill + t_decode
    ids = torch.randint(3, cfg.vocab_size, (bsz, t_total), device=device)

    with torch.no_grad():
        logits_par, _ = model(ids)

        cache = model.make_kv_cache(
            batch_size=bsz, max_seq_len=t_total, dtype=torch.float32, device=device
        )
        logits_pre, _ = model(ids[:, :t_prefill], kv_cache=cache)
        chunks = [logits_pre]
        for step in range(t_prefill, t_total):
            lg, _ = model(ids[:, step : step + 1], kv_cache=cache)
            chunks.append(lg)
        logits_inc = torch.cat(chunks, dim=1)

    max_diff = (logits_par - logits_inc).abs().max().item()
    assert max_diff < 1e-4, f"KV-cache parity failed on {device}: max_diff={max_diff}"
    return max_diff


@pytest.mark.cpu
def test_kv_cache_parity_cpu() -> None:
    diff = _run_kv_cache_parity("cpu")
    print(f"\n[M04 KV parity CPU FP32] max_abs_diff={diff:.2e}")


@pytest.mark.sm75
def test_kv_cache_parity_sm75() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.cuda.reset_peak_memory_stats()
    diff = _run_kv_cache_parity("cuda")
    peak_mib = torch.cuda.max_memory_allocated() / (1024**2)
    assert peak_mib <= 3.5 * 1024
    print(f"\n[M04 KV parity sm_75 FP32] max_abs_diff={diff:.2e} | peak={peak_mib:.1f} MiB")


@pytest.mark.sm75
def test_torch_compile_parity_sm75_and_12q3kv() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.manual_seed(11)
    torch.cuda.reset_peak_memory_stats()

    for label, cfg in [
        ("toy_12m", toy_12m_config()),
        (
            "gqa_12q3kv_1L",
            ModelConfig(
                vocab_size=16_384,
                n_layers=1,
                d_model=768,
                d_ff=2048,
                n_q_heads=12,
                n_kv_heads=3,
                d_head=64,
                partial_rotary_factor=0.25,
                rope_theta=100_000.0,
                init_depth=1,
            ),
        ),
    ]:
        eager = DenseTransformerLM(cfg).to(device="cuda", dtype=torch.float32)
        compiled = torch.compile(eager)
        ids = torch.randint(3, cfg.vocab_size, (2, 64), device="cuda")
        targets = torch.randint(3, cfg.vocab_size, (2, 64), device="cuda")

        logits_e, loss_e = eager(ids, targets=targets)
        loss_e.backward()
        grad_e = eager.blocks[0].attn.w_q.weight.grad.detach().clone()
        eager.zero_grad(set_to_none=True)

        logits_c, loss_c = compiled(ids, targets=targets)
        loss_c.backward()
        grad_c = eager.blocks[0].attn.w_q.weight.grad.detach().clone()

        logit_diff = (logits_e - logits_c).abs().max().item()
        loss_diff = abs(loss_e.item() - loss_c.item())
        grad_diff = (grad_e - grad_c).abs().max().item()
        assert logit_diff < 1e-4, f"{label} logit_diff={logit_diff}"
        assert loss_diff < 1e-4, f"{label} loss_diff={loss_diff}"
        assert grad_diff < 1e-3, f"{label} grad_diff={grad_diff}"
        print(
            f"\n[M04 compile {label} sm_75 FP32] logit_diff={logit_diff:.2e} "
            f"| loss_diff={loss_diff:.2e} | grad_diff={grad_diff:.2e}"
        )

    peak_mib = torch.cuda.max_memory_allocated() / (1024**2)
    assert peak_mib <= 3.5 * 1024


@pytest.mark.sm75
def test_toy_12m_overfit_one_batch_sm75() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.manual_seed(0)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    cfg = toy_12m_config()
    model = DenseTransformerLM(cfg).to(device="cuda", dtype=torch.float32)
    optim = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.0)

    # Packed 2-doc batch using M02 doc_id/pos_id/targets convention (B=4, T=128).
    bsz, seq_len = 4, 128
    raw = torch.randint(3, 512, (bsz, seq_len + 1), device="cuda")
    raw[:, 63] = 2  # <|eos|> boundary inside every row
    input_ids, targets, doc_ids, pos_ids = compute_doc_pos_targets(raw, eos_token_id=2)

    t0 = time.perf_counter()
    start_loss = 0.0
    final_loss = float("inf")
    steps_run = 0
    max_steps = 120

    for step in range(1, max_steps + 1):
        optim.zero_grad(set_to_none=True)
        _logits, loss = model(input_ids, pos_id=pos_ids, doc_id=doc_ids, targets=targets)
        assert loss is not None and torch.isfinite(loss)
        if step == 1:
            start_loss = float(loss.item())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optim.step()
        final_loss = float(loss.item())
        steps_run = step
        if final_loss < 0.04:
            break

    torch.cuda.synchronize()
    elapsed_s = time.perf_counter() - t0
    peak_mib = torch.cuda.max_memory_allocated() / (1024**2)

    print(
        f"\n[M04 12M Overfit sm_75 FP32] start_ce={start_loss:.4f} | final_ce={final_loss:.4f} "
        f"| steps={steps_run} | elapsed={elapsed_s:.2f}s | peak_vram={peak_mib:.1f} MiB"
    )
    assert final_loss < 0.05
    assert peak_mib <= 3.5 * 1024
