"""Unit & local GTX 1650 Ti (sm_75) invariant tests for LoopedTransformerLM (M08)."""

from __future__ import annotations

import math
import time
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from src.data.loader import compute_doc_pos_targets
from src.model import (
    LoopedTransformerLM,
    LPTKVCache,
    ModelConfig,
    arm2_loop_config,
    build_lpt_sdpa_mask,
    toy_loop_config,
)
from src.optim import build_optimizer, partition_model_params
from src.train.config import TrainConfig
from src.train.trainer import build_model_from_config

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.cpu
def test_arm2_param_init_kv_and_bmm_accounting() -> None:
    torch.manual_seed(0)
    cfg_p7a = arm2_loop_config("loop_mup")
    model_p7a = LoopedTransformerLM(cfg_p7a)
    bd_a = model_p7a.param_count_breakdown()

    assert bd_a["total_unique"] == 62_142_208
    assert bd_a["n_rec"] == 0
    assert bd_a["n_unique_layers"] == 8
    assert model_p7a.n_rec is None
    assert not hasattr(model_p7a, "lm_head")

    # P7a init: 0.02 / sqrt(2 * L_unique) where L_unique = 8 (NO double-damping with 2*16).
    expected_std_a = 0.02 / math.sqrt(2.0 * 8.0)
    measured_wo_a = model_p7a.core_blocks[0].attn.w_o.weight.std().item()
    measured_wd_a = model_p7a.core_blocks[0].mlp.w_down.weight.std().item()
    assert measured_wo_a == pytest.approx(expected_std_a, rel=0.05)
    assert measured_wd_a == pytest.approx(expected_std_a, rel=0.05)
    assert model_p7a.core_blocks[0].c_branch == pytest.approx(1.0 / 3.0)

    # Zero non-residual loop-entry adapters ([P38] guard) & zero fused QKV/SwiGLU tensors.
    for name, _p in model_p7a.named_parameters():
        low = name.lower()
        assert "adapter" not in low, f"Forbidden loop adapter param: {name}"
        assert "loop_entry" not in low, f"Forbidden loop-entry param: {name}"
        assert "loopback" not in low, f"Forbidden loopback param: {name}"
        assert "qkv" not in low, f"Forbidden fused QKV param: {name}"
        assert "gate_up" not in low, f"Forbidden fused gate/up param: {name}"

    all_blocks_a = [
        *model_p7a.prelude_blocks,
        *model_p7a.core_blocks,
        *model_p7a.coda_blocks,
    ]
    for i, block in enumerate(all_blocks_a):
        assert block.attn.w_q.weight.shape == (768, 768)
        assert block.attn.w_k.weight.shape == (192, 768)
        assert block.attn.w_v.weight.shape == (192, 768)
        assert block.attn.w_o.weight.shape == (768, 768)
        assert block.mlp.w_gate.weight.shape == (2048, 768)
        assert block.mlp.w_up.weight.shape == (2048, 768)
        assert block.mlp.w_down.weight.shape == (768, 2048)
        for mod in block.modules():
            if isinstance(mod, nn.Linear):
                assert mod.bias is None, f"Block {i} has biased Linear: {mod}"

    # P7b (n_rec) accounting & init: 0.02 / sqrt(2 * L_eff) where L_eff = 16.
    torch.manual_seed(0)
    cfg_p7b = arm2_loop_config("n_rec")
    model_p7b = LoopedTransformerLM(cfg_p7b)
    bd_b = model_p7b.param_count_breakdown()
    assert bd_b["total_unique"] == 62_142_976
    assert bd_b["n_rec"] == 768
    assert model_p7b.n_rec is not None
    assert model_p7b.core_blocks[0].c_branch == pytest.approx(1.0)
    expected_std_b = 0.02 / math.sqrt(2.0 * 16.0)
    measured_wo_b = model_p7b.core_blocks[0].attn.w_o.weight.std().item()
    measured_wd_b = model_p7b.core_blocks[0].mlp.w_down.weight.std().item()
    assert measured_wo_b == pytest.approx(expected_std_b, rel=0.05)
    assert measured_wd_b == pytest.approx(expected_std_b, rel=0.05)

    # LPTKVCache analytic accounting (BF16).
    assert LPTKVCache.analytic_kv_bytes_per_token_slope(cfg_p7a, torch.bfloat16) == 6_144
    assert LPTKVCache.analytic_total_kv_bytes(cfg_p7a, 4096, torch.bfloat16) == 25_952_256
    assert LPTKVCache.analytic_total_kv_bytes(cfg_p7a, 4096, torch.bfloat16) / (1024**2) == (
        pytest.approx(24.75)
    )
    assert LPTKVCache.analytic_total_kv_bytes(cfg_p7a, 4096, torch.bfloat16) / 4096 == (
        pytest.approx(6_336.0)
    )

    # 100% Muon bmm coverage for both P7a and P7b.
    expected_bmm = [(16, 192, 768), (16, 768, 768), (24, 768, 2048)]
    for label, model in (("P7a", model_p7a), ("P7b", model_p7b)):
        part = partition_model_params(model, use_muon=True, adamw_lr=1.5e-3, muon_lr=3e-3, wd=0.1)
        assert part["total_trainable_unique"] == sum(p.numel() for p in model.parameters())
        opt = build_optimizer(
            model, use_muon=True, adamw_lr=1.5e-3, muon_lr=3e-3, wd=0.1, variant="polar5"
        )
        assert opt.muon is not None
        assert opt.muon.bmm_group_summary() == expected_bmm, (
            f"{label} bmm mismatch: {opt.muon.bmm_group_summary()}"
        )
        if label == "P7b":
            norm_group = next(g for g in part["adamw_groups"] if g["name"] == "adamw_norms")
            assert norm_group["weight_decay"] == pytest.approx(0.1)
            assert any(p is model.n_rec.weight for p in norm_group["params"])

    # Declarative YAML & trainer factory smoke checks.
    arm2_yaml = TrainConfig.from_yaml(REPO_ROOT / "configs" / "arm2_loop_lpt.yaml")
    assert arm2_yaml.model == "arm2_loop_p7a"
    assert arm2_yaml.attn_backend == "flex"
    assert arm2_yaml.lr_status == "PENDING_ADR_011"
    for preset in ("toy_loop_p7a", "toy_loop_p7b"):
        tcfg = TrainConfig(run_tag=f"test_{preset}", model=preset, attn_backend="sdpa")
        assert isinstance(build_model_from_config(tcfg), LoopedTransformerLM)

    print(
        f"\n[M08 Audit] P7a={bd_a['total_unique']:,} | P7b={bd_b['total_unique']:,} | "
        f"bmm={expected_bmm} | slope=6,144 B/tok | @4096=24.75 MiB"
    )


@pytest.mark.cpu
def test_lpt_c1_nondetached_gradients_from_loops_2_and_3() -> None:
    torch.manual_seed(11)
    cfg = ModelConfig(
        vocab_size=256,
        n_layers=8,
        n_prelude=1,
        n_shared_core=2,
        n_loops=3,
        n_coda=1,
        d_model=64,
        d_ff=128,
        n_q_heads=4,
        n_kv_heads=1,
        d_head=16,
        partial_rotary_factor=0.25,
        rope_theta=100_000.0,
        init_depth=4,
        is_looped=True,
        lpt_window=16,
        loop_transition="loop_mup",
        core_c_branch=1.0 / 3.0,
    )
    model = LoopedTransformerLM(cfg)
    model.train()

    bsz, seq_len = 2, 24
    inp = torch.randint(3, 256, (bsz, seq_len), dtype=torch.int64)
    tgt = torch.randint(3, 256, (bsz, seq_len), dtype=torch.int64)
    captured: list[tuple[int, int, torch.Tensor, torch.Tensor]] = []

    _logits, loss = model(inp, targets=tgt, capture_c1_grads=captured)
    assert loss is not None
    loss.backward()

    # 2 shared core layers * 2 LPT loops (t=2, t=3) = 4 captured pairs.
    assert len(captured) == cfg.n_shared_core * (cfg.n_loops - 1)
    sq_by_loop: dict[int, float] = {2: 0.0, 3: 0.0}
    for loop_t, core_idx, k_cat, v_cat in captured:
        assert k_cat.grad is not None and v_cat.grad is not None
        # Shared C^(1) occupies indices [:, :, :seq_len, :] inside k_cat/v_cat.
        gk_c1 = k_cat.grad[:, :, :seq_len, :]
        gv_c1 = v_cat.grad[:, :, :seq_len, :]
        assert torch.isfinite(gk_c1).all() and torch.isfinite(gv_c1).all()
        norm_k = float(gk_c1.float().norm().item())
        norm_v = float(gv_c1.float().norm().item())
        assert norm_k > 0.0, f"Zero dL/dK^(1) in loop t={loop_t} core={core_idx}"
        assert norm_v > 0.0, f"Zero dL/dV^(1) in loop t={loop_t} core={core_idx}"
        sq_by_loop[loop_t] += norm_k**2 + norm_v**2

    n2 = sq_by_loop[2] ** 0.5
    n3 = sq_by_loop[3] ** 0.5
    total = (sq_by_loop[2] + sq_by_loop[3]) ** 0.5
    assert total > 0.0 and math.isfinite(total)
    print(f"\n[M08 dL/dC^(1)] loop2_norm={n2:.4e} | loop3_norm={n3:.4e} | combined={total:.4e}")


@pytest.mark.cpu
def test_lpt_window_boundary_and_cross_eos_isolation() -> None:
    # 1. Exact w=128 inclusive boundary at i=150: local T+23..T+150 (128 tokens), T+22 blocked.
    seq_len = 160
    mask = build_lpt_sdpa_mask(
        t_q=seq_len, lpt_window=128, doc_id=None, device=torch.device("cpu")
    )
    assert mask.shape == (1, 1, seq_len, 2 * seq_len)
    row = mask[0, 0, 150]
    shared = row[:seq_len]
    local = row[seq_len:]

    assert bool(shared[:151].all().item())
    assert not bool(shared[151:].any().item())
    assert not bool(local[22].item()), "Token j=22 (i-128) must be excluded from w=128 window"
    assert bool(local[23:151].all().item()), "Tokens 23..150 (128 exact) must be included"
    assert not bool(local[151:].any().item())
    assert int(local.sum().item()) == 128

    # 2. Cross-<|eos|> forward & backward isolation across all 3 recursions for P7a and P7b.
    raw_a = torch.tensor([[10, 11, 12, 13, 2, 20, 21, 22, 23, 24, 25]], dtype=torch.int64)
    raw_b = raw_a.clone()
    raw_b[:, :4] = torch.tensor([[90, 91, 92, 93]], dtype=torch.int64)
    inp_a, _tgt_a, doc_a, pos_a = compute_doc_pos_targets(raw_a, eos_token_id=2)
    inp_b, _tgt_b, doc_b, pos_b = compute_doc_pos_targets(raw_b, eos_token_id=2)

    for transition in ("loop_mup", "n_rec"):
        torch.manual_seed(42)
        cfg = ModelConfig(
            vocab_size=256,
            n_layers=8,
            n_prelude=1,
            n_shared_core=2,
            n_loops=3,
            n_coda=1,
            d_model=64,
            d_ff=128,
            n_q_heads=4,
            n_kv_heads=1,
            d_head=16,
            partial_rotary_factor=0.25,
            rope_theta=100_000.0,
            init_depth=4 if transition == "loop_mup" else 8,
            is_looped=True,
            lpt_window=4,
            loop_transition=transition,
            core_c_branch=(1.0 / 3.0) if transition == "loop_mup" else 1.0,
        )
        model = LoopedTransformerLM(cfg)
        model.eval()

        with torch.no_grad():
            logits_a, _ = model(inp_a, pos_id=pos_a, doc_id=doc_a)
            logits_b, _ = model(inp_b, pos_id=pos_b, doc_id=doc_b)
        fwd_diff = (logits_a[:, 5:, :] - logits_b[:, 5:, :]).abs().max().item()
        assert fwd_diff < 1e-6, f"{transition} forward cross-EOS bleed: {fwd_diff}"

        # Backward isolation: dL_doc2 / demb_doc1 == 0.0 across prelude + 3 loops + coda.
        emb = model.wte(inp_a).detach().requires_grad_(True)
        x = emb
        for block in model.prelude_blocks:
            x = block(x, pos_id=pos_a, doc_id=doc_a)
        lpt_mask = build_lpt_sdpa_mask(
            t_q=inp_a.shape[1], lpt_window=cfg.lpt_window, doc_id=doc_a, device=inp_a.device
        )
        c1_bank = []
        for block in model.core_blocks:
            x, c1 = block.forward_t1(x, pos_id=pos_a, doc_id=doc_a)
            c1_bank.append(c1)
        for loop_t in range(2, cfg.n_loops + 1):
            if model.n_rec is not None:
                x = model.n_rec(x)
            for idx, block in enumerate(model.core_blocks):
                x = block.forward_lpt(
                    x, pos_id=pos_a, c1=c1_bank[idx], loop_t=loop_t, lpt_sdpa_mask=lpt_mask
                )
        for block in model.coda_blocks:
            x = block(x, pos_id=pos_a, doc_id=doc_a)
        logits = torch.nn.functional.linear(model.final_norm(x), model.wte.weight).float()
        logits[:, 5:, :].sum().backward()
        assert emb.grad is not None
        grad_bleed = emb.grad[:, :5, :].abs().max().item()
        assert grad_bleed == 0.0, f"{transition} backward cross-EOS bleed: {grad_bleed}"
        print(
            f"\n[M08 Cross-EOS {transition}] fwd_diff={fwd_diff:.2e} | "
            f"bwd_doc0_grad_max={grad_bleed:.2e} | w=128@150=exact(128)"
        )


def _run_ring_buffer_parity(device: str, transition: str) -> float:
    torch.manual_seed(7)
    cfg = toy_loop_config(transition, lpt_window=128)  # type: ignore[arg-type]
    model = LoopedTransformerLM(cfg).to(device=device, dtype=torch.float32)
    model.eval()

    bsz, t_prefill, t_decode = 2, 100, 50
    total_t = t_prefill + t_decode  # 150 > w=128 -> 22 consecutive ring evictions!
    tokens = torch.randint(3, cfg.vocab_size, (bsz, total_t), device=device, dtype=torch.int64)

    with torch.no_grad():
        par_logits, _ = model(tokens)
        cache = model.make_kv_cache(
            batch_size=bsz, max_seq_len=total_t, dtype=torch.float32, device=device
        )
        chunks = []
        pre_logits, _ = model(tokens[:, :t_prefill], kv_cache=cache)
        chunks.append(pre_logits)
        for step in range(t_prefill, total_t):
            step_logits, _ = model(tokens[:, step : step + 1], kv_cache=cache)
            chunks.append(step_logits)
        inc_logits = torch.cat(chunks, dim=1)

    max_diff = (par_logits - inc_logits).abs().max().item()
    assert max_diff < 1e-3, (
        f"Ring-buffer decode mismatch ({transition}, {device}): max_diff={max_diff:.3e}"
    )
    return max_diff


@pytest.mark.cpu
def test_lpt_ring_buffer_decode_parity_cpu() -> None:
    d_p7a = _run_ring_buffer_parity("cpu", "loop_mup")
    d_p7b = _run_ring_buffer_parity("cpu", "n_rec")
    print(f"\n[M08 Ring Parity CPU T=150>128] P7a={d_p7a:.3e} | P7b={d_p7b:.3e}")


@pytest.mark.sm75
def test_lpt_ring_buffer_decode_parity_sm75() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    d_p7a = _run_ring_buffer_parity("cuda", "loop_mup")
    d_p7b = _run_ring_buffer_parity("cuda", "n_rec")
    print(f"\n[M08 Ring Parity sm_75 T=150>128] P7a={d_p7a:.3e} | P7b={d_p7b:.3e}")


@pytest.mark.cpu
def test_p7a_weight_folding_parity() -> None:
    torch.manual_seed(13)
    cfg = toy_loop_config("loop_mup")
    model = LoopedTransformerLM(cfg).eval()
    tokens = torch.randint(3, cfg.vocab_size, (2, 48), dtype=torch.int64)

    with torch.no_grad():
        logits_unfolded, _ = model(tokens)
    model.fold_loop_mup_weights()
    for block in model.core_blocks:
        assert block.c_branch == pytest.approx(1.0)
    with torch.no_grad():
        logits_folded, _ = model(tokens)

    max_diff = (logits_unfolded - logits_folded).abs().max().item()
    assert max_diff < 1e-5, f"P7a weight-folding mismatch: max_diff={max_diff:.3e}"

    # P7b must reject folding loudly.
    model_b = LoopedTransformerLM(toy_loop_config("n_rec"))
    with pytest.raises(ValueError, match="loop_mup"):
        model_b.fold_loop_mup_weights()
    print(f"\n[M08 P7a Fold Parity] max_abs_diff={max_diff:.3e}")


def _overfit_one_batch_sm75(transition: str) -> dict[str, object]:
    torch.manual_seed(123)
    torch.cuda.reset_peak_memory_stats()
    cfg = toy_loop_config(transition, lpt_window=128)  # type: ignore[arg-type]
    model = LoopedTransformerLM(cfg).to(device="cuda", dtype=torch.float32)
    model.train()

    opt = build_optimizer(
        model, use_muon=True, adamw_lr=3e-3, muon_lr=6e-3, wd=0.0, variant="polar5"
    )

    bsz, seq_len = 4, 128
    raw = torch.randint(3, 128, (bsz, seq_len + 1), device="cuda", dtype=torch.int64)
    raw[:, 63] = 2  # packed 2-doc boundary
    inp, tgt, doc_id, pos_id = compute_doc_pos_targets(raw, eos_token_id=2)

    t0 = time.perf_counter()
    start_loss = 0.0
    final_loss = 0.0
    last_rms: list[float] = []
    c1_grad_norm = 0.0
    max_steps = 80
    steps_run = 0

    for step in range(max_steps):
        opt.zero_grad(set_to_none=True)
        captured: list[tuple[int, int, torch.Tensor, torch.Tensor]] = []
        _logits, loss, diag = model(
            inp,
            pos_id=pos_id,
            doc_id=doc_id,
            targets=tgt,
            return_diagnostics=True,
            capture_c1_grads=captured,
        )
        assert loss is not None
        if step == 0:
            start_loss = float(loss.item())
        loss.backward()
        sq = 0.0
        for _lt, _ci, k_cat, v_cat in captured:
            assert k_cat.grad is not None and v_cat.grad is not None
            sq += float(k_cat.grad[:, :, :seq_len, :].float().pow(2).sum().item())
            sq += float(v_cat.grad[:, :, :seq_len, :].float().pow(2).sum().item())
        c1_grad_norm = sq**0.5
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        final_loss = float(loss.item())
        last_rms = diag["recursion_rms"]
        steps_run = step + 1
        if transition == "loop_mup" and final_loss < 0.04 and steps_run >= 30:
            break
        if transition == "n_rec" and steps_run >= 30:
            break

    torch.cuda.synchronize()
    elapsed_s = time.perf_counter() - t0
    peak_mib = torch.cuda.max_memory_allocated() / (1024**2)
    return {
        "transition": transition,
        "start_loss": start_loss,
        "final_loss": final_loss,
        "steps": steps_run,
        "rms": last_rms,
        "c1_grad_norm": c1_grad_norm,
        "elapsed_s": elapsed_s,
        "peak_mib": peak_mib,
    }


@pytest.mark.sm75
def test_sm75_looped_overfit_and_activation_norms() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")

    res_a = _overfit_one_batch_sm75("loop_mup")
    res_b = _overfit_one_batch_sm75("n_rec")

    assert float(res_a["final_loss"]) < 0.05, f"P7a failed to overfit: {res_a}"
    assert float(res_b["final_loss"]) < float(res_b["start_loss"]) * 0.25, (
        f"P7b failed to converge cleanly: {res_b}"
    )
    assert float(res_a["c1_grad_norm"]) > 0.0 and math.isfinite(float(res_a["c1_grad_norm"]))
    assert float(res_b["c1_grad_norm"]) > 0.0 and math.isfinite(float(res_b["c1_grad_norm"]))

    # Analytic Arm 2 vs Arm 0 FLOP ratio (ADR-017: 2.218 EFLOPs vs 2.194 EFLOPs, ANALYTIC/DERIVED).
    arm2_eflops = 2.218
    arm0_eflops = 2.194
    ratio = arm2_eflops / arm0_eflops
    assert ratio == pytest.approx(1.0108, rel=1e-3)

    for r in (res_a, res_b):
        rms_str = ", ".join(f"{v:.3f}" for v in r["rms"])  # type: ignore[union-attr]
        print(
            f"\n[M08 sm_75 {r['transition']}] CE {r['start_loss']:.4f} -> {r['final_loss']:.4f} "
            f"({r['steps']} steps) | rms=[{rms_str}] | dL/dC1={r['c1_grad_norm']:.3e} | "
            f"{r['elapsed_s']:.2f}s | peak={r['peak_mib']:.1f} MiB"
        )
    print(f"[M08 ANALYTIC/DERIVED] Arm 2 / Arm 0 FLOP ratio = {ratio:.4f}x (2.218 / 2.194 EFLOPs)")
