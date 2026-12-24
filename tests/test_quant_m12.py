"""Unit & local GTX 1650 Ti (sm_75) tests for M12 [P38] Looped Quantization Audit."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data.loader import compute_doc_pos_targets
from src.model import LoopedTransformerLM, toy_hero_config, toy_loop_config
from src.quant import (
    TritonW4Linear,
    collect_hessians,
    gptq_quantize_weight,
    iter_quantizable_linears,
    pack_int4_g128,
    quantize_group_int4,
    quantize_model,
    run_settling_audit,
    unpack_int4_g128,
)


@pytest.mark.cpu
def test_int4_pack_unpack_and_exclusions() -> None:
    torch.manual_seed(0)
    shapes = ((768, 768), (192, 768), (2048, 768), (768, 2048), (768, 512))
    for n_out, n_in in shapes:
        w = torch.randn((n_out, n_in), dtype=torch.float32) * 0.05
        w_deq, _q_i, _sc = quantize_group_int4(w, group_size=128)
        qw, sc = pack_int4_g128(w, group_size=128)
        assert qw.shape == (n_out, n_in // 2) and qw.dtype == torch.uint8
        assert sc.shape == (n_out, n_in // 128) and sc.dtype == torch.float16
        w_unpacked = unpack_int4_g128(qw, sc, group_size=128, dtype=torch.float32)
        assert (w_deq - w_unpacked).abs().max().item() == 0.0

    # Verify exclusions on toy_hero (has wte, norms, conv_weight, e_flat).
    model = LoopedTransformerLM(toy_hero_config("loop_mup"))
    assert model.engram is not None
    orig_wte = model.wte.weight.clone()
    orig_eflat = model.engram.e_flat.weight.clone()
    orig_conv = model.engram.conv_weight.clone()
    orig_norm = model.final_norm.weight.clone()

    q_names = {name for name, _, _, _ in iter_quantizable_linears(model)}
    assert "engram.w_k_eng" in q_names and "engram.w_v_eng" in q_names
    assert not any("wte" in n or "e_flat" in n or "norm" in n or "conv" in n for n in q_names)

    q_model, stats = quantize_model(model, method="rtn", group_size=128, backend="fake_quant")
    assert stats.layers_quantized == len(q_names)
    assert torch.equal(q_model.wte.weight, orig_wte)
    assert q_model.engram is not None
    assert torch.equal(q_model.engram.e_flat.weight, orig_eflat)
    assert torch.equal(q_model.engram.conv_weight, orig_conv)
    assert torch.equal(q_model.final_norm.weight, orig_norm)


@pytest.mark.cpu
def test_gptq_beats_rtn_and_h_deploy_differs_from_h0() -> None:
    torch.manual_seed(1)
    n_out, n_in, n_tok = 256, 256, 512
    # Correlated Gaussian inputs so second-order error compensation strictly helps.
    cov_root = torch.randn((n_in, n_in)) * 0.2 + torch.eye(n_in)
    x = torch.randn((n_tok, n_in)) @ cov_root
    h = (2.0 / n_tok) * (x.T @ x)
    w = torch.randn((n_out, n_in)) * 0.05

    w_rtn, _q, _sc = quantize_group_int4(w, group_size=128)
    w_gptq, _qw, _sc_g, _mse, _bumps = gptq_quantize_weight(
        w, h, group_size=128, blocksize=128, damp_perc=0.01
    )
    err_rtn = (x @ (w - w_rtn).T).norm().item()
    err_gptq = (x @ (w - w_gptq).T).norm().item()
    assert err_gptq < err_rtn, f"GPTQ ({err_gptq:.4e}) did not beat RTN ({err_rtn:.4e})"

    # Trajectory-GPTQ H_deploy MUST differ from H_0 on shared core_blocks,
    # and match identically on Prelude and Coda layers.
    model = LoopedTransformerLM(toy_loop_config("loop_mup"))
    raw = torch.randint(3, 128, (2, 33), dtype=torch.int64)
    inp, _tgt, doc_id, pos_id = compute_doc_pos_targets(raw, eos_token_id=2)
    calib = [{"input_ids": inp, "doc_ids": doc_id, "pos_ids": pos_id}]

    h_one = collect_hessians(model, calib, mode="one_step")
    h_traj = collect_hessians(model, calib, mode="trajectory")
    for name in h_one:
        diff = (h_traj[name] - h_one[name]).norm().item()
        if "core_blocks" in name:
            assert diff > 0.0, f"Expected H_deploy != H_0 on {name}, got diff={diff}"
        else:
            assert diff == 0.0, f"Expected H_deploy == H_0 on unique layer {name}, got diff={diff}"

    # Verify automatic P7a weight folding before quantization.
    q_model, _stats = quantize_model(
        model, method="trajectory_gptq", calib_batches=calib, group_size=128
    )
    assert isinstance(q_model, LoopedTransformerLM)
    assert all(blk.c_branch == 1.0 for blk in q_model.core_blocks)
    print(f"\n[M12 GPTQ vs RTN] err_rtn={err_rtn:.4e} -> err_gptq={err_gptq:.4e}")


@pytest.mark.cpu
def test_settling_audit_t1_to_t6() -> None:
    torch.manual_seed(3)
    raw = torch.randint(3, 128, (2, 25), dtype=torch.int64)
    inp, _tgt, doc_id, pos_id = compute_doc_pos_targets(raw, eos_token_id=2)
    eval_batches = [{"input_ids": inp, "doc_ids": doc_id, "pos_ids": pos_id}]

    for transition in ("loop_mup", "n_rec"):
        model = LoopedTransformerLM(toy_loop_config(transition))  # type: ignore[arg-type]
        audit = run_settling_audit(model, eval_batches, max_loops=6)
        assert len(audit["final_norm"]) == 6
        assert len(audit["delta_norm"]) == 5
        assert len(audit["rel_delta"]) == 5
        assert len(audit["contraction_ratio"]) == 4
        assert audit["all_finite"] is True
        assert model.config.n_loops == 3
        print(
            f"\n[M12 Settling {transition}] max_rho={audit['max_contraction_ratio']:.3f} | "
            f"delta={[round(v, 4) for v in audit['delta_norm']]}"
        )


@pytest.mark.sm75
def test_triton_w4_gemv_parity_and_model_forward_sm75() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")

    torch.manual_seed(0)
    for m in (1, 4):
        for n_out, n_in in ((192, 256), (768, 768), (2048, 768), (768, 2048)):
            lin = nn.Linear(n_in, n_out, bias=False).to(device="cuda", dtype=torch.float32)
            w_deq, _q, _sc = quantize_group_int4(lin.weight, group_size=128)
            w4_lin = TritonW4Linear.from_linear(lin, group_size=128).to("cuda")
            x = torch.randn((m, n_in), device="cuda", dtype=torch.float32)
            with torch.no_grad():
                ref = F.linear(x, w_deq)
                got = w4_lin(x)
            diff = (ref - got).abs().max().item()
            assert diff < 1e-4, f"TritonW4 mismatch M={m} ({n_out},{n_in}): {diff:.3e}"

    # Full toy_loop_p7a model forward parity: backend='triton_w4' vs 'fake_quant'
    model = LoopedTransformerLM(toy_loop_config("loop_mup")).to("cuda").eval()
    q_fq, _ = quantize_model(model, method="rtn", group_size=128, backend="fake_quant")
    q_w4, _ = quantize_model(model, method="rtn", group_size=128, backend="triton_w4")

    for t_len in (1, 32):
        tokens = torch.randint(3, 256, (1, t_len), device="cuda", dtype=torch.int64)
        with torch.no_grad():
            l_fq, _ = q_fq(tokens)
            l_w4, _ = q_w4(tokens)
        diff = (l_fq - l_w4).abs().max().item()
        assert diff < 1e-3, f"Full model W4 mismatch T={t_len}: {diff:.3e}"
    print("\n[M12 Triton W4 sm_75] GEMV & full model parity OK (<1e-4 / <1e-3)")


@pytest.mark.cpu
def test_collect_hessians_sibling_sharing_exact_zero_diff() -> None:
    torch.manual_seed(5)
    model = LoopedTransformerLM(toy_hero_config("loop_mup")).eval()
    raw = torch.randint(3, 128, (2, 33), dtype=torch.int64)
    inp, _tgt, doc_id, pos_id = compute_doc_pos_targets(raw, eos_token_id=2)
    calib = [{"input_ids": inp, "doc_ids": doc_id, "pos_ids": pos_id}]

    # Reference: independent per-module hook accumulation (no sibling sharing).
    ref_h: dict[str, torch.Tensor] = {}
    ref_c: dict[str, int] = {}
    handles = []
    for name, _p, _a, lin in iter_quantizable_linears(model):
        k = lin.in_features
        ref_h[name] = torch.zeros((k, k), dtype=torch.float32)
        ref_c[name] = 0

        def _make(nm: str, k_dim: int):
            def _hook(_m: nn.Module, inputs: tuple[torch.Tensor, ...], _o: torch.Tensor) -> None:
                x = inputs[0].detach().float().reshape(-1, k_dim)
                ref_h[nm] += x.T @ x
                ref_c[nm] += int(x.shape[0])

            return _hook

        handles.append(lin.register_forward_hook(_make(name, k)))
    with torch.no_grad():
        model(inp, pos_id=pos_id, doc_id=doc_id)
    for h in handles:
        h.remove()
    for name in ref_h:
        ref_h[name] = ref_h[name] * (2.0 / float(max(1, ref_c[name])))

    got_h = collect_hessians(model, calib, mode="trajectory")
    assert set(got_h.keys()) == set(ref_h.keys())
    for name in ref_h:
        diff = float((got_h[name] - ref_h[name]).abs().max().item())
        assert diff == 0.0, f"Sibling-shared Hessian diff on {name}: {diff:.3e}"


@pytest.mark.cpu
def test_quantize_model_in_place_and_rtn_single_pass_exact() -> None:
    torch.manual_seed(9)
    model_ref = LoopedTransformerLM(toy_loop_config("loop_mup")).eval()
    orig_wq = model_ref.prelude_blocks[0].attn.w_q.weight.clone()

    # Default in_place=False must NOT mutate the source model.
    q_copy, _ = quantize_model(model_ref, method="rtn", group_size=128, backend="fake_quant")
    assert torch.equal(model_ref.prelude_blocks[0].attn.w_q.weight, orig_wq)
    assert not torch.equal(q_copy.prelude_blocks[0].attn.w_q.weight, orig_wq)

    # Verify RTN packing matches pack_int4_g128 with 0.0 error.
    qw_ref, sc_ref = pack_int4_g128(orig_wq, group_size=128)
    q_w4, _ = quantize_model(
        model_ref, method="rtn", group_size=128, backend="triton_w4", in_place=False
    )
    w4_mod = q_w4.prelude_blocks[0].attn.w_q
    assert isinstance(w4_mod, TritonW4Linear)
    assert torch.equal(w4_mod.qweight_packed, qw_ref)
    assert torch.equal(w4_mod.scales, sc_ref)
    assert torch.equal(model_ref.prelude_blocks[0].attn.w_q.weight, orig_wq)

    # in_place=True mutates the passed model directly.
    q_in, _ = quantize_model(
        model_ref, method="rtn", group_size=128, backend="triton_w4", in_place=True
    )
    assert q_in is model_ref
    assert isinstance(model_ref.prelude_blocks[0].attn.w_q, TritonW4Linear)


@pytest.mark.cpu
def test_quantize_model_shares_engram_e_flat_on_deepcopy() -> None:
    from src.model import DenseTransformerLM, toy_engram_config, toy_hero_config

    for model in (
        DenseTransformerLM(toy_engram_config()).eval(),
        LoopedTransformerLM(toy_hero_config("loop_mup")).eval(),
    ):
        assert model.engram is not None
        first_lin = (
            model.blocks[0].attn.w_q
            if hasattr(model, "blocks")
            else model.prelude_blocks[0].attn.w_q
        )
        orig_w = first_lin.weight.clone()
        q_model, _ = quantize_model(
            model, method="rtn", group_size=128, backend="fake_quant", in_place=False
        )
        assert q_model.engram is not None
        # e_flat must be shared (0 B duplicate), while quantized linears stay isolated.
        assert q_model.engram.e_flat is model.engram.e_flat
        q_lin = (
            q_model.blocks[0].attn.w_q
            if hasattr(q_model, "blocks")
            else q_model.prelude_blocks[0].attn.w_q
        )
        assert q_lin is not first_lin
        assert torch.equal(first_lin.weight, orig_w)
        assert not torch.equal(q_lin.weight, orig_w)
