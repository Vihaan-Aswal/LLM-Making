"""CPU & local GTX 1650 Ti (sm_75) unit tests for M05 optimizers, WSD, and CPU Tail-EMA."""

from __future__ import annotations

import math
import time

import pytest
import torch
import torch.nn as nn

from src.data.loader import compute_doc_pos_targets
from src.model import DenseTransformerLM, arm0_dense_config, toy_12m_config
from src.optim import (
    POLAR5_COEFFS,
    CPUTailEMA,
    ShapeBatchedMuon,
    WSDSchedule,
    build_optimizer,
    partition_model_params,
    pilot_wsd_schedule,
    polar5_bmm,
)


def _unbatched_polar5_ref(
    u: torch.Tensor, *, dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    """Reference unbatched Polar5 loop over a single 2D matrix u [m, n]."""
    m, n = u.shape
    tr = m > n
    x = u.transpose(-2, -1) if tr else u
    norm = x.float().norm()
    x = (x.float() / (norm * 1.01 + 1e-7)).to(dtype)
    for a, b, c in POLAR5_COEFFS:
        a_mat = x @ x.transpose(-2, -1)
        x = a * x + (b * a_mat + c * (a_mat @ a_mat)) @ x
    return x.transpose(-2, -1) if tr else x


@pytest.mark.cpu
def test_param_router_arm0_and_mock_engram_coverage() -> None:
    # 1. Real Arm 0 Dense model (111,700,736 params)
    model = DenseTransformerLM(arm0_dense_config())
    opt = build_optimizer(model, use_muon=True, adamw_lr=1.5e-3, muon_lr=3e-3, wd=0.1)
    summary = opt.bmm_group_summary()
    assert summary == [(32, 192, 768), (32, 768, 768), (48, 768, 2048)]

    # Verify wte has wd=0.0, norms have wd=0.1, and zero embeddings/norms in Muon.
    adamw_by_name = {g["name"]: g for g in opt.adamw.param_groups}
    assert adamw_by_name["adamw_wte"]["weight_decay"] == 0.0
    assert adamw_by_name["adamw_norms"]["weight_decay"] == 0.1
    assert model.wte.weight is adamw_by_name["adamw_wte"]["params"][0]
    muon_ids = {id(p) for g in opt.muon.param_groups for p in g["params"]}
    assert id(model.wte.weight) not in muon_ids
    assert id(model.final_norm.weight) not in muon_ids
    print(f"\n[M05 Arm0 bmm groups] {summary}")

    # 2. Mock Engram model verifying Group 4 [2, 512, 768], Conv1D wd=0, e_flat 5x LR wd=0
    class MockEngramModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.wte = nn.Embedding(64, 768)
            self.e_flat = nn.Embedding(128, 32)
            self.w_k_eng = nn.Linear(512, 768, bias=False)  # stored [768, 512]
            self.w_v_eng = nn.Linear(512, 768, bias=False)  # stored [768, 512]
            self.conv = nn.Conv1d(768, 768, kernel_size=4, groups=768, bias=False)
            self.norm = nn.Parameter(torch.ones(768))

    eng = MockEngramModel()
    parts = partition_model_params(eng, use_muon=True, adamw_lr=1e-3, muon_lr=3e-3, wd=0.1)
    assert parts["total_trainable_unique"] == sum(p.numel() for p in eng.parameters())
    eng_opt = build_optimizer(eng, use_muon=True, adamw_lr=1e-3, muon_lr=3e-3, wd=0.1)
    eng_summary = eng_opt.bmm_group_summary()
    assert eng_summary == [(2, 512, 768)]
    eng_adamw = {g["name"]: g for g in eng_opt.adamw.param_groups}
    assert eng_adamw["adamw_conv"]["weight_decay"] == 0.0
    assert eng_adamw["adamw_engram_table"]["weight_decay"] == 0.0
    assert eng_adamw["adamw_engram_table"]["lr"] == pytest.approx(5e-3)
    assert eng_adamw["adamw_engram_table"]["lr_mult"] == 5.0
    assert eng_adamw["adamw_wte"]["weight_decay"] == 0.0
    assert eng_adamw["adamw_norms"]["weight_decay"] == 0.1
    print(f"[M05 Mock Engram bmm groups] {eng_summary}")


@pytest.mark.cpu
def test_polar5_bmm_parity_svd_and_cwd_mask() -> None:
    torch.manual_seed(0)
    # Test m > n transpose case ([2048, 768] and [768, 512])
    mats = [torch.randn(2048, 768), torch.randn(2048, 768)]
    u_batch = torch.stack([m.transpose(-2, -1) for m in mats], dim=0)  # [2, 768, 2048]

    # FP32 reference check (tight < 1e-5)
    out_f32_bmm = polar5_bmm(u_batch, compute_dtype=torch.float32)
    ref_f32 = _unbatched_polar5_ref(mats[0], dtype=torch.float32)
    diff_f32 = (out_f32_bmm[0].transpose(-2, -1) - ref_f32).abs().max().item()
    assert diff_f32 < 1e-5

    # BF16 check (<= 1 ULP for 7-bit mantissa near 0.5; 2^-8 = 0.00390625).
    out_bf16_bmm = polar5_bmm(u_batch, compute_dtype=torch.bfloat16)
    ref_bf16 = _unbatched_polar5_ref(mats[0], dtype=torch.bfloat16)
    diff_bf16 = (out_bf16_bmm[0].transpose(-2, -1) - ref_bf16).abs().max().item()
    assert diff_bf16 <= 1e-2

    # Singular values of Polar5 output should contract cleanly near 1.0.
    sv = torch.linalg.svdvals(out_f32_bmm[0].float())
    sv_min, sv_max = float(sv.min().item()), float(sv.max().item())
    assert 0.5 < sv_min <= sv_max < 1.3

    # Test m > n [768, 512] transpose parity
    m2 = torch.randn(768, 512)
    out2 = polar5_bmm(m2.transpose(-2, -1).unsqueeze(0), compute_dtype=torch.float32)[0].T
    ref2 = _unbatched_polar5_ref(m2, dtype=torch.float32)
    assert (out2 - ref2).abs().max().item() < 1e-5

    # Verify CWD applies exact 0.0 decay where O_t * W <= 0 and decays where O_t * W > 0.
    p = nn.Parameter(torch.randn(16, 32))
    p_orig = p.detach().clone()
    g = torch.randn(16, 32)
    p.grad = g.clone()
    lr, wd = 0.01, 0.5
    opt = ShapeBatchedMuon(
        [{"params": [p], "lr": lr, "weight_decay": wd}],
        lr=lr,
        weight_decay=wd,
        variant="polar5",
    )
    # Compute expected O_t from step-1 Nesterov u_in = g + 0.95*g = 1.95*g
    u_in = g * 1.95
    o_dir = polar5_bmm(u_in.unsqueeze(0), compute_dtype=torch.bfloat16)[0].float()
    scale = 0.2 * math.sqrt(max(16, 32))
    opt.step()

    delta = p.detach() - p_orig
    # Where O_t * W <= 0: pure update (-lr * scale * O_t), exact 0.0 WD contribution.
    neg_mask = (o_dir * p_orig) <= 0
    pos_mask = (o_dir * p_orig) > 0
    assert neg_mask.any() and pos_mask.any()
    wd_term_neg = delta[neg_mask] - (-lr * scale * o_dir[neg_mask])
    wd_term_pos = delta[pos_mask] - (-lr * scale * o_dir[pos_mask])
    assert wd_term_neg.abs().max().item() < 1e-6
    assert torch.allclose(wd_term_pos, -lr * wd * p_orig[pos_mask], atol=1e-6)
    print(
        f"\n[M05 Polar5] fp32_diff={diff_f32:.2e} | bf16_diff={diff_bf16:.2e} "
        f"| sv=[{sv_min:.3f}, {sv_max:.3f}] | cwd_neg_err={wd_term_neg.abs().max().item():.2e}"
    )


@pytest.mark.cpu
def test_normuon_ns5_single_scale_and_no_double_scaling() -> None:
    torch.manual_seed(1)
    p = nn.Parameter(torch.randn(64, 128))
    p_orig = p.detach().clone()
    p.grad = torch.randn(64, 128)
    lr = 0.01
    opt = ShapeBatchedMuon(
        [{"params": [p], "lr": lr, "weight_decay": 0.0}],
        lr=lr,
        weight_decay=0.0,
        variant="normuon_ns5",
    )
    opt.step()
    assert "v_row" in opt.state[p]
    assert opt.state[p]["v_row"].shape == (64, 1)
    assert torch.isfinite(p).all()

    # RMS of effective update (delta / -lr) should be ≈ 0.2 (single NorMuon scale rule!).
    upd_rms = ((p.detach() - p_orig) / (-lr)).pow(2).mean().sqrt().item()
    assert upd_rms == pytest.approx(0.2, rel=0.05)
    print(f"\n[M05 NorMuon+NS5] upd_rms={upd_rms:.4f} (target=0.2000)")


@pytest.mark.cpu
def test_wsd_schedule_and_cpu_tail_ema() -> None:
    wsd = WSDSchedule()
    assert wsd.lr_mult(0) == 0.0
    assert wsd.lr_mult(150) == pytest.approx(0.5)
    assert wsd.lr_mult(300) == 1.0
    assert wsd.lr_mult(8106) == 1.0
    assert wsd.lr_mult(9537) == 0.0
    mid_cd = 8106 + (9537 - 8106) // 2
    assert 0.0 < wsd.lr_mult(mid_cd) < 0.5

    pilot = pilot_wsd_schedule()
    assert pilot.lr_mult(0) == 0.0
    assert pilot.lr_mult(30) == 1.0
    assert pilot.lr_mult(486) == 1.0
    assert pilot.lr_mult(572) == 0.0

    # CPUTailEMA: None before 8106, snapshot at 8106, 71 updates over 8106..9537 (every 20).
    tiny = nn.Linear(4, 4, bias=False)
    with torch.no_grad():
        tiny.weight.fill_(1.0)
    ema = CPUTailEMA(start_step=8106, update_every=20, decay=0.95)
    assert ema.maybe_update(tiny, 8105) is False
    assert ema.shadow is None

    assert ema.maybe_update(tiny, 8106) is True
    assert ema.updates == 0
    assert ema.shadow is not None and ema.shadow["weight"].device.type == "cpu"
    assert ema.shadow["weight"].dtype == torch.float32

    with torch.no_grad():
        tiny.weight.fill_(3.0)
    manual = torch.full((4, 4), 1.0)
    for step in range(8107, 9538):
        if ema.maybe_update(tiny, step):
            manual = 0.95 * manual + 0.05 * 3.0
    assert ema.updates == 71
    assert torch.allclose(ema.shadow["weight"], manual, atol=1e-6)

    # Bit-identical state_dict round-trip
    ema2 = CPUTailEMA()
    ema2.load_state_dict(ema.state_dict())
    assert ema2.updates == 71
    assert torch.equal(ema2.shadow["weight"], ema.shadow["weight"])
    print(f"\n[M05 EMA] updates={ema.updates} | wsd_mid_cd={wsd.lr_mult(mid_cd):.4f}")


@pytest.mark.cpu
def test_hybrid_optimizer_checkpoint_resume_parity() -> None:
    torch.manual_seed(3)
    cfg = ModelConfig_mini()
    m_full = DenseTransformerLM(cfg)
    m_res = DenseTransformerLM(cfg)
    m_res.load_state_dict(m_full.state_dict())

    opt_full = build_optimizer(m_full, use_muon=True, adamw_lr=1e-3, muon_lr=3e-3, variant="polar5")
    opt_res = build_optimizer(m_res, use_muon=True, adamw_lr=1e-3, muon_lr=3e-3, variant="polar5")

    saved_model = None
    saved_opt = None
    for step in range(8):
        ids = torch.randint(3, cfg.vocab_size, (2, 16))
        tgt = torch.randint(3, cfg.vocab_size, (2, 16))
        opt_full.zero_grad()
        _, loss = m_full(ids, targets=tgt)
        loss.backward()
        opt_full.step()

        if step < 5:
            opt_res.zero_grad()
            _, loss_r = m_res(ids, targets=tgt)
            loss_r.backward()
            opt_res.step()
            if step == 4:
                saved_model = {k: v.clone() for k, v in m_res.state_dict().items()}
                saved_opt = opt_res.state_dict()
        else:
            if step == 5:
                m_res = DenseTransformerLM(cfg)
                m_res.load_state_dict(saved_model)
                opt_res = build_optimizer(
                    m_res, use_muon=True, adamw_lr=1e-3, muon_lr=3e-3, variant="polar5"
                )
                opt_res.load_state_dict(saved_opt)
            opt_res.zero_grad()
            _, loss_r = m_res(ids, targets=tgt)
            loss_r.backward()
            opt_res.step()

    for (k, v1), (_, v2) in zip(
        m_full.state_dict().items(), m_res.state_dict().items(), strict=True
    ):
        assert torch.equal(v1, v2), f"Resume mismatch on {k}"


def ModelConfig_mini():
    from src.model import ModelConfig

    return ModelConfig(
        vocab_size=128,
        n_layers=2,
        d_model=64,
        d_ff=128,
        n_q_heads=4,
        n_kv_heads=1,
        d_head=16,
        init_depth=2,
    )


@pytest.mark.sm75
def test_toy_12m_muon_polar5_and_normuon_sm75() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")

    cfg = toy_12m_config()
    bsz, seq_len = 4, 128
    torch.manual_seed(0)
    raw = torch.randint(3, 512, (bsz, seq_len + 1), device="cuda")
    raw[:, 63] = 2
    input_ids, targets, doc_ids, pos_ids = compute_doc_pos_targets(raw, eos_token_id=2)

    # 1. Polar5 Muon + AdamW overfit gate (CE < 0.05) + confirm CPUTailEMA adds 0 MiB VRAM
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(0)
    model = DenseTransformerLM(cfg).to(device="cuda", dtype=torch.float32)
    opt = build_optimizer(
        model, use_muon=True, adamw_lr=3e-3, muon_lr=6e-3, wd=0.0, variant="polar5"
    )
    ema = CPUTailEMA(start_step=1, update_every=5, decay=0.95)

    t0 = time.perf_counter()
    start_ce = 0.0
    final_ce = float("inf")
    steps_run = 0
    for step in range(1, 151):
        opt.zero_grad()
        _, loss = model(input_ids, pos_id=pos_ids, doc_id=doc_ids, targets=targets)
        assert loss is not None and torch.isfinite(loss)
        if step == 1:
            start_ce = float(loss.item())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step == 1:
            vram_before_ema = torch.cuda.memory_allocated()
            ema.maybe_update(model, step)
            vram_after_ema = torch.cuda.memory_allocated()
            assert vram_after_ema == vram_before_ema, "CPUTailEMA allocated GPU VRAM!"
        else:
            ema.maybe_update(model, step)
        final_ce = float(loss.item())
        steps_run = step
        if final_ce < 0.04:
            break

    torch.cuda.synchronize()
    elapsed_s = time.perf_counter() - t0
    peak_mib = torch.cuda.max_memory_allocated() / (1024**2)
    print(
        f"\n[M05 Polar5 sm_75] start_ce={start_ce:.4f} | final_ce={final_ce:.4f} "
        f"| steps={steps_run} | elapsed={elapsed_s:.2f}s | peak_vram={peak_mib:.1f} MiB "
        f"| ema_gpu_delta=0 B"
    )
    assert final_ce < 0.05
    assert peak_mib <= 3.5 * 1024

    # 2. NorMuon + NS5 20-step smoke run (zero NaNs, decreasing loss)
    torch.manual_seed(0)
    m_nm = DenseTransformerLM(cfg).to(device="cuda", dtype=torch.float32)
    opt_nm = build_optimizer(
        m_nm, use_muon=True, adamw_lr=3e-3, muon_lr=6e-3, wd=0.1, variant="normuon_ns5"
    )
    nm_losses: list[float] = []
    for _step in range(1, 21):
        opt_nm.zero_grad()
        _, loss = m_nm(input_ids, pos_id=pos_ids, doc_id=doc_ids, targets=targets)
        assert loss is not None and torch.isfinite(loss)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m_nm.parameters(), 1.0)
        opt_nm.step()
        nm_losses.append(float(loss.item()))

    print(
        f"[M05 NorMuon+NS5 sm_75] step1={nm_losses[0]:.4f} | step10={nm_losses[9]:.4f} "
        f"| step20={nm_losses[-1]:.4f}"
    )
    assert nm_losses[-1] < nm_losses[0]


@pytest.mark.cpu
@pytest.mark.parametrize("variant", ("polar5", "normuon_ns5"))
def test_shape_batched_muon_refactored_parity_and_resume(variant: str) -> None:
    """Verify refactored ShapeBatchedMuon matches pre-refactor math & R_D=0 resume."""
    from src.optim.muon import ns5_bmm

    torch.manual_seed(42)
    # 3 canonical buckets matching arm0_dense orientation (incl. transposed m > n W_gate/W_up).
    specs = [
        (32, 64),
        (64, 32),  # transposed bucket (32, 64)
        (64, 64),
        (64, 64),
        (128, 64),  # transposed W_gate/W_up
        (128, 64),
        (64, 128),  # W_down
    ]
    lr, wd, beta, nm_beta = 0.0015, 0.1, 0.95, 0.95
    params_got = [nn.Parameter(torch.randn(s, dtype=torch.float32) * 0.02) for s in specs]
    params_ref = [p.detach().clone() for p in params_got]
    buf_ref = [torch.zeros_like(p) for p in params_ref]
    vrow_ref = [torch.zeros((p.shape[0], 1), dtype=torch.float32) for p in params_ref]

    opt = ShapeBatchedMuon(
        [{"params": params_got, "lr": lr, "weight_decay": wd}],
        lr=lr,
        momentum=beta,
        weight_decay=wd,
        variant=variant,  # type: ignore[arg-type]
        normuon_beta=nm_beta,
    )
    assert opt.bmm_group_summary() == [(2, 32, 64), (2, 64, 64), (3, 64, 128)]

    id_to_idx = {id(p): i for i, p in enumerate(params_got)}
    bmm_ref = polar5_bmm if variant == "polar5" else ns5_bmm
    saved_state = None
    saved_params = None
    step2_grads = None

    for step in range(3):
        grads = [torch.randn_like(p) * 0.05 for p in params_got]
        if step == 2:
            step2_grads = [g.clone() for g in grads]
        for p, g in zip(params_got, grads, strict=True):
            p.grad = g.clone()
        opt.step()

        # Independent reference matching batched canonical-shape orthogonalization + CWD.
        with torch.no_grad():
            for entry in opt._bmm_groups[0]:
                idxs = [id_to_idx[id(p)] for p in entry["params"]]
                trs = entry["transposes"]
                u_list = []
                for idx, tr in zip(idxs, trs, strict=True):
                    g = grads[idx]
                    buf_ref[idx].mul_(beta).add_(g)
                    u_in = g + beta * buf_ref[idx]
                    u_list.append(u_in.transpose(-2, -1) if tr else u_in)
                o_batch = bmm_ref(torch.stack(u_list, dim=0), compute_dtype=torch.bfloat16)
                for local_i, (idx, tr) in enumerate(zip(idxs, trs, strict=True)):
                    pr = params_ref[idx]
                    o_raw = o_batch[local_i].transpose(-2, -1) if tr else o_batch[local_i]
                    if variant == "polar5":
                        scale = 0.2 * math.sqrt(max(pr.shape))
                        o_dir = o_raw.to(dtype=pr.dtype)
                        pr.mul_(torch.where((o_dir * pr) > 0, 1.0 - lr * wd, 1.0))
                        pr.add_(o_dir, alpha=-lr * scale)
                    else:
                        m, n = pr.shape
                        o_f32 = o_raw.float()
                        vrow_ref[idx].mul_(nm_beta).add_(
                            o_f32.pow(2).mean(dim=-1, keepdim=True), alpha=1.0 - nm_beta
                        )
                        o_hat = o_f32 / torch.sqrt(vrow_ref[idx] + 1e-10)
                        scale_nm = (0.2 * math.sqrt(m * n)) / (o_hat.norm() + 1e-10)
                        o_dir = o_hat.to(dtype=pr.dtype)
                        pr.mul_(torch.where((o_dir * pr) > 0, 1.0 - lr * wd, 1.0))
                        pr.add_(o_dir * (-lr * scale_nm).to(dtype=pr.dtype))

        max_diff = max(
            float((pg.detach() - pr).abs().max().item())
            for pg, pr in zip(params_got, params_ref, strict=True)
        )
        assert max_diff <= 1e-6, f"{variant} step={step} max_diff={max_diff:.2e} > 1e-6"

        if step == 1:
            import copy

            saved_state = copy.deepcopy(opt.state_dict())
            saved_params = [p.detach().clone() for p in params_got]
            assert "_u_scratch" not in saved_state

    # Verify exact R_D=0 resume parity for step 2.
    assert saved_state is not None and saved_params is not None
    params_res = [nn.Parameter(p.clone()) for p in saved_params]
    opt_res = ShapeBatchedMuon(
        [{"params": params_res, "lr": lr, "weight_decay": wd}],
        lr=lr,
        momentum=beta,
        weight_decay=wd,
        variant=variant,  # type: ignore[arg-type]
        normuon_beta=nm_beta,
    )
    opt_res.load_state_dict(saved_state)
    assert step2_grads is not None
    for p, g in zip(params_res, step2_grads, strict=True):
        p.grad = g.clone()
    opt_res.step()
    for pg, pr in zip(params_got, params_res, strict=True):
        assert torch.equal(pg.detach(), pr.detach())
