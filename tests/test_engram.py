"""Unit & local GTX 1650 Ti (sm_75) invariant tests for Layer-2 Engram (M10)."""

from __future__ import annotations

import math
import time
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from src.data.loader import compute_doc_pos_targets
from src.model import (
    DenseTransformerLM,
    EngramOffloadTable,
    GateRQEngramTable,
    LoopedTransformerLM,
    arm3_dense_engram_config,
    arm4_hero_config,
    build_lpt_sdpa_mask,
    toy_engram_config,
    toy_hero_config,
)
from src.optim import build_optimizer, partition_model_params
from src.train.config import TrainConfig

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.cpu
def test_arm3_arm4_param_accounting_and_muon_routing() -> None:
    # Arm 3: Dense + Engram (112,492,544 GPU + 134,262,656 table)
    cfg3 = arm3_dense_engram_config()
    m3 = DenseTransformerLM(cfg3)
    bd3 = m3.param_count_breakdown()
    assert bd3["gpu_total"] == 112_492_544
    assert bd3["gpu_engram_proj"] == 791_808
    assert bd3["engram_table_params"] == 134_262_656
    assert bd3["total_unique"] == 112_492_544 + 134_262_656

    part3 = partition_model_params(m3, use_muon=True, adamw_lr=1.5e-3, muon_lr=3e-3, wd=0.1)
    assert part3["total_trainable_unique"] == bd3["total_unique"]
    opt3 = build_optimizer(m3, use_muon=True, adamw_lr=1.5e-3, muon_lr=3e-3, wd=0.1)
    assert opt3.muon is not None
    bmm3 = opt3.muon.bmm_group_summary()
    assert (2, 512, 768) in bmm3, f"Missing Group 4 (2, 512, 768) in Arm 3: {bmm3}"
    assert bmm3 == [(32, 192, 768), (2, 512, 768), (32, 768, 768), (48, 768, 2048)]

    eng_grp3 = next(g for g in part3["adamw_groups"] if g["name"] == "adamw_engram_table")
    assert eng_grp3["lr"] == pytest.approx(1.5e-3 * 5.0)
    assert eng_grp3["weight_decay"] == 0.0
    conv_grp3 = next(g for g in part3["adamw_groups"] if g["name"] == "adamw_conv")
    assert conv_grp3["lr"] == pytest.approx(1.5e-3)
    assert conv_grp3["weight_decay"] == 0.0
    norm_grp3 = next(g for g in part3["adamw_groups"] if g["name"] == "adamw_norms")
    assert norm_grp3["weight_decay"] == pytest.approx(0.1)
    assert m3.engram is not None
    assert any(p is m3.engram.h_norm.weight for p in norm_grp3["params"])
    assert any(p is m3.engram.k_norm.weight for p in norm_grp3["params"])
    assert any(p is m3.engram.u_norm.weight for p in norm_grp3["params"])
    del m3, opt3

    # Arm 4 P7a & P7b: Hero Dual-Spine
    expected_bmm4 = [(16, 192, 768), (2, 512, 768), (16, 768, 768), (24, 768, 2048)]
    for transition, expected_gpu in (("loop_mup", 62_934_016), ("n_rec", 62_934_784)):
        cfg4 = arm4_hero_config(transition)  # type: ignore[arg-type]
        m4 = LoopedTransformerLM(cfg4)
        bd4 = m4.param_count_breakdown()
        assert bd4["gpu_total"] == expected_gpu
        assert bd4["gpu_engram_proj"] == 791_808
        assert bd4["engram_table_params"] == 134_262_656
        part4 = partition_model_params(m4, use_muon=True, adamw_lr=1.5e-3, muon_lr=3e-3, wd=0.1)
        assert part4["total_trainable_unique"] == bd4["total_unique"]
        opt4 = build_optimizer(m4, use_muon=True, adamw_lr=1.5e-3, muon_lr=3e-3, wd=0.1)
        assert opt4.muon is not None
        assert opt4.muon.bmm_group_summary() == expected_bmm4
        del m4, opt4

    # YAML configs smoke check.
    y3 = TrainConfig.from_yaml(REPO_ROOT / "configs" / "arm3_dense_engram.yaml")
    y4 = TrainConfig.from_yaml(REPO_ROOT / "configs" / "arm4_hero_dualspine.yaml")
    assert y3.model == "arm3_dense_engram" and y3.attn_backend == "flex"
    assert y4.model == "arm4_hero_p7a" and y4.attn_backend == "flex"

    print(
        f"\n[M10 Audit] Arm3 gpu={bd3['gpu_total']:,} + table={bd3['engram_table_params']:,} | "
        f"Arm4 P7a=62,934,016 / P7b=62,934,784 + table=134,262,656 | "
        f"Group4=(2, 512, 768) | e_flat_lr=5.0x"
    )


@pytest.mark.cpu
def test_engram_cross_eos_isolation_step0_identity_and_unplug() -> None:
    for label, builder in (
        ("toy_engram", lambda: DenseTransformerLM(toy_engram_config())),
        ("toy_hero", lambda: LoopedTransformerLM(toy_hero_config("loop_mup"))),
    ):
        torch.manual_seed(42)
        model = builder().eval()
        assert model.engram is not None

        # 1. Step-0 Conv1D identity: when conv_weight == 0, Y == u_t exact.
        assert torch.all(model.engram.conv_weight == 0.0)
        h_probe = torch.randn(2, 12, model.config.d_model)
        ids_probe = torch.randint(3, 256, (2, 12), dtype=torch.int64)
        with torch.no_grad():
            h_out = model.engram(h_probe, input_ids=ids_probe)
            flat_idx, v2, v3 = model.engram.compute_ngram_indices(ids_probe)
            e_raw = F.embedding(flat_idx, model.engram.e_flat.weight)
            e_cat = torch.cat(
                [
                    e_raw[:, :, :8, :] * v2.float().unsqueeze(-1).unsqueeze(-1),
                    e_raw[:, :, 8:, :] * v3.float().unsqueeze(-1).unsqueeze(-1),
                ],
                dim=2,
            ).reshape(2, 12, model.engram.e_dim_total)
            kt = model.engram.w_k_eng(e_cat)
            vt = model.engram.w_v_eng(e_cat)
            alpha = torch.sigmoid(
                (model.engram.h_norm(h_probe) * model.engram.k_norm(kt)).sum(dim=-1, keepdim=True)
                / math.sqrt(model.config.d_model)
            )
            ut = alpha * vt
            step0_diff = ((h_out - h_probe) - ut).abs().max().item()
        assert step0_diff < 1e-6, f"{label} step-0 Conv1D identity violated: {step0_diff}"

        # 2. Activate non-zero conv_weight to test true Conv1D + Hash cross-<|eos|> isolation.
        with torch.no_grad():
            model.engram.conv_weight.normal_(0.0, 0.25)

        raw_a = torch.tensor(
            [[10, 11, 12, 13, 14, 2, 20, 21, 22, 23, 24, 25, 26]], dtype=torch.int64
        )
        raw_b = raw_a.clone()
        raw_b[:, :5] = torch.tensor([[90, 91, 92, 93, 94]], dtype=torch.int64)
        inp_a, _tgt_a, doc_a, pos_a = compute_doc_pos_targets(raw_a, eos_token_id=2)
        inp_b, _tgt_b, doc_b, pos_b = compute_doc_pos_targets(raw_b, eos_token_id=2)

        with torch.no_grad():
            logits_a, _ = model(inp_a, pos_id=pos_a, doc_id=doc_a)
            logits_b, _ = model(inp_b, pos_id=pos_b, doc_id=doc_b)
        fwd_diff = (logits_a[:, 6:, :] - logits_b[:, 6:, :]).abs().max().item()
        assert fwd_diff == 0.0 or fwd_diff < 1e-6, f"{label} cross-EOS fwd bleed: {fwd_diff}"

        # Backward isolation: dL_doc2 / demb_doc1 == 0.0.
        emb = model.wte(inp_a).detach().requires_grad_(True)
        x = emb
        if isinstance(model, DenseTransformerLM):
            for idx, block in enumerate(model.blocks):
                if idx == model.config.engram_layer_idx:
                    x = model.engram(x, input_ids=inp_a, doc_id=doc_a)
                x = block(x, pos_id=pos_a, doc_id=doc_a)
        else:
            for block in model.prelude_blocks:
                x = block(x, pos_id=pos_a, doc_id=doc_a)
            x = model.engram(x, input_ids=inp_a, doc_id=doc_a)
            c1_bank = []
            for block in model.core_blocks:
                x, c1 = block.forward_t1(x, pos_id=pos_a, doc_id=doc_a)
                c1_bank.append(c1)
            lpt_mask = build_lpt_sdpa_mask(
                t_q=inp_a.shape[1],
                lpt_window=model.config.lpt_window,
                doc_id=doc_a,
                device=inp_a.device,
            )
            for loop_t in range(2, model.config.n_loops + 1):
                for idx, block in enumerate(model.core_blocks):
                    x = block.forward_lpt(
                        x,
                        pos_id=pos_a,
                        c1=c1_bank[idx],
                        loop_t=loop_t,
                        doc_id=doc_a,
                        lpt_sdpa_mask=lpt_mask,
                    )
            for block in model.coda_blocks:
                x = block(x, pos_id=pos_a, doc_id=doc_a)

        logits = F.linear(model.final_norm(x), model.wte.weight).float()
        logits[:, 6:, :].sum().backward()
        assert emb.grad is not None
        bwd_bleed = emb.grad[:, :6, :].abs().max().item()
        assert bwd_bleed == 0.0, f"{label} cross-EOS bwd bleed: {bwd_bleed}"

        # 3. alpha_t = 0 unplug ablation matches removing Engram completely (exact 0.0 diff).
        with torch.no_grad():
            logits_unplug, _ = model(inp_a, pos_id=pos_a, doc_id=doc_a, unplug_engram=True)
            saved_eng = model.engram
            model.engram = None
            logits_noeng, _ = model(inp_a, pos_id=pos_a, doc_id=doc_a)
            model.engram = saved_eng
        unplug_diff = (logits_unplug - logits_noeng).abs().max().item()
        assert unplug_diff == 0.0, f"{label} unplug mismatch: {unplug_diff}"

        print(
            f"\n[M10 Isolation {label}] fwd_diff={fwd_diff:.2e} | bwd_grad_max={bwd_bleed:.2e} "
            f"| step0_conv_diff={step0_diff:.2e} | unplug_diff={unplug_diff:.2e}"
        )


@pytest.mark.cpu
def test_engram_incremental_decode_parity() -> None:
    # toy_engram (Arm 3): T=32, prefill=20 + 12 decode steps, non-zero conv_weight
    torch.manual_seed(9)
    m3 = DenseTransformerLM(toy_engram_config()).eval()
    assert m3.engram is not None
    with torch.no_grad():
        m3.engram.conv_weight.normal_(0.0, 0.2)

    bsz, t_pre, t_dec = 2, 20, 12
    tokens = torch.randint(3, 512, (bsz, t_pre + t_dec), dtype=torch.int64)
    with torch.no_grad():
        par3, _ = m3(tokens)
        kv3 = m3.make_kv_cache(batch_size=bsz, max_seq_len=t_pre + t_dec, dtype=torch.float32)
        eh3 = m3.make_engram_history(batch_size=bsz, dtype=torch.float32)
        chunks3 = [m3(tokens[:, :t_pre], kv_cache=kv3, engram_history=eh3)[0]]
        for step in range(t_pre, t_pre + t_dec):
            chunks3.append(
                m3(tokens[:, step : step + 1], kv_cache=kv3, engram_history=eh3)[0]
            )
        inc3 = torch.cat(chunks3, dim=1)
    diff3 = (par3 - inc3).abs().max().item()
    assert diff3 < 1e-4, f"toy_engram decode parity failed: {diff3:.3e}"

    # toy_hero (Arm 4): lpt_window=16, T=32 > 16 (ring evictions + Engram Conv1D history!)
    torch.manual_seed(9)
    m4 = LoopedTransformerLM(toy_hero_config("loop_mup", lpt_window=16)).eval()
    assert m4.engram is not None
    with torch.no_grad():
        m4.engram.conv_weight.normal_(0.0, 0.2)

    with torch.no_grad():
        par4, _ = m4(tokens)
        kv4 = m4.make_kv_cache(batch_size=bsz, max_seq_len=t_pre + t_dec, dtype=torch.float32)
        eh4 = m4.make_engram_history(batch_size=bsz, dtype=torch.float32)
        chunks4 = [m4(tokens[:, :t_pre], kv_cache=kv4, engram_history=eh4)[0]]
        for step in range(t_pre, t_pre + t_dec):
            chunks4.append(
                m4(tokens[:, step : step + 1], kv_cache=kv4, engram_history=eh4)[0]
            )
        inc4 = torch.cat(chunks4, dim=1)
    diff4 = (par4 - inc4).abs().max().item()
    assert diff4 < 1e-3, f"toy_hero decode parity failed: {diff4:.3e}"

    print(f"\n[M10 Decode Parity FP32] toy_engram={diff3:.3e} | toy_hero(T=32>16)={diff4:.3e}")


@pytest.mark.sm75
def test_engram_offload_and_gaterq_parity_sm75() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")

    torch.manual_seed(0)
    # Full Arm 3/4 table size: 4,195,708 x 32 FP16 = 256.09 MiB Host RAM, 0 B table VRAM!
    num_rows, d_emb = 4_195_708, 32
    w_fp16 = torch.randn((num_rows, d_emb), dtype=torch.float16)
    flat_idx = torch.randint(0, num_rows, (2, 16, 16), dtype=torch.int64, device="cuda")

    # Reference HBM lookup on exact FP16 values.
    ref_hbm = F.embedding(flat_idx.cpu(), w_fp16).to("cuda", dtype=torch.float16)

    off_h2d = EngramOffloadTable(
        w_fp16, storage_dtype=torch.float16, backend="pinned_h2d", device="cuda"
    )
    out_h2d = off_h2d.lookup(flat_idx, out_dtype=torch.float16)
    assert off_h2d.vram_bytes() == 0
    assert off_h2d.host_ram_bytes() == num_rows * d_emb * 2
    diff_h2d = (ref_hbm - out_h2d).abs().max().item()
    assert diff_h2d == 0.0, f"pinned_h2d not bit-exact: {diff_h2d}"
    del off_h2d

    off_uva = EngramOffloadTable(
        w_fp16, storage_dtype=torch.float16, backend="mapped_uva_triton", device="cuda"
    )
    out_uva = off_uva.lookup(flat_idx, out_dtype=torch.float16)
    torch.cuda.synchronize()
    assert off_uva.vram_bytes() == 0
    assert off_uva.host_ram_bytes() == num_rows * d_emb * 2
    diff_uva = (ref_hbm - out_uva).abs().max().item()
    assert diff_uva == 0.0, f"mapped_uva_triton not bit-exact: {diff_uva}"
    off_uva.close()
    del off_uva

    # GateRQ 1-bit sign-plane + selective Host-RAM INT8 refinement.
    grq = GateRQEngramTable(w_fp16, device="cuda")
    vb = grq.vram_breakdown()
    assert vb["sign_plane_bytes"] == num_rows * 4
    assert vb["scale_bytes"] == num_rows * 2
    out_1b = grq.lookup_1bit(flat_idx, out_dtype=torch.float32)
    out_ref = grq.lookup_selective(flat_idx, alpha_t=None, out_dtype=torch.float32)
    ref_f32 = ref_hbm.float()

    cos_1b = (
        F.cosine_similarity(out_1b.flatten(0, -2), ref_f32.flatten(0, -2), dim=-1).mean().item()
    )
    cos_ref = (
        F.cosine_similarity(out_ref.flatten(0, -2), ref_f32.flatten(0, -2), dim=-1).mean().item()
    )
    mse_1b = F.mse_loss(out_1b, ref_f32).item()
    mse_ref = F.mse_loss(out_ref, ref_f32).item()
    assert cos_ref > cos_1b and mse_ref < mse_1b

    # Selective threshold check: alpha > 0.5 refines only matching tokens.
    alpha_t = torch.zeros((2, 16, 1), device="cuda", dtype=torch.float32)
    alpha_t[:, :4, :] = 0.9
    out_sel = grq.lookup_selective(
        flat_idx, alpha_t=alpha_t, threshold=0.5, out_dtype=torch.float32
    )
    assert torch.allclose(out_sel[:, :4], out_ref[:, :4])
    assert torch.allclose(out_sel[:, 4:], out_1b[:, 4:])

    print(
        f"\n[M10 Offload Full 4.2M sm_75] h2d_diff={diff_h2d:.1f} | uva_diff={diff_uva:.1f} | "
        f"GateRQ VRAM={vb['total_vram_bytes'] / (1024**2):.2f} MiB "
        f"(1bit={vb['sign_plane_bytes'] / (1024**2):.2f} + "
        f"scale={vb['scale_bytes'] / (1024**2):.2f}) | "
        f"cos 1b={cos_1b:.4f} -> ref={cos_ref:.4f} | mse 1b={mse_1b:.4f} -> ref={mse_ref:.5f}"
    )


@pytest.mark.sm75
def test_toy_hero_sm75_overfit_and_unplug() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")

    torch.manual_seed(7)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    cfg = toy_hero_config("loop_mup", lpt_window=128)
    model = LoopedTransformerLM(cfg).to(device="cuda", dtype=torch.float32)
    model.train()
    assert model.engram is not None

    opt = build_optimizer(
        model, use_muon=True, adamw_lr=3e-3, muon_lr=6e-3, wd=0.0, variant="polar5"
    )

    bsz, seq_len = 4, 128
    raw = torch.randint(3, 128, (bsz, seq_len + 1), device="cuda", dtype=torch.int64)
    raw[:, 63] = 2
    inp, tgt, doc_id, pos_id = compute_doc_pos_targets(raw, eos_token_id=2)

    t0 = time.perf_counter()
    start_ce = 0.0
    final_ce = 0.0
    gn_bb = 0.0
    gn_eng = 0.0
    steps_run = 0

    for step in range(1, 61):
        opt.zero_grad(set_to_none=True)
        _logits, loss = model(
            inp, pos_id=pos_id, doc_id=doc_id, targets=tgt, return_engram_telemetry=True
        )
        assert loss is not None
        if step == 1:
            start_ce = float(loss.item())
        loss.backward()

        bb_sq = 0.0
        eng_sq = 0.0
        for name, p in model.named_parameters():
            if p.grad is None:
                continue
            sq = float(p.grad.detach().float().pow(2).sum().item())
            if "engram" in name.lower():
                eng_sq += sq
            else:
                bb_sq += sq
        gn_bb = bb_sq**0.5
        gn_eng = eng_sq**0.5
        assert math.isfinite(gn_bb) and math.isfinite(gn_eng)

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        final_ce = float(loss.item())
        steps_run = step
        if final_ce < 0.04:
            break

    torch.cuda.synchronize()
    elapsed_s = time.perf_counter() - t0
    peak_mib = torch.cuda.max_memory_allocated() / (1024**2)
    tel = model.engram.telemetry()

    with torch.no_grad():
        _lu, unplug_loss = model(inp, pos_id=pos_id, doc_id=doc_id, targets=tgt, unplug_engram=True)
        assert unplug_loss is not None
        unplug_ce = float(unplug_loss.item())

    assert final_ce < 0.05, f"toy_hero failed to overfit: {final_ce}"
    assert tel["conv_weight_norm"] > 0.0, "conv_weight stayed at zero!"
    assert tel["alpha_std"] > 0.0, "alpha_t gate collapsed!"
    assert unplug_ce > final_ce, f"Unplugging Engram did not worsen CE: {unplug_ce} vs {final_ce}"

    print(
        f"\n[M10 toy_hero sm_75] CE {start_ce:.4f} -> {final_ce:.4f} ({steps_run} steps) | "
        f"unplug_ce={unplug_ce:.4f} | conv_norm={tel['conv_weight_norm']:.4f} | "
        f"alpha={tel['alpha_mean']:.3f}+/-{tel['alpha_std']:.3f} | "
        f"gn_bb={gn_bb:.3e} gn_eng={gn_eng:.3e} | {elapsed_s:.2f}s | peak={peak_mib:.1f} MiB"
    )


@pytest.mark.cpu
def test_portable_cudart_path_and_precomputed_masks_exact(monkeypatch: pytest.MonkeyPatch) -> None:
    import inspect

    from src.model import engram_offload
    from src.model.engram import EngramLayer

    src_text = inspect.getsource(engram_offload._find_cudart_path)
    assert "/home/vihaan/" not in src_text
    found = engram_offload._find_cudart_path()
    assert isinstance(found, str) and "libcudart.so" in found

    # Verify EngramLayer.forward skips compute_ngram_indices when precomputed masks are passed.
    torch.manual_seed(0)
    cfg = toy_hero_config("loop_mup")
    eng = EngramLayer(cfg).eval()
    h = torch.randn(2, 16, cfg.d_model)
    ids = torch.randint(3, 128, (2, 16), dtype=torch.int64)
    ids[:, 7] = 2
    _, _, doc_id, _ = compute_doc_pos_targets(
        torch.cat([ids, torch.full((2, 1), 3, dtype=torch.int64)], dim=1), eos_token_id=2
    )
    with torch.no_grad():
        ref = eng(h, input_ids=ids, doc_id=doc_id)
        flat_idx, v2, v3 = eng.compute_ngram_indices(ids, doc_id=doc_id)
        e_raw = F.embedding(flat_idx, eng.e_flat.weight)

    calls = [0]
    orig_compute = eng.compute_ngram_indices

    def _counting_compute(*args, **kwargs):
        calls[0] += 1
        return orig_compute(*args, **kwargs)

    monkeypatch.setattr(eng, "compute_ngram_indices", _counting_compute)
    with torch.no_grad():
        got = eng(
            h,
            input_ids=ids,
            doc_id=doc_id,
            precomputed_e_raw=e_raw,
            precomputed_valid_masks=(v2, v3),
        )
    assert calls[0] == 0
    assert (ref - got).abs().max().item() == 0.0


@pytest.mark.cpu
def test_offload_gated_unique_and_gaterq_staging_exact(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(1)
    w = torch.randn(256, 32, dtype=torch.float32) * 0.05
    tbl = EngramOffloadTable(w, storage_dtype=torch.float16, backend="pinned_h2d", device="cpu")

    # Small batch (< 1024) must bypass torch.unique.
    unique_calls = [0]
    orig_unique = torch.unique

    def _counting_unique(*args, **kwargs):
        unique_calls[0] += 1
        return orig_unique(*args, **kwargs)

    monkeypatch.setattr(torch, "unique", _counting_unique)
    small_idx = torch.randint(0, 256, (1, 16, 16), dtype=torch.int64)  # 256 < 1024
    out_small = tbl.lookup(small_idx, out_dtype=torch.float32)
    assert unique_calls[0] == 0
    ref_small = F.embedding(small_idx, w.to(torch.float16).float())
    assert (out_small - ref_small).abs().max().item() == 0.0

    # Large sync batch (>= 1024, stream=None) must use torch.unique and match exactly.
    big_idx = torch.randint(0, 64, (2, 64, 16), dtype=torch.int64)  # 2048 >= 1024, heavy dups
    out_big = tbl.lookup(big_idx, out_dtype=torch.float32)
    assert unique_calls[0] == 1
    ref_big = F.embedding(big_idx, w.to(torch.float16).float())
    assert (out_big - ref_big).abs().max().item() == 0.0

    # When stream is not None, torch.unique must be bypassed even for >= 1024 indices.
    unique_calls[0] = 0
    out_stream = tbl.lookup(big_idx, stream="fake_stream", out_dtype=torch.float32)  # type: ignore[arg-type]
    assert unique_calls[0] == 0
    assert (out_stream - ref_big).abs().max().item() == 0.0

    # GateRQEngramTable.lookup_selective staging reuse & exact parity (both alpha=None & mask).
    grq = GateRQEngramTable(w, device="cpu")
    base = grq.lookup_1bit(small_idx, out_dtype=torch.float32)
    # Reference without staging
    idx_cpu = small_idx.reshape(-1)
    ref_res = (grq.host_res_q[idx_cpu].float() * grq.host_res_scale[idx_cpu].float().unsqueeze(1))
    ref_all = base + ref_res.view(*small_idx.shape, 32)
    got_all = grq.lookup_selective(small_idx, alpha_t=None, out_dtype=torch.float32)
    assert (got_all - ref_all).abs().max().item() == 0.0
    buf_ptr = grq._sel_q_cpu.data_ptr() if grq._sel_q_cpu is not None else None
    assert buf_ptr is not None

    alpha_t = torch.zeros((1, 16, 1), dtype=torch.float32)
    alpha_t[:, :3, :] = 0.9
    got_sel = grq.lookup_selective(
        small_idx, alpha_t=alpha_t, threshold=0.5, out_dtype=torch.float32
    )
    assert grq._sel_q_cpu is not None and grq._sel_q_cpu.data_ptr() == buf_ptr
    assert (got_sel[:, :3] - ref_all[:, :3]).abs().max().item() == 0.0
    assert (got_sel[:, 3:] - base[:, 3:]).abs().max().item() == 0.0


@pytest.mark.cpu
def test_load_canon_lut_explicit_missing_path_fails_closed(tmp_path: Path) -> None:
    from src.model.engram import load_canon_lut

    missing = tmp_path / "does_not_exist_tokenizer.json"
    with pytest.raises(FileNotFoundError, match="Tokenizer file not found"):
        load_canon_lut(16_384, tokenizer_path=missing)
    # Default None continues to work for toy tests without forcing a tokenizer file.
    lut = load_canon_lut(128, tokenizer_path=None)
    assert lut.shape == (128,)
