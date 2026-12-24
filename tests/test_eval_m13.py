"""Offline unit & local GTX 1650 Ti (sm_75) tests for M13 eval suite."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import lm_eval
import pytest
import torch
import torch.nn.functional as F
import yaml
from lm_eval.api.instance import Instance
from lm_eval.tasks import TaskManager

from src.data.tokenizer import BOS_TOKEN_ID, EOS_TOKEN_ID, load_tokenizer, sha256_file
from src.eval import (
    TinyLLMLM,
    chance_adjusted_score,
    compute_bpb,
    evaluate_factual_vs_manipulation,
    generate_factual_prompts,
    generate_manipulation_prompts,
    generate_needle_prompts,
    run_engram_unplug_ablation,
)
from src.model import DenseTransformerLM, LoopedTransformerLM, toy_12m_config, toy_hero_config

REPO_ROOT = Path(__file__).resolve().parents[1]
PINS_PATH = REPO_ROOT / "eval" / "pins.yaml"
TOKENIZER_PATH = REPO_ROOT / "artifacts" / "tokenizer" / "tokenizer.json"


def _inst(args: tuple, req_type: str = "loglikelihood") -> Instance:
    return Instance(request_type=req_type, doc={}, arguments=args, idx=0)


@pytest.mark.cpu
def test_eval_pins_and_metric_math() -> None:
    pins = yaml.safe_load(PINS_PATH.read_text(encoding="utf-8"))
    assert pins["lm_eval"]["version"] == lm_eval.__version__
    assert pins["seeds"] == [0, 1234, 1234, 1234]

    tok_sha = sha256_file(TOKENIZER_PATH)
    assert tok_sha == pins["tokenizer"]["sha256"]

    tm = TaskManager()
    lm_root = Path(lm_eval.__file__).parent
    all_entries = list(pins["primary_lm_eval_tasks"]) + list(pins["appendix_mc_tasks"])
    assert len(all_entries) == 10
    for entry in all_entries:
        task_name = entry["task"]
        assert task_name in tm.task_index, f"Missing task in TaskManager: {task_name}"
        yaml_path = lm_root / entry["yaml_rel_path"]
        assert yaml_path.is_file(), f"Missing YAML file: {yaml_path}"
        actual_sha = hashlib.sha256(yaml_path.read_bytes()).hexdigest()
        assert actual_sha == entry["yaml_sha256"], f"YAML SHA drift for {task_name}"

    # Metric math edge cases.
    assert chance_adjusted_score(0.25, 0.25) == 0.0
    assert chance_adjusted_score(0.10, 0.25) == 0.0
    assert chance_adjusted_score(1.0, 0.25) == 1.0
    assert chance_adjusted_score(0.625, 0.25) == pytest.approx(0.5)
    assert compute_bpb(math.log(2.0) * 10.0, 10) == pytest.approx(1.0)


@pytest.mark.cpu
def test_lm_eval_adapter_loglikelihood_rolling_and_generate_parity() -> None:
    tok = load_tokenizer(TOKENIZER_PATH)
    reqs = [
        _inst(("The quick brown fox", " jumps over")),
        _inst(("", "Hello world")),  # empty context -> <|bos|> prefix
        _inst(("Python indentation:", "    return 42")),
        _inst(("12 + 34 =", " 46")),
    ]

    for label, builder in (
        ("toy_12m", lambda: DenseTransformerLM(toy_12m_config())),
        ("toy_hero", lambda: LoopedTransformerLM(toy_hero_config("loop_mup", lpt_window=16))),
    ):
        torch.manual_seed(7)
        model = builder().eval()
        if getattr(model, "engram", None) is not None:
            with torch.no_grad():
                model.engram.conv_weight.normal_(0.0, 0.2)

        lm_b1 = TinyLLMLM(model, tok, device="cpu", batch_size=1, max_length=256)
        lm_b4 = TinyLLMLM(model, tok, device="cpu", batch_size=4, max_length=256)

        res_b1 = lm_b1.loglikelihood(reqs)
        res_b4 = lm_b4.loglikelihood(reqs)
        max_pad_diff = 0.0
        for (lp1, g1), (lp4, g4) in zip(res_b1, res_b4, strict=True):
            max_pad_diff = max(max_pad_diff, abs(lp1 - lp4))
            assert g1 == g4
        assert max_pad_diff < 1e-5, f"{label} pad contamination: {max_pad_diff:.3e}"

        # Direct manual F.log_softmax parity on empty-context & regular request.
        for req, (lp_got, g_got) in zip(reqs[:2], res_b1[:2], strict=True):
            ctx_ids, cont_ids = lm_b1._prepare_pair(*req.args)
            full = torch.tensor([ctx_ids + cont_ids], dtype=torch.int64)
            with torch.no_grad():
                logits, _ = model(full)
            lps = F.log_softmax(logits[0].float(), dim=-1)
            c_len = len(ctx_ids)
            pred = lps[c_len - 1 : c_len + len(cont_ids) - 1]
            tgt = torch.tensor(cont_ids, dtype=torch.int64)
            lp_ref = float(pred.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).sum().item())
            assert abs(lp_got - lp_ref) < 1e-5
            assert g_got == bool(torch.equal(pred.argmax(-1), tgt))

        # Rolling log-likelihood parity (returns list[float] in lm-eval 0.4.13).
        roll_text = "Short verification sentence for rolling log-likelihood parity."
        roll_scores = lm_b1.loglikelihood_rolling(
            [_inst((roll_text,), "loglikelihood_rolling")]
        )
        assert isinstance(roll_scores, list) and isinstance(roll_scores[0], float)
        ids = [BOS_TOKEN_ID, *tok.encode(roll_text).ids]
        with torch.no_grad():
            logits_r, _ = model(torch.tensor([ids], dtype=torch.int64))
        lps_r = F.log_softmax(logits_r[0].float(), dim=-1)
        tgt_r = torch.tensor(ids[1:], dtype=torch.int64)
        roll_ref = float(lps_r[:-1].gather(-1, tgt_r.unsqueeze(-1)).squeeze(-1).sum().item())
        assert abs(roll_scores[0] - roll_ref) < 1e-5

        # generate_until parity vs naive recomputed greedy decode.
        prompt = "The capital of France is"
        gen_out = lm_b1.generate_until(
            [_inst((prompt, {"until": ["\n"], "max_gen_toks": 8}), "generate_until")]
        )[0]
        cur = list(tok.encode(prompt).ids)
        naive_ids: list[int] = []
        for _ in range(8):
            with torch.no_grad():
                lg, _ = model(torch.tensor([cur], dtype=torch.int64))
            nxt = int(lg[0, -1, :].argmax(-1).item())
            if nxt == EOS_TOKEN_ID:
                break
            naive_ids.append(nxt)
            cur.append(nxt)
            txt = tok.decode(naive_ids)
            if "\n" in txt:
                break
        expected = tok.decode(naive_ids).split("\n")[0]
        assert gen_out == expected, f"{label} gen mismatch: {gen_out!r} != {expected!r}"
        print(
            f"\n[M13 Adapter {label}] pad_diff={max_pad_diff:.2e} | "
            f"roll_diff={abs(roll_scores[0] - roll_ref):.2e} | gen_parity=OK"
        )


@pytest.mark.cpu
def test_probes_needle_2k_8k_factual_manip_and_unplug() -> None:
    tok = load_tokenizer(TOKENIZER_PATH)

    # 1. Exact token length & needle distance > 128 across ALL 5 locked lengths.
    lengths = (512, 1024, 2048, 4096, 8192)
    needles = generate_needle_prompts(
        tok, lengths=lengths, n_prompts=3, seed=1234, min_distance=129
    )
    for L in lengths:
        assert len(needles[L]) == 3
        for s in needles[L]:
            assert s.length_tokens == L
            assert s.needle_distance_tokens > 128
            assert "Retrieve KEY" in s.prompt
            assert s.target.strip() in s.prompt

    # 2. Deterministic factual & 3 manipulation generators.
    f1 = generate_factual_prompts(n_prompts=12, seed=42)
    f2 = generate_factual_prompts(n_prompts=12, seed=42)
    assert f1 == f2 and len(f1) == 12
    m1 = generate_manipulation_prompts(n_per_task=10, seed=99)
    m2 = generate_manipulation_prompts(n_per_task=10, seed=99)
    assert m1 == m2
    assert set(m1.keys()) == {"string_reversal", "mod_arith", "bracket_match"}

    # 3. Unplug ablation: delta == 0.0 on toy_12m (no Engram), non-zero on toy_hero.
    torch.manual_seed(0)
    dense = DenseTransformerLM(toy_12m_config()).eval()
    ab_dense = run_engram_unplug_ablation(
        lambda unplug_engram: evaluate_factual_vs_manipulation(
            TinyLLMLM(dense, tok, device="cpu", batch_size=2, unplug_engram=unplug_engram),
            n_factual=4,
            n_manip_per_task=3,
            seed=1234,
        )["factual"]
    )
    assert ab_dense["delta"]["mean_logprob"] == 0.0

    torch.manual_seed(0)
    hero = LoopedTransformerLM(toy_hero_config("loop_mup")).eval()
    ab_hero = run_engram_unplug_ablation(
        lambda unplug_engram: evaluate_factual_vs_manipulation(
            TinyLLMLM(hero, tok, device="cpu", batch_size=2, unplug_engram=unplug_engram),
            n_factual=4,
            n_manip_per_task=3,
            seed=1234,
        )["factual"]
    )
    assert ab_hero["delta"]["mean_logprob"] != 0.0
    print(
        f"\n[M13 Probes] 512..8192 needle dist>128 OK | "
        f"unplug dense_d={ab_dense['delta']['mean_logprob']} | "
        f"hero_d={ab_hero['delta']['mean_logprob']}"
    )


@pytest.mark.sm75
def test_eval_stage1_smoke_sm75(tmp_path: Path) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")

    from scripts.eval_stage1 import run_smoke_local

    out_path = tmp_path / "m13_eval_smoke.json"
    report = run_smoke_local(out_path)
    assert out_path.is_file()
    assert report["peak_vram_mib"] <= 3.2 * 1024
    assert report["needle"]["n_dist_gt_128"] == 8
    assert "delta" in report["engram_unplug_ablation"]


@pytest.mark.cpu
def test_logits_to_keep_and_score_batch_parity() -> None:
    tok = load_tokenizer(TOKENIZER_PATH)
    for label, builder in (
        ("dense", lambda: DenseTransformerLM(toy_12m_config())),
        ("looped", lambda: LoopedTransformerLM(toy_hero_config("loop_mup", lpt_window=16))),
    ):
        torch.manual_seed(11)
        model = builder().eval()
        inp = torch.randint(3, 128, (2, 24), dtype=torch.int64)
        with torch.no_grad():
            full_logits, _ = model(inp)
            kept_1, _ = model(inp, logits_to_keep=1)
        assert kept_1.shape == (2, 1, full_logits.shape[-1])
        diff = float((kept_1 - full_logits[:, -1:, :]).abs().max().item())
        assert diff < 1e-6, f"{label} logits_to_keep=1 diff={diff:.3e}"

        # Boolean mask parity against manual full F.log_softmax.
        adapter = TinyLLMLM(model, tok, device="cpu", batch_size=2, max_length=64)
        reqs = [
            _inst(("Alpha beta gamma", " delta")),
            _inst(("One two", " three four five")),
        ]
        scores = adapter.loglikelihood(reqs)
        for req, (lp_got, g_got) in zip(reqs, scores, strict=True):
            ctx_ids, cont_ids = adapter._prepare_pair(*req.args)
            full_seq = torch.tensor([ctx_ids + cont_ids], dtype=torch.int64)
            with torch.no_grad():
                lg_full, _ = model(full_seq)
            lps = F.log_softmax(lg_full[0].float(), dim=-1)
            c_len = len(ctx_ids)
            pred = lps[c_len - 1 : c_len + len(cont_ids) - 1]
            tgt = torch.tensor(cont_ids, dtype=torch.int64)
            lp_ref = float(pred.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).sum().item())
            assert abs(lp_got - lp_ref) < 1e-5, f"{label} _score_batch diff={abs(lp_got - lp_ref)}"
            assert g_got == bool(torch.equal(pred.argmax(-1), tgt))


@pytest.mark.cpu
def test_batched_rolling_stop_string_and_needle_snapshot_parity() -> None:
    from src.eval.probes import _score_and_generate_needle_single_prefill, evaluate_needle_probe
    from src.model import toy_loop_config

    tok = load_tokenizer(TOKENIZER_PATH)
    roll_reqs = [
        _inst(("First short document for rolling batching.",), "loglikelihood_rolling"),
        _inst(
            ("Second slightly longer document to exercise multi-window rolling batching "
             "across padded batches with exact doc_id isolation.",),
            "loglikelihood_rolling",
        ),
        _inst(("Third doc.",), "loglikelihood_rolling"),
    ]
    needle_prompts = generate_needle_prompts(
        tok, lengths=(160,), n_prompts=3, seed=4321, min_distance=129
    )

    for label, builder in (
        ("toy_loop", lambda: LoopedTransformerLM(toy_loop_config("loop_mup", lpt_window=16))),
        ("toy_hero", lambda: LoopedTransformerLM(toy_hero_config("loop_mup", lpt_window=16))),
    ):
        torch.manual_seed(17)
        model = builder().eval()
        if getattr(model, "engram", None) is not None:
            with torch.no_grad():
                model.engram.conv_weight.normal_(0.0, 0.2)

        lm_b1 = TinyLLMLM(model, tok, device="cpu", batch_size=1, max_length=256)
        lm_b4 = TinyLLMLM(model, tok, device="cpu", batch_size=4, max_length=256)

        # 1. Batched loglikelihood_rolling matches batch_size=1 within < 1e-5.
        r1 = lm_b1.loglikelihood_rolling(roll_reqs)
        r4 = lm_b4.loglikelihood_rolling(roll_reqs)
        for v1, v4 in zip(r1, r4, strict=True):
            assert abs(v1 - v4) < 1e-5, f"{label} rolling batch diff={abs(v1 - v4):.3e}"

        # 2. Multi-token stop-string truncation matches naive reference.
        prompt = "def hello(x):"
        stop_list = ["\n\n", "."]
        gen_got = lm_b1.generate_until(
            [_inst((prompt, {"until": stop_list, "max_gen_toks": 12}), "generate_until")]
        )[0]
        cur = list(tok.encode(prompt).ids)
        naive_ids: list[int] = []
        for _ in range(12):
            with torch.no_grad():
                lg, _ = model(torch.tensor([cur], dtype=torch.int64))
            nxt = int(lg[0, -1, :].argmax(-1).item())
            if nxt == EOS_TOKEN_ID:
                break
            naive_ids.append(nxt)
            cur.append(nxt)
            txt = tok.decode(naive_ids)
            if any(s in txt for s in stop_list):
                break
        expected = tok.decode(naive_ids)
        best: int | None = None
        for s in stop_list:
            idx = expected.find(s)
            if idx != -1 and (best is None or idx < best):
                best = idx
        if best is not None:
            expected = expected[:best]
        assert gen_got == expected, f"{label} stop-string mismatch: {gen_got!r} != {expected!r}"

        # 3. Single-prefill Needle snapshot/restore parity vs separate loglikelihood+generate_until.
        for s in needle_prompts[160]:
            lp_ref, _g = lm_b1.loglikelihood([_inst((s.prompt, s.target), "loglikelihood")])[0]
            gen_ref = lm_b1.generate_until(
                [_inst((s.prompt, {"until": ["\n", "."], "max_gen_toks": 8}), "generate_until")]
            )[0]
            lp_got, gen_got = _score_and_generate_needle_single_prefill(
                lm_b1, s, max_gen_toks=8
            )
            assert abs(lp_got - lp_ref) < 1e-5, f"{label} needle lp diff={abs(lp_got - lp_ref)}"
            assert gen_got == gen_ref, f"{label} needle gen mismatch: {gen_got!r} != {gen_ref!r}"

        probe_res = evaluate_needle_probe(lm_b1, needle_prompts, max_gen_toks=8)
        assert probe_res["n_dist_gt_128"] == 3


@pytest.mark.cpu
def test_shared_loader_and_sv_spectrum_dynamic_counts(tmp_path: Path) -> None:
    from scripts.analyze_sv_spectrum import _analyze_model
    from src.eval import (
        build_stage1_model,
        load_stage1_checkpoint,
        parse_checkpoint_spec,
    )

    assert parse_checkpoint_spec("a=/tmp/x.pt", default_preset="arm0_dense") == (
        "a",
        "arm0_dense",
        "/tmp/x.pt",
    )
    assert parse_checkpoint_spec("h=toy_hero_p7a:/tmp/y.pt") == (
        "h",
        "toy_hero_p7a",
        "/tmp/y.pt",
    )

    inp = torch.randint(3, 128, (2, 16), dtype=torch.int64)
    for preset, expected_linears in (
        ("toy_loop_p7a", 28),
        ("toy_engram", 30),
        ("toy_hero_p7a", 30),
    ):
        model = build_stage1_model(preset, attn_backend="sdpa")
        ckpt = tmp_path / f"{preset}.pt"
        torch.save({"ema_weights": model.state_dict()}, ckpt)
        loaded = load_stage1_checkpoint(ckpt, preset, device="cpu", attn_backend="sdpa")
        sv = _analyze_model(loaded, inp, batch_chunk=2)
        assert sv["aggregate"]["n_layers"] == expected_linears
