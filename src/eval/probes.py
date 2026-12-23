"""Deterministic offline Stage 1 open-gap probes & $0 Engram-unplug ablation (M13).

Implements:
  1. 2K-8K Needle-in-a-Haystack / Associative Key-Value Copy Probe ([P09] blind spot).
     Verified token distance > w=128 at L in {512, 1024, 2048, 4096, 8192}.
  2. Factual Entity vs. Algorithmic Manipulation Split ([P02]/[P05] Dual-Spine test):
     - Offline deterministic factual completion benchmark (+ optional local PopQA JSONL)
     - 3 manipulation generators: string_reversal, mod_arith, bracket_match
  3. $0 alpha_t=0 Engram-Unplug Ablation runner (ADR-018).
"""

from __future__ import annotations

import json
import random
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from lm_eval.api.instance import Instance
from tokenizers import Tokenizer

from src.data.tokenizer import EOS_TOKEN_ID
from src.eval.lm_eval_adapter import TinyLLMLM, _model_has_engram
from src.model.looped import LPTKVCache

_DISTRACTOR_SENTENCES: tuple[str, ...] = (
    "The morning mist drifted quietly across the cedar ridge below the observatory.",
    "Archive boxes numbered by quarter were stacked neatly along the west corridor.",
    "Engineers checked the valve pressure before restarting the cooling loop.",
    "A distant freight train crossed the steel bridge as the rain subsided.",
    "Catalog cards in the basement drawer documented decades of local rainfall.",
    "The vessel rounded the harbor breakwater just before the tide shifted outward.",
    "Fresh timber arrived on Tuesday to reinforce the upper walkway planks.",
    "Students sketched the limestone outcrop during the afternoon field survey.",
    "Signal lamps along the rural track switched from amber to steady green.",
    "The workshop bench held brass calipers, cedar shims, and rolled blueprints.",
    "Migratory geese rested on the shallow lagoon before continuing northward.",
    "Maintenance crews cleared fallen branches from the gravel access road.",
)

# Deterministic offline factual entity completions (unambiguous single-fact answers).
_OFFLINE_FACTUAL_SEED_BANK: tuple[tuple[str, str], ...] = (
    ("The capital city of France is", " Paris"),
    ("The capital city of Japan is", " Tokyo"),
    ("The capital city of Italy is", " Rome"),
    ("The capital city of Germany is", " Berlin"),
    ("The capital city of Spain is", " Madrid"),
    ("The capital city of Canada is", " Ottawa"),
    ("The capital city of Australia is", " Canberra"),
    ("The capital city of Egypt is", " Cairo"),
    ("The capital city of Brazil is", " Brasilia"),
    ("The capital city of India is", " New Delhi"),
    ("The chemical symbol for gold is", " Au"),
    ("The chemical symbol for silver is", " Ag"),
    ("The chemical symbol for iron is", " Fe"),
    ("The chemical symbol for sodium is", " Na"),
    ("The chemical symbol for copper is", " Cu"),
    ("The chemical symbol for potassium is", " K"),
    ("The chemical symbol for oxygen is", " O"),
    ("The chemical symbol for carbon is", " C"),
    ("The largest planet in our solar system is", " Jupiter"),
    ("The planet closest to the Sun is", " Mercury"),
    ("The Red Planet is commonly known as", " Mars"),
    ("The Earth orbits around the", " Sun"),
    ("Water freezes at zero degrees", " Celsius"),
    ("The boiling point of water at sea level is 100 degrees", " Celsius"),
    ("The author of Hamlet is William", " Shakespeare"),
    ("The author of The Odyssey is", " Homer"),
    ("The Mona Lisa was painted by Leonardo da", " Vinci"),
    ("The theory of relativity was developed by Albert", " Einstein"),
    ("The longest river in Africa is the", " Nile"),
    ("The highest mountain above sea level is Mount", " Everest"),
    ("The largest ocean on Earth is the", " Pacific"),
    ("The smallest continent by land area is", " Australia"),
    ("The currency of the United Kingdom is the", " pound"),
    ("The currency of Japan is the", " yen"),
    ("The human body pumps blood using the", " heart"),
    ("Plants absorb carbon dioxide during", " photosynthesis"),
    ("A triangle has exactly three", " sides"),
    ("A hexagon has exactly six", " sides"),
    ("A square has four equal", " sides"),
    ("The first prime number is", " 2"),
)


@dataclass(frozen=True)
class NeedleSample:
    """Single Needle-in-a-Haystack associative key-value copy item."""

    prompt: str
    target: str
    length_tokens: int
    needle_distance_tokens: int
    needle_depth: float


@dataclass(frozen=True)
class ProbeSample:
    """Single factual or algorithmic manipulation prompt."""

    prompt: str
    target: str
    category: str


def _make_alphanum(rng: random.Random, length: int) -> str:
    alphabet = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
    return "".join(rng.choice(alphabet) for _ in range(length))


def generate_needle_prompts(
    tokenizer: Tokenizer,
    *,
    lengths: tuple[int, ...] = (512, 1024, 2048, 4096, 8192),
    n_prompts: int = 200,
    seed: int = 1234,
    min_distance: int = 129,
) -> dict[int, list[NeedleSample]]:
    """Generate deterministic Needle-in-a-Haystack prompts at exact token lengths L.

    Guarantees needle_distance_tokens >= min_distance (> w=128) in actual tokenizer space.
    """
    rng = random.Random(seed)
    out: dict[int, list[NeedleSample]] = {}
    # Pre-tokenize the 12 constant distractor sentences once (avoids ~210k redundant encodes).
    distractor_ids: tuple[list[int], ...] = tuple(
        list(tokenizer.encode(f" {s}").ids) for s in _DISTRACTOR_SENTENCES
    )
    n_distractors = len(distractor_ids)

    def _build_filler(n_toks: int, seed_offset: int) -> list[int]:
        buf: list[int] = []
        sent_idx = seed_offset
        while len(buf) < n_toks:
            buf.extend(distractor_ids[sent_idx % n_distractors])
            sent_idx += 1
        return buf[:n_toks]

    for target_len in lengths:
        if target_len <= min_distance + 24:
            raise ValueError(
                f"target_len={target_len} too small for min_distance={min_distance}"
            )
        samples: list[NeedleSample] = []
        for idx in range(n_prompts):
            key = _make_alphanum(rng, 4)
            val = _make_alphanum(rng, 4)
            needle_text = f" KEY {key} = {val}."
            query_text = f"\nRetrieve KEY {key} ="
            target_text = f" {val}"

            needle_ids = list(tokenizer.encode(needle_text).ids)
            query_ids = list(tokenizer.encode(query_text).ids)

            # Controlled depth spanning early-to-late while enforcing distance >= min_distance.
            max_prefix = target_len - len(query_ids) - len(needle_ids) - min_distance
            if max_prefix < 4:
                max_prefix = 4
            depth_frac = 0.1 + 0.75 * ((idx % 10) / 9.0) if n_prompts > 1 else 0.3
            prefix_budget = max(4, min(max_prefix, int(round(max_prefix * depth_frac))))
            suffix_budget = target_len - prefix_budget - len(needle_ids) - len(query_ids)
            assert suffix_budget >= min_distance, (
                f"suffix_budget={suffix_budget} < min_distance={min_distance}"
            )

            prefix_ids = _build_filler(prefix_budget, rng.randint(0, 999))
            suffix_ids = _build_filler(suffix_budget, rng.randint(0, 999))

            full_ids = prefix_ids + needle_ids + suffix_ids + query_ids
            assert len(full_ids) == target_len
            # Re-decode to text prompt, keeping verified token distance >= min_distance.
            prompt_text = str(tokenizer.decode(full_ids))
            needle_dist = len(suffix_ids) + len(query_ids)
            samples.append(
                NeedleSample(
                    prompt=prompt_text,
                    target=target_text,
                    length_tokens=len(full_ids),
                    needle_distance_tokens=needle_dist,
                    needle_depth=round(prefix_budget / float(target_len), 4),
                )
            )
        out[target_len] = samples
    return out


def _make_inst(args: tuple[Any, ...], req_type: str = "loglikelihood") -> Instance:
    return Instance(request_type=req_type, doc={}, arguments=args, idx=0)


@torch.no_grad()
def _score_and_generate_needle_single_prefill(
    adapter: TinyLLMLM,
    sample: NeedleSample,
    *,
    max_gen_toks: int,
    stop_seqs: tuple[str, ...] = ("\n", "."),
) -> tuple[float, str]:
    """Prefill prompt once, snapshot mutable KV/Engram state, score target, restore, decode."""
    ctx_ids, cont_ids = adapter._prepare_pair(sample.prompt, sample.target)
    max_ctx = max(1, adapter.max_length - max_gen_toks)
    if not cont_ids or max_gen_toks <= 0 or len(ctx_ids) > max_ctx:
        lp_val, _g = adapter.loglikelihood(
            [_make_inst((sample.prompt, sample.target), "loglikelihood")]
        )[0]
        gen_txt = adapter.generate_until(
            [
                _make_inst(
                    (sample.prompt, {"until": list(stop_seqs), "max_gen_toks": max_gen_toks}),
                    "generate_until",
                )
            ]
        )[0]
        return lp_val, gen_txt

    p_len = len(ctx_ids)
    total_cap = p_len + max(len(cont_ids), max_gen_toks)
    model_dtype = next(adapter.model.parameters()).dtype
    kv_cache = adapter.model.make_kv_cache(  # type: ignore[operator]
        batch_size=1, max_seq_len=total_cap, dtype=model_dtype, device=adapter.device
    )
    has_engram = _model_has_engram(adapter.model)
    eng_hist = (
        adapter.model.make_engram_history(  # type: ignore[operator]
            batch_size=1, dtype=model_dtype, device=adapter.device
        )
        if has_engram
        else None
    )

    # 1. Single prompt prefill.
    inp = torch.tensor([ctx_ids], dtype=torch.int64, device=adapter.device)
    pos = torch.arange(p_len, dtype=torch.int64, device=adapter.device).unsqueeze(0)
    first_logits = adapter._forward_logits(
        inp,
        pos_id=pos,
        doc_id=None,
        kv_cache=kv_cache,
        engram_history=eng_hist,
        logits_to_keep=1,
    )  # [1, 1, V]

    # 2. Snapshot mutable ring buffers & EngramDecodeHistory BEFORE scoring continuation.
    saved_seq_pos = kv_cache.seq_pos
    saved_ring_k: list[list[torch.Tensor]] | None = None
    saved_ring_v: list[list[torch.Tensor]] | None = None
    if isinstance(kv_cache, LPTKVCache):
        saved_ring_k = [[t.clone() for t in loop_list] for loop_list in kv_cache.ring_k]
        saved_ring_v = [[t.clone() for t in loop_list] for loop_list in kv_cache.ring_v]
    saved_eng: tuple[torch.Tensor, torch.Tensor, torch.Tensor, int] | None = None
    if eng_hist is not None:
        saved_eng = (
            eng_hist.prev_tokens.clone(),
            eng_hist.prev_doc_ids.clone(),
            eng_hist.prev_u_norm.clone(),
            eng_hist.seq_pos,
        )

    # 3. Exact continuation log-prob using first_logits for token 0 and one forward for the rest.
    lp0 = F.log_softmax(first_logits[0, -1, :], dim=-1)[cont_ids[0]]
    sum_lp = float(lp0.item())
    if len(cont_ids) > 1:
        c_inp = torch.tensor([cont_ids[:-1]], dtype=torch.int64, device=adapter.device)
        c_pos = torch.arange(
            p_len, p_len + len(cont_ids) - 1, dtype=torch.int64, device=adapter.device
        ).unsqueeze(0)
        rest_logits = adapter._forward_logits(
            c_inp,
            pos_id=c_pos,
            doc_id=None,
            kv_cache=kv_cache,
            engram_history=eng_hist,
        )  # [1, len(cont)-1, V]
        rest_lps = F.log_softmax(rest_logits[0], dim=-1)
        rest_tgt = torch.tensor(cont_ids[1:], dtype=torch.int64, device=adapter.device)
        sum_lp += float(rest_lps.gather(dim=-1, index=rest_tgt.unsqueeze(-1)).squeeze(-1).sum())

    # 4. Restore snapshot so LPT rings & Engram history match fresh post-prefill state identically.
    kv_cache.seq_pos = saved_seq_pos
    if isinstance(kv_cache, LPTKVCache) and saved_ring_k is not None and saved_ring_v is not None:
        for r_i, loop_list in enumerate(kv_cache.ring_k):
            for c_i, t in enumerate(loop_list):
                t.copy_(saved_ring_k[r_i][c_i])
        for r_i, loop_list in enumerate(kv_cache.ring_v):
            for c_i, t in enumerate(loop_list):
                t.copy_(saved_ring_v[r_i][c_i])
    if eng_hist is not None and saved_eng is not None:
        eng_hist.prev_tokens.copy_(saved_eng[0])
        eng_hist.prev_doc_ids.copy_(saved_eng[1])
        eng_hist.prev_u_norm.copy_(saved_eng[2])
        eng_hist.seq_pos = saved_eng[3]

    # 5. Greedy decode reusing first_logits and static [1, 1] token/pos buffers.
    next_tok = int(first_logits[0, -1, :].argmax(dim=-1).item())
    gen_ids: list[int] = []
    tail_toks = max(8, max(len(s) for s in stop_seqs) + 4)
    tok_buf = torch.empty((1, 1), dtype=torch.int64, device=adapter.device)
    pos_buf = torch.empty((1, 1), dtype=torch.int64, device=adapter.device)
    for step in range(max_gen_toks):
        if next_tok == EOS_TOKEN_ID:
            break
        gen_ids.append(next_tok)
        tail_txt = adapter._decode(gen_ids[-tail_toks:])
        if any(s in tail_txt for s in stop_seqs):
            break
        if step + 1 >= max_gen_toks:
            break
        tok_buf.fill_(next_tok)
        pos_buf.fill_(p_len + step)
        step_logits = adapter._forward_logits(
            tok_buf, pos_id=pos_buf, doc_id=None, kv_cache=kv_cache, engram_history=eng_hist
        )
        next_tok = int(step_logits[0, -1, :].argmax(dim=-1).item())

    text_out = adapter._decode(gen_ids)
    best_pos: int | None = None
    for s in stop_seqs:
        idx = text_out.find(s)
        if idx != -1 and (best_pos is None or idx < best_pos):
            best_pos = idx
    if best_pos is not None:
        text_out = text_out[:best_pos]
    return sum_lp, text_out


def evaluate_needle_probe(
    adapter: TinyLLMLM,
    prompts_by_len: dict[int, list[NeedleSample]],
    *,
    max_gen_toks: int = 8,
    run_generation: bool = True,
) -> dict[str, Any]:
    """Score Needle prompts by continuous log-prob and optional greedy exact match."""
    by_length: dict[str, dict[str, Any]] = {}
    all_lps: list[float] = []
    all_em: list[float] = []
    gt128_lps: list[float] = []
    gt128_em: list[float] = []

    for length, samples in sorted(prompts_by_len.items()):
        if run_generation:
            lps = []
            ems = []
            for s in samples:
                lp_val, gen_txt = _score_and_generate_needle_single_prefill(
                    adapter, s, max_gen_toks=max_gen_toks
                )
                lps.append(lp_val)
                ems.append(1.0 if gen_txt.strip() == s.target.strip() else 0.0)
        else:
            ll_reqs = [_make_inst((s.prompt, s.target), "loglikelihood") for s in samples]
            ll_out = adapter.loglikelihood(ll_reqs)
            lps = [lp for lp, _g in ll_out]
            ems = [1.0 if g else 0.0 for _lp, g in ll_out]

        for s, lp, em in zip(samples, lps, ems, strict=True):
            all_lps.append(lp)
            all_em.append(em)
            if s.needle_distance_tokens > 128:
                gt128_lps.append(lp)
                gt128_em.append(em)

        by_length[str(length)] = {
            "n_prompts": len(samples),
            "mean_logprob": round(sum(lps) / max(1, len(lps)), 5),
            "exact_match": round(sum(ems) / max(1, len(ems)), 5),
            "mean_distance_tokens": round(
                sum(s.needle_distance_tokens for s in samples) / max(1, len(samples)), 1
            ),
        }

    return {
        "by_length": by_length,
        "overall_mean_logprob": round(sum(all_lps) / max(1, len(all_lps)), 5),
        "overall_exact_match": round(sum(all_em) / max(1, len(all_em)), 5),
        "dist_gt_128_mean_logprob": round(sum(gt128_lps) / max(1, len(gt128_lps)), 5),
        "dist_gt_128_exact_match": round(sum(gt128_em) / max(1, len(gt128_em)), 5),
        "n_dist_gt_128": len(gt128_lps),
    }


def generate_factual_prompts(
    *,
    n_prompts: int = 100,
    seed: int = 1234,
    popqa_jsonl_path: str | Path | None = None,
) -> list[ProbeSample]:
    """Generate deterministic offline factual prompts (or load optional local PopQA JSONL)."""
    if popqa_jsonl_path is not None:
        path = Path(popqa_jsonl_path)
        samples: list[ProbeSample] = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if len(samples) >= n_prompts:
                    break
                row = json.loads(line)
                q = str(row["question"])
                ans_raw = row.get("possible_answers") or row.get("answer")
                ans = ans_raw[0] if isinstance(ans_raw, list) else str(ans_raw)
                samples.append(ProbeSample(prompt=q, target=f" {ans}", category="popqa"))
        return samples

    rng = random.Random(seed)
    bank = list(_OFFLINE_FACTUAL_SEED_BANK)
    rng.shuffle(bank)
    templates = (
        "{p}",
        "Fact: {p}",
        "Question: Complete the statement. {p}",
    )
    out: list[ProbeSample] = []
    for i in range(n_prompts):
        p, t = bank[i % len(bank)]
        tmpl = templates[(i // len(bank)) % len(templates)]
        out.append(ProbeSample(prompt=tmpl.format(p=p), target=t, category="factual_offline"))
    return out


def generate_manipulation_prompts(
    *,
    n_per_task: int = 100,
    seed: int = 1234,
) -> dict[str, list[ProbeSample]]:
    """Generate 3 deterministic algorithmic manipulation suites (reversal, mod_arith, brackets)."""
    rng = random.Random(seed)
    letters = "abcdefghjkmnpqrstuvwxyz"

    # 1. String reversal (4-7 space-separated letters).
    reversal: list[ProbeSample] = []
    for _ in range(n_per_task):
        k = rng.randint(4, 7)
        chars = [rng.choice(letters) for _ in range(k)]
        prompt = f"Reverse: {' '.join(chars)} ->"
        target = f" {' '.join(reversed(chars))}"
        reversal.append(ProbeSample(prompt=prompt, target=target, category="string_reversal"))

    # 2. 2-digit modular arithmetic.
    mod_arith: list[ProbeSample] = []
    for i in range(n_per_task):
        a = rng.randint(10, 99)
        b = rng.randint(10, 99)
        m = rng.choice((7, 11, 13, 17, 19, 23))
        if i % 2 == 0:
            val = (a + b) % m
            prompt = f"Compute ({a} + {b}) mod {m} ="
        else:
            val = (a * b) % m
            prompt = f"Compute ({a} * {b}) mod {m} ="
        mod_arith.append(ProbeSample(prompt=prompt, target=f" {val}", category="mod_arith"))

    # 3. Bracket matching / next closing bracket prediction.
    pairs = {"(": ")", "[": "]", "{": "}"}
    opens = list(pairs.keys())
    brackets: list[ProbeSample] = []
    for _ in range(n_per_task):
        depth = rng.randint(2, 5)
        stack: list[str] = []
        seq: list[str] = []
        for _ in range(depth):
            op = rng.choice(opens)
            seq.append(op)
            stack.append(op)
        # Close a random subset so at least 1 remains open.
        n_close = rng.randint(0, max(0, depth - 1))
        for _ in range(n_close):
            seq.append(pairs[stack.pop()])
        prompt = f"Next closing bracket for {' '.join(seq)} is"
        target = f" {pairs[stack[-1]]}"
        brackets.append(ProbeSample(prompt=prompt, target=target, category="bracket_match"))

    return {
        "string_reversal": reversal,
        "mod_arith": mod_arith,
        "bracket_match": brackets,
    }


def _score_samples(adapter: TinyLLMLM, samples: list[ProbeSample]) -> dict[str, Any]:
    reqs = [_make_inst((s.prompt, s.target), "loglikelihood") for s in samples]
    out = adapter.loglikelihood(reqs)
    mean_lp = sum(lp for lp, _g in out) / max(1, len(out))
    greedy_acc = sum(1.0 if g else 0.0 for _lp, g in out) / max(1, len(out))
    return {
        "n_prompts": len(samples),
        "mean_logprob": round(mean_lp, 5),
        "greedy_exact_match": round(greedy_acc, 5),
    }


def evaluate_factual_vs_manipulation(
    adapter: TinyLLMLM,
    *,
    n_factual: int = 100,
    n_manip_per_task: int = 100,
    seed: int = 1234,
    popqa_jsonl_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run Factual-vs-Manipulation Dual-Spine split evaluation."""
    factual_samples = generate_factual_prompts(
        n_prompts=n_factual, seed=seed, popqa_jsonl_path=popqa_jsonl_path
    )
    manip_by_task = generate_manipulation_prompts(n_per_task=n_manip_per_task, seed=seed + 1)

    factual_res = _score_samples(adapter, factual_samples)
    manip_res: dict[str, dict[str, Any]] = {}
    for task_name, samples in manip_by_task.items():
        manip_res[task_name] = _score_samples(adapter, samples)

    manip_mean_lp = sum(v["mean_logprob"] for v in manip_res.values()) / max(1, len(manip_res))
    manip_mean_em = sum(v["greedy_exact_match"] for v in manip_res.values()) / max(
        1, len(manip_res)
    )
    return {
        "factual": factual_res,
        "manipulation_by_task": manip_res,
        "manipulation_mean_logprob": round(manip_mean_lp, 5),
        "manipulation_mean_exact_match": round(manip_mean_em, 5),
    }


def run_engram_unplug_ablation(
    eval_fn: Callable[..., dict[str, float]],
) -> dict[str, Any]:
    """Run $0 alpha_t=0 Engram-unplug ablation (ADR-018) with zero extra training."""
    plugged = eval_fn(unplug_engram=False)
    unplugged = eval_fn(unplug_engram=True)
    delta: dict[str, float] = {}
    for k in plugged:
        if k in unplugged and isinstance(plugged[k], (int, float)):
            delta[k] = round(float(unplugged[k]) - float(plugged[k]), 6)
    return {
        "plugged": plugged,
        "unplugged": unplugged,
        "delta": delta,
    }
