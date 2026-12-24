"""Additive stratified PopQA (n=1,000) evaluation for Stage 1 checkpoints (Wave 1).

Caches akariasai/PopQA locally in artifacts/eval_cache/popqa_1000.jsonl (gitignored),
stratified deterministically by s_pop (500 highest High-Freq, 500 lowest Long-Tail).
Leaves src/eval/probes.py's offline n=100 factual probe completely untouched.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from lm_eval.api.instance import Instance

from src.data.tokenizer import load_tokenizer
from src.eval import load_stage1_checkpoint, parse_checkpoint_spec
from src.eval.lm_eval_adapter import TinyLLMLM
from src.eval.probes import generate_factual_prompts

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TOKENIZER = REPO_ROOT / "artifacts" / "tokenizer" / "tokenizer.json"
DEFAULT_CACHE = REPO_ROOT / "artifacts" / "eval_cache" / "popqa_1000.jsonl"
DEFAULT_OUT = REPO_ROOT / "logs" / "eval" / "popqa_arm0_vs_arm1.json"


def _parse_possible_answers(raw: Any) -> list[str]:
    if isinstance(raw, list):
        return [str(x) for x in raw if str(x).strip()]
    if isinstance(raw, str):
        s = raw.strip()
        if s.startswith("["):
            try:
                parsed = json.loads(s)
                if isinstance(parsed, list):
                    return [str(x) for x in parsed if str(x).strip()]
            except json.JSONDecodeError:
                pass
        return [s] if s else []
    return [str(raw)] if raw is not None else []


def ensure_popqa_cache(cache_path: Path, *, per_tier: int = 500) -> list[dict[str, Any]]:
    """Build or load deterministic s_pop-stratified PopQA JSONL cache."""
    if cache_path.is_file():
        rows = [json.loads(line) for line in cache_path.read_text(encoding="utf-8").splitlines()
                if line.strip()]
        if len(rows) == 2 * per_tier:
            return rows

    from datasets import load_dataset

    ds = load_dataset("akariasai/PopQA", split="test")
    parsed_rows: list[dict[str, Any]] = []
    for idx, row in enumerate(ds):
        answers = _parse_possible_answers(row.get("possible_answers"))
        q = str(row.get("question", "")).strip()
        if not q or not answers:
            continue
        s_pop_raw = row.get("s_pop", 0)
        s_pop = int(s_pop_raw) if s_pop_raw is not None else 0
        row_id = int(row.get("id", idx))
        parsed_rows.append(
            {
                "id": row_id,
                "question": q,
                "possible_answers": answers,
                "s_pop": s_pop,
            }
        )

    if len(parsed_rows) < 2 * per_tier:
        raise RuntimeError(
            f"PopQA has only {len(parsed_rows)} valid rows (< {2 * per_tier})"
        )

    # Sort deterministically by s_pop descending, then id ascending.
    parsed_rows.sort(key=lambda r: (-r["s_pop"], r["id"]))
    high_freq = [{**r, "tier": "high_freq"} for r in parsed_rows[:per_tier]]
    long_tail = [{**r, "tier": "long_tail"} for r in parsed_rows[-per_tier:]]
    stratified = high_freq + long_tail

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("w", encoding="utf-8") as f:
        for rec in stratified:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return stratified


def _score_popqa_rows(
    adapter: TinyLLMLM,
    cache_path: Path,
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    # Reuse existing generate_factual_prompts schema for consistent prompt/target formatting.
    # For tier splits, filter by row order matching cache_path.
    samples = generate_factual_prompts(n_prompts=len(rows), popqa_jsonl_path=cache_path)
    assert len(samples) == len(rows)
    reqs = [
        Instance(request_type="loglikelihood", doc={}, arguments=(s.prompt, s.target), idx=i)
        for i, s in enumerate(samples)
    ]
    out = adapter.loglikelihood(reqs)

    def _agg(indices: list[int]) -> dict[str, Any]:
        lps = [out[i][0] for i in indices]
        ems = [1.0 if out[i][1] else 0.0 for i in indices]
        return {
            "n_prompts": len(indices),
            "mean_logprob": round(sum(lps) / max(1, len(lps)), 5),
            "greedy_exact_match": round(sum(ems) / max(1, len(ems)), 5),
        }

    high_idxs = [i for i, r in enumerate(rows) if r["tier"] == "high_freq"]
    low_idxs = [i for i, r in enumerate(rows) if r["tier"] == "long_tail"]
    all_idxs = list(range(len(rows)))
    return {
        "high_freq": _agg(high_idxs),
        "long_tail": _agg(low_idxs),
        "overall": _agg(all_idxs),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stratified PopQA (n=1000) eval for Stage 1 arms.")
    parser.add_argument(
        "--checkpoint",
        action="append",
        default=[],
        help="Checkpoint spec LABEL=PATH or LABEL=MODEL:PATH (repeatable)",
    )
    parser.add_argument("--model", type=str, default="arm0_dense", help="Default preset name")
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()

    rows = ensure_popqa_cache(args.cache, per_tier=500)
    high_pops = [r["s_pop"] for r in rows if r["tier"] == "high_freq"]
    low_pops = [r["s_pop"] for r in rows if r["tier"] == "long_tail"]

    tok = load_tokenizer(DEFAULT_TOKENIZER)
    dev = torch.device(args.device)
    if args.checkpoint:
        specs = [parse_checkpoint_spec(item, default_preset=args.model) for item in args.checkpoint]
    else:
        specs = [
            (
                "arm0_dense_adamw",
                "arm0_dense",
                str(REPO_ROOT / "artifacts" / "checkpoints" / "arm0_ema_final.pt"),
            ),
            (
                "arm1_dense_muon",
                "arm0_dense",
                str(REPO_ROOT / "artifacts" / "checkpoints" / "arm1_ema_final.pt"),
            ),
        ]

    results: dict[str, Any] = {}
    for label, preset, ckpt_str in specs:
        ckpt = Path(ckpt_str)
        model = load_stage1_checkpoint(ckpt, preset, device=dev, attn_backend="sdpa")
        adapter = TinyLLMLM(
            model, tok, device=dev, batch_size=args.batch_size, max_length=256, precision="fp32"
        )
        rel_ckpt = str(ckpt.relative_to(REPO_ROOT)) if ckpt.is_relative_to(REPO_ROOT) else str(ckpt)
        results[label] = {
            "model_preset": preset,
            "checkpoint": rel_ckpt,
            **_score_popqa_rows(adapter, args.cache, rows),
        }
        del adapter, model
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    delta: dict[str, dict[str, float]] | None = None
    if "arm0_dense_adamw" in results and "arm1_dense_muon" in results:
        a0 = results["arm0_dense_adamw"]
        a1 = results["arm1_dense_muon"]
        delta = {}
        for tier in ("high_freq", "long_tail", "overall"):
            delta[tier] = {
                "mean_logprob": round(a1[tier]["mean_logprob"] - a0[tier]["mean_logprob"], 5),
                "greedy_exact_match": round(
                    a1[tier]["greedy_exact_match"] - a0[tier]["greedy_exact_match"], 5
                ),
            }

    payload: dict[str, Any] = {
        "dataset": "akariasai/PopQA",
        "split": "test",
        "cache_path": str(args.cache.relative_to(REPO_ROOT)),
        "stratification": {
            "method": "s_pop top-500 high_freq + bottom-500 long_tail (tie-broken by id)",
            "high_freq_s_pop_range": [min(high_pops), max(high_pops)],
            "long_tail_s_pop_range": [min(low_pops), max(low_pops)],
        },
        "device": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu",
        "precision": "fp32",
        "arms": results,
    }
    if delta is not None:
        payload["delta_arm1_minus_arm0"] = delta
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"arms": list(results.keys()), "out": str(args.out)}, indent=2))


if __name__ == "__main__":
    main()
