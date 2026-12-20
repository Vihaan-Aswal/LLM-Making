"""Pinned Stage 1 evaluation adapter, open-gap probes & unplug ablation (M13)."""

from src.eval.lm_eval_adapter import TinyLLMLM, chance_adjusted_score, compute_bpb
from src.eval.probes import (
    NeedleSample,
    ProbeSample,
    evaluate_factual_vs_manipulation,
    evaluate_needle_probe,
    generate_factual_prompts,
    generate_manipulation_prompts,
    generate_needle_prompts,
    run_engram_unplug_ablation,
)

__all__ = [
    "NeedleSample",
    "ProbeSample",
    "TinyLLMLM",
    "chance_adjusted_score",
    "compute_bpb",
    "evaluate_factual_vs_manipulation",
    "evaluate_needle_probe",
    "generate_factual_prompts",
    "generate_manipulation_prompts",
    "generate_needle_prompts",
    "run_engram_unplug_ablation",
]
