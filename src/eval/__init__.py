"""Pinned Stage 1 evaluation adapter, open-gap probes & unplug ablation (M13)."""

from src.eval.checkpoints import (
    STAGE1_PRESETS,
    build_stage1_model,
    extract_state_dict,
    load_stage1_checkpoint,
    parse_checkpoint_spec,
)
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
from src.eval.profiler_sm75 import (
    GPUTelemetry,
    arm_param_summary,
    cleanup_cuda,
    compute_kv_slope_bytes,
    detect_throttling,
    measure_batch1_throughput,
    measure_kv_scaling,
    parse_nvidia_smi_csv,
    prepare_model_for_sm75,
    query_gpu_telemetry,
    wait_for_cooldown,
)

__all__ = [
    "GPUTelemetry",
    "NeedleSample",
    "ProbeSample",
    "STAGE1_PRESETS",
    "TinyLLMLM",
    "arm_param_summary",
    "build_stage1_model",
    "chance_adjusted_score",
    "cleanup_cuda",
    "compute_bpb",
    "compute_kv_slope_bytes",
    "detect_throttling",
    "evaluate_factual_vs_manipulation",
    "evaluate_needle_probe",
    "extract_state_dict",
    "generate_factual_prompts",
    "generate_manipulation_prompts",
    "generate_needle_prompts",
    "load_stage1_checkpoint",
    "measure_batch1_throughput",
    "measure_kv_scaling",
    "parse_checkpoint_spec",
    "parse_nvidia_smi_csv",
    "prepare_model_for_sm75",
    "query_gpu_telemetry",
    "run_engram_unplug_ablation",
    "wait_for_cooldown",
]
