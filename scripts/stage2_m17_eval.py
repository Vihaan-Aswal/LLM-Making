"""Stage 2 M17 GBNF tool-calling + bwrap pre-RL evaluation runner.

Modes:
  --smoke : Run 2-prompt smoke gate against MiniCPM5-2B-SFT-Q4_K_M.gguf.
  --run   : Run full 24-task suite on both MiniCPM5-2B-SFT and MiniCPM5-2B,
            saving logs/stage2/m17_pre_rl_baseline.json.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from src.stage2.harness import (
    LlamaServerSession,
    ServerConfig,
    run_task,
    summarize_results,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
TASKS_PATH = REPO_ROOT / "eval" / "stage2_bench_tasks.json"
OUT_PATH = REPO_ROOT / "logs" / "stage2" / "m17_pre_rl_baseline.json"
SFT_GGUF = REPO_ROOT / "artifacts" / "stage2" / "models" / "gguf" / "MiniCPM5-2B-SFT-Q4_K_M.gguf"
BASE_GGUF = REPO_ROOT / "artifacts" / "stage2" / "models" / "gguf" / "MiniCPM5-2B-Q4_K_M.gguf"


def _run_model_suite(
    label: str,
    gguf_path: Path,
    tasks: list[dict[str, Any]],
    *,
    max_turns: int = 4,
    config: ServerConfig | None = None,
) -> dict[str, Any]:
    cfg = config or ServerConfig()
    t0 = time.monotonic()
    results: list[dict[str, Any]] = []
    with LlamaServerSession(gguf_path, cfg) as srv:
        for idx, task in enumerate(tasks, start=1):
            r = run_task(task, srv.generate, max_turns=max_turns)
            results.append(r)
            status = "PASS" if r["r_exec"] == 1 else "FAIL"
            print(
                f"[{label}] {idx:02d}/{len(tasks)} {task['id']:<26} {status} "
                f"turns={r['turns_used']} tc={r['tool_calls_valid']}/{r['tool_calls_total']} "
                f"({r['wall_s']:.2f}s) {r['grade_detail']}",
                flush=True,
            )
        peak_vram = srv.peak_vram_mib
    total_wall = time.monotonic() - t0
    return summarize_results(label, results, peak_vram_mib=peak_vram, total_wall_s=total_wall)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2 M17 pre-RL GBNF+bwrap evaluator.")
    parser.add_argument("--smoke", action="store_true", help="Run 2-prompt smoke gate on SFT.")
    parser.add_argument("--run", action="store_true", help="Run full 24-task eval on both models.")
    parser.add_argument("--tasks", type=Path, default=TASKS_PATH)
    parser.add_argument("--out", type=Path, default=OUT_PATH)
    args = parser.parse_args()

    all_tasks = json.loads(args.tasks.read_text(encoding="utf-8"))
    if args.smoke:
        smoke_tasks = [
            next(t for t in all_tasks if t["id"] == "py_01_off_by_one"),
            next(t for t in all_tasks if t["id"] == "abs_01_missing_file"),
        ]
        summary = _run_model_suite("MiniCPM5-2B-SFT-smoke", SFT_GGUF, smoke_tasks)
        print(json.dumps(summary, indent=2))
        return

    if not args.run:
        parser.error("Pass --smoke or --run.")

    sft_res = _run_model_suite("MiniCPM5-2B-SFT", SFT_GGUF, all_tasks)
    base_res = _run_model_suite("MiniCPM5-2B", BASE_GGUF, all_tasks)

    payload: dict[str, Any] = {
        "tasks_path": str(args.tasks.relative_to(REPO_ROOT)),
        "n_tasks": len(all_tasks),
        "config": {
            "max_turns": 4,
            "max_tokens": 384,
            "ctx_size": 4096,
            "temperature": 0.0,
            "min_p": 0.0,
            "cache_type_k": "q8_0",
            "cache_type_v": "q8_0",
            "n_gpu_layers": 99,
            "special_tokens": True,
            "use_grammar": True,
            "backend": "llama-server b13678 CUDA sm_75",
        },
        "models": {
            "MiniCPM5-2B-SFT": sft_res,
            "MiniCPM5-2B": base_res,
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
