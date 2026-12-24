"""Stage 2 M16 Readiness Probe & llama.cpp sm_75 Baseline Runner (Wave 3).

Modes:
  --probe  (default): Check local llama-cli/llama-bench, bwrap, free disk, GPU VRAM,
           and read-only HF Hub metadata for openbmb/MiniCPM5-2B* repos. Zero downloads.
           Writes logs/stage2/m16_readiness.json.
  --bench  --gguf PATH: Run live llama-bench (Q4_K_M, -ctk q8_0 -ctv q8_0, --min-p 0.0)
           ONLY when llama-bench AND local GGUF are already present.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import threading
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = REPO_ROOT / "logs" / "stage2"
DEFAULT_LLAMA_DIR = REPO_ROOT / "artifacts" / "tools" / "llama.cpp" / "llama-b13678"

SANITY_PROMPTS: tuple[tuple[str, str], ...] = (
    (
        "python_fn",
        "Write a concise Python function `is_palindrome(s: str) -> bool` ignoring spaces and case.",
    ),
    (
        "bash_cmd",
        "Give a single POSIX shell command to list the 5 largest files under the "
        "current directory.",
    ),
    (
        "git_undo",
        "In one sentence, what git command unstages a file without discarding working-tree edits?",
    ),
)

HF_REPOS: tuple[str, ...] = (
    "openbmb/MiniCPM5-2B-SFT",
    "openbmb/MiniCPM5-2B-Midtrain",
    "openbmb/MiniCPM5-2B",
    "openbmb/MiniCPM5-2B-DSpark",
)


def _probe_hf_repo(repo_id: str, timeout_s: int = 8) -> dict[str, Any]:
    url = f"https://huggingface.co/api/models/{repo_id}"
    req = urllib.request.Request(url, headers={"User-Agent": "tiny-llm-lab-m16-probe"})
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:  # noqa: S310
            data = json.loads(resp.read().decode("utf-8"))
        return {
            "repo_id": repo_id,
            "reachable": True,
            "gated": bool(data.get("gated", False)),
            "sha": data.get("sha"),
            "license": data.get("cardData", {}).get("license"),
        }
    except Exception as exc:
        return {"repo_id": repo_id, "reachable": False, "error": str(exc)}


def _disk_free_gb(path: str) -> float:
    usage = shutil.disk_usage(path)
    return round(usage.free / (1024**3), 2)


def _gpu_vram_info() -> dict[str, Any]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.free,memory.used",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        return {
            "name": parts[0],
            "total_mib": float(parts[1]),
            "free_mib": float(parts[2]),
            "used_mib": float(parts[3]),
        }
    except Exception as exc:
        return {"error": str(exc)}


def _resolve_bin(name: str) -> str | None:
    on_path = shutil.which(name)
    if on_path is not None:
        return on_path
    local = DEFAULT_LLAMA_DIR / name
    return str(local) if local.is_file() else None


def _llama_env(bin_path: str) -> dict[str, str]:
    env = dict(os.environ)
    bin_dir = str(Path(bin_path).resolve().parent)
    prev = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = f"{bin_dir}:{prev}" if prev else bin_dir
    return env


def _has_repetition_loop(text: str, *, ngram_words: int = 8, min_repeats: int = 3) -> bool:
    words = text.split()
    if len(words) < ngram_words * min_repeats:
        return False
    counts: dict[tuple[str, ...], int] = {}
    for i in range(len(words) - ngram_words + 1):
        ng = tuple(words[i : i + ngram_words])
        c = counts.get(ng, 0) + 1
        if c >= min_repeats:
            return True
        counts[ng] = c
    return False


def _run_with_peak_vram(
    cmd: list[str], *, env: dict[str, str], timeout_s: int = 300
) -> tuple[subprocess.CompletedProcess[str], float | None]:
    peak_mib: list[float] = []
    stop_ev = threading.Event()

    def _poll() -> None:
        while not stop_ev.is_set():
            info = _gpu_vram_info()
            if "used_mib" in info:
                peak_mib.append(float(info["used_mib"]))
            stop_ev.wait(0.15)

    t = threading.Thread(target=_poll, daemon=True)
    t.start()
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout_s, env=env, check=False
        )
    finally:
        stop_ev.set()
        t.join(timeout=2.0)
    return proc, (max(peak_mib) if peak_mib else None)


def run_probe(*, check_hf: bool = True) -> dict[str, Any]:
    llama_cli = _resolve_bin("llama-cli")
    llama_bench = _resolve_bin("llama-bench")
    bwrap = shutil.which("bwrap")
    ggufs = sorted(str(p) for p in REPO_ROOT.glob("**/*.gguf"))

    missing: list[str] = []
    if llama_cli is None:
        missing.append("llama-cli")
    if llama_bench is None:
        missing.append("llama-bench")
    if bwrap is None:
        missing.append("bwrap (bubblewrap)")
    if not ggufs:
        missing.append("local Q4_K_M .gguf checkpoint")

    return {
        "binaries": {
            "llama_cli": llama_cli,
            "llama_bench": llama_bench,
            "bwrap": bwrap,
        },
        "local_ggufs": ggufs,
        "disk_free_gb": {
            "wsl_ext4_root": _disk_free_gb("/"),
            "windows_d": _disk_free_gb("/mnt/d") if Path("/mnt/d").exists() else None,
        },
        "gpu": _gpu_vram_info(),
        "hf_repos": [_probe_hf_repo(r) for r in HF_REPOS] if check_hf else [],
        "ready_for_live_m16_bench": (llama_bench is not None and bool(ggufs)),
        "missing_prerequisites": missing,
        "setup_commands": [
            "sudo apt-get update && sudo apt-get install -y bubblewrap cmake ninja-build",
            "git clone https://github.com/ggml-org/llama.cpp ~/llama.cpp && "
            "cmake -B ~/llama.cpp/build -S ~/llama.cpp -DGGML_CUDA=ON "
            "-DCMAKE_CUDA_ARCHITECTURES=75 && cmake --build ~/llama.cpp/build -j",
            "# Download Q4_K_M GGUF for openbmb/MiniCPM5-2B baseline into artifacts/gguf/",
            "# Run: uv run python scripts/stage2_m16_setup_bench.py --bench "
            "--gguf artifacts/gguf/<model>-Q4_K_M.gguf",
        ],
        "recommended_serving_flags": [
            "-ctk q8_0",
            "-ctv q8_0",
            "--min-p 0.0",
            "-c 16384",
        ],
    }


def run_live_bench(gguf_path: Path, out_path: Path | None = None) -> dict[str, Any]:
    llama_bench = _resolve_bin("llama-bench")
    llama_cli = _resolve_bin("llama-cli")
    if llama_bench is None:
        raise RuntimeError("llama-bench not found; run --probe for setup instructions.")
    if not gguf_path.is_file():
        raise FileNotFoundError(f"GGUF not found: {gguf_path}")

    env = _llama_env(llama_bench)
    cmd = [
        llama_bench,
        "-m",
        str(gguf_path),
        "-ngl",
        "99",
        "-p",
        "512",
        "-n",
        "128",
        "-r",
        "3",
        "-ctk",
        "q8_0",
        "-ctv",
        "q8_0",
        "-o",
        "json",
    ]
    proc, peak_vram_mib = _run_with_peak_vram(cmd, env=env, timeout_s=300)
    if proc.returncode != 0:
        raise RuntimeError(f"llama-bench failed (rc={proc.returncode}): {proc.stderr[-800:]}")
    # llama-bench prints JSON array on stdout (possibly after backend warnings on stderr).
    raw_out = proc.stdout.strip()
    start_idx = raw_out.find("[")
    bench_rows = json.loads(raw_out[start_idx:] if start_idx >= 0 else raw_out)

    pp512 = next((r for r in bench_rows if r.get("n_prompt") == 512 and r.get("n_gen") == 0), {})
    tg128 = next((r for r in bench_rows if r.get("n_gen") == 128 and r.get("n_prompt") == 0), {})

    sanity_results: list[dict[str, Any]] = []
    if llama_cli is not None:
        cli_env = _llama_env(llama_cli)
        for label, prompt in SANITY_PROMPTS:
            cli_cmd = [
                llama_cli,
                "-m",
                str(gguf_path),
                "-ngl",
                "99",
                "-ctk",
                "q8_0",
                "-ctv",
                "q8_0",
                "--min-p",
                "0.0",
                "--temp",
                "0.0",
                "-n",
                "96",
                "-c",
                "2048",
                "-st",
                "--no-display-prompt",
                "-p",
                prompt,
            ]
            c_proc, c_peak = _run_with_peak_vram(cli_cmd, env=cli_env, timeout_s=120)
            txt = c_proc.stdout.strip()
            loop_hit = _has_repetition_loop(txt)
            sanity_results.append(
                {
                    "id": label,
                    "prompt": prompt,
                    "exit_code": c_proc.returncode,
                    "peak_nvidia_smi_mib": c_peak,
                    "repetition_loop_detected": loop_hit,
                    "output_preview": txt[:320],
                }
            )

    payload: dict[str, Any] = {
        "gguf": str(gguf_path),
        "gguf_size_bytes": gguf_path.stat().st_size,
        "flags": ["-ngl 99", "-ctk q8_0", "-ctv q8_0", "--min-p 0.0 (serving)"],
        "pp512_tok_per_s": round(float(pp512.get("avg_ts", 0.0)), 2),
        "pp512_stddev": round(float(pp512.get("stddev_ts", 0.0)), 2),
        "tg128_tok_per_s": round(float(tg128.get("avg_ts", 0.0)), 2),
        "tg128_stddev": round(float(tg128.get("stddev_ts", 0.0)), 2),
        "peak_nvidia_smi_mib": peak_vram_mib,
        "gpu": _gpu_vram_info(),
        "sanity_prompts": sanity_results,
        "all_sanity_clean": (
            all(r["exit_code"] == 0 and not r["repetition_loop_detected"] for r in sanity_results)
            if sanity_results
            else False
        ),
        "llama_bench_output": bench_rows,
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2 M16 readiness probe & benchmark.")
    parser.add_argument("--probe", action="store_true", help="Run readiness probe (default).")
    parser.add_argument("--no-hf", action="store_true", help="Skip HF Hub metadata checks.")
    parser.add_argument("--bench", action="store_true", help="Run live llama-bench baseline.")
    parser.add_argument("--gguf", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.bench:
        if args.gguf is None:
            raise ValueError("--bench requires --gguf PATH")
        res = run_live_bench(args.gguf, args.out_dir / "m16_baseline.json")
        print(json.dumps(res, indent=2))
        return

    report = run_probe(check_hf=not args.no_hf)
    out_path = args.out_dir / "m16_readiness.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
