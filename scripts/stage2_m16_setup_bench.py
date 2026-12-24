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
import shutil
import subprocess
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = REPO_ROOT / "logs" / "stage2"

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


def run_probe(*, check_hf: bool = True) -> dict[str, Any]:
    llama_cli = shutil.which("llama-cli")
    llama_bench = shutil.which("llama-bench")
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


def run_live_bench(gguf_path: Path, out_path: Path) -> dict[str, Any]:
    llama_bench = shutil.which("llama-bench")
    if llama_bench is None:
        raise RuntimeError("llama-bench not found on PATH; run --probe for setup instructions.")
    if not gguf_path.is_file():
        raise FileNotFoundError(f"GGUF not found: {gguf_path}")

    cmd = [
        llama_bench,
        "-m",
        str(gguf_path),
        "-p",
        "512",
        "-n",
        "128",
        "-ctk",
        "q8_0",
        "-ctv",
        "q8_0",
        "-o",
        "json",
    ]
    raw = subprocess.check_output(cmd, text=True, timeout=300)
    payload = {
        "gguf": str(gguf_path),
        "flags": ["-ctk q8_0", "-ctv q8_0", "--min-p 0.0 (serving)"],
        "gpu": _gpu_vram_info(),
        "llama_bench_output": json.loads(raw),
    }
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
