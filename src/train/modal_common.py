"""Shared Modal image, Volume paths, and GPU spec constants for Stage 1 (M03 / M06).

Verified Modal 1.7.1 GPU identifiers:
  - RTX PRO 6000 Blackwell: "RTX-PRO-6000" (modal.com/docs/guide/gpu; parse_gpu_config verified)
  - H100 SXM5: "H100"
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

VOLUME_NAME = "tiny-llm-lab-data"
VOLUME_MOUNT = "/vol"
SHARDS_DIR = f"{VOLUME_MOUNT}/shards"
INDUCTOR_CACHE_DIR = f"{VOLUME_MOUNT}/inductor_cache"
TRITON_CACHE_DIR = f"{VOLUME_MOUNT}/triton_cache"
RUNS_DIR = f"{VOLUME_MOUNT}/runs"

RTX_PRO_6000_GPU = "RTX-PRO-6000"
H100_GPU = "H100"
DEFAULT_CPU = 4
DEFAULT_MEMORY_MIB = 32768


def build_s1_image(modal_mod: Any, repo_root: Path) -> Any:
    """Build Stage 1 CUDA image pinning Python 3.12 and torch==2.14.1 (cu130)."""
    return (
        modal_mod.Image.debian_slim(python_version="3.12")
        .pip_install(
            "torch==2.14.1",
            extra_index_url="https://download.pytorch.org/whl/cu130",
        )
        .pip_install("numpy>=2.0", "pyyaml>=6.0", "tokenizers>=0.21,<1.0")
        .env(
            {
                "TORCHINDUCTOR_CACHE_DIR": INDUCTOR_CACHE_DIR,
                "TRITON_CACHE_DIR": TRITON_CACHE_DIR,
                "TOKENIZERS_PARALLELISM": "true",
            }
        )
        .add_local_dir(str(repo_root / "src"), remote_path="/app/src")
        .add_local_dir(str(repo_root / "configs"), remote_path="/app/configs")
        .add_local_file(
            str(repo_root / "artifacts" / "tokenizer" / "tokenizer.json"),
            remote_path="/app/artifacts/tokenizer/tokenizer.json",
        )
    )
