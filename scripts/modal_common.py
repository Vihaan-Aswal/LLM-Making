"""Backward-compatible re-export shim; canonical module lives at src.train.modal_common."""

from __future__ import annotations

from src.train.modal_common import (
    DEFAULT_CPU,
    DEFAULT_MEMORY_MIB,
    H100_GPU,
    INDUCTOR_CACHE_DIR,
    RTX_PRO_6000_GPU,
    RUNS_DIR,
    SHARDS_DIR,
    TRITON_CACHE_DIR,
    VOLUME_MOUNT,
    VOLUME_NAME,
    build_s1_image,
)

__all__ = [
    "DEFAULT_CPU",
    "DEFAULT_MEMORY_MIB",
    "H100_GPU",
    "INDUCTOR_CACHE_DIR",
    "RTX_PRO_6000_GPU",
    "RUNS_DIR",
    "SHARDS_DIR",
    "TRITON_CACHE_DIR",
    "VOLUME_MOUNT",
    "VOLUME_NAME",
    "build_s1_image",
]
