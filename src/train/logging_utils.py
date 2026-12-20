"""Structured flushed JSONL training telemetry logger (M03)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any


def get_git_sha(repo_root: str | Path | None = None) -> str:
    """Return short HEAD git SHA, or 'unknown' inside containers without .git."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short=12", "HEAD"],
            cwd=str(repo_root) if repo_root is not None else None,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
        return out.strip() or "unknown"
    except Exception:
        return "unknown"


class JSONLLogger:
    """Appends one flushed JSON record per training event/step."""

    REQUIRED_KEYS: tuple[str, ...] = (
        "step",
        "tokens_seen",
        "phase",
        "seq_len",
        "train_loss",
        "val_loss",
        "val_bpb",
        "lr_adamw",
        "lr_muon",
        "grad_norm",
        "grad_norm_backbone",
        "grad_norm_engram",
        "clipped",
        "tok_per_s",
        "step_ms",
        "elapsed_s",
        "est_usd",
        "git_sha",
        "config_sha",
    )

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, record: dict[str, Any]) -> None:
        payload = {k: record.get(k) for k in self.REQUIRED_KEYS}
        for k, v in record.items():
            if k not in payload:
                payload[k] = v
        line = json.dumps(payload, separators=(",", ":")) + "\n"
        with self.path.open("a", encoding="utf-8") as f:
            f.write(line)
            f.flush()

    def read_all(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        return [
            json.loads(line)
            for line in self.path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
