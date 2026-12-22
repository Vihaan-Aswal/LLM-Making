"""Structured flushed JSONL training telemetry logger (M03)."""

from __future__ import annotations

import json
import os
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
        self._fp: Any | None = None

    def _ensure_open(self) -> Any:
        if self._fp is None or self._fp.closed:
            self._fp = self.path.open("a", encoding="utf-8", buffering=1)
        return self._fp

    def log(self, record: dict[str, Any]) -> None:
        payload = {k: record.get(k) for k in self.REQUIRED_KEYS}
        for k, v in record.items():
            if k not in payload:
                payload[k] = v
        line = json.dumps(payload, separators=(",", ":")) + "\n"
        fp = self._ensure_open()
        fp.write(line)

    def flush(self) -> None:
        if self._fp is not None and not self._fp.closed:
            self._fp.flush()

    def close(self) -> None:
        if self._fp is not None and not self._fp.closed:
            self._fp.flush()
            self._fp.close()
        self._fp = None

    def __enter__(self) -> JSONLLogger:
        self._ensure_open()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def trim_after_step(self, max_step: int) -> int:
        """Atomically drop abort_reason rows and rows with step > max_step (dedup by step)."""
        self.close()
        if not self.path.exists():
            return 0
        raw_lines = self.path.read_text(encoding="utf-8").splitlines()
        kept_by_step: dict[int, str] = {}
        ordered_steps: list[int] = []
        removed = 0
        for line in raw_lines:
            if not line.strip():
                removed += 1
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                removed += 1
                continue
            if "abort_reason" in rec:
                removed += 1
                continue
            step = rec.get("step")
            if not isinstance(step, int) or step > max_step:
                removed += 1
                continue
            if step in kept_by_step:
                removed += 1
            else:
                ordered_steps.append(step)
            kept_by_step[step] = json.dumps(rec, separators=(",", ":"))
        if removed > 0:
            tmp_path = self.path.parent / f".{self.path.name}.tmp"
            payload = "".join(f"{kept_by_step[s]}\n" for s in ordered_steps)
            tmp_path.write_text(payload, encoding="utf-8")
            os.replace(tmp_path, self.path)
        return removed

    def read_all(self) -> list[dict[str, Any]]:
        self.flush()
        if not self.path.exists():
            return []
        return [
            json.loads(line)
            for line in self.path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
