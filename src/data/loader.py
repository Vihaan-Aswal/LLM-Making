"""2K->8K intra-document causal-masked, resumable Stage 1 data loader (M02).

Reads little-endian uint16 .bin shards via np.memmap (zero HF runtime dependency).
Refs: ADR-003, ADR-017, [B04], [P09], docs/04_STAGE1_ARCHITECTURE_SPEC.md §1.2.
"""

from __future__ import annotations

import json
import random
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.data.shards import UINT16_DTYPE
from src.data.tokenizer import EOS_TOKEN_ID


@dataclass(frozen=True)
class CurriculumConfig:
    """Locked Stage 1 2K->8K curriculum schedule (defaults match ADR-003 / ADR-017)."""

    batch_tokens: int = 262_144
    t_short: int = 2048
    b_short: int = 128
    t_long: int = 8192
    b_long: int = 32
    phase1_steps: int = 7629
    phase2_steps: int = 477
    phase3_steps: int = 1431
    cooldown_fineweb_ratio: float = 0.55
    anneal_weights: dict[str, float] = field(
        default_factory=lambda: {
            "anneal_math": 1.0 / 3.0,
            "anneal_synth": 1.0 / 3.0,
            "anneal_code": 1.0 / 3.0,
        }
    )
    eos_token_id: int = EOS_TOKEN_ID
    seed: int = 42

    def __post_init__(self) -> None:
        if self.b_short * self.t_short != self.batch_tokens:
            raise ValueError("b_short * t_short must equal batch_tokens")
        if self.b_long * self.t_long != self.batch_tokens:
            raise ValueError("b_long * t_long must equal batch_tokens")
        if not (0.0 <= self.cooldown_fineweb_ratio <= 1.0):
            raise ValueError("cooldown_fineweb_ratio must be in [0, 1]")

    @property
    def phase2_start(self) -> int:
        return self.phase1_steps

    @property
    def phase3_start(self) -> int:
        return self.phase1_steps + self.phase2_steps

    @property
    def total_steps(self) -> int:
        return self.phase1_steps + self.phase2_steps + self.phase3_steps

    def step_shape(self, step: int) -> tuple[int, int, int]:
        """Return (phase_id, batch_size, seq_len) for a 0-indexed step."""
        if step < 0 or step >= self.total_steps:
            raise StopIteration(f"Step {step} outside [0, {self.total_steps})")
        if step < self.phase2_start:
            return 1, self.b_short, self.t_short
        if step < self.phase3_start:
            return 2, self.b_long, self.t_long
        # Phase 3: deterministic 50/50 static-shape alternation for torch.compile stability.
        if (step - self.phase3_start) % 2 == 0:
            return 3, self.b_short, self.t_short
        return 3, self.b_long, self.t_long


class ShardPool:
    """Sequential, non-repeating (R_D=0) reader over a pool's uint16 .bin shards."""

    def __init__(self, pool_dir: str | Path) -> None:
        self.pool_dir = Path(pool_dir)
        manifest_path = self.pool_dir / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"Missing pool manifest: {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.pool_name: str = manifest["pool_name"]
        self._shards: list[tuple[Path, int]] = []
        self._memmaps: dict[int, np.memmap] = {}
        for rec in manifest["shards"]:
            p = self.pool_dir / rec["filename"]
            n = int(rec["token_count"])
            self._shards.append((p, n))
        if not self._shards:
            raise ValueError(f"Pool {self.pool_name!r} has no shards")
        self.shard_idx = 0
        self.token_offset = 0

    def _get_mmap(self, idx: int) -> np.memmap:
        if idx not in self._memmaps:
            path, length = self._shards[idx]
            self._memmaps[idx] = np.memmap(path, dtype=UINT16_DTYPE, mode="r", shape=(length,))
        return self._memmaps[idx]

    def remaining_tokens(self) -> int:
        if self.shard_idx >= len(self._shards):
            return 0
        rem = self._shards[self.shard_idx][1] - self.token_offset
        for idx in range(self.shard_idx + 1, len(self._shards)):
            rem += self._shards[idx][1]
        return rem

    def read_seq(self, seq_len: int) -> np.ndarray:
        """Read seq_len + 1 contiguous tokens and advance cursor by seq_len (no repeats)."""
        need = seq_len + 1
        if self.remaining_tokens() < need:
            raise EOFError(
                f"Pool {self.pool_name!r} exhausted: need {need} tokens, "
                f"have {self.remaining_tokens()} (R_D=0 forbids silent wrap-around)."
            )
        out = np.empty(need, dtype=np.int64)
        filled = 0
        cur_shard = self.shard_idx
        cur_off = self.token_offset
        while filled < need:
            mm = self._get_mmap(cur_shard)
            avail = mm.shape[0] - cur_off
            take = min(need - filled, avail)
            out[filled : filled + take] = mm[cur_off : cur_off + take]
            filled += take
            cur_off += take
            if cur_off == mm.shape[0]:
                cur_shard += 1
                cur_off = 0

        # Advance persistent cursor by seq_len so last target becomes next sequence's first input.
        adv = seq_len
        while adv > 0:
            avail = self._shards[self.shard_idx][1] - self.token_offset
            step = min(adv, avail)
            self.token_offset += step
            adv -= step
            if self.token_offset == self._shards[self.shard_idx][1]:
                self.shard_idx += 1
                self.token_offset = 0
        return out

    def state_dict(self) -> dict[str, int]:
        return {"shard_idx": self.shard_idx, "token_offset": self.token_offset}

    def load_state_dict(self, state: dict[str, int]) -> None:
        self.shard_idx = int(state["shard_idx"])
        self.token_offset = int(state["token_offset"])


def compute_doc_pos_targets(
    raw_tokens: torch.Tensor,
    *,
    eos_token_id: int = EOS_TOKEN_ID,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Slice [B, T+1] tokens into (input_ids, targets, doc_ids, pos_ids).

    Convention:
      - doc_ids starts at 0 at index 0 and increments immediately AFTER every <|eos|>,
        keeping <|eos|> inside the document it terminates.
      - pos_ids starts at 0 at index 0 and resets to 0 immediately AFTER every <|eos|>.
      - targets[b, t] = -100 wherever input_ids[b, t] == eos_token_id so cross-doc
        prediction from <|eos|> contributes zero loss; the last non-<|eos|> token still
        predicts <|eos|> (target == 2).
    """
    input_ids = raw_tokens[:, :-1].to(dtype=torch.int64)  # [B, T]
    targets = raw_tokens[:, 1:].to(dtype=torch.int64).clone()  # [B, T]
    bsz, seq_len = input_ids.shape

    is_eos = input_ids == eos_token_id  # [B, T]
    # doc_ids[b, t] = count of <|eos|> tokens strictly before index t.
    doc_ids = torch.zeros((bsz, seq_len), dtype=torch.int32, device=input_ids.device)
    if seq_len > 1:
        doc_ids[:, 1:] = is_eos[:, :-1].cumsum(dim=1, dtype=torch.int32)

    # pos_ids[b, t] = distance since index 0 or the most recent <|eos|> before t.
    positions = torch.arange(seq_len, dtype=torch.int64, device=input_ids.device)
    pos_ids = positions.unsqueeze(0).expand(bsz, seq_len).clone()
    if seq_len > 1:
        reset_idx = torch.where(is_eos[:, :-1], positions[1:].unsqueeze(0), 0)  # [B, T-1]
        last_reset, _ = torch.cummax(reset_idx, dim=1)
        pos_ids[:, 1:] = positions[1:].unsqueeze(0) - last_reset

    # Mask loss on <|eos|> input positions (do NOT predict next unrelated doc's token 0).
    targets = targets.masked_fill(is_eos, -100)
    return input_ids, targets, doc_ids, pos_ids


def build_doc_causal_mask(doc_ids: torch.Tensor) -> torch.Tensor:
    """Return [B, 1, T, T] boolean mask where True permits query i attending to key j.

    Allows attention iff (j <= i) AND (doc_ids[i] == doc_ids[j]).
    """
    bsz, seq_len = doc_ids.shape
    idx = torch.arange(seq_len, device=doc_ids.device)
    causal = idx.unsqueeze(1) >= idx.unsqueeze(0)  # [T, T]
    same_doc = doc_ids.unsqueeze(2) == doc_ids.unsqueeze(1)  # [B, T, T]
    return (same_doc & causal.unsqueeze(0)).unsqueeze(1).contiguous()  # [B, 1, T, T]


def iter_micro_batches(
    step_batch: dict[str, Any],
    micro_batch_size: int,
) -> Iterator[dict[str, Any]]:
    """Slice a full-step batch dict into micro-batches along dim=0 for grad accumulation."""
    bsz = step_batch["input_ids"].shape[0]
    if micro_batch_size <= 0 or bsz % micro_batch_size != 0:
        raise ValueError(
            f"micro_batch_size={micro_batch_size} must evenly divide batch_size={bsz}"
        )
    for start in range(0, bsz, micro_batch_size):
        end = start + micro_batch_size
        yield {
            "step": step_batch["step"],
            "phase": step_batch["phase"],
            "input_ids": step_batch["input_ids"][start:end],
            "targets": step_batch["targets"][start:end],
            "doc_ids": step_batch["doc_ids"][start:end],
            "pos_ids": step_batch["pos_ids"][start:end],
            "pool_names": step_batch["pool_names"][start:end],
        }


class CurriculumDataLoader:
    """Resumable Stage 1 loader implementing the 2K->8K + 55/45 cooldown curriculum."""

    def __init__(
        self,
        shards_root: str | Path,
        config: CurriculumConfig | None = None,
    ) -> None:
        self.shards_root = Path(shards_root)
        self.config = config or CurriculumConfig()
        self.step = 0
        self._rng = random.Random(self.config.seed)

        self.pools: dict[str, ShardPool] = {
            "fineweb_train": ShardPool(self.shards_root / "fineweb_train"),
        }
        self._anneal_names = sorted(self.config.anneal_weights.keys())
        for name in self._anneal_names:
            pool_dir = self.shards_root / name
            if pool_dir.exists():
                self.pools[name] = ShardPool(pool_dir)

    def _plan_cooldown_pools(self, batch_size: int) -> list[str]:
        active_anneal = [n for n in self._anneal_names if n in self.pools]
        if not active_anneal:
            return ["fineweb_train"] * batch_size
        n_fw = round(batch_size * self.config.cooldown_fineweb_ratio)
        n_ann = batch_size - n_fw
        weights = [self.config.anneal_weights[n] for n in active_anneal]
        w_sum = sum(weights)
        norm_w = [w / w_sum for w in weights]

        counts = [int(n_ann * w) for w in norm_w]
        rem = n_ann - sum(counts)
        for i in range(rem):
            counts[i % len(counts)] += 1

        chosen = ["fineweb_train"] * n_fw
        for name, c in zip(active_anneal, counts, strict=True):
            chosen.extend([name] * c)
        self._rng.shuffle(chosen)
        return chosen

    def next_batch(self) -> dict[str, Any]:
        """Yield the next step's packed batch dict and advance step/cursor/RNG state."""
        phase, batch_size, seq_len = self.config.step_shape(self.step)
        if phase in (1, 2):
            pool_names = ["fineweb_train"] * batch_size
        else:
            pool_names = self._plan_cooldown_pools(batch_size)

        raw = np.stack(
            [self.pools[name].read_seq(seq_len) for name in pool_names],
            axis=0,
        )  # [B, T+1]
        raw_t = torch.from_numpy(raw)
        input_ids, targets, doc_ids, pos_ids = compute_doc_pos_targets(
            raw_t, eos_token_id=self.config.eos_token_id
        )
        batch = {
            "step": self.step,
            "phase": phase,
            "input_ids": input_ids,
            "targets": targets,
            "doc_ids": doc_ids,
            "pos_ids": pos_ids,
            "pool_names": pool_names,
        }
        self.step += 1
        return batch

    def state_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "rng_state": self._rng.getstate(),
            "pools": {name: pool.state_dict() for name, pool in self.pools.items()},
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.step = int(state["step"])
        self._rng.setstate(state["rng_state"])
        for name, pstate in state["pools"].items():
            self.pools[name].load_state_dict(pstate)
