"""[P38] Looped-Core Settling Audit across extended recursions t=1..6 (M12).

Measures ||z_{t+1} - z_t||_2, relative step deltas, and contraction ratios rho_t
at the shared-core exit without mutating model weights or config.n_loops.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any

import torch

from src.model.looped import LoopedTransformerLM
from src.quant.gptq import _unpack_batch


@torch.no_grad()
def run_settling_audit(
    model: LoopedTransformerLM,
    eval_batches: Iterable[Any],
    *,
    max_loops: int = 6,
) -> dict[str, Any]:
    """Evaluate recursion settling norms t=1..max_loops on a LoopedTransformerLM."""
    if not isinstance(model, LoopedTransformerLM):
        raise TypeError("run_settling_audit requires a LoopedTransformerLM instance")
    if max_loops < 2:
        raise ValueError(f"max_loops must be >= 2, got {max_loops}")

    was_training = model.training
    model.eval()
    device = next(model.parameters()).device

    norm_sums = [0.0] * max_loops
    delta_sums = [0.0] * (max_loops - 1)
    rel_delta_sums = [0.0] * (max_loops - 1)
    n_batches = 0

    try:
        for batch in eval_batches:
            inp, kwargs = _unpack_batch(batch, device)
            states: list[torch.Tensor] = []
            model(
                inp,
                **kwargs,
                n_loops_override=max_loops,
                capture_recursion_states=states,
            )
            assert len(states) == max_loops, f"Expected {max_loops} states, got {len(states)}"
            for t in range(max_loops):
                norm_sums[t] += float(states[t].norm(dim=-1).mean().item())
            for t in range(max_loops - 1):
                z_cur = states[t]
                z_next = states[t + 1]
                d_norm = (z_next - z_cur).norm(dim=-1)
                z_norm = z_cur.norm(dim=-1) + 1e-8
                delta_sums[t] += float(d_norm.mean().item())
                rel_delta_sums[t] += float((d_norm / z_norm).mean().item())
            n_batches += 1
    finally:
        if was_training:
            model.train()

    denom = float(max(1, n_batches))
    final_norm = [v / denom for v in norm_sums]
    delta_norm = [v / denom for v in delta_sums]
    rel_delta = [v / denom for v in rel_delta_sums]
    contraction_ratio = [
        delta_norm[t] / max(delta_norm[t - 1], 1e-12) for t in range(1, len(delta_norm))
    ]
    all_finite = all(
        math.isfinite(x) for x in (final_norm + delta_norm + rel_delta + contraction_ratio)
    )
    max_rho = max(contraction_ratio) if contraction_ratio else 0.0
    return {
        "max_loops": max_loops,
        "n_batches": n_batches,
        "final_norm": final_norm,
        "delta_norm": delta_norm,
        "rel_delta": rel_delta,
        "contraction_ratio": contraction_ratio,
        "max_contraction_ratio": max_rho,
        "all_finite": all_finite,
        "diverged": (not all_finite) or (max_rho > 1.5),
    }
