"""Shape-batched bmm Split-Muon + Polar5/NorMuon + Cautious Weight Decay (M05).

Groups same-shaped 2D hidden matrices by canonical shape (min(m, n), max(m, n)) with
per-tensor transpose flags so W_gate [2048, 768], W_up [2048, 768], and W_down [768, 2048]
merge into one [3L, 768, 2048] bmm batch ([B07], ADR-017).

Refs: ADR-004, ADR-010, ADR-017, [P18], [P19] Table A, [P20], [P22] §3.1, [B07], [R40].
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Literal

import torch
import torch.nn as nn

from src.optim.param_groups import partition_model_params

MuonVariant = Literal["polar5", "normuon_ns5"]

# Exact [P19] Table A applied quintic coefficients (safety=1.01, l=1e-3).
POLAR5_COEFFS: tuple[tuple[float, float, float], ...] = (
    (8.205160414006, -22.901934987056, 16.460724910180),
    (4.066395159943, -2.861154086755, 0.518399522669),
    (3.909594904438, -2.823351735040, 0.525036976939),
    (3.285564017199, -2.415301959636, 0.485294065528),
    (2.277873287084, -1.619821765265, 0.398480787042),
)

# Standard 5-step Newton-Schulz coefficients used by Pilot P6 NorMuon [P20].
NS5_COEFFS: tuple[tuple[float, float, float], ...] = ((3.4445, -4.7750, 2.0315),) * 5


def _quintic_bmm(
    u_batch: torch.Tensor,
    coeffs: tuple[tuple[float, float, float], ...],
    *,
    safety: float,
    compute_dtype: torch.dtype,
) -> torch.Tensor:
    """Apply 5-step quintic matrix-sign iteration over u_batch [N, r, c] with r <= c."""
    # ALWAYS compute Frobenius norm in FP32 to prevent BF16 underflow/overflow.
    norm = u_batch.float().norm(dim=(-2, -1), keepdim=True)  # [N, 1, 1]
    x = (u_batch.float() / (norm * safety + 1e-7)).to(compute_dtype)  # [N, r, c]
    for a, b, c in coeffs:
        a_mat = torch.bmm(x, x.transpose(-2, -1))  # [N, r, r]
        b_mat = b * a_mat + c * torch.bmm(a_mat, a_mat)  # [N, r, r]
        x = a * x + torch.bmm(b_mat, x)  # [N, r, c]
    return x


def polar5_bmm(
    u_batch: torch.Tensor,
    *,
    compute_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Polar Express 5-step orthogonalization over [N, r, c] (r <= c), FP32 Frobenius norm."""
    return _quintic_bmm(u_batch, POLAR5_COEFFS, safety=1.01, compute_dtype=compute_dtype)


def ns5_bmm(
    u_batch: torch.Tensor,
    *,
    compute_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Standard 5-step Newton-Schulz orthogonalization over [N, r, c] (r <= c)."""
    return _quintic_bmm(u_batch, NS5_COEFFS, safety=1.0, compute_dtype=compute_dtype)


_COMPILED_QUINTIC_CACHE: dict[str, Any] = {}
_COMPILED_CWD_CACHE: dict[str, Any] = {}


def _cwd_update_inplace(
    p: torch.Tensor,
    o_raw: torch.Tensor,
    decay_keep_t: torch.Tensor,
    neg_lr_scale_t: torch.Tensor,
) -> None:
    """In-place Cautious Weight Decay + scaled update (zero .item() syncs, 0 Dynamo breaks)."""
    o_dir = o_raw.to(dtype=p.dtype)
    p.copy_(torch.where((o_dir * p) > 0, p * decay_keep_t, p) + o_dir * neg_lr_scale_t)


def _get_cwd_update_fn(is_cuda: bool) -> Any:
    """Return compiled CWD-update kernel on SM80+ CUDA (eager fallback elsewhere)."""
    if not is_cuda or torch.cuda.get_device_capability()[0] < 8:
        return _cwd_update_inplace
    if "cwd" not in _COMPILED_CWD_CACHE:
        try:
            _COMPILED_CWD_CACHE["cwd"] = torch.compile(_cwd_update_inplace)
        except Exception:
            _COMPILED_CWD_CACHE["cwd"] = _cwd_update_inplace
    return _COMPILED_CWD_CACHE["cwd"]


def _get_quintic_bmm_fn(variant: MuonVariant, is_cuda: bool) -> Any:
    """Return compiled quintic matrix-sign function on SM80+ CUDA (eager fallback elsewhere)."""
    base_fn = polar5_bmm if variant == "polar5" else ns5_bmm
    if not is_cuda or torch.cuda.get_device_capability()[0] < 8:
        return base_fn
    if variant not in _COMPILED_QUINTIC_CACHE:
        try:
            _COMPILED_QUINTIC_CACHE[variant] = torch.compile(base_fn)
        except Exception:
            _COMPILED_QUINTIC_CACHE[variant] = base_fn
    return _COMPILED_QUINTIC_CACHE[variant]


class ShapeBatchedMuon(torch.optim.Optimizer):
    """Shape-batched bmm Split-Muon supporting 'polar5' and 'normuon_ns5' variants."""

    def __init__(
        self,
        params: list[dict[str, Any]],
        *,
        lr: float = 3e-3,
        momentum: float = 0.95,
        weight_decay: float = 0.1,
        variant: MuonVariant = "polar5",
        nesterov: bool = True,
        normuon_beta: float = 0.95,
    ) -> None:
        if variant not in ("polar5", "normuon_ns5"):
            raise ValueError(f"Unknown Muon variant {variant!r}")
        defaults: dict[str, Any] = {
            "lr": lr,
            "base_lr": lr,
            "momentum": momentum,
            "weight_decay": weight_decay,
            "variant": variant,
            "nesterov": nesterov,
            "normuon_beta": normuon_beta,
        }
        super().__init__(params, defaults)
        self._u_scratch: dict[tuple[int, tuple[int, int]], torch.Tensor] = {}
        self._scalar_bufs: dict[
            tuple[torch.device, torch.dtype], tuple[torch.Tensor, torch.Tensor]
        ] = {}
        self._build_bmm_groups()

    def _build_bmm_groups(self) -> None:
        """Group every Muon 2D parameter by canonical (min(m,n), max(m,n)) bmm shape."""
        self._bmm_groups: list[list[dict[str, Any]]] = []
        covered_ids: set[int] = set()
        total_params: list[torch.nn.Parameter] = []

        for g_idx, group in enumerate(self.param_groups):
            buckets: dict[
                tuple[int, int], list[tuple[torch.nn.Parameter, bool]]
            ] = defaultdict(list)
            for p in group["params"]:
                if p.ndim != 2:
                    raise ValueError(f"ShapeBatchedMuon requires 2D params, got {tuple(p.shape)}")
                m, n = p.shape
                transpose = m > n
                canon_shape = (n, m) if transpose else (m, n)
                buckets[canon_shape].append((p, transpose))
                covered_ids.add(id(p))
                total_params.append(p)

            g_entries: list[dict[str, Any]] = []
            for canon_shape in sorted(buckets.keys()):
                items = buckets[canon_shape]
                g_entries.append(
                    {
                        "group_idx": g_idx,
                        "canon_shape": canon_shape,  # (r, c) with r <= c
                        "params": [p for p, _ in items],
                        "transposes": [t for _, t in items],
                    }
                )
            self._bmm_groups.append(g_entries)

        # Hard coverage invariant: 100% of Muon parameters must belong to a bmm group.
        grouped_ids = [
            id(p) for g_entries in self._bmm_groups for e in g_entries for p in e["params"]
        ]
        assert len(grouped_ids) == len(total_params) and set(grouped_ids) == covered_ids, (
            "100% bmm-group coverage violated"
        )

    def bmm_group_summary(self) -> list[tuple[int, int, int]]:
        """Return list of (N_count, r, c) bmm batch shapes covering 100% of Muon params."""
        out: list[tuple[int, int, int]] = []
        for g_entries in self._bmm_groups:
            for e in g_entries:
                r, c = e["canon_shape"]
                out.append((len(e["params"]), r, c))
        return out

    @torch.no_grad()
    def step(self, closure: Any | None = None) -> torch.Tensor | None:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for g_idx, group in enumerate(self.param_groups):
            lr = float(group["lr"])
            beta = float(group["momentum"])
            wd = float(group["weight_decay"])
            variant: MuonVariant = group["variant"]
            nesterov = bool(group["nesterov"])
            normuon_beta = float(group["normuon_beta"])

            for entry in self._bmm_groups[g_idx]:
                active_p: list[torch.nn.Parameter] = []
                active_tr: list[bool] = []
                active_g: list[torch.Tensor] = []
                active_buf: list[torch.Tensor] = []
                for p, tr in zip(entry["params"], entry["transposes"], strict=True):
                    if p.grad is None:
                        continue
                    g = p.grad
                    st = self.state[p]
                    if "momentum_buffer" not in st:
                        st["momentum_buffer"] = torch.zeros_like(g)
                    active_p.append(p)
                    active_tr.append(tr)
                    active_g.append(g)
                    active_buf.append(st["momentum_buffer"])

                if not active_p:
                    continue

                # Batched Nesterov momentum update via foreach ops (cuts per-tensor launches).
                torch._foreach_mul_(active_buf, beta)
                torch._foreach_add_(active_buf, active_g)
                if nesterov:
                    u_ins = torch._foreach_add(active_g, active_buf, alpha=beta)
                else:
                    u_ins = active_buf

                u_oriented = [
                    u.transpose(-2, -1) if tr else u
                    for u, tr in zip(u_ins, active_tr, strict=True)
                ]
                r_dim, c_dim = entry["canon_shape"]
                n_active = len(active_p)
                scratch_key = (g_idx, (n_active, r_dim, c_dim))
                u_buf = self._u_scratch.get(scratch_key)
                if (
                    u_buf is None
                    or u_buf.shape != (n_active, r_dim, c_dim)
                    or u_buf.dtype != u_oriented[0].dtype
                    or u_buf.device != u_oriented[0].device
                ):
                    u_buf = torch.empty(
                        (n_active, r_dim, c_dim),
                        dtype=u_oriented[0].dtype,
                        device=u_oriented[0].device,
                    )
                    self._u_scratch[scratch_key] = u_buf
                torch.stack(u_oriented, dim=0, out=u_buf)  # [N, r, c] with r <= c
                del u_ins, u_oriented
                bmm_fn = _get_quintic_bmm_fn(variant, is_cuda=u_buf.is_cuda)
                o_batch = bmm_fn(u_buf, compute_dtype=torch.bfloat16)  # [N, r, c]

                if variant == "polar5":
                    # All tensors in a canonical (r, c) bucket share max(m, n) == c.
                    scale = 0.2 * math.sqrt(c_dim)
                    cwd_fn = _get_cwd_update_fn(is_cuda=u_buf.is_cuda)
                    updated_keys: set[tuple[torch.device, torch.dtype]] = set()
                    for i, (p, tr) in enumerate(zip(active_p, active_tr, strict=True)):
                        o_raw = o_batch[i].transpose(-2, -1) if tr else o_batch[i]
                        if wd != 0.0:
                            s_key = (p.device, p.dtype)
                            pair = self._scalar_bufs.get(s_key)
                            if pair is None:
                                pair = (
                                    torch.empty((), device=p.device, dtype=p.dtype),
                                    torch.empty((), device=p.device, dtype=p.dtype),
                                )
                                self._scalar_bufs[s_key] = pair
                            decay_keep_t, neg_lr_scale_t = pair
                            if s_key not in updated_keys:
                                decay_keep_t.fill_(1.0 - lr * wd)
                                neg_lr_scale_t.fill_(-lr * scale)
                                updated_keys.add(s_key)
                            cwd_fn(p, o_raw, decay_keep_t, neg_lr_scale_t)
                        else:
                            o_dir = o_raw.to(dtype=p.dtype)
                            p.add_(o_dir, alpha=-lr * scale)
                else:
                    # NorMuon [P20]: REPLACES 0.2*sqrt(max(m,n)) (never stack both!).
                    # Zero .item() syncs: keep scale_nm strictly on-device.
                    for i, (p, tr) in enumerate(zip(active_p, active_tr, strict=True)):
                        o_raw = o_batch[i].transpose(-2, -1) if tr else o_batch[i]  # [m, n]
                        m, n = p.shape
                        o_f32 = o_raw.float()  # [m, n]
                        st = self.state[p]
                        if "v_row" not in st:
                            st["v_row"] = torch.zeros((m, 1), dtype=torch.float32, device=p.device)
                        v_row = st["v_row"]
                        v_row.mul_(normuon_beta).add_(
                            o_f32.pow(2).mean(dim=-1, keepdim=True), alpha=1.0 - normuon_beta
                        )
                        o_hat = o_f32 / torch.sqrt(v_row + 1e-10)  # [m, n]
                        o_hat_norm = o_hat.norm() + 1e-10
                        scale_nm = (0.2 * math.sqrt(m * n)) / o_hat_norm  # 0-D tensor on-device
                        o_dir = o_hat.to(dtype=p.dtype)
                        if wd != 0.0:
                            p.mul_(torch.where((o_dir * p) > 0, 1.0 - lr * wd, 1.0))
                        p.add_(o_dir * (-lr * scale_nm).to(dtype=p.dtype))

        return loss


class HybridOptimizer:
    """Unified wrapper pairing ShapeBatchedMuon (optional) and AdamW(0.9, 0.95)."""

    def __init__(
        self,
        *,
        muon: ShapeBatchedMuon | None,
        adamw: torch.optim.AdamW | None,
    ) -> None:
        self.muon = muon
        self.adamw = adamw

    @property
    def param_groups(self) -> list[dict[str, Any]]:
        # Dynamic property so load_state_dict() replacing inner param_group dicts never goes stale.
        groups: list[dict[str, Any]] = []
        if self.muon is not None:
            groups.extend(self.muon.param_groups)
        if self.adamw is not None:
            groups.extend(self.adamw.param_groups)
        return groups

    def zero_grad(self, set_to_none: bool = True) -> None:
        if self.muon is not None:
            self.muon.zero_grad(set_to_none=set_to_none)
        if self.adamw is not None:
            self.adamw.zero_grad(set_to_none=set_to_none)

    def step(self) -> None:
        if self.muon is not None:
            self.muon.step()
        if self.adamw is not None:
            self.adamw.step()

    def bmm_group_summary(self) -> list[tuple[int, int, int]]:
        if self.muon is None:
            return []
        return self.muon.bmm_group_summary()

    def state_dict(self) -> dict[str, Any]:
        return {
            "muon": self.muon.state_dict() if self.muon is not None else None,
            "adamw": self.adamw.state_dict() if self.adamw is not None else None,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if self.muon is not None and state.get("muon") is not None:
            self.muon.load_state_dict(state["muon"])
        if self.adamw is not None and state.get("adamw") is not None:
            self.adamw.load_state_dict(state["adamw"])


def build_optimizer(
    model: nn.Module,
    *,
    use_muon: bool = True,
    adamw_lr: float = 1.5e-3,
    muon_lr: float = 3e-3,
    wd: float = 0.1,
    variant: MuonVariant = "polar5",
) -> HybridOptimizer:
    """Partition model parameters and construct HybridOptimizer (Arm 0 AdamW or Arms 1-4 Muon)."""
    parts = partition_model_params(
        model, use_muon=use_muon, adamw_lr=adamw_lr, muon_lr=muon_lr, wd=wd
    )
    muon_opt = (
        ShapeBatchedMuon(
            parts["muon_groups"],
            lr=muon_lr,
            momentum=0.95,
            weight_decay=wd,
            variant=variant,
        )
        if parts["muon_groups"]
        else None
    )
    use_fused_adamw = bool(parts["adamw_groups"]) and all(
        p.is_cuda for g in parts["adamw_groups"] for p in g["params"]
    )
    adamw_opt = (
        torch.optim.AdamW(
            parts["adamw_groups"],
            lr=adamw_lr,
            betas=(0.9, 0.95),
            eps=1e-8,
            fused=use_fused_adamw,
        )
        if parts["adamw_groups"]
        else None
    )
    return HybridOptimizer(muon=muon_opt, adamw=adamw_opt)
