"""Strict disjoint parameter-group router for Stage 1 optimizers (M05).

Partition rules (docs/04_STAGE1_ARCHITECTURE_SPEC.md §5.1, ADR-004, ADR-017):
  - Split 2D hidden matrices (W_Q, W_K, W_V, W_O, W_gate, W_up, W_down, W_K_eng, W_V_eng):
      * Arm 0 (use_muon=False): AdamW (0.9, 0.95), wd=0.1, lr_mult=1.0 (adamw_lr)
      * Arms 1-4 (use_muon=True): Shape-Batched Split Muon, wd=0.1 (CWD), lr_mult=1.0 (muon_lr)
  - Tied embedding / LM-head (wte): AdamW, wd=0.0 ([B04]), lr_mult=1.0
  - 1D norms (RMSNorm, QK-Norm, N_rec): AdamW, wd=0.1 ([P18] App. D), lr_mult=1.0
  - Engram Conv1D: AdamW, wd=0.0 ([P22] §3.1), lr_mult=1.0
  - Contiguous Engram table (e_flat / engram_table): AdamW, wd=0.0, lr_mult=5.0 ([P02] Table 5)
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn


def _is_engram_table(name: str) -> bool:
    low = name.lower()
    return "e_flat" in low or "engram_table" in low


def _is_embedding_param(name: str, param: nn.Parameter, emb_param_ids: set[int]) -> bool:
    low = name.lower()
    return id(param) in emb_param_ids or low == "wte.weight" or low.endswith(".wte.weight")


def _is_conv_param(name: str, param: nn.Parameter) -> bool:
    low = name.lower()
    return "conv" in low or param.ndim == 3


def partition_model_params(
    model: nn.Module,
    *,
    use_muon: bool,
    adamw_lr: float,
    muon_lr: float,
    wd: float = 0.1,
) -> dict[str, Any]:
    """Partition 100% of unique trainable parameters into disjoint optimizer groups."""
    emb_param_ids: set[int] = set()
    for mod in model.modules():
        if isinstance(mod, nn.Embedding):
            emb_param_ids.add(id(mod.weight))

    muon_params: list[torch.nn.Parameter] = []
    muon_names: list[str] = []
    adamw_decay_hidden: list[torch.nn.Parameter] = []
    adamw_wte: list[torch.nn.Parameter] = []
    adamw_norms: list[torch.nn.Parameter] = []
    adamw_conv: list[torch.nn.Parameter] = []
    adamw_engram: list[torch.nn.Parameter] = []

    seen_ids: set[int] = set()
    total_trainable_unique = 0

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        pid = id(param)
        if pid in seen_ids:
            continue
        seen_ids.add(pid)
        total_trainable_unique += param.numel()

        if _is_engram_table(name):
            adamw_engram.append(param)
        elif _is_embedding_param(name, param, emb_param_ids):
            adamw_wte.append(param)
        elif _is_conv_param(name, param):
            adamw_conv.append(param)
        elif param.ndim == 1:
            adamw_norms.append(param)
        elif param.ndim == 2:
            if use_muon:
                muon_params.append(param)
                muon_names.append(name)
            else:
                adamw_decay_hidden.append(param)
        else:
            raise ValueError(
                f"Unhandled parameter shape for {name!r}: shape={tuple(param.shape)}, "
                f"ndim={param.ndim}"
            )

    # Hard invariant checks: 100% coverage, zero duplicates, strict Muon isolation.
    all_groups = [
        muon_params,
        adamw_decay_hidden,
        adamw_wte,
        adamw_norms,
        adamw_conv,
        adamw_engram,
    ]
    assigned_ids: list[int] = [id(p) for grp in all_groups for p in grp]
    assert len(assigned_ids) == len(set(assigned_ids)), "Duplicate parameter routed to >1 group"
    assigned_numel = sum(p.numel() for grp in all_groups for p in grp)
    assert assigned_numel == total_trainable_unique, (
        f"Param routing dropped/added params: {assigned_numel} != {total_trainable_unique}"
    )

    forbidden_in_muon = {id(p) for p in (adamw_wte + adamw_norms + adamw_conv + adamw_engram)}
    for p, nm in zip(muon_params, muon_names, strict=True):
        assert p.ndim == 2, f"Non-2D tensor routed to Muon: {nm} shape={tuple(p.shape)}"
        assert id(p) not in forbidden_in_muon, f"Forbidden tensor routed to Muon: {nm}"

    muon_groups: list[dict[str, Any]] = []
    if muon_params:
        muon_groups.append(
            {
                "name": "muon_hidden_2d",
                "params": muon_params,
                "param_names": muon_names,
                "lr": muon_lr,
                "base_lr": muon_lr,
                "weight_decay": wd,
                "lr_mult": 1.0,
            }
        )

    adamw_groups: list[dict[str, Any]] = []
    if adamw_decay_hidden:
        adamw_groups.append(
            {
                "name": "adamw_hidden_2d",
                "params": adamw_decay_hidden,
                "lr": adamw_lr,
                "base_lr": adamw_lr,
                "weight_decay": wd,
                "lr_mult": 1.0,
            }
        )
    if adamw_wte:
        adamw_groups.append(
            {
                "name": "adamw_wte",
                "params": adamw_wte,
                "lr": adamw_lr,
                "base_lr": adamw_lr,
                "weight_decay": 0.0,
                "lr_mult": 1.0,
            }
        )
    if adamw_norms:
        adamw_groups.append(
            {
                "name": "adamw_norms",
                "params": adamw_norms,
                "lr": adamw_lr,
                "base_lr": adamw_lr,
                "weight_decay": wd,
                "lr_mult": 1.0,
            }
        )
    if adamw_conv:
        adamw_groups.append(
            {
                "name": "adamw_conv",
                "params": adamw_conv,
                "lr": adamw_lr,
                "base_lr": adamw_lr,
                "weight_decay": 0.0,
                "lr_mult": 1.0,
            }
        )
    if adamw_engram:
        adamw_groups.append(
            {
                "name": "adamw_engram_table",
                "params": adamw_engram,
                "lr": adamw_lr * 5.0,
                "base_lr": adamw_lr * 5.0,
                "weight_decay": 0.0,
                "lr_mult": 5.0,
            }
        )

    return {
        "muon_groups": muon_groups,
        "adamw_groups": adamw_groups,
        "total_trainable_unique": total_trainable_unique,
    }
