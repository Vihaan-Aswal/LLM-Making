"""Stage 1 optimizers, shape-batched Split-Muon, WSD schedule, and CPU Tail-EMA (M05)."""

from src.optim.ema import CPUTailEMA
from src.optim.muon import (
    NS5_COEFFS,
    POLAR5_COEFFS,
    HybridOptimizer,
    ShapeBatchedMuon,
    build_optimizer,
    ns5_bmm,
    polar5_bmm,
)
from src.optim.param_groups import partition_model_params
from src.optim.schedule import WSDSchedule, pilot_wsd_schedule

__all__ = [
    "CPUTailEMA",
    "HybridOptimizer",
    "NS5_COEFFS",
    "POLAR5_COEFFS",
    "ShapeBatchedMuon",
    "WSDSchedule",
    "build_optimizer",
    "ns5_bmm",
    "partition_model_params",
    "pilot_wsd_schedule",
    "polar5_bmm",
]
