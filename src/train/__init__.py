"""Stage 1 training, Modal safety guards, checkpointing, and watchdogs (M03)."""

from src.train.checkpoint import load_checkpoint, save_checkpoint, unwrap_model
from src.train.config import TrainConfig
from src.train.logging_utils import JSONLLogger, get_git_sha
from src.train.modal_guards import (
    MODAL_RATES_USD_PER_SEC,
    BudgetExceededError,
    CostWatchdog,
    estimate_all_in_rate_per_sec,
    modal_safe_kwargs,
)
from src.train.trainer import Stage1Trainer
from src.train.watchdogs import TrainingAbortError, TrainingWatchdog

__all__ = [
    "BudgetExceededError",
    "CostWatchdog",
    "JSONLLogger",
    "MODAL_RATES_USD_PER_SEC",
    "Stage1Trainer",
    "TrainConfig",
    "TrainingAbortError",
    "TrainingWatchdog",
    "estimate_all_in_rate_per_sec",
    "get_git_sha",
    "load_checkpoint",
    "modal_safe_kwargs",
    "save_checkpoint",
    "unwrap_model",
]
