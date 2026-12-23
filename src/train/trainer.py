"""Pure-PyTorch Stage 1 Trainer with static-shape 2K/8K compile paths (M03).

Proactive Throughput Design:
  - Separate static-shape compiled forward callables for T=2048 and T=8192 so Phase 2
    and Phase 3 (50/50 cooldown alternation) never trigger torch.compile recompilation.
  - Zero .item() GPU syncs inside the inner micro-batch gradient accumulation loop.
  - non_blocking=True H2D batch transfers when running on CUDA.

Refs: ADR-002, ADR-003, ADR-004, ADR-016, ADR-017, docs/04_STAGE1_ARCHITECTURE_SPEC.md.
"""

from __future__ import annotations

import math
import random
import signal
import threading
import time
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from src.data.loader import (
    CurriculumConfig,
    CurriculumDataLoader,
    ShardPool,
    compute_doc_pos_targets_torch,
    iter_micro_batches,
)
from src.data.tokenizer import load_tokenizer
from src.model import (
    DenseTransformerLM,
    LoopedTransformerLM,
    arm0_dense_config,
    arm2_loop_config,
    arm3_dense_engram_config,
    arm4_hero_config,
    toy_12m_config,
    toy_engram_config,
    toy_hero_config,
    toy_loop_config,
)
from src.model.layers import build_causal_flex_block_mask
from src.model.looped import _build_lpt_flex_block_mask
from src.optim import CPUTailEMA, WSDSchedule, build_optimizer
from src.train.checkpoint import (
    CachedValSet,
    build_val_cache,
    eval_val_bpb,
    load_checkpoint,
    save_checkpoint,
    save_ema_export,
)
from src.train.config import TrainConfig
from src.train.logging_utils import JSONLLogger, get_git_sha
from src.train.modal_guards import BudgetExceededError, CostWatchdog
from src.train.watchdogs import TrainingAbortError, TrainingWatchdog


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _foreach_l2_norm(grads: list[torch.Tensor], device: torch.device) -> torch.Tensor:
    """Fused L2 norm of a list of gradient tensors without full FP32 copies."""
    if not grads:
        return torch.zeros((), dtype=torch.float32, device=device)
    per_tensor = torch._foreach_norm(grads, 2.0)
    return torch.linalg.vector_norm(torch.stack([n.float() for n in per_tensor]))


def _compute_grad_norm_and_clip(
    model: nn.Module,
    max_norm: float,
    *,
    loss_tensor: torch.Tensor | None = None,
) -> tuple[float, float, float, bool, float]:
    """Single-pass fused grad norm + in-place clipping with one GPU->CPU sync."""
    bb_grads: list[torch.Tensor] = []
    eng_grads: list[torch.Tensor] = []
    device: torch.device | None = None
    for name, p in model.named_parameters():
        if p.grad is None:
            continue
        if device is None:
            device = p.grad.device
        if "e_flat" in name.lower() or "engram" in name.lower():
            eng_grads.append(p.grad)
        else:
            bb_grads.append(p.grad)

    if device is None:
        loss_val = float(loss_tensor.item()) if loss_tensor is not None else 0.0
        return 0.0, 0.0, 0.0, False, loss_val

    bb_norm_t = _foreach_l2_norm(bb_grads, device)
    eng_norm_t = _foreach_l2_norm(eng_grads, device)
    total_norm_t = torch.hypot(bb_norm_t, eng_norm_t)

    # Single GPU->CPU sync for norms (and optional loss tensor).
    if loss_tensor is not None:
        total_norm, gn_bb, gn_eng, loss_val = torch.stack(
            [total_norm_t, bb_norm_t, eng_norm_t, loss_tensor.float()]
        ).tolist()
    else:
        total_norm, gn_bb, gn_eng = torch.stack([total_norm_t, bb_norm_t, eng_norm_t]).tolist()
        loss_val = 0.0
    clipped = bool(max_norm > 0.0 and math.isfinite(total_norm) and total_norm > max_norm)
    if clipped:
        clip_coef = max_norm / (total_norm + 1e-6)
        torch._foreach_mul_(bb_grads + eng_grads, clip_coef)
    return float(total_norm), float(gn_bb), float(gn_eng), clipped, float(loss_val)


def _compute_grad_norm(model: nn.Module) -> tuple[float, float, float]:
    """Compute (total_norm, backbone_norm, engram_norm) in a single fused pass."""
    total_norm, gn_bb, gn_eng, _clipped, _loss = _compute_grad_norm_and_clip(model, max_norm=0.0)
    return total_norm, gn_bb, gn_eng


def build_model_from_config(cfg: TrainConfig) -> DenseTransformerLM | LoopedTransformerLM:
    if cfg.model == "arm0_dense":
        return DenseTransformerLM(arm0_dense_config(attn_backend=cfg.attn_backend))
    if cfg.model == "toy_12m":
        return DenseTransformerLM(toy_12m_config(attn_backend=cfg.attn_backend))
    if cfg.model == "arm2_loop_p7a":
        return LoopedTransformerLM(
            arm2_loop_config("loop_mup", attn_backend=cfg.attn_backend)
        )
    if cfg.model == "arm2_loop_p7b":
        return LoopedTransformerLM(arm2_loop_config("n_rec", attn_backend=cfg.attn_backend))
    if cfg.model == "toy_loop_p7a":
        return LoopedTransformerLM(toy_loop_config("loop_mup", attn_backend=cfg.attn_backend))
    if cfg.model == "toy_loop_p7b":
        return LoopedTransformerLM(toy_loop_config("n_rec", attn_backend=cfg.attn_backend))
    if cfg.model == "arm3_dense_engram":
        return DenseTransformerLM(arm3_dense_engram_config(attn_backend=cfg.attn_backend))
    if cfg.model == "arm4_hero_p7a":
        return LoopedTransformerLM(arm4_hero_config("loop_mup", attn_backend=cfg.attn_backend))
    if cfg.model == "arm4_hero_p7b":
        return LoopedTransformerLM(arm4_hero_config("n_rec", attn_backend=cfg.attn_backend))
    if cfg.model == "toy_engram":
        return DenseTransformerLM(toy_engram_config(attn_backend=cfg.attn_backend))
    if cfg.model == "toy_hero_p7a":
        return LoopedTransformerLM(toy_hero_config("loop_mup", attn_backend=cfg.attn_backend))
    if cfg.model == "toy_hero_p7b":
        return LoopedTransformerLM(toy_hero_config("n_rec", attn_backend=cfg.attn_backend))
    raise ValueError(f"Unknown model preset: {cfg.model!r}")


class Stage1Trainer:
    """Self-contained pure-PyTorch Stage 1 training loop with resume & watchdogs."""

    def __init__(
        self,
        config: TrainConfig,
        *,
        shards_root: str | Path,
        run_dir: str | Path,
        tokenizer_path: str | Path | None = None,
        device: str | torch.device | None = None,
        curriculum_config: CurriculumConfig | None = None,
        cost_watchdog: CostWatchdog | None = None,
        on_checkpoint_saved: Callable[[Path], None] | None = None,
    ) -> None:
        self.config = config
        self.shards_root = Path(shards_root)
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.on_checkpoint_saved = on_checkpoint_saved
        self.config_sha = config.config_sha256()
        self.git_sha = get_git_sha()

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        if self.device.type == "cuda":
            torch.set_float32_matmul_precision("high")

        seed_everything(config.seed)

        self.model = build_model_from_config(config).to(self.device)
        use_muon = config.optimizer != "adamw"
        variant = "polar5" if config.optimizer == "adamw" else config.optimizer
        self.optimizer = build_optimizer(
            self.model,
            use_muon=use_muon,
            adamw_lr=config.adamw_lr,
            muon_lr=config.muon_lr,
            wd=config.wd,
            variant=variant,  # type: ignore[arg-type]
        )
        self.schedule = WSDSchedule(
            total_steps=config.total_steps,
            warmup_steps=config.warmup_steps,
            cooldown_start=config.cooldown_start,
        )
        use_gpu_ema = (
            self.device.type == "cuda"
            and torch.cuda.get_device_properties(self.device).total_memory >= 16 * (1024**3)
        )
        self.ema = CPUTailEMA(
            start_step=config.ema_start,
            update_every=config.ema_every,
            decay=config.ema_decay,
            use_gpu_shadow=use_gpu_ema,
        )
        self.watchdog = TrainingWatchdog(
            grad_clip=config.grad_clip,
            spike_limit=config.spike_limit,
            spike_multiplier=config.spike_multiplier,
            cost_watchdog=cost_watchdog,
        )
        self.logger = JSONLLogger(self.run_dir / "metrics.jsonl")

        if curriculum_config is not None:
            self.curriculum_cfg = curriculum_config
        else:
            if config.schedule == "pilot":
                p1, p2, p3 = config.total_steps, 0, 0
            elif config.schedule == "dryrun":
                p1, p2, p3 = config.cooldown_start, 0, config.total_steps - config.cooldown_start
            else:
                p1, p2, p3 = 7629, 477, 1431
            self.curriculum_cfg = CurriculumConfig(
                batch_tokens=config.batch_tokens,
                t_short=2048,
                b_short=config.batch_tokens // 2048,
                t_long=8192,
                b_long=config.batch_tokens // 8192,
                phase1_steps=p1,
                phase2_steps=p2,
                phase3_steps=p3,
                seed=config.seed,
            )
        self.loader = CurriculumDataLoader(
            self.shards_root,
            self.curriculum_cfg,
            pin_memory=(self.device.type == "cuda"),
            return_raw_u16=(self.device.type == "cuda"),
        )

        self.val_pool: ShardPool | None = None
        val_dir = self.shards_root / "fineweb_val"
        if val_dir.exists():
            self.val_pool = ShardPool(val_dir)
        self.tokenizer = load_tokenizer(tokenizer_path) if tokenizer_path is not None else None
        self._val_cache: dict[tuple[int, int, int], CachedValSet] = {}

        # Static-shape compiled callables (T=2048, T=8192, and eval) to avoid recompile churn.
        self._compiled_2k: Any | None = None
        self._compiled_8k: Any | None = None
        self._compiled_eval: Any | None = None
        if config.use_compile:
            self._compiled_2k = torch.compile(self.model)
            self._compiled_8k = torch.compile(self.model)
            self._compiled_eval = torch.compile(self.model)

        self.step = 0
        self.tokens_seen = 0
        self._stop_requested = False

    def eval_validation(self, *, seq_len: int | None = None) -> tuple[float, float]:
        """Run validation BPB using the compiled eval graph and cached static val batches."""
        if self.val_pool is None or self.tokenizer is None:
            raise ValueError("eval_validation requires both val_pool and tokenizer")
        eval_len = min(self.curriculum_cfg.t_short if seq_len is None else seq_len, 2048)
        eval_bsz = min(self.config.micro_batch_2k, 4)
        eval_num_batches = self.config.eval_batches
        total_seqs = eval_bsz * eval_num_batches
        if (
            eval_len == 2048
            and total_seqs == 16
            and self.config.micro_batch_2k >= 16
            and self.val_pool.remaining_tokens() >= 16 * 2048 + 1
        ):
            eval_bsz = 16
            eval_num_batches = 1

        key = (eval_len, eval_bsz, eval_num_batches)
        val_cache = self._val_cache.get(key)
        if val_cache is None:
            use_compiled_flex = (
                self._compiled_eval is not None and self.config.attn_backend == "flex"
            )
            val_cache = build_val_cache(
                self.model,
                self.val_pool,
                self.tokenizer,
                seq_len=eval_len,
                batch_size=eval_bsz,
                num_batches=eval_num_batches,
                device=self.device,
                eos_token_id=self.curriculum_cfg.eos_token_id,
                use_compiled_flex=use_compiled_flex,
            )
            self._val_cache[key] = val_cache

        return eval_val_bpb(
            self.model,
            self.val_pool,
            self.tokenizer,
            seq_len=eval_len,
            batch_size=eval_bsz,
            num_batches=eval_num_batches,
            device=self.device,
            precision=self.config.precision,
            compiled_model=self._compiled_eval,
            val_cache=val_cache,
        )

    def eval_ema_validation(self, *, seq_len: int = 2048) -> tuple[float, float] | None:
        """Load EMA shadow weights into self.model and evaluate cached val_bpb."""
        if self.ema.shadow is None or self.val_pool is None or self.tokenizer is None:
            return None
        self.ema.load_into(self.model)
        return self.eval_validation(seq_len=seq_len)

    def _get_runner(self, seq_len: int) -> nn.Module:
        if not self.config.use_compile:
            return self.model
        if seq_len == 2048 and self._compiled_2k is not None:
            return self._compiled_2k
        if seq_len == 8192 and self._compiled_8k is not None:
            return self._compiled_8k
        return self._compiled_2k if self._compiled_2k is not None else self.model

    def _transfer(self, t: torch.Tensor) -> torch.Tensor:
        if self.device.type == "cuda":
            return t.to(self.device, non_blocking=True)
        return t.to(self.device)

    def _save(self, *, milestone_name: str | None = None, notify: bool = True) -> Path:
        self.logger.flush()
        path = save_checkpoint(
            self.run_dir,
            model=self.model,
            optimizer=self.optimizer,
            ema=self.ema,
            loader=self.loader,
            step=self.step,
            tokens_seen=self.tokens_seen,
            config_sha=self.config_sha,
            git_sha=self.git_sha,
            milestone_name=milestone_name,
        )
        if notify and self.on_checkpoint_saved is not None:
            self.on_checkpoint_saved(path)
        return path

    def resume(self, ckpt_path: str | Path) -> dict[str, Any]:
        meta = load_checkpoint(
            ckpt_path,
            model=self.model,
            optimizer=self.optimizer,
            ema=self.ema,
            loader=self.loader,
            map_location=self.device,
        )
        self.step = meta["step"]
        self.tokens_seen = meta["tokens_seen"]
        if self.loader.step == self.step + 1:
            warnings.warn(
                f"Legacy emergency checkpoint offset detected: loader.step={self.loader.step} "
                f"!= step={self.step}; realigning loader.step={self.step} while keeping current "
                "ShardPool cursors (R_D=0 preserved).",
                stacklevel=2,
            )
            self.loader.step = self.step
        self.logger.trim_after_step(self.step)
        return meta

    def train(self, *, stop_after_steps: int | None = None) -> dict[str, Any]:
        """Run training loop up to total_steps (or stop_after_steps steps from current step)."""
        t_start = time.perf_counter()
        target_end = (
            self.config.total_steps
            if stop_after_steps is None
            else min(self.config.total_steps, self.step + stop_after_steps)
        )
        use_bf16 = self.config.precision == "bf16" and self.device.type == "cuda"
        self.model.train()
        last_loss = float("nan")
        steps_completed = 0
        max_grad_norm = 0.0
        spike_steps = 0
        last_val_loss: float | None = None
        last_val_bpb: float | None = None
        last_val_step: int | None = None

        self._stop_requested = False
        installed_sigterm = False
        prev_sigterm: Any = None
        if threading.current_thread() is threading.main_thread():

            def _handle_sigterm(_signum: int, _frame: Any) -> None:
                # Only set a flag here — torch.save / volume.commit() are NOT signal-safe.
                self._stop_requested = True

            prev_sigterm = signal.signal(signal.SIGTERM, _handle_sigterm)
            installed_sigterm = True

        try:
            while self.step < target_end:
                step_t0 = time.perf_counter()
                prev_loader_state = self.loader.state_dict()
                step_batch = self.loader.next_batch()
                phase = int(step_batch["phase"])
                if "raw_u16" in step_batch:
                    raw_gpu = self._transfer(step_batch["raw_u16"])
                    inp_all, tgt_all, doc_all, pos_all = compute_doc_pos_targets_torch(
                        raw_gpu, eos_token_id=self.curriculum_cfg.eos_token_id
                    )
                    step_batch = {
                        "step": step_batch["step"],
                        "phase": phase,
                        "input_ids": inp_all,
                        "targets": tgt_all,
                        "doc_ids": doc_all,
                        "pos_ids": pos_all,
                        "pool_names": step_batch["pool_names"],
                    }
                seq_len = int(step_batch["input_ids"].shape[1])
                bsz = int(step_batch["input_ids"].shape[0])
                mb = self.config.micro_batch_2k if seq_len <= 2048 else self.config.micro_batch_8k
                if bsz % mb != 0:
                    mb = bsz
                grad_accum = bsz // mb

                # 1-indexed schedule step so step 0 warms up > 0 and final step reaches 0.
                lr_mult = self.schedule.apply_lr(self.optimizer, self.step + 1)
                lr_adamw = self.config.adamw_lr * lr_mult
                lr_muon = self.config.muon_lr * lr_mult if self.config.optimizer != "adamw" else 0.0

                self.optimizer.zero_grad(set_to_none=True)
                runner = self._get_runner(seq_len)
                loss_accum_t = torch.zeros((), dtype=torch.float32, device=self.device)

                # Inner micro-batch loop: ZERO .item() GPU syncs.
                for mb_batch in iter_micro_batches(step_batch, mb):
                    inp = self._transfer(mb_batch["input_ids"])
                    tgt = self._transfer(mb_batch["targets"])
                    doc_id = self._transfer(mb_batch["doc_ids"])
                    pos_id = self._transfer(mb_batch["pos_ids"])

                    fwd_kwargs: dict[str, Any] = {
                        "pos_id": pos_id,
                        "doc_id": doc_id,
                        "targets": tgt,
                        "return_logits": False,
                    }
                    if self.config.use_compile and self.config.attn_backend == "flex":
                        mb_bsz, mb_len = inp.shape
                        fwd_kwargs["causal_block_mask"] = build_causal_flex_block_mask(
                            bsz=mb_bsz,
                            t_q=mb_len,
                            t_k=mb_len,
                            doc_id=doc_id,
                            device=self.device,
                        )
                        if (
                            isinstance(self.model, LoopedTransformerLM)
                            and self.model.config.n_loops >= 2
                        ):
                            fwd_kwargs["lpt_block_mask"] = _build_lpt_flex_block_mask(
                                bsz=mb_bsz,
                                t_q=mb_len,
                                lpt_window=self.model.config.lpt_window,
                                doc_id=doc_id,
                                device=self.device,
                            )

                    if use_bf16:
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            _logits, mb_loss = runner(inp, **fwd_kwargs)
                    else:
                        _logits, mb_loss = runner(inp, **fwd_kwargs)

                    assert mb_loss is not None
                    scaled_loss = mb_loss / float(grad_accum)
                    scaled_loss.backward()
                    loss_accum_t = loss_accum_t + scaled_loss.detach().float()

                # Single combined GPU->CPU sync per optimizer step for loss & fused grad norms.
                grad_norm, gn_bb, gn_eng, clipped, loss_val = _compute_grad_norm_and_clip(
                    self.model, self.config.grad_clip, loss_tensor=loss_accum_t
                )
                if math.isfinite(grad_norm) and grad_norm > max_grad_norm:
                    max_grad_norm = grad_norm
                if grad_norm > self.watchdog.spike_threshold:
                    spike_steps += 1

                try:
                    est_usd = self.watchdog.check_step(
                        step=self.step, loss=loss_val, grad_norm=grad_norm
                    )
                except (TrainingAbortError, BudgetExceededError) as exc:
                    self.loader.load_state_dict(prev_loader_state)
                    self._save(milestone_name=f"emergency_step_{self.step:06d}.pt")
                    self.logger.log(
                        {
                            "step": self.step,
                            "tokens_seen": self.tokens_seen,
                            "phase": phase,
                            "seq_len": seq_len,
                            "train_loss": loss_val,
                            "grad_norm": grad_norm,
                            "clipped": clipped,
                            "elapsed_s": round(time.perf_counter() - t_start, 3),
                            "git_sha": self.git_sha,
                            "config_sha": self.config_sha,
                            "abort_reason": str(exc),
                        }
                    )
                    raise

                self.optimizer.step()
                self.step += 1
                self.tokens_seen += bsz * seq_len
                steps_completed += 1
                last_loss = loss_val

                self.ema.maybe_update(self.model, self.step)

                val_loss = None
                val_bpb = None
                if (
                    self.val_pool is not None
                    and self.tokenizer is not None
                    and self.config.eval_every > 0
                    and (
                        self.step % self.config.eval_every == 0
                        or self.step == self.config.total_steps
                    )
                ):
                    val_loss, val_bpb = self.eval_validation(seq_len=min(seq_len, 2048))
                    last_val_loss = val_loss
                    last_val_bpb = val_bpb
                    last_val_step = self.step

                step_ms = (time.perf_counter() - step_t0) * 1000.0
                tok_per_s = (bsz * seq_len) / max(1e-6, step_ms / 1000.0)
                self.logger.log(
                    {
                        "step": self.step,
                        "tokens_seen": self.tokens_seen,
                        "phase": phase,
                        "seq_len": seq_len,
                        "train_loss": round(loss_val, 6),
                        "val_loss": round(val_loss, 6) if val_loss is not None else None,
                        "val_bpb": round(val_bpb, 6) if val_bpb is not None else None,
                        "lr_adamw": lr_adamw,
                        "lr_muon": lr_muon,
                        "grad_norm": round(grad_norm, 6),
                        "grad_norm_backbone": round(gn_bb, 6),
                        "grad_norm_engram": round(gn_eng, 6),
                        "clipped": clipped,
                        "tok_per_s": round(tok_per_s, 1),
                        "step_ms": round(step_ms, 2),
                        "elapsed_s": round(time.perf_counter() - t_start, 3),
                        "est_usd": round(est_usd, 6),
                        "git_sha": self.git_sha,
                        "config_sha": self.config_sha,
                    }
                )

                milestone: str | None = None
                if self.step == self.config.pre_cooldown_step:
                    milestone = f"step_{self.step:06d}.pt"
                elif self.step == self.config.total_steps:
                    milestone = f"step_{self.step:06d}.pt"

                should_ckpt = (
                    milestone is not None
                    or (self.config.ckpt_every > 0 and self.step % self.config.ckpt_every == 0)
                )
                is_final_step = self.step == self.config.total_steps
                if should_ckpt:
                    self._save(milestone_name=milestone, notify=not is_final_step)

                if self._stop_requested and self.step < target_end:
                    if not should_ckpt:
                        self._save(
                            milestone_name=f"emergency_sigterm_step_{self.step:06d}.pt",
                            notify=True,
                        )
                    break
        finally:
            if installed_sigterm:
                signal.signal(signal.SIGTERM, prev_sigterm)

        if self.step == self.config.total_steps:
            self.logger.flush()
            final_notify_path: Path | None = None
            if self.ema.shadow is not None:
                final_notify_path = save_ema_export(self.run_dir, self.ema)
            elif milestone_path := (self.run_dir / f"step_{self.step:06d}.pt"):
                if milestone_path.exists():
                    final_notify_path = milestone_path
            if final_notify_path is not None and self.on_checkpoint_saved is not None:
                self.on_checkpoint_saved(final_notify_path)
        self.logger.flush()

        return {
            "step": self.step,
            "tokens_seen": self.tokens_seen,
            "steps_completed": steps_completed,
            "last_loss": last_loss,
            "max_grad_norm": round(max_grad_norm, 6),
            "spike_steps": spike_steps,
            "last_val_loss": last_val_loss,
            "last_val_bpb": last_val_bpb,
            "last_val_step": last_val_step,
            "elapsed_s": round(time.perf_counter() - t_start, 3),
            "config_sha": self.config_sha,
            "stopped_early": bool(self._stop_requested),
        }
