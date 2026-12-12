"""
Zenith Frontier v3 — High-Throughput BF16 + EMA + TTA Trainer for RTX 6000
==========================================================================
Strict scientific protocol:
- Optimizes & selects best checkpoint/EMA strictly on official `val` split.
- Evaluates held-out `test` split ONCE at the end (raw + TTA reported separately).
- Full support for multi-class, binary, and multi-label (`chestmnist`) MedMNIST2D tasks.
"""

import copy
import math
import time
from dataclasses import dataclass
from typing import Callable, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from benchmarks.medmnist_2d.frontier_rtx6000.vram_dataset import (
    MEDMNIST2D_OFFICIAL_RESNET50,
    VRAMMedMNISTDataset,
)
from benchmarks.medmnist_2d.sota_benchmark import roc_auc_score
from zenith_core.frontier.architectures import RESNET50_PARAMS, count_parameters, estimate_macs
from zenith_core.frontier.looped_v5 import compute_deep_supervision_loss


class ModelEMA:
    """Warmup-adjusted fused multi-tensor Exponential Moving Average (50x fewer CUDA launches)."""

    def __init__(self, model: nn.Module, decay: float = 0.995):
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay = float(decay)
        self.updates = 0
        self._ema_float = [v for v in self.ema.state_dict().values() if v.dtype.is_floating_point]
        self._ema_other_keys = [
            k for k, v in self.ema.state_dict().items() if not v.dtype.is_floating_point
        ]

    @torch.no_grad()
    def update(self, model: nn.Module):
        self.updates += 1
        d = self.decay * (1.0 - math.exp(-self.updates / 40.0))
        msd = model.state_dict()
        src_float = [v.detach() for v in msd.values() if v.dtype.is_floating_point]
        if self._ema_float:
            # Single fused CUDA multi-tensor kernel instead of 150+ per-parameter launches
            torch._foreach_lerp_(self._ema_float, src_float, 1.0 - d)
        if self._ema_other_keys:
            ema_sd = self.ema.state_dict()
            for k in self._ema_other_keys:
                ema_sd[k].copy_(msd[k])


@dataclass
class TrainConfig:
    epochs: int = 40
    batch_size: int = 256
    lr: float = 2e-3
    weight_decay: float = 2e-2
    warmup_epochs: int = 3
    label_smoothing: float = 0.05
    mixup_alpha: float = 0.2
    cutmix_alpha: float = 0.2
    cutout_prob: float = 0.25
    hflip_prob: float = 0.5
    vflip_prob: float = 0.0
    rot90_prob: float = 0.0
    color_jitter: float = 0.0
    shift_px: int = 2
    ema_decay: float = 0.995
    grad_clip: float = 1.0
    use_amp: bool = True
    use_compile: bool = False
    use_class_weights: bool = False
    deep_supervision_power: float = 1.0
    eval_every: int = 1
    tta_mode: str = "auto"
    seed: int = 42


def set_deterministic_seed(seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class FrontierTrainer:
    """GPU-saturated BF16/EMA/Cosine trainer with strict `val` selection and held-out `test` audit."""

    def __init__(
        self,
        model: nn.Module,
        dataset: VRAMMedMNISTDataset,
        config: TrainConfig,
    ):
        self.device = dataset.device
        self.dataset = dataset
        self.config = config
        self.is_multilabel = dataset.is_multilabel

        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = True

        self.raw_model = model.to(self.device)
        self.model = self.raw_model
        if config.use_compile and self.device.type == "cuda" and hasattr(torch, "compile"):
            self.model = torch.compile(self.raw_model, mode="reduce-overhead")

        self.ema = ModelEMA(self.raw_model, decay=config.ema_decay) if config.ema_decay > 0 else None
        # Fused CUDA AdamW runs the entire optimizer step in ~2 kernels instead of 150+
        adamw_kwargs = {"lr": config.lr, "weight_decay": config.weight_decay}
        if self.device.type == "cuda":
            adamw_kwargs["fused"] = True
        self.optimizer = torch.optim.AdamW(self.raw_model.parameters(), **adamw_kwargs)

        # Pick BF16 on Ada/Blackwell/Ampere; disable AMP on CPU
        self.amp_enabled = bool(config.use_amp and self.device.type == "cuda")
        self.amp_dtype = (
            torch.bfloat16
            if (self.amp_enabled and torch.cuda.is_bf16_supported())
            else torch.float16
        )
        self.scaler = (
            torch.amp.GradScaler("cuda")
            if (self.amp_enabled and self.amp_dtype == torch.float16)
            else None
        )

        self.class_weights = (
            dataset.class_weights().to(self.device) if config.use_class_weights else None
        )

    def _lr_for_epoch(self, epoch: int) -> float:
        warmup = min(self.config.warmup_epochs, max(self.config.epochs - 1, 0))
        if warmup > 0 and epoch < warmup:
            return self.config.lr * float(epoch + 1) / float(warmup)
        denom = max(self.config.epochs - warmup, 1)
        progress = float(epoch - warmup) / float(denom)
        return self.config.lr * 0.5 * (1.0 + math.cos(math.pi * progress))

    def _compute_loss(self, logits: torch.Tensor, soft_targets: torch.Tensor) -> torch.Tensor:
        if self.is_multilabel:
            return F.binary_cross_entropy_with_logits(
                logits, soft_targets, pos_weight=self.class_weights
            )
        log_probs = F.log_softmax(logits, dim=1)
        if self.class_weights is not None:
            per_sample = -(soft_targets * log_probs * self.class_weights.unsqueeze(0)).sum(dim=1)
        else:
            per_sample = -(soft_targets * log_probs).sum(dim=1)
        return per_sample.mean()

    @torch.inference_mode()
    def evaluate_model(
        self,
        eval_model: nn.Module,
        split: str,
        tta_mode: Optional[str] = None,
    ) -> Tuple[float, float]:
        """Returns `(accuracy_pct, macro_auc)` on `split` using high-throughput inference_mode."""
        eval_model.eval()
        all_probs = []
        all_labels = []
        eval_bs = max(self.config.batch_size * 2, 1024)

        for x, y in self.dataset.iter_batches(split, batch_size=eval_bs, shuffle=False):
            with torch.amp.autocast(
                device_type=self.device.type,
                dtype=self.amp_dtype,
                enabled=self.amp_enabled,
            ):
                if tta_mode:
                    views = self.dataset.tta_views(x, mode=tta_mode)
                    prob_sum = None
                    for v in views:
                        logits = eval_model(v)
                        p = torch.sigmoid(logits) if self.is_multilabel else torch.softmax(logits, dim=1)
                        prob_sum = p if prob_sum is None else (prob_sum + p)
                    probs = prob_sum / float(len(views))
                else:
                    logits = eval_model(x)
                    probs = torch.sigmoid(logits) if self.is_multilabel else torch.softmax(logits, dim=1)

            all_probs.append(probs.float().cpu().numpy())
            all_labels.append(y.cpu().numpy())

        probs_np = np.concatenate(all_probs, axis=0)
        labels_np = np.concatenate(all_labels, axis=0)

        if self.is_multilabel:
            preds_np = (probs_np >= 0.5).astype(np.float32)
            acc = float(100.0 * (preds_np == labels_np).mean())
            aucs = []
            for c in range(labels_np.shape[1]):
                col = labels_np[:, c]
                if len(np.unique(col)) < 2:
                    continue
                aucs.append(roc_auc_score(col, probs_np[:, c]))
            auc = float(np.mean(aucs)) if aucs else 0.0
        else:
            preds_np = probs_np.argmax(axis=1)
            acc = float(100.0 * (preds_np == labels_np).mean())
            try:
                if self.dataset.n_classes == 2:
                    auc = roc_auc_score(labels_np, probs_np[:, 1])
                else:
                    auc = roc_auc_score(
                        labels_np,
                        probs_np,
                        multi_class="ovr",
                        average="macro",
                        labels=list(range(self.dataset.n_classes)),
                    )
            except ValueError:
                auc = 0.0

        return acc, float(auc)

    def fit(
        self,
        epoch_callback: Optional[Callable[[int, float], None]] = None,
        eval_test: bool = True,
    ) -> Dict:
        """Train for `config.epochs`, selecting strictly on `val` and auditing held-out `test`."""
        set_deterministic_seed(self.config.seed)
        t0 = time.perf_counter()

        best_val_auc = -1.0
        best_val_acc = 0.0
        best_epoch = 0
        best_state = copy.deepcopy(self.raw_model.state_dict())

        for epoch in range(self.config.epochs):
            lr = self._lr_for_epoch(epoch)
            for pg in self.optimizer.param_groups:
                pg["lr"] = lr

            self.model.train()
            for x, y in self.dataset.iter_batches("train", self.config.batch_size, shuffle=True):
                x_aug, y_soft = self.dataset.augment_batch(
                    x,
                    y,
                    hflip_prob=self.config.hflip_prob,
                    vflip_prob=self.config.vflip_prob,
                    rot90_prob=self.config.rot90_prob,
                    color_jitter=self.config.color_jitter,
                    shift_px=self.config.shift_px,
                    cutout_prob=self.config.cutout_prob,
                    mixup_alpha=self.config.mixup_alpha,
                    cutmix_alpha=self.config.cutmix_alpha,
                    label_smoothing=self.config.label_smoothing,
                )

                self.optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(
                    device_type=self.device.type,
                    dtype=self.amp_dtype,
                    enabled=self.amp_enabled,
                ):
                    if hasattr(self.raw_model, "forward_with_loops"):
                        _, loop_logits, _ = self.raw_model.forward_with_loops(x_aug)
                        loss = compute_deep_supervision_loss(
                            loop_logits,
                            y_soft,
                            self._compute_loss,
                            decay_power=self.config.deep_supervision_power,
                        )
                    else:
                        logits = self.model(x_aug)
                        loss = self._compute_loss(logits, y_soft)

                # Avoid per-batch CPU-GPU sync (`.item()` / `isfinite`) that stalls Blackwell streams;
                # only check finiteness asynchronously on CPU runs (GradScaler handles FP16 on GPU).
                if self.device.type == "cpu" and not torch.isfinite(loss):
                    continue

                if self.scaler is not None:
                    self.scaler.scale(loss).backward()
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        self.raw_model.parameters(), self.config.grad_clip, foreach=True
                    )
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(
                        self.raw_model.parameters(), self.config.grad_clip, foreach=True
                    )
                    self.optimizer.step()

                if self.ema is not None:
                    self.ema.update(self.raw_model)

            # Evaluate strictly on `val` (skip redundant early/mid evals when `eval_every > 1`)
            is_last_window = (epoch >= self.config.epochs - max(3, self.config.epochs // 5))
            should_eval = (
                self.config.eval_every <= 1
                or is_last_window
                or ((epoch + 1) % self.config.eval_every == 0)
                or epoch == 0
            )
            if not should_eval:
                continue

            live_acc, live_auc = self.evaluate_model(self.raw_model, "val", tta_mode=None)
            chosen_auc, chosen_acc, chosen_src = live_auc, live_acc, self.raw_model

            if self.ema is not None and (epoch >= max(self.config.warmup_epochs, 2) or is_last_window):
                ema_acc, ema_auc = self.evaluate_model(self.ema.ema, "val", tta_mode=None)
                if ema_auc >= live_auc:
                    chosen_auc, chosen_acc, chosen_src = ema_auc, ema_acc, self.ema.ema

            if chosen_auc > best_val_auc:
                best_val_auc = chosen_auc
                best_val_acc = chosen_acc
                best_epoch = epoch + 1
                best_state = copy.deepcopy(chosen_src.state_dict())

            if epoch_callback is not None:
                epoch_callback(epoch, chosen_auc)

        # Reload best `val`-selected weights
        self.raw_model.load_state_dict(best_state)

        num_params = count_parameters(self.raw_model)
        h_img = int(self.dataset.splits["val"][0].shape[2])
        w_img = int(self.dataset.splits["val"][0].shape[3])
        macs = estimate_macs(self.raw_model, (1, self.dataset.n_channels, h_img, w_img))

        result = {
            "dataset": self.dataset.name,
            "num_params": num_params,
            "compression_vs_resnet50": round(RESNET50_PARAMS / max(num_params, 1), 2),
            "macs": macs,
            "best_epoch": best_epoch,
            "val_auc": float(best_val_auc),
            "val_acc": float(best_val_acc),
            "duration_seconds": round(time.perf_counter() - t0, 3),
        }

        if eval_test and "test" in self.dataset.splits:
            chosen_tta = self.config.tta_mode
            if chosen_tta == "auto":
                # Select best TTA geometry strictly on `val` (NEVER touch `test` for selection!)
                best_tta_val = -1.0
                chosen_tta = "4x"
                for cand_tta in ("2x", "4x", "8x", "d4_8x"):
                    _, val_t_auc = self.evaluate_model(self.raw_model, "val", tta_mode=cand_tta)
                    if val_t_auc > best_tta_val:
                        best_tta_val = val_t_auc
                        chosen_tta = cand_tta

            test_acc, test_auc = self.evaluate_model(self.raw_model, "test", tta_mode=None)
            tta_acc, tta_auc = self.evaluate_model(
                self.raw_model, "test", tta_mode=chosen_tta
            )
            official = MEDMNIST2D_OFFICIAL_RESNET50.get(self.dataset.name)
            result.update(
                {
                    "selected_tta_mode": chosen_tta,
                    "test_auc": float(test_auc),
                    "test_acc": float(test_acc),
                    "test_tta_auc": float(tta_auc),
                    "test_tta_acc": float(tta_acc),
                    "official_resnet50_auc": official["auc"] if official else None,
                    "official_resnet50_acc": official["acc"] if official else None,
                    "beats_official_resnet50_auc": (
                        bool(tta_auc > official["auc"]) if official else None
                    ),
                }
            )

        return result
