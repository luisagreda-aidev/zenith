"""
Zenith Frontier v5 — Looped Recurrent-Depth Frontier Cells & Deep Supervision
==============================================================================
Combines:
1. Weight-Tied Recurrent Depth (`LoopedFrontierStage`):
   Applies a SINGLE wider, richer `FrontierCell` (Clifford Cl(2,0) + Kuramoto S^1 +
   Symplectic Verlet + D4 Equivariance + Tropical Morphology + Padé) across K loops
   with convex relaxation alpha_t in (0, 1], anchor input-injection beta_t in (0, 0.5],
   and per-step learned time embeddings e_t:
       h_tilde = (1 - beta_t) * h_t + beta_t * x_0 + e_t
       h_{t+1} = (1 - alpha_t) * h_t + alpha_t * F_theta(h_tilde)

2. Formally Verified Stability & Banach Contraction (Lean 4 `FrontierV5Looped.lean`):
   - `looped_convex_state_bounded`: Unconditional L_inf bound |h_K| <= M for ALL K >= 0.
   - `looped_banach_contraction`: Input-anchor beta > 0 forces strict contraction
     rate rho = 1 - alpha * beta < 1 (unique fixed point, exponential stability).
   - `deep_supervision_convex_bound`: Normalized multi-loop supervision loss is bounded
     strictly within [min_t L_t, max_t L_t].
   - `looped_param_efficiency_gain`: Weight-tying frees parameter budget so the single
     shared cell becomes much wider inside the EXACT same Nano/Micro/Tiny cap!

3. Deep Supervision + Test-Time Compute Scaling + Parameter-Free Entropy Halting:
   - During training, Stage 3 emits logits at EVERY loop step t = 1..K_3 with
     monotonically increasing weights w_t = t / K_3 (gradient pooling + iterative refinement).
   - During inference (`eval()`), runs up to K_3 + test_extra_loops iterations with
     optional parameter-free Shannon-entropy early halting on confident samples.
"""

import math
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from zenith_core.experimental.meta_architecture.meta_neurons import safe_group_norm
from zenith_core.frontier.architectures import (
    PARAM_TIERS,
    _DownsampleBlock,
    calibrate_width_for_tier,
    count_parameters,
)
from zenith_core.frontier.cell_genome import FrontierCell, FrontierCellGenome


class LoopedFrontierStage(nn.Module):
    """
    Weight-tied Recurrent-Depth Stage wrapping ONE shared `FrontierCell` applied K times
    with convex relaxation `alpha_t`, input-anchor injection `beta_t`, and per-step
    time embeddings `e_t`.
    """

    def __init__(
        self,
        channels: int,
        genome: FrontierCellGenome,
        num_loops: int = 3,
        max_loops: int = 8,
        drop_path: float = 0.1,
        bound_scale: float = 4.0,
    ):
        super().__init__()
        self.channels = channels
        self.num_loops = max(int(num_loops), 1)
        self.max_loops = max(int(max_loops), self.num_loops)
        self.bound_scale = float(bound_scale)

        # ONE shared FrontierCell reused across all K loops -> massive param savings!
        # FrontierCell already applies safe_group_norm internally (no duplicate norm needed).
        self.cell = FrontierCell(channels=channels, genome=genome, drop_path=drop_path)

        # Tiny per-step modulation parameters: O(max_loops * C) << O(C^2)
        self.step_embed = nn.Parameter(torch.zeros(self.max_loops, 1, channels, 1, 1))
        # Initialize alpha_t ~ 0.65 (sigmoid(0.6)) and beta_t ~ 0.25 (0.5 * sigmoid(0.0))
        self.alpha_logits = nn.Parameter(torch.full((self.max_loops,), 0.6))
        self.beta_logits = nn.Parameter(torch.zeros(self.max_loops))

        # Sinusoidal phase bias initialization so distinct loop steps start distinguishable
        with torch.no_grad():
            for t in range(self.max_loops):
                for c in range(channels):
                    freq = (t + 1) / (10.0 ** (2.0 * (c // 2) / max(channels, 1)))
                    val = math.sin(freq) if (c % 2 == 0) else math.cos(freq)
                    self.step_embed[t, 0, c, 0, 0] = 0.05 * val

    def step_update(self, h: torch.Tensor, x0: torch.Tensor, step_idx: int) -> torch.Tensor:
        """Single mathematically damped & anchored recurrence step."""
        idx = min(step_idx, self.max_loops - 1)
        alpha = torch.sigmoid(self.alpha_logits[idx])  # strictly in (0, 1)
        beta = 0.5 * torch.sigmoid(self.beta_logits[idx])  # strictly in (0, 0.5)
        if step_idx >= self.num_loops:
            # Extra test-time loops smoothly damp relaxation for guaranteed convergence
            extra = step_idx - self.num_loops + 1
            alpha = alpha * (0.75 ** extra)

        h_in = (1.0 - beta) * h + beta * x0 + self.step_embed[idx]
        # Bounded smooth cell update guarantees Lean-4 L_inf invariant |h_t| <= M
        raw_update = self.cell(h_in)
        bounded_update = self.bound_scale * torch.tanh(raw_update / self.bound_scale)
        return (1.0 - alpha) * h + alpha * bounded_update

    def forward(
        self,
        x0: torch.Tensor,
        loops: Optional[int] = None,
        return_trajectory: bool = False,
    ):
        n_loops = self.num_loops if loops is None else max(int(loops), 1)
        h = x0
        traj: List[torch.Tensor] = []
        for t in range(n_loops):
            h = self.step_update(h, x0, t)
            if return_trajectory:
                traj.append(h)
        return (h, traj) if return_trajectory else h


class ZenithLoopedFrontierNet(nn.Module):
    """
    Zenith Frontier v5 — Multi-Scale Looped Recurrent-Depth Vision Architecture.

    Uses ONLY 3 weight-tied `FrontierCell`s (one per spatial scale 28x28, 14x14, 7x7)
    iterated `(k1, k2, k3)` times, yielding effective depth `k1 + k2 + k3` (e.g. 9-14)
    at a fraction of the parameter cost so channel width can expand dramatically inside
    strict Nano (<=50K), Micro (<=150K), and Tiny (<=300K) caps.

    Supports:
    - Deep Supervision across all Stage-3 reasoning loops during training
    - Test-Time Compute Scaling (`test_extra_loops`) during evaluation
    - Parameter-free normalized Shannon-entropy early halting (`halt_entropy_threshold`)
    """

    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        genome: FrontierCellGenome,
        base_dim: int = 20,
        stage_loops: Sequence[int] = (2, 3, 4),
        test_extra_loops: int = 2,
        halt_entropy_threshold: float = 0.0,
        loop_ensemble_tail: int = 2,
        drop_path_rate: float = 0.1,
        dropout: float = 0.15,
        is_multilabel: bool = False,
    ):
        super().__init__()
        if len(stage_loops) != 3:
            raise ValueError("stage_loops must have length 3 (for 28x28, 14x14, 7x7 stages)")

        self.in_channels = in_channels
        self.num_classes = num_classes
        self.genome = genome
        self.base_dim = base_dim
        self.stage_loops = tuple(max(int(k), 1) for k in stage_loops)
        self.test_extra_loops = max(int(test_extra_loops), 0)
        self.halt_entropy_threshold = float(halt_entropy_threshold)
        self.loop_ensemble_tail = max(int(loop_ensemble_tail), 1)
        self.is_multilabel = bool(is_multilabel)

        # Identical (1x, 2x, 3x) channel progression to ZenithFrontierNet for 100% fair v5 vs v4 ablations
        c1, c2, c3 = base_dim, base_dim * 2, base_dim * 3
        max_k3 = self.stage_loops[2] + self.test_extra_loops + 2

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, c1, kernel_size=3, stride=1, padding=1, bias=False),
            safe_group_norm(c1),
            nn.SiLU(),
        )

        self.stage1 = LoopedFrontierStage(
            c1, genome, num_loops=self.stage_loops[0], max_loops=self.stage_loops[0] + 2,
            drop_path=drop_path_rate * 0.33,
        )
        self.down1 = _DownsampleBlock(c1, c2)

        self.stage2 = LoopedFrontierStage(
            c2, genome, num_loops=self.stage_loops[1], max_loops=self.stage_loops[1] + 2,
            drop_path=drop_path_rate * 0.66,
        )
        self.down2 = _DownsampleBlock(c2, c3)

        self.stage3 = LoopedFrontierStage(
            c3, genome, num_loops=self.stage_loops[2], max_loops=max_k3,
            drop_path=drop_path_rate,
        )

        # Compact multi-loop readout head: learned per-channel Avg/Max gate -> LayerNorm -> Linear
        self.pool_gate_logit = nn.Parameter(torch.zeros(1, c3))
        self.head_norm = nn.LayerNorm(c3)
        self.head_drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.classifier = nn.Linear(c3, num_classes)

    def _readout(self, feat: torch.Tensor) -> torch.Tensor:
        gap = feat.mean(dim=(2, 3))
        gmp = feat.amax(dim=(2, 3))
        gate = torch.sigmoid(self.pool_gate_logit)
        pooled = self.head_drop(self.head_norm((1.0 - gate) * gap + gate * gmp))
        return self.classifier(pooled)

    def _normalized_entropy(self, logits: torch.Tensor) -> torch.Tensor:
        """Parameter-free normalized predictive uncertainty in [0, 1] per sample."""
        if self.is_multilabel:
            p = torch.sigmoid(logits).clamp(1e-6, 1.0 - 1e-6)
            ent = -(p * torch.log(p) + (1.0 - p) * torch.log(1.0 - p))
            return (ent / math.log(2.0)).mean(dim=1)
        probs = F.softmax(logits, dim=1).clamp(min=1e-7)
        ent = -(probs * torch.log(probs)).sum(dim=1)
        denom = math.log(max(self.num_classes, 2))
        return (ent / denom).clamp(0.0, 1.0)

    def forward_with_loops(
        self,
        x: torch.Tensor,
        extra_loops: Optional[int] = None,
    ) -> Tuple[torch.Tensor, List[torch.Tensor], torch.Tensor]:
        """
        Full looped forward pass returning:
        - `final_logits`: `[B, num_classes]` (final or confidence-blended / entropy-halted logits)
        - `loop_logits`: list of `[B, num_classes]` logits at every Stage-3 iteration (for Deep Supervision)
        - `halt_steps`: `[B]` integer tensor recording at which loop each sample crystallized
        """
        h = self.stem(x)
        h = self.stage1(h)
        h = self.down1(h)
        h = self.stage2(h)
        h = self.down2(h)

        add_k = (
            (self.test_extra_loops if not self.training else 0)
            if extra_loops is None
            else max(int(extra_loops), 0)
        )
        total_k3 = self.stage_loops[2] + add_k

        x0 = h
        loop_logits: List[torch.Tensor] = []
        B = x.size(0)
        halt_steps = torch.full((B,), total_k3, dtype=torch.long, device=x.device)
        halted_mask = torch.zeros(B, dtype=torch.bool, device=x.device)
        frozen_logits: Optional[torch.Tensor] = None

        use_early_halt = (not self.training) and (self.halt_entropy_threshold > 0.0)

        for t in range(total_k3):
            h = self.stage3.step_update(h, x0, t)
            logits_t = self._readout(h)
            loop_logits.append(logits_t)

            if use_early_halt and t >= 1:
                u = self._normalized_entropy(logits_t)
                newly_halted = (~halted_mask) & (u <= self.halt_entropy_threshold)
                if frozen_logits is None:
                    frozen_logits = logits_t.clone()
                if newly_halted.any():
                    frozen_logits = torch.where(newly_halted.unsqueeze(1), logits_t, frozen_logits)
                    halt_steps = torch.where(newly_halted, torch.full_like(halt_steps, t + 1), halt_steps)
                    halted_mask = halted_mask | newly_halted
                if halted_mask.all():
                    break

        if use_early_halt and frozen_logits is not None:
            final_logits = torch.where(halted_mask.unsqueeze(1), frozen_logits, loop_logits[-1])
        elif (not self.training) and self.loop_ensemble_tail > 1 and len(loop_logits) >= 2:
            # Inverse-uncertainty confidence-weighted blend over the stabilized tail loops
            tail = loop_logits[-self.loop_ensemble_tail :]
            weights = []
            for lt in tail:
                u = self._normalized_entropy(lt)  # [B] in [0, 1]
                weights.append((1.0 - u + 0.1).unsqueeze(1))  # strictly positive in [0.1, 1.1]
            w_stack = torch.stack(weights, dim=0)  # [T, B, 1]
            w_norm = w_stack / w_stack.sum(dim=0, keepdim=True)
            l_stack = torch.stack(tail, dim=0)  # [T, B, C]
            final_logits = (w_norm * l_stack).sum(dim=0)
        else:
            final_logits = loop_logits[-1]

        return final_logits, loop_logits, halt_steps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        final_logits, _, _ = self.forward_with_loops(x)
        return final_logits

    def effective_depth(self, eval_mode: bool = False) -> int:
        extra = self.test_extra_loops if eval_mode else 0
        return sum(self.stage_loops) + extra


def compute_deep_supervision_loss(
    loop_logits: Sequence[torch.Tensor],
    soft_targets: torch.Tensor,
    loss_fn,
    decay_power: float = 1.0,
) -> torch.Tensor:
    """
    Convex-normalized Deep Supervision loss across all K Stage-3 reasoning loops:
        L_deep = sum_{t=1}^K (w_t * L(logits_t, y)) / sum_{t=1}^K w_t,  w_t = (t / K)^p
    Guarantees every loop contributes gradient pooling while weighting later refined
    passes highest (formally bounded in Lean 4 `deep_supervision_convex_bound`).
    """
    k = len(loop_logits)
    if k == 0:
        raise ValueError("loop_logits cannot be empty")
    if k == 1:
        return loss_fn(loop_logits[0], soft_targets)

    weights = [((t + 1) / float(k)) ** decay_power for t in range(k)]
    w_sum = sum(weights)
    total = None
    for w, logits_t in zip(weights, loop_logits, strict=True):
        term = (w / w_sum) * loss_fn(logits_t, soft_targets)
        total = term if total is None else (total + term)
    return total


def build_looped_frontier_model(
    in_channels: int,
    num_classes: int,
    genome: FrontierCellGenome,
    tier: str = "micro",
    stage_loops: Sequence[int] = (2, 3, 4),
    test_extra_loops: int = 2,
    halt_entropy_threshold: float = 0.0,
    loop_ensemble_tail: int = 2,
    drop_path_rate: float = 0.1,
    dropout: float = 0.15,
    is_multilabel: bool = False,
) -> Tuple[ZenithLoopedFrontierNet, int, int]:
    """
    Builds a `ZenithLoopedFrontierNet` calibrated strictly within `PARAM_TIERS[tier]`.
    Because weights are tied across loops, this yields a noticeably wider channel capacity
    AND higher effective depth inside the EXACT same Nano/Micro/Tiny parameter ceiling!
    """
    if tier not in PARAM_TIERS:
        raise ValueError(f"Unknown tier '{tier}'. Available: {list(PARAM_TIERS.keys())}")
    model, dim, params = calibrate_width_for_tier(
        lambda bd: ZenithLoopedFrontierNet(
            in_channels=in_channels,
            num_classes=num_classes,
            genome=genome,
            base_dim=bd,
            stage_loops=stage_loops,
            test_extra_loops=test_extra_loops,
            halt_entropy_threshold=halt_entropy_threshold,
            loop_ensemble_tail=loop_ensemble_tail,
            drop_path_rate=drop_path_rate,
            dropout=dropout,
            is_multilabel=is_multilabel,
        ),
        tier=tier,
    )
    return model, dim, params


def compare_looped_vs_unrolled_capacity(
    genome: FrontierCellGenome,
    tier: str = "micro",
    in_channels: int = 3,
    num_classes: int = 9,
) -> Dict[str, object]:
    """Diagnostic helper showing exact width & effective-depth gain of Looped v5 vs Unrolled v4."""
    from zenith_core.frontier.architectures import build_frontier_model

    v4_depths = (1, 1, 1) if tier == "nano" else (1, 2, 1) if tier == "micro" else (1, 2, 2)
    v5_loops = (2, 2, 3) if tier == "nano" else (2, 3, 4) if tier == "micro" else (2, 4, 5)

    m4, d4, p4 = build_frontier_model(in_channels, num_classes, genome, tier=tier, stage_depths=v4_depths)
    m5, d5, p5 = build_looped_frontier_model(
        in_channels, num_classes, genome, tier=tier, stage_loops=v5_loops
    )
    return {
        "tier": tier,
        "tier_cap": PARAM_TIERS[tier],
        "v4_unrolled": {
            "base_dim": d4,
            "num_params": count_parameters(m4),
            "effective_depth": sum(v4_depths),
        },
        "v5_looped": {
            "base_dim": d5,
            "num_params": count_parameters(m5),
            "effective_depth_train": m5.effective_depth(eval_mode=False),
            "effective_depth_eval": m5.effective_depth(eval_mode=True),
        },
        "depth_multiplier_eval": round(m5.effective_depth(eval_mode=True) / max(sum(v4_depths), 1), 2),
    }
