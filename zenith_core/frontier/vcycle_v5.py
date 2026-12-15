"""
Zenith v5 V-cycle — top-down feedback across the looped multigrid stages (EXPERIMENTAL)
=====================================================================================
Motivation (measured, see `benchmarks/medmnist_2d/rigor_audit/h10b_*.json`): in the trained
v5 model the Stage-4 loop adds almost nothing (1 loop ~ 4 loops) because every iteration
re-reads the SAME coarse 7x7 input. Nothing new enters the loop, so there is nothing left
to compute.

A V-cycle gives the iteration new information: after one bottom-up pass, the coarse
Stage-4 state is sent back DOWN and modulates the inputs of Stages 1..3 ("what" through a
low-rank channel FiLM, "where" through a single-channel spatial gate upsampled to each
stage). The second pass re-reads the fine 56x56 / 28x28 / 14x14 grids knowing what the
coarse level concluded. All backbone weights are shared between cycles; the feedback path
adds ~2.3K parameters at `base_dim=26`.

Design guarantees (unit-tested in `tests/test_vcycle_v5.py`):
- `cycles=1` is EXACTLY `ZenithMultigridV5Net` (same tensors, bit for bit in eval mode).
- At initialization the feedback is the identity, so `cycles=2` also returns exactly the
  parent's output: a pretrained v5 specialist can be converted without changing a single
  prediction, and fine-tuning can only move away from it if feedback helps the loss.
- The modulation is bounded: `x' = x * (1 + gamma) * (1 + a) + beta` with
  `|gamma|, |a|, |beta| <= max_gain` (default 0.5), hence `|x'| <= 2.25 |x| + 0.5`.

This file claims nothing about accuracy. Whether feedback helps is the question of the
pre-registered experiment in `docs/LOOP_UTILITY_PROTOCOL.md`. It is not covered by the
Lean 4 development.
"""

from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from zenith_core.frontier.multigrid_v5 import ZenithMultigridV5Net

_VALID_STAGES = (1, 2, 3)


class TopDownFeedback(nn.Module):
    """Bounded top-down modulation of a stage input by the coarse Stage-4 state."""

    def __init__(
        self,
        top_channels: int,
        stage_channels: Sequence[int],
        rank: int = 4,
        max_gain: float = 0.5,
    ):
        super().__init__()
        if rank < 1:
            raise ValueError("rank must be >= 1")
        if not 0.0 < max_gain <= 1.0:
            raise ValueError("max_gain must be in (0, 1]")
        self.max_gain = float(max_gain)
        # "what": coarse vector -> low-rank code -> per-channel (gamma, beta) of each stage.
        # LoRA-style init: `reduce` random, `film` zero => identity at init, non-zero gradient.
        self.reduce = nn.Linear(top_channels, rank)
        self.film = nn.ModuleList([nn.Linear(rank, 2 * int(c)) for c in stage_channels])
        for lin in self.film:
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)
        # "where": coarse map -> one spatial gate per stage, switched on by a zero-init gain.
        self.where = nn.ModuleList(
            [nn.Conv2d(top_channels, 1, kernel_size=1) for _ in stage_channels]
        )
        self.where_gain = nn.Parameter(torch.zeros(len(self.film)))

    def forward(self, top_map: torch.Tensor, slot: int, x0: torch.Tensor) -> torch.Tensor:
        """`top_map`: [B, C_top, h, w] coarse state; `x0`: [B, C_s, H, W] input of stage `slot`."""
        code = torch.tanh(self.reduce(top_map.mean(dim=(-2, -1))))
        gb = self.max_gain * torch.tanh(self.film[slot](code))
        gamma, beta = gb.chunk(2, dim=-1)
        gate = torch.tanh(self.where[slot](top_map))
        gate = F.interpolate(gate, size=x0.shape[-2:], mode="bilinear", align_corners=False)
        a = self.max_gain * torch.tanh(self.where_gain[slot]) * gate
        return x0 * (1.0 + gamma[..., None, None]) * (1.0 + a) + beta[..., None, None]


class ZenithVCycleV5Net(ZenithMultigridV5Net):
    """`ZenithMultigridV5Net` run for `cycles` bottom-up passes linked by top-down feedback."""

    def __init__(
        self,
        *args,
        cycles: int = 2,
        feedback_rank: int = 4,
        feedback_stages: Sequence[int] = _VALID_STAGES,
        feedback_max_gain: float = 0.5,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        stages = tuple(sorted({int(s) for s in feedback_stages}))
        if not stages or any(s not in _VALID_STAGES for s in stages):
            raise ValueError("feedback_stages must be a non-empty subset of (1, 2, 3)")
        self.cycles = max(int(cycles), 1)
        self.feedback_stages = stages
        self._slot = {s: i for i, s in enumerate(stages)}
        bb = self.backbone
        channels = {1: bb.stage1.channels, 2: bb.stage2.channels, 3: bb.stage3.channels}
        self.feedback = TopDownFeedback(
            top_channels=bb.feat_dim,
            stage_channels=[channels[s] for s in stages],
            rank=feedback_rank,
            max_gain=feedback_max_gain,
        )

    @classmethod
    def from_specialist(
        cls,
        net: ZenithMultigridV5Net,
        cycles: int = 2,
        feedback_rank: int = 4,
        feedback_stages: Sequence[int] = _VALID_STAGES,
        feedback_max_gain: float = 0.5,
    ) -> "ZenithVCycleV5Net":
        """
        Convert a (pretrained) specialist. The backbone object is SHARED with `net`, not
        copied; the classifier weights are copied. Predictions are unchanged at this point.
        """
        new = cls(
            num_classes=net.num_classes,
            is_multilabel=net.is_multilabel,
            dropout=float(net.drop.p),
            backbone=net.backbone,
            cycles=cycles,
            feedback_rank=feedback_rank,
            feedback_stages=feedback_stages,
            feedback_max_gain=feedback_max_gain,
        )
        new.classifier.load_state_dict(net.classifier.state_dict(), strict=True)
        return new

    def feedback_parameters(self) -> List[nn.Parameter]:
        """Parameters that live outside `backbone` and `classifier`: add them to the optimizer."""
        return list(self.feedback.parameters())

    def _modulate(self, top: Optional[torch.Tensor], stage: int, x0: torch.Tensor) -> torch.Tensor:
        if top is None or stage not in self._slot:
            return x0
        return self.feedback(top, self._slot[stage], x0)

    def _run_cycles(
        self,
        x: torch.Tensor,
        extra_loops: Optional[int],
        cycles: Optional[int],
        keep_every_cycle: bool,
    ) -> List[List[torch.Tensor]]:
        """Returns, per kept cycle, the pooled Stage-4 features of every loop."""
        bb = self.backbone
        n_cycles = max(int(self.cycles if cycles is None else cycles), 1)
        if extra_loops is None:
            extra_loops = 0 if self.training else bb.test_extra_loops
        k_train = bb.stage_loops[3]
        k_final = k_train + max(int(extra_loops), 0)

        stem = bb.stem(x)  # the stem sees only the image: computed once
        top: Optional[torch.Tensor] = None
        kept: List[List[torch.Tensor]] = []
        for c in range(n_cycles):
            last = c == n_cycles - 1
            h = bb.stage1(self._modulate(top, 1, stem), return_trajectory=False)
            h = bb.stage2(self._modulate(top, 2, bb.down12(h)), return_trajectory=False)
            h = bb.stage3(self._modulate(top, 3, bb.down23(h)), return_trajectory=False)
            h = bb.down34(h)
            n4 = k_final if (last or keep_every_cycle) else k_train
            _, traj = bb.stage4(h, loops=n4, return_trajectory=True)
            if last or keep_every_cycle:
                kept.append([bb._pool(f) for f in traj])
            if not last:
                # Feedback always comes from the state after the TRAINED number of loops, so
                # the diagnostic path (`keep_every_cycle`) feeds back exactly what the normal
                # path does.
                top = F.silu(bb.head_norm(traj[k_train - 1]))
        return kept

    def _readout(self, loop_feats: List[torch.Tensor]) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        # Same readout as `ZenithMultigridV5Net.forward_with_loops` (equality is unit-tested).
        loop_logits = [self.classifier(self.drop(f)) for f in loop_feats]
        if not self.training and len(loop_logits) >= 2:
            tail = loop_logits[-2:]
            confs = [torch.clamp(1.0 - self._uncertainty(lg), min=0.05) for lg in tail]
            denom = confs[0] + confs[1]
            final_logits = (
                confs[0].unsqueeze(-1) * tail[0] + confs[1].unsqueeze(-1) * tail[1]
            ) / denom.unsqueeze(-1)
        else:
            final_logits = loop_logits[-1]
        return final_logits, loop_logits

    def forward_with_loops(
        self,
        x: torch.Tensor,
        extra_loops: Optional[int] = None,
        cycles: Optional[int] = None,
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """Same contract as the parent; `loop_logits` are the Stage-4 loops of the LAST cycle."""
        kept = self._run_cycles(x, extra_loops, cycles, keep_every_cycle=False)
        return self._readout(kept[-1])

    def forward_all_cycles(
        self,
        x: torch.Tensor,
        cycles: Optional[int] = None,
        extra_loops: Optional[int] = None,
    ) -> List[torch.Tensor]:
        """Diagnostic: the final logits after cycle 1, 2, ... (the last equals `forward`)."""
        kept = self._run_cycles(x, extra_loops, cycles, keep_every_cycle=True)
        return [self._readout(feats)[0] for feats in kept]
