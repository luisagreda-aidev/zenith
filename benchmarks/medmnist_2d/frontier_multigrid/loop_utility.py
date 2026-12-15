"""
Loop-utility experiment helpers (see `docs/LOOP_UTILITY_PROTOCOL.md`).

`loop_supervision_loss` selects how the Stage-4 loop is supervised during fine-tuning:
- "deep": the current rule, unchanged (`deep_supervision_soft_loss`, weights t / K).
- "last": only the last loop is supervised. Tests whether supervising every loop is what
  makes loop 1 sufficient and the later loops idle.
"""

from typing import List, Optional

import torch

from benchmarks.medmnist_2d.frontier_multigrid.pretrain_medfound import deep_supervision_soft_loss

LOOP_LOSS_MODES = ("deep", "last")


def loop_supervision_loss(
    loop_logits: List[torch.Tensor],
    soft_targets: torch.Tensor,
    is_multilabel: bool,
    pos_weight: Optional[torch.Tensor] = None,
    mode: str = "deep",
) -> torch.Tensor:
    if mode not in LOOP_LOSS_MODES:
        raise ValueError(f"mode must be one of {LOOP_LOSS_MODES}, got {mode!r}")
    if not loop_logits:
        raise ValueError("loop_logits is empty")
    chosen = loop_logits if mode == "deep" else loop_logits[-1:]
    return deep_supervision_soft_loss(
        chosen, soft_targets, is_multilabel=is_multilabel, pos_weight=pos_weight
    )
