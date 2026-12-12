"""
Zenith Frontier v5 Multigrid — Resolution-Agnostic Medical Foundation & 224² Assault (<300K params)
====================================================================================================
Unifies Zenith Frontier v4/v5 formally verified mathematical operators into a SINGLE
resolution-continuous, 4-stage Looped Recurrent-Depth architecture (`<= 298,000` params —
**546x smaller than MedViTV2-L's 162.9M params**) operating seamlessly across ALL MedMNIST+
resolutions (`28x28 -> 64x64 -> 128x128 -> 224x224`):

1. `MultigridContinuousStem`:
   - Shared fine-edge extractor + discrete Laplacian high-frequency residual skip
     (`x - avg_pool2d(x, 3, 1, 1)`) so microaneurysms, nodules & cellular nuclei survive
     downsampling (`multigrid_laplacian_hf_bound` in Lean 4).
   - Resolution-adaptive stride projection (`28²->28²`, `64²->32²`, `128²->32²`, `224²->56²`)
     giving an identical hierarchical receptive field (`56->28->14->7` at `224²`) to ConvNeXt /
     Swin / MedViTV2 while preserving 100% shared weights across all 4 resolutions!
   - Bounded FiLM log-scale conditioning `(1 + 0.5*tanh(g(s)))*x + 0.5*tanh(b(s))`
     (`multigrid_film_scale_bound` in Lean 4).

2. 4 Stage-Specialized Looped Recurrent-Depth Frontier Stages (`K_train = (2, 3, 4, 4)` = 13 layers;
   `K_eval = 15` layers with Banach-contractive extra test-time loops):
   - Stage 1 (56², c1, K=2): D4 Equivariant + AnisotropicPDE + Padé
   - Stage 2 (28², c2, K=3): Clifford Cl(2,0) Rotor + Tropical Morphology + Padé
   - Stage 3 (14², c3, K=4): Parallel O(log L) SelectiveScan2D (global FOV) + Kuramoto S¹ + Clifford
   - Stage 4 ( 7², c4, K=4): SelectiveScan2D + FastWeightDelta (test-time memory) + Kuramoto + Padé
     with Deep Supervision across every loop and inverse-entropy confidence tail blending.

3. `ZenithMedFoundV5`:
   - Phase 1 Multi-Dataset Medical Foundation wrapper: trains ONE shared `<290K` backbone
     across 100% of the official `train` splits of all 12 MedMNIST+ datasets (~518,000 clinical
     images, ZERO `val`/`test` leakage!) with 12 lightweight dataset heads across progressive
     resolutions `28 -> 64 -> 128 -> 224`.
   - Phase 2 `export_specialist(dataset_name)`: spawns a `<300K`-param single-dataset specialist
     carrying the pretrained foundation weights for high-res `224x224` fine-tuning & multi-scale TTA.
"""

import math
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from zenith_core.experimental.meta_architecture.meta_neurons import safe_group_norm
from zenith_core.frontier.architectures import _DownsampleBlock, count_parameters
from zenith_core.frontier.cell_genome import DAGNodeSpec, FrontierCellGenome
from zenith_core.frontier.looped_v5 import LoopedFrontierStage


def build_multigrid_stage_genomes() -> Tuple[
    FrontierCellGenome, FrontierCellGenome, FrontierCellGenome, FrontierCellGenome
]:
    """
    Four stage-specialized Frontier Cell genomes optimized for 224x224 medical imaging:
    - Stage 1 (56x56): D4 rotational symmetry + edge-preserving Anisotropic PDE + Padé
    - Stage 2 (28x28): Clifford Cl(2,0) geometric rotor + Tropical illumination-invariant morph + Padé
    - Stage 3 (14x14): Parallel O(log L) SelectiveScan2D (global receptive field) + Kuramoto sync
    - Stage 4 ( 7x7 ): SelectiveScan2D + FastWeightDelta associative memory + Kuramoto + Padé
    """
    g1 = FrontierCellGenome(
        nodes=[
            DAGNodeSpec("d4_equivariant", (0,), "add"),
            DAGNodeSpec("anisotropic_pde", (1,), "add"),
            DAGNodeSpec("pade_rational", (0, 2), "gated_mix"),
        ],
        out_nodes=(2, 3),
    )
    g2 = FrontierCellGenome(
        nodes=[
            DAGNodeSpec("dwconv3", (0,), "add"),
            DAGNodeSpec("clifford_rotor", (1,), "add"),
            DAGNodeSpec("tropical_morph", (0, 2), "add"),
            DAGNodeSpec("pade_rational", (2, 3), "gated_mix"),
        ],
        out_nodes=(3, 4),
    )
    g3 = FrontierCellGenome(
        nodes=[
            DAGNodeSpec("selective_scan_2d", (0,), "add"),
            DAGNodeSpec("kuramoto_sync", (1,), "add"),
            DAGNodeSpec("clifford_rotor", (0, 2), "gated_mix"),
        ],
        out_nodes=(2, 3),
    )
    g4 = FrontierCellGenome(
        nodes=[
            DAGNodeSpec("selective_scan_2d", (0,), "add"),
            DAGNodeSpec("fast_weight_delta", (1,), "add"),
            DAGNodeSpec("kuramoto_sync", (0, 2), "gated_mix"),
            DAGNodeSpec("pade_rational", (2, 3), "add"),
        ],
        out_nodes=(3, 4),
    )
    return g1, g2, g3, g4


class MultigridContinuousStem(nn.Module):
    """
    Resolution-Continuous Multigrid Stem supporting 28x28, 64x64, 128x128, and 224x224
    with 100% shared downstream weights, a discrete Laplacian high-frequency lesion skip,
    and Lean-4-bounded FiLM continuous scale conditioning.
    """

    def __init__(self, in_channels: int, out_channels: int, stem_mid: int = 24):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stem_mid = stem_mid

        # Fine pixel-level edge extractor (runs at native input grid)
        self.conv_fine = nn.Conv2d(in_channels, stem_mid, kernel_size=3, padding=1, bias=False)
        # Discrete Laplacian high-frequency residual skip: preserves tiny microaneurysms/calcifications
        self.hf_proj = nn.Conv2d(in_channels, stem_mid, kernel_size=1, bias=False)
        self.hf_scale = nn.Parameter(torch.full((1, stem_mid, 1, 1), 0.25))
        self.norm_fine = safe_group_norm(stem_mid)

        # Resolution-adaptive anti-aliased downsamplers
        self.proj_native = nn.Sequential(
            nn.Conv2d(stem_mid, out_channels, kernel_size=1, bias=False),
            safe_group_norm(out_channels),
        )
        self.down_a = nn.Sequential(
            nn.Conv2d(stem_mid, stem_mid, kernel_size=3, stride=2, padding=1, groups=stem_mid, bias=False),
            nn.Conv2d(stem_mid, out_channels, kernel_size=1, bias=False),
            safe_group_norm(out_channels),
            nn.SiLU(inplace=True),
        )
        self.down_b = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=2, padding=1, groups=out_channels, bias=False),
            nn.Conv2d(out_channels, out_channels, kernel_size=1, bias=False),
            safe_group_norm(out_channels),
        )

        # Continuous log-resolution FiLM conditioning (strictly bounded by 0.5 * tanh)
        self.scale_mlp = nn.Sequential(
            nn.Linear(2, 16),
            nn.SiLU(inplace=True),
            nn.Linear(16, 2 * out_channels),
        )
        nn.init.zeros_(self.scale_mlp[-1].weight)
        nn.init.zeros_(self.scale_mlp[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        H = x.shape[-2]
        # High-frequency discrete Laplacian residual (2-Lipschitz bounded)
        x_smooth = F.avg_pool2d(x, kernel_size=3, stride=1, padding=1)
        x_hf = x - x_smooth
        h = F.silu(self.norm_fine(self.conv_fine(x) + self.hf_scale * self.hf_proj(x_hf)))

        if H <= 36:
            # 28x28 -> 28x28
            out = self.proj_native(h)
        elif H <= 80:
            # 64x64 -> 32x32
            out = self.down_a(h)
        else:
            # 128x128 -> 32x32 ; 224x224 -> 56x56
            out = self.down_b(self.down_a(h))

        # Bounded FiLM conditioning on continuous log-resolution s = log2(H/28)/3
        s_val = math.log2(max(float(H), 14.0) / 28.0) / 3.0
        s_vec = x.new_tensor([s_val, s_val * s_val]).unsqueeze(0)
        gb = 0.5 * torch.tanh(self.scale_mlp(s_vec))  # strictly in (-0.5, 0.5)
        gamma, beta = gb.chunk(2, dim=-1)
        gamma = gamma.view(1, self.out_channels, 1, 1)
        beta = beta.view(1, self.out_channels, 1, 1)
        return (1.0 + gamma) * out + beta


class ZenithMultigridV5Backbone(nn.Module):
    """
    4-Stage Resolution-Agnostic Looped Recurrent-Depth Frontier Backbone.
    Produces both final pooled feature vectors and per-loop Stage 4 features for Deep Supervision.
    """

    def __init__(
        self,
        in_channels: int = 3,
        base_dim: int = 28,
        stage_loops: Tuple[int, int, int, int] = (2, 3, 4, 4),
        test_extra_loops: int = 2,
        drop_path_rate: float = 0.10,
        bound_scale: float = 4.0,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.base_dim = base_dim
        self.stage_loops = tuple(max(int(k), 1) for k in stage_loops)
        self.test_extra_loops = max(int(test_extra_loops), 0)

        c1 = base_dim
        c2 = base_dim * 2
        c3 = base_dim * 3
        c4 = base_dim * 4
        self.feat_dim = c4

        g1, g2, g3, g4 = build_multigrid_stage_genomes()
        self.stem = MultigridContinuousStem(in_channels, c1, stem_mid=max(base_dim, 24))

        self.stage1 = LoopedFrontierStage(
            c1, g1, num_loops=self.stage_loops[0], max_loops=self.stage_loops[0] + 4,
            drop_path=drop_path_rate * 0.25, bound_scale=bound_scale,
        )
        self.down12 = _DownsampleBlock(c1, c2)

        self.stage2 = LoopedFrontierStage(
            c2, g2, num_loops=self.stage_loops[1], max_loops=self.stage_loops[1] + 4,
            drop_path=drop_path_rate * 0.50, bound_scale=bound_scale,
        )
        self.down23 = _DownsampleBlock(c2, c3)

        self.stage3 = LoopedFrontierStage(
            c3, g3, num_loops=self.stage_loops[2], max_loops=self.stage_loops[2] + 4,
            drop_path=drop_path_rate * 0.75, bound_scale=bound_scale,
        )
        self.down34 = _DownsampleBlock(c3, c4)

        self.stage4 = LoopedFrontierStage(
            c4, g4, num_loops=self.stage_loops[3],
            max_loops=self.stage_loops[3] + self.test_extra_loops + 4,
            drop_path=drop_path_rate, bound_scale=bound_scale,
        )

        # Compact Avg/Max gate pooling head (exact same param efficiency as v5 28x28)
        self.head_norm = safe_group_norm(c4)
        self.pool_gate = nn.Parameter(torch.full((1, c4), 0.25))

    def effective_depth(self, eval_mode: bool = False) -> int:
        extra = self.test_extra_loops if eval_mode else 0
        return sum(self.stage_loops) + extra

    def _pool(self, feat: torch.Tensor) -> torch.Tensor:
        fn = F.silu(self.head_norm(feat))
        gap = fn.mean(dim=(-2, -1))
        gmp = fn.amax(dim=(-2, -1))
        w = torch.sigmoid(self.pool_gate)
        return (1.0 - w) * gap + w * gmp

    def forward_features_with_loops(
        self,
        x: torch.Tensor,
        extra_loops: Optional[int] = None,
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """Returns `(final_pooled [B, c4], loop_pooled_list)` across Stage 4 loops."""
        h = self.stem(x)
        h = self.stage1(h, return_trajectory=False)
        h = self.down12(h)
        h = self.stage2(h, return_trajectory=False)
        h = self.down23(h)
        h = self.stage3(h, return_trajectory=False)
        h = self.down34(h)

        if extra_loops is None:
            extra_loops = 0 if self.training else self.test_extra_loops
        n_loops4 = self.stage_loops[3] + max(int(extra_loops), 0)
        _, traj = self.stage4(h, loops=n_loops4, return_trajectory=True)
        loop_feats = [self._pool(f) for f in traj]
        return loop_feats[-1], loop_feats


class ZenithMultigridV5Net(nn.Module):
    """Single-dataset Zenith Frontier v5 Multigrid classifier (`<= 300K` params)."""

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 2,
        base_dim: int = 28,
        stage_loops: Tuple[int, int, int, int] = (2, 3, 4, 4),
        test_extra_loops: int = 2,
        drop_path_rate: float = 0.10,
        dropout: float = 0.15,
        is_multilabel: bool = False,
        backbone: Optional[ZenithMultigridV5Backbone] = None,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.is_multilabel = is_multilabel
        self.backbone = (
            backbone
            if backbone is not None
            else ZenithMultigridV5Backbone(
                in_channels=in_channels,
                base_dim=base_dim,
                stage_loops=stage_loops,
                test_extra_loops=test_extra_loops,
                drop_path_rate=drop_path_rate,
            )
        )
        self.drop = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.backbone.feat_dim, num_classes)

    def effective_depth(self, eval_mode: bool = False) -> int:
        return self.backbone.effective_depth(eval_mode=eval_mode)

    def _uncertainty(self, logits: torch.Tensor) -> torch.Tensor:
        if self.is_multilabel:
            p = torch.sigmoid(logits.float()).clamp(1e-6, 1.0 - 1e-6)
            ent = -(p * torch.log(p) + (1.0 - p) * torch.log(1.0 - p)) / math.log(2.0)
            return ent.mean(dim=-1)
        probs = F.softmax(logits.float(), dim=-1).clamp(min=1e-7)
        return -(probs * torch.log(probs)).sum(dim=-1) / math.log(max(self.num_classes, 2))

    def forward_with_loops(
        self,
        x: torch.Tensor,
        extra_loops: Optional[int] = None,
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        _, loop_feats = self.backbone.forward_features_with_loops(x, extra_loops=extra_loops)
        loop_logits = [self.classifier(self.drop(f)) for f in loop_feats]
        if not self.training and len(loop_logits) >= 2:
            # Parameter-free inverse-entropy tail blending across the last 2 convergent loops
            tail = loop_logits[-2:]
            confs = [torch.clamp(1.0 - self._uncertainty(lg), min=0.05) for lg in tail]
            denom = confs[0] + confs[1]
            final_logits = (confs[0].unsqueeze(-1) * tail[0] + confs[1].unsqueeze(-1) * tail[1]) / denom.unsqueeze(-1)
        else:
            final_logits = loop_logits[-1]
        return final_logits, loop_logits

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits, _ = self.forward_with_loops(x)
        return logits


class ZenithMedFoundV5(nn.Module):
    """
    Phase 1 Unified Multi-Dataset Medical Foundation Model (`Zenith-MedFound-v5`):
    ONE shared `<290K` `ZenithMultigridV5Backbone` trained jointly across 100% of the
    official `train` splits of all 12 MedMNIST+ datasets across resolutions 28->64->128->224,
    with 12 lightweight dataset-specific heads (zero `val`/`test` leakage!).
    """

    def __init__(
        self,
        dataset_specs: Dict[str, Tuple[int, bool]],
        base_dim: int = 28,
        stage_loops: Tuple[int, int, int, int] = (2, 3, 4, 4),
        test_extra_loops: int = 2,
        drop_path_rate: float = 0.10,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.dataset_specs = dict(dataset_specs)
        self.backbone = ZenithMultigridV5Backbone(
            in_channels=3,
            base_dim=base_dim,
            stage_loops=stage_loops,
            test_extra_loops=test_extra_loops,
            drop_path_rate=drop_path_rate,
        )
        self.drop = nn.Dropout(dropout)
        self.heads = nn.ModuleDict(
            {
                ds: nn.Linear(self.backbone.feat_dim, n_cls)
                for ds, (n_cls, _) in self.dataset_specs.items()
            }
        )

    def forward_dataset(
        self,
        x: torch.Tensor,
        dataset_name: str,
        extra_loops: Optional[int] = None,
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        _, loop_feats = self.backbone.forward_features_with_loops(x, extra_loops=extra_loops)
        head = self.heads[dataset_name]
        loop_logits = [head(self.drop(f)) for f in loop_feats]
        return loop_logits[-1], loop_logits

    def export_specialist(
        self,
        dataset_name: str,
        drop_path_rate: float = 0.12,
        dropout: float = 0.15,
    ) -> ZenithMultigridV5Net:
        """Clone pretrained shared backbone + dataset head into a standalone `<300K` specialist."""
        n_cls, is_ml = self.dataset_specs[dataset_name]
        specialist = ZenithMultigridV5Net(
            in_channels=3,
            num_classes=n_cls,
            base_dim=self.backbone.base_dim,
            stage_loops=self.backbone.stage_loops,
            test_extra_loops=self.backbone.test_extra_loops,
            drop_path_rate=drop_path_rate,
            dropout=dropout,
            is_multilabel=is_ml,
        )
        specialist.backbone.load_state_dict(self.backbone.state_dict(), strict=True)
        specialist.classifier.load_state_dict(self.heads[dataset_name].state_dict(), strict=True)
        return specialist


class _ConvNeXtBlock2D(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dw = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = safe_group_norm(dim)
        self.pw1 = nn.Conv2d(dim, dim * 3, kernel_size=1)
        self.pw2 = nn.Conv2d(dim * 3, dim, kernel_size=1)
        self.gamma = nn.Parameter(torch.full((1, dim, 1, 1), 1e-2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.pw2(F.gelu(self.pw1(self.norm(self.dw(x)))))
        return x + self.gamma * h


class ConvNeXtMultigridBackbone(nn.Module):
    """Resolution-continuous ConvNeXt backbone using the exact same `MultigridContinuousStem`."""

    def __init__(self, in_channels: int = 3, base_dim: int = 22):
        super().__init__()
        self.in_channels = in_channels
        self.base_dim = base_dim
        c1, c2, c3, c4 = base_dim, base_dim * 2, base_dim * 3, base_dim * 4
        self.feat_dim = c4
        self.stem = MultigridContinuousStem(in_channels, c1, stem_mid=max(base_dim, 24))
        self.s1 = nn.Sequential(_ConvNeXtBlock2D(c1), _ConvNeXtBlock2D(c1))
        self.d12 = _DownsampleBlock(c1, c2)
        self.s2 = nn.Sequential(_ConvNeXtBlock2D(c2), _ConvNeXtBlock2D(c2))
        self.d23 = _DownsampleBlock(c2, c3)
        self.s3 = nn.Sequential(_ConvNeXtBlock2D(c3), _ConvNeXtBlock2D(c3))
        self.d34 = _DownsampleBlock(c3, c4)
        self.s4 = nn.Sequential(_ConvNeXtBlock2D(c4), _ConvNeXtBlock2D(c4))
        self.norm = safe_group_norm(c4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.s1(self.stem(x))
        h = self.s2(self.d12(h))
        h = self.s3(self.d23(h))
        h = self.s4(self.d34(h))
        return F.silu(self.norm(h)).mean(dim=(-2, -1))


class ConvNeXtMultigridBaseline(nn.Module):
    """Strictly matched-parameter `<= 301K` modern ConvNeXt baseline at `224x224` (scratch OR MedFound pretrained)."""

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 2,
        base_dim: int = 22,
        dropout: float = 0.15,
        backbone: Optional[ConvNeXtMultigridBackbone] = None,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.backbone = backbone if backbone is not None else ConvNeXtMultigridBackbone(in_channels, base_dim)
        self.drop = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.backbone.feat_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.drop(self.backbone(x)))


class ConvNeXtMedFound(nn.Module):
    """
    Peer-Review Matched-Pretraining Ablation (`ConvNeXt-MedFound-300K`):
    Trains the exact `~300K` ConvNeXtMultigridBackbone under the IDENTICAL 12-dataset,
    4-resolution (`28->64->128->224`) MedFound protocol as `ZenithMedFoundV5` so reviewers
    can isolate Frontier v5 architectural gains from multi-dataset pretraining gains.
    """

    def __init__(
        self,
        dataset_specs: Dict[str, Tuple[int, bool]],
        base_dim: int = 22,
        dropout: float = 0.10,
    ):
        super().__init__()
        self.dataset_specs = dict(dataset_specs)
        self.backbone = ConvNeXtMultigridBackbone(in_channels=3, base_dim=base_dim)
        self.drop = nn.Dropout(dropout)
        self.heads = nn.ModuleDict(
            {ds: nn.Linear(self.backbone.feat_dim, n_cls) for ds, (n_cls, _) in self.dataset_specs.items()}
        )

    def forward_dataset(
        self,
        x: torch.Tensor,
        dataset_name: str,
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        feat = self.backbone(x)
        logits = self.heads[dataset_name](self.drop(feat))
        return logits, [logits]


def calibrate_multigrid_base_dim(
    max_params: int = 298_000,
    num_classes: int = 14,
    stage_loops: Tuple[int, int, int, int] = (2, 3, 4, 4),
    test_extra_loops: int = 2,
    candidates: Sequence[int] = (16, 18, 20, 22, 24, 26, 28, 30, 32, 36, 40, 44, 48, 52, 54, 56, 60, 64),
) -> Tuple[int, int]:
    """Select the widest `base_dim` keeping a single-dataset specialist strictly <= `max_params`."""
    best_dim, best_p = candidates[0], 0
    for d in candidates:
        m = ZenithMultigridV5Net(
            in_channels=3, num_classes=num_classes, base_dim=d,
            stage_loops=stage_loops, test_extra_loops=test_extra_loops,
        )
        p = count_parameters(m)
        if p <= max_params:
            best_dim, best_p = d, p
        else:
            break
    return best_dim, best_p


def calibrate_convnext_base_dim(
    max_params: int = 301_500,
    num_classes: int = 14,
    candidates: Sequence[int] = (16, 18, 20, 22, 24, 26, 28, 30, 32, 36, 40, 44, 48, 52),
) -> Tuple[int, int]:
    """Select the widest `base_dim` keeping `ConvNeXtMultigridBaseline` <= `max_params`."""
    best_dim, best_p = candidates[0], 0
    for d in candidates:
        m = ConvNeXtMultigridBaseline(in_channels=3, num_classes=num_classes, base_dim=d)
        p = count_parameters(m)
        if p <= max_params:
            best_dim, best_p = d, p
        else:
            break
    return best_dim, best_p
