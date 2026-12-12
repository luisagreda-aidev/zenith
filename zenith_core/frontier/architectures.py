"""
Zenith Frontier v3 — Ultra-Small Backbones & Matched-Param Ablation Baselines
=============================================================================
Three strict parameter leagues compared against official MedMNIST2D ResNet-50 (25.56M):
- `nano`:  <=  50,000 params (> 510x smaller than ResNet-50)
- `micro`: <= 150,000 params (> 170x smaller than ResNet-50)
- `tiny`:  <= 300,000 params (>  85x smaller than ResNet-50)

Includes 3 strong modern matched-parameter baselines for the Anti-Self-Deception Ablation Gate:
- `ConvNeXtMicro`: DWConv5x5 + GroupNorm + Inverted MLP + GELU + LayerScale
- `MBConvSE`:      EfficientNet/MobileNetV3 Inverted Residual + Squeeze-and-Excitation + SiLU
- `StarNetMicro`:  Star-Operation Multiplicative ConvNet
"""

from typing import Callable, Dict, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from zenith_core.experimental.meta_architecture.meta_neurons import safe_group_norm
from zenith_core.frontier.cell_genome import DropPath, FrontierCell, FrontierCellGenome

RESNET50_PARAMS = 25_557_032

PARAM_TIERS: Dict[str, int] = {
    "nano": 50_000,
    "micro": 150_000,
    "tiny": 300_000,
}


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


@torch.no_grad()
def estimate_macs(model: nn.Module, input_shape: Tuple[int, int, int, int] = (1, 3, 28, 28)) -> int:
    """Exact hook-based MAC counter for Conv2d and Linear layers (zero extra dependencies)."""
    total_macs = 0
    handles = []

    def conv_hook(mod: nn.Conv2d, _inp, out: torch.Tensor):
        nonlocal total_macs
        b, c_out, h_out, w_out = out.shape
        k_h, k_w = mod.kernel_size
        macs_per_out = (mod.in_channels // mod.groups) * k_h * k_w
        total_macs += int(b * c_out * h_out * w_out * macs_per_out)

    def linear_hook(mod: nn.Linear, _inp, out: torch.Tensor):
        nonlocal total_macs
        total_macs += int(out.numel() * mod.in_features)

    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            handles.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, nn.Linear):
            handles.append(m.register_forward_hook(linear_hook))

    was_training = model.training
    model.eval()
    try:
        device = next(model.parameters()).device
        dtype = next(model.parameters()).dtype
        dummy = torch.zeros(*input_shape, device=device, dtype=dtype)
        model(dummy)
    finally:
        for h in handles:
            h.remove()
        model.train(was_training)

    return total_macs


# ============================================================================
# SHARED 28x28-PRESERVING ULTRA-COMPACT BACKBONE SKELETON
# ============================================================================


class _DownsampleBlock(nn.Module):
    """Smooth stride-2 spatial downsampling preserving residual gradient flow."""

    def __init__(self, in_c: int, out_c: int):
        super().__init__()
        self.conv = nn.Conv2d(in_c, out_c, kernel_size=3, stride=2, padding=1, bias=False)
        self.norm = safe_group_norm(out_c)
        self.skip = nn.Sequential(
            nn.AvgPool2d(kernel_size=2, stride=2, ceil_mode=True),
            nn.Conv2d(in_c, out_c, kernel_size=1, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.silu(self.norm(self.conv(x)) + self.skip(x))


class _UltraSmallBackbone(nn.Module):
    """
    Identical 3-stage skeleton (`28x28 -> 14x14 -> 7x7`) shared by BOTH discovered
    `FrontierCell` models AND all ablation baselines (`ConvNeXtMicro`, `MBConvSE`, `StarNetMicro`),
    ensuring 100% controlled scientific ablations where ONLY the computational block varies.
    """

    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        base_dim: int,
        block_factory: Callable[[int, float], nn.Module],
        stage_depths: Sequence[int] = (1, 2, 2),
        drop_path_rate: float = 0.1,
        dropout: float = 0.15,
    ):
        super().__init__()
        c1 = base_dim
        c2 = base_dim * 2
        c3 = base_dim * 3

        # Stride-1 stem preserves full 28x28 medical detail (never crushes with 7x7 stride-2)
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, c1, kernel_size=3, stride=1, padding=1, bias=False),
            safe_group_norm(c1),
            nn.SiLU(),
        )

        total_blocks = sum(stage_depths)
        dp_rates = [
            drop_path_rate * (i / max(total_blocks - 1, 1)) for i in range(total_blocks)
        ]
        cursor = 0

        self.stage1 = nn.Sequential(*[block_factory(c1, dp_rates[cursor + i]) for i in range(stage_depths[0])])
        cursor += stage_depths[0]

        self.down1 = _DownsampleBlock(c1, c2)
        self.stage2 = nn.Sequential(*[block_factory(c2, dp_rates[cursor + i]) for i in range(stage_depths[1])])
        cursor += stage_depths[1]

        self.down2 = _DownsampleBlock(c2, c3)
        self.stage3 = nn.Sequential(*[block_factory(c3, dp_rates[cursor + i]) for i in range(stage_depths[2])])

        # Dual-statistics head (Global Avg + Global Max) captures both global texture & focal lesions
        self.head_norm = nn.LayerNorm(c3 * 2)
        self.head_drop = nn.Dropout(dropout)
        self.classifier = nn.Linear(c3 * 2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        h = self.stage1(h)
        h = self.stage2(self.down1(h))
        h = self.stage3(self.down2(h))

        avg_pool = h.mean(dim=(2, 3))
        max_pool = h.amax(dim=(2, 3))
        feat = self.head_drop(self.head_norm(torch.cat([avg_pool, max_pool], dim=1)))
        return self.classifier(feat)


# ============================================================================
# ZENITH FRONTIER NET (USING ANY DISCOVERED DAG CELL)
# ============================================================================


class ZenithFrontierNet(_UltraSmallBackbone):
    """Ultra-small MedMNIST2D network built from a discovered `FrontierCellGenome`."""

    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        genome: FrontierCellGenome,
        base_dim: int = 16,
        stage_depths: Sequence[int] = (1, 1, 1),
        drop_path_rate: float = 0.1,
        dropout: float = 0.15,
    ):
        self.genome = genome
        super().__init__(
            in_channels=in_channels,
            num_classes=num_classes,
            base_dim=base_dim,
            block_factory=lambda c, dp: FrontierCell(genome, channels=c, drop_path=dp),
            stage_depths=stage_depths,
            drop_path_rate=drop_path_rate,
            dropout=dropout,
        )


# ============================================================================
# STRONG MODERN ABLATION BASELINES (FOR FAIR MATCHED-PARAM COMPARISON)
# ============================================================================


class _ConvNeXtBlock(nn.Module):
    def __init__(self, channels: int, drop_path: float = 0.0, expand: int = 3):
        super().__init__()
        mid = channels * expand
        self.dw = nn.Conv2d(channels, channels, kernel_size=5, padding=2, groups=channels, bias=False)
        self.norm = safe_group_norm(channels)
        self.pw1 = nn.Conv2d(channels, mid, kernel_size=1)
        self.pw2 = nn.Conv2d(mid, channels, kernel_size=1)
        self.gamma = nn.Parameter(torch.full((1, channels, 1, 1), 0.1))
        self.dp = DropPath(drop_path)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.pw2(F.gelu(self.pw1(self.norm(self.dw(x)))))
        return x + self.dp(self.gamma * h)


class _MBConvSEBlock(nn.Module):
    def __init__(self, channels: int, drop_path: float = 0.0, expand: int = 3):
        super().__init__()
        mid = channels * expand
        se_mid = max(channels // 4, 4)
        self.expand_conv = nn.Sequential(
            nn.Conv2d(channels, mid, kernel_size=1, bias=False),
            safe_group_norm(mid),
            nn.SiLU(),
        )
        self.dw = nn.Sequential(
            nn.Conv2d(mid, mid, kernel_size=3, padding=1, groups=mid, bias=False),
            safe_group_norm(mid),
            nn.SiLU(),
        )
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(mid, se_mid, kernel_size=1),
            nn.SiLU(),
            nn.Conv2d(se_mid, mid, kernel_size=1),
            nn.Sigmoid(),
        )
        self.proj = nn.Sequential(
            nn.Conv2d(mid, channels, kernel_size=1, bias=False),
            safe_group_norm(channels),
        )
        self.dp = DropPath(drop_path)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.dw(self.expand_conv(x))
        h = self.proj(h * self.se(h))
        return x + self.dp(h)


class _StarNetBlock(nn.Module):
    def __init__(self, channels: int, drop_path: float = 0.0, expand: int = 2):
        super().__init__()
        mid = channels * expand
        self.dw1 = nn.Conv2d(channels, channels, kernel_size=5, padding=2, groups=channels, bias=False)
        self.norm = safe_group_norm(channels)
        self.f1 = nn.Conv2d(channels, mid, kernel_size=1)
        self.f2 = nn.Conv2d(channels, mid, kernel_size=1)
        self.proj = nn.Conv2d(mid, channels, kernel_size=1)
        self.dw2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False)
        self.dp = DropPath(drop_path)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(self.dw1(x))
        h = self.dw2(self.proj(F.relu6(self.f1(h)) * self.f2(h)))
        return x + self.dp(h)


class ConvNeXtMicroBaseline(_UltraSmallBackbone):
    def __init__(self, in_channels: int, num_classes: int, base_dim: int = 16, stage_depths=(1, 2, 2), drop_path_rate=0.1, dropout=0.15):
        super().__init__(
            in_channels, num_classes, base_dim,
            block_factory=lambda c, dp: _ConvNeXtBlock(c, drop_path=dp),
            stage_depths=stage_depths, drop_path_rate=drop_path_rate, dropout=dropout,
        )


class MBConvSEBaseline(_UltraSmallBackbone):
    def __init__(self, in_channels: int, num_classes: int, base_dim: int = 16, stage_depths=(1, 2, 2), drop_path_rate=0.1, dropout=0.15):
        super().__init__(
            in_channels, num_classes, base_dim,
            block_factory=lambda c, dp: _MBConvSEBlock(c, drop_path=dp),
            stage_depths=stage_depths, drop_path_rate=drop_path_rate, dropout=dropout,
        )


class StarNetMicroBaseline(_UltraSmallBackbone):
    def __init__(self, in_channels: int, num_classes: int, base_dim: int = 16, stage_depths=(1, 2, 2), drop_path_rate=0.1, dropout=0.15):
        super().__init__(
            in_channels, num_classes, base_dim,
            block_factory=lambda c, dp: _StarNetBlock(c, drop_path=dp),
            stage_depths=stage_depths, drop_path_rate=drop_path_rate, dropout=dropout,
        )


# ============================================================================
# EXACT PARAMETER TIER CALIBRATION (FAIR BUDGET MATCHING)
# ============================================================================


def calibrate_width_for_tier(
    model_builder: Callable[[int], nn.Module],
    tier: str = "micro",
    min_dim: int = 4,
    max_dim: int = 96,
    step: int = 2,
) -> Tuple[nn.Module, int, int]:
    """
    Finds the largest even `base_dim` such that `count_parameters(model) <= PARAM_TIERS[tier]`.
    Returns `(model, chosen_base_dim, num_params)`.
    """
    if tier not in PARAM_TIERS:
        raise ValueError(f"Unknown tier '{tier}'. Available: {list(PARAM_TIERS.keys())}")
    cap = PARAM_TIERS[tier]

    candidates = list(range(min_dim, max_dim + 1, step))
    lo, hi = 0, len(candidates) - 1
    best_model = None
    best_dim = min_dim
    best_params = 0

    while lo <= hi:
        mid = (lo + hi) // 2
        dim = candidates[mid]
        m = model_builder(dim)
        p = count_parameters(m)
        if p <= cap:
            best_model = m
            best_dim = dim
            best_params = p
            lo = mid + 1
        else:
            hi = mid - 1

    if best_model is None:
        best_model = model_builder(min_dim)
        best_dim = min_dim
        best_params = count_parameters(best_model)

    return best_model, best_dim, best_params


def build_frontier_model(
    in_channels: int,
    num_classes: int,
    genome: FrontierCellGenome,
    tier: str = "micro",
    stage_depths: Sequence[int] = (1, 1, 1),
    drop_path_rate: float = 0.1,
    dropout: float = 0.15,
) -> Tuple[ZenithFrontierNet, int, int]:
    """Builds a `ZenithFrontierNet` calibrated strictly within `PARAM_TIERS[tier]`."""
    model, dim, params = calibrate_width_for_tier(
        lambda bd: ZenithFrontierNet(
            in_channels=in_channels,
            num_classes=num_classes,
            genome=genome,
            base_dim=bd,
            stage_depths=stage_depths,
            drop_path_rate=drop_path_rate,
            dropout=dropout,
        ),
        tier=tier,
    )
    return model, dim, params


def build_baseline_model(
    baseline_name: str,
    in_channels: int,
    num_classes: int,
    tier: str = "micro",
    stage_depths: Sequence[int] = (1, 2, 2),
    drop_path_rate: float = 0.1,
    dropout: float = 0.15,
) -> Tuple[nn.Module, int, int]:
    """Builds a matched-parameter modern baseline strictly within `PARAM_TIERS[tier]`."""
    registry = {
        "convnext_micro": ConvNeXtMicroBaseline,
        "mbconv_se": MBConvSEBaseline,
        "starnet_micro": StarNetMicroBaseline,
    }
    if baseline_name not in registry:
        raise ValueError(f"Unknown baseline '{baseline_name}'. Available: {list(registry.keys())}")
    cls = registry[baseline_name]
    return calibrate_width_for_tier(
        lambda bd: cls(
            in_channels=in_channels,
            num_classes=num_classes,
            base_dim=bd,
            stage_depths=stage_depths,
            drop_path_rate=drop_path_rate,
            dropout=dropout,
        ),
        tier=tier,
    )
