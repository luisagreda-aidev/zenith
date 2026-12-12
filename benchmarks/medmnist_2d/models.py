import torch.nn as nn
from zenith_core.layers.omni import OmniNeuron
from zenith_core.layers.kan import ZenithKANLayer


class ZenithBlock(nn.Module):
    """Spatial feature block combining Conv2d + OmniNeuron + optional pooling."""

    def __init__(self, in_c: int, out_c: int, kernel: int = 3, stride: int = 1, use_pool: bool = True):
        super().__init__()
        self.conv = nn.Conv2d(in_c, out_c, kernel, stride=stride, padding=kernel // 2, bias=False)
        self.omni = OmniNeuron(out_c)
        self.pool = nn.MaxPool2d(2) if (use_pool and stride == 1) else nn.Identity()

    def forward(self, x):
        return self.pool(self.omni(self.conv(x)))


class ZenithNet2D(nn.Module):
    """
    ZenithNet V2 (Singularity Edition).
    Features:
    - Omni-Neurons for input-adaptive spatial feature extraction.
    - Preserves full 3x3 resolution in the final block prior to global average pooling.
    - Smooth LayerNorm + Tanh projection into [-1, 1] so KAN B-splines stay active.
    """

    def __init__(self, in_channels: int, num_classes: int, base_dim: int = 32):
        super().__init__()

        self.features = nn.Sequential(
            ZenithBlock(in_channels, base_dim, use_pool=True),       # 28 -> 14
            ZenithBlock(base_dim, base_dim * 2, use_pool=True),      # 14 -> 7
            ZenithBlock(base_dim * 2, base_dim * 4, use_pool=True),  # 7 -> 3
            ZenithBlock(base_dim * 4, base_dim * 8, use_pool=False), # 3 -> 3 (no 55% pixel drop)
        )

        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.pre_kan = nn.Sequential(
            nn.LayerNorm(base_dim * 8),
            nn.Tanh(),
        )

        self.classifier = ZenithKANLayer(
            in_features=base_dim * 8,
            out_features=num_classes,
            grid_size=5,
            spline_order=3,
        )

    def forward(self, x):
        feats = self.features(x)
        feats = self.global_pool(feats).flatten(1)
        feats = self.pre_kan(feats)
        return self.classifier(feats)
