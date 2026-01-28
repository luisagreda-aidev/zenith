import torch
import torch.nn as nn
from zenith_core.layers.omni import OmniNeuron
from zenith_core.layers.kan import ZenithKANLayer

class ZenithBlock(nn.Module):
    def __init__(self, in_c, out_c, kernel=3, stride=1):
        super().__init__()
        self.conv = nn.Conv2d(in_c, out_c, kernel, stride=stride, padding=kernel//2, bias=False)
        # Neurona Cognitiva (Sin ReLU)
        self.omni = OmniNeuron(out_c) 
        self.pool = nn.MaxPool2d(2) if stride==1 else nn.Identity()
        
    def forward(self, x):
        return self.pool(self.omni(self.conv(x)))

class ZenithNet2D(nn.Module):
    """
    ZenithNet V2 (Singularity Edition).
    Features:
    - Omni-Neurons for spatial feature extraction.
    - Kolmogorov-Arnold Networks (KANs) for logical reasoning (Classification).
    """
    def __init__(self, in_channels, num_classes, base_dim=32):
        super().__init__()
        
        self.features = nn.Sequential(
            ZenithBlock(in_channels, base_dim),       # 28 -> 14
            ZenithBlock(base_dim, base_dim*2),        # 14 -> 7
            ZenithBlock(base_dim*2, base_dim*4),      # 7 -> 3
            ZenithBlock(base_dim*4, base_dim*8)       # 3 -> 1 (aprox)
        )
        
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        
        # EL CEREBRO MATEMÁTICO: Reemplazamos MLP con KAN
        self.classifier = ZenithKANLayer(
            in_features=base_dim*8, 
            out_features=num_classes,
            grid_size=5,
            spline_order=3
        )
        
    def forward(self, x):
        feats = self.features(x)
        feats = self.global_pool(feats).flatten(1)
        return self.classifier(feats)