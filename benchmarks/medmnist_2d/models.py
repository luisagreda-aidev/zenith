import torch
import torch.nn as nn
from zenith_core.layers.omni import OmniNeuron

class ZenithBlock(nn.Module):
    def __init__(self, in_c, out_c, kernel=3, stride=1):
        super().__init__()
        self.conv = nn.Conv2d(in_c, out_c, kernel, stride=stride, padding=kernel//2, bias=False)
        # La magia ocurre aquí: No hay ReLU. Hay una Neurona Cognitiva.
        self.omni = OmniNeuron(out_c) 
        self.pool = nn.MaxPool2d(2) if stride==1 else nn.Identity()
        
    def forward(self, x):
        return self.pool(self.omni(self.conv(x)))

class ZenithNet2D(nn.Module):
    """
    Arquitectura Pura Zenith.
    Demostración de que las activaciones adaptativas superan a las estáticas.
    """
    def __init__(self, in_channels, num_classes, base_dim=32):
        super().__init__()
        
        self.features = nn.Sequential(
            ZenithBlock(in_channels, base_dim),       # 28 -> 14
            ZenithBlock(base_dim, base_dim*2),        # 14 -> 7
            ZenithBlock(base_dim*2, base_dim*4),      # 7 -> 3
            ZenithBlock(base_dim*4, base_dim*8)       # 3 -> 1 (aprox)
        )
        
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(base_dim*8, num_classes)
        )
        
    def forward(self, x):
        return self.classifier(self.features(x))
