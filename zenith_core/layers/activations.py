import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class Charbonnier(nn.Module):
    """
    SRAU (Smooth Rectified Activation Unit) a.k.a Charbonnier Edge Detector.
    Descubrimiento de OMEGA: f(x) = sqrt(x^2 + e^2)
    Captura la energía de la señal independientemente de la polaridad,
    sin la singularidad no diferenciable de abs(x).
    """
    def __init__(self, epsilon=1e-3):
        super().__init__()
        self.epsilon = epsilon

    def forward(self, x):
        return torch.sqrt(x**2 + self.epsilon**2)

class Sinc(nn.Module):
    """
    Filtro de señal biológica ideal.
    sin(x)/x, manejando la singularidad en 0.
    """
    def __init__(self):
        super().__init__()

    def forward(self, x):
        # Multiplicamos por pi para normalizar frecuencia
        x = x * math.pi
        return torch.where(torch.abs(x) < 1e-6, 
                          torch.ones_like(x), 
                          torch.sin(x) / x)

class SafeExp(nn.Module):
    """Exponencial protegida para evitar NaNs en evolución genética."""
    def forward(self, x):
        return torch.exp(torch.clamp(x, -10, 10))

class Swish(nn.Module):
    """SiLU/Swish: x * sigmoid(x)"""
    def forward(self, x):
        return x * torch.sigmoid(x)
