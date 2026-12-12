import torch
import torch.nn as nn
import torch.nn.functional as F


def safe_div(x: torch.Tensor, y: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """
    Numerically safe division with strictly non-zero denominator everywhere.

    For every y in R, denom(y) = y + eps if y >= 0 else y - eps,
    guaranteeing |denom(y)| >= eps > 0 (including y == -eps).
    """
    if eps <= 0:
        raise ValueError(f"eps must be strictly positive, got {eps}")
    denom = torch.where(y >= 0, y + eps, y - eps)
    return x / denom


class Charbonnier(nn.Module):
    """
    SRAU (Smooth Rectified Activation Unit) / Charbonnier function:
        f(x) = sqrt(x^2 + epsilon^2)

    Properties (formally verified in Lean 4):
    - Strictly positive: f(x) >= epsilon > 0
    - Even symmetry: f(-x) = f(x)
    - Smooth (C^inf) with bounded derivative |f'(x)| < 1 (1-Lipschitz)
    """

    def __init__(self, epsilon: float = 1e-3):
        super().__init__()
        if epsilon <= 0:
            raise ValueError(f"epsilon must be strictly positive, got {epsilon}")
        self.epsilon = float(epsilon)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sqrt(x * x + self.epsilon * self.epsilon)


class Sinc(nn.Module):
    """
    Normalized biological signal filter:
        sinc(x) = sin(pi * x) / (pi * x), with sinc(0) = 1 and sinc'(0) = 0.

    Uses PyTorch's native torch.sinc to avoid 0/0 NaN gradients in autograd.
    """

    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sinc(x)


class SafeExp(nn.Module):
    """Clamped exponential bounded in [exp(min_val), exp(max_val)] to prevent overflow/NaNs."""

    def __init__(self, min_val: float = -10.0, max_val: float = 10.0):
        super().__init__()
        if min_val > max_val:
            raise ValueError(f"min_val ({min_val}) must be <= max_val ({max_val})")
        self.min_val = float(min_val)
        self.max_val = float(max_val)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.exp(torch.clamp(x, self.min_val, self.max_val))


class Swish(nn.Module):
    """SiLU/Swish activation: x * sigmoid(x)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.silu(x)
