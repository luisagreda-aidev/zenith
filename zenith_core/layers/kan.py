import math
from typing import Optional, Sequence, Type
import torch
import torch.nn as nn
import torch.nn.functional as F


class ZenithKANLayer(nn.Module):
    """
    Zenith KAN (Kolmogorov-Arnold Network) Layer.
    -------------------------------------------
    Learns B-spline activation functions on edges combined with a base residual branch:
        y = base_weight @ base_activation(x) + spline_weight @ B_splines(x)

    Supports arbitrary leading batch dimensions (*batch_dims, in_features),
    mixed precision (AMP), and adaptive knot grid updates via `update_grid`.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        grid_size: int = 5,
        spline_order: int = 3,
        scale_noise: float = 0.1,
        scale_base: float = 1.0,
        scale_spline: float = 1.0,
        enable_standalone_scale_spline: bool = True,
        base_activation: Type[nn.Module] = torch.nn.SiLU,
        grid_eps: float = 0.02,
        grid_range: Optional[Sequence[float]] = None,
    ):
        super().__init__()
        if in_features <= 0 or out_features <= 0:
            raise ValueError("in_features and out_features must be positive")
        if grid_size <= 0 or spline_order < 1:
            raise ValueError("grid_size must be >= 1 and spline_order must be >= 1")

        if grid_range is None:
            grid_range = (-1.0, 1.0)
        if len(grid_range) != 2 or grid_range[1] <= grid_range[0]:
            raise ValueError(f"grid_range must be (low, high) with low < high, got {grid_range}")

        self.in_features = in_features
        self.out_features = out_features
        self.grid_size = grid_size
        self.spline_order = spline_order

        h = (grid_range[1] - grid_range[0]) / grid_size
        grid = (
            (torch.arange(-spline_order, grid_size + spline_order + 1, dtype=torch.float32) * h
             + grid_range[0])
            .expand(in_features, -1)
            .contiguous()
        )
        self.register_buffer("grid", grid)

        self.base_weight = nn.Parameter(torch.empty(out_features, in_features))
        self.spline_weight = nn.Parameter(
            torch.empty(out_features, in_features, grid_size + spline_order)
        )
        if enable_standalone_scale_spline:
            self.spline_scaler = nn.Parameter(torch.empty(out_features, in_features))
        else:
            self.register_parameter("spline_scaler", None)

        self.scale_noise = float(scale_noise)
        self.scale_base = float(scale_base)
        self.scale_spline = float(scale_spline)
        self.enable_standalone_scale_spline = enable_standalone_scale_spline
        self.base_activation = base_activation() if isinstance(base_activation, type) else base_activation
        self.grid_eps = float(grid_eps)

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.base_weight, a=math.sqrt(5))
        with torch.no_grad():
            self.base_weight.mul_(self.scale_base)
            noise = (
                (torch.rand(self.grid_size + 1, self.in_features, self.out_features) - 0.5)
                * self.scale_noise
                / self.grid_size
            )
            self.spline_weight.data.copy_(
                (self.scale_spline if not self.enable_standalone_scale_spline else 1.0)
                * self.curve2coeff(
                    self.grid.T[self.spline_order : -self.spline_order],
                    noise,
                )
            )
            if self.enable_standalone_scale_spline and self.spline_scaler is not None:
                nn.init.kaiming_uniform_(self.spline_scaler, a=math.sqrt(5))
                self.spline_scaler.mul_(self.scale_spline)

    def b_splines(self, x: torch.Tensor) -> torch.Tensor:
        """Compute Cox-de Boor B-spline bases for a 2D tensor [N, in_features]."""
        if x.dim() != 2 or x.size(1) != self.in_features:
            raise ValueError(
                f"Expected 2D tensor with {self.in_features} features, got {tuple(x.shape)}"
            )

        grid: torch.Tensor = self.grid.to(device=x.device, dtype=x.dtype)
        x_exp = x.unsqueeze(-1)
        bases = ((x_exp >= grid[:, :-1]) & (x_exp < grid[:, 1:])).to(x.dtype)
        for k in range(1, self.spline_order + 1):
            left_denom = grid[:, k:-1] - grid[:, : -(k + 1)]
            right_denom = grid[:, k + 1 :] - grid[:, 1:(-k)]
            bases = (
                (x_exp - grid[:, : -(k + 1)]) / left_denom * bases[:, :, :-1]
                + (grid[:, k + 1 :] - x_exp) / right_denom * bases[:, :, 1:]
            )

        expected_shape = (x.size(0), self.in_features, self.grid_size + self.spline_order)
        if bases.shape != expected_shape:
            raise RuntimeError(f"Unexpected B-spline shape {bases.shape}, expected {expected_shape}")
        return bases.contiguous()

    def curve2coeff(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Compute B-spline coefficients interpolating y at sample points x."""
        A = self.b_splines(x).transpose(0, 1)  # [in_features, N, G+K]
        B = y.transpose(0, 1)  # [in_features, N, out_features]
        solution = torch.linalg.lstsq(A.float(), B.float()).solution.to(x.dtype)
        return solution.permute(2, 0, 1).contiguous()

    @torch.no_grad()
    def update_grid(self, x: torch.Tensor, margin: float = 0.01):
        """Adapt spline knot grid to observed input distribution using self.grid_eps."""
        x_2d = x.reshape(-1, self.in_features)
        batch = x_2d.size(0)
        if batch < 2:
            return

        splines = self.b_splines(x_2d).permute(1, 0, 2)  # [in, batch, coeff]
        orig_coeff = self.scaled_spline_weight.permute(1, 2, 0)  # [in, coeff, out]
        unreduced_spline_output = torch.bmm(splines, orig_coeff).permute(1, 0, 2)  # [batch, in, out]

        x_sorted = torch.sort(x_2d, dim=0)[0]
        grid_adaptive = x_sorted[
            torch.linspace(0, batch - 1, self.grid_size + 1, dtype=torch.int64, device=x.device)
        ]

        uniform_step = (x_sorted[-1] - x_sorted[0] + 2 * margin) / self.grid_size
        uniform_step = torch.clamp(uniform_step, min=1e-4)
        grid_uniform = (
            torch.arange(self.grid_size + 1, dtype=x.dtype, device=x.device).unsqueeze(1)
            * uniform_step
            + x_sorted[0]
            - margin
        )

        grid = self.grid_eps * grid_uniform + (1.0 - self.grid_eps) * grid_adaptive
        grid = torch.cat(
            [
                grid[:1]
                - uniform_step
                * torch.arange(self.spline_order, 0, -1, device=x.device, dtype=x.dtype).unsqueeze(1),
                grid,
                grid[-1:]
                + uniform_step
                * torch.arange(1, self.spline_order + 1, device=x.device, dtype=x.dtype).unsqueeze(1),
            ],
            dim=0,
        )

        self.grid.copy_(grid.T.to(self.grid.dtype))
        self.spline_weight.data.copy_(self.curve2coeff(x_2d, unreduced_spline_output).to(self.spline_weight.dtype))

    @property
    def scaled_spline_weight(self) -> torch.Tensor:
        if self.enable_standalone_scale_spline and self.spline_scaler is not None:
            return self.spline_weight * self.spline_scaler.unsqueeze(-1)
        return self.spline_weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.size(-1) != self.in_features:
            raise ValueError(
                f"Expected last dimension {self.in_features}, got shape {tuple(x.shape)}"
            )
        original_shape = x.shape[:-1]
        x_2d = x.reshape(-1, self.in_features)

        base_output = F.linear(self.base_activation(x_2d), self.base_weight.to(x_2d.dtype))
        spline_bases = self.b_splines(x_2d).reshape(x_2d.size(0), -1)
        spline_w = self.scaled_spline_weight.to(x_2d.dtype).reshape(self.out_features, -1)
        spline_output = F.linear(spline_bases, spline_w)

        return (base_output + spline_output).reshape(*original_shape, self.out_features)
