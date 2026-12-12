"""
🏗️ META-BLOQUES ADAPTATIVOS (CORREGIDOS)
========================================
Incluye:
1. AdaptiveResidualBlock: Residual con pesos de compuerta aprendibles
2. DynamicDenseBlock: Conexiones densas con parámetros estrictamente triangulares (sin pesos muertos)
3. NeuralODEBlock: Integración RK2 (midpoint) con inicialización cercana a identidad
4. AdaptiveDepthBlock: Gating binario con Straight-Through Estimator (gradientes reales)
5. FractalBlock: Estructura multi-escala real con columnas de profundidad progresiva
6. QuantumSuperpositionBlock: Respeta `self.training` en `model.eval()` automáticamente
"""

from typing import Dict, Optional, Type

import torch
import torch.nn as nn

from .meta_neurons import safe_group_norm


# ============================================================================
# 1. ADAPTIVE RESIDUAL BLOCK
# ============================================================================


class AdaptiveResidualBlock(nn.Module):
    """Bloque residual que pondera capas y skip connections según la entrada."""

    def __init__(self, num_channels: int, num_layers: int = 3):
        super().__init__()
        self.num_channels = num_channels
        self.num_layers = num_layers

        self.layers = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(num_channels, num_channels, 3, padding=1),
                    safe_group_norm(num_channels),
                    nn.GELU(),
                )
                for _ in range(num_layers)
            ]
        )

        self.topology_controller = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(num_channels, num_layers),
            nn.Sigmoid(),
        )
        self.skip_controller = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(num_channels, num_layers),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        layer_weights = self.topology_controller(x)  # [B, L]
        skip_weights = self.skip_controller(x)  # [B, L]

        current = x
        for i, layer in enumerate(self.layers):
            lw = layer_weights[:, i].reshape(-1, 1, 1, 1)
            sw = skip_weights[:, i].reshape(-1, 1, 1, 1)
            layer_out = layer(current)
            blended = sw * current + (1.0 - sw) * layer_out
            current = lw * blended + (1.0 - lw) * x
        return current


# ============================================================================
# 2. DYNAMIC DENSE BLOCK (Sin parámetros muertos en triángulo superior)
# ============================================================================


class DynamicDenseBlock(nn.Module):
    """Bloque denso con compuertas aprendibles exactamente sobre las conexiones válidas."""

    def __init__(self, num_channels: int, growth_rate: int = 32, num_layers: int = 4):
        super().__init__()
        self.num_channels = num_channels
        self.growth_rate = growth_rate
        self.num_layers = num_layers

        self.layers = nn.ModuleList()
        current_channels = num_channels
        for _ in range(num_layers):
            self.layers.append(
                nn.Sequential(
                    nn.Conv2d(current_channels, growth_rate, 3, padding=1),
                    safe_group_norm(growth_rate),
                    nn.GELU(),
                )
            )
            current_channels += growth_rate

        self.final_proj = nn.Conv2d(current_channels, num_channels, 1)

        # Exactamente 1 + 2 + ... + L = L*(L+1)/2 conexiones válidas (cero pesos muertos)
        num_connections = num_layers * (num_layers + 1) // 2
        self.pruning_controller = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(num_channels, num_connections),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gates = self.pruning_controller(x)  # [B, L*(L+1)/2]
        features = [x]
        offset = 0

        for i, layer in enumerate(self.layers):
            count = i + 1
            layer_gates = gates[:, offset : offset + count]
            offset += count

            weighted_inputs = [
                layer_gates[:, j].reshape(-1, 1, 1, 1) * feat for j, feat in enumerate(features)
            ]
            concat_features = torch.cat(weighted_inputs, dim=1)
            features.append(layer(concat_features))

        all_features = torch.cat(features, dim=1)
        return self.final_proj(all_features)


# ============================================================================
# 3. NEURAL ODE BLOCK (RK2 Midpoint estable)
# ============================================================================


class NeuralODEBlock(nn.Module):
    """Bloque de profundidad continua con integración midpoint (RK2) y última conv en cero."""

    def __init__(self, num_channels: int, default_steps: int = 4):
        super().__init__()
        self.num_channels = num_channels
        self.default_steps = max(int(default_steps), 1)

        last_conv = nn.Conv2d(num_channels, num_channels, 3, padding=1)
        nn.init.zeros_(last_conv.weight)
        nn.init.zeros_(last_conv.bias)

        self.odefunc = nn.Sequential(
            nn.Conv2d(num_channels, num_channels, 3, padding=1),
            safe_group_norm(num_channels),
            nn.GELU(),
            last_conv,
        )

        self.time_controller = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(num_channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor, num_steps: Optional[int] = None) -> torch.Tensor:
        steps = self.default_steps if num_steps is None else max(int(num_steps), 1)
        T = self.time_controller(x)  # [B, 1] in (0, 1)
        dt = (T / steps).reshape(-1, 1, 1, 1)

        current = x
        for _ in range(steps):
            # Integrador RK2 (Midpoint): más estable y preciso que Euler explícito
            k1 = self.odefunc(current)
            k2 = self.odefunc(current + 0.5 * dt * k1)
            current = current + dt * k2
        return current


# ============================================================================
# 4. ADAPTIVE DEPTH BLOCK (Straight-Through Estimator diferenciable)
# ============================================================================


class AdaptiveDepthBlock(nn.Module):
    """Bloque con profundidad adaptativa diferenciable mediante Straight-Through Estimator."""

    def __init__(self, num_channels: int, max_depth: int = 6, ste_temperature: float = 10.0):
        super().__init__()
        self.num_channels = num_channels
        self.max_depth = max_depth
        self.ste_temperature = float(ste_temperature)

        self.layer_pool = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(num_channels, num_channels, 3, padding=1),
                    safe_group_norm(num_channels),
                    nn.GELU(),
                )
                for _ in range(max_depth)
            ]
        )

        self.depth_controller = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(num_channels, max_depth),
            nn.Sigmoid(),
        )
        self.threshold = nn.Parameter(torch.tensor(0.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        layer_probs = self.depth_controller(x)  # [B, max_depth]
        thresh = torch.sigmoid(self.threshold)

        current = x
        for i, layer in enumerate(self.layer_pool):
            prob = layer_probs[:, i].reshape(-1, 1, 1, 1)
            gate_soft = torch.sigmoid((prob - thresh) * self.ste_temperature)
            gate_hard = (prob > thresh).to(x.dtype)
            # Forward exacto (0/1) + backward suave a depth_controller y threshold
            use_layer = gate_hard - gate_soft.detach() + gate_soft

            if not self.training and torch.all(gate_hard == 0):
                continue

            layer_out = layer(current)
            current = use_layer * layer_out + (1.0 - use_layer) * current

        return current


# ============================================================================
# 5. FRACTAL BLOCK (Columnas multi-profundidad reales)
# ============================================================================


class FractalBlock(nn.Module):
    """Bloque fractal con columnas de profundidad progresiva (1, 2, ..., num_columns)."""

    def __init__(self, num_channels: int, num_columns: int = 3, depth: int = 3):
        super().__init__()
        self.num_channels = num_channels
        self.num_columns = max(int(num_columns), 1)
        self.depth = max(int(depth), 1)

        self.columns = nn.ModuleList()
        for col in range(self.num_columns):
            col_depth = min(col + 1, self.depth)
            column_layers = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.Conv2d(num_channels, num_channels, 3, padding=1),
                        safe_group_norm(num_channels),
                        nn.GELU(),
                    )
                    for _ in range(col_depth)
                ]
            )
            self.columns.append(column_layers)

        self.column_mixer = nn.Conv2d(num_channels * self.num_columns, num_channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        column_outputs = []
        for column in self.columns:
            current = x
            for layer in column:
                current = layer(current)
            column_outputs.append(current)

        concat = torch.cat(column_outputs, dim=1)
        return self.column_mixer(concat) + x


# ============================================================================
# 6. QUANTUM SUPERPOSITION BLOCK (Respeta self.training)
# ============================================================================


class QuantumSuperpositionBlock(nn.Module):
    """
    Bloque de superposición de ramas (Mixture-of-Experts):
    - En modo `train()` (`self.training == True`): superposición ponderada diferenciable.
    - En modo `eval()` (`self.training == False`): colapsa a la rama más probable.
    """

    def __init__(self, num_channels: int, num_architectures: int = 4):
        super().__init__()
        self.num_channels = num_channels
        self.num_architectures = max(int(num_architectures), 1)

        # Ramas estructuralmente distintas (kernels 1x1, 3x3, 5x5, dilatada)
        branch_specs = [
            lambda c: nn.Sequential(
                nn.Conv2d(c, c, 3, padding=1),
                safe_group_norm(c),
                nn.GELU(),
                nn.Conv2d(c, c, 3, padding=1),
            ),
            lambda c: nn.Sequential(
                nn.Conv2d(c, c, 1),
                safe_group_norm(c),
                nn.GELU(),
                nn.Conv2d(c, c, 3, padding=1),
            ),
            lambda c: nn.Sequential(
                nn.Conv2d(c, c, 3, padding=2, dilation=2),
                safe_group_norm(c),
                nn.GELU(),
                nn.Conv2d(c, c, 1),
            ),
            lambda c: nn.Sequential(
                nn.Conv2d(c, c, 5, padding=2, groups=c),
                nn.Conv2d(c, c, 1),
                safe_group_norm(c),
                nn.GELU(),
            ),
        ]

        self.architectures = nn.ModuleList(
            [branch_specs[i % len(branch_specs)](num_channels) for i in range(self.num_architectures)]
        )

        self.collapse_controller = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(num_channels, self.num_architectures),
            nn.Softmax(dim=-1),
        )

    def forward(self, x: torch.Tensor, training: Optional[bool] = None) -> torch.Tensor:
        is_training = self.training if training is None else bool(training)
        collapse_probs = self.collapse_controller(x)  # [B, num_architectures]

        if is_training:
            output = torch.zeros_like(x)
            for i, arch in enumerate(self.architectures):
                weight = collapse_probs[:, i].reshape(-1, 1, 1, 1)
                output = output + weight * arch(x)
            return output

        best_arch_idx = collapse_probs.argmax(dim=1)  # [B]
        output = torch.zeros_like(x)
        for arch_idx in best_arch_idx.unique():
            idx = int(arch_idx.item())
            mask = best_arch_idx == arch_idx
            output[mask] = self.architectures[idx](x[mask])
        return output


# ============================================================================
# FACTORY FUNCTION
# ============================================================================


def create_meta_block(block_type: str, num_channels: int, **kwargs) -> nn.Module:
    blocks: Dict[str, Type[nn.Module]] = {
        "adaptive_residual": AdaptiveResidualBlock,
        "dynamic_dense": DynamicDenseBlock,
        "neural_ode": NeuralODEBlock,
        "adaptive_depth": AdaptiveDepthBlock,
        "fractal": FractalBlock,
        "quantum": QuantumSuperpositionBlock,
    }
    if block_type not in blocks:
        raise ValueError(f"Unknown block type: {block_type}. Available: {list(blocks.keys())}")
    return blocks[block_type](num_channels, **kwargs)
