"""
🧬 META-NEURONAS REVOLUCIONARIAS (CORREGIDAS)
=============================================
Incluye:
1. LiquidNeuron: ODEs con estado fijo [1, C] (soporta batch sizes variables y checkpoints)
2. HyperNeuron: Pesos dinámicos con escalado de varianza 1/sqrt(C) y conexión residual
3. AttentionNeuron: Atención multi-cabeza eficiente con SDPA y GroupNorm seguro
4. MemoryNeuron: Memoria externa NTM sin retención de grafo entre batches (sin crash en batch 2)
5. RecursiveNeuron: Recursión adaptativa con GroupNorm seguro
6. CapsuleNeuron: Dynamic Routing corregido según Sabour et al. (2017)
"""

import math
from typing import Dict, Type

import torch
import torch.nn as nn
import torch.nn.functional as F


def safe_group_norm(num_channels: int, max_groups: int = 8) -> nn.GroupNorm:
    """Crea GroupNorm con el mayor divisor válido de num_channels <= max_groups."""
    if num_channels <= 0:
        raise ValueError(f"num_channels must be positive, got {num_channels}")
    for g in range(min(max_groups, num_channels), 0, -1):
        if num_channels % g == 0:
            return nn.GroupNorm(g, num_channels)
    return nn.GroupNorm(1, num_channels)


# ============================================================================
# 1. LIQUID NEURON - ODEs estables con soporte para batch sizes variables
# ============================================================================


class LiquidNeuron(nn.Module):
    """
    Neurona Líquida basada en Liquid Time-Constant Networks.
    Mantiene el buffer de estado con forma fija [1, C] para soportar
    cambios de batch size y carga de checkpoints, preservando resolución espacial.
    """

    def __init__(self, num_channels: int, time_constant: float = 1.0):
        super().__init__()
        if num_channels <= 0:
            raise ValueError(f"num_channels must be positive, got {num_channels}")
        self.num_channels = num_channels
        self.time_constant = float(time_constant)

        self.W_in = nn.Parameter(torch.randn(num_channels, num_channels) * (1.0 / math.sqrt(num_channels)))
        self.W_rec = nn.Parameter(torch.randn(num_channels, num_channels) * (1.0 / math.sqrt(num_channels)))
        self.bias = nn.Parameter(torch.zeros(num_channels))

        # Parámetro crudo para tau; se aplica softplus para garantizar tau_eff > 0
        init_tau = max(time_constant, 0.1)
        self.tau_raw = nn.Parameter(torch.full((num_channels,), math.log(math.expm1(init_tau))))

        # Buffer de forma fija [1, C] (no muta su shape con el batch size)
        self.register_buffer("state", torch.zeros(1, num_channels))

    def forward(self, x: torch.Tensor, dt: float = 0.1) -> torch.Tensor:
        if dt <= 0:
            raise ValueError(f"dt must be positive, got {dt}")

        is_4d = x.dim() == 4
        if is_4d:
            B, C, H, W = x.shape
            x_summary = x.mean(dim=(2, 3))  # [B, C]
        elif x.dim() == 2:
            B, C = x.shape
            x_summary = x
        else:
            raise ValueError(f"LiquidNeuron expects 2D or 4D tensor, got {tuple(x.shape)}")

        # Snapshot independiente (.detach().clone()) para que el copy_() posterior no rompa autograd
        prev_state = self.state.detach().clone().expand(B, -1)

        input_contrib = F.linear(x_summary, self.W_in)
        recurrent_contrib = F.linear(prev_state, self.W_rec)
        f_x = torch.tanh(input_contrib + recurrent_contrib + self.bias)

        # Contracción estable: alpha = clamp(dt / tau_eff, 0, 1)
        tau_eff = F.softplus(self.tau_raw) + 1e-3
        step_ratio = torch.clamp(dt / tau_eff, min=0.0, max=1.0)
        new_state = (1.0 - step_ratio) * prev_state + step_ratio * f_x

        # Actualizar resumen de estado sin mutar forma [1, C] ni retener grafo
        if self.training:
            with torch.no_grad():
                self.state.copy_(new_state.detach().mean(dim=0, keepdim=True))

        if is_4d:
            # Modulación residual que preserva resolución espacial HxW
            return x + new_state.reshape(B, C, 1, 1)
        return new_state

    def reset_state(self):
        with torch.no_grad():
            self.state.zero_()


# ============================================================================
# 2. HYPER NEURON - Genera pesos dinámicos normalizados
# ============================================================================


class HyperNeuron(nn.Module):
    """Hyper-Neurona con generación dinámica de pesos y normalización de varianza 1/sqrt(C)."""

    def __init__(self, num_channels: int, hidden_dim: int = 64):
        super().__init__()
        if num_channels <= 0:
            raise ValueError(f"num_channels must be positive, got {num_channels}")
        self.num_channels = num_channels
        self.hidden_dim = hidden_dim

        # Factorización de bajo rango para evitar explosión O(C^2) de parámetros
        self.rank = min(max(num_channels // 4, 4), 16)
        self.weight_generator = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(num_channels, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 2 * num_channels * self.rank),
        )
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.norm = safe_group_norm(num_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        raw = self.weight_generator(x)  # [B, 2*C*r]
        u, v = raw.chunk(2, dim=-1)
        u = u.reshape(B, C, self.rank)
        v = v.reshape(B, self.rank, C)

        # Matriz de pesos normalizada por 1 / sqrt(C * rank) para preservar varianza O(1)
        scale = 1.0 / math.sqrt(C * self.rank)
        weights = torch.bmm(u, v) * scale  # [B, C, C]

        x_flat = x.reshape(B, C, H * W)
        out = torch.bmm(weights, x_flat).reshape(B, C, H, W)
        out = F.gelu(out + self.bias.reshape(1, -1, 1, 1))
        return self.norm(x + out)


# ============================================================================
# 3. ATTENTION NEURON - Multi-head attention con SDPA
# ============================================================================


class AttentionNeuron(nn.Module):
    """Neurona con atención multi-cabeza usando F.scaled_dot_product_attention."""

    def __init__(self, num_channels: int, num_heads: int = 4):
        super().__init__()
        if num_channels <= 0:
            raise ValueError(f"num_channels must be positive, got {num_channels}")
        if num_heads <= 0 or num_channels % num_heads != 0:
            raise ValueError(
                f"num_channels ({num_channels}) must be divisible by positive num_heads ({num_heads})"
            )
        self.num_channels = num_channels
        self.num_heads = num_heads
        self.head_dim = num_channels // num_heads

        self.q_proj = nn.Conv2d(num_channels, num_channels, 1)
        self.k_proj = nn.Conv2d(num_channels, num_channels, 1)
        self.v_proj = nn.Conv2d(num_channels, num_channels, 1)
        self.out_proj = nn.Conv2d(num_channels, num_channels, 1)
        self.norm = safe_group_norm(num_channels, max_groups=num_heads)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        hw = H * W

        q = self.q_proj(x).reshape(B, self.num_heads, self.head_dim, hw).transpose(-2, -1)
        k = self.k_proj(x).reshape(B, self.num_heads, self.head_dim, hw).transpose(-2, -1)
        v = self.v_proj(x).reshape(B, self.num_heads, self.head_dim, hw).transpose(-2, -1)

        out = F.scaled_dot_product_attention(q, k, v)  # [B, heads, HW, head_dim]
        out = out.transpose(-2, -1).reshape(B, C, H, W)
        out = self.out_proj(out)
        return self.norm(x + out)


# ============================================================================
# 4. MEMORY NEURON - NTM diferenciable sin fuga de grafo entre batches
# ============================================================================


class MemoryNeuron(nn.Module):
    """
    Neurona con memoria externa direccionable (NTM-style).
    Escribe en una copia diferenciable de la memoria, lee desde ella (dando gradientes
    reales a write_head y erase_head), y persiste la versión .detach() solo en training.
    """

    def __init__(self, num_channels: int, memory_size: int = 128, memory_dim: int = 64):
        super().__init__()
        if num_channels <= 0:
            raise ValueError(f"num_channels must be positive, got {num_channels}")
        self.num_channels = num_channels
        self.memory_size = memory_size
        self.memory_dim = memory_dim

        self.register_buffer("memory", torch.zeros(memory_size, memory_dim))

        self.controller = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(num_channels, 128),
            nn.GELU(),
        )

        self.read_head = nn.Linear(128, memory_dim)
        self.write_head = nn.Linear(128, memory_dim)
        self.erase_head = nn.Linear(128, memory_dim)
        self.address_gen = nn.Linear(128, memory_size)
        self.output_proj = nn.Linear(memory_dim, num_channels)
        self.norm = safe_group_norm(num_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape

        control = self.controller(x)  # [B, 128]
        addresses = F.softmax(self.address_gen(control), dim=-1)  # [B, M]

        write_vector = self.write_head(control)  # [B, D]
        erase_vector = torch.sigmoid(self.erase_head(control))  # [B, D]

        write_weights = addresses.mean(dim=0, keepdim=True)  # [1, M]
        erase_weights = erase_vector.mean(dim=0, keepdim=True)  # [1, D]
        write_content = write_vector.mean(dim=0, keepdim=True)  # [1, D]

        # Snapshot independiente (.detach().clone()) para nunca interferir con autograd ni batches previos
        mem_prev = self.memory.detach().clone()
        mem_updated = mem_prev * (1.0 - write_weights.t() @ erase_weights) + (
            write_weights.t() @ write_content
        )

        # Leer tras actualizar para que write_head y erase_head reciban gradientes reales
        read_vector = self.read_head(control)  # [B, D]
        memory_read = addresses @ mem_updated  # [B, D]
        combined = memory_read + read_vector

        if self.training:
            with torch.no_grad():
                self.memory.copy_(mem_updated.detach())

        delta = self.output_proj(combined).reshape(B, C, 1, 1)
        return self.norm(x + delta)

    def reset_memory(self):
        with torch.no_grad():
            self.memory.zero_()


# ============================================================================
# 5. RECURSIVE NEURON
# ============================================================================


class RecursiveNeuron(nn.Module):
    """Neurona recursiva con ponderación adaptativa por profundidad."""

    def __init__(self, num_channels: int, max_depth: int = 3):
        super().__init__()
        if num_channels <= 0 or max_depth <= 0:
            raise ValueError("num_channels and max_depth must be positive")
        self.num_channels = num_channels
        self.max_depth = max_depth

        self.transform = nn.Sequential(
            nn.Conv2d(num_channels, num_channels, 3, padding=1),
            safe_group_norm(num_channels),
            nn.GELU(),
        )

        self.depth_controller = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(num_channels, max_depth),
            nn.Softmax(dim=-1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        depth_weights = self.depth_controller(x)  # [B, max_depth]
        outputs = []
        current = x
        for _ in range(self.max_depth):
            current = self.transform(current)
            outputs.append(current)

        output = torch.zeros_like(x)
        for d, out in enumerate(outputs):
            output = output + depth_weights[:, d].reshape(-1, 1, 1, 1) * out
        return output


# ============================================================================
# 6. CAPSULE NEURON - Dynamic Routing (Sabour et al., 2017)
# ============================================================================


class CapsuleNeuron(nn.Module):
    """
    Neurona tipo cápsula con routing dinámico exacto según Sabour et al. (2017):
    - Predicciones por par (i, j): u_{j|i} = W_{ij} x_i
    - Coeficientes c_{ij} = softmax_j(b_{ij})
    - Agregación s_j = sum_i c_{ij} u_{j|i}, v_j = squash(s_j) con ||v_j|| < 1
    - Acuerdo b_{ij} <- b_{ij} + <u_{j|i}, v_j>
    """

    def __init__(self, num_channels: int, capsule_dim: int = 8, num_iterations: int = 3):
        super().__init__()
        if num_channels <= 0 or capsule_dim <= 0 or num_channels % capsule_dim != 0:
            raise ValueError(
                f"num_channels ({num_channels}) must be a positive multiple of capsule_dim ({capsule_dim})"
            )
        if num_iterations <= 0:
            raise ValueError(f"num_iterations must be positive, got {num_iterations}")

        self.num_channels = num_channels
        self.capsule_dim = capsule_dim
        self.num_capsules = num_channels // capsule_dim
        self.num_iterations = num_iterations

        scale = 1.0 / math.sqrt(capsule_dim)
        self.W = nn.Parameter(
            torch.randn(self.num_capsules, self.num_capsules, capsule_dim, capsule_dim) * scale
        )

    @staticmethod
    def squash(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
        sq_norm = (x * x).sum(dim=-1, keepdim=True)
        norm = torch.sqrt(sq_norm + eps)
        return (sq_norm / (1.0 + sq_norm)) * (x / norm)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        N = B * H * W
        K = self.num_capsules
        D = self.capsule_dim

        # [B, K, D, H, W] -> [N, K, D]
        x_caps = x.reshape(B, K, D, H, W).permute(0, 3, 4, 1, 2).reshape(N, K, D)

        # Predicciones u_{j|i}: [N, K_in, K_out, D]
        u_hat = torch.einsum("bic,ijcd->bijd", x_caps, self.W)
        u_hat_detached = u_hat.detach()

        b = torch.zeros(N, K, K, device=x.device, dtype=x.dtype)
        for iteration in range(self.num_iterations):
            c = F.softmax(b, dim=2)  # suma 1 sobre cápsulas de salida j
            if iteration == self.num_iterations - 1:
                s = torch.einsum("bij,bijd->bjd", c, u_hat)
                v = self.squash(s)
            else:
                s = torch.einsum("bij,bijd->bjd", c, u_hat_detached)
                v = self.squash(s)
                agreement = torch.einsum("bijd,bjd->bij", u_hat_detached, v)
                b = b + agreement

        output = v.reshape(B, H, W, K, D).permute(0, 3, 4, 1, 2).reshape(B, C, H, W)
        return output


# ============================================================================
# FACTORY FUNCTION
# ============================================================================


def create_meta_neuron(neuron_type: str, num_channels: int, **kwargs) -> nn.Module:
    neurons: Dict[str, Type[nn.Module]] = {
        "liquid": LiquidNeuron,
        "hyper": HyperNeuron,
        "attention": AttentionNeuron,
        "memory": MemoryNeuron,
        "recursive": RecursiveNeuron,
        "capsule": CapsuleNeuron,
    }
    if neuron_type not in neurons:
        raise ValueError(f"Unknown neuron type: {neuron_type}. Available: {list(neurons.keys())}")
    return neurons[neuron_type](num_channels, **kwargs)
