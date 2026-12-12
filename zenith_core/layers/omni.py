import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from .activations import Charbonnier, Swish


class OmniNeuron(nn.Module):
    """
    NEURONA OMNI V2 (Universal Spatial Adapter)
    -------------------------------------------
    Agente cognitivo que pondera dinámicamente tres ramas de activación
    (Lineal, Sinusoidal, SRAU/Charbonnier) en función de las estadísticas
    reales (media y desviación estándar / energía) de la entrada ANTES de
    normalizar, garantizando enrutamiento dependiente de la entrada y
    compatibilidad con tensores 2D, 3D, 4D y 5D.

    Soporta:
    - 2D: Vectores / MLP (B, C)
    - 3D: Señales / Series de Tiempo (B, C, L)
    - 4D: Imágenes / MedMNIST (B, C, H, W)
    - 5D: Volúmenes Médicos (B, C, D, H, W)
    """

    def __init__(self, num_channels: int, temperature: float = 0.3, eps: float = 1e-5):
        super().__init__()
        if num_channels <= 0:
            raise ValueError(f"num_channels must be positive, got {num_channels}")
        if temperature <= 0:
            raise ValueError(f"temperature must be strictly positive, got {temperature}")

        self.num_channels = num_channels
        self.temperature = float(temperature)
        self.eps = float(eps)

        # Normalización de instancia para entradas con soporte espacial (>1 elemento).
        # Para entradas 2D (B, C) o espaciales 1x1 se reutilizan exactamente los mismos
        # parámetros afines (weight/bias) vía F.layer_norm para evitar parámetros sin gradiente.
        self.norm = nn.GroupNorm(num_channels, num_channels, eps=self.eps, affine=True)

        # El Cerebro (Router): recibe estadísticas [media, std/energía] -> [B, 2*C]
        # Usa Swish (cumple política No-ReLU)
        hidden_dim = max(num_channels // 2 + 1, 4)
        self.router = nn.Sequential(
            nn.Linear(num_channels * 2, hidden_dim),
            Swish(),
            nn.Linear(hidden_dim, num_channels * 3),
        )

        # Funciones base
        self.act_srau = Charbonnier(epsilon=1e-4)

    def _extract_context(self, x: torch.Tensor) -> torch.Tensor:
        """Extrae estadísticas [media, desviación/energía] de x ANTES de normalizar."""
        if x.ndim < 2 or x.shape[1] != self.num_channels:
            raise ValueError(
                f"Expected input with shape (B, {self.num_channels}, ...), got {tuple(x.shape)}"
            )

        if x.ndim > 2:
            spatial_dims = list(range(2, x.ndim))
            spatial_elems = math.prod(x.shape[2:])
            ctx_mean = x.mean(dim=spatial_dims)
            if spatial_elems > 1:
                ctx_var = x.var(dim=spatial_dims, unbiased=False)
                ctx_std = torch.sqrt(ctx_var + self.eps)
            else:
                ctx_std = torch.sqrt(ctx_mean * ctx_mean + self.eps)
        else:
            ctx_mean = x
            ctx_std = torch.sqrt(x * x + self.eps)

        return torch.cat([ctx_mean, ctx_std], dim=-1)  # [B, 2*C]

    def _normalize(self, x: torch.Tensor) -> torch.Tensor:
        """Normaliza sin aniquilar la señal cuando el tamaño espacial es 1 o 2D."""
        if x.ndim > 2 and math.prod(x.shape[2:]) > 1:
            return self.norm(x)

        if self.num_channels == 1:
            # Con 1 canal y 1 elemento espacial, aplicar solo transformación afín
            w = self.norm.weight.view(1, 1, *([1] * (x.ndim - 2)))
            b = self.norm.bias.view(1, 1, *([1] * (x.ndim - 2)))
            return x * w + b

        # Caso 2D [B, C] o espacial unitario [B, C, 1, ...]: normalizar sobre canales
        # reutilizando los mismos parámetros afines self.norm.weight / self.norm.bias
        if x.ndim == 2:
            return F.layer_norm(
                x, (self.num_channels,), weight=self.norm.weight, bias=self.norm.bias, eps=self.eps
            )
        x_flat = x.reshape(x.shape[0], self.num_channels)
        x_ln = F.layer_norm(
            x_flat, (self.num_channels,), weight=self.norm.weight, bias=self.norm.bias, eps=self.eps
        )
        return x_ln.reshape(x.shape)

    def _compute_weights(self, x: torch.Tensor) -> torch.Tensor:
        """Calcula pesos del simplex [B, C, 3] dependientes de la entrada."""
        context = self._extract_context(x)  # [B, 2*C]
        decisions = self.router(context)  # [B, C*3]
        batch = x.shape[0]
        decisions = decisions.reshape(batch, self.num_channels, 3)
        return F.softmax(decisions / self.temperature, dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 1. Extraer decisiones desde la señal original (antes de normalizar)
        weights = self._compute_weights(x)  # [B, C, 3]

        # 2. Normalización segura según dimensión espacial
        x_norm = self._normalize(x)

        # 3. Tres ramas de activación
        p_linear = x_norm
        p_sine = torch.sin(x_norm * math.pi)
        p_srau = self.act_srau(x_norm)

        # Stack: [B, C, *Spatial, 3]
        options = torch.stack([p_linear, p_sine, p_srau], dim=-1)

        # Alinear weights: [B, C, 1..., 3]
        shape_w = [x.shape[0], self.num_channels] + [1] * (x.ndim - 2) + [3]
        w_broad = weights.reshape(*shape_w)

        # 4. Combinación convexa
        return torch.sum(options * w_broad, dim=-1)

    def get_personality(self, x: torch.Tensor):
        """Introspección: retorna el promedio global [Lineal, Seno, SRAU]."""
        with torch.no_grad():
            weights = self._compute_weights(x)
            return weights.mean(dim=(0, 1)).cpu().numpy()
