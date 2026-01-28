import torch
import torch.nn as nn
import torch.nn.functional as F
from .activations import Charbonnier

class OmniNeuron(nn.Module):
    """
    NEURONA OMNI V2 (Universal Spatial Adapter)
    -------------------------------------------
    Un agente cognitivo que decide dinámicamente qué función de activación 
    usar (Lineal, Seno, SRAU) basándose en el contexto global de la entrada.
    
    Soporta:
    - 1D: Señales, Series de Tiempo (B, C, L)
    - 2D: Imágenes, MedMNIST (B, C, H, W)
    - 3D: Volúmenes Médicos (B, C, D, H, W)
    """
    def __init__(self, num_channels, temperature=0.3):
        super().__init__()
        self.num_channels = num_channels
        self.temperature = temperature
        
        # Normalización de Instancia (Agnóstica a dimensiones espaciales)
        self.norm = nn.GroupNorm(num_channels, num_channels, affine=True)
        
        # El Cerebro (Router)
        # Mapea: Contexto (Canales) -> Decisiones (Canales * 3)
        self.router = nn.Sequential(
            nn.Linear(num_channels, num_channels // 2 + 1),
            nn.LeakyReLU(0.2),
            nn.Linear(num_channels // 2 + 1, num_channels * 3)
        )
        
        # Funciones Base
        self.act_srau = Charbonnier(epsilon=1e-4)

    def forward(self, x):
        # x shape: [B, C, *Spatial]
        ndim = x.ndim
        spatial_dims = list(range(2, ndim)) # [2] para 1D, [2, 3] para 2D
        
        # 1. Normalización
        # GroupNorm espera (B, C, *) así que funciona bien
        x_norm = self.norm(x)
        
        # 2. Extracción de Contexto (Global Average Pooling)
        if len(spatial_dims) > 0:
            context = x_norm.mean(dim=spatial_dims) # [B, C]
        else:
            context = x_norm # Caso (B, C) plano
            
        # 3. Meta-Cognición
        decisions = self.router(context) # [B, C*3]
        
        # Reshape para Softmax: [B, C, 3]
        batch, ch = context.shape
        decisions = decisions.view(batch, ch, 3)
        
        # Softmax con temperatura (focaliza la decisión)
        weights = F.softmax(decisions / self.temperature, dim=-1) # [B, C, 3]
        
        # 4. Preparar Pesos para Broadcasting
        # Necesitamos unsqueeze para las dimensiones espaciales: [B, C, 1, 1..., 3]
        # Primero movemos la dim 3 al final en 'weights' ya está al final
        # x_norm es [B, C, H, W], weights es [B, C, 3]
        # Queremos operar en la última dimensión stackeada de opciones
        
        # Generar opciones: Stack en nueva última dimensión
        p_linear = x_norm
        p_sine = torch.sin(x_norm * 3.14159) # Pi alinea fases
        p_srau = self.act_srau(x_norm)
        
        # Stack: [B, C, *, 3]
        options = torch.stack([p_linear, p_sine, p_srau], dim=-1)
        
        # Alinear weights: [B, C, 1..., 3]
        shape_w = [batch, ch] + [1] * (ndim - 2) + [3]
        w_broad = weights.view(*shape_w)
        
        # 5. Fusión
        output = torch.sum(options * w_broad, dim=-1)
        
        return output

    def get_personality(self, x):
        """Introspección: Retorna qué está 'pensando' la neurona."""
        with torch.no_grad():
            ndim = x.ndim
            spatial_dims = list(range(2, ndim))
            x_norm = self.norm(x)
            context = x_norm.mean(dim=spatial_dims)
            decisions = self.router(context).view(context.shape[0], context.shape[1], 3)
            weights = F.softmax(decisions / self.temperature, dim=-1)
            # Promedio global [Lineal, Seno, SRAU]
            return weights.mean(dim=(0, 1)).cpu().numpy()
