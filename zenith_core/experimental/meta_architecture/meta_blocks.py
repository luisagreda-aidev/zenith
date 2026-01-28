"""
🏗️ META-BLOQUES ADAPTATIVOS
============================
Bloques de construcción que se adaptan dinámicamente y pueden cambiar su topología.

Incluye:
1. AdaptiveResidualBlock: Residual con topología adaptativa
2. DynamicDenseBlock: Densely connected con poda dinámica
3. NeuralODEBlock: Profundidad continua con ODEs
4. AdaptiveDepthBlock: Añade/elimina capas dinámicamente
5. FractalBlock: Estructura fractal auto-similar
6. QuantumSuperpositionBlock: Superposición de múltiples arquitecturas

Estos bloques permiten crear redes que evolucionan su estructura durante el entrenamiento.

Author: Luis Agreda
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Tuple
import math


# ============================================================================
# 1. ADAPTIVE RESIDUAL BLOCK - Residual con topología adaptativa
# ============================================================================

class AdaptiveResidualBlock(nn.Module):
    """
    Bloque residual que adapta su topología basándose en la entrada.
    
    Puede decidir dinámicamente:
    - Cuántas capas usar
    - Qué tipo de conexiones hacer
    - Si usar skip connections o no
    """
    
    def __init__(self, num_channels: int, num_layers: int = 3):
        super().__init__()
        self.num_channels = num_channels
        self.num_layers = num_layers
        
        # Capas del bloque
        self.layers = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(num_channels, num_channels, 3, padding=1),
                nn.GroupNorm(num_channels // 4, num_channels),
                nn.GELU(),
            )
            for _ in range(num_layers)
        ])
        
        # Controlador de topología (decide qué capas usar)
        self.topology_controller = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(num_channels, num_layers),
            nn.Sigmoid()  # Probabilidad de usar cada capa
        )
        
        # Controlador de skip connections
        self.skip_controller = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(num_channels, num_layers),
            nn.Sigmoid()  # Probabilidad de skip para cada capa
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass con topología adaptativa.
        
        Args:
            x: Input tensor [B, C, H, W]
            
        Returns:
            Output tensor [B, C, H, W]
        """
        # Determinar topología
        layer_weights = self.topology_controller(x)  # [B, num_layers]
        skip_weights = self.skip_controller(x)  # [B, num_layers]
        
        # Aplicar capas con pesos adaptativos
        current = x
        for i, layer in enumerate(self.layers):
            # Peso de la capa
            layer_weight = layer_weights[:, i].view(-1, 1, 1, 1)
            skip_weight = skip_weights[:, i].view(-1, 1, 1, 1)
            
            # Aplicar capa
            layer_out = layer(current)
            
            # Combinar con skip connection adaptativo
            current = skip_weight * current + (1 - skip_weight) * layer_out
            
            # Aplicar peso de capa
            current = layer_weight * current + (1 - layer_weight) * x
        
        return current


# ============================================================================
# 2. DYNAMIC DENSE BLOCK - Densely connected con poda dinámica
# ============================================================================

class DynamicDenseBlock(nn.Module):
    """
    Bloque densamente conectado que puede podar conexiones dinámicamente.
    
    Similar a DenseNet pero con la capacidad de eliminar conexiones
    que no son útiles, reduciendo complejidad computacional.
    """
    
    def __init__(self, num_channels: int, growth_rate: int = 32, num_layers: int = 4):
        super().__init__()
        self.num_channels = num_channels
        self.growth_rate = growth_rate
        self.num_layers = num_layers
        
        # Capas densas
        self.layers = nn.ModuleList()
        current_channels = num_channels
        
        for i in range(num_layers):
            self.layers.append(
                nn.Sequential(
                    nn.Conv2d(current_channels, growth_rate, 3, padding=1),
                    nn.GroupNorm(growth_rate // 4, growth_rate),
                    nn.GELU(),
                )
            )
            current_channels += growth_rate
        
        # Proyección final
        self.final_proj = nn.Conv2d(current_channels, num_channels, 1)
        
        # Controlador de poda (decide qué conexiones mantener)
        self.pruning_controller = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(num_channels, num_layers * num_layers),
            nn.Sigmoid()
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass con poda dinámica.
        
        Args:
            x: Input tensor [B, C, H, W]
            
        Returns:
            Output tensor [B, C, H, W]
        """
        # Determinar matriz de conexiones
        connection_matrix = self.pruning_controller(x)  # [B, num_layers^2]
        connection_matrix = connection_matrix.view(-1, self.num_layers, self.num_layers)
        
        # Aplicar capas con conexiones densas podadas
        features = [x]
        
        for i, layer in enumerate(self.layers):
            # Concatenar features previos con poda
            layer_inputs = []
            for j, feat in enumerate(features):
                if j < len(features):
                    weight = connection_matrix[:, i, j].view(-1, 1, 1, 1)
                    layer_inputs.append(weight * feat)
            
            # Concatenar
            if layer_inputs:
                concat_features = torch.cat(layer_inputs, dim=1)
            else:
                concat_features = x
            
            # Aplicar capa
            new_features = layer(concat_features)
            features.append(new_features)
        
        # Concatenar todas las features
        all_features = torch.cat(features, dim=1)
        
        # Proyectar a dimensión original
        output = self.final_proj(all_features)
        
        return output


# ============================================================================
# 3. NEURAL ODE BLOCK - Profundidad continua
# ============================================================================

class NeuralODEBlock(nn.Module):
    """
    Bloque con profundidad continua usando Neural ODEs.
    
    En lugar de tener un número fijo de capas, la profundidad es continua
    y se determina por integración de una ODE.
    
    Paper: "Neural Ordinary Differential Equations" (Chen et al., 2018)
    """
    
    def __init__(self, num_channels: int):
        super().__init__()
        self.num_channels = num_channels
        
        # Función que define la derivada
        self.odefunc = nn.Sequential(
            nn.Conv2d(num_channels, num_channels, 3, padding=1),
            nn.GroupNorm(num_channels // 4, num_channels),
            nn.GELU(),
            nn.Conv2d(num_channels, num_channels, 3, padding=1),
        )
        
        # Controlador de tiempo de integración
        self.time_controller = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(num_channels, 1),
            nn.Sigmoid()  # Tiempo entre 0 y 1
        )
        
    def forward(self, x: torch.Tensor, num_steps: int = 10) -> torch.Tensor:
        """
        Forward pass con integración de ODE.
        
        Args:
            x: Input tensor [B, C, H, W]
            num_steps: Número de pasos de integración
            
        Returns:
            Output tensor [B, C, H, W]
        """
        # Determinar tiempo de integración
        T = self.time_controller(x)  # [B, 1]
        
        # Integración de Euler
        dt = T / num_steps
        current = x
        
        for step in range(num_steps):
            # Calcular derivada
            dx_dt = self.odefunc(current)
            
            # Paso de Euler
            current = current + dt.view(-1, 1, 1, 1) * dx_dt
        
        return current


# ============================================================================
# 4. ADAPTIVE DEPTH BLOCK - Añade/elimina capas dinámicamente
# ============================================================================

class AdaptiveDepthBlock(nn.Module):
    """
    Bloque que puede añadir o eliminar capas dinámicamente.
    
    La profundidad efectiva se adapta a la complejidad de la entrada.
    """
    
    def __init__(self, num_channels: int, max_depth: int = 10):
        super().__init__()
        self.num_channels = num_channels
        self.max_depth = max_depth
        
        # Pool de capas disponibles
        self.layer_pool = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(num_channels, num_channels, 3, padding=1),
                nn.GroupNorm(num_channels // 4, num_channels),
                nn.GELU(),
            )
            for _ in range(max_depth)
        ])
        
        # Controlador de profundidad
        self.depth_controller = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(num_channels, max_depth),
            nn.Sigmoid()  # Probabilidad de usar cada capa
        )
        
        # Threshold aprendible
        self.threshold = nn.Parameter(torch.tensor(0.5))
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass con profundidad adaptativa.
        
        Args:
            x: Input tensor [B, C, H, W]
            
        Returns:
            Output tensor [B, C, H, W]
        """
        # Determinar qué capas usar
        layer_probs = self.depth_controller(x)  # [B, max_depth]
        
        # Aplicar capas según probabilidades
        current = x
        for i, layer in enumerate(self.layer_pool):
            # Probabilidad de usar esta capa
            prob = layer_probs[:, i].view(-1, 1, 1, 1)
            
            # Aplicar capa con gating
            layer_out = layer(current)
            
            # Usar capa si prob > threshold
            use_layer = (prob > self.threshold.sigmoid()).float()
            current = use_layer * layer_out + (1 - use_layer) * current
        
        return current


# ============================================================================
# 5. FRACTAL BLOCK - Estructura fractal auto-similar
# ============================================================================

class FractalBlock(nn.Module):
    """
    Bloque con estructura fractal auto-similar.
    
    La misma estructura se repite a diferentes escalas, permitiendo
    eficiencia en parámetros y mejor generalización.
    
    Paper: "FractalNet" (Larsson et al., 2016)
    """
    
    def __init__(self, num_channels: int, num_columns: int = 3, depth: int = 3):
        super().__init__()
        self.num_channels = num_channels
        self.num_columns = num_columns
        self.depth = depth
        
        # Crear estructura fractal
        self.columns = nn.ModuleList()
        for col in range(num_columns):
            column_layers = nn.ModuleList()
            for d in range(depth):
                column_layers.append(
                    nn.Sequential(
                        nn.Conv2d(num_channels, num_channels, 3, padding=1),
                        nn.GroupNorm(num_channels // 4, num_channels),
                        nn.GELU(),
                    )
                )
            self.columns.append(column_layers)
        
        # Mezcla de columnas
        self.column_mixer = nn.Conv2d(num_channels * num_columns, num_channels, 1)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass con estructura fractal.
        
        Args:
            x: Input tensor [B, C, H, W]
            
        Returns:
            Output tensor [B, C, H, W]
        """
        # Procesar cada columna
        column_outputs = []
        
        for column in self.columns:
            current = x
            for layer in column:
                current = layer(current)
            column_outputs.append(current)
        
        # Concatenar columnas
        concat = torch.cat(column_outputs, dim=1)
        
        # Mezclar
        output = self.column_mixer(concat)
        
        # Residual connection
        output = output + x
        
        return output


# ============================================================================
# 6. QUANTUM SUPERPOSITION BLOCK - Superposición de arquitecturas
# ============================================================================

class QuantumSuperpositionBlock(nn.Module):
    """
    Bloque que mantiene superposición de múltiples arquitecturas.
    
    Inspirado en computación cuántica, este bloque mantiene múltiples
    "estados" (arquitecturas) simultáneamente y colapsa al óptimo.
    """
    
    def __init__(self, num_channels: int, num_architectures: int = 4):
        super().__init__()
        self.num_channels = num_channels
        self.num_architectures = num_architectures
        
        # Múltiples arquitecturas en superposición
        self.architectures = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(num_channels, num_channels, 3, padding=1),
                nn.GroupNorm(num_channels // 4, num_channels),
                nn.GELU(),
                nn.Conv2d(num_channels, num_channels, 3, padding=1),
            )
            for _ in range(num_architectures)
        ])
        
        # Controlador de colapso (decide qué arquitectura usar)
        self.collapse_controller = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(num_channels, num_architectures),
            nn.Softmax(dim=-1)  # Probabilidades de colapso
        )
        
    def forward(self, x: torch.Tensor, training: bool = True) -> torch.Tensor:
        """
        Forward pass con superposición cuántica.
        
        Args:
            x: Input tensor [B, C, H, W]
            training: Si está en modo entrenamiento (superposición) o inferencia (colapso)
            
        Returns:
            Output tensor [B, C, H, W]
        """
        # Calcular probabilidades de colapso
        collapse_probs = self.collapse_controller(x)  # [B, num_architectures]
        
        if training:
            # En entrenamiento: mantener superposición (weighted sum)
            outputs = []
            for arch in self.architectures:
                outputs.append(arch(x))
            
            # Combinar con pesos
            output = torch.zeros_like(x)
            for i, out in enumerate(outputs):
                weight = collapse_probs[:, i].view(-1, 1, 1, 1)
                output = output + weight * out
        else:
            # En inferencia: colapsar a la arquitectura más probable
            best_arch_idx = collapse_probs.argmax(dim=1)
            
            # Aplicar arquitectura seleccionada
            output = torch.zeros_like(x)
            for b in range(x.size(0)):
                arch_idx = best_arch_idx[b].item()
                output[b] = self.architectures[arch_idx](x[b:b+1])[0]
        
        return output


# ============================================================================
# FACTORY FUNCTION
# ============================================================================

def create_meta_block(block_type: str, num_channels: int, **kwargs) -> nn.Module:
    """
    Factory function para crear meta-bloques.
    
    Args:
        block_type: Tipo de bloque ('adaptive_residual', 'dynamic_dense', 'neural_ode', 
                                     'adaptive_depth', 'fractal', 'quantum')
        num_channels: Número de canales
        **kwargs: Argumentos adicionales específicos del tipo
        
    Returns:
        Meta-bloque instanciado
    """
    blocks = {
        'adaptive_residual': AdaptiveResidualBlock,
        'dynamic_dense': DynamicDenseBlock,
        'neural_ode': NeuralODEBlock,
        'adaptive_depth': AdaptiveDepthBlock,
        'fractal': FractalBlock,
        'quantum': QuantumSuperpositionBlock,
    }
    
    if block_type not in blocks:
        raise ValueError(f"Unknown block type: {block_type}. Available: {list(blocks.keys())}")
    
    return blocks[block_type](num_channels, **kwargs)
