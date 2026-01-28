"""
🧬 META-NEURONAS REVOLUCIONARIAS
=================================
Neuronas avanzadas que van más allá de las funciones de activación tradicionales.

Incluye:
1. LiquidNeuron: Con ecuaciones diferenciales ordinarias (ODEs)
2. HyperNeuron: Genera pesos dinámicamente para otras neuronas
3. AttentionNeuron: Con mecanismos de atención multi-cabeza
4. MemoryNeuron: Con memoria externa direccionable (NTM-style)
5. RecursiveNeuron: Puede llamarse a sí misma recursivamente
6. CapsuleNeuron: Neurona tipo cápsula con routing dinámico

Estas neuronas permiten crear arquitecturas mucho más expresivas y profundas.

Author: Luis Agreda
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, List
import math


# ============================================================================
# 1. LIQUID NEURON - Con ODEs para dinámicas temporales
# ============================================================================

class LiquidNeuron(nn.Module):
    """
    Neurona Líquida basada en Liquid Time-Constant Networks.
    
    Modela dinámicas temporales usando ecuaciones diferenciales ordinarias (ODEs).
    Permite capturar dependencias temporales complejas y no lineales.
    
    Paper: "Liquid Time-constant Networks" (Hasani et al., 2021)
    """
    
    def __init__(self, num_channels: int, time_constant: float = 1.0):
        super().__init__()
        self.num_channels = num_channels
        self.time_constant = time_constant
        
        # Parámetros de la ODE
        self.W_in = nn.Parameter(torch.randn(num_channels, num_channels) * 0.1)
        self.W_rec = nn.Parameter(torch.randn(num_channels, num_channels) * 0.1)
        self.bias = nn.Parameter(torch.zeros(num_channels))
        
        # Time constants aprendibles por canal
        self.tau = nn.Parameter(torch.ones(num_channels) * time_constant)
        
        # Estado interno (memoria)
        self.register_buffer('state', torch.zeros(1, num_channels))
        
    def forward(self, x: torch.Tensor, dt: float = 0.1) -> torch.Tensor:
        """
        Forward pass con integración de ODE.
        
        Args:
            x: Input tensor [B, C, H, W] o [B, C]
            dt: Paso de tiempo para integración
            
        Returns:
            Output tensor con misma forma que input
        """
        original_shape = x.shape
        
        # Flatten spatial dimensions si es 4D
        if x.dim() == 4:
            B, C, H, W = x.shape
            x = x.view(B, C, -1).mean(dim=2)  # Global average pooling
        
        # Actualizar estado con batch size correcto
        if self.state.size(0) != x.size(0):
            self.state = self.state.expand(x.size(0), -1).contiguous()
        
        # Ecuación diferencial: dx/dt = (-x + f(W_in*input + W_rec*x + b)) / tau
        input_contrib = F.linear(x, self.W_in)
        recurrent_contrib = F.linear(self.state, self.W_rec)
        
        # Función de activación no lineal
        f_x = torch.tanh(input_contrib + recurrent_contrib + self.bias)
        
        # Integración de Euler
        dx_dt = (-self.state + f_x) / (self.tau.abs() + 1e-6)
        new_state = self.state + dt * dx_dt
        
        # Actualizar estado
        self.state = new_state.detach()
        
        # Reshape back si era 4D
        if len(original_shape) == 4:
            output = new_state.view(B, C, 1, 1).expand(-1, -1, H, W)
        else:
            output = new_state
        
        return output
    
    def reset_state(self):
        """Resetea el estado interno"""
        self.state.zero_()


# ============================================================================
# 2. HYPER NEURON - Genera pesos dinámicamente
# ============================================================================

class HyperNeuron(nn.Module):
    """
    Hyper-Neurona que genera pesos dinámicamente para otras neuronas.
    
    En lugar de tener pesos fijos, esta neurona genera pesos basándose
    en el contexto de la entrada, permitiendo adaptación dinámica.
    
    Paper: "HyperNetworks" (Ha et al., 2016)
    """
    
    def __init__(self, num_channels: int, hidden_dim: int = 64):
        super().__init__()
        self.num_channels = num_channels
        self.hidden_dim = hidden_dim
        
        # Red que genera pesos
        self.weight_generator = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(num_channels, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_channels * num_channels),
        )
        
        # Bias aprendible
        self.bias = nn.Parameter(torch.zeros(num_channels))
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass con pesos generados dinámicamente.
        
        Args:
            x: Input tensor [B, C, H, W]
            
        Returns:
            Output tensor [B, C, H, W]
        """
        B, C, H, W = x.shape
        
        # Generar pesos basados en el input
        weights = self.weight_generator(x)  # [B, C*C]
        weights = weights.view(B, C, C)  # [B, C, C]
        
        # Aplicar transformación con pesos generados
        x_flat = x.view(B, C, -1)  # [B, C, H*W]
        
        # Batch matrix multiplication
        output = torch.bmm(weights, x_flat)  # [B, C, H*W]
        output = output.view(B, C, H, W)
        
        # Añadir bias y activación
        output = output + self.bias.view(1, -1, 1, 1)
        output = F.gelu(output)
        
        return output


# ============================================================================
# 3. ATTENTION NEURON - Con atención multi-cabeza
# ============================================================================

class AttentionNeuron(nn.Module):
    """
    Neurona con mecanismo de atención multi-cabeza.
    
    Permite que la neurona "atienda" a diferentes partes de la entrada,
    similar a los Transformers pero a nivel de neurona individual.
    
    Paper: "Attention is All You Need" (Vaswani et al., 2017)
    """
    
    def __init__(self, num_channels: int, num_heads: int = 4):
        super().__init__()
        self.num_channels = num_channels
        self.num_heads = num_heads
        self.head_dim = num_channels // num_heads
        
        assert num_channels % num_heads == 0, "num_channels must be divisible by num_heads"
        
        # Proyecciones Q, K, V
        self.q_proj = nn.Conv2d(num_channels, num_channels, 1)
        self.k_proj = nn.Conv2d(num_channels, num_channels, 1)
        self.v_proj = nn.Conv2d(num_channels, num_channels, 1)
        
        # Proyección de salida
        self.out_proj = nn.Conv2d(num_channels, num_channels, 1)
        
        # Layer norm
        self.norm = nn.GroupNorm(num_heads, num_channels)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass con atención multi-cabeza.
        
        Args:
            x: Input tensor [B, C, H, W]
            
        Returns:
            Output tensor [B, C, H, W]
        """
        B, C, H, W = x.shape
        
        # Proyectar a Q, K, V
        q = self.q_proj(x)  # [B, C, H, W]
        k = self.k_proj(x)
        v = self.v_proj(x)
        
        # Reshape para multi-head attention
        q = q.view(B, self.num_heads, self.head_dim, H * W)  # [B, heads, head_dim, HW]
        k = k.view(B, self.num_heads, self.head_dim, H * W)
        v = v.view(B, self.num_heads, self.head_dim, H * W)
        
        # Attention scores
        scores = torch.matmul(q.transpose(-2, -1), k) / math.sqrt(self.head_dim)  # [B, heads, HW, HW]
        attn = F.softmax(scores, dim=-1)
        
        # Apply attention to values
        out = torch.matmul(v, attn.transpose(-2, -1))  # [B, heads, head_dim, HW]
        
        # Reshape back
        out = out.view(B, C, H, W)
        
        # Output projection
        out = self.out_proj(out)
        
        # Residual connection + norm
        out = self.norm(x + out)
        
        return out


# ============================================================================
# 4. MEMORY NEURON - Con memoria externa (NTM-style)
# ============================================================================

class MemoryNeuron(nn.Module):
    """
    Neurona con memoria externa direccionable.
    
    Inspirada en Neural Turing Machines, esta neurona puede leer y escribir
    en una memoria externa, permitiendo almacenar y recuperar información.
    
    Paper: "Neural Turing Machines" (Graves et al., 2014)
    """
    
    def __init__(self, num_channels: int, memory_size: int = 128, memory_dim: int = 64):
        super().__init__()
        self.num_channels = num_channels
        self.memory_size = memory_size
        self.memory_dim = memory_dim
        
        # Memoria externa
        self.register_buffer('memory', torch.zeros(memory_size, memory_dim))
        
        # Controlador (genera direcciones de lectura/escritura)
        self.controller = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(num_channels, 128),
            nn.ReLU(),
        )
        
        # Cabezales de lectura/escritura
        self.read_head = nn.Linear(128, memory_dim)
        self.write_head = nn.Linear(128, memory_dim)
        self.erase_head = nn.Linear(128, memory_dim)
        
        # Generador de direcciones
        self.address_gen = nn.Linear(128, memory_size)
        
        # Proyección de salida
        self.output_proj = nn.Linear(memory_dim, num_channels)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass con lectura/escritura de memoria.
        
        Args:
            x: Input tensor [B, C, H, W]
            
        Returns:
            Output tensor [B, C, H, W]
        """
        B, C, H, W = x.shape
        
        # Generar señales de control
        control = self.controller(x)  # [B, 128]
        
        # Generar direcciones (atención sobre memoria)
        addresses = F.softmax(self.address_gen(control), dim=-1)  # [B, memory_size]
        
        # Leer de memoria
        read_vector = self.read_head(control)  # [B, memory_dim]
        memory_read = torch.matmul(addresses.unsqueeze(1), self.memory.unsqueeze(0))  # [B, 1, memory_dim]
        memory_read = memory_read.squeeze(1)  # [B, memory_dim]
        
        # Combinar lectura con vector de lectura
        combined = memory_read + read_vector
        
        # Escribir en memoria
        write_vector = self.write_head(control)  # [B, memory_dim]
        erase_vector = torch.sigmoid(self.erase_head(control))  # [B, memory_dim]
        
        # Actualizar memoria (promedio sobre batch para estabilidad)
        write_weights = addresses.mean(dim=0, keepdim=True)  # [1, memory_size]
        erase_weights = erase_vector.mean(dim=0, keepdim=True)  # [1, memory_dim]
        write_content = write_vector.mean(dim=0, keepdim=True)  # [1, memory_dim]
        
        # Erase + Write
        self.memory = self.memory * (1 - write_weights.t() @ erase_weights)
        self.memory = self.memory + write_weights.t() @ write_content
        
        # Proyectar a output
        output = self.output_proj(combined)  # [B, C]
        output = output.view(B, C, 1, 1).expand(-1, -1, H, W)
        
        return output
    
    def reset_memory(self):
        """Resetea la memoria externa"""
        self.memory.zero_()


# ============================================================================
# 5. RECURSIVE NEURON - Puede llamarse a sí misma
# ============================================================================

class RecursiveNeuron(nn.Module):
    """
    Neurona recursiva que puede procesarse a sí misma múltiples veces.
    
    Permite crear jerarquías de representaciones aplicando la misma
    transformación recursivamente.
    """
    
    def __init__(self, num_channels: int, max_depth: int = 3):
        super().__init__()
        self.num_channels = num_channels
        self.max_depth = max_depth
        
        # Transformación base
        self.transform = nn.Sequential(
            nn.Conv2d(num_channels, num_channels, 3, padding=1),
            nn.GroupNorm(num_channels // 4, num_channels),
            nn.GELU(),
        )
        
        # Controlador de profundidad (decide cuántas veces recursionar)
        self.depth_controller = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(num_channels, max_depth),
            nn.Softmax(dim=-1)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass recursivo.
        
        Args:
            x: Input tensor [B, C, H, W]
            
        Returns:
            Output tensor [B, C, H, W]
        """
        # Determinar profundidad de recursión
        depth_weights = self.depth_controller(x)  # [B, max_depth]
        
        # Aplicar transformación recursivamente
        outputs = []
        current = x
        
        for d in range(self.max_depth):
            current = self.transform(current)
            outputs.append(current)
        
        # Combinar outputs con pesos de profundidad
        output = torch.zeros_like(x)
        for d, out in enumerate(outputs):
            weight = depth_weights[:, d].view(-1, 1, 1, 1)
            output = output + weight * out
        
        return output


# ============================================================================
# 6. CAPSULE NEURON - Con routing dinámico
# ============================================================================

class CapsuleNeuron(nn.Module):
    """
    Neurona tipo cápsula con routing dinámico.
    
    Representa entidades como vectores en lugar de escalares,
    preservando información de pose y jerarquía.
    
    Paper: "Dynamic Routing Between Capsules" (Sabour et al., 2017)
    """
    
    def __init__(self, num_channels: int, capsule_dim: int = 8, num_iterations: int = 3):
        super().__init__()
        self.num_channels = num_channels
        self.capsule_dim = capsule_dim
        self.num_capsules = num_channels // capsule_dim
        self.num_iterations = num_iterations
        
        assert num_channels % capsule_dim == 0, "num_channels must be divisible by capsule_dim"
        
        # Transformación de cápsulas
        self.W = nn.Parameter(torch.randn(self.num_capsules, self.num_capsules, capsule_dim, capsule_dim) * 0.1)
        
    def squash(self, x: torch.Tensor) -> torch.Tensor:
        """Función de activación squash para cápsulas"""
        norm = torch.norm(x, dim=-1, keepdim=True)
        return (norm ** 2 / (1 + norm ** 2)) * (x / (norm + 1e-8))
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass con routing dinámico.
        
        Args:
            x: Input tensor [B, C, H, W]
            
        Returns:
            Output tensor [B, C, H, W]
        """
        B, C, H, W = x.shape
        
        # Reshape a cápsulas
        x = x.view(B, self.num_capsules, self.capsule_dim, H, W)
        x = x.permute(0, 3, 4, 1, 2)  # [B, H, W, num_capsules, capsule_dim]
        
        # Flatten spatial
        x = x.reshape(B * H * W, self.num_capsules, self.capsule_dim)
        
        # Transformar cápsulas
        u = torch.einsum('bic,ijcd->bjd', x, self.W)  # [B*H*W, num_capsules, capsule_dim]
        
        # Dynamic routing
        b = torch.zeros(B * H * W, self.num_capsules, self.num_capsules, device=x.device)
        
        for iteration in range(self.num_iterations):
            # Softmax sobre cápsulas de salida
            c = F.softmax(b, dim=2)  # [B*H*W, num_capsules, num_capsules]
            
            # Weighted sum
            s = torch.einsum('bij,bjd->bid', c, u)  # [B*H*W, num_capsules, capsule_dim]
            
            # Squash
            v = self.squash(s)
            
            # Update routing logits
            if iteration < self.num_iterations - 1:
                agreement = torch.einsum('bjd,bid->bij', u, v)
                b = b + agreement
        
        # Reshape back
        output = v.view(B, H, W, self.num_capsules, self.capsule_dim)
        output = output.permute(0, 3, 4, 1, 2)  # [B, num_capsules, capsule_dim, H, W]
        output = output.reshape(B, C, H, W)
        
        return output


# ============================================================================
# FACTORY FUNCTION
# ============================================================================

def create_meta_neuron(neuron_type: str, num_channels: int, **kwargs) -> nn.Module:
    """
    Factory function para crear meta-neuronas.
    
    Args:
        neuron_type: Tipo de neurona ('liquid', 'hyper', 'attention', 'memory', 'recursive', 'capsule')
        num_channels: Número de canales
        **kwargs: Argumentos adicionales específicos del tipo
        
    Returns:
        Meta-neurona instanciada
    """
    neurons = {
        'liquid': LiquidNeuron,
        'hyper': HyperNeuron,
        'attention': AttentionNeuron,
        'memory': MemoryNeuron,
        'recursive': RecursiveNeuron,
        'capsule': CapsuleNeuron,
    }
    
    if neuron_type not in neurons:
        raise ValueError(f"Unknown neuron type: {neuron_type}. Available: {list(neurons.keys())}")
    
    return neurons[neuron_type](num_channels, **kwargs)
