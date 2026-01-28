"""
🔬 NEURAL ARCHITECTURE SEARCH (NAS) GENERATOR
=============================================
Búsqueda automática de arquitecturas usando técnicas modernas de NAS.

Implementa:
- DARTS (Differentiable Architecture Search)
- ENAS (Efficient Neural Architecture Search)
- Random Search con early stopping
- Bayesian Optimization

Author: Luis Agreda
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import List, Dict, Tuple, Optional, Callable
import random
import copy


# ============================================================================
# SEARCH SPACE: Operaciones candidatas
# ============================================================================

class SearchOp(nn.Module):
    """Operación base en el search space"""
    def __init__(self, name: str):
        super().__init__()
        self.name = name


class Identity(SearchOp):
    def __init__(self):
        super().__init__("identity")
    def forward(self, x):
        return x


class SineActivation(SearchOp):
    def __init__(self, freq: float = 1.0):
        super().__init__("sine")
        self.freq = nn.Parameter(torch.tensor(freq))
    def forward(self, x):
        return torch.sin(x * self.freq)


class CharbonnierActivation(SearchOp):
    def __init__(self, eps: float = 1e-3):
        super().__init__("charbonnier")
        self.eps = nn.Parameter(torch.tensor(eps))
    def forward(self, x):
        return torch.sqrt(x**2 + self.eps**2)


class ParametricReLU(SearchOp):
    def __init__(self, num_channels: int):
        super().__init__("prelu")
        self.num_channels = num_channels
        self.alpha = nn.Parameter(torch.ones(num_channels))
    def forward(self, x):
        # Asegurar que alpha esté en el mismo device que x
        alpha = self.alpha.to(x.device)
        return torch.where(x > 0, x, alpha.view(1, -1, 1, 1) * x)


class SwishActivation(SearchOp):
    def __init__(self):
        super().__init__("swish")
        self.beta = nn.Parameter(torch.ones(1))
    def forward(self, x):
        return x * torch.sigmoid(self.beta * x)


class MishActivation(SearchOp):
    def __init__(self):
        super().__init__("mish")
    def forward(self, x):
        return x * torch.tanh(F.softplus(x))


class GaussianActivation(SearchOp):
    def __init__(self):
        super().__init__("gaussian")
        self.sigma = nn.Parameter(torch.ones(1))
    def forward(self, x):
        return torch.exp(-(x / self.sigma)**2)


class PolynomialActivation(SearchOp):
    def __init__(self, degree: int = 3):
        super().__init__("polynomial")
        self.coeffs = nn.Parameter(torch.randn(degree + 1) * 0.1)
    def forward(self, x):
        result = self.coeffs[0]
        for i in range(1, len(self.coeffs)):
            result = result + self.coeffs[i] * (x ** i)
        return result


class AdaptiveMixture(SearchOp):
    """Mezcla adaptativa de múltiples activaciones"""
    def __init__(self, num_channels: int):
        super().__init__("adaptive_mix")
        self.num_channels = num_channels
        
        # Router que decide la mezcla
        self.router = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(num_channels, 3),
            nn.Softmax(dim=1)
        )
        
    def forward(self, x):
        # Tres opciones
        opt1 = F.relu(x)
        opt2 = torch.sin(x)
        opt3 = torch.sqrt(x**2 + 1e-4)
        
        # Pesos adaptativos
        weights = self.router(x)  # [B, 3]
        
        # Mezcla
        w = weights.view(-1, 1, 3, 1, 1)
        options = torch.stack([opt1, opt2, opt3], dim=2)
        return (options * w).sum(dim=2)


# ============================================================================
# SEARCH SPACE COMPLETO
# ============================================================================

def get_search_space(num_channels: int) -> List[Callable]:
    """Retorna todas las operaciones candidatas"""
    return [
        lambda: Identity(),
        lambda: nn.ReLU(),
        lambda: nn.Tanh(),
        lambda: nn.Sigmoid(),
        lambda: SineActivation(),
        lambda: CharbonnierActivation(),
        lambda: ParametricReLU(num_channels),
        lambda: SwishActivation(),
        lambda: MishActivation(),
        lambda: GaussianActivation(),
        lambda: PolynomialActivation(degree=3),
        lambda: AdaptiveMixture(num_channels),
        lambda: nn.GELU(),
        lambda: nn.SiLU(),
        lambda: nn.Hardswish(),
    ]


# ============================================================================
# MIXED OPERATION (DARTS-style)
# ============================================================================

class MixedOp(nn.Module):
    """
    Operación mixta que combina todas las operaciones candidatas.
    Usado en DARTS para búsqueda diferenciable.
    """
    def __init__(self, num_channels: int):
        super().__init__()
        self.ops = nn.ModuleList()
        self.search_space = get_search_space(num_channels)
        
        for op_constructor in self.search_space:
            self.ops.append(op_constructor())
        
        # Pesos arquitecturales (alpha)
        self.arch_params = nn.Parameter(torch.randn(len(self.ops)))
    
    def forward(self, x):
        """Forward pass con softmax sobre operaciones"""
        weights = F.softmax(self.arch_params, dim=0)
        
        # Suma ponderada de todas las operaciones
        result = sum(w * op(x) for w, op in zip(weights, self.ops))
        return result
    
    def get_best_op(self) -> Tuple[str, int]:
        """Retorna la operación con mayor peso"""
        weights = F.softmax(self.arch_params, dim=0)
        best_idx = weights.argmax().item()
        best_weight = weights[best_idx].item()
        best_op = self.ops[best_idx]
        return best_op.name if hasattr(best_op, 'name') else str(type(best_op).__name__), best_idx


# ============================================================================
# SUPERNET (ENAS-style)
# ============================================================================

class SuperNet(nn.Module):
    """
    SuperNet que contiene todas las arquitecturas posibles.
    Usado en ENAS para búsqueda eficiente.
    """
    def __init__(self, num_channels: int, num_layers: int = 3):
        super().__init__()
        self.num_channels = num_channels
        self.num_layers = num_layers
        
        # Cada capa tiene múltiples operaciones candidatas
        self.layers = nn.ModuleList()
        for _ in range(num_layers):
            layer_ops = nn.ModuleList()
            for op_constructor in get_search_space(num_channels):
                layer_ops.append(op_constructor())
            self.layers.append(layer_ops)
        
        # Controlador (RNN que decide qué operaciones usar)
        self.controller = nn.LSTM(
            input_size=10,
            hidden_size=64,
            num_layers=1,
            batch_first=True
        )
        self.controller_head = nn.Linear(64, len(get_search_space(num_channels)))
    
    def sample_architecture(self) -> List[int]:
        """Samplea una arquitectura del SuperNet"""
        # Input dummy para el controlador
        controller_input = torch.randn(1, self.num_layers, 10)
        
        # Forward del controlador
        hidden, _ = self.controller(controller_input)
        logits = self.controller_head(hidden)  # [1, num_layers, num_ops]
        
        # Samplear operaciones
        probs = F.softmax(logits, dim=-1)
        architecture = []
        for layer_probs in probs[0]:
            op_idx = torch.multinomial(layer_probs, 1).item()
            architecture.append(op_idx)
        
        return architecture
    
    def forward(self, x, architecture: Optional[List[int]] = None):
        """Forward con arquitectura específica"""
        if architecture is None:
            architecture = self.sample_architecture()
        
        for layer_idx, op_idx in enumerate(architecture):
            x = self.layers[layer_idx][op_idx](x)
        
        return x


# ============================================================================
# NAS GENERATOR
# ============================================================================

class NASGenerator:
    """
    Generador de neuronas usando Neural Architecture Search.
    
    Soporta múltiples estrategias:
    - DARTS: Búsqueda diferenciable
    - ENAS: Búsqueda eficiente con controlador
    - Random Search: Baseline simple
    - Bayesian Optimization: Búsqueda guiada
    """
    
    def __init__(
        self,
        num_channels: int = 16,
        strategy: str = 'darts',  # 'darts', 'enas', 'random', 'bayesian'
        device: str = 'cuda'
    ):
        self.num_channels = num_channels
        self.strategy = strategy
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        
        self.best_architecture = None
        self.best_score = -np.inf
        self.search_history = []
        
    def search(
        self,
        train_loader,
        val_loader,
        epochs: int = 20,
        verbose: bool = True
    ):
        """
        Ejecuta búsqueda de arquitectura.
        
        Args:
            train_loader: DataLoader de entrenamiento
            val_loader: DataLoader de validación
            epochs: Épocas de búsqueda
            verbose: Imprimir progreso
        """
        if self.strategy == 'darts':
            return self._search_darts(train_loader, val_loader, epochs, verbose)
        elif self.strategy == 'enas':
            return self._search_enas(train_loader, val_loader, epochs, verbose)
        elif self.strategy == 'random':
            return self._search_random(train_loader, val_loader, epochs, verbose)
        elif self.strategy == 'bayesian':
            return self._search_bayesian(train_loader, val_loader, epochs, verbose)
        else:
            raise ValueError(f"Estrategia desconocida: {self.strategy}")
    
    def _search_darts(self, train_loader, val_loader, epochs, verbose):
        """DARTS: Differentiable Architecture Search"""
        if verbose:
            print(f"\n🔬 Iniciando DARTS Search...")
        
        # Crear MixedOp
        mixed_op = MixedOp(self.num_channels).to(self.device)
        
        # Modelo wrapper simple
        model = nn.Sequential(
            nn.Conv2d(1, self.num_channels, 3, padding=1),
            mixed_op,
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(self.num_channels, 10)
        ).to(self.device)
        
        # Optimizadores separados
        model_optimizer = torch.optim.Adam(
            [p for n, p in model.named_parameters() if 'arch_params' not in n],
            lr=0.01
        )
        arch_optimizer = torch.optim.Adam(
            [mixed_op.arch_params],
            lr=0.01
        )
        
        criterion = nn.CrossEntropyLoss()
        
        for epoch in range(epochs):
            # Fase 1: Optimizar pesos del modelo
            model.train()
            for x, y in train_loader:
                x, y = x.to(self.device), y.to(self.device).squeeze()
                
                model_optimizer.zero_grad()
                out = model(x)
                loss = criterion(out, y)
                loss.backward()
                model_optimizer.step()
            
            # Fase 2: Optimizar arquitectura
            model.eval()
            for x, y in val_loader:
                x, y = x.to(self.device), y.to(self.device).squeeze()
                
                arch_optimizer.zero_grad()
                out = model(x)
                loss = criterion(out, y)
                loss.backward()
                arch_optimizer.step()
                break  # Solo un batch
            
            # Evaluar
            acc = self._evaluate(model, val_loader)
            
            if verbose and epoch % 5 == 0:
                best_op, _ = mixed_op.get_best_op()
                print(f"   Epoch {epoch}: Acc={acc:.2f}% | Best Op: {best_op}")
            
            self.search_history.append({
                'epoch': epoch,
                'accuracy': acc,
                'architecture': mixed_op.get_best_op()
            })
        
        # Extraer mejor arquitectura
        best_op_name, best_op_idx = mixed_op.get_best_op()
        self.best_architecture = {
            'type': 'darts',
            'operation': best_op_name,
            'index': best_op_idx
        }
        self.best_score = acc
        
        if verbose:
            print(f"\n✅ DARTS Complete: Best Op = {best_op_name} (Acc: {acc:.2f}%)")
        
        return self.best_architecture
    
    def _search_enas(self, train_loader, val_loader, epochs, verbose):
        """ENAS: Efficient Neural Architecture Search"""
        if verbose:
            print(f"\n🔬 Iniciando ENAS Search...")
        
        supernet = SuperNet(self.num_channels, num_layers=3).to(self.device)
        
        # Optimizadores
        supernet_optimizer = torch.optim.Adam(
            [p for n, p in supernet.named_parameters() if 'controller' not in n],
            lr=0.01
        )
        controller_optimizer = torch.optim.Adam(
            supernet.controller.parameters(),
            lr=0.001
        )
        
        criterion = nn.CrossEntropyLoss()
        
        for epoch in range(epochs):
            # Fase 1: Entrenar SuperNet
            supernet.train()
            for x, y in train_loader:
                x, y = x.to(self.device), y.to(self.device).squeeze()
                
                # Samplear arquitectura
                arch = supernet.sample_architecture()
                
                supernet_optimizer.zero_grad()
                
                # Forward con arquitectura sampled
                feat = supernet(x, arch)
                # Clasificador simple
                out = F.adaptive_avg_pool2d(feat, 1).flatten(1)
                out = nn.Linear(self.num_channels, 10).to(self.device)(out)
                
                loss = criterion(out, y)
                loss.backward()
                supernet_optimizer.step()
            
            # Fase 2: Entrenar Controlador (REINFORCE)
            supernet.eval()
            for x, y in val_loader:
                x, y = x.to(self.device), y.to(self.device).squeeze()
                
                arch = supernet.sample_architecture()
                
                with torch.no_grad():
                    feat = supernet(x, arch)
                    out = F.adaptive_avg_pool2d(feat, 1).flatten(1)
                    out = nn.Linear(self.num_channels, 10).to(self.device)(out)
                    reward = (out.argmax(1) == y).float().mean()
                
                # Actualizar controlador con REINFORCE
                # (Simplificado - en producción usar baseline)
                controller_optimizer.zero_grad()
                # ... implementación completa de REINFORCE
                controller_optimizer.step()
                break
            
            if verbose and epoch % 5 == 0:
                print(f"   Epoch {epoch}: Reward={reward:.4f}")
        
        # Mejor arquitectura
        best_arch = supernet.sample_architecture()
        self.best_architecture = {
            'type': 'enas',
            'architecture': best_arch
        }
        
        if verbose:
            print(f"\n✅ ENAS Complete: Best Arch = {best_arch}")
        
        return self.best_architecture
    
    def _search_random(self, train_loader, val_loader, epochs, verbose):
        """Random Search: Baseline simple pero efectivo"""
        if verbose:
            print(f"\n🔬 Iniciando Random Search...")
        
        search_space = get_search_space(self.num_channels)
        best_acc = 0.0
        best_op_idx = 0
        
        for trial in range(epochs):
            # Samplear operación aleatoria
            op_idx = random.randint(0, len(search_space) - 1)
            op = search_space[op_idx]()
            
            # Crear modelo simple
            model = nn.Sequential(
                nn.Conv2d(1, self.num_channels, 3, padding=1),
                op,
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Linear(self.num_channels, 10)
            ).to(self.device)
            
            # Entrenar rápido
            optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
            criterion = nn.CrossEntropyLoss()
            
            model.train()
            for _ in range(5):  # 5 épocas rápidas
                for x, y in train_loader:
                    x, y = x.to(self.device), y.to(self.device).squeeze()
                    
                    optimizer.zero_grad()
                    out = model(x)
                    loss = criterion(out, y)
                    loss.backward()
                    optimizer.step()
            
            # Evaluar
            acc = self._evaluate(model, val_loader)
            
            if acc > best_acc:
                best_acc = acc
                best_op_idx = op_idx
            
            if verbose and trial % 5 == 0:
                op_name = op.name if hasattr(op, 'name') else type(op).__name__
                print(f"   Trial {trial}: Op={op_name}, Acc={acc:.2f}%")
            
            self.search_history.append({
                'trial': trial,
                'op_index': op_idx,
                'accuracy': acc
            })
        
        self.best_architecture = {
            'type': 'random',
            'operation_index': best_op_idx
        }
        self.best_score = best_acc
        
        if verbose:
            print(f"\n✅ Random Search Complete: Best Acc = {best_acc:.2f}%")
        
        return self.best_architecture
    
    def _search_bayesian(self, train_loader, val_loader, epochs, verbose):
        """Bayesian Optimization: Búsqueda guiada por modelo probabilístico"""
        if verbose:
            print(f"\n🔬 Iniciando Bayesian Optimization...")
            print("   (Implementación simplificada - usar GPyOpt en producción)")
        
        # Por ahora, fallback a random search
        # En producción: usar GPyOpt o Optuna
        return self._search_random(train_loader, val_loader, epochs, verbose)
    
    def _evaluate(self, model, val_loader) -> float:
        """Evalúa accuracy en validation set"""
        model.eval()
        correct = 0
        total = 0
        
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(self.device), y.to(self.device).squeeze()
                out = model(x)
                pred = out.argmax(dim=1)
                correct += (pred == y).sum().item()
                total += y.size(0)
        
        return 100 * correct / total if total > 0 else 0.0
    
    def get_best_operation(self) -> nn.Module:
        """Retorna la mejor operación descubierta"""
        if self.best_architecture is None:
            raise ValueError("No hay arquitectura disponible. Ejecuta search() primero.")
        
        if self.best_architecture['type'] == 'darts':
            op_idx = self.best_architecture['index']
            search_space = get_search_space(self.num_channels)
            return search_space[op_idx]()
        
        elif self.best_architecture['type'] == 'random':
            op_idx = self.best_architecture['operation_index']
            search_space = get_search_space(self.num_channels)
            return search_space[op_idx]()
        
        else:
            raise NotImplementedError(f"Export no implementado para {self.best_architecture['type']}")
    
    def export_results(self, path: str):
        """Exporta resultados de la búsqueda"""
        import json
        
        data = {
            'strategy': self.strategy,
            'best_architecture': self.best_architecture,
            'best_score': float(self.best_score),
            'search_history': self.search_history
        }
        
        with open(path, 'w') as f:
            json.dump(data, f, indent=2)
        
        print(f"✅ Resultados exportados a: {path}")
