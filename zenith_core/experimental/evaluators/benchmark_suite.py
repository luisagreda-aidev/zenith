"""
🧪 BENCHMARK SUITE - VERSIÓN UNIVERSAL
=======================================
Suite estandarizada que funciona con CUALQUIER tipo de neurona:
- Neuronas genéticas (CompiledNeuron)
- Neuronas NAS
- OmniNeuron
- Activaciones estándar

Maneja automáticamente:
- Diferentes dimensiones (1D, 2D, 3D, 4D)
- Diferentes números de canales
- Diferentes arquitecturas

Author: Luis Agreda
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional
import time
import math


class UniversalWrapper(nn.Module):
    """Wrapper que adapta cualquier neurona a cualquier dimensión"""
    
    def __init__(self, neuron: nn.Module, target_dim: int = 2):
        super().__init__()
        self.neuron = neuron
        self.target_dim = target_dim
        
    def forward(self, x):
        original_shape = x.shape
        
        # Si la neurona espera 4D pero tenemos 2D, expandir
        if x.dim() == 2 and hasattr(self.neuron, 'norm'):
            # Expandir a 4D: [B, C] -> [B, C, 1, 1]
            x = x.unsqueeze(-1).unsqueeze(-1)
            y = self.neuron(x)
            # Volver a 2D: [B, C, 1, 1] -> [B, C]
            y = y.squeeze(-1).squeeze(-1)
            return y
        else:
            return self.neuron(x)


class BenchmarkSuite:
    """
    Suite completa de benchmarks para evaluar neuronas.
    
    Cada test retorna un score 0-100 y métricas detalladas.
    """
    
    def __init__(self, device: str = 'cuda'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.results = {}
        
    def run_all(self, neuron: nn.Module, verbose: bool = True) -> Dict:
        """
        Ejecuta todos los benchmarks.
        
        Args:
            neuron: Módulo de neurona a evaluar
            verbose: Imprimir progreso
            
        Returns:
            Dict con scores y métricas de todos los tests
        """
        if verbose:
            print("\n🧪 EJECUTANDO BENCHMARK SUITE")
            print("=" * 60)
        
        results = {}
        
        # Test 1: Gradient Health
        if verbose:
            print("\n[1/6] Gradient Health Test...")
        results['gradient_health'] = self.test_gradient_health(neuron)
        
        # Test 2: Expressiveness
        if verbose:
            print("[2/6] Expressiveness Test...")
        results['expressiveness'] = self.test_expressiveness(neuron)
        
        # Test 3: Training Speed
        if verbose:
            print("[3/6] Training Speed Test...")
        results['training_speed'] = self.test_training_speed(neuron)
        
        # Test 4: Generalization
        if verbose:
            print("[4/6] Generalization Test...")
        results['generalization'] = self.test_generalization(neuron)
        
        # Test 5: Robustness
        if verbose:
            print("[5/6] Robustness Test...")
        results['robustness'] = self.test_robustness(neuron)
        
        # Test 6: Computational Cost
        if verbose:
            print("[6/6] Computational Cost Test...")
        results['computational_cost'] = self.test_computational_cost(neuron)
        
        # Score agregado
        scores = [r['score'] for r in results.values()]
        results['aggregate_score'] = np.mean(scores)
        
        if verbose:
            print("\n" + "=" * 60)
            print(f"📊 AGGREGATE SCORE: {results['aggregate_score']:.2f}/100")
            print("=" * 60)
            for test_name, test_result in results.items():
                if test_name != 'aggregate_score':
                    print(f"   {test_name:20s}: {test_result['score']:5.2f}/100")
        
        self.results = results
        return results
    
    def _clone_neuron(self, neuron: nn.Module, num_channels: int) -> nn.Module:
        """Clona neurona con número de canales específico"""
        if hasattr(neuron, 'genome'):
            from zenith_core.experimental.generators.genetic_generator import CompiledNeuron
            return CompiledNeuron(neuron.genome, num_channels=num_channels).to(self.device)
        else:
            return neuron
    
    # ========================================================================
    # TEST 1: GRADIENT HEALTH
    # ========================================================================
    
    def test_gradient_health(self, neuron: nn.Module) -> Dict:
        """Evalúa la salud del flujo de gradientes."""
        try:
            num_channels = getattr(neuron, 'num_channels', 16)
            
            # Crear red profunda (20 capas)
            layers = []
            for i in range(20):
                layers.append(nn.Conv2d(num_channels, num_channels, 3, padding=1))
                layers.append(self._clone_neuron(neuron, num_channels))
            
            model = nn.Sequential(*layers).to(self.device)
            
            # Input aleatorio
            x = torch.randn(8, num_channels, 28, 28, device=self.device, requires_grad=True)
            
            # Forward + Backward
            y = model(x)
            loss = y.mean()
            loss.backward()
            
            grad = x.grad
            
            if grad is None or torch.isnan(grad).any() or torch.isinf(grad).any():
                return {'score': 0.0, 'status': 'FAILED', 'reason': 'NaN or Inf gradients'}
            
            grad_mean = grad.abs().mean().item()
            grad_std = grad.std().item()
            grad_max = grad.abs().max().item()
            
            # Scoring
            score = 100.0
            mean_penalty = abs(math.log(grad_mean + 1e-6)) * 10
            score -= min(mean_penalty, 40)
            variance_penalty = grad_std * 5
            score -= min(variance_penalty, 30)
            
            if grad_mean < 1e-4:
                score -= 20
            if grad_max > 100:
                score -= 20
            
            score = max(0, score)
            status = 'EXCELLENT' if score > 80 else 'GOOD' if score > 60 else 'POOR'
            
            return {
                'score': score,
                'status': status,
                'metrics': {
                    'grad_mean': grad_mean,
                    'grad_std': grad_std,
                    'grad_max': grad_max
                }
            }
            
        except Exception as e:
            return {'score': 0.0, 'status': 'ERROR', 'reason': str(e)}
    
    # ========================================================================
    # TEST 2: EXPRESSIVENESS
    # ========================================================================
    
    def test_expressiveness(self, neuron: nn.Module) -> Dict:
        """Evalúa capacidad de aproximar funciones complejas."""
        try:
            scores = []
            
            # Test 2.1: XOR
            xor_acc = self._test_xor(neuron)
            scores.append(xor_acc)
            
            # Test 2.2: Spiral
            spiral_acc = self._test_spiral(neuron)
            scores.append(spiral_acc)
            
            # Test 2.3: Sine Wave
            sine_mse = self._test_sine_wave(neuron)
            sine_score = max(0, 100 - sine_mse * 100)
            scores.append(sine_score)
            
            avg_score = np.mean(scores)
            
            return {
                'score': avg_score,
                'status': 'PASS' if avg_score > 70 else 'FAIL',
                'metrics': {
                    'xor_accuracy': xor_acc,
                    'spiral_accuracy': spiral_acc,
                    'sine_mse': sine_mse
                }
            }
            
        except Exception as e:
            return {'score': 0.0, 'status': 'ERROR', 'reason': str(e)}
    
    def _test_xor(self, neuron: nn.Module) -> float:
        """Test XOR con wrapper universal"""
        wrapped_neuron = UniversalWrapper(neuron, target_dim=2)
        
        model = nn.Sequential(
            nn.Linear(2, 16),
            wrapped_neuron,
            nn.Linear(16, 2)
        ).to(self.device)
        
        x = torch.tensor([[0,0], [0,1], [1,0], [1,1]], dtype=torch.float32).to(self.device)
        y = torch.tensor([0, 1, 1, 0], dtype=torch.long).to(self.device)
        
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        criterion = nn.CrossEntropyLoss()
        
        for _ in range(200):
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            if torch.isnan(loss):
                return 0.0
            loss.backward()
            optimizer.step()
        
        with torch.no_grad():
            pred = model(x).argmax(1)
            acc = (pred == y).float().mean().item() * 100
        
        return acc
    
    def _test_spiral(self, neuron: nn.Module) -> float:
        """Test Spiral con wrapper universal"""
        wrapped_neuron = UniversalWrapper(neuron, target_dim=2)
        
        # Generar spiral
        n = 100
        theta = np.sqrt(np.random.rand(n)) * 2 * np.pi
        r_a = 2 * theta + np.pi
        x_a = np.cos(theta) * r_a
        y_a = np.sin(theta) * r_a
        
        r_b = -2 * theta - np.pi
        x_b = np.cos(theta) * r_b
        y_b = np.sin(theta) * r_b
        
        x = np.concatenate([np.stack([x_a, y_a], 1), np.stack([x_b, y_b], 1)])
        y = np.concatenate([np.zeros(n), np.ones(n)])
        
        x = torch.tensor(x, dtype=torch.float32).to(self.device)
        y = torch.tensor(y, dtype=torch.long).to(self.device)
        
        model = nn.Sequential(
            nn.Linear(2, 32),
            wrapped_neuron,
            nn.Linear(32, 32),
            wrapped_neuron,
            nn.Linear(32, 2)
        ).to(self.device)
        
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        criterion = nn.CrossEntropyLoss()
        
        for _ in range(100):
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            if torch.isnan(loss):
                return 0.0
            loss.backward()
            optimizer.step()
        
        with torch.no_grad():
            pred = model(x).argmax(1)
            acc = (pred == y).float().mean().item() * 100
        
        return acc
    
    def _test_sine_wave(self, neuron: nn.Module) -> float:
        """Test Sine Wave con wrapper universal"""
        wrapped_neuron = UniversalWrapper(neuron, target_dim=2)
        
        x = torch.linspace(-np.pi, np.pi, 100).view(-1, 1).to(self.device)
        y = torch.sin(x * 2)
        
        model = nn.Sequential(
            nn.Linear(1, 32),
            wrapped_neuron,
            nn.Linear(32, 1)
        ).to(self.device)
        
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        
        for _ in range(200):
            optimizer.zero_grad()
            out = model(x)
            loss = F.mse_loss(out, y)
            if torch.isnan(loss):
                return 100.0
            loss.backward()
            optimizer.step()
        
        with torch.no_grad():
            pred = model(x)
            mse = F.mse_loss(pred, y).item()
        
        return mse
    
    # ========================================================================
    # TEST 3: TRAINING SPEED
    # ========================================================================
    
    def test_training_speed(self, neuron: nn.Module) -> Dict:
        """Evalúa velocidad de convergencia."""
        try:
            num_channels = getattr(neuron, 'num_channels', 16)
            neuron_16 = self._clone_neuron(neuron, 16)
            neuron_32 = self._clone_neuron(neuron, 32)
            
            model = nn.Sequential(
                nn.Conv2d(1, 16, 3, padding=1),
                neuron_16,
                nn.MaxPool2d(2),
                nn.Conv2d(16, 32, 3, padding=1),
                neuron_32,
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Linear(32, 10)
            ).to(self.device)
            
            x_train = torch.randn(1000, 1, 28, 28).to(self.device)
            y_train = torch.randint(0, 10, (1000,)).to(self.device)
            
            optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
            criterion = nn.CrossEntropyLoss()
            
            epochs_to_90 = None
            max_epochs = 50
            
            for epoch in range(max_epochs):
                model.train()
                optimizer.zero_grad()
                out = model(x_train)
                loss = criterion(out, y_train)
                
                if torch.isnan(loss):
                    return {'score': 0.0, 'status': 'ERROR', 'reason': 'NaN loss'}
                
                loss.backward()
                optimizer.step()
                
                model.eval()
                with torch.no_grad():
                    pred = model(x_train).argmax(1)
                    acc = (pred == y_train).float().mean().item() * 100
                
                if acc >= 90 and epochs_to_90 is None:
                    epochs_to_90 = epoch + 1
                    break
            
            if epochs_to_90 is None:
                epochs_to_90 = max_epochs
                final_acc = acc
            else:
                final_acc = 90.0
            
            score = max(0, 100 - (epochs_to_90 / max_epochs) * 100)
            
            return {
                'score': score,
                'status': 'FAST' if epochs_to_90 < 20 else 'SLOW',
                'metrics': {
                    'epochs_to_90': epochs_to_90,
                    'final_accuracy': final_acc
                }
            }
            
        except Exception as e:
            return {'score': 0.0, 'status': 'ERROR', 'reason': str(e)}
    
    # ========================================================================
    # TEST 4: GENERALIZATION
    # ========================================================================
    
    def test_generalization(self, neuron: nn.Module) -> Dict:
        """Evalúa capacidad de generalización."""
        try:
            neuron_16 = self._clone_neuron(neuron, 16)
            
            model = nn.Sequential(
                nn.Conv2d(1, 16, 3, padding=1),
                neuron_16,
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Linear(16, 10)
            ).to(self.device)
            
            x_train = torch.randn(500, 1, 28, 28).to(self.device)
            y_train = torch.randint(0, 10, (500,)).to(self.device)
            
            x_test = torch.randn(200, 1, 28, 28).to(self.device) * 1.5
            y_test = torch.randint(0, 10, (200,)).to(self.device)
            
            optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
            criterion = nn.CrossEntropyLoss()
            
            for _ in range(30):
                model.train()
                optimizer.zero_grad()
                out = model(x_train)
                loss = criterion(out, y_train)
                
                if torch.isnan(loss):
                    return {'score': 0.0, 'status': 'ERROR', 'reason': 'NaN loss'}
                
                loss.backward()
                optimizer.step()
            
            model.eval()
            with torch.no_grad():
                train_acc = (model(x_train).argmax(1) == y_train).float().mean().item() * 100
                test_acc = (model(x_test).argmax(1) == y_test).float().mean().item() * 100
            
            gap = train_acc - test_acc
            score = max(0, 100 - gap * 2)
            
            return {
                'score': score,
                'status': 'GOOD' if gap < 10 else 'OVERFITTING',
                'metrics': {
                    'train_accuracy': train_acc,
                    'test_accuracy': test_acc,
                    'generalization_gap': gap
                }
            }
            
        except Exception as e:
            return {'score': 0.0, 'status': 'ERROR', 'reason': str(e)}
    
    # ========================================================================
    # TEST 5: ROBUSTNESS
    # ========================================================================
    
    def test_robustness(self, neuron: nn.Module) -> Dict:
        """Evalúa robustez ante ruido."""
        try:
            neuron_16 = self._clone_neuron(neuron, 16)
            
            model = nn.Sequential(
                nn.Conv2d(1, 16, 3, padding=1),
                neuron_16,
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Linear(16, 10)
            ).to(self.device)
            
            x_clean = torch.randn(200, 1, 28, 28).to(self.device)
            y = torch.randint(0, 10, (200,)).to(self.device)
            
            optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
            criterion = nn.CrossEntropyLoss()
            
            for _ in range(20):
                optimizer.zero_grad()
                out = model(x_clean)
                loss = criterion(out, y)
                
                if torch.isnan(loss):
                    return {'score': 0.0, 'status': 'ERROR', 'reason': 'NaN loss'}
                
                loss.backward()
                optimizer.step()
            
            model.eval()
            noise_levels = [0.0, 0.1, 0.3, 0.5, 1.0]
            accuracies = []
            
            with torch.no_grad():
                for noise in noise_levels:
                    x_noisy = x_clean + torch.randn_like(x_clean) * noise
                    pred = model(x_noisy).argmax(1)
                    acc = (pred == y).float().mean().item() * 100
                    accuracies.append(acc)
            
            degradation = accuracies[0] - accuracies[-1]
            score = max(0, 100 - degradation)
            
            return {
                'score': score,
                'status': 'ROBUST' if degradation < 20 else 'FRAGILE',
                'metrics': {
                    'clean_accuracy': accuracies[0],
                    'noisy_accuracy': accuracies[-1],
                    'degradation': degradation,
                    'accuracy_curve': accuracies
                }
            }
            
        except Exception as e:
            return {'score': 0.0, 'status': 'ERROR', 'reason': str(e)}
    
    # ========================================================================
    # TEST 6: COMPUTATIONAL COST
    # ========================================================================
    
    def test_computational_cost(self, neuron: nn.Module) -> Dict:
        """Evalúa costo computacional."""
        try:
            neuron_16 = self._clone_neuron(neuron, 16)
            
            model = nn.Sequential(
                nn.Conv2d(1, 16, 3, padding=1),
                neuron_16,
                nn.AdaptiveAvgPool2d(1)
            ).to(self.device)
            
            x = torch.randn(32, 1, 28, 28).to(self.device)
            
            # Warmup
            for _ in range(10):
                _ = model(x)
            
            # Medir latencia
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            
            start = time.time()
            for _ in range(100):
                _ = model(x)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            end = time.time()
            
            latency_ms = (end - start) / 100 * 1000
            throughput = 32 * 100 / (end - start)
            
            # Medir memoria
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
                _ = model(x)
                memory_mb = torch.cuda.max_memory_allocated() / 1024**2
            else:
                memory_mb = 0
            
            latency_score = max(0, 100 - latency_ms * 10)
            memory_score = max(0, 100 - memory_mb)
            score = (latency_score + memory_score) / 2
            
            return {
                'score': score,
                'status': 'EFFICIENT' if latency_ms < 5 else 'SLOW',
                'metrics': {
                    'latency_ms': latency_ms,
                    'throughput': throughput,
                    'memory_mb': memory_mb
                }
            }
            
        except Exception as e:
            return {'score': 0.0, 'status': 'ERROR', 'reason': str(e)}
    
    def export_results(self, path: str):
        """Exporta resultados a JSON"""
        import json
        
        serializable_results = {}
        for test_name, test_data in self.results.items():
            serializable_results[test_name] = {}
            for key, value in test_data.items():
                if isinstance(value, (int, float, str, bool, list, dict)):
                    serializable_results[test_name][key] = value
                elif isinstance(value, np.ndarray):
                    serializable_results[test_name][key] = value.tolist()
                else:
                    serializable_results[test_name][key] = str(value)
        
        with open(path, 'w') as f:
            json.dump(serializable_results, f, indent=2)
        
        print(f"✅ Resultados exportados a: {path}")
