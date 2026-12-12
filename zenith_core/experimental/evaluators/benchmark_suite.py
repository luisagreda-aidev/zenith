"""
🧪 BENCHMARK SUITE - VERSIÓN UNIVERSAL CORREGIDA
=================================================
Suite estandarizada para evaluar cualquier neurona / función de activación:
- Neuronas genéticas (CompiledNeuron)
- Neuronas NAS (SearchOp / nn.Sequential)
- OmniNeuron
- Activaciones estándar de PyTorch

Correcciones aplicadas:
- Datasets sintéticos estructurados y aprendibles en Tests 3, 4 y 5 (no ruido aleatorio)
- Todos los scores estrictamente acotados en [0.0, 100.0]
- Clonación real de módulos por número de canales sin mutar el módulo original
- export_results() maneja tanto dicts como escalares (aggregate_score)
- test_computational_cost() usa eval() + torch.no_grad() + time.perf_counter()
"""

import copy
import json
import math
import time
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _clamp_score(value: float) -> float:
    """Acota cualquier score al intervalo cerrado [0.0, 100.0]."""
    if not math.isfinite(value):
        return 0.0
    return float(max(0.0, min(100.0, value)))


class UniversalWrapper(nn.Module):
    """Wrapper liviano que garantiza compatibilidad con entradas 2D y 4D."""

    def __init__(self, neuron: nn.Module, target_dim: int = 2):
        super().__init__()
        self.neuron = neuron
        self.target_dim = target_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.neuron(x)


class BenchmarkSuite:
    """Suite completa de 6 benchmarks con scores estrictamente en [0, 100]."""

    def __init__(self, device: str = "cuda"):
        self.device = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
        self.results: Dict = {}

    def run_all(self, neuron: nn.Module, verbose: bool = True) -> Dict:
        if verbose:
            print("\n🧪 EJECUTANDO BENCHMARK SUITE")
            print("=" * 60)

        results: Dict = {}
        tests = [
            ("gradient_health", "[1/6] Gradient Health Test...", self.test_gradient_health),
            ("expressiveness", "[2/6] Expressiveness Test...", self.test_expressiveness),
            ("training_speed", "[3/6] Training Speed Test...", self.test_training_speed),
            ("generalization", "[4/6] Generalization Test...", self.test_generalization),
            ("robustness", "[5/6] Robustness Test...", self.test_robustness),
            ("computational_cost", "[6/6] Computational Cost Test...", self.test_computational_cost),
        ]

        for key, label, fn in tests:
            if verbose:
                print(label)
            results[key] = fn(neuron)

        scores = [float(r["score"]) for r in results.values()]
        results["aggregate_score"] = _clamp_score(float(np.mean(scores)))

        if verbose:
            print("\n" + "=" * 60)
            print(f"📊 AGGREGATE SCORE: {results['aggregate_score']:.2f}/100")
            print("=" * 60)
            for test_name, test_result in results.items():
                if test_name != "aggregate_score":
                    print(f"   {test_name:20s}: {test_result['score']:5.2f}/100")

        self.results = results
        return results

    def _clone_neuron(self, neuron: nn.Module, num_channels: int) -> nn.Module:
        """Instancia una copia fresca adaptada a `num_channels` sin mutar la original."""
        if hasattr(neuron, "genome"):
            from zenith_core.experimental.generators.genetic_generator import CompiledNeuron

            return CompiledNeuron(neuron.genome, num_channels=num_channels).to(self.device)

        from zenith_core.layers.omni import OmniNeuron
        from zenith_core.experimental.generators.nas_generator import (
            AdaptiveMixture,
            ParametricReLU,
        )

        if isinstance(neuron, OmniNeuron):
            return OmniNeuron(num_channels=num_channels, temperature=neuron.temperature).to(self.device)
        if isinstance(neuron, ParametricReLU):
            return ParametricReLU(num_channels=num_channels).to(self.device)
        if isinstance(neuron, AdaptiveMixture):
            return AdaptiveMixture(num_channels=num_channels).to(self.device)
        if isinstance(neuron, nn.Sequential):
            return nn.Sequential(*[self._clone_neuron(m, num_channels) for m in neuron]).to(self.device)

        # Genérico: deepcopy y re-instanciar si tiene parámetro num_channels en __init__
        cloned = copy.deepcopy(neuron)
        if hasattr(cloned, "num_channels") and cloned.num_channels != num_channels:
            try:
                cloned = type(neuron)(num_channels)
            except Exception:
                pass
        return cloned.to(self.device)

    def _make_structured_image_dataset(
        self,
        n_samples: int,
        noise_std: float = 0.25,
        seed: int = 42,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Genera un dataset visual sintético estructurado de 4 clases genuinamente aprendible:
        0: franjas horizontales, 1: franjas verticales, 2: tablero diagonal, 3: anillo radial.
        """
        gen = torch.Generator().manual_seed(seed)
        size = 16
        ys = torch.linspace(-1.0, 1.0, size).view(size, 1).expand(size, size)
        xs = torch.linspace(-1.0, 1.0, size).view(1, size).expand(size, size)

        templates = torch.stack(
            [
                torch.sin(3.0 * math.pi * ys),
                torch.sin(3.0 * math.pi * xs),
                torch.sin(2.0 * math.pi * (xs + ys)),
                torch.cos(3.0 * math.pi * torch.sqrt(xs * xs + ys * ys + 1e-4)),
            ],
            dim=0,
        )  # [4, 16, 16]

        labels = torch.arange(n_samples) % 4
        perm = torch.randperm(n_samples, generator=gen)
        labels = labels[perm]

        base = templates[labels].unsqueeze(1)  # [N, 1, 16, 16]
        scale = 0.7 + 0.6 * torch.rand(n_samples, 1, 1, 1, generator=gen)
        noise = torch.randn(n_samples, 1, size, size, generator=gen) * noise_std
        images = base * scale + noise
        return images.to(self.device), labels.long().to(self.device)

    # ========================================================================
    # TEST 1: GRADIENT HEALTH
    # ========================================================================

    def test_gradient_health(self, neuron: nn.Module) -> Dict:
        try:
            num_channels = max(int(getattr(neuron, "num_channels", 16)), 4)
            layers = []
            for _ in range(12):
                layers.append(nn.Conv2d(num_channels, num_channels, 3, padding=1))
                layers.append(self._clone_neuron(neuron, num_channels))

            model = nn.Sequential(*layers).to(self.device)
            x = torch.randn(4, num_channels, 16, 16, device=self.device, requires_grad=True)
            y = model(x)
            if not torch.isfinite(y).all():
                return {"score": 0.0, "status": "FAILED", "reason": "NaN or Inf forward output"}

            loss = y.mean()
            loss.backward()
            grad = x.grad

            if grad is None or not torch.isfinite(grad).all():
                return {"score": 0.0, "status": "FAILED", "reason": "NaN or Inf gradients"}

            grad_mean = float(grad.abs().mean().item())
            grad_std = float(grad.std().item())
            grad_max = float(grad.abs().max().item())

            score = 100.0
            mean_penalty = abs(math.log(grad_mean + 1e-6)) * 10.0
            score -= min(mean_penalty, 40.0)
            score -= min(grad_std * 5.0, 30.0)
            if grad_mean < 1e-4:
                score -= 20.0
            if grad_max > 100.0:
                score -= 20.0

            score = _clamp_score(score)
            status = "EXCELLENT" if score > 80 else "GOOD" if score > 60 else "POOR"

            return {
                "score": score,
                "status": status,
                "metrics": {
                    "grad_mean": grad_mean,
                    "grad_std": grad_std,
                    "grad_max": grad_max,
                },
            }
        except Exception as exc:
            return {"score": 0.0, "status": "ERROR", "reason": str(exc)}

    # ========================================================================
    # TEST 2: EXPRESSIVENESS
    # ========================================================================

    def test_expressiveness(self, neuron: nn.Module) -> Dict:
        try:
            xor_acc = self._test_xor(neuron)
            spiral_acc = self._test_spiral(neuron)
            sine_mse = self._test_sine_wave(neuron)
            sine_score = _clamp_score(100.0 - sine_mse * 100.0)

            avg_score = _clamp_score(float(np.mean([xor_acc, spiral_acc, sine_score])))
            return {
                "score": avg_score,
                "status": "PASS" if avg_score > 70 else "FAIL",
                "metrics": {
                    "xor_accuracy": float(xor_acc),
                    "spiral_accuracy": float(spiral_acc),
                    "sine_mse": float(sine_mse),
                },
            }
        except Exception as exc:
            return {"score": 0.0, "status": "ERROR", "reason": str(exc)}

    def _test_xor(self, neuron: nn.Module) -> float:
        act = UniversalWrapper(self._clone_neuron(neuron, 16), target_dim=2)
        model = nn.Sequential(nn.Linear(2, 16), act, nn.Linear(16, 2)).to(self.device)

        x = torch.tensor([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=torch.float32, device=self.device)
        y = torch.tensor([0, 1, 1, 0], dtype=torch.long, device=self.device)

        optimizer = torch.optim.Adam(model.parameters(), lr=0.02)
        criterion = nn.CrossEntropyLoss()

        for _ in range(200):
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            if not torch.isfinite(loss):
                return 0.0
            loss.backward()
            optimizer.step()

        with torch.no_grad():
            pred = model(x).argmax(dim=1)
            return float((pred == y).float().mean().item() * 100.0)

    def _test_spiral(self, neuron: nn.Module) -> float:
        act1 = UniversalWrapper(self._clone_neuron(neuron, 32), target_dim=2)
        act2 = UniversalWrapper(self._clone_neuron(neuron, 32), target_dim=2)

        rng = np.random.default_rng(42)
        n = 100
        theta = np.sqrt(rng.random(n)) * 2.0 * np.pi
        r = 2.0 * theta + np.pi
        x_a = np.stack([np.cos(theta) * r, np.sin(theta) * r], axis=1)
        x_b = np.stack([-np.cos(theta) * r, -np.sin(theta) * r], axis=1)

        x_np = np.concatenate([x_a, x_b], axis=0) / (5.0 * np.pi)
        y_np = np.concatenate([np.zeros(n), np.ones(n)])

        x = torch.tensor(x_np, dtype=torch.float32, device=self.device)
        y = torch.tensor(y_np, dtype=torch.long, device=self.device)

        model = nn.Sequential(
            nn.Linear(2, 32),
            act1,
            nn.Linear(32, 32),
            act2,
            nn.Linear(32, 2),
        ).to(self.device)

        optimizer = torch.optim.Adam(model.parameters(), lr=0.02)
        criterion = nn.CrossEntropyLoss()

        for _ in range(150):
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            if not torch.isfinite(loss):
                return 0.0
            loss.backward()
            optimizer.step()

        with torch.no_grad():
            pred = model(x).argmax(dim=1)
            return float((pred == y).float().mean().item() * 100.0)

    def _test_sine_wave(self, neuron: nn.Module) -> float:
        act = UniversalWrapper(self._clone_neuron(neuron, 32), target_dim=2)
        x = torch.linspace(-math.pi, math.pi, 100, device=self.device).view(-1, 1)
        y = torch.sin(x * 2.0)

        model = nn.Sequential(nn.Linear(1, 32), act, nn.Linear(32, 1)).to(self.device)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.02)

        for _ in range(200):
            optimizer.zero_grad()
            loss = F.mse_loss(model(x), y)
            if not torch.isfinite(loss):
                return 100.0
            loss.backward()
            optimizer.step()

        with torch.no_grad():
            return float(F.mse_loss(model(x), y).item())

    # ========================================================================
    # TEST 3: TRAINING SPEED (Structured learnable patterns)
    # ========================================================================

    def test_training_speed(self, neuron: nn.Module) -> Dict:
        try:
            model = nn.Sequential(
                nn.Conv2d(1, 16, 3, padding=1),
                self._clone_neuron(neuron, 16),
                nn.MaxPool2d(2),
                nn.Conv2d(16, 32, 3, padding=1),
                self._clone_neuron(neuron, 32),
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Linear(32, 4),
            ).to(self.device)

            x_train, y_train = self._make_structured_image_dataset(256, noise_std=0.25, seed=101)
            optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
            criterion = nn.CrossEntropyLoss()

            epochs_to_90 = None
            max_epochs = 40
            acc = 0.0

            for epoch in range(max_epochs):
                model.train()
                optimizer.zero_grad()
                loss = criterion(model(x_train), y_train)
                if not torch.isfinite(loss):
                    return {"score": 0.0, "status": "ERROR", "reason": "NaN loss"}
                loss.backward()
                optimizer.step()

                model.eval()
                with torch.no_grad():
                    acc = float((model(x_train).argmax(dim=1) == y_train).float().mean().item() * 100.0)

                if acc >= 90.0 and epochs_to_90 is None:
                    epochs_to_90 = epoch + 1
                    break

            if epochs_to_90 is not None:
                speed_bonus = (1.0 - (epochs_to_90 - 1) / max_epochs) * 100.0
                score = _clamp_score(speed_bonus)
            else:
                # Crédito parcial proporcional a la precisión alcanzada (< 90%)
                score = _clamp_score(acc * 0.5)
                epochs_to_90 = max_epochs

            return {
                "score": score,
                "status": "FAST" if epochs_to_90 < 20 and acc >= 90.0 else "SLOW",
                "metrics": {
                    "epochs_to_90": int(epochs_to_90),
                    "final_accuracy": float(acc),
                },
            }
        except Exception as exc:
            return {"score": 0.0, "status": "ERROR", "reason": str(exc)}

    # ========================================================================
    # TEST 4: GENERALIZATION (Same structured distribution, held-out split)
    # ========================================================================

    def test_generalization(self, neuron: nn.Module) -> Dict:
        try:
            model = nn.Sequential(
                nn.Conv2d(1, 16, 3, padding=1),
                self._clone_neuron(neuron, 16),
                nn.MaxPool2d(2),
                nn.Conv2d(16, 16, 3, padding=1),
                self._clone_neuron(neuron, 16),
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Linear(16, 4),
            ).to(self.device)

            x_train, y_train = self._make_structured_image_dataset(240, noise_std=0.25, seed=201)
            x_test, y_test = self._make_structured_image_dataset(120, noise_std=0.45, seed=202)

            optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
            criterion = nn.CrossEntropyLoss()

            for _ in range(30):
                model.train()
                optimizer.zero_grad()
                loss = criterion(model(x_train), y_train)
                if not torch.isfinite(loss):
                    return {"score": 0.0, "status": "ERROR", "reason": "NaN loss"}
                loss.backward()
                optimizer.step()

            model.eval()
            with torch.no_grad():
                train_acc = float((model(x_train).argmax(dim=1) == y_train).float().mean().item() * 100.0)
                test_acc = float((model(x_test).argmax(dim=1) == y_test).float().mean().item() * 100.0)

            gap = max(0.0, train_acc - test_acc)
            # Recompensa precisión real en test penalizando sobreajuste; estrictamente en [0, 100]
            score = _clamp_score(test_acc * (1.0 - gap / 100.0))

            return {
                "score": score,
                "status": "GOOD" if (test_acc >= 70.0 and gap < 15.0) else "OVERFITTING",
                "metrics": {
                    "train_accuracy": train_acc,
                    "test_accuracy": test_acc,
                    "generalization_gap": float(train_acc - test_acc),
                },
            }
        except Exception as exc:
            return {"score": 0.0, "status": "ERROR", "reason": str(exc)}

    # ========================================================================
    # TEST 5: ROBUSTNESS (Structured signal under additive Gaussian noise)
    # ========================================================================

    def test_robustness(self, neuron: nn.Module) -> Dict:
        try:
            model = nn.Sequential(
                nn.Conv2d(1, 16, 3, padding=1),
                self._clone_neuron(neuron, 16),
                nn.MaxPool2d(2),
                nn.Conv2d(16, 16, 3, padding=1),
                self._clone_neuron(neuron, 16),
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Linear(16, 4),
            ).to(self.device)

            x_clean, y = self._make_structured_image_dataset(200, noise_std=0.20, seed=301)
            optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
            criterion = nn.CrossEntropyLoss()

            for _ in range(25):
                model.train()
                optimizer.zero_grad()
                loss = criterion(model(x_clean), y)
                if not torch.isfinite(loss):
                    return {"score": 0.0, "status": "ERROR", "reason": "NaN loss"}
                loss.backward()
                optimizer.step()

            model.eval()
            noise_levels = [0.0, 0.2, 0.4, 0.6, 1.0]
            accuracies = []
            gen = torch.Generator().manual_seed(302)

            with torch.no_grad():
                for noise in noise_levels:
                    eps = torch.randn(x_clean.shape, generator=gen).to(self.device) * noise
                    pred = model(x_clean + eps).argmax(dim=1)
                    accuracies.append(float((pred == y).float().mean().item() * 100.0))

            degradation = max(0.0, accuracies[0] - accuracies[-1])
            # Score = área media bajo la curva de ruido, estrictamente en [0, 100]
            score = _clamp_score(float(np.mean(accuracies)))

            return {
                "score": score,
                "status": "ROBUST" if (accuracies[0] >= 70.0 and degradation < 25.0) else "FRAGILE",
                "metrics": {
                    "clean_accuracy": accuracies[0],
                    "noisy_accuracy": accuracies[-1],
                    "degradation": float(accuracies[0] - accuracies[-1]),
                    "accuracy_curve": accuracies,
                },
            }
        except Exception as exc:
            return {"score": 0.0, "status": "ERROR", "reason": str(exc)}

    # ========================================================================
    # TEST 6: COMPUTATIONAL COST
    # ========================================================================

    def test_computational_cost(self, neuron: nn.Module) -> Dict:
        try:
            model = nn.Sequential(
                nn.Conv2d(1, 16, 3, padding=1),
                self._clone_neuron(neuron, 16),
                nn.AdaptiveAvgPool2d(1),
            ).to(self.device)
            model.eval()

            x = torch.randn(32, 1, 28, 28, device=self.device)
            use_cuda = self.device.type == "cuda"

            with torch.no_grad():
                for _ in range(10):
                    _ = model(x)

                if use_cuda:
                    torch.cuda.synchronize(self.device)

                iters = 50
                start = time.perf_counter()
                for _ in range(iters):
                    _ = model(x)
                if use_cuda:
                    torch.cuda.synchronize(self.device)
                elapsed = max(time.perf_counter() - start, 1e-9)

                latency_ms = (elapsed / iters) * 1000.0
                throughput = (32 * iters) / elapsed

                if use_cuda:
                    torch.cuda.reset_peak_memory_stats(self.device)
                    _ = model(x)
                    memory_mb = float(torch.cuda.max_memory_allocated(self.device) / 1024**2)
                else:
                    memory_mb = 0.0

            latency_score = _clamp_score(100.0 - latency_ms * 2.0)
            memory_score = _clamp_score(100.0 - memory_mb)
            score = _clamp_score((latency_score + memory_score) / 2.0)

            return {
                "score": score,
                "status": "EFFICIENT" if latency_ms < 25.0 else "SLOW",
                "metrics": {
                    "latency_ms": float(latency_ms),
                    "throughput": float(throughput),
                    "memory_mb": float(memory_mb),
                },
            }
        except Exception as exc:
            return {"score": 0.0, "status": "ERROR", "reason": str(exc)}

    def export_results(self, path: str):
        """Exporta resultados a JSON soportando tanto entradas dict como escalares."""

        def _to_jsonable(obj):
            if isinstance(obj, dict):
                return {k: _to_jsonable(v) for k, v in obj.items()}
            if isinstance(obj, (list, tuple)):
                return [_to_jsonable(v) for v in obj]
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            if isinstance(obj, (np.floating, np.integer)):
                return obj.item()
            if isinstance(obj, (int, float, str, bool)) or obj is None:
                return obj
            return str(obj)

        serializable = _to_jsonable(self.results)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(serializable, f, indent=2)

        print(f"✅ Resultados exportados a: {path}")
