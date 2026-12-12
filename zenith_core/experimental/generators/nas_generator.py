"""
🔬 NEURAL ARCHITECTURE SEARCH (NAS) GENERATOR
=============================================
Búsqueda automática de operaciones neuronales con:
- DARTS (Differentiable Architecture Search con inicialización uniforme y mejor época)
- ENAS (SuperNet + stem + clasificador persistente + controlador LSTM entrenado con REINFORCE)
- Random Search
- Bayesian Optimization real vía Optuna TPE

Correcciones aplicadas:
- Inferencia automática de in_channels y num_classes desde train_loader (soporta RGB y N clases)
- Compatibilidad 2D/3D/4D/5D en ParametricReLU y AdaptiveMixture
- Protección contra división por cero en GaussianActivation y overflow en PolynomialActivation
- Exportación funcional en get_best_operation() para TODAS las estrategias (incluido ENAS)
"""

import copy
import json
import random
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================================
# SEARCH SPACE: Operaciones candidatas
# ============================================================================


class SearchOp(nn.Module):
    """Operación base en el search space."""

    def __init__(self, name: str):
        super().__init__()
        self.name = name


class Identity(SearchOp):
    def __init__(self):
        super().__init__("identity")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


class SineActivation(SearchOp):
    def __init__(self, freq: float = 1.0):
        super().__init__("sine")
        self.freq = nn.Parameter(torch.tensor(float(freq)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sin(x * self.freq)


class CharbonnierActivation(SearchOp):
    def __init__(self, eps: float = 1e-3):
        super().__init__("charbonnier")
        self.eps = nn.Parameter(torch.tensor(float(eps)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        eps_safe = torch.clamp(self.eps.abs(), min=1e-5)
        return torch.sqrt(x * x + eps_safe * eps_safe)


class ParametricReLU(SearchOp):
    """PReLU agnóstico a dimensiones espaciales (2D, 3D, 4D, 5D)."""

    def __init__(self, num_channels: int):
        super().__init__("prelu")
        self.num_channels = num_channels
        self.alpha = nn.Parameter(torch.full((num_channels,), 0.25))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = [1, self.num_channels] + [1] * (x.ndim - 2)
        return torch.where(x > 0, x, self.alpha.reshape(*shape) * x)


class SwishActivation(SearchOp):
    def __init__(self):
        super().__init__("swish")
        self.beta = nn.Parameter(torch.ones(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.sigmoid(self.beta * x)


class MishActivation(SearchOp):
    def __init__(self):
        super().__init__("mish")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.mish(x)


class GaussianActivation(SearchOp):
    def __init__(self):
        super().__init__("gaussian")
        self.sigma = nn.Parameter(torch.ones(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sigma_safe = torch.clamp(self.sigma.abs(), min=1e-3)
        return torch.exp(-((x / sigma_safe) ** 2))


class PolynomialActivation(SearchOp):
    """Activación polinomial acotada mediante tanh para evitar explosión numérica."""

    def __init__(self, degree: int = 3):
        super().__init__("polynomial")
        self.degree = degree
        self.coeffs = nn.Parameter(torch.randn(degree + 1) * 0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = torch.tanh(x)
        result = torch.full_like(z, 0.0) + self.coeffs[0]
        power = z
        for i in range(1, len(self.coeffs)):
            result = result + self.coeffs[i] * power
            power = power * z
        return result


class AdaptiveMixture(SearchOp):
    """Mezcla adaptativa (SiLU, Seno, Charbonnier) compatible con 2D, 3D, 4D y 5D."""

    def __init__(self, num_channels: int):
        super().__init__("adaptive_mix")
        self.num_channels = num_channels
        self.router = nn.Sequential(
            nn.Linear(num_channels, 3),
            nn.Softmax(dim=-1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim > 2:
            spatial_dims = list(range(2, x.ndim))
            context = x.mean(dim=spatial_dims)  # [B, C]
        else:
            context = x

        weights = self.router(context)  # [B, 3]
        opt1 = F.silu(x)
        opt2 = torch.sin(x)
        opt3 = torch.sqrt(x * x + 1e-4)

        options = torch.stack([opt1, opt2, opt3], dim=-1)  # [B, C, *Spatial, 3]
        shape_w = [x.shape[0], 1] + [1] * (x.ndim - 2) + [3]
        return (options * weights.reshape(*shape_w)).sum(dim=-1)


def get_search_space(
    num_channels: int,
    extra_ops: Optional[List[Callable[[], nn.Module]]] = None,
) -> List[Callable[[], nn.Module]]:
    """Retorna fábricas de todas las operaciones candidatas."""
    ops: List[Callable[[], nn.Module]] = [
        lambda: Identity(),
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
        lambda: nn.ELU(),
    ]
    if extra_ops:
        ops.extend(extra_ops)
    return ops


# ============================================================================
# MIXED OPERATION (DARTS-style)
# ============================================================================


class MixedOp(nn.Module):
    """Operación mixta diferenciable con pesos arquitecturales inicializados uniformemente."""

    def __init__(
        self,
        num_channels: int,
        extra_ops: Optional[List[Callable[[], nn.Module]]] = None,
    ):
        super().__init__()
        self.search_space = get_search_space(num_channels, extra_ops=extra_ops)
        self.ops = nn.ModuleList([ctor() for ctor in self.search_space])
        # Inicialización uniforme (zeros -> softmax = 1/N) sin sesgo aleatorio inicial
        self.arch_params = nn.Parameter(torch.zeros(len(self.ops)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weights = F.softmax(self.arch_params, dim=0)
        out = weights[0] * self.ops[0](x)
        for w, op in zip(weights[1:], self.ops[1:], strict=True):
            out = out + w * op(x)
        return out

    def get_best_op(self) -> Tuple[str, int]:
        weights = F.softmax(self.arch_params, dim=0)
        best_idx = int(weights.argmax().item())
        best_op = self.ops[best_idx]
        name = best_op.name if hasattr(best_op, "name") else type(best_op).__name__
        return name, best_idx


# ============================================================================
# SUPERNET (ENAS-style)
# ============================================================================


class SuperNet(nn.Module):
    """SuperNet ENAS completo con stem, capas candidatas, clasificador y controlador LSTM."""

    def __init__(
        self,
        in_channels: int,
        num_channels: int,
        num_classes: int,
        num_layers: int = 3,
        extra_ops: Optional[List[Callable[[], nn.Module]]] = None,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.num_channels = num_channels
        self.num_classes = num_classes
        self.num_layers = num_layers
        self.extra_ops = extra_ops

        self.stem = nn.Conv2d(in_channels, num_channels, 3, padding=1)
        self.layer_convs = nn.ModuleList(
            [nn.Conv2d(num_channels, num_channels, 3, padding=1) for _ in range(num_layers)]
        )
        self.layers = nn.ModuleList()
        num_ops = len(get_search_space(num_channels, extra_ops=extra_ops))
        for _ in range(num_layers):
            layer_ops = nn.ModuleList(
                [ctor() for ctor in get_search_space(num_channels, extra_ops=extra_ops)]
            )
            self.layers.append(layer_ops)

        self.classifier = nn.Linear(num_channels, num_classes)

        self.controller = nn.LSTM(
            input_size=10,
            hidden_size=64,
            num_layers=1,
            batch_first=True,
        )
        self.controller_head = nn.Linear(64, num_ops)
        self.register_buffer("controller_seed", torch.ones(1, num_layers, 10))

    def sample_architecture(self) -> Tuple[List[int], torch.Tensor]:
        """Samplea arquitectura y retorna (indices, suma_log_probs) en el mismo dispositivo."""
        hidden, _ = self.controller(self.controller_seed)
        logits = self.controller_head(hidden)  # [1, num_layers, num_ops]
        probs = F.softmax(logits, dim=-1)

        architecture: List[int] = []
        log_probs: List[torch.Tensor] = []
        for layer_probs in probs[0]:
            dist = torch.distributions.Categorical(probs=layer_probs)
            op_idx = dist.sample()
            architecture.append(int(op_idx.item()))
            log_probs.append(dist.log_prob(op_idx))

        return architecture, torch.stack(log_probs).sum()

    def forward(self, x: torch.Tensor, architecture: Optional[List[int]] = None) -> torch.Tensor:
        if architecture is None:
            architecture, _ = self.sample_architecture()

        h = self.stem(x)
        for layer_idx, op_idx in enumerate(architecture):
            h = self.layers[layer_idx][op_idx](self.layer_convs[layer_idx](h))
        pooled = F.adaptive_avg_pool2d(h, 1).flatten(1)
        return self.classifier(pooled)


# ============================================================================
# NAS GENERATOR
# ============================================================================


class NASGenerator:
    """Generador de operaciones neuronales mediante DARTS, ENAS, Random y Bayesian (Optuna)."""

    def __init__(
        self,
        num_channels: int = 16,
        strategy: str = "darts",
        device: str = "cuda",
        in_channels: Optional[int] = None,
        num_classes: Optional[int] = None,
        extra_ops: Optional[List[Callable[[], nn.Module]]] = None,
    ):
        self.num_channels = num_channels
        self.strategy = strategy
        self.device = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.extra_ops = extra_ops or []

        self.best_architecture: Optional[Dict] = None
        self.best_score = -np.inf
        self.search_history: List[Dict] = []

    def _infer_data_dims(self, train_loader) -> Tuple[int, int]:
        """Infiere in_channels y num_classes directamente del DataLoader si no fueron dados."""
        in_c = self.in_channels
        n_cls = self.num_classes
        if in_c is not None and n_cls is not None:
            return in_c, n_cls

        max_label = 0
        for x, y in train_loader:
            if in_c is None:
                in_c = int(x.shape[1])
            y_flat = y.reshape(-1)
            if y_flat.numel() > 0:
                max_label = max(max_label, int(y_flat.max().item()))
            if n_cls is not None:
                break
        if in_c is None:
            in_c = 1
        if n_cls is None:
            n_cls = max(max_label + 1, 2)
        return in_c, n_cls

    def search(self, train_loader, val_loader, epochs: int = 20, verbose: bool = True):
        if self.strategy == "darts":
            return self._search_darts(train_loader, val_loader, epochs, verbose)
        if self.strategy == "enas":
            return self._search_enas(train_loader, val_loader, epochs, verbose)
        if self.strategy == "random":
            return self._search_random(train_loader, val_loader, epochs, verbose)
        if self.strategy == "bayesian":
            return self._search_bayesian(train_loader, val_loader, epochs, verbose)
        raise ValueError(f"Estrategia desconocida: {self.strategy}")

    def _search_darts(self, train_loader, val_loader, epochs: int, verbose: bool):
        if verbose:
            print("\n🔬 Iniciando DARTS Search...")

        in_channels, num_classes = self._infer_data_dims(train_loader)
        mixed_op = MixedOp(self.num_channels, extra_ops=self.extra_ops).to(self.device)
        model = nn.Sequential(
            nn.Conv2d(in_channels, self.num_channels, 3, padding=1),
            mixed_op,
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(self.num_channels, num_classes),
        ).to(self.device)

        model_optimizer = torch.optim.Adam(
            [p for n, p in model.named_parameters() if "arch_params" not in n],
            lr=0.01,
        )
        arch_optimizer = torch.optim.Adam([mixed_op.arch_params], lr=0.01)
        criterion = nn.CrossEntropyLoss()

        best_acc = -1.0
        best_op_name, best_op_idx = mixed_op.get_best_op()

        for epoch in range(max(epochs, 1)):
            model.train()
            for x, y in train_loader:
                x = x.to(self.device)
                y = y.to(self.device).reshape(-1).long()
                model_optimizer.zero_grad()
                loss = criterion(model(x), y)
                loss.backward()
                model_optimizer.step()

            model.eval()
            for x, y in val_loader:
                x = x.to(self.device)
                y = y.to(self.device).reshape(-1).long()
                arch_optimizer.zero_grad()
                loss = criterion(model(x), y)
                loss.backward()
                arch_optimizer.step()
                break

            acc = self._evaluate(model, val_loader)
            cur_name, cur_idx = mixed_op.get_best_op()
            if acc >= best_acc:
                best_acc = acc
                best_op_name, best_op_idx = cur_name, cur_idx

            if verbose and epoch % 5 == 0:
                print(f"   Epoch {epoch}: Acc={acc:.2f}% | Best Op: {cur_name}")

            self.search_history.append(
                {"epoch": epoch, "accuracy": float(acc), "architecture": [cur_name, cur_idx]}
            )

        self.best_architecture = {
            "type": "darts",
            "operation": best_op_name,
            "index": int(best_op_idx),
        }
        self.best_score = float(best_acc)

        if verbose:
            print(f"\n✅ DARTS Complete: Best Op = {best_op_name} (Acc: {best_acc:.2f}%)")
        return self.best_architecture

    def _search_enas(self, train_loader, val_loader, epochs: int, verbose: bool):
        if verbose:
            print("\n🔬 Iniciando ENAS Search...")

        in_channels, num_classes = self._infer_data_dims(train_loader)
        supernet = SuperNet(
            in_channels=in_channels,
            num_channels=self.num_channels,
            num_classes=num_classes,
            num_layers=3,
            extra_ops=self.extra_ops,
        ).to(self.device)

        supernet_optimizer = torch.optim.Adam(
            [p for n, p in supernet.named_parameters() if "controller" not in n],
            lr=0.01,
        )
        controller_optimizer = torch.optim.Adam(
            list(supernet.controller.parameters()) + list(supernet.controller_head.parameters()),
            lr=0.003,
        )
        criterion = nn.CrossEntropyLoss()

        baseline = 0.0
        best_reward = -1.0
        best_arch: List[int] = [0, 0, 0]

        for epoch in range(max(epochs, 1)):
            # Fase 1: Entrenar pesos compartidos del SuperNet
            supernet.train()
            for x, y in train_loader:
                x = x.to(self.device)
                y = y.to(self.device).reshape(-1).long()
                with torch.no_grad():
                    arch, _ = supernet.sample_architecture()
                supernet_optimizer.zero_grad()
                loss = criterion(supernet(x, arch), y)
                loss.backward()
                supernet_optimizer.step()

            # Fase 2: Entrenar Controlador con REINFORCE + baseline EMA
            supernet.eval()
            reward_val = 0.0
            for x, y in val_loader:
                x = x.to(self.device)
                y = y.to(self.device).reshape(-1).long()

                arch, log_prob_sum = supernet.sample_architecture()
                with torch.no_grad():
                    out = supernet(x, arch)
                    reward = (out.argmax(dim=1) == y).float().mean()
                    reward_val = float(reward.item())

                baseline = 0.9 * baseline + 0.1 * reward_val if epoch > 0 else reward_val
                advantage = reward_val - baseline
                controller_loss = -(advantage * log_prob_sum)

                controller_optimizer.zero_grad()
                controller_loss.backward()
                controller_optimizer.step()

                if reward_val >= best_reward:
                    best_reward = reward_val
                    best_arch = list(arch)
                break

            self.search_history.append(
                {"epoch": epoch, "reward": reward_val, "architecture": list(best_arch)}
            )
            if verbose and epoch % 5 == 0:
                print(f"   Epoch {epoch}: Reward={reward_val:.4f} | Best Arch={best_arch}")

        self.best_architecture = {"type": "enas", "architecture": best_arch}
        self.best_score = float(best_reward * 100.0)

        if verbose:
            print(f"\n✅ ENAS Complete: Best Arch = {best_arch} (Reward: {best_reward:.4f})")
        return self.best_architecture

    def _train_and_eval_op(
        self,
        op_idx: int,
        in_channels: int,
        num_classes: int,
        train_loader,
        val_loader,
        train_epochs: int = 5,
    ) -> Tuple[float, str]:
        search_space = get_search_space(self.num_channels, extra_ops=self.extra_ops)
        op = search_space[op_idx]()
        op_name = op.name if hasattr(op, "name") else type(op).__name__

        model = nn.Sequential(
            nn.Conv2d(in_channels, self.num_channels, 3, padding=1),
            op,
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(self.num_channels, num_classes),
        ).to(self.device)

        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        criterion = nn.CrossEntropyLoss()

        model.train()
        for _ in range(train_epochs):
            for x, y in train_loader:
                x = x.to(self.device)
                y = y.to(self.device).reshape(-1).long()
                optimizer.zero_grad()
                loss = criterion(model(x), y)
                if not torch.isfinite(loss):
                    return 0.0, op_name
                loss.backward()
                optimizer.step()

        acc = self._evaluate(model, val_loader)
        return float(acc), op_name

    def _search_random(self, train_loader, val_loader, epochs: int, verbose: bool):
        if verbose:
            print("\n🔬 Iniciando Random Search...")

        in_channels, num_classes = self._infer_data_dims(train_loader)
        num_ops = len(get_search_space(self.num_channels, extra_ops=self.extra_ops))
        best_acc = -1.0
        best_op_idx = 0

        for trial in range(max(epochs, 1)):
            op_idx = random.randint(0, num_ops - 1)
            acc, op_name = self._train_and_eval_op(
                op_idx, in_channels, num_classes, train_loader, val_loader
            )

            if acc > best_acc:
                best_acc = acc
                best_op_idx = op_idx

            if verbose and trial % 5 == 0:
                print(f"   Trial {trial}: Op={op_name}, Acc={acc:.2f}%")

            self.search_history.append(
                {"trial": trial, "op_index": int(op_idx), "op_name": op_name, "accuracy": float(acc)}
            )

        self.best_architecture = {
            "type": "random",
            "operation_index": int(best_op_idx),
        }
        self.best_score = float(best_acc)

        if verbose:
            print(f"\n✅ Random Search Complete: Best Acc = {best_acc:.2f}%")
        return self.best_architecture

    def _search_bayesian(self, train_loader, val_loader, epochs: int, verbose: bool):
        """Bayesian Optimization real con Optuna (TPE Sampler)."""
        if verbose:
            print("\n🔬 Iniciando Bayesian Optimization (Optuna TPE)...")

        import optuna

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        in_channels, num_classes = self._infer_data_dims(train_loader)
        num_ops = len(get_search_space(self.num_channels, extra_ops=self.extra_ops))

        def obj(trial):
            op_idx = trial.suggest_int("op_index", 0, num_ops - 1)
            acc, op_name = self._train_and_eval_op(
                op_idx, in_channels, num_classes, train_loader, val_loader
            )
            self.search_history.append(
                {"trial": trial.number, "op_index": int(op_idx), "op_name": op_name, "accuracy": float(acc)}
            )
            return acc

        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(),
        )
        study.optimize(obj, n_trials=max(epochs, 1), show_progress_bar=False)

        best_op_idx = int(study.best_params["op_index"])
        best_acc = float(study.best_value)
        self.best_architecture = {
            "type": "bayesian",
            "operation_index": best_op_idx,
        }
        self.best_score = best_acc

        if verbose:
            print(f"\n✅ Bayesian Search Complete: Best Op idx={best_op_idx}, Acc={best_acc:.2f}%")
        return self.best_architecture

    def _evaluate(self, model: nn.Module, val_loader) -> float:
        model.eval()
        correct = 0
        total = 0

        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(self.device)
                y = y.to(self.device).reshape(-1).long()
                out = model(x)
                pred = out.argmax(dim=1)
                correct += (pred == y).sum().item()
                total += y.size(0)

        return 100.0 * correct / total if total > 0 else 0.0

    def get_best_operation(self, num_channels: Optional[int] = None) -> nn.Module:
        """Retorna la mejor operación descubierta ya ubicada en self.device."""
        if self.best_architecture is None:
            raise ValueError("No hay arquitectura disponible. Ejecuta search() primero.")

        channels = num_channels if num_channels is not None else self.num_channels
        search_space = get_search_space(channels, extra_ops=self.extra_ops)
        arch_type = self.best_architecture["type"]

        if arch_type == "darts":
            op_idx = self.best_architecture["index"]
            op = search_space[op_idx]()
        elif arch_type in ("random", "bayesian"):
            op_idx = self.best_architecture["operation_index"]
            op = search_space[op_idx]()
        elif arch_type == "enas":
            arch_indices = self.best_architecture["architecture"]
            op = nn.Sequential(*[search_space[idx]() for idx in arch_indices])
        else:
            raise ValueError(f"Tipo de arquitectura no soportado: {arch_type}")

        return copy.deepcopy(op).to(self.device)

    def export_results(self, path: str):
        data = {
            "strategy": self.strategy,
            "best_architecture": self.best_architecture,
            "best_score": float(self.best_score),
            "search_history": self.search_history,
        }

        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

        print(f"✅ Resultados exportados a: {path}")
