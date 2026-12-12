"""
🧬 GENETIC NEURON GENERATOR
===========================
Genera nuevas arquitecturas de neuronas usando algoritmos genéticos evolutivos.

Correcciones aplicadas:
- safe_div con denominador estrictamente no nulo (|denom| >= eps en todo R)
- sinc nativo de PyTorch sin gradientes NaN en x == 0
- Proxy de entrenamiento real (MLP sobre espirales 2D no invariante a traslación)
- Escalas de fitness consistentes en [0, 100]
- CompiledNeuron compatible con tensores 2D, 3D, 4D y 5D sin colapsar 2D
- Compilación real de genomas a código Python ejecutable
"""

import copy
import json
import math
import random
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from zenith_core.layers.activations import safe_div


# ============================================================================
# OPERADORES MATEMÁTICOS PRIMITIVOS
# ============================================================================


def safe_exp(x: torch.Tensor) -> torch.Tensor:
    """Exponencial protegida contra overflow."""
    return torch.exp(torch.clamp(x, -10.0, 10.0))


def safe_log(x: torch.Tensor) -> torch.Tensor:
    """Logaritmo protegido: log(|x| + 1e-6)."""
    return torch.log(torch.abs(x) + 1e-6)


def safe_sqrt(x: torch.Tensor) -> torch.Tensor:
    """Raíz cuadrada protegida: sqrt(|x| + 1e-6)."""
    return torch.sqrt(torch.abs(x) + 1e-6)


def charbonnier(x: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    """SRAU - Smooth Rectified Activation Unit."""
    return torch.sqrt(x * x + eps * eps)


def swish(x: torch.Tensor) -> torch.Tensor:
    """Swish/SiLU activation."""
    return F.silu(x)


def mish(x: torch.Tensor) -> torch.Tensor:
    """Mish activation."""
    return F.mish(x)


def gaussian(x: torch.Tensor) -> torch.Tensor:
    """Gaussian activation bounded in (0, 1]."""
    return torch.exp(-(x * x))


def sinc(x: torch.Tensor) -> torch.Tensor:
    """Normalized sinc sin(pi*x)/(pi*x) with exact analytic gradient at 0."""
    return torch.sinc(x)


# (nombre, aridad, función, símbolo_string)
PRIMITIVE_OPS = [
    # Binarias básicas
    ("add", 2, torch.add, "+"),
    ("sub", 2, torch.sub, "-"),
    ("mul", 2, torch.mul, "*"),
    ("div", 2, safe_div, "/"),
    # Unarias clásicas
    ("relu", 1, F.relu, "relu"),
    ("tanh", 1, torch.tanh, "tanh"),
    ("sigmoid", 1, torch.sigmoid, "sig"),
    ("abs", 1, torch.abs, "abs"),
    # Trigonométricas
    ("sin", 1, torch.sin, "sin"),
    ("cos", 1, torch.cos, "cos"),
    # Exponenciales / algebraicas
    ("exp", 1, safe_exp, "exp"),
    ("log", 1, safe_log, "log"),
    ("sqrt", 1, safe_sqrt, "sqrt"),
    # Activaciones modernas
    ("swish", 1, swish, "swish"),
    ("mish", 1, mish, "mish"),
    ("gelu", 1, F.gelu, "gelu"),
    # Descubrimientos OMEGA
    ("charbonnier", 1, charbonnier, "srau"),
    ("gaussian", 1, gaussian, "gauss"),
    ("sinc", 1, sinc, "sinc"),
    # Operaciones avanzadas
    ("square", 1, torch.square, "sq"),
    ("max", 2, torch.maximum, "max"),
    ("min", 2, torch.minimum, "min"),
]


# ============================================================================
# GENOMA SIMBÓLICO (Expression Tree)
# ============================================================================


class GeneNode:
    """Nodo en el árbol de expresión simbólica."""

    def __init__(self, value=None, children: Optional[List["GeneNode"]] = None):
        self.value = value
        self.children = children if children else []

    def clone(self) -> "GeneNode":
        return GeneNode(self.value, [c.clone() for c in self.children])

    def __str__(self) -> str:
        if self.value == "x":
            return "x"
        if isinstance(self.value, (int, float)):
            return f"{self.value:.4f}"

        _, arity, _, symbol = self.value
        if arity == 1:
            return f"{symbol}({self.children[0]})"
        if arity == 2:
            if symbol in ("+", "-", "*", "/"):
                return f"({self.children[0]} {symbol} {self.children[1]})"
            return f"{symbol}({self.children[0]}, {self.children[1]})"
        return "?"

    def to_python_expr(self, var_name: str = "x_norm") -> str:
        """Compila el árbol de expresión a una expresión PyTorch válida."""
        if self.value == "x":
            return var_name
        if isinstance(self.value, (int, float)):
            return f"torch.full_like({var_name}, {float(self.value):.6f})"

        name, arity, _, _ = self.value
        if arity == 1:
            a = self.children[0].to_python_expr(var_name)
            unary_map = {
                "relu": f"F.relu({a})",
                "tanh": f"torch.tanh({a})",
                "sigmoid": f"torch.sigmoid({a})",
                "abs": f"torch.abs({a})",
                "sin": f"torch.sin({a})",
                "cos": f"torch.cos({a})",
                "exp": f"torch.exp(torch.clamp({a}, -10.0, 10.0))",
                "log": f"torch.log(torch.abs({a}) + 1e-6)",
                "sqrt": f"torch.sqrt(torch.abs({a}) + 1e-6)",
                "swish": f"F.silu({a})",
                "mish": f"F.mish({a})",
                "gelu": f"F.gelu({a})",
                "charbonnier": f"torch.sqrt(({a}) ** 2 + 1e-6)",
                "gaussian": f"torch.exp(-(({a}) ** 2))",
                "sinc": f"torch.sinc({a})",
                "square": f"torch.square({a})",
            }
            return unary_map.get(name, a)

        if arity == 2:
            a = self.children[0].to_python_expr(var_name)
            b = self.children[1].to_python_expr(var_name)
            binary_map = {
                "add": f"({a} + {b})",
                "sub": f"({a} - {b})",
                "mul": f"({a} * {b})",
                "div": f"safe_div({a}, {b})",
                "max": f"torch.maximum({a}, {b})",
                "min": f"torch.minimum({a}, {b})",
            }
            return binary_map.get(name, a)

        return var_name

    def get_depth(self) -> int:
        if not self.children:
            return 1
        return 1 + max(c.get_depth() for c in self.children)

    def count_nodes(self) -> int:
        return 1 + sum(c.count_nodes() for c in self.children)

    def prune_to_depth(self, max_depth: int):
        """Asegura que el árbol no supere max_depth reemplazando subárboles profundos por 'x'."""
        if max_depth <= 1:
            if self.children:
                self.value = "x"
                self.children = []
            return
        for child in self.children:
            child.prune_to_depth(max_depth - 1)


class NeuronGenome:
    """Genoma completo de una neurona (árbol de expresión simbólica)."""

    def __init__(self, max_depth: int = 4):
        self.max_depth = max(int(max_depth), 1)
        self.root = self._random_tree(self.max_depth)
        self.fitness = -np.inf
        self.metrics: Dict = {}

    def _random_tree(self, depth: int) -> GeneNode:
        if depth <= 0 or (depth < 3 and random.random() < 0.3):
            if random.random() < 0.8:
                return GeneNode("x")
            return GeneNode(random.gauss(0, 1))

        primitive = random.choice(PRIMITIVE_OPS)
        arity = primitive[1]
        children = [self._random_tree(depth - 1) for _ in range(arity)]
        return GeneNode(primitive, children)

    def mutate(self, mutation_rate: float = 0.3):
        if random.random() > mutation_rate:
            return

        mutation_type = random.choice(["subtree", "node", "constant", "prune", "grow"])

        if mutation_type == "subtree":
            nodes = self._get_all_nodes(self.root)
            if nodes:
                target = random.choice(nodes)
                new_subtree = self._random_tree(depth=min(2, self.max_depth))
                target.value = new_subtree.value
                target.children = new_subtree.children

        elif mutation_type == "node":
            nodes = [n for n in self._get_all_nodes(self.root) if isinstance(n.value, tuple)]
            if nodes:
                target = random.choice(nodes)
                old_arity = target.value[1]
                same_arity_ops = [op for op in PRIMITIVE_OPS if op[1] == old_arity]
                if same_arity_ops:
                    target.value = random.choice(same_arity_ops)

        elif mutation_type == "constant":
            nodes = [n for n in self._get_all_nodes(self.root) if isinstance(n.value, (int, float))]
            if nodes:
                target = random.choice(nodes)
                target.value += random.gauss(0, 0.1)

        elif mutation_type == "prune":
            if self.root.get_depth() > 2:
                nodes = self._get_all_nodes(self.root)
                if len(nodes) > 1:
                    target = random.choice(nodes[1:])
                    target.value = "x"
                    target.children = []

        elif mutation_type == "grow":
            if self.root.get_depth() < self.max_depth:
                nodes = [n for n in self._get_all_nodes(self.root) if n.value == "x"]
                if nodes:
                    target = random.choice(nodes)
                    new_subtree = self._random_tree(depth=min(2, self.max_depth))
                    target.value = new_subtree.value
                    target.children = new_subtree.children

        self.root.prune_to_depth(self.max_depth + 1)

    def crossover(self, other: "NeuronGenome") -> "NeuronGenome":
        child = NeuronGenome(max_depth=self.max_depth)
        tree_a = self.root.clone()
        tree_b = other.root.clone()

        nodes_a = self._get_all_nodes(tree_a)
        nodes_b = self._get_all_nodes(tree_b)

        if len(nodes_a) > 1 and len(nodes_b) > 1:
            cut_a = random.choice(nodes_a[1:])
            cut_b = random.choice(nodes_b)
            cut_a.value = cut_b.value
            cut_a.children = cut_b.children

        tree_a.prune_to_depth(max(self.max_depth + 2, 6))
        child.root = tree_a
        return child

    def _get_all_nodes(self, node: GeneNode) -> List[GeneNode]:
        nodes = [node]
        for child in node.children:
            nodes.extend(self._get_all_nodes(child))
        return nodes

    def to_string(self) -> str:
        return str(self.root)

    def to_python_expr(self, var_name: str = "x_norm") -> str:
        return self.root.to_python_expr(var_name)

    def complexity(self) -> int:
        return self.root.count_nodes()


# ============================================================================
# NEURONA COMPILADA (PyTorch Module)
# ============================================================================


class CompiledNeuron(nn.Module):
    """Neurona PyTorch compilada desde un genoma compatible con 2D, 3D, 4D y 5D."""

    def __init__(self, genome: NeuronGenome, num_channels: int = 16):
        super().__init__()
        if num_channels <= 0:
            raise ValueError(f"num_channels must be positive, got {num_channels}")
        self.genome = genome
        self.num_channels = num_channels

        self.alpha = nn.Parameter(torch.ones(num_channels))
        self.beta = nn.Parameter(torch.zeros(num_channels))

        self.norm = nn.GroupNorm(num_channels, num_channels, affine=True)

    def _normalize(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim > 2 and math.prod(x.shape[2:]) > 1:
            return self.norm(x)
        if self.num_channels == 1:
            w = self.norm.weight.reshape(1, 1, *([1] * (x.ndim - 2)))
            b = self.norm.bias.reshape(1, 1, *([1] * (x.ndim - 2)))
            return x * w + b
        if x.ndim == 2:
            return F.layer_norm(
                x, (self.num_channels,), weight=self.norm.weight, bias=self.norm.bias
            )
        x_flat = x.reshape(x.shape[0], self.num_channels)
        return F.layer_norm(
            x_flat, (self.num_channels,), weight=self.norm.weight, bias=self.norm.bias
        ).reshape(x.shape)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim < 2 or x.shape[1] != self.num_channels:
            raise ValueError(
                f"Expected tensor with {self.num_channels} channels at dim 1, got {tuple(x.shape)}"
            )
        x_norm = self._normalize(x)
        result = self._eval_node(self.genome.root, x_norm)
        shape = [1, self.num_channels] + [1] * (x.ndim - 2)
        return result * self.alpha.reshape(*shape) + self.beta.reshape(*shape)

    def _eval_node(self, node: GeneNode, x: torch.Tensor) -> torch.Tensor:
        if node.value == "x":
            return x
        if isinstance(node.value, (int, float)):
            return torch.full_like(x, float(node.value))

        _, arity, func, _ = node.value
        if arity == 1:
            return func(self._eval_node(node.children[0], x))
        if arity == 2:
            arg1 = self._eval_node(node.children[0], x)
            arg2 = self._eval_node(node.children[1], x)
            return func(arg1, arg2)
        return x


# ============================================================================
# GENERADOR GENÉTICO
# ============================================================================


class GeneticNeuronGenerator:
    """
    Generador de neuronas usando algoritmos genéticos con:
    - Zero-cost proxy normalizado en [0, 100] (salud de gradientes)
    - Proxy de entrenamiento real en 2D spirals (no invariante a traslación)
    """

    def __init__(
        self,
        population_size: int = 50,
        max_depth: int = 4,
        mutation_rate: float = 0.3,
        crossover_rate: float = 0.7,
        elitism: int = 5,
        device: str = "cuda",
    ):
        self.population_size = max(int(population_size), 1)
        self.max_depth = max(int(max_depth), 1)
        self.mutation_rate = float(mutation_rate)
        self.crossover_rate = float(crossover_rate)
        self.elitism = min(max(int(elitism), 1), self.population_size)
        self.device = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")

        self.population: List[NeuronGenome] = []
        self.best_genome: Optional[NeuronGenome] = None
        self.generation = 0
        self.history: List[Dict] = []

    def initialize_population(self):
        self.population = [NeuronGenome(max_depth=self.max_depth) for _ in range(self.population_size)]
        print(f"🧬 Población inicializada: {self.population_size} genomas")

    def evaluate_fitness(self, genome: NeuronGenome, quick: bool = False) -> float:
        """Evalúa fitness en escala unificada [0, 100] (o 0.0 si la neurona es tóxica)."""
        try:
            proxy_score = self._jacobian_proxy(genome)
            if proxy_score <= 0.0:
                return 0.0

            if quick:
                return float(proxy_score)

            training_score = self._training_proxy(genome, epochs=15)
            complexity_penalty = genome.complexity() * 0.1
            final_score = max(0.0, min(100.0, (proxy_score * 0.3 + training_score * 0.7) - complexity_penalty))
            return float(final_score)
        except Exception as exc:
            print(f"⚠️ Error evaluando genoma: {exc}")
            return 0.0

    def _jacobian_proxy(self, genome: NeuronGenome) -> float:
        """Zero-cost proxy normalizado en [0, 100]: mide estabilidad de gradientes."""
        try:
            model = CompiledNeuron(genome, num_channels=16).to(self.device)
            x = torch.randn(16, 16, 14, 14, device=self.device, requires_grad=True)
            y = model(x)
            if not torch.isfinite(y).all():
                return 0.0

            y.sum().backward()
            if x.grad is None:
                return 0.0

            grad = x.grad
            if not torch.isfinite(grad).all():
                return 0.0

            grad_mean = grad.abs().mean().item()
            grad_std = grad.std().item()
            grad_max = grad.abs().max().item()
            if grad_mean < 1e-7 or grad_max > 1e3:
                return 0.0

            deviation = abs(math.log(grad_mean + 1e-6))
            raw = 100.0 * math.exp(-0.5 * deviation - 0.05 * min(grad_std, 20.0))
            return float(max(0.0, min(100.0, raw)))
        except Exception:
            return 0.0

    def _training_proxy(self, genome: NeuronGenome, epochs: int = 15) -> float:
        """Entrenamiento rápido en clasificación 2D Spiral (MLP no invariante a traslación)."""
        try:
            model = nn.Sequential(
                nn.Linear(2, 16),
                CompiledNeuron(genome, num_channels=16),
                nn.Linear(16, 16),
                CompiledNeuron(genome, num_channels=16),
                nn.Linear(16, 2),
            ).to(self.device)

            optimizer = torch.optim.Adam(model.parameters(), lr=0.02)
            criterion = nn.CrossEntropyLoss()

            x_train, y_train = self._generate_spiral_data(batch_size=128)
            x_test, y_test = self._generate_spiral_data(batch_size=128)

            model.train()
            for _ in range(epochs):
                optimizer.zero_grad()
                out = model(x_train)
                loss = criterion(out, y_train)
                if not torch.isfinite(loss):
                    return 0.0
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            model.eval()
            with torch.no_grad():
                out_test = model(x_test)
                if not torch.isfinite(out_test).all():
                    return 0.0
                acc = (out_test.argmax(dim=1) == y_test).float().mean().item()
            return float(acc * 100.0)
        except Exception:
            return 0.0

    def _generate_spiral_data(self, batch_size: int = 128) -> Tuple[torch.Tensor, torch.Tensor]:
        """Genera coordenadas 2D de dos espirales entrelazadas normalizadas a [-1, 1]."""
        n_per_class = max(batch_size // 2, 1)
        theta = np.sqrt(np.random.rand(n_per_class)) * 2.0 * np.pi
        r = 2.0 * theta + np.pi

        x_a = np.cos(theta) * r
        y_a = np.sin(theta) * r
        x_b = -np.cos(theta) * r
        y_b = -np.sin(theta) * r

        coords = np.concatenate(
            [np.stack([x_a, y_a], axis=1), np.stack([x_b, y_b], axis=1)],
            axis=0,
        )
        # Normalizar al rango [-1, 1] usando radio máximo teórico (5*pi)
        coords = coords / (5.0 * np.pi)
        labels = np.concatenate([np.zeros(n_per_class), np.ones(n_per_class)])

        x_tensor = torch.tensor(coords, dtype=torch.float32, device=self.device)
        y_tensor = torch.tensor(labels, dtype=torch.long, device=self.device)
        return x_tensor, y_tensor

    def selection(self, k: int = 3) -> NeuronGenome:
        k_eff = min(k, len(self.population))
        tournament = random.sample(self.population, k_eff)
        return max(tournament, key=lambda g: g.fitness)

    def evolve(self, generations: int = 20, verbose: bool = True):
        if not self.population:
            self.initialize_population()

        if generations <= 0:
            if self.best_genome is None and self.population:
                self.population[0].fitness = self.evaluate_fitness(self.population[0], quick=True)
                self.best_genome = copy.deepcopy(self.population[0])
            return

        for gen in range(1, generations + 1):
            self.generation = gen

            if verbose:
                print(f"\n🧬 GENERACIÓN {gen}/{generations}")
                print("=" * 50)

            for genome in self.population:
                genome.fitness = self.evaluate_fitness(genome, quick=True)

            self.population.sort(key=lambda g: g.fitness, reverse=True)

            top_k = min(len(self.population), max(3, self.population_size // 5))
            for genome in self.population[:top_k]:
                genome.fitness = self.evaluate_fitness(genome, quick=False)

            self.population.sort(key=lambda g: g.fitness, reverse=True)

            if self.best_genome is None or self.population[0].fitness > self.best_genome.fitness:
                self.best_genome = copy.deepcopy(self.population[0])

            fitnesses = [float(g.fitness) for g in self.population]
            avg_fitness = float(np.mean(fitnesses))
            best_fitness = float(fitnesses[0])

            self.history.append(
                {
                    "generation": gen,
                    "best_fitness": best_fitness,
                    "avg_fitness": avg_fitness,
                    "best_formula": self.population[0].to_string(),
                }
            )

            if verbose:
                print(f"   Best Fitness: {best_fitness:.4f}")
                print(f"   Avg Fitness:  {avg_fitness:.4f}")
                print(f"   Best Formula: {self.population[0].to_string()}")
                print(f"   Complexity:   {self.population[0].complexity()} nodes")

            new_population = [copy.deepcopy(g) for g in self.population[: self.elitism]]

            while len(new_population) < self.population_size:
                parent1 = self.selection()
                if random.random() < self.crossover_rate and len(self.population) > 1:
                    parent2 = self.selection()
                    child = parent1.crossover(parent2)
                else:
                    child = copy.deepcopy(parent1)
                child.mutate(self.mutation_rate)
                new_population.append(child)

            self.population = new_population

        if verbose and self.best_genome is not None:
            print("\n🏆 EVOLUCIÓN COMPLETA")
            print(f"   Mejor Neurona: {self.best_genome.to_string()}")
            print(f"   Fitness Final: {self.best_genome.fitness:.4f}")

    def get_best_neuron(self, num_channels: int = 16) -> CompiledNeuron:
        if self.best_genome is None:
            raise ValueError("No hay genoma disponible. Ejecuta evolve() primero.")
        return CompiledNeuron(self.best_genome, num_channels=num_channels).to(self.device)

    def export_best(self, path: str):
        if self.best_genome is None:
            raise ValueError("No hay genoma disponible.")

        data = {
            "formula": self.best_genome.to_string(),
            "python_expr": self.best_genome.to_python_expr(),
            "fitness": float(self.best_genome.fitness),
            "complexity": int(self.best_genome.complexity()),
            "generation": int(self.generation),
            "history": self.history,
        }

        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

        print(f"✅ Genoma exportado a: {path}")
