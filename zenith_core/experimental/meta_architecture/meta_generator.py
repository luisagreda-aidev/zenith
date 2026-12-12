"""
🏗️ META-ARCHITECTURE GENERATOR (CORREGIDO)
==========================================
Correcciones aplicadas:
- Todos los módulos generados (incluidos Conv2d de downsampling, heads y WideArchitecture)
  se mueven consistentemente a `self.device`
- Respeta `max_depth`, `use_meta_neurons` y `use_meta_blocks`
- Registra `self.architecture_config` dentro de `generate_architecture()`
- `export_architecture()` guarda el `state_dict()` completo (incluyendo `stem`)
- `EvolutionaryArchitectureSearch`: corrige bug de índice del ganador, hace fallback a CPU,
  y evita re-entrenar élites de forma sesgada entre generaciones
"""

import copy
import random
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from .meta_blocks import create_meta_block
from .meta_neurons import create_meta_neuron, safe_group_norm


class WideArchitecture(nn.Module):
    """Arquitectura paralela multi-rama."""

    def __init__(
        self,
        num_branches: int,
        base_channels: int,
        num_classes: int,
        use_meta_neurons: bool = True,
        use_meta_blocks: bool = True,
    ):
        super().__init__()
        self.num_branches = num_branches
        self.branches = nn.ModuleList()

        for _ in range(num_branches):
            branch_layers: List[nn.Module] = []
            if use_meta_blocks:
                branch_layers.append(create_meta_block("adaptive_residual", base_channels))
            if use_meta_neurons:
                num_heads = 4 if base_channels % 4 == 0 else 1
                branch_layers.append(create_meta_neuron("attention", base_channels, num_heads=num_heads))
            if use_meta_blocks:
                branch_layers.append(create_meta_block("dynamic_dense", base_channels, growth_rate=16, num_layers=2))
            if not branch_layers:
                branch_layers.append(nn.Conv2d(base_channels, base_channels, 3, padding=1))
            self.branches.append(nn.Sequential(*branch_layers))

        self.fusion = nn.Conv2d(base_channels * num_branches, base_channels, 1)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(base_channels, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        branch_outputs = [branch(x) for branch in self.branches]
        concat = torch.cat(branch_outputs, dim=1)
        fused = self.fusion(concat)
        return self.head(fused)


class MetaArchitectureGenerator(nn.Module):
    """Generador de arquitecturas neuronales completas (hybrid, deep, wide, fractal, quantum)."""

    def __init__(
        self,
        input_channels: int = 3,
        num_classes: int = 10,
        base_channels: int = 64,
        max_depth: int = 20,
        use_meta_neurons: bool = True,
        use_meta_blocks: bool = True,
        device: str = "cuda",
    ):
        super().__init__()
        self.input_channels = input_channels
        self.num_classes = num_classes
        self.base_channels = base_channels
        self.max_depth = max(int(max_depth), 2)
        self.use_meta_neurons = use_meta_neurons
        self.use_meta_blocks = use_meta_blocks
        self.device = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")

        self.stem = nn.Sequential(
            nn.Conv2d(input_channels, base_channels, 3, stride=1, padding=1),
            safe_group_norm(base_channels),
            nn.GELU(),
        ).to(self.device)

        self.architecture: Optional[nn.Module] = None
        self.architecture_config: Optional[Dict] = None

    def generate_architecture(
        self,
        architecture_type: str = "hybrid",
        complexity: str = "high",
    ) -> nn.Module:
        builders = {
            "hybrid": self._generate_hybrid_architecture,
            "deep": self._generate_deep_architecture,
            "wide": self._generate_wide_architecture,
            "fractal": self._generate_fractal_architecture,
            "quantum": self._generate_quantum_architecture,
        }
        if architecture_type not in builders:
            raise ValueError(
                f"Unknown architecture type: {architecture_type}. Available: {list(builders.keys())}"
            )

        arch = builders[architecture_type](complexity).to(self.device)
        self.architecture = arch
        self.architecture_config = {
            "type": architecture_type,
            "complexity": complexity,
            "base_channels": self.base_channels,
            "max_depth": self.max_depth,
            "use_meta_neurons": self.use_meta_neurons,
            "use_meta_blocks": self.use_meta_blocks,
        }
        return arch

    def _generate_hybrid_architecture(self, complexity: str) -> nn.Module:
        depth_map = {"low": 4, "medium": 8, "high": 12, "extreme": 16}
        depth = min(depth_map.get(complexity, 8), self.max_depth)

        layers: List[nn.Module] = []
        current_channels = self.base_channels
        stage_len = max(depth // 4, 1)

        if self.use_meta_blocks:
            for i in range(stage_len):
                if i % 3 == 0:
                    layers.append(create_meta_block("adaptive_residual", current_channels, num_layers=2))
                elif i % 3 == 1:
                    layers.append(create_meta_block("dynamic_dense", current_channels, growth_rate=16, num_layers=2))
                else:
                    layers.append(create_meta_block("fractal", current_channels, num_columns=2, depth=2))

                if i % 2 == 1 and i < stage_len - 1 and current_channels < 256:
                    layers.append(nn.Conv2d(current_channels, current_channels * 2, 3, stride=2, padding=1))
                    current_channels *= 2

        if self.use_meta_neurons:
            for i in range(stage_len):
                mod = i % 4
                if mod == 0:
                    num_heads = 4 if current_channels % 4 == 0 else 1
                    layers.append(create_meta_neuron("attention", current_channels, num_heads=num_heads))
                elif mod == 1:
                    layers.append(create_meta_neuron("liquid", current_channels))
                elif mod == 2:
                    layers.append(create_meta_neuron("hyper", current_channels))
                else:
                    layers.append(create_meta_neuron("memory", current_channels))

        if self.use_meta_blocks:
            for i in range(stage_len):
                if i % 2 == 0:
                    layers.append(create_meta_block("neural_ode", current_channels))
                else:
                    layers.append(create_meta_block("adaptive_depth", current_channels, max_depth=3))
            layers.append(create_meta_block("quantum", current_channels, num_architectures=4))

        hidden = max(current_channels // 2, 16)
        layers.append(
            nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Linear(current_channels, hidden),
                nn.GELU(),
                nn.Dropout(0.3),
                nn.Linear(hidden, self.num_classes),
            )
        )
        return nn.Sequential(*layers)

    def _generate_deep_architecture(self, complexity: str) -> nn.Module:
        depth_map = {"low": 4, "medium": 8, "high": 12, "extreme": 20}
        depth = min(depth_map.get(complexity, 8), self.max_depth)

        layers: List[nn.Module] = []
        current_channels = self.base_channels

        for i in range(depth):
            if self.use_meta_blocks:
                layers.append(create_meta_block("neural_ode", current_channels, default_steps=3))
            else:
                layers.append(
                    nn.Sequential(
                        nn.Conv2d(current_channels, current_channels, 3, padding=1),
                        safe_group_norm(current_channels),
                        nn.GELU(),
                    )
                )

            if i % 6 == 5 and i < depth - 1 and current_channels < 256:
                layers.append(nn.Conv2d(current_channels, current_channels * 2, 3, stride=2, padding=1))
                current_channels *= 2

        layers.append(
            nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Linear(current_channels, self.num_classes),
            )
        )
        return nn.Sequential(*layers)

    def _generate_wide_architecture(self, complexity: str) -> nn.Module:
        width_map = {"low": 2, "medium": 3, "high": 4, "extreme": 6}
        num_branches = width_map.get(complexity, 3)
        return WideArchitecture(
            num_branches=num_branches,
            base_channels=self.base_channels,
            num_classes=self.num_classes,
            use_meta_neurons=self.use_meta_neurons,
            use_meta_blocks=self.use_meta_blocks,
        )

    def _generate_fractal_architecture(self, complexity: str) -> nn.Module:
        depth_map = {"low": 2, "medium": 3, "high": 4, "extreme": 4}
        fractal_depth = min(depth_map.get(complexity, 3), self.max_depth)

        layers: List[nn.Module] = []
        current_channels = self.base_channels

        for level in range(fractal_depth):
            layers.append(create_meta_block("fractal", current_channels, num_columns=3, depth=3))
            if level < fractal_depth - 1 and current_channels < 256:
                layers.append(nn.Conv2d(current_channels, current_channels * 2, 3, stride=2, padding=1))
                current_channels *= 2

        layers.append(
            nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Linear(current_channels, self.num_classes),
            )
        )
        return nn.Sequential(*layers)

    def _generate_quantum_architecture(self, complexity: str) -> nn.Module:
        num_superpositions_map = {"low": 2, "medium": 4, "high": 4, "extreme": 6}
        num_superpositions = num_superpositions_map.get(complexity, 4)
        stages = min(3, self.max_depth)

        layers: List[nn.Module] = []
        current_channels = self.base_channels

        for i in range(stages):
            layers.append(create_meta_block("quantum", current_channels, num_architectures=num_superpositions))
            if i < stages - 1 and current_channels < 256:
                layers.append(nn.Conv2d(current_channels, current_channels * 2, 3, stride=2, padding=1))
                current_channels *= 2

        layers.append(
            nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Linear(current_channels, self.num_classes),
            )
        )
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.architecture is None:
            raise RuntimeError("Architecture not generated. Call generate_architecture() first.")
        x = self.stem(x)
        return self.architecture(x)

    def get_architecture_summary(self) -> Dict:
        if self.architecture is None:
            return {"status": "No architecture generated"}

        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        cfg = self.architecture_config or {}
        return {
            "total_parameters": total_params,
            "trainable_parameters": trainable_params,
            "architecture_type": cfg.get("type", "unknown"),
            "complexity": cfg.get("complexity", "unknown"),
            "num_layers": len(list(self.architecture.modules())),
            "base_channels": self.base_channels,
            "max_depth": self.max_depth,
        }

    def export_architecture(self, path: str):
        """Exporta el modelo completo (incluyendo stem + architecture + config)."""
        if self.architecture is None:
            raise RuntimeError("No architecture to export")

        torch.save(
            {
                "state_dict": self.state_dict(),
                "stem_state_dict": self.stem.state_dict(),
                "architecture_state_dict": self.architecture.state_dict(),
                "config": self.architecture_config,
                "summary": self.get_architecture_summary(),
            },
            path,
        )
        print(f"✅ Arquitectura completa exportada: {path}")


# ============================================================================
# EVOLUTIONARY ARCHITECTURE SEARCH
# ============================================================================


class EvolutionaryArchitectureSearch:
    """Búsqueda evolutiva de arquitecturas con seguimiento correcto del ganador."""

    def __init__(
        self,
        population_size: int = 20,
        generations: int = 10,
        mutation_rate: float = 0.3,
        base_channels: int = 32,
        device: str = "cuda",
    ):
        self.population_size = max(int(population_size), 1)
        self.generations = max(int(generations), 1)
        self.mutation_rate = float(mutation_rate)
        self.base_channels = int(base_channels)
        self.device = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")

        self.population: List[MetaArchitectureGenerator] = []
        self.fitness_scores: List[Optional[float]] = []

    def initialize_population(self, input_channels: int, num_classes: int):
        self.population = []
        self.fitness_scores = []

        arch_types = ["hybrid", "deep", "wide", "fractal", "quantum"]
        complexities = ["low", "medium"]

        for _ in range(self.population_size):
            generator = MetaArchitectureGenerator(
                input_channels=input_channels,
                num_classes=num_classes,
                base_channels=self.base_channels,
                device=str(self.device),
            )
            arch_type = random.choice(arch_types)
            complexity = random.choice(complexities)
            generator.generate_architecture(arch_type, complexity)
            self.population.append(generator)
            self.fitness_scores.append(None)

        print(f"🧬 Población inicializada: {self.population_size} arquitecturas")

    def evaluate_fitness(
        self,
        architecture: MetaArchitectureGenerator,
        train_loader,
        val_loader,
        epochs: int = 3,
    ) -> float:
        architecture = architecture.to(self.device)
        optimizer = torch.optim.Adam(architecture.parameters(), lr=0.001)
        criterion = nn.CrossEntropyLoss()

        architecture.train()
        for _ in range(epochs):
            for x, y in train_loader:
                x = x.to(self.device)
                y = y.to(self.device).reshape(-1).long()

                optimizer.zero_grad()
                out = architecture(x)
                loss = criterion(out, y)
                if not torch.isfinite(loss):
                    return -1e6
                loss.backward()
                optimizer.step()

        architecture.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(self.device)
                y = y.to(self.device).reshape(-1).long()
                pred = architecture(x).argmax(dim=1)
                correct += (pred == y).sum().item()
                total += y.size(0)

        accuracy = (100.0 * correct / total) if total > 0 else 0.0
        num_params = sum(p.numel() for p in architecture.parameters())
        complexity_penalty = num_params / 1e6
        return float(accuracy - complexity_penalty * 0.1)

    def evolve(
        self,
        train_loader,
        val_loader,
        verbose: bool = True,
        eval_epochs: int = 3,
    ) -> MetaArchitectureGenerator:
        if not self.population:
            raise RuntimeError("Population is empty. Call initialize_population() first.")

        best_overall: Optional[MetaArchitectureGenerator] = None
        best_overall_fitness = float("-inf")

        for generation in range(self.generations):
            if verbose:
                print(f"\n🧬 GENERACIÓN {generation + 1}/{self.generations}")

            # Evaluar solo individuos nuevos (caché para élites evita sesgo por épocas acumuladas)
            evaluated_scores: List[float] = []
            for i, arch in enumerate(self.population):
                cached = self.fitness_scores[i] if i < len(self.fitness_scores) else None
                if cached is None:
                    fitness = self.evaluate_fitness(arch, train_loader, val_loader, epochs=eval_epochs)
                else:
                    fitness = cached
                evaluated_scores.append(fitness)

                if fitness > best_overall_fitness:
                    best_overall_fitness = fitness
                    best_overall = copy.deepcopy(arch)

                if verbose:
                    print(f"   Arquitectura {i + 1}: Fitness = {fitness:.2f}")

            self.fitness_scores = list(evaluated_scores)

            if generation == self.generations - 1:
                break

            sorted_indices = sorted(
                range(len(evaluated_scores)),
                key=lambda idx: evaluated_scores[idx],
                reverse=True,
            )

            elite_size = max(1, self.population_size // 2)
            elite_pairs: List[Tuple[MetaArchitectureGenerator, float]] = [
                (self.population[idx], evaluated_scores[idx]) for idx in sorted_indices[:elite_size]
            ]

            new_population = [pair[0] for pair in elite_pairs]
            new_scores: List[Optional[float]] = [pair[1] for pair in elite_pairs]

            while len(new_population) < self.population_size:
                parent, _ = random.choice(elite_pairs)
                child = MetaArchitectureGenerator(
                    input_channels=parent.input_channels,
                    num_classes=parent.num_classes,
                    base_channels=parent.base_channels,
                    device=str(self.device),
                )
                parent_cfg = parent.architecture_config or {"type": "hybrid", "complexity": "low"}

                if random.random() < self.mutation_rate:
                    arch_type = random.choice(["hybrid", "deep", "wide", "fractal", "quantum"])
                else:
                    arch_type = parent_cfg["type"]

                if random.random() < self.mutation_rate:
                    complexity = random.choice(["low", "medium"])
                else:
                    complexity = parent_cfg["complexity"]

                child.generate_architecture(arch_type, complexity)
                new_population.append(child)
                new_scores.append(None)

            self.population = new_population
            self.fitness_scores = new_scores

        assert best_overall is not None
        return best_overall
