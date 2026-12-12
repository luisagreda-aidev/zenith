"""
🧬 NEURON LABORATORY
====================
Sistema integrado para descubrimiento automático de neuronas.

Correcciones aplicadas:
- Fallback automático de device ('cuda' -> 'cpu' cuando no hay GPU)
- integrate_to_core() compila código PyTorch ejecutable real (sin placeholder identity)
- discover_hybrid() inyecta el candidato genético dentro del search space de NAS
- plot_experiment_history() usa backend headless cuando guarda a disco y cierra figuras
"""

import ast
import copy
import json
import os
import re
from datetime import datetime
from typing import Dict, List, Optional

import torch

from .evaluators.benchmark_suite import BenchmarkSuite
from .generators.genetic_generator import CompiledNeuron, GeneticNeuronGenerator
from .generators.nas_generator import NASGenerator
from .registry.neuron_registry import NeuronRegistry


def _sanitize_class_name(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]+", "_", name).strip("_")
    if not cleaned:
        cleaned = "DiscoveredNeuron"
    if cleaned[0].isdigit():
        cleaned = f"Neuron_{cleaned}"
    return cleaned


def _nas_op_to_python_expr(op_name: str, var_name: str = "x_norm") -> str:
    mapping = {
        "identity": var_name,
        "tanh": f"torch.tanh({var_name})",
        "sigmoid": f"torch.sigmoid({var_name})",
        "sine": f"torch.sin({var_name})",
        "charbonnier": f"torch.sqrt({var_name} ** 2 + 1e-6)",
        "prelu": f"F.leaky_relu({var_name}, negative_slope=0.25)",
        "swish": f"F.silu({var_name})",
        "silu": f"F.silu({var_name})",
        "mish": f"F.mish({var_name})",
        "gaussian": f"torch.exp(-({var_name} ** 2))",
        "polynomial": f"torch.tanh({var_name}) + 0.1 * (torch.tanh({var_name}) ** 3)",
        "adaptive_mix": f"(F.silu({var_name}) + torch.sin({var_name}) + torch.sqrt({var_name} ** 2 + 1e-4)) / 3.0",
        "gelu": f"F.gelu({var_name})",
        "hardswish": f"F.hardswish({var_name})",
        "elu": f"F.elu({var_name})",
        "relu": f"F.relu({var_name})",
    }
    return mapping.get(op_name.lower(), f"F.silu({var_name})")


class NeuronLaboratory:
    """Laboratorio completo para investigación, evaluación e integración de neuronas."""

    def __init__(
        self,
        registry_dir: str = "experiments/neuron_registry",
        device: str = "cuda",
        verbose: bool = True,
    ):
        self.registry_dir = registry_dir
        self.device = str(
            torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
        )
        self.verbose = verbose

        self.registry = NeuronRegistry(registry_dir)
        self.benchmark_suite = BenchmarkSuite(self.device)

        self.genetic_generator: Optional[GeneticNeuronGenerator] = None
        self.nas_generator: Optional[NASGenerator] = None
        self.experiment_history: List[Dict] = []

        if verbose:
            print("\n" + "=" * 80)
            print("🧬 ZENITH NEURON LABORATORY")
            print("=" * 80)
            print(f"   Registry:           {registry_dir}")
            print(f"   Device:             {self.device}")
            print(f"   Registered Neurons: {len(self.registry.index)}")
            print("=" * 80 + "\n")

    # ========================================================================
    # DISCOVERY WORKFLOWS
    # ========================================================================

    def discover_genetic(
        self,
        population_size: int = 50,
        generations: int = 20,
        max_depth: int = 4,
        num_channels: int = 16,
        auto_register: bool = True,
        record_history: bool = True,
    ) -> Dict:
        if self.verbose:
            print("\n🧬 INICIANDO DESCUBRIMIENTO GENÉTICO")
            print("=" * 60)

        self.genetic_generator = GeneticNeuronGenerator(
            population_size=population_size,
            max_depth=max_depth,
            device=self.device,
        )
        self.genetic_generator.evolve(generations=generations, verbose=self.verbose)

        best_neuron = self.genetic_generator.get_best_neuron(num_channels=num_channels)
        best_genome = self.genetic_generator.best_genome

        if self.verbose:
            print("\n✅ Evolución completa")
            print(f"   Mejor fórmula: {best_genome.to_string()}")
            print(f"   Fitness:       {best_genome.fitness:.4f}")
            print("\n🧪 Evaluando con Benchmark Suite...")

        benchmark_results = self.benchmark_suite.run_all(best_neuron, verbose=self.verbose)

        neuron_id = None
        if auto_register:
            neuron_id = self.registry.register(
                name=f"Genetic_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                formula=best_genome.to_string(),
                source="genetic",
                metrics=benchmark_results,
                neuron_module=best_neuron,
                metadata={
                    "population_size": population_size,
                    "generations": generations,
                    "max_depth": max_depth,
                    "complexity": best_genome.complexity(),
                    "python_expr": best_genome.to_python_expr("x_norm"),
                },
            )

        experiment = {
            "type": "genetic",
            "timestamp": datetime.now().isoformat(),
            "neuron_id": neuron_id,
            "formula": best_genome.to_string(),
            "python_expr": best_genome.to_python_expr("x_norm"),
            "fitness": float(best_genome.fitness),
            "benchmark_results": benchmark_results,
            "parameters": {
                "population_size": population_size,
                "generations": generations,
                "max_depth": max_depth,
                "num_channels": num_channels,
            },
        }
        if record_history:
            self.experiment_history.append(experiment)
        return experiment

    def discover_nas(
        self,
        train_loader,
        val_loader,
        strategy: str = "darts",
        epochs: int = 20,
        num_channels: int = 16,
        extra_ops: Optional[List] = None,
        auto_register: bool = True,
        record_history: bool = True,
    ) -> Dict:
        if self.verbose:
            print(f"\n🔬 INICIANDO NAS ({strategy.upper()})")
            print("=" * 60)

        self.nas_generator = NASGenerator(
            num_channels=num_channels,
            strategy=strategy,
            device=self.device,
            extra_ops=extra_ops,
        )
        best_architecture = self.nas_generator.search(
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=epochs,
            verbose=self.verbose,
        )
        best_op = self.nas_generator.get_best_operation(num_channels=num_channels)

        if self.verbose:
            print("\n✅ Búsqueda completa")
            print(f"   Mejor arquitectura: {best_architecture}")
            print("\n🧪 Evaluando con Benchmark Suite...")

        benchmark_results = self.benchmark_suite.run_all(best_op, verbose=self.verbose)

        op_name = best_op.name if hasattr(best_op, "name") else type(best_op).__name__
        python_expr = (
            best_op.genome.to_python_expr("x_norm")
            if hasattr(best_op, "genome")
            else _nas_op_to_python_expr(op_name, "x_norm")
        )

        neuron_id = None
        if auto_register:
            neuron_id = self.registry.register(
                name=f"NAS_{strategy}_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                formula=str(best_architecture),
                source="nas",
                metrics=benchmark_results,
                neuron_module=best_op,
                metadata={
                    "strategy": strategy,
                    "epochs": epochs,
                    "num_channels": num_channels,
                    "operation_name": op_name,
                    "python_expr": python_expr,
                },
            )

        experiment = {
            "type": "nas",
            "strategy": strategy,
            "timestamp": datetime.now().isoformat(),
            "neuron_id": neuron_id,
            "architecture": best_architecture,
            "python_expr": python_expr,
            "benchmark_results": benchmark_results,
            "parameters": {
                "strategy": strategy,
                "epochs": epochs,
                "num_channels": num_channels,
            },
        }
        if record_history:
            self.experiment_history.append(experiment)
        return experiment

    def discover_hybrid(
        self,
        train_loader,
        val_loader,
        genetic_generations: int = 10,
        nas_epochs: int = 10,
        population_size: int = 20,
        max_depth: int = 4,
        nas_strategy: str = "darts",
        num_channels: int = 16,
        auto_register: bool = True,
    ) -> Dict:
        """
        Descubrimiento híbrido real:
        1. Fase 1: Evolución genética descubre una nueva fórmula candidata.
        2. Fase 2: Se inyecta esa neurona genética dentro del espacio de búsqueda NAS
           para competir y refinarse directamente frente al resto de operaciones.
        """
        if self.verbose:
            print("\n🔬 INICIANDO DESCUBRIMIENTO HÍBRIDO (Genetic -> NAS)")
            print("=" * 60)

        genetic_result = self.discover_genetic(
            population_size=population_size,
            generations=genetic_generations,
            max_depth=max_depth,
            num_channels=num_channels,
            auto_register=False,
            record_history=False,
        )

        best_genome = copy.deepcopy(self.genetic_generator.best_genome)
        extra_ops = [lambda g=best_genome, c=num_channels: CompiledNeuron(g, num_channels=c)]

        nas_result = self.discover_nas(
            train_loader=train_loader,
            val_loader=val_loader,
            strategy=nas_strategy,
            epochs=nas_epochs,
            num_channels=num_channels,
            extra_ops=extra_ops,
            auto_register=False,
            record_history=False,
        )

        genetic_score = float(genetic_result["benchmark_results"]["aggregate_score"])
        nas_score = float(nas_result["benchmark_results"]["aggregate_score"])

        if genetic_score > nas_score:
            winner = "genetic"
            best_result = copy.deepcopy(genetic_result)
        else:
            winner = "nas"
            best_result = copy.deepcopy(nas_result)

        if auto_register:
            if winner == "genetic":
                best_neuron = self.genetic_generator.get_best_neuron(num_channels=num_channels)
                formula = best_genome.to_string()
                py_expr = best_genome.to_python_expr("x_norm")
            else:
                best_neuron = self.nas_generator.get_best_operation(num_channels=num_channels)
                formula = str(self.nas_generator.best_architecture)
                py_expr = nas_result["python_expr"]

            neuron_id = self.registry.register(
                name=f"Hybrid_{winner}_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                formula=formula,
                source="hybrid",
                metrics=best_result["benchmark_results"],
                neuron_module=best_neuron,
                metadata={
                    "winner": winner,
                    "genetic_score": genetic_score,
                    "nas_score": nas_score,
                    "python_expr": py_expr,
                },
            )
            best_result["neuron_id"] = neuron_id

        experiment = {
            "type": "hybrid",
            "timestamp": datetime.now().isoformat(),
            "winner": winner,
            "genetic_result": genetic_result,
            "nas_result": nas_result,
            "best_result": best_result,
        }
        self.experiment_history.append(experiment)
        return experiment

    # ========================================================================
    # ANALYSIS & VISUALIZATION
    # ========================================================================

    def analyze_neuron(self, neuron_id: str) -> Dict:
        entry = self.registry.get(neuron_id)
        if entry is None:
            raise ValueError(f"Neurona no encontrada: {neuron_id}")

        strengths = []
        weaknesses = []
        for metric_name, metric_data in entry.metrics.items():
            if metric_name == "aggregate_score":
                continue
            if isinstance(metric_data, dict) and "score" in metric_data:
                score = float(metric_data["score"])
                if score > 80.0:
                    strengths.append(metric_name)
                elif score < 50.0:
                    weaknesses.append(metric_name)

        return {
            "neuron_id": neuron_id,
            "name": entry.name,
            "formula": entry.formula,
            "source": entry.source,
            "metrics": entry.metrics,
            "metadata": entry.metadata,
            "timestamp": entry.timestamp,
            "version": entry.version,
            "strengths": strengths,
            "weaknesses": weaknesses,
        }

    def compare_neurons(self, neuron_ids: List[str]) -> Dict:
        return self.registry.compare(neuron_ids)

    def get_leaderboard(self, n: int = 10):
        self.registry.print_leaderboard(n)

    def plot_experiment_history(self, save_path: Optional[str] = None):
        try:
            import matplotlib

            if save_path:
                matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            if not self.experiment_history:
                print("⚠️ No hay experimentos en el historial")
                return

            scores = []
            types = []
            for exp in self.experiment_history:
                if "benchmark_results" in exp:
                    scores.append(float(exp["benchmark_results"]["aggregate_score"]))
                elif "best_result" in exp:
                    scores.append(float(exp["best_result"]["benchmark_results"]["aggregate_score"]))
                else:
                    scores.append(0.0)
                types.append(exp["type"])

            fig, ax = plt.subplots(figsize=(12, 6))
            try:
                colors = {"genetic": "blue", "nas": "green", "hybrid": "purple"}
                for exp_type in sorted(set(types)):
                    indices = [i for i, t in enumerate(types) if t == exp_type]
                    ax.scatter(
                        indices,
                        [scores[i] for i in indices],
                        label=exp_type.capitalize(),
                        color=colors.get(exp_type, "gray"),
                        s=100,
                        alpha=0.7,
                    )

                ax.plot(range(len(scores)), scores, "k--", alpha=0.3)
                ax.set_xlabel("Experiment Number")
                ax.set_ylabel("Aggregate Score")
                ax.set_title("Neuron Discovery Progress")
                ax.legend()
                ax.grid(True, alpha=0.3)

                if save_path:
                    plt.savefig(save_path, dpi=300, bbox_inches="tight")
                    print(f"✅ Figura guardada: {save_path}")
                else:
                    plt.show()
            finally:
                plt.close(fig)
        except ImportError:
            print("⚠️ matplotlib no disponible")

    # ========================================================================
    # INTEGRATION (Real compiled PyTorch code)
    # ========================================================================

    def integrate_to_core(self, neuron_id: str, output_path: str):
        """Compila la neurona descubierta a un módulo PyTorch ejecutable real y válido."""
        entry = self.registry.get(neuron_id)
        if entry is None:
            raise ValueError(f"Neurona no encontrada: {neuron_id}")

        class_name = _sanitize_class_name(entry.name)
        python_expr = entry.metadata.get("python_expr")
        if not python_expr:
            op_name = entry.metadata.get("operation_name", "swish")
            python_expr = _nas_op_to_python_expr(op_name, "x_norm")

        # Validar sintaxis de la expresión antes de escribir
        ast.parse(python_expr, mode="eval")

        code = f'''"""
{entry.name}
{'=' * len(entry.name)}
Neurona compilada automáticamente por Zenith Laboratory.

Fórmula: {entry.formula}
Fuente:  {entry.source}
Score:   {entry.metrics.get('aggregate_score', 0):.2f}/100
Fecha:   {entry.timestamp}
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from zenith_core.layers.activations import safe_div


class {class_name}(nn.Module):
    """Neurona ejecutable compilada para tensores 2D, 3D, 4D y 5D."""

    def __init__(self, num_channels: int = 16):
        super().__init__()
        if num_channels <= 0:
            raise ValueError(f"num_channels must be positive, got {{num_channels}}")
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
        x_norm = self._normalize(x)
        result = {python_expr}
        shape = [1, self.num_channels] + [1] * (x.ndim - 2)
        return result * self.alpha.reshape(*shape) + self.beta.reshape(*shape)
'''
        # Validar que el archivo completo es Python sintácticamente válido
        ast.parse(code)

        parent = os.path.dirname(output_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(code)

        print(f"✅ Neurona compilada e integrada: {output_path}")
        print(f"   Clase:   {class_name}")
        print(f"   Fórmula: {entry.formula}")
        print(f"   Score:   {entry.metrics.get('aggregate_score', 0):.2f}/100")

    # ========================================================================
    # EXPORT & REPORTING
    # ========================================================================

    def export_experiment_report(self, output_path: str):
        report = {
            "generated": datetime.now().isoformat(),
            "total_experiments": len(self.experiment_history),
            "registry_stats": self.registry.stats(),
            "experiments": self.experiment_history,
            "leaderboard": self.registry.get_leaderboard(),
        }
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"✅ Reporte exportado: {output_path}")

    def save_state(self, path: str):
        state = {
            "registry_dir": self.registry_dir,
            "experiment_history": self.experiment_history,
            "timestamp": datetime.now().isoformat(),
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2)
        print(f"✅ Estado guardado: {path}")

    def load_state(self, path: str):
        with open(path, "r", encoding="utf-8") as f:
            state = json.load(f)
        self.experiment_history = state.get("experiment_history", [])
        print(f"✅ Estado cargado: {path} ({len(self.experiment_history)} experimentos)")
