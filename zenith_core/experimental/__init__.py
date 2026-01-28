"""
🧬 ZENITH EXPERIMENTAL LABORATORY
==================================
Sistema de investigación automática para descubrimiento de nuevas arquitecturas neuronales.

Componentes:
- Generators: Algoritmos genéticos y NAS para crear nuevas neuronas
- Evaluators: Benchmarks estandarizados para evaluar rendimiento
- Registry: Base de datos de neuronas descubiertas
- Integrator: Sistema para integrar neuronas exitosas al core

Author: Luis Agreda
License: MIT
"""

from .neuron_lab import NeuronLaboratory
from .generators.genetic_generator import GeneticNeuronGenerator
from .generators.nas_generator import NASGenerator
from .evaluators.benchmark_suite import BenchmarkSuite
from .registry.neuron_registry import NeuronRegistry

__all__ = [
    'NeuronLaboratory',
    'GeneticNeuronGenerator',
    'NASGenerator',
    'BenchmarkSuite',
    'NeuronRegistry'
]

__version__ = '1.0.0'
