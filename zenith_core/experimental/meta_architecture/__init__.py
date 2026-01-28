"""
🧬 META-ARCHITECTURE MODULE
===========================
Sistema revolucionario para generar arquitecturas neuronales avanzadas.

Componentes:
- meta_neurons: Neuronas con capacidades avanzadas (Liquid, Hyper, Attention, Memory, etc.)
- meta_blocks: Bloques adaptativos con topología dinámica
- meta_generator: Generador de arquitecturas completas

Uso:
    from zenith_core.experimental.meta_architecture import MetaArchitectureGenerator
    
    # Generar arquitectura revolucionaria
    generator = MetaArchitectureGenerator(input_channels=3, num_classes=10)
    architecture = generator.generate_architecture(architecture_type='hybrid', complexity='high')
    
    # Usar arquitectura
    output = generator(input_tensor)

Author: Luis Agreda
"""

from .meta_neurons import (
    LiquidNeuron,
    HyperNeuron,
    AttentionNeuron,
    MemoryNeuron,
    RecursiveNeuron,
    CapsuleNeuron,
    create_meta_neuron
)

from .meta_blocks import (
    AdaptiveResidualBlock,
    DynamicDenseBlock,
    NeuralODEBlock,
    AdaptiveDepthBlock,
    FractalBlock,
    QuantumSuperpositionBlock,
    create_meta_block
)

from .meta_generator import (
    MetaArchitectureGenerator,
    EvolutionaryArchitectureSearch
)

__all__ = [
    # Meta-Neurons
    'LiquidNeuron',
    'HyperNeuron',
    'AttentionNeuron',
    'MemoryNeuron',
    'RecursiveNeuron',
    'CapsuleNeuron',
    'create_meta_neuron',
    
    # Meta-Blocks
    'AdaptiveResidualBlock',
    'DynamicDenseBlock',
    'NeuralODEBlock',
    'AdaptiveDepthBlock',
    'FractalBlock',
    'QuantumSuperpositionBlock',
    'create_meta_block',
    
    # Generators
    'MetaArchitectureGenerator',
    'EvolutionaryArchitectureSearch',
]
