"""
🏗️ META-ARCHITECTURE GENERATOR
===============================
Generador que crea arquitecturas neuronales completas revolucionarias.

Capacidades:
1. Genera redes con profundidad adaptativa
2. Combina meta-neuronas y meta-bloques
3. Evoluciona topología durante entrenamiento
4. Optimiza estructura automáticamente
5. Crea arquitecturas jerárquicas

Author: Luis Agreda
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Dict, Optional, Tuple
import random

from .meta_neurons import create_meta_neuron
from .meta_blocks import create_meta_block


# ============================================================================
# META-ARCHITECTURE GENERATOR
# ============================================================================

class MetaArchitectureGenerator(nn.Module):
    """
    Generador de arquitecturas neuronales revolucionarias.
    
    Crea redes que:
    - Se adaptan a la complejidad de la tarea
    - Evolucionan su topología
    - Combinan múltiples paradigmas (CNN, RNN, Attention, etc.)
    - Optimizan su propia estructura
    """
    
    def __init__(
        self,
        input_channels: int = 3,
        num_classes: int = 10,
        base_channels: int = 64,
        max_depth: int = 20,
        use_meta_neurons: bool = True,
        use_meta_blocks: bool = True,
        device: str = 'cuda'
    ):
        super().__init__()
        self.input_channels = input_channels
        self.num_classes = num_classes
        self.base_channels = base_channels
        self.max_depth = max_depth
        self.use_meta_neurons = use_meta_neurons
        self.use_meta_blocks = use_meta_blocks
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        
        # Stem (entrada)
        self.stem = nn.Sequential(
            nn.Conv2d(input_channels, base_channels, 7, stride=2, padding=3),
            nn.GroupNorm(base_channels // 4, base_channels),
            nn.GELU(),
            nn.MaxPool2d(3, stride=2, padding=1)
        ).to(self.device)
        
        # Arquitectura generada
        self.architecture = None
        self.architecture_config = None
        
    def generate_architecture(
        self,
        architecture_type: str = 'hybrid',
        complexity: str = 'high'
    ) -> nn.Module:
        """
        Genera una arquitectura completa.
        
        Args:
            architecture_type: Tipo de arquitectura ('hybrid', 'deep', 'wide', 'fractal', 'quantum')
            complexity: Nivel de complejidad ('low', 'medium', 'high', 'extreme')
            
        Returns:
            Arquitectura generada
        """
        if architecture_type == 'hybrid':
            arch = self._generate_hybrid_architecture(complexity)
        elif architecture_type == 'deep':
            arch = self._generate_deep_architecture(complexity)
        elif architecture_type == 'wide':
            arch = self._generate_wide_architecture(complexity)
        elif architecture_type == 'fractal':
            arch = self._generate_fractal_architecture(complexity)
        elif architecture_type == 'quantum':
            arch = self._generate_quantum_architecture(complexity)
        else:
            raise ValueError(f"Unknown architecture type: {architecture_type}")
        
        self.architecture = arch
        return arch
    
    def _generate_hybrid_architecture(self, complexity: str) -> nn.Module:
        """Genera arquitectura híbrida combinando múltiples paradigmas"""
        
        # Determinar profundidad según complejidad
        depth_map = {'low': 5, 'medium': 10, 'high': 15, 'extreme': 20}
        depth = depth_map.get(complexity, 10)
        
        layers = []
        current_channels = self.base_channels
        
        # IMPORTANTE: Todos los bloques deben moverse a device
        
        # Fase 1: Extracción de features con meta-bloques
        for i in range(depth // 4):
            # Alternar entre diferentes tipos de bloques
            if i % 3 == 0:
                block = create_meta_block('adaptive_residual', current_channels).to(self.device)
            elif i % 3 == 1:
                block = create_meta_block('dynamic_dense', current_channels, growth_rate=32).to(self.device)
            else:
                block = create_meta_block('fractal', current_channels).to(self.device)
            
            layers.append(block)
            
            # Downsampling periódico
            if i % 2 == 1 and i < depth // 4 - 1:
                layers.append(nn.Conv2d(current_channels, current_channels * 2, 3, stride=2, padding=1))
                current_channels *= 2
        
        # Fase 2: Procesamiento con meta-neuronas
        for i in range(depth // 4):
            if i % 4 == 0:
                neuron = create_meta_neuron('attention', current_channels, num_heads=4).to(self.device)
            elif i % 4 == 1:
                neuron = create_meta_neuron('liquid', current_channels).to(self.device)
            elif i % 4 == 2:
                neuron = create_meta_neuron('hyper', current_channels).to(self.device)
            else:
                neuron = create_meta_neuron('memory', current_channels).to(self.device)
            
            layers.append(neuron)
        
        # Fase 3: Refinamiento con bloques adaptativos
        for i in range(depth // 4):
            if i % 2 == 0:
                block = create_meta_block('neural_ode', current_channels).to(self.device)
            else:
                block = create_meta_block('adaptive_depth', current_channels, max_depth=5).to(self.device)
            
            layers.append(block)
        
        # Fase 4: Superposición cuántica final
        layers.append(create_meta_block('quantum', current_channels, num_architectures=4).to(self.device))
        
        # Head (clasificación)
        head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(current_channels, current_channels // 2),
            nn.GELU(),
            nn.Dropout(0.5),
            nn.Linear(current_channels // 2, self.num_classes)
        ).to(self.device)
        
        layers.append(head)
        
        return nn.Sequential(*layers)
    
    def _generate_deep_architecture(self, complexity: str) -> nn.Module:
        """Genera arquitectura extremadamente profunda con Neural ODEs"""
        
        depth_map = {'low': 10, 'medium': 20, 'high': 30, 'extreme': 50}
        depth = depth_map.get(complexity, 20)
        
        layers = []
        current_channels = self.base_channels
        
        # Usar Neural ODE blocks para profundidad continua
        for i in range(depth):
            layers.append(create_meta_block('neural_ode', current_channels).to(self.device))
            
            # Downsampling cada 10 capas
            if i % 10 == 9 and i < depth - 1:
                layers.append(nn.Conv2d(current_channels, current_channels * 2, 3, stride=2, padding=1))
                current_channels *= 2
        
        # Head
        head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(current_channels, self.num_classes)
        ).to(self.device).to(self.device)
        
        layers.append(head)
        
        return nn.Sequential(*layers)
    
    def _generate_wide_architecture(self, complexity: str) -> nn.Module:
        """Genera arquitectura ancha con múltiples ramas paralelas"""
        
        width_map = {'low': 2, 'medium': 4, 'high': 8, 'extreme': 16}
        num_branches = width_map.get(complexity, 4)
        
        class WideArchitecture(nn.Module):
            def __init__(self, num_branches, base_channels, num_classes):
                super().__init__()
                self.num_branches = num_branches
                
                # Crear ramas paralelas
                self.branches = nn.ModuleList([
                    nn.Sequential(
                        create_meta_block('adaptive_residual', base_channels),
                        create_meta_neuron('attention', base_channels, num_heads=4),
                        create_meta_block('dynamic_dense', base_channels),
                    )
                    for _ in range(num_branches)
                ])
                
                # Fusión de ramas
                self.fusion = nn.Conv2d(base_channels * num_branches, base_channels, 1)
                
                # Head
                self.head = nn.Sequential(
                    nn.AdaptiveAvgPool2d(1),
                    nn.Flatten(),
                    nn.Linear(base_channels, num_classes)
                )
            
            def forward(self, x):
                # Procesar cada rama
                branch_outputs = [branch(x) for branch in self.branches]
                
                # Concatenar
                concat = torch.cat(branch_outputs, dim=1)
                
                # Fusionar
                fused = self.fusion(concat)
                
                # Clasificar
                return self.head(fused)
        
        return WideArchitecture(num_branches, self.base_channels, self.num_classes)
    
    def _generate_fractal_architecture(self, complexity: str) -> nn.Module:
        """Genera arquitectura fractal auto-similar"""
        
        depth_map = {'low': 2, 'medium': 3, 'high': 4, 'extreme': 5}
        fractal_depth = depth_map.get(complexity, 3)
        
        layers = []
        current_channels = self.base_channels
        
        # Múltiples niveles fractales
        for level in range(fractal_depth):
            layers.append(create_meta_block('fractal', current_channels, num_columns=3, depth=3).to(self.device))
            
            # Downsampling entre niveles
            if level < fractal_depth - 1:
                layers.append(nn.Conv2d(current_channels, current_channels * 2, 3, stride=2, padding=1))
                current_channels *= 2
        
        # Head
        head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(current_channels, self.num_classes)
        )
        
        layers.append(head)
        
        return nn.Sequential(*layers)
    
    def _generate_quantum_architecture(self, complexity: str) -> nn.Module:
        """Genera arquitectura con superposición cuántica"""
        
        num_superpositions_map = {'low': 2, 'medium': 4, 'high': 8, 'extreme': 16}
        num_superpositions = num_superpositions_map.get(complexity, 4)
        
        layers = []
        current_channels = self.base_channels
        
        # Múltiples capas de superposición
        for i in range(5):
            layers.append(create_meta_block('quantum', current_channels, num_architectures=num_superpositions).to(self.device))
            
            # Downsampling
            if i < 4:
                layers.append(nn.Conv2d(current_channels, current_channels * 2, 3, stride=2, padding=1))
                current_channels *= 2
        
        # Head
        head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(current_channels, self.num_classes)
        )
        
        layers.append(head)
        
        return nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass a través de la arquitectura generada.
        
        Args:
            x: Input tensor [B, C, H, W]
            
        Returns:
            Output tensor [B, num_classes]
        """
        if self.architecture is None:
            raise RuntimeError("Architecture not generated. Call generate_architecture() first.")
        
        # Stem
        x = self.stem(x)
        
        # Arquitectura generada
        x = self.architecture(x)
        
        return x
    
    def get_architecture_summary(self) -> Dict:
        """Retorna resumen de la arquitectura generada"""
        if self.architecture is None:
            return {"status": "No architecture generated"}
        
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        return {
            "total_parameters": total_params,
            "trainable_parameters": trainable_params,
            "architecture_type": self.architecture_config.get('type', 'unknown') if self.architecture_config else 'unknown',
            "num_layers": len(list(self.architecture.modules())),
            "base_channels": self.base_channels,
            "max_depth": self.max_depth,
        }
    
    def export_architecture(self, path: str):
        """Exporta la arquitectura generada"""
        if self.architecture is None:
            raise RuntimeError("No architecture to export")
        
        torch.save({
            'architecture': self.architecture.state_dict(),
            'config': self.architecture_config,
            'summary': self.get_architecture_summary()
        }, path)
        
        print(f"✅ Arquitectura exportada: {path}")


# ============================================================================
# EVOLUTIONARY ARCHITECTURE SEARCH
# ============================================================================

class EvolutionaryArchitectureSearch:
    """
    Búsqueda evolutiva de arquitecturas.
    
    Evoluciona arquitecturas completas usando algoritmos genéticos.
    """
    
    def __init__(
        self,
        population_size: int = 20,
        generations: int = 10,
        mutation_rate: float = 0.3,
        device: str = 'cuda'
    ):
        self.population_size = population_size
        self.generations = generations
        self.mutation_rate = mutation_rate
        self.device = device
        
        self.population = []
        self.fitness_scores = []
    
    def initialize_population(self, input_channels: int, num_classes: int):
        """Inicializa población de arquitecturas"""
        self.population = []
        
        arch_types = ['hybrid', 'deep', 'wide', 'fractal', 'quantum']
        complexities = ['low', 'medium', 'high']
        
        for _ in range(self.population_size):
            generator = MetaArchitectureGenerator(
                input_channels=input_channels,
                num_classes=num_classes,
                device=self.device
            )
            
            # Generar arquitectura aleatoria
            arch_type = random.choice(arch_types)
            complexity = random.choice(complexities)
            
            generator.generate_architecture(arch_type, complexity)
            generator.architecture_config = {'type': arch_type, 'complexity': complexity}
            
            self.population.append(generator)
        
        print(f"🧬 Población inicializada: {self.population_size} arquitecturas")
    
    def evaluate_fitness(self, architecture: MetaArchitectureGenerator, train_loader, val_loader) -> float:
        """Evalúa fitness de una arquitectura"""
        # Entrenar brevemente y evaluar
        architecture = architecture.to(self.device)
        optimizer = torch.optim.Adam(architecture.parameters(), lr=0.001)
        criterion = nn.CrossEntropyLoss()
        
        # Entrenar 5 épocas
        architecture.train()
        for epoch in range(5):
            for x, y in train_loader:
                x, y = x.to(self.device), y.to(self.device)
                
                optimizer.zero_grad()
                out = architecture(x)
                loss = criterion(out, y)
                loss.backward()
                optimizer.step()
        
        # Evaluar
        architecture.eval()
        correct = 0
        total = 0
        
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(self.device), y.to(self.device)
                out = architecture(x)
                pred = out.argmax(1)
                correct += (pred == y).sum().item()
                total += y.size(0)
        
        accuracy = correct / total * 100
        
        # Penalizar por complejidad
        num_params = sum(p.numel() for p in architecture.parameters())
        complexity_penalty = num_params / 1e6  # Penalizar millones de parámetros
        
        fitness = accuracy - complexity_penalty * 0.1
        
        return fitness
    
    def evolve(self, train_loader, val_loader, verbose: bool = True):
        """Evoluciona la población"""
        for generation in range(self.generations):
            if verbose:
                print(f"\n🧬 GENERACIÓN {generation + 1}/{self.generations}")
            
            # Evaluar fitness
            self.fitness_scores = []
            for i, arch in enumerate(self.population):
                fitness = self.evaluate_fitness(arch, train_loader, val_loader)
                self.fitness_scores.append(fitness)
                
                if verbose:
                    print(f"   Arquitectura {i+1}: Fitness = {fitness:.2f}")
            
            # Selección y reproducción
            # (Implementación simplificada - en producción usar crossover y mutación más sofisticados)
            
            # Ordenar por fitness
            sorted_indices = sorted(range(len(self.fitness_scores)), key=lambda i: self.fitness_scores[i], reverse=True)
            
            # Mantener top 50%
            elite_size = self.population_size // 2
            elite = [self.population[i] for i in sorted_indices[:elite_size]]
            
            # Generar nueva población
            new_population = elite.copy()
            
            # Completar con mutaciones de la elite
            while len(new_population) < self.population_size:
                parent = random.choice(elite)
                # Crear mutación (simplificado)
                child = MetaArchitectureGenerator(
                    input_channels=parent.input_channels,
                    num_classes=parent.num_classes,
                    device=self.device
                )
                
                # Mutar tipo o complejidad
                if random.random() < self.mutation_rate:
                    arch_type = random.choice(['hybrid', 'deep', 'wide', 'fractal', 'quantum'])
                else:
                    arch_type = parent.architecture_config['type']
                
                if random.random() < self.mutation_rate:
                    complexity = random.choice(['low', 'medium', 'high'])
                else:
                    complexity = parent.architecture_config['complexity']
                
                child.generate_architecture(arch_type, complexity)
                child.architecture_config = {'type': arch_type, 'complexity': complexity}
                
                new_population.append(child)
            
            self.population = new_population
        
        # Retornar mejor arquitectura
        best_idx = self.fitness_scores.index(max(self.fitness_scores))
        return self.population[best_idx]
