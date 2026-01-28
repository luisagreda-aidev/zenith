"""
🧬 NEURON LABORATORY
====================
Sistema integrado para descubrimiento automático de neuronas.

Workflow completo:
1. Generar candidatos (Genetic + NAS)
2. Evaluar con Benchmark Suite
3. Registrar en Neuron Registry
4. Integrar mejores al sistema principal

Author: Luis Agreda
"""

import torch
import torch.nn as nn
from typing import Dict, List, Optional, Tuple
import os
import json
from datetime import datetime

from .generators.genetic_generator import GeneticNeuronGenerator, CompiledNeuron
from .generators.nas_generator import NASGenerator
from .evaluators.benchmark_suite import BenchmarkSuite
from .registry.neuron_registry import NeuronRegistry


class NeuronLaboratory:
    """
    Laboratorio completo para investigación de neuronas.
    
    Funcionalidades:
    - Generación automática (Genetic + NAS)
    - Evaluación estandarizada
    - Registro y tracking
    - Integración al sistema
    - Visualización y análisis
    """
    
    def __init__(
        self,
        registry_dir: str = "experiments/neuron_registry",
        device: str = 'cuda',
        verbose: bool = True
    ):
        self.registry_dir = registry_dir
        self.device = device
        self.verbose = verbose
        
        # Componentes
        self.registry = NeuronRegistry(registry_dir)
        self.benchmark_suite = BenchmarkSuite(device)
        
        # Generadores (se inicializan bajo demanda)
        self.genetic_generator = None
        self.nas_generator = None
        
        # Historial de experimentos
        self.experiment_history = []
        
        if verbose:
            print("\n" + "=" * 80)
            print("🧬 ZENITH NEURON LABORATORY")
            print("=" * 80)
            print(f"   Registry: {registry_dir}")
            print(f"   Device: {device}")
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
        auto_register: bool = True
    ) -> Dict:
        """
        Descubre nuevas neuronas usando algoritmos genéticos.
        
        Args:
            population_size: Tamaño de la población
            generations: Número de generaciones
            max_depth: Profundidad máxima del árbol
            auto_register: Registrar automáticamente la mejor neurona
            
        Returns:
            Dict con resultados del experimento
        """
        if self.verbose:
            print("\n🧬 INICIANDO DESCUBRIMIENTO GENÉTICO")
            print("=" * 60)
        
        # Inicializar generador
        self.genetic_generator = GeneticNeuronGenerator(
            population_size=population_size,
            max_depth=max_depth,
            device=self.device
        )
        
        # Evolucionar
        self.genetic_generator.evolve(
            generations=generations,
            verbose=self.verbose
        )
        
        # Obtener mejor neurona
        best_neuron = self.genetic_generator.get_best_neuron()
        best_genome = self.genetic_generator.best_genome
        
        if self.verbose:
            print(f"\n✅ Evolución completa")
            print(f"   Mejor fórmula: {best_genome.to_string()}")
            print(f"   Fitness: {best_genome.fitness:.4f}")
        
        # Evaluar con benchmark suite
        if self.verbose:
            print(f"\n🧪 Evaluando con Benchmark Suite...")
        
        benchmark_results = self.benchmark_suite.run_all(
            best_neuron,
            verbose=self.verbose
        )
        
        # Registrar
        neuron_id = None
        if auto_register:
            neuron_id = self.registry.register(
                name=f"Genetic_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                formula=best_genome.to_string(),
                source='genetic',
                metrics=benchmark_results,
                neuron_module=best_neuron,
                metadata={
                    'population_size': population_size,
                    'generations': generations,
                    'max_depth': max_depth,
                    'complexity': best_genome.complexity()
                }
            )
        
        # Guardar experimento
        experiment = {
            'type': 'genetic',
            'timestamp': datetime.now().isoformat(),
            'neuron_id': neuron_id,
            'formula': best_genome.to_string(),
            'fitness': best_genome.fitness,
            'benchmark_results': benchmark_results,
            'parameters': {
                'population_size': population_size,
                'generations': generations,
                'max_depth': max_depth
            }
        }
        self.experiment_history.append(experiment)
        
        return experiment
    
    def discover_nas(
        self,
        train_loader,
        val_loader,
        strategy: str = 'darts',
        epochs: int = 20,
        num_channels: int = 16,
        auto_register: bool = True
    ) -> Dict:
        """
        Descubre nuevas neuronas usando Neural Architecture Search.
        
        Args:
            train_loader: DataLoader de entrenamiento
            val_loader: DataLoader de validación
            strategy: Estrategia NAS ('darts', 'enas', 'random')
            epochs: Épocas de búsqueda
            num_channels: Número de canales
            auto_register: Registrar automáticamente
            
        Returns:
            Dict con resultados del experimento
        """
        if self.verbose:
            print(f"\n🔬 INICIANDO NAS ({strategy.upper()})")
            print("=" * 60)
        
        # Inicializar generador
        self.nas_generator = NASGenerator(
            num_channels=num_channels,
            strategy=strategy,
            device=self.device
        )
        
        # Búsqueda
        best_architecture = self.nas_generator.search(
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=epochs,
            verbose=self.verbose
        )
        
        # Obtener mejor operación
        best_op = self.nas_generator.get_best_operation()
        
        if self.verbose:
            print(f"\n✅ Búsqueda completa")
            print(f"   Mejor arquitectura: {best_architecture}")
        
        # Evaluar con benchmark suite
        if self.verbose:
            print(f"\n🧪 Evaluando con Benchmark Suite...")
        
        benchmark_results = self.benchmark_suite.run_all(
            best_op,
            verbose=self.verbose
        )
        
        # Registrar
        neuron_id = None
        if auto_register:
            neuron_id = self.registry.register(
                name=f"NAS_{strategy}_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                formula=str(best_architecture),
                source='nas',
                metrics=benchmark_results,
                neuron_module=best_op,
                metadata={
                    'strategy': strategy,
                    'epochs': epochs,
                    'num_channels': num_channels
                }
            )
        
        # Guardar experimento
        experiment = {
            'type': 'nas',
            'strategy': strategy,
            'timestamp': datetime.now().isoformat(),
            'neuron_id': neuron_id,
            'architecture': best_architecture,
            'benchmark_results': benchmark_results,
            'parameters': {
                'strategy': strategy,
                'epochs': epochs,
                'num_channels': num_channels
            }
        }
        self.experiment_history.append(experiment)
        
        return experiment
    
    def discover_hybrid(
        self,
        train_loader,
        val_loader,
        genetic_generations: int = 10,
        nas_epochs: int = 10,
        auto_register: bool = True
    ) -> Dict:
        """
        Descubrimiento híbrido: Genetic + NAS.
        
        Workflow:
        1. Fase 1: Genetic para exploración amplia
        2. Fase 2: NAS para refinamiento
        3. Combinar mejores de ambos
        
        Args:
            train_loader: DataLoader de entrenamiento
            val_loader: DataLoader de validación
            genetic_generations: Generaciones genéticas
            nas_epochs: Épocas NAS
            auto_register: Registrar automáticamente
            
        Returns:
            Dict con resultados del experimento
        """
        if self.verbose:
            print("\n🔬 INICIANDO DESCUBRIMIENTO HÍBRIDO (Genetic + NAS)")
            print("=" * 60)
        
        # Fase 1: Genetic
        if self.verbose:
            print("\n📍 FASE 1: Exploración Genética")
        
        genetic_result = self.discover_genetic(
            generations=genetic_generations,
            auto_register=False
        )
        
        # Fase 2: NAS
        if self.verbose:
            print("\n📍 FASE 2: Refinamiento NAS")
        
        nas_result = self.discover_nas(
            train_loader=train_loader,
            val_loader=val_loader,
            strategy='darts',
            epochs=nas_epochs,
            auto_register=False
        )
        
        # Comparar resultados
        genetic_score = genetic_result['benchmark_results']['aggregate_score']
        nas_score = nas_result['benchmark_results']['aggregate_score']
        
        if self.verbose:
            print("\n" + "=" * 60)
            print("📊 COMPARACIÓN DE RESULTADOS")
            print("=" * 60)
            print(f"   Genetic Score: {genetic_score:.2f}/100")
            print(f"   NAS Score:     {nas_score:.2f}/100")
        
        # Seleccionar mejor
        if genetic_score > nas_score:
            winner = 'genetic'
            best_result = genetic_result
            if self.verbose:
                print(f"\n🏆 GANADOR: Genetic (Δ = +{genetic_score - nas_score:.2f})")
        else:
            winner = 'nas'
            best_result = nas_result
            if self.verbose:
                print(f"\n🏆 GANADOR: NAS (Δ = +{nas_score - genetic_score:.2f})")
        
        # Registrar ganador
        if auto_register:
            if winner == 'genetic':
                best_neuron = self.genetic_generator.get_best_neuron()
                formula = self.genetic_generator.best_genome.to_string()
            else:
                best_neuron = self.nas_generator.get_best_operation()
                formula = str(self.nas_generator.best_architecture)
            
            neuron_id = self.registry.register(
                name=f"Hybrid_{winner}_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                formula=formula,
                source='hybrid',
                metrics=best_result['benchmark_results'],
                neuron_module=best_neuron,
                metadata={
                    'winner': winner,
                    'genetic_score': genetic_score,
                    'nas_score': nas_score
                }
            )
            best_result['neuron_id'] = neuron_id
        
        # Guardar experimento
        experiment = {
            'type': 'hybrid',
            'timestamp': datetime.now().isoformat(),
            'winner': winner,
            'genetic_result': genetic_result,
            'nas_result': nas_result,
            'best_result': best_result
        }
        self.experiment_history.append(experiment)
        
        return experiment
    
    # ========================================================================
    # ANALYSIS & VISUALIZATION
    # ========================================================================
    
    def analyze_neuron(self, neuron_id: str) -> Dict:
        """
        Análisis profundo de una neurona específica.
        
        Args:
            neuron_id: ID de la neurona
            
        Returns:
            Dict con análisis completo
        """
        entry = self.registry.get(neuron_id)
        if entry is None:
            raise ValueError(f"Neurona no encontrada: {neuron_id}")
        
        analysis = {
            'neuron_id': neuron_id,
            'name': entry.name,
            'formula': entry.formula,
            'source': entry.source,
            'metrics': entry.metrics,
            'metadata': entry.metadata,
            'timestamp': entry.timestamp,
            'version': entry.version
        }
        
        # Análisis de métricas
        metrics = entry.metrics
        analysis['strengths'] = []
        analysis['weaknesses'] = []
        
        for metric_name, metric_data in metrics.items():
            if metric_name == 'aggregate_score':
                continue
            
            if isinstance(metric_data, dict) and 'score' in metric_data:
                score = metric_data['score']
                if score > 80:
                    analysis['strengths'].append(metric_name)
                elif score < 50:
                    analysis['weaknesses'].append(metric_name)
        
        return analysis
    
    def compare_neurons(self, neuron_ids: List[str]) -> Dict:
        """
        Compara múltiples neuronas.
        
        Args:
            neuron_ids: Lista de IDs
            
        Returns:
            Dict con comparación
        """
        return self.registry.compare(neuron_ids)
    
    def get_leaderboard(self, n: int = 10):
        """Muestra el leaderboard"""
        self.registry.print_leaderboard(n)
    
    def plot_experiment_history(self, save_path: Optional[str] = None):
        """
        Visualiza historial de experimentos.
        
        Args:
            save_path: Path para guardar la figura (opcional)
        """
        try:
            import matplotlib.pyplot as plt
            
            if not self.experiment_history:
                print("⚠️ No hay experimentos en el historial")
                return
            
            # Extraer datos
            timestamps = []
            scores = []
            types = []
            
            for exp in self.experiment_history:
                timestamps.append(exp['timestamp'])
                
                if 'benchmark_results' in exp:
                    scores.append(exp['benchmark_results']['aggregate_score'])
                elif 'best_result' in exp:
                    scores.append(exp['best_result']['benchmark_results']['aggregate_score'])
                else:
                    scores.append(0)
                
                types.append(exp['type'])
            
            # Plot
            fig, ax = plt.subplots(figsize=(12, 6))
            
            colors = {'genetic': 'blue', 'nas': 'green', 'hybrid': 'purple'}
            for exp_type in set(types):
                indices = [i for i, t in enumerate(types) if t == exp_type]
                ax.scatter(
                    [i for i in indices],
                    [scores[i] for i in indices],
                    label=exp_type.capitalize(),
                    color=colors.get(exp_type, 'gray'),
                    s=100,
                    alpha=0.7
                )
            
            ax.plot(range(len(scores)), scores, 'k--', alpha=0.3)
            ax.set_xlabel('Experiment Number')
            ax.set_ylabel('Aggregate Score')
            ax.set_title('Neuron Discovery Progress')
            ax.legend()
            ax.grid(True, alpha=0.3)
            
            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                print(f"✅ Figura guardada: {save_path}")
            else:
                plt.show()
            
        except ImportError:
            print("⚠️ matplotlib no disponible")
    
    # ========================================================================
    # INTEGRATION
    # ========================================================================
    
    def integrate_to_core(self, neuron_id: str, output_path: str):
        """
        Integra una neurona al sistema principal.
        
        Genera código Python listo para usar en zenith_core/layers/
        
        Args:
            neuron_id: ID de la neurona
            output_path: Path del archivo de salida
        """
        entry = self.registry.get(neuron_id)
        if entry is None:
            raise ValueError(f"Neurona no encontrada: {neuron_id}")
        
        # Generar código
        code = f'''"""
{entry.name}
{'=' * len(entry.name)}
Neurona descubierta automáticamente por Zenith Laboratory.

Fórmula: {entry.formula}
Fuente: {entry.source}
Score: {entry.metrics.get('aggregate_score', 0):.2f}/100
Fecha: {entry.timestamp}

Métricas:
{json.dumps(entry.metrics, indent=2)}
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class {entry.name.replace(' ', '')}(nn.Module):
    """
    {entry.name}
    
    Fórmula: {entry.formula}
    """
    
    def __init__(self, num_channels: int = 1):
        super().__init__()
        self.num_channels = num_channels
        
        # Parámetros aprendibles
        self.alpha = nn.Parameter(torch.ones(1))
        self.beta = nn.Parameter(torch.zeros(1))
        
        # Normalización
        self.norm = nn.GroupNorm(num_channels, num_channels, affine=True)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor [B, C, *]
            
        Returns:
            Output tensor [B, C, *]
        """
        x_norm = self.norm(x)
        
        # TODO: Implementar fórmula específica
        # Fórmula: {entry.formula}
        # Por ahora, placeholder
        result = x_norm
        
        return result * self.alpha + self.beta
'''
        
        # Guardar
        with open(output_path, 'w') as f:
            f.write(code)
        
        print(f"✅ Neurona integrada: {output_path}")
        print(f"   Nombre: {entry.name}")
        print(f"   Fórmula: {entry.formula}")
        print(f"   Score: {entry.metrics.get('aggregate_score', 0):.2f}/100")
    
    # ========================================================================
    # EXPORT & REPORTING
    # ========================================================================
    
    def export_experiment_report(self, output_path: str):
        """
        Exporta reporte completo de experimentos.
        
        Args:
            output_path: Path del archivo JSON
        """
        report = {
            'generated': datetime.now().isoformat(),
            'total_experiments': len(self.experiment_history),
            'registry_stats': self.registry.stats(),
            'experiments': self.experiment_history,
            'leaderboard': self.registry.get_leaderboard()
        }
        
        with open(output_path, 'w') as f:
            json.dump(report, f, indent=2)
        
        print(f"✅ Reporte exportado: {output_path}")
    
    def save_state(self, path: str):
        """Guarda estado del laboratorio"""
        state = {
            'registry_dir': self.registry_dir,
            'experiment_history': self.experiment_history,
            'timestamp': datetime.now().isoformat()
        }
        
        with open(path, 'w') as f:
            json.dump(state, f, indent=2)
        
        print(f"✅ Estado guardado: {path}")
    
    def load_state(self, path: str):
        """Carga estado del laboratorio"""
        with open(path, 'r') as f:
            state = json.load(f)
        
        self.experiment_history = state.get('experiment_history', [])
        
        print(f"✅ Estado cargado: {path}")
        print(f"   Experimentos: {len(self.experiment_history)}")
