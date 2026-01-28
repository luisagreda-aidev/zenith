"""
🧬 GENETIC NEURON GENERATOR
===========================
Genera nuevas arquitecturas de neuronas usando algoritmos genéticos evolutivos.

Inspirado en el research-zenith original pero con mejoras:
- Operadores matemáticos expandidos
- Evaluación zero-cost proxy (Jacobian analysis)
- Mutación estructural inteligente
- Crossover multi-punto
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import random
import copy
from typing import List, Dict, Tuple, Optional, Callable
import math


# ============================================================================
# OPERADORES MATEMÁTICOS PRIMITIVOS
# ============================================================================

def safe_div(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """División protegida contra división por cero"""
    return x / (y + 1e-6)

def safe_exp(x: torch.Tensor) -> torch.Tensor:
    """Exponencial protegida contra overflow"""
    return torch.exp(torch.clamp(x, -10, 10))

def safe_log(x: torch.Tensor) -> torch.Tensor:
    """Logaritmo protegido"""
    return torch.log(torch.abs(x) + 1e-6)

def safe_sqrt(x: torch.Tensor) -> torch.Tensor:
    """Raíz cuadrada protegida"""
    return torch.sqrt(torch.abs(x) + 1e-6)

def charbonnier(x: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    """SRAU - Smooth Rectified Activation Unit"""
    return torch.sqrt(x**2 + eps**2)

def swish(x: torch.Tensor) -> torch.Tensor:
    """Swish/SiLU activation"""
    return x * torch.sigmoid(x)

def mish(x: torch.Tensor) -> torch.Tensor:
    """Mish activation"""
    return x * torch.tanh(F.softplus(x))

def gaussian(x: torch.Tensor) -> torch.Tensor:
    """Gaussian activation"""
    return torch.exp(-x**2)

def sinc(x: torch.Tensor) -> torch.Tensor:
    """Sinc function"""
    x_pi = x * math.pi
    return torch.where(torch.abs(x_pi) < 1e-6, 
                      torch.ones_like(x), 
                      torch.sin(x_pi) / x_pi)


# Registro de operadores disponibles
# (nombre, aridad, función, símbolo_string)
PRIMITIVE_OPS = [
    # Binarias básicas
    ('add', 2, torch.add, '+'),
    ('sub', 2, torch.sub, '-'),
    ('mul', 2, torch.mul, '*'),
    ('div', 2, safe_div, '/'),
    
    # Unarias clásicas
    ('relu', 1, F.relu, 'relu'),
    ('tanh', 1, torch.tanh, 'tanh'),
    ('sigmoid', 1, torch.sigmoid, 'sig'),
    ('abs', 1, torch.abs, 'abs'),
    
    # Trigonométricas
    ('sin', 1, torch.sin, 'sin'),
    ('cos', 1, torch.cos, 'cos'),
    
    # Exponenciales
    ('exp', 1, safe_exp, 'exp'),
    ('log', 1, safe_log, 'log'),
    ('sqrt', 1, safe_sqrt, 'sqrt'),
    
    # Activaciones modernas
    ('swish', 1, swish, 'swish'),
    ('mish', 1, mish, 'mish'),
    ('gelu', 1, F.gelu, 'gelu'),
    
    # Descubrimientos OMEGA
    ('charbonnier', 1, charbonnier, 'srau'),
    ('gaussian', 1, gaussian, 'gauss'),
    ('sinc', 1, sinc, 'sinc'),
    
    # Operaciones avanzadas
    ('square', 1, torch.square, 'sq'),
    ('max', 2, torch.maximum, 'max'),
    ('min', 2, torch.minimum, 'min'),
]


# ============================================================================
# GENOMA SIMBÓLICO (Expression Tree)
# ============================================================================

class GeneNode:
    """Nodo en el árbol de expresión simbólica"""
    
    def __init__(self, value=None, children: Optional[List['GeneNode']] = None):
        self.value = value  # Puede ser: primitiva (tuple), 'x' (input), o float (constante)
        self.children = children if children else []
        
    def clone(self) -> 'GeneNode':
        """Clonación profunda del nodo"""
        return GeneNode(self.value, [c.clone() for c in self.children])
    
    def __str__(self) -> str:
        """Representación string del árbol"""
        if self.value == 'x':
            return 'x'
        if isinstance(self.value, (int, float)):
            return f"{self.value:.2f}"
        
        name, arity, _, symbol = self.value
        if arity == 1:
            return f"{symbol}({self.children[0]})"
        elif arity == 2:
            return f"({self.children[0]} {symbol} {self.children[1]})"
        return "?"
    
    def get_depth(self) -> int:
        """Profundidad del árbol"""
        if not self.children:
            return 1
        return 1 + max(c.get_depth() for c in self.children)
    
    def count_nodes(self) -> int:
        """Cuenta total de nodos"""
        return 1 + sum(c.count_nodes() for c in self.children)


class NeuronGenome:
    """Genoma completo de una neurona (árbol de expresión)"""
    
    def __init__(self, max_depth: int = 4):
        self.root = self._random_tree(max_depth)
        self.fitness = -np.inf
        self.metrics = {}
        
    def _random_tree(self, depth: int) -> GeneNode:
        """Genera árbol aleatorio recursivamente"""
        # Terminal: input o constante
        if depth == 0 or (depth < 3 and random.random() < 0.3):
            if random.random() < 0.8:
                return GeneNode('x')
            else:
                return GeneNode(random.gauss(0, 1))
        
        # No-terminal: operador
        primitive = random.choice(PRIMITIVE_OPS)
        arity = primitive[1]
        children = [self._random_tree(depth - 1) for _ in range(arity)]
        return GeneNode(primitive, children)
    
    def mutate(self, mutation_rate: float = 0.3):
        """Mutación estructural del genoma"""
        if random.random() > mutation_rate:
            return
        
        mutation_type = random.choice(['subtree', 'node', 'constant', 'prune', 'grow'])
        
        if mutation_type == 'subtree':
            # Reemplazar subárbol completo
            nodes = self._get_all_nodes(self.root)
            if nodes:
                target = random.choice(nodes)
                new_subtree = self._random_tree(depth=2)
                target.value = new_subtree.value
                target.children = new_subtree.children
                
        elif mutation_type == 'node':
            # Cambiar operador manteniendo estructura
            nodes = [n for n in self._get_all_nodes(self.root) 
                    if isinstance(n.value, tuple)]
            if nodes:
                target = random.choice(nodes)
                old_arity = target.value[1]
                # Buscar operador con misma aridad
                same_arity_ops = [op for op in PRIMITIVE_OPS if op[1] == old_arity]
                if same_arity_ops:
                    target.value = random.choice(same_arity_ops)
                    
        elif mutation_type == 'constant':
            # Mutar constantes
            nodes = [n for n in self._get_all_nodes(self.root) 
                    if isinstance(n.value, (int, float))]
            if nodes:
                target = random.choice(nodes)
                target.value += random.gauss(0, 0.1)
                
        elif mutation_type == 'prune':
            # Podar árbol (simplificar)
            if self.root.get_depth() > 2:
                nodes = self._get_all_nodes(self.root)
                if len(nodes) > 1:
                    target = random.choice(nodes[1:])  # No la raíz
                    target.value = 'x'
                    target.children = []
                    
        elif mutation_type == 'grow':
            # Crecer árbol (complejizar)
            if self.root.get_depth() < 6:
                nodes = [n for n in self._get_all_nodes(self.root) if n.value == 'x']
                if nodes:
                    target = random.choice(nodes)
                    new_subtree = self._random_tree(depth=2)
                    target.value = new_subtree.value
                    target.children = new_subtree.children
    
    def crossover(self, other: 'NeuronGenome') -> 'NeuronGenome':
        """Crossover genético entre dos genomas"""
        child = NeuronGenome(max_depth=0)
        
        # Clonar padres
        tree_a = self.root.clone()
        tree_b = other.root.clone()
        
        # Seleccionar puntos de corte aleatorios
        nodes_a = self._get_all_nodes(tree_a)
        nodes_b = self._get_all_nodes(tree_b)
        
        if len(nodes_a) > 1 and len(nodes_b) > 1:
            cut_a = random.choice(nodes_a[1:])  # No la raíz
            cut_b = random.choice(nodes_b)
            
            # Intercambiar subárboles
            cut_a.value = cut_b.value
            cut_a.children = cut_b.children
        
        child.root = tree_a
        
        # Limitar complejidad
        if child.root.get_depth() > 8:
            child.root = self._random_tree(depth=4)
        
        return child
    
    def _get_all_nodes(self, node: GeneNode) -> List[GeneNode]:
        """Obtiene todos los nodos del árbol"""
        nodes = [node]
        for child in node.children:
            nodes.extend(self._get_all_nodes(child))
        return nodes
    
    def to_string(self) -> str:
        """Convierte genoma a fórmula legible"""
        return str(self.root)
    
    def complexity(self) -> int:
        """Medida de complejidad (número de nodos)"""
        return self.root.count_nodes()


# ============================================================================
# NEURONA COMPILADA (PyTorch Module)
# ============================================================================

class CompiledNeuron(nn.Module):
    """Neurona PyTorch compilada desde un genoma"""
    
    def __init__(self, genome: NeuronGenome, num_channels: int = 1):
        super().__init__()
        self.genome = genome
        self.num_channels = num_channels
        
        # Parámetros aprendibles globales
        self.alpha = nn.Parameter(torch.ones(num_channels))
        self.beta = nn.Parameter(torch.zeros(num_channels))
        
        # Normalización opcional
        self.norm = nn.GroupNorm(num_channels, num_channels, affine=True)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass evaluando el árbol de expresión"""
        x_norm = self.norm(x)
        result = self._eval_node(self.genome.root, x_norm)
        # Reshape alpha y beta para broadcasting correcto
        alpha = self.alpha.view(1, -1, 1, 1) if x.dim() == 4 else self.alpha.view(1, -1)
        beta = self.beta.view(1, -1, 1, 1) if x.dim() == 4 else self.beta.view(1, -1)
        return result * alpha + beta
    
    def _eval_node(self, node: GeneNode, x: torch.Tensor) -> torch.Tensor:
        """Evalúa recursivamente un nodo del árbol"""
        # Terminal: input
        if node.value == 'x':
            return x
        
        # Terminal: constante
        if isinstance(node.value, (int, float)):
            return torch.full_like(x, node.value)
        
        # No-terminal: operador
        name, arity, func, _ = node.value
        
        if arity == 1:
            arg = self._eval_node(node.children[0], x)
            return func(arg)
        elif arity == 2:
            arg1 = self._eval_node(node.children[0], x)
            arg2 = self._eval_node(node.children[1], x)
            return func(arg1, arg2)
        
        return x  # Fallback


# ============================================================================
# GENERADOR GENÉTICO
# ============================================================================

class GeneticNeuronGenerator:
    """
    Generador de neuronas usando algoritmos genéticos.
    
    Proceso:
    1. Inicializar población aleatoria
    2. Evaluar fitness (zero-cost proxy + training)
    3. Selección (tournament/roulette)
    4. Crossover y mutación
    5. Repetir hasta convergencia
    """
    
    def __init__(
        self,
        population_size: int = 50,
        max_depth: int = 4,
        mutation_rate: float = 0.3,
        crossover_rate: float = 0.7,
        elitism: int = 5,
        device: str = 'cuda'
    ):
        self.population_size = population_size
        self.max_depth = max_depth
        self.mutation_rate = mutation_rate
        self.crossover_rate = crossover_rate
        self.elitism = elitism
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        
        self.population: List[NeuronGenome] = []
        self.best_genome: Optional[NeuronGenome] = None
        self.generation = 0
        self.history = []
        
    def initialize_population(self):
        """Inicializa población aleatoria"""
        self.population = [
            NeuronGenome(max_depth=self.max_depth) 
            for _ in range(self.population_size)
        ]
        print(f"🧬 Población inicializada: {self.population_size} genomas")
    
    def evaluate_fitness(self, genome: NeuronGenome, quick: bool = False) -> float:
        """
        Evalúa fitness de un genoma.
        
        Usa zero-cost proxy (Jacobian analysis) para filtrado rápido,
        luego entrenamiento real para los mejores candidatos.
        """
        try:
            # Zero-cost proxy: Análisis del Jacobiano
            proxy_score = self._jacobian_proxy(genome)
            
            if proxy_score < -100:  # Neurona tóxica
                return -1000.0
            
            # Si es evaluación rápida, solo usamos proxy
            if quick:
                return proxy_score
            
            # Entrenamiento real para validación
            training_score = self._training_proxy(genome, epochs=5)
            
            # Score combinado
            complexity_penalty = genome.complexity() * 0.01
            final_score = (proxy_score * 0.3 + training_score * 0.7) - complexity_penalty
            
            return final_score
            
        except Exception as e:
            print(f"⚠️ Error evaluando genoma: {e}")
            return -1000.0
    
    def _jacobian_proxy(self, genome: NeuronGenome) -> float:
        """
        Zero-cost proxy: Analiza salud del gradiente sin entrenar.
        
        Calcula el número de condición del Jacobiano.
        Gradientes saludables → score alto
        Gradientes explosivos/desvanecientes → score bajo
        """
        try:
            model = CompiledNeuron(genome, num_channels=16).to(self.device)
            
            # Input aleatorio
            x = torch.randn(32, 16, 28, 28, device=self.device, requires_grad=True)
            
            # Forward pass
            y = model(x)
            
            # Backward para obtener gradientes
            y.sum().backward()
            
            if x.grad is None:
                return -1000.0
            
            grad = x.grad
            
            # Detectar NaN/Inf
            if torch.isnan(grad).any() or torch.isinf(grad).any():
                return -1000.0
            
            # Métricas de salud del gradiente
            grad_mean = grad.abs().mean().item()
            grad_std = grad.std().item()
            grad_max = grad.abs().max().item()
            
            # Score: queremos gradientes cercanos a 1.0 (isometría)
            # y baja varianza (estabilidad)
            score = -abs(math.log(grad_mean + 1e-6))  # Penaliza desviación de 1.0
            score -= grad_std * 0.1  # Penaliza alta varianza
            
            if grad_max > 100:  # Gradientes explosivos
                score -= 10.0
            
            return score
            
        except Exception:
            return -1000.0
    
    def _training_proxy(self, genome: NeuronGenome, epochs: int = 5) -> float:
        """
        Entrenamiento rápido en tarea sintética.
        
        Usa XOR o spiral dataset para validar capacidad de aprendizaje.
        """
        try:
            # Crear modelo simple con la neurona
            model = nn.Sequential(
                nn.Conv2d(1, 16, 3, padding=1),
                CompiledNeuron(genome, num_channels=16),
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Linear(16, 2)
            ).to(self.device)
            
            optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
            criterion = nn.CrossEntropyLoss()
            
            # Dataset sintético (spiral)
            for _ in range(epochs):
                x, y = self._generate_spiral_data(batch_size=64)
                
                optimizer.zero_grad()
                out = model(x)
                loss = criterion(out, y)
                
                if torch.isnan(loss):
                    return 0.0
                
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            
            # Evaluación final
            model.eval()
            with torch.no_grad():
                x_test, y_test = self._generate_spiral_data(batch_size=200)
                out_test = model(x_test)
                acc = (out_test.argmax(1) == y_test).float().mean().item()
            
            return acc * 100  # Score 0-100
            
        except Exception:
            return 0.0
    
    def _generate_spiral_data(self, batch_size: int = 64) -> Tuple[torch.Tensor, torch.Tensor]:
        """Genera dataset spiral 2D"""
        n_per_class = batch_size // 2
        theta = np.sqrt(np.random.rand(n_per_class)) * 2 * np.pi
        
        # Clase 0
        r_a = 2 * theta + np.pi
        x_a = np.cos(theta) * r_a
        y_a = np.sin(theta) * r_a
        
        # Clase 1
        r_b = -2 * theta - np.pi
        x_b = np.cos(theta) * r_b
        y_b = np.sin(theta) * r_b
        
        # Combinar
        x = np.concatenate([x_a, x_b])
        y = np.concatenate([y_a, y_b])
        labels = np.concatenate([np.zeros(n_per_class), np.ones(n_per_class)])
        
        # Convertir a imágenes 28x28
        images = []
        for i in range(batch_size):
            img = np.zeros((28, 28))
            px = int((x[i] + 10) * 28 / 20)
            py = int((y[i] + 10) * 28 / 20)
            if 0 <= px < 28 and 0 <= py < 28:
                img[py, px] = 1.0
            images.append(img)
        
        images = torch.tensor(images, dtype=torch.float32).unsqueeze(1).to(self.device)
        labels = torch.tensor(labels, dtype=torch.long).to(self.device)
        
        return images, labels
    
    def selection(self, k: int = 3) -> NeuronGenome:
        """Selección por torneo"""
        tournament = random.sample(self.population, k)
        return max(tournament, key=lambda g: g.fitness)
    
    def evolve(self, generations: int = 20, verbose: bool = True):
        """
        Proceso evolutivo principal.
        
        Args:
            generations: Número de generaciones
            verbose: Imprimir progreso
        """
        if not self.population:
            self.initialize_population()
        
        for gen in range(1, generations + 1):
            self.generation = gen
            
            if verbose:
                print(f"\n🧬 GENERACIÓN {gen}/{generations}")
                print("=" * 50)
            
            # 1. EVALUACIÓN
            # Primero evaluación rápida (proxy) para todos
            for genome in self.population:
                genome.fitness = self.evaluate_fitness(genome, quick=True)
            
            # Ordenar por fitness
            self.population.sort(key=lambda g: g.fitness, reverse=True)
            
            # Evaluación completa solo para top 20%
            top_k = max(5, self.population_size // 5)
            for genome in self.population[:top_k]:
                genome.fitness = self.evaluate_fitness(genome, quick=False)
            
            # Re-ordenar
            self.population.sort(key=lambda g: g.fitness, reverse=True)
            
            # Actualizar mejor genoma
            if self.best_genome is None or self.population[0].fitness > self.best_genome.fitness:
                self.best_genome = copy.deepcopy(self.population[0])
            
            # Estadísticas
            fitnesses = [g.fitness for g in self.population]
            avg_fitness = np.mean(fitnesses)
            best_fitness = fitnesses[0]
            
            self.history.append({
                'generation': gen,
                'best_fitness': best_fitness,
                'avg_fitness': avg_fitness,
                'best_formula': self.population[0].to_string()
            })
            
            if verbose:
                print(f"   Best Fitness: {best_fitness:.4f}")
                print(f"   Avg Fitness:  {avg_fitness:.4f}")
                print(f"   Best Formula: {self.population[0].to_string()}")
                print(f"   Complexity:   {self.population[0].complexity()} nodes")
            
            # 2. SELECCIÓN Y REPRODUCCIÓN
            new_population = []
            
            # Elitismo: Los mejores pasan directamente
            new_population.extend([copy.deepcopy(g) for g in self.population[:self.elitism]])
            
            # Generar resto de la población
            while len(new_population) < self.population_size:
                parent1 = self.selection()
                
                if random.random() < self.crossover_rate:
                    # Crossover
                    parent2 = self.selection()
                    child = parent1.crossover(parent2)
                else:
                    # Clonación
                    child = copy.deepcopy(parent1)
                
                # Mutación
                child.mutate(self.mutation_rate)
                
                new_population.append(child)
            
            self.population = new_population
        
        if verbose:
            print(f"\n🏆 EVOLUCIÓN COMPLETA")
            print(f"   Mejor Neurona: {self.best_genome.to_string()}")
            print(f"   Fitness Final: {self.best_genome.fitness:.4f}")
    
    def get_best_neuron(self) -> CompiledNeuron:
        """Retorna la mejor neurona descubierta"""
        if self.best_genome is None:
            raise ValueError("No hay genoma disponible. Ejecuta evolve() primero.")
        return CompiledNeuron(self.best_genome)
    
    def export_best(self, path: str):
        """Exporta el mejor genoma a archivo"""
        if self.best_genome is None:
            raise ValueError("No hay genoma disponible.")
        
        data = {
            'formula': self.best_genome.to_string(),
            'fitness': self.best_genome.fitness,
            'complexity': self.best_genome.complexity(),
            'generation': self.generation,
            'history': self.history
        }
        
        import json
        with open(path, 'w') as f:
            json.dump(data, f, indent=2)
        
        print(f"✅ Genoma exportado a: {path}")
