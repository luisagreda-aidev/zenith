# 🧬 ZENITH EXPERIMENTAL LABORATORY

## Sistema de Descubrimiento Automático de Neuronas

El **Zenith Experimental Laboratory** es un sistema completo para la investigación, descubrimiento y evaluación automática de nuevas arquitecturas neuronales.

---

## 📋 Tabla de Contenidos

1. [Visión General](#visión-general)
2. [Arquitectura del Sistema](#arquitectura-del-sistema)
3. [Componentes Principales](#componentes-principales)
4. [Guía de Uso](#guía-de-uso)
5. [Ejemplos](#ejemplos)
6. [API Reference](#api-reference)
7. [Mejores Prácticas](#mejores-prácticas)

---

## 🎯 Visión General

### ¿Qué es?

El Laboratorio Experimental es un sistema de **AutoML especializado en descubrimiento de funciones de activación** que combina:

- **Algoritmos Genéticos**: Evolución de expresiones matemáticas
- **Neural Architecture Search (NAS)**: Búsqueda diferenciable de arquitecturas
- **Evaluación Estandarizada**: Suite de benchmarks rigurosos
- **Registro Centralizado**: Base de datos de neuronas descubiertas

### ¿Por qué?

Las funciones de activación tradicionales (ReLU, Tanh, Sigmoid) son **estáticas y limitadas**. Este sistema permite:

✅ **Descubrir automáticamente** nuevas funciones adaptadas a tareas específicas  
✅ **Evaluar objetivamente** el rendimiento con métricas estandarizadas  
✅ **Trackear experimentos** y mantener un registro de descubrimientos  
✅ **Integrar fácilmente** las mejores neuronas al sistema principal  

---

## 🏗️ Arquitectura del Sistema

```
zenith_core/experimental/
├── __init__.py                    # Exports principales
├── neuron_lab.py                  # Laboratorio principal (orquestador)
│
├── generators/                    # Generadores de neuronas
│   ├── __init__.py
│   ├── genetic_generator.py      # Algoritmos genéticos
│   └── nas_generator.py           # Neural Architecture Search
│
├── evaluators/                    # Evaluadores
│   ├── __init__.py
│   └── benchmark_suite.py         # Suite de benchmarks
│
└── registry/                      # Registro de neuronas
    ├── __init__.py
    └── neuron_registry.py         # Base de datos
```

### Flujo de Trabajo

```mermaid
graph TD
    A[Iniciar Laboratorio] --> B{Método de Generación}
    B -->|Genetic| C[Algoritmos Genéticos]
    B -->|NAS| D[Neural Architecture Search]
    B -->|Hybrid| E[Genetic + NAS]
    
    C --> F[Candidatos Generados]
    D --> F
    E --> F
    
    F --> G[Benchmark Suite]
    G --> H{Evaluación}
    
    H -->|6 Tests| I[Gradient Health]
    H -->|6 Tests| J[Expressiveness]
    H -->|6 Tests| K[Training Speed]
    H -->|6 Tests| L[Generalization]
    H -->|6 Tests| M[Robustness]
    H -->|6 Tests| N[Computational Cost]
    
    I --> O[Score Agregado]
    J --> O
    K --> O
    L --> O
    M --> O
    N --> O
    
    O --> P[Neuron Registry]
    P --> Q[Leaderboard]
    P --> R[Integración al Core]
```

---

## 🔧 Componentes Principales

### 1. **Genetic Neuron Generator**

Genera neuronas usando **algoritmos genéticos evolutivos**.

**Características:**
- Genoma basado en árboles de expresión simbólica
- 23 operadores matemáticos primitivos
- Mutación estructural (subtree, node, constant, prune, grow)
- Crossover multi-punto
- Zero-cost proxy (análisis Jacobiano) para filtrado rápido

**Operadores Disponibles:**
```python
# Binarios
add, sub, mul, div, max, min

# Unarios clásicos
relu, tanh, sigmoid, abs

# Trigonométricos
sin, cos

# Exponenciales
exp, log, sqrt, square

# Modernos
swish, mish, gelu

# Descubrimientos OMEGA
charbonnier (SRAU), gaussian, sinc
```

**Ejemplo de Genoma:**
```
f(x) = sqrt(sin(x)^2 + 0.001^2)  # Charbonnier de seno
```

### 2. **NAS Generator**

Búsqueda de arquitecturas usando técnicas modernas de NAS.

**Estrategias Soportadas:**

#### **DARTS** (Differentiable Architecture Search)
- Búsqueda diferenciable con softmax sobre operaciones
- Optimización bi-nivel (pesos + arquitectura)
- Rápido y eficiente

#### **ENAS** (Efficient Neural Architecture Search)
- SuperNet con controlador LSTM
- Sampling de arquitecturas
- REINFORCE para entrenar controlador

#### **Random Search**
- Baseline simple pero efectivo
- Útil para comparación

#### **Bayesian Optimization**
- Búsqueda guiada por modelo probabilístico
- (Requiere GPyOpt o Optuna)

**Search Space:**
```python
[
    Identity, ReLU, Tanh, Sigmoid,
    Sine, Charbonnier, PReLU,
    Swish, Mish, Gaussian,
    Polynomial, AdaptiveMixture,
    GELU, SiLU, Hardswish
]
```

### 3. **Benchmark Suite**

Suite estandarizada de 6 tests para evaluar neuronas.

| Test | Métrica | Objetivo |
|------|---------|----------|
| **Gradient Health** | Flujo de gradientes | Detectar vanishing/exploding |
| **Expressiveness** | XOR, Spiral, Sine | Capacidad de aproximación |
| **Training Speed** | Épocas a 90% acc | Velocidad de convergencia |
| **Generalization** | Train-Test gap | Capacidad de generalización |
| **Robustness** | Degradación con ruido | Resistencia al ruido |
| **Computational Cost** | Latencia, memoria | Eficiencia computacional |

**Score Agregado:**
```python
aggregate_score = mean([
    gradient_health_score,
    expressiveness_score,
    training_speed_score,
    generalization_score,
    robustness_score,
    computational_cost_score
])
```

### 4. **Neuron Registry**

Base de datos centralizada de neuronas descubiertas.

**Estructura:**
```
registry/
├── index.json              # Índice principal
├── neurons/
│   ├── {id}.json          # Metadata
│   └── {id}.pt            # State dict
└── leaderboard.json       # Top neuronas
```

**Funcionalidades:**
- ✅ Registro automático de neuronas
- ✅ Búsqueda y filtrado
- ✅ Comparación de métricas
- ✅ Leaderboard dinámico
- ✅ Versionado
- ✅ Exportación

---

## 📖 Guía de Uso

### Instalación

```bash
# El módulo experimental ya está incluido en zenith_core
cd /home/zenith
python3 -m pip install -r requirements.txt
```

### Uso Básico

```python
from zenith_core.experimental import NeuronLaboratory

# 1. Inicializar laboratorio
lab = NeuronLaboratory(
    registry_dir="experiments/my_registry",
    device='cuda',
    verbose=True
)

# 2. Descubrir neurona con algoritmos genéticos
result = lab.discover_genetic(
    population_size=50,
    generations=20,
    max_depth=4,
    auto_register=True
)

# 3. Ver resultados
print(f"Fórmula: {result['formula']}")
print(f"Score: {result['benchmark_results']['aggregate_score']:.2f}/100")

# 4. Ver leaderboard
lab.get_leaderboard(n=10)
```

### Descubrimiento con NAS

```python
from torch.utils.data import DataLoader

# Crear dataloaders
train_loader = DataLoader(train_dataset, batch_size=64)
val_loader = DataLoader(val_dataset, batch_size=64)

# Descubrir con NAS
result = lab.discover_nas(
    train_loader=train_loader,
    val_loader=val_loader,
    strategy='darts',  # 'darts', 'enas', 'random'
    epochs=20,
    num_channels=16,
    auto_register=True
)
```

### Descubrimiento Híbrido

```python
# Combina Genetic + NAS para mejores resultados
result = lab.discover_hybrid(
    train_loader=train_loader,
    val_loader=val_loader,
    genetic_generations=10,
    nas_epochs=10,
    auto_register=True
)

print(f"Ganador: {result['winner']}")  # 'genetic' o 'nas'
```

### Análisis y Comparación

```python
# Analizar neurona específica
analysis = lab.analyze_neuron(neuron_id)
print(f"Fortalezas: {analysis['strengths']}")
print(f"Debilidades: {analysis['weaknesses']}")

# Comparar múltiples neuronas
comparison = lab.compare_neurons([id1, id2, id3])

# Visualizar progreso
lab.plot_experiment_history(save_path="progress.png")
```

### Integración al Core

```python
# Generar código para integrar al sistema principal
lab.integrate_to_core(
    neuron_id=best_neuron_id,
    output_path="zenith_core/layers/discovered_neuron.py"
)
```

---

## 💡 Ejemplos

### Ejemplo 1: Descubrimiento Rápido

```python
from zenith_core.experimental import NeuronLaboratory

lab = NeuronLaboratory()

# Descubrimiento rápido (5 generaciones)
result = lab.discover_genetic(
    population_size=20,
    generations=5,
    auto_register=True
)

print(f"✅ Neurona descubierta: {result['formula']}")
```

### Ejemplo 2: Búsqueda Exhaustiva

```python
# Búsqueda exhaustiva con múltiples estrategias
lab = NeuronLaboratory()

# 1. Genetic
genetic_result = lab.discover_genetic(
    population_size=100,
    generations=50,
    auto_register=True
)

# 2. NAS DARTS
nas_darts_result = lab.discover_nas(
    train_loader=train_loader,
    val_loader=val_loader,
    strategy='darts',
    epochs=30,
    auto_register=True
)

# 3. NAS Random
nas_random_result = lab.discover_nas(
    train_loader=train_loader,
    val_loader=val_loader,
    strategy='random',
    epochs=50,
    auto_register=True
)

# Ver leaderboard
lab.get_leaderboard(n=10)
```

### Ejemplo 3: Workflow Completo

Ver `examples/neuron_lab_demo.py` para un ejemplo completo con todos los componentes.

---

## 📚 API Reference

### NeuronLaboratory

```python
class NeuronLaboratory:
    def __init__(
        self,
        registry_dir: str = "experiments/neuron_registry",
        device: str = 'cuda',
        verbose: bool = True
    )
```

#### Métodos de Descubrimiento

```python
def discover_genetic(
    self,
    population_size: int = 50,
    generations: int = 20,
    max_depth: int = 4,
    auto_register: bool = True
) -> Dict
```

```python
def discover_nas(
    self,
    train_loader,
    val_loader,
    strategy: str = 'darts',
    epochs: int = 20,
    num_channels: int = 16,
    auto_register: bool = True
) -> Dict
```

```python
def discover_hybrid(
    self,
    train_loader,
    val_loader,
    genetic_generations: int = 10,
    nas_epochs: int = 10,
    auto_register: bool = True
) -> Dict
```

#### Métodos de Análisis

```python
def analyze_neuron(self, neuron_id: str) -> Dict
def compare_neurons(self, neuron_ids: List[str]) -> Dict
def get_leaderboard(self, n: int = 10)
def plot_experiment_history(self, save_path: Optional[str] = None)
```

#### Métodos de Integración

```python
def integrate_to_core(self, neuron_id: str, output_path: str)
def export_experiment_report(self, output_path: str)
```

### GeneticNeuronGenerator

```python
class GeneticNeuronGenerator:
    def __init__(
        self,
        population_size: int = 50,
        max_depth: int = 4,
        mutation_rate: float = 0.3,
        crossover_rate: float = 0.7,
        elitism: int = 5,
        device: str = 'cuda'
    )
    
    def evolve(self, generations: int = 20, verbose: bool = True)
    def get_best_neuron(self) -> CompiledNeuron
    def export_best(self, path: str)
```

### NASGenerator

```python
class NASGenerator:
    def __init__(
        self,
        num_channels: int = 16,
        strategy: str = 'darts',
        device: str = 'cuda'
    )
    
    def search(
        self,
        train_loader,
        val_loader,
        epochs: int = 20,
        verbose: bool = True
    )
    
    def get_best_operation(self) -> nn.Module
    def export_results(self, path: str)
```

### BenchmarkSuite

```python
class BenchmarkSuite:
    def __init__(self, device: str = 'cuda')
    
    def run_all(self, neuron: nn.Module, verbose: bool = True) -> Dict
    def test_gradient_health(self, neuron: nn.Module) -> Dict
    def test_expressiveness(self, neuron: nn.Module) -> Dict
    def test_training_speed(self, neuron: nn.Module) -> Dict
    def test_generalization(self, neuron: nn.Module) -> Dict
    def test_robustness(self, neuron: nn.Module) -> Dict
    def test_computational_cost(self, neuron: nn.Module) -> Dict
    def export_results(self, path: str)
```

### NeuronRegistry

```python
class NeuronRegistry:
    def __init__(self, registry_dir: str = "registry")
    
    def register(
        self,
        name: str,
        formula: str,
        source: str,
        metrics: Dict,
        neuron_module: Optional[nn.Module] = None,
        metadata: Optional[Dict] = None
    ) -> str
    
    def get(self, neuron_id: str) -> Optional[NeuronEntry]
    def search(
        self,
        source: Optional[str] = None,
        min_score: Optional[float] = None,
        metric_name: str = 'aggregate_score',
        limit: int = 10
    ) -> List[NeuronEntry]
    
    def get_top(self, n: int = 10, metric: str = 'aggregate_score') -> List[NeuronEntry]
    def compare(self, neuron_ids: List[str]) -> Dict
    def get_leaderboard(self) -> Dict
    def print_leaderboard(self, n: int = 10)
    def export_neuron(self, neuron_id: str, output_dir: str)
    def stats(self) -> Dict
```

---

## 🎯 Mejores Prácticas

### 1. **Empezar con Búsqueda Rápida**

```python
# Primera iteración: rápida
result = lab.discover_genetic(
    population_size=20,
    generations=5
)

# Si los resultados son prometedores, búsqueda exhaustiva
result = lab.discover_genetic(
    population_size=100,
    generations=50
)
```

### 2. **Usar Descubrimiento Híbrido**

El descubrimiento híbrido combina lo mejor de ambos mundos:

```python
result = lab.discover_hybrid(
    train_loader=train_loader,
    val_loader=val_loader,
    genetic_generations=10,
    nas_epochs=10
)
```

### 3. **Evaluar en Datos Reales**

Después del descubrimiento, evalúa en tu dataset real:

```python
# Obtener mejor neurona
best_neuron = lab.registry.get_top(n=1)[0]

# Cargar state dict
state_dict = torch.load(f"registry/neurons/{best_neuron.neuron_id}.pt")

# Usar en tu modelo
model = MyModel(activation=best_neuron)
```

### 4. **Mantener Registro Organizado**

```python
# Usar directorios separados por experimento
lab_experiment1 = NeuronLaboratory(registry_dir="experiments/exp1")
lab_experiment2 = NeuronLaboratory(registry_dir="experiments/exp2")

# Exportar reportes regularmente
lab.export_experiment_report("reports/weekly_report.json")
```

### 5. **Monitorear Métricas Específicas**

```python
# Buscar neuronas con alta robustez
robust_neurons = lab.registry.search(
    min_score=80,
    metric_name='robustness'
)

# Buscar neuronas rápidas
fast_neurons = lab.registry.search(
    min_score=85,
    metric_name='training_speed'
)
```

---

## 🚀 Roadmap

### Versión Actual (v1.0)
- ✅ Algoritmos genéticos
- ✅ NAS (DARTS, ENAS, Random)
- ✅ Benchmark Suite (6 tests)
- ✅ Neuron Registry
- ✅ Integración al core

### Próximas Versiones

**v1.1**
- [ ] Bayesian Optimization completo
- [ ] Multi-objective optimization
- [ ] Transfer learning entre tareas

**v1.2**
- [ ] Custom HIP kernels para operaciones descubiertas
- [ ] Cuantización automática
- [ ] Pruning de neuronas

**v1.3**
- [ ] Distributed search (multi-GPU)
- [ ] Cloud integration
- [ ] Web dashboard

---

## 📞 Soporte

Para preguntas o issues:
- **Email**: luisagreda.ai@gmail.com
- **GitHub**: [zenith repository]
- **LinkedIn**: [Luis Agreda](https://www.linkedin.com/in/luis-agreda-artificial-intelligence-engineer)

---

## 📄 Licencia

MIT License - Ver LICENSE file

---

**Desarrollado con 🧬 por Luis Agreda para el Proyecto Zenith**
