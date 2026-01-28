# 🎯 PLANES DE EJECUCIÓN AUTOMATIZADA - ZENITH

## Sistema de Ejecución Automatizada con Auto-Commit y Auto-Push

Este documento describe todos los planes de ejecución disponibles en el sistema Zenith, con commits y push automáticos a GitHub.

---

## 📋 Planes Disponibles

### 1. **Full System** - Sistema Completo
Ejecuta todos los componentes del sistema Zenith.

**Duración estimada**: 30-60 minutos  
**Commits generados**: 5-6  
**Artefactos**: ~500 MB  

**Componentes:**
1. System Check (verificación del sistema)
2. Experimental Lab Tests (tests del laboratorio)
3. Integration Tests (tests de integración)
4. Real Experiment (experimento real completo)
5. MedMNIST Benchmark (benchmark en datos médicos)

**Comando:**
```bash
python3 orchestrator/master_orchestrator.py
# Seleccionar opción 1
```

**Resultados:**
- ✅ Todos los tests ejecutados
- ✅ Experimentos completos con JSONs
- ✅ Benchmarks en MedMNIST
- ✅ Commits automáticos por cada componente
- ✅ Push automático a GitHub

---

### 2. **Experimental Only** - Solo Sistema Experimental
Ejecuta únicamente el sistema experimental de descubrimiento de neuronas.

**Duración estimada**: 10-20 minutos  
**Commits generados**: 3  
**Artefactos**: ~100 MB  

**Componentes:**
1. Experimental Lab Tests
2. Integration Tests
3. Real Experiment (Genetic + NAS + Hybrid)

**Comando:**
```bash
python3 orchestrator/master_orchestrator.py
# Seleccionar opción 2
```

**Resultados:**
- ✅ Tests del laboratorio experimental
- ✅ Tests de integración
- ✅ Experimento real con 3 neuronas descubiertas
- ✅ JSONs con todas las métricas
- ✅ Commits y push automáticos

---

### 3. **Benchmarks Only** - Solo Benchmarks
Ejecuta únicamente benchmarks en datasets reales.

**Duración estimada**: 20-40 minutos  
**Commits generados**: 1-2  
**Artefactos**: ~200 MB  

**Componentes:**
1. MedMNIST PathMNIST benchmark

**Comando:**
```bash
python3 orchestrator/master_orchestrator.py
# Seleccionar opción 3
```

**Resultados:**
- ✅ Benchmark completo en PathMNIST
- ✅ Logs de entrenamiento
- ✅ Métricas de rendimiento
- ✅ Commit y push automático

---

### 4. **Quick Validation** - Validación Rápida
Validación rápida del sistema (ideal para CI/CD).

**Duración estimada**: 5-10 minutos  
**Commits generados**: 2  
**Artefactos**: ~50 MB  

**Componentes:**
1. System Check
2. Experimental Lab Tests

**Comando:**
```bash
python3 orchestrator/master_orchestrator.py
# Seleccionar opción 4
```

**Resultados:**
- ✅ Verificación del sistema
- ✅ Tests del laboratorio
- ✅ Commits y push automáticos

---

## 🔧 Uso de Scripts Individuales con Auto-Commit

### Experimento Real con Auto-Commit
```bash
python3 experiments/run_experiment_auto.py
```

**Qué hace:**
1. Ejecuta experimento completo (Genetic + NAS + Hybrid)
2. Genera todos los JSONs y artefactos
3. Hace commit automático con metadata
4. Push automático a GitHub

**Commit generado:**
```
auto: Real experiment with neuron discovery

Timestamp: 2026-01-28T22:00:00.000000
Duration: 24.60s

Metadata:
  experiment_dir: experiments/auto_experiment_1769637600
  total_neurons: 3
  average_score: 66.80
```

### Benchmark con Auto-Commit
```bash
python3 benchmarks/run_benchmark_auto.py --dataset pathmnist --epochs 50 --batch_size 256
```

**Qué hace:**
1. Ejecuta benchmark en MedMNIST
2. Guarda logs y métricas
3. Hace commit automático
4. Push automático a GitHub

**Commit generado:**
```
auto: MedMNIST benchmark - pathmnist

Timestamp: 2026-01-28T22:30:00.000000
Duration: 1200.50s

Metadata:
  dataset: pathmnist
  epochs: 50
  batch_size: 256
  success: true
```

---

## 🔄 Uso Programático

### Context Manager
```python
from orchestrator.auto_commit import AutoCommitContext

with AutoCommitContext("Mi experimento") as ctx:
    # Tu código aquí
    result = run_my_experiment()
    
    # Añadir archivos
    ctx.add_file("results.json")
    ctx.add_file("model.pt")
    
    # Añadir metadata
    ctx.add_metadata("accuracy", 95.5)
    ctx.add_metadata("loss", 0.123)
    
    # Al salir, se hace commit y push automático
```

### Decorador
```python
from orchestrator.auto_commit import auto_commit_decorator

@auto_commit_decorator("Experimento completado", auto_push=True)
def my_experiment():
    # Tu código
    results = train_model()
    
    # Retornar archivos y metadata
    return {
        'files': ['results.json', 'model.pt'],
        'metadata': {'accuracy': 95.5}
    }

# Al ejecutar, se hace commit y push automático
my_experiment()
```

### Función Helper
```python
from orchestrator.auto_commit import commit_and_push

# Ejecutar experimento
run_experiment()

# Commit y push manual
commit_and_push(
    message="Experimento completado",
    files=["results.json", "model.pt"]
)
```

---

## 📊 Estructura de Reportes

Todos los experimentos generan reportes en `execution_reports/`:

```
execution_reports/
├── plan_full_system_1769637600.json
├── plan_experimental_only_1769637800.json
├── benchmark_pathmnist_1769638000.json
└── ...
```

### Formato de Reporte
```json
{
  "plan_name": "full_system",
  "timestamp": "2026-01-28T22:00:00.000000",
  "total_duration_seconds": 1800.5,
  "total_experiments": 5,
  "successful": 5,
  "failed": 0,
  "experiments": [
    {
      "name": "System Check",
      "description": "Verificación completa del sistema",
      "script": "tests/system_check.py",
      "success": true,
      "duration_seconds": 120.5,
      "timestamp": "2026-01-28T22:00:00.000000"
    },
    ...
  ],
  "execution_log": [...]
}
```

---

## 🚀 Ejecución Continua (CI/CD)

### GitHub Actions (Recomendado)
Crear `.github/workflows/zenith_experiments.yml`:

```yaml
name: Zenith Experiments

on:
  schedule:
    - cron: '0 0 * * *'  # Diario a medianoche
  workflow_dispatch:  # Manual

jobs:
  run-experiments:
    runs-on: self-hosted  # Requiere GPU
    
    steps:
      - uses: actions/checkout@v2
      
      - name: Run Quick Validation
        run: python3 orchestrator/master_orchestrator.py --plan quick_validation
      
      - name: Run Experiments
        run: python3 experiments/run_experiment_auto.py
      
      - name: Push Results
        run: git push origin master
```

### Cron Job (Linux)
```bash
# Editar crontab
crontab -e

# Añadir línea para ejecución diaria
0 0 * * * cd /home/zenith && python3 orchestrator/master_orchestrator.py --plan experimental_only
```

---

## 📝 Logs y Tracking

### Logs de Ejecución
Todos los logs se guardan en `logs/`:

```
logs/
├── orchestrator_20260128_220000.log
├── experiment_20260128_220500.log
├── benchmark_20260128_221000.log
└── ...
```

### Telemetry
El sistema de telemetría guarda métricas detalladas:

```
logs/
├── telemetry_experiment_1769637600.json
├── telemetry_benchmark_1769637800.json
└── ...
```

---

## ⚙️ Configuración

### Variables de Entorno
```bash
# Habilitar/deshabilitar auto-commit
export ZENITH_AUTO_COMMIT=true

# Habilitar/deshabilitar auto-push
export ZENITH_AUTO_PUSH=true

# Directorio de experimentos
export ZENITH_EXPERIMENTS_DIR=/home/zenith/experiments

# Directorio de reportes
export ZENITH_REPORTS_DIR=/home/zenith/execution_reports
```

### Archivo de Configuración
Crear `config/orchestrator.json`:

```json
{
  "auto_commit": true,
  "auto_push": true,
  "repo_path": "/home/zenith",
  "experiments_dir": "experiments",
  "reports_dir": "execution_reports",
  "logs_dir": "logs",
  "git": {
    "remote": "origin",
    "branch": "master"
  }
}
```

---

## 🎯 Mejores Prácticas

### 1. **Ejecutar Validación Antes de Experimentos Largos**
```bash
# Primero validación rápida
python3 orchestrator/master_orchestrator.py --plan quick_validation

# Si pasa, ejecutar plan completo
python3 orchestrator/master_orchestrator.py --plan full_system
```

### 2. **Revisar Logs Después de Ejecución**
```bash
# Ver último log
tail -f logs/orchestrator_*.log

# Ver reportes
cat execution_reports/plan_*.json | jq .
```

### 3. **Limpiar Experimentos Antiguos**
```bash
# Limpiar experimentos > 30 días
find experiments/ -type d -mtime +30 -exec rm -rf {} \;
```

### 4. **Monitorear Espacio en Disco**
```bash
# Ver uso de disco
du -sh experiments/ execution_reports/ logs/
```

---

## 🔒 Seguridad

### Credenciales de Git
Asegúrate de tener configurado:

```bash
# Configurar credenciales
git config --global user.name "Luis Agreda"
git config --global user.email "luisagreda.ai@gmail.com"

# Configurar credential helper (para auto-push)
git config --global credential.helper store
```

### Permisos
```bash
# Dar permisos de ejecución
chmod +x orchestrator/master_orchestrator.py
chmod +x experiments/run_experiment_auto.py
chmod +x benchmarks/run_benchmark_auto.py
```

---

## 📞 Soporte

**Autor**: Luis Agreda  
**Email**: luisagreda.ai@gmail.com  

---

**Desarrollado con 🎯 por Luis Agreda para el Proyecto Zenith**  
**Copyright © 2026 - MIT License**
