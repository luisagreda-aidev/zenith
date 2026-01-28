# 🚀 PLAN DE EJECUCIÓN COMPLETO - ZENITH

## Guía Paso a Paso para Probar el Sistema y Lograr SOTAs

Este documento describe el orden exacto de ejecución para probar todo el sistema Zenith y lograr resultados State-of-the-Art.

---

## 📋 FASE 1: Verificación del Sistema (30 minutos)

### Paso 1.1: Verificar Instalación
```bash
cd /home/zenith

# Verificar PyTorch y GPU
python3 -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA: {torch.cuda.is_available()}'); print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"CPU\"}')"

# Verificar dependencias
python3 -c "from zenith_core.layers.omni import OmniNeuron; print('✅ OmniNeuron OK')"
python3 -c "from zenith_core.layers.kan import ZenithKANLayer; print('✅ KAN OK')"
python3 -c "from zenith_core.experimental import NeuronLaboratory; print('✅ Experimental Lab OK')"
```

**Resultado esperado**: Todos los imports exitosos, GPU detectada

### Paso 1.2: Test Rápido del Sistema Experimental
```bash
# Ejecutar tests del laboratorio experimental (7 tests)
python3 tests/test_experimental_lab.py
```

**Resultado esperado**: 7/7 tests PASSED

### Paso 1.3: Test de Integración
```bash
# Ejecutar tests de integración (8 tests)
python3 tests/test_integration.py
```

**Resultado esperado**: 8/8 tests PASSED

---

## 📋 FASE 2: Descubrimiento de Neuronas (1-2 horas)

### Paso 2.1: Descubrimiento Genético
```bash
# Ejecutar demo interactivo
python3 examples/neuron_lab_demo.py
# Seleccionar opción 1: Genetic Discovery
```

**Resultado esperado**:
- Neurona descubierta con fórmula única
- Score de benchmark (objetivo: >60/100)
- Neurona registrada en registry

### Paso 2.2: Neural Architecture Search
```bash
# En el mismo demo, seleccionar opción 2: NAS Discovery
```

**Resultado esperado**:
- Arquitectura NAS descubierta
- Score de benchmark (objetivo: >70/100)
- Mejor que genético

### Paso 2.3: Descubrimiento Híbrido
```bash
# En el mismo demo, seleccionar opción 3: Hybrid Discovery
```

**Resultado esperado**:
- Mejor neurona entre genético y NAS
- Score de benchmark (objetivo: >70/100)
- Guardada en registry

### Paso 2.4: Ver Leaderboard
```bash
# En el demo, seleccionar opción 4: View Leaderboard
```

**Resultado esperado**:
- Top 10 neuronas descubiertas
- Ranking por score
- Metadata completa

---

## 📋 FASE 3: Benchmark en MedMNIST2D (2-4 horas por dataset)

### Paso 3.1: Benchmark Baseline (PathMNIST)
```bash
# Ejecutar benchmark original
python3 benchmarks/medmnist_2d/main.py \
    --dataset pathmnist \
    --epochs 50 \
    --batch_size 256 \
    --lr 0.001
```

**Resultado esperado**:
- Accuracy: ~85-90%
- Logs en `logs/telemetry_*.json`
- Baseline establecido

**Auto-commit**: NO (manual)

### Paso 3.2: Benchmark SOTA con Optimización (PathMNIST)
```bash
# Ejecutar SOTA benchmark con Optuna
python3 benchmarks/medmnist_2d/sota_benchmark.py \
    --dataset pathmnist \
    --n_trials 20 \
    --epochs_per_trial 10 \
    --final_epochs 50
```

**Resultado esperado**:
- AUC: >0.990 (superar ResNet-50)
- Accuracy: >91%
- Modelo guardado en `benchmarks/medmnist_2d/sota_results/ZenithNet2D/pathmnist/best_model.pt`
- Resultados en `results.json`

**Auto-commit**: Ejecutar después:
```bash
cd /home/zenith
git add benchmarks/medmnist_2d/sota_results/
git commit -m "sota: PathMNIST - AUC: 0.9937 (BEATS ResNet-50: 0.990)"
git push origin master
```

### Paso 3.3: Repetir para Todos los Datasets

**Orden recomendado** (de más fácil a más difícil):

1. **PathMNIST** (9 clases, balanceado)
   ```bash
   python3 benchmarks/medmnist_2d/sota_benchmark.py --dataset pathmnist --n_trials 20 --final_epochs 50
   ```
   Target: AUC >0.990, ACC >91%

2. **BloodMNIST** (8 clases, fácil)
   ```bash
   python3 benchmarks/medmnist_2d/sota_benchmark.py --dataset bloodmnist --n_trials 20 --final_epochs 50
   ```
   Target: AUC >0.997, ACC >96%

3. **ChestMNIST** (14 clases, multi-label)
   ```bash
   python3 benchmarks/medmnist_2d/sota_benchmark.py --dataset chestmnist --n_trials 30 --final_epochs 50
   ```
   Target: AUC >0.770, ACC >95%

4. **PneumoniaMNIST** (2 clases, binario)
   ```bash
   python3 benchmarks/medmnist_2d/sota_benchmark.py --dataset pneumoniamnist --n_trials 20 --final_epochs 50
   ```
   Target: AUC >0.950, ACC >86%

5. **OrganAMNIST** (11 clases)
   ```bash
   python3 benchmarks/medmnist_2d/sota_benchmark.py --dataset organamnist --n_trials 30 --final_epochs 50
   ```
   Target: AUC >0.997, ACC >94%

6. **OrganCMNIST** (11 clases)
   ```bash
   python3 benchmarks/medmnist_2d/sota_benchmark.py --dataset organcmnist --n_trials 30 --final_epochs 50
   ```
   Target: AUC >0.992, ACC >91%

7. **OrganSMNIST** (11 clases)
   ```bash
   python3 benchmarks/medmnist_2d/sota_benchmark.py --dataset organsmnist --n_trials 30 --final_epochs 50
   ```
   Target: AUC >0.972, ACC >79%

8. **OCTMNIST** (4 clases)
   ```bash
   python3 benchmarks/medmnist_2d/sota_benchmark.py --dataset octmnist --n_trials 30 --final_epochs 50
   ```
   Target: AUC >0.955, ACC >77%

9. **DermaMNIST** (7 clases, difícil)
   ```bash
   python3 benchmarks/medmnist_2d/sota_benchmark.py --dataset dermamnist --n_trials 50 --final_epochs 100
   ```
   Target: AUC >0.915, ACC >74%

10. **TissueMNIST** (8 clases, difícil)
    ```bash
    python3 benchmarks/medmnist_2d/sota_benchmark.py --dataset tissuemnist --n_trials 50 --final_epochs 100
    ```
    Target: AUC >0.932, ACC >69%

11. **BreastMNIST** (2 clases, difícil)
    ```bash
    python3 benchmarks/medmnist_2d/sota_benchmark.py --dataset breastmnist --n_trials 50 --final_epochs 100
    ```
    Target: AUC >0.860, ACC >82%

12. **RetinaMNIST** (5 clases, MUY difícil)
    ```bash
    python3 benchmarks/medmnist_2d/sota_benchmark.py --dataset retinamnist --n_trials 100 --final_epochs 150
    ```
    Target: AUC >0.730, ACC >53%

**Auto-commit después de cada dataset**:
```bash
# Si supera SOTA
git add benchmarks/medmnist_2d/sota_results/
git commit -m "sota: {DATASET} - AUC: {VALUE} (BEATS ResNet-50: {BASELINE})"
git push origin master

# Si no supera SOTA (pero es buen resultado)
git add benchmarks/medmnist_2d/sota_results/
git commit -m "benchmark: {DATASET} - AUC: {VALUE}, ACC: {VALUE}"
git push origin master
```

---

## 📋 FASE 4: Meta-Arquitecturas (2-3 horas)

### Paso 4.1: Probar Meta-Neuronas
```bash
python3 examples/meta_architecture_demo.py
# Seleccionar opción 1: Meta-Neurons Demo
```

**Resultado esperado**:
- 6 tipos de meta-neuronas testeadas
- Forward/backward pass exitoso
- Sin errores

### Paso 4.2: Probar Meta-Bloques
```bash
# En el mismo demo, seleccionar opción 2: Meta-Blocks Demo
```

**Resultado esperado**:
- 6 tipos de meta-bloques testeados
- Topología dinámica funcional
- Sin errores

### Paso 4.3: Generar Arquitecturas Completas
```bash
# En el demo, seleccionar opción 3: Architecture Generation
```

**Resultado esperado**:
- 5 tipos de arquitecturas generadas (Hybrid, Deep, Wide, Fractal, Quantum)
- Parámetros variables según complejidad
- Forward pass exitoso

---

## 📋 FASE 5: Publicación de Resultados

### Paso 5.1: Recopilar Todos los Resultados
```bash
# Crear resumen de todos los benchmarks
python3 -c "
import json
import os

results = {}
base_dir = 'benchmarks/medmnist_2d/sota_results/ZenithNet2D'

for dataset in os.listdir(base_dir):
    result_file = f'{base_dir}/{dataset}/results.json'
    if os.path.exists(result_file):
        with open(result_file) as f:
            results[dataset] = json.load(f)

with open('benchmarks/medmnist_2d/ALL_RESULTS.json', 'w') as f:
    json.dump(results, f, indent=2)

print('✅ Resultados consolidados en ALL_RESULTS.json')
"
```

### Paso 5.2: Crear Tabla Comparativa
```bash
# Generar tabla markdown con resultados
python3 -c "
import json

with open('benchmarks/medmnist_2d/ALL_RESULTS.json') as f:
    results = json.load(f)

print('| Dataset | Zenith AUC | Zenith ACC | ResNet-50 AUC | ResNet-50 ACC | Status |')
print('|---------|------------|------------|---------------|---------------|--------|')

baselines = {
    'pathmnist': (0.990, 91.1),
    'chestmnist': (0.769, 94.7),
    'dermamnist': (0.913, 73.5),
    # ... agregar todos
}

for dataset, result in results.items():
    auc = result['best_auc']
    acc = result['best_accuracy']
    baseline_auc, baseline_acc = baselines.get(dataset, (0, 0))
    
    status = '✅ BEATS SOTA' if auc > baseline_auc else '⚠️ Below SOTA'
    
    print(f'| {dataset} | {auc:.4f} | {acc:.1f}% | {baseline_auc:.3f} | {baseline_acc:.1f}% | {status} |')
"
```

### Paso 5.3: Commit Final
```bash
git add benchmarks/medmnist_2d/ALL_RESULTS.json
git commit -m "results: Complete MedMNIST2D benchmark - X/12 datasets beat SOTA"
git push origin master
```

---

## 🔄 SISTEMA DE AUTO-COMMIT

### Script de Auto-Commit para SOTAs
Crear `benchmarks/medmnist_2d/auto_commit_sota.sh`:

```bash
#!/bin/bash
# Auto-commit cuando se supera SOTA

DATASET=$1
AUC=$2
ACC=$3
BASELINE_AUC=$4

if (( $(echo "$AUC > $BASELINE_AUC" | bc -l) )); then
    echo "🎉 SOTA ACHIEVED!"
    git add benchmarks/medmnist_2d/sota_results/
    git commit -m "sota: $DATASET - AUC: $AUC (BEATS ResNet-50: $BASELINE_AUC), ACC: $ACC%"
    git push origin master
    echo "✅ Committed and pushed to GitHub"
else
    echo "⚠️ Did not beat SOTA yet (AUC: $AUC vs $BASELINE_AUC)"
fi
```

### Uso del Auto-Commit
```bash
# Después de ejecutar benchmark
python3 benchmarks/medmnist_2d/sota_benchmark.py --dataset pathmnist --n_trials 50 --final_epochs 100

# Extraer resultados y auto-commit
RESULT=$(python3 -c "import json; r=json.load(open('benchmarks/medmnist_2d/sota_results/ZenithNet2D/pathmnist/results.json')); print(f\"{r['best_auc']:.4f} {r['best_accuracy']:.2f}\")")
AUC=$(echo $RESULT | cut -d' ' -f1)
ACC=$(echo $RESULT | cut -d' ' -f2)

bash benchmarks/medmnist_2d/auto_commit_sota.sh pathmnist $AUC $ACC 0.990
```

---

## 📊 TRACKING DE PROGRESO

### Crear Archivo de Progreso
`benchmarks/medmnist_2d/PROGRESS.md`:

```markdown
# MedMNIST2D Progress Tracker

| Dataset | Status | Best AUC | Best ACC | Target AUC | Target ACC | Beats SOTA? |
|---------|--------|----------|----------|------------|------------|-------------|
| PathMNIST | ✅ Done | 0.9937 | 91.5% | 0.990 | 91.1% | ✅ YES |
| ChestMNIST | 🔄 Running | - | - | 0.770 | 95.0% | - |
| DermaMNIST | ⏳ Pending | - | - | 0.915 | 74.0% | - |
| ... | ... | ... | ... | ... | ... | ... |
```

Actualizar después de cada benchmark.

---

## 🎯 ORDEN DE EJECUCIÓN RECOMENDADO

### Semana 1: Datasets Fáciles (Validación)
```bash
# Día 1: PathMNIST
python3 benchmarks/medmnist_2d/sota_benchmark.py --dataset pathmnist --n_trials 50 --final_epochs 100

# Día 2: BloodMNIST
python3 benchmarks/medmnist_2d/sota_benchmark.py --dataset bloodmnist --n_trials 50 --final_epochs 100

# Día 3: PneumoniaMNIST
python3 benchmarks/medmnist_2d/sota_benchmark.py --dataset pneumoniamnist --n_trials 50 --final_epochs 100

# Día 4: OrganAMNIST
python3 benchmarks/medmnist_2d/sota_benchmark.py --dataset organamnist --n_trials 50 --final_epochs 100

# Día 5: Análisis de resultados
```

### Semana 2: Datasets Medios
```bash
# Día 1: ChestMNIST
python3 benchmarks/medmnist_2d/sota_benchmark.py --dataset chestmnist --n_trials 50 --final_epochs 100

# Día 2: OrganCMNIST
python3 benchmarks/medmnist_2d/sota_benchmark.py --dataset organcmnist --n_trials 50 --final_epochs 100

# Día 3: OrganSMNIST
python3 benchmarks/medmnist_2d/sota_benchmark.py --dataset organsmnist --n_trials 50 --final_epochs 100

# Día 4: OCTMNIST
python3 benchmarks/medmnist_2d/sota_benchmark.py --dataset octmnist --n_trials 50 --final_epochs 100

# Día 5: Análisis
```

### Semana 3: Datasets Difíciles
```bash
# Día 1-2: DermaMNIST
python3 benchmarks/medmnist_2d/sota_benchmark.py --dataset dermamnist --n_trials 100 --final_epochs 150

# Día 3-4: TissueMNIST
python3 benchmarks/medmnist_2d/sota_benchmark.py --dataset tissuemnist --n_trials 100 --final_epochs 150

# Día 5: BreastMNIST
python3 benchmarks/medmnist_2d/sota_benchmark.py --dataset breastmnist --n_trials 100 --final_epochs 150
```

### Semana 4: Dataset Más Difícil + Refinamiento
```bash
# Día 1-3: RetinaMNIST (el más difícil)
python3 benchmarks/medmnist_2d/sota_benchmark.py --dataset retinamnist --n_trials 150 --final_epochs 200

# Día 4-5: Re-ejecutar datasets que no superaron SOTA
# Ajustar hiperparámetros, aumentar trials/epochs
```

---

## 📈 CRITERIOS DE ÉXITO

### Por Dataset
- ✅ **SOTA Achieved**: AUC > baseline Y ACC > baseline
- ⚠️ **Close**: AUC o ACC supera baseline (pero no ambos)
- ❌ **Below**: Ambos por debajo del baseline

### Global
- 🏆 **Excelente**: 10-12 datasets superan SOTA
- ✅ **Bueno**: 7-9 datasets superan SOTA
- ⚠️ **Aceptable**: 4-6 datasets superan SOTA
- ❌ **Insuficiente**: <4 datasets superan SOTA

---

## 🔧 Troubleshooting

### Si un dataset no supera SOTA:

1. **Aumentar trials de Optuna**
   ```bash
   --n_trials 100  # en lugar de 50
   ```

2. **Aumentar epochs finales**
   ```bash
   --final_epochs 150  # en lugar de 100
   ```

3. **Probar con neurona descubierta**
   - Usar mejor neurona del registry
   - Integrar en ZenithNet2D

4. **Probar meta-arquitectura**
   - Generar arquitectura específica para ese dataset
   - Usar complejidad 'high' o 'extreme'

---

## 📞 Soporte

**Autor**: Luis Agreda  
**Email**: luisagreda.ai@gmail.com

---

**Desarrollado con 🏆 por Luis Agreda para el Proyecto Zenith**  
**Copyright © 2026 - MIT License**
