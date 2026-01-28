# 🏆 ZENITH SOTA BENCHMARK SYSTEM

## Sistema para Superar State-of-the-Art en MedMNIST2D

Este sistema está diseñado para **superar los benchmarks de ResNet-18/50, AutoML y AutoKeras** en todos los datasets de MedMNIST2D.

---

## 🎯 Objetivo: Superar SOTA

### Benchmarks a Superar

| Dataset | ResNet-18 (28) | ResNet-50 (28) | AutoKeras | Google AutoML | **ZENITH TARGET** |
|---------|----------------|----------------|-----------|---------------|-------------------|
| **PathMNIST** | AUC: 0.983, ACC: 90.7% | AUC: 0.990, ACC: 91.1% | AUC: 0.959, ACC: 83.4% | AUC: 0.944, ACC: 72.8% | **AUC: >0.990, ACC: >91%** |
| **ChestMNIST** | AUC: 0.768, ACC: 94.7% | AUC: 0.769, ACC: 94.7% | AUC: 0.742, ACC: 93.7% | AUC: 0.778, ACC: 94.8% | **AUC: >0.780, ACC: >95%** |
| **DermaMNIST** | AUC: 0.917, ACC: 73.5% | AUC: 0.913, ACC: 73.5% | AUC: 0.915, ACC: 74.9% | AUC: 0.914, ACC: 76.8% | **AUC: >0.920, ACC: >77%** |
| **OCTMNIST** | AUC: 0.943, ACC: 74.3% | AUC: 0.952, ACC: 76.2% | AUC: 0.955, ACC: 76.3% | AUC: 0.963, ACC: 77.1% | **AUC: >0.965, ACC: >78%** |
| **PneumoniaMNIST** | AUC: 0.944, ACC: 85.4% | AUC: 0.948, ACC: 85.4% | AUC: 0.947, ACC: 87.8% | AUC: 0.991, ACC: 94.6% | **AUC: >0.992, ACC: >95%** |
| **RetinaMNIST** | AUC: 0.717, ACC: 52.4% | AUC: 0.726, ACC: 52.8% | AUC: 0.719, ACC: 50.3% | AUC: 0.750, ACC: 53.1% | **AUC: >0.755, ACC: >54%** |

---

## 🏗️ Arquitecturas Implementadas

### 1. ZenithNet2D (OmniNeuron + KAN)
**Arquitectura principal de la investigación**
- OmniNeuron para extracción de features
- KAN para clasificación (razonamiento lógico)
- Hiperparámetros optimizables: base_dim, dropout, lr, batch_size, weight_decay

### 2. Pure OmniNeuron Network
**Solo neuronas cognitivas**
- OmniNeuron en todas las capas
- Sin KAN, solo neuronas adaptativas
- Demuestra poder de OmniNeuron standalone

### 3. Pure KAN Network
**Solo Kolmogorov-Arnold Networks**
- Conv + GELU para features
- KAN layers para clasificación
- Demuestra poder de KAN standalone

### 4. Discovered Neuron Network
**Neuronas evolutivas**
- Descubre neurona con algoritmo genético
- Usa neurona descubierta en toda la red
- Optimización automática de activaciones

### 5. Meta-Architecture
**Arquitecturas revolucionarias**
- Topología dinámica
- Meta-neuronas (Liquid, Hyper, Attention, Memory)
- Meta-bloques adaptativos

---

## 🔬 Sistema de Optimización

### Optuna Hyperparameter Search

Para cada arquitectura y dataset:

1. **Fase 1: Exploración (50 trials)**
   - Optimiza: base_dim, lr, batch_size, dropout, weight_decay
   - Métrica objetivo: AUC
   - Pruning: MedianPruner para eficiencia

2. **Fase 2: Entrenamiento Final (Top 3)**
   - Entrena 100 epochs con mejores hiperparámetros
   - Guarda mejor modelo de cada configuración
   - Mide Accuracy Y AUC

3. **Fase 3: Guardado Organizado**
   ```
   sota_results/
   ├── ZenithNet2D/
   │   ├── pathmnist/
   │   │   ├── rank1_model.pt
   │   │   ├── rank1_results.json
   │   │   ├── rank2_model.pt
   │   │   ├── rank2_results.json
   │   │   ├── rank3_model.pt
   │   │   ├── rank3_results.json
   │   │   └── summary.json
   │   ├── chestmnist/
   │   │   └── ...
   │   └── ...
   ├── PureOmniNet/
   │   └── ...
   └── global_summary.json
   ```

---

## 🚀 Uso

### Ejecución Completa (Todos los datasets)
```bash
python3 benchmarks/medmnist_2d/sota_benchmark.py \
    --architectures all \
    --datasets all \
    --n_trials 50 \
    --epochs_per_trial 30 \
    --final_epochs 100
```

### Ejecución Rápida (Test)
```bash
python3 benchmarks/medmnist_2d/sota_benchmark.py \
    --architectures zenithnet \
    --datasets pathmnist \
    --n_trials 10 \
    --epochs_per_trial 10 \
    --final_epochs 20
```

### Con Auto-Commit
```bash
python3 benchmarks/run_sota_auto.py \
    --datasets pathmnist,chestmnist \
    --n_trials 20 \
    --final_epochs 50
```

---

## 📊 Formato de Resultados

### summary.json
```json
{
  "architecture": "ZenithNet2D",
  "dataset": "pathmnist",
  "timestamp": "2026-01-28T22:00:00",
  "n_trials": 50,
  "best_trial": {
    "params": {
      "base_dim": 64,
      "lr": 0.001,
      "batch_size": 128,
      "dropout": 0.5,
      "weight_decay": 0.01
    },
    "auc": 0.992
  },
  "top_3_results": [
    {
      "rank": 1,
      "best_accuracy": 92.5,
      "best_auc": 0.992,
      "params": {...},
      "model_path": "rank1_model.pt"
    },
    ...
  ]
}
```

### rank1_results.json
```json
{
  "rank": 1,
  "params": {
    "base_dim": 64,
    "lr": 0.001,
    "batch_size": 128,
    "dropout": 0.5,
    "weight_decay": 0.01
  },
  "best_accuracy": 92.5,
  "best_auc": 0.992,
  "history": [
    {"epoch": 1, "loss": 2.1, "accuracy": 45.2, "auc": 0.65},
    {"epoch": 2, "loss": 1.8, "accuracy": 52.3, "auc": 0.72},
    ...
  ],
  "model_path": "rank1_model.pt"
}
```

---

## 📈 Estrategia para Superar SOTA

### 1. Optimización de Hiperparámetros
- **50 trials** de Optuna por arquitectura/dataset
- Búsqueda en espacio amplio de hiperparámetros
- Pruning para eficiencia

### 2. Entrenamiento Largo
- **100 epochs** para top-3 modelos
- Cosine annealing scheduler
- AdamW con weight decay

### 3. Ensemble (Futuro)
- Combinar top-3 modelos
- Voting o averaging
- Boost adicional de 1-2%

### 4. Data Augmentation (Futuro)
- Rotaciones, flips
- Color jitter
- Mixup/Cutmix

---

## 🎯 Plan de Ejecución

### Fase 1: Validación (2 datasets)
```bash
python3 benchmarks/run_sota_auto.py \
    --datasets pathmnist,chestmnist \
    --n_trials 20 \
    --final_epochs 50
```
**Duración**: ~4-6 horas  
**Objetivo**: Verificar que el sistema funciona

### Fase 2: Benchmark Completo (12 datasets)
```bash
python3 benchmarks/run_sota_auto.py \
    --datasets all \
    --n_trials 50 \
    --final_epochs 100
```
**Duración**: ~24-48 horas  
**Objetivo**: Resultados SOTA en todos los datasets

### Fase 3: Refinamiento
- Analizar resultados
- Ajustar arquitecturas si es necesario
- Re-ejecutar en datasets donde no se superó SOTA

---

## 📊 Métricas Medidas

### Accuracy (ACC)
- Porcentaje de predicciones correctas
- Métrica principal para clasificación

### Area Under ROC Curve (AUC)
- Métrica más robusta
- Mejor para datasets desbalanceados
- Usada en papers de MedMNIST

### Ambas métricas se reportan para comparación directa con papers

---

## 🔧 Configuración Recomendada

### Para GPU Potente (MI300X)
```bash
--n_trials 50
--epochs_per_trial 30
--final_epochs 100
--batch_size 256
```

### Para GPU Limitada
```bash
--n_trials 20
--epochs_per_trial 20
--final_epochs 50
--batch_size 128
```

### Para Test Rápido
```bash
--n_trials 5
--epochs_per_trial 10
--final_epochs 20
--batch_size 64
```

---

## 📞 Soporte

**Autor**: Luis Agreda  
**Email**: luisagreda.ai@gmail.com  

---

**Desarrollado con 🏆 por Luis Agreda para el Proyecto Zenith**  
**Copyright © 2026 - MIT License**
