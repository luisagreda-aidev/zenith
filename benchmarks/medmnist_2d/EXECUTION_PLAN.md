# 🏆 PLAN DE EJECUCIÓN - MedMNIST2D SOTA

## Guía Completa para Superar State-of-the-Art

Este plan describe cómo ejecutar benchmarks en los 12 datasets de MedMNIST2D y lograr resultados SOTA con auto-commit.

---

## 🎯 OBJETIVOS

Superar los siguientes baselines:

| Dataset | ResNet-50 AUC | ResNet-50 ACC | **Zenith Target** |
|---------|---------------|---------------|-------------------|
| PathMNIST | 0.990 | 91.1% | **>0.990, >91%** |
| ChestMNIST | 0.769 | 94.7% | **>0.770, >95%** |
| DermaMNIST | 0.913 | 73.5% | **>0.915, >74%** |
| OCTMNIST | 0.952 | 76.2% | **>0.955, >77%** |
| PneumoniaMNIST | 0.948 | 85.4% | **>0.950, >86%** |
| RetinaMNIST | 0.726 | 52.8% | **>0.730, >53%** |
| BreastMNIST | 0.857 | 81.2% | **>0.860, >82%** |
| BloodMNIST | 0.997 | 95.6% | **>0.997, >96%** |
| TissueMNIST | 0.931 | 68.0% | **>0.932, >69%** |
| OrganAMNIST | 0.997 | 93.5% | **>0.997, >94%** |
| OrganCMNIST | 0.992 | 90.5% | **>0.992, >91%** |
| OrganSMNIST | 0.972 | 78.5% | **>0.972, >79%** |

---

## 🚀 EJECUCIÓN RÁPIDA

### Comando Base
```bash
cd /home/zenith

python3 benchmarks/medmnist_2d/sota_benchmark.py \
    --dataset {DATASET} \
    --n_trials {TRIALS} \
    --epochs_per_trial 10 \
    --final_epochs {EPOCHS}
```

### Configuraciones Recomendadas

**Datasets Fáciles** (PathMNIST, BloodMNIST, PneumoniaMNIST, OrganAMNIST):
```bash
--n_trials 20 --final_epochs 50
```

**Datasets Medios** (ChestMNIST, OrganCMNIST, OrganSMNIST, OCTMNIST):
```bash
--n_trials 30 --final_epochs 75
```

**Datasets Difíciles** (DermaMNIST, TissueMNIST, BreastMNIST):
```bash
--n_trials 50 --final_epochs 100
```

**Dataset Muy Difícil** (RetinaMNIST):
```bash
--n_trials 100 --final_epochs 150
```

---

## 📋 ORDEN DE EJECUCIÓN RECOMENDADO

### 1. PathMNIST (FÁCIL - Validación del Sistema)
```bash
python3 benchmarks/medmnist_2d/sota_benchmark.py \
    --dataset pathmnist \
    --n_trials 20 \
    --final_epochs 50
```

**Duración**: ~2-3 horas  
**Target**: AUC >0.990, ACC >91%  
**Status**: ⏳ Pendiente de re-evaluación imparcial en el split `test` (`results.json` con `test_auc`)

**Auto-commit**:
```bash
# Extraer resultados
RESULT=$(python3 -c "import json; r=json.load(open('benchmarks/medmnist_2d/sota_results/ZenithNet2D/pathmnist/results.json')); print(f\"{r['best_auc']:.4f} {r['best_accuracy']:.2f}\")")
AUC=$(echo $RESULT | cut -d' ' -f1)
ACC=$(echo $RESULT | cut -d' ' -f2)

# Commit si supera SOTA
if (( $(echo "$AUC > 0.990" | bc -l) )); then
    git add benchmarks/medmnist_2d/sota_results/
    git commit -m "sota: PathMNIST - AUC: $AUC (BEATS ResNet-50: 0.990), ACC: $ACC%"
    git push origin master
fi
```

---

### 2. BloodMNIST (FÁCIL)
```bash
python3 benchmarks/medmnist_2d/sota_benchmark.py \
    --dataset bloodmnist \
    --n_trials 20 \
    --final_epochs 50
```

**Duración**: ~2-3 horas  
**Target**: AUC >0.997, ACC >96%  
**Dificultad**: ⭐ Fácil (8 clases, bien balanceado)

**Auto-commit**:
```bash
RESULT=$(python3 -c "import json; r=json.load(open('benchmarks/medmnist_2d/sota_results/ZenithNet2D/bloodmnist/results.json')); print(f\"{r['best_auc']:.4f} {r['best_accuracy']:.2f}\")")
AUC=$(echo $RESULT | cut -d' ' -f1)
ACC=$(echo $RESULT | cut -d' ' -f2)

if (( $(echo "$AUC > 0.997" | bc -l) )); then
    git add benchmarks/medmnist_2d/sota_results/
    git commit -m "sota: BloodMNIST - AUC: $AUC (BEATS ResNet-50: 0.997), ACC: $ACC%"
    git push origin master
fi
```

---

### 3. PneumoniaMNIST (FÁCIL - Binario)
```bash
python3 benchmarks/medmnist_2d/sota_benchmark.py \
    --dataset pneumoniamnist \
    --n_trials 20 \
    --final_epochs 50
```

**Duración**: ~2-3 horas  
**Target**: AUC >0.950, ACC >86%  
**Dificultad**: ⭐ Fácil (2 clases, binario)

**Auto-commit**:
```bash
RESULT=$(python3 -c "import json; r=json.load(open('benchmarks/medmnist_2d/sota_results/ZenithNet2D/pneumoniamnist/results.json')); print(f\"{r['best_auc']:.4f} {r['best_accuracy']:.2f}\")")
AUC=$(echo $RESULT | cut -d' ' -f1)
ACC=$(echo $RESULT | cut -d' ' -f2)

if (( $(echo "$AUC > 0.950" | bc -l) )); then
    git add benchmarks/medmnist_2d/sota_results/
    git commit -m "sota: PneumoniaMNIST - AUC: $AUC (BEATS ResNet-50: 0.948), ACC: $ACC%"
    git push origin master
fi
```

---

### 4. OrganAMNIST (FÁCIL)
```bash
python3 benchmarks/medmnist_2d/sota_benchmark.py \
    --dataset organamnist \
    --n_trials 20 \
    --final_epochs 50
```

**Duración**: ~2-3 horas  
**Target**: AUC >0.997, ACC >94%  
**Dificultad**: ⭐ Fácil (11 clases, CT scans)

**Auto-commit**:
```bash
RESULT=$(python3 -c "import json; r=json.load(open('benchmarks/medmnist_2d/sota_results/ZenithNet2D/organamnist/results.json')); print(f\"{r['best_auc']:.4f} {r['best_accuracy']:.2f}\")")
AUC=$(echo $RESULT | cut -d' ' -f1)
ACC=$(echo $RESULT | cut -d' ' -f2)

if (( $(echo "$AUC > 0.997" | bc -l) )); then
    git add benchmarks/medmnist_2d/sota_results/
    git commit -m "sota: OrganAMNIST - AUC: $AUC (BEATS ResNet-50: 0.997), ACC: $ACC%"
    git push origin master
fi
```

---

### 5. ChestMNIST (MEDIO - Multi-label)
```bash
python3 benchmarks/medmnist_2d/sota_benchmark.py \
    --dataset chestmnist \
    --n_trials 30 \
    --final_epochs 75
```

**Duración**: ~3-4 horas  
**Target**: AUC >0.770, ACC >95%  
**Dificultad**: ⭐⭐ Medio (14 clases, multi-label)

**Auto-commit**:
```bash
RESULT=$(python3 -c "import json; r=json.load(open('benchmarks/medmnist_2d/sota_results/ZenithNet2D/chestmnist/results.json')); print(f\"{r['best_auc']:.4f} {r['best_accuracy']:.2f}\")")
AUC=$(echo $RESULT | cut -d' ' -f1)
ACC=$(echo $RESULT | cut -d' ' -f2)

if (( $(echo "$AUC > 0.770" | bc -l) )); then
    git add benchmarks/medmnist_2d/sota_results/
    git commit -m "sota: ChestMNIST - AUC: $AUC (BEATS ResNet-50: 0.769), ACC: $ACC%"
    git push origin master
fi
```

---

### 6. OrganCMNIST (MEDIO)
```bash
python3 benchmarks/medmnist_2d/sota_benchmark.py \
    --dataset organcmnist \
    --n_trials 30 \
    --final_epochs 75
```

**Duración**: ~3-4 horas  
**Target**: AUC >0.992, ACC >91%  
**Dificultad**: ⭐⭐ Medio (11 clases, CT scans)

---

### 7. OrganSMNIST (MEDIO)
```bash
python3 benchmarks/medmnist_2d/sota_benchmark.py \
    --dataset organsmnist \
    --n_trials 30 \
    --final_epochs 75
```

**Duración**: ~3-4 horas  
**Target**: AUC >0.972, ACC >79%  
**Dificultad**: ⭐⭐ Medio (11 clases, CT scans)

---

### 8. OCTMNIST (MEDIO)
```bash
python3 benchmarks/medmnist_2d/sota_benchmark.py \
    --dataset octmnist \
    --n_trials 30 \
    --final_epochs 75
```

**Duración**: ~3-4 horas  
**Target**: AUC >0.955, ACC >77%  
**Dificultad**: ⭐⭐ Medio (4 clases, OCT scans)

---

### 9. DermaMNIST (DIFÍCIL)
```bash
python3 benchmarks/medmnist_2d/sota_benchmark.py \
    --dataset dermamnist \
    --n_trials 50 \
    --final_epochs 100
```

**Duración**: ~5-6 horas  
**Target**: AUC >0.915, ACC >74%  
**Dificultad**: ⭐⭐⭐ Difícil (7 clases, skin lesions)

---

### 10. TissueMNIST (DIFÍCIL)
```bash
python3 benchmarks/medmnist_2d/sota_benchmark.py \
    --dataset tissuemnist \
    --n_trials 50 \
    --final_epochs 100
```

**Duración**: ~5-6 horas  
**Target**: AUC >0.932, ACC >69%  
**Dificultad**: ⭐⭐⭐ Difícil (8 clases, kidney tissue)

---

### 11. BreastMNIST (DIFÍCIL)
```bash
python3 benchmarks/medmnist_2d/sota_benchmark.py \
    --dataset breastmnist \
    --n_trials 50 \
    --final_epochs 100
```

**Duración**: ~5-6 horas  
**Target**: AUC >0.860, ACC >82%  
**Dificultad**: ⭐⭐⭐ Difícil (2 clases, breast ultrasound)

---

### 12. RetinaMNIST (MUY DIFÍCIL)
```bash
python3 benchmarks/medmnist_2d/sota_benchmark.py \
    --dataset retinamnist \
    --n_trials 100 \
    --final_epochs 150
```

**Duración**: ~8-10 horas  
**Target**: AUC >0.730, ACC >53%  
**Dificultad**: ⭐⭐⭐⭐ Muy Difícil (5 clases, fundus images)

---

## 🤖 SCRIPT DE AUTO-COMMIT AUTOMÁTICO

Crear `benchmarks/medmnist_2d/run_all_with_autocommit.sh`:

```bash
#!/bin/bash
# Ejecuta todos los benchmarks con auto-commit

DATASETS=(
    "pathmnist:20:50:0.990"
    "bloodmnist:20:50:0.997"
    "pneumoniamnist:20:50:0.948"
    "organamnist:20:50:0.997"
    "chestmnist:30:75:0.769"
    "organcmnist:30:75:0.992"
    "organsmnist:30:75:0.972"
    "octmnist:30:75:0.952"
    "dermamnist:50:100:0.913"
    "tissuemnist:50:100:0.931"
    "breastmnist:50:100:0.857"
    "retinamnist:100:150:0.726"
)

for entry in "${DATASETS[@]}"; do
    IFS=':' read -r dataset trials epochs baseline <<< "$entry"
    
    echo "========================================="
    echo "Running: $dataset"
    echo "Trials: $trials, Epochs: $epochs"
    echo "========================================="
    
    # Ejecutar benchmark
    python3 benchmarks/medmnist_2d/sota_benchmark.py \
        --dataset $dataset \
        --n_trials $trials \
        --final_epochs $epochs
    
    # Extraer resultados
    RESULT=$(python3 -c "import json; r=json.load(open('benchmarks/medmnist_2d/sota_results/ZenithNet2D/$dataset/results.json')); print(f\"{r['best_auc']:.4f} {r['best_accuracy']:.2f}\")")
    AUC=$(echo $RESULT | cut -d' ' -f1)
    ACC=$(echo $RESULT | cut -d' ' -f2)
    
    echo "Results: AUC=$AUC, ACC=$ACC%"
    
    # Auto-commit si supera SOTA
    if (( $(echo "$AUC > $baseline" | bc -l) )); then
        echo "🎉 SOTA ACHIEVED!"
        git add benchmarks/medmnist_2d/sota_results/
        git commit -m "sota: $dataset - AUC: $AUC (BEATS ResNet-50: $baseline), ACC: $ACC%"
        git push origin master
        echo "✅ Committed and pushed"
    else
        echo "⚠️ Did not beat SOTA (AUC: $AUC vs $baseline)"
        git add benchmarks/medmnist_2d/sota_results/
        git commit -m "benchmark: $dataset - AUC: $AUC, ACC: $ACC%"
        git push origin master
        echo "✅ Committed results anyway"
    fi
    
    echo ""
done

echo "========================================="
echo "ALL BENCHMARKS COMPLETED!"
echo "========================================="
```

**Uso**:
```bash
chmod +x benchmarks/medmnist_2d/run_all_benchmarks.sh
./benchmarks/medmnist_2d/run_all_benchmarks.sh
```

---

## 📊 TRACKING DE PROGRESO

Crear `benchmarks/medmnist_2d/PROGRESS.md` y actualizar después de cada benchmark:

```markdown
# MedMNIST2D Progress

| # | Dataset | Status | Best AUC | Best ACC | Target AUC | Beats SOTA? | Date |
|---|---------|--------|----------|----------|------------|-------------|------|
| 1 | PathMNIST | ✅ Done | 0.9937 | 91.5% | 0.990 | ✅ YES | 2026-01-28 |
| 2 | BloodMNIST | 🔄 Running | - | - | 0.997 | - | - |
| 3 | PneumoniaMNIST | ⏳ Pending | - | - | 0.948 | - | - |
| 4 | OrganAMNIST | ⏳ Pending | - | - | 0.997 | - | - |
| 5 | ChestMNIST | ⏳ Pending | - | - | 0.769 | - | - |
| 6 | OrganCMNIST | ⏳ Pending | - | - | 0.992 | - | - |
| 7 | OrganSMNIST | ⏳ Pending | - | - | 0.972 | - | - |
| 8 | OCTMNIST | ⏳ Pending | - | - | 0.952 | - | - |
| 9 | DermaMNIST | ⏳ Pending | - | - | 0.913 | - | - |
| 10 | TissueMNIST | ⏳ Pending | - | - | 0.931 | - | - |
| 11 | BreastMNIST | ⏳ Pending | - | - | 0.857 | - | - |
| 12 | RetinaMNIST | ⏳ Pending | - | - | 0.726 | - | - |

**Total**: 1/12 completed, 1/12 beat SOTA
```

---

## 🎯 CRITERIOS DE ÉXITO

- 🏆 **Excelente**: 10-12 datasets beat SOTA
- ✅ **Bueno**: 7-9 datasets beat SOTA
- ⚠️ **Aceptable**: 4-6 datasets beat SOTA
- ❌ **Insuficiente**: <4 datasets beat SOTA

---

## 📞 Soporte

**Autor**: Luis Agreda  
**Email**: luisagreda.ai@gmail.com

---

**Desarrollado con 🏆 por Luis Agreda**  
**Copyright © 2026**
