# 🏆 ZENITH SOTA BENCHMARK

## Superar State-of-the-Art en MedMNIST2D

Sistema optimizado para superar ResNet-18/50, AutoML y AutoKeras en los 12 datasets de MedMNIST2D.

---

## 🎯 Targets

| Dataset | ResNet-50 | **Zenith Target** |
|---------|-----------|-------------------|
| PathMNIST | AUC: 0.990, ACC: 91.1% | **>0.990, >91%** |
| ChestMNIST | AUC: 0.769, ACC: 94.7% | **>0.770, >95%** |
| DermaMNIST | AUC: 0.913, ACC: 73.5% | **>0.915, >74%** |
| OCTMNIST | AUC: 0.952, ACC: 76.2% | **>0.955, >77%** |
| PneumoniaMNIST | AUC: 0.948, ACC: 85.4% | **>0.950, >86%** |
| RetinaMNIST | AUC: 0.726, ACC: 52.8% | **>0.730, >53%** |

---

## 🚀 Uso

### Test Rápido
```bash
python3 benchmarks/medmnist_2d/sota_benchmark.py \
    --dataset pathmnist \
    --n_trials 10 \
    --final_epochs 30
```

### Benchmark Completo
```bash
python3 benchmarks/medmnist_2d/sota_benchmark.py \
    --dataset pathmnist \
    --n_trials 50 \
    --final_epochs 100
```

---

## 📊 Resultados

Guardados en: `benchmarks/medmnist_2d/sota_results/ZenithNet2D/{dataset}/`

- `best_model.pt` - Mejor modelo
- `results.json` - Métricas completas (ACC + AUC)

---

**Autor**: Luis Agreda  
**Copyright © 2026**
