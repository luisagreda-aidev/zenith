#!/bin/bash
# 🤖 AUTO-COMMIT SCRIPT FOR SOTA ACHIEVEMENTS
# Automatically commits and pushes when SOTA is achieved

DATASET=$1
TRIALS=$2
EPOCHS=$3
BASELINE_AUC=$4

if [ -z "$DATASET" ] || [ -z "$TRIALS" ] || [ -z "$EPOCHS" ] || [ -z "$BASELINE_AUC" ]; then
    echo "Usage: $0 <dataset> <trials> <epochs> <baseline_auc>"
    echo "Example: $0 pathmnist 20 50 0.990"
    exit 1
fi

echo "========================================="
echo "🏆 ZENITH SOTA BENCHMARK"
echo "========================================="
echo "Dataset: $DATASET"
echo "Trials: $TRIALS"
echo "Epochs: $EPOCHS"
echo "Baseline AUC: $BASELINE_AUC"
echo "========================================="

# Ejecutar benchmark
python3 benchmarks/medmnist_2d/sota_benchmark.py \
    --dataset $DATASET \
    --n_trials $TRIALS \
    --final_epochs $EPOCHS

# Verificar si el benchmark fue exitoso
if [ $? -ne 0 ]; then
    echo "❌ Benchmark failed!"
    exit 1
fi

# Extraer resultados
RESULT_FILE="benchmarks/medmnist_2d/sota_results/ZenithNet2D/$DATASET/results.json"

if [ ! -f "$RESULT_FILE" ]; then
    echo "❌ Results file not found: $RESULT_FILE"
    exit 1
fi

RESULT=$(python3 -c "import json; r=json.load(open('$RESULT_FILE')); print(f\"{r['best_auc']:.4f} {r['best_accuracy']:.2f}\")")
AUC=$(echo $RESULT | cut -d' ' -f1)
ACC=$(echo $RESULT | cut -d' ' -f2)

echo ""
echo "========================================="
echo "📊 RESULTS"
echo "========================================="
echo "AUC: $AUC"
echo "ACC: $ACC%"
echo "Baseline: $BASELINE_AUC"
echo "========================================="

# Comparar con baseline
if (( $(echo "$AUC > $BASELINE_AUC" | bc -l) )); then
    echo ""
    echo "🎉🎉🎉 SOTA ACHIEVED! 🎉🎉🎉"
    echo "AUC $AUC > Baseline $BASELINE_AUC"
    echo ""
    
    # Commit y push
    git add benchmarks/medmnist_2d/sota_results/
    git commit -m "sota: $DATASET - AUC: $AUC (BEATS ResNet-50: $BASELINE_AUC), ACC: $ACC%

Zenith achieves new State-of-the-Art on $DATASET dataset!

Results:
- AUC: $AUC (baseline: $BASELINE_AUC) ✅
- Accuracy: $ACC%
- Trials: $TRIALS
- Epochs: $EPOCHS

Model saved: benchmarks/medmnist_2d/sota_results/ZenithNet2D/$DATASET/best_model.pt"
    
    git push origin master
    
    echo "✅ Committed and pushed to GitHub"
    echo ""
    echo "🏆 SOTA achievement recorded!"
    
else
    echo ""
    echo "⚠️ Did not beat SOTA"
    echo "AUC $AUC <= Baseline $BASELINE_AUC"
    echo "Difference: $(echo "$AUC - $BASELINE_AUC" | bc -l)"
    echo ""
    
    # Commit resultados de todas formas
    git add benchmarks/medmnist_2d/sota_results/
    git commit -m "benchmark: $DATASET - AUC: $AUC, ACC: $ACC%

Benchmark completed on $DATASET dataset.

Results:
- AUC: $AUC (baseline: $BASELINE_AUC)
- Accuracy: $ACC%
- Trials: $TRIALS
- Epochs: $EPOCHS

Model saved: benchmarks/medmnist_2d/sota_results/ZenithNet2D/$DATASET/best_model.pt"
    
    git push origin master
    
    echo "✅ Results committed anyway"
    echo ""
    echo "💡 Tip: Try increasing --n_trials or --final_epochs"
fi

echo ""
echo "========================================="
echo "✅ DONE"
echo "========================================="
