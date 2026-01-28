#!/bin/bash
# 🚀 RUN ALL MEDMNIST2D BENCHMARKS WITH AUTO-COMMIT
# Executes all 12 datasets in recommended order with automatic SOTA detection

echo "========================================="
echo "🏆 ZENITH MEDMNIST2D COMPLETE BENCHMARK"
echo "========================================="
echo "This will run benchmarks on all 12 datasets"
echo "Estimated total time: 40-60 hours"
echo "========================================="
echo ""

# Make auto_commit_sota.sh executable
chmod +x benchmarks/medmnist_2d/auto_commit_sota.sh

# Define datasets with their configurations
# Format: dataset:trials:epochs:baseline_auc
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

TOTAL=${#DATASETS[@]}
CURRENT=0
SOTA_COUNT=0

START_TIME=$(date +%s)

for entry in "${DATASETS[@]}"; do
    IFS=':' read -r dataset trials epochs baseline <<< "$entry"
    
    CURRENT=$((CURRENT + 1))
    
    echo ""
    echo "========================================="
    echo "[$CURRENT/$TOTAL] $dataset"
    echo "========================================="
    echo "Trials: $trials"
    echo "Epochs: $epochs"
    echo "Baseline AUC: $baseline"
    echo "========================================="
    
    # Run benchmark with auto-commit
    ./benchmarks/medmnist_2d/auto_commit_sota.sh $dataset $trials $epochs $baseline
    
    # Check if SOTA was achieved
    RESULT_FILE="benchmarks/medmnist_2d/sota_results/ZenithNet2D/$dataset/results.json"
    if [ -f "$RESULT_FILE" ]; then
        AUC=$(python3 -c "import json; r=json.load(open('$RESULT_FILE')); print(f\"{r['best_auc']:.4f}\")")
        if (( $(echo "$AUC > $baseline" | bc -l) )); then
            SOTA_COUNT=$((SOTA_COUNT + 1))
            echo "✅ SOTA achieved on $dataset!"
        fi
    fi
    
    echo ""
    echo "Progress: $CURRENT/$TOTAL datasets completed"
    echo "SOTAs achieved: $SOTA_COUNT"
    echo ""
    
    # Small delay between datasets
    sleep 5
done

END_TIME=$(date +%s)
DURATION=$((END_TIME - START_TIME))
HOURS=$((DURATION / 3600))
MINUTES=$(((DURATION % 3600) / 60))

echo ""
echo "========================================="
echo "🎉 ALL BENCHMARKS COMPLETED!"
echo "========================================="
echo "Total datasets: $TOTAL"
echo "SOTAs achieved: $SOTA_COUNT"
echo "Success rate: $(echo "scale=1; $SOTA_COUNT * 100 / $TOTAL" | bc)%"
echo "Total time: ${HOURS}h ${MINUTES}m"
echo "========================================="

# Generate summary
python3 -c "
import json
import os
from datetime import datetime

results = {}
base_dir = 'benchmarks/medmnist_2d/sota_results/ZenithNet2D'

baselines = {
    'pathmnist': 0.990,
    'bloodmnist': 0.997,
    'pneumoniamnist': 0.948,
    'organamnist': 0.997,
    'chestmnist': 0.769,
    'organcmnist': 0.992,
    'organsmnist': 0.972,
    'octmnist': 0.952,
    'dermamnist': 0.913,
    'tissuemnist': 0.931,
    'breastmnist': 0.857,
    'retinamnist': 0.726
}

for dataset in os.listdir(base_dir):
    result_file = f'{base_dir}/{dataset}/results.json'
    if os.path.exists(result_file):
        with open(result_file) as f:
            r = json.load(f)
            results[dataset] = {
                'auc': r['best_auc'],
                'acc': r['best_accuracy'],
                'baseline': baselines.get(dataset, 0),
                'beats_sota': r['best_auc'] > baselines.get(dataset, 0)
            }

# Save summary
with open('benchmarks/medmnist_2d/ALL_RESULTS.json', 'w') as f:
    json.dump({
        'timestamp': datetime.now().isoformat(),
        'total_datasets': len(results),
        'sotas_achieved': sum(1 for r in results.values() if r['beats_sota']),
        'results': results
    }, f, indent=2)

print('✅ Summary saved to ALL_RESULTS.json')

# Print table
print()
print('| Dataset | Zenith AUC | Zenith ACC | Baseline | Beats SOTA? |')
print('|---------|------------|------------|----------|-------------|')
for dataset, r in sorted(results.items()):
    status = '✅ YES' if r['beats_sota'] else '❌ NO'
    print(f\"| {dataset:15} | {r['auc']:.4f} | {r['acc']:6.2f}% | {r['baseline']:.3f} | {status} |\")
"

# Final commit with summary
git add benchmarks/medmnist_2d/ALL_RESULTS.json
git commit -m "results: Complete MedMNIST2D benchmark - $SOTA_COUNT/$TOTAL datasets beat SOTA

Summary:
- Total datasets: $TOTAL
- SOTAs achieved: $SOTA_COUNT
- Success rate: $(echo "scale=1; $SOTA_COUNT * 100 / $TOTAL" | bc)%
- Total time: ${HOURS}h ${MINUTES}m

All results saved in benchmarks/medmnist_2d/ALL_RESULTS.json"

git push origin master

echo ""
echo "✅ Final summary committed and pushed"
echo ""
echo "🏆 ZENITH MEDMNIST2D BENCHMARK COMPLETE!"
