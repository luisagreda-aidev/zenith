#!/usr/bin/env bash
set -uo pipefail

# 🚀 RUN ALL MEDMNIST2D BENCHMARKS
# Executes all 12 datasets without requiring `bc`, tracks failures cleanly,
# and generates ALL_RESULTS.json using held-out TEST metrics.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

PYTHON_BIN="${PYTHON_BIN:-python3}"
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
    PYTHON_BIN="python"
fi

PUSH_FLAG="${1:-}"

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

TOTAL="${#DATASETS[@]}"
CURRENT=0
FAILED=0
START_TIME="$(date +%s)"

chmod +x benchmarks/medmnist_2d/auto_commit_sota.sh

for entry in "${DATASETS[@]}"; do
    IFS=':' read -r dataset trials epochs baseline <<< "$entry"
    CURRENT=$((CURRENT + 1))

    echo ""
    echo "========================================="
    echo "[$CURRENT/$TOTAL] $dataset (trials=$trials, epochs=$epochs, baseline=$baseline)"
    echo "========================================="

    if ! ./benchmarks/medmnist_2d/auto_commit_sota.sh "$dataset" "$trials" "$epochs" "$baseline" "$PUSH_FLAG"; then
        echo "❌ Benchmark failed for $dataset — continuing to next dataset"
        FAILED=$((FAILED + 1))
    fi

    sleep 2
done

END_TIME="$(date +%s)"
DURATION=$((END_TIME - START_TIME))

"$PYTHON_BIN" - "$DURATION" "$FAILED" <<'PYEOF'
import json, os, sys
from datetime import datetime

duration = int(sys.argv[1])
failed = int(sys.argv[2])
base_dir = "benchmarks/medmnist_2d/sota_results/ZenithNet2D"
baselines = {
    "pathmnist": 0.990,
    "bloodmnist": 0.997,
    "pneumoniamnist": 0.948,
    "organamnist": 0.997,
    "chestmnist": 0.769,
    "organcmnist": 0.992,
    "organsmnist": 0.972,
    "octmnist": 0.952,
    "dermamnist": 0.913,
    "tissuemnist": 0.931,
    "breastmnist": 0.857,
    "retinamnist": 0.726,
}

results = {}
if os.path.isdir(base_dir):
    for dataset in sorted(os.listdir(base_dir)):
        result_file = os.path.join(base_dir, dataset, "results.json")
        if os.path.exists(result_file):
            with open(result_file, encoding="utf-8") as f:
                r = json.load(f)
            auc = float(r.get("test_auc", r.get("best_auc", 0.0)))
            acc = float(r.get("test_accuracy", r.get("best_accuracy", 0.0)))
            base = baselines.get(dataset, 0.0)
            results[dataset] = {
                "test_auc": auc,
                "test_acc": acc,
                "baseline": base,
                "beats_sota": auc > base,
            }

summary = {
    "timestamp": datetime.now().isoformat(),
    "duration_seconds": duration,
    "failed_runs": failed,
    "total_datasets": len(results),
    "sotas_achieved": sum(1 for r in results.values() if r["beats_sota"]),
    "results": results,
}

with open("benchmarks/medmnist_2d/ALL_RESULTS.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)

print("\n| Dataset | Test AUC | Test ACC | Baseline | Beats SOTA? |")
print("|---------|----------|----------|----------|-------------|")
for ds, r in results.items():
    status = "✅ YES" if r["beats_sota"] else "❌ NO"
    print(f"| {ds:15} | {r['test_auc']:.4f}   | {r['test_acc']:6.2f}%  | {r['baseline']:.3f}    | {status} |")
PYEOF

git add benchmarks/medmnist_2d/ALL_RESULTS.json
git commit -m "results: Update MedMNIST2D ALL_RESULTS.json summary" || true

if [ "$PUSH_FLAG" = "--push" ]; then
    BRANCH="$(git rev-parse --abbrev-ref HEAD)"
    git push origin "$BRANCH"
fi
