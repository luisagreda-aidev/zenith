#!/usr/bin/env bash
set -euo pipefail

# 🤖 AUTO-COMMIT SCRIPT FOR SOTA ACHIEVEMENTS
# Runs sota_benchmark.py, evaluates held-out TEST AUC without requiring `bc`,
# and commits only lightweight JSON results (never binary .pt checkpoints).

if [ "$#" -lt 4 ]; then
    echo "Usage: $0 <dataset> <trials> <epochs> <baseline_auc> [--push]"
    echo "Example: $0 pathmnist 20 50 0.990"
    exit 1
fi

DATASET="$1"
TRIALS="$2"
EPOCHS="$3"
BASELINE_AUC="$4"
DO_PUSH="${5:-}"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

PYTHON_BIN="${PYTHON_BIN:-python3}"
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
    PYTHON_BIN="python"
fi

echo "========================================="
echo "🏆 ZENITH SOTA BENCHMARK"
echo "========================================="
echo "Dataset:      $DATASET"
echo "Trials:       $TRIALS"
echo "Epochs:       $EPOCHS"
echo "Baseline AUC: $BASELINE_AUC"
echo "========================================="

"$PYTHON_BIN" benchmarks/medmnist_2d/sota_benchmark.py \
    --dataset "$DATASET" \
    --n_trials "$TRIALS" \
    --final_epochs "$EPOCHS"

RESULT_FILE="benchmarks/medmnist_2d/sota_results/ZenithNet2D/$DATASET/results.json"

if [ ! -f "$RESULT_FILE" ]; then
    echo "❌ Results file not found: $RESULT_FILE"
    exit 1
fi

read -r TEST_AUC TEST_ACC BEATS_SOTA DELTA < <(
    "$PYTHON_BIN" - "$RESULT_FILE" "$BASELINE_AUC" <<'PYEOF'
import json, sys
with open(sys.argv[1], encoding="utf-8") as f:
    r = json.load(f)
baseline = float(sys.argv[2])
auc = float(r.get("test_auc", r.get("best_auc", 0.0)))
acc = float(r.get("test_accuracy", r.get("best_accuracy", 0.0)))
beats = "1" if auc > baseline else "0"
print(f"{auc:.4f} {acc:.2f} {beats} {auc - baseline:+.4f}")
PYEOF
)

echo ""
echo "========================================="
echo "📊 HELD-OUT TEST RESULTS"
echo "========================================="
echo "Test AUC: $TEST_AUC (Baseline: $BASELINE_AUC, Delta: $DELTA)"
echo "Test ACC: $TEST_ACC%"
echo "========================================="

BRANCH="$(git rev-parse --abbrev-ref HEAD)"
git add "$RESULT_FILE"

if [ "$BEATS_SOTA" = "1" ]; then
    echo "🎉 SOTA ACHIEVED on $DATASET (Test AUC $TEST_AUC > $BASELINE_AUC)"
    git commit -m "sota: $DATASET - Test AUC: $TEST_AUC (beats $BASELINE_AUC), Test ACC: $TEST_ACC%" || true
else
    echo "⚠️ Did not beat SOTA (Test AUC $TEST_AUC <= $BASELINE_AUC)"
    git commit -m "benchmark: $DATASET - Test AUC: $TEST_AUC, Test ACC: $TEST_ACC%" || true
fi

if [ "$DO_PUSH" = "--push" ]; then
    git push origin "$BRANCH"
    echo "✅ Pushed to origin/$BRANCH"
fi
