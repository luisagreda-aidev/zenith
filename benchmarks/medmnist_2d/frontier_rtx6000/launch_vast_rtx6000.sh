#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Zenith Frontier v3 — Vast.ai 1x RTX 6000 Ada (48GB) / RTX PRO 6000 (96GB)
# Parallel Launcher with NVIDIA CUDA MPS + VRAM-Resident Datasets + Optuna
# ==============================================================================
# Usage:
#   ./benchmarks/medmnist_2d/frontier_rtx6000/launch_vast_rtx6000.sh [tier] [max_parallel] [epochs] [n_trials]
# Example (saturate RTX 6000 across all 12 MedMNIST2D datasets concurrently):
#   ./benchmarks/medmnist_2d/frontier_rtx6000/launch_vast_rtx6000.sh micro 12 100 30

TIER="${1:-micro}"           # nano (<=50K), micro (<=150K), tiny (<=300K)
MAX_PARALLEL="${2:-12}"      # 8-12 workers on 48GB RTX 6000 Ada, up to 16 on 96GB
EPOCHS="${3:-100}"
N_TRIALS="${4:-25}"
OUTPUT_DIR="${OUTPUT_DIR:-benchmarks/medmnist_2d/frontier_results}"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$REPO_ROOT"

PYTHON_BIN="${PYTHON_BIN:-python3}"
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
    PYTHON_BIN="python"
fi

# Prevent OpenMP thread oversubscription across 12 parallel GPU processes
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

echo "================================================================="
echo "🚀 ZENITH FRONTIER v4 — RTX 6000 PARALLEL ENGINE + LIVE STREAM"
echo "   Tier: $TIER | Max Parallel Workers: $MAX_PARALLEL | Epochs: $EPOCHS | Trials: $N_TRIALS"
echo "================================================================="

# 0. Start Real-Time SSE Streaming Telemetry Dashboard on port 10100 (default)
DASH_PORT="${DASH_PORT:-10100}"
mkdir -p "$OUTPUT_DIR/logs"
if ! pgrep -f "live_dashboard.py" >/dev/null 2>&1; then
    nohup "$PYTHON_BIN" -u benchmarks/medmnist_2d/frontier_rtx6000/live_dashboard.py \
        --results_dir "$OUTPUT_DIR" --tier "$TIER" --port "$DASH_PORT" \
        > "$OUTPUT_DIR/logs/dashboard.log" 2>&1 &
    echo "📡 Live Telemetry Dashboard running on port $DASH_PORT"
fi

# 1. Start NVIDIA CUDA MPS daemon if available (critical to overlap tiny 28x28 kernels)
if command -v nvidia-cuda-mps-control >/dev/null 2>&1; then
    if nvidia-cuda-mps-control -d 2>/dev/null; then
        echo "✅ NVIDIA CUDA MPS enabled (concurrent multi-process SM execution active)"
    else
        echo "ℹ️  CUDA MPS already active or restricted by container; continuing normally"
    fi
fi

# 2. Pre-download all 12 MedMNIST2D datasets ONCE sequentially to avoid file races
DATASETS=(
    pathmnist bloodmnist pneumoniamnist organamnist
    chestmnist organcmnist organsmnist octmnist
    dermamnist tissuemnist breastmnist retinamnist
)

echo "📥 Pre-downloading MedMNIST2D datasets..."
"$PYTHON_BIN" - "${DATASETS[@]}" <<'PYEOF'
import sys, medmnist
from medmnist import INFO
for ds in sys.argv[1:]:
    cls = getattr(medmnist, INFO[ds]["python_class"])
    for sp in ("train", "val", "test"):
        cls(split=sp, download=True)
    print(f"  ✓ {ds} ready")
PYEOF

# 3. Launch all 12 datasets in parallel (bounded by MAX_PARALLEL semaphore)
mkdir -p "$OUTPUT_DIR/logs"
PIDS=()
RUNNING=0

for ds in "${DATASETS[@]}"; do
    echo "🔥 Launching Frontier v4 worker for $ds (tier=$TIER)..."
    "$PYTHON_BIN" -u benchmarks/medmnist_2d/frontier_rtx6000/optuna_parallel.py \
        --mode all \
        --dataset "$ds" \
        --tier "$TIER" \
        --generations "${GENERATIONS:-4}" \
        --offspring "${OFFSPRING:-5}" \
        --inner_epochs "${INNER_EPOCHS:-18}" \
        --n_trials "$N_TRIALS" \
        --epochs "$EPOCHS" \
        --seeds 42 43 44 \
        --output_dir "$OUTPUT_DIR" \
        > "$OUTPUT_DIR/logs/${ds}_${TIER}.log" 2>&1 &

    PIDS+=($!)
    RUNNING=$((RUNNING + 1))

    if [ "$RUNNING" -ge "$MAX_PARALLEL" ]; then
        wait -n || true
        RUNNING=$((RUNNING - 1))
    fi
done

# Wait for all workers
FAILED=0
for pid in "${PIDS[@]}"; do
    if ! wait "$pid"; then
        FAILED=$((FAILED + 1))
    fi
done

echo "📊 Aggregating Frontier v3 Leaderboard (failed workers: $FAILED)..."

"$PYTHON_BIN" - "$OUTPUT_DIR" "$TIER" <<'PYEOF'
import json, os, sys
from datetime import datetime

out_dir = sys.argv[1]
tier = sys.argv[2]
rows = []

for ds in sorted(os.listdir(out_dir)):
    ablation_file = os.path.join(out_dir, ds, f"ablation_{ds}_{tier}.json")
    if os.path.isfile(ablation_file):
        with open(ablation_file, encoding="utf-8") as f:
            r = json.load(f)
        rows.append(r)

summary = {
    "timestamp": datetime.now().isoformat(),
    "tier": tier,
    "datasets_evaluated": len(rows),
    "beats_resnet50_count": sum(1 for r in rows if r.get("beats_official_resnet50")),
    "beats_matched_baselines_count": sum(1 for r in rows if r.get("beats_all_matched_baselines")),
    "results": rows,
}

out_json = os.path.join(out_dir, f"FRONTIER_LEADERBOARD_{tier}.json")
with open(out_json, "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)

print("\n| Dataset | Family | Params | vs R50 Size | Frontier Test TTA AUC | Best Matched Baseline | Official R50 AUC | Beats R50? |")
print("|---------|--------|--------|-------------|----------------------|-----------------------|------------------|------------|")
for r in rows:
    fr = r["frontier"]
    best_base = max((b["test_tta_auc_mean"] for b in r["baselines"].values()), default=0.0)
    r50 = (r.get("official_resnet50") or {}).get("auc", 0.0)
    flag = "✅ YES" if r.get("beats_official_resnet50") else "❌ NO"
    print(
        f"| {r['dataset']:14s} | {r['champion_family']:11s} | {fr['num_params']:>7,} | "
        f"{fr['compression_vs_resnet50']:>6.1f}x | {fr['test_tta_auc_mean']:.4f} ± {fr['test_tta_auc_std']:.4f} | "
        f"{best_base:.4f} | {r50:.3f} | {flag} |"
    )
PYEOF

echo "✅ Done! Leaderboard saved in $OUTPUT_DIR/FRONTIER_LEADERBOARD_${TIER}.json"
