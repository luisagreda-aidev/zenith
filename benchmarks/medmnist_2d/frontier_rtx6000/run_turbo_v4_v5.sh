#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Zenith Frontier v4 + v5 LOOPED — Turbo RTX PRO 6000 Blackwell Campaign
# ==============================================================================
# Eliminates all 6 CUDA/Python bottlenecks (O(log L) parallel prefix scan,
# fused CUDA AdamW, fused _foreach_lerp_ EMA, zero-sync GPU augmentations,
# adaptive batch_size up to 1024-2048 & adaptive inner epochs on >60K datasets).
#
# Runs 12 concurrent CUDA MPS workers per league (Micro -> Nano -> Tiny),
# preserving any existing MAP-Elites archives (--resume) and automatically
# racing Zenith Frontier v5 (Looped Recurrent-Depth + Deep Supervision) head-to-head
# against v4, Matched Baselines, Official MedMNIST Best, and 2025 SOTA MedViTV2-L!

cd /workspace/zenith
PYTHON_BIN="${PYTHON_BIN:-/venv/main/bin/python}"
OUTPUT_DIR="${OUTPUT_DIR:-/workspace/zenith/benchmarks/medmnist_2d/frontier_results}"
mkdir -p "$OUTPUT_DIR/logs"

export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export PYTHONUNBUFFERED=1

# 1. Ensure NVIDIA CUDA MPS is active
nvidia-cuda-mps-control -d 2>/dev/null || true

# 2. Restart Real-Time SSE Dashboard with v4 + v5 LOOPED live columns (port 10100)
pkill -f "live_dashboard.py" 2>/dev/null || true
sleep 1
setsid nohup "$PYTHON_BIN" -u benchmarks/medmnist_2d/frontier_rtx6000/live_dashboard.py \
    --results_dir "$OUTPUT_DIR" --tier micro --host 0.0.0.0 --port 10100 \
    > "$OUTPUT_DIR/logs/dashboard.log" 2>&1 < /dev/null &

DATASETS=(
    breastmnist retinamnist pneumoniamnist dermamnist
    bloodmnist organcmnist organsmnist organamnist
    pathmnist octmnist chestmnist tissuemnist
)

run_league() {
    local TIER="$1"
    local EPOCHS="$2"
    echo "================================================================="
    echo "⚡ TURBO LEAGUE [$TIER] — 12 CONCURRENT BLACKWELL WORKERS (v4 + v5 LOOPED)"
    echo "================================================================="
    local PIDS=()
    for ds in "${DATASETS[@]}"; do
        echo "  🔥 Launching $ds [$TIER] (adaptive + resume + v5 Looped race)"
        "$PYTHON_BIN" -u benchmarks/medmnist_2d/frontier_rtx6000/optuna_parallel.py \
            --mode all \
            --dataset "$ds" \
            --tier "$TIER" \
            --generations 2 \
            --offspring 4 \
            --inner_epochs 16 \
            --n_trials 15 \
            --epochs "$EPOCHS" \
            --seeds 42 43 44 \
            --adaptive \
            --resume \
            --with_v5 \
            --output_dir "$OUTPUT_DIR" \
            > "$OUTPUT_DIR/logs/${ds}_${TIER}.log" 2>&1 < /dev/null &
        PIDS+=($!)
    done

    local FAILED=0
    for pid in "${PIDS[@]}"; do
        if ! wait "$pid"; then
            FAILED=$((FAILED + 1))
        fi
    done
    echo "✅ LEAGUE [$TIER] COMPLETE! (failed workers: $FAILED)"
}

# League 1: Micro (<=150K) -> League 2: Nano (<=50K) -> League 3: Tiny (<=300K)
run_league micro 75
run_league nano 75
run_league tiny 80

echo "🏆 ALL 3 ULTRA-SMALL LEAGUES (v4 + v5 LOOPED) COMPLETE ACROSS ALL 12 MEDMNIST2D DATASETS!"
