#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# ZENITH FRONTIER v5 MULTIGRID (28 -> 64 -> 128 -> 224) + MEDFOUND-v5 ASSAULT
# Dedicated 100% NVIDIA RTX PRO 6000 Blackwell (96 GB VRAM) Campaign Launcher
# Target: Hunt MedViTV2-L (162.9M, 224x224) with <300K params (546x smaller!)
# ==============================================================================

REPO="/workspace/zenith"
DATA_ROOT="/workspace/medmnist_224"
OUT_DIR="/workspace/zenith/benchmarks/medmnist_2d/frontier_results/multigrid"
LOG_DIR="${OUT_DIR}/logs"
PY="/venv/main/bin/python"

mkdir -p "${OUT_DIR}" "${LOG_DIR}"
cd "${REPO}"

echo "========================================================================"
echo "🚀 ZENITH FRONTIER v5 MULTIGRID (28->64->128->224) BLACKWELL CAMPAIGN"
echo "========================================================================"

# 0. Wait cleanly until all 12 official MedMNIST+ 224x224 .npz files finish downloading
echo "[Phase 0] Checking MedMNIST+ 224x224 download status..."
while pgrep -f "[d]l_medmnist224.py" >/dev/null 2>&1; do
    echo "  ⏳ Waiting for parallel MedMNIST+ 224x224 download to finish ($(ls -1 ${DATA_ROOT}/*_224.npz 2>/dev/null | wc -l)/12 files)..."
    sleep 10
done
echo "  ✅ All MedMNIST+ 224x224 archives ready!"

# 1. PHASE 1: Unified 12-Dataset, 4-Resolution Medical Foundation Pretraining (100% train ONLY!)
CKPT="${OUT_DIR}/zenith_medfound_v5_backbone.pt"
if [ ! -f "${CKPT}" ]; then
    echo ""
    echo "[Phase 1] Launching ZENITH-MEDFOUND-v5 (100% MedMNIST+ train splits, 28->64->128->224)..."
    ${PY} -u benchmarks/medmnist_2d/frontier_multigrid/pretrain_medfound.py \
        --data_root "${DATA_ROOT}" \
        --output_dir "${OUT_DIR}" \
        --max_params 298000 \
        --steps_28 900 \
        --steps_64 1500 \
        --steps_128 2400 \
        --steps_224 4800 \
        --lr 0.003 \
        --temp_alpha 0.40 \
        2>&1 | tee "${LOG_DIR}/phase1_medfound.log"
else
    echo "[Phase 1] Found existing foundation checkpoint: ${CKPT}"
fi

# 2. PHASE 2: High-Resolution 224x224 Specialist Assault across ALL 12 Datasets (4 parallel workers)
# Order: Fast high-impact clinical targets first (breast, retina, pneumonia, derma, blood, organs...)
# so we see the first 224x224 victories vs MedViTV2-L (162.9M) within minutes!
DATASETS_WAVE1=("breastmnist" "retinamnist" "pneumoniamnist" "dermamnist")
DATASETS_WAVE2=("bloodmnist" "organcmnist" "organsmnist" "organamnist")
DATASETS_WAVE3=("pathmnist" "octmnist" "chestmnist" "tissuemnist")

run_wave() {
    local wave_name="$1"
    shift
    local ds_list=("$@")
    echo ""
    echo "[Phase 2 | ${wave_name}] Launching 4 parallel 224x224 specialists: ${ds_list[*]}"
    local pids=()
    for ds in "${ds_list[@]}"; do
        if [ -f "${OUT_DIR}/${ds}_report.json" ]; then
            echo "  ♻️  Skipping already completed dataset: ${ds} (${ds}_report.json exists)"
            continue
        fi
        local extra_flag=""
        if [[ "${ds}" == "breastmnist" || "${ds}" == "retinamnist" || "${ds}" == "pneumoniamnist" || "${ds}" == "dermamnist" || "${ds}" == "bloodmnist" || "${ds}" == "organamnist" ]]; then
            extra_flag="--run_convnext_baseline"
        fi
        ${PY} -u benchmarks/medmnist_2d/frontier_multigrid/finetune_assault.py \
            --dataset "${ds}" \
            --data_root "${DATA_ROOT}" \
            --foundation_ckpt "${CKPT}" \
            --output_dir "${OUT_DIR}" \
            --seeds 42 43 44 \
            ${extra_flag} \
            > "${LOG_DIR}/phase2_${ds}.log" 2>&1 &
        pids+=($!)
    done
    for pid in "${pids[@]}"; do
        wait "${pid}"
    done
    echo "✅ [Phase 2 | ${wave_name}] Completed!"
}

run_wave "Wave-1 (Clinical Small/Med)" "${DATASETS_WAVE1[@]}"
run_wave "Wave-2 (Blood + CT Organs)"  "${DATASETS_WAVE2[@]}"
run_wave "Wave-3 (Massive 80K-165K)"   "${DATASETS_WAVE3[@]}"

echo ""
echo "🏆 ALL 12 MEDMNIST+ 224x224 SPECIALIST ASSAULTS COMPLETE!"
