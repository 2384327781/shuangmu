#!/usr/bin/env bash
# Fast inference for all 9 BridgeDepth models using parallel execution
set -e

# Activate conda environment
source ~/miniconda3/etc/profile.d/conda.sh
conda activate Bridge

# Get project directory
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
PROJECT_DIR="$( cd "$SCRIPT_DIR/.." && pwd )"
cd "$PROJECT_DIR"

# Create output directories
mkdir -p outputs/{sf,l_sf,kitti,eth3d_pretrain,eth3d,middlebury_pretrain,middlebury,rvc_pretrain,rvc}

# Log file
LOG_FILE="outputs/run_all_9_models_$(date +%Y%m%d_%H%M%S).log"

echo "========================================" | tee "$LOG_FILE"
echo "Fast Inference for All 9 Models" | tee -a "$LOG_FILE"
echo "Start time: $(date)" | tee -a "$LOG_FILE"
echo "Strategy: Run 3 models in parallel (3 batches)" | tee -a "$LOG_FILE"
echo "========================================" | tee -a "$LOG_FILE"

# Function to run single model
run_model() {
    local model=$1
    local name=$2
    local start=$(date +%s)

    echo "[$(date +%H:%M:%S)] Starting $name..." | tee -a "$LOG_FILE"

    python3 infer.py \
        --input data/left data/right \
        --output "outputs/$model" \
        --from-pretrained "$model" 2>&1 | grep -v "UserWarning" > "outputs/${model}_infer.log"

    local end=$(date +%s)
    local elapsed=$((end - start))
    echo "[$(date +%H:%M:%S)] ✓ $name completed in ${elapsed}s" | tee -a "$LOG_FILE"
}

export -f run_model
export LOG_FILE

# Batch 1: Fast models (sf, eth3d_pretrain, middlebury_pretrain) - run in parallel
echo -e "\n=== Batch 1: Fast Models (3 parallel) ===" | tee -a "$LOG_FILE"
batch1_start=$(date +%s)

run_model "sf" "Scene Flow BasicEncoder" &
PID1=$!
run_model "eth3d_pretrain" "ETH3D Pretrain" &
PID2=$!
run_model "middlebury_pretrain" "Middlebury Pretrain" &
PID3=$!

wait $PID1 $PID2 $PID3
batch1_end=$(date +%s)
echo "Batch 1 total: $((batch1_end - batch1_start))s" | tee -a "$LOG_FILE"

# Batch 2: Medium models (eth3d, middlebury, kitti) - run in parallel
echo -e "\n=== Batch 2: Medium Models (3 parallel) ===" | tee -a "$LOG_FILE"
batch2_start=$(date +%s)

run_model "eth3d" "ETH3D Fine-tuned" &
PID1=$!
run_model "middlebury" "Middlebury Fine-tuned" &
PID2=$!
run_model "kitti" "KITTI Fine-tuned" &
PID3=$!

wait $PID1 $PID2 $PID3
batch2_end=$(date +%s)
echo "Batch 2 total: $((batch2_end - batch2_start))s" | tee -a "$LOG_FILE"

# Batch 3: Large models (l_sf, rvc_pretrain, rvc) - run in parallel
echo -e "\n=== Batch 3: Large Models (3 parallel) ===" | tee -a "$LOG_FILE"
batch3_start=$(date +%s)

run_model "l_sf" "Scene Flow ConvNext-Tiny" &
PID1=$!
run_model "rvc_pretrain" "RVC Pretrain (Recommended)" &
PID2=$!
run_model "rvc" "RVC Fine-tuned" &
PID3=$!

wait $PID1 $PID2 $PID3
batch3_end=$(date +%s)
echo "Batch 3 total: $((batch3_end - batch3_start))s" | tee -a "$LOG_FILE"

# Summary
total_elapsed=$((batch1_end - batch1_start + batch2_end - batch2_start + batch3_end - batch3_start))
echo -e "\n========================================" | tee -a "$LOG_FILE"
echo "All 9 models completed at $(date)" | tee -a "$LOG_FILE"
echo "Total elapsed: ${total_elapsed}s (~$((total_elapsed / 60)) minutes)" | tee -a "$LOG_FILE"
echo "========================================" | tee -a "$LOG_FILE"

# Generate output summary
echo -e "\nOutput Summary:" | tee -a "$LOG_FILE"
for model in sf l_sf kitti eth3d_pretrain eth3d middlebury_pretrain middlebury rvc_pretrain rvc; do
    png_count=$(ls -1 "outputs/$model"/*.png 2>/dev/null | wc -l)
    npy_count=$(ls -1 "outputs/$model"/*.npy 2>/dev/null | wc -l)
    echo "  $model: ${png_count} PNG, ${npy_count} NPY" | tee -a "$LOG_FILE"
done

echo -e "\nLog file: $LOG_FILE"
echo "Individual model logs: outputs/*_infer.log"
