#!/usr/bin/env bash
# Run all 6 BridgeDepth models for IR structured light stereo matching
set -e

# Activate conda environment
source ~/miniconda3/etc/profile.d/conda.sh
conda activate Bridge

# Get script directory
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
PROJECT_DIR="$( cd "$SCRIPT_DIR/.." && pwd )"
cd "$PROJECT_DIR"

# Create output directories
mkdir -p outputs/{sf,l_sf,eth3d_pretrain,eth3d,middlebury_pretrain,middlebury}

# Log file
LOG_FILE="outputs/run_all_models_$(date +%Y%m%d_%H%M%S).log"
echo "Starting all 6 models inference at $(date)" | tee "$LOG_FILE"
echo "========================================" | tee -a "$LOG_FILE"

# Define models array
declare -a MODELS=("sf" "l_sf" "eth3d_pretrain" "eth3d" "middlebury_pretrain" "middlebury")
declare -A MODEL_NAMES=(
    ["sf"]="Scene Flow BasicEncoder"
    ["l_sf"]="Scene Flow ConvNext-Tiny"
    ["eth3d_pretrain"]="ETH3D Pretrain"
    ["eth3d"]="ETH3D Fine-tuned"
    ["middlebury_pretrain"]="Middlebury Pretrain"
    ["middlebury"]="Middlebury Fine-tuned"
)

# Run inference for each model
for model in "${MODELS[@]}"; do
    echo "" | tee -a "$LOG_FILE"
    echo "========================================" | tee -a "$LOG_FILE"
    echo "[$((++count))/6] Running ${MODEL_NAMES[$model]} ($model.pth)" | tee -a "$LOG_FILE"
    echo "Output directory: outputs/$model" | tee -a "$LOG_FILE"
    echo "Start time: $(date)" | tee -a "$LOG_FILE"
    echo "----------------------------------------" | tee -a "$LOG_FILE"

    start_time=$(date +%s)

    # Run inference
    python3 infer.py \
        --input data/left data/right \
        --output "outputs/$model" \
        --from-pretrained "$model" 2>&1 | tee -a "$LOG_FILE"

    end_time=$(date +%s)
    elapsed=$((end_time - start_time))

    echo "----------------------------------------" | tee -a "$LOG_FILE"
    echo "End time: $(date)" | tee -a "$LOG_FILE"
    echo "Elapsed: ${elapsed}s" | tee -a "$LOG_FILE"
    echo "✓ ${MODEL_NAMES[$model]} completed" | tee -a "$LOG_FILE"
done

echo "" | tee -a "$LOG_FILE"
echo "========================================" | tee -a "$LOG_FILE"
echo "All 6 models completed at $(date)" | tee -a "$LOG_FILE"
echo "Results saved in outputs/" | tee -a "$LOG_FILE"
echo "Log file: $LOG_FILE" | tee -a "$LOG_FILE"

# Generate summary
echo "" | tee -a "$LOG_FILE"
echo "Output summary:" | tee -a "$LOG_FILE"
for model in "${MODELS[@]}"; do
    count=$(ls -1 "outputs/$model"/*.png 2>/dev/null | wc -l)
    npy_count=$(ls -1 "outputs/$model"/*.npy 2>/dev/null | wc -l)
    echo "  $model: ${count} PNG files, ${npy_count} NPY files" | tee -a "$LOG_FILE"
done
