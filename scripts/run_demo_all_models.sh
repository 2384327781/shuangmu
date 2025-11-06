#!/usr/bin/env bash
# Run BridgeDepth demo for all 9 models sequentially
set -e

# Activate conda environment
source ~/miniconda3/etc/profile.d/conda.sh
conda activate Bridge

# Get project directory
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
PROJECT_DIR="$( cd "$SCRIPT_DIR/.." && pwd )"
cd "$PROJECT_DIR"

echo "========================================"
echo "BridgeDepth Demo for All 9 Models"
echo "Strategy: Sequential demo with 5s interval"
echo "Date: $(date)"
echo "========================================"

# Define all models
declare -a MODELS=("sf" "l_sf" "kitti" "eth3d_pretrain" "eth3d" "middlebury_pretrain" "middlebury" "rvc_pretrain" "rvc")
declare -A MODEL_NAMES=(
    ["sf"]="Scene Flow BasicEncoder"
    ["l_sf"]="Scene Flow ConvNext-Tiny"
    ["kitti"]="KITTI Fine-tuned"
    ["eth3d_pretrain"]="ETH3D Pretrain"
    ["eth3d"]="ETH3D Fine-tuned"
    ["middlebury_pretrain"]="Middlebury Pretrain"
    ["middlebury"]="Middlebury Fine-tuned"
    ["rvc_pretrain"]="RVC Pretrain ⭐ Recommended"
    ["rvc"]="RVC Fine-tuned"
)

# Check if models are ready
echo "Checking model availability..."
for model in "${MODELS[@]}"; do
    if [ -f "checkpoints/${model}.pth" ]; then
        echo "✅ ${model}.pth ready"
    else
        echo "❌ ${model}.pth not found, skipping..."
    fi
done

echo -e "\nStarting demos..."
echo "Note: Each demo will show a window for 3 seconds"
echo "Press Ctrl+C to stop\n"

# Run demo for each available model
for model in "${MODELS[@]}"; do
    if [ -f "checkpoints/${model}.pth" ]; then
        echo "========================================"
        echo "[${MODEL_NAMES[$model]}] - $model.pth"
        echo "Start: $(date +%H:%M:%S)"
        echo "========================================"

        # Run demo with timeout to auto-close visualization window
        # Need enough time for model loading (2-3s) + inference (1-2s) + saving (1s) + visualization attempt (3s)
        timeout 15s python3 demo.py \
            --checkpoint_path "checkpoints/${model}.pth" \
            --left_file data/left/left1.png \
            --right_file data/right/right1.png \
            --intrinsic_file K_d455.txt \
            --out_dir "demo_output/${model}" \
            2>/dev/null || true

        echo "✓ Completed"
        echo "End: $(date +%H:%M:%S)"
        echo ""

        # Small interval between demos
        sleep 1
    fi
done

echo "========================================"
echo "All demos completed!"
echo ""
echo "For detailed results and point clouds:"
echo "1. Check outputs/ directories for disparity maps"
echo "2. Run point cloud generation:"
echo "   python3 tools/disp_to_depth_and_ply.py --k_txt K_d455.txt --disp outputs/rvc_pretrain/left1_disp.npy --rgb data/left/left1.png --out_ply outputs/rvc_pretrain/left1_cloud.ply"
echo "3. Open .ply files in VSCode with PLY Visualizer extension"
echo "========================================"