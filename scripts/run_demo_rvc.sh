#!/usr/bin/env bash
# Run BridgeDepth demo with rvc_pretrain (recommended model)
set -e

# Activate conda environment
source ~/miniconda3/etc/profile.d/conda.sh
conda activate Bridge

# Get project directory
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
PROJECT_DIR="$( cd "$SCRIPT_DIR/.." && pwd )"
cd "$PROJECT_DIR"

echo "========================================"
echo "BridgeDepth Demo with RVC Pretrain"
echo "Model: rvc_pretrain (Recommended for IR Structured Light)"
echo "Date: $(date)"
echo "========================================"

# Check if model exists
if [ ! -f "checkpoints/rvc_pretrain.pth" ]; then
    echo "❌ Error: rvc_pretrain.pth not found in checkpoints/"
    echo "Please run the inference first:"
    echo "./scripts/run_all_9_models_fast.sh"
    exit 1
fi

# Check if input images exist
if [ ! -f "data/left/left1.png" ] || [ ! -f "data/right/right1.png" ]; then
    echo "❌ Error: Input images not found"
    echo "Please run preprocessing first:"
    echo "python3 scripts/prepare_ir_pairs.py --src_dir 20251103_ret --dst_left data/left --dst_right data/right"
    exit 1
fi

echo "✅ Model and data ready"
echo "Starting demo visualization..."

# Run demo (will show a window with disparity visualization)
python3 demo.py \
    --checkpoint_path checkpoints/rvc_pretrain.pth \
    --left_file data/left/left1.png \
    --right_file data/right/right1.png \
    --intrinsic_file K_d455.txt \
    --out_dir demo_output/rvc_pretrain

echo "========================================"
echo "Demo completed!"
echo "Note: Demo shows disparity visualization (colored map)"
echo "For 3D point cloud, use:"
echo "python3 tools/disp_to_depth_and_ply.py --k_txt K_d455.txt --disp outputs/rvc_pretrain/left1_disp.npy --rgb data/left/left1.png --out_ply outputs/rvc_pretrain/left1_cloud.ply"
echo "========================================"