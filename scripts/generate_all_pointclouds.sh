#!/usr/bin/env bash
# Generate point clouds for all models from disparity maps
# Don't exit on error, continue processing all models
set +e

# Get project directory
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
PROJECT_DIR="$( cd "$SCRIPT_DIR/.." && pwd )"
cd "$PROJECT_DIR"

echo "========================================"
echo "Batch Point Cloud Generation"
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
    ["rvc_pretrain"]="RVC Pretrain (Recommended)"
    ["rvc"]="RVC Fine-tuned"
)

total_generated=0
total_skipped=0

# Process each model
for model in "${MODELS[@]}"; do
    echo ""
    echo "========================================"
    echo "Processing: ${MODEL_NAMES[$model]} ($model)"
    echo "========================================"

    if [ ! -d "outputs/$model" ]; then
        echo "⚠ Directory outputs/$model not found, skipping..."
        continue
    fi

    model_count=0

    # Process each image (left1 to left5)
    for i in 1 2 3 4 5; do
        disp_file="outputs/$model/left${i}_disp.npy"
        rgb_file="data/left/left${i}.png"
        depth_file="outputs/$model/left${i}_depth.npy"
        ply_file="outputs/$model/left${i}_cloud.ply"

        if [ ! -f "$disp_file" ]; then
            echo "  ⚠ left${i}_disp.npy not found, skipping..."
            ((total_skipped++))
            continue
        fi

        if [ -f "$ply_file" ]; then
            echo "  ✓ left${i}_cloud.ply already exists, skipping..."
            ((model_count++))
            ((total_generated++))
            continue
        fi

        echo "  → Generating left${i}_cloud.ply..."

        python3 tools/disp_to_depth_and_ply.py \
            --k_txt K_d455.txt \
            --disp "$disp_file" \
            --rgb "$rgb_file" \
            --out_depth "$depth_file" \
            --out_ply "$ply_file" \
            2>&1 | grep -v "UserWarning" || true

        if [ -f "$ply_file" ]; then
            size=$(du -h "$ply_file" | cut -f1)
            echo "  ✓ left${i}_cloud.ply generated ($size)"
            ((model_count++))
            ((total_generated++))
        else
            echo "  ✗ Failed to generate left${i}_cloud.ply"
            ((total_skipped++))
        fi
    done

    echo "Model summary: $model_count point clouds"
done

echo ""
echo "========================================"
echo "Batch Generation Complete"
echo "Date: $(date)"
echo "========================================"
echo "Total point clouds generated: $total_generated"
echo "Total skipped/failed: $total_skipped"
echo ""
echo "Point clouds saved in outputs/*/left*_cloud.ply"
echo "View with: VSCode + 3D Point Cloud Visualizer extension"
echo "========================================"
