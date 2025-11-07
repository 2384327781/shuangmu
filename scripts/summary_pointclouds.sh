#!/usr/bin/env bash
# Generate summary of all point clouds

cd "/home/root123/文档/YUAN MA/BridgeDepth-main-demo"

echo "========================================"
echo "BridgeDepth Point Cloud Generation Summary"
echo "========================================"
echo ""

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

total_ply=0
total_depth=0

for model in "${MODELS[@]}"; do
    ply_count=$(ls -1 outputs/$model/*_cloud.ply 2>/dev/null | wc -l)
    depth_count=$(ls -1 outputs/$model/*_depth.npy 2>/dev/null | wc -l)

    total_ply=$((total_ply + ply_count))
    total_depth=$((total_depth + depth_count))

    printf "%-25s: %d PLY, %d depth.npy\n" "${MODEL_NAMES[$model]}" "$ply_count" "$depth_count"
done

echo ""
echo "========================================"
echo "Total: $total_ply point clouds, $total_depth depth maps"
total_size=$(du -sh outputs/ 2>/dev/null | awk '{print $1}')
echo "Total size: $total_size"
echo "========================================"
echo ""
echo "View point clouds in VSCode:"
echo "1. Install extension: '3D Point Cloud Visualizer (PLY, ...)'"
echo "2. Click on any .ply file to view"
echo "========================================"
