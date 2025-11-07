#!/usr/bin/env bash
# 生成所有点云的统计摘要

cd "/home/root123/文档/YUAN MA/BridgeDepth-main-demo"

echo "========================================"
echo "BridgeDepth 点云生成统计摘要"
echo "========================================"
echo ""

declare -a MODELS=("sf" "l_sf" "kitti" "eth3d_pretrain" "eth3d" "middlebury_pretrain" "middlebury" "rvc_pretrain" "rvc")
declare -A MODEL_NAMES=(
    ["sf"]="Scene Flow BasicEncoder"
    ["l_sf"]="Scene Flow ConvNext-Tiny"
    ["kitti"]="KITTI 微调"
    ["eth3d_pretrain"]="ETH3D 预训练"
    ["eth3d"]="ETH3D 微调"
    ["middlebury_pretrain"]="Middlebury 预训练"
    ["middlebury"]="Middlebury 微调"
    ["rvc_pretrain"]="RVC 预训练 (推荐)"
    ["rvc"]="RVC 微调"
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
echo "总计: $total_ply 个点云, $total_depth 个深度图"
total_size=$(du -sh outputs/ 2>/dev/null | awk '{print $1}')
echo "总大小: $total_size"
echo "========================================"
echo ""
echo "在 VSCode 中查看点云:"
echo "1. 安装扩展: '3D Point Cloud Visualizer (PLY, ...)'"
echo "2. 点击任意 .ply 文件即可查看"
echo "========================================"
