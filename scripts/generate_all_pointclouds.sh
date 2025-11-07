#!/usr/bin/env bash
# 批量点云生成脚本 - 为所有模型的视差图生成点云
# 即使出错也继续处理所有模型
set +e

# 获取项目目录
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
PROJECT_DIR="$( cd "$SCRIPT_DIR/.." && pwd )"
cd "$PROJECT_DIR"

echo "========================================"
echo "批量点云生成"
echo "日期: $(date)"
echo "========================================"

# 定义所有模型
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

total_generated=0
total_skipped=0

# 处理每个模型
for model in "${MODELS[@]}"; do
    echo ""
    echo "========================================"
    echo "正在处理: ${MODEL_NAMES[$model]} ($model)"
    echo "========================================"

    if [ ! -d "outputs/$model" ]; then
        echo "⚠ 目录 outputs/$model 不存在，跳过..."
        continue
    fi

    model_count=0

    # 处理每张图像 (left1 到 left5)
    for i in 1 2 3 4 5; do
        disp_file="outputs/$model/left${i}_disp.npy"
        rgb_file="data/left/left${i}.png"
        depth_file="outputs/$model/left${i}_depth.npy"
        ply_file="outputs/$model/left${i}_cloud.ply"

        if [ ! -f "$disp_file" ]; then
            echo "  ⚠ left${i}_disp.npy 不存在，跳过..."
            ((total_skipped++))
            continue
        fi

        if [ -f "$ply_file" ]; then
            echo "  ✓ left${i}_cloud.ply 已存在，跳过..."
            ((model_count++))
            ((total_generated++))
            continue
        fi

        echo "  → 正在生成 left${i}_cloud.ply..."

        python3 tools/disp_to_depth_and_ply.py \
            --k_txt K_d455.txt \
            --disp "$disp_file" \
            --rgb "$rgb_file" \
            --out_depth "$depth_file" \
            --out_ply "$ply_file" \
            2>&1 | grep -v "UserWarning" || true

        if [ -f "$ply_file" ]; then
            size=$(du -h "$ply_file" | cut -f1)
            echo "  ✓ left${i}_cloud.ply 生成成功 ($size)"
            ((model_count++))
            ((total_generated++))
        else
            echo "  ✗ left${i}_cloud.ply 生成失败"
            ((total_skipped++))
        fi
    done

    echo "模型小结: $model_count 个点云"
done

echo ""
echo "========================================"
echo "批量生成完成"
echo "日期: $(date)"
echo "========================================"
echo "总计生成点云: $total_generated"
echo "跳过/失败: $total_skipped"
echo ""
echo "点云已保存至 outputs/*/left*_cloud.ply"
echo "查看方式: VSCode + 3D Point Cloud Visualizer 扩展"
echo "========================================"
