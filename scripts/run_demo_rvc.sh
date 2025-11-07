#!/usr/bin/env bash
# 运行 BridgeDepth 演示 (rvc_pretrain - 推荐模型)
set -e

# 激活 conda 环境
source ~/miniconda3/etc/profile.d/conda.sh
conda activate Bridge

# 获取项目目录
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
PROJECT_DIR="$( cd "$SCRIPT_DIR/.." && pwd )"
cd "$PROJECT_DIR"

echo "========================================"
echo "BridgeDepth 演示 - RVC 预训练模型"
echo "模型: rvc_pretrain (推荐用于红外结构光)"
echo "日期: $(date)"
echo "========================================"

# 检查模型是否存在
if [ ! -f "checkpoints/rvc_pretrain.pth" ]; then
    echo "❌ 错误: checkpoints/ 目录下未找到 rvc_pretrain.pth"
    echo "请先运行推理:"
    echo "./scripts/run_all_9_models_fast.sh"
    exit 1
fi

# 检查输入图像是否存在
if [ ! -f "data/left/left1.png" ] || [ ! -f "data/right/right1.png" ]; then
    echo "❌ 错误: 未找到输入图像"
    echo "请先运行预处理:"
    echo "python3 scripts/prepare_ir_pairs.py --src_dir 20251103_ret --dst_left data/left --dst_right data/right"
    exit 1
fi

echo "✅ 模型和数据准备就绪"
echo "开始演示可视化..."

# 运行演示 (会显示视差可视化窗口)
python3 demo.py \
    --checkpoint_path checkpoints/rvc_pretrain.pth \
    --left_file data/left/left1.png \
    --right_file data/right/right1.png \
    --intrinsic_file K_d455.txt \
    --out_dir demo_output/rvc_pretrain

echo "========================================"
echo "演示完成!"
echo "注意: 演示显示视差可视化 (彩色图)"
echo "生成 3D 点云请使用:"
echo "python3 tools/disp_to_depth_and_ply.py --k_txt K_d455.txt --disp outputs/rvc_pretrain/left1_disp.npy --rgb data/left/left1.png --out_ply outputs/rvc_pretrain/left1_cloud.ply"
echo "========================================"
