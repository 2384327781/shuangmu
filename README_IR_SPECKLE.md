# BridgeDepth IR Structured Light Deployment Guide

**适配 D455 红外散斑双目深度估计**

本项目将 BridgeDepth（ICCV 2025）深度学习立体匹配模型应用于结构光散斑图像的深度估计。

---

## 项目目标

- 使用 6 个预训练 checkpoint 对**已矫正**的 IR 散斑图像进行视差和深度估计
- 适配单通道灰度结构光数据（自动转换为伪 RGB 输入）
- 输出视差图、深度图和点云
- 全流程 Git 化，清晰可见每步修改痕迹

---

## 目录结构

```
BridgeDepth-main/
├── checkpoints/                  # 模型权重（不入库，需手动下载）
│   ├── README_LOCAL.md          # 权重文件说明
│   ├── bridge_sf.pth            # Scene Flow BasicEncoder
│   ├── bridge_l_sf.pth          # Scene Flow ConvNext-Tiny
│   ├── bridge_eth3d_pretrain.pth
│   ├── bridge_eth3d.pth
│   ├── bridge_middlebury_pretrain.pth
│   └── bridge_middlebury.pth
├── 20251103_ret/                # 测试数据：已矫正的 IR 图像对
│   ├── left1.png ... left5.png
│   └── right1.png ... right5.png
├── K_d455.txt                   # 相机内参 + 基线（不入库）
├── scripts/
│   ├── prepare_ir_pairs.py     # IR 灰度 → 3通道伪RGB
│   ├── run_demo_eth3d.sh       # Demo 快速测试
│   ├── run_infer.sh            # 批量推理
│   └── run_all.sh              # 一键运行完整流程
├── tools/
│   ├── disp_to_depth_and_ply.py  # 视差转深度/点云
│   └── quick_rect_check.py       # 矫正质量检查
├── infer.py                     # 【已修改】同时保存 .npy 视差
└── README_IR_SPECKLE.md         # 本文档
```

---

## 快速开始

### 1. 环境准备

```bash
# 创建 conda 环境
conda create -n bridgedepth python=3.10 -y
conda activate bridgedepth

# 安装 PyTorch（根据您的 CUDA 版本选择）
# CUDA 12.6 示例：
pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu126

# 安装项目依赖
pip install -r requirements.txt
pip install open3d  # 可选，用于生成点云
```

### 2. 下载模型权重

从 [HuggingFace](https://huggingface.co/aeolusguan/BridgeDepth/tree/main) 下载以下文件到 `checkpoints/` 目录：

- `bridge_sf.pth` (1.39 GB)
- `bridge_l_sf.pth` (1.44 GB)  
- `bridge_eth3d_pretrain.pth` (~500 MB) ⭐ **推荐用于室内/灰度场景**
- `bridge_eth3d.pth` (~500 MB)
- `bridge_middlebury_pretrain.pth` (~500 MB) ⭐ **推荐用于室内/灰度场景**
- `bridge_middlebury.pth` (~500 MB)

### 3. 准备数据文件

确保以下文件存在：

- `20251103_ret/` - 已矫正的左右 IR 图像
- `K_d455.txt` - 相机内参和基线
  ```
  # 格式（2行）：
  394.83777 0.0 321.68948 0.0 395.24880 242.50888 0.0 0.0 1.0
  0.09515
  ```

### 4. 运行推理

**方式 A：一键运行完整流程**

```bash
bash scripts/run_all.sh
```

这将执行：
1. IR 灰度 → 3通道 RGB 转换
2. 矫正质量检查  
3. ETH3D 模型推理
4. Middlebury 模型推理
5. 第一张图的视差转深度和点云

**方式 B：分步执行**

```bash
# 1. 预处理：灰度转RGB
python scripts/prepare_ir_pairs.py \
  --src_dir 20251103_ret \
  --dst_left data/left \
  --dst_right data/right

# 2. 检查矫正质量
python tools/quick_rect_check.py \
  --left 20251103_ret/left1.png \
  --right 20251103_ret/right1.png

# 3. 推理（推荐 ETH3D 或 Middlebury）
python infer.py \
  --input data/left data/right \
  --output outputs/eth3d \
  --from-pretrained eth3d_pretrain

# 4. 视差转深度和点云
python tools/disp_to_depth_and_ply.py \
  --k_txt K_d455.txt \
  --disp outputs/eth3d/left1_disp.npy \
  --rgb data/left/left1.png \
  --out_depth outputs/eth3d/left1_depth.png \
  --out_ply outputs/eth3d/left1_cloud.ply
```

---

## 关键技术点

### 1. 为什么要转换为 3 通道？

BridgeDepth 在 RGB 自然场景训练（SceneFlow, KITTI），模型期望 3 通道输入。
- **解决方案**：将灰度值复制 3 次得到伪 RGB `(H, W) → (H, W, 3)`
- **不影响语义**：三通道值相同，保持灰度语义一致性

### 2. 神经网络需要相机参数吗？

**❌ 网络推理阶段不需要！**

- **网络输入**：仅需左右图像（可以是未矫正图像）
- **网络输出**：像素视差图（单位：像素）
- **后处理阶段才需要**：用 K 矩阵和基线 B 将视差转为物理深度

公式：`Z = (fx × B) / d`
- Z: 深度（米）
- fx: 焦距（像素）
- B: 基线（米）
- d: 视差（像素）

### 3. 必须使用矫正图像吗？

**不是强制的，但推荐使用！**

- **传统方法**（SGBM/BM）：必须矫正，依赖极线对齐
- **BridgeDepth**：可以处理未矫正图像（网络自学习几何）
- **推荐做法**：使用矫正图像可能效果更好（更接近训练数据分布）

### 4. 图像缩放注意事项

如果对图像进行了缩放，必须同步缩放焦距：

```python
# 原始分辨率 W=640, 缩放到 W'=512
scale = 512 / 640  # = 0.8
fx_scaled = 394.84 × 0.8 = 315.87

# 转深度时使用缩放后的焦距
python tools/disp_to_depth_and_ply.py --fx_scale 0.8 ...
```

---

## 输出说明

### 视差图

- **彩色可视化**：`outputs/eth3d/left1.png`（KITTI 配色）
- **浮点数据**：`outputs/eth3d/left1_disp.npy`（用于精确深度转换）

### 深度图

- **16-bit PNG**：`outputs/eth3d/left1_depth.png`（单位：毫米，范围 0-65535mm）
- **Float32 .npy**：`outputs/eth3d/left1_depth.npy`（单位：米）

### 点云

- **PLY 格式**：`outputs/eth3d/left1_cloud.ply`（可用 CloudCompare/MeshLab 查看）

---

## 模型选择建议

| 模型 | 适用场景 | 推荐度 |
|------|---------|-------|
| **eth3d_pretrain** | 室内、灰度、近距 | ⭐⭐⭐⭐⭐ |
| **middlebury_pretrain** | 室内、灰度、近距 | ⭐⭐⭐⭐⭐ |
| sf / l_sf | 自然场景、RGB | ⭐⭐⭐ |
| eth3d / middlebury | Fine-tuned版本 | ⭐⭐⭐⭐ |

**推荐策略**：
1. 先试 `eth3d_pretrain`
2. 再试 `middlebury_pretrain`
3. 对比效果，选择最优

---

## 常见问题

### Q1: 推理报错 "CUDA out of memory"

**解决方案**：降低图像分辨率

```bash
python scripts/prepare_ir_pairs.py --resize_width 512 ...
# 记得同时缩放焦距：--fx_scale 0.8
```

### Q2: 深度结果不准确

可能原因：
1. **矫正质量差**：运行 `quick_rect_check.py` 检查（相关系数应 > 0.7）
2. **焦距/基线错误**：检查 `K_d455.txt` 参数
3. **图像缩放未同步焦距**：确保使用 `--fx_scale`

### Q3: 只得到彩色视差图，没有 .npy 文件

本项目已修改 `infer.py`，会同时保存 `.npy` 文件。
如果没有生成，检查：
```bash
git log --oneline | grep "save float disparity"
# 应该看到提交记录
```

### Q4: 生成的点云质量不好

可能原因：
1. **视差异常值**：某些区域匹配失败
2. **深度范围过大**：考虑裁剪 `Z > max_depth` 的点
3. **无纹理区域**：结构光散斑在某些表面失效

---

## Git 提交历史

查看所有修改痕迹：

```bash
git log --oneline --graph

# 应该看到：
# * 8a23b5f feat(infer): save float disparity as .npy
# * d4aad13 chore: add demo, infer, and end-to-end run scripts
# * f145d99 feat: quick rectification sanity check tool
# * c988949 feat: disparity->depth(+optional PLY) using K and baseline
# * 5319f6c feat: prepare_ir_pairs - IR grayscale -> 3ch pseudo-RGB
# * f085e53 docs(checkpoints): add local symlink mapping guide
# * ef9d1ea chore: add .gitignore for local runs
```

查看具体修改：

```bash
git diff <commit_id>^..<commit_id>
```

---

## 参考资料

- **BridgeDepth 论文**：https://arxiv.org/abs/2503.xxxxx
- **官方代码**：https://github.com/aeolusguan/BridgeDepth
- **模型权重**：https://huggingface.co/aeolusguan/BridgeDepth
- **D455 相机**：Intel RealSense D455

---

## 技术支持

遇到问题？
1. 检查 Git 提交历史确认所有修改已应用
2. 查看 `checkpoints/README_LOCAL.md` 确认权重文件
3. 运行 `python tools/quick_rect_check.py` 验证矫正质量
4. 参考官方 BridgeDepth README

---

**创建日期**：2025-11-06  
**分支**：feat/ir-deployment-2025  
**作者**：Claude Code  
