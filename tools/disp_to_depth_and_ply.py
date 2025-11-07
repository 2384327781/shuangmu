#!/usr/bin/env python3
# ============================================================================
# 视差转深度和点云工具 (disp_to_depth_and_ply.py)
# ============================================================================
# 功能:
# 1. 将视差图转换为深度图 (使用立体视觉公式)
# 2. 可选: 生成彩色点云 (.ply 格式)
#
# 核心公式:
#     Z = (fx × B) / d
#
# 其中:
#     Z  = 深度 (米)
#     fx = X方向焦距 (像素)
#     B  = 双目基线 (米) - 左右相机镜头中心的物理距离
#     d  = 视差 (像素) - 同一物点在左右图像中的横向位移
#
# 使用场景:
# - infer.py 只生成视差图 (.npy)
# - 使用此工具转换为深度图和点云
#
# 示例:
#     python3 tools/disp_to_depth_and_ply.py \
#         --k_txt K_d455.txt \
#         --disp outputs/rvc_pretrain/left1_disp.npy \
#         --rgb data/left/left1.png \
#         --out_depth outputs/rvc_pretrain/left1_depth.npy \
#         --out_ply outputs/rvc_pretrain/left1_cloud.ply
# ============================================================================

import argparse
import os
import numpy as np
import cv2

def read_k_and_baseline(k_txt):
    """
    读取相机内参矩阵 K 和基线 B

    文件格式 (K_d455.txt):
        第1行: fx 0 cx 0 fy cy 0 0 1 (9个浮点数，K矩阵按行展开)
        第2行: baseline (基线，米)

    参数:
        k_txt: 参数文件路径

    返回:
        K: 内参矩阵 (3×3)
            [[fx,  0, cx],
             [ 0, fy, cy],
             [ 0,  0,  1]]
        B: 基线 (米)

    示例:
        K, B = read_k_and_baseline('K_d455.txt')
        # K[0,0] = 394.838 (fx)
        # B = 0.09515 (95.15mm)
    """
    with open(k_txt, "r") as f:
        lines = [x.strip() for x in f.readlines() if x.strip()]

    # ===== 解析 K 矩阵 (3×3，9个值) =====
    k_values = list(map(float, lines[0].split()))
    if len(k_values) != 9:
        raise ValueError(f"K矩阵应有9个值，实际读取到 {len(k_values)} 个")
    K = np.array(k_values).reshape(3, 3)

    # ===== 解析基线 B (米) =====
    B = float(lines[1])

    return K, B

def disp_png_or_npy(path):
    """
    从文件加载视差图 (支持 .npy 和 .png 格式)

    参数:
        path: 视差文件路径

    返回:
        disp: 浮点视差图 (H, W)，单位: 像素

    注意:
        - .npy 文件: 直接加载 float32 数组 (推荐)
        - .png 文件: 只支持单通道灰度图 (非彩色视差图)
    """
    if path.endswith(".npy"):
        # 首选格式: 浮点 .npy (保留精确视差值)
        return np.load(path).astype(np.float32)

    # 尝试读取 PNG 图像
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"无法读取文件: {path}")

    # ===== 检查是否为彩色视差图 =====
    # 彩色 PNG (3通道) 无法恢复精确的浮点视差值
    if img.ndim == 3:
        raise ValueError(
            "视差图已彩色化 (3通道 PNG)，无法恢复浮点值。\n"
            "请使用 .npy 格式的浮点视差文件。"
        )

    return img.astype(np.float32)


def disp_to_depth(disp, fx, B, eps=1e-6):
    """
    将视差转换为深度 (立体视觉核心公式)

    公式: Z = (fx × B) / d

    参数:
        disp: 视差图 (H, W)，单位: 像素
        fx: X方向焦距，单位: 像素
        B: 基线，单位: 米
        eps: 最小视差阈值 (避免除零)

    返回:
        depth: 深度图 (H, W)，单位: 米

    原理:
        立体视觉三角测量原理:
        - 物体越远，左右图像视差越小
        - 深度与视差成反比

    示例:
        fx = 394.838, B = 0.09515 m, d = 50 像素
        Z = 394.838 × 0.09515 / 50 = 0.751 m (75.1 cm)
    """
    return fx * B / np.maximum(disp, eps)

def maybe_save_ply(depth, K, rgb, out_ply):
    """
    生成并保存 3D 点云 (PLY 格式)

    参数:
        depth: 深度图 (H, W)，单位: 米
        K: 相机内参矩阵 (3×3)
        rgb: 可选的 RGB 图像 (H, W, 3)，用于给点云上色
        out_ply: 输出 PLY 文件路径

    输出:
        .ply 文件 - 包含 XYZ 坐标和 RGB 颜色的点云

    原理:
        使用针孔相机模型将 2D 像素 + 深度转换为 3D 坐标:
        X = (u - cx) * Z / fx
        Y = (v - cy) * Z / fy
        Z = depth
    """
    # 检查 Open3D 依赖
    try:
        import open3d as o3d
    except ImportError:
        print("警告: 未安装 open3d，跳过点云生成")
        print("安装命令: pip install open3d")
        return

    h, w = depth.shape
    # 提取内参
    fx, fy = K[0, 0], K[1, 1]  # 焦距
    cx, cy = K[0, 2], K[1, 2]  # 光心

    # ===== 步骤 1: 生成像素坐标网格 =====
    xs, ys = np.meshgrid(np.arange(w), np.arange(h))
    # xs: 列坐标 (u), ys: 行坐标 (v)

    # ===== 步骤 2: 深度图 → 3D 坐标 =====
    Z = depth  # 深度值 (米)
    X = (xs - cx) * Z / fx  # X 坐标 (水平方向)
    Y = (ys - cy) * Z / fy  # Y 坐标 (垂直方向)

    # 组装为 (H*W, 3) 点云数组
    pts = np.stack([X, Y, Z], axis=-1).reshape(-1, 3)

    # ===== 步骤 3: 添加 RGB 颜色 (可选) =====
    colors = None
    if rgb is not None:
        # BGR → RGB 转换，并归一化到 [0, 1]
        colors = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB).reshape(-1, 3) / 255.0

    # ===== 步骤 4: 创建 Open3D 点云对象 =====
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts)
    if colors is not None:
        pcd.colors = o3d.utility.Vector3dVector(colors)

    # ===== 步骤 5: 保存为 PLY 文件 =====
    o3d.io.write_point_cloud(out_ply, pcd)
    print(f"点云已保存: {out_ply}")

def main():
    """
    主函数: 视差 → 深度 → 点云转换流程

    命令行参数:
        --k_txt: 相机参数文件 (必需)
        --disp: 视差文件 .npy 或 .png (必需)
        --out_depth: 输出深度文件 (必需)
        --rgb: 可选 RGB 图像 (用于点云上色)
        --out_ply: 可选点云输出文件
        --fx_scale: 焦距缩放系数 (图像缩放时使用)

    处理流程:
        1. 读取相机参数 (K, baseline)
        2. 加载视差图
        3. 转换为深度图 (Z = fx × B / d)
        4. 保存深度图 (.png 或 .npy)
        5. 可选: 生成彩色点云 (.ply)
    """
    # ========== 参数解析 ==========
    ap = argparse.ArgumentParser(
        description="将视差图转换为深度图和点云"
    )
    ap.add_argument("--k_txt", required=True,
                    help="相机参数文件 (K矩阵 + 基线)")
    ap.add_argument("--disp", required=True,
                    help="视差文件 (.npy 浮点数组 或 .png 灰度图)")
    ap.add_argument("--rgb", default="",
                    help="可选: RGB 图像用于点云上色")
    ap.add_argument("--out_depth", required=True,
                    help="输出深度文件 (.png 为16位整数 或 .npy 为float32)")
    ap.add_argument("--out_ply", default="",
                    help="可选: 输出点云文件 (.ply)")
    ap.add_argument("--fx_scale", type=float, default=1.0,
                    help="焦距缩放系数 (当图像已缩放时使用, fx' = fx × scale)")
    args = ap.parse_args()

    # ========== 步骤 1: 读取相机参数 ==========
    K, B = read_k_and_baseline(args.k_txt)
    # 应用焦距缩放 (如果图像被缩放)
    fx = K[0, 0] * args.fx_scale

    print(f"========== 相机参数 ==========")
    print(f"  K 矩阵:\n{K}")
    print(f"  基线: {B:.5f} m ({B*1000:.2f} mm)")
    print(f"  fx (缩放后): {fx:.2f} 像素")
    print()

    # ========== 步骤 2: 加载视差图 ==========
    disp = disp_png_or_npy(args.disp)
    print(f"========== 视差信息 ==========")
    print(f"  形状: {disp.shape}")
    print(f"  范围: {disp.min():.2f} - {disp.max():.2f} 像素")
    print(f"  平均: {disp.mean():.2f} 像素")
    print()

    # ========== 步骤 3: 视差 → 深度转换 ==========
    # 核心公式: Z = (fx × B) / d
    depth = disp_to_depth(disp, fx, B)
    print(f"========== 深度信息 ==========")
    print(f"  范围: {depth.min():.3f} - {depth.max():.3f} 米")
    print(f"  平均: {depth.mean():.3f} 米")
    print()

    # ========== 步骤 4: 保存深度图 ==========
    if args.out_depth.endswith(".png"):
        # 保存为 16位 PNG (毫米单位)
        # 限制范围: 0 - 65535 mm (即 0 - 65.5 m)
        depth_mm = (depth * 1000).astype(np.float32)
        depth_u16 = np.clip(depth_mm, 0, 65535).astype(np.uint16)
        cv2.imwrite(args.out_depth, depth_u16)
        print(f"✓ 深度图已保存 (16位PNG, 毫米单位): {args.out_depth}")
    else:
        # 保存为 float32 .npy (米单位, 精确)
        np.save(args.out_depth, depth)
        print(f"✓ 深度图已保存 (float32 .npy, 米单位): {args.out_depth}")

    # ========== 步骤 5: 生成点云 (可选) ==========
    if args.out_ply:
        print()
        print(f"========== 生成点云 ==========")
        rgb = cv2.imread(args.rgb) if args.rgb else None
        if rgb is None and args.rgb:
            print(f"警告: 无法读取RGB图像 {args.rgb}，点云将无颜色")
        maybe_save_ply(depth, K, rgb, args.out_ply)

    print()
    print("========== 转换完成 ==========")
    print(f"输出文件:")
    print(f"  深度图: {args.out_depth}")
    if args.out_ply:
        print(f"  点云:   {args.out_ply}")

if __name__ == "__main__":
    main()
