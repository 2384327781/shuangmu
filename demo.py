# ============================================================================
# BridgeDepth Demo 脚本 - 立体匹配演示与点云生成
# ============================================================================
# 改编自 FoundationStereo 项目
# 原始代码: https://github.com/NVlabs/FoundationStereo/blob/master/scripts/run_demo.py
#
# 主要功能:
# 1. 加载预训练的 BridgeDepth 模型
# 2. 对单对立体图像进行视差估计
# 3. 将视差转换为深度图 (使用相机内参)
# 4. 生成彩色点云并可视化
# ============================================================================

import os
import argparse
import imageio.v2 as imageio
import cv2
import numpy as np
import open3d as o3d
import torch

from bridgedepth.bridgedepth import BridgeDepth
from bridgedepth.utils.logger import setup_logger
from bridgedepth.utils import visualization


def depth2xyzmap(depth: np.ndarray, K, uvs: np.array=None, zmin=0.1):
    """
    将深度图转换为 3D 点云 (X, Y, Z) 坐标图

    核心原理 - 针孔相机模型的逆投影:
        X = (u - cx) * Z / fx
        Y = (v - cy) * Z / fy
        Z = depth

    参数:
        depth: 深度图 (H, W)，单位: 米
        K: 相机内参矩阵 (3x3)
            K = [[fx,  0, cx],
                 [ 0, fy, cy],
                 [ 0,  0,  1]]
        uvs: 可选的像素坐标列表 (N, 2)，如果为 None 则处理所有像素
        zmin: 最小有效深度 (米)，小于此值的点将被标记为无效

    返回:
        xyz_map: 3D 坐标图 (H, W, 3)，每个像素对应 [X, Y, Z] 三维坐标
    """
    # 标记无效深度点 (深度过小)
    invalid_mask = (depth < zmin)
    H, W = depth.shape[:2]

    if uvs is None:
        # 生成所有像素的坐标网格 (meshgrid)
        # vs: 行坐标 (y), us: 列坐标 (x)
        vs, us = np.meshgrid(np.arange(0, H), np.arange(0, W), sparse=False, indexing='ij')
        vs = vs.reshape(-1)  # 展平为 1D 数组
        us = us.reshape(-1)
    else:
        # 使用指定的像素坐标
        uvs = uvs.round().astype(int)
        us = uvs[:, 0]  # x 坐标
        vs = uvs[:, 1]  # y 坐标

    # 提取对应像素的深度值
    zs = depth[vs, us]

    # ===== 核心公式: 2D像素 + 深度 → 3D空间 =====
    # X = (u - cx) * Z / fx  (水平方向)
    xs = (us - K[0, 2]) * zs / K[0, 0]
    # Y = (v - cy) * Z / fy  (垂直方向)
    ys = (vs - K[1, 2]) * zs / K[1, 1]
    # Z = depth (深度直接使用)

    # 组装为 (N, 3) 点云数组
    pts = np.stack((xs.reshape(-1), ys.reshape(-1), zs.reshape(-1)), 1)

    # 初始化空的 XYZ 图
    xyz_map = np.zeros((H, W, 3), dtype=np.float32)
    xyz_map[vs, us] = pts  # 填充有效点的坐标

    # 将无效深度点的坐标置零
    if invalid_mask.any():
        xyz_map[invalid_mask] = 0

    return xyz_map


def toOpen3dCloud(points, colors=None, normals=None):
    """
    将 NumPy 数组转换为 Open3D 点云对象

    参数:
        points: (N, 3) 点云坐标数组，每行为 [X, Y, Z]
        colors: (N, 3) 可选的 RGB 颜色数组，值域 [0, 255] 或 [0, 1]
        normals: (N, 3) 可选的法向量数组

    返回:
        cloud: Open3D 点云对象
    """
    # 创建空点云对象
    cloud = o3d.geometry.PointCloud()

    # 设置点坐标 (转换为 float64)
    cloud.points = o3d.utility.Vector3dVector(points.astype(np.float64))

    # 设置颜色 (如果提供)
    if colors is not None:
        # 归一化颜色值到 [0, 1] 范围
        if colors.max() > 1:
            colors = colors / 255.0
        cloud.colors = o3d.utility.Vector3dVector(colors.astype(np.float64))

    # 设置法向量 (如果提供)
    if normals is not None:
        cloud.normals = o3d.utility.Vector3dVector(normals.astype(np.float64))

    return cloud


if __name__ == "__main__":
    # ========== 参数解析 ==========
    parser = argparse.ArgumentParser()
    parser.add_argument('--left_file', default='assets/left.png', type=str,
                        help='左图路径')
    parser.add_argument('--right_file', default='assets/right.png', type=str,
                        help='右图路径')
    parser.add_argument('--intrinsic_file', default='assets/K.txt', type=str,
                        help='相机内参文件 (K 矩阵 + 基线)')
    parser.add_argument('--model_name',
                        choices=['rvc', 'rvc_pretrain', 'eth3d_pretrain', 'middlebury_pretrain'],
                        default='rvc_pretrain',
                        help='预训练模型名称')
    parser.add_argument('--checkpoint_path', default=None, type=str,
                        help='自定义模型权重路径 (覆盖 model_name)')
    parser.add_argument('--out_dir', default='demo_output', type=str,
                        help='输出目录')
    parser.add_argument('--z_far', default=10, type=float,
                        help='点云最大深度裁剪值 (米)')
    parser.add_argument('--get_pc', type=int, default=1,
                        help='是否生成点云 (1=是, 0=否)')
    args = parser.parse_args()

    # ========== 日志与输出目录 ==========
    logger = setup_logger(name="bridgedepth")
    logger.info("Arguments: " + str(args))
    os.makedirs(args.out_dir, exist_ok=True)

    # ========== 加载模型 ==========
    # 优先使用自定义权重路径，否则使用预设模型名
    pretrained_model_name_or_path = args.model_name
    if args.checkpoint_path is not None:
        assert os.path.exists(args.checkpoint_path), f"权重文件不存在: {args.checkpoint_path}"
        pretrained_model_name_or_path = args.checkpoint_path

    logger.info(f"加载模型: {pretrained_model_name_or_path}")
    model = BridgeDepth.from_pretrained(pretrained_model_name_or_path)
    model = model.to(torch.device("cuda"))  # 转移到 GPU
    model.eval()  # 设置为评估模式 (关闭 dropout/bn)

    # ========== 加载并预处理图像 ==========
    logger.info(f"加载图像: {args.left_file}, {args.right_file}")
    img1 = imageio.imread(args.left_file)  # 左图 (RGB 或灰度)
    img2 = imageio.imread(args.right_file)  # 右图
    H, W = img1.shape[:2]  # 原始分辨率

    # 缩放图像到最大宽度 1024 (保持纵横比)
    W_MAX = 1024
    scale = W_MAX / W  # 缩放比例
    logger.info(f"原始分辨率: {W}x{H}, 缩放比例: {scale:.2f}")

    img1 = cv2.resize(img1, fx=scale, fy=scale, dsize=None, interpolation=cv2.INTER_LINEAR)
    img2 = cv2.resize(img2, fx=scale, fy=scale, dsize=None, interpolation=cv2.INTER_LINEAR)
    H, W = img1.shape[:2]  # 缩放后分辨率
    logger.info(f"缩放后分辨率: {img1.shape}")

    # 创建可视化工具
    viz = visualization.Visualizer(img1)

    # ========== 准备神经网络输入 ==========
    # 关键步骤:
    # 1. NumPy (H, W, C) → Tensor (H, W, C)
    # 2. 添加批次维度 [None] → (1, H, W, C)
    # 3. 转置为 PyTorch 格式 → (1, C, H, W)
    # 4. 转移到 GPU 并转换为 float32
    sample = {
        'img1': torch.as_tensor(img1).cuda().float()[None].permute(0, 3, 1, 2),
        'img2': torch.as_tensor(img2).cuda().float()[None].permute(0, 3, 1, 2),
    }

    # ========== 神经网络推理 ==========
    # 注意: BridgeDepth 不需要相机参数！
    # 输入: 左右图像对 (1, 3, H, W)
    # 输出: 视差图 (像素单位)
    logger.info("开始神经网络推理...")
    with torch.no_grad():  # 禁用梯度计算 (推理模式)
        results_dict = model(sample)

    # 提取视差预测结果
    # clamp_min(1e-3): 限制最小视差为 0.001 (避免除零)
    disp = results_dict['disp_pred'].clamp_min(1e-3).cpu().numpy().reshape(H, W)
    logger.info(f"视差范围: {disp.min():.2f} - {disp.max():.2f} 像素")

    # ========== 生成可视化结果 ==========
    # 使用 TURBO 伪彩色映射显示视差
    vis = viz.draw_disparity(disp, colormap=cv2.COLORMAP_TURBO, enhance=False).get_image()
    # 可选: 使用 KITTI 风格的彩色映射
    # vis = viz.draw_disparity(disp, colormap='kitti', enhance=False).get_image()

    # 将左图和彩色视差图水平拼接
    vis = np.concatenate([img1, vis], axis=1)
    imageio.imwrite(f'{args.out_dir}/vis.png', vis)
    logger.info(f"视差可视化已保存: {args.out_dir}/vis.png")

    # ========== 点云生成 (可选) ==========
    if args.get_pc:
        logger.info("开始生成点云...")

        # ===== 步骤 1: 读取相机参数 =====
        # 文件格式:
        #   第1行: fx 0 cx 0 fy cy 0 0 1 (K 矩阵的 9 个值)
        #   第2行: baseline (基线，米)
        with open(args.intrinsic_file, 'r') as f:
            lines = f.readlines()
            K = np.array(list(map(float, lines[0].rstrip().split()))).astype(np.float32).reshape(3, 3)
            baseline = float(lines[1])

        logger.info(f"相机参数: fx={K[0,0]:.2f}, baseline={baseline:.5f}m")

        # ===== 步骤 2: 调整焦距以匹配缩放后的图像 =====
        # 关键: 图像缩放 scale 倍，焦距也要乘以 scale
        # 这样深度公式 Z = fx*B/d 仍然成立
        K[:2] *= scale  # fx, fy, cx, cy 都乘以 scale
        logger.info(f"缩放后焦距: fx={K[0,0]:.2f}")

        # ===== 步骤 3: 视差 → 深度转换 =====
        # 核心公式: Z = (fx × B) / d
        # 输入: 视差 d (像素)
        # 输出: 深度 Z (米)
        depth = K[0, 0] * baseline / disp
        logger.info(f"深度范围: {depth.min():.3f} - {depth.max():.3f} 米")

        # 保存深度图 (.npy 格式, float32)
        np.save(f'{args.out_dir}/depth_meter.npy', depth)
        logger.info(f"深度图已保存: {args.out_dir}/depth_meter.npy")

        # ===== 步骤 4: 深度图 → 3D 点云 =====
        # 使用 depth2xyzmap 将每个像素转换为 (X, Y, Z) 坐标
        xyz_map = depth2xyzmap(depth, K)

        # 将 xyz_map (H, W, 3) 和颜色 (H, W, 3) 展平为点云格式
        pcd = toOpen3dCloud(xyz_map.reshape(-1, 3), img1.reshape(-1, 3))

        # ===== 步骤 5: 点云过滤 =====
        # 保留条件:
        #   1. Z > 0 (有效深度)
        #   2. Z <= z_far (不超过最大深度)
        keep_mask = (np.asarray(pcd.points)[:, 2] > 0) & (np.asarray(pcd.points)[:, 2] <= args.z_far)
        keep_ids = np.arange(len(np.array(pcd.points)))[keep_mask]
        pcd = pcd.select_by_index(keep_ids)
        logger.info(f"点云过滤: 保留 {len(pcd.points)} / {H*W} 个点")

        # ===== 步骤 6: 保存点云 =====
        o3d.io.write_point_cloud(f'{args.out_dir}/cloud.ply', pcd)
        logger.info(f"点云已保存: {args.out_dir}/cloud.ply")

        # ===== 步骤 7: 可视化点云 (可选) =====
        logger.info("可视化点云。按 ESC 退出。")
        try:
            vis = o3d.visualization.Visualizer()
            vis.create_window(window_name="BridgeDepth Point Cloud", width=1024, height=768)
            vis.add_geometry(pcd)
            vis.get_render_option().point_size = 1.0  # 点大小
            vis.get_render_option().background_color = np.array([0.5, 0.5, 0.5])  # 灰色背景
            vis.run()
            vis.destroy_window()
        except Exception as e:
            # 如果是无头环境 (没有显示器)，跳过可视化
            logger.info(f"无法打开可视化窗口 (可能在无头环境中)")
            logger.info(f"请查看保存的结果: {args.out_dir}/cloud.ply")

    logger.info("Demo 完成!")