# ============================================================================
# BridgeDepth 批量推理脚本 (infer.py)
# ============================================================================
# 功能:
# 1. 批量处理多对立体图像
# 2. 生成视差图 (.png 和 .npy)
# 3. 支持标准数据集 (KITTI, ETH3D, Middlebury) 提交格式生成
#
# 关键特性:
# - ❌ 不需要相机内参 (只输出视差，不做深度转换)
# - ✅ 快速批量处理
# - ✅ 支持自定义图像对
# - ✅ 自动保存 float32 视差 (.npy) 用于后续深度转换
#
# 与 demo.py 的区别:
# - infer.py: 批量 + 只输出视差
# - demo.py: 单张 + 输出视差 + 深度 + 点云
# ============================================================================

import argparse
import multiprocessing as mp
import os
import time
import torch
import cv2
import numpy as np

from bridgedepth.config import get_cfg
from bridgedepth.utils.logger import setup_logger
from bridgedepth.dataloader import datasets
from bridgedepth.utils import frame_utils, visualization
from bridgedepth.bridgedepth import BridgeDepth


def setup_cfg(args):
    """
    配置文件加载函数

    功能:
        从配置文件和命令行参数构建完整配置

    参数:
        args: 命令行参数对象 (包含 config_file 和 opts)

    返回:
        cfg: 冻结的配置对象 (CfgNode)

    处理流程:
        1. 获取默认配置
        2. 如果提供了 config_file，合并文件配置
        3. 合并命令行参数 (opts 格式: KEY VALUE KEY VALUE ...)
        4. 冻结配置防止意外修改
    """
    # 加载基础配置
    cfg = get_cfg()

    # 合并配置文件 (如果提供)
    if len(args.config_file) > 0:
        cfg.merge_from_file(args.config_file)

    # 合并命令行参数
    cfg.merge_from_list(args.opts)

    # 冻结配置 (不允许后续修改)
    cfg.freeze()
    return cfg


def get_parser():
    """
    命令行参数解析器

    功能:
        定义 infer.py 支持的所有命令行参数

    返回:
        parser: argparse.ArgumentParser 对象

    支持的参数:
        --config-file: 配置文件路径 (可选)
        --from-pretrained: 预训练模型路径或 HuggingFace repo ID
        --dataset-name: 数据集名称 (kitti/eth3d/middlebury_F/middlebury_H 等)
        --input: 输入图像对目录 (格式: left_dir right_dir)
        --output: 输出目录路径
        --show-attr: 可视化属性 (disparity 或 error)
        opts: 额外配置项 (KEY VALUE 格式)

    使用示例:
        # 标准数据集推理
        python infer.py --from-pretrained sf --dataset-name kitti_2015 --output results/

        # 自定义图像对推理
        python infer.py --from-pretrained rvc_pretrain \\
            --input data/left data/right --output outputs/rvc_pretrain
    """
    parser = argparse.ArgumentParser(description="BridgeDepth 批量推理工具")

    # ===== 配置文件参数 =====
    parser.add_argument(
        "--config-file",
        default="",
        metavar="FILE",
        help="配置文件路径 (可选)",
    )

    # ===== 模型参数 =====
    parser.add_argument(
        "--from-pretrained",
        default="",
        metavar="FILE",
        help="预训练模型路径或 HuggingFace repo ID (如 'sf', 'rvc_pretrain')"
    )

    # ===== 数据集参数 =====
    parser.add_argument(
        "--dataset-name",
        help="数据集名称 (kitti_2012, kitti_2015, eth3d, middlebury_F, middlebury_H)"
    )

    # ===== 输入输出参数 =====
    parser.add_argument(
        "--input",
        nargs="+",
        help="输入图像对目录，用空格分隔 (如: data/left data/right)"
             "或使用通配符 (如: 'data/left/*.png data/right/*.png')",
    )
    parser.add_argument(
        "--output",
        help="输出目录路径 (保存视差图和 .npy 文件)",
    )

    # ===== 可视化参数 =====
    parser.add_argument(
        "--show-attr",
        default="disparity",
        help="可视化属性: 'disparity' (视差图, 默认) 或 'error' (误差图)",
    )

    # ===== 额外配置参数 =====
    parser.add_argument(
        "opts",
        help="额外的配置选项，KEY VALUE 格式 (如: MODEL.MAX_DISP 192)",
        default=[],
        nargs=argparse.REMAINDER,
    )

    return parser


@torch.no_grad()
def run_on_dataset(dataset, model, output, find_output_path=None, show_attr="disparity"):
    """
    在数据集上批量运行推理

    参数:
        dataset: 图像对数据集 (StereoDataset)
        model: BridgeDepth 模型
        output: 输出目录路径
        find_output_path: 输出路径查找函数
        show_attr: 可视化属性 ("disparity" 或 "error")

    输出:
        - 彩色视差图: {output_path}.png
        - 浮点视差图: {output_path}_disp.npy (关键! 用于后续深度转换)
    """
    model.eval()  # 评估模式

    for idx in range(len(dataset)):
        # ========== 加载样本 ==========
        sample = dataset[idx]
        rgb = sample["img1"].permute(1, 2, 0).numpy()  # (C, H, W) → (H, W, C)
        viz = visualization.Visualizer(rgb)

        # ========== 准备网络输入 ==========
        # 添加批次维度: (C, H, W) → (1, C, H, W)
        sample["img1"] = sample["img1"][None]
        sample["img2"] = sample["img2"][None]

        # ========== 神经网络推理 ==========
        result_dict = model(sample)

        # ========== 可视化处理 ==========
        if show_attr == "error":
            # 误差图可视化 (需要 ground truth)
            valid = sample["valid"]
            disp_gt = sample["disp"]
            disp_pred = result_dict["disp"][0].to(disp_gt.device)
            error = torch.abs(disp_pred - disp_gt).abs()
            # 有效掩码: 深度 > 0 且 < 最大值
            valid = valid & (disp_gt > 0) & (disp_gt < cfg.TEST.EVAL_MAX_DISP[0])
            error[~valid] = 0
            visualized_output = viz.draw_error_map(error)
        elif show_attr == "disparity":
            # 视差图可视化 (默认)
            disp_pred = result_dict["disp_pred"][0].cpu()  # 去掉批次维度
            visualized_output = viz.draw_disparity(disp_pred, colormap="kitti")
        else:
            raise ValueError(f"不支持的可视化属性: {show_attr}")

        # ========== 保存结果 ==========
        file_path = dataset.image_list[idx][0]
        if output:
            assert find_output_path is not None
            output_path = os.path.join(output, find_output_path(file_path))
            dirname = os.path.dirname(output_path)
            os.makedirs(dirname, exist_ok=True)

            # 保存彩色视差图 (.png)
            visualized_output.save(output_path)

            # ===== 关键: 保存浮点视差 (.npy) =====
            # 这是后续深度转换所必需的！
            # 彩色 PNG 无法恢复精确的浮点视差值
            if show_attr == "disparity":
                npy_path = output_path.rsplit('.', 1)[0] + '_disp.npy'
                np.save(npy_path, disp_pred.numpy().astype(np.float32))
        else:
            # 交互式显示
            cv2.namedWindow(f"{show_attr}", cv2.WINDOW_NORMAL)
            cv2.imshow(f"{show_attr}", visualized_output.get_image()[:, :, ::-1])
            if cv2.waitKey(0) == 27:
                break  # ESC 退出


@torch.no_grad()
def create_kitti_submission(model, image_set, output):
    """
    生成 KITTI 数据集提交文件

    功能:
        为 KITTI 立体视觉基准测试生成标准格式的提交文件

    参数:
        model: BridgeDepth 模型
        image_set: 数据集类型 ('kitti_2012' 或 'kitti_2015')
        output: 输出目录

    输出格式:
        - 视差图: 16位 PNG 格式 (按 KITTI 标准缩放)
        - 文件名: 与测试集图像名对应 (如 000000_10.png)

    性能统计:
        打印平均推理时间 (s/iter) - 提交时需要这个数据

    KITTI 数据集介绍:
        - KITTI 2012: 194 张训练图, 195 张测试图
        - KITTI 2015: 200 张训练图, 200 张测试图
        - 测试集 ground truth 不公开，需提交到官网评估
    """
    # 保存训练模式状态
    training_mode = model.training
    model.eval()  # 切换到评估模式

    # ===== 加载测试数据集 =====
    test_dataset = datasets.KITTI(split='testing', image_set=image_set)

    total_compute_time = 0.0

    # ===== 创建输出目录 =====
    output_path = os.path.join(output, f'{image_set}_submission')
    if not os.path.exists(output_path):
        os.makedirs(output_path)

    # ===== GPU 预热 (避免首次推理时间不准确) =====
    sample = test_dataset[0]
    sample = {"img1": sample['img1'][None].cuda(), "img2": sample['img2'][None].cuda()}
    model(sample)
    if torch.cuda.is_available():
        torch.cuda.synchronize()  # 等待 GPU 计算完成

    # ===== 批量推理所有测试图像 =====
    for test_id in range(len(test_dataset)):
        sample = test_dataset[test_id]
        frame_id = sample['meta'].split('/')[-1]  # 提取文件名
        sample = {"img1": sample['img1'][None], "img2": sample['img2'][None]}

        # 计时开始
        start_compute_time = time.perf_counter()
        results_dict = model(sample)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        total_compute_time += time.perf_counter() - start_compute_time

        # 提取视差结果
        disp = results_dict['disp_pred'][0].cpu().numpy()

        # 保存为 KITTI 标准格式 (16位 PNG)
        output_filename = os.path.join(output_path, frame_id)
        frame_utils.writeDispKITTI(output_filename, disp)

    # 恢复原始训练模式
    model.train(training_mode)

    # ===== 打印性能统计 (提交时需要) =====
    print('KITTI 测试集平均推理时间 (提交时需要这个数据): '
          f'{total_compute_time / len(test_dataset):.4f} 秒/张')


@torch.no_grad()
def create_eth3d_submission(model, output_path):
    """
    生成 ETH3D 数据集提交文件

    功能:
        为 ETH3D 立体视觉基准测试生成标准格式的提交文件

    参数:
        model: BridgeDepth 模型
        output_path: 输出根目录

    输出格式:
        - 视差图: PFM 格式 (浮点数，保留精确值)
        - 时间文件: .txt 文件记录每张图推理时间
        - 目录结构: output_path/low_res_two_view/{scene_name}.pfm

    ETH3D 数据集介绍:
        - 高质量室内外立体图像
        - 测试集: 27 张图像 (无 ground truth)
        - 训练集: 27 张图像 (有 ground truth)
        - 视差范围: 0-64 像素
        - 需要提交 PFM + 运行时间
    """
    # 保存训练模式状态
    training_mode = model.training
    model.eval()  # 切换到评估模式

    # ===== 加载测试集和训练集 =====
    test_dataset = datasets.ETH3D(split='testing')
    test_dataset.is_test = True
    training_dataset = datasets.ETH3D(split='training')
    training_dataset.is_test = True
    dataset = test_dataset + training_dataset  # 合并测试集和训练集

    # ===== GPU 预热 =====
    sample = dataset[0]
    sample = {"img1": sample['img1'][None].cuda(), "img2": sample['img2'][None].cuda()}
    model(sample)
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    # ===== 批量推理所有图像 =====
    for test_id in range(len(dataset)):
        sample = dataset[test_id]
        imageL_file = sample['meta']  # 左图文件路径
        sample = {"img1": sample['img1'][None].cuda(), "img2": sample['img2'][None].cuda()}

        # ===== 计时推理 =====
        start_compute_time = time.perf_counter()
        results_dict = model(sample)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        compute_time = time.perf_counter() - start_compute_time

        # ===== 提取视差并裁剪到有效范围 =====
        disp = results_dict['disp_pred'][0].cpu().numpy()
        disp[disp > 64] = 64  # ETH3D 最大视差限制

        # ===== 构建输出路径 =====
        names = imageL_file.split("/")
        save_sub_path = os.path.join(output_path, "low_res_two_view")
        if not os.path.exists(save_sub_path):
            os.makedirs(save_sub_path)

        # ===== 保存视差图 (PFM 格式) =====
        disp_path = os.path.join(save_sub_path, names[-2] + '.pfm')
        frame_utils.writePFM(disp_path, disp)

        # ===== 保存运行时间 (提交要求) =====
        txt_path = os.path.join(save_sub_path, names[-2] + '.txt')
        with open(txt_path, 'wb') as time_file:
            time_file.write(bytes('runtime ' + str(compute_time), 'UTF-8'))

    # 恢复原始训练模式
    model.train(training_mode)


@torch.no_grad()
def create_middlebury_submission(model, output_path, split='F', method_name='BridgeDepth'):
    """
    生成 Middlebury 数据集提交文件

    功能:
        为 Middlebury 立体视觉基准测试生成标准格式的提交文件

    参数:
        model: BridgeDepth 模型
        output_path: 输出根目录
        split: 数据集分辨率 ('F' = Full, 'H' = Half, 'Q' = Quarter)
        method_name: 方法名称 (用于文件命名，默认 'BridgeDepth')

    输出格式:
        - 视差图: PFM 格式
        - 时间文件: .txt 文件记录推理时间
        - 文件命名: disp0{method_name}.pfm, time{method_name}.txt
        - 目录结构: output_path/{dataset_name}/{scene_name}/

    Middlebury 数据集介绍:
        - 经典立体视觉基准 (2001-2014)
        - 包含室内场景 (书架、计算机、婴儿等)
        - 支持多分辨率:
            * F (Full): 完整分辨率 (~1400×900)
            * H (Half): 半分辨率 (~700×450)
            * Q (Quarter): 四分之一分辨率
        - 视差范围: 0-400 像素 (Full 分辨率)
        - 测试集和训练集都需要生成结果
    """
    # 保存训练模式状态
    training_mode = model.training
    model.eval()  # 切换到评估模式

    # ===== 加载测试集和训练集 =====
    test_dataset = datasets.Middlebury(split=split, image_set='test')
    test_dataset.is_test = True
    training_dataset = datasets.Middlebury(split=split, image_set='training')
    training_dataset.is_test = True
    dataset = test_dataset + training_dataset  # 合并测试集和训练集

    # ===== 启用 cuDNN 自动优化 =====
    torch.backends.cudnn.benchmark = True

    # ===== GPU 预热 =====
    sample = dataset[0]
    sample = {"img1": sample['img1'][None].cuda(), "img2": sample['img2'][None].cuda()}
    model(sample)
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    # ===== 批量推理所有图像 =====
    for test_id in range(len(dataset)):
        sample = dataset[test_id]
        imageL_file = sample['meta']  # 左图文件路径
        sample = {"img1": sample['img1'][None].cuda(), "img2": sample['img2'][None].cuda()}

        # ===== 计时推理 =====
        start_compute_time = time.perf_counter()
        results_dict = model(sample)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        compute_time = time.perf_counter() - start_compute_time

        # ===== 提取视差并裁剪到有效范围 =====
        disp = results_dict['disp_pred'][0].cpu().numpy()
        disp[disp > 400] = 400  # Middlebury 最大视差限制

        # ===== 构建输出路径 (保持数据集目录结构) =====
        names = imageL_file.split("/")
        save_sub_path = os.path.join(output_path, names[-3], names[-2])
        if not os.path.exists(save_sub_path):
            os.makedirs(save_sub_path)

        # ===== 保存视差图 (PFM 格式, 带方法名) =====
        disp_path = os.path.join(save_sub_path, 'disp0' + method_name + '.pfm')
        frame_utils.writePFM(disp_path, disp)

        # ===== 保存运行时间 (提交要求) =====
        txt_path = os.path.join(save_sub_path, 'time' + method_name + '.txt')
        with open(txt_path, 'wb') as time_file:
            time_file.write(bytes(str(compute_time), 'UTF-8'))

    # 恢复原始训练模式
    model.train(training_mode)
    

def _find_output_path(root):
    """
    输出路径生成辅助函数

    功能:
        生成输出文件的相对路径 (去掉输入根目录前缀)

    参数:
        root: 输入根目录 (如 'data/left')

    返回:
        wrapper: 闭包函数，接受完整路径返回相对路径

    使用示例:
        >>> finder = _find_output_path('data/left')
        >>> finder('data/left/scene1/img001.png')
        'scene1/img001.png'

    实现原理:
        使用闭包保存 root，在处理多张图像时避免重复传参
    """
    def wrapper(file_path):
        """
        内部闭包函数: 提取相对路径

        参数:
            file_path: 完整文件路径

        返回:
            相对路径 (去掉 root 前缀)
        """
        # 查找 root 在路径中的位置
        index = file_path.find(root)
        # 提取相对路径 (去掉 root/ 前缀)
        file_path = file_path[index:].replace(f"{root}/", "")
        return file_path

    return wrapper


if __name__ == "__main__":
    """
    主程序入口

    功能流程:
        1. 解析命令行参数
        2. 加载配置和模型
        3. 根据参数选择运行模式:
           a) 标准数据集提交 (KITTI/ETH3D/Middlebury)
           b) 自定义图像对推理

    使用方法:
        # 方式1: 标准数据集提交
        python infer.py --from-pretrained sf --dataset-name kitti_2015 --output results/

        # 方式2: 自定义图像对
        python infer.py --from-pretrained rvc_pretrain \\
            --input data/left data/right --output outputs/rvc_pretrain

    注意事项:
        - --dataset-name 和 --input 二选一，不能同时使用
        - 输出包含: 彩色视差图 (.png) + 浮点视差 (.npy)
        - .npy 文件用于后续深度转换 (使用 tools/disp_to_depth_and_ply.py)
    """
    # ===== 多进程设置 (PyTorch DataLoader 需要) =====
    mp.set_start_method("spawn", force=True)

    # ===== 解析命令行参数 =====
    args = get_parser().parse_args()

    # ===== 初始化日志系统 =====
    setup_logger(name="bridgedepth")
    logger = setup_logger()
    logger.info("命令行参数: " + str(args))

    # ===== 加载配置 =====
    cfg = setup_cfg(args)

    # ===== 加载预训练模型 =====
    # from_pretrained 可以是:
    #   - 本地路径: 'checkpoints/rvc_pretrain.pth'
    #   - 模型名称: 'sf', 'rvc_pretrain' (自动从 checkpoints/ 加载)
    #   - HuggingFace repo: 'aeolusguan/BridgeDepth'
    model = BridgeDepth.from_pretrained(args.from_pretrained)
    model = model.to(torch.device("cuda"))  # 移动到 GPU

    # ===== 处理输出路径 =====
    output = args.output

    # ========== 模式1: 标准数据集提交 ==========
    if args.dataset_name:
        # KITTI 数据集 (2012 或 2015)
        if 'kitti' in args.dataset_name:
            output = args.output if args.output else '.'
            create_kitti_submission(model, args.dataset_name, output)

        # ETH3D 数据集
        elif args.dataset_name == 'eth3d':
            output = args.output if args.output else '.'
            create_eth3d_submission(model, output)

        # Middlebury 数据集 (支持 F/H/Q 分辨率)
        elif args.dataset_name.startswith("middlebury_"):
            output = args.output if args.output else '.'
            # 提取分辨率类型: 'middlebury_F' → 'F'
            split = args.dataset_name.replace('middlebury_', '')
            create_middlebury_submission(model, output, split=split)

        else:
            raise ValueError(f"不支持的数据集: {args.dataset_name}")

    # ========== 模式2: 自定义图像对推理 ==========
    elif args.input:
        import glob

        # ===== 扫描左右图像目录 =====
        # 支持 .png 和 .jpg 格式
        left = sorted(glob.glob(os.path.join(args.input[0], "*.png"))) + \
               sorted(glob.glob(os.path.join(args.input[0], "*.jpg")))
        right = sorted(glob.glob(os.path.join(args.input[1], "*.png"))) + \
                sorted(glob.glob(os.path.join(args.input[1], "*.jpg")))

        # ===== 验证图像对数量一致 =====
        assert len(left) == len(right), \
            f"左右图像数量不一致: {len(left)} vs {len(right)}"

        # ===== 创建图像对列表 =====
        image_list = list(zip(left, right))

        # ===== 构建数据集对象 =====
        dataset = datasets.StereoDataset()
        dataset.image_list = image_list
        dataset.is_test = True  # 测试模式 (无 ground truth)

        # ===== 生成输出路径查找函数 =====
        # 用于保持输入目录结构到输出目录
        prefix = os.path.dirname(image_list[0][0])  # 提取左图根目录
        find_output_path = _find_output_path(prefix)

        # ===== 批量推理 =====
        run_on_dataset(
            dataset,
            model,
            output,
            find_output_path,
            args.show_attr  # 'disparity' 或 'error'
        )