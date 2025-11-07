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
    # load config from file and command-line arguments
    cfg = get_cfg()
    if len(args.config_file) > 0:
        cfg.merge_from_file(args.config_file)
    cfg.merge_from_list(args.opts)
    cfg.freeze()
    return cfg


def get_parser():
    parser = argparse.ArgumentParser(description="BridgeDepth demo for builtin configs")
    parser.add_argument(
        "--config-file",
        default="",
        metavar="FILE",
        help="path to config file",
    )
    parser.add_argument("--from-pretrained", default="", metavar="FILE", help="path to the checkpoint file or repo id")
    parser.add_argument("--dataset-name", help="Dataset name to generate prediction results")
    parser.add_argument(
        "--input",
        nargs="+",
        help="A list of space separated input image pairs; "
             "or a pair of single glob pattern such as 'directory/left/*.jpg directory/right/*.jpg'",
    )
    parser.add_argument(
        "--output",
        help="A file or directory to save prediction results.",
    )
    parser.add_argument(
        "--show-attr",
        default="disparity",
        help="The attribute to visualize.",
    )
    parser.add_argument(
        "opts",
        help="Modify config options using the command-line 'KEY VALUE' pairs",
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
    training_mode = model.training
    model.eval()
    test_dataset = datasets.KITTI(split='testing', image_set=image_set)
    
    total_compute_time = 0.0

    output_path = os.path.join(output, f'{image_set}_submission')
    if not os.path.exists(output_path):
        os.makedirs(output_path)

    # warm up
    sample = test_dataset[0]
    sample = {"img1": sample['img1'][None].cuda(), "img2": sample['img2'][None].cuda()}
    model(sample)
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    for test_id in range(len(test_dataset)):
        sample = test_dataset[test_id]
        frame_id = sample['meta'].split('/')[-1]
        sample = {"img1": sample['img1'][None], "img2": sample['img2'][None]}

        start_compute_time = time.perf_counter()
        results_dict = model(sample)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        total_compute_time += time.perf_counter() - start_compute_time

        disp = results_dict['disp_pred'][0].cpu().numpy()

        output_filename = os.path.join(output_path, frame_id)

        frame_utils.writeDispKITTI(output_filename, disp)

    model.train(training_mode)
    print('The average runtime on Kitti test images is (you will need this for the submission): '
          f'{total_compute_time / len(test_dataset):.4f} s/iter')


@torch.no_grad()
def create_eth3d_submission(model, output_path):
    training_mode = model.training
    model.eval()

    test_dataset = datasets.ETH3D(split='testing')
    test_dataset.is_test = True
    training_dataset = datasets.ETH3D(split='training')
    training_dataset.is_test = True
    dataset = test_dataset + training_dataset

    # warm up
    sample = dataset[0]
    sample = {"img1": sample['img1'][None].cuda(), "img2": sample['img2'][None].cuda()}
    model(sample)
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    for test_id in range(len(dataset)):
        sample = dataset[test_id]
        imageL_file = sample['meta']
        sample = {"img1": sample['img1'][None].cuda(), "img2": sample['img2'][None].cuda()}

        start_compute_time = time.perf_counter()
        results_dict = model(sample)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        compute_time = time.perf_counter() - start_compute_time

        disp = results_dict['disp_pred'][0].cpu().numpy()
        disp[disp > 64] = 64

        names = imageL_file.split("/")
        save_sub_path = os.path.join(output_path, "low_res_two_view")
        if not os.path.exists(save_sub_path):
            os.makedirs(save_sub_path)

        disp_path = os.path.join(save_sub_path, names[-2] + '.pfm')
        frame_utils.writePFM(disp_path, disp)
        
        txt_path = os.path.join(save_sub_path, names[-2] + '.txt')
        with open(txt_path, 'wb') as time_file:
            time_file.write(bytes('runtime ' + str(compute_time), 'UTF-8'))

    model.train(training_mode)


@torch.no_grad()
def create_middlebury_submission(model, output_path, split='F', method_name='BridgeDepth'):
    training_mode = model.training
    model.eval()
    test_dataset = datasets.Middlebury(split=split, image_set='test')
    test_dataset.is_test = True
    training_dataset = datasets.Middlebury(split=split, image_set='training')
    training_dataset.is_test = True
    dataset = test_dataset + training_dataset
    torch.backends.cudnn.benchmark = True

    # warm up
    sample = dataset[0]
    sample = {"img1": sample['img1'][None].cuda(), "img2": sample['img2'][None].cuda()}
    model(sample)
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    for test_id in range(len(dataset)):
        sample = dataset[test_id]
        imageL_file = sample['meta']
        sample = {"img1": sample['img1'][None].cuda(), "img2": sample['img2'][None].cuda()}

        start_compute_time = time.perf_counter()
        results_dict = model(sample)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        compute_time = time.perf_counter() - start_compute_time

        disp = results_dict['disp_pred'][0].cpu().numpy()
        disp[disp > 400] = 400

        names = imageL_file.split("/")
        save_sub_path = os.path.join(output_path, names[-3], names[-2])
        if not os.path.exists(save_sub_path):
            os.makedirs(save_sub_path)

        disp_path = os.path.join(save_sub_path, 'disp0' + method_name + '.pfm')
        frame_utils.writePFM(disp_path, disp)

        txt_path = os.path.join(save_sub_path, 'time' + method_name + '.txt')
        with open(txt_path, 'wb') as time_file:
            time_file.write(bytes(str(compute_time), 'UTF-8'))

    model.train(training_mode)
    

def _find_output_path(root):
    def wrapper(file_path):
        index = file_path.find(root)
        file_path = file_path[index:].replace(f"{root}/", "")
        return file_path
    return wrapper


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    args = get_parser().parse_args()
    setup_logger(name="bridgedepth")
    logger = setup_logger()
    logger.info("Arguments: " + str(args))

    cfg = setup_cfg(args)

    model = BridgeDepth.from_pretrained(args.from_pretrained)
    model = model.to(torch.device("cuda"))

    output = args.output
    if args.dataset_name:
        if 'kitti' in args.dataset_name:
            output = args.output if args.output else '.'
            create_kitti_submission(model, args.dataset_name, output)
        elif args.dataset_name == 'eth3d':
            output = args.output if args.output else '.'
            create_eth3d_submission(model, output)
        elif args.dataset_name.startswith("middlebury_"):
            output = args.output if args.output else '.'
            create_middlebury_submission(model, output, split=args.dataset_name.replace('middlebury_', ''))
        else:
            raise ValueError(f"Not supported dataset {args.dataset_name} for inference")
    elif args.input:
        import glob
        left = sorted(glob.glob(os.path.join(args.input[0], "*.png"))) + sorted(glob.glob(os.path.join(args.input[0], "*.jpg")))
        right = sorted(glob.glob(os.path.join(args.input[1], "*.png"))) + sorted(glob.glob(os.path.join(args.input[1], "*.jpg")))
        assert len(left) == len(right)
        image_list = list(zip(left, right))
        dataset = datasets.StereoDataset()
        dataset.image_list = image_list
        dataset.is_test = True
        prefix = os.path.dirname(image_list[0][0])
        run_on_dataset(dataset, model, output, _find_output_path(prefix), args.show_attr)