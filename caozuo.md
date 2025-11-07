下面是一份**可直接放进仓库根目录的完整 README（Markdown）**，按你的路径和需求（双目、IR散斑结构光、必须可见 Git 改动、要能跑 demo、只用 K 和基线、不用外参）写好；里面包含一键脚本与代码改动点，交给 Claude Code 照做即可。

> 参考的 BridgeDepth 官方用法（安装、demo、infer、ONNX 导出等）来自其 README，我已核对并在文档中引用。([GitHub][1])

---

# BridgeDepth 双目部署与 Demo 指南（结构光散斑·IR 单通道适配）

**目标**

* 使用你提供的 6 个 checkpoint、`K_d455.txt`（含基线）与 5 对**已矫正**左右图，跑通 BridgeDepth 的**视差**与**深度**输出，并可选生成点云。
* 适配**3D 结构光（IR 散斑，单通道）**数据：自动把灰度图**复制三次**组成伪 RGB 输入模型。
* 全程**Git 化**：所有改动以分支、提交、diff 清晰可见，权重文件不入库（或可选 LFS）。

---

## 0. 你给到的文件布局（保持不改）

```
/home/root123/gongcheng/BridgeDepth-main/
├─ checkpoints/                # 6 个权重
│  ├─ bridge_sf.pth
│  ├─ bridge_l_sf.pth
│  ├─ bridge_eth3d_pretrain.pth
│  ├─ bridge_eth3d.pth
│  ├─ bridge_middlebury_pretrain.pth
│  └─ bridge_middlebury.pth
├─ K_d455.txt                  # 内参矩阵 + 基线（单位：米）
│  # 内容（9个元素行优先 + 一行基线）：
│  # 394.83777 0.0 321.68948 0.0 395.24880 242.50888 0.0 0.0 1.0
│  # 0.09515
└─ 20251103_ret/               # 已双目矫正后的 5 对 IR 灰度图
   ├─ left1.png ... left5.png
   └─ right1.png ... right5.png
```

> 说明：BridgeDepth **不需要外参文件**；已矫正的左右图 + K 与基线即可把视差转深度。([GitHub][1])

---

## 1. 获取代码与 Git 规范（保留改动痕迹）

```bash
cd /home/root123/gongcheng
git clone https://github.com/aeolusguan/BridgeDepth BridgeDepth-upstream
cp -r BridgeDepth-upstream BridgeDepth-main   # 目标工程目录（与上面的路径一致）
cd BridgeDepth-main

# 初始化 git 并创建开发分支
git init
git checkout -b feat/structured-light-demo

# 推荐 .gitignore（避免把大模型直接入库）
cat > .gitignore <<'EOF'
checkpoints/
outputs/
__pycache__/
*.pyc
*.pth
*.npz
*.npy
*.pfm
*.ply
*.log
EOF
git add .gitignore
git commit -m "chore: add .gitignore for local runs"
```

> 如果你需要**把权重也入库**（不建议），请启用 **git‑lfs**：`git lfs install && git lfs track "*.pth"` 并提交 `.gitattributes`。否则按上面 `.gitignore` 即可。

---

## 2. 环境准备（CUDA / PyTorch / 依赖）

BridgeDepth 官方 README 推荐：Python 3.10、PyTorch/TV 版本与 CUDA 匹配。（示例为 CUDA 12.6 对应的轮子）([GitHub][1])

```bash
conda create -n bridgedepth python=3.10 -y
conda activate bridgedepth
# 注意替换为你机器的 CUDA 版本轮子（以下示例是 cu126）
pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

> 官方 README 中有一处小笔误写成 `requirement.txt`，实际文件名是 `requirements.txt`（仓库中确有此文件）。([GitHub][1])

提交一次环境说明：

```bash
git add README_IR_SPECKLE.md  # 本文件名建议就叫这个
git commit -m "docs: add structured-light IR run guide"
```

---

## 3. 将本地权重名对齐官方模型名（用软链接，不复制大文件）

官方 `infer.py/demo.py` 用 `--from-pretrained {sf|l_sf|eth3d_pretrain|eth3d|middlebury_pretrain|middlebury|rvc_pretrain|rvc}` 或者 `--checkpoint_path`。为了兼容所有用法，创建**同名软链接**到你的 `bridge_*.pth`：([GitHub][1])

```bash
cd /home/root123/gongcheng/BridgeDepth-main/checkpoints

ln -sf bridge_sf.pth                    sf.pth
ln -sf bridge_l_sf.pth                  l_sf.pth
ln -sf bridge_eth3d_pretrain.pth        eth3d_pretrain.pth
ln -sf bridge_eth3d.pth                 eth3d.pth
ln -sf bridge_middlebury_pretrain.pth   middlebury_pretrain.pth
ln -sf bridge_middlebury.pth            middlebury.pth
```

提交一次软链接映射说明（文本）：

```bash
cat > checkpoints/README_LOCAL.md <<'EOF'
These symlinks map local "bridge_*.pth" to official names expected by scripts:
sf.pth -> bridge_sf.pth
l_sf.pth -> bridge_l_sf.pth
eth3d_pretrain.pth -> bridge_eth3d_pretrain.pth
eth3d.pth -> bridge_eth3d.pth
middlebury_pretrain.pth -> bridge_middlebury_pretrain.pth
middlebury.pth -> bridge_middlebury.pth
EOF

git add checkpoints/README_LOCAL.md
git commit -m "docs(checkpoints): add local symlink mapping"
```

---

## 4. IR 散斑（灰度）→ 伪 RGB（三通道）预处理

BridgeDepth 期望 **3 通道**输入。对于**结构光 IR**，请把灰度图**复制三次**得到伪 RGB（不做色彩增强）。新建脚本：`scripts/prepare_ir_pairs.py`：

```python
#!/usr/bin/env python3
# scripts/prepare_ir_pairs.py
import argparse, os, glob, cv2

def imread_gray(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    return img

def to_three_channels(gray):
    return cv2.merge([gray, gray, gray])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src_dir", required=True, help="dir with left*.png/right*.png (rectified)")
    ap.add_argument("--dst_left", default="data/left")
    ap.add_argument("--dst_right", default="data/right")
    ap.add_argument("--resize_width", type=int, default=0, help="optional; keep 0 for original")
    args = ap.parse_args()

    os.makedirs(args.dst_left, exist_ok=True)
    os.makedirs(args.dst_right, exist_ok=True)

    lefts  = sorted(glob.glob(os.path.join(args.src_dir, "left*.png")))
    rights = sorted(glob.glob(os.path.join(args.src_dir, "right*.png")))
    assert len(lefts) == len(rights) and len(lefts) > 0, "left/right count mismatch or empty"

    for li, ri in zip(lefts, rights):
        lg = imread_gray(li)
        rg = imread_gray(ri)
        if args.resize_width and args.resize_width > 0:
            h, w = lg.shape[:2]
            new_w = args.resize_width
            new_h = int(h * new_w / w)
            lg = cv2.resize(lg, (new_w, new_h), interpolation=cv2.INTER_AREA)
            rg = cv2.resize(rg, (new_w, new_h), interpolation=cv2.INTER_AREA)

        l3 = to_three_channels(lg)
        r3 = to_three_channels(rg)

        li_base = os.path.basename(li)
        ri_base = os.path.basename(ri)
        cv2.imwrite(os.path.join(args.dst_left,  li_base), l3)
        cv2.imwrite(os.path.join(args.dst_right, ri_base), r3)

if __name__ == "__main__":
    main()
```

保存并提交：

```bash
chmod +x scripts/prepare_ir_pairs.py
git add scripts/prepare_ir_pairs.py
git commit -m "feat: prepare_ir_pairs - IR grayscale -> 3ch pseudo-RGB for BridgeDepth"
```

运行预处理（保持原始分辨率；如需更快或更稳，建议先降到 ≤720p，详见官方建议）：([GitHub][1])

```bash
python scripts/prepare_ir_pairs.py \
  --src_dir /home/root123/gongcheng/BridgeDepth-main/20251103_ret \
  --dst_left data/left --dst_right data/right
```

> **注意**：若做了缩放，`fx` 也要按比例缩放，否则深度会偏差（公式见下）。

---

## 5. 跑官方 Demo（看视差 + 点云）

官方 demo 可视化视差并输出点云（无去噪）。优先推荐 **ETH3D 或 Middlebury** 的预训练权重用于灰度/室内。([GitHub][1])

```bash
# 方式 A：按官方模型别名下载/或使用本地同名权重
python demo.py --model_name eth3d_pretrain
# 方式 B：直接指定本地 checkpoint（更稳）
python demo.py --checkpoint_path checkpoints/eth3d_pretrain.pth
```

提交一次操作脚本：

```bash
cat > scripts/run_demo_eth3d.sh <<'EOF'
#!/usr/bin/env bash
set -e
conda activate bridgedepth
python demo.py --checkpoint_path checkpoints/eth3d_pretrain.pth
EOF
chmod +x scripts/run_demo_eth3d.sh
git add scripts/run_demo_eth3d.sh
git commit -m "chore: add demo runner (eth3d_pretrain)"
```

---

## 6. 用你自己的 5 对图片批量推理（infer）

官方 `infer.py` 对目录批处理：`--input <left_dir> <right_dir> --output <out_dir> --from-pretrained <model>`。([GitHub][1])

```bash
# 推荐 eth3d_pretrain / middlebury_pretrain 都各跑一遍对比
python infer.py --input data/left data/right --output outputs/eth3d --from-pretrained eth3d_pretrain
python infer.py --input data/left data/right --output outputs/midd  --from-pretrained middlebury_pretrain
```

提交辅助脚本并记录一次：

```bash
cat > scripts/run_infer.sh <<'EOF'
#!/usr/bin/env bash
set -e
conda activate bridgedepth
python infer.py --input data/left data/right --output outputs/eth3d --from-pretrained eth3d_pretrain
python infer.py --input data/left data/right --output outputs/midd  --from-pretrained middlebury_pretrain
EOF
chmod +x scripts/run_infer.sh
git add scripts/run_infer.sh
git commit -m "chore: add infer runner for ETH3D & Middlebury"
```

> `outputs/*` 目录会包含彩色视差可视化，是否同时保存**原始浮点视差**取决于官方脚本实现；若未保存，下面第 7 步提供一个小改动辅助保存。

---

## 7. 视差 → 深度（使用 `K_d455.txt` 的 `fx` 与基线 B）

**原理**
深度 (Z) 与视差 (d) 的关系：
[
Z = \frac{f_x \cdot B}{d}
]
其中 (f_x) 来自内参矩阵 K（像素单位），基线 (B=0.09515,\text{m})（你提供），视差单位为像素。若对输入图像做了**等比例缩放**到宽度 (W')（原宽 (W)），则需同步缩放 (f_x' = f_x \cdot \frac{W'}{W})。

**实现**
新建工具脚本 `tools/disp_to_depth_and_ply.py`：读取 `K_d455.txt`、视差图，生成深度图（16-bit PNG 或 float32 .npy）与可选 PLY 点云（使用 Open3D）。

```python
#!/usr/bin/env python3
# tools/disp_to_depth_and_ply.py
import argparse, os, numpy as np, cv2

def read_k_and_baseline(k_txt):
    with open(k_txt, "r") as f:
        lines = [x.strip() for x in f.readlines() if x.strip()]
    k = np.array(list(map(float, lines[0].split()))).reshape(3,3)
    B = float(lines[1])
    return k, B

def disp_png_or_npy(path):
    if path.endswith(".npy"):
        return np.load(path).astype(np.float32)
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(path)
    # 若是彩色可视化 PNG，这里无法直接恢复浮点视差。建议在 infer.py 中同时保存 .npy。
    if img.ndim == 3:
        raise ValueError("Disp image is colorized. Please export float disparity (.npy) as well.")
    # 如果是 16U/32F 深度编码的视差，请按实际比例换算；这里假定像素单位的 float/uint16
    return img.astype(np.float32)

def disp_to_depth(disp, fx, B, eps=1e-6):
    return fx * B / np.maximum(disp, eps)

def maybe_save_ply(depth, K, rgb, out_ply):
    try:
        import open3d as o3d
    except ImportError:
        print("open3d not installed; skip ply")
        return
    h, w = depth.shape
    fx, fy, cx, cy = K[0,0], K[1,1], K[0,2], K[1,2]
    xs, ys = np.meshgrid(np.arange(w), np.arange(h))
    Z = depth
    X = (xs - cx) * Z / fx
    Y = (ys - cy) * Z / fy
    pts = np.stack([X, Y, Z], axis=-1).reshape(-1,3)
    colors = None
    if rgb is not None:
        colors = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB).reshape(-1,3) / 255.0

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts)
    if colors is not None:
        pcd.colors = o3d.utility.Vector3dVector(colors)
    o3d.io.write_point_cloud(out_ply, pcd)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k_txt", required=True)
    ap.add_argument("--disp", required=True, help="float disparity .npy or raw disp .png")
    ap.add_argument("--rgb", default="", help="optional, for coloring point cloud")
    ap.add_argument("--out_depth", required=True)
    ap.add_argument("--out_ply", default="")
    ap.add_argument("--fx_scale", type=float, default=1.0, help="if images were resized")
    args = ap.parse_args()

    K, B = read_k_and_baseline(args.k_txt)
    fx = K[0,0] * args.fx_scale

    disp = disp_png_or_npy(args.disp)
    depth = disp_to_depth(disp, fx, B)
    if args.out_depth.endswith(".png"):
        cv2.imwrite(args.out_depth, np.clip(depth, 0, 65535).astype(np.uint16))
    else:
        np.save(args.out_depth, depth)

    rgb = cv2.imread(args.rgb) if args.rgb else None
    if args.out_ply:
        maybe_save_ply(depth, K, rgb, args.out_ply)

if __name__ == "__main__":
    main()
```

提交：

```bash
mkdir -p tools
chmod +x tools/disp_to_depth_and_ply.py
git add tools/disp_to_depth_and_ply.py
git commit -m "feat: disparity->depth(+optional PLY) using K and baseline"
```

**拿 infer 输出转深度（示例）**

> 如果 infer 只给彩色视差图而**没有**浮点 `.npy`/`.pfm`，请在第 8 步按照补丁让 `infer.py` 同时保存 `.npy`。

```bash
# 假设 infer 输出了某个 .npy 视差
python tools/disp_to_depth_and_ply.py \
  --k_txt K_d455.txt \
  --disp outputs/eth3d/left1_disp.npy \
  --rgb  data/left/left1.png \
  --out_depth outputs/eth3d/left1_depth.png \
  --out_ply   outputs/eth3d/left1_cloud.ply
```

---

## 8.（可选）让 `infer.py` 额外保存浮点视差 `.npy`（便于精确转深度）

若官方 `infer.py` 仅保存**彩色可视化**，建议**最小侵入**补丁：在得到 `disp` 的地方，增加：

```python
# 在生成可视化前后，加一行 np.save
np.save(os.path.join(output_dir, f"{stem}_disp.npy"), disp.astype(np.float32))
```

提交本地改动：

```bash
git add infer.py
git commit -m "feat(infer): also save float disparity as .npy for downstream depth conversion"
```

> 官方 README 的推理命令与模型别名以其仓库说明为准（已核对）。([GitHub][1])

---

## 9. 分辨率与内参缩放注意事项（关键！）

* 你给的 K 中 `fx=394.83777` 对应**原图分辨率**。若预处理或推理时把宽从 (W) 改为 (W')，应乘比例：
  `fx_scaled = fx * (W'/W)`，并在第 7 步用 `--fx_scale=(W'/W)`。
* **必须使用已双目矫正**的左右图（你已提供），否则视差公式将失效或严重偏差。外参在矫正过程中已隐含使用，**推理与后处理阶段不再需要外参文件**。([GitHub][1])

---

## 10. 快速质量校验（IR 双目矫正正确性）

新建 `tools/quick_rect_check.py`：在随机几行画水平对极线并计算左右同 y 行的互相关，越接近 1 越好（粗检）。

```python
#!/usr/bin/env python3
import argparse, cv2, numpy as np, random

def corr_row(l, r, y):
    lrow = l[y,:].astype(np.float32)
    rrow = r[y,:].astype(np.float32)
    lrow = (lrow - lrow.mean()) / (lrow.std()+1e-6)
    rrow = (rrow - rrow.mean()) / (rrow.std()+1e-6)
    return float(np.dot(lrow, rrow) / len(lrow))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--left", required=True)
    ap.add_argument("--right", required=True)
    args = ap.parse_args()
    L = cv2.imread(args.left, cv2.IMREAD_GRAYSCALE)
    R = cv2.imread(args.right, cv2.IMREAD_GRAYSCALE)
    h,_ = L.shape
    ys = sorted(random.sample(range(h//8, 7*h//8), 5))
    for y in ys:
        c = corr_row(L, R, y)
        print(f"row {y}: corr={c:.3f}")

if __name__ == "__main__":
    main()
```

```bash
chmod +x tools/quick_rect_check.py
git add tools/quick_rect_check.py
git commit -m "feat: quick rectification sanity check tool"
```

---

## 11. 一键跑通（从预处理到深度/点云）

新建 `scripts/run_all.sh`：

```bash
#!/usr/bin/env bash
set -e
conda activate bridgedepth

# 1) IR灰度->3通道伪RGB
python scripts/prepare_ir_pairs.py --src_dir 20251103_ret --dst_left data/left --dst_right data/right

# 2) 双路权重各跑一份（ETH3D/Middlebury）
python infer.py --input data/left data/right --output outputs/eth3d --from-pretrained eth3d_pretrain
python infer.py --input data/left data/right --output outputs/midd  --from-pretrained middlebury_pretrain

# 3) 示例把第一幅转换为深度并输出点云
python tools/disp_to_depth_and_ply.py \
  --k_txt K_d455.txt \
  --disp outputs/eth3d/left1_disp.npy \
  --rgb  data/left/left1.png \
  --out_depth outputs/eth3d/left1_depth.png \
  --out_ply   outputs/eth3d/left1_cloud.ply
```

```bash
chmod +x scripts/run_all.sh
git add scripts/run_all.sh
git commit -m "chore: add end-to-end run script (IR->RGB, infer, depth, PLY)"
```

---

## 12. 模型选择建议（针对 IR 散斑）

* **ETH3D** 与 **Middlebury** 的预训练模型更贴近灰度/室内/近距场景，通常优于 SceneFlow 直接零样本。建议先试 `eth3d_pretrain.pth`，再试 `middlebury_pretrain.pth`，以你场景效果为准。([GitHub][1])
* 若分辨率很高（>720p），**先降采样再推理**通常**更快且更稳**（官方建议）。([GitHub][1])

---

## 13. ONNX 导出（如需部署到推理引擎）

官方提供脚本，可指定输入尺寸与模型标识：([GitHub][1])

```bash
python scripts/make_onnx.py --model_name eth3d_pretrain --height 512 --width 768
```

如需 IR 伪 RGB 预处理，上线前在数据前置环节完成灰度→三通道复制即可。

---

## 14. FAQ

**Q1：为什么不用外参？**
A：你的左右图已**完成极线矫正**，几何关系体现在视差与深度的公式里；推理只需 K 与基线把 d→Z。外参（R,T）是用于**生成矫正图**那一步。([GitHub][1])

**Q2：模型是 RGB 训练，会不会不适合 IR？**
A：IR 可通过**三通道复制**适配。对于纹理稀疏或反光面，BridgeDepth 融合单目先验与双目几何的机制，鲁棒性优于传统立体匹配；灰度/室内推荐 ETH3D/Middlebury 权重。([GitHub][1])

**Q3：视差单位与深度单位？**
A：视差以**像素**计，基线单位是**米**，`Z = fx * B / d` 输出**米**。若任何缩放，`fx` 必须同比例缩放。

**Q4：推理只得到彩色视差 PNG 怎么办？**
A：按第 8 步给 `infer.py` 加一行 `np.save` 同时导出 `.npy`。

---

## 15. 交付清单（给 Claude Code 的任务列表）

* [ ] 建立分支 `feat/structured-light-demo`，添加 `.gitignore`（已提供）。
* [ ] 新增脚本：

  * [ ] `scripts/prepare_ir_pairs.py`（IR→3ch）。
  * [ ] `tools/disp_to_depth_and_ply.py`（d→Z，选做 PLY）。
  * [ ] `tools/quick_rect_check.py`（矫正粗检）。
  * [ ] `scripts/run_demo_eth3d.sh`、`scripts/run_infer.sh`、`scripts/run_all.sh`（跑通全流程）。
* [ ] 在 `checkpoints/` 写 `README_LOCAL.md` 并创建软链到官方命名。
* [ ] （可选）修改 `infer.py`：额外保存 `.npy` 视差。
* [ ] 编写并提交本 README（`README_IR_SPECKLE.md`）。
* [ ] 将 `K_d455.txt` 放在仓库根目录。
* [ ] 使用 `git log` 确认每一步提交信息清晰。

---

## 16. 附：常用命令备忘

```bash
# 环境
conda activate bridgedepth

# 一键检查 + 跑通
python tools/quick_rect_check.py --left 20251103_ret/left1.png --right 20251103_ret/right1.png
bash scripts/run_all.sh

# 只跑某个模型
python infer.py --input data/left data/right --output outputs/eth3d --from-pretrained eth3d_pretrain

# 单张视差转深度+点云
python tools/disp_to_depth_and_ply.py \
  --k_txt K_d455.txt \
  --disp outputs/eth3d/left1_disp.npy \
  --rgb  data/left/left1.png \
  --out_depth outputs/eth3d/left1_depth.png \
  --out_ply   outputs/eth3d/left1_cloud.ply
```

---

### 附录 A：仓库结构简析（便于你读代码）

* `demo.py`：快速演示（下载/加载 checkpoint，显示视差与点云）。([GitHub][1])
* `infer.py`：对目录批量推理，支持 `--from-pretrained` 选择权重。([GitHub][1])
* `bridgedepth/`：核心网络与推理逻辑（单目与双目潜表示对齐）。
* `configs/`：训练/评测配置（ETH3D/Middlebury/KITTI 等）。([GitHub][1])
* `scripts/make_onnx.py`：导出 ONNX。([GitHub][1])

---

> **参考与核对**
>
> * 官方 README：安装、模型别名、demo、infer、ONNX、评测与训练等用法。([GitHub][1])

如果你要我把以上内容**直接保存为仓库里的 `README_IR_SPECKLE.md`** 的最终文本（或输出一个打包 zip），告诉我你偏好的文件名即可。

[1]: https://github.com/aeolusguan/BridgeDepth "GitHub - aeolusguan/BridgeDepth: [ICCV 2025 Highlight] BridgeDepth: Bridging Monocular and Stereo Reasoning with Latent Alignment"