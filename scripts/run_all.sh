#!/usr/bin/env bash
# End-to-end pipeline: IR preprocessing -> inference -> depth/PLY conversion
set -e

echo "=== BridgeDepth IR Structured Light Pipeline ==="
echo ""

# Step 1: Convert IR grayscale to 3-channel pseudo-RGB
echo "Step 1: Converting IR grayscale images to 3-channel RGB..."
python scripts/prepare_ir_pairs.py \
  --src_dir 20251103_ret \
  --dst_left data/left \
  --dst_right data/right

echo ""
echo "Step 2: Running rectification quality check..."
python tools/quick_rect_check.py \
  --left 20251103_ret/left1.png \
  --right 20251103_ret/right1.png

echo ""
echo "Step 3: Running inference with ETH3D model..."
python infer.py \
  --input data/left data/right \
  --output outputs/eth3d \
  --from-pretrained eth3d_pretrain

echo ""
echo "Step 4: Running inference with Middlebury model..."
python infer.py \
  --input data/left data/right \
  --output outputs/middlebury \
  --from-pretrained middlebury_pretrain

echo ""
echo "Step 5: Converting first image disparity to depth and point cloud..."
python tools/disp_to_depth_and_ply.py \
  --k_txt K_d455.txt \
  --disp outputs/eth3d/left1_disp.npy \
  --rgb data/left/left1.png \
  --out_depth outputs/eth3d/left1_depth.png \
  --out_ply outputs/eth3d/left1_cloud.ply

echo ""
echo "=== Pipeline Complete! ==="
echo "Results:"
echo "  - Disparity maps: outputs/eth3d/, outputs/middlebury/"
echo "  - Depth map: outputs/eth3d/left1_depth.png"
echo "  - Point cloud: outputs/eth3d/left1_cloud.ply"
