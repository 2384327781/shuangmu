#!/usr/bin/env bash
# Run inference on prepared IR image pairs
set -e

echo "Running inference with ETH3D model..."
python infer.py \
  --input data/left data/right \
  --output outputs/eth3d \
  --from-pretrained eth3d_pretrain

echo ""
echo "Running inference with Middlebury model..."
python infer.py \
  --input data/left data/right \
  --output outputs/middlebury \
  --from-pretrained middlebury_pretrain

echo ""
echo "Done! Results saved in outputs/"
