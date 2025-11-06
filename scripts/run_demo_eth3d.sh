#!/usr/bin/env bash
# Run BridgeDepth demo with ETH3D pretrained model
set -e

echo "Running BridgeDepth demo with eth3d_pretrain checkpoint..."
python demo.py --checkpoint_path checkpoints/eth3d_pretrain.pth

echo "Done! Check the output visualization."
