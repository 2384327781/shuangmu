# BridgeDepth Local Checkpoints

This directory contains all **9 official BridgeDepth model checkpoints**.

## Model List (9 Total)

### Scene Flow Models
- **sf.pth** → bridge_sf.pth (Scene Flow BasicEncoder, 1.3GB)
- **l_sf.pth** → bridge_l_sf.pth (Scene Flow ConvNext-Tiny, 1.4GB)

### KITTI Models
- **kitti.pth** → bridge_kitti.pth (KITTI 2012/2015 Fine-tuned, 1.4GB)

### ETH3D Models
- **eth3d_pretrain.pth** → bridge_eth3d_pretrain.pth (ETH3D Pretrain)
- **eth3d.pth** → bridge_eth3d.pth (ETH3D Fine-tuned)

### Middlebury Models
- **middlebury_pretrain.pth** → bridge_middlebury_pretrain.pth (Middlebury Pretrain)
- **middlebury.pth** → bridge_middlebury.pth (Middlebury Fine-tuned)

### Robust Vision Challenge (RVC) Models ⭐
- **rvc_pretrain.pth** → bridge_rvc_pretrain.pth (RVC Pretrain, 1.4GB) **[Recommended for General Use]**
- **rvc.pth** → bridge_rvc.pth (RVC Fine-tuned, 1.4GB)

## Usage

All models can be used with either:

```bash
# Option 1: Use official model name
python infer.py --from-pretrained rvc_pretrain --input left/ right/ --output results/

# Option 2: Use checkpoint path directly
python infer.py --checkpoint-path checkpoints/rvc_pretrain.pth --input left/ right/ --output results/
```

## Recommendation for IR Structured Light

According to official documentation, **rvc_pretrain** is recommended for "in the wild deployment" (real-world general scenarios), making it ideal for IR structured light applications.

## Source

All models downloaded from: https://huggingface.co/aeolusguan/BridgeDepth
