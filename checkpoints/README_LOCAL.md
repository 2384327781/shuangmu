# Local Checkpoint Mapping

These symlinks map local "bridge_*.pth" to official names expected by scripts:

- sf.pth -> bridge_sf.pth
- l_sf.pth -> bridge_l_sf.pth
- eth3d_pretrain.pth -> bridge_eth3d_pretrain.pth
- eth3d.pth -> bridge_eth3d.pth
- middlebury_pretrain.pth -> bridge_middlebury_pretrain.pth
- middlebury.pth -> bridge_middlebury.pth

## Creating symlinks

If you have the checkpoint files named with "bridge_" prefix, run:

```bash
cd checkpoints
ln -sf bridge_sf.pth                    sf.pth
ln -sf bridge_l_sf.pth                  l_sf.pth
ln -sf bridge_eth3d_pretrain.pth        eth3d_pretrain.pth
ln -sf bridge_eth3d.pth                 eth3d.pth
ln -sf bridge_middlebury_pretrain.pth   middlebury_pretrain.pth
ln -sf bridge_middlebury.pth            middlebury.pth
```

## Note

The actual .pth files are excluded from git (see .gitignore).
Download them from: https://huggingface.co/aeolusguan/BridgeDepth/tree/main
