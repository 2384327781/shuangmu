#!/usr/bin/env python3
"""
Visualize depth map from .npy file
Usage:
    python3 tools/visualize_depth.py --depth demo_output/rvc_pretrain/depth_meter.npy --output demo_output/rvc_pretrain/depth_vis.png
"""

import numpy as np
import cv2
import argparse
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt

def visualize_depth(depth_path, output_path, colormap='turbo', min_depth=None, max_depth=None):
    """
    Visualize depth map with colormap

    Args:
        depth_path: Path to .npy depth file
        output_path: Path to save visualization
        colormap: Matplotlib colormap name (turbo, viridis, plasma, etc.)
        min_depth: Minimum depth for visualization (meters). If None, use min of data
        max_depth: Maximum depth for visualization (meters). If None, use max of data
    """
    # Load depth
    depth = np.load(depth_path)
    print(f"Depth map shape: {depth.shape}")
    print(f"Depth range: {depth.min():.3f} - {depth.max():.3f} meters")

    # Filter invalid depths
    valid_mask = (depth > 0) & np.isfinite(depth)

    if min_depth is None:
        min_depth = depth[valid_mask].min()
    if max_depth is None:
        max_depth = depth[valid_mask].max()

    print(f"Visualization range: {min_depth:.3f} - {max_depth:.3f} meters")

    # Normalize depth for visualization
    depth_normalized = np.clip((depth - min_depth) / (max_depth - min_depth), 0, 1)
    depth_normalized[~valid_mask] = 0

    # Apply colormap
    cmap = plt.get_cmap(colormap)
    depth_colored = cmap(depth_normalized)
    depth_colored = (depth_colored[:, :, :3] * 255).astype(np.uint8)

    # Set invalid pixels to black
    depth_colored[~valid_mask] = 0

    # Save visualization
    cv2.imwrite(output_path, cv2.cvtColor(depth_colored, cv2.COLOR_RGB2BGR))
    print(f"Depth visualization saved to: {output_path}")

    # Also create a side-by-side with colorbar
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    # Original depth
    im1 = ax1.imshow(depth, cmap=colormap, vmin=min_depth, vmax=max_depth)
    ax1.set_title(f'Depth Map (meters)\nRange: {min_depth:.3f} - {max_depth:.3f}m')
    ax1.axis('off')
    plt.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)

    # Histogram
    ax2.hist(depth[valid_mask].flatten(), bins=100, color='blue', alpha=0.7)
    ax2.set_xlabel('Depth (meters)')
    ax2.set_ylabel('Pixel Count')
    ax2.set_title(f'Depth Distribution\nMean: {depth[valid_mask].mean():.3f}m, Std: {depth[valid_mask].std():.3f}m')
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    histogram_path = output_path.replace('.png', '_analysis.png')
    plt.savefig(histogram_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Depth analysis saved to: {histogram_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Visualize depth map from .npy file')
    parser.add_argument('--depth', type=str, required=True, help='Path to depth .npy file')
    parser.add_argument('--output', type=str, required=True, help='Path to save visualization')
    parser.add_argument('--colormap', type=str, default='turbo',
                       help='Matplotlib colormap (turbo, viridis, plasma, jet, etc.)')
    parser.add_argument('--min_depth', type=float, default=None,
                       help='Minimum depth for visualization (meters)')
    parser.add_argument('--max_depth', type=float, default=None,
                       help='Maximum depth for visualization (meters)')

    args = parser.parse_args()

    visualize_depth(args.depth, args.output, args.colormap, args.min_depth, args.max_depth)
