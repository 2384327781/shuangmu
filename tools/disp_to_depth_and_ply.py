#!/usr/bin/env python3
# tools/disp_to_depth_and_ply.py
"""
Convert disparity to depth using camera intrinsics and baseline.
Optionally generate point cloud in PLY format.

Formula: Z = (fx * B) / d
  where Z = depth (meters)
        fx = focal length in pixels
        B = baseline (meters)
        d = disparity (pixels)
"""
import argparse
import os
import numpy as np
import cv2

def read_k_and_baseline(k_txt):
    """
    Read K matrix and baseline from text file.
    Format:
      Line 1: fx 0 cx 0 fy cy 0 0 1 (9 values, row-major K matrix)
      Line 2: baseline (meters)
    """
    with open(k_txt, "r") as f:
        lines = [x.strip() for x in f.readlines() if x.strip()]
    
    # Parse K matrix (3x3)
    k_values = list(map(float, lines[0].split()))
    if len(k_values) != 9:
        raise ValueError(f"Expected 9 values for K matrix, got {len(k_values)}")
    K = np.array(k_values).reshape(3, 3)
    
    # Parse baseline
    B = float(lines[1])
    
    return K, B

def disp_png_or_npy(path):
    """Load disparity from .npy or PNG file."""
    if path.endswith(".npy"):
        return np.load(path).astype(np.float32)
    
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"Cannot read: {path}")
    
    # If colorized 3-channel PNG, cannot directly recover float disparity
    if img.ndim == 3:
        raise ValueError(
            "Disparity image is colorized (3-channel). "
            "Please export float disparity (.npy) as well."
        )
    
    return img.astype(np.float32)

def disp_to_depth(disp, fx, B, eps=1e-6):
    """Convert disparity to depth: Z = (fx * B) / d"""
    return fx * B / np.maximum(disp, eps)

def maybe_save_ply(depth, K, rgb, out_ply):
    """Generate and save point cloud using Open3D."""
    try:
        import open3d as o3d
    except ImportError:
        print("Warning: open3d not installed; skipping PLY generation")
        return
    
    h, w = depth.shape
    fx, fy, cx, cy = K[0,0], K[1,1], K[0,2], K[1,2]
    
    # Create 3D points
    xs, ys = np.meshgrid(np.arange(w), np.arange(h))
    Z = depth
    X = (xs - cx) * Z / fx
    Y = (ys - cy) * Z / fy
    pts = np.stack([X, Y, Z], axis=-1).reshape(-1, 3)
    
    # Optional: add RGB colors
    colors = None
    if rgb is not None:
        colors = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB).reshape(-1, 3) / 255.0
    
    # Create point cloud
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts)
    if colors is not None:
        pcd.colors = o3d.utility.Vector3dVector(colors)
    
    # Save
    o3d.io.write_point_cloud(out_ply, pcd)
    print(f"Point cloud saved: {out_ply}")

def main():
    ap = argparse.ArgumentParser(
        description="Convert disparity to depth and optionally generate point cloud"
    )
    ap.add_argument("--k_txt", required=True,
                    help="Camera parameters file (K matrix + baseline)")
    ap.add_argument("--disp", required=True,
                    help="Float disparity (.npy) or raw disparity (.png)")
    ap.add_argument("--rgb", default="",
                    help="Optional RGB image for coloring point cloud")
    ap.add_argument("--out_depth", required=True,
                    help="Output depth file (.png for 16-bit or .npy for float32)")
    ap.add_argument("--out_ply", default="",
                    help="Optional output PLY file for point cloud")
    ap.add_argument("--fx_scale", type=float, default=1.0,
                    help="Focal length scale if images were resized (fx' = fx * scale)")
    args = ap.parse_args()

    # Read camera parameters
    K, B = read_k_and_baseline(args.k_txt)
    fx = K[0,0] * args.fx_scale
    print(f"Camera parameters:")
    print(f"  K matrix:\n{K}")
    print(f"  Baseline: {B:.5f} m")
    print(f"  fx (scaled): {fx:.2f} pixels")

    # Load disparity
    disp = disp_png_or_npy(args.disp)
    print(f"Disparity shape: {disp.shape}")
    print(f"  Min: {disp.min():.2f}, Max: {disp.max():.2f}, Mean: {disp.mean():.2f}")

    # Convert to depth
    depth = disp_to_depth(disp, fx, B)
    print(f"Depth range: {depth.min():.3f} - {depth.max():.3f} m")

    # Save depth
    if args.out_depth.endswith(".png"):
        # Save as 16-bit PNG (mm units, clipped to 65535mm = 65.5m)
        depth_mm = (depth * 1000).astype(np.float32)
        depth_u16 = np.clip(depth_mm, 0, 65535).astype(np.uint16)
        cv2.imwrite(args.out_depth, depth_u16)
        print(f"Depth saved (16-bit PNG): {args.out_depth}")
    else:
        # Save as float32 .npy
        np.save(args.out_depth, depth)
        print(f"Depth saved (float32 .npy): {args.out_depth}")

    # Optional: load RGB and generate PLY
    rgb = cv2.imread(args.rgb) if args.rgb else None
    if args.out_ply:
        maybe_save_ply(depth, K, rgb, args.out_ply)

if __name__ == "__main__":
    main()
