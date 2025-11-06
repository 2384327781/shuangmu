#!/usr/bin/env python3
# tools/quick_rect_check.py
"""
Quick sanity check for stereo rectification quality.
Checks correlation between corresponding rows in left/right images.
Higher correlation (closer to 1.0) indicates better rectification.
"""
import argparse
import cv2
import numpy as np
import random

def corr_row(left, right, y):
    """
    Compute normalized correlation between corresponding rows.
    Returns correlation coefficient in [-1, 1], where 1 = perfect match.
    """
    lrow = left[y, :].astype(np.float32)
    rrow = right[y, :].astype(np.float32)
    
    # Normalize
    lrow = (lrow - lrow.mean()) / (lrow.std() + 1e-6)
    rrow = (rrow - rrow.mean()) / (rrow.std() + 1e-6)
    
    # Correlation
    return float(np.dot(lrow, rrow) / len(lrow))

def main():
    ap = argparse.ArgumentParser(
        description="Quick rectification sanity check via row correlation"
    )
    ap.add_argument("--left", required=True, help="Left rectified image")
    ap.add_argument("--right", required=True, help="Right rectified image")
    ap.add_argument("--n_rows", type=int, default=5,
                    help="Number of random rows to check")
    args = ap.parse_args()

    # Load images as grayscale
    L = cv2.imread(args.left, cv2.IMREAD_GRAYSCALE)
    R = cv2.imread(args.right, cv2.IMREAD_GRAYSCALE)
    
    if L is None:
        raise FileNotFoundError(f"Cannot read: {args.left}")
    if R is None:
        raise FileNotFoundError(f"Cannot read: {args.right}")
    
    if L.shape != R.shape:
        raise ValueError(f"Shape mismatch: L={L.shape}, R={R.shape}")
    
    h, w = L.shape
    print(f"Image shape: {w} x {h}")
    
    # Sample random rows from middle region (avoid edges)
    y_min = h // 8
    y_max = 7 * h // 8
    ys = sorted(random.sample(range(y_min, y_max), min(args.n_rows, y_max - y_min)))
    
    print(f"\nChecking {len(ys)} random rows:")
    corrs = []
    for y in ys:
        c = corr_row(L, R, y)
        corrs.append(c)
        status = "✓ Good" if c > 0.7 else "⚠ Warning" if c > 0.5 else "✗ Poor"
        print(f"  Row {y:4d}: correlation = {c:.3f}  {status}")
    
    avg_corr = np.mean(corrs)
    print(f"\nAverage correlation: {avg_corr:.3f}")
    
    if avg_corr > 0.7:
        print("✓ Rectification quality: Good")
    elif avg_corr > 0.5:
        print("⚠ Rectification quality: Moderate (consider re-calibration)")
    else:
        print("✗ Rectification quality: Poor (check calibration parameters)")

if __name__ == "__main__":
    main()
