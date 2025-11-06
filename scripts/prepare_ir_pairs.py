#!/usr/bin/env python3
# scripts/prepare_ir_pairs.py
"""
Convert IR grayscale stereo pairs to 3-channel pseudo-RGB for BridgeDepth.
BridgeDepth expects 3-channel input, so we replicate the grayscale channel.
"""
import argparse
import os
import glob
import cv2

def imread_gray(path):
    """Read image as grayscale."""
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    return img

def to_three_channels(gray):
    """Convert grayscale (H, W) to 3-channel (H, W, 3)."""
    return cv2.merge([gray, gray, gray])

def main():
    ap = argparse.ArgumentParser(
        description="Convert IR grayscale stereo pairs to 3-channel pseudo-RGB"
    )
    ap.add_argument("--src_dir", required=True, 
                    help="Directory with left*.png/right*.png (rectified)")
    ap.add_argument("--dst_left", default="data/left",
                    help="Output directory for left images")
    ap.add_argument("--dst_right", default="data/right",
                    help="Output directory for right images")
    ap.add_argument("--resize_width", type=int, default=0,
                    help="Optional resize width (0=keep original)")
    args = ap.parse_args()

    # Create output directories
    os.makedirs(args.dst_left, exist_ok=True)
    os.makedirs(args.dst_right, exist_ok=True)

    # Find all left/right pairs
    lefts = sorted(glob.glob(os.path.join(args.src_dir, "left*.png")))
    rights = sorted(glob.glob(os.path.join(args.src_dir, "right*.png")))
    
    if len(lefts) == 0 or len(rights) == 0:
        raise ValueError(f"No images found in {args.src_dir}")
    
    if len(lefts) != len(rights):
        raise ValueError(f"Mismatch: {len(lefts)} left images, {len(rights)} right images")

    print(f"Found {len(lefts)} stereo pairs in {args.src_dir}")

    for li, ri in zip(lefts, rights):
        # Read grayscale
        lg = imread_gray(li)
        rg = imread_gray(ri)
        
        # Optional resize
        if args.resize_width and args.resize_width > 0:
            h, w = lg.shape[:2]
            new_w = args.resize_width
            new_h = int(h * new_w / w)
            lg = cv2.resize(lg, (new_w, new_h), interpolation=cv2.INTER_AREA)
            rg = cv2.resize(rg, (new_w, new_h), interpolation=cv2.INTER_AREA)
            print(f"  Resized from ({w}, {h}) to ({new_w}, {new_h})")

        # Convert to 3-channel
        l3 = to_three_channels(lg)
        r3 = to_three_channels(rg)

        # Save
        li_base = os.path.basename(li)
        ri_base = os.path.basename(ri)
        out_left = os.path.join(args.dst_left, li_base)
        out_right = os.path.join(args.dst_right, ri_base)
        
        cv2.imwrite(out_left, l3)
        cv2.imwrite(out_right, r3)
        print(f"  Processed: {li_base} & {ri_base}")

    print(f"\nDone! Output:")
    print(f"  Left:  {args.dst_left}")
    print(f"  Right: {args.dst_right}")

if __name__ == "__main__":
    main()
