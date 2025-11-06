#!/usr/bin/env python3
"""Download missing BridgeDepth models from HuggingFace"""

import os
import sys
from pathlib import Path

try:
    from huggingface_hub import hf_hub_download
except ImportError:
    print("ERROR: huggingface_hub not installed")
    print("Installing now...")
    os.system("pip install huggingface_hub")
    from huggingface_hub import hf_hub_download

# Models to download
MODELS = [
    "kitti",
    "rvc_pretrain",
    "rvc"
]

REPO_ID = "aeolusguan/BridgeDepth"
CHECKPOINT_DIR = Path(__file__).parent.parent / "checkpoints"

def download_model(model_name):
    """Download a single model"""
    filename = f"bridge_{model_name}.pth"
    output_path = CHECKPOINT_DIR / filename

    if output_path.exists():
        print(f"✓ {model_name}: Already exists, skipping")
        return True

    print(f"⬇ {model_name}: Downloading {filename}...")
    try:
        downloaded_path = hf_hub_download(
            repo_id=REPO_ID,
            repo_type="model",
            filename=filename,
            local_dir=CHECKPOINT_DIR,
            local_dir_use_symlinks=False
        )
        print(f"✓ {model_name}: Downloaded to {downloaded_path}")
        return True
    except Exception as e:
        print(f"✗ {model_name}: Download failed - {e}")
        return False

def create_symlinks():
    """Create symlinks for official naming convention"""
    print("\nCreating symlinks...")
    os.chdir(CHECKPOINT_DIR)

    for model in MODELS:
        src = f"bridge_{model}.pth"
        dst = f"{model}.pth"

        if not Path(src).exists():
            print(f"  ⚠ {model}: Source file not found, skipping symlink")
            continue

        if Path(dst).exists() or Path(dst).is_symlink():
            os.remove(dst)

        os.symlink(src, dst)
        print(f"  ✓ {dst} -> {src}")

def main():
    print(f"Downloading missing models to {CHECKPOINT_DIR}")
    print(f"Repository: {REPO_ID}\n")

    CHECKPOINT_DIR.mkdir(exist_ok=True, parents=True)

    # Download models
    success_count = 0
    for model in MODELS:
        if download_model(model):
            success_count += 1

    print(f"\n{'='*50}")
    print(f"Downloaded: {success_count}/{len(MODELS)} models")

    # Create symlinks
    if success_count > 0:
        create_symlinks()

    print(f"\nAll models in checkpoints directory:")
    os.system(f"ls -lh {CHECKPOINT_DIR}/bridge_*.pth")

    return 0 if success_count == len(MODELS) else 1

if __name__ == "__main__":
    sys.exit(main())
