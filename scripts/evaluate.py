"""Evaluate bicubic vs stock Real-ESRGAN vs fine-tuned model on a blur-heavy
synthetic validation set, and print a markdown metrics table.

Each HR val image is degraded with a fixed seed (blur probability forced high)
so every method sees the identical LR input.

Usage:
    python scripts/evaluate.py --val-dir data/DIV2K_valid_HR \
        --finetuned runs/finetune/final.pth [--max-images 30] [--no-lpips]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from enhancer.archs.rrdbnet import download_stock_weights, load_rrdbnet  # noqa: E402
from enhancer.dataset import IMG_EXTS, read_image_rgb  # noqa: E402
from enhancer.degradations import DegradationConfig, degrade  # noqa: E402
from enhancer.infer import enhance  # noqa: E402
from enhancer.metrics import psnr, ssim  # noqa: E402

SCALE = 4
# Blur-heavy val degradation: every image gets motion or defocus blur
VAL_CONFIG = DegradationConfig(p_motion=0.6, p_defocus=0.4, p_aniso_gauss=0.0)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--val-dir", default="data/DIV2K_valid_HR")
    p.add_argument("--finetuned", default=None, help="Fine-tuned checkpoint (optional)")
    p.add_argument("--max-images", type=int, default=30)
    p.add_argument("--max-side", type=int, default=1024,
                   help="Downscale huge HR images for tractable CPU eval")
    p.add_argument("--no-lpips", action="store_true")
    p.add_argument("--seed", type=int, default=123)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    paths = sorted(
        p for p in Path(args.val_dir).iterdir() if p.suffix.lower() in IMG_EXTS
    )[: args.max_images]
    if not paths:
        raise SystemExit(f"No images in {args.val_dir}")

    methods: dict[str, object] = {"bicubic": None}
    methods["stock"] = load_rrdbnet(
        download_stock_weights("weights/RealESRGAN_x4plus.pth"), device=device
    )
    if args.finetuned:
        methods["finetuned"] = load_rrdbnet(args.finetuned, device=device)

    lpips_fn = None
    if not args.no_lpips:
        from enhancer.metrics import LPIPSMetric
        lpips_fn = LPIPSMetric(device=device)

    results = {name: {"psnr": [], "ssim": [], "lpips": []} for name in methods}

    for i, path in enumerate(paths):
        hr = read_image_rgb(path)
        if max(hr.shape[:2]) > args.max_side:
            s = args.max_side / max(hr.shape[:2])
            hr = cv2.resize(hr, (round(hr.shape[1] * s), round(hr.shape[0] * s)),
                            interpolation=cv2.INTER_AREA)
        # Crop to a multiple of SCALE so LR*4 == HR exactly
        h, w = (hr.shape[0] // SCALE) * SCALE, (hr.shape[1] // SCALE) * SCALE
        hr = hr[:h, :w]

        rng = np.random.default_rng(args.seed + i)
        lr = degrade(hr, VAL_CONFIG, rng)

        for name, model in methods.items():
            if model is None:
                sr = cv2.resize(lr, (w, h), interpolation=cv2.INTER_CUBIC)
                sr = np.clip(sr, 0, 1)
            else:
                sr = enhance(lr, model, device=device)
            results[name]["psnr"].append(psnr(sr, hr))
            results[name]["ssim"].append(ssim(sr, hr))
            if lpips_fn:
                results[name]["lpips"].append(lpips_fn(sr, hr))
        print(f"[{i + 1}/{len(paths)}] {path.name}")

    print(f"\n### Blur-heavy synthetic val ({len(paths)} images, x{SCALE})\n")
    header = "| method | PSNR ↑ | SSIM ↑ |" + (" LPIPS ↓ |" if lpips_fn else "")
    print(header)
    print("|---|---|---|" + ("---|" if lpips_fn else ""))
    for name, r in results.items():
        row = f"| {name} | {np.mean(r['psnr']):.2f} | {np.mean(r['ssim']):.4f} |"
        if lpips_fn:
            row += f" {np.mean(r['lpips']):.4f} |"
        print(row)


if __name__ == "__main__":
    main()
