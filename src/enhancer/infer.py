"""Tiled inference for RRDBNet — handles large images on CPU/limited memory.

Usage:
    python -m enhancer.infer --input photo.jpg --output enhanced.png
    python -m enhancer.infer --input photo.jpg --weights runs/finetune/final.pth
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import cv2
import numpy as np
import torch

from .archs.rrdbnet import download_stock_weights, load_rrdbnet


@torch.no_grad()
def enhance(
    img: np.ndarray,
    model: torch.nn.Module,
    device: str = "cpu",
    tile: int = 256,
    tile_pad: int = 16,
    scale: int = 4,
) -> np.ndarray:
    """Enhance a float RGB [0,1] HWC image, tile by tile.

    Tiles overlap by `tile_pad` pixels; the padding region is discarded when
    stitching, which avoids seams from missing spatial context at tile edges.
    """
    h, w = img.shape[:2]
    out = np.zeros((h * scale, w * scale, 3), dtype=np.float32)

    n_ty = math.ceil(h / tile)
    n_tx = math.ceil(w / tile)
    for ty in range(n_ty):
        for tx in range(n_tx):
            y0, x0 = ty * tile, tx * tile
            y1, x1 = min(y0 + tile, h), min(x0 + tile, w)
            # Expand by pad, clamped to the image
            py0, px0 = max(y0 - tile_pad, 0), max(x0 - tile_pad, 0)
            py1, px1 = min(y1 + tile_pad, h), min(x1 + tile_pad, w)

            patch = img[py0:py1, px0:px1]
            t = torch.from_numpy(patch.transpose(2, 0, 1)).unsqueeze(0).to(device)
            sr = model(t).squeeze(0).clamp(0, 1).cpu().numpy().transpose(1, 2, 0)

            # Crop the padded margin back out (coordinates in SR space)
            oy0 = (y0 - py0) * scale
            ox0 = (x0 - px0) * scale
            out[y0 * scale : y1 * scale, x0 * scale : x1 * scale] = sr[
                oy0 : oy0 + (y1 - y0) * scale, ox0 : ox0 + (x1 - x0) * scale
            ]
    return out


def enhance_file(
    input_path: str | Path,
    output_path: str | Path,
    weights: str | None = None,
    device: str | None = None,
    tile: int = 256,
    max_side: int | None = None,
) -> Path:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if weights is None or weights == "stock":
        weights = download_stock_weights("weights/RealESRGAN_x4plus.pth")
    model = load_rrdbnet(weights, device=device)

    bgr = cv2.imread(str(input_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise IOError(f"Cannot read image: {input_path}")
    img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    if max_side and max(img.shape[:2]) > max_side:
        s = max_side / max(img.shape[:2])
        img = cv2.resize(img, (round(img.shape[1] * s), round(img.shape[0] * s)),
                         interpolation=cv2.INTER_AREA)
        print(f"Input downscaled to {img.shape[1]}x{img.shape[0]} (max-side {max_side})")

    out = enhance(img, model, device=device, tile=tile)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path),
                cv2.cvtColor((out * 255).round().astype(np.uint8), cv2.COLOR_RGB2BGR))
    return output_path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", required=True)
    p.add_argument("--output", default=None, help="Default: <input>_enhanced.png")
    p.add_argument("--weights", default=None,
                   help="Checkpoint path, or 'stock' (default) for RealESRGAN_x4plus")
    p.add_argument("--tile", type=int, default=256)
    p.add_argument("--max-side", type=int, default=None,
                   help="Downscale inputs larger than this before enhancing")
    p.add_argument("--device", default=None)
    args = p.parse_args()

    output = args.output or str(
        Path(args.input).with_name(Path(args.input).stem + "_enhanced.png")
    )
    path = enhance_file(args.input, output, weights=args.weights,
                        device=args.device, tile=args.tile, max_side=args.max_side)
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
