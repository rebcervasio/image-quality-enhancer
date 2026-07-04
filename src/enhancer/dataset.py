"""DIV2K-style dataset with on-the-fly synthetic degradation.

Each sample: random HR crop -> augment (flip / rot90) -> blur-heavy
degradation (see degradations.py) -> (lr, hr) tensor pair, RGB CHW [0,1].
"""

from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .degradations import DegradationConfig, degrade

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def _to_tensor(img: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1)))


def read_image_rgb(path: str | Path) -> np.ndarray:
    """Read an image as float32 RGB [0,1]. Raises on unreadable files."""
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise IOError(f"Cannot read image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


class DegradedSRDataset(Dataset):
    """Pairs of (degraded LR crop, clean HR crop) from a folder of HR images."""

    def __init__(
        self,
        hr_dir: str | Path,
        gt_size: int = 128,
        scale: int = 4,
        config: DegradationConfig | None = None,
        augment: bool = True,
    ):
        self.hr_dir = Path(hr_dir)
        self.paths = sorted(
            p for p in self.hr_dir.iterdir() if p.suffix.lower() in IMG_EXTS
        )
        if not self.paths:
            raise FileNotFoundError(f"No images found in {self.hr_dir}")
        if gt_size % scale != 0:
            raise ValueError(f"gt_size ({gt_size}) must be divisible by scale ({scale})")
        self.gt_size = gt_size
        self.scale = scale
        self.config = config or DegradationConfig(scale=scale)
        self.augment = augment

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        # Per-worker, per-call RNG: seeding off torch's dataloader seed keeps
        # workers decorrelated while remaining reproducible under torch.manual_seed
        rng = np.random.default_rng(torch.randint(0, 2**63 - 1, (1,)).item())

        hr = read_image_rgb(self.paths[idx])
        h, w = hr.shape[:2]
        gt = self.gt_size

        # Pad tiny images (DIV2K is large; this guards edge cases / smoke tests)
        if h < gt or w < gt:
            hr = cv2.copyMakeBorder(
                hr, 0, max(0, gt - h), 0, max(0, gt - w), cv2.BORDER_REFLECT
            )
            h, w = hr.shape[:2]

        top = int(rng.integers(0, h - gt + 1))
        left = int(rng.integers(0, w - gt + 1))
        hr = hr[top : top + gt, left : left + gt]

        if self.augment:
            if rng.random() < 0.5:
                hr = hr[:, ::-1]
            k = int(rng.integers(0, 4))
            if k:
                hr = np.rot90(hr, k)
        hr = np.ascontiguousarray(hr)

        lr = degrade(hr, self.config, rng)
        return {"lr": _to_tensor(lr), "hr": _to_tensor(hr)}


def make_smoke_dataset(root: str | Path, n: int = 4, size: int = 256) -> Path:
    """Write a few synthetic HR images so the training loop can be smoke-tested
    without downloading DIV2K."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    for i in range(n):
        # Smooth random fields + edges give the degradations something to chew on
        img = rng.random((size // 8, size // 8, 3)).astype(np.float32)
        img = cv2.resize(img, (size, size), interpolation=cv2.INTER_CUBIC)
        cv2.rectangle(img, (size // 4, size // 4), (3 * size // 4, 3 * size // 4),
                      (1.0, 1.0, 1.0), 2)
        img = np.clip(img, 0, 1)
        cv2.imwrite(str(root / f"smoke_{i:02d}.png"),
                    cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
    return root
