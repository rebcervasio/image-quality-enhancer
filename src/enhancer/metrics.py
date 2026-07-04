"""PSNR / SSIM / LPIPS metrics.

PSNR and SSIM are implemented here (SSIM follows Wang et al. 2004 with the
standard 11x11 Gaussian window, computed per channel and averaged). LPIPS
wraps the `lpips` package (AlexNet backbone) and is loaded lazily so that
train/infer don't need it installed.

All functions take float RGB images in [0, 1], HWC numpy arrays.
"""

from __future__ import annotations

import cv2
import numpy as np


def psnr(img1: np.ndarray, img2: np.ndarray, crop_border: int = 4) -> float:
    if crop_border > 0:
        img1 = img1[crop_border:-crop_border, crop_border:-crop_border]
        img2 = img2[crop_border:-crop_border, crop_border:-crop_border]
    mse = np.mean((img1.astype(np.float64) - img2.astype(np.float64)) ** 2)
    if mse == 0:
        return float("inf")
    return float(10.0 * np.log10(1.0 / mse))


def _ssim_channel(img1: np.ndarray, img2: np.ndarray) -> float:
    c1 = (0.01) ** 2
    c2 = (0.03) ** 2
    kernel = cv2.getGaussianKernel(11, 1.5)
    window = kernel @ kernel.T

    mu1 = cv2.filter2D(img1, -1, window)[5:-5, 5:-5]
    mu2 = cv2.filter2D(img2, -1, window)[5:-5, 5:-5]
    mu1_sq, mu2_sq, mu1_mu2 = mu1**2, mu2**2, mu1 * mu2
    sigma1_sq = cv2.filter2D(img1**2, -1, window)[5:-5, 5:-5] - mu1_sq
    sigma2_sq = cv2.filter2D(img2**2, -1, window)[5:-5, 5:-5] - mu2_sq
    sigma12 = cv2.filter2D(img1 * img2, -1, window)[5:-5, 5:-5] - mu1_mu2

    ssim_map = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / (
        (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    )
    return float(ssim_map.mean())


def ssim(img1: np.ndarray, img2: np.ndarray, crop_border: int = 4) -> float:
    if crop_border > 0:
        img1 = img1[crop_border:-crop_border, crop_border:-crop_border]
        img2 = img2[crop_border:-crop_border, crop_border:-crop_border]
    img1 = img1.astype(np.float64)
    img2 = img2.astype(np.float64)
    return float(np.mean([_ssim_channel(img1[..., c], img2[..., c]) for c in range(img1.shape[2])]))


class LPIPSMetric:
    """Lazy LPIPS wrapper (lower is better). Requires the `lpips` package."""

    def __init__(self, net: str = "alex", device: str = "cpu"):
        import lpips
        import torch

        self._torch = torch
        self.device = device
        self.model = lpips.LPIPS(net=net, verbose=False).to(device).eval()

    def __call__(self, img1: np.ndarray, img2: np.ndarray) -> float:
        torch = self._torch

        def prep(img: np.ndarray) -> "torch.Tensor":
            t = torch.from_numpy(img.transpose(2, 0, 1)).unsqueeze(0).float()
            return (t * 2 - 1).to(self.device)  # lpips expects [-1, 1]

        with torch.no_grad():
            return float(self.model(prep(img1), prep(img2)).item())
