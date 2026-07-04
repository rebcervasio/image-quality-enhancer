"""Synthetic degradation pipeline emphasizing motion and defocus blur.

This is the core of the project: the stock Real-ESRGAN degradation model
underweights strong motion blur, so we fine-tune on a pipeline where motion
and defocus blur dominate. All images are float32 RGB in [0, 1], HWC.

Pipeline order (matches real capture physics):
    blur (motion | defocus | anisotropic gaussian) -> downsample x4
    -> sensor noise -> JPEG compression
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Blur kernels
# ---------------------------------------------------------------------------


def motion_blur_kernel(
    kernel_size: int = 21,
    length: float | None = None,
    angle: float | None = None,
    jitter: float = 0.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Linear motion-blur kernel, optionally with a jittered trajectory.

    A straight camera/object motion of `length` pixels at `angle` radians.
    With jitter > 0 the trajectory becomes a noisy walk around that line,
    which mimics handshake rather than pure linear motion.
    """
    rng = rng or np.random.default_rng()
    length = float(rng.uniform(kernel_size * 0.3, kernel_size * 0.95)) if length is None else length
    angle = float(rng.uniform(0, math.pi)) if angle is None else angle

    kernel = np.zeros((kernel_size, kernel_size), dtype=np.float32)
    center = (kernel_size - 1) / 2
    n_steps = max(int(length * 4), 2)
    dx, dy = math.cos(angle), math.sin(angle)
    for i in range(n_steps):
        t = (i / (n_steps - 1) - 0.5) * length
        x = center + t * dx
        y = center + t * dy
        if jitter > 0:
            x += rng.normal(0, jitter)
            y += rng.normal(0, jitter)
        xi, yi = int(round(x)), int(round(y))
        if 0 <= xi < kernel_size and 0 <= yi < kernel_size:
            kernel[yi, xi] += 1.0
    # Slight smoothing so the kernel is not a hard 1-px line
    kernel = cv2.GaussianBlur(kernel, (3, 3), 0.5)
    return kernel / kernel.sum()


def defocus_kernel(
    kernel_size: int = 21,
    radius: float | None = None,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Disk kernel approximating defocus (bokeh) blur, with soft AA edge."""
    rng = rng or np.random.default_rng()
    max_r = (kernel_size - 1) / 2
    radius = float(rng.uniform(1.5, max_r * 0.9)) if radius is None else radius

    ax = np.arange(kernel_size, dtype=np.float32) - (kernel_size - 1) / 2
    xx, yy = np.meshgrid(ax, ax)
    dist = np.sqrt(xx**2 + yy**2)
    # 1 inside the disk, linear falloff over one pixel at the rim
    kernel = np.clip(radius + 0.5 - dist, 0.0, 1.0).astype(np.float32)
    return kernel / kernel.sum()


def anisotropic_gaussian_kernel(
    kernel_size: int = 21,
    sigma_x: float | None = None,
    sigma_y: float | None = None,
    theta: float | None = None,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Rotated anisotropic Gaussian kernel (mild optical / atmospheric blur)."""
    rng = rng or np.random.default_rng()
    sigma_x = float(rng.uniform(0.6, 4.0)) if sigma_x is None else sigma_x
    sigma_y = float(rng.uniform(0.6, 4.0)) if sigma_y is None else sigma_y
    theta = float(rng.uniform(0, math.pi)) if theta is None else theta

    ax = np.arange(kernel_size, dtype=np.float32) - (kernel_size - 1) / 2
    xx, yy = np.meshgrid(ax, ax)
    ct, st = math.cos(theta), math.sin(theta)
    xr = ct * xx + st * yy
    yr = -st * xx + ct * yy
    kernel = np.exp(-0.5 * ((xr / sigma_x) ** 2 + (yr / sigma_y) ** 2))
    return (kernel / kernel.sum()).astype(np.float32)


# ---------------------------------------------------------------------------
# Full degradation
# ---------------------------------------------------------------------------


@dataclass
class DegradationConfig:
    """Probabilities and ranges for the blur-heavy degradation pipeline."""

    scale: int = 4
    kernel_size: int = 21
    # Blur-type probabilities (must sum to <= 1; remainder = no blur)
    p_motion: float = 0.45
    p_defocus: float = 0.25
    p_aniso_gauss: float = 0.20
    motion_jitter_prob: float = 0.5
    # Sensor noise (gaussian, sigma in [0,1] intensity units)
    noise_sigma_range: tuple[float, float] = (0.0, 0.04)
    gray_noise_prob: float = 0.3
    # JPEG
    jpeg_prob: float = 0.7
    jpeg_quality_range: tuple[int, int] = (40, 95)
    # Downsampling interpolation choices
    down_interps: tuple[int, ...] = field(
        default_factory=lambda: (cv2.INTER_AREA, cv2.INTER_LINEAR, cv2.INTER_CUBIC)
    )


def random_blur_kernel(
    cfg: DegradationConfig, rng: np.random.Generator
) -> np.ndarray | None:
    """Sample a blur kernel (or None for no blur) per the config probabilities."""
    u = rng.random()
    if u < cfg.p_motion:
        jitter = 0.5 if rng.random() < cfg.motion_jitter_prob else 0.0
        return motion_blur_kernel(cfg.kernel_size, jitter=jitter, rng=rng)
    u -= cfg.p_motion
    if u < cfg.p_defocus:
        return defocus_kernel(cfg.kernel_size, rng=rng)
    u -= cfg.p_defocus
    if u < cfg.p_aniso_gauss:
        return anisotropic_gaussian_kernel(cfg.kernel_size, rng=rng)
    return None


def add_gaussian_noise(
    img: np.ndarray, sigma: float, gray: bool, rng: np.random.Generator
) -> np.ndarray:
    if sigma <= 0:
        return img
    if gray:
        noise = rng.normal(0, sigma, img.shape[:2]).astype(np.float32)[..., None]
    else:
        noise = rng.normal(0, sigma, img.shape).astype(np.float32)
    return np.clip(img + noise, 0.0, 1.0)


def jpeg_compress(img: np.ndarray, quality: int) -> np.ndarray:
    """Round-trip float RGB [0,1] through JPEG at the given quality."""
    bgr = cv2.cvtColor((img * 255.0).round().astype(np.uint8), cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        return img
    bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


def degrade(
    hr: np.ndarray,
    cfg: DegradationConfig | None = None,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """HR float RGB [0,1] -> degraded LR at 1/cfg.scale resolution."""
    cfg = cfg or DegradationConfig()
    rng = rng or np.random.default_rng()

    img = hr
    kernel = random_blur_kernel(cfg, rng)
    if kernel is not None:
        img = cv2.filter2D(img, -1, kernel, borderType=cv2.BORDER_REFLECT)

    h, w = img.shape[:2]
    interp = cfg.down_interps[rng.integers(len(cfg.down_interps))]
    img = cv2.resize(img, (w // cfg.scale, h // cfg.scale), interpolation=interp)

    sigma = float(rng.uniform(*cfg.noise_sigma_range))
    img = add_gaussian_noise(img, sigma, rng.random() < cfg.gray_noise_prob, rng)

    if rng.random() < cfg.jpeg_prob:
        img = jpeg_compress(img, int(rng.integers(*cfg.jpeg_quality_range)))

    return np.clip(img, 0.0, 1.0).astype(np.float32)
