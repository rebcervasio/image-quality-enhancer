# Image Quality Enhancer

**4× super-resolution + deblurring for blurry, low-resolution photos.**
An RRDBNet (Real-ESRGAN) generator fine-tuned on a **custom degradation pipeline that emphasizes motion and defocus blur** — the failure mode the stock model underweights.

> 🔗 **Live demo:** _coming soon (Hugging Face Spaces)_

<!-- TODO: hero before/after image here -->

## Why this exists

Off-the-shelf Real-ESRGAN is excellent on generic low-quality images, but its synthetic degradation model underrepresents strong motion blur, so handshake- and movement-blurred photos are restored poorly. This project:

1. **Builds a blur-heavy degradation pipeline from scratch** ([degradations.py](src/enhancer/degradations.py)) — jittered motion-trajectory kernels, defocus disk kernels, anisotropic Gaussians, then ↓4 downsampling, sensor noise, and JPEG compression.
2. **Fine-tunes the generator only** (no GAN instability) with `L1 + VGG19 perceptual` loss on DIV2K, degraded on-the-fly.
3. **Proves the improvement with metrics** — PSNR / SSIM / LPIPS of bicubic vs. stock vs. fine-tuned on a blur-heavy validation set.

All data, loss, metric, training, and inference code is hand-written; only the RRDBNet architecture definition and pretrained weights come from [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) (BSD-3-Clause, credited in-file).

## Results

<!-- TODO after Day 2 training: metrics table + training curves + gallery -->

| method | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|---|---|---|---|
| bicubic ×4 | _tbd_ | _tbd_ | _tbd_ |
| stock Real-ESRGAN | _tbd_ | _tbd_ | _tbd_ |
| **fine-tuned (ours)** | _tbd_ | _tbd_ | _tbd_ |

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Enhance an image with stock weights (auto-downloads ~64 MB)
cd src && python -m enhancer.infer --input ../photo.jpg

# Sanity-check the training loop on CPU (no dataset needed)
python -m enhancer.train --smoke-test

# Full fine-tune (GPU): see notebooks/train_colab.ipynb
bash ../scripts/download_data.sh
PYTHONPATH=src python -m enhancer.train --data-dir data/DIV2K_train_HR \
    --pretrained weights/RealESRGAN_x4plus.pth --iters 30000

# Web demo
python app/app.py
```

## Repo layout

```
src/enhancer/
├── archs/rrdbnet.py   # RRDBNet ×4 generator (adapted from Real-ESRGAN, credited)
├── degradations.py    # motion/defocus blur kernel synthesis + degradation pipeline
├── dataset.py         # DIV2K dataset with on-the-fly degradation
├── losses.py          # L1 + VGG19 perceptual loss
├── metrics.py         # PSNR / SSIM / LPIPS
├── train.py           # AMP, cosine LR, checkpointing, TensorBoard
└── infer.py           # tiled inference for large images / CPU
scripts/               # data download, evaluation table
notebooks/             # Colab training driver
app/                   # Gradio demo (before/after slider)
```

## Training recipe

- Generator-only fine-tuning from `RealESRGAN_x4plus.pth` — no adversarial loss (stable in a short schedule; perceptual loss keeps outputs sharp).
- `L1 (×1) + VGG19 perceptual (×1)`, Adam, LR `2e-5` cosine-annealed, ~30k iterations of 128 px HR crops, batch 8, AMP — a few hours on a Colab T4.
- Degradations sampled per crop: 45% motion blur (half with trajectory jitter), 25% defocus, 20% anisotropic Gaussian, 10% no blur; then random-interp ↓4, Gaussian noise (σ ≤ 0.04), JPEG (q 40–95, p=0.7).

## Limitations

- ×4 scale only; extreme blur (kernel > 21 px at HR scale) remains out of distribution.
- Face-specific restoration is out of scope (no GFPGAN-style face prior).
- CPU inference on large images is tiled and capped at 1024 px long edge in the demo.
