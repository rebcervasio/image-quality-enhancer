"""Gradio demo: upload a blurry / low-res photo, get the enhanced version.

Runs on Hugging Face Spaces free CPU tier: inputs are capped at MAX_SIDE
pixels on the long edge and inference is tiled to bound memory.

Set the WEIGHTS env var to a local checkpoint path, or MODEL_REPO/MODEL_FILE
to pull the fine-tuned checkpoint from the HF Hub; falls back to stock
RealESRGAN_x4plus weights.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from enhancer.archs.rrdbnet import download_stock_weights, load_rrdbnet  # noqa: E402
from enhancer.infer import enhance  # noqa: E402

MAX_SIDE = 1024  # long-edge cap keeps CPU latency tolerable
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def resolve_weights() -> str:
    if os.environ.get("WEIGHTS"):
        return os.environ["WEIGHTS"]
    repo, filename = os.environ.get("MODEL_REPO"), os.environ.get("MODEL_FILE")
    if repo and filename:
        from huggingface_hub import hf_hub_download
        return hf_hub_download(repo_id=repo, filename=filename)
    return download_stock_weights("weights/RealESRGAN_x4plus.pth")


MODEL = load_rrdbnet(resolve_weights(), device=DEVICE)


def run(image: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    if image is None:
        raise gr.Error("Please upload an image first.")
    img = image.astype(np.float32) / 255.0
    if max(img.shape[:2]) > MAX_SIDE:
        s = MAX_SIDE / max(img.shape[:2])
        img = cv2.resize(img, (round(img.shape[1] * s), round(img.shape[0] * s)),
                         interpolation=cv2.INTER_AREA)
        gr.Info(f"Large input downscaled to {img.shape[1]}x{img.shape[0]} before enhancing.")

    out = enhance(img, MODEL, device=DEVICE, tile=256)
    before = (cv2.resize(img, (out.shape[1], out.shape[0]),
                         interpolation=cv2.INTER_NEAREST) * 255).astype(np.uint8)
    after = (out * 255).round().astype(np.uint8)
    return before, after


with gr.Blocks(title="Image Quality Enhancer") as demo:
    gr.Markdown(
        "# Image Quality Enhancer\n"
        "4× super-resolution + deblurring — RRDBNet fine-tuned on a custom "
        "motion/defocus-blur degradation pipeline. Upload a blurry or "
        "low-resolution photo and drag the slider to compare."
    )
    with gr.Row():
        inp = gr.Image(label="Input image", type="numpy")
        out = gr.ImageSlider(label="Before / After (drag the slider)")
    btn = gr.Button("Enhance", variant="primary")
    btn.click(run, inputs=inp, outputs=out)

    examples_dir = Path(__file__).parent / "examples"
    if examples_dir.is_dir():
        gr.Examples(
            examples=[str(p) for p in sorted(examples_dir.iterdir())],
            inputs=inp,
        )

if __name__ == "__main__":
    demo.launch()
