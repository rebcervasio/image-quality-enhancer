"""RRDBNet generator architecture (ESRGAN / Real-ESRGAN).

Adapted from the official Real-ESRGAN / BasicSR implementation
(https://github.com/xinntao/Real-ESRGAN, BSD-3-Clause license) so that the
pretrained ``RealESRGAN_x4plus.pth`` weights load without key remapping.
Everything else in this repo (data, losses, training, inference) is written
from scratch.
"""

from __future__ import annotations

import os
import urllib.request

import torch
from torch import nn
from torch.nn import functional as F

STOCK_WEIGHTS_URL = (
    "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/"
    "RealESRGAN_x4plus.pth"
)


def pixel_unshuffle(x: torch.Tensor, scale: int) -> torch.Tensor:
    """Rearrange spatial blocks into channels (inverse of pixel shuffle)."""
    b, c, h, w = x.shape
    assert h % scale == 0 and w % scale == 0
    x = x.view(b, c, h // scale, scale, w // scale, scale)
    return x.permute(0, 1, 3, 5, 2, 4).reshape(b, c * scale**2, h // scale, w // scale)


def _default_init_weights(modules, scale: float = 0.1) -> None:
    for m in modules:
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, a=0, mode="fan_in")
            m.weight.data *= scale
            if m.bias is not None:
                m.bias.data.zero_()


class ResidualDenseBlock(nn.Module):
    """Dense block of 5 convs with local residual scaling."""

    def __init__(self, num_feat: int = 64, num_grow_ch: int = 32):
        super().__init__()
        self.conv1 = nn.Conv2d(num_feat, num_grow_ch, 3, 1, 1)
        self.conv2 = nn.Conv2d(num_feat + num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv3 = nn.Conv2d(num_feat + 2 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv4 = nn.Conv2d(num_feat + 3 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv5 = nn.Conv2d(num_feat + 4 * num_grow_ch, num_feat, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)
        _default_init_weights(
            [self.conv1, self.conv2, self.conv3, self.conv4, self.conv5]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
        x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
        x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
        x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
        return x5 * 0.2 + x


class RRDB(nn.Module):
    """Residual-in-Residual Dense Block (3 dense blocks + residual scaling)."""

    def __init__(self, num_feat: int, num_grow_ch: int = 32):
        super().__init__()
        self.rdb1 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb2 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb3 = ResidualDenseBlock(num_feat, num_grow_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.rdb3(self.rdb2(self.rdb1(x)))
        return out * 0.2 + x


class RRDBNet(nn.Module):
    """RRDBNet ×4 generator (16.7M params for the x4plus configuration)."""

    def __init__(
        self,
        num_in_ch: int = 3,
        num_out_ch: int = 3,
        scale: int = 4,
        num_feat: int = 64,
        num_block: int = 23,
        num_grow_ch: int = 32,
    ):
        super().__init__()
        self.scale = scale
        if scale == 2:
            num_in_ch = num_in_ch * 4
        elif scale == 1:
            num_in_ch = num_in_ch * 16
        self.conv_first = nn.Conv2d(num_in_ch, num_feat, 3, 1, 1)
        self.body = nn.Sequential(
            *[RRDB(num_feat, num_grow_ch) for _ in range(num_block)]
        )
        self.conv_body = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        # ×4 upsampling: two nearest-neighbor ×2 steps, each followed by a conv
        self.conv_up1 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_hr = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.scale == 2:
            feat = pixel_unshuffle(x, scale=2)
        elif self.scale == 1:
            feat = pixel_unshuffle(x, scale=4)
        else:
            feat = x
        feat = self.conv_first(feat)
        feat = feat + self.conv_body(self.body(feat))
        feat = self.lrelu(self.conv_up1(F.interpolate(feat, scale_factor=2, mode="nearest")))
        feat = self.lrelu(self.conv_up2(F.interpolate(feat, scale_factor=2, mode="nearest")))
        return self.conv_last(self.lrelu(self.conv_hr(feat)))


def download_stock_weights(dest: str) -> str:
    """Download the stock RealESRGAN_x4plus checkpoint if not present."""
    if not os.path.isfile(dest):
        os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
        print(f"Downloading stock weights to {dest} ...")
        urllib.request.urlretrieve(STOCK_WEIGHTS_URL, dest)
    return dest


def load_rrdbnet(
    weights_path: str | None = None,
    device: str | torch.device = "cpu",
    scale: int = 4,
) -> RRDBNet:
    """Build an RRDBNet and load a checkpoint.

    Accepts either an upstream Real-ESRGAN checkpoint (``params_ema`` /
    ``params`` dict) or a raw state dict saved by our ``train.py``.
    """
    model = RRDBNet(scale=scale)
    if weights_path is not None:
        state = torch.load(weights_path, map_location="cpu", weights_only=True)
        for key in ("params_ema", "params", "state_dict", "model"):
            if key in state:
                state = state[key]
                break
        model.load_state_dict(state, strict=True)
    return model.to(device).eval()
