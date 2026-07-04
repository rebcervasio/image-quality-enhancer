"""Losses for generator-only fine-tuning: L1 + VGG19 perceptual.

The perceptual loss uses pre-activation VGG19 conv features with the same
layer weighting as Real-ESRGAN (conv1_2, conv2_2, conv3_4, conv4_4, conv5_4
weighted 0.1/0.1/1/1/1), computed on ImageNet-normalized inputs.
"""

from __future__ import annotations

import torch
from torch import nn

# torchvision.features indices of pre-activation convs -> loss weight
VGG_LAYER_WEIGHTS = {2: 0.1, 7: 0.1, 16: 1.0, 25: 1.0, 34: 1.0}

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class VGGPerceptualLoss(nn.Module):
    def __init__(self, layer_weights: dict[int, float] | None = None):
        super().__init__()
        from torchvision.models import VGG19_Weights, vgg19

        self.layer_weights = layer_weights or dict(VGG_LAYER_WEIGHTS)
        max_idx = max(self.layer_weights)
        features = vgg19(weights=VGG19_Weights.IMAGENET1K_V1).features[: max_idx + 1]
        self.features = features.eval()
        for p in self.features.parameters():
            p.requires_grad_(False)
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))
        self.criterion = nn.L1Loss()

    def _extract(self, x: torch.Tensor) -> dict[int, torch.Tensor]:
        x = (x - self.mean) / self.std
        feats = {}
        for idx, layer in enumerate(self.features):
            x = layer(x)
            if idx in self.layer_weights:
                feats[idx] = x
        return feats

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_feats = self._extract(pred)
        with torch.no_grad():
            target_feats = self._extract(target)
        loss = pred.new_zeros(())
        for idx, weight in self.layer_weights.items():
            loss = loss + weight * self.criterion(pred_feats[idx], target_feats[idx])
        return loss


class CombinedLoss(nn.Module):
    """total = l1_weight * L1 + perceptual_weight * VGG (if enabled)."""

    def __init__(
        self,
        l1_weight: float = 1.0,
        perceptual_weight: float = 1.0,
        use_perceptual: bool = True,
    ):
        super().__init__()
        self.l1_weight = l1_weight
        self.perceptual_weight = perceptual_weight
        self.l1 = nn.L1Loss()
        self.perceptual = VGGPerceptualLoss() if use_perceptual else None

    def forward(
        self, pred: torch.Tensor, target: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, float]]:
        l1 = self.l1(pred, target)
        total = self.l1_weight * l1
        logs = {"loss/l1": l1.item()}
        if self.perceptual is not None:
            percep = self.perceptual(pred, target)
            total = total + self.perceptual_weight * percep
            logs["loss/perceptual"] = percep.item()
        logs["loss/total"] = total.item()
        return total, logs
