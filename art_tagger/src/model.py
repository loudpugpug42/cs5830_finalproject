"""Step 6: model definitions.

  resnet50, convnext_tiny, efficientnet_b0
      torchvision ImageNet-pretrained CNNs; the ImageNet classifier is
      replaced by a new Linear(features, n_tags) layer.
  small_cnn
      a compact CNN trained from scratch (no pretraining), as a comparison
      point for what ImageNet pretraining contributes.

Every model returns one logit per tag. `model.head` is the new classifier,
so training can give it a higher learning rate than the pretrained backbone.
"""

from __future__ import annotations

import torch
import torchvision.models as tvm
from torch import nn

PRETRAINED = {
    # name: (constructor, weights, attribute path of the ImageNet classifier)
    "resnet50": (tvm.resnet50, tvm.ResNet50_Weights.IMAGENET1K_V2, "fc"),
    "convnext_tiny": (tvm.convnext_tiny, tvm.ConvNeXt_Tiny_Weights.IMAGENET1K_V1, "classifier.2"),
    "efficientnet_b0": (tvm.efficientnet_b0, tvm.EfficientNet_B0_Weights.IMAGENET1K_V1, "classifier.1"),
}
MODELS = sorted(PRETRAINED) + ["small_cnn"]


class SmallCNN(nn.Module):
    """VGG-style CNN for training from scratch.

    Five stages of [3x3 conv, BatchNorm, ReLU] x 2 followed by 2x2 max-pooling
    (32 -> 512 channels; a 224x304 input shrinks to 7x9), then global average
    pooling, dropout and a linear classifier. About 4.7M parameters, versus
    25M for ResNet-50.
    """

    def __init__(self, n_tags: int, widths=(32, 64, 128, 256, 512), dropout: float = 0.3):
        super().__init__()
        layers, c_in = [], 3
        for c in widths:
            for _ in range(2):
                layers += [nn.Conv2d(c_in, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True)]
                c_in = c
            layers.append(nn.MaxPool2d(2))
        self.features = nn.Sequential(*layers)
        self.pool = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout))
        self.head = nn.Linear(c_in, n_tags)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.pool(self.features(x)))


class PretrainedTagger(nn.Module):
    """torchvision backbone with its ImageNet classifier swapped for `head`."""

    def __init__(self, name: str, n_tags: int, pretrained: bool = True):
        super().__init__()
        ctor, weights, path = PRETRAINED[name]
        self.backbone = ctor(weights=weights if pretrained else None)
        *parents, last = path.split(".")
        parent = self.backbone
        for p in parents:
            parent = getattr(parent, p)
        old = getattr(parent, last)
        setattr(parent, last, nn.Identity())
        self.head = nn.Linear(old.in_features, n_tags)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x))


def build_model(name: str, n_tags: int, prior: torch.Tensor | None = None) -> nn.Module:
    """Model with one logit per tag.

    prior: training-set prevalence per tag. If given, the head's bias starts at
    logit(prior), so the untrained model already predicts base rates. Without
    this, the first steps are spent pushing ~370 sigmoid outputs from 0.5 down
    towards ~0.03, which gives large, noisy gradients to the pretrained layers.
    """
    model = SmallCNN(n_tags) if name == "small_cnn" else PretrainedTagger(name, n_tags)
    if prior is not None:
        with torch.no_grad():
            model.head.bias.copy_(torch.logit(prior.clamp(1e-4, 1 - 1e-4)))
    return model


def param_groups(model: nn.Module, lr_backbone: float, lr_head: float, weight_decay: float) -> list[dict]:
    """AdamW groups: separate learning rates for head and backbone; no weight
    decay on biases and normalisation weights (standard practice)."""
    groups = {(h, d): [] for h in (True, False) for d in (True, False)}
    head_ids = {id(p) for p in model.head.parameters()}
    for p in model.parameters():
        if p.requires_grad:
            groups[(id(p) in head_ids, p.ndim > 1)].append(p)
    return [
        {"params": ps, "lr": lr_head if is_head else lr_backbone, "weight_decay": weight_decay if decay else 0.0,
         "name": ("head" if is_head else "backbone") + ("" if decay else "_no_decay")}
        for (is_head, decay), ps in groups.items() if ps
    ]
