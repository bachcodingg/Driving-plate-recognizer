"""LocNet: custom CNN that regresses the 4 plate corners (shared localization stage).

Input 3 x 256 x 416. Six blocks of [Conv 3x3, BatchNorm, ReLU] x 2 + MaxPool 2x2 with
channels 32, 64, 96, 128, 192, 256; global average pooling; FC 256, Dropout 0.3, FC 8,
sigmoid -> corners (TL, TR, BR, BL) as x/W, y/H in [0, 1].

Written from scratch: no torchvision.models, no pretrained weights.
"""
from __future__ import annotations

import torch
from torch import nn


def conv_bn_relu(cin: int, cout: int) -> list[nn.Module]:
    return [nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True)]


class LocNet(nn.Module):
    def __init__(self, channels=(32, 64, 96, 128, 192, 256), dropout: float = 0.3):
        super().__init__()
        layers: list[nn.Module] = []
        cin = 3
        for cout in channels:
            layers += conv_bn_relu(cin, cout) + conv_bn_relu(cout, cout) + [nn.MaxPool2d(2)]
            cin = cout
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(cin, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, 8),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.head(self.pool(self.features(x))))


def corners_to_boxes(c: torch.Tensor) -> torch.Tensor:
    """(N, 8) normalized corners -> (N, 4) boxes x1, y1, x2, y2 (min/max of corners)."""
    xy = c.view(-1, 4, 2)
    return torch.cat([xy.min(dim=1).values, xy.max(dim=1).values], dim=1)


def batch_iou(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """IoU between matching rows of two (N, 4) box tensors."""
    lt = torch.max(a[:, :2], b[:, :2])
    rb = torch.min(a[:, 2:], b[:, 2:])
    inter = (rb - lt).clamp(min=0).prod(dim=1)
    area_a = (a[:, 2:] - a[:, :2]).clamp(min=0).prod(dim=1)
    area_b = (b[:, 2:] - b[:, :2]).clamp(min=0).prod(dim=1)
    return inter / (area_a + area_b - inter).clamp(min=1e-9)


def build_locnet(cfg: dict) -> LocNet:
    return LocNet(cfg["locnet"]["channels"], cfg["locnet"]["dropout"])
