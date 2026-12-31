"""Model A: CRNN recognizer (deep learning, segmentation-free).

Input 3 x 48 x 160 warped plate.
CNN: 4 conv blocks (64, 128, 256, 256 channels, BatchNorm, ReLU). The first two pools halve
height and width, the last two halve height only, so width stays ~40 time steps.
A final (3, 1) max-pool collapses the remaining height to 1.
Sequence: 2-layer BiLSTM, 128 hidden units per direction (or a conv-only ablation).
Head: Linear to the country's characters + CTC blank at index 0 (China: 67 + 1), trained with nn.CTCLoss.

`MultiHeadRecognizer` is the fallback / ablation: same CNN, 7 parallel softmax heads.

Every layer is written here; no torchvision.models and no pretrained weights.
"""
from __future__ import annotations

import torch
from torch import nn

from ..countries import get_profile
from ..data.charset import NUM_CLASSES, PLATE_LEN


def block(cin: int, cout: int, pool: tuple[int, int]) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(pool, pool),
    )


class ConvBackbone(nn.Module):
    """48 x 160 -> 256 x 1 x 40 feature map."""

    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(
            block(3, 64, (2, 2)),      # 24 x 80
            block(64, 128, (2, 2)),    # 12 x 40
            block(128, 256, (2, 1)),   # 6 x 40
            block(256, 256, (2, 1)),   # 3 x 40
            nn.MaxPool2d((3, 1)),      # 1 x 40
        )
        self.out_channels = 256

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x)


class CRNN(nn.Module):
    def __init__(self, num_classes: int = NUM_CLASSES, hidden: int = 128, use_lstm: bool = True):
        super().__init__()
        self.cnn = ConvBackbone()
        c = self.cnn.out_channels
        self.use_lstm = use_lstm
        if use_lstm:
            self.rnn = nn.LSTM(c, hidden, num_layers=2, bidirectional=True, batch_first=True, dropout=0.1)
            feat = 2 * hidden
        else:  # conv-only ablation: local context from a 1-D conv instead of a BiLSTM
            self.rnn = nn.Sequential(nn.Conv1d(c, 2 * hidden, 3, padding=1), nn.ReLU(inplace=True))
            feat = 2 * hidden
        self.fc = nn.Linear(feat, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns log-probabilities (N, T, C)."""
        f = self.cnn(x).squeeze(2)            # N, C, T
        if self.use_lstm:
            seq, _ = self.rnn(f.transpose(1, 2))  # N, T, 2H
        else:
            seq = self.rnn(f).transpose(1, 2)
        return self.fc(seq).log_softmax(dim=-1)


class MultiHeadRecognizer(nn.Module):
    """Fixed-length fallback: one softmax head per plate position."""

    def __init__(self, num_classes: int = NUM_CLASSES, length: int = PLATE_LEN, hidden: int = 256):
        super().__init__()
        self.cnn = ConvBackbone()
        self.shared = nn.Sequential(nn.Flatten(), nn.Linear(self.cnn.out_channels * 40, hidden),
                                    nn.ReLU(inplace=True), nn.Dropout(0.3))
        self.heads = nn.ModuleList(nn.Linear(hidden, num_classes) for _ in range(length))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns log-probabilities (N, L, C), one row per position."""
        h = self.shared(self.cnn(x))
        return torch.stack([head(h) for head in self.heads], dim=1).log_softmax(dim=-1)


def build_recognizer(cfg: dict) -> nn.Module:
    c = cfg["crnn"]
    if c["head"] == "multihead":
        return MultiHeadRecognizer()
    return CRNN(get_profile(cfg.get("country")).num_classes, hidden=c["lstm_hidden"], use_lstm=c["use_lstm"])


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def model_size_mb(model: nn.Module) -> float:
    return sum(p.numel() * p.element_size() for p in model.parameters()) / 2**20
