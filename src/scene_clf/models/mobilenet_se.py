from __future__ import annotations

import torch
from torch import nn

from .base import ImageClassifier


class DepthwiseSeparableConv(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
    ) -> None:
        super().__init__()

        self.depthwise = nn.Sequential(
            nn.Conv2d(
                in_channels,
                in_channels,
                kernel_size=3,
                stride=stride,
                padding=1,
                groups=in_channels,
                bias=False,
            ),
            nn.BatchNorm2d(in_channels),
            nn.ReLU6(inplace=True),
        )

        self.pointwise = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=1,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU6(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.depthwise(x)
        x = self.pointwise(x)
        return x


class SEBlock(nn.Module):
    def __init__(
        self,
        channels: int,
        reduction: int = 4,
    ) -> None:
        super().__init__()

        reduced_channels = max(channels // reduction, 1)

        self.squeeze = nn.AdaptiveAvgPool2d(1)

        self.excitation = nn.Sequential(
            nn.Linear(channels, reduced_channels),
            nn.ReLU(inplace=True),
            nn.Linear(reduced_channels, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, channels, _, _ = x.shape

        weights = self.squeeze(x)
        weights = weights.view(batch_size, channels)
        weights = self.excitation(weights)
        weights = weights.view(batch_size, channels, 1, 1)

        return x * weights


class MobileNetSEBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        use_se: bool = True,
    ) -> None:
        super().__init__()

        self.conv = DepthwiseSeparableConv(
            in_channels=in_channels,
            out_channels=out_channels,
            stride=stride,
        )

        self.se = (
            SEBlock(out_channels)
            if use_se
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = self.se(x)
        return x


class MobileNetSE(ImageClassifier):
    def __init__(
        self,
        num_classes: int = 11,
        base_channels: int = 32,
        dropout: float = 0.3,
        use_se: bool = True,
    ) -> None:
        super().__init__(num_classes)

        self.stem = nn.Sequential(
            nn.Conv2d(
                3,
                base_channels,
                kernel_size=3,
                stride=2,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(base_channels),
            nn.ReLU6(inplace=True),
        )

        # (in_channels, out_channels, stride) for each block
        block_config = [
            (base_channels, 32, 1),
            (32, 64, 2),
            (64, 64, 1),
            (64, 128, 2),
            (128, 128, 1),
            (128, 256, 2),
            (256, 256, 1),
            (256, 512, 2),
            (512, 512, 1),
        ]

        self.features = nn.Sequential(
            *[
                MobileNetSEBlock(in_ch, out_ch, stride, use_se)
                for in_ch, out_ch, stride in block_config
            ]
        )

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.features(x)
        x = self.classifier(x)
        return x