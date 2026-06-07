"""
FBPConvNet — PyTorch implementation.

Ref: Jin et al., "Deep Convolutional Neural Network for Inverse Problems
     in Imaging", IEEE TIP, 2017.
Based on: https://github.com/jonzhaocn/fbpconvnet_pytorch

Architecture:
  Encoder: 64→128→256→512→1024  (Conv+BN+ReLU ×2, MaxPool)
  Decoder: ConvTranspose + skip-concat + Conv+BN+ReLU
  Output: 1×1 Conv → residual, final = input + residual
"""
import torch
import torch.nn as nn


class FBPConvNet(nn.Module):
    """
    U-Net variant from the FBPConvNet paper.

    - 4 encoder stages (64→128→256→512→1024)
    - 4 decoder stages with transposed convolutions and skip connections
    - Residual output: y = x + f(x)
    - Weight init: N(0, 0.01), bias=0
    """

    def __init__(self, in_channels=1, out_channels=1):
        super().__init__()
        k = 3; p = k // 2

        # ---- Encoder ----
        self.enc1 = nn.Sequential(
            self._conv(in_channels, 64, k, p, bn=True, relu=True),
            self._conv(64, 64, k, p, bn=True, relu=True),
            self._conv(64, 64, k, p, bn=True, relu=True),
        )
        self.enc2 = nn.Sequential(
            nn.MaxPool2d(2),
            self._conv(64, 128, k, p, bn=True, relu=True),
            self._conv(128, 128, k, p, bn=True, relu=True),
        )
        self.enc3 = nn.Sequential(
            nn.MaxPool2d(2),
            self._conv(128, 256, k, p, bn=True, relu=True),
            self._conv(256, 256, k, p, bn=True, relu=True),
        )
        self.enc4 = nn.Sequential(
            nn.MaxPool2d(2),
            self._conv(256, 512, k, p, bn=True, relu=True),
            self._conv(512, 512, k, p, bn=True, relu=True),
        )

        # ---- Bottleneck ----
        self.bottleneck = nn.Sequential(
            nn.MaxPool2d(2),
            self._conv(512, 1024, k, p, bn=True, relu=True),
            self._conv(1024, 1024, k, p, bn=True, relu=True),
            self._convt(1024, 512, k, stride=2, padding=p, output_padding=1,
                        bn=True, relu=True),
        )

        # ---- Decoder ----
        self.dec4 = nn.Sequential(
            self._conv(1024, 512, k, p, bn=True, relu=True),  # 512(skip)+512(up)
            self._conv(512, 512, k, p, bn=True, relu=True),
            self._convt(512, 256, k, stride=2, padding=p, output_padding=1,
                        bn=True, relu=True),
        )
        self.dec3 = nn.Sequential(
            self._conv(512, 256, k, p, bn=True, relu=True),  # 256+256
            self._conv(256, 256, k, p, bn=True, relu=True),
            self._convt(256, 128, k, stride=2, padding=p, output_padding=1,
                        bn=True, relu=True),
        )
        self.dec2 = nn.Sequential(
            self._conv(256, 128, k, p, bn=True, relu=True),  # 128+128
            self._conv(128, 128, k, p, bn=True, relu=True),
            self._convt(128, 64, k, stride=2, padding=p, output_padding=1,
                        bn=True, relu=True),
        )

        # ---- Output block ----
        self.dec1 = nn.Sequential(
            self._conv(128, 64, k, p, bn=True, relu=True),   # 64+64
            self._conv(64, 64, k, p, bn=True, relu=True),
            self._conv(64, out_channels, kernel=1, pad=0, bn=False, relu=False),
        )

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)

        b = self.bottleneck(e4)

        d4 = self.dec4(torch.cat([e4, b], dim=1))
        d3 = self.dec3(torch.cat([e3, d4], dim=1))
        d2 = self.dec2(torch.cat([e2, d3], dim=1))
        d1 = self.dec1(torch.cat([e1, d2], dim=1))

        return x + d1   # residual learning

    @staticmethod
    def _conv(in_ch, out_ch, kernel, pad, bn, relu):
        layers = []
        c = nn.Conv2d(in_ch, out_ch, kernel, padding=pad)
        nn.init.normal_(c.weight, 0, 0.01)
        nn.init.constant_(c.bias, 0)
        layers.append(c)
        if bn:
            b = nn.BatchNorm2d(out_ch)
            nn.init.constant_(b.weight, 1)
            nn.init.constant_(b.bias, 0)
            layers.append(b)
        if relu:
            layers.append(nn.ReLU(inplace=True))
        return nn.Sequential(*layers) if len(layers) > 1 else layers[0]

    @staticmethod
    def _convt(in_ch, out_ch, kernel, stride, padding, output_padding, bn, relu):
        layers = []
        c = nn.ConvTranspose2d(in_ch, out_ch, kernel, stride=stride,
                                padding=padding, output_padding=output_padding)
        nn.init.normal_(c.weight, 0, 0.01)
        nn.init.constant_(c.bias, 0)
        layers.append(c)
        if bn:
            b = nn.BatchNorm2d(out_ch)
            nn.init.constant_(b.weight, 1)
            nn.init.constant_(b.bias, 0)
            layers.append(b)
        if relu:
            layers.append(nn.ReLU(inplace=True))
        return nn.Sequential(*layers) if len(layers) > 1 else layers[0]
