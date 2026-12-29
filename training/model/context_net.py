"""MultiStreamWaveletNet with a trainable residual context branch before pooling.

The historical model remains unchanged so its saved runs stay reproducible.
"""
import torch
from torch import nn
from torch.nn import functional as F

from .MBC import MultiStreamWaveletNet, LightweightSpatialContextBlock


ARCHITECTURE = 'MultiStreamWaveletNetContextV1'
CONTEXT_SPEC = {
    'position': 'after stream fusion, before attention pooling',
    'downsample_stride': 2,
    'kernel_size': 3,
    'dilation': 8,
    'dropout': 0.1,
    'residual_scale_init': 0.1,
    'residual_scale_trainable': True,
    'upsample': 'bilinear to input feature size, align_corners=False',
}


class DeepResidualContext(nn.Module):
    """Learn coarse spatial context and add it to the original fused features."""

    def __init__(self, channels):
        super().__init__()
        self.down = nn.Sequential(
            nn.Conv2d(channels, channels, 3, stride=2, padding=1,
                      groups=channels, bias=False),
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        self.context = LightweightSpatialContextBlock(
            channels, kernel_size=3, dilation=8, dropout=0.1)
        # Nonzero initialization lets branch weights receive gradients immediately.
        self.scale = nn.Parameter(torch.tensor(0.1))
        for layer in self.modules():
            if isinstance(layer, nn.Conv2d):
                nn.init.kaiming_normal_(layer.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(layer, nn.BatchNorm2d):
                nn.init.ones_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, features):
        context = self.context(self.down(features))
        context = F.interpolate(context, size=features.shape[-2:],
                                mode='bilinear', align_corners=False)
        return features + self.scale * context


class MultiStreamWaveletNetContext(MultiStreamWaveletNet):
    """One end-to-end network for reference and degraded images, no frozen layers."""

    def __init__(self, in_channels=3, embed_dim=128, num_classes=2, dropout=0.2):
        super().__init__(in_channels, embed_dim, num_classes, dropout)
        # Reuse the original forward/embedding interface. Earlier fusion weights
        # retain their names; strict loading rejects old checkpoints lacking this branch.
        self.stream_fuse.add_module('context', DeepResidualContext(embed_dim))
