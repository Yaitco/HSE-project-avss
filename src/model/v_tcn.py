"""
Residual temporal convolutions for trainable visual feature refinement.
"""

import torch
from torch import nn


class VTCNBlock(nn.Module):
    """
    Refine visual features with residual depthwise and pointwise convolutions.
    """

    def __init__(self, channels: int = 512):
        """
        Configure the visual feature block.

        Args:
            channels (int): Number of feature channels.
        """
        super().__init__()

        self.layers = nn.Sequential(
            nn.ReLU(),
            nn.BatchNorm1d(channels),
            nn.Conv1d(
                channels,
                channels,
                kernel_size=3,
                padding=1,
                groups=channels,
                bias=False,
            ),
            nn.PReLU(),
            nn.BatchNorm1d(channels),
            nn.Conv1d(channels, channels, kernel_size=1, bias=False),
        )

    def forward(self, H_v: torch.Tensor) -> torch.Tensor:
        """
        Process video features along the frame axis.

        Args:
            H_v (Tensor): Video features (B, channels, F).

        Returns:
            features (Tensor): Refined features (B, channels, F).
        """
        residual = H_v
        H_v = self.layers(H_v)
        return H_v + residual


class VTCN(nn.Module):
    """
    Refine 512-channel video features with five blocks and an output projection.
    """

    def __init__(self, N: int = 256):
        """
        Configure the visual feature stack and projection.

        Args:
            N (int): Number of projected output video channels.
        """
        super().__init__()

        self.blocks = nn.ModuleList([VTCNBlock(channels=512) for _ in range(5)])
        self.projection = nn.Conv1d(512, N, kernel_size=1)

    def forward(self, H_v: torch.Tensor) -> torch.Tensor:
        """
        Process video features along the frame axis.

        Args:
            H_v (Tensor): Video features (B, 512, F).

        Returns:
            features (Tensor): Refined features (B, N, F).
        """
        for block in self.blocks:
            H_v = block(H_v)
        H_v = self.projection(H_v)
        return H_v
