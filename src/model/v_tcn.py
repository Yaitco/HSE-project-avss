import torch
from torch import nn


class VTCNBlock(nn.Module):
    """Process visual features along the time dimension."""

    def __init__(self, channels: int = 512):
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
        residual = H_v
        H_v = self.layers(H_v)
        return H_v + residual


class VTCN(nn.Module):
    """Refine visual features and project them to N channels."""

    def __init__(self, N: int = 256):
        super().__init__()

        self.blocks = nn.ModuleList([VTCNBlock(channels=512) for _ in range(5)])
        self.projection = nn.Conv1d(512, N, kernel_size=1)

    def forward(self, H_v: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            H_v = block(H_v)
        H_v = self.projection(H_v)
        return H_v
