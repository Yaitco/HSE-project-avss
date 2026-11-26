"""
Random scalar scaling for legacy tensor-transform pipelines.
"""

import torch
from torch import nn


class RandomScale1D(nn.Module):
    """
    Multiply a tensor by one scalar drawn from a standard normal distribution.
    """

    def __init__(self):
        """
        Initialize the stateless random scaling transform.
        """
        super().__init__()

    def forward(self, x):
        """
        Args:
            x (Tensor): input tensor.
        Returns:
            x (Tensor): scaled tensor.
        """
        scale = torch.randn(1)
        x = scale * x
        return x
