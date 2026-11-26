"""
Fixed affine normalization for tensor inputs.
"""

import torch
from torch import nn


class Normalize1D(nn.Module):
    """
    Normalize tensor values using fixed mean and standard deviation.
    """

    def __init__(self, mean, std):
        """
        Args:
            mean (float): mean used in the normalization.
            std (float): std used in the normalization.
        """
        super().__init__()

        self.mean = mean
        self.std = std

    def forward(self, x):
        """
        Args:
            x (Tensor): input tensor.
        Returns:
            x (Tensor): normalized tensor.
        """
        x = (x - self.mean) / self.std
        return x
