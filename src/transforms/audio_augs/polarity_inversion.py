"""
Invert each source independently before recreating the mixture.
"""

import torch
from torch import nn


class PolarityInversion(nn.Module):
    """
    Invert each source independently before recreating the mixture.
    """

    def __init__(self, p: float = 0.5) -> None:
        """
        Configure independent source sign flips.

        Args:
            p (float): Probability of inverting each source.
        """
        super().__init__()
        self.p = p

    def forward(self, sample: dict) -> dict:
        """
        Randomly change each source sign without changing its energy.

        Args:
            sample (dict): Unpacked s1 and s2 waveforms (T,); run before MixSources.

        Returns:
            sample (dict): The same dictionary with updated sources and other fields
                preserved.
        """
        if self.p > torch.rand(1):
            sample["s1"] = -sample["s1"]
        if self.p > torch.rand(1):
            sample["s2"] = -sample["s2"]
        return sample
