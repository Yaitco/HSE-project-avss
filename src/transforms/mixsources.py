"""
Create mixture by adding s1 and s2 before packing the sources.
"""

import torch
from torch import nn


class MixSources(nn.Module):
    """
    Create mixture by adding s1 and s2 before packing the sources.
    """

    def __init__(self):
        """
        Initialize the stateless mixture transform.
        """
        super().__init__()

    def forward(self, sample):
        """
        Replace mixture with the sum of the current source waveforms.

        Args:
            sample (dict): s1 and s2 tensors with matching shape (T,).

        Returns:
            sample (dict): The same dictionary with mixture (T,) added or updated.
        """
        sample["mixture"] = sample["s1"] + sample["s2"]
        return sample
