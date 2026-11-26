"""
Stack s1 and s2 in their original order for separation models.
"""

import torch
from torch import nn


class PackSources(nn.Module):
    """
    Stack s1 and s2 in their original order for separation models.
    """

    def __init__(self, clear_input=True):
        """
        Configure whether unpacked source keys are retained.

        Args:
            clear_input (bool): Remove s1 and s2 after stacking when True.
        """
        super().__init__()
        self.clear_input = clear_input

    def forward(self, sample: dict):
        """
        Stack the sources without changing or recomputing the mixture.

        Args:
            sample (dict): s1 and s2 tensors with matching shape (T,).

        Returns:
            sample (dict): The same dictionary with sources (2, T), ordered as s1 then
                s2.
        """
        sample["sources"] = torch.stack([sample["s1"], sample["s2"]])
        if self.clear_input:
            sample.pop("s1")
            sample.pop("s2")
        return sample
