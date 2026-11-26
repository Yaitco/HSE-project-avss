"""
Change relative source gain while preserving their total squared energy.
"""

import torch
from torch import nn


class RelativeGain(nn.Module):
    """
    Change relative source gain while preserving their total squared energy.
    """

    def __init__(
        self, max_shift_db: float = 5.0, p: float = 0.5, eps: float = 1e-8
    ) -> None:
        """
        Configure relative level augmentation.

        Args:
            max_shift_db (float): Absolute bound of the relative gain difference, in dB.
            p (float): Probability of applying the transform to the source pair.
            eps (float): Stabilizer for total source-energy normalization.
        """
        super().__init__()
        self.max_shift_db = max_shift_db
        self.p = p
        self.eps = eps

    def forward(self, sample: dict) -> dict:
        """
        Apply reciprocal gains, then restore total source energy.

        Args:
            sample (dict): Unpacked s1 and s2 waveforms (T,); run before MixSources.

        Returns:
            sample (dict): The same dictionary with updated sources and other fields
                preserved.
        """
        if self.p < torch.rand(1):
            return sample

        sources = torch.stack([sample["s1"], sample["s2"]])

        shift_db = torch.empty(1, device=sources.device, dtype=sources.dtype)
        shift_db.uniform_(-self.max_shift_db, self.max_shift_db)

        gain_db = shift_db / 2
        gain1 = 10 ** (gain_db / 20)
        gain2 = 10 ** (-gain_db / 20)
        s1 = sources[0] * gain1
        s2 = sources[1] * gain2

        augmented_sources = torch.stack([s1, s2])

        energy = sources.square().sum()
        augmented_energy = augmented_sources.square().sum()
        scale = torch.sqrt((energy + self.eps) / (augmented_energy + self.eps))
        augmented_sources = augmented_sources * scale
        sample["s1"] = augmented_sources[0]
        sample["s2"] = augmented_sources[1]

        return sample
