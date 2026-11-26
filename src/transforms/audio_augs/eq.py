"""
Apply a shared random three-band equalizer and preserve mixture RMS.
"""

import torch
import torch.nn.functional as F
from torch import nn


class Equalization(nn.Module):
    """
    Apply a shared random three-band equalizer and preserve mixture RMS.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        max_gain_db: float = 3.0,
        p: float = 0.5,
        padding: int = 512,
        eps: float = 1e-8,
    ) -> None:
        """
        Configure the shared spectral response.

        Args:
            sample_rate (int): Audio sampling rate in Hz.
            max_gain_db (float): Absolute bound of each independently sampled band gain,
                in dB.
            p (float): Probability of equalizing the source pair.
            padding (int): Maximum reflection padding on each side before the FFT.
            eps (float): Lower bound used for RMS normalization.
        """
        super().__init__()
        self.sample_rate = sample_rate
        self.max_gain_db = max_gain_db
        self.p = p
        self.padding = padding
        self.eps = eps

    def forward(self, sample: dict) -> dict:
        """
        Equalize both sources with the same curve, then restore their mixture RMS.

        Args:
            sample (dict): Unpacked s1 and s2 waveforms (T,); run before MixSources.

        Returns:
            sample (dict): The same dictionary with updated sources and other fields
                preserved.
        """
        if self.p < torch.rand(1):
            return sample

        sources = torch.stack([sample["s1"], sample["s2"]])
        mixture = sources.sum(dim=0)

        # gain_db[0] - low frequencies,
        # gain_db[1] - mid frequencies,
        # gain_db[2] - high frequencies
        gain_db = torch.empty(3, device=sources.device, dtype=sources.dtype)
        gain_db.uniform_(-self.max_gain_db, self.max_gain_db)

        padding = min(self.padding, sources.size(-1) - 1)
        padded_sources = F.pad(sources, (padding, padding), mode="reflect")
        length = padded_sources.size(-1)
        frequencies = torch.fft.rfftfreq(
            length, d=1 / self.sample_rate, device=sources.device, dtype=sources.dtype
        )

        low = ((500 - frequencies) / 200).clamp(0, 1)
        low = (1 - torch.cos(torch.pi * low)) / 2

        high = ((frequencies - 2500) / 1000).clamp(0, 1)
        high = (1 - torch.cos(torch.pi * high)) / 2

        mid = 1 - low - high

        response_db = gain_db[0] * low + gain_db[1] * mid + gain_db[2] * high
        response = 10 ** (response_db / 20)

        spectrum = torch.fft.rfft(padded_sources, dim=-1)
        augmented_sources = torch.fft.irfft(spectrum * response, n=length, dim=-1)
        augmented_sources = augmented_sources[:, padding : padding + sources.size(-1)]
        augmented_mixture = augmented_sources.sum(dim=0)

        rms = mixture.square().mean().sqrt()
        augmented_rms = augmented_mixture.square().mean().sqrt()
        scale = rms / augmented_rms.clamp_min(self.eps)
        augmented_sources = augmented_sources * scale
        sample["s1"] = augmented_sources[0]
        sample["s2"] = augmented_sources[1]

        return sample
