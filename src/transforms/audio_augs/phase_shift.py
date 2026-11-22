import random

import numpy as np
import torch

from scipy.signal import hilbert
from torch import nn


class PhaseShift(nn.Module):
    """Rotate each source's phase independently before MixSources.

    Inputs/outputs: sample['s1'] and sample['s2'], real float32 tensors [T].
    p is the probability per source; phase_range is in degrees.
    Use one angle for the entire waveform of a selected source.
    Preserve shape, dtype, device and other sample fields.
    Recompute the mixture afterwards with MixSources.
    """

    def __init__(
        self,
        p: float = 0.5,
        phase_range: tuple[float, float] = (-180.0, 180.0),
        eps: float = 1e-8,
    ):
        super().__init__()
        self.p = p
        self.phase_range = phase_range
        self.eps = eps

    def _transform(self, audio: torch.Tensor, phase_degrees: float) -> torch.Tensor:
        """Return cos(theta) * audio - sin(theta) * Hilbert(audio).

        theta is phase_degrees converted to radians. At 0 degrees, return
        the original waveform; at 180 degrees, obtain polarity inversion.
        """
        x = audio.numpy()

        theta = np.deg2rad(phase_degrees)
        analytic = hilbert(x, axis=-1)

        shifted = np.real(analytic * np.exp(1j * theta))

        return torch.as_tensor(
            shifted.copy(),
            device=audio.device,
            dtype=audio.dtype,
        )

    def forward(self, sample: dict) -> dict:
        for speaker in ("s1", "s2"):
            if self.p < torch.rand(1):
                continue
            
            phase_degrees = random.uniform(*self.phase_range)

            audio = sample[speaker]
            shifted_audio = self._transform(audio, phase_degrees)

            rms = audio.square().mean().sqrt()
            if rms < 1e-6:
                sample[speaker] = shifted_audio
                continue

            shifted_rms = shifted_audio.square().mean().sqrt()
            if shifted_rms <= self.eps or shifted_rms < rms * 1e-4:
                continue
            scale = rms / shifted_rms.clamp_min(self.eps)
            sample[speaker] = shifted_audio * scale

        return sample
