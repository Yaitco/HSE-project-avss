"""
Apply an independent constant Hilbert phase rotation to each source.
"""

import random

import numpy as np
import torch

from scipy.signal import hilbert
from torch import nn


class PhaseShift(nn.Module):
    """
    Apply an independent constant Hilbert phase rotation to each source.
    """

    def __init__(
        self,
        p: float = 0.5,
        phase_range: tuple[float, float] = (-180.0, 180.0),
        eps: float = 1e-8,
    ):
        """
        Configure constant phase rotations for CPU waveforms.

        Args:
            p (float): Application probability for each source independently.
            phase_range (tuple[float, float]): Uniform rotation bounds in degrees.
            eps (float): RMS floor used to avoid amplifying degenerate Hilbert outputs.
        """
        super().__init__()
        self.p = p
        self.phase_range = phase_range
        self.eps = eps

    def _transform(self, audio: torch.Tensor, phase_degrees: float) -> torch.Tensor:
        """
        Rotate the analytic signal and retain its real component.

        Args:
            audio (Tensor): Mono CPU waveform (T,).
            phase_degrees (float): Constant rotation angle; 180 degrees inverts
                polarity.

        Returns:
            shifted (Tensor): Waveform with the original shape and dtype.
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
        """
        Rotate selected sources and restore RMS unless the result is degenerate.

        Args:
            sample (dict): Unpacked s1 and s2 waveforms (T,); run before MixSources.

        Returns:
            sample (dict): The same dictionary with updated sources and other fields
                preserved.
        """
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
