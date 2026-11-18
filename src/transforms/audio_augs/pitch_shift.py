import random

import librosa
import torch
from torch import nn


class PitchShift(nn.Module):
    def __init__(
        self, sample_rate: int = 16000, n_steps: float = 1.0, p: float = 0.5,
        eps: float = 1e-8
    ) -> None:
        super().__init__()
        self.sample_rate = sample_rate
        self.n_steps = n_steps
        self.p = p
        self.eps = eps

    def forward(self, sample: dict) -> dict:
        if self.p < torch.rand(1):
            return sample

        speaker = random.choice(["s1", "s2"])
        steps = random.choice([-self.n_steps, self.n_steps])
        audio = sample[speaker]
        shifted_audio = librosa.effects.pitch_shift(
            audio.numpy(), sr=self.sample_rate, n_steps=steps
        )
        shifted_audio = torch.from_numpy(shifted_audio)

        rms = audio.square().mean().sqrt()
        shifted_rms = shifted_audio.square().mean().sqrt()
        scale = rms / shifted_rms.clamp_min(self.eps)
        sample[speaker] = shifted_audio * scale

        return sample
