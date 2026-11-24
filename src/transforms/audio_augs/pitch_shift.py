import random

import parselmouth
import torch
from parselmouth.praat import call
from torch import nn


class PitchShift(nn.Module):
    def __init__(
        self,
        sample_rate: int = 16000,
        n_steps: float = 1.0,
        p: float = 0.5,
        eps: float = 1e-8,
        formant_range: tuple[float, float] = (1.0, 1.0),
        pitch_floor: float = 75.0,
        pitch_ceiling: float = 600.0,
    ) -> None:
        super().__init__()
        self.sample_rate = sample_rate
        self.n_steps = n_steps
        self.p = p
        self.eps = eps
        self.formant_range = formant_range
        self.pitch_floor = pitch_floor
        self.pitch_ceiling = pitch_ceiling

    def _transform(
        self, audio: torch.Tensor, steps: float, formant_ratio: float
    ) -> torch.Tensor:
        """CPU mono waveform [T] -> waveform той же длины и dtype.

        Нормализация RMS выполняется отдельно в forward.
        """
        sound = parselmouth.Sound(audio, self.sample_rate)
        pitch = call(sound, "To Pitch", 0.01, self.pitch_floor, self.pitch_ceiling)

        voiced = pitch.selected_array["frequency"] > 0
        if voiced.any():
            pitch_median = call(pitch, "Get quantile", 0, 0, 0.5, "Hertz")
        else:
            pitch_median = 0.0
        new_pitch_median = pitch_median * 2 ** (steps / 12)
        shifted = call(
            [sound, pitch], "Change gender", formant_ratio, new_pitch_median, 1.0, 1.0
        )
        return torch.tensor(shifted.values[0].copy(), dtype=audio.dtype)

    def forward(self, sample: dict) -> dict:
        for speaker in ("s1", "s2"):
            if self.p < torch.rand(1):
                continue

            steps = random.uniform(-self.n_steps, self.n_steps)
            formant_ratio = random.uniform(*self.formant_range)

            audio = sample[speaker]
            shifted_audio = self._transform(audio, steps, formant_ratio)

            rms = audio.square().mean().sqrt()
            shifted_rms = shifted_audio.square().mean().sqrt()
            scale = rms / shifted_rms.clamp_min(self.eps)
            sample[speaker] = shifted_audio * scale

        return sample
