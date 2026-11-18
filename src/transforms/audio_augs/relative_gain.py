import torch
from torch import nn


class RelativeGain(nn.Module):
    def __init__(
        self, max_shift_db: float = 5.0, p: float = 0.5, eps: float = 1e-8
    ) -> None:
        super().__init__()
        self.max_shift_db = max_shift_db
        self.p = p
        self.eps = eps

    def forward(self, sample: dict) -> dict:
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
