import torch
from torch import nn


class PolarityInversion(nn.Module):
    def __init__(self, p: float = 0.5) -> None:
        super().__init__()
        self.p = p

    def forward(self, sample: dict) -> dict:
        if self.p > torch.rand(1):
            sample["s1"] = -sample["s1"]
        if self.p > torch.rand(1):
            sample["s2"] = -sample["s2"]
        return sample
