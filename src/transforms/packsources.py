import torch
from torch import nn


class PackSources(nn.Module):
    def __init__(self, clear_input=True):
        super().__init__()
        self.clear_input = clear_input

    def forward(self, sample: dict):
        sample["sources"] = torch.stack([sample["s1"], sample["s2"]])
        if self.clear_input:
            sample.pop("s1")
            sample.pop("s2")
        return sample
