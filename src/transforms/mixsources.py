import torch
from torch import nn


class MixSources(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, sample):
        sample['mixture'] = sample['s1'] + sample['s2']
        return sample
