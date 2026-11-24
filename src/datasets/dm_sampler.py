import torch
from torch.utils.data import Sampler


class DynamicMixingSampler(Sampler):
    def __init__(self, n_sources):
        self.n_sources = n_sources

    def __len__(self):
        return self.n_sources // 2

    def __iter__(self):
        indices = torch.randperm(self.n_sources).tolist()

        for i in range(0, self.n_sources - 1, 2):
            yield indices[i], indices[i + 1]
