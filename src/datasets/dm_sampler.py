"""
Shuffle source indices and yield disjoint pairs for one mixing pass.
"""

import torch
from torch.utils.data import Sampler


class DynamicMixingSampler(Sampler):
    """
    Shuffle source indices and yield disjoint pairs for one mixing pass.
    """

    def __init__(self, n_sources):
        """
        Set the size of the unique source pool.

        Args:
            n_sources (int): Number of individual utterances, not the dataset pair
                count.
        """
        self.n_sources = n_sources

    def __len__(self):
        """
        Return floor(n_sources / 2), the number of yielded pairs.
        """
        return self.n_sources // 2

    def __iter__(self):
        """
        Generate a new random pairing without reusing an index in the same pass.

        An unpaired index is dropped when the pool size is odd.

        Yields:
            indices (tuple[int, int]): Source-pool indices for one dynamic mixture.
        """
        indices = torch.randperm(self.n_sources).tolist()

        for i in range(0, self.n_sources - 1, 2):
            yield indices[i], indices[i + 1]
