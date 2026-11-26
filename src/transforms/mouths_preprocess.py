"""
Center-crop, scale and normalize grayscale mouth videos on CPU.
"""

import torch
from torch import nn


class MouthsPreprocess(nn.Module):
    """
    Center-crop, scale and normalize grayscale mouth videos on CPU.
    """

    def __init__(self, crop_size: int = 88, mean: float = 0.421, std: float = 0.165):
        """
        Configure mouth-crop preprocessing.

        Args:
            crop_size (int): Side length of the centered square crop.
            mean (float): Mean subtracted after dividing pixel values by 255.
            std (float): Standard deviation used after centering.
        """
        super().__init__()
        self.crop_size = crop_size
        self.mean = mean
        self.std = std

    def forward(self, sample: dict) -> dict:
        """
        Preprocess both videos while preserving frame order and sample metadata.

        Args:
            sample (dict): mouths1 and mouths2 as uint8 tensors (F, H, W).

        Returns:
            sample (dict): The same dictionary with float32 videos (1, F, crop_size,
                crop_size).
        """
        for name in ("mouths1", "mouths2"):
            mouths = sample[name]
            H, W = mouths.shape[1:]
            assert H >= self.crop_size and W >= self.crop_size
            H_st = (H - self.crop_size) // 2
            H_ed = H_st + self.crop_size

            W_st = (W - self.crop_size) // 2
            W_ed = W_st + self.crop_size

            mouths = mouths[:, H_st:H_ed, W_st:W_ed]

            mouths = mouths.to(torch.float32) / 255
            mouths = (mouths - self.mean) / self.std
            mouths = mouths.unsqueeze(0)

            sample[name] = mouths
        return sample
