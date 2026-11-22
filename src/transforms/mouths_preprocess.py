"""Scaffold for preprocessing mouth crops before collate and VideoEncoder."""

import torch
from torch import nn


class MouthsPreprocess(nn.Module):
    """Process sample['mouths1'] and sample['mouths2'] on CPU.

    Each input: uint8 tensor [F, H, W], with values in [0, 255].
    Each output: float32 tensor [1, F, crop_size, crop_size].
    The leading dimension is the grayscale channel, not the batch.
    Preserve frame count/order and all other fields of the sample.
    After collate, VideoEncoder receives [B, 1, F, crop_size, crop_size].
    """

    def __init__(self, crop_size: int = 88, mean: float = 0.421, std: float = 0.165):
        super().__init__()
        self.crop_size = crop_size
        self.mean = mean
        self.std = std

    def forward(self, sample: dict) -> dict:
        for name in ('mouths1', 'mouths2'):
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