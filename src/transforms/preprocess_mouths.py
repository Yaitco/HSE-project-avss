import torch.nn.functional as F
from torch import nn


class PreprocessMouths(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, sample):
        for key in ["mouths1", "mouths2"]:
            frames = sample[key].float()
            frames = frames[:, 4:92, 4:92] / 255
            frames = (frames - 0.421) / 0.165
            sample[key] = frames.unsqueeze(0)

        return sample
