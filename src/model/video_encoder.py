"""
Shared adapter for frame-level pretrained Lipreading features.
"""

import torch
from torch import nn


class VideoEncoder(nn.Module):
    """
    Wrap Lipreading with channel-first outputs and optional frozen evaluation mode.
    """

    def __init__(self, extractor: nn.Module, freeze: bool = True):
        """
        Register the extractor and configure its gradient and evaluation state.

        Args:
            extractor (nn.Module): Pretrained Lipreading module with extract_feats
                enabled.
            freeze (bool): Disable extractor gradients and keep it in evaluation mode.
        """
        super().__init__()
        self.freeze = freeze
        self.extractor = extractor
        if freeze:
            self.extractor.requires_grad_(False)
            self.extractor.eval()

    def train(self, mode: bool = True):
        """
        Set wrapper mode while keeping a frozen extractor in evaluation mode.

        Args:
            mode (bool): Requested training mode for the wrapper.

        Returns:
            encoder (VideoEncoder): This module.
        """
        super().train(mode)
        if self.freeze:
            self.extractor.eval()
        return self

    def forward(self, mouths: torch.Tensor, lengths=None):
        """
        Extract video features and transpose them to channel-first layout.

        Frozen extraction uses no_grad so its outputs remain usable by trainable layers.

        Args:
            mouths (Tensor): Normalized grayscale crops (B, 1, F, 88, 88).
            lengths (list[int] | None): Valid frame counts; None uses F for every video.

        Returns:
            features (Tensor): Video features (B, 512, F). Variable-length videos
                require
                separate upstream padding handling.
        """
        if lengths is None:
            lengths = [mouths.shape[2]] * mouths.shape[0]

        if self.freeze:
            with torch.no_grad():
                out = self.extractor(mouths, lengths)
        else:
            out = self.extractor(mouths, lengths)

        out = out.transpose(1, 2)
        return out
