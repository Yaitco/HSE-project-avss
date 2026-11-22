"""Adapter scaffold for the permitted pretrained lipreading extractor."""

import torch
from torch import nn


class VideoEncoder(nn.Module):
    """Extract frame-level features for one speaker per batch entry.

    Input: preprocessed grayscale mouth crops [B, 1, F, 88, 88].
    Output: video features [B, 512, F] for the tested ResNet-18 checkpoint.
    Reuse the same instance for both speakers; do not create separate weights.

    Preprocessing happens before this module: float32, divide by 255,
    center crop 88x88, then normalize with mean=0.421 and std=0.165.
    Audio/video alignment and temporal interpolation belong to fusion.
    """

    def __init__(self, extractor: nn.Module, freeze: bool = True):
        """Initialize nn.Module and register the supplied pretrained extractor.

        The caller constructs Lipreading with extract_feats=True and loads
        the matching checkpoint strictly before passing it here.
        Store freeze. If frozen, disable extractor parameter gradients and
        put it in eval mode, including its BatchNorm layers.
        """
        super().__init__()
        self.freeze = freeze
        self.extractor = extractor
        if freeze:
            self.extractor.requires_grad_(False)
            self.extractor.eval()

    def train(self, mode: bool = True):
        """Apply the parent train(mode), then keep a frozen extractor in eval.

        Return self, as nn.Module.train does. With freeze=False, let the
        extractor follow mode. Disabling gradients alone does not prevent
        BatchNorm running-statistics updates during model.train().
        """
        super().train(mode)
        if self.freeze:
            self.extractor.eval()
        return self

    def forward(self, mouths: torch.Tensor, lengths=None):
        """Extract [B, F, 512] and transpose to [B, 512, F].

        lengths contains valid frame counts, not audio sample counts;
        when omitted, use F for every entry. Pass lengths to the extractor.
        Use torch.no_grad() for a frozen extractor; preserve gradients when
        fine-tuning. Its output must remain usable by trainable fusion layers.

        Unequal-length videos need separate padding handling upstream; the
        extractor's convolutional frontend does not mask padded frames.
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


def build_video_encoder(checkpoint_path):
    from data.lipreading.lipreading.model import Lipreading

    lipreader = Lipreading(
        modality="video",
        hidden_dim=256,
        backbone_type="resnet",
        num_classes=500,
        relu_type="swish",
        tcn_options=dict(
            num_layers=4, kernel_size=[3, 5, 7], dropout=0.2, dwpw=False, width_mult=1
        ),
        densetcn_options={},
        width_mult=1.0,
        use_boundary=False,
        extract_feats=True,
    )
    lipreader.load_state_dict(
        torch.load(checkpoint_path, map_location="cpu", weights_only=True)[
            "model_state_dict"
        ]
    )

    return VideoEncoder(lipreader, freeze=True)
