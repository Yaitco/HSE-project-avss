"""Audio-visual ConvTasNet with its fusion and separator blocks."""

import torch
import torch.nn.functional as F
from torch import nn

from src.model.conv_tasnet import Decoder, Encoder, Separator
from src.model.video_encoder import VideoEncoder


class AVFusion(nn.Module):
    """Fuse aligned clips before the separator's TCN.

    audio_features: [B, audio_channels, K], after audio normalization/projection.
    video1/video2: [B, video_channels, F], produced by the shared VideoEncoder.
    Output: [B, audio_channels, K], ready for the existing TCN blocks.
    Inputs describe the same time interval and are on the same device.
    This first version assumes full-length clips without temporal padding.
    """

    def __init__(
        self,
        audio_channels: int = 128,
        video_channels: int = 512,
        video_projection_channels: int = 64,
    ):
        super().__init__()
        self.audio_channels = audio_channels
        self.video_channels = video_channels
        self.video_projection_channels = video_projection_channels

        self.conv1 = nn.Conv1d(
            video_channels,
            video_projection_channels,
            kernel_size=1,
        )

        self.conv2 = nn.Conv1d(
            audio_channels + 2 * video_projection_channels,
            audio_channels,
            kernel_size=1,
        )

    def forward(
        self,
        audio_features: torch.Tensor,
        video1: torch.Tensor,
        video2: torch.Tensor,
    ) -> torch.Tensor:
        K = audio_features.shape[-1]

        video1 = self.conv1(video1)
        video2 = self.conv1(video2)

        video1 = F.interpolate(video1, K, mode="linear", align_corners=False)
        video2 = F.interpolate(video2, K, mode="linear", align_corners=False)
        out = torch.cat([audio_features, video1, video2], dim=1)
        out = self.conv2(out)
        return out


class AVSeparator(Separator):
    """Predict two masks from audio features and two speakers' video features.

    Inherit gln, conv1, blockss, prelu, conv2, activation and skip_channels.
    Fusion belongs after conv1(gln(audio)) and before the first TCN block.
    VideoEncoder belongs to the enclosing AVConvTasNet, not this module.
    """

    def __init__(
        self,
        n_filters: int,
        n_sources: int,
        bottleneck_channels: int,
        hidden_channels: int,
        skip_channels: int,
        kernel_size: int,
        blocks_per_repeat: int,
        n_repeats: int,
        video_channels: int = 512,
        video_projection_channels: int = 64,
    ):
        assert n_sources == 2, "This fusion interface accepts exactly two videos"
        super().__init__(
            n_filters,
            n_sources,
            bottleneck_channels,
            hidden_channels,
            skip_channels,
            kernel_size,
            blocks_per_repeat,
            n_repeats,
        )
        self.n_sources = n_sources
        self.fusion = AVFusion(
            bottleneck_channels, video_channels, video_projection_channels
        )

    def forward(
        self,
        encoded_audio: torch.Tensor,
        video1: torch.Tensor,
        video2: torch.Tensor,
    ) -> torch.Tensor:
        """[B, N, K], [B, V, F1], [B, V, F2] -> masks [B, 2, N, K].

        Return masks only. The enclosing model applies them to the original
        encoded_audio, decodes the masked features and trims the waveforms.
        """
        B, N, K = encoded_audio.shape
        audio = self.conv1(self.gln(encoded_audio))
        x = self.fusion(audio, video1, video2)
        y = torch.zeros((B, self.skip_channels, K), dtype=x.dtype, device=x.device)

        for blocks in self.blockss:
            for block in blocks:
                x, z = block(x)
                y += z

        y = self.prelu(y)
        y = self.activation(self.conv2(y)).view(B, -1, N, K)
        return y


class AVConvTasNet(nn.Module):
    """Separate a mixture using mouth crops for both speakers.

    mixture: [B, T]; mouths1/mouths2: [B, 1, F, 88, 88], preprocessed floats.
    Output: {'predicted_sources': [B, 2, T]}.
    Supply one VideoEncoder with its pretrained extractor already loaded;
    reuse this same instance for both speakers. Start with freeze=True.
    """

    def __init__(
        self,
        video_encoder: VideoEncoder,
        n_filters: int,
        n_sources: int,
        encoder_kernel_size: int,
        encoder_stride: int,
        bottleneck_channels: int,
        hidden_channels: int,
        skip_channels: int,
        tcn_kernel_size: int,
        blocks_per_repeat: int,
        n_repeats: int,
        video_channels: int = 512,
        video_projection_channels: int = 64,
    ):
        super().__init__()
        self.encoder_kernel_size = encoder_kernel_size
        self.encoder_stride = encoder_stride
        self.video_encoder = video_encoder

        self.encoder = Encoder(n_filters, encoder_kernel_size, encoder_stride)

        self.separator = AVSeparator(
            n_filters,
            n_sources,
            bottleneck_channels,
            hidden_channels,
            skip_channels,
            tcn_kernel_size,
            blocks_per_repeat,
            n_repeats,
            video_channels,
            video_projection_channels,
        )

        self.decoder = Decoder(
            n_filters,
            encoder_kernel_size,
            stride=encoder_stride,
        )

    def forward(
        self,
        mixture: torch.Tensor,
        mouths1: torch.Tensor,
        mouths2: torch.Tensor,
        **batch,
    ) -> dict:
        """Compose the modules while preserving the Trainer's dict interface.

        Padding follows ConvTasNet.forward. Video lengths count frames, not
        audio samples; the current fixed-length clips use VideoEncoder defaults.
        AVFusion handles video-to-audio temporal interpolation internally.
        """
        B, T = mixture.shape
        encoder_kernel_size = self.encoder_kernel_size
        encoder_stride = self.encoder_stride
        t_pad = max(T - encoder_kernel_size, 0)
        t_pad = ((t_pad + encoder_stride - 1) // encoder_stride) * encoder_stride
        t_pad += encoder_kernel_size

        x = torch.zeros((B, t_pad), dtype=mixture.dtype, device=mixture.device)
        x[:, :T] = mixture
        x = self.encoder(x)

        video1 = self.video_encoder(mouths1)
        video2 = self.video_encoder(mouths2)

        mask = self.separator(x, video1, video2)
        x = x.unsqueeze(1) * mask
        x = self.decoder(x)[..., :T]

        return {"predicted_sources": x}
