"""
ConvTasNet with shared video features fused before temporal separation.
"""

import torch
import torch.nn.functional as F
from torch import nn

from src.model.conv_tasnet import Decoder, Encoder, Separator
from src.model.video_encoder import VideoEncoder


class AVFusion(nn.Module):
    """
    Project two video streams and fuse them with the audio residual stream.
    """

    def __init__(
        self,
        audio_channels: int = 128,
        video_channels: int = 512,
        video_projection_channels: int = 64,
    ):
        """
        Configure the video projections and audio/video fusion.

        Args:
            audio_channels (int): Number of audio feature channels.
            video_channels (int): Number of input video feature channels.
            video_projection_channels (int): Projected video channels per source.
        """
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
        """
        Interpolate projected video features to the audio frame grid and concatenate.

        Args:
            audio_features (Tensor): Audio features (B, audio_channels, K).
            video1 (Tensor): First-speaker features (B, video_channels, F1).
            video2 (Tensor): Second-speaker features (B, video_channels, F2).

        Returns:
            fused (Tensor): Audio/video features (B, audio_channels, K).
        """
        K = audio_features.shape[-1]

        video1 = self.conv1(video1)
        video2 = self.conv1(video2)

        video1 = F.interpolate(video1, K, mode="linear", align_corners=False)
        video2 = F.interpolate(video2, K, mode="linear", align_corners=False)
        out = torch.cat([audio_features, video1, video2], dim=1)
        out = self.conv2(out)
        return out


class AVSeparator(Separator):
    """
    Predict ordered source masks after audio/video fusion and temporal processing.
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
        """
        Configure fusion and the inherited ConvTasNet separator.

        Args:
            n_filters (int): Number of learned audio feature channels.
            n_sources (int): Number of separated sources.
            bottleneck_channels (int): Width of the separator residual stream.
            hidden_channels (int): Width of the depthwise-convolution stream.
            skip_channels (int): Width of the accumulated skip features.
            kernel_size (int): Temporal convolution kernel size.
            blocks_per_repeat (int): Temporal blocks per repeat, with increasing
                dilation.
            n_repeats (int): Number of temporal-block repeats.
            video_channels (int): Number of input video feature channels.
            video_projection_channels (int): Projected video channels per source.
        """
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
        """
        Predict masks in the same source order as the supplied videos.

        Args:
            encoded_audio (Tensor): Encoder features (B, n_filters, K).
            video1 (Tensor): First-speaker video features (B, video_channels, F1).
            video2 (Tensor): Second-speaker video features (B, video_channels, F2).

        Returns:
            masks (Tensor): Source masks (B, 2, n_filters, K).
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
    """
    Separate two speakers using their mouth videos and shared video-encoder weights.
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
        """
        Configure the audio pathway and shared video encoder.

        Args:
            video_encoder (nn.Module): Shared extractor producing video features (B,
                512, F).
            n_filters (int): Number of learned audio feature channels.
            n_sources (int): Number of separated sources.
            encoder_kernel_size (int): Audio encoder/decoder kernel size in samples.
            encoder_stride (int): Audio encoder/decoder stride in samples.
            bottleneck_channels (int): Width of the separator residual stream.
            hidden_channels (int): Width of the depthwise-convolution stream.
            skip_channels (int): Width of the accumulated skip features.
            tcn_kernel_size (int): Odd kernel size of the temporal depthwise
                convolutions.
            blocks_per_repeat (int): Temporal blocks per repeat, with increasing
                dilation.
            n_repeats (int): Number of temporal-block repeats.
            video_channels (int): Number of input video feature channels.
            video_projection_channels (int): Projected video channels per source.
        """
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
        """
        Pad and encode audio, extract video features and decode ordered sources.

        Args:
            mixture (Tensor): Mono mixtures (B, T).
            mouths1 (Tensor): Preprocessed first-speaker crops (B, 1, F, 88, 88).
            mouths2 (Tensor): Preprocessed second-speaker crops with the same layout.
            **batch: Additional batch fields, ignored.

        Returns:
            output (dict): predicted_sources (B, 2, T), aligned with mouths1 and
                mouths2.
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
