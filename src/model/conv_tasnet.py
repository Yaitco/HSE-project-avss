"""
Time-domain ConvTasNet encoder, temporal separator and waveform decoder.
"""

import torch
from torch import nn


class Encoder(nn.Module):
    """
    Encode mono waveforms with a strided convolution and ReLU.
    """

    def __init__(self, n_filters: int, kernel_size: int, stride: int):
        """
        Configure the waveform encoder.

        Args:
            n_filters (int): Number of learned audio feature channels.
            kernel_size (int): Temporal convolution kernel size.
            stride (int): Temporal convolution stride.
        """
        super().__init__()

        self.conv = nn.Conv1d(
            in_channels=1,
            out_channels=n_filters,
            kernel_size=kernel_size,
            stride=stride,
            bias=False,
        )
        self.relu = nn.ReLU()

    def forward(self, mixture: torch.Tensor):
        """
        Encode an already padded waveform batch.

        Args:
            mixture (Tensor): Mono audio with shape (B, T).

        Returns:
            features (Tensor): Nonnegative encoder features (B, n_filters, K).
        """
        mixture = mixture.unsqueeze(1)
        mixture = self.conv(mixture)
        mixture = self.relu(mixture)
        return mixture


class Decoder(nn.Module):
    """
    Decode each masked source with a shared linear transposed convolution.
    """

    def __init__(self, n_filters: int, kernel_size: int, stride: int):
        """
        Configure the waveform decoder.

        Args:
            n_filters (int): Number of learned audio feature channels.
            kernel_size (int): Temporal convolution kernel size.
            stride (int): Temporal convolution stride.
        """
        super().__init__()
        self.conv = nn.ConvTranspose1d(
            in_channels=n_filters,
            out_channels=1,
            kernel_size=kernel_size,
            stride=stride,
            bias=False,
        )

    def forward(self, masked_features: torch.Tensor):
        """
        Decode source features without constraining waveform sign.

        Args:
            masked_features (Tensor): Masked features (B, C, n_filters, K).

        Returns:
            sources (Tensor): Waveforms (B, C, T_out), before caller-side trimming.
        """
        B, C, _, _ = masked_features.shape

        masked_features = masked_features.flatten(0, 1)
        masked_features = self.conv(masked_features).view(B, C, -1)
        return masked_features


class TCNBlock(nn.Module):
    """
    Process temporal features with a noncausal residual/skip convolutional block.
    """

    def __init__(
        self,
        bottleneck_channels: int,
        hidden_channels: int,
        skip_channels: int,
        kernel_size: int,
        dilation: int,
    ):
        """
        Configure the pointwise, dilated depthwise, residual and skip projections.

        Args:
            bottleneck_channels (int): Width of the separator residual stream.
            hidden_channels (int): Width of the depthwise-convolution stream.
            skip_channels (int): Width of the accumulated skip features.
            kernel_size (int): Temporal convolution kernel size.
            dilation (int): Dilation of the temporal depthwise convolution.
        """
        super().__init__()

        assert kernel_size % 2 == 1
        assert dilation >= 0 and kernel_size >= 0

        self.conv_pw = nn.Conv1d(
            in_channels=bottleneck_channels,
            out_channels=hidden_channels,
            kernel_size=1,
        )

        self.prelu1 = nn.PReLU()
        self.gln1 = nn.GroupNorm(
            num_groups=1,
            num_channels=hidden_channels,
        )

        padding = dilation * (kernel_size - 1) // 2
        self.conv_dw = nn.Conv1d(
            hidden_channels,
            hidden_channels,
            kernel_size=kernel_size,
            dilation=dilation,
            padding=padding,
            groups=hidden_channels,
        )

        self.prelu2 = nn.PReLU()
        self.gln2 = nn.GroupNorm(
            num_groups=1,
            num_channels=hidden_channels,
        )

        self.conv_res = nn.Conv1d(
            hidden_channels,
            bottleneck_channels,
            kernel_size=1,
        )
        self.conv_skip = nn.Conv1d(
            hidden_channels,
            skip_channels,
            kernel_size=1,
        )

    def forward(self, features: torch.Tensor):
        """
        Update the residual stream and emit a skip contribution.

        Args:
            features (Tensor): Residual features (B, bottleneck_channels, K).

        Returns:
            updated (Tensor): Residual features with the same shape.
            skip (Tensor): Independent skip projection (B, skip_channels, K).
        """
        x = self.conv_pw(features)
        x = self.gln1(self.prelu1(x))

        x = self.conv_dw(x)
        x = self.gln2(self.prelu2(x))

        res_proj = self.conv_res(x)
        skip_proj = self.conv_skip(x)

        return features + res_proj, skip_proj


class Separator(nn.Module):
    """
    Estimate sigmoid source masks from normalized encoder features.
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
    ):
        """
        Configure the repeated temporal blocks and mask projection.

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
        """
        super().__init__()
        self.gln = nn.GroupNorm(
            num_groups=1,
            num_channels=n_filters,
        )
        self.conv1 = nn.Conv1d(
            n_filters,
            bottleneck_channels,
            kernel_size=1,
        )
        self.blockss = nn.ModuleList(
            nn.ModuleList(
                [
                    TCNBlock(
                        bottleneck_channels,
                        hidden_channels,
                        skip_channels,
                        kernel_size,
                        dilation=2**i,
                    )
                    for i in range(blocks_per_repeat)
                ]
            )
            for _ in range(n_repeats)
        )

        self.prelu = nn.PReLU()
        self.conv2 = nn.Conv1d(skip_channels, n_filters * n_sources, kernel_size=1)
        self.activation = nn.Sigmoid()
        self.skip_channels = skip_channels

    def forward(self, encoded_audio: torch.Tensor):
        """
        Accumulate temporal skip features and predict source masks.

        Args:
            encoded_audio (Tensor): Encoder features (B, n_filters, K).

        Returns:
            masks (Tensor): Values in [0, 1] with shape (B, n_sources, n_filters, K).
        """
        B, N, K = encoded_audio.shape
        x = self.conv1(self.gln(encoded_audio))
        y = torch.zeros(
            (B, self.skip_channels, K),
            dtype=encoded_audio.dtype,
            device=encoded_audio.device,
        )

        for blocks in self.blockss:
            for block in blocks:
                x, z = block(x)
                y += z

        y = self.prelu(y)
        y = self.activation(self.conv2(y)).view(B, -1, N, K)
        return y


class ConvTasNet(nn.Module):
    """
    Separate mono mixtures with learned time-domain masks and trim output padding.
    """

    def __init__(
        self,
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
    ):
        """
        Configure the encoder, temporal separator and decoder.

        Args:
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
        """
        super().__init__()
        self.encoder_kernel_size = encoder_kernel_size
        self.encoder_stride = encoder_stride

        self.encoder = Encoder(n_filters, encoder_kernel_size, encoder_stride)
        self.separator = Separator(
            n_filters,
            n_sources,
            bottleneck_channels,
            hidden_channels,
            skip_channels,
            tcn_kernel_size,
            blocks_per_repeat,
            n_repeats,
        )
        self.decoder = Decoder(
            n_filters,
            encoder_kernel_size,
            stride=encoder_stride,
        )

    def forward(self, mixture: torch.Tensor, **batch):
        """
        Pad the waveform, separate sources and restore the original sample count.

        Args:
            mixture (Tensor): Mono mixtures (B, T).
            **batch: Additional batch fields, ignored.

        Returns:
            output (dict): predicted_sources with shape (B, n_sources, T).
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
        x = x.unsqueeze(1) * self.separator(x)
        x = self.decoder(x)[..., :T]

        return {"predicted_sources": x}
