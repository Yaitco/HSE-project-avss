"""Building blocks for a student implementation of Conv-TasNet."""
import torch
from torch import nn


class Encoder(nn.Module):
    """Encode mono waveforms [B, T] into learned audio features [B, N, K].

    N is n_filters; K is the number of temporal frames.
    Padding belongs to the enclosing model, before calling this encoder.
    Video features will be fused in the separator, outside this module.
    """

    def __init__(self, n_filters: int, kernel_size: int, stride: int):
        """Initialize the module, a bias-free mono Conv1d, and a ReLU."""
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
        """Add a channel axis: [B, T] -> [B, 1, T]; encode and activate."""
        mixture = mixture.unsqueeze(1)
        mixture = self.conv(mixture)
        mixture = self.relu(mixture)
        return mixture


class Decoder(nn.Module):
    """Decode masked features [B, C, N, K] into waveforms [B, C, T_out].

    C is the number of sources; N is n_filters; K is the frame count.
    Use the same kernel_size and stride as the encoder.
    Without padding or output_padding: T_out = (K - 1) * stride + kernel_size.
    The enclosing model handles input padding and trims output to original T.
    """

    def __init__(self, n_filters: int, kernel_size: int, stride: int):
        """Initialize nn.Module and a bias-free ConvTranspose1d: N -> 1."""
        super().__init__()
        self.conv = nn.ConvTranspose1d(
            in_channels=n_filters,
            out_channels=1,
            kernel_size=kernel_size,
            stride=stride,
            bias=False,
        )

    def forward(self, masked_features: torch.Tensor):
        """Merge B and C, decode [B*C, N, K], then reshape to [B, C, T_out].

        Use a linear output: waveforms can contain negative values.
        """
        B, C, _, _ = masked_features.shape

        masked_features = masked_features.flatten(0, 1)
        masked_features = self.conv(masked_features).view(B, C, -1)
        return masked_features


class TCNBlock(nn.Module):
    """Noncausal temporal block with residual and skip connections.

    Input: [batch, bottleneck_channels, frames].
    Hidden features: [batch, hidden_channels, frames].
    Returns (updated_input, skip): [batch, bottleneck_channels, frames]
    and [batch, skip_channels, frames], respectively.

    The caller feeds updated_input to the next block and sums skip outputs.
    Audio/video fusion belongs to the separator, outside this block.
    """

    def __init__(
        self,
        bottleneck_channels: int,
        hidden_channels: int,
        skip_channels: int,
        kernel_size: int,
        dilation: int,
    ):
        """Initialize nn.Module and define the layers for a noncausal block.

        Main path: pointwise Conv1d -> PReLU -> global layer norm ->
        dilated depthwise Conv1d -> PReLU -> global layer norm.
        End with separate pointwise projections for residual and skip.

        Use stride=1 and an odd kernel_size. Depthwise groups=hidden_channels;
        symmetric padding=dilation*(kernel_size-1)//2 preserves frame count.
        Global layer norm normalizes across channels AND frames per example,
        with learned per-channel scale and shift.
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
        """Return (features + residual_projection(hidden), skip_projection(hidden)).

        Both projections consume the shared main-path output independently.
        """
        x = self.conv_pw(features)
        x = self.gln1(self.prelu1(x))

        x = self.conv_dw(x)
        x = self.gln2(self.prelu2(x))

        res_proj = self.conv_res(x)
        skip_proj = self.conv_skip(x)

        return features + res_proj, skip_proj


class Separator(nn.Module):
    """Predict source masks [B, C, N, K] from encoder features [B, N, K].

    N is n_filters, C is n_sources, K is the encoder frame count.
    Returns masks only; the enclosing model applies them to encoder features.
    This initial version is noncausal and audio-only.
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
        """Initialize nn.Module and define the separator components.

        Input: global layer norm over N channels and K frames, then a
        pointwise Conv1d from n_filters to bottleneck_channels.

        Register TCNBlocks in an nn.ModuleList. Within each repeat use
        dilation=2**block_index; restart the schedule for the next repeat.
        Each block keeps bottleneck_channels residual channels and emits
        skip_channels skip channels.

        Mask head: PReLU, then pointwise Conv1d from skip_channels to
        n_sources*n_filters. Choose sigmoid masks for this initial variant.

        Future video fusion can operate on bottleneck features before TCN.
        It will require a video encoder and alignment to K audio frames;
        raw mouth crops are not accepted by this audio-only interface.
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
        """Normalize and project the input, then run the TCN blocks in order.

        Pass each block's updated_input to the next block. Sum all skip
        outputs and feed that sum to the mask head. Reshape its output
        [B, C*N, K] to [B, C, N, K] and apply sigmoid.

        Keep encoder features unchanged outside this method for subsequent
        multiplication by the masks. Source order is unspecified for PIT.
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
    """Audio-only separation model with independent encoder/separator/decoder.

    Input mixture: [B, T]. Output: {'predicted_sources': [B, n_sources, T]}.
    T is the padded batch length supplied by collate_fn. Per-example lengths
    remain in the batch for loss masking, metrics and saving predictions.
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
        """Initialize nn.Module, Encoder, Separator and Decoder.

        Encoder and Decoder share kernel size and stride, not weight tensors.
        Separator uses its own tcn_kernel_size and the requested source count.
        Store encoder kernel size and stride for input-length handling.
        Require positive dimensions, repeat/block counts, and
        1 <= encoder_stride <= encoder_kernel_size to avoid coverage gaps.

        Future video support belongs in a separate video encoder and fusion
        module feeding the separator. This initial implementation uses audio.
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
        """Separate [B, T] mono audio and return a dict for Trainer.process_batch.

        Remember original T. Right-pad the waveform to length T_pad such that
        T_pad >= encoder_kernel_size and
        (T_pad - encoder_kernel_size) % encoder_stride == 0.
        This covers the last samples and supports T < encoder_kernel_size.

        Encode, predict masks, broadcast encoder features over the source
        axis, multiply by masks and decode. Trim waveforms to original T.
        Return {'predicted_sources': waveforms}, not a bare tensor.

        Extra batch fields allow model(**batch); they are unused for now.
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
