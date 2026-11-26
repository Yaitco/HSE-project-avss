"""
Video-conditioned dual-path Transformer separation with shared speaker weights.
"""

import torch
from torch import nn
import torch.nn.functional as F

from src.model.v_tcn import VTCN


class AudioEncoder(nn.Module):
    """
    Encode mono audio using a linear strided convolution.
    """

    def __init__(self, bias: bool, d_model: int = 256, encoder_kernel_size: int = 16):
        """
        Configure the strided audio encoder.

        Args:
            bias (bool): Enable bias parameters in the supported layers.
            d_model (int): Transformer feature dimension.
            encoder_kernel_size (int): Audio encoder/decoder kernel size in samples.
        """
        super().__init__()
        self.conv1d = nn.Conv1d(
            1,
            d_model,
            kernel_size=encoder_kernel_size,
            stride=encoder_kernel_size // 2,
            bias=bias,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Encode audio after caller-side temporal padding.

        Args:
            x (Tensor): Waveforms (B, 1, T).

        Returns:
            features (Tensor): Encoded audio (B, d_model, K).
        """
        return self.conv1d(x)


class VisualEncoder(nn.Module):
    """
    Extract shared Lipreading features and refine them with a trainable VTCN.
    """

    def __init__(self, video_encoder: nn.Module, d_model: int = 256):
        """
        Configure the extractor and VTCN projection.

        Args:
            video_encoder (nn.Module): Shared extractor producing video features (B,
                512, F).
            d_model (int): Transformer feature dimension.
        """
        super().__init__()

        self.lip_embedding_extractor = video_encoder
        self.V_TCN = VTCN(d_model)
        self.d_model = d_model

    def forward(self, v: torch.Tensor) -> torch.Tensor:
        """
        Refine frame-level video features without changing their frame count.

        Args:
            v (Tensor): Preprocessed crops (B, 1, F, 88, 88).

        Returns:
            features (Tensor): Refined video features (B, d_model, F).
        """
        H_v = self.lip_embedding_extractor(v)
        H_v = self.V_TCN(H_v)
        return H_v


class Chunk(nn.Module):
    """
    Split channel-first audio features into half-overlapping chunks.
    """

    def __init__(self, chunk_size: int = 160):
        """
        Configure the audio chunk grid.

        Args:
            chunk_size (int): Frames per chunk; hop size is chunk_size // 2.
        """
        super().__init__()
        self.chunk_size = chunk_size
        self.hop_size = chunk_size // 2

    def forward(self, H_x: torch.Tensor) -> torch.Tensor:
        """
        Pad feature boundaries and unfold the temporal axis.

        Args:
            H_x (Tensor): Audio features (B, D, K).

        Returns:
            chunks (Tensor): Features (B, D, chunk_size, I).
        """
        remaining = H_x.size(-1) % self.hop_size

        padding_right = 0
        if remaining != 0:
            padding_right = self.hop_size - remaining

        H_x = F.pad(H_x, (self.hop_size, padding_right))
        H_x_prime = H_x.unfold(2, self.chunk_size, self.hop_size)
        H_x_prime = H_x_prime.permute(0, 1, 3, 2)

        return H_x_prime


class PositionalEncoding2D(nn.Module):
    """
    Encode within-chunk and across-chunk positions with sinusoidal features.
    """

    def __init__(self, d_model: int = 256, chunk_size: int = 160):
        """
        Configure the two-dimensional position grid.

        Args:
            d_model (int): Transformer feature dimension.
            chunk_size (int): Frames per chunk; hop size is chunk_size // 2.
        """
        super().__init__()
        self.d_model = d_model
        self.chunk_size = chunk_size

    def forward(self, H_x_prime: torch.Tensor):
        """
        Add audio positions and expose the matching video-position grid.

        Args:
            H_x_prime (Tensor): Chunked audio (B, D, chunk_size, I); D is divisible by
                four.

        Returns:
            audio (Tensor): Position-encoded chunks with the input shape.
            video_positions (Tensor): Chunk-position encoding (1, D, I).
        """
        num_chunks = H_x_prime.size(-1)
        c = torch.arange(1, self.chunk_size + 1, device=H_x_prime.device)
        c = c.view(1, 1, self.chunk_size, 1)
        i = torch.arange(1, num_chunks + 1, device=H_x_prime.device)
        i = i.view(1, 1, 1, num_chunks)

        frequency = 10000 ** (
            torch.arange(0, self.d_model, 4, device=H_x_prime.device) / self.d_model
        )
        frequency = frequency.view(1, -1, 1, 1)

        PE = torch.zeros_like(H_x_prime[:1])
        part = self.d_model // 2

        PE[:, :part:2] = torch.sin(c / frequency)
        PE[:, 1:part:2] = torch.cos(c / frequency)
        PE[:, part::2] = torch.sin(i / frequency)
        PE[:, part + 1 :: 2] = torch.cos(i / frequency)

        PE_v = PE[:, :, self.chunk_size // 2 - 1, :]
        return H_x_prime + PE, PE_v


class IntraTransformer(nn.Module):
    """
    Apply shared Transformer layers along each audio chunk.
    """

    def __init__(
        self,
        d_ff: int,
        dropout: float,
        bias: bool,
        d_model: int = 256,
        num_heads: int = 8,
        num_intra_layers: int = 8,
    ):
        """
        Configure the intra-chunk attention stack.

        Args:
            d_ff (int): Transformer feed-forward hidden dimension.
            dropout (float): Dropout probability in attention and feed-forward layers.
            bias (bool): Enable bias parameters in the supported layers.
            d_model (int): Transformer feature dimension.
            num_heads (int): Number of attention heads.
            num_intra_layers (int): Number of intra-chunk Transformer layers.
        """
        super().__init__()
        self.layers = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    d_model=d_model,
                    nhead=num_heads,
                    dim_feedforward=d_ff,
                    dropout=dropout,
                    activation="relu",
                    batch_first=True,
                    norm_first=False,
                    bias=bias,
                )
                for _ in range(num_intra_layers)
            ]
        )

    def forward(self, H_x_prime: torch.Tensor) -> torch.Tensor:
        """
        Attend along the within-chunk axis.

        Args:
            H_x_prime (Tensor): Chunked features (B, d_model, chunk_size, I).

        Returns:
            features (Tensor): Updated chunks with the same shape.
        """
        B, N, C, num_chunks = H_x_prime.shape
        H_x_double_prime = H_x_prime.permute(0, 3, 2, 1)
        H_x_double_prime = H_x_double_prime.reshape(B * num_chunks, C, N)

        for layer in self.layers:
            H_x_double_prime = layer(H_x_double_prime)

        H_x_double_prime = H_x_double_prime.reshape(B, num_chunks, C, N)
        H_x_double_prime = H_x_double_prime.permute(0, 3, 2, 1)
        return H_x_double_prime


class CrossModalTransformer(nn.Module):
    """
    Fuse speaker video queries with audio keys and values across chunks.
    """

    def __init__(
        self,
        d_ff: int,
        dropout: float,
        bias: bool,
        d_model: int = 256,
        num_heads: int = 8,
    ):
        """
        Configure cross-modal attention and its feed-forward path.

        Args:
            d_ff (int): Transformer feed-forward hidden dimension.
            dropout (float): Dropout probability in attention and feed-forward layers.
            bias (bool): Enable bias parameters in the supported layers.
            d_model (int): Transformer feature dimension.
            num_heads (int): Number of attention heads.
        """
        super().__init__()
        self.attention = nn.MultiheadAttention(
            d_model, num_heads, dropout=dropout, bias=bias, batch_first=True
        )
        self.attention_dropout = nn.Dropout(dropout)
        self.attention_norm = nn.LayerNorm(d_model, bias=bias)
        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, d_ff, bias=bias),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model, bias=bias),
            nn.Dropout(dropout),
        )
        self.feed_forward_norm = nn.LayerNorm(d_model, bias=bias)

    def forward(
        self, H_x_double_prime: torch.Tensor, H_v: torch.Tensor
    ) -> torch.Tensor:
        """
        Fuse audio and video at matching chunk positions.

        Args:
            H_x_double_prime (Tensor): Encoded audio (B, D, chunk_size, I).
            H_v (Tensor): Speaker video features (B, D, I), already temporally aligned.

        Returns:
            features (Tensor): Fused audio/video features (B, D, chunk_size, I).
        """
        B, N, C, num_chunks = H_x_double_prime.shape
        audio = H_x_double_prime.permute(0, 2, 3, 1)
        audio = audio.reshape(B * C, num_chunks, N)

        video = H_v.transpose(1, 2)
        video = video.unsqueeze(1)
        video = video.repeat(1, C, 1, 1)
        video = video.reshape(B * C, num_chunks, N)

        attention_out, _ = self.attention(video, audio, audio, need_weights=False)

        H_f = audio + video + self.attention_dropout(attention_out)
        H_f = self.attention_norm(H_f)
        H_f = H_f + self.feed_forward(H_f)
        H_f = self.feed_forward_norm(H_f)
        H_f = H_f.reshape(B, C, num_chunks, N)
        H_f = H_f.permute(0, 3, 1, 2)

        return H_f


class InterTransformer(nn.Module):
    """
    Apply shared Transformer layers across the chunk index.
    """

    def __init__(
        self,
        d_ff: int,
        dropout: float,
        bias: bool,
        d_model: int = 256,
        num_heads: int = 8,
        num_inter_layers: int = 7,
    ):
        """
        Configure the inter-chunk attention stack.

        Args:
            d_ff (int): Transformer feed-forward hidden dimension.
            dropout (float): Dropout probability in attention and feed-forward layers.
            bias (bool): Enable bias parameters in the supported layers.
            d_model (int): Transformer feature dimension.
            num_heads (int): Number of attention heads.
            num_inter_layers (int): Number of inter-chunk Transformer layers.
        """
        super().__init__()
        self.layers = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    d_model=d_model,
                    nhead=num_heads,
                    dim_feedforward=d_ff,
                    dropout=dropout,
                    activation="relu",
                    batch_first=True,
                    norm_first=False,
                    bias=bias,
                )
                for _ in range(num_inter_layers)
            ]
        )

    def forward(self, H_f: torch.Tensor) -> torch.Tensor:
        """
        Attend along the across-chunk axis.

        Args:
            H_f (Tensor): Chunked features (B, d_model, chunk_size, I).

        Returns:
            features (Tensor): Updated chunks with the same shape.
        """
        B, N, C, num_chunks = H_f.shape
        M_prime = H_f.permute(0, 2, 3, 1)
        M_prime = M_prime.reshape(B * C, num_chunks, N)

        for layer in self.layers:
            M_prime = layer(M_prime)
        M_prime = M_prime.reshape(B, C, num_chunks, N)
        M_prime = M_prime.permute(0, 3, 1, 2)

        return M_prime


class Separator(nn.Module):
    """
    Estimate one speaker mask with intra, cross-modal and inter attention.
    """

    def __init__(
        self,
        d_ff: int,
        dropout: float,
        bias: bool,
        d_model: int = 256,
        chunk_size: int = 160,
        num_heads: int = 8,
        num_intra_layers: int = 8,
        num_inter_layers: int = 7,
    ):
        """
        Configure the shared separator stacks.

        Args:
            d_ff (int): Transformer feed-forward hidden dimension.
            dropout (float): Dropout probability in attention and feed-forward layers.
            bias (bool): Enable bias parameters in the supported layers.
            d_model (int): Transformer feature dimension.
            chunk_size (int): Frames per chunk; hop size is chunk_size // 2.
            num_heads (int): Number of attention heads.
            num_intra_layers (int): Number of intra-chunk Transformer layers.
            num_inter_layers (int): Number of inter-chunk Transformer layers.
        """
        super().__init__()
        self.positional_encoding = PositionalEncoding2D(d_model, chunk_size)
        self.intra_transformer = IntraTransformer(
            d_ff, dropout, bias, d_model, num_heads, num_intra_layers
        )
        self.cross_modal_transformer = CrossModalTransformer(
            d_ff, dropout, bias, d_model, num_heads
        )
        self.inter_transformer = InterTransformer(
            d_ff, dropout, bias, d_model, num_heads, num_inter_layers
        )

    def encode_audio(self, H_x_prime):
        """
        Compute the intra-chunk audio representation once for both speakers.

        Args:
            H_x_prime (Tensor): Position-encoded audio chunks (B, D, chunk_size, I).

        Returns:
            audio (Tensor): Shared intra-chunk features with the same shape.
        """
        H_x_double_prime = self.intra_transformer(H_x_prime)
        return H_x_double_prime

    def forward(self, H_x_double_prime, H_v):
        """
        Apply speaker-conditioned fusion and inter-chunk attention.

        Args:
            H_x_double_prime (Tensor): Shared audio representation (B, D, chunk_size,
                I).
            H_v (Tensor): Aligned speaker video features (B, D, I).

        Returns:
            mask (Tensor): Sigmoid mask chunks (B, D, chunk_size, I).
        """
        H_f = self.cross_modal_transformer(H_x_double_prime, H_v)
        M_prime = self.inter_transformer(H_f)
        return torch.sigmoid(M_prime)


class OverlapAdd(nn.Module):
    """
    Average overlapping mask chunks and remove their boundary padding.
    """

    def __init__(self, chunk_size: int = 160):
        """
        Configure the overlap-add grid.

        Args:
            chunk_size (int): Frames per chunk; hop size is chunk_size // 2.
        """
        super().__init__()
        self.chunk_size = chunk_size
        self.hop_size = chunk_size // 2

    def forward(self, M_prime: torch.Tensor, K: int) -> torch.Tensor:
        """
        Average overlapping chunks and retain the original audio feature interval.

        Args:
            M_prime (Tensor): Mask chunks (B, D, chunk_size, I).
            K (int): Original encoded-audio length.

        Returns:
            mask (Tensor): Reconstructed mask (B, D, K).
        """
        B, N, C, num_chunks = M_prime.shape
        padded_length = (num_chunks - 1) * self.hop_size + C
        chunks = M_prime.reshape(B, N * C, num_chunks)

        M = F.fold(
            chunks,
            output_size=(1, padded_length),
            kernel_size=(1, C),
            stride=(1, self.hop_size),
        )
        M = M.squeeze(2)

        counts = F.fold(
            M_prime.new_ones(1, C, num_chunks),
            output_size=(1, padded_length),
            kernel_size=(1, C),
            stride=(1, self.hop_size),
        )
        counts = counts.squeeze(2)
        M = M / counts
        return M[:, :, self.hop_size : self.hop_size + K]


class AudioDecoder(nn.Module):
    """
    Decode audio features with a shared linear transposed convolution.
    """

    def __init__(self, bias: bool, d_model: int = 256, encoder_kernel_size: int = 16):
        """
        Configure the waveform decoder.

        Args:
            bias (bool): Enable bias parameters in the supported layers.
            d_model (int): Transformer feature dimension.
            encoder_kernel_size (int): Audio encoder/decoder kernel size in samples.
        """
        super().__init__()
        self.transposed_conv1d = nn.ConvTranspose1d(
            d_model,
            1,
            kernel_size=encoder_kernel_size,
            stride=encoder_kernel_size // 2,
            bias=bias,
        )

    def forward(self, H_s_hat: torch.Tensor) -> torch.Tensor:
        """
        Decode masked audio features without constraining their mean or amplitude.

        Args:
            H_s_hat (Tensor): Masked audio features (B, d_model, K).

        Returns:
            audio (Tensor): Waveforms (B, 1, T_out), before caller-side trimming.
        """
        return self.transposed_conv1d(H_s_hat)


class AVSepFormer(nn.Module):
    """
    Separate two speakers using shared audio representations and ordered mouth videos.
    """

    def __init__(
        self,
        visual_encoder: VisualEncoder,
        d_ff: int,
        dropout: float,
        bias: bool,
        d_model: int = 256,
        encoder_kernel_size: int = 16,
        chunk_size: int = 160,
        num_intra_layers: int = 8,
        num_inter_layers: int = 7,
        num_heads: int = 8,
    ):
        """
        Configure the audio encoder, video encoder, separator and decoder.

        Args:
            visual_encoder (nn.Module): Shared Lipreading/VTCN video feature encoder.
            d_ff (int): Transformer feed-forward hidden dimension.
            dropout (float): Dropout probability in attention and feed-forward layers.
            bias (bool): Enable bias parameters in the supported layers.
            d_model (int): Transformer feature dimension.
            encoder_kernel_size (int): Audio encoder/decoder kernel size in samples.
            chunk_size (int): Frames per chunk; hop size is chunk_size // 2.
            num_intra_layers (int): Number of intra-chunk Transformer layers.
            num_inter_layers (int): Number of inter-chunk Transformer layers.
            num_heads (int): Number of attention heads.
        """
        super().__init__()
        self.encoder_kernel_size = encoder_kernel_size
        self.audio_encoder = AudioEncoder(bias, d_model, encoder_kernel_size)
        self.visual_encoder = visual_encoder
        self.chunk = Chunk(chunk_size)
        self.separator = Separator(
            d_ff,
            dropout,
            bias,
            d_model,
            chunk_size,
            num_heads,
            num_intra_layers,
            num_inter_layers,
        )
        self.overlap_add = OverlapAdd(chunk_size)
        self.audio_decoder = AudioDecoder(bias, d_model, encoder_kernel_size)

    def extract_source(self, h, encoded_chunks, video_pos_encoding, mouths, length):
        """
        Align one video stream, estimate its mask and decode the target speaker.

        Args:
            h (Tensor): Original audio features (B, D, K).
            encoded_chunks (Tensor): Shared intra-chunk representation (B, D, C, I).
            video_pos_encoding (Tensor): Video-position encoding (1, D, I).
            mouths (Tensor): Preprocessed target-speaker video (B, 1, F, 88, 88).
            length (int): Output waveform length in samples.

        Returns:
            source (Tensor): Target-speaker waveform (B, 1, length).
        """
        video_features = self.visual_encoder(mouths)
        # Match video frames to audio chunks before adding their positions.
        video_features = F.interpolate(
            video_features,
            size=video_pos_encoding.size(-1),
            mode="linear",
            align_corners=False,
        )
        video_features = video_features + video_pos_encoding

        chunk_masks = self.separator(encoded_chunks, video_features)
        mask = self.overlap_add(chunk_masks, h.size(-1))
        masked_h = h * mask
        source = self.audio_decoder(masked_h)

        return source[:, :, :length]

    def forward(self, mixture, mouths1, mouths2, **batch):
        """
        Encode audio once and decode the two speaker-conditioned outputs.

        Args:
            mixture (Tensor): Mono mixtures (B, T).
            mouths1 (Tensor): Preprocessed first-speaker crops (B, 1, F, 88, 88).
            mouths2 (Tensor): Preprocessed second-speaker crops with the same layout.
            **batch: Additional batch fields, ignored.

        Returns:
            output (dict): predicted_sources (B, 2, T), in the supplied video order.
        """

        length = mixture.size(-1)
        mixture = mixture.unsqueeze(1)

        padded_length = max(length, self.encoder_kernel_size)
        step = self.encoder_kernel_size // 2
        remaining = (padded_length - self.encoder_kernel_size) % step

        if remaining != 0:
            padded_length += step - remaining
        mixture = F.pad(mixture, (0, padded_length - length))

        h = self.audio_encoder(mixture)
        chunks = self.chunk(h)
        chunks, video_pos_encoding = self.separator.positional_encoding(chunks)
        encoded_chunks = self.separator.encode_audio(chunks)

        source1 = self.extract_source(
            h, encoded_chunks, video_pos_encoding, mouths1, length
        )
        source2 = self.extract_source(
            h, encoded_chunks, video_pos_encoding, mouths2, length
        )

        predicted_sources = torch.cat([source1, source2], dim=1)
        return {"predicted_sources": predicted_sources}
