"""
Audio-only SepFormer with overlapping chunks and dual-path attention.
"""

import torch
import torch.nn.functional as F
from torch import nn


class Chunk(nn.Module):
    """
    Split time-major features into overlapping, boundary-padded chunks.
    """

    def __init__(self, chunk_size: int = 250) -> None:
        """
        Configure the chunk size and half-chunk hop.

        Args:
            chunk_size (int): Frames per chunk; hop size is chunk_size // 2.
        """
        super().__init__()
        self.chunk_size = chunk_size
        self.step = chunk_size // 2

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        Pad the time axis and unfold it into half-overlapping chunks.

        Args:
            features (Tensor): Features (B, K, D).

        Returns:
            chunks (Tensor): Features (B, chunk_size, I, D).
        """
        remaining = features.size(1) % self.step
        if remaining == 0:
            padding_right = self.step
        else:
            padding_right = self.step + (self.step - remaining)
        features = F.pad(features, (0, 0, self.step, padding_right))
        features = features.unfold(1, self.chunk_size, self.step).permute(0, 3, 1, 2)
        return features


class OverlapAdd(nn.Module):
    """
    Sum overlapping chunks and remove the boundary padding.
    """

    def __init__(self, chunk_size: int = 250) -> None:
        """
        Configure the overlap-add grid.

        Args:
            chunk_size (int): Frames per chunk; hop size is chunk_size // 2.
        """
        super().__init__()
        self.chunk_size = chunk_size
        self.step = chunk_size // 2

    def forward(self, chunks: torch.Tensor, length: int) -> torch.Tensor:
        """
        Sum source chunks on the original temporal grid.

        Args:
            chunks (Tensor): Features (B, chunk_size, I, D).
            length (int): Original feature length before chunk padding.

        Returns:
            features (Tensor): Summed features (B, length, D).
        """
        batch_size, chunk_size, num_chunks, d_out = chunks.shape
        padded_length = (num_chunks - 1) * self.step + chunk_size
        chunks = chunks.permute(0, 3, 1, 2).reshape(
            batch_size, d_out * chunk_size, num_chunks
        )

        features = F.fold(
            chunks,
            output_size=(1, padded_length),
            kernel_size=(1, chunk_size),
            stride=(1, self.step),
        )
        features = features.squeeze(2).transpose(1, 2)

        return features[:, self.step : self.step + length, :]


class PositionalEncoding(nn.Module):
    """
    Add sinusoidal positions along the sequence axis.
    """

    def __init__(self, d_model: int) -> None:
        """
        Configure the positional feature width.

        Args:
            d_model (int): Transformer feature dimension.
        """
        super().__init__()
        self.d_model = d_model

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        Add sinusoidal positions along the sequence axis

        Args:
            features (Tensor): Sequence features (B, K, d_model).

        Returns:
            features (Tensor): Updated features with the same shape.
        """
        pos = torch.arange(features.size(1), device=features.device)
        # encoding = torch.zeros(1, features.size(1), self.d_model, device=features.device)
        encoding = torch.zeros_like(features[:1])

        for i in range(0, self.d_model, 2):
            angles = pos / (10000 ** (i / self.d_model))
            encoding[0, :, i] = torch.sin(angles)
            encoding[0, :, i + 1] = torch.cos(angles)

        return features + encoding


class TransformerLayer(nn.Module):
    """
    Apply pre-normalized self-attention and a residual feed-forward network.
    """

    def __init__(
        self, d_model: int, num_heads: int = 8, d_ff: int = 1024, dropout: float = 0.0
    ) -> None:
        """
        Configure attention and feed-forward layers.

        Args:
            d_model (int): Transformer feature dimension.
            num_heads (int): Number of attention heads.
            d_ff (int): Transformer feed-forward hidden dimension.
            dropout (float): Dropout probability in attention and feed-forward layers.
        """
        super().__init__()
        self.attention_norm = nn.LayerNorm(d_model)
        self.attention = nn.MultiheadAttention(
            d_model, num_heads, dropout=dropout, batch_first=True
        )
        self.attention_dropout = nn.Dropout(dropout)

        self.ffn_norm = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        Apply pre-normalized self-attention and a residual feed-forward network

        Args:
            features (Tensor): Sequence features (B, K, d_model).

        Returns:
            features (Tensor): Updated features with the same shape.
        """
        normalized = self.attention_norm(features)
        attention_out, _ = self.attention(
            normalized, normalized, normalized, need_weights=False
        )
        features = features + self.attention_dropout(attention_out)
        normalized = self.ffn_norm(features)
        features = features + self.ffn(normalized)

        return features


class TransformerBlock(nn.Module):
    """
    Apply positional encoding and Transformer layers with an outer residual.
    """

    def __init__(
        self,
        d_model: int,
        num_layers: int = 8,
        num_heads: int = 8,
        d_ff: int = 1024,
        dropout: float = 0.0,
    ) -> None:
        """
        Configure the Transformer stack.

        Args:
            d_model (int): Transformer feature dimension.
            num_layers (int): Transformer layers in each intra/inter stack.
            num_heads (int): Number of attention heads.
            d_ff (int): Transformer feed-forward hidden dimension.
            dropout (float): Dropout probability in attention and feed-forward layers.
        """
        super().__init__()
        self.positional = PositionalEncoding(d_model)
        self.layers = nn.ModuleList(
            [
                TransformerLayer(d_model, num_heads, d_ff, dropout)
                for _ in range(num_layers)
            ]
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        Apply positional encoding and Transformer layers with an outer residual

        Args:
            features (Tensor): Sequence features (B, K, d_model).

        Returns:
            features (Tensor): Updated features with the same shape.
        """
        residual = features
        features = self.positional(features)

        for layer in self.layers:
            features = layer(features)

        return features + residual


class SepFormerBlock(nn.Module):
    """
    Alternate intra-chunk and inter-chunk attention with global normalization.
    """

    def __init__(
        self,
        d_model: int,
        num_layers: int = 8,
        num_heads: int = 8,
        d_ff: int = 1024,
        dropout: float = 0.0,
    ) -> None:
        """
        Configure the intra/inter attention stacks.

        Args:
            d_model (int): Transformer feature dimension.
            num_layers (int): Transformer layers in each intra/inter stack.
            num_heads (int): Number of attention heads.
            d_ff (int): Transformer feed-forward hidden dimension.
            dropout (float): Dropout probability in attention and feed-forward layers.
        """
        super().__init__()
        self.intra_transformer = TransformerBlock(
            d_model, num_layers, num_heads, d_ff, dropout
        )
        self.inter_transformer = TransformerBlock(
            d_model, num_layers, num_heads, d_ff, dropout
        )
        self.intra_norm = nn.GroupNorm(1, d_model, eps=1e-8)
        self.inter_norm = nn.GroupNorm(1, d_model, eps=1e-8)

    def forward(self, chunks: torch.Tensor) -> torch.Tensor:
        """
        Apply attention within chunks and across chunk positions.

        Args:
            chunks (Tensor): Chunked features (B, chunk_size, I, d_model).

        Returns:
            chunks (Tensor): Updated features with the same shape.
        """
        batch_size, chunk_size, num_chunks, d_model = chunks.shape

        features = chunks.permute(0, 2, 1, 3).reshape(
            batch_size * num_chunks, chunk_size, d_model
        )
        features = self.intra_transformer(features)
        features = features.reshape(batch_size, num_chunks, chunk_size, d_model)

        features = self.intra_norm(features.permute(0, 3, 1, 2))
        intra = chunks + features.permute(0, 3, 2, 1)

        features = intra.reshape(batch_size * chunk_size, num_chunks, d_model)
        features = self.inter_transformer(features)
        features = features.reshape(batch_size, chunk_size, num_chunks, d_model)
        features = self.inter_norm(features.permute(0, 3, 1, 2))

        return intra + features.permute(0, 2, 3, 1)


class MaskingNetwork(nn.Module):
    """
    Predict nonnegative source masks with repeated dual-path Transformer blocks.
    """

    def __init__(
        self,
        n_feats: int = 256,
        d_model: int = 256,
        num_sources: int = 2,
        chunk_size: int = 250,
        num_blocks: int = 2,
        num_layers: int = 8,
        num_heads: int = 8,
        d_ff: int = 1024,
        dropout: float = 0.0,
    ) -> None:
        """
        Configure source-mask estimation.

        Args:
            n_feats (int): Number of audio encoder filters.
            d_model (int): Transformer feature dimension.
            num_sources (int): Number of separated sources.
            chunk_size (int): Frames per chunk; hop size is chunk_size // 2.
            num_blocks (int): Number of dual-path separator blocks.
            num_layers (int): Transformer layers in each intra/inter stack.
            num_heads (int): Number of attention heads.
            d_ff (int): Transformer feed-forward hidden dimension.
            dropout (float): Dropout probability in attention and feed-forward layers.
        """
        super().__init__()

        self.n_feats = n_feats
        self.d_model = d_model
        self.num_sources = num_sources

        self.norm = nn.GroupNorm(1, n_feats, eps=1e-8)
        self.input_projection = nn.Conv1d(n_feats, d_model, kernel_size=1, bias=False)
        self.Chunk = Chunk(chunk_size)
        self.blocks = nn.ModuleList(
            [
                SepFormerBlock(d_model, num_layers, num_heads, d_ff, dropout)
                for _ in range(num_blocks)
            ]
        )
        self.prelu = nn.PReLU()
        self.source_linear = nn.Linear(d_model, num_sources * d_model)
        self.overlap_add = OverlapAdd(chunk_size)

        self.mask_value = nn.Sequential(nn.Linear(d_model, d_model), nn.Tanh())
        self.mask_gate = nn.Sequential(nn.Linear(d_model, d_model), nn.Sigmoid())
        self.mask_head = nn.Sequential(
            nn.Linear(d_model, n_feats, bias=False), nn.ReLU()
        )

    def forward(self, h: torch.Tensor, **batch) -> dict[str, torch.Tensor]:
        """
        Project, chunk and process features to form source masks.

        Args:
            h (Tensor): Encoder features (B, n_feats, K).
            **batch: Additional batch fields, ignored.

        Returns:
            output (dict): masks with shape (B, num_sources, n_feats, K).
        """
        batch_size, _, length = h.shape
        features = self.input_projection(self.norm(h)).transpose(1, 2)
        chunks = self.Chunk(features)

        for block in self.blocks:
            chunks = block(chunks)

        chunks = self.source_linear(self.prelu(chunks))
        _, chunk_size, num_chunks, _ = chunks.shape
        chunks = chunks.reshape(
            batch_size, chunk_size, num_chunks, self.num_sources, self.d_model
        )
        chunks = chunks.permute(0, 3, 1, 2, 4).reshape(
            batch_size * self.num_sources, chunk_size, num_chunks, self.d_model
        )

        features = self.overlap_add(chunks, length)
        features = self.mask_value(features) * self.mask_gate(features)

        masks = self.mask_head(features).reshape(
            batch_size, self.num_sources, length, self.n_feats
        )

        return {"masks": masks.permute(0, 1, 3, 2).contiguous()}


class SepFormer(nn.Module):
    """
    Separate mono mixtures with a learned waveform encoder and dual-path masks.
    """

    def __init__(
        self,
        n_feats=256,
        d_model=256,
        num_sources=2,
        chunk_size=250,
        num_blocks=2,
        num_layers=8,
        num_heads=8,
        d_ff=1024,
        dropout=0.0,
    ):
        """
        Configure the waveform encoder, masking network and decoder.

        Args:
            n_feats (int): Number of audio encoder filters.
            d_model (int): Transformer feature dimension.
            num_sources (int): Number of separated sources.
            chunk_size (int): Frames per chunk; hop size is chunk_size // 2.
            num_blocks (int): Number of dual-path separator blocks.
            num_layers (int): Transformer layers in each intra/inter stack.
            num_heads (int): Number of attention heads.
            d_ff (int): Transformer feed-forward hidden dimension.
            dropout (float): Dropout probability in attention and feed-forward layers.
        """
        super().__init__()

        self.num_sources = num_sources
        self.n_feats = n_feats

        self.encoder = nn.Sequential(
            nn.Conv1d(1, n_feats, kernel_size=16, stride=8, bias=False), nn.ReLU()
        )

        self.masking = MaskingNetwork(
            n_feats=n_feats,
            d_model=d_model,
            num_sources=num_sources,
            chunk_size=chunk_size,
            num_blocks=num_blocks,
            num_layers=num_layers,
            num_heads=num_heads,
            d_ff=d_ff,
            dropout=dropout,
        )

        self.decoder = nn.ConvTranspose1d(
            n_feats, 1, kernel_size=16, stride=8, bias=False
        )

    def forward(self, mixture: torch.Tensor, **batch):
        """
        Pad to the encoder stride, separate sources and trim decoded audio.

        Args:
            mixture (Tensor): Mono mixtures (B, T).
            **batch: Additional batch fields, ignored.

        Returns:
            output (dict): predicted_sources with shape (B, num_sources, T).
        """
        batch_size, length = mixture.shape

        padded_length = max(length, 16)
        remaining = (padded_length - 16) % 8

        if remaining != 0:
            padded_length += 8 - remaining

        mixture = F.pad(mixture, (0, padded_length - length))
        h = self.encoder(mixture.unsqueeze(1))

        masks = self.masking(h)["masks"]
        masked_h = masks * h.unsqueeze(1)

        masked_h = masked_h.reshape(
            batch_size * self.num_sources, self.n_feats, h.size(-1)
        )
        sources = self.decoder(masked_h)

        sources = sources.reshape(batch_size, self.num_sources, padded_length)
        sources = sources[:, :, :length]

        return {"predicted_sources": sources}
