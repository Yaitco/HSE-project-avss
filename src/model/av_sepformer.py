import torch
from torch import nn
import torch.nn.functional as F

from src.model.v_tcn import VTCN


class AudioEncoder(nn.Module):
    """Encode an audio waveform into latent features."""

    def __init__(self, bias: bool, N: int = 256, L: int = 16):
        super().__init__()
        self.conv1d = nn.Conv1d(1, N, kernel_size=L, stride=L // 2, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv1d(x)


class VisualEncoder(nn.Module):
    """Extracts lip movement features and processes them with V_TCN."""

    def __init__(self, video_encoder: nn.Module, N: int = 256):
        super().__init__()

        self.lip_embedding_extractor = video_encoder
        self.V_TCN = VTCN(N)
        self.N = N

    def forward(self, v: torch.Tensor) -> torch.Tensor:
        H_v = self.lip_embedding_extractor(v)
        H_v = self.V_TCN(H_v)
        return H_v


class Chunk(nn.Module):
    """Splits audio features into chunks with 50% overlap."""

    def __init__(self, C: int = 160):
        super().__init__()
        self.C = C
        self.hop_size = C // 2

    def forward(self, H_x: torch.Tensor) -> torch.Tensor:
        remaining = H_x.size(-1) % self.hop_size

        padding_right = 0
        if remaining != 0:
            padding_right = self.hop_size - remaining

        H_x = F.pad(H_x, (self.hop_size, padding_right))
        H_x_prime = H_x.unfold(2, self.C, self.hop_size)
        H_x_prime = H_x_prime.permute(0, 1, 3, 2)

        return H_x_prime


class PositionalEncoding2D(nn.Module):
    """Apply 2D positional encoding to audio chunks and generate video positional embeddings."""

    def __init__(self, N: int = 256, C: int = 160):
        super().__init__()
        self.N = N
        self.C = C

    def forward(self, H_x_prime: torch.Tensor):
        I = H_x_prime.size(-1)
        c = torch.arange(1, self.C + 1, device=H_x_prime.device)
        c = c.view(1, 1, self.C, 1)
        i = torch.arange(1, I + 1, device=H_x_prime.device)
        i = i.view(1, 1, 1, I)

        frequency = 10000 ** (torch.arange(0, self.N, 4, device=H_x_prime.device) / self.N)
        frequency = frequency.view(1, -1, 1, 1)

        PE = torch.zeros_like(H_x_prime[:1])
        part = self.N // 2
        
        PE[:, :part:2] = torch.sin(c / frequency)
        PE[:, 1:part:2] = torch.cos(c / frequency)
        PE[:, part::2] = torch.sin(i / frequency)
        PE[:, part + 1::2] = torch.cos(i / frequency)

        PE_v = PE[:, :, self.C // 2 - 1, :]
        return H_x_prime + PE, PE_v

class IntraTransformer(nn.Module):
    """Models dependencies within each audio chunk."""

    def __init__(self, D_ff: int, dropout: float, bias: bool,
                 N: int = 256, N_head: int = 8, N_intra: int = 8):
        super().__init__()
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=N, nhead=N_head, dim_feedforward=D_ff,
                dropout=dropout, activation="relu", batch_first=True,
                norm_first=False, bias=bias
            ) for _ in range(N_intra)])

    def forward(self, H_x_prime: torch.Tensor) -> torch.Tensor:
        B, N, C, I = H_x_prime.shape
        H_x_double_prime = H_x_prime.permute(0, 3, 2, 1)
        H_x_double_prime = H_x_double_prime.reshape(B * I, C, N)

        for layer in self.layers:
            H_x_double_prime = layer(H_x_double_prime)

        H_x_double_prime = H_x_double_prime.reshape(B, I, C, N)
        H_x_double_prime = H_x_double_prime.permute(0, 3, 2, 1)
        return H_x_double_prime


class CrossModalTransformer(nn.Module):
    """Fuses audio and visual features using cross-attention."""

    def __init__(self, D_ff: int, dropout: float, bias: bool,
                 N: int = 256, N_head: int = 8):
        super().__init__()
        self.attention = nn.MultiheadAttention(
            N, N_head, dropout=dropout, bias=bias, batch_first=True
        )
        self.attention_dropout = nn.Dropout(dropout)
        self.attention_norm = nn.LayerNorm(N, bias=bias)
        self.feed_forward = nn.Sequential(
            nn.Linear(N, D_ff, bias=bias), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(D_ff, N, bias=bias), nn.Dropout(dropout)
        )
        self.feed_forward_norm = nn.LayerNorm(N, bias=bias)

    def forward(self, H_x_double_prime: torch.Tensor, H_v: torch.Tensor) -> torch.Tensor:
        B, N, C, I = H_x_double_prime.shape
        audio = H_x_double_prime.permute(0, 2, 3, 1)
        audio = audio.reshape(B * C, I, N)

        video = H_v.transpose(1, 2)
        video = video.unsqueeze(1)
        video = video.repeat(1, C, 1, 1)
        video = video.reshape(B * C, I, N)

        attention_out, _ = self.attention(video, audio, audio, need_weights=False)
        
        H_f = audio + video + self.attention_dropout(attention_out)
        H_f = self.attention_norm(H_f)
        H_f = H_f + self.feed_forward(H_f)
        H_f = self.feed_forward_norm(H_f)
        H_f = H_f.reshape(B, C, I, N)
        H_f = H_f.permute(0, 3, 1, 2)

        return H_f


class InterTransformer(nn.Module):
    """Models dependencies across chunks."""

    def __init__(self, D_ff: int, dropout: float, bias: bool,
                 N: int = 256, N_head: int = 8, N_inter: int = 7):
        super().__init__()
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=N, nhead=N_head, dim_feedforward=D_ff,
                dropout=dropout, activation="relu", batch_first=True,
                norm_first=False, bias=bias
            ) for _ in range(N_inter)])

    def forward(self, H_f: torch.Tensor) -> torch.Tensor:
        B, N, C, I = H_f.shape
        M_prime = H_f.permute(0, 2, 3, 1)
        M_prime = M_prime.reshape(B * C, I, N)

        for layer in self.layers:
            M_prime = layer(M_prime)
        M_prime = M_prime.reshape(B, C, I, N)
        M_prime = M_prime.permute(0, 3, 1, 2)

        return M_prime


class Separator(nn.Module):
    """Estimates a target speaker mask from audio and visual features."""

    def __init__(self, D_ff: int, dropout: float, bias: bool,
                 N: int = 256, C: int = 160, N_head: int = 8,
                 N_intra: int = 8, N_inter: int = 7):
        super().__init__()
        self.positional_encoding = PositionalEncoding2D(N, C)
        self.intra_transformer = IntraTransformer(
            D_ff, dropout, bias, N, N_head, N_intra
        )
        self.cross_modal_transformer = CrossModalTransformer(
            D_ff, dropout, bias, N, N_head
        )
        self.inter_transformer = InterTransformer(
            D_ff, dropout, bias, N, N_head, N_inter
        )

    def encode_audio(self, H_x_prime):
        H_x_double_prime = self.intra_transformer(H_x_prime)
        return H_x_double_prime

    def forward(self, H_x_double_prime, H_v):
        H_f = self.cross_modal_transformer(H_x_double_prime, H_v)
        M_prime = self.inter_transformer(H_f)
        return torch.sigmoid(M_prime)


class OverlapAdd(nn.Module):
    """Reconstructs a sequence by averaging overlapping chunks and removing padding."""

    def __init__(self, C: int = 160):
        super().__init__()
        self.C = C
        self.hop_size = C // 2

    def forward(self, M_prime: torch.Tensor, K: int) -> torch.Tensor:
        B, N, C, I = M_prime.shape
        padded_length = (I - 1) * self.hop_size + C
        chunks = M_prime.reshape(B, N * C, I)

        M = F.fold(chunks, output_size=(1, padded_length), kernel_size=(1, C), stride=(1, self.hop_size))
        M = M.squeeze(2)

        counts = F.fold(
            M_prime.new_ones(1, C, I), output_size=(1, padded_length), 
            kernel_size=(1, C), stride=(1, self.hop_size)
            )
        counts = counts.squeeze(2)
        M = M / counts
        return M[:, :, self.hop_size:self.hop_size + K]
    

class AudioDecoder(nn.Module):
    """Reconstructs an audio waveform from features."""

    def __init__(self, bias: bool, N: int = 256, L: int = 16):
        super().__init__()
        self.transposed_conv1d = nn.ConvTranspose1d(
            N, 1, kernel_size=L, stride=L // 2, bias=bias
        )

    def forward(self, H_s_hat: torch.Tensor) -> torch.Tensor:
        return self.transposed_conv1d(H_s_hat)


class AVSepFormer(nn.Module):
    """Separate two speakers using audio and visual information.

    The model shares audio representations between speakers and uses
    speaker-specific visual features to estimate separation masks.

    Args:
        visual_encoder: Encoder for extracting visual speech features.
        D_ff: Feed-forward hidden dimension.
        dropout: Dropout probability.
        bias: Whether to use bias in supported layers.
        N: Number of audio encoder channels.
        L: Audio encoder kernel size.
        C: Audio chunk size.
        N_intra: Number of intra-chunk Transformer layers.
        N_inter: Number of inter-chunk Transformer layers.
        N_head: Number of attention heads.
    """

    def __init__(self, visual_encoder: VisualEncoder,
                 D_ff: int, dropout: float, bias: bool,
                 N: int = 256, L: int = 16, C: int = 160,
                 N_intra: int = 8, N_inter: int = 7, N_head: int = 8):
        super().__init__()
        self.L = L
        self.audio_encoder = AudioEncoder(bias, N, L)
        self.visual_encoder = visual_encoder
        self.chunk = Chunk(C)
        self.separator = Separator(
            D_ff, dropout, bias, N, C, N_head, N_intra, N_inter
        )
        self.overlap_add = OverlapAdd(C)
        self.audio_decoder = AudioDecoder(bias, N, L)

    def extract_source(self, H_x, H_x_double_prime, PE_v, v, T):
        H_v = self.visual_encoder(v)
        # Match video frames to audio chunks before adding their positions.
        H_v = F.interpolate(H_v, size=PE_v.size(-1), mode="linear", align_corners=False)
        H_v = H_v + PE_v

        M_prime = self.separator(H_x_double_prime, H_v)
        M = self.overlap_add(M_prime, H_x.size(-1))
        H_s_hat = H_x * M
        s_hat = self.audio_decoder(H_s_hat)

        return s_hat[:, :, :T]

    def forward(self, mixture, mouths1, mouths2, **batch):
        """Separate two speakers conditioned on their lip movements.

        Args:
            mixture: Mixed audio waveform of shape (B, T).
            mouths1: Video frames of the first speaker.
            mouths2: Video frames of the second speaker.
            **batch: Additional unused batch arguments.

        Returns:
            Dictionary containing "predicted_sources", a tensor
            of shape (B, 2, T).
        """
        
        T = mixture.size(-1)
        x = mixture.unsqueeze(1)

        padded_length = max(T, self.L)
        step = self.L // 2
        remaining = (padded_length - self.L) % step

        if remaining != 0:
            padded_length += step - remaining
        x = F.pad(x, (0, padded_length - T))

        H_x = self.audio_encoder(x)
        H_x_prime = self.chunk(H_x)
        H_x_prime, PE_v = self.separator.positional_encoding(H_x_prime)
        H_x_double_prime = self.separator.encode_audio(H_x_prime)

        s1_hat = self.extract_source(H_x, H_x_double_prime, PE_v, mouths1, T)
        s2_hat = self.extract_source(H_x, H_x_double_prime, PE_v, mouths2, T)

        predicted_sources = torch.cat([s1_hat, s2_hat], dim=1)
        return {"predicted_sources": predicted_sources}
