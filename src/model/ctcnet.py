"""
CTCNet-style STFT separation with shared fusion and waveform/spectral refinement.

Audio is (B, T), speaker features are (B, 2, 512, V), and outputs are (B, 2, T).
Refinement tensors fold batch and speaker axes in sample-major order (B * 2).
"""

import torch
import torch.nn.functional as F
from torch import nn


class TemporalPyramid(nn.Module):
    """
    Exchange information across temporal scales and add the merged residual.
    """

    def __init__(
        self,
        channels=64,
        n_levels=3,
        level_kernel_size=3,
        neighbor_kernel_size=5,
        norm_layer=nn.Identity,
    ):
        """
        Configure the temporal scales, neighboring paths and normalization.

        Args:
            channels (int): Number of feature channels.
            n_levels (int): Number of temporal pyramid scales.
            level_kernel_size (int): Depthwise kernel size within each pyramid level.
            neighbor_kernel_size (int): Kernel size for downsampling adjacent-level
                features.
            norm_layer (Callable): Construct a normalization layer from its channel
                count.
        """
        super().__init__()
        self.channels = channels

        def make_level(kernel_size, stride):
            """
            Build a depthwise temporal convolution and its normalization.

            Args:
                kernel_size (int): Convolution kernel size.
                stride (int): Temporal stride.

            Returns:
                level (nn.Sequential): Shape-preserving or downsampling temporal stage.
            """
            conv = nn.Conv1d(
                channels,
                channels,
                kernel_size,
                stride=stride,
                padding=kernel_size // 2,
                groups=channels,
            )
            return nn.Sequential(conv, norm_layer(channels))

        self.input_level = make_level(level_kernel_size, 1)
        self.down_layers = nn.ModuleList(
            (make_level(level_kernel_size, 2) for _ in range(n_levels - 1))
        )
        self.neighbor_down_layers = nn.ModuleList(
            (make_level(neighbor_kernel_size, 2) for _ in range(n_levels - 1))
        )
        self.level_fusions = nn.ModuleList()
        for i in range(n_levels):
            in_channels = channels * (2 if i in (0, n_levels - 1) else 3)
            self.level_fusions.append(
                nn.Sequential(
                    nn.Conv1d(in_channels, channels, 1),
                    norm_layer(channels),
                    nn.PReLU(),
                )
            )
        self.merge_scales = nn.Conv1d(
            self.channels * n_levels, self.channels, kernel_size=1
        )

    def forward(self, x):
        """
        Merge neighboring pyramid scales and restore the input temporal resolution.

        Args:
            x (Tensor): Features (B, channels, K).

        Returns:
            features (Tensor): Residually updated features with the same shape.
        """
        levels = [self.input_level(x)]
        for down in self.down_layers:
            levels.append(down(levels[-1]))
        updated = []
        for i, level in enumerate(levels):
            parts = []
            if i > 0:
                parts.append(self.neighbor_down_layers[i - 1](levels[i - 1]))
            parts.append(level)
            if i + 1 < len(levels):
                parts.append(F.interpolate(levels[i + 1], size=level.shape[-1]))
            updated.append(self.level_fusions[i](torch.cat(parts, dim=1)))
        aligned = [updated[0]]
        for level in updated[1:]:
            aligned.append(F.interpolate(level, size=x.shape[-1]))
        return x + self.merge_scales(torch.cat(aligned, dim=1))


class AVFusionCycle(nn.Module):
    """
    Update audio and video streams with shared multi-scale bidirectional fusion.
    """

    def __init__(self, audio_channels, video_channels=64, n_levels=5):
        """
        Configure the audio/video pyramids and fusion projections.

        Args:
            audio_channels (int): Number of audio feature channels.
            video_channels (int): Number of input video feature channels.
            n_levels (int): Number of temporal pyramid scales.
        """
        super().__init__()
        audio = TemporalPyramid(
            audio_channels,
            n_levels,
            level_kernel_size=5,
            norm_layer=lambda c: nn.GroupNorm(1, c),
        )
        video = TemporalPyramid(
            video_channels, n_levels, level_kernel_size=3, norm_layer=nn.BatchNorm1d
        )
        self.audio_pyramid = nn.Sequential(audio, nn.PReLU(audio_channels))
        self.video_pyramid = nn.Sequential(video, nn.PReLU(video_channels))
        fusion_channels = audio_channels + video_channels
        self.audio_to_fusion = nn.Conv1d(
            audio_channels, fusion_channels, kernel_size=1, bias=False
        )
        self.video_to_fusion = nn.Conv1d(
            video_channels, fusion_channels, kernel_size=1, bias=False
        )
        self.audio_fusion = nn.Sequential(
            nn.Conv1d(fusion_channels, audio_channels, 1),
            nn.GroupNorm(1, audio_channels),
        )
        self.video_fusion = nn.Sequential(
            nn.Conv1d(fusion_channels, video_channels, 1),
            nn.GroupNorm(1, video_channels),
        )

    def forward(self, audio, video):
        """
        Exchange aligned audio/video pyramid features at each stream resolution.

        Args:
            audio (Tensor): Audio features (B, audio_channels, K).
            video (Tensor): Video features (B, video_channels, V).

        Returns:
            audio (Tensor): Updated audio features with their original shape.
            video (Tensor): Updated video features with their original shape.
        """
        a = self.audio_to_fusion(self.audio_pyramid(audio))
        v = self.video_to_fusion(self.video_pyramid(video))
        video_at_audio = F.interpolate(v, size=a.shape[-1])
        audio_at_video = F.interpolate(a, size=v.shape[-1])
        audio_updated = self.audio_fusion(a + video_at_audio)
        video_updated = self.video_fusion(v + audio_at_video)
        return (audio_updated, video_updated)


class SpeakerSeparator(nn.Module):
    """
    Produce speaker-conditioned features with recurrent shared fusion and audio-only
    passes.
    """

    def __init__(self, n_filters, n_cycles=2, n_audio_cycles=1):
        """
        Configure the shared fusion cycle and feedback projections.

        Args:
            n_filters (int): Number of learned audio feature channels.
            n_cycles (int): Number of passes through the shared audio-visual fusion
                cycle.
            n_audio_cycles (int): Audio-only pyramid passes after audio-visual fusion.
        """
        super().__init__()
        self.n_filters = n_filters
        self.n_cycles = n_cycles
        self.n_audio_cycles = n_audio_cycles
        self.video_proj = nn.Conv1d(512, 64, kernel_size=1)
        self.av_cycle = AVFusionCycle(n_filters)
        self.mask_head = nn.Conv1d(n_filters, n_filters, kernel_size=1)
        self.audio_feedback = nn.Sequential(
            nn.Conv1d(n_filters, n_filters, kernel_size=1, groups=n_filters), nn.PReLU()
        )
        self.video_feedback = nn.Sequential(
            nn.Conv1d(64, 64, kernel_size=1, groups=64), nn.PReLU()
        )

    def forward(self, encoded_audio, video_features):
        """
        Run shared fusion cycles followed by shared audio-only refinement passes.

        Args:
            encoded_audio (Tensor): Audio features (B, n_filters, K).
            video_features (Tensor): Target-speaker video features (B, 512, V).

        Returns:
            features (Tensor): Nonnegative speaker-conditioned features (B, n_filters,
                K).
        """
        audio_initial = encoded_audio
        video_initial = self.video_proj(video_features)
        audio, video = (audio_initial, video_initial)
        for cycle in range(self.n_cycles):
            if cycle > 0:
                audio = self.audio_feedback(audio_initial + audio)
                video = self.video_feedback(video_initial + video)
            audio, video = self.av_cycle(audio, video)
        for _ in range(self.n_audio_cycles):
            audio = self.av_cycle.audio_pyramid(
                self.audio_feedback(audio_initial + audio)
            )
        return F.relu(self.mask_head(audio))


def phase_differences(spectrum):
    """
    Encode adjacent-frame and adjacent-bin phase differences.

    Args:
        spectrum (Tensor): Complex spectrum with trailing dimensions (F, K).

    Returns:
        cues (Tensor): Real/imaginary temporal and frequency differences, shaped (...,
            4, F, K).
    """
    unit = spectrum / spectrum.abs().clamp_min(0.0001)
    temporal = F.pad(unit[..., 1:] * unit[..., :-1].conj(), (1, 0))
    spectral = F.pad(unit[..., 1:, :] * unit[..., :-1, :].conj(), (0, 0, 1, 0))
    return torch.stack(
        (temporal.real, temporal.imag, spectral.real, spectral.imag), dim=-3
    )


class FullbandRefinement(nn.Module):
    """
    Predict mixture-consistent spectral corrections with audio/video-guided axial
    attention.
    """

    def __init__(
        self,
        audio_channels,
        axial_attention,
        estimate_features,
        fft_size=1024,
        hop_length=128,
        max_bins=None,
        compare_video=False,
    ):
        """
        Configure the spectral grid and audio/video-guided refinement.

        Args:
            audio_channels (int): Number of audio feature channels.
            axial_attention (Callable): Construct a time/frequency attention block.
            estimate_features (Callable): Build real-valued mixture/estimate spectral
                cues.
            fft_size (int): FFT size in samples for this refinement stage.
            hop_length (int): STFT hop length in samples.
            max_bins (int | None): Number of low-frequency bins to refine; None uses all
                bins.
            compare_video (bool): Attend to both speakers with learned video-role
                embeddings.
        """
        super().__init__()
        channels = 96
        self.estimate_features = estimate_features
        self.fft_size = fft_size
        self.hop_length = hop_length
        self.max_bins = max_bins
        self.register_buffer("window", torch.hann_window(fft_size), persistent=False)
        if max_bins is not None:
            edge = torch.linspace(0.0, 1.0, max_bins)
            self.register_buffer(
                "taper", ((1.0 - edge) / 0.15).clamp(0, 1), persistent=False
            )
        self.compact = nn.Sequential(
            nn.Conv2d(19, channels, (8, 4), stride=(8, 4)),
            nn.GroupNorm(1, channels),
            nn.SiLU(),
        )
        self.audio_projection = nn.Conv1d(audio_channels, channels, 1)
        self.video_projection = nn.Conv1d(512, channels, 3, padding=1)
        self.compare_video = compare_video
        if compare_video:
            self.video_roles = nn.Parameter(torch.zeros(2, channels))
            self.compare_norm = nn.LayerNorm(channels)
            self.compare_faces = nn.MultiheadAttention(channels, 4, batch_first=True)
        self.position = nn.Conv2d(channels, channels, 3, padding=1, groups=channels)
        self.context = nn.Sequential(*(axial_attention(channels) for _ in range(3)))
        self.expand = nn.ConvTranspose2d(channels, 12, (8, 4), stride=(8, 4))
        self.local = nn.Sequential(
            nn.Conv2d(31, 24, 1),
            nn.GroupNorm(1, 24),
            nn.SiLU(),
            nn.Conv2d(24, 24, 5, padding=2, groups=24),
            nn.SiLU(),
            nn.Conv2d(24, 2, 1),
        )
        nn.init.zeros_(self.local[-1].weight)
        nn.init.zeros_(self.local[-1].bias)

    def transform(self, waveform):
        """
        Compute this stage's centered complex STFT.

        Args:
            waveform (Tensor): Waveforms (B, T).

        Returns:
            spectrum (Tensor): Complex spectra (B, fft_size // 2 + 1, K).
        """
        return torch.stft(
            waveform.float(),
            self.fft_size,
            hop_length=self.hop_length,
            window=self.window,
            return_complex=True,
        )

    def attend_to_faces(self, context, projected_video):
        """
        Attend to nearby frames from both speakers with learned role embeddings.

        Args:
            context (Tensor): Folded speaker context (B * 2, D, F, K).
            projected_video (Tensor): Folded video features (B * 2, D, V).

        Returns:
            context (Tensor): Video-conditioned context with the original shape.
        """
        n, channels, bands, frames = context.shape
        faces = projected_video.transpose(1, 2)
        other = faces.unflatten(0, (-1, 2)).flip(1).flatten(0, 1)
        keys = torch.cat(
            (faces + self.video_roles[0], other + self.video_roles[1]), dim=1
        )
        video_frames = faces.shape[1]
        positions = torch.linspace(0, video_frames - 1, frames, device=context.device)
        video_positions = torch.arange(video_frames, device=context.device)
        distance = (positions.repeat(bands)[:, None] - video_positions).abs()
        outside = (distance > 3).repeat(1, 2)
        tokens = context.permute(0, 2, 3, 1).reshape(n, bands * frames, channels)
        information, _ = self.compare_faces(
            self.compare_norm(tokens), keys, keys, attn_mask=outside, need_weights=False
        )
        return (
            (tokens + information)
            .reshape(n, bands, frames, channels)
            .permute(0, 3, 1, 2)
        )

    def forward(self, mixture, prediction, audio, video):
        """
        Add a zero-sum waveform correction from the selected spectral band.

        Args:
            mixture (Tensor): Waveform mixtures (B, T).
            prediction (Tensor): Current source waveforms (B, 2, T).
            audio (Tensor): Folded conditioned features (B * 2, audio_channels, K).
            video (Tensor): Folded video features (B * 2, 512, V).

        Returns:
            prediction (Tensor): Refined source waveforms (B, 2, T).
        """
        batch, length = mixture.shape
        full_mix = self.transform(mixture)
        mix = full_mix[:, : self.max_bins]
        estimate = self.transform(prediction.flatten(0, 1))[:, : self.max_bins]
        estimate = estimate.unflatten(0, (batch, 2))
        cues = self.estimate_features(mix, estimate)
        mixture_phase = phase_differences(mix).repeat_interleave(2, dim=0)
        estimate_phase = phase_differences(estimate)
        cues = torch.cat(
            (
                cues,
                mixture_phase,
                estimate_phase.flatten(0, 1),
                estimate_phase.flip(1).flatten(0, 1),
            ),
            dim=1,
        )
        bins, frames = mix.shape[-2:]
        padded = F.pad(cues, (0, -frames % 4, 0, -bins % 8))
        context = self.compact(padded)
        positions = context.shape[-1]
        audio_guide = F.adaptive_avg_pool1d(self.audio_projection(audio), positions)
        projected_video = self.video_projection(video)
        video_guide = F.interpolate(
            projected_video, size=positions, mode="linear", align_corners=False
        )
        context = context + (audio_guide + video_guide).unsqueeze(2)
        if self.compare_video:
            context = self.attend_to_faces(context, projected_video)
        context = self.context(context + self.position(context))
        detail = self.expand(context)[..., :bins, :frames]
        coefficients = self.local(torch.cat((cues, detail), dim=1)).float()
        coefficients = coefficients.unflatten(0, (batch, 2))
        update = torch.complex(coefficients[:, :, 0], coefficients[:, :, 1])
        update = update - update.mean(dim=1, keepdim=True)
        scale = (mix.abs() + estimate.abs().sum(1)) * 0.5
        scale = scale + 0.03 * scale.mean(dim=(-1, -2), keepdim=True)
        phase = torch.polar(torch.ones_like(mix.real), mix.angle())
        correction = update * (scale * phase)[:, None]
        if self.max_bins is not None:
            correction = correction * self.taper[None, None, :, None]
            correction = F.pad(correction, (0, 0, 0, full_mix.shape[-2] - bins))
        waveform = torch.istft(
            correction.flatten(0, 1),
            self.fft_size,
            hop_length=self.hop_length,
            window=self.window,
            length=length,
        )
        return prediction + waveform.unflatten(0, (batch, 2))


class WaveRefinement(nn.Module):
    """
    Predict zero-sum waveform corrections from conditioned audio features.
    """

    def __init__(self, width):
        """
        Configure the learned waveform correction filterbank.

        Args:
            width (int): Number of conditioning audio feature channels.
        """
        super().__init__()
        channels = 128
        self.encoder = nn.Conv1d(1, channels, 512, stride=128, padding=256, bias=False)
        self.masks = nn.Conv1d(width, channels, 1)
        self.decoder = nn.ConvTranspose1d(
            channels, 1, 512, stride=128, padding=256, bias=False
        )
        nn.init.zeros_(self.decoder.weight)

    def forward(self, features, mixture):
        """
        Decode antisymmetric corrections using the learned waveform filterbank.

        Args:
            features (Tensor): Folded conditioned features (B * 2, width, K).
            mixture (Tensor): Waveform mixtures (B, T).

        Returns:
            delta (Tensor): Corrections (B, 2, T) whose sum over sources is zero.
        """
        batch, length = mixture.shape
        latents = self.encoder(mixture[:, None]).repeat_interleave(2, 0)
        masked = latents * self.masks(features).tanh()
        delta = (
            self.decoder(masked, output_size=(batch * 2, 1, length))
            .float()
            .reshape(batch, 2, length)
        )
        return delta - delta.mean(dim=1, keepdim=True)


def estimate_features(mixture, estimate):
    """
    Build mixture magnitude and paired estimate-ratio cues.

    Args:
        mixture (Tensor): Complex mixture spectrum (B, F, K).
        estimate (Tensor): Complex source spectra (B, 2, F, K).

    Returns:
        cues (Tensor): Real-valued mixture, target and other-speaker cues (B * 2, 7, F,
            K).
    """
    mag = mixture.abs()
    estimated = estimate.abs().log1p()
    floor = mag.mean(dim=(-1, -2), keepdim=True) * 0.05 + 1e-05
    ratio = (
        estimate * mixture.conj()[:, None] / (mag.square() + floor.square())[:, None]
    )
    same = torch.stack(
        (estimated, ratio.real.clamp(-3, 3), ratio.imag.clamp(-3, 3)), dim=2
    )
    mix = mag.log1p()[:, None, None].expand(-1, 2, -1, -1, -1)
    return torch.cat((mix, same, same.flip(1)), dim=2).flatten(0, 1)


class AxialAttention(nn.Module):
    """
    Apply separate Transformer attention along time and frequency axes.
    """

    def __init__(self, channels):
        """
        Configure the time and frequency attention layers.

        Args:
            channels (int): Number of feature channels.
        """
        super().__init__()
        self.time = nn.TransformerEncoderLayer(
            channels, 4, channels * 2, dropout=0, batch_first=True, norm_first=True
        )
        self.frequency = nn.TransformerEncoderLayer(
            channels, 4, channels * 2, dropout=0, batch_first=True, norm_first=True
        )

    def forward(self, x):
        """
        Apply temporal attention per band, then frequency attention per frame.

        Args:
            x (Tensor): Spectral features (B, channels, F, K).

        Returns:
            features (Tensor): Updated spectral features with the same shape.
        """
        b, c, f, t = x.shape
        x = self.time(x.permute(0, 2, 3, 1).reshape(b * f, t, c)).reshape(b, f, t, c)
        x = self.frequency(x.transpose(1, 2).reshape(b * t, f, c)).reshape(b, t, f, c)
        return x.permute(0, 3, 2, 1).contiguous()


class ContextualEstimate(nn.Module):
    """
    Refine spectral estimates with multi-scale features and audio/video context.
    """

    def __init__(self, width):
        """
        Configure the contextual spectral correction network.

        Args:
            width (int): Number of conditioning audio feature channels.
        """
        super().__init__()

        def block(a, b, kernel=3):
            """
            Build a pointwise/depthwise spectral block with GroupNorm and SiLU.

            Args:
                a (int): Input channels.
                b (int): Output channels.
                kernel (int): Depthwise two-dimensional kernel size.

            Returns:
                block (nn.Sequential): Spectral feature block.
            """
            return nn.Sequential(
                nn.Conv2d(a, b, 1),
                nn.GroupNorm(1, b),
                nn.SiLU(),
                nn.Conv2d(b, b, kernel, padding=kernel // 2, groups=b),
                nn.SiLU(),
            )

        self.fine = block(7, 12, 5)
        self.phase = nn.Sequential(nn.Conv2d(5, 12, 1), nn.GroupNorm(1, 12))
        self.half_block = block(12, 24)
        self.quarter = block(24, 32)
        self.coarse = block(32, 48)
        self.audio = nn.Conv1d(width, 48, 1)
        self.video = nn.Conv1d(512, 48, 1)
        self.attention = nn.Sequential(AxialAttention(48), AxialAttention(48))
        self.up_quarter = block(80, 32)
        self.up_half = block(56, 24)
        self.up_fine = block(36, 12)
        self.head = nn.Conv2d(12, 2, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(
        self,
        mixture,
        estimate,
        audio,
        video,
        phase=None,
        mid_context=None,
        temporal=None,
    ):
        """
        Predict complex zero-sum corrections using spectral and cross-modal context.

        Args:
            mixture (Tensor): Complex mixture spectrum (B, F, K).
            estimate (Tensor): Current complex estimates (B, 2, F, K).
            audio (Tensor): Folded audio features (B * 2, width, K_audio).
            video (Tensor): Folded video features (B * 2, 512, V).
            phase (Tensor | None): Optional phase cues (B, 5, F, K).
            mid_context (Callable | None): Optional quarter-resolution conditioning
                block.
            temporal (tuple[Tensor] | None): Optional fine, quarter and coarse temporal
                guides.

        Returns:
            correction (Tensor): Complex spectral corrections (B, 2, F, K).
        """
        fine = self.fine(estimate_features(mixture, estimate))
        if phase is not None:
            fine = fine + self.phase(phase.repeat_interleave(2, 0))
        if temporal is not None:
            fine = fine + F.interpolate(temporal[0], size=fine.shape[-1]).unsqueeze(2)
        half = self.half_block(F.avg_pool2d(fine, 2, ceil_mode=True))
        quarter = self.quarter(F.avg_pool2d(half, 2, ceil_mode=True))
        if temporal is not None:
            quarter = quarter + F.interpolate(
                temporal[1], size=quarter.shape[-1]
            ).unsqueeze(2)
        if mid_context is not None:
            quarter = quarter + mid_context(quarter, audio, video)
        coarse = self.coarse(F.avg_pool2d(quarter, 2, ceil_mode=True))
        t = coarse.shape[-1]
        guide = F.adaptive_avg_pool1d(self.audio(audio), t) + F.interpolate(
            self.video(video), size=t
        )
        if temporal is not None:
            guide = guide + F.interpolate(temporal[2], size=t)
        coarse = self.attention(coarse + guide.unsqueeze(2))
        quarter = self.up_quarter(
            torch.cat((quarter, F.interpolate(coarse, size=quarter.shape[-2:])), dim=1)
        )
        half = self.up_half(
            torch.cat((half, F.interpolate(quarter, size=half.shape[-2:])), dim=1)
        )
        fine = self.up_fine(
            torch.cat((fine, F.interpolate(half, size=fine.shape[-2:])), dim=1)
        )
        delta = self.head(fine).float().unflatten(0, (-1, 2)).tanh()
        delta = delta - delta.mean(dim=1, keepdim=True)
        return torch.complex(delta[:, :, 0], delta[:, :, 1]) * mixture[:, None]


class EstimateRefinement(nn.Module):
    """
    Estimate local spectral corrections from the mixture and both source estimates.
    """

    def __init__(self):
        """
        Configure the local spectral correction network.
        """
        super().__init__()

        def block(a, b):
            """
            Build a pointwise/depthwise spectral block with GroupNorm and SiLU.

            Args:
                a (int): Input channels.
                b (int): Output channels.

            Returns:
                block (nn.Sequential): Spectral feature block.
            """
            return nn.Sequential(
                nn.Conv2d(a, b, 1),
                nn.GroupNorm(1, b),
                nn.SiLU(),
                nn.Conv2d(b, b, 3, padding=1, groups=b),
                nn.SiLU(),
            )

        self.fine = block(7, 12)
        self.middle = block(12, 24)
        self.deep = block(24, 32)
        self.up_mid = block(56, 24)
        self.up_fine = block(36, 12)
        self.head = nn.Conv2d(12, 2, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, mixture, estimate):
        """
        Predict local complex corrections with zero sum over speakers.

        Args:
            mixture (Tensor): Complex mixture spectrum (B, F, K).
            estimate (Tensor): Current complex source spectra (B, 2, F, K).

        Returns:
            correction (Tensor): Complex spectral corrections (B, 2, F, K).
        """
        fine = self.fine(estimate_features(mixture, estimate))
        mid = self.middle(F.avg_pool2d(fine, 2, ceil_mode=True))
        deep = self.deep(F.avg_pool2d(mid, 2, ceil_mode=True))
        deep = F.interpolate(deep, size=mid.shape[-2:], mode="nearest")
        mid = self.up_mid(torch.cat((mid, deep), dim=1))
        mid = F.interpolate(mid, size=fine.shape[-2:], mode="nearest")
        delta = (
            self.head(self.up_fine(torch.cat((fine, mid), dim=1)))
            .float()
            .unflatten(0, (-1, 2))
            .tanh()
        )
        delta = delta - delta.mean(dim=1, keepdim=True)
        return torch.complex(delta[:, :, 0], delta[:, :, 1]) * mixture[:, None]


class CTCNet(nn.Module):
    """
    Separate two speakers with STFT masks and learned waveform/spectral refinement.

    The 512-point STFT uses a hop of 128 samples. A shared frozen Lipreading
    extractor supplies video features; paired outputs preserve speaker order.
    """

    def __init__(
        self,
        video_encoder,
        n_filters=128,
        encoder_kernel_size=21,
        encoder_stride=10,
        n_cycles=2,
        n_audio_cycles=5,
    ):
        """
        Configure the shared separator, STFT projections and refinement stages.

        Args:
            video_encoder (nn.Module): Shared pretrained video extractor; always frozen
                by this model.
            n_filters (int): Number of learned audio feature channels.
            encoder_kernel_size (int): Legacy waveform-kernel metadata; the STFT size
                remains 512.
            encoder_stride (int): Legacy waveform-stride metadata; the STFT hop remains
                128.
            n_cycles (int): Number of passes through the shared audio-visual fusion
                cycle.
            n_audio_cycles (int): Audio-only pyramid passes after audio-visual fusion.
        """
        super().__init__()
        self.n_filters = n_filters
        self.encoder_kernel_size = encoder_kernel_size
        self.encoder_stride = encoder_stride
        self.n_cycles = n_cycles
        self.n_audio_cycles = n_audio_cycles
        self.video_encoder = video_encoder.requires_grad_(False).eval()
        self.separator = SpeakerSeparator(n_filters, n_cycles, n_audio_cycles)
        model = self
        width = model.n_filters
        model.audio_encoder = nn.Sequential(
            nn.GroupNorm(1, 257), nn.Conv1d(257, width, 1)
        )
        model.audio_decoder = nn.Conv1d(width, 514, 1)
        model.register_buffer("stft_window", torch.hann_window(512))
        nn.init.normal_(model.audio_decoder.weight, std=0.001)
        nn.init.zeros_(model.audio_decoder.bias)
        with torch.random.fork_rng(devices=[]):
            projection = WaveRefinement(width)
        model.add_module("wave_refinement", projection)
        with torch.random.fork_rng(devices=[]):
            model.estimate_refinement = EstimateRefinement()
        with torch.random.fork_rng(devices=[]):
            model.contextual_estimate = ContextualEstimate(width)
        model.register_buffer(
            "context_window", torch.hann_window(1024), persistent=False
        )
        model.low_band_estimate = ContextualEstimate(width)
        if not hasattr(model, "context_window"):
            model.register_buffer(
                "context_window", torch.hann_window(1024), persistent=False
            )
        frequency = torch.arange(97) * (16000 / 1024)
        model.register_buffer(
            "low_band_taper", ((1500 - frequency) / 250).clamp(0, 1), persistent=False
        )
        model.early_phase_projection = nn.Sequential(
            nn.Conv1d(4 * 257, 128, 1),
            nn.GroupNorm(1, 128),
            nn.SiLU(),
            nn.Conv1d(128, width, 1),
        )
        nn.init.zeros_(model.early_phase_projection[-1].weight)
        nn.init.zeros_(model.early_phase_projection[-1].bias)
        model.fullband_refinement = FullbandRefinement(
            width, AxialAttention, estimate_features
        )
        model.fine_band_refinement = FullbandRefinement(
            width,
            AxialAttention,
            estimate_features,
            fft_size=2048,
            hop_length=160,
            max_bins=385,
            compare_video=True,
        )
        self.latest_real_mask = None

    def stft(self, waveform):
        """
        Compute the shared 512-point, hop-128 centered STFT in float32.

        Args:
            waveform (Tensor): Waveforms (B, T).

        Returns:
            spectrum (Tensor): Complex spectra (B, 257, K).
        """
        return torch.stft(
            waveform.float(),
            n_fft=512,
            hop_length=128,
            window=self.stft_window,
            return_complex=True,
        )

    def context_phase(self, spectrum, mixture):
        """
        Build phase differences and aligned 1024-point magnitude context.

        Args:
            spectrum (Tensor): Complex 512-point mixture STFT (B, 257, K).
            mixture (Tensor): Mixture waveforms (B, T).

        Returns:
            context (Tensor): Real-valued context (B, 5, 257, K).
        """
        unit = spectrum / spectrum.abs().clamp_min(0.0001)
        time = F.pad(unit[..., 1:] * unit[..., :-1].conj(), (1, 0))
        frequency = F.pad(unit[..., 1:, :] * unit[..., :-1, :].conj(), (0, 0, 1, 0))
        long = (
            torch.stft(
                mixture.float(),
                n_fft=1024,
                hop_length=128,
                window=self.context_window,
                return_complex=True,
            )
            .abs()[:, ::2]
            .log1p()
        )
        return torch.stack(
            (time.real, time.imag, frequency.real, frequency.imag, long), dim=1
        )

    def _separate(self, mixture, video, audio_cycles=None):
        """
        Estimate paired complex masks and apply all waveform/spectral refinement stages.

        Args:
            mixture (Tensor): Mono mixtures (B, T).
            video (Tensor): Paired speaker features (B, 2, 512, V).
            audio_cycles (int | None): Temporary override of audio-only passes; restored
                afterward.

        Returns:
            sources (Tensor): Separated waveforms (B, 2, T), in video order.
        """
        B, T = mixture.shape
        m = self
        temporal = None
        video = video[..., :512, :]
        spectrum = self.stft(mixture)
        intensity = torch.log1p(spectrum.abs())
        features = m.audio_encoder(intensity)
        unit = spectrum / spectrum.abs().clamp_min(0.0001)
        phase_time = F.pad(unit[..., 1:] * unit[..., :-1].conj(), (1, 0))
        phase_freq = F.pad(unit[:, 1:] * unit[:, :-1].conj(), (0, 0, 1, 0))
        phase_delta = torch.cat(
            (phase_time.real, phase_time.imag, phase_freq.real, phase_freq.imag), dim=1
        )
        phase_delta = phase_delta * intensity.sqrt().repeat(1, 4, 1)
        features = features + m.early_phase_projection(phase_delta)
        old_cycles = m.separator.n_audio_cycles
        if audio_cycles is not None:
            m.separator.n_audio_cycles = audio_cycles
        try:
            features = m.separator(
                features.repeat_interleave(2, 0), video.flatten(0, 1)
            )
        finally:
            m.separator.n_audio_cycles = old_cycles
        logits = m.audio_decoder(features).float().unflatten(1, (2, 257))
        logits = logits.reshape(B, 2, 2, 257, -1)
        imag = logits[:, :, 1].tanh()
        real = logits[:, :, 0].softmax(dim=1)
        imag = imag - imag.mean(dim=1, keepdim=True)
        self.latest_real_mask = real
        separation = torch.complex(real, imag) * spectrum[:, None]
        result = torch.istft(
            separation.flatten(0, 1),
            n_fft=512,
            hop_length=128,
            window=m.stft_window,
            length=T,
        )
        result = result.reshape(B, 2, T)
        result = result + m.wave_refinement(features, mixture)
        predicted_spectrum = self.stft(result.flatten(0, 1)).unflatten(0, (B, 2))
        correction = m.estimate_refinement(spectrum, predicted_spectrum)
        residual = torch.istft(
            correction.flatten(0, 1),
            n_fft=512,
            hop_length=128,
            window=m.stft_window,
            length=T,
        )
        result = result + residual.reshape(B, 2, T)
        predicted_spectrum = self.stft(result.flatten(0, 1)).unflatten(0, (B, 2))
        phase = self.context_phase(spectrum, mixture)
        mid_context = getattr(m, "mid_resolution_context", None)
        visual_guide = (
            m.temporal_video_guide(temporal.flatten(0, 1))
            if temporal is not None
            else None
        )
        correction = m.contextual_estimate(
            spectrum,
            predicted_spectrum,
            features,
            video.flatten(0, 1),
            phase,
            mid_context,
            visual_guide,
        )
        residual = torch.istft(
            correction.flatten(0, 1),
            n_fft=512,
            hop_length=128,
            window=m.stft_window,
            length=T,
        )
        result = result + residual.reshape(B, 2, T)
        result = self.refine_low_band(mixture, result, features, video.flatten(0, 1))
        result = m.fullband_refinement(mixture, result, features, video.flatten(0, 1))
        result = m.fine_band_refinement(mixture, result, features, video.flatten(0, 1))
        return result

    def refine_low_band(self, mixture, result, audio, video):
        """
        Add a tapered low-frequency correction using a 1024-point STFT.

        Args:
            mixture (Tensor): Mixture waveforms (B, T).
            result (Tensor): Current source waveforms (B, 2, T).
            audio (Tensor): Folded conditioned audio features (B * 2, n_filters, K).
            video (Tensor): Folded video features (B * 2, 512, V).

        Returns:
            result (Tensor): Refined waveforms (B, 2, T).
        """
        window = self.context_window
        bins = len(self.low_band_taper)
        full_mix = torch.stft(
            mixture.float(), 1024, 128, window=window, return_complex=True
        )
        mix = full_mix[:, :bins]
        estimate = torch.stft(
            result.flatten(0, 1).float(), 1024, 128, window=window, return_complex=True
        )[:, :bins].unflatten(0, result.shape[:2])
        unit = mix / mix.abs().clamp_min(0.0001)
        time_delta = F.pad(unit[..., 1:] * unit[..., :-1].conj(), (1, 0))
        freq_delta = F.pad(unit[:, 1:] * unit[:, :-1].conj(), (0, 0, 1, 0))
        phase = torch.stack(
            (
                time_delta.real,
                time_delta.imag,
                freq_delta.real,
                freq_delta.imag,
                mix.abs().log1p(),
            ),
            dim=1,
        )
        correction = self.low_band_estimate(mix, estimate, audio, video, phase)
        correction = correction * self.low_band_taper[None, None, :, None]
        correction = F.pad(correction, (0, 0, 0, full_mix.shape[-2] - bins))
        residual = torch.istft(
            correction.flatten(0, 1), 1024, 128, window=window, length=result.shape[-1]
        )
        return result + residual.reshape_as(result)

    def auxiliary_loss(self, target):
        """
        Compare the latest real masks to source magnitude proportions.

        Requires a preceding forward call on the same batch.

        Args:
            target (Tensor): Reference source waveforms (B, 2, T).

        Returns:
            loss (Tensor): Scalar magnitude-weighted mask error.
        """
        with torch.no_grad():
            magnitude = (
                self.stft(target.flatten(0, 1)).abs().reshape_as(self.latest_real_mask)
            )
            weight = magnitude.sum(dim=1)
            expected = magnitude / weight[:, None].clamp_min(1e-07)
            weight = weight.sqrt()
        return (
            (expected - self.latest_real_mask).square() * weight[:, None]
        ).mean() / weight.mean().clamp_min(1e-07)

    def train(self, mode=True):
        """
        Set model mode while keeping the shared video encoder frozen in eval mode.

        Args:
            mode (bool): Requested training mode.

        Returns:
            model (CTCNet): This module.
        """
        super().train(mode)
        self.video_encoder.eval()
        return self

    def load_state_dict(self, state_dict, strict=True, assign=False):
        """
        Load model weights, supplying the current frozen video weights if omitted.

        Args:
            state_dict (dict): Separation checkpoint weights, optionally without
                video_encoder keys.
            strict (bool): Require matching keys after frozen extractor weights are
                supplied.
            assign (bool): Forward the tensor-assignment option to nn.Module.

        Returns:
            result (NamedTuple): Missing and unexpected keys returned by nn.Module.
        """
        if not any((key.startswith("video_encoder.") for key in state_dict)):
            state_dict = state_dict.copy()
            state_dict.update(
                {
                    "video_encoder." + key: value
                    for key, value in self.video_encoder.state_dict().items()
                }
            )
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def forward(
        self, mixture, mouths1=None, mouths2=None, video_features=None, **batch
    ):
        """
        Separate two sources using mouth videos or precomputed video features.

        Extracted video features are rounded through float16 before separation, matching
        the feature-cache precision used during training.

        Args:
            mixture (Tensor): Mono mixtures (B, T).
            mouths1 (Tensor | None): Normalized first-speaker crops (B, 1, V, 88, 88).
            mouths2 (Tensor | None): Normalized second-speaker crops with the same
                layout.
            video_features (Tensor | None): Paired features (B, 2, 512, V); bypass the
                extractor.
            **batch: Additional batch fields, ignored.

        Returns:
            output (dict): predicted_sources (B, 2, T), aligned with the supplied
                videos.
        """
        if video_features is None:
            if mouths1 is None or mouths2 is None:
                raise ValueError("Provide mouths1 and mouths2, or video_features")
            with torch.no_grad():
                first = self.video_encoder(mouths1)
                second = self.video_encoder(mouths2)
                video_features = torch.stack((first, second), dim=1).half().float()
        if video_features.ndim != 4 or video_features.shape[:3] != (
            mixture.shape[0],
            2,
            512,
        ):
            raise ValueError("Expected video_features with shape [B, 2, 512, F]")
        return {"predicted_sources": self._separate(mixture, video_features.float())}
