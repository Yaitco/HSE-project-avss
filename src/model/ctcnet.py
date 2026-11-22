import torch
import torch.nn.functional as F
from torch import nn


class TemporalPyramid(nn.Module):
    def __init__(
        self,
        channels=64,
        n_levels=3,
        level_kernel_size=3,
        neighbor_kernel_size=5,
        norm_layer=nn.Identity,
    ):
        super().__init__()
        self.channels = channels

        def make_level(kernel_size, stride):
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
            make_level(level_kernel_size, 2) for _ in range(n_levels - 1)
        )
        self.neighbor_down_layers = nn.ModuleList(
            make_level(neighbor_kernel_size, 2) for _ in range(n_levels - 1)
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

    def forward(
        self,
        x,  # B 64 L
    ):  # B 64 L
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
    def __init__(self, audio_channels, video_channels=64, n_levels=5):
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
        a = self.audio_to_fusion(self.audio_pyramid(audio))
        v = self.video_to_fusion(self.video_pyramid(video))

        video_at_audio = F.interpolate(v, size=a.shape[-1])
        audio_at_video = F.interpolate(a, size=v.shape[-1])

        audio_updated = self.audio_fusion(a + video_at_audio)
        video_updated = self.video_fusion(v + audio_at_video)
        return audio_updated, video_updated


class SpeakerSeparator(nn.Module):
    def __init__(self, n_filters, n_cycles=2, n_audio_cycles=1):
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
        audio_initial = encoded_audio
        video_initial = self.video_proj(video_features)
        audio, video = audio_initial, video_initial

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


class CTCNet(nn.Module):
    def __init__(
        self,
        video_encoder,
        n_filters=128,
        encoder_kernel_size=21,
        encoder_stride=10,
        n_cycles=2,
        n_audio_cycles=5,
    ):
        super().__init__()
        self.n_filters = n_filters
        self.encoder_kernel_size = encoder_kernel_size
        self.encoder_stride = encoder_stride
        self.n_cycles = n_cycles
        self.n_audio_cycles = n_audio_cycles

        self.audio_encoder = nn.Conv1d(
            1, n_filters, encoder_kernel_size, stride=encoder_stride, bias=False
        )
        self.audio_decoder = nn.ConvTranspose1d(
            n_filters, 1, encoder_kernel_size, stride=encoder_stride, bias=False
        )
        self.video_encoder = video_encoder
        self.separator = SpeakerSeparator(n_filters, n_cycles, n_audio_cycles)

    def forward(self, mixture, mouths1, mouths2, **batch):  # B T  # B 1 F 88 88  #
        B, T = mixture.shape
        kernel = self.encoder_kernel_size
        stride = self.encoder_stride

        steps = (max(T - kernel, 0) + stride - 1) // stride
        padded_length = kernel + steps * stride
        padded_mixture = F.pad(mixture, (0, padded_length - T))
        audio_features = self.audio_encoder(padded_mixture.unsqueeze(1))

        video_features1 = self.video_encoder(mouths1)
        video_features2 = self.video_encoder(mouths2)
        mask1 = self.separator(audio_features, video_features1)
        mask2 = self.separator(audio_features, video_features2)

        masks = torch.stack((mask1, mask2), dim=1)
        masked_audio = audio_features.unsqueeze(1) * masks
        decoded = self.audio_decoder(masked_audio.flatten(0, 1))
        return {"predicted_sources": decoded.reshape(B, 2, -1)[..., :T]}
