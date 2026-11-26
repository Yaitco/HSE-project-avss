import torch
from torchmetrics.functional.audio import signal_distortion_ratio

from src.metrics.separation_metric import SeparationMetric


class SDRi(SeparationMetric):
    """Measure SDR improvement, optionally removing each signal's mean."""

    needs_cpu = False

    def __init__(self, name="SDRI", zero_mean=False):
        super().__init__(name=name)
        self.zero_mean = zero_mean

    def score_batch(self, prepared):
        predictions = prepared["predictions"]
        targets = prepared["targets"]
        mixture = prepared["mixture"]
        lengths = prepared["lengths"]
        total = 0.0
        for length in lengths.unique().tolist():
            indices = torch.where(lengths == length)[0].to(predictions.device)
            s_hat = predictions[indices, :, :length]
            s = targets[indices, :, :length]
            x = mixture[indices, :length].unsqueeze(1).expand_as(s)
            restored_sdr = signal_distortion_ratio(s_hat, s, zero_mean=self.zero_mean)
            mixture_sdr = signal_distortion_ratio(x, s, zero_mean=self.zero_mean)
            total = total + (restored_sdr - mixture_sdr).sum()
        return (total / (targets.size(0) * targets.size(1))).item()
