"""
Length-aware SDR improvement using the shared SI-SNR-based source assignment.
"""

import torch
from torchmetrics.functional.audio import signal_distortion_ratio

from src.metrics.separation_metric import SeparationMetric


class SDRi(SeparationMetric):
    """
    Subtract mixture SDR from prediction SDR and average over mixtures and sources.

    Source assignment comes from SI-SNR matching. TorchMetrics uses a 512-tap
    distortion filter. Optional mean removal applies equally to predictions,
    references and the mixture baseline; it changes the evaluation protocol.
    """

    needs_cpu = False

    def __init__(self, name="SDRI", zero_mean=False):
        """
        Configure SDR improvement and optional DC removal.

        Args:
            name (str): Metric name used in logs.
            zero_mean (bool): Remove each valid waveform mean before both SDR
                calculations.
        """
        super().__init__(name=name)
        self.zero_mean = zero_mean

    def score_batch(self, prepared):
        """
        Group equal valid lengths, score source pairs and average their improvement.

        Args:
            prepared (dict): Matched predictions, targets, mixture and CPU sample
                lengths.

        Returns:
            score (float): Mean SDR improvement in dB.
        """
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
