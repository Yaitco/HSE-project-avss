from itertools import permutations
import torch

from torchmetrics.functional.audio import signal_distortion_ratio
from src.metrics.separation_metric import SeparationMetric

class SDRi(SeparationMetric):
    def __init__(self, name="SDRI"):
        super().__init__(name=name)

    def score_pair(self, prediction, target, mixture):
        restored_sdr = signal_distortion_ratio(prediction, target)
        mixture_sdr = signal_distortion_ratio(mixture, target)
        return restored_sdr - mixture_sdr