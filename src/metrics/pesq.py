from torchmetrics.audio.pesq import PerceptualEvaluationSpeechQuality

from src.metrics.separation_metric import SeparationMetric


class PESQ(SeparationMetric):
    def __init__(self, sample_rate=16000, name="PESQ"):
        super().__init__(sample_rate=sample_rate, name=name)

        if sample_rate == 16000:
            mode = "wb"
        elif sample_rate == 8000:
            mode = "nb"

        self.metric = PerceptualEvaluationSpeechQuality(sample_rate, mode)
