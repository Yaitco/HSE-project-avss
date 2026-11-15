from torchmetrics.audio.stoi import ShortTimeObjectiveIntelligibility

from src.metrics.separation_metric import SeparationMetric


class STOI(SeparationMetric):
    def __init__(self, sample_rate=16000, name="STOI"):
        super().__init__(sample_rate=sample_rate, name=name)

        self.metric = ShortTimeObjectiveIntelligibility(sample_rate, extended=False)
