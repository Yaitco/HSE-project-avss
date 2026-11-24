from src.metrics.separation_metric import SeparationMetric


class STOI(SeparationMetric):
    """Measure short-time objective intelligibility."""

    kind = "stoi"

    def __init__(self, sample_rate=16000, name="STOI", num_workers=4):
        super().__init__(sample_rate=sample_rate, name=name, num_workers=num_workers)
