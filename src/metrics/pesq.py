from src.metrics.separation_metric import SeparationMetric


class PESQ(SeparationMetric):
    kind = "pesq"

    def __init__(self, sample_rate=16000, name="PESQ", num_workers=4):
        super().__init__(sample_rate=sample_rate, name=name, num_workers=num_workers)
