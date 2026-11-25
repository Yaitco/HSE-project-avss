from src.metrics.separation_metric import SeparationMetric


class SISNRi(SeparationMetric):
    """Measure SI-SNR improvement over the input mixture."""

    needs_cpu = False

    def __init__(self, eps: float = 1e-8, name: str = "SI-SNRi"):
        super().__init__(eps=eps, name=name)

    def score_batch(self, prepared):
        return prepared["improvement"].mean().item()


class OrderedSISNRi(SISNRi):
    def score_batch(self, prepared):
        return prepared["ordered_improvement"].mean().item()
