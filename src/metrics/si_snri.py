"""
SI-SNR improvement with permutation-invariant or fixed source ordering.
"""

from src.metrics.separation_metric import SeparationMetric


class SISNRi(SeparationMetric):
    """
    Measure SI-SNR improvement after choosing the best reference permutation.
    """

    needs_cpu = False

    def __init__(self, eps: float = 1e-8, name: str = "SI-SNRi"):
        """
        Configure GPU-capable SI-SNR improvement.

        Args:
            eps (float): SI-SNR energy stabilizer.
            name (str): Metric name used in logs.
        """
        super().__init__(eps=eps, name=name)

    def score_batch(self, prepared):
        """
        Average permutation-matched SI-SNR improvement over mixtures.

        Args:
            prepared (dict): Output of prepare_sources.

        Returns:
            score (float): Mean SI-SNR improvement in dB.
        """
        return prepared["improvement"].mean().item()


class OrderedSISNRi(SISNRi):
    """
    Measure SI-SNR improvement with predictions and targets in their original order.
    """

    def score_batch(self, prepared):
        """
        Average fixed-order improvement without hiding speaker swaps.

        Args:
            prepared (dict): Output of prepare_sources.

        Returns:
            score (float): Mean ordered SI-SNR improvement in dB.
        """
        return prepared["ordered_improvement"].mean().item()
