"""
Measure mean standard STOI on SI-SNR-matched source pairs using CPU workers.
"""

from src.metrics.separation_metric import SeparationMetric


class STOI(SeparationMetric):
    """
    Measure mean standard STOI on SI-SNR-matched source pairs using CPU workers.
    """

    kind = "stoi"

    def __init__(self, sample_rate=16000, name="STOI", num_workers=4):
        """
        Configure perceptual audio scoring.

        Args:
            sample_rate (int): Audio sample rate in Hz.
            name (str): Metric name used in logs.
            num_workers (int): CPU worker count; one evaluates pairs in the caller
                process.
        """
        super().__init__(sample_rate=sample_rate, name=name, num_workers=num_workers)
