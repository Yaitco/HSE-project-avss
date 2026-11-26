"""
Named metric interface used by training and inference trackers.
"""

from abc import abstractmethod


class BaseMetric:
    """
    Base class for all metrics
    """

    def __init__(self, name=None, *args, **kwargs):
        """
        Args:
            name (str | None): metric name to use in logger and writer.
        """
        self.name = name if name is not None else type(self).__name__

    @abstractmethod
    def __call__(self, **batch):
        """
        Evaluate one batch; concrete metrics implement this interface.

        Args:
            **batch: Named tensors and metadata required by the metric.

        Returns:
            score (float): Batch-mean metric value.
        """
        raise NotImplementedError()
