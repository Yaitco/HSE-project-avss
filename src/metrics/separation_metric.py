"""
Shared source matching, length masking and CPU/GPU separation metric execution.
"""

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import permutations
import multiprocessing

import numpy as np
import torch

from src.metrics.base_metric import BaseMetric

from pesq import pesq
from pystoi import stoi


def masked_si_snr(s_hat, s, mask, lengths, eps):
    """
    Compute SI-SNR on valid samples after removing each waveform mean.

    Args:
        s_hat (Tensor): Predicted waveforms (B, C, T).
        s (Tensor): Broadcast-compatible reference waveforms.
        mask (Tensor): Boolean valid-sample mask, broadcastable to s_hat.
        lengths (Tensor): Valid sample counts broadcastable to (B, C, 1).
        eps (float): Stabilizer for energy ratios.

    Returns:
        scores (Tensor): Per-source SI-SNR in dB, shaped (B, C).
    """
    s_hat = torch.where(mask, s_hat, 0.0)
    s = torch.where(mask, s, 0.0)
    s_hat = torch.where(mask, s_hat - s_hat.sum(-1, keepdim=True) / lengths, 0.0)
    s = torch.where(mask, s - s.sum(-1, keepdim=True) / lengths, 0.0)
    s_target = (
        (s_hat * s).sum(-1, keepdim=True) / (s.square().sum(-1, keepdim=True) + eps) * s
    )
    error = s_hat - s_target
    return 10 * torch.log10(
        (s_target.square().sum(-1) + eps) / (error.square().sum(-1) + eps)
    )


@torch.no_grad()
def prepare_sources(predicted_sources, sources, mixture, lengths, eps=1e-8, **batch):
    """
    Match references to predictions using the best mean SI-SNR permutation.

    Args:
        predicted_sources (Tensor): Predicted sources (B, C, T).
        sources (Tensor): Reference sources (B, C, T).
        mixture (Tensor): Input mixtures (B, T).
        lengths (Tensor | list[int]): Valid audio lengths in samples, shaped (B,).
        eps (float): SI-SNR energy stabilizer.
        **batch: Additional batch fields, ignored.

    Returns:
        prepared (dict): Float32 predictions, reordered targets and mixture on the
            prediction
            device; CPU lengths and per-mixture improvement scores with and without
            permutation matching. Waveforms retain their original means and amplitudes.
    """
    s_hat = predicted_sources.detach().float()
    s = sources.to(device=s_hat.device, dtype=torch.float32)
    x = mixture.to(device=s_hat.device, dtype=torch.float32)
    lengths = torch.as_tensor(lengths, device=s_hat.device).long()
    valid_lengths = lengths.reshape(-1, 1, 1)
    mask = torch.arange(s.size(-1), device=s_hat.device) < valid_lengths

    orders = torch.tensor(list(permutations(range(s.size(1)))), device=s_hat.device)
    scores = []
    for order in orders:
        score = masked_si_snr(s_hat, s[:, order], mask, valid_lengths, eps)
        scores.append(score.mean(dim=1))

    best_scores, best_indices = torch.stack(scores, dim=1).max(dim=1)
    best_orders = orders[best_indices].unsqueeze(-1).expand_as(s)
    ordered_sources = torch.gather(s, 1, best_orders)
    mixture_scores = masked_si_snr(x.unsqueeze(1), s, mask, valid_lengths, eps).mean(
        dim=1
    )
    return {
        "predictions": s_hat,
        "targets": ordered_sources,
        "mixture": x,
        "lengths": lengths.cpu(),
        "improvement": best_scores - mixture_scores,
        "ordered_improvement": scores[0] - mixture_scores,
    }


def score_audio_pair(job):
    """
    Evaluate one cropped source pair using PESQ or standard STOI.

    Args:
        job (tuple): Metric kind, prediction array, reference array and sample rate.
            PESQ uses wideband mode at 16 kHz and narrowband mode otherwise.

    Returns:
        score (float): Pairwise metric score, rounded through float32.
    """
    kind, prediction, target, sample_rate = job
    if kind == "pesq":
        mode = "wb" if sample_rate == 16000 else "nb"
        score = pesq(sample_rate, target, prediction, mode)
    else:
        score = stoi(target, prediction, sample_rate, extended=False)
    return float(np.float32(score))


def initialize_worker():
    """
    Limit each CPU metric worker to one PyTorch thread.
    """
    torch.set_num_threads(1)


@lru_cache(maxsize=None)
def metric_pool(num_workers):
    """
    Reuse a spawn-based process pool for a given CPU worker count.

    Args:
        num_workers (int): Number of worker processes.

    Returns:
        pool (ProcessPoolExecutor): Cached executor for pairwise audio metrics.
    """
    return ProcessPoolExecutor(
        max_workers=num_workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=initialize_worker,
    )


class SeparationMetric(BaseMetric):
    """
    Evaluate source-matched outputs, with optional CPU processing for perceptual
    metrics.
    """

    needs_cpu = True

    def __init__(self, sample_rate=16000, name=None, num_workers=4, eps=1e-8):
        """
        Configure pairwise metric evaluation.

        Args:
            sample_rate (int): Audio sample rate in Hz.
            name (str | None): Name used in metric logs.
            num_workers (int): CPU worker count; one evaluates pairs in the caller
                process.
            eps (float): Stabilizer used during shared SI-SNR source matching.
        """
        super().__init__(name=name)
        self.sample_rate = sample_rate
        self.num_workers = num_workers
        self.eps = eps

    @torch.no_grad()
    def __call__(self, prepared=None, **batch):
        """
        Prepare matching once or evaluate an already prepared batch.

        Args:
            prepared (dict | None): Output of prepare_sources, optionally copied to CPU.
            **batch: Predictions, references, mixture and lengths when prepared is
                absent.

        Returns:
            score (float): Mean metric score for the batch.
        """
        if prepared is None:
            prepared = prepare_sources(eps=self.eps, **batch)
            if self.needs_cpu:
                prepared = cpu_sources(prepared)
        return self.score_batch(prepared)

    def score_batch(self, prepared):
        """
        Average the perceptual score over every mixture/source pair.

        Args:
            prepared (dict): Source-matched CPU tensors with valid sample lengths.

        Returns:
            score (float): Mean PESQ or STOI score across batch and source axes.
        """
        jobs = []
        for b, length in enumerate(prepared["lengths"].tolist()):
            for i in range(prepared["targets"].size(1)):
                prediction = prepared["predictions"][b, i, :length].numpy()
                target = prepared["targets"][b, i, :length].numpy()
                jobs.append((self.kind, prediction, target, self.sample_rate))

        if self.num_workers == 1:
            scores = list(map(score_audio_pair, jobs))
        else:
            scores = list(metric_pool(self.num_workers).map(score_audio_pair, jobs))
        return sum(scores) / len(scores)


def cpu_sources(prepared):
    """
    Copy prepared tensors to CPU without changing source ordering.

    Args:
        prepared (dict): Output of prepare_sources.

    Returns:
        prepared_cpu (dict): The same fields backed by CPU tensors.
    """
    return {name: value.cpu() for name, value in prepared.items()}


def calculate_metrics(metric_funcs, batch):
    """
    Evaluate metrics while sharing SI-SNR matching and CPU copies by epsilon.

    Args:
        metric_funcs (list[BaseMetric]): Metrics to evaluate.
        batch (dict): Predictions, reference sources, mixture and valid lengths.

    Returns:
        scores (dict[str, float]): One batch-mean scalar per metric name.
    """
    results = {}
    prepared_batches = {}
    cpu_batches = {}
    for metric in metric_funcs:
        if isinstance(metric, SeparationMetric):
            if metric.eps not in prepared_batches:
                prepared_batches[metric.eps] = prepare_sources(eps=metric.eps, **batch)
            prepared = prepared_batches[metric.eps]
            if metric.needs_cpu:
                if metric.eps not in cpu_batches:
                    cpu_batches[metric.eps] = cpu_sources(prepared)
                prepared = cpu_batches[metric.eps]
            results[metric.name] = metric(prepared=prepared)
        else:
            results[metric.name] = metric(**batch)
    return results
