from itertools import permutations

import torch

from src.loss.pit_sisnri import SepFormerLoss
from src.metrics.base_metric import BaseMetric


class SISNRi(BaseMetric):
    def __init__(self, eps: float = 1e-8, name: str = "SI-SNRi"):
        super().__init__(name=name)
        self.si_snr = SepFormerLoss(eps=eps).si_snr

    @torch.no_grad()
    def __call__(self, predicted_sources: torch.Tensor, 
                 sources: torch.Tensor, mixture: torch.Tensor, **batch) -> float:
        s_hat = predicted_sources
        s = sources.to(device=s_hat.device, dtype=s_hat.dtype)
        x = mixture.to(device=s_hat.device, dtype=s_hat.dtype)

        scores = []

        for order in permutations(range(s.size(1))):
            indices = torch.tensor(order, device=s.device)
            ordered_sources = torch.index_select(s, dim=1, index=indices)
            score = self.si_snr(s_hat, ordered_sources)
            scores.append(score.mean(dim=1))

        best_score = torch.stack(scores, dim=1).max(dim=1).values
        mixture_score = self.si_snr(x.unsqueeze(1), s).mean(dim=1)

        return (best_score - mixture_score).mean().item()
