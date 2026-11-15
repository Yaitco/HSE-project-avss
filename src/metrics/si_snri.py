from itertools import permutations

import torch

from src.loss.pit_sisnri import PITSISNRi
from src.metrics.base_metric import BaseMetric


class SISNRi(BaseMetric):
    def __init__(self, eps: float = 1e-8, name: str = "SI-SNRi"):
        super().__init__(name=name)
        self.si_snr = PITSISNRi(eps=eps).si_snr

    @torch.no_grad()
    def __call__(self, predicted_sources, sources, mixture, lengths, **batch):
        advance = []

        for b in range(sources.size(0)):
            length = int(lengths[b])

            s_hat = predicted_sources[b, :, :length]
            s = sources[b, :, :length].to(s_hat.device)
            x = mixture[b, :length].to(s_hat.device)

            scores = []

            for order in permutations(range(s.size(0))):
                indices = torch.tensor(order, device=s.device)
                ordered_sources = torch.index_select(s, 0, indices)

                score = self.si_snr(s_hat, ordered_sources).mean()
                scores.append(score)

            best_score = torch.stack(scores).max()
            mixture_score = self.si_snr(x.unsqueeze(0), s).mean()
            advance.append(best_score - mixture_score)

        return torch.stack(advance).mean().item()