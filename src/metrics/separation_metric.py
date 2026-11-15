from itertools import permutations

import torch

from src.loss.pit_sisnri import PITSISNRi
from src.metrics.base_metric import BaseMetric


class SeparationMetric(BaseMetric):
    def __init__(self, sample_rate=16000, name=None):
        super().__init__(name=name)
        self.sample_rate = sample_rate
        self.si_snr = PITSISNRi().si_snr

    @torch.no_grad()
    def __call__(self, 
                 predicted_sources, 
                 sources, lengths, 
                 sample_rate, 
                 mixture,
                 **batch):
        scores = []

        for b in range(sources.size(0)):
            length = int(lengths[b])
            s_hat = predicted_sources[b, :, :length].detach().cpu().float()
            s = sources[b, :, :length].detach().cpu().float()
            x = mixture[b, :length].detach().cpu().float()
            orders = list(permutations(range(s.size(0))))
            order_scores = []

            for order in orders:
                indices = torch.tensor(order)
                ordered_sources = torch.index_select(s, 0, indices)

                score = self.si_snr(s_hat, ordered_sources).mean()
                order_scores.append(score)


            best_index = torch.stack(order_scores).argmax().item()
            best_order = orders[best_index]

            for i in range(s.size(0)):
                prediction = s_hat[i]
                target = s[best_order[i]]

                score = self.score_pair(prediction, target, x)
                scores.append(score.item())
                
        return sum(scores) / len(scores)

    def score_pair(self, prediction, target, mixture):
        score = self.metric(prediction, target)
        self.metric.reset()
        return score
