from itertools import permutations

import torch
from torch import nn


class PITSISNRi(nn.Module):
    def __init__(self, eps: float = 1e-8, max_si_snr=None) -> None:
        super().__init__()
        self.eps = eps
        self.max_si_snr = max_si_snr

    def si_snr(self, s_hat: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        s_hat = s_hat.float()
        s = s.to(device=s_hat.device, dtype=torch.float32)

        s_hat = s_hat - s_hat.mean(dim=-1, keepdim=True)
        s = s - s.mean(dim=-1, keepdim=True)
        s_target = (
            (s_hat * s).sum(dim=-1, keepdim=True)
            / ((s**2).sum(dim=-1, keepdim=True) + self.eps)
        ) * s
        e = s_hat - s_target

        return 10 * torch.log10(
            ((s_target**2).sum(dim=-1) + self.eps) / ((e**2).sum(dim=-1) + self.eps)
        )

    def forward(
        self, predicted_sources: torch.Tensor, sources: torch.Tensor, **batch
    ) -> dict[str, torch.Tensor]:
        s_hat = predicted_sources
        s = sources.to(device=s_hat.device)

        scores = []

        for order in permutations(range(s.size(1))):
            ind = torch.tensor(order, device=s.device)
            order_sources = torch.index_select(s, dim=1, index=ind)
            score = self.si_snr(s_hat, order_sources)

            if self.max_si_snr is not None:
                score = score.clamp(max=self.max_si_snr)
            scores.append(score.mean(dim=-1))

        best_score = torch.stack(scores, dim=1).max(1).values

        return {"loss": -best_score.mean()}


class OrderedSISNR(PITSISNRi):
    def forward(self, predicted_sources, sources, **batch):
        scores = self.si_snr(predicted_sources, sources)
        return {"loss": -scores.mean()}
