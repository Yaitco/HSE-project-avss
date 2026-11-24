from itertools import permutations
import torch
from torch import nn


class PITSISNRi(nn.Module):
    """
    Calculate negative SI-SNR loss with optional PIT.

    Args:
        eps (float): Small constant for numerical stability.
        max_si_snr (float | None): Upper limit for SI-SNR in dB.
            None disables clipping.
        pit (bool): If True, choose the best source permutation.
            If False, match predictions and targets by source index.
    """

    def __init__(self, eps: float = 1e-8, max_si_snr=None, pit=False) -> None:
        super().__init__()
        self.eps = eps
        self.max_si_snr = max_si_snr
        self.pit = pit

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

        if not self.pit:
            score = self.si_snr(s_hat, s)
            if self.max_si_snr is not None:
                score = score.clamp(max=self.max_si_snr)

            return {"loss": -score.mean()}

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
