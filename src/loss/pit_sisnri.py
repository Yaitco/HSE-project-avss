"""
Float32 SI-SNR training loss with optional permutation-invariant source matching.
"""

from itertools import permutations
import torch
from torch import nn


class PITSISNRi(nn.Module):
    """
    Minimize negative mean SI-SNR with optional source permutations.

    Despite the class name, the loss does not subtract a mixture baseline. Inputs
    are centered over time; lengths are not masked, so use aligned fixed-length audio.
    """

    def __init__(self, eps: float = 1e-8, max_si_snr=None, pit=False) -> None:
        """
        Configure numerical stabilization, score clipping and source matching.

        Args:
            eps (float): Stabilizer for energy ratios.
            max_si_snr (float | None): Optional per-source score cap in dB.
            pit (bool): Select the best reference permutation per mixture; False
                preserves source order.
        """
        super().__init__()
        self.eps = eps
        self.max_si_snr = max_si_snr
        self.pit = pit

    def si_snr(self, s_hat: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        """
        Compute mean-centered SI-SNR in float32.

        Args:
            s_hat (Tensor): Predicted waveforms (..., T).
            s (Tensor): Broadcast-compatible reference waveforms (..., T).

        Returns:
            scores (Tensor): SI-SNR in dB over the leading dimensions.
        """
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
        """
        Average source scores and negate them for minimization.

        Args:
            predicted_sources (Tensor): Predicted sources (B, C, T).
            sources (Tensor): Aligned reference sources (B, C, T).
            **batch: Additional batch fields, ignored.

        Returns:
            losses (dict): Scalar loss under the loss key.
        """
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
