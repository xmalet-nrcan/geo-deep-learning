"""Auxiliary multi-scale consistency loss for change detection decoders."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class MultiScaleConsistencyLoss(nn.Module):
    """
    Auxiliary loss that encourages multi-scale prediction consistency.

    Penalizes disagreement between intermediate decoder heads and the final
    prediction, encouraging all scales to converge toward the same answer.
    This acts as self-distillation from the final head to intermediate heads.

    Usage:
        consistency_loss = MultiScaleConsistencyLoss()
        # In training_step, after getting outputs:
        aux_loss = consistency_loss(outputs)
        total_loss = main_loss + 0.1 * aux_loss
    """

    def __init__(self, temperature: float = 2.0) -> None:
        super().__init__()
        self.temperature = temperature

    def forward(self, outputs: list[Tensor]) -> Tensor:
        """
        Compute KL divergence between intermediate and final predictions.

        Args:
            outputs: List of decoder outputs [p_c4, p_c3, p_c2, p_c1, final].

        Returns:
            Scalar consistency loss.

        """
        if len(outputs) <= 1:
            return torch.tensor(0.0, device=outputs[0].device)

        final = outputs[-1]
        target_size = final.shape[2:]
        # Teacher: detached final prediction as soft targets
        teacher_probs = F.softmax(final.detach() / self.temperature, dim=1)

        total_loss = torch.tensor(0.0, device=final.device, dtype=final.dtype)
        count = 0

        for pred in outputs[:-1]:
            # Resize intermediate prediction to final resolution
            if pred.shape[2:] != target_size:
                pred = F.interpolate(
                    pred, size=target_size, mode="bilinear", align_corners=False
                )

            student_log_probs = F.log_softmax(pred / self.temperature, dim=1)
            kl = F.kl_div(student_log_probs, teacher_probs, reduction="batchmean")
            total_loss = total_loss + kl
            count += 1

        if count > 0:
            total_loss = total_loss / count * (self.temperature**2)

        return total_loss
