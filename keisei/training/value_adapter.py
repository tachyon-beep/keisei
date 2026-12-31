"""Value-head adapters for dual-contract model support.

Encapsulates loss computation differences between scalar-value models
(BaseModel) and multi-head W/D/L models (KataGoBaseModel) so the
unified training loop never branches on model type.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod

import torch
import torch.nn.functional as F


def wdl_cross_entropy_loss(
    value_logits: torch.Tensor, value_cats: torch.Tensor,
) -> torch.Tensor:
    """Train only labelled rows; ignored heads have no backward connection."""
    labelled = value_cats >= 0
    if not labelled.any():
        return value_logits.new_zeros((), dtype=torch.float32)
    return F.cross_entropy(value_logits[labelled].float(), value_cats[labelled])


class ValueHeadAdapter(ABC):
    """Interface for value-head loss computation and scalar projection."""

    @abstractmethod
    def scalar_value_from_output(self, value_output: torch.Tensor) -> torch.Tensor:
        """Project model's value output to a scalar (batch,) for GAE."""
        ...

    @abstractmethod
    def compute_value_loss(
        self,
        value_output: torch.Tensor,
        returns: torch.Tensor | None,
        value_cats: torch.Tensor | None,
        score_targets: torch.Tensor | None,
        score_pred: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute value loss appropriate for the model contract."""
        ...

    def scalar_value_blended(
        self, value_logits: torch.Tensor, score_lead: torch.Tensor,
    ) -> torch.Tensor:
        """Blend W/D/L value with score for GAE. Default: ignore score_lead."""
        return self.scalar_value_from_output(value_logits)


class ScalarValueAdapter(ValueHeadAdapter):
    """For BaseModel: tanh-activated scalar value, MSE loss vs returns."""

    def scalar_value_from_output(self, value_output: torch.Tensor) -> torch.Tensor:
        return value_output.squeeze(-1)

    def compute_value_loss(
        self,
        value_output: torch.Tensor,
        returns: torch.Tensor | None,
        value_cats: torch.Tensor | None = None,
        score_targets: torch.Tensor | None = None,
        score_pred: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if returns is None:
            raise ValueError("ScalarValueAdapter requires returns")
        return F.mse_loss(value_output.squeeze(-1), returns)


class MultiHeadValueAdapter(ValueHeadAdapter):
    """For KataGoBaseModel: W/D/L cross-entropy + score MSE."""

    def __init__(self, lambda_value: float = 1.5, lambda_score: float = 0.02,
                 score_blend_alpha: float = 0.0) -> None:
        if not math.isfinite(lambda_value) or lambda_value < 0:
            raise ValueError(f"lambda_value must be >= 0, got {lambda_value}")
        if not math.isfinite(lambda_score) or lambda_score < 0:
            raise ValueError(f"lambda_score must be >= 0, got {lambda_score}")
        if not (0.0 <= score_blend_alpha <= 1.0):
            raise ValueError(
                f"score_blend_alpha must be in [0, 1], got {score_blend_alpha}"
            )
        self.lambda_value = lambda_value
        self.lambda_score = lambda_score
        self.score_blend_alpha = score_blend_alpha

    def scalar_value_from_output(self, value_output: torch.Tensor) -> torch.Tensor:
        # value_output is value_logits (batch, 3) — W/D/L
        value_probs = F.softmax(value_output, dim=-1)
        return value_probs[:, 0] - value_probs[:, 2]  # P(W) - P(L)

    def scalar_value_blended(
        self, value_logits: torch.Tensor, score_lead: torch.Tensor,
    ) -> torch.Tensor:
        """Blend W/D/L value with score prediction for GAE.

        score_lead: (batch, 1) squeezed to (batch,), clamped to [-1, 1].
        """
        wdl_value = self.scalar_value_from_output(value_logits)
        score_value = score_lead.squeeze(-1).clamp(-1, 1)
        alpha = self.score_blend_alpha
        if alpha == 0.0:
            return wdl_value
        return (1 - alpha) * wdl_value + alpha * score_value

    def compute_value_loss(
        self,
        value_output: torch.Tensor,
        returns: torch.Tensor | None = None,
        value_cats: torch.Tensor | None = None,
        score_targets: torch.Tensor | None = None,
        score_pred: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if value_cats is None:
            raise ValueError("MultiHeadValueAdapter requires value_cats")
        if score_targets is None:
            raise ValueError("MultiHeadValueAdapter requires score_targets")
        if score_pred is None:
            raise ValueError("MultiHeadValueAdapter requires score_pred")

        value, score = self.loss_components(value_output, value_cats, score_pred, score_targets)
        return self.lambda_value * value + self.lambda_score * score

    def loss_components(
        self, value_output: torch.Tensor, value_cats: torch.Tensor,
        score_pred: torch.Tensor, score_targets: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Unweighted losses; disconnected heads cannot contaminate the trunk."""
        value = value_output.new_zeros((), dtype=torch.float32)
        if self.lambda_value:
            value = wdl_cross_entropy_loss(value_output, value_cats)
        score = score_pred.new_zeros((), dtype=torch.float32)
        if self.lambda_score:
            score = F.mse_loss(score_pred.float().squeeze(-1), score_targets)
        return value, score


def get_value_adapter(
    model_contract: str,
    lambda_value: float = 1.5,
    lambda_score: float = 0.02,
    score_blend_alpha: float = 0.0,
) -> ValueHeadAdapter:
    """Return the appropriate adapter for a model contract type."""
    if model_contract == "scalar":
        return ScalarValueAdapter()
    elif model_contract == "multi_head":
        return MultiHeadValueAdapter(
            lambda_value=lambda_value, lambda_score=lambda_score,
            score_blend_alpha=score_blend_alpha,
        )
    else:
        raise ValueError(f"Unknown model contract: {model_contract}")
