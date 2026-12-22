"""Utilities for standardizing AeroTwin target variables ``(u, v, p)``."""

import torch
from torch import Tensor


class TargetNormalizer:
    """Fit and apply per-target standard-score normalization.

    Statistics are learned independently for the three output columns from the
    tensor passed to :meth:`fit`, which should contain training targets only.
    Standard deviations use the sample convention (``correction=1``).
    """

    def __init__(self) -> None:
        """Initialize an unfitted normalizer with no learned statistics."""
        self.mean: Tensor | None = None
        self.std: Tensor | None = None

    @staticmethod
    def _validate_targets(targets: Tensor) -> None:
        """Require a finite floating-point tensor shaped ``[N, 3]``."""
        if not isinstance(targets, Tensor):
            raise TypeError("targets must be a torch.Tensor.")
        if targets.ndim != 2 or targets.shape[1] != 3:
            raise ValueError(
                f"targets must have shape [N, 3], got {tuple(targets.shape)}."
            )
        if targets.shape[0] < 2:
            raise ValueError("targets must contain at least two rows to fit sample standard deviation.")
        if not targets.is_floating_point():
            raise TypeError("targets must have a floating-point dtype.")
        if not torch.isfinite(targets).all().item():
            raise ValueError("targets must contain only finite values.")

    def fit(self, training_targets: Tensor) -> "TargetNormalizer":
        """Learn per-column mean and sample standard deviation from training data.

        Args:
            training_targets: Finite floating-point tensor shaped ``[N, 3]``
                in ``(u, v, p)`` order. Use only the training partition to avoid
                leaking validation statistics.

        Returns:
            This normalizer, allowing ``normalizer.fit(targets).normalize(...)``.

        Raises:
            TypeError: If the input is not a floating-point PyTorch tensor.
            ValueError: If its shape is invalid, it has fewer than two rows, or
                it contains non-finite values.
        """
        self._validate_targets(training_targets)
        mean = training_targets.mean(dim=0)
        std = training_targets.std(dim=0, correction=1)

        self.mean = mean
        self.std = std
        return self

    def _validate_fitted(self) -> tuple[Tensor, Tensor]:
        """Return fitted statistics or raise if fit() has not succeeded."""
        if self.mean is None or self.std is None:
            raise RuntimeError("TargetNormalizer must be fitted before transformation.")
        return self.mean, self.std

    def _validate_transform_tensor(self, values: Tensor) -> tuple[Tensor, Tensor]:
        """Validate transformation input and align statistics to its device/dtype."""
        mean, std = self._validate_fitted()
        if not isinstance(values, Tensor):
            raise TypeError("values must be a torch.Tensor.")
        if values.ndim != 2 or values.shape[1] != 3:
            raise ValueError(f"values must have shape [N, 3], got {tuple(values.shape)}.")
        if not values.is_floating_point():
            raise TypeError("values must have a floating-point dtype.")
        if not torch.isfinite(values).all().item():
            raise ValueError("values must contain only finite values.")
        aligned_std = std.to(
            device=values.device,
            dtype=values.dtype,
        )
        # A constant training target is normalized to zero and inverse
        # transformed to its mean without dividing by zero.
        safe_std = torch.where(
            aligned_std == 0,
            torch.ones_like(aligned_std),
            aligned_std,
        )
        return mean.to(device=values.device, dtype=values.dtype), safe_std

    def normalize(self, targets: Tensor) -> Tensor:
        """Standardize target columns using the fitted training statistics.

        The transformation is ``(targets - mean) / safe_std``. It preserves
        the input tensor's device and its autograd connection.

        Args:
            targets: Floating-point tensor shaped ``[N, 3]``.

        Returns:
            A normalized tensor of the same shape, device, and dtype.

        Raises:
            RuntimeError: If the normalizer has not been fitted.
            TypeError: If targets are not a floating-point tensor.
            ValueError: If targets have an invalid shape or non-finite values.
        """
        mean, std = self._validate_transform_tensor(targets)
        return (targets - mean) / std

    def inverse_transform(self, predictions: Tensor) -> Tensor:
        """Convert normalized predictions back to original target scales.

        This computes ``predictions * safe_std + mean`` without detaching the
        predictions, preserving their device and computational graph so losses
        in original units can backpropagate through this operation.

        Args:
            predictions: Floating-point normalized predictions shaped ``[N, 3]``.

        Returns:
            Predictions in the original ``(u, v, p)`` scales, with autograd
            connectivity preserved.

        Raises:
            RuntimeError: If the normalizer has not been fitted.
            TypeError: If predictions are not a floating-point tensor.
            ValueError: If predictions have an invalid shape or non-finite values.
        """
        mean, std = self._validate_transform_tensor(predictions)
        return predictions * std + mean
