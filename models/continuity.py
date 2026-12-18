"""Incompressible continuity residual for the AeroTwin PINN.

The incompressible continuity equation in two dimensions is:

    f_c = du/dx + dv/dy = 0

This module combines the derivatives produced by
``models.autodiff_demo.calculate_first_derivatives`` to create the residual.
It does not calculate derivatives independently or implement other physics.
"""

import torch
from torch import Tensor

try:
    from .autodiff_demo import (
        calculate_first_derivatives,
        validate_model_inputs,
        validate_predictions,
    )
except ImportError:
    # Support running this module directly from the project directory.
    from autodiff_demo import (
        calculate_first_derivatives,
        validate_model_inputs,
        validate_predictions,
    )


def validate_continuity_inputs(predictions: Tensor, inputs: Tensor) -> None:
    """Validate continuity inputs and predictions.

    Parameters
    ----------
    predictions : torch.Tensor
        PINN predictions shaped ``[N, 3]`` in ``(u, v, p)`` order.
    inputs : torch.Tensor
        Differentiable coordinates shaped ``[N, 3]`` in ``(t, x, y)`` order.

    Raises
    ------
    ValueError
        If tensor dimensions or column counts are invalid.
    """
    validate_model_inputs(inputs)

    if predictions.ndim != 2:
        raise ValueError(
            f"Expected predictions shaped [N, 3], but received "
            f"{tuple(predictions.shape)}."
        )

    validate_predictions(predictions, inputs.shape[0])


def calculate_continuity_residual(
    predictions: Tensor,
    inputs: Tensor,
) -> Tensor:
    """Calculate the incompressible continuity residual.

    Parameters
    ----------
    predictions : torch.Tensor
        PINN predictions shaped ``[N, 3]`` with columns ``(u, v, p)``.
    inputs : torch.Tensor
        Collocation coordinates shaped ``[N, 3]`` with columns ``(t, x, y)``.
        The tensor must have ``requires_grad=True``.

    Returns
    -------
    torch.Tensor
        Continuity residual ``du/dx + dv/dy`` shaped ``[N, 1]``.

    Notes
    -----
    ``calculate_first_derivatives`` creates derivatives with
    ``create_graph=True``. Therefore, this residual remains connected to the
    PINN parameters and coordinates and can be included in a later physics loss
    without manually detaching or disabling gradients.
    """
    validate_continuity_inputs(predictions, inputs)

    # Reuse the shared automatic-differentiation implementation.
    first = calculate_first_derivatives(predictions, inputs)

    residual = first.du_dx + first.dv_dy

    expected_shape = (inputs.shape[0], 1)
    if residual.shape != expected_shape:
        raise RuntimeError(
            f"Expected continuity residual shaped {expected_shape}, but "
            f"received {tuple(residual.shape)}."
        )
    if not torch.isfinite(residual).all():
        raise RuntimeError("Continuity residual contains non-finite values.")

    return residual


# Short descriptive alias for calls that prefer a direct residual name.
continuity_residual = calculate_continuity_residual
