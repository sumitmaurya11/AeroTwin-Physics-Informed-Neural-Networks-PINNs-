"""Loss functions for the AeroTwin Physics-Informed Neural Network.

The training objective combines:

1. A supervised data loss.
2. An incompressible continuity residual loss.
3. Horizontal and vertical Navier-Stokes momentum residual losses.

This module only constructs and combines losses. Training, optimization,
datasets, and model architecture remain in separate project components.

The continuity and Navier-Stokes equations use candidate physics assumptions.
The default air properties in ``navier_stokes.py`` are provisional and have
not been verified against the AeroTwin dataset.
"""

import math
from dataclasses import dataclass

import torch
from torch import Tensor

try:
    from .continuity import calculate_continuity_residual
    from .navier_stokes import (
        FluidProperties,
        calculate_momentum_residuals,
    )
except ImportError:
    # Support running this module directly from the project directory.
    from continuity import calculate_continuity_residual
    from navier_stokes import (
        FluidProperties,
        calculate_momentum_residuals,
    )


@dataclass(frozen=True)
class PhysicsLossComponents:
    """Total and individual values used to monitor PINN training."""

    total_loss: Tensor
    data_loss: Tensor
    continuity_loss: Tensor
    momentum_loss: Tensor


def validate_loss_weight(name: str, value: float) -> float:
    """Validate and return a finite, non-negative physics-loss weight."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number.")

    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite.")
    if value < 0.0:
        raise ValueError(f"{name} must be positive or zero.")

    return value


def validate_data_tensors(predictions: Tensor, targets: Tensor) -> None:
    """Validate supervised predictions and targets shaped ``[N, 3]``."""
    if predictions.ndim != 2:
        raise ValueError(
            f"Expected predictions shaped [N, 3], but received "
            f"{tuple(predictions.shape)}."
        )
    if predictions.shape[1] != 3:
        raise ValueError(
            f"Expected predictions in (u, v, p) order, but received "
            f"{predictions.shape[1]} columns."
        )
    if targets.shape != predictions.shape:
        raise ValueError(
            f"Predictions and targets must have the same shape [N, 3]. "
            f"Received {tuple(predictions.shape)} and {tuple(targets.shape)}."
        )


def validate_loss_value(name: str, value: Tensor) -> None:
    """Check that a scalar loss tensor is finite."""
    if value.ndim != 0:
        raise RuntimeError(f"{name} must be scalar, but has shape {tuple(value.shape)}.")
    if not torch.isfinite(value).all():
        raise RuntimeError(f"{name} contains a non-finite value.")


def calculate_data_loss(predictions: Tensor, targets: Tensor) -> Tensor:
    """Calculate the supervised mean-squared data loss.

    ``predictions`` and ``targets`` must contain ``(u, v, p)`` in the same
    ``[N, 3]`` column order. The result is:

        L_data = mean((predictions - targets)^2)

    Predictions remain connected to the model graph because no detach or
    gradient-disabling operation is used.
    """
    validate_data_tensors(predictions, targets)

    loss = torch.mean((predictions - targets) ** 2)
    validate_loss_value("Data loss", loss)
    return loss


def calculate_continuity_loss(
    predictions: Tensor,
    inputs: Tensor,
) -> Tensor:
    """Calculate the mean-squared incompressible continuity loss.

    Uses ``calculate_continuity_residual`` to obtain
    ``f_c = du/dx + dv/dy`` and calculates:

        L_continuity = mean(f_c^2)
    """
    residual = calculate_continuity_residual(predictions, inputs)

    loss = torch.mean(residual ** 2)
    validate_loss_value("Continuity loss", loss)
    return loss


def calculate_momentum_loss(
    predictions: Tensor,
    inputs: Tensor,
    fluid_properties: FluidProperties | None = None,
) -> Tensor:
    """Calculate the mean-squared horizontal and vertical momentum loss.

    The loss is:

        L_momentum = mean(f_u^2) + mean(f_v^2)

    It reuses ``calculate_momentum_residuals`` and can accept the same
    configurable ``FluidProperties`` object used for Navier-Stokes calculations.
    """
    horizontal_residual, vertical_residual = calculate_momentum_residuals(
        predictions,
        inputs,
        fluid_properties,
    )

    loss = (
        torch.mean(horizontal_residual ** 2)
        + torch.mean(vertical_residual ** 2)
    )
    validate_loss_value("Momentum loss", loss)
    return loss


def calculate_total_physics_loss(
    predicted_data: Tensor,
    actual_data: Tensor,
    physics_inputs: Tensor,
    lambda_c: float = 1.0,
    lambda_m: float = 1.0,
    physics_predictions: Tensor | None = None,
    fluid_properties: FluidProperties | None = None,
) -> PhysicsLossComponents:
    """Calculate data loss, physics losses, and their weighted total.

    Parameters
    ----------
    predicted_data : torch.Tensor
        Supervised PINN predictions shaped ``[N, 3]`` in ``(u, v, p)`` order.
    actual_data : torch.Tensor
        Dataset targets shaped ``[N, 3]`` in the same order.
    physics_inputs : torch.Tensor
        Differentiable collocation coordinates shaped ``[N, 3]`` in
        ``(t, x, y)`` order.
    lambda_c : float
        Non-negative weight for the continuity loss. Default: 1.0.
    lambda_m : float
        Non-negative weight for the momentum loss. Default: 1.0.
    physics_predictions : torch.Tensor or None
        Optional separate physics predictions shaped ``[N, 3]``. By default,
        ``predicted_data`` is used at both supervised and physics points.
    fluid_properties : FluidProperties or None
        Optional density and viscosity configuration passed to Navier-Stokes.

    Returns
    -------
    PhysicsLossComponents
        A dataclass containing the total loss and individual data, continuity,
        and momentum losses.

    Notes
    -----
    The combined objective is:

        L_total = L_data
                  + lambda_c * L_continuity
                  + lambda_m * L_momentum

    No normalization is added: this is a direct MSE implementation with the
    dataset values and provisional physical properties as currently supplied.
    """
    lambda_c = validate_loss_weight("lambda_c", lambda_c)
    lambda_m = validate_loss_weight("lambda_m", lambda_m)

    data_loss = calculate_data_loss(predicted_data, actual_data)

    if physics_predictions is None:
        physics_predictions = predicted_data

    continuity_loss = calculate_continuity_loss(
        physics_predictions,
        physics_inputs,
    )
    momentum_loss = calculate_momentum_loss(
        physics_predictions,
        physics_inputs,
        fluid_properties,
    )

    total_loss = (
        data_loss
        + lambda_c * continuity_loss
        + lambda_m * momentum_loss
    )
    validate_loss_value("Total loss", total_loss)

    return PhysicsLossComponents(
        total_loss=total_loss,
        data_loss=data_loss,
        continuity_loss=continuity_loss,
        momentum_loss=momentum_loss,
    )


# Descriptive alias for training modules.
calculate_physics_loss = calculate_total_physics_loss
