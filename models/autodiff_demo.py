"""Automatic-differentiation demonstration for the AeroTwin PINN.

This module calculates derivatives of the PINN predictions
``(u, v, p)`` with respect to the inputs ``(t, x, y)``.  The derivatives
are calculated from the neural-network predictions using
``torch.autograd.grad``; the derivative columns in the CSV are not used.

All functions preserve the computational graph needed for higher derivatives
and for later physics-loss backpropagation.
"""

from dataclasses import dataclass

import torch
from torch import Tensor, nn

try:
    from .pinn_architecture import PINN
except ImportError:
    # Allows ``python models/autodiff_demo.py`` to run from the project root.
    from pinn_architecture import PINN


@dataclass(frozen=True)
class FirstDerivatives:
    """First derivatives of each prediction, each stored as ``[N, 1]``."""

    du_dt: Tensor
    du_dx: Tensor
    du_dy: Tensor
    dv_dt: Tensor
    dv_dx: Tensor
    dv_dy: Tensor
    dp_dt: Tensor
    dp_dx: Tensor
    dp_dy: Tensor


@dataclass(frozen=True)
class SecondSpatialDerivatives:
    """Second spatial derivatives required by the Navier-Stokes equations."""

    d2u_dx2: Tensor
    d2u_dy2: Tensor
    d2v_dx2: Tensor
    d2v_dy2: Tensor


def validate_model_inputs(inputs: Tensor) -> None:
    """Validate an input tensor before automatic differentiation."""
    if inputs.ndim != 2:
        raise ValueError(
            f"Expected inputs shaped [N, 3], but received {tuple(inputs.shape)}."
        )
    if inputs.shape[1] != 3:
        raise ValueError(
            f"Expected input columns (t, x, y), but received {inputs.shape[1]} columns."
        )
    if not inputs.requires_grad:
        raise ValueError(
            "Collocation inputs must have requires_grad=True so PyTorch can "
            "calculate derivatives with respect to t, x, and y."
        )


def validate_predictions(predictions: Tensor, number_of_points: int) -> None:
    """Validate that predictions have the required ``[N, 3]`` shape."""
    expected_shape = (number_of_points, 3)
    if predictions.shape != expected_shape:
        raise ValueError(
            f"Expected predictions shaped [N, 3], but received "
            f"{tuple(predictions.shape)}."
        )


def coordinate_derivative(
    values: Tensor,
    inputs: Tensor,
    coordinate_index: int,
    retain_graph: bool = True,
) -> Tensor:
    """Calculate one derivative of ``values`` with respect to a coordinate.

    Parameters
    ----------
    values : torch.Tensor
        A column tensor shaped ``[N, 1]``.
    inputs : torch.Tensor
        Collocation inputs shaped ``[N, 3]`` in ``(t, x, y)`` order.
    coordinate_index : int
        0 for t, 1 for x, and 2 for y.
    retain_graph : bool
        Keep the graph when more derivatives remain to be calculated.

    Returns
    -------
    torch.Tensor
        A derivative tensor shaped ``[N, 1]``.

    ``create_graph=True`` makes the returned derivative itself differentiable,
    enabling second derivatives and physics-loss gradients. ``retain_graph=True``
    prevents PyTorch from freeing the shared graph while other derivatives are
    still being calculated. The final graph operation should normally pass
    ``retain_graph=False``.
    """
    if coordinate_index not in (0, 1, 2):
        raise ValueError("coordinate_index must be 0 (t), 1 (x), or 2 (y).")
    if values.shape != (inputs.shape[0], 1):
        raise ValueError(
            f"Expected values shaped [N, 1], but received {tuple(values.shape)}."
        )

    gradient = torch.autograd.grad(
        outputs=values.sum(),
        inputs=inputs,
        create_graph=True,
        retain_graph=retain_graph,
        allow_unused=False,
    )[0]

    return gradient[:, coordinate_index:coordinate_index + 1]


def calculate_first_derivatives(
    predictions: Tensor,
    inputs: Tensor,
) -> FirstDerivatives:
    """Calculate all requested first derivatives from PINN predictions.

    Predictions are ordered ``(u, v, p)`` and inputs are ordered ``(t, x, y)``.
    Every returned tensor has shape ``[N, 1]``.
    """
    validate_model_inputs(inputs)
    validate_predictions(predictions, inputs.shape[0])

    u = predictions[:, 0:1]
    v = predictions[:, 1:2]
    p = predictions[:, 2:3]

    derivatives = (
        (u, 0, True),
        (u, 1, True),
        (u, 2, True),
        (v, 0, True),
        (v, 1, True),
        (v, 2, True),
        (p, 0, True),
        (p, 1, True),
        (p, 2, True),
    )

    calculated = [
        coordinate_derivative(values, inputs, coordinate_index, retain_graph)
        for values, coordinate_index, retain_graph in derivatives
    ]

    return FirstDerivatives(
        du_dt=calculated[0],
        du_dx=calculated[1],
        du_dy=calculated[2],
        dv_dt=calculated[3],
        dv_dx=calculated[4],
        dv_dy=calculated[5],
        dp_dt=calculated[6],
        dp_dx=calculated[7],
        dp_dy=calculated[8],
    )


def calculate_second_spatial_derivatives(
    first: FirstDerivatives,
    inputs: Tensor,
) -> SecondSpatialDerivatives:
    """Calculate the four second spatial derivatives needed for Navier-Stokes.

    Returns tensors shaped ``[N, 1]``:

    - d2u/dx2: derivative of du/dx with respect to x
    - d2u/dy2: derivative of du/dy with respect to y
    - d2v/dx2: derivative of dv/dx with respect to x
    - d2v/dy2: derivative of dv/dy with respect to y
    """
    validate_model_inputs(inputs)

    d2u_dx2 = coordinate_derivative(first.du_dx, inputs, 1, retain_graph=True)
    d2u_dy2 = coordinate_derivative(first.du_dy, inputs, 2, retain_graph=True)
    d2v_dx2 = coordinate_derivative(first.dv_dx, inputs, 1, retain_graph=True)
    d2v_dy2 = coordinate_derivative(first.dv_dy, inputs, 2, retain_graph=True)

    return SecondSpatialDerivatives(
        d2u_dx2=d2u_dx2,
        d2u_dy2=d2u_dy2,
        d2v_dx2=d2v_dx2,
        d2v_dy2=d2v_dy2,
    )


def calculate_all_derivatives(
    model: nn.Module,
    inputs: Tensor,
) -> tuple[Tensor, FirstDerivatives, SecondSpatialDerivatives]:
    """Run a PINN and calculate all demonstrated first and second derivatives."""
    validate_model_inputs(inputs)

    predictions = model(inputs)
    validate_predictions(predictions, inputs.shape[0])

    first = calculate_first_derivatives(predictions, inputs)
    second = calculate_second_spatial_derivatives(first, inputs)

    all_derivatives = (
        first.du_dt,
        first.du_dx,
        first.du_dy,
        first.dv_dt,
        first.dv_dx,
        first.dv_dy,
        first.dp_dt,
        first.dp_dx,
        first.dp_dy,
        second.d2u_dx2,
        second.d2u_dy2,
        second.d2v_dx2,
        second.d2v_dy2,
    )

    expected_shape = (inputs.shape[0], 1)
    for derivative in all_derivatives:
        if derivative.shape != expected_shape:
            raise RuntimeError(
                f"Unexpected derivative shape {tuple(derivative.shape)}; "
                f"expected {expected_shape}."
            )
        if not torch.isfinite(derivative).all():
            raise RuntimeError("A calculated derivative contains non-finite values.")

    return predictions, first, second


def run_demo(number_of_points: int = 32) -> None:
    """Create a random PINN and print output and derivative shapes."""
    model = PINN()

    # Clone-like random coordinates create a leaf tensor with require_grad=True.
    # This is required because autograd differentiates with respect to inputs.
    inputs = torch.rand(number_of_points, 3, requires_grad=True)

    predictions, first, second = calculate_all_derivatives(model, inputs)

    print("Predictions shape:", tuple(predictions.shape))
    print("du/dt shape:", tuple(first.du_dt.shape))
    print("du/dx shape:", tuple(first.du_dx.shape))
    print("d2u/dx2 shape:", tuple(second.d2u_dx2.shape))
    print("All demonstrated derivatives are finite.")

    # A backward pass verifies that higher derivatives can propagate gradients.
    physics_style_sum = (
        second.d2u_dx2.sum()
        + second.d2u_dy2.sum()
        + second.d2v_dx2.sum()
        + second.d2v_dy2.sum()
    )
    physics_style_sum.backward()

    print("Input gradients exist:", inputs.grad is not None)
    print(
        "Model parameter gradients:",
        sum(parameter.grad is not None for parameter in model.parameters()),
        "/",
        sum(1 for _ in model.parameters()),
    )


if __name__ == "__main__":
    run_demo()
