"""Analytical residual checks for the existing AeroTwin physics functions.

Run from the project root with::

    python -m tests.test_poiseuille_physics

The test uses a differentiable analytical Poiseuille solution only. It does
not load the AeroTwin CSV, initialize/train a PINN, or update model parameters.
"""

from collections.abc import Callable

import torch
from torch import Tensor

from models.continuity import calculate_continuity_residual
from models.navier_stokes import FluidProperties, calculate_momentum_residuals
from models.physics_loss import calculate_total_physics_loss


RHO = 1.0
NU = 1.0
MU = 1.0
PRESSURE_CONSTANT = 0.0
ABS_TOL = 1e-10
REL_TOL = 1e-10


def make_test_coordinates() -> Tensor:
    """Make a grid spanning the channel centre and points near both walls."""
    x_values = torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0], dtype=torch.float64)
    y_values = torch.tensor(
        [-0.5, -0.49, -0.25, 0.0, 0.25, 0.49, 0.5],
        dtype=torch.float64,
    )
    x_grid, y_grid = torch.meshgrid(x_values, y_values, indexing="ij")
    time_grid = torch.zeros_like(x_grid)
    coordinates = torch.stack(
        (time_grid.reshape(-1), x_grid.reshape(-1), y_grid.reshape(-1)),
        dim=1,
    )
    return coordinates.requires_grad_(True)


def analytical_poiseuille_solution(inputs: Tensor) -> Tensor:
    """Evaluate ``(u, v, p)`` using differentiable PyTorch operations.

    Zero-valued quadratic terms preserve graph connectivity for derivatives
    that are mathematically zero, allowing the existing second-derivative
    autodiff implementation to evaluate all requested derivatives.
    """
    time = inputs[:, 0:1]
    x_coord = inputs[:, 1:2]
    y_coord = inputs[:, 2:3]

    u = 1.0 - 4.0 * y_coord.square() + 0.0 * (x_coord.square() + time.square())
    v = 0.0 * (time.square() + x_coord.square() + y_coord.square())
    pressure = (
        -8.0 * RHO * NU * x_coord
        + PRESSURE_CONSTANT
        + 0.0 * (time.square() + y_coord.square())
    )
    return torch.cat((u, v, pressure), dim=1)


def coordinate_derivative(values: Tensor, inputs: Tensor, coordinate_index: int) -> Tensor:
    """Differentiate a scalar output column with respect to t, x, or y."""
    full_gradient = torch.autograd.grad(
        outputs=values.sum(),
        inputs=inputs,
        create_graph=True,
        retain_graph=True,
        allow_unused=False,
    )[0]
    return full_gradient[:, coordinate_index : coordinate_index + 1]


def calculate_analytical_derivatives(
    predictions: Tensor,
    inputs: Tensor,
) -> dict[str, Tensor]:
    """Calculate all required first derivatives and selected second derivatives."""
    u = predictions[:, 0:1]
    v = predictions[:, 1:2]
    pressure = predictions[:, 2:3]

    u_t = coordinate_derivative(u, inputs, 0)
    u_x = coordinate_derivative(u, inputs, 1)
    u_y = coordinate_derivative(u, inputs, 2)
    v_t = coordinate_derivative(v, inputs, 0)
    v_x = coordinate_derivative(v, inputs, 1)
    v_y = coordinate_derivative(v, inputs, 2)
    p_t = coordinate_derivative(pressure, inputs, 0)
    p_x = coordinate_derivative(pressure, inputs, 1)
    p_y = coordinate_derivative(pressure, inputs, 2)

    return {
        "u_t": u_t,
        "u_x": u_x,
        "u_y": u_y,
        "u_yy": coordinate_derivative(u_y, inputs, 2),
        "v_t": v_t,
        "v_x": v_x,
        "v_y": v_y,
        "v_xx": coordinate_derivative(v_x, inputs, 1),
        "v_yy": coordinate_derivative(v_y, inputs, 2),
        "p_t": p_t,
        "p_x": p_x,
        "p_y": p_y,
    }


def check_analytical_derivatives(predictions: Tensor, inputs: Tensor) -> float:
    """Assert all autograd derivatives match the closed-form Poiseuille values."""
    derivatives = calculate_analytical_derivatives(predictions, inputs)
    y_coord = inputs[:, 2:3]
    expected = {
        "u_t": torch.zeros_like(y_coord),
        "u_x": torch.zeros_like(y_coord),
        "u_y": -8.0 * y_coord,
        "u_yy": torch.full_like(y_coord, -8.0),
        "v_t": torch.zeros_like(y_coord),
        "v_x": torch.zeros_like(y_coord),
        "v_y": torch.zeros_like(y_coord),
        "v_xx": torch.zeros_like(y_coord),
        "v_yy": torch.zeros_like(y_coord),
        "p_t": torch.zeros_like(y_coord),
        "p_x": torch.full_like(y_coord, -8.0 * RHO * NU),
        "p_y": torch.zeros_like(y_coord),
    }

    maximum_absolute_error = 0.0
    for derivative_name, derivative in derivatives.items():
        if not torch.isfinite(derivative).all().item():
            raise AssertionError(f"Autograd derivative {derivative_name} is non-finite.")
        error = float((derivative - expected[derivative_name]).abs().max().item())
        maximum_absolute_error = max(maximum_absolute_error, error)
        torch.testing.assert_close(
            derivative,
            expected[derivative_name],
            atol=ABS_TOL,
            rtol=REL_TOL,
            msg=(
                f"Autograd derivative {derivative_name} does not match its "
                f"analytical value; maximum absolute error was {error:.3e}."
            ),
        )
    return maximum_absolute_error


def _check_close_to_zero(name: str, residual: Tensor, tolerance: float) -> float:
    """Require finite residual values near zero and return their max magnitude."""
    if not torch.isfinite(residual).all().item():
        raise AssertionError(f"{name} contains NaN or infinite values.")
    maximum_absolute_residual = float(residual.abs().max().item())
    torch.testing.assert_close(
        residual,
        torch.zeros_like(residual),
        atol=tolerance,
        rtol=REL_TOL,
        msg=(
            f"{name} should be approximately zero at every point; "
            f"maximum absolute residual was {maximum_absolute_residual:.3e}."
        ),
    )
    return maximum_absolute_residual


def _run_reported_check(
    label: str,
    check: Callable[[], float],
) -> tuple[bool, float | None]:
    """Print one clear test result and return its status and maximum residual."""
    try:
        maximum_residual = check()
    except Exception as error:
        print(f"{label} validation: FAIL ({type(error).__name__}: {error})")
        return False, None
    print(f"{label} validation: PASS")
    print(f"  Maximum absolute error/residual: {maximum_residual:.3e}")
    return True, maximum_residual


def main() -> int:
    """Run continuity and both momentum checks; return nonzero on any failure."""
    try:
        inputs = make_test_coordinates()
        predictions = analytical_poiseuille_solution(inputs)
        fluid_properties = FluidProperties(
            density=RHO,
            dynamic_viscosity=MU,
            kinematic_viscosity=NU,
        )
    except Exception as error:
        print(f"Analytical solution setup: FAIL ({type(error).__name__}: {error})")
        print("Overall: FAIL")
        return 1

    derivative_result = _run_reported_check(
        "Analytical automatic derivatives",
        lambda: check_analytical_derivatives(predictions, inputs),
    )

    try:
        continuity_residual = calculate_continuity_residual(predictions, inputs)
        x_momentum_residual, y_momentum_residual = calculate_momentum_residuals(
            predictions,
            inputs,
            fluid_properties=fluid_properties,
        )
    except Exception as error:
        print(f"Physics residual setup: FAIL ({type(error).__name__}: {error})")
        print("Overall: FAIL")
        return 1

    results = [
        _run_reported_check(
            "Continuity (du/dx + dv/dy)",
            lambda: _check_close_to_zero(
                "Continuity residual",
                continuity_residual,
                ABS_TOL,
            ),
        ),
        _run_reported_check(
            "X-momentum",
            lambda: _check_close_to_zero(
                "X-momentum residual",
                x_momentum_residual,
                ABS_TOL,
            ),
        ),
        _run_reported_check(
            "Y-momentum",
            lambda: _check_close_to_zero(
                "Y-momentum residual",
                y_momentum_residual,
                ABS_TOL,
            ),
        ),
    ]

    # Also exercise the existing combined-loss API with these exact tensors.
    # The supervised term is zero because predictions serve as the targets;
    # physics terms must remain finite and near zero.
    try:
        combined_losses = calculate_total_physics_loss(
            predicted_data=predictions,
            actual_data=predictions,
            physics_inputs=inputs,
            physics_predictions=predictions,
            fluid_properties=fluid_properties,
        )
        if not all(
            torch.isfinite(value).all().item()
            for value in (
                combined_losses.data_loss,
                combined_losses.continuity_loss,
                combined_losses.momentum_loss,
                combined_losses.total_loss,
            )
        ):
            raise AssertionError("Combined physics loss contains non-finite values.")
        torch.testing.assert_close(
            combined_losses.continuity_loss,
            torch.zeros_like(combined_losses.continuity_loss),
            atol=ABS_TOL,
            rtol=REL_TOL,
            msg="Combined loss continuity component should be approximately zero.",
        )
        torch.testing.assert_close(
            combined_losses.momentum_loss,
            torch.zeros_like(combined_losses.momentum_loss),
            atol=ABS_TOL,
            rtol=REL_TOL,
            msg="Combined loss momentum component should be approximately zero.",
        )
        print("Combined physics-loss API: PASS (finite, near-zero physics components)")
        combined_loss_passed = True
    except Exception as error:
        print(f"Combined physics-loss API: FAIL ({type(error).__name__}: {error})")
        combined_loss_passed = False

    all_passed = (
        derivative_result[0]
        and all(passed for passed, _ in results)
        and combined_loss_passed
    )
    print(f"Overall: {'PASS' if all_passed else 'FAIL'}")
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
