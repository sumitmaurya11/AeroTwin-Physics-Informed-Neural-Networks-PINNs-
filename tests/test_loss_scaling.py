"""Diagnose PINN data/physics loss scales on the actual AeroTwin training split.

Run from the project root with::

    python -m tests.test_loss_scaling

This diagnostic uses a freshly initialized model and does not perform
optimization, backpropagation, or parameter updates. Values therefore describe
an untrained model, not trained-model performance.
"""

from pathlib import Path
import math

import torch
from torch import Tensor

from models.continuity import calculate_continuity_residual
from models.navier_stokes import FluidProperties, calculate_momentum_residuals
from models.physics_loss import calculate_total_physics_loss
from models.pinn_architecture import PINN
from training.config import TrainingConfig
from training.data_loader import prepare_training_data


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "Flow_Cleaned.csv"
RANDOM_SEED = 42


def _scalar(value: Tensor) -> float:
    """Convert a scalar tensor into a regular Python float for reporting."""
    return float(value.detach().item())


def _residual_statistics(residual: Tensor) -> tuple[float, float]:
    """Return mean absolute residual and root-mean-square residual."""
    return (
        _scalar(residual.abs().mean()),
        _scalar(torch.sqrt(torch.mean(residual.square()))),
    )


def _print_metric(label: str, value: float) -> None:
    """Print one named diagnostic metric with consistent formatting."""
    print(f"  {label:<34} {value:.10g}")


def run_diagnostic() -> None:
    """Load the real training split and report data/physics loss magnitudes."""
    # Fix model initialization and the data loader's group-based split.
    torch.manual_seed(RANDOM_SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(RANDOM_SEED)
    config = TrainingConfig(random_seed=RANDOM_SEED)

    # Use the project loader so input/target columns and split conventions match training.
    dataset = prepare_training_data(DATA_PATH, config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_inputs = dataset.train_inputs.to(device)
    train_targets = dataset.train_targets.to(device)

    # PINN derivatives require coordinates to be differentiable; this clone is
    # separate from the loader's raw tensors and does not alter the dataset.
    differentiable_inputs = train_inputs.detach().clone().requires_grad_(True)
    model = PINN().to(device)
    model.eval()
    predictions = model(differentiable_inputs)

    # Use the project's experimental standard-air defaults explicitly. These
    # values are not verified properties of the CSV dataset.
    fluid_properties = FluidProperties()
    loss_components = calculate_total_physics_loss(
        predicted_data=predictions,
        actual_data=train_targets,
        physics_inputs=differentiable_inputs,
        physics_predictions=predictions,
        fluid_properties=fluid_properties,
    )

    # Per-output MSEs expose whether velocity or pressure dominates the data MSE.
    output_squared_errors = (predictions - train_targets).square()
    mse_u = _scalar(output_squared_errors[:, 0].mean())
    mse_v = _scalar(output_squared_errors[:, 1].mean())
    mse_p = _scalar(output_squared_errors[:, 2].mean())

    # Reuse the project's residual functions rather than reimplementing equations.
    continuity_residual = calculate_continuity_residual(
        predictions,
        differentiable_inputs,
    )
    x_momentum_residual, y_momentum_residual = calculate_momentum_residuals(
        predictions,
        differentiable_inputs,
        fluid_properties,
    )
    residual_metrics = {
        "Continuity": _residual_statistics(continuity_residual),
        "X-momentum": _residual_statistics(x_momentum_residual),
        "Y-momentum": _residual_statistics(y_momentum_residual),
    }

    # Gather every printed numerical value and fail clearly if any is invalid.
    scalar_metrics = {
        "Data loss": _scalar(loss_components.data_loss),
        "Continuity loss": _scalar(loss_components.continuity_loss),
        "Momentum loss": _scalar(loss_components.momentum_loss),
        "Total loss": _scalar(loss_components.total_loss),
        "MSE u": mse_u,
        "MSE v": mse_v,
        "MSE p": mse_p,
    }
    for residual_name, (mean_absolute, rms) in residual_metrics.items():
        scalar_metrics[f"{residual_name} residual mean absolute"] = mean_absolute
        scalar_metrics[f"{residual_name} residual RMS"] = rms

    non_finite_metrics = [
        name for name, value in scalar_metrics.items() if not math.isfinite(value)
    ]
    if non_finite_metrics:
        raise RuntimeError(
            "Non-finite diagnostic value(s): " + ", ".join(non_finite_metrics)
        )

    print("AeroTwin loss-scaling diagnostic")
    print(f"  Dataset: {DATA_PATH}")
    print(f"  Training observations: {train_inputs.shape[0]}")
    print(f"  Device: {device}")
    print(f"  Random seed: {RANDOM_SEED}")
    print("\nLoss components (untrained model)")
    for label in ("Data loss", "Continuity loss", "Momentum loss", "Total loss"):
        _print_metric(label, scalar_metrics[label])

    print("\nPer-output data mean squared error")
    for label in ("MSE u", "MSE v", "MSE p"):
        _print_metric(label, scalar_metrics[label])

    print("\nPhysics residual magnitudes (mean absolute value and RMS)")
    for residual_name, (mean_absolute, rms) in residual_metrics.items():
        _print_metric(f"{residual_name} mean absolute", mean_absolute)
        _print_metric(f"{residual_name} RMS", rms)

    print("\nFinite-value check: PASS (all reported values are finite)")
    print(
        "No optimizer, backward training step, or model parameter update was performed."
    )
    print(
        "Fluid properties are the project's experimental defaults; reported scales "
        "are diagnostics, not evidence that dataset units or physics assumptions are verified."
    )


def main() -> int:
    """Run the diagnostic with clear errors for unavailable or invalid data."""
    try:
        run_diagnostic()
    except (FileNotFoundError, ValueError, RuntimeError) as error:
        print(f"ERROR: Loss-scaling diagnostic failed: {error}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
