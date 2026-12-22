"""Measure individual PINN loss-gradient scales on the actual AeroTwin data.

Run from the project root with::

    python -m tests.test_real_data_gradient_balance

This diagnostic uses a reproducible subset of the loader's training split.
It performs no optimizer step and does not update model parameters.
"""

import math
from pathlib import Path

import torch
from torch import Tensor

from models.physics_loss import calculate_total_physics_loss
from models.pinn_architecture import PINN
from training.config import TrainingConfig
from training.data_loader import prepare_training_data
from training.normalization import TargetNormalizer


RANDOM_SEED = 42
SUBSET_SIZE = 32
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "Flow_Cleaned.csv"


def calculate_gradient_norm(
    loss: Tensor,
    parameters: tuple[Tensor, ...],
) -> tuple[float, bool, bool]:
    """Return the global L2 parameter-gradient norm and its validity flags.

    Unused parameters are permitted and contribute zero to the norm. The
    booleans indicate whether all present gradient values are finite and
    whether at least one gradient value is non-zero.
    """
    gradients = torch.autograd.grad(
        loss,
        parameters,
        retain_graph=True,
        allow_unused=True,
    )
    squared_norm = torch.zeros((), dtype=loss.dtype, device=loss.device)
    all_finite = True
    has_nonzero_gradient = False

    for gradient in gradients:
        if gradient is None:
            continue
        gradient_finite = bool(torch.isfinite(gradient).all().item())
        all_finite = all_finite and gradient_finite
        if not gradient_finite:
            continue
        squared_norm = squared_norm + torch.sum(gradient ** 2)
        has_nonzero_gradient = has_nonzero_gradient or bool(
            torch.count_nonzero(gradient).item()
        )

    norm = float(torch.sqrt(squared_norm).item())
    return norm, all_finite and math.isfinite(norm), has_nonzero_gradient


def run_diagnostic() -> None:
    """Load training data and report per-component loss-gradient magnitudes."""
    # Fix CPU and available CUDA RNG states for reproducible model initialization.
    torch.manual_seed(RANDOM_SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(RANDOM_SEED)

    # Use the existing default configuration and loader so the original
    # group-based train/validation split remains unchanged.
    config = TrainingConfig()
    dataset = prepare_training_data(DATA_PATH, config)
    if dataset.train_inputs.shape[0] < SUBSET_SIZE:
        raise ValueError(
            f"Training split contains {dataset.train_inputs.shape[0]} rows; "
            f"at least {SUBSET_SIZE} are required."
        )

    # Select rows only from the training partition with an independent seeded
    # generator; no new split is made and validation data is never sampled.
    subset_generator = torch.Generator(device="cpu").manual_seed(RANDOM_SEED)
    subset_indices = torch.randperm(
        dataset.train_inputs.shape[0],
        generator=subset_generator,
    )[:SUBSET_SIZE]
    subset_inputs = dataset.train_inputs.index_select(0, subset_indices)
    subset_targets = dataset.train_targets.index_select(0, subset_indices)

    # Statistics are fitted exclusively on all training targets, not the
    # selected subset and not the validation targets.
    normalizer = TargetNormalizer().fit(dataset.train_targets)
    normalized_targets = normalizer.normalize(subset_targets)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    subset_inputs = subset_inputs.to(device)
    normalized_targets = normalized_targets.to(device)
    model = PINN(hidden_sizes=(8, 8)).to(device)

    # Preserve the dataset's original coordinate values for physics derivatives.
    differentiable_inputs = subset_inputs.detach().clone().requires_grad_(True)
    normalized_predictions = model(differentiable_inputs)
    original_scale_predictions = normalizer.inverse_transform(normalized_predictions)

    # Use the project's configured default physics weights and existing loss API.
    loss_components = calculate_total_physics_loss(
        predicted_data=normalized_predictions,
        actual_data=normalized_targets,
        physics_inputs=differentiable_inputs,
        lambda_c=config.lambda_continuity,
        lambda_m=config.lambda_momentum,
        physics_predictions=original_scale_predictions,
    )

    trainable_parameters = tuple(
        parameter for parameter in model.parameters() if parameter.requires_grad
    )
    component_losses = {
        "Data": loss_components.data_loss,
        "Continuity": loss_components.continuity_loss,
        "Momentum": loss_components.momentum_loss,
    }

    # Each loss is differentiated independently. retain_graph=True is needed
    # because all components share predictions and input-coordinate derivatives.
    measurements: dict[str, tuple[float, float, bool, bool]] = {}
    for component_name, component_loss in component_losses.items():
        norm, gradients_finite, has_nonzero_gradient = calculate_gradient_norm(
            component_loss,
            trainable_parameters,
        )
        measurements[component_name] = (
            float(component_loss.detach().item()),
            norm,
            gradients_finite,
            has_nonzero_gradient,
        )

    data_gradient_norm = measurements["Data"][1]
    continuity_ratio = (
        measurements["Continuity"][1] / data_gradient_norm
        if data_gradient_norm > 0.0
        else math.nan
    )
    momentum_ratio = (
        measurements["Momentum"][1] / data_gradient_norm
        if data_gradient_norm > 0.0
        else math.nan
    )

    print("AeroTwin real-data gradient-balance diagnostic")
    print(f"  Dataset: {DATA_PATH}")
    print(f"  Training observations used: {SUBSET_SIZE}")
    print(f"  Device: {device}")
    print(f"  Random seed: {RANDOM_SEED}")
    print("\nLoss and gradient contributions")
    print(
        f"{'Component':<16}{'Loss':>18}{'Gradient norm':>20}"
        f"{'Gradients finite':>20}{'Non-zero gradient':>22}"
    )
    print("-" * 96)
    for name, (loss_value, norm, finite, nonzero) in measurements.items():
        print(
            f"{name:<16}{loss_value:>18.8g}{norm:>20.8g}"
            f"{str(finite):>20}{str(nonzero):>22}"
        )

    print("\nPhysics-to-data gradient norm ratios")
    print(f"  Continuity / data: {continuity_ratio:.8g}")
    print(f"  Momentum / data:   {momentum_ratio:.8g}")

    all_gradients_finite = all(result[2] for result in measurements.values())
    every_component_nonzero = all(result[3] for result in measurements.values())
    print("\nGradient checks")
    print(f"  All component gradients finite: {all_gradients_finite}")
    print(f"  Each component has a non-zero gradient: {every_component_nonzero}")
    print(
        "  Norm definition: sqrt(sum of squared gradients over all trainable "
        "model parameters). No optimizer step or parameter update was performed."
    )

    reported_values = [continuity_ratio, momentum_ratio]
    for loss_value, gradient_norm, finite, _nonzero in measurements.values():
        reported_values.extend((loss_value, gradient_norm))
        if not finite:
            raise RuntimeError("At least one component has non-finite gradients.")
    if not all(math.isfinite(value) for value in reported_values):
        raise RuntimeError("One or more reported loss or gradient values are non-finite.")
    if not every_component_nonzero:
        raise RuntimeError("At least one loss component has a zero parameter gradient.")


def main() -> int:
    """Run the diagnostic with a clear error and non-zero failure status."""
    try:
        run_diagnostic()
    except (FileNotFoundError, TypeError, ValueError, RuntimeError) as error:
        print(f"ERROR: Real-data gradient-balance diagnostic failed: {error}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
