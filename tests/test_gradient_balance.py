"""Compare PINN parameter-gradient magnitudes for individual loss components.

Run from the project root with::

    python -m tests.test_gradient_balance

This diagnostic uses a reproducible synthetic batch and never performs an
optimizer step or modifies model parameters.
"""

import math

import torch
from torch import Tensor

from models.physics_loss import calculate_total_physics_loss
from models.pinn_architecture import PINN
from training.config import TrainingConfig
from training.data_loader import prepare_training_data
from training.normalization import TargetNormalizer


RANDOM_SEED = 42


def make_synthetic_training_data() -> tuple[Tensor, Tensor]:
    """Generate a small deterministic regression batch with three targets."""
    generator = torch.Generator(device="cpu").manual_seed(RANDOM_SEED)
    inputs = torch.rand((12, 3), generator=generator, dtype=torch.float32)
    time, x_coord, y_coord = inputs.unbind(dim=1)
    targets = torch.stack(
        (
            0.4 * x_coord + 0.15 * time,
            -0.2 * y_coord + 0.05 * time,
            1.5 * x_coord - 0.75 * y_coord + 0.1 * time,
        ),
        dim=1,
    )
    return inputs, targets


def gradient_norm(loss: Tensor, parameters: tuple[Tensor, ...]) -> tuple[float, bool, bool]:
    """Return global L2 parameter-gradient norm and finite/nonzero flags.

    ``allow_unused=True`` safely handles parameters that a particular
    component does not depend on. Missing gradients contribute zero to the norm.
    """
    gradients = torch.autograd.grad(
        loss,
        parameters,
        retain_graph=True,
        allow_unused=True,
    )
    squared_norm = torch.zeros((), dtype=loss.dtype, device=loss.device)
    has_nonzero_gradient = False
    all_finite = True

    for gradient in gradients:
        if gradient is None:
            continue
        gradient_is_finite = bool(torch.isfinite(gradient).all().item())
        all_finite = all_finite and gradient_is_finite
        if not gradient_is_finite:
            continue
        squared_norm = squared_norm + torch.sum(gradient ** 2)
        has_nonzero_gradient = has_nonzero_gradient or bool(
            torch.count_nonzero(gradient).item()
        )

    norm = float(torch.sqrt(squared_norm).item())
    return norm, all_finite and math.isfinite(norm), has_nonzero_gradient


def run_diagnostic() -> None:
    """Measure losses and independent parameter-gradient contributions."""
    # Seed CPU and CUDA random generators for repeatable model initialization.
    torch.manual_seed(RANDOM_SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(RANDOM_SEED)

    # Keep data loading available for an eventual real-data follow-up, but this
    # first diagnostic intentionally runs only on a compact synthetic batch.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    synthetic_inputs, synthetic_training_targets = make_synthetic_training_data()
    synthetic_inputs = synthetic_inputs.to(device)
    synthetic_training_targets = synthetic_training_targets.to(device)

    # Fit target scales on synthetic training targets only, then use normalized
    # targets for supervised loss in the same way as train_model().
    normalizer = TargetNormalizer().fit(synthetic_training_targets)
    normalized_targets = normalizer.normalize(synthetic_training_targets)

    model = PINN(hidden_sizes=(8, 8)).to(device)
    # Each coordinate row is an independent autograd leaf for physics derivatives.
    differentiable_inputs = (
        synthetic_inputs.detach().clone().requires_grad_(True)
    )
    normalized_predictions = model(differentiable_inputs)
    original_scale_predictions = normalizer.inverse_transform(normalized_predictions)

    # Keep the project's default continuity and momentum weights unchanged.
    config = TrainingConfig(random_seed=RANDOM_SEED)
    loss_components = calculate_total_physics_loss(
        predicted_data=normalized_predictions,
        actual_data=normalized_targets,
        physics_inputs=differentiable_inputs,
        lambda_c=config.lambda_continuity,
        lambda_m=config.lambda_momentum,
        physics_predictions=original_scale_predictions,
    )

    parameters = tuple(parameter for parameter in model.parameters() if parameter.requires_grad)
    component_losses = {
        "Data loss": loss_components.data_loss,
        "Continuity loss": loss_components.continuity_loss,
        "Momentum loss": loss_components.momentum_loss,
    }

    # Calculate each component's gradient independently while retaining the
    # shared graph until all three gradient calculations are complete.
    results: dict[str, tuple[float, float, bool, bool]] = {}
    for name, loss in component_losses.items():
        norm, gradients_finite, has_nonzero_gradient = gradient_norm(loss, parameters)
        results[name] = (
            float(loss.detach().item()),
            norm,
            gradients_finite,
            has_nonzero_gradient,
        )

    total_loss_value = float(loss_components.total_loss.detach().item())
    data_gradient_norm = results["Data loss"][1]
    continuity_ratio = (
        results["Continuity loss"][1] / data_gradient_norm
        if data_gradient_norm > 0.0
        else math.nan
    )
    momentum_ratio = (
        results["Momentum loss"][1] / data_gradient_norm
        if data_gradient_norm > 0.0
        else math.nan
    )

    print("AeroTwin PINN gradient-balance diagnostic (synthetic data)")
    print(f"  Random seed: {RANDOM_SEED}")
    print(f"  Synthetic observations: {len(synthetic_inputs)}")
    print(f"  Device: {device}")
    print("  Physics weights: unchanged TrainingConfig defaults")
    print("\nLoss and parameter-gradient contributions")
    print(
        f"{'Component':<20}{'Loss':>16}{'Gradient norm':>20}"
        f"{'Finite gradients':>20}{'Non-zero gradient':>22}"
    )
    print("-" * 98)
    for name, (loss_value, norm, finite, nonzero) in results.items():
        print(
            f"{name:<20}{loss_value:>16.8g}{norm:>20.8g}"
            f"{str(finite):>20}{str(nonzero):>22}"
        )
    print(f"{'Total loss':<20}{total_loss_value:>16.8g}")
    print("\nPhysics-to-data gradient norm ratios")
    print(f"  Continuity / data: {continuity_ratio:.8g}")
    print(f"  Momentum / data:   {momentum_ratio:.8g}")
    print(
        "\nGradient norm is sqrt(sum of squared gradients over all trainable "
        "model parameters). No optimizer step or parameter update was performed."
    )

    reported_values = [total_loss_value, continuity_ratio, momentum_ratio]
    for loss_value, norm, finite, _nonzero in results.values():
        reported_values.extend((loss_value, norm))
        if not finite:
            raise RuntimeError("A loss component has non-finite parameter gradients.")
    if not all(math.isfinite(value) for value in reported_values):
        raise RuntimeError("One or more reported loss or gradient values are non-finite.")


def main() -> int:
    """Run the diagnostic and convert numerical failures to a non-zero status."""
    try:
        run_diagnostic()
    except (RuntimeError, ValueError, TypeError) as error:
        print(f"ERROR: Gradient-balance diagnostic failed: {error}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
