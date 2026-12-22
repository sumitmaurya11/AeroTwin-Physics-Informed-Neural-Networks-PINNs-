"""Measure laminar PINN loss scales and gradient alignment without training.

Run from the project root with::

    python -m tests.diagnose_laminar_gradients

The diagnostic uses the project's laminar-only loader, training-only target
normalization, PINN, continuity residual, and Navier-Stokes residual functions.
It does not create an optimizer, update parameters, or use stored derivatives.
"""

import math
from pathlib import Path
from typing import TypeAlias

import torch
from torch import Tensor

from models.continuity import calculate_continuity_residual
from models.navier_stokes import calculate_momentum_residuals
from models.physics_loss import calculate_data_loss
from models.pinn_architecture import PINN
from training.config import TrainingConfig
from training.data_loader import prepare_training_data
from training.normalization import TargetNormalizer


RANDOM_SEED = 42
BATCH_COUNT = 5
BATCH_SIZE = 32
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "Flow_Cleaned.csv"

GradientMeasurement: TypeAlias = tuple[Tensor, float, bool, bool]


def measure_gradient(
    loss: Tensor,
    parameters: tuple[Tensor, ...],
) -> GradientMeasurement:
    """Return a detached flat parameter gradient, its norm, and validity flags.

    Parameters unused by a loss contribute zero values. Retaining the shared
    graph allows the caller to measure each component independently from one
    model forward pass.
    """
    gradients = torch.autograd.grad(
        loss,
        parameters,
        retain_graph=True,
        allow_unused=True,
    )
    pieces: list[Tensor] = []
    all_finite = True
    has_nonzero_gradient = False

    for parameter, gradient in zip(parameters, gradients, strict=True):
        if gradient is None:
            gradient = torch.zeros_like(parameter)
        finite = bool(torch.isfinite(gradient).all().item())
        all_finite = all_finite and finite
        if finite:
            has_nonzero_gradient = has_nonzero_gradient or bool(
                torch.count_nonzero(gradient).item()
            )
        pieces.append(gradient.detach().reshape(-1))

    if not pieces:
        raise RuntimeError("The PINN has no trainable parameters to inspect.")

    vector = torch.cat(pieces)
    norm = float(torch.linalg.vector_norm(vector).item())
    all_finite = all_finite and math.isfinite(norm)
    return vector, norm, all_finite, has_nonzero_gradient


def cosine_similarity(
    left: GradientMeasurement,
    right: GradientMeasurement,
) -> float | None:
    """Calculate pairwise cosine similarity, or None for invalid zero vectors."""
    left_vector, left_norm, left_finite, _ = left
    right_vector, right_norm, right_finite, _ = right
    if (
        not left_finite
        or not right_finite
        or left_norm <= 0.0
        or right_norm <= 0.0
    ):
        return None

    similarity = float(
        torch.dot(left_vector, right_vector).item()
        / (left_norm * right_norm)
    )
    if not math.isfinite(similarity):
        return None
    return max(-1.0, min(1.0, similarity))


def select_batch_indices(
    observation_count: int,
    random_seed: int,
) -> list[Tensor]:
    """Choose up to five disjoint batches of at most 32 training row indices.

    All selected indices are unique. If fewer than 160 observations are
    available, the final selected batch may be smaller than 32; the script
    returns fewer than five non-empty batches when fewer than five chunks are
    available.
    """
    if observation_count <= 0:
        raise ValueError("The laminar training partition has no observations.")

    selected_count = min(observation_count, BATCH_COUNT * BATCH_SIZE)
    generator = torch.Generator(device="cpu").manual_seed(random_seed)
    selected = torch.randperm(
        observation_count,
        generator=generator,
    )[:selected_count]
    return list(selected.split(BATCH_SIZE))


def component_losses(
    normalized_predictions: Tensor,
    normalized_targets: Tensor,
    physics_predictions: Tensor,
    differentiable_inputs: Tensor,
) -> tuple[dict[str, Tensor], dict[str, Tensor]]:
    """Calculate component losses and return their raw residual tensors.

    The current aggregate loss API exposes the sum of the two momentum MSEs.
    Calling the existing ``calculate_momentum_residuals`` function directly
    provides its horizontal and vertical residual tensors, whose individual
    mean-square values reproduce the two terms in that aggregate.
    """
    data_loss = calculate_data_loss(
        normalized_predictions,
        normalized_targets,
    )
    continuity_residual = calculate_continuity_residual(
        physics_predictions,
        differentiable_inputs,
    )
    x_momentum_residual, y_momentum_residual = calculate_momentum_residuals(
        physics_predictions,
        differentiable_inputs,
    )

    residuals = {
        "continuity": continuity_residual,
        "x_momentum": x_momentum_residual,
        "y_momentum": y_momentum_residual,
    }
    losses = {
        "data": data_loss,
        "continuity": torch.mean(continuity_residual.square()),
        "x_momentum": torch.mean(x_momentum_residual.square()),
        "y_momentum": torch.mean(y_momentum_residual.square()),
    }
    return losses, residuals


def calculate_batch_diagnostics(
    model: PINN,
    batch_coordinates: Tensor,
    batch_targets: Tensor,
    normalizer: TargetNormalizer,
    parameters: tuple[Tensor, ...],
    initial_parameters: tuple[Tensor, ...],
    component_weights: dict[str, float],
    component_pairs: tuple[tuple[str, str], ...],
) -> tuple[
    dict[str, Tensor],
    dict[str, Tensor],
    dict[str, Tensor],
    Tensor,
    dict[str, GradientMeasurement],
    dict[str, float | None],
    dict[str, bool],
    dict[str, bool],
    dict[str, bool],
    bool,
]:
    """Calculate one batch's diagnostics and always verify model immutability."""
    try:
        normalized_targets = normalizer.normalize(batch_targets)
        differentiable_inputs = (
            batch_coordinates.detach().clone().requires_grad_(True)
        )
        normalized_predictions = model(differentiable_inputs)
        physics_predictions = normalizer.inverse_transform(
            normalized_predictions
        )
        losses, residuals = component_losses(
            normalized_predictions,
            normalized_targets,
            physics_predictions,
            differentiable_inputs,
        )
        weighted_losses = {
            name: loss * component_weights[name]
            for name, loss in losses.items()
        }
        total_loss = sum(weighted_losses.values())
        gradients = {
            name: measure_gradient(loss, parameters)
            for name, loss in losses.items()
        }
        similarities = {
            f"{left}/{right}": cosine_similarity(
                gradients[left],
                gradients[right],
            )
            for left, right in component_pairs
        }
        residual_finite = {
            name: bool(torch.isfinite(residual).all().item())
            for name, residual in residuals.items()
        }
        loss_finite = {
            name: bool(torch.isfinite(loss).all().item())
            for name, loss in losses.items()
        }
        weighted_finite = {
            name: bool(torch.isfinite(loss).all().item())
            for name, loss in weighted_losses.items()
        }
        total_finite = bool(torch.isfinite(total_loss).all().item())
        return (
            losses,
            residuals,
            weighted_losses,
            total_loss,
            gradients,
            similarities,
            residual_finite,
            loss_finite,
            weighted_finite,
            total_finite,
        )
    finally:
        unchanged = all(
            torch.equal(before, parameter.detach())
            for before, parameter in zip(
                initial_parameters,
                parameters,
                strict=True,
            )
        )
        if not unchanged:
            raise RuntimeError(
                "Model parameters changed during the read-only diagnostic."
            )


def run_diagnostic() -> None:
    """Load laminar training data and report per-batch loss gradients."""
    # Seed model initialization and any CPU/CUDA operations reproducibly.
    torch.manual_seed(RANDOM_SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(RANDOM_SEED)

    config = TrainingConfig(
        flow_type="laminar",
        random_seed=RANDOM_SEED,
    )
    dataset = prepare_training_data(DATA_PATH, config)
    normalizer = TargetNormalizer().fit(dataset.train_targets)
    batch_indices = select_batch_indices(
        dataset.train_inputs.shape[0],
        RANDOM_SEED,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    training_inputs = dataset.train_inputs.to(device)
    training_targets = dataset.train_targets.to(device)

    # One existing PINN instance is reused for every batch. No optimizer is
    # created, so the model cannot receive optimizer updates in this script.
    model = PINN().to(device)
    model.eval()
    parameters = tuple(
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad
    )
    if not parameters:
        raise RuntimeError("The PINN has no trainable parameters to inspect.")
    initial_parameters = tuple(
        parameter.detach().clone()
        for parameter in parameters
    )

    component_weights = {
        "data": 1.0,
        "continuity": config.lambda_continuity,
        "x_momentum": config.lambda_momentum,
        "y_momentum": config.lambda_momentum,
    }
    component_pairs = (
        ("data", "continuity"),
        ("data", "x_momentum"),
        ("data", "y_momentum"),
        ("continuity", "x_momentum"),
        ("continuity", "y_momentum"),
        ("x_momentum", "y_momentum"),
    )

    print("AeroTwin laminar-only gradient diagnostic")
    print(f"  Dataset: {DATA_PATH}")
    print(f"  Device: {device}")
    print(f"  Random seed: {RANDOM_SEED}")
    print(
        f"  Laminar training observations: "
        f"{dataset.train_inputs.shape[0]}"
    )
    print(
        f"  Laminar validation observations: "
        f"{dataset.validation_inputs.shape[0]}"
    )
    print(
        f"  Batches selected: {len(batch_indices)}; sizes: "
        f"{[int(indices.numel()) for indices in batch_indices]}"
    )
    print(
        "  Normalizer: fitted only on the complete laminar training targets"
    )
    print(
        "  Physics predictions: inverse-transformed to original target scales"
    )
    print(
        "  Weights: "
        f"continuity={config.lambda_continuity:g}, "
        f"momentum={config.lambda_momentum:g}"
    )
    print("  No optimizer or parameter updates are performed.")

    all_finite = True
    any_nonzero_by_component = {
        name: False
        for name in component_weights
    }
    parameter_snapshots_unchanged = True

    for batch_number, cpu_indices in enumerate(batch_indices, start=1):
        indices = cpu_indices.to(device)
        batch_coordinates = training_inputs.index_select(0, indices)
        batch_targets = training_targets.index_select(0, indices)
        (
            losses,
            residuals,
            weighted_losses,
            total_loss,
            gradients,
            similarities,
            residual_finite,
            loss_finite,
            weighted_finite,
            total_finite,
        ) = calculate_batch_diagnostics(
            model,
            batch_coordinates,
            batch_targets,
            normalizer,
            parameters,
            initial_parameters,
            component_weights,
            component_pairs,
        )

        print(f"\nBatch {batch_number} ({indices.numel()} observations)")
        print(
            "  Raw residual finite checks: "
            + ", ".join(
                f"{name}={finite}"
                for name, finite in residual_finite.items()
            )
        )
        all_finite = all_finite and all(residual_finite.values())
        print(
            f"  {'Component':<14} {'Weight':>10} {'Loss':>14} "
            f"{'Weighted':>14} {'Grad norm':>14} "
            f"{'Weighted grad':>16} {'Finite':>9} {'Nonzero':>9}"
        )
        print("  " + "-" * 106)

        for name, loss in losses.items():
            _vector, norm, gradient_finite, gradient_nonzero = gradients[name]
            weight = float(component_weights[name])
            raw_value = float(loss.detach().item())
            weighted_value = float(weighted_losses[name].detach().item())
            weighted_norm = abs(weight) * norm
            component_finite = (
                loss_finite[name]
                and weighted_finite[name]
                and gradient_finite
                and math.isfinite(weighted_norm)
                and residual_finite.get(name, True)
            )
            all_finite = all_finite and component_finite
            any_nonzero_by_component[name] = (
                any_nonzero_by_component[name] or gradient_nonzero
            )

            print(
                f"  {name:<14} {weight:10.4g} {raw_value:14.6g} "
                f"{weighted_value:14.6g} {norm:14.6g} "
                f"{weighted_norm:16.6g} "
                f"{str(component_finite):>9} "
                f"{str(gradient_nonzero):>9}"
            )

        total_value = float(total_loss.detach().item())
        all_finite = all_finite and total_finite
        print(f"  Weighted total loss: {total_value:.8g}; finite={total_finite}")

        print("  Pairwise cosine similarities of unweighted component gradients:")
        for left, right in component_pairs:
            similarity = similarities[f"{left}/{right}"]
            rendered = (
                f"{similarity:.8g}"
                if similarity is not None
                else "N/A (zero or non-finite norm)"
            )
            print(f"    {left} / {right}: {rendered}")

        parameter_snapshots_unchanged = parameter_snapshots_unchanged and all(
            torch.equal(before, parameter.detach())
            for before, parameter in zip(
                initial_parameters,
                parameters,
                strict=True,
            )
        )

    if not parameter_snapshots_unchanged:
        raise RuntimeError(
            "Model parameters changed during the read-only diagnostic."
        )

    print("\nOverall checks")
    print(f"  All reported losses and gradient norms finite: {all_finite}")
    for component, nonzero in any_nonzero_by_component.items():
        print(
            f"  {component} gradient non-zero in at least one batch: "
            f"{nonzero}"
        )
    print("  Model parameters unchanged: True")
    print("  Optimizer steps performed: 0")

    if not all_finite:
        raise RuntimeError(
            "At least one component loss or gradient norm is non-finite."
        )


def main() -> int:
    """Run the diagnostic and return nonzero when setup or checks fail."""
    try:
        run_diagnostic()
    except (FileNotFoundError, TypeError, ValueError, RuntimeError) as error:
        print(f"ERROR: Laminar gradient diagnostic failed: {error}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
