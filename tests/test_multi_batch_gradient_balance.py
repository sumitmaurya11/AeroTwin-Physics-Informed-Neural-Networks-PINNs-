"""Compare loss-gradient scales across batches of actual AeroTwin training data.

Run from the project root with::

    python -m tests.test_multi_batch_gradient_balance

This is a diagnostic only: it does not perform optimizer steps, backprop-based
updates, or modify model parameters.
"""

import math
from pathlib import Path
import statistics

import torch
from torch import Tensor

from models.physics_loss import calculate_total_physics_loss
from models.pinn_architecture import PINN
from training.config import TrainingConfig
from training.data_loader import prepare_training_data
from training.normalization import TargetNormalizer


RANDOM_SEED = 42
BATCH_COUNT = 5
BATCH_SIZE = 32
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "Flow_Cleaned.csv"


def calculate_gradient_norm(
    loss: Tensor,
    parameters: tuple[Tensor, ...],
) -> tuple[float, bool, bool]:
    """Return parameter-gradient L2 norm, finite status, and nonzero status.

    ``allow_unused=True`` safely treats parameters unused by a loss component
    as zero contributions. All present gradient tensors are checked for
    finiteness before contributing to the norm.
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


def mean_and_std(values: list[float]) -> tuple[float, float]:
    """Return arithmetic mean and population standard deviation across batches."""
    if not values:
        raise ValueError("Cannot summarize an empty sequence of batch values.")
    return statistics.fmean(values), statistics.pstdev(values)


def run_diagnostic() -> None:
    """Run five independent gradient measurements with one fixed PINN."""
    # Seed CPU/CUDA RNGs once. The same model instance and weights are reused
    # across batches; no optimizer or parameter update is ever performed.
    torch.manual_seed(RANDOM_SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(RANDOM_SEED)

    # Use the existing group-based loader split and default configuration.
    config = TrainingConfig()
    dataset = prepare_training_data(DATA_PATH, config)
    required_observations = BATCH_COUNT * BATCH_SIZE
    if dataset.train_inputs.shape[0] < required_observations:
        raise ValueError(
            f"Training split contains {dataset.train_inputs.shape[0]} observations; "
            f"at least {required_observations} are required for "
            f"{BATCH_COUNT} non-overlapping batches of {BATCH_SIZE}."
        )

    # Fit scaling statistics on the complete training-target split only; batch
    # selection below never uses validation data or changes the group split.
    normalizer = TargetNormalizer().fit(dataset.train_targets)

    # Choose unique training-row indices reproducibly, then divide them into
    # five disjoint groups of 32 observations each.
    subset_generator = torch.Generator(device="cpu").manual_seed(RANDOM_SEED)
    selected_indices = torch.randperm(
        dataset.train_inputs.shape[0],
        generator=subset_generator,
    )[:required_observations]
    batch_index_groups = selected_indices.split(BATCH_SIZE)
    if len(batch_index_groups) != BATCH_COUNT or any(
        len(indices) != BATCH_SIZE for indices in batch_index_groups
    ):
        raise RuntimeError("Failed to construct five complete, disjoint batches.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    training_inputs = dataset.train_inputs.to(device)
    training_targets = dataset.train_targets.to(device)
    model = PINN(hidden_sizes=(8, 8)).to(device)
    model.eval()
    trainable_parameters = tuple(
        parameter for parameter in model.parameters() if parameter.requires_grad
    )
    if not trainable_parameters:
        raise RuntimeError("PINN has no trainable parameters to inspect.")

    # Record parameter values to verify this diagnostic remains read-only.
    initial_parameters = tuple(
        parameter.detach().clone() for parameter in trainable_parameters
    )

    batch_results: list[dict[str, float | bool]] = []
    for batch_number, indices_cpu in enumerate(batch_index_groups, start=1):
        indices = indices_cpu.to(device)
        # Coordinates remain in their raw dataset scales for physical derivatives.
        batch_coordinates = training_inputs.index_select(0, indices)
        batch_targets = training_targets.index_select(0, indices)
        normalized_targets = normalizer.normalize(batch_targets)
        differentiable_inputs = (
            batch_coordinates.detach().clone().requires_grad_(True)
        )

        # One model forward pass is used for both supervised and physics losses;
        # inverse_transform preserves the graph while restoring target scales.
        normalized_predictions = model(differentiable_inputs)
        original_scale_predictions = normalizer.inverse_transform(
            normalized_predictions
        )
        loss_components = calculate_total_physics_loss(
            predicted_data=normalized_predictions,
            actual_data=normalized_targets,
            physics_inputs=differentiable_inputs,
            lambda_c=config.lambda_continuity,
            lambda_m=config.lambda_momentum,
            physics_predictions=original_scale_predictions,
        )

        component_loss_tensors = {
            "data": loss_components.data_loss,
            "continuity": loss_components.continuity_loss,
            "momentum": loss_components.momentum_loss,
        }
        row: dict[str, float | bool] = {
            "batch": float(batch_number),
            "data_loss": float(loss_components.data_loss.detach().item()),
            "continuity_loss": float(loss_components.continuity_loss.detach().item()),
            "momentum_loss": float(loss_components.momentum_loss.detach().item()),
        }
        for component_name, component_loss in component_loss_tensors.items():
            norm, finite, nonzero = calculate_gradient_norm(
                component_loss,
                trainable_parameters,
            )
            row[f"{component_name}_gradient_norm"] = norm
            row[f"{component_name}_gradients_finite"] = finite
            row[f"{component_name}_gradient_nonzero"] = nonzero

        data_norm = float(row["data_gradient_norm"])
        row["continuity_data_ratio"] = (
            float(row["continuity_gradient_norm"]) / data_norm
            if data_norm > 0.0
            else math.nan
        )
        row["momentum_data_ratio"] = (
            float(row["momentum_gradient_norm"]) / data_norm
            if data_norm > 0.0
            else math.nan
        )
        batch_results.append(row)

    # Confirm the diagnostic did not alter model parameters between batches.
    if not all(
        torch.equal(before, after.detach())
        for before, after in zip(
            initial_parameters,
            trainable_parameters,
            strict=True,
        )
    ):
        raise RuntimeError("Model parameters changed during the diagnostic.")

    print("AeroTwin multi-batch gradient-balance diagnostic")
    print(f"  Dataset: {DATA_PATH}")
    print(f"  Device: {device}")
    print(f"  Random seed: {RANDOM_SEED}")
    print(f"  Batches: {BATCH_COUNT} non-overlapping batches × {BATCH_SIZE} observations")
    print("  Training split and normalization: existing loader split; full training targets")
    print("  Model: one PINN(hidden_sizes=(8, 8)) reused for every batch")
    print("\nPer-batch losses and gradient norms")
    print(
        f"{'Batch':>5} {'Data loss':>12} {'Data grad':>12} "
        f"{'Continuity loss':>16} {'Continuity grad':>16} "
        f"{'Momentum loss':>14} {'Momentum grad':>15} "
        f"{'Cont/Data':>11} {'Mom/Data':>11} {'Finite':>8} {'Nonzero':>9}"
    )
    print("-" * 145)
    for row in batch_results:
        finite = all(
            bool(row[f"{name}_gradients_finite"])
            for name in ("data", "continuity", "momentum")
        )
        nonzero = all(
            bool(row[f"{name}_gradient_nonzero"])
            for name in ("data", "continuity", "momentum")
        )
        print(
            f"{int(row['batch']):5d} "
            f"{float(row['data_loss']):12.6g} "
            f"{float(row['data_gradient_norm']):12.6g} "
            f"{float(row['continuity_loss']):16.6g} "
            f"{float(row['continuity_gradient_norm']):16.6g} "
            f"{float(row['momentum_loss']):14.6g} "
            f"{float(row['momentum_gradient_norm']):15.6g} "
            f"{float(row['continuity_data_ratio']):11.6g} "
            f"{float(row['momentum_data_ratio']):11.6g} "
            f"{str(finite):>8} {str(nonzero):>9}"
        )

    summary_metrics = (
        ("Data gradient norm", "data_gradient_norm"),
        ("Continuity gradient norm", "continuity_gradient_norm"),
        ("Momentum gradient norm", "momentum_gradient_norm"),
        ("Continuity/data ratio", "continuity_data_ratio"),
        ("Momentum/data ratio", "momentum_data_ratio"),
    )
    summary_results: dict[str, tuple[float, float]] = {}
    print("\nAcross-batch summary (mean ± population standard deviation)")
    for label, key in summary_metrics:
        values = [float(row[key]) for row in batch_results]
        mean, std = mean_and_std(values)
        summary_results[label] = (mean, std)
        print(f"  {label:<28} {mean:.8g} ± {std:.8g}")

    all_finite = True
    all_nonzero = True
    all_reported_values: list[float] = []
    for row in batch_results:
        for component_name in ("data", "continuity", "momentum"):
            all_finite = all_finite and bool(row[f"{component_name}_gradients_finite"])
            all_nonzero = all_nonzero and bool(row[f"{component_name}_gradient_nonzero"])
            all_reported_values.append(float(row[f"{component_name}_loss"]))
            all_reported_values.append(float(row[f"{component_name}_gradient_norm"]))
        all_reported_values.extend(
            [float(row["continuity_data_ratio"]), float(row["momentum_data_ratio"])]
        )
    for mean, std in summary_results.values():
        all_reported_values.extend((mean, std))

    all_finite = all_finite and all(
        math.isfinite(value) for value in all_reported_values
    )
    print("\nOverall checks")
    print(f"  All loss and gradient results finite: {all_finite}")
    print(f"  All three components have non-zero gradients in every batch: {all_nonzero}")
    print("  Model parameters unchanged; no optimizer or training updates performed.")

    if not all_finite:
        raise RuntimeError("At least one loss, gradient, or ratio is non-finite.")
    if not all_nonzero:
        raise RuntimeError("At least one component has a zero gradient in a batch.")


def main() -> int:
    """Run the diagnostic and return a non-zero status on errors."""
    try:
        run_diagnostic()
    except (FileNotFoundError, TypeError, ValueError, RuntimeError) as error:
        print(f"ERROR: Multi-batch gradient-balance diagnostic failed: {error}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
