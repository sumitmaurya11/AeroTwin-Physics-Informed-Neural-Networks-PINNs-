"""Measure alignment between individual PINN loss-component gradients.

Run from the project root with::

    python -m tests.test_gradient_alignment

Cosine similarity near +1 indicates gradients point in similar directions,
near -1 indicates conflicting directions, and near 0 indicates approximate
orthogonality. This is a read-only diagnostic, not model training.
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


GradientResult = tuple[Tensor, float, bool, bool]


def flattened_gradient(
    loss: Tensor,
    parameters: tuple[Tensor, ...],
) -> GradientResult:
    """Return a flattened gradient vector, its norm, and validity flags.

    Unused parameter gradients are replaced with zero tensors matching their
    parameters. The returned vector remains attached to the autograd graph; no
    gradient is detached before cosine similarity is calculated.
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
        gradient_finite = bool(torch.isfinite(gradient).all().item())
        all_finite = all_finite and gradient_finite
        if gradient_finite:
            has_nonzero_gradient = has_nonzero_gradient or bool(
                torch.count_nonzero(gradient).item()
            )
        pieces.append(gradient.reshape(-1))

    if not pieces:
        raise RuntimeError("The model has no trainable parameters to inspect.")
    vector = torch.cat(pieces).detach()
    norm_tensor = torch.linalg.vector_norm(vector)
    norm = float(norm_tensor.item())
    all_finite = all_finite and math.isfinite(norm)
    return vector, norm, all_finite, has_nonzero_gradient


def cosine_similarity(
    left: GradientResult,
    right: GradientResult,
) -> float | None:
    """Calculate cosine similarity, returning None when it is not valid.

    A missing similarity means at least one gradient vector has non-finite
    values or zero norm; such a value must not be reported as a valid cosine.
    """
    left_vector, left_norm, left_finite, _ = left
    right_vector, right_norm, right_finite, _ = right
    if not left_finite or not right_finite or left_norm <= 0.0 or right_norm <= 0.0:
        return None

    # Keep these tensors connected: do not detach gradients or vectors here.
    similarity_tensor = torch.dot(left_vector, right_vector) / (
        torch.linalg.vector_norm(left_vector) * torch.linalg.vector_norm(right_vector)
    )
    similarity = float(similarity_tensor.item())
    if not math.isfinite(similarity):
        return None
    # Guard slight floating-point excursions outside the mathematical range.
    return max(-1.0, min(1.0, similarity))


def summarize(values: list[float]) -> tuple[float, float] | None:
    """Return mean and population standard deviation for valid similarities."""
    if not values:
        return None
    return statistics.fmean(values), statistics.pstdev(values)


def run_diagnostic() -> None:
    """Load five actual-data batches and report pairwise gradient alignment."""
    # One fixed seed controls both model initialization and reproducible subset
    # selection; the same model instance and weights are reused across batches.
    torch.manual_seed(RANDOM_SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(RANDOM_SEED)

    config = TrainingConfig()
    dataset = prepare_training_data(DATA_PATH, config)
    required_rows = BATCH_COUNT * BATCH_SIZE
    if dataset.train_inputs.shape[0] < required_rows:
        raise ValueError(
            f"Training split contains {dataset.train_inputs.shape[0]} rows; "
            f"{required_rows} are required for {BATCH_COUNT} non-overlapping "
            f"batches of {BATCH_SIZE}."
        )

    # Fit target statistics only on the complete training-target partition.
    normalizer = TargetNormalizer().fit(dataset.train_targets)

    # Draw unique row positions exclusively from the existing training split.
    # This preserves the loader's group-based train/validation partition.
    index_generator = torch.Generator(device="cpu").manual_seed(RANDOM_SEED)
    selected_indices = torch.randperm(
        dataset.train_inputs.shape[0],
        generator=index_generator,
    )[:required_rows]
    batch_indices = selected_indices.split(BATCH_SIZE)
    if len(batch_indices) != BATCH_COUNT or any(
        indices.numel() != BATCH_SIZE for indices in batch_indices
    ):
        raise RuntimeError("Could not create five complete, non-overlapping batches.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_inputs = dataset.train_inputs.to(device)
    train_targets = dataset.train_targets.to(device)

    # Construct one small model once. No optimizer is created, and no parameter
    # updates are performed during this diagnostic.
    model = PINN(hidden_sizes=(8, 8)).to(device)
    model.eval()
    parameters = tuple(parameter for parameter in model.parameters() if parameter.requires_grad)
    initial_parameters = tuple(parameter.detach().clone() for parameter in parameters)
    if not parameters:
        raise RuntimeError("PINN has no trainable parameters.")

    pairs = (
        ("Data–continuity", "data", "continuity"),
        ("Data–momentum", "data", "momentum"),
        ("Continuity–momentum", "continuity", "momentum"),
    )
    batch_results: list[dict[str, object]] = []

    for batch_number, cpu_indices in enumerate(batch_indices, start=1):
        indices = cpu_indices.to(device)
        # Keep t, x, y in their original dataset scale for physics derivatives.
        coordinates = train_inputs.index_select(0, indices)
        targets = train_targets.index_select(0, indices)
        normalized_targets = normalizer.normalize(targets)
        differentiable_coordinates = coordinates.detach().clone().requires_grad_(True)

        # Match the training loss path: normalized predictions for supervised
        # MSE, inverse-transformed predictions for the physical residual losses.
        normalized_predictions = model(differentiable_coordinates)
        original_scale_predictions = normalizer.inverse_transform(normalized_predictions)
        components = calculate_total_physics_loss(
            predicted_data=normalized_predictions,
            actual_data=normalized_targets,
            physics_inputs=differentiable_coordinates,
            lambda_c=config.lambda_continuity,
            lambda_m=config.lambda_momentum,
            physics_predictions=original_scale_predictions,
        )

        gradient_results = {
            "data": flattened_gradient(components.data_loss, parameters),
            "continuity": flattened_gradient(components.continuity_loss, parameters),
            "momentum": flattened_gradient(components.momentum_loss, parameters),
        }
        similarities = {
            label: cosine_similarity(gradient_results[left], gradient_results[right])
            for label, left, right in pairs
        }
        batch_results.append(
            {
                "batch": batch_number,
                "gradients": gradient_results,
                "similarities": similarities,
            }
        )

    # Verify parameters remained byte-for-byte unchanged across all batches.
    if not all(
        torch.equal(before, after.detach())
        for before, after in zip(initial_parameters, parameters, strict=True)
    ):
        raise RuntimeError("Model parameters changed during the diagnostic.")

    print("AeroTwin PINN gradient-alignment diagnostic")
    print(f"  Dataset: {DATA_PATH}")
    print(f"  Device: {device}")
    print(f"  Random seed: {RANDOM_SEED}")
    print(f"  Batches: {BATCH_COUNT} × {BATCH_SIZE}, non-overlapping training rows")
    print("  Target normalizer: fitted on complete training targets only")
    print("  One PINN instance reused; no optimizer or parameter updates")
    print("\nPer-batch gradient norms and pairwise cosine similarities")
    for result in batch_results:
        gradients = result["gradients"]
        similarities = result["similarities"]
        assert isinstance(gradients, dict) and isinstance(similarities, dict)
        print(f"\nBatch {result['batch']}:")
        for component in ("data", "continuity", "momentum"):
            _vector, norm, finite, nonzero = gradients[component]
            print(
                f"  {component.capitalize():<12} gradient norm={norm:.8g}; "
                f"finite={finite}; non-zero={nonzero}"
            )
        for label, _left, _right in pairs:
            similarity = similarities[label]
            rendered = f"{similarity:.8g}" if similarity is not None else "INVALID (zero/non-finite norm)"
            print(f"  {label:<22} cosine similarity={rendered}")

    print("\nCosine similarity summaries across batches")
    summary_results: dict[str, tuple[float, float] | None] = {}
    for label, _left, _right in pairs:
        valid_values = [
            float(result["similarities"][label])
            for result in batch_results
            if result["similarities"][label] is not None
        ]
        summary = summarize(valid_values)
        summary_results[label] = summary
        if summary is None:
            print(f"  {label:<22} mean/std=N/A (no valid batch similarities)")
        else:
            mean, std = summary
            print(
                f"  {label:<22} mean={mean:.8g}, population std={std:.8g} "
                f"(valid batches={len(valid_values)}/{BATCH_COUNT})"
            )

    all_gradients_finite = all(
        finite
        for result in batch_results
        for _vector, _norm, finite, _nonzero in result["gradients"].values()
    )
    all_components_nonzero = all(
        nonzero
        for result in batch_results
        for _vector, _norm, _finite, nonzero in result["gradients"].values()
    )
    print("\nOverall checks")
    print(f"  All parameter gradients finite: {all_gradients_finite}")
    print(f"  Every component has non-zero gradients: {all_components_nonzero}")
    print("  Model parameters unchanged: True")
    print(
        "  Interpretation: positive cosine means similar gradient directions; "
        "negative means potentially conflicting directions; near zero means "
        "approximately orthogonal. This is diagnostic only, not training."
    )

    if not all_gradients_finite:
        raise RuntimeError("At least one component gradient contains non-finite values.")
    if not all_components_nonzero:
        raise RuntimeError("At least one component has a zero gradient vector.")


def main() -> int:
    """Run the diagnostic and return a non-zero status if it fails."""
    try:
        run_diagnostic()
    except (FileNotFoundError, TypeError, ValueError, RuntimeError) as error:
        print(f"ERROR: Gradient-alignment diagnostic failed: {error}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())