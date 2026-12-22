"""Training pipeline for the AeroTwin Physics-Informed Neural Network.

Use :func:`train_model` to train the existing PINN architecture with the
project data loader and physics-informed loss. This module does not use any
stored derivative columns from the dataset.
"""

from dataclasses import asdict
from pathlib import Path
from typing import TypedDict

import torch
from torch import Tensor
from torch.optim import Adam, Optimizer

from models.pinn_architecture import PINN
from models.physics_loss import PhysicsLossComponents, calculate_total_physics_loss

from .config import TrainingConfig
from .data_loader import prepare_training_data
from .normalization import TargetNormalizer


class LossMetrics(TypedDict):
    """Mean loss components accumulated over an epoch."""

    total_loss: float
    data_loss: float
    continuity_loss: float
    momentum_loss: float


class TrainingHistory(TypedDict):
    """Per-epoch training and validation loss series."""

    train_total_loss: list[float]
    train_data_loss: list[float]
    train_continuity_loss: list[float]
    train_momentum_loss: list[float]
    validation_total_loss: list[float]
    validation_data_loss: list[float]
    validation_continuity_loss: list[float]
    validation_momentum_loss: list[float]


_LOSS_COMPONENT_NAMES = (
    "total_loss",
    "data_loss",
    "continuity_loss",
    "momentum_loss",
)


def _get_device(device: torch.device | str | None = None) -> torch.device:
    """Resolve an explicit device or choose CUDA when it is available."""
    if device is not None:
        resolved_device = torch.device(device)
        if resolved_device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available.")
        return resolved_device
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _validate_epoch_tensors(inputs: Tensor, targets: Tensor) -> None:
    """Check that an epoch has a non-empty, row-aligned input/target pair."""
    if inputs.ndim != 2 or inputs.shape[1] != 3:
        raise ValueError(f"inputs must have shape [N, 3], got {tuple(inputs.shape)}.")
    if targets.shape != (inputs.shape[0], 3):
        raise ValueError(
            "targets must have shape [N, 3] matching inputs; "
            f"got {tuple(targets.shape)} for inputs {tuple(inputs.shape)}."
        )
    if inputs.shape[0] == 0:
        raise ValueError("An epoch requires at least one observation.")
    if inputs.device != targets.device:
        raise ValueError("inputs and targets must be on the same device.")


def _new_accumulator() -> dict[str, float]:
    """Return an empty weighted-sum accumulator for loss components."""
    return {name: 0.0 for name in _LOSS_COMPONENT_NAMES}


def _accumulate_components(
    totals: dict[str, float],
    components: PhysicsLossComponents,
    batch_size: int,
) -> None:
    """Add a batch's mean component values weighted by its observation count."""
    for name in _LOSS_COMPONENT_NAMES:
        value = getattr(components, name)
        totals[name] += float(value.detach().item()) * batch_size


def _validate_finite_losses(
    components: PhysicsLossComponents,
    phase: str,
    batch_number: int,
) -> None:
    """Raise with batch context if any total or component loss is non-finite."""
    for name in _LOSS_COMPONENT_NAMES:
        value = getattr(components, name)
        if not torch.isfinite(value).all().item():
            raise RuntimeError(
                f"Non-finite {name} during {phase} batch {batch_number}."
            )


def _calculate_checked_batch_losses(
    model: PINN,
    batch_inputs: Tensor,
    batch_targets: Tensor,
    config: TrainingConfig,
    phase: str,
    batch_number: int,
    normalizer: TargetNormalizer | None = None,
) -> PhysicsLossComponents:
    """Calculate losses and ensure failures from loss validation have context."""
    try:
        components = _calculate_batch_losses(
            model,
            batch_inputs,
            batch_targets,
            config,
            normalizer,
        )
    except RuntimeError as error:
        if "non-finite" in str(error).casefold():
            raise RuntimeError(
                f"Non-finite loss during {phase} batch {batch_number}: {error}"
            ) from error
        raise

    _validate_finite_losses(components, phase, batch_number)
    return components


def _mean_metrics(totals: dict[str, float], observation_count: int) -> LossMetrics:
    """Convert weighted sums to per-observation epoch means."""
    return {
        name: totals[name] / observation_count
        for name in _LOSS_COMPONENT_NAMES
    }  # type: ignore[return-value]


def _calculate_batch_losses(
    model: PINN,
    batch_inputs: Tensor,
    batch_targets: Tensor,
    config: TrainingConfig,
    normalizer: TargetNormalizer | None = None,
) -> PhysicsLossComponents:
    """Calculate supervised and physics losses from one differentiable batch.

    If ``normalizer`` is supplied, predictions and targets are compared in
    normalized target space for supervised loss, while inverse-transformed
    predictions are used for physics residuals in original target scales.
    """
    differentiable_inputs = batch_inputs.detach().clone().requires_grad_(True)
    predictions = model(differentiable_inputs)
    physics_predictions = (
        normalizer.inverse_transform(predictions)
        if normalizer is not None
        else predictions
    )
    return calculate_total_physics_loss(
        predicted_data=predictions,
        actual_data=batch_targets,
        physics_inputs=differentiable_inputs,
        lambda_c=config.lambda_continuity,
        lambda_m=config.lambda_momentum,
        physics_predictions=physics_predictions,
    )


def train_one_epoch(
    model: PINN,
    optimizer: Optimizer,
    inputs: Tensor,
    targets: Tensor,
    config: TrainingConfig,
    normalizer: TargetNormalizer | None = None,
) -> LossMetrics:
    """Train the model for one shuffled pass through all observations.

    Every observation is used exactly once, including those in the final
    incomplete batch. Physics derivatives are calculated from fresh
    ``requires_grad=True`` coordinate leaves for each batch. When a normalizer
    is supplied, ``targets`` must already be normalized with that fitted
    normalizer; physics residuals use predictions inverse-transformed to
    original target scales.
    """
    if not isinstance(config, TrainingConfig):
        raise TypeError("config must be a TrainingConfig instance.")
    _validate_epoch_tensors(inputs, targets)

    model.train()
    observation_count = inputs.shape[0]
    permutation = torch.randperm(observation_count, device=inputs.device)
    totals = _new_accumulator()

    for batch_number, start in enumerate(
        range(0, observation_count, config.batch_size),
        start=1,
    ):
        indices = permutation[start : start + config.batch_size]
        batch_inputs = inputs.index_select(0, indices)
        batch_targets = targets.index_select(0, indices)
        current_batch_size = indices.numel()

        optimizer.zero_grad(set_to_none=True)
        components = _calculate_checked_batch_losses(
            model,
            batch_inputs,
            batch_targets,
            config,
            "training",
            batch_number,
            normalizer,
        )
        components.total_loss.backward()
        optimizer.step()
        _accumulate_components(totals, components, current_batch_size)

    return _mean_metrics(totals, observation_count)


def validate_one_epoch(
    model: PINN,
    inputs: Tensor,
    targets: Tensor,
    config: TrainingConfig,
    normalizer: TargetNormalizer | None = None,
) -> LossMetrics:
    """Evaluate loss components without optimizer updates.

    Gradient tracking remains enabled for coordinate derivatives and the
    Navier-Stokes second derivatives; no ``torch.no_grad()`` context is used.
    Validation is batched to limit the memory needed for higher-order graphs.
    When a normalizer is supplied, ``targets`` must already be normalized using
    training-only statistics from that fitted normalizer.
    """
    if not isinstance(config, TrainingConfig):
        raise TypeError("config must be a TrainingConfig instance.")
    _validate_epoch_tensors(inputs, targets)

    was_training = model.training
    model.eval()
    observation_count = inputs.shape[0]
    totals = _new_accumulator()
    try:
        with torch.enable_grad():
            for batch_number, start in enumerate(
                range(0, observation_count, config.batch_size),
                start=1,
            ):
                end = min(start + config.batch_size, observation_count)
                batch_inputs = inputs[start:end]
                batch_targets = targets[start:end]
                components = _calculate_checked_batch_losses(
                    model,
                    batch_inputs,
                    batch_targets,
                    config,
                    "validation",
                    batch_number,
                    normalizer,
                )
                _accumulate_components(totals, components, end - start)
    finally:
        model.train(was_training)

    return _mean_metrics(totals, observation_count)


def _append_metrics(
    history: TrainingHistory,
    prefix: str,
    metrics: LossMetrics,
) -> None:
    """Append one epoch's component metrics to the matching history lists."""
    for name, value in metrics.items():
        history[f"{prefix}_{name}"].append(value)  # type: ignore[literal-required]


def train_model(
    csv_path: str | Path | None = None,
    config: TrainingConfig | None = None,
    checkpoint_path: str | Path | None = None,
    device: torch.device | str | None = None,
) -> tuple[PINN, TrainingHistory]:
    """Train a PINN, checkpoint the best validation model, and return history.

    Parameters
    ----------
    csv_path : str or pathlib.Path or None
        Dataset path. Defaults to ``data/Flow_Cleaned.csv`` in the project root.
    config : TrainingConfig or None
        Training configuration. A default configuration is used when omitted.
    checkpoint_path : str or pathlib.Path or None
        Best-model checkpoint path. Defaults to
        ``checkpoints/best_pinn.pth`` in the project root.
    device : torch.device, str, or None
        Optional device override. Otherwise CUDA is selected when available,
        with CPU as the fallback.

    Returns
    -------
    tuple[PINN, TrainingHistory]
        The model restored to its best validation weights and the eight
        per-epoch training/validation loss series. The returned model outputs
        normalized ``(u, v, p)`` predictions. Use the ``normalizer_mean`` and
        ``normalizer_std`` tensors saved in the checkpoint with
        :meth:`TargetNormalizer.inverse_transform` (or equivalent
        ``predictions * std + mean``) to restore original target scales.
    """
    if config is None:
        config = TrainingConfig()
    if not isinstance(config, TrainingConfig):
        raise TypeError("config must be a TrainingConfig instance.")

    project_root = Path(__file__).resolve().parents[1]
    resolved_csv_path = (
        Path(csv_path) if csv_path is not None else project_root / "data" / "Flow_Cleaned.csv"
    )
    resolved_checkpoint_path = (
        Path(checkpoint_path)
        if checkpoint_path is not None
        else project_root / "checkpoints" / "best_pinn.pth"
    )
    resolved_checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    resolved_device = _get_device(device)

    dataset = prepare_training_data(resolved_csv_path, config)
    normalizer = TargetNormalizer().fit(dataset.train_targets)
    train_inputs = dataset.train_inputs.to(resolved_device)
    train_targets = normalizer.normalize(dataset.train_targets).to(resolved_device)
    validation_inputs = dataset.validation_inputs.to(resolved_device)
    validation_targets = normalizer.normalize(dataset.validation_targets).to(
        resolved_device
    )

    torch.manual_seed(config.random_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.random_seed)
    model = PINN().to(resolved_device)
    optimizer = Adam(model.parameters(), lr=config.learning_rate)

    history: TrainingHistory = {
        "train_total_loss": [],
        "train_data_loss": [],
        "train_continuity_loss": [],
        "train_momentum_loss": [],
        "validation_total_loss": [],
        "validation_data_loss": [],
        "validation_continuity_loss": [],
        "validation_momentum_loss": [],
    }

    best_validation_loss = float("inf")
    best_epoch = 0
    best_model_state: dict[str, Tensor] | None = None
    epochs_without_improvement = 0

    for epoch in range(1, config.epochs + 1):
        training_metrics = train_one_epoch(
            model,
            optimizer,
            train_inputs,
            train_targets,
            config,
            normalizer,
        )
        validation_metrics = validate_one_epoch(
            model,
            validation_inputs,
            validation_targets,
            config,
            normalizer,
        )
        _append_metrics(history, "train", training_metrics)
        _append_metrics(history, "validation", validation_metrics)

        current_validation_loss = validation_metrics["total_loss"]
        if current_validation_loss < best_validation_loss:
            best_validation_loss = current_validation_loss
            best_epoch = epoch
            epochs_without_improvement = 0
            best_model_state = {
                name: value.detach().clone()
                for name, value in model.state_dict().items()
            }
            checkpoint = {
                "model_state_dict": {
                    name: value.detach().cpu().clone()
                    for name, value in model.state_dict().items()
                },
                "optimizer_state_dict": optimizer.state_dict(),
                "best_validation_loss": best_validation_loss,
                "epoch": best_epoch,
                "flow_type": config.flow_type,
                "random_seed": config.random_seed,
                "validation_split": config.validation_split,
                "training_config": asdict(config),
                "normalizer_mean": normalizer.mean.detach().cpu().clone(),
                "normalizer_std": normalizer.std.detach().cpu().clone(),
            }
            torch.save(checkpoint, resolved_checkpoint_path)
        else:
            epochs_without_improvement += 1

        print(
            f"Epoch {epoch:>4}/{config.epochs} | "
            f"train total={training_metrics['total_loss']:.6g} "
            f"(data={training_metrics['data_loss']:.6g}, "
            f"continuity={training_metrics['continuity_loss']:.6g}, "
            f"momentum={training_metrics['momentum_loss']:.6g}) | "
            f"validation total={validation_metrics['total_loss']:.6g} "
            f"(data={validation_metrics['data_loss']:.6g}, "
            f"continuity={validation_metrics['continuity_loss']:.6g}, "
            f"momentum={validation_metrics['momentum_loss']:.6g})"
        )

        if epochs_without_improvement >= config.patience:
            print(
                f"Early stopping at epoch {epoch}; validation loss did not improve "
                f"for {config.patience} consecutive epochs."
            )
            break

    if best_model_state is None:
        raise RuntimeError("Training completed without producing a best checkpoint.")
    model.load_state_dict(best_model_state)
    return model, history
