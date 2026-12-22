"""Lightweight integration checks for the AeroTwin training epoch functions.

Run from the project root with: python test_training.py
This script uses synthetic tensors only and does not start full model training.
"""

import math
import sys
from typing import Any

import torch
from torch import Tensor
from torch.optim import Adam
from unittest.mock import patch

from models.physics_loss import calculate_total_physics_loss
from models.pinn_architecture import PINN
from training.config import TrainingConfig
from training.normalization import TargetNormalizer
from training.train import (
    _calculate_batch_losses,
    train_one_epoch,
    validate_one_epoch,
)


PASSED_TESTS = 0
FAILED_TESTS = 0
TEST_STATE: dict[str, Any] = {}


class StepCountingAdam(Adam):
    """Adam optimizer that records how many batches were optimized."""

    def __init__(self, parameters, learning_rate: float) -> None:
        super().__init__(parameters, lr=learning_rate)
        self.step_count = 0

    def step(self, closure=None):
        result = super().step(closure)
        self.step_count += 1
        return result


def report(label: str, check) -> None:
    """Run one test and print a clear PASS or FAIL result."""
    global PASSED_TESTS, FAILED_TESTS
    try:
        check()
    except Exception as error:
        FAILED_TESTS += 1
        print(f"FAIL: {label} — {type(error).__name__}: {error}")
    else:
        PASSED_TESTS += 1
        print(f"PASS: {label}")


def get_state(name: str) -> Any:
    """Get a setup value or fail with a useful dependency message."""
    if name not in TEST_STATE:
        raise RuntimeError(f"Test setup value '{name}' is unavailable.")
    return TEST_STATE[name]


def check_training_epoch() -> None:
    """Run one training epoch and record relevant state for assertions."""
    torch.manual_seed(7)
    config = TrainingConfig(
        epochs=1,
        batch_size=2,
        learning_rate=0.001,
        random_seed=7,
    )
    model = PINN(hidden_sizes=(8, 8))
    optimizer = StepCountingAdam(model.parameters(), config.learning_rate)
    inputs = torch.tensor(
        [
            [0.01, 0.10, 0.20],
            [0.02, 0.20, 0.10],
            [0.03, 0.30, 0.20],
            [0.04, 0.40, 0.30],
            [0.05, 0.50, 0.40],
        ],
        dtype=torch.float32,
    )
    targets = torch.tensor(
        [
            [0.10, 0.01, -0.20],
            [0.20, -0.01, -0.10],
            [0.30, 0.02, 0.00],
            [0.40, -0.02, 0.10],
            [0.50, 0.03, 0.20],
        ],
        dtype=torch.float32,
    )

    batch_sizes: list[int] = []

    def record_batch_size(module, args, output) -> None:
        del module, output
        batch_sizes.append(int(args[0].shape[0]))

    hook = model.register_forward_hook(record_batch_size)
    try:
        parameters_before = [parameter.detach().clone() for parameter in model.parameters()]
        training_metrics = train_one_epoch(
            model,
            optimizer,
            inputs,
            targets,
            config,
        )
    finally:
        hook.remove()

    TEST_STATE.update(
        {
            "config": config,
            "model": model,
            "optimizer": optimizer,
            "inputs": inputs,
            "targets": targets,
            "training_metrics": training_metrics,
            "parameters_before_training": parameters_before,
            "training_batch_sizes": batch_sizes,
        }
    )


def check_validation_epoch() -> None:
    """Run validation and retain before/after model parameters."""
    model: PINN = get_state("model")
    inputs: Tensor = get_state("inputs")
    targets: Tensor = get_state("targets")
    config: TrainingConfig = get_state("config")

    parameters_before = [parameter.detach().clone() for parameter in model.parameters()]
    validation_metrics = validate_one_epoch(model, inputs, targets, config)
    parameters_after = [parameter.detach().clone() for parameter in model.parameters()]
    TEST_STATE["validation_metrics"] = validation_metrics
    TEST_STATE["parameters_before_validation"] = parameters_before
    TEST_STATE["parameters_after_validation"] = parameters_after


def check_metrics_finite(metrics_name: str) -> None:
    """Assert all four returned loss components are finite Python numbers."""
    metrics = get_state(metrics_name)
    component_names = (
        "total_loss",
        "data_loss",
        "continuity_loss",
        "momentum_loss",
    )
    assert set(metrics) == set(component_names), metrics
    for name in component_names:
        value = metrics[name]
        assert math.isfinite(value), f"{name} is not finite: {value!r}"


def check_parameters_changed_after_training() -> None:
    model: PINN = get_state("model")
    before = get_state("parameters_before_training")
    assert any(
        not torch.equal(old, current.detach())
        for old, current in zip(before, model.parameters(), strict=True)
    ), "No model parameter changed during training."


def check_parameters_unchanged_during_validation() -> None:
    before = get_state("parameters_before_validation")
    after = get_state("parameters_after_validation")
    assert all(
        torch.equal(old, current)
        for old, current in zip(before, after, strict=True)
    ), "At least one model parameter changed during validation."


def check_training_gradients() -> None:
    model: PINN = get_state("model")
    parameters = list(model.parameters())
    assert parameters, "The model has no parameters."
    assert all(parameter.grad is not None for parameter in parameters), (
        "At least one model parameter has no gradient after training."
    )
    assert all(
        torch.isfinite(parameter.grad).all().item()
        for parameter in parameters
        if parameter.grad is not None
    ), "At least one model parameter gradient is non-finite."


def check_final_incomplete_batch() -> None:
    batch_sizes: list[int] = get_state("training_batch_sizes")
    optimizer: StepCountingAdam = get_state("optimizer")
    observation_count: int = get_state("inputs").shape[0]
    batch_size: int = get_state("config").batch_size
    expected_batch_sizes = [batch_size, batch_size, observation_count - 2 * batch_size]

    assert batch_sizes == expected_batch_sizes, (
        f"Expected batches {expected_batch_sizes}, observed {batch_sizes}."
    )
    assert optimizer.step_count == len(expected_batch_sizes), (
        f"Expected {len(expected_batch_sizes)} optimizer steps, "
        f"observed {optimizer.step_count}."
    )
    assert sum(batch_sizes) == observation_count, (
        f"Processed {sum(batch_sizes)} of {observation_count} observations."
    )


def check_normalized_training_epoch() -> None:
    """Fit on synthetic targets and train with the optional normalizer."""
    config: TrainingConfig = get_state("config")
    inputs: Tensor = get_state("inputs")
    targets: Tensor = get_state("targets")
    normalizer = TargetNormalizer().fit(targets)
    normalized_targets = normalizer.normalize(targets)
    model = PINN(hidden_sizes=(8, 8))
    optimizer = StepCountingAdam(model.parameters(), config.learning_rate)
    batch_sizes: list[int] = []

    def record_batch_size(module, args, output) -> None:
        del module, output
        batch_sizes.append(int(args[0].shape[0]))

    hook = model.register_forward_hook(record_batch_size)
    try:
        parameters_before = [parameter.detach().clone() for parameter in model.parameters()]
        metrics = train_one_epoch(
            model,
            optimizer,
            inputs,
            normalized_targets,
            config,
            normalizer,
        )
    finally:
        hook.remove()

    TEST_STATE.update(
        {
            "normalized_normalizer": normalizer,
            "normalized_targets": normalized_targets,
            "normalized_model": model,
            "normalized_optimizer": optimizer,
            "normalized_training_metrics": metrics,
            "normalized_training_batch_sizes": batch_sizes,
            "normalized_parameters_before_training": parameters_before,
        }
    )


def check_normalized_training_metrics_finite() -> None:
    """Confirm all normalized epoch loss components are finite."""
    metrics = get_state("normalized_training_metrics")
    assert set(metrics) == {
        "total_loss",
        "data_loss",
        "continuity_loss",
        "momentum_loss",
    }, metrics
    assert all(math.isfinite(value) for value in metrics.values()), metrics


def check_normalized_training_updates_parameters_and_handles_final_batch() -> None:
    """Check optimizer updates and ensure the incomplete normalized batch ran."""
    model: PINN = get_state("normalized_model")
    before = get_state("normalized_parameters_before_training")
    assert any(
        not torch.equal(old, current.detach())
        for old, current in zip(before, model.parameters(), strict=True)
    ), "Normalized training did not update any model parameter."

    batch_sizes: list[int] = get_state("normalized_training_batch_sizes")
    optimizer: StepCountingAdam = get_state("normalized_optimizer")
    expected_batch_sizes = [2, 2, 1]
    assert batch_sizes == expected_batch_sizes, (
        f"Expected normalized batches {expected_batch_sizes}, observed {batch_sizes}."
    )
    assert optimizer.step_count == len(expected_batch_sizes)
    assert sum(batch_sizes) == get_state("inputs").shape[0]


def check_normalized_validation_is_read_only() -> None:
    """Validate with the fitted normalizer and ensure no parameters are updated."""
    model: PINN = get_state("normalized_model")
    inputs: Tensor = get_state("inputs")
    normalized_targets: Tensor = get_state("normalized_targets")
    config: TrainingConfig = get_state("config")
    normalizer: TargetNormalizer = get_state("normalized_normalizer")
    parameters_before = [parameter.detach().clone() for parameter in model.parameters()]

    metrics = validate_one_epoch(
        model,
        inputs,
        normalized_targets,
        config,
        normalizer,
    )
    assert all(math.isfinite(value) for value in metrics.values()), metrics
    assert all(
        torch.equal(before, after.detach())
        for before, after in zip(parameters_before, model.parameters(), strict=True)
    ), "Normalized validation changed model parameters."
    TEST_STATE["normalized_validation_metrics"] = metrics


def check_normalized_physics_arguments_and_gradients() -> None:
    """Verify normalized data inputs, original-scale physics inputs, and gradients."""
    model: PINN = get_state("normalized_model")
    inputs: Tensor = get_state("inputs")
    normalized_targets: Tensor = get_state("normalized_targets")
    config: TrainingConfig = get_state("config")
    normalizer: TargetNormalizer = get_state("normalized_normalizer")

    model.zero_grad(set_to_none=True)
    with patch(
        "training.train.calculate_total_physics_loss",
        wraps=calculate_total_physics_loss,
    ) as loss_spy:
        components = _calculate_batch_losses(
            model,
            inputs[:2],
            normalized_targets[:2],
            config,
            normalizer,
        )

    arguments = loss_spy.call_args.kwargs
    predictions = arguments["predicted_data"]
    torch.testing.assert_close(arguments["actual_data"], normalized_targets[:2])
    torch.testing.assert_close(
        arguments["physics_predictions"],
        normalizer.inverse_transform(predictions),
    )
    torch.testing.assert_close(
        components.data_loss,
        torch.mean((predictions - normalized_targets[:2]) ** 2),
    )

    # Physics terms alone must backpropagate through inverse_transform to PINN weights.
    (components.continuity_loss + components.momentum_loss).backward()
    gradients = [parameter.grad for parameter in model.parameters()]
    assert all(gradient is not None for gradient in gradients)
    assert any(
        torch.count_nonzero(gradient).item()
        for gradient in gradients
        if gradient is not None
    ), "Physics gradients did not reach model parameters."


def main() -> None:
    report("one synthetic training epoch completes", check_training_epoch)
    report("one validation epoch completes", check_validation_epoch)
    report(
        "training total/data/continuity/momentum losses are finite",
        lambda: check_metrics_finite("training_metrics"),
    )
    report(
        "validation total/data/continuity/momentum losses are finite",
        lambda: check_metrics_finite("validation_metrics"),
    )
    report("at least one model parameter changes during training", check_parameters_changed_after_training)
    report("no model parameters change during validation", check_parameters_unchanged_during_validation)
    report("training calculates finite gradients for model parameters", check_training_gradients)
    report("the final incomplete training batch is processed", check_final_incomplete_batch)
    report("training completes with a fitted target normalizer", check_normalized_training_epoch)
    report("normalized training losses are finite", check_normalized_training_metrics_finite)
    report(
        "normalized training updates parameters and processes the incomplete batch",
        check_normalized_training_updates_parameters_and_handles_final_batch,
    )
    report("normalized validation is finite and does not update parameters", check_normalized_validation_is_read_only)
    report(
        "normalized data and original-scale physics paths preserve gradients",
        check_normalized_physics_arguments_and_gradients,
    )

    print(f"\nSummary: {PASSED_TESTS} passed, {FAILED_TESTS} failed.")
    if FAILED_TESTS:
        sys.exit(1)


if __name__ == "__main__":
    main()
