"""Temporary validation checks for the AeroTwin data loader.

Run from the project root with: python test_data_loader.py
This script validates data loading only; it does not start model training.
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

from training.config import TrainingConfig
from training.data_loader import prepare_training_data


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "data" / "Flow_Cleaned.csv"
CONFIG = TrainingConfig()
DATASET_STATE: dict[str, object] = {}
PASSED_TESTS = 0
FAILED_TESTS = 0


def report(label: str, check) -> None:
    """Run one check and print a clear PASS or FAIL result."""
    global PASSED_TESTS, FAILED_TESTS
    try:
        check()
    except Exception as error:
        FAILED_TESTS += 1
        print(f"FAIL: {label} — {type(error).__name__}: {error}")
    else:
        PASSED_TESTS += 1
        print(f"PASS: {label}")


def get_dataset():
    if "dataset" not in DATASET_STATE:
        raise RuntimeError("The dataset could not be loaded in test 1.")
    return DATASET_STATE["dataset"]


def check_load_dataset() -> None:
    DATASET_STATE["dataset"] = prepare_training_data(DATA_PATH, CONFIG)


def check_and_print_shapes() -> None:
    dataset = get_dataset()
    shapes = {
        "training inputs": tuple(dataset.train_inputs.shape),
        "training targets": tuple(dataset.train_targets.shape),
        "validation inputs": tuple(dataset.validation_inputs.shape),
        "validation targets": tuple(dataset.validation_targets.shape),
    }
    for name, shape in shapes.items():
        print(f"  {name}: {shape}")
    assert all(len(shape) == 2 for shape in shapes.values()), shapes


def check_float32_dtypes() -> None:
    dataset = get_dataset()
    tensors = (
        dataset.train_inputs,
        dataset.train_targets,
        dataset.validation_inputs,
        dataset.validation_targets,
    )
    assert all(tensor.dtype == torch.float32 for tensor in tensors), [
        tensor.dtype for tensor in tensors
    ]


def check_finite_values() -> None:
    dataset = get_dataset()
    tensors = (
        dataset.train_inputs,
        dataset.train_targets,
        dataset.validation_inputs,
        dataset.validation_targets,
    )
    assert all(torch.isfinite(tensor).all().item() for tensor in tensors)


def check_three_columns() -> None:
    dataset = get_dataset()
    assert dataset.train_inputs.ndim == 2 and dataset.train_inputs.shape[1] == 3
    assert dataset.validation_inputs.ndim == 2 and dataset.validation_inputs.shape[1] == 3
    assert dataset.train_targets.ndim == 2 and dataset.train_targets.shape[1] == 3
    assert dataset.validation_targets.ndim == 2 and dataset.validation_targets.shape[1] == 3


def check_group_split() -> None:
    dataset = get_dataset()
    frame = pd.read_csv(DATA_PATH)
    sample_ids = frame["sample_id"].to_numpy()
    unique_ids = np.unique(sample_ids)

    validation_size = int(round(unique_ids.size * CONFIG.validation_split))
    validation_size = min(max(validation_size, 1), unique_ids.size - 1)
    shuffled_ids = np.random.default_rng(CONFIG.random_seed).permutation(unique_ids)
    validation_ids = set(shuffled_ids[:validation_size].tolist())
    training_ids = set(shuffled_ids[validation_size:].tolist())
    assert training_ids.isdisjoint(validation_ids), "Reproduced ID sets overlap."

    training_mask = np.array([sample_id in training_ids for sample_id in sample_ids])
    validation_mask = np.array([sample_id in validation_ids for sample_id in sample_ids])
    input_values = frame[["t", "x", "y"]].to_numpy(dtype=np.float32)
    target_values = frame[["u", "v", "p"]].to_numpy(dtype=np.float32)

    assert torch.equal(
        dataset.train_inputs, torch.as_tensor(input_values[training_mask])
    )
    assert torch.equal(
        dataset.train_targets, torch.as_tensor(target_values[training_mask])
    )
    assert torch.equal(
        dataset.validation_inputs, torch.as_tensor(input_values[validation_mask])
    )
    assert torch.equal(
        dataset.validation_targets, torch.as_tensor(target_values[validation_mask])
    )


def check_reproducibility() -> None:
    dataset = get_dataset()
    repeated = prepare_training_data(DATA_PATH, CONFIG)
    for name in (
        "train_inputs",
        "train_targets",
        "validation_inputs",
        "validation_targets",
    ):
        assert torch.equal(getattr(dataset, name), getattr(repeated, name)), name


def main() -> None:
    print(f"Dataset: {DATA_PATH}")
    report("load dataset with prepare_training_data()", check_load_dataset)
    report("print and validate tensor shapes", check_and_print_shapes)
    report("all tensors have dtype torch.float32", check_float32_dtypes)
    report("all tensors contain only finite values", check_finite_values)
    report("inputs and targets each have three columns", check_three_columns)
    report("sample IDs are disjoint across the reproduced group split", check_group_split)
    report("repeated load with the same configuration is identical", check_reproducibility)
    print(f"\nSummary: {PASSED_TESTS} passed, {FAILED_TESTS} failed.")
    if FAILED_TESTS:
        sys.exit(1)


if __name__ == "__main__":
    main()
