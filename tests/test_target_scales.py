"""Report training-target scales for the AeroTwin PINN dataset.

Run from the project root with::

    python -m tests.test_target_scales

This diagnostic uses only the training split. It does not initialize a model,
train, normalize, or alter the dataset.
"""

import math
from pathlib import Path

import torch

from training.config import TrainingConfig
from training.data_loader import prepare_training_data


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "Flow_Cleaned.csv"
TARGET_NAMES = ("u", "v", "p")


def main() -> int:
    """Compute and print descriptive statistics for training targets."""
    try:
        dataset = prepare_training_data(DATA_PATH, TrainingConfig())
    except (FileNotFoundError, TypeError, ValueError, RuntimeError) as error:
        print(f"ERROR: Could not load the training split: {error}")
        return 1

    # Use training targets only; validation observations are intentionally excluded.
    targets = dataset.train_targets
    statistics: dict[str, dict[str, float]] = {}

    for index, name in enumerate(TARGET_NAMES):
        values = targets[:, index]
        # These summarize location, spread, and absolute magnitude for each output.
        statistics[name] = {
            "Minimum": float(torch.min(values).item()),
            "Maximum": float(torch.max(values).item()),
            "Mean": float(torch.mean(values).item()),
            "Standard deviation": float(torch.std(values, correction=1).item()),
            "Mean absolute value": float(torch.mean(torch.abs(values)).item()),
        }

    standard_deviations = [statistics[name]["Standard deviation"] for name in TARGET_NAMES]
    smallest_std = min(standard_deviations)
    largest_std = max(standard_deviations)
    if smallest_std == 0.0:
        std_ratio = math.inf
    else:
        std_ratio = largest_std / smallest_std

    all_values = [
        value
        for target_statistics in statistics.values()
        for value in target_statistics.values()
    ] + [std_ratio]
    if not all(math.isfinite(value) for value in all_values):
        print("ERROR: One or more reported statistics are non-finite.")
        return 1

    print(f"Training-target scale summary — {len(targets)} training observations")
    print(f"Dataset: {DATA_PATH}")
    print("\nStatistics (computed independently for each training target)")
    print(f"{'Statistic':<24}{'u':>18}{'v':>18}{'p':>18}")
    print("-" * 78)
    for statistic_name in (
        "Minimum",
        "Maximum",
        "Mean",
        "Standard deviation",
        "Mean absolute value",
    ):
        row_values = [statistics[name][statistic_name] for name in TARGET_NAMES]
        print(
            f"{statistic_name:<24}"
            f"{row_values[0]:>18.10g}"
            f"{row_values[1]:>18.10g}"
            f"{row_values[2]:>18.10g}"
        )

    print(
        "\nLargest-to-smallest target standard deviation ratio: "
        f"{std_ratio:.10g}"
    )
    print("Finite-value check: PASS (all reported values are finite)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
