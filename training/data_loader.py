"""Dataset loading and splitting utilities for AeroTwin PINN training.

The data loader reads the cleaned fluid-flow CSV and prepares raw, unscaled
PyTorch tensors. PINN derivatives must be calculated with PyTorch
automatic differentiation rather than from stored derivative columns.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Union

import numpy as np
import pandas as pd
import torch
from torch import Tensor

try:
    from .config import TrainingConfig
except ImportError:
    from config import TrainingConfig


INPUT_COLUMNS = ("t", "x", "y")
TARGET_COLUMNS = ("u", "v", "p")
GROUP_COLUMN = "sample_id"
REQUIRED_COLUMNS = (*INPUT_COLUMNS, *TARGET_COLUMNS, GROUP_COLUMN)

PathLike = Union[str, Path]


@dataclass(frozen=True)
class AeroTwinDataset:
    """Training and validation tensors prepared from the fluid-flow CSV.

    Attributes
    ----------
    train_inputs : torch.Tensor
        Training coordinates with columns ``(t, x, y)`` and shape ``[N, 3]``.
    train_targets : torch.Tensor
        Training values with columns ``(u, v, p)`` and shape ``[N, 3]``.
    validation_inputs : torch.Tensor
        Validation coordinates with columns ``(t, x, y)`` and shape ``[M, 3]``.
    validation_targets : torch.Tensor
        Validation values with columns ``(u, v, p)`` and shape ``[M, 3]``.

    Input tensors are float32 leaves created with ``requires_grad=False``.
    They can be made differentiable for PINN calculations with:

        differentiable_inputs = train_inputs.detach().clone().requires_grad_(True)

    No normalization or scaling is applied by this module. Rows are split by
    ``sample_id`` so that no sample is shared by training and validation.
    """

    train_inputs: Tensor
    train_targets: Tensor
    validation_inputs: Tensor
    validation_targets: Tensor


def load_csv_dataset(
    csv_path: PathLike,
    flow_type: str | None = None,
) -> pd.DataFrame:
    """Load and validate the required fluid-flow columns from a CSV file.

    When ``flow_type`` is provided, flow labels are normalized by stripping
    whitespace and converting to lowercase before the requested subset is
    selected. Filtering occurs before required numeric and sample-group
    validation. When ``flow_type`` is None, both flow types retain the existing
    loading behavior and ``flow_type`` does not need to be a CSV column.
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    if not path.is_file():
        raise ValueError(f"Dataset path is not a file: {path}")

    try:
        dataframe = pd.read_csv(path)
    except Exception as error:
        raise ValueError(f"Could not read CSV dataset '{path}'.") from error

    missing_columns = [
        column for column in REQUIRED_COLUMNS if column not in dataframe.columns
    ]
    if missing_columns:
        raise ValueError(
            "Missing required dataset columns: " + ", ".join(missing_columns)
        )

    if dataframe.empty:
        raise ValueError("Dataset is empty and contains no training rows.")

    required_data = dataframe.loc[:, list(REQUIRED_COLUMNS)].copy()

    if flow_type is not None:
        if "flow_type" not in dataframe.columns:
            raise ValueError(
                "CSV dataset is missing required column 'flow_type' "
                "for flow-specific filtering."
            )

        normalized_flow = dataframe["flow_type"].map(
            lambda value: str(value).strip().lower()
            if pd.notna(value)
            else None
        )

        missing_flow_count = int(normalized_flow.isna().sum())
        if missing_flow_count:
            raise ValueError(
                f"Required column 'flow_type' contains {missing_flow_count} "
                "missing value(s)."
            )

        unsupported_labels = sorted(
            set(normalized_flow.unique()) - {"laminar", "turbulent"}
        )
        if unsupported_labels:
            raise ValueError(
                "Unsupported flow_type label(s): "
                + ", ".join(repr(label) for label in unsupported_labels)
            )

        if flow_type not in ("laminar", "turbulent"):
            raise ValueError(
                "flow_type must be None, 'laminar', or 'turbulent'."
            )

        required_data = dataframe.loc[
            normalized_flow == flow_type,
            list(REQUIRED_COLUMNS),
        ].copy()

        if required_data.empty:
            raise ValueError(
                f"Filtering for flow_type '{flow_type}' produced no observations."
            )

    if required_data[GROUP_COLUMN].isna().any():
        missing_count = int(required_data[GROUP_COLUMN].isna().sum())
        raise ValueError(
            f"Required column '{GROUP_COLUMN}' contains "
            f"{missing_count} missing value(s)."
        )

    if required_data[GROUP_COLUMN].nunique(dropna=False) < 2:
        raise ValueError(
            "At least two distinct sample_id values are required after "
            "filtering for a group-based train/validation split."
        )

    model_columns = (*INPUT_COLUMNS, *TARGET_COLUMNS)

    for column in model_columns:
        if required_data[column].isna().any():
            missing_count = int(required_data[column].isna().sum())
            raise ValueError(
                f"Required column '{column}' contains {missing_count} missing value(s)."
            )

        try:
            required_data[column] = pd.to_numeric(
                required_data[column], errors="raise"
            )
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"Required column '{column}' contains a non-numeric value."
            ) from error

    numeric_values = required_data.loc[:, list(model_columns)].to_numpy(
        dtype=np.float64
    )
    if not np.isfinite(numeric_values).all():
        non_finite_columns = [
            column
            for column in model_columns
            if not np.isfinite(
                required_data[column].to_numpy(dtype=np.float64)
            ).all()
        ]
        raise ValueError(
            "Required columns contain non-finite values: "
            + ", ".join(non_finite_columns)
        )

    return required_data


def split_dataset(
    inputs: np.ndarray,
    targets: np.ndarray,
    validation_split: float,
    random_seed: int,
    sample_ids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split a dataset by sample_id using a reproducible seeded permutation.

    The split is performed on unique ``sample_id`` values, never on individual
    observations. This prevents observations from the same physical sample
    from appearing in both training and validation sets.

    Parameters
    ----------
    inputs : numpy.ndarray
        Input values shaped ``[N, 3]`` in ``(t, x, y)`` order.
    targets : numpy.ndarray
        Target values shaped ``[N, 3]`` in ``(u, v, p)`` order.
    validation_split : float
        Fraction of unique sample groups assigned to validation.
    random_seed : int
        Seed used to shuffle the unique sample IDs reproducibly.
    sample_ids : numpy.ndarray
        One sample identifier for every row, shaped ``[N]``.

    Returns
    -------
    tuple[numpy.ndarray, ...]
        Training inputs, training targets, validation inputs, and validation
        targets. The result contains no sample ID in both partitions.
    """
    if not isinstance(inputs, np.ndarray) or not isinstance(targets, np.ndarray):
        raise TypeError("inputs and targets must be NumPy arrays.")
    if sample_ids is None:
        raise TypeError(
            "sample_ids is required for group-based train/validation splitting."
        )
    if not isinstance(sample_ids, np.ndarray):
        raise TypeError("sample_ids must be a NumPy array.")

    if inputs.ndim != 2 or inputs.shape[1] != 3:
        raise ValueError(
            f"Expected inputs shaped [N, 3], but received {inputs.shape}."
        )
    if targets.shape != (inputs.shape[0], 3):
        raise ValueError(
            f"Expected targets shaped [{inputs.shape[0]}, 3], but received "
            f"{targets.shape}."
        )
    if sample_ids.shape != (inputs.shape[0],):
        raise ValueError(
            f"Expected sample_ids shaped [N], but received {sample_ids.shape}."
        )

    try:
        inputs_are_finite = np.isfinite(inputs).all()
        targets_are_finite = np.isfinite(targets).all()
    except (TypeError, ValueError) as error:
        raise ValueError(
            "inputs and targets must contain only finite numeric values."
        ) from error
    if not inputs_are_finite or not targets_are_finite:
        raise ValueError(
            "inputs and targets must contain only finite numeric values; "
            "NaN and infinity are not allowed."
        )

    if pd.isna(sample_ids).any():
        raise ValueError("sample_ids must not contain missing identifiers.")
    if any(
        isinstance(sample_id, (int, float, complex, np.number))
        and not np.isfinite(sample_id)
        for sample_id in sample_ids
    ):
        raise ValueError("sample_ids must not contain non-finite identifiers.")

    if isinstance(validation_split, bool) or not isinstance(
        validation_split, (int, float)
    ):
        raise TypeError("validation_split must be a real number.")
    validation_split = float(validation_split)
    if not np.isfinite(validation_split):
        raise ValueError("validation_split must be finite.")
    if not 0.0 < validation_split < 1.0:
        raise ValueError("validation_split must be greater than 0 and less than 1.")

    if isinstance(random_seed, bool) or not isinstance(random_seed, int):
        raise TypeError("random_seed must be an integer.")

    unique_sample_ids = np.unique(sample_ids)
    number_of_groups = unique_sample_ids.size
    if number_of_groups < 2:
        raise ValueError(
            "At least two distinct sample_id values are required for a "
            "train/validation split."
        )

    validation_size = int(round(number_of_groups * validation_split))
    validation_size = min(max(validation_size, 1), number_of_groups - 1)

    random_generator = np.random.default_rng(random_seed)
    shuffled_groups = random_generator.permutation(unique_sample_ids)

    validation_groups = set(shuffled_groups[:validation_size].tolist())
    training_groups = set(shuffled_groups[validation_size:].tolist())

    if validation_groups.intersection(training_groups):
        raise RuntimeError("The group split assigned a sample_id to both partitions.")

    training_mask = np.array(
        [sample_id in training_groups for sample_id in sample_ids],
        dtype=bool,
    )
    validation_mask = np.array(
        [sample_id in validation_groups for sample_id in sample_ids],
        dtype=bool,
    )

    if not training_mask.any() or not validation_mask.any():
        raise RuntimeError("The group split produced an empty partition.")

    train_inputs = inputs[training_mask]
    train_targets = targets[training_mask]
    validation_inputs = inputs[validation_mask]
    validation_targets = targets[validation_mask]

    train_group_ids = set(sample_ids[training_mask].tolist())
    validation_group_ids = set(sample_ids[validation_mask].tolist())
    if train_group_ids.intersection(validation_group_ids):
        raise RuntimeError("A sample_id appears in both training and validation data.")

    return (
        train_inputs,
        train_targets,
        validation_inputs,
        validation_targets,
    )


def prepare_training_data(
    csv_path: PathLike,
    config: TrainingConfig | None = None,
) -> AeroTwinDataset:
    """Load, validate, split, and convert the AeroTwin dataset to PyTorch tensors.

    Parameters
    ----------
    csv_path : str or pathlib.Path
        Path to ``Flow_Cleaned.csv``.
    config : TrainingConfig or None
        Training configuration supplying ``validation_split`` and
        ``random_seed``. A default ``TrainingConfig`` is used when omitted.

    Returns
    -------
    AeroTwinDataset
        Frozen dataclass containing float32 training and validation tensors.

    Notes
    -----
    Input column order is always ``(t, x, y)`` and target order is always
    ``(u, v, p)``. Unique ``sample_id`` values are shuffled with the configured
    seed, and validation receives approximately ``validation_split`` of those
    groups. All rows for a selected sample remain together. Stored derivative,
    ``flow_type``, and ``sample_id`` columns are not used as model features or
    as PINN derivatives. No normalization or scaling is performed.
    """
    if config is None:
        config = TrainingConfig()
    if not isinstance(config, TrainingConfig):
        raise TypeError("config must be a TrainingConfig instance.")

    dataframe = load_csv_dataset(
        csv_path,
        flow_type=config.flow_type,
    )

    inputs = dataframe.loc[:, list(INPUT_COLUMNS)].to_numpy(
        dtype=np.float32,
        copy=False,
    )
    targets = dataframe.loc[:, list(TARGET_COLUMNS)].to_numpy(
        dtype=np.float32,
        copy=False,
    )
    sample_ids = dataframe[GROUP_COLUMN].to_numpy(copy=False)

    (
        train_inputs,
        train_targets,
        validation_inputs,
        validation_targets,
    ) = split_dataset(
        inputs,
        targets,
        validation_split=config.validation_split,
        random_seed=config.random_seed,
        sample_ids=sample_ids,
    )

    train_inputs_tensor = torch.as_tensor(train_inputs, dtype=torch.float32)
    train_targets_tensor = torch.as_tensor(train_targets, dtype=torch.float32)
    validation_inputs_tensor = torch.as_tensor(validation_inputs, dtype=torch.float32)
    validation_targets_tensor = torch.as_tensor(validation_targets, dtype=torch.float32)

    for name, tensor in (
        ("train_inputs", train_inputs_tensor),
        ("train_targets", train_targets_tensor),
        ("validation_inputs", validation_inputs_tensor),
        ("validation_targets", validation_targets_tensor),
    ):
        if tensor.dtype != torch.float32:
            raise RuntimeError(f"{name} is not a float32 tensor.")
        if not torch.isfinite(tensor).all():
            raise RuntimeError(
                f"{name} contains NaN or infinite values after float32 conversion."
            )

    return AeroTwinDataset(
        train_inputs=train_inputs_tensor,
        train_targets=train_targets_tensor,
        validation_inputs=validation_inputs_tensor,
        validation_targets=validation_targets_tensor,
    )


load_data = prepare_training_data
