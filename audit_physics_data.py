"""Audit observations and stored physics-related columns in the AeroTwin CSV.

This is a descriptive data audit only. It does not train a model, normalize
observations, or verify physical units or assumptions.

Run from the project root with: python audit_physics_data.py
"""

from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent
CSV_PATH = PROJECT_ROOT / "data" / "Flow_Cleaned.csv"
SUMMARY_COLUMNS = ("t", "x", "y", "u", "v", "p")
DERIVATIVE_COLUMNS = ("dudx", "dudy", "dvdx", "dvdy", "dudt", "dvdt")
REQUIRED_COLUMNS = (
    *SUMMARY_COLUMNS,
    *DERIVATIVE_COLUMNS,
    "sample_id",
    "flow_type",
)


def load_dataset(csv_path: Path) -> pd.DataFrame:
    """Load the audit CSV, raising clear errors for common input problems."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset CSV was not found: {csv_path}")
    if not csv_path.is_file():
        raise ValueError(f"Dataset path is not a file: {csv_path}")

    try:
        dataframe = pd.read_csv(csv_path)
    except (OSError, pd.errors.ParserError, UnicodeDecodeError) as error:
        raise ValueError(f"Could not read dataset CSV '{csv_path}': {error}") from error

    missing_columns = [column for column in REQUIRED_COLUMNS if column not in dataframe.columns]
    if missing_columns:
        raise ValueError(
            "Dataset is missing required audit column(s): " + ", ".join(missing_columns)
        )
    if dataframe.empty:
        raise ValueError("Dataset CSV contains no observations.")
    return dataframe


def print_numeric_summary(dataframe: pd.DataFrame, columns: tuple[str, ...]) -> None:
    """Print min, max, mean, and standard deviation for selected columns."""
    print("\nNUMERIC SUMMARY (pandas sample standard deviation)")
    numeric_data = dataframe.loc[:, list(columns)].apply(pd.to_numeric, errors="coerce")
    summary = numeric_data.agg(["min", "max", "mean", "std"]).transpose()
    print(summary.to_string(float_format=lambda value: f"{value:.8g}"))


def print_basic_audit(dataframe: pd.DataFrame) -> None:
    """Print dataset dimensions, schema, distributions, and value counts."""
    print(f"Dataset: {CSV_PATH}")
    print(f"\nDATASET SHAPE\n{dataframe.shape[0]} rows × {dataframe.shape[1]} columns")

    print("\nCOLUMNS AND DATA TYPES")
    for column, dtype in dataframe.dtypes.items():
        print(f"  {column}: {dtype}")

    print_numeric_summary(dataframe, SUMMARY_COLUMNS)

    print("\nUNIQUE COORDINATE VALUES")
    for column in ("t", "x", "y"):
        print(f"  {column}: {dataframe[column].nunique(dropna=True)}")

    print(f"\nUNIQUE sample_id VALUES\n  {dataframe['sample_id'].nunique(dropna=True)}")

    print("\nOBSERVATIONS BY flow_type")
    flow_counts = dataframe["flow_type"].value_counts(dropna=False)
    print(flow_counts.to_string())

    total_observations = len(dataframe)
    print("\nFLOW-TYPE PROPORTIONS")
    for flow_type in ("laminar", "turbulent"):
        count = int((dataframe["flow_type"] == flow_type).sum())
        proportion = count / total_observations if total_observations else float("nan")
        print(f"  {flow_type}: {count}/{total_observations} ({proportion:.2%})")

    flow_type_counts_per_sample = dataframe.groupby("sample_id", dropna=False)[
        "flow_type"
    ].nunique(dropna=False)
    multi_flow_samples = flow_type_counts_per_sample[flow_type_counts_per_sample > 1]
    print("\nSAMPLE ID / FLOW-TYPE CONSISTENCY")
    if multi_flow_samples.empty:
        print("  PASS: Each non-missing sample_id is associated with only one flow_type.")
    else:
        print(
            "  FAIL: "
            f"{len(multi_flow_samples)} sample_id value(s) are associated with "
            "multiple flow_type values."
        )
        print(f"  Affected sample_id values: {multi_flow_samples.index.tolist()}")


def print_derivative_audit(dataframe: pd.DataFrame) -> None:
    """Summarize stored derivatives and inspect the stored continuity expression."""
    print_numeric_summary(dataframe, DERIVATIVE_COLUMNS)

    try:
        derivatives = dataframe.loc[:, ["dudx", "dvdy"]].apply(
            pd.to_numeric,
            errors="coerce",
        )
        continuity_expression = derivatives["dudx"] + derivatives["dvdy"]
        finite_continuity = continuity_expression[np.isfinite(continuity_expression)]
        if finite_continuity.empty:
            print("\nSTORED-DERIVATIVE CONTINUITY DIAGNOSTIC")
            print("  No finite dudx + dvdy values are available.")
        else:
            absolute_values = finite_continuity.abs()
            mean_absolute = float(absolute_values.mean())
            maximum_absolute = float(absolute_values.max())
            root_mean_square = float(np.sqrt(np.mean(np.square(finite_continuity))))
            print("\nSTORED-DERIVATIVE CONTINUITY DIAGNOSTIC")
            print(f"  Mean absolute value of dudx + dvdy: {mean_absolute:.8g}")
            print(f"  Maximum absolute value of dudx + dvdy: {maximum_absolute:.8g}")
            print(f"  RMS of dudx + dvdy: {root_mean_square:.8g}")
    except (TypeError, ValueError) as error:
        print(f"\nSTORED-DERIVATIVE CONTINUITY DIAGNOSTIC\n  Could not calculate: {error}")

    print(
        "  Interpretation: This is only a diagnostic of the stored derivatives; "
        "it is not proof that the model satisfies continuity."
    )


def print_integrity_audit(dataframe: pd.DataFrame) -> None:
    """Report missing/infinite values and exact duplicate rows."""
    print("\nDATA INTEGRITY CHECKS")
    missing_counts = dataframe.isna().sum()
    missing_total = int(missing_counts.sum())
    print(f"  Missing values: {missing_total} total")
    if missing_total:
        print(missing_counts[missing_counts > 0].to_string())

    numeric_data = dataframe.select_dtypes(include=["number"])
    if numeric_data.empty:
        infinite_counts = pd.Series(dtype="int64")
    else:
        infinite_counts = pd.Series(
            np.isinf(numeric_data.to_numpy(dtype=np.float64)).sum(axis=0),
            index=numeric_data.columns,
        )
    infinite_total = int(infinite_counts.sum())
    print(f"  Infinite values: {infinite_total} total")
    if infinite_total:
        print(infinite_counts[infinite_counts > 0].to_string())

    duplicate_count = int(dataframe.duplicated().sum())
    print(f"  Duplicate rows (excluding first occurrence): {duplicate_count}")


def print_unverified_assumptions() -> None:
    """State key physical interpretations that this audit cannot establish."""
    print("\nPHYSICS ASSUMPTIONS THAT REMAIN UNVERIFIED")
    statements = (
        "The CSV column names do not establish physical units.",
        "The density and viscosity values currently used in the project are "
        "experimental standard-air assumptions, not verified dataset properties.",
        "The pressure reference and pressure scaling are unknown unless established "
        "by project documentation.",
        "The meaning and reliability of the stored derivatives are not established "
        "by their presence in the CSV.",
        "The turbulent flow data may require a turbulence model or additional physics.",
        "Dataset ranges alone cannot prove the physical units.",
    )
    for statement in statements:
        print(f"  - {statement}")


def main() -> int:
    """Run the audit and return a process-compatible status code."""
    try:
        dataframe = load_dataset(CSV_PATH)
    except (FileNotFoundError, ValueError) as error:
        print(f"ERROR: {error}")
        return 1

    print_basic_audit(dataframe)
    print_derivative_audit(dataframe)
    print_integrity_audit(dataframe)
    print_unverified_assumptions()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
