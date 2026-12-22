"""Compare stored derivatives with local finite-difference estimates.

Run from the project root with::

    python -m tests.test_stored_derivative_consistency

This is a numerical consistency diagnostic, not a proof of derivative
correctness or physical validity. Finite differences are approximate and can
be sensitive to noise, sparse sampling, and missing neighboring points. No
physical units are assumed, and no Navier-Stokes residuals are calculated.
Central differences use valid observations on both sides of the centre point.
Forward and backward differences are first-order endpoint approximations and
may be less accurate than central differences.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "Flow_Cleaned.csv"
FLOW_TYPES = ("laminar", "turbulent")
COORDINATES = ("t", "x", "y")
DERIVATIVE_SPECS = {
    "dudx": ("u", "x", ("t", "y")),
    "dudy": ("u", "y", ("t", "x")),
    "dvdx": ("v", "x", ("t", "y")),
    "dvdy": ("v", "y", ("t", "x")),
    "dudt": ("u", "t", ("x", "y")),
    "dvdt": ("v", "t", ("x", "y")),
}
REQUIRED_COLUMNS = (
    *COORDINATES,
    "u",
    "v",
    *DERIVATIVE_SPECS,
    "flow_type",
    "sample_id",
)


@dataclass(frozen=True)
class DifferenceSamples:
    """Finite-difference estimates and paired stored values for one derivative."""

    estimates: np.ndarray
    stored: np.ndarray
    methods: tuple[str, ...]
    spacings: np.ndarray


def load_dataset(csv_path: Path) -> pd.DataFrame:
    """Read the cleaned CSV and validate or sanitize usable input values.

    Numeric coordinate, velocity, and stored-derivative columns are coerced
    safely: nonnumeric and infinite values become missing. Missing stored
    derivatives remain available for stencil calculations, but cannot be paired
    with an estimate. Missing or blank sample IDs and unsupported flow types are
    omitted because they cannot support a valid within-sample comparison.
    """
    if not csv_path.exists():
        raise FileNotFoundError(f"Cleaned dataset was not found: {csv_path}")
    if not csv_path.is_file():
        raise ValueError(f"Dataset path is not a file: {csv_path}")
    try:
        frame = pd.read_csv(csv_path)
    except (OSError, pd.errors.ParserError, UnicodeDecodeError) as error:
        raise ValueError(f"Could not read dataset '{csv_path}': {error}") from error

    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError("Missing required column(s): " + ", ".join(missing))
    if frame.empty:
        raise ValueError("Cleaned dataset contains no rows.")

    frame = frame.copy()
    numeric_columns = (*COORDINATES, "u", "v", *DERIVATIVE_SPECS)
    for column in numeric_columns:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
        frame.loc[~np.isfinite(frame[column].to_numpy(dtype=np.float64)), column] = np.nan

    def usable_identifier(value: object) -> str | None:
        if pd.isna(value):
            return None
        identifier = str(value).strip()
        return identifier if identifier else None

    frame["sample_id"] = frame["sample_id"].map(usable_identifier)
    frame["flow_type"] = frame["flow_type"].map(
        lambda value: str(value).strip().lower() if pd.notna(value) else None
    )
    frame = frame.loc[
        frame["sample_id"].notna() & frame["flow_type"].isin(FLOW_TYPES)
    ].copy()

    if frame.empty:
        raise ValueError("No rows remain after sample_id and flow_type validation.")
    return frame


def infer_nominal_spacing(frame: pd.DataFrame, coordinate: str) -> float:
    """Infer the regular base coordinate step from all distinct axis levels.

    The median of sorted adjacent global coordinate levels is used as the
    candidate grid step. A gap is accepted as a direct neighbor only when it
    matches this step within a tight floating-point tolerance.
    """
    numeric = pd.to_numeric(frame[coordinate], errors="coerce")
    values = np.asarray(numeric.dropna(), dtype=np.float64)
    values = values[np.isfinite(values)]
    values = np.sort(np.unique(values))
    if values.size < 2:
        raise ValueError(f"Cannot infer {coordinate} spacing from fewer than two usable levels.")
    differences = np.diff(values)
    if not np.isfinite(differences).all() or np.any(differences <= 0.0):
        raise ValueError(f"{coordinate} has invalid or non-increasing coordinate levels.")
    return float(np.median(differences))


def is_one_grid_step(distance: float, nominal_step: float) -> bool:
    """Return true only for a single nominal grid step, not a larger gap."""
    return bool(np.isclose(distance, nominal_step, rtol=1e-7, atol=1e-10))


def finite_difference_samples(
    frame: pd.DataFrame,
    flow_type: str,
    derivative: str,
    nominal_step: float,
) -> DifferenceSamples:
    """Build local derivative estimates within sample and coordinate lines.

    For a spatial derivative, grouping fixes ``sample_id``, time, and the other
    spatial coordinate. For a temporal derivative, grouping fixes
    ``sample_id``, x, and y. A central estimate is used when immediate valid
    neighbors exist on both sides. It estimates the derivative at the center
    observation. Otherwise, a first-order forward or backward endpoint estimate
    is used only with an immediately adjacent point one nominal step away.
    Forward and backward approximations may be less accurate than central
    differences. Larger gaps are skipped. Each estimate is paired with the
    stored derivative at its center; missing stored derivative values do not
    prevent neighboring velocity values from being used in the stencil.
    """
    field, differentiated_coordinate, fixed_coordinates = DERIVATIVE_SPECS[derivative]
    group_columns = ["sample_id", *fixed_coordinates]
    subset = frame.loc[frame["flow_type"] == flow_type]

    # Vectorized grouped shifts avoid a Python-level loop over thousands of
    # sparse sample/coordinate lines while preserving the same local stencil.
    line = subset.loc[:, [*group_columns, differentiated_coordinate, field, derivative]].copy()
    numeric_line_columns = (*fixed_coordinates, differentiated_coordinate, field, derivative)
    for column in numeric_line_columns:
        line[column] = pd.to_numeric(line[column], errors="coerce")
        line.loc[~np.isfinite(line[column].to_numpy(dtype=np.float64)), column] = np.nan

    # Fixed coordinates, the differentiated coordinate, and the velocity field
    # must be usable. Stored derivative values are intentionally not included
    # here, so missing values do not prevent finite differences at a point.
    line = line.dropna(
        subset=["sample_id", differentiated_coordinate, field, *fixed_coordinates]
    )
    line = line.sort_values(
        [*group_columns, differentiated_coordinate],
        kind="mergesort",
    )

    # Duplicate coordinates on one fixed-coordinate line are ambiguous; omit
    # those rows rather than choosing an arbitrary value or combining them.
    duplicate_coordinate = line.duplicated(
        [*group_columns, differentiated_coordinate],
        keep=False,
    )
    line = line.loc[~duplicate_coordinate].copy()
    if line.empty:
        return DifferenceSamples(
            estimates=np.empty(0, dtype=np.float64),
            stored=np.empty(0, dtype=np.float64),
            methods=(),
            spacings=np.empty(0, dtype=np.float64),
        )

    grouped = line.groupby(group_columns, sort=False, dropna=False)
    coordinate = line[differentiated_coordinate].to_numpy(dtype=np.float64)
    values = line[field].to_numpy(dtype=np.float64)
    stored = line[derivative].to_numpy(dtype=np.float64)
    previous_coordinate = grouped[differentiated_coordinate].shift(1).to_numpy(dtype=np.float64)
    next_coordinate = grouped[differentiated_coordinate].shift(-1).to_numpy(dtype=np.float64)
    previous_value = grouped[field].shift(1).to_numpy(dtype=np.float64)
    next_value = grouped[field].shift(-1).to_numpy(dtype=np.float64)

    previous_distance = coordinate - previous_coordinate
    next_distance = next_coordinate - coordinate
    previous_ok = (
        np.isfinite(previous_distance)
        & np.isfinite(previous_value)
        & np.isfinite(values)
        & np.isclose(previous_distance, nominal_step, rtol=1e-7, atol=1e-10)
    )
    next_ok = (
        np.isfinite(next_distance)
        & np.isfinite(next_value)
        & np.isfinite(values)
        & np.isclose(next_distance, nominal_step, rtol=1e-7, atol=1e-10)
    )

    # Prefer central differences when immediate one-step neighbors exist on
    # both sides. Otherwise use a one-sided difference only across one step.
    central = previous_ok & next_ok
    forward = ~central & next_ok
    backward = ~central & ~next_ok & previous_ok
    estimates = np.full(coordinate.shape, np.nan, dtype=np.float64)
    spacings = np.full(coordinate.shape, np.nan, dtype=np.float64)
    estimates[central] = (next_value[central] - previous_value[central]) / (
        next_coordinate[central] - previous_coordinate[central]
    )
    spacings[central] = next_coordinate[central] - previous_coordinate[central]
    estimates[forward] = (next_value[forward] - values[forward]) / next_distance[forward]
    spacings[forward] = next_distance[forward]
    estimates[backward] = (values[backward] - previous_value[backward]) / previous_distance[backward]
    spacings[backward] = previous_distance[backward]

    # The stored derivative is required only at the center point being compared.
    valid = np.isfinite(estimates) & np.isfinite(stored)
    method_values = np.where(central, "central", np.where(forward, "forward", "backward"))
    return DifferenceSamples(
        estimates=estimates[valid],
        stored=stored[valid],
        methods=tuple(method_values[valid].tolist()),
        spacings=spacings[valid],
    )


def correlation_or_none(estimates: np.ndarray, stored: np.ndarray) -> float | None:
    """Calculate Pearson correlation only with enough nonconstant pairs."""
    if estimates.size < 3 or np.std(estimates) == 0.0 or np.std(stored) == 0.0:
        return None
    correlation = float(np.corrcoef(estimates, stored)[0, 1])
    return correlation if np.isfinite(correlation) else None


def summarize(samples: DifferenceSamples) -> dict[str, float | int | None]:
    """Summarize overall, central, and one-sided paired comparisons."""
    count = int(samples.estimates.size)
    result: dict[str, float | int | None] = {
        "count": count,
        "mae": None,
        "rmse": None,
        "correlation": None,
        "central_count": 0,
        "central_mae": None,
        "central_rmse": None,
        "one_sided_count": 0,
        "one_sided_mae": None,
        "one_sided_rmse": None,
    }
    if count == 0:
        return result

    overall_errors = samples.stored - samples.estimates
    result["mae"] = float(np.mean(np.abs(overall_errors)))
    result["rmse"] = float(np.sqrt(np.mean(np.square(overall_errors))))
    result["correlation"] = correlation_or_none(samples.estimates, samples.stored)

    methods = np.asarray(samples.methods)
    central_mask = methods == "central"
    one_sided_mask = (methods == "forward") | (methods == "backward")

    central_errors = overall_errors[central_mask]
    if central_errors.size:
        result["central_count"] = int(central_errors.size)
        result["central_mae"] = float(np.mean(np.abs(central_errors)))
        result["central_rmse"] = float(np.sqrt(np.mean(np.square(central_errors))))

    one_sided_errors = overall_errors[one_sided_mask]
    if one_sided_errors.size:
        result["one_sided_count"] = int(one_sided_errors.size)
        result["one_sided_mae"] = float(np.mean(np.abs(one_sided_errors)))
        result["one_sided_rmse"] = float(np.sqrt(np.mean(np.square(one_sided_errors))))

    return result


def report_method_and_spacing(samples: DifferenceSamples, nominal_step: float) -> str:
    """Describe stencil types and their actual coordinate spans."""
    counts = {method: samples.methods.count(method) for method in ("central", "forward", "backward")}
    if samples.spacings.size:
        central_spacing = samples.spacings[np.asarray(samples.methods) == "central"]
        one_sided_spacing = samples.spacings[np.asarray(samples.methods) != "central"]
        central_span = (
            f"{central_spacing.min():.8g}..{central_spacing.max():.8g}"
            if central_spacing.size
            else "n/a"
        )
        one_sided_span = (
            f"{one_sided_spacing.min():.8g}..{one_sided_spacing.max():.8g}"
            if one_sided_spacing.size
            else "n/a"
        )
    else:
        central_span = one_sided_span = "n/a"
    return (
        f"nominal step={nominal_step:.8g}; central={counts['central']} "
        f"(stencil span {central_span}); forward={counts['forward']}, "
        f"backward={counts['backward']} (one-sided span {one_sided_span})"
    )


def main() -> int:
    """Run and print the derivative consistency diagnostic by flow type."""
    try:
        frame = load_dataset(DATA_PATH)
        spacings = {
            coordinate: infer_nominal_spacing(frame, coordinate)
            for coordinate in COORDINATES
        }
    except (FileNotFoundError, TypeError, ValueError) as error:
        print(f"ERROR: Stored-derivative diagnostic setup failed: {error}")
        return 1

    print("Stored derivative versus local finite-difference diagnostic")
    print(f"Dataset: {DATA_PATH}")
    print(
        "Method: comparisons stay within sample_id and matched coordinates; "
        "only immediate one-grid-step neighbors are used."
    )
    print(
        "Central differences estimate derivatives at the centre observation. "
        "Forward and backward differences are first-order endpoint approximations "
        "and may be less accurate than central differences."
    )
    print(
        "Finite differences are approximate and sensitive to noisy values, "
        "sparse observations, and gaps. No physical units are assumed."
    )
    print("No Navier-Stokes residuals are calculated.")
    print("\nGlobal coordinate step estimates:")
    for coordinate, step in spacings.items():
        print(f"  {coordinate}: {step:.10g}")

    all_finite = True
    for flow_type in FLOW_TYPES:
        flow_count = int((frame["flow_type"] == flow_type).sum())
        print(f"\n{flow_type.upper()} observations: {flow_count}")
        for derivative, (_field, coordinate, _fixed) in DERIVATIVE_SPECS.items():
            try:
                samples = finite_difference_samples(
                    frame,
                    flow_type,
                    derivative,
                    spacings[coordinate],
                )
                stats = summarize(samples)
            except (TypeError, ValueError, KeyError) as error:
                print(f"  {derivative}: unable to compare ({error})")
                all_finite = False
                continue

            print(f"  {derivative}:")
            print(f"    Valid paired comparisons: {stats['count']}")
            print(f"    Spacing/stencils: {report_method_and_spacing(samples, spacings[coordinate])}")
            if stats["count"] == 0:
                print("    Overall MAE / RMSE / correlation: unavailable")
                print("    Central MAE / RMSE: unavailable")
                print("    One-sided MAE / RMSE: unavailable")
                continue

            mae = float(stats["mae"])
            rmse = float(stats["rmse"])
            correlation = stats["correlation"]
            print(f"    Overall mean absolute error: {mae:.8g}")
            print(f"    Overall root mean squared error: {rmse:.8g}")
            if correlation is None:
                print("    Overall correlation: unavailable (fewer than 3 pairs or zero variance)")
            else:
                print(f"    Overall Pearson correlation: {correlation:.8g}")

            central_count = int(stats["central_count"])
            if central_count:
                central_mae = float(stats["central_mae"])
                central_rmse = float(stats["central_rmse"])
                print(f"    Central comparisons: {central_count}")
                print(f"      MAE: {central_mae:.8g}")
                print(f"      RMSE: {central_rmse:.8g}")
                all_finite = all_finite and np.isfinite([central_mae, central_rmse]).all()
            else:
                print("    Central MAE / RMSE: unavailable")

            one_sided_count = int(stats["one_sided_count"])
            if one_sided_count:
                one_sided_mae = float(stats["one_sided_mae"])
                one_sided_rmse = float(stats["one_sided_rmse"])
                print(f"    One-sided comparisons: {one_sided_count}")
                print(f"      MAE: {one_sided_mae:.8g}")
                print(f"      RMSE: {one_sided_rmse:.8g}")
                all_finite = all_finite and np.isfinite([one_sided_mae, one_sided_rmse]).all()
            else:
                print("    One-sided MAE / RMSE: unavailable")

            all_finite = all_finite and np.isfinite([mae, rmse]).all()
            if correlation is not None:
                all_finite = all_finite and np.isfinite(correlation)

    print("\nInterpretation limits:")
    print("  These comparisons do not establish which derivative source is correct.")
    print("  Poor agreement alone is not proof that stored derivatives are wrong.")
    print("  Finite differences are approximate and affected by sampling density and noise.")
    print("  Forward and backward differences are first-order endpoint approximations.")
    print("  Units, derivative provenance, and physical validity remain unverified.")
    return 0 if all_finite else 1


if __name__ == "__main__":
    raise SystemExit(main())
