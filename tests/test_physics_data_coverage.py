"""Assess local finite-difference coverage for PINN physics derivatives.

Run from the project root with::

    python -m tests.test_physics_data_coverage

This is a derivative-availability and stencil-coverage diagnostic only.
It does not calculate Navier-Stokes residuals or modify the dataset.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "Flow_cleaned.csv"
FLOW_TYPES = ("laminar", "turbulent")
COORDINATES = ("t", "x", "y")
REQUIRED_COLUMNS = (
    "t",
    "x",
    "y",
    "u",
    "v",
    "p",
    "sample_id",
    "flow_type",
)


@dataclass(frozen=True)
class FirstStencilCoverage:
    """Available center positions for one first-order derivative."""

    central: frozenset[int]
    forward: frozenset[int]
    backward: frozenset[int]

    @property
    def all_positions(self) -> frozenset[int]:
        return self.central | self.forward | self.backward


@dataclass(frozen=True)
class SecondStencilCoverage:
    """Available center positions for one second-order derivative."""

    positions: frozenset[int]


def load_dataset(csv_path: Path) -> pd.DataFrame:
    """Load the dataset and validate required columns and core row values."""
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
        raise ValueError("Cleaned dataset contains no observations.")

    frame = frame.copy()
    for column in (*COORDINATES, "u", "v", "p"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
        finite = np.isfinite(frame[column].to_numpy(dtype=np.float64))
        frame.loc[~finite, column] = np.nan

    def usable_identifier(value: object) -> str | None:
        if pd.isna(value):
            return None
        identifier = str(value).strip()
        return identifier if identifier else None

    frame["sample_id"] = frame["sample_id"].map(usable_identifier)
    frame["flow_type"] = frame["flow_type"].map(
        lambda value: str(value).strip().lower() if pd.notna(value) else None
    )
    return frame


def infer_nominal_spacing(frame: pd.DataFrame, coordinate: str) -> float:
    """Infer a coordinate spacing from sorted distinct global levels."""
    values = pd.to_numeric(frame[coordinate], errors="coerce").dropna()
    values = np.sort(np.unique(values.to_numpy(dtype=np.float64)))
    values = values[np.isfinite(values)]

    if values.size < 2:
        raise ValueError(
            f"Cannot infer {coordinate} spacing from fewer than two usable levels."
        )

    differences = np.diff(values)
    if not np.isfinite(differences).all() or np.any(differences <= 0.0):
        raise ValueError(
            f"{coordinate} has invalid or non-increasing coordinate levels."
        )

    nominal_step = float(np.median(differences))
    if nominal_step <= 0.0 or not np.isfinite(nominal_step):
        raise ValueError(f"Cannot use invalid {coordinate} nominal spacing.")
    return nominal_step


def is_one_nominal_step(distance: float, nominal_step: float) -> bool:
    """Return whether a coordinate distance is one nominal grid step."""
    return bool(
        np.isfinite(distance)
        and np.isclose(distance, nominal_step, rtol=1e-7, atol=1e-10)
    )


def first_order_coverage(
    frame: pd.DataFrame,
    flow_type: str,
    field: str,
    coordinate: str,
    fixed_coordinates: tuple[str, ...],
    nominal_step: float,
) -> FirstStencilCoverage:
    """Find central, forward, and backward first-order stencil centers.

    Spatial stencils group by sample_id, time, and the other spatial
    coordinate. Temporal stencils group by sample_id, x, and y. Lines are
    sorted by the differentiated coordinate and duplicate coordinates are
    omitted. Only exact one-nominal-step neighbors are accepted.
    """
    group_columns = ["sample_id", *fixed_coordinates]
    subset = frame.loc[frame["flow_type"] == flow_type]

    line = subset.loc[
        :,
        [*group_columns, coordinate, field],
    ].copy()

    for column in (*group_columns[1:], coordinate, field):
        line[column] = pd.to_numeric(line[column], errors="coerce")
        finite = np.isfinite(line[column].to_numpy(dtype=np.float64))
        line.loc[~finite, column] = np.nan

    line = line.dropna(subset=["sample_id", coordinate, field, *fixed_coordinates])
    line = line.sort_values([*group_columns, coordinate], kind="mergesort")

    duplicate_coordinate = line.duplicated(
        [*group_columns, coordinate],
        keep=False,
    )
    line = line.loc[~duplicate_coordinate].copy()
    if line.empty:
        return FirstStencilCoverage(frozenset(), frozenset(), frozenset())

    grouped = line.groupby(group_columns, sort=False, dropna=False)
    coordinate_values = line[coordinate].to_numpy(dtype=np.float64)
    field_values = line[field].to_numpy(dtype=np.float64)

    previous_coordinate = grouped[coordinate].shift(1).to_numpy(dtype=np.float64)
    next_coordinate = grouped[coordinate].shift(-1).to_numpy(dtype=np.float64)
    previous_field = grouped[field].shift(1).to_numpy(dtype=np.float64)
    next_field = grouped[field].shift(-1).to_numpy(dtype=np.float64)

    previous_distance = coordinate_values - previous_coordinate
    next_distance = next_coordinate - coordinate_values

    previous_ok = (
        np.isfinite(previous_field)
        & np.isfinite(field_values)
        & np.fromiter(
            (
                is_one_nominal_step(float(distance), nominal_step)
                for distance in previous_distance
            ),
            dtype=bool,
            count=previous_distance.size,
        )
    )
    next_ok = (
        np.isfinite(next_field)
        & np.isfinite(field_values)
        & np.fromiter(
            (
                is_one_nominal_step(float(distance), nominal_step)
                for distance in next_distance
            ),
            dtype=bool,
            count=next_distance.size,
        )
    )

    central = previous_ok & next_ok
    forward = (~central) & next_ok
    backward = (~central) & (~next_ok) & previous_ok

    central_positions = frozenset(line.index[central].astype(int).tolist())
    forward_positions = frozenset(line.index[forward].astype(int).tolist())
    backward_positions = frozenset(line.index[backward].astype(int).tolist())
    return FirstStencilCoverage(
        central=central_positions,
        forward=forward_positions,
        backward=backward_positions,
    )


def second_order_coverage(
    frame: pd.DataFrame,
    flow_type: str,
    field: str,
    coordinate: str,
    fixed_coordinates: tuple[str, ...],
    nominal_step: float,
) -> SecondStencilCoverage:
    """Find centers with two genuinely consecutive one-step spatial neighbors."""
    group_columns = ["sample_id", *fixed_coordinates]
    subset = frame.loc[frame["flow_type"] == flow_type]

    line = subset.loc[
        :,
        [*group_columns, coordinate, field],
    ].copy()

    for column in (*group_columns[1:], coordinate, field):
        line[column] = pd.to_numeric(line[column], errors="coerce")
        finite = np.isfinite(line[column].to_numpy(dtype=np.float64))
        line.loc[~finite, column] = np.nan

    line = line.dropna(subset=["sample_id", coordinate, field, *fixed_coordinates])
    line = line.sort_values([*group_columns, coordinate], kind="mergesort")

    duplicate_coordinate = line.duplicated(
        [*group_columns, coordinate],
        keep=False,
    )
    line = line.loc[~duplicate_coordinate].copy()
    if line.empty:
        return SecondStencilCoverage(frozenset())

    grouped = line.groupby(group_columns, sort=False, dropna=False)
    coordinate_values = line[coordinate].to_numpy(dtype=np.float64)
    field_values = line[field].to_numpy(dtype=np.float64)

    previous_coordinate = grouped[coordinate].shift(1).to_numpy(dtype=np.float64)
    next_coordinate = grouped[coordinate].shift(-1).to_numpy(dtype=np.float64)
    previous_field = grouped[field].shift(1).to_numpy(dtype=np.float64)
    next_field = grouped[field].shift(-1).to_numpy(dtype=np.float64)

    previous_distance = coordinate_values - previous_coordinate
    next_distance = next_coordinate - coordinate_values

    previous_ok = (
        np.isfinite(previous_field)
        & np.isfinite(field_values)
        & np.fromiter(
            (
                is_one_nominal_step(float(distance), nominal_step)
                for distance in previous_distance
            ),
            dtype=bool,
            count=previous_distance.size,
        )
    )
    next_ok = (
        np.isfinite(next_field)
        & np.isfinite(field_values)
        & np.fromiter(
            (
                is_one_nominal_step(float(distance), nominal_step)
                for distance in next_distance
            ),
            dtype=bool,
            count=next_distance.size,
        )
    )

    positions = frozenset(
        line.index[previous_ok & next_ok].astype(int).tolist()
    )
    return SecondStencilCoverage(positions=positions)


def percentage(count: int, total: int) -> str:
    """Format a count percentage safely when the denominator is zero."""
    if total <= 0:
        return "n/a"
    return f"{100.0 * count / total:.2f}%"


def main() -> int:
    """Run the derivative coverage diagnostic and return a process status."""
    try:
        frame = load_dataset(DATA_PATH)
        spacings = {
            coordinate: infer_nominal_spacing(frame, coordinate)
            for coordinate in COORDINATES
        }
    except (FileNotFoundError, TypeError, ValueError) as error:
        print(f"ERROR: Physics-data coverage setup failed: {error}")
        return 1

    print("Physics derivative stencil-coverage diagnostic")
    print(f"Dataset: {DATA_PATH}")
    print(
        "Coverage uses observed u, v, and p fields. Stored derivative columns "
        "are not used."
    )
    print("No Navier-Stokes residuals are calculated.")
    print("\nNominal global grid spacing:")
    for coordinate in COORDINATES:
        print(f"  {coordinate}: {spacings[coordinate]:.10g}")

    for flow_type in FLOW_TYPES:
        raw_flow_mask = frame["flow_type"] == flow_type
        original_count = int(raw_flow_mask.sum())

        usable_flow_mask = (
            raw_flow_mask
            & frame["sample_id"].notna()
            & frame[[*COORDINATES, "u", "v", "p"]].notna().all(axis=1)
        )

        print(f"\n{flow_type.upper()}")
        print(f"  Original observations: {original_count}")
        print(
            f"  Usable, complete-row observations for field-based stencils: "
            f"{int(usable_flow_mask.sum())}"
        )

        first_specs = {
            "du/dx": ("u", "x", ("t", "y")),
            "du/dy": ("u", "y", ("t", "x")),
            "du/dt": ("u", "t", ("x", "y")),
            "dp/dx": ("p", "x", ("t", "y")),
            "dp/dy": ("p", "y", ("t", "x")),
            "dv/dx": ("v", "x", ("t", "y")),
            "dv/dy": ("v", "y", ("t", "x")),
            "dv/dt": ("v", "t", ("x", "y")),
        }

        first_coverage: dict[str, FirstStencilCoverage] = {}
        central_total = 0
        one_sided_total = 0

        print("  Individual first-order derivative coverage:")
        for derivative, (field, coordinate, fixed) in first_specs.items():
            coverage = first_order_coverage(
                frame,
                flow_type,
                field,
                coordinate,
                fixed,
                spacings[coordinate],
            )
            first_coverage[derivative] = coverage
            count = len(coverage.all_positions)
            central_count = len(coverage.central)
            one_sided_count = len(coverage.forward | coverage.backward)
            central_total += central_count
            one_sided_total += one_sided_count

            print(
                f"    {derivative}: {count}/{original_count} "
                f"({percentage(count, original_count)}); "
                f"central={central_count}, "
                f"one-sided={one_sided_count}"
            )

        second_specs = {
            "d2u/dx2": ("u", "x", ("t", "y")),
            "d2u/dy2": ("u", "y", ("t", "x")),
            "d2v/dx2": ("v", "x", ("t", "y")),
            "d2v/dy2": ("v", "y", ("t", "x")),
        }

        second_coverage: dict[str, SecondStencilCoverage] = {}

        print("  Individual second-order derivative coverage:")
        for derivative, (field, coordinate, fixed) in second_specs.items():
            coverage = second_order_coverage(
                frame,
                flow_type,
                field,
                coordinate,
                fixed,
                spacings[coordinate],
            )
            second_coverage[derivative] = coverage
            count = len(coverage.positions)
            print(
                f"    {derivative}: {count}/{original_count} "
                f"({percentage(count, original_count)})"
            )

        any_first = frozenset().union(
            *(coverage.all_positions for coverage in first_coverage.values())
        )
        any_second = frozenset().union(
            *(coverage.positions for coverage in second_coverage.values())
        )

        print("  Aggregate first-order stencil coverage:")
        print(
            f"    Observations with at least one first-order stencil: "
            f"{len(any_first)}/{original_count} "
            f"({percentage(len(any_first), original_count)})"
        )
        print(
            f"    Central first-order stencil estimates across derivatives: "
            f"{central_total}"
        )
        print(
            f"    One-sided first-order stencil estimates across derivatives: "
            f"{one_sided_total}"
        )

        print("  Aggregate second-order stencil coverage:")
        print(
            f"    Observations with at least one second-order stencil: "
            f"{len(any_second)}/{original_count} "
            f"({percentage(len(any_second), original_count)})"
        )

        continuity_positions = (
            first_coverage["du/dx"].all_positions
            & first_coverage["dv/dy"].all_positions
        )

        x_momentum_positions = (
            first_coverage["du/dt"].all_positions
            & first_coverage["du/dx"].all_positions
            & first_coverage["du/dy"].all_positions
            & first_coverage["dp/dx"].all_positions
            & second_coverage["d2u/dx2"].positions
            & second_coverage["d2u/dy2"].positions
        )

        y_momentum_positions = (
            first_coverage["dv/dt"].all_positions
            & first_coverage["dv/dx"].all_positions
            & first_coverage["dv/dy"].all_positions
            & first_coverage["dp/dy"].all_positions
            & second_coverage["d2v/dx2"].positions
            & second_coverage["d2v/dy2"].positions
        )

        print("  Complete-equation coverage:")
        print(
            f"    Continuity: {len(continuity_positions)}/{original_count} "
            f"({percentage(len(continuity_positions), original_count)})"
        )
        print(
            f"    X-momentum: {len(x_momentum_positions)}/{original_count} "
            f"({percentage(len(x_momentum_positions), original_count)})"
        )
        print(
            f"    Y-momentum: {len(y_momentum_positions)}/{original_count} "
            f"({percentage(len(y_momentum_positions), original_count)})"
        )

    print("\nInterpretation:")
    print(
        "  Individual derivative coverage means the field and neighbor pattern "
        "exist at that observation. It does not imply that all derivative terms "
        "for a complete equation exist at the same observation."
    )
    print(
        "  Sparse sampling can leave gaps, and central stencils require neighbors "
        "on both sides. First-order one-sided stencils are endpoint approximations."
    )
    print(
        "  Numerical second derivatives amplify measurement noise and may be "
        "unreliable near sparse regions or poorly resolved local features."
    )
    print(
        "  Physical units, density, viscosity, pressure scaling, and the pressure "
        "reference remain unverified; this script does not calculate residuals."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
