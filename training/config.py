"""Configuration values for AeroTwin PINN training.

This dataclass centralizes the hyperparameters used by the future training
module. It validates values at construction time so invalid training settings
fail early and clearly.
"""

from dataclasses import dataclass
import math


@dataclass
class TrainingConfig:
    """Hyperparameters for a PINN training run.

    The default values provide the initial experimental configuration for
    AeroTwin. Physical loss weights control how strongly the continuity and
    Navier-Stokes residuals contribute to the combined training objective.

    Attributes
    ----------
    epochs : int
        Number of complete training passes. Must be a positive integer.
    batch_size : int
        Number of samples in each training batch. Must be a positive integer.
    learning_rate : float
        Optimizer learning rate. Must be finite and positive.
    lambda_continuity : float
        Weight for the continuity physics loss. Must be finite and non-negative.
    lambda_momentum : float
        Weight for the momentum physics loss. Must be finite and non-negative.
    validation_split : float
        Fraction of data reserved for validation. Must satisfy ``0 < split < 1``.
    patience : int
        Number of epochs without improvement before early stopping. Must be a
        positive integer.
    random_seed : int
        Random seed used for reproducible initialization and splitting.
        Must be an integer.
    flow_type : str or None
        Optional dataset filter. ``None`` retains both flow types, while
        ``"laminar"`` or ``"turbulent"`` selects one flow type only.
    """

    epochs: int = 1000
    batch_size: int = 128
    learning_rate: float = 0.001
    lambda_continuity: float = 1.0
    lambda_momentum: float = 1.0
    validation_split: float = 0.2
    patience: int = 50
    random_seed: int = 42
    flow_type: str | None = None

    @staticmethod
    def _validate_positive_int(name: str, value: int) -> None:
        """Validate that an integer configuration value is positive."""
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{name} must be an integer.")
        if value <= 0:
            raise ValueError(f"{name} must be positive.")

    @staticmethod
    def _validate_finite_number(name: str, value: float) -> float:
        """Validate that a numeric configuration value is finite."""
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{name} must be a real number.")

        numeric_value = float(value)
        if not math.isfinite(numeric_value):
            raise ValueError(f"{name} must be finite.")
        return numeric_value

    def __post_init__(self) -> None:
        """Validate every field after dataclass construction."""
        self._validate_positive_int("epochs", self.epochs)
        self._validate_positive_int("batch_size", self.batch_size)
        self._validate_positive_int("patience", self.patience)

        learning_rate = self._validate_finite_number(
            "learning_rate", self.learning_rate
        )
        if learning_rate <= 0.0:
            raise ValueError("learning_rate must be positive.")

        lambda_continuity = self._validate_finite_number(
            "lambda_continuity", self.lambda_continuity
        )
        if lambda_continuity < 0.0:
            raise ValueError("lambda_continuity must be non-negative.")

        lambda_momentum = self._validate_finite_number(
            "lambda_momentum", self.lambda_momentum
        )
        if lambda_momentum < 0.0:
            raise ValueError("lambda_momentum must be non-negative.")

        validation_split = self._validate_finite_number(
            "validation_split", self.validation_split
        )
        if not 0.0 < validation_split < 1.0:
            raise ValueError("validation_split must be greater than 0 and less than 1.")

        if isinstance(self.random_seed, bool) or not isinstance(
            self.random_seed, int
        ):
            raise TypeError("random_seed must be an integer.")

        if self.flow_type is not None:
            if not isinstance(self.flow_type, str):
                raise TypeError("flow_type must be a string or None.")
            if self.flow_type not in ("laminar", "turbulent"):
                raise ValueError(
                    "flow_type must be None, 'laminar', or 'turbulent'."
                )
