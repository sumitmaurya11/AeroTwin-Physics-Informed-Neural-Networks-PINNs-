"""Two-dimensional incompressible Navier-Stokes momentum residuals.

The equations implemented here are candidate physics constraints for the
AeroTwin fluid-flow PINN:

    f_u = du/dt + u du/dx + v du/dy
          + (1/rho) dp/dx
          - nu (d2u/dx2 + d2u/dy2)

    f_v = dv/dt + u dv/dx + v dv/dy
          + (1/rho) dp/dy
          - nu (d2v/dx2 + d2v/dy2)

Each residual should approach zero for a physically consistent solution.
The air values used by the default configuration are provisional experimental
assumptions, not verified properties or units of the dataset.
"""

import math
from dataclasses import dataclass

import torch
from torch import Tensor

try:
    from .autodiff_demo import (
        FirstDerivatives,
        SecondSpatialDerivatives,
        calculate_first_derivatives,
        calculate_second_spatial_derivatives,
        validate_model_inputs,
        validate_predictions,
    )
except ImportError:
    # Support running this module directly from the project directory.
    from autodiff_demo import (
        FirstDerivatives,
        SecondSpatialDerivatives,
        calculate_first_derivatives,
        calculate_second_spatial_derivatives,
        validate_model_inputs,
        validate_predictions,
    )


@dataclass(frozen=True)
class FluidProperties:
    """Fluid properties used by the momentum residual equations.

    Parameters
    ----------
    density : float
        Density ``rho`` in kg/m^3. The default 1.225 is provisional.
    dynamic_viscosity : float
        Dynamic viscosity ``mu`` in Pa.s. The default 1.789e-5 is provisional.
    kinematic_viscosity : float or None
        Kinematic viscosity ``nu`` in m^2/s. If omitted, it is calculated as
        ``mu / rho``. It may be supplied explicitly instead.

    Notes
    -----
    These values correspond to a proposed standard-air prototype only. They
    must not be interpreted as verified properties of the AeroTwin dataset.
    """

    density: float = 1.225
    dynamic_viscosity: float = 1.789e-5
    kinematic_viscosity: float | None = None

    def __post_init__(self) -> None:
        numeric_values = {
            "density": self.density,
            "dynamic_viscosity": self.dynamic_viscosity,
        }

        if self.kinematic_viscosity is not None:
            numeric_values["kinematic_viscosity"] = self.kinematic_viscosity

        for name, value in numeric_values.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be a real number.")
            if not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite.")
            if float(value) <= 0.0:
                raise ValueError(f"{name} must be positive.")

        if self.kinematic_viscosity is None:
            resolved_kinematic_viscosity = (
                float(self.dynamic_viscosity) / float(self.density)
            )
            object.__setattr__(
                self,
                "kinematic_viscosity",
                resolved_kinematic_viscosity,
            )

    @property
    def rho(self) -> float:
        """Density alias used in the momentum equations."""
        return float(self.density)

    @property
    def mu(self) -> float:
        """Dynamic-viscosity alias used for the fluid configuration."""
        return float(self.dynamic_viscosity)

    @property
    def nu(self) -> float:
        """Resolved kinematic viscosity ``mu / rho`` or the explicit value."""
        if self.kinematic_viscosity is None:
            raise RuntimeError("Kinematic viscosity was not resolved.")
        return float(self.kinematic_viscosity)


def validate_momentum_inputs(predictions: Tensor, inputs: Tensor) -> None:
    """Validate coordinate and prediction tensors for momentum residuals.

    Coordinates must be shaped ``[N, 3]`` as ``(t, x, y)`` and predictions
    must be shaped ``[N, 3]`` as ``(u, v, p)``. Coordinates must enable
    gradient tracking because derivatives are calculated with autograd.
    """
    validate_model_inputs(inputs)

    if predictions.ndim != 2:
        raise ValueError(
            f"Expected predictions shaped [N, 3], but received "
            f"{tuple(predictions.shape)}."
        )

    validate_predictions(predictions, inputs.shape[0])


def calculate_momentum_residuals(
    predictions: Tensor,
    inputs: Tensor,
    fluid_properties: FluidProperties | None = None,
    rho: float | None = None,
    mu: float | None = None,
    nu: float | None = None,
    density: float | None = None,
    dynamic_viscosity: float | None = None,
    kinematic_viscosity: float | None = None,
) -> tuple[Tensor, Tensor]:
    """Calculate horizontal and vertical incompressible momentum residuals.

    Parameters
    ----------
    predictions : torch.Tensor
        PINN predictions shaped ``[N, 3]`` with columns ``(u, v, p)``.
    inputs : torch.Tensor
        Differentiable coordinates shaped ``[N, 3]`` with columns ``(t, x, y)``.
    fluid_properties : FluidProperties or None
        Density and viscosity configuration. When omitted, provisional
        standard-air defaults are used.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        Horizontal residual ``f_u`` and vertical residual ``f_v``, each with
        shape ``[N, 1]``.

    Notes
    -----
    All derivatives are obtained from ``models.autodiff_demo``. The returned
    tensors remain differentiable and can be used directly in a future MSE
    physics loss; no prediction or derivative tensor is detached.
    """
    validate_momentum_inputs(predictions, inputs)

    # Also allow a numeric third positional argument as rho for convenient use.
    if fluid_properties is not None and not isinstance(fluid_properties, FluidProperties):
        if isinstance(fluid_properties, (int, float)) and not isinstance(
            fluid_properties, bool
        ):
            if rho is None:
                rho = float(fluid_properties)
            fluid_properties = None
        else:
            raise TypeError(
                "fluid_properties must be a FluidProperties instance or numeric rho."
            )

    if fluid_properties is None:
        effective_density = rho if rho is not None else density
        effective_dynamic_viscosity = mu if mu is not None else dynamic_viscosity
        effective_kinematic_viscosity = nu if nu is not None else kinematic_viscosity

        fluid_properties = FluidProperties(
            density=(effective_density if effective_density is not None else 1.225),
            dynamic_viscosity=(
                effective_dynamic_viscosity
                if effective_dynamic_viscosity is not None
                else 1.789e-5
            ),
            kinematic_viscosity=effective_kinematic_viscosity,
        )
    else:
        effective_density = rho if rho is not None else density
        effective_dynamic_viscosity = mu if mu is not None else dynamic_viscosity
        effective_kinematic_viscosity = nu if nu is not None else kinematic_viscosity

        if effective_density is not None or effective_dynamic_viscosity is not None:
            fluid_properties = FluidProperties(
                density=(
                    effective_density
                    if effective_density is not None
                    else fluid_properties.density
                ),
                dynamic_viscosity=(
                    effective_dynamic_viscosity
                    if effective_dynamic_viscosity is not None
                    else fluid_properties.dynamic_viscosity
                ),
                kinematic_viscosity=(
                    effective_kinematic_viscosity
                    if effective_kinematic_viscosity is not None
                    else fluid_properties.kinematic_viscosity
                ),
            )
        elif effective_kinematic_viscosity is not None:
            fluid_properties = FluidProperties(
                density=fluid_properties.density,
                dynamic_viscosity=fluid_properties.dynamic_viscosity,
                kinematic_viscosity=effective_kinematic_viscosity,
            )

    first: FirstDerivatives = calculate_first_derivatives(predictions, inputs)
    second: SecondSpatialDerivatives = calculate_second_spatial_derivatives(
        first,
        inputs,
    )

    u = predictions[:, 0:1]
    v = predictions[:, 1:2]
    p = predictions[:, 2:3]

    rho = fluid_properties.rho
    nu = fluid_properties.nu

    horizontal_residual = (
        first.du_dt
        + u * first.du_dx
        + v * first.du_dy
        + (1.0 / rho) * first.dp_dx
        - nu * (second.d2u_dx2 + second.d2u_dy2)
    )

    vertical_residual = (
        first.dv_dt
        + u * first.dv_dx
        + v * first.dv_dy
        + (1.0 / rho) * first.dp_dy
        - nu * (second.d2v_dx2 + second.d2v_dy2)
    )

    expected_shape = (inputs.shape[0], 1)
    for name, residual in (
        ("Horizontal momentum", horizontal_residual),
        ("Vertical momentum", vertical_residual),
    ):
        if residual.shape != expected_shape:
            raise RuntimeError(
                f"Expected {name} residual shaped {expected_shape}, but "
                f"received {tuple(residual.shape)}."
            )
        if not torch.isfinite(residual).all():
            raise RuntimeError(f"{name} residual contains non-finite values.")

    return horizontal_residual, vertical_residual


# Descriptive aliases for use in future physics-loss modules.
momentum_residuals = calculate_momentum_residuals
