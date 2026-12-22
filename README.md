# AeroTwin-Physics-Informed-Neural-Networks-PINNs-
AeroTwin: Physics-Informed Neural Networks

link of dataset: https://www.kaggle.com/datasets/allanwandia/computational-fluid-dynamics

## Physics Assumptions and Limitations

### Dataset

The project uses `data/Flow_Cleaned.csv`, containing 9,870 observations with
coordinates and flow variables `t`, `x`, `y`, `u`, `v`, and `p`. The dataset
includes both laminar and turbulent observations.

### Experimental fluid properties

Current experiments use the following standard-air values:

| Property | Experimental value |
| --- | ---: |
| Density | 1.225 kg/m³ |
| Dynamic viscosity | 1.789e-5 Pa·s |
| Kinematic viscosity | 1.4604e-5 m²/s |

These are experimental standard-air assumptions, not verified properties of
the original dataset. Fluid properties should remain configurable.

### Experimental unit assumptions

For experiments, the project assumes `x` and `y` are in metres, `t` is in
seconds, `u` and `v` are in metres per second, and `p` is in Pascals. The
original dataset documentation does not currently confirm these units; these
assumptions are not established facts.

### Physics limitations

The project investigates the incompressible Newtonian Navier–Stokes equations
and the continuity equation. The pressure reference and scaling are unknown.
The reliability and physical meaning of stored derivative columns have not
been established. Turbulent observations may require additional turbulence
modelling. The physical validity of the equations and assumptions must be
investigated before claiming physically accurate predictions.

Physics derivatives are calculated using PyTorch automatic differentiation,
not assumed from stored derivative columns. Experimental assumptions should
be clearly identified in reports and results.
