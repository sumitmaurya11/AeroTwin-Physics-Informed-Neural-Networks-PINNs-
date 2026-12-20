# AeroTwin — Prepared CFD Datasets

## Overview

This directory contains preprocessed computational fluid dynamics data prepared for baseline neural network and Physics-Informed Neural Network (PINN) experiments.

## Data Preprocessing

- Missing value inspection
- Duplicate removal
- Exploratory data analysis
- Physics consistency analysis
- Physics-based feature engineering
- Training, validation and testing splits
- Standardization using training statistics only

## Prepared Datasets

| File | Purpose |
|---|---|
| laminar_train.csv | Laminar model training |
| laminar_val.csv | Laminar model validation |
| laminar_test.csv | Laminar model evaluation |
| turbulent_train.csv | Turbulent model training |
| turbulent_val.csv | Turbulent model validation |
| turbulent_test.csv | Turbulent model evaluation |
| scaler_config.json | Input and target scaling parameters |
| dataset_summary.csv | Dataset dimensions |
| preprocessing_summary.json | Preprocessing configuration |

## Model Inputs

- x_scaled
- y_scaled
- t_scaled

## Model Targets

- u_scaled
- v_scaled
- p_scaled

## Normalization

StandardScaler was fitted separately for laminar and turbulent training datasets. Validation and testing datasets were transformed using the corresponding training statistics.

Original numerical values are preserved alongside standardized columns.

## Physics Considerations

Physical derivatives calculated using standardized variables must be converted back to the original numerical scale using the chain rule.

Engineered features derived from velocity, pressure or their derivatives must not be used as direct model inputs.

## Dataset Splitting

- Target training ratio: 70%
- Target validation ratio: 15%
- Target testing ratio: 15%
- Random state: 42

The splitting methodology remains provisional until the meaning of sample_id and simulation independence are verified.

## Limitations

- Original physical units are not verified.
- Density and viscosity are not confirmed.
- Boundary and initial conditions are not documented in the information currently available.
- The derivative generation methodology is unknown.
- Turbulent flow exhibits considerably larger continuity residuals than laminar flow.
- The instantaneous or time-averaged nature of turbulent observations remains unconfirmed.

## Dataset Source

https://www.kaggle.com/datasets/allanwandia/computational-fluid-dynamics

## Prepared By

Sumit Maurya

AeroTwin — Physics-Informed Neural Networks
