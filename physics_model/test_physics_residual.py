# Import PyTorch
import torch

# Import our PINN architecture
from pinn_architecture import PINN

# Import our heat equation function
from heat_equation import heat_equation_residual


# 1. Create our neural network
model = PINN()


# 2. Create sample coordinate points
# Each row represents (x, y, z, t)

coordinates = torch.tensor([
    [0.2, 0.4, 0.1, 5.0],
    [0.3, 0.5, 0.2, 6.0],
    [0.4, 0.6, 0.3, 7.0]
], dtype=torch.float32)


# 3. Set a sample thermal diffusivity
# This is only a demonstration value, not a measured
# property of our turbine blade.

alpha = 0.01


# 4. Calculate the physics residual
residual = heat_equation_residual(
    model,
    coordinates,
    alpha
)


# 5. Display the results
print("\nAeroTwin Physics Residual Test")

print("\nPhysics residuals:")
print(residual)


# 6. Calculate the physics loss
physics_loss = torch.mean(residual ** 2)

print("\nPhysics loss:")
print(physics_loss.item())