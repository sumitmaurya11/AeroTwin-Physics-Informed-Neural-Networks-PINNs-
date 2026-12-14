
# Import PyTorch
import torch
import torch.nn as nn

# Create our Physics-Informed Neural Network
class PINN(nn.Module):

    # Initialize the neural network
    def __init__(self):
        super(PINN, self).__init__()

        # Define the layers of our neural network
        self.network = nn.Sequential(

            # Input layer: 4 inputs
            nn.Linear(4, 64),
            nn.Tanh(),

            # First hidden layer
            nn.Linear(64, 64),
            nn.Tanh(),

            # Second hidden layer
            nn.Linear(64, 64),
            nn.Tanh(),

            # Third hidden layer
            nn.Linear(64, 64),
            nn.Tanh(),

            # Output layer: 1 temperature prediction
            nn.Linear(64, 1)
        )

    # Define how information passes through the network
    def forward(self, coordinates):

        temperature = self.network(coordinates)

        return temperature

# Create our neural network
model = PINN()

# Display the network architecture
print("AeroTwin PINN Architecture:")
print(model)

# Create three sample coordinate points
coordinates = torch.tensor([
    [0.2, 0.4, 0.1, 5.0],
    [0.3, 0.5, 0.2, 6.0],
    [0.4, 0.6, 0.3, 7.0]
], dtype=torch.float32)

# Pass the coordinates through the network
predicted_temperature = model(coordinates)

# Display the predicted temperatures
print("\nPredicted temperatures:")
print(predicted_temperature)

# Display the output dimensions
print("\nOutput shape:")
print(predicted_temperature.shape)