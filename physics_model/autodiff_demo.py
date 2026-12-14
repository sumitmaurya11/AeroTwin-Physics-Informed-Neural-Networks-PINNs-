import torch

# Step 1: Create one coordinate point
coordinates = torch.tensor(
    [[1.0, 2.0, 3.0, 0.5]],
    requires_grad=True
)

# Step 2: Separate the four coordinates
x = coordinates[:, 0:1]
y = coordinates[:, 1:2]
z = coordinates[:, 2:3]
t = coordinates[:, 3:4]

# Step 3: Define our practice temperature function
temperature = x**2 + 2*y**2 + 3*z**2 + 4*t

# Step 4: Calculate the first derivatives
first_derivatives = torch.autograd.grad(
    temperature,
    coordinates,
    grad_outputs=torch.ones_like(temperature),
    create_graph=True
)[0]

# Extract the time derivative
T_t = first_derivatives[:, 3:4]

# Extract the spatial first derivatives
T_x = first_derivatives[:, 0:1]
T_y = first_derivatives[:, 1:2]
T_z = first_derivatives[:, 2:3]

# Step 5: Calculate the second derivatives
T_xx = torch.autograd.grad(
    T_x, coordinates,
    grad_outputs=torch.ones_like(T_x),
    create_graph=True
)[0][:, 0:1]

T_yy = torch.autograd.grad(
    T_y, coordinates,
    grad_outputs=torch.ones_like(T_y),
    create_graph=True
)[0][:, 1:2]

T_zz = torch.autograd.grad(
    T_z, coordinates,
    grad_outputs=torch.ones_like(T_z),
    create_graph=True
)[0][:, 2:3]

# Step 6: Display the results
print("Temperature:", temperature.item())
print("T_t:", T_t.item())
print("T_xx:", T_xx.item())
print("T_yy:", T_yy.item())
print("T_zz:", T_zz.item())