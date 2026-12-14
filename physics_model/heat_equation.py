import torch 


def heat_equation_residual(model, coordinates, alpha):
    """
    Calculate how well a neural network satisfies
    the 3D heat equation.

    coordinates contains:
    x = position along the x-axis
    y = position along the y-axis
    z = position along the z-axis
    t = time
    """

    if coordinates.ndim == 1:
        if coordinates.shape[0] != 4:
            raise ValueError("coordinates must contain x, y, z, and t")
        coordinates = coordinates.unsqueeze(0)
    elif coordinates.ndim != 2 or coordinates.shape[1] != 4:
        raise ValueError("coordinates must have shape (N, 4) or (4,)")

    # Allow PyTorch to calculate derivatives
    coordinates = coordinates.clone().detach().requires_grad_(True)

    # Ask the neural network to predict temperature
    temperature = model(coordinates)

    if not torch.is_tensor(temperature):
        raise TypeError("model must return a PyTorch tensor")

    temperature = temperature.reshape(-1, 1)

    # Calculate first derivatives
    first_derivatives = torch.autograd.grad(
        temperature,
        coordinates,
        grad_outputs=torch.ones_like(temperature),
        create_graph=True
    )[0]

    # Extract first derivatives
    T_x = first_derivatives[:, 0:1]
    T_y = first_derivatives[:, 1:2]
    T_z = first_derivatives[:, 2:3]
    T_t = first_derivatives[:, 3:4]

    # Calculate second derivatives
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

    # Calculate the physics residual
    residual = T_t - alpha * (T_xx + T_yy + T_zz)

    return residual