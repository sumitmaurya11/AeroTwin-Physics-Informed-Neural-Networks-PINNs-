"""Baseline multilayer perceptron for AeroTwin fluid-flow prediction.

The network maps:

    (t, x, y) -> (u, v, p)

This module contains the network architecture only. Training, optimization,
and data loading are handled elsewhere in the project.

The same architecture convention can later be reused by the PINN, with the
physics constraints added through a separate training loss.
"""

from collections.abc import Sequence

import torch
from torch import Tensor, nn


class BaselineMLP(nn.Module):
    """A configurable fully connected neural network.

    Parameters
    ----------
    hidden_sizes : sequence of int, optional
        Number of neurons in each hidden layer. The default is four layers
        with 128 neurons each.
    input_features : int, optional
        Number of input features. AeroTwin uses 3: t, x, and y.
    output_features : int, optional
        Number of output features. AeroTwin uses 3: u, v, and p.
    hidden_activation : str, optional
        Activation used between hidden layers: ``"tanh"``, ``"relu"``, or
        ``"silu"``. Tanh is the default for PINN-style experiments.

    Notes
    -----
    The output layer is linear. This is appropriate for unbounded regression
    targets such as velocity and pressure. A physical output constraint, if
    required later, should be handled explicitly rather than by silently
    adding it to this baseline architecture.
    """

    INPUT_FEATURE_NAMES = ("t", "x", "y")
    OUTPUT_FEATURE_NAMES = ("u", "v", "p")

    def __init__(
        self,
        hidden_sizes: Sequence[int] = (128, 128, 128, 128),
        input_features: int = 3,
        output_features: int = 3,
        hidden_activation: str = "tanh",
    ) -> None:
        super().__init__()

        if input_features != len(self.INPUT_FEATURE_NAMES):
            raise ValueError(
                "AeroTwin's baseline model requires exactly 3 input features "
                "(t, x, y)."
            )
        if output_features != len(self.OUTPUT_FEATURE_NAMES):
            raise ValueError(
                "AeroTwin's baseline model requires exactly 3 output features "
                "(u, v, p)."
            )

        hidden_sizes = tuple(hidden_sizes)
        if not hidden_sizes:
            raise ValueError("hidden_sizes must contain at least one layer.")
        if any(neurons <= 0 for neurons in hidden_sizes):
            raise ValueError("Every hidden layer must contain more than 0 neurons.")

        activation_name = hidden_activation.lower()
        activation_classes = {
            "tanh": nn.Tanh,
            "relu": nn.ReLU,
            "silu": nn.SiLU,
        }
        if activation_name not in activation_classes:
            raise ValueError(
                f"Unsupported hidden_activation '{hidden_activation}'. "
                "Choose 'tanh', 'relu', or 'silu'."
            )

        activation_class = activation_classes[activation_name]

        layer_sizes = (input_features, *hidden_sizes, output_features)
        layers: list[nn.Module] = []

        for in_features, out_features in zip(layer_sizes[:-1], layer_sizes[1:]):
            layers.append(nn.Linear(in_features, out_features))

            # Do not add activation after the final linear output layer.
            if out_features != output_features:
                layers.append(activation_class())

        self.network = nn.Sequential(*layers)

    def forward(self, inputs: Tensor) -> Tensor:
        """Predict ``(u, v, p)`` from a tensor shaped ``[N, 3]``.

        Parameters
        ----------
        inputs : torch.Tensor
            Input tensor containing columns ``(t, x, y)``.

        Returns
        -------
        torch.Tensor
            Output tensor shaped ``[N, 3]`` with columns ``(u, v, p)``.
        """
        if inputs.ndim != 2:
            raise ValueError(
                f"Expected inputs with shape [N, 3], but received shape "
                f"{tuple(inputs.shape)}."
            )
        if inputs.shape[1] != len(self.INPUT_FEATURE_NAMES):
            raise ValueError(
                f"Expected 3 input features (t, x, y), but received "
                f"{inputs.shape[1]} features."
            )

        outputs = self.network(inputs)

        if outputs.shape != (inputs.shape[0], len(self.OUTPUT_FEATURE_NAMES)):
            raise RuntimeError(
                f"Expected outputs shaped [N, 3], but received "
                f"{tuple(outputs.shape)}."
            )

        return outputs


# Short alias for simple imports in project scripts.
MLP = BaselineMLP
