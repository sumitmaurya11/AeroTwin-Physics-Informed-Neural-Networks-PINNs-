"""Physics-Informed Neural Network architecture for AeroTwin.

The PINN has the same neural-network mapping and output convention as the
baseline model:

    (t, x, y) -> (u, v, p)

The difference is conceptual: physics constraints are applied later as an
additional training loss. This file only defines the network architecture,
while continuity residuals, Navier-Stokes residuals, and training loops live
in separate modules.
"""

from collections.abc import Sequence

from torch import Tensor

from .baseline_mlp import BaselineMLP


class PINN(BaselineMLP):
    """A PINN network that reuses the baseline MLP architecture.

    Parameters
    ----------
    hidden_sizes : sequence of int, optional
        Number of neurons in each hidden layer. The default is four 128-neuron
        hidden layers, matching :class:`BaselineMLP`.
    input_features : int, optional
        Number of inputs. AeroTwin requires exactly 3: t, x, and y.
    output_features : int, optional
        Number of outputs. AeroTwin requires exactly 3: u, v, and p.
    hidden_activation : str, optional
        Hidden-layer activation. The default is ``"tanh"``, which is generally
        suitable for smooth PINN solutions and their spatial derivatives.

    Notes
    -----
    The forward pass returns a normal, differentiable PyTorch tensor. It does
    not detach predictions or disable gradient tracking. Future physics modules
    should create differentiation inputs with ``requires_grad=True`` and use
    ``torch.autograd.grad`` to compute derivatives.
    """

    def __init__(
        self,
        hidden_sizes: Sequence[int] = (128, 128, 128, 128),
        input_features: int = 3,
        output_features: int = 3,
        hidden_activation: str = "tanh",
    ) -> None:
        super().__init__(
            hidden_sizes=hidden_sizes,
            input_features=input_features,
            output_features=output_features,
            hidden_activation=hidden_activation,
        )

    def forward(self, inputs: Tensor) -> Tensor:
        """Return differentiable predictions shaped ``[N, 3]``.

        The returned columns are always ``(u, v, p)``. Delegating to
        ``BaselineMLP.forward`` preserves input validation and output ordering.
        """
        return super().forward(inputs)


# Descriptive alias for code that uses the full module name explicitly.
PhysicsInformedNN = PINN
