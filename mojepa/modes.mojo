"""Evaluation without gradients (`mojepa.modes`).

minigrad keeps no tape: a forward pass records only the graph it needs to
compute its value, and gradients are built later, by `backward()`. So
there is no recording to turn off. What `torch.no_grad()` still decides is
whether a later `backward()` flows through a result, which `no_grad()`
here cuts.
"""

from minigrad import Tensor, TensorError


def no_grad[
    F: def() raises TensorError -> Tensor
](f: F) raises TensorError -> Tensor:
    """Evaluates `f` and treats the result as a constant.

    This is PyTorch's `with torch.no_grad():` around the body of `f`:
    gradients of anything computed from the result stop at it.

    Parameters:
        F: The type of the closure.

    Args:
        f: The computation.

    Returns:
        The value of `f()`, detached.

    Raises:
        TensorError: If `f` raises.

    Examples:

    ```mojo
    var target = no_grad(lambda {imm}: encoder(x))
    ```
    """
    return f().detach()


struct eval_mode(Movable):
    """A context in which layers behave as at evaluation: batch
    normalization uses its running estimates, and dropout does nothing.

    Leaving the context, also by an error, restores the previous mode.
    minigrad has one mode for all layers, so unlike PyTorch's
    `module.eval()` this affects every model.

    Examples:

    ```mojo
    with eval_mode():
        print(model(x).to_string())
    ```
    """

    var _before: Bool

    def __init__(out self):
        """Creates the context; entering it changes the mode."""
        self._before = False

    def __enter__(mut self):
        """Turns training mode off."""
        self._before = Tensor.training()
        Tensor.train(False)

    def __exit__(mut self):
        """Restores the mode the context was entered in."""
        Tensor.train(self._before)
