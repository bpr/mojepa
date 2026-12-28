"""Layers PyTorch has and minigrad lacks (`mojepa.nn`).

`minigrad.nn` has `Linear`, `Conv2d`, `BatchNorm`, and `LayerNorm`, with
PyTorch's initialization. A layer here implements `Module` (the tensors an
optimizer trains) and `Stateful` (the same tensors under PyTorch's names).
"""

from std.math import sqrt

from minigrad import Tensor, TensorError
from minigrad.nn import Conv2d, Linear, Module

from .functional import conv_transpose2d
from .state import StateDict, Stateful, join


struct ConvTranspose2d(Copyable, Module, Stateful):
    """A transposed 2-dimensional convolution, which enlarges its input."""

    var weight: Tensor
    """The filters, `(in_channels, out_channels, kernel, kernel)`."""
    var bias: Optional[Tensor]
    """One value per output channel, or `None`."""
    var stride: Int
    """The factor by which height and width grow."""
    var padding: Int
    """Rows and columns trimmed from every side of the output."""

    def __init__(
        out self,
        in_channels: Int,
        out_channels: Int,
        kernel_size: Int,
        stride: Int = 1,
        padding: Int = 0,
        bias: Bool = True,
    ):
        """Draws the weights and biases as PyTorch does.

        They are uniform in `±1 / sqrt(out_channels * kernel_size**2)`.

        Args:
            in_channels: The channels of the input.
            out_channels: The channels of the output.
            kernel_size: The side of the square kernel.
            stride: The factor by which height and width grow (defaults to 1).
            padding: Rows and columns trimmed from every side (defaults to 0).
            bias: Whether to add a learned bias per output channel (defaults to
                `True`).
        """
        # PyTorch takes the fan-in from dimension 1 of the weight, which
        # here holds the output channels.
        var fan = out_channels * kernel_size * kernel_size
        var bound = 1.0 / sqrt(Float64(fan))
        self.weight = Tensor.uniform(
            [in_channels, out_channels, kernel_size, kernel_size],
            -bound,
            bound,
        )
        self.bias = None
        if bias:
            self.bias = Tensor.uniform([out_channels], -bound, bound)
        self.stride = stride
        self.padding = padding

    def __call__(self, x: Tensor) raises TensorError -> Tensor:
        """Applies the layer.

        Args:
            x: The input, `(N, in_channels, H, W)`.

        Returns:
            The output; `conv_transpose2d()` gives its shape.

        Raises:
            TensorError: If the shape of `x` does not fit.
        """
        return conv_transpose2d(
            x, self.weight, self.bias, self.stride, self.padding
        )

    def parameters(self) -> List[Tensor]:
        """Lists the trained tensors.

        Returns:
            The weight, and the bias if there is one.
        """
        var out: List[Tensor] = [self.weight]
        if case .some(b) = self.bias:
            out.append(b)
        return out^

    def add_state(
        self, prefix: String, mut state: StateDict
    ) raises TensorError:
        """Adds `weight`, and `bias` if there is one.

        Args:
            prefix: The start of the names.
            state: The dictionary to add to.

        Raises:
            TensorError: If a name is taken.
        """
        state._add_affine(prefix, self.weight, self.bias)


comptime _FEW_INPUTS = 4
"""Up to this many inputs, a `GRU` adds up their terms one by one. That is
part of the computation of the gates, where a matrix product would be a pass
over memory of its own."""


struct GRU(Copyable, Module, Stateful):
    """A gated recurrent unit of one layer, `torch.nn.GRU`."""

    var hidden_size: Int
    """The size of the state."""
    var weight_ih: Tensor
    """Input weights, `(3 hidden_size, input_size)`: the reset gate's,
    then the update gate's, then the candidate state's."""
    var weight_hh: Tensor
    """State weights, `(3 hidden_size, hidden_size)`, in that order."""
    var bias_ih: Tensor
    """Biases added to the input terms, `(3 hidden_size)`."""
    var bias_hh: Tensor
    """Biases added to the state terms, `(3 hidden_size)`."""

    def __init__(out self, input_size: Int, hidden_size: Int):
        """Draws weights and biases uniformly in `±1 / sqrt(hidden_size)`,
        as PyTorch does.

        Args:
            input_size: The size of an input.
            hidden_size: The size of the state.
        """
        var bound = 1.0 / sqrt(Float64(hidden_size))
        var n = 3 * hidden_size
        self.hidden_size = hidden_size
        self.weight_ih = Tensor.uniform([n, input_size], -bound, bound)
        self.weight_hh = Tensor.uniform([n, hidden_size], -bound, bound)
        self.bias_ih = Tensor.uniform([n], -bound, bound)
        self.bias_hh = Tensor.uniform([n], -bound, bound)

    def step(self, x: Tensor, state: Tensor) raises TensorError -> Tensor:
        """Advances the state by one input.

        Args:
            x: The inputs, `(N, input_size)`.
            state: The states, `(N, hidden_size)`.

        Returns:
            The next states, `(N, hidden_size)`.

        Raises:
            TensorError: If the shapes do not fit.
        """
        var n = self.hidden_size
        var a: Tensor
        if x.shape()[1] <= _FEW_INPUTS:
            a = self.bias_ih.reshape(1, 3 * n)
            for i in range(x.shape()[1]):
                a = a + x.slice(1, i, i + 1) * self.weight_ih.select(1, i)
        else:
            a = x.linear(self.weight_ih.transpose(), self.bias_ih)
        var b = state.linear(self.weight_hh.transpose(), self.bias_hh)
        var reset = (a.slice(1, 0, n) + b.slice(1, 0, n)).sigmoid()
        var update = (a.slice(1, n, 2 * n) + b.slice(1, n, 2 * n)).sigmoid()
        var candidate = (
            a.slice(1, 2 * n, 3 * n) + reset * b.slice(1, 2 * n, 3 * n)
        ).tanh()
        return (1.0 - update) * candidate + update * state

    def __call__(self, x: Tensor, state: Tensor) raises TensorError -> Tensor:
        """Runs a sequence.

        PyTorch returns the last state too, and gives states a leading
        dimension for the layers; there is one layer here.

        Args:
            x: The inputs, time first: `(T, N, input_size)`.
            state: The initial states, `(N, hidden_size)`.

        Returns:
            The state after each input, `(T, N, hidden_size)`.

        Raises:
            TensorError: If the shapes do not fit, or `T` is 0.
        """
        var h = state
        var out = List[Tensor]()
        for t in range(x.shape()[0]):
            h = self.step(x.select(0, t), h)
            out.append(h)
        return Tensor.stack(out, 0)

    def parameters(self) -> List[Tensor]:
        """Lists the trained tensors.

        Returns:
            The two weights, then the two biases.
        """
        return [self.weight_ih, self.weight_hh, self.bias_ih, self.bias_hh]

    def add_state(
        self, prefix: String, mut state: StateDict
    ) raises TensorError:
        """Adds the tensors under the names of PyTorch's layer 0.

        Args:
            prefix: The start of the names.
            state: The dictionary to add to.

        Raises:
            TensorError: If a name is taken.
        """
        state.add(join(prefix, "weight_ih_l0"), self.weight_ih)
        state.add(join(prefix, "weight_hh_l0"), self.weight_hh)
        state.add(join(prefix, "bias_ih_l0"), self.bias_ih)
        state.add(join(prefix, "bias_hh_l0"), self.bias_hh)


struct MultiheadAttention(Copyable, Module, Stateful):
    """Self-attention with several heads
    ([Vaswani et al.](https://arxiv.org/abs/1706.03762)).

    This is `torch.nn.MultiheadAttention(embed_dim, num_heads,
    batch_first=True)` called as `m(x, x, x)`.
    """

    var num_heads: Int
    """The number of heads, which share the size of a token equally."""
    var in_proj_weight: Tensor
    """The weights that make queries, then keys, then values,
    `(3 embed_dim, embed_dim)`."""
    var in_proj_bias: Tensor
    """Their biases, `(3 embed_dim)`."""
    var out_proj: Linear
    """The map from the heads' joined results to the output."""

    def __init__(out self, embed_dim: Int, num_heads: Int) raises TensorError:
        """Draws the weights as PyTorch does, with biases of 0.

        Args:
            embed_dim: The size of a token.
            num_heads: The number of heads.

        Raises:
            TensorError: If `num_heads` does not divide `embed_dim`.
        """
        if num_heads < 1 or embed_dim % num_heads != 0:
            raise TensorError(
                .value,
                (
                    t"MultiheadAttention: {num_heads} heads do not divide"
                    t" tokens of size {embed_dim}"
                ),
            )
        self.num_heads = num_heads
        self.in_proj_weight = Tensor.glorot_uniform([3 * embed_dim, embed_dim])
        self.in_proj_bias = Tensor.zeros(3 * embed_dim).contiguous().realize()
        var out_proj = Linear(embed_dim, embed_dim)
        out_proj.bias = Tensor.zeros(embed_dim).contiguous().realize()
        self.out_proj = out_proj^

    def __call__(self, x: Tensor) raises TensorError -> Tensor:
        """Lets every token attend to all tokens of its sequence.

        Args:
            x: The tokens, `(N, L, embed_dim)`.

        Returns:
            The results, of the same shape.

        Raises:
            TensorError: If the shape of `x` does not fit.
        """
        var shape = x.shape()
        if len(shape) != 3:
            raise TensorError(
                .shape,
                t"MultiheadAttention: input {shape}, not (N, L, embed_dim)",
            )
        var n = shape[0]
        var length = shape[1]
        var size = shape[2] // self.num_heads
        # (3, N, heads, L, size)
        var qkv = (
            x.linear(self.in_proj_weight.transpose(), self.in_proj_bias)
            .reshape(n, length, 3, self.num_heads, size)
            .permute(2, 0, 3, 1, 4)
        )
        var y = qkv.select(0, 0).scaled_dot_product_attention(
            qkv.select(0, 1), qkv.select(0, 2)
        )
        return self.out_proj(y.transpose(1, 2).reshape(shape))

    def parameters(self) -> List[Tensor]:
        """Lists the trained tensors.

        Returns:
            The weights and biases, first those of the input.
        """
        var out: List[Tensor] = [self.in_proj_weight, self.in_proj_bias]
        out.extend(self.out_proj.parameters())
        return out^

    def add_state(
        self, prefix: String, mut state: StateDict
    ) raises TensorError:
        """Adds the tensors under PyTorch's names.

        Args:
            prefix: The start of the names.
            state: The dictionary to add to.

        Raises:
            TensorError: If a name is taken.
        """
        state.add(join(prefix, "in_proj_weight"), self.in_proj_weight)
        state.add(join(prefix, "in_proj_bias"), self.in_proj_bias)
        state.add(join(prefix, "out_proj"), self.out_proj)


# ---- initialization


def trunc_normal(
    shape: List[Int], std: Float64 = 1.0, limit: Float64 = 2.0
) raises TensorError -> Tensor:
    """Draws normal samples, redrawing those beyond a limit.

    As in PyTorch's `trunc_normal_`, the limit is a value, not a number of
    standard deviations: with `std=0.02` the default excludes nothing.

    Args:
        shape: The shape.
        std: The standard deviation before truncation (defaults to 1.0).
        limit: The largest magnitude to keep (defaults to 2.0).

    Returns:
        A realized `float32` tensor.

    Raises:
        TensorError: If `std` is negative, or `limit` is below `std / 10`, where
            nearly every sample would be redrawn.
    """
    if std < 0.0 or limit < 0.1 * std or limit <= 0.0:
        raise TensorError(.value, t"trunc_normal: std {std} with limit {limit}")
    var values = (Tensor.randn(shape) * std).tolist()
    var beyond = List[Int]()
    for i in range(len(values)):
        if abs(values[i]) > limit:
            beyond.append(i)
    while len(beyond) > 0:
        var again = (Tensor.randn([len(beyond)]) * std).tolist()
        var still = List[Int]()
        for i in range(len(beyond)):
            values[beyond[i]] = again[i]
            if abs(again[i]) > limit:
                still.append(beyond[i])
        beyond = still^
    return Tensor.from_list(values, shape)


def init_weights(layer: Linear, std: Float64 = 0.02) raises TensorError:
    """Redraws a layer as eb_jepa's `init_module_weights` does.

    The weights become truncated normal samples, and the biases 0.

    Args:
        layer: The layer.
        std: The standard deviation of the weights (defaults to 0.02).

    Raises:
        TensorError: If `std` is negative.
    """
    _init_affine(layer.weight, layer.bias, std)


def init_weights(layer: Conv2d, std: Float64 = 0.02) raises TensorError:
    """Redraws a convolution as eb_jepa's `init_module_weights` does.

    Args:
        layer: The layer.
        std: The standard deviation of the weights (defaults to 0.02).

    Raises:
        TensorError: If `std` is negative.
    """
    _init_affine(layer.weight, layer.bias, std)


def init_weights(
    layer: ConvTranspose2d, std: Float64 = 0.02
) raises TensorError:
    """Redraws a transposed convolution as eb_jepa's
    `init_module_weights` does.

    Args:
        layer: The layer.
        std: The standard deviation of the weights (defaults to 0.02).

    Raises:
        TensorError: If `std` is negative.
    """
    _init_affine(layer.weight, layer.bias, std)


def _init_affine(
    weight: Tensor, bias: Optional[Tensor], std: Float64
) raises TensorError:
    _ = weight.assign(trunc_normal(weight.shape(), std))
    if case .some(b) = bias:
        # A buffer, not a constant, which the graph would fold away.
        _ = b.assign(b.zeros_like().contiguous().realize())
