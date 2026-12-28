"""Functions PyTorch has and minigrad lacks (`mojepa.functional`).

Each is built from minigrad's operations, so it is lazy and minigrad
differentiates it. Names, argument meanings, and results follow
`torch.nn.functional`.
"""

from std.math import ceildiv, floor, pi, sqrt
from std.utils.numerics import inf

from minigrad import Tensor, TensorError

from .rearrange import rearrange

# ---- activations


def erf(x: Tensor) raises TensorError -> Tensor:
    """Computes the error function elementwise.

    The approximation is Abramowitz and Stegun's 7.1.26, whose absolute
    error is at most 1.5e-7, about the spacing of `float32` values near 1.

    Args:
        x: The tensor.

    Returns:
        `erf` of each element.

    Raises:
        TensorError: If the graph cannot be built.
    """
    if x.dtype().is_half():
        return erf(x.float()).cast(x.dtype())
    # Not `x.sign()`, which is 0 at 0 and would lose the gradient there.
    var sign = x.lt(0.0).where(-1.0, 1.0)
    var t = (x * sign * 0.3275911 + 1.0).reciprocal()
    var p = t * 1.061405429 - 1.453152027
    p = p * t + 1.421413741
    p = p * t - 0.284496736
    p = p * t + 0.254829592
    return sign * (1.0 - p * t * (-(x * x)).exp())


def gelu(x: Tensor) raises TensorError -> Tensor:
    """Computes the Gaussian error linear unit, `x` times the normal
    distribution function of `x`.

    This is PyTorch's default, which torchvision's vision transformer
    uses. `Tensor.gelu()` is the tanh approximation, which differs from it
    by up to 5e-4. It can be differentiated once, not twice, and is NaN
    where `x` is infinite.

    Args:
        x: The tensor.

    Returns:
        The activations.

    Raises:
        TensorError: If the graph cannot be built.
    """
    if x.dtype().is_half():
        return gelu(x.float()).cast(x.dtype())
    # Differentiating the formula would keep each of its intermediate values
    # for the backward pass, about ten times the size of `x`. The slope,
    # `cdf + x * pdf`, is computed here instead, and multiplies a zero whose
    # gradient is 1, so that the slope is all that is kept.
    var fixed = x.detach()
    var cdf = 0.5 * (1.0 + erf(fixed * (1.0 / sqrt(2.0))))
    var pdf = (fixed * fixed * -0.5).exp() * (1.0 / sqrt(2.0 * pi))
    var slope = cdf + fixed * pdf
    return fixed * cdf + (x - fixed) * slope


# ---- losses


def mse_loss(a: Tensor, b: Tensor) raises TensorError -> Tensor:
    """Computes the mean squared difference of two tensors, 16-bit floats
    in `float32`, as in PyTorch's autocast.

    Args:
        a: A tensor.
        b: A tensor of the same shape.

    Returns:
        A scalar.

    Raises:
        TensorError: If the shapes differ. PyTorch broadcasts them with a
            warning.
    """
    if a.shape() != b.shape():
        raise TensorError(
            .shape, t"mse_loss of shapes {a.shape()} and {b.shape()}"
        )
    var x = a.float() if a.dtype().is_half() else a
    var y = b.float() if b.dtype().is_half() else b
    return (x - y).square().mean()


def binary_cross_entropy(
    p: Tensor, target: Tensor
) raises TensorError -> Tensor:
    """Computes the mean binary cross-entropy of probabilities.

    Logarithms are limited to at least -100, as in PyTorch, so that a
    probability of 0 or 1 gives a finite loss.

    Args:
        p: Probabilities, in [0, 1].
        target: The target probabilities, of the same shape.

    Returns:
        A scalar.

    Raises:
        TensorError: If the shapes differ.
    """
    if p.shape() != target.shape():
        raise TensorError(
            .shape,
            t"binary_cross_entropy of shapes {p.shape()} and {target.shape()}",
        )
    var q = 1.0 - p
    # The logarithm never sees a 0, whose infinite gradient times the
    # mask's 0 would be NaN.
    var log_p = p.gt(0.0).where(
        p.gt(0.0).where(p, 1.0).log().maximum(p.full_like(-100.0)), -100.0
    )
    var log_q = q.gt(0.0).where(
        q.gt(0.0).where(q, 1.0).log().maximum(q.full_like(-100.0)), -100.0
    )
    return (target * log_p + (1.0 - target) * log_q).mean().neg()


# ---- pooling and resizing


def max_pool2d(
    x: Tensor, kernel: Int, stride: Int = -1, padding: Int = 0
) raises TensorError -> Tensor:
    """Takes the maximum over square windows of the last two dimensions.

    Args:
        x: The tensor, `(..., H, W)`.
        kernel: The side of the window.
        stride: The step between windows (defaults to `kernel`).
        padding: The border added on every side, which never holds the maximum
            (defaults to 0). At most half of `kernel`.

    Returns:
        A tensor of shape `(..., H', W')`.

    Raises:
        TensorError: If `padding` is negative or more than half of `kernel`.
    """
    if padding < 0 or 2 * padding > kernel:
        raise TensorError(
            .value, t"max_pool2d: padding {padding} for a window of {kernel}"
        )
    if padding == 0:
        return x.max_pool2d(kernel, stride)
    var border = _pad_last_two(x.ndim(), padding, padding)
    var inside = x.ones_like().pad(border).gt(0.0)
    var padded = inside.where(x.pad(border), -inf[.float64]())
    return padded.max_pool2d(kernel, stride)


def adaptive_avg_pool2d(
    x: Tensor, height: Int, width: Int
) raises TensorError -> Tensor:
    """Averages the last two dimensions down to a given size.

    Output row `i` averages input rows `floor(i H / height)` up to
    `ceil((i + 1) H / height)`, and columns likewise, so windows differ in
    size, and overlap, when the sizes do not divide.

    Args:
        x: The tensor, `(..., H, W)`.
        height: The height of the output.
        width: The width of the output.

    Returns:
        A tensor of shape `(..., height, width)`.

    Raises:
        TensorError: If `height` or `width` is not positive.
    """
    var s = x.shape()
    var h = s[len(s) - 2]
    var w = s[len(s) - 1]
    if height == 1 and width == 1:
        return x.mean(-2, -1, keepdim=True)
    return _resample(x, _averages(h, height), _averages(w, width))


def interpolate_bilinear(
    x: Tensor, height: Int, width: Int
) raises TensorError -> Tensor:
    """Resizes the last two dimensions by bilinear interpolation.

    This is `F.interpolate(x, size, mode="bilinear", align_corners=False)`:
    pixel centers are at half-integers, and shrinking does not average.

    Args:
        x: The tensor, `(..., H, W)`.
        height: The height of the output.
        width: The width of the output.

    Returns:
        A tensor of shape `(..., height, width)`.

    Raises:
        TensorError: If `height` or `width` is not positive.
    """
    var s = x.shape()
    var h = s[len(s) - 2]
    var w = s[len(s) - 1]
    if h == height and w == width:
        return x
    return _resample(x, _hats(h, height), _hats(w, width))


def per_frame[
    F: def(Tensor) raises TensorError -> Tensor
](f: F, x: Tensor) raises TensorError -> Tensor:
    """Applies a function of images to every frame of some videos.

    Parameters:
        F: The type of the function.

    Args:
        f: The function, from `(N, C, H, W)` to `(N, C', H', W')`.
        x: The videos, `(B, C, T, H, W)`.

    Returns:
        A tensor of shape `(B, C', T, H', W')`.

    Raises:
        TensorError: If `x` does not have 5 dimensions, or `f` raises.
    """
    var y = f(rearrange(x, "b c t h w -> (b t) c h w"))
    return rearrange(y, "(b t) c h w -> b c t h w", {"b": x.shape()[0]})


def _pad_last_two(ndim: Int, before: Int, after: Int) -> List[Int]:
    """The argument of `Tensor.pad` that pads the last two dimensions."""
    var out = List[Int](length=2 * ndim, fill=0)
    for d in range(ndim - 2, ndim):
        out[2 * d] = before
        out[2 * d + 1] = after
    return out^


def _resample(
    x: Tensor, rows: Tensor, cols: Tensor
) raises TensorError -> Tensor:
    """Applies `rows`, of shape (H', H), and `cols`, of shape (W', W), to
    the last two dimensions of `x`."""
    var y = x.dot(cols.to(x.device()).transpose()).transpose(-1, -2)
    return y.dot(rows.to(x.device()).transpose()).transpose(-1, -2)


def _averages(n: Int, m: Int) raises TensorError -> Tensor:
    """The (m, n) matrix of adaptive average pooling from `n` to `m`."""
    if m <= 0:
        raise TensorError(.value, t"adaptive_avg_pool2d: output size {m}")
    var a = List[Float64](length=m * n, fill=0.0)
    for i in range(m):
        var lo = i * n // m
        var hi = ceildiv((i + 1) * n, m)
        for j in range(lo, hi):
            a[i * n + j] = 1.0 / Float64(hi - lo)
    return Tensor.from_list(a, [m, n])


def _hats(n: Int, m: Int) raises TensorError -> Tensor:
    """The (m, n) matrix of linear interpolation from `n` to `m`."""
    if m <= 0:
        raise TensorError(.value, t"interpolate_bilinear: output size {m}")
    var a = List[Float64](length=m * n, fill=0.0)
    for i in range(m):
        var at = (Float64(i) + 0.5) * Float64(n) / Float64(m) - 0.5
        at = max(at, 0.0)
        var lo = min(Int(floor(at)), n - 1)
        var hi = min(lo + 1, n - 1)
        var t = at - Float64(lo)
        a[i * n + lo] += 1.0 - t
        a[i * n + hi] += t
    return Tensor.from_list(a, [m, n])


# ---- transposed convolution


def conv_transpose2d(
    x: Tensor,
    weight: Tensor,
    bias: Optional[Tensor] = None,
    stride: Int = 1,
    padding: Int = 0,
    output_padding: Int = 0,
) raises TensorError -> Tensor:
    """Applies the transpose of a strided convolution, which enlarges its
    input.

    Args:
        x: The input, `(N, C, H, W)`.
        weight: The filters, `(C, C', K, K)`: input channels first, as in
            PyTorch.
        bias: One value per output channel, or `None` (the default).
        stride: The factor by which height and width grow (defaults to 1).
        padding: Rows and columns trimmed from every side of the output
            (defaults to 0).
        output_padding: Rows and columns added at the bottom and right (defaults
            to 0).

    Returns:
        A tensor of shape `(N, C', (H - 1) stride - 2 padding + K +
        output_padding, ...)`.

    Raises:
        TensorError: If the shapes do not match, `padding` is `K` or more, or
            `output_padding` is not less than `stride`.

    Performance:
        When `stride` equals `K` and nothing is padded, windows do not
        overlap and this is one matrix product.
    """
    var xs = x.shape()
    var ws = weight.shape()
    if len(xs) != 4 or len(ws) != 4 or xs[1] != ws[0] or ws[2] != ws[3]:
        raise TensorError(
            .shape, t"conv_transpose2d of input {xs} with weight {ws}"
        )
    var k = ws[2]
    if padding < 0 or padding >= k:
        raise TensorError(
            .value, t"conv_transpose2d: padding {padding} for kernel {k}"
        )
    if output_padding < 0 or output_padding >= max(stride, 1):
        raise TensorError(
            .value,
            (
                t"conv_transpose2d: output_padding {output_padding} for stride"
                t" {stride}"
            ),
        )
    var y: Tensor
    if stride == k and padding == 0 and output_padding == 0:
        y = (
            x.permute(0, 2, 3, 1)
            .dot(weight.reshape(ws[0], ws[1] * k * k))
            .reshape([xs[0], xs[2], xs[3], ws[1], k, k])
            .permute(0, 3, 1, 4, 2, 5)
            .reshape(xs[0], ws[1], xs[2] * k, xs[3] * k)
        )
    else:
        # Spread the input `stride` apart, then convolve with the filters
        # reversed.
        var before = k - 1 - padding
        var h = (xs[2] - 1) * stride + 1
        var w = (xs[3] - 1) * stride + 1
        var s = stride - 1
        var spread = (
            x.reshape([xs[0], xs[1], xs[2], 1, xs[3], 1])
            .pad([0, 0, 0, 0, 0, 0, 0, s, 0, 0, 0, s])
            .reshape(xs[0], xs[1], xs[2] * stride, xs[3] * stride)
            .shrink([0, xs[0], 0, xs[1], 0, h, 0, w])
            .pad(_pad_last_two(4, before, before + output_padding))
        )
        y = spread.conv2d(weight.permute(1, 0, 2, 3).flip(2, 3))
    if case .some(b) = bias:
        # Autocast may have computed `y` in 16 bits.
        return y + b.cast(y.dtype()).reshape(1, ws[1], 1, 1)
    return y
