"""Losses that keep embeddings from collapsing (`mojepa.losses`).

Two embeddings of the same image should agree, which a network can achieve
by mapping every image to one point. The losses here add a term that
forbids it. `VICRegLoss` ([Bardes et al.](https://arxiv.org/abs/2105.04906))
asks every feature to vary and no two to be correlated. `BCS`, eb_jepa's
form of SIGReg ([Balestriero and
LeCun](https://arxiv.org/abs/2511.08544)), asks the embeddings to look like
samples of a standard normal distribution from random directions.

They compute what `eb_jepa/losses.py` computes. Embeddings are `(N, D)`:
`N` samples of `D` features.
"""

from std.math import exp

from minigrad import DT, Tensor, TensorError, graph

from .functional import mse_loss
from .state import StateDict, Stateful, join


def _check_embeddings(what: StaticString, x: Tensor) raises TensorError:
    """Raises unless `x` is a matrix of at least two samples."""
    var s = x.shape()
    if len(s) != 2 or s[0] < 2:
        raise TensorError(
            .shape, t"{what}: embeddings of shape {s}, not (2 or more, D)"
        )


# ---- VICReg


def hinge_std_loss(
    x: Tensor, margin: Float64 = 1.0
) raises TensorError -> Tensor:
    """Penalizes features whose standard deviation is below a margin.

    This is the mean over features of `max(0, margin - std)`, where `std`
    is the square root of the unbiased variance plus 1e-4.

    Args:
        x: The embeddings, `(N, D)`.
        margin: The standard deviation at which the penalty ends (defaults to
            1.0).

    Returns:
        A scalar.

    Raises:
        TensorError: If `x` is not a matrix of at least 2 rows.
    """
    _check_embeddings("hinge_std_loss", x)
    var std = (x.`var`(0) + 1e-4).sqrt()
    return (margin - std).relu().mean()


def covariance_loss(x: Tensor) raises TensorError -> Tensor:
    """Penalizes correlation between features.

    This is the mean square of the covariance matrix's entries off the
    diagonal.

    Args:
        x: The embeddings, `(N, D)`.

    Returns:
        A scalar.

    Raises:
        TensorError: If `x` is not a matrix of at least 2 rows and 2 columns.
    """
    _check_embeddings("covariance_loss", x)
    var n = x.shape()[0]
    var d = x.shape()[1]
    if d < 2:
        raise TensorError(
            .shape, "covariance_loss: one feature has no covariances"
        )
    var centered = x - x.mean(0, keepdim=True)
    var cov = centered.transpose().dot(centered) * (1.0 / Float64(n - 1))
    # Masked, not computed as the whole sum minus the diagonal's, which
    # would cancel when the features are nearly uncorrelated.
    var i = Tensor.arange(d).to(x.device())
    var off = i.reshape(d, 1).ne(i.reshape(1, d)).where(cov, 0.0)
    return off.square().sum() * (1.0 / Float64(d * (d - 1)))


@fieldwise_init
struct VICRegTerms(Copyable):
    """The value of `VICRegLoss` and what it is made of, all scalars."""

    var loss: Tensor
    """The weighted sum, to minimize."""
    var invariance: Tensor
    """The mean squared difference of the two embeddings."""
    var variance: Tensor
    """`hinge_std_loss()` of both embeddings, added."""
    var covariance: Tensor
    """`covariance_loss()` of both embeddings, added."""


struct VICRegLoss(Copyable):
    """The VICReg loss of two embeddings of the same samples:
    `invariance + std_coeff * variance + cov_coeff * covariance`.

    Examples:

    ```mojo
    var terms = VICRegLoss(cov_coeff=80.0)(model(view1), model(view2))
    terms.loss.backward()
    optimizer.step([terms.loss, terms.invariance])
    ```
    """

    var std_coeff: Float64
    """The weight of the variance term."""
    var cov_coeff: Float64
    """The weight of the covariance term."""

    def __init__(
        out self, *, std_coeff: Float64 = 1.0, cov_coeff: Float64 = 1.0
    ):
        """Creates the loss.

        Args:
            std_coeff: The weight of the variance term (defaults to 1.0).
            cov_coeff: The weight of the covariance term (defaults to 1.0).
        """
        self.std_coeff = std_coeff
        self.cov_coeff = cov_coeff

    def __call__(
        self, z1: Tensor, z2: Tensor
    ) raises TensorError -> VICRegTerms:
        """Computes the loss.

        Args:
            z1: The embeddings of one view of each sample, `(N, D)`.
            z2: The embeddings of the other view, of the same shape.

        Returns:
            The loss and its terms.

        Raises:
            TensorError: If the shapes differ, or `N` or `D` is less than 2.
        """
        var invariance = mse_loss(z1, z2)
        var variance = hinge_std_loss(z1) + hinge_std_loss(z2)
        var covariance = covariance_loss(z1) + covariance_loss(z2)
        var loss = (
            invariance + variance * self.std_coeff + covariance * self.cov_coeff
        )
        return VICRegTerms(loss, invariance, variance, covariance)


@fieldwise_init
struct VCTerms(Copyable):
    """The value of `VCLoss` and what it is made of, all scalars."""

    var loss: Tensor
    """The weighted sum, to minimize."""
    var variance: Tensor
    """`hinge_std_loss()` of the embeddings."""
    var covariance: Tensor
    """`covariance_loss()` of the embeddings."""


@fieldwise_init
struct VCLoss(Copyable):
    """VICReg's two terms against collapse, for one set of embeddings:
    `std_coeff * variance + cov_coeff * covariance`."""

    var std_coeff: Float64
    """The weight of the variance term."""
    var cov_coeff: Float64
    """The weight of the covariance term."""

    def __call__(self, z: Tensor) raises TensorError -> VCTerms:
        """Computes the loss.

        Args:
            z: The embeddings, `(N, D)`.

        Returns:
            The loss and its terms.

        Raises:
            TensorError: If `N` or `D` is less than 2.
        """
        var variance = hinge_std_loss(z)
        var covariance = covariance_loss(z)
        var loss = variance * self.std_coeff + covariance * self.cov_coeff
        return VCTerms(loss, variance, covariance)


# ---- SIGReg


def epps_pulley(
    x: Tensor,
    t_min: Float64 = -3.0,
    t_max: Float64 = 3.0,
    points: Int = 10,
) raises TensorError -> Tensor:
    """Measures how far samples are from a standard normal distribution.

    The Epps-Pulley statistic compares characteristic functions: the mean
    of `exp(i t x)` over the samples, and the normal distribution's
    `exp(-t^2 / 2)`. This is the integral over `t` of their squared
    distance times `exp(-t^2 / 2)`, by the trapezoidal rule. As in eb_jepa,
    it is not multiplied by the number of samples.

    Args:
        x: The samples, `(N, M)`: `N` samples of each of `M` variables.
        t_min: The start of the integral (defaults to -3.0).
        t_max: The end of the integral (defaults to 3.0).
        points: The number of values of `t`, equally spaced (defaults to 10).

    Returns:
        The statistic of each variable, `(M)`. It is 0 for a perfect match.

    Raises:
        TensorError: If `x` is not a matrix, or `points` is less than 2.
    """
    var s = x.shape()
    if len(s) != 2 or points < 2:
        raise TensorError(
            .shape, t"epps_pulley: samples of shape {s} at {points} points"
        )
    var step = (t_max - t_min) / Float64(points - 1)
    var ts = List[Float64](capacity=points)
    var normal = List[Float64](capacity=points)
    var weights = List[Float64](capacity=points)
    for i in range(points):
        var t = t_min + step * Float64(i)
        var phi = exp(-0.5 * t * t)
        ts.append(t)
        normal.append(phi)
        weights.append(phi * step * (0.5 if i in (0, points - 1) else 1.0))
    # In at least `float32`, also where autocast made `x` a 16-bit float.
    var dt = DT.float32 if x.dtype().is_half() else x.dtype()
    var at = x.device()
    var angle = x.unsqueeze(2) * Tensor.from_list(ts, [points], dt).to(at)
    var real = angle.cos().mean(0) - Tensor.from_list(normal, [points], dt).to(
        at
    )
    var imaginary = angle.sin().mean(0)
    var distance = real.square() + imaginary.square()
    return (distance * Tensor.from_list(weights, [points], dt).to(at)).sum(1)


@fieldwise_init
struct BCSTerms(Copyable):
    """The value of `BCS` and what it is made of, all scalars."""

    var loss: Tensor
    """The weighted sum, to minimize."""
    var bcs: Tensor
    """The mean Epps-Pulley statistic over directions and embeddings."""
    var invariance: Tensor
    """The mean squared difference of the two embeddings."""


struct BCS(Copyable, Stateful):
    """Batched characteristic slicing, eb_jepa's SIGReg loss of two
    embeddings of the same samples: `invariance + lmbd * bcs`.

    A distribution is a standard normal one exactly when its projection on
    every direction is. Each call projects the embeddings on new random
    directions and applies `epps_pulley()`.

    The directions depend only on the number of calls made, so that runs
    repeat; they are not PyTorch's directions. Add the loss to a
    `StateDict` for a resumed run to go on with the next ones. (eb_jepa
    starts over from the first.)
    """

    var slices: Int
    """The number of directions per call."""
    var lmbd: Float64
    """The weight of the normality term."""
    var _step: Tensor
    """The number of calls made: an `int64` scalar, to be saved."""

    def __init__(
        out self, slices: Int = 256, lmbd: Float64 = 10.0
    ) raises TensorError:
        """Creates the loss.

        Args:
            slices: The number of directions per call (defaults to 256).
            lmbd: The weight of the normality term (defaults to 10.0).

        Raises:
            TensorError: If `slices` is not positive.
        """
        if slices < 1:
            raise TensorError(.value, t"BCS: {slices} slices")
        self.slices = slices
        self.lmbd = lmbd
        self._step = Tensor.from_list([0.0], [], DT.int64)

    def __call__(
        mut self, z1: Tensor, z2: Tensor
    ) raises TensorError -> BCSTerms:
        """Computes the loss along the next directions.

        Args:
            z1: The embeddings of one view of each sample, `(N, D)`.
            z2: The embeddings of the other view, of the same shape.

        Returns:
            The loss and its terms.

        Raises:
            TensorError: If `z1` and `z2` are not matrices of the same shape.
        """
        if z1.ndim() != 2:
            raise TensorError(
                .shape, t"BCS: embeddings of shape {z1.shape()}, not (N, D)"
            )
        var step = self._step.item()
        var directions = random_directions(
            z1.shape()[1], self.slices, seed=Int(step)
        )
        var terms = self.along(z1, z2, directions.to(z1.device()))
        _ = self._step.assign(Tensor.from_list([step + 1.0], [], DT.int64))
        return terms^

    def along(
        self, z1: Tensor, z2: Tensor, directions: Tensor
    ) raises TensorError -> BCSTerms:
        """Computes the loss along given directions.

        Args:
            z1: The embeddings of one view of each sample, `(N, D)`.
            z2: The embeddings of the other view, of the same shape.
            directions: Unit vectors, the columns of a `(D, M)` matrix.

        Returns:
            The loss and its terms.

        Raises:
            TensorError: If the shapes do not fit.
        """
        var invariance = mse_loss(z1, z2)
        var bcs = (
            epps_pulley(z1.dot(directions)).mean()
            + epps_pulley(z2.dot(directions)).mean()
        ) * 0.5
        return BCSTerms(invariance + bcs * self.lmbd, bcs, invariance)

    def add_state(
        self, prefix: String, mut state: StateDict
    ) raises TensorError:
        """Adds the number of calls made.

        Args:
            prefix: The start of the names.
            state: The dictionary to add to.

        Raises:
            TensorError: If the name is taken.
        """
        state.add(join(prefix, "step"), self._step)


def random_directions(
    d: Int, count: Int, *, seed: Int
) raises TensorError -> Tensor:
    """Draws unit vectors uniformly.

    The generator behind `Tensor.rand` and the others is left as it was.

    Args:
        d: The dimension of the space.
        count: The number of vectors.
        seed: Determines the vectors.

    Returns:
        A realized `(d, count)` tensor whose columns are the vectors.

    Raises:
        TensorError: If the vectors cannot be computed.
    """
    var before = graph()[].rng_state
    Tensor.manual_seed(seed)
    var a = Tensor.randn(d, count)
    graph()[].rng_state = before
    # Realized here, so that no gradient is sought through the norm.
    return (a / a.square().sum(0, keepdim=True).sqrt()).realize()
