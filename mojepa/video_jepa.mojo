"""The model of eb_jepa's `video_jepa` example (`mojepa.video_jepa`).

An encoder represents every frame of a video, and a predictor learns to
tell each representation from the two before it. Fed its own predictions,
it goes further into the future. Two losses train both: one for wrong
predictions, and one that keeps the representations from collapsing.

```mojo
var model = VideoJEPA()
var opt = AdamW([ParamGroup(model.parameters(), 1e-3)])
...
opt.zero_grad()
var terms = model.loss(video, steps=4, vc=VCLoss(10.0, 100.0))
terms.loss.backward()
opt.step([terms.loss])
```

`ImageDecoder` and `DetHead` are trained beside the model, on
representations they cannot influence, to show what is in them: the frame
itself, and where its digits are.
"""

from std.os import abort

from minigrad import Tensor, TensorError
from minigrad.nn import BatchNorm, Conv2d, Linear, Module, collect

from .functional import adaptive_avg_pool2d, mse_loss, per_frame
from .losses import VCLoss
from .nn import init_weights, trunc_normal
from .rearrange import rearrange
from .resnet import ResNet5
from .state import StateDict, Stateful, join
from .unet import ResUNet


comptime CONTEXT = 2
"""The number of frames a prediction is made from."""
comptime MAP_SIDE = 8
"""The height and width of a map of digit locations."""


struct MLPProjector(Copyable, Module, Stateful):
    """Linear layers with normalization and rectification between them, and
    no bias in the last: eb_jepa's `Projector`."""

    var linears: List[Linear]
    """The linear layers."""
    var norms: List[BatchNorm]
    """The normalization after each but the last."""

    def __init__(out self, sizes: List[Int]) raises TensorError:
        """Draws the weights and biases as PyTorch does.

        Args:
            sizes: The size of the input, then of each layer's output.

        Raises:
            TensorError: If there are fewer than 2 sizes.
        """
        var n = len(sizes)
        if n < 2:
            raise TensorError(.value, t"MLPProjector: {n} sizes")
        self.linears = List[Linear](capacity=n - 1)
        self.norms = List[BatchNorm](capacity=n - 2)
        for i in range(n - 2):
            self.linears.append(Linear(sizes[i], sizes[i + 1]))
            self.norms.append(BatchNorm(sizes[i + 1]))
        self.linears.append(Linear(sizes[n - 2], sizes[n - 1], bias=False))

    def __call__(self, x: Tensor) raises TensorError -> Tensor:
        """Applies the layers.

        Args:
            x: The input, `(N, sizes[0])`.

        Returns:
            The output, `(N, C)`, where `C` is the last size.

        Raises:
            TensorError: If the shape of `x` does not fit.
        """
        var h = x
        for i in range(len(self.norms)):
            h = self.norms[i](self.linears[i](h)).relu()
        return self.linears[len(self.norms)](h)

    def parameters(self) -> List[Tensor]:
        """Lists the tensors for an optimizer.

        Returns:
            The parameters, and the normalizations' running estimates.
        """
        var out = List[Tensor]()
        for i in range(len(self.norms)):
            out.extend(self.linears[i].parameters())
            out.extend(self.norms[i].parameters())
        out.extend(self.linears[len(self.norms)].parameters())
        return out^

    def add_state(
        self, prefix: String, mut state: StateDict
    ) raises TensorError:
        """Adds the tensors under eb_jepa's names: by position within
        `net`, counting the rectifiers.

        Args:
            prefix: The start of the names.
            state: The dictionary to add to.

        Raises:
            TensorError: If a name is taken.
        """
        for i in range(len(self.linears)):
            var name = String(t"net.{3 * i}")
            state.add(join(prefix, name), self.linears[i])
            if i < len(self.norms):
                name = String(t"net.{3 * i + 1}")
                state.add(join(prefix, name), self.norms[i])


@fieldwise_init
struct VideoTerms(Copyable):
    """The value of `VideoJEPA.loss()` and what it is made of, all
    scalars."""

    var loss: Tensor
    """The sum to minimize."""
    var prediction: Tensor
    """The mean squared error of the predictions, after projection."""
    var variance: Tensor
    """`hinge_std_loss()` of the projected representations."""
    var covariance: Tensor
    """`covariance_loss()` of the projected representations."""


struct VideoJEPA(Copyable, Module, Stateful):
    """An encoder of frames, a predictor of their representations, and the
    projector that comes before the losses."""

    var encoder: ResNet5
    """From a frame to a representation of the same height and width."""
    var predictor: ResUNet
    """From two consecutive representations to the next."""
    var projector: MLPProjector
    """Applied to each pixel's representation before the losses."""

    def __init__(
        out self,
        *,
        hidden: Int = 32,
        features: Int = 16,
        predictor_hidden: Int = 32,
        in_channels: Int = 1,
    ) raises TensorError:
        """Draws the weights as PyTorch does by default.

        Args:
            hidden: The channels at the start of the encoder (defaults to 32).
            features: The size of the representation of a pixel (defaults to
                16). The projector's layers have four times as many.
            predictor_hidden: The channels at the start of the predictor
                (defaults to 32).
            in_channels: The channels of a frame (defaults to 1).

        Raises:
            TensorError: If the layers cannot be allocated.
        """
        self.encoder = ResNet5(in_channels, hidden, features)
        self.predictor = ResUNet(CONTEXT * features, predictor_hidden, features)
        self.projector = MLPProjector([features, 4 * features, 4 * features])

    def encode(self, video: Tensor) raises TensorError -> Tensor:
        """Represents every frame.

        Args:
            video: The videos, `(B, C, T, H, W)`.

        Returns:
            The representations, `(B, features, T, H, W)`.

        Raises:
            TensorError: If the shape of `video` does not fit.
        """
        return per_frame(
            lambda (x: Tensor) raises TensorError {imm} -> Tensor: self.encoder(
                x
            ),
            video,
        )

    def predict(self, states: Tensor) raises TensorError -> Tensor:
        """Predicts the representation after each two consecutive ones.

        Args:
            states: The representations, `(B, features, T, H, W)`.

        Returns:
            The predictions of frames 2 to `T`, counted from 0, of shape
            `(B, features, T - 1, H, W)`. The last is of a frame that is
            not in `states`.

        Raises:
            TensorError: If there are fewer than 2 frames.
        """
        var t = states.shape()[2]
        if t < CONTEXT:
            raise TensorError(
                .value, t"VideoJEPA: a prediction from {t} frames"
            )
        var pairs = Tensor.cat(
            [states.slice(2, 0, t - 1), states.slice(2, 1, t)], 1
        )
        return per_frame(
            lambda (x: Tensor) raises TensorError {
                imm
            } -> Tensor: self.predictor(x),
            pairs,
        )

    def unroll(
        self, states: Tensor, steps: Int
    ) raises TensorError -> List[Tensor]:
        """Predicts further and further ahead, for all frames at once.

        The first step predicts each frame from the two before it. Each
        later step predicts it from the predictions of the step before,
        with the true frames 0 and 1 where there is none. So in step `s`,
        counted from 0, frame `t` is predicted from frames up to
        `max(t - 1 - s, 1)`.

        Args:
            states: The representations of whole videos,
                `(B, features, T, H, W)`.
            steps: The number of steps.

        Returns:
            Each step's predictions of frames 2 to `T - 1`, of shape
            `(B, features, T - 2, H, W)`.

        Raises:
            TensorError: If `T` is less than 3.
        """
        var t = states.shape()[2]
        if t <= CONTEXT:
            raise TensorError(
                .value, t"VideoJEPA: {t} frames leave none to predict"
            )
        var out = List[Tensor](capacity=steps)
        var before = states
        for _ in range(steps):
            var predicted = self.predict(before).slice(2, 0, t - CONTEXT)
            out.append(predicted)
            before = _with_context(states, predicted)
        return out^

    def loss(
        self, video: Tensor, steps: Int, vc: VCLoss
    ) raises TensorError -> VideoTerms:
        """Computes the training loss.

        Args:
            video: The videos, `(B, C, T, H, W)`.
            steps: How many steps ahead to predict. The prediction loss is
                the average over the steps.
            vc: The loss that prevents collapse.

        Returns:
            The loss and its terms.

        Raises:
            TensorError: If the shape of `video` does not fit, or `steps` is not
                positive.
        """
        if steps < 1:
            raise TensorError(.value, t"VideoJEPA: {steps} steps")
        var states = self.encode(video)
        var spread = vc(self._project(states))
        var prediction: Optional[Tensor] = None
        for predicted in self.unroll(states, steps):
            # The two true frames add no error, but they count in the mean
            # and in the projector's statistics, as in eb_jepa.
            var error = mse_loss(
                self._project(states),
                self._project(_with_context(states, predicted)),
            )
            if case .some(sum) = prediction:
                prediction = sum + error
            else:
                prediction = error
        guard case .some(total) = prediction else:
            abort("VideoJEPA: `unroll()` gives one prediction per step")
        var mean = total * (1.0 / Float64(steps))
        return VideoTerms(
            spread.loss + mean, mean, spread.variance, spread.covariance
        )

    def _project(self, states: Tensor) raises TensorError -> Tensor:
        """Projects the representation of every pixel of every frame."""
        return self.projector(rearrange(states, "b c t h w -> (b t h w) c"))

    def parameters(self) -> List[Tensor]:
        """Lists the tensors for an optimizer.

        Returns:
            The parameters, and the normalizations' running estimates.
        """
        return collect(self.encoder, self.predictor, self.projector)

    def add_state(
        self, prefix: String, mut state: StateDict
    ) raises TensorError:
        """Adds the tensors under eb_jepa's names.

        eb_jepa's checkpoints have the encoder and the projector twice,
        the second time as `action_encoder` and `predcost.proj`. Load one
        with `strict=False` to pass over those.

        Args:
            prefix: The start of the names.
            state: The dictionary to add to.

        Raises:
            TensorError: If a name is taken.
        """
        state.add(join(prefix, "encoder"), self.encoder)
        state.add(join(prefix, "predictor.predictor"), self.predictor)
        state.add(join(prefix, "regularizer.proj"), self.projector)


struct ImageDecoder(Copyable, Module, Stateful):
    """Two convolutions that make a frame from its representation."""

    var conv1: Conv2d
    """The first convolution."""
    var conv2: Conv2d
    """The second convolution."""

    def __init__(
        out self, features: Int, out_channels: Int = 1, hidden: Int = 16
    ) raises TensorError:
        """Draws weights from a narrow normal distribution, with biases of
        0, as eb_jepa does.

        Args:
            features: The size of the representation of a pixel.
            out_channels: The channels of a frame (defaults to 1).
            hidden: The channels between the convolutions (defaults to 16).

        Raises:
            TensorError: If the layers cannot be allocated.
        """
        self.conv1 = Conv2d(features, hidden, 3, padding=1)
        self.conv2 = Conv2d(hidden, out_channels, 3, padding=1)
        init_weights(self.conv1)
        init_weights(self.conv2)

    def __call__(self, states: Tensor) raises TensorError -> Tensor:
        """Reconstructs every frame.

        Args:
            states: The representations, `(B, features, T, H, W)`. Detach
                them to keep this from training the network behind them.

        Returns:
            The frames, `(B, out_channels, T, H, W)`.

        Raises:
            TensorError: If the shape of `states` does not fit.
        """
        return per_frame(
            lambda (x: Tensor) raises TensorError {imm} -> Tensor: self.conv2(
                self.conv1(x).relu()
            ),
            states,
        )

    def parameters(self) -> List[Tensor]:
        """Lists the trained tensors.

        Returns:
            The weights and the biases.
        """
        return collect(self.conv1, self.conv2)

    def add_state(
        self, prefix: String, mut state: StateDict
    ) raises TensorError:
        """Adds the tensors under eb_jepa's names.

        Args:
            prefix: The start of the names.
            state: The dictionary to add to.

        Raises:
            TensorError: If a name is taken.
        """
        state.add(join(prefix, "net.0"), self.conv1)
        state.add(join(prefix, "net.2"), self.conv2)


struct DetHead(Copyable, Module, Stateful):
    """Two convolutions that find the digits in a frame, on a map of 8 x 8
    cells.

    In eb_jepa they are 3-dimensional with a kernel 1 frame deep, which is
    the same as 2-dimensional ones on every frame. The weights keep that
    shape.
    """

    var weight1: Tensor
    """The first filters, `(hidden, features, 1, 3, 3)`."""
    var bias1: Tensor
    """The first biases, `(hidden)`."""
    var weight2: Tensor
    """The second filters, `(1, hidden, 1, 3, 3)`."""
    var bias2: Tensor
    """The second bias, `(1)`."""

    def __init__(out self, features: Int, hidden: Int) raises TensorError:
        """Draws weights from a narrow normal distribution, with biases of
        0, as eb_jepa does.

        Args:
            features: The size of the representation of a pixel.
            hidden: The channels between the convolutions.

        Raises:
            TensorError: If the tensors cannot be allocated.
        """
        self.weight1 = trunc_normal([hidden, features, 1, 3, 3], 0.02)
        self.bias1 = Tensor.zeros(hidden).contiguous().realize()
        self.weight2 = trunc_normal([1, hidden, 1, 3, 3], 0.02)
        self.bias2 = Tensor.zeros(1).contiguous().realize()

    def logits(self, states: Tensor) raises TensorError -> Tensor:
        """Scores every cell of every frame.

        Args:
            states: The representations, `(B, features, T, H, W)`. Detach
                them to keep this from training the network behind them.

        Returns:
            The scores before the sigmoid, `(B, T, 8, 8)`.

        Raises:
            TensorError: If the shape of `states` does not fit.
        """

        def score(x: Tensor) raises TensorError {imm} -> Tensor:
            var h = adaptive_avg_pool2d(x, MAP_SIDE, MAP_SIDE)
            h = _conv(h, self.weight1, self.bias1).relu()
            return _conv(h, self.weight2, self.bias2)

        return per_frame(score, states).squeeze(1)

    def __call__(self, states: Tensor) raises TensorError -> Tensor:
        """Computes the probability of a digit in each cell.

        Args:
            states: The representations, `(B, features, T, H, W)`.

        Returns:
            The probabilities, `(B, T, 8, 8)`.

        Raises:
            TensorError: If the shape of `states` does not fit.
        """
        return self.logits(states).sigmoid()

    def parameters(self) -> List[Tensor]:
        """Lists the trained tensors.

        Returns:
            The weights and the biases.
        """
        return [self.weight1, self.bias1, self.weight2, self.bias2]

    def add_state(
        self, prefix: String, mut state: StateDict
    ) raises TensorError:
        """Adds the tensors under eb_jepa's names.

        Args:
            prefix: The start of the names.
            state: The dictionary to add to.

        Raises:
            TensorError: If a name is taken.
        """
        state.add(join(prefix, "head.0.0.weight"), self.weight1)
        state.add(join(prefix, "head.0.0.bias"), self.bias1)
        state.add(join(prefix, "head.0.2.weight"), self.weight2)
        state.add(join(prefix, "head.0.2.bias"), self.bias2)


def _with_context(
    states: Tensor, predicted: Tensor
) raises TensorError -> Tensor:
    """The predictions, after the true frames they started from."""
    return Tensor.cat([states.slice(2, 0, CONTEXT), predicted], 2)


def _conv(x: Tensor, weight: Tensor, bias: Tensor) raises TensorError -> Tensor:
    """Convolves images with 3-dimensional filters 1 frame deep."""
    return x.conv2d(weight.squeeze(2), bias, padding=1)
