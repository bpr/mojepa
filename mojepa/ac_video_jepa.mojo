"""The networks and the losses of `ac_video_jepa` (`mojepa.ac_video_jepa`).

The model learns how a world changes when an agent acts in it. An encoder
turns each observation into one vector, its representation, and a recurrent
predictor computes the next representation from the current one and the
action. Planning then searches for actions that lead, in the predictor's
imagination, to the representation of a goal (`mojepa.planning`).

Four losses keep the representations from collapsing: those of VICReg, one
that asks consecutive representations to be close, and one that asks the
action between two consecutive representations to be recoverable from them.

These are `ImpalaEncoder`, `RNNPredictor`, `InverseDynamicsModel`, and
`VC_IDM_Sim_Regularizer` of `eb_jepa/architectures.py` and
`eb_jepa/losses.py`, and `MLPXYHead` of `eb_jepa/state_decoder.py`. eb_jepa
gives representations the shape of videos, `(B, D, T, 1, 1)`; here they are
`(B, T, D)`.
"""

from std.math import ceildiv

from minigrad import Tensor, TensorError
from minigrad.nn import Conv2d, LayerNorm, Linear, Module, collect

from .functional import max_pool2d, mse_loss
from .losses import covariance_loss, hinge_std_loss
from .nn import GRU, init_weights
from .rearrange import rearrange
from .state import StateDict, Stateful, join
from .video_jepa import MLPProjector


struct ImpalaBlock(Copyable, Module, Stateful):
    """Two convolutions around which the input is added."""

    var conv1: Conv2d
    """The first convolution."""
    var conv2: Conv2d
    """The second convolution."""

    def __init__(out self, channels: Int):
        """Draws the weights as PyTorch does by default.

        Args:
            channels: The channels of the input and the output.
        """
        self.conv1 = Conv2d(channels, channels, 3, padding=1)
        self.conv2 = Conv2d(channels, channels, 3, padding=1)

    def __call__(self, x: Tensor) raises TensorError -> Tensor:
        """Applies the block.

        Args:
            x: The input, `(N, channels, H, W)`.

        Returns:
            The output, of the same shape.

        Raises:
            TensorError: If the shape of `x` does not fit.
        """
        return (self.conv2(self.conv1(x).relu()) + x).relu()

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
        state.add(join(prefix, "conv1"), self.conv1)
        state.add(join(prefix, "conv2"), self.conv2)


struct ImpalaStack(Copyable, Module, Stateful):
    """A convolution, a pooling that halves height and width, and two
    residual blocks."""

    var initial_conv: Conv2d
    """The convolution that sets the number of channels."""
    var blocks: List[ImpalaBlock]
    """The residual blocks."""

    def __init__(out self, in_channels: Int, channels: Int):
        """Draws the weights as PyTorch does by default.

        Args:
            in_channels: The channels of the input.
            channels: The channels of the output.
        """
        self.initial_conv = Conv2d(in_channels, channels, 3, padding=1)
        self.blocks = [ImpalaBlock(channels), ImpalaBlock(channels)]

    def __call__(self, x: Tensor) raises TensorError -> Tensor:
        """Applies the layers.

        Args:
            x: The input, `(N, in_channels, H, W)`.

        Returns:
            The output, `(N, channels, ceil(H / 2), ceil(W / 2))`.

        Raises:
            TensorError: If the shape of `x` does not fit.
        """
        var h = max_pool2d(self.initial_conv(x), 3, stride=2, padding=1)
        for block in self.blocks:
            h = block(h)
        return h

    def parameters(self) -> List[Tensor]:
        """Lists the trained tensors.

        Returns:
            The weights and the biases.
        """
        var out = self.initial_conv.parameters()
        for block in self.blocks:
            out.extend(block.parameters())
        return out^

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
        state.add(join(prefix, "initial_conv"), self.initial_conv)
        for i in range(len(self.blocks)):
            state.add(join(prefix, String(t"blocks.{i}")), self.blocks[i])


struct ImpalaEncoder(Copyable, Module, Stateful):
    """The convolutional network of IMPALA
    ([Espeholt et al.](https://arxiv.org/abs/1802.01561)), which turns an
    image into one vector."""

    var stacks: List[ImpalaStack]
    """The convolutions, each stack at half the size of the one before."""
    var mlp: Linear
    """From the last feature map, flattened, to the representation."""
    var final_ln: LayerNorm
    """Normalizes the representation."""

    def __init__(
        out self,
        in_channels: Int,
        channels: List[Int],
        features: Int,
        *,
        side: Int,
    ) raises TensorError:
        """Draws the weights as PyTorch does by default.

        Args:
            in_channels: The channels of an image.
            channels: The channels of each stack.
            features: The size of the representation.
            side: The height and the width of an image.

        Raises:
            TensorError: If there are no stacks.
        """
        if len(channels) == 0:
            raise TensorError(.value, "ImpalaEncoder: no stacks")
        self.stacks = List[ImpalaStack](capacity=len(channels))
        var before = in_channels
        var size = side
        for c in channels:
            self.stacks.append(ImpalaStack(before, c))
            before = c
            size = ceildiv(size, 2)
        self.mlp = Linear(before * size * size, features)
        self.final_ln = LayerNorm(features)

    def __call__(self, x: Tensor) raises TensorError -> Tensor:
        """Represents images.

        Args:
            x: The images, `(N, in_channels, side, side)`.

        Returns:
            The representations, `(N, features)`.

        Raises:
            TensorError: If the shape of `x` does not fit.
        """
        var h = x
        for stack in self.stacks:
            h = stack(h)
        return self.final_ln(self.mlp(h.relu().flatten(1)))

    def parameters(self) -> List[Tensor]:
        """Lists the trained tensors.

        Returns:
            The weights and the biases, those of `final_ln` last.
        """
        var out = List[Tensor]()
        for stack in self.stacks:
            out.extend(stack.parameters())
        out.extend(self.mlp.parameters())
        out.extend(self.final_ln.parameters())
        return out^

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
        for i in range(len(self.stacks)):
            var name = String(t"stack_blocks.{i}")
            state.add(join(prefix, name), self.stacks[i])
        state.add(join(prefix, "mlp"), self.mlp)
        state.add(join(prefix, "final_ln"), self.final_ln)


struct InverseDynamics(Copyable, Module, Stateful):
    """Three linear layers that find the action between two consecutive
    representations."""

    var linear1: Linear
    """The first layer, on the two representations joined."""
    var linear2: Linear
    """The second layer."""
    var linear3: Linear
    """The last layer."""

    def __init__(
        out self, features: Int, hidden: Int, actions: Int
    ) raises TensorError:
        """Draws weights from a narrow normal distribution, with biases of
        0, as eb_jepa does.

        Args:
            features: The size of a representation.
            hidden: The size of the layers between.
            actions: The size of an action.

        Raises:
            TensorError: If the layers cannot be allocated.
        """
        self.linear1 = Linear(2 * features, hidden)
        self.linear2 = Linear(hidden, hidden)
        self.linear3 = Linear(hidden, actions)
        init_weights(self.linear1)
        init_weights(self.linear2)
        init_weights(self.linear3)

    def __call__(
        self, before: Tensor, after: Tensor
    ) raises TensorError -> Tensor:
        """Finds the actions.

        Args:
            before: Representations, `(..., features)`.
            after: Those one step later, of the same shape.

        Returns:
            The actions, `(..., actions)`.

        Raises:
            TensorError: If the shapes do not fit.
        """
        var both = Tensor.cat([before, after], before.ndim() - 1)
        return self.linear3(self.linear2(self.linear1(both).relu()).relu())

    def parameters(self) -> List[Tensor]:
        """Lists the trained tensors.

        Returns:
            The weights and the biases.
        """
        return collect(self.linear1, self.linear2, self.linear3)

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
        state.add(join(prefix, "model.0"), self.linear1)
        state.add(join(prefix, "model.2"), self.linear2)
        state.add(join(prefix, "model.4"), self.linear3)


@fieldwise_init
struct ActionLoss(Copyable):
    """The weights and options of the losses that prevent collapse, by
    default those of eb_jepa's `ac_video_jepa/cfgs/train.yaml`."""

    var std_coeff: Float64
    """The weight of the variance term."""
    var cov_coeff: Float64
    """The weight of the covariance term."""
    var sim_coeff: Float64
    """The weight of the similarity of consecutive representations."""
    var idm_coeff: Float64
    """The weight of the inverse dynamics term, which is 0 and not
    computed if this is."""
    var first_only: Bool
    """Whether variance and covariance are of the first representation of
    each video only, not of all."""

    def __init__(out self):
        """Creates the default settings."""
        self.std_coeff = 16.0
        self.cov_coeff = 8.0
        self.sim_coeff = 12.0
        self.idm_coeff = 1.0
        self.first_only = False


@fieldwise_init
struct ActionTerms(Copyable):
    """The value of `ActionJEPA.loss()` and what it is made of, all
    scalars."""

    var loss: Tensor
    """The sum to minimize."""
    var prediction: Tensor
    """The mean squared error of the predictions."""
    var variance: Tensor
    """`hinge_std_loss()` of the representations."""
    var covariance: Tensor
    """`covariance_loss()` of the representations."""
    var similarity: Tensor
    """The mean squared difference of consecutive representations."""
    var inverse: Tensor
    """The mean squared error of the actions that `InverseDynamics`
    finds."""


struct ActionJEPA(Copyable, Module, Stateful):
    """An encoder of observations, a predictor of the representation after
    an action, and the networks that only the losses use."""

    var encoder: ImpalaEncoder
    """From an observation to its representation."""
    var rnn: GRU
    """The predictor: its state is a representation, its input an action.
    `encoder.final_ln` normalizes what it predicts."""
    var inverse: InverseDynamics
    """Finds the action between two representations, for the loss."""
    var projector: Optional[MLPProjector]
    """Applied to representations before the variance and the covariance,
    if there is one."""

    def __init__(
        out self,
        *,
        in_channels: Int = 2,
        channels: List[Int] = [16, 32, 32],
        features: Int = 512,
        side: Int = 65,
        actions: Int = 2,
        inverse_hidden: Int = 256,
        project: Bool = False,
    ) raises TensorError:
        """Draws the weights as eb_jepa does.

        Args:
            in_channels: The channels of an observation (defaults to 2).
            channels: The channels of each of the encoder's stacks (defaults to
                `[16, 32, 32]`).
            features: The size of a representation (defaults to 512).
            side: The height and the width of an observation (defaults to 65).
            actions: The size of an action (defaults to 2).
            inverse_hidden: The size of `inverse`'s layers (defaults to 256).
            project: Whether to have a projector (defaults to `False`). Its
                layers have four times as many features.

        Raises:
            TensorError: If the layers cannot be allocated.
        """
        self.encoder = ImpalaEncoder(in_channels, channels, features, side=side)
        self.rnn = GRU(actions, features)
        self.inverse = InverseDynamics(features, inverse_hidden, actions)
        self.projector = None
        if project:
            self.projector = MLPProjector(
                [features, 4 * features, 4 * features]
            )

    def encode(self, video: Tensor) raises TensorError -> Tensor:
        """Represents every observation.

        Args:
            video: The observations, `(B, C, T, side, side)`.

        Returns:
            The representations, `(B, T, features)`.

        Raises:
            TensorError: If the shape of `video` does not fit.
        """
        var frames = self.encoder(rearrange(video, "b c t h w -> (b t) c h w"))
        return rearrange(frames, "(b t) d -> b t d", {"b": video.shape()[0]})

    def predict(
        self, state: Tensor, action: Tensor
    ) raises TensorError -> Tensor:
        """Predicts the representation after an action.

        Args:
            state: The representations before it, `(B, features)`.
            action: The actions, `(B, actions)`.

        Returns:
            The predictions, `(B, features)`.

        Raises:
            TensorError: If the shapes do not fit.
        """
        return self.encoder.final_ln(self.rnn.step(action, state))

    def unroll(
        self, state: Tensor, actions: Tensor
    ) raises TensorError -> Tensor:
        """Predicts the representation after each action of a sequence, from
        the prediction before it.

        Args:
            state: The representations before the first action,
                `(B, features)`.
            actions: The actions, `(B, actions, T)`.

        Returns:
            The predictions, `(B, T, features)`. Unlike eb_jepa's, they do
            not begin with `state`.

        Raises:
            TensorError: If the shapes do not fit, or `T` is 0.
        """
        var out = List[Tensor]()
        var h = state
        for t in range(actions.shape()[2]):
            h = self.predict(h, actions.select(2, t))
            out.append(h)
        return Tensor.stack(out, 1)

    def loss(
        self, video: Tensor, actions: Tensor, steps: Int, weights: ActionLoss
    ) raises TensorError -> ActionTerms:
        """Computes the training loss.

        Args:
            video: The observations, `(B, C, T, side, side)`.
            actions: The action after each of them, `(B, actions, T)`. The
                last leads to an observation that is not in `video`, and is
                not used.
            steps: How many steps ahead to predict, from the first
                observation only.
            weights: The weights of the terms.

        Returns:
            The loss and its terms.

        Raises:
            TensorError: If the shapes do not fit, or `steps` is not from 1 to
                `T - 1`.
        """
        var t = video.shape()[2]
        if not 1 <= steps < t:
            raise TensorError(
                .index, t"ActionJEPA: {steps} steps in {t} observations"
            )
        var states = self.encode(video)
        var before = states.slice(1, 0, t - 1)
        var after = states.slice(1, 1, t)

        var spread = states.select(1, 0) if weights.first_only else (
            states.flatten(0, 1)
        )
        if case .some(projector) = self.projector:
            # Of all representations, whose statistics normalize them.
            spread = projector(states.flatten(0, 1))
            if weights.first_only:
                spread = rearrange(
                    spread, "(b t) d -> b t d", {"b": video.shape()[0]}
                ).select(1, 0)
        var variance = hinge_std_loss(spread)
        var covariance = covariance_loss(spread)
        var similarity = mse_loss(after, before)
        var inverse = similarity.zeros_like()
        if weights.idm_coeff > 0.0:
            inverse = mse_loss(
                self.inverse(before, after),
                actions.slice(2, 0, t - 1).transpose(1, 2),
            )
        var prediction = mse_loss(
            self.unroll(states.select(1, 0), actions.slice(2, 0, steps)),
            states.slice(1, 1, steps + 1),
        )
        var loss = (
            prediction
            + variance * weights.std_coeff
            + covariance * weights.cov_coeff
            + similarity * weights.sim_coeff
            + inverse * weights.idm_coeff
        )
        return ActionTerms(
            loss, prediction, variance, covariance, similarity, inverse
        )

    def predictor_parameters(self) -> List[Tensor]:
        """Lists the tensors that a prediction uses.

        Returns:
            Those of `rnn`, then those of `encoder.final_ln`, which are
            also among `encoder.parameters()`.
        """
        return self.rnn.parameters() + self.encoder.final_ln.parameters()

    def parameters(self) -> List[Tensor]:
        """Lists the tensors for an optimizer, each once.

        Returns:
            The parameters, and the projector's running estimates.
        """
        var out = collect(self.encoder, self.rnn, self.inverse)
        if case .some(projector) = self.projector:
            out.extend(projector.parameters())
        return out^

    def add_state(
        self, prefix: String, mut state: StateDict
    ) raises TensorError:
        """Adds the tensors under eb_jepa's names.

        eb_jepa's checkpoints have `encoder.final_ln` twice, the second
        time as `predictor.final_ln`, and `strict=False` passes over that.

        Args:
            prefix: The start of the names.
            state: The dictionary to add to.

        Raises:
            TensorError: If a name is taken.
        """
        state.add(join(prefix, "encoder"), self.encoder)
        state.add(join(prefix, "predictor.rnn"), self.rnn)
        state.add(join(prefix, "regularizer.idm_loss_fn.idm"), self.inverse)
        if case .some(projector) = self.projector:
            state.add(join(prefix, "regularizer.projector"), projector)


struct PositionHead(Copyable, Module, Stateful):
    """Two linear layers that find where the agent is in a
    representation."""

    var linear1: Linear
    """The first layer."""
    var linear2: Linear
    """The second layer."""

    def __init__(out self, features: Int, hidden: Int = 512):
        """Draws the weights as PyTorch does by default.

        Args:
            features: The size of a representation.
            hidden: The size of the layer between (defaults to 512).
        """
        self.linear1 = Linear(features, hidden)
        self.linear2 = Linear(hidden, 2)

    def __call__(self, states: Tensor) raises TensorError -> Tensor:
        """Finds the positions.

        Args:
            states: The representations, `(..., features)`. Detach them to
                keep this from training the network behind them.

        Returns:
            The positions, `(..., 2)`, normalized as `Normalizer` does.

        Raises:
            TensorError: If the shape of `states` does not fit.
        """
        return self.linear2(self.linear1(states).relu())

    def parameters(self) -> List[Tensor]:
        """Lists the trained tensors.

        Returns:
            The weights and the biases.
        """
        return collect(self.linear1, self.linear2)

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
        state.add(join(prefix, "mlp.0"), self.linear1)
        state.add(join(prefix, "mlp.2"), self.linear2)
