"""The model of eb_jepa's `image_jepa` example (`mojepa.image_jepa`).

A backbone turns an image into features, which are what training is for. A
projector maps them to the embeddings that the losses compare, and is
dropped afterwards.

```mojo
var model = ImageSSL(ResNet18())
var opt = LARS([ParamGroup(model.parameters(), 0.3, 1e-4)])
...
opt.zero_grad()
var terms = VICRegLoss(cov_coeff=80.0)(
    model(view1).projections, model(view2).projections
)
terms.loss.backward()
opt.step([terms.loss])
```
"""

from std.utils import Variant

from minigrad import Tensor, TensorError
from minigrad.nn import BatchNorm, Linear, Module, collect

from .resnet import Backbone, ResNet18
from .state import StateDict, Stateful, join
from .vit import VisionTransformer


struct AnyBackbone(Backbone, Movable):
    """A backbone whose kind is chosen at run time, from a setting.

    It behaves as the network it holds, down to the names of its tensors.
    """

    var _net: Variant[ResNet18, VisionTransformer]

    @implicit
    def __init__(out self, var net: ResNet18):
        """Holds a ResNet-18.

        Args:
            net: The network.
        """
        self._net = net^

    @implicit
    def __init__(out self, var net: VisionTransformer):
        """Holds a vision transformer.

        Args:
            net: The network.
        """
        self._net = net^

    def features_dim(self) -> Int:
        """Tells the size of a feature vector.

        Returns:
            The number of features.
        """
        if self._net.isa[ResNet18]():
            return self._net[ResNet18].features_dim()
        return self._net[VisionTransformer].features_dim()

    def __call__(self, x: Tensor) raises TensorError -> Tensor:
        """Computes the features of images.

        Args:
            x: The images, `(N, C, H, W)`.

        Returns:
            The features, `(N, features_dim())`.

        Raises:
            TensorError: If the shape of `x` does not fit.
        """
        if self._net.isa[ResNet18]():
            return self._net[ResNet18](x)
        return self._net[VisionTransformer](x)

    def parameters(self) -> List[Tensor]:
        """Lists the tensors for an optimizer.

        Returns:
            Those of the network.
        """
        if self._net.isa[ResNet18]():
            return self._net[ResNet18].parameters()
        return self._net[VisionTransformer].parameters()

    def add_state(
        self, prefix: String, mut state: StateDict
    ) raises TensorError:
        """Adds the tensors under the network's own names.

        Args:
            prefix: The start of the names.
            state: The dictionary to add to.

        Raises:
            TensorError: If a name is taken.
        """
        if self._net.isa[ResNet18]():
            self._net[ResNet18].add_state(prefix, state)
        else:
            self._net[VisionTransformer].add_state(prefix, state)


struct Projector(Copyable, Module, Stateful):
    """Three linear layers, the first two normalized and rectified."""

    var fc1: Linear
    """The first layer."""
    var bn1: BatchNorm
    """The normalization after it."""
    var fc2: Linear
    """The second layer."""
    var bn2: BatchNorm
    """The normalization after it."""
    var fc3: Linear
    """The last layer."""

    def __init__(
        out self, in_features: Int, hidden: Int, out_features: Int
    ) raises TensorError:
        """Draws the weights and biases as PyTorch does.

        Args:
            in_features: The size of the features.
            hidden: The size between the layers.
            out_features: The size of the embeddings.

        Raises:
            TensorError: If the layers cannot be allocated.
        """
        self.fc1 = Linear(in_features, hidden)
        self.bn1 = BatchNorm(hidden)
        self.fc2 = Linear(hidden, hidden)
        self.bn2 = BatchNorm(hidden)
        self.fc3 = Linear(hidden, out_features)

    def __call__(self, x: Tensor) raises TensorError -> Tensor:
        """Applies the layers.

        Args:
            x: The features, `(N, in_features)`.

        Returns:
            The embeddings, `(N, out_features)`.

        Raises:
            TensorError: If the shape of `x` does not fit.
        """
        var h = self.bn1(self.fc1(x)).relu()
        h = self.bn2(self.fc2(h)).relu()
        return self.fc3(h)

    def parameters(self) -> List[Tensor]:
        """Lists the tensors for an optimizer.

        Returns:
            The parameters, and the normalizations' running estimates.
        """
        return collect(self.fc1, self.bn1, self.fc2, self.bn2, self.fc3)

    def add_state(
        self, prefix: String, mut state: StateDict
    ) raises TensorError:
        """Adds the tensors, named by position as in PyTorch's
        `Sequential`, which counts the rectifiers.

        Args:
            prefix: The start of the names.
            state: The dictionary to add to.

        Raises:
            TensorError: If a name is taken.
        """
        state.add(join(prefix, "0"), self.fc1)
        state.add(join(prefix, "1"), self.bn1)
        state.add(join(prefix, "3"), self.fc2)
        state.add(join(prefix, "4"), self.bn2)
        state.add(join(prefix, "6"), self.fc3)


@fieldwise_init
struct ImageEmbedding(Copyable):
    """What `ImageSSL` computes for a batch of images."""

    var features: Tensor
    """The backbone's output, `(N, features_dim())`."""
    var projections: Tensor
    """The projector's output, for the loss."""


struct ImageSSL[B: Backbone & Movable & Deinitable](Module, Movable, Stateful):
    """A backbone and its projector.

    Parameters:
        B: The type of the backbone.
    """

    var backbone: Self.B
    """The network to be trained."""
    var projector: Optional[Projector]
    """The projector, or `None` to compare the features themselves."""

    def __init__(
        out self,
        var backbone: Self.B,
        proj_hidden_dim: Int = 2048,
        proj_output_dim: Int = 2048,
        *,
        use_projector: Bool = True,
    ) raises TensorError:
        """Creates a projector for a backbone.

        Args:
            backbone: The backbone.
            proj_hidden_dim: The size between the projector's layers (defaults
                to 2048).
            proj_output_dim: The size of the embeddings (defaults to 2048).
            use_projector: Whether to have a projector at all (defaults to
                `True`).

        Raises:
            TensorError: If the projector cannot be allocated.
        """
        self.projector = None
        if use_projector:
            self.projector = Projector(
                backbone.features_dim(), proj_hidden_dim, proj_output_dim
            )
        self.backbone = backbone^

    def __call__(self, x: Tensor) raises TensorError -> ImageEmbedding:
        """Embeds images.

        Args:
            x: The images, `(N, C, H, W)`.

        Returns:
            The features and their projections, the same tensor if there
            is no projector.

        Raises:
            TensorError: If the shape of `x` does not fit.
        """
        var features = self.backbone(x)
        if case .some(projector) = self.projector:
            return ImageEmbedding(features, projector(features))
        return ImageEmbedding(features, features)

    def parameters(self) -> List[Tensor]:
        """Lists the tensors for an optimizer.

        Returns:
            The parameters, and the normalizations' running estimates.
        """
        var out = self.backbone.parameters()
        if case .some(projector) = self.projector:
            out.extend(projector.parameters())
        return out^

    def add_state(
        self, prefix: String, mut state: StateDict
    ) raises TensorError:
        """Adds the tensors under `backbone` and `projector`.

        Args:
            prefix: The start of the names.
            state: The dictionary to add to.

        Raises:
            TensorError: If a name is taken.
        """
        state.add(join(prefix, "backbone"), self.backbone)
        if case .some(projector) = self.projector:
            state.add(join(prefix, "projector"), projector)
