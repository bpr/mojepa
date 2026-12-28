"""Residual networks: the ResNet-18 of eb_jepa's `image_jepa`, and the
small encoder of its `video_jepa` (`mojepa.resnet`)."""

from std.math import sqrt

from minigrad import Tensor, TensorError
from minigrad.nn import BatchNorm, Conv2d, Module, collect

from .state import StateDict, Stateful, join


struct Shortcut(Copyable, Module, Stateful):
    """The 1 x 1 convolution and normalization that fit a block's input to
    its output when their shapes differ."""

    var conv: Conv2d
    """The convolution, without a bias."""
    var norm: BatchNorm
    """Its normalization."""

    def __init__(
        out self,
        in_channels: Int,
        out_channels: Int,
        stride: Int,
        *,
        plain: Bool = False,
    ) raises TensorError:
        """Draws the weights as `BasicBlock` does.

        Args:
            in_channels: The channels of the input.
            out_channels: The channels of the output.
            stride: The factor by which height and width shrink.
            plain: Whether to draw them as PyTorch does by default.

        Raises:
            TensorError: If the layers cannot be allocated.
        """
        self.conv = _conv(in_channels, out_channels, 1, stride, plain)
        self.norm = BatchNorm(out_channels)

    def __call__(self, x: Tensor) raises TensorError -> Tensor:
        """Applies the layers.

        Args:
            x: The input, `(N, in_channels, H, W)`.

        Returns:
            The output, `(N, out_channels, H / stride, W / stride)`,
            rounded up.

        Raises:
            TensorError: If the shape of `x` does not fit.
        """
        return self.norm(self.conv(x))

    def parameters(self) -> List[Tensor]:
        """Lists the tensors for an optimizer.

        Returns:
            The parameters, and the normalization's running estimates.
        """
        var out = self.conv.parameters()
        out.extend(self.norm.parameters())
        return out^

    def add_state(
        self, prefix: String, mut state: StateDict
    ) raises TensorError:
        """Adds the tensors under torchvision's names, `0` and `1`.

        Args:
            prefix: The start of the names.
            state: The dictionary to add to.

        Raises:
            TensorError: If a name is taken.
        """
        state.add(join(prefix, "0"), self.conv)
        state.add(join(prefix, "1"), self.norm)


struct BasicBlock(Copyable, Module, Stateful):
    """Two 3 x 3 convolutions, normalized, added to the block's input."""

    var conv1: Conv2d
    """The first convolution, which applies the stride."""
    var bn1: BatchNorm
    """The normalization after it."""
    var conv2: Conv2d
    """The second convolution."""
    var bn2: BatchNorm
    """The normalization after it."""
    var downsample: Optional[Shortcut]
    """What the input passes through before it is added, or `None` if it
    already has the shape of the output."""
    var _shortcut_name: StaticString

    def __init__(
        out self,
        in_channels: Int,
        out_channels: Int,
        stride: Int = 1,
        *,
        plain: Bool = False,
    ) raises TensorError:
        """Draws the convolutions as torchvision does: normal, with
        variance `2 / (out_channels * kernel_size**2)`.

        Args:
            in_channels: The channels of the input.
            out_channels: The channels of the output.
            stride: The factor by which height and width shrink (defaults to 1).
            plain: Whether to be eb_jepa's `ResidualBlock` instead: the
                same layers, but drawn as PyTorch does by default, and
                with `downsample` named `shortcut`.

        Raises:
            TensorError: If the layers cannot be allocated.
        """
        self._shortcut_name = "shortcut" if plain else "downsample"
        self.conv1 = _conv(in_channels, out_channels, 3, stride, plain)
        self.bn1 = BatchNorm(out_channels)
        self.conv2 = _conv(out_channels, out_channels, 3, 1, plain)
        self.bn2 = BatchNorm(out_channels)
        self.downsample = None
        if stride != 1 or in_channels != out_channels:
            self.downsample = Shortcut(
                in_channels, out_channels, stride, plain=plain
            )

    def __call__(self, x: Tensor) raises TensorError -> Tensor:
        """Applies the block.

        Args:
            x: The input, `(N, in_channels, H, W)`.

        Returns:
            The output, `(N, out_channels, H / stride, W / stride)`,
            rounded up.

        Raises:
            TensorError: If the shape of `x` does not fit.
        """
        var h = self.bn1(self.conv1(x)).relu()
        h = self.bn2(self.conv2(h))
        if case .some(shortcut) = self.downsample:
            return (h + shortcut(x)).relu()
        return (h + x).relu()

    def parameters(self) -> List[Tensor]:
        """Lists the tensors for an optimizer.

        Returns:
            The parameters, and the normalizations' running estimates.
        """
        var out = self.conv1.parameters()
        out.extend(self.bn1.parameters())
        out.extend(self.conv2.parameters())
        out.extend(self.bn2.parameters())
        if case .some(shortcut) = self.downsample:
            out.extend(shortcut.parameters())
        return out^

    def add_state(
        self, prefix: String, mut state: StateDict
    ) raises TensorError:
        """Adds the tensors under torchvision's names, or eb_jepa's.

        Args:
            prefix: The start of the names.
            state: The dictionary to add to.

        Raises:
            TensorError: If a name is taken.
        """
        state.add(join(prefix, "conv1"), self.conv1)
        state.add(join(prefix, "bn1"), self.bn1)
        state.add(join(prefix, "conv2"), self.conv2)
        state.add(join(prefix, "bn2"), self.bn2)
        if case .some(shortcut) = self.downsample:
            state.add(join(prefix, self._shortcut_name), shortcut)


struct ResNet18(Backbone, Copyable):
    """ResNet-18 ([He et al.](https://arxiv.org/abs/1512.03385)) for small
    images, without its classifier.

    This is torchvision's `resnet18` with eb_jepa's changes for CIFAR-10:
    the first convolution is 3 x 3 with stride 1 and padding 2 (so a 32 x
    32 image becomes 34 x 34), and no pooling follows it.
    """

    var conv1: Conv2d
    """The first convolution."""
    var bn1: BatchNorm
    """The normalization after it."""
    var blocks: List[BasicBlock]
    """The eight blocks: torchvision's `layer1` to `layer4`, two each."""

    def __init__(
        out self, in_channels: Int = 3, width: Int = 64
    ) raises TensorError:
        """Draws the weights as torchvision and eb_jepa do.

        Args:
            in_channels: The channels of the images (defaults to 3).
            width: The channels of the first of the four stages; each later one
                has twice as many as the one before (defaults to 64).

        Raises:
            TensorError: If the layers cannot be allocated.
        """
        self.conv1 = Conv2d(in_channels, width, 3, padding=2, bias=False)
        self.bn1 = BatchNorm(width)
        var blocks = List[BasicBlock](capacity=8)
        var channels = width
        for stage in range(4):
            var wider = width << stage
            blocks.append(BasicBlock(channels, wider, 1 if stage == 0 else 2))
            blocks.append(BasicBlock(wider, wider))
            channels = wider
        self.blocks = blocks^

    def features_dim(self) -> Int:
        """Tells the size of a feature vector.

        Returns:
            Eight times the width: 512 by default.
        """
        return 8 * self.conv1.weight.shape()[0]

    def __call__(self, x: Tensor) raises TensorError -> Tensor:
        """Computes the features of images.

        Args:
            x: The images, `(N, in_channels, H, W)`.

        Returns:
            The features, `(N, features_dim())`: the last block's output,
            averaged over height and width.

        Raises:
            TensorError: If the shape of `x` does not fit.
        """
        var h = self.bn1(self.conv1(x)).relu()
        for block in self.blocks:
            h = block(h)
        return h.mean(2, 3)

    def parameters(self) -> List[Tensor]:
        """Lists the tensors for an optimizer.

        Returns:
            The parameters, and the normalizations' running estimates.
        """
        var out = self.conv1.parameters()
        out.extend(self.bn1.parameters())
        for block in self.blocks:
            out.extend(block.parameters())
        return out^

    def add_state(
        self, prefix: String, mut state: StateDict
    ) raises TensorError:
        """Adds the tensors under eb_jepa's names: torchvision's, within
        `backbone`.

        Args:
            prefix: The start of the names.
            state: The dictionary to add to.

        Raises:
            TensorError: If a name is taken.
        """
        var inner = join(prefix, "backbone")
        state.add(join(inner, "conv1"), self.conv1)
        state.add(join(inner, "bn1"), self.bn1)
        for i in range(len(self.blocks)):
            var name = String(t"layer{i // 2 + 1}.{i % 2}")
            state.add(join(inner, name), self.blocks[i])


struct ResNet5(Copyable, Module, Stateful):
    """The encoder of eb_jepa's `video_jepa`: a convolution and three
    residual blocks, which keep the height and width of a frame.

    eb_jepa's class can also shrink and average its output; no program of
    eb_jepa's asks it to.
    """

    var conv1: Conv2d
    """The first convolution."""
    var bn1: BatchNorm
    """The normalization after it."""
    var layer1: BasicBlock
    """The first block."""
    var layer2: BasicBlock
    """The second block, which doubles the channels."""
    var layer3: BasicBlock
    """The last block."""

    def __init__(
        out self, in_channels: Int, hidden: Int, out_channels: Int
    ) raises TensorError:
        """Draws the weights as PyTorch does by default.

        Args:
            in_channels: The channels of a frame.
            hidden: The channels after the first convolution.
            out_channels: The size of the representation of a pixel.

        Raises:
            TensorError: If the layers cannot be allocated.
        """
        self.conv1 = Conv2d(in_channels, hidden, 3, padding=1, bias=False)
        self.bn1 = BatchNorm(hidden)
        self.layer1 = BasicBlock(hidden, hidden, plain=True)
        self.layer2 = BasicBlock(hidden, 2 * hidden, plain=True)
        self.layer3 = BasicBlock(2 * hidden, out_channels, plain=True)

    def __call__(self, x: Tensor) raises TensorError -> Tensor:
        """Encodes frames.

        Args:
            x: The frames, `(N, in_channels, H, W)`.

        Returns:
            Their representations, `(N, out_channels, H, W)`.

        Raises:
            TensorError: If the shape of `x` does not fit.
        """
        var h = self.bn1(self.conv1(x)).relu()
        return self.layer3(self.layer2(self.layer1(h)))

    def parameters(self) -> List[Tensor]:
        """Lists the tensors for an optimizer.

        Returns:
            The parameters, and the normalizations' running estimates.
        """
        return collect(
            self.conv1, self.bn1, self.layer1, self.layer2, self.layer3
        )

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
        state.add(join(prefix, "bn1"), self.bn1)
        state.add(join(prefix, "layer1"), self.layer1)
        state.add(join(prefix, "layer2"), self.layer2)
        state.add(join(prefix, "layer3"), self.layer3)


trait Backbone(Module, Stateful):
    """A network from images to one feature vector each."""

    def features_dim(self) -> Int:
        """Tells the size of a feature vector.

        Returns:
            The number of features.
        """
        ...

    def __call__(self, x: Tensor) raises TensorError -> Tensor:
        """Computes the features of images.

        Args:
            x: The images, `(N, C, H, W)`.

        Returns:
            The features, `(N, features_dim())`.

        Raises:
            TensorError: If the shape of `x` does not fit.
        """
        ...


def _conv(
    in_channels: Int,
    out_channels: Int,
    kernel_size: Int,
    stride: Int,
    plain: Bool = False,
) raises TensorError -> Conv2d:
    """A convolution that keeps height and width but for its stride, with
    PyTorch's `kaiming_normal_(mode="fan_out", nonlinearity="relu")`, or
    its default weights if `plain`."""
    var conv = Conv2d(
        in_channels,
        out_channels,
        kernel_size,
        stride=stride,
        padding=kernel_size // 2,
        bias=False,
    )
    if plain:
        return conv^
    var fan_out = out_channels * kernel_size * kernel_size
    var std = sqrt(2.0 / Float64(fan_out))
    conv.weight = (
        (Tensor.randn(conv.weight.shape()) * std).contiguous().realize()
    )
    return conv^
