"""The predictor of eb_jepa's `video_jepa` (`mojepa.unet`)."""

from minigrad import Tensor, TensorError
from minigrad.nn import BatchNorm, Conv2d, Module, collect

from .functional import interpolate_bilinear
from .nn import ConvTranspose2d
from .resnet import BasicBlock
from .state import StateDict, Stateful, join


struct ResUNet(Copyable, Module, Stateful):
    """A small U-Net ([Ronneberger et
    al.](https://arxiv.org/abs/1505.04597)) of residual blocks.

    Three blocks halve height and width in turn, and three transposed
    convolutions double them again. Each of those is joined by the features
    of the same size from the way down.
    """

    var conv1: Conv2d
    """The first convolution."""
    var bn1: BatchNorm
    """The normalization after it."""
    var enc1: BasicBlock
    """The block at full size."""
    var enc2: BasicBlock
    """The block that halves the size."""
    var enc3: BasicBlock
    """The block that divides it by 4."""
    var bott: BasicBlock
    """The block at the bottom, at an eighth of the size."""
    var up3: ConvTranspose2d
    """The first enlargement."""
    var dec3: BasicBlock
    """The block that joins it with the output of `enc3`."""
    var up2: ConvTranspose2d
    """The second enlargement."""
    var dec2: BasicBlock
    """The block that joins it with the output of `enc2`."""
    var up1: ConvTranspose2d
    """The last enlargement."""
    var dec1: BasicBlock
    """The block that joins it with the output of `enc1`."""
    var head: Conv2d
    """The 1 x 1 convolution that makes the output."""

    def __init__(
        out self, in_channels: Int, hidden: Int, out_channels: Int
    ) raises TensorError:
        """Draws the weights as PyTorch does by default.

        Args:
            in_channels: The channels of the input.
            hidden: The channels at full size. They double as the size
                halves.
            out_channels: The channels of the output.

        Raises:
            TensorError: If the layers cannot be allocated.
        """
        var h = hidden
        self.conv1 = Conv2d(in_channels, h, 3, padding=1, bias=False)
        self.bn1 = BatchNorm(h)
        self.enc1 = BasicBlock(h, h, plain=True)
        self.enc2 = BasicBlock(h, 2 * h, 2, plain=True)
        self.enc3 = BasicBlock(2 * h, 4 * h, 2, plain=True)
        self.bott = BasicBlock(4 * h, 8 * h, 2, plain=True)
        self.up3 = ConvTranspose2d(8 * h, 4 * h, 2, 2)
        self.dec3 = BasicBlock(8 * h, 4 * h, plain=True)
        self.up2 = ConvTranspose2d(4 * h, 2 * h, 2, 2)
        self.dec2 = BasicBlock(4 * h, 2 * h, plain=True)
        self.up1 = ConvTranspose2d(2 * h, h, 2, 2)
        self.dec1 = BasicBlock(2 * h, h, plain=True)
        self.head = Conv2d(h, out_channels, 1)

    def __call__(self, x: Tensor) raises TensorError -> Tensor:
        """Applies the network.

        Args:
            x: The input, `(N, in_channels, H, W)`.

        Returns:
            The output, `(N, out_channels, H, W)`.

        Raises:
            TensorError: If the shape of `x` does not fit.
        """
        var s1 = self.enc1(self.bn1(self.conv1(x)).relu())
        var s2 = self.enc2(s1)
        var s3 = self.enc3(s2)
        var h = self.up3(self.bott(s3))
        h = self.dec3(_join(h, s3))
        h = self.dec2(_join(self.up2(h), s2))
        h = self.dec1(_join(self.up1(h), s1))
        return self.head(h)

    def parameters(self) -> List[Tensor]:
        """Lists the tensors for an optimizer.

        Returns:
            The parameters, and the normalizations' running estimates.
        """
        var out = collect(
            self.conv1, self.bn1, self.enc1, self.enc2, self.enc3, self.bott
        )
        out.extend(
            collect(
                self.up3, self.dec3, self.up2, self.dec2, self.up1, self.dec1
            )
        )
        out.extend(self.head.parameters())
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
        state.add(join(prefix, "conv1"), self.conv1)
        state.add(join(prefix, "bn1"), self.bn1)
        state.add(join(prefix, "enc1"), self.enc1)
        state.add(join(prefix, "enc2"), self.enc2)
        state.add(join(prefix, "enc3"), self.enc3)
        state.add(join(prefix, "bott"), self.bott)
        state.add(join(prefix, "up3"), self.up3)
        state.add(join(prefix, "dec3"), self.dec3)
        state.add(join(prefix, "up2"), self.up2)
        state.add(join(prefix, "dec2"), self.dec2)
        state.add(join(prefix, "up1"), self.up1)
        state.add(join(prefix, "dec1"), self.dec1)
        state.add(join(prefix, "head"), self.head)


def _join(x: Tensor, skip: Tensor) raises TensorError -> Tensor:
    """The channels of `x`, resized if halving had to round, and then those
    of `skip`."""
    var s = skip.shape()
    return Tensor.cat([interpolate_bilinear(x, s[2], s[3]), skip], 1)
