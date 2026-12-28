"""The vision transformers of eb_jepa's `image_jepa` (`mojepa.vit`).

A `VisionTransformer` cuts an image into square patches, maps each to a
vector, and lets the vectors attend to each other. One more vector, the
class token, is not from the image: what it has gathered after the last
block is the image's features.

```mojo
var model = ImageSSL(vit_s())
var embedding = model(images)  # (N, 3, 32, 32)
```

The layers, their initialization, and the names of their tensors are
torchvision's, so the state of its `VisionTransformer` loads here once its
classifier, `heads`, is left out.
"""

from std.math import sqrt

from minigrad import Tensor, TensorError
from minigrad.nn import Conv2d, LayerNorm, Linear, Module, collect

from .functional import gelu
from .nn import MultiheadAttention, trunc_normal
from .resnet import Backbone
from .state import StateDict, Stateful, join


struct EncoderBlock(Copyable, Module, Stateful):
    """Self-attention and then two linear layers, each applied to the
    normalized input and added to it."""

    var ln_1: LayerNorm
    """The normalization before the attention."""
    var self_attention: MultiheadAttention
    """The attention."""
    var ln_2: LayerNorm
    """The normalization before the linear layers."""
    var fc1: Linear
    """The first linear layer, followed by a GELU."""
    var fc2: Linear
    """The second linear layer."""

    def __init__(
        out self, hidden_dim: Int, num_heads: Int, mlp_dim: Int
    ) raises TensorError:
        """Draws the weights as torchvision does.

        Args:
            hidden_dim: The size of a token.
            num_heads: The number of attention heads.
            mlp_dim: The size between the linear layers.

        Raises:
            TensorError: If `num_heads` does not divide `hidden_dim`.
        """
        self.ln_1 = LayerNorm(hidden_dim, eps=1e-6)
        self.self_attention = MultiheadAttention(hidden_dim, num_heads)
        self.ln_2 = LayerNorm(hidden_dim, eps=1e-6)
        self.fc1 = _mlp_layer(hidden_dim, mlp_dim)
        self.fc2 = _mlp_layer(mlp_dim, hidden_dim)

    def __call__(self, x: Tensor) raises TensorError -> Tensor:
        """Applies the block.

        Args:
            x: The tokens, `(N, L, hidden_dim)`.

        Returns:
            The new tokens, of the same shape.

        Raises:
            TensorError: If the shape of `x` does not fit.
        """
        var h = x + self.self_attention(self.ln_1(x))
        return h + self.fc2(gelu(self.fc1(self.ln_2(h))))

    def parameters(self) -> List[Tensor]:
        """Lists the trained tensors.

        Returns:
            Those of each layer, in order.
        """
        return collect(
            self.ln_1, self.self_attention, self.ln_2, self.fc1, self.fc2
        )

    def add_state(
        self, prefix: String, mut state: StateDict
    ) raises TensorError:
        """Adds the tensors under torchvision's names.

        Args:
            prefix: The start of the names.
            state: The dictionary to add to.

        Raises:
            TensorError: If a name is taken.
        """
        state.add(join(prefix, "ln_1"), self.ln_1)
        state.add(join(prefix, "self_attention"), self.self_attention)
        state.add(join(prefix, "ln_2"), self.ln_2)
        # torchvision's `Sequential` counts the GELU and the dropout.
        state.add(join(prefix, "mlp.0"), self.fc1)
        state.add(join(prefix, "mlp.3"), self.fc2)


struct VisionTransformer(Backbone, Copyable):
    """A vision transformer
    ([Dosovitskiy et al.](https://arxiv.org/abs/2010.11929)) without its
    classifier.

    This is torchvision's `VisionTransformer`, but for dropout, which
    eb_jepa leaves at 0.
    """

    var image_size: Int
    """The height and width of an image."""
    var conv_proj: Conv2d
    """The map from a patch to its token: a convolution whose stride is
    its kernel size."""
    var class_token: Tensor
    """The first token of every image, `(1, 1, hidden_dim)`."""
    var pos_embedding: Tensor
    """What is added to each token to tell its place,
    `(1, 1 + patches, hidden_dim)`."""
    var blocks: List[EncoderBlock]
    """The blocks."""
    var ln: LayerNorm
    """The normalization after the last block."""

    def __init__(
        out self,
        image_size: Int,
        patch_size: Int,
        num_layers: Int,
        num_heads: Int,
        hidden_dim: Int,
        mlp_dim: Int,
        in_channels: Int = 3,
    ) raises TensorError:
        """Draws the weights as torchvision does.

        Args:
            image_size: The height and width of an image.
            patch_size: The height and width of a patch.
            num_layers: The number of blocks.
            num_heads: The attention heads of each.
            hidden_dim: The size of a token.
            mlp_dim: The size between the linear layers of a block.
            in_channels: The channels of the images (defaults to 3).

        Raises:
            TensorError: If `patch_size` does not divide `image_size`, or
                `num_heads` does not divide `hidden_dim`.
        """
        if patch_size < 1 or image_size % patch_size != 0:
            raise TensorError(
                .value,
                (
                    t"patches of size {patch_size} do not divide images of size"
                    t" {image_size}"
                ),
            )
        self.image_size = image_size
        self.conv_proj = _patch_layer(in_channels, hidden_dim, patch_size)
        self.class_token = Tensor.zeros(1, 1, hidden_dim).contiguous().realize()
        var side = image_size // patch_size
        self.pos_embedding = (
            (Tensor.randn(1, 1 + side * side, hidden_dim) * 0.02)
            .contiguous()
            .realize()
        )
        self.blocks = List[EncoderBlock](capacity=num_layers)
        for _ in range(num_layers):
            self.blocks.append(EncoderBlock(hidden_dim, num_heads, mlp_dim))
        self.ln = LayerNorm(hidden_dim, eps=1e-6)

    def features_dim(self) -> Int:
        """Tells the size of a feature vector.

        Returns:
            The size of a token.
        """
        return self.class_token.shape()[2]

    def __call__(self, x: Tensor) raises TensorError -> Tensor:
        """Computes the features of images.

        Args:
            x: The images, `(N, in_channels, image_size, image_size)`.

        Returns:
            The features, `(N, features_dim())`: the class token after the
            last block, normalized.

        Raises:
            TensorError: If the shape of `x` does not fit.
        """
        var shape = x.shape()
        if (
            len(shape) != 4
            or shape[2] != self.image_size
            or shape[3] != self.image_size
        ):
            raise TensorError(
                .shape,
                (
                    t"VisionTransformer: input {shape}, not images of size"
                    t" {self.image_size}"
                ),
            )
        var n = shape[0]
        var dim = self.features_dim()
        var patches = self.conv_proj(x).reshape(n, dim, -1).transpose(1, 2)
        var h = Tensor.cat([self.class_token.expand(n, 1, dim), patches], 1)
        h = h + self.pos_embedding
        for block in self.blocks:
            h = block(h)
        return self.ln(h.select(1, 0))

    def parameters(self) -> List[Tensor]:
        """Lists the trained tensors.

        Returns:
            Those of each layer, in order.
        """
        var out: List[Tensor] = [self.class_token]
        out.extend(self.conv_proj.parameters())
        out.append(self.pos_embedding)
        for block in self.blocks:
            out.extend(block.parameters())
        out.extend(self.ln.parameters())
        return out^

    def add_state(
        self, prefix: String, mut state: StateDict
    ) raises TensorError:
        """Adds the tensors under torchvision's names.

        Args:
            prefix: The start of the names.
            state: The dictionary to add to.

        Raises:
            TensorError: If a name is taken.
        """
        state.add(join(prefix, "class_token"), self.class_token)
        state.add(join(prefix, "conv_proj"), self.conv_proj)
        var encoder = join(prefix, "encoder")
        state.add(join(encoder, "pos_embedding"), self.pos_embedding)
        for i in range(len(self.blocks)):
            var name = String(t"layers.encoder_layer_{i}")
            state.add(join(encoder, name), self.blocks[i])
        state.add(join(encoder, "ln"), self.ln)


def vit_s(
    image_size: Int = 32, patch_size: Int = 8
) raises TensorError -> VisionTransformer:
    """Creates ViT-S, eb_jepa's `vit_s`: 12 blocks of 6 heads, with tokens
    of size 384.

    Args:
        image_size: The height and width of an image (defaults to 32).
        patch_size: The height and width of a patch (defaults to 8).

    Returns:
        The network, with new weights.

    Raises:
        TensorError: If `patch_size` does not divide `image_size`.
    """
    return VisionTransformer(image_size, patch_size, 12, 6, 384, 4 * 384)


def vit_b(
    image_size: Int = 32, patch_size: Int = 8
) raises TensorError -> VisionTransformer:
    """Creates ViT-B, eb_jepa's `vit_b`: 12 blocks of 12 heads, with tokens
    of size 768.

    Args:
        image_size: The height and width of an image (defaults to 32).
        patch_size: The height and width of a patch (defaults to 8).

    Returns:
        The network, with new weights.

    Raises:
        TensorError: If `patch_size` does not divide `image_size`.
    """
    return VisionTransformer(image_size, patch_size, 12, 12, 768, 4 * 768)


def _patch_layer(
    in_channels: Int, hidden_dim: Int, patch_size: Int
) raises TensorError -> Conv2d:
    """The map from patches to tokens with torchvision's initialization:
    a variance of one over the values in a patch, and biases of 0."""
    var layer = Conv2d(in_channels, hidden_dim, patch_size, stride=patch_size)
    var fan_in = in_channels * patch_size * patch_size
    layer.weight = trunc_normal(
        layer.weight.shape(), std=sqrt(1.0 / Float64(fan_in))
    )
    layer.bias = Tensor.zeros(hidden_dim).contiguous().realize()
    return layer^


def _mlp_layer(
    in_features: Int, out_features: Int
) raises TensorError -> Linear:
    """A layer with torchvision's initialization: `xavier_uniform_`, and
    biases that are nearly 0."""
    var layer = Linear(in_features, out_features)
    layer.weight = Tensor.glorot_uniform([out_features, in_features])
    layer.bias = (Tensor.randn(out_features) * 1e-6).contiguous().realize()
    return layer^
