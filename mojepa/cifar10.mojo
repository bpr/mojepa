"""CIFAR-10 and batches of it for training (`mojepa.cifar10`)."""

from minigrad import DT, Tensor, TensorError
from minigrad.runtime.pool import run_parallel

from .augment import Image, Random, random_view


comptime SIDE = 32
"""The height and width of an image."""
comptime IMAGE_BYTES = 3 * SIDE * SIDE
"""The size of an image."""


@fieldwise_init
struct Batch(Copyable):
    """Images and their classes."""

    var x: Tensor
    """Normalized images, `float32`, `(N, 3, 32, 32)`."""
    var labels: Tensor
    """Classes from 0 to 9, `int32`, `(N)`."""


@fieldwise_init
struct ViewBatch(Copyable):
    """Two random views of each of some images."""

    var view1: Tensor
    """The first views, normalized, `(N, 3, 32, 32)`."""
    var view2: Tensor
    """The second views."""
    var labels: Tensor
    """The images' classes, `int32`, `(N)`."""


struct Cifar10(Movable, Sized):
    """The training or test images of CIFAR-10.

    `tools/get_cifar10.sh` downloads the files this reads.
    """

    var images: List[UInt8]
    """The images, each as red, green, and blue planes."""
    var labels: List[UInt8]
    """The class of each image."""

    def __init__(
        out self, var images: List[UInt8], var labels: List[UInt8]
    ) raises TensorError:
        """Wraps images from elsewhere.

        Args:
            images: The images, 3072 bytes each.
            labels: The class of each image.

        Raises:
            TensorError: If the lengths do not fit, or a class is above 9.
        """
        if len(images) != len(labels) * IMAGE_BYTES:
            raise TensorError(
                .shape, t"Cifar10: {len(images)} bytes for {len(labels)} images"
            )
        for label in labels:
            if label > 9:
                raise TensorError(.value, t"Cifar10: class {label}")
        self.images = images^
        self.labels = labels^

    @staticmethod
    def load(
        directory: String, *, train: Bool, limit: Int = 0
    ) raises TensorError -> Self:
        """Reads the binary version of the dataset.

        Args:
            directory: Where the `.bin` files are.
            train: Whether to read the 50,000 training images, or the
                10,000 test images.
            limit: If positive, the number of images to keep, from the first
                (defaults to 0, for all).

        Returns:
            The images.

        Raises:
            TensorError: If a file is missing or damaged.
        """
        var names: List[String] = ["test_batch.bin"]
        if train:
            names = [String(t"data_batch_{i}.bin") for i in range(1, 6)]
        var images = List[UInt8]()
        var labels = List[UInt8]()
        for name in names:
            var path = String(t"{directory}/{name}")
            var bytes: List[UInt8]
            try:
                with open(path, "r") as f:
                    bytes = f.read_bytes()
            except e:
                raise TensorError(
                    .file,
                    (
                        t"cannot read {path} (tools/get_cifar10.sh downloads"
                        t" it): {e}"
                    ),
                )
            # Each record is a class and an image.
            if len(bytes) != 10000 * (1 + IMAGE_BYTES):
                raise TensorError(
                    .format, t"{path}: {len(bytes)} bytes, not 30730000"
                )
            for i in range(10000):
                if 0 < limit <= len(labels):
                    break
                var at = i * (1 + IMAGE_BYTES)
                labels.append(bytes[at])
                images.extend(Span(bytes)[at + 1 : at + 1 + IMAGE_BYTES])
        return Self(images^, labels^)

    def __len__(self) -> Int:
        """Counts the images.

        Returns:
            The number of images.
        """
        return len(self.labels)

    def image(self, i: Int) raises TensorError -> Image:
        """Copies an image out.

        Args:
            i: Its index.

        Returns:
            The image.

        Raises:
            TensorError: If there is no such image.
        """
        if not 0 <= i < len(self):
            raise TensorError(.index, t"Cifar10: image {i} of {len(self)}")
        var at = i * IMAGE_BYTES
        return Image(SIDE, SIDE, List(Span(self.images)[at : at + IMAGE_BYTES]))

    def batch(self, start: Int, end: Int) raises TensorError -> Batch:
        """Takes consecutive images as they are, for evaluation.

        Args:
            start: The index of the first.
            end: The index after the last.

        Returns:
            The images and their classes.

        Raises:
            TensorError: If the range is empty or not within the dataset.
        """
        if not 0 <= start < end <= len(self):
            raise TensorError(
                .index, t"Cifar10: images {start} to {end} of {len(self)}"
            )
        var writer = _Normalizer(end - start)
        var indices = List[Int](capacity=end - start)
        for i in range(start, end):
            writer.write(i - start, self.image(i))
            indices.append(i)
        return Batch(writer.out, self._labels(indices))

    def views(
        self, indices: List[Int], seed: Int, epoch: Int
    ) raises TensorError -> ViewBatch:
        """Makes two views of each of some images.

        A view depends on the image, `seed`, and `epoch`, and not on the
        other images of the batch, nor on the number of threads, which
        share the images among them.

        Args:
            indices: The images.
            seed: The run's seed.
            epoch: The epoch, which gives every pass new views.

        Returns:
            The views and the images' classes.

        Raises:
            TensorError: If `indices` is empty or has one that is out of range.
        """
        var n = len(indices)
        if n == 0:
            raise TensorError(.value, "Cifar10: views of no images")
        var images = List[Image](capacity=n)
        for i in indices:
            images.append(self.image(i))
        var jobs = List[_Views]()
        jobs.append(
            _Views(
                images^,
                [Random(seed, epoch, i) for i in indices],
                _Normalizer(n),
                _Normalizer(n),
                List[Bool](length=n, fill=False),
            )
        )
        # SAFETY: the tasks read `jobs` through an address, which does not
        # keep it alive: the last line does.
        run_parallel[_make_views](Int(jobs.unsafe_ptr()), n)
        for b in range(n):
            if not jobs[0].done[b]:
                raise TensorError(
                    .index, t"Cifar10: no views of image {indices[b]}"
                )
        var out = ViewBatch(
            jobs[0].first.out, jobs[0].second.out, self._labels(indices)
        )
        _ = jobs^
        return out^

    def order(self, seed: Int, epoch: Int) -> List[Int]:
        """Shuffles the images for an epoch.

        Args:
            seed: The run's seed.
            epoch: The epoch.

        Returns:
            Every index once, in random order.
        """
        var out = [i for i in range(len(self))]
        # A third seed, to share no numbers with the views.
        var random = Random(seed, epoch, -1)
        random.shuffle(out)
        return out^

    def _labels(self, indices: List[Int]) raises TensorError -> Tensor:
        var out = List[Float64](capacity=len(indices))
        for i in indices:
            out.append(Float64(self.labels[i]))
        return Tensor.from_list(out, [len(indices)], DT.int32)


@fieldwise_init
struct _Views(Movable):
    """A batch of views in the making. Each task has its own element of the
    lists and its own row of the tensors."""

    var images: List[Image]
    var random: List[Random]
    var first: _Normalizer
    var second: _Normalizer
    var done: List[Bool]


def _make_views(ctx: Int, i: Int):
    """Makes both views of image `i` of the `_Views` at `ctx`."""
    # SAFETY: `Cifar10.views` keeps the job alive until all tasks end.
    var job = MutPointer[_Views, MutUnsafeUntrackedOrigin](
        unsafe_from_address=ctx
    )
    ref image = job[].images[i]
    ref random = job[].random[i]
    try:
        job[].first.write(i, random_view(image, SIDE, random))
        job[].second.write(i, random_view(image, SIDE, random))
        job[].done[i] = True
    except:
        pass  # `done` tells: a task cannot raise.


struct _Normalizer(Movable):
    """Writes images into a batch, scaled to about mean 0 and variance 1."""

    var out: Tensor
    var data: MutPointer[Float32, MutUnsafeUntrackedOrigin]
    """The elements of `out`: tasks do not touch the tensor itself."""
    var table: List[Float32]
    """The result for each channel and value."""

    def __init__(out self, n: Int) raises TensorError:
        # eb_jepa's numbers, which are the usual ones for CIFAR-10.
        var mean: List[Float32] = [0.4914, 0.4822, 0.4465]
        var std: List[Float32] = [0.2023, 0.1994, 0.2010]
        var table = List[Float32](capacity=3 * 256)
        for c in range(3):
            for v in range(256):
                table.append((Float32(v) / 255.0 - mean[c]) / std[c])
        self.table = table^
        self.out = Tensor.empty([n, 3, SIDE, SIDE], DT.float32)
        # SAFETY: `out` is a new `float32` tensor, and this struct keeps it
        # alive.
        self.data = self.out.data_ptr().unsafe_bitcast[Float32]()

    def write(self, row: Int, image: Image):
        """Writes a 32 x 32 image as element `row` of the batch."""
        # SAFETY: `out` has room for `row`, which the callers count, and
        # an image has `IMAGE_BYTES` values.
        var p = self.data.unsafe_offset(row * IMAGE_BYTES)
        for i in range(IMAGE_BYTES):
            var c = i // (SIDE * SIDE)
            p.unsafe_offset(i)[] = self.table[256 * c + Int(image.pixels[i])]
