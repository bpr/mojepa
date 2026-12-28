"""Moving MNIST, and batches of it (`mojepa.moving_mnist`).

The dataset ([Srivastava et al.](https://arxiv.org/abs/1502.04681)) is
10,000 videos of 20 frames, 64 x 64 pixels each, in which two handwritten
digits move and bounce off the edges. As in eb_jepa, each is cut into two
clips of 10 frames, and the clips of 1,000 videos are kept for validation:
the same ones, which NumPy's generator chose.
"""

from std.memory import ArcPointer

from minigrad import DT, Tensor, TensorError
from minigrad.runtime.pool import run_parallel

from .augment import Random
from .video_jepa import MAP_SIDE


comptime FRAME_SIDE = 64
"""The height and width of a frame."""
comptime FRAME_BYTES = FRAME_SIDE * FRAME_SIDE
"""The size of a frame."""
comptime SPLIT_SEED = 2025
"""The seed with which eb_jepa chooses the validation videos."""


@fieldwise_init
struct VideoBatch(Copyable):
    """Clips, and where their digits are."""

    var video: Tensor
    """The frames, `float32` in [0, 1], `(B, 1, T, 64, 64)`."""
    var digits: Tensor
    """1 in the cells that hold the center of a digit and 0 in the others,
    `float32`, `(B, T, 8, 8)`."""


struct Videos(Movable):
    """The content of the dataset's file."""

    var pixels: List[UInt8]
    """Every pixel: the first frame of every video, then the second, and
    so on."""
    var frames: Int
    """The frames per video."""
    var count: Int
    """The number of videos."""

    def __init__(
        out self, var pixels: List[UInt8], frames: Int, count: Int
    ) raises TensorError:
        """Wraps pixels from elsewhere.

        Args:
            pixels: The pixels, `(frames, count, 64, 64)`.
            frames: The frames per video.
            count: The number of videos.

        Raises:
            TensorError: If the lengths do not fit, or `frames` is odd.
        """
        if len(pixels) != frames * count * FRAME_BYTES or frames % 2 != 0:
            raise TensorError(
                .shape,
                (
                    t"Videos: {len(pixels)} pixels for {count} videos of"
                    t" {frames} frames"
                ),
            )
        self.pixels = pixels^
        self.frames = frames
        self.count = count

    @staticmethod
    def load(path: String) raises TensorError -> Self:
        """Reads the dataset's file.

        Args:
            path: A file in NumPy's `.npy` format, of bytes, with the
                dimensions frame, video, row, and column.

        Returns:
            The videos.

        Raises:
            TensorError: If the file cannot be read, or is not a version 1
                `.npy` file of 64 x 64 frames of bytes, as large as its header
                says.
        """
        try:
            return Self._load(path)
        except e:
            raise TensorError(
                e.kind,
                (
                    t"cannot read {path} (tools/get_moving_mnist.sh downloads"
                    t" it): {e}"
                ),
            )

    @staticmethod
    def _load(path: String) raises TensorError -> Self:
        """`load`, without the path in its errors."""
        with open(path, "r") as f:
            # "\x93NUMPY", the version (1.0), and the length of a
            # Python dictionary that describes the array.
            var start = f.read_bytes(10)
            if (
                len(start) != 10
                or start[0] != 0x93
                or start[1] != 0x4E
                or start[6] != 1
            ):
                raise TensorError(.format, "not a version 1 .npy file")
            var length = Int(start[8]) + 256 * Int(start[9])
            var header = f.read(length)
            if (
                "'descr': '|u1'" not in header
                or "'fortran_order': False" not in header
            ):
                raise TensorError(.format, t"not bytes in C order: {header}")
            var shape = _shape(header)
            if (
                len(shape) != 4
                or shape[2] != FRAME_SIDE
                or shape[3] != FRAME_SIDE
            ):
                raise TensorError(.format, t"not 64 x 64 videos: {header}")
            var size = shape[0] * shape[1] * FRAME_BYTES
            # One buffer, filled in place: the file is 800 MB.
            var pixels = List[UInt8](length=size, fill=0)
            var got = 0
            while got < size:
                var n = f.read(Span(pixels)[got:])
                if n == 0:
                    raise TensorError(.format, t"{got} pixels, not {size}")
                got += n
            return Self(pixels^, shape[0], shape[1])

    def offset(self, video: Int, t: Int) -> Int:
        """Tells where a frame is.

        Args:
            video: The index of the video.
            t: The index of the frame in it.

        Returns:
            The index in `pixels` of the first of the frame's 4096 pixels,
            which are in rows.
        """
        return (t * self.count + video) * FRAME_BYTES


struct MovingMnist(Movable, Sized):
    """The training or validation clips of Moving MNIST.

    `tools/get_moving_mnist.sh` downloads the file this reads.
    """

    var videos: ArcPointer[Videos]
    """The dataset, shared by both parts."""
    var clips: List[Int]
    """Twice the index of each clip's video, plus 1 for its second half."""

    def __init__(
        out self, videos: ArcPointer[Videos], var clips: List[Int]
    ) raises TensorError:
        """Selects clips.

        Args:
            videos: The dataset.
            clips: Twice the index of each clip's video, plus 1 for its
                second half.

        Raises:
            TensorError: If there is no such clip.
        """
        for clip in clips:
            if not 0 <= clip < 2 * videos[].count:
                raise TensorError(.index, t"MovingMnist: clip {clip}")
        self.videos = videos
        self.clips = clips^

    def __len__(self) -> Int:
        """Counts the clips.

        Returns:
            The number of clips.
        """
        return len(self.clips)

    def frames(self) -> Int:
        """Tells the length of a clip.

        Returns:
            The number of frames.
        """
        return self.videos[].frames // 2

    def batch(self, indices: List[Int]) raises TensorError -> VideoBatch:
        """Takes some clips.

        Threads share the clips among them. The result does not depend on
        their number.

        Args:
            indices: Which ones.

        Returns:
            The clips and their maps of digits.

        Raises:
            TensorError: If `indices` is empty or has one that is out of range.
        """
        var b = len(indices)
        var t = self.frames()
        if b == 0:
            raise TensorError(.value, "MovingMnist: a batch of no clips")
        var clips = List[Int](capacity=b)
        for i in indices:
            if not 0 <= i < len(self):
                raise TensorError(
                    .index, t"MovingMnist: clip {i} of {len(self)}"
                )
            clips.append(self.clips[i])
        var video = Tensor.empty([b, 1, t, FRAME_SIDE, FRAME_SIDE], DT.float32)
        var digits = Tensor.empty([b, t, MAP_SIDE, MAP_SIDE], DT.float32)
        var jobs = List[_Clips]()
        # SAFETY: both tensors are new and hold `float32`, and `out` keeps
        # them alive until the tasks are done.
        jobs.append(
            _Clips(
                self.videos,
                clips^,
                video.data_ptr().unsafe_bitcast[Float32](),
                digits.data_ptr().unsafe_bitcast[Float32](),
                List[Bool](length=b, fill=False),
            )
        )
        # SAFETY: the tasks read `jobs` through an address, which does not
        # keep it alive: the last line does.
        run_parallel[_copy_clip](Int(jobs.unsafe_ptr()), b)
        for i in range(b):
            if not jobs[0].done[i]:
                raise TensorError(
                    .index, t"MovingMnist: clip {indices[i]} was not copied"
                )
        var out = VideoBatch(video, digits)
        _ = jobs^
        return out^

    def order(self, seed: Int, epoch: Int) -> List[Int]:
        """Shuffles the clips for an epoch.

        Args:
            seed: The run's seed.
            epoch: The epoch.

        Returns:
            Every index once, in random order.
        """
        var out = [i for i in range(len(self))]
        var random = Random(seed, epoch)
        random.shuffle(out)
        return out^


@fieldwise_init
struct _Clips(Movable):
    """A batch in the making. Each task has its own element of `clips` and
    `done`, and its own rows of the tensors."""

    var videos: ArcPointer[Videos]
    var clips: List[Int]
    var video: MutPointer[Float32, MutUnsafeUntrackedOrigin]
    """The elements of the batch's `video`: tasks do not touch the tensors
    themselves."""
    var digits: MutPointer[Float32, MutUnsafeUntrackedOrigin]
    """The elements of its `digits`."""
    var done: List[Bool]


def _copy_clip(ctx: Int, i: Int):
    """Writes clip `i` of the `_Clips` at `ctx`, and its maps of digits."""
    # SAFETY: `MovingMnist.batch` keeps the job alive until all tasks end.
    var job = MutPointer[_Clips, MutUnsafeUntrackedOrigin](
        unsafe_from_address=ctx
    )
    ref videos = job[].videos[]
    var clip = job[].clips[i]
    var t = videos.frames // 2
    try:
        for j in range(t):
            var at = videos.offset(clip // 2, clip % 2 * t + j)
            var frame = Span(videos.pixels)[at : at + FRAME_BYTES]
            # SAFETY: the tensors have room for `t` frames and maps of each
            # clip.
            var row = job[].video.unsafe_offset((i * t + j) * FRAME_BYTES)
            for k in range(FRAME_BYTES):
                row.unsafe_offset(k)[] = Float32(frame[k]) / 255.0
            var cells = digit_map(frame)
            var map = job[].digits.unsafe_offset((i * t + j) * len(cells))
            for k in range(len(cells)):
                map.unsafe_offset(k)[] = Float32(Int(cells[k]))
        job[].done[i] = True
    except:
        pass  # `done` tells: a task cannot raise.


@fieldwise_init
struct MovingMnistSplit(Movable):
    """Both parts of the dataset."""

    var train: MovingMnist
    """The clips to train on: 18,000."""
    var validation: MovingMnist
    """The clips to evaluate on: 2,000."""


def split_videos(
    var videos: Videos,
    validation: Int = 1000,
    *,
    train_limit: Int = 0,
    validation_limit: Int = 0,
) raises TensorError -> MovingMnistSplit:
    """Divides the dataset as eb_jepa does.

    Args:
        videos: The dataset.
        validation: The number of videos to keep for validation (defaults to
            1000).
        train_limit: If positive, the number of training clips to keep (defaults
            to 0, for all).
        validation_limit: If positive, the number of validation clips to keep
            (defaults to 0, for all).

    Returns:
        The parts.

    Raises:
        TensorError: If there are not more than `validation` videos.
    """
    var n = videos.count
    if not 0 <= validation < n:
        raise TensorError(.value, t"split_videos: {validation} of {n} videos")
    var train = List[Int](capacity=2 * (n - validation))
    var kept = List[Int](capacity=2 * validation)
    var order = numpy_permutation(n, SPLIT_SEED)
    for i in range(n):
        ref part = kept if i < validation else train
        part.append(2 * order[i])
        part.append(2 * order[i] + 1)
    if 0 < train_limit < len(train):
        train.shrink(train_limit)
    if 0 < validation_limit < len(kept):
        kept.shrink(validation_limit)
    var shared = ArcPointer(videos^)
    return MovingMnistSplit(
        MovingMnist(shared, train^), MovingMnist(shared, kept^)
    )


def digit_map(frame: Span[UInt8, _]) raises TensorError -> List[Bool]:
    """Finds the digits in a frame.

    Pixels brighter than halfway between the darkest and the brightest are
    grouped into connected shapes, diagonal neighbors included. The center
    of each shape's bounding box marks a cell of the map. A shape within a
    hole of another does not count. These are eb_jepa's labels, for which
    it uses OpenCV's `findContours`. Digits that touch are one shape, and a
    broken digit is several.

    Args:
        frame: The pixels of a square image, by rows.

    Returns:
        Whether each cell of the 8 x 8 map is marked, by rows.

    Raises:
        TensorError: If the image is not 64 x 64.
    """
    if len(frame) != FRAME_BYTES:
        raise TensorError(.shape, t"digit_map: {len(frame)} pixels")
    var low = 255
    var high = 0
    for p in frame:
        low = min(low, Int(p))
        high = max(high, Int(p))
    # With a dark border, from which all that is outside can be reached.
    comptime W = FRAME_SIDE + 2
    var bright = List[Bool](length=W * W, fill=False)
    for y in range(FRAME_SIDE):
        for x in range(FRAME_SIDE):
            bright[(y + 1) * W + x + 1] = (
                2 * Int(frame[y * FRAME_SIDE + x]) > low + high
            )
    var cells = List[Bool](length=MAP_SIDE * MAP_SIDE, fill=False)
    var seen = List[Bool](length=W * W, fill=False)
    var outside: List[Int] = [0]
    var shape = List[Int]()
    seen[0] = True
    while len(outside) > 0:
        var at = outside.pop()
        var y = at // W
        var x = at % W
        for d in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
            var ny = y + d[0]
            var nx = x + d[1]
            if not (0 <= ny < W and 0 <= nx < W) or seen[ny * W + nx]:
                continue
            seen[ny * W + nx] = True
            if not bright[ny * W + nx]:
                outside.append(ny * W + nx)
                continue
            # A new shape: visit all of it.
            var top = ny
            var bottom = ny
            var left = nx
            var right = nx
            shape.append(ny * W + nx)
            while len(shape) > 0:
                var p = shape.pop()
                var py = p // W
                var px = p % W
                top = min(top, py)
                bottom = max(bottom, py)
                left = min(left, px)
                right = max(right, px)
                # The border is dark, so no neighbor is out of range.
                for qy in range(py - 1, py + 2):
                    for qx in range(px - 1, px + 2):
                        var q = qy * W + qx
                        if bright[q] and not seen[q]:
                            seen[q] = True
                            shape.append(q)
            # The middle of the box's edges, without the border's 1, is
            # (top - 1 + bottom) / 2.
            var row = (top + bottom - 1) * MAP_SIDE // (2 * FRAME_SIDE)
            var column = (left + right - 1) * MAP_SIDE // (2 * FRAME_SIDE)
            cells[row * MAP_SIDE + column] = True
    return cells^


def numpy_permutation(n: Int, seed: Int) -> List[Int]:
    """Shuffles integers as `numpy.random.RandomState(seed)` does.

    Args:
        n: How many, fewer than 2**32.
        seed: The seed, from 0 to 2**32 - 1.

    Returns:
        What its `permutation(n)` returns: 0 to `n - 1` in random order.
    """
    var twister = _MersenneTwister(UInt32(seed))
    var out = [i for i in range(n)]
    for i in range(n - 1, 0, -1):
        # Numbers with as many bits as `i`, until one is not above it.
        var mask = i
        for shift in [1, 2, 4, 8, 16]:
            mask |= mask >> shift
        var j = Int(twister.next()) & mask
        while j > i:
            j = Int(twister.next()) & mask
        out.swap_elements(i, j)
    return out^


struct _MersenneTwister(Movable):
    """MT19937, the generator of Matsumoto and Nishimura (1998)."""

    var _state: List[UInt32]
    var _at: Int

    def __init__(out self, seed: UInt32):
        self._state = List[UInt32](capacity=624)
        self._at = 624
        var s = seed
        for i in range(1, 625):
            self._state.append(s)
            s = 1812433253 * (s ^ (s >> 30)) + UInt32(i)

    def next(mut self) -> UInt32:
        """Draws 32 random bits."""
        if self._at == 624:
            self._at = 0
            for i in range(624):
                var y = (self._state[i] & 0x80000000) | (
                    self._state[(i + 1) % 624] & 0x7FFFFFFF
                )
                var twisted = self._state[(i + 397) % 624] ^ (y >> 1)
                if y & 1 == 1:
                    twisted ^= 0x9908B0DF
                self._state[i] = twisted
        var y = self._state[self._at]
        self._at += 1
        y ^= y >> 11
        y ^= (y << 7) & 0x9D2C5680
        y ^= (y << 15) & 0xEFC60000
        return y ^ (y >> 18)


def _shape(header: String) raises TensorError -> List[Int]:
    """The dimensions in a `.npy` file's description."""
    var parts = List(header.split("'shape': ("))
    if len(parts) != 2:
        raise TensorError(.format, t"no shape: {header}")
    var out = List[Int]()
    var dimensions = List(parts[1].split(")"))
    for piece in dimensions[0].split(","):
        var number = String(piece.strip())
        if number.byte_length() > 0:
            try:
                out.append(atol(number))
            except:
                raise TensorError(.format, t"no shape: {header}")
    return out^
