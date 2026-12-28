"""Random changes to images, for two views of each (`mojepa.augment`).

These are the transforms of eb_jepa's `image_jepa`: a random crop, resized;
changes of brightness, contrast, saturation, and hue; grayscale;
solarization; and a mirror image. eb_jepa applies torchvision's to Pillow
images. Given the same random choices, the results here are equal to
Pillow's in every pixel.

Every random choice comes from a `Random` seeded for one view of one image,
so a run repeats exactly, and can go on from a checkpoint.
"""

from std.math import clamp, cos, exp, log, pi, sqrt

from minigrad.errors import TensorError


struct Random(Copyable):
    """A small random number generator (SplitMix64).

    Unlike minigrad's, which is global, it can be seeded for each use.
    """

    var _state: UInt64

    def __init__(out self, *seeds: Int):
        """Creates a generator.

        Args:
            seeds: Any number of integers, all of which matter: a run's
                seed, then the epoch, for example.
        """
        self._state = 0
        for s in seeds:
            self._state = self._state ^ UInt64(s)
            self._state = self.next()

    def next(mut self) -> UInt64:
        """Draws 64 random bits.

        Returns:
            The bits.
        """
        self._state += 0x9E3779B97F4A7C15
        var z = self._state
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9
        z = (z ^ (z >> 27)) * 0x94D049BB133111EB
        return z ^ (z >> 31)

    def uniform(mut self, low: Float64 = 0.0, high: Float64 = 1.0) -> Float64:
        """Draws a number uniformly.

        Args:
            low: The least value (defaults to 0.0).
            high: The limit above (defaults to 1.0).

        Returns:
            A number of at least `low` and below `high`.
        """
        return low + (high - low) * (Float64(self.next() >> 11) * 2.0**-53)

    def normal(mut self) -> Float64:
        """Draws from the standard normal distribution.

        Returns:
            A number.
        """
        # Box-Muller; `1 - uniform()` is never 0.
        var radius = sqrt(-2.0 * log(1.0 - self.uniform()))
        return radius * cos(2.0 * pi * self.uniform())

    def below(mut self, n: Int) -> Int:
        """Draws an integer.

        Args:
            n: The limit, positive and small beside 2**64.

        Returns:
            An integer from 0 to `n - 1`.
        """
        return Int(self.next() % UInt64(n))

    def shuffle(mut self, mut values: List[Int]):
        """Puts a list into random order.

        Args:
            values: The list.
        """
        for i in range(len(values) - 1, 0, -1):
            values.swap_elements(i, self.below(i + 1))


struct Image(Copyable):
    """A color image of 8 bits per channel."""

    var height: Int
    """The number of rows."""
    var width: Int
    """The number of columns."""
    var pixels: List[UInt8]
    """All red values by rows, then green, then blue."""

    def __init__(
        out self, height: Int, width: Int, var pixels: List[UInt8]
    ) raises TensorError:
        """Wraps pixels.

        Args:
            height: The number of rows.
            width: The number of columns.
            pixels: The red, green, and blue planes.

        Raises:
            TensorError: If the number of pixels does not fit.
        """
        if len(pixels) != 3 * height * width:
            raise TensorError(
                .shape, t"Image: {len(pixels)} values for {height} x {width}"
            )
        self.height = height
        self.width = width
        self.pixels = pixels^


# ---- the transforms, given their parameters


def resized_crop(
    image: Image, top: Int, left: Int, height: Int, width: Int, size: Int
) raises TensorError -> Image:
    """Cuts a rectangle out and resizes it to a square.

    As in Pillow, resizing is bilinear with antialiasing, first along rows
    and then along columns, with rounding to 8 bits after each. (Pillow 13
    takes columns first if the height shrinks by over twice as many pixels
    as the width, which can change a value by 1. CIFAR-10's images are too
    small for that here.)

    Args:
        image: The image.
        top: The first row of the rectangle.
        left: The first column of the rectangle.
        height: Its number of rows.
        width: Its number of columns.
        size: The side of the result.

    Returns:
        A `size` x `size` image.

    Raises:
        TensorError: If the rectangle is empty or not within the image.
    """
    if (
        min(top, left) < 0
        or min(height, width, size) < 1
        or top + height > image.height
        or left + width > image.width
    ):
        raise TensorError(
            .value,
            (
                t"resized_crop: {height} x {width} at ({top}, {left}) of"
                t" {image.height} x {image.width}, to {size}"
            ),
        )
    var across = _Resampling(width, size)
    var down = _Resampling(height, size)
    var out = List[UInt8](length=3 * size * size, fill=0)
    var rows = List[UInt8](length=height * size, fill=0)
    for c in range(3):
        var plane = c * image.height * image.width
        for y in range(height):
            var start = plane + (top + y) * image.width + left
            for x in range(size):
                rows[y * size + x] = across.apply(image.pixels, start, 1, x)
        for y in range(size):
            for x in range(size):
                out[(c * size + y) * size + x] = down.apply(rows, x, size, y)
    return Image(size, size, out^)


struct _Resampling(Movable):
    """Pillow's fixed-point weights for resizing a line of pixels."""

    var first: List[Int]
    """The first input pixel of each output pixel."""
    var weights: List[List[Int]]
    """The weights from there on, in units of 2**-22."""

    def __init__(out self, old: Int, new: Int):
        var first = List[Int](capacity=new)
        var weights = List[List[Int]](capacity=new)
        var scale = Float64(old) / Float64(new)
        # Enlarging interpolates between two pixels; shrinking averages
        # over all that an output pixel covers.
        var support = max(scale, 1.0)
        # Lists hold what is about to enter a sum, for `_Blend`'s reason.
        var centers = [(Float64(i) + 0.5) * scale for i in range(new)]
        for i in range(new):
            var lo = max(Int(centers[i] - support + 0.5), 0)
            var hi = min(Int(centers[i] + support + 0.5), old)
            var distances = [
                abs((Float64(x) - centers[i] + 0.5) * (1.0 / support))
                for x in range(lo, hi)
            ]
            var w = List[Float64](capacity=hi - lo)
            var total = 0.0
            for d in distances:
                w.append(1.0 - d if d < 1.0 else 0.0)
                total += w[len(w) - 1]
            var fixed = List[Int](capacity=hi - lo)
            for v in w:
                fixed.append(Int(0.5 + v / total * Float64(1 << 22)))
            first.append(lo)
            weights.append(fixed^)
        self.first = first^
        self.weights = weights^

    def apply(
        self, pixels: List[UInt8], start: Int, stride: Int, i: Int
    ) -> UInt8:
        """Output pixel `i` of the line that starts at `start`."""
        ref w = self.weights[i]
        var at = start + self.first[i] * stride
        var sum = 1 << 21
        for k in range(len(w)):
            sum += Int(pixels[at + k * stride]) * w[k]
        return UInt8(min(sum >> 22, 255))


def adjust_brightness(mut image: Image, factor: Float64):
    """Multiplies the image by a factor.

    Args:
        image: The image, changed in place.
        factor: 0 for black, 1 for no change.
    """
    var blend = _Blend(factor)
    for i in range(len(image.pixels)):
        image.pixels[i] = blend(0, image.pixels[i])


def adjust_contrast(mut image: Image, factor: Float64):
    """Moves every pixel away from, or towards, the mean brightness.

    Args:
        image: The image, changed in place.
        factor: 0 for a uniform gray, 1 for no change.
    """
    var n = image.height * image.width
    var sum = 0
    for i in range(n):
        sum += Int(_luma(image, i))
    var mean = UInt8(Int(Float64(sum) / Float64(n) + 0.5))
    var blend = _Blend(factor)
    for i in range(len(image.pixels)):
        image.pixels[i] = blend(mean, image.pixels[i])


def adjust_saturation(mut image: Image, factor: Float64):
    """Moves every pixel away from, or towards, its gray value.

    Args:
        image: The image, changed in place.
        factor: 0 for grayscale, 1 for no change.
    """
    var n = image.height * image.width
    var blend = _Blend(factor)
    for i in range(n):
        var gray = _luma(image, i)
        for c in range(3):
            image.pixels[c * n + i] = blend(gray, image.pixels[c * n + i])


def adjust_hue(mut image: Image, shift: Float64):
    """Turns the hue of every pixel.

    Args:
        image: The image, changed in place.
        shift: The angle, as a fraction of the circle: from -0.5 to 0.5.
    """
    var n = image.height * image.width
    # Modulo 256, the full circle.
    var turn = UInt8(Int(shift * 255.0) & 255)
    for i in range(n):
        var hsv = rgb_to_hsv(
            image.pixels[i], image.pixels[n + i], image.pixels[2 * n + i]
        )
        hsv[0] += turn
        var rgb = hsv_to_rgb(hsv[0], hsv[1], hsv[2])
        for c in range(3):
            image.pixels[c * n + i] = rgb[c]


def grayscale(mut image: Image):
    """Gives all three channels the gray value.

    Args:
        image: The image, changed in place.
    """
    var n = image.height * image.width
    for i in range(n):
        var gray = _luma(image, i)
        for c in range(3):
            image.pixels[c * n + i] = gray


def solarize(mut image: Image, threshold: Int = 128):
    """Inverts the bright values.

    Args:
        image: The image, changed in place.
        threshold: The least value to invert (defaults to 128).
    """
    for i in range(len(image.pixels)):
        if Int(image.pixels[i]) >= threshold:
            image.pixels[i] = 255 - image.pixels[i]


def mirror(mut image: Image):
    """Exchanges left and right.

    Args:
        image: The image, changed in place.
    """
    for row in range(3 * image.height):
        var start = row * image.width
        for x in range(image.width // 2):
            image.pixels.swap_elements(start + x, start + image.width - 1 - x)


def _luma(image: Image, i: Int) -> UInt8:
    """The gray value of pixel `i`, by Pillow's fixed-point weights."""
    var n = image.height * image.width
    var sum = (
        Int(image.pixels[i]) * 19595
        + Int(image.pixels[n + i]) * 38470
        + Int(image.pixels[2 * n + i]) * 7471
    )
    return UInt8((sum + 0x8000) >> 16)


struct _Blend(Movable):
    """`a + alpha * (b - a)`, clipped and truncated, as Pillow has it.

    Pillow rounds the product and then the sum. Mojo's compiler may fuse
    the two into one operation with one rounding, which gives another
    pixel now and then, so the products are computed ahead, into memory.
    """

    var products: List[Float32]
    """`alpha * d` for each difference `d` from -255 to 255."""

    def __init__(out self, alpha: Float64):
        self.products = [Float32(alpha) * Float32(d) for d in range(-255, 256)]

    def __call__(self, a: UInt8, b: UInt8) -> UInt8:
        var sum = Float32(a) + self.products[Int(b) - Int(a) + 255]
        return UInt8(Int(clamp(sum, 0.0, 255.0)))


def rgb_to_hsv(r: UInt8, g: UInt8, b: UInt8) -> Array[UInt8, 3]:
    """Converts a color as Pillow does, truncating to 8 bits.

    Args:
        r: The red value.
        g: The green value.
        b: The blue value.

    Returns:
        The hue, saturation, and value; 255 is the full circle of hues.
    """
    var most = max(r, g, b)
    var least = min(r, g, b)
    if most == least:
        return [0, 0, most]
    var range = Float32(most - least)
    var rc = Float32(most - r) / range
    var gc = Float32(most - g) / range
    var bc = Float32(most - b) / range
    var h: Float32
    if r == most:
        h = bc - gc
    elif g == most:
        h = Float32(2.0 + Float64(rc) - Float64(bc))
    else:
        h = Float32(4.0 + Float64(gc) - Float64(rc))
    var turns = Float64(h) / 6.0 + 1.0  # from 5/6 to 11/6
    h = Float32(turns - 1.0 if turns >= 1.0 else turns)
    var s = range / Float32(most)
    return [
        UInt8(Int(Float64(h) * 255.0)),
        UInt8(Int(Float64(s) * 255.0)),
        most,
    ]


def hsv_to_rgb(h: UInt8, s: UInt8, v: UInt8) -> Array[UInt8, 3]:
    """Converts a color as Pillow does, rounding to 8 bits.

    Args:
        h: The hue; 255 is the full circle.
        s: The saturation.
        v: The value.

    Returns:
        The red, green, and blue values.
    """
    if s == 0:
        return [v, v, v]
    var sector = Float64(h) * 6.0 / 255.0
    var i = Int(sector)
    # The mixture of float32 and float64 is Pillow's.
    var f = Float32(sector - Float64(i))
    var fs = Float32(Float64(s) / 255.0)
    var fsf = Float32(Float64(fs) * Float64(f))
    var value = Float64(v)
    var p = UInt8(Int(value * (1.0 - Float64(fs)) + 0.5))
    var q = UInt8(Int(value * (1.0 - Float64(fsf)) + 0.5))
    var t = UInt8(Int(value * (1.0 - Float64(fs) * (1.0 - Float64(f))) + 0.5))
    match i:
        case 0 | 6:
            return [v, t, p]
        case 1:
            return [q, v, p]
        case 2:
            return [p, v, t]
        case 3:
            return [p, q, v]
        case 4:
            return [t, p, v]
        case _:
            return [v, p, q]


# ---- eb_jepa's random choices


def random_view(
    image: Image, size: Int, mut random: Random
) raises TensorError -> Image:
    """Makes a view of an image for training, as `image_jepa` does.

    Args:
        image: The image.
        size: The side of the view.
        random: The source of the random choices.

    Returns:
        A `size` x `size` image.

    Raises:
        TensorError: If the image is empty.
    """
    var crop = random_crop(image.height, image.width, random)
    var view = resized_crop(image, crop[0], crop[1], crop[2], crop[3], size)
    if random.uniform() < 0.8:
        var brightness = random.uniform(0.6, 1.4)
        var contrast = random.uniform(0.6, 1.4)
        var saturation = random.uniform(0.8, 1.2)
        var hue = random.uniform(-0.1, 0.1)
        var order: List[Int] = [0, 1, 2, 3]
        random.shuffle(order)
        for which in order:
            match which:
                case 0:
                    adjust_brightness(view, brightness)
                case 1:
                    adjust_contrast(view, contrast)
                case 2:
                    adjust_saturation(view, saturation)
                case _:
                    adjust_hue(view, hue)
    if random.uniform() < 0.2:
        grayscale(view)
    if random.uniform() < 0.1:
        solarize(view)
    if random.uniform() < 0.5:
        mirror(view)
    return view^


def random_crop(
    height: Int, width: Int, mut random: Random, min_scale: Float64 = 0.2
) -> Array[Int, 4]:
    """Chooses a rectangle as torchvision's `RandomResizedCrop` does.

    Its area is uniform between `min_scale` and all of the image's, and the
    logarithm of its aspect ratio between those of 3/4 and 4/3; choices
    that do not fit are made again, up to ten times.

    Args:
        height: The rows of the image.
        width: The columns of the image.
        random: The source of the random choices.
        min_scale: The least area, as a fraction of the image's (defaults to
            0.2).

    Returns:
        The rectangle's top, left, height, and width.
    """
    for _ in range(10):
        var area = Float64(height * width) * random.uniform(min_scale, 1.0)
        var ratio = exp(random.uniform(log(3.0 / 4.0), log(4.0 / 3.0)))
        var w = Int(round(sqrt(area * ratio)))
        var h = Int(round(sqrt(area / ratio)))
        if 0 < w <= width and 0 < h <= height:
            var top = random.below(height - h + 1)
            var left = random.below(width - w + 1)
            return [top, left, h, w]
    # The largest rectangle in the middle whose ratio is allowed.
    var h = height
    var w = width
    if 4 * width < 3 * height:
        h = Int(round(Float64(width) / (3.0 / 4.0)))
    elif 3 * width > 4 * height:
        w = Int(round(Float64(height) * (4.0 / 3.0)))
    return [(height - h) // 2, (width - w) // 2, h, w]
