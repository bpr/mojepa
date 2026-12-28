"""The transforms against torchvision's on Pillow images, pixel by pixel,
and the random choices."""

from std.testing import TestSuite, assert_equal, assert_raises, assert_true

from minigrad import Tensor
from minigrad.errors import TensorError
from mojepa.augment import (
    Image,
    Random,
    adjust_brightness,
    adjust_contrast,
    adjust_hue,
    adjust_saturation,
    grayscale,
    mirror,
    random_crop,
    random_view,
    resized_crop,
    solarize,
)
from mojepa.cifar10 import Cifar10
from fixtures import Case


def _image(t: Tensor) raises TensorError -> Image:
    var pixels = List[UInt8]()
    for v in t.tolist():
        pixels.append(UInt8(Int(v)))
    return Image(t.shape()[1], t.shape()[2], pixels^)


def _same(got: Image, expected: Tensor, what: String) raises:
    assert_equal([3, got.height, got.width], expected.shape())
    var want = expected.tolist()
    for i in range(len(want)):
        if Int(got.pixels[i]) != Int(want[i]):
            raise Error(t"{what}[{i}]: {got.pixels[i]}, Pillow has {want[i]}")


def test_resized_crop() raises:
    var c = Case("augment")
    for kind in range(2):
        var name = String("crop") if kind == 0 else String("shrink")
        var image = _image(c["image" if kind == 0 else "big"])
        var rects = c[String(t"{name}_rects")].tolist()
        for i in range(len(rects) // 4):
            var got = resized_crop(
                image,
                Int(rects[4 * i]),
                Int(rects[4 * i + 1]),
                Int(rects[4 * i + 2]),
                Int(rects[4 * i + 3]),
                32,
            )
            _same(got, c[name].select(0, i), String(t"{name} {i}"))
    var small = _image(c["image"])
    with assert_raises(check=lambda (e: TensorError): e.kind == .value):
        _ = resized_crop(small, 3, 0, 30, 10, 32)


def _check_adjust[
    F: def(mut Image, Float64) -> None
](name: String, f: F) raises:
    var c = Case("augment")
    var factors = c[String(t"{name}_factors")].tolist()
    for i in range(len(factors)):
        var image = _image(c["image"])
        f(image, factors[i])
        _same(image, c[name].select(0, i), String(t"{name} {factors[i]}"))


def test_color() raises:
    _check_adjust("brightness", adjust_brightness)
    _check_adjust("contrast", adjust_contrast)
    _check_adjust("saturation", adjust_saturation)
    _check_adjust("hue", adjust_hue)


def test_gray_solarize_mirror() raises:
    var c = Case("augment")
    var a = _image(c["image"])
    grayscale(a)
    _same(a, c["gray"], "gray")
    var b = _image(c["image"])
    solarize(b)
    _same(b, c["solarize"], "solarize")
    var d = _image(c["image"])
    mirror(d)
    _same(d, c["mirror"], "mirror")


def test_normalized_batch() raises:
    var c = Case("augment")
    var pixels = _image(c["image"]).pixels.copy()
    var data = Cifar10(pixels^, [7])
    var batch = data.batch(0, 1)
    c.close(batch.x.select(0, 0), "normalized", 1e-6)
    assert_equal(batch.labels.tolist(), [7.0])


def test_random_crop() raises:
    var random = Random(1)
    var total = 0.0
    var tops = List[Int](length=33, fill=0)
    for _ in range(20000):
        var r = random_crop(32, 32, random)
        assert_true(r[0] >= 0 and r[0] + r[2] <= 32)
        assert_true(r[1] >= 0 and r[1] + r[3] <= 32)
        var ratio = Float64(r[3]) / Float64(r[2])
        assert_true(0.68 < ratio < 1.47)  # 3/4 to 4/3, before rounding
        total += Float64(r[2] * r[3]) / 1024.0
        tops[r[0]] += 1
    # torchvision's mean for these arguments, over 200,000 crops.
    assert_true(abs(total / 20000.0 - 0.5508) < 0.01, String(total / 20000.0))
    assert_true(tops[1] > 0 and tops[15] > 0)
    # Nothing fits: the middle, at the widest allowed ratio.
    var r = random_crop(10, 100, random)
    assert_equal([r[0], r[1], r[2], r[3]], [0, 43, 10, 13])


def _first(var random: Random) -> UInt64:
    return random.next()


def test_random() raises:
    var random = Random(3, 4)
    var sum = 0.0
    var squares = 0.0
    for _ in range(100000):
        var u = random.uniform()
        assert_true(0.0 <= u < 1.0)
        sum += u
        squares += u * u
    assert_true(abs(sum / 1e5 - 0.5) < 0.005)
    assert_true(abs(squares / 1e5 - 1.0 / 3.0) < 0.005)
    # Every seed matters, and so does the order.
    assert_true(_first(Random(3, 4)) != _first(Random(4, 3)))
    assert_true(_first(Random(3, 4)) != _first(Random(3, 5)))
    assert_true(_first(Random(3)) != _first(Random(3, 0)))
    var values = [i for i in range(50)]
    random.shuffle(values)
    var moved = 0
    for i in range(50):
        moved += Int(values[i] != i)
        assert_true(i in values)
    assert_true(moved > 40)


def test_views() raises:
    var image = _image(Case("augment")["image"])
    var pixels = List[UInt8]()
    for _ in range(3):
        pixels.extend(image.pixels.copy())
    var data = Cifar10(pixels^, [1, 2, 3])
    var a = data.views([0, 2], 5, 0)
    assert_equal(a.view1.shape(), [2, 3, 32, 32])
    assert_equal(a.labels.tolist(), [1.0, 3.0])
    assert_true(a.view1.tolist() != a.view2.tolist())
    # An image's views do not depend on the rest of the batch,
    var b = data.views([2], 5, 0)
    assert_equal(b.view2.select(0, 0).tolist(), a.view2.select(0, 1).tolist())
    # but on the epoch and the seed.
    assert_true(b.view1.tolist() != data.views([2], 5, 1).view1.tolist())
    assert_true(b.view1.tolist() != data.views([2], 6, 0).view1.tolist())
    var order = data.order(5, 0)
    sort(order)
    assert_equal(order, [0, 1, 2])


def test_view_probabilities() raises:
    # The left half is black and the right half white, so a view shows
    # whether it was mirrored; a dark orange shows whether it was made gray.
    var split = List[UInt8](length=3072, fill=0)
    var orange = List[UInt8](length=3072, fill=0)
    for i in range(3072):
        split[i] = 255 if i % 32 >= 16 else 0
        orange[i] = [UInt8(80), 50, 20][i // 1024]
    var two_tone = Image(32, 32, split^)
    var color = Image(32, 32, orange^)
    var random = Random(9)
    var gray = 0
    for _ in range(4000):
        ref p = random_view(color, 32, random).pixels
        gray += Int(p[0] == p[1024] and p[0] == p[2048])
    assert_true(abs(Float64(gray) / 4000.0 - 0.2) < 0.03, String(gray))
    var mirrored = 0
    var told = 0
    for _ in range(4000):
        ref p = random_view(two_tone, 32, random).pixels
        if p[0] != p[31]:
            told += 1
            mirrored += Int(p[0] > p[31])
    # A crop may miss one of the halves.
    assert_true(told > 2000)
    assert_true(abs(Float64(mirrored) / Float64(told) - 0.5) < 0.04)


def test_dataset_errors() raises:
    with assert_raises(check=lambda (e: TensorError): e.kind == .shape):
        _ = Cifar10([1, 2, 3, 4, 5], [0])
    with assert_raises(check=lambda (e: TensorError): e.kind == .file):
        _ = Cifar10.load("/nonexistent", train=True)
    var data = Cifar10(List[UInt8](length=3072, fill=0), [0])
    with assert_raises(check=lambda (e: TensorError): e.kind == .index):
        _ = data.batch(0, 2)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
