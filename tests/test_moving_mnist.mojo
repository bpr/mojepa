"""Moving MNIST: the file, the split, and the maps of digits."""

from std.tempfile import TemporaryDirectory
from std.testing import TestSuite, assert_equal, assert_raises, assert_true

from mojepa.moving_mnist import (
    FRAME_BYTES,
    Videos,
    digit_map,
    numpy_permutation,
    split_videos,
)
from fixtures import Case

from minigrad.errors import TensorError


def _header(shape: String, descr: String = "|u1") -> List[UInt8]:
    """The start of a `.npy` file, as NumPy writes it."""
    var text = String(
        t"{{'descr': '{descr}', 'fortran_order': False, 'shape': ({shape}), }}"
    )
    while (10 + text.byte_length() + 1) % 64 != 0:
        text += " "
    text += "\n"
    var n = text.byte_length()
    var out: List[UInt8] = [0x93, 0x4E, 0x55, 0x4D, 0x50, 0x59, 1, 0]
    out.append(UInt8(n % 256))
    out.append(UInt8(n // 256))
    out.extend(text.as_bytes())
    return out^


def _pixels(frames: Int, videos: Int) -> List[UInt8]:
    """Videos whose every pixel tells its frame and video."""
    var out = List[UInt8](capacity=frames * videos * FRAME_BYTES)
    for t in range(frames):
        for v in range(videos):
            for i in range(FRAME_BYTES):
                # A bright first pixel, for a map that is not empty.
                out.append(255 if i == 0 else UInt8(10 * v + t))
    return out^


def _write(path: String, bytes: List[UInt8]) raises:
    with open(path, "w") as f:
        f.write_bytes(bytes)


def test_file() raises:
    with TemporaryDirectory() as dir:
        var path = String(t"{dir}/videos.npy")
        var bytes = _header("4, 5, 64, 64")
        bytes.extend(_pixels(4, 5))
        _write(path, bytes)
        var data = split_videos(Videos.load(path), 2)
        assert_equal(len(data.train), 6)
        assert_equal(len(data.validation), 4)
        assert_equal(data.train.frames(), 2)
        # Every clip is in one part, and its frames are in order.
        var seen = List[Int]()
        var order = numpy_permutation(5, 2025)
        for i in range(4):
            assert_equal(data.validation.clips[i], 2 * order[i // 2] + i % 2)
        for part in range(2):
            ref clips = data.train if part == 0 else data.validation
            var batch = clips.batch([i for i in range(len(clips))])
            assert_equal(batch.video.shape(), [len(clips), 1, 2, 64, 64])
            assert_equal(batch.digits.shape(), [len(clips), 2, 8, 8])
            var v = (batch.video * 255.0).tolist()
            var d = batch.digits.tolist()
            for i in range(len(clips)):
                var clip = clips.clips[i]
                seen.append(clip)
                for t in range(2):
                    var at = (2 * i + t) * FRAME_BYTES
                    var value = 10 * (clip // 2) + clip % 2 * 2 + t
                    assert_true(abs(v[at] - 255.0) < 1e-3)
                    assert_true(abs(v[at + 4095] - Float64(value)) < 1e-3)
                    assert_equal(d[(2 * i + t) * 64], 1.0)
                    assert_equal(d[(2 * i + t) * 64 + 1], 0.0)
        sort(seen)
        assert_equal(seen, [i for i in range(10)])


def test_damaged_files() raises:
    with TemporaryDirectory() as dir:
        var path = String(t"{dir}/videos.npy")
        with assert_raises(check=lambda (e: TensorError): e.kind == .file):
            _ = Videos.load(path)
        _write(path, [1, 2, 3])
        with assert_raises(check=lambda (e: TensorError): e.kind == .format):
            _ = Videos.load(path)
        var short = _header("2, 1, 64, 64")
        short.extend(_pixels(1, 1))
        _write(path, short)
        with assert_raises(check=lambda (e: TensorError): e.kind == .format):
            _ = Videos.load(path)
        _write(path, _header("2, 1, 64, 64", "<f4"))
        with assert_raises(check=lambda (e: TensorError): e.kind == .format):
            _ = Videos.load(path)
        _write(path, _header("2, 1, 32, 32"))
        with assert_raises(check=lambda (e: TensorError): e.kind == .format):
            _ = Videos.load(path)


def test_numpy_permutation() raises:
    """The split is eb_jepa's."""
    var c = Case("digits")
    var all = c["order_300"].tolist()
    var got = numpy_permutation(300, 2025)
    for i in range(300):
        assert_equal(got[i], Int(all[i]))
    var first = c["order_10000"].tolist()
    got = numpy_permutation(10000, 2025)
    for i in range(16):
        assert_equal(got[i], Int(first[i]))


def test_digit_map() raises:
    """The same cells as with OpenCV: rings, dots within them, and shapes
    that touch each other and the edges."""
    var c = Case("digits")
    var images = [UInt8(v) for v in c["images"].tolist()]
    var maps = c["maps"].tolist()
    for i in range(len(images) // FRAME_BYTES):
        var at = i * FRAME_BYTES
        var got = digit_map(Span(images)[at : at + FRAME_BYTES])
        for j in range(64):
            assert_equal(got[j], maps[64 * i + j] > 0.5, String(t"{i} {j}"))


def test_blank_frame() raises:
    for value in [0, 7]:
        var image = List[UInt8](length=FRAME_BYTES, fill=UInt8(value))
        for cell in digit_map(image):
            assert_true(not cell)


def test_order_and_limits() raises:
    var data = split_videos(
        Videos(_pixels(2, 9), 2, 9), 3, train_limit=7, validation_limit=100
    )
    assert_equal(len(data.train), 7)
    assert_equal(len(data.validation), 6)
    var a = data.train.order(1, 0)
    assert_true(a != data.train.order(1, 1))
    assert_equal(a, data.train.order(1, 0))
    sort(a)
    assert_equal(a, [i for i in range(7)])
    with assert_raises(check=lambda (e: TensorError): e.kind == .index):
        _ = data.train.batch([7])


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
