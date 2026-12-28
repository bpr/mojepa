"""Times a few steps of a model at its full width, on made-up data.

`tools/gpu_check.sh` chooses the batch sizes:

    gpu_check MODEL BATCH DEVICE [kernels=DIR | minutes=N] [SETTING=VALUE ...]

`MODEL` is image, vit, video, ac, or planning, whose batch is the sequences
of actions it compares. `DEVICE` is cpu or cuda. The last line says what the
steps took:

    RESULT model=.. batch=.. steps=.. loss=.. ms=.. buffers=.. held=.. staged=..
    moved=..

`ms` is the time of a step once everything is compiled. `buffers` is the
most memory tensors had, in MiB, and `held` the most taken from the GPU's
driver. `staged` counts the kernels the GPU left to the CPU, and `moved` the
pages of GPU memory moved because there was no more.

With `kernels=DIR` it writes the GPU's program for each kernel it has run to
that directory, for `ptxas` to check. That needs no GPU. With `minutes=N` it
goes on for that long. A `SETTING` is one of the model's training program,
such as `training.use_amp`; planning has none.
"""

from std.os import makedirs
from std.sys import argv
from std.time import perf_counter_ns
from std.utils.numerics import isfinite

from minigrad import Device, Tensor, graph
from minigrad.runtime.contraction import Rounding, choose_tiles, contraction_ptx
from minigrad.runtime.cuda import MIB, cuda
from minigrad.runtime.dense import dense_ptx
from minigrad.runtime.gpu import _in_tiles, can_run, find_dense
from minigrad.runtime.kernel import runtime
from minigrad.runtime.ptx import choose_tiling, render

from mojepa import (
    ActionConfig,
    ActionJEPA,
    ActionTrainer,
    Cifar10,
    ImageConfig,
    ImageTrainer,
    Planner,
    Vec2,
    VideoConfig,
    VideoTrainer,
    Videos,
    split_videos,
)
from mojepa.augment import Random
from mojepa.moving_mnist import FRAME_BYTES

comptime WARMUP_CALLS = 2
"""The calls before the timed ones, in which kernels are compiled."""
comptime STEPS_PER_CALL = 2
"""The training steps in an epoch of the made-up data."""
comptime EPOCHS = 1_000_000
"""More than any check takes: the learning rate depends on it."""


struct Check(Movable):
    """What to run, and for how long."""

    var model: String
    var batch: Int
    var device: String
    var kernels: String
    """Where to write the GPU's programs; empty for nowhere."""
    var minutes: Int
    """How long to go on; 0 for a few steps."""
    var settings: List[String]
    """Changes to the model's configuration, `name=value`."""

    def __init__(out self) raises:
        var args = argv()
        if len(args) < 4:
            raise Error("usage: gpu_check MODEL BATCH DEVICE [OPTION ...]")
        self.model = String(args[1])
        self.batch = atol(String(args[2]))
        self.device = String(args[3])
        self.kernels = ""
        self.minutes = 0
        self.settings = []
        for i in range(4, len(args)):
            var option = String(args[i])
            if option.startswith("kernels="):
                self.kernels = String(option.removeprefix("kernels="))
            elif option.startswith("minutes="):
                self.minutes = atol(String(option.removeprefix("minutes=")))
            elif "." in option and "=" in option:
                self.settings.append(option)
            else:
                raise Error(t"unknown option '{option}'")

    def run(self, step: Some[def() raises -> Float64], per_call: Int) raises:
        """Calls `step`, which takes `per_call` steps and returns the loss,
        and reports."""
        for _ in range(WARMUP_CALLS):
            _ = step()
        print("TIMED from here on", flush=True)
        var start = perf_counter_ns()
        var shown = start
        var calls = 0
        var loss: Float64
        while True:
            loss = step()
            calls += 1
            if not isfinite(loss):
                raise Error(t"the loss is {loss}")
            var now = perf_counter_ns()
            if Float64(now - start) / 6e10 >= Float64(self.minutes):
                break
            if now - shown > 30_000_000_000:
                shown = now
                print(
                    (
                        t"{(now - start) // 1_000_000_000} s:"
                        t" {calls * per_call} steps, loss {loss}"
                    ),
                    flush=True,
                )
        var ms = Float64(perf_counter_ns() - start) / 1e6
        var held = 0
        var moved = 0
        if self.device == "cuda":
            held = cuda()[].allocated_peak // MIB
            moved = cuda()[].pages_moved
        ref stats = graph()[].stats
        print(
            t"RESULT model={self.model} batch={self.batch}"
            t" steps={calls * per_call} loss={loss}"
            t" ms={ms / Float64(calls * per_call)}"
            t" buffers={stats.bytes_peak // MIB} held={held}"
            t" staged={stats.kernels_staged} moved={moved}"
        )


def _image(check: Check) raises:
    var c = ImageConfig()
    if check.model == "vit":
        c.set("model.type", "vit_s")
    c.set("data.batch_size", String(check.batch))
    c.set("optim.epochs", String(EPOCHS))
    c.set("logging.log_every", "0")
    c.set("meta.out_dir", "")
    c.set("meta.device", check.device)
    for setting in check.settings:
        var at = setting.find("=").or_else(0)
        c.set(String(setting[byte=:at]), String(setting[byte = at + 1 :]))
    var random = Random(1)
    var n = STEPS_PER_CALL * check.batch
    var pixels = [UInt8(random.below(256)) for _ in range(3072 * n)]
    var labels = [UInt8(i % 10) for i in range(n)]
    var data = Cifar10(pixels^, labels^)
    var trainer = ImageTrainer(c)

    def step() raises {mut trainer, imm data} -> Float64:
        return trainer.train_epoch(data).loss

    check.run(step, STEPS_PER_CALL)


def _video(check: Check) raises:
    var c = VideoConfig()
    c.set("data.batch_size", String(check.batch))
    c.set("optim.epochs", String(EPOCHS))
    c.set("logging.progress_every", "0")
    c.set("meta.out_dir", "")
    c.set("meta.device", check.device)
    for setting in check.settings:
        var at = setting.find("=").or_else(0)
        c.set(String(setting[byte=:at]), String(setting[byte = at + 1 :]))
    # Squares that stay where they are, in videos that make two clips each,
    # and one video for validation, which nothing uses.
    var random = Random(1)
    var n = check.batch * STEPS_PER_CALL // 2 + 1
    var pixels = List[UInt8](length=20 * n * FRAME_BYTES, fill=0)
    for v in range(n):
        var y = random.below(44)
        var x = random.below(44)
        for t in range(20):
            for i in range(20):
                for j in range(20):
                    pixels[
                        (t * n + v) * FRAME_BYTES + (y + i) * 64 + x + j
                    ] = 255
    var data = split_videos(Videos(pixels^, 20, n), 1)
    var trainer = VideoTrainer(c)

    def step() raises {mut trainer, imm data} -> Float64:
        return trainer.train_epoch(data.train).loss

    check.run(step, STEPS_PER_CALL)


def _ac(check: Check) raises:
    var c = ActionConfig()
    c.set("data.batch_size", String(check.batch))
    c.set("data.size", String(STEPS_PER_CALL * check.batch))
    c.set("optim.epochs", String(EPOCHS))
    c.set("logging.log_every", "0")
    c.set("meta.out_dir", "")
    c.set("meta.device", check.device)
    for setting in check.settings:
        var at = setting.find("=").or_else(0)
        c.set(String(setting[byte=:at]), String(setting[byte = at + 1 :]))
    var trainer = ActionTrainer(c)

    def step() raises {mut trainer} -> Float64:
        return trainer.train_epoch().loss

    check.run(step, STEPS_PER_CALL)


def _planning(check: Check) raises:
    """One round of planning: the costs of sequences of 90 actions."""
    var c = ActionConfig()
    var model = ActionJEPA()
    for p in model.parameters():
        _ = p.to_(Device.named(check.device))
    var planner = Planner(c.planner)
    var random = Random(1)
    var d = c.features
    var start = Tensor.randn(1, d).realize()
    var goal = Tensor.randn(1, d).realize()

    def step() raises {
        mut planner, mut random, imm model, imm start, imm goal, imm check
    } -> Float64:
        var sequences = List[List[Vec2]]()
        for _ in range(check.batch):
            sequences.append(
                [Vec2(random.normal(), random.normal()) for _ in range(90)]
            )
        return planner.costs(model, start, goal, sequences)[0]

    check.run(step, 1)


def _write_kernels(directory: String) raises:
    """Writes the GPU's program for every plan made so far."""
    makedirs(directory, exist_ok=True)
    var written = Dict[String, Bool]()

    def write(var text: String) raises {mut written, imm directory}:
        if text in written:
            return
        with open(String(t"{directory}/{len(written)}.ptx"), "w") as f:
            f.write(text)
        written[text^] = True

    var left = 0
    for id in range(len(runtime()[].plans)):
        ref plan = runtime()[].plans[id]
        if not can_run(id):
            left += 1
            print(t"LEFT to the CPU: {plan.dims.sizes}")
        elif _in_tiles(plan):
            var swap = len(plan.cj) > len(plan.ci)
            var m = max(len(plan.ci), len(plan.cj))
            var n = min(len(plan.ci), len(plan.cj))
            var a = plan.gemm_bdt if swap else plan.gemm_adt
            var b = plan.gemm_adt if swap else plan.gemm_bdt
            # On tensor cores, if both operands fit in 16 bits, and without
            # them, as on older cards.
            var exact = Rounding(
                min(Rounding.exact_for(a).code, Rounding.exact_for(b).code)
            )
            # As many processors as a small and as a large card have.
            for processors in [14, 70]:
                for rounding in [Rounding.NONE, exact]:
                    var tiles = choose_tiles(
                        m, n, len(plan.ak), len(plan.cb), processors, rounding
                    )
                    write(contraction_ptx(tiles, a, b, plan.stored))
                if case .some(p) = find_dense(plan, processors):
                    write(
                        dense_ptx(
                            p.a.by_term,
                            p.b.by_term,
                            p.blocks_k > 1,
                            plan.stored,
                        )
                    )
        else:
            write(render(plan, choose_tiling(plan)))
    print(
        t"KERNELS plans={len(runtime()[].plans)} programs={len(written)}"
        t" left={left}"
    )


def main() raises:
    var check = Check()
    match check.model:
        case "image" | "vit":
            _image(check)
        case "video":
            _video(check)
        case "ac":
            _ac(check)
        case "planning":
            _planning(check)
        case _:
            raise Error(t"no model '{check.model}'")
    if check.kernels:
        _write_kernels(check.kernels)
