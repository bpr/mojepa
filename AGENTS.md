# AGENTS.md

Project context for AI coding assistants working on mojepa. Tool-specific
workflow instructions live in each tool's own file, e.g. CLAUDE.md.

## What this is

mojepa is a port of [eb_jepa](https://github.com/facebookresearch/eb_jepa)
(energy-based joint-embedding predictive architectures) from PyTorch to
Mojo. [minigrad](https://github.com/bpr/minigrad) supplies tensors,
automatic differentiation, and the common layers; mojepa adds what else
eb_jepa needs from PyTorch, and then eb_jepa's own models, losses, and
training loops.

- `README.md`: the modules, how to train, every deliberate difference from
  PyTorch and eb_jepa, and what comes next.
- The brief this project follows: `~/markdown/ep_jepa_to_mojo.md`.
- `../minigrad/AGENTS.md` and `../minigrad/docs/architecture.md`: how the
  layer below works. `../minigrad/gpu-plan.md` covers its GPU backend.

## Commands

All tooling runs through pixi (linux-64, linux-aarch64, and osx-arm64), from the
repository root:

```sh
pixi run test                        # every tests/test_*.mojo, 4 at a time
pixi run test tests/test_optim.mojo  # one file
pixi run format                      # mojo format
pixi run doc-check                   # doc string warnings: must be none
pixi run fixtures                    # PyTorch's values again (needs uv)
tools/get_cifar10.sh                 # CIFAR-10, into data/
pixi run image-jepa [SETTING=VALUE ...]   # train; see README.md
tools/get_moving_mnist.sh            # Moving MNIST (820 MB), into data/
pixi run video-jepa [SETTING=VALUE ...]   # train; see README.md
```

A program is run against both source trees:

```sh
pixi run mojo run -I . -I ../minigrad examples/image_jepa.mojo
MINIGRAD_THREADS=1 ...               # cap the threads of every kernel
MINIGRAD_CUDA_MEMORY=1024 ...        # cap the GPU memory held, in MiB
                                     # (default: 75% of what is free)
CUDA_VISIBLE_DEVICES=-1 ...          # hide the GPU
```

## Tech stack

- A Mojo 1.4 nightly, managed with pixi. No Python, PyTorch, or MAX at run
  time; Python only generates the test fixtures.
- minigrad is used from its checkout, `../minigrad`, compiled from source.
  minigrad itself pins Mojo 1.3, so a change made there must compile on
  both. It gets fixes and general engine work; what only eb_jepa needs
  goes here.
- `.github/workflows/test.yml` runs the tests on GitHub, on Linux x86-64,
  Linux ARM, and macOS, for each push to `master` and each pull request; the
  job `nightly` runs them every Monday with the newest Mojo nightly. The job
  `stable` runs them with Mojo 1.3.0. All use minigrad's `master`, so push
  minigrad first.
- **One source for every platform**: no system calls of one system, no CPU
  intrinsics, no branches for a platform. If one source can't do it, use MAX
  before platform-specific code.
- Stdlib sources: `~/src/mojo/repos/modular/Mojo/stdlib/std`. Docs and
  changelog: `~/src/mojo/repos/modular/Mojo/docs` (check these when unsure
  of an API).
- Modular's official agent skills
  ([modular/skills](https://github.com/modular/skills)) are cloned at
  `~/src/mojo/repos/skills` and linked into `~/.claude/skills/`;
  elsewhere, install them with `npx skills add modular/skills`.
  `mojo-syntax` corrects outdated Mojo: read it before writing Mojo here.
  This repository's own skills, `.claude/skills/mojo-code-style` and
  `.claude/skills/mojo-docstring-style`, apply Modular's stdlib code and
  docstring style guides with this project's exceptions; other agents can
  read their `SKILL.md` files directly.

## Project layout

| Path | Contents |
|---|---|
| `mojepa/` | The package; `README.md` has a table of its modules |
| `examples/` | The training programs, `image_jepa`, `video_jepa`, and `ac_video_jepa` |
| `tests/` | One `test_*.mojo` per area; `fixtures.mojo` reads PyTorch's values |
| `tests/data/torch.safetensors` | **Generated** by `tools/gen_torch_fixtures.py` |
| `tools/` | The fixture generator, the downloads of the datasets, and `gpu_check.sh` |
| `data/`, `runs/`, `build/` | Datasets, checkpoints and logs, binaries: not in git |

## Conventions and traps

- **PyTorch is the reference.** Names, defaults, and results follow
  PyTorch 2.6.0 (eb_jepa's pin) and eb_jepa. Record a deliberate
  deviation in `README.md`, "Differences from PyTorch".
- **Everything is lazy.** Call `backward()` before reading the loss, and
  pass the loss to the optimizer: `opt.step([loss])`.
- **Numbers that change every step enter the graph as tensors**
  (`mojepa/optim.mojo`). As constants, each step would be a new graph,
  planned anew and cached forever.
- A layer implements `Module` (the tensors to train) and `Stateful` (the
  same tensors under PyTorch's names), so PyTorch's checkpoints load.
- Mojo may fuse `a * b + c` into one rounding. Where results must be equal
  to Pillow's bit for bit (`mojepa/augment.mojo`), products go through
  memory first.
- `guard`, `case`, and `match` are keywords in Mojo 1.4.
- `Tensor([...])` of floats is ambiguous in Mojo 1.4: tests use
  `fixtures.vector`.

## Coding standards

- Follow Modular's stdlib code and docstring style guides as
  `.claude/skills/mojo-code-style/SKILL.md` and
  `.claude/skills/mojo-docstring-style/SKILL.md` apply them here: they
  hold the guides and list where this project departs from them.
- Use American spelling everywhere.
- Public symbols get Google-style doc strings (`Args:`, `Returns:`,
  `Raises:`). Comments say what the code does or why, not how it came to
  be.
- **Licenses.** mojepa is MIT. eb_jepa is Apache 2.0, and `NOTICE` lists
  the files derived from it: add new ones there. When porting from another
  project's source, use only permissively licensed code, and add its
  notice.

## Testing

- Each test file ends with
  `TestSuite.discover_tests[__functions_in_module()]().run()`.
- Values and gradients are compared with PyTorch's. To cover something
  new, add a case to `tools/gen_torch_fixtures.py` and run
  `pixi run fixtures`; never edit the data file.
- `test_gpu_agrees` in the three `tests/test_*_training.mojo` uses the GPU
  whenever there is one, so `pixi run test` does too, in several processes
  at once. Hide the GPU to avoid that. To test a GPU, use
  `tools/gpu_check.sh`, which goes one step at a time.
- `tools/gpu_check.sh kernels` needs no GPU: it compiles every GPU program
  the models need with `ptxas`. Run it after a change to the models or to
  minigrad's planner.
- Training on the CPU and the GPU agrees for a few steps and then drifts
  apart, by rounding.

## Long runs

- On a machine whose GPU has not been tried, or after a change that
  matters to it, run `tools/gpu_check.sh` first, and read the largest batch
  it reached.
- A step of the default configuration (batch 256) needs about 4 GB of
  memory on the CPU (on the GPU it was 9 GB, not measured since minigrad
  came to need less). Check what is free, and cap the process:
  `systemd-run --user --scope -p MemoryMax=11G -p MemorySwapMax=0 ...`.
- A step of `video_jepa` needs about 0.7 GB for each clip of the batch, so
  its default batch of 64 fits no machine here: always set
  `data.batch_size`. One of `ac_video_jepa` needs up to 1.9 GB at a batch
  of 32 and 3.1 GB at 64; its default of 384 has not been tried.
- `ac_video_jepa` evaluates by planning after every epoch, which takes
  about half an hour on an idle CPU and hours on a busy one: set
  `meta.plan_every=0` there.
- A `Planner` replays a captured computation, so it must not outlive a
  change of the model's weights: make a new one after more training.
- **Don't train on a GPU that also drives a display.** On 2026-12-22 a
  full run on an RTX 5070 Ti (driver 595.104.02) ended in Xid 8, "GPU is
  probably locked", after 24 minutes; resumed, the same error hit the
  desktop's compositor 84 minutes later, and the machine had to be powered
  off. The cause is not known. After such an error, stop; don't restart
  the run automatically.
- `latest.safetensors` is written after every epoch;
  `meta.load_model=true` goes on from it, on either device.

## Working alongside other sessions

Other sessions run Mojo builds and tests in the sibling projects at the
same time. Never kill processes by name or pattern (`pkill -f mojo`): kill
only a PID this session started, and run anything that might hang under
`timeout`.
