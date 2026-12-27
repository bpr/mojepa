"""Runs a command on a cloud GPU, on Modal (modal.com), with this checkout
and ../minigrad as they are here, committed or not.

    uv tool install modal && modal setup     # once
    modal run tools/gpu_cloud.py             # tools/gpu_check.sh
    GPU=RTX-PRO-6000 MINUTES=30 modal run tools/gpu_cloud.py \\
        --command "tools/gpu_check.sh soak 10"

GPU      the type, as Modal names it: L4, A10 (the default), L40S, ...
MINUTES  when to give up; 60 unless set. It is what limits the cost.

The command runs in this repository's root. What it prints is shown as it
runs, and what it writes to runs/ comes back, to runs/cloud/. A long run
should write to /keep instead: that is a Modal volume, which stays when the
command is interrupted (Modal then starts it again) or takes too long. See
`modal volume get mojepa-runs`.
"""

import datetime
import io
import os
import pathlib
import subprocess
import tarfile
import tempfile

import modal

GPU = os.environ.get("GPU", "A10")
MINUTES = int(os.environ.get("MINUTES", "60"))
HERE = pathlib.Path(__file__).resolve().parent.parent
MINIGRAD = HERE.parent / "minigrad"


def manifest() -> str:
    """A copy of pixi.toml without the authors' addresses."""
    lines = (HERE / "pixi.toml").read_text().splitlines(keepends=True)
    path = pathlib.Path(tempfile.mkdtemp()) / "pixi.toml"
    path.write_text("".join(x for x in lines if not x.startswith("authors")))
    return str(path)


def make_image() -> modal.Image:
    """The locked environment, then the sources, which change more often."""
    image = (
        modal.Image.debian_slim()
        .apt_install("ca-certificates", "curl", "g++")
        .run_commands(
            "curl -fsSL https://pixi.sh/install.sh"
            " | PIXI_HOME=/usr/local PIXI_NO_PATH_UPDATE=1 sh"
        )
        .add_local_file(manifest(), "/src/mojepa/pixi.toml", copy=True)
        .add_local_file(HERE / "pixi.lock", "/src/mojepa/pixi.lock", copy=True)
        # pixi.toml names it, so pixi wants it to exist
        .add_local_file(HERE / "LICENSES", "/src/mojepa/LICENSES", copy=True)
        .run_commands("cd /src/mojepa && pixi install --locked")
    )
    for name in ["mojepa", "tests", "tools", "examples"]:
        image = image.add_local_dir(HERE / name, f"/src/mojepa/{name}")
    for name in ["minigrad", "tests", "benchmarks"]:
        image = image.add_local_dir(MINIGRAD / name, f"/src/minigrad/{name}")
    return image


app = modal.App("mojepa-gpu")
KEEP = modal.Volume.from_name("mojepa-runs", create_if_missing=True)


@app.function(
    # The container imports this file too, where there is nothing to copy.
    image=make_image() if modal.is_local() else None,
    gpu=GPU,
    cpu=8,
    memory=32 * 1024,
    timeout=60 * MINUTES,
    max_containers=1,
    retries=0,
    volumes={"/keep": KEEP},
)
def run(command: str) -> tuple[int, bytes]:
    """Runs a command there.

    Returns:
        Its exit status, and runs/ as a compressed archive.
    """
    os.chdir("/src/mojepa")
    os.makedirs("runs", exist_ok=True)
    os.makedirs("build", exist_ok=True)
    # Without this, allocating memory takes most of the host's time.
    remedy = "/tmp/getcpu.so"
    subprocess.run(
        ["gcc", "-O2", "-shared", "-fPIC", "-o", remedy, "tools/getcpu.c"],
        check=True,
    )
    env = dict(os.environ, LD_PRELOAD=remedy)
    status = subprocess.run(["bash", "-c", command], env=env).returncode
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w:gz") as tar:
        tar.add("runs")
    return status, archive.getvalue()


@app.local_entrypoint()
def main(command: str = "tools/gpu_check.sh"):
    status, archive = run.remote(command)
    now = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    out = HERE / "runs" / "cloud" / f"{now}-{GPU}"
    out.mkdir(parents=True)
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(out, filter="data")
    print(f"exit status {status}; its runs/ is in {out}")
    if status != 0:
        raise SystemExit(status)
