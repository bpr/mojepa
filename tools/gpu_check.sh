#!/bin/bash
# Finds out what a GPU can take, from the smallest step up, and stops at the
# first sign of trouble. Run from the repository root:
#
#   tools/gpu_check.sh             # info, kernels, tests, steps
#   tools/gpu_check.sh STAGE...    # only these
#   tools/gpu_check.sh soak 10     # train for 10 minutes, at a small batch
#
# info     what the machine has, and whether to go on
# kernels  compiles every model's GPU programs; needs `ptxas`, and no GPU
# tests    the GPU tests of minigrad and mojepa, one file at a time
# steps    a few steps of each model, doubling the batch while it fits
# soak     only when asked for: MODEL (image) at BATCH (32) for minutes
#
# MINIGRAD_CUDA_MEMORY=N  the most GPU memory to use, in MiB, instead of 60%
#                         of what is free
# RAM_MIB=N               the most of the machine's memory, instead of 60%
# MODELS="image ac"       only these of: image vit video ac planning
# DEVICE=cpu              rehearse `steps` and `soak` without a GPU
# ALLOW_DISPLAY=1         go on although the GPU drives a display
#
# Logs go to runs/gpu_check/.
set -u
cd "$(dirname "$0")/.."
device=${DEVICE:-cuda}
models=${MODELS:-image vit video ac planning}
slow_ms=500 # a kernel slower than this ends the climb of its model
started=$(date '+%Y-%m-%d %H:%M:%S')
out="runs/gpu_check/$(date +%Y%m%d-%H%M%S)"
mkdir -p "$out" build
if [ "$device" = cpu ]; then
    export CUDA_VISIBLE_DEVICES=-1
fi

say() { echo "$@" | tee -a "$out/summary.txt"; }
stop() {
    say "STOPPED: $*"
    say "Nothing more was run. Logs are in $out."
    exit 1
}
smi() {
    timeout 20 nvidia-smi --query-gpu="$1" --format=csv,noheader,nounits |
        head -1
}

# The driver's messages since the start; status 2 if they cannot be read.
xid() {
    local text
    text=$(journalctl -k --since "$started" 2>/dev/null) || return 2
    [ -n "$text" ] || return 2
    grep 'NVRM: Xid' <<<"$text"
}

# After every run: whether the driver still answers and has not complained.
healthy() {
    [ "$device" = cuda ] || return 0
    local state
    state=$(smi temperature.gpu,memory.used) ||
        stop "the driver does not answer"
    if errors=$(xid); then
        stop "the driver reported an error: $errors"
    fi
    echo "$state" >>"$out/temperature_and_memory.csv"
}

ram_free=$(awk '/MemAvailable/ {print int($2 / 1024)}' /proc/meminfo)
ram=${RAM_MIB:-$((ram_free * 60 / 100))}
if systemd-run --user --scope --quiet true 2>/dev/null; then
    capped() {
        systemd-run --user --scope --quiet -p MemoryMax="${ram}M" \
            -p MemorySwapMax=0 "$@"
    }
else
    say "note: no systemd-run here, so the machine's memory is not capped"
    capped() { "$@"; }
fi

look() { # chooses the cap on GPU memory, and refuses a GPU in use
    [ "$device" = cuda ] || return 0
    command -v nvidia-smi >/dev/null || stop "there is no nvidia-smi"
    local free
    free=$(smi memory.free) || stop "nvidia-smi finds no GPU"
    if [ "$(smi display_active)" = Enabled ] &&
        [ "${ALLOW_DISPLAY:-0}" != 1 ]; then
        stop "this GPU drives a display. A fault would take the desktop" \
            "with it. ALLOW_DISPLAY=1 overrides this"
    fi
    export MINIGRAD_CUDA_MEMORY=${MINIGRAD_CUDA_MEMORY:-$((free * 60 / 100))}
}

info() {
    if [ "$device" = cuda ]; then
        say "GPU: $(smi name,driver_version), $(smi memory.total) MiB," \
            "$(smi memory.free) MiB free; using up to" \
            "$MINIGRAD_CUDA_MEMORY MiB"
        xid >/dev/null
        [ $? = 2 ] && say "note: cannot read the kernel's log, so driver" \
            "errors (Xid) will only show as failures"
    fi
    say "CPU: $(nproc) threads, $ram_free MiB of memory free; using up to" \
        "$ram MiB"
}

build() {
    [ -n "${built:-}" ] && return
    echo "compiling tools/gpu_check.mojo"
    pixi run mojo build -I . -I ../minigrad -o build/gpu_check \
        tools/gpu_check.mojo >"$out/build.log" 2>&1 ||
        stop "it does not compile: see $out/build.log"
    built=1
}

kernels() {
    local ptxas bad model
    ptxas=$(command -v ptxas || ls /usr/local/cuda/bin/ptxas 2>/dev/null)
    if [ -z "$ptxas" ]; then
        say "kernels: skipped, there is no ptxas (the driver compiles them" \
            "in the next stages)"
        return
    fi
    build
    for model in $models; do
        local log="$out/kernels_$model.log" dir="$out/ptx/$model"
        CUDA_VISIBLE_DEVICES=-1 capped timeout 300 build/gpu_check "$model" \
            "$(first "$model")" cpu "kernels=$dir" >"$log" 2>&1 ||
            stop "kernels of $model: see $log"
        bad=$(find "$dir" -name '*.ptx' -print0 | xargs -0 -P 4 -I {} sh -c \
            "gpu=sm_75; grep -q '^.target sm_80' {} && gpu=sm_80
            '$ptxas' --gpu-name \$gpu -o /dev/null {} >>'$log' 2>&1 ||
                echo {}")
        [ -z "$bad" ] || stop "these do not compile: $bad"
        say "kernels: $model: $(grep '^KERNELS' "$log" | cut -d' ' -f2-)"
        grep -q ' left=0$' "$log" ||
            say "note: some kernels of $model would run on the CPU: $log"
    done
}

# minigrad's tests run in this project's environment too, so that its own,
# with the packages it builds, need not be installed.
run_tests() { # DIRECTORY FILE
    local log
    log="$PWD/$out/$(basename "$(realpath "$1")")_$(basename "$2" .mojo).log"
    capped timeout 900 pixi run mojo run -I . -I "$1/tests" -I ../minigrad \
        "$1/$2" >"$log" 2>&1 ||
        { healthy; stop "$1/$2 failed: see $log"; }
    healthy
    # Without a GPU the tests skip themselves, and pass.
    if skipped=$(grep -m 1 'skipped:' "$log"); then
        stop "$1/$2 could not use the GPU: $skipped"
    fi
    say "tests: $1/$2: ok"
}

tests() {
    if [ "$device" = cpu ]; then
        say "tests: skipped on the CPU"
        return
    fi
    run_tests ../minigrad tests/test_device.mojo
    run_tests ../minigrad tests/test_gpu_kernels.mojo
    run_tests ../minigrad tests/test_autocast.mojo
    run_tests . tests/test_image_training.mojo
    run_tests . tests/test_video_training.mojo
    run_tests . tests/test_ac_video_training.mojo
}

first() {
    case $1 in
        image | vit) echo 16 ;;
        video) echo 1 ;;
        ac) echo 8 ;;
        planning) echo 25 ;;
    esac
}

last() { # the default batch size
    case $1 in
        image) echo 256 ;;
        vit) echo 512 ;;
        video) echo 64 ;;
        ac) echo 384 ;;
        planning) echo 200 ;;
    esac
}

field() { sed -n "s/^RESULT.* $1=\([^ .]*\).*/\1/p" "$2"; }

climb() { # MODEL
    local model=$1 batch most limit=$((ram / 2))
    batch=$(first "$model")
    most=$(last "$model")
    [ "$device" = cuda ] && limit=$MINIGRAD_CUDA_MEMORY
    while true; do
        local log="$out/steps_${model}_$batch.log" slowest
        # First waiting for every kernel, which times each and never queues
        # much work, then at full speed.
        MINIGRAD_DEBUG=2 capped timeout 300 build/gpu_check "$model" \
            "$batch" "$device" >"$log.kernels" 2>&1 ||
            { healthy; stop "$model at $batch: see $log.kernels"; }
        healthy
        # The first runs include compiling, but planning, which replays its
        # kernels from then on, has no others that are timed.
        slowest=$(awk '/^TIMED/ {on = 1}
            /^(gemm|blocks)/ && $2 > all {all = $2}
            /^(gemm|blocks)/ && on && $2 > most {most = $2}
            END {printf "%.1f", (most ? most : all) / 1000}' "$log.kernels")
        capped timeout 300 build/gpu_check "$model" "$batch" "$device" \
            >"$log" 2>&1 || { healthy; stop "$model at $batch: see $log"; }
        healthy
        local buffers staged
        buffers=$(field buffers "$log")
        staged=$(field staged "$log")
        say "steps: $model at $batch: $(field ms "$log") ms per step," \
            "$buffers MiB of tensors, $(field held "$log") MiB held," \
            "slowest kernel $slowest ms"
        [ "$staged" = 0 ] ||
            say "note: $staged kernels of $model ran on the CPU"
        if [ "$batch" -ge "$most" ]; then
            return
        fi
        # Twice the batch may need a little more than twice the memory.
        if [ $((buffers * 22 / 10)) -gt "$limit" ]; then
            say "steps: $model: no larger, at most $limit MiB"
            return
        fi
        if awk "BEGIN {exit !($slowest * 2 > $slow_ms)}"; then
            say "steps: $model: no larger, its kernels would be too slow"
            return
        fi
        batch=$((batch * 2 < most ? batch * 2 : most))
    done
}

steps() {
    build
    local model
    for model in $models; do
        climb "$model"
    done
}

soak() { # MINUTES
    build
    local model=${MODEL:-image} batch=${BATCH:-32} log="$out/soak.log"
    say "soak: $model at $batch for $1 minutes; Ctrl-C ends it"
    capped timeout $(($1 * 60 + 300)) build/gpu_check "$model" "$batch" \
        "$device" "minutes=$1" >"$log" 2>&1 &
    local run=$!
    trap 'kill $run 2>/dev/null; exit 130' INT TERM
    while kill -0 $run 2>/dev/null; do
        sleep 5
        if [ "$device" = cuda ] && errors=$(xid); then
            kill $run
            stop "the driver reported an error: $errors"
        fi
    done
    wait $run || { healthy; stop "see $log"; }
    healthy
    say "soak: $(grep '^RESULT' "$log" | cut -d' ' -f2-)"
}

for model in $models ${MODEL:-}; do
    [ -n "$(first "$model")" ] || stop "no model '$model'"
done
if [ "${1:-}" = soak ]; then
    [[ "${2:-}" =~ ^[1-9][0-9]*$ ]] || stop "soak needs a number of minutes"
    look
    info
    soak "$2"
else
    stages=("$@")
    [ ${#stages[@]} -gt 0 ] || stages=(info kernels tests steps)
    for stage in "${stages[@]}"; do
        case $stage in
            info | kernels | tests | steps) ;;
            *) stop "no stage '$stage'" ;;
        esac
    done
    # Only `kernels` does without the GPU.
    [ "${stages[*]}" = kernels ] || look
    for stage in "${stages[@]}"; do
        "$stage"
    done
fi
say "All of it passed. Logs are in $out."
