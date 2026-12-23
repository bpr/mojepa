#!/bin/bash
# Run the test files, a few at a time. Run from the repository root:
# pixi run test, or pixi run test tests/test_optim.mojo for one file.
# MOJO_FLAGS is passed to `mojo run` (e.g. "-D ASSERT=none").
files=("$@")
if [ ${#files[@]} -eq 0 ]; then
    files=(tests/test_*.mojo)
fi
logs=$(mktemp -d)
trap 'rm -rf "$logs"' EXIT
export logs
run() {
    log="$logs/$(basename "$1").log"
    if mojo run $MOJO_FLAGS -I . -I tests -I ../minigrad "$1" >"$log" 2>&1; then
        echo "ok   $1: $(grep Summary "$log")"
    else
        echo "FAIL $1"
        # minigrad's deprecation warnings would bury the failure
        grep -E 'error:|FAIL|Error|Unhandled' -A 6 "$log" | head -60
        exit 1
    fi
}
export -f run
if printf '%s\n' "${files[@]}" | xargs -P 4 -I {} bash -c 'run {}'; then
    echo "All test files passed."
else
    echo "Some test files FAILED."
    exit 1
fi
