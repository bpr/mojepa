#!/bin/bash
# Download Moving MNIST (one file of 820 MB) into DIR. Run from the
# repository root:
#
#     tools/get_moving_mnist.sh [DIR]        # DIR defaults to data
set -euo pipefail
dir=${1:-data}
name=mnist_test_seq.npy
url=https://www.cs.toronto.edu/~nitish/unsupervised_video/$name
size=819200096
if [ -f "$dir/$name" ]; then
    echo "$dir/$name is already there"
    exit 0
fi
mkdir -p "$dir"
partial=$(mktemp "$dir/moving-mnist.XXXXXX")
trap 'rm -f "$partial"' EXIT
curl -fL --progress-bar -o "$partial" "$url"
if [ "$(stat -c %s "$partial")" != "$size" ]; then
    echo "the download is not $size bytes long" >&2
    exit 1
fi
chmod 644 "$partial"
mv "$partial" "$dir/$name"
trap - EXIT
echo "saved as $dir/$name"
