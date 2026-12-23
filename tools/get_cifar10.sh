#!/bin/bash
# Download CIFAR-10 (the binary version, 170 MB) and unpack it into
# DIR/cifar-10-batches-bin. Run from the repository root:
#
#     tools/get_cifar10.sh [DIR]        # DIR defaults to data
set -euo pipefail
dir=${1:-data}
url=https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz
md5=c32a1d4ab5d03f1284b67883e8d87530
if [ -f "$dir/cifar-10-batches-bin/test_batch.bin" ]; then
    echo "$dir/cifar-10-batches-bin is already there"
    exit 0
fi
mkdir -p "$dir"
archive=$(mktemp "$dir/cifar-10.XXXXXX")
trap 'rm -f "$archive"' EXIT
curl -fL --progress-bar -o "$archive" "$url"
echo "$md5  $archive" | md5sum -c --quiet -
tar -xzf "$archive" -C "$dir" --no-same-owner cifar-10-batches-bin
echo "unpacked into $dir/cifar-10-batches-bin"
