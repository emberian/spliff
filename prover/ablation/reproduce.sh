#!/bin/sh
set -eu
cd "$(dirname "$0")"
destination="${1:-replay-$(date -u +%Y%m%d-%H%M%S)}"
if [ -e "$destination" ]; then
    echo "Choose an unused output path. $destination already exists." >&2
    exit 2
fi
ulimit -c 0
make -j4
python3 ../../scripts/locked.py ./bench fixtures
python3 ../../scripts/locked.py python3 -u run.py "$destination"
python3 analyze.py "$destination"
