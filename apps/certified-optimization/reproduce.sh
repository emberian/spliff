#!/bin/sh
set -eu
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
make -j2 all
./test_opt
./bench controls
if [ "${TAMPER:-0}" = 1 ]; then set -- --tamper "$@"; fi
python3 -B run.py "$@"
