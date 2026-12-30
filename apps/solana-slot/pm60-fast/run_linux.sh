#!/bin/sh
# Run inside the GPU lock. The replay and writer are separate warm processes
# on the same machine, exchanging the compact files locally after each pass.
set -eu
export OMP_NUM_THREADS=8
export OMP_WAIT_POLICY=passive
export REPLAY_DIR="${REPLAY_DIR:-$PWD/../linux}"
export SOLCAP_DIR="${SOLCAP_DIR:-$PWD/../capture}"
python3 locked.py python3 bench.py "$REPLAY_DIR/target/release/replay" --trials "${1:-5}"
