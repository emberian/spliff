#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
ulimit -c 0
export PYTHONDONTWRITEBYTECODE=1
mkdir -p results
make
python3 -B check_aggregate.py --hash-test
for mode in slh-dsa-8 slh-dsa-64 leanxmss-blake3 leanxmss-sha256; do
    python3 -B check_aggregate.py "$mode" --tamper 2>&1 | tee "results/$mode-spliff.log"
done
