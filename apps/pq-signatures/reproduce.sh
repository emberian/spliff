#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
ulimit -c 0
export PYTHONDONTWRITEBYTECODE=1
mkdir -p results
make
python3 -B check_aggregate.py --hash-test
for mode in slh-dsa-8 slh-dsa-64 leanxmss-blake3 leanxmss-sha256; do
    ./tmp/pq_prove --check-trace "$mode" 2>&1 | tee "results/$mode-trace.log"
done
# A full batch needs tens to hundreds of GiB of scratch files.
if [ -n "${PQ_SCRATCH_LIMIT_GIB:-}" ]; then
    for mode in slh-dsa-8 slh-dsa-64 leanxmss-blake3 leanxmss-sha256; do
        python3 -B check_aggregate.py "$mode" 2>&1 | tee "results/$mode-spliff.log"
    done
fi
