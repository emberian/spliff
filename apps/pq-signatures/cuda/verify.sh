#!/bin/sh
# Time nine standalone verifications per workload on one logical CPU.
# Usage, from the staged directory and under the host's benchmark lock:
#   sh verify.sh RESULTS > verify.csv
set -eu
for w in leanxmss-blake3 leanxmss-sha256 slh-dsa-64; do
    i=0
    while [ $i -lt 9 ]; do
        t=$((1 + i % 5))
        OMP_NUM_THREADS=1 taskset -c "${CORE:-2}" /usr/bin/time -f "PEAK,$w,%M" \
            ./pq_cuda_verify $w "$1/$w-$t.public" "$1/$w-$t.proof" 2>&1
        i=$((i + 1))
    done
done
