#!/bin/sh
# Run from a staged directory: one cold and N warm proofs per guest, then
# standalone checks of every receipt. Output is one JSON object per line.
set -eu
cd "$(dirname "$0")"
trials="${1:-5}"
cycles="${2:-1048576}"
checks="${3:-5}"
shift 3 2>/dev/null || true
guests="${*:-fibonacci ram_pointer_chase sha256_guest chain50}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-$(nproc)}" OMP_WAIT_POLICY=ACTIVE CUDA_CACHE_DISABLE=1
for g in $guests; do
    echo "GUEST $g"
    ./rv warm "$g.bin" "$g.claim" "$g.proof" "$cycles" "$trials"
    i=0
    while [ "$i" -le "$trials" ]; do
        j=0
        while [ "$j" -lt "$checks" ]; do
            ./check "$g.claim-$i" "$g.proof-$i"
            j=$((j + 1))
        done
        i=$((i + 1))
    done
done
