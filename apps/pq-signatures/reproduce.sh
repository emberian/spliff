#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
ulimit -c 0
mkdir -p results
make
python3 ../../scripts/locked.py ./ef_pq_bench selftest 2>&1 | tee results/selftest.log
python3 ../../scripts/locked.py ./ef_pq_bench slh-dsa-8 5 1 2>&1 | tee results/slh-dsa-8.log
python3 ../../scripts/locked.py ./ef_pq_bench slh-dsa-64 5 1 2>&1 | tee results/slh-dsa-64.log
python3 ../../scripts/locked.py ./ef_pq_bench leanxmss-blake3 5 1 2>&1 | tee results/leanxmss-blake3.log
python3 ../../scripts/locked.py ./ef_pq_bench leanxmss-sha256 5 1 2>&1 | tee results/leanxmss-sha256.log
