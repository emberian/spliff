#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
for run in gpu cpu replay; do
    bash "run-$run.sh" | tee "$run.log"
done
python3 summarize.py --replay
