#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-only
set -eu
cd "$(dirname "$0")"
work=$(mktemp -d "${TMPDIR:-/tmp}/pm60-add.XXXXXXXX")
trap 'rm -f "$work/bench"; rmdir "$work"' EXIT
cc -O2 bench.c bench.S -o "$work/bench"
case "$(uname -s)" in
    Darwin)
        python3 - "$work/bench" <<'PY'
import fcntl
import subprocess
import sys

with open("/tmp/spliff-host-bench.lock", "a") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    subprocess.run([sys.argv[1]], check=True)
PY
        ;;
    *) flock /tmp/spliff-host-bench.lock "$work/bench" ;;
esac
