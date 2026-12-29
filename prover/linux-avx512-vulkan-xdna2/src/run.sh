#!/bin/bash
set -euo pipefail
ulimit -c 0
export TMPDIR="$PWD" XDG_CACHE_HOME="$PWD/.cache" MESA_SHADER_CACHE_DISABLE=true
export OMP_NUM_THREADS="$1" OMP_DYNAMIC=false OMP_PROC_BIND=close OMP_PLACES=threads OMP_WAIT_POLICY=PASSIVE
bin=./cone-$2
mode=$3
hashes=raw-v2.sha256
if [[ $2 == compat ]]; then hashes=../wire.sha256; fi
trials=$4
verify=$5
shift 5
date -Is; cat /proc/loadavg; grep Cpus_allowed_list /proc/self/status
if [[ $mode == plain ]];then "$bin" plain sha "$trials"; exit; fi
for work in "$@"; do
    file="$work.proof"
    [[ $work == sha || $work == simon ]] && [[ ! -e $file && ! -L $file ]] || exit 2
    clean(){ if [[ -f $file ]];then stat -c 'cleanup %n %s bytes' "$file"; rm -- "$file"; fi; }
    trap clean EXIT
    "$bin" "$mode" "$work" "$trials"
    sha256sum "$file" "$work.public"
    grep -F "  $work." "$hashes" | sha256sum -c -
    "$bin" verify "$work" "$verify"
    clean
    trap - EXIT
done
