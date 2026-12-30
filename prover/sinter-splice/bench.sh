#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-only
set -eu
cd "$(dirname "$0")"
work=$(mktemp -d "${TMPDIR:-/tmp}/pm60-add.XXXXXXXX")
trap 'rm -f "$work/bench" "$work/bench.o" "$work/bench.rs"; rmdir "$work"' EXIT
cc -c bench.S -o "$work/bench.o"
cat >"$work/bench.rs" <<'RS'
use std::time::Instant;
extern "C" {
    fn chain(inc: *const u64, acc: *mut u64, trips: u32);
}
fn main() {
    let trips: u32 = 500_000;
    let n: u64 = 128 * u64::from(trips);
    let inc: [u64; 2] = [399, 1_048_575];
    println!("trial,vector_adds,elapsed_ns,ns_per_vector");
    for trial in -2..11 {
        let mut x: [u64; 2] = [1_152_921_504_606_846_576, 17];
        let t0 = Instant::now();
        unsafe { chain(inc.as_ptr(), x.as_mut_ptr(), trips) };
        let ns = t0.elapsed().as_nanos() as u64;
        assert_eq!(x[0], 1_152_921_504_606_846_576u64.wrapping_add(n.wrapping_mul(inc[0])));
        assert_eq!(x[1], 17u64.wrapping_add(n.wrapping_mul(inc[1])));
        if trial >= 0 {
            println!("{trial},{n},{ns},{:.6}", ns as f64 / n as f64);
        }
    }
}
RS
rustc -O "$work/bench.rs" -C link-arg="$work/bench.o" -o "$work/bench"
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
