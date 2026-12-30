#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-only
# Run from a SPLIFF checkout. All compilation takes place in a private overlay.
set -eu
if [ "$#" -ne 2 ]; then
    echo "usage: sh reproduce.sh SINTER_SOURCE TRJITT_SOURCE" >&2
    exit 2
fi
here=$(CDPATH='' cd -- "$(dirname "$0")" && pwd)
mach=$(CDPATH='' cd -- "$1" && pwd)
trjitt=$(CDPATH='' cd -- "$2" && pwd)
work=$(mktemp -d "${TMPDIR:-/tmp}/pm60-proof.XXXXXXXX")
echo "Checking in $work"
cp -R "$mach/Sinter" "$mach/Sinter.lean" "$mach/lean-toolchain" "$mach/lakefile.lean" "$work/"
for dir in Trjitt Arm ZellicX86 Tactics Specs ffi include; do
    cp -R "$trjitt/$dir" "$work/"
done
cp "$here"/*.lean "$here"/Cargo.toml "$here"/Cargo.lock "$here"/meter.rs "$here"/pack.py "$work/"
cd "$work"
cat >>lakefile.lean <<'LEAN'

lean_lib PM60Project where
  roots := #[`Field, `Machine, `Multiply, `Slot, `Store, `Weave, `Splices, `Order, `Handler, `Audit, `Budget]

lean_exe metercheck where
  root := `Main
LEAN

jobs=${JOBS:-3}
if [ "$(uname -s)" = Darwin ]; then jobs=1; fi
export LEAN_NUM_THREADS="$jobs"
lake build metercheck Sinter.Splice.NativeContract
lake env lean -j1 -o .lake/build/lib/lean/Native.olean Native.lean
lake env lean -j1 --run EmitNative.lean bytes
.lake/build/bin/metercheck bytes
python3 -B pack.py bytes
CARGO_PROFILE_DEV_DEBUG=0 cargo run -j "$jobs" --bin meter -- bytes >bytes/agave.csv
cmp "$here/Cargo.lock" Cargo.lock
cat bytes/agave.csv
python3 -B "$here/check.py" "$work/bytes"
diff -rq "$here/bytes" "$work/bytes"
echo "PASS  all emitted bytes and meter records match"

