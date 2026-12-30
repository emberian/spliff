# Integer MXU panels

Build the Rust library for the machine running Python. On a TPU runtime
with JAX installed, place the Linux library next to the Python files.

```sh
cargo build --release -p spliff-cli --lib
python tpu/test_mxu.py
python tpu/probe.py --lib target/release/libspliff_ffi.so
```

For local differential testing use `--allow-cpu` and select the
`.dylib` on macOS. The probe prints the actual JAX device, checks
contractions against NumPy, synchronizes timed calls, and tests a
two-panel fold separately from the small receipt. TPU runs also exercise
the explicit Pallas VMEM tile path.

```python
from pathlib import Path
from mxu_srel_engine import Engine

engine = Engine("libspliff_ffi.so", Path("table.srel").read_bytes(), pallas=True)
z, cm = engine.fold(statement, planes, check_cpu=True)
wire = engine.prove(statement, planes)
assert engine.verify(statement, wire)
```

`statement` is bytes. `planes` is a binary NumPy matrix with public input
planes followed by hints, one column per logical row. The C ABI currently
accepts one table without cross-table links or memory spaces. Rust decodes
the schedule, expands the key and projection signs, and draws signed
weights only after absorbing every column image, Gram and Bin1. The
device keeps W for the resulting fold. This implementation transfers
panel products to Rust for that transcript, then checks the final B4
image against the folded column images.

`Engine.global_fold(statement, planes, check_cpu=True)` returns the full
column images, packed triangle, signed Bin1 responses, challenge and
18-column Z. It uses a shared column number across panels and draws
Bin1 after absorbing the images. Rust controls transcript framing and JAX
computes the contractions. A partial panel contributes live-mask complements
to the cone. The Rust comparison covers all five arrays. The single-table
ABI bounds the stacked height to keep even the worst-case two-level
projection in signed 32 bits. Rebuild the library for the v2 cone schedule.

The shared direct opening requires compact inputs again to check the
matrix rows. Its size limits are independent of the panel engine.
`fold` returns Stage 1 data only. `prove` raises if the shared prover
cannot produce a verified SPLF60 receipt. The shared prover samples
fresh randomness, so repeated receipts for the same state can differ.

`Engine.prove_b4(statement, planes)` uses the device trace and binary NTT
for the standalone B4 receipt. The host receives packed rows and the
individual column images, then computes the projection, Gram, signed fold,
quotient and PCS. Verification needs only the SREL, statement and receipt.
Use the matching rebuilt library for the B4 key and finish entry points.
