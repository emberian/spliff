# Integer MXU panels

Build the library for the Python host. The JAX tests include a CPU
interpreter check of the optional Pallas tile kernel.

```sh
cargo build --release -p spliff-cli --lib
python3 -B tpu/test_mxu.py
python3 -B tpu/probe.py --lib target/release/libspliff_ffi.so
```

For local differential tests, add `--allow-cpu` to the probe and select
the `.dylib` on macOS. Use a matching build of the Rust shared library.
The [v5e measurements and reproduction commands](../benchmarks/e2e/tpu_v5e_roofline.md)
cover the full hash workloads.

```python
from pathlib import Path
from mxu_srel_engine import Engine, pack_planes

engine = Engine("libspliff_ffi.so", Path("table.srel").read_bytes())
words = pack_planes(planes)
z, cm = engine.fold(statement, words, rows=planes.shape[1], check_cpu=True)
wire = engine.prove_b4(statement, words, rows=planes.shape[1])
assert engine.verify(statement, wire)
```

Pass statement bytes and a matrix of public planes followed by hints.
Each unpacked column is one logical row. A uint32 input contains 32
consecutive rows per word, least significant bit first. Supply `rows=`
when the last word is partial. Reuse the engine to retain compiled
programs and prepared public keys. The ABI accepts one table without
cross-table links or memory spaces.

## Replay panels

`Engine.fold` returns the signed folded vector and its B4 image. Rust's
default panel width is selected by the relation. An explicit `k=256` or
`k=1024` changes the panel transcript. Use the same width on both sides
of a differential comparison.

The first executable traces packed operands, evaluates the Boolean cone,
and streams the Gram, 256-row panel projection and column images. Rust
hashes complete panels in parallel, merges them in order and handles a
short tail separately. The second executable reads the saved packed
trace and folds with the resulting challenges. `check_cpu=True` also
compares the ordered transcript digest, signed fold and both B4 residues
with the Rust CPU engine.

`Engine.prove` uses the default replay width and the direct opening for
supported small relations. The host checks the compact inputs again
during that opening.

## Shared columns

Rebuild the Rust library and Python client together. The `spliff_tpu_rounds_v3`
projection callback receives the tensor row count as its first argument
and returns a u64 Gram triangle. JAX accumulates low and high
u32 words with carry, including on devices without 64-bit array support.
The separate `spliff_tpu_global_v2` phase 0 returns three u32 values before
the key, giving K, the column height and the number of bytes per Gram entry.
This last value is four or eight, as determined by the explicit layout.


`Engine.prove_b4` uses the verifier's standalone layout. For eligible
B4 tables the trace remains on the device. The host commits C, supplies
the three TensorBin1 factors, commits the 768-row Y and the Gram
triangle, then supplies one K by 18 challenge. The device computes the
signed response and checks the i16 range before returning Z. Rust owns
the quotient checks, range argument and terminal opening. For wider
tables the PM60 opening also receives packed rows for its host column
commitment. The method verifies the serialized SPLF60 receipt before
returning it.

`Engine.global_fold` exposes the separate two-factor, 256-row global
transcript. It returns C, the packed triangle, Y, alpha and Z. A partial
panel contributes live-mask complements. `check_cpu=True` compares all
five arrays. The host bounds the stacked height so the worst-case
projection fits signed 32-bit accumulators.
