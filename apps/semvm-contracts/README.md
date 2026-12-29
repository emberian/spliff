# SemVM contract receipts

The [contract adapter](state.hpp) compiles each region into a Boolean relation for
[libspliff](../../prover/libspliff/include/spliff/zk_prover_verifier.hpp).
The prover supplies packed blocks. The CPU checker derives the public terms and
the transpose of the circuit from the statement and the compiled region.
It needs no private records, execution replay or Metal device.

## Run a single receipt

Run from this directory on Apple silicon with Xcode C++20 and Python 3.
Set `SPL_TOKEN_ELF` to a local SPL Token program with SHA-256
`8190d3f7ceb6cb7a7a8d8924bff89f9f611e15ce1f806f2b6237f3311a98f697`
for SPL. The other modes can run with that variable unset.

```sh
export PYTHONDONTWRITEBYTECODE=1
make -j3 all test
./test
python3 -B check_receipt.py --tamper
```

For a shorter validation build, run `make -j3 quick`. This selects `-O1`
for the C++ binaries. A subsequent `make -j3 all` rebuilds them with the
default `-O3` for measurements.

[check_receipt.py](check_receipt.py) proves Core 2,048 once, reconstructs both
roots and all prefix images from the balance records, and runs the standalone
checker. The optional mutation test includes both the proof and public bytes.
To keep the files, use the native tools directly.

```sh
./wordcone cpu core 8 0 tmp/core.public tmp/core.proof
./check verify core 8 0 tmp/core.public tmp/core.proof
./test trace core 256
```

The arguments following the engine select the mode, lanes per column and
number of **additional** trials. Use `metal` to enable the shared Stage 1
kernels on the prover. `./test trace MODE LANES` runs execution, constraint
checks and trace packing without the outer proof.

| Region | Mode | Lanes | Records | What the region checks |
|---|---|---:|---:|---|
| SemVM | sem | 64 | 16,384 | Fuel, both halves of the 64-bit product, payment conservation and hash handles |
| SPL Token | spl | 256 | 65,536 | TransferChecked success path, duplicate accounts and checked token arithmetic |
| WETH9 | evm | 8 | 2,048 | Keccak mapping keys, funds, debit, wrapping credit and the fixed gas path |
| Core | core | 8 or 256 | 2,048 or 65,536 | Direct address keys, transfer arithmetic and fixed fee |

The packer transposes groups of 64 records and evaluates the DAG on whole
64-bit planes. For widths below 64 it groups adjacent columns. It writes
W and V directly into zero-padded in-memory bands. The streamed reader
copies each requested band into the library buffer. The same packed
allocation and proving workspace serve repeated trials of a fixed statement.
`make trace` tests the packing boundaries and the public dictionary. It
checks 65,536 SPL records with arithmetic reference outputs and duplicate
accounts. It also runs native SPL execution when `SPL_TOKEN_ELF` is set.
`make tamper` runs the Core receipt check with file mutations.

## Statement and proof

Bytes 0–31 and 32–63 hash the pre-state and post-state B4 images respectively.
The images themselves follow the roots. The checker recomputes the digests and
uses [the shared prefix check](../../prover/libspliff/include/spliff/block_pins.hpp)
to bind those images to the first witness blocks before projection. Each state
uses one or more whole blocks with zero padding. The roots cover this ordered
batch only. They give no evidence of inclusion in an external ledger.

The rest is a dictionary of visible little-endian 64-bit columns in slot order.
Tag 0 stores a constant, tag 1 a literal column, and higher tags refer to an
earlier literal at index `tag - 2`. The transcript binds the encoded dictionary,
shape, program and compiled region. The checker compares public memory keys.
The circuit constrains the private read and write versions.

The proof is the library's `SPLF` encoding. The adapter uses 256 columns,
rank-7 Shared-Block B4, the radix-4 carry bridge and the R_36 cascade
with a rank-20 terminal key and 36 blinding rings per terminal column.
State commitment coins derive deterministically from each packed state block
so an owner can reproduce the commitments. This can reveal repeated states
and permit guesses about predictable balances. Other proof masks use fresh
randomness. Use synthetic data.

## Validation scope

The short proof test covers Core 2,048. The trace checks cover all five
rows of the workload matrix, including both Core sizes. Budget memory for
the packed W and V bands and the library's opening buffers. Each band holds
256 columns of 65,536 bits. The streamed prover uses no trace scratch file.

For a recorded replay, `bench.py` runs the standalone checker on both
engines' receipts. It tests mutations on the exact Metal pair after the
timed calls, then obtains the published proof length from the file on disk.
Full-size proof timings, hiding properties and the numerical security target
remain unverified.
