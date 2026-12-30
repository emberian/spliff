# SemVM contract receipts

The [contract adapter](state.hpp) compiles each region into a Boolean relation for
[libspliff](../../prover/libspliff/include/spliff/zk_prover_verifier.hpp).
The prover supplies packed blocks. The CPU checker derives the public terms and
the transpose of the circuit from the statement and the compiled region.
It needs no private records, execution replay or Metal device.

## Run a single receipt

Run from this directory with make, Python 3 and a C++20 compiler.
On Apple silicon, Xcode builds the CPU and Metal 4 paths. On Linux x86-64,
use Clang, a recent glibc with `arc4random_buf` and OpenSSL development
headers for the program digest. The [Linux build](linux.mk) uses
`-O3 -march=native -pthread` and the bundled BLAKE3 runtime dispatcher.
Build on the machine where the binaries will run.

The four Linux provers use the library's native thread pool. The
[worker adapter](fixed_pool.hpp) keeps the same set of workers active
for every parallel call, even when a loop has fewer iterations. This
avoids a stall when the active set grows between consecutive calls. The
library's internal blob hashing loop runs serially with unchanged chunk
boundaries. The Linux test alternates 10,000 short and full batches
and checks that each iteration executes once.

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
number of **additional** trials. On macOS, use `metal` to enable the shared Stage 1
kernels on the prover. `./test trace MODE LANES` runs execution, constraint
checks and trace packing without the outer proof.

| Region | Mode | Lanes | Records | What the region checks |
|---|---|---:|---:|---|
| SemVM | sem | 64 | 16,384 | Fuel, both halves of the 64-bit product, payment conservation and hash handles |
| SPL Token | spl | 256 | 65,536 | TransferChecked success path, duplicate accounts and checked token arithmetic |
| WETH9 | evm | 8 or 256 | 2,048 or 65,536 | Keccak mapping keys, funds, debit, wrapping credit and the fixed gas path |
| Core | core | 8 or 256 | 2,048 or 65,536 | Direct address keys, transfer arithmetic and fixed fee |

## Trace memory

[Trace](circuit.hpp) writes the requested W or V band directly into the
prover's 2 MiB buffer. It transposes 64 records at a time, grouping adjacent
columns for widths below 64. The callback clears partial and empty bands,
including padding past the shorter matrix. Repeated reads recompute the
same bits from the executed records. There is no trace file.

Worker register arrays share a 16 MiB budget. For WETH9 above 16 lanes,
band zero checks the full execution. Later bands walk back from the
requested wires to select the operations they need. On both sides of
verification the field check uses the sum of squared row bounds, counting
the extra carry rows of each multi-bit gate. The prover uses 512-ring
opening tiles and folds the first opening until the two residual tables
fit in 128 MiB. On macOS, a cascade key whose expanded float planes
exceed 256 MiB uses the paged CPU commitment. Metal still handles Stage 1
and smaller commitments when selected.

`make trace` checks every Core width from 8 through 512, SemVM, WETH9 and
65,536 SPL arithmetic records with duplicate accounts. Set `SPL_TOKEN_ELF`
to include native execution. Run `./test trace evm 256` for the largest
WETH9 trace. The tests compare sampled bits with scalar evaluation across
every band, poison the destination and repeat reads. They enforce a 24 MiB
limit on the band and trace buffers together.

For a 65,536-record batch the old W and V allocation was 4 MiB times the
number of bands. The trace column below counts the caller's band and the
capacity of the register, witness index and operation selection buffers.
SPL and Core use 24 workers. The register budget limits WETH9 to four.

| Region | Bands per matrix | Old W + V (MiB) | Trace (MiB) | Opening digits (MiB) |
|---|---:|---:|---:|---:|
| SPL Token | 22 | 88 | 4.90 | 190.85 |
| Core | 28 | 112 | 4.73 | 242.81 |
| WETH9 | 911 | 3,644 | 21.99 | 7,889.14 |

The process also holds execution records, the public dictionary, state
images, keys and opening buffers. The last column comes from
`StreamedRelation::witness_digit_bytes()` for the prefix-bound relation.
These digits alone exceed 24 MiB. Budget for the whole process when
choosing a batch size.

One full `./wordcone metal evm 256 0 tmp/job.public tmp/job.proof` run
on Apple silicon produced a 267,144-byte proof for all 65,536 transfers.
Single-threaded checkers on macOS and Linux x86-64 both accepted it.
Peak macOS RSS from
`/usr/bin/time -l` was 9.73 GiB for the prover and 403.47 MiB for the
checker. This was a functional check on a busy machine. The Linux
timings below use separate runs.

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

## Replay

`make tamper` checks the Core receipt and runs file mutations.
[bench.py](bench.py) runs CPU proving on Linux and compares CPU and
Metal receipts on macOS. Use `--large-core-only` to skip the ELF
requirement. [tables.py](tables.py) reads the resulting matrix. The
checked-in historical matrix uses an older wire format.

## Linux CPU measurements

The [runner](bench_linux.py) measures one receipt per process.
Each row covers three fresh prover processes and three standalone checker
processes. The checker was pinned to logical CPU 2. Wall time includes setup
and file I/O. The prover had all 24 logical CPUs. The Ryzen used Clang 21
with AVX-512. The i9 used Clang 19 with AVX2. Both used the release build
against libspliff at `7784303`.

Proof bytes are the three file sizes in run order. Blinding changes the
encoded length. Peak RSS is the maximum for each process type from `wait4`.

| Batch | CPU | Proof bytes | Prove median ms | Prove min–max ms | Verify median ms | Peak MiB, prove / verify | Rejected |
|---|---|---:|---:|---:|---:|---:|---:|
| Core 2,048 | Ryzen AI 9 HX PRO 370 | 124660 / 124684 / 124687 | 3839.2 | 3793.9–3871.2 | 658.1 | 338.6 / 45.0 | 25/25 |
| Core 2,048 | Core i9-12900 | 124670 / 124665 / 124669 | 3490.2 | 3469.5–3584.3 | 753.5 | 337.9 / 44.0 | 25/25 |
| SPL 65,536 | Ryzen AI 9 HX PRO 370 | 128522 / 128507 / 128510 | 25691.3 | 25590.0–25819.0 | 1996.2 | 577.6 / 65.0 | 25/25 |
| SPL 65,536 | Core i9-12900 | 128511 / 128556 / 128518 | 24459.9 | 23367.4–24564.9 | 2320.9 | 576.0 / 63.7 | 25/25 |
| Core 65,536 | Ryzen AI 9 HX PRO 370 | 129956 / 129905 / 129937 | 33231.9 | 33040.8–33265.3 | 2898.4 | 859.2 / 65.0 | 25/25 |
| Core 65,536 | Core i9-12900 | 129947 / 129927 / 129921 | 31881.9 | 30981.4–31993.2 | 3434.6 | 858.0 / 64.0 | 25/25 |
| WETH9 2,048 | Ryzen AI 9 HX PRO 370 | 130165 / 130175 / 130181 | 34298.8 | 34168.9–34511.0 | 3633.3 | 607.8 / 65.0 | 25/25 |
| WETH9 2,048 | Core i9-12900 | 130182 / 130195 / 130184 | 33132.2 | 33014.3–34320.7 | 4379.6 | 606.0 / 64.3 | 25/25 |
| SemVM 16,384 | Ryzen AI 9 HX PRO 370 | 130460 / 130421 / 130422 | 35078.4 | 34742.4–35093.3 | 3780.1 | 670.4 / 57.4 | 25/25 |
| SemVM 16,384 | Core i9-12900 | 130446 / 130455 / 130440 | 34587.1 | 34469.5–34889.2 | 4555.1 | 669.1 / 56.5 | 25/25 |

The runner waited for less than one CPU of background work over a second
and retried samples exceeding that average after subtracting child CPU time
and allowing two clock ticks for rounding. The timed runs held an exclusive
host lock. After timing, the final receipt passed its positive control and
rejected five framing changes, 16 single-bit flips and four multi-bit flips.

Set `SPL_TOKEN_ELF` as described above before including `spl256`.

```sh
make -j2 all
python3 -B bench_linux.py --cpu 2 --trials 3 core8 spl256 core256 evm8 sem64
```

On a shared machine, add `--lock PATH` with the same existing advisory
lock file used by the other benchmark jobs.
