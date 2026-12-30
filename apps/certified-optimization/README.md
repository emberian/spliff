# Certified optimization

The prover solves a batch, compiles the [integer certificate equations](relation.hpp) to `CONE1` and calls [`spliff::prove_cone_zk`](../../prover/libspliff/include/spliff/zk_prover_verifier.hpp). The standalone CPU verifier rebuilds the descriptor for the specified workload and calls `spliff::verify_cone_zk`. It never needs the solver, the witness or a prover-supplied circuit.

## Run

Run from this directory with make, Python 3 and C++20. On Apple silicon,
use Xcode with Metal 4. On Linux x86-64, use Clang and a glibc with
`arc4random_buf`. The [Linux rules](../semvm-contracts/linux.mk) build
for the local CPU with `-O3 -march=native -pthread` and use BLAKE3's
runtime SIMD dispatch. Build on each target machine.

```sh
export PYTHONDONTWRITEBYTECODE=1
make -j2 test
make tamper
bash reproduce.sh
```

For a shorter validation build, run `make -j3 quick`. This selects `-O1`
for the C++ binaries. A subsequent `make -j3 all` rebuilds them with the
default `-O3` for measurements.

`make test` runs the scalar solver checks, the compiled constraints and a Packing receipt. `make tamper` runs the file mutation suite on Packing. `reproduce.sh` proves and verifies all three workloads. Use `TAMPER=1 bash reproduce.sh --controls` for the full set of file mutations and direct verifier checks. The optional `make rv_count` instruction counter also needs LLVM and LLD.

The solvers emit whole integer fields into 64-lane tiles. Each worker
transposes its columns in place and checks the compiled constraints on
all 64 lanes at once. The scalar encoder remains a test oracle.

`./bench all PREFIX` writes `PREFIX.auction`, `PREFIX.flow` and `PREFIX.ilp`
receipts. The prover updates the layout for each circuit and reuses compatible
keys. Each proof gets a fresh seed. This is the default path in `run.py`.

For a persistent receipt, choose `auction`, `flow` or `ilp` (`packing` is an alias).

```sh
dir=$(mktemp -d)
./bench auction "$dir/job"
./verify "$dir/job.public" "$dir/job.proof" controls
```

Linux uses the CPU. On macOS, `SPLIFF_CPU=1` selects CPU proving. Each receipt covers 4,096 instances. `job.cone` is the exact compiled descriptor for inspection. `job.proof` is the library's serialized `SPLF` wire.

## What is checked

| Workload | Public fields | Private inputs and certificate |
| --- | --- | --- |
| Auction | 64 fills, clearing price, input commitments | 16-bit order prices and quantities, capacity slacks and complementary regimes |
| Flow | 32 flows, 16 signed balances, input commitments | 16-bit capacities and costs, 20-bit node potentials, slacks and 21-bit benefit words |
| Packing | 105 disabled-edge flags and 15 selected-vertex bits | Slacks and Chvátal–Gomory multipliers, quotients and remainders for the planted 15-vertex independent-set problem |

[The circuit builder](circuit.hpp) puts private inputs first in the tied witness rows. It lowers signed integer equalities to bit adders, comparing every output bit including the final carry. Boolean row checks become carry or parity tests. The verifier supplies the required outputs for these checks. The public file carries only the variable fields, the workload tag, the blinded images where applicable and the file-pair checksum.

For Auction and Flow the [library prefix check](../../prover/libspliff/include/spliff/block_pins.hpp) binds the first two or one full B4 blocks per column respectively to those in the proof. Authenticate the expected input commitments independently when a particular book or network matters. For Packing the graph itself is public, with a one bit indicating an absent edge.

`test_opt` checks 16,384 books, 16,384 networks and 65,536 planted graphs, including feasible solutions one unit below optimum. `bench controls` compares the compiled circuit against the integer predicate, checking the exact failing lanes for one bad instance, all bad instances, incorrect regimes, and primal and dual errors. The file-pair checksum is unkeyed. `verify … controls` exercises the proof and public-input checks after the checksum has passed.

## Linux CPU measurements

The [runner](../semvm-contracts/bench_linux.py) measures 4,096 instances per receipt.
Each row covers three fresh prover processes and three standalone checker
processes. The checker was pinned to logical CPU 2. Wall time includes setup
and file I/O. The prover had all 24 logical CPUs. The Ryzen used Clang 21
with AVX-512. The i9 used Clang 19 with AVX2. Both used the release build
against libspliff at `7784303`.

Proof bytes are the three file sizes in run order. Blinding changes the
encoded length. Peak RSS is the maximum for each process type from `wait4`.

| Batch | CPU | Proof bytes | Prove median ms | Prove min–max ms | Verify median ms | Peak MiB, prove / verify | Rejected |
|---|---|---:|---:|---:|---:|---:|---:|
| Auction | Ryzen AI 9 HX PRO 370 | 124423 / 124420 / 124389 | 6848.6 | 6839.3–6931.6 | 1861.6 | 3530.2 / 75.3 | 25/25 |
| Auction | Core i9-12900 | 124434 / 124424 / 124426 | 5422.5 | 5380.6–5531.0 | 2217.7 | 3529.1 / 74.5 | 25/25 |
| Flow | Ryzen AI 9 HX PRO 370 | 123792 / 123792 / 123789 | 4747.4 | 4699.2–4749.3 | 1380.9 | 2334.8 / 60.9 | 25/25 |
| Flow | Core i9-12900 | 123804 / 123771 / 123795 | 3759.0 | 3721.5–3761.6 | 1627.9 | 2334.0 / 60.1 | 25/25 |
| Packing | Ryzen AI 9 HX PRO 370 | 122471 / 122472 / 122473 | 1226.3 | 1225.5–1250.8 | 453.3 | 741.9 / 38.3 | 25/25 |
| Packing | Core i9-12900 | 122473 / 122468 / 122483 | 1120.8 | 1113.1–1122.2 | 524.2 | 741.4 / 37.4 | 25/25 |

The runner waited for less than one CPU of background work over a second
and retried samples exceeding that average after subtracting child CPU time
and allowing two clock ticks for rounding. The timed runs held an exclusive
host lock. After timing, the final receipt passed its positive control and
rejected five framing changes, 16 single-bit flips and four multi-bit flips.
The file tests cover the pair checksum. Direct verifier controls also passed.

```sh
make -j2 all
python3 -B ../semvm-contracts/bench_linux.py --cpu 2 --trials 3 auction flow ilp
```

On a shared machine, add `--lock PATH` with the same existing advisory
lock file used by the other benchmark jobs.

## Historical comparison

The manuscript's earlier workloads measured 78,856 bytes for Auction and Flow, 78,736 for Packing and 2,631 rejected mutations. Those figures describe the archived measurements and use different batches and wire formats.
