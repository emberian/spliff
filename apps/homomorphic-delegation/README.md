# Homomorphic delegation

A dealer runs SHA-256 compression or fixed-key SIMON in 64 columns of 64 lanes. The [single-cone library](../../prover/libspliff/include/spliff/zk_prover_verifier.hpp) produces and verifies one `SPLF` proof per receipt. The dealer uses the same [B4 block images](../../prover/libspliff/include/spliff/block_pins.hpp) for the delegation checks and for the proof.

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
make replay
```

For a shorter validation build, run `make -j3 quick`. This selects `-O1`
for the C++ binaries. A subsequent `make -j3 all` rebuilds them with the
default `-O3` for measurements.

`make test` proves and verifies a seeded 2-of-3 SIMON batch. `make tamper` runs the repository mutation suite for that case. `make replay` runs both circuits through all four modes. `python3 -B replay.py --controls` also exercises the verifier after file integrity checks. For a single case, try `python3 -B replay.py delta sha --controls`. Linux uses the CPU. On macOS, set `SPLIFF_CPU=1` for CPU proving.

Use `./suite all sha PREFIX` or `./suite all simon PREFIX` to keep all
four receipts. The suffixes are `.seed`, `.tape`, `.delta` and `.stream`.
Each circuit uses one workspace with fresh private inputs and masks per
mode. Workers reuse their 64-lane scratch across columns. Delta retains
the previous first block of the edited column only.

For individual receipts, use a separate prefix per invocation.

```sh
dir=$(mktemp -d)
./suite seed sha "$dir/a" 2 3
./suite tape simon "$dir/b" 3 5
./suite delta simon "$dir/c"
./suite stream sha "$dir/d"
./verify "$dir/b.public" "$dir/b.proof" controls
```

## What each receipt certifies

* **Seed and tape.** The [dealer](blind.hpp) Shamir-shares the first witness block and its blinding vector over each B4 prime. Seed mode expands local random seeds. Tape mode draws explicit random coefficients. Each simulated worker applies the library's linear commitment to its share. The verifier interpolates every threshold subset of worker images at zero and compares every coordinate with the corresponding proof-bound image. For 2-of-3 there are three subsets. For 3-of-5 there are ten. A receipt contains all worker images. This checks consistency of the responses, without authenticating the identities of remote participants.
* **Delta.** [One input bit changes in one column](delta.hpp). The dealer recomputes that column by adding the committed signed differences of witness and blind, and compares with full recomputation. The verifier substitutes the old image at the declared index and checks the prior state digest. Authenticate that digest against the expected starting state. The receipt proves the updated computation and a change to one committed column. The exact number of private bit edits is a fixture property.
* **Stream.** [Sixteen ordered checkpoints](ratchet.hpp) each cover four columns. Each link hashes its predecessor, index, circuit digest, blinded images and public output planes. The verifier recomputes the chain. One proof settles all 4,096 instances. Authenticate the expected checkpoint chain when the live history matters.

SHA publishes the compression output. The SIMON descriptor places both plaintext and reversible ciphertext in the committed input prefix and exposes only equality residuals fixed to zero. The public file holds the profile, public planes where applicable, blinded block images and mode records. The library binds those records before sampling the projection challenge. Private share tapes, masks and witness inputs stay with the prover.

The public file ends in an unkeyed checksum of the pair. File mutations exercise this check. `verify … controls` separately tests raw proof changes, changed commitments, faulty or missing workers, a second dirty column or reordered checkpoints as applicable. The standalone verifier has no Metal dependency.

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
| SIMON seed 2-of-3 | Ryzen AI 9 HX PRO 370 | 123364 / 123372 / 123373 | 4476.4 | 4430.2–4490.9 | 1236.2 | 2112.8 / 47.3 | 25/25 |
| SIMON seed 2-of-3 | Core i9-12900 | 123357 / 123351 / 123352 | 3442.6 | 3428.8–3445.1 | 1482.3 | 2111.1 / 46.1 | 25/25 |
| SIMON tape 3-of-5 | Ryzen AI 9 HX PRO 370 | 123370 / 123368 / 123356 | 4537.6 | 4537.0–4546.0 | 1252.5 | 2115.8 / 50.5 | 25/25 |
| SIMON tape 3-of-5 | Core i9-12900 | 123366 / 123349 / 123368 | 3521.5 | 3510.4–3552.9 | 1506.5 | 2114.8 / 49.8 | 25/25 |
| SIMON delta | Ryzen AI 9 HX PRO 370 | 123377 / 123351 / 123354 | 4351.5 | 4269.7–4392.2 | 1244.5 | 2107.0 / 42.2 | 25/25 |
| SIMON delta | Core i9-12900 | 123370 / 123358 / 123361 | 3387.5 | 3374.3–3402.4 | 1475.8 | 2106.0 / 40.9 | 25/25 |
| SIMON stream | Ryzen AI 9 HX PRO 370 | 123356 / 123349 / 123363 | 4305.6 | 4295.2–4348.5 | 1232.6 | 2107.2 / 42.1 | 25/25 |
| SIMON stream | Core i9-12900 | 123379 / 123373 / 123384 | 3352.7 | 3341.6–3451.1 | 1478.9 | 2105.8 / 41.0 | 25/25 |
| SHA-256 seed 2-of-3 | Ryzen AI 9 HX PRO 370 | 125803 / 125807 / 125812 | 11695.7 | 11686.7–11803.2 | 2970.3 | 6228.7 / 55.9 | 25/25 |
| SHA-256 seed 2-of-3 | Core i9-12900 | 125808 / 125798 / 125829 | 10007.1 | 9122.9–10012.4 | 3642.6 | 6227.6 / 55.1 | 25/25 |
| SHA-256 tape 3-of-5 | Ryzen AI 9 HX PRO 370 | 125808 / 125815 / 125786 | 11806.5 | 11800.5–11888.2 | 2994.2 | 6232.2 / 59.4 | 25/25 |
| SHA-256 tape 3-of-5 | Core i9-12900 | 125794 / 125791 / 125786 | 10076.5 | 9323.6–10077.4 | 3632.7 | 6231.4 / 58.5 | 25/25 |
| SHA-256 delta | Ryzen AI 9 HX PRO 370 | 125825 / 125815 / 125796 | 11588.1 | 11550.7–11663.5 | 2978.0 | 6223.7 / 50.5 | 25/25 |
| SHA-256 delta | Core i9-12900 | 125811 / 125801 / 125809 | 9821.9 | 9249.9–9867.3 | 3629.1 | 6222.6 / 49.9 | 25/25 |
| SHA-256 stream | Ryzen AI 9 HX PRO 370 | 125828 / 125795 / 125814 | 11588.6 | 11584.3–11623.6 | 2969.8 | 6223.8 / 50.5 | 25/25 |
| SHA-256 stream | Core i9-12900 | 125802 / 125798 / 125806 | 9240.0 | 8979.6–9857.1 | 3619.2 | 6222.5 / 49.9 | 25/25 |

The runner waited for less than one CPU of background work over a second
and retried samples exceeding that average after subtracting child CPU time
and allowing two clock ticks for rounding. The timed runs held an exclusive
host lock. After timing, the final receipt passed its positive control and
rejected five framing changes, 16 single-bit flips and four multi-bit flips.
The file tests cover the pair checksum. Direct verifier controls also passed.

```sh
make -j2 all
python3 -B ../semvm-contracts/bench_linux.py --cpu 2 --trials 3 seed-simon tape-simon delta-simon stream-simon seed-sha tape-sha delta-sha stream-sha
```

On a shared machine, add `--lock PATH` with the same existing advisory
lock file used by the other benchmark jobs.

## Historical comparison

The earlier manuscript measurements included 77,032-byte SHA and 88,048-byte SIMON settlements, with 14,032 file mutations rejected across all workloads. They used the previous format.
