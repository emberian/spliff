# Heterogeneous DAG receipts

This frontend uses [libspliff's DAG prover and verifier](../../prover/libspliff/include/spliff/heterogeneous_dag.hpp). Each graph receives one `SPLF` proof for the whole graph. The verifier embeds the same Lean `CONE1` descriptors as the prover. It reconstructs the verification keys and all edge coordinates from the selected profile.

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

`make test` runs the three-node graph. `make replay` runs both graphs in one prover process. To keep a receipt and run controls against the library directly, use

```sh
dir=$(mktemp -d)
./prove "$dir/job" wide
./verify "$dir/job.public" "$dir/job.proof" controls
```

Omit `wide` for the smaller graph. Use `both` to generate `job.small` and
`job.wide` receipts with shared block keys and fresh proof seeds. A worker
evaluates all nodes of a column in topological order across 64 parallel lanes,
reusing wire storage across nodes. Each output bit occupies one 64-bit word.
Linux uses the CPU. On macOS, set `SPLIFF_CPU=1` for the CPU prover. The standalone `verify` binary always runs on the CPU.

## Statements

Each node has 64 columns of 64 lanes. Each connection ties every listed bit on all 4,096 executions. Both profiles use the following three nodes.

1. Fee rollback checks a payer debit. Its four flags supply the low stake bits of the Votor step.
2. Votor adds the selected stake and selects a limb. Its 129 output bits feed the low end of the canonicality check.
3. BLS canonicality checks the resulting 384-bit value against the field modulus.

The `wide` profile adds sBPF ADD64 and a left shift before the debit. Votor's first 128 outputs also feed SIMON. The SIMON result and the shift result meet at the RV64IM multiply/add/XOR block. The two profiles have 544,768 and 2,379,776 individual bit ties respectively.

The examples use synthetic inputs. The public file contains a profile, the DAG key root, each node's public input and output planes, and a 32-byte file-pair checksum. **Routed bits are public.** The prover keeps other inputs in `WitnessInputs`. Generated fixtures constrain the inputs they choose. Verification checks the actual cone predicates and named connections. It makes no claim about provenance from a particular slot or block.

`make tamper` runs [the repository mutation suite](../../scripts/test_proof_tampering.py). Its file mutations exercise the unkeyed pair checksum. The optional `controls` argument also changes raw proof bytes, an edge endpoint and a terminal output after reading the files.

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
| Three nodes | Ryzen AI 9 HX PRO 370 | 122680 / 122704 / 122708 | 1581.8 | 1567.8–1590.3 | 730.8 | 982.6 / 52.8 | 25/25 |
| Three nodes | Core i9-12900 | 122703 / 122704 / 122688 | 1485.8 | 1444.1–1487.6 | 712.1 | 981.1 / 52.0 | 25/25 |
| Seven nodes | Ryzen AI 9 HX PRO 370 | 125280 / 125279 / 125252 | 10455.2 | 10419.4–10542.9 | 11336.7 | 5431.9 / 119.3 | 25/25 |
| Seven nodes | Core i9-12900 | 125280 / 125294 / 125277 | 8560.8 | 8410.2–8616.5 | 9103.6 | 5430.8 / 118.6 | 25/25 |

The runner waited for less than one CPU of background work over a second
and retried samples exceeding that average after subtracting child CPU time
and allowing two clock ticks for rounding. The timed runs held an exclusive
host lock. After timing, the final receipt passed its positive control and
rejected five framing changes, 16 single-bit flips and four multi-bit flips.
The file tests cover the pair checksum. Direct verifier controls also passed.

```sh
make -j2 all
python3 -B ../semvm-contracts/bench_linux.py --cpu 2 --trials 3 small wide
```

On a shared machine, add `--lock PATH` with the same existing advisory
lock file used by the other benchmark jobs.

## Historical comparison

The paper's [archived example](example/) measured a different 14-node private-edge graph with 230,016 routed bits, a 30,044-byte statement, a 98,869-byte proof and 877/877 rejected mutations. Its EVM auxiliary relations, signature capture and private edge openings are outside these public-edge profiles. The archived files use the previous format.
