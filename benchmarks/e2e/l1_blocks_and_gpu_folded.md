# Standalone SHA and mainnet proofs

[Measured runs](l1_blocks_and_gpu_folded.csv) use full recordings and the
ZeroAbortZk profile with 1,024 projection rows and three Bin1 factors
(`tensor-bin1/v2`). Each proof has four columns and verifies against the
serialized SREL and public statement alone. The terminal opening is
randomized, so independent runs can differ in size. The earlier
[panel benchmarks](README.md) used a different accelerator boundary.
A [three-column CPU comparison](folded_linear.md) measures the later
linear sumcheck and its projection buffer.

## Same-host SHA-64K comparison

The Core i7 control and RTX 3080 run used the same 65,536 rows and 16
host threads. Each timing is from one complete proof in a fresh process.

| Interval | CPU seconds | CUDA seconds | CPU / CUDA |
| --- | ---: | ---: | ---: |
| PM60 binary images | 6.453 | 0.524 | 12.30× |
| Trace plus C, Y, Gram and Z | 14.248 | 1.333 | 10.69× |
| Stage 1 through the combined commitment | 27.332 | 5.224 | 5.23× |
| Complete standalone proof | 42.546 | 19.452 | 2.19× |

The intervals overlap. The second row sums `trace_ms`, `images_ms`,
`project_ms` and `fold_ms`. The last two rows also include commitment
trees, and the full proof includes subsequent CPU sumchecks and opening.
On the mainnet runs, the i9 finished both proofs sooner than the i7
with the RTX 3080. Host-side links and sumchecks account for much of
the elapsed time on the latter.

## What the mainnet receipts establish

The Solana capture includes the successor shreds for the certificate
targeting 482658242. Its six tables cover quorum and hash computations
including the lattice updates. Signature arithmetic and full sBPF replay
remain outside this relation. Osaka uses all 19 tables produced after
REVM replay of block 26651203. Some execution, trie and pairing checks
remain in the frontend. See [the application scope](../../crates/spliff-apps/README.md#osaka)
before interpreting either result as a consensus check.

## Reproduce

Use a fresh process and output directory for each proof. Set
`SOLCAP_DIR` and `ETHCAP_DIR` to the local capture roots. The SHA case
uses the bundled weighted relation. For CUDA, build the PTX for sm_86
as described in [the CUDA guide](../../crates/spliff-cuda/README.md).
In an exported workspace with the capture-independent fixtures present,
copy the existing standalone verifier driver into the CLI example directory.

```sh
cp benchmarks/e2e/native.rs crates/spliff-cli/examples/native.rs
export CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=8
cargo build --locked --release -p spliff-cli --bin spliff --example native
export RAYON_NUM_THREADS=14 SPLIFF_FOLDED_TIMINGS=1
engine=cpu
run_folded() {
    dir="$1"
    shift
    mkdir "$dir" || return 1
    target/release/spliff "$@" --engine "$engine" --profile zero-abort \
        --srel "$dir/relation.srel" --statement "$dir/statement.bin" \
        --out "$dir/proof.bin" || return 1
    RAYON_NUM_THREADS=1 taskset -c 0 target/release/examples/native "$dir"
}
run_folded sha hashes sha256 --rows 65536
run_folded sol solana 482658242 --input "$SOLCAP_DIR"
run_folded eth osaka 26651203 --input "$ETHCAP_DIR"
```

The Windows runs used the same cross-built x86_64-pc-windows-gnu
executable targeting Skylake with CUDA 13.1 PTX. The Linux runs used
native CPU code generation from the same source snapshot. Verification
used one Rayon thread and affinity to logical CPU 0. The driver checks acceptance,
25 bit flips spaced across the proof, and one changed statement. It then
warms up 20 times and records 200 calls to `vk.verify`. The median averages
the two central samples and p95 is the 190th sorted sample.

## Reading the measurements

* Proving time covers the CLI proof call, including key preparation and
  serialization. Capture preparation, device initialization, independent
  verification and fixture I/O are excluded.
* Peak host memory includes application preparation and CLI verification.
  Linux reports the process high-water mark from GNU time. Windows samples
  the process peak working set every 100 ms. Both exclude device VRAM.
* Stage 1 ends after absorption of the combined root. It includes the link
  transcript and commitment trees. CUDA computes Gram during tracing and
  retrieves it with Y. Image time measures the PM60 binary contraction and
  output transfer. Compare complete proving times separately. Linux load
  is the one-minute load average before launch. The two hosts have different
  CPUs and are shared, so cross-host ratios describe these runs only.
  Each row records one full proof. Load can change during a run.
* Packed bytes count the physical 64-wire words for each table, including
  its final partial panel. Host witness bytes count just the words retained
  for CPU proof work. Neither includes the derived commitments or Z.
  Osaka has 232,737 rows of 78,882 wires in the eight-round Keccak table
  alone. Its logical tensor spans 36 bits, with three 12-bit factors.
  The prover stores live panel words and restores the scalar weights of
  padding when ring variables are bound. The compact schedule groups
  consecutive narrow panels into a single 512-ring key block within
  each table and column.

## Verification boundary

To check a saved fixture without any capture files, use
`spliff verify relation.srel statement.bin proof.bin`. The
`resident_parity` CUDA test checks matching CPU and CUDA sumcheck messages
and all pre-terminal commitment rings. It also checks the exact number of
bytes downloaded with and without a Twist link. The larger records have
the same deterministic pre-terminal fields across engines for each workload.
