# Standalone B4 receipts

The [paired runs](b4_standalone_weld.csv) reduced **SHA-256 at 65,536 rows from 10.247 s to 7.818 s** on a shared Linux x86-64 CPU. The peak resident set fell from 2,411 to 862 MiB. The B4 proof was 39,214 bytes larger. Across the five pairs, the speedup was 1.16× to 1.38×. The 10× speedup, 350 ms SHA-256 and 96 MiB targets remain open.

| Workload | Rows | PM60 s | B4 s | Speedup | B4 peak MiB | B4 bytes | Native ms | Wasm ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SHA-256 | 16,384 | 3.159 | 2.723 | 1.16× | 501 | 184,195 | 96.04 | 324.40 |
| SHA-256 | 65,536 | 10.247 | 7.818 | 1.31× | 862 | 187,077 | 140.38 | 449.50 |
| BLAKE3 | 16,384 | 2.465 | 1.790 | 1.38× | 485 | 181,924 | 86.74 | 299.20 |
| BLAKE3 | 65,536 | 9.854 | 7.323 | 1.35× | 745 | 186,835 | 117.81 | 408.99 |
| SIMON-128 | 65,536 | 8.838 | 6.635 | 1.33× | 740 | 186,842 | 117.42 | 377.97 |

The largest SHA-256 run spent 575 ms on hardware-compatible B4 images, 51 ms on their PCS tree and 326 ms on the quotient and multiplicity witnesses. The corresponding PM60 image and tree times were 2,139 ms and 463 ms. The B4 **digit range proof alone took 4,385 ms**. The prover streams key tiles, Gram bands and the bottom PCS level, but still retains the packed trace (161 MiB on this input), folded rows and batched sumcheck state. The range proof stores signed digits and up to 2²⁰ pairs per materialized layer. The public B4 key contraction also increases verification time.

## What is checked

Use [prove_b4_standalone_with_engine](../../crates/spliff-prover/src/b4_folded.rs) with an ordinary verifier key. The path accepts one unlinked table of 2 to 32,768 wires and 1 to 65,536 rows. The shared prover selects it for engines advertising accelerated B4 on eligible folded jobs of at least 1,024 rows. CPU callers can choose it explicitly. The [verifier](../../crates/spliff-verify/src/b4_folded.rs) derives the layout from the relation, row count and statement. It uses the B4 transcript domain and checks the terminal column count. All measured B4 receipts used tag 6 for the two-column leaf. The PM60 comparison used tag 3.

1. Set K to the next power of two of the row count, capped at 1,024. In a group of up to 32 panels, stack row `p*K+a` at column `a` after padding each row to 256 bits. The B4 key advances across the stack and restarts for each group. The engine returns 5 ranks × 2 primes × 256 frequencies per column. Both primes are inverse-transformed separately.
2. Commit the coefficient images before drawing the 1,024-row tensor projection. One image needs 40 rings per digit plane. Three signed base-2,048 digits fit the PCS digit limit. On SHA-256 at 65,536 rows this gives 2 groups × 1,024 columns × 120 rings = **245,760 rings**, down from 3,145,728. The reduction comes from stacking panels. Changing K alone leaves the number of raw rows unchanged.
3. Commit the projection and positive-cone Gram matrix before drawing the signed K × 18 challenge. Accumulate wide folds before narrowing. The prover rejects a response outside the existing ±16,380 limit. An admitted Z occupies a single signed digit. Large K does not guarantee this bound for every challenge.
4. Commit Z, quotient digits, carries and range multiplicities. Bind the combined tree before sampling the range argument. The verifier uses a logarithmic derivative identity over the signed digit table from −16,384 to 16,383. A GKR reduction of the fraction tree produces linear claims on the committed digits and multiplicities. Those claims and the two bridge residuals enter the same opening as the Gram, projection, public input, gate, padding and tree checks.

### Integer lift

For each prime p in {2,013,265,921, 2,130,706,433}, put B = 32,768 and p = 1 + B h. Split the inverse-transformed key into A = L + B H, with the negacyclic sign on both parts. Use the unreduced signed combination C Alpha. Write Q = q₀ + B q₁. For each coefficient, rank, prime, group and challenge column the two checks are

```text
L Z − C Alpha − q₀ − B t = 0
H Z + t − h q₀ − p q₁   = 0
```

Adding B times the second identity to the first gives A Z − C Alpha = p Q over the integers. The two equations use independent random weights. The carry t uses three base-4,096 digits and q₁ uses two base-512 digits. The low quotient q₀ uses one signed digit. The two maximum absolute residuals are 18,513,527,916,478,464 and 19,025,950,347,919,360, both strictly below half the outer modulus. The prover reconstructs convolutions from two transforms of each **same integer key digit**.

The [Lean split lemma](../../lean/Spliff/UnifiedProtocol.lean) `b4_split_to_pm60_nowrap_sound` shares the integer lifting argument with `b4_to_pm60_nowrap_sound`. The original lemma assumes a canonical residue, at most 65,536 summands and a Z bound of 2,048. The split lemma handles up to 1,048,576 signed terms and the full image inner product. It proves the arithmetic implication given the stated bounds and congruences. The Rust lookup, Fiat–Shamir composition, recursive PCS and hiding properties of the combined protocol remain outside that theorem.

## Measurements and reproduction

Each row used a fresh process, `CpuEngine::new()`, ZeroAbortZk, release rustc 1.99.1 and 12 Rayon threads on a shared AMD EPYC Milan system. The CSV records the one-minute load average before each proof. Each pair used byte-identical serialized relations and statements from the compact application fixtures. Times include proof serialization and exclude fixture generation, initial key construction, fixture I/O and verification. Peak RSS is Linux VmHWM through proof generation. Individual runs on a shared system give indicative ratios. The comparison includes different K, projection implementation and terminal schedule, so it cannot isolate the contribution of B4 alone.

Native and SIMD128 Wasm verification used one pinned logical CPU, a prepared key and the median of nine successful calls after the acceptance and mutation checks. Wasm used the full zero-import ABI in Node.js 26.13.0. Each verifier rejected 25 single-bit changes per receipt and a changed statement. Neither verifier received a witness or replay binding. The JAX interface also produced a standalone receipt on the CPU backend for a small AND relation. No accelerator timings are inferred from these CPU measurements.

Run the [native driver](../../crates/spliff-prover/examples/b4_standalone.rs) and [Wasm driver](b4_standalone_weld.mjs) from the repository root. Choose an available logical CPU for the verification commands.

```sh
export RAYON_NUM_THREADS=12 SPLIFF_FOLDED_TIMINGS=1
cargo build --locked --release -p spliff-prover --example b4_standalone
RUSTFLAGS="-C target-feature=+simd128" cargo rustc --locked --release \
  -p spliff-verify --target wasm32-unknown-unknown --no-default-features \
  --features wasm --lib --crate-type cdylib
target_dir=${CARGO_TARGET_DIR:-target}
driver=$target_dir/release/examples/b4_standalone
wasm=$target_dir/wasm32-unknown-unknown/release/spliff_verify.wasm
fixtures=$(mktemp -d)
for job in sha256-16384 blake3-16384 simon128-65536 blake3-65536 sha256-65536
do
  for mode in b4 pm60
  do
    "$driver" "$mode" "$fixtures/$mode-$job" "${job%-*}" "${job#*-}"
  done
  cmp "$fixtures/b4-$job/statement.bin" "$fixtures/pm60-$job/statement.bin"
  cmp "$fixtures/b4-$job/relation.srel" "$fixtures/pm60-$job/relation.srel"
done
export RAYON_NUM_THREADS=1
cpu=0
for fixture in "$fixtures"/*
do
  taskset -c "$cpu" "$driver" verify "$fixture"
done
taskset -c "$cpu" node benchmarks/e2e/b4_standalone_weld.mjs "$wasm" "$fixtures"/*
```
