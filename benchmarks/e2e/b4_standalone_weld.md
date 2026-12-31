# Standalone B4 receipts

The [release sweep](workloads_e2e.csv) gives standalone B4 timings for
the four 65,536-row hash relations. The separate [PM60 samples](b4_standalone_weld.csv)
use a different engine and layout.

Use [prove_b4_standalone_with_engine](../../crates/spliff-prover/src/b4_folded.rs)
with an ordinary verifier key. The [verifier](../../crates/spliff-verify/src/b4_folded.rs)
chooses K from the row count, up to 1,024. The receipt records `columns=5`.
The proof binds the coefficient images, projection and Gram matrix, signed
folds, quotient digits and range multiplicities before the terminal opening.

### Integer lift

For each prime p in {2,013,265,921, 2,130,706,433}, put B = 32,768 and p = 1 + B h. Split the inverse-transformed key into A = L + B H, with the negacyclic sign on both parts. Use the unreduced signed combination C Alpha. Write Q = q₀ + B q₁. For each coefficient, rank, prime, group and challenge column the two checks are

```text
L Z − C Alpha − q₀ − B t = 0
H Z + t − h q₀ − p q₁   = 0
```

Adding B times the second identity to the first gives A Z − C Alpha = p Q over the integers. The two equations use independent random weights. The carry t uses three base-4,096 digits and q₁ uses two base-512 digits. The low quotient q₀ uses one signed digit. The two maximum absolute residuals are 18,513,527,916,478,464 and 19,025,950,347,919,360, both strictly below half the outer modulus. The prover reconstructs convolutions from two transforms of each **same integer key digit**.

The [Lean split lemma](../../lean/Spliff/UnifiedProtocol.lean) `b4_split_to_pm60_nowrap_sound` shares the integer lifting argument with `b4_to_pm60_nowrap_sound`. The original lemma assumes a canonical residue, at most 65,536 summands and a Z bound of 2,048. The split lemma handles up to 1,048,576 signed terms and the full image inner product. It proves the arithmetic implication given the stated bounds and congruences. The Rust lookup, Fiat–Shamir composition, recursive PCS and hiding properties of the combined protocol remain outside that theorem.

## Measurements and reproduction

The PM60 samples used CPU execution on shared AMD EPYC Milan with 12 Rayon
threads and rustc 1.99.1. Times include serialization and exclude fixture
generation, initial key construction, I/O and verification. Peak RSS is
Linux VmHWM. Verifiers ran nine prepared calls pinned to one logical CPU.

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
