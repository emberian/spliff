# Payment accumulator and private split verification

The two experiments use the same PM60 opening implementation. They prove
different statements. Only the payment experiment appears in
[the payment measurements](pq_pickles_ivc.csv). The historical filename and measurements are retained. The workload labels describe the chain and tree with native child checks. Neither experiment implements
general recursive verification of the folded PCS format.

## Payment accumulator

```sh
cargo build --locked --release -p spliff-cli --bin spliff
target/release/spliff payment-accumulator chain --steps 16 --tip payments.bin
target/release/spliff payment-accumulator chain --steps 16 --replay payments.bin
target/release/spliff payment-accumulator tree --leaves 7 --engine metal
```

A block transfers 1, 4 or 10 units from one account to the other. The
CLI fixture starts with `(10N, 0)` and cycles through that list. The
[library](../../crates/spliff-apps/src/pq_pickles/payment_accumulator.rs) takes arbitrary
starting balances and payments from the same set. The caller pins
`CompactZk` or `ZeroAbortZk` and the application constructs the key.

For each segment, let `a, b, c` be the private counts. The circuit checks

```text
n = a + b + c
debit_before = debit_after + a + 4b + 10c
credit_after = credit_before + a + 4b + 10c
```

Each equality uses bounded carries with no outgoing carry at the high
limb. Every valid path gives these counts. Conversely, enumerating those
payments in any order gives a path of exactly the claimed length. Every
intermediate balance lies between the two representable endpoints by
monotonicity. Lean checks the [equivalence and ordered merge](../../lean/Spliff/PaymentScan.lean)
at the level of the recombined integer equations. Only three u64 counters
are needed for the application witness. This argument would cease to work for a hash chain,
arbitrary transfers in both directions, signatures or a spent-note set.

Each proof covers two rows of 576 bits. The first step pairs an identity
row with one payment. Later steps pair the previous segment with a payment.
A tree node pairs consecutive segments. The prover first verifies each
supplied child natively, resets the accumulated responses as described
below, then opens two fresh, independently masked columns
using the regular diagonal, cross terms, ring challenge and terminal
response. The GPU trace feeds that proof directly. Sumcheck, folding and
the terminal opening run on CPU.

The statement contains both segments' public boundaries and lengths, the
digest of the reset target, and two child identifiers. Each identifier hashes the checked terminal target,
statement and proof. The verifier must check the pinned relation and
profile, count, outer boundaries and equality of the middle balances.
Use `verify_payment_tip` for this. `--srel`, `--statement` and `--out` export
the ordinary two-row proof. The ordinary relation verifier alone does
not perform the cross-row application checks.

The tip proves **existence of a valid path**. It does not authenticate a
particular history. The last split point and both balances there are
public. `verify_children` additionally checks the identifiers against
actual children supplied by the caller. This requires the children.
A malicious prover could choose other history identifiers when proving
a reachable endpoint directly. The standalone claim deliberately excludes
those identifiers' provenance. The fixture is experimental and provides
no ledger authentication or production security guarantee.

### Accumulating actual terminal responses

The [private fold](../../crates/spliff-apps/src/pq_pickles/fold.rs)
implements the integer construction in `Spliff.Recursion.normResetFold`.
The accumulator covers all strict descendants. The current tip remains
an ordinary SPLF60 proof until the next extension. A leaf has no deferred
opening. When consuming a child, the prover reconstructs its checked
response including the omitted residual, then folds it into that child's
history. A binary merge additionally folds the two resulting openings.

Write `M = [A I]`. The host derives the quinary coin `q` from a dedicated
transcript binding the key, profile, child identifiers and ordered images.
Over the integers it splits `z0 + q z1 = d0 + 2h d1` with
`-h <= d0 < h`. It computes `T0 = M d0` and `T1 = M d1` and checks
`T0 + 2h T1 = U0 + q U1`. After absorbing both images it draws a second
coin `r` and checks `M (d0 + r d1) = T0 + r T1`. The next step carries
just this refreshed vector and image privately. Only the digest enters
the public statement.

The deployed quinary coin has l1 at most 128. The larger terminal profile
allows residuals of magnitude at most `17 * 2^31`. With `h = 2^21`,
even `129 * 17 * 2^31` fits below `2h² - h`, so both digits have
magnitude at most `h`. The refreshed infinity bound is `129 * 2^21`,
independent of depth. `reset_parameters` checks the numeric inequalities.
The CSV reports both norms separately. Empty reset fields denote leaves.
`check_history` needs the prover's private state. Public tip verification
binds the digest but cannot attest the history fold itself. It relies on
the independent payment reachability argument above.

### Size and norm

The fixed 36 KiB frame contains a 229-byte statement, a little-endian
u32 proof length, the exact SPLF60 bytes and canonical zero padding. The
CSV separates the variable Rice-coded proof length from the framed size.
There are 11 sumcheck rounds plus the endpoint. The two supported
profiles use 39 or 41 response rings plus 22 or 24 implicit error rings.
With `m` total coefficients and Rice parameter `k`, the checker enforces
`sum(z1²) + sum(e²) <= 2 m 2^(2k)`. It bounds `abs(z1)` by `12 * 2^k`.
The canonical carry code bounds the residual by 17 rounding bins.
The actual norm varies with fresh randomness. The bounds, key and number
of coordinates stay fixed across depths. No prior response becomes the
secret for another opening.

### Reproduce the CSV on macOS or run the CPU cases on Linux

Linux uses GNU time and runs the six CPU cases. macOS also runs Metal.
Start in the repository root with Node, Binaryen and the
`wasm32-unknown-unknown` Rust target installed. The following commands
use a fresh directory for the Wasm dependencies.

```sh
cargo build --locked --release -p spliff-cli --bin spliff
D=$(mktemp -d "$PWD/target/payment.XXXXXX")
CARGO_TARGET_DIR="$D" RUSTFLAGS="-C target-feature=+simd128 -C embed-bitcode=yes" \
  cargo build --release --locked -p spliff-verify --no-default-features --target wasm32-unknown-unknown
W="$D/wasm32-unknown-unknown/release"
rustc --edition 2021 --crate-type cdylib --target wasm32-unknown-unknown \
  -C target-feature=+simd128 -C panic=abort -C lto=fat -C opt-level=3 \
  -C codegen-units=1 -C strip=symbols -L dependency="$W/deps" \
  --extern spliff_core="$(echo "$W"/deps/libspliff_core*.rlib)" \
  --extern spliff_verify="$W/libspliff_verify.rlib" \
  benchmarks/e2e/pq_pickles_wasm.rs -o "$D/raw.wasm"
wasm-opt -O3 --all-features "$D/raw.wasm" -o "$D/payment.wasm"
node benchmarks/e2e/pq_pickles.mjs target/release/spliff "$D/payment.wasm" > "$D/results.csv"
```

Each row starts a fresh process with one Rayon worker and one Accelerate
thread on a shared host. There is no CPU affinity pinning. Prove time
excludes device and key setup. It includes the first trace dispatch,
all child checks, all private resets and all new proofs. The chain records each step in
order, including its first leaf. The tree reports elapsed time for
`2K - 1` proofs and the mean per node. The tree supports parallel
subtrees when the Rayon pool has multiple workers. Peak RSS is the
native process maximum from macOS `/usr/bin/time -l`, including setup,
tip verification and file output. It excludes separate device memory.
Native verification has one warmup and Wasm has 20. Both report the
median of 51 checks of the same framed receipt, including decoding,
with a prepared key and resident input. The Wasm module imports nothing.
Its driver also changes the independent endpoints and count, statement,
proof and padding and requires rejection.

## Private split of the product verifier

```sh
cargo test --release -p spliff-apps --lib split_private_link -- --nocapture
RAYON_NUM_THREADS=3 cargo test --release -p spliff-apps --lib \
  recursion::split::tests::split_standalone -- --ignored --exact --nocapture
```

[The split verifier](../../crates/spliff-apps/src/recursion/split.rs)
accepts one direct product proof as a private child. Its first circuit
checks the BLAKE3 transcript, Slot8 sumcheck, three ties, challenge
operator, norm and target `u = 2^drop high + cT`. Its second circuit
checks `A z1 + e = u`. Both bind the same domain-separated BLAKE3
digest of the key, profile, signed response, signed residual and canonical
target. The verifier derives both keys from the profile and the fixed
child relation. It checks both proofs against the expected child statement
and the common digest.

The 16-point check evaluates the degree-seven factors, multiplies at
16 points and fuses interpolation with reduction by `X^8 - twist`.
A direct comparison with evaluations of the reduced product would
omit the wrap term. The number of scalar multiplications falls from
64 to 16. This ratio does not describe the complete circuit.

The native witness builder reconstructs the high part from `A z1 - cT`
and the carry hint. A hint identifies a correction to a bin and cannot
supply the bin by itself. The split keeps the response private by paying
for a separate matrix proof. For CompactZk the step has 334,227,395
wires and the matrix circuit has 54,372,224. In one three-worker CPU
run on a shared M2 Max the two proofs occupied 199,401 and 173,823 bytes,
plus 32 bytes for the link. Generating both proofs from the child took
249.39 seconds. One check after independent key construction took 23.79
seconds. These are individual measurements, separate from the payment
benchmarks. The existing one-column
child verifier does not accept either folded outer proof. General IVC
would require a verifier circuit for the actual outer format and an
authenticated reduction of earlier obligations whose shortness bound
survives repeated application. The existing two-column opening operates
on fresh witnesses. Neither it nor the conditional composition theorem
in `lean/Spliff/Recursion.lean` supplies those implementations.
