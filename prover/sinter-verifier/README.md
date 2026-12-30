# Checking PM60 receipts with Sinter

[The Lean source](../../lean/Spliff/SinterVerifier.lean) has two interfaces.
The three binaries use `sinterVerifyPm60 pin proof` on **PM60V01** receipts.
A caller needs a trusted 32-byte pin from an independent source. If the
prover supplies both files, acceptance establishes transcript consistency
only. The public fixture harness uses that mode for interoperability.

The other interface takes public game messages in Lean. See
[SingleRingZeroBridge](../../lean/Spliff/SingleRingZeroBridge.lean) at
`a84755e` and the [format notes](../pm60-zero-bridge/README.md).
A PM60V01 receipt contains digests in place of the explicit block
observations, Gram matrices and folded openings. The verifier cannot
derive those messages or the public circuit claim from a pin. In
particular these binaries do **not** check V1–V8 or replay both folds
from the circuit. Their timings exclude those operations.

## Kernel checks

* `add_spec`, `sub_spec` and `mul_spec` prove reduction modulo
  1,152,921,504,606,846,577 for canonical inputs. Multiplication splits
  both inputs into 30-bit limbs and reduces with 2^60 ≡ 399. No 128-bit
  integer primitive is required.
* `Leaf.transform_spec` proves that the three stages compute
  `PaperProofs.rqToSlots` in bit-reversed slot order.
  `Leaf.product_ok` relates convolution modulo X^8 − 155081206635847819
  to multiplication in the bridge's three quadratic extensions.
  `Leaf.sound` proves the masked degree-two recurrence and terminal
  product in `Slot.E`. For each transmitted constant u and quadratic
  coefficient v the linear coefficient is claim − 2u − v.
* `sinterVerifyPm60_sound` gives `PinnedAcceptance`. This includes
  the format checks, pin equality, the field-level leaf predicate,
  canonical 1,344-word target, 4,096 decoded response coefficients,
  maximum magnitude at most 25 × 2^35, squared norm at most 2^85,
  a short unit challenge with a two-sided ring inverse, and the digest
  equation on the reconstructed implicit Schnorr commitment. The key
  uses 44 columns and 20 ring rows (1,280 coordinates) plus an evaluation
  row. The executable uses a bounded BLAKE3 tree, XOF and three stages of
  radix-2 butterflies to split X^64 + 1 into eight degree-eight slots.
  The theorem uses the implemented hash and terminal map. Their equivalence
  to an external specification remains unproved.
* `PublicPath.check_iff` proves equivalence to `PM.verify` given a typed
  statement, header, reply, points and challenges. It checks the
  statement bounds, cone sumcheck, both ring folds, digit relation and
  terminal opening. `oneBit_accepts` supplies a positive instance.
  Independently, `shared_sound` and `shared_v6` derive V1–V8 from
  `Shared.verify`, including the column-sum equation from the extra
  diagonal port. These are distinct games. No theorem here turns one
  accepted receipt into a rewinding tree, witness or privacy guarantee.

The tests print theorem dependencies. The only axioms reported were
`propext`, `Classical.choice` and `Quot.sound`. Tests also compare
`evalConeAdjoint` to a forward integer dot product on all four descriptors
including affine, input-tie and output wires. They check the slot order
against direct polynomial evaluation, two BLAKE3 reference digests,
Rice padding, unary overflow and the inclusive energy bound plus one.

The 36-bit Rice remainder precedes a unary quotient capped at 24.
The decoder rejects extra bytes and nonzero padding. Rejection sampling
fails closed on exhaustion (32 point-sampling steps and 128 challenge
bytes). The fixed key's 59,136 draws must all be canonical. A zero
challenge is rejected. Each challenge coefficient is in [−2, 2].

## Build

Use Lean 4.37.1, Linux x86-64, GNU Make, Python 3, Node with Wasm tail
calls and [Sinter](https://github.com/emberian/sinter). The tested Sinter
revision was `31d5fe953c0042f6f3c77fc7e62e0a4929ce1748`. For an installed
compiler put `sinterc` on PATH or supply `SINTERC` as an absolute path.
To build this revision from source, its Lake targets also need files
from [Trjitt](https://github.com/emberian/trjitt). Use fresh directories
on the Linux build machine.

```sh
tools=$(mktemp -d)
git clone https://github.com/emberian/sinter "$tools/sinter"
git clone https://github.com/emberian/trjitt "$tools/trjitt"
git -C "$tools/sinter" checkout 31d5fe953c0042f6f3c77fc7e62e0a4929ce1748
git -C "$tools/trjitt" checkout d4705351543bee11a0c889a69591e6e75f63a284
git -C "$tools/trjitt" archive HEAD Arm Specs Tactics Trjitt Trjitt.lean ZellicX86 ffi include |
  tar xf - -C "$tools/sinter"
(cd "$tools/sinter" && LEAN_NUM_THREADS=8 lake build sinterc)
export SINTERC="$tools/sinter/.lake/build/bin/sinterc"
```

From the SPLIFF root, run the following on Linux. The Makefile copies
the Lean sources under `$OUT/lean-project` before running Lake.
The fixture producer
and replay tool need a C++20 compiler and OpenMP. They are separate
programs. The verifier build takes only `Init/Prelude.olean` and
`Spliff/SinterVerifier.olean` as input to `sinterc compile-olean`.

```sh
cd prover/sinter-verifier
export OUT=$(mktemp -d)
export LEAN_NUM_THREADS=8
ulimit -s unlimited
make check
make targets inspect
make samples
make receipts
make bench CPU=2
```

For cross-compilation, copy the checked module to
`$OUT/Spliff/SinterVerifier.olean` and point `PRELUDE` to the toolchain's
`lib/lean/Init/Prelude.olean`. The ordinary native library backend reports
`CERTIFIED` for both shared libraries. The process entry and the library
and Wasm builds use the compiler's operational bodies for recursion
(`--allow-partial` for the libraries and Wasm, `containsPartialDefs=true`).
The Lean definitions are total. This run does not establish a kernel
proof of the emitted bytes or use Sinter's restricted `--verified` path.

## Artifacts

| File | Bytes | Inspection |
| --- | ---: | --- |
| `checker` | 108,413 | Static x86-64 ELF64, no interpreter or dynamic section |
| `libpm60.dylib` | 149,824 | ARM64, zero LC_LOAD_DYLIB commands |
| `libpm60.so` | 118,880 | Additional x86-64 library |
| `pm60.wasm` | 196,557 | 139 functions, zero imports, five return_call instructions |

`readelf -d` reported “There is no dynamic section in this file.”
`ldd` reported “not a dynamic executable”. There are zero DT_NEEDED
entries and no libc or libleanshared dependency. Wasm validation passed.
The module declares v128 locals and uses scalar arithmetic. No vector
arithmetic or SIMD speedup was observed. Node checks the empty import
list before instantiation.

```sh
wasm-tools validate "$OUT/pm60.wasm"
wasm-tools print "$OUT/pm60.wasm" | grep -c 'return_call '
wasm-tools print "$OUT/pm60.wasm" | grep -o 'v128\|[if][0-9]*x[0-9]*\.' | sort | uniq -c
```

On Apple Silicon, transfer the artifacts and samples and sign a copy
for local loading. All four valid receipts passed and each set of
25 altered proofs was rejected. The signed copy measured 150,416 bytes.

```sh
otool -l "$OUT/libpm60.dylib" | grep ' cmd '
cp "$OUT/libpm60.dylib" "$OUT/signed.dylib"
codesign -f -s - "$OUT/signed.dylib"
python3 -B library.py "$OUT/signed.dylib" "$OUT"/samples/*-1.pin
```

The library and Wasm callers use Sinter's tagged ABI. `buffer(2*n+1)`
allocates a packed byte array with payload at offset 24. `verify` takes
the two array offsets and returns 3 for true and 1 for false. The native
ABI also takes a views pointer. The Linux CLI takes the byte count
followed by decimal words packing up to seven little-endian bytes of
`pin || proof` each. Use the harness to form these arguments. Exit 0
means accept, 3 means reject and 2 signals invalid framing.

To verify one receipt, pass the independent pin and receipt separately.
Use `"$OUT/checker"` in place of the Wasm file on Linux to run ELF.

```sh
node bench.mjs "$OUT/pm60.wasm" --verify "$OUT/samples/sha256-1.pin" "$OUT/samples/sha256-1.proof"
```

## Measurements

All values below are median milliseconds per receipt. Both targets
accepted all four original receipts on both machines. Every cell also
passed the 25 mutation checks, for 400 rejections across 16 runs. All
four public fixtures passed independent replay.

| Circuit | Proof bytes | Ryzen ELF | Ryzen Wasm | Intel ELF | Intel Wasm |
| --- | ---: | ---: | ---: | ---: | ---: |
| simon128 | 32,757 | 51.397 | 50.919 | 59.331 | 58.544 |
| sha256 | 32,761 | 51.956 | 50.702 | 59.203 | 57.774 |
| blake3 | 32,747 | 51.566 | 50.737 | 60.056 | 57.479 |
| rv64im | 32,730 | 51.880 | 50.742 | 58.613 | 57.579 |

The Ryzen AI 9 HX PRO 370 used Node 24.22.3 (V8 13.6.233.17-node.63).
The Core i9-12900 used Node 20.16.0 (V8 11.3.244.8-node.23). These
measurements include different Node versions and host adapters.

`make samples` stages the independent fixture prover outside the source
tree. It generates 256 instances at K = 256 in resident mode and runs
a separate full replay for each public fixture. Use the same files
on both CPUs. Fresh generation can change response lengths.
`make receipts` tests these files in Lean with a shared terminal key.
Lean accepted all four and rejected changes to the implicit digest and
response. The isolated leaf check also rejected changes to the final mask
and a noncanonical round coefficient before any pin comparison.

`bench.mjs` pins Node and its children to one logical CPU under
`flock /tmp/spliff-host-bench.lock`. The harness first checks an honest
receipt and flips one bit at each of 25 evenly spaced byte offsets,
including the first and last bytes. It also tests a wrong pin, truncation,
an appended zero and a bad header. Traps and process failures fail the
test. It waits for less than one active CPU over one second and discards
timed batches averaging two or more active CPUs including the verifier.
Medians use nine calls after two warmups. ELF timing includes argument
packing and process startup. Wasm timing includes a fresh instance and
input copies with the module already compiled. Both regenerate the key.

## Wasm optimizer

```sh
make optimize
make apps
```

These targets expose optimizer errors with a nonzero exit. For the apps,
build the release modules under each app's `target/wasm32-unknown-unknown/release`
and prepare the inputs described in the [Qwen](../../apps/sglang-tpu-prove/README.md)
and [Spark](../../apps/sparkprove-zkml/README.md) instructions. Set
`QWEN_DATA` and `SPARK_DATA` to the fixture directories if they differ
from each app's `target/validated`. The harness runs the existing scripts
on the original module and only repeats them for a successful fresh output.

| Input | Bytes before | Median before (ms) | Bytes / median after |
| --- | ---: | ---: | --- |
| PM60 receipt | 196,557 | See measurements | SSA lowering failed |
| Qwen4, two layers | 562,564 | 44.903 | Parser rejected input |
| Spark 61-4 | 661,746 | 113.174 | Parser rejected input |
| Spark 8-1 | 661,746 | 104.618 | Parser rejected input |
| PM60 multiplication only | 680 | — | 1,023 bytes |

The app baselines used one CPU on the Ryzen AI 9 HX PRO 370 with
Node 24.22.3 and V8 13.6.233.17-node.63. Qwen used 31 samples and
a 97,984-byte proof. Spark used 21 samples on 104,798- and 104,573-byte
proofs. Both app harnesses accepted the valid proofs and rejected
their mutations. Spark returned status 1 because both medians exceeded
its 8 ms goal. The driver checks for both completed cases and both
successful mutation tests before continuing past this timing failure.

The Sinter Wasm validator accepts the complete PM60 module but
`optimize-wasm` reports `invalid Wasm input or unsupported SSA lowering`.
For both Rust apps it reports `malformed or unsupported Wasm input`.
Both pass `wasm-tools validate` and contain indirect calls outside this
optimizer's direct-call subset (169 in Qwen, 217 in Spark). There is no
optimized verifier to time.
The standalone multiplication control did round-trip, grew by 343 bytes
and passed 10,036 comparisons against JavaScript BigInt in both forms.

### SHA-256 of the measured inputs

```text
703540f674ef97343a3e788a587c86e45b9535f3a98ed137e168d5d5a46f9d38  checker
0efe0d175ec9313e74be176bde4952b7394dd0e9baad16057e9207af6c5fe639  libpm60.dylib
36d6008e2e92f7056c88e0c4b14b51caee1ac4f795e4336a8f9a28b916973dd6  pm60.wasm
68eacea0a6c7e64f6f013885a4a79f848999a918bb55e30225edd57469dc5383  qwen4_wasm_verify.wasm
349888f9a87f2040aa5b21d0cd3c9cf2c70630a4823f3e928f0164ff812faea3  spark_verifier.wasm
```
