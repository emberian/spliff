# PM60 proof-carrying splices

The scalar and degree-eight multipliers have Lean `SbpfSpliceCert` proofs against Sinter's sBPFv3 execution model. The [settlement ELF](bytes/settle.elf) uses both, plus five `sol_sha256` calls. A successful signed transaction in the Agave runtime consumed **67,922 CU**. Both runtimes agreed on the status, account data and CU count in all 17 cases.

| Code in `bytes/` | Bytes | Static instructions | Instructions executed | Agave CU |
| --- | ---: | ---: | ---: | ---: |
| `pm60_mul.bin` | 632 | 79 | 79 | 79 |
| `pm60_slot8_mul.bin` | 47,040 | 5,880 | 5,880 | 5,880 |
| `settle.bin`, successful path | 63,960 | 7,995 | 66,521 | 67,922 |

**Scope.** The executable verifies a public four-row opening with two sumcheck rounds. It implements the PM60 slot arithmetic and `next_claim` relation from [the SPLIFF bridge](../pm60-zero-bridge/verify.h). It uses its own SHA-256 transcript and account format so the opening fits in a single instruction. It does **not** accept the full `PM60V01` wire format, BLAKE3 XOF transcript or lattice terminal proof. The order account supplies the trusted commitment and claim. An authorized initializer must establish what those values mean for the order. Settlement changes two internal balances and a status word. It sends no tokens or lamports. Testing used a local SVM without a network deployment.

The universal proofs cover both arithmetic splices and the native vector operation. Static theorems also check the handler's layout, calls and resource arithmetic. The SHA wrapper, loader interface and complete settlement path have executable parity tests. There is no universal proof of the entire transaction or protocol security.

## Reproduce

From this directory in a SPLIFF checkout, run the fast check with Python 3 (no C compiler required):

```sh
python3 -B check.py
```

This checks the emitted vectors against a pure-Python arbitrary-precision `PM60` `mulp` and `product8` oracle, reconstructs both points using Python SHA-256, and checks the direct sum, both `next_claim` rounds, the opening, the account update, binary layout, CU records and benchmark medians. It reads the recorded runs. To rebuild the proofs and execute both VMs, set `SINTER_SOURCE` and `TRJITT_SOURCE` to the roots of these checkouts.

| Input | Revision used |
| --- | --- |
| Sinter | `31d5fe953c0042f6f3c77fc7e62e0a4929ce1748` |
| Trjitt including Arm and ZellicX86 | `d4705351543bee11a0c889a69591e6e75f63a284` |
| Lean / Lake | `leanprover/lean4:v4.37.1` |
| Rust | `1.98.0-nightly (13f1859f2 2026-06-27)`, dependency versions in `Cargo.lock` |

```sh
JOBS=3 sh reproduce.sh "$SINTER_SOURCE" "$TRJITT_SOURCE"
sh bench.sh
```

Use a Linux build machine for parallel builds. The script uses a single job on Darwin. It copies sources into a fresh directory under `TMPDIR`, prints its location and leaves it for inspection. It builds `metercheck` and `Sinter.Splice.NativeContract`, checks `Native.lean`, emits the machine code and vectors, builds the ELF, runs the Rust meter and compares every file in `bytes/` byte for byte. Cargo needs access to the pinned crates or a populated cache. Timings are hardware-dependent and remain separate from the deterministic comparison.

## What the arithmetic proofs establish

`P60 = 2^60 - 399 = 1152921504606846577` and `ZETA16 = 155081206635847819`. All field words are canonical unsigned little-endian 64-bit values. For `B = 2^20`, write `x = x0 + B x1 + B² x2` and likewise for `y`. Since `B³ = P60 + 399`, the three partials are

```text
u = x0*y0 + 399*(x1*y2 + x2*y1)
v = x0*y1 + x1*y0 + 399*x2*y2
w = x0*y2 + x1*y1 + x2*y0
t = w + (v >> 20)
z = (u + ((v & (B-1)) << 20) + ((t & (B-1)) << 40) + 399*(t >> 20)) mod P60
```

Each partial is below `2^50`. The final `MOD64` uses the nonzero modulus constructed in a register. All products, shifts and additions in the sBPF bodies fit in 64 bits. The C oracle uses wider arithmetic independently.

**The twist needs a separate reduction.** `headroom` proves `16*(2^30-1)^2 < 2^64`, `399*8*(B-1)^2 < 2^52` and `4096*399*8*(B-1)^2 < 2^64`. It also proves `ZETA16*(B-1)^2 > 2^64` and `ZETA16^8 mod P60 = P60-1`. The 12 spare bits apply to the weighted eight-product bound before the twist. For each output index `k`, the code computes

```text
(ZETA16 * sum_{i+j=k+8} x[i]*y[j] + sum_{i+j=k} x[i]*y[j]) mod P60
```

in the quotient by `X^8 - ZETA16`. It reduces each multiply-add, multiplies the reduced high sum by the three digits of `ZETA16` with the proved multiplier, then accumulates the low sum. It stages all eight coefficients before copying to the destination. Both the scratch slice and the destination contain the result on return.

### sBPF calling convention

The raw splice images fall through. A standalone Trjitt test appends `EXIT`. The handler inlines the scalar image once and calls a single copy of the slot image 11 times.

| Splice | Heap pointers in emitted image | Scratch registers | Stack bytes |
| --- | --- | --- | ---: |
| `pm60MulSplice` | `r1=dst, r2=a, r3=b`, 8 bytes each | `r0,r4,r5,r6,r7` | 0 |
| `pm60Slot8MulSplice` | `r1=dst, r2=a, r3=b, r4=tmp`, 64 bytes each | `r0,r5,r6,r7,r8` | 0 |

All slices require 8-byte alignment. `dst` may be disjoint or coincide with `a`. The staging slice must be disjoint from all three. The guard in the partial `pureSpec` checks word bounds and capacity. Sinter's existing `FactCtx` has no PM60 canonicality predicate. The caller must establish canonical inputs before execution. The handler checks every claim and proof word and bounds the integer price product.

`PM60.linked` specializes `checkSpliceWeave_sound` for either certificate. It quantifies over valid physical bindings and arbitrary `pcBase` with Sinter's usual conditions, including a valid resolved layout, consistent initial pointers, sufficient CU, a successful pure specification and `SlotsEmbeddedAt` in a verified v3 program. `simulate` relates the logical register file to real `stepInsn` and `ExecSteps`, proves the exact PC and CU deltas and preserves stack, input and read-only memory. `Main.lean` tests 12 pairs per splice under disjoint placement, in-place placement with separate registers and in-place placement with a shared register. It checks the entire heap. Each `.vectors` record contains the original two operands and the VM result.

## Settlement format and execution

`Order.lean` defines the pure verifier, account policy and reproducible fixture. `Handler.lean` generates the instruction stream. Each call checks its actual subslices with `checkSliceCallSite` and checks registers, liveness and instruction effects with `checkSpliceWeave`. A failed weave would emit status 6. `Budget.lean` rules out this sentinel in the built handler.

One non-executable, program-owned, writable signer account is required. The aligned loader input has the account data at byte 96 and instruction data at byte 10,496 for this 144-byte account. All offsets below are relative to the start of the indicated data, in bytes. Integers are little-endian `u64`. One slot occupies eight such words in ascending coefficient order.

| Buffer | Offset | Contents |
| --- | ---: | --- |
| [order.bin](bytes/order.bin) | 0, 8 | Tag `0x504d3630` and status 1 (active) |
| | 16, 24 | Vault balance and credited balance |
| | 32, 40 | Quantity and unit price |
| | 48 | 32-byte SHA-256 digest of the first 576 instruction bytes |
| | 80 | Initial sumcheck claim, one slot |
| [opening.bin](bytes/opening.bin) | 0, 256 | Four slots of `F` followed by four of `G` |
| | 512 | Constant pad slot |
| | 576, 640 | First round `q0` and `q2` |
| | 704, 768 | Second round `q0` and `q2` |

The instruction is exactly 832 bytes. The initial claim is the sum of the four `F[i]*G[i] + pad` terms. For round `j` in `{0,1}` concatenate the two digests below in counter order `l = 0,1`. Interpret the result as eight little-endian words and reduce each modulo `P60` to obtain the point.

```text
SHA256(LE64(2*j+l) || order[0:144] || opening[576:704+128*j])
```

At point `r` the next claim is `q0 + r*(claim - 2*q0 + (r-1)*q2)`. The opening folds adjacent table entries with `a + r*(b-a)` and then folds the two results at the second point `s`. The verifier compares all eight words of the final claim to `F(r,s)*G(r,s) + pad`.

Both amount operands must be positive. The code checks `price ≤ (P60-1)/quantity` before scalar multiplication so the product is the integer amount. Vault underflow and credit overflow are refused. Account writes follow the final equality check. The fixture moves `125*5000 = 625000` from the vault to credit. [expected.bin](bytes/expected.bin) has status 2, vault 375000 and credit 625319. The VM harness also retries the spent order and checks that it remains unchanged.

### Compute units and frame use

`Main.lean` calls `Trjitt.Sbpf.verifyProgramWithConfig .v3`, compares the decoded program with `linkedText` and runs `Trjitt.Sbpf.runFuel` with the Solana builtin syscall handler and 200,000 fuel. It compares the entire serialized input after each run to the pure result and checks unchanged stack bytes and empty return frames. `meter.rs` loads the 64,080-byte single-segment ELF into LiteSVM 0.18.4, signs and sends fresh transactions and checks the account and custom error after each. It reads `compute_units_consumed` from transaction metadata. The pinned Agave program runtime and BPF loader are 4.3.2 with `solana-sbpf` 0.23.0. These measurements apply to this runtime configuration.

* [Isolated costs](bytes/bodies.csv) subtract a measured 12-CU control from 91 and 5,892 CU. Each test uses the same [pointer setup and return](bytes/probe.bin). The control has ten setup instructions and two return instructions.
* The entry has 2,114 instructions. The leaf at PC 2,114 has 5,880 plus its return. The successful path executes 1,830 entry instructions including 11 calls and five syscalls, plus `11*5881` in the leaf.
* SHA input lengths are 576, 280, 280, 408 and 408 bytes. The extra syscall charge is `85 + max(10, floor(n/2))` per message, totaling 1,401. The four instructions of each SHA splice are already in the instruction count. `66521 + 1401 = 67922`.
* `r9` addresses a 1,672-byte heap workspace in a 32 KiB VM heap. The entry and leaf use zero bytes of local stack storage. The code has no frame-pointer memory access and no nested calls from the leaf. The Solana frame limit is 4,096 bytes.

[Trjitt records](bytes/trjitt.csv) and [Agave records](bytes/agave.csv) include short-circuit failures. Status 1 denotes the account or instruction envelope, 2 the accounting checks, 3 the opening digest, 4 canonical encoding and 5 the terminal identity.

| Case | Status | CU in both runtimes |
| --- | ---: | ---: |
| settle | 0 | 67,922 |
| unsigned | 1 | 11 |
| readonly | 1 | 13 |
| owner | 1 | 22 |
| length | 1 | 17 |
| tag | 1 | 33 |
| inactive | 1 | 35 |
| truncated | 1 | 19 |
| zero | 2 | 285 |
| underflow | 2 | 381 |
| overflow | 2 | 383 |
| price | 2 | 289 |
| opening | 3 | 769 |
| canonical | 4 | 940 |
| r1, round, claim | 5 | 67,893 each |

## Native polynomial accumulation

`PM60.Native.kernel` is a `NativeSpliceSpec 0 2`. It adds two adjacent coefficients to two running sums in a single `v128` register. With accumulator lanes below `15*P60` and incoming lanes below `P60`, the results are exact integer sums below `16*P60` with the correct field residues. Reduce before the next addition if the input bound would be exceeded. Starting at zero, 16 canonical terms always fit. The proof covers one vector addition. Reduction and polynomial multiplication are outside the timed loop.

Sinter's linear scan allocator assigns register 1 to the destination and 0 to the source. `EmitNative.lean` writes the woven images. The proof is parametric over fitting assignments and caller continuations. ZellicX86 executes the ordinary instruction through Sinter's `instructionPlus` with TF and RF clear. LNSym Arm uses `stepi` from an error-free state. Both require the emitted code at the current PC and preserve the source, flags, memory and unrelated registers.

| Image | Bytes in execution order | Operation |
| --- | --- | --- |
| [x64.bin](bytes/x64.bin) | `66 40 0f d4 c8` | `paddq xmm1, xmm0` |
| [arm64.bin](bytes/arm64.bin) | `21 84 e0 4e` | `add v1.2d, v1.2d, v0.2d` |

`bench.S` uses `.incbin` to run those exact bytes in a dependent chain. `bench.sh` builds an inline Rust harness linked against `bench.S`, checks both output lanes after each trial, and times 500,000 trips of 128 adds with `std::time::Instant`, including loop and call overhead. Small constant increments keep both lanes in range for all 64 million additions. `bench.sh` uses `flock /tmp/spliff-host-bench.lock` on Linux and the same file with `fcntl.flock` on macOS. There are two warm-ups and 11 measured trials per host. Figures are elapsed nanoseconds per **two-lane** addition, with no subtraction for overhead.

| CPU | OS | Median ns/vector | Raw trials |
| --- | --- | ---: | --- |
| Intel Core i9-12900 | Linux | 0.205176 | [CSV](x64-i9.csv) |
| AMD Ryzen AI 9 HX PRO 370 | Linux | 0.500552 | [CSV](x64-zen5.csv) |
| Apple M2 Max | macOS | 0.639687 | [CSV](arm64.csv) |

## Lean proof index

There are 72 named theorems including local lemmas. The 36 `#trjitt_verify_axioms` checks cover the exported certificates, linking results, safety and arithmetic lemmas, costs and refusal tests. They permit only `propext`, `Classical.choice` and `Quot.sound`. The modules contain no admissions or new axioms. Concrete decisions use kernel reduction. Names below are relative to `PM60` and the indicated subnamespace.

| File and result | Theorems |
| --- | --- |
| [Field](Field.lean), limb bounds, shifts, expansion and modular product | `headroom`, `low_eq`, `shr_eq`, `mid_eq`, `high_eq`, `digits`, `shift20`, `shift40`, `noWrap`, `combine_eq`, `expand`, `small`, `mul64_eq` |
| [Machine](Machine.lean), straight-line execution and simulation | `exec_cat`, `safe_cat`, `Models.put`, `addr`, `charge`, `getD_eq`, `simulateOne`, `simulate` |
| [Multiply](Multiply.lean), instruction sequences and scalar store | `rotate`, `pair_run`, `twist_run`, `simple_safe`, `reduce_safe`, `product_safe`, `asWord`, `scalar_correct` |
| [Slot](Slot.lean), accumulation and convolution rows | `pack`, `pair_runs`, `seq`, `mac_run`, `dot_run`, `row_run` |
| [Store](Store.lean), framing, staging, output bytes and canonicality | `store_size`, `write_size`, `read_out`, `store_away`, `write_read`, `write_full`, `stage_run`, `copy_run`, `canonical8`, `slot_correct`, `slot_result` |
| [Weave](Weave.lean), `Region` binding and generic certificate | `nodup`, `binding`, `certificate` |
| [Splices](Splices.lean), arithmetic certificates and call sites | `pm60Mul_cert`, `pm60Slot8Mul_cert`, `layouts`, `tooth_alias`, `tooth_clobber`, `tooth_budget` |
| [Audit](Audit.lean), acceptance and footprint checks | `costs`, `accepts`, `shared_register`, `tooth_footprint` |
| [Budget](Budget.lean), `Order` static checks | `size_and_calls`, `frame` |
| [Native](Native.lean), `Native` decoding, one-step execution, lanes, bindings and output | `lazy_add`, `xdecode`, `xstep`, `adecode`, `lanes`, `astep`, `fit`, `add2_lanes`, `output_eq`, `registers`, `live_alias_refused` |

The two `linked` definitions instantiate Sinter's `checkSpliceWeave_sound` and `weaveNativeSplice_sound`. The native machine refinements are fields of `Native.kernel`.

### Refusal tests

* `tooth_alias` rejects `dst=b` and `tmp=dst`. `layouts` accepts disjoint and `dst=a` calls.
* `tooth_clobber` replaces just the first scalar instruction with an undeclared write to `r8`. It also rejects a live caller value in scratch register `r7`.
* `tooth_budget` accepts a 4,096-byte frame at the exact CU bound, then rejects 4,097 bytes or a budget one CU short.
* `tooth_footprint` moves the scalar store from byte 0 to byte 8 of an 8-byte output slice, keeping the body length unchanged.
* `shared_register` accepts a shared base only for matching slice references. `Native.live_alias_refused` rejects a live destination and a register collision between native operands.

