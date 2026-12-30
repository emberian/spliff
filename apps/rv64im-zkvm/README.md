# RV64IM guest receipts

**Fibonacci took 72.26 ms (14.51 MHz) with a 105,961-byte median receipt.** The fastest of seven warm proofs took 68.34 ms (15.34 MHz). Windows verification took 43.72 ms. The corresponding medians in `157ff73` were 99.07 ms to prove and 50.58 ms to verify. Only Fibonacci stayed below 106,000 bytes. The 105,000-byte budget, 45 ms prover and 12 ms standalone checker targets remain open.

**Experimental security.** The block key and both p61 split keys now have rank 20. The new R36 opening uses a different set of keys, described below. [security.py](security.py) checks the implementation parameters and response bounds against the shared profile. The new composition has no 135-bit post-quantum certificate. The public run histogram discloses control flow. Use test data.

## Results

The [measurements](measurements.csv) cover Windows 11, CUDA 13.1, an i7-10700KF and an RTX 3080 on a PCIe Gen 3 x16 link. Each guest retired 1,048,576 instructions per proof, once cold and seven times warm. Every proof executes the guest afresh. The warm prover retains public keys, allocations and the public circuit for matching layouts. Wall time includes execution through serialization and file I/O, excluding process launch. MHz is `retired / (1000 * wall_ms)`.

The table uses the seven warm samples. Proof length excludes the 344-byte public claim. Windows verification is the median of the five-check medians per file. The standalone macOS checker read each receipt once for this column. Mac timings describe the validation run only. The attempts column counts the accepted draw and all preceding rejected draws.

| Guest | Median bytes | Range in bytes | Attempts | Wall ms | MHz | Windows check ms | macOS check ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fibonacci | 105,961 | 105,944–105,985 | 2 | 72.26 | 14.51 | 43.72 | 51.16 |
| RAM pointer chase | 108,099 | 108,088–108,116 | 3 | 110.67 | 9.48 | 48.00 | 56.78 |
| M50 (`chain50`) | 106,979 | 106,958–106,996 | 2 | 100.24 | 10.46 | 48.61 | 57.46 |
| SHA-256 | 107,235 | 107,214–107,259 | 2 | 84.57 | 12.40 | 67.41 | 67.79 |

### Where the time goes

These are independent warm medians in milliseconds. GPU time sums device event intervals. Enqueued work can finish during a later stage.

| Guest | Execute | Pack | Commit | Projection + Gram | LogUp | Opening | GPU |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fibonacci | 4.05 | 3.42 | 9.88 | 2.75 | 4.69 | 45.43 | 30.62 |
| RAM pointer chase | 9.50 | 7.80 | 15.07 | 4.54 | 13.09 | 57.57 | 53.09 |
| M50 (`chain50`) | 5.18 | 1.53 | 21.90 | 3.28 | 5.77 | 58.59 | 50.88 |
| SHA-256 | 5.30 | 6.51 | 12.52 | 3.57 | 4.78 | 46.43 | 34.74 |

The [rank-20 block product](cuda/imma.cuh) processes two ten-row tiles per witness block. This saves a third pass over the block while preserving all 20 output rows. Fibonacci commitment fell from 12.60 to 9.88 ms. The 44.76 ms Fibonacci result in `c7cb056` used a rank-seven block key, four p61 hops and a v9 receipt larger than 260,000 bytes. The first v10 build in `a27e392` took 141.51 ms.

Fibonacci's opening fell from 69.85 to 45.43 ms. It includes two p61 reductions, a cross-field lift, four R36 folds and the response. A separate diagnostic measured 20.82 ms in the joint R36 opening, including 1.59 ms for the response. Its first fold took 10,776 rings, of which 6,167 came from the final prefix. The other guests start with 11,052, 12,708 or 12,984 rings. The prefix lengths and transcript order are unchanged.

The [shared CUDA opening](../../prover/cuda-tensorcore/ampere/cap_device.inc) reuses uploaded prefix digits, accumulates radix-64 lift sums on the GPU and retains the padded columns for sumcheck and folding. It caches public key rows and uses pinned staging for small transfers. Host work includes carries, transcript hashing, challenges, short round tails and rejection sampling. The Windows reader embeds the public p61 and R36 rows. The macOS reader embeds R36 rows. Both use [vector projections](../../prover/cuda-tensorcore/ampere/cap_dot.inc) and expand the scalar weights one ring at a time.

**Run conditions.** A shared lock excluded other coordinated builds and benchmarks. In an initial sweep Fibonacci execution spiked to 51.87 ms in one sample and packing times changed from about 7.7 to 3.5 ms during the run. Its wall medians were 91.04 ms for Fibonacci, 105.66 for RAM, 110.51 for M50 and 94.50 for SHA-256. The CSV and both tables use a full second sweep after a separate Fibonacci replay. The link reported Gen 3 x16 before and after that sweep. All seven warm samples per guest are included.

* [Execution](vm.hpp) keeps run counts, register checkpoints roughly every 512 cycles, and three words per memory access for the previous value and timestamp gap. [Replay](replay.inc) rebuilds the raw run inputs. Long runs execute on the GPU while the host replays only the slices needed by short tables. The four benchmark guests allocate no step or snapshot tapes. Variable shifts still need host rows for the byte histogram and trigger a full-log pass. Fault injection and explicit replay comparisons retain the reference path.
* The [CUDA driver](cuda/driver.hpp) reserves a device arena, stages uploads in pinned memory and recycles buffers in stream order. Batches without readbacks queue without waiting. The next readback checks the accumulated replay and digit-overflow flag. [IMMA](cuda/imma.cuh) unpacks binary tiles in the commitment kernel and skips all-zero masked warp products before loading the key. The witness fold uses binary tensor cores with three signed key planes.
* The [tree cap](cap.hpp) and product pairs stay on the GPU. For a gate-by-lane tensor with at least 64 lanes, [evaluation](cuda/rings.cuh) first sums gate weights selected by the witness bits, then transforms those sums and applies the shared lane factor. Smaller tensors use the general ring evaluator.
* [Shared CUDA opening](../../prover/cuda-tensorcore/ampere/compact36.cuh) uses a separate stream-ordered workspace. Its persistent keys contain public data. Each proof seeds fresh blinding, masking and response coins.

### Receipt size and compatibility

The v9 wire paid 136,640 bytes for 14 rank-20 roots and 20,496 bytes for their three-ring row evaluations. The roughly 91 KB response was already using implicit Schnorr nonces. These roots arrived at 12 different Fiat–Shamir boundaries. Combining them only after the last challenge would lose the earlier bindings.

V10 reduces the p61 cascade to two hops. Eight ordered, independently blinded roots now take 13,824 bytes. They bind each prefix when it becomes available. The [joint opening](tucked.hpp) tucks the next hop's column images and mask planes into one root and its evaluations into another before drawing the short challenges. It folds 32 → 12 → 6 → 4 → 3 columns. Three final rank-27 images and their evaluations share one Gaussian response. The reader derives the nonce images from that response. The outer header still identifies v10. The shared inner transcript now uses `spliff/r36/p61-prefix/v2`. Receipts from `a27e392` require the earlier checker.

The terminal sampler uses `σ² ≥ 144 ‖shift‖₂²` and `M = exp(289/288)`, with fresh randomness for every attempt. The 28 warm proofs averaged 2.75 attempts. The [parameter check](security.py) matched all four measured shapes at leaf rank 27. They use variance 12,694,994,638,144 and 13,568 or 13,760 response coordinates. Fourteen standard deviations are about 49.9 million, below half the modulus (34.36 billion). The [Lean theorem](../../lean/Spliff/PaperProofs.lean) also assumes a sub-Gaussian law for its clamping-tail result.

Use `RV_PROFILE=1` for stage counters and wire offsets. Set `CONE_PROFILE=1` to print the joint opening's shapes, byte offsets and timings to stderr.

## Reproduce

Use the [Apple prerequisites](../README.md), LLVM with RISC-V support and LLD. Override discovery with `LLVM=/path/to/llvm/bin` and `LLD=/path/to/ld.lld`. Run from this directory.

```sh
make -j3 test build/warm
python3 -B security.py
build/rv metal build/fibonacci.bin tmp/example.claim tmp/example.proof 1048576
CONE_PROFILE=1 build/check tmp/example.claim tmp/example.proof 2>tmp/profile.log
python3 -B security.py --profile tmp/profile.log
python3 -B warm.py --cycles 1048576 --samples 3 --verify-samples 7 \
  --guests fibonacci ram_pointer_chase sha256_guest chain50 \
  --save tmp/large >tmp/large.jsonl
grep '"cycles":' tmp/large.jsonl
for g in fibonacci ram_pointer_chase sha256_guest chain50; do
  python3 -B ../../scripts/test_proof_tampering.py --samples 20 --multi 4 --tamper-public \
    --public "tmp/large/$g-1048576.claim" --proof "tmp/large/$g-1048576.proof" -- build/check
done
```

Use `cpu` in place of `metal` for a CPU proof. The checker has no Metal dependency. The warm harness checks each file's length, retired count, transcript, unchanged claim and fresh randomness. The response is variable length, so the summary includes the smallest and largest observed proof. `make bench` runs the CPU and Metal provers in separate processes.

To stage CUDA, run the following commands on the source host. The staging directory must be fresh.

```sh
make guests
python3 -B cuda/stage.py tmp/rv-cuda
cp build/*.bin tmp/rv-cuda/
```

Copy that directory to a build host with CUDA 13.1. On Windows the build uses Visual Studio 2022 Community, LLVM with OpenMP and SM 8.6. Run these commands in the staged directory from `cmd.exe`.

```bat
powershell -NoProfile -File run.ps1 build
powershell -NoProfile -File run.ps1 test -Guest fibonacci -Replay check
powershell -NoProfile -File run.ps1 bench -Cycles 1048576 -Trials 7 > run.log
```

The sweep writes numbered `.claim-N` and `.proof-N` files. Sample zero is cold. Add `-Spans` for profiles or use `run.ps1 test -Guest fibonacci -Replay check` for a full-log comparison. Linux x86-64 has separate `build_linux.sh` and `run_linux.sh` scripts. The v10 measurements cover Windows CUDA and the macOS checker.

Copy `run.log` and every numbered claim and proof into `tmp/sweep` on the Mac. Run the following from the app directory. The script checks the embedded guest, file lengths via `os.path.getsize`, distinct transcripts, consistent claims and all verifier outputs. It runs the repository's mutation tests on each file before writing the CSV.

```sh
make -j3 build/check guests
python3 -B cuda/verify_sweep.py tmp/sweep tmp/sweep/run.log tmp/sweep/measurements.csv --workers 1 --probes 25 --timeout 1
```

## Statement and layout

Pin the expected image digest and final state. The last 344 bytes of the little-endian claim hold the digest, retired count, final PC, halt code, 32 registers and four final I/O words at 0x300000. Other RAM has no public final-state digest. Programs up to 4,096 **bytes** stay inline in the proof. Larger public images precede the 344-byte suffix in the claim. Flat images and static ELF64 images must fit the ROM table and avoid the I/O page. The machine supports aligned accesses, immutable instructions, and ECALL or EBREAK halts.

The checker requires the current v10 profile. The header discloses the number of extra RAM words and a sorted list of `(first ROM word, length, capacity)`. A capacity rounds the instance count of a run up to a whole 256-column strip or one eighth of its binade, and a committed activity bit marks the live instances. This reveals which runs were used and roughly how often. Their chronological order, exact counts, register contents between runs and RAM transcript stay out of the file. All descriptions, capacities, circuit nodes and bus wiring enter the transcript before witness commitments.

* **ROM and control flow.** The [compiler](tables.hpp) decodes straight-line runs of at most 64 instructions from the public image. It rejects illegal fetched words and interior control transfers. It derives each selector, register index and immediate directly from ROM. A state bus links the clock, PC, halt code and written registers between runs, with explicit initial and final endpoints. The checker builds the static run circuits once per description. There is no per-cycle Boolean decoder or fetch port.
* **Memory.** [Execution](vm.hpp) uses direct ROM indexing and an open-addressed RAM table. Each load or store contributes its own pre-value, gap and pair of timestamped events at the instruction's position in the run. Other instructions have no memory wires. Separate tables cover initial data, I/O and strictly increasing extra RAM addresses. The million-cycle RAM case had 322,216 loads, 169,300 stores and 16,384 touched words. Fibonacci had zero RAM accesses and nine fixed boundary rows.
* **Arithmetic.** ADD and SUB use a result byte and a carry bit per byte with the subtraction carry-in fixed to one. Comparisons use the carry and equality circuits. M instructions use a batched base-2¹⁶ polynomial identity with seven 18-bit carries, plus signed high, quotient, remainder, division-by-zero and word rules. M50 executed 524,280 M instructions. Results can feed later instructions directly within a run. If an affine chain exceeds the signed-opening bound, the compiler inserts checked copies at register writes.
* **Bit operations.** Immediate shifts route wires directly. When the run histogram contains a variable shift, a public 65,536-row byte-pair table checks fine shifts and bitwise AND with two committed multiplicities. XOR and OR use the AND result. Whole-byte shifts use up to three routing stages. Without variable shifts, logical operations use direct carry gates. Subword memory permutations occur only at their access sites. The 707-case fixture exercised the byte table. None of the four large benchmark guests needed it.
* **Packing.** [Planes](planes.hpp) packs 64 instances at a time in parallel from register columns, cycle indices and the memory log. Tables share 256 columns. Each tile uses a power-of-two lane height, and large, partly filled tiles split into smaller pieces. Each table's bit planes round up to a 64-bit ring boundary. The combined column rounds up to 65,536 bits. Reported bits/cycle are `256 * iw / retired`, including all W padding. Derived V rows, masks and the separate field-valued opening grid affect the timers but are outside this W count.

## Bus and opening

The [masked fractional tree](fraction.hpp) combines two fractions as `(n₀d₁ + n₁d₀, d₀d₁)`. The header binds the [upper tree](cap.hpp) and independent message pads before challenges. One masked product checks the upper gates, a nonzero root denominator, the lower GKR endpoints and the M column identities. The lower layers factor the known equality polynomial out of each degree-three round, leaving two free coefficients. The [opening](bus_opening.hpp) batches the two leaf evaluations with fresh randomness and ties them to W, the public active counts and the fixed table. The root numerator must vanish.

There is no per-event reciprocal commitment. V6 stored its signed reciprocals in the auxiliary grid, outside W. The cap still costs auxiliary space. For the RAM fixture its 65,536 numerator/denominator pairs use 1,572,864 signed 16-bit digits. The lower tree and folding buffers are temporary prover memory.

The [shared opening](private.hpp) commits W before the projection, then the projection, Gram, masks and auxiliary data before the 18 folds. The linear V6 term uses the Gram diagonal. The quadratic term since V7 uses the full matrix. The RV [cascade](cascade.hpp) uses columns of height 131,072 then 65,536. Each hop seals its images and mask before the linear sumcheck and seals the evaluations before the reset. The checker derives the public weights without executing the guest.

Each signed 16-bit terminal digit is represented by three balanced base-85 digits. A prefix ends with 23 independent blinding rings. Its rank-six root takes 1,728 bytes at degree 64 over q = 2³⁶ − 303. The root key includes the prefix index, row and absolute ring number. The verifier derives every length and offset from the public layout.

[The shared adapter](../../prover/cuda-tensorcore/ampere/compact36.py) specializes the [SparkProve opening](../sparkprove-zkml/csrc/cap.cpp) for the Mersenne prime and the ordered prefix list. Each of the three scalar p61 equations uses eleven radix-64 limbs, with quotient and carries committed before five random projections. The rank-five inner folds check the images, row evaluations and masks together. The terminal has 51 blinding rings per column, including 24 beyond the image rank. The checker enforces canonical Q36 elements, the response's squared norm and coordinate bounds, shortest Rice coding, zero padding and exact EOF.

The reference profile supplies the public dimensions and norm recurrence. It does not establish extraction, the hidden digit ranges, the integer lift, the run compiler or zero knowledge for this application. The v9 rank-20 terminal estimate cannot be applied to v10.

## Validation

The [application tests](test.py) cover M arithmetic, ALU and shift results, loads, branches and jumps, SHA-256 of `abc`, decoder substitutions, RAM versions and addresses, byte frequencies, upper-tree nodes, masked rounds, state joins and malformed receipts. CPU and Metal paths share the standalone CPU checker.

The Windows and macOS readers accepted all 32 CUDA receipts with matching transcripts. [The mutation suite](../../scripts/test_proof_tampering.py) rejected all 800 changes across those receipts. Full CUDA replay matched all four public claims. Each file got a positive control, five frame edits, eight single-bit edits, four multi-bit edits and eight claim edits. Each verifier invocation had a one-second timeout.
