# RV64IM guest receipts

At 1,048,576 retired instructions, the v8 prover commits **112–208 bits/cycle** on Fibonacci, RAM pointer chase, SHA-256 and M50. On a GeForce RTX 3080 the median warm proof took **82.9–113.7 ms (9.22–12.64 MHz)**. Complete receipts measured **299,061–300,574 bytes**. The standalone CPU checker verified them without executing the guest.

**The targets remain open.** Fibonacci is the only guest whose median warm proof finished within 100 ms, and none reached 15 MHz. No receipt is below 95 KB. The second target is out of reach for this protocol at the present security level, for the reason given under [Receipt size](#receipt-size). These are fixture measurements. Programs with many distinct short runs can cost much more per instruction.

**Experimental security.** The rank-4 outer keys are gone. Every cascade hop and the terminal opening use rank-20 keys over p = 2⁶¹−1, and [security.py](security.py) estimates at least 135 post-quantum bits for each of them. Those are core-SVP estimates of known lattice attacks on the stated norm bounds, not proofs. The compact rank-7 block key is separate and unchanged. The integer-lift conditions for the positive-cone argument, the run compiler, the masked tree composition and the extraction slack accumulated across the four hops still lack an end-to-end security proof. The public run histogram discloses control-flow information. Treat these as research receipts. Do not rely on them for adversarial execution or secrets.

## Results

[Per-proof measurements](measurements.csv) include the full wall time, device time, stage breakdown, file size, committed width and verification median for each sample. Each guest ran for 1,048,576 instructions with a 344-byte public claim. Effective MHz is `retired / (1000 * wall_ms)`. The native timer includes initialization, guest execution, packing, proving and file I/O. It excludes process launch. Verification uses a separate CPU executable.

### GeForce RTX 3080, CUDA 13.1

The host is an i7-10700KF running Windows 11. The card was idle, on a PCIe Gen 3 x16 link that copied 8.8 GB/s from pageable host memory. Cold is the first receipt of a new process, as the median of five launches. Warm is the median of the next five proofs in one process. Verify is the median of 30 standalone Windows CPU checks per guest, five per receipt. The size range covers all 40 receipts. The macOS CPU checker accepted the 24 files of the warm sweep, with medians of 21.0–32.8 ms.

| Guest | Bits/cycle | Cold ms | Cold MHz | Warm ms | Warm MHz | Best warm ms | Proof B | Verify ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Fibonacci | 112 | 257.67 | 4.069 | 82.93 | 12.644 | 74.57 | 299,061–299,112 | 23.90 |
| RAM pointer chase | 208 | 290.90 | 3.605 | 105.64 | 9.926 | 93.25 | 300,514–300,574 | 26.03 |
| SHA-256 | 128 | 291.86 | 3.593 | 113.69 | 9.223 | 103.45 | 300,297–300,355 | 46.70 |
| M50 | 208 | 283.70 | 3.696 | 110.18 | 9.517 | 100.96 | 299,398–299,447 | 25.44 |

Warm samples of one guest spread by 15–33 ms. Part of that is the Gaussian response, which is redrawn 2.7 times on average and costs about 2.5 ms per draw.

Two earlier sweeps of this card had it on a one-lane link that copied 0.65 GB/s. With the rank-4 outer keys and 103 KB files, cold proofs took 1,025–1,549 ms. With the present keys and the trace uploaded from the host, warm proofs took 116.6–196.9 ms. The [Ampere reference](../../prover/cuda-tensorcore/rtx3080.csv) proves a different statement with a different bus protocol and ring layout.

### Apple M2 Max, Metal 4

These samples ran while other workloads held the one-minute load average near 90. Cold is the first receipt in a new process. Warm is the median of the next three proofs. Verify is the median of 28 fresh checker runs per guest.

| Guest | Bits/cycle | Cold ms | Warm ms | Warm MHz | Proof B | Verify ms |
|---|---:|---:|---:|---:|---:|---:|
| Fibonacci | 112 | 783.90 | 342.00 | 3.066 | 299,077–299,099 | 13.23 |
| RAM pointer chase | 208 | 714.69 | 637.52 | 1.645 | 300,510–300,566 | 21.83 |
| SHA-256 | 128 | 575.23 | 491.09 | 2.135 | 300,323–300,331 | 29.47 |
| M50 | 208 | 729.61 | 578.39 | 1.813 | 299,389–299,450 | 18.54 |

### Where the time goes

Median warm Fibonacci proof on the RTX 3080, in milliseconds: opening 45.0, execute 13.0, commit 6.6, logup 6.4, projection and Gram 5.3, pack 4.1, leaf 1.4. The device was busy for 34.5 ms of the 82.9. M50 keeps the device busy for 54.1 ms, so its device time alone exceeds the 52 ms that 20 MHz would allow.

The execution trace no longer crosses to the device. [Guest execution](vm.hpp) records a checkpoint about every 512 cycles: the registers, the position in the memory log, and how many instances of each run came before. The device [replays](replay.inc) each slice from its checkpoint and writes the raw inputs of every run instance it passes. A load or store contributes only its pre-value and gap. Fibonacci uploads 0.6 MB for this step and the RAM fixture 6.5 MB, where the packed trace took 11.9 and 20.5 MB. The same source file compiles for the host, Metal and CUDA. Small tables that are packed on the host read their inputs from a host replay.

The equation weights of every hop and of the terminal sumcheck are generated on the device from the challenges. Only small base planes for the mask sections cross the link. Product pairs, the tree cap and its digits, the terminal pairs and all sumcheck rounds stay on the device. A whole proof uploads 8.6–21 MB and reads back 3.4–5.2 MB.

What remains on the host is guest execution at 9–15 ms, the Gaussian response, nineteen small round trips for the terminal roots at about 0.5 ms each, and the cost of about 275 separate submissions per proof. Setting `RV_PROFILE=1` adds per-span timings, transfer volumes and wire offsets to the JSON report.

The [Metal kernels](kernels.metal) and [CUDA backend](cuda) perform block commitments, bitmap-guided Bin1, Gram, folds, leaf reductions, fractional gates, row evaluations and their adjoints, and the large cascade operations. Kernels in [trace.inc](trace.inc) and [replay.inc](replay.inc) compile for both backends. CUDA reuses the [Ampere binary tensor tiles and INT8 folds](../../prover/cuda-tensorcore/ampere/) and implements the RV ring transforms and proof rounds separately.


### Receipt size

A Fibonacci receipt of 299,071 bytes holds 19 terminal roots (185,440 bytes), 19 row evaluations (27,816), one Gaussian response (73,668), and 12,147 bytes of sumcheck rounds, logup messages and headers. The cascade already keeps every intermediate commitment as digits of the next level. Only the terminal roots are on the wire.

Every commitment must be bound before the challenge that depends on it. With four hops that is at least twelve separate events, and each ends in a root on the wire. A rank-20 root over p is 9,760 bytes. Roots alone therefore cost 117 KB or more at this rank, before any response. A smaller modulus does not help. The Module-SIS estimate needs about 72,000 bits of root for the 2³⁸·⁷ collision norm the Gaussian response allows, whatever the split between rank and modulus. The earlier 103 KB receipts used 2,048-byte rank-4 roots.

## Reproduce

Use the [Apple prerequisites](../README.md), LLVM with RISC-V support and LLD. Override discovery with `LLVM=/path/to/llvm/bin` and `LLD=/path/to/ld.lld`. Run from this directory.

```sh
make -j3 test build/warm
python3 -B security.py
build/rv metal build/fibonacci.bin tmp/example.claim tmp/example.proof 1048576
build/check tmp/example.claim tmp/example.proof
python3 -B warm.py --cycles 1048576 --samples 3 --verify-samples 7 \
  --guests fibonacci ram_pointer_chase sha256_guest chain50 \
  --save tmp/large >tmp/large.jsonl
grep '"cycles":' tmp/large.jsonl
for g in fibonacci ram_pointer_chase sha256_guest chain50; do
  python3 -B ../../scripts/test_proof_tampering.py --samples 256 --multi 64 --tamper-public \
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

Copy that directory to a build host with CUDA 13.1. On Windows it needs Visual Studio 2022 Community and LLVM with OpenMP: `powershell -File run.ps1 build` builds for SM 8.6 and creates `rv.exe`, `rv.cubin` and a standalone `check.exe`. `run.ps1 bench -Trials 5` writes one cold and five warm receipts per guest and checks each five times. `run.ps1 test -Guest fibonacci` proves once in a new process. Add `-Spans` for the profile and `-Replay check` to compare every replayed input stream with the host reference. On Linux x86-64, `sh build_linux.sh` builds `rv`, `check` and a kernel module for the compute capability of the first GPU, and `sh run_linux.sh` runs the same sweep. The Linux checker was built with GCC 14 and accepted receipts from the Windows prover. The Linux prover has passed only a syntax check and has not run on a GPU. The staging script shares the application headers, prover and verifier, adapting the allocation, hashing, entropy, parallel loops and build environment. The binaries, intermediates and generated sources stay inside the staging directory.

`python3 -B security.py` prints the Module-SIS and Module-LWE estimates and checks its constants against the headers.

## Statement and layout

Pin the expected image digest and final state. The last 344 bytes of the little-endian claim hold the digest, retired count, final PC, halt code, 32 registers and four final I/O words at 0x300000. Other RAM has no public final-state digest. Programs up to 4,096 **bytes** stay inline in the proof. Larger public images precede the 344-byte suffix in the claim. Flat images and static ELF64 images must fit the ROM table and avoid the I/O page. The machine supports aligned accesses, immutable instructions, and ECALL or EBREAK halts.

V8 receipts require the v8 checker. The header discloses the number of extra RAM words and a sorted list of `(first ROM word, length, capacity)`. A capacity rounds the instance count of a run up to a whole 256-column strip or one eighth of its binade, and a committed activity bit marks the live instances. This reveals which runs were used and roughly how often. Their chronological order, exact counts, register contents between runs and RAM transcript stay out of the file. All descriptions, capacities, circuit nodes and bus wiring enter the transcript before witness commitments.

* **ROM and control flow.** The [compiler](tables.hpp) decodes straight-line runs of at most 64 instructions from the public image. It rejects illegal fetched words and interior control transfers. It derives each selector, register index and immediate directly from ROM. A state bus links the clock, PC, halt code and written registers between runs, with explicit initial and final endpoints. The checker builds the static run circuits once per description. There is no per-cycle Boolean decoder or fetch port.
* **Memory.** [Execution](vm.hpp) uses direct ROM indexing and an open-addressed RAM table. Each load or store contributes its own pre-value, gap and pair of timestamped events at the instruction's position in the run. Other instructions have no memory wires. Separate tables cover initial data, I/O and strictly increasing extra RAM addresses. The million-cycle RAM case had 322,216 loads, 169,300 stores and 16,384 touched words. Fibonacci had zero RAM accesses and nine fixed boundary rows.
* **Arithmetic.** ADD and SUB use a result byte and a carry bit per byte with the subtraction carry-in fixed to one. Comparisons use the carry and equality circuits. M instructions use a batched base-2¹⁶ polynomial identity with seven 18-bit carries, plus signed high, quotient, remainder, division-by-zero and word rules. M50 executed 524,280 M instructions. Results can feed later instructions directly within a run. If an affine chain exceeds the signed-opening bound, the compiler inserts checked copies at register writes.
* **Bit operations.** Immediate shifts route wires directly. When the run histogram contains a variable shift, a public 65,536-row byte-pair table checks fine shifts and bitwise AND with two committed multiplicities. XOR and OR use the AND result. Whole-byte shifts use up to three routing stages. Without variable shifts, logical operations use direct carry gates. Subword memory permutations occur only at their access sites. The 707-case fixture exercised the byte table. None of the four large benchmark guests needed it.
* **Packing.** [Planes](planes.hpp) packs 64 instances at a time in parallel from register columns, cycle indices and the memory log. Tables share 256 columns. Each tile uses a power-of-two lane height, and large, partly filled tiles split into smaller pieces. Each table's bit planes round up to a 64-bit ring boundary. The combined column rounds up to 65,536 bits. Reported bits/cycle are `256 * iw / retired`, including all W padding. Derived V rows, masks and the separate field-valued opening grid affect the timers but are outside this W count.

## Bus and opening

The [masked fractional tree](fraction.hpp) combines two fractions as `(n₀d₁ + n₁d₀, d₀d₁)`. The header binds the [upper tree](cap.hpp) and independent message pads before challenges. One masked product checks the upper gates, a nonzero root denominator, the lower GKR endpoints and the M column identities. The lower layers factor the known equality polynomial out of each degree-three round, leaving two free coefficients. The [opening](bus_opening.hpp) batches the two leaf evaluations with fresh randomness and ties them to W, the public active counts and the fixed table. The root numerator must vanish.

There is no per-event reciprocal commitment. V6 stored its signed reciprocals in the auxiliary grid, outside W. The cap still costs auxiliary space. For the RAM fixture its 65,536 numerator/denominator pairs use 1,572,864 signed 16-bit digits. The lower tree and folding buffers are temporary prover memory.

The [shared opening](private.hpp) commits W before the projection, then the projection, Gram, masks and auxiliary data before the 18 folds. The linear V6 term uses the Gram diagonal. The quadratic term since V7 uses the full matrix. The RV [cascade](cascade.hpp) has four hops with column heights of 131,072, 65,536, 32,768 and 16,384, each committed under its own rank-20 key over p. Each hop seals the data and mask before its sumcheck, and the evaluations before the next column fold. No intermediate image leaves the prover.

The cascade ends in the [terminal opening](tucked.hpp). Each contiguous extension of the last grid becomes a column of at most 8,192 signed 16-bit digits. The column is split into signed bytes and committed under one rank-20 key over p. Thirty rings of uniform digits close every column. Their sixty byte rings blind the root and the three evaluation rings, which is 37 secret rings beyond the 23 module equations. A final sumcheck reduces the public weights to a common row query, with its mask in dedicated rows of the last column. One Gaussian response then opens all columns at once. Each column has its own quinary challenge, rejected unless it is a unit with operator norm at most 24.

The nonce images are never sent. The checker recomputes `A z - sum c_i U_i` and both evaluation functionals of the same combination, hashes them, and compares the digest from which the challenges were drawn. Sumcheck rounds send two of three coefficients. The other follows from the running claim.

The wire packs canonical 61-bit residues and a signed Rice-coded response with checked final padding. Blinding, pad and mask seeds use `os_urandom_32` or Windows system entropy. The prover checks `144 * ||shift||² <= sigma²` before exact rejection sampling, with sigma = 2²³·⁶⁹. The verifier checks encodings, the response norm and infinity bounds, the challenge digest and end of file.

[security.py](security.py) reads these constants from the headers. The verifier accepts a response of norm at most 2³¹·¹⁴, so two relaxed openings of one root give a kernel vector of norm at most 2³⁸·⁷³. For the rank-20 key the estimate is 136.5 post-quantum bits (150.4 classical). The cascade keys reach 135 bits for collisions up to norm 2³⁸·⁷⁵, against 2²⁴·⁵ for two honest digit columns. The Module-LWE estimate for the blinding is 145.0 bits (159.7 classical). The margin on the terminal key is thin: a longer column or a wider Gaussian needs rank 21.

`make wide` also raises the block key from rank 7 to rank 20. A 16,384-instruction wide Fibonacci smoke test produced a 299,729-byte receipt and verified in 32.36 ms. The measurements above exclude this profile.

## Validation

The suite checked 1,222 full-width and word M cases, 707 ALU/shift/load results, branches and jumps, SHA-256 of `abc`, decoder and immediate substitutions, RAM versions and addresses, byte counts, upper-tree nodes, masked rounds, state joins, altered claims and malformed receipts. CPU and Metal claims matched for flat and ELF fixtures. A separate repeated-XOR regression exercises the checked-copy fallback. Every proof of the suite also replays its runs from the checkpoints and compares each input stream with the reference rows, so the replay source is checked on all of these cases. The CUDA build of the same source passed that comparison on the four million-cycle guests. The Windows and macOS CPU checkers both accepted every CUDA receipt of the four benchmark guests.

The tampering command above, run with the macOS checker on one warm RTX 3080 receipt per guest, accepted the four originals and rejected **3,492 of 3,492 mutations** with zero false accepts, 873 per receipt. These are black-box regression checks, with no claim of cryptographic soundness.
