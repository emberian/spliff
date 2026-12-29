# RV64IM guest receipts

At 1,048,576 retired instructions, the v9 CUDA prover has warm median times of **44.76–72.51 ms** on a GeForce RTX 3080. That gives **14.46–23.43 MHz** and a **1.457–1.965×** speedup over the previous Gen 3 x16 medians. All four guests still exceed the 20–30 ms wall-time goal. The standalone checker verifies the receipt against its public claim without executing the guest.

**Experimental security.** All four cascade keys and the terminal key have rank 20 over p = 2⁶¹−1. [security.py](security.py) reports at least 135 post-quantum bits for its estimates. The separate rank-7 block key is unchanged. The estimates cover the stated key and norm parameters. There is no end-to-end security proof for the composed protocol, including the positive-cone integer lift, run compiler, masked tree and extraction slack across hops. The public run histogram discloses control flow. Do not rely on these research receipts for adversarial execution or secrets.

## Results

The [per-proof measurements](measurements.csv) cover Windows 11, CUDA 13.1, an i7-10700KF and an RTX 3080 on a PCIe Gen 3 x16 link. Each guest ran once cold and seven more times in the same process. Every proof executes the guest afresh. The warm prover reuses allocations, public keys and the public circuit for a matching image, final state and run layout. The native wall timer includes execution, packing, proving, serialization and file I/O. It excludes process launch. Effective MHz is `retired / (1000 * wall_ms)`.

| Guest | Bits/cycle | Previous median ms | Median ms | Median MHz | Best ms | Best MHz | Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fibonacci | 112 | 82.9326 | 44.7574 | 23.428 | 42.9337 | 24.423 | 1.853× |
| RAM pointer chase | 208 | 105.6415 | 72.5134 | 14.460 | 64.9214 | 16.151 | 1.457× |
| M50 (`chain50`) | 208 | 110.1760 | 60.0815 | 17.453 | 57.1968 | 18.333 | 1.834× |
| SHA-256 | 128 | 113.6908 | 57.8581 | 18.123 | 55.0331 | 19.054 | 1.965× |

The comparison uses the five warm v8 trials per guest recorded before the format change. The following table covers only the seven warm v9 files per guest. The proof file excludes the separate 344-byte public claim. The Windows checker ran five times per file. The macOS checker ran once per file before the mutation tests. Both columns report the median of those checks for the guest.

| Guest | Median proof B | Smallest–largest B | Windows ms | macOS ms |
|---|---:|---:|---:|---:|
| Fibonacci | 260,623 | 260,589–260,665 | 21.8355 | 23.9040 |
| RAM pointer chase | 262,095 | 262,079–262,147 | 24.7963 | 24.2704 |
| M50 | 260,991 | 260,986–261,036 | 23.8021 | 26.3294 |
| SHA-256 | 261,842 | 261,825–261,868 | 44.9880 | 49.0752 |

### Where the time goes

The table gives independent warm stage medians in milliseconds. GPU time sums CUDA event intervals around submitted batches and can overlap CPU work. A stage may enqueue work that finishes at a later stage's readback.

| Guest | Execute | Pack | Commit | Projection + Gram | LogUp | Opening | GPU |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fibonacci | 4.66 | 3.56 | 4.80 | 2.98 | 4.93 | 21.47 | 23.73 |
| RAM pointer chase | 10.05 | 5.92 | 7.46 | 4.68 | 9.09 | 27.16 | 37.05 |
| M50 | 5.44 | 1.56 | 11.16 | 3.24 | 5.99 | 27.55 | 34.82 |
| SHA-256 | 5.56 | 6.75 | 5.67 | 3.80 | 4.83 | 24.93 | 26.04 |

Opening remains the largest stage. The RAM and M50 GPU intervals alone exceed 30 ms. The [Ampere reference](../../prover/cuda-tensorcore/rtx3080.csv) uses a different statement, bus protocol and ring layout. These fixture results depend on the instruction mix and number of distinct runs.

* [Execution](vm.hpp) keeps run counts, register checkpoints roughly every 512 cycles, and three words per memory access for the previous value and timestamp gap. [Replay](replay.inc) rebuilds the raw run inputs. Long runs execute on the GPU while the host replays only the slices needed by short tables. The four benchmark guests allocate no step or snapshot tapes. Variable shifts still need host rows for the byte histogram and trigger a full-log pass. Fault injection and explicit replay comparisons retain the reference path.
* The [CUDA driver](cuda/driver.hpp) reserves a device arena, stages uploads in pinned memory and recycles buffers in stream order. Batches without readbacks queue without waiting. The next readback checks the accumulated replay and digit-overflow flag. [IMMA](cuda/imma.cuh) unpacks binary tiles in the commitment kernel and skips all-zero masked warp products before loading the key. The witness fold uses binary tensor cores with three signed key planes.
* The [tree cap](cap.hpp) and product pairs stay on the GPU. For a gate-by-lane tensor with at least 64 lanes, [evaluation](cuda/rings.cuh) first sums gate weights selected by the witness bits, then transforms those sums and applies the shared lane factor. Smaller tensors use the general ring evaluator.
* [Terminal CUDA kernels](cuda/terminal.cuh) split and commit every new column of a prefix in one launch. A single root array crosses back per prefix. Each dependent Fiat–Shamir challenge still follows its commitment. The prover retains digits and spectra for the terminal sumcheck, dual maps, nonce images and response shift. The CPU hashes the messages and checks exact Gaussian rejection. It samples three independent nonce candidates during the GPU work and draws more on demand. No sample carries over to another proof.

Set `RV_PROFILE=1` to collect transfer volumes, fence counts, wire offsets, and CPU and CUDA batch timings. CUDA batches are labeled by their first kernel. In a separate profiled Fibonacci run, 281 batches needed 134 host fences. The four linear sumchecks took 8.46 ms including weight generation. The `tucked.publish` span includes waits for earlier cascade work. It cannot isolate the cost of splitting and committing the terminal digits.

### Receipt size and compatibility

V9 packs the terminal grid into 14 columns for each benchmark guest, down from 19. The revised cascade heights and 10,944-digit capacity let two rank-20 images and a sumcheck mask share a column. Three columns cover the last 32,768 folded digits. The longer Gaussian response offsets some of the savings from removing five roots and their row evaluations. Its squared norm limit is now `1.08 * 28288 * sigma²`, below the previous `1.35 * 22784 * sigma²`. The Gaussian level, operator bound, shift ratio and 60 blinding rings are unchanged.

The verifier derives the terminal initial sum from the public equations. Both sides still absorb it. The previous protocol already reconstructed Schnorr nonce images, so there was no nonce field to remove. The new header, layout and transcript require a v9 checker. The CSV contains only v9 receipts.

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

Copy that directory to a build host with CUDA 13.1. On Windows the build uses Visual Studio 2022 Community, LLVM with OpenMP and SM 8.6. Run these commands in the staged directory from `cmd.exe`.

```bat
powershell -NoProfile -File run.ps1 build
powershell -NoProfile -File run.ps1 bench -Cycles 1048576 -Trials 7 > run.log
```

The sweep writes numbered `.claim-N` and `.proof-N` files. Sample zero is cold. Add `-Spans` for profiles or use `run.ps1 test -Guest fibonacci -Replay check` for a full-log comparison. Linux x86-64 has separate `build_linux.sh` and `run_linux.sh` scripts. The v9 measurements cover Windows CUDA and the macOS checker.

Copy `run.log` and every numbered claim and proof into `tmp/sweep` on the Mac. Run the following from the app directory. The script checks the embedded guest, file lengths via `os.path.getsize`, distinct transcripts, consistent claims and all verifier outputs. It runs the repository's mutation tests on each file before writing the CSV.

```sh
make -j3 build/check guests
python3 -B cuda/verify_sweep.py tmp/sweep tmp/sweep/run.log tmp/sweep/measurements.csv --workers 4
```

## Statement and layout

Pin the expected image digest and final state. The last 344 bytes of the little-endian claim hold the digest, retired count, final PC, halt code, 32 registers and four final I/O words at 0x300000. Other RAM has no public final-state digest. Programs up to 4,096 **bytes** stay inline in the proof. Larger public images precede the 344-byte suffix in the claim. Flat images and static ELF64 images must fit the ROM table and avoid the I/O page. The machine supports aligned accesses, immutable instructions, and ECALL or EBREAK halts.

The v9 checker accepts v9 receipts only. The header discloses the number of extra RAM words and a sorted list of `(first ROM word, length, capacity)`. A capacity rounds the instance count of a run up to a whole 256-column strip or one eighth of its binade, and a committed activity bit marks the live instances. This reveals which runs were used and roughly how often. Their chronological order, exact counts, register contents between runs and RAM transcript stay out of the file. All descriptions, capacities, circuit nodes and bus wiring enter the transcript before witness commitments.

* **ROM and control flow.** The [compiler](tables.hpp) decodes straight-line runs of at most 64 instructions from the public image. It rejects illegal fetched words and interior control transfers. It derives each selector, register index and immediate directly from ROM. A state bus links the clock, PC, halt code and written registers between runs, with explicit initial and final endpoints. The checker builds the static run circuits once per description. There is no per-cycle Boolean decoder or fetch port.
* **Memory.** [Execution](vm.hpp) uses direct ROM indexing and an open-addressed RAM table. Each load or store contributes its own pre-value, gap and pair of timestamped events at the instruction's position in the run. Other instructions have no memory wires. Separate tables cover initial data, I/O and strictly increasing extra RAM addresses. The million-cycle RAM case had 322,216 loads, 169,300 stores and 16,384 touched words. Fibonacci had zero RAM accesses and nine fixed boundary rows.
* **Arithmetic.** ADD and SUB use a result byte and a carry bit per byte with the subtraction carry-in fixed to one. Comparisons use the carry and equality circuits. M instructions use a batched base-2¹⁶ polynomial identity with seven 18-bit carries, plus signed high, quotient, remainder, division-by-zero and word rules. M50 executed 524,280 M instructions. Results can feed later instructions directly within a run. If an affine chain exceeds the signed-opening bound, the compiler inserts checked copies at register writes.
* **Bit operations.** Immediate shifts route wires directly. When the run histogram contains a variable shift, a public 65,536-row byte-pair table checks fine shifts and bitwise AND with two committed multiplicities. XOR and OR use the AND result. Whole-byte shifts use up to three routing stages. Without variable shifts, logical operations use direct carry gates. Subword memory permutations occur only at their access sites. The 707-case fixture exercised the byte table. None of the four large benchmark guests needed it.
* **Packing.** [Planes](planes.hpp) packs 64 instances at a time in parallel from register columns, cycle indices and the memory log. Tables share 256 columns. Each tile uses a power-of-two lane height, and large, partly filled tiles split into smaller pieces. Each table's bit planes round up to a 64-bit ring boundary. The combined column rounds up to 65,536 bits. Reported bits/cycle are `256 * iw / retired`, including all W padding. Derived V rows, masks and the separate field-valued opening grid affect the timers but are outside this W count.

## Bus and opening

The [masked fractional tree](fraction.hpp) combines two fractions as `(n₀d₁ + n₁d₀, d₀d₁)`. The header binds the [upper tree](cap.hpp) and independent message pads before challenges. One masked product checks the upper gates, a nonzero root denominator, the lower GKR endpoints and the M column identities. The lower layers factor the known equality polynomial out of each degree-three round, leaving two free coefficients. The [opening](bus_opening.hpp) batches the two leaf evaluations with fresh randomness and ties them to W, the public active counts and the fixed table. The root numerator must vanish.

There is no per-event reciprocal commitment. V6 stored its signed reciprocals in the auxiliary grid, outside W. The cap still costs auxiliary space. For the RAM fixture its 65,536 numerator/denominator pairs use 1,572,864 signed 16-bit digits. The lower tree and folding buffers are temporary prover memory.

The [shared opening](private.hpp) commits W before the projection, then the projection, Gram, masks and auxiliary data before the 18 folds. The linear V6 term uses the Gram diagonal. The quadratic term since V7 uses the full matrix. The RV [cascade](cascade.hpp) has four hops with column heights of 131,072, 32,768, 16,384 and 16,384, each committed under its own rank-20 key over p. Each hop seals the data and mask before its sumcheck, and the evaluations before the next column fold. No intermediate image leaves the prover.

The cascade ends in the [terminal opening](tucked.hpp). Each contiguous extension of the last grid becomes one or more columns of at most 10,944 signed 16-bit digits. The prover splits each digit into two balanced base-256 digits and commits each column under the same rank-20 key over p. The high digit can be +128. Thirty rings of uniform digits close every column. Their sixty byte rings blind the root and the three evaluation rings, which is 37 secret rings beyond the 23 module equations. A final sumcheck reduces the public weights to a common row query, with its mask in dedicated rows of the last column. One Gaussian response then opens all columns at once. Each column has its own quinary challenge, rejected unless it is a unit with operator norm at most 24.

The nonce images are never sent. The checker recomputes `A z - sum c_i U_i` and both evaluation functionals of the same combination, hashes them, and compares the digest from which the challenges were drawn. Sumcheck rounds send two of three coefficients. The other follows from the running claim.

The wire packs canonical 61-bit residues and a signed Rice-coded response with checked final padding. Blinding, pad and mask seeds use `os_urandom_32` or Windows system entropy. The prover checks `144 * ||shift||² <= sigma²` before exact rejection sampling, with sigma = 2²³·⁶⁹. The verifier checks encodings, the response norm and infinity bounds, the challenge digest and end of file.

[security.py](security.py) reads these constants from the headers. The verifier accepts a response of norm at most 2³¹·¹⁴, so two relaxed openings of one root give a kernel vector of norm at most 2³⁸·⁷². For the rank-20 key the estimate is 136.5 post-quantum bits (150.4 classical). The cascade keys reach 135 bits for collisions up to norm 2³⁸·⁷⁵, against 2²⁴·⁵ for two honest digit columns. The Module-LWE estimate for the blinding is 145.0 bits (159.7 classical). Both the C++ verifier and the parameter regression check cap the absolute squared response bound at the v8 limit.

`make wide` raises the separate block key from rank 7 to rank 20. The CUDA measurements use the default rank-7 block key. A separate wide CPU proof and check matched on 16,384 Fibonacci instructions.

## Validation

`make test` covers 1,222 full-width and word M cases, 707 ALU, shift and load results, branches and jumps, SHA-256 of `abc`, decoder substitutions, RAM versions and addresses, byte frequencies, upper-tree nodes, masked rounds, state joins and malformed receipts. CPU and Metal claims agree across flat images and ELF files. The suite compares replayed streams to reference rows, checks the cuts-only path on five guests, and exercises the variable-shift fallback.

The CUDA full-log replay comparisons matched all four million-cycle claims. The macOS checker also accepted the CUDA arithmetic and variable-shift fixtures, whose claims matched Metal. The Windows and macOS CPU checkers accepted all 32 benchmark receipts with matching transcripts. The [tampering suite](../../scripts/test_proof_tampering.py) accepted every original and rejected all **27,936** frame, proof and public-claim mutations, with zero false accepts. These regression checks do not establish cryptographic soundness.
