# RV64IM guest receipts

At 16,777,216 retired instructions the RTX 3080 reached **43.78 MHz on Fibonacci, 33.52 MHz on SHA-256, 23.87 MHz on `chain50` and 22.12 MHz on RAM pointer chase**. These CUDA measurements use the p61/R36 opening. The new PM60 path is experimental. Neither implementation meets the 35–45 KB proof or 2–5 ms standalone verification goals.

**Security status.** Neither receipt format has a complete post-quantum security or zero-knowledge proof. The public run histogram reveals control-flow information. Use test data. The [Lean development](../../lean/Spliff/SingleRingZeroBridge.lean) distinguishes the shared-block checks from its separate public-coin PM construction. Its theorems do not certify this Fiat–Shamir transcript, the RV compiler or the terminal response. There is no Binary Jolt comparison on matched hardware here.

## CUDA results with the v11 opening

[Measurements](measurements.csv) report the median and observed minimum–maximum of three warm proofs per guest and length. Each of the 12 runs started in a fresh process with one additional cold proof. Every sample re-executed the guest. The prover reused allocations, public keys and the circuit for an identical public layout. Wall time starts before reading the program and ends after closing the serialized proof. Process launch is excluded. Throughput is retired instructions divided by wall time. Proof lengths exclude the ELF and the 344-byte claim.

One M denotes 1,048,576 instructions. RAM is `ram_pointer_chase`. At 16M, `chain50` retired 8,388,600 M instructions, including 2,097,150 divisions. Verification times use nine fresh processes per cell and CPU, three for each warm proof, with one logical CPU and one OpenMP thread. The CSV uses `verify_median_ms` for Zen 5 and `i9_verify_median_ms` for the i9-12900.

| Guest | Retired | MHz | Prove ms | Proof bytes | Zen 5 check ms | i9 check ms |
|---|---:|---:|---:|---:|---:|---:|
| Fibonacci | 1M | 12.44 (11.89–12.55) | 84.27 (83.57–88.19) | 104,582 (104,567–104,587) | 74.15 (72.52–76.43) | 193.76 (188.50–198.79) |
| SHA-256 | 1M | 10.03 (9.40–10.18) | 104.54 (102.98–111.58) | 104,678 (104,658–104,680) | 89.84 (88.62–90.80) | 222.72 (218.87–242.93) |
| `chain50` | 1M | 9.13 (8.31–9.64) | 114.90 (108.79–126.23) | 105,078 (105,065–105,079) | 81.78 (79.24–82.37) | 228.27 (225.58–237.62) |
| RAM | 1M | 8.01 (7.71–8.87) | 130.83 (118.21–135.97) | 106,198 (106,197–106,199) | 81.33 (80.09–82.36) | 228.02 (224.83–230.54) |
| Fibonacci | 8M | 35.33 (31.35–35.74) | 237.46 (234.71–267.58) | 111,474 (111,457–111,490) | 77.39 (76.27–78.47) | 211.14 (190.55–279.77) |
| SHA-256 | 8M | 28.11 (26.99–28.59) | 298.45 (293.40–310.77) | 111,617 (111,582–111,626) | 93.08 (92.06–93.77) | 168.30 (157.09–227.02) |
| `chain50` | 8M | 19.35 (18.00–21.60) | 433.54 (388.34–466.11) | 112,109 (112,105–112,128) | 85.76 (84.90–86.91) | 159.93 (157.59–171.14) |
| RAM | 8M | 19.33 (19.15–20.01) | 433.88 (419.24–437.95) | 114,137 (114,121–114,138) | 85.48 (84.82–87.99) | 159.15 (157.83–166.97) |
| Fibonacci | 16M | 43.78 (43.22–44.26) | 383.23 (379.04–388.20) | 112,955 (112,953–112,961) | 84.41 (81.32–85.32) | 160.84 (157.83–174.56) |
| SHA-256 | 16M | 33.52 (32.90–33.88) | 500.44 (495.26–509.92) | 113,021 (113,008–113,030) | 91.81 (90.92–105.16) | 167.95 (165.79–176.94) |
| `chain50` | 16M | 23.87 (23.34–24.07) | 703.00 (697.02–718.76) | 113,597 (113,584–113,599) | 90.30 (89.60–91.57) | 185.11 (183.46–186.03) |
| RAM | 16M | 22.12 (21.94–22.24) | 758.62 (754.34–764.79) | 115,626 (115,620–115,632) | 89.08 (88.12–89.94) | 180.42 (179.50–182.53) |

### What changed

* [Execution](vm.hpp) retains restart cuts, run counts and a memory log. The four fixtures retire the requested counts. [Run widths](layout.hpp) cover 24-bit start clocks and gaps, a 25-bit final memory version and up to 28 bits for byte multiplicities. Variable shifts still require a host pass.
* [Replay](replay.inc) assigns long code tables to the GPU. The [warp transpose](trace.inc) packs raw slots directly into the witness and the node workspace. Short tables and boundary rows are built concurrently on the host. The [driver](cuda/driver.hpp) uses stream-ordered arena reuse and pinned transfer pages.
* [INT8 block multiplication](cuda/imma.cuh) uses two ten-row tiles. During the [first six linear rounds](rounds.hpp) identical rows across blocks share one weight array. The prover contracts the corresponding signed digits with their block scalars, then reconstructs each physical ring before any block indices mix. The public transpose still uses the original full layout.
* The [cascade](cascade.hpp) selects the third 65,536-row split above 24 witness blocks. The short layout binds eight prefixes and the long one ten. Each split and block key has rank 20. The [opening](tucked.hpp) uses the shared R36 v3 schedule of 32 → 12 → 8 → 6 → 3 columns. The proof therefore still contains a cross-field lift. The CSV breaks out execution, packing, commitment, projection and Gram, LogUp, leaf, transpose, opening and closing time. Device event intervals can overlap host work.

## Experimental PM60 v12

The [degree-eight field](pm60/field.hpp) uses the [reference arithmetic](pm60/field.h) with p = 2⁶⁰ − 399 and X⁸ = 155081206635847819. Three butterflies split X⁶⁴ + 1 into eight slots. The [ring operations](pm60/ring.hpp) pair reciprocal slots in the adjoint. The commitment, LogUp, leaf sumcheck, Libra masks, evaluation rows and opening use this modulus throughout. The checker regenerates all public coefficients. Linux builds test the transforms, adjoint, inverse and public transpose against direct polynomial arithmetic.

The [direct terminal opening](pm60/opening.hpp) concatenates the bound prefixes, including their independent rank-20 secret and error blocks. One quinary unit acts on the entire column. The reader checks the constant terms against the public equation, recovers the nonce images from the response and checks the 32-byte digest, norm, canonical Rice encoding, padding and EOF. The sampler uses integer CDT draws and rejection. This is a large reference opening. It retains all terminal digits. The proposed compact six-column intermediate fold is still missing. The requested security level and proof size remain open.

The following independent CPU measurements use 1M instructions, three fresh i9 prover processes with 12 OpenMP threads and three single-core checks of each proof per machine. The columns give medians and minimum–maximum ranges. These are separate from the CUDA table.

| Guest | Prove s | Proof bytes | Zen 5 check ms | i9 check ms |
|---|---:|---:|---:|---:|
| Fibonacci | 15.63 (15.35–16.11) | 1,280,053 (1,279,912–1,280,117) | 522.7 (519.5–608.7) | 454.1 (384.4–462.0) |
| SHA-256 | 16.82 (15.01–20.98) | 1,339,561 (1,339,541–1,339,613) | 586.8 (580.3–590.6) | 517.3 (473.2–651.3) |
| RAM | 20.45 (14.62–22.49) | 1,610,377 (1,610,357–1,610,485) | 595.4 (592.8–620.0) | 485.4 (466.9–829.2) |
| `chain50` | 28.56 (26.89–32.90) | 1,607,619 (1,607,538–1,607,645) | 605.9 (600.5–612.8) | 568.6 (469.7–645.3) |

The optional [PM60 hybrid](pm60/block.cu) sends the witness and rank-20 key to the GPU for the eight-byte-plane INT8 block product. Replay, the fractional tree, the sumchecks and the terminal opening run on the CPU. The PM60 table measures the CPU build. A separate cold hybrid check on Windows ran 1M Fibonacci in 10.24 seconds, including 8.11 seconds for the opening, and wrote 1,280,068 bytes. That result is a single functional test. It includes device initialization and public key expansion. Three single-core reads of this file took a median of 515.8 ms (514.9–518.1) on Zen 5 and 375.0 ms (374.2–376.5) on the i9. Both readers rejected 25 mutations.

### Long CPU checks

The [long CPU path](cuda/cpu_rounds.hpp) contracts repeated block weights for the first six rounds. It then expands one pair per physical ring. This keeps the initial signed-digit sumcheck from allocating a field pair per digit. Separate 8M Fibonacci and 16M `chain50` runs with both openings produced claims identical to the corresponding CUDA files. These were single correctness runs. At 16M the v11 run peaked at 4.38 GB on Zen 5 and the v12 run peaked at 7.16 GB on the i9. The v12 proof was 1,869,582 bytes. The full 12-case timing sweep above covers v11 only.

## Statement and layout

For ELF receipts, the standalone inputs are a static little-endian ELF64 program, a 344-byte claim and the proof. The claim is the image digest followed by the retired count, final PC, halt code, 32 registers and four I/O words at 0x300000. Other RAM has no public final-state digest. The image must fit ROM and avoid the I/O page. The machine uses aligned accesses, immutable instructions and ECALL or EBREAK halts. Legacy v10 flat-image controls use a separate header and calling convention.

The v11 and v12 headers and transcript domains are distinct. The [reader](main.mm) validates the image digest and claim, re-decodes the public runs and derives the circuit, state and memory buses, LogUp terms, transpose and folded commitment equations. It takes no trace, pin or prover-generated verification key. The header discloses the number of extra RAM words and a sorted list of `(first ROM word, length, capacity)`. A capacity rounds the instance count of a run up to a whole 256-column strip or one eighth of its binade, and a committed activity bit marks the live instances. This reveals which runs were used and roughly how often. Their chronological order, exact counts, register contents between runs and RAM transcript stay out of the file. All descriptions, capacities, circuit nodes and bus wiring enter the transcript before witness commitments.

* **ROM and control flow.** The [compiler](tables.hpp) decodes straight-line runs of at most 64 instructions from the public image. It rejects illegal fetched words and interior control transfers. It derives each selector, register index and immediate directly from ROM. A state bus links the clock, PC, halt code and written registers between runs, with explicit initial and final endpoints. The checker builds the static run circuits once per description. There is no per-cycle Boolean decoder or fetch port.
* **Memory.** [Execution](vm.hpp) uses direct ROM indexing and an open-addressed RAM table. Each load or store contributes its own pre-value, gap and pair of timestamped events at the instruction's position in the run. Other instructions have no memory wires. Separate tables cover initial data, I/O and strictly increasing extra RAM addresses. The million-cycle RAM case had 322,216 loads, 169,300 stores and 16,384 touched words. Fibonacci had zero RAM accesses and nine fixed boundary rows.
* **Arithmetic.** ADD and SUB use a result byte and a carry bit per byte with the subtraction carry-in fixed to one. Comparisons use the carry and equality circuits. M instructions use a batched base-2¹⁶ polynomial identity with seven 18-bit carries, plus signed high, quotient, remainder, division-by-zero and word rules. M50 executed 524,280 M instructions. Results can feed later instructions directly within a run. If an affine chain exceeds the signed-opening bound, the compiler inserts checked copies at register writes.
* **Bit operations.** Immediate shifts route wires directly. When the run histogram contains a variable shift, a public 65,536-row byte-pair table checks fine shifts and bitwise AND with two committed multiplicities. XOR and OR use the AND result. Whole-byte shifts use up to three routing stages. Without variable shifts, logical operations use direct carry gates. Subword memory permutations occur only at their access sites. None of the four large benchmark guests needed it.
* **Packing.** [Planes](planes.hpp) packs 64 instances at a time in parallel from register columns, cycle indices and the memory log. Tables share 256 columns. Each tile uses a power-of-two lane height, and large, partly filled tiles split into smaller pieces. Each table's bit planes round up to a 64-bit ring boundary. The combined column rounds up to 65,536 bits. Reported bits/cycle are `256 * iw / retired`, including all W padding. Derived V rows, masks and the separate field-valued opening grid affect the timers but are outside this W count.

## Bus and opening

The [masked fractional tree](fraction.hpp) combines two fractions as `(n₀d₁ + n₁d₀, d₀d₁)`. The header binds the [upper tree](cap.hpp) and independent message pads before challenges. One masked product checks the upper gates, a nonzero root denominator, the lower GKR endpoints and the M column identities. The lower layers factor the known equality polynomial out of each degree-three round, leaving two free coefficients. The [opening](bus_opening.hpp) batches the two leaf evaluations with fresh randomness and ties them to W, the public active counts and the fixed table. The root numerator must vanish.

The [shared opening](private.hpp) binds W before deriving the projection. It commits the projection, Gram matrix, masks and auxiliary data before the 18 folds. The checker uses the Gram diagonal and full quadratic form. Each hop seals images and masks before its linear sumcheck and seals row evaluations before the reset. These checks share [public equation code](outer.hpp). Zen 5 uses AVX-512 IFMA for the 64-coefficient dot products and VPOPCNTDQ for the prover Gram matrix. The i9 build selects the scalar fallbacks.

In v11, three balanced base-85 digits represent each signed terminal digit. The [shared adapter](../../prover/cuda-tensorcore/ampere/compact36.py) uses eleven radix-64 limbs for each scalar p61 equation. Quotients and carries are committed before five random projections. Each prefix has 23 blinding rings. Its rank-six root takes 1,728 bytes. Response lengths across the measured shapes range from 13,056 to 13,184 coordinates. [security.py](security.py) checks the observed public dimensions and norm recurrence against the shared parameter profile.

## Reproduce

From this app, use a fresh staging directory for each build. Guest generation uses Clang, LLD and LLVM objcopy.

```sh
make guests
python3 -B cuda/stage.py tmp/rv-cuda
python3 -B cuda/stage.py --pm60 tmp/rv-pm
cp build/*.elf tmp/rv-cuda/
cp build/*.elf tmp/rv-pm/
```

For Windows, copy the selected stage immediately below the GPU pool. Use the repository benchmark lock wrapper for the remote job. The following commands are run from the corresponding stage, with the second command reserved for the PM60 build. [with_lock.ps1](cuda/with_lock.ps1) waits for exclusive access to the parent directory's `gpu_bench.lock`. The sweep builds missing executables. It needs Visual Studio 2022, LLVM with OpenMP and CUDA 13.1.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File with_lock.ps1 sweep.ps1 > capture.log
powershell -NoProfile -ExecutionPolicy Bypass -File with_lock.ps1 hybrid.ps1
```

On each Linux x86-64 host, place the v11 stage, captured log and all numbered claim and proof files in the same directory. Use GCC with C++20, OpenMP and OpenSSL development headers. Build on the destination CPU. The checker embeds only public key rows. Choose a logical CPU from the process affinity mask. The measurements used CPU 2.

```sh
flock /tmp/spliff-host-bench.lock sh build_linux.sh check
flock /tmp/spliff-host-bench.lock taskset -c 2 python3 -B measure.py capture.log > reader.log
```

Collect the two reader logs with the prover capture. From the app directory run

```sh
python3 -B cuda/measure.py capture.log --join zen5.log i9.log > tmp/checked.csv
python3 -B security.py
```

For CPU proving, use either stage on Linux. The PM60 stage builds the v12 checker and prover. The optional `hybrid` build requires CUDA. Use a separate build directory for each backend.

```sh
flock /tmp/spliff-host-bench.lock sh build_linux.sh cpu
flock /tmp/spliff-host-bench.lock env OMP_NUM_THREADS=12 OMP_WAIT_POLICY=PASSIVE ./rv cpu fibonacci.elf fib.claim fib.proof 1048576
flock /tmp/spliff-host-bench.lock env OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 taskset -c 2 ./check fibonacci.elf fib.claim fib.proof
flock /tmp/spliff-host-bench.lock env OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 taskset -c 2 python3 -B test_proof_tampering.py --samples 8 --multi 4 --tamper-public --timeout 10 --public fib.claim --proof fib.proof -- ./check fibonacci.elf
```

## Validation

The [measurement harness](cuda/measure.py) checks all 48 CUDA files on both CPUs, including cold controls. It requires exact lengths, distinct transcripts, matching file hashes and matching public results. On each host the first warm proof in each of the 12 cases passed a positive control and rejected 25 mutations and a different guest ELF. That gives 300 rejected mutations and 12 rejected image substitutions per CPU. PM60 independently passed 25 mutations on one 1M proof per guest per host. The four 1M claims matched v11 byte for byte. The Zen 5 reader also verified the 8M Fibonacci and 16M `chain50` PM60 proofs from the i9 and rejected 25 mutations of each. The mutation suite tests file and statement integrity. It cannot establish soundness or zero knowledge.

To inspect v11 runtime bounds, set `CONE_PROFILE=1` on a standalone check, capture stderr and run `python3 -B security.py --profile profile.log`. The original macOS controls remain in [test.py](test.py).
