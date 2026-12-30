# Compact Solana replay and PM60 aggregate opening

**Experimental. A successful read authenticates signed ledger markers, FastFinal certificates and a PM60 opening of aggregate equations. Full execution remains unproved.** The reader reports `execution_proven=false`, `row_constraints_proven=false` and `transaction_signatures_proven=false`. Do not use this receipt to authorize a bank transition. The [v10 reader](../README.md) still verifies more private row relations.

## Measurements

[Trial data](rtx3080.csv) give the five warm trials per slot. Each measurement begins by asking the warm replay process to execute the slot. The timer includes ledger checks, SVM execution, pairing arithmetic, the account journal, packing, publishing the private files, handoff, input parsing, host-to-device transfers, GPU work and closing the public files. Initial capture reads, construction of the VM and conflict schedule, CUDA context setup, key expansion and the first self-checking trial are excluded. Each run draws fresh randomness.

### Single-host replay and CUDA

**Both receipts miss the 48 KB size target and both end-to-end medians exceed 400 ms.** The compact files fit below 80 MB. Single-core verification stayed below 15 ms on all ten measured aggregate receipts on both hosts, including process launch. All times below are milliseconds. The resident timer starts after parsing the compact file in host memory and includes GPU upload through receipt write. Handoff includes the local file read, parsing and synchronization. Each column is a separate median.

| Slot | Compact bytes | Replay + pack | Handoff | Resident | End to end | Receipt bytes | Zen 5 | i9-12900 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 482658242 | 34,732,409 | 979.908 | 31.585 | 187.762 | 1,209.066 | 393,079 | 12.510 | 11.623 |
| 482653434 | 50,865,546 | 1,581.514 | 45.350 | 239.093 | 1,921.384 | 388,629 | 10.742 | 9.294 |

The writer ran on a 10 GiB RTX 3080 with a Core i7-10700KF using Ubuntu under WSL. The replay pool had 12 workers and the writer used eight OpenMP threads. Both the repository lock and the shared GPU lock covered the timed sweeps. The last pre-run sample showed 1% GPU utilization. Replay alone spent median times of 780.477 and 1,153.561 ms in SVM execution. The staged runtime selects the instrumented interpreter on x86. A preliminary JIT run produced zero recorded fetches, failed input validation and yielded no timed sample.

The first five timing columns below use device events. The fold and opening columns use wall time. They exclude host setup, intervening transfers and file writes. LogUp includes reconstruction of the memory histories.

| Slot | Upload + decode | Trace | LogUp | BMMA + fold checks | IMMA images | Ring fold | Opening |
|---|---:|---:|---:|---:|---:|---:|---:|
| 482658242 | 12.507 | 18.558 | 33.139 | 41.372 | 37.103 | 11.694 | 29.480 |
| 482653434 | 16.453 | 42.330 | 15.746 | 59.955 | 57.110 | 15.192 | 39.548 |

Both readers accepted both warm-ups and every timed receipt from an empty working directory with `SOLCAP_DIR` unset. The slot headers matched v10 byte for byte. Each reader ran under the host benchmark lock on one logical CPU, with blst threading disabled. Reader times include both file reads. The CSV also gives wall time with process launch. For each slot on each reader, the first measured receipt passed a positive control and rejected 25/25 standard proof mutations, ten header mutations and five targeted changes to the PM60 opening.

### Split-host comparison

[Separate-host trials](split.csv) used Apple silicon for replay and a Windows RTX 3080 process for the writer. SSH carried the fresh files through a persistent binary stream. All times are milliseconds. The resident column starts with the compact file parsed in host memory. It includes the device upload and final writes. The handoff column is the remaining measured time between replay and the resident writer, including serialization, transfer, parsing and synchronization. Each column is a separate median.

| Slot | Compact bytes | Replay + pack | Handoff | Resident | End to end | Receipt bytes | Zen 5 | i9-12900 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 482658242 | 34,216,754 | 327.405 | 777.415 | 189.625 | 1,305.920 | 393,042 | 12.518 | 9.529 |
| 482653434 | 49,527,154 | 617.187 | 1,140.700 | 284.319 | 2,063.906 | 388,629 | 10.756 | 7.693 |

The binary fold originally read down a strided column. A padded shared-memory transpose now gives coalesced loads. An INT8 matrix product rechecks all Bin1 projections. The median combined BMMA, folding and projection-check interval fell from 58.439 to 41.224 ms on the first capture and from 90.101 to 61.024 ms on the second. The larger slot had a 149.384 ms interval in trial three. All samples count. The v10 figures of 1,921 and 3,063 ms start with expanded tables in host memory and include a different private row proof. These results do not establish a speedup for equivalent verification.

## Authenticated ledger

The public header is 193 bytes. Receipt lengths include the entire ledger prefix and exclude the header. The two captures have different certificate targets.

| Capture | Transactions | CU | Carried certificate | Same-slot certificate |
|---|---:|---:|---|---|
| 482658242 | 533 | 10,498,547 | 424 signers for 482658241 | 426 of 644 for 482658242 |
| 482653434 | 557 | 30,752,086 | 445 signers for 482653432 | Absent |

The quorum test uses stake. The 426 signers represent 332,689,016,787,409,690 of 415,802,597,850,760,614 stake units. The successor's authenticated parent link and vote both identify the first capture. No captured successor certifies the second one.

## What crosses the prover boundary

[replay.py](replay.py) reuses the ledger, LiteSVM, bank, transaction signature, pairing and Agave digest checks from [the capture driver](../main.rs). It replaces the native call before either v10 bit table is built. [compact.rs](compact.rs) uses heap storage behind the interpreter hooks, coalesces contiguous fetches and writes independently decodable 64 KiB LZ4 pages. It stores a page raw if compression would enlarge it. Each private file binds the header and prefix and has a BLAKE3 checksum. Keep it private.

| Quantity | 482658242 | 482653434 |
|---|---:|---:|
| Instructions | 7,650,624 | 25,626,941 |
| Run spans | 1,391,091 | 4,572,976 |
| Memory accesses before splitting | 2,221,286 | 9,217,991 |
| Aligned word events | 2,324,568 | 9,959,525 |
| BLAKE3 compressions | 402,135 | 547,011 |
| SHA-256 compressions | 60,784 | 31,672 |
| BLS base-field products | 63,128 | 31,564 |
| Byte requests | 30,827,348 | 92,450,628 |

A run ends at a control transfer, trap, meter discontinuity or PC discontinuity. Each record includes the instruction count, first and last PC, next PC, remaining meter, terminal flag, opcode and signed displacement of the last instruction. The replay process still visits every fetch and retains its own unexpanded SVM records. Arithmetic operands are reduced to byte multiplicities on that machine. The compact size measures the actual transfer representation. It excludes replay working memory.

A 64-byte BLAKE3 message needs a chaining value, counter, length and flags. The exporter identifies runs of up to 16 dependent compressions, uses the IV by default and preserves exceptional starting CVs. A CUDA prepass regenerates the CVs. The main kernel transposes 32 records within a warp, evaluates the carry scan and XOR gates with Boolean instructions and rotates by lane shuffles. Each record uses 32 input words and 56 groups of ten carry words. Its virtual plane holds the low bits. The final partial warp supplies zero inputs in unused lanes. The 32 XOF outputs on each live journal side feed the 1,024 signed lattice deltas. Warm-up compares digests of **all** final BLAKE3 states and SHA outputs against replay.

[panels.cu](panels.cu) also expands SHA schedule and round values, sBPF run checks, memory deltas and 46 signed radix-65536 Mul384 carries plus the terminal check. It checks the payer debit, aligned account-version ports, CPI permissions and byte multiplicities. SHA records carry intermediate values for a subset of the operations in the compression algorithm. They use a different layout from the v10 CONE1 descriptor.

[logup.cuh](logup.cuh) gives each barrier-delimited epoch a disjoint hash table. An unaligned access can touch two words. A state records the epoch, word, tick, value and mask of known bytes. The first read supplies an unknown byte. Later reads must agree until a write. A terminal event closes the chain back to the empty state. The CUDA fractional sum combines the memory, account and byte tables in PM60 and requires zero numerator and nonzero denominator. The account pairs and byte count identities also have direct checks. Both byte multiplicity sides come from the replay operand pass.

## Fold and verification boundary

Each panel is 256 columns of 65,536 bits. The device streams up to 32 panels at once, with separate reusable witness and virtual buffers. It keeps the decoded source, memory intervals, compression results, projections and folded panels in device memory. The [shared Ampere kernels](../../../prover/cuda-tensorcore/ampere/binary_tiles.cuh) compute binary Gram matrices and signed Bin1 projections using `.and.popc`. A random permutation assigns 120 positive, 120 negative and 16 zero signs in each panel. The bound of 120 fits signed INT8. The device checks the folded squared norm against the Gram contraction and checks all 256 signed projections against the projected fold. The SHA-256 and BLAKE3 panels also check virtual Gram norms with the same signs.

The first reduction happens **before** commitment. Eight unsigned key byte planes multiply the signed panel vectors with INT8 Tensor Cores. Each exact integer dot has absolute value at most `65,536 × 120 × 255 = 2,005,401,600`. The host recombines planes in signed 128-bit arithmetic. The rank-20 key and all polynomial operations use the [shared PM60 arithmetic](../../../prover/pm60-zero-bridge/field.h). The modulus is `2^60 − 399`, the ring is `X^64 + 1` and the order-16 root is `155081206635847819`. Three butterflies give eight degree-eight components.

The writer hashes private inputs, fresh randomness, local reductions and the ordered panel images. It draws one nonzero quinary polynomial per panel. The GPU folds the signed vectors into 65,536 coefficients and the host folds all 1,280 image coordinates. The writer independently checks the resulting rank-20 equation before adding the aggregate and blinding suffix. No cross-field quotient is present.

[statement.hpp](statement.hpp) defines the map used by both binaries. The reader takes exactly a header and receipt. It checks the v10 leader signatures, marker paths, available FEC links, block ID, checkpoint anchors, bank hash and canonical blst votes sequentially. It uses the same two-capture leader, parent and epoch trust parameters. The public key is generated at build time from the shared seed. No capture, GPU, transcript pin or external key file is read.

The receipt begins with `SLPM60A1` and includes the signed ledger, both lattice checkpoints, a 32-byte panel digest, 64 CU and signature bucket totals each, the masked rank-20 root, a 32-byte challenge digest and one Rice-coded response. Bucket totals are disclosed. [response.hpp](response.hpp) uses fresh OS entropy and the PM60 integer CDT sampler and shifted rejection test. The verifier checks canonical field residues, the response encoding and norm, both sums against public counts, then reconstructs the challenge over the complete statement and nonce. The same response opens 22 additional ring equations for the two count vectors, the 16 lattice delta and carry vectors and four aggregate payer limbs.

**Limits.** The private panel digest enters the transcript as an opaque value. The reader cannot recompute the first signed reduction or derive the aggregate root from an ordered pre-fold commitment. It does not check the Boolean gate adjoints, the memory or account LogUp tree, byte requests, range constraints, individual payer rows, all eight SPLIFF conditions or the connection between those rows and the aggregate suffix. The bank hash join authenticates the post-checkpoint. Correct execution from the parent state remains outside the proof. The direct opening has 73,728 response coordinates and at least 39 encoded bits per coordinate. That alone requires 359,424 bytes. A succinct recursive opening with commitment tucking and a public reduction of the private relations remains open. This implementation establishes no zero-knowledge or concrete post-quantum security guarantee.

## Reproduce

Use a private scratch directory outside the checkout. Start here after building the parent app on Apple silicon with its pinned replay dependencies, GMP and LZ4. The replay adapter uses the existing Cargo release fingerprints and native libraries. Rebuild the parent app if those artifacts are stale.

```sh
work=$(mktemp -d)
python3 replay.py "$work/replay"
python3 stage.py cuda "$work/cuda"
python3 stage.py reader "$work/reader"
```

### Replay and CUDA on one host

Stage the portable replay and CUDA client with `python3 replay.py "$work/linux" --cargo` and `python3 stage.py linux "$work/gpu"`. The replay build uses the instrumented dependency sources under the parent app's `build` directory. It selects the interpreter explicitly and checks both instruction and memory counts before export. Transfer those two staged directories to a private working directory on Linux, with the captures in the sibling `capture` directory. Use GMP and LZ4 development libraries, a current Rust toolchain, GCC with OpenMP and the CUDA toolkit.

```sh
(cd linux && RUSTFLAGS="-C target-cpu=native" cargo build --locked --release --bin replay)
(cd gpu && sh build_linux.sh)
```

For WSL with the Windows CUDA toolkit, build `panels.cubin` with `build.cmd device` in a Windows CUDA stage and copy it into the Linux GPU stage before `build_linux.sh`. Set `CUDA_INC` to the mounted toolkit include directory and `CUDA_LIB` to the Linux CUDA driver library directory. Run `powershell -NoProfile -ExecutionPolicy Bypass -File locked.ps1 -LinuxWork "$LinuxGPU" -Trials 5` from the Windows stage under the shared GPU lock directory. The script opens the Windows lock, waits for four idle samples and invokes [run_linux.sh](run_linux.sh) under Ubuntu with the Linux GPU stage as the working directory. On native Linux, run `sh run_linux.sh 5` from that stage under the device lock. Keep the JSON lines of stdout in `runs.jsonl`. For WSL, filter stdout to lines beginning with `{` to omit the Windows lock status. The CUDA client reads new files from `input` after every replay. Public receipts are in `trials`.

### Split-host replay

Set `SOLCAP_DIR` to the [capture root](../README.md#run-both-captures). To generate standalone private exports, run the following from the staged replay directory.

```sh
./replay --slot 482658242 --compact ../input --require-finality
./replay --slot 482653434 --compact ../input
```

Copy the staged CUDA sources to a private child directory of the shared GPU lock directory. Build with Visual Studio 2022 Community, LLVM with OpenMP and CUDA targeting sm_86. From that directory run `build.cmd` and create a `trials` directory. For a resident-only run, copy the three files per slot from `input` beside the executable and run `powershell -NoProfile -ExecutionPolicy Bypass -File locked.ps1 -Trials 5`.

For end-to-end measurements, set `GPU_HOST` to the SSH destination and `GPU_DIR` to the remote staging directory relative to the SSH home. No pre-existing private exports are required on the GPU host. Run from this source directory.

```sh
src=$PWD
(cd "$work" && python3 "$src/../../../scripts/locked.py" python3 "$src/bench.py" \
    "$work/replay/replay" "$GPU_HOST" "$GPU_DIR" > runs.jsonl)
```

### Standalone readers

Copy only the public `trials` directory and the staged reader to each Linux x86-64 CPU host. From the reader directory, use Rust, GCC with C++20 support and Python 3. The first build prunes the copied Cargo lockfile.

```sh
cargo build --release -j 3
g++ -std=c++20 -O3 -march=native test.cpp "$(find target/release/build -name libslot_b3.a | head -1)" -o test
./test
env -u SOLCAP_DIR target/release/verify_slot_pm60 ../trials/482658242-1.header ../trials/482658242-1.spliff
env -u SOLCAP_DIR flock /tmp/spliff-host-bench.lock python3 verify.py ../trials > verify.jsonl
```

[verify.py](verify.py) selects a quiet physical core, pins the reader to one logical CPU, runs from an empty directory and checks both warm-ups and all trials. It exercises the repository's 25 proof mutations plus ten header and five targeted opening changes on the first measured receipt per slot. Save the two JSONL outputs as `zen5.jsonl` and `i9.jsonl` in the scratch directory. Use `python3 report.py "$work/runs.jsonl" "$work/zen5.jsonl" "$work/i9.jsonl" > rtx3080.csv` here to join results by slot, trial, receipt length and SHA-256.

The key action, CDT construction and Rice coding adapt the experimental PM60FA01 implementation. The adapter uses the parent app's [attribution and licenses](../README.md#attribution).
