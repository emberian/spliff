# SPLIFF-PM60

This is an experimental single-modulus prover and **pinned transcript checker**.
It has a C++20 driver, CPU, CUDA and Vulkan back ends, and one freestanding C
checker for both native code and Wasm SIMD. Version `PM60V01` is local to this
directory. The fixture driver uses public deterministic inputs. Do not use it
for private witnesses.

## What a successful check means

The fast verifier needs an independently trusted 32-byte pin. It checks the
degree-two sumcheck recursion, final masked product, pin, canonical response,
response norm and implicit terminal commitment. The pin is the BLAKE3 digest
of the transcript through the terminal target. A pin supplied by the prover
alongside its receipt gives a **consistency check only**. In particular the
reader cannot derive the initial Gram claim, the final evaluations or the
two folded targets from a public circuit output. It does not check an opening
of the sumcheck mask bank or a reverse-DAG tie to the folded commitment.
The timings below measure this limited operation.

For a stronger functional test, `replay` accepts the cone, dimensions, public
fixture ID and output digest, 32 audit bytes and receipt. It regenerates the
whole public trace and recomputes the transcript byte for byte, including
the block equations, digit images, both roots and terminal target. It does
not read a pin. Its cost includes prover work. The audit bytes reproduce the
mask and blind stream and must only be used with public fixtures. Response
randomness comes from a separate OS draw. Neither mode implements a succinct
standalone zero-knowledge argument for an arbitrary private witness.
The implementation has no HVZK, concrete security-bit or post-quantum
security certification.

## Build in a fresh directory

Start at the repository root. Use Linux x86-64 with GCC, OpenMP, Make and
Python 3.11 or later. The stage script creates a new directory outside the
checkout and copies the four Lean descriptors and vendored BLAKE3 sources.
The commands below run on the selected build or measurement machine.

```sh
scratch=$(mktemp -d)
cd "$(python3 -B prover/pm60-zero-bridge/stage.py "$scratch/source")"
export OMP_NUM_THREADS=24 OMP_PLACES=threads OMP_PROC_BIND=true
make -j4 smoke
make verifier.wasm
```

`smoke` checks the four known answers from the circuit certificate,
butterflies, full-width reductions and dot products, sampled columns against
direct negacyclic multiplication, Gram entries against scalar popcounts,
serialization, cross-mode replay and altered public data. The Wasm build
needs Clang with the wasm32 target and wasm-ld. No WASI library or host
imports are used.

```sh
make -j4 vk vk-check
./vk-check
python3 -B smoke.py ./vk
make -j4 tensor.cubin cuda cuda-check
./cuda-check
python3 -B smoke.py ./cuda
```

Select an AMD physical device using the Vulkan ICD environment if needed.
The Vulkan driver requires 1.3, shaderInt64, maintenance4, integer dot
products and coherent HOST_CACHED staging. Set `GLSLANG` to a recent
glslangValidator that accepts GL_EXT_integer_dot_product. Install spirv-val.
The two shaders were compiled to Vulkan 1.3 SPIR-V and validated before
deployment. There are no buffer fills. CUDA uses the driver API. Supply
`CUDA_INC` and `CUDA_LIB` if needed. For a Linux driver with a Windows CUDA
toolkit, run `nvcc --cubin -O3 -arch=sm_86 tensor.cu -o tensor.cubin` in a
Visual Studio developer prompt, copy the cubin beside the Linux executable
and build the latter with the CUDA headers and Linux driver library.
Use the shared device lock for all GPU checks and measurements.

## One run

```sh
mkdir -p samples
./pm60 ../cones/sha256.cone 2048 256 1 samples/sha resident
./verifier samples/sha-1.pin samples/sha-1.proof
./pm60 ../cones/sha256.cone 2048 256 replay samples/sha-1
python3 -B security_pm60.py
```

Arguments are a CONE1 file, power-of-two instance count from K to 65,536,
K of 256 or 1,024, trial count and output prefix. Trial zero warms the
process. Each retained run writes `.proof`, `.pin`, `.public` and `.audit`.
A public statement holds a little-endian 64-bit fixture ID and a 32-byte
output digest. The audit fixture XOF fills complete compression inputs,
including chaining state. SIMON uses the key schedule embedded in the
descriptor. RV64IM is the descriptor's multiply-add-XOR block. The SHA and
BLAKE3 workloads count compression instances, not variable-length messages.

## Arithmetic and transcript

* The modulus is `2^60 - 399`. One fold of a full 128-bit accumulator can
  still occupy 77 bits. The reducer uses three folds and canonical
  subtraction. `security_pm60.py` checks a Lucas certificate, the order
  of the root, factor degrees, the strict small-unit threshold and integer
  capacities with arbitrary precision. It does not estimate BKZ costs.
* Degree 64, rank 20 gives 1,280 coordinates. Three butterflies split each
  ring into eight degree-eight slots. Slot zero has relation
  `X^8 = 155081206635847819`. The CPU multiplies slots by interpolation
  at 15 base-field points. AVX-512 IFMA handles dot products where
  available, VNNI handles signed folds and VPOPCNTDQ handles binary dots.
  The fallback uses integer arithmetic and popcount. CUDA uses INT8 IMMA
  and AND/POPC binary tensor instructions. Vulkan uses packed four-byte
  dots and bit counts. Both GPU back ends return exact integer partials,
  with recombination and later protocol work on the CPU.
* Every witness panel is 65,536 by 256 bits, or 2 MiB. A descriptor solve
  processes 64 columns at once. The driver hashes the descriptor, shape,
  fixture, ordered block commitments and public outputs before deriving
  Bin1. It generates 128 signed projection rows in 128 KiB strips, then
  binds all projection panels and the complete coupled K by K Gram matrix.
  This is an ordered BLAKE3 transcript. There are no Merkle inclusion proofs.
* The driver draws a K by tau matrix over the integers from −127 to 127,
  with tau 18 or 19, then block and column weights from the same alphabet.
  It checks both `A Z_fold beta = sum_b gamma_b C_b alpha beta` in the ring
  and the corresponding integer projection. The one mixed image has 9,600
  bytes of 60-bit coordinates and occupies 10,240 bytes in 64-bit storage.
  The folded block reserves 19 signed 32-bit words per row. There is no
  cross-field carry chain.
* The leaf contracts the Gram identity and its diagonal linear tie with
  independent degree-eight mixers. The second factor subtracts a random
  multiple of the constant one. Every round checks both endpoint sums
  before emitting a masked zero endpoint and leading coefficient.
  The zero-sum quadratic mask carries the previous mask evaluation equally
  to both endpoints. The integer bound check concerns honest bit traces.
* Four balanced base-257 planes are split into chunks of 24 rings, with 20
  short secret rings and 20 error rings per column. Images are hashed before
  each short polynomial challenge, folding first into six groups and then
  one. The terminal map contains 20 module equations and one ring-linear
  evaluation. The implicit digest binds both. The sampler uses a floating
  point bucket CDT, a within-bucket correction, a 12-sigma cutoff and
  rejection sampling with sigma `2^36` and a checked shift limit of sigma/3.5.
  It is variable-time. The response encodes 4,096 signed coefficients with
  fixed Rice parameter 36, a unary cap and zero final padding. This costs
  about 19.7 kB for the response alone.

## Memory and timing

`resident` uses no scratch files. It regenerates commitments and projections
after the challenges and regenerates the mixed wires for the first
ceil(log2 B) sumcheck rounds, then finishes in memory. The default mode
saves work by spooling block images, projections and contracted field pairs
in unlinked files under the working directory. The largest SHA case has
108 blocks. Its initial mixed table occupies 864 MiB, and the next table
can occupy another 432 MiB. Use a scratch volume with adequate space. These
files are outside process RSS. Neither mode materializes a batch-sized W.

The 2 MiB figure covers one packed panel only. For K=1,024 the Gram step
keeps four virtual panels together. Additional memory includes the shared
key, expanded CPU interpolation key, per-thread circuit scratch, Gram
tables, two field buffers, fold, GPU driver and staging. The measurements
do **not** establish an 8–16 MiB total working set. Linux ru_maxrss is the
process high-water mark, excluding device allocations.

```sh
python3 -B bench.py ./pm60 zen5 cpu
python3 -B bench.py ./vk radeon890m integrated --gpu-busy "$GPU_BUSY_FILE"
python3 -B bench.py ./vk rx6750xt discrete --gpu-busy "$GPU_BUSY_FILE"
flock "$GPU_LOCK" python3 -B bench.py ./cuda rtx3080 cuda-data --nvidia-smi nvidia-smi --max-busy 1
flock "$GPU_LOCK" python3 -B bench.py ./cuda rtx3080-resident ram-results --resident --nvidia-smi nvidia-smi --max-busy 1 \
  --cases sha256:16384:256 sha256:65536:1024 sha256:65536:256
taskset -c "$CORE" python3 -B standalone.py cpu integrated > native.csv
python3 -B report.py cpu integrated --standalone native.csv -o zen5.csv
taskset -c "$CORE" node verify.mjs cuda-data > wasm-verify.json
```

Set the environment variables to the selected card's busy-percent file,
shared lock path and a free logical core. Use a fresh result directory per
configuration. CUDA used eight host workers, the two other hosts used 24.
The i9 CPU series used default OpenMP placement, with explicit thread
placement for the other CPU and GPU runs. Input fixture IDs are 1 through
7, with fresh randomness. Timed proving includes trace generation, device
transfers, hashing, temporary I/O, sumcheck, both folds, response and
encoding. It excludes device initialization, key setup, final file writes
and verifier calls. `verify_ms` is the in-process single-threaded C checker.
`standalone_ms` is the mean of seven timed calls after a warm-up in a fresh
process, excluding file I/O and key generation. Both use the same C source.

The Wasm run reuses all 84 spooled CUDA receipts on one isolated Zen 5
core. Each receipt gets eight warm-ups and seven timed calls plus negative
checks. Its SMT sibling remained idle. Other work was running elsewhere on
that machine. The reader needs neither the generator nor its memory. The
Wasm values in the table are paired with their generating CUDA rows.

The i9 CPU series used a pre-run CPU activity sample. The CUDA series used
a WSL file lock and an exclusive-create sentinel in the Windows pool,
an initial utilization check per case and an activity check between trials.
The Windows sentinel was still open in another process when the runs ended.
Linux CPU counters inside WSL do not capture Windows workloads. Treat the
resident results as diagnostic, especially SHA-256 at 65,536 and K=256. The Vulkan and Zen runs check
background CPU activity by subtracting process CPU time from system active
time. A trial above the limit is discarded and the program warms up again.
An idle sample or lock alone cannot guarantee the absence of competing
work throughout an interval. Load averages include earlier trials.

## Measurements

Values are medians with [minimum–maximum] over seven retained runs. Peak
MiB is the maximum process RSS. Receipt sizes exclude the 32-byte pin.
Native and Wasm times cover pinned verification only. Native times are from
the standalone program where the CSV includes `standalone_ms`, otherwise
from the same checker called directly after proving. The negative checks
flip one bit at each of 25 positions per receipt. The standalone programs
also check a wrong pin and invalid lengths.

<!-- measurements -->

Raw trial records are in [rtx3080.csv](rtx3080.csv), [rx6750xt-i9.csv](rx6750xt-i9.csv) and [wasm-verify.json](wasm-verify.json).

| Device | Cone | Batch | K | Prove s | Native ms | Peak MiB | Receipt B | Wasm ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| i9-12900 | blake3 | 16384 | 256 | 3.273 [3.148–3.309] | 0.348 [0.289–0.735] | 74.0 | 33387 [33382–33401] | — |
| i9-12900 | blake3 | 16384 | 1024 | 3.128 [3.103–3.270] | 0.326 [0.286–0.356] | 78.6 | 33132 [33117–33137] | — |
| i9-12900 | blake3 | 65536 | 256 | 12.700 [12.243–14.903] | 0.341 [0.285–0.368] | 75.7 | 33640 [33620–33659] | — |
| i9-12900 | blake3 | 65536 | 1024 | 11.611 [11.300–12.091] | 0.300 [0.292–0.691] | 80.6 | 33388 [33372–33397] | — |
| i9-12900 | sha256 | 16384 | 256 | 5.153 [4.534–5.941] | 0.379 [0.289–0.387] | 76.4 | 33380 [33370–33398] | — |
| i9-12900 | sha256 | 16384 | 1024 | 4.335 [4.260–4.468] | 0.347 [0.290–0.373] | 81.1 | 33129 [33114–33145] | — |
| i9-12900 | sha256 | 65536 | 256 | 17.872 [17.546–18.600] | 0.292 [0.282–0.666] | 77.9 | 33652 [33630–33662] | — |
| i9-12900 | sha256 | 65536 | 1024 | 17.686 [16.494–18.529] | 0.359 [0.291–0.379] | 83.5 | 33388 [33366–33409] | — |
| i9-12900 | simon128 | 16384 | 256 | 1.619 [1.348–1.707] | 0.308 [0.293–0.333] | 67.6 | 33260 [33249–33277] | — |
| i9-12900 | simon128 | 16384 | 1024 | 1.927 [1.848–2.115] | 0.360 [0.328–0.374] | 73.0 | 32998 [32995–33019] | — |
| i9-12900 | simon128 | 65536 | 256 | 5.954 [5.545–6.142] | 0.291 [0.282–0.335] | 68.0 | 33511 [33501–33525] | — |
| i9-12900 | simon128 | 65536 | 1024 | 5.467 [5.400–5.574] | 0.299 [0.283–0.357] | 74.0 | 33259 [33246–33266] | — |
| rtx3080 | blake3 | 16384 | 256 | 1.529 [1.479–1.659] | 0.504 [0.449–0.550] | 155.5 | 33382 [33368–33404] | 1.769 [1.756–1.783] |
| rtx3080 | blake3 | 16384 | 1024 | 1.349 [1.321–1.372] | 0.489 [0.330–0.599] | 159.4 | 33131 [33121–33142] | 1.785 [1.773–1.812] |
| rtx3080 | blake3 | 65536 | 256 | 5.742 [4.984–6.090] | 0.493 [0.344–0.691] | 155.0 | 33650 [33624–33654] | 1.780 [1.755–1.795] |
| rtx3080 | blake3 | 65536 | 1024 | 4.412 [4.343–4.525] | 0.497 [0.324–0.669] | 159.1 | 33390 [33372–33405] | 1.778 [1.734–1.783] |
| rtx3080 | sha256 | 16384 | 256 | 2.166 [2.093–2.321] | 0.463 [0.372–0.630] | 159.9 | 33388 [33373–33399] | 1.749 [1.732–1.810] |
| rtx3080 | sha256 | 16384 | 1024 | 1.820 [1.757–1.854] | 0.453 [0.351–0.738] | 163.5 | 33136 [33123–33140] | 1.777 [1.758–1.793] |
| rtx3080 | sha256 | 65536 | 256 | 7.784 [7.499–12.190] | 0.497 [0.342–0.526] | 159.3 | 33635 [33626–33661] | 1.770 [1.763–1.807] |
| rtx3080 | sha256 | 65536 | 1024 | 6.350 [5.883–6.462] | 0.485 [0.335–0.750] | 163.2 | 33388 [33380–33393] | 1.766 [1.744–1.775] |
| rtx3080 | simon128 | 16384 | 256 | 0.868 [0.826–0.925] | 0.564 [0.326–0.663] | 151.5 | 33255 [33241–33273] | 1.807 [1.750–1.824] |
| rtx3080 | simon128 | 16384 | 1024 | 0.897 [0.861–0.999] | 0.519 [0.409–0.568] | 155.5 | 33005 [32988–33023] | 1.762 [1.756–1.793] |
| rtx3080 | simon128 | 65536 | 256 | 2.813 [2.589–2.904] | 0.476 [0.361–0.733] | 150.2 | 33513 [33487–33522] | 1.820 [1.700–1.836] |
| rtx3080 | simon128 | 65536 | 1024 | 2.327 [2.173–2.568] | 0.613 [0.341–0.777] | 153.9 | 33253 [33250–33267] | 1.805 [1.757–1.846] |
| rtx3080-resident | sha256 | 16384 | 256 | 5.152 [5.056–5.194] | 0.404 [0.342–0.603] | 168.7 | 33388 [33382–33411] | — |
| rtx3080-resident | sha256 | 65536 | 256 | 50.226 [42.487–58.223] | 0.417 [0.327–0.599] | 167.7 | 33640 [33632–33657] | — |
| rtx3080-resident | sha256 | 65536 | 1024 | 17.901 [15.759–28.121] | 0.503 [0.360–0.591] | 167.8 | 33395 [33375–33402] | — |
| rx6750xt | blake3 | 16384 | 256 | 1.463 [1.315–1.539] | 0.291 [0.284–0.300] | 123.9 | 33390 [33365–33413] | — |
| rx6750xt | blake3 | 16384 | 1024 | 1.450 [1.398–1.482] | 0.295 [0.286–0.306] | 130.9 | 33126 [33110–33147] | — |
| rx6750xt | sha256 | 16384 | 256 | 2.029 [2.019–2.160] | 0.301 [0.285–0.313] | 126.6 | 33389 [33374–33409] | — |
| rx6750xt | sha256 | 16384 | 1024 | 1.898 [1.847–2.007] | 0.297 [0.288–0.313] | 133.4 | 33126 [33118–33143] | — |
| rx6750xt | simon128 | 16384 | 256 | 0.794 [0.785–0.801] | 0.290 [0.286–0.303] | 117.1 | 33262 [33247–33274] | — |
| rx6750xt | simon128 | 16384 | 1024 | 0.928 [0.886–0.949] | 0.300 [0.286–0.315] | 124.1 | 32997 [32990–33009] | — |
| rx6750xt | simon128 | 65536 | 256 | 2.558 [2.522–2.636] | 0.295 [0.291–0.306] | 118.0 | 33521 [33511–33534] | — |
| rx6750xt | simon128 | 65536 | 1024 | 2.429 [2.117–2.513] | 0.298 [0.287–0.304] | 125.1 | 33258 [33249–33267] | — |
