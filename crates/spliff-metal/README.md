# Metal 4 replay and recursive PCS

`MetalAmxEngine::try_new()` requires unified memory, Metal 4 and 32-lane
SIMD groups. The `metal` engine runs every panel on the GPU, with host
input, binding and ordered reduction.
Use `cpu+metal` for CPU workers alongside the Metal queue. On other platforms
`new()` uses the CPU fallback.

## Trace selection

* `prove_table_fused` checks the entire canonical single-table descriptor
  before using a compiled writer. The weighted SHA-256 tables with 20,465
  or 20,562 wires select profile 2. BLAKE3 with 15,962 or 16,090 wires
  selects profile 3. Full Keccak permutations with 102,724 or 103,047
  wires select profile 4. These profiles emit W and the Boolean forms
  of V together. The same permutation of V in every column preserves
  Gram products. The packed witness preserves public outputs, scratch
  and carries in their original order. Keccak uses a SIMD group per
  permutation, pairing bit positions 32 apart for lane rotations.
  A changed schedule or constraint selects the general evaluator.
  Standalone partial panels also use the general cone evaluator for
  the extra complement coordinates.
* The general evaluator compiles dependency levels into windows of at most
  8,192 wire slots. One SIMD group evaluates 32 executions. Gate operands
  stay in threadgroup memory within a window. Instruction fetches, input
  planes, window imports and exports and final packing still use device
  storage. Reads before a rewrite and in-place skip adders retain their order.
  Each level stores two to five contiguous arrays of operand pairs.
  Fully assigned schedules skip the initial scratch clear. SREL opcode 5
  (SkipAdd) writes bits 1 and 2 of the seven-input count. Opcode 6
  (PopCount) lowers to full adders with four output planes for 1–15 inputs
  and five for 16–31. The temporary carries stay inside the window.
  For widths divisible by 256 a SIMD transpose packs 32 rows at a time.
  Full physical words copy directly into V. Only boundary words and
  virtual coordinates require bitwise evaluation.
* `compact_stage1` takes native words and produces the direct K=128 Stage 1
  profile. It shares the [CUDA trace source](../spliff-cuda/kernels/compact.cuh).
  Each SIMD lane packs consecutive rows into a column with a 32-bit carry.
  Every live ring is eligible for commitment because the native writer
  supplies the trace independently of the placeholder table schedule.
  SHA-256 and BLAKE3 take eight chaining words and sixteen message words.
  SIMON and Keccak take 4 and 50 words respectively, low half first.
  These 20,272, 15,472, 8,832 and 40,000-wire profiles require their own
  relations for proving.

## Commitments and folding

The [shared layout](../spliff-core/src/b4.rs) sets K from the table width.
At widths through 131,072 wires it uses K=128. Up to eight consecutive
panels share a trace command, a product command and a fold command. Each
panel retains its live row count, square Gram, signed projection, XOF,
integer fold and position in the ordered chain. Two slots let the GPU
work on the next grid while the host binds completed panels. Standalone
Metal uses Rayon for binding. Composite workers use scoped threads.
Trace-only calls still deliver each logical panel separately.

For both compact and weighted SHA-256, three rows fit in a column.
65,536 rows give 21,846 columns and 171 K=128 panels. The standalone
compact run submits 21 full grids and a 342-column tail, or 66 command
buffers in place of 513. K=1,024 in the
[CUDA samples](../spliff-cuda/measurements/rtx3080-stage1.csv) changes
the transcript itself. At K=128 the CUDA wall time was 97.953 ms.
At K=1,024 it was 54.512 ms, with only a 2.45 ms difference in B4.

The first three NTT stages use nibble shuffles. Five XOR shuffles per
butterfly sequence finish each transform. Dense full grids use
`b4_ntt_stripe` and `b4_rank_stripe` in pairs of dispatches. A stripe
holds up to 16 rings. A 258-word threadgroup pitch interleaves even and
odd bank indices when reading two frequencies per SIMD group. For each
prime and frequency, one threadgroup stages the six rank keys once for
all 1,024 columns. Each thread keeps four columns of six sums. A final
transpose emits the canonical order.
On compact SHA-256 this takes 15 pairs and one transpose in the product
command. Packed W occupies 7.4375 MiB and the Shoup key 5.578125 MiB.
The 476 MiB of expanded NTT data passes through 32 MiB of scratch.
The slots share this scratch and up to 24 MiB of partial sums on the
serial queue. Cache residency and DRAM traffic require hardware counters.

Short grids, one-hot layouts and global commitment tiles use the fused
16-column kernel with up to eight ring partitions. A single partition
writes the canonical image directly. Only multiple partitions need reduction.
The stripe path for a full dense grid reduces 64 logical passes over
the key to one at the cost of stripe writes and partial-sum reads.

The [shared one-hot plan](../spliff-core/src/b4.rs) excludes pointer bits
from the dense contribution. A fully covered ring needs no dense transform.
A mixed ring still needs one. Each selector is decoded from the packed
witness once per column, reading the words covering the chunk. Each
span stores one 16-bit index, with 8192 reserved for an empty span.
The gather takes constant work per span and output coordinate. Small
chunks use a single register shuffle. Larger chunks select the key ring
and two factors of the monomial with shuffles.
The gather uses public memory offsets. Pointers spanning more than 32 rings
are split. A multi-hot span is an invalid input. Empty spans contribute
zero to accommodate padding and split pointers. The relation checks
one-hot validity.

The default `ZkStructuralZeroSkip` mode can skip empty dense rings,
zero fold tiles and individual zero planes after the transpose.
Timing and memory traffic can depend on the witness.
`ZkConstantTime` uses dense ring lists, disables these skips and scrubs
owned scratch buffers.

The replay Gram kernel mirrors the upper triangle independently for
each panel. For its 256 Bin1 rows, write D = J+ XOR J−. The contribution is
`popcount((W XOR J−) AND D) - popcount(J− AND D)`. The second term is
a public row bias computed once during setup. This also handles bits
set in both masks. Folding uses eight signed weight planes per group
of 32 columns. No FP32 expansion is needed for these Metal operations.

Standalone B4 and resident PM60 use one global Gram and 768 three-factor
Bin1 rows per column. Four columns share the tensor signs and masks
in each SIMD group. The device returns one signed i16
per wire for each of 18 challenges. At K ≤ 128 the largest magnitude
is 16,256. Wider B4 folds check for i16 overflow on device and the host
checks the 16,380 acceptance bound before committing the single Z digit.

For one unlinked table without selectors or memory protocols, PM60 keeps
W resident through 128 columns, 64 panels and 512 rings per row. The
device transforms packed binary columns or signed 2,048-ring PCS blocks
and evaluates twelve rank products. Each key load feeds up to four blocks.
The CPU finishes the inverse transforms and the small upper tree levels.
The `radix4_blocks` hook still accepts full-width stripes of signed bytes.
C and Z trees use signed 16-bit digits.

## Recursive PCS

In `ZkStructuralZeroSkip`, `resident_digits` accepts non-leaf radix-four
blocks of 1,024, 2,048, 4,096 or 8,192 rings. The host checks the source
reader and writes biased 16-bit codes into shared storage. Complete
logical zero blocks share one image. The last block has literal zero
padding. The PM60 transform extracts signed digits from the shared codes
for W₀ and later layer commitments, respecting the full frequency key
stride even for shorter blocks. When the next tree level uses full-width
blocks, `upper_blocks` reads its signed 32-bit rows directly. Transform
scratch holds at most 128 MiB of spectra.

* A proof can retain the signed C, Y/G and Z stripes in shared buffers.
  The tree transform reads each stripe at its final source offset. For B4,
  Metal checks the 15-bit bound and writes each retained bottom level
  directly into W₀'s code buffer. The host supplies the remaining levels,
  low digits and fresh pads. A missing Y/G stripe uses the checked reader.
  For PM60 the same cache contracts C and Z with the 64 coefficient
  weights, omitting the final block padding.
* The B4 `gram` and `linear` hooks read logical codes, so shared zero
  blocks keep their original offsets. Gram binds rows independently
  within each panel before binding panels. Linear binds six coefficient
  bits before combining the matrix and tensor weights by ring. Each
  round returns two E4 evaluations to the host transcript. Unsupported
  layouts are declined before the first challenge. The prover selects
  these hooks for eligible single-table proofs. Linked layouts can
  retain their trees independently of that selection.
* `DigitRange` builds two 256-entry marginals on the GPU. The prover
  evaluates the first two small grids and owns all transcript challenges.
  Metal evaluates the third grid from the histogram, binds the code lookup
  table, then computes and reduces six evaluations per round. Only live
  rows and two distinct zero cases need intermediate coefficient storage.
* `partials` accumulates four 15-bit pieces per field limb and returns 64
  extension elements per block. The negacyclic fold uses SIMD-group matrix
  products. Quinary factors and digits are exact in half precision. Even
  65,536 blocks sum to at most 2²⁴ in absolute magnitude, within the exact
  integer range of each float accumulator. Metal checks the signed 16-bit
  response bound before the prover consumes the result.

Page-aligned keys, weights and result slices can be borrowed directly for
synchronous GPU access. Other slices use owned shared buffers. Small leaves
and constant-time proofs retain the prover's existing paths. See the
[Stage 2 measurements and parity tests](measurements/stage2-m2-max.md).

## Measurements

The [w105 M2 Max run](measurements/w105.md) includes the warm Stage 1
and standalone measurements, per-stage timings and pipeline limits.
Use `SPLIFF_FOLDED_TIMINGS=1` for host marks. `SPLIFF_METAL_TIMINGS=1`
splits command buffers for diagnostic GPU timestamps and reports
standalone copies. Leave it unset for wall-time comparisons.

The [compact Stage 1 run](measurements/m2-max.csv) uses 20,272 wires and
171 panels. The weighted SHA-256 application uses a different layout.
The direct example times
the whole stage with native words ready, then independently recomputes the
dual-prime image of the integer fold. It generates no receipt.

```sh
cargo test --release -p spliff-metal
cargo run --release -p spliff-metal --example metal_compact -- 65536
# With the historical descriptor available
SPLIFF_METAL_LEGACY_SHA="$dir/sha256.srel" cargo test --release -p spliff-metal emitted_tables_match_scalar
SPLIFF_SREL_DIR="$dir" cargo run --release -p spliff-cli --example composite -- metal cpu+metal 65536 1
```
