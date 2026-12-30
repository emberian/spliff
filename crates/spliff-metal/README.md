# Metal Stage 1

`MetalAmxEngine::try_new()` requires unified memory, Metal 4 and 32-lane
SIMD groups. The API retains its historical name. The `metal` engine now
runs every panel on the GPU, with host input, binding and ordered reduction.
Use `cpu+metal` for CPU workers alongside the Metal queue. On other platforms
`new()` uses the CPU fallback.

## Trace selection

* `prove_table_fused` checks the complete canonical single-table descriptor
  before using a compiled writer. The 20,562-wire weighted SHA-256 table
  selects profile 2 and the 16,090-wire BLAKE3 table selects profile 3.
  The writers emit W once. Both feed the same cone evaluator as the
  general path to derive V. They preserve supplied public outputs,
  zeroed scratch, intermediate carries and the
  order of the nonlinear projection. A change in the schedule or constraints
  sends the table through the general evaluator.
* The general evaluator compiles dependency levels into windows of at most
  8,192 wire slots. One SIMD group evaluates 32 executions. Gate operands
  stay in threadgroup memory within a window. Instruction fetches, input
  planes, window imports and exports and final packing still use device
  storage. Reads before a rewrite and in-place skip adders retain their order.
* `compact_stage1` takes native words and produces the direct K=128 Stage 1
  profile. It shares the [CUDA trace source](../spliff-cuda/kernels/compact.cuh).
  Each SIMD lane owns one column, with consecutive rows concatenated.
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
Metal uses Rayon for binding. Composite workers bind on their own thread.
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
holds up to 16 rings. One threadgroup stages each prime and frequency's
eight rank keys once for all 1,024 columns. Each thread keeps four
columns of eight sums. A final transpose emits the canonical order.
On compact SHA-256 this takes 15 pairs and one transpose in the product
command. The packed W and Shoup key are each 7.4375 MiB. The expanded
NTT scratch is bounded at 32 MiB instead of materializing all 476 MiB.
The slots share this scratch and up to 32 MiB of partial sums on the
serial queue. Cache residency and DRAM traffic require hardware counters.

Short grids, one-hot layouts and global commitment tiles use the fused
16-column kernel with up to eight ring partitions and a reduction.
A full dense grid therefore goes from 64 logical passes over the key
to one. The extra stripe writes and partial-sum reads also cost bandwidth.

The [shared one-hot plan](../spliff-core/src/b4.rs) excludes pointer bits
from the dense contribution. A fully covered ring needs no dense transform.
A mixed ring still needs one. Each selector is decoded from the packed
witness once per column, reading the words covering the chunk. Each
32-ring span then takes one column gather and one modular addition per
output coordinate. Small chunks use a single register shuffle. Larger
chunks select the key ring and two factors of the monomial with shuffles.
Only public offsets address memory. Pointers spanning more than 32 rings
are split. A multi-hot span is an invalid input. Empty spans contribute
zero to accommodate padding and split pointers. The relation checks
one-hot validity.

The packed Gram kernel mirrors the upper triangle independently for
each panel. For Bin1, write D = J+ XOR J−. The integer contribution is
`popcount((W XOR J−) AND D) - popcount(J− AND D)`. The second term is
a public row bias computed once during setup. This also handles bits
set in both masks. Folding uses eight signed weight planes per group
of 32 columns. No FP32 expansion is needed for these Metal operations.

## Measurements

The [M2 Max samples](measurements/m2-max.csv) predate batching. They use one warm-up (trial 0)
and one measured run (trial 1) on an interactive laptop. The proof comparison
used the earlier composite harness and its dependency snapshot with the
updated kernels and host dispatch. Its historical SHA-256 file has SHA-256
`6532dc8b4cca28f1e89bfd108231abfe41222434d9a5f720460dada13302aba9`.
The harness checked the CPU digest, integer fold, both commitment images,
proof verification and statement and proof mutations. The current weighted
SHA-256 table has 20,562 wires and produces a different transcript.

| Profile | Panels | Stage 1 ms | Prover ms |
| --- | ---: | ---: | ---: |
| [Archived Metal hybrid](../../benchmarks/composite/sha64k.csv), 64,260 wires | 512 | 14306.588 | 14374.179 |
| Metal, same descriptor | 512 | 4125.337 | 4169.128 |
| CPU + Metal, same descriptor | 512 | 5613.852 | 5650.350 |
| Direct compact SHA-256, 20,272 wires | 171 | 1404.903 | — |

The ratio of the two standalone samples is 3.47. The direct example times
the whole stage with native words ready, then independently recomputes the
dual-prime image of the integer fold. It generates no receipt.

```sh
cargo test --release -p spliff-metal
cargo run --release -p spliff-metal --example metal_compact -- 65536
# With the historical descriptor available
SPLIFF_METAL_LEGACY_SHA="$dir/sha256.srel" cargo test --release -p spliff-metal emitted_tables_match_scalar
SPLIFF_SREL_DIR="$dir" cargo run --release -p spliff-cli --example composite -- metal cpu+metal 65536 1
```
