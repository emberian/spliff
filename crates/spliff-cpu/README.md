# CPU and Metal stage one

Use `CpuEngine::new()` for runtime dispatch and `CpuEngine::scalar()` for the
reference. `MetalAmxEngine::try_new()` checks for unified memory and a Metal 4
device, compiles the embedded MSL once, and returns a diagnostic on failure.
The [Metal backend](../spliff-metal/) batches up to eight panels per grid.
Use `cpu+metal` to share panel work with CPU workers.
On non-macOS hosts `MetalAmxEngine::new()` reports and uses the CPU path.

## Standalone folds

On SIMD hosts, `CpuEngine::new()` advertises packed B4. The automatic
prover selects it for eligible unlinked single tables with at least 1,024
rows and more than 8,192 coordinates. `CpuEngine::scalar()` leaves this
selection off. Use the explicit folded prover to select PM60.

For a standalone fold the composite asks shared engines in estimated
cost order. The first engine accepting the layout keeps the trace through
projection and folding. A Rayon worker can prepare the public PCS key
during tracing. Only `Unsupported` permits trying another engine.

The folded prover draws 768 TensorBin1 rows under `tensor-bin1/v3`.
Each sign is the first bit minus the second. The low coordinate selects
the inner factor. The two outer signs multiply that inner dot product.
The global Gram counts are `u64` values below `P60 / 2`, encoded with
four centered 15-bit digits. B4 uses six ranks, two primes and 256
odd-root evaluations per prime, for 3,072 words per image.

## Shared-column openings

`spliff_prover::links::stage1(engine, srel, statement, streams, privacy)`
returns the global B4 images, packed triangular Gram, Bin1 responses,
K by 18 signed challenge and all 18 integer columns. The same schedule
drives `links::prove_with_engine`. The engine renders the rows and commits
globally indexed, 256-ring tiles. The host checks assignments and stacks
logical row `p*K+a` in column `a` across every table. It retains this
matrix for the link sumchecks, computes the cone Gram and two-level Bin1,
and applies the shared challenge. All images precede the Bin1 draw.
The challenge follows Y, G and the pre-fold link claims. There is no
inter-panel sign. This interface exposes witness combinations and rejects
the replay-only private router profiles.

## Replay and direct panel contract

- Each input batch starts at logical row zero **within the batch**. Supply
  public ties as little-endian bits in row-major words. Hint plane `h` starts
  at word `h * ceil(batch_rows / 32)`. Slots 0 and 1 are zero and the live
  mask. Skip add stores bits 1 and 2 of the sum.
- `spliff_core::b4::layout` gives the vertical packing and panel width.
  Consecutive logical rows are concatenated without gaps in each column.
  Only the end of the column is rounded up to a 256-bit ring. The CPU
  derives possible wire values from the public schedule and clips the
  list of occupied rings to the live rows of each panel.
- V contains physical wires, the AND and XOR forms for each valid
  product, and signed affine bit rows. Linear equations remain ports.
  Affine sums outside {0,1} are rejected before bit packing. CPU and
  Metal mirror the upper triangle. The shared-column protocol also adds
  live-mask complements for the partially populated last panel.
- In the default `ZkStructuralZeroSkip` mode the CPU skips empty
  ring groups. When each lane has at most one bit set, it gathers
  precomputed monomial spectra. Other groups use the dense NTT.
  Compact Bin1 and folding reuse positions decoded while validating
  whole selectors, including selectors split across ring boundaries.
  Each selected bit takes two mask reads per projection row. Bits
  outside selectors in the same word still use packed arithmetic.
  Timing and cache addresses can depend on witness values. Use
  `ZkConstantTime` for dense processing without witness-indexed reads.
- Before folding a panel, keyed BLAKE3 absorbs its little-endian u64 index
  and live row count, then its u32 commitments by column, rank, prime and
  frequency, then row-major i32 Gram and Bin1. Reject XOF bytes of 255 and
  subtract 127 from every accepted byte. The first 32 XOF bytes are
  the panel root. The first root starts the chain and each subsequent
  value is keyed BLAKE3 of the previous digest and next root. Rebuild
  saved replay bindings after changing the projection or chain.
  This compatibility path keeps its single-column fold, panel-local
  challenges and seed-derived J and beta. Only the shared-column path
  above implements the post-commitment 18-column opening.
- Each CPU worker owns at most 2 MiB of packed W. Each Metal slot can
  hold up to eight of these panels. Additional memory includes
  the trace planes, V, public key and projection, and in-flight reductions.
  On Apple Silicon with dot products, dense replay keeps the signs and
  witness packed. UDOT accumulates byte popcounts and SDOT accumulates
  signed fold terms. This path reports `spliff-cpu-neon-dotprod`.
  The Accelerate fallback uses SGEMM with stripes of at most 1 MiB of
  expanded W and a shared f32 projection (64 MiB at 65,536 coordinates).
  Accelerate selects the execution units. AVX2 accumulates up to 31
  vector popcounts per byte before widening. AVX-512 uses 6 by 4 Gram
  tiles and 4 by 4 signed tiles, masking only the final incomplete vector.
  The signed kernel reuses up to 64 columns of W per block, targeting
  512 KiB across supported replay widths.
- The XDNA 2 replay worker submits signed int8 products in tiles of
  256 rows by 256 columns with depth 16,384. The device returns i32
  partial sums. Replay binds 256 projection rows and a panel-local
  i32 Gram. The host folded prover owns the global Gram and its digits.
- The fused CPU engine claims panels dynamically. At most twice the
  worker count can be in flight. Ring slots hold the panel root, folded
  integer column, folded B4 image and timing. A worker drains consecutive
  ready slots in order while also computing panels. W, V, input planes
  and full products stay in thread-local storage. Their allocations are
  reused across panels and retained until the thread exits. Larger tables
  can grow the buffers. Direct `execute_panel` callers own their outputs.
- `CpuEngine` and `CompositeEngine` call `spliff_cpu::pin_rayon_pool()` at
  construction so sumchecks, PCS and links share the same placement. This
  initializes the global pool when called outside Rayon. Set
  `RAYON_NUM_THREADS` first or construct the engine inside a dedicated
  pool's `install`. Placement persists for the workers' lifetimes.
  `pin_current_rayon_worker()` affects only the calling Rayon worker.
- Use `physical_core_count()` for one worker per physical core or
  `performance_core_count()` for the fastest class. Neither changes the
  pool size. `CompositeEngine::for_host` reserves feeder slots from the
  physical core budget and retains at least one CPU worker. Linux ranks
  allowed CPUs by capacity, base and maximum clocks, then cache locality.
  Windows x64 requests an ideal processor by efficiency
  class within the worker's group. Both rank one allowed thread per core
  before SMT siblings. Apple Silicon reports physical cores by performance
  level and uses best-effort QoS and Mach affinity hints.
- `estimated_dram_bytes_moved` counts one logical witness write for the
  rows fetched and a streaming read for each reduced panel. It excludes
  padding, public tables, outputs and on-chip reuse. The engine checks that
  the number of streamed rows equals the table length. Physical DRAM traffic
  requires hardware counters.
- `stage1_fused_ms` is elapsed table time including setup and ordered
  reduction. `trace_ms` sums CPU trace job durations and Metal trace
  command GPU intervals. Overlapping jobs can make the sum exceed wall time.

## Reproduce

See [hardware measurements and disassembly](ROOFLINE.md) for the
Zen 5, Alder Lake and M2 Max comparison.

Run from the workspace root without target-cpu overrides. Both examples
use the same public AES counter fixture. The benchmark requires hardware
AES. The engines accept any implementation of `TableInputStream`.

```sh
cargo test --release -p spliff-cpu -p spliff-metal --all-targets
cargo build --release -p spliff-cpu -p spliff-metal --examples
RAYON_NUM_THREADS=1 target/release/examples/fused 8192 19
RAYON_NUM_THREADS=1 target/release/examples/metal_fused 8192 19
RAYON_NUM_THREADS=12 target/release/examples/metal_fused 98304 5
```

Each run warms up once, then times complete `prove_table_fused` calls,
including input production. The programs check the digest, folded integer
column and folded commitments on each trial. The 1,024-wire synthetic table
has 62 hint planes, 480 AND constraints, 240 XORs and 240 majority gates.
With 8,192 rows this fills one 1 MiB panel. It exercises stage one only.
