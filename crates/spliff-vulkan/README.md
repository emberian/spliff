# Vulkan prover

See [RX 6750 XT measurements](RX6750XT.md) for the driver comparison,
per-dispatch timings, transfer rates and pipeline resource counts.

Build with `glslc` or `glslangValidator` on PATH. `GLSLC` and
`GLSLANG_VALIDATOR` override those paths. Shader modules are generated in
Cargo's OUT_DIR. Without a usable compiler, the crate still builds and
`VulkanRdnaEngine::try_new()` reports that shaders are unavailable.
`SPLIFF_DISABLE_VULKAN=1` forces this configuration. The loader is opened
at runtime by ash. The compiler must support SPIR-V 1.6 and the packed
integer dot extension. With glslang 14.3 the fold shader failed to
compile. The Vulkan SDK's glslang 16.6 supports the complete shader set.

## Device selection

`VulkanRdnaEngine::available_devices()?` returns compatible hardware GPUs,
discrete first, with duplicate device UUIDs removed. `try_new()` opens
index zero. The indices refer to the current loader configuration. To
enroll multiple GPUs in a `CompositeEngine`, open a separate worker per
index. Each owns its queue and two 192 MiB arenas.

```rust
use spliff_vulkan::VulkanRdnaEngine;

let mut engine = spliff_cpu::composite::CompositeEngine::new(0);
for adapter in VulkanRdnaEngine::available_devices()? {
    let worker = VulkanRdnaEngine::with_device_index(adapter.index)?;
    engine.add(worker, std::time::Duration::from_millis(3));
}
```

The device needs Vulkan 1.3, maintenance4, full compute subgroups with
size control, shuffle and vote, integer dot products, timestamps, 16 KiB of
workgroup storage, and cached coherent host-visible staging memory.
The pipeline layout binds the arena, an auxiliary buffer for the trace,
split key or working rows, and a third buffer for the resident digits
during the range proof. PM60, PCS stripes, resident digits and the B4
quotient contraction also need shaderInt64.
Devices without it can still render traces and compute B4 column images.
The pipelines request full wave32. Gram can use the native subgroup
size when a workgroup cannot run eight waves of 32.
CPU devices such as llvmpipe are excluded.

## Standalone proving

`resident_b4_fold` and `resident_fold` retain row-major packed W across
the image, TensorBin1 and fold challenges. The host supplies public words
and private hint planes. Only the selected link words, column images,
Y, the u64 Gram triangle and signed Z rows cross back to the prover.
The trace pass includes active-bit complements for every panel of a
partial table. The separate `packed_b4` entry accepts host-packed u64
columns and reads the same stacked key without expanding bits to bytes.

The resident path accepts power-of-two K from 32 to 1024 within the
panel and storage limits. Explicit one-hot chunks, Shout, Twist and
Hotwire regions retain the host's selector and address checks. These
layouts use the shared fallback. The Vulkan engine can gather selected
words for ordinary wire links.

TensorBin1 projects 768 rows over three signed factors. The host splits
the virtual coordinate at the outer axis so all 38 address bits survive.
Replay uses 256 independent mask rows. Both projections count bits in
the support after XOR with the negative mask and subtract its population.

The resident fold computes 18 signed responses. Each unsigned packed
dot uses weights biased by 128, corrected once per selected bit. The
device rejects i16 overflow. B4 stores one Z plane per challenge. PM60
uses one through K = 128 and two balanced radix-181 planes above it.
The host checks the wider response range before encoding.

A full-width PCS batch takes up to 64 blocks. The device transforms 16
blocks at a time so the spectrum occupies at most 32 MiB. When memory
permits, PM60 retains signed C and Z digits for the delayed W0 contraction.
Structural B4 reuses the bottom C, Y/G and Z stripes in W0, including
the Gram pads. The host supplies the remaining tree levels, low digits
and fresh pads. The device fills alignment gaps, checks the narrow range
and returns two bits per ring for validity and zero skipping.

For narrow B4, the digit handle evaluates the Gram and linear sumchecks
and the B4 adjoint. Gram folds rows within each panel before folding the
panels. Linear folds six coefficient variables, then combines the matrix
and tensor weights in logical ring order. Both send the evaluations at
0 and 2 to the host transcript each round. Unsupported layouts decline
before the first challenge. The prover controls which layouts reach the
handle and currently routes multi-table sumchecks to the host.

One wave transforms a 64-coefficient ring into 128 frequencies using
register shuffles. Each 128-bit accumulator holds 256 canonical products.
In structural mode, `resident_digits` uploads checked i16 coefficients
and packs each coefficient's eight radix-four digits into a 16-bit
code on the GPU. The same buffers feed commitments, range proofs, block partials
and the negacyclic fold. Logical blocks have 1,024 to 8,192 digit rings.
Complete blocks of logical zeros share an image and a partial. The last
short block has literal zero padding. The fold uses every block's own
quinary challenge and checks the signed i16 response bound.

The range pass builds 65,536 weighted bins on the GPU. Two 256-entry
histograms let the host apply the masks and bind the first two variables.
The third grid uses the full bins. The next six grids share the low
weights across rings. Each shard represents all logical zero rings
with one slot and all absent rings with another. Once the six coefficient
variables are bound, the GPU restores the original order for the ring
rounds. Each grid returns six E4 evaluations per shard. The host combines
the final rows across shards and owns all transcript challenges.

A shard holds up to 1,048,576 logical rings. Smaller storage limits
reduce the shard size. If the range workspace cannot be reserved before
the prefix, the prover can recover the signed bytes for host evaluation.
The separate `radix4_tail` path still accepts host-expanded digits.

For B4, the quotient pass splits the public key in the arena immediately
after computing the images. It retains both spectra until the prover
supplies the signed Z rows. Each batch fits complete panel groups, the
roots and both output contractions into the 192 MiB arena. The device
also limits the batch to the space available for transformed Z alongside
the retained key. The final group may contain fewer live panels. The
host still checks inverse transforms, CRT, exact division and digit ranges.

The default `ZkStructuralZeroSkip` mode permits witness-dependent timing.
The spectrum pass marks empty rings on each tile so the dot products
can skip them even when reusing scratch space. A wave can skip a zero
transpose tile and individual lanes can skip zero fold words.
`ZkConstantTime` disables these shortcuts and uses the host fallback for
the resident digit passes.

Run standalone application proofs and check 25 mutations per receipt
with the same verifier used by the CLI. The timer covers proving only.

```sh
SPLIFF_FOLDED_TIMINGS=1 cargo run --release -p spliff-vulkan --features spliff-apps \
  --example standalone -- b4/sha256 65536 b4/blake3 65536 b4/simon128 65536 b4/keccak 65536
```

The example checks `verify_hiding` and the requested column count.
An unprefixed hash selects the automatic route. The timings log reports
`resident=true` and `host_w_bytes=0` for these unlinked hashes.

## Panel execution

The exact weighted SHA-256 and BLAKE3 descriptors and the compact
Keccak-f[1600] permutation select word-oriented writers. One wave owns
a Keccak state and shuffles pairs of bits 32 positions apart. The
linked Keccak round schedule still uses the generic writer.
A single input transpose makes the supplied public and private
words available to each column. The writers emit packed W directly,
including scratch zeros and carry digits. The shared-column API can
return W immediately. Panel reduction transposes W back to planes for
projection and folding. The trace timestamp ends after W generation for
these writers.

Other descriptors use 4,096-wire LDS windows. The planner preserves
read-after-write, write-after-read and write-after-write dependencies,
including two-output adders. Gate metadata and external inputs stream
from the arena. Operand evaluation stays in LDS between window imports
and exports. The generic trace timestamp ends after plane generation.
A batch has a 16 MiB plane budget and a separate 16 MiB packed W ring.
With no virtual rows, Gram reads W directly.

One wave transforms a degree-256 ring of one column for both primes.
Two register shuffles per register cover the first three binary stages.
The next five stages exchange butterfly partners. Public lists of
intersecting one-hot chunks supply monomials with register-selected
powers. Fully covered rings bypass the dense NTT. Bin1 uses the same
selectors. The second kernel splits each 16-column tile into four
workgroups. Each Shoup key vector feeds four products and each evaluation feeds two
ranks. Both paths limit the NTT evaluation stripe to 64 MiB. Cache
residency depends on the GPU and concurrent traffic.

Each batch takes two submissions. The first records the trace, signed
cone projection, Gram, Bin1, B4 and panel digest dispatches. Only the
column images, planes and compact BLAKE3 subtree outputs survive until
the fold. The host finishes the panel XOFs and chains their roots in
order. The second submission folds every panel in the batch and returns
the accumulated result at the end of a table or composite range. A
fence covers each batch submission. The final Z copy has four bytes per
packed wire. The traffic gate models compact inputs and one write and
read of packed W. Intermediate NTT, key and projection traffic are
excluded. Physical DRAM traffic depends on cache residency.

## Reproduction

Run the hardware checks from the workspace root with the emitted
`.srel` files present, or set `SPLIFF_SREL_DIR` to their directory.

```sh
cargo test --release -p spliff-vulkan --features spliff-apps --lib tests:: -- \
  --include-ignored --test-threads=1 --nocapture
```

These tests compare packed wires, folds and panel digests to the CPU,
force descriptor fallback, and check the shared commitment API. The
standalone cases cover partial panels, signed digits, PCS stripe reuse
and a verified PM60 receipt. For the application
schedules, the panel example includes input fill, transfers and host reduction.

```sh
SPLIFF_COMPARE_CPU=1 cargo run --release -p spliff-vulkan --features spliff-apps --example hash_panels -- 65536
```

For pipeline resource counts on RADV, set `RADV_DEBUG=shaderstats` and
`MESA_SHADER_CACHE_DISABLE=true` when running a hardware check. Inspect
register spills, scratch bytes and subgroups per SIMD together. The
generic window uses 16 KiB of LDS and the three Gram tiles use 6 KiB.

Set `SPLIFF_VULKAN_TIMINGS=1` to collect per-kernel and transfer counts,
GPU milliseconds, bytes, submissions and untimed operations. Each command
buffer has space for 2,048 timestamp pairs. The profiler reads them after
the normal fence and adds barriers for attribution. Unset the variable
when measuring throughput. The ignored `panel_bin1_768` test measures
the whole pipeline with 768 independent masks for comparison with
TensorBin1. It does not issue a receipt. The `arena_bandwidth` test
measures the two PCIe directions, a device copy and a mapped CPU read.
