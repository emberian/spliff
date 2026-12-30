# Vulkan prover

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
size control and shuffle, integer dot products, timestamps, 16 KiB of
workgroup storage, and cached coherent host-visible staging memory.
Each compute pipeline layout has six storage buffer bindings. PM60,
the PCS stripes and the range kernels also need shaderInt64. Devices
without it can still render traces and execute the B4 kernels.
The transpose, NTT and PCS pipelines request full wave32. A default
subgroup size of 64 is fine if the driver can honor this request.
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

A full-width PCS batch takes up to 64 blocks. The device transforms 16
blocks at a time so the spectrum occupies at most 32 MiB. It retains
signed C and Z digits when memory permits. The trace releases its queue
before range lookup. The delayed W0 contraction reuses the digits after
the coefficient challenges arrive.

The range tree keeps its inputs as signed shorts and stores internal
fractions in four banks. It reuses the space of consumed layers for
interpolation. A tree of N leaves needs 66N bytes plus the histogram,
in addition to the arenas and any retained digits. Insufficient storage
selects the host implementation before submission. The host draws all
challenges and finishes each layer at 512 pairs.

Run standalone application proofs and check 25 mutations per receipt
with the same verifier used by the CLI. The timer covers proving only.

```sh
SPLIFF_FOLDED_TIMINGS=1 cargo run --release -p spliff-vulkan --features spliff-apps \
  --example standalone -- sha256 16384 sha256 65536 blake3 65536
```

The timings log reports `resident=true`, `host_w_bytes=0` for these
unlinked hashes, and `range_device=true` when lookup fits on the GPU.

## Panel execution

The exact weighted SHA-256 and BLAKE3 descriptors select word-oriented
writers. A single input transpose makes the supplied public and private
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
selectors. The second kernel multiplies two ranks across 16 columns.
Each Shoup key vector feeds 16 products and each evaluation feeds two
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
standalone cases cover partial panels, signed digits, PCS stripe reuse,
range-layer interpolation and a verified PM60 receipt. For the application
schedules, the panel example includes input fill, transfers and host reduction.

```sh
SPLIFF_COMPARE_CPU=1 cargo run --release -p spliff-vulkan --features spliff-apps --example hash_panels -- 65536
```

## Development measurements

A release run on an RX 6750 XT with RADV and six Rayon threads took
295.5 ms for Stage 1 of the emitted SHA-256 table at 65,536 rows,
including 1.8 ms of GPU trace time. The one-minute host load was 0.83.
This is a single run with deterministic test inputs and excludes proof
closure. At three rows per column, the 171 panels contain 21,846
columns and 1,366 tiles. With 241 rings and 16 bytes per Shoup key
vector, the logical key reads fall from 172.52 GB to 10.79 GB. This
counts key operands only. The intermediate evaluations also cost
10.79 GB of writes and four reads per evaluation.

RADV reported these allocations for the release pipelines. The listed
kernels had zero register spills and zero scratch bytes on both GPUs.

| Kernel | RX 6750 XT VGPRs | Radeon 890M VGPRs | LDS bytes |
|---|---:|---:|---:|
| SHA-256 writer | 64 | 64 | 0 |
| BLAKE3 writer | 64 | 64 | 0 |
| Generic windows | 48 | 48 | 16,384 |
| Panel NTT | 64 | 64 | 0 |
| Two-rank GEMM | 128 | 96 | 0 |
