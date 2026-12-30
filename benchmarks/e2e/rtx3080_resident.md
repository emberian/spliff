# Resident composite folds on the RTX 3080

At 65,536 SHA-256 rows, CPU + CUDA matched CUDA on B4 and took 2.8% less time on PM60 by median. All 16 runs kept the trace on the device. The composite previously materialized 168,820,736 bytes of witness words on the host. Both engines now report zero for this input. That counter excludes other host allocations and transfers.

| Standalone scheme | Engine | Prove ms | Stage 1 ms | Projection ms | Fold ms |
|---|---|---:|---:|---:|---:|
| B4 | CUDA | 2,874.4 | 1,311.6 | 110.3 | 30.8 |
| B4 | CPU + CUDA | 2,873.2 | 1,292.9 | 109.1 | 28.7 |
| PM60 | CUDA | 9,688.4 | 4,009.1 | 98.9 | 228.7 |
| PM60 | CPU + CUDA | 9,418.5 | 3,994.8 | 98.5 | 224.5 |

Each cell is the median of four fresh processes per configuration. We alternated which engine ran first. The composite won two of four B4 pairs and three of four PM60 pairs. The 1.2 ms B4 difference is smaller than the run-to-run variation. [All samples](rtx3080_resident.csv) include proof digests, memory samples and separate one-core verification. The verifier accepted each receipt without replay and rejected 25 single-bit mutations and a changed statement for each one.

## What changed

A single device handles the standalone trace, images, projection and fold. The CPU can expand the public PCS key and frequency tables concurrently. If a device declines a shape, the scheduler tries the next shared worker. The range lookup gets a separate session, so it can use a different accelerator. The replay scheduler still distributes independent panels.

The baseline rows are one pass on `15074ab`. PM60 took 9,379.8 ms with CUDA and 25,850.5 ms with the old composite. B4 used a 134,217,728-digit host lookup on both engines. The paired build included the compact 67,108,864-digit layout and GPU contractions subsequently landed in `61251e7`. Every paired B4 run used the GPU range tree. The B4 change from baseline combines those improvements with resident dispatch. The projection time isolates the most visible effect of residency, falling from 3,037.9 ms to 109.1 ms in the composite.

The paired build used the same base with the field inlining from `cf85c65`, CPU dispatch and composite session code from `16af1de`, and the compact CUDA changes above. It predates the final range-buffer clearing change and the host SIMD and verifier key evaluation changes. Historical verification times in the CSV use the earlier key evaluation. The hardware, affinity, profile, timing boundary and device sampling follow the [original Windows run](rtx3080_v03.md). The table covers one SHA-256 workload. Other devices and table shapes may have different costs.

## CPU proving

With eight physical cores on the Core i7-10700KF, automatic dispatch selected B4 (column tag 5) and took 13,484.2 ms. Explicit PM60 (tag 3) took 23,251.3 ms. Both serialized receipts passed standalone verification. That is a 1.72× improvement overall and 3.27× through the W0 commitment (4,764.1 versus 15,581.1 ms). The B4 host range proof took 7,390.7 ms. These are single samples with the compact lookup and SIMD host kernels. Automatic dispatch includes constructing its verifier key. The explicit API takes a prepared key.

The CPU driver accepts `b4_standalone.exe auto output-directory sha256 65536`. Use `pm60` in place of `auto` to select the older path. On Windows the CPU driver's Linux-only peak memory column prints `NaN`.

## Reproduction

Use the release and PTX build commands from the [Windows run](rtx3080_v03.md#reproduction) with a revision containing the resident and compact lookup changes. Run the following twice, keeping all samples. The `--resident` flag checks zero host witness bytes and device execution of the B4 lookup for these unlinked inputs.

```bat
set cases=sha256-65536-b4-cuda sha256-65536-b4-cpu+cuda sha256-65536-pm60-cuda sha256-65536-pm60-cpu+cuda
node benchmarks\e2e\rtx3080_v03.mjs --resident %cases%
node benchmarks\e2e\rtx3080_v03.mjs --resident --reverse %cases%
```

## Folded Wasm verification

The [comparison script](wasm_compare.mjs) runs multiple modules in one Node process against the same serialized relation, statement and proof. It prepares each key once, checks the proof, rejects a changed statement and a proof mutation, then alternates the order for three warmups and eleven measured verifications. The input was the baseline B4 CUDA receipt in the first row of the CSV, 338,304 bytes. The comparison uses the original lookup layout throughout.

Pinned to one i7-10700KF logical processor with Node 25.2.1, the median was 642.136 ms before the changes, 609.369 ms with the field changes alone and 282.553 ms with the shared key weights (2.27× overall). All three used the same SIMD128 release flags.

On Apple silicon with single-threaded Node 26.13.0, the median fell from 442.355 to 213.868 ms (2.07×). The raw release build grew from 374,150 to 398,723 bytes. The size-optimized build from [the verifier benchmark](../../scripts/bench_wasm_verify.mjs) measured 277,782 bytes and 217.893 ms. All three modules had zero imports. In the unstripped release build, the SREL headroom check calls a linked `__multi3` helper internally. The field multiply has no such calls.

The combined verifier at `0a820c9` also accepted a compact lookup proof from CPU + CUDA and rejected a changed bit. Its SIMD128 build took 8.04 seconds and had zero imports.

The field changes let LLVM inline arithmetic and use two small products for the first reduction. The larger saving came from factoring the row equality polynomial. Each panel and key polynomial now reuses the chunk weights, including the sign when a product crosses the end of the 256-coefficient polynomial.

For a like-for-like comparison, build on `15074ab`, then on that same base with the two source files changed by `cf85c65`. Keep the modules under separate names. Use a single-table fixture produced on the same base. Later compact B4 proofs require the matching layout in both verifiers.

```sh
RUSTFLAGS="-C target-feature=+simd128" cargo build --locked --release \
  --target wasm32-unknown-unknown -p spliff-verify --example wasm_verify
node --single-threaded benchmarks/e2e/wasm_compare.mjs fixture before.wasm after.wasm
```
