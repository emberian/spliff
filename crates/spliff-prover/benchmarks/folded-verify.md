# Warm standalone folded verification on M2 Max

The runs below used earlier transcript versions. See the [current layout
measurements](pcs-layout.md) for B4 v4 and PM60 v6 receipt sizes and
verification results. The M2 Max timing comparisons use the same machine
within each pair.

The 65,536-row SHA-256 B4 replay used **112.843 ms of thread CPU time**, down from 165.524 ms. The bridge improved 2.91×, ports and linear form together improved 3.97×, and prefix contractions improved 1.47×. **None of the requested SHA-256 B4 latency targets were met.** Native wall time increased on this heavily loaded host.

## Earlier B4 v3 and PM60 v5 receipts

The shared B4 v3 and PM60 v5 builds ended at 21,016 digit rings in **165 leaf columns** after 13 recursive reductions. The SHA-256 statements and relations matched the earlier fixtures byte for byte. The proof format changed, so these are separate measurements. Neither layout reached a one-column leaf.

| SHA-256 | Proof bytes | Native CPU ms | Native wall ms | Wasm CPU ms | Wasm wall ms |
|---|---:|---:|---:|---:|---:|
| B4, 65,536 rows | 1,405,079 | 74.925 | 279.636 | 276.311 | 664.939 |
| PM60, 8,192 rows | 1,401,993 | 68.976 | 165.924 | 213.209 | 448.148 |

Both builds timed `verify_hiding` with terminal profile 2. Native verification rejected 25 distributed bit flips per receipt. A temporary Wasm driver called `verify_hiding` directly. The standard zero-import `verify_receipt` export also accepted both receipts and rejected last-byte flips. Its CPU medians were 279.156 and 209.368 ms, respectively.

Both native and Wasm accepted the two receipts when alternating column families and row counts on one key. Native also checked `verify_single_table` and rejected changed statements. Wasm rejected mutations at the start and end of both the statement and proof, then accepted the restored bytes.

The native stage profiler on this build records **wall milliseconds** from the median wall sample. In both runs the prefix timer covered much more wall time than the leaf. The timer overlaps the W₀ key and PCS layers.

| Native stage | SHA-256 B4 | SHA-256 PM60 |
|---|---:|---:|
| Decode and digests | 3.851 | 0.339 |
| Layout and schedule | 0.039 | 0.028 |
| Ports | 16.627 | 0.689 |
| Linear form | 6.003 | 0.489 |
| Bridge | 13.023 | 0.019 |
| W₀ key | 3.361 | 3.549 |
| PCS layers | 231.232 | 157.164 |
| ↳ Leaf | 2.600 | 5.046 |
| All key prefix contractions | 220.568 | 121.875 |

The release driver used six proving threads and one verifying thread. It linked the shared prover and verifier against a temporary copy of the app sources that omitted the unrelated Qwen4 module while its files were being added. The hash input generator was unchanged.

## Same-receipt comparison

Each cell shows before → after in milliseconds. CPU times measure the calling thread. Wall times include descheduling. The one-minute load average exceeded 300 on this 12-core machine during testing, so these wall times have substantial scheduling noise.

| Metric | SHA-256 B4, 65,536 rows | SHA-256 PM60, 8,192 rows | Keccak PM60, 2,048 rows |
|---|---:|---:|---:|
| Decode and digests | 4.943 → 3.850 | 3.243 → 2.314 | 2.721 → 2.605 |
| Layout and schedule | 0.266 → 0.024 | 0.353 → 0.023 | 1.409 → 0.025 |
| Link setup | 0.186 → 0.141 | 0.209 → 0.140 | 0.155 → 0.152 |
| Gram challenges | 1.537 → 1.004 | 1.100 → 0.823 | 0.873 → 0.889 |
| Ports | 10.746 → 2.791 | 2.226 → 0.838 | 1.227 → 0.736 |
| Linear form | 6.079 → 1.442 | 3.866 → 0.593 | 15.661 → 3.845 |
| Ports + linear form | 16.825 → 4.233 | 6.092 → 1.431 | 16.888 → 4.581 |
| Bridge | 26.324 → 9.032 | 0.029 → 0.024 | 0.070 → 0.074 |
| Tensor and link checks | 2.366 → 1.997 | 1.926 → 1.642 | 1.817 → 1.894 |
| W₀ key | 7.689 → 5.425 | 6.726 → 3.950 | 6.862 → 4.330 |
| PCS layers | 103.025 → 85.021 | 99.605 → 81.246 | 97.586 → 88.724 |
| ↳ Range | 1.075 → 0.857 | 0.989 → 0.827 | 0.938 → 0.901 |
| ↳ Challenges, roots and linear checks | 26.802 → 23.924 | 23.156 → 21.503 | 23.905 → 23.047 |
| ↳ Batched evaluation | 47.820 → 32.062 | 48.575 → 32.605 | 42.956 → 34.330 |
| ↳ Leaf | 27.323 → 28.174 | 26.882 → 26.307 | 29.770 → 30.442 |
| All key prefix contractions | 52.499 → 35.780 | 53.175 → 34.875 | 47.972 → 36.867 |
| Terminal setup | 0.267 → 0.233 | 0.229 → 0.209 | 0.231 → 0.228 |
| Terminal verification | 1.534 → 1.877 | 1.506 → 1.433 | 1.582 → 1.504 |
| **Warm native CPU** | 165.524 → 112.843 | 121.422 → 93.238 | 131.089 → 105.009 |
| **Warm native wall** | 1135.799 → 1265.047 | 1098.468 → 805.559 | 947.609 → 579.393 |
| **Warm Wasm CPU** | 414.954 → 374.927 | 283.973 → 269.533 | 326.419 → 278.616 |
| **Warm Wasm wall** | 2966.169 → 2751.447 | 2409.256 → 2236.832 | 1819.171 → 1743.087 |

All stage rows use native thread CPU time. Prefix contractions overlap W₀ and PCS layers. The four indented rows are part of PCS layers. Ports + linear form is a subtotal. The bridge for columns 3 is the PM60 path.

| Fixture | Column tag | Wires | Statement bytes | Proof bytes |
|---|---:|---:|---:|---:|
| SHA-256 B4 | 5 | 20,465 | 2,097,189 | 13,414,039 |
| SHA-256 PM60 | 3 | 20,465 | 262,181 | 13,410,954 |
| Keccak PM60 | 3 | 102,724 | 409,637 | 13,410,945 |

## What the timers measure

- The SHA-256 B4 bridge still reads 2,560 key columns of 6,144 split digits each, or 30 MiB. The verifier reuses the inverse transform and the split layout. It applies fresh challenge factors to all 15,728,640 digits for every receipt. A block of four columns shares one factor load.
- SHA-256 exposes 32 bytes per row plus a 37-byte statement trailer. Each verification constructs fresh challenge-dependent byte tables. The row loop adds 16 canonical field residues at a time. The verifier caches the relation's sparse equations and layout, and checks the statement each time.
- The optimized native build includes the concurrent NEON kernel in `spliff-core`. The prefix speedup includes both the kernel change and merging overlapping prefix weights. In a separate 12 × 2,048 row-kernel trial the scalar path took 5.542 ms and NEON took 4.198 ms. The full verifier uses the shared lazy reduction kernel on native and Wasm.

## Measurement procedure

The comparison inputs came from [folded_profile](../examples/folded_profile.rs) with terminal profile 2 and eight proving threads. The comparison held the original B4 v2 and PM60 v4 transcripts and PCS leaf schedule fixed in isolated builds. Each pair used identical relation, statement and proof bytes. Concurrent changes to the leaf format would otherwise have made the receipts incompatible.

- Apple M2 Max, Rust 1.98.0-nightly (91fe22da8), release optimization, thin LTO and one codegen unit. Native runs used `RAYON_NUM_THREADS=1` and two warmups followed by nine samples of `vk.verify_hiding`. The stage values come from the median CPU sample, using `clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID)` in the temporary profiler. Wall time is the independent median. The native baseline was replayed immediately before the optimized run. Flips at the start, middle and end of each proof were rejected.
- Node v26.13.0, `wasm32-unknown-unknown`, SIMD128, no default features, zero module imports. The driver alternated the two builds, using two warmups and seven timed calls to `verify_receipt` per build. CPU time uses `process.threadCpuUsage()`. Wall time uses `performance.now()`. Both modules rejected a last-byte flip. Timings exclude initialization and copying.
