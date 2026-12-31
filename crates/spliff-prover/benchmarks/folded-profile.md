# Folded proving and standalone verification on 2026-12-30

The two slowest stages on the 65,536-row B4 SHA-256 baseline were the remaining E4 rounds and the third digit round. Together they took 79.2% of wall time on burst-1. The optimized eight-thread prover ran 5.71× faster there and 8.15× faster on i9-12900. Peak RSS on burst-1 fell from 14,330,204 to 2,904,752 KiB. Native single-core verification remained above the 1.5–3 ms goal.

[All 25 paired measurements and stage timings](folded-profile.csv) include exact proof bytes, peak process RSS in KiB, W₀ counts, and one-minute load averages. These are shared hosts. Compare within a row. The large differences between single runs include contention and frequency variation.

Across the 25 pairs, proving time and peak RSS fell in every pair. The observed prover speedups ranged from 3.97× to 9.58×. The warm native median fell in 24 pairs and the Wasm median fell in 14. Proof lengths differed by at most 62 bytes within a pair.

## Workloads

* The benchmark used the default structural zero skip mode, the hiding radix-four PCS, and the existing 768-row projection. B4 used columns 5 and K = 1,024. PM60 used columns 3 and K = 128, with one Z plane. The linked wide job used columns 3 and K = 1,024.
* The 65,536-cycle RV64IM job ran the SHA-256 guest with 42 tables and 1,176 E4 link pads. ML-DSA-44 used 64 signatures, 65,536 coefficient rows and eight tables on the measured application revision. It used 5,009 E4 link pads for PM60 and 5,905 for wide. The wide path requires links. These jobs used ZeroAbortZk.
* Three requested 65,536-row combinations cannot produce a single receipt on this schedule. The PM60 SHA-256 and Keccak layouts need 11,647,800 and 46,556,344 logical W₀ rings respectively. [Shape::new](../../spliff-verify/src/pcs/layers.rs) allows 8,192 × 2,048 digit rings, or 2,097,152 logical rings **including pads**. This matches [MAX_BLOCKS_FAST](../../../lean/Spliff/FastHidingPcs.lean). The compact Keccak table has 103,047 wires and exceeds the [B4 limit](../../spliff-verify/src/b4_folded.rs) of 32,768. Both versions rejected each layout for all three profiles and both thread counts on burst-1. There are no proof sizes or verification timings for these 36 attempts.
* The supplementary PM60 hash rows use the largest tested power-of-two sizes that fit, 8,192 SHA-256 and 2,048 Keccak. Each has 1,467,576 logical W₀ rings. No extrapolation or aggregation of smaller proofs is used.

## Before → after

Each cell shows baseline → optimized. One value means the two values round to the same number. Proof lengths vary slightly with fresh randomness.

| Workload | Profile | Host | Threads | Prove ms | Native ms | Wasm ms | Peak RSS MiB | Proof KiB |
|---|---|---|---:|---:|---:|---:|---:|---:|
| SHA-256 65,536 B4 | CompactZk | i9-12900 | 1 | 1,100,924 → 231,644 | 119.5 → 89.5 | 351.7 → 399.8 | 13,920 → 2,769 | 13,098.52 → 13,098.49 |
| SHA-256 65,536 B4 | CompactZk | i9-12900 | 8 | 113,089 → 19,054 | 73.5 → 63.6 | 234.1 → 250.6 | 13,973 → 2,822 | 13,098.53 → 13,098.51 |
| SHA-256 65,536 B4 | StatisticalLhlZk | burst-1 | 1 | 561,311 → 141,428 | 110.4 → 92.2 | 269.4 → 287.6 | 13,921 → 2,774 | 13,109.11 → 13,109.08 |
| SHA-256 65,536 B4 | StatisticalLhlZk | i9-12900 | 8 | 86,751 → 18,694 | 96.8 → 82.5 | 282.6 → 521.4 | 13,979 → 2,834 | 13,109.10 |
| SHA-256 65,536 B4 | ZeroAbortZk | burst-1 | 1 | 580,079 → 133,101 | 102.4 → 88.4 | 260.0 → 261.2 | 13,919 → 2,772 | 13,099.59 → 13,099.64 |
| SHA-256 65,536 B4 | ZeroAbortZk | burst-1 | 8 | 93,241 → 16,340 | 104.1 → 93.3 | 272.5 → 299.8 | 13,994 → 2,837 | 13,099.65 → 13,099.59 |
| SHA-256 65,536 B4 | ZeroAbortZk | i9-12900 | 8 | 127,181 → 15,597 | 89.3 → 76.3 | 282.2 → 281.6 | 13,968 → 2,820 | 13,099.62 |
| Keccak 2,048 PM60 | CompactZk | i9-12900 | 1 | 499,309 → 82,237 | 144.8 → 95.6 | 448.7 → 224.1 | 13,653 → 2,594 | 13,095.53 → 13,095.48 |
| Keccak 2,048 PM60 | CompactZk | burst-1 | 8 | 93,355 → 19,411 | 92.7 → 90.1 | 245.8 → 225.1 | 13,800 → 2,752 | 13,095.51 → 13,095.52 |
| Keccak 2,048 PM60 | StatisticalLhlZk | burst-1 | 1 | 525,876 → 92,245 | 89.4 → 82.4 | 225.7 → 221.6 | 13,657 → 2,599 | 13,106.09 → 13,106.06 |
| Keccak 2,048 PM60 | StatisticalLhlZk | burst-1 | 8 | 91,288 → 17,609 | 99.2 → 108.2 | 239.4 → 289.0 | 13,806 → 2,760 | 13,106.12 → 13,106.10 |
| Keccak 2,048 PM60 | ZeroAbortZk | burst-1 | 1 | 537,368 → 88,251 | 90.4 → 85.8 | 216.8 → 218.7 | 13,657 → 2,602 | 13,096.58 → 13,096.64 |
| Keccak 2,048 PM60 | ZeroAbortZk | burst-1 | 8 | 100,971 → 15,687 | 114.0 → 87.6 | 236.9 → 226.5 | 13,791 → 2,776 | 13,096.64 → 13,096.65 |
| ML-DSA-44 64 PM60 | ZeroAbortZk | burst-1 | 1 | 528,064 → 97,923 | 158.8 → 136.1 | 349.8 → 317.0 | 13,689 → 2,210 | 13,244.98 → 13,244.95 |
| ML-DSA-44 64 PM60 | ZeroAbortZk | i9-12900 | 8 | 113,497 → 11,852 | 127.4 → 98.5 | 290.3 → 271.4 | 13,818 → 2,329 | 13,244.96 → 13,244.95 |
| RV64IM 65,536 PM60 | ZeroAbortZk | burst-1 | 1 | 556,062 → 116,171 | 388.8 → 253.6 | 709.1 → 469.9 | 13,714 → 2,398 | 13,138.17 |
| RV64IM 65,536 PM60 | ZeroAbortZk | i9-12900 | 8 | 79,617 → 13,087 | 313.7 → 174.2 | 595.2 → 382.6 | 13,805 → 2,500 | 13,138.14 → 13,138.17 |
| SHA-256 8,192 PM60 | CompactZk | i9-12900 | 1 | 532,066 → 96,037 | 54.6 → 54.5 | 204.3 → 189.1 | 13,464 → 2,310 | 13,095.54 |
| SHA-256 8,192 PM60 | CompactZk | burst-1 | 8 | 82,602 → 18,609 | 76.2 → 73.3 | 188.3 → 195.9 | 13,603 → 2,442 | 13,095.52 → 13,095.51 |
| SHA-256 8,192 PM60 | StatisticalLhlZk | burst-1 | 1 | 528,419 → 86,359 | 73.9 → 67.2 | 187.0 → 184.8 | 13,464 → 2,311 | 13,106.07 → 13,106.11 |
| SHA-256 8,192 PM60 | StatisticalLhlZk | burst-1 | 8 | 106,497 → 17,334 | 72.4 → 70.2 | 205.4 → 246.1 | 13,604 → 2,484 | 13,106.08 → 13,106.09 |
| SHA-256 8,192 PM60 | ZeroAbortZk | burst-1 | 1 | 525,462 → 83,353 | 70.0 → 64.8 | 190.5 → 187.9 | 13,465 → 2,310 | 13,096.66 → 13,096.61 |
| SHA-256 8,192 PM60 | ZeroAbortZk | burst-1 | 8 | 92,006 → 15,093 | 74.4 → 70.7 | 192.4 → 193.1 | 13,601 → 2,490 | 13,096.62 → 13,096.63 |
| ML-DSA-44 64 wide | ZeroAbortZk | burst-1 | 1 | 543,204 → 135,166 | 144.5 → 123.8 | 341.4 → 310.1 | 14,191 → 3,129 | 13,270.93 |
| ML-DSA-44 64 wide | ZeroAbortZk | burst-1 | 8 | 96,884 → 19,520 | 147.5 → 129.6 | 350.6 → 315.9 | 14,208 → 3,261 | 13,270.99 → 13,270.96 |

## SHA-256 B4, 65,536 rows, ZeroAbortZk

Both provers used eight Rayon workers. Times are wall milliseconds. Indented rows are inside the preceding stage. Y and G overlap. All-digit, pad and tree totals cross multiple stages. The Libra timer is inside the range rounds. Third-round binding was materialized at the end of the baseline third round. The optimized code defers that work to the first coefficient round in the tail. Unattributed time includes layout, allocations, teardown and instrumentation. The API total is measured independently.

| Stage | burst-1 before | burst-1 after | i9-12900 before | i9-12900 after |
|---|---:|---:|---:|---:|
| Trace | 253.03 | 238.45 | 173.15 | 150.77 |
| C images and setup | 966.81 | 900.96 | 766.19 | 1,010.35 |
| Commit C | 122.97 | 113.14 | 81.77 | 105.81 |
| Link session and projection setup | 0.22 | 0.25 | 0.12 | 0.22 |
| Y and Gram projection | 1,549.97 | 1,580.17 | 1,120.40 | 1,513.10 |
| ↳ Y | 1,549.92 | 1,580.12 | 1,120.26 | 1,512.98 |
| ↳ G | 1,112.83 | 988.29 | 790.23 | 1,043.98 |
| Commit Y and G | 27.66 | 27.62 | 30.14 | 39.91 |
| Z fold | 55.70 | 59.34 | 51.82 | 63.10 |
| B4 quotients | 302.55 | 309.56 | 380.56 | 395.23 |
| Commit Z | 125.91 | 125.49 | 139.24 | 139.41 |
| Commit W₀ | 3,408.68 | 2,209.40 | 3,310.65 | 2,230.24 |
| ↳ W₀ source tree | 3,289.24 | 2,087.95 | 3,178.76 | 2,072.97 |
| ↳ W₀ census overhead | 21.70 | 20.97 | 39.00 | 41.27 |
| Gram sumcheck | 127.94 | 140.01 | 109.47 | 149.22 |
| W₀ linear sumcheck | 543.63 | 541.28 | 542.80 | 562.99 |
| Recursive layers including leaf | 85,711.03 | 10,050.40 | 120,388.91 | 9,190.92 |
| ↳ Range weights and row preparation | 3,602.96 | 179.78 | 9,422.62 | 392.74 |
| ↳ M4R accumulation | 813.74 | 802.34 | 832.65 | 360.50 |
| ↳ Prefix evaluation, rounds 1–2 | 2.02 | 1.85 | 2.82 | 2.78 |
| ↳ Third digit round | 33,886.21 | 36.99 | 32,717.75 | 23.62 |
| ↳ Remaining E4 rounds | 39,932.49 | 6,031.86 | 67,346.98 | 4,980.95 |
| ↳ Libra messages inside the rounds | 2.08 | 1.60 | 1.91 | 1.68 |
| ↳ Block partial evaluations | 3,461.73 | 352.80 | 5,874.15 | 418.37 |
| ↳ Recursive Z trees and coins | 90.72 | 60.54 | 72.17 | 63.79 |
| ↳ Recursive block folding | 451.08 | 333.23 | 311.47 | 298.39 |
| ↳ Repack | 35.87 | 31.58 | 119.61 | 117.67 |
| ↳ Subsequent source trees | 2,406.62 | 1,554.81 | 2,588.16 | 1,617.69 |
| ↳ Layer linear reductions | 750.25 | 473.55 | 796.79 | 651.58 |
| ↳ Leaf commitment including column pads | 118.04 | 53.03 | 89.69 | 81.47 |
| ↳ Leaf opening | 37.00 | 39.78 | 50.61 | 30.45 |
| Whiteout terminal and serialization | 37.63 | 36.42 | 64.83 | 29.80 |
| All digit expansions | 167.00 | 153.00 | 150.93 | 175.70 |
| All wide pad banks | 0.55 | 0.53 | 0.58 | 0.68 |
| All hidden tree tops | 23.18 | 12.70 | 21.59 | 19.49 |
| **Total prover** | 93,240.84 | 16,339.87 | 127,181.35 | 15,597.40 |

### W₀ storage and range reduction

The optimized burst-1 W₀ had 868,476 zero and 758,492 nonzero logical rings. The narrow signed encoding stores logical zero as `[-2, -2, -2, -2, -2, -2, -2, 1]`. Of 13,015,744 digit rings in the logical data, **0** were all-zero. The padded digit buffer still uses 813,491 KiB of signed bytes. The tree reads rings from that buffer on demand. Reusing the first image and partial for 2,400 complete, identical blocks retains their nonzero contribution. Short final blocks take the regular path.

A second eight-thread burst-1 run isolated W₀ digit expansion with an extra timer. Expansion took **89.74 → 87.09 ms** and the W₀ source tree took **2,952.14 → 1,784.98 ms**. Total proving time on this repeat was 86,594.8 → 14,670.5 ms. The main table and CSV retain the first comparison.

The large allocation was the dense range workspace. Three E4 values per padded coefficient require 2²¹ × 64 × 96 bytes, or 12 GiB, for the first reduction alone. For structural mode at 4,096 or more logical rings, [packed.rs](../src/range/packed.rs) stores an octet of digits as a 16-bit index, accumulates weights by index, derives the two prefix tables, and evaluates each populated pattern once in round three. It combines logical zero rows and multilinear padding separately. The six coefficient rounds keep factored weights and materialize at most half a ring of E4 values per retained row. Original positions are restored before ring variables bind. The dense path remains available for small and constant-time jobs. The common tail uses finite differences after summation.

### One-core verification

The native columns time `vk.verify_hiding`. The Wasm columns time the standalone `verify_receipt` export calling `vk.verify`. The prefix contraction timer overlaps the W₀ key and layer evaluations. Both W₀ and the recursive hiding path call `eval_prefix_batched`. Wasm has no embedded stage timers.

| Stage | burst-1 before | burst-1 after | i9-12900 before | i9-12900 after |
|---|---:|---:|---:|---:|
| Decode and digest checks | 2.49 | 2.44 | 3.60 | 3.05 |
| Layout and schedule | 0.20 | 0.22 | 0.18 | 0.17 |
| Link session and tensor setup | 0.17 | 0.18 | 0.14 | 0.13 |
| Gram challenges | 1.15 | 1.14 | 0.61 | 0.61 |
| Ports | 6.99 | 7.11 | 6.57 | 6.53 |
| Linear form | 5.20 | 5.20 | 4.63 | 4.59 |
| B4 bridge | 19.62 | 12.34 | 18.43 | 11.31 |
| Tensor and link checks | 2.14 | 2.11 | 1.75 | 1.87 |
| W₀ key | 2.61 | 2.52 | 2.23 | 2.05 |
| PCS layers | 61.06 | 57.66 | 49.02 | 44.01 |
| ↳ Range | 0.86 | 0.88 | 0.53 | 0.54 |
| ↳ Challenges, roots and linear checks | 13.77 | 13.86 | 9.88 | 10.24 |
| ↳ Batched evaluation | 22.21 | 18.49 | 19.26 | 13.94 |
| ↳ Leaf | 24.22 | 24.43 | 19.35 | 19.28 |
| All key prefix contractions | 18.05 | 19.50 | 15.87 | 14.55 |
| Terminal setup | 0.23 | 0.22 | 0.19 | 0.20 |
| Whiteout verification | 1.77 | 1.77 | 1.59 | 1.41 |
| **Warm native** | 104.07 | 93.35 | 89.32 | 76.31 |
| First native call | 236.50 | 220.08 | 199.93 | 180.38 |
| **Warm Wasm** | 272.55 | 299.80 | 282.19 | 281.55 |

The largest remaining cost for SHA-256 B4 is PCS verification. On burst-1 its leaf and batched evaluation alone took 42.92 ms. For linked receipts the biggest improvement came from avoiding a second, dry link session on a warm key. The actual masked session runs each time.

| Linked job, ZeroAbortZk | Host | Warm layout ms | Total native ms |
|---|---|---:|---:|
| RV64IM 65,536 | i9-12900 | 125.619 → 0.013 | 313.73 → 174.17 |
| ML-DSA-44 64 | i9-12900 | 15.968 → 0.012 | 127.39 → 98.48 |
| ML-DSA-44 64 wide | burst-1 | 18.048 → 0.025 | 147.47 → 129.58 |

Wasm results were mixed. The i9-12900 StatisticalLhlZk SHA-256 run rose from 282.6 to 521.4 ms. Three more paired runs of that same proof yielded 332.1 → 272.7, 234.5 → 248.5 and 329.8 → 316.9 ms. The variation precludes a general Wasm speedup claim.

B4 contracts the four limbs together on AVX2, with a scalar fallback. Public quinary coins select five multiples of each weight. Batches of 15 plus one reduced carry fit in a u64 before reduction. For linked PM60, one public layout per relation is cached by active row counts and K. Mutable relation access clears it. Every receipt still checks its statement and runs the masked link session. A separate experiment reusing NTT spectra for leaf products was slower on all three replay fixtures and was discarded.

## Method and checks

* The comparison builds used Rust 1.99.1, Cargo `--locked --release`, the same application and field sources from `ccaccca16c8ac1547cbb78b5c901d0c6a4698f1a`, and native `folded-profile` instrumentation. The live application circuits and optional device hooks changed concurrently. The benchmark measures the CPU path. Rebuilding on a newer application revision can change layout counts. No GPU timings are included.
* burst-1 is an AMD EPYC Milan VM with 48 vCPUs and Node 26.13.0. i9-12900 is an Intel i9-12900 with 24 logical CPUs and Node 20.16.0. The burst-1 SHA-256 eight-thread comparison used CPUs 16,18,…,30 for both jobs. Early burst-1 one-thread baselines for ZeroAbortZk initially shared CPU 0 for about 55 seconds before reassignment. The i9-12900 CompactZk SHA-256 B4 baseline moved to an efficiency core after about 34 seconds and its optimized run used an efficiency core throughout. Treat those one-thread speedups as indicative. The CSV records load at prover and native verifier startup. Times of day are UTC on burst-1 and US Eastern on i9-12900.
* Each prover ran once in a fresh process. Its timer starts after application input and key construction and ends on return of the serialized proof. The timed API includes trace generation and its own layout checks. Linux VmHWM is sampled before fixture writing. The digit counter includes the scan for reusable blocks in the optimized build. The optional census is included. The CSV fields `logical`, `zero`, `encoded` and `encoded_zero` exclude pads. The `repeated` counter was added with the optimization. Blank means unavailable or inapplicable.
* For a paired verifier comparison, both binaries read the **same optimized receipt** in separate one-thread processes. Native reports a cold call and the median of nine samples after two warmups, with the stages of that median sample. The CSV also records each original job's immediate standalone check under `run_*`. For receipts from eight-thread provers, the table uses the repeat after the integration tests finished. The earlier replay is in `first_verify_ms` and `first_wasm_ms`. Wasm uses SIMD128 and the median of seven after two warmups, excluding instantiation, key setup and copying. `linear_kib` is the final Wasm memory capacity. Timings include no file I/O.
* Each native check rejected flips at the start, middle and end. Wasm rejected a last-byte flip. An additional Wasm run on burst-1 rejected 25 evenly spaced bit flips apiece for SHA-256 B4, Keccak PM60 and wide ML-DSA-44. Both native builds accepted the other build's receipts.
* Dense and packed transcripts matched in differential tests with padding and gaps. Release tests covered hiding, standalone PM60/B4, the signed codec, repeated blocks, SIMD, quinary batching and layout invalidation. The B4 dispatch test compares the public schedule, checks fresh stage digests and sumcheck messages, and verifies both independently blinded proofs.
* The Mac checks for both crates' tests, the profiler example and the no-default-features Wasm verifier with and without the standalone ABI passed with sccache. The wire format, profile tags, masking schedule and Lean sources were left unchanged by this pass. These are implementation checks. No new Lean equivalence theorem was proved.

## Reproduce one fixture

Run from the workspace root. The examples write a relation, statement and proof under the chosen directory. Use an unused directory for each run. The profiler uses process-global timers and logs witness-dependent counts in structural mode. Use only benchmark inputs.

```sh
cargo build --locked --release -p spliff-prover --features folded-profile --example folded_profile
bench=target/release/examples/folded_profile
RAYON_NUM_THREADS=8 SPLIFF_FOLDED_TIMINGS=1 "$bench" sha256 65536 b4 2 /tmp/folded-fixture
RAYON_NUM_THREADS=1 "$bench" verify /tmp/folded-fixture
RUSTFLAGS="-C target-feature=+simd128" cargo rustc --locked --release --no-default-features -p spliff-verify --features wasm --target wasm32-unknown-unknown --lib --crate-type=cdylib
node crates/spliff-prover/examples/folded_profile.mjs target/wasm32-unknown-unknown/release/spliff_verify.wasm /tmp/folded-fixture
```

The modes are `b4`, `pm60` and `wide`. Tags 1, 2 and 3 select CompactZk, ZeroAbortZk and StatisticalLhlZk. Use `layout` in place of a tag for a dry layout check. The other workloads accept `keccak 2048 pm60`, `rv64im 65536 pm60`, `ml-dsa-44 64 pm60` and `ml-dsa-44 64 wide`.
