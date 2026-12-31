# Standalone proofs on the RX 6750 XT

The [45 samples](rx6750xt_standalone.csv) cover 15 workloads, three fresh
processes each, at commit `8883270` on 2026-12-31. Every process proved,
verified its own receipt and reported its peak resident memory. The four
workloads run by `linked_folds` also rejected 25 single-bit mutations each.

| Workload | Median prove, ms | Receipt, bytes | Peak host memory, MiB |
| --- | ---: | ---: | ---: |
| 65,536 SHA-256 compressions | 2,001.7 | 359,461 | 669 |
| 65,536 BLAKE3 hashes | 1,732.3 | 359,378 | 648 |
| 65,536 SIMON-128 encryptions | 1,470.8 | 359,235 | 621 |
| 65,536 Keccak-f[1600] permutations | 6,873.9 | 364,857 | 1,302 |
| 256 ML-DSA-44 signatures | 2,539.8 | 526,600 | 923 |
| 1,408 leanXMSS signatures over BLAKE3 | 7,816.4 | 413,800 | 1,397 |
| 64 SLH-DSA-SHA2-128s signatures | 8,404.0 | 451,970 | 1,452 |
| 256 Ed25519 signatures | 3,948.3 | 405,267 | 1,167 |
| 8 secp256k1 ECDSA signatures | 1,076.3 | 421,932 | 530 |
| 1 WebAuthn P-256 assertion | 807.2 | 400,514 | 502 |
| BLS12-381 quorum certificate | 1,821.7 | 408,369 | 734 |
| RV64IM rollup, 1,024 blocks | 904.2 | 368,081 | 568 |
| RV64IM SHA-256 chain, 1,173 iterations | 773.8 | 357,348 | 488 |
| RV64IM SHA-3 chain, 256 iterations | 740.3 | 356,976 | 572 |
| RV64IM BTreeMap, 512 insertions | 2,243.4 | 1,465,546 | 1,299 |

The rollup retires 15,138,816 instructions, so its median is 16.7 million
instructions per second. It is the block-compiled guest described in the
[applications guide](../../crates/spliff-apps/README.md#inputs-and-scope).
The same guide states what each hash row and each signature row proves.

## Conditions

The host has a Core i9-12900 and a Radeon RX 6750 XT with 12 GB, driven by
the AMD open-source Vulkan driver 2025.Q2.1 on Linux 6.11 with rustc
1.100.0-nightly. Proving used six Rayon workers on the performance cores,
`ZeroAbortZk` and structural zero skipping. The one-minute load before each
sample is in `load1`. It ranged from 0.84 to 3.35 and includes the preceding
samples. No other job held the GPU.

`prove_ms` is the prover's own timer. It includes serialization and excludes
input construction, key preparation and verification. `verify_ms` is one
call on the proving host with the proving thread budget. The four drivers
that print JSON omit it. For one-core verification use the
[direct profiles](../../paper/bench/verification.csv). Peak memory is the
process high-water mark from `/usr/bin/time`, which excludes device memory.
Fresh masks change the receipt length by a few bytes between runs.

## Reproduction

Place `leanxmss-blake3.batch` and `slh-dsa-64.batch`, whose digests are in
the [benchmark README](README.md#proving-commands), in a directory and name
it in `BATCH_DIR`. The `command` column gives the arguments for each row.

```sh
cargo build --locked --release -p spliff-cli --bin spliff --example linked_folds
export RAYON_NUM_THREADS=6 BATCH_DIR=batch
/usr/bin/time -f 'peak_rss_kib=%M' target/release/spliff hashes sha256 --rows 65536 --engine vulkan
/usr/bin/time -f 'peak_rss_kib=%M' target/release/examples/linked_folds state_rollup 1024 vulkan auto
```
