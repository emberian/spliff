# General RV64IM guests on the RX 6750 XT

The [24 samples](rx6750xt_rv64im.csv) cover seven guests of the general
retirement relation and the block-compiled rollup, three fresh proving
processes each, at commit `34cf267` on 2026-12-31. That commit differs from
`8883270`, the source of the [standalone samples](rx6750xt_standalone.md),
only in the workspace version. Every receipt verified in three further
one-core processes and rejected 25 single-bit mutations, 600 in total.

| Guest | Instructions | K | Active bits | Padded bits | Median prove, ms | MHz | Receipt, bytes | One-core verify, ms | Peak host memory, MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fibonacci loop circuit | 65,536 | 32 | 15.13 | 16.59 | 458.8 | 0.143 | 344,334 | 31.46 | 408 |
| SHA-256 | 65,536 | 32 | 26.84 | 32.45 | 624.4 | 0.105 | 418,350 | 51.14 | 435 |
| ChaCha20 | 65,536 | 32 | 34.33 | 47.28 | 655.7 | 0.100 | 467,305 | 59.30 | 453 |
| IPv4 | 65,536 | 32 | 22.76 | 24.48 | 540.4 | 0.121 | 388,824 | 41.76 | 433 |
| Multiply chain 50 | 65,536 | 64 | 70.68 | 74.35 | 579.5 | 0.113 | 359,540 | 43.15 | 417 |
| Multiply chain 88 | 65,536 | 128 | 96.32 | 120.37 | 562.3 | 0.117 | 366,648 | 41.59 | 425 |
| RAM pointer chase | 131,072 | 128 | 85.79 | 91.71 | 926.3 | 0.141 | 403,617 | 67.59 | 521 |
| Static state rollup, 1,024 blocks | 15,138,816 | 512 | 12.88 | 12.88 | 885.9 | 17.089 | 368,090 | 79.46 | 570 |

Active and padded bits are per instruction, as in the
[earlier CPU record](rv64im_ssa.md). The relations are the same ones: the
row counts, wire widths and active bits equal that record's. The receipts
differ. The prover now selects the fold arity itself, and every receipt
here is a B4 receipt with `columns = 5` and a LogUp leaf. The earlier
record used `columns = 3` at K=128 on a CPU. The padded column rounds each
table up to a multiple of the K in its row.

The rollup rows repeat the workload of the standalone samples through the
command-line guest, to record its width, instruction count and one-core
verification. The two records took independent samples. Their medians are
885.9 and 904.2 ms.

## Conditions

The host has a Core i9-12900 and a Radeon RX 6750 XT with 12 GB, driven by
the AMD open-source Vulkan driver 2025.Q2.1 on Linux 6.11 with rustc
1.100.0-nightly. Proving used six Rayon workers on the performance cores,
`ZeroAbortZk` and structural zero skipping. Every fold ran resident on the
device, which the driver requires for a GPU engine. The one-minute load
before each sample is in `load1`. It ranged from 0.51 to 1.33 and includes
the preceding samples. No other job held the GPU.

`prove_ms` is the prover's own timer. It includes serialization and
excludes preparation, which `prepare_ms` reports. `verify_1core_ms` is the
median verifier time over three fresh processes pinned to one core.
`verify_process_1core_ms` is the wall time of those processes, including
key derivation. Peak memory is the proving process's high-water mark,
which excludes device memory. Fresh masks change the receipt length by a
few bytes between runs.

## Reproduction

The [driver](rv64im_v03.py) reads the fold arity from the prover's report
and checks it against the panel counts in each receipt header.

```sh
cargo build --locked --release -p spliff-cli --bin spliff
python3 -B benchmarks/e2e/rv64im_v03.py target/release/spliff --engine vulkan \
  --threads 6 --verify-cpu 2 --tamper --route auto --trials 3 \
  --rows 65536 --rows 131072 --rows 1024 > rx6750xt_rv64im.csv
```

The one- and three-block rollups fold on the host at this size, so the
driver refuses them for a GPU engine unless `--allow-host-fold` is given.
