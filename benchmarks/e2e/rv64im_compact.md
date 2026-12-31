# Compact RV64IM receipts

The block compiler measured here uses symbolic wire references before the
shared SSA compiler changes. All six guests used fewer than 100 committed
bits per instruction across the
[18 CPU measurements](rv64im_compact.csv). The highest cost was **96.28**
on `mul_chain88`. All 18 receipts verified independently and the verifier
rejected all 450 single-bit mutations.

## Large workloads at K = 128

The previous column uses the same instruction counts with the earlier
per-instruction retirement table. Only the four general traces changed.
Fibonacci uses its own loop circuit. The compiled rollup covers 1,024 blocks.

| Guest | Retirements | Previous bits/insn | Current bits/insn | Prove ms | Proof bytes | Verify ms |
|---|---:|---:|---:|---:|---:|---:|
| `fibonacci` | 65,536 | 15.13 | **15.13** | 1,001.4 | 1,349,341 | 36.51 |
| `sha256` | 65,536 | 267.39 | **82.67** | 1,634.4 | 1,430,403 | 63.72 |
| `mul_chain50` | 65,536 | 212.28 | **70.65** | 1,133.4 | 1,356,393 | 67.45 |
| `mul_chain88` | 65,536 | 222.20 | **96.28** | 1,546.0 | 1,373,320 | 61.51 |
| `ram_pointer_chase` | 131,072 | 230.40 | **89.84** | 2,266.1 | 1,413,449 | 91.33 |
| `state_rollup` | 15,138,816 | 13.03 | **13.03** | 10,448.6 | 1,411,105 | 80.19 |

## Where the general traces spend bits

Each entry is the table’s active rows times its wire count divided by
retirements. The total includes the public exit. Panel padding is excluded.
For example, the SHA-256 run has 1,577 block visits, 861 rows of frequently
executed ALU columns and 14 rows of less frequent columns. Several blocks
can share one physical row.

| Guest | Retire | RAM | ALU | Sparse ALU | Exit |
|---|---:|---:|---:|---:|---:|
| `sha256` | 1.877 | 15.066 | 62.431 | 3.252 | 0.041 |
| `mul_chain50` | 8.999 | — | 61.595 | — | 0.058 |
| `mul_chain88` | 2.881 | — | 93.229 | — | 0.170 |
| `ram_pointer_chase` | 9.876 | 39.496 | 40.438 | — | 0.030 |

The key pins each block’s leader and length. Hotwire chains the PCs and
two Twist counters enforce block order and instruction count. Each memory
slot consumes the next RAM row in program order. The pointer chase writes
the node links and increments counters, so it retains both mutable lanes.

Register moves, immediate shifts and extensions reuse wires. Low `MUL`
uses five bounded products and two 32-bit windows. The multiply loops also
pin invariant operands and use their bits as coefficients. High products
still check the entire product. See the [guest relation](../../crates/spliff-apps/guest/README.md)
for the trust boundary and the exact statement.

## Reproduction

A Linux x86-64 AMD EPYC Milan host ran the release CLI with Rust 1.99.1,
eight proving threads and the zero-abort profile. Each row reports a single
proof and the median of three fresh standalone verifications pinned to CPU 24.
The CSV also includes preparation, peak RSS, effective MHz, process wall
time and load. Times can vary on a shared host.

```sh
cargo build --release -p spliff-cli --bin spliff
python3 benchmarks/e2e/rv64im_v03.py target/release/spliff \
  --engine cpu --threads 8 --verify-cpu 24 --tamper
```

The recorded runs used one invocation per fold size. K = 1 and K = 4 cover
one and three rollup blocks. K = 1024 requires at least 513 active rows in
one table, so the wide run uses 65,536 instructions for `mul_chain88` and
Fibonacci. Each tamper sweep flips and restores 25 individual bits across
the receipt, including bits in its first and last bytes. Only explicit
verifier rejections count.
