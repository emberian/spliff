# Solana slot 482658242 with fused application circuits

The full slot used **178,986,142 fewer wire instances** and **141,006,981
fewer matrix equations**. Mean proving time fell from 383.702 to 268.531
seconds across two pairs. All four proofs cover the same 58 signed FEC roots,
426 signers, bank journal and selected 38-instruction SPL transfer.
The public data and application metadata matched byte for byte. The row
count trailer changed from 49 to 41 tables. Regenerate the relation and
statement together.

| Full slot | Before | After |
| --- | ---: | ---: |
| Active rows | 615,074 | 579,456 |
| Wire instances | 8,372,318,242 | 8,193,332,100 |
| Matrix equations | 3,980,518,018 | 3,838,511,037 |
| Explicit AND operations | 0 | 0 |
| Affine bit tests within the equations | 3,556,319,104 | 3,519,853,306 |
| Relation bytes | 53,907,955 | 53,743,668 |

Counts multiply each table's width, constraint count or scheduled
`BitSliceOp::And` count by its active row count. They exclude display
padding, one-hot metadata and separate link checks. Both slot relations
also have zero explicit matrix products. Affine bit tests, population
counts, majority operations and cross-table products still do work.

| Run in execution order | Prove ms | First verify ms | Standalone native ms | Wasm ms | Peak RSS KiB | Proof bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 before | 402,847.140 | 4,325.853 | 4,322.976 | 3,746.849 | 80,419,080 | 686,782 |
| 1 after | 283,911.831 | 3,458.571 | 4,307.796 | 3,644.766 | 64,468,508 | 690,197 |
| 2 after | 253,150.291 | 3,507.380 | 4,309.456 | 3,718.773 | 63,658,956 | 690,243 |
| 2 before | 364,556.528 | 2,855.856 | 3,944.851 | 3,380.717 | 79,695,712 | 686,708 |

Proving took 29.5% and 30.6% less time. Verification moved in opposite
directions between pairs. The optimized receipts grew by 3,415 and 3,535
bytes. First verification uses the proving process, while standalone native
verification uses one thread and reloads the serialized public inputs.

## Where the savings came from

| Component | Rows before → after | Wires per row | Equations per row |
| --- | ---: | ---: | ---: |
| Account BLAKE3 XOF, journal and guest | 402,135 → 402,135 | 16,730 → 16,384 | 8,040 → 7,695 |
| LtHash journal | 42,752 → 7,136 | 2,114 → 7,298 | 32 → 32 |
| Guest lattice | 32 → 32 | 3,714 → 3,170 | 64 → 32 |
| Ed25519 leader SHA-512 and scalar check | 58 → 58 | 50,905 → 49,449 | 34,514 → 33,304 |
| Ed25519 field bounds | 7,833 → 7,833 | 514 → 348 | 257 → 23 |
| Ed25519 scalar bounds | 58 → 58 | 514 → 430 | 257 → 133 |
| BLS field bounds | 2,580 → 2,580 | 770 → 717 | 385 → 300 |

The XOF uses two output banks as temporary planes and enforces 85
zero bits of the block length, flags and counter. At 16,384 bits, the row
fits 256 rings of 64 bits. The previous 262 rings rounded up to 512.
Across the slot the padded response layout shrank from 12,995,108 to
8,589,092 rings. The journal groups six pairs of signed changes with one
four-bit wrap per coordinate. Its wire total fell from 90,377,728 to
52,078,528 despite the wider rows. Every image remains linked, including
zero padding in the last group.

The VM execution tables alone, including register, fetch and RAM rows,
fell from 45,044 to 40,558 wires and from 357 to 281 equations. Equality
paths copy the operand bits directly. Memory operations pin the signed
displacement and its unique base for the selected address. Straight-line
blocks keep one event per touched register, with each fetch still checked.
The transfer has two independent balance operations. A separate test
exercises a four-input addition followed by a three-input XOR and an
eight-bit mask.

| Workload | Wires | Equations | Matrix products | Prove ms | Native ms, one thread | Wasm ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Captured transfer with account hashing | 3,231,747 → 3,161,413 | 1,603,098 → 1,553,698 | 0 → 0 | 24,481.062 → 13,014.429 | 318.612 → 305.273 | 243.619 → 234.576 |
| Masked ALU64 chain | 5,242 → 3,048 | 253 → 64 | 64 → 0 | 14,911.101 → 190.132 | 242.115 → 7.812 | 149.008 → 5.788 |
| Masked ALU32 chain | 3,048 | 64 | 0 | 209.845 | 10.292 | 5.864 |

The old decoder rejected the ALU32 program. Both new programs produce
the same 76-wire SSA row with 10 equations. The ALU64 chain crosses from
a folded to a direct proof, so its timing change includes that switch.
The old mask used 64 matrix products with a hinted result, so the count
of explicit scheduled AND operations is zero even in that baseline.

## Hash and frontend audit

* The Lean [weighted emitter](../../lean/Spliff/Srel/Weighted.lean) and
  [compact Rust builder](../../crates/spliff-apps/src/hashes/compact.rs)
  already combine SHA-256 schedule and round sums, SHA parities and the
  three-input BLAKE3 G sum. Their fixed compression widths remain 20,465
  and 15,962. The Boolean reference path in `hashes/circuit.rs` still
  uses serial gates for comparison. The account XOF has a separate ABI
  from the fixed BLAKE3 compression.
* SHA-512 already expanded the five-term round sum into the next E
  equation, reconstructed A from E and used four-term schedule sums.
  The changes fold constant parities, pack four or five carries into
  three bits, merge the last round with feed-forward and group constant
  carry runs in canonicality checks.
* Compact SIMON binds its round parity and carry together. Keccak uses
  population counts. PQ signatures reuse the compression and Keccak
  builders. Contract field sums use weighted limb equations. The contract
  DAG reads pre-lowered Lean descriptors with explicit carry and output
  ports. The four Lean-emitted hash files were left unchanged.

## Reproduction

The baseline used the application sources at `75ca79e`. The optimized
keys and statements match those generated by `cbf7096`. Both versions used
the same wide PCS implementation with 8,192-ring top blocks and a
65,536-block limit. The default 128-column route exceeded the slot's
layout capacity. The example uses the 1,024-column CPU prover with its
default structural zero skipping for the public capture. Smaller jobs
use the regular prover with constant-time mode. All use the zero-abort
profile. The system was a shared Linux AMD EPYC Milan host with Rust
1.99.1. The first pair started at one-minute load averages 36.14 and
39.73. The reverse pair used the same binaries on CPUs 0–23 and 36–43
at loads 25.23 and 51.58. These measurements include scheduling delays.
The largest timing change was the W0 commitment, from 149.846 s to
57.609 s and from 107.515 s to 55.242 s. Proof size also varies with
prover randomness.

Set `SOLCAP_DIR` to the capture root. Omit the output directory to count
without proving. Use fresh directories to generate receipts.

```sh
export CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=8
cargo build --release --locked -p spliff-apps --example solana_metrics
bin=target/release/examples/solana_metrics
RAYON_NUM_THREADS=16 SPLIFF_FOLDED_TIMINGS=1 "$bin" slot 482658242 slot
RAYON_NUM_THREADS=12 "$bin" transfer 482658242 transfer
RAYON_NUM_THREADS=1 "$bin" verify slot
RAYON_NUM_THREADS=1 "$bin" verify transfer
CARGO_PROFILE_RELEASE_LTO=fat \
RUSTFLAGS="-C target-feature=+simd128 -C opt-level=3 -C lto=fat -C codegen-units=1 -C embed-bitcode=yes -C strip=symbols" \
  cargo rustc --locked -p spliff-verify --no-default-features --features wasm \
  --release --target wasm32-unknown-unknown --lib --crate-type=cdylib
node benchmarks/e2e/b4_standalone_weld.mjs \
  target/wasm32-unknown-unknown/release/spliff_verify.wasm slot transfer
```

Use `text-v3 FILE DIR` for the ALU cases. The
[live-byte test](../../crates/spliff-apps/src/solana_slot/sbpf_vm/tests.rs)
gives the ALU32 instruction sequence. Replace its three `0x0c`, two
`0xac` and one `0x54` opcodes with `0x0f`, `0xaf` and `0x57` respectively
for the ALU64 case.

Both standalone readers accepted each original receipt, rejected 25 of
25 single-bit proof mutations and rejected a changed statement. Native
timing uses the first verification after key preparation. Wasm timing is
the median of nine valid checks after mutation trials on Node 26.13.0.
The public claim covers the selected guest and net account changes.
It does not establish execution of every transaction in the slot.
