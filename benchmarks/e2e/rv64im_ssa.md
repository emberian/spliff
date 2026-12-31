# RV64IM block compilation with shared SSA

At 65,536 retirements the general compiler used **26.84 bits per
instruction for SHA-256**, **34.33 for ChaCha20** and **22.76 for IPv4**.
The [24 measured receipts](rv64im_ssa.csv) all verified in standalone
processes. All 600 single-bit mutations were rejected. The sweep covered
K=128 and K=1024 for all eight guests and the one- and three-block rollups
at K=1 and K=4. The table below shows the longer K=128 runs.

## What the numbers count

Active cost is the sum of each table's rows times its wire count, divided
by retired instructions. It includes control, memory, ALU and exit rows.
The padded column rounds each table up to a multiple of 128 rows first.
Neither measure includes the bytes of the key or proof. A cold path with
a wide ALU row can have a large padding cost.

| Guest | Retirements | Before SSA | Active | Padded | Receipt bytes |
|---|---:|---:|---:|---:|---:|
| SHA-256 | 65,536 | 82.67 | 26.84 | 57.53 | 585,806 |
| ChaCha20 | 65,536 | 98.46 | 34.33 | 79.59 | 634,829 |
| IPv4 | 65,536 | 146.59 | 22.76 | 31.11 | 556,370 |
| Multiply chain 50 | 65,536 | 70.65 | 70.68 | 78.04 | 526,028 |
| Multiply chain 88 | 65,536 | 96.28 | 96.32 | 120.37 | 531,518 |
| RAM pointer chase | 131,072 | 89.84 | 85.79 | 91.71 | 575,407 |
| Fibonacci loop circuit | 65,536 | 15.13 | 15.13 | 21.62 | 515,413 |
| Static state rollup | 15,138,816 | 13.03 | 12.88 | 12.88 | 540,987 |

The [preceding layout](rv64im_compact.csv) already used block retirement
and five tiles for low multiplication. ChaCha20 and IPv4 were also
measured on that compiler with the same two new images. The shared
prover changed between runs, so receipt sizes and timings reflect more
than the compiler change. The new CSV records six proving threads and
the median of three standalone one-core verifications on a shared host.

The dense multiply and divide loops spend most of their width on checked
products and remainders. Reusing explicit zero-pinned scratch for the
checked schedule adds a few wires there. Pointer chase uses the two-lane
sparse Twist map. The Fibonacci loop entry is the pre-existing specialized
circuit. Running that same binary through the general image interface gave
59.17 active bits per instruction. The rollup executes 1,024 static blocks.

## Where the savings come from

Register operations build a bit-vector DAG. Only live register prefixes
and the bits needed by control, memory and product checks reach the
matrix. At a truncated exit every register is public. The scheduler can
place visits with unusually wide live outputs on a separate set of
columns so their upper bits need not be carried on every iteration.
The 8,192-instruction prefixes cost 53.79 for SHA-256, 63.63 for ChaCha20
and 22.94 for IPv4. The longer-run figures depend on the program and
the chosen stopping point.

At 65,536 retirements SHA-256 went from 5,877 RAM rows to 108. The
1,192-byte immutable image previously occupied 149 setup rows. Fixed
image reads use literals, and the indexed round constants use checked
Shout windows. In the 7,000-retirement fixture the 64-entry port has
12 one-hot address wires and 32 value wires. The ROM link binds a
contiguous value limb. It can omit literal and address-derived bits,
but arbitrary payload bits still require wires.

In addition to store forwarding within a path, heavily reused small
mutable pages use exact address pins and last-writer links. The key
records more routes and reveals the access schedule. This trade suits
the deterministic public programs measured here. It would reveal
private addressing patterns in a secret-input VM.

## Fresh binaries

Recompiling the two new C sources at different optimization levels
produced four additional distinct images. The example loaded their
bytes directly, verified each proof and rejected a mutated receipt at
both lengths. The table excludes duplicate images. IPv4 at `-Os` was
byte-identical to `-O1`, and `-O3` was identical to the bundled `-O2`.

| Flat binary | Active at 8,192 | Active at 65,536 | Padded at 65,536 |
|---|---:|---:|---:|
| ChaCha20 `-O1` | 55.41 | 41.36 | 96.46 |
| ChaCha20 `-O3` | 46.97 | 32.57 | 63.62 |
| ChaCha20 `-Os` | 68.52 | 39.46 | 88.61 |
| IPv4 `-O1` | 57.92 | 49.78 | 58.45 |

## Reproduction

Build the CLI and run the [driver](rv64im_v03.py) on Linux. The example
prints active and padded widths. Use Clang and LLD 19.1.7 to reproduce
the [guest builds](../../crates/spliff-apps/guest/README.md).

```sh
cargo build --release -p spliff-cli --bin spliff
python3 -B benchmarks/e2e/rv64im_v03.py target/release/spliff \
  --threads 6 --tamper
cargo run --release -p spliff-apps --example rv64im_width -- 65536
src=crates/spliff-apps/guest/src
for opt in O1 O3 Os; do
  for f in chacha20 ipv4; do
    clang --target=riscv64-unknown-elf -march=rv64im -mabi=lp64 "-$opt" \
      -ffreestanding -fno-builtin -nostdlib -Werror -Wall -Wextra \
      -Wl,-T,"$src/link.ld" -Wl,--oformat=binary \
      -o "$f-$opt.bin" "$src/start.S" "$src/$f.c"
  done
done
for n in 8192 65536; do
  cargo run --release -p spliff-apps --example rv64im_width -- "$n" \
    chacha20-O1.bin chacha20-O3.bin chacha20-Os.bin ipv4-O1.bin
done
```
