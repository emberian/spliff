# RV64IM guests

Run the compiled state-transition example from the repository root after
building the release CLI. Choose fresh file names for each proof.

```sh
spliff rv64im rollup-block --engine cpu --statement block.pub --out block.receipt
spliff rv64im verify-rollup 1 block.pub block.receipt
spliff rv64im rollup-chain --blocks 3 --engine cpu --statement chain.pub --out chain.receipt
spliff rv64im verify-rollup 3 chain.pub chain.receipt
```

The standalone verifier derives the relation from the embedded binary and
the expected number of blocks. It checks the exact statement length,
heights starting at zero, adjacent roots, active row count and proof.
The caller should compare the first root and transaction digests with
the chain and batches they intended to verify. `state_rollup` is an alias
for `rollup-block`. Both accept `--input FILE`, as does `rollup-chain`.
The chain defaults to two blocks or infers the count from an input file.

## State and transaction format

The guest opens the left two leaves of a four-account tree together.
The file contains two little-endian u32 balances, the 32-byte digest of
the untouched right subtree, then one pair of little-endian u32 amounts
per block. A block transfers the first amount from account 0 to 1, then
the second from 1 to 0. Each must be positive and at most the cap
`[1000, 2000, 3000, 4000][height & 3]`. Both intermediate and final
balances must fit in u32. The guest also compares the initial and final
sums as u64. This example assumes an authorized batch. It implements no
signatures or account nonces.

All hashes use the standard 32-byte BLAKE3 digest. Integers below are
little-endian u32 values.

| Value | Bytes hashed |
| --- | --- |
| Account leaf | ASCII `LEAF`, account index, balance |
| Internal node | Left digest followed by right digest |
| Transaction batch | ASCII `TXS1`, height, 0, 1, forward amount, 1, 0, reverse amount |

At `0x280000` the guest reads the previous root, sibling, two balances,
two amounts and height. The first 100 bytes at `0x300000` are the public
statement for that block, in order of previous root, new root, batch
digest and height. The two following balances stay private. The host
supplies the genesis claim and passes outputs between invocations. The
guest recomputes both roots and returns success in `a0` at ECALL. The
statement concatenates the 100-byte records in increasing height order.

## What the receipt checks

The interpreter executes the flat image from `0x10000`. The key builder
independently specializes the same instruction words with symbolic
inputs. It follows static control flow through every loop and function,
tracks registers and memory at bit granularity, and rejects unsupported
instructions, dynamic branches and unsupported dynamic addresses.
It recognizes the indexed read-only load by its address expression.
The entire hash implementation goes through this same instruction path.

An invocation forms one row. Static values and moves become constants
or aliases. Live arithmetic uses 32-bit integer equations with carry,
Boolean gates and wiring for shifts, loads and stores. Dead high halves
can be discarded when no later instruction observes them. The matrix
requires a successful halt and constrains the public output bytes.
The low height bits index the Shout cap ROM. Twist starts at zero,
initializes both balances from the first transition and binds later
before-reads to the guest's input balances. Fixed height pins enforce
physical order. Hotwire enforces coverage and root continuity.

A chain shares one folded proof with recursive PCS openings. This is
flat continuation. Extending a chain requires the witness for its prefix.
The CLI cannot combine opaque child receipts or prove their verifiers
inside the guest. The specialization covers this pinned image and does
not claim a formal proof of the full ISA or of the C compiler.

### Rebuild the image

The checked-in image was built with Clang and LLD 19.1.7. A different
toolchain can change the instruction sequence and verification key.

```sh
cd crates/spliff-apps/guest/src
clang --target=riscv64-unknown-elf -march=rv64im -mabi=lp64 -O2 \
  -ffreestanding -fno-builtin -nostdlib -Werror -Wall -Wextra \
  -Wl,-T,link.ld -Wl,--oformat=binary -o state_rollup.check start.S state_rollup.c
cmp state_rollup.check ../state_rollup.bin
```

## Width and throughput

The other five guests take a retirement count through `--rows`. For
Fibonacci, after four setup instructions each row covers up to five
instructions. Two operands and a clock are hints. Two carries and a
64-bit sum complete the row. Hotwire links the pairs and the final row
binds the public registers, PC, image and output words. At 2²⁴
retirements the loop costs 240 wires per five instructions, plus a
single 2,626-wire exit row.

For the other retirement traces, let t be the clock width and p the
program index width. All widths below include the two constants.
These traces exercise links and lookups. Their proofs leave the full
ISA arithmetic and final output semantics to the host.

| Row | Committed wires |
| --- | --- |
| Retire | 2 + 4p + twice the register index width + 64 + 2t |
| SHA-256 RAM | 2 + 38 address + 64 delta + t |
| Pointer-chase RAM | 2 + 28 address + 64 delta + t |
| Byte operation | 2 + 32 lookup + ceil(t/8) |
| Multiply or divide | 2 + 64 complementary result + t |

Only the retiring row uses Hotwire's one-hot clock. Auxiliary rows
preserve the binary cycle ID, distributed across each group of eight
byte rows. SHA-256 accesses words below 4 MiB. Pointer-chase addresses
encode a 13-bit node and one lane. The producer checks the inverse of
each address mapping before narrowing it.

The following comparison counts active rows times table width across
all tables, divided by the number of retired instructions. It includes
the Fibonacci exit row. The original columns come from the unmodified
v0.3 frontend at the same trace lengths.

| Guest | Retirements | Original bits/instruction | Updated bits/instruction |
| --- | ---: | ---: | ---: |
| Fibonacci | 8,192 | 126.00 | 43.91 |
| SHA-256 | 8,192 | 439.30 | 312.89 |
| Multiply chain 50 | 8,192 | 293.97 | 231.46 |
| Multiply chain 88 | 8,192 | 232.26 | 205.06 |
| RAM pointer chase | 131,072 | 329.49 | 231.75 |
| State rollup, 1,024 blocks | 15,138,816 | — | 14.30 |

On Linux run `python3 -B benchmarks/e2e/rv64im_v03.py target/release/spliff --verify-cpu 24`
from the repository root. Omit the CPU option to use the middle of the allowed affinity list. The [CSV](../../../benchmarks/e2e/rv64im_v03.csv)
reports logical wires over active rows, excluding layout padding.
Effective MHz includes guest preparation and proving. Peak RSS covers
the entire proving process in KiB. Standalone verification reports the
median of three fresh processes pinned to one CPU, both for the prepared
key check and for the whole command. The runs use eight proving threads
and the zero-abort terminal profile on a shared machine.

Use `--fold-k 1024` for the experimental CPU fold on a workload with
at least 513 active rows in some table. It uses a separate transcript
domain, accumulates partial sums in i32 and retains the usual bounds on
the committed digits. The default fold caps K at 128.
