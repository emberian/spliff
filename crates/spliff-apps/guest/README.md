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

This is a circuit for `fibonacci.bin` alone, not the retirement relation
described next. It accepts exactly that image, proves the additions and
writes the exit PC, the loop counter and the untouched registers as
constants computed from the retirement count. Nothing is decoded or
executed in the circuit, so its width is not a width per RV64IM
retirement in the sense of the other guests.

### General retirement proofs

The verification key fixes the image, instruction count and routing to
instruction kernels, including the subword lane of each RAM access and
the amount of each immediate shift. It is built from an execution, not
from the image alone, and it reveals the operation schedule: the opcode
of every cycle, the low three bits of every address and the order of
memory operations. The built-in guests read no private input, so this
reveals nothing beyond the image and the count. A guest with
secret-dependent branches or addresses would publish them through its
key and needs a statically scheduled relation like the rollup above.
`rv64im::verifier(guest, n, statement, proof)` executes the guest again,
compares the statement and the receipt's row counts with that run and
returns the key. Otherwise use the key for the intended guest and
prefix, and take the output of `--srel` only from a trusted build.

The first 328 statement bytes are dense public inputs. The application
trailer follows them. Integers are little-endian.

| Byte range | Value |
| --- | --- |
| 0–31 | BLAKE3 of the guest image |
| 32–39 | PC after the last retirement |
| 40–295 | x0 through x31, eight bytes each |
| 296–327 | RAM at 0x300000 through 0x30001f |

Hotwire joins successive PCs from the entry point to the public exit PC.
A constant-address Twist counter ties the clock to physical order.
The program ROM supplies a legal opcode tag, register indices and the
32-bit immediate, which the kernel sign extends. Each instruction reads
both operands before updating its destination. Register zero discards
writes. The two 32-bit Twist lanes of each register and RAM cell accumulate
exact differences. Final reads expose the registers and output words.

The ordinary RAM map covers 4 MiB and starts with the image data.
Pointer chase uses a separate map with a 13-bit node and two word lanes.
Its address equation reconstructs the full sparse address. Both the
image and the output window are disjoint from that map, so the output
words stay zero. Loads and stores require natural alignment. The image
is read-only: instructions are fetched from the decoded image and never
from RAM, so the interpreter refuses a store into the loaded image with
`write to ROM`.

AND, OR and XOR are checked bit by bit on the operand and result wires
of the kernel row: one product row per bit, and for XOR one product wire
per bit. A shift by an immediate has one kernel per amount. It checks
the amount against the immediate from the ROM and equates the result
with a fixed rewiring of the operand, without further wires. Only a
shift by a register amount uses the byte table. Each group of eight byte
rows shares a striped binary cycle number, two Shout columns pack the
three shifted bytes and the spill bits, and the kernel combines adjacent
bytes and applies the whole-byte portion of the count. No built-in guest
shifts by a register.

Each M instruction proves a full unsigned 64 × 64 → 128 product on its
own row. Two 32-bit limbs of one operand multiply three limbs of the
other (24, 24 and 16 bits). Six [product links](../../spliff-verify/LINKS.md)
check the 320 partial-product bits. Four 32-bit integer equations bind
both halves with three 3-bit carries and no overflow at bit 128.
MUL reuses the register fields and adds 457 wires. Division also supplies
the quotient, divisor magnitude and remainder. It checks a non-overflowing
remainder addition and a strict remainder bound for a nonzero divisor.
The sign and zero cases are applied before word-result sign extension.

Use a verifier that understands Hotwire binding tag 4. Every key of the
retirement relation depends on the row layout and must be rebuilt when
it changes.

### Width measurements

The following comparison counts active rows times table width across
all tables, divided by the number of retired instructions. It includes
the Fibonacci exit row. The first two columns of measurements show the
original and compact layouts. The last column uses the checked
relation, including register accesses, instruction kernels and the
public exit. Fibonacci and rollup retain their specialized layouts.

| Guest | Retirements | Original bits/instruction | Compact bits/instruction | Checked bits/instruction |
| --- | ---: | ---: | ---: | ---: |
| Fibonacci | 8,192 | 126.00 | 43.91 | 43.91 |
| SHA-256 | 8,192 | 439.30 | 312.89 | 1,429.71 |
| Multiply chain 50 | 8,192 | 293.97 | 231.46 | 1,610.24 |
| Multiply chain 88 | 8,192 | 232.26 | 205.06 | 1,845.00 |
| RAM pointer chase | 131,072 | 329.49 | 231.75 | 1,514.06 |
| State rollup, 1,024 blocks | 15,138,816 | — | 14.30 | 14.30 |

The checked column was 2,483.58, 2,170.00, 2,039.77 and 2,091.43 before
the retirement row dropped 138 to 140 wires that no equation outside
the row read, and before logic and immediate shifts left the byte table. The
timing records below predate that change and have not been rerun.

At 65,536 instructions the [paired comparison](../../../benchmarks/e2e/rv64im_multiply.md)
measured 30% less proving time on chain 50 and 38% less on chain 88.
It includes the single-ROM byte product experiment and the original
checked bit multiplier.

On Linux run `python3 -B benchmarks/e2e/rv64im_v03.py target/release/spliff --verify-cpu 24`
from the repository root. Omit the CPU option to use the middle of the
allowed affinity list. The [CSV](../../../benchmarks/e2e/rv64im_v03.csv)
uses the checked relation for all trace rows. The Fibonacci and rollup
rows retain the earlier specialized measurements.
Effective MHz includes guest preparation and proving. Peak RSS covers
the entire proving process in KiB. Standalone verification reports the
median of three fresh processes pinned to one CPU, both for the prepared
key check and for the whole command. The runs use eight proving threads
and the zero-abort terminal profile on a shared machine.

Use `--fold-k 1024` for the experimental CPU fold on a workload with
at least 513 active rows in some table. It uses a separate transcript
domain, accumulates partial sums in i32 and retains the usual bounds on
the committed digits. The default fold caps K at 128.
