# RV64IM guests

## Operation benchmarks

| Command after `spliff rv64im` | Unit | Default | Public result |
| --- | --- | ---: | --- |
| `sha2-chain --iters N` | SHA-256 of 32 bytes | 2 | Final digest |
| `sha3-chain --iters N` | Keccak-256 of 32 bytes | 2 | Final digest |
| `btreemap --ops N` | One insertion plus the lookup and deletion workload below | 16 | 64-bit checksum |

`--rows` is an alias for the count in these three commands. For example,
save a receipt with its public statement and trusted relation, then verify it.

```sh
spliff rv64im sha2-chain --iters 3 --engine cpu \
  --srel chain.srel --statement chain.pub --out chain.receipt
spliff verify chain.srel chain.pub chain.receipt
spliff rv64im sha3-chain --iters 2 --engine cpu
spliff rv64im btreemap --ops 16 --engine cpu
```

Both chains accept 1 through 32,768 hashes, including the 1,173 and
18,771 SHA-256 counts from Binary Jolt Table 21. Supply the public seed
as 32 raw bytes with `--input FILE` or 64 hexadecimal digits with
`--seed HEX`. The default is all zeros. SHA-256 pads each digest as a
256-bit message. Keccak-256 uses suffix `0x01` and 24 software rounds.

The C images read the seed at `0x280000`, a little-endian u32 count at
`0x280020` and write the final digest at `0x300000`. The proof specializes
each image to one hash per row using the same static compiler as the
rollup. The interpreter executes that invocation for every row. Hotwire
copies all 256 output bits to the next input and binds both endpoints to
the public statement. Its first 68 bytes contain the seed, final digest
and little-endian u32 count. Check the seed against the intended input.

The B-tree guest inserts 1 through 16,384 distinct key-value pairs in an
order-four tree, looks up each key in reverse insertion order, removes
the smallest quarter (rounded up) and sums the remaining entries with
keys in `[0x2000, 0xc000)`. The checksum covers all three query phases.
The host sets the last u32 of the image to the insertion count before
hashing the image. The general retirement relation covers execution up to
ECALL, including splits, rotations and merges in RAM. The standard exit
statement contains the checksum in `a0` and at bytes 296–303, followed
by the insertion count at 304–311. Both are little-endian u64 values.

### Rebuild the three fixtures

Use Clang and LLD 23.1.5. Run from the repository root.

```sh
cd crates/spliff-apps/guest/src
for guest in sha2_chain sha3_chain btreemap; do
  clang --target=riscv64-unknown-elf -march=rv64im -mabi=lp64 -O3 \
    -ffreestanding -fno-builtin -nostdlib -Werror -Wall -Wextra -fuse-ld=lld \
    -Wl,-T,link.ld -Wl,--oformat=binary -o "$guest.check" start.S "$guest.c"
  cmp "$guest.check" "../$guest.bin"
done
```

## State rollup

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
statement concatenates the 100-byte records in increasing height order,
followed by the standard `SPLIFF-APP` trailer with the relation name,
empty payload and active block count.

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
The low height bits index the Shout cap ROM. Fixed height pins enforce
physical order. Hotwire binds each output root and both balances to the
next block's inputs. The static image compiler and dynamic instruction
scheduler share the register semantics and the core SSA lowering pass.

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

## Running a new image

The `chacha20` guest produces keystream blocks for a zero test key and
nonce. The `ipv4` guest parses four fixed-size IPv4 headers, reading the
network bytes from the image and writing checksums, payload sizes and
addresses. Both use the general block compiler. Rebuild them with the same
toolchain and link script as the rollup.

```sh
cd crates/spliff-apps/guest/src
for guest in chacha20 ipv4; do
  clang --target=riscv64-unknown-elf -march=rv64im -mabi=lp64 -O2 \
    -ffreestanding -fno-builtin -nostdlib -Werror -Wall -Wextra \
    -Wl,-T,link.ld -Wl,--oformat=binary -o "$guest.check" start.S "$guest.c"
  cmp "$guest.check" "../$guest.bin"
done
```

From the repository root, supply the image and retirement count to both
commands. The verifier derives the key from the image.

```sh
image=crates/spliff-apps/guest/ipv4.bin
spliff rv64im image --input "$image" --rows 65536 --engine cpu \
  --statement ipv4.pub --out ipv4.receipt
spliff rv64im verify-image 65536 "$image" ipv4.pub ipv4.receipt
```

To compare widths and tamper-test several programs in one run, pass
their binary paths after the retirement count.

```sh
cargo run --release -p spliff-apps --example rv64im_width -- 65536 \
  crates/spliff-apps/guest/chacha20.bin crates/spliff-apps/guest/ipv4.bin
```

The output gives the image, retirement count, active and K=128 padded
bits per instruction, and each table's rows × wires. With no paths, the
example measures the built-in guests. The equivalent library entry points
are `rv64im::execute_image` and `rv64im::image_verifier`. Pass the expected
binary and count to the verifier and call `verify` on the returned key.
The general path accepts aligned, little-endian RV64IM flat images up to
256 KiB linked at 0x10000. Pick a prefix that ends before ECALL. As with
other relations, the resulting tables must fit the proof engine's layout.

## Width and throughput

The seven instruction-trace guests take a retirement count through `--rows`. For
Fibonacci, each row covers up to sixteen five-instruction iterations after
the four setup instructions. Two operands and a clock are hints. Every
addition contributes a 64-bit sum and two carries. Hotwire links consecutive
pairs. The public exit reads the exact prefix of the last row. At 2²⁴
retirements the loop costs 1,222 wires per 80 instructions, plus a
single 2,626-wire exit row.

This is a circuit for `fibonacci.bin` alone, not the retirement relation
described next. It accepts exactly that image, proves the additions and
writes the exit PC, the loop counter and the untouched registers as
constants computed from the retirement count. Nothing is decoded or
executed in the circuit, so its width is not a width per RV64IM
retirement in the sense of the other guests.

### General retirement proofs

The verification key fixes the image, instruction count, PC of every
retirement, decoded register dependencies and order of RAM accesses.
The built-in guests read no private input, so the image and count
determine this schedule. A guest with secret-dependent control flow
would reveal its execution path through the key. Use a statically
scheduled relation like the rollup above for such a guest.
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

Each `retire` row represents a straight-line block visit. The key pins
the leader and length, plus the successor for direct transfers. The ALU
computes every branch and indirect target. Hotwire joins consecutive PCs.
Two constant-address Twist counters track the block ordinal and the sum
of prior block lengths. The last prefix and length pin the exact retirement
count, even when the trace stops partway through a loop.

The `alu_step` table packs frequent blocks side by side. Short consecutive
iterations can share a row while retaining separate control checks.
Less frequent blocks use `alu_sparse` or the public `exit` row. Register
values are vectors of wire references. Copies across rows bind each live
input to its last producer. All registers start at zero and writes to x0
are discarded. The exit exposes the final PC, registers and output words.

The compiler keeps a bit-vector SSA graph for each scheduled path. Its
roots are live register outputs, control decisions and inputs to memory,
multiply, division and register-shift checks. A backward pass first bounds
the live prefix at each block boundary, then the DAG counts uses of each bit.
Dead high halves disappear. Shifts by immediate counts, masks, moves and
extensions reuse bits or literals. Single-use addition trees share a weighted
integer equation per window of up to 32 bits, plus binary carries. Parity
trees share a population count. Register shifts multiply slices by a
one-hot power derived from the low five or six count bits.

### Memory

* Each effective address and natural alignment is checked. The key reveals
  byte lanes, address prefixes and sometimes complete addresses. A fixed
  lane selects the exact byte interval to copy. Stores copy untouched
  portions of the cell unchanged.
* Within a straight-line path, a load can read SSA bits directly from a
  same-width or wider store at the same address, including after a
  constant base adjustment.
  A store through a different origin invalidates the cache. A partially
  overlapping store invalidates the affected ranges. An exact overwrite
  may eliminate an unobserved store.
* The image is write-protected. Fixed image loads become literals after
  the effective address is checked. Indexed loads use a checked window
  of the binary. Constant bits and copies of binary address digits are
  aliases. The remaining bits are bound to Shout columns in limbs of
  at most 32 bits. A validity column excludes padded entries. The last
  four image bytes can share a cell with writable data. Such a cell alone
  may require an initialization row.
* Mutable RAM uses two 32-bit Twist lanes per cell. The ordinary map covers
  4 MiB. A sparse pair map reconstructs addresses from a 13-bit node and
  a word lane when the whole trace fits. On frequently reused small pages
  and addresses outside the ordinary map, the general scheduler can instead
  pin the full address and link each loaded bit to the last stored bit or
  initial zero. This page choice is disjoint from the image and output.
  Every access to a selected page uses the same representation.

A full 64 × 64 → 128 product splits one operand into two 32-bit limbs
and the other into 24, 24 and 16 bits. Six [product links](../../spliff-verify/LINKS.md)
check the 320 partial-product bits. Four 32-bit integer equations bind
both halves with three 3-bit carries and no overflow at bit 128.
MULHU reuses the result port for the high half and adds 393 wires.
Low MUL drops the tile at offset 80 and narrows the tiles at offsets
48 and 56 to 16 × 16 and 8 × 8. Five product links bind all 216 tile
bits. Two 32-bit windows use six carry bits, for 222 auxiliary wires
in addition to the 64-bit result when the inputs are contiguous.
MULW needs two products and one carry. Division adds the remainder into
the product windows and requires the high half to vanish. A nonzero
divisor requires a strictly smaller remainder. For a zero divisor the
quotient bit count must reach 64. Sign correction precedes word-result
sign extension.

For a loop-invariant literal, the compiler can pin its source and
use the literal as a coefficient in the product equations.
This applies to MUL, MULHU and DIVU with a positive 16-bit divisor.
DIVU also checks that the remainder and an unsigned slack sum to the
divisor minus one.

Rebuild verification keys when the layout changes. The verifier must
support product bindings and strided copies.

### Width measurements

The [SSA measurements](../../../benchmarks/e2e/rv64im_ssa.md) give
active and padded widths for the general compiler, the Fibonacci loop and
the compiled rollup. They include results for independently rebuilt images.

The earlier [compact CPU results](../../../benchmarks/e2e/rv64im_compact.md)
report 70.65 to 96.28 committed bits per instruction across the four
general traces at 65,536 or 131,072 retirements. The
[raw measurements](../../../benchmarks/e2e/rv64im_compact.csv) also
include shorter prefixes and the two specialized guests.

#### Earlier layouts

The following historical comparison predates the strided register and
kernel routes and the sixteen-iteration Fibonacci layout. It counts
active rows times table width across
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

#### Reproduction

On Linux run `python3 -B benchmarks/e2e/rv64im_v03.py target/release/spliff --tamper`
from the repository root. The default verification CPU is the middle of
the allowed affinity list. Use `--verify-cpu` to choose another.
Effective MHz includes guest preparation and proving. Peak RSS covers
the entire proving process in KiB. Standalone verification reports the
median of three fresh processes pinned to one CPU, both for the prepared
key check and for the whole command. The driver defaults to eight proving threads
and the zero-abort terminal profile. The CSV records the actual thread count.

Use `--fold-k 1024` for the experimental CPU fold on a workload with
at least 513 active rows in some table. It uses a separate transcript
domain, accumulates partial sums in i32 and retains the usual bounds on
the committed digits. The default fold caps K at 128.
