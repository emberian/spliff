# RV64IM multiplication

The [instruction kernels](../../crates/spliff-apps/src/rv64im/multiply.rs)
check six unsigned products per M instruction. At 65,536 retirements,
this cut proving time by 30% on chain 50 and 38% on chain 88. Peak RSS
fell by 11% and 25%, respectively. SHA-256 serves as a control because
its trace contains no M instructions.

## Standalone receipts

The pairs use the same release build settings and source base
(`f1452bc`), with only the product changes from `24a297f` applied to
the second binary. Each pair used eight proving threads, CPU K=128,
the zero-abort profile and the median of three one-core verifications.
The order alternated between pairs. These are individual proving runs
on a shared machine. The short SHA-256 run varied by 7.6% in proving
time despite having identical wiring.

| Guest | Instructions | Product | Bits/insn | Prove ms | RSS KiB | Proof bytes | Verify ms |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `mul_chain50` | 8,192 | Before | 4,241.94 | 1,723.760 | 331,872 | 199,852 | 809.014 |
| `mul_chain50` | 8,192 | After | 2,170.00 | 1,295.522 | 270,816 | 199,812 | 669.014 |
| `mul_chain88` | 8,192 | Before | 5,678.80 | 1,702.806 | 329,912 | 197,985 | 760.657 |
| `mul_chain88` | 8,192 | After | 2,039.77 | 1,145.788 | 258,672 | 197,858 | 556.714 |
| `sha256` | 8,192 | Before | 2,483.58 | 1,707.802 | 352,844 | 226,290 | 979.678 |
| `sha256` | 8,192 | After | 2,483.58 | 1,837.124 | 352,624 | 226,327 | 991.654 |
| `mul_chain50` | 65,536 | Before | 4,258.12 | 13,377.761 | 1,887,092 | 211,406 | 7,115.047 |
| `mul_chain50` | 65,536 | After | 2,181.12 | 9,328.815 | 1,679,096 | 203,887 | 5,928.778 |
| `mul_chain88` | 65,536 | Before | 5,698.61 | 12,216.962 | 1,967,908 | 209,348 | 6,147.932 |
| `mul_chain88` | 65,536 | After | 2,050.69 | 7,572.330 | 1,478,884 | 201,811 | 4,527.837 |
| `sha256` | 65,536 | Before | 2,481.09 | 11,932.494 | 2,231,264 | 232,438 | 7,554.232 |
| `sha256` | 65,536 | After | 2,481.09 | 11,861.541 | 2,228,576 | 232,403 | 7,510.875 |

To reproduce the matched comparison, build the CLI on the base revision
and again with the product commit applied. Use the same
[driver](rv64im_v03.py) for both binaries.

The [CSV](rv64im_v03.csv) reports a separate run of the integrated
E4 link protocol at `49970d4` for all trace rows. Every table height
and width matched the corresponding updated circuit. The integrated
run includes changes to the link protocol, CPU scheduling and opening
costs. Use the paired measurements above to isolate multiplication.

## Cost of one full product

These counts use a 13-bit clock for the 8,192-instruction runs. A
separate row starts with two constants, two 64-bit operands, 128 result
bits and the clock (271 wires). V counts below use full panels. If the
last panel is partial, every panel of that table includes one more
V row per physical wire. Each Boolean
product constraint adds two V rows. The row sumcheck checks the new
product links separately.

| Construction | Wires | Extra nonlinear V rows | Full-panel V rows |
| --- | ---: | ---: | ---: |
| Original bit products | 4,385 | 8,192 | 12,577 |
| Two-level Karatsuba with bit products (count only) | 2,965 | 5,008 | 7,973 |
| Three-level Karatsuba with bit products (count only) | 2,858 | 4,410 | 7,268 |
| Nibble triangular numbers (count only) | 8,999 | 0 | 8,999 |
| 256 nibble Shout reads sharing addresses (count only) | 2,599 | 0 | 2,599 |
| 64 Shout reads sharing addresses in one row (count only) | 1,569 | 0 | 1,569 |
| One Shout ROM, 64 reader rows | 4,769 | 0 | 4,769 |
| Six product links in a separate row | 600 | 0 | 600 |
| Six product links inside the instruction, incremental | 457 | 0 | 457 |

The separate-row versions also copy 256 bits into each instruction
kernel. Inlining removes those copies, the extra clock and the separate
table. At 8,192 instructions the complete MUL and MULHU kernels are
731 wires on chain 50 and 733 on chain 88. The DIVU kernels are 1,184
and 1,186 wires. The division checks and signed high-half corrections
have their own Boolean gates.

The six-link header took 10.63 and 9.97 seconds to prove the two
65,536-instruction chains. Inlining but retaining separate operand hints
took 9.37 and 9.32 seconds. Reading the existing registers gave the
smallest widths and the fastest proving runs. The copied-operand variant
verified chain 88 slightly faster in one run (4.44 versus 4.53 seconds).
The difference is small compared with the timing variation on this host.

* **Karatsuba.** Two levels give four 16-bit, four 17-bit and one
  18-bit product. They cost 2,504 ANDs, 172 sum bits and three signed
  6-bit carries. With three levels the 27 leaves have widths 8, 9, 10 and 11 with
  multiplicities 8, 12, 6 and 1. They use 2,205 ANDs and 358 sum bits
  across the two inputs. Expanding the three signed recombinations
  gives at most 5³ shifted terms per window. Three signed 8-bit
  carries suffice.
* **Nibble squares.** Use `T(v) = v(v−1)/2` and
  `xy = T(x+y) − T(x) − T(y)`. The 32 operand nibbles need 512
  one-hot bits and the 256 sums need 8,192. With at most 16 products
  of value at most 225 at each base-16 position, the carry stays
  below 240. Allocate three 8-bit carries.
* **Byte lookup.** Each 16-bit address uses eight radix-four chunks.
  With shared addresses the header adds 256 one-hot bits, 1,024
  product bits and 18 carry bits. A separate ROM per pair repeats the
  65,536-entry i64 column 64 times (32 MiB of values).
  Nibble reads with the same radix-four address digits cost 2,048
  product bits and three 8-bit carries. Their ROM columns total 512 KiB.
* **Bounded links.** A product of unsigned limbs is a product of two
  linear forms on bits. The [row sumcheck](../../crates/spliff-verify/LINKS.md)
  checks it directly. Four 56-bit and two 48-bit results cost 320 bits.
  The four weighted equations use three 3-bit carries. The
  [Lean lemmas](../../lean/Spliff/Srel/Vm.lean) establish integer
  equality below the link prime, the carry bound and recombination
  into the full 128-bit result.

## Single-ROM experiment

A 50-wire reader uses two constants, 32 one-hot address bits and
16 output bits. It packs up to 512 panels per commitment group.
The original 4,385-wire table occupies 69 rings padded to 128, so
it packs at most four panels. The 600-wire header uses 10 rings
padded to 16, for at most 32 panels.
`WireLink::Rom` binds the output to physical bits on that same row.
The 1,569-wire header therefore still needs the partial products and
shared operand digits, for 1,569 + 64 × 50 = 4,769 wires per operation.
Three fixed copies per reader bind both address halves and the output.
At 65,536 retirements the clock grows to 16 bits
and the header to 1,572 wires. Even before timing, the total exceeds
the original multiplier's width. The separate runs below used K=128.
Their one-core measurements include contention with other runs.

| Guest | Instructions | Bits/insn | Prove ms | RSS KiB | Proof bytes | Verify ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `mul_chain50` | 8,192 | 4,433.57 | 4,712.416 | 783,136 | 207,335 | 3,481.366 |
| `mul_chain88` | 8,192 | 6,016.06 | 7,883.832 | 1,220,656 | 206,194 | 5,678.840 |
| `mul_chain50` | 65,536 | 4,450.07 | 46,754.795 | 5,760,004 | 218,911 | 41,785.413 |
| `mul_chain88` | 65,536 | 6,036.46 | 57,821.216 | 9,306,568 | 217,517 | 47,394.452 |
