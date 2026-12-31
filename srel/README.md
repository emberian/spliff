# SREL fixtures for v0.3

Build with Lean 4.37.1 and regenerate all six files from the repository root.

```sh
(cd lean && lake build && lake env lean --run Spliff/Srel.lean ../srel)
cargo test -p spliff-core
cargo test -p spliff-core --test emitted -- --nocapture
cargo test -p spliff-apps --test lean_srel
```

The emitter takes an optional second directory for unrolled kernels. It runs the Osaka emitter in the application's Lake package, which imports the shared codec. The VM image comes from `crates/spliff-apps/guest/sha256_guest.bin`.

Each verification key below is BLAKE3 of the complete file. Wire counts include the two constant wires per table, public ties and any scratch slots pinned to zero at the end of the schedule.

| File | Tables | Wires | Verification key |
| --- | ---: | ---: | --- |
| `sha256.srel` | 1 | 20,465 | `a8fe6369e37c6f4dbc50d8dbe867187cf3eadc4d2350dab0b6ad84468334271c` |
| `blake3.srel` | 1 | 15,962 | `03cf69dae44ed847c7eb5465074d4376cf8f65c991073925bbd7ba3edafdc397` |
| `simon128.srel` | 1 | 8,835 | `a020acc5816fa06abc0acfe3616a967b9e1a22139d7d8d963cc79b03c534944e` |
| `keccak.srel` | 1 | 13,809 | `b45113dac2f2b1e7cc6a6a09ef56b426e8e94e0707fffc0064cc873eb51b33e9` |
| `rv64im.srel` | 42 | 15,363 | `c8be81c1c6229b3071d6b48714495453fb93eb8e9fc7c5164edc37038bb216f2` |
| `osaka_evm.srel` | 19 | 339,720 | `4465c76493c675c6af825074befeb558cc609dbc5c08451adcdf9bd3ffede80b` |

## Relation layouts

Forward opcode `6` is `PopCount`. It encodes a one-byte arity, a little-endian
`u32` first destination and one little-endian `u32` per input. The outputs
are consecutive, least significant bit first. Arities 1 through 15 write four
bits and 16 through 31 write five. Inputs may repeat. `Builder::popcount`
adds one ordinary linear row with input coefficients +1 and output
coefficients −1, −2, −4, −8 and, for five outputs, −16. Its carry-save
temporaries stay outside the relation and the commitment.

Weighted rows allow shifts through 45. Folded verification checks each
linear row at the actual column count K and requires
`sum(abs(coefficient)) * K * 127 < P60 / 2` after applying shifts.


SHA-256 and BLAKE3 use 768 input hints and 256 public output bits. The compact Lean cones have 20,272 and 15,472 witness slots. The SREL lowering follows the Rust weighted schedule, including 73 and 264 reusable scratch planes respectively. SHA-256 shares four carries and a low word across the two branches. The last round incorporates the chaining words directly into the two output equations. BLAKE3 combines the last diagonal rotation and the output XOR into one three-input parity. Row tag 2 checks that an integer affine expression is a bit. Tag 3 checks an integer zero equation with a power-of-two shift in the high byte of each wire index. Rotated XORs can therefore feed additions without committing every intermediate parity. The emitter checks the schedules against the word models. The Rust tests check independent known answers and mutate outputs, carries and overflow digits.

Row tag 4 requires two Boolean integer forms and checks that their product equals the output form. Encode the output terms first, then byte 4, then the left and right terms. Each list starts with a little-endian `u16` count followed by pairs of a little-endian `u32` wire and a signed byte coefficient. Unlike tag 3, every index is unshifted. The cone checks the two factors, the output and the parity of the factors after subtracting twice the output. Literal wires and their complements already have bit checks. With a literal factor the remaining input check and the parity check suffice.

SIMON uses one affine bit check per round bit. Its sum and carry recover the keyed product, and the final two rounds write the two public words directly.

The Lean `keccak.srel` fixture uses 24 linked round rows per permutation. Each row takes 1,600 state hints, 24 selector bits and 10 clock bits. It links 1,600 masked state bits and five phase bits. Select this directory with `SPLIFF_SREL_DIR` to use it for public hash batches. The application and ML-DSA use a Rust-built, unlinked 102,724-wire permutation row by default. Output wires start at 2 and input wires at 1602.

For each internal round boundary write `x` for the first χ bit with ι applied, `y,z` for its neighbors and `D` for the next θ adjustment. A single carry `m` and the next θ bit `w` give the product equation `w + 2m − x − D = (1 − y)z`. Five such bits in a column have parity `C XOR D`, where `C` is the column parity before θ. Thus `sum(w) + (1 − D) + 1 = C + 2q₀ + 4q₁`. Solving for the fifth bit leaves four stored bits, five carries, two quotient bits, C and the carry for D. This costs 13 wires per column. The total is `3,204 + 2,240 + 23 × 320 × 13 + 1,600` including ports, constants, scratch, the initial θ and the final χ carries. The first θ stores two quotient bits per column and checks the virtual parity with an affine bit row. A full panel adds 55,040 virtual rows.

The RV64IM fixture matches `rv64im::execute("sha256", 7000)` byte for byte. Lean builds the schedule for this image independently. The 42 tables include retirement, registers, RAM, 38 instruction kernels and the public exit. The decoded program ROM fixes the operands and immediates. Logic uses bit equations, and 22 immediate shift kernels check their amounts and rewire their operands. Strided links bind repeated register accesses and kernel routes. A store range check protects every image byte. Twist splits each 64-bit cell across two lanes. A separate counter ties its physical order to Hotwire. The exit binds the image digest, PC, 32 registers and 32 bytes of output. Other [guests and trace lengths](../crates/spliff-apps/guest/README.md) use their own keys. This SHA-256 prefix uses no M instructions. The general Rust multiplier has its own tests and the Lean mul-add-XOR circuit has a separate regression in the emitter.

The Osaka file contains the 19 local templates from `allOsakaZkEvmTables` and the opcode ROM. Emission checks the 28 channel widths and both directions, the public input layout, three polynomial ports and all inactive rows. The application loads the six templates used directly by the replay, specializes the other streams from execution and adds block-specific memory and clock links. The resulting block has its own verification key. REVM still checks consensus rules. The template file alone does not attest to a block or enforce the original cross-table bus argument.

The two recorded public statements retain their historical configuration ID. The application pins that ID and the compiled template key together. A deliberate change of templates requires reviewing both the application pin and the exact file size and SHA-256 pin in the publication audit. All files receive the full private-marker scan.
