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
| `sha256.srel` | 1 | 20,562 | `4ee378dc2d40a9077ecf3333e7a200543421f54c0d08eb2ff717c71d04762d97` |
| `blake3.srel` | 1 | 16,090 | `5d0846f88c5a38cf04a30d2f886d3224edf122d3d01bfc9bce34de390e6dc960` |
| `simon128.srel` | 1 | 15,457 | `d72395d398f0df56eba5c52e013332de74cc47895fcc99209e027e937611ae4d` |
| `keccak.srel` | 1 | 18,997 | `d240f80f8e0720d2caf8395ddedfd49308362561acdbf42313ffd29e1f8dd27b` |
| `rv64im.srel` | 42 | 16,493 | `c5399783f588669bb1d1b345a5c670cd1463f928fa458133e42e9c715d8a52c0` |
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


SHA-256 and BLAKE3 use 768 input hints and 256 public output bits. The compact Lean cones have 20,272 and 15,472 witness slots. The SREL lowering follows the Rust weighted schedule, including 104 and 264 reusable scratch planes respectively. Row tag 2 checks that an integer affine expression is a bit. Tag 3 checks an integer zero equation with a power-of-two shift in the high byte of each wire index. Rotated XORs can therefore feed additions without committing every intermediate parity. The emitter checks the schedules against the word models. The Rust tests check independent known answers and mutate outputs, carries and overflow digits.

Row tag 4 requires two Boolean integer forms and checks that their product equals the output form. Encode the output terms first, then byte 4, then the left and right terms. Each list starts with a little-endian `u16` count followed by pairs of a little-endian `u32` wire and a signed byte coefficient. Unlike tag 3, every index is unshifted. The cone checks the two factors, the output and the parity of the factors after subtracting twice the output. Literal wires and their complements already have bit checks. With a literal factor the remaining input check and the parity check suffice.

The Lean `keccak.srel` fixture uses 24 linked round rows per permutation. Select this directory with `SPLIFF_SREL_DIR` to use it for public hash batches. The application and ML-DSA use a Rust-built, unlinked 103,047-wire permutation row by default. Output wires start at 2 and input wires at 1602.

For each internal round boundary write `x` for the first χ bit with ι applied, `y,z` for its neighbors and `D` for the next θ adjustment. A single carry `m` and the next θ bit `w` give the product equation `w + 2m − x − D = (1 − y)z`. Five such bits in a column have parity `C XOR D`, where `C` is the column parity before θ. Thus `sum(w) + (1 − D) + 1 = C + 2q₀ + 4q₁`. Solving for the fifth bit leaves four stored bits, five carries, two quotient bits, C and the carry for D. This costs 13 wires per column. The total is `3,207 + 2,560 + 23 × 320 × 13 + 1,600` including ports, constants, scratch, the initial θ and the final χ carries. A full panel adds 54,720 virtual rows.

The RV64IM fixture matches `rv64im::execute("sha256", 7000)` byte for byte. Lean builds the schedule for this image independently. The 42 tables include retirement, registers, RAM, 38 instruction kernels and the public exit. The decoded program ROM fixes the operands and immediates. Logic uses bit equations, and 22 immediate shift kernels check their amounts and rewire their operands. This prefix needs no byte ROM. Twist splits each 64-bit cell across two lanes. A separate counter ties its physical order to Hotwire. The exit binds the image digest, PC, 32 registers and 32 bytes of output. Other [guests and trace lengths](../crates/spliff-apps/guest/README.md) use their own keys. This SHA-256 prefix uses no M instructions. The general Rust multiplier has its own tests and the Lean mul-add-XOR circuit has a separate regression in the emitter.

The Osaka file contains the 19 local templates from `allOsakaZkEvmTables` and the opcode ROM. Emission checks the 28 channel widths and both directions, the public input layout, three polynomial ports and all inactive rows. The application loads the six templates used directly by the replay, specializes the other streams from execution and adds block-specific memory and clock links. The resulting block has its own verification key. REVM still checks consensus rules. The template file alone does not attest to a block or enforce the original cross-table bus argument.

The two recorded public statements retain their historical configuration ID. The application pins that ID and the compiled template key together. A deliberate change of templates requires reviewing both the application pin and the exact file size and SHA-256 pin in the publication audit. All files receive the full private-marker scan.
