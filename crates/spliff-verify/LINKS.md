# Linked SREL statements

For a standalone receipt use `spliff_prover::try_prove_relation` and
`VerifierKey::verify`. Supply the expected relation and the public
statement. The [SPLF60 v2 verifier](README.md) handles the standalone
column tags without replay. A link claim can enter the opening in two ways.

| SPLF60 path | How the verifier binds the link claim |
| --- | --- |
| Direct, `columns = 1` | Transpose the claim into linear equations on the committed row bits and link pads. The link transcript is sent under those pads. |
| Folded, `columns = 3` | Bind the partial evaluations to the committed folded matrix through the PCS opening. The first tree root commits the link pads. |

Both routes use the masked link session. `VerifierKey::verify_hiding`
checks the proof and terminal profile on either route.

The prover uses a standalone fold for large linked jobs, including an RV64IM
run with 65,536 retirements. Both the linked RV64IM example and the unlinked
65,536-row SHA-256 example return `needs_replay() == false`.

## Field and encoding

Hotwire, Shout and Twist use the same field as the folded Gram and PCS
checks, E4 = F_p[T]/(T⁴ − ζ₁₆) with p = 2⁶⁰ − 399. Each message has
four canonical residues. The transcript absorbs 32 bytes per value.
SPLF60 packs two 60-bit residues in 15 bytes, so each E4 costs 30 bytes
on the wire. A pair of Slot8 containers holds four E4 messages. Direct
proofs zero-pad the last link pair before the matrix rounds. Folded
proofs continue with the next E4 message and pad only at the end.

Regenerate receipts containing the former Slot8 link messages. SPLF60
keeps its outer header and separates nonlinear links with the
`links/e4/v1` transcript label for clear links and `links/e4/hiding/v1`
for hiding ones. Direct row links use `pm60/row-links/e4/v2`.
The explicit format uses SPLL60 version 2.

With fresh uniform interactive challenges, the [sumcheck error bound
(Proposition 4.1)](https://people.cs.georgetown.edu/jthaler/ProofsArgsAndZK.pdf#page=37)
for r rounds of individual degree at most d is r d / p⁴. For example,
25 rounds of degree 12 contribute at most 300 / p⁴ < 2⁻²³¹. Each index,
address, time and explicit projection round contributes at most 2 / p⁴.
The row degree depends on the largest number of factors in a term.

For any standalone SPLF60 receipt, the [wire decoder](../spliff-core/src/wire.rs)
reads a u16 count of pairs. Each [link sumcheck round](src/links/protocol.rs)
of degree d consumes d + 1 E4 values from those pairs. Thus the sum of
the individual round degrees across all link sumchecks is at most
4 × 65,535. The union bound on their interactive reduction error is
262,140 / p⁴ < 2⁻²²², even if the entire message budget went to links.
For explicit SPLL60 use the actual sum of degrees, since its parser
has no such pair count. Batching, the integer fold, commitment binding
and Fiat–Shamir require separate analysis.

## Direct and folded openings

In the direct layout, K is one. Each table begins immediately after the
last active row of its predecessor. Its coordinate count is
`active_rows * num_wires`. Every pointer chunk gets a one-hot equation,
including chunks declared only on a port. Zero- and one-chunk Shout
descriptors declare a pointer and carry no value columns: a descriptor
with values and fewer than two chunks is rejected. The relation states
such a lookup as linear equations on the active wire or indicators.
Nonlinear links run the hiding transcript below and reduce to one E4
equation on the committed rows and pads. Its four base-field coordinates
become four linear equations in the same matrix sumcheck. The prover and
verifier use the same checked layout throughout.

In a standalone fold, a common panel width K lets the tables share column
weights. The prover commits to PM60 block images before the tensor Bin1
projection challenge. Multi-chunk Shout, Twist and Hotwire claims reduce
to one E4 partial per column. The verifier checks these partials against
the folded response in the batched E4 checks, alongside the linear ports,
Gram equation and commitment tree. The recursive opening ends at the
[three-tie terminal](TERMINAL.md). The terminal column count is independent
of K.

The experimental CPU K=1024 fold applies to linked PM60 proofs with
more than 512 rows in at least one table. The verifier identifies the
schedule from the panel count, validates every table count, and uses a
distinct `folded/hiding/v6/k1024` transcript domain. The normal K cap remains
128 for both ordinary folds and explicit responses.

The optional `SPLIFF-APP\x01` trailer follows the dense public bits.
The shared statement check matches the relation name and all active
row counts. A linked relation must carry the trailer.

## Hiding link transcript

A direct receipt sends no link value that depends on the witness without
a pad. The pads are E4 elements committed by the terminal root: sixteen
coordinates each, placed after the witness rows, four centered 15-bit
digits per base-field coefficient of a residue drawn below p by
rejection. The root is absorbed before the first link challenge. The
number of pads depends on the relation and the row counts only
(`links::protocol::pad_count`, a run of the verifier's schedule with no
messages).

| Message | Clear transcript | Hiding transcript |
| --- | --- | --- |
| Claimed read (Shout column, Twist value, operand) | v | v + pad |
| Round of a sumcheck over n variables, degree d | q(0), …, q(d) | q + A + g on the same grid |
| Final evaluations at the sumcheck point | each v | (1 − x) v + x pad, after one more round with coin x |
| Column partial | z | z + pad |

The round mask comes from G = c₀ + Σᵢ 2^(i−n+1) gᵢ(Xᵢ). Each gᵢ is
u(1 − 2X) + Σ_{k≥2} v_k X(X − 1)X^(k−2) with d fresh pads, so it sums
to zero on {0, 1} and spans every such polynomial of degree d. The
constant pad c₀ hides the claimed sum, which is itself a combination
of hidden reads. The first message is uniform. Each later one is
uniform among the polynomials that continue the previous round.

The verifier never multiplies two hidden values. Where the clear
protocol does (the access and prefix evaluations after the Twist time
rounds, the histogram and memory value of an operand read, the factors
of a row term), the summand gets one more variable X: every witness
factor f becomes (1 − X) f + X pad and the term is multiplied by
1 − X. The Boolean sum is unchanged, the degree rises by one in that
round only, and at the coin x ≠ 0 each sent factor is uniform. The
product is then taken on the sent values. For an operand read the
histogram at the index point becomes a row claim of its own with a
fresh coefficient, so no row term carries a hidden coefficient.

What the verifier cannot check on sent values is linear in the pads
with public coefficients: the first-round sum of each sumcheck, the
final value of each masked sumcheck, and the equality of the batched
factor evaluations with the column partial. `hiding::Ledger` batches
these equations as they arise, each with a coin drawn after the
messages that fix it. The direct verifier adds the tie of the partial
to the committed rows and puts the single resulting E4 equation into
the matrix as four rows. The masked matrix sumcheck and the terminal
opening then cover the pads exactly as they cover the witness bits.

Soundness is that of the clear transcript on f + G: the pads are fixed
by the root before every coin, each added round contributes (d + 1) / p⁴,
and a failing equation survives the batch with probability at most
1 / p⁴ per equation. Given uniform pads, the link messages of a receipt
have the same distribution for every witness of the statement. What
remains is the hiding of the root and of the terminal opening, as for a
direct receipt without links ([TERMINAL.md](TERMINAL.md)).

Folded receipts still run the clear transcript. Their tree commitments
are deterministic in the witness, so pads on the link messages alone
would hide nothing there. `links::protocol::links_hiding` with a
committed pad segment is the entry point for a hiding folded format.

## Explicit SPLL60 responses

`spliff_prover::links::prove` and `spliff_verify::links::verify_explicit`
implement a separate public Stage-1 format. The checker requires an
unbound key, a linked relation and the statement. SPLL60 has its own
magic, parser and size costs. It has no PM60 profile.

**Use public fixtures only.** The explicit prover sends raw projections,
folded wires and virtual evaluations. These can reveal the witness.
Neither zero-skipping policy masks the data. Sparse memory accesses also
involve data-dependent indexing. The explicit prover excludes both
routed Qwen tensor profiles.

### Explicit matrix and transcript

Write a logical row as `p*K + a`. The common arity is the smaller of 128
and the next power of two of the largest active count. Stack the physical
wires of each panel p of each table vertically into column a of W. Write M
for the resulting physical column height. Column zero of the wire schema
is the fixed zero wire and wire one is the active indicator. The last
panel's unused columns have all wires zero. The verifier checks the folded
active mask explicitly. In mixed panels it includes both b and active − b
in the Boolean rows for each bit b, forcing padding bits to zero.

The transcript binds the canonical SREL digest, statement and ordered
active counts. The explicit prover then proceeds in four steps.

1. Commit each complete column under the shared B4 matrix over both primes.
   Draw two Bin1 matrices after binding the images.
2. Send the projections Y and the lower triangle of one integer Gram
   matrix G. The popcounts include all tables and panels. Each physical bit,
   affine bit and the two Boolean forms f and a+b−2f for f=ab contribute
   to G. One-hot sums and unary ROMs contribute no extra Gram rows.
3. Run the link protocol below, ending in one linear form on the stacked
   rows. Send its K partial evaluations before drawing any column weights.
4. Sample the shared K × 18 matrix Alpha by rejecting 255 and subtracting
   127 from each remaining byte. Send Z = W Alpha. Check the response and
   projection norms, B4 images, the linear and full symmetric Gram identities, all ports and every
   partial-evaluation tie. The projection product sumcheck uses fresh
   coins after Z. A purely linear link set uses direct integer products
   for that check and has no sumcheck rounds.

All integers in the explicit receipt are little-endian. In order, the
fields are the eight-byte `SPLL60\x02\x00` magic, two 32-byte digests
(key and statement), one u64 count per table, K B4 images of 3072 u32
residues, 256 signed i32 projections per column, K(K+1)/2 Gram entries,
link messages, 18 signed i16 responses per physical coordinate and
any projection messages. Each E4 is four
canonical u64 residues (32 bytes). Message dimensions come from the relation and
counts. The reader rejects truncation, excess data and out-of-range entries.

An explicit Gram entry is four bytes when the public cone row count fits
in a u32 and eight bytes otherwise. The count includes a complement for
each physical wire in the last panel of each partial table. Standalone
folded proofs instead commit four centered base-32768 planes per Gram
entry in `X_YGZ`. They include complements in all panels of a partial
table. The folded count must stay below `P60 / 2`. Limits on active rows,
projection coordinates and PCS layer sizes apply independently.

## Link equations

Chunk order and round order are least significant first. Every declared
chunk, including pointer chunks absent from the table's own list, gets
a port equation. Its folded sum equals the folded active wire.
At K ≤ 128 and width ≤ 8 the absolute residual is at most 257 × 128 × 127.

The index sumcheck combines the cycle histogram with the prefix indicator,
the two adjacent-state weights, multi-chunk ROMs and virtual operand reads.
The shifted equality recurrence drops overflow and omits the edge beyond
the last active cycle. Adjacency alone leaves the two endpoints free.
Fixed wire bindings can additionally pin rows, copy limbs between them,
and bind physical operands to Shout or Twist evaluations. In the
[RV64IM rollup](../spliff-apps/guest/README.md), each Hotwire
cycle represents a full compiled invocation. Public height pins align
the order with the Twist accessors. The retirement benchmarks use
separate RAM and byte rows that do not advance the clock. Each M
instruction checks its product on the instruction row itself.

Twist is zero-initialized and ordered by accessor row. A query reads before
the current increment. Each address round groups by the remaining high
address and accumulates earlier writes in two prefix sums. No array is
allocated over the address universe. After the address rounds a time
sumcheck reduces the read to an access MLE and a prefix MLE. The latter
uses the public multilinear extension of strict less-than. Padded times
retain the final memory prefix but have no access. Offsets within one
aligned window share the upper pointer chunks. In the descriptor-per-lane
representation, the descriptor selects the word of a block. For a single
base memory descriptor the offset shifts the low chunk, and a linear
port excludes addresses that would carry across its window.

The row sumcheck combines all these terminal claims. Short tables use a
zero corner for extra coordinates. Small indicator forms use delayed
binding on packed bit planes for the first three coordinates when the
table is large enough. Each byte selects a subset of the low-coordinate
equality weights. Subsequent rounds fold dense E4 columns. The prover
uses the integer interpolation grid from zero through the individual
degree. The verifier absorbs each complete round before sampling its coin.

After binding the terminal factor values, fresh coefficients combine their
linear forms across all tables. The low log K coordinates select the
column. The remaining coordinates and the combined forms define a vector
h on the M physical rows. The verifier checks the claimed evaluation
against the K values z[a] = hᵀ W[:,a]. The explicit verifier checks
hᵀ Z = zᵀ Alpha directly. The folded verifier batches this identity into
the PCS opening as hᵀ Z β = zᵀ Alpha β, with fresh E4 weights β.
The panel and wire weights form one outer product per table. Only
live panels contribute. Each column sends a single E4 partial regardless
of the number of tables and read ports.

### Physical consumers of virtual reads

The Rust and Lean SREL codecs use Hotwire tag 1 for the original region
and virtual-read lists. Tag 2 appends a nonempty vector of `WireLink`
bindings. A port specifies the table, physical row and first bit. Copies
and constants are checked in little-endian limbs of at most 32 bits.
Each limb gets a fresh coefficient after the virtual evaluations have
entered the transcript. At 1,024 or more fixed limbs the verifier draws
them in key order from one domain-separated BLAKE3 XOF. Interleaved
read and product bindings retain their own challenge labels.
For tall tables, a shared wire range uses one
public polynomial of weighted row selectors. Short tables use one
linear form per row.

Every multi-chunk Shout column needs a `Rom` consumer and every Twist
space needs a `Memory` consumer for its value before each increment.
Every virtual read needs a `Virtual` binding (tag 6). The codec stores
the read index (u32), destination port and width (u16). The port must
start at row zero of the source table. Its wire range applies to every
active row. The verifier reuses the evaluation at the original random
row point and batches the physical limb equality into the row sumcheck.

All three read bindings consume unsigned limbs of 1 to 32 bits. A ROM
entry must fit every bound consumer. Twist increments are interpreted
modulo PM60, so the frontend must enforce integer bounds and carries.

`Product` (binding tag 4) checks an unsigned product on every row of
one table. Its two inputs have positive widths m and n. The output
has m+n bits, with m+n ≤ 59. Both sides are below the link prime,
so their equality in PM60 implies exact integer equality. The Rust and
Lean codecs store the table index (u16), three starting wires (u32)
and the two input widths (u8), in that order.

The multiplication table factors into the two unsigned input values.
The row sumcheck batches a fresh multiple of
`sum_u eq(tau,u) (A(u) B(u) - P(u))` for each binding. Here u ranges
over Boolean row indices and padding contributes zero. The degree is
at most three in each variable. Both inputs and the result enter the
same final opening as the other links. This avoids materializing a
public multiplication table or committing any address digits.

## Explicit verification cost and tests

The Kestrel evaluator uses J2 (I ⊗ J1) with independent 256-row Bin1
matrices and a balanced power-of-two split. It evaluates the transpose
MLE in O(256 × (n1 + n2)) with n1 × n2 = 256 times the padded height.
This is O(√M) for the projection polynomial. Reading Z, checking the
Gram and B4 equations and evaluating the folded response still cost
linear work in M. Public ROM evaluation scans each public ROM column.
The verifier splits the address into low and high parts. A 16-bit ROM
uses two 256-element equality tables. Each block accumulates up to 256
products of canonical residues in a u128 per limb, then multiplies its
E4 result by the high address weight. The cycle and comparison weights
take logarithmic verifier work.
For fixed descriptor widths the prover uses linear storage and sparse
Twist costs O(N log A) for N accesses and address space size A.
The explicit prover materializes W and runs on the CPU.

Run the scoped checks from the workspace root.

```sh
cargo test --release -p spliff-verify --lib links::
cargo test --release -p spliff-prover --lib links::
cargo test --release -p spliff-prover --test roundtrip linked_three_cycles
cargo test --release -p spliff-prover --test fusion -- --nocapture --test-threads=1
```
