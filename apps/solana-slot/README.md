# Solana slot witness and standalone packed-row proofs

**The standalone verifier checks FastFinal signatures, ledger openings and private row equations. Full execution remains unproved.** A successful `verify_slot` reports `verified = signed_ledger_bls_and_packed_rows`, `execution_proven = false` and `bls_proven = true`. Read `same_slot_finality` and the actual certificate targets before interpreting the BLS result. Only 482658242 has a certificate for its own block in these captures. Do not use this harness to authorize a bank transition.

**Pass 6 emits `SLDGR` version 5 at 173,730 and 178,586 bytes, down from 253,482 and 261,558. It misses both targets: 110,000 bytes and 30 ms.** Under the current libspliff hop layout the R36 cascade alone needs about 126,000 bytes, and the verifier streams 1.5 to 1.8 GiB of public key. Version 5 adds private shred inclusion rows, Edwards canonical-range rows and CPI permission rows to the standalone relation. A separate 193-byte header accompanies each proof. See the [wire breakdown](#opening-and-limits), [verification scope](#standalone-wire-and-trust-boundary) and [measurements](#measured-results).

**Pass 7 changed no proof format and met neither target.** Rebuilt against the current libspliff headers, the files are 173,718 and 178,625 bytes and the median verifier times were 466 and 338 ms on a heavily loaded machine. Three requested changes were examined and [not made](#pass-7-three-requested-changes-that-were-not-made): a periodic first key (it would stop binding the witness), a leaf below 110,000 bytes (the hop layout cannot reach it) and `execution_proven = true` (step rows alone would not make it true).

## Run both captures

From this directory, use Apple silicon, Xcode with Metal 4 support, Rust with Cargo, Python 3.12 or newer, and GMP. The Makefile obtains the GMP prefix from Homebrew. Override it with `GMP_PREFIX` if necessary. The build uses [libspliff](../../prover/libspliff), the [Apple paired opening](../../prover/apple-metal), the repository's [BLAKE3 sources](../../third_party/blake3), and the descriptors in [cones](cones).

```sh
export PYTHONDONTWRITEBYTECODE=1
make
export SOLCAP_DIR=/path/to/solcap-mainnet
target/release/prove_slot --slot 482653434 --warm 3 --out build/output
target/release/prove_slot --slot 482658242 --require-finality --warm 3 --out build/output
env -u SOLCAP_DIR target/release/verify_slot build/output/482653434.header build/output/482653434.spliff
env -u SOLCAP_DIR target/release/verify_slot build/output/482658242.header build/output/482658242.spliff
```

Run `prove_slot` from this directory. Use `--self-check` or `SLOT_SELF_CHECK=1` to enable CPU parity checks. Both default to off. `SLOT_ACCELERATE=1` moves a share of the Bin1 projection to Accelerate, as described [below](#committed-layout-and-checks). `SLOT_PROFILE=1` prints phase timings on stderr. Omitting `--out` runs the private checks only. Each successful output iteration replaces that slot's pair of files. `verify_slot` accepts exactly two paths and can run from an empty directory. `make clean` removes all of `build/` and `target/`, including benchmark output and Cargo binaries. Save any files you want to keep outside those trees first.

The capture root must have this layout for each slot number `N`.

```text
block-N/block-N.blockctx
block-N/block-N.wire
block-N/block-N.entries
block-N/block-N.footer
block-N/block-N.footer.json
block-N/banks/block-N.bank
blocks/shreds-N.bin
```

The SBNK journal supplies account preimages, postimages and lattice checkpoints. A successor shred file in `blocks/` is checked automatically when present. No account data, ELF binaries or shred files are bundled. The public epoch table and one FastFinal test vector are included. This is a two-capture harness with pinned leader keys, epoch registry and [execution evidence](evidence.tsv). It accepts the observed chained 0x96 data-shred layout and counts FEC sets from the input length.

[stage.py](stage.py) verifies SHA-256 digests of pinned crate archives, preferring the local Cargo cache. It instruments scratch copies of LiteSVM, solana-sbpf, solana-program-runtime, solana-address and the portable BLAKE3 implementation. It also stages blst headers. Cargo resolves the remaining packages with the lockfile. All scratch sources and binaries go under `build/` and `target/`. Run `make` before invoking Cargo directly. The [Lean sources and generation instructions](lean/README.md) are maintained separately. The prover checks descriptor digests from the compiled manifest at startup.

## Observed execution

| Metric | 482653434 | 482658242 |
|---|---:|---:|
| Transactions | 557 | 533 |
| Successful / failed | 456 / 101 | 225 / 308 |
| Ed25519 signatures | 949 | 554 |
| Entries with transactions + final tick | 541 + 1 | 488 + 1 |
| Data shreds / FEC sets | 768 / 24 | 896 / 28 |
| Distinct invoked program text images | 106 | 106 |
| sBPF v0 / v3 calls | 2,644 / 316 | 832 / 465 |
| Fetched instructions | 25,626,941 | 7,650,624 |
| Inner instructions | 872 | 651 |
| Compute units | 30,752,086 | 10,498,547 |
| Journal changes / transaction-writable matches | 1,452 / 808 | 1,337 / 692 |

The reconstructed bank hashes equal the footer values. The per-transaction results, fees, compute consumption, inner instructions and sorted final account state also match the reference Agave digest for each slot.

| Slot | Bank hash |
|---|---|
| 482653434 | `cd9868f8c802f77aaeb5ae5e5f74f3c6a3be478c1ee1ac33be69e57e0c19b1c2` |
| 482658242 | `0bf66969456272121b4b5c842a533c4e59c75514936a5285ad9ebc89e3a11c12` |

## Certificate targets

An included fast-finality certificate signs a prior block ID. The JSON fields `finality.carried` and `finality.same_slot` keep these claims separate. A null value means the capture supplied no checked certificate for that requested block. Use `--require-finality` to fail in that case.

| Certificate carried by | Signed slot | Signers out of 644 | Signed stake |
|---|---:|---:|---:|
| 482653434 | 482653432 | 445 | 335478916534903152 |
| 482658242 | 482658241 | 424 | 332674805355176873 |
| 482658243 | 482658242 | 426 | 332689016787409690 |

The total stake is 415802597850760614. Both binaries require the FastFinal four-fifths stake threshold, which exceeds two thirds. The additional 960 data shreds for 482658243 authenticate the successor and its parent link. Its certificate signs the computed ID of 482658242. A later certificate covering 482653434 was absent. The current strict path expects an immediate successor that names the requested block as its parent and signs its exact slot and ID.

[epoch-1117.bin](epoch-1117.bin) contains the last 644 × 121 bytes of the two SOLCAP01 footers, identical across captures. [build.rs](build.rs) checks the full registry hash for epoch 1117 and shred version 50093, rejects duplicate identities, vote accounts and keys, and validates canonical compressed G1 keys with blst. The build sorts by decreasing stake with the compressed key as the tie breaker. For each group of four ranks it precomputes the stake sum and uncompressed G1 sum for the 15 nonempty subsets. The verifier selects one entry per nonzero bitmap nibble and counts the original set bits. The current and successor ledger checks run concurrently with the opening. The registry is a trust anchor for key ownership and proof of possession. There is no dynamic validator-set update proof.

[verify.rs](verify.rs) decodes the canonical rank bitmap and sums stake with checked arithmetic. Each selected key enters the G1 aggregate once. The verifier checks the 96-byte G2 signature with the proof-of-possession domain over the vote tag, voted slot, voted block ID and shred version. The successor must name the requested slot and block as parent and certify that exact target. A carried certificate by itself only authenticates the earlier target.

## What runs during proving

- [ledger.rs](ledger.rs) opens each data-shred leaf through six truncated Merkle siblings, verifies the leader signature on each FEC root, checks the chain and reconstructs the block ID. It compares reassembled bytes to the wire and entry sidecars, checks canonical serialization and recomputes signature Merkle mixins and PoH through the tick.
- [execution.rs](execution.rs) schedules conflict-free waves using the sanitized read and write sets in ledger order. A 12-worker Rayon pool overlaps LiteSVM, signature verification, certificate arithmetic and bank processing. Sanitization runs in parallel. Warm waves schedule the longest prior traces first and restore ledger order before commit. Each transaction runs once per iteration. A fee hook records the actual payer debit. Both outcomes require sufficient funds and exact addition without overflow. Failed payers, readonly accounts and rollback snapshots are checked at commit, allowing runtime durable-nonce handling.
- [observe.rs](observe.rs) records 16-byte fetches, 32-byte arithmetic records and 16-byte memory accesses in transaction-owned shared Metal buffers. A worker borrows a recorder across nested calls. The capture hook recomputes jump decisions from live 32- or 64-bit operands and the signed offset. Buffers grow on demand and retain capacity across iterations. They never wrap over live events. Each relocated executable caches its decoded instructions after comparing the encoding to its text. Thread-local paged memory tracks overlapping byte accesses until a syscall or VM boundary. The VM supplies the first value read in each interval.
- [bank.rs](bank.rs) checks preimages against captured accounts, regenerates the 2,048-byte BLAKE3 XOF contributions, verifies wrapping lattice updates and recomputes the bank hash. The prover checks transaction-writable accounts against the journal and verifies untouched VM state. Protocol changes outside transaction writes still depend on the supplied journal.
- [finality.rs](finality.rs) checks the epoch registry against the context and a pinned hash. It validates the canonical signer bitmap, stake, subgroup membership and BLS signature with blst. [pairing.cpp](pairing.cpp) separately evaluates the selected G1 sum, two-term Miller loop and final exponentiation. Hash-to-curve and point validation use blst on the prover.

### Committed layout and checks

[device.hpp](device.hpp) and [kernels.metal](kernels.metal) generate a single 65,536-row table indexed by `(a << 8) | b`. It contains AND, OR, XOR, nine-bit ADD, LT, SHL and SHR. Arithmetic uses byte carries or borrows. Shifts route whole bytes before combining adjacent byte shifts. A second device pass counts request keys directly from operands. The prover compares the request multiplicities to the ALU and shift multiplicities through a fractional-sum tree over the cubic extension of the field of order 2⁶¹ − 1.

[packed.hpp](packed.hpp) encodes common step transitions in two bits, with explicit records for exceptions. It also packs program texts and invocations, operands, guest memory deltas, MulDiv rows, CPI flags, SHA inputs and outputs, shred paths, Edwards points and BLAKE3 message blocks. Each section has a byte length followed by word-aligned data. GCD workers transpose each 256-word tile into 64 bit planes directly in shared memory. A plane occupies one 256-bit ring. This removes the LZ4 encode, decode and comparison pass. It retains the step selectors and variable-length integer encoding. SHA chains are sorted as intact units before packing so the order of parallel hash calls cannot change their encoding. These streams are committed as inputs. Expanded BLAKE3 states and all intermediate gate values are not included in the bit count.

[device_cone.hpp](device_cone.hpp) evaluates the BLS remainder, fee, Edwards canonicality, Votor selection and terminal stake descriptors directly into the packed witness and virtual wires. Metal also checks the Mul384 polynomial identity from the committed limbs and biased carries. Other device kernels check the subwords, MulDiv limbs, step transitions, memory regions, CPI permissions, SHA-256 compression, shred routing, BLAKE3, lattice arithmetic and Edwards limb products. Host code supplies control flow, initial memory, signature verification and cryptographic inputs.

[main.mm](main.mm) uses 256 columns, 65,536 bits per block, rank seven and 18 signed folds. Each block has 14 secret rings and seven error rings, drawn from a fresh OS-seeded XOF with 128-bit CDT thresholds. Metal swizzles columns by block, skips all-zero rings before the butterfly, uses the difference of masked popcounts for Bin1 and skips the zero index of the 18-entry fold lookup. These branches depend on witness sparsity. The prover makes no constant-time claim.

[accelerate.hpp](accelerate.hpp) is an optional CPU share of that Bin1 projection. With `SLOT_ACCELERATE=1` the last 256 blocks go through `cblas_sgemm` while Metal covers the rest. Every operand is −1, 0 or 1 and a row has 65,536 terms, so the float32 sums are exact. Over eight iterations each on 482658242 under heavy load, the projection took 63.9 to 82.8 ms without the share and 64.3 to 73.6 ms with it. The difference is within the noise, so the share is off by default. It applies only to the local 65,536-bit blocks. The outer ternary projection in [slot_outer.hpp](slot_outer.hpp) has a different shape and stays on Metal.

For both CRT primes, the device checks every rank and frequency of all 18 folds, including the secret and error terms. The folded auxiliary kernel shares the noise fold between primes and uses two bounded accumulators per commitment word. [account_gkr.hpp](account_gkr.hpp) runs the large local fractional reductions on Metal and finishes small layers on the host. The local checks, including the masked V6/V7 sumcheck, run in both modes.

With `--self-check`, the prover additionally compares the first 64 instances of each descriptor, the first four B4 commitment and Bin1 blocks, and the first CDT and blinding block against the CPU. It checks the bit-plane round trip, the full local Gram matrix, both full 18-way folds, and all ranks and digit planes of the first outer commitment column. It also checks the rank of the R36 leaf blinding map in each of the eight field components. With `SLOT_ACCELERATE=1` it recomputes the Accelerate share on Metal and compares every output. The JSON flag is `native.self_check`.

### Standalone wire and trust boundary

[wire.rs](wire.rs) defines the **193-byte** public header. Fields appear in the following order. Integers are unsigned little-endian and each digest is 32 raw bytes.

| Byte offset | Field | Bytes |
|---:|---|---:|
| 0 | slot | 8 |
| 8 | parent_slot | 8 |
| 16 | parent_bank_hash | 32 |
| 48 | block_id | 32 |
| 80 | post_bank_hash | 32 |
| 112 | poh_hash | 32 |
| 144 | tx_count | 8 |
| 152 | cu_total | 8 |
| 160 | epoch_stake_root | 32 |
| 192 | has_same_slot_finality, 0 or 1 | 1 |

[write.rs](write.rs) emits `SLDGR` version 5. Earlier versions are rejected. The parser and writer use a 210,000-byte safety bound. The benchmark flags proofs of 110,000 bytes or more and median verifier times of 30 ms or more. After the eight-byte magic come one or two ledger records, the signature count, the public 2,048-byte pre- and post-state lattice checkpoints, then the packed-row proof. Each ledger record has the signed roots and four packet openings for the parent marker, footer, final tick and last packet. [verify.rs](verify.rs) checks each supplied root signature, those paths and their available chain links, the block ID, markers, both checkpoint bindings, certificate targets and BLS signatures. It checks the bank hash formula using the post-state lattice. Parent bank hashes and the SHA-256 hashes of the starting lattices are pinned for these two captures.

The public prefix, including the entire header, binds the Fiat–Shamir transcript. [slot_layout.hpp](slot_layout.hpp) fixes 256 columns of 142 or 97 blocks, respectively. The opening appends five blocks per column for the B4 values and 38 or 50 blocks for the shred rows, for 185 or 152 blocks per column. [outer.mm](outer.mm) and [opening.cpp](opening.cpp) compile the prover and verifier sides of [slot_outer.hpp](slot_outer.hpp). The CPU verifier can run from an empty working directory with `SOLCAP_DIR` unset. It needs no external descriptor, GPU, capture or SVM replay.

The standalone proof checks the following relations on privately committed rows.

- The first transaction rows are writable payer debits. Both outcomes require `after + fee = before` over the integers. Here `after` means the balance at fee collection. Non-payer frame rows require frozen balances on rollback or readonly access. The verifier transposes the emitted fee descriptor and restores the two private input checks that the public CONE1 encoding covers with ties.
- A 21-bit CU amount and an eight-bit signature count minus one for each transaction sum to the claimed CU and signature totals. The header count must match the capture profile.
- For each of the 65,536 byte keys, the two observed multiplicities must add to the request count. The verifier checks this dense table with random linear combinations. Account sends and receives are paired by account and version during proving. The opening compares all ten words in each aligned pair.
- Each of 1,024 lattice coordinates satisfies the net update from the pinned starting lattice to the signed bank's ending lattice. The preimage and postimage contributions are uncompressed 16-bit values. The signed carry, biased by 32,768, is committed before the random checks.
- Every data shred of the slot, 768 or 896 packets, has a private packet row. [shred_row.hpp](shred_row.hpp) pulls the SHA-256 and Merkle swap descriptors back through 17 leaf compressions and six path levels, and ties the result to the signed FEC root of the packet's set. The verifier pins the variant byte, slot, shred index, shred version, FEC set index, parent offset and last-in-slot flag. It ties each packet's chained root field to the preceding signed root, or to the authenticated chain value of the first packet. A private unary length selects the payload bytes.
- Each of the 3,480 or 2,502 committed Edwards y coordinates has the wires of the `ed25519_canon255` canonical-range descriptor. The verifier transposes that descriptor as it does the fee descriptor, with the same two restored input checks per row.
- Each of the 2,888 or 2,423 CPI permission records holds a parent and a child bit for two permissions. Two virtual rows equal parent minus child. They must be Boolean, which excludes a child permission the parent lacks.

### Folded B4 equations

[bridge.hpp](bridge.hpp) derives a signed block fold from the local transcript digest. For each column the prover folds the actual blinded B4 residues, transforms them back to coefficient order and adds the folded secrets, errors, residues and integer quotients to the outer witness. For each prime `p`, [bridge_row.hpp](bridge_row.hpp) pulls the following equation back through the public negacyclic keys at all seven ranks and all 256 coefficients.

```text
A_p W_fold + A'_p r_fold + e_fold = C_fold,p + p q_p
```

The two primes share the same signed block weights, secret and error. The row uses 16 signed bits per secret and error, 31 unsigned bits per residue and 30 signed bits per quotient. Given binary inputs the integer residual fits strictly within the 61-bit field. The prover computes the small quotient using the other prime. The verifier batches the coefficient equations with extension-field weights drawn after the column commitments. It checks the resulting equation through the same opening as the fee and lattice rows.

This ties the **committed aggregate** to the p61 columns. The file contains neither the individual B4 commitments nor a proof that hashing those commitments reproduces the local transcript digest. The verifier cannot replay the 18 separate local folds or establish how a prover chose the digest. Residues are bounded representatives modulo each prime. The equation does not impose a unique canonical representation or prove the noise distribution.

### Private fractional sumchecks

[lookup.hpp](lookup.hpp) constructs separate account-version and byte-table trees from W. This standalone argument has its own challenges derived after the first outer root. Each root has zero numerator and a denominator with a checked multiplicative inverse. Every layer reduces the fractional addition gate to two child evaluations. For coordinate `z` and running claim `t`, the wire carries the two free coefficients `d` and `q` of the cubic

```text
g(X) = ((1-z)(1-X) + zX) (t + (X-z)d + X(X-1)q).
```

This encoding enforces `g(0) + g(1) = t`. The two coefficients and the child evaluations are each masked with fresh field pads committed in the first root. The verifier keeps linear expressions in the hidden pads. A separate masked product sumcheck checks the gate products and root inverses. The last account and byte evaluations open against the corresponding column ranges with all 64 rotations. The verifier independently evaluates the padding selector and the public byte table. The two trees and their product check occupy 14,559 bytes on 482653434 and 15,341 bytes on 482658242. Each cubic-extension element uses 23 bytes, with one checked padding bit.

### Opening and limits

The Metal and CPU paths share [slot_outer.hpp](slot_outer.hpp). The outer relation still includes Bin1, the Gram matrix, 18 signed folds, the V6/V7 diagonal term, both masked lookup arguments and the limb-wise B4 aggregate. [packed_commit.hpp](packed_commit.hpp) runs the rank-20 packed NTT products in bounded batches. Each page assigns its own slice of the scratch buffer, so a batch that the GPU watchdog aborts under contention is dispatched again one page at a time. [stream_key.hpp](stream_key.hpp) streams the corresponding public matrices on the CPU, including phase matrices whose rows can end inside a page.

1. [tucked.hpp](tucked.hpp) commits the first three private p61 images and the pre- and post-sumcheck images of two native reductions. Each image uses ten balanced base-85 planes and 16 fresh blinding rings. Only a 1,728-byte R36 root is published at each of these seven points. The challenges depend on the preceding roots. Each native sumcheck carries its initial claim and two fields per round. The verifier reconstructs `g(1) = claim - g(0)`.
2. [slot_cascade.hpp](slot_cascade.hpp) puts the last native reduction directly into libspliff's three commitment sections. They bind the columns and mask before the sumcheck, the evaluations before the fold, and the folded digits and seven earlier images before the final linear combination. The p61 equations include the earlier claims against the private images. For each of the three coordinates the prover supplies an integer quotient and a chain of 60 radix-4 limbs. Five independent projections bind the carry equations and the R36 openings of those images. The native masks are already in this relation, so the separate generic cone-mask equation is empty.
3. [libspliff.hpp](../../prover/libspliff/include/spliff/libspliff.hpp) proves and verifies the remaining three hops over `R36 = F_q[X]/(X^64 + 1)`, `q = 2^36 - 303`. Each ring has eight components in `F_(q^8)`. The slot profile fixes widths 10, 7, 6 and column ranks 22, 20, 20. The [planar layout](../../prover/libspliff/include/spliff/cascade_tie.hpp) uses rank-6 flat roots, rank-8 inner block keys for the two-tier roots, and a rank-10 Libra root. It binds each hop's commitments and evaluations separately. The 47 outer rounds use 72 bytes each with the same endpoint elision.
4. All five rank-20 leaf columns have 36 blinding rings. The diagonal cancellation occupies two separate data rings. The self-check verifies that after reserving five blinding coordinates for the cross evaluations, the remaining 31 span all 20 commitment outputs in each component. Both paths check that the sampled leaf challenges are units. That check is a guard: `q ≡ 17 (mod 32)`, so by Lyubashevsky and Seiler (EUROCRYPT 2018, Corollary 1.2) every nonzero element of infinity norm below `q^(1/8)/√8 ≈ 8` is a unit, which covers ternary challenges and their differences. The verifier reconstructs the omitted diagonal entry and the Gaussian mask commitments and checks the 32-byte Schnorr digest over the transcript, `t_y` and the mask evaluations. [zk_gaussian.hpp](../../prover/libspliff/include/spliff/zk_gaussian.hpp) provides CDT-11 sampling, rejection and canonical Golomb–Rice coding. The prover checks `variance >= 144 * ||shift||²`. The verifier checks the infinity and squared Euclidean bounds, canonical residues, padding and exact end of file.

These are implementation parameters. They do not certify a 135-bit post-quantum security level for the composite protocol. The rank check concerns the linear map over the fields. It does not establish the distribution of the short blinders or prove zero knowledge.

The following sizes are from the timed version 5 files. The native section includes the 36-byte dimensions and digest, 20,160 bytes of early and section roots, both lookup transcripts and the native sumchecks. The fixed cascade bytes are the six hop roots (10,368), the 47 elided rounds (3,384), both sets of lifts (316), the five leaf commitments (28,800), the cross evaluations (7,164) and the challenge seed (32).

| Slot | Ledger prefix | Native section | Fixed cascade | Gaussian response | Total .spliff | Saved vs v4 |
|---|---:|---:|---:|---:|---:|---:|
| 482653434 | 7,980 | 38,895 | 50,064 | 76,791 | 173,730 | 79,752 |
| 482658242 | 12,432 | 39,677 | 50,064 | 76,413 | 178,586 | 82,972 |

The hop-zero inputs have 7,509 and 7,233 rings and the two leaf heights are 423 and 421 rings. The response costs about 22.7 bits per coefficient under the [shared codec](../../prover/libspliff/include/spliff/outer_pcs.hpp). The realized size varies with fresh randomness. The separate header is excluded in every row.

**Why 110,000 bytes is out of reach with this layout.** For an input of `n` rings and width `m`, the next input has at least

```text
2 (ceil(n/m) + 3) + 6 m (20 + 1) + 2 × 16 + 374
≥ 2 sqrt(252 n) + 412
```

rings. These terms count the folded digits, commitment and evaluation planes, root blinders and Libra bank in `PlanarStepInputLayout` and `PlanarLibraBankLayout`. The bound stays at least 1,734 after every hop, so further hops do not shrink the leaf. Each hop also costs 3,456 bytes of roots and 72 bytes per round. A search over hop widths 2 to 24 for one to five hops at these ranks, at the 181.5 bytes per response ring measured for version 4, puts the smallest cascade between 125,764 and 126,490 bytes for hop-zero inputs of 6,681 to 7,760 rings. That minimum is three hops of widths 10, 7, 6 with five leaf columns, the profile used here. Four hops cost about 600 bytes more and five hops about 3,600 more.

A single leaf column makes the response longer, not shorter: its height would be `1,908 + 17 + 36 = 1,961` rings, about 356,000 bytes. Each added column divides the height and publishes 20 more commitment rings (5,760 bytes), and the cross evaluations grow as `288 m² − 36` bytes. Five columns is the most that the margin `36 − rank − columns ≥ 11` in [tucked.hpp](tucked.hpp) allows. The Gaussian level cannot drop either. At the level-10 variance of 251,048,476,864 the library's `variance >= 144 * ||shift||²` check failed on 482658242, and it failed again at half that variance.

The cascade's 126,000 bytes exceed the target before the ledger prefix and native section are counted. Removing the 374-ring Libra bank from every hop input would lower the floor to about 1,083 rings and the totals to an estimated 143,000 and 148,000 bytes. The target needs a different leaf or commitment design in libspliff, which this pass did not change.

**Remaining execution obligations.** A prover could supply self-consistent fee rows, counters, account pairs, histograms and lattice contributions independently of the signed instructions. The private fractional sumchecks do not establish that the VM generated their leaves. The shred rows authenticate packet bytes under the signed roots, but no relation decodes those bytes into entries or transactions, so no fee, account or permission row is tied to them. The Edwards rows establish only the canonical range of the committed y coordinates. The CPI rows establish only that no committed child permission exceeds its parent.

The sBPF steps, memory accesses, MulDiv rows, SHA-256 and BLAKE3 inputs and Edwards points are committed as packed input streams. Metal kernels check their relations inside the prover. They are not in the standalone relation, because the wires of those descriptor instances are not committed. By the widths in [cones_manifest.tsv](cones/cones_manifest.tsv) and the instance counts of 482658242, committing them would take an estimated 21 Gbit against the 1.63 Gbit packed today, plus arguments that decode the packed streams into those instances. The local Metal LogUp-GKR transcript in [account_gkr.hpp](account_gkr.hpp) is bound to the private B4 digest and is not on the wire. The standalone account and byte trees are the separate masked sumchecks described [above](#private-fractional-sumchecks).

Transaction decoding and signatures, PoH, ROM and memory access, CPI, instruction execution, CU attribution, rollback snapshots and account hashing still depend on prover-side checks. The opening and new bindings are experimental. They have no independent security review or end-to-end proof of knowledge soundness or zero knowledge. The verifier does not enforce all intermediate short-vector bounds.

## Pass 7: three requested changes that were not made

Pass 7 was asked to repeat the first key every 2,048 rings, to shrink the R36 leaf below 110,000 bytes in total, and to set `execution_proven = true` by committing byte-level sBPF step rows. None of the three was implemented, for the reasons below. The wire format is still `SLDGR` version 5. [tucked.hpp](tucked.hpp) has the only two source changes: the key-period checks described next, and the layout field `r_dc_start`. The current libspliff prover opens the third root on the flat rings below that field. This adapter fills the hop-zero layout by hand and left the field at its default, so the prover aborted in the first R36 sumcheck until it was set to the end of the third section.

### A periodic first key does not bind the witness

The request was to use key entry `r mod 2048` for ring `r` of the first rank-20 matrix, and to sum the witness and the row weights over the periods before touching the key. That turns `A w` into `A_blk (w_0 + w_1 + ...)`, where `w_j` is the `j`-th run of 2,048 rings. Two columns with the same sum then have the same commitment. Moving a single bit from ring `r` to ring `r + 2048` changes the witness by a vector of Euclidean norm √2 and leaves all 20 output rings unchanged, so the Module-SIS instance has a solution of norm √2 and the security estimate quoted for a 2,048-ring key does not apply. A column here has 189,440 or 155,648 rings, which is 92.5 or 76 periods. The commitment would determine only the 131,072 coefficient sums of a column that has 12,124,160 or 9,961,472 coefficients. Nothing else binds the individual coefficients before the Fiat–Shamir challenges.

libspliff's `StreamMatrix36` has this repetition for every R36 key (`SHARED_BLK_RINGS = 2048`). Committing two ternary columns that differ in two coefficients, 2,048 rings apart, through `commit_cols_scalar_ref` (with and without its period fold) and through `commit_rings` gave equal commitments at 2,049, 4,096 and 189,440 rings on every path. At 2,048 rings and below a key entry is used once and the repetition has no effect. [tucked.hpp](tucked.hpp) now requires that bound for every R36 column this adapter commits: the seven image roots (216 rings), the Libra root (374), the two-tier block columns (2,048 each, one commitment per block), both two-tier top columns, the evaluation column, the three hop columns with their pre- and post-roots, and the leaf columns. A layout that crosses the period now fails in both binaries with `R36 column exceeds the key period`. Other users of `StreamMatrix36` with taller columns are not covered by this check.

A sound version commits each group of rings separately under a shared block key and combines the groups with challenges drawn after the commitments. With `G` groups per column the verifier's key stream shrinks by a factor of `G`, and the next private image carries `256 × 20 × G` commitment rings in place of 5,120. The prover still transforms every witness ring once, so the commitment gets no faster. This was not built. It enlarges the image that the proof-size target needs smaller, and the key stream is about a third of the verifier's time (see the [Pass 7 measurements](#pass-7-on-apple-m2-max-december-29-2026)). The row weights and the ternary projection also scale with the column height. Pass 3 verified in 40 to 52 ms with 56 and 49 blocks per column, and the columns now have 185 and 152.

### The hop layout cannot reach 110,000 bytes

The request was to carry only the Libra coefficients in use (about 30 rings in place of 374), add a narrow hop, lower the Gaussian level and keep rank 20 or more at the leaf. The cascade is libspliff's, which this pass could not edit, so the request amounts to a second copy of it in this directory. An exhaustive search over the layout formulas shows what such a copy could reach. It covers zero to four hops of widths 2 to 24, one to five leaf columns, rank 22 for the first hop and 20 elsewhere, and reproduces the Pass 6 cascade (126,838 bytes modelled, 126,855 measured).

| Variant | Smallest cascade, 7,509 rings | 7,233 rings |
|---|---:|---:|
| As built: 374-ring bank, CDT level 11 | 126,838 | 126,475 |
| 30-ring bank, level 11 | 107,779 | 107,598 |
| 30-ring bank, level 10 (about 169 bytes per ring) | 104,117 | 103,948 |
| 30-ring bank, level 9 (about 156 bytes per ring) | 100,308 | 100,152 |
| No bank, level 8 (about 143 bytes per ring), up to 12 leaf columns | 94,966 | 94,823 |

The ledger prefix and native section add 46,875 and 52,109 bytes. The most favourable row therefore gives about 141,800 and 146,900 bytes in total, and that row drops the bank entirely and ignores the blinding margin. Levels 9 and 8 are not available either: level 10 already failed the `variance >= 144 * ||shift||²` check on 482658242 in Pass 6, and each level divides the variance by nine. The floor comes from the hop itself. A hop of width `m` puts `6 m (rank + 1) + 32` rings of its own commitments and evaluations into its successor, which is 536 rings at width 4, while a 60,000-byte cascade needs a leaf input near 300 rings. Compacting the bank inside libspliff would save about 19,000 bytes here and is worth doing there. It does not bring either file under 110,000 bytes.

### Step rows alone do not prove execution

The request was to commit about 112 bits per instruction (byte-decomposed addition, byte-pair lookups for the bitwise operations and shifts, a base-2¹⁶ product identity, time-stamped memory) and report `execution_proven = true`. At that width the rows take 2.87 Gbit for 482653434 and 0.86 Gbit for 482658242, against 2.38 and 1.63 Gbit packed today, which is affordable. The flag would still be false. Instruction rows say nothing about the 2,960 and 1,297 program invocations' syscalls (SHA-256, cross-program invocation, address derivation, memory operations), the serialization of accounts into guest memory and back, the builtin programs, the binding of the 106 program texts to account data, the decoding of authenticated shred bytes into transactions, or the 949 and 554 Ed25519 verifications. Every item under [remaining execution obligations](#opening-and-limits) would remain open. The request side of the byte lookup already has 92,450,628 and 30,827,348 terms on the two slots, and the masked fractional sumchecks on the wire have at most 2¹⁷ leaves. `verify_slot` keeps reporting `execution_proven = false`.

## Regression tests

`make test` runs both captures with `--self-check`, one warm iteration, standalone verification, 14 primary controls and the Rust tests. `make extended` adds 20 private mutations, three byte-table mutations, two bridge mutations, four opening mutations and a file tampering suite per slot. For each private mutation, [bench.py](bench.py) requires the intended rejection diagnostic, exit code 101 and empty stdout. A signal or unexpected diagnostic fails the run.

```sh
export PYTHONDONTWRITEBYTECODE=1
python3 bench.py --self-check --warm 1 --extended --out build/output
stat -f%z build/output/482653434.spliff build/output/482658242.spliff
SLOT_TEST_DIR=build/output cargo test --locked --release --bin verify_slot -- --include-ignored
for slot in 482653434 482658242
do
    env -u SOLCAP_DIR TMPDIR="$PWD/build" python3 ../../scripts/test_proof_tampering.py \
        --samples 256 --multi 64 --tamper-public \
        --public "build/output/$slot.header" --proof "build/output/$slot.spliff" \
        -- ./target/release/verify_slot
done
```

The Rust tests verify a real successor certificate separately from the ledger and reject changes to the vote, signature, bitmap and quorum. They flip the masked denominator and a round coefficient for each tree and the product sumcheck claim. They also hold the transcript binding fixed while changing CU, signature count, starting lattice and ending lattice independently. The tests also check the first root, an out-of-range R36 residue, the Fp3 padding bit, the previous wire version, truncated and extended responses, and both mixed-slot combinations.

Pass 7 repeated all of this with binaries built against the current libspliff headers, and the counts are those of Pass 6. The external script accepted both original files, 173,715 and 178,608 bytes, and rejected every mutation. The self-check series produced 173,714 and 178,606 bytes. Each slot passed cold and warm CPU/Metal parity checks and standalone verification. Both Rust tests passed.

| Slot | Primary rejected | Extended rejected | Byte table rejected | B4 bridge rejected | Opening rejected | File mutations rejected | False accepts |
|---|---:|---:|---:|---:|---:|---:|---:|
| 482653434 | 14/14 | 20/20 | 3/3 | 2/2 | 4/4 | 873/873 | 0 |
| 482658242 | 14/14 | 20/20 | 3/3 | 2/2 | 4/4 | 873/873 | 0 |

With `--require-finality`, 482653434 failed for missing same-slot finality and 482658242 passed with 426 of the 644 registered validators signing. The latter run also checked `SLOT_SELF_CHECK=1`.

The extended controls include an invalid debit after a successful transaction and a change to the last B4 coordinate. The two bridge controls change the low residue bit for the first prime and the sign of the last quotient for the second prime. Both W and its Boolean copy receive the change before commitment. The four opening controls change a shred payload bit, a Merkle path direction, the first CPI record (a child permission without its parent) and the top bit of the first Edwards coordinate. The last two are applied after the device checks and before the B4 commitment, so the bridge still holds and only the standalone opening rejects. These are regression tests of the implemented predicates.

## Timing methodology

`--warm N` runs an initial iteration and N resident iterations in one process per capture. Initial accounts, the execution plan, relocated programs, decoded instructions, pipelines, scratch buffers and public opening matrices can be reused. Each iteration reopens the ledger, checks PoH and signatures, executes the transactions, and checks the bank, certificates and private rows. Normal iterations recompute the sorted Agave SHA-256 digest. In self-check mode the prover also compares the decoded transactions, execution records and final accounts with the initial run and reuses its digest only after the comparison.

Cold time is setup plus the first reported total. Total time includes the private opening and file writes with `--out`. The `witness_ms` timer includes opening generation and ends before writing. The `native.opening_ms` timer includes the B4 bridge, the standalone fractional sumchecks and the native and R36 opening stages. Execution includes trace capture and account checks. Device checks include Edwards preparation, byte tables and dispatch. The Metal stage includes host packing, the local commitments, GKR, folds and local checks. The verifier times argument parsing, both reads and verification. The second verifier measurement also includes launching and exiting the process. Each trial runs from an empty working directory. Signature verification overlaps the CPU opening.

### Measured results

#### Pass 7 on Apple M2 Max, December 29, 2026

**Heavily contended run.** The one-minute load average was 267.69 at the start and 171.91 at the end, about four times the Pass 6 load, so these times do not compare with Pass 6. No uncontended measurement was available. The command and settings were those of Pass 6 below. All timings are in milliseconds. The four iterations per slot produced 173,705 to 173,722 and 178,582 to 178,625 bytes.

The measured binaries had SHA-256 prefixes `a3097c873aae` (prove_slot) and `325bfabd287d` (verify_slot), built against libspliff headers with prefixes `2cc30ee212e7` (outer_pcs.hpp), `bf6174b1622d` (libspliff.hpp), `9aaca41061da` (protocol.hpp), `6cbfabac8274` (cascade_tie.hpp) and `6629c75ec577` (zk_gaussian.hpp). Binaries and headers stayed unchanged through the controls, tampering and timing runs.

| Slot | Header bytes | .spliff bytes | Cold total | Three warm totals | Median warm |
|---|---:|---:|---:|---|---:|
| 482653434 | 193 | 173,718 | 29,019.49 | 26,353.00, 26,537.52, 31,453.82 | 26,537.52 |
| 482658242 | 193 | 178,625 | 20,398.38 | 20,052.68, 20,805.87, 19,096.01 | 20,052.68 |

| Slot | Execution | Device checks | Local Metal stage | Standalone opening | Verification range | Verification median | Median with launch |
|---|---:|---:|---:|---:|---|---:|---:|
| 482653434 | 1,544.65 | 139.53 | 2,109.33 | 23,111.13 | 377.99–610.25 | 466.19 | 485.13 |
| 482658242 | 528.90 | 64.04 | 815.95 | 18,636.64 | 293.38–378.57 | 337.56 | 346.46 |

Each proving stage shows its own warm median. All 18 standalone trials accepted with `SOLCAP_DIR` absent. One `SLOT_PROFILE=1` verifier sample per slot, taken earlier at a load average near 255, split as follows.

| Slot | Row weights | Bindings before the key | First key stream | R36 cascade, projection and row contraction | Whole verification |
|---|---:|---:|---:|---:|---:|
| 482653434 | 62.43 | 47.95 | 196.88 | 251.30 | 588.59 |
| 482658242 | 80.77 | 137.39 | 240.37 | 353.54 | 836.18 |

The key stream was 33 and 29 percent of those two samples. In one prover sample on 482658242 the first rank-20 Metal commitment took 13,833 ms and the GPU watchdog aborted 12 of its 64 batches.

#### Pass 6 reference

**Contended run.** Other CPU- and GPU-intensive jobs were active throughout. The one-minute load average was 58.60 at the start and 64.24 at the end. No uncontended measurement was available. CPU parity checks, profiling and the Accelerate share were off during timing. The controls and tampering tests ran separately.

```sh
unset SLOT_PROFILE SLOT_SELF_CHECK SLOT_ACCELERATE
uptime
python3 bench.py --warm 3 --out build/output-bench --verify-runs 9
uptime
stat -f%z build/output-bench/482653434.spliff build/output-bench/482658242.spliff
```

All timings are in milliseconds. The proof sizes are from the last warm iteration. The four iterations per slot produced 173,717 to 173,730 and 178,575 to 178,606 bytes.

The measured binaries had SHA-256 prefixes `4c5c2d5dc576` (prove_slot) and `80d279ac6f5f` (verify_slot). They stayed unchanged through the controls, tampering and timing runs. The shared `outer_pcs.hpp` changed after they were built. A rebuild against the later libspliff headers, with SHA-256 prefixes `eed2a8b39751` (outer_pcs.hpp), `60c9d66b7729` (libspliff.hpp), `6cbfabac8274` (cascade_tie.hpp) and `6629c75ec577` (zk_gaussian.hpp), proved and verified both slots, accepted the measured files and rejected the four opening controls on 482658242. That rebuild was not timed and its proofs did not go through the tampering suite.

| Slot | Header bytes | .spliff bytes | Cold total | Three warm totals | Median warm |
|---|---:|---:|---:|---|---:|
| 482653434 | 193 | 173,730 | 27,481.53 | 27,541.87, 24,609.12, 22,600.10 | 24,609.12 |
| 482658242 | 193 | 178,586 | 19,941.63 | 23,309.50, 24,439.25, 24,341.30 | 24,341.30 |

| Slot | Execution | Device checks | Local Metal stage | Standalone opening | Verification range | Verification median | Median with launch |
|---|---:|---:|---:|---:|---|---:|---:|
| 482653434 | 690.56 | 100.26 | 1,166.90 | 22,893.27 | 216.47–255.71 | 232.65 | 239.33 |
| 482658242 | 345.31 | 65.92 | 830.51 | 23,061.90 | 303.95–585.84 | 446.13 | 458.83 |

Each proving stage shows its own warm median. All 18 standalone trials accepted with `SOLCAP_DIR` absent. The fastest took seven times the 30 ms target. With the shred rows the verifier streams the first rank-20 matrix over 185 or 152 blocks per column, 1,850 MiB and 1,520 MiB. In one `SLOT_PROFILE=1` sample on 482658242 the verifier spent 85 ms on that key, 50 ms on the bindings before it, 59 ms building the linear row and 73 ms in the R36 cascade. These samples also ran under load.

**The standalone opening is three to four times slower than in Pass 5**, which measured 7,816.94 and 5,402.38 ms. In ten `SLOT_PROFILE=1` samples on 482658242 the first rank-20 Metal commitment took 11.4 to 13.0 s, against 1.5 s before the shred rows existed. That kernel skips zero words and the added 38 or 50 blocks per column are SHA-256 wires, so the shred rows are the probable cause. This was not separated from GPU contention. With batches of four pages the GPU watchdog aborted 6 to 22 of the 64 batches in an iteration, and the redispatch completed each one.

#### Pass 5 reference

These are the version 4 numbers from earlier on December 29, 2026.


**Contended run.** Other CPU-intensive jobs were active throughout. The one-minute load average was 216.11 at the start and 196.38 at the end. No uncontended measurement was available. These times cannot establish a speedup over Pass 4. CPU parity checks and profiling were off during timing. The controls and tampering tests ran separately.

```sh
unset SLOT_PROFILE SLOT_SELF_CHECK
uptime
python3 bench.py --warm 3 --out build/output-bench --verify-runs 9
uptime
stat -f%z build/output-bench/482653434.spliff build/output-bench/482658242.spliff
```

All timings are in milliseconds. The proof sizes are from the last warm iteration. The earlier self-check series had identical headers and randomized proofs of 253,506 and 261,520 bytes. The measured release used libspliff headers with SHA-256 prefixes `9607f9b5e209` (outer_pcs.hpp), `e18469f84464` (libspliff.hpp), `a5477020e775` (cascade_tie.hpp) and `6629c75ec577` (zk_gaussian.hpp). Shared headers changed again after compilation. Both translation units passed a syntax check against those later headers.

| Slot | Header bytes | .spliff bytes | Cold total | Three warm totals | Median warm |
|---|---:|---:|---:|---|---:|
| 482653434 | 193 | 253,482 | 13,376.69 | 12,363.75, 12,235.19, 10,068.22 | 12,235.19 |
| 482658242 | 193 | 261,558 | 7,427.48 | 6,425.65, 7,214.11, 7,808.28 | 7,214.11 |

| Slot | Execution | Device checks | Local Metal stage | Standalone opening | Verification range | Verification median | Median with launch |
|---|---:|---:|---:|---:|---|---:|---:|
| 482653434 | 1,944.80 | 129.98 | 1,869.19 | 7,816.94 | 305.663291–595.375667 | 365.320750 | 373.28 |
| 482658242 | 758.27 | 71.76 | 938.47 | 5,402.38 | 257.079167–479.890209 | 413.640875 | 424.46 |

Each proving stage shows its own warm median. All 18 standalone trials accepted with `SOLCAP_DIR` absent. Even the fastest exceeded 25 ms. The verifier generates the first rank-20 matrix in pages. Including the B4 blocks, that stream contains `(142 + 5) × 65,536 × 20 × 8` bytes (1,470 MiB) for 482653434 and `(97 + 5) × 65,536 × 20 × 8` bytes (1,020 MiB) for 482658242. In a separate `SLOT_PROFILE=1` self-check series, generating and contracting this key alone took 257.47 ms and 78.07 ms respectively. The remaining work includes the native reductions, exact field bridge and R36 verification. These isolated samples also ran under load.

#### Pass 3 reference

These are the original v2 numbers. The layouts used LZ4, smaller p61 keys and a different relation. Times are milliseconds.

| Slot | W bits with padding | Header bytes | .spliff bytes | Cold total | Three warm totals | Median warm |
|---|---:|---:|---:|---:|---|---:|
| 482653434 | 939,524,096 | 193 | 111,722 | 4468.05 | 3582.31, 3258.61, 3544.41 | 3544.41 |
| 482658242 | 822,083,584 | 193 | 119,496 | 2772.82 | 2276.64, 2216.23, 2155.26 | 2216.23 |

| Slot | Execution | Device checks | Local Metal stage | Standalone opening | Verification range | Verification median | Median with launch |
|---|---:|---:|---:|---:|---|---:|---:|
| 482653434 | 857.57 | 103.42 | 1250.89 | 1236.79 | 45.89–58.14 | 51.94 | 62.51 |
| 482658242 | 235.83 | 65.57 | 866.80 | 974.92 | 37.36–48.16 | 39.88 | 46.68 |

#### Pass 4 reference

Measured in milliseconds on an Apple M2 Max with `python3 bench.py --warm 3 --out build/output-v3 --verify-runs 9`. CPU parity checks were off. Each verifier trial used a new process. Other jobs were active on the machine. The one-minute load average rose from 54.59 to 146.04 during the run. Both proofs from this first series passed the full tampering suite. Neither timing series isolates the effects of individual changes.

| Slot | W bits with padding | Header bytes | .spliff bytes | Cold total | Three warm totals | Median warm |
|---|---:|---:|---:|---:|---|---:|
| 482653434 | 2,382,364,672 | 193 | 305,346 | 13772.68 | 12621.68, 12821.96, 14501.64 | 12821.96 |
| 482658242 | 1,627,389,952 | 193 | 306,320 | 12250.35 | 12658.50, 12060.17, 11390.14 | 12060.17 |

| Slot | Execution | Device checks | Local Metal stage | Standalone opening | Verification range | Verification median | Median with launch |
|---|---:|---:|---:|---:|---|---:|---:|
| 482653434 | 1800.51 | 204.05 | 2369.65 | 8899.53 | 511.51–1401.28 | 573.39 | 585.87 |
| 482658242 | 2645.38 | 134.76 | 2279.91 | 6591.69 | 354.03–890.92 | 445.44 | 459.90 |

A second series used the same binaries and settings with a separate temporary output directory. The one-minute load average fell from 89.97 to 54.06. Both headers matched the first series and both proofs verified. The tables report all three resident trials and all nine verifier trials per slot through their range and median.

| Slot | W bits with padding | Header bytes | .spliff bytes | Cold total | Three warm totals | Median warm |
|---|---:|---:|---:|---:|---|---:|
| 482653434 | 2,382,364,672 | 193 | 305,346 | 6424.04 | 7023.74, 6606.99, 7065.37 | 7023.74 |
| 482658242 | 1,627,389,952 | 193 | 306,320 | 5245.21 | 4856.05, 4588.76, 4531.09 | 4588.76 |

| Slot | Execution | Device checks | Local Metal stage | Standalone opening | Verification range | Verification median | Median with launch |
|---|---:|---:|---:|---:|---|---:|---:|
| 482653434 | 579.57 | 90.44 | 1190.16 | 4980.50 | 188.25–223.24 | 205.04 | 215.03 |
| 482658242 | 364.41 | 58.77 | 864.98 | 3364.90 | 164.30–186.87 | 177.46 | 188.07 |

A separate `SLOT_PROFILE=1` run on 482658242 took 4,257.18 ms for one warm iteration. Of the 3,038.84 ms opening, the initial rank-20 Metal commitment took 1,531.47 ms, the split opening and terminal step took 658.81 ms, the p61 evaluations took 317.28 ms and the outer leaf sumcheck took 70.01 ms. These are individual samples. The verifier spent 72.56 ms of 211.26 ms generating and contracting the first column key.

Each proving stage shows its own warm median. W counts exclude V, expanded traces, commitment and evaluation tables and scratch. The local counts also exclude the five extra B4 blocks per column in the opening. Including them, the two p61 matrices act on 2,466,250,752 and 1,711,276,032 bits. Layout heights are fixed for the two captures, with a capacity check before packing. They do not measure the bit cost of a complete execution circuit. The two slots respectively used 92,450,628 and 30,827,348 byte lookups across 57,953 and 57,405 distinct keys. Repeated proving produced identical headers and different masked proofs.

Both slots were slower than the Pass 3 reference. The local bit-plane layout increased the number of 65,536-bit blocks per column from 56 to 142 and from 49 to 97, respectively. The standalone opening also uses wider keys and checks two additional lookup arguments and the folded B4 equation. The second series brought the local stage on 482658242 close to its Pass 3 time. Neither series demonstrated an end-to-end speedup. The 220 ms local stage, 120 ms opening and 20 ms verification targets on 482658242 remain open.

## Attribution

The execution adapter and two evidence records derive from the trjitt solcap-block-bench reference. The ledger, bank and certificate readers adapt the solana_mainnet_fast_exec reference. The pairing arithmetic adapts the Alpenglow benchmark and blst formulas. See [TRJITT_NOTICE](TRJITT_NOTICE), [TRJITT_LICENSE](TRJITT_LICENSE), and the [BLAKE3 license](../../third_party/blake3/LICENSE_CC0).
