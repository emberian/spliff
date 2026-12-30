# Solana slot witness and standalone packed-row proofs

**The standalone verifier checks FastFinal signatures, ledger openings and private row equations. Full execution remains unproved.** A successful `verify_slot` reports `verified = signed_ledger_bls_and_packed_rows`, `execution_proven = false` and `bls_proven = true`. Read `same_slot_finality` and the actual certificate targets before interpreting the BLS result. Only 482658242 has a certificate for its own block in these captures. Do not use this harness to authorize a bank transition.

**SLDGR v7 adds private sBPF step rows, a memory interval LogUp, BLAKE3 compression rows and Edwards point equations.** The standalone verifier reports these checks separately as `sbpf_step_rows_proven`, `memory_intervals_proven`, `blake3_compressions_proven` and `edwards_membership_proven`. It reads only the header and proof. [Opening and limits](#opening-and-limits) describes what each proof covers. Files from version 6 require the older verifier.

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

Run `prove_slot` from this directory. Use `--self-check` or `SLOT_SELF_CHECK=1` to enable CPU parity checks. Both default to off. `SLOT_ACCELERATE=1` moves a share of the Bin1 projection to Accelerate, as described [below](#committed-layout-and-checks). `SLOT_PROFILE=1` prints phase timings on stderr. With neither `--out` nor `--cuda-export`, the prover runs the private checks only. Each successful output iteration replaces that slot's pair of files. `verify_slot` accepts exactly two paths and can run from an empty directory. `make clean` removes all of `build/` and `target/`, including benchmark output and Cargo binaries. Save any files you want to keep outside those trees first.

The default terminal has five data columns. Set `SLOT_LEAF_COLUMNS=2` on the **prover** to commit the last five images in one blinded pre-challenge root and perform one more fold. The verifier reads the profile from the proof. The extra fold increases the total file size on both captures because the two-column response is longer.

```sh
SLOT_LEAF_COLUMNS=2 python3 bench.py --warm 0 --self-check --out build/two --tamper
SLOT_TEST_DIR=build/two cargo test --locked --release --bin verify_slot -- --include-ignored
```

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

### RTX 3080 CUDA prover

The Mac replays the slot, checks the capture and packs the private columns. The Windows prover reads those columns once, generates new masks for each trial, and writes a standard SLDGR v7 pair for the Mac verifier. See [the seven-trial results](#rtx-3080-measurements).

**Keep the staging directory private.** A `.witness` file contains unmasked execution data. Only the resulting `.header` and `.spliff` files go to the verifier. On the Mac, after `make` and setting `SOLCAP_DIR` as above, create a new directory outside the repository.

```sh
work=$(mktemp -d)
python3 cuda/stage.py "$work/slot"
for slot in 482658242 482653434; do
    target/release/prove_slot --slot "$slot" --cuda-export "$work/slot"
done
```

[The staging script](cuda/stage.py) builds the Win64 source tree from the shared protocol, paired opening and CUDA kernels. Copy the contents of `$work/slot` to a private directory on the GPU host. From that directory run these commands in `cmd.exe`. The build uses Visual Studio 2022 Community with C++ tools, LLVM with OpenMP, and the CUDA toolkit at `CUDA_PATH`. It targets `sm_86`.

```bat
call build.cmd
call run.cmd --check
mkdir trials
call run.cmd 482658242 7 trials\482658242 > trials\482658242.csv
call run.cmd 482653434 7 trials\482653434 > trials\482653434.csv
```

The check compares three public matrix expansions to ARM reference digests, checks the rank-22 CUDA commitment against scalar arithmetic, and tests separation of a full block from a one-ring tail. The [AES-NI path](cuda/platform.hpp) loads the eleven XOF-derived round keys with unaligned reads. An initial XOR, nine full rounds and a final round without MixColumns reproduce the ARM key order.

The [Ampere tiles](../../prover/cuda-tensorcore/ampere/binary_tiles.cuh) use 1-bit BMMA `.and.popc` for Bin1, Gram products and the quinary reset. The [IMMA fold](../../prover/cuda-tensorcore/ampere/leaf.cuh) uses signed INT8 Tensor Cores for all 18 folds of both local tables. [B4 and block commitments](cuda/blocks.cuh) use two 31-bit NTT primes. The R36 kernel shares a key load across four columns, reconstructs the signed convolution by CRT and writes both 18-bit planes. The host handles the transcript, B4 bridge, adjoints and parts of the opening. [CUDA sumchecks](cuda/rounds.hpp) keep the outer leaf on the device and stream the part of the first linear table that exceeds the device workspace.

Copy the `trials` directory back to `$work/trials` on the Mac. The [report script](cuda/report.py) starts a fresh verifier in an empty directory for every pair, removes `SOLCAP_DIR` from its environment, checks the slot and verification scope, and compares `os.path.getsize` with the prover's byte count. It rejects duplicate proofs. The output includes the seven resident trials per slot.

```sh
python3 cuda/report.py "$work/trials" target/release/verify_slot > "$work/rtx3080.csv"
```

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

[packed.hpp](packed.hpp) encodes common step transitions in two bits, with explicit records for exceptions. It also packs program texts and invocations, operands, guest memory deltas, MulDiv rows, CPI flags, SHA inputs and outputs, shred paths, and Edwards points. Each variable-length section has a byte length followed by word-aligned data. BLAKE3 messages occupy a fixed stripe at the end of each B4 column. The outer opening reads these bits directly. GCD workers transpose each 256-word tile into 64 bit planes directly in shared memory. A plane occupies one 256-bit ring. This removes the LZ4 encode, decode and comparison pass. It retains the step selectors and variable-length integer encoding. SHA chains are sorted as intact units before packing so the order of parallel hash calls cannot change their encoding. These streams are committed as inputs. Expanded BLAKE3 states and all intermediate gate values are not included in the bit count.

[device_cone.hpp](device_cone.hpp) evaluates the BLS remainder, fee, Edwards canonicality, Votor selection and terminal stake descriptors directly into the packed witness and virtual wires. Metal also checks the Mul384 polynomial identity from the committed limbs and biased carries. Other device kernels check the subwords, MulDiv limbs, step transitions, memory regions, CPI permissions, SHA-256 compression, shred routing, BLAKE3, lattice arithmetic and Edwards limb products. Host code supplies control flow, initial memory, signature verification and cryptographic inputs.

[main.mm](main.mm) uses 256 columns, 65,536 bits per block, rank seven and 18 signed folds. Each block has 14 secret rings and seven error rings, drawn from a fresh OS-seeded XOF with 128-bit CDT thresholds. Metal swizzles columns by block, skips all-zero rings before the butterfly, uses the difference of masked popcounts for Bin1 and skips the zero index of the 18-entry fold lookup. These branches depend on witness sparsity. The prover makes no constant-time claim.

[accelerate.hpp](accelerate.hpp) is an optional CPU share of that Bin1 projection. With `SLOT_ACCELERATE=1` the last 256 blocks go through `cblas_sgemm` while Metal covers the rest. Every operand is −1, 0 or 1 and a row has 65,536 terms, so the float32 sums are exact. Over eight iterations each on 482658242 under heavy load, the projection took 63.9 to 82.8 ms without the share and 64.3 to 73.6 ms with it. The difference is within the noise, so the share is off by default. It applies only to the local 65,536-bit blocks. The outer ternary projection in [slot_outer.hpp](slot_outer.hpp) has a different shape and stays on Metal.

For both CRT primes, the device checks every rank and frequency of all 18 folds, including the secret and error terms. The folded auxiliary kernel shares the noise fold between primes and uses two bounded accumulators per commitment word. [account_gkr.hpp](account_gkr.hpp) runs the large local fractional reductions on Metal and finishes small layers on the host. The local checks, including the masked V6/V7 sumcheck, run in both modes.

With `--self-check`, the prover additionally compares the first 64 instances of each descriptor, the first four B4 commitment and Bin1 blocks, and the first CDT and blinding block against the CPU. It checks the bit-plane round trip, the full local Gram matrix, both full 18-way folds, and every block and rank in column zero of the R36 commitment. A separate kernel test moves a single unit by 2,048 rings and checks both resulting images against an independent coefficient calculation. It compares the memory adjoint on W to a direct evaluation of the virtual rows and pins for every word. It also checks the rank of the R36 leaf blinding map in each of the eight field components. With `SLOT_ACCELERATE=1` it recomputes the Accelerate share on Metal and compares every output. The JSON flag is `native.self_check`.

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

[write.rs](write.rs) emits `SLDGR` version 7. Earlier versions are rejected. The parser and writer cap the five-column profile at 210,000 bytes and the two-column profile at 250,000 bytes. These caps limit parser input. The benchmark flags proofs of 115,000 bytes or more and median verifier times of 25 ms or more. After the eight-byte magic come one or two ledger records, the signature count, the public 2,048-byte pre- and post-state lattice checkpoints, then the packed-row proof. Each ledger record has the signed roots and four packet openings for the parent marker, footer, final tick and last packet. [verify.rs](verify.rs) checks each supplied root signature, those paths and their available chain links, the block ID, markers, both checkpoint bindings, certificate targets and BLS signatures. It checks the bank hash formula using the post-state lattice. Parent bank hashes and the SHA-256 hashes of the starting lattices are pinned for these two captures.

The public prefix, including the entire header, binds the Fiat–Shamir transcript. The packed opening starts with a four-byte row count, the 32-byte private transcript digest and a one-byte terminal column count. Only 2 and 5 are supported. The verifier derives every table size from the transaction count and checks the row count before allocating the opening. It absorbs the terminal profile before the first root. [slot_layout.hpp](slot_layout.hpp) fixes 256 columns with 142 or 97 local blocks each. The outer witness appends the B4 bridge, private shreds, PoH, MulDiv, Edwards, sBPF, BLAKE3 and memory rows. [outer.mm](outer.mm) and [opening.cpp](opening.cpp) compile the prover and verifier sides of [slot_outer.hpp](slot_outer.hpp). The resulting columns have 101,646,336 and 53,936,128 bits, spanning 776 and 412 R36 blocks. The last block of each column is half full. The CPU verifier can run from an empty working directory with `SOLCAP_DIR` unset. It needs no external descriptor, GPU, capture or SVM replay.

The standalone proof checks the following relations on privately committed rows.

- The first transaction rows are writable payer debits. Both outcomes require `after + fee = before` over the integers. Here `after` means the balance at fee collection. Non-payer frame rows require frozen balances on rollback or readonly access. The verifier transposes the emitted fee descriptor and restores the two private input checks that the public CONE1 encoding covers with ties.
- A 21-bit CU amount and an eight-bit signature count minus one for each transaction sum to the claimed CU and signature totals. The header count must match the capture profile.
- For each of the 65,536 byte keys, the two observed multiplicities must add to the request count. The verifier checks this dense table with random linear combinations. Account sends and receives are paired by account and version during proving. The opening compares all ten words in each aligned pair.
- Each of 1,024 lattice coordinates satisfies the net update from the pinned starting lattice to the signed bank's ending lattice. The preimage and postimage contributions are uncompressed 16-bit values. The signed carry, biased by 32,768, is committed before the random checks.
- Every data shred of the slot, 768 or 896 packets, has a private packet row. [shred_row.hpp](shred_row.hpp) pulls the SHA-256 and Merkle swap descriptors back through 17 leaf compressions and six path levels, and ties the result to the signed FEC root of the packet's set. The verifier pins the variant byte, slot, shred index, shred version, FEC set index, parent offset and last-in-slot flag. It ties each packet's chained root field to the preceding signed root, or to the authenticated chain value of the first packet. A private unary length selects the payload bytes.
- Each of the 3,480 or 2,502 committed Edwards y coordinates has the wires of the `ed25519_canon255` canonical-range descriptor. The verifier transposes that descriptor as it does the fee descriptor, with the same two restored input checks per row.
- Each of the 2,888 or 2,423 CPI permission records holds a parent and a child bit for two permissions. Two virtual rows equal parent minus child. They must be Boolean, which excludes a child permission the parent lacks.
- [PoH](poh_row.hpp) checks 541 or 488 SHA-256 transitions on private previous-hash and mix pairs, followed by the tick. Each column holds up to three transitions. The verifier checks IVs, message padding, chaining values within a column and randomly weighted equalities from each output to the next column's input. It pins the parent blockhash queue tip in [wire.rs](wire.rs) and checks the final tick against the header authenticated by the marker opening. The two start hashes are additional capture-specific verifier parameters.
- [MulDiv](muldiv_row.hpp) checks normalized multiply, divide and remainder identities on a padded table supplied by [the prover](muldiv_witness.hpp). The two traces yield 339,632 and 160,689 records. Each 640-bit record includes bit rows for the division flag, two factors, remainder, full result, seven 18-bit carries and a nonnegative difference. Two virtual Boolean checks per bit force a zero high half for division and a zero remainder for multiplication. Two 32-bit equalities enforce the remainder bound for division. A transcript challenge evaluates the radix-65,536 product polynomial. A masked product sumcheck reduces its multilinear projection to three reads of the same committed columns, including all rotations. The terminal factors and mask equations join the native opening.

### Execution rows in the standalone opening

[execution_rows.hpp](execution_rows.hpp) lays out power-of-two groups of instructions and compressions. In each group a plane holds one bit or gate across all lanes. [execution_witness.hpp](execution_witness.hpp) evaluates 64 lanes at a time. [execution_adjoint.hpp](execution_adjoint.hpp) transposes the gates once per group and contracts the gate and lane factors independently at the native sumcheck point. The verifier never expands the full execution bit matrix.

- **sBPF.** For each instruction, the proof checks the 21-bit meter against its reserved value, decodes the opcode class, constrains the branch selector and checks the PC change including signed offsets and double-word loads. Terminal rows, calls and returns have the same PC exemptions as the device. Boolean carries implement AND through the virtual low bit `a + b - 2 carry`.
- **Memory.** [memory_witness.hpp](memory_witness.hpp) splits unaligned accesses at 64-bit boundaries, yielding 9,959,525 and 2,324,568 word events. A transaction or barrier starts an epoch. Each access consumes a key, prior tick and before-value and produces the same key, its public tick and the after-value. A nonnegative gap forces time to increase. Each boundary row returns a final state to its initial state at tick zero. Strict ordering and a deterministic bucket for each key enforce unique boundaries. [memory_adjoint.hpp](memory_adjoint.hpp) constrains regions and requires a write enable for every changed byte. First reads supply private initial values.
- **BLAKE3.** The two captures contribute 547,011 and 402,135 compressions. Each compression uses the 512 message bits in the B4 stripe, a private input state and 56 applications of the emitted G descriptor. The adjoint routes the message permutation and all intermediate states and compares the 16 final words with committed outputs.
- **Edwards points.** [edwards_rows.hpp](edwards_rows.hpp) and [edwards_adjoint.hpp](edwards_adjoint.hpp) use seven radix-32,768 product identities per point, including signed quotients and carries modulo `2^255 - 19`. The opening ties y and the membership flag to the B4 rows. For an on-curve point it checks `x² (1 + d y²) = y² - 1`. For an off-curve point it checks the corresponding equation with twice the numerator, together with a nonzero numerator. The denominator has an inverse in both cases. Both points per signature must be on the curve. The product sumcheck shares [the masked rotation opening](product_sum.hpp) with MulDiv. This establishes point classification only. The verifier reports `transaction_signatures_proven = false`.

### Folded B4 equations

[bridge.hpp](bridge.hpp) derives a signed block fold from the local transcript digest. For each column the prover folds the actual blinded B4 residues, transforms them back to coefficient order and adds the folded secrets, errors, residues and integer quotients to the outer witness. For each prime `p`, [bridge_row.hpp](bridge_row.hpp) pulls the following equation back through the public negacyclic keys at all seven ranks and all 256 coefficients.

```text
A_p W_fold + A'_p r_fold + e_fold = C_fold,p + p q_p
```

The two primes share the same signed block weights, secret and error. The row uses 16 signed bits per secret and error, 31 unsigned bits per residue and 30 signed bits per quotient. Given binary inputs the integer residual fits strictly within the 61-bit field. The prover computes the small quotient using the other prime. The verifier batches the coefficient equations with extension-field weights drawn after the column commitments. It checks the resulting equation through the same opening as the fee and lattice rows.

This ties the **committed aggregate** to the bit columns. The file contains neither the individual B4 commitments nor a proof that hashing those commitments reproduces the local transcript digest. The verifier cannot replay the 18 separate local folds or establish how a prover chose the digest. Residues are bounded representatives modulo each prime. The equation does not impose a unique canonical representation or prove the noise distribution.

### Private fractional sumchecks

[lookup.hpp](lookup.hpp) combines the memory, account-version and byte-table fractions in one masked tree. Two aligned subcubes at the end hold the account and byte tables. The tree depths are 25 and 23. Independent denominator challenges and numerator multipliers are drawn after the first outer root. The root numerator must vanish, and a product check enforces a multiplicative inverse for its denominator. Every layer reduces the fractional addition gate to two child evaluations. For coordinate `z` and running claim `t`, the wire carries the two free coefficients `d` and `q` of the cubic

```text
g(X) = ((1-z)(1-X) + zX) (t + (X-z)d + X(X-1)q).
```

This encoding enforces `g(0) + g(1) = t`. The two coefficients and the child evaluations are each masked with fresh field pads committed in the first root. The verifier keeps linear expressions in the hidden pads. A seven-round product sumcheck checks the gate products and root inverse. The memory and account reads share one denominator target and the same column weights. The byte read opens the numerator. Each read covers all 64 rotations. The verifier evaluates the padding selectors, public ticks and public byte table independently. Each cubic-extension element uses 23 bytes with one checked padding bit.

### Opening and limits

[block36.hpp](block36.hpp) uses a rank-20 block key over `Q = 2^36 - 303`. Each column contributes the ordered list of images `C[b,k] = A[k] W[b]`. The Metal key table stores a single Shoup quotient per transformed residue and reconstructs the residue on demand. All positions use the same key and each position has a separate output. The [Metal kernels](kernels.metal) read column-major packed bits directly from shared storage, skip zero rings across the SIMD group, multiply in two 31-bit negacyclic transforms and reconstruct the signed result before reducing modulo Q. The two-prime interval covers the full integer convolution of one binary block. The last block uses only its live rings.

The prover tucks both signed 18-bit planes of each image into the first native witness. [Layer](layer.hpp) commits that witness in pages, storing each page image separately in the next level until the blinded top image fits one page. The top root binds the ordered array before the projection, lookup and fold challenges. The verifier uses independent page weights when checking those intermediate commitments. It expands the public R36 key over one block and contracts its transpose with the opening point. No matrix has one key column per ring of the entire slot.

For the quinary column fold `z`, let `L` and `H` be the low and high coefficient-plane differences between `A z` and the same fold of C. With `B = 2^18`, each block supplies a quotient d and carry h for the two integer equations

```text
L + 303 d - B h = 0
H + h - B d = 0
```

Together they enforce `L + B H = Q d`. A fresh projection over blocks, ranks, coefficients and planes checks these equations in p61. The first native reset uses a wide accumulator and three signed planes. The following three use the standard two-plane reset. [slot_linear.hpp](slot_linear.hpp) folds the first native coefficient vector in place in 16,384-entry tiles. The verifier keeps separate page and within-page factors, skips the dense leading image array and contracts the two carry masks once per rank. It generates the ternary projection 256 rings at a time and accumulates the byte contributions before each field reduction. [slot_cascade.hpp](slot_cascade.hpp) joins the resulting native equations to the R36 cascade with three radix-4 carry chains and five projections.

[tucked.hpp](tucked.hpp) derives the shared Libra bank from the actual round counts. The p61 masks enter the exact bridge directly. The bank retains independent blinders, lift pads and carries. The default uses K0 widths 10, 7 and 6. The two-column profile adds a width-5 step. Its blinded `u_pre` binds the five rank-20 images before the step challenges, and `u_post` binds the evaluations before the fold. Each terminal uses rank 20, 36 blinding rings per column, two cancellation rings and CDT level 11. The verifier enforces canonical encodings, response bounds and exact end of input.

The final two or five data images `T[j] = A_leaf w[j]` enter Fiat–Shamir before the leaf equations. The Schnorr mask image is implicit. The verifier reconstructs `A_leaf z_terminal - sum_j c[j] T[j]` and the mask evaluations before comparing the challenge seed. The final data images are used in both the transcript and this reconstruction. The binding and zero-knowledge properties of the combined protocol have no independent security certification here.

**Remaining execution obligations.** The private shred openings do not decode transactions or bind PoH mix inputs to their signature Merkle trees. Signature verification still needs the signed message, challenge hash and Ed25519 group equation. The step rows do not prove a continuous retired trace against authenticated program text, registers, branch operands or compute accounting. The compressed fetch and memory streams in the local witness are not decoded by the verifier. ALU, syscall, builtin, invocation and rollback semantics and their links to the arithmetic rows, memory epochs and account bus remain incomplete. The compression rows do not establish account serialization, the complete BLAKE3 tree or the mapping from XOF outputs to lattice updates. These gaps keep `execution_proven = false`.

## Regression tests

`make test` runs both captures with `--self-check`, one warm iteration, standalone verification, 14 primary controls and the Rust tests. `make extended` adds 20 private mutations, three byte-table mutations, two bridge mutations, twelve opening mutations and a file tampering suite per slot. For each private mutation, [bench.py](bench.py) requires the intended rejection diagnostic, exit code 101 and empty stdout. A signal or unexpected diagnostic fails the run. The benchmark reports the measured size after standalone verification. Add `--tamper` for the repository file mutation suite.

```sh
export PYTHONDONTWRITEBYTECODE=1
python3 bench.py --self-check --warm 1 --extended --out build/output
SLOT_TEST_DIR=build/output cargo test --locked --release --bin verify_slot -- --include-ignored
for slot in 482653434 482658242
do
    env -u SOLCAP_DIR TMPDIR="$PWD/build" python3 ../../scripts/test_proof_tampering.py \
        --samples 256 --multi 64 --tamper-public \
        --public "build/output/$slot.header" --proof "build/output/$slot.spliff" \
        -- ./target/release/verify_slot
done
```

The Rust tests verify a real successor certificate separately from the ledger and reject changes to the vote, signature, bitmap and quorum. They change the terminal profile, the joint tree denominator, round coefficients and masked product claims, including MulDiv and Edwards. They also hold the transcript binding fixed while changing CU, signature count, starting lattice and ending lattice independently. The tests also check the first root, an out-of-range R36 residue, the Fp3 padding bit, the previous wire version, truncated and extended responses, and both mixed-slot combinations.

The extended controls include an invalid debit after a successful transaction and a change to the last B4 coordinate. The two bridge controls change the low residue bit for the first prime and the sign of the last quotient for the second prime. Both W and its Boolean copy receive the change before commitment. Four opening controls change a shred payload bit, a Merkle path direction, the first CPI record (a child permission without its parent) and the top bit of the first Edwards coordinate. The last two are applied after the device checks and before the B4 commitment, so the bridge still holds and only the standalone opening rejects. The two additional controls flip a normalized product carry and recompute a valid chain inside a column from the wrong previous hash. Both changes occur after the device checks. Six more controls corrupt an Edwards carry, a memory boundary, a read-only transition, a step meter, a B4 message bit and a compression output.

## Timing methodology

The following timings describe the Mac prover. The [RTX 3080 measurements](#rtx-3080-measurements) use a separate timing boundary.

`--warm N` runs an initial iteration and N resident iterations in one process per capture. Initial accounts, the execution plan, relocated programs, decoded instructions, pipelines, scratch buffers and public opening matrices can be reused. Each iteration reopens the ledger, checks PoH and signatures, executes the transactions, and checks the bank, certificates and private rows. Normal iterations recompute the sorted Agave SHA-256 digest. In self-check mode the prover also compares the decoded transactions, execution records and final accounts with the initial run and reuses its digest only after the comparison.

Cold time is setup plus the first reported total. Total time includes the private opening and file writes with `--out`. The `witness_ms` timer includes opening generation and ends before writing. The `native.opening_ms` timer includes the B4 bridge, the standalone fractional sumchecks and the native and R36 opening stages. Execution includes trace capture and account checks. Device checks include Edwards preparation, byte tables and dispatch. The Metal stage includes host packing, the local commitments, GKR, folds and local checks. The verifier times argument parsing, both reads and verification. The second verifier measurement also includes launching and exiting the process. Each trial runs from an empty working directory. Signature verification overlaps the CPU opening.

### RTX 3080 measurements

**Both slots missed the 400 ms GPU target.** All 14 measured pairs and both warm-ups passed standalone verification on an Apple M2 Max with `SOLCAP_DIR` unset. Each slot used the five-column terminal profile. The verifier reported `signed_ledger_bls_and_packed_rows` and `execution_proven = false` throughout. Only 482658242 had same-slot finality.

The Windows machine had one GeForce RTX 3080 (10 GiB, WDDM driver 610.88) and an Intel Core i7-10700KF with eight OpenMP threads. The build used CUDA 13.1.115 and Clang 22.1.8. [Reproduction commands](#rtx-3080-cuda-prover) and [per-trial CSV with proof SHA-256 hashes](rtx3080.csv) are included.

Each process loaded a single Mac export and proved the same packed columns eight times with fresh randomness. Trial 0 warmed up the prover and is excluded from the table. The Mac replay, packing, export, network copy, initial file reads and device setup are outside these timings. The CUDA prover computes new local commitments, bridge columns and outer openings on every iteration.

| Slot | Median GPU (ms) | Median prove (ms) | Median verify (ms) | Proof size range (bytes) |
|---|---:|---:|---:|---:|
| 482658242 | 1800.439890 | 15325.489900 | 188.177958 | 172,492–172,567 |
| 482653434 | 3262.910163 | 32079.243500 | 227.674000 | 170,631–170,670 |

In separate profiling runs before the final changes to fold layout and linear sumcheck buffering, the R36 block product alone took 621.216 ms and 1,099.555 ms for the two slots in table order. Packed p61 evaluation took another 512.625 ms and 961.791 ms. Both operations already exceeded the target individually. Set `SLOT_PROFILE=1` to print per-kernel totals to stderr.

All times below are in milliseconds. **GPU** sums CUDA event intervals bracketing individual kernels on the default stream. **Prove** measures wall time through device synchronization, including CPU work and transfers. It equals local checks plus the bridge plus the opening. GPU time overlaps those phases. **With writes** extends that timer through closing both files. **Verify** comes from the verifier's internal timer and includes reading both files. **Bytes** measures the complete `.spliff` file with its ledger prefix. Each separate `.header` was 193 bytes. Attempts count terminal rejection-sampling draws.

| Slot | Trial | Local | Bridge | Opening | GPU | Prove | With writes | Attempts | Bytes | Verify |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 482658242 | 1 | 531.847500 | 651.300900 | 14142.341500 | 1798.239322 | 15325.489900 | 15326.319500 | 3 | 172562 | 184.583209 |
| 482658242 | 2 | 646.926300 | 612.010500 | 14223.556300 | 1800.439890 | 15482.493100 | 15483.472700 | 3 | 172537 | 188.379166 |
| 482658242 | 3 | 517.246400 | 637.889800 | 13998.071800 | 1798.093823 | 15153.208000 | 15154.122000 | 1 | 172534 | 185.526333 |
| 482658242 | 4 | 513.814400 | 648.873000 | 14149.705200 | 1803.793711 | 15312.392600 | 15314.250300 | 2 | 172510 | 188.879083 |
| 482658242 | 5 | 672.624200 | 591.913800 | 14236.841400 | 1800.756670 | 15501.379400 | 15502.293900 | 2 | 172524 | 188.17795800000002 |
| 482658242 | 6 | 512.595600 | 633.011000 | 14053.204200 | 1798.637515 | 15198.810800 | 15200.524700 | 6 | 172492 | 184.924833 |
| 482658242 | 7 | 544.571900 | 625.613800 | 14176.983000 | 1801.435700 | 15347.168700 | 15348.114500 | 2 | 172567 | 191.298292 |
| 482653434 | 1 | 741.905100 | 944.478300 | 30313.311800 | 3271.818839 | 31999.695200 | 32000.864600 | 2 | 170666 | 227.757917 |
| 482653434 | 2 | 867.819200 | 914.061200 | 30217.144500 | 3269.215660 | 31999.024900 | 32044.924200 | 2 | 170668 | 227.295458 |
| 482653434 | 3 | 1010.335000 | 889.660500 | 30420.853900 | 3271.226526 | 32320.849400 | 32322.121300 | 1 | 170670 | 228.013875 |
| 482653434 | 4 | 959.782600 | 875.652200 | 30496.073500 | 3262.910163 | 32331.508300 | 32336.185600 | 7 | 170647 | 227.67399999999998 |
| 482653434 | 5 | 861.372000 | 881.886600 | 30455.865000 | 3257.601432 | 32199.123600 | 32201.201400 | 1 | 170633 | 235.09650000000002 |
| 482653434 | 6 | 743.124500 | 897.013400 | 30439.105600 | 3262.726171 | 32079.243500 | 32081.052800 | 1 | 170631 | 226.54583300000002 |
| 482653434 | 7 | 757.576700 | 1033.174600 | 30203.873500 | 3259.376328 | 31994.624800 | 31996.527900 | 1 | 170668 | 225.495875 |

### Version 7 measurements

The following files include the signed ledger prefix and exclude the 193-byte header. Each was generated with `--self-check --warm 0` and accepted by the CPU verifier in an empty directory with `SOLCAP_DIR` unset. The native column includes the masked sumchecks and phase roots. The R36 column excludes the terminal response. Mask sampling makes response sizes vary between runs.

| Slot | Terminal columns | Ledger prefix | Native | R36 | Response | Total bytes |
|---|---:|---:|---:|---:|---:|---:|
| 482653434 | 5 | 7,980 | 47,803 | 50,064 | 64,828 | 170,675 |
| 482658242 | 5 | 12,432 | 45,227 | 50,064 | 64,819 | 172,542 |
| 482653434 | 2 | 7,980 | 47,803 | 31,272 | 142,168 | 229,223 |
| 482658242 | 2 | 12,432 | 45,227 | 31,272 | 141,950 | 230,881 |

The extra fold saves 18,792 bytes of R36 messages. At the existing rank and masking parameters the response grows from 357 rings to 783 or 782 rings. The two-column response alone exceeds 115,000 bytes. Both profiles miss the size target.

Five fresh verifier processes per file gave the following internal timings on an Apple M2 Max under heavy concurrent load. All 20 runs accepted. The 25 ms target was missed in every run. These measurements do not isolate a speed difference between profiles.

| Slot | Terminal columns | Median verify (ms) | Range (ms) |
|---|---:|---:|---:|
| 482653434 | 5 | 800.39 | 661.10–880.27 |
| 482658242 | 5 | 474.95 | 392.36–544.95 |
| 482653434 | 2 | 605.47 | 466.50–660.40 |
| 482658242 | 2 | 469.61 | 428.92–542.13 |

Both profiles passed the two Rust tests, including the file-backed regression. The repository tamper script ran 37 cases per file with its current sample caps. It rejected all 148 mutations. Across the extended runs and targeted reruns, all 51 witness controls per capture reached the expected diagnostic. Earlier Metal dispatch failures under contention were rerun and excluded from the rejection counts. The final batched prover passed cold and warm self-checks for both captures with five terminal columns. It processes up to 256 native image columns per batch and 8,192 wide reset coefficients per dispatch.

### Historical version 6 measurements

The saved proofs came from warm iterations on the two captures. The lengths below are `os.path.getsize` on the .spliff files and exclude the separate 193-byte headers. Each file passed the standalone verifier from an empty directory with the capture environment variable unset, followed by the full tamper suite. Both also passed the rebuilt verifier after the public key table optimizations. Both files exceed the 120,000-byte target.

| Slot | Proof bytes | Original controls rejected | Additional controls rejected | Malformed files accepted |
|---|---:|---:|---:|---:|
| 482653434 | 164,199 | 43/43 | 2/2 | 0/873 |
| 482658242 | 169,366 | 43/43 | 2/2 | 0/873 |


The following timings come from separate runs with `SLOT_PROFILE=1`, self-checks off, one warm iteration per capture, and three fresh verifier processes per file. The host had a one-minute load average above 600. The results miss the latency targets and cannot establish an uncontended speedup. The R36 column commitment is one part of the opening. The full opening also includes the bridge, evaluation rows, native reductions and terminal cascade.

| Slot | Warm total (s) | Warm opening (s) | R36 column commitment (ms) | Median verify (ms) |
|---|---:|---:|---:|---:|
| 482653434 | 27.86 | 17.17 | 951.98 | 1399.57 |
| 482658242 | 14.65 | 11.22 | 702.74 | 1064.13 |

### Historical measurements through version 5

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
