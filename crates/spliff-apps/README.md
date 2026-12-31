# SPLIFF witness frontends

The six modules generate domain inputs and table descriptors. The CLI owns
engine selection, proof dispatch, file output and verification. Use public
test data. The current shared direct opening is experimental.

Build from the repository root. The four demos work without downloads.

```sh
cargo build --release -p spliff-cli
export PATH="$PWD/target/release:$PATH"
spliff info
spliff demo
spliff pq lamport-blake3 --rows 2
spliff cospliff simon128
spliff contract shielded-transfer --srel note.srel --statement note.pub --out note.proof
spliff verify note.srel note.pub note.proof
```

`spliff demo` accepts `all`, `shielded`, `pq`, `rv64im` or `recursion`. Each
run generates a proof and verifies it with the public statement and a
fresh verifier key. Proving time excludes workload preparation. The
verification timer measures a call to `vk.verify` with a prepared key.
The demo total includes device initialization. Use `--profile compact`,
`zero-abort` or `stat-lhl` to select an experimental terminal profile.
Demos, co-inference and shielded transfers default to compact.
Other workloads use the prover default, zero-abort.

Use `recursion::DirectCircuit::new(vk, rows, profile, &statement)` for a
single-table, one-column receipt. The verifier key owns the child bundle.
The public bit positions are variable. Key generation fixes the table,
active row count, profile, padding and trailer. Derive the outer verifier
key from `plan.relation(count, SlotProduct::Ntt16)?`. The prover calls
`plan.aggregate(&children, SlotProduct::Ntt16)?`. The expected public
row is the child key digest followed by `statements_digest(&children)`,
computed with the expected ordered statements. Use
`recursion::key::framed_statement(&outer.srel, &row)` to append the
application trailer and the table counts fixed by the outer key. The
two-row SPL transfer test exercises both steps with a key derived
independently of the child proof.

For nonlinear E4 links, `with_link_prefix` specializes the key to a public
root, statement and verified prefix. This exposes the prefix and requires
a fresh key when it changes. The circuit requires first-block challenge
draws and limits signed residuals to 14 bins.
Regenerate the digest stage from the Lean directory with
`lake env lean --run EmitDirect.lean ../srel`.

`recursion::split::SplitKey::for_circuit` and `prove_batch_for` divide the
same work between two proofs. For [incremental verification](../../benchmarks/e2e/recursion_chain.md),
use `Chain::with_circuit`, `ChainKey::for_circuit` and `verify_statement`.
The authenticated head carries the depth, circuit identity, state and both
digest chains. Each step binds the previous state to the verified statement,
checks the depth increment and enforces the zero head at depth zero.
`verify_statements` replays both proofs per extension from genesis. History
verification is linear. The child verifier accepts direct receipts only.

For `spliff recursion aggregate`, `--srel` writes a generated product key.
`spliff verify` and `recursion::key::decode` reconstruct the tables from
the profile, count and program and check the canonical relation digest.
For consumers that need the expanded SREL v1 bytes, use
`recursion::relation(count, profile, product)?.encode()`. See the
[measurements](../../benchmarks/e2e/recursion_v03.md) for preparation and
verification costs.

Use `--sample` to inspect workload inputs or `--trace` for full streams.

```sh
spliff hashes sha256 --rows 16384 --sample
spliff hashes blake3 --rows 65536 --fastbool --trace
spliff hashes keccak --rows 16384 --sample
spliff pq slh-dsa-64 --input "$BATCH_DIR" --sample
spliff pq slh-dsa-shake-128s --count 1 --sample
spliff pq ed25519 --count 2 --sample
spliff pq bls12-381-quorum --sample
spliff pq leanxmss-blake3 --input "$BATCH_DIR" --sample
spliff pq ml-dsa-44 --rows 1 --sample
spliff rv64im fibonacci --rows 1048576 --trace
spliff solana 482658242 --input "$SOLCAP_DIR" --sample
spliff zkml qwen4-35b-a3b --input "$Q4_DIR" --sample
spliff contract semvm --rows 1 --sample
```

`--sample` checks local equations on selected rows and every signature
root or challenge. `--trace` also consumes the streams in bounded batches.
Neither command proves cross-table assertions. Without either flag the CLI
calls the shared prover and checks the resulting receipt. The default
`--engine auto` tries CUDA, Metal 4, Vulkan and CPU in order. An explicit
device request reports initialization errors. `--stage1` uses the selected
device for table reduction. Folded proofs can use it to trace witness
rows with a host fallback. Small direct openings run on the host.

The default `--privacy structural` skips zero words and rings. Timing and
cache accesses can reveal witness patterns, and engine scratch may retain
data until reuse. Use `--privacy constant-time` (also `constant`) to pad
selected operations and scrub engine scratch. Guest execution, file access
and preprocessing can still depend on the inputs.

Eligible linked applications use B4 column commitments on the accelerated
CPU, CUDA, Metal and Vulkan engines. The verifier recomputes the panel
schedule from the relation and row counts. For a linked PQ or RV64IM job
with at least 513 active rows in one table, `--fold-k 1024` requests the
wide schedule. This option defaults to CPU unless you name a device with
`--engine`. See the [linked fold measurements](../../benchmarks/e2e/linked_folds.md)
for memory use and the effect of panel padding on small jobs.

For a small direct opening, use fresh output filenames.

```sh
spliff contract semvm --rows 1 --srel demo.srel \
    --statement demo.public --out demo.receipt
spliff verify demo.srel demo.public demo.receipt
```

Use a trusted relation and the expected public statement. Public input
bits are packed densely, LSB first, in table and row order. The application
metadata and counts follow. The stream ABI uses little-endian public words
per row and hint planes with one bit per instance. Packed streams transpose
32 rows at a time into the caller's planes. Row zero in a request always
means its starting offset. An incomplete last word has zero padding. The
backend chooses panel width and packing independently of record boundaries.

## ECDSA authorizations

```sh
spliff ecdsa p256-passkey --count 1 --engine cpu --profile compact
spliff ecdsa secp256k1 --count 2 --engine cpu --profile compact
```

The CLI uses reproducible test keys. For independent verification, build the
relation and statement from trusted public inputs with the Rust API. Both
workloads use linked tables and folded receipts, including at count one.
The direct scalar test covers only the range checks on `r` and `s`.
A single SHA-256 compression already exceeds the 13,312-coordinate limit
for a direct opening.

* `ecdsa::RelyingParty::passkeys` accepts a `Wallet` and a private `Passkey`
  per assertion. The verifier calls `RelyingParty::statement` with the
  expected challenge and enrolled commitment for each wallet. The exact
  JSON bytes come from `client_data_json`, with an unpadded base64url
  challenge, a fixed HTTPS origin and `crossOrigin` set to false. The
  37-byte authenticator data must have the expected RP ID hash and both
  presence and verification flags. The private counter is signed. The
  application handles registration, replay protection and counter policy.
  The commitment is SHA-256 over `SPLIFF/WebAuthn/v1`, the 64-byte key
  and a secret 32-byte salt. Reusing a public commitment links assertions.
* `ecdsa::secp256k1` and `ecdsa::ethereum_statement` take public
  `Ethereum` records with the transaction digest, recovered key, raw
  signature and recovery byte 27 or 28. `Ethereum::recover` constructs
  a record from a signature and digest. The relation enforces low s.

Both APIs use big-endian 32-byte coordinates and scalars, concatenated
as `X || Y` and `r || s`. Convert browser DER signatures before use.
The proof system is experimental. Authorization still depends on ECDSA.

## Fixture checks

To measure the median and p95 of 101 warm, in-process verifications of
each compact packet with a key reconstructed from the serialized relation,
run the standalone test. The CLI reports one verification per invocation.

```sh
SPLIFF_MEASURE_VERIFY=1 cargo test --release -p spliff-apps --test showcase -- --nocapture
```

Set `BATCH_DIR` to the directory with the three native `.batch` files
and `SOLCAP_DIR` to the Solana recording root.
The second command also constructs the deterministic
1,024-record ML-DSA batch and streams 2²⁴ Fibonacci retirements.

```sh
cargo test --release -p spliff-apps --lib --test lean_srel
cargo test --release -p spliff-apps --lib -- --ignored tree_batches full_batch mainnet full_fibonacci_stream
```

## Inputs and scope

* Hashes use deterministic inputs. The default streams transpose immutable
  inputs once into 64-row groups. Set `SPLIFF_SREL_DIR` to load emitted
  fixtures. Weighted SHA-256 and BLAKE3 use 20,465 and 15,962 wires
  per row, respectively, packing three and
  four rows per column. The Rust builder also supports variable BLAKE3
  lengths, counters and flags.
* What one hash row proves, with its output public and its input private:
  * `sha256`: one SHA-256 compression of a raw 64-byte block, started from
    the initial hash value. The relation fixes neither padding nor a
    length, so the output is the SHA-256 state after the first block of a
    message, not the digest of a message. Its eight words are stored
    little-endian.
  * `blake3`: the BLAKE3 hash of a 64-byte message.
  * `simon128`: one SIMON128/128 block encryption under a fixed public key.
  * `keccak`: one Keccak-f[1600] permutation of a private 1,600-bit state
    with the whole output public. This is not SHA-3 or SHAKE of a message,
    and every output has a preimage that anyone can compute.

  The SHA-256 and BLAKE3 tables are those of `srel/sha256.srel` and
  `srel/blake3.srel` followed by eight weighted rows that equate the
  chaining value with the initial value. `hashes::compression_batch`
  proves the emitted tables alone. Their chaining value is a free private
  input, so a row then says only that its output lies in the image of the
  compression function.
* The default Keccak-f[1600] table handles all 24 rounds in one row of
  102,724 wires with 1,600 input hints and a 1,600-bit output. Each
  internal boundary combines χ and the next θ in one adder per bit.
  The column quotient recovers the fifth θ bit. Standalone permutations
  need no Hotwire links. Each χ product is evaluated once, for 38,400
  scheduled AND operations in the permutation.
  `--fastbool` retains the linked round reference. Set `SPLIFF_SREL_DIR`
  to require specific hash fixtures, including the linked Lean Keccak
  fixture. Row counts and public statement layouts differ between the
  round and full-permutation schedules.
* `lamport-blake3` generates fresh one-time keys for two byte messages
  by default. Each row has two public 256-bit hashes and one public
  message bit. The matrix requires the BLAKE3 digest of a private 32-byte
  preimage to equal the key selected by that bit. Each byte uses eight
  independent key pairs. Save all three files to verify the same batch
  again. Regenerating the batch changes its public keys.
* Each tree record contains 32 public key bytes, 32 message bytes and a
  7,856-byte SLH-DSA signature or a 2,404-byte leanXMSS signature.
  leanXMSS also includes a four-byte index. SLH-DSA-SHA2 packs three WOTS+
  steps or three Merkle levels per row. leanXMSS packs two Merkle levels
  per row and hashes each active chain step in its Hotwire transition.
  The public record row checks the private digits and binds the final
  digest directly to the public root. The frontend checks every root
  and leanXMSS codeword before returning a witness.
* `slh-dsa-shake-128s` accepts 1 to 192 records. Without a file, the
  `fips205` signer generates deterministic examples using public test seeds.
  Each F or H uses one Keccak-f[1600] row with a full 32-byte address.
  The FORS and WOTS+ root hashes use three and five permutations respectively.
  `tree_relation` takes the concatenated public keys and messages.
* `ed25519` accepts 1 to 1,024 records of 32-byte key, 32-byte message and
  64-byte signature. A single key determines the joint lookup table for the
  batch. Without a file it signs distinct messages with a public test seed.
  `ed25519_relation` takes a key and message per record. Even a single
  strict verification exceeds the direct prover's coordinate limit and folds.
* `bls12-381-quorum` accepts one 81-byte rank bitmap (low bit first),
  43-byte FastFinal vote and 96-byte compressed G2 signature. The default
  certificate for slot 482658242 has 426 signers. The circuit checks at
  least 80% of stake in the 644-key epoch 1117 registry, assuming proofs of
  possession at enrollment. `bls12_381_quorum_relation` takes just the
  bitmap and vote. The standalone statement makes no ledger execution claim.
  For all three profiles, `spliff pq verify SUITE PUBLIC_RECORDS RECEIPT`
  uses the same public inputs as the corresponding Rust relation builder.
* ML-DSA-44 accepts a concatenation of 1,312-byte public keys, 32-byte
  messages and 2,420-byte signatures, interleaved per record. Without a file
  it signs deterministic benchmark messages using a public test seed.
  Each relation specializes to the public keys and messages. Public
  preprocessing derives the matrix, transformed public-key polynomials
  and `mu` for the empty context. To verify without the signatures, call
  `pq_sigs::ml_dsa44_relation(public, sample_blocks)` with concatenated
  `pk || message` pairs and one SampleInBall block count per record
  (normally 1). Use the returned bundle and statement with
  `VerifierKey::from_srel(bundle).verify(&statement, &receipt)`.
  The relation checks the strict z bound, canonical residues and 1,024
  pointwise NTT equations. Repeated keys use fixed coefficients. Mixed
  keys use pinned factors in a shared multiplication table. Each UseHint
  result contributes six bits to the seven SHAKE256 absorption blocks.
  The first 256 output bits are the SampleInBall seed. The sampler checks byte
  rejection, signs and the shuffle, normally using one permutation. Each
  extra squeeze adds one permutation and 136 byte trials. The verification
  key fixes the number of squeezes per record.
* The [eight RV64IM guests](guest/README.md) link at 0x10000. The compiled
  rollup authenticates two accounts and executes two payments per block.
  One proof covers all blocks, including root and balance continuity.
  Use `spliff rv64im rollup-chain --blocks 3 --statement chain.pub --out chain.receipt`
  and `spliff rv64im verify-rollup 3 chain.pub chain.receipt`.
  `fibonacci` is not an instance of the retirement relation. From five
  retirements on it uses a circuit specialized to that one binary, which
  proves the additions of the loop and takes the exit PC, the loop counter
  and the remaining registers as constants the host computes from the
  retirement count. The general retirement relation, used by the other
  six trace guests, decodes each instruction from the image and checks
  both source reads, arithmetic, control flow, memory accesses and
  destination writes. The public prefix binds the image digest, PC,
  registers and 32 output bytes. The verification key reveals the PC of
  every retirement, memory order, byte lanes and selected addresses.
  `rv64im::verifier` derives it by executing the prefix again. For flat
  binaries use `rv64im::execute_image` and `rv64im::image_verifier`.
  The [SSA measurements](../../benchmarks/e2e/rv64im_ssa.md) include
  ChaCha20 and an IPv4 header parser.
* Solana reads `blocks/shreds-*.bin`, the epoch footer and the SBNK journal.
  Each public FEC signature and root is checked against the scheduled
  epoch-1117 identity. The relation links SHA-256 Merkle paths to the
  signed roots, computes the Ed25519 SHA-512 challenge and checks 64
  four-bit windows over both bases. It binds the footer bitmap to both
  the four-fifths stake test and the aggregate public key. The slot
  reads 161 groups of four rank bits from one epoch-specific Shout ROM.
  Each address binds a fixed group index and its four signer bits. The
  addition circuit removes the fixed offsets after aggregation. The public
  FastFinal vote, compressed G2 signature and aggregate key feed the
  BLS12-381 POP check with XMD, the G2 map, two Miller inputs and final
  exponentiation. Arithmetic uses shared radix-65536 tables and fixed
  Hotwire copies. Regenerate old statements and verification keys.
  Slot 482653434 carries 445 votes for 482653432. Slot 482658242 uses
  its successor's 426 votes for the opened block id. These relations
  assume the supplied epoch registry, leader schedule and marker layouts.
  Both slots include one sBPFv3 transfer and the entire journal's LtHash
  update. The earlier certificate does not finalize slot 482653434.
  To check every linked signature row and the mutation cases, run
  `cargo test --release -p spliff-apps --lib solana_slot::crypto -- --include-ignored`
  with `SOLCAP_DIR` set.

## Solana VM

Run a single-frame transfer or supply raw little-endian sBPF text. The
bundled guests implement direct owner-authorized SPL Token transfers
between two initialized non-native accounts, or the lamport transfer
operation of the native System Program. They are small v3 programs
written for this frontend. They assume signer privileges at entry.
The scope excludes ELF loading, CPI, syscalls, fees, and the deployed
Token program's other instruction paths.

```sh
spliff solana-vm --srel transfer.srel --statement transfer.pub --out transfer.proof
spliff verify transfer.srel transfer.pub transfer.proof --vk-digest "$TRANSFER_VK"
spliff contract sbpf-spl-transfer --replay transfer.proof
spliff solana-vm system-transfer
spliff solana-vm arithmetic
spliff solana-vm text-v3 --input program.bin --rows 4096
```

Raw text starts at slot zero. Register r1 points to the empty input region.
The initial r10 is at the end of the first frame in v3 and the end of
the stack in v2. Register r0 on exit is public.
The instruction bound defaults to 65,536. The supported subset includes
64-bit arithmetic, comparisons, bitwise operations, shifts, endian
conversion and 1/2/4/8-byte memory operations including unaligned
accesses. The 32-bit ALU supports ADD, SUB, MOV, AND, OR, XOR, LSH,
RSH, ARSH and v3 NEG. V2 MOV32 from a register sign extends, as do
v3 ADD32 and SUB32. The other supported ALU32 results zero extend.
Use `text-v2` for PQR signed division and remainder. In v3
the same instruction class denotes 32-bit branches. Unsupported opcodes,
invalid branch targets, division traps and incomplete runs fail closed.

The key specializes the opcode schedule, shift counts, equality paths,
effective addresses and account identities. Straight-line ALU blocks
share register reads and writes across up to 64 instructions. Every
fetch and PC transition remains linked. Regenerate keys and statements
when changing the layout. Use an expected key and statement. Each register
or aligned RAM word has two exact 32-bit Twist lanes sharing an address.
The public transfer statement includes r0, source before and after,
destination before and after, amount, 32 pairs of pre/post lattice
blocks, parent, signature count, PoH and bank hash. Images use little-endian
lamports followed by data, executable byte, owner and key. A zero balance
removes the image. The receipt binds RAM to both halves of every BLAKE3
XOF block, all 1,024 modular differences and the final two SHA-256 hashes.

The combined proof uses the bundled transfer selection for the requested
slot. The key fixes account identities and BLAKE3 tree layouts. Check
the public starting lattice digest with `capture_verifier`. Each non-guest
change subtracts a preimage hash and adds a postimage hash modulo 65,536.
One equation per coordinate covers up to six changes, with copies between
consecutive groups. Because the updates commute, the two guest records
can run last. Their public starting lattice must equal the journal's
last write at every coordinate. The final SHA-256 digest must match the
bank hash inside the signed footer.

The public block row includes the slot, bank hash, block id and certificate
target, in that order. Slot 482658242 uses a successor vote for 482658242
and its block id. Slot 482653434 has an in-footer vote for 482653432.
Use `--require-finality` to reject the latter. Registry membership,
proofs of possession and leader scheduling are external assumptions.

For verification, supply the expected slot and SHA-256 of the starting
lattice (1,024 little-endian u16 values) from trusted prior state. Supply
either a trusted BLAKE3 digest of the exact encoded relation or a local
trusted capture and transfer selection from which to rebuild the key.
The receipt and its accompanying files cannot supply these trust anchors.
Regenerate keys and receipts when changing the selection or statement
layout. In Rust, pass these inputs as `CaptureExpectation` to
`capture_verifier`, then call `verify_hiding` on the returned key with
the same statement, proof and intended profile.

```sh
spliff solana 482658242 --input "$SOLCAP_DIR" --profile zero-abort \
  --srel slot.srel --statement slot.pub --out slot.proof
spliff solana verify 482658242 slot.srel slot.pub slot.proof \
  --pre-lattice-digest "$PRE_LATTICE_DIGEST" --vk-digest "$SLOT_VK" \
  --require-finality --profile zero-abort
```

The linked B4 route uses five columns on supported engines. The
`solana_metrics` example accepts `slot 482658242 DIR` and
`verify DIR VK_HEX 482658242 PRE_LATTICE_HEX`. Other journal entries
are account changes supplied to the proof. Their transaction execution
and authorization remain outside the guest.

To override the selection, use zero-based SBNK
record indices. The JSON file supplies `source`, `destination`, `amount`
and optionally `program` as an array of v3 instruction bytes.

```sh
pair=crates/spliff-apps/fixtures/solana/spl-482658242.json
spliff solana-vm 482658242 --input "$SOLCAP_DIR" --full-trace "$pair"
spliff solana 482658242 --input "$SOLCAP_DIR" --full-trace "$pair" --sample
cargo test --release -p spliff-apps --lib solana_slot::sbpf_vm -- --include-ignored
cargo test --release -p spliff-apps --test sbpf_interop sbpf_vm
```

The first command checks the journal, folds the other records into a
fixed starting lattice and proves the selected execution ending at the
footer bank hash. The second samples the combined slot relation, where
the selected entries also connect to the journal and signed footer.
Matching a pair of net changes does not identify the historical
transaction or prove the instruction stream of the whole slot.
The mainnet test expects both captures. Omit `--include-ignored` to
exercise the local fixtures only. For a separate codec and schedule
check, run `lake env lean --run CheckSrel.lean ../transfer.srel`
in the Lean project after building `Spliff.Srel.Codec`.

## Application metadata

The `SPLIFF-APP` payload is bound by the statement digest. Applications
must supply the expected context independently. In particular,

* For a Solana slot, pin the slot, starting lattice digest and exact
  capture key as described above. For sBPF text, pin the program digest and
  derive the program relation. For net changes, supply the expected bank
  hash from the trusted footer. A digest in the trailer alone proves no
  link to these inputs.

## Streaming co-inference

The [Qwen4 integer block reader](src/co_inference/qwen4.rs) checks 40 layers
per token with a single folded SPLF60 receipt. Each layer has a 2048-channel
router input, 256 scores, eight routed experts and one shared expert. Each
expert has 512 intermediate channels. The public statement reveals all
block inputs, ordered winners, mixed outputs, token IDs and epoch boundaries.
The caller supplies authenticated openings of the active matrices. See the
[wire format, arithmetic and reproduction commands](../../benchmarks/e2e/qwen4_blocks.md).

```sh
spliff zkml co-infer --input "$MODEL" --trace inputs.q8 --statement blocks.stmt --out blocks.spliff
spliff zkml co-infer --input "$MODEL" --statement blocks.stmt --verify blocks.spliff --tamper
```

Use `qwen4::Session::push_layer` to supply full traces, or
`qwen4::LayerTrace::execute` to run the integer block. Call `commit` after
the fortieth layer, `pause` at turn boundaries and `seal` for a snapshot.
Use `qwen4::verify` with the expected statement. The proof covers the MoE
blocks. Attention, input conversion, sampling and the source of the log
remain external.

### Unit-test fixture

The self-contained demo runs a two-layer integer MoE with eight token IDs,
four activation lanes and two selected experts out of four. Each turn
starts with a prompt ID and feeds each output back as the next input.

```sh
spliff zkml co-infer --fixture --tokens 4096 --turns 4 --tamper \
  --model-pub model.pub --statement tokens.bin --out proof.bin
spliff zkml co-infer --fixture --verify proof.bin --model-pub model.pub --statement tokens.bin
```

Use the same `--profile compact|zero-abort|stat-lhl` on both commands.
The second command needs no weights or trace. For an independent check,
pin the model key and supply the expected token log. The in-tree
`ModelCommitment::digest()` is
`ed6c88d62dcd22afb858a4a52e1c0bba9f0b687db4c648de976ee44f14a8c0d0`.
The Rust helper
`co_inference::encode_statement` builds that log from ordered input/output
pairs and epoch boundaries. A valid proof authenticates those pairs. The
caller determines which inputs are prompts. Changes to speculative drafts
that were discarded before sealing are outside the statement.

The sidecar seals each 1,024-token epoch and each turn's partial tail.
The in-band timer includes time blocked on the bounded background queue.
The CLI reports process RSS separately from allocated bit-plane and
selector bytes. The private buffer is reused. The public log takes
`40 + tokens + 2 * epochs` bytes and is separate from the receipt.

One masked SPLF60 direct opening binds the eight transition columns and
the PM60 model image. Public selections determine each epoch's Gram,
Bin1 and 18 signed folds. The prover checks Gram and Bin1 locally. The
verifier checks the bit and routing equations on the committed columns
and reconstructs the selection coefficients for the final E4 identity.
The receipt discloses the model projection `V = eq(r)ᵀ W`. Use
`verify_co_inference` for this application-specific transcript. The
sidecar skips inactive expert projections, so timing and memory access
patterns can depend on routing.

With `--input DIRECTORY`, supply `ud-q4km.pub` and both pinned shards
under `DIRECTORY/UD-Q4_K_M/`. The demo authenticates 13 layer-zero
matrices and selects 64 integer coefficients for a one-layer model.
Four shared gate rows serve as the router. The pinned catalog selects
the corresponding [public setup key](fixtures/qwen4/ud-submatrix.pub)
for standalone verification. This claim excludes floating-point
dequantization, attention, KV state and full Qwen generation.

## Qwen4-35B-A3B

### Unsloth UD-Q4_K_M

`spliff zkml unsloth-q4km --input DIRECTORY --layer 0 --position 0`
proves the 27 active integer projections and stable top eight for a
public schedule. `unsloth-q4km-routers` covers all positions and layers.
The [GGUF benchmark](../../benchmarks/e2e/unsloth_qwen4_35b_q4km.md) includes
the pinned download, catalog setup and public input fixture. Use
`unsloth_gguf::verifier` with an independently chosen schedule.
`unsloth_gguf::verifier_for_statement` takes the claimed schedule from
the statement and checks the headers and trailer against the requested
scope, tokens and catalog. Verify the proof against that same statement.
The receipts expose intermediate values and leave floating-point
operations outside the relation.

### Q4TEXT02 checkpoint

The [checkpoint benchmark](../../benchmarks/e2e/qwen4_35b_real.md)
has preparation commands, timings and the scope of each statement.
All commands require the private capture directory on the proving side.

* `qwen4-35b-down` authenticates the top expert's entire down matrix
  in layer 0 and checks the 2,048 products with Boolean partial products.
* `qwen4-35b-expert` covers gate/up and down for that expert.
  `qwen4-35b-top8` covers the eight routed experts, sharing one input
  across all gate/up products. `qwen4-35b-moe` adds the five W8 router
  and shared-expert products, authenticated against the dense catalog.
  Each signed dot in these three cases uses 512 unsigned product
  links with offset corrections and a single weighted integer sum.
  These projection commands use the last position of a prefix selected
  by `--rows` (default 48). Each proves one position.
* `qwen4-35b-routers` checks all 2,560 stable top-eight decisions, the
  ranked ID stream and the selected leaves against the catalog.
* `qwen4-35b-greedy` checks up to 16 greedy decisions over 248,320
  ordered binary32 scores per position.

Use the `qwen4_35b` module's public key constructors with the expected
digests for these subclaims. A prover-supplied digest alone cannot
establish that the model generated the scores. The FP32 transitions
between matrix products remain outside these receipts.

### Private projection inspection

`spliff zkml qwen4-35b-a3b --input "$Q4_DIR" --sample` inspects the routed trace.
A missing or malformed capture is an error.

`Q4_DIR` needs the recorded `trace/projections` (or `projections`),
`weights/layers.{0..39}.mlp.experts.{gate_up_proj,down_proj}` and
the native setup catalog `index`. The packet supplies 48 prompt IDs
and 16 continuation IDs. The host checks selected W4 pages against
the pinned expert catalog.

Use `--rows 16` through `--rows 64` to select a prefix of the recorded
positions. The default processes all 64 with structural zero skipping.
Each of the 40 layers has eight 256-bit one-hot selectors per token.
Integer port equations enforce distinct IDs and select all 32 bytes
of each native `Q4PM60K1` expert leaf. SiLU, inverse RMS and exponential
tables use the same single-chunk construction. None adds a Shout
sumcheck. Only the selected slots generate signed W4 by offset-binary
A8 dot products with INT32 results. That removes 96.875% of the expert
dot rows relative to evaluating all experts. At 64 tokens the 125,829,120
remaining rows span four signed folds with global Hotwire cycle numbers.

The local inspection API `qwen_with_router` keeps selector hints
private by default. `RouterPrivacy::PublicSchedule` exposes eight ID
bytes per token per layer. The replay host can see both file offsets
and timings. Pass the catalog bytes to `qwen_with_catalog` to require
local page checks. This inspection path emits no inference proof.
Use `qwen4_35b::verify_components` for the public set of projection
and decision receipts.

The default suite checks the 40-layer synthetic layout, CPU folds and
faults in the integer ports. To also construct a PM60 receipt for the
small router and activation fixture and verify it against CPU replay, run

```sh
cargo test -p spliff-apps --lib private_router_receipt -- --ignored
```

## Contracts

`--rows` counts independent instances of the following workloads.

"Private" describes which wires are hints and which are statement bits.
These workloads use folded receipts. Check the complete transcript with
`VerifierKey::verify_hiding` and the intended terminal profile. Older
receipts with deterministic tree roots allow candidate-witness tests.

* `shielded-transfer` proves a private split into payment and change.
  A bearer note holds a `u64` and a secret 32-byte blinding. Generate
  independent uniform blindings and deliver openings privately. Anyone
  who knows an opening can spend the note. Each BLAKE3 block contains
  the blinding, little-endian value and 24 zero bytes. Separate public
  keys distinguish commitments, nullifiers and Merkle nodes. Two
  32-bit limb equations use a single carry and forbid overflow.
  `shielded_transfers` publishes the spent, payment and change commitments
  followed by the spent nullifier, each 32 bytes. The spent commitment
  identifies the input. To keep it private, `shielded_transfers_with_paths`
  replaces it with the Merkle root and checks up to eight private levels.
  Each path lists sibling digests and right-child flags from the leaf up.
  The frontend checks duplicate nullifiers within its batch. A ledger
  must authenticate the first digest and enforce nullifier uniqueness
  across all accepted spends, including within a single receipt.
* `semvm` batches WETH9 and SPL balance conservation with public amounts
  and checked arithmetic. Use `weth9` or `spl` for one asset. The Rust
  `transfers` entrypoint accepts caller-supplied distinct-account records.
* `certified-opt` combines `auction` (64 orders) and `flow` (16 nodes and
  32 arcs). Each checks capacities, balance and complementary slackness.
* `homomorphic-delegation` runs the 2-of-3 example. Use
  `threshold_delegation(instances, Threshold::new(t, n)?)` for other
  committees. Each public 16-hop example uses canonical residues modulo
  `P60 = 2^60 - 399`. Two 30-bit limb equations check each modular
  identity. Staging forward differences in groups of at most eight
  bounds the signed quotients and carries. Each hop checks degree bounds,
  addition and both worker images. Committee sizes depend on row capacity.
* `heterogeneous-dag` uses the seven original wide-profile Lean cones.
  The public inputs are 136 source bits per execution. The public
  results are the BLS canonicality bit and the 64-bit RV result.
  Seven private Hotwire copies connect the tables on every row, and
  eleven pins fix constant operands. At 65,536 executions each link
  splits into two runs of 32,768 rows.
  The example uses deterministic fixtures, so their values can be
  recomputed independently.

Use `spliff verify` with a trusted relation, statement and standalone proof.
Legacy replay-bound receipts require the original workload and `--replay`. Check
[the verifier modes](../spliff-verify/README.md) before using a receipt.
Explicit linked receipts can disclose witness values.

### PM60 custody and aggregate privacy

`DelegationKey::deal` independently Shamir-shares every PM60 witness and
mask coefficient. `Custody::audit` checks the interpolated result and
each supplied commitment and projection against the dealer's assigned
opening, including errors that cancel. Authenticate roster positions
before attributing a failed equation to a person. Invalid committees
return an error without accusations.

`DelegationKey::aggregate_setup` samples one independent row for each of the
`PM60_RANK` commitment rows and sizes the ternary mask for the full rank. The key pins the threshold
and complete roster size. Each opening has absolute coefficients at most
N and Euclidean norm at most 2^19, including message and mask. Setup
rejects dimensions whose worst-case honest sum exceeds that bound.
Binding assumes Module-SIS at difference radius 2^20 for this matrix.
Use fresh `masked_binary` inputs and publish only the
commitments and the two integer totals from `open_aggregate`. Check them
with `verify_aggregate`. The privacy guarantee assumes uniform setup and a
static passive coalition leaving at least two honest parties. Individual
projections and Shamir evaluations fall outside this experiment.

`m_mask(d, n, t, 128)` returns a width per participant per prime.
[Zhao, Theorem 1.3](https://eprint.iacr.org/2026/3579) gives the exact
minimum of 15 for degree 1024, one binary message, one row, up to 1024
participants and primes 12289 or 12251. The second-moment baselines are
23 and 17 respectively. For SPLIFF's degree-256 B4 and degree-64 PM60,
the code uses the full key ranks from `spliff-core` and reports sufficient
finite bounds with `proved_minimum = false`. B4 requires independent
masks in its two limbs.
Use `MaskRing::width` to specify another row count.
