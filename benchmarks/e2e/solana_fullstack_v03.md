# Solana slot proofs in v0.3

The original standalone SPLF60 receipts covered 48 tables per capture. The
[measurements](solana_fullstack_v03.csv) use the default `spliff solana`
command with the bundled SPL transfer selection.

| Slot | Prove s | Peak RSS GiB | Proof bytes | Native ms | Wasm ms | Native rejected | Wasm rejected |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 482658242 | 595.467 | 31.91 | 291,140 | 8,032.661 | 17,128.967 | 11 / 11 | 11 / 11 |
| 482653434 | 653.122 | 37.85 | 287,917 | 3,771.815 | 8,377.493 | 11 / 11 | 11 / 11 |

Both one-core verifiers accepted both original receipts. Each rejected
every mutation. Wasm linear memory reached 2.24 GiB and 2.26 GiB,
respectively, including the verification key and the mutation trials.

## Linked B4 relations

These are fresh encodings of the same captures with the public starting
digest and explicit certificate target. The sizes above refer to the
original proof format and measurements.

| Slot | Tables | Link descriptors | Link bytes | Relation bytes | Statement bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| 482658242 | 41 | 288,555 | 7,906,493 | 30,625,473 | 11,537 |
| 482653434 | 42 | 350,247 | 9,597,010 | 35,267,905 | 8,281 |

For 482658242 the original measurement recorded 84,641,148 relation
bytes. The checkout immediately before this change already produced
53,743,668 bytes with 1,488,595 descriptors. The updated relation
represents 1,970,027 link instances with 288,555 descriptors. Grouping
interleaved copies and pins into strided runs and reducing the number
of pairing rows lowered the link payload from 31,728,110 to 7,906,493
bytes. The remaining 22,718,980 bytes include matrices,
schedules, memories and ROMs. Link bytes are the difference between
canonical encodings with and without the bindings.

Before the pairing update, a separate matrix per eight validators used
121 tables and 42,114,611 bytes for 482658242. With one shared reader
the same pairing circuit used 41 tables and 31,760,688 bytes.
In the slot circuit, each group of four votes selects
one of 16 precomputed points. All 161 groups share one lookup table.
The group index is fixed, and each selection uses the public rank bits.
The key includes every subset and is independent of the signer bitmap.

## Five-column CPU proof for 482658242

The Solana and CPU proof sources match `90861fc`. The CLI selected AVX2
VNNI with K = 1,024, the zero-abort profile, structural privacy and 16
Rayon threads. The full process peaked at 3,320,876 KiB (3.17 GiB).
CPU time and memory access in this mode can depend on witness data.
Constant-time proving and GPU memory were not measured for this slot.

| Measurement | Original | Linked B4 |
| --- | ---: | ---: |
| Relation bytes | 84,641,148 | 30,625,473 |
| Peak RSS GiB | 31.91 | 3.17 |
| Prove s | 595.467 | 656.838 |
| Receipt bytes | 291,140 | 693,200 |
| Load average at launch | 25.17 | 48.31 |

Relation size fell 63.8% and peak RSS fell 90.1%. The proof took 10.3%
longer on the shared host. The measurements are single runs under
different loads. An intermediate build before the pairing update took
571.177 s and peaked at 3,361,832 KiB with a 31,760,688-byte key.

The prover builds hint tiles as needed and batches large link polynomials.
It regenerates early opening digits from the same committed inputs and
masks. For this run, link processing took 47.928 s, the first opening
commitment took 188.163 s and opening layers took 218.007 s.

The serialized relation and statement matched an independent capture
build byte for byte. The native CLI rebuilt the expected key and verified
the proof with same-slot finality required (7,874 ms inside verification).
The digest-pinned driver with one Rayon thread took 7,766 ms and rejected
12 statement mutations and two receipt mutations. Separate CLI checks
rejected deleted and redirected bank links, a second exit or quorum row,
an incorrect starting digest and an incorrect slot. The link checks also
failed when given the changed key's digest. The historical Wasm numbers
above do not cover this receipt.

## What the proof covers

| Slot | FEC signatures | FastFinal target | Signers | Journal records | Source → destination | Amount in base units |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| 482658242 | 28 + 30 | 482658242 | 426 / 644 | 1,337 | 100 → 464 | 220,000,000 |
| 482653434 | 24 | 482653432 | 445 / 644 | 1,452 | 6 → 432 | 22,814,158 |

The first capture includes the successor's signed shreds. Its certificate
targets the opened block ID. The second capture proves a certificate for
an earlier slot and makes no finality claim for 482653434.

Ed25519 checks authenticate the FEC roots computed along SHA-256 shred
paths. The signed bitmap feeds both the four-fifths stake comparison
and the BLS12-381 aggregation and pairing check. On the bank side, the
original key fixed the initial lattice, account identities and hash tree
shapes. Current keys take the initial lattice digest as a public input.
Every non-guest change uses all 32 BLAKE3 XOF output blocks per live
image. The current journal batches six pairs of account images per
lattice update and links all 1,024 coordinates across groups.
The VM consumes the resulting lattice and executes the selected transfer
in 38 sBPFv3 instructions. The resulting bank hash must match the signed
footer.

This is one selected transfer per recording. The bundled guest implements
the transfer with signer privileges supplied at entry. Matching two net
account changes cannot identify the historical transaction. The other
journal entries are supplied as account changes, without proving the
programs that produced them. The key assumes the epoch registry, leader
schedule and capture layouts. Use an expected key and public statement.
See [the application scope](../../crates/spliff-apps/README.md#solana-vm).

## Original measurement method

One fresh process per proof on a shared Linux x86-64 CPU with AVX2,
16 Rayon threads, Rust 1.99.1 and the zero-abort profile. Proving time
is the CLI proof interval. Capture preparation, file I/O and subsequent
verification are outside that interval. GNU time measures the whole
process's maximum resident set size in KiB. These are single observations
under load. The CSV gives the one-minute load average at prover launch.
The receipt size excludes the reusable relation and the
statement, which are reported separately.

The prover used the integrated v0.3.0 working tree with E4 links. The
standalone readers were built from `7f78ea6`, which also caches dense
20-bit selectors for the larger account table. That revision regenerated
both serialized keys and statements byte for byte. Proving times include
the earlier selector evaluation. Proof randomness and machine load can
change the results of a rerun.

The original driver used the serialized key, statement and proof.
Native verification uses the CLI's first timed
`vk.verify` after key preparation. Wasm measures the first call to
`verify_receipt` after `init_vk` in a fresh zero-import instance on Node
26.13.0. Both run pinned to one logical CPU. The driver checks the bank
hashes against the journals' recorded digests, the certificate targets,
signer counts and transfer amounts before timing.

Each verifier also checks nine independent statement bit flips in the
signer bitmap, amount, post-lattice, bank hash, first Ed25519 signature,
first signed root, BLS signature, aggregate key and block ID. Two more
trials change the receipt's key digest and first root commitment. These
checks use the original proof or statement as appropriate. The application
tests separately exercise changed witnesses and recomputed hash rows.

## Run the current B4 benchmark

The [driver](solana_fullstack_v03.mjs) expects the current public
starting lattice digest and certificate target. Regenerate the receipts
and keys. The native path calls `spliff solana verify` and rebuilds the
expected key from the trusted capture. To time offline verification, set
`SLOT_VK` to the BLAKE3 digest of the independently generated key for
that slot. The raw Wasm benchmark uses SHA-256 for its external key
check and tests the proof verifier only. Set `TRUSTED_KEYS` to a directory
containing independently generated `SLOT/relation.srel` files.

Use fresh output directories. Set `SOLCAP_DIR` to the capture root with
both block directories and the three shred files. Install the Rust
`wasm32-unknown-unknown` target and choose an allowed logical CPU.

```sh
set -eu
export CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=8
export RAYON_NUM_THREADS=16 SPLIFF_FOLDED_TIMINGS=1
export MALLOC_ARENA_MAX=6 MALLOC_MMAP_THRESHOLD_=65536 MALLOC_TRIM_THRESHOLD_=131072
cargo build --locked -j16 --release -p spliff-cli --bin spliff
CARGO_PROFILE_RELEASE_LTO=fat \
RUSTFLAGS="-C target-feature=+simd128 -C opt-level=3 -C lto=fat -C codegen-units=1 -C embed-bitcode=yes -C strip=symbols" \
  cargo rustc --locked -j16 -p spliff-verify --no-default-features --features wasm \
  --release --target wasm32-unknown-unknown --lib --crate-type=cdylib
target=${CARGO_TARGET_DIR:-target}
bin="$target/release/spliff"
wasm="$target/wasm32-unknown-unknown/release/spliff_verify.wasm"
driver=benchmarks/e2e/solana_fullstack_v03.mjs
for slot in 482658242 482653434; do
  mkdir "$slot"
  /usr/bin/time -f 'peak_rss_kib=%M' "$bin" solana "$slot" --input "$SOLCAP_DIR" \
    --engine cpu --profile zero-abort --srel "$slot/relation.srel" \
    --statement "$slot/statement.bin" --out "$slot/proof.bin"
  taskset -c "${CPU:-0}" node "$driver" native "$bin" "$slot"
  export SLOT_VK_SHA256=$(sha256sum "$TRUSTED_KEYS/$slot/relation.srel" | cut -d' ' -f1)
  taskset -c "${CPU:-0}" node "$driver" wasm "$wasm" "$slot"
done
```
