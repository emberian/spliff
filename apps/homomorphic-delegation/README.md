# Homomorphic delegation

A dealer runs SHA-256 compression or fixed-key SIMON in 64 columns of 64 lanes. The [single-cone library](../../prover/libspliff/include/spliff/zk_prover_verifier.hpp) produces and verifies one `SPLF` proof per receipt. The dealer uses the same [B4 block images](../../prover/libspliff/include/spliff/block_pins.hpp) for the delegation checks and for the proof.

## Run

Use Apple Silicon, Xcode with Metal 4, make and Python 3. From this directory run

```sh
export PYTHONDONTWRITEBYTECODE=1
make -j2 test
make tamper
make replay
```

For a shorter validation build, run `make -j3 quick`. This selects `-O1`
for the C++ binaries. A subsequent `make -j3 all` rebuilds them with the
default `-O3` for measurements.

`make test` proves and verifies a seeded 2-of-3 SIMON batch. `make tamper` runs the repository mutation suite for that case. `make replay` runs both circuits through all four modes. `python3 -B replay.py --controls` also exercises the verifier after file integrity checks. For a single case, try `python3 -B replay.py delta sha --controls`. Set `SPLIFF_CPU=1` for CPU proving.

Use `./suite all sha PREFIX` or `./suite all simon PREFIX` to keep all
four receipts. The suffixes are `.seed`, `.tape`, `.delta` and `.stream`.
Each circuit uses one workspace with fresh private inputs and masks per
mode. Workers reuse their 64-lane scratch across columns. Delta retains
the previous first block of the edited column only.

For individual receipts, use a separate prefix per invocation.

```sh
dir=$(mktemp -d)
./suite seed sha "$dir/a" 2 3
./suite tape simon "$dir/b" 3 5
./suite delta simon "$dir/c"
./suite stream sha "$dir/d"
./verify "$dir/b.public" "$dir/b.proof" controls
```

## What each receipt certifies

* **Seed and tape.** The [dealer](blind.hpp) Shamir-shares the first witness block and its blinding vector over each B4 prime. Seed mode expands local random seeds. Tape mode draws explicit random coefficients. Each simulated worker applies the library's linear commitment to its share. The verifier interpolates every threshold subset of worker images at zero and compares every coordinate with the corresponding proof-bound image. For 2-of-3 there are three subsets. For 3-of-5 there are ten. A receipt contains all worker images. This checks consistency of the responses, without authenticating the identities of remote participants.
* **Delta.** [One input bit changes in one column](delta.hpp). The dealer recomputes that column by adding the committed signed differences of witness and blind, and compares with full recomputation. The verifier substitutes the old image at the declared index and checks the prior state digest. Authenticate that digest against the expected starting state. The receipt proves the updated computation and a change to one committed column. The exact number of private bit edits is a fixture property.
* **Stream.** [Sixteen ordered checkpoints](ratchet.hpp) each cover four columns. Each link hashes its predecessor, index, circuit digest, blinded images and public output planes. The verifier recomputes the chain. One proof settles all 4,096 instances. Authenticate the expected checkpoint chain when the live history matters.

SHA publishes the compression output. The SIMON descriptor places both plaintext and reversible ciphertext in the committed input prefix and exposes only equality residuals fixed to zero. The public file holds the profile, public planes where applicable, blinded block images and mode records. The library binds those records before sampling the projection challenge. Private share tapes, masks and witness inputs stay with the prover.

The public file ends in an unkeyed checksum of the pair. File mutations exercise this check. `verify … controls` separately tests raw proof changes, changed commitments, faulty or missing workers, a second dirty column or reordered checkpoints as applicable. The standalone verifier has no Metal dependency.

## Historical comparison

The earlier manuscript measurements included 77,032-byte SHA and 88,048-byte SIMON settlements, with 14,032 file mutations rejected across all workloads. They used the previous format.
