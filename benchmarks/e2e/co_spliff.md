# co-SPLIFF communication experiment

The [measurements](co_spliff.csv) include an archived M2 Max cohort (rustc 1.98.0-nightly) and a separate SIMON128/128 run on a shared AMD EPYC Milan (rustc 1.99.1, release, one Rayon thread, phase timings enabled). The SIMON run used the v3 folded verifier and a rank-24 statistical terminal. Compare timings only within a cohort. Each case runs the three parties sequentially within one process. Use synthetic data only. The simulator assumes private point-to-point links, authenticated broadcast, fresh pairwise keys, and at most one passive observer. It provides neither process isolation nor network security.

```sh
cargo build --release --locked -p spliff-cli --bin spliff
RAYON_NUM_THREADS=1 target/release/spliff cospliff all --csv > target/co_spliff.csv
cargo test --locked -p spliff-apps --lib co_spliff::
demo=$(mktemp -d)
target/release/spliff cospliff shielded --srel "$demo/note.srel" \
  --statement "$demo/note.pub" --out "$demo/note.proof"
target/release/spliff verify "$demo/note.srel" "$demo/note.pub" "$demo/note.proof"
```

## Reading the rows

* **shielded** in the archived CSV measured the earlier short commitment circuit. The current `rep3_trace_owner_pcs` workload evaluates all four BLAKE3 blocks under REP3. This exceeds the 8,192-coordinate direct limit. Each party sends one bit-packed component privately to the original input owner. The owner combines the three components, checks the row and supplies it to the standalone folded prover. The proof traffic column counts that return round. Only the trace uses three parties. Here `n` counts wires.
* **simon128** evaluates 68 rounds of SIMON128/128 on one block. Its 128 output bits are public. As with the current shielded transfer, the parties return the trace privately and the input owner proves it. Run `spliff cospliff simon128 --csv` for a fresh measurement.
* **gram128** and **gram1024** measure a separate arithmetic stage on a synthetic binary matrix with `n` rows and `k` columns. The owner provides replicated additive shares modulo 2^32. One broadcast opens the upper triangle. The parties derive 18 signed projections using the verifier's alpha sampler and keep their folded components private. After timing, the harness compares every opened entry with independent packed popcounts. Unit tests reconstruct every folded entry and compare against integer matrix multiplication. This stage omits commitments, proof of consistency and closure.
* **blake3** and **sha256** evaluate the full compression schedules. Here `n` counts wires. At 16,090 and 20,562 wires they exceed the 8,192-coordinate single-table direct limit. Unit tests compare all output wires with the scalar interpreter. Empty receipt or timing cells mean that operation was absent.

## Accounting

The wall clock starts after key construction and input sharing. It includes fresh setup, all local computations, serialization and delivery of all party packets, and for direct receipts one verifier self-check. The reported trial is the median by elapsed time among five fresh runs after one warm-up. A second key decoded from the serialized relation checks the receipt and rejection of a changed statement. Verification time is the median of 21 further warm calls on that key.

The input owner sends two components to each party in one fanout. Its bytes are listed separately. The three parties exchange 32-byte pairwise keys. Direct proofs additionally use two offline field-word exchanges per wire to create random bits shared in both domains. The online conversion opens a masked bit per wire in one exchange. Boolean products are packed to the next byte per nonlinear layer. Local copies and public inputs are free. The model excludes transport headers, authentication and network buffering.

`online_bytes_per_party` counts each broadcast once. The WAN columns count two unicast copies for every broadcast and one copy for every neighbor message. The total party columns include setup. For a direct proof with r row variables and w transmitted response rings, the broadcast payload in bytes per party is

```
2 × 24 × 512   commitment and nonce images
+ r × 192      three Slot8 evaluations per row round
+ 128          final pair of multiplicands
+ 6 × 512      three witness ties and three nonce ties
+ w × 512      response in the ring
```

There are r + 4 broadcasts. Only two evaluations per row round enter the serialized receipt. Every Gram broadcast contains 4 k(k+1)/2 bytes. Neither Gram accumulation nor sumcheck uses Beaver triples. The local column fold sends zero bytes.

The latency columns add 50 ms per serialized round to the same measured local time, ignoring bandwidth. `model_online_50ms` includes online exchanges. `model_all_50ms` adds setup and one owner fanout. For the separate Gram stage, `model_with_rows_50ms` adds log2(n) hypothetical row rounds and `model_log2_nk_50ms` substitutes log2(n k) rounds for Gram plus rows. These are synchronization models, with no additional computation charged on either side. On a direct proof k = 1, so the two schedules coincide. No other proving system was timed.

## What is hidden

The [implementation](../../crates/spliff-apps/src/co_spliff.rs) never reconstructs a witness in the shared evaluator or prover. The input owner and test oracles are separate. For a fixed public opening and ideal uniform edge masks, changing the two honest contributions by opposite amounts translates the unseen edge mask bijectively. This is the conditional property exercised by the view test. BLAKE3 expansion gives a computational model for those masks.

The whole Gram triangle is public, including column Hamming weights and pairwise overlaps. The direct parties also learn the unrounded aggregate images. The short response uses independent bounded uniform contributions and a minimum-magnitude lift. Successful verification under wire tag 4 checks the verifier equations and bounds. A shifted bounded uniform response has witness-dependent support. The single-prover distributional guarantee does not transfer to this sampler. The source budget check covers one independently sampled salt contribution under the repository's slot collision assumption. It does not establish a statistical distance for the joint transcript.

A private deployment would need a distributed sampler with a joint-view argument, secure handling of the exact images, and a commitment to the shared Gram matrix if counts must stay hidden.
