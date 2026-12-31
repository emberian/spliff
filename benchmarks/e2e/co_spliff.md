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

* **shielded** in the archived CSV measured the earlier short commitment circuit. The current `rep3_trace_owner_pcs` workload evaluates all four BLAKE3 blocks under REP3. This exceeds the 13,312-coordinate direct limit. Each party sends one bit-packed component privately to the original input owner. The owner combines the three components, checks the row and supplies it to the standalone folded prover. The proof traffic column counts that return round. Only the trace uses three parties. Here `n` counts wires.
* **simon128** evaluates 68 rounds of SIMON128/128 on one block. Its 128 output bits are public. The compact relation fits a direct tag-5 receipt. The archived measurement used owner finalization with a wider relation. Run `spliff cospliff simon128 --csv` for a fresh measurement.
* **gram128** and **gram1024** measure a separate arithmetic stage on a synthetic binary matrix with `n` rows and `k` columns. The owner provides replicated additive shares modulo 2^32. The parties broadcast commitments to the shares and derive 18 signed projections from the transcript. They open the masked differences between the two ways of folding the Gram matrix. After timing, the harness reconstructs the triangle to check it against independent packed popcounts. The fold produces no public receipt.
* **blake3** and **sha256** evaluate the full compression schedules. Here `n` counts wires. At 16,090 and 20,562 wires they exceed the 13,312-coordinate single-table direct limit. Unit tests compare all output wires with the scalar interpreter. Empty receipt or timing cells mean that operation was absent.

## Accounting

The wall clock starts after key construction and input sharing. It includes fresh setup, all local computations, serialization and delivery of all party packets, and for direct receipts one verifier self-check. The reported trial is the median by elapsed time among five fresh runs after one warm-up. A second key decoded from the serialized relation checks the receipt and rejection of a changed statement. Verification time is the median of 21 further warm calls on that key.

The input owner sends two components to each party in one fanout. Its bytes are listed separately. The three parties exchange 32-byte pairwise keys. Direct proofs additionally use two offline field-word exchanges per wire to create random bits shared in both domains. The online conversion opens a masked bit per wire in one exchange. Boolean products are packed to the next byte per nonlinear layer. Local copies and public inputs are free. The model excludes transport headers, authentication and network buffering.

`online_bytes_per_party` counts each broadcast once. The WAN columns count two unicast copies for every broadcast and one copy for every neighbor message. The total party columns include setup. For a direct tag-5 proof, let r count row variables, w count transmitted response rings, m count fresh masks, l count lifts under the operator cut and o count opened responses. Each party broadcasts the following number of bytes.

```
  (26 + 3) × 512       commitment image and witness ties
+ r × 192 + 128        three Slot8 evaluations per round and the final pair
+ m × (26 + 3) × 512   mask images and nonce ties
+ l                    local acceptance bits
+ o × w × 512          opened responses
```

Only two evaluations per round enter the receipt. Each mask attempt uses one offline field-word exchange per random bit because the mask image needs only an additive component. Each shared data predicate uses private exchanges. The separate Gram stage broadcasts 32 commitment bytes and 171 four-byte differences per party. The local column fold sends zero bytes.

The latency columns add 50 ms per serialized round to the same measured local time, ignoring bandwidth. `model_online_50ms` includes online exchanges. `model_all_50ms` adds setup and one owner fanout. For the separate Gram stage, `model_with_rows_50ms` adds log2(n) hypothetical row rounds and `model_log2_nk_50ms` substitutes log2(n k) rounds for Gram plus rows. These are synchronization models, with no additional computation charged on either side. On a direct proof k = 1, so the two schedules coincide. No other proving system was timed.

## What is hidden

The [implementation](../../crates/spliff-apps/src/co_spliff.rs) never reconstructs a witness in the shared evaluator or prover. The input owner and test oracles are separate. For a fixed public opening and ideal uniform edge masks, changing the two honest contributions by opposite amounts translates the unseen edge mask bijectively. This is the conditional property exercised by the view test. BLAKE3 expansion gives a computational model for those masks.

The Gram check opens only differences, which sum to zero for honest parties. Each direct party sees the unrounded aggregate images. Shared box rejection protects the witness coordinates, and each party runs Gaussian rejection on its own short contribution. Tag 5 checks the equations and response bounds. It cannot certify how the parties sampled. The [Lean model](../../lean/Spliff/CoSpliff.lean) states the hypotheses for the root and rejected-image bounds. The hash-dependent retry loop and the full joint transcript remain outside those bounds.
