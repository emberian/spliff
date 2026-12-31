# Two contract proofs on the Core i9-12900

The [six samples](i9_12900_contracts.csv) cover one direct SPL transfer and
one shielded transfer, three fresh processes each, on the CPU alone at
commit `34cf267` on 2026-12-31. Every process proved and verified its own
receipt. The columns are those of the
[RX 6750 XT samples](rx6750xt_standalone.csv).

| Workload | Receipt | Median prove, ms | Receipt, bytes | Verify, ms | Peak host memory, MiB |
| --- | --- | ---: | ---: | ---: | ---: |
| One SPL transfer | direct, `columns = 1`, `ZeroAbortZk` | 9.4 | 23,161 | 1.33 | 12 |
| One shielded transfer | folded, `columns = 3`, `CompactZk` | 652.2 | 323,629 | 33.48 | 359 |

The shielded transfer is one row of 60,427 wires with full BLAKE3
commitments and nullifiers. That exceeds the coordinate limit of a direct
receipt, so the prover folds it. The `shielded` row of the
[earlier release sweep](workloads_e2e.csv) measured a different circuit of
638 wires, which fit a 19,959-byte direct receipt.

## Conditions

The host is the one described with the
[RX 6750 XT samples](rx6750xt_standalone.md#conditions), with six Rayon
workers on the performance cores and structural zero skipping. The
one-minute load before each sample was 0.73 to 0.76.

`prove_ms` is the prover's own timer. It includes serialization and
excludes input construction, key preparation and verification.
`verify_ms` is one call in the proving process with the proving thread
budget, including key derivation. For warm one-core verification of the
direct profiles see the [paper's trials](../../paper/bench/verification.csv).

## Reproduction

```sh
cargo build --locked --release -p spliff-cli --bin spliff
export RAYON_NUM_THREADS=6
/usr/bin/time -f 'peak_rss_kib=%M' target/release/spliff contract spl --rows 1 --engine cpu
/usr/bin/time -f 'peak_rss_kib=%M' target/release/spliff contract shielded-transfer --engine cpu
```
