# Heterogeneous DAG receipts

This frontend uses [libspliff's DAG prover and verifier](../../prover/libspliff/include/spliff/heterogeneous_dag.hpp). Each graph receives one `SPLF` proof for the whole graph. The verifier embeds the same Lean `CONE1` descriptors as the prover. It reconstructs the verification keys and all edge coordinates from the selected profile.

## Run

Use Apple Silicon, Xcode with Metal 4, make and Python 3. Run from this directory.

```sh
export PYTHONDONTWRITEBYTECODE=1
make -j2 test
make tamper
make replay
```

For a shorter validation build, run `make -j3 quick`. This selects `-O1`
for the C++ binaries. A subsequent `make -j3 all` rebuilds them with the
default `-O3` for measurements.

`make test` runs the three-node graph. `make replay` runs both graphs in one prover process. To keep a receipt and run controls against the library directly, use

```sh
dir=$(mktemp -d)
./prove "$dir/job" wide
./verify "$dir/job.public" "$dir/job.proof" controls
```

Omit `wide` for the smaller graph. Use `both` to generate `job.small` and
`job.wide` receipts with shared block keys and fresh proof seeds. A worker
evaluates all nodes of a column in topological order across 64 parallel lanes,
reusing wire storage across nodes. Each output bit occupies one 64-bit word.
Set `SPLIFF_CPU=1` for the CPU prover. The standalone `verify` binary always runs on the CPU.

## Statements

Each node has 64 columns of 64 lanes. Each connection ties every listed bit on all 4,096 executions. Both profiles use the following three nodes.

1. Fee rollback checks a payer debit. Its four flags supply the low stake bits of the Votor step.
2. Votor adds the selected stake and selects a limb. Its 129 output bits feed the low end of the canonicality check.
3. BLS canonicality checks the resulting 384-bit value against the field modulus.

The `wide` profile adds sBPF ADD64 and a left shift before the debit. Votor's first 128 outputs also feed SIMON. The SIMON result and the shift result meet at the RV64IM multiply/add/XOR block. The two profiles have 544,768 and 2,379,776 individual bit ties respectively.

The examples use synthetic inputs. The public file contains a profile, the DAG key root, each node's public input and output planes, and a 32-byte file-pair checksum. **Routed bits are public.** The prover keeps other inputs in `WitnessInputs`. Generated fixtures constrain the inputs they choose. Verification checks the actual cone predicates and named connections. It makes no claim about provenance from a particular slot or block.

`make tamper` runs [the repository mutation suite](../../scripts/test_proof_tampering.py). Its file mutations exercise the unkeyed pair checksum. The optional `controls` argument also changes raw proof bytes, an edge endpoint and a terminal output after reading the files.

## Historical comparison

The paper's [archived example](example/) measured a different 14-node private-edge graph with 230,016 routed bits, a 30,044-byte statement, a 98,869-byte proof and 877/877 rejected mutations. Its EVM auxiliary relations, signature capture and private edge openings are outside these public-edge profiles. The archived files use the previous format.
