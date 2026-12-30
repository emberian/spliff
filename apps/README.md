# Application experiments

Run the commands below from the repository root. Each application links to its full procedure and the exact statement the verifier accepts. Use synthetic or public inputs. Keep private witnesses, intermediate files and opening seeds with the prover.

## Execution and signatures

The native builds use Apple silicon, Xcode with Metal 4 and C++20, Make and Python 3.12+. The CUDA sweeps use a separate Windows build. The [evaluation tables](../paper/sections/B_tables.tex) distinguish proving time, file output and standalone verification.

| Application | First check | Inputs and coverage |
|---|---|---|
| [Osaka EVM blocks](evm-block/) | `make -C apps/evm-block BUILD_DIR="$(mktemp -d)" test-mainnet` | With GMP, verify both bundled mainnet proofs and check their block hashes. Rebuilding witnesses needs Go and external captures. |
| [Solana slots](solana-slot/) | `make -C apps/solana-slot test SOLCAP_DIR="$SOLCAP_DIR"` | Set `SOLCAP_DIR` to the absolute capture root for both slots. Requires Rust and GMP. SLDGR v8 covers signed ledger openings, BLS and private rows. Full instruction execution remains open. |
| [RV64IM guests](rv64im-zkvm/) | `make -C apps/rv64im-zkvm -j3 test build/warm` | LLVM with RISC-V support and LLD build the guests. See the [CUDA sweep](rv64im-zkvm/README.md#reproduce) for the million-instruction runs. |
| [SemVM contracts](semvm-contracts/) | `(cd apps/semvm-contracts && make -j3 all test && ./test && python3 -B check_receipt.py --tamper)` | Core checks 2,048 transfers. Set `SPL_TOKEN_ELF` to the pinned program for SPL mode. |
| [PQ signatures](pq-signatures/) | `make -C apps/pq-signatures -j2 test` | Packing, arithmetic and a linked hash test. For the four full batches use the procedure below. |

The [Osaka proofs](evm-block/proofs/) are 279,500 B for #26651203 and 279,737 B for #26652316. Verification needs the emitted key and each 96-byte public statement. The [Solana CSV](solana-slot/rtx3080.csv) starts timing with already packed columns. Only slot 482658242 carries a certificate for its own block.

The full signature run writes [measurements](pq-signatures/results/) for SLH-DSA-SHA2-128s at 8 and 64 signatures and leanXMSS at 1,408 signatures with each hash. Allow several GiB for the opening. The verifier reconstructs segment links from the public file.

```sh
(cd apps/pq-signatures && make -j2 aggregate && python3 -B check_aggregate.py --probes25)
```

## Inference

[SparkProve](sparkprove-zkml/) proves greedy decoding for a pinned INT4 model. The following commands generate two matched packets on Apple silicon and build the single-threaded verifier. Use Rust, Node and a fresh output directory.

```sh
(
  cd apps/sparkprove-zkml || exit 1
  set -e
  export RAYON_NUM_THREADS=10 VECLIB_MAXIMUM_THREADS=1
  cargo build --release
  cargo test --release
  target/release/spark_prove_zkml accepted-proof target/accepted-proof
  rustup target add wasm32-unknown-unknown
  ./build_wasm.sh
  node bench_wasm.mjs target/accepted-proof
)
```

The Node benchmark exits 1 when either median reaches 8 ms. Both recorded packets passed verification and exceeded that budget. The eight-token prompt with one output took 95.515 ms and the 61-token prompt with four outputs took 98.987 ms.

[The JAX and Qwen4 experiments](sglang-tpu-prove/) use Rust, a C++20 compiler, `patch`, Python, NumPy, JAX and Node. The following commands check the standalone two-layer Q4TEXT fixture. The [40-layer checkpoint measurements](sglang-tpu-prove/results/qwen4_35b_full.json) cover private reductions, including the 3,778,816-block `Q4TEXT02` fold. They provide no public inference proof for the checkpoint.

```sh
(
  cd apps/sglang-tpu-prove || exit 1
  set -e
  export CARGO_TARGET_DIR="$(mktemp -d)"
  rustup target add wasm32-unknown-unknown
  cargo test --release
  RUSTFLAGS="-C target-feature=+simd128" cargo build --release --lib --target wasm32-unknown-unknown
  cargo build --release
  python3 -B tests/qwen4_packet.py --packet "$CARGO_TARGET_DIR/fixture"
  node bench_qwen4_wasm.mjs "$CARGO_TARGET_DIR/fixture"
)
```

## Composition, optimization and blind rotation

| Application | Command | What the verifier checks |
|---|---|---|
| [Heterogeneous DAGs](heterogeneous-dag/) | `make -C apps/heterogeneous-dag replay` | Three or seven circuits in one proof. The routed bits are public. |
| [Certified optimization](certified-optimization/) | `bash apps/certified-optimization/reproduce.sh` | Optimality certificates for auctions, flows and planted independent sets. |
| [Homomorphic delegation](homomorphic-delegation/) | `make -C apps/homomorphic-delegation replay` | Threshold shares, one-column updates and a chain of 16 checkpoints. |
| [TFHE blind rotation](vfhe-blind-rotation/) | `python3 -B apps/vfhe-blind-rotation/test_blind_rotation.py` | 64 chained CMUX steps under a supplied public key. Requires NumPy and JAX. |

For a standalone blind-rotation proof, run the following from the root. Change `1024` to `2048` for the second degree. The verifier checks evaluation under the supplied key and gives no guarantee of key validity or zero knowledge.

```sh
out=$(mktemp -d)
app=apps/vfhe-blind-rotation
python3 -B "$app/blind_rotation.py" prove "$out/rotation" --n 1024
python3 -B "$app/blind_rotation.py" verify "$out/rotation/rotation.public" "$out/rotation/rotation.proof"
```

[Section 8](../paper/sections/08_applications.tex) describes the assumptions and measurement boundaries. [Shared receipt utilities](receipts/) supply common build and file checks for several native applications.
