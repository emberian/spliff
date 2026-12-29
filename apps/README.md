# Application experiments

Use an Apple Silicon Mac with Metal 4, the Xcode command-line tools, Rust, make and Python 3.11+. Run commands from the repository root. The larger batches were measured on a 96 GiB M2 Max. Start with the tests when memory is limited.

| Application | Command | Inputs and scope |
|---|---|---|
| [PQ signatures](pq-signatures) | `bash apps/pq-signatures/reproduce.sh` | Deterministic SLH-DSA-SHA2-128s and leanXMSS fixtures |
| [Ethereum](evm-block) | `(cd apps/evm-block && make && python3 measure.py 26651203 --capture-dir "$CAPTURES")` | External ethcap directories, Go 1.24.1 and GMP |
| [Solana](solana-slot) | `make -C apps/solana-slot test TRJITT_DIR="$TRJITT" CORPUS_DIR="$ELFS"` | External trjitt sources, libsodium and five program ELFs |
| [SemVM](semvm-contracts) | `(cd apps/semvm-contracts && make all test && python3 bench.py --spl-elf "$ELFS/spl_token.so")` | Contract regions and WETH9 transfers |
| [RV64IM](rv64im-zkvm) | `make -C apps/rv64im-zkvm test` | Five local guest images, LLVM with RISC-V support and LLD |
| [Quantized inference](sparkprove-zkml) | `(cd apps/sparkprove-zkml && cargo run --locked --release)` | Generated mixture-of-experts inputs |
| [Heterogeneous DAG](heterogeneous-dag) | `make -C apps/heterogeneous-dag test` | Public edge ties across three circuits, or seven with `make replay` |
| [Certified optimization](certified-optimization) | `bash apps/certified-optimization/reproduce.sh` | Auction, flow and planted independent-set certificates |
| [Homomorphic delegation](homomorphic-delegation) | `make -C apps/homomorphic-delegation replay` | Threshold sharing, one-column updates and 16-epoch settlement |

Use absolute paths for the four shell variables in this table. These are controlled fixtures. The execution receipts can contain sensitive inputs, intermediate states and openings. Use public test data. See the [paper](../paper/sections/07_applications.tex) for verifier work and the measured boundaries of each experiment.
