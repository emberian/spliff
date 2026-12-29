# Whole-block Ethereum replay

This experiment replays Osaka execution with go-ethereum v1.16.9, checks state transitions and proves the arithmetic tables. It uses a public, host-assisted receipt. The verifier repeats the block replay. On the recorded 59,943,811-gas block 26651203, the cold prover took 6.850 s including 2.077 s for replay and the final receipt write. The receipt was 261,137,994 bytes. Block 26652316 took 9.194 s.

Install Go 1.24.1 and GMP alongside the [Apple prerequisites](../README.md). By default make asks Homebrew for the GMP prefix. Override it with `GMP=/path/to/gmp`. The build downloads the dependencies pinned in [go.sum](replay/go.sum) and generates the C archive and header. A local Go overlay handles opaque siblings in the sparse capture when the child trie authenticates the extension. Downloaded module sources stay unchanged.

```sh
make
python3 measure.py 26651203 --capture-dir /path/to/captures
python3 measure.py 26652316 --capture-dir /path/to/captures
python3 audit.py --capture-dir /path/to/captures
```

Supply the **parent** of the numbered directories. Each must contain `block.json`, `codes.bin`, `pre.nodes` and `post.nodes`. The expected parent root, header hash, post root and gas are in [inputs](inputs). Each run writes logs under `results/`, checks eight altered cases, invokes the standalone verifier and removes its scratch proof. The audit consumes both runs. For a first smoke run add `--prove-only` to skip the eight controls. `--sync` measures the schedule without CPU and GPU overlap.
