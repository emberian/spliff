# Standalone SHA and mainnet proofs

For the standalone SHA-256 runs see the [release matrix](workloads_e2e.csv).
For Solana use the [48-table measurements](solana_fullstack_v03.md).
The original six-table recording covered fewer operations and its timings
are excluded. The Osaka frontend now offers native replay only.

## Reproduce

Use a fresh process and output directory for each proof. Set
`SOLCAP_DIR` to the local capture root. The SHA case
uses the bundled weighted relation. For CUDA, build the PTX for sm_86
as described in [the CUDA guide](../../crates/spliff-cuda/README.md).
In an exported workspace with the capture-independent fixtures present,
copy the existing standalone verifier driver into the CLI example directory.

```sh
cp benchmarks/e2e/native.rs crates/spliff-cli/examples/native.rs
export CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=8
cargo build --locked --release -p spliff-cli --bin spliff --example native
export RAYON_NUM_THREADS=14 SPLIFF_FOLDED_TIMINGS=1
engine=cpu
run_folded() {
    dir="$1"
    shift
    mkdir "$dir" || return 1
    target/release/spliff "$@" --engine "$engine" --profile zero-abort \
        --srel "$dir/relation.srel" --statement "$dir/statement.bin" \
        --out "$dir/proof.bin" || return 1
    RAYON_NUM_THREADS=1 taskset -c 0 target/release/examples/native "$dir"
}
run_folded sha hashes sha256 --rows 65536
run_folded sol solana 482658242 --input "$SOLCAP_DIR"
```

The Windows runs used the same cross-built x86_64-pc-windows-gnu
executable targeting Skylake with CUDA 13.1 PTX. The Linux runs used
native CPU code generation from the same source snapshot. Verification
used one Rayon thread and affinity to logical CPU 0. The driver checks acceptance,
25 bit flips spaced across the proof, and one changed statement. It then
warms up 20 times and records 200 calls to `vk.verify`. The median averages
the two central samples and p95 is the 190th sorted sample.
