# Unsloth Qwen4-35B-A3B UD-Q4_K_M

The original GGUF pair ran on the llama.cpp CPU backend for `Hello world`
(token IDs 9419 and 1814). Each of the 80 token/layer combinations has a
standalone SPLF60 integer receipt. An additional receipt covers the whole
routing schedule. The [measurements](unsloth_qwen4_35b_q4km.csv) include
hashes for each proof, public statement and compiled relation.

**What verifies.** A layer receipt checks the eight ranked expert IDs
against 256 public binary32 probabilities, the public catalog entries,
and every integer block accumulator in the 24 selected matrices and
three shared matrices. Every layer uses 2,048 hidden channels and 512
intermediate channels. Unselected matrices incur no dot products after
setup. The 80 layers together cover 2,264,924,160 weight occurrences,
7,864,320 routed blocks of 256 and 7,864,320 shared blocks of 32.
Weights are read directly from GGUF. No BF16 conversion or new weight
quantizer is involved.

**What remains external.** This is a set of component proofs over public
intermediate values. The F32 router dot products, softmax, FP16/FP32 scale
application, SwiGLU, activation quantization, expert mixing, attention,
recurrent state and transitions between layers are outside the circuits.
The token IDs identify the request. They do not establish that the graph
produced the claimed activations. The receipts give no end-to-end proof
of a generated token. The private data of a different request could be
exposed by publishing its scores, schedule or activations.

## Files and keys

The [model repository](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda)
is `unsloth/Qwen4-35B-A3B-GGUF`, revision
`e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda`. The recorded repository
download count was 50,615,288 across all variants.

| File | Bytes | SHA-256 |
|---|---:|---|
| `UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf` | 23,664,328,800 | `d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433` |
| `UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf` | 11,520,258,240 | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` |
| `engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file` | 21,760,487,616 | `0d6fdae2bf06db3dc0275cc307f147b2b4f74d0c1406f22713a6ee45ce4e31ec` |

The second shard contains only `per_layer_token_embd.weight`, IQ4_NL
with dimensions 128 × 160,003,584. The [optional Q8_0 table](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda/engram/README.md)
was archived separately. The reference run used the default second shard.
GGUF v3 metadata gives 41 blocks including one next-token predictor. The
catalog covers the 40 main blocks. The two directories contain 912 tensors
in total, with 413 Q8_0, 335 F32, 66 Q5_K, 48 Q4_K, 24 BF16, 16 IQ4_XS,
8 Q6_K, 1 F16 and 1 IQ4_NL. Setup writes the directory with type IDs,
shapes, absolute byte offsets and byte lengths to `directory.tsv`.

| Main block | Routed gate and up | Routed down | Shared gate, up and down | Router and shared selector |
|---|---|---|---|---|
| 0–7 | IQ4_XS (23) | Q5_K (13) | Q8_0 (8) | F32 (0) |
| 8–31 | Q4_K (12) | Q5_K (13) | Q8_0 (8) | F32 (0) |
| 32–39 | Q5_K (13) | Q6_K (14) | Q8_0 (8) | F32 (0) |

The [catalog builder](../../crates/spliff-apps/src/unsloth_gguf/catalog.rs)
checks both SHA-256 digests. Its 2,004,776-byte public file `ud-q4km.pub`
has BLAKE3 digest `27519b97340198798ee90b05e67e065f96475b0c95066cca81ec1851af85b7cc`.
After the magic, revision and two shard digests, the order is layer, expert
0–255 followed by shared 256, then gate, up, down. Each 65-byte record
holds a type byte, a BLAKE3 digest of the complete unmodified matrix
including half scales, and a domain-separated BLAKE3 digest of its ordered
PM60 block images. Each block fills one zero-padded 64-coefficient ring in
seven-byte little-endian words before the PM60 transform. The expert leaf
includes its coordinates and three records.

**Trust the expected key and public inputs.** The deterministic catalog is
model-wide. A particular `.srel` is specialized to the token sequence, layer,
position and public ranks. The [key constructor](../../crates/spliff-apps/src/unsloth_gguf/circuit.rs)
checks the selected matrix bytes against the pinned catalog, decodes the
exact integer coefficients, and pins those coefficients, IDs and leaves
in the key. A verifier can rebuild the same key without a capture, floating
point evaluation or witness. Weight authentication therefore depends on
trusted public preprocessing. Accepting an arbitrary prover-supplied key
would discard this binding. The CSV provides the expected relation and
statement hashes for this run. Fresh proof randomness changes proof hashes.

## Integer equations

* Q4_K and Q5_K use the unsigned nibble, optional fifth bit and packed
  six-bit scale/min fields. Each block has two signed 32-bit endpoints,
  `sum(sc[j] * q[i] * x[i])` and `sum(m[j] * x[i])`. The second uses eight
  constrained 32-byte subtotals. The reader checks every Q8_K 16-byte sum.
* Q6_K combines the low and high planes, subtracts 32 and multiplies by
  signed 16-value group scales. IQ4_XS indexes the exact nonlinear 16-entry
  codebook and applies signed six-bit group scales. Both use Q8_K inputs.
  The shared Q8_0 matrices pair with 32-value Q8_0 inputs, as specified in
  the [ggml CPU type table](https://github.com/ggml-org/llama.cpp/blob/627e27c65c9c6aa9f737683cecba7d93dff4b99b/ggml/src/ggml-cpu/ggml-cpu.c).
* Let `w` be the signed or unsigned integer coefficient including the
  integer scale. For a nonnegative offset `c`, product links enforce
  `P = (w+c)(x+128)` at full width. One weighted V8 equality per endpoint
  sums `P - 128(w+c) - c(x+128) + 128c` into signed INT32. There are no
  carry wires. A row shares one input across four K blocks or 32 Q8_0
  blocks. Copies enforce the broadcast across output rows and gate/up
  ranks.
* Each score is constrained to the bit patterns from +0 to 1 inclusive.
  The rank key is `256 * bits(score) + 255 - id`. Per decision, 256 unsigned
  38-bit margins compare against the eighth score, using strict inequality
  for every excluded expert. Seven additional positive differences order
  the ranks. Exactly 248 of 256 routed experts (96.875%) are skipped.

## Results

Measurements used an AMD EPYC Milan CPU, Rust 1.99.1, CompactZk,
constant privacy mode, and Node 26.13.0 with SIMD128. These are shared-host
measurements. Direct verification is the median of three warm calls on
one logical CPU. Every batch verification is a single first call on one
logical CPU, excluding key construction and I/O. Proving time measures
the prover call. Peak RSS covers the entire CLI process including key
construction, serialization and self-verification.

| Direct case | Prove ms, 16 threads | Peak KiB | Proof bytes | Native ms | Wasm ms |
|---|---:|---:|---:|---:|---:|
| Position 0, layer 0 | 15,665.547 | 3,790,964 | 372,724 | 3,169.629 | 3,567.838 |
| All 80 routing decisions | 718.982 | 144,944 | 139,632 | 40.954 | 75.335 |

The first decision selected 136, 46, 254, 3, 23, 64, 35 and 231.
Its relation was 107,623,571 bytes and its public statement was 7,421,445
bytes. Both readers rejected 25 evenly spaced single-bit mutations of
each direct proof, plus distinct token, expert ID and catalog leaf changes.

**Two-token batch.** Four four-thread proving processes completed the
80 layer receipts and one routing receipt in 706.935 s wall time. Their
individual prover times sum to 2,317.681 s. The median layer took
25,242.034 ms. The first process suffered CPU contention and its
162,170.843 ms measurement is retained. Peak RSS was 3,789,756 KiB for
the largest individual process. The batch contains 29,939,262 proof bytes,
608,675,729 statement bytes and 7,884,592,784 relation bytes. Summed
one-core verification took 190.466 s native and 296.343 s Wasm.
The two direct measurements above are separate runs and excluded from
these totals. Each reader accepted all 81 receipts. The native reader
checks `needs_replay() == false` and byte equality with reconstructed
keys. The Wasm reader checks zero imports. The packet comparison covers
all 80 decisions and all 2,211,840 activation broadcasts.

The [reference capture](unsloth_capture.c) uses the llama.cpp C API
at [627e27c65c9c6aa9f737683cecba7d93dff4b99b](https://github.com/ggml-org/llama.cpp/tree/627e27c65c9c6aa9f737683cecba7d93dff4b99b)
with CPU weight repacking disabled. Its two runs yielded byte-identical
public input packets. The independent Rust audit checks the F32 gates,
routing probabilities, activation conversion, 2,160 projections, SwiGLU
and expert mixture. The largest absolute projection difference after
applying float scales was 0.000003815. Floating-point comparisons use an
absolute tolerance of `1e-4 * (1 + abs(reference))`. The activation bytes
and scales must match exactly.

## Reproduction

Run from the repository root on Linux with Python 3.11+, Rust with
`wasm32-unknown-unknown`, Node, GNU time and taskset. The published
[public input packet](../../crates/spliff-apps/fixtures/qwen4/ud-hello.bin)
contains the two tokens, probabilities, selected IDs and quantized
activations. It contains no weights or claimed integer outputs.

```sh
export CARGO_TARGET_DIR="$PWD/target"
export CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16
export RUSTFLAGS="-Ctarget-cpu=native" RAYON_NUM_THREADS=16
cargo build --release --locked -j16 -p spliff-cli --bin spliff
cargo build --release --locked -j16 -p spliff-apps --example unsloth
cargo test --release --locked -j16 -p spliff-apps --lib unsloth_gguf
RUSTFLAGS="-Ctarget-feature=+simd128" cargo rustc --locked --release -j16 \
  --target wasm32-unknown-unknown -p spliff-verify --no-default-features \
  --features wasm --lib --crate-type=cdylib
root="$CARGO_TARGET_DIR/ud-model"
bench="$PWD/benchmarks/e2e"
reader="$CARGO_TARGET_DIR/release/examples/unsloth"
cli="$CARGO_TARGET_DIR/release/spliff"
wasm="$CARGO_TARGET_DIR/wasm32-unknown-unknown/release/spliff_verify.wasm"
packet="$PWD/crates/spliff-apps/fixtures/qwen4/ud-hello.bin"
python3 -B "$bench/unsloth_download.py" "$root" --with-q8
"$reader" setup "$root"
python3 -B "$bench/unsloth_inputs.py" install "$root" "$packet"
```

For a direct receipt, use a new output directory and set `cpu` to an
available logical CPU. The routing command replaces `unsloth-q4km` and
its two index options with `unsloth-q4km-routers`. Its public key check
uses `routers` in place of `0 0`.

```sh
d="$CARGO_TARGET_DIR/ud-layer0"
mkdir "$d"
"$cli" zkml unsloth-q4km --input "$root" --position 0 --layer 0 \
  --engine cpu --profile compact --privacy constant --srel "$d/relation.srel" \
  --statement "$d/statement.bin" --out "$d/proof.bin"
"$reader" check "$root" "$d" 0 0 9419 1814
cpu=$(python3 -c 'import os; print(min(os.sched_getaffinity(0)))')
RAYON_NUM_THREADS=1 taskset -c "$cpu" "$reader" verify "$d"
RAYON_NUM_THREADS=1 taskset -c "$cpu" "$reader" tamper "$d"
taskset -c "$cpu" node --single-threaded "$bench/unsloth_verify.mjs" "$wasm" "$d"
taskset -c "$cpu" node --single-threaded "$bench/unsloth_verify.mjs" "$wasm" "$d" --tamper
```

For the entire batch, allow about 9 GB of output space. Each check
reconstructs the key and compares all public decision bytes with the
corresponding position in the routing statement. The last command checks
the statement inputs against the published packet.

```sh
stack="$CARGO_TARGET_DIR/ud-stack"
python3 -B "$bench/unsloth_prove.py" "$root" "$stack" --jobs 4 --threads 4
python3 -B "$bench/unsloth_check.py" "$root" "$stack" 9419 1814 --jobs 4
python3 -B "$bench/unsloth_inputs.py" check "$stack" "$packet"
```

### Optional independent reference run

This step needs a C compiler and the pinned upstream build. Use a
separate trace directory. The Rust parser, prover and both verifiers
require no llama.cpp library. Exact activation bytes can vary across
backend kernels. Use the published packet for the recorded statements.

```sh
ref="$CARGO_TARGET_DIR/ud-reference"
mkdir -p "$ref/trace"
ln -s "$root/UD-Q4_K_M" "$ref/UD-Q4_K_M"
ln -s "$root/ud-q4km.pub" "$ref/ud-q4km.pub"
rev=627e27c65c9c6aa9f737683cecba7d93dff4b99b
mkdir "$ref/src"
curl -fsSL "https://codeload.github.com/ggml-org/llama.cpp/tar.gz/$rev" | \
  tar -C "$ref/src" --strip-components 1 -xz
cmake -S "$ref/src" -B "$ref/build" -DGGML_NATIVE=ON -DGGML_BACKEND_DL=OFF \
  -DBUILD_SHARED_LIBS=ON -DLLAMA_BUILD_TESTS=OFF
cmake --build "$ref/build" -j16 --target llama
cc -std=c11 -O2 -Wall -Wextra -Werror -I"$ref/src/include" -I"$ref/src/ggml/include" \
  "$bench/unsloth_capture.c" -L"$ref/build/bin" -lggml-cpu -lggml-base -lllama \
  -Wl,-rpath,"$ref/build/bin" -o "$ref/capture"
(cd "$ref/trace" && ../capture ../UD-Q4_K_M/*00001-of-00002.gguf "Hello world")
"$reader" audit "$ref"
python3 -B "$bench/unsloth_inputs.py" pack "$ref" "$ref/captured.bin"
cmp "$packet" "$ref/captured.bin"
```
