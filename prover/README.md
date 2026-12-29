# Provers and formats

A batch has 256 columns. Each SHA column contains 64 independent compressions. Each SIMON column contains 256 permutations. The common opening uses 18 signed challenge columns. The commitment and sumcheck use different arithmetic. The B4 transform uses two primes, while the sumcheck works over a cubic extension of the Mersenne field with modulus 2⁶¹−1.

## Wire compatibility

[wire_domains.h](wire_domains.h) fixes the protocol octets independently of branding. The base domain starts with hex `61 73 74 72 61`. A slash and the operation label follow. Hash initialization absorbs the terminal NUL. Apple and Linux B4 use the suffix `/B4/coeff/v1/positive-cone/v1`. The CUDA version-one transcript appends hex `2f 63 6f 6c 61 62 2f 76 31` directly to the base. CUDA proofs need the matching CUDA host verifier.

[wire.sha256](wire.sha256) pins the Apple, Linux and compatible streaming fixtures. These hashes cover the entire files. Internal BLAKE3 digests in the log use framed, domain-separated inputs. For SHA the public file is 2,097,152 bytes and the raw proof is 66,323,992 bytes. For SIMON the sizes are 2,097,152 and 82,839,136 bytes.

## Source map

The native drivers build a packed witness and evaluate an affine DAG. The commitment, projection and folding passes feed the transcript. The verifier independently evaluates the public ties, both matrix products and the terminal transpose. The [operator certificate](circuit-certificate) extracts the DAG definitions directly from three backends.

The [NEON transform](neon-ntt) supplies both execution machines with full-batch commitments and folded openings. The Apple comparison retains its separately tiled Rust baseline.

Use [Apple](apple-metal), [Linux](linux-avx512-vulkan-xdna2) or [CUDA](cuda-tensorcore) for full batches. Use [streaming](streaming-low-ram) for a bounded working set or [ablation](ablation) to compare reduction protocols on the same inputs.
