# Provers and formats

A batch has 256 columns. Each SHA column contains 64 independent compressions. Each SIMON column contains 256 permutations. The common opening uses 18 signed challenge columns. The commitment and sumcheck use different arithmetic. The B4 transform uses two primes, while the sumcheck works over a cubic extension of the Mersenne field with modulus 2⁶¹−1.

## Wire compatibility

[wire_domains.h](wire_domains.h) fixes the protocol octets. The base domain is the ASCII label `spliff`. A slash and the operation label follow. Hash initialization absorbs the terminal NUL. Apple and Linux B4 use the suffix `/B4/coeff/v1/positive-cone/v1`. The CUDA version-one transcript label appends `/spliff/v1` directly to the base. CUDA proofs need the matching CUDA host verifier. The label is a protocol constant. Renaming the project display title does not change it, and editing it changes every transcript and every pinned digest.

[wire.sha256](wire.sha256) pins the Apple, Linux and compatible streaming fixtures. These hashes cover the entire files. It and [the streaming pins](streaming-low-ram/wire-v2.sha256) were regenerated on Apple hardware under the current label. The Linux pins in [raw-v2.sha256](linux-avx512-vulkan-xdna2/raw-v2.sha256) and [compact.sha256](linux-avx512-vulkan-xdna2/compact.sha256) still hold digests from the previous label and fail until they are regenerated on that platform. Internal BLAKE3 digests in the log use framed, domain-separated inputs. For SHA the public file is 2,097,152 bytes and the raw proof is 66,323,992 bytes. For SIMON the sizes are 2,097,152 and 82,839,136 bytes. The Apple program that wrote these raw fixtures was removed when [apple-metal](apple-metal) became a driver for [libspliff](libspliff), so the Apple digests can no longer be regenerated from this tree.

## Source map

The native drivers build a packed witness and evaluate an affine DAG. The commitment, projection and folding passes feed the transcript. The verifier independently evaluates the public ties, both matrix products and the terminal transpose. The [operator certificate](circuit-certificate) extracts the DAG definitions directly from three backends.

The [NEON transform](neon-ntt) supplies both execution machines with full-batch commitments and folded openings.

[libspliff](libspliff) holds the one zero-knowledge prover and verifier, `prove_cone_zk` and `verify_cone_zk`. [Apple](apple-metal) drives it on Metal 4 and [ablation](ablation) compares its two arms, ZK-FastBool and ZK-SPLIFF, on the same inputs. Use [Linux](linux-avx512-vulkan-xdna2) or [CUDA](cuda-tensorcore) for full batches on those machines and [streaming](streaming-low-ram) for a bounded working set.
