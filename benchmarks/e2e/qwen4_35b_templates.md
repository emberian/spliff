# Qwen4-35B-A3B with shared circuits and streamed projections

The compact CUDA proof for **[9419] → [11]** took **151.064 s** including generation. Verification on one pinned CPU took **79.011 s** with native Rust and **135.457 s** with Wasm32 SIMD128. Both readers accepted the same 23,901,508-byte receipt and rejected all 25 bit flips in their respective sweeps.

## One-token profile

| Phase | [Earlier full graph](qwen4_35b_full_graph.md) (s) | Shared layouts (s) |
|---|---:|---:|
| Forward | 7.929 | 11.796 |
| Circuit construction, chaining and other work outside opening timers | 23.726 | 8.568 |
| 41 openings, total | 231.545 | 130.699 |
| ↳ Links | 118.141 | 21.353 |
| ↳ Hiding layers | 50.854 | 58.965 |
| **Generation and proof** | **263.200** | **151.064** |
| Independent native verification, one core | 163.857 | 79.011 |
| Independent Wasm32 SIMD128 verification, one core | 217.942 | 135.457 |

The opening total includes the two indented rows. The CLI reported 139.267 s after generation and a separate 59.106 s self-check with six Rayon threads. The 1,535 matrix calls and 70 causal calls ran with an initially empty accelerator cache. The first segment occupied 52,953,088 packed bits, down from 130,809,856. All 41 openings used resident CUDA folding. The hiding layers now take the most time.

These are individual wall-clock measurements on shared systems. The historical and current builds differ in the folded libraries, circuit and execution paths. The ratios describe the complete runs. They do not isolate the effect of a single optimization. The runs exclude CLI initialization, file publication and verification from proved throughput. The verifier timer excludes the tamper sweep.

## Circuit and reader

The [pinned catalog](qwen4_full_reference.md) commits to 912 tensor names. The greedy main path uses 882 across the embeddings, all 40 decoder layers, mixer and output head. The separate NextN draft at index 40 uses the other 30. The model replay test covers all 912.

* The standard-library build already shares the universal PCS key. Terminal keys depend on the relation digest. Sorting slabs by gate kind and rebasing physical slices lets equal topologies share an immutable relation and verifier key within each pass. For one token, each pass built six templates across 41 segments. The two common layouts use 13,037 wires per row for DeltaNet and 11,643 for full attention. The embedding, per-layer inputs, coefficient widths and head account for variants. Routes, hidden rows, boundary images and projection equations stay segment-local.
* Matrix rows use a fixed-width signed quotient and biased remainder. An independently challenged complement enforces the actual shift range. A local bit count excludes the zero-quotient tie. This permits the reader to determine shifts while contracting authenticated pages after the commitment. The GPU prover can project directly from resident forward weights. Cache misses and the independent reader authenticate complete raw pages, decode eight rows at a time and accumulate four field limbs in split integer sums. Each row is rounded before contraction because its exponent depends on the row maximum and rounding carry.
* The normalization square and two scale products share an input. Long dot products reuse high slices and correct the bias in the high sum. Lookup tables use two 32-entry selectors and the masked Shout protocol to bind both the base and slope at a 10-bit address. Padding reads entry zero.
* The statement layout remains the pinned 32-byte root followed by two length-prefixed u32 token sequences. Activations stay private. The receipt still contains routing addresses and boundary commitments. The circuit and transcript changed, so pair receipts with the matching reader.

The 48-byte statement has SHA-256 `8a45d8a94974a6fe8a324479ade2ced1fffb029ed9c37056b719a8db73008e85`. The receipt has SHA-256 `63b42a82d9f5c7416661a21cf41de3fc01024d8d6b3861110fd8eec01963fc8b`. Wasm read 3,601 authenticated pages during acceptance and also rejected a changed root, prompt, output, first boundary, route and model page.
