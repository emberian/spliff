# One-core folded verification with SPLF60 v2

Repeated verification of the same receipt reuses exact public matrix projections. New challenges generally miss this cache. The terminal matrix, leaf products, transcript, proof decoding and checks still run on each verification. None of these workloads reached single-digit milliseconds.

## Warm verification

Each value is the median of nine valid calls after two warmups. CPU is time on the calling thread. Wall is elapsed time. Both are in milliseconds. The shared machine had substantial CPU contention. The CPU and wall medians were taken independently.

**Replay** uses the same receipt and verifier key. **Miss** clears only the public projections before each call on the same receipt. It measures the cost of recomputing those projections with resident key material. It does not measure a stream of distinct proofs. The baseline had no projection cache.

### Native AVX2

| Workload | Before CPU | Replay CPU | Miss CPU | Before wall | Replay wall | Miss wall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SHA-256 | 191.854 | 66.165 | 200.758 | 315.717 | 99.610 | 328.375 |
| RV64IM | 101.800 | 67.421 | 133.196 | 131.398 | 88.422 | 173.109 |
| ML-DSA-44 | 203.149 | 73.924 | 152.234 | 253.307 | 92.929 | 227.906 |
| BLAKE3 | 138.428 | 42.685 | 128.097 | 203.340 | 68.342 | 209.662 |

### Wasm SIMD128

| Workload | Before CPU | Replay CPU | Miss CPU | Before wall | Replay wall | Miss wall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SHA-256 | 532.111 | 137.033 | 443.832 | 860.123 | 181.594 | 576.676 |
| RV64IM | 358.624 | 113.466 | 275.107 | 475.105 | 155.432 | 369.283 |
| ML-DSA-44 | 724.923 | 211.312 | 394.196 | 907.475 | 348.303 | 652.444 |
| BLAKE3 | 477.412 | 114.706 | 361.887 | 811.925 | 193.332 | 604.634 |

### Native cross-check

A second run used logical CPU 6 and measured misses first, then the baseline, then replay. Scheduling delays were much higher in this run. The direction of the CPU change for misses reversed on both SHA-256 and BLAKE3. RV64IM misses took more CPU time in both runs. ML-DSA-44 misses took less in both runs.

| Workload | Before CPU | Replay CPU | Miss CPU | Before wall | Replay wall | Miss wall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SHA-256 | 170.525 | 47.535 | 131.512 | 769.190 | 255.328 | 771.068 |
| RV64IM | 87.819 | 59.251 | 140.950 | 856.628 | 733.623 | 971.265 |
| ML-DSA-44 | 229.004 | 78.851 | 173.677 | 2893.862 | 311.809 | 1804.945 |
| BLAKE3 | 112.239 | 53.050 | 164.119 | 1798.431 | 895.095 | 1857.752 |

## Key setup and first valid verification

Times are single observations in milliseconds on a new process or Wasm instance. Initialization includes canonical relation decoding, hashing and direct terminal key expansion. It excludes file I/O, module instantiation and input copies. The first verification includes lazy matrix expansion, spectra preparation and plan construction.

### Native AVX2

| Workload | Init CPU before | Init CPU after | First CPU before | First CPU after | Init wall before | Init wall after | First wall before | First wall after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SHA-256 | 13.426 | 12.062 | 527.548 | 526.330 | 19.452 | 24.331 | 805.590 | 881.874 |
| RV64IM | 11.712 | 10.524 | 322.563 | 324.634 | 14.903 | 17.774 | 432.549 | 427.055 |
| ML-DSA-44 | 75.474 | 68.736 | 565.221 | 445.216 | 92.743 | 82.741 | 725.490 | 566.087 |
| BLAKE3 | 14.420 | 12.798 | 464.088 | 422.921 | 23.487 | 27.421 | 717.144 | 699.618 |

### Wasm SIMD128

| Workload | Init CPU before | Init CPU after | First CPU before | First CPU after | Init wall before | Init wall after | First wall before | First wall after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SHA-256 | 31.334 | 32.243 | 1114.466 | 1245.647 | 107.113 | 94.773 | 2770.143 | 2740.490 |
| RV64IM | 31.648 | 29.382 | 781.077 | 742.185 | 83.896 | 84.799 | 1996.434 | 1878.845 |
| ML-DSA-44 | 509.259 | 481.944 | 1724.810 | 1247.069 | 1618.364 | 1878.001 | 3529.805 | 3567.432 |
| BLAKE3 | 45.795 | 42.695 | 1177.123 | 1075.000 | 171.254 | 129.624 | 2593.289 | 2812.192 |

## Native phase measurements

A separate pass on logical CPU 6 used thread CPU clocks for individual spans. The paired measurements above used logical CPU 8. Times below are milliseconds. Each warm column uses the sample at the median total CPU time. Setup and first verification use the replay process. Each table includes every instrumented span exceeding 0.5 ms in any of its samples. A dash means that the span did not run. Spans are inclusive and repeated calls accumulate under the same name. For example, `prefix_key` spans both `w0_key` and calls inside `layers`. Avoid summing nested rows.

### Key setup

| Span | SHA-256 | RV64IM | ML-DSA-44 | BLAKE3 |
| --- | ---: | ---: | ---: | ---: |
| Total | 11.358 | 10.225 | 70.624 | 13.097 |
| `decode_srel` | 2.593 | 1.838 | 47.982 | 3.779 |
| `digest_srel` | 0.852 | 0.504 | 14.724 | 1.225 |
| `expand_slots` | 7.907 | 7.878 | 7.908 | 8.087 |
| `prepare_key` | 7.924 | 7.893 | 7.927 | 8.102 |

### First verification

| Span | SHA-256 | RV64IM | ML-DSA-44 | BLAKE3 |
| --- | ---: | ---: | ---: | ---: |
| Total | 510.012 | 286.711 | 467.095 | 424.825 |
| `b4_contract` | 17.947 | – | – | 14.573 |
| `b4_expand` | 135.453 | – | – | 112.937 |
| `bridge` | 153.945 | 0.114 | 0.438 | 128.113 |
| `cone_dot` | 1.176 | 0.221 | 12.648 | 1.501 |
| `decode_digest` | 1.321 | 0.471 | 0.560 | 1.395 |
| `eval` | 146.882 | 122.706 | 149.638 | 146.914 |
| `expand_slots` | 174.252 | 132.725 | 131.105 | 130.913 |
| `gram_challenges` | 0.957 | 0.800 | 0.919 | 0.992 |
| `gram_triangle` | 2.033 | 0.145 | 0.141 | 1.735 |
| `layer_checks` | 1.862 | 0.993 | 1.823 | 1.639 |
| `layers` | 153.309 | 128.471 | 155.404 | 153.164 |
| `leaf` | 3.736 | 4.060 | 3.065 | 3.764 |
| `linear` | 1.206 | 0.253 | 12.718 | 1.530 |
| `linear_gates` | 1.222 | 0.397 | 7.608 | 3.113 |
| `link` | 0.267 | 15.726 | 18.733 | 0.255 |
| `link_bindings` | – | 13.707 | 6.783 | – |
| `link_open` | – | 3.286 | 5.831 | – |
| `link_partials` | – | 1.773 | 2.257 | – |
| `link_selectors` | – | 6.687 | 2.951 | – |
| `link_wires` | – | 6.109 | 21.058 | – |
| `ports` | 7.287 | 1.136 | 78.911 | 15.414 |
| `prefix_contract` | 150.401 | 125.713 | 152.699 | 149.622 |
| `prefix_key` | 150.434 | 125.737 | 152.732 | 149.652 |
| `public_ties` | 3.641 | 0.081 | 8.786 | 3.177 |
| `range` | 0.819 | 0.703 | 0.865 | 0.837 |
| `schedule` | 1.578 | 17.651 | 66.517 | 3.453 |
| `table_plans` | 1.641 | 0.247 | 57.694 | 8.542 |
| `tensor_links` | 2.281 | 2.137 | 6.770 | 2.125 |
| `terminal` | 155.725 | 89.933 | 92.509 | 86.980 |
| `terminal_decode` | 0.817 | 0.885 | 0.774 | 0.871 |
| `terminal_leaf` | 18.742 | 15.922 | 18.354 | 15.039 |
| `terminal_matrix` | 13.720 | 9.950 | 12.539 | 9.626 |
| `terminal_setup` | 2.564 | 2.369 | 2.487 | 2.224 |
| `terminal_ties` | 1.575 | 1.237 | 1.205 | 1.054 |
| `terminal_transform` | 40.633 | 30.050 | 29.346 | 29.086 |
| `w0_key` | 27.128 | 27.122 | 28.002 | 27.043 |
| `wire_dot` | 0.293 | 0.229 | 2.781 | 0.252 |

### Warm verification

| Span | SHA-256 replay | SHA-256 miss | RV64IM replay | RV64IM miss | ML-DSA-44 replay | ML-DSA-44 miss | BLAKE3 replay | BLAKE3 miss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Total | 47.307 | 130.155 | 49.323 | 90.845 | 77.452 | 153.956 | 38.549 | 134.245 |
| `b4_contract` | – | 18.147 | – | – | – | – | – | 14.068 |
| `bridge` | 0.606 | 18.683 | 0.101 | 0.101 | 0.425 | 0.522 | 0.532 | 14.571 |
| `cone_dot` | 1.076 | 0.861 | 0.201 | 0.205 | 10.779 | 12.681 | 1.058 | 1.063 |
| `decode_digest` | 1.134 | 1.004 | 0.194 | 0.213 | 0.242 | 0.233 | 1.021 | 1.032 |
| `eval` | 1.954 | 67.123 | 1.862 | 42.189 | 1.859 | 67.951 | 1.746 | 71.981 |
| `gram_challenges` | 0.914 | 0.911 | 0.808 | 0.819 | 0.927 | 0.968 | 0.911 | 0.903 |
| `gram_triangle` | 1.876 | 1.642 | 0.150 | 0.139 | 0.149 | 0.163 | 1.672 | 1.524 |
| `layer_checks` | 1.790 | 1.886 | 0.918 | 0.951 | 1.683 | 1.922 | 1.501 | 1.595 |
| `layers` | 8.132 | 73.617 | 7.122 | 47.714 | 7.427 | 74.183 | 6.907 | 77.293 |
| `leaf` | 3.630 | 3.764 | 3.708 | 3.894 | 3.106 | 3.420 | 2.945 | 2.910 |
| `linear` | 1.108 | 0.892 | 0.231 | 0.233 | 10.848 | 12.770 | 1.088 | 1.093 |
| `linear_gates` | 1.149 | 0.963 | 0.435 | 0.409 | 7.235 | 8.711 | 3.205 | 3.113 |
| `link` | 0.138 | 0.144 | 14.488 | 13.945 | 14.261 | 14.676 | 0.122 | 0.122 |
| `link_bindings` | – | – | 5.591 | 5.498 | 2.651 | 2.694 | – | – |
| `link_open` | – | – | 1.431 | 1.456 | 2.675 | 2.714 | – | – |
| `link_partials` | – | – | 0.954 | 0.832 | 1.309 | 1.381 | – | – |
| `link_selectors` | – | – | 3.296 | 3.144 | 1.311 | 1.528 | – | – |
| `link_wires` | – | – | 2.755 | 2.554 | 6.046 | 6.042 | – | – |
| `ports` | 5.077 | 4.458 | 0.833 | 0.800 | 11.089 | 12.557 | 7.196 | 6.476 |
| `prefix_contract` | – | 69.816 | – | 44.986 | – | 71.385 | – | 75.679 |
| `prefix_key` | 0.121 | 69.847 | 0.120 | 45.009 | 0.075 | 71.411 | 0.060 | 75.712 |
| `public_ties` | 3.406 | 2.993 | 0.078 | 0.076 | 2.868 | 2.875 | 3.468 | 2.856 |
| `range` | 0.753 | 0.836 | 0.628 | 0.669 | 0.770 | 0.881 | 0.714 | 0.796 |
| `tensor_links` | 2.379 | 2.473 | 2.301 | 2.128 | 6.650 | 6.590 | 1.953 | 1.932 |
| `terminal` | 22.465 | 18.480 | 19.732 | 16.917 | 19.524 | 19.266 | 14.583 | 21.298 |
| `terminal_decode` | 0.803 | 0.761 | 0.787 | 0.776 | 0.509 | 0.581 | 0.503 | 0.508 |
| `terminal_leaf` | 5.413 | 4.457 | 4.755 | 3.772 | 4.275 | 6.224 | 3.902 | 5.634 |
| `terminal_matrix` | 12.367 | 10.082 | 11.131 | 9.154 | 12.772 | 10.259 | 8.358 | 13.169 |
| `terminal_setup` | 3.070 | 2.797 | 2.409 | 2.258 | 2.225 | 2.219 | 2.229 | 2.239 |
| `terminal_ties` | 1.184 | 1.097 | 1.007 | 1.112 | 1.143 | 1.260 | 1.005 | 1.097 |
| `terminal_transform` | 2.023 | 1.552 | 1.507 | 1.518 | 0.785 | 0.897 | 0.796 | 0.866 |
| `w0_key` | 0.058 | 4.732 | 0.511 | 5.141 | 0.770 | 6.474 | 0.046 | 5.522 |
| `wire_dot` | 0.319 | 0.296 | 0.232 | 0.214 | 2.876 | 3.299 | 0.261 | 0.209 |

## Remaining costs

On a miss the prefix contractions alone took 44.986–75.679 ms of native thread CPU time. On replay the terminal matrix and leaf products together took 12.260–17.780 ms. ML-DSA-44 also spent 10.779 ms evaluating cone weights and 7.235 ms on linear gates. The SHA-256 and RV64IM native CPU miss times exceeded the baseline in the paired run. The results do not establish a consistent speedup for new native proofs.

## What is cached

The native universal PCS key already had a process-wide `OnceLock`. With all four verifier keys live, requesting the full matrix returned identical pointers to the 48 MiB slot array and the 96 MiB NTT16 spectra on all four calls. All four receipts verified with those spectra present. These arrays occupy 144 MiB together. This measurement gives no evidence of an additional 144 MiB saving per key. Verification reuses the available spectra for ring products and prepares just the leaf prefix when full spectra are absent. Explicit `warm_folded()` also prepares terminal spectra. The benchmarks use lazy initialization.

PCS prefix evaluation multiplies 64 base-field entries by one scalar per E4 plane. A full ring spectrum would double the entries to 128 without replacing those scalar products. The prefix path uses SIMD contractions, four inverse transforms and the current kernel. The bounded cache compares the full batch and point, including ragged extra weights. A matrix edit clears it. B4 uses signed degree-256 products over two primes. It shares split coefficients and reuses a projection only when all its factors match. Lane and row weights are applied on each call. The Wasm ABI transfers universal key data on a successful key switch and discards prior projections.

The B4 bridge now evaluates packed panel weights using equality prefixes including the final partial pack. Padded wire powers use a logarithmic recurrence with no division. The linear table plan recognizes identical row indices with exactly doubled coefficients and carries the reduced sum forward. Large exceptional coefficients are still applied separately. Aligned link runs use prefix mass and defer full tables to the dense fallback. On SIMD128, the PCS scalar contraction accumulates eight products at a time in 30-bit halves before splitting carries.

## Reproduction and scope

The before and after builds used identical proof, relation and statement bytes. A release driver called the native verifier directly with the same steps as the folded profile example. The CPU clock was sampled around each call, with cache clearing outside the native timed region. Concurrent layout and arithmetic changes were held out of the timing comparison and tested separately. Machine configuration was an Intel Core i9-12900, Linux x86-64, Rust 1.100.0-nightly (2026-08-31), Node 20.16.0, one pinned performance core and one Rayon worker. The native release build used `-C target-cpu=native`, thin LTO and a single codegen unit.

| Fixture command arguments | Columns | Proof bytes |
| --- | ---: | ---: |
| sha256 65536 b4 2 | 5 | 531842 |
| rv64im 64000 pm60 2 | 3 | 580105 |
| ml-dsa-44 64 pm60 2 | 3 | 625056 |
| blake3 65536 b4 2 | 5 | 531751 |

The RV64IM job executes SHA-256. Its 65,536-count baseline layout was ineligible for PM60, so the paired runs used 64,000. For each fixture, the native and Wasm drivers tested 25 one-bit mutations spread across the receipt and a separate statement mutation. All mutations were rejected. The production Wasm module had zero imports. Replacing keys inside one instance and failing initialization were checked separately. These regression checks cannot establish formal soundness.

With warnings denied, 65 core and 61 verifier unit tests plus 14 verifier integration tests passed natively. A temporary no_std harness exported the target-enabled Rust unit tests individually to Node. The SIMD128 builds passed 51 core and 57 verifier tests with zero imports. Native-only tests, including those for thread pools, were excluded by their target guards.

The checked-in drivers report wall times. The measurements above also used a local timing wrapper around the same calls with Linux `CLOCK_THREAD_CPUTIME_ID` and a separate pass timing the spans with that clock. The Node clock ran outside the module. A temporary Wasm build cleared projections at the start of the call for the miss column. The production ABI has no benchmark exports. For the normal wall-time runs, supply a fixture directory in `FIXTURE` and run the following commands under the build wrapper.

~~~sh
export RUSTC_WRAPPER= RAYON_NUM_THREADS=1
RUSTFLAGS="-C target-cpu=native" cargo build --release --locked -p spliff-prover --features folded-profile --example folded_profile
taskset -c 8 target/release/examples/folded_profile verify "$FIXTURE"
SPLIFF_FRESH_POINTS=1 taskset -c 8 target/release/examples/folded_profile verify "$FIXTURE"
RUSTFLAGS="-C target-feature=+simd128 -C strip=symbols -Dwarnings" cargo rustc --release --locked -p spliff-verify --target wasm32-unknown-unknown --no-default-features --features wasm --lib --crate-type=cdylib
taskset -c 8 node crates/spliff-verify/tests/wasm.mjs standalone target/wasm32-unknown-unknown/release/spliff_verify.wasm "$FIXTURE" --bench
~~~
