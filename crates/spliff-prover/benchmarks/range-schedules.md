# Range prover memory schedules

Revision `2da571a` supports two coefficient schedules for the folded prover. The verifier and the serialized format are unchanged. Set `SPLIFF_RANGE_PITCH=8` before process startup to test the smaller GPU scratch allocation. The default is `auto`. A process resolves the setting once, before allocating the range scratch space.

Each coefficient round binds a pair of entries using the next public challenge. At pitch eight, the first two binds can be reconstructed from the lookup table and the saved challenges. The third bind writes eight extension elements per active row. Subsequent binds reuse those slots.

* Metal also reuses its two original weight arrays during the high rounds, saving 64 bytes per logical ring at every pitch. The active-row allocation falls from 16 or 32 extension elements to eight.
* Vulkan uses 16 by default. A fully populated shard of 1,048,576 logical rings plus two special slots needs 640 MiB + 1,152 B of range workspace at 16, or 384 MiB + 640 B at eight. The storage-buffer limit applies to the entire shard. Digit storage, keys and driver allocations are separate.
* CUDA selects separate kernels for eight, preserving the existing 32-to-16 allocation fallback in auto. Only the Rust and PTX builds were checked here. No CUDA timing or hardware parity result is reported.
* Packed CPU execution normally caches 32 values on the dense source and regenerates the streamed source. Eight reduces the dense cache but **adds** a cache to streamed replay. It is not a process memory cap.

## Comparing whole proofs

Build the profiler once per host. Replace `metal` with `vulkan` on the Radeon host. Use a new output file for each sweep.

```sh
export CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16
cargo build --locked --release -p spliff-cli --features folded-profile --example fleet_profile
python3 benchmarks/e2e/folded_sweep.py --engines metal --threads 8 \
  --pitch auto 8 --case sha256:65536:b4 --repeats 3 --output samples.jsonl
python3 benchmarks/e2e/folded_sweep.py --report samples.jsonl --goal prove
```

The SHA-256 relation has 20,465 wires per row. The comparison used the B4 fold at K = 1,024, tag 2 and the default structural execution policy. Each sample started a new process. Each pair reversed the preceding order. All 12 receipts verified in separate one-worker processes, rejected 25 bit mutations apiece and used resident device range tails on all six upper layers. The verifier also checks the statement mutation. The two hosts used the same relation and public statement. Three trials per schedule are enough to flag a large regression, with limited precision for small differences.

| Device | Schedule | Prover samples in ms | Median ms | Maximum process RSS in MiB |
|---|---|---|---:|---:|
| M2 Max, Metal | auto | 4021.22, 3828.38, 3775.26 | 3828.38 | 886.4 |
| M2 Max, Metal | 8 | 3924.56, 4034.57, 3803.39 | 3924.56 | 883.2 |
| RX 6750 XT, Vulkan | auto | 1889.83, 1982.22, 1908.40 | 1908.40 | 676.6 |
| RX 6750 XT, Vulkan | 8 | 2245.20, 2037.32, 2215.91 | 2215.91 | 675.3 |

The timer covers the prover call through proof serialization, excluding input construction, engine startup and verifier initialization. RSS measures the host process and does not establish device memory usage. All four configurations fit this workload. These samples favor leaving the existing selection in place. The next useful capacity comparison is a workload that spills at 16 and remains resident at eight. Include the change in transfer and fallback costs when deciding where to switch.

The current default Metal device range tail took a median 38.7% of proving time. The host LogUp leaf took 1.1%. On Vulkan these shares were 19.6% and 2.6%. The receipt was about 359.5 kB in all four cases. Scheduling alone cannot shrink that encoding.
