# Stage-one CPU measurements, 2026-12-30

On the Ryzen AI 9 HX PRO 370, 12 physical cores delivered 99.4% of the
24-thread throughput. Both used the same 48-panel input. With all 24
threads the engine sustained 2.31 million rows/s, 7.05× the throughput
of one fast core. B4 still accounts for about three quarters of the time
on a single panel.

## Fused replay

Times are median milliseconds for the complete table. Each pair used
the same public AES fixture, alternating which version ran first. Wins
count pairs in which the new version finished first.

| Processor | Workers | Rows | Before | After | Wins |
|---|---:|---:|---:|---:|---:|
| Zen 5, CPU 2 | 1 | 8,192 | 29.892 | 25.937 | 31/31 |
| Zen 5c, CPU 6 | 1 | 8,192 | 45.774 | 39.911 | 15/15 |
| Zen 5, CPU 2 | 1 | 393,216 | 1,395.100 | 1,202.971 | 5/5 |
| Zen 5, CPUs 0–3 | 4 | 393,216 | 375.489 | 325.986 | 5/5 |
| Zen 5 + 5c, physical | 12 | 393,216 | 212.726 | 171.563 | 11/11 |
| Zen 5 + 5c, SMT | 24 | 393,216 | 183.824 | 170.525 | 11/11 |
| Core i9-12900, CPU 8 | 1 | 8,192 | 62.067 | 60.949 | 98/132 |
| M2 Max | 1 | 8,192 | 136.845 | 115.404 | 56/82 |
| M2 Max | 12 | 98,304 | 409.170 | 362.928 | 27/36 |

The Ryzen boot had an empty isolated CPU list. The default affinity mask
and Rust exposed 24 logical CPUs, with 12 physical cores and four fast
cores. The 12-worker pool occupied CPUs 0–11. The 24-worker pool added
12–23. The ordered consumer now joins those workers during parallel
replay. Single-panel calls and single-thread pools keep the serial path.

The Intel and Mac hosts were shared. The one-minute load averages during
the two series ranged from 9.7 to 10.5 on Intel and 119 to 171 on the Mac.
Mac placement uses best-effort QoS and affinity hints. The timings include scheduling delays and
Accelerate can use internal threads. The median paired speedups were
1.019× on Intel and 1.158× and 1.088× on the Mac. The first 11-pair Mac
parallel run had a slower candidate median. The table pools that run with
the 25-pair repeat.

A separate 48-panel composite run used ten CPU workers, RADV STRIX1 and
XDNA 2 via HRX. Five warm trials gave 161.90 ms before and 162.85 ms after.
In the last trial the CPU, GPU and NPU completed 13, 33 and 2 panels.
The digest matched CPU replay. The trial ranges overlap.

## Kernel measurements and instruction selection

The pinned Zen 5 measurements below use 128 columns. W has 65,536 bits
per column and V has 126,976. Each entry is the median of ten three-call
medians, with scratch warmed before timing.

| Operation | Before, ms | After, ms | Observed in the optimized binary |
|---|---:|---:|---|
| Trace with cone | 1.199 | 0.425 | One direct KMOVQ per 64-wire fragment |
| B4, 256 rings | 22.959 | 19.781 | GFNI transpose, VPMULUDQ butterflies, IFMA accumulation |
| Gram | 0.671 | 0.672 | 24 VPANDD and VPOPCNTQ pairs per 6×4 tile step |
| Signed replay, 256 rows | 1.953 | 1.593 | 16 VPTERNLOGQ and VPOPCNTQ pairs per 4×4 tile step |
| Synthetic signed product, 768 rows | 5.136 | 4.907 | Same loop, three copies of the replay masks |
| Packed fold | 0.414 | 0.415 | Two VPDPBUSD instructions per group |

The synthetic product exercises the packed kernel separately from the
folded TensorBin1 protocol. For a global commitment of 128 dense columns
of 65,536 bits, including key preparation, Zen 5 took 27.356 → 24.047 ms.

- The previous signed loop reloaded four addresses from the stack on each
  vector step. The new signed loop and the Gram loop each have one loop
  branch, no stack traffic and no bounds checks in the full-vector body.
  A separate masked path handles the final short vector. The 4×4 choice
  came from sweeping nine tile shapes and seven column block sizes.
- Zen B4 uses eight YMM GFNI instructions in the mask helper. The first
  two stages are fused. The next six have fixed widths and use lazy
  residues below 2p with VPMINUQ. VPMADD52HUQ and VPMADD52LUQ accumulate
  the key products. The 16 KiB transform array lives on the stack. A ZMM
  save and reload surrounds cold monomial initialization.
- AVX2 B4 uses VPMULUDQ and VPMINUD. Alder Lake adds GFNI and uses
  VPDPBUSD in the fold. Its popcounts use VPSHUFB and VPSADBW.
- On the M2 Max, SQDMULH computes the NEON quotient. The packed products
  use CNT and UDOT. The fold uses TBL and eight SDOTs. Dense replay used
  the packed path at 6.80 ms versus 11.42 ms for a warm Accelerate SGEMM
  projection in the same candidate. The library selects its hardware
  internally, so a call to cblas_sgemm alone cannot confirm AMX execution.

## Bandwidth and cache checks

A single-thread 128 MiB copy, counting logical reads and writes, measured
45.75 GB/s on Zen 5, 34.83 GB/s on Alder Lake and 98.50 GB/s on the M2 Max.
These are streaming references. For the 768-row product, reading the packed
inputs and bias once and writing the output once totals 14,027,776 bytes,
or 459 bit terms per byte. That volume takes 0.307 ms at the Zen copy rate.
The actual 4.907 ms includes repeated cache accesses and computation,
delivering 1.31 trillion bit terms/s. The upper Gram triangle reached
1.56 trillion bit terms/s. These measurements do not establish a silicon
peak or measure physical DRAM bytes.

In separate pinned perf runs of 152 calls including warmup, B4 averaged
115 → 99 million user cycles and 41 → 18 million branches per call.
About 99% of the candidate B4 data requests reaching L2 hit there, and
about 94% for trace. Counters were multiplexed and include process setup.
The fixture's Zen trace planes, staging rows, hints and input words occupy
255.75 KiB per batch, excluding the panel outputs and schedule. Wider
tables can exceed this. The warm allocation test passed on each machine.
Plane initialization, padding and buffers for streams that OR into their
outputs still require clearing.

## Reproduction

The comparison linked the CPU sources from `ccaccca` and the edited
kernels into one temporary release driver with common dependencies.
It discarded warmup and checked the digest, folded integers and folded
commitments against the baseline on every trial. The workspace used thin
LTO, one codegen unit and runtime dispatch. Linux used rustc
`923c95cdf` with LLVM 23.1.1 and macOS used `91fe22da8` with LLVM 22.1.7.

To measure each revision separately, run the existing example in each tree.
The following Linux commands use the Ryzen CPU numbering above.

```sh
cargo build --release --locked -p spliff-cpu --example fused
exe=target/release/examples/fused
RAYON_NUM_THREADS=1 taskset -c 2 "$exe" 8192 31
RAYON_NUM_THREADS=1 taskset -c 2 "$exe" 393216 5
RAYON_NUM_THREADS=12 taskset -c 0-23 "$exe" 393216 11
RAYON_NUM_THREADS=24 taskset -c 0-23 "$exe" 393216 11
objdump -dC -Mintel "$exe"
```

On macOS, omit taskset, use 8,192 rows for one worker and 98,304 for 12,
and inspect the executable with `xcrun llvm-objdump -d --demangle`.
