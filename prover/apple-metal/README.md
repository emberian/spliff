# Apple Silicon Metal 4 driver

[main.mm](main.mm) drives the one prover and verifier in
[libspliff](../libspliff). It calls `spliff::prove_cone_zk` on the Metal 4
backend, checks every proof with `spliff::verify_cone_zk` on the CPU and
prints the stage timings. With `--cpu` it proves the same statement on the
CPU backend as well, and under `--fixed-zk-seed` the two proofs must be
byte-identical.

Nothing here implements field arithmetic, a transform, a sumcheck or an
opening. The shaders are [libspliff's kernels](../libspliff/kernels.metal),
the circuits are the [`.cone` files](../cones) and the standalone verifier
is [spliff_verify.cpp](../libspliff/spliff_verify.cpp), compiled unchanged
into `tmp/`. The measurement loop is
[measure.hpp](../libspliff/include/spliff/measure.hpp) and the build rules
are [driver.mk](../libspliff/driver.mk). Both are shared with the
[arm comparison](../ablation).

This is an experimental protocol. Do not use it to protect real secrets.

## Run

Use a Metal 4 Apple Silicon Mac, Xcode command-line tools, make and
Python 3.11+. All output stays under `tmp/` and `results/`.

```sh
make -j4                  # tmp/metal and tmp/spliff_verify
make smoke                # one Metal proof, one CPU proof, cold verify, bit flips
tmp/metal --cone ../cones/simon128.cone --k 256 --instances 16384 --trials 4 --cpu --fixed-zk-seed
make reproduce TRIALS=4   # the six-case matrix under results/replay-<UTC>/
make tamper               # 256 single-bit and 64 multi-bit flips plus statement flips
```

`--arm fastbool` selects Arm B. The default is Arm C, ZK-SPLIFF. `--out DIR`
keeps `<case>.public` and `<case>-<backend>.spliff`, the pair that
`tmp/spliff_verify <public> <proof>` reads. `--json` prints one line per
backend. Without `--fixed-zk-seed` every proof draws 32 fresh bytes from
the operating system. Each run makes one untimed pass per backend, then
alternates which backend goes first. The reported stage row is the trial
with the median total.

## State on 2026-12-29

One smoke pass, Arm C, on a shared M2 Max with a load average above 200
while other sessions were editing libspliff. No timing was taken.

| Case | Metal against CPU, one ZK seed | Standalone verifier |
|---|---|---|
| sha256-16384-K256 | 124,596 bytes each, byte-identical | accepted |

The standalone verifier rejected 234 of 234 bit and frame flips of the
Arm C SHA-256 proof from the [arm comparison](../ablation). At rank 7 the shared B4 key is 3.50 MiB.
Under that load one proof took over 100 s and one check 30 s or more, so
the timed matrix waits for an idle host.

## Shared code

The driver uses libspliff's parallel 64-lane witness generator and keeps
one workspace per backend. Run `make check-packing` to compare every
public and witness plane at 16,384 and 65,536 instances across two
column layouts. This CPU check also covers the ablation driver’s shared
generator. [common.hpp](common.hpp) checks the dimensions
and moduli read by [verify_params.py](../../scripts/verify_params.py)
against the library at compile time. [bit_planes.hpp](bit_planes.hpp)
provides the in-place 64 by 64 transpose used by the contract and
optimization adapters. [check_batch.py](check_batch.py) runs a fresh
standalone checker for each receipt produced by a native batch.

The following headers and kernels serve other applications.

| Files | Still read by |
|---|---|
| `split.hpp`, `opening.hpp`, `adjoint.hpp`, `contract.hpp`, `make_cdt.py` | [solana-slot](../../apps/solana-slot) (`tucked.hpp`, `build.rs`, `Makefile`) |
| `ring.hpp`, `engines_paired.hpp`, `paired.hpp`, `statement.hpp`, `paired.metal` | solana-slot and [rv64im-zkvm](../../apps/rv64im-zkvm) (`outer.hpp`, `receipt.hpp`, `common.hpp`) |

`results/paired.json` and `results/stages.md` are the records of the removed
paired harness at its earlier, smaller parameters. Its tables and the
raw-wire benchmark text are in this file's history. The Apple program that
wrote the [raw fixtures](../wire.sha256) is removed with them.
