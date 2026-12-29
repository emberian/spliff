# Arm B against Arm C

[main.mm](main.mm) proves one statement twice with the one prover in
[libspliff](../libspliff): `spliff::prove_cone_zk` with `arm_mode = 1`,
ZK-FastBool, and with `arm_mode = 0`, ZK-SPLIFF. Both arms share the
witness, the backend, the shared-block B4 key and the outer keys of one
`ProverWorkspace`. Every proof is checked by `spliff::verify_cone_zk` on the
CPU.

Nothing here implements field arithmetic, a transform, a sumcheck or an
opening. The shaders are [libspliff's kernels](../libspliff/kernels.metal),
the circuits are the [`.cone` files](../cones) and the standalone verifier
is [spliff_verify.cpp](../libspliff/spliff_verify.cpp), compiled unchanged
into `tmp/`. The measurement loop is
[measure.hpp](../libspliff/include/spliff/measure.hpp) and the build rules
are [driver.mk](../libspliff/driver.mk). Both are shared with the
[Metal driver](../apple-metal).

This is an experimental protocol. Do not use it to protect real secrets.

## What the arms pay for

| Work | B, ZK-FastBool | C, ZK-SPLIFF |
|---|---|---|
| Stage-1 sumcheck | Degree-3 zerocheck of V (V − 1) over rows and columns | Degree-2 product over rows |
| Stage-1 target before masking | Zero | Contracted Gram and diagonal |
| Committed with the projection | K column evaluations of V | The K by K Gram matrix |
| Order | Sumcheck, then fold challenge | Gram and fold challenge, then sumcheck |

Both arms commit the same first root and fold W to 17, 18 or 19 signed
columns. They run the same outer cascade and terminal response over a
first-hop layout that differs by arm.

## Run

Use a Metal 4 Apple Silicon Mac, Xcode command-line tools, make and
Python 3.11+. All output stays under `tmp/` and `results/`.

```sh
make -j4                  # tmp/ablation and tmp/spliff_verify
make smoke                # both arms once, cold verify, bit flips
tmp/ablation --cone ../cones/simon128.cone --k 256 --instances 16384 --trials 4
make reproduce TRIALS=4   # the six-case matrix under results/replay-<UTC>/
make tamper               # 256 single-bit and 64 multi-bit flips plus statement flips, per arm
```

`--backend cpu` runs both arms without the GPU. `--out DIR` keeps
`<case>.public`, `<case>-B.spliff` and `<case>-C.spliff`, which
`tmp/spliff_verify <public> <proof>` reads. `--json` prints one line per arm
and one line of ratios. `--fixed-zk-seed` derives the masking seed from
`--seed`. Otherwise every proof draws 32 fresh bytes from the operating
system. Each run makes one untimed pass per arm, then alternates which arm
goes first. The reported stage row is the trial with the median total, and
ratios above 1 favor C.

The stage columns are libspliff's `StageTimings`: trace, first commitment,
projection, Gram or column evaluations with their root, fold, stage-1
sumcheck, reverse tie, and the outer cascade with the terminal response.

## State on 2026-12-29

One smoke pass on a shared M2 Max with a load average above 200 while other
sessions were editing libspliff. No timing was taken and nothing here says
anything about the relative cost of the arms.

| Case | B bytes | C bytes | Standalone verifier | Bit and frame flips rejected |
|---|---:|---:|---|---|
| sha256-16384-K256 | 125,657 | 124,574 | accepted both | B 234 of 234, C 234 of 234 |

libspliff changed several times during the pass. Across those states
SIMON-128 at 16,384 instances and K = 256 gave proofs of 111,450 to
182,660 bytes, each accepted by the verifier built with it. Under the load
one SHA-256 proof took over 100 s and one check 12 s or more, so the timed
matrix waits for an idle host.

## What was removed

The earlier harness had its own copies of the field, transform, leaf,
verifier and wire code, and two more arms: A, the DirectBatch-Fq3 weighted
zerocheck, and BW, its packed form. libspliff has no such arms, so they are
no longer reproducible from this tree. `results/paired.md` and
`results/verification.json` are records of the removed paired harness at
its earlier, smaller parameters. Its tables are in this file's history.

The two arms share libspliff's parallel 64-lane witness generator and
one proving workspace. [common.hpp](common.hpp) checks the default
dimensions and primes read by [verify_params.py](../../scripts/verify_params.py)
against the compiled library. The [circuit certificate](../circuit-certificate)
checks the shared evaluator directly.
