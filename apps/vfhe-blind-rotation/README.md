# Proving a TFHE blind rotation

[`blind_rotation.py`](blind_rotation.py) proves 64 chained CMUX operations on
two-component GLWE ciphertexts at N = 1,024 or 2,048. The default is
**PM60 positive-cone Gram folding**. Use `--arm both` to run FastBool on
the same public statement and witness. Each proof gets fresh independent
commitment blinds, sumcheck masks, endpoint pads and Gaussian randomness.

The statement concerns evaluation under the supplied public GGSW keys.
It does not establish that those keys encrypt well-formed control bits.
The fixtures are deterministic and the TFHE parameters are experimental.
The [MXU prover](../../prover/jax-tpu/README.md) documents the masking
mechanisms and arithmetic checks. This composition has no end-to-end
HVZK or 135-bit post-quantum certificate.

## Reproduce

Run from the repository root with Python, NumPy and JAX. Verification
only needs NumPy. The optional host library uses C++17, OpenSSL and
pkg-config. Keep the output directory private.

```sh
make -C prover/jax-tpu
app=apps/vfhe-blind-rotation
out=$(mktemp -d)
python3 -B "$app/test_blind_rotation.py"
for n in 1024 2048; do
    stem="$out/$n/rotation"
    python3 -B "$app/blind_rotation.py" prove "$out/$n" --n "$n" --arm both --trials 3
    for arm in spliff fastbool; do
        proof="$stem.proof"
        if [ "$arm" = fastbool ]; then proof="$stem.fastbool.proof"; fi
        python3 -B "$app/blind_rotation.py" verify --arm "$arm" "$stem.public" "$proof"
        python3 -B scripts/test_proof_tampering.py --tamper-public \
            --public "$stem.public" --proof "$proof" -- \
            python3 -B "$app/blind_rotation.py" verify --arm "$arm" '{public}' '{proof}'
    done
done
```

Omit `--trials` to generate just one proof per requested arm. The
standalone command needs only the public file and the selected proof.

| File | Contents |
|---|---|
| `rotation.cone` | CONE1 program per coefficient index, with 16,384 rows and 2,048 output bits. |
| `rotation.witness` | Private inputs and carries in CONE1 order, packed low bit first. The prover reads them back and evaluates the rows. |
| `rotation.public` | Magic `CMUX64v1`, N, initial GLWE, 64 masks, 64 GGSW keys of shape (64, 8, 2, N) and final GLWE. Integers are little-endian unsigned 32-bit words. Coefficients and masks must be below Q. |
| `rotation.proof` | SPLIFF commitments, masked sumchecks and openings. |
| `rotation.fastbool.proof` | Separate FastBool proof, generated for `--arm fastbool` or `--arm both`. |

## What the proof checks

Set Q = 2²⁰ and round each public mask to a rotation exponent with step
Q/(2N), ties upward. Each step uses the negacyclic ring.

1. Decompose `rot(x) − x = d + Q t`, with `0 ≤ d < Q` and `−2 ≤ t ≤ 1`.
2. Add `0x88888` to d modulo Q. Carry2 gates on bits 3 through 19 implement
   rounding and radix-16 centering. Discard the low nibble and subtract
   eight from each remaining nibble to get four signed digits per component.
3. Require `y + Q h = x + M digits`. The external product sums eight
   negacyclic products per output component. A signed 19-bit quotient
   covers the maximum at both degrees. The next step reads y as x. The last
   y must equal the public output.

The verifier binds the fixed CONE1 bytes and full public statement. It
checks bitness of both the committed witness W and the virtual rows V.
SPLIFF commits the Bin1 projections and symmetric Gram entries before
drawing the 64 × 19 fold. The folded checks include the linear column-sum
identity, the quadratic Gram identity and per-block norms.

The GGSW map changes at every step. A single folded witness cannot
represent that dependence. `Rotation.opening` pulls each public map back
onto its own step column at a random polynomial point r. For a polynomial
a the transpose starts at a(r) and advances by
`c[j+1] = r c[j] − (1 + r^N) a[N−1−j]`. Seven factored weights batch the
step equations into the authenticated opening of the original W columns.
The verifier works linearly in the public key length and needs no
intermediate ciphertexts or forward CMUX execution.

## Paired CPU run

The run used a Ryzen AI 9 HX PRO 370, Python 3.13.18, JAX 0.12.2 with the
CPU backend, NumPy 2.6.0 and the compiled verifier. The process was pinned
to two physical cores with one hardware thread per core. Each size had
one warm-up per arm and three paired warm trials with alternating order.
The benchmark includes packing the witness, proving and serializing in
memory. Fixture construction, NTT evaluation, CONE1 reload and file output
are outside the prover interval. Verification includes rereading both files
and rebuilding the public relation in the same process.

The table retains warm samples with idle sibling threads and less than
1% additional busy time on the selected CPUs. Additional time was estimated
from Linux CPU counters minus process CPU seconds, rounded down to zero
when the counters disagreed. Other cores were shared. The CLI prints all
trials, so its unfiltered median may differ. There are too few isolated
samples to establish a speed winner.

| N | Arm | Retained trials | Prove (s) | Verify (s) | Proof bytes |
|---:|---|---|---|---|---:|
| 1,024 | SPLIFF | 2, 3 | 25.820, 26.131 | 0.613, 0.656 | 28,834,032 |
| 1,024 | FastBool | 1 | 24.871 | 0.616 | 28,754,160 |
| 2,048 | SPLIFF | 1 | 49.338 | 1.221 | 56,762,608 |
| 2,048 | FastBool | 1 | 48.075 | 1.094 | 56,682,736 |

The paired processes reached about 1.6 and 2.7 GiB resident memory.
These runs predate a change to int32 accumulation of the binary Gram
matrix and the removal of a redundant modular reduction. The final
standalone verifier accepts all four files. The tampering suite rejected
33 mutations per file, including public data, framing and single- and
multi-bit proof changes. The NumPy-only verifier also accepted the
1,024-degree SPLIFF proof.

## Small reference model

The original [reference script](vfhe_cone_proto.py) holds an exact-integer functional model of positive-cone checks for a TFHE `CMUX` blind rotation. It covers gadget decomposition, rounding, modulus switching, a committed 4-bit lookup table, and two-prime C127 arithmetic. It also contains a Gram-cost extrapolation. It is a Python model with toy FHE parameters, not a prover. The model is not zero knowledge and the verifier is not succinct (see Limitations).

### Reference usage

Python 3.12 or later with numpy. From this directory:

```sh
PYTHONDONTWRITEBYTECODE=1 python3 vfhe_cone_proto.py   # about 10 s
PYTHONDONTWRITEBYTECODE=1 python3 costs.py
```

- [`vfhe_cone_proto.py`](vfhe_cone_proto.py) runs 64 chained `CMUX` steps, the fold checks V1–V7, the step relations, and negative controls. The controls cover eleven verifier faults including blind range and blind opening, six witness faults, three re-proved body faults, and seven lookup faults. They also include all 16 lookup addresses, 864 local lookup flips, all 2^20 rounding inputs, 4,096 carry cases and C127 GEMM faults. `--sweep` injects a body fault at every step.
- [`costs.py`](costs.py) extrapolates Gram cost for several schedules. The M2 column scales one isolated 3.26 ms Metal Gram measurement linearly ([paper §7](../../paper/sections/07_evaluation.tex)). The H100 and v6e columns are roofline models with assumed efficiencies; no H100 or TPU run backs them. The T4 lines scale [`prover/jax-tpu/t4_jax_results.json`](../../prover/jax-tpu/t4_jax_results.json) linearly.

### Reference commitments

Every commitment is `A [w ‖ r]` over `R_q = Z_q[X]/(X^256 + 1)`. Here r is fresh blinding drawn from `os.urandom`. This covers the witness columns, the table, every lookup input and every lookup output. The verifier checks each folded opening `A [z_t ‖ rz_t] = Σ_k α_{t,k} C_k` and bounds `rz_t` in both the infinity and Euclidean norms.

| Parameter | This model | libspliff rank-7 B4 key |
|---|---|---|
| Ring | `Z_q[X]/(X^256 + 1)`, negacyclic NTT | same |
| Modulus | `q = 2,147,483,137 · 2,147,478,017` (CRT) | same primes |
| Rank | 7 (8 would apply at K = 1,024) | 7 |
| Matrix | uniform in the NTT domain, from SHAKE-256 | shared block key |
| Blinding | 28 ring elements of uniform int16 coordinates (leftover hash lemma) | MLWE secret and error |
| Hiding (script output) | statistical distance ≤ 2^-1793 if the family is universal | computational |
| Folded-opening binding (script output) | β = 2^32.1, infinity norm 2^29 < q/2, MSIS n = 1,792: BKZ-1365, about 362 quantum bits | — |

The binding figure is a first-order Core-SVP heuristic for one folded opening. It does not cover extraction of per-column openings, which multiplies β by challenge differences, and it was not checked with the lattice estimator. Both primes are 1 mod 512, so `X^256 + 1` splits completely. A leftover-hash argument over such a ring needs a ring regularity lemma, which has not been worked out here.

The earlier version of this model used a rank-8 scalar map over `2^61 - 1` with no blinding. A one-bit output commitment was `a_0 · y mod P`, so `y = c_0 · a_0^{-1}`. A 16-bit table fell to a 2^16 brute force, and LLL breaks binding at those dimensions. The script now checks that recommitting a guessed output or table without its blinding matches nothing.

### Reference limitations

- **The folded witness is public.** `Z = W α` and the folded blinds go in the clear. Z reveals 17 integer combinations of the 64 witness columns. In the lookup proof it reveals `sum(α_t) · T`, and the script recovers the table from an accepted proof. The commitments hide the statement only from someone who does not see a proof. A private lookup needs masked columns and a hidden terminal opening, which this model does not have.
- **The verifier does about as much work as replay.** The `CMUX` trace is public. Each step multiplies by its own GGSW matrix, so `Σ_i α_i Uᵀ M_i d_i` is not a function of Z. The verifier therefore derives the unique gadget digits of every step from the public trace, pins them to Z, and evaluates each step's map with a random left projection. Dropping that work would let a prover fold false products. A replay-free verifier would need private intermediate states and a sumcheck reducing the column-specific forms to an authenticated evaluation of the committed witness. The separate large circuit above uses this approach.
- **The FHE parameters are toys:** N = 16, Q = 2^20, base 16, four levels. They give no FHE security and the fixtures are deterministic. No CCA, simulation or concrete security claim is made.
