# Proving a TFHE blind rotation

[`blind_rotation.py`](blind_rotation.py) runs 64 chained CMUX steps on two-component GLWE ciphertexts at N = 1,024 or 2,048. It uses the [MXU prover](../../prover/jax-tpu/README.md) with the FastBool opening. The proof checks evaluation of a supplied public key. It makes no claim that a key encrypts well-formed control bits. The modulus, noise, reproducible fixtures and proof system are experimental. The proof provides no zero-knowledge guarantee.

## Reproduce

Use Python with NumPy and JAX for proving. The verifier needs NumPy. The optional CPU build also needs C++17, OpenSSL and pkg-config. Run from the repository root. Keep generated witnesses and proofs in a separate output directory.

```sh
make -C prover/jax-tpu
app=apps/vfhe-blind-rotation
out=$(mktemp -d)
python3 -B "$app/test_blind_rotation.py"
for n in 1024 2048; do
    stem="$out/$n/rotation"
    python3 -B "$app/blind_rotation.py" prove "$out/$n" --n "$n"
    python3 -B "$app/blind_rotation.py" verify "$stem.public" "$stem.proof"
    python3 -B scripts/test_proof_tampering.py --tamper-public \
        --public "$stem.public" --proof "$stem.proof" -- \
        python3 -B "$app/blind_rotation.py" verify '{public}' '{proof}'
done
```

Each run writes four files. Only the public statement and proof are inputs to standalone verification.

| File | Contents |
|---|---|
| `rotation.cone` | A binary CONE1 program per coefficient index. Its 16,384 rows cover 64 steps and two components. Its 2,048 output bits encode the offset-binary gadget digits. |
| `rotation.witness` | Private input and carry bits in CONE1 order per coefficient, packed low bit first. The prover reads them back and evaluates the rows. |
| `rotation.public` | Magic `CMUX64v1`, N, initial GLWE, 64 masks, 64 GGSW keys and final GLWE. All numbers are little-endian unsigned 32-bit words. The keys have shape (64, 8, 2, N). Every coefficient and mask must be below Q. |
| `rotation.proof` | The sumchecks, committed evaluations, terminal images and masked response. The verifier reconstructs the fixed circuit and binds its bytes and the complete public statement to the transcript. |

## What the proof checks

Set Q = 2²⁰ and round each public mask to a rotation exponent with step Q/(2N), ties upward. For each step the prover computes the following equations over the negacyclic ring.

1. Decompose the signed rotation difference as `rot(x) − x = d + Q t`, with `0 ≤ d < Q` and `−2 ≤ t ≤ 1`.
2. Add `0x88888` to d modulo Q. Carry2 gates on bits 3 through 19 implement the rounding and radix-16 centering. Discard the low nibble and subtract eight from each remaining nibble. This yields four signed digits per component.
3. Check `y + Q h = x + M digits`. The external product sums eight negacyclic products for each output component. The 19-bit signed quotient covers the maximum magnitude at both degrees. The next step reads y as x. The last y must equal the public output.

The coefficient-local Boolean rows live in CONE1. The public affine equations couple different coefficients and steps and live in `Rotation.opening`. Those equations are essential to the statement. The witness generator uses two exact NTTs and CRT reconstruction. The only sequential dependence across the 64 CMUX steps is the accumulator.

The verifier samples a polynomial point r and independent step and component weights after commitment. It pulls the public GGSW map back onto the digit wires. For one public polynomial a, the transpose starts at a(r) and advances by `c[j+1] = r c[j] − (1 + r^N) a[N−1−j]`. This costs linear work in the public key length. It needs no intermediate ciphertexts, decomposition or external products on the verifier. Seven factored weights batch the step equations into the same opening as the Boolean rows and Bin1 projection. The two sumcheck contributions share a single authenticated witness evaluation.

The implementation inherits the MXU prototype’s limits on extraction, integer lifting and hidden ranges. It does not prove a security level for TFHE or the combined system.

## Small reference model

The original [reference script](vfhe_cone_proto.py) holds an exact-integer functional model of positive-cone checks for a TFHE `CMUX` blind rotation. It covers gadget decomposition, rounding, modulus switching, a committed 4-bit lookup table, and two-prime C127 arithmetic. It also contains a Gram-cost extrapolation. It is a Python model with toy FHE parameters, not a prover. The model is not zero knowledge and the verifier is not succinct (see Limitations).

### Reference usage

Python 3.12 or later with numpy. From this directory:

```sh
PYTHONDONTWRITEBYTECODE=1 python3 vfhe_cone_proto.py   # about 10 s
PYTHONDONTWRITEBYTECODE=1 python3 costs.py
```

- [`vfhe_cone_proto.py`](vfhe_cone_proto.py) runs 64 chained `CMUX` steps, the fold checks V1–V7, the step relations, and negative controls. The controls cover eleven verifier faults including blind range and blind opening, six witness faults, three re-proved body faults, and seven lookup faults. They also include all 16 lookup addresses, 864 local lookup flips, all 2^20 rounding inputs, 4,096 carry cases and C127 GEMM faults. `--sweep` injects a body fault at every step.
- [`costs.py`](costs.py) extrapolates Gram cost for several schedules. The M2 column scales one isolated 3.26 ms Metal Gram measurement linearly ([paper §6](../../paper/sections/06_hardware.tex)). The H100 and v6e columns are roofline models with assumed efficiencies; no H100 or TPU run backs them. The T4 lines scale [`prover/jax-tpu/t4_jax_results.json`](../../prover/jax-tpu/t4_jax_results.json) linearly.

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
