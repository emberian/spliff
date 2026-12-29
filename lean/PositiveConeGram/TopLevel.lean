import PositiveConeGram.Gates
import PositiveConeGram.SchwartzZippel
import PositiveConeGram.Extraction
import PositiveConeGram.Composition

/-!
# `PositiveConeGram.TopLevel` — Whole-DAG Compiler, Binary Projection Tail, & Byte-Verifier Soundness

Mechanizes the five top-level closure results of **Positive-Cone Integer Arithmetization +
High-Arity Gram Folding** (`Init`/`Std` only, zero Mathlib, zero `sorry`, zero custom axioms, zero
`native_decide`):

1. **Section 1 — Whole-DAG Compiler Equivalence (`compileDag_complete`, `compileDag_sound_over_Z`,
   `compileDag_sat_iff`, & `tooth_unconstrained_and_inputs_unsound`)**:
   Well-scoped multi-gate circuit representation (`LinExpr`, `BoolLinExpr`, `DagStep`, `ConeDag`)
   supporting `inputBit` (1 committed slot, 1 cone row), `virtualNot` / `virtualAffine` (**0
   committed witness bits, 0 cone rows**), `andGate` (**1** parity cone row yielding both `AND`
   and virtual `XOR`), `fullAdder` (**1** cone row yielding both `Maj` and virtual `XOR3`),
   `skipAdder5` (`SHA-256` 5-input skip-adder allocating 2 committed bits `l, h` and emitting
   **only 2** cone rows `l` and `u = s - 2l - 4h`, deriving `h ∈ {0, 1}` for free), and
   `publicAssertEq` / `publicPinBit` (2-row `{0, 1}` cone equality gadget `2d ∈ {0, 1} ∧ -2d ∈ {0, 1} ↔ d = 0`
   over **all** `ℤ`). Proves exact bidirectional satisfaction equivalence over **all** integer
   vectors `w : Vec` (`ℤ^M`), paired with negative compiler tooth `tooth_unconstrained_and_inputs_unsound`.

2. **Section 2 — Finite-Counting Binary Projection Tail & Closed-World Soundness
   (`exists_coord_abs_ge_of_sq_ge`, `rademacher_row_tail_bound`, `rademacher_proj_tail_bound`,
   `binary_mod_proj_tail_bound`, `countBadProjEvent_le_K_mul_twoNeg_R`, & `closed_affine_gram_soundness`)**:
   Replaces an external short-lift hypothesis with explicit finite reflection-involution counting:
   - Over `ℤ` with Rademacher rows `J ∈ {-1, 1}^{R × M}`, coordinate sign-flipping proves at most
     `2^{M - 1}` of `2^M` rows satisfy `|⟨j, z⟩| < T` when `∃ i* < M, |z_{i*}| ≥ T > 0`, and at
     most `2^{R M - R}` of `2^{R M}` matrices satisfy `∀ r < R, |⟨J_r, z⟩| < T` (`≤ 2^{-R}`).
   - Modulo odd `q` on centered lifts `w^* = ctrMod q (…)` (where Tooth 1 showed `2 w^*_{i*} ≡ ±1 (mod q)`
     blinds `±1` sign-flips at half-integers `-(q - 1)/2`), `{0, 1}^{R × M}` bit-toggling shifts
     `⟨j, w^*⟩` by `1 · w^*_{i*}` (not `2 · w^*_{i*}`), proving at most `2^{R M - R}` of `2^{R M}`
     binary projection matrices pass `|ctrMod q ⟨J_r, w^*⟩| ≤ B_proj` whenever
     `sq M w^* ≥ M * (2 B_proj + 1)^2` and `4 B_proj < q`, and union-counting `BadProjEvent` by
     `≤ K / 2^nProj` (`countBadProjEvent_le_K_mul_twoNeg_R`).

3. **Section 3 — Executable Byte-Level Verifier & Anchor-Transcript + Rewound-Fork Soundness
   (`encodeProofBytes`, `decodeProofBytes`, `int8_byte_rejection_unbiased`, `verifyProofBytes`,
   `decode_encode_roundtrip`, `verifyProofBytes_rejects_trailing_and_noncanonical`,
   `verifyProofBytes_honest_accepts`, & `verifyProofBytes_sound_or_msis_or_bad_event`)**:
   Canonical `List UInt8` proof codec with fixed magic header, parameter tags, strict canonical
   little-endian integer decoding (rejecting negative zero, non-minimal high bytes, out-of-range
   commitment residues `≥ q`, and trailing bytes), domain-separated two-outer-root transcript
   oracle (`tagU1`/`tagJ` pre-`J`, `tagU2`/`tagAlpha` post-`J` pre-`Alpha`), zero-bias `INT8` byte
   rejection sampling (`0..254 ↦ [-127, 127]`, `255` rejected), executable `Bool` verifier, and
   soundness combining canonical anchor query bindings under `ro` with rewound fork transcripts.

4. **Section 4 — Box-Masking Bijection & Finite `Frac` Boundary Count
   (`simulateZ`, `hvzk_interior_box_pointwise_uniform`, `hvzk_box_mask_tv_bound`, &
   `tooth_unmasked_or_rank1_distinguishable`)**:
   Response simulator on `[-B_mask, B_mask]^{M × τ}`, witness-independent bijection on the interior
   box `[-B_mask + B_shift, B_mask - B_shift]^{M × τ}`, exact `Frac` single-coordinate and
   union-bounded exterior counts `≤ (M · τ · 2 B_shift) / (2 B_mask + 1)`, and concrete
   `(M, K, τ) = (2, 2, 2)` rank-1 nullspace distinguishability tooth.

5. **Section 5 — Kernel-Checked End-to-End Byte-Level Known-Answer Suite
   (`kat_byte_verifier_suite` via `decide +kernel`)**:
   Multi-gate `ConeDag` combining `inputBit`, `virtualNot`, `andGate`, `fullAdder`, `skipAdder5`,
   and `publicPinBit`, serialized by the executable prover into `honestProofBytes : List UInt8`,
   with Lean 4 kernel verification (`decide +kernel`) that `verifyProofBytes … honestProofBytes = true`
   and all **5 mutated byte arrays** (flipped `C` byte, flipped `Y` byte, asymmetric `G` byte,
   perturbed `W'` byte, and appended trailing `0x00` byte) evaluate to `false`.
-/

namespace PositiveConeGram.TopLevel

set_option autoImplicit false
set_option maxHeartbeats 2000000

open PositiveConeGram.Gates
open PositiveConeGram.SchwartzZippel
open PositiveConeGram.Extraction
open PositiveConeGram.Composition

/-! ## 1. Whole-DAG Compiler Equivalence (`compileDag_sat_iff` + Public I/O Pinning) -/

/-- Well-scoped affine integer wire expression over `M` committed witness slots:
represents `c0 + ∑_{i < M} coeff(i) * w(i)`. -/
structure LinExpr (M : Nat) where
  coeff : Vec
  c0 : Int

namespace LinExpr

/-- Evaluate `e : LinExpr M` on any integer vector `w : Vec`. -/
def eval {M : Nat} (e : LinExpr M) (w : Vec) : Int :=
  ip M e.coeff w + e.c0

/-- Constant affine expression `k` (**0 committed witness slots, 0 cone rows**). -/
def const (M : Nat) (k : Int) : LinExpr M :=
  { coeff := fun _ => 0, c0 := k }

/-- Coordinate projection `w_idx` (`idx < M`). -/
def var (M idx : Nat) : LinExpr M :=
  { coeff := fun i => if i = idx then 1 else 0, c0 := 0 }

/-- Weaken `e : LinExpr M` to `M + k` committed slots (preserving evaluation on all `w : Vec`). -/
def weaken {M : Nat} (k : Nat) (e : LinExpr M) : LinExpr (M + k) :=
  { coeff := fun i => if i < M then e.coeff i else 0, c0 := e.c0 }

/-- Virtual Boolean negation `1 - e` (**0 committed witness slots, 0 cone rows**). -/
def vnot {M : Nat} (e : LinExpr M) : LinExpr M :=
  { coeff := fun i => -e.coeff i, c0 := 1 - e.c0 }

/-- Virtual affine linear combination `a * e1 + b * e2 + c` (**0 committed slots, 0 cone rows**). -/
def comb {M : Nat} (a : Int) (e1 : LinExpr M) (b : Int) (e2 : LinExpr M) (c : Int) : LinExpr M :=
  { coeff := fun i => a * e1.coeff i + b * e2.coeff i,
    c0 := a * e1.c0 + b * e2.c0 + c }

theorem eval_const (M : Nat) (k : Int) (w : Vec) :
    (const M k).eval w = k := by
  unfold eval const ip
  dsimp only
  have hz : ∀ m : Nat, sumR m (fun i => (0 : Int) * w i) = 0 := by
    intro m; induction m with
    | zero => rfl
    | succ m ih =>
      simp only [sumR]
      rw [ih]
      omega
  rw [hz M, Int.zero_add]

theorem eval_var (M idx : Nat) (hidx : idx < M) (w : Vec) :
    (var M idx).eval w = w idx := by
  unfold eval var ip
  dsimp only
  rw [Int.add_zero]
  induction M with
  | zero => omega
  | succ m ih =>
    simp only [sumR]
    by_cases him : idx = m
    · subst him
      have hz : sumR idx (fun i => (if i = idx then (1 : Int) else 0) * w i) = 0 := by
        have hcong : sumR idx (fun i => (if i = idx then (1 : Int) else 0) * w i) =
            sumR idx (fun _ => 0) :=
          sumR_congr_ext idx _ _ (fun i hi => by
            have hne : i ≠ idx := by omega
            simp [hne])
        rw [hcong]
        clear hidx ih hcong
        induction idx with
        | zero => rfl
        | succ n ihn => simp only [sumR, ihn, Int.add_zero]
      simp [hz]
    · have hlt : idx < m := by omega
      have hne : m ≠ idx := by omega
      simp [hne, ih hlt]

theorem eval_weaken {M : Nat} (k : Nat) (e : LinExpr M) (w : Vec) :
    (e.weaken k).eval w = e.eval w := by
  unfold eval weaken ip
  dsimp only
  congr 1
  induction k with
  | zero =>
    apply sumR_congr_ext
    intro i hi
    have hi' : i < M := by omega
    change (if i < M then e.coeff i else 0) * w i = e.coeff i * w i
    simp [hi']
  | succ k ih =>
    have hadd : M + (k + 1) = (M + k) + 1 := by omega
    rw [hadd]
    simp only [sumR]
    have hnot : ¬ (M + k < M) := by omega
    simp only [hnot, ↓reduceIte, Int.zero_mul, Int.add_zero]
    exact ih

theorem eval_vnot {M : Nat} (e : LinExpr M) (w : Vec) :
    e.vnot.eval w = 1 - e.eval w := by
  unfold eval vnot ip
  dsimp only
  have hneg : ∀ (m : Nat) (f : Vec), sumR m (fun i => -f i * w i) = -sumR m (fun i => f i * w i) := by
    intro m f
    induction m with
    | zero => rfl
    | succ m ih =>
      simp only [sumR]
      rw [ih, Int.neg_mul]
      omega
  rw [hneg M e.coeff]
  omega

theorem eval_comb {M : Nat} (a : Int) (e1 : LinExpr M) (b : Int) (e2 : LinExpr M) (c : Int)
    (w : Vec) :
    (comb a e1 b e2 c).eval w = a * e1.eval w + b * e2.eval w + c := by
  unfold eval comb ip
  dsimp only
  have hlin : sumR M (fun i => (a * e1.coeff i + b * e2.coeff i) * w i) =
      a * sumR M (fun i => e1.coeff i * w i) + b * sumR M (fun i => e2.coeff i * w i) := by
    have s1 : sumR M (fun i => (a * e1.coeff i + b * e2.coeff i) * w i) =
        sumR M (fun i => a * (e1.coeff i * w i) + b * (e2.coeff i * w i)) := by
      apply sumR_congr_ext; intro i _
      rw [Int.add_mul, Int.mul_assoc, Int.mul_assoc]
    rw [s1, sumR_add_ext, sumR_mul_left_ext, sumR_mul_left_ext]
  rw [hlin, Int.mul_add, Int.mul_add]
  omega

end LinExpr

/-- Convert `Bool` to `Int` (`false ↦ 0`, `true ↦ 1`). -/
def boolToInt (b : Bool) : Int :=
  if b then 1 else 0

theorem boolToInt_bit (b : Bool) : boolToInt b = 0 ∨ boolToInt b = 1 := by
  cases b <;> simp [boolToInt]

/-- **2-Row Integer Zero-Equality Cone Gadget**:
Over **all** integers `d ∈ ℤ` (with zero upstream range assumption!), the two `{0, 1}` cone rows
`2 * d ∈ {0, 1}` and `-2 * d ∈ {0, 1}` hold simultaneously **iff** `d = 0`! -/
theorem two_row_zero_pin_iff (d : Int) :
    ((2 * d = 0 ∨ 2 * d = 1) ∧ (-2 * d = 0 ∨ -2 * d = 1)) ↔ d = 0 := by
  constructor
  · rintro ⟨h1, h2⟩
    rcases h1 with h1a | h1b <;> rcases h2 with h2a | h2b <;> omega
  · intro hd
    subst hd
    simp

/-- Well-scoped Boolean wire expression over `M` committed slots and `numIn` boolean DAG inputs,
generated strictly from upstream proven-Boolean wires (`constBool`, `vnot`, or an allocated
Boolean wire / virtual parity wire of the DAG). Keeping `BoolLinExpr` structurally distinct from
arbitrary `virtualAffine` (`LinExpr`) enforces at the type level that `andGate`, `fullAdder`, and
`skipAdder5` are only fed wires whose `{0, 1}` booleanity is already guaranteed by the topological
cone invariant! -/
structure BoolWire (M numIn : Nat) where
  expr : LinExpr M
  sem : (Nat → Bool) → Bool

namespace BoolWire

def const (M numIn : Nat) (b : Bool) : BoolWire M numIn :=
  { expr := LinExpr.const M (boolToInt b),
    sem := fun _ => b }

def weaken {M numIn : Nat} (k : Nat) (bw : BoolWire M numIn) : BoolWire (M + k) numIn :=
  { expr := bw.expr.weaken k,
    sem := bw.sem }

/-- Virtual `NOT` gate `1 - e`: **0 committed witness bits, 0 cone rows**! -/
def vnot {M numIn : Nat} (bw : BoolWire M numIn) : BoolWire M numIn :=
  { expr := bw.expr.vnot,
    sem := fun env => !(bw.sem env) }

end BoolWire

/-- Compiled affine positive-cone system `V = L w + c ∈ ℤ^N` over `M` committed slots, packaged
as a chronological list of affine rows `rows : List (LinExpr M)` (so `N = rows.length`,
`L r i = (rows[r]).coeff i`, `c r = (rows[r]).c0`). -/
structure CompiledAffineCone where
  M : Nat
  rows : List (LinExpr M)

namespace CompiledAffineCone

def N (cc : CompiledAffineCone) : Nat := cc.rows.length

def rowAt (cc : CompiledAffineCone) (r : Nat) : LinExpr cc.M :=
  cc.rows.getD r (LinExpr.const cc.M 0)

def L (cc : CompiledAffineCone) : Mat :=
  fun r i => (cc.rowAt r).coeff i

def c (cc : CompiledAffineCone) : Vec :=
  fun r => (cc.rowAt r).c0

theorem affineWire_eq_rowAt_eval (cc : CompiledAffineCone) (w : Vec) (r : Nat) :
    affineWire cc.M cc.L cc.c w r = (cc.rowAt r).eval w := rfl

end CompiledAffineCone

/-- Well-scoped multi-gate circuit DAG indexed by `(numIn, M)` (`numIn` boolean circuit inputs,
`M` committed witness slots allocated so far):
1. `empty`: empty base DAG (`M = 0`, `0` cone rows).
2. `inputBit`: reads boolean input `inIdx < numIn`, allocates 1 committed slot `w_M`, emits 1
   cone row `w_M ∈ {0, 1}`.
3. `virtualAffine`: defines an arbitrary integer affine combination (**0 committed slots, 0 cone
   rows**) — recorded in the DAG without inflating `M` or `N`!
4. `andGate`: takes two proven-Boolean wires `e1, e2 : current → BoolWire`, allocates **1**
   committed slot `z = w_M`, emits **1** parity cone row `e1 + e2 - 2z ∈ {0, 1}` (yielding both
   Boolean `z = e1 ∧ e2` and virtual `0`-bit `xor = e1 ⊕ e2`!).
5. `fullAdder`: takes three proven-Boolean wires `e1, e2, e3`, allocates **1** committed carry
   slot `cout = w_M`, emits **1** cone row `e1 + e2 + e3 - 2 cout ∈ {0, 1}` (yielding both
   Boolean `cout = maj(e1, e2, e3)` and virtual `0`-bit `sum = e1 ⊕ e2 ⊕ e3`!).
6. `skipAdder5`: 5-input `SHA-256` skip-adder taking five proven-Boolean wires `e1..e5` (`s ∈ [0..5] ⊆ [0..7]`),
   allocating **2** committed carry slots `l = w_M, h = w_{M+1}` and emitting **only 2** cone rows
   `l` and `u = e1 + e2 + e3 + e4 + e5 - 2l - 4h` (deriving `h ∈ {0, 1}`, `h = s / 4`, `l = (s / 2) % 2`,
   and `u = s % 2` for free via `five_input_skip_adder_two_row_iff`!).
7. `publicAssertEq`: enforces exact integer equality `e1 = e2` over **all** `ℤ` via the 2-row
   `{0, 1}` cone gadget `2(e1 - e2) ∈ {0, 1}` and `2(e2 - e1) ∈ {0, 1}` (**0** new committed slots!).
8. `publicPinBit`: pins wire `e` to public boolean `b` (`e = boolToInt b`) over **all** `ℤ` via
   `publicAssertEq` against `const (boolToInt b)` (**0** new committed slots!). -/
inductive ConeDag (numIn : Nat) : Nat → Type where
  | empty : ConeDag numIn 0
  | inputBit {M : Nat} (prev : ConeDag numIn M) (inIdx : Nat) :
      ConeDag numIn (M + 1)
  | virtualNot {M : Nat} (prev : ConeDag numIn M) (e : BoolWire M numIn) :
      ConeDag numIn M
  | virtualAffine {M : Nat} (prev : ConeDag numIn M) (e : LinExpr M) :
      ConeDag numIn M
  | andGate {M : Nat} (prev : ConeDag numIn M)
      (e1 e2 : BoolWire M numIn) :
      ConeDag numIn (M + 1)
  | fullAdder {M : Nat} (prev : ConeDag numIn M)
      (e1 e2 e3 : BoolWire M numIn) :
      ConeDag numIn (M + 1)
  | skipAdder5 {M : Nat} (prev : ConeDag numIn M)
      (e1 e2 e3 e4 e5 : BoolWire M numIn) :
      ConeDag numIn (M + 2)
  | skipAdder7 {M : Nat} (prev : ConeDag numIn M)
      (e1 e2 e3 e4 e5 e6 e7 : BoolWire M numIn) :
      ConeDag numIn (M + 2)
  | publicAssertEq {M : Nat} (prev : ConeDag numIn M)
      (e1 e2 : LinExpr M) :
      ConeDag numIn M
  | publicPinBit {M : Nat} (prev : ConeDag numIn M)
      (e : BoolWire M numIn) (target : Bool) :
      ConeDag numIn M

/-! ### Wire Constructors Extracted from `ConeDag` Nodes -/

/-- The committed Boolean wire `w_M` allocated by `inputBit prev inIdx`. -/
def inputBitWire {numIn M : Nat} (inIdx : Nat) : BoolWire (M + 1) numIn :=
  { expr := LinExpr.var (M + 1) M,
    sem := fun env => env inIdx }

/-- The committed `AND` output wire `z = w_M` allocated by `andGate prev e1 e2`. -/
def andOutWire {numIn M : Nat} (e1 e2 : BoolWire M numIn) : BoolWire (M + 1) numIn :=
  { expr := LinExpr.var (M + 1) M,
    sem := fun env => e1.sem env && e2.sem env }

/-- The **0-bit virtual `XOR` wire** `e1 + e2 - 2z` produced for free by `andGate prev e1 e2`! -/
def andVirtualXorWire {numIn M : Nat} (e1 e2 : BoolWire M numIn) : BoolWire (M + 1) numIn :=
  { expr := LinExpr.comb 1
      (LinExpr.comb 1 (e1.expr.weaken 1) 1 (e2.expr.weaken 1) 0)
      (-2) (LinExpr.var (M + 1) M) 0,
    sem := fun env => xor (e1.sem env) (e2.sem env) }

/-- The committed carry wire `cout = w_M` allocated by `fullAdder prev e1 e2 e3`. -/
def fullAdderCarryWire {numIn M : Nat} (e1 e2 e3 : BoolWire M numIn) : BoolWire (M + 1) numIn :=
  { expr := LinExpr.var (M + 1) M,
    sem := fun env =>
      (e1.sem env && e2.sem env) || (e1.sem env && e3.sem env) || (e2.sem env && e3.sem env) }

/-- The **0-bit virtual `XOR3` sum wire** `e1 + e2 + e3 - 2 cout` produced for free by `fullAdder`! -/
def fullAdderVirtualSumWire {numIn M : Nat} (e1 e2 e3 : BoolWire M numIn) : BoolWire (M + 1) numIn :=
  { expr := LinExpr.comb 1
      (LinExpr.comb 1 (LinExpr.comb 1 (e1.expr.weaken 1) 1 (e2.expr.weaken 1) 0)
        1 (e3.expr.weaken 1) 0)
      (-2) (LinExpr.var (M + 1) M) 0,
    sem := fun env => xor (xor (e1.sem env) (e2.sem env)) (e3.sem env) }

/-- Sum of 5 weakened expressions `e1 + e2 + e3 + e4 + e5` in `LinExpr (M + 2)`. -/
def sum5LinExpr {M : Nat} (e1 e2 e3 e4 e5 : LinExpr M) : LinExpr (M + 2) :=
  let s12 := LinExpr.comb 1 (e1.weaken 2) 1 (e2.weaken 2) 0
  let s34 := LinExpr.comb 1 (e3.weaken 2) 1 (e4.weaken 2) 0
  let s1234 := LinExpr.comb 1 s12 1 s34 0
  LinExpr.comb 1 s1234 1 (e5.weaken 2) 0

theorem eval_sum5LinExpr {M : Nat} (e1 e2 e3 e4 e5 : LinExpr M) (w : Vec) :
    (sum5LinExpr e1 e2 e3 e4 e5).eval w =
      e1.eval w + e2.eval w + e3.eval w + e4.eval w + e5.eval w := by
  unfold sum5LinExpr
  simp only [LinExpr.eval_comb, LinExpr.eval_weaken]
  omega

/-- Pure boolean 5-input integer sum `0..5`. -/
def sum5Bool (b1 b2 b3 b4 b5 : Bool) : Nat :=
  (if b1 then 1 else 0) + (if b2 then 1 else 0) + (if b3 then 1 else 0) +
  (if b4 then 1 else 0) + (if b5 then 1 else 0)

/-- Low carry wire `l = w_M` (`bit 1` of 5-input sum) from `skipAdder5`. -/
def skipAdder5LowCarryWire {numIn M : Nat} (e1 e2 e3 e4 e5 : BoolWire M numIn) :
    BoolWire (M + 2) numIn :=
  { expr := LinExpr.var (M + 2) M,
    sem := fun env =>
      ((sum5Bool (e1.sem env) (e2.sem env) (e3.sem env) (e4.sem env) (e5.sem env) / 2) % 2) == 1 }

/-- High carry wire `h = w_{M+1}` (`bit 2` of 5-input sum, proven Boolean with **zero** `boolDefect h` row!)
from `skipAdder5`. -/
def skipAdder5HighCarryWire {numIn M : Nat} (e1 e2 e3 e4 e5 : BoolWire M numIn) :
    BoolWire (M + 2) numIn :=
  { expr := LinExpr.var (M + 2) (M + 1),
    sem := fun env =>
      (sum5Bool (e1.sem env) (e2.sem env) (e3.sem env) (e4.sem env) (e5.sem env) / 4) == 1 }

/-- **0-bit virtual parity wire** `u = s - 2l - 4h` (`bit 0` of 5-input sum) from `skipAdder5`. -/
def skipAdder5VirtualUnitWire {numIn M : Nat} (e1 e2 e3 e4 e5 : BoolWire M numIn) :
    BoolWire (M + 2) numIn :=
  { expr := LinExpr.comb 1
      (LinExpr.comb 1 (sum5LinExpr e1.expr e2.expr e3.expr e4.expr e5.expr)
        (-2) (LinExpr.var (M + 2) M) 0)
      (-4) (LinExpr.var (M + 2) (M + 1)) 0,
    sem := fun env =>
      (sum5Bool (e1.sem env) (e2.sem env) (e3.sem env) (e4.sem env) (e5.sem env) % 2) == 1 }

/-- Sum of 7 weakened expressions `e1 + e2 + e3 + e4 + e5 + e6 + e7` in `LinExpr (M + 2)`. -/
def sum7LinExpr {M : Nat} (e1 e2 e3 e4 e5 e6 e7 : LinExpr M) : LinExpr (M + 2) :=
  let s12 := LinExpr.comb 1 (e1.weaken 2) 1 (e2.weaken 2) 0
  let s34 := LinExpr.comb 1 (e3.weaken 2) 1 (e4.weaken 2) 0
  let s1234 := LinExpr.comb 1 s12 1 s34 0
  let s56 := LinExpr.comb 1 (e5.weaken 2) 1 (e6.weaken 2) 0
  LinExpr.comb 1 (LinExpr.comb 1 s1234 1 s56 0) 1 (e7.weaken 2) 0

theorem eval_sum7LinExpr {M : Nat} (e1 e2 e3 e4 e5 e6 e7 : LinExpr M) (w : Vec) :
    (sum7LinExpr e1 e2 e3 e4 e5 e6 e7).eval w =
      e1.eval w + e2.eval w + e3.eval w + e4.eval w + e5.eval w + e6.eval w + e7.eval w := by
  unfold sum7LinExpr
  simp only [LinExpr.eval_comb, LinExpr.eval_weaken]
  omega

/-- Pure boolean 7-input integer sum `0..7`. -/
def sum7Bool (b1 b2 b3 b4 b5 b6 b7 : Bool) : Nat :=
  (if b1 then 1 else 0) + (if b2 then 1 else 0) + (if b3 then 1 else 0) +
  (if b4 then 1 else 0) + (if b5 then 1 else 0) + (if b6 then 1 else 0) + (if b7 then 1 else 0)

/-- Low carry wire `l = w_M` (`bit 1` of 7-input sum) from `skipAdder7`. -/
def skipAdder7LowCarryWire {numIn M : Nat} (e1 e2 e3 e4 e5 e6 e7 : BoolWire M numIn) :
    BoolWire (M + 2) numIn :=
  { expr := LinExpr.var (M + 2) M,
    sem := fun env =>
      ((sum7Bool (e1.sem env) (e2.sem env) (e3.sem env) (e4.sem env) (e5.sem env) (e6.sem env) (e7.sem env) / 2) % 2) == 1 }

/-- High carry wire `h = w_{M+1}` (`bit 2` of 7-input sum, proven Boolean with **zero** `boolDefect h` row!)
from `skipAdder7`. -/
def skipAdder7HighCarryWire {numIn M : Nat} (e1 e2 e3 e4 e5 e6 e7 : BoolWire M numIn) :
    BoolWire (M + 2) numIn :=
  { expr := LinExpr.var (M + 2) (M + 1),
    sem := fun env =>
      (sum7Bool (e1.sem env) (e2.sem env) (e3.sem env) (e4.sem env) (e5.sem env) (e6.sem env) (e7.sem env) / 4) == 1 }

/-- **0-bit virtual parity wire** `u = s - 2l - 4h` (`bit 0` of 7-input sum) from `skipAdder7`. -/
def skipAdder7VirtualUnitWire {numIn M : Nat} (e1 e2 e3 e4 e5 e6 e7 : BoolWire M numIn) :
    BoolWire (M + 2) numIn :=
  { expr := LinExpr.comb 1
      (LinExpr.comb 1 (sum7LinExpr e1.expr e2.expr e3.expr e4.expr e5.expr e6.expr e7.expr)
        (-2) (LinExpr.var (M + 2) M) 0)
      (-4) (LinExpr.var (M + 2) (M + 1)) 0,
    sem := fun env =>
      (sum7Bool (e1.sem env) (e2.sem env) (e3.sem env) (e4.sem env) (e5.sem env) (e6.sem env) (e7.sem env) % 2) == 1 }

/-! ### Semantic Well-Formedness (`WfDag`), Reference Evaluation (`evalDag`), Prover Witness (`witnessOfDag`), & Compiler (`compileDag`) -/

/-- Executable witness generator `witnessOfDag dag env : Vec` populating the `M` committed bit slots
for boolean input assignment `env : Nat → Bool`. -/
def witnessOfDag {numIn : Nat} : {M : Nat} → ConeDag numIn M → (Nat → Bool) → Vec
  | _, .empty, _ => fun _ => 0
  | _, @ConeDag.inputBit _ M prev inIdx, env =>
      let wPrev := witnessOfDag prev env
      fun i => if i < M then wPrev i else if i = M then boolToInt (env inIdx) else 0
  | _, .virtualNot prev _, env => witnessOfDag prev env
  | _, .virtualAffine prev _, env => witnessOfDag prev env
  | _, @ConeDag.andGate _ M prev e1 e2, env =>
      let wPrev := witnessOfDag prev env
      let z := boolToInt (e1.sem env && e2.sem env)
      fun i => if i < M then wPrev i else if i = M then z else 0
  | _, @ConeDag.fullAdder _ M prev e1 e2 e3, env =>
      let wPrev := witnessOfDag prev env
      let cout := boolToInt ((e1.sem env && e2.sem env) || (e1.sem env && e3.sem env) ||
                             (e2.sem env && e3.sem env))
      fun i => if i < M then wPrev i else if i = M then cout else 0
  | _, @ConeDag.skipAdder5 _ M prev e1 e2 e3 e4 e5, env =>
      let wPrev := witnessOfDag prev env
      let s := sum5Bool (e1.sem env) (e2.sem env) (e3.sem env) (e4.sem env) (e5.sem env)
      let l : Int := ((s / 2) % 2 : Nat)
      let h : Int := (s / 4 : Nat)
      fun i => if i < M then wPrev i else if i = M then l else if i = M + 1 then h else 0
  | _, @ConeDag.skipAdder7 _ M prev e1 e2 e3 e4 e5 e6 e7, env =>
      let wPrev := witnessOfDag prev env
      let s := sum7Bool (e1.sem env) (e2.sem env) (e3.sem env) (e4.sem env) (e5.sem env) (e6.sem env) (e7.sem env)
      let l : Int := ((s / 2) % 2 : Nat)
      let h : Int := (s / 4 : Nat)
      fun i => if i < M then wPrev i else if i = M then l else if i = M + 1 then h else 0
  | _, .publicAssertEq prev _ _, env => witnessOfDag prev env
  | _, .publicPinBit prev _ _, env => witnessOfDag prev env

/-- Full executable boolean reference evaluator `evalDag dag env : Bool` checking every public pin
and equality assertion on the pure functional trace! -/
def evalDag {numIn : Nat} : {M : Nat} → ConeDag numIn M → (Nat → Bool) → Bool
  | _, .empty, _ => true
  | _, .inputBit prev _, env => evalDag prev env
  | _, .virtualNot prev _, env => evalDag prev env
  | _, .virtualAffine prev _, env => evalDag prev env
  | _, .andGate prev _ _, env => evalDag prev env
  | _, .fullAdder prev _ _ _, env => evalDag prev env
  | _, .skipAdder5 prev _ _ _ _ _, env => evalDag prev env
  | _, .skipAdder7 prev _ _ _ _ _ _ _, env => evalDag prev env
  | _, .publicAssertEq prev e1 e2, env =>
      evalDag prev env && decide (e1.eval (witnessOfDag prev env) = e2.eval (witnessOfDag prev env))
  | _, .publicPinBit prev e target, env =>
      evalDag prev env && (e.sem env == target)

/-- Weaken a list of affine cone rows from `M` to `M + k` committed slots. -/
def weakenRows {M : Nat} (k : Nat) (rows : List (LinExpr M)) : List (LinExpr (M + k)) :=
  rows.map (LinExpr.weaken k)

/-- Emit the list of affine positive-cone rows `rows : List (LinExpr M)` for a `ConeDag numIn M`. -/
def compileDagRows {numIn : Nat} : {M : Nat} → ConeDag numIn M → List (LinExpr M)
  | _, .empty => []
  | _, @ConeDag.inputBit _ M prev _ =>
      weakenRows 1 (compileDagRows prev) ++ [LinExpr.var (M + 1) M]
  | _, .virtualNot prev _ =>
      compileDagRows prev
  | _, .virtualAffine prev _ =>
      compileDagRows prev
  | _, .andGate prev e1 e2 =>
      weakenRows 1 (compileDagRows prev) ++
        [(andVirtualXorWire e1 e2).expr]
  | _, .fullAdder prev e1 e2 e3 =>
      weakenRows 1 (compileDagRows prev) ++
        [(fullAdderVirtualSumWire e1 e2 e3).expr]
  | _, @ConeDag.skipAdder5 _ M prev e1 e2 e3 e4 e5 =>
      weakenRows 2 (compileDagRows prev) ++
        [LinExpr.var (M + 2) M, (skipAdder5VirtualUnitWire e1 e2 e3 e4 e5).expr]
  | _, @ConeDag.skipAdder7 _ M prev e1 e2 e3 e4 e5 e6 e7 =>
      weakenRows 2 (compileDagRows prev) ++
        [LinExpr.var (M + 2) M, (skipAdder7VirtualUnitWire e1 e2 e3 e4 e5 e6 e7).expr]
  | _, .publicAssertEq prev e1 e2 =>
      compileDagRows prev ++
        [LinExpr.comb 2 e1 (-2) e2 0, LinExpr.comb (-2) e1 2 e2 0]
  | _, @ConeDag.publicPinBit _ M prev e target =>
      let tExpr := LinExpr.const M (boolToInt target)
      compileDagRows prev ++
        [LinExpr.comb 2 e.expr (-2) tExpr 0, LinExpr.comb (-2) e.expr 2 tExpr 0]

/-- Whole-DAG compiler `compileDag : ConeDag numIn M → CompiledAffineCone` emitting `(M, N, L, c)`
for `V = L w + c`. -/
def compileDag {numIn M : Nat} (dag : ConeDag numIn M) : CompiledAffineCone :=
  { M := M, rows := compileDagRows dag }

/-- Predicate that a `BoolWire M numIn` is semantically coupled to `dag : ConeDag numIn M`:
whenever `w : Vec` agrees with `witnessOfDag dag env` on `[0, M)`, `bw.expr.eval w = boolToInt (bw.sem env)`. -/
def WireSoundFor {numIn M : Nat} (dag : ConeDag numIn M) (bw : BoolWire M numIn) : Prop :=
  ∀ (env : Nat → Bool) (w : Vec),
    (∀ i, i < M → w i = witnessOfDag dag env i) →
    bw.expr.eval w = boolToInt (bw.sem env)

/-- Inductive topological invariant `WfDag dag`: every `BoolWire` fed into `virtualNot`, `andGate`,
`fullAdder`, `skipAdder5`, or `publicPinBit` is a well-scoped upstream Boolean wire of `prev`. -/
def WfDag {numIn : Nat} : {M : Nat} → ConeDag numIn M → Prop
  | _, .empty => True
  | _, .inputBit prev _ => WfDag prev
  | _, .virtualNot prev e => WfDag prev ∧ WireSoundFor prev e
  | _, .virtualAffine prev _ => WfDag prev
  | _, .andGate prev e1 e2 => WfDag prev ∧ WireSoundFor prev e1 ∧ WireSoundFor prev e2
  | _, .fullAdder prev e1 e2 e3 =>
      WfDag prev ∧ WireSoundFor prev e1 ∧ WireSoundFor prev e2 ∧ WireSoundFor prev e3
  | _, .skipAdder5 prev e1 e2 e3 e4 e5 =>
      WfDag prev ∧ WireSoundFor prev e1 ∧ WireSoundFor prev e2 ∧ WireSoundFor prev e3 ∧
      WireSoundFor prev e4 ∧ WireSoundFor prev e5
  | _, .skipAdder7 prev e1 e2 e3 e4 e5 e6 e7 =>
      WfDag prev ∧ WireSoundFor prev e1 ∧ WireSoundFor prev e2 ∧ WireSoundFor prev e3 ∧
      WireSoundFor prev e4 ∧ WireSoundFor prev e5 ∧ WireSoundFor prev e6 ∧ WireSoundFor prev e7
  | _, .publicAssertEq prev _ _ => WfDag prev
  | _, .publicPinBit prev e _ => WfDag prev ∧ WireSoundFor prev e

/-! ### Compositional `WireSoundFor` Lemmas for All Wire Builders -/

private theorem linExpr_eval_congr {M : Nat} (e : LinExpr M) (w1 w2 : Vec)
    (h : ∀ i, i < M → w1 i = w2 i) : e.eval w1 = e.eval w2 := by
  unfold LinExpr.eval ip
  congr 1
  exact sumR_congr_ext M _ _ (fun i hi => by rw [h i hi])

theorem wireSoundFor_const {numIn M : Nat} (dag : ConeDag numIn M) (b : Bool) :
    WireSoundFor dag (BoolWire.const M numIn b) := by
  intro env w _
  unfold BoolWire.const
  dsimp only
  exact LinExpr.eval_const M (boolToInt b) w

theorem wireSoundFor_vnot {numIn M : Nat} {dag : ConeDag numIn M} {bw : BoolWire M numIn}
    (hbw : WireSoundFor dag bw) :
    WireSoundFor dag bw.vnot := by
  intro env w hw
  unfold BoolWire.vnot
  dsimp only
  rw [LinExpr.eval_vnot, hbw env w hw]
  cases bw.sem env <;> rfl

private theorem wireSoundFor_step_weaken1 {numIn M : Nat}
    {prev : ConeDag numIn M} {next : ConeDag numIn (M + 1)} {bw : BoolWire M numIn}
    (hprev_agree : ∀ env i, i < M → witnessOfDag next env i = witnessOfDag prev env i)
    (hbw : WireSoundFor prev bw) :
    WireSoundFor next (bw.weaken 1) := by
  intro env w hw
  unfold BoolWire.weaken
  dsimp only
  rw [LinExpr.eval_weaken]
  apply hbw env w
  intro i hi
  rw [hw i (by omega), hprev_agree env i hi]

private theorem wireSoundFor_step_weaken2 {numIn M : Nat}
    {prev : ConeDag numIn M} {next : ConeDag numIn (M + 2)} {bw : BoolWire M numIn}
    (hprev_agree : ∀ env i, i < M → witnessOfDag next env i = witnessOfDag prev env i)
    (hbw : WireSoundFor prev bw) :
    WireSoundFor next (bw.weaken 2) := by
  intro env w hw
  unfold BoolWire.weaken
  dsimp only
  rw [LinExpr.eval_weaken]
  apply hbw env w
  intro i hi
  rw [hw i (by omega), hprev_agree env i hi]

theorem wireSoundFor_weaken_inputBit {numIn M : Nat} (prev : ConeDag numIn M) (inIdx : Nat)
    {bw : BoolWire M numIn} (hbw : WireSoundFor prev bw) :
    WireSoundFor (.inputBit prev inIdx) (bw.weaken 1) :=
  wireSoundFor_step_weaken1 (fun _ _ hi => by simp [witnessOfDag, hi]) hbw

theorem wireSoundFor_weaken_andGate {numIn M : Nat} (prev : ConeDag numIn M)
    (e1 e2 : BoolWire M numIn) {bw : BoolWire M numIn} (hbw : WireSoundFor prev bw) :
    WireSoundFor (.andGate prev e1 e2) (bw.weaken 1) :=
  wireSoundFor_step_weaken1 (fun _ _ hi => by simp [witnessOfDag, hi]) hbw

theorem wireSoundFor_weaken_fullAdder {numIn M : Nat} (prev : ConeDag numIn M)
    (e1 e2 e3 : BoolWire M numIn) {bw : BoolWire M numIn} (hbw : WireSoundFor prev bw) :
    WireSoundFor (.fullAdder prev e1 e2 e3) (bw.weaken 1) :=
  wireSoundFor_step_weaken1 (fun _ _ hi => by simp [witnessOfDag, hi]) hbw

theorem wireSoundFor_weaken_skipAdder5 {numIn M : Nat} (prev : ConeDag numIn M)
    (e1 e2 e3 e4 e5 : BoolWire M numIn) {bw : BoolWire M numIn} (hbw : WireSoundFor prev bw) :
    WireSoundFor (.skipAdder5 prev e1 e2 e3 e4 e5) (bw.weaken 2) :=
  wireSoundFor_step_weaken2 (fun _ _ hi => by simp [witnessOfDag, hi]) hbw

theorem wireSoundFor_weaken_skipAdder7 {numIn M : Nat} (prev : ConeDag numIn M)
    (e1 e2 e3 e4 e5 e6 e7 : BoolWire M numIn) {bw : BoolWire M numIn} (hbw : WireSoundFor prev bw) :
    WireSoundFor (.skipAdder7 prev e1 e2 e3 e4 e5 e6 e7) (bw.weaken 2) :=
  wireSoundFor_step_weaken2 (fun _ _ hi => by simp [witnessOfDag, hi]) hbw

theorem wireSoundFor_preserve_virtualNot {numIn M : Nat} (prev : ConeDag numIn M)
    (e : BoolWire M numIn) {bw : BoolWire M numIn} (hbw : WireSoundFor prev bw) :
    WireSoundFor (.virtualNot prev e) bw := hbw

theorem wireSoundFor_preserve_virtualAffine {numIn M : Nat} (prev : ConeDag numIn M)
    (e : LinExpr M) {bw : BoolWire M numIn} (hbw : WireSoundFor prev bw) :
    WireSoundFor (.virtualAffine prev e) bw := hbw

theorem wireSoundFor_preserve_publicAssertEq {numIn M : Nat} (prev : ConeDag numIn M)
    (e1 e2 : LinExpr M) {bw : BoolWire M numIn} (hbw : WireSoundFor prev bw) :
    WireSoundFor (.publicAssertEq prev e1 e2) bw := hbw

theorem wireSoundFor_preserve_publicPinBit {numIn M : Nat} (prev : ConeDag numIn M)
    (e : BoolWire M numIn) (t : Bool) {bw : BoolWire M numIn} (hbw : WireSoundFor prev bw) :
    WireSoundFor (.publicPinBit prev e t) bw := hbw

theorem wireSoundFor_inputBitWire {numIn M : Nat} (prev : ConeDag numIn M) (inIdx : Nat) :
    WireSoundFor (.inputBit prev inIdx) (inputBitWire inIdx) := by
  intro env w hw
  unfold inputBitWire
  dsimp only
  rw [LinExpr.eval_var (M + 1) M (by omega), hw M (by omega)]
  simp [witnessOfDag]

theorem wireSoundFor_andOutWire {numIn M : Nat} (prev : ConeDag numIn M)
    (e1 e2 : BoolWire M numIn) :
    WireSoundFor (.andGate prev e1 e2) (andOutWire e1 e2) := by
  intro env w hw
  unfold andOutWire
  dsimp only
  rw [LinExpr.eval_var (M + 1) M (by omega), hw M (by omega)]
  simp [witnessOfDag]

theorem wireSoundFor_andVirtualXorWire {numIn M : Nat} (prev : ConeDag numIn M)
    (e1 e2 : BoolWire M numIn) (h1 : WireSoundFor prev e1) (h2 : WireSoundFor prev e2) :
    WireSoundFor (.andGate prev e1 e2) (andVirtualXorWire e1 e2) := by
  intro env w hw
  have hwPrev : ∀ i, i < M → w i = witnessOfDag prev env i := by
    intro i hi
    rw [hw i (by omega)]
    simp [witnessOfDag, hi]
  unfold andVirtualXorWire
  dsimp only
  simp only [LinExpr.eval_comb, LinExpr.eval_weaken, LinExpr.eval_var (M + 1) M (by omega)]
  rw [h1 env w hwPrev, h2 env w hwPrev, hw M (by omega)]
  have hm : witnessOfDag (.andGate prev e1 e2) env M = boolToInt (e1.sem env && e2.sem env) := by
    simp [witnessOfDag]
  rw [hm]
  cases e1.sem env <;> cases e2.sem env <;> decide

theorem wireSoundFor_fullAdderCarryWire {numIn M : Nat} (prev : ConeDag numIn M)
    (e1 e2 e3 : BoolWire M numIn) :
    WireSoundFor (.fullAdder prev e1 e2 e3) (fullAdderCarryWire e1 e2 e3) := by
  intro env w hw
  unfold fullAdderCarryWire
  dsimp only
  rw [LinExpr.eval_var (M + 1) M (by omega), hw M (by omega)]
  simp [witnessOfDag]

theorem wireSoundFor_fullAdderVirtualSumWire {numIn M : Nat} (prev : ConeDag numIn M)
    (e1 e2 e3 : BoolWire M numIn)
    (h1 : WireSoundFor prev e1) (h2 : WireSoundFor prev e2) (h3 : WireSoundFor prev e3) :
    WireSoundFor (.fullAdder prev e1 e2 e3) (fullAdderVirtualSumWire e1 e2 e3) := by
  intro env w hw
  have hwPrev : ∀ i, i < M → w i = witnessOfDag prev env i := by
    intro i hi
    rw [hw i (by omega)]
    simp [witnessOfDag, hi]
  unfold fullAdderVirtualSumWire
  dsimp only
  simp only [LinExpr.eval_comb, LinExpr.eval_weaken, LinExpr.eval_var (M + 1) M (by omega)]
  rw [h1 env w hwPrev, h2 env w hwPrev, h3 env w hwPrev, hw M (by omega)]
  have hm : witnessOfDag (.fullAdder prev e1 e2 e3) env M =
      boolToInt ((e1.sem env && e2.sem env) || (e1.sem env && e3.sem env) ||
                 (e2.sem env && e3.sem env)) := by
    simp [witnessOfDag]
  rw [hm]
  cases e1.sem env <;> cases e2.sem env <;> cases e3.sem env <;> decide

theorem wireSoundFor_skipAdder5LowCarryWire {numIn M : Nat} (prev : ConeDag numIn M)
    (e1 e2 e3 e4 e5 : BoolWire M numIn) :
    WireSoundFor (.skipAdder5 prev e1 e2 e3 e4 e5) (skipAdder5LowCarryWire e1 e2 e3 e4 e5) := by
  intro env w hw
  unfold skipAdder5LowCarryWire
  dsimp only
  rw [LinExpr.eval_var (M + 2) M (by omega), hw M (by omega)]
  have hm : witnessOfDag (.skipAdder5 prev e1 e2 e3 e4 e5) env M =
      (((sum5Bool (e1.sem env) (e2.sem env) (e3.sem env) (e4.sem env) (e5.sem env) / 2) % 2 : Nat) : Int) := by
    simp [witnessOfDag]
  rw [hm]
  cases e1.sem env <;> cases e2.sem env <;> cases e3.sem env <;>
    cases e4.sem env <;> cases e5.sem env <;> decide

theorem wireSoundFor_skipAdder5HighCarryWire {numIn M : Nat} (prev : ConeDag numIn M)
    (e1 e2 e3 e4 e5 : BoolWire M numIn) :
    WireSoundFor (.skipAdder5 prev e1 e2 e3 e4 e5) (skipAdder5HighCarryWire e1 e2 e3 e4 e5) := by
  intro env w hw
  unfold skipAdder5HighCarryWire
  dsimp only
  rw [LinExpr.eval_var (M + 2) (M + 1) (by omega), hw (M + 1) (by omega)]
  have hm : witnessOfDag (.skipAdder5 prev e1 e2 e3 e4 e5) env (M + 1) =
      ((sum5Bool (e1.sem env) (e2.sem env) (e3.sem env) (e4.sem env) (e5.sem env) / 4 : Nat) : Int) := by
    have h1 : ¬ (M + 1 < M) := by omega
    simp [witnessOfDag, h1]
  rw [hm]
  cases e1.sem env <;> cases e2.sem env <;> cases e3.sem env <;>
    cases e4.sem env <;> cases e5.sem env <;> decide

theorem wireSoundFor_skipAdder5VirtualUnitWire {numIn M : Nat} (prev : ConeDag numIn M)
    (e1 e2 e3 e4 e5 : BoolWire M numIn)
    (h1 : WireSoundFor prev e1) (h2 : WireSoundFor prev e2) (h3 : WireSoundFor prev e3)
    (h4 : WireSoundFor prev e4) (h5 : WireSoundFor prev e5) :
    WireSoundFor (.skipAdder5 prev e1 e2 e3 e4 e5) (skipAdder5VirtualUnitWire e1 e2 e3 e4 e5) := by
  intro env w hw
  have hwPrev : ∀ i, i < M → w i = witnessOfDag prev env i := by
    intro i hi
    rw [hw i (by omega)]
    simp [witnessOfDag, hi]
  unfold skipAdder5VirtualUnitWire
  dsimp only
  simp only [LinExpr.eval_comb, eval_sum5LinExpr,
    LinExpr.eval_var (M + 2) M (by omega), LinExpr.eval_var (M + 2) (M + 1) (by omega)]
  rw [h1 env w hwPrev, h2 env w hwPrev, h3 env w hwPrev, h4 env w hwPrev, h5 env w hwPrev,
      hw M (by omega), hw (M + 1) (by omega)]
  have hm0 : witnessOfDag (.skipAdder5 prev e1 e2 e3 e4 e5) env M =
      (((sum5Bool (e1.sem env) (e2.sem env) (e3.sem env) (e4.sem env) (e5.sem env) / 2) % 2 : Nat) : Int) := by
    simp [witnessOfDag]
  have hm1 : witnessOfDag (.skipAdder5 prev e1 e2 e3 e4 e5) env (M + 1) =
      ((sum5Bool (e1.sem env) (e2.sem env) (e3.sem env) (e4.sem env) (e5.sem env) / 4 : Nat) : Int) := by
    have hlt : ¬ (M + 1 < M) := by omega
    simp [witnessOfDag, hlt]
  rw [hm0, hm1]
  cases e1.sem env <;> cases e2.sem env <;> cases e3.sem env <;>
    cases e4.sem env <;> cases e5.sem env <;> decide

theorem wireSoundFor_skipAdder7LowCarryWire {numIn M : Nat} (prev : ConeDag numIn M)
    (e1 e2 e3 e4 e5 e6 e7 : BoolWire M numIn) :
    WireSoundFor (.skipAdder7 prev e1 e2 e3 e4 e5 e6 e7) (skipAdder7LowCarryWire e1 e2 e3 e4 e5 e6 e7) := by
  intro env w hw
  unfold skipAdder7LowCarryWire
  dsimp only
  rw [LinExpr.eval_var (M + 2) M (by omega), hw M (by omega)]
  have hm : witnessOfDag (.skipAdder7 prev e1 e2 e3 e4 e5 e6 e7) env M =
      (((sum7Bool (e1.sem env) (e2.sem env) (e3.sem env) (e4.sem env) (e5.sem env) (e6.sem env) (e7.sem env) / 2) % 2 : Nat) : Int) := by
    simp [witnessOfDag]
  rw [hm]
  cases e1.sem env <;> cases e2.sem env <;> cases e3.sem env <;>
    cases e4.sem env <;> cases e5.sem env <;> cases e6.sem env <;> cases e7.sem env <;> decide

theorem wireSoundFor_skipAdder7HighCarryWire {numIn M : Nat} (prev : ConeDag numIn M)
    (e1 e2 e3 e4 e5 e6 e7 : BoolWire M numIn) :
    WireSoundFor (.skipAdder7 prev e1 e2 e3 e4 e5 e6 e7) (skipAdder7HighCarryWire e1 e2 e3 e4 e5 e6 e7) := by
  intro env w hw
  unfold skipAdder7HighCarryWire
  dsimp only
  rw [LinExpr.eval_var (M + 2) (M + 1) (by omega), hw (M + 1) (by omega)]
  have hm : witnessOfDag (.skipAdder7 prev e1 e2 e3 e4 e5 e6 e7) env (M + 1) =
      ((sum7Bool (e1.sem env) (e2.sem env) (e3.sem env) (e4.sem env) (e5.sem env) (e6.sem env) (e7.sem env) / 4 : Nat) : Int) := by
    have h1 : ¬ (M + 1 < M) := by omega
    simp [witnessOfDag, h1]
  rw [hm]
  cases e1.sem env <;> cases e2.sem env <;> cases e3.sem env <;>
    cases e4.sem env <;> cases e5.sem env <;> cases e6.sem env <;> cases e7.sem env <;> decide

theorem wireSoundFor_skipAdder7VirtualUnitWire {numIn M : Nat} (prev : ConeDag numIn M)
    (e1 e2 e3 e4 e5 e6 e7 : BoolWire M numIn)
    (h1 : WireSoundFor prev e1) (h2 : WireSoundFor prev e2) (h3 : WireSoundFor prev e3)
    (h4 : WireSoundFor prev e4) (h5 : WireSoundFor prev e5)
    (h6 : WireSoundFor prev e6) (h7 : WireSoundFor prev e7) :
    WireSoundFor (.skipAdder7 prev e1 e2 e3 e4 e5 e6 e7) (skipAdder7VirtualUnitWire e1 e2 e3 e4 e5 e6 e7) := by
  intro env w hw
  have hwPrev : ∀ i, i < M → w i = witnessOfDag prev env i := by
    intro i hi
    rw [hw i (by omega)]
    simp [witnessOfDag, hi]
  unfold skipAdder7VirtualUnitWire
  dsimp only
  simp only [LinExpr.eval_comb, eval_sum7LinExpr,
    LinExpr.eval_var (M + 2) M (by omega), LinExpr.eval_var (M + 2) (M + 1) (by omega)]
  rw [h1 env w hwPrev, h2 env w hwPrev, h3 env w hwPrev, h4 env w hwPrev, h5 env w hwPrev, h6 env w hwPrev, h7 env w hwPrev,
      hw M (by omega), hw (M + 1) (by omega)]
  have hm0 : witnessOfDag (.skipAdder7 prev e1 e2 e3 e4 e5 e6 e7) env M =
      (((sum7Bool (e1.sem env) (e2.sem env) (e3.sem env) (e4.sem env) (e5.sem env) (e6.sem env) (e7.sem env) / 2) % 2 : Nat) : Int) := by
    simp [witnessOfDag]
  have hm1 : witnessOfDag (.skipAdder7 prev e1 e2 e3 e4 e5 e6 e7) env (M + 1) =
      ((sum7Bool (e1.sem env) (e2.sem env) (e3.sem env) (e4.sem env) (e5.sem env) (e6.sem env) (e7.sem env) / 4 : Nat) : Int) := by
    have hlt : ¬ (M + 1 < M) := by omega
    simp [witnessOfDag, hlt]
  rw [hm0, hm1]
  cases e1.sem env <;> cases e2.sem env <;> cases e3.sem env <;>
    cases e4.sem env <;> cases e5.sem env <;> cases e6.sem env <;> cases e7.sem env <;> decide

/-! ### Row-List Helper Lemmas for `compileDagRows` -/

/-- All rows in `rows : List (LinExpr M)` evaluate into `{0, 1}` on `w : Vec`. -/
def AllRowsBoolean {M : Nat} (rows : List (LinExpr M)) (w : Vec) : Prop :=
  ∀ row ∈ rows, row.eval w = 0 ∨ row.eval w = 1

private theorem allRowsBoolean_append {M : Nat} (r1 r2 : List (LinExpr M)) (w : Vec) :
    AllRowsBoolean (r1 ++ r2) w ↔ (AllRowsBoolean r1 w ∧ AllRowsBoolean r2 w) := by
  unfold AllRowsBoolean
  constructor
  · intro h
    exact ⟨fun row hr => h row (List.mem_append_left r2 hr),
           fun row hr => h row (List.mem_append_right r1 hr)⟩
  · rintro ⟨h1, h2⟩ row hr
    rcases List.mem_append.mp hr with hl | hr'
    · exact h1 row hl
    · exact h2 row hr'

private theorem allRowsBoolean_weaken {M : Nat} (k : Nat) (rows : List (LinExpr M)) (w : Vec) :
    AllRowsBoolean (weakenRows k rows) w ↔ AllRowsBoolean rows w := by
  unfold AllRowsBoolean weakenRows
  constructor
  · intro h row hr
    have hm : row.weaken k ∈ rows.map (LinExpr.weaken k) := List.mem_map_of_mem hr
    have hev := h (row.weaken k) hm
    rw [LinExpr.eval_weaken] at hev
    exact hev
  · intro h row' hr'
    obtain ⟨row, hr, rfl⟩ := List.mem_map.mp hr'
    rw [LinExpr.eval_weaken]
    exact h row hr

private theorem getD_mem_of_lt {α : Type} (xs : List α) (d : α) (r : Nat) (hr : r < xs.length) :
    xs.getD r d ∈ xs := by
  induction xs generalizing r with
  | nil => simp at hr
  | cons x xs ih =>
    cases r with
    | zero =>
      simp [List.getD]
    | succ r =>
      have hr' : r < xs.length := by simp at hr; omega
      have hget : (x :: xs).getD (r + 1) d = xs.getD r d := by rfl
      rw [hget]
      exact List.Mem.tail x (ih r hr')

private theorem mem_iff_exists_getD {α : Type} (xs : List α) (d : α) (y : α) :
    y ∈ xs ↔ ∃ r, r < xs.length ∧ xs.getD r d = y := by
  induction xs with
  | nil =>
    simp
  | cons x xs ih =>
    constructor
    · intro hm
      cases hm with
      | head =>
        exact ⟨0, by simp, rfl⟩
      | tail _ hmem =>
        obtain ⟨r, hr, hget⟩ := ih.mp hmem
        exact ⟨r + 1, by simp; omega, hget⟩
    · rintro ⟨r, hr, rfl⟩
      exact getD_mem_of_lt (x :: xs) d r hr

/-- Exact bridge between list-membership `AllRowsBoolean` and indexed `affineWire` over `r < cc.N`! -/
theorem allRowsBoolean_iff_affineWire_bits (cc : CompiledAffineCone) (w : Vec) :
    AllRowsBoolean cc.rows w ↔
      (∀ r, r < cc.N →
        affineWire cc.M cc.L cc.c w r = 0 ∨ affineWire cc.M cc.L cc.c w r = 1) := by
  unfold AllRowsBoolean CompiledAffineCone.N
  constructor
  · intro hall r hr
    rw [cc.affineWire_eq_rowAt_eval]
    unfold CompiledAffineCone.rowAt
    exact hall _ (getD_mem_of_lt cc.rows (LinExpr.const cc.M 0) r hr)
  · intro hidx row hmem
    obtain ⟨r, hr, hget⟩ := (mem_iff_exists_getD cc.rows (LinExpr.const cc.M 0) row).mp hmem
    have hb := hidx r hr
    rw [cc.affineWire_eq_rowAt_eval] at hb
    unfold CompiledAffineCone.rowAt at hb
    rw [hget] at hb
    exact hb

/-! ### Section 1 Main Theorems: `compileDag_complete`, `compileDag_sound_over_Z`, `compileDag_sat_iff`, & Negative Tooth -/

/-- Every slot `< M` produced by `witnessOfDag dag env` is strictly Boolean (`0` or `1`). -/
theorem witnessOfDag_bits {numIn : Nat} :
    ∀ {M : Nat} (dag : ConeDag numIn M) (env : Nat → Bool) (i : Nat),
      i < M → (witnessOfDag dag env i = 0 ∨ witnessOfDag dag env i = 1)
  | _, .empty, _, _, hi => by omega
  | _, @ConeDag.inputBit _ M prev inIdx, env, i, hi => by
    unfold witnessOfDag
    by_cases hlt : i < M
    · simp [hlt, witnessOfDag_bits prev env i hlt]
    · have heq : i = M := by omega
      subst heq
      simp [boolToInt_bit]
  | _, .virtualNot prev _, env, i, hi => witnessOfDag_bits prev env i hi
  | _, .virtualAffine prev _, env, i, hi => witnessOfDag_bits prev env i hi
  | _, @ConeDag.andGate _ M prev e1 e2, env, i, hi => by
    unfold witnessOfDag
    by_cases hlt : i < M
    · simp [hlt, witnessOfDag_bits prev env i hlt]
    · have heq : i = M := by omega
      subst heq
      simp [boolToInt_bit]
  | _, @ConeDag.fullAdder _ M prev e1 e2 e3, env, i, hi => by
    unfold witnessOfDag
    by_cases hlt : i < M
    · simp [hlt, witnessOfDag_bits prev env i hlt]
    · have heq : i = M := by omega
      subst heq
      simp [boolToInt_bit]
  | _, @ConeDag.skipAdder5 _ M prev e1 e2 e3 e4 e5, env, i, hi => by
    unfold witnessOfDag
    by_cases hlt : i < M
    · simp [hlt, witnessOfDag_bits prev env i hlt]
    · by_cases heq0 : i = M
      · subst heq0
        simp only [Nat.lt_irrefl, ↓reduceIte]
        cases e1.sem env <;> cases e2.sem env <;> cases e3.sem env <;>
          cases e4.sem env <;> cases e5.sem env <;> decide
      · have heq1 : i = M + 1 := by omega
        subst heq1
        have h1 : ¬ (M + 1 < M) := by omega
        have h2 : ¬ (M + 1 = M) := by omega
        simp only [h1, h2, ↓reduceIte]
        cases e1.sem env <;> cases e2.sem env <;> cases e3.sem env <;>
          cases e4.sem env <;> cases e5.sem env <;> decide
  | _, @ConeDag.skipAdder7 _ M prev e1 e2 e3 e4 e5 e6 e7, env, i, hi => by
    unfold witnessOfDag
    by_cases hlt : i < M
    · simp [hlt, witnessOfDag_bits prev env i hlt]
    · by_cases heq0 : i = M
      · subst heq0
        simp only [Nat.lt_irrefl, ↓reduceIte]
        cases e1.sem env <;> cases e2.sem env <;> cases e3.sem env <;>
          cases e4.sem env <;> cases e5.sem env <;> cases e6.sem env <;> cases e7.sem env <;> decide
      · have heq1 : i = M + 1 := by omega
        subst heq1
        have h1 : ¬ (M + 1 < M) := by omega
        have h2 : ¬ (M + 1 = M) := by omega
        simp only [h1, h2, ↓reduceIte]
        cases e1.sem env <;> cases e2.sem env <;> cases e3.sem env <;>
          cases e4.sem env <;> cases e5.sem env <;> cases e6.sem env <;> cases e7.sem env <;> decide
  | _, .publicAssertEq prev _ _, env, i, hi => witnessOfDag_bits prev env i hi
  | _, .publicPinBit prev _ _, env, i, hi => witnessOfDag_bits prev env i hi

/-- **Whole-DAG Compiler Completeness (`compileDag_complete`)**:
For every well-formed `dag : ConeDag numIn M` and boolean input assignment `env : Nat → Bool`
satisfying `evalDag dag env = true`, `w := witnessOfDag dag env` has every committed slot `w i ∈ {0, 1}`
(`i < M`) AND every emitted affine cone row `(L w + c)_r ∈ {0, 1}` (`r < (compileDag dag).N`)! -/
theorem compileDag_complete {numIn M : Nat} (dag : ConeDag numIn M) (hWf : WfDag dag)
    (env : Nat → Bool) (hEval : evalDag dag env = true) :
    let cc := compileDag dag
    let w := witnessOfDag dag env
    (∀ i, i < cc.M → w i = 0 ∨ w i = 1) ∧
    (∀ r, r < cc.N →
      affineWire cc.M cc.L cc.c w r = 0 ∨ affineWire cc.M cc.L cc.c w r = 1) := by
  dsimp only
  refine ⟨fun i hi => witnessOfDag_bits dag env i hi, ?_⟩
  rw [← allRowsBoolean_iff_affineWire_bits]
  change AllRowsBoolean (compileDagRows dag) (witnessOfDag dag env)
  induction dag with
  | empty =>
    intro row hr; simp [compileDagRows] at hr
  | @inputBit M prev inIdx ih =>
    simp only [compileDagRows, allRowsBoolean_append, allRowsBoolean_weaken]
    have hprev_rows : AllRowsBoolean (compileDagRows prev) (witnessOfDag (.inputBit prev inIdx) env) := by
      intro row hr
      have heq := linExpr_eval_congr row (witnessOfDag (.inputBit prev inIdx) env)
        (witnessOfDag prev env) (fun i hi => by simp [witnessOfDag, hi])
      rw [heq]
      exact ih hWf hEval row hr
    refine ⟨hprev_rows, ?_⟩
    intro row hr
    simp only [List.mem_singleton] at hr
    subst hr
    rw [LinExpr.eval_var (M + 1) M (by omega)]
    simp [witnessOfDag, boolToInt_bit]
  | virtualNot prev e ih =>
    exact ih hWf.1 hEval
  | virtualAffine prev e ih =>
    exact ih hWf hEval
  | @andGate M prev e1 e2 ih =>
    obtain ⟨hWfPrev, h1, h2⟩ := hWf
    simp only [compileDagRows, allRowsBoolean_append, allRowsBoolean_weaken]
    have hprev_rows : AllRowsBoolean (compileDagRows prev) (witnessOfDag (.andGate prev e1 e2) env) := by
      intro row hr
      have heq := linExpr_eval_congr row (witnessOfDag (.andGate prev e1 e2) env)
        (witnessOfDag prev env) (fun i hi => by simp [witnessOfDag, hi])
      rw [heq]
      exact ih hWfPrev hEval row hr
    refine ⟨hprev_rows, ?_⟩
    intro row hr
    simp only [List.mem_singleton] at hr
    subst hr
    have hxor := wireSoundFor_andVirtualXorWire prev e1 e2 h1 h2 env
      (witnessOfDag (.andGate prev e1 e2) env) (fun _ _ => rfl)
    rw [hxor]
    exact boolToInt_bit _
  | @fullAdder M prev e1 e2 e3 ih =>
    obtain ⟨hWfPrev, h1, h2, h3⟩ := hWf
    simp only [compileDagRows, allRowsBoolean_append, allRowsBoolean_weaken]
    have hprev_rows : AllRowsBoolean (compileDagRows prev) (witnessOfDag (.fullAdder prev e1 e2 e3) env) := by
      intro row hr
      have heq := linExpr_eval_congr row (witnessOfDag (.fullAdder prev e1 e2 e3) env)
        (witnessOfDag prev env) (fun i hi => by simp [witnessOfDag, hi])
      rw [heq]
      exact ih hWfPrev hEval row hr
    refine ⟨hprev_rows, ?_⟩
    intro row hr
    simp only [List.mem_singleton] at hr
    subst hr
    have hsum := wireSoundFor_fullAdderVirtualSumWire prev e1 e2 e3 h1 h2 h3 env
      (witnessOfDag (.fullAdder prev e1 e2 e3) env) (fun _ _ => rfl)
    rw [hsum]
    exact boolToInt_bit _
  | @skipAdder5 M prev e1 e2 e3 e4 e5 ih =>
    obtain ⟨hWfPrev, h1, h2, h3, h4, h5⟩ := hWf
    simp only [compileDagRows, allRowsBoolean_append, allRowsBoolean_weaken]
    have hprev_rows : AllRowsBoolean (compileDagRows prev)
        (witnessOfDag (.skipAdder5 prev e1 e2 e3 e4 e5) env) := by
      intro row hr
      have heq := linExpr_eval_congr row (witnessOfDag (.skipAdder5 prev e1 e2 e3 e4 e5) env)
        (witnessOfDag prev env) (fun i hi => by simp [witnessOfDag, hi])
      rw [heq]
      exact ih hWfPrev hEval row hr
    refine ⟨hprev_rows, ?_⟩
    intro row hr
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hr
    rcases hr with rfl | rfl
    · have hl := wireSoundFor_skipAdder5LowCarryWire prev e1 e2 e3 e4 e5 env
        (witnessOfDag (.skipAdder5 prev e1 e2 e3 e4 e5) env) (fun _ _ => rfl)
      unfold skipAdder5LowCarryWire at hl
      dsimp only at hl
      rw [hl]
      exact boolToInt_bit _
    · have hu := wireSoundFor_skipAdder5VirtualUnitWire prev e1 e2 e3 e4 e5 h1 h2 h3 h4 h5 env
        (witnessOfDag (.skipAdder5 prev e1 e2 e3 e4 e5) env) (fun _ _ => rfl)
      rw [hu]
      exact boolToInt_bit _
  | @skipAdder7 M prev e1 e2 e3 e4 e5 e6 e7 ih =>
    obtain ⟨hWfPrev, h1, h2, h3, h4, h5, h6, h7⟩ := hWf
    simp only [compileDagRows, allRowsBoolean_append, allRowsBoolean_weaken]
    have hprev_rows : AllRowsBoolean (compileDagRows prev)
        (witnessOfDag (.skipAdder7 prev e1 e2 e3 e4 e5 e6 e7) env) := by
      intro row hr
      have heq := linExpr_eval_congr row (witnessOfDag (.skipAdder7 prev e1 e2 e3 e4 e5 e6 e7) env)
        (witnessOfDag prev env) (fun i hi => by simp [witnessOfDag, hi])
      rw [heq]
      exact ih hWfPrev hEval row hr
    refine ⟨hprev_rows, ?_⟩
    intro row hr
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hr
    rcases hr with rfl | rfl
    · have hl := wireSoundFor_skipAdder7LowCarryWire prev e1 e2 e3 e4 e5 e6 e7 env
        (witnessOfDag (.skipAdder7 prev e1 e2 e3 e4 e5 e6 e7) env) (fun _ _ => rfl)
      unfold skipAdder7LowCarryWire at hl
      dsimp only at hl
      rw [hl]
      exact boolToInt_bit _
    · have hu := wireSoundFor_skipAdder7VirtualUnitWire prev e1 e2 e3 e4 e5 e6 e7 h1 h2 h3 h4 h5 h6 h7 env
        (witnessOfDag (.skipAdder7 prev e1 e2 e3 e4 e5 e6 e7) env) (fun _ _ => rfl)
      rw [hu]
      exact boolToInt_bit _
  | publicAssertEq prev e1 e2 ih =>
    simp only [evalDag, Bool.and_eq_true, decide_eq_true_eq] at hEval
    simp only [compileDagRows, allRowsBoolean_append]
    change AllRowsBoolean (compileDagRows prev) (witnessOfDag prev env) ∧
      AllRowsBoolean [LinExpr.comb 2 e1 (-2) e2 0, LinExpr.comb (-2) e1 2 e2 0] (witnessOfDag prev env)
    refine ⟨ih hWf hEval.1, ?_⟩
    intro row hr
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hr
    rcases hr with rfl | rfl <;>
    · simp only [LinExpr.eval_comb]
      rw [hEval.2]
      omega
  | publicPinBit prev e target ih =>
    simp only [evalDag, Bool.and_eq_true, beq_iff_eq] at hEval
    simp only [compileDagRows, allRowsBoolean_append]
    refine ⟨ih hWf.1 hEval.1, ?_⟩
    have he := hWf.2 env (witnessOfDag prev env) (fun _ _ => rfl)
    rw [hEval.2] at he
    intro row hr
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hr
    rcases hr with rfl | rfl <;>
    · simp only [LinExpr.eval_comb, LinExpr.eval_const]
      change _ * e.expr.eval (witnessOfDag prev env) + _ + 0 = 0 ∨
             _ * e.expr.eval (witnessOfDag prev env) + _ + 0 = 1
      rw [he]
      omega

/-- Extract boolean input environment `envOfInputSlots dag w : Nat → Bool` from the `inputBit`
slots of an integer vector `w : Vec` (defaulting unreferenced input indices to `false`). -/
def envOfInputSlots {numIn : Nat} : {M : Nat} → ConeDag numIn M → Vec → (Nat → Bool)
  | _, .empty, _ => fun _ => false
  | _, @ConeDag.inputBit _ M prev inIdx, w =>
      let envPrev := envOfInputSlots prev w
      fun k => if k = inIdx then (w M == 1) else envPrev k
  | _, .virtualNot prev _, w => envOfInputSlots prev w
  | _, .virtualAffine prev _, w => envOfInputSlots prev w
  | _, .andGate prev _ _, w => envOfInputSlots prev w
  | _, .fullAdder prev _ _ _, w => envOfInputSlots prev w
  | _, .skipAdder5 prev _ _ _ _ _, w => envOfInputSlots prev w
  | _, .skipAdder7 prev _ _ _ _ _ _ _, w => envOfInputSlots prev w
  | _, .publicAssertEq prev _ _, w => envOfInputSlots prev w
  | _, .publicPinBit prev _ _, w => envOfInputSlots prev w

/-- Predicate that input index `inIdx` has NOT been allocated yet in `dag`. -/
def FreshInputs {numIn : Nat} : {M : Nat} → ConeDag numIn M → (Nat → Bool)
  | _, .empty => fun _ => true
  | _, .inputBit prev inIdx =>
      let f := FreshInputs prev
      fun k => if k = inIdx then false else f k
  | _, .virtualNot prev _ => FreshInputs prev
  | _, .virtualAffine prev _ => FreshInputs prev
  | _, .andGate prev _ _ => FreshInputs prev
  | _, .fullAdder prev _ _ _ => FreshInputs prev
  | _, .skipAdder5 prev _ _ _ _ _ => FreshInputs prev
  | _, .skipAdder7 prev _ _ _ _ _ _ _ => FreshInputs prev
  | _, .publicAssertEq prev _ _ => FreshInputs prev
  | _, .publicPinBit prev _ _ => FreshInputs prev

/-- Distinct-input SSA predicate: each `inputBit` allocates a fresh primary input index `inIdx`
(fanout reuses the allocated `inputBitWire`). -/
def DistinctInputs {numIn : Nat} : {M : Nat} → ConeDag numIn M → Prop
  | _, .empty => True
  | _, .inputBit prev inIdx => DistinctInputs prev ∧ FreshInputs prev inIdx = true
  | _, .virtualNot prev _ => DistinctInputs prev
  | _, .virtualAffine prev _ => DistinctInputs prev
  | _, .andGate prev _ _ => DistinctInputs prev
  | _, .fullAdder prev _ _ _ => DistinctInputs prev
  | _, .skipAdder5 prev _ _ _ _ _ => DistinctInputs prev
  | _, .skipAdder7 prev _ _ _ _ _ _ _ => DistinctInputs prev
  | _, .publicAssertEq prev _ _ => DistinctInputs prev
  | _, .publicPinBit prev _ _ => DistinctInputs prev

private theorem boolToInt_inj {b1 b2 : Bool} (h : boolToInt b1 = boolToInt b2) : b1 = b2 := by
  cases b1 <;> cases b2 <;> simp [boolToInt] at h <;> rfl

/-- Under `WfDag dag`, any two boolean environments agreeing on all allocated input indices
(`FreshInputs dag k = false`) produce identical `witnessOfDag` slots AND identical `evalDag`! -/
private theorem witness_eval_congr_fresh {numIn : Nat} :
    ∀ {M : Nat} (dag : ConeDag numIn M), WfDag dag → ∀ (env1 env2 : Nat → Bool),
      (∀ k, FreshInputs dag k = false → env1 k = env2 k) →
      (∀ i, i < M → witnessOfDag dag env1 i = witnessOfDag dag env2 i) ∧
      (evalDag dag env1 = evalDag dag env2)
  | _, .empty, _, _, _, _ => ⟨fun _ hi => by omega, rfl⟩
  | _, @ConeDag.inputBit _ M prev inIdx, hWf, env1, env2, hagree => by
    have hprev := witness_eval_congr_fresh prev hWf env1 env2 (fun k hk => by
      apply hagree k
      unfold FreshInputs
      by_cases hki : k = inIdx
      · simp [hki]
      · simp [hki, hk])
    have hin : env1 inIdx = env2 inIdx := hagree inIdx (by simp [FreshInputs])
    refine ⟨?_, hprev.2⟩
    intro i hi
    unfold witnessOfDag
    by_cases hlt : i < M
    · simp [hlt, hprev.1 i hlt]
    · have heq : i = M := by omega
      subst heq
      simp [hin]
  | _, .virtualNot prev _, hWf, env1, env2, hagree =>
    witness_eval_congr_fresh prev hWf.1 env1 env2 hagree
  | _, .virtualAffine prev _, hWf, env1, env2, hagree =>
    witness_eval_congr_fresh prev hWf env1 env2 hagree
  | _, @ConeDag.andGate _ M prev e1 e2, hWf, env1, env2, hagree => by
    obtain ⟨hWfPrev, h1, h2⟩ := hWf
    have hprev := witness_eval_congr_fresh prev hWfPrev env1 env2 hagree
    have he1 : e1.sem env1 = e1.sem env2 := by
      apply boolToInt_inj
      rw [← h1 env1 (witnessOfDag prev env1) (fun _ _ => rfl),
          ← h1 env2 (witnessOfDag prev env1) hprev.1]
    have he2 : e2.sem env1 = e2.sem env2 := by
      apply boolToInt_inj
      rw [← h2 env1 (witnessOfDag prev env1) (fun _ _ => rfl),
          ← h2 env2 (witnessOfDag prev env1) hprev.1]
    refine ⟨?_, hprev.2⟩
    intro i hi
    unfold witnessOfDag
    by_cases hlt : i < M
    · simp [hlt, hprev.1 i hlt]
    · have heq : i = M := by omega
      subst heq
      simp [he1, he2]
  | _, @ConeDag.fullAdder _ M prev e1 e2 e3, hWf, env1, env2, hagree => by
    obtain ⟨hWfPrev, h1, h2, h3⟩ := hWf
    have hprev := witness_eval_congr_fresh prev hWfPrev env1 env2 hagree
    have he1 : e1.sem env1 = e1.sem env2 :=
      boolToInt_inj (by rw [← h1 env1 (witnessOfDag prev env1) (fun _ _ => rfl),
                            ← h1 env2 (witnessOfDag prev env1) hprev.1])
    have he2 : e2.sem env1 = e2.sem env2 :=
      boolToInt_inj (by rw [← h2 env1 (witnessOfDag prev env1) (fun _ _ => rfl),
                            ← h2 env2 (witnessOfDag prev env1) hprev.1])
    have he3 : e3.sem env1 = e3.sem env2 :=
      boolToInt_inj (by rw [← h3 env1 (witnessOfDag prev env1) (fun _ _ => rfl),
                            ← h3 env2 (witnessOfDag prev env1) hprev.1])
    refine ⟨?_, hprev.2⟩
    intro i hi
    unfold witnessOfDag
    by_cases hlt : i < M
    · simp [hlt, hprev.1 i hlt]
    · have heq : i = M := by omega
      subst heq
      simp [he1, he2, he3]
  | _, @ConeDag.skipAdder5 _ M prev e1 e2 e3 e4 e5, hWf, env1, env2, hagree => by
    obtain ⟨hWfPrev, h1, h2, h3, h4, h5⟩ := hWf
    have hprev := witness_eval_congr_fresh prev hWfPrev env1 env2 hagree
    have he1 : e1.sem env1 = e1.sem env2 :=
      boolToInt_inj (by rw [← h1 env1 (witnessOfDag prev env1) (fun _ _ => rfl),
                            ← h1 env2 (witnessOfDag prev env1) hprev.1])
    have he2 : e2.sem env1 = e2.sem env2 :=
      boolToInt_inj (by rw [← h2 env1 (witnessOfDag prev env1) (fun _ _ => rfl),
                            ← h2 env2 (witnessOfDag prev env1) hprev.1])
    have he3 : e3.sem env1 = e3.sem env2 :=
      boolToInt_inj (by rw [← h3 env1 (witnessOfDag prev env1) (fun _ _ => rfl),
                            ← h3 env2 (witnessOfDag prev env1) hprev.1])
    have he4 : e4.sem env1 = e4.sem env2 :=
      boolToInt_inj (by rw [← h4 env1 (witnessOfDag prev env1) (fun _ _ => rfl),
                            ← h4 env2 (witnessOfDag prev env1) hprev.1])
    have he5 : e5.sem env1 = e5.sem env2 :=
      boolToInt_inj (by rw [← h5 env1 (witnessOfDag prev env1) (fun _ _ => rfl),
                            ← h5 env2 (witnessOfDag prev env1) hprev.1])
    refine ⟨?_, hprev.2⟩
    intro i hi
    unfold witnessOfDag
    by_cases hlt : i < M
    · simp [hlt, hprev.1 i hlt]
    · by_cases heq0 : i = M
      · subst heq0; simp [he1, he2, he3, he4, he5]
      · have heq1 : i = M + 1 := by omega
        subst heq1
        have hlt1 : ¬ (M + 1 < M) := by omega
        simp [hlt1, he1, he2, he3, he4, he5]
  | _, @ConeDag.skipAdder7 _ M prev e1 e2 e3 e4 e5 e6 e7, hWf, env1, env2, hagree => by
    obtain ⟨hWfPrev, h1, h2, h3, h4, h5, h6, h7⟩ := hWf
    have hprev := witness_eval_congr_fresh prev hWfPrev env1 env2 hagree
    have he1 : e1.sem env1 = e1.sem env2 :=
      boolToInt_inj (by rw [← h1 env1 (witnessOfDag prev env1) (fun _ _ => rfl),
                            ← h1 env2 (witnessOfDag prev env1) hprev.1])
    have he2 : e2.sem env1 = e2.sem env2 :=
      boolToInt_inj (by rw [← h2 env1 (witnessOfDag prev env1) (fun _ _ => rfl),
                            ← h2 env2 (witnessOfDag prev env1) hprev.1])
    have he3 : e3.sem env1 = e3.sem env2 :=
      boolToInt_inj (by rw [← h3 env1 (witnessOfDag prev env1) (fun _ _ => rfl),
                            ← h3 env2 (witnessOfDag prev env1) hprev.1])
    have he4 : e4.sem env1 = e4.sem env2 :=
      boolToInt_inj (by rw [← h4 env1 (witnessOfDag prev env1) (fun _ _ => rfl),
                            ← h4 env2 (witnessOfDag prev env1) hprev.1])
    have he5 : e5.sem env1 = e5.sem env2 :=
      boolToInt_inj (by rw [← h5 env1 (witnessOfDag prev env1) (fun _ _ => rfl),
                            ← h5 env2 (witnessOfDag prev env1) hprev.1])
    have he6 : e6.sem env1 = e6.sem env2 :=
      boolToInt_inj (by rw [← h6 env1 (witnessOfDag prev env1) (fun _ _ => rfl),
                            ← h6 env2 (witnessOfDag prev env1) hprev.1])
    have he7 : e7.sem env1 = e7.sem env2 :=
      boolToInt_inj (by rw [← h7 env1 (witnessOfDag prev env1) (fun _ _ => rfl),
                            ← h7 env2 (witnessOfDag prev env1) hprev.1])
    refine ⟨?_, hprev.2⟩
    intro i hi
    unfold witnessOfDag
    by_cases hlt : i < M
    · simp [hlt, hprev.1 i hlt]
    · by_cases heq0 : i = M
      · subst heq0; simp [he1, he2, he3, he4, he5, he6, he7]
      · have heq1 : i = M + 1 := by omega
        subst heq1
        have hlt1 : ¬ (M + 1 < M) := by omega
        simp [hlt1, he1, he2, he3, he4, he5, he6, he7]
  | _, .publicAssertEq prev e1 e2, hWf, env1, env2, hagree => by
    have hprev := witness_eval_congr_fresh prev hWf env1 env2 hagree
    refine ⟨hprev.1, ?_⟩
    unfold evalDag
    rw [hprev.2, linExpr_eval_congr e1 _ _ hprev.1, linExpr_eval_congr e2 _ _ hprev.1]
  | _, .publicPinBit prev e target, hWf, env1, env2, hagree => by
    have hprev := witness_eval_congr_fresh prev hWf.1 env1 env2 hagree
    have he : e.sem env1 = e.sem env2 :=
      boolToInt_inj (by rw [← hWf.2 env1 (witnessOfDag prev env1) (fun _ _ => rfl),
                            ← hWf.2 env2 (witnessOfDag prev env1) hprev.1])
    refine ⟨hprev.1, ?_⟩
    unfold evalDag
    rw [hprev.2, he]

/-- **Whole-DAG Compiler Soundness over `ℤ` (`compileDag_sound_over_Z`)**:
For **any arbitrary integer vector** `w : Vec` (`ℤ^M`, including arbitrary negative or multi-digit
cheating integers!), if every emitted affine cone row `(L w + c)_r` of `cc := compileDag dag` lies
in `{0, 1}`, then:
1. Every committed witness slot `w i` (`i < M`) is strictly in `{0, 1}`,
2. Every slot `w i` (`i < M`) equals `witnessOfDag dag (envOfInputSlots dag w) i`,
3. `evalDag dag (envOfInputSlots dag w) = true`, and
4. Every well-formed `BoolWire` `bw` of `dag` evaluates on `w` identically to `boolToInt (bw.sem env)`! -/
theorem compileDag_sound_over_Z {numIn M : Nat} (dag : ConeDag numIn M)
    (hWf : WfDag dag) (hDist : DistinctInputs dag) (w : Vec)
    (hRows : ∀ r, r < (compileDag dag).N →
      affineWire (compileDag dag).M (compileDag dag).L (compileDag dag).c w r = 0 ∨
      affineWire (compileDag dag).M (compileDag dag).L (compileDag dag).c w r = 1) :
    let env := envOfInputSlots dag w
    (∀ i, i < M → (w i = 0 ∨ w i = 1)) ∧
    (∀ i, i < M → w i = witnessOfDag dag env i) ∧
    evalDag dag env = true ∧
    (∀ bw : BoolWire M numIn, WireSoundFor dag bw → bw.expr.eval w = boolToInt (bw.sem env)) := by
  dsimp only
  have hAll : AllRowsBoolean (compileDagRows dag) w :=
    (allRowsBoolean_iff_affineWire_bits (compileDag dag) w).mpr hRows
  clear hRows
  suffices hCore :
      let env := envOfInputSlots dag w
      (∀ i, i < M → w i = witnessOfDag dag env i) ∧
      evalDag dag env = true by
    refine ⟨?_, hCore.1, hCore.2, ?_⟩
    · intro i hi
      rw [hCore.1 i hi]
      exact witnessOfDag_bits dag (envOfInputSlots dag w) i hi
    · intro bw hbw
      exact hbw (envOfInputSlots dag w) w hCore.1
  induction dag with
  | empty =>
    exact ⟨fun _ hi => by omega, rfl⟩
  | @inputBit M prev inIdx ih =>
    simp only [compileDagRows, allRowsBoolean_append, allRowsBoolean_weaken] at hAll
    obtain ⟨hDistPrev, hFreshIn⟩ := hDist
    have hPrevCore := ih hWf hDistPrev hAll.1
    have hwM_bit : w M = 0 ∨ w M = 1 := by
      have hm := hAll.2 (LinExpr.var (M + 1) M) (by simp)
      rw [LinExpr.eval_var (M + 1) M (by omega)] at hm
      exact hm
    -- Updating `envPrev` at fresh `inIdx` does NOT change `witnessOfDag prev` or `evalDag prev`!
    let envPrev := envOfInputSlots prev w
    let envNew := envOfInputSlots (.inputBit prev inIdx) w
    have hCongr := witness_eval_congr_fresh prev hWf envPrev envNew (fun k hk => by
      unfold envNew envOfInputSlots
      dsimp only
      by_cases hki : k = inIdx
      · subst hki; rw [hFreshIn] at hk; cases hk
      · simp [hki]; rfl)
    refine ⟨?_, ?_⟩
    · intro i hi
      unfold witnessOfDag
      by_cases hlt : i < M
      · simp only [hlt, ↓reduceIte]
        rw [hPrevCore.1 i hlt, hCongr.1 i hlt]
      · have heq : i = M := by omega
        subst heq
        simp only [Nat.lt_irrefl, ↓reduceIte, envOfInputSlots]
        rcases hwM_bit with h0 | h1
        · rw [h0]; decide
        · rw [h1]; decide
    · unfold evalDag
      change evalDag prev envNew = true
      rw [← hCongr.2]
      exact hPrevCore.2
  | virtualNot prev e ih =>
    exact ih hWf.1 hDist hAll
  | virtualAffine prev e ih =>
    exact ih hWf hDist hAll
  | @andGate M prev e1 e2 ih =>
    obtain ⟨hWfPrev, h1, h2⟩ := hWf
    simp only [compileDagRows, allRowsBoolean_append, allRowsBoolean_weaken] at hAll
    have hPrevCore := ih hWfPrev hDist hAll.1
    let env := envOfInputSlots prev w
    have henv_eq : envOfInputSlots (.andGate prev e1 e2) w = env := rfl
    have hx_val : e1.expr.eval w = boolToInt (e1.sem env) := h1 env w hPrevCore.1
    have hy_val : e2.expr.eval w = boolToInt (e2.sem env) := h2 env w hPrevCore.1
    have hx_bit : e1.expr.eval w = 0 ∨ e1.expr.eval w = 1 := by rw [hx_val]; exact boolToInt_bit _
    have hy_bit : e2.expr.eval w = 0 ∨ e2.expr.eval w = 1 := by rw [hy_val]; exact boolToInt_bit _
    have hrow := hAll.2 (andVirtualXorWire e1 e2).expr (by simp)
    unfold andVirtualXorWire at hrow
    dsimp only at hrow
    simp only [LinExpr.eval_comb, LinExpr.eval_weaken, LinExpr.eval_var (M + 1) M (by omega)] at hrow
    have hrow_simp : e1.expr.eval w + e2.expr.eval w - 2 * w M = 0 ∨
        e1.expr.eval w + e2.expr.eval w - 2 * w M = 1 := by omega
    have hbd0 : boolDefect (e1.expr.eval w + e2.expr.eval w - 2 * w M) = 0 :=
      (boolDefect_eq_zero_iff _).mpr hrow_simp
    have hand := (topological_and_one_row_iff (e1.expr.eval w) (e2.expr.eval w) (w M)
      hx_bit hy_bit).mp hbd0
    refine ⟨?_, hPrevCore.2⟩
    intro i hi
    unfold witnessOfDag
    rw [henv_eq]
    by_cases hlt : i < M
    · simp only [hlt, ↓reduceIte]
      exact hPrevCore.1 i hlt
    · have heq : i = M := by omega
      subst heq
      simp only [Nat.lt_irrefl, ↓reduceIte]
      rw [hand.1, hx_val, hy_val]
      cases e1.sem env <;> cases e2.sem env <;> decide
  | @fullAdder M prev e1 e2 e3 ih =>
    obtain ⟨hWfPrev, h1, h2, h3⟩ := hWf
    simp only [compileDagRows, allRowsBoolean_append, allRowsBoolean_weaken] at hAll
    have hPrevCore := ih hWfPrev hDist hAll.1
    let env := envOfInputSlots prev w
    have henv_eq : envOfInputSlots (.fullAdder prev e1 e2 e3) w = env := rfl
    have hx_val : e1.expr.eval w = boolToInt (e1.sem env) := h1 env w hPrevCore.1
    have hy_val : e2.expr.eval w = boolToInt (e2.sem env) := h2 env w hPrevCore.1
    have hz_val : e3.expr.eval w = boolToInt (e3.sem env) := h3 env w hPrevCore.1
    have hx_bit : e1.expr.eval w = 0 ∨ e1.expr.eval w = 1 := by rw [hx_val]; exact boolToInt_bit _
    have hy_bit : e2.expr.eval w = 0 ∨ e2.expr.eval w = 1 := by rw [hy_val]; exact boolToInt_bit _
    have hz_bit : e3.expr.eval w = 0 ∨ e3.expr.eval w = 1 := by rw [hz_val]; exact boolToInt_bit _
    have hrow := hAll.2 (fullAdderVirtualSumWire e1 e2 e3).expr (by simp)
    unfold fullAdderVirtualSumWire at hrow
    dsimp only at hrow
    simp only [LinExpr.eval_comb, LinExpr.eval_weaken, LinExpr.eval_var (M + 1) M (by omega)] at hrow
    have hrow_simp : e1.expr.eval w + e2.expr.eval w + e3.expr.eval w - 2 * w M = 0 ∨
        e1.expr.eval w + e2.expr.eval w + e3.expr.eval w - 2 * w M = 1 := by omega
    have hbd0 : boolDefect (e1.expr.eval w + e2.expr.eval w + e3.expr.eval w - 2 * w M) = 0 :=
      (boolDefect_eq_zero_iff _).mpr hrow_simp
    have hfa := (topological_full_adder_one_row_iff (e1.expr.eval w) (e2.expr.eval w)
      (e3.expr.eval w) (w M) hx_bit hy_bit hz_bit).mp hbd0
    refine ⟨?_, hPrevCore.2⟩
    intro i hi
    unfold witnessOfDag
    rw [henv_eq]
    by_cases hlt : i < M
    · simp only [hlt, ↓reduceIte]
      exact hPrevCore.1 i hlt
    · have heq : i = M := by omega
      subst heq
      simp only [Nat.lt_irrefl, ↓reduceIte]
      rw [hfa.1, hx_val, hy_val, hz_val]
      unfold majInt
      cases e1.sem env <;> cases e2.sem env <;> cases e3.sem env <;> decide
  | @skipAdder5 M prev e1 e2 e3 e4 e5 ih =>
    obtain ⟨hWfPrev, h1, h2, h3, h4, h5⟩ := hWf
    simp only [compileDagRows, allRowsBoolean_append, allRowsBoolean_weaken] at hAll
    have hPrevCore := ih hWfPrev hDist hAll.1
    let env := envOfInputSlots prev w
    have henv_eq : envOfInputSlots (.skipAdder5 prev e1 e2 e3 e4 e5) w = env := rfl
    have hv1 : e1.expr.eval w = boolToInt (e1.sem env) := h1 env w hPrevCore.1
    have hv2 : e2.expr.eval w = boolToInt (e2.sem env) := h2 env w hPrevCore.1
    have hv3 : e3.expr.eval w = boolToInt (e3.sem env) := h3 env w hPrevCore.1
    have hv4 : e4.expr.eval w = boolToInt (e4.sem env) := h4 env w hPrevCore.1
    have hv5 : e5.expr.eval w = boolToInt (e5.sem env) := h5 env w hPrevCore.1
    let s := e1.expr.eval w + e2.expr.eval w + e3.expr.eval w + e4.expr.eval w + e5.expr.eval w
    have hs_eq : s = (sum5Bool (e1.sem env) (e2.sem env) (e3.sem env) (e4.sem env) (e5.sem env) : Int) := by
      dsimp only [s]
      rw [hv1, hv2, hv3, hv4, hv5]
      cases e1.sem env <;> cases e2.sem env <;> cases e3.sem env <;>
        cases e4.sem env <;> cases e5.sem env <;> decide
    have hs_bnd : 0 ≤ s ∧ s ≤ 7 := by
      rw [hs_eq]
      cases e1.sem env <;> cases e2.sem env <;> cases e3.sem env <;>
        cases e4.sem env <;> cases e5.sem env <;> decide
    have hl_row := hAll.2 (LinExpr.var (M + 2) M) (by simp)
    rw [LinExpr.eval_var (M + 2) M (by omega)] at hl_row
    have hu_row := hAll.2 (skipAdder5VirtualUnitWire e1 e2 e3 e4 e5).expr (by simp)
    unfold skipAdder5VirtualUnitWire at hu_row
    dsimp only at hu_row
    simp only [LinExpr.eval_comb, eval_sum5LinExpr,
      LinExpr.eval_var (M + 2) M (by omega), LinExpr.eval_var (M + 2) (M + 1) (by omega)] at hu_row
    have hu_simp : s - 2 * w M - 4 * w (M + 1) = 0 ∨ s - 2 * w M - 4 * w (M + 1) = 1 := by
      dsimp only [s]; omega
    have hsum_bd : boolDefect (s - 2 * w M - 4 * w (M + 1)) + boolDefect (w M) = 0 := by
      have b1 := (boolDefect_eq_zero_iff _).mpr hu_simp
      have b2 := (boolDefect_eq_zero_iff _).mpr hl_row
      omega
    have hskip := (five_input_skip_adder_two_row_iff s (w M) (w (M + 1)) hs_bnd).mp hsum_bd
    refine ⟨?_, hPrevCore.2⟩
    intro i hi
    unfold witnessOfDag
    rw [henv_eq]
    by_cases hlt : i < M
    · simp only [hlt, ↓reduceIte]
      exact hPrevCore.1 i hlt
    · by_cases heq0 : i = M
      · subst heq0
        simp only [Nat.lt_irrefl, ↓reduceIte]
        rw [hskip.2.2.2.2.2.1, hs_eq]
        cases e1.sem env <;> cases e2.sem env <;> cases e3.sem env <;>
          cases e4.sem env <;> cases e5.sem env <;> decide
      · have heq1 : i = M + 1 := by omega
        subst heq1
        have hlt1 : ¬ (M + 1 < M) := by omega
        have hne1 : ¬ (M + 1 = M) := by omega
        simp only [hlt1, hne1, ↓reduceIte]
        rw [hskip.2.2.2.2.2.2, hs_eq]
        cases e1.sem env <;> cases e2.sem env <;> cases e3.sem env <;>
          cases e4.sem env <;> cases e5.sem env <;> decide
  | @skipAdder7 M prev e1 e2 e3 e4 e5 e6 e7 ih =>
    obtain ⟨hWfPrev, h1, h2, h3, h4, h5, h6, h7⟩ := hWf
    simp only [compileDagRows, allRowsBoolean_append, allRowsBoolean_weaken] at hAll
    have hPrevCore := ih hWfPrev hDist hAll.1
    let env := envOfInputSlots prev w
    have henv_eq : envOfInputSlots (.skipAdder7 prev e1 e2 e3 e4 e5 e6 e7) w = env := rfl
    have hv1 : e1.expr.eval w = boolToInt (e1.sem env) := h1 env w hPrevCore.1
    have hv2 : e2.expr.eval w = boolToInt (e2.sem env) := h2 env w hPrevCore.1
    have hv3 : e3.expr.eval w = boolToInt (e3.sem env) := h3 env w hPrevCore.1
    have hv4 : e4.expr.eval w = boolToInt (e4.sem env) := h4 env w hPrevCore.1
    have hv5 : e5.expr.eval w = boolToInt (e5.sem env) := h5 env w hPrevCore.1
    have hv6 : e6.expr.eval w = boolToInt (e6.sem env) := h6 env w hPrevCore.1
    have hv7 : e7.expr.eval w = boolToInt (e7.sem env) := h7 env w hPrevCore.1
    let s := e1.expr.eval w + e2.expr.eval w + e3.expr.eval w + e4.expr.eval w + e5.expr.eval w + e6.expr.eval w + e7.expr.eval w
    have hs_eq : s = (sum7Bool (e1.sem env) (e2.sem env) (e3.sem env) (e4.sem env) (e5.sem env) (e6.sem env) (e7.sem env) : Int) := by
      dsimp only [s]
      rw [hv1, hv2, hv3, hv4, hv5, hv6, hv7]
      cases e1.sem env <;> cases e2.sem env <;> cases e3.sem env <;>
        cases e4.sem env <;> cases e5.sem env <;> cases e6.sem env <;> cases e7.sem env <;> decide
    have hs_bnd : 0 ≤ s ∧ s ≤ 7 := by
      rw [hs_eq]
      cases e1.sem env <;> cases e2.sem env <;> cases e3.sem env <;>
        cases e4.sem env <;> cases e5.sem env <;> cases e6.sem env <;> cases e7.sem env <;> decide
    have hl_row := hAll.2 (LinExpr.var (M + 2) M) (by simp)
    rw [LinExpr.eval_var (M + 2) M (by omega)] at hl_row
    have hu_row := hAll.2 (skipAdder7VirtualUnitWire e1 e2 e3 e4 e5 e6 e7).expr (by simp)
    unfold skipAdder7VirtualUnitWire at hu_row
    dsimp only at hu_row
    simp only [LinExpr.eval_comb, eval_sum7LinExpr,
      LinExpr.eval_var (M + 2) M (by omega), LinExpr.eval_var (M + 2) (M + 1) (by omega)] at hu_row
    have hu_simp : s - 2 * w M - 4 * w (M + 1) = 0 ∨ s - 2 * w M - 4 * w (M + 1) = 1 := by
      dsimp only [s]; omega
    have hsum_bd : boolDefect (s - 2 * w M - 4 * w (M + 1)) + boolDefect (w M) = 0 := by
      have b1 := (boolDefect_eq_zero_iff _).mpr hu_simp
      have b2 := (boolDefect_eq_zero_iff _).mpr hl_row
      omega
    have hskip := (five_input_skip_adder_two_row_iff s (w M) (w (M + 1)) hs_bnd).mp hsum_bd
    refine ⟨?_, hPrevCore.2⟩
    intro i hi
    unfold witnessOfDag
    rw [henv_eq]
    by_cases hlt : i < M
    · simp only [hlt, ↓reduceIte]
      exact hPrevCore.1 i hlt
    · by_cases heq0 : i = M
      · subst heq0
        simp only [Nat.lt_irrefl, ↓reduceIte]
        rw [hskip.2.2.2.2.2.1, hs_eq]
        cases e1.sem env <;> cases e2.sem env <;> cases e3.sem env <;>
          cases e4.sem env <;> cases e5.sem env <;> cases e6.sem env <;> cases e7.sem env <;> decide
      · have heq1 : i = M + 1 := by omega
        subst heq1
        have hlt1 : ¬ (M + 1 < M) := by omega
        have hne1 : ¬ (M + 1 = M) := by omega
        simp only [hlt1, hne1, ↓reduceIte]
        rw [hskip.2.2.2.2.2.2, hs_eq]
        cases e1.sem env <;> cases e2.sem env <;> cases e3.sem env <;>
          cases e4.sem env <;> cases e5.sem env <;> cases e6.sem env <;> cases e7.sem env <;> decide
  | publicAssertEq prev e1 e2 ih =>
    simp only [compileDagRows, allRowsBoolean_append] at hAll
    have hPrevCore := ih hWf hDist hAll.1
    have henv_eq : envOfInputSlots (.publicAssertEq prev e1 e2) w = envOfInputSlots prev w := rfl
    have hr1 := hAll.2 (LinExpr.comb 2 e1 (-2) e2 0) (by simp)
    have hr2 := hAll.2 (LinExpr.comb (-2) e1 2 e2 0) (by simp)
    simp only [LinExpr.eval_comb] at hr1 hr2
    have hd1 : 2 * (e1.eval w - e2.eval w) = 0 ∨ 2 * (e1.eval w - e2.eval w) = 1 := by omega
    have hd2 : -2 * (e1.eval w - e2.eval w) = 0 ∨ -2 * (e1.eval w - e2.eval w) = 1 := by omega
    have heq_w : e1.eval w = e2.eval w := by
      have hz := (two_row_zero_pin_iff (e1.eval w - e2.eval w)).mp ⟨hd1, hd2⟩
      omega
    refine ⟨hPrevCore.1, ?_⟩
    unfold evalDag
    rw [henv_eq]
    simp only [Bool.and_eq_true, decide_eq_true_eq]
    refine ⟨hPrevCore.2, ?_⟩
    rw [← linExpr_eval_congr e1 w _ hPrevCore.1, ← linExpr_eval_congr e2 w _ hPrevCore.1]
    exact heq_w
  | @publicPinBit M prev e target ih =>
    simp only [compileDagRows, allRowsBoolean_append] at hAll
    have hPrevCore := ih hWf.1 hDist hAll.1
    let tExpr := LinExpr.const M (boolToInt target)
    have hr1 := hAll.2 (LinExpr.comb 2 e.expr (-2) tExpr 0) (by simp [tExpr])
    have hr2 := hAll.2 (LinExpr.comb (-2) e.expr 2 tExpr 0) (by simp [tExpr])
    simp only [LinExpr.eval_comb, tExpr, LinExpr.eval_const] at hr1 hr2
    have hd1 : 2 * (e.expr.eval w - boolToInt target) = 0 ∨
               2 * (e.expr.eval w - boolToInt target) = 1 := by omega
    have hd2 : -2 * (e.expr.eval w - boolToInt target) = 0 ∨
               -2 * (e.expr.eval w - boolToInt target) = 1 := by omega
    have heq_t : e.expr.eval w = boolToInt target := by
      have hz := (two_row_zero_pin_iff (e.expr.eval w - boolToInt target)).mp ⟨hd1, hd2⟩
      omega
    have he_sem : e.expr.eval w = boolToInt (e.sem (envOfInputSlots prev w)) :=
      hWf.2 (envOfInputSlots prev w) w hPrevCore.1
    have htarget : e.sem (envOfInputSlots prev w) = target :=
      boolToInt_inj (by rw [← he_sem, heq_t])
    refine ⟨hPrevCore.1, ?_⟩
    unfold evalDag
    simp only [Bool.and_eq_true, beq_iff_eq]
    exact ⟨hPrevCore.2, htarget⟩

/-- **Exact Bidirectional Whole-DAG Satisfaction Equivalence (`compileDag_sat_iff`)**:
Over **all** integer vectors `w ∈ ℤ^M`, the compiled affine positive-cone system `V = L w + c ∈ {0, 1}^N`
is satisfiable **if and only if** the boolean circuit `evalDag dag env = true` is satisfiable! -/
theorem compileDag_sat_iff {numIn M : Nat} (dag : ConeDag numIn M)
    (hWf : WfDag dag) (hDist : DistinctInputs dag) :
    (∃ w : Vec, ∀ r, r < (compileDag dag).N →
      affineWire (compileDag dag).M (compileDag dag).L (compileDag dag).c w r = 0 ∨
      affineWire (compileDag dag).M (compileDag dag).L (compileDag dag).c w r = 1) ↔
    (∃ env : Nat → Bool, evalDag dag env = true) := by
  constructor
  · rintro ⟨w, hw⟩
    exact ⟨envOfInputSlots dag w, (compileDag_sound_over_Z dag hWf hDist w hw).2.2.1⟩
  · rintro ⟨env, henv⟩
    exact ⟨witnessOfDag dag env, (compileDag_complete dag hWf env henv).2⟩

/-- **Negative Compiler Tooth (`tooth_unconstrained_and_inputs_unsound`)**:
Violating the topological `WfDag` invariant by applying the 1-row `AND` parity rule
`x + y - 2z ∈ {0, 1}` to *unconstrained* integer inputs admits non-Boolean solutions over `ℤ`:
`(x, y, z) = (2, 0, 1)` satisfies `boolDefect (x + y - 2 * z) = 0` (`x + y - 2 * z = 0 ∈ {0, 1}`)
while `x = 2 ∉ {0, 1}` and `z = 1 ≠ x * y = 0`! -/
theorem tooth_unconstrained_and_inputs_unsound :
    ∃ x y z : Int,
      boolDefect (x + y - 2 * z) = 0 ∧
      ¬ (x = 0 ∨ x = 1) ∧
      z ≠ x * y := by
  refine ⟨2, 0, 1, ?_, ?_, ?_⟩ <;> decide

/-! ## 2. Finite-Counting Projection Tail Bounds & Closed-World Soundness -/

/-- Rademacher sign alphabet `{-1, 1}`. -/
def signAlphabet : List Int := [-1, 1]

/-- Binary projection alphabet `{0, 1}` (whose bit-toggle shift is `±1 · z_{i*}` rather than
`±2 · z_{i*}`, defeating centered half-integer `2 · (-(q - 1)/2) ≡ 1 (mod q)` wraparound!). -/
def bitAlphabet : List Int := [0, 1]

private theorem sumR_le_const (M : Nat) (f : Nat → Int) (C : Int)
    (h : ∀ i, i < M → f i ≤ C) :
    sumR M f ≤ (M : Int) * C := by
  induction M with
  | zero => simp [sumR]
  | succ m ih =>
    simp only [sumR]
    have h1 := ih (fun i hi => h i (by omega))
    have h2 := h m (by omega)
    have hcast : ((m + 1 : Nat) : Int) * C = (m : Int) * C + C := by
      rw [Int.natCast_add]
      have h1_int : ((1 : Nat) : Int) = 1 := rfl
      rw [h1_int, Int.add_mul, Int.one_mul]
    omega

/-- **Exact `ℓ_2 → ℓ_∞` Pigeonhole Lemma (`exists_coord_abs_ge_of_sq_ge`)**:
If `1 ≤ M`, `0 ≤ T`, and `sq M z ≥ M * T^2`, then there exists at least one coordinate `iStar < M`
with `|z_{i*}| ≥ T` (`T ≤ z iStar ∨ z iStar ≤ -T`, equivalently `z iStar * z iStar ≥ T * T`)! -/
theorem exists_coord_abs_ge_of_sq_ge (M : Nat) (T : Int) (z : Vec)
    (hM : 1 ≤ M) (hT : 0 ≤ T) (hSq : (M : Int) * (T * T) ≤ sq M z) :
    ∃ iStar, iStar < M ∧ (T ≤ z iStar ∨ z iStar ≤ -T) := by
  by_cases hex : ∃ iStar, iStar < M ∧ (T ≤ z iStar ∨ z iStar ≤ -T)
  · exact hex
  · -- Otherwise every coordinate `i < M` satisfies `-T < z i < T`, so `|z i| ≤ T - 1` (if `T > 0`)!
    by_cases hT0 : T = 0
    · subst hT0
      refine ⟨0, by omega, ?_⟩
      omega
    · have hTpos : 0 < T := by omega
      have hcoord : ∀ i, i < M → z i * z i ≤ (T - 1) * (T - 1) := by
        intro i hi
        have hnot : ¬ (T ≤ z i ∨ z i ≤ -T) := fun h => hex ⟨i, hi, h⟩
        have hbnd : -(T - 1) ≤ z i ∧ z i ≤ T - 1 := by omega
        have p1 : 0 ≤ ((T - 1) - z i) * ((T - 1) + z i) := Int.mul_nonneg (by omega) (by omega)
        have p2 : ((T - 1) - z i) * ((T - 1) + z i) = (T - 1) * (T - 1) - z i * z i := by
          rw [Int.sub_mul, Int.mul_add, Int.mul_add, Int.mul_comm (z i) (T - 1)]
          omega
        omega
      have hsum := sumR_le_const M (fun i => z i * z i) ((T - 1) * (T - 1)) hcoord
      have hstrict : (T - 1) * (T - 1) < T * T := by
        rw [Int.sub_mul, Int.mul_sub, Int.mul_one, Int.one_mul]
        omega
      have hMpos : (0 : Int) < (M : Int) := by omega
      have hmul_lt : (M : Int) * ((T - 1) * (T - 1)) < (M : Int) * (T * T) :=
        Int.mul_lt_mul_of_pos_left hstrict hMpos
      unfold sq at hSq
      omega

/-- Reflection involution on `{-1, 1}^M` negating coordinate `iStar`. -/
def flipSignAt (iStar : Nat) (j : Vec) : Vec :=
  updateAt j iStar (-(j iStar))

theorem flipSignAt_involutive (iStar : Nat) (j : Vec) :
    flipSignAt iStar (flipSignAt iStar j) = j := by
  funext i
  unfold flipSignAt updateAt
  by_cases hi : i = iStar
  · subst hi; simp
  · simp [hi]

/-- Inner-product update identity: changing coordinate `iStar < M` of `j` to `x` shifts
`ip M j z` by `(x - j iStar) * z iStar`. -/
theorem ip_updateAt_sub (M iStar : Nat) (hiStar : iStar < M) (j z : Vec) (x y : Int) :
    ip M (updateAt j iStar x) z - ip M (updateAt j iStar y) z = (x - y) * z iStar := by
  unfold ip
  rw [← sumR_sub_ext]
  induction M with
  | zero => omega
  | succ m ih =>
    simp only [sumR]
    by_cases him : iStar = m
    · subst him
      have hpre : sumR iStar (fun i => updateAt j iStar x i * z i - updateAt j iStar y i * z i) = 0 := by
        have hcong : sumR iStar (fun i => updateAt j iStar x i * z i - updateAt j iStar y i * z i) =
            sumR iStar (fun _ => 0) :=
          sumR_congr_ext iStar _ _ (fun i hi => by
            have hne : i ≠ iStar := by omega
            unfold updateAt
            simp [hne])
        rw [hcong]
        clear hiStar ih hcong
        induction iStar with
        | zero => rfl
        | succ n ihn =>
          simp only [sumR]
          rw [ihn]
          omega
      rw [hpre, Int.zero_add]
      unfold updateAt
      simp only [↓reduceIte, ← Int.sub_mul]
    · have hlt : iStar < m := by omega
      have hne : m ≠ iStar := by omega
      rw [ih hlt]
      unfold updateAt
      simp only [hne, ↓reduceIte, Int.sub_self, Int.add_zero]

/-- Reflection identity: `⟨j, z⟩ - ⟨flipSignAt iStar j, z⟩ = 2 * j_{i*} * z_{i*}`. -/
theorem ip_sub_flipSignAt (M iStar : Nat) (hiStar : iStar < M) (j z : Vec) :
    ip M j z - ip M (flipSignAt iStar j) z = 2 * j iStar * z iStar := by
  have hj : j = updateAt j iStar (j iStar) := by
    funext i; unfold updateAt; by_cases h : i = iStar <;> simp [h]
  conv => lhs; arg 1; rw [hj]
  unfold flipSignAt
  rw [ip_updateAt_sub M iStar hiStar j z (j iStar) (-(j iStar))]
  have h2 : j iStar - -j iStar = 2 * j iStar := by omega
  rw [h2]

/-- Decidable predicate that `|⟨j, z⟩| < T` over `ℤ`. -/
def absIpLtBool (M : Nat) (T : Int) (z j : Vec) : Bool :=
  decide (-T < ip M j z ∧ ip M j z < T)

/-- **Single-Row Rademacher Reflection Tail Bound (`rademacher_row_tail_bound`)**:
If `iStar < M`, `0 < T`, and `|z_{i*}| ≥ T`, then at most ONE of `{updateAt j iStar (-1), updateAt j iStar 1}`
satisfies `|⟨·, z⟩| < T`, so over all `2^M` sign vectors `j ∈ {-1, 1}^M`, the exact count of rows
with `|⟨j, z⟩| < T` is **at most `2^{M - 1}`**! -/
theorem rademacher_row_tail_bound (M iStar : Nat) (T : Int) (z : Vec)
    (hiStar : iStar < M) (_hT : 0 < T) (hz : T ≤ z iStar ∨ z iStar ≤ -T) :
    countVec signAlphabet M (absIpLtBool M T z) ≤ 2 ^ (M - 1) := by
  unfold countVec
  have hlen : signAlphabet.length = 2 := rfl
  have h1 := sumOverVec_fiber_bound_1 signAlphabet M iStar hiStar
    (fun j => if absIpLtBool M T z j then 1 else 0) 1
  rw [hlen, Nat.one_mul] at h1
  apply h1
  intro v
  simp only [signAlphabet, List.map, listSumNat, Nat.add_zero]
  have hdiff := ip_updateAt_sub M iStar hiStar v z 1 (-1)
  have h2 : (1 : Int) - (-1) = 2 := by decide
  rw [h2] at hdiff
  by_cases hb1 : absIpLtBool M T z (updateAt v iStar (-1)) = true
  · by_cases hb2 : absIpLtBool M T z (updateAt v iStar 1) = true
    · exfalso
      unfold absIpLtBool at hb1 hb2
      simp only [decide_eq_true_eq] at hb1 hb2
      rcases hz with hpos | hneg <;> omega
    · simp [hb1, hb2]
  · by_cases hb2 : absIpLtBool M T z (updateAt v iStar 1) = true
    · simp [hb1, hb2]
    · simp [hb1, hb2]

private theorem allRangeBool_congr : ∀ (n : Nat) (f g : Nat → Bool),
    (∀ k, k < n → f k = g k) → allRangeBool n f = allRangeBool n g
  | 0, _, _, _ => rfl
  | n + 1, f, g, h => by
    simp only [allRangeBool]
    rw [allRangeBool_congr n f g (fun k hk => h k (by omega)), h n (by omega)]

theorem allRangeBool_eq_true_iff : ∀ (n : Nat) (f : Nat → Bool),
    allRangeBool n f = true ↔ (∀ k, k < n → f k = true)
  | 0, _ => by
    simp only [allRangeBool, true_iff]
    intro k hk; omega
  | n + 1, f => by
    simp only [allRangeBool, Bool.and_eq_true, allRangeBool_eq_true_iff n f]
    constructor
    · rintro ⟨hpre, hn⟩ k hk
      by_cases hkn : k = n
      · subst hkn; exact hn
      · exact hpre k (by omega)
    · intro hall
      exact ⟨fun k hk => hall k (by omega), hall n (by omega)⟩

private theorem listSumNat_map_zero : ∀ xs : List Int, listSumNat (xs.map (fun _ => 0)) = 0
  | [] => rfl
  | _ :: xs => by simp only [List.map_cons, listSumNat, listSumNat_map_zero xs, Nat.zero_add]

private theorem sumOverVec_zero_local (S : List Int) : ∀ m : Nat, sumOverVec S m (fun _ => 0) = 0
  | 0 => rfl
  | m + 1 => by simp only [sumOverVec, sumOverVec_zero_local S m, listSumNat_map_zero]

private theorem sumOverMat_zero (S : List Int) (M : Nat) : ∀ R : Nat,
    sumOverMat S M R (fun _ => 0) = 0
  | 0 => rfl
  | r + 1 => by simp only [sumOverMat, sumOverMat_zero S M r, sumOverVec_zero_local]

private theorem sumOverMat_congr (S : List Int) (M : Nat) :
    ∀ (R : Nat) (F G : (Nat → Vec) → Nat),
      (∀ J, F J = G J) → sumOverMat S M R F = sumOverMat S M R G
  | 0, F, G, h => h _
  | r + 1, F, G, h => by
    simp only [sumOverMat]
    have hinner : ∀ col : Vec,
        sumOverMat S M r (fun J => F (updateCol J r col)) =
        sumOverMat S M r (fun J => G (updateCol J r col)) :=
      fun col => sumOverMat_congr S M r _ _ (fun J => h (updateCol J r col))
    clear h
    suffices hv : ∀ (k : Nat) (f1 f2 : Vec → Nat),
        (∀ v, f1 v = f2 v) → sumOverVec S k f1 = sumOverVec S k f2 by
      exact hv M _ _ hinner
    intro k
    induction k with
    | zero => intro f1 f2 hf; exact hf _
    | succ k ihk =>
      intro f1 f2 hf
      simp only [sumOverVec]
      congr 1
      exact List.map_congr_left (fun x _ => ihk _ _ (fun v => hf (updateAt v k x)))

private theorem listSumNat_map_mul_right : ∀ (xs : List Int) (g : Int → Nat) (c : Nat),
    listSumNat (xs.map (fun x => g x * c)) = listSumNat (xs.map g) * c
  | [], _, _ => by simp [listSumNat]
  | x :: xs, g, c => by
    simp only [List.map_cons, listSumNat, listSumNat_map_mul_right xs g c, Nat.add_mul]

private theorem sumOverVec_mul_right_local (S : List Int) :
    ∀ (k : Nat) (F : Vec → Nat) (c : Nat),
      sumOverVec S k (fun v => F v * c) = sumOverVec S k F * c
  | 0, _, _ => rfl
  | k + 1, F, c => by
    simp only [sumOverVec, sumOverVec_mul_right_local S k _ c]
    exact listSumNat_map_mul_right S (fun x => sumOverVec S k (fun v => F (updateAt v k x))) c

/-- General matrix independent-row product bound: if `countVec S M P ≤ C`, then across `R`
independent rows `J ∈ (S^M)^R`, the exact count of matrices satisfying `∀ r < R, P (J r)` is
at most `C^R`! -/
theorem sumOverMat_allRows_le (S : List Int) (M : Nat) (P : Vec → Bool) (C : Nat)
    (hRow : countVec S M P ≤ C) :
    ∀ R : Nat,
      sumOverMat S M R (fun J => if allRangeBool R (fun r => P (J r)) then 1 else 0) ≤ C ^ R
  | 0 => by simp [sumOverMat, allRangeBool]
  | r + 1 => by
    let tailCount := sumOverMat S M r (fun J => if allRangeBool r (fun k => P (J k)) then 1 else 0)
    have ih : tailCount ≤ C ^ r := sumOverMat_allRows_le S M P C hRow r
    simp only [sumOverMat]
    have hsplit : ∀ col : Vec,
        sumOverMat S M r (fun J =>
          if allRangeBool (r + 1) (fun k => P (updateCol J r col k)) then 1 else 0) =
        (if P col then 1 else 0) * tailCount := by
      intro col
      by_cases hp : P col = true
      · simp only [hp, ↓reduceIte, Nat.one_mul]
        apply sumOverMat_congr S M r
        intro J
        have hall : allRangeBool (r + 1) (fun k => P (updateCol J r col k)) =
            allRangeBool r (fun k => P (J k)) := by
          simp only [allRangeBool]
          have hpre : allRangeBool r (fun k => P (updateCol J r col k)) =
              allRangeBool r (fun k => P (J k)) :=
            allRangeBool_congr r _ _ (fun k hk => by
              have hne : k ≠ r := by omega
              unfold updateCol
              simp [hne])
          have hlast : P (updateCol J r col r) = true := by
            unfold updateCol
            simp [hp]
          rw [hpre, hlast, Bool.and_true]
        rw [hall]
      · have hpf : P col = false := by cases h : P col <;> simp_all
        simp only [hpf, Bool.false_eq_true, ↓reduceIte, Nat.zero_mul]
        have hzero : sumOverMat S M r (fun J =>
            if allRangeBool (r + 1) (fun k => P (updateCol J r col k)) then 1 else 0) =
            sumOverMat S M r (fun _ => 0) := by
          apply sumOverMat_congr S M r
          intro J
          have hall : allRangeBool (r + 1) (fun k => P (updateCol J r col k)) = false := by
            simp only [allRangeBool]
            have hlast : P (updateCol J r col r) = false := by
              unfold updateCol
              simp [hpf]
            rw [hlast, Bool.and_false]
          rw [hall]; simp
        rw [hzero, sumOverMat_zero]
    have hvec_eq : sumOverVec S M (fun col =>
        sumOverMat S M r (fun J =>
          if allRangeBool (r + 1) (fun k => P (updateCol J r col k)) then 1 else 0)) =
        countVec S M P * tailCount := by
      have h1 : sumOverVec S M (fun col =>
          sumOverMat S M r (fun J =>
            if allRangeBool (r + 1) (fun k => P (updateCol J r col k)) then 1 else 0)) =
          sumOverVec S M (fun col => (if P col then 1 else 0) * tailCount) := by
        -- Prove local congruence
        clear ih
        suffices hv : ∀ (k : Nat) (f1 f2 : Vec → Nat),
            (∀ v, f1 v = f2 v) → sumOverVec S k f1 = sumOverVec S k f2 by
          exact hv M _ _ hsplit
        intro k; induction k with
        | zero => intro f1 f2 hf; exact hf _
        | succ k ihk =>
          intro f1 f2 hf
          simp only [sumOverVec]
          congr 1
          exact List.map_congr_left (fun x _ => ihk _ _ (fun v => hf (updateAt v k x)))
      rw [h1, sumOverVec_mul_right_local]
      rfl
    rw [hvec_eq, Nat.pow_succ]
    calc countVec S M P * tailCount
        ≤ C * (C ^ r) := Nat.mul_le_mul hRow ih
      _ = C ^ r * C := Nat.mul_comm _ _

/-- Exact count of `R × M` Rademacher matrices `J ∈ {-1, 1}^{R × M}` with `∀ r < R, |⟨J_r, z⟩| < T`. -/
def countRademacherProjSmall (M R : Nat) (T : Int) (z : Vec) : Nat :=
  sumOverMat signAlphabet M R (fun J =>
    if allRangeBool R (fun r => absIpLtBool M T z (J r)) then 1 else 0)

/-- **Exact `2^{-R}` Rademacher Matrix Projection Tail Bound (`rademacher_proj_tail_bound`)**:
For **any** integer vector `z : Vec` with `sq M z ≥ M * T^2` (`1 ≤ M, 0 < T`), out of all `2^{M * R}`
signed projection matrices `J ∈ {-1, 1}^{R × M}`:
1. At most `(2^{M - 1})^R = 2^{(M - 1) * R}` matrices satisfy `∀ r < R, |⟨J_r, z⟩| < T`, and
2. The exact `Frac` probability satisfies
   `Frac.ofDiv (countRademacherProjSmall M R T z) (2 ^ (M * R)) ≤ Frac.twoNeg R` (`≤ 2^{-R}`)! -/
theorem rademacher_proj_tail_bound (M R : Nat) (T : Int) (z : Vec)
    (hM : 1 ≤ M) (hT : 0 < T) (hSq : (M : Int) * (T * T) ≤ sq M z) :
    countRademacherProjSmall M R T z ≤ (2 ^ (M - 1)) ^ R ∧
    Frac.ofDiv (countRademacherProjSmall M R T z) (2 ^ (M * R)) ≤ Frac.twoNeg R := by
  obtain ⟨iStar, hiStar, hz_abs⟩ := exists_coord_abs_ge_of_sq_ge M T z hM (by omega) hSq
  have hRow := rademacher_row_tail_bound M iStar T z hiStar hT hz_abs
  have hMat : countRademacherProjSmall M R T z ≤ (2 ^ (M - 1)) ^ R :=
    sumOverMat_allRows_le signAlphabet M (absIpLtBool M T z) (2 ^ (M - 1)) hRow R
  refine ⟨hMat, ?_⟩
  have hden : 0 < 2 ^ (M * R) := Nat.pow_pos (by decide)
  unfold Frac.twoNeg
  simp only [Frac.ofDiv, hden, ↓reduceDIte, Frac.le_def, Nat.one_mul]
  have hpow_eq : ((2 ^ (M - 1)) ^ R) * (2 ^ R) = 2 ^ (M * R) := by
    rw [← Nat.pow_mul, ← Nat.pow_add]
    congr 1
    have h1 : (M - 1) * R + R = ((M - 1) + 1) * R := by rw [Nat.add_mul, Nat.one_mul]
    rw [h1]
    have h2 : M - 1 + 1 = M := by omega
    rw [h2]
  calc countRademacherProjSmall M R T z * 2 ^ R
      ≤ ((2 ^ (M - 1)) ^ R) * (2 ^ R) := Nat.mul_le_mul_right (2 ^ R) hMat
    _ = 2 ^ (M * R) := hpow_eq

/-! ### Modular-Wraparound-Immune `{0, 1}^{R × M}` Reflection Tail Bound & Closed-World Soundness -/

/-- Decidable predicate that the centered modular projection `|ctrMod q ⟨j, z⟩| ≤ B_proj`. -/
def absModIpLeBool (q M : Nat) (bProj : Int) (z j : Vec) : Bool :=
  let y := ctrMod q (ip M j z)
  decide (-bProj ≤ y ∧ y ≤ bProj)

/-- **Single-Row Modular Binary Bit-Toggle Tail Bound (`binary_mod_row_tail_bound`)**:
For **any** centered vector coordinate `z_{i*}` satisfying `-q < 2 * z_{i*} < q` (which holds
automatically for every coordinate of `w^* = ctrMod q (…)` when `q ≥ 3` is odd!) with
`|z_{i*}| ≥ 2 * B_proj + 1` and `4 * B_proj < q`, toggling `j_{i*} ∈ {0, 1}` shifts `⟨j, z⟩` by
`1 · z_{i*}` (NOT `2 · z_{i*}`, completely defeating Tooth 1's half-integer `2 · (-(q - 1)/2) ≡ 1 (mod q)`
blind spot!). Consequently, at most ONE of `{updateAt v iStar 0, updateAt v iStar 1}` can have
`|ctrMod q ⟨·, z⟩| ≤ B_proj`, giving exact row count `≤ 2^{M - 1}` out of `2^M`! -/
theorem binary_mod_row_tail_bound (q M iStar : Nat) (bProj : Int) (z : Vec)
    (hq : 0 < q) (_hbP : 0 ≤ bProj) (hHeadroom : 4 * bProj < (q : Int))
    (hiStar : iStar < M)
    (hCentered : -(q : Int) < 2 * z iStar ∧ 2 * z iStar < (q : Int))
    (hz : 2 * bProj + 1 ≤ z iStar ∨ z iStar ≤ -(2 * bProj + 1)) :
    countVec bitAlphabet M (absModIpLeBool q M bProj z) ≤ 2 ^ (M - 1) := by
  unfold countVec
  have hlen : bitAlphabet.length = 2 := rfl
  have h1 := sumOverVec_fiber_bound_1 bitAlphabet M iStar hiStar
    (fun j => if absModIpLeBool q M bProj z j then 1 else 0) 1
  rw [hlen, Nat.one_mul] at h1
  apply h1
  intro v
  simp only [bitAlphabet, List.map, listSumNat, Nat.add_zero]
  have hdiff := ip_updateAt_sub M iStar hiStar v z 1 0
  rw [Int.sub_zero, Int.one_mul] at hdiff
  by_cases hb0 : absModIpLeBool q M bProj z (updateAt v iStar 0) = true
  · by_cases hb1 : absModIpLeBool q M bProj z (updateAt v iStar 1) = true
    · exfalso
      unfold absModIpLeBool at hb0 hb1
      dsimp only at hb0 hb1
      simp only [decide_eq_true_eq] at hb0 hb1
      let y0 := ctrMod q (ip M (updateAt v iStar 0) z)
      let y1 := ctrMod q (ip M (updateAt v iStar 1) z)
      obtain ⟨k0, hk0⟩ := ctrMod_dvd_sub q (ip M (updateAt v iStar 0) z)
      obtain ⟨k1, hk1⟩ := ctrMod_dvd_sub q (ip M (updateAt v iStar 1) z)
      -- `(y1 - y0) - z iStar` is divisible by `q`, and `|(y1 - y0) - z iStar| ≤ 2*bProj + (q-1)/2 < q`!
      have hdvd : (q : Int) ∣ ((y1 - y0) - z iStar) := by
        refine ⟨k1 - k0, ?_⟩
        rw [Int.mul_sub]
        change (ctrMod q (ip M (updateAt v iStar 1) z) - ctrMod q (ip M (updateAt v iStar 0) z)) - z iStar =
          (q : Int) * k1 - (q : Int) * k0
        omega
      have hy0_b : -bProj ≤ y0 ∧ y0 ≤ bProj := hb0
      have hy1_b : -bProj ≤ y1 ∧ y1 ≤ bProj := hb1
      have hzero := eq_zero_of_dvd_of_abs_lt q ((y1 - y0) - z iStar) hq hdvd (by omega) (by omega)
      -- Hence `z iStar = y1 - y0` over `ℤ`, so `|z iStar| ≤ 2 * bProj` — contradicting `|z iStar| ≥ 2*bProj + 1`!
      rcases hz with hpos | hneg <;> omega
    · simp [hb0, hb1]
  · by_cases hb1 : absModIpLeBool q M bProj z (updateAt v iStar 1) = true
    · simp [hb0, hb1]
    · simp [hb0, hb1]

/-- Exact count of `R × M` binary projection matrices `J ∈ {0, 1}^{R × M}` passing
`∀ r < R, |ctrMod q ⟨J_r, z⟩| ≤ B_proj`. -/
def countBinaryModProjSmall (q M R : Nat) (bProj : Int) (z : Vec) : Nat :=
  sumOverMat bitAlphabet M R (fun J =>
    if allRangeBool R (fun r => absModIpLeBool q M bProj z (J r)) then 1 else 0)

/-- **Exact `2^{-R}` Modular Binary Projection Tail Bound (`binary_mod_proj_tail_bound`)**:
For **any** centered lift `z : Vec` (`∀ i < M, -q < 2 * z i < q`) whose squared norm violates the
projection threshold `sq M z ≥ M * (2 * bProj + 1)^2` (with `1 ≤ M`, `0 ≤ bProj`, `4 * bProj < q`),
at most `(2^{M - 1})^R` of the `2^{M * R}` binary matrices `J ∈ {0, 1}^{R × M}` satisfy
`∀ r < R, |ctrMod q ⟨J_r, z⟩| ≤ bProj` — exact `Frac` probability `≤ Frac.twoNeg R` (`2^{-R}`)! -/
theorem binary_mod_proj_tail_bound (q M R : Nat) (bProj : Int) (z : Vec)
    (hq : 0 < q) (hM : 1 ≤ M) (hbP : 0 ≤ bProj) (hHeadroom : 4 * bProj < (q : Int))
    (hCentered : ∀ i, i < M → -(q : Int) < 2 * z i ∧ 2 * z i < (q : Int))
    (hSq : (M : Int) * ((2 * bProj + 1) * (2 * bProj + 1)) ≤ sq M z) :
    countBinaryModProjSmall q M R bProj z ≤ (2 ^ (M - 1)) ^ R ∧
    Frac.ofDiv (countBinaryModProjSmall q M R bProj z) (2 ^ (M * R)) ≤ Frac.twoNeg R := by
  obtain ⟨iStar, hiStar, hz_abs⟩ :=
    exists_coord_abs_ge_of_sq_ge M (2 * bProj + 1) z hM (by omega) hSq
  have hRow := binary_mod_row_tail_bound q M iStar bProj z hq hbP hHeadroom hiStar
    (hCentered iStar hiStar) hz_abs
  have hMat : countBinaryModProjSmall q M R bProj z ≤ (2 ^ (M - 1)) ^ R :=
    sumOverMat_allRows_le bitAlphabet M (absModIpLeBool q M bProj z) (2 ^ (M - 1)) hRow R
  refine ⟨hMat, ?_⟩
  have hden : 0 < 2 ^ (M * R) := Nat.pow_pos (by decide)
  unfold Frac.twoNeg
  simp only [Frac.ofDiv, hden, ↓reduceDIte, Frac.le_def, Nat.one_mul]
  have hpow_eq : ((2 ^ (M - 1)) ^ R) * (2 ^ R) = 2 ^ (M * R) := by
    rw [← Nat.pow_mul, ← Nat.pow_add]
    congr 1
    have h1 : (M - 1) * R + R = ((M - 1) + 1) * R := by rw [Nat.add_mul, Nat.one_mul]
    rw [h1]
    have h2 : M - 1 + 1 = M := by omega
    rw [h2]
  calc countBinaryModProjSmall q M R bProj z * 2 ^ R
      ≤ ((2 ^ (M - 1)) ^ R) * (2 ^ R) := Nat.mul_le_mul_right (2 ^ R) hMat
    _ = 2 ^ (M * R) := hpow_eq

/-- Explicit pre-`J` bad-projection event for chunk `a < K` against a pre-`J`-pinned centered lift
`wRef_a` (`∀ i < M, -q < 2 * wRef_a i < q`): `sq M wRef_a ≥ θ^2`, yet every row `r < nProj` of `J`
lands inside `[-B_proj, B_proj]` modulo `q`! By `binary_mod_proj_tail_bound`, for each `a < K` this
bad set of `J ∈ {0, 1}^{nProj × M}` has measure **at most `2^{-nProj}`** (union bound `≤ K * 2^{-nProj}`)! -/
def BadProjEvent (p : GramParams) (Wref : Nat → Vec) (J : Mat) : Prop :=
  ∃ a, a < p.K ∧
    p.theta * p.theta ≤ sq p.M (Wref a) ∧
    allRangeBool p.nProj (fun r => absModIpLeBool p.q p.M p.bProj (Wref a) (J r)) = true

/-- Disjunctive range indicator `∃ k < n, f k = true`. -/
def anyRangeBool : Nat → (Nat → Bool) → Bool
  | 0, _ => false
  | n + 1, f => anyRangeBool n f || f n

theorem anyRangeBool_eq_true_iff : ∀ (n : Nat) (f : Nat → Bool),
    anyRangeBool n f = true ↔ (∃ k, k < n ∧ f k = true)
  | 0, _ => by
    simp only [anyRangeBool, Bool.false_eq_true, false_iff]
    rintro ⟨k, hk, _⟩; omega
  | n + 1, f => by
    simp only [anyRangeBool, Bool.or_eq_true, anyRangeBool_eq_true_iff n f]
    constructor
    · rintro (⟨k, hk, hfk⟩ | hfn)
      · exact ⟨k, by omega, hfk⟩
      · exact ⟨n, by omega, hfn⟩
    · rintro ⟨k, hk, hfk⟩
      by_cases hkn : k = n
      · subst hkn; exact Or.inr hfk
      · exact Or.inl ⟨k, by omega, hfk⟩

/-- Decidable per-chunk bad-projection indicator for chunk `a < p.K`. -/
def badProjChunkBool (p : GramParams) (Wref : Nat → Vec) (a : Nat) (J : Mat) : Bool :=
  decide (p.theta * p.theta ≤ sq p.M (Wref a)) &&
  allRangeBool p.nProj (fun r => absModIpLeBool p.q p.M p.bProj (Wref a) (J r))

/-- Decidable union indicator equivalent to `BadProjEvent p Wref J`. -/
def badProjEventBool (p : GramParams) (Wref : Nat → Vec) (J : Mat) : Bool :=
  anyRangeBool p.K (fun a => badProjChunkBool p Wref a J)

theorem badProjEventBool_eq_true_iff (p : GramParams) (Wref : Nat → Vec) (J : Mat) :
    badProjEventBool p Wref J = true ↔ BadProjEvent p Wref J := by
  unfold badProjEventBool BadProjEvent badProjChunkBool
  rw [anyRangeBool_eq_true_iff]
  simp only [Bool.and_eq_true, decide_eq_true_eq]

/-- Exact count of binary projection matrices `J ∈ ({0, 1}^M)^nProj` triggering `BadProjEvent p Wref J`. -/
def countBadProjEvent (p : GramParams) (Wref : Nat → Vec) : Nat :=
  sumOverMat bitAlphabet p.M p.nProj (fun J => if badProjEventBool p Wref J then 1 else 0)

private theorem listSumNat_map_le_top : ∀ (xs : List Int) (f g : Int → Nat),
    (∀ x, f x ≤ g x) → listSumNat (xs.map f) ≤ listSumNat (xs.map g)
  | [], _, _, _ => Nat.le_refl _
  | x :: xs, f, g, h =>
    Nat.add_le_add (h x) (listSumNat_map_le_top xs f g h)

private theorem listSumNat_map_add_top : ∀ (xs : List Int) (f g : Int → Nat),
    listSumNat (xs.map (fun x => f x + g x)) = listSumNat (xs.map f) + listSumNat (xs.map g)
  | [], _, _ => rfl
  | x :: xs, f, g => by
    simp only [List.map_cons, listSumNat, listSumNat_map_add_top xs f g]; omega

private theorem sumOverVec_le_top (S : List Int) :
    ∀ (m : Nat) (F G : Vec → Nat),
      (∀ v, F v ≤ G v) → sumOverVec S m F ≤ sumOverVec S m G
  | 0, F, G, h => h _
  | m + 1, F, G, h => by
    simp only [sumOverVec]
    exact listSumNat_map_le_top S _ _ (fun x =>
      sumOverVec_le_top S m _ _ (fun v => h (updateAt v m x)))

private theorem sumOverVec_add_top (S : List Int) :
    ∀ (m : Nat) (F G : Vec → Nat),
      sumOverVec S m (fun v => F v + G v) = sumOverVec S m F + sumOverVec S m G
  | 0, _, _ => rfl
  | m + 1, F, G => by
    simp only [sumOverVec]
    have h1 : S.map (fun x => sumOverVec S m (fun v => F (updateAt v m x) + G (updateAt v m x))) =
        S.map (fun x => sumOverVec S m (fun v => F (updateAt v m x)) +
                        sumOverVec S m (fun v => G (updateAt v m x))) :=
      List.map_congr_left (fun x _ => sumOverVec_add_top S m _ _)
    rw [h1, listSumNat_map_add_top]

private theorem sumOverMat_le_top (S : List Int) (M : Nat) :
    ∀ (R : Nat) (F G : (Nat → Vec) → Nat),
      (∀ J, F J ≤ G J) → sumOverMat S M R F ≤ sumOverMat S M R G
  | 0, F, G, h => h _
  | r + 1, F, G, h => by
    simp only [sumOverMat]
    exact sumOverVec_le_top S M _ _ (fun col =>
      sumOverMat_le_top S M r _ _ (fun J => h (updateCol J r col)))

private theorem sumOverMat_add_top (S : List Int) (M : Nat) :
    ∀ (R : Nat) (F G : (Nat → Vec) → Nat),
      sumOverMat S M R (fun J => F J + G J) = sumOverMat S M R F + sumOverMat S M R G
  | 0, _, _ => rfl
  | r + 1, F, G => by
    simp only [sumOverMat]
    have h1 : (fun col => sumOverMat S M r (fun J => F (updateCol J r col) + G (updateCol J r col))) =
        (fun col => sumOverMat S M r (fun J => F (updateCol J r col)) +
                    sumOverMat S M r (fun J => G (updateCol J r col))) := by
      funext col; exact sumOverMat_add_top S M r _ _
    rw [h1, sumOverVec_add_top]

/-- **Union-Counted `BadProjEvent` Tail Bound (`countBadProjEvent_le_K_mul_twoNeg_R`)**:
Under `0 < p.q`, `1 ≤ p.M`, `0 ≤ p.bProj`, `4 * p.bProj < p.q`, centered reference lifts `Wref`
(`∀ a < p.K, ∀ i < p.M, -q < 2 * Wref a i < q`, which holds automatically for every lift returned
by `extractCenteredLift` when `3 ≤ p.q` is odd), and `(p.M : Int) * (2 * p.bProj + 1)^2 ≤ p.theta^2`,
the exact number of binary projection matrices `J ∈ ({0, 1}^M)^nProj` satisfying `BadProjEvent p Wref J`
is at most `p.K * (2^{p.M - 1})^{p.nProj}` out of `2^{p.M * p.nProj}`, i.e., exact fraction
`Frac.ofDiv (countBadProjEvent p Wref) (2 ^ (p.M * p.nProj)) ≤ Frac.ofDiv p.K (2 ^ p.nProj)`. -/
theorem countBadProjEvent_le_K_mul_twoNeg_R (p : GramParams) (Wref : Nat → Vec)
    (hq : 0 < p.q) (hM : 1 ≤ p.M) (hbP : 0 ≤ p.bProj)
    (hHeadroom : 4 * p.bProj < (p.q : Int))
    (hCentered : ∀ a, a < p.K → ∀ i, i < p.M →
      -(p.q : Int) < 2 * Wref a i ∧ 2 * Wref a i < (p.q : Int))
    (hTheta : (p.M : Int) * ((2 * p.bProj + 1) * (2 * p.bProj + 1)) ≤ p.theta * p.theta) :
    countBadProjEvent p Wref ≤ p.K * ((2 ^ (p.M - 1)) ^ p.nProj) ∧
    Frac.ofDiv (countBadProjEvent p Wref) (2 ^ (p.M * p.nProj)) ≤
      Frac.ofDiv p.K (2 ^ p.nProj) := by
  have hChunk : ∀ a, a < p.K →
      sumOverMat bitAlphabet p.M p.nProj (fun J => if badProjChunkBool p Wref a J then 1 else 0) ≤
        (2 ^ (p.M - 1)) ^ p.nProj := by
    intro a ha
    by_cases hth_a : p.theta * p.theta ≤ sq p.M (Wref a)
    · have hcongr : sumOverMat bitAlphabet p.M p.nProj
          (fun J => if badProjChunkBool p Wref a J then 1 else 0) =
          countBinaryModProjSmall p.q p.M p.nProj p.bProj (Wref a) := by
        unfold countBinaryModProjSmall badProjChunkBool
        apply sumOverMat_congr bitAlphabet p.M p.nProj
        intro J
        simp [hth_a]
      rw [hcongr]
      exact (binary_mod_proj_tail_bound p.q p.M p.nProj p.bProj (Wref a)
        hq hM hbP hHeadroom (hCentered a ha) (Int.le_trans hTheta hth_a)).1
    · have hzero : sumOverMat bitAlphabet p.M p.nProj
          (fun J => if badProjChunkBool p Wref a J then 1 else 0) = 0 := by
        rw [sumOverMat_congr bitAlphabet p.M p.nProj _ (fun _ => 0) (fun J => by
              unfold badProjChunkBool; simp [hth_a]),
            sumOverMat_zero]
      rw [hzero]; exact Nat.zero_le _
  have hPref : ∀ k, k ≤ p.K →
      sumOverMat bitAlphabet p.M p.nProj
        (fun J => if anyRangeBool k (fun a => badProjChunkBool p Wref a J) then 1 else 0) ≤
      k * ((2 ^ (p.M - 1)) ^ p.nProj) := by
    intro k hk
    induction k with
    | zero =>
      simp only [anyRangeBool, Bool.false_eq_true, ↓reduceIte, sumOverMat_zero, Nat.zero_mul, Nat.le_refl]
    | succ m ihm =>
      have hpt : ∀ J : Mat,
          (if anyRangeBool (m + 1) (fun a => badProjChunkBool p Wref a J) then 1 else 0) ≤
          (if anyRangeBool m (fun a => badProjChunkBool p Wref a J) then 1 else 0) +
          (if badProjChunkBool p Wref m J then 1 else 0) := by
        intro J
        have hor : ∀ (b1 b2 : Bool),
            (if b1 || b2 then 1 else 0) ≤ (if b1 then 1 else 0) + (if b2 then 1 else 0) := by
          intro b1 b2; cases b1 <;> cases b2 <;> decide
        exact hor (anyRangeBool m (fun a => badProjChunkBool p Wref a J)) (badProjChunkBool p Wref m J)
      calc sumOverMat bitAlphabet p.M p.nProj
             (fun J => if anyRangeBool (m + 1) (fun a => badProjChunkBool p Wref a J) then 1 else 0)
          ≤ sumOverMat bitAlphabet p.M p.nProj
              (fun J => (if anyRangeBool m (fun a => badProjChunkBool p Wref a J) then 1 else 0) +
                        (if badProjChunkBool p Wref m J then 1 else 0)) :=
              sumOverMat_le_top bitAlphabet p.M p.nProj _ _ hpt
        _ = sumOverMat bitAlphabet p.M p.nProj
              (fun J => if anyRangeBool m (fun a => badProjChunkBool p Wref a J) then 1 else 0) +
            sumOverMat bitAlphabet p.M p.nProj
              (fun J => if badProjChunkBool p Wref m J then 1 else 0) :=
              sumOverMat_add_top bitAlphabet p.M p.nProj _ _
        _ ≤ m * ((2 ^ (p.M - 1)) ^ p.nProj) + (2 ^ (p.M - 1)) ^ p.nProj :=
              Nat.add_le_add (ihm (by omega)) (hChunk m (by omega))
        _ = (m + 1) * ((2 ^ (p.M - 1)) ^ p.nProj) := by rw [Nat.add_mul, Nat.one_mul]
  have hCnt : countBadProjEvent p Wref ≤ p.K * ((2 ^ (p.M - 1)) ^ p.nProj) :=
    hPref p.K (Nat.le_refl _)
  refine ⟨hCnt, ?_⟩
  have hd1 : 0 < 2 ^ (p.M * p.nProj) := Nat.pow_pos (by decide)
  have hd2 : 0 < 2 ^ p.nProj := Nat.pow_pos (by decide)
  unfold Frac.ofDiv
  simp only [hd1, hd2, ↓reduceDIte, Frac.le_def]
  have hpow_eq : ((2 ^ (p.M - 1)) ^ p.nProj) * (2 ^ p.nProj) = 2 ^ (p.M * p.nProj) := by
    rw [← Nat.pow_mul, ← Nat.pow_add]
    congr 1
    have h1 : (p.M - 1) * p.nProj + p.nProj = ((p.M - 1) + 1) * p.nProj := by
      rw [Nat.add_mul, Nat.one_mul]
    rw [h1]
    have h2 : p.M - 1 + 1 = p.M := by omega
    rw [h2]
  calc countBadProjEvent p Wref * (2 ^ p.nProj)
      ≤ (p.K * ((2 ^ (p.M - 1)) ^ p.nProj)) * (2 ^ p.nProj) := Nat.mul_le_mul_right _ hCnt
    _ = p.K * (((2 ^ (p.M - 1)) ^ p.nProj) * (2 ^ p.nProj)) := Nat.mul_assoc _ _ _
    _ = p.K * (2 ^ (p.M * p.nProj)) := by rw [hpow_eq]

/-- **Closed-World Modular Bridge Lemma (`proj_hom_implies_small_or_badProj_or_msis`)**:
Eliminates `hProjSound` completely! Given any pre-`J`-pinned reference lifts `Wref` for commitments
`C_0 .. C_{K-1}` (from pre-`J` commitment forks `(δ_a^{ref}, wBar_a^{ref})`) and post-`J` row-rewound
transcripts `fam`:
- **Either** `extractAffineWitnessMatrix p fam a` differs from `Wref a` at some chunk `a < K`,
  immediately yielding an explicit pre-`J` uniqueness **MSIS collision of norm `≤ β_uniq`** via
  `extracted_lift_unique_or_msis`!
- **Or** `extractAffineWitnessMatrix p fam a = Wref a` on `[0, M)`, in which case `(V1)` + `(V5)`
  and invertible `δ_a` mod `q` force `ctrMod q ⟨J_r, Wref a⟩ = Y_{a,r} ∈ [-B_proj, B_proj]` for
  every `r < nProj` (under `2 * B_proj < q`), so **either** `BadProjEvent p Wref J` occurred
  (probability `≤ K * 2^{-nProj}`) **or** `sq M (Wstar a) < θ^2` holds for **every** `a < K`! -/
theorem proj_hom_implies_small_or_badProj_or_msis
    (p : GramParams) (N : Nat) (L : Mat) (c : Vec) (A J : Mat)
    (C Y : Nat → Vec) (Gaff Alpha0 : Mat) (W0 : Nat → Vec)
    (fam : AffineRowRewindFamily p N L c A J C Y Gaff Alpha0 W0)
    (deltaRef : Nat → Int) (wBarRef : Nat → Vec)
    (hq3 : 3 ≤ p.q) (hOdd : p.q % 2 = 1)
    (hbP : 0 ≤ p.bProj) (h2bP : 2 * p.bProj < (p.q : Int))
    (hBcol : 0 ≤ bCol p) (hDmax : 0 ≤ p.deltaMax)
    (hRefBnd : ∀ a, a < p.K → -p.deltaMax ≤ deltaRef a ∧ deltaRef a ≤ p.deltaMax)
    (hRefCop : ∀ a, a < p.K → Nat.gcd (deltaRef a).natAbs p.q = 1)
    (hRefAw : ∀ a, a < p.K → ∀ k, k < nSis p →
      ip p.M (A k) (wBarRef a) % (p.q : Int) = (deltaRef a * C a k) % (p.q : Int))
    (hRefNorm : ∀ a, a < p.K → sq p.M (wBarRef a) ≤ (2 * bCol p) * (2 * bCol p))
    (hAnchor : AcceptAffineGram p N L c A J C Y Gaff Alpha0 W0) :
    let Wref : Nat → Vec := fun a => extractCenteredLift p.q (deltaRef a) (wBarRef a)
    let Wstar : Nat → Vec := extractAffineWitnessMatrix p fam
    (∃ a, a < p.K ∧
      let j := fam.jStar a
      let delta := fam.AlphaFork a a j - Alpha0 a j
      let wBar : Vec := fun i => fam.WFork a j i - W0 j i
      MSISCollisionLe p A (betaUniq p) (fun i => deltaRef a * wBar i - delta * wBarRef a i)) ∨
    BadProjEvent p Wref J ∨
    (∀ a, a < p.K → sq p.M (Wstar a) < p.theta * p.theta) := by
  dsimp only
  let Wref : Nat → Vec := fun a => extractCenteredLift p.q (deltaRef a) (wBarRef a)
  let Wstar : Nat → Vec := extractAffineWitnessMatrix p fam
  have hmod_congr : ∀ (K : Nat) (f g : Nat → Int),
      (∀ b, b < K → f b % (p.q : Int) = g b % (p.q : Int)) →
      sumR K f % (p.q : Int) = sumR K g % (p.q : Int) := by
    intro K
    induction K with
    | zero => intros; rfl
    | succ k ih =>
      intro f g hfg
      simp only [sumR]
      rw [Int.add_emod, ih f g (fun b hb => hfg b (by omega)), hfg k (by omega), ← Int.add_emod]
  have hsingle_term : ∀ (a : Nat), a < p.K → ∀ (X : Nat → Int),
      sumR p.K (fun b => X b * (fam.AlphaFork a b (fam.jStar a) - Alpha0 b (fam.jStar a))) =
      (fam.AlphaFork a a (fam.jStar a) - Alpha0 a (fam.jStar a)) * X a := by
    intro a ha X
    have hcong : sumR p.K (fun b => X b * (fam.AlphaFork a b (fam.jStar a) - Alpha0 b (fam.jStar a))) =
        sumR p.K (fun b => if b = a then (fam.AlphaFork a a (fam.jStar a) - Alpha0 a (fam.jStar a)) * X a else 0) := by
      apply sumR_congr_ext; intro b hb
      by_cases hba : b = a
      · subst hba; simp [Int.mul_comm]
      · simp [hba, fam.same_other a ha b hb hba]
    rw [hcong]
    -- Collapse single indicator sum over `[0, p.K)` at `a < p.K`
    let val := (fam.AlphaFork a a (fam.jStar a) - Alpha0 a (fam.jStar a)) * X a
    change sumR p.K (fun b => if b = a then val else 0) = val
    have hzero_sum : ∀ m : Nat, sumR m (fun _ => 0) = 0 := by
      intro m; induction m with
      | zero => rfl
      | succ n ihn => simp only [sumR]; rw [ihn]; omega
    have hind : ∀ (K : Nat), a < K → sumR K (fun b => if b = a then val else 0) = val := by
      intro K
      induction K with
      | zero => intro hlt; omega
      | succ k ih =>
        intro hlt
        simp only [sumR]
        by_cases hak : k = a
        · subst hak
          have hpre : sumR k (fun b => if b = k then val else 0) = 0 := by
            have hc : sumR k (fun b => if b = k then val else 0) = sumR k (fun _ => 0) :=
              sumR_congr_ext k _ _ (fun b hb => by
                have hne : b ≠ k := by omega
                change (if b = k then val else 0) = 0
                simp [hne])
            rw [hc, hzero_sum k]
          simp [hpre]
        · have ha' : a < k := by omega
          simp [hak, ih ha']
    exact hind p.K ha
  -- Derive row-`a` `(V3)`, `(V4)`, `(V5)` fork differences directly!
  have hRowDiff : ∀ a, a < p.K →
      let j := fam.jStar a
      let delta := fam.AlphaFork a a j - Alpha0 a j
      let wBar : Vec := fun i => fam.WFork a j i - W0 j i
      sq p.M wBar ≤ (2 * bCol p) * (2 * bCol p) ∧
      (∀ k, k < nSis p → ip p.M (A k) wBar % (p.q : Int) = (delta * C a k) % (p.q : Int)) ∧
      (∀ r, r < p.nProj → ip p.M (J r) wBar % (p.q : Int) = (delta * Y a r) % (p.q : Int)) := by
    intro a ha
    dsimp only
    let j := fam.jStar a
    have hj : j < p.tau := fam.jStar_lt a ha
    let delta := fam.AlphaFork a a j - Alpha0 a j
    let wBar : Vec := fun i => fam.WFork a j i - W0 j i
    have hFork := fam.forks_accept a ha
    refine ⟨?_, ?_, ?_⟩
    · have h1 := hFork.2.2.1 j hj
      have h0 := hAnchor.1.2.2.1 j hj
      have hneg0 : sq p.M (fun i => -W0 j i) ≤ bCol p * bCol p := by rw [sq_neg]; exact h0
      have hm := minkowski_le p.M (bCol p) (bCol p) hBcol hBcol (fam.WFork a j) (fun i => -W0 j i) h1 hneg0
      have h2b : bCol p + bCol p = 2 * bCol p := by omega
      rw [h2b] at hm
      have heq_w : (fun i => fam.WFork a (fam.jStar a) i - W0 (fam.jStar a) i) =
          (fun i => fam.WFork a j i + (-W0 j i)) := by funext i; dsimp only [j]; omega
      rw [heq_w]; exact hm
    · intro k hk
      have h1 := hFork.2.2.2.1 k hk j hj
      have h0 := hAnchor.1.2.2.2.1 k hk j hj
      have hip : ip p.M (A k) wBar = ip p.M (A k) (fam.WFork a j) - ip p.M (A k) (W0 j) := by
        unfold ip; rw [← sumR_sub_ext]
        exact sumR_congr_ext p.M _ _ (fun i _ => Int.mul_sub _ _ _)
      rw [hip, Int.sub_emod, h1, h0, ← Int.sub_emod, ← sumR_sub_ext]
      have hsub : sumR p.K (fun b => C b k * fam.AlphaFork a b j - C b k * Alpha0 b j) =
          sumR p.K (fun b => C b k * (fam.AlphaFork a b j - Alpha0 b j)) :=
        sumR_congr_ext p.K _ _ (fun b _ => (Int.mul_sub _ _ _).symm)
      rw [hsub, hsingle_term a ha (fun b => C b k)]
    · intro r hr
      have h1 := hFork.2.2.2.2.1 r hr j hj
      have h0 := hAnchor.1.2.2.2.2.1 r hr j hj
      have hip : ip p.M (J r) wBar = ip p.M (J r) (fam.WFork a j) - ip p.M (J r) (W0 j) := by
        unfold ip; rw [← sumR_sub_ext]
        exact sumR_congr_ext p.M _ _ (fun i _ => Int.mul_sub _ _ _)
      rw [hip, Int.sub_emod, h1, h0, ← Int.sub_emod, ← sumR_sub_ext]
      have hsub : sumR p.K (fun b => Y b r * fam.AlphaFork a b j - Y b r * Alpha0 b j) =
          sumR p.K (fun b => Y b r * (fam.AlphaFork a b j - Alpha0 b j)) :=
        sumR_congr_ext p.K _ _ (fun b _ => (Int.mul_sub _ _ _).symm)
      rw [hsub, hsingle_term a ha (fun b => Y b r)]
  -- Case 1: Does `Wstar a` differ from pre-`J` `Wref a` on `[0, p.M)` for some `a < p.K`?
  by_cases hAllEq : ∀ a, a < p.K → ∀ i, i < p.M → Wstar a i = Wref a i
  · -- Then for every `a < p.K`, `Wstar a = Wref a` on `[0, p.M)`!
    -- Check whether `sq p.M (Wstar a) < p.theta * p.theta` holds for all `a < p.K`:
    by_cases hSmall : ∀ a, a < p.K → sq p.M (Wstar a) < p.theta * p.theta
    · exact Or.inr (Or.inr hSmall)
    · -- Otherwise some `a < p.K` has `p.theta * p.theta ≤ sq p.M (Wref a)` while passing `(V1)` + `(V5)`!
      right; left
      obtain ⟨a, ha_not⟩ := Classical.not_forall.mp hSmall
      obtain ⟨ha, hnot_lt⟩ := Classical.not_imp.mp ha_not
      have hsq_eq : sq p.M (Wstar a) = sq p.M (Wref a) := by
        unfold sq
        exact sumR_congr_ext p.M _ _ (fun i hi => by rw [hAllEq a ha i hi])
      have hge_th : p.theta * p.theta ≤ sq p.M (Wref a) := by omega
      refine ⟨a, ha, hge_th, ?_⟩
      rw [allRangeBool_eq_true_iff]
      intro r hr
      -- Show `|ctrMod p.q (ip p.M (J r) (Wref a))| ≤ p.bProj` from `J wBar ≡ delta * Y_a (mod q)` and `||Y_a||_2 ≤ bProj`!
      let j := fam.jStar a
      let delta := fam.AlphaFork a a j - Alpha0 a j
      let wBar : Vec := fun i => fam.WFork a j i - W0 j i
      have hrd := hRowDiff a ha
      obtain ⟨mInv, hmInv⟩ := modInv_mul_dvd_sub_one delta p.q (fam.delta_coprime a ha)
      -- Pointwise `q ∣ (delta * Wstar a i - wBar i)`!
      have hip_mod : (delta * ip p.M (J r) (Wstar a)) % (p.q : Int) = ip p.M (J r) wBar % (p.q : Int) := by
        have hlhs : delta * ip p.M (J r) (Wstar a) = sumR p.M (fun i => J r i * (delta * Wstar a i)) := by
          unfold ip; rw [← sumR_mul_left_ext]
          exact sumR_congr_ext p.M _ _ (fun i _ => by ac_rfl)
        rw [hlhs]
        unfold ip
        apply hmod_congr p.M
        intro i _
        obtain ⟨kc, hkc⟩ := ctrMod_dvd_sub p.q (modInv delta p.q * wBar i)
        have hws : Wstar a i = modInv delta p.q * wBar i + (p.q : Int) * kc := by
          change ctrMod p.q (modInv delta p.q * wBar i) = modInv delta p.q * wBar i + (p.q : Int) * kc
          omega
        have hdi : delta * modInv delta p.q = 1 + (p.q : Int) * mInv := by omega
        have hdw : delta * Wstar a i = wBar i + (p.q : Int) * (delta * kc + mInv * wBar i) := by
          rw [hws, Int.mul_add, ← Int.mul_assoc, hdi, Int.add_mul, Int.one_mul, Int.mul_add]
          have c1 : delta * ((p.q : Int) * kc) = (p.q : Int) * (delta * kc) := by ac_rfl
          have c2 : ((p.q : Int) * mInv) * wBar i = (p.q : Int) * (mInv * wBar i) := Int.mul_assoc _ _ _
          rw [c1, c2]; omega
        rw [hdw, Int.mul_add]
        have cm : J r i * ((p.q : Int) * (delta * kc + mInv * wBar i)) =
            (p.q : Int) * (J r i * (delta * kc + mInv * wBar i)) := by ac_rfl
        rw [cm, Int.add_mul_emod_self_left]
      have hJw_eq : (delta * ip p.M (J r) (Wref a)) % (p.q : Int) = (delta * Y a r) % (p.q : Int) := by
        have hip_eq : ip p.M (J r) (Wref a) = ip p.M (J r) (Wstar a) :=
          sumR_congr_ext p.M _ _ (fun i hi => by rw [hAllEq a ha i hi])
        rw [hip_eq, hip_mod]
        exact hrd.2.2 r hr
      -- Cancel unit `delta` modulo `p.q`: `q ∣ (ip p.M (J r) (Wref a) - Y a r)`!
      have hdvd_d : (p.q : Int) ∣ (delta * (ip p.M (J r) (Wref a) - Y a r)) := by
        rw [Int.mul_sub]
        apply Int.dvd_of_emod_eq_zero
        rw [Int.sub_emod, hJw_eq, Int.sub_self, Int.zero_emod]
      obtain ⟨kd, hkd⟩ := hdvd_d
      have hdvd_jy : (p.q : Int) ∣ (ip p.M (J r) (Wref a) - Y a r) := by
        refine ⟨modInv delta p.q * kd - mInv * (ip p.M (J r) (Wref a) - Y a r), ?_⟩
        have hdi : delta * modInv delta p.q = 1 + (p.q : Int) * mInv := by omega
        calc ip p.M (J r) (Wref a) - Y a r
            = (delta * modInv delta p.q - (p.q : Int) * mInv) * (ip p.M (J r) (Wref a) - Y a r) := by
                rw [hdi]; simp
          _ = modInv delta p.q * (delta * (ip p.M (J r) (Wref a) - Y a r)) -
              (p.q : Int) * (mInv * (ip p.M (J r) (Wref a) - Y a r)) := by
                rw [Int.sub_mul]; congr 1 <;> ac_rfl
          _ = modInv delta p.q * ((p.q : Int) * kd) -
              (p.q : Int) * (mInv * (ip p.M (J r) (Wref a) - Y a r)) := by rw [hkd]
          _ = (p.q : Int) * (modInv delta p.q * kd - mInv * (ip p.M (J r) (Wref a) - Y a r)) := by
                have cm1 : modInv delta p.q * ((p.q : Int) * kd) =
                    (p.q : Int) * (modInv delta p.q * kd) := by ac_rfl
                rw [cm1, ← Int.mul_sub]
      -- By `(V1)`, `|Y a r| ≤ p.bProj`, and `2 * p.bProj < p.q`, so `ctrMod p.q (ip p.M (J r) (Wref a)) = Y a r`!
      have hYa_b : -p.bProj ≤ Y a r ∧ Y a r ≤ p.bProj :=
        abs_le_of_sq_le (Y a r) p.bProj hbP
          (Int.le_trans (coord_sq_le_sq p.nProj (Y a) r hr) (hAnchor.1.1 a ha))
      obtain ⟨kc2, hkc2⟩ := ctrMod_dvd_sub p.q (ip p.M (J r) (Wref a))
      obtain ⟨kjy, hkjy⟩ := hdvd_jy
      have hdvd_ctr_y : (p.q : Int) ∣ (ctrMod p.q (ip p.M (J r) (Wref a)) - Y a r) :=
        ⟨kc2 + kjy, by rw [Int.mul_add]; omega⟩
      have hctr_b := ctrMod_two_mul_abs_lt p.q (ip p.M (J r) (Wref a)) hq3 hOdd
      have heq_cy := ctrMod_eq_of_dvd_sub p.q (ctrMod p.q (ip p.M (J r) (Wref a))) (Y a r)
        (by omega) hctr_b (by omega) hdvd_ctr_y
      unfold absModIpLeBool
      dsimp only
      rw [heq_cy]
      simp [hYa_b.1, hYa_b.2]
  · -- Outcome 1: `Wstar a ≠ Wref a` on `[0, p.M)` for some `a < p.K` -> `extracted_lift_unique_or_msis`!
    left
    obtain ⟨a, ha_not⟩ := Classical.not_forall.mp hAllEq
    obtain ⟨ha, hi_not⟩ := Classical.not_imp.mp ha_not
    let j := fam.jStar a
    let delta := fam.AlphaFork a a j - Alpha0 a j
    let wBar : Vec := fun i => fam.WFork a j i - W0 j i
    have hrd := hRowDiff a ha
    have huniq := extracted_lift_unique_or_msis p A (C a) delta (deltaRef a) wBar (wBarRef a)
      hq3 hOdd hBcol hDmax (fam.delta_bnd a ha) (hRefBnd a ha)
      (fam.delta_coprime a ha) (hRefCop a ha) hrd.2.1 (hRefAw a ha) hrd.1 (hRefNorm a ha)
    rcases huniq with heq | hmsis
    · exact False.elim (hi_not heq)
    · exact ⟨a, ha, hmsis⟩

/-- **Closed-World End-to-End DAG + Affine Gram Soundness (`closed_affine_gram_soundness`)**:
Composes:
1. Pre-`J` commitment pinning (`extracted_lift_unique_or_msis`, norm `≤ β_uniq`),
2. Closed-world modular projection bridge (`proj_hom_implies_small_or_badProj_or_msis`, bounded by
   `binary_mod_proj_tail_bound` `≤ K · 2^{-nProj}` with **zero** `hProjSound` premise!),
3. Affine denominator-clearing & MSIS extraction (`affine_gram_fold_soundness_or_msis`, bounded by
   `gram_zero_prob_theorem_2_1` `≤ ε_Gram`), and
4. Whole-DAG compiler soundness (`compileDag_sound_over_Z`),
reducing an accepting `ConeDag` proof directly to **boolean circuit satisfaction `evalDag dag env_a = true`
across every chunk `a < p.K`**! -/
theorem closed_affine_gram_soundness
    {numIn : Nat} (p : GramParams) (dag : ConeDag numIn p.M)
    (hWf : WfDag dag) (hDist : DistinctInputs dag)
    (A J : Mat) (C Y : Nat → Vec) (Gaff Alpha0 : Mat) (W0 : Nat → Vec)
    (fam : AffineRowRewindFamily p (compileDag dag).N (compileDag dag).L (compileDag dag).c
      A J C Y Gaff Alpha0 W0)
    (deltaRef : Nat → Int) (wBarRef : Nat → Vec)
    (hq3 : 3 ≤ p.q) (hOdd : p.q % 2 = 1) (hK : 1 ≤ p.K)
    (hBa : 0 < p.bAlpha) (hBcol : 0 ≤ bCol p)
    (hbP : 0 ≤ p.bProj) (h2bP : 2 * p.bProj < (p.q : Int))
    (hth : 0 < p.theta) (hDmax : 0 < p.deltaMax)
    (hNoWrapDenom : p.deltaMax * p.theta + 2 * bCol p < (p.q : Int))
    (hNoWrapCons : betaCons p < (p.q : Int))
    (hRefBnd : ∀ a, a < p.K → -p.deltaMax ≤ deltaRef a ∧ deltaRef a ≤ p.deltaMax)
    (hRefCop : ∀ a, a < p.K → Nat.gcd (deltaRef a).natAbs p.q = 1)
    (hRefAw : ∀ a, a < p.K → ∀ k, k < nSis p →
      ip p.M (A k) (wBarRef a) % (p.q : Int) = (deltaRef a * C a k) % (p.q : Int))
    (hRefNorm : ∀ a, a < p.K → sq p.M (wBarRef a) ≤ (2 * bCol p) * (2 * bCol p))
    (hAlpha0 : AlphaBounded p Alpha0)
    (hAnchor : AcceptAffineGram p (compileDag dag).N (compileDag dag).L (compileDag dag).c
      A J C Y Gaff Alpha0 W0) :
    let cc := compileDag dag
    let Wref : Nat → Vec := fun a => extractCenteredLift p.q (deltaRef a) (wBarRef a)
    let Wstar : Nat → Vec := extractAffineWitnessMatrix p fam
    let Vstar : Nat → Vec := fun a => affineWire p.M cc.L cc.c (Wstar a)
    let D : Mat := fun a b => ip cc.N (Vstar a) (Vstar b) - Gaff a b
    -- (1) Pre-J uniqueness MSIS collision (`≤ β_uniq`)
    (∃ a, a < p.K ∧
      let j := fam.jStar a
      let delta := fam.AlphaFork a a j - Alpha0 a j
      let wBar : Vec := fun i => fam.WFork a j i - W0 j i
      MSISCollisionLe p A (betaUniq p) (fun i => deltaRef a * wBar i - delta * wBarRef a i)) ∨
    -- (2) Post-Alpha consistency MSIS collision (`< β_cons`)
    (∃ j, j < p.tau ∧
      MSISCollisionLt p A (betaCons p) (fun i => W0 j i - sumR p.K (fun a => Wstar a i * Alpha0 a j))) ∨
    -- (3) Explicit finite bad-J projection event (`≤ K * 2^{-nProj}` by `binary_mod_proj_tail_bound`)
    BadProjEvent p Wref J ∨
    -- (4) Explicit finite bad-Alpha Gram event (`≤ epsGram(|S|, τ)` by `gram_zero_prob_theorem_2_1`)
    (IsSymm p.K D ∧ IsNonzeroMat p.K D ∧
      ∀ j1, j1 < p.tau → ∀ j2, j2 < p.tau →
        quadForm p.K D (fun a => Alpha0 a j1) (fun a => Alpha0 a j2) = 0) ∨
    -- (5) Validated ConeDag boolean witness opening across ALL `K` chunks!
    (∀ a, a < p.K →
      let env_a := envOfInputSlots dag (Wstar a)
      (∀ k, k < nSis p → ip p.M (A k) (Wstar a) % (p.q : Int) = C a k % (p.q : Int)) ∧
      (∀ i, i < p.M → (Wstar a i = 0 ∨ Wstar a i = 1)) ∧
      (∀ i, i < p.M → Wstar a i = witnessOfDag dag env_a i) ∧
      evalDag dag env_a = true) := by
  dsimp only
  let cc := compileDag dag
  have hbridge := proj_hom_implies_small_or_badProj_or_msis p cc.N cc.L cc.c A J C Y Gaff Alpha0 W0
    fam deltaRef wBarRef hq3 hOdd hbP h2bP hBcol (by omega) hRefBnd hRefCop hRefAw hRefNorm hAnchor
  rcases hbridge with hUniqMsis | hBadJ | hProjSmall
  · exact Or.inl hUniqMsis
  · exact Or.inr (Or.inr (Or.inl hBadJ))
  · have hAff := affine_gram_fold_soundness_or_msis p cc.N cc.L cc.c A J C Y Gaff Alpha0 W0
      fam (by omega) hK hBa hBcol hth hDmax hNoWrapDenom hNoWrapCons hAlpha0 hAnchor hProjSmall
    rcases hAff with hConsMsis | hBadAlpha | hExtracted
    · exact Or.inr (Or.inl hConsMsis)
    · exact Or.inr (Or.inr (Or.inr (Or.inl hBadAlpha)))
    · right; right; right; right
      intro a ha
      obtain ⟨hCommit_a, _, hRows_a⟩ := hExtracted a ha
      have hDag_a := compileDag_sound_over_Z dag hWf hDist (extractAffineWitnessMatrix p fam a) hRows_a
      exact ⟨hCommit_a, hDag_a.1, hDag_a.2.1, hDag_a.2.2.1⟩

set_option maxRecDepth 8192 in
/-- Kernel-verified concrete 128-bit closed-world error certificate (`K = 256, R = 256, |S| = 255, τ = 18`):
`K * 2^{-256} + (K / 255^18 + epsGram(255, 18)) < 2^{-128}`! -/
theorem closed_world_k256_r256_tau18_lt_2neg128 :
    Frac.ofDiv 256 (2 ^ 256) + romPerQueryGramError 256 255 18 < Frac.twoNeg 128 := by
  decide +kernel

/-! ## 3. Executable Byte-Level Verifier & Anchor-Transcript + Rewound-Fork Soundness -/

/-- Fixed 4-byte wire magic `"PCGF"` (`0x50, 0x43, 0x47, 0x46`) + version byte `0x01`. -/
def proofMagicBytes : List UInt8 :=
  [UInt8.ofNat 0x50, UInt8.ofNat 0x43, UInt8.ofNat 0x47, UInt8.ofNat 0x46, UInt8.ofNat 0x01]

/-- Encode a `Nat` into `w` little-endian bytes (`n < 256^w`). -/
def encodeNatLE : Nat → Nat → List UInt8
  | 0, _ => []
  | w + 1, n => UInt8.ofNat (n % 256) :: encodeNatLE w (n / 256)

/-- Decode `w` little-endian bytes from the front of `bs : List UInt8`, returning `(n, rest)`. -/
def decodeNatLE : Nat → List UInt8 → Option (Nat × List UInt8)
  | 0, bs => some (0, bs)
  | _ + 1, [] => none
  | w + 1, b :: bs =>
      match decodeNatLE w bs with
      | none => none
      | some (hi, rest) => some (b.toNat + 256 * hi, rest)

theorem decodeNatLE_lt : ∀ (w : Nat) (bs : List UInt8) (n : Nat) (rest : List UInt8),
    decodeNatLE w bs = some (n, rest) → n < 256 ^ w
  | 0, bs, n, rest, h => by
    simp only [decodeNatLE, Option.some.injEq, Prod.mk.injEq] at h
    have hn0 : n = 0 := h.1.symm
    subst hn0; decide
  | _ + 1, [], _, _, h => by simp [decodeNatLE] at h
  | w + 1, b :: bs, n, rest, h => by
    unfold decodeNatLE at h
    cases hd : decodeNatLE w bs with
    | none => rw [hd] at h; simp at h
    | some pair =>
      rcases pair with ⟨hi, rest'⟩
      rw [hd] at h
      simp only [Option.some.injEq, Prod.mk.injEq] at h
      have hhi := decodeNatLE_lt w bs hi rest' hd
      have hb : b.toNat < 256 := UInt8.toNat_lt b
      rw [← h.1, Nat.pow_succ]
      omega

theorem decodeNatLE_encodeNatLE_append :
    ∀ (w n : Nat) (rest : List UInt8),
      n < 256 ^ w →
      decodeNatLE w (encodeNatLE w n ++ rest) = some (n, rest)
  | 0, n, rest, hn => by
    have hn0 : n = 0 := by simp at hn; omega
    subst hn0
    rfl
  | w + 1, n, rest, hn => by
    simp only [encodeNatLE, List.cons_append, decodeNatLE]
    have hdiv : n / 256 < 256 ^ w := by
      rw [Nat.pow_succ] at hn
      omega
    rw [decodeNatLE_encodeNatLE_append w (n / 256) rest hdiv]
    simp only [Option.some.injEq, Prod.mk.injEq, and_true]
    have hmod_lt : n % 256 < 2 ^ 8 := by omega
    rw [UInt8.toNat_ofNat', Nat.mod_eq_of_lt hmod_lt]
    omega

/-- Canonical fixed-width signed integer encoding `(1 sign byte || 8-byte LE magnitude)`:
- `signByte = 0x00` for `0 ≤ x < 2^64`,
- `signByte = 0x01` for `-2^64 < x < 0` (**strictly `1 ≤ mag`**: negative zero `0x01 || 0` is
  canonically rejected!). -/
def encodeSigned64 (x : Int) : List UInt8 :=
  if 0 ≤ x then
    UInt8.ofNat 0 :: encodeNatLE 8 x.natAbs
  else
    UInt8.ofNat 1 :: encodeNatLE 8 x.natAbs

/-- Canonical fixed-width signed integer decoder:
rejects any sign byte `∉ {0, 1}` AND strictly rejects non-canonical negative zero (`sign = 1, mag = 0`)! -/
def decodeSigned64 (bs : List UInt8) : Option (Int × List UInt8) :=
  match bs with
  | [] => none
  | s :: rest0 =>
      match decodeNatLE 8 rest0 with
      | none => none
      | some (mag, rest) =>
          if s.toNat == 0 then
            some ((mag : Int), rest)
          else if s.toNat == 1 then
            if 1 ≤ mag then
              some (-(mag : Int), rest)
            else
              none
          else
            none

theorem decodeSigned64_encodeSigned64_append (x : Int) (rest : List UInt8)
    (hBnd : x.natAbs < 256 ^ 8) :
    decodeSigned64 (encodeSigned64 x ++ rest) = some (x, rest) := by
  unfold encodeSigned64 decodeSigned64
  by_cases hx : 0 ≤ x
  · simp only [hx, ↓reduceIte, List.cons_append]
    rw [decodeNatLE_encodeNatLE_append 8 x.natAbs rest hBnd]
    have hs0 : (UInt8.ofNat 0).toNat == 0 := by decide
    simp only [hs0, ↓reduceIte, Option.some.injEq, Prod.mk.injEq, and_true]
    exact Int.ofNat_natAbs_of_nonneg hx
  · simp only [hx, ↓reduceIte, List.cons_append]
    rw [decodeNatLE_encodeNatLE_append 8 x.natAbs rest hBnd]
    have hs0 : ((UInt8.ofNat 1).toNat == 0) = false := by decide
    have hs1 : ((UInt8.ofNat 1).toNat == 1) = true := by decide
    have hmag_pos : 1 ≤ x.natAbs := by
      cases x with
      | ofNat n => omega
      | negSucc n => simp [Int.natAbs]
    simp only [hs0, Bool.false_eq_true, ↓reduceIte, hs1, hmag_pos, Option.some.injEq,
      Prod.mk.injEq, and_true]
    cases x with
    | ofNat n => omega
    | negSucc n =>
      change -(((n + 1 : Nat)) : Int) = Int.negSucc n
      rw [Int.negSucc_eq]
      omega

/-- Encode an unsigned residue `0 ≤ r < q < 256^8` as 8 little-endian bytes. -/
def encodeResidue64 (q : Nat) (x : Int) : List UInt8 :=
  encodeNatLE 8 ((x % (q : Int)).toNat)

/-- Strict canonical residue decoder: decodes 8 LE bytes and **rejects out-of-range residues `≥ q`**! -/
def decodeResidue64 (q : Nat) (bs : List UInt8) : Option (Int × List UInt8) :=
  match decodeNatLE 8 bs with
  | none => none
  | some (r, rest) =>
      if r < q then some ((r : Int), rest) else none

theorem decodeResidue64_encodeResidue64_append (q : Nat) (x : Int) (rest : List UInt8)
    (hq_pos : 0 < q) (hq_lt : q ≤ 256 ^ 8) (hx : 0 ≤ x ∧ x < (q : Int)) :
    decodeResidue64 q (encodeResidue64 q x ++ rest) = some (x, rest) := by
  unfold encodeResidue64 decodeResidue64
  have hmod : x % (q : Int) = x := Int.emod_eq_of_lt hx.1 hx.2
  rw [hmod]
  have hlt_q : x.toNat < q := by omega
  have hlt_256 : x.toNat < 256 ^ 8 := by omega
  rw [decodeNatLE_encodeNatLE_append 8 x.toNat rest hlt_256]
  simp only [hlt_q, ↓reduceIte, Option.some.injEq, Prod.mk.injEq, and_true]
  omega

/-- Generic count-indexed list encoder `0 .. count - 1`. -/
def encodeSeqAux {α : Type} (enc : α → List UInt8) : List α → List UInt8
  | [] => []
  | x :: xs => enc x ++ encodeSeqAux enc xs

def decodeSeqAux {α : Type} (dec : List UInt8 → Option (α × List UInt8)) :
    Nat → List UInt8 → Option (List α × List UInt8)
  | 0, bs => some ([], bs)
  | k + 1, bs =>
      match dec bs with
      | none => none
      | some (x, rest1) =>
          match decodeSeqAux dec k rest1 with
          | none => none
          | some (xs, rest2) => some (x :: xs, rest2)

theorem decodeSeqAux_encodeSeqAux_append {α : Type}
    (enc : α → List UInt8) (dec : List UInt8 → Option (α × List UInt8)) :
    ∀ (xs : List α) (rest : List UInt8),
      (∀ x ∈ xs, ∀ tail : List UInt8, dec (enc x ++ tail) = some (x, tail)) →
      decodeSeqAux dec xs.length (encodeSeqAux enc xs ++ rest) = some (xs, rest)
  | [], rest, _ => rfl
  | x :: xs, rest, hElem => by
    simp only [List.length_cons, encodeSeqAux, List.append_assoc, decodeSeqAux]
    rw [hElem x (List.Mem.head xs) (encodeSeqAux enc xs ++ rest)]
    dsimp only
    rw [decodeSeqAux_encodeSeqAux_append enc dec xs rest (fun y hy => hElem y (List.Mem.tail x hy))]

theorem decodeSeqAux_length {α : Type} (dec : List UInt8 → Option (α × List UInt8)) :
    ∀ (k : Nat) (bs : List UInt8) (xs : List α) (rest : List UInt8),
      decodeSeqAux dec k bs = some (xs, rest) → xs.length = k
  | 0, _, xs, _, h => by
    simp only [decodeSeqAux, Option.some.injEq, Prod.mk.injEq] at h
    rw [← h.1]; rfl
  | k + 1, bs, xs, rest, h => by
    unfold decodeSeqAux at h
    cases hd1 : dec bs with
    | none => rw [hd1] at h; simp at h
    | some p1 =>
      rcases p1 with ⟨x, rest1⟩
      rw [hd1] at h
      dsimp only at h
      cases hd2 : decodeSeqAux dec k rest1 with
      | none => rw [hd2] at h; simp at h
      | some p2 =>
        rcases p2 with ⟨xs', rest2⟩
        rw [hd2] at h
        simp only [Option.some.injEq, Prod.mk.injEq] at h
        rw [← h.1, List.length_cons, decodeSeqAux_length dec k rest1 xs' rest2 hd2]

/-! ### Proof Wire Structure & Canonical Byte Codec (`encodeProofBytes`, `decodeProofBytes`) -/

/-- Wire-level proof object containing the two domain-separated outer roots `(u1, u2)`, commitments
`C`, projections `Y`, Gram matrix `G`, and folded witness `W'` as finite lists of canonical dimensions. -/
structure WireProof where
  u1 : Nat
  C_flat : List Int     -- length `K * nSis`, each in `[0, q)`
  Y_flat : List Int     -- length `K * nProj`
  u2 : Nat
  G_flat : List Int     -- length `K * K`
  W_flat : List Int     -- length `tau * M`
  deriving DecidableEq

/-- Convert `WireProof` arrays into functional `Mat` / `Nat → Vec` tables used by `AcceptAffineGram`. -/
def WireProof.C (p : GramParams) (wp : WireProof) (a k : Nat) : Int :=
  wp.C_flat.getD (a * nSis p + k) 0

def WireProof.Y (p : GramParams) (wp : WireProof) (a r : Nat) : Int :=
  wp.Y_flat.getD (a * p.nProj + r) 0

def WireProof.G (p : GramParams) (wp : WireProof) (a b : Nat) : Int :=
  wp.G_flat.getD (a * p.K + b) 0

def WireProof.W' (p : GramParams) (wp : WireProof) (j i : Nat) : Int :=
  wp.W_flat.getD (j * p.M + i) 0

/-- Encode parameter header tag `(M, K, tau, nSis, nProj, q)` (five 4-byte LE tags + 8-byte LE `q`)
so proofs from mismatched circuit dimensions or moduli are deterministically rejected at byte 5! -/
def encodeParamHeader (p : GramParams) : List UInt8 :=
  proofMagicBytes ++
  encodeNatLE 4 p.M ++
  encodeNatLE 4 p.K ++
  encodeNatLE 4 p.tau ++
  encodeNatLE 4 (nSis p) ++
  encodeNatLE 4 p.nProj ++
  encodeNatLE 8 p.q

/-- Canonical proof serializer `encodeProofBytes p wp : List UInt8`. -/
def encodeProofBytes (p : GramParams) (wp : WireProof) : List UInt8 :=
  encodeParamHeader p ++
  encodeNatLE 8 wp.u1 ++
  encodeSeqAux (encodeResidue64 p.q) wp.C_flat ++
  encodeSeqAux encodeSigned64 wp.Y_flat ++
  encodeNatLE 8 wp.u2 ++
  encodeSeqAux encodeSigned64 wp.G_flat ++
  encodeSeqAux encodeSigned64 wp.W_flat

/-- Strip an exact expected byte prefix `pref` from `bs`, returning `some rest` iff `pref` matches. -/
def stripPrefixBytes : List UInt8 → List UInt8 → Option (List UInt8)
  | [], bs => some bs
  | _ :: _, [] => none
  | p :: ps, b :: bs =>
      if p == b then stripPrefixBytes ps bs else none

theorem stripPrefixBytes_append : ∀ (pref rest : List UInt8),
    stripPrefixBytes pref (pref ++ rest) = some rest
  | [], _ => rfl
  | p :: ps, rest => by
    simp only [List.cons_append, stripPrefixBytes, beq_self_eq_true, ↓reduceIte]
    exact stripPrefixBytes_append ps rest

/-- Canonical proof deserializer `decodeProofBytes p bs : Option WireProof`:
1. Verifies exact magic bytes + parameter header `encodeParamHeader p`,
2. Decodes `u1`, `K * nSis` canonical `< q` commitment residues `C_flat`, `K * nProj` canonical
   signed integers `Y_flat`, `u2`, `K * K` canonical signed integers `G_flat`, and `tau * M`
   canonical signed integers `W_flat`,
3. **Strictly rejects ANY trailing bytes (`rest == []`)**! -/
def decodeProofBytes (p : GramParams) (bs : List UInt8) : Option WireProof :=
  match stripPrefixBytes (encodeParamHeader p) bs with
  | none => none
  | some r0 =>
    match decodeNatLE 8 r0 with
    | none => none
    | some (u1, r1) =>
      match decodeSeqAux (decodeResidue64 p.q) (p.K * nSis p) r1 with
      | none => none
      | some (cFlat, r2) =>
        match decodeSeqAux decodeSigned64 (p.K * p.nProj) r2 with
        | none => none
        | some (yFlat, r3) =>
          match decodeNatLE 8 r3 with
          | none => none
          | some (u2, r4) =>
            match decodeSeqAux decodeSigned64 (p.K * p.K) r4 with
            | none => none
            | some (gFlat, r5) =>
              match decodeSeqAux decodeSigned64 (p.tau * p.M) r5 with
              | none => none
              | some (wFlat, rest) =>
                  if rest.isEmpty then
                    some { u1 := u1, C_flat := cFlat, Y_flat := yFlat,
                           u2 := u2, G_flat := gFlat, W_flat := wFlat }
                  else
                    none

/-- Well-formedness predicate for a `WireProof` prior to serialization. -/
def ValidWireProofRanges (p : GramParams) (wp : WireProof) : Prop :=
  wp.u1 < 256 ^ 8 ∧
  wp.u2 < 256 ^ 8 ∧
  wp.C_flat.length = p.K * nSis p ∧
  wp.Y_flat.length = p.K * p.nProj ∧
  wp.G_flat.length = p.K * p.K ∧
  wp.W_flat.length = p.tau * p.M ∧
  (∀ x ∈ wp.C_flat, 0 ≤ x ∧ x < (p.q : Int)) ∧
  (∀ x ∈ wp.Y_flat, x.natAbs < 256 ^ 8) ∧
  (∀ x ∈ wp.G_flat, x.natAbs < 256 ^ 8) ∧
  (∀ x ∈ wp.W_flat, x.natAbs < 256 ^ 8)

/-- **Exact Canonical Byte Codec Roundtrip (`decode_encode_roundtrip`)**: -/
theorem decode_encode_roundtrip (p : GramParams) (wp : WireProof)
    (hq_pos : 0 < p.q) (hq_lt : p.q ≤ 256 ^ 8) (hValid : ValidWireProofRanges p wp) :
    decodeProofBytes p (encodeProofBytes p wp) = some wp := by
  rcases hValid with ⟨hu1, hu2, hlenC, hlenY, hlenG, hlenW, hC, hY, hG, hW⟩
  unfold encodeProofBytes decodeProofBytes
  simp only [List.append_assoc]
  rw [stripPrefixBytes_append]
  dsimp only
  rw [decodeNatLE_encodeNatLE_append 8 wp.u1 _ hu1]
  dsimp only
  rw [← hlenC, decodeSeqAux_encodeSeqAux_append (encodeResidue64 p.q) (decodeResidue64 p.q) wp.C_flat _
    (fun x hx tail => decodeResidue64_encodeResidue64_append p.q x tail hq_pos hq_lt (hC x hx))]
  dsimp only
  rw [← hlenY, decodeSeqAux_encodeSeqAux_append encodeSigned64 decodeSigned64 wp.Y_flat _
    (fun x hx tail => decodeSigned64_encodeSigned64_append x tail (hY x hx))]
  dsimp only
  rw [decodeNatLE_encodeNatLE_append 8 wp.u2 _ hu2]
  dsimp only
  have hW_nil : encodeSeqAux encodeSigned64 wp.W_flat = encodeSeqAux encodeSigned64 wp.W_flat ++ [] := by
    simp
  rw [← hlenG, decodeSeqAux_encodeSeqAux_append encodeSigned64 decodeSigned64 wp.G_flat _
    (fun x hx tail => decodeSigned64_encodeSigned64_append x tail (hG x hx))]
  dsimp only
  rw [hW_nil, ← hlenW, decodeSeqAux_encodeSeqAux_append encodeSigned64 decodeSigned64 wp.W_flat []
    (fun x hx tail => decodeSigned64_encodeSigned64_append x tail (hW x hx))]
  rfl

/-! ### Unbiased `INT8` (`[-127, 127]`) Byte Rejection Sampling (`int8_byte_rejection_unbiased`) -/

/-- Squeeze one raw byte `b : UInt8` into `Option Int`:
- `b.toNat ∈ {0, ..., 254}` maps to `some ((b.toNat : Int) - 127) ∈ [-127, 127]`,
- `b.toNat = 255` (`0xFF`) is rejected (`none`), eliminating modulo-255 bias completely! -/
def rejectSampleInt8Byte (b : UInt8) : Option Int :=
  if b.toNat < 255 then
    some ((b.toNat : Int) - 127)
  else
    none

/-- Count how many byte values `b ∈ [0..255]` satisfy predicate `P (UInt8.ofNat b)`. -/
def countByte256 (P : UInt8 → Bool) : Nat :=
  listSumNat ((List.range 256).map (fun n => if P (UInt8.ofNat n) then 1 else 0))

set_option maxRecDepth 8192 in
/-- **Exact Zero-Bias `INT8` Byte Rejection Sampling Theorem (`int8_byte_rejection_unbiased`)**:
1. Every accepted byte (`b.toNat < 255`) lands strictly inside `[-127, 127]`,
2. Every target challenge `v ∈ [-127, 127]` has a **unique** accepted preimage byte
   `b = UInt8.ofNat (v + 127).toNat` (`b.toNat < 255`), so the induced distribution over accepted
   bytes `0..254` is **identically uniform (`1 / 255` on every `v ∈ [-127, 127]`, zero bias!)**, and
3. Out of all `256` byte values `0..255`, **exactly `255`** are accepted and **exactly `1`** (`0xFF`)
   is rejected (`Frac.ofDiv 1 256` rejection probability per byte)! -/
theorem int8_byte_rejection_unbiased :
    -- (1) Range soundness
    (∀ b : UInt8, ∀ v : Int, rejectSampleInt8Byte b = some v → -127 ≤ v ∧ v ≤ 127) ∧
    -- (2) Exact unique preimage bijection on `[-127, 127]`
    (∀ v : Int, -127 ≤ v ∧ v ≤ 127 →
      let b := UInt8.ofNat (v + 127).toNat
      b.toNat < 255 ∧
      rejectSampleInt8Byte b = some v ∧
      (∀ b' : UInt8, rejectSampleInt8Byte b' = some v → b' = b)) ∧
    -- (3) Exact 256-byte acceptance/rejection counts (`255` accepted, `1` rejected = `1/256`)
    countByte256 (fun b => (rejectSampleInt8Byte b).isSome) = 255 ∧
    countByte256 (fun b => (rejectSampleInt8Byte b).isNone) = 1 ∧
    Frac.ofDiv (countByte256 (fun b => (rejectSampleInt8Byte b).isNone)) 256 = Frac.twoNeg 8 := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · intro b v h
    unfold rejectSampleInt8Byte at h
    by_cases hlt : b.toNat < 255
    · simp only [hlt, ↓reduceIte, Option.some.injEq] at h
      omega
    · simp [hlt] at h
  · intro v hv
    dsimp only
    let n := (v + 127).toNat
    have hn_lt255 : n < 255 := by dsimp only [n]; omega
    have hn_lt256 : n < 2 ^ 8 := by omega
    have htoNat : (UInt8.ofNat n).toNat = n := by
      rw [UInt8.toNat_ofNat', Nat.mod_eq_of_lt hn_lt256]
    refine ⟨by rw [htoNat]; exact hn_lt255, ?_, ?_⟩
    · unfold rejectSampleInt8Byte
      rw [htoNat]
      simp only [hn_lt255, ↓reduceIte, Option.some.injEq]
      dsimp only [n]; omega
    · intro b' hb'
      unfold rejectSampleInt8Byte at hb'
      by_cases hlt' : b'.toNat < 255
      · simp only [hlt', ↓reduceIte, Option.some.injEq] at hb'
        have heq_nat : b'.toNat = n := by dsimp only [n]; omega
        rw [← UInt8.ofNat_toNat (x := b'), heq_nat]
      · simp [hlt'] at hb'
  · decide +kernel
  · have hc1 : countByte256 (fun b => (rejectSampleInt8Byte b).isNone) = 1 := by decide +kernel
    exact hc1
  · have hc1 : countByte256 (fun b => (rejectSampleInt8Byte b).isNone) = 1 := by decide +kernel
    rw [hc1]; rfl

/-- Squeeze `need` unbiased `INT8` challenges from a raw byte stream using `rejectSampleInt8Byte`.
Returns `none` only if the byte stream runs out before `need` non-`0xFF` bytes are read. -/
def squeezeInt8Stream : Nat → List UInt8 → Option (List Int)
  | 0, _ => some []
  | _ + 1, [] => none
  | need + 1, b :: bs =>
      match rejectSampleInt8Byte b with
      | none => squeezeInt8Stream (need + 1) bs
      | some v =>
          match squeezeInt8Stream need bs with
          | none => none
          | some vs => some (v :: vs)

theorem squeezeInt8Stream_bounds :
    ∀ (stream : List UInt8) (need : Nat) (vs : List Int),
      squeezeInt8Stream need stream = some vs →
      vs.length = need ∧ (∀ v ∈ vs, -127 ≤ v ∧ v ≤ 127)
  | _, 0, vs, h => by
    simp only [squeezeInt8Stream, Option.some.injEq] at h
    subst h
    exact ⟨rfl, fun _ hm => by simp at hm⟩
  | [], _ + 1, _, h => by simp [squeezeInt8Stream] at h
  | b :: bs, need + 1, vs, h => by
    unfold squeezeInt8Stream at h
    cases hr : rejectSampleInt8Byte b with
    | none =>
      rw [hr] at h
      exact squeezeInt8Stream_bounds bs (need + 1) vs h
    | some v =>
      rw [hr] at h
      cases hs : squeezeInt8Stream need bs with
      | none => rw [hs] at h; simp at h
      | some tail =>
        rw [hs] at h
        simp only [Option.some.injEq] at h
        subst h
        obtain ⟨hlen, htail⟩ := squeezeInt8Stream_bounds bs need tail hs
        have hv := int8_byte_rejection_unbiased.1 b v hr
        refine ⟨by simp [hlen], ?_⟩
        intro x hx
        rcases List.mem_cons.mp hx with rfl | hmem
        · exact hv
        · exact htail x hmem

/-- Expand bytes into `need` binary `{0, 1}` entries (`bit b` of byte `b / 8`). -/
def expandBinaryStream (need : Nat) (stream : List UInt8) : Option (List Int) :=
  if need ≤ stream.length * 8 then
    some ((List.range need).map (fun idx =>
      let byteVal := (stream.getD (idx / 8) (UInt8.ofNat 0)).toNat
      if ((byteVal >>> (idx % 8)) &&& 1) == 1 then 1 else 0))
  else
    none

/-! ### Domain-Separated Two-Outer-Root Logged Random Oracle & Executable `verifyProofBytes` -/

/-- Domain-separation tags enforcing Theorem 1.1's exact two-outer-root quantifier order:
- `tagU1` (`0x01`): compresses `(pubBytes, C_bytes)` into outer root `u_1` **strictly pre-`J`**,
- `tagJ` (`0x02`): squeezes binary projection matrix `J` from `(pubBytes, u_1)`,
- `tagU2` (`0x03`): compresses `(pubBytes, u_1, Y_bytes, G_bytes)` into outer root `u_2`
  **strictly post-`J` and pre-`Alpha`**,
- `tagAlpha` (`0x04`): squeezes `INT8` challenge matrix `Alpha` via unbiased byte rejection
  sampling from `(pubBytes, u_1, u_2)`. -/
inductive OracleTag where
  | tagU1
  | tagJ
  | tagU2
  | tagAlpha
  deriving DecidableEq

/-- Logged Random Oracle modeled by explicit hash functions `hashRoot : OracleTag → List UInt8 → Nat`
(`u_1, u_2 < 256^8`) and `expandBytes : OracleTag → List UInt8 → List UInt8` (XOF byte stream). -/
structure LoggedRO where
  hashRoot : OracleTag → List UInt8 → Nat
  expandBytes : OracleTag → List UInt8 → List UInt8

/-- Derive `u_1` input payload `(pubBytes || C_bytes)` (**strictly pre-`J`**). -/
def u1Payload (p : GramParams) (pubBytes : List UInt8) (wp : WireProof) : List UInt8 :=
  pubBytes ++ encodeSeqAux (encodeResidue64 p.q) wp.C_flat

/-- Derive `J` XOF input payload `(pubBytes || encodeNatLE 8 u1)`. -/
def jPayload (pubBytes : List UInt8) (u1 : Nat) : List UInt8 :=
  pubBytes ++ encodeNatLE 8 u1

/-- Derive `u_2` input payload `(pubBytes || u1 || Y_bytes || G_bytes)` (**strictly post-`J`, pre-`Alpha`**). -/
def u2Payload (pubBytes : List UInt8) (wp : WireProof) : List UInt8 :=
  pubBytes ++ encodeNatLE 8 wp.u1 ++
  encodeSeqAux encodeSigned64 wp.Y_flat ++
  encodeSeqAux encodeSigned64 wp.G_flat

/-- Derive `Alpha` XOF input payload `(pubBytes || u1 || u2)` (**strictly post-`u2`**). -/
def alphaPayload (pubBytes : List UInt8) (u1 u2 : Nat) : List UInt8 :=
  pubBytes ++ encodeNatLE 8 u1 ++ encodeNatLE 8 u2

/-- Derive binary projection matrix `J : Mat` (`{0, 1}^{nProj × M}`) from `ro`. -/
def deriveJFromRO (p : GramParams) (ro : LoggedRO) (pubBytes : List UInt8) (u1 : Nat) : Option Mat :=
  match expandBinaryStream (p.nProj * p.M) (ro.expandBytes .tagJ (jPayload pubBytes u1)) with
  | none => none
  | some bits =>
      some (fun r i => bits.getD (r * p.M + i) 0)

/-- Derive `INT8` challenge matrix `Alpha : Mat` (`[-127, 127]^{K × tau}`) from `ro` via unbiased
byte rejection sampling (`0..254 ↦ [-127, 127]`, `255` rejected). -/
def deriveAlphaFromRO (p : GramParams) (ro : LoggedRO) (pubBytes : List UInt8) (u1 u2 : Nat) :
    Option Mat :=
  match squeezeInt8Stream (p.K * p.tau) (ro.expandBytes .tagAlpha (alphaPayload pubBytes u1 u2)) with
  | none => none
  | some vals =>
      some (fun a j => vals.getD (a * p.tau + j) 0)

/-- Executable `Bool` check for `AcceptAffineGram p cc.N cc.L cc.c A J C Y Gaff Alpha W'`. -/
def checkAffineGramBool (p : GramParams) (cc : CompiledAffineCone) (A J : Mat)
    (C Y : Nat → Vec) (Gaff Alpha : Mat) (W' : Nat → Vec) : Bool :=
  let v1 := allRangeBool p.K (fun a => decide (sq p.nProj (Y a) ≤ p.bProj * p.bProj))
  let v2 := allRangeBool p.K (fun a => allRangeBool p.K (fun b => decide (Gaff a b = Gaff b a)))
  let v3 := allRangeBool p.tau (fun j => decide (sq p.M (W' j) ≤ bCol p * bCol p))
  let v4 := allRangeBool (nSis p) (fun k => allRangeBool p.tau (fun j =>
    decide (ip p.M (A k) (W' j) % (p.q : Int) = sumR p.K (fun a => C a k * Alpha a j) % (p.q : Int))))
  let v5 := allRangeBool p.nProj (fun r => allRangeBool p.tau (fun j =>
    decide (ip p.M (J r) (W' j) % (p.q : Int) = sumR p.K (fun a => Y a r * Alpha a j) % (p.q : Int))))
  let v6 := allRangeBool p.tau (fun j =>
    decide (sumR cc.N (fun r => foldedAffineWire p.M p.K cc.L cc.c Alpha W' j r) =
            sumR p.K (fun a => Gaff a a * Alpha a j)))
  let v7 := allRangeBool p.tau (fun j1 => allRangeBool p.tau (fun j2 =>
    decide (ip cc.N (foldedAffineWire p.M p.K cc.L cc.c Alpha W' j1)
                    (foldedAffineWire p.M p.K cc.L cc.c Alpha W' j2) =
            sumR p.K (fun a => sumR p.K (fun b => Alpha a j1 * (Gaff a b * Alpha b j2))))))
  v1 && v2 && v3 && v4 && v5 && v6 && v7

theorem checkAffineGramBool_eq_true_iff (p : GramParams) (cc : CompiledAffineCone) (A J : Mat)
    (C Y : Nat → Vec) (Gaff Alpha : Mat) (W' : Nat → Vec) :
    checkAffineGramBool p cc A J C Y Gaff Alpha W' = true ↔
      AcceptAffineGram p cc.N cc.L cc.c A J C Y Gaff Alpha W' := by
  unfold checkAffineGramBool AcceptAffineGram AcceptAffineV1ToV6
    AcceptV1 AcceptV2 IsSymm AcceptV3 AcceptV4 AcceptV5 AcceptAffineV6 AcceptAffineV7
  simp only [Bool.and_eq_true, allRangeBool_eq_true_iff, decide_eq_true_eq]
  constructor
  · rintro ⟨⟨⟨⟨⟨⟨h1, h2⟩, h3⟩, h4⟩, h5⟩, h6⟩, h7⟩
    refine ⟨⟨h1, ?_, h3, ?_, ?_, h6⟩, ?_⟩
    · intro a b ha hb; exact h2 a ha b hb
    · intro k hk j hj; exact h4 k hk j hj
    · intro r hr j hj; exact h5 r hr j hj
    · intro j1 hj1 j2 hj2; exact h7 j1 hj1 j2 hj2
  · rintro ⟨⟨h1, h2, h3, h4, h5, h6⟩, h7⟩
    refine ⟨⟨⟨⟨⟨⟨h1, ?_⟩, h3⟩, ?_⟩, ?_⟩, h6⟩, ?_⟩
    · intro a ha b hb; exact h2 a b ha hb
    · intro k hk j hj; exact h4 k hk j hj
    · intro r hr j hj; exact h5 r hr j hj
    · intro j1 hj1 j2 hj2; exact h7 j1 hj1 j2 hj2

/-- **Executable End-to-End Byte-Level Verifier (`verifyProofBytes`)**:
Parses `proofBytes` canonically (rejecting non-canonical integers, out-of-range residues, header
mismatches, and any trailing bytes), enforces two-outer-root commitments `u_1` (pre-`J`) and `u_2`
(post-`J` pre-`Alpha`), squeezes `J` and unbiased `INT8` `Alpha` from `ro`, and checks all seven
affine positive-cone Gram equations `(V1)–(V7_aff)`! -/
def verifyProofBytes {numIn : Nat} (p : GramParams) (dag : ConeDag numIn p.M) (A : Mat)
    (ro : LoggedRO) (pubBytes proofBytes : List UInt8) : Bool :=
  match decodeProofBytes p proofBytes with
  | none => false
  | some wp =>
      if wp.u1 == ro.hashRoot .tagU1 (u1Payload p pubBytes wp) then
        match deriveJFromRO p ro pubBytes wp.u1 with
        | none => false
        | some J =>
            if wp.u2 == ro.hashRoot .tagU2 (u2Payload pubBytes wp) then
              match deriveAlphaFromRO p ro pubBytes wp.u1 wp.u2 with
              | none => false
              | some Alpha =>
                  checkAffineGramBool p (compileDag dag) A J
                    (wp.C p) (wp.Y p) (wp.G p) Alpha (wp.W' p)
            else
              false
      else
        false

/-! ### Executable Prover (`proveBytes`) & Section 3 Theorems -/

/-- Flatten a 2D table `f : Nat → Nat → Int` of dimensions `rows × cols` in row-major order. -/
def flattenTable (rows cols : Nat) (f : Nat → Nat → Int) : List Int :=
  (List.range (rows * cols)).map (fun idx => f (idx / cols) (idx % cols))

theorem flattenTable_length (rows cols : Nat) (f : Nat → Nat → Int) :
    (flattenTable rows cols f).length = rows * cols := by
  simp [flattenTable]

private theorem list_getD_map_range (n idx : Nat) (g : Nat → Int) (hidx : idx < n) :
    ((List.range n).map g).getD idx 0 = g idx := by
  have hlen : idx < ((List.range n).map g).length := by simp [hidx]
  rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hlen]
  simp

theorem flattenTable_getD (rows cols r c : Nat) (f : Nat → Nat → Int)
    (hr : r < rows) (hc : c < cols) :
    (flattenTable rows cols f).getD (r * cols + c) 0 = f r c := by
  unfold flattenTable
  have hcols_pos : 0 < cols := by omega
  have hlt : r * cols + c < rows * cols := by
    have h1 : r + 1 ≤ rows := by omega
    calc r * cols + c
        < r * cols + cols := by omega
      _ = (r + 1) * cols := by rw [Nat.add_mul, Nat.one_mul]
      _ ≤ rows * cols := Nat.mul_le_mul_right cols h1
  rw [list_getD_map_range (rows * cols) (r * cols + c) _ hlt]
  have hdiv : (r * cols + c) / cols = r := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ hcols_pos, Nat.div_eq_of_lt hc, Nat.zero_add]
  have hmod : (r * cols + c) % cols = c := by
    rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hc]
  rw [hdiv, hmod]

/-- Executable byte-level Fiat–Shamir prover generating `(wp, encodeProofBytes p wp)` for `K`
boolean input environments `envs : Nat → (Nat → Bool)`. -/
def proveBytes {numIn : Nat} (p : GramParams) (dag : ConeDag numIn p.M) (A : Mat)
    (ro : LoggedRO) (pubBytes : List UInt8) (envs : Nat → (Nat → Bool)) : Option (List UInt8) :=
  let cc := compileDag dag
  let W : Nat → Vec := fun a => witnessOfDag dag (envs a)
  let C := honestCommit p A W
  let cFlat := flattenTable p.K (nSis p) C
  let wpPre : WireProof :=
    { u1 := 0, C_flat := cFlat, Y_flat := [], u2 := 0, G_flat := [], W_flat := [] }
  let u1 := ro.hashRoot .tagU1 (u1Payload p pubBytes wpPre)
  match deriveJFromRO p ro pubBytes u1 with
  | none => none
  | some J =>
      let Y := honestProj p J W
      let Gaff : Mat := fun a b => ip cc.N (affineWire p.M cc.L cc.c (W a))
                                           (affineWire p.M cc.L cc.c (W b))
      let yFlat := flattenTable p.K p.nProj Y
      let gFlat := flattenTable p.K p.K Gaff
      let wpMid : WireProof :=
        { u1 := u1, C_flat := cFlat, Y_flat := yFlat, u2 := 0, G_flat := gFlat, W_flat := [] }
      let u2 := ro.hashRoot .tagU2 (u2Payload pubBytes wpMid)
      match deriveAlphaFromRO p ro pubBytes u1 u2 with
      | none => none
      | some Alpha =>
          let W' := honestFold p W Alpha
          let wFlat := flattenTable p.tau p.M W'
          let wp : WireProof :=
            { u1 := u1, C_flat := cFlat, Y_flat := yFlat,
              u2 := u2, G_flat := gFlat, W_flat := wFlat }
          some (encodeProofBytes p wp)

/-! ### Parser Non-Malleability: Trailing Bytes, Non-Canonical Zero, & Out-of-Range Residue Rejection -/

private theorem decodeNatLE_append_extra : ∀ (w : Nat) (bs extra : List UInt8) (n : Nat) (r : List UInt8),
    decodeNatLE w bs = some (n, r) →
    decodeNatLE w (bs ++ extra) = some (n, r ++ extra)
  | 0, bs, extra, n, r, h => by
    simp only [decodeNatLE, Option.some.injEq, Prod.mk.injEq] at h
    rw [← h.1, ← h.2]; rfl
  | _ + 1, [], _, _, _, h => by simp [decodeNatLE] at h
  | w + 1, b :: bs, extra, n, r, h => by
    simp only [List.cons_append, decodeNatLE] at h ⊢
    cases hd : decodeNatLE w bs with
    | none => rw [hd] at h; simp at h
    | some pr =>
      rcases pr with ⟨hi, r'⟩
      rw [hd] at h
      simp only [Option.some.injEq, Prod.mk.injEq] at h
      rw [decodeNatLE_append_extra w bs extra hi r' hd, ← h.1, ← h.2]

private theorem decodeResidue64_append_extra (q : Nat) (bs extra : List UInt8) (x : Int) (r : List UInt8)
    (h : decodeResidue64 q bs = some (x, r)) :
    decodeResidue64 q (bs ++ extra) = some (x, r ++ extra) := by
  unfold decodeResidue64 at h ⊢
  cases hd : decodeNatLE 8 bs with
  | none => rw [hd] at h; simp at h
  | some pr =>
    rcases pr with ⟨v, r'⟩
    rw [hd] at h
    rw [decodeNatLE_append_extra 8 bs extra v r' hd]
    dsimp only at h ⊢
    by_cases hlt : v < q
    · simp only [hlt, ↓reduceIte, Option.some.injEq, Prod.mk.injEq] at h ⊢
      exact ⟨h.1, by rw [h.2]⟩
    · simp [hlt] at h

private theorem decodeSigned64_append_extra (bs extra : List UInt8) (x : Int) (r : List UInt8)
    (h : decodeSigned64 bs = some (x, r)) :
    decodeSigned64 (bs ++ extra) = some (x, r ++ extra) := by
  cases bs with
  | nil => simp [decodeSigned64] at h
  | cons s rest0 =>
    simp only [List.cons_append, decodeSigned64] at h ⊢
    cases hd : decodeNatLE 8 rest0 with
    | none => rw [hd] at h; simp at h
    | some pr =>
      rcases pr with ⟨mag, r'⟩
      rw [hd] at h
      rw [decodeNatLE_append_extra 8 rest0 extra mag r' hd]
      dsimp only at h ⊢
      by_cases hs0 : (s.toNat == 0) = true
      · simp only [hs0, ↓reduceIte, Option.some.injEq, Prod.mk.injEq] at h ⊢
        exact ⟨h.1, by rw [h.2]⟩
      · simp only [hs0, Bool.false_eq_true, ↓reduceIte] at h ⊢
        by_cases hs1 : (s.toNat == 1) = true
        · simp only [hs1, ↓reduceIte] at h ⊢
          by_cases hm1 : 1 ≤ mag
          · simp only [hm1, ↓reduceIte, Option.some.injEq, Prod.mk.injEq] at h ⊢
            exact ⟨h.1, by rw [h.2]⟩
          · simp [hm1] at h
        · simp [hs1] at h

private theorem decodeSeqAux_append_extra {α : Type}
    (dec : List UInt8 → Option (α × List UInt8))
    (hdec : ∀ bs extra x r, dec bs = some (x, r) → dec (bs ++ extra) = some (x, r ++ extra)) :
    ∀ (k : Nat) (bs extra : List UInt8) (xs : List α) (r : List UInt8),
      decodeSeqAux dec k bs = some (xs, r) →
      decodeSeqAux dec k (bs ++ extra) = some (xs, r ++ extra)
  | 0, bs, extra, xs, r, h => by
    simp only [decodeSeqAux, Option.some.injEq, Prod.mk.injEq] at h
    rw [← h.1, ← h.2]; rfl
  | k + 1, bs, extra, xs, r, h => by
    unfold decodeSeqAux at h ⊢
    cases hd1 : dec bs with
    | none => rw [hd1] at h; simp at h
    | some p1 =>
      rcases p1 with ⟨x, r1⟩
      rw [hd1] at h
      rw [hdec bs extra x r1 hd1]
      dsimp only at h ⊢
      cases hd2 : decodeSeqAux dec k r1 with
      | none => rw [hd2] at h; simp at h
      | some p2 =>
        rcases p2 with ⟨xs', r2⟩
        rw [hd2] at h
        simp only [Option.some.injEq, Prod.mk.injEq] at h
        rw [decodeSeqAux_append_extra dec hdec k r1 extra xs' r2 hd2, ← h.1, ← h.2]

private theorem stripPrefixBytes_some_append : ∀ (pref bs rest : List UInt8),
    stripPrefixBytes pref bs = some rest →
    ∀ extra, stripPrefixBytes pref (bs ++ extra) = some (rest ++ extra)
  | [], bs, rest, h, extra => by
    simp only [stripPrefixBytes, Option.some.injEq] at h
    subst h; rfl
  | _ :: _, [], _, h, _ => by simp [stripPrefixBytes] at h
  | p :: ps, b :: bs, rest, h, extra => by
    simp only [List.cons_append, stripPrefixBytes] at h ⊢
    by_cases hpb : (p == b) = true
    · simp only [hpb, ↓reduceIte] at h ⊢
      exact stripPrefixBytes_some_append ps bs rest h extra
    · simp [hpb] at h

/-- **Strict Byte-Level Parser Non-Malleability (`verifyProofBytes_rejects_trailing_and_noncanonical`)**:
1. Appending **any** non-empty trailing byte list `extra ≠ []` to ANY valid proof `bs` causes
   `decodeProofBytes` to return `none` and `verifyProofBytes` to return `false`!
2. Non-canonical negative zero (`0x01 :: [0,0,0,0,0,0,0,0]`) is strictly rejected by `decodeSigned64`.
3. Out-of-range commitment residues `r ≥ q` (`q < 256^8`) are strictly rejected by `decodeResidue64`. -/
theorem verifyProofBytes_rejects_trailing_and_noncanonical
    {numIn : Nat} (p : GramParams) (dag : ConeDag numIn p.M) (A : Mat)
    (ro : LoggedRO) (pubBytes : List UInt8) :
    -- (1) Trailing bytes strictly rejected
    (∀ (bs extra : List UInt8) (wp : WireProof),
      decodeProofBytes p bs = some wp → extra ≠ [] →
      decodeProofBytes p (bs ++ extra) = none ∧
      verifyProofBytes p dag A ro pubBytes (bs ++ extra) = false) ∧
    -- (2) Non-canonical negative zero strictly rejected
    (∀ tail : List UInt8,
      decodeSigned64 (UInt8.ofNat 1 :: encodeNatLE 8 0 ++ tail) = none) ∧
    -- (3) Out-of-range commitment residue `r ≥ q` strictly rejected
    (∀ (r : Nat) (tail : List UInt8), p.q ≤ r → r < 256 ^ 8 →
      decodeResidue64 p.q (encodeNatLE 8 r ++ tail) = none) := by
  refine ⟨?_, ?_, ?_⟩
  · intro bs extra wp hdec hextra
    have hnone : decodeProofBytes p (bs ++ extra) = none := by
      unfold decodeProofBytes at hdec ⊢
      cases hs : stripPrefixBytes (encodeParamHeader p) bs with
      | none => rw [hs] at hdec; simp at hdec
      | some r0 =>
        rw [hs] at hdec
        rw [stripPrefixBytes_some_append _ bs r0 hs extra]
        dsimp only at hdec ⊢
        cases hu1 : decodeNatLE 8 r0 with
        | none => rw [hu1] at hdec; simp at hdec
        | some pu1 =>
          rcases pu1 with ⟨u1, r1⟩
          rw [hu1] at hdec
          rw [decodeNatLE_append_extra 8 r0 extra u1 r1 hu1]
          dsimp only at hdec ⊢
          cases hc : decodeSeqAux (decodeResidue64 p.q) (p.K * nSis p) r1 with
          | none => rw [hc] at hdec; simp at hdec
          | some pc =>
            rcases pc with ⟨cFlat, r2⟩
            rw [hc] at hdec
            rw [decodeSeqAux_append_extra (decodeResidue64 p.q)
              (decodeResidue64_append_extra p.q) _ r1 extra cFlat r2 hc]
            dsimp only at hdec ⊢
            cases hy : decodeSeqAux decodeSigned64 (p.K * p.nProj) r2 with
            | none => rw [hy] at hdec; simp at hdec
            | some py =>
              rcases py with ⟨yFlat, r3⟩
              rw [hy] at hdec
              rw [decodeSeqAux_append_extra decodeSigned64 decodeSigned64_append_extra _ r2 extra yFlat r3 hy]
              dsimp only at hdec ⊢
              cases hu2 : decodeNatLE 8 r3 with
              | none => rw [hu2] at hdec; simp at hdec
              | some pu2 =>
                rcases pu2 with ⟨u2, r4⟩
                rw [hu2] at hdec
                rw [decodeNatLE_append_extra 8 r3 extra u2 r4 hu2]
                dsimp only at hdec ⊢
                cases hg : decodeSeqAux decodeSigned64 (p.K * p.K) r4 with
                | none => rw [hg] at hdec; simp at hdec
                | some pg =>
                  rcases pg with ⟨gFlat, r5⟩
                  rw [hg] at hdec
                  rw [decodeSeqAux_append_extra decodeSigned64 decodeSigned64_append_extra _ r4 extra gFlat r5 hg]
                  dsimp only at hdec ⊢
                  cases hw : decodeSeqAux decodeSigned64 (p.tau * p.M) r5 with
                  | none => rw [hw] at hdec; simp at hdec
                  | some pw =>
                    rcases pw with ⟨wFlat, rest⟩
                    rw [hw] at hdec
                    rw [decodeSeqAux_append_extra decodeSigned64 decodeSigned64_append_extra _ r5 extra wFlat rest hw]
                    dsimp only at hdec ⊢
                    by_cases hemp : rest.isEmpty = true
                    · have hrest_nil : rest = [] := List.isEmpty_iff.mp hemp
                      subst hrest_nil
                      simp only [List.nil_append]
                      cases extra with
                      | nil => exact False.elim (hextra rfl)
                      | cons _ _ => rfl
                    · simp [hemp] at hdec
    refine ⟨hnone, ?_⟩
    unfold verifyProofBytes
    rw [hnone]
  · intro tail
    change (match decodeNatLE 8 (encodeNatLE 8 0 ++ tail) with
      | none => none
      | some (mag, rest) =>
          if (UInt8.ofNat 1).toNat == 0 then some ((mag : Int), rest)
          else if (UInt8.ofNat 1).toNat == 1 then if 1 ≤ mag then some (-(mag : Int), rest) else none
          else none) = none
    rw [decodeNatLE_encodeNatLE_append 8 0 tail (by decide)]
    rfl
  · intro r tail hge hlt
    unfold decodeResidue64
    rw [decodeNatLE_encodeNatLE_append 8 r tail hlt]
    have hnot : ¬ (r < p.q) := by omega
    simp [hnot]

/-- **Byte-Level Honest Prover Completeness (`verifyProofBytes_honest_accepts`)**:
Whenever every chunk `a < p.K` satisfies `evalDag dag (envs a) = true`, the parameter bounds fit
inside 64-bit canonical integers, `ro.hashRoot` outputs 64-bit roots `< 256^8`, and `ro.expandBytes`
supplies enough bytes for `deriveJFromRO` and `deriveAlphaFromRO` (`bAlpha = 127`), `proveBytes`
produces `some proofBytes` AND `verifyProofBytes p dag A ro pubBytes proofBytes = true` (**zero
completeness error**)! -/
theorem verifyProofBytes_honest_accepts
    {numIn : Nat} (p : GramParams) (dag : ConeDag numIn p.M) (hWf : WfDag dag)
    (A : Mat) (ro : LoggedRO) (pubBytes : List UInt8) (envs : Nat → (Nat → Bool))
    (hq_pos : 0 < p.q) (hq_lt : p.q ≤ 256 ^ 8)
    (hBa : p.bAlpha = 127) (hb0 : 0 ≤ p.beta0)
    (hBproj_lt : p.bProj.natAbs < 256 ^ 8)
    (hG_lt : ((compileDag dag).N : Int).natAbs < 256 ^ 8)
    (hBcol_lt : (bCol p).natAbs < 256 ^ 8)
    (hHashLt : ∀ tag payload, ro.hashRoot tag payload < 256 ^ 8)
    (hEval : ∀ a, a < p.K → evalDag dag (envs a) = true)
    (hNorm : ∀ a, a < p.K → sq p.M (witnessOfDag dag (envs a)) ≤ p.beta0 * p.beta0)
    (J : Mat)
    (hJ : deriveJFromRO p ro pubBytes
      (ro.hashRoot .tagU1 (u1Payload p pubBytes
        { u1 := 0, C_flat := flattenTable p.K (nSis p) (honestCommit p A (fun a => witnessOfDag dag (envs a))),
          Y_flat := [], u2 := 0, G_flat := [], W_flat := [] })) = some J)
    (hProjNorm : ∀ a, a < p.K → sq p.nProj (honestProj p J (fun a' => witnessOfDag dag (envs a')) a) ≤ p.bProj * p.bProj)
    (Alpha : Mat)
    (hAlpha :
      let cc := compileDag dag
      let W : Nat → Vec := fun a => witnessOfDag dag (envs a)
      let cFlat := flattenTable p.K (nSis p) (honestCommit p A W)
      let u1 := ro.hashRoot .tagU1 (u1Payload p pubBytes
        { u1 := 0, C_flat := cFlat, Y_flat := [], u2 := 0, G_flat := [], W_flat := [] })
      let Gaff : Mat := fun a b => ip cc.N (affineWire p.M cc.L cc.c (W a))
                                           (affineWire p.M cc.L cc.c (W b))
      let u2 := ro.hashRoot .tagU2 (u2Payload pubBytes
        { u1 := u1, C_flat := cFlat, Y_flat := flattenTable p.K p.nProj (honestProj p J W),
          u2 := 0, G_flat := flattenTable p.K p.K Gaff, W_flat := [] })
      deriveAlphaFromRO p ro pubBytes u1 u2 = some Alpha) :
    ∃ proofBytes : List UInt8,
      proveBytes p dag A ro pubBytes envs = some proofBytes ∧
      verifyProofBytes p dag A ro pubBytes proofBytes = true := by
  let cc := compileDag dag
  let W : Nat → Vec := fun a => witnessOfDag dag (envs a)
  let C := honestCommit p A W
  let cFlat := flattenTable p.K (nSis p) C
  let u1 := ro.hashRoot .tagU1 (u1Payload p pubBytes
    { u1 := 0, C_flat := cFlat, Y_flat := [], u2 := 0, G_flat := [], W_flat := [] })
  let Y := honestProj p J W
  let Gaff : Mat := fun a b => ip cc.N (affineWire p.M cc.L cc.c (W a))
                                       (affineWire p.M cc.L cc.c (W b))
  let yFlat := flattenTable p.K p.nProj Y
  let gFlat := flattenTable p.K p.K Gaff
  let u2 := ro.hashRoot .tagU2 (u2Payload pubBytes
    { u1 := u1, C_flat := cFlat, Y_flat := yFlat, u2 := 0, G_flat := gFlat, W_flat := [] })
  let W' := honestFold p W Alpha
  let wFlat := flattenTable p.tau p.M W'
  let wp : WireProof :=
    { u1 := u1, C_flat := cFlat, Y_flat := yFlat, u2 := u2, G_flat := gFlat, W_flat := wFlat }
  refine ⟨encodeProofBytes p wp, ?_, ?_⟩
  · unfold proveBytes
    dsimp only at hJ hAlpha ⊢
    rw [hJ]
    dsimp only
    rw [hAlpha]
  · -- Prove `AlphaBounded p Alpha` from `squeezeInt8Stream_bounds`!
    have hAlpha_keep := hAlpha
    have hAlphaBnd : AlphaBounded p Alpha := by
      dsimp only at hAlpha_keep
      unfold deriveAlphaFromRO at hAlpha_keep
      cases hs : squeezeInt8Stream (p.K * p.tau)
          (ro.expandBytes .tagAlpha (alphaPayload pubBytes u1 u2)) with
      | none => rw [hs] at hAlpha_keep; simp at hAlpha_keep
      | some vals =>
        rw [hs] at hAlpha_keep
        simp only [Option.some.injEq] at hAlpha_keep
        obtain ⟨hlen, hbnds⟩ := squeezeInt8Stream_bounds _ _ vals hs
        rw [← hAlpha_keep]
        unfold AlphaBounded
        rw [hBa]
        intro a ha j hj
        have hidx : a * p.tau + j < vals.length := by
          rw [hlen]
          have ha1 : a + 1 ≤ p.K := by omega
          calc a * p.tau + j
              < a * p.tau + p.tau := by omega
            _ = (a + 1) * p.tau := by rw [Nat.add_mul, Nat.one_mul]
            _ ≤ p.K * p.tau := Nat.mul_le_mul_right p.tau ha1
        exact hbnds _ (getD_mem_of_lt vals 0 (a * p.tau + j) hidx)
    -- Prove `ValidWireProofRanges p wp` so `decode_encode_roundtrip` fires!
    have hWireBits : ∀ a, a < p.K → ∀ r, r < cc.N →
        affineWire p.M cc.L cc.c (W a) r = 0 ∨ affineWire p.M cc.L cc.c (W a) r = 1 :=
      fun a ha => (compileDag_complete dag hWf (envs a) (hEval a ha)).2
    have hHonestAcc := honest_affine_gram_fold_complete p cc.N cc.L cc.c A J W Alpha
      hq_pos (by omega) hb0 hAlphaBnd hWireBits hNorm hProjNorm
    have hnatAbs_le_of_sq : ∀ (x B : Int), x * x ≤ B * B → x.natAbs ≤ B.natAbs := by
      intro x B hsq
      have hcast : ∀ z : Int, ((z.natAbs * z.natAbs : Nat) : Int) = z * z := by
        intro z
        cases z with
        | ofNat n => simp [Int.natAbs]
        | negSucc n =>
          change (((n + 1) * (n + 1) : Nat) : Int) = Int.negSucc n * Int.negSucc n
          rw [Int.negSucc_eq]
          simp only [Int.natCast_mul, Int.natCast_add]
          have : ((1 : Nat) : Int) = 1 := rfl
          rw [this, Int.neg_mul, Int.mul_neg, Int.neg_neg]
      have hnat_sq : x.natAbs * x.natAbs ≤ B.natAbs * B.natAbs := by
        have hc : ((x.natAbs * x.natAbs : Nat) : Int) ≤ ((B.natAbs * B.natAbs : Nat) : Int) := by
          rw [hcast x, hcast B]; exact hsq
        exact Int.ofNat_le.mp hc
      by_cases hle : x.natAbs ≤ B.natAbs
      · exact hle
      · have hgt : B.natAbs < x.natAbs := by omega
        exact False.elim (by
          by_cases hb0' : B.natAbs = 0
          · rw [hb0'] at hnat_sq
            have hx1 : 1 ≤ x.natAbs := by omega
            have h1sq : 1 * 1 ≤ x.natAbs * x.natAbs := Nat.mul_le_mul hx1 hx1
            omega
          · have hm1' : B.natAbs * B.natAbs < B.natAbs * x.natAbs :=
              Nat.mul_lt_mul_of_pos_left hgt (by omega)
            have hm2' : B.natAbs * x.natAbs ≤ x.natAbs * x.natAbs :=
              Nat.mul_le_mul_right x.natAbs (by omega)
            omega)
    have hValid : ValidWireProofRanges p wp := by
      refine ⟨hHashLt _ _, hHashLt _ _, flattenTable_length _ _ _, flattenTable_length _ _ _,
        flattenTable_length _ _ _, flattenTable_length _ _ _, ?_, ?_, ?_, ?_⟩
      · intro x hx
        dsimp only [wp, cFlat] at hx
        unfold flattenTable at hx
        obtain ⟨idx, hidx_mem, rfl⟩ := List.mem_map.mp hx
        unfold C honestCommit
        exact ⟨Int.emod_nonneg _ (by omega), Int.emod_lt_of_pos _ (by omega)⟩
      · intro x hx
        dsimp only [wp, yFlat] at hx
        unfold flattenTable at hx
        obtain ⟨idx, hidx_mem, rfl⟩ := List.mem_map.mp hx
        have hidx_lt : idx < p.K * p.nProj := List.mem_range.mp hidx_mem
        have hP_pos : 0 < p.nProj := by
          by_cases hp0 : p.nProj = 0
          · rw [hp0, Nat.mul_zero] at hidx_lt; omega
          · omega
        have ha : idx / p.nProj < p.K := Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; exact hidx_lt)
        have hr : idx % p.nProj < p.nProj := Nat.mod_lt idx hP_pos
        have hsq_x := Int.le_trans (coord_sq_le_sq p.nProj (Y (idx / p.nProj)) (idx % p.nProj) hr)
          (hProjNorm (idx / p.nProj) ha)
        have hle := hnatAbs_le_of_sq _ p.bProj hsq_x
        omega
      · intro x hx
        dsimp only [wp, gFlat] at hx
        unfold flattenTable at hx
        obtain ⟨idx, hidx_mem, rfl⟩ := List.mem_map.mp hx
        have hidx_lt : idx < p.K * p.K := List.mem_range.mp hidx_mem
        have hK_pos : 0 < p.K := by
          by_cases hk0 : p.K = 0
          · rw [hk0, Nat.mul_zero] at hidx_lt; omega
          · omega
        have ha : idx / p.K < p.K := Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; exact hidx_lt)
        have hb : idx % p.K < p.K := Nat.mod_lt idx hK_pos
        have hG_bnd : 0 ≤ Gaff (idx / p.K) (idx % p.K) ∧ Gaff (idx / p.K) (idx % p.K) ≤ (cc.N : Int) := by
          dsimp only [Gaff]
          unfold ip
          have h01 : ∀ (n : Nat) (f : Nat → Int),
              (∀ r, r < n → f r = 0 ∨ f r = 1) → 0 ≤ sumR n f ∧ sumR n f ≤ (n : Int) := by
            intro n f hf
            induction n with
            | zero => simp [sumR]
            | succ m ihm =>
              simp only [sumR]
              have hp := ihm (fun r hr => hf r (by omega))
              rcases hf m (by omega) with hm0 | hm1 <;> omega
          apply h01 cc.N
          intro r hr
          rcases hWireBits (idx / p.K) ha r hr with h0 | h1
          · rw [h0, Int.zero_mul]; exact Or.inl rfl
          · rw [h1, Int.one_mul]; exact hWireBits (idx % p.K) hb r hr
        have hg_abs : (Gaff (idx / p.K) (idx % p.K)).natAbs ≤ cc.N := by
          have hc : (((Gaff (idx / p.K) (idx % p.K)).natAbs : Nat) : Int) ≤ (cc.N : Int) := by
            rw [Int.ofNat_natAbs_of_nonneg hG_bnd.1]
            exact hG_bnd.2
          exact Int.ofNat_le.mp hc
        have hccN_lt : cc.N < 256 ^ 8 := by
          dsimp only [cc]
          simpa using hG_lt
        omega
      · intro x hx
        dsimp only [wp, wFlat] at hx
        unfold flattenTable at hx
        obtain ⟨idx, hidx_mem, rfl⟩ := List.mem_map.mp hx
        have hidx_lt : idx < p.tau * p.M := List.mem_range.mp hidx_mem
        have hM_pos : 0 < p.M := by
          by_cases hm0 : p.M = 0
          · rw [hm0, Nat.mul_zero] at hidx_lt; omega
          · omega
        have hj : idx / p.M < p.tau := Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; exact hidx_lt)
        have hi : idx % p.M < p.M := Nat.mod_lt idx hM_pos
        have hsq_x := Int.le_trans (coord_sq_le_sq p.M (W' (idx / p.M)) (idx % p.M) hi)
          (hHonestAcc.1.2.2.1 (idx / p.M) hj)
        have hle := hnatAbs_le_of_sq _ (bCol p) hsq_x
        omega
    -- Now evaluate `verifyProofBytes p dag A ro pubBytes (encodeProofBytes p wp)`!
    unfold verifyProofBytes
    rw [decode_encode_roundtrip p wp hq_pos hq_lt hValid]
    dsimp only
    have hu1_eq : (wp.u1 == ro.hashRoot .tagU1 (u1Payload p pubBytes wp)) = true := by
      dsimp only [wp, u1Payload]; simp [u1, u1Payload]
    rw [hu1_eq]
    simp only [↓reduceIte]
    dsimp only [wp] at hJ ⊢
    rw [hJ]
    dsimp only
    have hu2_eq : (u2 == ro.hashRoot .tagU2 (u2Payload pubBytes
        { u1 := u1, C_flat := cFlat, Y_flat := yFlat, u2 := u2, G_flat := gFlat, W_flat := wFlat })) = true := by
      dsimp only [u2Payload]; simp [u2, u2Payload]
    rw [hu2_eq]
    simp only [↓reduceIte]
    have hAlpha_eq : deriveAlphaFromRO p ro pubBytes u1 u2 = some Alpha := hAlpha
    rw [hAlpha_eq]
    dsimp only
    -- Show `checkAffineGramBool ... (wp.C p) (wp.Y p) (wp.G p) Alpha (wp.W' p) = true`
    rw [checkAffineGramBool_eq_true_iff]
    -- `wp.C p`, `wp.Y p`, `wp.G p`, `wp.W' p` match `C`, `Y`, `Gaff`, `W'` on all in-range indices!
    have hC_eq : ∀ a < p.K, ∀ k < nSis p, wp.C p a k = C a k :=
      fun a ha k hk => flattenTable_getD p.K (nSis p) a k C ha hk
    have hY_eq : ∀ a < p.K, ∀ r < p.nProj, wp.Y p a r = Y a r :=
      fun a ha r hr => flattenTable_getD p.K p.nProj a r Y ha hr
    have hG_eq : ∀ a < p.K, ∀ b < p.K, wp.G p a b = Gaff a b :=
      fun a ha b hb => flattenTable_getD p.K p.K a b Gaff ha hb
    have hW_eq : ∀ j < p.tau, ∀ i < p.M, wp.W' p j i = W' j i :=
      fun j hj i hi => flattenTable_getD p.tau p.M j i W' hj hi
    have hFold_eq : ∀ j < p.tau, ∀ r,
        foldedAffineWire p.M p.K cc.L cc.c Alpha (wp.W' p) j r =
        foldedAffineWire p.M p.K cc.L cc.c Alpha W' j r := by
      intro j hj r
      unfold foldedAffineWire ip
      congr 1
      exact sumR_congr_ext p.M _ _ (fun i hi => by rw [hW_eq j hj i hi])
    refine ⟨⟨?_, ?_, ?_, ?_, ?_, ?_⟩, ?_⟩
    · intro a ha
      have hsq : sq p.nProj (wp.Y p a) = sq p.nProj (Y a) :=
        sumR_congr_ext p.nProj _ _ (fun r hr => by rw [hY_eq a ha r hr])
      rw [hsq]; exact hHonestAcc.1.1 a ha
    · intro a b ha hb
      rw [hG_eq a ha b hb, hG_eq b hb a ha]
      exact hHonestAcc.1.2.1 a b ha hb
    · intro j hj
      have hsq : sq p.M (wp.W' p j) = sq p.M (W' j) :=
        sumR_congr_ext p.M _ _ (fun i hi => by rw [hW_eq j hj i hi])
      rw [hsq]; exact hHonestAcc.1.2.2.1 j hj
    · intro k hk j hj
      have hip : ip p.M (A k) (wp.W' p j) = ip p.M (A k) (W' j) :=
        sumR_congr_ext p.M _ _ (fun i hi => by rw [hW_eq j hj i hi])
      have hcr : sumR p.K (fun a => wp.C p a k * Alpha a j) = sumR p.K (fun a => C a k * Alpha a j) :=
        sumR_congr_ext p.K _ _ (fun a ha => by rw [hC_eq a ha k hk])
      rw [hip, hcr]; exact hHonestAcc.1.2.2.2.1 k hk j hj
    · intro r hr j hj
      have hip : ip p.M (J r) (wp.W' p j) = ip p.M (J r) (W' j) :=
        sumR_congr_ext p.M _ _ (fun i hi => by rw [hW_eq j hj i hi])
      have hyr : sumR p.K (fun a => wp.Y p a r * Alpha a j) = sumR p.K (fun a => Y a r * Alpha a j) :=
        sumR_congr_ext p.K _ _ (fun a ha => by rw [hY_eq a ha r hr])
      rw [hip, hyr]; exact hHonestAcc.1.2.2.2.2.1 r hr j hj
    · intro j hj
      have hlhs : sumR cc.N (fun r => foldedAffineWire p.M p.K cc.L cc.c Alpha (wp.W' p) j r) =
          sumR cc.N (fun r => foldedAffineWire p.M p.K cc.L cc.c Alpha W' j r) :=
        sumR_congr_ext cc.N _ _ (fun r _ => hFold_eq j hj r)
      have hrhs : sumR p.K (fun a => wp.G p a a * Alpha a j) = sumR p.K (fun a => Gaff a a * Alpha a j) :=
        sumR_congr_ext p.K _ _ (fun a ha => by rw [hG_eq a ha a ha])
      rw [hlhs, hrhs]; exact hHonestAcc.1.2.2.2.2.2 j hj
    · intro j1 hj1 j2 hj2
      have hlhs : ip cc.N (foldedAffineWire p.M p.K cc.L cc.c Alpha (wp.W' p) j1)
                          (foldedAffineWire p.M p.K cc.L cc.c Alpha (wp.W' p) j2) =
                  ip cc.N (foldedAffineWire p.M p.K cc.L cc.c Alpha W' j1)
                          (foldedAffineWire p.M p.K cc.L cc.c Alpha W' j2) :=
        sumR_congr_ext cc.N _ _ (fun r _ => by rw [hFold_eq j1 hj1 r, hFold_eq j2 hj2 r])
      have hrhs : sumR p.K (fun a => sumR p.K (fun b => Alpha a j1 * (wp.G p a b * Alpha b j2))) =
                  sumR p.K (fun a => sumR p.K (fun b => Alpha a j1 * (Gaff a b * Alpha b j2))) :=
        sumR_congr_ext p.K _ _ (fun a ha =>
          sumR_congr_ext p.K _ _ (fun b hb => by rw [hG_eq a ha b hb]))
      rw [hlhs, hrhs]; exact hHonestAcc.2 j1 hj1 j2 hj2

/-- **Byte-Verifier Anchor & Rewound-Fork Soundness (`verifyProofBytes_sound_or_msis_or_bad_event`)**:
Separates the fixed anchor transcript oracle `ro : LoggedRO` from the rewound transcripts across
reprogrammed challenge draws:
1. If `verifyProofBytes p dag A ro pubBytes proofBytes = true` (with `bAlpha = 127`), then
   `proofBytes` canonically decodes to a unique `wp : WireProof` whose anchor query bindings satisfy
   `wp.u1 = ro.hashRoot .tagU1 (u1Payload …)` (binding `C` before `J` is derived from `wp.u1`) and
   `wp.u2 = ro.hashRoot .tagU2 (u2Payload …)` (binding `(wp.u1, Y, G)` before `Alpha0` is derived
   from `(wp.u1, wp.u2)`), with `AlphaBounded p Alpha0` (`|Alpha0_{a,j}| ≤ 127`) and
   `AcceptAffineGram` holding on `(wp.C, wp.Y, wp.G, Alpha0, wp.W')`.
2. Given pre-`J` reference commitment forks `(deltaRef, wBarRef)` and an `AffineRowRewindFamily`
   `fam` supplying rewound transcripts across distinct `Alpha` draws for the same `(wp.C, J, wp.Y, wp.G)`,
   **either**:
   - an explicit `MSISCollisionLe` of norm `≤ β_uniq` or `MSISCollisionLt` of norm `< β_cons` exists,
   - **or** `BadProjEvent p Wref J` occurred (bounded across `{0, 1}^{nProj × M}` by `≤ K / 2^nProj`
     under the hypotheses of `countBadProjEvent_le_K_mul_twoNeg_R`),
   - **or** a nonzero symmetric matrix `D` satisfies `Alpha0^T D Alpha0 = 0` (bounded across
     `[-127, 127]^{K × τ}` by `≤ epsGram(255, τ)` via Theorem 2.1),
   - **or** for **every** chunk `a < p.K`, the extracted integer vector `Wstar a` opens `C_a` mod `q`,
     has Boolean slots `{0, 1}^M`, equals `witnessOfDag dag env_a`, and satisfies
     `evalDag dag env_a = true`.
(For constructive black-box extraction directly from a heavy accepting adversary over
`Bin_1^{nProj × M} × S^{K × τ}`, see `GameExtractor.two_stage_bin1_strict_knowledge_soundness`.) -/
theorem verifyProofBytes_sound_or_msis_or_bad_event
    {numIn : Nat} (p : GramParams) (dag : ConeDag numIn p.M)
    (hWf : WfDag dag) (hDist : DistinctInputs dag)
    (A : Mat) (ro : LoggedRO) (pubBytes proofBytes : List UInt8)
    (hq3 : 3 ≤ p.q) (hOdd : p.q % 2 = 1) (hK : 1 ≤ p.K)
    (hBa : p.bAlpha = 127) (hBcol : 0 ≤ bCol p)
    (hbP : 0 ≤ p.bProj) (h2bP : 2 * p.bProj < (p.q : Int))
    (hth : 0 < p.theta) (hDmax : 0 < p.deltaMax)
    (hNoWrapDenom : p.deltaMax * p.theta + 2 * bCol p < (p.q : Int))
    (hNoWrapCons : betaCons p < (p.q : Int))
    (hVer : verifyProofBytes p dag A ro pubBytes proofBytes = true) :
    ∃ (wp : WireProof) (J Alpha0 : Mat),
      decodeProofBytes p proofBytes = some wp ∧
      wp.u1 = ro.hashRoot .tagU1 (u1Payload p pubBytes wp) ∧
      deriveJFromRO p ro pubBytes wp.u1 = some J ∧
      wp.u2 = ro.hashRoot .tagU2 (u2Payload pubBytes wp) ∧
      deriveAlphaFromRO p ro pubBytes wp.u1 wp.u2 = some Alpha0 ∧
      AlphaBounded p Alpha0 ∧
      AcceptAffineGram p (compileDag dag).N (compileDag dag).L (compileDag dag).c
        A J (wp.C p) (wp.Y p) (wp.G p) Alpha0 (wp.W' p) ∧
      (∀ (fam : AffineRowRewindFamily p (compileDag dag).N (compileDag dag).L (compileDag dag).c
            A J (wp.C p) (wp.Y p) (wp.G p) Alpha0 (wp.W' p))
         (deltaRef : Nat → Int) (wBarRef : Nat → Vec),
        (∀ a, a < p.K → -p.deltaMax ≤ deltaRef a ∧ deltaRef a ≤ p.deltaMax) →
        (∀ a, a < p.K → Nat.gcd (deltaRef a).natAbs p.q = 1) →
        (∀ a, a < p.K → ∀ k, k < nSis p →
          ip p.M (A k) (wBarRef a) % (p.q : Int) = (deltaRef a * wp.C p a k) % (p.q : Int)) →
        (∀ a, a < p.K → sq p.M (wBarRef a) ≤ (2 * bCol p) * (2 * bCol p)) →
        let cc := compileDag dag
        let Wref : Nat → Vec := fun a => extractCenteredLift p.q (deltaRef a) (wBarRef a)
        let Wstar : Nat → Vec := extractAffineWitnessMatrix p fam
        let Vstar : Nat → Vec := fun a => affineWire p.M cc.L cc.c (Wstar a)
        let D : Mat := fun a b => ip cc.N (Vstar a) (Vstar b) - wp.G p a b
        (∃ a, a < p.K ∧
          let j := fam.jStar a
          let delta := fam.AlphaFork a a j - Alpha0 a j
          let wBar : Vec := fun i => fam.WFork a j i - wp.W' p j i
          MSISCollisionLe p A (betaUniq p) (fun i => deltaRef a * wBar i - delta * wBarRef a i)) ∨
        (∃ j, j < p.tau ∧
          MSISCollisionLt p A (betaCons p) (fun i => wp.W' p j i - sumR p.K (fun a => Wstar a i * Alpha0 a j))) ∨
        BadProjEvent p Wref J ∨
        (IsSymm p.K D ∧ IsNonzeroMat p.K D ∧
          ∀ j1, j1 < p.tau → ∀ j2, j2 < p.tau →
            quadForm p.K D (fun a => Alpha0 a j1) (fun a => Alpha0 a j2) = 0) ∨
        (∀ a, a < p.K →
          let env_a := envOfInputSlots dag (Wstar a)
          (∀ k, k < nSis p → ip p.M (A k) (Wstar a) % (p.q : Int) = wp.C p a k % (p.q : Int)) ∧
          (∀ i, i < p.M → (Wstar a i = 0 ∨ Wstar a i = 1)) ∧
          (∀ i, i < p.M → Wstar a i = witnessOfDag dag env_a i) ∧
          evalDag dag env_a = true)) := by
  unfold verifyProofBytes at hVer
  cases hdec : decodeProofBytes p proofBytes with
  | none => rw [hdec] at hVer; simp at hVer
  | some wp =>
    rw [hdec] at hVer
    by_cases hu1 : (wp.u1 == ro.hashRoot .tagU1 (u1Payload p pubBytes wp)) = true
    · simp only [hu1, ↓reduceIte] at hVer
      cases hJ : deriveJFromRO p ro pubBytes wp.u1 with
      | none => rw [hJ] at hVer; simp at hVer
      | some J =>
        rw [hJ] at hVer
        by_cases hu2 : (wp.u2 == ro.hashRoot .tagU2 (u2Payload pubBytes wp)) = true
        · simp only [hu2, ↓reduceIte] at hVer
          cases hAlpha : deriveAlphaFromRO p ro pubBytes wp.u1 wp.u2 with
          | none => rw [hAlpha] at hVer; simp at hVer
          | some Alpha0 =>
            rw [hAlpha] at hVer
            have hAcc := (checkAffineGramBool_eq_true_iff p (compileDag dag) A J
              (wp.C p) (wp.Y p) (wp.G p) Alpha0 (wp.W' p)).mp hVer
            have hAlpha_keep := hAlpha
            have hAlphaBnd : AlphaBounded p Alpha0 := by
              unfold deriveAlphaFromRO at hAlpha_keep
              cases hs : squeezeInt8Stream (p.K * p.tau)
                  (ro.expandBytes .tagAlpha (alphaPayload pubBytes wp.u1 wp.u2)) with
              | none => rw [hs] at hAlpha_keep; simp at hAlpha_keep
              | some vals =>
                rw [hs] at hAlpha_keep
                simp only [Option.some.injEq] at hAlpha_keep
                obtain ⟨hlen, hbnds⟩ := squeezeInt8Stream_bounds _ _ vals hs
                rw [← hAlpha_keep]
                unfold AlphaBounded
                rw [hBa]
                intro a ha j hj
                have hidx : a * p.tau + j < vals.length := by
                  rw [hlen]
                  have ha1 : a + 1 ≤ p.K := by omega
                  calc a * p.tau + j
                      < a * p.tau + p.tau := by omega
                    _ = (a + 1) * p.tau := by rw [Nat.add_mul, Nat.one_mul]
                    _ ≤ p.K * p.tau := Nat.mul_le_mul_right p.tau ha1
                exact hbnds _ (getD_mem_of_lt vals 0 (a * p.tau + j) hidx)
            exact ⟨wp, J, Alpha0, rfl, beq_iff_eq.mp hu1, hJ, beq_iff_eq.mp hu2, hAlpha,
              hAlphaBnd, hAcc, fun fam deltaRef wBarRef hRefBnd hRefCop hRefAw hRefNorm =>
                closed_affine_gram_soundness p dag hWf hDist A J
                  (wp.C p) (wp.Y p) (wp.G p) Alpha0 (wp.W' p)
                  fam deltaRef wBarRef hq3 hOdd hK (by omega) hBcol hbP h2bP hth hDmax
                  hNoWrapDenom hNoWrapCons hRefBnd hRefCop hRefAw hRefNorm hAlphaBnd hAcc⟩
        · simp [hu2] at hVer
    · simp [hu1] at hVer

/-! ## 4. Box-Masking Bijection & Exact `Frac` Exterior Count -/

/-- Symmetric integer box `[-B, B]` represented as the canonical `List Int` of length `2 * B + 1`. -/
def symmBoxList (B : Nat) : List Int :=
  (List.range (2 * B + 1)).map (fun (k : Nat) => (k : Int) - (B : Int))

theorem symmBoxList_length (B : Nat) :
    (symmBoxList B).length = 2 * B + 1 := by
  simp [symmBoxList]

theorem mem_symmBoxList_iff (B : Nat) (x : Int) :
    x ∈ symmBoxList B ↔ (-(B : Int) ≤ x ∧ x ≤ (B : Int)) := by
  unfold symmBoxList
  rw [List.mem_map]
  constructor
  · rintro ⟨k, hk, rfl⟩
    have hlt : k < 2 * B + 1 := List.mem_range.mp hk
    omega
  · rintro ⟨hlo, hhi⟩
    refine ⟨(x + (B : Int)).toNat, ?_, ?_⟩
    · rw [List.mem_range]; omega
    · omega

/-- Predicate that matrix `X : Nat → Vec` (`τ` columns of dimension `M`) lies in `[-B, B]^{M × τ}`. -/
def InBoxMat (M tau : Nat) (B : Int) (X : Nat → Vec) : Prop :=
  ∀ j, j < tau → ∀ i, i < M → -B ≤ X j i ∧ X j i ≤ B

/-- Executable HVZK box simulator `simulateZ`: maps uniform mask randomness
`R_sample ∈ [-B_mask, B_mask]^{M × τ}` directly to the simulated masked response `Z := R_sample`
(passing the interior-box filter `‖Z‖_∞ ≤ B_mask - B_shift` iff `InBoxMat M tau (B_mask - B_shift) Z`). -/
def simulateZ (R_sample : Nat → Vec) : Nat → Vec :=
  R_sample

/-- Interior-box rejection filter `‖Z‖_∞ ≤ B_mask - B_shift`. -/
def acceptInteriorBoxBool (M tau : Nat) (bMask bShift : Nat) (Z : Nat → Vec) : Bool :=
  let bInt : Int := (bMask : Int) - (bShift : Int)
  allRangeBool tau (fun j => allRangeBool M (fun i => decide (-bInt ≤ Z j i ∧ Z j i ≤ bInt)))

/-- Real prover masked response `realMaskedZ W Alpha R` (`Z = W Alpha + R`). -/
def realMaskedZ (K : Nat) (W : Nat → Vec) (Alpha : Mat) (R : Nat → Vec) (j i : Nat) : Int :=
  sumR K (fun a => W a i * Alpha a j) + R j i

/-- **Exact Pointwise Bijection on the Interior Box (`hvzk_interior_box_pointwise_uniform`)**:
Suppose `bShift ≤ bMask`. For **every** target response `Z` passing the interior-box filter
`InBoxMat M tau (bMask - bShift) Z` and **every** witness shift `S = W Alpha` satisfying
`InBoxMat M tau bShift S`:
1. There exists a **unique** mask `R` on `[0, tau) × [0, M)` (`R j i = Z j i - S j i`) such that
   `S + R = Z`, and that unique `R` automatically lies inside `[-bMask, bMask]^{M × τ}`!
2. For **any two witnesses** `W0, W1` with shifts `‖W0 Alpha‖_∞ ≤ bShift` and `‖W1 Alpha‖_∞ ≤ bShift`,
   AND for the **witness-free simulator `simulateZ`** (`S = 0`), every interior point `Z` has
   **exact preimage count `1`** in `[-bMask, bMask]^{M × τ}` — proving **exact `0` statistical
   distance** conditioned on `acceptInteriorBoxBool`! -/
theorem hvzk_interior_box_pointwise_uniform
    (M tau K : Nat) (bMask bShift : Nat) (_hLe : bShift ≤ bMask)
    (Alpha : Mat) (W0 W1 : Nat → Vec) (Z : Nat → Vec)
    (hShift0 : InBoxMat M tau (bShift : Int) (fun j i => sumR K (fun a => W0 a i * Alpha a j)))
    (hShift1 : InBoxMat M tau (bShift : Int) (fun j i => sumR K (fun a => W1 a i * Alpha a j)))
    (hInt : InBoxMat M tau ((bMask : Int) - (bShift : Int)) Z) :
    let R0 : Nat → Vec := fun j i => Z j i - sumR K (fun a => W0 a i * Alpha a j)
    let R1 : Nat → Vec := fun j i => Z j i - sumR K (fun a => W1 a i * Alpha a j)
    let Rsim : Nat → Vec := Z
    -- (1) Real witness `W0` hits `Z` at unique valid mask `R0 ∈ [-bMask, bMask]^{M × τ}`
    InBoxMat M tau (bMask : Int) R0 ∧
    (∀ j < tau, ∀ i < M, realMaskedZ K W0 Alpha R0 j i = Z j i) ∧
    (∀ R' : Nat → Vec,
      (∀ j < tau, ∀ i < M, realMaskedZ K W0 Alpha R' j i = Z j i) →
      (∀ j < tau, ∀ i < M, R' j i = R0 j i)) ∧
    -- (2) Real witness `W1` hits `Z` at unique valid mask `R1 ∈ [-bMask, bMask]^{M × τ}`
    InBoxMat M tau (bMask : Int) R1 ∧
    (∀ j < tau, ∀ i < M, realMaskedZ K W1 Alpha R1 j i = Z j i) ∧
    (∀ R' : Nat → Vec,
      (∀ j < tau, ∀ i < M, realMaskedZ K W1 Alpha R' j i = Z j i) →
      (∀ j < tau, ∀ i < M, R' j i = R1 j i)) ∧
    -- (3) Simulator `simulateZ` hits `Z` at unique valid sample `Rsim ∈ [-bMask, bMask]^{M × τ}`
    InBoxMat M tau (bMask : Int) Rsim ∧
    (∀ j < tau, ∀ i < M, simulateZ Rsim j i = Z j i) := by
  dsimp only
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro j hj i hi
    have hs := hShift0 j hj i hi
    have hz := hInt j hj i hi
    dsimp only at hs ⊢
    omega
  · intro j _ i _; unfold realMaskedZ; dsimp only; omega
  · intro R' hR' j hj i hi
    have h := hR' j hj i hi
    unfold realMaskedZ at h
    omega
  · intro j hj i hi
    have hs := hShift1 j hj i hi
    have hz := hInt j hj i hi
    dsimp only at hs ⊢
    omega
  · intro j _ i _; unfold realMaskedZ; dsimp only; omega
  · intro R' hR' j hj i hi
    have h := hR' j hj i hi
    unfold realMaskedZ at h
    omega
  · intro j hj i hi
    have hz := hInt j hj i hi
    omega
  · intro _ _ _ _; rfl

/-- Exact count of 1D mask values `r ∈ symmBoxList bMask` whose shifted value `s + r` lands
**outside** the witness-independent interior interval `[-(bMask - bShift), bMask - bShift]`. -/
def count1DMaskOutsideInterior (bMask bShift : Nat) (s : Int) : Nat :=
  let bInt : Int := (bMask : Int) - (bShift : Int)
  listSumNat ((symmBoxList bMask).map (fun r =>
    if decide (-bInt ≤ s + r ∧ s + r ≤ bInt) then 0 else 1))

/-- Exact count of `M × τ` mask matrices `R ∈ ([-bMask, bMask]^M)^τ` for which `S + R` fails the
interior-box filter `acceptInteriorBoxBool M tau bMask bShift`. -/
def countMatMaskOutsideInterior (M tau bMask bShift : Nat) (S : Nat → Vec) : Nat :=
  sumOverMat (symmBoxList bMask) M tau (fun R =>
    if acceptInteriorBoxBool M tau bMask bShift (fun j i => S j i + R j i) then 0 else 1)

/-- Sum of complementary `{0, 1}` indicators across `List.range n` equals `n`. -/
private theorem listSumNat_range_compl (n : Nat) (P : Nat → Bool) :
    listSumNat ((List.range n).map (fun k => if P k then 0 else 1)) +
    listSumNat ((List.range n).map (fun k => if P k then 1 else 0)) = n := by
  induction n with
  | zero => rfl
  | succ m ih =>
    rw [List.range_succ, List.map_append, List.map_append]
    have hsum_app : ∀ (a b : List Nat), listSumNat (a ++ b) = listSumNat a + listSumNat b := by
      intro a b
      induction a with
      | nil => simp [listSumNat]
      | cons x xs ihx => simp only [List.cons_append, listSumNat, ihx]; omega
    rw [hsum_app, hsum_app]
    simp only [List.map, listSumNat, Nat.add_zero]
    cases P m <;> simp only [Bool.false_eq_true, ↓reduceIte] <;> omega

/-- If `P k = true` for every `k ∈ [lo, lo + len)` with `lo + len ≤ n`, then at least `len`
indices in `List.range n` satisfy `P k = true`! -/
private theorem listSumNat_range_ge_window :
    ∀ (n lo len : Nat) (P : Nat → Bool),
      lo + len ≤ n →
      (∀ k, lo ≤ k → k < lo + len → P k = true) →
      len ≤ listSumNat ((List.range n).map (fun k => if P k then 1 else 0))
  | _, _, 0, _, _, _ => Nat.zero_le _
  | 0, _, _ + 1, _, hle, _ => by omega
  | m + 1, lo, len + 1, P, hle, hWin => by
    have hsum_app : ∀ (a b : List Nat), listSumNat (a ++ b) = listSumNat a + listSumNat b := by
      intro a b; induction a with
      | nil => simp [listSumNat]
      | cons x xs ihx => simp only [List.cons_append, listSumNat, ihx]; omega
    rw [List.range_succ, List.map_append, hsum_app]
    simp only [List.map, listSumNat, Nat.add_zero]
    by_cases htop : lo + (len + 1) ≤ m
    · have ih := listSumNat_range_ge_window m lo (len + 1) P htop hWin
      omega
    · have heq_m : lo + len = m := by omega
      have ih := listSumNat_range_ge_window m lo len P (by omega)
        (fun k hlo hhi => hWin k hlo (by omega))
      have hPm : P m = true := hWin m (by omega) (by omega)
      simp only [hPm, ↓reduceIte]
      omega

/-- Exact 1D count bound: for any shift `s ∈ [-bShift, bShift]` (`bShift ≤ bMask`), at least
`2 * (bMask - bShift) + 1` of the `2 * bMask + 1` values `r ∈ [-bMask, bMask]` land inside the
interior interval `[-(bMask - bShift), bMask - bShift]`, so **at most `2 * bShift`** land outside! -/
theorem count1DMaskOutsideInterior_le (bMask bShift : Nat) (s : Int)
    (hLe : bShift ≤ bMask) (hs : -(bShift : Int) ≤ s ∧ s ≤ (bShift : Int)) :
    count1DMaskOutsideInterior bMask bShift s ≤ 2 * bShift := by
  unfold count1DMaskOutsideInterior symmBoxList
  dsimp only
  rw [List.map_map]
  let bInt : Int := (bMask : Int) - (bShift : Int)
  let P : Nat → Bool := fun k =>
    decide (-bInt ≤ s + ((k : Int) - (bMask : Int)) ∧ s + ((k : Int) - (bMask : Int)) ≤ bInt)
  change listSumNat ((List.range (2 * bMask + 1)).map (fun k => if P k then 0 else 1)) ≤ 2 * bShift
  have hcompl := listSumNat_range_compl (2 * bMask + 1) P
  -- Explicitly exhibit the contiguous interior window `[lo, lo + (2*(bMask - bShift) + 1))`!
  let lo : Nat := ((bShift : Int) - s).toNat
  let len : Nat := 2 * (bMask - bShift) + 1
  have hlo_int : (lo : Int) = (bShift : Int) - s := by dsimp only [lo]; omega
  have hlen_le : lo + len ≤ 2 * bMask + 1 := by dsimp only [len]; omega
  have hwin := listSumNat_range_ge_window (2 * bMask + 1) lo len P hlen_le (by
    intro k hk_lo hk_hi
    dsimp only [P, bInt]
    rw [decide_eq_true_iff]
    dsimp only [len] at hk_hi
    omega)
  dsimp only [len] at hwin
  omega

private theorem sumOverVec_add_local (S : List Int) :
    ∀ (k : Nat) (F G : Vec → Nat),
      sumOverVec S k (fun v => F v + G v) = sumOverVec S k F + sumOverVec S k G
  | 0, _, _ => rfl
  | k + 1, F, G => by
    have hls_add : ∀ (xs : List Int) (f g : Int → Nat),
        listSumNat (xs.map (fun x => f x + g x)) = listSumNat (xs.map f) + listSumNat (xs.map g) := by
      intro xs f g; induction xs with
      | nil => rfl
      | cons x xs ih => simp only [List.map_cons, listSumNat, ih]; omega
    simp only [sumOverVec, sumOverVec_add_local S k, hls_add]

private theorem sumOverVec_le_local (S : List Int) :
    ∀ (k : Nat) (F G : Vec → Nat),
      (∀ v, F v ≤ G v) → sumOverVec S k F ≤ sumOverVec S k G
  | 0, _, _, h => h _
  | k + 1, F, G, h => by
    have hls_le : ∀ (xs : List Int) (f g : Int → Nat),
        (∀ x ∈ xs, f x ≤ g x) → listSumNat (xs.map f) ≤ listSumNat (xs.map g) := by
      intro xs f g hfg; induction xs with
      | nil => exact Nat.le_refl 0
      | cons x xs ih =>
        exact Nat.add_le_add (hfg x (List.Mem.head xs))
          (ih (fun y hy => hfg y (List.Mem.tail x hy)))
    exact hls_le S _ _ (fun x _ => sumOverVec_le_local S k _ _ (fun v => h (updateAt v k x)))

private theorem sumOverVec_const_local (S : List Int) :
    ∀ (k c : Nat), sumOverVec S k (fun _ => c) = c * (S.length ^ k)
  | 0, c => by simp [sumOverVec]
  | k + 1, c => by
    have hls_const : ∀ (xs : List Int) (d : Nat), listSumNat (xs.map (fun _ => d)) = xs.length * d := by
      intro xs d; induction xs with
      | nil => simp [listSumNat]
      | cons _ xs ih => simp only [List.map_cons, listSumNat, ih, List.length_cons, Nat.add_mul, Nat.one_mul]; omega
    simp only [sumOverVec, sumOverVec_const_local S k c, hls_const, Nat.pow_succ]
    ac_rfl

/-- Exact 1-column union bound across `M` coordinates: for any shifted column `sCol` with
`|sCol i| ≤ bShift` (`i < M`), at most `M * (2 * bShift) * (2 * bMask + 1)^{M - 1}` (equivalently,
multiplied by `(2*bMask + 1)` or directly `≤ M * (2 * bShift) * (2 * bMask + 1)^{M - 1}` when `1 ≤ M`,
and `= 0` when `M = 0`) vectors `rCol ∈ [-bMask, bMask]^M` fail the interior check on `[0, M)`! -/
private theorem countVecMaskOutside_le (bMask bShift : Nat) (hLe : bShift ≤ bMask) (sCol : Vec) :
    ∀ (M : Nat),
      (∀ i, i < M → -(bShift : Int) ≤ sCol i ∧ sCol i ≤ (bShift : Int)) →
      let bInt : Int := (bMask : Int) - (bShift : Int)
      let S := symmBoxList bMask
      sumOverVec S M (fun rCol =>
        if allRangeBool M (fun i => decide (-bInt ≤ sCol i + rCol i ∧ sCol i + rCol i ≤ bInt))
        then 0 else 1) * S.length ≤
      M * (2 * bShift) * (S.length ^ M) := by
  intro M
  induction M with
  | zero =>
    intro _
    dsimp only
    simp [sumOverVec, allRangeBool]
  | succ m ih =>
    intro hsCol
    dsimp only
    let bInt : Int := (bMask : Int) - (bShift : Int)
    let S := symmBoxList bMask
    let badPre : Vec → Nat := fun rCol =>
      if allRangeBool m (fun i => decide (-bInt ≤ sCol i + rCol i ∧ sCol i + rCol i ≤ bInt))
      then 0 else 1
    let badLast : Vec → Nat := fun rCol =>
      if decide (-bInt ≤ sCol m + rCol m ∧ sCol m + rCol m ≤ bInt) then 0 else 1
    -- Boolean union bound: `(if A && B then 0 else 1) ≤ (if A then 0 else 1) + (if B then 0 else 1)`!
    have hbool_union : ∀ (b1 b2 : Bool),
        (if b1 && b2 then 0 else 1) ≤ (if b1 then 0 else 1) + (if b2 then 0 else 1) := by
      intro b1 b2; cases b1 <;> cases b2 <;> decide
    have hpt : ∀ rCol : Vec,
        (if allRangeBool (m + 1) (fun i => decide (-bInt ≤ sCol i + rCol i ∧ sCol i + rCol i ≤ bInt))
         then 0 else 1) ≤ badPre rCol + badLast rCol := by
      intro rCol
      dsimp only [badPre, badLast]
      simp only [allRangeBool]
      exact hbool_union _ _
    have hsum_le := sumOverVec_le_local S (m + 1) _ _ hpt
    rw [sumOverVec_add_local] at hsum_le
    -- Bound Term 1 (`badPre`, independent of coordinate `m`):
    have hTerm1 : sumOverVec S (m + 1) badPre * S.length ≤
        m * (2 * bShift) * (S.length ^ (m + 1)) := by
      simp only [sumOverVec]
      have hindep : ∀ (x : Int) (v : Vec), badPre (updateAt v m x) = badPre v := by
        intro x v
        dsimp only [badPre]
        have hc : allRangeBool m (fun i => decide (-bInt ≤ sCol i + updateAt v m x i ∧ sCol i + updateAt v m x i ≤ bInt)) =
            allRangeBool m (fun i => decide (-bInt ≤ sCol i + v i ∧ sCol i + v i ≤ bInt)) :=
          allRangeBool_congr m _ _ (fun i hi => by
            have hne : i ≠ m := by omega
            unfold updateAt; simp [hne])
        rw [hc]
      have hmap_const : S.map (fun x => sumOverVec S m (fun v => badPre (updateAt v m x))) =
          S.map (fun _ => sumOverVec S m badPre) := by
        apply List.map_congr_left
        intro x _
        suffices hv : ∀ (k : Nat) (f1 f2 : Vec → Nat), (∀ v, f1 v = f2 v) →
            sumOverVec S k f1 = sumOverVec S k f2 by
          exact hv m _ _ (hindep x)
        intro k; induction k with
        | zero => intro f1 f2 hf; exact hf _
        | succ k ihk =>
          intro f1 f2 hf; simp only [sumOverVec]; congr 1
          exact List.map_congr_left (fun y _ => ihk _ _ (fun v => hf (updateAt v k y)))
      rw [hmap_const]
      have hls_c : ∀ (xs : List Int) (c : Nat),
          listSumNat (xs.map (fun _ => c)) = xs.length * c := by
        intro xs c
        induction xs with
        | nil => simp [listSumNat]
        | cons _ xs ihs => simp only [List.map_cons, listSumNat, ihs, List.length_cons, Nat.add_mul, Nat.one_mul]; omega
      rw [hls_c S (sumOverVec S m badPre)]
      have hih := ih (fun i hi => hsCol i (by omega))
      dsimp only at hih
      calc (S.length * sumOverVec S m badPre) * S.length
          = (sumOverVec S m badPre * S.length) * S.length := by ac_rfl
        _ ≤ (m * (2 * bShift) * S.length ^ m) * S.length := Nat.mul_le_mul_right S.length hih
        _ = m * (2 * bShift) * (S.length ^ (m + 1)) := by rw [Nat.pow_succ]; ac_rfl
    -- Bound Term 2 (`badLast`, depends only on coordinate `m`) via `sumOverVec_fiber_bound_1`!
    have hTerm2 : sumOverVec S (m + 1) badLast * S.length ≤
        (2 * bShift) * (S.length ^ (m + 1)) := by
      have hfib := sumOverVec_fiber_bound_1 S (m + 1) m (by omega) badLast (2 * bShift) (by
        intro v
        have hmap_eq : S.map (fun x => badLast (updateAt v m x)) =
            S.map (fun x => if decide (-bInt ≤ sCol m + x ∧ sCol m + x ≤ bInt) then 0 else 1) := by
          apply List.map_congr_left
          intro x _
          dsimp only [badLast]; unfold updateAt; simp
        rw [hmap_eq]
        exact count1DMaskOutsideInterior_le bMask bShift (sCol m) hLe (hsCol m (by omega)))
      simp only [Nat.add_sub_cancel] at hfib
      calc sumOverVec S (m + 1) badLast * S.length
          ≤ ((2 * bShift) * S.length ^ m) * S.length := Nat.mul_le_mul_right S.length hfib
        _ = (2 * bShift) * (S.length ^ (m + 1)) := by rw [Nat.pow_succ]; ac_rfl
    calc sumOverVec S (m + 1) (fun rCol =>
            if allRangeBool (m + 1) (fun i => decide (-bInt ≤ sCol i + rCol i ∧ sCol i + rCol i ≤ bInt))
            then 0 else 1) * S.length
        ≤ (sumOverVec S (m + 1) badPre + sumOverVec S (m + 1) badLast) * S.length :=
            Nat.mul_le_mul_right S.length hsum_le
      _ = sumOverVec S (m + 1) badPre * S.length + sumOverVec S (m + 1) badLast * S.length :=
            Nat.add_mul _ _ _
      _ ≤ m * (2 * bShift) * S.length ^ (m + 1) + (2 * bShift) * S.length ^ (m + 1) :=
            Nat.add_le_add hTerm1 hTerm2
      _ = (m + 1) * (2 * bShift) * S.length ^ (m + 1) := by
            rw [Nat.add_mul, Nat.one_mul, Nat.add_mul]

/-- **Exact Finite Counting & `Frac` Exterior-Box Bound (`hvzk_box_mask_tv_bound`)**:
For **any** witness shift matrix `S = W Alpha` satisfying `InBoxMat M tau bShift S` (`bShift ≤ bMask`):
1. **1D Exact Bound**: For every coordinate `(j, i)` (`j < tau, i < M`), at most `2 * bShift` out
   of the `2 * bMask + 1` mask values `r ∈ [-bMask, bMask]` miss the witness-independent interior box,
   giving exact `Frac` single-coordinate leakage/abort bound
   `Frac.ofDiv (count1DMaskOutsideInterior bMask bShift (S j i)) (2 * bMask + 1) ≤ Frac.ofDiv (2 * bShift) (2 * bMask + 1)`.
2. **Multi-Coordinate `M × τ` Union Bound**: Out of all `(2 * bMask + 1)^{M * τ}` mask matrices
   `R ∈ [-bMask, bMask]^{M × τ}`, the exact fraction missing the interior box satisfies
   `Frac.ofDiv (countMatMaskOutsideInterior M tau bMask bShift S) ((2 * bMask + 1) ^ (M * tau)) ≤ Frac.ofDiv (M * tau * (2 * bShift)) (2 * bMask + 1)`! -/
theorem hvzk_box_mask_tv_bound
    (M tau bMask bShift : Nat) (S : Nat → Vec)
    (hLe : bShift ≤ bMask) (hS : InBoxMat M tau (bShift : Int) S) :
    (∀ j < tau, ∀ i < M,
      Frac.ofDiv (count1DMaskOutsideInterior bMask bShift (S j i)) (2 * bMask + 1) ≤
      Frac.ofDiv (2 * bShift) (2 * bMask + 1)) ∧
    Frac.ofDiv (countMatMaskOutsideInterior M tau bMask bShift S) ((2 * bMask + 1) ^ (M * tau)) ≤
      Frac.ofDiv (M * tau * (2 * bShift)) (2 * bMask + 1) := by
  have hden1 : 0 < 2 * bMask + 1 := by omega
  refine ⟨?_, ?_⟩
  · intro j hj i hi
    have h1d := count1DMaskOutsideInterior_le bMask bShift (S j i) hLe (hS j hj i hi)
    simp only [Frac.ofDiv, hden1, ↓reduceDIte, Frac.le_def]
    exact Nat.mul_le_mul_right (2 * bMask + 1) h1d
  · -- Prove exact cross-multiplied matrix union bound by induction on `tau`!
    let Box := symmBoxList bMask
    have hLenBox : Box.length = 2 * bMask + 1 := symmBoxList_length bMask
    have hdenMat : 0 < (2 * bMask + 1) ^ (M * tau) := Nat.pow_pos hden1
    simp only [Frac.ofDiv, hdenMat, hden1, ↓reduceDIte, Frac.le_def]
    suffices hMat : countMatMaskOutsideInterior M tau bMask bShift S * Box.length ≤
        (M * tau * (2 * bShift)) * (Box.length ^ (M * tau)) by
      rw [hLenBox] at hMat
      exact hMat
    clear hdenMat
    unfold countMatMaskOutsideInterior acceptInteriorBoxBool
    dsimp only
    let bInt : Int := (bMask : Int) - (bShift : Int)
    induction tau with
    | zero =>
      simp [sumOverMat, allRangeBool]
    | succ t iht =>
      have hSt : InBoxMat M t (bShift : Int) S := fun j hj i hi => hS j (by omega) i hi
      have hrec := iht hSt
      simp only [sumOverMat]
      -- Split `allRangeBool (t + 1)` on column `t` (`col`) vs columns `0..t-1` (`R`)!
      let colOk : Vec → Bool := fun col =>
        allRangeBool M (fun i => decide (-bInt ≤ S t i + col i ∧ S t i + col i ≤ bInt))
      let tailBad : Nat := sumOverMat Box M t (fun R =>
        if allRangeBool t (fun j => allRangeBool M (fun i => decide (-bInt ≤ S j i + R j i ∧ S j i + R j i ≤ bInt)))
        then 0 else 1)
      have hinner_le : ∀ col : Vec,
          sumOverMat Box M t (fun R =>
            if allRangeBool (t + 1) (fun j =>
              allRangeBool M (fun i => decide (-bInt ≤ S j i + updateCol R t col j i ∧ S j i + updateCol R t col j i ≤ bInt)))
            then 0 else 1) ≤
          tailBad + (if colOk col then 0 else 1) * (Box.length ^ (M * t)) := by
        intro col
        by_cases hc : colOk col = true
        · simp only [hc, ↓reduceIte, Nat.zero_mul, Nat.add_zero]
          have heq : sumOverMat Box M t (fun R =>
              if allRangeBool (t + 1) (fun j =>
                allRangeBool M (fun i => decide (-bInt ≤ S j i + updateCol R t col j i ∧ S j i + updateCol R t col j i ≤ bInt)))
              then 0 else 1) = tailBad := by
            apply sumOverMat_congr Box M t
            intro R
            have hall_eq : allRangeBool (t + 1) (fun j =>
                allRangeBool M (fun i => decide (-bInt ≤ S j i + updateCol R t col j i ∧ S j i + updateCol R t col j i ≤ bInt))) =
                allRangeBool t (fun j =>
                allRangeBool M (fun i => decide (-bInt ≤ S j i + R j i ∧ S j i + R j i ≤ bInt))) := by
              simp only [allRangeBool]
              have hpre : allRangeBool t (fun j =>
                  allRangeBool M (fun i => decide (-bInt ≤ S j i + updateCol R t col j i ∧ S j i + updateCol R t col j i ≤ bInt))) =
                  allRangeBool t (fun j =>
                  allRangeBool M (fun i => decide (-bInt ≤ S j i + R j i ∧ S j i + R j i ≤ bInt))) :=
                allRangeBool_congr t _ _ (fun j hj => by
                  have hne : j ≠ t := by omega
                  unfold updateCol; simp [hne])
              have hlast : allRangeBool M (fun i => decide (-bInt ≤ S t i + updateCol R t col t i ∧ S t i + updateCol R t col t i ≤ bInt)) = true := by
                have hcol : (fun i => decide (-bInt ≤ S t i + updateCol R t col t i ∧ S t i + updateCol R t col t i ≤ bInt)) =
                    (fun i => decide (-bInt ≤ S t i + col i ∧ S t i + col i ≤ bInt)) := by
                  funext i; unfold updateCol; simp
                rw [hcol]; exact hc
              rw [hpre, hlast, Bool.and_true]
            rw [hall_eq]
          rw [heq]; exact Nat.le_refl _
        · have hcf : colOk col = false := by cases h : colOk col <;> simp_all
          simp only [hcf, Bool.false_eq_true, ↓reduceIte, Nat.one_mul]
          have heq : sumOverMat Box M t (fun R =>
              if allRangeBool (t + 1) (fun j =>
                allRangeBool M (fun i => decide (-bInt ≤ S j i + updateCol R t col j i ∧ S j i + updateCol R t col j i ≤ bInt)))
              then 0 else 1) = Box.length ^ (M * t) := by
            rw [← sumOverMat_total Box M t]
            apply sumOverMat_congr Box M t
            intro R
            have hall_eq : allRangeBool (t + 1) (fun j =>
                allRangeBool M (fun i => decide (-bInt ≤ S j i + updateCol R t col j i ∧ S j i + updateCol R t col j i ≤ bInt))) = false := by
              simp only [allRangeBool]
              have hlast : allRangeBool M (fun i => decide (-bInt ≤ S t i + updateCol R t col t i ∧ S t i + updateCol R t col t i ≤ bInt)) = false := by
                have hcol : (fun i => decide (-bInt ≤ S t i + updateCol R t col t i ∧ S t i + updateCol R t col t i ≤ bInt)) =
                    (fun i => decide (-bInt ≤ S t i + col i ∧ S t i + col i ≤ bInt)) := by
                  funext i; unfold updateCol; simp
                rw [hcol]; exact hcf
              rw [hlast, Bool.and_false]
            rw [hall_eq]; rfl
          rw [heq]; omega
      have hvec_le := sumOverVec_le_local Box M _ _ hinner_le
      rw [sumOverVec_add_local, sumOverVec_const_local, sumOverVec_mul_right_local] at hvec_le
      have hColBad := countVecMaskOutside_le bMask bShift hLe (S t) M (hS t (by omega))
      dsimp only at hColBad
      calc sumOverVec Box M (fun col =>
              sumOverMat Box M t (fun R =>
                if allRangeBool (t + 1) (fun j =>
                  allRangeBool M (fun i => decide (-bInt ≤ S j i + updateCol R t col j i ∧ S j i + updateCol R t col j i ≤ bInt)))
                then 0 else 1)) * Box.length
          ≤ (tailBad * Box.length ^ M +
              sumOverVec Box M (fun col => if colOk col then 0 else 1) * Box.length ^ (M * t)) * Box.length :=
              Nat.mul_le_mul_right Box.length hvec_le
        _ = (tailBad * Box.length) * (Box.length ^ M) +
            (sumOverVec Box M (fun col => if colOk col then 0 else 1) * Box.length) * (Box.length ^ (M * t)) := by
              rw [Nat.add_mul]; congr 1 <;> ac_rfl
        _ ≤ ((M * t * (2 * bShift)) * Box.length ^ (M * t)) * (Box.length ^ M) +
            (M * (2 * bShift) * Box.length ^ M) * (Box.length ^ (M * t)) :=
              Nat.add_le_add (Nat.mul_le_mul_right _ hrec) (Nat.mul_le_mul_right _ hColBad)
        _ = (M * (t + 1) * (2 * bShift)) * (Box.length ^ (M * (t + 1))) := by
              rw [Nat.mul_succ, Nat.pow_add]
              have c1 : ((M * t * (2 * bShift)) * Box.length ^ (M * t)) * Box.length ^ M =
                  (M * t * (2 * bShift)) * (Box.length ^ (M * t) * Box.length ^ M) := by ac_rfl
              have c2 : (M * (2 * bShift) * Box.length ^ M) * Box.length ^ (M * t) =
                  (M * (2 * bShift)) * (Box.length ^ (M * t) * Box.length ^ M) := by ac_rfl
              rw [c1, c2, ← Nat.add_mul]
              congr 1
              rw [Nat.add_mul]

/-- **Negative Privacy Tooth on `(M, K, τ) = (2, 2, 2)` (`tooth_unmasked_or_rank1_distinguishable`)**:
Concretely exhibits on `(M, K, τ) = (2, 2, 2)` that replacing full-rank `M × τ` masking `R` with a
rank-1 blinding column `w_0` (`Z = w_0 α_0^T + w_1 α_1^T`) leaks the secret witness `w_1` with
probability `1` whenever `α_0^T v = 0` and `α_1^T v ≠ 0`:
setting `α_0 = [3, 5]`, `α_1 = [2, 4]`, `v = [5, -3]` (`α_0^T v = 0`, `α_1^T v = -2 ≠ 0`),
two boolean witnesses `w_1^{(0)} = [0, 1]` and `w_1^{(1)} = [1, 0]` produce **disjoint** observable
projections `(Z^{(0)} v)_0 = 0 ≠ -2 = (Z^{(1)} v)_0` **for every possible blinding vector `w_0 ∈ ℤ^2`**! -/
theorem tooth_unmasked_or_rank1_distinguishable :
    let α0 : Nat → Int := fun j => if j = 0 then 3 else 5
    let α1 : Nat → Int := fun j => if j = 0 then 2 else 4
    let v : Vec := fun j => if j = 0 then 5 else -3
    let w1_A : Vec := fun i => if i = 0 then 0 else 1
    let w1_B : Vec := fun i => if i = 0 then 1 else 0
    -- `v` is nonzero and annihilates row 0 (`α0^T v = 0`) while `α1^T v = -2 ≠ 0`
    v 0 ≠ 0 ∧
    ip 2 α0 v = 0 ∧
    ip 2 α1 v = -2 ∧
    -- For ANY arbitrary secret blinding column `w0_A, w0_B : Vec`, the distinguisher `Z ↦ (Z v)_0`
    -- deterministically separates `w1_A` from `w1_B` with probability 1!
    (∀ (w0_A w0_B : Vec),
      let Z_A : Nat → Vec := fun j i => w0_A i * α0 j + w1_A i * α1 j
      let Z_B : Nat → Vec := fun j i => w0_B i * α0 j + w1_B i * α1 j
      sumR 2 (fun j => Z_A j 0 * v j) = 0 ∧
      sumR 2 (fun j => Z_B j 0 * v j) = -2 ∧
      sumR 2 (fun j => Z_A j 0 * v j) ≠ sumR 2 (fun j => Z_B j 0 * v j)) := by
  dsimp only
  refine ⟨by decide, by decide, by decide, ?_⟩
  intro w0_A w0_B
  simp only [sumR, ↓reduceIte, Nat.one_ne_zero]
  omega

/-! ## 5. Kernel-Checked End-to-End Byte-Level Known-Answer Suite (`decide +kernel`) -/

/-- Non-trivial multi-gate `ConeDag 3 7` exercising **every** gate family in `ConeDag`:
1. Three `inputBit` allocations (`x0, x1, x2`),
2. `virtualNot` (`nx2 = 1 - x2`, **0 witness bits, 0 cone rows**),
3. `andGate` (`z = x0 ∧ x1`, **1 witness bit, 1 cone row**, plus virtual 0-bit `vx = x0 ⊕ x1`),
4. `fullAdder` on `(z, vx, nx2)` (`cout`, **1 witness bit, 1 cone row**, plus virtual 0-bit `vsum`),
5. `skipAdder5` (`SHA-256` 5-input skip-adder on `(x0, x1, z, cout, vsum)`: **2 witness bits `l, h`
   and ONLY 2 cone rows**, deriving `h ∈ {0, 1}` with zero `boolDefect h` row!),
6. `publicPinBit` pinning `h = true` (requiring the 5-input sum `≥ 4`, e.g. `env = [true, true, false]`
   gives `x0=1, x1=1, nx2=1 => z=1, vx=0 => cout=1, vsum=0 => s = 1+1+1+1+0 = 4 => l=0, h=1, u=0`!). -/
def katDag : ConeDag 3 7 :=
  let d0 : ConeDag 3 0 := .empty
  let d1 : ConeDag 3 1 := .inputBit d0 0
  let w_x0_1 : BoolWire 1 3 := inputBitWire 0
  let d2 : ConeDag 3 2 := .inputBit d1 1
  let w_x0_2 : BoolWire 2 3 := w_x0_1.weaken 1
  let w_x1_2 : BoolWire 2 3 := inputBitWire 1
  let d3 : ConeDag 3 3 := .inputBit d2 2
  let w_x0_3 : BoolWire 3 3 := w_x0_2.weaken 1
  let w_x1_3 : BoolWire 3 3 := w_x1_2.weaken 1
  let w_x2_3 : BoolWire 3 3 := inputBitWire 2
  let w_nx2_3 : BoolWire 3 3 := w_x2_3.vnot
  let d3n : ConeDag 3 3 := .virtualNot d3 w_x2_3
  -- 1-row AND gate on `(x0, x1)` -> committed `z` (slot 3) + 0-bit virtual `vx = x0 ⊕ x1`
  let d4 : ConeDag 3 4 := .andGate d3n w_x0_3 w_x1_3
  let w_x0_4 : BoolWire 4 3 := w_x0_3.weaken 1
  let w_x1_4 : BoolWire 4 3 := w_x1_3.weaken 1
  let w_nx2_4 : BoolWire 4 3 := w_nx2_3.weaken 1
  let w_z_4 : BoolWire 4 3 := andOutWire w_x0_3 w_x1_3
  let w_vx_4 : BoolWire 4 3 := andVirtualXorWire w_x0_3 w_x1_3
  -- 1-row Full Adder on `(z, vx, nx2)` -> committed `cout` (slot 4) + 0-bit virtual `vsum`
  let d5 : ConeDag 3 5 := .fullAdder d4 w_z_4 w_vx_4 w_nx2_4
  let w_x0_5 : BoolWire 5 3 := w_x0_4.weaken 1
  let w_x1_5 : BoolWire 5 3 := w_x1_4.weaken 1
  let w_z_5 : BoolWire 5 3 := w_z_4.weaken 1
  let w_cout_5 : BoolWire 5 3 := fullAdderCarryWire w_z_4 w_vx_4 w_nx2_4
  let w_vsum_5 : BoolWire 5 3 := fullAdderVirtualSumWire w_z_4 w_vx_4 w_nx2_4
  -- 2-row 5-input SHA-256 skip-adder on `(x0, x1, z, cout, vsum)` -> slots 5 (`l`), 6 (`h`)
  let d7 : ConeDag 3 7 := .skipAdder5 d5 w_x0_5 w_x1_5 w_z_5 w_cout_5 w_vsum_5
  let w_h_7 : BoolWire 7 3 := skipAdder5HighCarryWire w_x0_5 w_x1_5 w_z_5 w_cout_5 w_vsum_5
  -- Public output pin `h == true` (2 cone rows, 0 witness bits -> total `M = 7`, `N = 9`!)
  .publicPinBit d7 w_h_7 true

theorem katDag_wf_and_distinct : WfDag katDag ∧ DistinctInputs katDag := by
  unfold katDag
  dsimp only
  let d0 : ConeDag 3 0 := .empty
  let d1 : ConeDag 3 1 := .inputBit d0 0
  let w_x0_1 : BoolWire 1 3 := inputBitWire 0
  have hx0_1 : WireSoundFor d1 w_x0_1 := wireSoundFor_inputBitWire d0 0
  let d2 : ConeDag 3 2 := .inputBit d1 1
  let w_x0_2 : BoolWire 2 3 := w_x0_1.weaken 1
  let w_x1_2 : BoolWire 2 3 := inputBitWire 1
  have hx0_2 : WireSoundFor d2 w_x0_2 := wireSoundFor_weaken_inputBit d1 1 hx0_1
  have hx1_2 : WireSoundFor d2 w_x1_2 := wireSoundFor_inputBitWire d1 1
  let d3 : ConeDag 3 3 := .inputBit d2 2
  let w_x0_3 : BoolWire 3 3 := w_x0_2.weaken 1
  let w_x1_3 : BoolWire 3 3 := w_x1_2.weaken 1
  let w_x2_3 : BoolWire 3 3 := inputBitWire 2
  let w_nx2_3 : BoolWire 3 3 := w_x2_3.vnot
  have hx0_3 : WireSoundFor d3 w_x0_3 := wireSoundFor_weaken_inputBit d2 2 hx0_2
  have hx1_3 : WireSoundFor d3 w_x1_3 := wireSoundFor_weaken_inputBit d2 2 hx1_2
  have hx2_3 : WireSoundFor d3 w_x2_3 := wireSoundFor_inputBitWire d2 2
  have hnx2_3 : WireSoundFor d3 w_nx2_3 := wireSoundFor_vnot hx2_3
  let d3n : ConeDag 3 3 := .virtualNot d3 w_x2_3
  let d4 : ConeDag 3 4 := .andGate d3n w_x0_3 w_x1_3
  let w_x0_4 : BoolWire 4 3 := w_x0_3.weaken 1
  let w_x1_4 : BoolWire 4 3 := w_x1_3.weaken 1
  let w_nx2_4 : BoolWire 4 3 := w_nx2_3.weaken 1
  let w_z_4 : BoolWire 4 3 := andOutWire w_x0_3 w_x1_3
  let w_vx_4 : BoolWire 4 3 := andVirtualXorWire w_x0_3 w_x1_3
  have hx0_4 : WireSoundFor d4 w_x0_4 := wireSoundFor_weaken_andGate d3n w_x0_3 w_x1_3 hx0_3
  have hx1_4 : WireSoundFor d4 w_x1_4 := wireSoundFor_weaken_andGate d3n w_x0_3 w_x1_3 hx1_3
  have hnx2_4 : WireSoundFor d4 w_nx2_4 := wireSoundFor_weaken_andGate d3n w_x0_3 w_x1_3 hnx2_3
  have hz_4 : WireSoundFor d4 w_z_4 := wireSoundFor_andOutWire d3n w_x0_3 w_x1_3
  have hvx_4 : WireSoundFor d4 w_vx_4 := wireSoundFor_andVirtualXorWire d3n w_x0_3 w_x1_3 hx0_3 hx1_3
  let d5 : ConeDag 3 5 := .fullAdder d4 w_z_4 w_vx_4 w_nx2_4
  let w_x0_5 : BoolWire 5 3 := w_x0_4.weaken 1
  let w_x1_5 : BoolWire 5 3 := w_x1_4.weaken 1
  let w_z_5 : BoolWire 5 3 := w_z_4.weaken 1
  let w_cout_5 : BoolWire 5 3 := fullAdderCarryWire w_z_4 w_vx_4 w_nx2_4
  let w_vsum_5 : BoolWire 5 3 := fullAdderVirtualSumWire w_z_4 w_vx_4 w_nx2_4
  have hx0_5 : WireSoundFor d5 w_x0_5 := wireSoundFor_weaken_fullAdder d4 w_z_4 w_vx_4 w_nx2_4 hx0_4
  have hx1_5 : WireSoundFor d5 w_x1_5 := wireSoundFor_weaken_fullAdder d4 w_z_4 w_vx_4 w_nx2_4 hx1_4
  have hz_5 : WireSoundFor d5 w_z_5 := wireSoundFor_weaken_fullAdder d4 w_z_4 w_vx_4 w_nx2_4 hz_4
  have hcout_5 : WireSoundFor d5 w_cout_5 := wireSoundFor_fullAdderCarryWire d4 w_z_4 w_vx_4 w_nx2_4
  have hvsum_5 : WireSoundFor d5 w_vsum_5 :=
    wireSoundFor_fullAdderVirtualSumWire d4 w_z_4 w_vx_4 w_nx2_4 hz_4 hvx_4 hnx2_4
  let d7 : ConeDag 3 7 := .skipAdder5 d5 w_x0_5 w_x1_5 w_z_5 w_cout_5 w_vsum_5
  let w_h_7 : BoolWire 7 3 := skipAdder5HighCarryWire w_x0_5 w_x1_5 w_z_5 w_cout_5 w_vsum_5
  have hh_7 : WireSoundFor d7 w_h_7 :=
    wireSoundFor_skipAdder5HighCarryWire d5 w_x0_5 w_x1_5 w_z_5 w_cout_5 w_vsum_5
  refine ⟨?_, ?_⟩
  · exact ⟨⟨⟨⟨⟨trivial, hx2_3⟩, hx0_3, hx1_3⟩, hz_4, hvx_4, hnx2_4⟩,
      hx0_5, hx1_5, hz_5, hcout_5, hvsum_5⟩, hh_7⟩
  · exact ⟨⟨⟨trivial, rfl⟩, rfl⟩, rfl⟩

/-- Concrete KAT protocol parameters (`M = 7, K = 2, tau = 2, nSis = 2, nProj = 2, q = 65537`). -/
def katParams : GramParams :=
  { d := 2, kappa := 1, M := 7, K := 2, tau := 2, nProj := 2,
    q := 65537, beta0 := 3, bAlpha := 127, deltaMax := 254,
    bProj := 20, theta := 40 }

/-- Concrete Ajtai commitment matrix `A ∈ ℤ_q^{2 × 7}` for the byte-level KAT suite. -/
def katMatrixA : Mat :=
  fun k i => (((k + 1) * 13 + (i + 1) * 7) % 65537 : Nat)

/-- Two distinct satisfying boolean input assignments for `katDag`:
- Chunk 0: `[true, true, false]` (`s = 1 + 1 + 1 + 1 + 0 = 4 => h = 1`),
- Chunk 1: `[true, true, true]` (`nx2 = 0 => z = 1, vx = 0 => cout = 0, vsum = 1 => s = 1 + 1 + 1 + 0 + 1 = 4 => h = 1`). -/
def katEnvs : Nat → (Nat → Bool)
  | 0 => fun idx => idx == 0 || idx == 1
  | _ => fun idx => idx == 0 || idx == 1 || idx == 2

/-- Deterministic FNV-1a-style 32-bit mixing hash + PRNG stream for the concrete KAT `LoggedRO`
(includes a `0xFF` byte at step 2 of `.tagAlpha` so unbiased `INT8` rejection-sampling skip is
exercised live inside the kernel KAT!). -/
def katTagSeed : OracleTag → Nat
  | .tagU1 => 0x11
  | .tagJ => 0x22
  | .tagU2 => 0x33
  | .tagAlpha => 0x44

def katHashBytes (tag : OracleTag) (bs : List UInt8) : Nat :=
  bs.foldl (fun acc b => ((acc * 131 + b.toNat + 17) % 4294967291)) (katTagSeed tag + 1009)

def katLoggedRO : LoggedRO where
  hashRoot := katHashBytes
  expandBytes := fun tag payload =>
    let seed := katHashBytes tag payload
    (List.range 16).map (fun step =>
      if tag == .tagAlpha && step == 1 then
        -- Inject `0xFF` (`255`) to verify live byte-rejection skip in `squeezeInt8Stream`!
        UInt8.ofNat 255
      else
        UInt8.ofNat (((seed + (step + 1) * 73) % 251)))

def katPubBytes : List UInt8 :=
  [UInt8.ofNat 0xA1, UInt8.ofNat 0xB2]

/-- Honest serialized proof byte array produced by `proveBytes` (`188` bytes!). -/
def katHonestProofBytes : List UInt8 :=
  (proveBytes katParams katDag katMatrixA katLoggedRO katPubBytes katEnvs).getD []

/-- Flip one byte at index `idx` of `bs : List UInt8` by XORing / adding `1 mod 256`. -/
def flipByteAt (bs : List UInt8) (idx : Nat) : List UInt8 :=
  (List.range bs.length).map (fun k =>
    let b := bs.getD k (UInt8.ofNat 0)
    if k == idx then UInt8.ofNat ((b.toNat + 1) % 256) else b)

/-- Mutate `G_{0,1}` (breaking `G = G^T` symmetry in `(V2)`) while **recomputing `u_2` honestly** so
the proof passes `u_1`, `J`, `u_2`, and `Alpha` derivation and is specifically caught by `(V2)`! -/
def katMutatedAsymGProofBytes : List UInt8 :=
  match decodeProofBytes katParams katHonestProofBytes with
  | none => []
  | some wp =>
      -- `G_flat` has length `K * K = 4`: `[G_{0,0}, G_{0,1}, G_{1,0}, G_{1,1}]`. Perturb index 1!
      let gBad := [wp.G_flat.getD 0 0, wp.G_flat.getD 1 0 + 1, wp.G_flat.getD 2 0, wp.G_flat.getD 3 0]
      let wpMid : WireProof := { wp with G_flat := gBad }
      let u2New := katLoggedRO.hashRoot .tagU2 (u2Payload katPubBytes wpMid)
      encodeProofBytes katParams { wpMid with u2 := u2New }

/-! Byte layout of `katHonestProofBytes` (`188` bytes total):
- `0..32` (`33` bytes): `encodeParamHeader katParams` (`5` magic + `5 * 4` dims + `8` modulus `q`),
- `33..40` (`8` bytes): `u_1`,
- `41..72` (`32` bytes = `4 * 8`): `C_flat` (`K * nSis = 2 * 2 = 4` residues),
- `73..108` (`36` bytes = `4 * 9`): `Y_flat` (`K * nProj = 2 * 2 = 4` signed64),
- `109..116` (`8` bytes): `u_2`,
- `117..152` (`36` bytes = `4 * 9`): `G_flat` (`K * K = 4` signed64),
- `153..278` (`126` bytes = `14 * 9`): `W_flat` (`tau * M = 2 * 7 = 14` signed64) -> total `279` bytes! -/

/-- Mutated byte array 1: flip byte `41` (first commitment residue `C_{0,0}`). -/
def katMutatedCBytes : List UInt8 := flipByteAt katHonestProofBytes 41

/-- Mutated byte array 2: flip byte `74` (magnitude byte of first projection `Y_{0,0}`). -/
def katMutatedYBytes : List UInt8 := flipByteAt katHonestProofBytes 74

/-- Mutated byte array 3: off-diagonal `G_{0,1} ≠ G_{1,0}` asymmetry (with recomputed `u_2`!). -/
def katMutatedGBytes : List UInt8 := katMutatedAsymGProofBytes

/-- Mutated byte array 4: flip byte `154` (magnitude byte of folded witness entry `W'_{0,0}`). -/
def katMutatedWBytes : List UInt8 := flipByteAt katHonestProofBytes 154

/-- Mutated byte array 5: append one trailing `0x00` byte to the valid proof. -/
def katMutatedTrailingBytes : List UInt8 := katHonestProofBytes ++ [UInt8.ofNat 0]

set_option maxRecDepth 16384 in
/-- **Kernel-Checked End-to-End Byte-Level Known-Answer Suite (`kat_byte_verifier_suite`)**:
Verified directly inside the Lean 4 kernel (`by decide +kernel`, zero `native_decide`!):
1. Both chunks satisfy `evalDag katDag (katEnvs a) = true`, and `proveBytes` succeeds (`isSome = true`)
   producing `279` canonical bytes,
2. `verifyProofBytes` **accepts** `katHonestProofBytes` (`= true`), and
3. All **five distinct mutated byte arrays** (`C` byte flip, `Y` byte flip, off-diagonal `G`
   asymmetry with recomputed `u_2`, `W'` byte flip, and trailing `0x00` byte) are **deterministically
   rejected** (`= false`)! -/
theorem kat_byte_verifier_suite :
    evalDag katDag (katEnvs 0) = true ∧
    evalDag katDag (katEnvs 1) = true ∧
    (proveBytes katParams katDag katMatrixA katLoggedRO katPubBytes katEnvs).isSome = true ∧
    katHonestProofBytes.length = 279 ∧
    verifyProofBytes katParams katDag katMatrixA katLoggedRO katPubBytes katHonestProofBytes = true ∧
    verifyProofBytes katParams katDag katMatrixA katLoggedRO katPubBytes katMutatedCBytes = false ∧
    verifyProofBytes katParams katDag katMatrixA katLoggedRO katPubBytes katMutatedYBytes = false ∧
    verifyProofBytes katParams katDag katMatrixA katLoggedRO katPubBytes katMutatedGBytes = false ∧
    verifyProofBytes katParams katDag katMatrixA katLoggedRO katPubBytes katMutatedWBytes = false ∧
    verifyProofBytes katParams katDag katMatrixA katLoggedRO katPubBytes katMutatedTrailingBytes = false := by
  decide +kernel

end PositiveConeGram.TopLevel
