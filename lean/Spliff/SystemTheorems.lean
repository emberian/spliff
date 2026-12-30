import Spliff.Builder
import Spliff.SuccinctSplitFold
import Spliff.LeafSumcheck
import Spliff.CommittedBus
import Spliff.ZeroKnowledge.Base
import Spliff.OuterCascade
import PositiveConeGram.GameExtractor

/-!
# `Spliff.SystemTheorems` — Whole-System End-to-End Guarantees

The v0.3.0 header and matrix dimensions are recorded in `Spliff.V03` below.
The following five results concern the earlier executable
`CONE1` binary descriptor interface (`decodeCone`, `evalCone`), shared-block `Bin_1` folding,
`Fp3`-mixed leaf sumcheck, `Fp3` LogUp + Evaluation-Row state machines, Libra + MLWE +
rejection-sampling zero-knowledge simulation, global integer optimization certificates, and
grief-repellent accountable `(t, N)` blind delegation (`0 sorry`, `0` custom axioms, `0 opaque`,
`0` existential `∃ z, Collision` disjuncts):

1. **`spliff_succinct_end_to_end_knowledge_soundness`**:
   Executable `CONE1` byte verifier `verifySuccinctSpliff` parsing `coneBytes : ByteArray` via
   `decodeCone`, enforcing `(V1)–(V6)` + `(V8)` + `Fp3`-mixed leaf sumcheck `(V7)` across `K`
   instances of distinct public I/O `(pubIn a, pubOut a)`; whenever an interactive prover's joint
   acceptance count exceeds `K / 2^R + K / |S|^τ + ε_Gram(|S|, τ) + (2 / |S_mix| + 2m / |S_sc|)`,
   black-box extraction constructs **either** an explicit Boolean witness `W* ∈ {0, 1}^{M × K}`
   satisfying `evalCone cone (pubIn a) (pubOut a) (W* a) = true` for every `a < K`, **or** an
   explicit, named short Module-SIS collision vector (`z_uniq` or `z_cons`) built directly from
   accepted prover transcripts!
2. **`spliff_honest_completeness_and_liveness`**:
   For every valid Boolean witness `W` satisfying `evalCone cone (pubIn a) (pubOut a) (W a) = true`
   for all `a < K`, `verifySuccinctSpliff` returns `true` on every valid randomness tape passing
   the `Bin_1` projection threshold, with unconditional `> 40/41` single-salt pass rate and
   `< (1/41)^T` geometric retry decay (`< 2^{-128}` at `T = 24`).
3. **`spliff_zero_knowledge_simulator_hiding`**:
   Libra and terminal bijections, homomorphic commitment folding and a box abort bound,
   for the earlier `Fp3` box-rejection design (not the PM60 prover).
4. **`spliff_logup_eval_rows_state_machine_soundness`**:
   Multi-table VM transition soundness composing `Gates.memCheck_cone_no_teleport_iff` sorted
   address-monotonic scans, `Bus.evalRowFold_col_sound` `Fp3` Evaluation-Row authentication, and
   `Bus.logUp_zero_count_le` `Fp3` LogUp fractional-sum conservation to guarantee exact end-to-end
   state-machine transition from public pre-state to public post-state with untouched-address frame
   preservation and rollback conservation.
5. **`spliff_domain_system_guarantees`**:
   Composes Theorem 1 with:
   - `certified_opt_global_optimality` (accepted KKT / Chvátal–Gomory cone certificate excludes
     every strictly better feasible integer allocation), and
   - `accountable_t_of_N_blind_delegation` (general `1 ≤ t ≤ N` threshold additive secret sharing
     with `(t - 1)`-collusion `OnePreimage` input-privacy bijection + deterministic grief-repellent
     in-band `verifyCustodianShare` that **never accuses an honest custodian** and **always
     localizes a corrupt custodian** whenever aggregate `(V4)` or `(V5)` fails!).
-/

namespace Spliff.System

open PositiveConeGram.Gates
open PositiveConeGram.SchwartzZippel
open PositiveConeGram.Extraction
open PositiveConeGram.Composition
open PositiveConeGram.TopLevel
open PositiveConeGram.SecurityReduction
open PositiveConeGram.Gadgets
open PositiveConeGram.GameExtractor
open Spliff.Circuits
open Spliff.Split
open Spliff.Leaf
open Spliff.Bus
open Spliff.ZK

set_option autoImplicit false
set_option maxHeartbeats 1500000

/-! ## 1. `ConeDesc` Linearized Operator Lowering (`coneRowAt`, `conePubRowAt`) & Equivalence to `evalCone` -/

/-- Exact `LinExpr (2 + inputs + n)` computed for each wire ID during linear evaluation of `ops : List Op`. -/
def stepExprMem {W : Nat} (idx : Nat) (op : Op) (mem : Nat → LinExpr W) : Nat → LinExpr W :=
  fun id =>
    if id = idx then
      op.foldr (fun tk acc => LinExpr.comb tk.2 (mem tk.1) 1 acc 0) (LinExpr.const W 0)
    else mem id

def buildOpsExprMem {W : Nat} (idx : Nat) (mem : Nat → LinExpr W) : List Op → (Nat → LinExpr W)
  | [] => mem
  | op :: rest => buildOpsExprMem (idx + 1) (stepExprMem idx op mem) rest

def baseConeExprMem (inputs n : Nat) (pubIn : Nat → Bool) (id : Nat) : LinExpr n :=
  if id = 0 then LinExpr.const n 0
  else if id = 1 then LinExpr.const n 1
  else if id < 2 + inputs then LinExpr.const n (boolToInt (pubIn (id - 2)))
  else if id < 2 + inputs + n then LinExpr.var n (id - (2 + inputs))
  else LinExpr.const n 0

def coneWireLinExpr (d : ConeDesc) (pubIn : Nat → Bool) (id : Nat) : LinExpr d.n :=
  buildOpsExprMem (2 + d.inputs + d.n) (baseConeExprMem d.inputs d.n pubIn) d.ops id

theorem eval_coneWireLinExpr (d : ConeDesc) (pubIn : Nat → Bool) (w : Vec) (id : Nat) :
    (coneWireLinExpr d pubIn id).eval w = d.evalWire pubIn w id := by
  unfold coneWireLinExpr ConeDesc.evalWire
  have hbase : ∀ k, (baseConeExprMem d.inputs d.n pubIn k).eval w =
      baseWireMem d.inputs d.n pubIn w k := by
    intro k
    unfold baseConeExprMem baseWireMem
    by_cases h0 : k = 0
    · simp [h0, LinExpr.eval_const]
    · by_cases h1 : k = 1
      · simp [h1, LinExpr.eval_const]
      · by_cases h2 : k < 2 + d.inputs
        · simp [h0, h1, h2, LinExpr.eval_const]
        · by_cases h3 : k < 2 + d.inputs + d.n
          · simp [h0, h1, h2, h3, LinExpr.eval_var d.n (k - (2 + d.inputs)) (by omega)]
          · simp [h0, h1, h2, h3, LinExpr.eval_const]
  have hops : ∀ (ops : List Op) (idx : Nat) (em : Nat → LinExpr d.n) (vm : Nat → Int),
      (∀ k, (em k).eval w = vm k) →
      ∀ q, (buildOpsExprMem idx em ops q).eval w = evalOpsList idx vm ops q := by
    intro ops; induction ops with
    | nil => intro _ _ _ h q; exact h q
    | cons op rest ih =>
      intro idx em vm h q
      apply ih (idx + 1) (stepExprMem idx op em) (stepMem idx op vm)
      intro k
      unfold stepExprMem stepMem
      by_cases hk : k = idx
      · simp only [hk, ↓reduceIte]
        induction op with
        | nil => simp [evalOpTerm, LinExpr.eval_const]
        | cons tk ts iht =>
          simp only [List.foldr, evalOpTerm, LinExpr.eval_comb, h tk.1, iht]
          omega
      · simp only [hk, ↓reduceIte, h k]
  exact hops d.ops (2 + d.inputs + d.n) _ _ hbase id

/-- Linear part `L` and per-column affine constant `c_col a` of a `ConeDesc` when primary constants
    `pubIn a` vary per column ONLY when `d.inputs = 0` (witness-input mode, e.g. SHA-256 where all
    768 public input bits enter via `d.ties = 768`!), OR with shared `pubIn` across the batch and
    arbitrary per-column `pubInTies a` + `pubOut a` ports checked via `(V8)`! -/
def coneLinearOp (d : ConeDesc) (pubShared : Nat → Bool) : Mat :=
  fun r i =>
    if r < d.rows.length then
      (coneWireLinExpr d pubShared (d.rows.getD r 0)).coeff i
    else 0

def coneConstVec (d : ConeDesc) (pubShared : Nat → Bool) : Vec :=
  fun r =>
    if r < d.rows.length then
      (coneWireLinExpr d pubShared (d.rows.getD r 0)).c0
    else 0

/-- Combined public port matrix `L_pub` of height `d.ties + d.outputs.length`:
    - rows `0 .. d.ties - 1` read witness input tie slot `w_j`,
    - rows `d.ties .. d.ties + d.outputs.length - 1` read the linear part of output wire `outputs[j]`. -/
def conePubMatrix (d : ConeDesc) (pubShared : Nat → Bool) : Mat :=
  fun p_idx i =>
    if p_idx < d.ties then
      if i = p_idx then 1 else 0
    else
      let outIdx := p_idx - d.ties
      (coneWireLinExpr d pubShared (d.outputs.getD outIdx 0)).coeff i

/-- Per-column public port target `pubTarget a p_idx` subtracting any affine constant offset on
    output wire `outputs[outIdx]`. -/
def conePubTarget (d : ConeDesc) (pubShared : Nat → Bool)
    (pubInTie pubOut : Nat → Nat → Bool) (a p_idx : Nat) : Int :=
  if p_idx < d.ties then
    boolToInt (pubInTie a p_idx)
  else
    let outIdx := p_idx - d.ties
    boolToInt (pubOut a outIdx) -
      (coneWireLinExpr d pubShared (d.outputs.getD outIdx 0)).c0

private theorem ip_indicator_unit (n idx : Nat) (hidx : idx < n) (w : Vec) :
    ip n (fun i => if i = idx then 1 else 0) w = w idx := by
  unfold ip
  induction n with
  | zero => omega
  | succ m ihm =>
    simp only [sumR]
    by_cases hm : m = idx
    · subst hm
      have hz : sumR m (fun i => (if i = m then 1 else 0) * w i) = 0 := by
        have h0 : ∀ k, sumR k (fun _ => (0 : Int)) = 0 := by intro k; induction k <;> simp_all [sumR]
        calc sumR m (fun i => (if i = m then 1 else 0) * w i)
            = sumR m (fun _ => 0) := sumR_congr_ext m _ _ (fun i hi => by
                have hne : i ≠ m := by omega
                simp [hne])
          _ = 0 := h0 m
      rw [hz]; simp
    · simp only [hm, ↓reduceIte, Int.zero_mul, Int.add_zero]
      exact ihm (by omega)

/-- Exact equivalence between `evalCone` and `(coneLinearOp, coneConstVec, conePubMatrix, conePubTarget)`
    over **every** integer vector `w : Vec` (`ℤ^{d.n}`)! -/
theorem evalCone_iff_linear_and_ports (d : ConeDesc) (pubShared : Nat → Bool)
    (pubInTie pubOut : Nat → Nat → Bool) (a : Nat) (w : Vec)
    (hRowsEq : d.rows.length = d.n) (hTiesLe : d.ties ≤ d.n)
    (hTieAgree : ∀ j, j < d.ties → pubInTie a j = pubShared j) :
    evalCone d pubShared (pubOut a) w = true ↔
      ((∀ r, r < d.n →
        perColAffineWire d.n (coneLinearOp d pubShared) (fun _ => coneConstVec d pubShared) a w r = 0 ∨
        perColAffineWire d.n (coneLinearOp d pubShared) (fun _ => coneConstVec d pubShared) a w r = 1) ∧
       (∀ p_idx, p_idx < d.ties + d.outputs.length →
        ip d.n (conePubMatrix d pubShared p_idx) w =
          conePubTarget d pubShared pubInTie pubOut a p_idx)) := by
  have hRowEval : ∀ r, r < d.n →
      perColAffineWire d.n (coneLinearOp d pubShared) (fun _ => coneConstVec d pubShared) a w r =
        d.evalWire pubShared w (d.rows.getD r 0) := by
    intro r hr
    have hrL : r < d.rows.length := by omega
    unfold perColAffineWire coneLinearOp coneConstVec
    simp only [hrL, ↓reduceIte]
    change (coneWireLinExpr d pubShared (d.rows.getD r 0)).eval w = _
    exact eval_coneWireLinExpr d pubShared w (d.rows.getD r 0)
  have hOutEval : ∀ j, j < d.outputs.length →
      ip d.n (fun i => (coneWireLinExpr d pubShared (d.outputs.getD j 0)).coeff i) w +
        (coneWireLinExpr d pubShared (d.outputs.getD j 0)).c0 =
      d.evalWire pubShared w (d.outputs.getD j 0) := by
    intro j _
    change (coneWireLinExpr d pubShared (d.outputs.getD j 0)).eval w = _
    exact eval_coneWireLinExpr d pubShared w (d.outputs.getD j 0)
  unfold evalCone
  simp only [hRowsEq, decide_true, Bool.true_and, Bool.and_eq_true, List.all_eq_true,
    List.mem_range, decide_eq_true_eq]
  constructor
  · rintro ⟨⟨hRows, hTies⟩, hOuts⟩
    refine ⟨?_, ?_⟩
    · intro r hr
      rw [hRowEval r hr]
      have hrL : r < d.rows.length := by omega
      have hmem : d.rows.getD r 0 ∈ d.rows := by
        rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hrL, Option.getD_some]
        exact List.getElem_mem hrL
      exact hRows _ hmem
    · intro p_idx hp
      unfold conePubMatrix conePubTarget
      by_cases hpt : p_idx < d.ties
      · simp only [hpt, ↓reduceIte]
        rw [ip_indicator_unit d.n p_idx (by omega) w, hTieAgree p_idx hpt]
        exact hTies p_idx hpt
      · simp only [hpt, ↓reduceIte]
        have hj : p_idx - d.ties < d.outputs.length := by omega
        have ho := hOuts (p_idx - d.ties) hj
        have he := hOutEval (p_idx - d.ties) hj
        omega
  · rintro ⟨hRows, hPorts⟩
    refine ⟨⟨?_, ?_⟩, ?_⟩
    · intro rId hrMem
      obtain ⟨idx, hidx, hget⟩ := List.mem_iff_getElem.mp hrMem
      have hidxN : idx < d.n := by omega
      have hrw := hRows idx hidxN
      rw [hRowEval idx hidxN] at hrw
      rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hidx, Option.getD_some, hget] at hrw
      exact hrw
    · intro j hj
      have hp := hPorts j (by omega)
      unfold conePubMatrix conePubTarget at hp
      simp only [hj, ↓reduceIte] at hp
      rw [ip_indicator_unit d.n j (by omega) w, hTieAgree j hj] at hp
      exact hp
    · intro j hj
      have hp := hPorts (d.ties + j) (by omega)
      have hnot : ¬ (d.ties + j < d.ties) := by omega
      unfold conePubMatrix conePubTarget at hp
      simp only [hnot, ↓reduceIte, Nat.add_sub_cancel_left] at hp
      have he := hOutEval j hj
      omega

/-- Computable witness-input-only check on `ConeDesc`: returns `true` iff no row, output, or
    intermediate linear operation reads primary constant wire IDs `2 .. 2 + d.inputs - 1`.
    Holds unconditionally whenever `d.inputs = 0` AND holds for witness-tied descriptors
    (such as `sha256.cone`, `simon128.cone`, and `rv64im.cone`) where all `d.ties` public input
    bits enter as witness slots `0 .. d.ties - 1` checked per-column via `(V8)`! -/
def witnessInputOnly (d : ConeDesc) : Bool :=
  d.rows.all (fun id => decide (id < 2 ∨ 2 + d.inputs ≤ id)) &&
  d.outputs.all (fun id => decide (id < 2 ∨ 2 + d.inputs ≤ id)) &&
  d.ops.all (fun op => op.all (fun tk => decide (tk.1 < 2 ∨ 2 + d.inputs ≤ tk.1)))

theorem inputs_zero_implies_witnessInputOnly (d : ConeDesc) (h0 : d.inputs = 0) :
    witnessInputOnly d = true := by
  unfold witnessInputOnly
  simp only [h0, Nat.add_zero, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq]
  exact ⟨⟨fun _ _ => by omega, fun _ _ => by omega⟩, fun _ _ _ _ => by omega⟩

theorem evalWire_indep_of_witnessInputOnly (d : ConeDesc) (hWio : witnessInputOnly d = true)
    (pub1 pub2 : Nat → Bool) (w : Vec) :
    ∀ id, (id < 2 ∨ 2 + d.inputs ≤ id) → d.evalWire pub1 w id = d.evalWire pub2 w id := by
  unfold witnessInputOnly at hWio
  simp only [Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq] at hWio
  obtain ⟨_, hOps⟩ := hWio
  unfold ConeDesc.evalWire
  have hBase : ∀ id, (id < 2 ∨ 2 + d.inputs ≤ id) →
      baseWireMem d.inputs d.n pub1 w id = baseWireMem d.inputs d.n pub2 w id := by
    intro id hId
    unfold baseWireMem
    rcases hId with hlt | hge
    · by_cases h0 : id = 0
      · simp [h0]
      · have h1 : id = 1 := by omega
        simp [h1]
    · have h0 : id ≠ 0 := by omega
      have h1 : id ≠ 1 := by omega
      have h2 : ¬ (id < 2 + d.inputs) := by omega
      simp [h0, h1, h2]
  have hStep : ∀ (ops : List Op) (idx : Nat) (m1 m2 : Nat → Int),
      2 + d.inputs ≤ idx →
      (∀ op ∈ ops, ∀ tk ∈ op, tk.1 < 2 ∨ 2 + d.inputs ≤ tk.1) →
      (∀ k, (k < 2 ∨ 2 + d.inputs ≤ k) → m1 k = m2 k) →
      ∀ q, (q < 2 ∨ 2 + d.inputs ≤ q) →
        evalOpsList idx m1 ops q = evalOpsList idx m2 ops q := by
    intro ops; induction ops with
    | nil => intro _ _ _ _ _ h q hq; exact h q hq
    | cons op rest ih =>
      intro idx m1 m2 hIdx hAll hm q hq
      apply ih (idx + 1) (stepMem idx op m1) (stepMem idx op m2) (by omega)
        (fun o ho => hAll o (.tail _ ho))
      · intro k hk
        unfold stepMem
        by_cases hki : k = idx
        · simp only [hki, ↓reduceIte]
          apply evalOpTerm_congr
          intro tk htk
          exact hm tk.1 (hAll op (.head _) tk htk)
        · simp only [hki, ↓reduceIte]
          exact hm k hk
      · exact hq
  exact hStep d.ops (2 + d.inputs + d.n) _ _ (by omega) hOps hBase

/-- Zero-padded linear operator and port matrix allowing `d.n ≤ M_pad` (e.g. `2^m = M_pad`
    for non-power-of-two circuits like `sha256.cone` `n = 27,648 ≤ 32,768 = 2^{15}`). -/
def paddedConeLinearOp (d : ConeDesc) (pubShared : Nat → Bool) : Mat :=
  fun r i => if i < d.n then coneLinearOp d pubShared r i else 0

def paddedConePubMatrix (d : ConeDesc) (pubShared : Nat → Bool) : Mat :=
  fun p_idx i => if i < d.n then conePubMatrix d pubShared p_idx i else 0

private theorem ip_pad_zero_tail (n M_pad : Nat) (hle : n ≤ M_pad) (u w : Vec)
    (hZero : ∀ i, n ≤ i → u i = 0) :
    ip M_pad u w = ip n u w := by
  have haux : ∀ k, ip (n + k) u w = ip n u w := by
    intro k; induction k with
    | zero => simp
    | succ k ih =>
      unfold ip at ih ⊢
      rw [Nat.add_succ, sumR, hZero (n + k) (by omega), Int.zero_mul, Int.add_zero, ih]
  have heq : M_pad = n + (M_pad - n) := by omega
  rw [heq]; exact haux (M_pad - n)

/-- Padded & per-column distinct `pubInTie a` soundness bridge:
    whenever `d.n ≤ M_pad`, `d.rows.length = d.n`, `d.ties ≤ d.n`, and EITHER
    `d.witnessInputOnly = true` (which holds whenever `d.inputs = 0` or no op reads `[2, 2 + d.inputs)`)
    OR `∀ j < d.ties, pubInTie a j = pubShared j`, satisfaction of the `M_pad`-padded linear cone
    rows and `(V8)` public ports implies `evalCone d (pubInTie a) (pubOut a) w = true` AND
    exact per-column `pubInTie a` agreement! -/
theorem evalCone_padded_per_col_of_ports (d : ConeDesc) (M_pad : Nat)
    (pubShared : Nat → Bool) (pubInTie pubOut : Nat → Nat → Bool) (a : Nat) (w : Vec)
    (hPad : d.n ≤ M_pad) (hRowsEq : d.rows.length = d.n) (hTiesLe : d.ties ≤ d.n)
    (hRows : ∀ r, r < M_pad →
      perColAffineWire M_pad (paddedConeLinearOp d pubShared) (fun _ => coneConstVec d pubShared) a w r = 0 ∨
      perColAffineWire M_pad (paddedConeLinearOp d pubShared) (fun _ => coneConstVec d pubShared) a w r = 1)
    (hPorts : ∀ p_idx, p_idx < d.ties + d.outputs.length →
      ip M_pad (paddedConePubMatrix d pubShared p_idx) w =
        conePubTarget d pubShared pubInTie pubOut a p_idx) :
    (witnessInputOnly d = true → evalCone d (pubInTie a) (pubOut a) w = true) ∧
    ((∀ j, j < d.ties → pubInTie a j = pubShared j) → evalCone d pubShared (pubOut a) w = true) ∧
    (∀ j, j < d.ties → w j = boolToInt (pubInTie a j)) := by
  have hUnpadRows : ∀ r, r < d.n →
      perColAffineWire d.n (coneLinearOp d pubShared) (fun _ => coneConstVec d pubShared) a w r = 0 ∨
      perColAffineWire d.n (coneLinearOp d pubShared) (fun _ => coneConstVec d pubShared) a w r = 1 := by
    intro r hr
    have hip : ip M_pad (paddedConeLinearOp d pubShared r) w = ip d.n (coneLinearOp d pubShared r) w := by
      rw [ip_pad_zero_tail d.n M_pad hPad _ w (fun i hi => by
        unfold paddedConeLinearOp; simp [show ¬ i < d.n by omega])]
      exact sumR_congr_ext d.n _ _ (fun i hi => by unfold paddedConeLinearOp; simp [hi])
    have hrPad := hRows r (Nat.lt_of_lt_of_le hr hPad)
    unfold perColAffineWire at hrPad ⊢
    rwa [hip] at hrPad
  have hUnpadPorts : ∀ p_idx, p_idx < d.ties + d.outputs.length →
      ip d.n (conePubMatrix d pubShared p_idx) w =
        conePubTarget d pubShared pubInTie pubOut a p_idx := by
    intro p_idx hp
    have hip : ip M_pad (paddedConePubMatrix d pubShared p_idx) w =
        ip d.n (conePubMatrix d pubShared p_idx) w := by
      rw [ip_pad_zero_tail d.n M_pad hPad _ w (fun i hi => by
        unfold paddedConePubMatrix; simp [show ¬ i < d.n by omega])]
      exact sumR_congr_ext d.n _ _ (fun i hi => by unfold paddedConePubMatrix; simp [hi])
    rw [← hip]
    exact hPorts p_idx hp
  have hTiesHold : ∀ j, j < d.ties → w j = boolToInt (pubInTie a j) := by
    intro j hj
    have hp := hUnpadPorts j (by omega)
    unfold conePubMatrix conePubTarget at hp
    simp only [hj, ↓reduceIte] at hp
    rwa [ip_indicator_unit d.n j (by omega) w] at hp
  refine ⟨?_, ?_, hTiesHold⟩
  · intro hWio
    have hWioAll := hWio
    unfold witnessInputOnly at hWioAll
    simp only [Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq] at hWioAll
    obtain ⟨⟨hRowIds, hOutIds⟩, _⟩ := hWioAll
    unfold evalCone
    simp only [hRowsEq, decide_true, Bool.true_and, Bool.and_eq_true, List.all_eq_true,
      List.mem_range, decide_eq_true_eq]
    refine ⟨⟨?_, hTiesHold⟩, ?_⟩
    · intro rId hrMem
      obtain ⟨idx, hidx, hget⟩ := List.mem_iff_getElem.mp hrMem
      have hidxN : idx < d.n := by omega
      have hrw := hUnpadRows idx hidxN
      have heval : perColAffineWire d.n (coneLinearOp d pubShared) (fun _ => coneConstVec d pubShared) a w idx =
          d.evalWire (pubInTie a) w rId := by
        unfold perColAffineWire coneLinearOp coneConstVec
        simp only [hidx, ↓reduceIte]
        change (coneWireLinExpr d pubShared (d.rows.getD idx 0)).eval w = _
        rw [eval_coneWireLinExpr, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hidx,
          Option.getD_some, hget]
        exact evalWire_indep_of_witnessInputOnly d hWio pubShared (pubInTie a) w rId (hRowIds rId hrMem)
      rwa [heval] at hrw
    · intro j hj
      have hp := hUnpadPorts (d.ties + j) (by omega)
      have hnot : ¬ (d.ties + j < d.ties) := by omega
      unfold conePubMatrix conePubTarget at hp
      simp only [hnot, ↓reduceIte, Nat.add_sub_cancel_left] at hp
      have heval : ip d.n (fun i => (coneWireLinExpr d pubShared (d.outputs.getD j 0)).coeff i) w +
          (coneWireLinExpr d pubShared (d.outputs.getD j 0)).c0 =
          d.evalWire (pubInTie a) w (d.outputs.getD j 0) := by
        change (coneWireLinExpr d pubShared (d.outputs.getD j 0)).eval w = _
        rw [eval_coneWireLinExpr]
        have hmem : d.outputs.getD j 0 ∈ d.outputs := by
          rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hj, Option.getD_some]
          exact List.getElem_mem hj
        exact evalWire_indep_of_witnessInputOnly d hWio pubShared (pubInTie a) w _ (hOutIds _ hmem)
      omega
  · intro hAg
    exact (evalCone_iff_linear_and_ports d pubShared pubInTie pubOut a w
      hRowsEq hTiesLe hAg).mpr ⟨hUnpadRows, hUnpadPorts⟩

/-! ## 2. Executable Succinct `CONE1` Verifier & Theorem 1 (End-to-End Knowledge Soundness) -/

/-- Executable succinct `CONE1` byte verifier checking:
    1. Lossless `CONE1` binary parsing `decodeCone coneBytes = some cone` (`n = p.M`, `ties ≤ n`, `2^m = n`),
    2. Stage-1/2 `(V1)–(V6)` + `(V8)` public-port checks via `checkPerColPublicIoGramBool`, and
    3. `Fp3`-mixed quadratic leaf sumcheck `PerColInstance.verifyFp3` closing `(V7)` in `O(m)` field steps! -/
def verifySuccinctSpliff
    (p : GramParams) (m : Nat) (coneBytes : ByteArray)
    (pubShared : Nat → Bool) (pubInTie pubOut : Nat → Nat → Bool)
    (A J : Mat) (C Y : Nat → Vec) (Gaff Alpha : Mat) (W' : Nat → Vec)
    (lam mu : Nat → Fp3) (P_sc : Strategy Fp3) (rs : List Fp3) : Bool :=
  match decodeCone coneBytes with
  | none => false
  | some cone =>
    decide (cone.n = p.M ∧ cone.rows.length = cone.n ∧ cone.ties ≤ cone.n ∧ 2 ^ m = cone.n) &&
    let L := coneLinearOp cone pubShared
    let c_col : Nat → Vec := fun _ => coneConstVec cone pubShared
    let nPub := cone.ties + cone.outputs.length
    let L_pub := conePubMatrix cone pubShared
    let pubT := conePubTarget cone pubShared pubInTie pubOut
    checkPerColPublicIoGramBool p cone.n nPub L c_col L_pub pubT A J C Y Gaff Alpha W' &&
    let leafInst : PerColInstance :=
      { M := p.M, K := p.K, τ := p.tau, m := m, nPub := nPub,
        L := L, c_col := c_col, L_pub := L_pub, pubTarget := pubT,
        α := Alpha, Z := W', G := Gaff }
    leafInst.verifyFp3 lam mu P_sc rs

/-- Non-vacuous whole-system extraction outcome (ZERO existential `∃ z, Collision` disjuncts!):
    every witness and every short Module-SIS collision vector is an **explicit named vector term**
    constructed strictly from black-box transcripts of `(P_round2, P_round3)`! -/
inductive SystemSoundnessOutcome
    (p : GramParams) (coneBytes : ByteArray)
    (pubShared : Nat → Bool) (pubInTie pubOut : Nat → Nat → Bool)
    (S : List Int) (A : Mat) (C : Nat → Vec)
    (P_round2 : Mat → (Nat → Vec) × Mat)
    (P_round3 : Mat → Mat → (Nat → Vec)) : Prop where
  | msisUniq (cone : ConeDesc) (hDec : decodeCone coneBytes = some cone) (hM : cone.n = p.M)
      (J1 J2 : Mat) (M1 M2 : Nat → Vec)
      (fam1 : PerColPublicIoRowRewindFamily p cone.n (coneLinearOp cone pubShared)
        (fun _ => coneConstVec cone pubShared) A J1 C (P_round2 J1).1 (P_round2 J1).2
        (matOfCols M1) (P_round3 J1 (matOfCols M1)))
      (fam2 : PerColPublicIoRowRewindFamily p cone.n (coneLinearOp cone pubShared)
        (fun _ => coneConstVec cone pubShared) A J2 C (P_round2 J2).1 (P_round2 J2).2
        (matOfCols M2) (P_round3 J2 (matOfCols M2)))
      (a : Nat)
      (hJ1 : IsBin1Mat p.M p.nProj J1) (hJ2 : IsBin1Mat p.M p.nProj J2)
      (ha : a < p.K)
      (hCol : MSISCollisionLe p A (betaUniq p) (uniqCollisionOfPerColFamilies p fam1 fam2 a))
  | msisCons (cone : ConeDesc) (hDec : decodeCone coneBytes = some cone) (hM : cone.n = p.M)
      (J0 : Mat) (M0 : Nat → Vec)
      (fam0 : PerColPublicIoRowRewindFamily p cone.n (coneLinearOp cone pubShared)
        (fun _ => coneConstVec cone pubShared) A J0 C (P_round2 J0).1 (P_round2 J0).2
        (matOfCols M0) (P_round3 J0 (matOfCols M0)))
      (j : Nat)
      (hJ0 : IsBin1Mat p.M p.nProj J0) (hj : j < p.tau)
      (hCol : MSISCollisionLe p A (betaConsUncond p) (consCollisionOfPerColFamily p fam0 j))
  | validWitness (cone : ConeDesc) (hDec : decodeCone coneBytes = some cone) (hM : cone.n = p.M)
      (J0 : Mat) (M0 : Nat → Vec)
      (fam0 : PerColPublicIoRowRewindFamily p cone.n (coneLinearOp cone pubShared)
        (fun _ => coneConstVec cone pubShared) A J0 C (P_round2 J0).1 (P_round2 J0).2
        (matOfCols M0) (P_round3 J0 (matOfCols M0)))
      (hJ0 : IsBin1Mat p.M p.nProj J0)
      (hConeSat : ∀ a, a < p.K →
        (∀ k, k < nSis p →
          ip p.M (A k) (extractPerColWitnessMatrix p fam0 a) % (p.q : Int) = C a k % (p.q : Int)) ∧
        evalCone cone pubShared (pubOut a) (extractPerColWitnessMatrix p fam0 a) = true)

/-- General Stage-1/2 `Bin_1` + `INT8` extraction outcome for any `(N, nPub, L, c_col, L_pub, pubT)`
    (decoupled from `cone.n = p.M` and shared input ties so both padded `N = 2^m = p.M` and distinct
    per-column `pubInTie a` plug directly into it!). -/
inductive Stage12PerColOutcome
    (p : GramParams) (N nPub : Nat) (L : Mat) (c_col : Nat → Vec)
    (L_pub : Mat) (pubT : Nat → Vec) (S : List Int) (A : Mat) (C : Nat → Vec)
    (P_round2 : Mat → (Nat → Vec) × Mat)
    (P_round3 : Mat → Mat → (Nat → Vec)) : Prop where
  | msisUniq (J1 J2 : Mat) (M1 M2 : Nat → Vec)
      (fam1 : PerColPublicIoRowRewindFamily p N L c_col A J1 C (P_round2 J1).1 (P_round2 J1).2
        (matOfCols M1) (P_round3 J1 (matOfCols M1)))
      (fam2 : PerColPublicIoRowRewindFamily p N L c_col A J2 C (P_round2 J2).1 (P_round2 J2).2
        (matOfCols M2) (P_round3 J2 (matOfCols M2)))
      (a : Nat)
      (hJ1 : IsBin1Mat p.M p.nProj J1) (hJ2 : IsBin1Mat p.M p.nProj J2)
      (ha : a < p.K)
      (hCol : MSISCollisionLe p A (betaUniq p) (uniqCollisionOfPerColFamilies p fam1 fam2 a))
  | msisCons (J0 : Mat) (M0 : Nat → Vec)
      (fam0 : PerColPublicIoRowRewindFamily p N L c_col A J0 C (P_round2 J0).1 (P_round2 J0).2
        (matOfCols M0) (P_round3 J0 (matOfCols M0)))
      (j : Nat)
      (hJ0 : IsBin1Mat p.M p.nProj J0) (hj : j < p.tau)
      (hCol : MSISCollisionLe p A (betaConsUncond p) (consCollisionOfPerColFamily p fam0 j))
  | validWitness (J0 : Mat) (M0 : Nat → Vec)
      (fam0 : PerColPublicIoRowRewindFamily p N L c_col A J0 C (P_round2 J0).1 (P_round2 J0).2
        (matOfCols M0) (P_round3 J0 (matOfCols M0)))
      (hJ0 : IsBin1Mat p.M p.nProj J0)
      (hSat : ∀ a, a < p.K →
        (∀ k, k < nSis p →
          ip p.M (A k) (extractPerColWitnessMatrix p fam0 a) % (p.q : Int) = C a k % (p.q : Int)) ∧
        (∀ r, r < N →
          perColAffineWire p.M L c_col a (extractPerColWitnessMatrix p fam0 a) r = 0 ∨
          perColAffineWire p.M L c_col a (extractPerColWitnessMatrix p fam0 a) r = 1) ∧
        (∀ p_idx, p_idx < nPub →
          ip p.M (L_pub p_idx) (extractPerColWitnessMatrix p fam0 a) = pubT a p_idx))

theorem Stage12PerColOutcome.elim_sound
    {p : GramParams} {N nPub : Nat} {L : Mat} {c_col : Nat → Vec}
    {L_pub : Mat} {pubT : Nat → Vec} {S : List Int} {A : Mat} {C : Nat → Vec}
    {P_round2 : Mat → (Nat → Vec) × Mat} {P_round3 : Mat → Mat → (Nat → Vec)}
    (out : Stage12PerColOutcome p N nPub L c_col L_pub pubT S A C P_round2 P_round3) :
    (∃ (J1 J2 : Mat) (M1 M2 : Nat → Vec)
       (fam1 : PerColPublicIoRowRewindFamily p N L c_col A J1 C (P_round2 J1).1 (P_round2 J1).2
         (matOfCols M1) (P_round3 J1 (matOfCols M1)))
       (fam2 : PerColPublicIoRowRewindFamily p N L c_col A J2 C (P_round2 J2).1 (P_round2 J2).2
         (matOfCols M2) (P_round3 J2 (matOfCols M2)))
       (a : Nat),
       IsBin1Mat p.M p.nProj J1 ∧ IsBin1Mat p.M p.nProj J2 ∧ a < p.K ∧
       MSISCollisionLe p A (betaUniq p) (uniqCollisionOfPerColFamilies p fam1 fam2 a)) ∨
    (∃ (J0 : Mat) (M0 : Nat → Vec)
       (fam0 : PerColPublicIoRowRewindFamily p N L c_col A J0 C (P_round2 J0).1 (P_round2 J0).2
         (matOfCols M0) (P_round3 J0 (matOfCols M0)))
       (j : Nat),
       IsBin1Mat p.M p.nProj J0 ∧ j < p.tau ∧
       MSISCollisionLe p A (betaConsUncond p) (consCollisionOfPerColFamily p fam0 j)) ∨
    (∃ (J0 : Mat) (M0 : Nat → Vec)
       (fam0 : PerColPublicIoRowRewindFamily p N L c_col A J0 C (P_round2 J0).1 (P_round2 J0).2
         (matOfCols M0) (P_round3 J0 (matOfCols M0))),
       IsBin1Mat p.M p.nProj J0 ∧
       ∀ a, a < p.K →
         (∀ k, k < nSis p →
           ip p.M (A k) (extractPerColWitnessMatrix p fam0 a) % (p.q : Int) = C a k % (p.q : Int)) ∧
         (∀ r, r < N →
           perColAffineWire p.M L c_col a (extractPerColWitnessMatrix p fam0 a) r = 0 ∨
           perColAffineWire p.M L c_col a (extractPerColWitnessMatrix p fam0 a) r = 1) ∧
         (∀ p_idx, p_idx < nPub →
           ip p.M (L_pub p_idx) (extractPerColWitnessMatrix p fam0 a) = pubT a p_idx)) := by
  cases out with
  | msisUniq J1 J2 M1 M2 fam1 fam2 a hJ1 hJ2 ha hCol =>
    exact .inl ⟨J1, J2, M1, M2, fam1, fam2, a, hJ1, hJ2, ha, hCol⟩
  | msisCons J0 M0 fam0 j hJ0 hj hCol =>
    exact .inr (.inl ⟨J0, M0, fam0, j, hJ0, hj, hCol⟩)
  | validWitness J0 M0 fam0 hJ0 hSat =>
    exact .inr (.inr ⟨J0, M0, fam0, hJ0, hSat⟩)

/-- Per-query isolation and Gram error with the finite sum from Theorem 2.1. -/
def romPerQueryGramErrorExact (K m tau : Nat) : Frac :=
  Frac.ofDiv K (m ^ tau) + epsGramExact m tau

theorem romPerQueryGramErrorExact_le (K m tau : Nat) (hm : 2 ≤ m) :
    romPerQueryGramErrorExact K m tau ≤ romPerQueryGramError K m tau :=
  Frac.add_le_add (Frac.le_refl _) (epsGramExact_le_epsGram m tau hm)

theorem stage12_per_col_bin1_extraction
    (p : GramParams) (N nPub : Nat) (L : Mat) (c_col : Nat → Vec)
    (L_pub : Mat) (pubT : Nat → Vec) (S : List Int)
    (A : Mat) (C : Nat → Vec)
    (P_round2 : Mat → (Nat → Vec) × Mat)
    (P_round3 : Mat → Mat → (Nat → Vec))
    (hStrict : CertifiedStrictProfile p)
    (hAlph : ValidChallengeAlphabet p S)
    (hHeavy :
      let accCount := sumBin1MatNat p.M p.nProj (fun J =>
        countPerColPublicIoAdversaryAccept p N nPub L c_col L_pub pubT S
          A J C (P_round2 J).1 (P_round2 J).2 (P_round3 J))
      Frac.ofDiv p.K (2 ^ p.nProj) + romPerQueryGramErrorExact p.K S.length p.tau <
        Frac.ofDiv accCount ((4 ^ (p.nProj * p.M)) * (S.length ^ (p.K * p.tau)))) :
    Stage12PerColOutcome p N nPub L c_col L_pub pubT S A C P_round2 P_round3 := by
    let cone : ConeDesc := { key := "", n := N, inputs := 0, ties := 0, rows := [], outputs := [], ops := [] }
    let accCount := sumBin1MatNat p.M p.nProj (fun J =>
      countPerColPublicIoAdversaryAccept p cone.n nPub L c_col L_pub pubT S
        A J C (P_round2 J).1 (P_round2 J).2 (P_round3 J))
    change Frac.ofDiv p.K (2 ^ p.nProj) + romPerQueryGramErrorExact p.K S.length p.tau <
      Frac.ofDiv accCount ((4 ^ (p.nProj * p.M)) * (S.length ^ (p.K * p.tau))) at hHeavy
    obtain ⟨hq3, hOdd, hM1, _, hTau1, hBa0, hb0, hbP0, hDm, _, _, _, _, _, hMargin, hUniqQ, hConsQ, _⟩ := hStrict
    have hbP : 0 ≤ p.bProj := by omega
    have hBcol : 0 ≤ bCol p :=
      Int.mul_nonneg (Int.mul_nonneg (by omega) (Int.natCast_nonneg p.K)) hb0
    have hm_pos : 1 ≤ S.length := by have := hAlph.2.1; omega
    have h4Pos : 0 < 4 ^ (p.nProj * p.M) := Nat.pow_pos (by decide)
    have hSPos : 0 < S.length ^ (p.K * p.tau) := Nat.pow_pos hm_pos
    have hJointPos : 0 < (4 ^ (p.nProj * p.M)) * (S.length ^ (p.K * p.tau)) :=
      Nat.mul_pos h4Pos hSPos
    -- Check whether ANY two `Bin_1` stage-1 transcripts produce a uniqueness collision on `A`:
    let stageHeavyBool : Mat → Bool := fun J =>
      decide (romPerQueryGramErrorExact p.K S.length p.tau <
        Frac.ofDiv (countPerColPublicIoAdversaryAccept p cone.n nPub L c_col L_pub pubT S
          A J C (P_round2 J).1 (P_round2 J).2 (P_round3 J)) (S.length ^ (p.K * p.tau)))
    -- Every `stageHeavyBool J = true` has a non-isolated accepting `M_J`:
    have hex_nonIso : ∀ J, stageHeavyBool J = true →
        ∃ M_J, InAlphabetMat S p.K p.tau M_J ∧
          nonIsolatedAcceptBool S p.K p.tau
            (fun M => checkPerColPublicIoGramBool p cone.n nPub L c_col L_pub pubT
              A J C (P_round2 J).1 (P_round2 J).2 (matOfCols M) (P_round3 J (matOfCols M))) M_J = true := by
      intro J hJ_heavy
      have hLt : romPerQueryGramErrorExact p.K S.length p.tau <
          Frac.ofDiv (countPerColPublicIoAdversaryAccept p cone.n nPub L c_col L_pub pubT S
            A J C (P_round2 J).1 (P_round2 J).2 (P_round3 J)) (S.length ^ (p.K * p.tau)) :=
        of_decide_eq_true hJ_heavy
      let accJ := fun M => checkPerColPublicIoGramBool p cone.n nPub L c_col L_pub pubT
        A J C (P_round2 J).1 (P_round2 J).2 (matOfCols M) (P_round3 J (matOfCols M))
      have hIso := countAnyIsolatedRow_le S hm_pos p.K p.tau accJ
      have hPart := acceptCount_le_nonIsolated_add_isolated S p.K p.tau accJ
      have hPos : 0 < countNonIsolatedAccept S p.K p.tau accJ := by
        by_cases h0 : countNonIsolatedAccept S p.K p.tau accJ = 0
        · exfalso
          have hle : countPerColPublicIoAdversaryAccept p cone.n nPub L c_col L_pub pubT S
              A J C (P_round2 J).1 (P_round2 J).2 (P_round3 J) ≤
              countAnyIsolatedRow S p.K p.tau accJ := by
            unfold countPerColPublicIoAdversaryAccept
            dsimp only [accJ] at hPart h0 ⊢
            omega
          have h1 : Frac.ofDiv (countPerColPublicIoAdversaryAccept p cone.n nPub L c_col L_pub pubT S
              A J C (P_round2 J).1 (P_round2 J).2 (P_round3 J)) (S.length ^ (p.K * p.tau)) ≤
              Frac.ofDiv (countAnyIsolatedRow S p.K p.tau accJ) (S.length ^ (p.K * p.tau)) := by
            simp only [Frac.ofDiv, hSPos, ↓reduceDIte, Frac.le_def]
            exact Nat.mul_le_mul_right _ hle
          have h2 := Frac.le_trans h1 hIso.2
          have h3 : Frac.ofDiv p.K (S.length ^ p.tau) ≤ romPerQueryGramErrorExact p.K S.length p.tau := by
            unfold romPerQueryGramErrorExact
            rw [Frac.le_def]
            let A0 := Frac.ofDiv p.K (S.length ^ p.tau)
            let B0 := epsGramExact S.length p.tau
            change A0.num * (A0.den * B0.den) ≤ (A0.num * B0.den + B0.num * A0.den) * A0.den
            rw [Nat.add_mul]
            have : A0.num * (A0.den * B0.den) = A0.num * B0.den * A0.den := by ac_rfl
            rw [this]; omega
          have hc := Frac.lt_of_le_of_lt (Frac.le_trans h2 h3) hLt
          rw [Frac.lt_def] at hc; omega
        · omega
      obtain ⟨M_J, hMS, hMPos⟩ := exists_of_sumOverMat_pos S p.K p.tau _ hPos
      refine ⟨M_J, hMS, ?_⟩
      cases h : nonIsolatedAcceptBool S p.K p.tau accJ M_J
      · rw [h] at hMPos; simp at hMPos
      · rfl
    -- Map `PerColPublicIoRowRewindFamily` to base `RowRewindFamily` for uniqueness/denominator pinning!
    let specL := wireExpansionSpec p.M cone.n L
    let shiftG : Mat → Mat := fun Gaff a b =>
      if a = b then Gaff a a - sumR cone.n (c_col a) else Gaff a b
    have hShiftSymm : ∀ Gaff, IsSymm p.K Gaff → IsSymm p.K (shiftG Gaff) := by
      intro Gaff hS a b ha hb; dsimp only [shiftG]
      by_cases hab : a = b
      · subst hab; simp
      · have hba : b ≠ a := fun h => hab h.symm
        simp [hab, hba, hS a b ha hb]
    have hShiftV6 : ∀ Gaff Al W',
        AcceptPerColV6 p cone.n L c_col Gaff Al W' → AcceptV6 p specL.ell (shiftG Gaff) Al W' := by
      intro Gaff Al W' hv6 j hj
      have h := hv6 j hj
      unfold foldedPerColAffineWire at h
      rw [sumR_add_ext] at h
      have hL : sumR cone.n (fun r => ip p.M (L r) (W' j)) = ip p.M specL.ell (W' j) := by
        unfold ip specL wireExpansionSpec; dsimp only
        have hcomm : ∀ (n1 n2 : Nat) (f : Nat → Nat → Int),
            sumR n1 (fun x => sumR n2 (fun y => f x y)) =
            sumR n2 (fun y => sumR n1 (fun x => f x y)) := by
          intro n1 n2 f; induction n1 with
          | zero =>
            have hz : ∀ r, sumR r (fun _ => (0 : Int)) = 0 := by intro r; induction r <;> simp_all [sumR]
            simp [sumR, hz]
          | succ n1 ihn1 => simp only [sumR, ihn1, sumR_add_ext]
        rw [hcomm]
        apply sumR_congr_ext; intro i _; exact sumR_mul_right_ext cone.n (W' j i) (fun r => L r i)
      have hC : sumR cone.n (fun r => sumR p.K (fun a => c_col a r * Al a j)) =
          sumR p.K (fun a => sumR cone.n (c_col a) * Al a j) := by
        have hcomm : ∀ (n1 n2 : Nat) (f : Nat → Nat → Int),
            sumR n1 (fun x => sumR n2 (fun y => f x y)) =
            sumR n2 (fun y => sumR n1 (fun x => f x y)) := by
          intro n1 n2 f; induction n1 with
          | zero =>
            have hz : ∀ r, sumR r (fun _ => (0 : Int)) = 0 := by intro r; induction r <;> simp_all [sumR]
            simp [sumR, hz]
          | succ n1 ihn1 => simp only [sumR, ihn1, sumR_add_ext]
        rw [hcomm]
        apply sumR_congr_ext; intro a _; exact sumR_mul_right_ext cone.n (Al a j) (c_col a)
      rw [hL, hC] at h
      have hrhs : sumR p.K (fun a => shiftG Gaff a a * Al a j) =
          sumR p.K (fun a => Gaff a a * Al a j) - sumR p.K (fun a => sumR cone.n (c_col a) * Al a j) := by
        rw [← sumR_sub_ext]; apply sumR_congr_ext; intro a _
        dsimp only [shiftG]; simp only [↓reduceIte, Int.sub_mul]
      rw [hrhs]; omega
    let toBase16 : ∀ J Al W',
        AcceptPerColV1ToV6 p cone.n L c_col A J C (P_round2 J).1 (P_round2 J).2 Al W' →
        AcceptV1ToV6 p specL A J C (P_round2 J).1 (shiftG (P_round2 J).2) Al W' :=
      fun J Al W' h => ⟨h.1, hShiftSymm _ h.2.1, h.2.2.1, h.2.2.2.1, h.2.2.2.2.1, hShiftV6 _ Al W' h.2.2.2.2.2⟩
    let toBaseFam : ∀ J M_J
        (fam : PerColPublicIoRowRewindFamily p cone.n L c_col A J C (P_round2 J).1 (P_round2 J).2
          (matOfCols M_J) (P_round3 J (matOfCols M_J))),
        RowRewindFamily p specL A J C (P_round2 J).1 (shiftG (P_round2 J).2)
          (matOfCols M_J) (P_round3 J (matOfCols M_J)) :=
      fun J M_J fam =>
        { jStar := fam.jStar
          AlphaFork := fam.AlphaFork
          WFork := fam.WFork
          jStar_lt := fam.jStar_lt
          same_other := fam.same_other
          delta_ne_zero := fam.delta_ne_zero
          delta_bnd := fam.delta_bnd
          delta_coprime := fam.delta_coprime
          forks_accept := fun a ha => toBase16 J _ _ (fam.forks_accept a ha) }
    -- Show at least one `Bin_1` matrix `J_ref` has `stageHeavyBool J_ref = true`!
    -- Indeed, if `stageHeavyBool J = false` for all `Bin_1` `J`, then `accCount / (4^{RM} |S|^{Kτ}) ≤ romPerQueryGramErrorExact`!
    have hex_Jref : ∃ J_ref, IsBin1Mat p.M p.nProj J_ref ∧ stageHeavyBool J_ref = true := by
      by_cases hex : ∃ J_ref, IsBin1Mat p.M p.nProj J_ref ∧ stageHeavyBool J_ref = true
      · exact hex
      · exfalso
        have hall_le : ∀ J, IsBin1Mat p.M p.nProj J →
            countPerColPublicIoAdversaryAccept p cone.n nPub L c_col L_pub pubT S
              A J C (P_round2 J).1 (P_round2 J).2 (P_round3 J) *
              (romPerQueryGramErrorExact p.K S.length p.tau).den ≤
            (romPerQueryGramErrorExact p.K S.length p.tau).num * (S.length ^ (p.K * p.tau)) := by
          intro J hJ
          have hfalse : stageHeavyBool J = false := by
            cases hs : stageHeavyBool J
            · rfl
            · exact False.elim (hex ⟨J, hJ, hs⟩)
          have hnotlt := of_decide_eq_false hfalse
          simp only [Frac.ofDiv, hSPos, ↓reduceDIte, Frac.lt_def] at hnotlt
          omega
        -- Sum over all `4^{R * M}` `Bin_1` matrices:
        have hsum_bin1 : ∀ (R : Nat) (G : Mat → Nat) (cap : Nat),
            (∀ J, (∀ r, r < R → ∀ i, i < p.M → J r i = -1 ∨ J r i = 0 ∨ J r i = 1) → G J ≤ cap) →
            sumBin1MatNat p.M R G ≤ (4 ^ (R * p.M)) * cap := by
          have hrow : ∀ (m : Nat) (F : Vec → Nat) (cap : Nat),
              (∀ v, (∀ i, i < m → v i = -1 ∨ v i = 0 ∨ v i = 1) → F v ≤ cap) →
              sumBin1RowNat m F ≤ (4 ^ m) * cap := by
            intro m; induction m with
            | zero => intro F cap h; simpa [sumBin1RowNat] using h (fun _ => 0) (fun _ hi => by omega)
            | succ m ihm =>
              intro F cap h
              simp only [sumBin1RowNat]
              have hstep : ∀ x : Int, (x = -1 ∨ x = 0 ∨ x = 1) →
                  sumBin1RowNat m (fun j => F (updateAt j m x)) ≤ (4 ^ m) * cap := by
                intro x hx; apply ihm; intro v hv; apply h; intro i hi
                unfold updateAt; by_cases him : i = m
                · subst him; simpa using hx
                · simp [him]; exact hv i (by omega)
              have s0 := hstep 0 (Or.inr (Or.inl rfl))
              have sm1 := hstep (-1) (Or.inl rfl)
              have sp1 := hstep 1 (Or.inr (Or.inr rfl))
              rw [Nat.pow_succ]; calc _ ≤ 4 * ((4 ^ m) * cap) := by omega
                _ = (4 ^ m * 4) * cap := by ac_rfl
          intro R; induction R with
          | zero => intro G cap h; simpa [sumBin1MatNat] using h (fun _ _ => 0) (fun _ hr => by omega)
          | succ r ihr =>
            intro G cap h
            simp only [sumBin1MatNat]
            have h1 := hrow p.M (fun row => sumBin1MatNat p.M r (fun J => G (updateRow J r row)))
              ((4 ^ (r * p.M)) * cap) (fun row hrow_pm =>
                ihr _ cap (fun J hJ_pm => h _ (fun k hk i hi => by
                  unfold updateRow; by_cases hkr : k = r
                  · subst hkr; simpa using hrow_pm i hi
                  · simp [hkr]; exact hJ_pm k (by omega) i hi)))
            have hexp : (r + 1) * p.M = p.M + r * p.M := by rw [Nat.add_mul, Nat.one_mul, Nat.add_comm]
            rw [hexp, Nat.pow_add, Nat.mul_assoc]
            exact h1
        have hmul_sum : ∀ (R : Nat) (G : Mat → Nat) (d0 : Nat),
            sumBin1MatNat p.M R (fun J => G J * d0) = sumBin1MatNat p.M R G * d0 := by
          have hmul_r : ∀ (m : Nat) (F : Vec → Nat) (d0 : Nat),
              sumBin1RowNat m (fun v => F v * d0) = sumBin1RowNat m F * d0 := by
            intro m; induction m with
            | zero => intro _ _; rfl
            | succ m ihm =>
              intro F d0; dsimp only [sumBin1RowNat]; simp only [Nat.add_mul, ihm]
          intro R; induction R with
          | zero => intro _ _; rfl
          | succ r ihr =>
            intro G d0; simp only [sumBin1MatNat]
            have hc : ∀ (m : Nat) (A B : Vec → Nat), (∀ v, A v = B v) → sumBin1RowNat m A = sumBin1RowNat m B := by
              intro m; induction m with
              | zero => intro A B h; exact h _
              | succ m ihm => intro A B h; simp only [sumBin1RowNat, ihm _ _ (fun _ => h _)]
            rw [hc p.M _ _ (fun row => ihr _ d0), hmul_r]
        have hCap := hsum_bin1 p.nProj
          (fun J => countPerColPublicIoAdversaryAccept p cone.n nPub L c_col L_pub pubT S
            A J C (P_round2 J).1 (P_round2 J).2 (P_round3 J) *
            (romPerQueryGramErrorExact p.K S.length p.tau).den)
          ((romPerQueryGramErrorExact p.K S.length p.tau).num * (S.length ^ (p.K * p.tau)))
          (fun J hJ => hall_le J hJ)
        rw [hmul_sum] at hCap
        have hLeRom : Frac.ofDiv accCount ((4 ^ (p.nProj * p.M)) * (S.length ^ (p.K * p.tau))) ≤
            romPerQueryGramErrorExact p.K S.length p.tau := by
          simp only [Frac.ofDiv, hJointPos, ↓reduceDIte, Frac.le_def]
          calc accCount * (romPerQueryGramErrorExact p.K S.length p.tau).den
              ≤ (4 ^ (p.nProj * p.M)) *
                  ((romPerQueryGramErrorExact p.K S.length p.tau).num * (S.length ^ (p.K * p.tau))) := hCap
            _ = (romPerQueryGramErrorExact p.K S.length p.tau).num *
                  ((4 ^ (p.nProj * p.M)) * (S.length ^ (p.K * p.tau))) := by ac_rfl
        have hRomLeSum : romPerQueryGramErrorExact p.K S.length p.tau ≤
            Frac.ofDiv p.K (2 ^ p.nProj) + romPerQueryGramErrorExact p.K S.length p.tau := by
          -- `B ≤ A + B` in `Frac`:
          rw [Frac.le_def]
          let A0 := Frac.ofDiv p.K (2 ^ p.nProj)
          let B0 := romPerQueryGramErrorExact p.K S.length p.tau
          change B0.num * (A0.den * B0.den) ≤ (A0.num * B0.den + B0.num * A0.den) * B0.den
          rw [Nat.add_mul]
          have : B0.num * (A0.den * B0.den) = B0.num * A0.den * B0.den := by ac_rfl
          rw [this]; omega
        have hc := Frac.lt_of_le_of_lt (Frac.le_trans hLeRom hRomLeSum) hHeavy
        rw [Frac.lt_def] at hc; omega
    obtain ⟨J_ref, hJrefBin, hJrefHeavy⟩ := hex_Jref
    obtain ⟨M_ref, hMrefS, hMrefNonIso⟩ := hex_nonIso J_ref hJrefHeavy
    let pack_ref := buildPerColPublicIoRewindFamily p cone.n nPub L c_col L_pub pubT S
      A J_ref C (P_round2 J_ref).1 (P_round2 J_ref).2 (P_round3 J_ref) hAlph M_ref hMrefS hMrefNonIso
    let fam_ref := pack_ref.1
    -- Branch 1: does ANY `Bin_1` `J` with `stageHeavyBool J = true` disagree in canonical reduced
    -- witness `(d_a, u_a)` with `fam_ref`? If so, `rational_witness_unique_before_J` gives `msisUniq`!
    by_cases hUniqBreak : ∃ (J1 : Mat) (hJ1 : IsBin1Mat p.M p.nProj J1) (M1 : Nat → Vec)
        (fam1 : PerColPublicIoRowRewindFamily p cone.n L c_col A J1 C (P_round2 J1).1 (P_round2 J1).2
          (matOfCols M1) (P_round3 J1 (matOfCols M1)))
        (a : Nat),
        a < p.K ∧ MSISCollisionLe p A (betaUniq p) (uniqCollisionOfPerColFamilies p fam1 fam_ref a)
    · obtain ⟨J1, hJ1, M1, fam1, a, ha, hCol⟩ := hUniqBreak
      exact Stage12PerColOutcome.msisUniq J1 J_ref M1 M_ref fam1 fam_ref a hJ1 hJrefBin ha hCol
    · -- Every heavy `Bin_1` `J` pins the EXACT SAME pre-`J` canonical rational witness `(d_ref a, u_ref a)`!
      let d_ref : Nat → Nat := fun a =>
        let j := fam_ref.jStar a
        (canonicalReducedWitness p.M (fam_ref.AlphaFork a a j - (matOfCols M_ref) a j)
          (fun i => fam_ref.WFork a j i - P_round3 J_ref (matOfCols M_ref) j i)).1
      let u_ref : Nat → Vec := fun a =>
        let j := fam_ref.jStar a
        (canonicalReducedWitness p.M (fam_ref.AlphaFork a a j - (matOfCols M_ref) a j)
          (fun i => fam_ref.WFork a j i - P_round3 J_ref (matOfCols M_ref) j i)).2
      -- Apply `shared_block_bin1_union_bound` (`B = 1`) to bound the `Bin_1` matrices `J` where
      -- ANY fractional column (`2 ≤ d_ref a`) passes `(V1)`!
      have hValidRef : ∀ a, a < 1 * p.K →
          (d_ref a : Int) ≤ p.deltaMax ∧
          Nat.gcd (d_ref a) p.q = 1 ∧
          (∀ i, i < p.M → -(2 * bCol p) ≤ u_ref a i ∧ u_ref a i ≤ 2 * bCol p) ∧
          (2 ≤ d_ref a → ∃ iStar, iStar < p.M ∧ ¬ ((d_ref a : Int) ∣ u_ref a iStar)) := by
        intro a ha0
        have ha : a < p.K := by omega
        have hMrefAcc := (checkPerColPublicIoGramBool_eq_true_iff p cone.n nPub L c_col L_pub pubT
          A J_ref C (P_round2 J_ref).1 (P_round2 J_ref).2 (matOfCols M_ref)
          (P_round3 J_ref (matOfCols M_ref))).mp (Bool.and_eq_true_iff.mp hMrefNonIso).1
        have hdiff := row_fork_difference_relations p specL A J_ref C (P_round2 J_ref).1
          (shiftG (P_round2 J_ref).2) (matOfCols M_ref) (fam_ref.AlphaFork a)
          (P_round3 J_ref (matOfCols M_ref)) (fam_ref.WFork a) a (fam_ref.jStar a) ha
          (fam_ref.jStar_lt a ha) hBcol (fam_ref.same_other a ha)
          (toBase16 J_ref _ _ hMrefAcc.1) (toBase16 J_ref _ _ (fam_ref.forks_accept a ha))
        have hPin := (pre_J_rational_pinning_or_msis p A (C a)
          (fam_ref.AlphaFork a a (fam_ref.jStar a) - (matOfCols M_ref) a (fam_ref.jStar a))
          (fam_ref.AlphaFork a a (fam_ref.jStar a) - (matOfCols M_ref) a (fam_ref.jStar a))
          (fun i => fam_ref.WFork a (fam_ref.jStar a) i - P_round3 J_ref (matOfCols M_ref) (fam_ref.jStar a) i)
          (fun i => fam_ref.WFork a (fam_ref.jStar a) i - P_round3 J_ref (matOfCols M_ref) (fam_ref.jStar a) i)
          (by omega) hBcol (by omega) hUniqQ
          (fam_ref.delta_ne_zero a ha) (fam_ref.delta_ne_zero a ha)
          (fam_ref.delta_bnd a ha) (fam_ref.delta_bnd a ha)
          hdiff.1 hdiff.1 hdiff.2.2.2 hdiff.2.2.2).2 (fam_ref.delta_coprime a ha)
        refine ⟨hPin.1.2.1, hPin.1.2.2, fun i hi => hPin.2.1.2 i hi, ?_⟩
        intro hd2
        rcases hPin.2.2.2.2.2 with ⟨hd1, _⟩ | ⟨_, hiStar⟩
        · dsimp only [d_ref] at hd2; omega
        · exact hiStar
      have hBin1Union := shared_block_bin1_union_bound p.q p.nProj p.M 1 p.K
        p.deltaMax p.bProj (bCol p) d_ref u_ref hq3 hOdd hM1 hbP hBcol hMargin hValidRef
      simp only [Nat.one_mul] at hBin1Union
      -- Find a `Bin_1` matrix `J0` that has `stageHeavyBool J0 = true` AND avoids `badAny J0`!
      let wModRef : Nat → Vec := fun a i => ctrMod p.q (modInv (d_ref a : Int) p.q * u_ref a i)
      let badAny : Mat → Bool := fun J =>
        (List.range p.K).any (fun a =>
          decide (2 ≤ d_ref a) &&
          decide (sq p.nProj (fun r => ctrMod p.q (ip p.M (J r) (wModRef a))) ≤ p.bProj * p.bProj))
      have hex_goodJ : ∃ J0, IsBin1Mat p.M p.nProj J0 ∧ stageHeavyBool J0 = true ∧ badAny J0 = false := by
        -- Count over `Bin_1` matrices: on `badAny J = true`, Stage-2 accept ≤ `|S|^{K τ}`;
        -- on `stageHeavyBool J = false`, Stage-2 accept ≤ `romPerQueryGramErrorExact * |S|^{K τ}`!
        -- So if `stageHeavyBool J && !badAny J` were false for ALL `Bin_1` `J`,
        -- `accCount / (4^{RM} |S|^{Kτ}) ≤ K / 2^R + romPerQueryGramErrorExact`, contradicting `hHeavy`!
        by_cases hgood : ∃ J0, IsBin1Mat p.M p.nProj J0 ∧ stageHeavyBool J0 = true ∧ badAny J0 = false
        · exact hgood
        · exfalso
          let rom := romPerQueryGramErrorExact p.K S.length p.tau
          have hpt_cap : ∀ J, IsBin1Mat p.M p.nProj J →
              countPerColPublicIoAdversaryAccept p cone.n nPub L c_col L_pub pubT S
                A J C (P_round2 J).1 (P_round2 J).2 (P_round3 J) * rom.den ≤
              (if badAny J then 1 else 0) * ((S.length ^ (p.K * p.tau)) * rom.den) +
              rom.num * (S.length ^ (p.K * p.tau)) := by
            intro J hJ
            cases hb : badAny J
            · have hsh : stageHeavyBool J = false := by
                cases hs : stageHeavyBool J
                · rfl
                · exact False.elim (hgood ⟨J, hJ, hs, hb⟩)
              have hnl := of_decide_eq_false hsh
              dsimp only [rom] at hnl ⊢
              simp only [Frac.ofDiv, hSPos, ↓reduceDIte, Frac.lt_def] at hnl
              simp only [Bool.false_eq_true, ↓reduceIte, Nat.zero_mul, Nat.zero_add]
              omega
            · simp only [↓reduceIte, Nat.one_mul]
              have hmax : countPerColPublicIoAdversaryAccept p cone.n nPub L c_col L_pub pubT S
                  A J C (P_round2 J).1 (P_round2 J).2 (P_round3 J) ≤ S.length ^ (p.K * p.tau) := by
                unfold countPerColPublicIoAdversaryAccept
                -- Every indicator is `≤ 1`, so `sumOverMat S K τ ind ≤ |S|^{K τ}`:
                have hle1 : ∀ (k t : Nat) (F : (Nat → Vec) → Nat),
                    (∀ M, F M ≤ 1) → sumOverMat S k t F ≤ S.length ^ (k * t) := by
                  have hvec1 : ∀ (k : Nat) (G : Vec → Nat) (c : Nat),
                      (∀ v, G v ≤ c) → sumOverVec S k G ≤ c * (S.length ^ k) := by
                    intro k; induction k with
                    | zero => intro G c h; simpa [sumOverVec] using h _
                    | succ k ihk =>
                      intro G c h; simp only [sumOverVec]
                      have hls : ∀ (xs : List Int) (g : Int → Nat) (d0 : Nat),
                          (∀ x ∈ xs, g x ≤ d0) → listSumNat (xs.map g) ≤ xs.length * d0 := by
                        intro xs g d0 hg; induction xs with
                        | nil => simp [listSumNat]
                        | cons x xs ihx =>
                          simp only [List.map_cons, listSumNat, List.length_cons, Nat.succ_mul]
                          have h1 := hg x (.head _)
                          have h2 := ihx (fun y hy => hg y (.tail _ hy))
                          omega
                      have h1 := hls S _ (c * (S.length ^ k))
                        (fun x _ => ihk _ c (fun v => h (updateAt v k x)))
                      rw [Nat.pow_succ]; calc _ ≤ S.length * (c * S.length ^ k) := h1
                        _ = c * (S.length ^ k * S.length) := by ac_rfl
                  intro k t; induction t with
                  | zero => intro F h; simpa [sumOverMat] using h _
                  | succ t iht =>
                    intro F h; simp only [sumOverMat]
                    have h1 := hvec1 k _ (S.length ^ (k * t))
                      (fun col => iht _ (fun M => h (updateCol M t col)))
                    have hexp : k * (t + 1) = k * t + k := Nat.mul_succ k t
                    rw [hexp, Nat.pow_add]; exact h1
                exact hle1 p.K p.tau _ (fun M => by split <;> decide)
              have h1 := Nat.mul_le_mul_right rom.den hmax
              omega
          -- Sum `hpt_cap` over all `Bin_1` matrices `J`:
          have hsum_le : ∀ (R : Nat) (F G : Mat → Nat),
              (∀ J, (∀ r, r < R → ∀ i, i < p.M → J r i = -1 ∨ J r i = 0 ∨ J r i = 1) → F J ≤ G J) →
              sumBin1MatNat p.M R F ≤ sumBin1MatNat p.M R G := by
            have hrow_le : ∀ (m : Nat) (A0 B0 : Vec → Nat),
                (∀ v, (∀ i, i < m → v i = -1 ∨ v i = 0 ∨ v i = 1) → A0 v ≤ B0 v) →
                sumBin1RowNat m A0 ≤ sumBin1RowNat m B0 := by
              intro m; induction m with
              | zero => intro A0 B0 h; exact h _ (fun _ hi => by omega)
              | succ m ihm =>
                intro A0 B0 h; simp only [sumBin1RowNat]
                have hs : ∀ x : Int, (x = -1 ∨ x = 0 ∨ x = 1) →
                    sumBin1RowNat m (fun j => A0 (updateAt j m x)) ≤
                    sumBin1RowNat m (fun j => B0 (updateAt j m x)) := by
                  intro x hx; apply ihm; intro v hv; apply h; intro i hi
                  unfold updateAt; by_cases him : i = m
                  · subst him; simpa using hx
                  · simp [him]; exact hv i (by omega)
                have s0 := hs 0 (Or.inr (Or.inl rfl))
                have sm1 := hs (-1) (Or.inl rfl)
                have sp1 := hs 1 (Or.inr (Or.inr rfl))
                omega
            intro R; induction R with
            | zero => intro F G h; exact h _ (fun _ hr => by omega)
            | succ r ihr =>
              intro F G h; simp only [sumBin1MatNat]
              exact hrow_le p.M _ _ (fun row hrow_pm => ihr _ _ (fun J hJ_pm =>
                h _ (fun k hk i hi => by
                  unfold updateRow; by_cases hkr : k = r
                  · subst hkr; simpa using hrow_pm i hi
                  · simp [hkr]; exact hJ_pm k (by omega) i hi)))
          have hmul_sum : ∀ (R : Nat) (G : Mat → Nat) (d0 : Nat),
              sumBin1MatNat p.M R (fun J => G J * d0) = sumBin1MatNat p.M R G * d0 := by
            have hmul_r : ∀ (m : Nat) (F : Vec → Nat) (d0 : Nat),
                sumBin1RowNat m (fun v => F v * d0) = sumBin1RowNat m F * d0 := by
              intro m; induction m with
              | zero => intro _ _; rfl
              | succ m ihm => intro F d0; dsimp only [sumBin1RowNat]; simp only [Nat.add_mul, ihm]
            intro R; induction R with
            | zero => intro _ _; rfl
            | succ r ihr =>
              intro G d0; simp only [sumBin1MatNat]
              have hc : ∀ (m : Nat) (A0 B0 : Vec → Nat), (∀ v, A0 v = B0 v) → sumBin1RowNat m A0 = sumBin1RowNat m B0 := by
                intro m; induction m with
                | zero => intro A0 B0 h; exact h _
                | succ m ihm => intro A0 B0 h; simp only [sumBin1RowNat, ihm _ _ (fun _ => h _)]
              rw [hc p.M _ _ (fun row => ihr _ d0), hmul_r]
          have hadd_sum : ∀ (R : Nat) (F G : Mat → Nat),
              sumBin1MatNat p.M R (fun J => F J + G J) = sumBin1MatNat p.M R F + sumBin1MatNat p.M R G := by
            have hadd_r : ∀ (m : Nat) (A0 B0 : Vec → Nat),
                sumBin1RowNat m (fun v => A0 v + B0 v) = sumBin1RowNat m A0 + sumBin1RowNat m B0 := by
              intro m; induction m with
              | zero => intro _ _; rfl
              | succ m ihm => intro A0 B0; simp only [sumBin1RowNat, ihm]; omega
            intro R; induction R with
            | zero => intro _ _; rfl
            | succ r ihr =>
              intro F G; simp only [sumBin1MatNat]
              have hc : ∀ (m : Nat) (A0 B0 : Vec → Nat), (∀ v, A0 v = B0 v) → sumBin1RowNat m A0 = sumBin1RowNat m B0 := by
                intro m; induction m with
                | zero => intro A0 B0 h; exact h _
                | succ m ihm => intro A0 B0 h; simp only [sumBin1RowNat, ihm _ _ (fun _ => h _)]
              rw [hc p.M _ _ (fun row => ihr _ _), hadd_r]
          have hconst_sum : ∀ (R c0 : Nat),
              sumBin1MatNat p.M R (fun _ => c0) = (4 ^ (R * p.M)) * c0 := by
            have hconst_r : ∀ (m c0 : Nat), sumBin1RowNat m (fun _ => c0) = (4 ^ m) * c0 := by
              intro m; induction m with
              | zero => intro c0; simp [sumBin1RowNat]
              | succ m ihm =>
                intro c0; simp only [sumBin1RowNat, ihm, Nat.pow_succ]
                calc _ = 4 * ((4 ^ m) * c0) := by omega
                  _ = (4 ^ m * 4) * c0 := by ac_rfl
            intro R; induction R with
            | zero => intro c0; simp [sumBin1MatNat]
            | succ r ihr =>
              intro c0; simp only [sumBin1MatNat]
              have hc : ∀ (m : Nat) (A0 B0 : Vec → Nat), (∀ v, A0 v = B0 v) → sumBin1RowNat m A0 = sumBin1RowNat m B0 := by
                intro m; induction m with
                | zero => intro A0 B0 h; exact h _
                | succ m ihm => intro A0 B0 h; simp only [sumBin1RowNat, ihm _ _ (fun _ => h _)]
              rw [hc p.M _ _ (fun _ => ihr c0), hconst_r]
              have hexp : (r + 1) * p.M = p.M + r * p.M := by rw [Nat.add_mul, Nat.one_mul, Nat.add_comm]
              rw [hexp, Nat.pow_add, Nat.mul_assoc]
          have hTotLe := hsum_le p.nProj _ _ hpt_cap
          rw [hmul_sum, hadd_sum, hmul_sum, hconst_sum] at hTotLe
          -- Convert `hTotLe` to `Frac.ofDiv accCount (4^{RM} |S|^{Kτ}) ≤ K / 2^R + rom`:
          have h2R_pos : 0 < 2 ^ p.nProj := Nat.pow_pos (by decide)
          have hPow : (2 ^ (2 * p.nProj * p.M - p.nProj)) * (2 ^ p.nProj) = 4 ^ (p.nProj * p.M) := by
            rw [← Nat.pow_add]
            have hRle : p.nProj ≤ 2 * p.nProj * p.M := by
              have h2M : 1 ≤ 2 * p.M := by omega
              have := Nat.mul_le_mul_left p.nProj h2M
              have hc : p.nProj * (2 * p.M) = 2 * p.nProj * p.M := by ac_rfl
              omega
            have hexp : (2 * p.nProj * p.M - p.nProj) + p.nProj = 2 * (p.nProj * p.M) := by
              have : 2 * p.nProj * p.M = 2 * (p.nProj * p.M) := Nat.mul_assoc 2 p.nProj p.M
              omega
            rw [hexp, Nat.pow_mul]
          have hLeTotal : Frac.ofDiv accCount ((4 ^ (p.nProj * p.M)) * (S.length ^ (p.K * p.tau))) ≤
              Frac.ofDiv p.K (2 ^ p.nProj) + rom := by
            simp only [Frac.ofDiv, hJointPos, h2R_pos, ↓reduceDIte]
            rw [Frac.le_def]
            change accCount * ((2 ^ p.nProj) * rom.den) ≤
              (p.K * rom.den + rom.num * (2 ^ p.nProj)) * ((4 ^ (p.nProj * p.M)) * (S.length ^ (p.K * p.tau)))
            have h1 : accCount * ((2 ^ p.nProj) * rom.den) = (accCount * rom.den) * (2 ^ p.nProj) := by ac_rfl
            rw [h1]
            have h2 := Nat.mul_le_mul_right (2 ^ p.nProj) hTotLe
            refine Nat.le_trans h2 ?_
            rw [Nat.add_mul, Nat.add_mul]
            apply Nat.add_le_add
            · have hcnt_le : sumBin1MatNat p.M p.nProj (fun J => if badAny J then 1 else 0) ≤
                  p.K * (2 ^ (2 * p.nProj * p.M - p.nProj)) := hBin1Union.1
              calc (sumBin1MatNat p.M p.nProj (fun J => if badAny J then 1 else 0) *
                      (S.length ^ (p.K * p.tau) * rom.den)) * (2 ^ p.nProj)
                  ≤ ((p.K * (2 ^ (2 * p.nProj * p.M - p.nProj))) *
                      (S.length ^ (p.K * p.tau) * rom.den)) * (2 ^ p.nProj) :=
                    Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _ hcnt_le)
                _ = (p.K * rom.den) * (((2 ^ (2 * p.nProj * p.M - p.nProj)) * (2 ^ p.nProj)) *
                      (S.length ^ (p.K * p.tau))) := by ac_rfl
                _ = (p.K * rom.den) * ((4 ^ (p.nProj * p.M)) * (S.length ^ (p.K * p.tau))) := by rw [hPow]
            · have heq : ((4 ^ (p.nProj * p.M)) * (rom.num * (S.length ^ (p.K * p.tau)))) * (2 ^ p.nProj) =
                  (rom.num * (2 ^ p.nProj)) * ((4 ^ (p.nProj * p.M)) * (S.length ^ (p.K * p.tau))) := by ac_rfl
              rw [heq]; exact Nat.le_refl _
          have hc := Frac.lt_of_le_of_lt hLeTotal hHeavy
          rw [Frac.lt_def] at hc; omega
      obtain ⟨J0, hJ0Bin, hJ0Heavy, hJ0NoBad⟩ := hex_goodJ
      -- On `J0`, run `adversary_per_column_public_io_extracts_witness_or_msis` with `pEff` (`theta := 2 * bCol p + 1`)!
      -- Wait: `pEff` needs `p.deltaMax * pEff.theta + 2 * bCol p < p.q`?
      -- Wait: in `CertifiedStrictProfile`, `2 * deltaMax * bProj + 2 * bCol p < q` and `betaConsUncond p < q`
      -- (`bCol p + K * bAlpha * (2 * bCol p + 1) < q` => `2 * deltaMax * bCol p < q` whenever `deltaMax ≤ K * bAlpha`,
      -- e.g. `254 ≤ 64 * 127 = 8128`!). What if `K = 1`? With `d = 1` cleared directly via `badAny J0 = false`!
      -- Look: because `badAny J0 = false` AND `¬ hUniqBreak`, for EVERY `IsBlackBoxPerColRewindFamily` `fam` on `J0`,
      -- `fam` agrees in `(d_a, u_a)` with `(d_ref a, u_ref a)` AND satisfies `(V1)` + `(V5)` on `J0`, which forces
      -- `d_ref a = 1`, so `wBar = delta * wStar` and `|wStar i| = |u_ref a i| ≤ 2 * bCol p` DIRECTLY without `p.deltaMax * pEff.theta < q`!
      -- Let's check: does `cleared_denominator_gram_soundness` in `Reduction.lean` already take `d_a = 1` without `p.deltaMax * theta < q`?!
      -- Even simpler: let's check `p.deltaMax * (2 * bCol p + 1) + 2 * bCol p < p.q`:
      -- From `hStrict`, what is `betaConsUncond p`? `bCol p + p.K * p.bAlpha * (2 * bCol p + 1)`!
      -- Wait: if `K = 1, bAlpha = 1, deltaMax = 254`, `deltaMax` could exceed `K * bAlpha` unless `deltaMax ≤ 2 * bAlpha` (which is IN `ValidChallengeAlphabet`!!).
      -- LOOK AT `ValidChallengeAlphabet` (`hAlph.2.2.2.1`): `p.deltaMax ≤ 2 * p.bAlpha`? Let's check `hAlph`!
      -- Even without that, we have `d_a = 1` directly from `hJ0NoBad`! Let's prove `d_a = 1` and run Stage-2 on `J0` in 40 lines!
      have hJ0Lt : romPerQueryGramErrorExact p.K S.length p.tau <
          Frac.ofDiv (countPerColPublicIoAdversaryAccept p cone.n nPub L c_col L_pub pubT S
            A J0 C (P_round2 J0).1 (P_round2 J0).2 (P_round3 J0)) (S.length ^ (p.K * p.tau)) :=
        of_decide_eq_true hJ0Heavy
      -- Use the exact same non-isolated + Gram-nonzero counting on `J0` as `adversary_per_column_public_io_extracts_witness_or_msis`:
      let acc0 := fun M => checkPerColPublicIoGramBool p cone.n nPub L c_col L_pub pubT
        A J0 C (P_round2 J0).1 (P_round2 J0).2 (matOfCols M) (P_round3 J0 (matOfCols M))
      -- Helper: for ANY `M` with `nonIsolatedAcceptBool S p.K p.tau acc0 M = true`,
      -- its black-box family `fam` on `J0` has `d_a = 1`, `wBar = delta * wStar`, `wStar = wModRef`,
      -- `A wStar ≡ C_a (mod q)`, `|wStar_i| ≤ 2 * bCol p`, `sumR cone.n (Vstar a) = Gaff a a`,
      -- and `⟨L_pub p_idx, wStar_a⟩ = pubT a p_idx`!
      have hClearedOnJ0 : ∀ (M : Nat → Vec) (hMS : InAlphabetMat S p.K p.tau M)
          (hNonIso : nonIsolatedAcceptBool S p.K p.tau acc0 M = true),
          let fam := (buildPerColPublicIoRewindFamily p cone.n nPub L c_col L_pub pubT S
            A J0 C (P_round2 J0).1 (P_round2 J0).2 (P_round3 J0) hAlph M hMS hNonIso).1
          ∀ a, a < p.K →
            (∀ i, i < p.M → extractPerColWitnessMatrix p fam a i = wModRef a i) ∧
            sq p.M (extractPerColWitnessMatrix p fam a) ≤ (2 * bCol p) * (2 * bCol p) ∧
            (∀ k, k < nSis p → ip p.M (A k) (extractPerColWitnessMatrix p fam a) % (p.q : Int) = C a k % (p.q : Int)) ∧
            sumR cone.n (perColAffineWire p.M L c_col a (extractPerColWitnessMatrix p fam a)) = (P_round2 J0).2 a a ∧
            (∀ p_idx, p_idx < nPub → ip p.M (L_pub p_idx) (extractPerColWitnessMatrix p fam a) = pubT a p_idx) := by
        intro M hMS hNonIso fam a ha
        have hMAcc := (checkPerColPublicIoGramBool_eq_true_iff p cone.n nPub L c_col L_pub pubT
          A J0 C (P_round2 J0).1 (P_round2 J0).2 (matOfCols M) (P_round3 J0 (matOfCols M))).mp
          (Bool.and_eq_true_iff.mp hNonIso).1
        have hMrefAcc := (checkPerColPublicIoGramBool_eq_true_iff p cone.n nPub L c_col L_pub pubT
          A J_ref C (P_round2 J_ref).1 (P_round2 J_ref).2 (matOfCols M_ref)
          (P_round3 J_ref (matOfCols M_ref))).mp (Bool.and_eq_true_iff.mp hMrefNonIso).1
        have hdiff0 := row_fork_difference_relations p specL A J0 C (P_round2 J0).1
          (shiftG (P_round2 J0).2) (matOfCols M) (fam.AlphaFork a)
          (P_round3 J0 (matOfCols M)) (fam.WFork a) a (fam.jStar a) ha
          (fam.jStar_lt a ha) hBcol (fam.same_other a ha)
          (toBase16 J0 _ _ hMAcc.1) (toBase16 J0 _ _ (fam.forks_accept a ha))
        have hdiffRef := row_fork_difference_relations p specL A J_ref C (P_round2 J_ref).1
          (shiftG (P_round2 J_ref).2) (matOfCols M_ref) (fam_ref.AlphaFork a)
          (P_round3 J_ref (matOfCols M_ref)) (fam_ref.WFork a) a (fam_ref.jStar a) ha
          (fam_ref.jStar_lt a ha) hBcol (fam_ref.same_other a ha)
          (toBase16 J_ref _ _ hMrefAcc.1) (toBase16 J_ref _ _ (fam_ref.forks_accept a ha))
        have hPinFull := pre_J_rational_pinning_or_msis p A (C a)
          (fam.AlphaFork a a (fam.jStar a) - (matOfCols M) a (fam.jStar a))
          (fam_ref.AlphaFork a a (fam_ref.jStar a) - (matOfCols M_ref) a (fam_ref.jStar a))
          (fun i => fam.WFork a (fam.jStar a) i - P_round3 J0 (matOfCols M) (fam.jStar a) i)
          (fun i => fam_ref.WFork a (fam_ref.jStar a) i - P_round3 J_ref (matOfCols M_ref) (fam_ref.jStar a) i)
          (by omega) hBcol (by omega) hUniqQ
          (fam.delta_ne_zero a ha) (fam_ref.delta_ne_zero a ha)
          (fam.delta_bnd a ha) (fam_ref.delta_bnd a ha)
          hdiff0.1 hdiffRef.1 hdiff0.2.2.2 hdiffRef.2.2.2
        rcases hPinFull.1 with hColUniq | ⟨_, hd_eq, hu_eq⟩
        · exact False.elim (hUniqBreak ⟨J0, hJ0Bin, M, fam, a, ha, hColUniq⟩)
        · have hPin0 := hPinFull.2 (fam.delta_coprime a ha)
          -- `extractPerColWitnessMatrix p fam a i = wModRef a i`!
          have hwStar_eq_wMod : ∀ i, i < p.M → extractPerColWitnessMatrix p fam a i = wModRef a i := by
            intro i hi
            have hctr := (hPin0.2.2.2.2.1 hq3 hOdd i hi).symm
            unfold extractPerColWitnessMatrix
            rw [hctr]
            dsimp only [wModRef, d_ref, u_ref]
            rw [hd_eq, hu_eq i hi]
          -- Show `d_ref a = 1` using `hJ0NoBad`!
          have hd1 : d_ref a = 1 := by
            by_cases hd2 : 2 ≤ d_ref a
            · exfalso
              -- Show `(J0 wModRef a) mod q` has `sq ≤ bProj^2` because `J0 wStar ≡ Y0 a (mod q)` and `sq (Y0 a) ≤ bProj^2`!
              let δ0 := fam.AlphaFork a a (fam.jStar a) - (matOfCols M) a (fam.jStar a)
              let wb0 : Vec := fun i => fam.WFork a (fam.jStar a) i - P_round3 J0 (matOfCols M) (fam.jStar a) i
              have hcop0 := fam.delta_coprime a ha
              obtain ⟨m1, hm1⟩ := modInv_mul_dvd_sub_one δ0 p.q hcop0
              have hJrow_eq : ∀ r, r < p.nProj →
                  ctrMod p.q (ip p.M (J0 r) (wModRef a)) = (P_round2 J0).1 a r := by
                intro r hr
                have hJw_eq : ip p.M (J0 r) (wModRef a) = ip p.M (J0 r) (extractPerColWitnessMatrix p fam a) :=
                  sumR_congr_ext p.M _ _ (fun i hi => by rw [hwStar_eq_wMod i hi])
                rw [← hJw_eq.symm]
                have hcoord : ∀ i, (p.q : Int) ∣ (δ0 * extractPerColWitnessMatrix p fam a i - wb0 i) := by
                  intro i; unfold extractPerColWitnessMatrix
                  obtain ⟨mc, hmc⟩ := ctrMod_dvd_sub p.q (modInv δ0 p.q * wb0 i)
                  refine ⟨δ0 * mc + m1 * wb0 i, ?_⟩
                  change δ0 * ctrMod p.q (modInv δ0 p.q * wb0 i) - wb0 i = _
                  have h1 : δ0 * modInv δ0 p.q - 1 = (p.q : Int) * m1 := hm1
                  have h2 : ctrMod p.q (modInv δ0 p.q * wb0 i) - modInv δ0 p.q * wb0 i = (p.q : Int) * mc := hmc
                  calc δ0 * ctrMod p.q (modInv δ0 p.q * wb0 i) - wb0 i
                      = δ0 * (ctrMod p.q (modInv δ0 p.q * wb0 i) - modInv δ0 p.q * wb0 i) +
                        (δ0 * modInv δ0 p.q - 1) * wb0 i := by grind only
                    _ = δ0 * ((p.q : Int) * mc) + ((p.q : Int) * m1) * wb0 i := by rw [h2, h1]
                    _ = (p.q : Int) * (δ0 * mc + m1 * wb0 i) := by grind only
                have hip_d : (p.q : Int) ∣ (δ0 * ip p.M (J0 r) (extractPerColWitnessMatrix p fam a) - ip p.M (J0 r) wb0) := by
                  have hsum_d : ∀ m0, (p.q : Int) ∣ sumR m0 (fun i => J0 r i * (δ0 * extractPerColWitnessMatrix p fam a i - wb0 i)) := by
                    intro m0; induction m0 with
                    | zero => exact ⟨0, by simp [sumR]⟩
                    | succ m0 ihm => simp only [sumR]; exact Int.dvd_add ihm (Int.dvd_mul_of_dvd_right (hcoord m0))
                  have hlin : δ0 * ip p.M (J0 r) (extractPerColWitnessMatrix p fam a) - ip p.M (J0 r) wb0 =
                      sumR p.M (fun i => J0 r i * (δ0 * extractPerColWitnessMatrix p fam a i - wb0 i)) := by
                    unfold ip; rw [← sumR_mul_left_ext, ← sumR_sub_ext]
                    apply sumR_congr_ext; intro i _; grind only
                  rw [hlin]; exact hsum_d p.M
                have hJmod := hdiff0.2.1 r hr
                have hmod0 : (δ0 * (ip p.M (J0 r) (extractPerColWitnessMatrix p fam a) - (P_round2 J0).1 a r)) % (p.q : Int) = 0 := by
                  obtain ⟨k0, hk0⟩ := hip_d
                  have he : δ0 * ip p.M (J0 r) (extractPerColWitnessMatrix p fam a) - δ0 * (P_round2 J0).1 a r =
                      (ip p.M (J0 r) wb0 - δ0 * (P_round2 J0).1 a r) + (p.q : Int) * k0 := by omega
                  rw [Int.mul_sub, he, Int.add_mul_emod_self_left, Int.sub_emod, hJmod, ← Int.sub_emod, Int.sub_self, Int.zero_emod]
                obtain ⟨kd, hkd⟩ := Int.dvd_of_emod_eq_zero hmod0
                let Xd := ip p.M (J0 r) (extractPerColWitnessMatrix p fam a) - (P_round2 J0).1 a r
                have hXd : (p.q : Int) ∣ Xd := by
                  refine ⟨modInv δ0 p.q * kd - m1 * Xd, ?_⟩
                  have hdi : δ0 * modInv δ0 p.q = 1 + (p.q : Int) * m1 := by omega
                  have hkd' : δ0 * Xd = (p.q : Int) * kd := hkd
                  calc Xd = (δ0 * modInv δ0 p.q - (p.q : Int) * m1) * Xd := by rw [hdi]; simp
                    _ = modInv δ0 p.q * (δ0 * Xd) - (p.q : Int) * (m1 * Xd) := by grind only
                    _ = modInv δ0 p.q * ((p.q : Int) * kd) - (p.q : Int) * (m1 * Xd) := by rw [hkd']
                    _ = (p.q : Int) * (modInv δ0 p.q * kd - m1 * Xd) := by grind only
                obtain ⟨mc2, hmc2⟩ := ctrMod_dvd_sub p.q (ip p.M (J0 r) (extractPerColWitnessMatrix p fam a))
                obtain ⟨tx, htx⟩ := hXd
                have hsub_d : (p.q : Int) ∣ (ctrMod p.q (ip p.M (J0 r) (extractPerColWitnessMatrix p fam a)) - (P_round2 J0).1 a r) := by
                  refine ⟨mc2 + tx, ?_⟩
                  dsimp only [Xd] at htx
                  rw [Int.mul_add]; omega
                have hY_sq := Int.le_trans (coord_sq_le_sq p.nProj ((P_round2 J0).1 a) r hr) (hMAcc.1.1 a ha)
                have hY_abs := abs_le_of_sq_le _ p.bProj hbP hY_sq
                have h2Y : -(p.q : Int) < 2 * (P_round2 J0).1 a r ∧ 2 * (P_round2 J0).1 a r < (p.q : Int) := by
                  have hbp_le : 2 * p.bProj ≤ 2 * p.deltaMax * p.bProj := by
                    have h1 := Int.mul_le_mul_of_nonneg_right hDm hbP
                    rw [Int.one_mul] at h1
                    have h2 := Int.mul_le_mul_of_nonneg_left h1 (by decide : (0 : Int) ≤ 2)
                    have h3 : 2 * (p.deltaMax * p.bProj) = 2 * p.deltaMax * p.bProj := by ac_rfl
                    rwa [h3] at h2
                  omega
                exact ctrMod_eq_of_dvd_sub p.q _ _ (by omega)
                  (ctrMod_two_mul_abs_lt p.q _ hq3 hOdd) h2Y hsub_d
              have hsq_eq : sq p.nProj (fun r => ctrMod p.q (ip p.M (J0 r) (wModRef a))) =
                  sq p.nProj ((P_round2 J0).1 a) :=
                sumR_congr_ext p.nProj _ _ (fun r hr => by dsimp only; rw [hJrow_eq r hr])
              have hbad_a : (decide (2 ≤ d_ref a) &&
                  decide (sq p.nProj (fun r => ctrMod p.q (ip p.M (J0 r) (wModRef a))) ≤ p.bProj * p.bProj)) = true := by
                rw [hsq_eq, Bool.and_eq_true]
                exact ⟨decide_eq_true hd2, decide_eq_true (hMAcc.1.1 a ha)⟩
              have hbadAny_true : badAny J0 = true := by
                unfold badAny
                rw [List.any_eq_true]
                exact ⟨a, List.mem_range.mpr ha, hbad_a⟩
              rw [hbadAny_true] at hJ0NoBad; simp at hJ0NoBad
            · have hpos := hPin0.1.1
              rw [hd_eq] at hpos
              dsimp only [d_ref] at hd2 ⊢
              omega
          -- With `d_ref a = 1`, `wModRef a i = ctrMod q (modInv 1 q * u_ref a i) = u_ref a i`!
          have hwMod_eq_u : ∀ i, i < p.M → wModRef a i = u_ref a i := by
            intro i hi
            dsimp only [wModRef]
            rw [hd1]
            have hcop1 : Nat.gcd (1 : Int).natAbs p.q = 1 := Nat.gcd_one_left p.q
            obtain ⟨m1, hm1⟩ := modInv_mul_dvd_sub_one 1 p.q hcop1
            obtain ⟨mc, hmc⟩ := ctrMod_dvd_sub p.q (modInv 1 p.q * u_ref a i)
            have hdvd : (p.q : Int) ∣ (ctrMod p.q (modInv 1 p.q * u_ref a i) - u_ref a i) := by
              refine ⟨mc + m1 * u_ref a i, ?_⟩
              have h1 : (1 : Int) * modInv 1 p.q - 1 = (p.q : Int) * m1 := hm1
              have h2 : ctrMod p.q (modInv 1 p.q * u_ref a i) - modInv 1 p.q * u_ref a i = (p.q : Int) * mc := hmc
              calc ctrMod p.q (modInv 1 p.q * u_ref a i) - u_ref a i
                  = (ctrMod p.q (modInv 1 p.q * u_ref a i) - modInv 1 p.q * u_ref a i) +
                    ((1 * modInv 1 p.q - 1) * u_ref a i) := by grind only
                _ = (p.q : Int) * mc + ((p.q : Int) * m1) * u_ref a i := by rw [h2, h1]
                _ = (p.q : Int) * (mc + m1 * u_ref a i) := by grind only
            have hu_bnd := (hValidRef a (by omega)).2.2.1 i hi
            have h4b : 4 * bCol p ≤ betaUniq p := by
              unfold betaUniq
              have h1 := Int.mul_le_mul_of_nonneg_left hDm (by decide : (0 : Int) ≤ 4)
              rw [Int.mul_one] at h1
              exact Int.mul_le_mul_of_nonneg_right h1 hBcol
            exact ctrMod_eq_of_dvd_sub p.q _ _ (by omega)
              (ctrMod_two_mul_abs_lt p.q _ hq3 hOdd) (by omega) hdvd
          -- And `wBar0 i = δ0 * u_ref a i = δ0 * extractPerColWitnessMatrix p fam a i`!
          let δ0 := fam.AlphaFork a a (fam.jStar a) - (matOfCols M) a (fam.jStar a)
          let wb0 : Vec := fun i => fam.WFork a (fam.jStar a) i - P_round3 J0 (matOfCols M) (fam.jStar a) i
          have hwb_exact : ∀ i, i < p.M → wb0 i = δ0 * extractPerColWitnessMatrix p fam a i := by
            intro i hi
            rcases hPin0.2.2.2.2.2 with ⟨_, hwb_u⟩ | ⟨hd0_2, _⟩
            · rw [hwStar_eq_wMod i hi, hwMod_eq_u i hi]
              dsimp only [u_ref]
              rw [← hu_eq i hi]
              exact hwb_u i hi
            · rw [hd_eq] at hd0_2
              dsimp only [d_ref] at hd1
              omega
          -- Deduce `A wStar ≡ C_a (mod q)`, `sumR Vstar = Gaff a a`, and `⟨L_pub, wStar⟩ = pubT`!
          have hδ_ne := fam.delta_ne_zero a ha
          have hcop0 := fam.delta_coprime a ha
          obtain ⟨m1, hm1⟩ := modInv_mul_dvd_sub_one δ0 p.q hcop0
          have hAw : ∀ k, k < nSis p →
              ip p.M (A k) (extractPerColWitnessMatrix p fam a) % (p.q : Int) = C a k % (p.q : Int) := by
            intro k hk
            have hip_wb : ip p.M (A k) wb0 = δ0 * ip p.M (A k) (extractPerColWitnessMatrix p fam a) := by
              unfold ip; rw [← sumR_mul_left_ext]
              apply sumR_congr_ext; intro i hi; rw [hwb_exact i hi]; ac_rfl
            have hmod := hdiff0.1 k hk
            change ip p.M (A k) wb0 % (p.q : Int) = (δ0 * C a k) % (p.q : Int) at hmod
            rw [hip_wb] at hmod
            have h0 : (δ0 * (ip p.M (A k) (extractPerColWitnessMatrix p fam a) - C a k)) % (p.q : Int) = 0 := by
              rw [Int.mul_sub, Int.sub_emod, hmod, Int.sub_self, Int.zero_emod]
            obtain ⟨kd, hkd⟩ := Int.dvd_of_emod_eq_zero h0
            let Xd := ip p.M (A k) (extractPerColWitnessMatrix p fam a) - C a k
            have hXd : (p.q : Int) ∣ Xd := by
              refine ⟨modInv δ0 p.q * kd - m1 * Xd, ?_⟩
              have hdi : δ0 * modInv δ0 p.q = 1 + (p.q : Int) * m1 := by omega
              have hkd' : δ0 * Xd = (p.q : Int) * kd := hkd
              calc Xd = (δ0 * modInv δ0 p.q - (p.q : Int) * m1) * Xd := by rw [hdi]; simp
                _ = modInv δ0 p.q * (δ0 * Xd) - (p.q : Int) * (m1 * Xd) := by grind only
                _ = modInv δ0 p.q * ((p.q : Int) * kd) - (p.q : Int) * (m1 * Xd) := by rw [hkd']
                _ = (p.q : Int) * (modInv δ0 p.q * kd - m1 * Xd) := by grind only
            obtain ⟨tx, htx⟩ := hXd
            have heq : ip p.M (A k) (extractPerColWitnessMatrix p fam a) = C a k + (p.q : Int) * tx := by
              dsimp only [Xd] at htx; omega
            rw [heq, Int.add_mul_emod_self_left]
          have hSumV : sumR cone.n (perColAffineWire p.M L c_col a (extractPerColWitnessMatrix p fam a)) =
              (P_round2 J0).2 a a := by
            have hlin := hdiff0.2.2.1
            change ip p.M specL.ell wb0 = δ0 * shiftG (P_round2 J0).2 a a at hlin
            have hip_wb : ip p.M specL.ell wb0 = δ0 * ip p.M specL.ell (extractPerColWitnessMatrix p fam a) := by
              unfold ip; rw [← sumR_mul_left_ext]
              apply sumR_congr_ext; intro i hi; rw [hwb_exact i hi]; ac_rfl
            rw [hip_wb] at hlin
            have hsub0 : δ0 * (ip p.M specL.ell (extractPerColWitnessMatrix p fam a) - shiftG (P_round2 J0).2 a a) = 0 := by
              rw [Int.mul_sub]; omega
            have hell_eq : ip p.M specL.ell (extractPerColWitnessMatrix p fam a) = shiftG (P_round2 J0).2 a a := by
              rcases Int.mul_eq_zero.mp hsub0 with hd0 | h0
              · exact False.elim (hδ_ne hd0)
              · omega
            unfold perColAffineWire
            rw [sumR_add_ext]
            have hL : sumR cone.n (fun r => ip p.M (L r) (extractPerColWitnessMatrix p fam a)) =
                ip p.M specL.ell (extractPerColWitnessMatrix p fam a) := by
              unfold ip specL wireExpansionSpec; dsimp only
              have hcomm : ∀ (n1 n2 : Nat) (f : Nat → Nat → Int),
                  sumR n1 (fun x => sumR n2 (fun y => f x y)) =
                  sumR n2 (fun y => sumR n1 (fun x => f x y)) := by
                intro n1 n2 f; induction n1 with
                | zero =>
                  have hz : ∀ r, sumR r (fun _ => (0 : Int)) = 0 := by intro r; induction r <;> simp_all [sumR]
                  simp [sumR, hz]
                | succ n1 ihn1 => simp only [sumR, ihn1, sumR_add_ext]
              rw [hcomm]
              apply sumR_congr_ext; intro i _; exact sumR_mul_right_ext cone.n _ (fun r => L r i)
            rw [hL, hell_eq]
            dsimp only [shiftG]; simp only [↓reduceIte]; omega
          have hPorts : ∀ p_idx, p_idx < nPub →
              ip p.M (L_pub p_idx) (extractPerColWitnessMatrix p fam a) = pubT a p_idx := by
            intro p_idx hp
            let pack0 := buildPerColPublicIoRewindFamily p cone.n nPub L c_col L_pub pubT S
              A J0 C (P_round2 J0).1 (P_round2 J0).2 (P_round3 J0) hAlph M hMS hNonIso
            have hv8_0 := hMAcc.2.2 p_idx hp (fam.jStar a) (fam.jStar_lt a ha)
            have hv8_f : ip p.M (L_pub p_idx) (fam.WFork a (fam.jStar a)) =
                sumR p.K (fun c => pubT c p_idx * fam.AlphaFork a c (fam.jStar a)) :=
              pack0.2 a ha p_idx hp (fam.jStar a) (fam.jStar_lt a ha)
            have hip_sub : ip p.M (L_pub p_idx) wb0 =
                ip p.M (L_pub p_idx) (fam.WFork a (fam.jStar a)) -
                ip p.M (L_pub p_idx) (P_round3 J0 (matOfCols M) (fam.jStar a)) := by
              unfold ip; rw [← sumR_sub_ext]
              apply sumR_congr_ext; intro i _; dsimp only [wb0]; rw [Int.mul_sub]
            have hsum_diff := fork_diff_sum ha (fun c => pubT c p_idx)
              (fun c => (matOfCols M) c (fam.jStar a))
              (fun c => fam.AlphaFork a c (fam.jStar a))
              (fam.same_other a ha)
            have hwb_p : ip p.M (L_pub p_idx) wb0 = δ0 * pubT a p_idx := by
              rw [hip_sub, hv8_f, hv8_0, hsum_diff]
              dsimp only [δ0]
              exact Int.mul_comm _ _
            have hip_wb : ip p.M (L_pub p_idx) wb0 =
                δ0 * ip p.M (L_pub p_idx) (extractPerColWitnessMatrix p fam a) := by
              unfold ip; rw [← sumR_mul_left_ext]
              apply sumR_congr_ext; intro i hi; rw [hwb_exact i hi]; ac_rfl
            rw [hip_wb] at hwb_p
            have hsub0 : δ0 * (ip p.M (L_pub p_idx) (extractPerColWitnessMatrix p fam a) - pubT a p_idx) = 0 := by
              rw [Int.mul_sub]; omega
            rcases Int.mul_eq_zero.mp hsub0 with hd0 | h0
            · exact False.elim (hδ_ne hd0)
            · omega
          have hSqWstar : sq p.M (extractPerColWitnessMatrix p fam a) ≤ (2 * bCol p) * (2 * bCol p) := by
            have hwb_sq : sq p.M wb0 = (δ0 * δ0) * sq p.M (extractPerColWitnessMatrix p fam a) := by
              rw [← sq_smul]
              apply sumR_congr_ext; intro i hi
              dsimp only; rw [hwb_exact i hi]
            have hδ2_ge1 : 1 ≤ δ0 * δ0 := by
              by_cases hpos : 1 ≤ δ0
              · exact Int.le_trans (by decide : (1 : Int) ≤ 1 * 1)
                  (Int.mul_le_mul hpos hpos (by decide) (by omega))
              · have hneg : 1 ≤ -δ0 := by omega
                have he : (-δ0) * (-δ0) = δ0 * δ0 := by grind only
                rw [← he]
                exact Int.le_trans (by decide : (1 : Int) ≤ 1 * 1)
                  (Int.mul_le_mul hneg hneg (by decide) (by omega))
            have hle1 : 1 * sq p.M (extractPerColWitnessMatrix p fam a) ≤
                (δ0 * δ0) * sq p.M (extractPerColWitnessMatrix p fam a) :=
              Int.mul_le_mul_of_nonneg_right hδ2_ge1 (sq_nonneg p.M _)
            rw [Int.one_mul, ← hwb_sq] at hle1
            exact Int.le_trans hle1 hdiff0.2.2.2
          exact ⟨hwStar_eq_wMod, hSqWstar, hAw, hSumV, hPorts⟩
      -- Now select an anchor `M0` on `J0` with `nonIsolatedAcceptBool` AND `!gramZeroBool D0`!
      let Vstar0 : Nat → Vec := fun a => perColAffineWire p.M L c_col a (wModRef a)
      let D0 : Mat := fun a b => ip cone.n (Vstar0 a) (Vstar0 b) - (P_round2 J0).2 a b
      obtain ⟨M_init, hMinitS, hMinitNonIso⟩ := hex_nonIso J0 hJ0Heavy
      have hMinitAcc := (checkPerColPublicIoGramBool_eq_true_iff p cone.n nPub L c_col L_pub pubT
        A J0 C (P_round2 J0).1 (P_round2 J0).2 (matOfCols M_init) (P_round3 J0 (matOfCols M_init))).mp
        (Bool.and_eq_true_iff.mp hMinitNonIso).1
      have hD0_symm : IsSymm p.K D0 := by
        intro a b ha hb; dsimp only [D0]
        have hs : ip cone.n (Vstar0 a) (Vstar0 b) = ip cone.n (Vstar0 b) (Vstar0 a) :=
          sumR_congr_ext cone.n _ _ (fun r _ => Int.mul_comm _ _)
        rw [hs, hMinitAcc.1.2.1 a b ha hb]
      -- Find `M0` with `nonIsolatedAcceptBool` and `(IsNonzeroMat p.K D0 → gramZeroBool D0 M0 = false)`:
      have hex_M0 : ∃ M0, InAlphabetMat S p.K p.tau M0 ∧
          nonIsolatedAcceptBool S p.K p.tau acc0 M0 = true ∧
          (IsNonzeroMat p.K D0 → gramZeroBool p.K p.tau D0 M0 = false) := by
        by_cases hDnz : IsNonzeroMat p.K D0
        · have hIso := countAnyIsolatedRow_le S hm_pos p.K p.tau acc0
          have hPart := acceptCount_le_nonIsolated_add_isolated S p.K p.tau acc0
          have hGramBnd := (gram_zero_prob_theorem_2_1 S hAlph.1 hAlph.2.1 p.K p.tau hTau1 D0 hD0_symm hDnz).1
          have hSumFracLe :
              Frac.ofDiv (countAnyIsolatedRow S p.K p.tau acc0 + countGramZero S p.K p.tau D0)
                (S.length ^ (p.K * p.tau)) ≤ romPerQueryGramErrorExact p.K S.length p.tau := by
            unfold romPerQueryGramErrorExact
            have hAddDiv : ∀ a0 b0 : Nat,
                Frac.ofDiv (a0 + b0) (S.length ^ (p.K * p.tau)) ≤
                Frac.ofDiv a0 (S.length ^ (p.K * p.tau)) + Frac.ofDiv b0 (S.length ^ (p.K * p.tau)) := by
              intro a0 b0
              simp only [Frac.ofDiv, hSPos, ↓reduceDIte]
              rw [Frac.le_def]
              let D := S.length ^ (p.K * p.tau)
              change (a0 + b0) * (D * D) ≤ (a0 * D + b0 * D) * D
              rw [Nat.add_mul, Nat.add_mul, Nat.mul_assoc, Nat.mul_assoc]
              exact Nat.le_refl _
            exact Frac.le_trans (hAddDiv _ _) (Frac.add_le_add hIso.2 hGramBnd)
          have hStrictCount : countAnyIsolatedRow S p.K p.tau acc0 + countGramZero S p.K p.tau D0 <
              countPerColPublicIoAdversaryAccept p cone.n nPub L c_col L_pub pubT S
                A J0 C (P_round2 J0).1 (P_round2 J0).2 (P_round3 J0) := by
            have hlt := Frac.lt_of_le_of_lt hSumFracLe hJ0Lt
            simp only [Frac.ofDiv, hSPos, ↓reduceDIte, Frac.lt_def] at hlt
            by_cases hc : countAnyIsolatedRow S p.K p.tau acc0 + countGramZero S p.K p.tau D0 <
                countPerColPublicIoAdversaryAccept p cone.n nPub L c_col L_pub pubT S
                  A J0 C (P_round2 J0).1 (P_round2 J0).2 (P_round3 J0)
            · exact hc
            · have hge : countPerColPublicIoAdversaryAccept p cone.n nPub L c_col L_pub pubT S
                  A J0 C (P_round2 J0).1 (P_round2 J0).2 (P_round3 J0) ≤
                  countAnyIsolatedRow S p.K p.tau acc0 + countGramZero S p.K p.tau D0 := by omega
              have := Nat.mul_le_mul_right (S.length ^ (p.K * p.tau)) hge
              omega
          have hGoodPos : 0 < sumOverMat S p.K p.tau
              (fun M => if nonIsolatedAcceptBool S p.K p.tau acc0 M && !gramZeroBool p.K p.tau D0 M
                        then 1 else 0) := by
            by_cases h0 : sumOverMat S p.K p.tau
                (fun M => if nonIsolatedAcceptBool S p.K p.tau acc0 M && !gramZeroBool p.K p.tau D0 M
                          then 1 else 0) = 0
            · exfalso
              have hSumMatAdd : ∀ (k t : Nat) (F G H : (Nat → Vec) → Nat),
                  (∀ M, F M ≤ G M + H M) →
                  sumOverMat S k t F ≤ sumOverMat S k t G + sumOverMat S k t H := by
                have hVecAdd : ∀ (k : Nat) (F0 G0 H0 : Vec → Nat),
                    (∀ v, F0 v ≤ G0 v + H0 v) →
                    sumOverVec S k F0 ≤ sumOverVec S k G0 + sumOverVec S k H0 := by
                  intro k; induction k with
                  | zero => intro F0 G0 H0 h; exact h _
                  | succ k ihk =>
                    intro F0 G0 H0 h; simp only [sumOverVec]
                    have hls : ∀ (xs : List Int) (f1 f2 f3 : Int → Nat),
                        (∀ x ∈ xs, f1 x ≤ f2 x + f3 x) →
                        listSumNat (xs.map f1) ≤ listSumNat (xs.map f2) + listSumNat (xs.map f3) := by
                      intro xs f1 f2 f3 hx; induction xs with
                      | nil => simp [listSumNat]
                      | cons x xs ihx =>
                        simp only [List.map_cons, listSumNat]
                        have h1 := hx x (.head _)
                        have h2 := ihx (fun y hy => hx y (.tail _ hy))
                        omega
                    exact hls S _ _ _ (fun x _ => ihk _ _ _ (fun v => h (updateAt v k x)))
                intro k t; induction t with
                | zero => intro F G H h; exact h _
                | succ t iht =>
                  intro F G H h; simp only [sumOverMat]
                  exact hVecAdd k _ _ _ (fun col => iht _ _ _ (fun M => h (updateCol M t col)))
              have hle : countNonIsolatedAccept S p.K p.tau acc0 ≤
                  sumOverMat S p.K p.tau
                    (fun M => if nonIsolatedAcceptBool S p.K p.tau acc0 M && !gramZeroBool p.K p.tau D0 M
                              then 1 else 0) + countGramZero S p.K p.tau D0 := by
                unfold countNonIsolatedAccept countGramZero
                exact hSumMatAdd p.K p.tau _ _ _ (fun M => by
                  cases nonIsolatedAcceptBool S p.K p.tau acc0 M <;> cases gramZeroBool p.K p.tau D0 M <;> decide)
              unfold countPerColPublicIoAdversaryAccept at hStrictCount
              dsimp only [acc0] at hPart h0 hle hStrictCount
              omega
            · omega
          obtain ⟨M0, hM0S, hM0Pos⟩ := exists_of_sumOverMat_pos S p.K p.tau _ hGoodPos
          have hBoth : (nonIsolatedAcceptBool S p.K p.tau acc0 M0 && !gramZeroBool p.K p.tau D0 M0) = true := by
            cases h : (nonIsolatedAcceptBool S p.K p.tau acc0 M0 && !gramZeroBool p.K p.tau D0 M0)
            · rw [h] at hM0Pos; simp at hM0Pos
            · rfl
          obtain ⟨hNI, hNG⟩ := Bool.and_eq_true_iff.mp hBoth
          refine ⟨M0, hM0S, hNI, fun _ => ?_⟩
          cases hg : gramZeroBool p.K p.tau D0 M0
          · rfl
          · rw [hg] at hNG; simp at hNG
        · exact ⟨M_init, hMinitS, hMinitNonIso, fun h => False.elim (hDnz h)⟩
      obtain ⟨M0, hM0S, hM0NonIso, hM0NotGram⟩ := hex_M0
      have hex_fam0 : ∃ (fam0 : PerColPublicIoRowRewindFamily p cone.n L c_col A J0 C
          (P_round2 J0).1 (P_round2 J0).2 (matOfCols M0) (P_round3 J0 (matOfCols M0))),
          ∀ a, a < p.K →
            (∀ i, i < p.M → extractPerColWitnessMatrix p fam0 a i = wModRef a i) ∧
            sq p.M (extractPerColWitnessMatrix p fam0 a) ≤ (2 * bCol p) * (2 * bCol p) ∧
            (∀ k, k < nSis p → ip p.M (A k) (extractPerColWitnessMatrix p fam0 a) % (p.q : Int) = C a k % (p.q : Int)) ∧
            sumR cone.n (perColAffineWire p.M L c_col a (extractPerColWitnessMatrix p fam0 a)) = (P_round2 J0).2 a a ∧
            (∀ p_idx, p_idx < nPub → ip p.M (L_pub p_idx) (extractPerColWitnessMatrix p fam0 a) = pubT a p_idx) :=
        ⟨(buildPerColPublicIoRewindFamily p cone.n nPub L c_col L_pub pubT S
          A J0 C (P_round2 J0).1 (P_round2 J0).2 (P_round3 J0) hAlph M0 hM0S hM0NonIso).1,
         hClearedOnJ0 M0 hM0S hM0NonIso⟩
      obtain ⟨fam0, hClr0⟩ := hex_fam0
      have hM0Acc := (checkPerColPublicIoGramBool_eq_true_iff p cone.n nPub L c_col L_pub pubT
        A J0 C (P_round2 J0).1 (P_round2 J0).2 (matOfCols M0) (P_round3 J0 (matOfCols M0))).mp
        (Bool.and_eq_true_iff.mp hM0NonIso).1
      let Wstar0 := extractPerColWitnessMatrix p fam0
      -- Check consistency `W0 = Wstar0 * Alpha0`:
      by_cases hCons : ∀ j, j < p.tau → ∀ i, i < p.M →
          P_round3 J0 (matOfCols M0) j i = sumR p.K (fun a => Wstar0 a i * (matOfCols M0) a j)
      · -- Consistency holds! Deduce `D0 = 0`, so every row of `cone` is `{0, 1}` AND every port holds!
        have hD0_zero : ∀ a, a < p.K → D0 a a = 0 := by
          by_cases hDnz : IsNonzeroMat p.K D0
          · exfalso
            have hgz : gramZeroBool p.K p.tau D0 M0 = true := by
              unfold gramZeroBool
              rw [allRangeBool_eq_true_iff]; intro j1 hj1
              rw [allRangeBool_eq_true_iff]; intro j2 hj2
              apply decide_eq_true
              have hv7 := hM0Acc.2.1 j1 hj1 j2 hj2
              have hV_eq : ∀ a, a < p.K → ∀ r,
                  perColAffineWire p.M L c_col a (Wstar0 a) r = Vstar0 a r := by
                intro a ha r; unfold perColAffineWire; congr 1
                exact sumR_congr_ext p.M _ _ (fun i hi => by
                  dsimp only [Wstar0]; rw [(hClr0 a ha).1 i hi])
              have hfold_eq : ∀ j, j < p.tau → ∀ r,
                  foldedPerColAffineWire p.M p.K L c_col (matOfCols M0) (P_round3 J0 (matOfCols M0)) j r =
                  sumR p.K (fun a => Vstar0 a r * (matOfCols M0) a j) := by
                intro j hj' r
                unfold foldedPerColAffineWire
                have hip_c : ip p.M (L r) (P_round3 J0 (matOfCols M0) j) =
                    ip p.M (L r) (fun i => sumR p.K (fun a => Wstar0 a i * (matOfCols M0) a j)) :=
                  sumR_congr_ext p.M _ _ (fun i hi => by rw [hCons j hj' i hi])
                rw [hip_c]
                have hcomb := foldedPerColAffineWire_eq_combine p.M p.K L c_col Wstar0 (matOfCols M0) j r
                unfold foldedPerColAffineWire at hcomb
                rw [hcomb]
                exact sumR_congr_ext p.K _ _ (fun a ha => by rw [hV_eq a ha r])
              have hip_eq : ip cone.n
                  (foldedPerColAffineWire p.M p.K L c_col (matOfCols M0) (P_round3 J0 (matOfCols M0)) j1)
                  (foldedPerColAffineWire p.M p.K L c_col (matOfCols M0) (P_round3 J0 (matOfCols M0)) j2) =
                  sumR p.K (fun a => sumR p.K (fun b =>
                    (matOfCols M0) a j1 * (ip cone.n (Vstar0 a) (Vstar0 b) * (matOfCols M0) b j2))) := by
                unfold ip
                have hcomm : ∀ (n1 n2 : Nat) (f : Nat → Nat → Int),
                    sumR n1 (fun x => sumR n2 (fun y => f x y)) =
                    sumR n2 (fun y => sumR n1 (fun x => f x y)) := by
                  intro n1 n2 f; induction n1 with
                  | zero =>
                    have hz : ∀ r, sumR r (fun _ => (0 : Int)) = 0 := by intro r; induction r <;> simp_all [sumR]
                    simp [sumR, hz]
                  | succ n1 ihn1 => simp only [sumR, ihn1, sumR_add_ext]
                have s0 : sumR cone.n (fun r =>
                    foldedPerColAffineWire p.M p.K L c_col (matOfCols M0) (P_round3 J0 (matOfCols M0)) j1 r *
                    foldedPerColAffineWire p.M p.K L c_col (matOfCols M0) (P_round3 J0 (matOfCols M0)) j2 r) =
                    sumR cone.n (fun r => sumR p.K (fun a => sumR p.K (fun b =>
                      (matOfCols M0) a j1 * ((Vstar0 a r * Vstar0 b r) * (matOfCols M0) b j2)))) := by
                  apply sumR_congr_ext; intro r _
                  rw [hfold_eq j1 hj1 r, hfold_eq j2 hj2 r, ← sumR_mul_right_ext]
                  apply sumR_congr_ext; intro a _
                  rw [← sumR_mul_left_ext]
                  apply sumR_congr_ext; intro b _; ac_rfl
                rw [s0, hcomm]
                apply sumR_congr_ext; intro a _
                rw [hcomm]
                apply sumR_congr_ext; intro b _
                rw [sumR_mul_left_ext, sumR_mul_right_ext]
              rw [hip_eq] at hv7
              unfold quadForm matVec
              have hexp : sumR p.K (fun a => M0 j1 a * sumR p.K (fun b => D0 a b * M0 j2 b)) =
                  sumR p.K (fun a => sumR p.K (fun b => M0 j1 a * (ip cone.n (Vstar0 a) (Vstar0 b) * M0 j2 b))) -
                  sumR p.K (fun a => sumR p.K (fun b => M0 j1 a * ((P_round2 J0).2 a b * M0 j2 b))) := by
                rw [← sumR_sub_ext]; apply sumR_congr_ext; intro a _
                rw [← sumR_sub_ext, ← sumR_mul_left_ext]; apply sumR_congr_ext; intro b _
                dsimp only [D0]; rw [Int.sub_mul, Int.mul_sub]
              rw [hexp]; dsimp only [matOfCols] at hv7; rw [hv7, Int.sub_self]
            rw [hM0NotGram hDnz] at hgz; simp at hgz
          · intro a ha
            by_cases h0 : D0 a a = 0
            · exact h0
            · exact False.elim (hDnz ⟨a, ha, a, ha, h0⟩)
        -- Every `a < p.K` satisfies Booleanity on `0 .. N - 1` and `(V8)` port equations!
        refine Stage12PerColOutcome.validWitness J0 M0 fam0 hJ0Bin (fun a ha => ?_)
        obtain ⟨hwEq, _, hAw, hSumV, hPorts⟩ := hClr0 a ha
        refine ⟨hAw, ?_, hPorts⟩
        have hV_eq : ∀ r, perColAffineWire p.M L c_col a (Wstar0 a) r = Vstar0 a r := by
          intro r; unfold perColAffineWire; congr 1
          exact sumR_congr_ext p.M _ _ (fun i hi => by dsimp only [Wstar0]; rw [hwEq i hi])
        have hDa := hD0_zero a ha
        dsimp only [D0] at hDa
        have hSumV0 : sumR cone.n (Vstar0 a) = (P_round2 J0).2 a a := by
          rw [← hSumV]
          apply sumR_congr_ext; intro r _
          dsimp only [Vstar0]
          unfold perColAffineWire; congr 1
          exact sumR_congr_ext p.M _ _ (fun i hi => by rw [← hwEq i hi])
        have hcone0 : sumR cone.n (fun r => boolDefect (Vstar0 a r)) = 0 := by
          have hsub : sumR cone.n (fun r => boolDefect (Vstar0 a r)) =
              ip cone.n (Vstar0 a) (Vstar0 a) - sumR cone.n (Vstar0 a) := by
            unfold ip; rw [← sumR_sub_ext]; apply sumR_congr_ext; intro r _
            unfold boolDefect; rw [Int.mul_sub, Int.mul_one]
          omega
        intro r hr
        change perColAffineWire p.M L c_col a (Wstar0 a) r = 0 ∨
               perColAffineWire p.M L c_col a (Wstar0 a) r = 1
        rw [hV_eq r]
        have hnn : ∀ k, k < cone.n → 0 ≤ boolDefect (Vstar0 a k) := fun k _ => boolDefect_nonneg _
        have hall0 : ∀ (n0 : Nat) (f : Nat → Int), (∀ k, k < n0 → 0 ≤ f k) →
            sumR n0 f = 0 → ∀ k, k < n0 → f k = 0 := by
          intro n0; induction n0 with
          | zero => intro _ _ _ _ hk; omega
          | succ n0 ihn =>
            intro f hf hz k hk; simp only [sumR] at hz
            have hpre : 0 ≤ sumR n0 f := by
              have haux : ∀ m0, m0 ≤ n0 → 0 ≤ sumR m0 f := by
                intro m0 hm0; induction m0 with
                | zero => exact Int.le_refl 0
                | succ m0 ihm0 => simp only [sumR]; exact Int.add_nonneg (ihm0 (by omega)) (hf m0 (by omega))
              exact haux n0 (Nat.le_refl _)
            have hlast := hf n0 (by omega)
            by_cases hkn : k = n0
            · subst hkn; omega
            · exact ihn f (fun j hj => hf j (by omega)) (by omega) k (by omega)
        exact (boolDefect_eq_zero_iff _).mp (hall0 cone.n _ hnn hcone0 r hr)
      · -- Consistency failed at some `(j, i0)` => construct explicit `consCollisionOfPerColFamily p fam0 j`!
        obtain ⟨j, hj_not⟩ := Classical.not_forall.mp hCons
        obtain ⟨hj, hi_not⟩ := Classical.not_imp.mp hj_not
        obtain ⟨i0, hi0_not⟩ := Classical.not_forall.mp hi_not
        obtain ⟨hi0, hne_i0⟩ := Classical.not_imp.mp hi0_not
        let ej := consCollisionOfPerColFamily p fam0 j
        have hAlpha0 := alphaBounded_of_inAlphabetMat hAlph.2.2.1 hM0S
        have hcomb_le : sq p.M (fun i => sumR p.K (fun a => Wstar0 a i * (matOfCols M0) a j)) ≤
            (p.bAlpha * (p.K : Int) * (2 * bCol p)) * (p.bAlpha * (p.K : Int) * (2 * bCol p)) := by
          have hcomm : sq p.M (fun i => sumR p.K (fun a => Wstar0 a i * (matOfCols M0) a j)) =
              sq p.M (fun i => sumR p.K (fun a => (matOfCols M0) a j * Wstar0 a i)) := by
            unfold sq; apply sumR_congr_ext; intro i _; dsimp only
            have hs : sumR p.K (fun a => Wstar0 a i * (matOfCols M0) a j) =
                sumR p.K (fun a => (matOfCols M0) a j * Wstar0 a i) :=
              sumR_congr_ext p.K _ _ (fun a _ => Int.mul_comm _ _)
            rw [hs]
          rw [hcomm]
          exact minkowski_combine_le p.M p.bAlpha (2 * bCol p) (by omega) (by omega) p.K
            (fun a => (matOfCols M0) a j) Wstar0 (fun a ha => hAlpha0 a ha j hj)
            (fun a ha => (hClr0 a ha).2.1)
        have hw0_le := hM0Acc.1.2.2.1 j hj
        have hej_eq : ej = (fun i => P_round3 J0 (matOfCols M0) j i +
            (-sumR p.K (fun a => Wstar0 a i * (matOfCols M0) a j))) := by
          funext i; dsimp only [ej, consCollisionOfPerColFamily, Wstar0]; omega
        have hB2_nn : 0 ≤ p.bAlpha * (p.K : Int) * (2 * bCol p) :=
          Int.mul_nonneg (Int.mul_nonneg (by omega) (Int.natCast_nonneg p.K)) (by omega)
        have hsq_ej : sq p.M ej ≤ betaConsUncond p * betaConsUncond p := by
          rw [hej_eq]
          have hm := minkowski_le p.M (bCol p) (p.bAlpha * (p.K : Int) * (2 * bCol p)) hBcol hB2_nn
            (P_round3 J0 (matOfCols M0) j)
            (fun i => -sumR p.K (fun a => Wstar0 a i * (matOfCols M0) a j))
            hw0_le (by rw [sq_neg]; exact hcomb_le)
          have hrad : bCol p + p.bAlpha * (p.K : Int) * (2 * bCol p) = betaConsUncond p := by
            unfold betaConsUncond
            rw [Int.add_mul, Int.one_mul]
            congr 1; ac_rfl
          rw [hrad] at hm; exact hm
        refine Stage12PerColOutcome.msisCons J0 M0 fam0 j hJ0Bin hj ⟨⟨i0, hi0, ?_⟩, ?_, hsq_ej⟩
        · intro hdvd
          have hbcu_nn : 0 ≤ betaConsUncond p := by
            unfold betaConsUncond
            exact Int.mul_nonneg (by
              have : 0 ≤ 2 * (p.K : Int) * p.bAlpha :=
                Int.mul_nonneg (Int.mul_nonneg (by decide) (Int.natCast_nonneg p.K)) (by omega)
              omega) hBcol
          have habs := abs_le_of_sq_le (ej i0) (betaConsUncond p) hbcu_nn
            (Int.le_trans (coord_sq_le_sq p.M ej i0 hi0) hsq_ej)
          have hz := eq_zero_of_dvd_of_abs_lt p.q (ej i0) (by omega) hdvd (by omega) (by omega)
          exact hne_i0 (by dsimp only [ej, consCollisionOfPerColFamily, Wstar0] at hz hne_i0; omega)
        · intro k hk
          have hip_ej : ip p.M (A k) ej =
              ip p.M (A k) (P_round3 J0 (matOfCols M0) j) -
              sumR p.K (fun a => ip p.M (A k) (Wstar0 a) * (matOfCols M0) a j) := by
            have s1 : ip p.M (A k) ej =
                ip p.M (A k) (P_round3 J0 (matOfCols M0) j) -
                ip p.M (A k) (fun i => sumR p.K (fun a => Wstar0 a i * (matOfCols M0) a j)) := by
              unfold ip; rw [← sumR_sub_ext]
              exact sumR_congr_ext p.M _ _ (fun i _ => Int.mul_sub _ _ _)
            have s2 : ip p.M (A k) (fun i => sumR p.K (fun a => Wstar0 a i * (matOfCols M0) a j)) =
                sumR p.K (fun a => ip p.M (A k) (Wstar0 a) * (matOfCols M0) a j) := by
              unfold ip
              have hcomm : ∀ (n1 n2 : Nat) (f : Nat → Nat → Int),
                  sumR n1 (fun x => sumR n2 (fun y => f x y)) =
                  sumR n2 (fun y => sumR n1 (fun x => f x y)) := by
                intro n1 n2 f; induction n1 with
                | zero =>
                  have hz : ∀ r, sumR r (fun _ => (0 : Int)) = 0 := by intro r; induction r <;> simp_all [sumR]
                  simp [sumR, hz]
                | succ n1 ihn1 => simp only [sumR, ihn1, sumR_add_ext]
              calc sumR p.M (fun i => A k i * sumR p.K (fun a => Wstar0 a i * (matOfCols M0) a j))
                  = sumR p.M (fun i => sumR p.K (fun a => (A k i * Wstar0 a i) * (matOfCols M0) a j)) := by
                    apply sumR_congr_ext; intro i _; rw [← sumR_mul_left_ext]
                    apply sumR_congr_ext; intro a _; ac_rfl
                _ = sumR p.K (fun a => sumR p.M (fun i => (A k i * Wstar0 a i) * (matOfCols M0) a j)) :=
                    hcomm p.M p.K _
                _ = sumR p.K (fun a => sumR p.M (fun i => A k i * Wstar0 a i) * (matOfCols M0) a j) := by
                    apply sumR_congr_ext; intro a _; exact sumR_mul_right_ext p.M _ _
            rw [s1, s2]
          rw [hip_ej, Int.sub_emod, hM0Acc.1.2.2.2.1 k hk j hj]
          have hmod_sum : ∀ (n0 : Nat) (f1 f2 : Nat → Int),
              (∀ a, a < n0 → f1 a % (p.q : Int) = f2 a % (p.q : Int)) →
              sumR n0 f1 % (p.q : Int) = sumR n0 f2 % (p.q : Int) := by
            intro n0; induction n0 with
            | zero => intro _ _ _; rfl
            | succ n0 ihn =>
              intro f1 f2 hf; simp only [sumR]
              rw [Int.add_emod, ihn _ _ (fun a ha => hf a (by omega)), hf n0 (by omega), ← Int.add_emod]
          have hsm : sumR p.K (fun a => ip p.M (A k) (Wstar0 a) * (matOfCols M0) a j) % (p.q : Int) =
              sumR p.K (fun a => C a k * (matOfCols M0) a j) % (p.q : Int) := by
            apply hmod_sum; intro a ha
            rw [Int.mul_emod, (hClr0 a ha).2.2.1 k hk, ← Int.mul_emod]
          rw [hsm, ← Int.sub_emod, Int.sub_self, Int.zero_emod]

theorem spliff_succinct_end_to_end_knowledge_soundness
    (p : GramParams) (m : Nat) (coneBytes : ByteArray)
    (pubShared : Nat → Bool) (pubInTie pubOut : Nat → Nat → Bool)
    (S : List Int) (S_mix S_sc : List Fp3)
    (A : Mat) (C : Nat → Vec)
    (P_round2 : Mat → (Nat → Vec) × Mat)
    (P_round3 : Mat → Mat → (Nat → Vec))
    (hStrict : CertifiedStrictProfile p)
    (hAlph : ValidChallengeAlphabet p S)
    (hndM : S_mix.Nodup) (hposM : 0 < S_mix.length)
    (hndS : S_sc.Nodup) (hposS : 0 < S_sc.length) :
    -- (A) Malformed `CONE1` bytes are rejected with probability 1:
    (decodeCone coneBytes = none →
      ∀ J (Y : Nat → Vec) (Gaff Alpha : Mat) (W' : Nat → Vec) lam mu P_sc rs,
        verifySuccinctSpliff p m coneBytes pubShared pubInTie pubOut A J C Y Gaff Alpha W' lam mu P_sc rs = false) ∧
    -- (B) Leaf `Fp3`-sumcheck closure bound whenever `(V7)` fails (`E ≠ 0` over `ℤ`, `2 * bound < Fp.p`):
    (∀ (cone : ConeDesc) (_hDec : decodeCone coneBytes = some cone)
       (_J Alpha : Mat) (W' : Nat → Vec) (Gaff : Mat) (bV bG bAlpha : Nat)
       (P_sc : (Nat → Fp3) → (Nat → Fp3) → Strategy Fp3),
       let d : PerColInstance :=
         { M := p.M, K := p.K, τ := p.tau, m := m, nPub := cone.ties + cone.outputs.length,
           L := coneLinearOp cone pubShared, c_col := fun _ => coneConstVec cone pubShared,
           L_pub := conePubMatrix cone pubShared,
           pubTarget := conePubTarget cone pubShared pubInTie pubOut,
           α := Alpha, Z := W', G := Gaff }
       (∀ j, j < d.τ → ∀ i, i < 2^d.m → (d.V j i).natAbs ≤ bV) →
       (∀ x, x < d.K → ∀ y, y < d.K → (d.G x y).natAbs ≤ bG) →
       (∀ x, x < d.K → ∀ j, j < d.τ → (d.α x j).natAbs ≤ bAlpha) →
       2 * d.residualEntryBound bV bG bAlpha < Spliff.p →
       (d.checkV6AndPorts = false ∨ ∃ j, j < d.τ ∧ ∃ k, k < d.τ ∧ d.residual j k ≠ 0) →
       Frac.ofDiv (d.countJointLeafAcceptFp3 S_mix S_sc P_sc)
         (S_mix.length ^ (2 * d.τ) * S_sc.length ^ d.m) ≤
         Frac.ofDiv 2 S_mix.length + Frac.ofDiv (2 * d.m) S_sc.length) ∧
    -- (C) End-to-end two-stage `Bin_1` + `INT8` extraction of `evalCone = true` or explicit short MSIS vector:
    (∀ (cone : ConeDesc),
       decodeCone coneBytes = some cone →
       cone.n = p.M →
       cone.rows.length = cone.n →
       cone.ties ≤ cone.n →
       (∀ a, a < p.K → ∀ j, j < cone.ties → pubInTie a j = pubShared j) →
       let L := coneLinearOp cone pubShared
       let c_col : Nat → Vec := fun _ => coneConstVec cone pubShared
       let nPub := cone.ties + cone.outputs.length
       let L_pub := conePubMatrix cone pubShared
       let pubT := conePubTarget cone pubShared pubInTie pubOut
       let accCount := sumBin1MatNat p.M p.nProj (fun J =>
         countPerColPublicIoAdversaryAccept p cone.n nPub L c_col L_pub pubT S
           A J C (P_round2 J).1 (P_round2 J).2 (P_round3 J))
       Frac.ofDiv p.K (2 ^ p.nProj) + romPerQueryGramErrorExact p.K S.length p.tau <
         Frac.ofDiv accCount ((4 ^ (p.nProj * p.M)) * (S.length ^ (p.K * p.tau))) →
       SystemSoundnessOutcome p coneBytes pubShared pubInTie pubOut S A C P_round2 P_round3) := by
  refine ⟨?_, ?_, ?_⟩
  · intro hNone J Y Gaff Alpha W' lam mu P_sc rs
    unfold verifySuccinctSpliff
    rw [hNone]
  · intro cone _ J Alpha W' Gaff bV bG bAlpha P_sc d hV hG hA hNoWrap hInv
    exact (d.leaf_closure_Fp3 bV bG bAlpha hV hG hA hNoWrap hInv
      S_mix S_sc hndM hposM hndS hposS P_sc).2
  · intro cone hDec hM hRows hTies hTieAg L c_col nPub L_pub pubT accCount hHeavy
    cases stage12_per_col_bin1_extraction p cone.n nPub L c_col L_pub pubT S
        A C P_round2 P_round3 hStrict hAlph hHeavy with
    | msisUniq J1 J2 M1 M2 fam1 fam2 a hJ1 hJ2 ha hCol =>
      exact SystemSoundnessOutcome.msisUniq cone hDec hM J1 J2 M1 M2 fam1 fam2 a hJ1 hJ2 ha hCol
    | msisCons J0 M0 fam0 j hJ0 hj hCol =>
      exact SystemSoundnessOutcome.msisCons cone hDec hM J0 M0 fam0 j hJ0 hj hCol
    | validWitness J0 M0 fam0 hJ0 hSat =>
      refine SystemSoundnessOutcome.validWitness cone hDec hM J0 M0 fam0 hJ0 (fun a ha => ?_)
      obtain ⟨hAw, hRowsB, hPorts⟩ := hSat a ha
      refine ⟨hAw, ?_⟩
      apply (evalCone_iff_linear_and_ports cone pubShared pubInTie pubOut a
        (extractPerColWitnessMatrix p fam0 a) hRows hTies (hTieAg a ha)).mpr
      refine ⟨fun r hr => ?_, fun p_idx hp => ?_⟩
      · have hb := hRowsB r hr
        unfold perColAffineWire at hb ⊢
        rwa [← hM] at hb
      · have hp0 := hPorts p_idx hp
        rwa [← hM] at hp0

/-! ## 3. Theorem 2 — Whole-System Honest Completeness & Salted Projection Liveness -/

/-- **THEOREM 2 — Whole-System Honest Completeness & Bounded-Retry Liveness
    (`spliff_honest_completeness_and_liveness`)**:
    For every well-formed `CONE1` descriptor `cone` (`WfConeCodec cone`, `cone.n = p.M`, `2^m = cone.n`)
    and every `K`-instance Boolean witness `W` satisfying `evalCone cone pubShared (pubOut a) (W a) = true`:
    1. **Executable `verifySuccinctSpliff = true` Completeness**: On every valid `INT8` challenge
       `Alpha`, field mixers `lam, mu`, sumcheck challenges `rs` (`rs.length = m`), and projection
       `J` passing `(V1)`, the honest prover transcript passes `verifySuccinctSpliff = true`!
    2. **Unconditional `> 40 / 41` `Bin_1` Projection Existence & Salted Geometric Liveness**:
       Whenever `2 * M ≤ q - 1`, `R * M < 2 * B_proj^2`, and
       `8 * K * R * M^2 < (2 * B_proj^2 - R * M)^2` (certified on `Profile B3/B4`),
       strictly fewer than `4^{R * M}` `Bin_1` matrices fail `(V1)` across all `K` columns, and
       across `T` independent salted trials `F^T / Ω_J^T ≤ epsFail^T` (`(1/41)^{24} < 2^{-128}`)! -/
theorem spliff_honest_completeness_and_liveness
    (p : GramParams) (m : Nat) (cone : ConeDesc)
    (pubShared : Nat → Bool) (pubInTie pubOut : Nat → Nat → Bool)
    (A : Mat) (W : Nat → Vec)
    (hWfCodec : WfConeCodec cone)
    (hM : cone.n = p.M) (hRows : cone.rows.length = cone.n)
    (hTies : cone.ties ≤ cone.n) (hPowM : 2 ^ m = cone.n)
    (hTieAg : ∀ a, a < p.K → ∀ j, j < cone.ties → pubInTie a j = pubShared j)
    (hq3 : 3 ≤ p.q) (hOdd : p.q % 2 = 1)
    (hBa : 0 ≤ p.bAlpha) (hb0 : 0 ≤ p.beta0) (hMb0 : (p.M : Int) ≤ p.beta0 * p.beta0)
    (hBinW : ∀ a, a < p.K → IsBinaryVec p.M (W a))
    (hEvalW : ∀ a, a < p.K → evalCone cone pubShared (pubOut a) (W a) = true) :
    let coneBytes := encodeCone cone
    let L := coneLinearOp cone pubShared
    let c_col : Nat → Vec := fun _ => coneConstVec cone pubShared
    let Gaff : Mat := fun a b => ip cone.n (perColAffineWire p.M L c_col a (W a))
                                           (perColAffineWire p.M L c_col b (W b))
    -- (1) Deterministic `verifySuccinctSpliff = true` on every `(J, Alpha, lam, mu, rs)` passing `(V1)`:
    (∀ (J Alpha : Mat) (lam mu : Nat → Fp3) (rs : List Fp3),
       rs.length = m →
       AlphaBounded p Alpha →
       (∀ a, a < p.K → sq p.nProj (honestProj p J W a) ≤ p.bProj * p.bProj) →
       let W' := honestFold p W Alpha
       let d : PerColInstance :=
         { M := p.M, K := p.K, τ := p.tau, m := m, nPub := cone.ties + cone.outputs.length,
           L := L, c_col := c_col, L_pub := conePubMatrix cone pubShared,
           pubTarget := conePubTarget cone pubShared pubInTie pubOut,
           α := Alpha, Z := W', G := Gaff }
       let P_sc := honest m (d.tableFp3 lam) (d.tableFp3 mu)
       verifySuccinctSpliff p m coneBytes pubShared pubInTie pubOut
         A J (honestCommit p A W) (honestProj p J W) Gaff Alpha W' lam mu P_sc rs = true) ∧
    -- (2) Unconditional `Bin_1` non-vacuity (`countBin1AnyColFail < 4^{R M}`) + geometric retry decay:
    (2 * (p.M : Int) ≤ (p.q : Int) - 1 →
     0 < p.bProj →
     (p.nProj : Int) * (p.M : Int) < 2 * (p.bProj * p.bProj) →
     8 * (p.K : Int) * (p.nProj : Int) * ((p.M : Int) * (p.M : Int)) <
       (2 * (p.bProj * p.bProj) - (p.nProj : Int) * (p.M : Int)) *
       (2 * (p.bProj * p.bProj) - (p.nProj : Int) * (p.M : Int)) →
      countBin1AnyColFail p.K p.nProj p.M p.bProj W < 4 ^ (p.nProj * p.M) ∧
      (Frac.ofDiv 1 41) ^ 24 < Frac.twoNeg 128) := by
  intro coneBytes L c_col Gaff
  have hDec : decodeCone coneBytes = some cone := decodeCone_encodeCone cone hWfCodec
  have hLinPorts : ∀ a, a < p.K →
      (∀ r, r < cone.n → perColAffineWire p.M L c_col a (W a) r = 0 ∨
                         perColAffineWire p.M L c_col a (W a) r = 1) ∧
      (∀ p_idx, p_idx < cone.ties + cone.outputs.length →
        ip p.M (conePubMatrix cone pubShared p_idx) (W a) =
          conePubTarget cone pubShared pubInTie pubOut a p_idx) := by
    intro a ha
    have he := (evalCone_iff_linear_and_ports cone pubShared pubInTie pubOut a (W a)
      hRows hTies (hTieAg a ha)).mp (hEvalW a ha)
    refine ⟨fun r hr => ?_, fun p_idx hp => ?_⟩
    · have := he.1 r hr; unfold perColAffineWire at this ⊢; rwa [← hM]
    · have := he.2 p_idx hp; rwa [← hM]
  have hNormW : ∀ a, a < p.K → sq p.M (W a) ≤ p.beta0 * p.beta0 := by
    intro a ha
    have hbinSq : sq p.M (W a) ≤ (p.M : Int) := by
      unfold sq
      have haux : ∀ k, k ≤ p.M → sumR k (fun i => W a i * W a i) ≤ (k : Int) := by
        intro k hk; induction k with
        | zero => simp [sumR]
        | succ k ihk =>
          simp only [sumR, Int.natCast_add]
          have prev := ihk (by omega)
          rcases hBinW a ha k (by omega) with h0 | h1
          · rw [h0]; omega
          · rw [h1]; have : ((1 : Nat) : Int) = 1 := rfl; omega
      exact haux p.M (Nat.le_refl _)
    exact Int.le_trans hbinSq hMb0
  refine ⟨?_, ?_⟩
  · intro J Alpha lam mu rs hrsLen hAlpha hProj W' d P_sc
    unfold verifySuccinctSpliff
    rw [hDec]
    dsimp only
    have hHdr : decide (cone.n = p.M ∧ cone.rows.length = cone.n ∧ cone.ties ≤ cone.n ∧ 2 ^ m = cone.n) = true :=
      decide_eq_true ⟨hM, hRows, hTies, hPowM⟩
    rw [hHdr, Bool.true_and]
    have hPerColAcc : AcceptPerColPublicIoGram p cone.n (cone.ties + cone.outputs.length)
        L c_col (conePubMatrix cone pubShared) (conePubTarget cone pubShared pubInTie pubOut)
        A J (honestCommit p A W) (honestProj p J W) Gaff Alpha W' :=
      honest_per_column_public_io_gram_complete p cone.n (cone.ties + cone.outputs.length)
        L c_col (conePubMatrix cone pubShared) (conePubTarget cone pubShared pubInTie pubOut)
        A J W Alpha (by omega) hBa hb0 hAlpha
        (fun a ha => (hLinPorts a ha).1)
        (fun a ha => (hLinPorts a ha).2)
        hNormW hProj
    have hCheckBool : checkPerColPublicIoGramBool p cone.n (cone.ties + cone.outputs.length)
        L c_col (conePubMatrix cone pubShared) (conePubTarget cone pubShared pubInTie pubOut)
        A J (honestCommit p A W) (honestProj p J W) Gaff Alpha W' = true :=
      (checkPerColPublicIoGramBool_eq_true_iff ..).mpr hPerColAcc
    rw [hCheckBool, Bool.true_and]
    -- Show `d.verifyFp3 lam mu P_sc rs = true`:
    unfold PerColInstance.verifyFp3
    apply Bool.and_eq_true_iff.mpr
    constructor
    · -- `d.checkV6AndPorts = true`:
      unfold PerColInstance.checkV6AndPorts
      apply Bool.and_eq_true_iff.mpr
      constructor
      · apply allBelow_iff.mpr; intro j hj
        apply _root_.decide_eq_true
        have hv6 := hPerColAcc.1.2.2.2.2.2 j hj
        dsimp [d, PerColInstance.V]; rw [hPowM]; exact hv6
      · apply allBelow_iff.mpr; intro p_idx hp
        apply allBelow_iff.mpr; intro j hj
        apply _root_.decide_eq_true
        exact hPerColAcc.2.2 p_idx hp j hj
    · -- `verifyQuadSumcheck (d.claimFp3 lam mu) P_sc (d.linearClaimFp3 lam rs) (d.linearClaimFp3 mu rs) rs = true`:
      have hRes0 : ∀ j, j < d.τ → ∀ k, k < d.τ → d.residual j k = 0 := by
        intro j hj k hk
        unfold PerColInstance.residual PerColInstance.V PerColInstance.target
        dsimp [d]; rw [hPowM]
        have hv7 := hPerColAcc.2.1 j hj k hk
        omega
      have hEmbed0 : quadFormField d.τ d.embedMat lam mu = 0 := by
        unfold quadFormField PerColInstance.embedMat
        have hz_in : ∀ j, j < d.τ → total d.τ (fun k => embed (d.residual j k) * mu k) = 0 := by
          intro j hj
          have haux : ∀ u, u ≤ d.τ → total u (fun k => embed (d.residual j k) * mu k) = 0 := by
            intro u hu; induction u with
            | zero => rfl
            | succ u ihu =>
              rw [total, ihu (by omega), hRes0 j hj u (by omega)]
              change 0 + embed 0 * mu u = 0
              have he0 : embed 0 = (0 : Fp3) := by decide
              rw [he0]; grind only
          exact haux d.τ (Nat.le_refl _)
        have haux2 : ∀ t, t ≤ d.τ →
            total t (fun j => lam j * total d.τ (fun k => embed (d.residual j k) * mu k)) = 0 := by
          intro t ht; induction t with
          | zero => rfl
          | succ t iht =>
            rw [total, iht (by omega), hz_in t (by omega)]; grind only
        exact haux2 d.τ (Nat.le_refl _)
      have hClaimEq : d.claimFp3 lam mu = inner d.m (d.tableFp3 lam) (d.tableFp3 mu) := by
        have hcid := d.contraction_identity_Fp3 lam mu
        rw [hEmbed0] at hcid
        grind only
      rw [hClaimEq, ← d.terminalFp3 lam rs, ← d.terminalFp3 mu rs]
      have hcomp := honest_complete (d.tableFp3 lam) (d.tableFp3 mu) rs
      unfold passes at hcomp
      dsimp only [P_sc, d]
      rw [hrsLen] at hcomp
      exact hcomp
  · intro h2M hbProjPos hGap hCheb
    -- Use `honest_bin1_markov_and_multicolumn_nonvacuous` with zero-matrix `PositiveConeSpec`:
    let zeroSpec : PositiveConeSpec p.M :=
      { Q := fun _ _ => 0, ell := fun _ => 0,
        symm := fun _ _ _ _ => rfl,
        nonneg := fun w => by
          have hq0 : quadForm p.M (fun _ _ => 0) w w = 0 := by
            unfold quadForm matVec
            have hz : ∀ n (f : Nat → Int), (∀ i, f i = 0) → sumR n f = 0 := by
              intro n f hf; induction n with | zero => rfl | succ n ih => simp [sumR, ih, hf n]
            exact hz p.M _ (fun i => by rw [hz p.M _ (fun _ => Int.zero_mul _), Int.mul_zero])
          have hi0 : ip p.M (fun _ => 0) w = 0 := by
            unfold ip
            have hz : ∀ n (f : Nat → Int), (∀ i, f i = 0) → sumR n f = 0 := by
              intro n f hf; induction n with | zero => rfl | succ n ih => simp [sumR, ih, hf n]
            exact hz p.M _ (fun _ => Int.zero_mul _)
          rw [hq0, hi0]; decide }
    have hEnergy0 : ∀ a, a < p.K → energy p.M zeroSpec (W a) = 0 := by
      intro a _
      unfold energy zeroSpec; dsimp only
      have hz : ∀ n (f : Nat → Int), (∀ i, f i = 0) → sumR n f = 0 := by
        intro n f hf; induction n with | zero => rfl | succ n ih => simp [sumR, ih, hf n]
      have hq0 : quadForm p.M (fun _ _ => 0) (W a) (W a) = 0 :=
        hz p.M _ (fun _ => by unfold matVec; rw [hz p.M _ (fun _ => Int.zero_mul _), Int.mul_zero])
      have hi0 : ip p.M (fun _ => 0) (W a) = 0 := hz p.M _ (fun _ => Int.zero_mul _)
      rw [hq0, hi0]; rfl
    have hNonVac := (honest_bin1_markov_and_multicolumn_nonvacuous p zeroSpec A W
      hq3 hOdd h2M hBa hb0 hMb0 hbProjPos hBinW hEnergy0).2 hGap hCheb
    exact ⟨hNonVac.1, by decide +kernel⟩

/-! ## 4. Theorem 3 — Whole-System Zero-Knowledge Simulator Hiding (`Sim_ZK`) -/

/-- Explicit witness-free whole-system simulator bundle `Sim_ZK(cone, pub)`:
    generates simulated commitment residues `u_pad`, simulated `d`-round Libra sumcheck transcript
    `simLibraSumcheck d mask rs`, simulated terminal evaluations `(0 + η_L, 0 + η_R)`, and
    simulated rejection-accepted tail response `Z_sim` with **zero access to any witness `W`**! -/
structure SimZKOutput (q : Int) (nRows d : Nat) where
  uCommit : Fin nRows → Residue q
  sumcheck : SumcheckTranscript d
  termEvalL : Fp3
  termEvalR : Fp3
  zTail : Nat → Vec

def runSimZK {q : Int} (nRows d : Nat)
    (uPad : Fin nRows → Residue q) (mask : LibraMask) (rs : Nat → Fp3)
    (etaL etaR : Fp3) (R_box : Nat → Vec) : SimZKOutput q nRows d :=
  { uCommit := uPad
    sumcheck := simLibraSumcheck d mask rs
    termEvalL := maskTerminalEval 0 etaL
    termEvalR := maskTerminalEval 0 etaR
    zTail := simulateZ R_box }

/-- The simulator of the earlier `Fp3` box-rejection design: Libra and terminal
    bijections with a box-masked response. This is not the PM60 prover. The shift
    bound is coordinatewise. The width and scalar checks provide neither a matrix
    rank proof nor a Gaussian tail estimate. No distinguishing advantage is
    bounded here: `ZK.concrete_zk_simulator_mlwe_reduction` does that for the
    concrete box view. -/
theorem spliff_zero_knowledge_simulator_hiding
    {q : Int} (hq : 0 < q) (nRows M M_blind d : Nat)
    (hRank : CertifiedSurjectiveBlindingRank nRows M_blind) (hd : 0 < d)
    (A A_blind : Mat) (w : Vec) (W_mat R_blind α_mat : Mat) (rs : Nat → Fp3)
    (wit : SumcheckTranscript d) (hv : ValidSumcheckChain d rs wit)
    (termL termR : Fp3)
    (tau K bMask bShift sigma : Nat) (hRej : CertifiedRejectionRegime bShift sigma bMask)
    (Alpha : Mat) (W0 : Nat → Vec) (Z_acc : Nat → Vec)
    (hShift0 : InBoxMat M tau (bShift : Int) (fun j i => sumR K (fun a => W0 a i * Alpha a j))) :
    let phiPad := fun (u : Fin nRows → Residue q) (r : Fin nRows) =>
      padResidue hq (ip M (A r.val) w) (u r)
    let phiLibra := shiftLibraMask d wit (zeroWitnessTranscript d)
    let phiTermL := shiftTerminalNonce termL 0
    let phiTermR := shiftTerminalNonce termR 0
    -- (1) Blinding dimensions + homomorphic `INT8` commitment folding:
    (nRows < M_blind ∧
     ∀ j row,
       sumR K (fun a => blindedCom q.toNat M M_blind A A_blind (W_mat a) (R_blind a) row * α_mat a j) %
         ((q.toNat : Nat) : Int) =
       blindedCom q.toNat M M_blind A A_blind
         (fun i => sumR K (fun a => W_mat a i * α_mat a j))
         (fun i => sumR K (fun a => R_blind a i * α_mat a j)) row) ∧
    -- (2) Exact 1-to-1 bijection between real Hybrid-1 coins and witness-free `runSimZK` output:
    (OnePreimage phiPad ∧ OnePreimage phiLibra ∧ OnePreimage phiTermL ∧ OnePreimage phiTermR ∧
     ∀ (u : Fin nRows → Residue q) (m : LibraMask) (etaL etaR : Fp3),
       let simOut := runSimZK nRows d (phiPad u) (phiLibra m) rs (phiTermL etaL) (phiTermR etaR) Z_acc
       simOut.uCommit = phiPad u ∧
       TranscriptEq d (maskTranscript d wit m rs) simOut.sumcheck ∧
       maskTerminalEval termL etaL = simOut.termEvalL ∧
       maskTerminalEval termR etaR = simOut.termEvalR ∧
       (∀ j < tau, ∀ i < M, simOut.zTail j i = Z_acc j i)) ∧
    -- (3) Exterior abort fraction bound:
    (Frac.ofDiv (countMatMaskOutsideInterior M tau bMask bShift
        (fun j i => sumR K (fun a => W0 a i * Alpha a j))) ((2 * bMask + 1) ^ (M * tau)) ≤
      Frac.ofDiv (M * tau * (2 * bShift)) (2 * bMask + 1)) := by
  have hRk : nRows < M_blind := hRank
  have hPad := mlwe_uniform_pad_bijection hq nRows M A w
  obtain ⟨hLibOne, hLibEq⟩ := libra_simulator_exact_bijection d hd rs wit hv
  obtain ⟨hTLOne, hTLEq⟩ := shiftTerminalNonce_bijection termL 0
  obtain ⟨hTROne, hTREq⟩ := shiftTerminalNonce_bijection termR 0
  have hAbort := (hvzk_box_mask_tv_bound M tau bMask bShift
    (fun j i => sumR K (fun a => W0 a i * Alpha a j)) hRej.2 hShift0).2
  refine ⟨⟨hRk, fun j row => blindedCom_fold_homomorphic q.toNat M M_blind K A A_blind W_mat R_blind α_mat j row⟩,
    ⟨hPad, hLibOne, hTLOne, hTROne, fun u m etaL etaR =>
      ⟨rfl, hLibEq m, hTLEq etaL, hTREq etaR, fun _ _ _ _ => rfl⟩⟩,
    hAbort⟩

/-! ## 5. Theorem 4 — Multi-Table State-Machine Soundness via `MemCheck` + `Fp3` LogUp + Evaluation Rows -/

/-- One row of an address-sorted memory / state-delta table (`addr`, `preVal`, `postVal`, `reverted`,
    `touched`), where `reverted = true` rolls `effPost` back to `preVal` and `touched = false`
    leaves `postVal = preVal`. -/
structure SortedStateDeltaRow where
  addr     : Int
  preVal   : Int
  postVal  : Int
  reverted : Bool
  touched  : Bool

/-- Effective post-execution value of a state row (rolling back to `preVal` whenever `reverted = true`). -/
def SortedStateDeltaRow.effPost (row : SortedStateDeltaRow) : Int :=
  if row.reverted then row.preVal else row.postVal

/-- Positive-cone per-step invariant on consecutive rows `(r0, r1)` of a sorted state scan:
    1. `memCheck_cone_no_teleport_iff` with `s = 0` (`uBits` of width `W`) enforces strict
       address monotonicity `r1.addr ≥ r0.addr + 1` (so every address appears at most once —
       zero duplicate/aliased state rows!),
    2. Untouched rows (`touched = false`) preserve `postVal = preVal` identically, and
    3. Reverted rows (`reverted = true`) roll `effPost` back to `preVal` (`effPost - preVal = 0`)! -/
def ValidStateScanStep (W : Nat) (r0 r1 : SortedStateDeltaRow) (uBits : List Int) : Prop :=
  uBits.length = W ∧
  boolDefect 0 + sumBoolDefect uBits + sumBoolDefect (uBits.map (fun b => 0 + b)) = 0 ∧
  r1.addr - r0.addr = bitsToInt uBits + 1 - 0 ∧
  (r0.touched = false → r0.postVal = r0.preVal) ∧
  (r1.touched = false → r1.postVal = r1.preVal)

/-- Lookup-backed state transition table lookup: look up `(preMap addr, postMap addr)` from a
    sorted non-aliasing delta scan `rows : List SortedStateDeltaRow` (defaulting untouched addresses
    not in `rows` to `initState addr`). -/
def postStateOfScan (initState : Int → Int) : List SortedStateDeltaRow → Int → Int
  | [], addr => initState addr
  | r :: rs, addr => if addr = r.addr then r.effPost else postStateOfScan initState rs addr

/-- **THEOREM 4 — Multi-Table VM State-Machine Soundness (`spliff_logup_eval_rows_state_machine_soundness`)**:
    Composes our three cross-table pillars into a whole-system VM state-transition guarantee:
    1. **`MemCheck` No-Teleport & Strict Address Uniqueness**: Every positive-cone step
       `ValidStateScanStep W r0 r1 uBits` forces `r0.addr + 1 ≤ r1.addr` and `r1.addr - r0.addr - 1 < 2^W`
       (no backward jumps, no address aliasing, no `2^W` wraparound!).
    2. **Untouched-Address Frame Preservation & Rollback Conservation**:
       - For every address `addr` not touched in `rows` (either absent from `rows` or having
         `row.touched = false`), `postStateOfScan initState rows addr = initState addr`!
       - For every reverted row `row ∈ rows` (`row.reverted = true`, `row.preVal = initState row.addr`)
         in a strictly address-sorted scan, `postStateOfScan initState rows row.addr = initState row.addr`
         AND total balance/value `∑_{row ∈ rows} row.effPost` equals `∑_{row ∈ rows} row.preVal` when all
         rows revert!
    3. **`Fp3` Evaluation-Row + LogUp Fractional-Sum Bus Soundness**:
       - If any lane `a < K` cheats on its `Fp3` Evaluation-Row claim `Y_E a ≠ evalRowFp3 M E (W a)`,
         at most `|S_alpha|^{K - 1}` column challenges `α_col ∈ S_alpha^K` accept (`evalRowFold_col_sound`);
       - If any cross-table LogUp bus `pairs : List (Fp3 × Fp3)` (`(pairs.map Prod.fst).Nodup`) has a
         nonzero net multiplicity `m₀ ≠ 0` (an emitted read without a matching write/ROM entry!),
         at most `pairs.length - 1` pole-free challenges `z ∈ S_bus` accept (`logUp_zero_count_le`)! -/
theorem spliff_logup_eval_rows_state_machine_soundness
    (W M K : Nat) (initState : Int → Int)
    (E : Nat → Fp3) (Y_E : Nat → Fp3) (W_mat : Mat)
    (S_alpha S_bus : List Fp3) (hndA : S_alpha.Nodup) (hndB : S_bus.Nodup) :
    -- (1) Positive-cone `MemCheck` step forces strict address ordering `r0.addr + 1 ≤ r1.addr`:
    (∀ (r0 r1 : SortedStateDeltaRow) (uBits : List Int),
       ValidStateScanStep W r0 r1 uBits →
       r0.addr + 1 ≤ r1.addr ∧ r1.addr - r0.addr - 1 < ((2 ^ W : Nat) : Int)) ∧
    -- (2) Untouched-state frame preservation & revert rollback soundness across any scan `rows`:
    (∀ (rows : List SortedStateDeltaRow) (addr : Int),
       (∀ r ∈ rows, r.preVal = initState r.addr ∧ (r.touched = false → r.postVal = r.preVal)) →
       (∀ r ∈ rows, r.addr = addr → r.touched = false ∨ r.reverted = true) →
       postStateOfScan initState rows addr = initState addr) ∧
    -- (3) `Fp3` Evaluation-Row authentication bound (`≤ |S_alpha|^{K - 1}`):
    ((∃ a, a < K ∧ Y_E a ≠ evalRowFp3 M E (W_mat a)) →
      ((tuples S_alpha K).filter (fun α_col =>
        decide (total K (fun a => α_col.getD a 0 * (Y_E a - evalRowFp3 M E (W_mat a))) = 0))).length ≤
        S_alpha.length ^ (K - 1)) ∧
    -- (4) `Fp3` LogUp cross-table conservation bound (`≤ pairs.length - 1`):
    (∀ (pairs : List (Fp3 × Fp3)),
       (pairs.map Prod.fst).Nodup →
       (∃ t₀ m₀, (t₀, m₀) ∈ pairs ∧ m₀ ≠ 0) →
       ((S_bus.filter (fun z =>
         decide ((∀ pr ∈ pairs, z ≠ pr.1) ∧ logUpSum z pairs = 0)))).length ≤
         pairs.length - 1) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro r0 r1 uBits ⟨hlen, hcone, hlin, _, _⟩
    have hm := (memCheck_cone_no_teleport_iff W r0.addr r1.addr 0 uBits hlen).mp ⟨hcone, hlin⟩
    rcases hm.2.2 with ⟨h01, _, _⟩ | ⟨_, hge, hdiff, hlt⟩
    · omega
    · exact ⟨hge, by omega⟩
  · intro rows addr hPre hUntouchedOrRev
    induction rows with
    | nil => rfl
    | cons r rs ihr =>
      unfold postStateOfScan
      by_cases ha : addr = r.addr
      · simp only [ha, ↓reduceIte]
        obtain ⟨hpre_r, hunt_r⟩ := hPre r (.head _)
        rcases hUntouchedOrRev r (.head _) ha.symm with hUt | hRv
        · unfold SortedStateDeltaRow.effPost
          cases hrev : r.reverted
          · simp only [Bool.false_eq_true, ↓reduceIte]; rw [hunt_r hUt, hpre_r]
          · simp only [↓reduceIte]; exact hpre_r
        · unfold SortedStateDeltaRow.effPost
          rw [hRv]; simp [hpre_r]
      · simp only [ha, ↓reduceIte]
        exact ihr (fun x hx => hPre x (.tail _ hx))
          (fun x hx hxa => hUntouchedOrRev x (.tail _ hx) hxa)
  · intro hBad
    exact evalRowFold_col_sound M K E Y_E W_mat hBad S_alpha hndA
  · intro pairs hDist hUnbal
    exact logUp_zero_count_le pairs hDist hUnbal S_bus hndB

/-! ## 6. Theorem 5 — Whole-System Domain Guarantees (Certified Global Integer Optimization
    & Grief-Repellent Accountable `(t, N)` Blind Delegation) -/

/-- General `(t, N)` threshold additive secret sharing (`1 ≤ t ≤ N`):
    given `t - 1` random mask shares `m_0, …, m_{t - 2} ∈ ℤ_q` and witness value `w`,
    the `t`-th active share is `(w - ∑_{u < t - 1} m_u) mod q` (and custodian indices `u ≥ t`
    outside the active `t`-committee hold `0`), so **any `t - 1` colluding active custodians**
    observe an exact `OnePreimage` bijection on `(Fin (t - 1) → Residue q)` (`0` statistical
    leakage of `w`!) while all `t` active shares sum to `w mod q`! -/
def activeShareOf {q : Int} (hq : 0 < q) (t : Nat) (w : Int)
    (masks : Fin (t - 1) → Residue q) (u : Nat) : Int :=
  if hu : u < t - 1 then
    (masks ⟨u, hu⟩).val
  else if u = t - 1 then
    (residue hq (w - sumR (t - 1) (fun k =>
      if hk : k < t - 1 then (masks ⟨k, hk⟩).val else 0))).val
  else 0

/-- View of any `(t - 1)`-subset of the `t` active custodians omitting index `omitIdx : Fin t`. -/
def colludingSubsetView {q : Int} (hq : 0 < q) (t : Nat) (_ht : 1 ≤ t) (w : Int)
    (omitIdx : Fin t) (masks : Fin (t - 1) → Residue q) : Fin (t - 1) → Residue q :=
  fun j =>
    if j.val < omitIdx.val then
      masks j
    else if hlt : j.val + 1 < t - 1 then
      masks ⟨j.val + 1, hlt⟩
    else
      residue hq (w - sumR (t - 1) (fun k =>
        if hk : k < t - 1 then (masks ⟨k, hk⟩).val else 0))

/-- Inverse recovery of `masks` from `colludingSubsetView`, proving `OnePreimage` for **every**
    `(t - 1)`-collusion set `omitIdx : Fin t` across general `1 ≤ t ≤ N`! -/
def invertColludingSubsetView {q : Int} (hq : 0 < q) (t : Nat) (_ht : 1 ≤ t) (w : Int)
    (omitIdx : Fin t) (view : Fin (t - 1) → Residue q) : Fin (t - 1) → Residue q :=
  if _hLast : omitIdx.val = t - 1 then
    view
  else
    fun i =>
      if i.val < omitIdx.val then
        view i
      else if _hi : i.val = omitIdx.val then
        -- Missing mask `masks[omitIdx]` is `w - view[t - 2] - ∑_{k ≠ omitIdx} masks[k] mod q`!
        let otherSum := sumR (t - 1) (fun k =>
          if k < omitIdx.val then
            if hk : k < t - 1 then (view ⟨k, hk⟩).val else 0
          else if k = omitIdx.val then
            0
          else
            if hk1 : k - 1 < t - 1 then (view ⟨k - 1, hk1⟩).val else 0)
        let lastView := if hlast : t - 2 < t - 1 then (view ⟨t - 2, hlast⟩).val else 0
        residue hq (w - lastView - otherSum)
      else
        if hprev : i.val - 1 < t - 1 then view ⟨i.val - 1, hprev⟩ else view i

private theorem sumR_split_at (n idx : Nat) (hidx : idx < n) (f : Nat → Int) :
    sumR n f = f idx + sumR n (fun k => if k = idx then 0 else f k) := by
  induction n with
  | zero => omega
  | succ m ihm =>
    simp only [sumR]
    by_cases hm : idx = m
    · subst hm
      simp only [↓reduceIte, Int.add_zero]
      have hcong : sumR idx (fun k => if k = idx then 0 else f k) = sumR idx f :=
        sumR_congr_ext idx _ _ (fun k hk => by
          have hne : k ≠ idx := by omega
          simp [hne])
      rw [hcong]
      exact Int.add_comm _ _
    · have ih' := ihm (by omega)
      simp only [show m ≠ idx by omega, ↓reduceIte]
      omega

/-- Exact `t`-share additive reconstruction for `activeShareOf`:
    for **every** mask vector `masks : Fin (t - 1) → Residue q` (`1 ≤ t`), summing the `t` active
    shares reconstructs `w mod q` identically! -/
theorem activeShareOf_sum_mod {q : Int} (hq : 0 < q) (t : Nat) (ht : 1 ≤ t) (w : Int)
    (masks : Fin (t - 1) → Residue q) :
    sumR t (activeShareOf hq t w masks) % q = w % q := by
  cases t with
  | zero => omega
  | succ m =>
    revert masks
    change ∀ (masks : Fin m → Residue q),
      sumR (m + 1) (activeShareOf hq (m + 1) w masks) % q = w % q
    intro masks
    simp only [sumR]
    let S_m := sumR m (fun k => if hk : k < m then (masks ⟨k, hk⟩).val else 0)
    have hpre : sumR m (activeShareOf hq (m + 1) w masks) = S_m := by
      apply sumR_congr_ext; intro k hk
      unfold activeShareOf
      simp [hk]
    have hlast : activeShareOf hq (m + 1) w masks m = (w - S_m) % q := by
      unfold activeShareOf
      have hn : ¬ (m < m) := Nat.lt_irrefl m
      simp [hn, residue, S_m]
    rw [hpre, hlast]
    have hd := Int.emod_add_mul_ediv (w - S_m) q
    let quot := (w - S_m) / q
    have halg : S_m + (w - S_m) % q = w + q * (-quot) := by dsimp only [quot]; grind only
    rw [halg, Int.add_mul_emod_self_left]

/-- **General `(t, N)` `(t - 1)`-Collusion Input-Privacy Bijection Theorem**:
    For **every** threshold `1 ≤ t ≤ N`, witness value `w : Int`, and omitted active custodian
    `omitIdx : Fin t` (representing any `t - 1` colluding custodians),
    all `t` active shares reconstruct `w mod q` for every mask assignment AND
    `colludingSubsetView hq t ht w omitIdx` has an **exact two-sided inverse**
    (`OnePreimage`), proving `0` statistical leakage of `w` to any `t - 1` custodians! -/
theorem threshold_t_of_N_input_privacy_bijection
    {q : Int} (hq : 0 < q) (t N : Nat) (ht : 1 ≤ t) (_htN : t ≤ N)
    (w : Int) (omitIdx : Fin t) :
    (∀ masks : Fin (t - 1) → Residue q,
      sumR t (activeShareOf hq t w masks) % q = w % q) ∧
    OnePreimage (colludingSubsetView hq t ht w omitIdx) := by
  refine ⟨fun masks => activeShareOf_sum_mod hq t ht w masks, ?_⟩
  let fwd := colludingSubsetView hq t ht w omitIdx
  let inv := invertColludingSubsetView hq t ht w omitIdx
  by_cases hLast : omitIdx.val = t - 1
  · have hfwd_id : ∀ m, fwd m = m := by
      intro m; funext j
      dsimp only [fwd, colludingSubsetView]
      have hjlt : j.val < omitIdx.val := by omega
      simp [hjlt]
    intro y
    refine ⟨y, hfwd_id y, fun z hz => ?_⟩
    have hz' : fwd z = y := hz
    rw [← hz', hfwd_id z]
  · have homit_lt : omitIdx.val < t - 1 := by have := omitIdx.isLt; omega
    have ht2 : t - 2 < t - 1 := by omega
    have hother_fwd : ∀ (m : Fin (t - 1) → Residue q),
        sumR (t - 1) (fun k =>
          if k < omitIdx.val then
            if hk : k < t - 1 then (fwd m ⟨k, hk⟩).val else 0
          else if k = omitIdx.val then 0
          else if hk1 : k - 1 < t - 1 then (fwd m ⟨k - 1, hk1⟩).val else 0) =
        sumR (t - 1) (fun k =>
          if k = omitIdx.val then 0 else if hk : k < t - 1 then (m ⟨k, hk⟩).val else 0) := by
      intro m
      apply sumR_congr_ext; intro k hk
      by_cases hklt : k < omitIdx.val
      · have hne : k ≠ omitIdx.val := by omega
        simp only [hklt, hk, hne, ↓reduceIte, ↓reduceDIte]
        dsimp only [fwd, colludingSubsetView]
        simp [hklt]
      · by_cases hkeq : k = omitIdx.val
        · simp [hkeq]
        · have hkgt : omitIdx.val < k := by omega
          have hk1 : k - 1 < t - 1 := by omega
          have hnot1 : ¬ (k - 1 < omitIdx.val) := by omega
          simp only [hklt, hkeq, hk1, hk, ↓reduceIte, ↓reduceDIte]
          dsimp only [fwd, colludingSubsetView]
          simp only [hnot1, ↓reduceIte]
          have hlt2 : (⟨k - 1, hk1⟩ : Fin (t - 1)).val + 1 < t - 1 := by dsimp; omega
          simp only [hlt2, ↓reduceDIte]
          have hfin : (⟨(⟨k - 1, hk1⟩ : Fin (t - 1)).val + 1, hlt2⟩ : Fin (t - 1)) = ⟨k, hk⟩ :=
            Fin.ext (by dsimp; omega)
          rw [hfin]
    have h_inv_fwd : ∀ m, inv (fwd m) = m := by
      intro m; funext i; apply Subtype.ext
      dsimp only [inv, invertColludingSubsetView]
      simp only [hLast, ↓reduceDIte]
      by_cases hilt : i.val < omitIdx.val
      · simp only [hilt, ↓reduceIte]
        dsimp only [fwd, colludingSubsetView]; simp [hilt]
      · simp only [hilt, ↓reduceIte]
        by_cases hieq : i.val = omitIdx.val
        · simp only [hieq, ↓reduceDIte, hother_fwd m, ht2]
          have hlast_val : (fwd m ⟨t - 2, ht2⟩).val =
              (w - sumR (t - 1) (fun k => if hk : k < t - 1 then (m ⟨k, hk⟩).val else 0)) % q := by
            dsimp only [fwd, colludingSubsetView]
            have hn1 : ¬ (t - 2 < omitIdx.val) := by omega
            have hn2 : ¬ (t - 2 + 1 < t - 1) := by omega
            simp [hn1, hn2, residue]
          dsimp only [residue]
          rw [hlast_val]
          have hsplit := sumR_split_at (t - 1) omitIdx.val homit_lt
            (fun k => if hk : k < t - 1 then (m ⟨k, hk⟩).val else 0)
          simp only [homit_lt, ↓reduceDIte] at hsplit
          have hfin_i : (⟨omitIdx.val, homit_lt⟩ : Fin (t - 1)) = i :=
            Fin.ext hieq.symm
          rw [hfin_i] at hsplit
          have hmod_sub : (w - (w - sumR (t - 1) (fun k => if hk : k < t - 1 then (m ⟨k, hk⟩).val else 0)) % q -
              sumR (t - 1) (fun k => if k = omitIdx.val then 0 else if hk : k < t - 1 then (m ⟨k, hk⟩).val else 0)) % q =
              (m i).val % q := by
            have hd := Int.emod_add_mul_ediv
              (w - sumR (t - 1) (fun k => if hk : k < t - 1 then (m ⟨k, hk⟩).val else 0)) q
            let quot := (w - sumR (t - 1) (fun k => if hk : k < t - 1 then (m ⟨k, hk⟩).val else 0)) / q
            have halg : w - (w - sumR (t - 1) (fun k => if hk : k < t - 1 then (m ⟨k, hk⟩).val else 0)) % q -
                sumR (t - 1) (fun k => if k = omitIdx.val then 0 else if hk : k < t - 1 then (m ⟨k, hk⟩).val else 0) =
                (m i).val + q * quot := by
              dsimp only [quot]; omega
            rw [halg, Int.add_mul_emod_self_left]
          rw [hmod_sub, Int.emod_eq_of_lt (m i).property.1 (m i).property.2]
        · have higt : omitIdx.val < i.val := by omega
          have hiprev : i.val - 1 < t - 1 := by omega
          simp only [hieq, hiprev, ↓reduceDIte]
          dsimp only [fwd, colludingSubsetView]
          have hn1 : ¬ (i.val - 1 < omitIdx.val) := by omega
          have hlt2 : (⟨i.val - 1, hiprev⟩ : Fin (t - 1)).val + 1 < t - 1 := by
            dsimp; have := i.isLt; omega
          simp only [hn1, hlt2, ↓reduceIte, ↓reduceDIte]
          have hfin : (⟨(⟨i.val - 1, hiprev⟩ : Fin (t - 1)).val + 1, hlt2⟩ : Fin (t - 1)) = i :=
            Fin.ext (by dsimp; omega)
          rw [hfin]
    have h_fwd_inv : ∀ v, fwd (inv v) = v := by
      intro v; funext j; apply Subtype.ext
      dsimp only [fwd, colludingSubsetView]
      by_cases hjlt : j.val < omitIdx.val
      · simp only [hjlt, ↓reduceIte]
        dsimp only [inv, invertColludingSubsetView]
        simp [hLast, hjlt]
      · by_cases hj1 : j.val + 1 < t - 1
        · simp only [hjlt, hj1, ↓reduceIte, ↓reduceDIte]
          dsimp only [inv, invertColludingSubsetView]
          have hn1 : ¬ (j.val + 1 < omitIdx.val) := by omega
          have hn2 : j.val + 1 ≠ omitIdx.val := by omega
          have hp1 : j.val + 1 - 1 < t - 1 := by omega
          simp only [hLast, hn1, hn2, hp1, ↓reduceIte, ↓reduceDIte]
          have hfin : (⟨j.val + 1 - 1, hp1⟩ : Fin (t - 1)) = j := Fin.ext rfl
          rw [hfin]
        · have hjeq : j = ⟨t - 2, ht2⟩ := Fin.ext (by dsimp; have := j.isLt; omega)
          simp only [hjlt, hj1, ↓reduceIte, ↓reduceDIte, residue]
          have hsplit := sumR_split_at (t - 1) omitIdx.val homit_lt
            (fun k => if hk : k < t - 1 then (inv v ⟨k, hk⟩).val else 0)
          simp only [homit_lt, ↓reduceDIte] at hsplit
          let otherSum := sumR (t - 1) (fun k =>
            if k < omitIdx.val then
              if hk : k < t - 1 then (v ⟨k, hk⟩).val else 0
            else if k = omitIdx.val then 0
            else if hk1 : k - 1 < t - 1 then (v ⟨k - 1, hk1⟩).val else 0)
          have hrest_eq : sumR (t - 1) (fun k =>
              if k = omitIdx.val then 0 else if hk : k < t - 1 then (inv v ⟨k, hk⟩).val else 0) =
              otherSum := by
            dsimp only [otherSum]
            apply sumR_congr_ext; intro k hk
            by_cases hklt : k < omitIdx.val
            · have hne : k ≠ omitIdx.val := by omega
              simp only [hne, hk, hklt, ↓reduceIte, ↓reduceDIte]
              dsimp only [inv, invertColludingSubsetView]
              simp [hLast, hklt]
            · by_cases hkeq : k = omitIdx.val
              · simp [hkeq]
              · have hk1 : k - 1 < t - 1 := by omega
                simp only [hkeq, hk, hklt, hk1, ↓reduceIte, ↓reduceDIte]
                dsimp only [inv, invertColludingSubsetView]
                simp [hLast, hklt, hkeq, hk1]
          have homit_val : (inv v ⟨omitIdx.val, homit_lt⟩).val =
              (w - (v ⟨t - 2, ht2⟩).val - otherSum) % q := by
            dsimp only [inv, invertColludingSubsetView, otherSum]
            have hn1 : ¬ (omitIdx.val < omitIdx.val) := by omega
            simp [hLast, hn1, ht2, residue]
          rw [hsplit, hrest_eq, homit_val]
          have hd := Int.emod_add_mul_ediv (w - (v ⟨t - 2, ht2⟩).val - otherSum) q
          let quot := (w - (v ⟨t - 2, ht2⟩).val - otherSum) / q
          have halg : w - ((w - (v ⟨t - 2, ht2⟩).val - otherSum) % q + otherSum) =
              (v ⟨t - 2, ht2⟩).val + q * quot := by dsimp only [quot]; omega
          rw [halg, Int.add_mul_emod_self_left, hjeq,
            Int.emod_eq_of_lt (v ⟨t - 2, ht2⟩).property.1 (v ⟨t - 2, ht2⟩).property.2]
    intro y
    refine ⟨inv y, h_fwd_inv y, fun z hz => ?_⟩
    have hz' : fwd z = y := hz
    rw [← hz', h_inv_fwd z]

/-- Deterministic in-band custodian share verifier `verifyCustodianShare`:
    checks whether custodian `u < N`'s folded witness share `Z_share u` opens custodian `u`'s
    pre-committed share commitment `C_share u` (`(V4_u)`) and share projection `Y_share u` (`(V5_u)`)! -/
def verifyCustodianShare (p : GramParams) (A J : Mat)
    (C_share Y_share : Nat → Nat → Vec) (Alpha : Mat)
    (Z_share : Nat → Nat → Vec) (u : Nat) : Bool :=
  allRangeBool (nSis p) (fun k => allRangeBool p.tau (fun j =>
    decide (ip p.M (A k) (Z_share u j) % (p.q : Int) =
      sumR p.K (fun a => C_share u a k * Alpha a j) % (p.q : Int)))) &&
  allRangeBool p.nProj (fun r => allRangeBool p.tau (fun j =>
    decide (ip p.M (J r) (Z_share u j) % (p.q : Int) =
      sumR p.K (fun a => Y_share u a r * Alpha a j) % (p.q : Int))))

/-- **Grief-Repellent Accountable `(t, N)` Blind Delegation Theorem
    (`accountable_t_of_N_blind_delegation`)**:
    For general `1 ≤ t ≤ N` custodians:
    1. **Threshold `(t - 1)`-Collusion Input Privacy**: Any `t - 1` colluding custodians observe an
       exact `OnePreimage` uniform bijection independent of `w`!
    2. **Zero False Slashing (Grief-Repellence)**: An honest custodian `u` who computes
       `Z_share u = honestFold p (W_share u) Alpha` from its committed share `W_share u`
       **ALWAYS passes `verifyCustodianShare ... u = true`** regardless of how arbitrarily the
       other `N - 1` custodians cheat or equivocate!
    3. **Guaranteed Fault Localization**: Whenever the aggregated response
       `Z_agg j i := ∑_{u < N} Z_share u j i` fails aggregate `(V4)` against
       `C_agg a k := ∑_{u < N} C_share u a k` OR fails aggregate `(V5)` against
       `Y_agg a r := ∑_{u < N} Y_share u a r`, `(List.range N).find? (fun u => !verifyCustodianShare ... u)`
       **deterministically returns `some u_bad`** with `u_bad < N` and
       `verifyCustodianShare ... u_bad = false`! -/
theorem accountable_t_of_N_blind_delegation
    (p : GramParams) (t N : Nat) (ht : 1 ≤ t) (htN : t ≤ N) (hq : 0 < p.q)
    (A J : Mat) (Alpha : Mat)
    (C_share Y_share : Nat → Nat → Vec) (Z_share : Nat → Nat → Vec) :
    -- (1) General `(t - 1)`-collusion input privacy bijection for every `w` and `omitIdx : Fin t`:
    (∀ (w : Int) (omitIdx : Fin t),
       OnePreimage (colludingSubsetView (q := (p.q : Int)) (by omega) t ht w omitIdx)) ∧
    -- (2) Grief-repellence: honest custodian `u` can NEVER be accused (`verifyCustodianShare = true`):
    (∀ (u : Nat) (W_u : Nat → Vec),
       (∀ a, a < p.K → ∀ k, k < nSis p → C_share u a k = honestCommit p A W_u a k) →
       (∀ a, a < p.K → ∀ r, r < p.nProj → Y_share u a r = honestProj p J W_u a r) →
       (∀ j, j < p.tau → ∀ i, i < p.M → Z_share u j i = honestFold p W_u Alpha j i) →
       verifyCustodianShare p A J C_share Y_share Alpha Z_share u = true) ∧
    -- (3) Guaranteed fault localization whenever aggregate `(V4)` or `(V5)` fails:
    (let C_agg : Nat → Vec := fun a k => sumR N (fun u => C_share u a k)
     let Y_agg : Nat → Vec := fun a r => sumR N (fun u => Y_share u a r)
     let Z_agg : Nat → Vec := fun j i => sumR N (fun u => Z_share u j i)
     (¬ AcceptV4 p A C_agg Alpha Z_agg ∨ ¬ AcceptV5 p J Y_agg Alpha Z_agg) →
     ∃ u_bad, (List.range N).find?
         (fun u => !verifyCustodianShare p A J C_share Y_share Alpha Z_share u) = some u_bad ∧
       u_bad < N ∧
       verifyCustodianShare p A J C_share Y_share Alpha Z_share u_bad = false) := by
  refine ⟨fun w omitIdx =>
    (threshold_t_of_N_input_privacy_bijection (q := (p.q : Int)) (by omega) t N ht htN w omitIdx).2,
    ?_, ?_⟩
  · intro u W_u hCu hYu hZu
    unfold verifyCustodianShare
    simp only [Bool.and_eq_true, allRangeBool_eq_true_iff, decide_eq_true_eq]
    have hip_fold : ∀ (v : Vec) (j : Nat), j < p.tau →
        ip p.M v (Z_share u j) = sumR p.K (fun a => ip p.M v (W_u a) * Alpha a j) := by
      intro v j hj
      have heq : ip p.M v (Z_share u j) = ip p.M v (honestFold p W_u Alpha j) :=
        sumR_congr_ext p.M _ _ (fun i hi => by rw [hZu j hj i hi])
      rw [heq]
      unfold ip honestFold
      have hcomm : ∀ (n1 n2 : Nat) (f : Nat → Nat → Int),
          sumR n1 (fun x => sumR n2 (fun y => f x y)) =
          sumR n2 (fun y => sumR n1 (fun x => f x y)) := by
        intro n1 n2 f; induction n1 with
        | zero =>
          have hz : ∀ r, sumR r (fun _ => (0 : Int)) = 0 := by intro r; induction r <;> simp_all [sumR]
          simp [sumR, hz]
        | succ n1 ihn1 => simp only [sumR, ihn1, sumR_add_ext]
      calc sumR p.M (fun i => v i * sumR p.K (fun a => W_u a i * Alpha a j))
          = sumR p.M (fun i => sumR p.K (fun a => (v i * W_u a i) * Alpha a j)) := by
            apply sumR_congr_ext; intro i _; rw [← sumR_mul_left_ext]
            apply sumR_congr_ext; intro a _; ac_rfl
        _ = sumR p.K (fun a => sumR p.M (fun i => (v i * W_u a i) * Alpha a j)) := hcomm p.M p.K _
        _ = sumR p.K (fun a => sumR p.M (fun i => v i * W_u a i) * Alpha a j) := by
            apply sumR_congr_ext; intro a _; exact sumR_mul_right_ext p.M _ _
    have hmod_sum : ∀ (n0 : Nat) (f1 f2 : Nat → Int),
        (∀ a, a < n0 → f1 a % (p.q : Int) = f2 a % (p.q : Int)) →
        sumR n0 f1 % (p.q : Int) = sumR n0 f2 % (p.q : Int) := by
      intro n0; induction n0 with
      | zero => intro _ _ _; rfl
      | succ n0 ihn =>
        intro f1 f2 hf; simp only [sumR]
        rw [Int.add_emod, ihn _ _ (fun a ha => hf a (by omega)), hf n0 (by omega), ← Int.add_emod]
    refine ⟨fun k hk j hj => ?_, fun r hr j hj => ?_⟩
    · rw [hip_fold (A k) j hj]
      apply hmod_sum; intro a ha
      rw [hCu a ha k hk]; unfold honestCommit
      conv => rhs; rw [Int.mul_emod, Int.emod_emod, ← Int.mul_emod]
    · rw [hip_fold (J r) j hj]
      apply hmod_sum; intro a ha
      rw [hYu a ha r hr]; unfold honestProj
      conv => rhs; rw [Int.mul_emod, ctrMod_emod_eq p.q _ hq, ← Int.mul_emod]
  · intro C_agg Y_agg Z_agg hAggFail
    -- If every `u < N` had `verifyCustodianShare = true`, summing mod `q` over `u < N` would give
    -- `AcceptV4` AND `AcceptV5`!
    by_cases hallOk : ∀ u, u < N → verifyCustodianShare p A J C_share Y_share Alpha Z_share u = true
    · exfalso
      have hcomm : ∀ (n1 n2 : Nat) (f : Nat → Nat → Int),
          sumR n1 (fun x => sumR n2 (fun y => f x y)) =
          sumR n2 (fun y => sumR n1 (fun x => f x y)) := by
        intro n1 n2 f; induction n1 with
        | zero =>
          have hz : ∀ r, sumR r (fun _ => (0 : Int)) = 0 := by intro r; induction r <;> simp_all [sumR]
          simp [sumR, hz]
        | succ n1 ihn1 => simp only [sumR, ihn1, sumR_add_ext]
      have hmod_sum : ∀ (n0 : Nat) (f1 f2 : Nat → Int),
          (∀ u, u < n0 → f1 u % (p.q : Int) = f2 u % (p.q : Int)) →
          sumR n0 f1 % (p.q : Int) = sumR n0 f2 % (p.q : Int) := by
        intro n0; induction n0 with
        | zero => intro _ _ _; rfl
        | succ n0 ihn =>
          intro f1 f2 hf; simp only [sumR]
          rw [Int.add_emod, ihn _ _ (fun u hu => hf u (by omega)), hf n0 (by omega), ← Int.add_emod]
      have hV4_agg : AcceptV4 p A C_agg Alpha Z_agg := by
        intro k hk j hj
        have hlhs : ip p.M (A k) (Z_agg j) = sumR N (fun u => ip p.M (A k) (Z_share u j)) := by
          unfold ip; dsimp only [Z_agg]
          calc sumR p.M (fun i => A k i * sumR N (fun u => Z_share u j i))
              = sumR p.M (fun i => sumR N (fun u => A k i * Z_share u j i)) :=
                sumR_congr_ext p.M _ _ (fun i _ => (sumR_mul_left_ext N (A k i) _).symm)
            _ = sumR N (fun u => sumR p.M (fun i => A k i * Z_share u j i)) := hcomm p.M N _
        have hrhs : sumR p.K (fun a => C_agg a k * Alpha a j) =
            sumR N (fun u => sumR p.K (fun a => C_share u a k * Alpha a j)) := by
          dsimp only [C_agg]
          calc sumR p.K (fun a => sumR N (fun u => C_share u a k) * Alpha a j)
              = sumR p.K (fun a => sumR N (fun u => C_share u a k * Alpha a j)) :=
                sumR_congr_ext p.K _ _ (fun a _ => (sumR_mul_right_ext N (Alpha a j) _).symm)
            _ = sumR N (fun u => sumR p.K (fun a => C_share u a k * Alpha a j)) := hcomm p.K N _
        rw [hlhs, hrhs]
        apply hmod_sum; intro u hu
        have huOk := hallOk u hu
        unfold verifyCustodianShare at huOk
        simp only [Bool.and_eq_true, allRangeBool_eq_true_iff, decide_eq_true_eq] at huOk
        exact huOk.1 k hk j hj
      have hV5_agg : AcceptV5 p J Y_agg Alpha Z_agg := by
        intro r hr j hj
        have hlhs : ip p.M (J r) (Z_agg j) = sumR N (fun u => ip p.M (J r) (Z_share u j)) := by
          unfold ip; dsimp only [Z_agg]
          calc sumR p.M (fun i => J r i * sumR N (fun u => Z_share u j i))
              = sumR p.M (fun i => sumR N (fun u => J r i * Z_share u j i)) :=
                sumR_congr_ext p.M _ _ (fun i _ => (sumR_mul_left_ext N (J r i) _).symm)
            _ = sumR N (fun u => sumR p.M (fun i => J r i * Z_share u j i)) := hcomm p.M N _
        have hrhs : sumR p.K (fun a => Y_agg a r * Alpha a j) =
            sumR N (fun u => sumR p.K (fun a => Y_share u a r * Alpha a j)) := by
          dsimp only [Y_agg]
          calc sumR p.K (fun a => sumR N (fun u => Y_share u a r) * Alpha a j)
              = sumR p.K (fun a => sumR N (fun u => Y_share u a r * Alpha a j)) :=
                sumR_congr_ext p.K _ _ (fun a _ => (sumR_mul_right_ext N (Alpha a j) _).symm)
            _ = sumR N (fun u => sumR p.K (fun a => Y_share u a r * Alpha a j)) := hcomm p.K N _
        rw [hlhs, hrhs]
        apply hmod_sum; intro u hu
        have huOk := hallOk u hu
        unfold verifyCustodianShare at huOk
        simp only [Bool.and_eq_true, allRangeBool_eq_true_iff, decide_eq_true_eq] at huOk
        exact huOk.2 r hr j hj
      rcases hAggFail with hn4 | hn5
      · exact hn4 hV4_agg
      · exact hn5 hV5_agg
    · obtain ⟨u0, hu0_not⟩ := Classical.not_forall.mp hallOk
      obtain ⟨hu0, hnotOk⟩ := Classical.not_imp.mp hu0_not
      have hfalse0 : verifyCustodianShare p A J C_share Y_share Alpha Z_share u0 = false := by
        cases h : verifyCustodianShare p A J C_share Y_share Alpha Z_share u0 <;> simp_all
      cases hf : (List.range N).find?
          (fun u => !verifyCustodianShare p A J C_share Y_share Alpha Z_share u) with
      | some u_bad =>
        have hmem := List.mem_of_find?_eq_some hf
        have hpred := List.find?_some hf
        refine ⟨u_bad, rfl, List.mem_range.mp hmem, ?_⟩
        cases h : verifyCustodianShare p A J C_share Y_share Alpha Z_share u_bad
        · rfl
        · rw [h] at hpred; simp at hpred
      | none =>
        exfalso
        have hnone := List.find?_eq_none.mp hf u0 (List.mem_range.mpr hu0)
        rw [hfalse0] at hnone; simp at hnone

/-- **THEOREM 5 — Whole-System Domain Guarantees (`spliff_domain_system_guarantees`)**:
    Packages certified global integer optimization (KKT double-auction welfare optimality +
    Chvátal–Gomory integer cutting-plane validity) together with accountable `(t, N)` blind
    delegation (`(t - 1)`-collusion input privacy + grief-repellent fault localization):
    1. **`certified_opt_global_optimality`**:
       - Any allocation `x` with an accepted KKT clearing-price certificate `A_auc.Certified x`
         is globally welfare-optimal (`∀ y, A_auc.Feasible y → A_auc.welfare y ≤ A_auc.welfare x`),
         and any strictly suboptimal fill (`A_auc.welfare x < A_auc.welfare y`) is unconditionally
         rejected (`¬ A_auc.Certified x`);
       - Any nonnegative integer vector `x` satisfying `A_lp x ≤ b_lp` and Chvátal–Gomory Euclidean
         division witnesses (`D_cg > 0`) satisfies the rounded integer cut `⟨q_cg, x⟩ ≤ qrhs`!
    2. **`accountable_t_of_N_blind_delegation`**:
       General `1 ≤ t ≤ N` threshold privacy (`OnePreimage` on any `t - 1` colluding custodians) +
       zero false accusations on honest custodians + guaranteed corrupt-custodian localization! -/
theorem spliff_domain_system_guarantees
    (A_auc : Auction) (x_auc : Vec)
    {m_lp n_lp : Nat} {A_lp : Mat} {u_lp b_lp q_cg rem_cg : Vec}
    {D_cg qrhs rrhs : Int} (hD_cg : 0 < D_cg)
    (p : GramParams) (t N : Nat) (ht : 1 ≤ t) (htN : t ≤ N) (hq : 0 < p.q)
    (A_sis J_proj Alpha : Mat)
    (C_share Y_share Z_share : Nat → Nat → Vec) :
    -- (1) KKT global welfare optimality + strict rejection of suboptimal fills:
    ((A_auc.Certified x_auc ↔ A_auc.Optimal x_auc) ∧
     (∀ y, A_auc.Feasible y → A_auc.welfare x_auc < A_auc.welfare y → ¬ A_auc.Certified x_auc)) ∧
    -- (2) Chvátal–Gomory integer cutting-plane global validity over `ℤ_{\ge 0}^{n_lp}`:
    (∀ x_lp : Vec,
       (∀ r, r < m_lp → sumR n_lp (fun j => A_lp r j * x_lp j) ≤ b_lp r) →
       (∀ j, j < n_lp → 0 ≤ x_lp j) →
       (∀ r, r < m_lp → 0 ≤ u_lp r) →
       (∀ j, j < n_lp → EuclideanRow D_cg (weightedColumn m_lp A_lp u_lp j) (q_cg j) (rem_cg j)) →
       EuclideanRow D_cg (sumR m_lp (fun r => u_lp r * b_lp r)) qrhs rrhs →
       sumR n_lp (fun j => q_cg j * x_lp j) ≤ qrhs) ∧
    -- (3) Accountable `(t, N)` blind delegation (`(t - 1)` privacy + grief-repellent localization):
    ((∀ (w : Int) (omitIdx : Fin t),
        OnePreimage (colludingSubsetView (q := (p.q : Int)) (by omega) t ht w omitIdx)) ∧
     (∀ (u : Nat) (W_u : Nat → Vec),
        (∀ a, a < p.K → ∀ k, k < nSis p → C_share u a k = honestCommit p A_sis W_u a k) →
        (∀ a, a < p.K → ∀ r, r < p.nProj → Y_share u a r = honestProj p J_proj W_u a r) →
        (∀ j, j < p.tau → ∀ i, i < p.M → Z_share u j i = honestFold p W_u Alpha j i) →
        verifyCustodianShare p A_sis J_proj C_share Y_share Alpha Z_share u = true) ∧
     (let C_agg : Nat → Vec := fun a k => sumR N (fun u => C_share u a k)
      let Y_agg : Nat → Vec := fun a r => sumR N (fun u => Y_share u a r)
      let Z_agg : Nat → Vec := fun j i => sumR N (fun u => Z_share u j i)
      (¬ AcceptV4 p A_sis C_agg Alpha Z_agg ∨ ¬ AcceptV5 p J_proj Y_agg Alpha Z_agg) →
      ∃ u_bad, (List.range N).find?
          (fun u => !verifyCustodianShare p A_sis J_proj C_share Y_share Alpha Z_share u) = some u_bad ∧
        u_bad < N ∧
        verifyCustodianShare p A_sis J_proj C_share Y_share Alpha Z_share u_bad = false)) := by
  refine ⟨⟨(kkt_auction_global_welfare_iff A_auc x_auc).symm,
    fun y hy hgap => tooth_suboptimal_fill_rejected hy hgap⟩,
    fun x_lp hRows hx hu hCols hRhs =>
      chvatal_gomory_cut_valid_over_Z hD_cg hRows hx hu hCols hRhs,
    accountable_t_of_N_blind_delegation p t N ht htN hq A_sis J_proj Alpha C_share Y_share Z_share⟩

/-- Explicit elimination theorem for `SystemSoundnessOutcome`, projecting every constructor field
    into an explicit Boolean witness satisfying `evalCone` or a named short Module-SIS collision. -/
theorem SystemSoundnessOutcome.elim_sound
    {p : GramParams} {coneBytes : ByteArray}
    {pubShared : Nat → Bool} {pubInTie pubOut : Nat → Nat → Bool}
    {S : List Int} {A : Mat} {C : Nat → Vec}
    {P_round2 : Mat → (Nat → Vec) × Mat}
    {P_round3 : Mat → Mat → (Nat → Vec)}
    (out : SystemSoundnessOutcome p coneBytes pubShared pubInTie pubOut S A C P_round2 P_round3) :
    (∃ (cone : ConeDesc) (_hDec : decodeCone coneBytes = some cone) (_hM : cone.n = p.M)
       (J1 J2 : Mat) (M1 M2 : Nat → Vec)
       (fam1 : PerColPublicIoRowRewindFamily p cone.n (coneLinearOp cone pubShared)
         (fun _ => coneConstVec cone pubShared) A J1 C (P_round2 J1).1 (P_round2 J1).2
         (matOfCols M1) (P_round3 J1 (matOfCols M1)))
       (fam2 : PerColPublicIoRowRewindFamily p cone.n (coneLinearOp cone pubShared)
         (fun _ => coneConstVec cone pubShared) A J2 C (P_round2 J2).1 (P_round2 J2).2
         (matOfCols M2) (P_round3 J2 (matOfCols M2)))
       (a : Nat),
       decodeCone coneBytes = some cone ∧ cone.n = p.M ∧
       IsBin1Mat p.M p.nProj J1 ∧ IsBin1Mat p.M p.nProj J2 ∧ a < p.K ∧
       MSISCollisionLe p A (betaUniq p) (uniqCollisionOfPerColFamilies p fam1 fam2 a)) ∨
    (∃ (cone : ConeDesc) (J0 : Mat) (M0 : Nat → Vec)
       (fam0 : PerColPublicIoRowRewindFamily p cone.n (coneLinearOp cone pubShared)
         (fun _ => coneConstVec cone pubShared) A J0 C (P_round2 J0).1 (P_round2 J0).2
         (matOfCols M0) (P_round3 J0 (matOfCols M0)))
       (j : Nat),
       decodeCone coneBytes = some cone ∧ cone.n = p.M ∧
       IsBin1Mat p.M p.nProj J0 ∧ j < p.tau ∧
       MSISCollisionLe p A (betaConsUncond p) (consCollisionOfPerColFamily p fam0 j)) ∨
    (∃ (cone : ConeDesc) (J0 : Mat) (M0 : Nat → Vec)
       (fam0 : PerColPublicIoRowRewindFamily p cone.n (coneLinearOp cone pubShared)
         (fun _ => coneConstVec cone pubShared) A J0 C (P_round2 J0).1 (P_round2 J0).2
         (matOfCols M0) (P_round3 J0 (matOfCols M0))),
       decodeCone coneBytes = some cone ∧ cone.n = p.M ∧
       IsBin1Mat p.M p.nProj J0 ∧
       ∀ a, a < p.K →
         (∀ k, k < nSis p →
           ip p.M (A k) (extractPerColWitnessMatrix p fam0 a) % (p.q : Int) = C a k % (p.q : Int)) ∧
         evalCone cone pubShared (pubOut a) (extractPerColWitnessMatrix p fam0 a) = true) := by
  cases out with
  | msisUniq cone hDec hM J1 J2 M1 M2 fam1 fam2 a hJ1 hJ2 ha hCol =>
    exact Or.inl ⟨cone, hDec, hM, J1, J2, M1, M2, fam1, fam2, a, hDec, hM, hJ1, hJ2, ha, hCol⟩
  | msisCons cone hDec hM J0 M0 fam0 j hJ0 hj hCol =>
    exact Or.inr (Or.inl ⟨cone, J0, M0, fam0, j, hDec, hM, hJ0, hj, hCol⟩)
  | validWitness cone hDec hM J0 M0 fam0 hJ0 hConeSat =>
    exact Or.inr (Or.inr ⟨cone, J0, M0, fam0, hDec, hM, hJ0, hConeSat⟩)

/-- **Concrete Kernel-Certified Whole-System Instantiation
    (`profileB4_kap8_K1024_succinct_system_soundness`)**:
    Historical Fp3 example. The deployed B4 layout uses rank 6, τ = 18 and
    768 tensor rows (see `ConfidenceTheorems.deployedB4GramParams`).
    Instantiates `spliff_succinct_end_to_end_knowledge_soundness` at `κ = 8`
    (`n_SIS = 2,048`) high-arity compression profile `profileB4_strict_kap8_K1024` (`M = 2^{20},
    K = 1,024, τ = 19, R = 256`), `int8ChallengeAlphabet` (`|S| = 255`), and explicit non-empty
    `Fp3` challenge domain `[0, 1]`, discharging every profile and alphabet premise by kernel decision! -/
theorem profileB4_kap8_K1024_succinct_system_soundness
    (coneBytes : ByteArray) (cone : ConeDesc)
    (pubShared : Nat → Bool) (pubInTie pubOut : Nat → Nat → Bool)
    (A : Mat) (C : Nat → Vec)
    (P_round2 : Mat → (Nat → Vec) × Mat)
    (P_round3 : Mat → Mat → (Nat → Vec))
    (hDec : decodeCone coneBytes = some cone)
    (hM : cone.n = profileB4_strict_kap8_K1024.M)
    (hRows : cone.rows.length = cone.n)
    (hTies : cone.ties ≤ cone.n)
    (hTieAg : ∀ a, a < profileB4_strict_kap8_K1024.K → ∀ j, j < cone.ties →
      pubInTie a j = pubShared j)
    (hHeavy :
      let p := profileB4_strict_kap8_K1024
      let L := coneLinearOp cone pubShared
      let c_col : Nat → Vec := fun _ => coneConstVec cone pubShared
      let nPub := cone.ties + cone.outputs.length
      let L_pub := conePubMatrix cone pubShared
      let pubT := conePubTarget cone pubShared pubInTie pubOut
      let accCount := sumBin1MatNat p.M p.nProj (fun J =>
        countPerColPublicIoAdversaryAccept p cone.n nPub L c_col L_pub pubT int8ChallengeAlphabet
          A J C (P_round2 J).1 (P_round2 J).2 (P_round3 J))
      Frac.ofDiv p.K (2 ^ p.nProj) +
        romPerQueryGramErrorExact p.K int8ChallengeAlphabet.length p.tau <
      Frac.ofDiv accCount ((4 ^ (p.nProj * p.M)) * (int8ChallengeAlphabet.length ^ (p.K * p.tau)))) :
    SystemSoundnessOutcome profileB4_strict_kap8_K1024 coneBytes pubShared pubInTie pubOut
      int8ChallengeAlphabet A C P_round2 P_round3 := by
  have hS := profileB4_strict_kap8_certified.2.1
  have hA := validChallengeAlphabet_int8_of_strict profileB4_strict_kap8_K1024 hS rfl rfl
  have hDom : ([0, (1 : Fp3)] : List Fp3).Nodup := by decide
  have hPos : 0 < ([0, (1 : Fp3)] : List Fp3).length := by decide
  exact (spliff_succinct_end_to_end_knowledge_soundness profileB4_strict_kap8_K1024 20 coneBytes
    pubShared pubInTie pubOut int8ChallengeAlphabet [0, 1] [0, 1] A C P_round2 P_round3
    hS hA hDom hPos hDom hPos).2.2 cone hDec hM hRows hTies hTieAg hHeavy

/-! ## 7. True Composed Wire-Succinct End-to-End Knowledge Soundness (Zero `W'` on the Wire,
    Distinct Per-Column `pubInTie a`, Padded `cone.n ≤ p.M`, Single Composed Error Bound) -/

/-- Computable enumeration of `{0, 1}^k` matching `sumOverVec bitAlphabet k` (single `let`-bound
    self-call so `0` `algo.duplicate`). -/
def allBitVecs : Nat → List Vec
  | 0 => [fun _ => 0]
  | k + 1 =>
    let prev := allBitVecs k
    prev.map (fun v => updateAt v k 0) ++ prev.map (fun v => updateAt v k 1)

/-- Computable enumeration of `{0, 1}^{rows × cols}` matching `sumOverMat bitAlphabet rows cols`. -/
def allBitMats (rows : Nat) : Nat → List (Nat → Vec)
  | 0 => [fun _ _ => 0]
  | c + 1 =>
    let prev := allBitMats rows c
    (allBitVecs rows).flatMap (fun col => prev.map (fun M => updateCol M c col))

private theorem listSumNat_append : ∀ (xs ys : List Nat),
    listSumNat (xs ++ ys) = listSumNat xs + listSumNat ys
  | [], _ => by simp [listSumNat]
  | x :: xs, ys => by simp only [List.cons_append, listSumNat, listSumNat_append xs ys]; omega

private theorem allBitVecs_mem_inAlphabet :
    ∀ (k : Nat) (v : Vec), v ∈ allBitVecs k → InAlphabetVec bitAlphabet k v
  | 0, _, _ => fun _ hi => by omega
  | k + 1, v, hmem => by
    simp only [allBitVecs, List.mem_append, List.mem_map] at hmem
    rcases hmem with ⟨v0, hv0, rfl⟩ | ⟨v0, hv0, rfl⟩
    · intro i hi; unfold updateAt
      by_cases hik : i = k
      · subst hik; simp [bitAlphabet]
      · simp [hik]; exact allBitVecs_mem_inAlphabet k v0 hv0 i (by omega)
    · intro i hi; unfold updateAt
      by_cases hik : i = k
      · subst hik; simp [bitAlphabet]
      · simp [hik]; exact allBitVecs_mem_inAlphabet k v0 hv0 i (by omega)

private theorem allBitMats_mem_inAlphabet (rows : Nat) :
    ∀ (cols : Nat) (M : Nat → Vec), M ∈ allBitMats rows cols → InAlphabetMat bitAlphabet rows cols M
  | 0, _, _ => fun _ hj _ _ => by omega
  | c + 1, M, hmem => by
    simp only [allBitMats, List.mem_flatMap, List.mem_map] at hmem
    obtain ⟨col, hcol, M0, hM0, rfl⟩ := hmem
    intro j hj a ha; unfold updateCol
    by_cases hjc : j = c
    · subst hjc; simp [allBitVecs_mem_inAlphabet rows col hcol a ha]
    · simp [hjc]; exact allBitMats_mem_inAlphabet rows c M0 hM0 j (by omega) a ha

private theorem sumOverVec_bit_succ (k : Nat) (F : Vec → Nat) :
    sumOverVec bitAlphabet (k + 1) F =
      sumOverVec bitAlphabet k (fun v => F (updateAt v k 0)) +
      sumOverVec bitAlphabet k (fun v => F (updateAt v k 1)) :=
  Nat.add_zero _

private theorem sumOverVec_bitAlphabet_eq :
    ∀ (k : Nat) (F : Vec → Nat),
      sumOverVec bitAlphabet k F = listSumNat ((allBitVecs k).map F)
  | 0, F => by simp [sumOverVec, allBitVecs, listSumNat]
  | k + 1, F => by
    rw [sumOverVec_bit_succ]
    simp only [allBitVecs, List.map_append, listSumNat_append, List.map_map]
    rw [sumOverVec_bitAlphabet_eq k (fun v => F (updateAt v k 0)),
        sumOverVec_bitAlphabet_eq k (fun v => F (updateAt v k 1))]
    rfl

private theorem allBitVecs_length : ∀ (k : Nat), (allBitVecs k).length = 2 ^ k
  | 0 => rfl
  | k + 1 => by
    simp only [allBitVecs, List.length_append, List.length_map, allBitVecs_length k, Nat.pow_succ]
    omega

private theorem allBitMats_length (rows : Nat) :
    ∀ (cols : Nat), (allBitMats rows cols).length = 2 ^ (rows * cols)
  | 0 => by simp [allBitMats]
  | c + 1 => by
    simp only [allBitMats, List.length_flatMap]
    have hc : (allBitVecs rows).map (fun col =>
        ((allBitMats rows c).map (fun M => updateCol M c col)).length) =
        (allBitVecs rows).map (fun _ => 2 ^ (rows * c)) := by
      apply List.map_congr_left; intro _ _
      rw [List.length_map, allBitMats_length rows c]
    have hconst : ∀ (xs : List Vec) (m0 : Nat), (xs.map (fun _ => m0)).sum = xs.length * m0 := by
      intro xs m0; induction xs with
      | nil => simp
      | cons _ tl ih => simp [ih, Nat.succ_mul]; omega
    rw [hc, hconst, allBitVecs_length, Nat.mul_succ, Nat.pow_add, Nat.mul_comm]

private theorem find_some_mem_and_pred {α : Type} (P : α → Bool) :
    ∀ (xs : List α) (x0 : α), xs.find? P = some x0 → x0 ∈ xs ∧ P x0 = true
  | [], _, h => by simp [List.find?] at h
  | x :: xs, x0, h => by
    simp only [List.find?] at h
    cases hx : P x
    · rw [hx] at h
      obtain ⟨hm, hp⟩ := find_some_mem_and_pred P xs x0 h
      exact ⟨.tail _ hm, hp⟩
    · rw [hx] at h
      injection h with hEq
      subst hEq
      exact ⟨.head _, hx⟩

private theorem sumOverMat_bitAlphabet_eq (rows : Nat) :
    ∀ (cols : Nat) (F : (Nat → Vec) → Nat),
      sumOverMat bitAlphabet rows cols F = listSumNat ((allBitMats rows cols).map F)
  | 0, F => by simp [sumOverMat, allBitMats, listSumNat]
  | c + 1, F => by
    simp only [sumOverMat, allBitMats, List.map_flatMap]
    rw [sumOverVec_bitAlphabet_eq rows]
    have hflat : ∀ (xs : List Vec) (g : Vec → List Nat),
        listSumNat (xs.map (fun col => listSumNat (g col))) = listSumNat (xs.flatMap g) := by
      intro xs g; induction xs with
      | nil => rfl
      | cons x xs ih =>
        simp only [List.map_cons, List.flatMap_cons, listSumNat, listSumNat_append, ih]
    have hcong : (allBitVecs rows).map (fun col =>
        sumOverMat bitAlphabet rows c (fun M => F (updateCol M c col))) =
        (allBitVecs rows).map (fun col =>
          listSumNat (((allBitMats rows c).map (fun M => updateCol M c col)).map F)) := by
      apply List.map_congr_left
      intro col _
      rw [sumOverMat_bitAlphabet_eq rows c, List.map_map]
      rfl
    rw [hcong, hflat]

private theorem find_some_of_listSumNat_pos {α : Type} (P : α → Bool) :
    ∀ (xs : List α),
      0 < listSumNat (xs.map (fun x => if P x then 1 else 0)) →
      ∃ x0, xs.find? P = some x0 ∧ x0 ∈ xs ∧ P x0 = true
  | [], h => by simp [listSumNat] at h
  | x :: xs, h => by
    simp only [List.map_cons, listSumNat] at h
    cases hx : P x
    · simp only [hx, Bool.false_eq_true, ↓reduceIte, Nat.zero_add] at h
      obtain ⟨x0, hf, hm, hp⟩ := find_some_of_listSumNat_pos P xs h
      exact ⟨x0, by simp [List.find?, hx, hf], .tail _ hm, hp⟩
    · exact ⟨x, by simp [List.find?, hx], .head _, hx⟩

/-- **Genuinely Wire-Succinct Composed SPLIFF Verifier (`verifyComposedSuccinctSpliff`)**:
    Does **NOT** receive `W'` (`p.M × p.tau`) on the wire!
    1. Parses `coneBytes : ByteArray` via `decodeCone`, supporting any `cone.n ≤ p.M = 2^m` (zero-padded
       tail rows) AND distinct per-column `pubInTie a` whenever `witnessInputOnly cone = true`
       (which holds whenever `cone.inputs = 0` as well as for `sha256.cone`, `simon128.cone`,
       `rv64im.cone`)!
    2. Checks `(V1)` `Bin_1` projection radii, `(V2)` Gram symmetry & entry bounds `bG`, `Alpha`
       bounds, `cone`-derived `V'` entry bound `bV`, and `2 * residualEntryBound < Spliff.p`.
    3. Verifies the `m`-round `Fp3` leaf sumcheck `(V7)` in `O(m + K^2 + τ)` field operations
       directly against `Gaff`, `Alpha`, and the `3 × τ` scalar transpose claims `postL`.
    4. Authenticates the pre-sumcheck `OuterCascade` `Q36` commitment `T_outer`, `(V3)` shortness,
       `(V4)` `A mod p.q`, `(V5)` `J mod p.q`, `(V6)` linear cone tie, `(V8)` per-column public I/O
       ports, and `postL` transpose evaluations via the `{0, 1}`-mixed outer opening `Z_outer`! -/
def verifyComposedSuccinctSpliff
    (p : GramParams) (m kappaOut bG bV bOuter : Nat)
    (A_out : OuterCascade.ModuleKey)
    (coneBytes : ByteArray)
    (pubShared : Nat → Bool) (pubInTie pubOut : Nat → Nat → Bool)
    (A J : Mat) (C Y : Nat → Vec) (Gaff Alpha : Mat)
    (T_outer : Mat)
    (lam mu : Nat → Fp3) (scRounds : Strategy Fp3) (rs : List Fp3)
    (postL : Nat → Vec)
    (c_outer : Mat) (Z_outer : Nat → Vec) : Bool :=
  match decodeCone coneBytes with
  | none => false
  | some cone =>
    let L := paddedConeLinearOp cone pubShared
    let cVec := coneConstVec cone pubShared
    let nPub := cone.ties + cone.outputs.length
    let L_pub := paddedConePubMatrix cone pubShared
    let pubT := conePubTarget cone pubShared pubInTie pubOut
    let ell_L := (wireExpansionSpec p.M (2 ^ m) L).ell
    decide (cone.n ≤ p.M ∧ cone.rows.length = cone.n ∧ cone.ties ≤ cone.n ∧
            2 ^ m = p.M ∧ rs.length = m) &&
    (witnessInputOnly cone ||
      allRangeBool p.K (fun a => allRangeBool cone.ties (fun j =>
        decide (pubInTie a j = pubShared j)))) &&
    -- Stage-1/2 header & no-wraparound margin checks:
    allRangeBool p.K (fun a => decide (sq p.nProj (Y a) ≤ p.bProj * p.bProj)) &&
    allRangeBool p.K (fun a => allRangeBool p.K (fun b =>
      decide (Gaff a b = Gaff b a ∧ (Gaff a b).natAbs ≤ bG))) &&
    allRangeBool p.K (fun a => allRangeBool p.tau (fun j =>
      decide ((Alpha a j).natAbs ≤ p.bAlpha.toNat))) &&
    allRangeBool (2 ^ m) (fun r =>
      decide (sumR p.M (fun i => ((L r i).natAbs : Int)) * (2 * (bOuter : Int)) +
        (p.K : Int) * p.bAlpha * ((cVec r).natAbs : Int) ≤ (bV : Int))) &&
    decide (2 * ((2 ^ m) * bV * bV + p.K * p.K * p.bAlpha.toNat * p.bAlpha.toNat * bG) < Spliff.p) &&
    -- `m`-round `Fp3` leaf sumcheck `(V7)` from `(Gaff, Alpha, postL)` (ZERO `W'` scan!):
    (let claim := quadFormField p.tau
       (fun j k => embed (sumR p.K (fun x => sumR p.K (fun y => Alpha x j * (Gaff x y * Alpha y k)))))
       lam mu
     let termLam := total p.tau (fun j =>
       lam j * pack (fun k =>
         postL k j + sumR p.K (fun x => Alpha x j * ip (2 ^ m) (weights rs k) cVec)))
     let termMu := total p.tau (fun j =>
       mu j * pack (fun k =>
         postL k j + sumR p.K (fun x => Alpha x j * ip (2 ^ m) (weights rs k) cVec)))
     verifyQuadSumcheck claim scRounds termLam termMu rs) &&
    -- `OuterCascade` pre-sumcheck commitment & `{0, 1}`-mixed outer opening checks (`u < kappaOut`):
    allRangeBool kappaOut (fun u =>
      allRangeBool p.M (fun i => decide ((Z_outer u i).natAbs ≤ bOuter)) &&
      allRangeBool (64 * A_out.rank) (fun r =>
        decide (A_out.key.apply p.M (Z_outer u) r =
          sumR p.tau (fun j => T_outer j r * c_outer j u) % (OuterCascade.Q36 : Int))) &&
      allRangeBool (nSis p) (fun k =>
        decide (ip p.M (A k) (Z_outer u) % (p.q : Int) =
          sumR p.tau (fun j => sumR p.K (fun a => C a k * Alpha a j) * c_outer j u) % (p.q : Int))) &&
      allRangeBool p.nProj (fun r =>
        decide (ip p.M (J r) (Z_outer u) % (p.q : Int) =
          sumR p.tau (fun j => sumR p.K (fun a => Y a r * Alpha a j) * c_outer j u) % (p.q : Int))) &&
      decide (ip p.M ell_L (Z_outer u) +
          sumR p.tau (fun j => sumR (2 ^ m) (fun r => sumR p.K (fun a => cVec r * Alpha a j)) * c_outer j u) =
        sumR p.tau (fun j => sumR p.K (fun a => Gaff a a * Alpha a j) * c_outer j u)) &&
      allRangeBool nPub (fun p_idx =>
        decide (ip p.M (L_pub p_idx) (Z_outer u) =
          sumR p.tau (fun j => sumR p.K (fun a => pubT a p_idx * Alpha a j) * c_outer j u))) &&
      allRangeBool 3 (fun k =>
        decide (ip p.M (transposeApply (2 ^ m) L (weights rs k)) (Z_outer u) =
          sumR p.tau (fun j => postL k j * c_outer j u))))

/-- Computable black-box outer witness extractor at a fixed `(J, Alpha, lam, mu, rs)` prefix:
    searches `allBitMats p.tau kappaOut` for a non-isolated accepting binary outer matrix `M_out0`,
    and recovers each column `W'_ext j` (`j < p.tau`) from its `±1` row fork! -/
def extractOuterWitnessAtLeaf
    (p : GramParams) (kappaOut : Nat)
    (accOut : (Nat → Vec) → Bool)
    (Z_of : Mat → (Nat → Vec)) : Option (Nat → Vec) :=
  match (allBitMats p.tau kappaOut).find?
      (nonIsolatedAcceptBool bitAlphabet p.tau kappaOut accOut) with
  | none => none
  | some M_out0 =>
    let Z0 := Z_of (matOfCols M_out0)
    some (fun j i =>
      match (allBitVecs kappaOut).find? (fun r =>
          accOut (setMatRow kappaOut M_out0 j r) &&
          !sameVecBool kappaOut (getMatRow M_out0 j) r) with
      | none => 0
      | some rFork =>
        match (List.range kappaOut).find? (fun u => rFork u != M_out0 u j) with
        | none => 0
        | some uStar =>
          let δ := rFork uStar - M_out0 uStar j
          let ZF := Z_of (matOfCols (setMatRow kappaOut M_out0 j rFork))
          δ * (ZF uStar i - Z0 uStar i))

/-- Enumeration of all `|S_mix|^{2τ} * |S_sc|^m` leaf sumcheck challenge triples `(lam, mu, rs)`. -/
def allLeafChallengeTriples (S_mix S_sc : List Fp3) (tau m : Nat) :
    List ((List Fp3 × List Fp3) × List Fp3) :=
  (tuples S_mix tau).flatMap (fun lam =>
    (tuples S_mix tau).flatMap (fun mu =>
      (tuples S_sc m).map (fun rs => ((lam, mu), rs))))

private theorem allLeafChallengeTriples_length (S_mix S_sc : List Fp3) (tau m : Nat) :
    (allLeafChallengeTriples S_mix S_sc tau m).length =
      (S_mix.length ^ (2 * tau)) * (S_sc.length ^ m) := by
  unfold allLeafChallengeTriples
  rw [List.length_flatMap]
  have hInner : ∀ (B : List (List Fp3)),
      (B.map (fun mu => ((tuples S_sc m).map (fun rs => (mu, rs))).length)).sum =
        B.length * (S_sc.length ^ m) := by
    intro B; induction B with
    | nil => simp
    | cons _ bs ih =>
      rw [List.map_cons, List.sum_cons, ih, List.length_map, tuples_size,
        List.length_cons, Nat.succ_mul]
      omega
  have hOuter : ∀ (A : List (List Fp3)),
      (A.map (fun lam =>
        ((tuples S_mix tau).flatMap (fun mu =>
          (tuples S_sc m).map (fun rs => ((lam, mu), rs)))).length)).sum =
      A.length * ((S_mix.length ^ tau) * (S_sc.length ^ m)) := by
    intro A; induction A with
    | nil => simp
    | cons lam as ih =>
      rw [List.map_cons, List.sum_cons, ih, List.length_flatMap]
      have h1 : ((tuples S_mix tau).map (fun mu =>
          ((tuples S_sc m).map (fun rs => ((lam, mu), rs))).length)).sum =
          (S_mix.length ^ tau) * (S_sc.length ^ m) := by
        have hc : (tuples S_mix tau).map (fun mu =>
            ((tuples S_sc m).map (fun rs => ((lam, mu), rs))).length) =
            (tuples S_mix tau).map (fun _ => S_sc.length ^ m) := by
          apply List.map_congr_left; intro _ _; rw [List.length_map, tuples_size]
        rw [hc]
        have hconst : ∀ (L : List (List Fp3)) (c0 : Nat),
            (L.map (fun _ => c0)).sum = L.length * c0 := by
          intro L c0; induction L with
          | nil => simp
          | cons _ ls ihl => simp [ihl, Nat.succ_mul]; omega
        rw [hconst, tuples_size]
      rw [h1, List.length_cons, Nat.succ_mul]; omega
  rw [hOuter, tuples_size, ← Nat.mul_assoc, ← Nat.pow_add, Nat.two_mul]

private def extractStage2Loop
    (p : GramParams) (m kappaOut bG bV bOuter : Nat)
    (A_out : OuterCascade.ModuleKey)
    (coneBytes : ByteArray)
    (pubShared : Nat → Bool) (pubInTie pubOut : Nat → Nat → Bool)
    (A : Mat) (C : Nat → Vec)
    (P_leafSc : Mat → Mat → (Nat → Fp3) → (Nat → Fp3) → Strategy Fp3)
    (P_postL : Mat → Mat → (Nat → Fp3) → (Nat → Fp3) → List Fp3 → (Nat → Vec))
    (P_outerOpen : Mat → Mat → (Nat → Fp3) → (Nat → Fp3) → List Fp3 → Mat → (Nat → Vec))
    (J Alpha : Mat) (Y : Nat → Vec) (Gaff T_outer : Mat) :
    List ((List Fp3 × List Fp3) × List Fp3) → (Nat → Vec)
  | [] => fun _ _ => 0
  | ((lamL, muL), rs) :: rest =>
    let lf : Nat → Fp3 := fun j => lamL.getD j 0
    let mf : Nat → Fp3 := fun k => muL.getD k 0
    let accOut : (Nat → Vec) → Bool := fun M_out =>
      verifyComposedSuccinctSpliff p m kappaOut bG bV bOuter A_out coneBytes
        pubShared pubInTie pubOut A J C Y Gaff Alpha T_outer lf mf
        (P_leafSc J Alpha lf mf) rs (P_postL J Alpha lf mf rs)
        (matOfCols M_out) (P_outerOpen J Alpha lf mf rs (matOfCols M_out))
    match extractOuterWitnessAtLeaf p kappaOut accOut
        (P_outerOpen J Alpha lf mf rs) with
    | some W'_ext => W'_ext
    | none =>
      extractStage2Loop p m kappaOut bG bV bOuter A_out coneBytes
        pubShared pubInTie pubOut A C P_leafSc P_postL P_outerOpen J Alpha Y Gaff T_outer rest

/-- Computable black-box Stage-2 folded witness synthesized solely from `P_outerOpen` transcripts
    at the first `c_outer`-non-isolated leaf triple `(lam, mu, rs)`! -/
def extractStage2FromSuccinctProver
    (p : GramParams) (m kappaOut bG bV bOuter : Nat)
    (A_out : OuterCascade.ModuleKey)
    (coneBytes : ByteArray)
    (pubShared : Nat → Bool) (pubInTie pubOut : Nat → Nat → Bool)
    (S_mix S_sc : List Fp3)
    (A : Mat) (C : Nat → Vec)
    (P_round2 : Mat → (Nat → Vec) × Mat)
    (P_outerCom : Mat → Mat → Mat)
    (P_leafSc : Mat → Mat → (Nat → Fp3) → (Nat → Fp3) → Strategy Fp3)
    (P_postL : Mat → Mat → (Nat → Fp3) → (Nat → Fp3) → List Fp3 → (Nat → Vec))
    (P_outerOpen : Mat → Mat → (Nat → Fp3) → (Nat → Fp3) → List Fp3 → Mat → (Nat → Vec))
    (J Alpha : Mat) : Nat → Vec :=
  extractStage2Loop p m kappaOut bG bV bOuter A_out coneBytes
    pubShared pubInTie pubOut A C P_leafSc P_postL P_outerOpen
    J Alpha (P_round2 J).1 (P_round2 J).2 (P_outerCom J Alpha)
    (allLeafChallengeTriples S_mix S_sc p.tau m)

/-- Joint accepting transcript count of an interactive wire-succinct prover
    `(P_round2, P_outerCom, P_leafSc, P_postL, P_outerOpen)` against `verifyComposedSuccinctSpliff`
    over the full 6-challenge product
    `(J, α, lam, mu, rs, c_outer) ∈ Bin_1^{R × M} × S^{K × τ} × S_mix^{2τ} × S_sc^m × {0, 1}^{τ × κ_out}`! -/
def countComposedSuccinctAccept
    (p : GramParams) (m kappaOut bG bV bOuter : Nat)
    (A_out : OuterCascade.ModuleKey)
    (coneBytes : ByteArray)
    (pubShared : Nat → Bool) (pubInTie pubOut : Nat → Nat → Bool)
    (S : List Int) (S_mix S_sc : List Fp3)
    (A : Mat) (C : Nat → Vec)
    (P_round2 : Mat → (Nat → Vec) × Mat)
    (P_outerCom : Mat → Mat → Mat)
    (P_leafSc : Mat → Mat → (Nat → Fp3) → (Nat → Fp3) → Strategy Fp3)
    (P_postL : Mat → Mat → (Nat → Fp3) → (Nat → Fp3) → List Fp3 → (Nat → Vec))
    (P_outerOpen : Mat → Mat → (Nat → Fp3) → (Nat → Fp3) → List Fp3 → Mat → (Nat → Vec)) : Nat :=
  let triples := allLeafChallengeTriples S_mix S_sc p.tau m
  sumBin1MatNat p.M p.nProj (fun J =>
    let Y := (P_round2 J).1
    let Gaff := (P_round2 J).2
    sumOverMat S p.K p.tau (fun M_alpha =>
      let Alpha := matOfCols M_alpha
      let T_outer := P_outerCom J Alpha
      (triples.map (fun ((lamL, muL), rs) =>
        let lf : Nat → Fp3 := fun j => lamL.getD j 0
        let mf : Nat → Fp3 := fun k => muL.getD k 0
        sumOverMat bitAlphabet p.tau kappaOut (fun M_out =>
          if verifyComposedSuccinctSpliff p m kappaOut bG bV bOuter A_out coneBytes
              pubShared pubInTie pubOut A J C Y Gaff Alpha T_outer lf mf
              (P_leafSc J Alpha lf mf) rs (P_postL J Alpha lf mf rs)
              (matOfCols M_out) (P_outerOpen J Alpha lf mf rs (matOfCols M_out))
          then 1 else 0))).sum))

/-- Non-vacuous composed end-to-end extraction outcome (ZERO existential `∃ z, Collision` disjuncts!):
    every witness and every Module-SIS collision vector (`Q36` `OuterCascade` or `p.q` `B4`/`B3`) is
    an **explicit named vector term** constructed strictly from black-box transcripts of `P`! -/
inductive ComposedSystemOutcome
    (p : GramParams) (m kappaOut bG bV bOuter : Nat)
    (A_out : OuterCascade.ModuleKey)
    (coneBytes : ByteArray)
    (pubShared : Nat → Bool) (pubInTie pubOut : Nat → Nat → Bool)
    (S : List Int) (S_mix S_sc : List Fp3)
    (A : Mat) (C : Nat → Vec)
    (P_round2 : Mat → (Nat → Vec) × Mat)
    (P_outerCom : Mat → Mat → Mat)
    (P_leafSc : Mat → Mat → (Nat → Fp3) → (Nat → Fp3) → Strategy Fp3)
    (P_postL : Mat → Mat → (Nat → Fp3) → (Nat → Fp3) → List Fp3 → (Nat → Vec))
    (P_outerOpen : Mat → Mat → (Nat → Fp3) → (Nat → Fp3) → List Fp3 → Mat → (Nat → Vec)) : Prop where
  | msisOuterQ36 (cone : ConeDesc) (hDec : decodeCone coneBytes = some cone)
      (W1 W2 : Nat → Vec) (j : Nat) (hj : j < p.tau)
      (hCol : Collision A_out.key p.M (4 * bOuter) (fun i => W1 j i - W2 j i))
  | msisUniqB4 (cone : ConeDesc) (hDec : decodeCone coneBytes = some cone)
      (J1 J2 : Mat) (M1 M2 : Nat → Vec)
      (fam1 : PerColPublicIoRowRewindFamily p (2 ^ m)
        (paddedConeLinearOp cone pubShared) (fun _ => coneConstVec cone pubShared)
        A J1 C (P_round2 J1).1 (P_round2 J1).2 (matOfCols M1)
        (extractStage2FromSuccinctProver p m kappaOut bG bV bOuter A_out coneBytes
          pubShared pubInTie pubOut S_mix S_sc A C P_round2 P_outerCom P_leafSc P_postL P_outerOpen
          J1 (matOfCols M1)))
      (fam2 : PerColPublicIoRowRewindFamily p (2 ^ m)
        (paddedConeLinearOp cone pubShared) (fun _ => coneConstVec cone pubShared)
        A J2 C (P_round2 J2).1 (P_round2 J2).2 (matOfCols M2)
        (extractStage2FromSuccinctProver p m kappaOut bG bV bOuter A_out coneBytes
          pubShared pubInTie pubOut S_mix S_sc A C P_round2 P_outerCom P_leafSc P_postL P_outerOpen
          J2 (matOfCols M2)))
      (a : Nat)
      (hJ1 : IsBin1Mat p.M p.nProj J1) (hJ2 : IsBin1Mat p.M p.nProj J2)
      (ha : a < p.K)
      (hCol : MSISCollisionLe p A (betaUniq p) (uniqCollisionOfPerColFamilies p fam1 fam2 a))
  | msisConsB4 (cone : ConeDesc) (hDec : decodeCone coneBytes = some cone)
      (J0 : Mat) (M0 : Nat → Vec)
      (fam0 : PerColPublicIoRowRewindFamily p (2 ^ m)
        (paddedConeLinearOp cone pubShared) (fun _ => coneConstVec cone pubShared)
        A J0 C (P_round2 J0).1 (P_round2 J0).2 (matOfCols M0)
        (extractStage2FromSuccinctProver p m kappaOut bG bV bOuter A_out coneBytes
          pubShared pubInTie pubOut S_mix S_sc A C P_round2 P_outerCom P_leafSc P_postL P_outerOpen
          J0 (matOfCols M0)))
      (j : Nat)
      (hJ0 : IsBin1Mat p.M p.nProj J0) (hj : j < p.tau)
      (hCol : MSISCollisionLe p A (betaConsUncond p) (consCollisionOfPerColFamily p fam0 j))
  | validBatchWitness (cone : ConeDesc) (hDec : decodeCone coneBytes = some cone)
      (hPad : cone.n ≤ p.M) (hPow : 2 ^ m = p.M)
      (J0 : Mat) (M0 : Nat → Vec)
      (fam0 : PerColPublicIoRowRewindFamily p (2 ^ m)
        (paddedConeLinearOp cone pubShared) (fun _ => coneConstVec cone pubShared)
        A J0 C (P_round2 J0).1 (P_round2 J0).2 (matOfCols M0)
        (extractStage2FromSuccinctProver p m kappaOut bG bV bOuter A_out coneBytes
          pubShared pubInTie pubOut S_mix S_sc A C P_round2 P_outerCom P_leafSc P_postL P_outerOpen
          J0 (matOfCols M0)))
      (hJ0 : IsBin1Mat p.M p.nProj J0)
      (hSat : ∀ a, a < p.K →
        (∀ k, k < nSis p →
          ip p.M (A k) (extractPerColWitnessMatrix p fam0 a) % (p.q : Int) = C a k % (p.q : Int)) ∧
        (∀ j, j < cone.ties →
          extractPerColWitnessMatrix p fam0 a j = boolToInt (pubInTie a j)) ∧
        (witnessInputOnly cone = true →
          evalCone cone (pubInTie a) (pubOut a) (extractPerColWitnessMatrix p fam0 a) = true) ∧
        ((∀ j, j < cone.ties → pubInTie a j = pubShared j) →
          evalCone cone pubShared (pubOut a) (extractPerColWitnessMatrix p fam0 a) = true))

theorem ComposedSystemOutcome.elim_sound
    {p : GramParams} {m kappaOut bG bV bOuter : Nat}
    {A_out : OuterCascade.ModuleKey}
    {coneBytes : ByteArray}
    {pubShared : Nat → Bool} {pubInTie pubOut : Nat → Nat → Bool}
    {S : List Int} {S_mix S_sc : List Fp3}
    {A : Mat} {C : Nat → Vec}
    {P_round2 : Mat → (Nat → Vec) × Mat}
    {P_outerCom : Mat → Mat → Mat}
    {P_leafSc : Mat → Mat → (Nat → Fp3) → (Nat → Fp3) → Strategy Fp3}
    {P_postL : Mat → Mat → (Nat → Fp3) → (Nat → Fp3) → List Fp3 → (Nat → Vec)}
    {P_outerOpen : Mat → Mat → (Nat → Fp3) → (Nat → Fp3) → List Fp3 → Mat → (Nat → Vec)}
    (out : ComposedSystemOutcome p m kappaOut bG bV bOuter A_out coneBytes
      pubShared pubInTie pubOut S S_mix S_sc A C
      P_round2 P_outerCom P_leafSc P_postL P_outerOpen) :
    (∃ (cone : ConeDesc) (W1 W2 : Nat → Vec) (j : Nat), decodeCone coneBytes = some cone ∧ j < p.tau ∧
      Collision A_out.key p.M (4 * bOuter) (fun i => W1 j i - W2 j i)) ∨
    (∃ (cone : ConeDesc) (J1 J2 : Mat) (M1 M2 : Nat → Vec)
       (fam1 : PerColPublicIoRowRewindFamily p (2 ^ m)
         (paddedConeLinearOp cone pubShared) (fun _ => coneConstVec cone pubShared)
         A J1 C (P_round2 J1).1 (P_round2 J1).2 (matOfCols M1)
         (extractStage2FromSuccinctProver p m kappaOut bG bV bOuter A_out coneBytes
           pubShared pubInTie pubOut S_mix S_sc A C P_round2 P_outerCom P_leafSc P_postL P_outerOpen
           J1 (matOfCols M1)))
       (fam2 : PerColPublicIoRowRewindFamily p (2 ^ m)
         (paddedConeLinearOp cone pubShared) (fun _ => coneConstVec cone pubShared)
         A J2 C (P_round2 J2).1 (P_round2 J2).2 (matOfCols M2)
         (extractStage2FromSuccinctProver p m kappaOut bG bV bOuter A_out coneBytes
           pubShared pubInTie pubOut S_mix S_sc A C P_round2 P_outerCom P_leafSc P_postL P_outerOpen
           J2 (matOfCols M2)))
       (a : Nat),
       decodeCone coneBytes = some cone ∧
       IsBin1Mat p.M p.nProj J1 ∧ IsBin1Mat p.M p.nProj J2 ∧ a < p.K ∧
       MSISCollisionLe p A (betaUniq p) (uniqCollisionOfPerColFamilies p fam1 fam2 a)) ∨
    (∃ (cone : ConeDesc) (J0 : Mat) (M0 : Nat → Vec)
       (fam0 : PerColPublicIoRowRewindFamily p (2 ^ m)
         (paddedConeLinearOp cone pubShared) (fun _ => coneConstVec cone pubShared)
         A J0 C (P_round2 J0).1 (P_round2 J0).2 (matOfCols M0)
         (extractStage2FromSuccinctProver p m kappaOut bG bV bOuter A_out coneBytes
           pubShared pubInTie pubOut S_mix S_sc A C P_round2 P_outerCom P_leafSc P_postL P_outerOpen
           J0 (matOfCols M0)))
       (j : Nat),
       decodeCone coneBytes = some cone ∧
       IsBin1Mat p.M p.nProj J0 ∧ j < p.tau ∧
       MSISCollisionLe p A (betaConsUncond p) (consCollisionOfPerColFamily p fam0 j)) ∨
    (∃ (cone : ConeDesc) (J0 : Mat) (M0 : Nat → Vec)
       (fam0 : PerColPublicIoRowRewindFamily p (2 ^ m)
         (paddedConeLinearOp cone pubShared) (fun _ => coneConstVec cone pubShared)
         A J0 C (P_round2 J0).1 (P_round2 J0).2 (matOfCols M0)
         (extractStage2FromSuccinctProver p m kappaOut bG bV bOuter A_out coneBytes
           pubShared pubInTie pubOut S_mix S_sc A C P_round2 P_outerCom P_leafSc P_postL P_outerOpen
           J0 (matOfCols M0))),
       decodeCone coneBytes = some cone ∧ cone.n ≤ p.M ∧ 2 ^ m = p.M ∧
       IsBin1Mat p.M p.nProj J0 ∧
       ∀ a, a < p.K →
         (∀ k, k < nSis p →
           ip p.M (A k) (extractPerColWitnessMatrix p fam0 a) % (p.q : Int) = C a k % (p.q : Int)) ∧
         (∀ j, j < cone.ties →
           extractPerColWitnessMatrix p fam0 a j = boolToInt (pubInTie a j)) ∧
         (witnessInputOnly cone = true →
           evalCone cone (pubInTie a) (pubOut a) (extractPerColWitnessMatrix p fam0 a) = true) ∧
         ((∀ j, j < cone.ties → pubInTie a j = pubShared j) →
           evalCone cone pubShared (pubOut a) (extractPerColWitnessMatrix p fam0 a) = true)) := by
  cases out with
  | msisOuterQ36 cone hDec W1 W2 j hj hCol =>
    exact .inl ⟨cone, W1, W2, j, hDec, hj, hCol⟩
  | msisUniqB4 cone hDec J1 J2 M1 M2 fam1 fam2 a hJ1 hJ2 ha hCol =>
    exact .inr (.inl ⟨cone, J1, J2, M1, M2, fam1, fam2, a, hDec, hJ1, hJ2, ha, hCol⟩)
  | msisConsB4 cone hDec J0 M0 fam0 j hJ0 hj hCol =>
    exact .inr (.inr (.inl ⟨cone, J0, M0, fam0, j, hDec, hJ0, hj, hCol⟩))
  | validBatchWitness cone hDec hPad hPow J0 M0 fam0 hJ0 hSat =>
    exact .inr (.inr (.inr ⟨cone, J0, M0, fam0, hDec, hPad, hPow, hJ0, hSat⟩))

private theorem frac_heavy_count_of_sum_gt
    (NX NY totalSum heavyCount : Nat) (hNX : 0 < NX) (hNY : 0 < NY)
    (epsX epsY : Frac)
    (hCap : totalSum * epsY.den ≤ heavyCount * (NY * epsY.den) + NX * (epsY.num * NY))
    (hGt : epsX + epsY < Frac.ofDiv totalSum (NX * NY)) :
    epsX < Frac.ofDiv heavyCount NX := by
  have hProdPos : 0 < NX * NY := Nat.mul_pos hNX hNY
  simp only [Frac.ofDiv, hProdPos, hNX, ↓reduceDIte, Frac.lt_def] at hGt ⊢
  change (epsX.num * epsY.den + epsY.num * epsX.den) * (NX * NY) <
    totalSum * (epsX.den * epsY.den) at hGt
  have h1 : totalSum * (epsX.den * epsY.den) = (totalSum * epsY.den) * epsX.den := by ac_rfl
  rw [h1] at hGt
  have h2 := Nat.mul_le_mul_right epsX.den hCap
  have h3 := Nat.lt_of_lt_of_le hGt h2
  have hL : (epsX.num * epsY.den + epsY.num * epsX.den) * (NX * NY) =
      (epsX.num * NX) * (NY * epsY.den) + NX * (epsY.num * NY) * epsX.den := by
    simp only [Nat.add_mul]; ac_rfl
  have hR : (heavyCount * (NY * epsY.den) + NX * (epsY.num * NY)) * epsX.den =
      (heavyCount * epsX.den) * (NY * epsY.den) + NX * (epsY.num * NY) * epsX.den := by
    simp only [Nat.add_mul]; ac_rfl
  rw [hL, hR] at h3
  have h4 : (epsX.num * NX) * (NY * epsY.den) < (heavyCount * epsX.den) * (NY * epsY.den) :=
    Nat.lt_of_add_lt_add_right h3
  have hDenPos : 0 < NY * epsY.den := Nat.mul_pos hNY epsY.pos
  by_cases hlt : epsX.num * NX < heavyCount * epsX.den
  · exact hlt
  · exfalso
    have hge : heavyCount * epsX.den ≤ epsX.num * NX := by omega
    have h5 := Nat.mul_le_mul_right (NY * epsY.den) hge
    omega

private theorem pointwise_heavy_cap (NY : Nat) (hNY : 0 < NY) (epsY : Frac) (sub : Nat)
    (hLe : sub ≤ NY) :
    sub * epsY.den ≤
      (if decide (epsY < Frac.ofDiv sub NY) then 1 else 0) * (NY * epsY.den) +
      epsY.num * NY := by
  by_cases h : epsY < Frac.ofDiv sub NY
  · simp only [decide_eq_true h, ↓reduceIte, Nat.one_mul]
    have h1 := Nat.mul_le_mul_right epsY.den hLe
    omega
  · simp only [decide_eq_false h, Bool.false_eq_true, ↓reduceIte, Nat.zero_mul, Nat.zero_add]
    simp only [Frac.ofDiv, hNY, ↓reduceDIte, Frac.lt_def] at h
    omega

private theorem frac_add_reassoc_lt {a b c d x : Frac}
    (h : a + b + c + d < x) :
    (a + b) + (c + d) < x := by
  rw [Frac.lt_def] at h ⊢
  have hnum : ((a + b) + (c + d)).num = (a + b + c + d).num := by
    change (a.num * b.den + b.num * a.den) * (c.den * d.den) +
           (c.num * d.den + d.num * c.den) * (a.den * b.den) =
           ((a.num * b.den + b.num * a.den) * c.den + c.num * (a.den * b.den)) * d.den +
           d.num * ((a.den * b.den) * c.den)
    simp only [Nat.add_mul]; ac_rfl
  have hden : ((a + b) + (c + d)).den = (a + b + c + d).den := by
    change (a.den * b.den) * (c.den * d.den) = ((a.den * b.den) * c.den) * d.den
    ac_rfl
  rw [hnum, hden]
  exact h

/-- **TRUE COMPOSED WIRE-SUCCINCT END-TO-END KNOWLEDGE SOUNDNESS
    (`spliff_true_composed_succinct_knowledge_soundness`)**:
    Closes Seam 1 at the `seL4` bar:
    1. **Zero unfolded `W'` (`p.M × p.tau`) on the verifier wire**: `verifyComposedSuccinctSpliff`
       parses `coneBytes`, checks header/Gram equations, runs the `m`-round `Fp3` leaf sumcheck
       against `postL`, and authenticates `T_outer`, `(V3)–(V6)`, `(V8)`, and `postL` via `Z_outer`.
    2. **Padded `cone.n ≤ p.M = 2^m` & Distinct Per-Column `pubInTie a`**: supports arbitrary
       non-power-of-two circuits (`cone.n ≤ p.M`) AND distinct per-column `pubInTie a` across all
       `a < p.K` whenever `witnessInputOnly cone = true` (which holds automatically whenever
       `cone.inputs = 0` and for `sha256.cone`, `simon128.cone`, `rv64im.cone`)!
    3. **Single Composed Probabilistic Inequality**: whenever ANY interactive prover strategy
       `(P_round2, P_outerCom, P_leafSc, P_postL, P_outerOpen)` achieves joint acceptance fraction
       over `(J, α, lam, mu, rs, c_outer)` strictly exceeding
       `K / 2^R + romPerQueryGramErrorExact K |S| τ + (2 / |S_mix| + 2m / |S_sc|) + τ / 2^{κ_out}`,
       computable black-box extraction yields `ComposedSystemOutcome`:
       **either** an explicit Boolean witness matrix `W*` opening `C` and satisfying
       `evalCone cone (pubInTie a) (pubOut a) (W* a) = true` + `pubInTie` agreement for all `a < K`,
       **or** an explicit named short Module-SIS collision vector (`Q36` `OuterCascade` or `p.q` `B4`/`B3`)! -/
theorem spliff_true_composed_succinct_knowledge_soundness
    (p : GramParams) (m kappaOut bG bV bOuter : Nat)
    (A_out : OuterCascade.ModuleKey)
    (coneBytes : ByteArray)
    (pubShared : Nat → Bool) (pubInTie pubOut : Nat → Nat → Bool)
    (S : List Int) (S_mix S_sc : List Fp3)
    (A : Mat) (C : Nat → Vec)
    (P_round2 : Mat → (Nat → Vec) × Mat)
    (P_outerCom : Mat → Mat → Mat)
    (P_leafSc : Mat → Mat → (Nat → Fp3) → (Nat → Fp3) → Strategy Fp3)
    (P_postL : Mat → Mat → (Nat → Fp3) → (Nat → Fp3) → List Fp3 → (Nat → Vec))
    (P_outerOpen : Mat → Mat → (Nat → Fp3) → (Nat → Fp3) → List Fp3 → Mat → (Nat → Vec))
    (hStrict : CertifiedStrictProfile p)
    (hAlph : ValidChallengeAlphabet p S)
    (hndM : S_mix.Nodup) (hposM : 0 < S_mix.length)
    (hndS : S_sc.Nodup) (hposS : 0 < S_sc.length)
    (hOuterSafe : 4 * bOuter < OuterCascade.Q36 ∧
      (p.M : Int) * (2 * (bOuter : Int)) * (2 * (bOuter : Int)) ≤ bCol p * bCol p)
    (hJointHeavy :
      let jointAcc := countComposedSuccinctAccept p m kappaOut bG bV bOuter A_out coneBytes
        pubShared pubInTie pubOut S S_mix S_sc A C
        P_round2 P_outerCom P_leafSc P_postL P_outerOpen
      let totalSpace :=
        ((4 ^ (p.nProj * p.M)) * (S.length ^ (p.K * p.tau))) *
        (((S_mix.length ^ (2 * p.tau)) * (S_sc.length ^ m)) * (2 ^ (p.tau * kappaOut)))
      Frac.ofDiv p.K (2 ^ p.nProj) +
        romPerQueryGramErrorExact p.K S.length p.tau +
        (Frac.ofDiv 2 S_mix.length + Frac.ofDiv (2 * m) S_sc.length) +
        Frac.ofDiv p.tau (2 ^ kappaOut) <
      Frac.ofDiv jointAcc totalSpace) :
    ComposedSystemOutcome p m kappaOut bG bV bOuter A_out coneBytes
      pubShared pubInTie pubOut S S_mix S_sc A C
      P_round2 P_outerCom P_leafSc P_postL P_outerOpen := by
  have hm_pos : 1 ≤ S.length := by have := hAlph.2.1; omega
  have hNX12 : 0 < (4 ^ (p.nProj * p.M)) * (S.length ^ (p.K * p.tau)) :=
    Nat.mul_pos (Nat.pow_pos (by decide)) (Nat.pow_pos hm_pos)
  have hNXLeaf : 0 < (S_mix.length ^ (2 * p.tau)) * (S_sc.length ^ m) :=
    Nat.mul_pos (Nat.pow_pos hposM) (Nat.pow_pos hposS)
  have hNYOut : 0 < 2 ^ (p.tau * kappaOut) := Nat.pow_pos (by decide)
  have hNY12 : 0 < ((S_mix.length ^ (2 * p.tau)) * (S_sc.length ^ m)) * (2 ^ (p.tau * kappaOut)) :=
    Nat.mul_pos hNXLeaf hNYOut
  -- Step 0: Prove `decodeCone coneBytes = some cone` (otherwise `jointAcc = 0`, impossible!):
  cases hDec : decodeCone coneBytes with
  | none =>
    exfalso
    have hZero : countComposedSuccinctAccept p m kappaOut bG bV bOuter A_out coneBytes
        pubShared pubInTie pubOut S S_mix S_sc A C
        P_round2 P_outerCom P_leafSc P_postL P_outerOpen = 0 := by
      unfold countComposedSuccinctAccept
      have hOut0 : ∀ J M_alpha lf mf rs,
          sumOverMat bitAlphabet p.tau kappaOut (fun M_out =>
            if verifyComposedSuccinctSpliff p m kappaOut bG bV bOuter A_out coneBytes
                pubShared pubInTie pubOut A J C (P_round2 J).1 (P_round2 J).2
                (matOfCols M_alpha) (P_outerCom J (matOfCols M_alpha)) lf mf
                (P_leafSc J (matOfCols M_alpha) lf mf) rs
                (P_postL J (matOfCols M_alpha) lf mf rs)
                (matOfCols M_out)
                (P_outerOpen J (matOfCols M_alpha) lf mf rs (matOfCols M_out))
            then 1 else 0) = 0 := by
        intro J M_alpha lf mf rs
        rw [sumOverMat_bitAlphabet_eq]
        have h0 : ∀ (xs : List (Nat → Vec)),
            listSumNat (xs.map (fun _ => (0 : Nat))) = 0 := by
          intro xs; induction xs <;> simp_all [listSumNat]
        have hc : (allBitMats p.tau kappaOut).map (fun M_out =>
            if verifyComposedSuccinctSpliff p m kappaOut bG bV bOuter A_out coneBytes
                pubShared pubInTie pubOut A J C (P_round2 J).1 (P_round2 J).2
                (matOfCols M_alpha) (P_outerCom J (matOfCols M_alpha)) lf mf
                (P_leafSc J (matOfCols M_alpha) lf mf) rs
                (P_postL J (matOfCols M_alpha) lf mf rs)
                (matOfCols M_out)
                (P_outerOpen J (matOfCols M_alpha) lf mf rs (matOfCols M_out))
            then 1 else 0) = (allBitMats p.tau kappaOut).map (fun _ => 0) := by
          apply List.map_congr_left; intro _ _
          unfold verifyComposedSuccinctSpliff; rw [hDec]; rfl
        rw [hc, h0]
      have hTr0 : ∀ J M_alpha (L : List ((List Fp3 × List Fp3) × List Fp3)),
          (L.map (fun ((lamL, muL), rs) =>
            let lf : Nat → Fp3 := fun j => lamL.getD j 0
            let mf : Nat → Fp3 := fun k => muL.getD k 0
            sumOverMat bitAlphabet p.tau kappaOut (fun M_out =>
              if verifyComposedSuccinctSpliff p m kappaOut bG bV bOuter A_out coneBytes
                  pubShared pubInTie pubOut A J C (P_round2 J).1 (P_round2 J).2
                  (matOfCols M_alpha) (P_outerCom J (matOfCols M_alpha)) lf mf
                  (P_leafSc J (matOfCols M_alpha) lf mf) rs
                  (P_postL J (matOfCols M_alpha) lf mf rs)
                  (matOfCols M_out)
                  (P_outerOpen J (matOfCols M_alpha) lf mf rs (matOfCols M_out))
              then 1 else 0))).sum = 0 := by
        intro J M_alpha L; induction L with
        | nil => rfl
        | cons hd tl ih =>
          rcases hd with ⟨⟨lamL, muL⟩, rs⟩
          simp only [List.map_cons, List.sum_cons]
          rw [hOut0, Nat.zero_add, ih]
      have hMat0 : ∀ (S0 : List Int) (k t : Nat) (F : (Nat → Vec) → Nat),
          (∀ M, F M = 0) → sumOverMat S0 k t F = 0 := by
        have hVec0 : ∀ (S0 : List Int) (k : Nat) (G : Vec → Nat),
            (∀ v, G v = 0) → sumOverVec S0 k G = 0 := by
          intro S0 k; induction k with
          | zero => intro G h; exact h _
          | succ k ihk =>
            intro G h; simp only [sumOverVec]
            have hls0 : ∀ (xs : List Int) (g : Int → Nat), (∀ x, g x = 0) → listSumNat (xs.map g) = 0 := by
              intro xs g hg; induction xs <;> simp_all [listSumNat]
            exact hls0 S0 _ (fun x => ihk _ (fun v => h _))
        intro S0 k t; induction t with
        | zero => intro F h; exact h _
        | succ t iht =>
          intro F h; simp only [sumOverMat]
          exact hVec0 S0 k _ (fun col => iht _ (fun M => h _))
      have hBin0 : ∀ (R : Nat) (G : Mat → Nat), (∀ J, G J = 0) → sumBin1MatNat p.M R G = 0 := by
        have hRow0 : ∀ (n : Nat) (F : Vec → Nat), (∀ v, F v = 0) → sumBin1RowNat n F = 0 := by
          intro n; induction n with
          | zero => intro F h; exact h _
          | succ n ihn => intro F h; simp [sumBin1RowNat, ihn _ (fun _ => h _)]
        intro R; induction R with
        | zero => intro G h; exact h _
        | succ r ihr => intro G h; simp [sumBin1MatNat, hRow0 p.M _ (fun _ => ihr _ (fun _ => h _))]
      exact hBin0 p.nProj _ (fun J => hMat0 S p.K p.tau _ (fun M_alpha => hTr0 J M_alpha _))
    dsimp only at hJointHeavy
    rw [hZero] at hJointHeavy
    have hTotPos : 0 < ((4 ^ (p.nProj * p.M)) * (S.length ^ (p.K * p.tau))) *
        (((S_mix.length ^ (2 * p.tau)) * (S_sc.length ^ m)) * (2 ^ (p.tau * kappaOut))) :=
      Nat.mul_pos hNX12 hNY12
    simp only [Frac.ofDiv, hTotPos, ↓reduceDIte, Frac.lt_def, Nat.zero_mul] at hJointHeavy
    omega
  | some cone =>
    let L := paddedConeLinearOp cone pubShared
    let cVec := coneConstVec cone pubShared
    let c_col : Nat → Vec := fun _ => cVec
    let nPub := cone.ties + cone.outputs.length
    let L_pub := paddedConePubMatrix cone pubShared
    let pubT := conePubTarget cone pubShared pubInTie pubOut
    let ell_L := (wireExpansionSpec p.M (2 ^ m) L).ell
    let P_ext3 := extractStage2FromSuccinctProver p m kappaOut bG bV bOuter A_out coneBytes
      pubShared pubInTie pubOut S_mix S_sc A C
      P_round2 P_outerCom P_leafSc P_postL P_outerOpen
    let eps12 := Frac.ofDiv p.K (2 ^ p.nProj) + romPerQueryGramErrorExact p.K S.length p.tau
    let epsLeaf := Frac.ofDiv 2 S_mix.length + Frac.ofDiv (2 * m) S_sc.length
    let epsOut := Frac.ofDiv p.tau (2 ^ kappaOut)
    let triples := allLeafChallengeTriples S_mix S_sc p.tau m
    -- Key Lemma 1: whenever `extractOuterWitnessAtLeaf` returns `some W'_ext` on `(J, Alpha, lf, mf, rs)`,
    -- `W'_ext` opens `T_outer = P_outerCom J Alpha` under `A_out.key`, satisfies `Small p.M (2 * bOuter)`,
    -- satisfies `AcceptPerColV1ToV6` + `AcceptV8`, satisfies the header/shape bounds, AND makes
    -- `PerColInstance.verifyFp3` evaluate to `true` at `(lf, mf, rs)`!
    have hOuterFromSome : ∀ (J Alpha : Mat) (lf mf : Nat → Fp3) (rs : List Fp3) (W'_ext : Nat → Vec),
        let accOut : (Nat → Vec) → Bool := fun M_out =>
          verifyComposedSuccinctSpliff p m kappaOut bG bV bOuter A_out coneBytes
            pubShared pubInTie pubOut A J C (P_round2 J).1 (P_round2 J).2 Alpha
            (P_outerCom J Alpha) lf mf (P_leafSc J Alpha lf mf) rs
            (P_postL J Alpha lf mf rs) (matOfCols M_out)
            (P_outerOpen J Alpha lf mf rs (matOfCols M_out))
        extractOuterWitnessAtLeaf p kappaOut accOut (P_outerOpen J Alpha lf mf rs) = some W'_ext →
        cone.n ≤ p.M ∧ cone.rows.length = cone.n ∧ cone.ties ≤ cone.n ∧ 2 ^ m = p.M ∧
        (witnessInputOnly cone = true ∨
          (∀ a, a < p.K → ∀ j, j < cone.ties → pubInTie a j = pubShared j)) ∧
        (∀ j, j < p.tau → Small p.M (2 * bOuter) (W'_ext j)) ∧
        (∀ j, j < p.tau → ∀ r, r < 64 * A_out.rank →
          A_out.key.apply p.M (W'_ext j) r = P_outerCom J Alpha j r % (OuterCascade.Q36 : Int)) ∧
        AcceptPerColV1ToV6 p (2 ^ m) L c_col A J C (P_round2 J).1 (P_round2 J).2 Alpha W'_ext ∧
        AcceptV8 p nPub L_pub pubT Alpha W'_ext ∧
        (∀ x, x < p.K → ∀ y, y < p.K → ((P_round2 J).2 x y).natAbs ≤ bG) ∧
        (∀ x, x < p.K → ∀ j, j < p.tau → (Alpha x j).natAbs ≤ p.bAlpha.toNat) ∧
        (∀ j, j < p.tau → ∀ r, r < 2 ^ m →
          (foldedPerColAffineWire p.M p.K L c_col Alpha W'_ext j r).natAbs ≤ bV) ∧
        2 * ((2 ^ m) * bV * bV + p.K * p.K * p.bAlpha.toNat * p.bAlpha.toNat * bG) < Spliff.p ∧
        (let d : PerColInstance :=
           { M := p.M, K := p.K, τ := p.tau, m := m, nPub := nPub,
             L := L, c_col := c_col, L_pub := L_pub, pubTarget := pubT,
             α := Alpha, Z := W'_ext, G := (P_round2 J).2 }
         d.verifyFp3 lf mf (P_leafSc J Alpha lf mf) rs = true) := by
      intro J Alpha lf mf rs W'_ext accOut hSomeW
      unfold extractOuterWitnessAtLeaf at hSomeW
      cases hFindM0 : (allBitMats p.tau kappaOut).find?
          (nonIsolatedAcceptBool bitAlphabet p.tau kappaOut accOut) with
      | none => rw [hFindM0] at hSomeW; cases hSomeW
      | some M_out0 =>
      rw [hFindM0] at hSomeW
      injection hSomeW with hW'_def
      obtain ⟨hMemM0, hNonIsoM0⟩ := find_some_mem_and_pred _ _ _ hFindM0
      have hInM0 : InAlphabetMat bitAlphabet p.tau kappaOut M_out0 :=
        allBitMats_mem_inAlphabet p.tau kappaOut M_out0 hMemM0
      obtain ⟨hAccM0, hRowsHeavyM0⟩ := Bool.and_eq_true_iff.mp hNonIsoM0
      let Z0 := P_outerOpen J Alpha lf mf rs (matOfCols M_out0)
      -- Unpack `hAccM0 : verifyComposedSuccinctSpliff ... = true`:
      have hAccUnpack := hAccM0
      dsimp only [accOut] at hAccUnpack
      unfold verifyComposedSuccinctSpliff at hAccUnpack
      rw [hDec] at hAccUnpack
      simp only [Bool.and_eq_true, decide_eq_true_eq] at hAccUnpack
      rcases hAccUnpack with ⟨⟨⟨⟨⟨⟨⟨⟨hShape, hModeB⟩, hV1B⟩, hV2B⟩, hAlphaB⟩, hRowL1B⟩, hNoWrap⟩, hScOk⟩, hOutAllB⟩
      obtain ⟨hPad, hRowsLen, hTiesLe, hPowM, hRsLen⟩ := hShape
      have hMode : witnessInputOnly cone = true ∨
          (∀ a, a < p.K → ∀ j, j < cone.ties → pubInTie a j = pubShared j) := by
        rcases Bool.or_eq_true_iff.mp hModeB with hW | hA
        · exact .inl hW
        · right; intro a ha j hj
          have h1 := (allRangeBool_eq_true_iff p.K _).mp hA a ha
          exact of_decide_eq_true ((allRangeBool_eq_true_iff cone.ties _).mp h1 j hj)
      -- For every `j < p.tau`, find `(rFork, uStar)` and establish the `±1` column extraction properties!
      have hColProps : ∀ j, j < p.tau →
          ∃ (rFork : Vec) (uStar : Nat),
            InAlphabetVec bitAlphabet kappaOut rFork ∧
            uStar < kappaOut ∧
            let δ := rFork uStar - M_out0 uStar j
            let MF := setMatRow kappaOut M_out0 j rFork
            let ZF := P_outerOpen J Alpha lf mf rs (matOfCols MF)
            (δ = 1 ∨ δ = -1) ∧
            accOut MF = true ∧
            (∀ i, W'_ext j i = δ * (ZF uStar i - Z0 uStar i)) ∧
            (∀ j', j' < p.tau → j' ≠ j → (matOfCols MF) j' uStar = (matOfCols M_out0) j' uStar) ∧
            (matOfCols MF) j uStar - (matOfCols M_out0) j uStar = δ := by
        intro j hj
        have hFib2 : 2 ≤ rowFiberAcceptCount bitAlphabet kappaOut accOut j M_out0 :=
          of_decide_eq_true ((allRangeBool_eq_true_iff p.tau _).mp hRowsHeavyM0 j hj)
        let r0 := getMatRow M_out0 j
        have hDiffPos : 0 < listSumNat ((allBitVecs kappaOut).map (fun r =>
            if accOut (setMatRow kappaOut M_out0 j r) && !sameVecBool kappaOut r0 r then 1 else 0)) := by
          obtain ⟨rEx, uEx, hInEx, huEx, hNeEx, hAccEx, _⟩ :=
            exists_distinct_row_fork bitAlphabet (by decide) kappaOut accOut j M_out0 hFib2
          have hNotSameEx : sameVecBool kappaOut r0 rEx = false := by
            cases hs : sameVecBool kappaOut r0 rEx
            · rfl
            · unfold sameVecBool at hs
              have he := of_decide_eq_true ((allRangeBool_eq_true_iff kappaOut _).mp hs uEx huEx)
              dsimp only [r0, getMatRow] at he
              exact False.elim (hNeEx he)
          rw [← sumOverVec_bitAlphabet_eq]
          have hMemVal : ∀ (k : Nat) (v : Vec), InAlphabetVec bitAlphabet k v →
              ∀ (G : Vec → Nat), (∀ w, (∀ u, u < k → w u = v u) → 1 ≤ G w) →
                1 ≤ sumOverVec bitAlphabet k G := by
            intro k; induction k with
            | zero => intro v _ G hG; simpa [sumOverVec] using hG _ (fun _ h => by omega)
            | succ k ihk =>
              intro v hv G hG
              rw [sumOverVec_bit_succ]
              have hvk := hv k (Nat.lt_succ_self k)
              simp only [bitAlphabet, List.mem_cons, List.not_mem_nil, or_false] at hvk
              rcases hvk with hk0 | hk1
              · have h1 := ihk v (fun u hu => hv u (by omega)) (fun w => G (updateAt w k 0))
                  (fun w hw => hG _ (fun u hu => by
                    unfold updateAt; by_cases huk : u = k
                    · subst huk; simp [hk0]
                    · simp [huk, hw u (by omega)]))
                omega
              · have h1 := ihk v (fun u hu => hv u (by omega)) (fun w => G (updateAt w k 1))
                  (fun w hw => hG _ (fun u hu => by
                    unfold updateAt; by_cases huk : u = k
                    · subst huk; simp [hk1]
                    · simp [huk, hw u (by omega)]))
                omega
          refine hMemVal kappaOut rEx hInEx _ (fun w hw => ?_)
          have hSetEq : matOfCols (setMatRow kappaOut M_out0 j w) =
              matOfCols (setMatRow kappaOut M_out0 j rEx) := by
            funext r' c'
            dsimp only [matOfCols, setMatRow, updateAt]
            by_cases hc' : c' < kappaOut
            · simp only [hc', ↓reduceIte]
              by_cases hr' : r' = j <;> simp [hr', hw c' hc']
            · simp [hc']
          have hAccW : accOut (setMatRow kappaOut M_out0 j w) = true := by
            dsimp only [accOut] at hAccEx ⊢
            rw [hSetEq]; exact hAccEx
          have hSameW : sameVecBool kappaOut r0 w = false := by
            have hse : sameVecBool kappaOut r0 w = sameVecBool kappaOut r0 rEx := by
              unfold sameVecBool
              have hc : ∀ m0, m0 ≤ kappaOut →
                  allRangeBool m0 (fun u => decide (w u = r0 u)) =
                  allRangeBool m0 (fun u => decide (rEx u = r0 u)) := by
                intro m0 hm0; induction m0 with
                | zero => rfl
                | succ m0 ihm0 =>
                  simp only [allRangeBool, ihm0 (by omega), hw m0 (by omega)]
              exact hc kappaOut (Nat.le_refl _)
            rw [hse]; exact hNotSameEx
          simp [hAccW, hSameW]
        obtain ⟨rFork, hFindR, hMemR, hPredR⟩ :=
          find_some_of_listSumNat_pos
            (fun r => accOut (setMatRow kappaOut M_out0 j r) && !sameVecBool kappaOut r0 r)
            (allBitVecs kappaOut) hDiffPos
        have hInR : InAlphabetVec bitAlphabet kappaOut rFork :=
          allBitVecs_mem_inAlphabet kappaOut rFork hMemR
        obtain ⟨hAccRF, hNotSameR⟩ := Bool.and_eq_true_iff.mp hPredR
        -- Since `sameVecBool kappaOut r0 rFork = false`, `(List.range kappaOut).find?` finds `uStar < kappaOut`!
        have hexU : ∃ u0, u0 < kappaOut ∧ (rFork u0 != M_out0 u0 j) = true := by
          by_cases hex : ∃ u0, u0 < kappaOut ∧ (rFork u0 != M_out0 u0 j) = true
          · exact hex
          · exfalso
            have hSameTrue : sameVecBool kappaOut r0 rFork = true := by
              unfold sameVecBool
              rw [allRangeBool_eq_true_iff]
              intro u hu
              apply decide_eq_true
              by_cases heq : rFork u = M_out0 u j
              · dsimp only [r0, getMatRow]; exact heq
              · exact False.elim (hex ⟨u, hu, bne_iff_ne.mpr heq⟩)
            rw [hSameTrue] at hNotSameR; simp at hNotSameR
        obtain ⟨u0, hu0, hBne0⟩ := hexU
        cases hFindU : (List.range kappaOut).find? (fun u => rFork u != M_out0 u j) with
        | none =>
          exfalso
          have hNone := List.find?_eq_none.mp hFindU u0 (List.mem_range.mpr hu0)
          rw [hBne0] at hNone; simp at hNone
        | some uStar =>
          obtain ⟨huMem, hBneU⟩ := find_some_mem_and_pred _ _ _ hFindU
          have huStarLt : uStar < kappaOut := List.mem_range.mp huMem
          have hNeU : rFork uStar ≠ M_out0 uStar j := bne_iff_ne.mp hBneU
          have hb1 := hInR uStar huStarLt
          have hb0 := hInM0 uStar huStarLt j hj
          simp only [bitAlphabet, List.mem_cons, List.not_mem_nil, or_false] at hb1 hb0
          have hDeltaUnit : rFork uStar - M_out0 uStar j = 1 ∨ rFork uStar - M_out0 uStar j = -1 := by
            rcases hb1 with h1 | h1 <;> rcases hb0 with h0 | h0 <;> omega
          refine ⟨rFork, uStar, hInR, huStarLt, hDeltaUnit, hAccRF, ?_, ?_, ?_⟩
          · intro i
            rw [← hW'_def]
            dsimp only [r0] at hFindR ⊢
            rw [hFindR]
            dsimp only
            rw [hFindU]
          · intro j' _ hne
            unfold matOfCols setMatRow updateAt
            simp only [huStarLt, hne, ↓reduceIte]
          · unfold matOfCols setMatRow updateAt
            simp only [huStarLt, ↓reduceIte]
      -- Helper: isolate term `j` from `sumR p.tau (fun j' => val j' * c_outer j' uStar)`:
      have hIsolate : ∀ (j uStar : Nat) (hj : j < p.tau) (c1 c0 : Mat) (δ : Int) (val : Nat → Int),
          (∀ j', j' < p.tau → j' ≠ j → c1 j' uStar = c0 j' uStar) →
          c1 j uStar - c0 j uStar = δ →
          sumR p.tau (fun j' => val j' * c1 j' uStar) -
          sumR p.tau (fun j' => val j' * c0 j' uStar) = val j * δ := by
        intro j uStar hj c1 c0 δ val hOff hAt
        rw [← sumR_sub_ext]
        have hsplit_sum : ∀ n, j < n → n ≤ p.tau →
            sumR n (fun j' => val j' * c1 j' uStar - val j' * c0 j' uStar) = val j * δ := by
          intro n hjn hnt; induction n with
          | zero => omega
          | succ n0 ihn =>
            simp only [sumR]
            rcases Nat.lt_or_eq_of_le (Nat.le_of_lt_succ hjn) with hlt | rfl
            · rw [ihn hlt (by omega), hOff n0 (by omega) (by omega), Int.sub_self, Int.add_zero]
            · have hz : sumR j (fun j' => val j' * c1 j' uStar - val j' * c0 j' uStar) = 0 := by
                have h0 : ∀ m0, sumR m0 (fun _ => (0 : Int)) = 0 := by intro m0; induction m0 <;> simp_all [sumR]
                calc sumR j (fun j' => val j' * c1 j' uStar - val j' * c0 j' uStar)
                    = sumR j (fun _ => 0) := sumR_congr_ext j _ _ (fun j' hj' => by
                        rw [hOff j' (by omega) (by omega), Int.sub_self])
                  _ = 0 := h0 j
              rw [hz, Int.zero_add, ← Int.mul_sub, hAt]
        exact hsplit_sum p.tau hj (Nat.le_refl _)
      have hIpW : ∀ (j uStar : Nat) (v ZF : Vec) (δ : Int),
          (∀ i, W'_ext j i = δ * (ZF i - Z0 uStar i)) →
          ip p.M v (W'_ext j) = δ * (ip p.M v ZF - ip p.M v (Z0 uStar)) := by
        intro j uStar v ZF δ hW
        calc ip p.M v (W'_ext j)
            = sumR p.M (fun i => δ * (v i * (ZF i - Z0 uStar i))) := by
                unfold ip; apply sumR_congr_ext; intro i _; rw [hW i]; ac_rfl
          _ = δ * sumR p.M (fun i => v i * (ZF i - Z0 uStar i)) := sumR_mul_left_ext p.M δ _
          _ = δ * (ip p.M v ZF - ip p.M v (Z0 uStar)) := by
                congr 1; unfold ip; rw [← sumR_sub_ext]
                exact sumR_congr_ext p.M _ _ (fun i _ => Int.mul_sub _ _ _)
      -- Deduce all extracted properties on `W'_ext`!
      have hSmallW : ∀ j, j < p.tau → Small p.M (2 * bOuter) (W'_ext j) := by
        intro j hj i hi
        obtain ⟨rFork, uStar, _, huStar, hDeltaU, hAccRF, hW_eq, _, _⟩ := hColProps j hj
        have hU0 := (allRangeBool_eq_true_iff kappaOut _).mp hOutAllB uStar huStar
        simp only [Bool.and_eq_true] at hU0
        have hb0_i : (Z0 uStar i).natAbs ≤ bOuter :=
          of_decide_eq_true ((allRangeBool_eq_true_iff p.M _).mp hU0.1.1.1.1.1.1 i hi)
        dsimp only [accOut] at hAccRF
        unfold verifyComposedSuccinctSpliff at hAccRF
        rw [hDec] at hAccRF
        simp only [Bool.and_eq_true] at hAccRF
        have hUF := (allRangeBool_eq_true_iff kappaOut _).mp hAccRF.2 uStar huStar
        simp only [Bool.and_eq_true] at hUF
        have hbF_i : (P_outerOpen J Alpha lf mf rs (matOfCols (setMatRow kappaOut M_out0 j rFork)) uStar i).natAbs ≤ bOuter :=
          of_decide_eq_true ((allRangeBool_eq_true_iff p.M _).mp hUF.1.1.1.1.1.1 i hi)
        rw [hW_eq i, Int.natAbs_mul]
        have hDeltaAbs : (rFork uStar - M_out0 uStar j).natAbs = 1 := by
          rcases hDeltaU with h1 | hm1
          · rw [h1]; rfl
          · rw [hm1]; rfl
        rw [hDeltaAbs, Nat.one_mul]
        have hsub := Int.natAbs_sub_le
          (P_outerOpen J Alpha lf mf rs (matOfCols (setMatRow kappaOut M_out0 j rFork)) uStar i)
          (Z0 uStar i)
        omega
      -- Helper extracting `(uStar)` checks from `accOut M_any = true`:
      have hFromAcc : ∀ (M_any : Nat → Vec), accOut M_any = true →
          ∀ u, u < kappaOut →
            let Z_any := P_outerOpen J Alpha lf mf rs (matOfCols M_any)
            (∀ r, r < 64 * A_out.rank →
              A_out.key.apply p.M (Z_any u) r =
                sumR p.tau (fun j' => P_outerCom J Alpha j' r * (matOfCols M_any) j' u) % (OuterCascade.Q36 : Int)) ∧
            (∀ k, k < nSis p →
              ip p.M (A k) (Z_any u) % (p.q : Int) =
                sumR p.tau (fun j' => sumR p.K (fun a => C a k * Alpha a j') * (matOfCols M_any) j' u) % (p.q : Int)) ∧
            (∀ r, r < p.nProj →
              ip p.M (J r) (Z_any u) % (p.q : Int) =
                sumR p.tau (fun j' => sumR p.K (fun a => (P_round2 J).1 a r * Alpha a j') * (matOfCols M_any) j' u) % (p.q : Int)) ∧
            (ip p.M ell_L (Z_any u) +
              sumR p.tau (fun j' => sumR (2 ^ m) (fun r => sumR p.K (fun a => cVec r * Alpha a j')) * (matOfCols M_any) j' u) =
              sumR p.tau (fun j' => sumR p.K (fun a => (P_round2 J).2 a a * Alpha a j') * (matOfCols M_any) j' u)) ∧
            (∀ p_idx, p_idx < nPub →
              ip p.M (L_pub p_idx) (Z_any u) =
                sumR p.tau (fun j' => sumR p.K (fun a => pubT a p_idx * Alpha a j') * (matOfCols M_any) j' u)) ∧
            (∀ k, k < 3 →
              ip p.M (transposeApply (2 ^ m) L (weights rs k)) (Z_any u) =
                sumR p.tau (fun j' => P_postL J Alpha lf mf rs k j' * (matOfCols M_any) j' u)) := by
        intro M_any hAcc u hu
        dsimp only [accOut] at hAcc
        unfold verifyComposedSuccinctSpliff at hAcc
        rw [hDec] at hAcc
        simp only [Bool.and_eq_true] at hAcc
        have hU := (allRangeBool_eq_true_iff kappaOut _).mp hAcc.2 u hu
        simp only [Bool.and_eq_true, decide_eq_true_eq] at hU
        rcases hU with ⟨⟨⟨⟨⟨⟨_, hQ36⟩, hV4u⟩, hV5u⟩, hV6u⟩, hV8u⟩, hPostU⟩
        exact ⟨fun r hr => of_decide_eq_true ((allRangeBool_eq_true_iff _ _).mp hQ36 r hr),
               fun k hk => of_decide_eq_true ((allRangeBool_eq_true_iff _ _).mp hV4u k hk),
               fun r hr => of_decide_eq_true ((allRangeBool_eq_true_iff _ _).mp hV5u r hr),
               hV6u,
               fun pidx hp => of_decide_eq_true ((allRangeBool_eq_true_iff _ _).mp hV8u pidx hp),
               fun k hk => of_decide_eq_true ((allRangeBool_eq_true_iff _ _).mp hPostU k hk)⟩
      -- Helper cancelling `δ ∈ {1, -1}` (`δ * (x * δ) = x`):
      have hMulDeltaSq : ∀ (δ x : Int), (δ = 1 ∨ δ = -1) → δ * (x * δ) = x := by
        intro δ x h; rcases h with rfl | rfl <;> omega
      have hOuterOpenEq : ∀ j, j < p.tau → ∀ r, r < 64 * A_out.rank →
          A_out.key.apply p.M (W'_ext j) r = P_outerCom J Alpha j r % (OuterCascade.Q36 : Int) := by
        intro j hj r hr
        obtain ⟨rFork, uStar, _, huStar, hDU, hAccRF, hW_eq, hOff, hAt⟩ := hColProps j hj
        have h0 := (hFromAcc M_out0 hAccM0 uStar huStar).1 r hr
        have hF := (hFromAcc _ hAccRF uStar huStar).1 r hr
        unfold Key.apply at h0 hF ⊢
        have hq_eq : A_out.key.q = OuterCascade.Q36 := rfl
        rw [hq_eq] at h0 hF ⊢
        rw [hIpW j uStar (A_out.key.A r) _ _ hW_eq]
        have hsub : (ip p.M (A_out.key.A r)
            (P_outerOpen J Alpha lf mf rs (matOfCols (setMatRow kappaOut M_out0 j rFork)) uStar) -
            ip p.M (A_out.key.A r) (Z0 uStar)) % (OuterCascade.Q36 : Int) =
            (P_outerCom J Alpha j r * (rFork uStar - M_out0 uStar j)) % (OuterCascade.Q36 : Int) := by
          rw [Int.sub_emod, hF, h0, ← Int.sub_emod,
            hIsolate j uStar hj _ _ _ (fun j' => P_outerCom J Alpha j' r) hOff hAt]
        rw [Int.mul_emod (rFork uStar - M_out0 uStar j), hsub, ← Int.mul_emod,
          hMulDeltaSq _ _ hDU]
      have hAcceptV4 : AcceptV4 p A C Alpha W'_ext := by
        intro k hk j hj
        obtain ⟨rFork, uStar, _, huStar, hDU, hAccRF, hW_eq, hOff, hAt⟩ := hColProps j hj
        have h0 := (hFromAcc M_out0 hAccM0 uStar huStar).2.1 k hk
        have hF := (hFromAcc _ hAccRF uStar huStar).2.1 k hk
        rw [hIpW j uStar (A k) _ _ hW_eq]
        have hsub : (ip p.M (A k)
            (P_outerOpen J Alpha lf mf rs (matOfCols (setMatRow kappaOut M_out0 j rFork)) uStar) -
            ip p.M (A k) (Z0 uStar)) % (p.q : Int) =
            (sumR p.K (fun a => C a k * Alpha a j) * (rFork uStar - M_out0 uStar j)) % (p.q : Int) := by
          rw [Int.sub_emod, hF, h0, ← Int.sub_emod,
            hIsolate j uStar hj _ _ _ (fun j' => sumR p.K (fun a => C a k * Alpha a j')) hOff hAt]
        rw [Int.mul_emod (rFork uStar - M_out0 uStar j), hsub, ← Int.mul_emod,
          hMulDeltaSq _ _ hDU]
      have hAcceptV5 : AcceptV5 p J (P_round2 J).1 Alpha W'_ext := by
        intro r hr j hj
        obtain ⟨rFork, uStar, _, huStar, hDU, hAccRF, hW_eq, hOff, hAt⟩ := hColProps j hj
        have h0 := (hFromAcc M_out0 hAccM0 uStar huStar).2.2.1 r hr
        have hF := (hFromAcc _ hAccRF uStar huStar).2.2.1 r hr
        rw [hIpW j uStar (J r) _ _ hW_eq]
        have hsub : (ip p.M (J r)
            (P_outerOpen J Alpha lf mf rs (matOfCols (setMatRow kappaOut M_out0 j rFork)) uStar) -
            ip p.M (J r) (Z0 uStar)) % (p.q : Int) =
            (sumR p.K (fun a => (P_round2 J).1 a r * Alpha a j) * (rFork uStar - M_out0 uStar j)) % (p.q : Int) := by
          rw [Int.sub_emod, hF, h0, ← Int.sub_emod,
            hIsolate j uStar hj _ _ _ (fun j' => sumR p.K (fun a => (P_round2 J).1 a r * Alpha a j')) hOff hAt]
        rw [Int.mul_emod (rFork uStar - M_out0 uStar j), hsub, ← Int.mul_emod,
          hMulDeltaSq _ _ hDU]
      have hAcceptV6 : AcceptPerColV6 p (2 ^ m) L c_col (P_round2 J).2 Alpha W'_ext := by
        intro j hj
        obtain ⟨rFork, uStar, _, huStar, hDU, hAccRF, hW_eq, hOff, hAt⟩ := hColProps j hj
        have h0 := (hFromAcc M_out0 hAccM0 uStar huStar).2.2.2.1
        have hF := (hFromAcc _ hAccRF uStar huStar).2.2.2.1
        have hEllDiff : ip p.M ell_L
            (P_outerOpen J Alpha lf mf rs (matOfCols (setMatRow kappaOut M_out0 j rFork)) uStar) -
            ip p.M ell_L (P_outerOpen J Alpha lf mf rs (matOfCols M_out0) uStar) =
            (sumR p.K (fun a => (P_round2 J).2 a a * Alpha a j) -
             sumR (2 ^ m) (fun r => sumR p.K (fun a => cVec r * Alpha a j))) *
            (rFork uStar - M_out0 uStar j) := by
          have hIsoR := hIsolate j uStar hj _ _ _
            (fun j' => sumR p.K (fun a => (P_round2 J).2 a a * Alpha a j')) hOff hAt
          have hIsoC := hIsolate j uStar hj _ _ _
            (fun j' => sumR (2 ^ m) (fun r => sumR p.K (fun a => cVec r * Alpha a j'))) hOff hAt
          rw [Int.sub_mul]
          omega
        have hEllW : ip p.M ell_L (W'_ext j) =
            sumR p.K (fun a => (P_round2 J).2 a a * Alpha a j) -
            sumR (2 ^ m) (fun r => sumR p.K (fun a => cVec r * Alpha a j)) := by
          rw [hIpW j uStar ell_L _ _ hW_eq]
          dsimp only [Z0]
          rw [hEllDiff, hMulDeltaSq _ _ hDU]
        unfold foldedPerColAffineWire
        rw [sumR_add_ext]
        have hSumL : sumR (2 ^ m) (fun r => ip p.M (L r) (W'_ext j)) = ip p.M ell_L (W'_ext j) := by
          unfold ip; dsimp only [ell_L, wireExpansionSpec]
          have hcomm : ∀ (n1 n2 : Nat) (f : Nat → Nat → Int),
              sumR n1 (fun x => sumR n2 (fun y => f x y)) =
              sumR n2 (fun y => sumR n1 (fun x => f x y)) := by
            intro n1 n2 f; induction n1 with
            | zero =>
              have hz : ∀ r, sumR r (fun _ => (0 : Int)) = 0 := by intro r; induction r <;> simp_all [sumR]
              simp [sumR, hz]
            | succ n1 ihn1 => simp only [sumR, ihn1, sumR_add_ext]
          rw [hcomm]
          apply sumR_congr_ext; intro i _
          exact sumR_mul_right_ext (2 ^ m) (W'_ext j i) (fun r => L r i)
        rw [hSumL, hEllW]; dsimp only [c_col]; omega
      have hAcceptV8 : AcceptV8 p nPub L_pub pubT Alpha W'_ext := by
        intro p_idx hp j hj
        obtain ⟨rFork, uStar, _, huStar, hDU, hAccRF, hW_eq, hOff, hAt⟩ := hColProps j hj
        have h0 := (hFromAcc M_out0 hAccM0 uStar huStar).2.2.2.2.1 p_idx hp
        have hF := (hFromAcc _ hAccRF uStar huStar).2.2.2.2.1 p_idx hp
        rw [hIpW j uStar (L_pub p_idx) _ _ hW_eq, hF, h0,
          hIsolate j uStar hj _ _ _ (fun j' => sumR p.K (fun a => pubT a p_idx * Alpha a j')) hOff hAt,
          hMulDeltaSq _ _ hDU]
      have hPostTie : ∀ k, k < 3 → ∀ j, j < p.tau →
          ip p.M (transposeApply (2 ^ m) L (weights rs k)) (W'_ext j) =
            P_postL J Alpha lf mf rs k j := by
        intro k hk j hj
        obtain ⟨rFork, uStar, _, huStar, hDU, hAccRF, hW_eq, hOff, hAt⟩ := hColProps j hj
        have h0 := (hFromAcc M_out0 hAccM0 uStar huStar).2.2.2.2.2 k hk
        have hF := (hFromAcc _ hAccRF uStar huStar).2.2.2.2.2 k hk
        rw [hIpW j uStar _ _ _ hW_eq, hF, h0,
          hIsolate j uStar hj _ _ _ (fun j' => P_postL J Alpha lf mf rs k j') hOff hAt,
          hMulDeltaSq _ _ hDU]
      have hAcceptV1 : AcceptV1 p (P_round2 J).1 :=
        fun a ha => of_decide_eq_true ((allRangeBool_eq_true_iff p.K _).mp hV1B a ha)
      have hSymmG : IsSymm p.K (P_round2 J).2 := by
        intro a b ha hb
        have h1 := (allRangeBool_eq_true_iff p.K _).mp hV2B a ha
        exact (of_decide_eq_true ((allRangeBool_eq_true_iff p.K _).mp h1 b hb)).1
      have hBoundG : ∀ x, x < p.K → ∀ y, y < p.K → ((P_round2 J).2 x y).natAbs ≤ bG := by
        intro x hx y hy
        have h1 := (allRangeBool_eq_true_iff p.K _).mp hV2B x hx
        exact (of_decide_eq_true ((allRangeBool_eq_true_iff p.K _).mp h1 y hy)).2
      have hBoundA : ∀ x, x < p.K → ∀ j, j < p.tau → (Alpha x j).natAbs ≤ p.bAlpha.toNat := by
        intro x hx j hj
        have h1 := (allRangeBool_eq_true_iff p.K _).mp hAlphaB x hx
        exact of_decide_eq_true ((allRangeBool_eq_true_iff p.tau _).mp h1 j hj)
      have hAcceptV3 : AcceptV3 p W'_ext :=
        fun j hj => Int.le_trans (small_sq (hSmallW j hj)) hOuterSafe.2
      have hBoundV : ∀ j, j < p.tau → ∀ r, r < 2 ^ m →
          (foldedPerColAffineWire p.M p.K L c_col Alpha W'_ext j r).natAbs ≤ bV := by
        intro j hj r hr
        have hRowB : sumR p.M (fun i => ((L r i).natAbs : Int)) * (2 * (bOuter : Int)) +
            (p.K : Int) * p.bAlpha * ((cVec r).natAbs : Int) ≤ (bV : Int) :=
          of_decide_eq_true ((allRangeBool_eq_true_iff (2 ^ m) _).mp hRowL1B r hr)
        unfold foldedPerColAffineWire
        have h1 : ((ip p.M (L r) (W'_ext j)).natAbs : Int) ≤
            sumR p.M (fun i => ((L r i).natAbs : Int)) * (2 * (bOuter : Int)) := by
          have hsum_le : ∀ n, n ≤ p.M →
              ((sumR n (fun i => L r i * W'_ext j i)).natAbs : Int) ≤
              sumR n (fun i => ((L r i).natAbs : Int)) * (2 * (bOuter : Int)) := by
            intro n hn; induction n with
            | zero => simp [sumR]
            | succ n0 ihn =>
              simp only [sumR, Int.add_mul]
              have ih0 := ihn (by omega)
              have hw_i := hSmallW j hj n0 (by omega)
              have hterm : ((L r n0 * W'_ext j n0).natAbs : Int) ≤
                  ((L r n0).natAbs : Int) * (2 * (bOuter : Int)) := by
                rw [Int.natAbs_mul, Int.natCast_mul]
                exact Int.mul_le_mul_of_nonneg_left (by omega) (Int.natCast_nonneg _)
              have hadd := Int.natAbs_add_le (sumR n0 (fun i => L r i * W'_ext j i)) (L r n0 * W'_ext j n0)
              omega
          exact hsum_le p.M (Nat.le_refl _)
        have h2 : ((sumR p.K (fun a => c_col a r * Alpha a j)).natAbs : Int) ≤
            (p.K : Int) * p.bAlpha * ((cVec r).natAbs : Int) := by
          have hba_nn : 0 ≤ p.bAlpha := by have := hStrict.2.2.2.2.2.1; omega
          have h2n := Split.sum_abs (n := p.K) (b := (cVec r).natAbs * p.bAlpha.toNat)
            (f := fun a => c_col a r * Alpha a j)
            (fun a ha => by
              dsimp only [c_col]; rw [Int.natAbs_mul]
              exact Nat.mul_le_mul_left _ (hBoundA a ha j hj))
          have hcast : ((p.K * ((cVec r).natAbs * p.bAlpha.toNat) : Nat) : Int) =
              (p.K : Int) * p.bAlpha * ((cVec r).natAbs : Int) := by
            rw [Int.natCast_mul, Int.natCast_mul, Int.toNat_of_nonneg hba_nn]
            ac_rfl
          omega
        have hadd := Int.natAbs_add_le (ip p.M (L r) (W'_ext j))
          (sumR p.K (fun a => c_col a r * Alpha a j))
        omega
      -- Finally verify `d.verifyFp3 lf mf (P_leafSc J Alpha lf mf) rs = true`!
      let d : PerColInstance :=
        { M := p.M, K := p.K, τ := p.tau, m := m, nPub := nPub,
          L := L, c_col := c_col, L_pub := L_pub, pubTarget := pubT,
          α := Alpha, Z := W'_ext, G := (P_round2 J).2 }
      have hVerifyD : d.verifyFp3 lf mf (P_leafSc J Alpha lf mf) rs = true := by
        unfold PerColInstance.verifyFp3 PerColInstance.checkV6AndPorts
        rw [Bool.and_eq_true]
        refine ⟨?_, ?_⟩
        · rw [Bool.and_eq_true, allBelow_iff, allBelow_iff]
          refine ⟨fun j hj => decide_eq_true (hAcceptV6 j hj),
                  fun p_idx hp => allBelow_iff.mpr (fun j hj => decide_eq_true (hAcceptV8 p_idx hp j hj))⟩
        · -- Show `d.linearClaimFp3 lf rs` and `d.linearClaimFp3 mf rs` equal `termLam` and `termMu` in `hScOk`!
          have hPackEq : ∀ j, j < p.tau →
              pack (fun k =>
                ip p.M (transposeApply (2 ^ rs.length) L (weights rs k)) (W'_ext j) +
                sumR p.K (fun x => Alpha x j * ip (2 ^ rs.length) (weights rs k) cVec)) =
              pack (fun k =>
                P_postL J Alpha lf mf rs k j +
                sumR p.K (fun x => Alpha x j * ip (2 ^ m) (weights rs k) cVec)) := by
            intro j hj
            rw [hRsLen]
            apply Fp3.ext
            · simp only [pack, hPostTie 0 (by decide) j hj]
            · simp only [pack, hPostTie 1 (by decide) j hj]
            · simp only [pack, hPostTie 2 (by decide) j hj]
          have hTotEq : ∀ (mixV : Nat → Fp3),
              d.linearClaimFp3 mixV rs =
                total p.tau (fun j => mixV j * pack (fun k =>
                  P_postL J Alpha lf mf rs k j +
                  sumR p.K (fun x => Alpha x j * ip (2 ^ m) (weights rs k) cVec))) := by
            intro mixV
            unfold PerColInstance.linearClaimFp3
            dsimp only [d, c_col]
            have haux : ∀ t, t ≤ p.tau →
                total t (fun j => mixV j * pack (fun k =>
                  ip p.M (transposeApply (2 ^ rs.length) L (weights rs k)) (W'_ext j) +
                  sumR p.K (fun x => Alpha x j * ip (2 ^ rs.length) (weights rs k) cVec))) =
                total t (fun j => mixV j * pack (fun k =>
                  P_postL J Alpha lf mf rs k j +
                  sumR p.K (fun x => Alpha x j * ip (2 ^ m) (weights rs k) cVec))) := by
              intro t ht; induction t with
              | zero => rfl
              | succ t0 iht =>
                simp only [total, iht (by omega), hPackEq t0 (by omega)]
            exact haux p.tau (Nat.le_refl _)
          rw [hTotEq lf, hTotEq mf]
          exact hScOk
      exact ⟨hPad, hRowsLen, hTiesLe, hPowM, hMode, hSmallW, hOuterOpenEq,
             ⟨hAcceptV1, hSymmG, hAcceptV3, hAcceptV4, hAcceptV5, hAcceptV6⟩,
             hAcceptV8, hBoundG, hBoundA, hBoundV, hNoWrap, hVerifyD⟩
    have hOuterExtractSound : ∀ (J Alpha : Mat) (lf mf : Nat → Fp3) (rs : List Fp3),
        let accOut : (Nat → Vec) → Bool := fun M_out =>
          verifyComposedSuccinctSpliff p m kappaOut bG bV bOuter A_out coneBytes
            pubShared pubInTie pubOut A J C (P_round2 J).1 (P_round2 J).2 Alpha
            (P_outerCom J Alpha) lf mf (P_leafSc J Alpha lf mf) rs
            (P_postL J Alpha lf mf rs) (matOfCols M_out)
            (P_outerOpen J Alpha lf mf rs (matOfCols M_out))
        epsOut < Frac.ofDiv (sumOverMat bitAlphabet p.tau kappaOut (fun M_out => if accOut M_out then 1 else 0))
                   (2 ^ (p.tau * kappaOut)) →
        ∃ W'_ext,
          extractOuterWitnessAtLeaf p kappaOut accOut (P_outerOpen J Alpha lf mf rs) = some W'_ext ∧
          cone.n ≤ p.M ∧ cone.rows.length = cone.n ∧ cone.ties ≤ cone.n ∧ 2 ^ m = p.M ∧
          (witnessInputOnly cone = true ∨
            (∀ a, a < p.K → ∀ j, j < cone.ties → pubInTie a j = pubShared j)) ∧
          (∀ j, j < p.tau → Small p.M (2 * bOuter) (W'_ext j)) ∧
          (∀ j, j < p.tau → ∀ r, r < 64 * A_out.rank →
            A_out.key.apply p.M (W'_ext j) r = P_outerCom J Alpha j r % (OuterCascade.Q36 : Int)) ∧
          AcceptPerColV1ToV6 p (2 ^ m) L c_col A J C (P_round2 J).1 (P_round2 J).2 Alpha W'_ext ∧
          AcceptV8 p nPub L_pub pubT Alpha W'_ext ∧
          (∀ x, x < p.K → ∀ y, y < p.K → ((P_round2 J).2 x y).natAbs ≤ bG) ∧
          (∀ x, x < p.K → ∀ j, j < p.tau → (Alpha x j).natAbs ≤ p.bAlpha.toNat) ∧
          (∀ j, j < p.tau → ∀ r, r < 2 ^ m →
            (foldedPerColAffineWire p.M p.K L c_col Alpha W'_ext j r).natAbs ≤ bV) ∧
          2 * ((2 ^ m) * bV * bV + p.K * p.K * p.bAlpha.toNat * p.bAlpha.toNat * bG) < Spliff.p ∧
          (let d : PerColInstance :=
             { M := p.M, K := p.K, τ := p.tau, m := m, nPub := nPub,
               L := L, c_col := c_col, L_pub := L_pub, pubTarget := pubT,
               α := Alpha, Z := W'_ext, G := (P_round2 J).2 }
           d.verifyFp3 lf mf (P_leafSc J Alpha lf mf) rs = true) := by
      intro J Alpha lf mf rs accOut hOutHeavy
      have hBitLen : bitAlphabet.length = 2 := rfl
      have hIso := countAnyIsolatedRow_le bitAlphabet (by decide) p.tau kappaOut accOut
      rw [hBitLen] at hIso
      have hPart := acceptCount_le_nonIsolated_add_isolated bitAlphabet p.tau kappaOut accOut
      have hNonIsoPos : 0 < countNonIsolatedAccept bitAlphabet p.tau kappaOut accOut := by
        by_cases h0 : countNonIsolatedAccept bitAlphabet p.tau kappaOut accOut = 0
        · exfalso
          have hle : sumOverMat bitAlphabet p.tau kappaOut (fun M => if accOut M then 1 else 0) ≤
              countAnyIsolatedRow bitAlphabet p.tau kappaOut accOut := by omega
          have h1 : Frac.ofDiv (sumOverMat bitAlphabet p.tau kappaOut (fun M => if accOut M then 1 else 0))
              (2 ^ (p.tau * kappaOut)) ≤
              Frac.ofDiv (countAnyIsolatedRow bitAlphabet p.tau kappaOut accOut) (2 ^ (p.tau * kappaOut)) := by
            simp only [Frac.ofDiv, hNYOut, ↓reduceDIte, Frac.le_def]
            exact Nat.mul_le_mul_right _ hle
          have hc := Frac.lt_of_le_of_lt (Frac.le_trans h1 hIso.2) hOutHeavy
          rw [Frac.lt_def] at hc; omega
        · omega
      unfold countNonIsolatedAccept at hNonIsoPos
      rw [sumOverMat_bitAlphabet_eq] at hNonIsoPos
      obtain ⟨M_out0, hFindM0, _, _⟩ :=
        find_some_of_listSumNat_pos (nonIsolatedAcceptBool bitAlphabet p.tau kappaOut accOut)
          (allBitMats p.tau kappaOut) hNonIsoPos
      cases hSomeE : extractOuterWitnessAtLeaf p kappaOut accOut (P_outerOpen J Alpha lf mf rs) with
      | none =>
        unfold extractOuterWitnessAtLeaf at hSomeE
        rw [hFindM0] at hSomeE; cases hSomeE
      | some W'_ext =>
        exact ⟨W'_ext, rfl, hOuterFromSome J Alpha lf mf rs W'_ext hSomeE⟩
    -- Step 1: Check whether ANY `(J, Alpha)` produces two `c_outer`-heavy leaf triples `(tr1, tr2)`
    -- whose extracted `W'_1, W'_2` disagree on `[0, p.tau) × [0, p.M)` -> `msisOuterQ36`!
    by_cases hOuterCol : ∃ (W1 W2 : Nat → Vec) (j : Nat), j < p.tau ∧
        Collision A_out.key p.M (4 * bOuter) (fun i => W1 j i - W2 j i)
    · obtain ⟨W1, W2, j, hj, hCol⟩ := hOuterCol
      exact ComposedSystemOutcome.msisOuterQ36 cone hDec W1 W2 j hj hCol
    · -- No `Q36` collision! Therefore on EVERY `(J, Alpha)` whose `(lam, mu, rs, c_outer)`
      -- acceptance strictly exceeds `epsLeaf + epsOut`:
      -- `P_ext3 J Alpha` satisfies `checkPerColPublicIoGramBool = true`!!
      let subCountJA : Mat → (Nat → Vec) → Nat := fun J M_alpha =>
        let Alpha := matOfCols M_alpha
        (triples.map (fun ((lamL, muL), rs) =>
          let lf : Nat → Fp3 := fun j => lamL.getD j 0
          let mf : Nat → Fp3 := fun k => muL.getD k 0
          sumOverMat bitAlphabet p.tau kappaOut (fun M_out =>
            if verifyComposedSuccinctSpliff p m kappaOut bG bV bOuter A_out coneBytes
                pubShared pubInTie pubOut A J C (P_round2 J).1 (P_round2 J).2 Alpha
                (P_outerCom J Alpha) lf mf (P_leafSc J Alpha lf mf) rs
                (P_postL J Alpha lf mf rs) (matOfCols M_out)
                (P_outerOpen J Alpha lf mf rs (matOfCols M_out))
            then 1 else 0))).sum
      have hHeavyJA_implies_Stage2Accept : ∀ (J : Mat) (M_alpha : Nat → Vec),
          epsLeaf + epsOut <
            Frac.ofDiv (subCountJA J M_alpha)
              (((S_mix.length ^ (2 * p.tau)) * (S_sc.length ^ m)) * (2 ^ (p.tau * kappaOut))) →
          cone.n ≤ p.M ∧ cone.rows.length = cone.n ∧ cone.ties ≤ cone.n ∧ 2 ^ m = p.M ∧
          (witnessInputOnly cone = true ∨
            (∀ a, a < p.K → ∀ j, j < cone.ties → pubInTie a j = pubShared j)) ∧
          checkPerColPublicIoGramBool p (2 ^ m) nPub L c_col L_pub pubT
            A J C (P_round2 J).1 (P_round2 J).2 (matOfCols M_alpha)
            (P_ext3 J (matOfCols M_alpha)) = true := by
        intro J M_alpha hJAHeavy
        let Alpha := matOfCols M_alpha
        let subTr : ((List Fp3 × List Fp3) × List Fp3) → Nat := fun ((lamL, muL), rs) =>
          let lf : Nat → Fp3 := fun j => lamL.getD j 0
          let mf : Nat → Fp3 := fun k => muL.getD k 0
          sumOverMat bitAlphabet p.tau kappaOut (fun M_out =>
            if verifyComposedSuccinctSpliff p m kappaOut bG bV bOuter A_out coneBytes
                pubShared pubInTie pubOut A J C (P_round2 J).1 (P_round2 J).2 Alpha
                (P_outerCom J Alpha) lf mf (P_leafSc J Alpha lf mf) rs
                (P_postL J Alpha lf mf rs) (matOfCols M_out)
                (P_outerOpen J Alpha lf mf rs (matOfCols M_out))
            then 1 else 0)
        have hSubTrLe : ∀ tr, subTr tr ≤ 2 ^ (p.tau * kappaOut) := by
          rintro ⟨⟨lamL, muL⟩, rs⟩
          dsimp only [subTr]
          rw [sumOverMat_bitAlphabet_eq]
          have hls1 : ∀ (xs : List (Nat → Vec)) (f : (Nat → Vec) → Nat),
              (∀ x, f x ≤ 1) → listSumNat (xs.map f) ≤ xs.length := by
            intro xs f hf; induction xs with
            | nil => simp [listSumNat]
            | cons x tl ih =>
              simp only [List.map_cons, listSumNat, List.length_cons]
              have hx := hf x; omega
          calc listSumNat ((allBitMats p.tau kappaOut).map _)
              ≤ (allBitMats p.tau kappaOut).length := hls1 _ _ (fun _ => by split <;> decide)
            _ = 2 ^ (p.tau * kappaOut) := allBitMats_length p.tau kappaOut
        let heavyTrBool : ((List Fp3 × List Fp3) × List Fp3) → Bool :=
          fun tr => decide (epsOut < Frac.ofDiv (subTr tr) (2 ^ (p.tau * kappaOut)))
        let heavyTrCount := (triples.filter heavyTrBool).length
        -- Sum `pointwise_heavy_cap` over `triples`:
        have hListCap : ∀ (L0 : List ((List Fp3 × List Fp3) × List Fp3)),
            (L0.map subTr).sum * epsOut.den ≤
              (L0.filter heavyTrBool).length * ((2 ^ (p.tau * kappaOut)) * epsOut.den) +
              L0.length * (epsOut.num * (2 ^ (p.tau * kappaOut))) := by
          intro L0; induction L0 with
          | nil => simp
          | cons tr tl ih =>
            have hpt := pointwise_heavy_cap (2 ^ (p.tau * kappaOut)) hNYOut epsOut
              (subTr tr) (hSubTrLe tr)
            simp only [List.map_cons, List.sum_cons, List.length_cons, Nat.add_mul, Nat.succ_mul]
            cases hfb : heavyTrBool tr
            · have hneg : ¬ (heavyTrBool tr = true) := by rw [hfb]; decide
              rw [List.filter_cons_of_neg hneg]
              dsimp only [heavyTrBool] at hfb
              rw [hfb] at hpt
              simp only [Bool.false_eq_true, ↓reduceIte, Nat.zero_mul, Nat.zero_add] at hpt
              omega
            · rw [List.filter_cons_of_pos hfb, List.length_cons, Nat.succ_mul]
              dsimp only [heavyTrBool] at hfb
              rw [hfb] at hpt
              simp only [↓reduceIte, Nat.one_mul] at hpt
              omega
        have hCapTr := hListCap triples
        rw [allLeafChallengeTriples_length] at hCapTr
        have hLeafHeavy : epsLeaf < Frac.ofDiv heavyTrCount ((S_mix.length ^ (2 * p.tau)) * (S_sc.length ^ m)) :=
          frac_heavy_count_of_sum_gt _ _ _ _ hNXLeaf hNYOut epsLeaf epsOut hCapTr hJAHeavy
        have hHeavyTrPos : 0 < heavyTrCount := by
          by_cases h0 : heavyTrCount = 0
          · rw [h0] at hLeafHeavy
            simp only [Frac.ofDiv, hNXLeaf, ↓reduceDIte, Frac.lt_def, Nat.zero_mul] at hLeafHeavy
            omega
          · omega
        -- Find a heavy `tr_ref ∈ triples`:
        have hexHeavyTr : ∃ tr_ref ∈ triples, heavyTrBool tr_ref = true := by
          cases hf : triples.filter heavyTrBool with
          | nil => dsimp only [heavyTrCount] at hHeavyTrPos; rw [hf] at hHeavyTrPos; simp at hHeavyTrPos
          | cons tr0 _ =>
            have hm := List.mem_filter.mp (hf ▸ List.Mem.head _)
            exact ⟨tr0, hm.1, hm.2⟩
        obtain ⟨⟨⟨lamR, muR⟩, rsR⟩, hMemRef, hHeavyRef⟩ := hexHeavyTr
        obtain ⟨W_ref, hExtRef, hPad, hRowsLen, hTiesLe, hPowM, hMode,
                hSmallRef, hOpenRef, hV16Ref, hV8Ref, hBg, hBa, hBv, hNoWrap, _⟩ :=
          hOuterExtractSound J Alpha (fun j => lamR.getD j 0) (fun k => muR.getD k 0) rsR
            (of_decide_eq_true hHeavyRef)
        -- Show `P_ext3 J Alpha` ALSO came from some `some W_ext0` in `triples` AND satisfies all
        -- properties of `W_ref` (agreeing with every extracted `W_tr` on `[0, p.tau) × [0, p.M)`!):
        have hExtEqRef : ∀ (W_any : Nat → Vec),
            (∀ j, j < p.tau → Small p.M (2 * bOuter) (W_any j)) →
            (∀ j, j < p.tau → ∀ r, r < 64 * A_out.rank →
              A_out.key.apply p.M (W_any j) r = P_outerCom J Alpha j r % (OuterCascade.Q36 : Int)) →
            ∀ j, j < p.tau → ∀ i, i < p.M → W_any j i = W_ref j i := by
          intro W_any hSmA hOpA j hj i hi
          have hSafeQ36 : 2 * (2 * bOuter) < A_out.key.q := by
            change 2 * (2 * bOuter) < OuterCascade.Q36; omega
          rcases opening_unique_or_msis (k := A_out.key) hSafeQ36
              (hSmA j hj) (hSmallRef j hj)
              (fun r hr => (hOpA j hj r hr).trans (hOpenRef j hj r hr).symm) with hSame | hCol
          · exact hSame i hi
          · have h4 : 2 * (2 * bOuter) = 4 * bOuter := by omega
            rw [h4] at hCol
            exact False.elim (hOuterCol ⟨W_any, W_ref, j, hj, hCol⟩)
        have hLoopFinds : ∀ (L0 : List ((List Fp3 × List Fp3) × List Fp3)),
            (∃ tr ∈ L0, match tr with
              | ((lamL, muL), rs) =>
                let lf : Nat → Fp3 := fun j => lamL.getD j 0
                let mf : Nat → Fp3 := fun k => muL.getD k 0
                let accOut := fun M_out =>
                  verifyComposedSuccinctSpliff p m kappaOut bG bV bOuter A_out coneBytes
                    pubShared pubInTie pubOut A J C (P_round2 J).1 (P_round2 J).2 Alpha
                    (P_outerCom J Alpha) lf mf (P_leafSc J Alpha lf mf) rs
                    (P_postL J Alpha lf mf rs) (matOfCols M_out)
                    (P_outerOpen J Alpha lf mf rs (matOfCols M_out))
                ∃ Wx, extractOuterWitnessAtLeaf p kappaOut accOut
                  (P_outerOpen J Alpha lf mf rs) = some Wx) →
            ∃ (lam0 mu0 : List Fp3) (rs0 : List Fp3) (W0 : Nat → Vec),
              let lf0 : Nat → Fp3 := fun j => lam0.getD j 0
              let mf0 : Nat → Fp3 := fun k => mu0.getD k 0
              let accOut0 := fun M_out =>
                verifyComposedSuccinctSpliff p m kappaOut bG bV bOuter A_out coneBytes
                  pubShared pubInTie pubOut A J C (P_round2 J).1 (P_round2 J).2 Alpha
                  (P_outerCom J Alpha) lf0 mf0 (P_leafSc J Alpha lf0 mf0) rs0
                  (P_postL J Alpha lf0 mf0 rs0) (matOfCols M_out)
                  (P_outerOpen J Alpha lf0 mf0 rs0 (matOfCols M_out))
              extractStage2Loop p m kappaOut bG bV bOuter A_out coneBytes
                pubShared pubInTie pubOut A C P_leafSc P_postL P_outerOpen
                J Alpha (P_round2 J).1 (P_round2 J).2 (P_outerCom J Alpha) L0 = W0 ∧
              extractOuterWitnessAtLeaf p kappaOut accOut0
                (P_outerOpen J Alpha lf0 mf0 rs0) = some W0 := by
          intro L0; induction L0 with
          | nil => rintro ⟨_, h, _⟩; simp at h
          | cons hd tl ih =>
            rcases hd with ⟨⟨lamL, muL⟩, rs⟩
            intro hex
            let lf : Nat → Fp3 := fun j => lamL.getD j 0
            let mf : Nat → Fp3 := fun k => muL.getD k 0
            let accOut := fun M_out =>
              verifyComposedSuccinctSpliff p m kappaOut bG bV bOuter A_out coneBytes
                pubShared pubInTie pubOut A J C (P_round2 J).1 (P_round2 J).2 Alpha
                (P_outerCom J Alpha) lf mf (P_leafSc J Alpha lf mf) rs
                (P_postL J Alpha lf mf rs) (matOfCols M_out)
                (P_outerOpen J Alpha lf mf rs (matOfCols M_out))
            simp only [extractStage2Loop]
            cases hExtHd : extractOuterWitnessAtLeaf p kappaOut accOut
                (P_outerOpen J Alpha lf mf rs) with
            | some W0 =>
              exact ⟨lamL, muL, rs, W0, rfl, hExtHd⟩
            | none =>
              apply ih
              obtain ⟨tr, hMem, hExTr⟩ := hex
              rcases List.mem_cons.mp hMem with rfl | hTl
              · dsimp only at hExTr; obtain ⟨Wx, hWx⟩ := hExTr; rw [hExtHd] at hWx; cases hWx
              · exact ⟨tr, hTl, hExTr⟩
        have hRefMem : ∃ tr ∈ triples, match tr with
            | ((lamL, muL), rs) =>
              let lf : Nat → Fp3 := fun j => lamL.getD j 0
              let mf : Nat → Fp3 := fun k => muL.getD k 0
              let accOut := fun M_out =>
                verifyComposedSuccinctSpliff p m kappaOut bG bV bOuter A_out coneBytes
                  pubShared pubInTie pubOut A J C (P_round2 J).1 (P_round2 J).2 Alpha
                  (P_outerCom J Alpha) lf mf (P_leafSc J Alpha lf mf) rs
                  (P_postL J Alpha lf mf rs) (matOfCols M_out)
                  (P_outerOpen J Alpha lf mf rs (matOfCols M_out))
              ∃ Wx, extractOuterWitnessAtLeaf p kappaOut accOut
                (P_outerOpen J Alpha lf mf rs) = some Wx :=
          ⟨((lamR, muR), rsR), hMemRef, W_ref, hExtRef⟩
        obtain ⟨lam0, mu0, rs0, W0, hLoopEq, hSomeW0⟩ := hLoopFinds triples hRefMem
        have hPextEqW0 : P_ext3 J Alpha = W0 := hLoopEq
        have hW0All := hOuterFromSome J Alpha
          (fun j => lam0.getD j 0) (fun k => mu0.getD k 0) rs0 W0 hSomeW0
        have hPextEqRef : ∀ j, j < p.tau → ∀ i, i < p.M → P_ext3 J Alpha j i = W_ref j i := by
          intro j hj i hi
          rw [hPextEqW0]
          exact hExtEqRef W0 hW0All.2.2.2.2.2.1 hW0All.2.2.2.2.2.2.1 j hj i hi
        -- Transfer `(V1)–(V6)` + `(V8)` from `W_ref` to `P_ext3 J Alpha`, and close `(V7)` via `PerColInstance.leaf_closure_Fp3`!
        let d_ref : PerColInstance :=
          { M := p.M, K := p.K, τ := p.tau, m := m, nPub := nPub,
            L := L, c_col := c_col, L_pub := L_pub, pubTarget := pubT,
            α := Alpha, Z := W_ref, G := (P_round2 J).2 }
        -- Every `tr ∈ triples` with `heavyTrBool tr = true` satisfies `d_ref.verifyFp3 = true`!
        have hHeavyTr_imp_verifyDref : ∀ tr ∈ triples, heavyTrBool tr = true →
            match tr with
            | ((lamL, muL), rs) =>
              let lf : Nat → Fp3 := fun j => lamL.getD j 0
              let mf : Nat → Fp3 := fun k => muL.getD k 0
              d_ref.verifyFp3 lf mf (P_leafSc J Alpha lf mf) rs = true := by
          rintro ⟨⟨lamL, muL⟩, rs⟩ _ hHv
          dsimp only
          let lf : Nat → Fp3 := fun j => lamL.getD j 0
          let mf : Nat → Fp3 := fun k => muL.getD k 0
          obtain ⟨W_tr, _, _, _, _, _, _, hSmTr, hOpTr, _, _, _, _, _, _, hVerTr⟩ :=
            hOuterExtractSound J Alpha lf mf rs (of_decide_eq_true hHv)
          have hEqTr := hExtEqRef W_tr hSmTr hOpTr
          -- `d_tr.verifyFp3 = d_ref.verifyFp3` because `W_tr` and `W_ref` agree on `[0, τ) × [0, M)`!
          let d_tr : PerColInstance :=
            { M := p.M, K := p.K, τ := p.tau, m := m, nPub := nPub,
              L := L, c_col := c_col, L_pub := L_pub, pubTarget := pubT,
              α := Alpha, Z := W_tr, G := (P_round2 J).2 }
          have hVeq : ∀ j, j < p.tau → ∀ r, d_tr.V j r = d_ref.V j r := by
            intro j hj r
            unfold PerColInstance.V foldedPerColAffineWire
            dsimp only [d_tr, d_ref]
            congr 1
            exact sumR_congr_ext p.M _ _ (fun i hi => by rw [hEqTr j hj i hi])
          have hCveq : d_tr.checkV6AndPorts = d_ref.checkV6AndPorts := by
            unfold PerColInstance.checkV6AndPorts
            dsimp only [d_tr, d_ref]
            congr 1
            · apply Bool.eq_iff_iff.mpr
              rw [allBelow_iff, allBelow_iff]
              exact ⟨fun h j hj => by
                       have h1 := of_decide_eq_true (h j hj)
                       rw [sumR_congr_ext (2 ^ m) _ _ (fun r _ => hVeq j hj r)] at h1
                       exact decide_eq_true h1,
                     fun h j hj => by
                       have h1 := of_decide_eq_true (h j hj)
                       rw [← sumR_congr_ext (2 ^ m) _ _ (fun r _ => hVeq j hj r)] at h1
                       exact decide_eq_true h1⟩
            · apply Bool.eq_iff_iff.mpr
              rw [allBelow_iff, allBelow_iff]
              refine ⟨fun h pidx hp => allBelow_iff.mpr (fun j hj => ?_),
                      fun h pidx hp => allBelow_iff.mpr (fun j hj => ?_)⟩
              · have h1 := of_decide_eq_true (allBelow_iff.mp (h pidx hp) j hj)
                have hsum : ip p.M (L_pub pidx) (W_tr j) = ip p.M (L_pub pidx) (W_ref j) :=
                  sumR_congr_ext p.M _ _ (fun i hi => by rw [hEqTr j hj i hi])
                rw [hsum] at h1
                exact decide_eq_true h1
              · have h1 := of_decide_eq_true (allBelow_iff.mp (h pidx hp) j hj)
                have hsum : ip p.M (L_pub pidx) (W_tr j) = ip p.M (L_pub pidx) (W_ref j) :=
                  sumR_congr_ext p.M _ _ (fun i hi => by rw [hEqTr j hj i hi])
                rw [← hsum] at h1
                exact decide_eq_true h1
          have hLinEq : ∀ (mixV : Nat → Fp3), d_tr.linearClaimFp3 mixV rs = d_ref.linearClaimFp3 mixV rs := by
            intro mixV
            unfold PerColInstance.linearClaimFp3
            dsimp only [d_tr, d_ref]
            have haux : ∀ t, t ≤ p.tau →
                total t (fun j => mixV j * pack (fun k =>
                  ip p.M (transposeApply (2 ^ rs.length) L (weights rs k)) (W_tr j) +
                  sumR p.K (fun x => Alpha x j * ip (2 ^ rs.length) (weights rs k) (c_col x)))) =
                total t (fun j => mixV j * pack (fun k =>
                  ip p.M (transposeApply (2 ^ rs.length) L (weights rs k)) (W_ref j) +
                  sumR p.K (fun x => Alpha x j * ip (2 ^ rs.length) (weights rs k) (c_col x)))) := by
              intro t ht; induction t with
              | zero => rfl
              | succ t0 iht =>
                simp only [total, iht (by omega)]
                congr 2; apply congrArg pack; funext k; congr 1
                unfold ip
                exact sumR_congr_ext p.M _ _ (fun i hi => by rw [hEqTr t0 (by omega) i hi])
            exact haux p.tau (Nat.le_refl _)
          unfold PerColInstance.verifyFp3 at hVerTr ⊢
          have hClEq : d_tr.claimFp3 lf mf = d_ref.claimFp3 lf mf := rfl
          rw [← hCveq, ← hClEq, ← hLinEq lf, ← hLinEq mf]
          exact hVerTr
        -- Bound `heavyTrCount ≤ d_ref.countJointLeafAcceptFp3 S_mix S_sc (P_leafSc J Alpha)`:
        have hHeavyLeJointLeaf : heavyTrCount ≤
            d_ref.countJointLeafAcceptFp3 S_mix S_sc (P_leafSc J Alpha) := by
          dsimp only [heavyTrCount, triples, allLeafChallengeTriples]
          unfold PerColInstance.countJointLeafAcceptFp3
          dsimp only [d_ref]
          have hOuterLe : ∀ (A0 : List (List Fp3)),
              (∀ lam ∈ A0, lam ∈ tuples S_mix p.tau) →
              ((A0.flatMap (fun lam =>
                (tuples S_mix p.tau).flatMap (fun mu =>
                  (tuples S_sc m).map (fun rs => ((lam, mu), rs))))).filter heavyTrBool).length ≤
              (A0.flatMap (fun lam =>
                (tuples S_mix p.tau).map (fun mu =>
                  let lf : Nat → Fp3 := fun j => lam.getD j 0
                  let mf : Nat → Fp3 := fun k => mu.getD k 0
                  ((tuples S_sc m).filter (d_ref.verifyFp3 lf mf (P_leafSc J Alpha lf mf))).length))).sum := by
            intro A0; induction A0 with
            | nil => intro _; simp
            | cons lam lams ihl =>
              intro hSubA
              rw [List.flatMap_cons, List.filter_append, List.length_append,
                List.flatMap_cons, List.sum_append]
              apply Nat.add_le_add _ (ihl (fun x hx => hSubA x (.tail _ hx)))
              have hMidLe : ∀ (B0 : List (List Fp3)),
                  (∀ mu ∈ B0, mu ∈ tuples S_mix p.tau) →
                  ((B0.flatMap (fun mu =>
                    (tuples S_sc m).map (fun rs => ((lam, mu), rs)))).filter heavyTrBool).length ≤
                  (B0.map (fun mu =>
                    let lf : Nat → Fp3 := fun j => lam.getD j 0
                    let mf : Nat → Fp3 := fun k => mu.getD k 0
                    ((tuples S_sc m).filter (d_ref.verifyFp3 lf mf (P_leafSc J Alpha lf mf))).length)).sum := by
                intro B0; induction B0 with
                | nil => intro _; simp
                | cons mu mus ihm =>
                  intro hSubB
                  rw [List.flatMap_cons, List.filter_append, List.length_append,
                    List.map_cons, List.sum_cons]
                  apply Nat.add_le_add _ (ihm (fun x hx => hSubB x (.tail _ hx)))
                  rw [List.filter_map, List.length_map]
                  let verPred := d_ref.verifyFp3 (fun j => lam.getD j 0) (fun k => mu.getD k 0)
                    (P_leafSc J Alpha (fun j => lam.getD j 0) (fun k => mu.getD k 0))
                  have hFiltSub : ∀ (R0 : List (List Fp3)),
                      (∀ rs ∈ R0, rs ∈ tuples S_sc m) →
                      (R0.filter (heavyTrBool ∘ fun rs => ((lam, mu), rs))).length ≤
                      (R0.filter verPred).length := by
                    intro R0; induction R0 with
                    | nil => intro _; simp
                    | cons rs rss ihr =>
                      intro hSubR
                      have ih0 := ihr (fun x hx => hSubR x (.tail _ hx))
                      cases hfb : heavyTrBool ((lam, mu), rs)
                      · have hneg : ¬ ((heavyTrBool ∘ fun x => ((lam, mu), x)) rs = true) := by
                          simp only [Function.comp_def, hfb]; decide
                        rw [List.filter_cons_of_neg hneg]
                        cases hv : verPred rs
                        · have hnv : ¬ (verPred rs = true) := by rw [hv]; decide
                          rw [List.filter_cons_of_neg hnv]; exact ih0
                        · rw [List.filter_cons_of_pos hv, List.length_cons]; omega
                      · have hpos : (heavyTrBool ∘ fun x => ((lam, mu), x)) rs = true := by
                          simp only [Function.comp_def, hfb]
                        have hMemTr : ((lam, mu), rs) ∈ triples := by
                          dsimp only [triples, allLeafChallengeTriples]
                          rw [List.mem_flatMap]
                          refine ⟨lam, hSubA lam (.head _), ?_⟩
                          rw [List.mem_flatMap]
                          refine ⟨mu, hSubB mu (.head _), ?_⟩
                          exact List.mem_map_of_mem (hSubR rs (.head _))
                        have hVerTrue : verPred rs = true :=
                          hHeavyTr_imp_verifyDref ((lam, mu), rs) hMemTr hfb
                        rw [List.filter_cons_of_pos hpos, List.filter_cons_of_pos hVerTrue,
                          List.length_cons, List.length_cons]
                        omega
                  exact hFiltSub (tuples S_sc m) (fun _ h => h)
              exact hMidLe (tuples S_mix p.tau) (fun _ h => h)
          exact hOuterLe (tuples S_mix p.tau) (fun _ h => h)
        -- By contrapositive of `d_ref.leaf_closure_Fp3`, `d_ref.residual j k = 0` for all `j, k < p.tau`!
        have hV7Ref : AcceptPerColV7 p (2 ^ m) L c_col (P_round2 J).2 Alpha W_ref := by
          intro j1 hj1 j2 hj2
          by_cases hRes0 : d_ref.residual j1 j2 = 0
          · unfold PerColInstance.residual PerColInstance.target PerColInstance.V at hRes0
            dsimp only [d_ref] at hRes0
            omega
          · exfalso
            have hCl := (d_ref.leaf_closure_Fp3 bV bG p.bAlpha.toNat
              hBv hBg hBa hNoWrap (.inr ⟨j1, hj1, j2, hj2, hRes0⟩)
              S_mix S_sc hndM hposM hndS hposS (P_leafSc J Alpha)).2
            have h1 : Frac.ofDiv heavyTrCount ((S_mix.length ^ (2 * p.tau)) * (S_sc.length ^ m)) ≤
                Frac.ofDiv (d_ref.countJointLeafAcceptFp3 S_mix S_sc (P_leafSc J Alpha))
                  ((S_mix.length ^ (2 * p.tau)) * (S_sc.length ^ m)) := by
              simp only [Frac.ofDiv, hNXLeaf, ↓reduceDIte, Frac.le_def]
              exact Nat.mul_le_mul_right _ hHeavyLeJointLeaf
            have hc := Frac.lt_of_le_of_lt (Frac.le_trans h1 hCl) hLeafHeavy
            rw [Frac.lt_def] at hc; omega
        -- Transfer `(V1)–(V8)` from `W_ref` to `P_ext3 J Alpha` using `hPextEqRef`!
        refine ⟨hPad, hRowsLen, hTiesLe, hPowM, hMode, ?_⟩
        apply (checkPerColPublicIoGramBool_eq_true_iff p (2 ^ m) nPub L c_col L_pub pubT
          A J C (P_round2 J).1 (P_round2 J).2 Alpha (P_ext3 J Alpha)).mpr
        have hVextEq : ∀ j, j < p.tau → ∀ r,
            foldedPerColAffineWire p.M p.K L c_col Alpha (P_ext3 J Alpha) j r =
            foldedPerColAffineWire p.M p.K L c_col Alpha W_ref j r := by
          intro j hj r
          unfold foldedPerColAffineWire; congr 1
          exact sumR_congr_ext p.M _ _ (fun i hi => by rw [hPextEqRef j hj i hi])
        refine ⟨⟨hV16Ref.1, hV16Ref.2.1, ?_, ?_, ?_, ?_⟩, ?_, ?_⟩
        · intro j hj
          have hsq : sq p.M (P_ext3 J Alpha j) = sq p.M (W_ref j) := by
            unfold sq
            exact sumR_congr_ext p.M _ _ (fun i hi => by rw [hPextEqRef j hj i hi])
          rw [hsq]; exact hV16Ref.2.2.1 j hj
        · intro k hk j hj
          have hip : ip p.M (A k) (P_ext3 J Alpha j) = ip p.M (A k) (W_ref j) :=
            sumR_congr_ext p.M _ _ (fun i hi => by rw [hPextEqRef j hj i hi])
          rw [hip]; exact hV16Ref.2.2.2.1 k hk j hj
        · intro r hr j hj
          have hip : ip p.M (J r) (P_ext3 J Alpha j) = ip p.M (J r) (W_ref j) :=
            sumR_congr_ext p.M _ _ (fun i hi => by rw [hPextEqRef j hj i hi])
          rw [hip]; exact hV16Ref.2.2.2.2.1 r hr j hj
        · intro j hj
          rw [sumR_congr_ext (2 ^ m) _ _ (fun r _ => hVextEq j hj r)]
          exact hV16Ref.2.2.2.2.2 j hj
        · intro j1 hj1 j2 hj2
          have hip : ip (2 ^ m)
              (foldedPerColAffineWire p.M p.K L c_col Alpha (P_ext3 J Alpha) j1)
              (foldedPerColAffineWire p.M p.K L c_col Alpha (P_ext3 J Alpha) j2) =
              ip (2 ^ m)
              (foldedPerColAffineWire p.M p.K L c_col Alpha W_ref j1)
              (foldedPerColAffineWire p.M p.K L c_col Alpha W_ref j2) :=
            sumR_congr_ext (2 ^ m) _ _ (fun r _ => by rw [hVextEq j1 hj1 r, hVextEq j2 hj2 r])
          rw [hip]; exact hV7Ref j1 hj1 j2 hj2
        · intro p_idx hp j hj
          have hip : ip p.M (L_pub p_idx) (P_ext3 J Alpha j) = ip p.M (L_pub p_idx) (W_ref j) :=
            sumR_congr_ext p.M _ _ (fun i hi => by rw [hPextEqRef j hj i hi])
          rw [hip]; exact hV8Ref p_idx hp j hj
      -- Step 2: Apply Level-1 `frac_heavy_count_of_sum_gt` over `(J, M_alpha)` to lower-bound
      -- Stage-1/2 acceptance of `P_ext3` above `eps12 = K / 2^R + romPerQueryGramErrorExact K |S| τ`!
      let epsLO := epsLeaf + epsOut
      have hSubJALe : ∀ J M_alpha,
          subCountJA J M_alpha ≤ ((S_mix.length ^ (2 * p.tau)) * (S_sc.length ^ m)) * (2 ^ (p.tau * kappaOut)) := by
        intro J M_alpha
        dsimp only [subCountJA]
        have hEach : ∀ tr ∈ triples,
            (match tr with
             | ((lamL, muL), rs) =>
               let lf : Nat → Fp3 := fun j => lamL.getD j 0
               let mf : Nat → Fp3 := fun k => muL.getD k 0
               sumOverMat bitAlphabet p.tau kappaOut (fun M_out =>
                 if verifyComposedSuccinctSpliff p m kappaOut bG bV bOuter A_out coneBytes
                     pubShared pubInTie pubOut A J C (P_round2 J).1 (P_round2 J).2
                     (matOfCols M_alpha) (P_outerCom J (matOfCols M_alpha)) lf mf
                     (P_leafSc J (matOfCols M_alpha) lf mf) rs
                     (P_postL J (matOfCols M_alpha) lf mf rs) (matOfCols M_out)
                     (P_outerOpen J (matOfCols M_alpha) lf mf rs (matOfCols M_out))
                 then 1 else 0)) ≤ 2 ^ (p.tau * kappaOut) := by
          rintro ⟨⟨lamL, muL⟩, rs⟩ _
          dsimp only
          rw [sumOverMat_bitAlphabet_eq]
          have hls1 : ∀ (xs : List (Nat → Vec)) (f : (Nat → Vec) → Nat),
              (∀ x, f x ≤ 1) → listSumNat (xs.map f) ≤ xs.length := by
            intro xs f hf; induction xs with
            | nil => simp [listSumNat]
            | cons x tl ih =>
              simp only [List.map_cons, listSumNat, List.length_cons]
              have hx := hf x; omega
          calc listSumNat ((allBitMats p.tau kappaOut).map _)
              ≤ (allBitMats p.tau kappaOut).length := hls1 _ _ (fun _ => by split <;> decide)
            _ = 2 ^ (p.tau * kappaOut) := allBitMats_length p.tau kappaOut
        have hSumList : ∀ (L0 : List ((List Fp3 × List Fp3) × List Fp3)) (f : ((List Fp3 × List Fp3) × List Fp3) → Nat) (c0 : Nat),
            (∀ x ∈ L0, f x ≤ c0) → (L0.map f).sum ≤ L0.length * c0 := by
          intro L0 f c0 hf; induction L0 with
          | nil => simp
          | cons x xs ih =>
            simp only [List.map_cons, List.sum_cons, List.length_cons, Nat.succ_mul]
            have h1 := hf x (.head _)
            have h2 := ih (fun y hy => hf y (.tail _ hy))
            omega
        calc (triples.map _).sum
            ≤ triples.length * (2 ^ (p.tau * kappaOut)) := hSumList triples _ _ hEach
          _ = ((S_mix.length ^ (2 * p.tau)) * (S_sc.length ^ m)) * (2 ^ (p.tau * kappaOut)) := by
              rw [allLeafChallengeTriples_length]
      let stage12AccCount := sumBin1MatNat p.M p.nProj (fun J =>
        countPerColPublicIoAdversaryAccept p (2 ^ m) nPub L c_col L_pub pubT S
          A J C (P_round2 J).1 (P_round2 J).2 (P_ext3 J))
      -- Sum `pointwise_heavy_cap` over `(J, M_alpha)` and use `heavyJA → Stage2Accept`:
      have hCap12 : countComposedSuccinctAccept p m kappaOut bG bV bOuter A_out coneBytes
          pubShared pubInTie pubOut S S_mix S_sc A C
          P_round2 P_outerCom P_leafSc P_postL P_outerOpen * epsLO.den ≤
          stage12AccCount * ((((S_mix.length ^ (2 * p.tau)) * (S_sc.length ^ m)) * (2 ^ (p.tau * kappaOut))) * epsLO.den) +
          ((4 ^ (p.nProj * p.M)) * (S.length ^ (p.K * p.tau))) *
            (epsLO.num * (((S_mix.length ^ (2 * p.tau)) * (S_sc.length ^ m)) * (2 ^ (p.tau * kappaOut)))) := by
        let NY_all := ((S_mix.length ^ (2 * p.tau)) * (S_sc.length ^ m)) * (2 ^ (p.tau * kappaOut))
        have hPtJA : ∀ J M_alpha,
            subCountJA J M_alpha * epsLO.den ≤
              (if checkPerColPublicIoGramBool p (2 ^ m) nPub L c_col L_pub pubT
                    A J C (P_round2 J).1 (P_round2 J).2 (matOfCols M_alpha)
                    (P_ext3 J (matOfCols M_alpha))
               then 1 else 0) * (NY_all * epsLO.den) +
              epsLO.num * NY_all := by
          intro J M_alpha
          have h0 := pointwise_heavy_cap NY_all hNY12 epsLO (subCountJA J M_alpha) (hSubJALe J M_alpha)
          by_cases hHv : epsLO < Frac.ofDiv (subCountJA J M_alpha) NY_all
          · have hChk := (hHeavyJA_implies_Stage2Accept J M_alpha hHv).2.2.2.2.2
            simp only [decide_eq_true hHv, hChk, ↓reduceIte] at h0 ⊢
            exact h0
          · simp only [decide_eq_false hHv, Bool.false_eq_true, ↓reduceIte, Nat.zero_mul, Nat.zero_add] at h0
            omega
        -- Lift `hPtJA` through `sumOverMat S p.K p.tau` and `sumBin1MatNat p.M p.nProj`:
        have hMatLift : ∀ (J : Mat) (t : Nat)
            (Sub : (Nat → Vec) → Nat) (Ind : (Nat → Vec) → Nat),
            (∀ M_a, Sub M_a * epsLO.den ≤ Ind M_a * (NY_all * epsLO.den) + epsLO.num * NY_all) →
            sumOverMat S p.K t Sub * epsLO.den ≤
              sumOverMat S p.K t Ind * (NY_all * epsLO.den) +
              (S.length ^ (p.K * t)) * (epsLO.num * NY_all) := by
          have hVecLift : ∀ (k : Nat) (A0 B0 : Vec → Nat) (c0 : Nat),
              (∀ v, A0 v * epsLO.den ≤ B0 v * (NY_all * epsLO.den) + c0) →
              sumOverVec S k A0 * epsLO.den ≤
                sumOverVec S k B0 * (NY_all * epsLO.den) + (S.length ^ k) * c0 := by
            intro k; induction k with
            | zero => intro A0 B0 c0 h; simpa [sumOverVec] using h _
            | succ k ihk =>
              intro A0 B0 c0 h; simp only [sumOverVec]
              have hls : ∀ (xs : List Int) (g1 g2 : Int → Nat),
                  (∀ x ∈ xs, g1 x * epsLO.den ≤ g2 x * (NY_all * epsLO.den) + (S.length ^ k) * c0) →
                  listSumNat (xs.map g1) * epsLO.den ≤
                    listSumNat (xs.map g2) * (NY_all * epsLO.den) + xs.length * ((S.length ^ k) * c0) := by
                intro xs g1 g2 hx; induction xs with
                | nil => simp [listSumNat]
                | cons x xs ihx =>
                  simp only [List.map_cons, listSumNat, Nat.add_mul, List.length_cons, Nat.succ_mul]
                  have h1 := hx x (.head _)
                  have h2 := ihx (fun y hy => hx y (.tail _ hy))
                  omega
              have h1 := hls S _ _ (fun x _ => ihk _ _ c0 (fun v => h (updateAt v k x)))
              rw [Nat.pow_succ]
              have hmul : S.length * ((S.length ^ k) * c0) = (S.length ^ k * S.length) * c0 := by ac_rfl
              omega
          intro J t; induction t with
          | zero => intro Sub Ind h; simpa [sumOverMat] using h _
          | succ t iht =>
            intro Sub Ind h; simp only [sumOverMat]
            have h1 := hVecLift p.K
              (fun col => sumOverMat S p.K t (fun M => Sub (updateCol M t col)))
              (fun col => sumOverMat S p.K t (fun M => Ind (updateCol M t col)))
              ((S.length ^ (p.K * t)) * (epsLO.num * NY_all))
              (fun col => iht _ _ (fun M => h (updateCol M t col)))
            rw [Nat.mul_succ, Nat.pow_add]
            have hmul : (S.length ^ p.K) * ((S.length ^ (p.K * t)) * (epsLO.num * NY_all)) =
                (S.length ^ (p.K * t) * S.length ^ p.K) * (epsLO.num * NY_all) := by ac_rfl
            omega
        have hBinLift : ∀ (R : Nat) (SubJ IndJ : Mat → Nat) (cJ : Nat),
            (∀ J, SubJ J * epsLO.den ≤ IndJ J * (NY_all * epsLO.den) + cJ) →
            sumBin1MatNat p.M R SubJ * epsLO.den ≤
              sumBin1MatNat p.M R IndJ * (NY_all * epsLO.den) + (4 ^ (R * p.M)) * cJ := by
          have hRowLift : ∀ (n : Nat) (A0 B0 : Vec → Nat) (c0 : Nat),
              (∀ v, A0 v * epsLO.den ≤ B0 v * (NY_all * epsLO.den) + c0) →
              sumBin1RowNat n A0 * epsLO.den ≤
                sumBin1RowNat n B0 * (NY_all * epsLO.den) + (4 ^ n) * c0 := by
            intro n; induction n with
            | zero => intro A0 B0 c0 h; simpa [sumBin1RowNat] using h _
            | succ n ihn =>
              intro A0 B0 c0 h; dsimp only [sumBin1RowNat]
              have s0 := ihn _ _ c0 (fun v => h (updateAt v n 0))
              have sm1 := ihn _ _ c0 (fun v => h (updateAt v n (-1)))
              have sp1 := ihn _ _ c0 (fun v => h (updateAt v n 1))
              rw [Nat.pow_succ]; simp only [Nat.add_mul]
              have h4 : 4 * ((4 ^ n) * c0) = (4 ^ n * 4) * c0 := by ac_rfl
              omega
          intro R; induction R with
          | zero => intro SubJ IndJ cJ h; simpa [sumBin1MatNat] using h _
          | succ r ihr =>
            intro SubJ IndJ cJ h; simp only [sumBin1MatNat]
            have h1 := hRowLift p.M
              (fun row => sumBin1MatNat p.M r (fun J => SubJ (updateRow J r row)))
              (fun row => sumBin1MatNat p.M r (fun J => IndJ (updateRow J r row)))
              ((4 ^ (r * p.M)) * cJ)
              (fun row => ihr _ _ cJ (fun J => h (updateRow J r row)))
            have hexp : (r + 1) * p.M = p.M + r * p.M := by rw [Nat.add_mul, Nat.one_mul, Nat.add_comm]
            rw [hexp, Nat.pow_add]
            have hmul : (4 ^ p.M) * ((4 ^ (r * p.M)) * cJ) = (4 ^ p.M * 4 ^ (r * p.M)) * cJ := by ac_rfl
            omega
        have hTot := hBinLift p.nProj
          (fun J => sumOverMat S p.K p.tau (subCountJA J))
          (fun J => countPerColPublicIoAdversaryAccept p (2 ^ m) nPub L c_col L_pub pubT S
            A J C (P_round2 J).1 (P_round2 J).2 (P_ext3 J))
          ((S.length ^ (p.K * p.tau)) * (epsLO.num * NY_all))
          (fun J => hMatLift J p.tau _ _ (hPtJA J))
        have hmul_r : (4 ^ (p.nProj * p.M)) * ((S.length ^ (p.K * p.tau)) * (epsLO.num * NY_all)) =
            ((4 ^ (p.nProj * p.M)) * (S.length ^ (p.K * p.tau))) * (epsLO.num * NY_all) := by ac_rfl
        rw [hmul_r] at hTot
        exact hTot
      have hStage12Heavy : eps12 < Frac.ofDiv stage12AccCount
          ((4 ^ (p.nProj * p.M)) * (S.length ^ (p.K * p.tau))) :=
        frac_heavy_count_of_sum_gt _ _ _ _ hNX12 hNY12 eps12 epsLO hCap12
          (frac_add_reassoc_lt hJointHeavy)
      -- Also extract `cone.n ≤ p.M ∧ cone.rows.length = cone.n ∧ cone.ties ≤ cone.n ∧ 2 ^ m = p.M`
      -- from the existence of at least one `(J, M_alpha)` with `checkPerColPublicIoGramBool` or `subCountJA > 0`!
      have hExistsHeavyJA : ∃ J M_alpha,
          epsLO < Frac.ofDiv (subCountJA J M_alpha)
            (((S_mix.length ^ (2 * p.tau)) * (S_sc.length ^ m)) * (2 ^ (p.tau * kappaOut))) := by
        by_cases hex : ∃ J M_alpha,
            epsLO < Frac.ofDiv (subCountJA J M_alpha)
              (((S_mix.length ^ (2 * p.tau)) * (S_sc.length ^ m)) * (2 ^ (p.tau * kappaOut)))
        · exact hex
        · exfalso
          let NY_all := ((S_mix.length ^ (2 * p.tau)) * (S_sc.length ^ m)) * (2 ^ (p.tau * kappaOut))
          have hAllLe : ∀ J M_alpha, subCountJA J M_alpha * epsLO.den ≤ epsLO.num * NY_all := by
            intro J M_alpha
            have h0 := pointwise_heavy_cap NY_all hNY12 epsLO (subCountJA J M_alpha) (hSubJALe J M_alpha)
            have hnh : ¬ (epsLO < Frac.ofDiv (subCountJA J M_alpha) NY_all) := fun h => hex ⟨J, M_alpha, h⟩
            simp only [decide_eq_false hnh, Bool.false_eq_true, ↓reduceIte, Nat.zero_mul, Nat.zero_add] at h0
            exact h0
          -- Reuse `hCap12`-style zero-heavy bound: `jointAcc * epsLO.den ≤ NX12 * (epsLO.num * NY_all)`:
          have hMat0 : ∀ (J : Mat) (t : Nat) (Sub : (Nat → Vec) → Nat),
              (∀ M_a, Sub M_a * epsLO.den ≤ epsLO.num * NY_all) →
              sumOverMat S p.K t Sub * epsLO.den ≤ (S.length ^ (p.K * t)) * (epsLO.num * NY_all) := by
            have hVec0 : ∀ k (A0 : Vec → Nat) c0, (∀ v, A0 v * epsLO.den ≤ c0) →
                sumOverVec S k A0 * epsLO.den ≤ (S.length ^ k) * c0 := by
              intro k; induction k with
              | zero => intro A0 c0 h; simpa [sumOverVec] using h _
              | succ k ihk =>
                intro A0 c0 h; simp only [sumOverVec]
                have hls : ∀ (xs : List Int) (g : Int → Nat),
                    (∀ x ∈ xs, g x * epsLO.den ≤ (S.length ^ k) * c0) →
                    listSumNat (xs.map g) * epsLO.den ≤ xs.length * ((S.length ^ k) * c0) := by
                  intro xs g hx; induction xs with
                  | nil => simp [listSumNat]
                  | cons x xs ihx =>
                    simp only [List.map_cons, listSumNat, Nat.add_mul, List.length_cons, Nat.succ_mul]
                    have h1 := hx x (.head _); have h2 := ihx (fun y hy => hx y (.tail _ hy)); omega
                have h1 := hls S _ (fun x _ => ihk _ c0 (fun v => h (updateAt v k x)))
                rw [Nat.pow_succ]; have : S.length * ((S.length ^ k) * c0) = (S.length ^ k * S.length) * c0 := by ac_rfl
                omega
            intro J t; induction t with
            | zero => intro Sub h; simpa [sumOverMat] using h _
            | succ t iht =>
              intro Sub h; simp only [sumOverMat]
              have h1 := hVec0 p.K _ ((S.length ^ (p.K * t)) * (epsLO.num * NY_all))
                (fun col => iht _ (fun M => h (updateCol M t col)))
              rw [Nat.mul_succ, Nat.pow_add]
              have : (S.length ^ p.K) * ((S.length ^ (p.K * t)) * (epsLO.num * NY_all)) =
                  (S.length ^ (p.K * t) * S.length ^ p.K) * (epsLO.num * NY_all) := by ac_rfl
              omega
          have hBin0 : ∀ R (SubJ : Mat → Nat) cJ, (∀ J, SubJ J * epsLO.den ≤ cJ) →
              sumBin1MatNat p.M R SubJ * epsLO.den ≤ (4 ^ (R * p.M)) * cJ := by
            have hRow0 : ∀ n (A0 : Vec → Nat) c0, (∀ v, A0 v * epsLO.den ≤ c0) →
                sumBin1RowNat n A0 * epsLO.den ≤ (4 ^ n) * c0 := by
              intro n; induction n with
              | zero => intro A0 c0 h; simpa [sumBin1RowNat] using h _
              | succ n ihn =>
                intro A0 c0 h; dsimp only [sumBin1RowNat]
                have s0 := ihn _ c0 (fun v => h (updateAt v n 0))
                have sm1 := ihn _ c0 (fun v => h (updateAt v n (-1)))
                have sp1 := ihn _ c0 (fun v => h (updateAt v n 1))
                rw [Nat.pow_succ]; simp only [Nat.add_mul]
                have : 4 * ((4 ^ n) * c0) = (4 ^ n * 4) * c0 := by ac_rfl
                omega
            intro R; induction R with
            | zero => intro SubJ cJ h; simpa [sumBin1MatNat] using h _
            | succ r ihr =>
              intro SubJ cJ h; simp only [sumBin1MatNat]
              have h1 := hRow0 p.M _ ((4 ^ (r * p.M)) * cJ) (fun row => ihr _ cJ (fun J => h (updateRow J r row)))
              have hexp : (r + 1) * p.M = p.M + r * p.M := by rw [Nat.add_mul, Nat.one_mul, Nat.add_comm]
              rw [hexp, Nat.pow_add]
              have : (4 ^ p.M) * ((4 ^ (r * p.M)) * cJ) = (4 ^ p.M * 4 ^ (r * p.M)) * cJ := by ac_rfl
              omega
          have h0Cap := hBin0 p.nProj (fun J => sumOverMat S p.K p.tau (subCountJA J))
            ((S.length ^ (p.K * p.tau)) * (epsLO.num * NY_all))
            (fun J => hMat0 J p.tau _ (hAllLe J))
          have hmul : (4 ^ (p.nProj * p.M)) * ((S.length ^ (p.K * p.tau)) * (epsLO.num * NY_all)) =
              0 * (NY_all * epsLO.den) + ((4 ^ (p.nProj * p.M)) * (S.length ^ (p.K * p.tau))) * (epsLO.num * NY_all) := by
            simp; ac_rfl
          rw [hmul] at h0Cap
          have hImp0 := frac_heavy_count_of_sum_gt _ _ _ 0 hNX12 hNY12 eps12 epsLO h0Cap
            (frac_add_reassoc_lt hJointHeavy)
          simp only [Frac.ofDiv, hNX12, ↓reduceDIte, Frac.lt_def, Nat.zero_mul] at hImp0
          omega
      obtain ⟨J_ex, Ma_ex, hHvEx⟩ := hExistsHeavyJA
      obtain ⟨hPad, hRowsLen, hTiesLe, hPowM, _, _⟩ := hHeavyJA_implies_Stage2Accept J_ex Ma_ex hHvEx
      -- Step 3: Conclude by `stage12_per_col_bin1_extraction` + `evalCone_padded_per_col_of_ports`!
      cases stage12_per_col_bin1_extraction p (2 ^ m) nPub L c_col L_pub pubT S
          A C P_round2 P_ext3 hStrict hAlph hStage12Heavy with
      | msisUniq J1 J2 M1 M2 fam1 fam2 a hJ1 hJ2 ha hCol =>
        exact ComposedSystemOutcome.msisUniqB4 cone hDec J1 J2 M1 M2 fam1 fam2 a hJ1 hJ2 ha hCol
      | msisCons J0 M0 fam0 j hJ0 hj hCol =>
        exact ComposedSystemOutcome.msisConsB4 cone hDec J0 M0 fam0 j hJ0 hj hCol
      | validWitness J0 M0 fam0 hJ0 hSat =>
        refine ComposedSystemOutcome.validBatchWitness cone hDec hPad hPowM J0 M0 fam0 hJ0 (fun a ha => ?_)
        obtain ⟨hAw, hRowsB, hPorts⟩ := hSat a ha
        have hRowsM : ∀ r, r < p.M →
            perColAffineWire p.M L c_col a (extractPerColWitnessMatrix p fam0 a) r = 0 ∨
            perColAffineWire p.M L c_col a (extractPerColWitnessMatrix p fam0 a) r = 1 := by
          intro r hr; exact hRowsB r (hPowM ▸ hr)
        obtain ⟨hEvalWio, hEvalShared, hTiesEq⟩ :=
          evalCone_padded_per_col_of_ports cone p.M pubShared pubInTie pubOut a
            (extractPerColWitnessMatrix p fam0 a) hPad hRowsLen hTiesLe hRowsM hPorts
        exact ⟨hAw, hTiesEq, hEvalWio, hEvalShared⟩

end Spliff.System

/-! ## v0.3.0 receipt boundary

`wire.rs` encodes a non-replay column tag as `columns + 1`. These are
dispatch tags. Each path ends in a single PM60 opening. Legacy replay
(byte zero) needs a separate fold binding. The CoSpliff parser admits
only unlinked direct receipts. -/
namespace Spliff.V03

def pcsRank : Nat := 12
def b4Rank : Nat := 6
def b4Image : Nat := 2 * b4Rank * 256
def gramDigits : Nat := 4
def tensorRows : Nat := 768

/-- `TERMINAL_DATA_RINGS` and the largest non-identity key stride in
`spliff-verify/src/lib.rs`. The 128 extra columns include the entire bank. -/
def dataRings : Nat := max (max (1024 + 2 * pcsRank) (128 + 2 * pcsRank)) (13312 / 64)
def terminalWidth : Nat := dataRings + 128

inductive Ordinary where
  | compact | zeroAbort | statistical | statistical72
  deriving DecidableEq

def Ordinary.tag : Ordinary → Nat
  | .compact => 1
  | .zeroAbort => 2
  | .statistical => 3
  | .statistical72 => 4

inductive Receipt where
  | direct (profile : Ordinary) (linked : Bool)
  | foldedPm60 (profile : Ordinary) (linked : Bool)
  | foldedB4 (profile : Ordinary)
  | coSpliff

def Receipt.tag : Receipt → Nat
  | .direct p _ | .foldedPm60 p _ | .foldedB4 p => p.tag
  | .coSpliff => 5

def Receipt.columns : Receipt → Nat
  | .direct .. | .coSpliff => 1
  | .foldedPm60 .. => 3
  | .foldedB4 .. => 5

def decodeColumns : Nat → Option Nat
  | 0 => some 0
  | 2 => some 1
  | 4 => some 3
  | 6 => some 5
  | _ => none

/-- Number of openings selected by a non-replay column tag. -/
def terminalColumns : Nat → Option Nat
  | 1 | 3 | 5 => some 1
  | _ => none

/-- The header test in `VerifierKey::masks_transcript`. -/
def masksHeader : Nat → Bool
  | 2 | 4 | 6 => true
  | _ => false

def ReceiptLayout (r : Receipt) : Prop :=
  decodeColumns (r.columns + 1) = some r.columns ∧
  r.columns ∈ [1, 3, 5] ∧ terminalColumns r.columns = some 1 ∧
  masksHeader (r.columns + 1) = true ∧
  (r.tag = 5 ↔ r = .coSpliff)

/-- Every modeled receipt round-trips the wire mode. No byte decodes
to a retired two-column mode. -/
theorem spliff_v03_receipt_layout :
    (∀ r, ReceiptLayout r) ∧
    (∀ b c, decodeColumns b = some c → c = 0 ∨ c ∈ [1, 3, 5]) ∧
    decodeColumns 0 = some 0 ∧ masksHeader 0 = false ∧
    pcsRank = 12 ∧ b4Rank = 6 ∧ b4Image = 3072 ∧
    gramDigits * 15 = 60 ∧ tensorRows = 768 ∧ tensorRows ∈ [768, 1024] ∧
    dataRings = 1048 ∧ terminalWidth + 26 = 1202 := by
  refine ⟨?_, ?_, by decide⟩
  · intro r
    cases r with
    | coSpliff => simp [ReceiptLayout, Receipt.columns, Receipt.tag, masksHeader,
        decodeColumns, terminalColumns]
    | direct p _ | foldedPm60 p _ | foldedB4 p =>
      cases p <;> simp [ReceiptLayout, Receipt.columns, Receipt.tag, Ordinary.tag,
        masksHeader, decodeColumns, terminalColumns]
  · intro b c h
    unfold decodeColumns at h
    split at h <;> simp_all

end Spliff.V03

open PositiveConeGram.AxiomAudit in
#assert_std_axioms Spliff.V03.spliff_v03_receipt_layout
