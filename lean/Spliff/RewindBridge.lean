import Spliff.BundleValidity

/-!
# From row differences to folded panels

The integer game returns a matrix, with no selector queries. Evaluate the
basis on that matrix. The affine map and public port layout are identified
on *all* input vectors, before any Booleanity or range conclusion.

The extractor's support theorem suffices for local tables. For checks
against a prover-supplied Gram header we additionally need the consistency
and Gram cases of the same resampling experiment. These tie every anchor
response to this matrix. Parsing, PCS opening consistency, lifting field
replies and separating the link ledger remain external.
-/

namespace Spliff.WholeSystemSecurity.RewindBridge

open PositiveConeGram.SchwartzZippel PositiveConeGram.Extraction
open PositiveConeGram.SecurityReduction PositiveConeGram.GameExtractor
open PositiveConeGram.TopLevel PositiveConeGram.Gates
open Spliff.PaperProofs Spliff.InteractiveRewinding
open Spliff.UnifiedProtocol (BIN1_R)
open Folded Table

set_option autoImplicit false
set_option maxHeartbeats 800000

variable {p : GramParams} {g : InteractiveResamplingGame p} {ps : List (Panel p.K)}
  {A W : Mat} {j : TensorBin1} {S : List Int}

/-- A public linear measurement and its per-column target. -/
def Reads (g : InteractiveResamplingGame p) (a : Fin p.K) (f : Vec → Int) (value : Int) :=
  ∃ r, r < g.nPub ∧ (∀ x, ip p.M (g.O r) x = f x) ∧ g.U a.val r = value

/-- Compiler obligations. The one wire is measured on every panel,
including the inactive portion of the last panel. -/
structure Compiles (g : InteractiveResamplingGame p) (ps : List (Panel p.K)) : Prop where
  inside : ∀ q ∈ ps, q.base + q.table.numWires ≤ p.M
  layout : ∀ q ∈ ps, ∀ x, Layout q.table (localWires q x)
  expansion : ∀ a : Fin p.K, ∀ x,
    V ps x = (List.range g.N).map (perColAffineWire p.M g.L g.c_col a.val x)
  one : ∀ q ∈ ps, ∀ a : Fin p.K,
    Reads g a (fun x => localWires q x 1) (if a.val < q.active then 1 else 0)
  zero : ∀ q ∈ ps, ∀ a : Fin p.K, a.val < q.active →
    Reads g a (fun x => localWires q x 0) 0
  inputs : ∀ q ∈ ps, ∀ a : Fin p.K, a.val < q.active → ∀ i, i < q.table.publicTies →
    Reads g a (fun x => localWires q x (2+i)) (q.publicBits a i).toNat
  chunks : ∀ q ∈ ps, ∀ a : Fin p.K, a.val < q.active → ∀ c ∈ q.table.onehotChunks.toList,
    Reads g a (fun x => chunkSum (localWires q x) c - localWires q x 1) 0
  linear : ∀ q ∈ ps, ∀ a : Fin p.K, a.val < q.active → ∀ row ∈ q.table.constraints.toList,
    row.kind = .linear ∨ row.kind = .weighted →
    Reads g a (fun x => output (localWires q x) row) 0

theorem Reads.eq {a : Fin p.K} {f : Vec → Int} {v : Int}
    (read : Reads g a f v) (hw : Witness g A W) : f (W a.val) = v := by
  obtain ⟨r,hr,form,target⟩ := read
  exact (form _).symm.trans (((hw a.val a.isLt).2.2.2 r hr).trans target)

private theorem range_sum (n : Nat) (v : Vec) :
    ((List.range n).map v).sum = sumR n v := by
  induction n <;> simp [List.range_succ, sumR, *]

private theorem range_dot (n : Nat) (u v : Vec) :
    listDot ((List.range n).map u) ((List.range n).map v) = ip n u v := by
  have aux (l : List Nat) : listDot (l.map u) (l.map v) =
      (l.map fun i => u i * v i).sum := by
    induction l <;> simp [listDot, *]
  exact (aux _).trans (range_sum n _)

/-- Evaluate the selector identities on the extractor output, independently
of the header supplied by the prover. -/
def recomputed (g : InteractiveResamplingGame p) (A W : Mat) (j : TensorBin1) : Openings p.K where
  C a := g.commit A a.val
  Z a := W a.val
  Y a r := ip (2^j.logM) (j.entry r) (W a.val)
  G a b := ip g.N (wires g W a.val) (wires g W b.val)

theorem basis (shape : Compiles g ps) (hw : Witness g A W) (j : TensorBin1) :
    BasisChecks ps j (recomputed g A W j) := by
  refine ⟨fun q hq _ => shape.layout q hq _, fun _ _ => rfl, ?_, ?_, ?_⟩
  · intro a
    rw [shape.expansion a, range_sum]
    exact (ip_self_eq_sum_iff_bits _ _).mpr (hw a.val a.isLt).2.2.1
  · intro a b
    change listDot (V ps (W a.val)) (V ps (W b.val)) = _
    rw [shape.expansion a (W a.val), shape.expansion b (W b.val)]
    exact range_dot _ _ _
  intro q hq a
  have one := (shape.one q hq a).eq hw
  dsimp only at one ⊢
  split
  · rename_i live
    rw [ite_eq_left live] at one
    exact ⟨(shape.zero q hq a live).eq hw, one,
      fun i hi => (shape.inputs q hq a live i hi).eq hw,
      fun c hc => (shape.chunks q hq a live c hc).eq hw,
      fun row hr kind => (shape.linear q hq a live row hr kind).eq hw⟩
  · rename_i pad
    rwa [ite_eq_right pad] at one

theorem tables (shape : Compiles g ps) (hw : Witness g A W) :
    TablesValid ps (fun a => W a.val) :=
  (basis_extraction (basis shape hw ⟨0, by decide, fun _ _ _ => (false,false)⟩)).1

/-- Geometry and a shape budget independent of the extracted column. -/
structure TensorDraw (p : GramParams) (J : Mat) (j : TensorBin1) : Prop where
  width : 2^j.logM = p.M
  rows : BIN1_R ≤ p.nProj
  entry : ∀ r : Fin BIN1_R, ∀ i, i < p.M → J r.val i = j.entry r i
  room : p.M * (2 * bCol p).natAbs + p.bProj.natAbs < p.q

private theorem tensor_bound (j : TensorBin1) (r : Fin BIN1_R) (x : Vec) (n B : Nat)
    (small : ∀ i, i < n → (x i).natAbs ≤ B) :
    (ip n (j.entry r) x).natAbs ≤ n * B := by
  have factor (b : Bool × Bool) : ((b.1.toNat : Int) - b.2.toNat).natAbs ≤ 1 := by
    obtain ⟨a,b⟩ := b
    cases a <;> cases b <;> decide
  have entry (i : Nat) : (j.entry r i).natAbs ≤ 1 := by
    unfold TensorBin1.entry
    dsimp only
    rw [Int.natAbs_mul, Int.natAbs_mul]
    exact Nat.mul_le_mul (Nat.mul_le_mul (factor _) (factor _)) (factor _)
  unfold ip
  induction n with
  | zero => simp [sumR]
  | succ n ih =>
    rw [sumR, Nat.succ_mul]
    refine Nat.le_trans (Int.natAbs_add_le _ _)
      (Nat.add_le_add (ih fun i hi => small i (by omega)) ?_)
    rw [Int.natAbs_mul]
    exact Nat.le_trans (Nat.mul_le_mul (entry n) (small n (by omega))) (by simp)

variable {t : InteractiveRewinding.Transcript}

/-- Cancel the changed challenge coefficient before lifting V5. -/
theorem header_projection (s : Strict p) (verified : Verified g A t)
    (draw : TensorDraw p t.J j) (cl : Cleared p t W) (hw : Witness g A W)
    (a : Fin p.K) (r : Fin BIN1_R) :
    ip (2^j.logM) (j.entry r) (W a.val) = (g.header A t.J).1 a.val r.val := by
  have hr := Nat.lt_of_lt_of_le r.isLt draw.rows
  have scale : ip p.M (t.J r.val) (dz t a.val) =
      delta t a.val * ip p.M (j.entry r) (W a.val) := by
    unfold ip
    rw [← sumR_mul_left_ext]
    apply sumR_congr_ext
    intro i hi
    rw [draw.entry r i hi, cl a.val a.isLt i hi, Int.mul_left_comm]
  have diff := (differences s verified a.isLt).2.1 r.val hr
  rw [scale] at diff
  have eq := cancelMod (verified.unit a.val a.isLt) diff
  have cap := tensor_bound j r (W a.val) p.M (2 * bCol p).natAbs (by
    intro i hi
    have := s.col
    have bound := abs_le_of_sq_le _ _ (show 0 ≤ 2 * bCol p by omega)
      (Int.le_trans (coord_sq_le_sq _ _ i hi) (hw a.val a.isLt).2.1)
    omega)
  have proj := abs_le_of_sq_le _ _ s.proj
    (Int.le_trans (coord_sq_le_sq _ _ r.val hr) (verified.anchor.1.1 a.val a.isLt))
  rw [draw.width]
  apply Int.sub_eq_zero.mp
  apply Int.eq_zero_of_dvd_of_natAbs_lt_natAbs
    (Int.dvd_of_emod_eq_zero (Int.emod_eq_emod_iff_emod_sub_eq_zero.mp eq))
  exact Nat.lt_of_le_of_lt (Int.natAbs_sub_le _ _)
    (Nat.lt_of_le_of_lt (Nat.add_le_add cap (show ((g.header A t.J).1 a.val r.val).natAbs ≤
      p.bProj.natAbs by omega)) draw.room)

/-- The actual commitment, projection and Gram header of the attempt.
Only Z is supplied by the extractor. -/
def readout (g : InteractiveResamplingGame p) (A J W : Mat) : Openings p.K where
  C a := g.commit A a.val
  Z a := W a.val
  Y a r := (g.header A J).1 a.val r.val
  G a b := (g.header A J).2 a.val b.val

/-- Every challenge column in the anchor, in the indexing convention of
the receipt. The equality holds on all M entries, including unused ones. -/
def Responses (p : GramParams) (t : InteractiveRewinding.Transcript) (W : Mat) :=
  ∀ k, k < p.tau → ∀ i, i < p.M →
    t.Z k i = mix (fun a : Fin p.K => W a.val) (fun a => t.M k a.val) i

private theorem fin_sum (n : Nat) (v : Vec) : sumR n v = finSum (fun a : Fin n => v a.val) := by
  induction n with
  | zero => rfl
  | succ n ih => rw [sumR, finSum, ih]

theorem Responses.panel (shape : Compiles g ps) (same : Responses p t W)
    (q : Panel p.K) (hq : q ∈ ps) (k : Nat) (hk : k < p.tau) (i : Nat)
    (hi : i < q.table.numWires) :
    localWires q (t.Z k) i =
      localWires q (mix (fun a : Fin p.K => W a.val) (fun a => t.M k a.val)) i :=
  same k hk _ (Nat.lt_of_lt_of_le (Nat.add_lt_add_left hi _) (shape.inside q hq))

variable {c : Coins}

/-- An extracted column matrix is necessarily the integral candidate of
this attempt. In particular the denominator in the Gram test is the
one obtained from these very differences. -/
private theorem extracted (ok : extract g A c = some W) :
    W = integralCols (candidates p (transcript g A c)) := by
  unfold extract at ok
  dsimp only at ok
  split at ok
  · exact (Option.some.inj ok).symm
  contradiction

/-- Check the actual header and all anchor replies without further
oracle calls. This test only uses the sampled attempt and the returned
candidate. It never consults any modal reference. -/
def postcheck (g : InteractiveResamplingGame p) (A : Mat) (c : Coins) (W : Mat) : Bool :=
  (allRangeBool p.K fun a => allRangeBool p.K fun b =>
    decide (gramError g W (g.header A c.J).2 a b = 0)) &&
  (allRangeBool p.tau fun k => allRangeBool p.M fun i =>
    decide (residual p (transcript g A c) W k i = 0))

private theorem postcheck_iff :
    postcheck g A c W ↔
      (∀ a, a < p.K → ∀ b, b < p.K → gramError g W (g.header A c.J).2 a b = 0) ∧
      (∀ k, k < p.tau → ∀ i, i < p.M → residual p (transcript g A c) W k i = 0) := by
  simp only [postcheck, Bool.and_eq_true, allRangeBool_eq_true_iff, decide_eq_true_eq]

/-- The two additional failure branches here are exactly the games used
in the interactive reduction. The candidate in the Gram event is still
attempt-dependent. The acceptance theorem below fixes it across draws. -/
theorem extraction_cases (s : Strict p)
    (verified : Verified g A (transcript g A c))
    (ok : extract g A c = some W) :
    postcheck g A c W ∨
    gramTest g (candidates p (transcript g A c)) (g.header A c.J).2 c.M ∨
    won p A (betaConsUncond p) (consVector g A c) := by
  have ew := extracted ok
  subst W
  let u := transcript g A c
  let x := candidates p u
  let w := integralCols x
  obtain ⟨complete,cl,hw⟩ := extract_spec ok
  obtain ⟨ref,matches'⟩ := candidate_spec s verified
  have integ : Integral p x := by
    intro a ha i hi
    have step := matches' a ha i hi
    rw [cl a ha i hi, Int.mul_left_comm] at step
    exact Int.eq_of_mul_eq_mul_left (verified.changed a ha) step
  have rows := (clearRows s verified ref matches' integ).2
  by_cases bad : ∃ k, k < p.tau ∧ IsNonzeroVec p.M (residual p u w k)
  · obtain ⟨k,hk,nz⟩ := bad
    exact .inr (.inr (consWins complete cl ⟨k,hk,consistency s verified rows k hk nz⟩))
  have same (k : Nat) (hk : k < p.tau) (i : Nat) (hi : i < p.M) :
      u.Z k i = sumR p.K (fun a => w a i * u.M k a) :=
    Int.sub_eq_zero.mp (Classical.byContradiction fun ne => bad ⟨k,hk,i,hi,ne⟩)
  by_cases nz : IsNonzeroMat p.K (gramError g w (g.header A c.J).2)
  · obtain ⟨sym,quad,_⟩ := foldedTests verified same
    exact .inr (.inl ((gram_iff ..).mpr ⟨integ,sym,nz,quad⟩))
  left
  exact postcheck_iff.mpr
    ⟨fun a ha b hb => Classical.byContradiction fun ne => nz ⟨a,ha,b,hb,ne⟩,
      fun k hk i hi => Int.sub_eq_zero.mpr (same k hk i hi)⟩

theorem checked_basis (shape : Compiles g ps) (s : Strict p)
    (verified : Verified g A (transcript g A c)) (draw : TensorDraw p c.J j)
    (ok : extract g A c = some W) (post : postcheck g A c W) :
    BasisChecks ps j (readout g A c.J W) ∧ Responses p (transcript g A c) W := by
  obtain ⟨_,cl,hw⟩ := extract_spec ok
  obtain ⟨G,same⟩ := postcheck_iff.mp post
  let w := W
  have y : (recomputed g A w j).Y = (readout g A c.J w).Y :=
    funext fun a => funext fun r => header_projection s verified draw cl hw a r
  have gram : (recomputed g A w j).G = (readout g A c.J w).G := by
    funext a b
    exact Int.sub_eq_zero.mp (G a.val a.isLt b.val b.isLt)
  have eq : recomputed g A w j = readout g A c.J w := by
    change Openings.mk _ (recomputed g A w j).Y (recomputed g A w j).G _ = _
    rw [y,gram]
    rfl
  refine ⟨eq ▸ basis shape hw j, ?_⟩
  intro k hk i hi
  exact (Int.sub_eq_zero.mp (same k hk i hi)).trans (fin_sum p.K _)

variable [law : ProjectionLaw p]

/-- Exactly the alternative events of accepting_attempt_cases. In
particular the Gram test uses a reference fixed before J and M. -/
def Exception (S : List Int) (g : InteractiveResamplingGame p) (A : Mat) (c : Coins) : Prop :=
  let x := modalReference S g A
  repeated g A c ∨ anyFrac p x c.J ∨ gramTest g x (g.header A c.J).2 c.M ∨
    portTest g x c.M ∨ won p A (betaConsUncond p) (consVector g A c) ∨
    ∃ a, a < p.K ∧ offMode S g A a c

/-- Actual integer-game acceptance at the sampled anchor. No selector
oracle, pairwise checks, extra fold or Booleanity hypothesis. -/
theorem accepting_attempt_basis (shape : Compiles g ps) (s : Strict p)
    (alphabet : ChallengeAlphabet p S) (hc : c ∈ (attempts S g A).support)
    (ac : accepts g A c) (draw : TensorDraw p c.J j) :
    (∃ W, extract g A c = some W ∧ BasisChecks ps j (readout g A c.J W) ∧
      Responses p (transcript g A c) W) ∨ Exception S g A c := by
  obtain ok | bad := accepting_attempt_cases s alphabet hc ac
  case inr => exact .inr bad
  cases result : extract g A c with
  | none => simp [result] at ok
  | some w =>
    have complete := (extract_spec result).1
    have verified := realized alphabet hc complete
    rcases extraction_cases s verified result with post | gram | win
    · exact .inl ⟨w,rfl,checked_basis shape s verified draw result post⟩
    · right
      by_cases diff : ∃ a, a < p.K ∧ offMode S g A a c
      · exact .inr (.inr (.inr (.inr (.inr diff))))
      have eq : modalReference S g A = candidates p (transcript g A c) := by
        funext a
        by_cases ha : a < p.K
        · have m : codeAt g A a c = mode S g A a :=
            Classical.byContradiction fun ne => diff ⟨a,ha,by simp [offMode,complete,ne]⟩
          simp only [modalReference,candidates,columns,ha,↓reduceIte,← m,codeAt]
        simp [modalReference,candidates,columns,ha]
      rw [← eq] at gram
      exact .inr (.inr (.inl gram))
    exact .inr (.inr (.inr (.inr (.inr (.inl win)))))

/-- The ledger interface is indexed by the actual header and extracted
columns. The caller supplies separated projected identities for that
opening and scope conditions for the supported link language. -/
theorem accepting_attempt_bundle (shape : Compiles g ps) (s : Strict p)
    (alphabet : ChallengeAlphabet p S) (hc : c ∈ (attempts S g A).support)
    (ac : accepts g A c) (draw : TensorDraw p c.J j)
    {grid : Bundle.Grid p.K} (aligned : grid.Aligned ps)
    (ledger : ∀ W, extract g A c = some W → Responses p (transcript g A c) W →
      let o := readout g A c.J W
      grid.Supported o.Z ∧ ∀ l ∈ grid.bindings, grid.Scoped o.Z l ∧ grid.Projected ps o l) :
    (∃ W, extract g A c = some W ∧ Witness g A W ∧
      BasisChecks ps j (readout g A c.J W) ∧ Responses p (transcript g A c) W ∧
      grid.BundleValid ps (fun a => W a.val)) ∨ Exception S g A c := by
  apply (accepting_attempt_basis shape s alphabet hc ac draw).imp_left
  rintro ⟨W,ok,checks,same⟩
  obtain ⟨scope,links⟩ := ledger W ok same
  exact ⟨W,ok,(extract_spec ok).2.2,checks,same,
    grid.bundle_valid aligned checks scope links⟩

/-- Return a matrix only when its Gram and all its folded responses
agree with the actual attempt. -/
def checked (g : InteractiveResamplingGame p) (A : Mat) (c : Coins) : Option Mat :=
  match extract g A c with
  | none => none
  | some W => if postcheck g A c W then some W else none

omit law in
theorem checked_iff :
    checked g A c = some W ↔ extract g A c = some W ∧ postcheck g A c W := by
  cases e : extract g A c with
  | none => simp [checked,e]
  | some w =>
    by_cases h : w = W
    · subst w
      cases h : postcheck g A c W <;> simp [checked,e,h]
    cases h' : postcheck g A c w <;> simp [checked,e,h,h']

/-- No change to the statistical or reduction terms of the per-key
bound. The extraction probability here counts only checked successes. -/
theorem checked_probability {num den : Nat} (clear : Clearing p num den)
    (s : Strict p) (alphabet : ChallengeAlphabet p S) (ht : 1 ≤ p.tau)
    (g : InteractiveResamplingGame p) (A : Mat) :
    let err := Frac.ofDiv (p.K + 1) (S.length ^ p.tau) + epsGramExact S.length p.tau +
      Frac.ofDiv (p.K * num) den
    acceptance S g A ≤
      (attempts S g A).prob (fun c => (checked g A c).isSome) + err +
      (runBcons S g A).prob (won p A (betaConsUncond p)) +
      (runBuniqWald S g A).prob (won p A (betaUniq p)) := by
  apply perKeyWithPostcheck clear s alphabet ht g A
  intro c hc ok
  cases result : extract g A c with
  | none => simp [result] at ok
  | some w =>
    have verified := realized alphabet hc (extract_spec result).1
    apply (extraction_cases s verified result).imp_left
    intro post
    rw [checked_iff.mpr ⟨result,post⟩]
    rfl

private theorem sample_mem (hc : c ∈ (attempts S g A).support) : c.J ∈ law.samples := by
  obtain ⟨J,mem,hc⟩ := List.mem_flatMap.mp hc
  obtain ⟨M,_,hc⟩ := List.mem_flatMap.mp hc
  obtain ⟨rs,_,hc⟩ := List.mem_flatMap.mp hc
  have eq : c = ⟨J,M,rs⟩ := List.mem_singleton.mp hc
  rw [eq]
  exact mem

/-- Even the finite-fuel runner without a header postcheck returns
locally valid tables. This conclusion makes no assertion about G or Y. -/
theorem operational_tables (shape : Compiles g ps) {T n : Nat}
    (h : (some W, n) ∈ (evalOracleReply g A (runExtractorOp p (proverView g) S A T)).support) :
    TablesValid ps (fun a => W a.val) :=
  tables shape (extractorOp_sound g S A T h)

/-- A supported checked output identifies a single opening for downstream
link protocols, including layouts with a separate physical address map. -/
theorem checked_output (shape : Compiles g ps) (s : Strict p)
    (alphabet : ChallengeAlphabet p S) (hc : c ∈ (attempts S g A).support)
    (draw : TensorDraw p c.J j) (result : checked g A c = some W) :
    Witness g A W ∧ Cleared p (transcript g A c) W ∧
    BasisChecks ps j (readout g A c.J W) ∧ Responses p (transcript g A c) W := by
  obtain ⟨ok,post⟩ := checked_iff.mp result
  obtain ⟨completed,cl,hw⟩ := extract_spec ok
  exact ⟨hw,cl,checked_basis shape s (realized alphabet hc completed) draw ok post⟩

/-- A quantitative composition for the clear resettable game.

The projection law must be matched by actual tensor draws and have a
clearing bound. The compiler and public slices must match the game.
The remaining ledger premise supplies separated link identities on the
same matrix and the actual header. It may use the proved response ties.
No basis checks or additional accepting transcripts are assumed. -/
theorem interactive_bundle_soundness {num den : Nat} (clear : Clearing p num den)
    (s : Strict p) (alphabet : ChallengeAlphabet p S) (ht : 1 ≤ p.tau)
    (shape : Compiles g ps) (A : Mat)
    (draw : ∀ J ∈ law.samples, ∃ j, TensorDraw p J j)
    {grid : Bundle.Grid p.K} (aligned : grid.Aligned ps)
    (ledger : ∀ c ∈ (attempts S g A).support, ∀ W, checked g A c = some W →
      Responses p (transcript g A c) W →
      let o := readout g A c.J W
      grid.Supported o.Z ∧ ∀ l ∈ grid.bindings, grid.Scoped o.Z l ∧ grid.Projected ps o l) :
    let err := Frac.ofDiv (p.K + 1) (S.length ^ p.tau) + epsGramExact S.length p.tau +
      Frac.ofDiv (p.K * num) den
    (∀ c ∈ (attempts S g A).support, ∀ W, checked g A c = some W →
      Witness g A W ∧ Cleared p (transcript g A c) W ∧
      (∃ j, TensorDraw p c.J j ∧ BasisChecks ps j (readout g A c.J W)) ∧
      Responses p (transcript g A c) W ∧ grid.BundleValid ps (fun a => W a.val)) ∧
    acceptance S g A ≤
      (attempts S g A).prob (fun c => (checked g A c).isSome) + err +
      (runBcons S g A).prob (won p A (betaConsUncond p)) +
      (runBuniqWald S g A).prob (won p A (betaUniq p)) := by
  refine ⟨?_,checked_probability clear s alphabet ht g A⟩
  intro c hc W result
  obtain ⟨j,hj⟩ := draw c.J (sample_mem hc)
  obtain ⟨hw,cl,checks,same⟩ := checked_output shape s alphabet hc hj result
  obtain ⟨scope,links⟩ := ledger c hc W result same
  exact ⟨hw,cl,⟨j,hj,checks⟩,same,grid.bundle_valid aligned checks scope links⟩

open Spliff.AdaptiveQrom (bin vectors matrices)

private theorem bin_matrix {n R : Nat} {U : Mat} (h : U ∈ matrices bin n R)
    (r i : Nat) : U r i ∈ bin := by
  have vec {m : Nat} {x : Vec} (hx : x ∈ vectors bin m) : x i ∈ bin := by
    induction m generalizing x with
    | zero => simp [vectors] at hx; rw [hx]; exact .head _
    | succ m ih =>
      obtain ⟨y,hy,mem⟩ := List.mem_flatMap.mp hx
      obtain ⟨z,hz,rfl⟩ := List.mem_map.mp mem
      unfold updateAt
      split
      · exact hy
      exact ih hz
  induction R generalizing U with
  | zero => simp [matrices] at h; rw [h]; exact .head _
  | succ R ih =>
    obtain ⟨x,hx,mem⟩ := List.mem_flatMap.mp h
    obtain ⟨V,hV,rfl⟩ := List.mem_map.mp mem
    unfold updateCol
    split
    · exact vec hx
    exact ih hV

private def pair (x : Int) := (decide (x = 1), decide (x = -1))

private theorem pair_eq {x : Int} (h : x ∈ bin) :
    (((pair x).1.toNat : Int) - (pair x).2.toNat) = x := by
  simp only [bin, List.mem_cons, List.not_mem_nil, or_false] at h
  rcases h with rfl | rfl | rfl | rfl <;> decide

omit law in
/-- Membership in the product draw gives a tensor presentation.
The choice of a representative pair for zero changes no entry. Probabilities
continue to use the full list of samples, with multiplicities. -/
theorem tensor_draw {n a : Nat} (limit : n ≤ 38) (width : 2^n = p.M)
    (rows : BIN1_R ≤ p.nProj)
    (room : p.M * (2 * bCol p).natAbs + p.bProj.natAbs < p.q)
    (J : Mat) (hJ : J ∈ (tensorBin1 p a (2^((n-n/3)/2)) (2^(n/3))).samples) :
    ∃ j, TensorDraw p J j := by
  let b := 2^((n-n/3)/2)
  let d := 2^(n/3)
  change J ∈ (matrices bin a p.nProj).flatMap (fun U =>
    (matrices bin b p.nProj).flatMap fun V =>
      (matrices bin d p.nProj).map (tensorMatrix b d U V)) at hJ
  obtain ⟨U,hU,mem⟩ := List.mem_flatMap.mp hJ
  obtain ⟨V,hV,mem⟩ := List.mem_flatMap.mp mem
  obtain ⟨W,hW,rfl⟩ := List.mem_map.mp mem
  let j : TensorBin1 := ⟨n,limit,fun axis r i =>
    pair ((if axis.val = 0 then U else if axis.val = 1 then V else W) r.val i)⟩
  refine ⟨j,width,rows,?_,room⟩
  intro r i _
  let x := U r.val (i / d / b)
  let y := V r.val (i / d % b)
  let z := W r.val (i % d)
  let value := fun t => ((pair t).1.toNat : Int) - (pair t).2.toNat
  change x*y*z = value x * value y * value z
  have hx : value x = x := pair_eq (bin_matrix hU _ _)
  have hy : value y = y := pair_eq (bin_matrix hV _ _)
  have hz : value z = z := pair_eq (bin_matrix hW _ _)
  rw [hx,hy,hz]

open Spliff.ConfidenceTheorems

/-- Both projection premises of interactive_bundle_soundness at the
128 × 128 × 64 draw. The probabilities use the game's full sample space. -/
def Tensor20 (p : GramParams) : Prop :=
  letI := tensorBin1 p 128 128 64
  Clearing p (7 ^ p.nProj) (8 ^ p.nProj) ∧
  ∀ J ∈ (tensorBin1 p 128 128 64).samples, ∃ j, TensorDraw p J j

omit law in
theorem tensor20 (s : Strict p) (width : 2^20 = p.M) (rows : BIN1_R ≤ p.nProj)
    (margin : p.deltaMax.toNat * p.bProj.toNat + p.M * (2*bCol p).toNat < p.q) :
    Tensor20 p := by
  have room : p.M * (2 * bCol p).natAbs + p.bProj.natAbs < p.q := by
    have h := Nat.mul_le_mul_right p.bProj.toNat (show 1 ≤ p.deltaMax.toNat by
      have := s.delta
      omega)
    rw [show (2*bCol p).natAbs = (2*bCol p).toNat by have := s.col; omega]
    have := s.proj
    omega
  exact ⟨tensor_bin1_reference_clearing s 128 128 64 (by decide) (by decide)
      width.symm margin,
    tensor_draw (a := 128) (by decide) width rows room⟩

/-- Single-block parameters only. This does not identify the global
projection with multiple independently keyed stacks. -/
theorem deployed_tensor20 :
    Tensor20 (deployedB4GramParams 1024) ∧ Tensor20 (deployedPm60GramParams 128 1024) := by
  have cert := deployed_b4_and_pm60_strict_radii_certified
  exact ⟨tensor20 cert.1.1 rfl (by decide) (by decide +kernel),
    tensor20 cert.2.2.1.1 rfl (by decide) (by decide +kernel)⟩

end Spliff.WholeSystemSecurity.RewindBridge
