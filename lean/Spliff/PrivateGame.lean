import Spliff.PrivateFixture

/-!
# Interactive extraction for two linked private product tables

The only public wire in each row besides the two constants is the
product. The port matrix never reads either factor. The expanded
cone includes both factors, all complements and both product rows.
The strategy supplies the clear messages for one fixed key. The game
retains the original commitment and one header across row resamplings.

The copy between private wires is a separate link obligation on the
returned matrix. This module proves the table, response and image
properties behind that interface. It assumes a clear game, leaving the
derivation of its checks from the masked protocol to other layers.
-/
namespace Spliff.WholeSystemSecurity.PrivateGame

open PositiveConeGram.SchwartzZippel PositiveConeGram.Extraction
open PositiveConeGram.SecurityReduction PositiveConeGram.GameExtractor
open PositiveConeGram.TopLevel PositiveConeGram.Gates
open Spliff.PaperProofs Spliff.InteractiveRewinding
open Spliff.SingleRingZeroBridge (P60)
open Spliff.UnifiedProtocol (BIN1_R foldedTau)
open PrivateFixture Folded Table RewindBridge

set_option autoImplicit false
set_option maxHeartbeats 900000
set_option maxRecDepth 8192
set_option exponentiation.threshold 4096

/-- Two 12-ring images, one per pair of physical panels.
Each Y limb may use the full signed 15-bit range. -/
def params : GramParams :=
  { ConfidenceTheorems.deployedPm60GramParams 128 16 with
    kappa := 24, bProj := 32 * 16793600 }

theorem strict : Strict params := by constructor <;> decide +kernel

theorem alphabet : ChallengeAlphabet params int8ChallengeAlphabet :=
  SingleRingZeroBridge.Shared.int8PM60

local instance draw : ProjectionLaw params := tensorBin1 params 8 8 4

theorem clearing : Clearing params (7^768) (8^768) :=
  ConfidenceTheorems.tensor_bin1_reference_clearing strict 8 8 4 (by decide)
    (by decide) rfl (by decide +kernel)

def unit (i : Nat) : Vec := fun k => if k = i then 1 else 0

private theorem unit_ip (n i : Nat) (x : Vec) :
    ip n (unit i) x = if i < n then x i else 0 := by
  unfold ip unit
  induction n with
  | zero => simp [sumR]
  | succ n ih =>
    rw [sumR,ih]
    by_cases e : n = i
    · subst n; simp
    · simp [e,show i < n+1 ↔ i < n by omega]

private theorem at_wire {n i : Nat} (h : i < n) (x : Vec) :
    ip n (unit i) x = x i := (unit_ip n i x).trans (ite_eq_left h)

def pairRows (q : Panel 128) (i : Nat) : List Vec :=
  [unit (q.base+i),fun k => unit (q.base+1) k - unit (q.base+i) k]

def gateRows (q : Panel 128) : List Vec :=
  [unit (q.base+2),fun k => unit (q.base+3) k + unit (q.base+4) k - 2*unit (q.base+2) k]

def coneRows (ps : List (Panel 128)) : List Vec :=
  ps.flatMap fun q => (List.range q.table.numWires).flatMap (pairRows q) ++ gateRows q

def rowAt (rows : List Vec) (i : Nat) : Vec := rows[i]?.getD (fun _ => 0)

private theorem enumerate (l : List Vec) (f : Vec → Int) :
    (List.range l.length).map (fun i => f (rowAt l i)) = l.map f := by
  apply List.ext_getElem
  · simp
  intro i hi _
  have h : i < l.length := by simpa using hi
  simp [rowAt,h]

variable {pub : Nat → Bool} {q : Panel 128}

def product : Srel.SparseRow := ⟨#[(2,1)], .product 3 4⟩

private theorem shape (h : q ∈ panels pub) :
    q.base + q.table.numWires ≤ params.M ∧ q.complements = true ∧
    q.table.numWires = 5 ∧ q.table.publicTies = 1 ∧ q.table.onehotChunks.toList = [] ∧
    q.table.constraints.toList = [product] := by
  obtain ⟨t,_,hm⟩ := List.mem_flatMap.mp h
  obtain ⟨p,hp,rfl⟩ := List.mem_map.mp hm
  have hp := List.mem_range.mp hp
  refine ⟨?_,rfl,rfl,rfl,rfl,rfl⟩
  change 64*(2*t.toNat+p)+5 ≤ 256
  cases t <;> simp <;> omega

private theorem pair_eval (h : q ∈ panels pub) (i : Nat) (hi : i < q.table.numWires) (x : Vec) :
    (pairRows q i).map (fun row => ip params.M row x) =
      physicalRows (localWires q x) q.complements i := by
  obtain ⟨inside,extra,size,_⟩ := shape h
  have wire := at_wire (show q.base + i < params.M by omega) x
  have one := at_wire (show q.base + 1 < params.M by omega) x
  simp only [pairRows,List.map_cons,List.map_nil,physicalRows,extra,↓reduceIte,localWires]
  unfold ip at *
  simp only [Int.sub_mul,sumR_sub_ext,wire,one]

private theorem gate_eval (h : q ∈ panels pub) (x : Vec) :
    (gateRows q).map (fun row => ip params.M row x) = virtual (localWires q x) product := by
  obtain ⟨inside,_,size,_⟩ := shape h
  have z := at_wire (show q.base + 2 < params.M by omega) x
  have a := at_wire (show q.base + 3 < params.M by omega) x
  have b := at_wire (show q.base + 4 < params.M by omega) x
  have output : Table.output (localWires q x) product = x (q.base+2) := by
    change 1 * (2:Int)^0 * x (q.base+2) + 0 = _
    simp
  simp only [gateRows,List.map_cons,List.map_nil]
  change _ = [Table.output (localWires q x) product,
    x (q.base+3) + x (q.base+4) - 2*Table.output (localWires q x) product]
  rw [output]
  unfold ip at *
  simp only [Int.sub_mul, Int.add_mul, Int.mul_assoc, sumR_sub_ext,sumR_add_ext,
    sumR_mul_left_ext,z,a,b]

private theorem map_flat {α β γ : Type} (l : List α) (f : α → List β)
    (k : β → γ) (v : α → List γ) (h : ∀ a ∈ l, (f a).map k = v a) :
    (l.flatMap f).map k = l.flatMap v := by
  induction l with
  | nil => rfl
  | cons a l ih =>
    rw [List.flatMap_cons,List.map_append,h a (.head _),List.flatMap_cons,
      ih (fun b hb => h b (.tail _ hb))]

private theorem enumerate_affine (n : Nat) (l : List Vec) (x : Vec) (a : Nat) :
    (List.range l.length).map (perColAffineWire n (rowAt l) (fun _ _ => 0) a x) =
      l.map (fun row => ip n row x) := by
  unfold perColAffineWire
  simp only [Int.add_zero]
  exact enumerate l (fun row => ip n row x)


theorem expansion (pub : Nat → Bool) (x : Vec) :
    (coneRows (panels pub)).map (fun row => ip params.M row x) = V (panels pub) x := by
  unfold coneRows V
  apply map_flat
  intro q hq
  simp only [cone,(shape hq).2.2.2.2.2,List.flatMap_cons,List.flatMap_nil,
    List.append_nil,List.map_append,gate_eval hq]
  exact congrArg (· ++ virtual (localWires q x) product)
    (map_flat _ _ _ _ fun i hi => pair_eval hq i (List.mem_range.mp hi) x)

theorem count (pub : Nat → Bool) : (coneRows (panels pub)).length = 48 := rfl

/-- One strategy after fixing its tape and key. The reply arguments are
the tensor J and Alpha in row-major order, so Alpha a k is the scalar
for column a in response k. -/
structure Strategy where
  C : Mat
  header : Mat → Mat × Mat
  reply : Mat → Mat → Mat

/-- Index by tensor coordinate. The two private positions of each
ring are null rows. Positions 5 through 63 implement the padding check. -/
def ports (r : Nat) : Vec :=
  if r%64 = 3 ∨ r%64 = 4 then fun _ => 0 else unit r

def target (pub : Nat → Bool) (a r : Nat) : Int :=
  let t := r / 128
  let p := r / 64 % 2
  if p = 0 ∨ a = 0 then
    if r%64 = 1 then 1 else if r%64 = 2 then (pub (t*129 + (p*128+a))).toNat else 0
  else 0

def game (pub : Nat → Bool) (P : Strategy) : InteractiveResamplingGame params where
  N := (coneRows (panels pub)).length
  nPub := params.M
  L := rowAt (coneRows (panels pub))
  c_col := fun _ _ => 0
  O := ports
  U := target pub
  commit _ := P.C
  header _ := P.header
  reply _ := P.reply

/-- Neither private factor contributes to any linear public observation. -/
theorem factor_private {i : Nat} (h : i%64 = 3 ∨ i%64 = 4) (r : Nat) :
    ports r i = 0 := by
  unfold ports unit
  split
  · rfl
  dsimp only
  split
  · subst i; contradiction
  rfl

variable {P : Strategy}

private theorem read (hq : q ∈ panels pub) (a : Fin 128) (i : Nat) (hi : i < 3) :
    Reads (game pub P) a (fun x => localWires q x i)
      (if a.val < q.active then
         if i = 1 then 1 else if i = 2 then (q.publicBits a 0).toNat else 0
       else 0) := by
  obtain ⟨inside,_,size,_⟩ := shape hq
  have good : q.base+i < params.M := by omega
  refine ⟨q.base+i,good,?_,?_⟩
  · intro x
    change ip params.M (ports (q.base+i)) x = _
    obtain ⟨t,_,hm⟩ := List.mem_flatMap.mp hq
    obtain ⟨p,_,rfl⟩ := List.mem_map.mp hm
    rw [ports,ite_eq_right (by dsimp only [panel]; omega)]
    exact at_wire good x
  change target pub a.val (q.base+i) = _
  obtain ⟨t,_,hm⟩ := List.mem_flatMap.mp hq
  obtain ⟨p,hp,rfl⟩ := List.mem_map.mp hm
  have hp := List.mem_range.mp hp
  let n := 64*(2*t.toNat+p)+i
  have index : n / 128 = t.toNat ∧ n / 64 % 2 = p ∧ n % 64 = i := by
    unfold n
    omega
  have live : (p = 0 ∨ a.val = 0) ↔ a.val < (if p = 0 then 128 else 1) := by
    split <;> omega
  simp only [panel,target,show 64*(2*t.toNat+p)+i = n from rfl,index.1,index.2.1,
    index.2.2,live,Nat.add_zero]
  split <;> rfl


theorem compiles (pub : Nat → Bool) (P : Strategy) :
    Compiles (game pub P) (panels pub) := by
  constructor
  · exact fun _ h => (shape h).1
  · intro q hq x
    obtain ⟨_,_,size,ties,chunks,gates⟩ := shape hq
    simp [Layout,size,ties,chunks,gates,product,Srel.TermsInBounds,Table.decode]
  · intro a x
    dsimp only [game]
    rw [enumerate_affine]
    exact (expansion pub x).symm
  · intro q hq a
    exact read hq a 1 (by decide)
  · intro q hq a ha
    have h := read (P := P) hq a 0 (by decide)
    rw [ite_eq_left ha] at h
    exact h
  · intro q hq a ha i hi
    rw [(shape hq).2.2.2.1] at hi
    obtain rfl : i = 0 := by omega
    have h := read (P := P) hq a 2 (by decide)
    rw [ite_eq_left ha] at h
    exact h
  · intro q hq a ha c hc
    simp [(shape hq).2.2.2.2.1] at hc
  intro q hq a ha row hr kind
  rw [(shape hq).2.2.2.2.2] at hr
  rw [List.mem_singleton.mp hr] at kind
  simp [product] at kind

abbrev experiment (pub : Nat → Bool) (P : Strategy) (A : Mat) :=
  attempts int8ChallengeAlphabet (game pub P) A

variable {A W : Mat} {c : Coins}

/-- Standard tensor draw over the entire four-ring domain. -/
theorem supported_tensor (hc : c ∈ (experiment pub P A).support) :
    ∃ j, TensorDraw params c.J j := by
  have mem {p : GramParams} [law : ProjectionLaw p] {g : InteractiveResamplingGame p}
      {S : List Int} (h : c ∈ (attempts S g A).support) : c.J ∈ law.samples := by
    obtain ⟨J,hJ,h⟩ := List.mem_flatMap.mp h
    obtain ⟨M,_,h⟩ := List.mem_flatMap.mp h
    obtain ⟨rs,_,h⟩ := List.mem_flatMap.mp h
    have eq : c = ⟨J,M,rs⟩ := List.mem_singleton.mp h
    rw [eq]
    exact hJ
  exact tensor_draw (n := 8) (a := 8) (by decide) rfl (by decide)
    (by decide +kernel) c.J (mem hc)


def RingPadding (Z : Columns) : Prop :=
  ∀ a, ∀ i, i < 256 → 5 ≤ i%64 → Z a i = 0

theorem ring_padding (hw : Witness (game pub P) A W) :
    RingPadding (fun a => W a.val) := by
  intro a i hi hp
  have h := (hw a.val a.isLt).2.2.2 i hi
  change ip params.M (ports i) (W a.val) = target pub a.val i at h
  rw [ports,ite_eq_right (by omega),at_wire (show i < params.M from hi)] at h
  change W a.val i = 0
  rw [h]
  simp [target,show i%64 ≠ 1 by omega,show i%64 ≠ 2 by omega]

/-- The two secret factors can be read directly as signed quotients
of the changed response entry by its challenge delta. In particular
there is no function of the public product in the recovery formula. -/
theorem row_values (hc : c ∈ (experiment pub P A).support)
    (ok : checked (game pub P) A c = some W) (a : Fin 128) :
    let t := transcript (game pub P) A c
    delta t a.val ≠ 0 ∧ ∀ i, i < 256 → W a.val i = dz t a.val i / delta t a.val := by
  obtain ⟨full,cl,_⟩ := extract_spec (checked_iff.mp ok).1
  have nz := (realized alphabet hc full).changed a.val a.isLt
  refine ⟨nz,?_⟩
  intro i hi
  rw [cl a.val a.isLt i hi,Int.mul_ediv_cancel_left _ nz]

/-- The prover fixes C before the draw and Y,G before Alpha. The four
physical panels, the Gram matrix, the projection and all 18 replies use
exactly the matrix recovered by the row-difference extractor. -/
theorem output (hc : c ∈ (experiment pub P A).support)
    (ok : checked (game pub P) A c = some W) :
    Witness (game pub P) A W ∧
    Cleared params (transcript (game pub P) A c) W ∧
    (∃ j, TensorDraw params c.J j ∧
      BasisChecks (panels pub) j (readout (game pub P) A c.J W)) ∧
    Responses params (transcript (game pub P) A c) W ∧
    TablesValid (panels pub) (fun a => W a.val) ∧ RingPadding (fun a => W a.val) := by
  obtain ⟨j,hj⟩ := supported_tensor hc
  obtain ⟨hw,cl,basis,same⟩ := checked_output (compiles pub P) strict alphabet hc hj ok
  exact ⟨hw,cl,⟨j,hj,basis⟩,same,(basis_extraction basis).1,ring_padding hw⟩

/-- Conditional on an identified tensor draw, the returned Y and G are
the two matrices of the prover's single header at that draw. -/
theorem actual_header {j : TensorBin1} (hc : c ∈ (experiment pub P A).support)
    (hj : TensorDraw params c.J j) (ok : checked (game pub P) A c = some W) :
    (∀ a : Fin 128, ∀ r : Fin BIN1_R,
      (P.header c.J).1 a.val r.val = ip 256 (j.entry r) (W a.val)) ∧
    (∀ a b : Fin 128, (P.header c.J).2 a.val b.val =
      listDot (V (panels pub) (W a.val)) (V (panels pub) (W b.val))) ∧
    (∀ k : Fin foldedTau, ∀ i, i < 256 →
      P.reply c.J (matOfCols c.M) k.val i =
        mix (fun a : Fin 128 => W a.val) (fun a => c.M k.val a.val) i) := by
  obtain ⟨_,_,basis,same⟩ := checked_output (compiles pub P) strict alphabet hc hj ok
  refine ⟨?_,fun a b => (basis.v7 a b).symm,fun k => same k.val k.isLt⟩
  intro a r
  have eq := basis.v5 a r
  rw [hj.width] at eq
  exact eq.symm

def statistical := Frac.ofDiv 129 (255 ^ 18) + epsGramExact 255 18 +
  Frac.ofDiv (128 * 7 ^ 768) (8 ^ 768)

theorem statistical_error : statistical < Frac.twoNeg 133 := by decide +kernel

/-- Per-key bound in the actual 8 × 8 × 4 finite draw. Both reduction
probabilities remain explicit for the private game. -/
theorem acceptance_bound (pub : Nat → Bool) (P : Strategy) (A : Mat) :
    let g := game pub P
    acceptance int8ChallengeAlphabet g A ≤
      (experiment pub P A).prob (fun c => (checked g A c).isSome) + statistical +
      (runBcons int8ChallengeAlphabet g A).prob (won params A (betaConsUncond params)) +
      (runBuniqWald int8ChallengeAlphabet g A).prob (won params A (betaUniq params)) := by
  have bound := checked_probability clearing strict alphabet (by decide) (game pub P) A
  rw [int8ChallengeAlphabet_length] at bound
  exact bound


/-! Both images use the same 512-ring key. The first two rings carry
the two panels of one table, and the remaining 510 are zero. -/

def rowIndex (t : Bool) (r : Nat) := 768 * t.toNat + r

def slice (t : Bool) (x : Vec) : Vec := fun i =>
  if i < 128 then x (128*t.toNat+i) else 0

def stack (key : Mat) : Mat := fun r i =>
  if r < 768 then (if i < 128 then key r i else 0)
  else (if i < 128 then 0 else key (r-768) (i-128))

private theorem splitSum (m n : Nat) (f : Vec) :
    sumR (m+n) f = sumR m f + sumR n (fun i => f (m+i)) := by
  induction n with
  | zero => simp [sumR]
  | succ n ih =>
    rw [← Nat.add_assoc]
    simp only [sumR,ih,Int.add_assoc]

private theorem truncateSum {m n : Nat} (le : m ≤ n) {f g : Vec}
    (same : ∀ i, i < m → f i = g i) (zero : ∀ i, m ≤ i → f i = 0) :
    sumR n f = sumR m g := by
  rw [← Nat.add_sub_of_le le,splitSum, sumR_congr_ext m f g same]
  have e : (fun i => f (m+i)) = fun _ => 0 := funext fun i => zero _ (by omega)
  rw [e,sumR_zero_const,Int.add_zero]

theorem slice_ip (t : Bool) (row x : Vec) :
    ip 32768 row (slice t x) = ip 128 row (fun i => x (128*t.toNat+i)) := by
  apply truncateSum (by decide)
  · intro i hi; simp [slice,hi]
  intro i hi; simp [slice,Nat.not_lt.mpr hi]

theorem stack_ip (key : Mat) (t : Bool) {r : Nat} (hr : r < 768) (x : Vec) :
    ip params.M (stack key (rowIndex t r)) x = ip 32768 (key r) (slice t x) := by
  rw [slice_ip]
  unfold ip
  rw [show params.M = 128+128 from rfl,splitSum]
  cases t
  · have head (i : Nat) (hi : i < 128) :
        stack key (rowIndex false r) i = key r i := by simp [stack,rowIndex,hr,hi]
    have tail (i : Nat) : stack key (rowIndex false r) (128+i) = 0 := by
      simp [stack,rowIndex,hr,show ¬128+i < 128 by omega]
    simp only [tail,Int.zero_mul,sumR_zero_const,Int.add_zero]
    apply sumR_congr_ext
    intro i hi
    simp [head i hi]
  · have head : sumR 128 (fun i => stack key (rowIndex true r) i * x i) = 0 := by
      refine Eq.trans ?_ (sumR_zero_const 128)
      apply sumR_congr_ext
      intro i hi
      simp [stack,rowIndex,hi,show ¬768+r < 768 by omega]
    rw [head,Int.zero_add]
    apply sumR_congr_ext
    intro i _
    simp [stack,rowIndex,show ¬768+r < 768 by omega,show ¬128+i < 128 by omega]

private theorem row_bound (t : Bool) {r : Nat} (hr : r < 768) :
    rowIndex t r < nSis params := by
  change 768 * t.toNat + r < 1536
  cases t <;> simp <;> omega

/-- Both physical C images open to the same extracted columns.
No commitment to either secret is taken as an additional input. -/
theorem opens_images {key : Mat} (hc : c ∈ (experiment pub P (stack key)).support)
    (ok : checked (game pub P) (stack key) c = some W) (t : Bool) (a : Fin 128)
    (r : Nat) (hr : r < 768) :
    ip 32768 (key r) (slice t (W a.val)) % (P60 : Int) =
      P.C a.val (rowIndex t r) % (P60 : Int) := by
  rw [← stack_ip key t hr]
  exact ((output hc ok).1 a.val a.isLt).1 _ (row_bound t hr)


/-- Unbatched PM60 equations, with Z given in the tensor order. -/
def ImageChecks (key C α Z : Mat) :=
  ∀ t : Bool, ∀ r, r < 768 → ∀ k, k < 18 →
    ip 32768 (key r) (slice t (Z k)) % (P60 : Int) =
      sumR 128 (fun a => C a (rowIndex t r) * α a k) % (P60 : Int)

theorem v4_iff (key C α Z : Mat) :
    AcceptV4 params (stack key) C α Z ↔ ImageChecks key C α Z := by
  constructor
  · intro h t r hr k hk
    rw [← stack_ip key t hr]
    exact h _ (row_bound t hr) k hk
  intro h i hi k hk
  change i < 1536 at hi
  obtain ⟨t,r,hr,e⟩ : ∃ t r, r < 768 ∧ i = rowIndex t r := by
    by_cases small : i < 768
    · exact ⟨false,i,small,by simp [rowIndex]⟩
    exact ⟨true,i-768,by omega,by simp [rowIndex]; omega⟩
  rw [e,stack_ip key t hr]
  exact h t r hr k hk

/-- The reduction supplies the same collision radius
for the local key. Only the image dimensions change with this projection. -/
def localParams := { params with kappa := 12, M := 32768 }

private theorem slice_norm (t : Bool) (z : Vec) :
    sq 32768 (slice t z) ≤ sq params.M z := by
  have norm : sq 32768 (slice t z) = sq 128 (fun i => z (128*t.toNat+i)) := by
    apply truncateSum (by decide)
    · intro i hi; simp [slice,hi]
    intro i hi; simp [slice,Nat.not_lt.mpr hi]
  rw [norm]
  have split : sq params.M z = sq 128 z + sq 128 (fun i => z (128+i)) :=
    splitSum 128 128 (fun i => z i * z i)
  rw [split]
  cases t
  · simp only [Bool.toNat_false,Nat.mul_zero,Nat.zero_add]
    exact Int.le_add_of_nonneg_right (sq_nonneg _ _)
  · simp only [Bool.toNat_true,Nat.mul_one]
    exact Int.le_add_of_nonneg_left (sq_nonneg _ _)

/-- Each reduction win for the stacked matrix supplies a win at exactly
the same radius on one slice of the reused key. -/
theorem stack_collision {key : Mat} {B : Int} {z : Vec}
    (win : MSISCollisionLe params (stack key) B z) :
    ∃ t : Bool, MSISCollisionLe localParams key B (slice t z) := by
  obtain ⟨⟨i,hi,nz⟩,ker,short⟩ := win
  change i < 256 at hi
  obtain ⟨t,k,hk,e⟩ : ∃ t : Bool, ∃ k, k < 128 ∧ i = 128*t.toNat+k := by
    by_cases h : i < 128
    · exact ⟨false,i,h,by simp⟩
    exact ⟨true,i-128,by omega,by simp; omega⟩
  refine ⟨t,⟨k,by change k < 32768; omega,?_⟩,?_,Int.le_trans (slice_norm t z) short⟩
  · rw [slice,ite_eq_left hk,← e]
    exact nz
  intro r hr
  change r < 768 at hr
  change ip 32768 (key r) (slice t z) % (P60 : Int) = 0
  rw [← stack_ip key t hr]
  exact ker _ (row_bound t hr)


/-- Return a checked slice to the one-key game. -/
def localResult (key : Mat) (B : Int) : Option Vec → Option Vec
  | none => none
  | some z =>
    if msisCollisionLeBool params (stack key) B z then
      if msisCollisionLeBool localParams key B (slice false z)
      then some (slice false z) else some (slice true z)
    else none

def localWin (key : Mat) (B : Int) (o : Option Vec) :=
  won localParams key B (localResult key B o)

theorem localWin_eq (key : Mat) (B : Int) : localWin key B = won params (stack key) B := by
  funext o
  cases o with
  | none => rfl
  | some z =>
    unfold localWin
    rw [localResult]
    rw [won]
    split
    · rename_i win
      rw [win]
      split
      · assumption
      rename_i lost
      obtain ⟨t,h⟩ := stack_collision ((msisCollisionLeBool_eq_true_iff ..).mp win)
      cases t
      · exact False.elim (lost ((msisCollisionLeBool_eq_true_iff ..).mpr h))
      exact (msisCollisionLeBool_eq_true_iff ..).mpr h
    rename_i lost
    exact (Bool.eq_false_iff.mpr lost).symm

/-- The two explicit reductions run the stacked prover experiment but
report their wins on the original 768 × 32768 key. There is no assumption
of independence between the two images and no factor of two in the bound. -/
theorem single_key_bound (pub : Nat → Bool) (P : Strategy) (key : Mat) :
    let g := game pub P
    acceptance int8ChallengeAlphabet g (stack key) ≤
      (experiment pub P (stack key)).prob (fun c => (checked g (stack key) c).isSome) +
      statistical +
      (runBcons int8ChallengeAlphabet g (stack key)).prob (localWin key (betaConsUncond params)) +
      (runBuniqWald int8ChallengeAlphabet g (stack key)).prob (localWin key (betaUniq params)) := by
  dsimp only
  rw [localWin_eq,localWin_eq]
  exact acceptance_bound pub P _


/-- A literal list of the unbatched public obligations. No equation at
offset 3 or 4 appears in either clause. -/
def PublicChecks (pub : Nat → Bool) (α Z : Mat) : Prop :=
  ∀ i, i < 256 → ∀ k, k < 18 →
    (i%64 < 3 → Z k i = sumR 128 (fun a => target pub a i * α a k)) ∧
    (5 ≤ i%64 → Z k i = 0)

private theorem rhs_zero (pub : Nat → Bool) (α : Mat) {i : Nat}
    (hi : 3 ≤ i%64) (k : Nat) :
    sumR 128 (fun a => target pub a i * α a k) = 0 := by
  simp [target, show i%64 ≠ 1 by omega, show i%64 ≠ 2 by omega, sumR_zero_const]

theorem v8_iff (pub : Nat → Bool) (α Z : Mat) :
    AcceptV8 params params.M ports (target pub) α Z ↔ PublicChecks pub α Z := by
  constructor
  · intro h i hi k hk
    have eq := h i hi k hk
    constructor
    · intro visible
      rw [ports,ite_eq_right (by omega),at_wire (show i < params.M from hi)] at eq
      exact eq
    intro pad
    rw [ports,ite_eq_right (by omega),at_wire (show i < params.M from hi)] at eq
    exact eq.trans (rhs_zero pub α (by omega) k)
  intro h i hi k hk
  have row := h i hi k hk
  by_cases hidden : i%64 = 3 ∨ i%64 = 4
  · rw [ports,ite_eq_left hidden]
    change ip params.M (fun _ => 0) (Z k) = sumR 128 _
    rw [rhs_zero pub α (by omega)]
    simp [ip,sumR_zero_const]
  rw [ports,ite_eq_right hidden,at_wire hi]
  by_cases visible : i%64 < 3
  · exact row.1 visible
  exact (row.2 (by omega)).trans (rhs_zero pub α (by omega) k).symm

open PositiveConeGram.AxiomAudit in
#assert_std_axioms
  compiles
  factor_private
  v8_iff
  v4_iff
  output
  row_values
  actual_header
  opens_images
  stack_collision
  statistical_error
  single_key_bound

end Spliff.WholeSystemSecurity.PrivateGame
