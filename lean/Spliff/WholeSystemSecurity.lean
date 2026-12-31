import Spliff.ConfidenceTheorems
import Spliff.Srel
import Spliff.SinterVerifier
import Spliff.PcsSoundness

/-!
# SPLF60 verifier interfaces and integer table semantics

The direct entry point checks bytes given three rows and targets. Deriving those
rows from a relation is a separate step in Rust (`sumcheck::linear_rows`).
The small-radix opening of W0 uses seven quaternary planes and one bit.
That encoding is distinct from the four 15-bit planes of a Gram entry.
Folded extraction starts from PCS chains and algebraic fork conditions
on active and padded columns. It does not derive them from the folded wire parser.
The offsets inside W0 and the key flattening are supplied by the caller.
-/

namespace Spliff.Circuits
open PositiveConeGram.TopLevel Spliff.UnifiedProtocol

/-- A byte port reads three words from the DAG. The final carry is a
stored bit, and the seven intermediate carries are local to the port. -/
structure BytePort (m : Nat) where
  a : Fin 8 → Fin 8 → Fin m
  b : Fin 8 → Fin 8 → Fin m
  s : Fin 8 → Fin 8 → Fin m
  out : Fin m

def portBytes {m : Nat} (w : Fin m → Int) (x : Fin 8 → Fin 8 → Fin m) (j : Nat) : Int :=
  if h : j < 8 then ((List.finRange 8).map fun i => 2^i.val * w (x ⟨j,h⟩ i)).sum else 0

def BytePort.check {m : Nat} (u : BytePort m) (w : Fin m → Int) (packedMode : Bool) :=
  let a := portBytes w u.a
  let b := portBytes w u.b
  let s := portBytes w u.s
  Bytes 8 a ∧ Bytes 8 b ∧ Bytes 8 s ∧
    if packedMode then packed 8 a + packed 8 b = packed 8 s + 2^64 * w u.out
    else ∃ c, CarryChain 8 a b s c ∧ c 8 = w u.out

/-- Arbitrarily many one-hot chunks and carry chains, including overlapping
ports. Byte bounds are retained on both sides, as in the carry theorem. -/
theorem compileDagWithPorts_sat_iff {n m no nu : Nat} (d : ConeDag n m)
    (wf : WfDag d) (distinct : DistinctInputs d) (width : Fin no → Nat)
    (O : ∀ j, Fin (width j) → Fin m) (U : Fin nu → BytePort m) :
    (∃ w, DagRows d w ∧
      (∀ j, ((List.finRange (width j)).map fun i => w (O j i).val).sum = 1) ∧
      ∀ j, (U j).check (fun i => w i.val) false) ↔
    ∃ env, evalDag d env = true ∧
      (∀ j, ∃ y, witnessOfDag d env (O j y).val = 1 ∧
        ∀ i, i ≠ y → witnessOfDag d env (O j i).val = 0) ∧
      ∀ j, (U j).check (fun i => witnessOfDag d env i.val) true := by
  let ports := fun w : Fin m → Int =>
    (∀ j, ((List.finRange (width j)).map fun i => w (O j i)).sum = 1) ∧
    ∀ j, (U j).check w false
  refine (compileDag_restrict_iff d wf distinct ports).trans ?_
  have byte (w : Fin m → Int) (u : BytePort m) : u.check w false ↔ u.check w true := by
    simp only [BytePort.check, Bool.false_eq_true, ↓reduceIte]
    exact and_congr_right fun ha => and_congr_right fun hb => and_congr_right fun hs =>
      virtual_byte_carry_add64_iff _ _ _ ha hb hs _
  apply exists_congr
  intro env
  apply and_congr_right
  intro ok
  apply and_congr _ (forall_congr' fun i => byte _ (U i))
  apply forall_congr'
  intro j
  rw [z_onehot_linear_iff _ (fun i => (compileDag_complete d wf env ok).1 _ (O j i).isLt)]
  constructor
  · rintro ⟨y,h,_⟩
    exact ⟨y,h⟩
  · rintro ⟨y,h⟩
    refine ⟨y,h,fun z hz => ?_⟩
    by_cases e : z = y
    · exact e
    · have := h.2 z e
      exact False.elim (by have := hz.1; omega)

end Spliff.Circuits

namespace Spliff.UnifiedProtocol
open Spliff.SingleRingZeroBridge Slot Spliff.PaperProofs Lean.Grind
open PositiveConeGram.SchwartzZippel

private def histogram : List Nat → Nat → E
  | [], _ => 0
  | j :: js, i => (if i = j then 1 else 0) + 1 * histogram js i

private theorem mass_histogram (cycles : List Nat) (r : List E) :
    cycleMass cycles r = mle (histogram cycles) r := by
  induction cycles with
  | nil => exact (mle_const 0 r).symm
  | cons j js ih =>
    change cyclePoint j r + cycleMass js r =
      mle (fun i => (if i = j then 1 else 0) + (1:E) * histogram js i) r
    rw [mle_lin, Semiring.one_mul, ih]
    rfl

/-- A single uniform vector from S^W. Taking S to enumerate E gives error
at most W/|E|. This is the multilinear coverage check, including duplicates. -/
theorem hotwire_cycle_random_point {W T : Nat} (bound : T ≤ 2^W)
    (cycles : List Nat) (len : cycles.length = T) (bad : ¬ cycles.Perm (List.range T))
    (S : List E) (nd : S.Nodup) :
    ((tuples S W).filter fun r => decide (cycleMass cycles r = ltPrefix T r)).length ≤
      W * S.length ^ (W-1) := by
  let diff := fun i => histogram cycles i + (-1:E) * (if i < T then 1 else 0)
  have test (r : List E) : (cycleMass cycles r = ltPrefix T r) = (mle diff r = 0) := by
    unfold diff
    rw [mass_histogram, hotwire_lt_prefix_closed, mle_lin]
    apply propext
    grind only
  simp only [test]
  apply mle_zero_count_le S nd
  apply Classical.byContradiction
  intro h
  apply bad
  apply (hotwire_cycle_permutation_iff bound cycles len).mp
  intro r hr
  rw [test, ← mle_const (0:E) r]
  apply (mle_eq_iff W _ _).mpr _ r hr
  intro i hi
  exact Classical.byContradiction (fun ne => h ⟨i,hi,ne⟩)

/-- For the univariate grand-product variant, encoding must distinguish
all cycle labels used on either side. Monicity saves one root. -/
theorem hotwire_cycle_product_random_point {T : Nat} (cycles : List Nat)
    (len : cycles.length = T) (bad : ¬ cycles.Perm (List.range T))
    (encode : Nat → E) (decode : E → Nat)
    (faithful : ∀ j, j ∈ cycles ∨ j < T → decode (encode j) = j)
    (S : List E) (nd : S.Nodup) :
    (S.filter fun z => decide (Bus.product (cycles.map encode) z =
      Bus.product ((List.range T).map encode) z)).length ≤ T - 1 := by
  rcases Bus.product_error (cycles.map encode) ((List.range T).map encode)
      (by simp [len]) S nd (fun z => decide (Bus.product (cycles.map encode) z =
        Bus.product ((List.range T).map encode) z)) (fun _ _ => of_decide_eq_true) with perm | hits
  · have recover (xs : List Nat) (h : ∀ j ∈ xs, j ∈ cycles ∨ j < T) :
        (xs.map encode).map decode = xs := by
      rw [List.map_map]
      exact (List.map_congr_left (g := id) fun j hj => faithful j (h j hj)).trans (List.map_id _)
    have p := perm.map decode
    rw [recover _ (fun _ h => .inl h), recover _ (fun _ h => .inr (List.mem_range.mp h))] at p
    exact False.elim (bad p)
  · simpa only [List.length_map,len] using hits

end Spliff.UnifiedProtocol

namespace Spliff.WholeSystemSecurity.ClassicalROM
open PositiveConeGram.SchwartzZippel PositiveConeGram.Extraction
open PositiveConeGram.SecurityReduction PositiveConeGram.GameExtractor PositiveConeGram.TopLevel
open Spliff.PaperProofs Spliff.InteractiveRewinding
open Spliff.AdaptiveQrom Spliff.AdaptiveQrom.Quantum

set_option autoImplicit false
set_option maxHeartbeats 1600000

variable {Q N L : Nat} {p : GramParams}

abbrev Tape (Q : Nat) := Fin Q → Mat

def before (t : Tape Q) (i : Fin Q) : Tape Q :=
  fun k => if k < i then t k else fun _ _ => 0

def put (t : Tape Q) (i : Fin Q) (x : Mat) : Tape Q :=
  fun k => if k = i then x else t k

/-- Lazy sampling, indexed by first occurrence. A slot has independent
projection and challenge answers, of which an ordinary query reads only
one. Repeated queries use their original index. A second-domain query
names its earlier first-domain parent. The final output selects a path.
Include verifier lookups in Q if the output omits either query. -/
structure Prover (Q : Nat) where
  first : Mat → Fin Q → Tape Q → Tape Q → Mat
  second : Mat → Fin Q → Tape Q → Tape Q → Fin Q × (Mat × Mat)
  finish : Mat → Tape Q → Tape Q → Fin Q × Fin Q × Mat

variable (base : InteractiveResamplingGame p) (P : Prover Q) (A : Mat)

/-- Guess the two oracle positions. The commitment sees neither fresh
answer. The header sees J only. Every reply replays the same auxiliary
tapes with both fresh answers installed. -/
def replay (ij : Fin Q × Fin Q) (h g : Tape Q) : InteractiveResamplingGame p :=
  let (i,j) := ij
  { base with
    commit := fun a => P.first a i (before h i) (before g i)
    header := fun a J => (P.second a j (before (put h i J) j) (before g j)).2
    reply := fun a J M => (P.finish a (put h i J) (put g j (matOfCols M))).2.2 }

def accepts (h g : Tape Q) : Bool :=
  let (i,j,z) := P.finish A h g
  let C := P.first A i (before h i) (before g i)
  let (parent,Y,G) := P.second A j (before h j) (before g j)
  decide (i < j ∧ parent = i) &&
    checkPerColPublicIoGramBool p base.N base.nPub base.L base.c_col base.O base.U
      A (h i) C Y G (matOfCols (g j)) z

def hitAt (ij : Fin Q × Fin Q) (h g : Tape Q) : Rat :=
  let out := P.finish A h g
  if (out.1,out.2.1) = ij then bit (accepts base P A h g) else 0

private theorem cut_put (t : Tape Q) {i j : Fin Q} (le : i ≤ j) (x : Mat) :
    before (put t j x) i = before t i := by
  funext k
  by_cases e : k = j
  · subst k; simp [before, show ¬j < i by omega]
  · simp [before, put, e]

theorem replay_bound (ij : Fin Q × Fin Q) (h g : Tape Q) (J M : Mat) :
    hitAt base P A ij (put h ij.1 J) (put g ij.2 M) ≤
    bit (gameAnchorAcceptBool p (replay base P ij h g) A J M) := by
  rcases ij with ⟨i,j⟩
  have nn (b : Bool) : 0 ≤ bit b := by cases b <;> decide
  unfold hitAt
  dsimp only
  cases e : P.finish A (put h i J) (put g j M) with
  | mk a rest =>
    rcases rest with ⟨b,z⟩
    split
    · next eq =>
      obtain ⟨rfl,rfl⟩ := Prod.mk.inj eq
      by_cases lt : a < b
      · simp only [accepts, e, cut_put _ (Fin.le_refl _), cut_put _ (Fin.le_of_lt lt),
          replay, gameAnchorAcceptBool, show ∀ t k x, put (Q := Q) t k x k = x by simp [put],
          show matOfCols (matOfCols M) = M from rfl]
        exact (show ∀ a b, bit (a && b) ≤ bit b by intro a b; cases a <;> cases b <;> decide) _ _
      · simp only [accepts, e, lt, false_and, decide_false, Bool.false_and]
        exact nn _
    · exact nn _

private theorem size_pos (Q N : Nat) [NeZero N] : 0 < (allOracles (Fin Q) N).length := by
  rw [allOracles_length]
  exact Nat.pow_pos (Nat.pos_of_ne_zero (NeZero.ne N))

private theorem swap_one [NeZero N] (i : Fin Q) (f : Oracle (Fin Q) N → Rat) :
    avg (allOracles (Fin Q) N) f = avg (allOracles (Fin Q) N) fun h =>
      avg (enum (Fin N)) fun z => f (update h i z) := by
  have pos : 0 < (enum (Fin N)).length := by
    change 0 < (List.finRange N).length
    rw [List.length_finRange]
    exact Nat.pos_of_ne_zero (NeZero.ne N)
  simpa only [avg_const pos] using (oracle_swap i (fun H (_ : Fin N) => f H)).symm

private theorem swap_two [NeZero N] [NeZero L] (i j : Fin Q)
    (f : Oracle (Fin Q) N → Oracle (Fin Q) L → Rat) :
    (avg (allOracles (Fin Q) N) fun h => avg (allOracles (Fin Q) L) (f h)) =
    avg (allOracles (Fin Q) N) fun h => avg (allOracles (Fin Q) L) fun g =>
      avg (enum (Fin N)) fun z => avg (enum (Fin L)) fun t => f (update h i z) (update g j t) := by
  rw [swap_one i]
  apply congrArg (avg _)
  funext h
  rw [avg_swap (allOracles (Fin Q) L) (enum (Fin N))]
  apply congrArg (avg _)
  funext z
  exact swap_one j _

def readTape (l : List Mat) (h : Oracle (Fin Q) l.length) : Tape Q := fun i => l.get (h i)

private theorem read_update (l : List Mat) (h : Oracle (Fin Q) l.length) (i : Fin Q)
    (z : Fin l.length) : readTape l (update h i z) = put (readTape l h) i (l.get z) := by
  funext k
  by_cases e : k = i <;> simp [readTape, update, put, e]

private theorem indices (l : List Mat) (f : Mat → Rat) :
    avg (enum (Fin l.length)) (fun i => f (l.get i)) = avg l f := by
  change avg (List.finRange l.length) _ = _
  have eq : (List.finRange l.length).map l.get = l := by
    apply List.ext_getElem (by simp)
    intro i _ _
    simp
  unfold avg
  rw [List.length_finRange]
  have e := congrArg (List.map f) eq
  simp only [List.map_map, Function.comp_def] at e
  rw [e]

def pairs (q : Nat) := (List.finRange q).flatMap fun i => (List.finRange q).map (Prod.mk i)

private theorem count_pairs : (pairs Q).length = Q * Q := by
  suffices ∀ l : List (Fin Q),
      (l.flatMap fun i => (List.finRange Q).map (Prod.mk i)).length = l.length * Q by
    simpa [pairs] using this (List.finRange Q)
  intro l
  induction l with
  | nil => simp
  | cons a l ih => rw [List.flatMap_cons,List.length_append,ih,List.length_map,
      List.length_finRange,List.length_cons,Nat.succ_mul,Nat.add_comm]

variable [law : ProjectionLaw p] (S : List Int) {num den : Nat}

def charge (num den : Nat) (g : InteractiveResamplingGame p) (A : Mat) : Rat :=
  value ((runExtractor S g A).prob Option.isSome +
      (Frac.ofDiv (p.K + 1) (S.length ^ p.tau) + epsGramExact S.length p.tau +
        Frac.ofDiv (p.K * num) den) +
      (runBcons S g A).prob (won p A (betaConsUncond p)) +
      (runBuniqWald S g A).prob (won p A (betaUniq p)))

/-- Classical two-query guessing reduction with the actual Wald extractor.
A deterministic prover may choose its final path adaptively. The RHS
averages over a uniformly guessed pair and both independent oracle tapes.
The Q² multiplies the interactive extraction, error and collision terms. -/
theorem fiat_shamir_gram_rom_extraction (positive : 0 < Q)
    (clear : Clearing p num den) (strict : Strict p) (alphabet : ChallengeAlphabet p S)
    (rounds : 1 ≤ p.tau) [NeZero law.samples.length] [NeZero (matrices S p.K p.tau).length] :
    let js := law.samples
    let ms := matrices S p.K p.tau
    let hs := allOracles (Fin Q) js.length
    let gs := allOracles (Fin Q) ms.length
    (∀ ij h g W, some W ∈ (runExtractor S (replay base P ij h g) A).support →
      Witness (replay base P ij h g) A W) ∧
    (avg hs fun h => avg gs fun g =>
      bit (accepts base P A (readTape js h) (readTape ms g))) ≤
    ((Q*Q : Nat) : Rat) * avg (pairs Q) fun ij => avg hs fun h => avg gs fun g =>
      charge S num den (replay base P ij (readTape js h) (readTape ms g)) A := by
  intro js ms hs gs
  refine ⟨fun ij h g => (finite_draw_extraction clear strict alphabet rounds _ A).1, ?_⟩
  let f := fun ij h g => hitAt base P A ij (readTape js h) (readTape ms g)
  have union (h g) : bit (accepts base P A (readTape js h) (readTape ms g)) ≤
      ((pairs Q).map fun ij => f ij h g).sum := by
    let out := P.finish A (readTape js h) (readTape ms g)
    have mem : (out.1,out.2.1) ∈ pairs Q := List.mem_flatMap.mpr
      ⟨_,List.mem_finRange _,List.mem_map.mpr ⟨_,List.mem_finRange _,rfl⟩⟩
    have nn (ij) : 0 ≤ f ij h g := by unfold f hitAt bit; dsimp only; split <;> first | decide | split <;> decide
    simpa only [f, hitAt, out, ↓reduceIte] using term_le _ (fun ij => f ij h g) nn _ mem
  have hp : 0 < hs.length := size_pos _ _
  have gp : 0 < gs.length := size_pos _ _
  refine Rat.le_trans (avg_mono hp fun h _ => avg_mono gp fun g _ => union h g) ?_
  have scale (k : Fin Q × Fin Q → Rat) :
      ((Q*Q : Nat) : Rat) * avg (pairs Q) k = ((pairs Q).map k).sum := by
    rw [avg,count_pairs,Rat.mul_comm,Rat.div_mul_cancel
      (Rat.ne_of_gt (Rat.natCast_pos.mpr (Nat.mul_pos positive positive)))]
  rw [scale]
  simp only [avg_sum]
  apply rsum_le
  intro ij _
  rw [swap_two ij.1 ij.2 (f ij)]
  apply avg_mono hp
  intro h _
  apply avg_mono gp
  intro g _
  refine Rat.le_trans ?_ (finite_draw_extraction clear strict alphabet rounds
    (replay base P ij (readTape js h) (readTape ms g)) A).2
  rw [← indices law.samples]
  apply avg_mono (by change 0 < (List.finRange _).length; rw [List.length_finRange]; exact law.nonempty)
  intro z _
  rw [← indices (matrices S p.K p.tau)]
  apply avg_mono (by change 0 < (List.finRange _).length; rw [List.length_finRange]
                     exact Nat.pos_of_ne_zero (NeZero.ne _))
  intro t _
  simp only [f, read_update]
  exact replay_bound base P A ij _ _ _ _

/-- An out-of-order header query can name a projection before seeing
the reply to the corresponding commitment query. Charge its probability
to the largest atom of the projection law, including repeated samples. -/
abbrev Prediction (Q : Nat) := Fin Q → Tape Q → Tape Q → Mat

open Classical in
noncomputable def guessed (guess : Prediction Q) (ij : Fin Q × Fin Q) (h g : Tape Q) :=
  decide (ij.2 < ij.1 ∧ guess ij.2 (before h ij.2) (before g ij.2) = h ij.1)

noncomputable def acceptsEitherOrder (guess : Prediction Q) (h g : Tape Q) : Bool :=
  let (i,j,z) := P.finish A h g
  let C := P.first A i (before h i) (before g i)
  let (_,Y,G) := P.second A j (before h j) (before g j)
  accepts base P A h g || (guessed guess (i,j) h g &&
    checkPerColPublicIoGramBool p base.N base.nPub base.L base.c_col base.O base.U
      A (h i) C Y G (matOfCols (g j)) z)

private theorem avg_pair {X : Type} (l : List X) (f g : X → Rat) :
    avg l (fun x => f x + g x) = avg l f + avg l g := by
  simpa only [List.map_cons,List.map_nil,List.sum_cons,List.sum_nil,Rat.add_zero,
    Bool.false_eq_true,↓reduceIte] using avg_sum l [true,false] (fun x b => if b then f x else g x)

open Classical in
theorem fiat_shamir_any_order (positive : 0 < Q)
    (guess : Prediction Q) {δ : Rat} (nn : 0 ≤ δ)
    (atom : ∀ x, avg law.samples (fun y => bit (decide (x = y))) ≤ δ)
    (clear : Clearing p num den) (strict : Strict p) (alphabet : ChallengeAlphabet p S)
    (rounds : 1 ≤ p.tau) [NeZero law.samples.length] [NeZero (matrices S p.K p.tau).length] :
    let js := law.samples
    let ms := matrices S p.K p.tau
    let hs := allOracles (Fin Q) js.length
    let gs := allOracles (Fin Q) ms.length
    (avg hs fun h => avg gs fun g =>
      bit (acceptsEitherOrder base P A guess (readTape js h) (readTape ms g))) ≤
    ((Q*Q : Nat) : Rat) * (avg (pairs Q) (fun ij => avg hs fun h => avg gs fun g =>
      charge S num den (replay base P ij (readTape js h) (readTape ms g)) A) + δ) := by
  intro js ms hs gs
  have plus {a b c d : Rat} (h : a ≤ b) (e : c ≤ d) : a+c ≤ b+d := by grind
  let early := fun h g ij => bit (guessed guess ij (readTape js h) (readTape ms g))
  have union (h g : Tape Q) :
      bit (acceptsEitherOrder base P A guess h g) ≤ bit (accepts base P A h g) +
        ((pairs Q).map fun ij => bit (guessed guess ij h g)).sum := by
    let out := P.finish A h g
    have mem : (out.1,out.2.1) ∈ pairs Q := List.mem_flatMap.mpr
      ⟨_,List.mem_finRange _,List.mem_map.mpr ⟨_,List.mem_finRange _,rfl⟩⟩
    have pos ij : 0 ≤ bit (guessed guess ij h g) := by cases guessed guess ij h g <;> decide
    have bound := term_le _ _ pos _ mem
    have or (x y z : Bool) : bit (x || (y && z)) ≤ bit x + bit y := by
      cases x <;> cases y <;> cases z <;> decide +kernel
    exact Rat.le_trans (or _ _ _) (plus Rat.le_refl bound)
  have hp : 0 < hs.length := size_pos _ _
  have gp : 0 < gs.length := size_pos _ _
  refine Rat.le_trans (avg_mono hp fun h _ => avg_mono gp fun g _ => union _ _) ?_
  rw [Rat.mul_add]
  simp only [avg_pair]
  refine plus (fiat_shamir_gram_rom_extraction base P A S positive clear strict
    alphabet rounds).2 ?_
  change (avg hs fun h => avg gs fun g => ((pairs Q).map (early h g)).sum) ≤ _
  simp only [avg_sum]
  rw [← count_pairs, ← rsum_const]
  apply rsum_le
  intro ij _
  rw [swap_one ij.1]
  refine Rat.le_trans (avg_mono hp (g := fun _ => δ) ?_) (by rw [avg_const hp]; exact Rat.le_refl)
  intro h _
  rw [avg_swap]
  refine Rat.le_trans (avg_mono gp (g := fun _ => δ) ?_) (by rw [avg_const gp]; exact Rat.le_refl)
  intro g _
  have live : 0 < (enum (Fin js.length)).length := by
    change 0 < (List.finRange _).length
    rw [List.length_finRange]
    exact law.nonempty
  by_cases lt : ij.2 < ij.1
  · have hδ := atom (guess ij.2 (before (readTape js h) ij.2) (before (readTape ms g) ij.2))
    rw [← indices] at hδ
    simpa only [early, guessed, read_update, cut_put _ (Fin.le_of_lt lt),
      show ∀ t k x, put (Q := Q) t k x k = x by simp [put], lt, true_and] using hδ
  · simp only [early,guessed,lt,false_and,decide_false,avg_const live]
    exact nn

end Spliff.WholeSystemSecurity.ClassicalROM

namespace Spliff.WholeSystemSecurity

open Lean.Grind Spliff.UnifiedProtocol Spliff.SinterVerifier.Splf60V2
open PositiveConeGram.Gates Spliff.SingleRingZeroBridge

set_option autoImplicit false
set_option maxHeartbeats 1600000
set_option maxRecDepth 8192
attribute [local instance] Semiring.natCast Ring.intCast

/-- Both statistical wire tags select the same key. -/
inductive DeployedKeyId where
  | pcsUniversal12   -- Universal delegated PCS key: `PCS_RANK = 12` (`n = 768`), `q = P60`
  | termCompact22    -- 1-col terminal `CompactZk`: `PM60_RANK = 22` (`n = 1,408`), `k = 24, cOp = 80`
  | termZeroAbort24  -- 1-col terminal `ZeroAbortZk`: `PM60_RANK = 24` (`n = 1,536`), `k = 25, cOp = 160`
  | termStatLhl26    -- 1-col terminal `StatisticalLhlZk`: `PM60_RANK = 26` (`n = 1,664`), `k = 26, cOp = 160`
  | stage1B4Rank6    -- Stage-1 `B4` Gram commitment key: `B4_RANK = 6` (`n = 1,536, d = 256`), `q = Q_B4_DEPLOYED`
  deriving DecidableEq, Repr

/-- Modulus `q` of each deployed commitment key. -/
def keyModulus : DeployedKeyId → Nat
  | .pcsUniversal12  => P60
  | .termCompact22   => P60
  | .termZeroAbort24 => P60
  | .termStatLhl26   => P60
  | .stage1B4Rank6   => Spliff.ConfidenceTheorems.Q_B4_DEPLOYED

/-- Module rank `κ` of each deployed commitment key. -/
def keyRank : DeployedKeyId → Nat
  | .pcsUniversal12  => FastHidingPcs.PCS_RANK_FAST
  | .termCompact22   => 22
  | .termZeroAbort24 => 24
  | .termStatLhl26   => 26
  | .stage1B4Rank6   => B4_RANK

/-- Cyclotomic ring degree `d` of each deployed commitment key (`64` for `R_60`, `256` for `B4`). -/
def keyRingDeg : DeployedKeyId → Nat
  | .pcsUniversal12  => 64
  | .termCompact22   => 64
  | .termZeroAbort24 => 64
  | .termStatLhl26   => 64
  | .stage1B4Rank6   => 256

/-- Total `ℤ_q`-row dimension `n = κ · d`. -/
def keyDim (id : DeployedKeyId) : Nat :=
  keyRank id * keyRingDeg id

/-- Coordinate budgets. The PCS budget is for range-checked small digits. -/
def betaInfExtracted : DeployedKeyId → Nat
  | .pcsUniversal12  => 2 * FastHidingPcs.DigitMode.twoBit.foldBound + 256 * FastHidingPcs.DigitMode.twoBit.dMax
  | .termCompact22   => 3650560 * 2 ^ 24
  | .termZeroAbort24 => 3650560 * 2 ^ 25
  | .termStatLhl26   => 3650560 * 2 ^ 26
  | .stage1B4Rank6   => (1 + 2 * 1024 * 127) * (1024 * 127 * 256)

/-- Squared norm budgets for the indicated parameters.
The direct terminal budgets allow 256 rings before the secret bank.
Folded leaves use the separate width and Rice parameters in `Radix.foldedTerminalSq`. -/
def betaExtractedSq : DeployedKeyId → Nat
  | .pcsUniversal12  => FastHidingPcs.R_BLK_STEPPED * 64 * (betaInfExtracted .pcsUniversal12) ^ 2
  | .termCompact22   => (8 * 80) * (8 * 80) * (2 * (256 + 24 + 22) * 64 * 2 ^ (2 * 24))
  | .termZeroAbort24 => (8 * 160) * (8 * 160) * (2 * (256 + 26 + 24) * 64 * 2 ^ (2 * 25))
  | .termStatLhl26   => (8 * 160) * (8 * 160) * (2 * (256 + 78 + 26) * 64 * 2 ^ (2 * 26))
  | .stage1B4Rank6   =>
    let bc := (1 + 2 * 1024 * 127) * (1024 * 127 * 256)
    bc * bc

def terminalKey (tag : Nat) : DeployedKeyId :=
  if tag = 1 then .termCompact22 else if tag = 2 then .termZeroAbort24 else .termStatLhl26

/-- Direct opening budgets for the four ordinary profiles. -/
theorem terminal_profile_parameters (tag : Nat) (lo : 1 ≤ tag) (hi : tag ≤ 4) :
    keyRank (terminalKey tag) = profileRank tag ∧
    keyModulus (terminalKey tag) = P60 ∧
    betaExtractedSq (terminalKey tag) =
      (8 * profileMaxOp tag) ^ 2 *
        (2 * (256 + profileSecretRings tag + profileRank tag) * 64 * 2 ^ (2 * profileRiceK tag)) := by
  have : tag = 1 ∨ tag = 2 ∨ tag = 3 ∨ tag = 4 := by omega
  rcases this with rfl | rfl | rfl | rfl <;> decide +kernel

theorem key_dimensions :
    keyDim .pcsUniversal12 = 768 ∧ keyDim .termCompact22 = 1408 ∧
    keyDim .termZeroAbort24 = 1536 ∧ keyDim .termStatLhl26 = 1664 ∧
    keyDim .stage1B4Rank6 = 1536 ∧ betaInfExtracted .pcsUniversal12 = 66048 := by
  decide +kernel

/-- These are arithmetic checks on budgets. They do not imply that every
receipt admits extraction within those budgets. -/
theorem deployed_keys_no_wrap (id : DeployedKeyId) :
    2 * betaInfExtracted id < keyModulus id ∧
    4 * betaExtractedSq id < (keyModulus id)^2 := by
  cases id <;> decide +kernel

/-! ## Scaled Taylor sums -/

def fact : Nat → Nat
  | 0 => 1
  | n + 1 => (n + 1) * fact n

theorem fact_pos (n : Nat) : 0 < fact n := by
  induction n with
  | zero => decide
  | succ n ih => unfold fact; exact Nat.mul_pos (Nat.succ_pos n) ih

theorem fact_dvd_of_le {j n : Nat} (h : j ≤ n) : fact j ∣ fact n := by
  induction h with
  | refl => exact Nat.dvd_refl _
  | step _ ih => exact Nat.dvd_trans ih (by rw [fact]; exact Nat.dvd_mul_left _ _)

/-- Scaled partial Taylor sum `N! · ∑_{j=0}^N (1 / j!)` satisfying `S_0 = 1`, `S_{N+1} = (N+1) S_N + 1`. -/
def taylorScaledSum : Nat → Nat
  | 0 => 1
  | n + 1 => (n + 1) * taylorScaledSum n + 1

theorem taylorScaledSum_eq_range_sum (N : Nat) :
    taylorScaledSum N = ((List.range (N + 1)).map fun j => fact N / fact j).sum := by
  induction N with
  | zero => rfl
  | succ m ih =>
    have hsnoc : ∀ (l : List Nat) (x : Nat), (l ++ [x]).sum = l.sum + x := by
      intro l x; induction l with
      | nil => simp
      | cons y ys ihy => simp only [List.cons_append, List.sum_cons, ihy, Nat.add_assoc]
    have hpull : ∀ l : List Nat, (∀ j ∈ l, fact j ∣ fact m) →
        (l.map fun j => ((m + 1) * fact m) / fact j).sum =
        (m + 1) * (l.map fun j => fact m / fact j).sum := by
      intro l; induction l with
      | nil => intro _; simp
      | cons j js ihj =>
        intro hdvd
        obtain ⟨q, hq⟩ := hdvd j (.head _)
        have hpos := fact_pos j
        have hdiv1 : fact m / fact j = q := by
          rw [hq, Nat.mul_comm (fact j) q, Nat.mul_div_cancel _ hpos]
        have hdiv2 : ((m + 1) * fact m) / fact j = (m + 1) * q := by
          rw [hq, show (m + 1) * (fact j * q) = ((m + 1) * q) * fact j by ac_rfl,
              Nat.mul_div_cancel _ hpos]
        simp only [List.map_cons, List.sum_cons, hdiv1, hdiv2,
          ihj (fun y hy => hdvd y (.tail _ hy)), Nat.mul_add]
    rw [List.range_succ, List.map_append, List.map_cons, List.map_nil, hsnoc]
    simp only [Nat.div_self (fact_pos (m + 1))]
    change (m + 1) * taylorScaledSum m + 1 =
      ((List.range (m + 1)).map fun j => ((m + 1) * fact m) / fact j).sum + 1
    rw [hpull (List.range (m + 1)) (fun j hj => fact_dvd_of_le (by have := List.mem_range.mp hj; omega)),
        ← ih]

/-- A uniform margin at degree 10 is preserved by the recurrence.
This bounds every partial sum, including the first ten by evaluation. -/
theorem euler_partial_sum_lt_2718282_div_1000000 (N : Nat) :
    1000000 * taylorScaledSum N < 2718282 * fact N := by
  by_cases hlt10 : N < 10
  · match N, hlt10 with
    | 0, _ => decide | 1, _ => decide | 2, _ => decide | 3, _ => decide | 4, _ => decide
    | 5, _ => decide | 6, _ => decide | 7, _ => decide | 8, _ => decide | 9, _ => decide
    | _ + 10, h => omega
  · have margin (k : Nat) :
        1000000 * taylorScaledSum (10 + k) + 100000 ≤ 2718282 * fact (10 + k) := by
      induction k with
      | zero => decide +kernel
      | succ k ih =>
        rw [← Nat.add_assoc, taylorScaledSum, fact]
        have h := Nat.mul_le_mul_left (10 + k + 1) ih
        rw [Nat.mul_add, Nat.mul_left_comm _ 1000000, Nat.mul_left_comm _ 2718282] at h
        rw [Nat.mul_add]
        omega
    have h := margin (N - 10)
    rw [show 10 + (N - 10) = N by omega] at h
    omega

/-! ## Application statement framing -/

private def hasLinkProtocol (s : Srel.SrelBundle) : Bool :=
  match s.hotwire with
  | none => false
  | some hw =>
    !hw.regions.isEmpty || !hw.virtualReads.isEmpty ||
      hw.bindings.any fun b => match b with
        | .uniformColumns => false
        | _ => true

/-- Total dense public bit count across all tables of `s` for row-count vector `activeRows`. -/
def totalPublicBits (s : Spliff.Srel.SrelBundle) (activeRows : Array Nat) : Nat :=
  (List.range s.tables.size).foldl
    (fun acc tIdx => acc + (activeRows.getD tIdx 0) * (s.tables.getD tIdx { name := "" }).publicTies) 0

/-- Read little-endian `u32` from `bs` at byte offset `off`. -/
def readLe32 (bs : ByteArray) (off : Nat) : Nat :=
  (bs.get! off).toNat +
  ((bs.get! (off + 1)).toNat <<< 8) +
  ((bs.get! (off + 2)).toNat <<< 16) +
  ((bs.get! (off + 3)).toNat <<< 24)

/-- Read little-endian `u64` from `bs` at byte offset `off`. -/
def readLe64 (bs : ByteArray) (off : Nat) : Nat :=
  (bs.get! off).toNat +
  ((bs.get! (off + 1)).toNat <<< 8) +
  ((bs.get! (off + 2)).toNat <<< 16) +
  ((bs.get! (off + 3)).toNat <<< 24) +
  ((bs.get! (off + 4)).toNat <<< 32) +
  ((bs.get! (off + 5)).toNat <<< 40) +
  ((bs.get! (off + 6)).toNat <<< 48) +
  ((bs.get! (off + 7)).toNat <<< 56)

open Spliff.ConfidenceTheorems in
def encodeRowsLe64 (rows : Array Nat) : ByteArray :=
  ⟨(rows.toList.flatMap encodeU64LE).toArray⟩

open Spliff.ConfidenceTheorems in
private theorem rows_length (l : List Nat) :
    (l.flatMap encodeU64LE).length = l.length * 8 := by
  induction l with
  | nil => rfl
  | cons a l ih =>
    rw [List.flatMap_cons, List.length_append, ih, List.length_cons, Nat.succ_mul]
    exact Nat.add_comm 8 _

open Spliff.ConfidenceTheorems in
private theorem rows_inj {a b : List Nat}
    (ha : ∀ i ∈ a, i < 2 ^ 64) (hb : ∀ i ∈ b, i < 2 ^ 64)
    (e : a.flatMap encodeU64LE = b.flatMap encodeU64LE) : a = b := by
  have len := congrArg List.length e
  rw [rows_length, rows_length] at len
  induction a generalizing b with
  | nil => cases b <;> simp_all
  | cons x xs ih =>
    cases b with
    | nil => simp at len
    | cons y ys =>
      rw [List.flatMap_cons, List.flatMap_cons] at e
      obtain ⟨eq, tail⟩ := List.append_inj e (by rfl)
      rw [encodeU64LE_inj (ha x (.head _)) (hb y (.head _)) eq]
      exact congrArg (List.cons y) (ih (fun i h => ha i (.tail _ h)) (fun i h => hb i (.tail _ h)) tail (by
          simp only [List.length_cons] at len; omega))

private def countsMatch (stmt : ByteArray) (rows : Array Nat) (off : Nat) : Bool :=
  decide (off + rows.size * 8 = stmt.size) &&
    rows.toList.all (fun x => decide (x < 2 ^ 64)) &&
    decide (stmt.data.toList.drop off = (encodeRowsLe64 rows).data.toList)

private theorem counts_unique (pre : ByteArray) (a b : Array Nat) (off : Nat)
    (len : a.size = b.size) (fit : ∀ i, i < a.size → a[i]! < 2 ^ 64)
    (ok : countsMatch (pre ++ encodeRowsLe64 a) b off) : a = b := by
  simp only [countsMatch, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true,
    ByteArray.size_append, ByteArray.toList_data_append] at ok
  have size : (encodeRowsLe64 a).size = a.size * 8 := by
    change (a.toList.flatMap ConfidenceTheorems.encodeU64LE).toArray.size = _
    rw [List.size_toArray, rows_length, Array.length_toList]
  obtain ⟨⟨pos,hb⟩,eq⟩ := ok
  have loc : off = pre.data.toList.length := by
    rw [Array.length_toList, ByteArray.size_data]; omega
  rw [loc, List.drop_left] at eq
  simp only [encodeRowsLe64, List.toList_toArray] at eq
  apply Array.toList_inj.mp
  apply rows_inj _ hb eq
  intro x hx
  obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem hx
  have h : i < a.size := hi
  simpa [getElem!_pos a i h] using fit i h

/-- Check whether `bs` at `off` begins with `pat`. -/
def hasSliceAt (bs : ByteArray) (off : Nat) (pat : ByteArray) : Bool :=
  decide (off + pat.size ≤ bs.size) &&
  (List.range pat.size).all fun i => decide (bs.get! (off + i) = pat.get! i)

def appHeaderBytes : ByteArray := "SPLIFF-APP".toUTF8.push 1
def appPrefix10Bytes : ByteArray := "SPLIFF-APP".toUTF8
def splitPrefixBytes : ByteArray := "SPLIFF-PREFIX".toUTF8.push 1

/-- After the dense public bits, `SPLIFF-APP\x01` carries a u32 UTF-8 byte count,
the relation name, a u64 payload length, the payload bytes and one u64 row
count per table. Integers are little-endian. The linked split format uses
`SPLIFF-PREFIX\x01` followed by two digests. -/
def verifyStatementTrailer (s : Spliff.Srel.SrelBundle) (activeRows : Array Nat)
    (stmt : ByteArray) : Bool :=
  decide (activeRows.size = s.tables.size) &&
  let pubBits := totalPublicBits s activeRows
  let pubBytes := (pubBits + 7) / 8
  if stmt.size < pubBytes then false
  else
    let tailLen := stmt.size - pubBytes
    if tailLen == 0 then
      let publicTables := s.tables.toList.filter fun t => 0 < t.publicTies
      let singleBit := pubBytes == 1 && pubBits == 1 && s.tables.size == 1 && activeRows == #[1]
      if pubBits > 0 && publicTables.length > 1 then false
      else if !singleBit && pubBits % 8 != 0 &&
          ((stmt.get! (pubBytes - 1)).toNat >>> (pubBits % 8)) != 0 then
        false
      else true
    else if pubBits % 8 != 0 &&
        ((stmt.get! (pubBytes - 1)).toNat >>> (pubBits % 8)) != 0 then
      false
    else if pubBits == 0 && (s.tables.toList.any fun t => decide (0 < t.publicTies)) then
      false
    else if pubBits == 0 && !hasSliceAt stmt pubBytes appPrefix10Bytes then
      true
    else if hasSliceAt stmt pubBytes splitPrefixBytes then
      let hasLinks := hasLinkProtocol s
      decide (tailLen = splitPrefixBytes.size + 64 ∧ pubBits = 512) && hasLinks
    else if !hasSliceAt stmt pubBytes appHeaderBytes then
      false
    else
      let name := s.name.toUTF8
      let offNameLen := pubBytes + appHeaderBytes.size
      if stmt.size < offNameLen + 4 then false
      else if readLe32 stmt offNameLen != name.size then false
      else if !hasSliceAt stmt (offNameLen + 4) name then false
      else
        let offPayloadLen := offNameLen + 4 + name.size
        if stmt.size < offPayloadLen + 8 then false
        else
          let payloadLen := readLe64 stmt offPayloadLen
          let offCounts := offPayloadLen + 8 + payloadLen
          countsMatch stmt activeRows offCounts

/-- Generated keys are expanded before hashing, just as in `recursion::key::decode`. -/
def vkDigest (s : Srel.SrelBundle) : Option ByteArray :=
  (Srel.encodeSrel s).map SinterVerifier.Blake3.hash

/-- The three-party verifier excludes both link sumchecks and uniform columns. -/
private def coUnlinked (s : Srel.SrelBundle) : Bool :=
  s.shoutRoms.isEmpty && s.twistMemories.isEmpty &&
    s.tables.all (fun t => t.onehotChunks.isEmpty) &&
    match s.hotwire with
    | none => true
    | some hw => hw.regions.isEmpty && hw.virtualReads.isEmpty && hw.bindings.isEmpty

/-- Check the application binding shared by direct and folded standalone receipts.
The table summaries supply the row counts. The selected verifier must still
check the body, transcript and relation equations. -/
def checkStandaloneBinding (s : Srel.SrelBundle) (stmt proof : ByteArray)
    (required : Option String) : Bool :=
  if proof.size < 76 || !masksTranscript proof then false
  else
    let tag := (proof.get! 72).toNat
    let mode := (proof.get! 73).toNat
    let n := read16 proof 74
    if n == 0 || n != s.tables.size || 76 + 48 * n > proof.size ||
        !matchesProfile required tag mode n proof.size || (tag == 5 && !coUnlinked s) then false
    else
      match parseTablesV2 proof n 0 76 (Array.emptyWithCapacity n) with
      | none => false
      | some tables =>
        tables.all (fun t => t.activeRows != 0) &&
        verifyStatementTrailer s (tables.map fun t => t.activeRows.toNat) stmt &&
        ByteArray.beq (proof.extract 40 72) (SinterVerifier.Blake3.hash stmt) &&
        match vkDigest s with
        | some digest => ByteArray.beq (proof.extract 8 40) digest
        | none => false

/-- For a non-split statement with a nonempty trailer and positive
public bit count, the trailing u64 values determine the row counts
even when a change in the counts moves the proposed header. -/
theorem prefix_truncation_statement_rejected
    (s : Spliff.Srel.SrelBundle) (trueRows forgedRows : Array Nat) (pre : ByteArray)
    (htSz : trueRows.size = s.tables.size)
    (hfSz : forgedRows.size = s.tables.size)
    (hfit : ∀ i, i < trueRows.size → trueRows[i]! < 2 ^ 64)
    (hdiff : ∃ i, i < s.tables.size ∧ forgedRows[i]! ≠ trueRows[i]!)
    (hpubPos : 0 < totalPublicBits s forgedRows)
    (hnoSplit : (s.hotwire.isNone && s.shoutRoms.isEmpty && s.twistMemories.isEmpty) = true)
    (hnonEmptyTail : (totalPublicBits s forgedRows + 7) / 8 < (pre ++ encodeRowsLe64 trueRows).size) :
    verifyStatementTrailer s forgedRows (pre ++ encodeRowsLe64 trueRows) = false := by
  apply Bool.eq_false_iff.mpr
  intro hacc
  let stmt := pre ++ encodeRowsLe64 trueRows
  let pubBits := totalPublicBits s forgedRows
  let pubBytes := (pubBits + 7) / 8
  have hnotLt : ¬ (stmt.size < pubBytes) := by dsimp only [stmt, pubBytes]; omega
  have htailNe0 : ((stmt.size - pubBytes) == 0) = false := by
    apply Bool.eq_false_iff.mpr; intro h0
    have heq0 : stmt.size - pubBytes = 0 := beq_iff_eq.mp h0
    dsimp only [stmt, pubBytes] at heq0; omega
  have hpubNe0 : (pubBits == 0) = false := by
    apply Bool.eq_false_iff.mpr; intro h0
    have heq0 : pubBits = 0 := beq_iff_eq.mp h0
    dsimp only [pubBits] at heq0; omega
  have hhasLinksFalse : hasLinkProtocol s = false := by
    simp only [Bool.and_eq_true] at hnoSplit
    simp [hasLinkProtocol, Option.isNone_iff_eq_none.mp hnoSplit.1.1]
  have fail (off : Nat) : countsMatch stmt forgedRows off = false := by
    apply Bool.eq_false_iff.mpr
    intro ok
    have e := counts_unique pre trueRows forgedRows off (htSz.trans hfSz.symm) hfit ok
    obtain ⟨i, _, ne⟩ := hdiff
    exact ne (by rw [e])
  change verifyStatementTrailer s forgedRows stmt = true at hacc
  unfold verifyStatementTrailer at hacc
  simp only [hfSz, decide_true, Bool.true_and] at hacc
  change (if stmt.size < pubBytes then false else _) = true at hacc
  dsimp only [pubBytes, pubBits] at htailNe0 hpubNe0
  simp only [hnotLt, ↓reduceIte, htailNe0, hpubNe0, Bool.false_and, hhasLinksFalse,
    Bool.and_false, fail, ite_self, Bool.false_eq_true] at hacc

/-- Read dense little-endian public bit `bitIdx` from `stmt`. -/
def readStmtBit (stmt : ByteArray) (bitIdx : Nat) : Bool :=
  let byteIdx := bitIdx / 8
  let shift := bitIdx % 8
  if byteIdx < stmt.size then
    (((stmt.get! byteIdx).toNat >>> shift) % 2) == 1
  else false

/-- Public-bit offset preceding table `tIdx` in `stmt`. -/
def tablePubBitOffset (s : Spliff.Srel.SrelBundle) (activeRows : Array Nat) (tIdx : Nat) : Nat :=
  (List.range tIdx).foldl
    (fun acc j => acc + (activeRows.getD j 0) * (s.tables.getD j { name := "" }).publicTies) 0

open Spliff.PaperProofs SinterVerifier

-- Follow FastHidingPcs in sharing the ring algebra in UnifiedProtocol.
local macro:max "uprot% " n:ident : term =>
  pure (Lean.mkIdentFrom n (Lean.mkPrivateNameCore `Spliff.UnifiedProtocol
    (`Spliff.UnifiedProtocol ++ n.getId)))

/-! ## Transcript equality for `ZkStructuralZeroSkip` and `ZkConstantTime` -/

namespace ZeroSkip
open Slot

/-- A layout gap, zero ring or zero bit-plane can omit any subset of
its zero coordinates. Indices remain absolute, including after a gap.
This applies to the actual input of each contraction. In particular a
biased digit encoding of the integer zero need not be a zero ring. -/
structure Plan {I A : Type} (x : I → A) (zero : A) where
  keep : I → Bool
  omitted : ∀ i, keep i = false → x i = zero

/-- The four operations available to the shared prover. A B4 key row
is flattened at one output coefficient, including negacyclic signs.
Reduction of the integer dot product works for either CRT prime.
A OneHotPlan segment may be empty in a given column, even when a
different segment of that column contains the selected bit. -/
structure Arithmetic where
  pm60 : ∀ {n}, (Fin n → R60) → ∀ x : Fin n → R60, Plan x (zeroRq P60 64) → R60
  b4 : ∀ {n}, (Fin n → Int) → ∀ x : Fin n → Int, Plan x 0 → Int
  selector : ∀ {n}, (Fin n → Int) → Option (Fin n) → Int
  eval : ∀ (x : Nat → E4), Plan x 0 → List E4 → E4

def dense : Arithmetic where
  pm60 a x _ := dotR60 a x
  b4 a x _ := finSum fun i => a i * x i
  selector {n} a pos := ((List.finRange n).map fun i => a i * (if pos = some i then 1 else 0)).sum
  eval x _ r := mle x r

def sparse : Arithmetic where
  pm60 {n} a x p k := ((List.finRange n).filter p.keep).foldr
    (fun i acc => mulRq P60 64 (a i) (x i) k + acc) 0
  b4 a x p := finSum fun i => if p.keep i then a i * x i else 0
  selector a pos := (pos.map a).getD 0
  eval x p r := total (2^r.length) fun i => if p.keep i then eqBasis r i * x i else 0

private theorem pm60_filter {n : Nat} (a x : Fin n → R60) (p : Plan x (zeroRq P60 64))
    (k : Fin 64) (l : List (Fin n)) :
    let step := fun i acc => mulRq P60 64 (a i) (x i) k + acc
    (l.filter p.keep).foldr step 0 = l.foldr step 0 := by
  intro step
  induction l with
  | nil => rfl
  | cons i l ih =>
    cases h : p.keep i with
    | true => rw [List.filter_cons_of_pos h, List.foldr_cons, ih, List.foldr_cons]
    | false =>
      rw [List.filter_cons_of_neg (by simp [h]), ih, List.foldr_cons]
      unfold step
      rw [p.omitted i h, uprot% mulRq_zero_right]
      unfold zeroRq
      grind only

/-- Equality as functions allows the witness, masks and plan at *each*
invocation to depend on the entire preceding Fiat-Shamir history. -/
theorem arithmetic_eq : sparse = dense := by
  unfold sparse dense
  congr 1
  · funext n a x p k
    exact pm60_filter a x p k _
  · funext n a x p
    apply congrArg finSum
    funext i
    cases h : p.keep i
    · simp [p.omitted i h]
    · rfl
  · funext n a pos
    cases pos with
    | none =>
      simp
      generalize List.finRange n = l
      induction l with
      | nil => rfl
      | cons i l ih => simp [← ih]
    | some i =>
      exact (uprot% gather a (fun j => if some i = some j then 1 else 0) i
        ⟨by simp, fun j hj => by simp [Ne.symm hj]⟩).symm
  · funext x p r
    rw [mle_eq_total_eqBasis]
    apply total_congr
    intro i _
    cases h : p.keep i
    · simp [p.omitted i h, Semiring.mul_zero]
    · rfl

/-- The two CRT residues of every B4 image coefficient. The two
flattened key matrices may be different. -/
def b4Image {n : Nat} (run : Arithmetic)
    (a b : Fin B4_RANK → Fin 256 → Fin n → Int) (x : Fin n → Int) (p : Plan x 0)
    (j : Fin B4_RANK) (k : Fin 256) : Int × Int :=
  (run.b4 (a j k) x p % 2013265921, run.b4 (b j k) x p % 2130706433)

/-- Canonical Rust limb order for `Transcript::absorb_e4`. -/
def limbs (v : E4) : Words :=
  #[v.a.a.val.toUInt64, v.b.a.val.toUInt64, v.a.b.val.toUInt64, v.b.b.val.toUInt64]

structure History where
  transcript : TranscriptV2
  evaluations : List (List E4)
  challenges : List E4

/-- A round supplies its transmitted grid (excluding the reconstructed
value at one). The challenge is drawn *after* absorbing the whole grid.
The draw function may implement any deterministic XOF rejection sampler. -/
def replay (arith : Arithmetic) (draw : ByteArray → E4)
    (start : Arithmetic → TranscriptV2)
    (rounds : List (Arithmetic → History → ByteArray × List E4)) : History :=
  rounds.foldl (fun h round =>
    let (tag, grid) := round arith h
    let tr := grid.foldl (fun t z => t.absorbE4 (limbs z)) h.transcript
    let (seed, tr') := tr.squeezeDigest tag
    ⟨tr', h.evaluations ++ [grid], h.challenges ++ [draw seed]⟩)
    ⟨start arith, [], []⟩

end ZeroSkip

open ZeroSkip in
/-- Couple the executions on identical inputs and randomness. Only
the arithmetic implementation varies. The initial commitments, grid
generator, receipt encoder and verifier are shared deterministic code.
Equality holds for every byte observer, including acceptance, with no
loss in test probability. This statement excludes execution traces,
timing and the correctness of external Rust implementations. -/
theorem zero_skip_byte_invariance
    (draw : ByteArray → Slot.E4) (start : Arithmetic → TranscriptV2)
    (rounds : List (Arithmetic → History → ByteArray × List Slot.E4))
    (encode : Arithmetic → History → ByteArray) (verify : ByteArray → Bool) :
    let skipped := replay sparse draw start rounds
    let full := replay dense draw start rounds
    (∀ {n} (a : Fin 12 → Fin n → R60) x p, (fun j => sparse.pm60 (a j) x p) =
      (fun j => dotR60 (a j) x)) ∧
    (∀ {n} (a b : Fin B4_RANK → Fin 256 → Fin n → Int) x p,
      b4Image sparse a b x p = b4Image dense a b x p) ∧
    (@Arithmetic.selector sparse) = (@Arithmetic.selector dense) ∧ sparse.eval = dense.eval ∧
    skipped.evaluations = full.evaluations ∧
    skipped.challenges = full.challenges ∧ skipped.transcript = full.transcript ∧
    encode sparse skipped = encode dense full ∧
    verify (encode sparse skipped) = verify (encode dense full) := by
  rw [arithmetic_eq]
  exact ⟨fun _ _ _ => rfl, fun _ _ _ _ => rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩

open ZeroSkip in
/-- Every byte test accepts exactly the same random tapes. Repetitions
allow arbitrary finite multiplicities, including conditional samples. -/
theorem zero_skip_test_tapes {Tape : Type} (coins : List Tape)
    (produce : Tape → Arithmetic → ByteArray) (test : ByteArray → Bool) :
    coins.filter (fun tape => test (produce tape sparse)) =
      coins.filter (fun tape => test (produce tape dense)) := by
  rw [arithmetic_eq]

/-! ## Direct mode

Rewinding the last random oracle draw supplies a second response for the
same nonce. This challenge is interactive. Replaying a deterministic
digest would give the same mod-four labels.
-/

namespace Direct

def tieTrace (p : ParsedSplf60V2) (t : Fin 3) : F :=
  sumFq P60 8 fun s => Fin.ofNat P60 (atW p.linearTieRings (t.val * 64 + 8 * s)).toNat

def target (rhs : Words) (t : Fin 3) : F :=
  Fin.ofNat P60 (atW rhs t.val).toNat

def responseData (p : ParsedSplf60V2) (width : Nat) : Option (Array Int × Array Int) := do
  let (c,rest) ← unpackLiftV2 p.schnorrDigest p.riceResponse
  let rank := profileRank p.profileTag
  let k := profileRiceK p.profileTag
  let (_,bytes) ← splitHintV2 rest rank
  let (z,_) ← riceUnpackV2 bytes (width * 64) k (12 * 2 ^ k)
    (2 * (width + rank) * 64 * 2 ^ (2 * k))
  return (c,z)

def start (p : ParsedSplf60V2) := (beginTranscriptV2 p).drawSlot8 "rows".toUTF8

/-- Project the actual decoder output, the three traces and the evaluation
sumcheck from the byte-level soundness theorem. -/
theorem receipt_sound {key rhs : Words} {linear : Array Words} {proof : ByteArray}
    (ok : sinterVerifySplf60V2 key linear rhs proof == true) :
    ∃ p c z, parseSplf60V2 proof = some p ∧ p.columns = 1 ∧
      1 ≤ p.profileTag ∧ p.profileTag ≤ 4 ∧
      responseData p (linear[0]!.size / 64) = some (c,z) ∧
      z.size = linear[0]!.size / 64 * 64 ∧
      (∀ i, (liftPoly c i).natAbs ≤ 31) ∧
      (∀ t, tieTrace p t = Fin.ofNat P60 8 * target rhs t) ∧
      ∃ final tr, SumcheckV2Accepts p.sumcheckRounds (p.sumcheckRounds.size - 1)
        0 0 (start p).2 final tr := by
  obtain ⟨p, hp, _, lo, hi, col, _, _, _, _, _directTables, _, _, _, _, _, _, _, _, _, _, ht, rest⟩ :=
    sinterVerifySplf60V2_sound ok
  cases hstart : (beginTranscriptV2 p).drawSlot8 "rows".toUTF8 with
  | mk gamma tr =>
    dsimp only at rest
    rw [hstart] at rest
    obtain ⟨_, final, tr2, _, c, _, _, _, z, _, _, _, _, sc, _, lift, _, bd,
      _, _, splitHint, rice, sz, _⟩ := rest
    refine ⟨p,c,z,hp,col,lo,hi,?_,sz,?_,fun t => ht t.val t.isLt,Leaf.read final,tr2,?_⟩
    · simp [responseData, lift, splitHint, rice]
    · intro i
      have h := bd i.val i.isLt
      unfold liftPoly
      omega
    · unfold start
      rw [hstart]
      exact sc

def signedRings (width : Nat) (z : Array Int) (col : Fin width) : R60 :=
  intToRq P60 64 fun k => z[col.val * 64 + k.val]!

def clear {width : Nat} (c d : PM.Poly) (z y : Fin width → R60) (j : Fin width) : R60 :=
  let delta := intToRq P60 64 fun i => c i - d i
  mulRq P60 64 (invRq P60 3 ZETA16 delta) fun k => z j k - y j k

/-- Coefficient interpretation of the three public rows, including the bank.
The nonce equality is the algebraic fork condition before hashing. -/
def sameNonce {width : Nat} (row : Fin 3 → Fin width → R60) (tie : Fin 3 → R60)
    (c d : PM.Poly) (z y : Fin width → R60) : Prop :=
  ∀ t k, dotR60 (row t) z k - mulRq P60 64 (intToRq P60 64 c) (tie t) k =
    dotR60 (row t) y k - mulRq P60 64 (intToRq P60 64 d) (tie t) k

theorem clear_ties {width : Nat} {row : Fin 3 → Fin width → R60} {tie : Fin 3 → R60}
    {c d : PM.Poly} {z y : Fin width → R60}
    (hc : ∀ i, (c i).natAbs ≤ 31) (hd : ∀ i, (d i).natAbs ≤ 31)
    (distinct : ∃ i, c i % 4 ≠ d i % 4) (fork : sameNonce row tie c d z y) :
    ∀ t, dotR60 (row t) (clear c d z y) = tie t := by
  intro t
  let f := intToRq P60 64 fun i => c i - d i
  have unit := (mod4_lift_unit_diff c d hc hd distinct).2.2
  have sub : dotR60 (row t) (fun j k => z j k - y j k) = mulRq P60 64 f (tie t) := by
    rw [uprot% dotR60_sub]
    funext k
    unfold f
    rw [uprot% mulDiff]
    have h := fork t k
    grind only
  unfold clear
  rw [uprot% dotR60_scale, sub, ← uprot% mulRq_assoc, unit, uprot% mulRq_one_left]

/-- Extraction at the byte boundary. The coefficient interpretation and
inverse CRT trace relation are premises. The verifier checks the trace. -/
theorem receipt_fork_ties {key rhs : Words} {linear : Array Words} {proof : ByteArray}
    {p : ParsedSplf60V2} {c z : Array Int} (ok : sinterVerifySplf60V2 key linear rhs proof == true)
    (parsed : parseSplf60V2 proof = some p)
    (decoded : responseData p (linear[0]!.size / 64) = some (c,z))
    (row : Fin 3 → Fin (linear[0]!.size / 64) → R60) (tie : Fin 3 → R60)
    (repr : ∀ t, Fin.ofNat P60 8 * tie t 0 = tieTrace p t)
    (d : PM.Poly) (y : Fin (linear[0]!.size / 64) → R60)
    (hd : ∀ i, (d i).natAbs ≤ 31) (ne : ∃ i, liftPoly c i % 4 ≠ d i % 4)
    (fork : sameNonce row tie (liftPoly c) d (signedRings _ z) y) :
    ∀ t, Fin.ofNat P60 8 *
      dotR60 (row t) (clear (liftPoly c) d (signedRings _ z) y) 0 =
        Fin.ofNat P60 8 * target rhs t := by
  obtain ⟨p', c', z', hp, _, _, _, hz, _, hc, ht, _⟩ := receipt_sound ok
  rw [parsed] at hp
  cases hp
  rw [decoded] at hz
  cases hz
  intro t
  rw [clear_ties hc hd ne fork t, repr, ht]

end Direct

/-! ## The direct row challenge

A full public-coin rewind to both Boolean children of a round suffices for
the exact sum identity. At a vertex the equality tensor selects one row.
The eight basis projections below use the three scalar ties per draw
(left, right, output). This is an interactive hypothesis on the projected
openings, separate from validation of a single Fiat-Shamir path.
-/

namespace Direct
open Slot

structure Values where
  left : E
  right : E
  out : E

def defect (v : Values) := v.left * v.right - v.out

def projectBasis (v : Values) (claim mask : E) : Prop :=
  ∃ a b : E, ∀ i : Fin 8,
    Leaf.coord v.left i = Leaf.coord a i ∧
    Leaf.coord v.right i = Leaf.coord b i ∧
    Leaf.coord (v.out - mask) i = Leaf.coord (a * b - claim) i

private theorem coord_ext {x y : E} (h : ∀ i : Fin 8, Leaf.coord x i = Leaf.coord y i) :
    x = y := by
  apply Double.ext <;> apply Double.ext <;> apply Double.ext
  · exact h 0
  · exact h 4
  · exact h 2
  · exact h 6
  · exact h 1
  · exact h 5
  · exact h 3
  · exact h 7

private theorem basis_iff (v : Values) (claim mask : E) :
    projectBasis v claim mask ↔ claim = defect v + mask := by
  constructor
  · rintro ⟨a,b,h⟩
    have ha := coord_ext (x := v.left) (y := a) (fun i => (h i).1)
    have hb := coord_ext (x := v.right) (y := b) (fun i => (h i).2.1)
    have hc := coord_ext (x := v.out - mask) (y := a * b - claim) (fun i => (h i).2.2)
    unfold defect
    grind only
  · intro h
    unfold defect at h
    exact ⟨v.left,v.right,fun i => ⟨rfl,rfl,congrArg (fun x => Leaf.coord x i) (by grind only)⟩⟩

/-- Low bit first. A Libra round splits its running mask as m/2 ± u,
with the quadratic v X(X-1) term zero at both vertices. -/
def Forks : Nat → (Nat → Values) → E → E → Prop
  | 0, rows, claim, mask => projectBasis (rows 0) claim mask
  | n+1, rows, claim, mask =>
    ∃ zero two m0 : E,
      let q := quadEval claim zero two
      Forks n (fun i => rows (2*i)) (q.eval 0) m0 ∧
      Forks n (fun i => rows (2*i+1)) (q.eval 1) (mask - m0)

private theorem split_total (n : Nat) (f : Nat → E) :
    total (2*n) f = total n (fun i => f (2*i)) + total n (fun i => f (2*i+1)) := by
  induction n with
  | zero => simp only [total]; grind only
  | succ n ih =>
    rw [Nat.mul_succ, total, total, ih, total, total]
    grind only

theorem forks_iff (n : Nat) (rows : Nat → Values) (claim mask : E) :
    Forks n rows claim mask ↔ claim = total (2^n) (fun i => defect (rows i)) + mask := by
  induction n generalizing rows claim mask with
  | zero =>
    rw [Forks, basis_iff, Nat.pow_zero, total, total, show ∀ x : E, 0+x=x by intro x; grind only]
  | succ n ih =>
    rw [Forks, Nat.pow_succ, Nat.mul_comm _ 2, split_total]
    simp only [ih]
    constructor
    · rintro ⟨z,t,u,h0,h1⟩
      have h := (quadEval_sum claim z t).2.2
      grind only
    · intro h
      let z := total (2^n) (fun i => defect (rows (2*i)))
      refine ⟨z,0,0,?_,?_⟩
      · rw [(quadEval_sum ..).1]; grind only
      · rw [(quadEval_sum ..).2.1]
        unfold z
        grind only

def batch (n : Nat) (d : Nat → E) (x : E) := total n fun i => x ^ i * d i

private theorem horner (n : Nat) (d : Nat → E) (x : E) :
    batch (n+1) d x = d 0 + x * batch n (fun i => d (i+1)) x := by
  induction n with
  | zero => simp only [batch, total, Semiring.pow_zero]; grind only
  | succ n ih =>
    unfold batch at *
    rw [total, ih, total, Semiring.pow_succ]
    grind only

private theorem batch_degree (n : Nat) (d : Nat → E) : Degree n (batch n d) := by
  induction n generalizing d with
  | zero => exact degree_const 0 0
  | succ n ih =>
    have e : batch (n+1) d = fun x =>
        (x - 0) * batch n (fun i => d (i+1)) x - (-d 0) := by
      funext x; rw [horner]; grind only
    rw [e]
    exact degree_sub (degree_linear (ih _) 0) (degree_const _ _)

/-- A fixed witness and sufficiently many distinct nonzero row draws force
each coefficient to vanish. The degree argument also applies after peeling
off any prefix of the list. -/
theorem unbatch (S : List E) (nd : S.Nodup) (nz : ∀ x ∈ S, x ≠ 0)
    (n : Nat) (d : Nat → E) (long : n < S.length) (ok : ∀ x ∈ S, batch n d x = 0) :
    ∀ i, i < n → d i = 0 := by
  induction n generalizing d with
  | zero => intro i hi; omega
  | succ n ih =>
    have h0 : batch (n+1) d 0 = 0 := by
      apply Classical.byContradiction
      exact fun h => Nat.not_le.mpr long (roots_le (batch_degree _ _) S nd ok ⟨0,h⟩)
    rw [horner, Semiring.zero_mul, Semiring.add_zero] at h0
    have next (x : E) (hx : x ∈ S) : batch n (fun i => d (i+1)) x = 0 := by
      have h := ok x hx
      rw [horner, h0, show ∀ a : E, 0+a=a by intro a; grind only] at h
      exact Domain.cancel (nz x hx) h
    rintro (_|i) hi
    · exact h0
    · exact ih _ (by omega) next i (by omega)

/-- In the direct verifier gamma weights the left and output forms only. -/
def weighted (rows : Nat → Values) (γ : E) (i : Nat) : Values :=
  ⟨γ ^ i * (rows i).left, (rows i).right, γ ^ i * (rows i).out⟩

theorem row_challenge_sound (n : Nat) (rows : Nat → Values) (S : List E)
    (nd : S.Nodup) (nz : ∀ x ∈ S, x ≠ 0) (long : 2^n < S.length)
    (forks : ∀ x ∈ S, Forks n (weighted rows x) 0 0) :
    ∀ i, i < 2^n → defect (rows i) = 0 := by
  apply unbatch S nd nz _ _ long
  intro x hx
  have e : (fun i => defect (weighted rows x i)) =
      fun i => x ^ i * defect (rows i) := by
    funext i; unfold defect weighted; dsimp only; grind only
  have h := (forks_iff ..).mp (forks x hx)
  rw [e, Semiring.add_zero] at h
  exact h.symm

end Direct

/-! ## One active row of a table

All wire references are local to this row. We use the codec's own integer
semantics, including the high byte of a weighted wire index. A separate
layout condition records wire and shift bounds, independent of their values.
-/

namespace Table
open Srel

abbrev Wires := Nat → Int
abbrev Bit (x : Int) := x = 0 ∨ x = 1

def decode (t : TableSpec) (w : Wires) : Array Bool :=
  (Array.range t.numWires).map fun i => w i == 1

def form (w : Wires) (weighted : Bool) : List (Wire × Int8) → Int
  | [] => 0
  | (id,k) :: xs =>
    let shift := if weighted then id >>> 24 else 0
    let i := if weighted then id % 2^24 else id
    k.toInt * 2^shift * w i + form w weighted xs

def output (w : Wires) (g : SparseRow) :=
  form w (g.kind == .weighted) g.terms.toList

def chunk (w : Wires) (c : OneHotChunkSpec) (j : Fin (2^c.logWidth.toNat)) :=
  w (c.baseWire + j.val)

def chunkSum (w : Wires) (c : OneHotChunkSpec) :=
  ((List.finRange _).map (chunk w c)).sum

def Layout (t : TableSpec) (w : Wires) : Prop :=
  t.publicTies + 2 ≤ t.numWires ∧
  (∀ c ∈ t.onehotChunks.toList,
    c.logWidth ≤ 29 ∧ c.baseWire + 2^c.logWidth.toNat ≤ t.numWires) ∧
  ∀ g ∈ t.constraints.toList,
    TermsInBounds (decode t w) g.terms.toList (g.kind == .weighted) ∧
    match g.kind with
    | .product a b => a < t.numWires ∧ b < t.numWires
    | .bilinearProduct a b =>
      TermsInBounds (decode t w) a.toList false ∧ TermsInBounds (decode t w) b.toList false
    | _ => True

def Gate (w : Wires) (g : SparseRow) : Prop :=
  let z := output w g
  match g.kind with
  | .linear | .weighted => z = 0
  | .affineBit => Bit z
  | .product a b => z = w a * w b
  | .bilinearProduct a b =>
    let u := form w false a.toList
    let v := form w false b.toList
    Bit u ∧ Bit v ∧ z = u * v

/-- Public ties, constants, physical wires, every sparse row and every
one-hot chunk are checked on the same coordinates. -/
structure Valid (t : TableSpec) (pub : Nat → Bool) (w : Wires) : Prop where
  physical : ∀ i, i < t.numWires → Bit (w i)
  zero : w 0 = 0
  one : w 1 = 1
  publicBits : ∀ i, i < t.publicTies → w (2+i) = (pub i).toNat
  chunks : ∀ c ∈ t.onehotChunks.toList, chunkSum w c = 1
  gates : ∀ g ∈ t.constraints.toList, Gate w g

def Satisfies (t : TableSpec) (pub : Nat → Bool) (v : Array Bool) : Prop :=
  v.size = t.numWires ∧ v[0]! = false ∧ v[1]! = true ∧
  (∀ i, i < t.publicTies → v[2+i]! = pub i) ∧
  (∀ c ∈ t.onehotChunks.toList, OneHotAt v c) ∧
  ∀ g ∈ t.constraints.toList, RowSatisfied v g

variable {t : TableSpec} {w : Wires} {pub : Nat → Bool}

private theorem read_wire (v : Valid t pub w) (i : Nat) (hi : i < t.numWires) :
    ((decode t w)[i]!.toNat : Int) = w i := by
  have hs : i < (decode t w).size := by simpa [decode]
  rw [getElem!_pos (decode t w) i hs]
  rcases v.physical i hi with h | h <;> simp [decode,h]

private theorem read_form (v : Valid t pub w) (b : Bool) (xs : List (Wire × Int8))
    (ok : TermsInBounds (decode t w) xs b) :
    evalTermsInt (decode t w) xs b = form w b xs := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    obtain ⟨id,k⟩ := x
    let i := if b then id % 2^24 else id
    have hi : i < t.numWires := by simpa [decode,i] using (ok (id,k) (.head _)).2
    have h := ih (fun y hy => ok y (.tail _ hy))
    rw [evalTermsInt, form, h]
    dsimp only
    have read := read_wire v i hi
    dsimp only [i] at read
    rw [← read]
    cases he : (decode t w)[if b then id % 2^24 else id]! <;> simp

theorem valid_satisfies (layout : Layout t w) (v : Valid t pub w) :
    Satisfies t pub (decode t w) := by
  have sz : (decode t w).size = t.numWires := by simp [decode]
  have width := layout.1
  have eq (i : Nat) (hi : i < t.numWires) (b : Bool) (h : w i = b.toNat) :
      (decode t w)[i]! = b := by
    have r := (read_wire v i hi).trans h
    cases e : (decode t w)[i]! <;> cases b <;> simp_all only [Bool.toNat_true,
      Bool.toNat_false, Int.ofNat_zero, Int.ofNat_one] <;> omega
  refine ⟨sz,eq 0 (by omega) false v.zero,eq 1 (by omega) true v.one,
    fun i hi => eq _ (by omega) _ (v.publicBits i hi),?_,?_⟩
  · intro c hc
    obtain ⟨logw,bound⟩ := layout.2.1 c hc
    have within (j) (hj : j < 2^c.logWidth.toNat) : c.baseWire + j < t.numWires :=
      Nat.lt_of_lt_of_le (Nat.add_lt_add_left hj _) bound
    have bits (i) : Bit (chunk w c i) := v.physical _ (within i.val i.isLt)
    obtain ⟨i,⟨one,others⟩,_⟩ := (z_onehot_linear_iff (chunk w c) bits).mp (v.chunks c hc)
    refine ⟨logw, by rw [sz]; exact bound, i.val, i.isLt, eq _ (within i.val i.isLt) true one, ?_⟩
    intro j hj ne
    exact eq _ (within j hj) false (others ⟨j,hj⟩ (fun e => ne (congrArg Fin.val e)))
  · intro g hg
    obtain ⟨terms,extra⟩ := layout.2.2 g hg
    refine ⟨terms,?_⟩
    rw [read_form v _ _ terms]
    have gate := v.gates g hg
    unfold Gate output at gate
    cases e : g.kind <;> rw [e] at gate extra <;> dsimp only at gate extra ⊢
    · exact gate
    · obtain ⟨ha,hb⟩ := extra
      exact ⟨sz ▸ ha,sz ▸ hb,by rw [read_wire v _ ha,read_wire v _ hb]; exact gate⟩
    · exact gate
    · exact gate
    · obtain ⟨ha,hb⟩ := extra
      refine ⟨ha,hb,?_⟩
      rw [read_form v _ _ ha,read_form v _ _ hb]
      exact gate

-- Match BilinearProduct::is_literal in spliff-core/src/srel.rs.
def literal : List (Wire × Int8) → Bool
  | [] => true
  | [(_, k)] => k == 1
  | [(i, k), (_, l)] => i == 1 && k == 1 && l == -1
  | _ => false

def factorChecks (w : Wires) (ts : List (Wire × Int8)) :=
  if literal ts then [] else [form w false ts]

theorem factor_bit {ts : List (Wire × Int8)}
    (physical : ∀ i, i < t.numWires → Bit (w i)) (one : w 1 = 1)
    (bounds : TermsInBounds (decode t w) ts false)
    (check : form w false ts ∈ factorChecks w ts → Bit (form w false ts)) :
    Bit (form w false ts) := by
  by_cases lit : literal ts
  · have wire (i k) (h : (i,k) ∈ ts) : Bit (w i) :=
      physical i (by simpa [decode] using (bounds (i,k) h).2)
    match ts with
    | [] => exact .inl rfl
    | [(i,k)] =>
      simp only [literal, beq_iff_eq] at lit
      subst k
      have h := wire i _ (.head _)
      simpa [form] using h
    | [(i,k),(j,l)] =>
      simp only [literal, Bool.and_eq_true, beq_iff_eq] at lit
      obtain ⟨⟨rfl,rfl⟩,rfl⟩ := lit
      rcases wire j _ (.tail _ (.head _)) with h | h <;>
        simp [form,one,h,Bit]
    | _ :: _ :: _ :: _ => contradiction
  · exact check (by simp [factorChecks,lit])

end Table

namespace Direct
open Table Slot Srel

/-- Evaluated forms from relation.rs. Indices in this section are local
to a single active row. The surrounding sumcheck batches the entire list. -/
def equalRow (x y : Int) : Values := ⟨embed x, 1, embed y⟩

def bitRow (x : Int) : Values := ⟨embed x - 1, embed x, 0⟩

def affineBit (x : Int) : Values := ⟨embed x, embed x, embed x⟩

def productRow (x y z : Int) : Values := ⟨embed x, embed y, embed z⟩

def gateRows (w : Wires) (g : SparseRow) : List Values :=
  let z := output w g
  match g.kind with
  | .linear | .weighted => [equalRow z 0]
  | .affineBit => [affineBit z]
  | .product a b => [productRow (w a) (w b) z]
  | .bilinearProduct a b =>
    let u := form w false a.toList
    let v := form w false b.toList
    (factorChecks w a.toList).map affineBit ++
      (factorChecks w b.toList).map affineBit ++ [productRow u v z]

/-- Exact row order for the unlinked template in RelationKey::bind. -/
def rowsOf (t : TableSpec) (pub : Nat → Bool) (w : Wires) : List Values :=
  [equalRow (w 0) 0, equalRow (w 1) 1] ++
  (List.range (t.numWires - 2)).map (fun i => bitRow (w (2+i))) ++
  (List.range t.publicTies).map (fun i => equalRow (w (2+i)) (pub i).toNat) ++
  t.constraints.toList.flatMap (gateRows w)

abbrev Small (a : Int) := a.natAbs ≤ P60 / 2

/-- Integer headroom and coverage. The unlinked compiler emits no row
for a chunk descriptor alone. Each chunk needs a matching linear gate
whose form is the chunk sum minus the constant wire on every input. -/
structure Headroom (t : TableSpec) (w : Wires) : Prop where
  wires : ∀ i, i < t.numWires → Small (w i)
  coverage : ∀ c ∈ t.onehotChunks.toList, ∃ g ∈ t.constraints.toList,
    (g.kind = .linear ∨ g.kind = .weighted) ∧ ∀ x, output x g = chunkSum x c - x 1
  gates : ∀ g ∈ t.constraints.toList, Small (output w g) ∧
    match g.kind with
    | .bilinearProduct a b => Small (form w false a.toList) ∧ Small (form w false b.toList)
    | _ => True

private theorem lift_eq {x y : Int} (hx : Small x) (hy : Small y)
    (h : embed x = embed y) : x = y := by
  have z : embed (x-y) = 0 := by unfold embed at *; grind only
  have div := Int.dvd_of_emod_eq_zero (residue _ z)
  have b := Int.natAbs_sub_le x y
  unfold Small P60 at hx hy
  exact Int.sub_eq_zero.mp (Int.eq_zero_of_dvd_of_natAbs_lt_natAbs div (by unfold P60; omega))

private theorem small_bit {x : Int} (h : Bit x) : Small x := by
  rcases h with rfl | rfl <;> decide +kernel

private theorem equal_ok {x y : Int} (hx : Small x) (hy : Bit y)
    (h : defect (equalRow x y) = 0) : x = y := by
  apply lift_eq hx (small_bit hy)
  unfold defect equalRow at h
  dsimp only at h
  grind only

private theorem bit_ok {x : Int} (hx : Small x)
    (h : (embed x - 1) * embed x = 0) : Bit x := by
  by_cases e : embed x - 1 = 0
  · right
    apply lift_eq hx (y := 1) (by decide +kernel)
    change embed x = 1
    grind only
  · left
    exact lift_eq hx (y := 0) (by decide +kernel) (Domain.cancel e h)

private theorem affine_ok {x : Int} (hx : Small x)
    (h : defect (affineBit x) = 0) : Bit x := by
  apply bit_ok hx
  simp only [defect,affineBit] at h
  grind only

private theorem product_ok {x y z : Int} (hx : Bit x) (hy : Bit y) (hz : Small z)
    (h : defect (productRow x y z) = 0) : z = x*y := by
  apply lift_eq hz (small_bit (by rcases hx with rfl | rfl <;> rcases hy with rfl | rfl <;> decide))
  simp only [defect,productRow,embed] at h ⊢
  grind only

theorem rows_sound {t : TableSpec} {w : Wires} {pub : Nat → Bool}
    (layout : Layout t w) (room : Headroom t w)
    (rows : ∀ r ∈ rowsOf t pub w, defect r = 0) : Valid t pub w := by
  have width := layout.1
  simp only [rowsOf, List.mem_append, List.mem_cons, List.not_mem_nil, or_false,
    List.mem_map, List.mem_range, List.mem_flatMap] at rows
  have zero := equal_ok (room.wires 0 (by omega)) (y := 0) (.inl rfl)
    (rows _ (.inl (.inl (.inl (.inl rfl)))))
  have one := equal_ok (room.wires 1 (by omega)) (y := 1) (.inr rfl)
    (rows _ (.inl (.inl (.inl (.inr rfl)))))
  have bits (i) (hi : i < t.numWires) : Bit (w i) := by
    match i with
    | 0 => exact .inl zero
    | 1 => exact .inr one
    | j+2 =>
      have h := rows _ (.inl (.inl (.inr ⟨j,by omega,rfl⟩)))
      rw [Nat.add_comm 2] at h
      apply bit_ok (room.wires _ hi)
      simp only [defect,bitRow] at h
      grind only
  refine ⟨bits,zero,one,?_,?_,?_⟩
  · intro i hi
    exact equal_ok (room.wires _ (by omega)) (by cases pub i <;> decide)
      (rows _ (.inl (.inr ⟨i,hi,rfl⟩)))
  · intro c hc
    obtain ⟨g,hg,kind,formEq⟩ := room.coverage c hc
    have h := rows (equalRow (output w g) 0) (.inr ⟨g,hg,by
      rcases kind with e | e <;> simp [gateRows,e,output]⟩)
    have eq := equal_ok (room.gates g hg).1 (.inl rfl) h
    rw [formEq, one] at eq
    omega
  · intro g hg
    have h (r) (hr : r ∈ gateRows w g) := rows r (.inr ⟨g,hg,hr⟩)
    have extra := (layout.2.2 g hg).2
    obtain ⟨hz,hb⟩ := room.gates g hg
    unfold Gate
    unfold gateRows at h
    cases e : g.kind <;> rw [e] at h extra hb <;> dsimp only at h extra hb ⊢
    · exact equal_ok hz (.inl rfl) (h _ (.head _))
    · exact product_ok (bits _ extra.1) (bits _ extra.2) hz (h _ (.head _))
    · exact affine_ok hz (h _ (.head _))
    · exact equal_ok hz (.inl rfl) (h _ (.head _))
    · have a := factor_bit bits one extra.1 fun mem =>
        affine_ok hb.1 (h _ (List.mem_append_left _ (List.mem_append_left _
          (List.mem_map_of_mem mem))))
      have b := factor_bit bits one extra.2 fun mem =>
        affine_ok hb.2 (h _ (List.mem_append_left _ (List.mem_append_right _
          (List.mem_map_of_mem mem))))
      exact ⟨a,b,product_ok a b hz (h _ (List.mem_append_right _ (.head _)))⟩

/-- The same column must be opened on every rewind. Coverage allows a
single padded sumcheck over many tables and active rows. -/
theorem table_sound {t : TableSpec} {pub : Nat → Bool} {w : Wires}
    (n : Nat) (rows : Nat → Values) (S : List E) (nd : S.Nodup)
    (nz : ∀ x ∈ S, x ≠ 0) (long : 2^n < S.length)
    (forks : ∀ x ∈ S, Forks n (weighted rows x) 0 0)
    (layout : Layout t w) (room : Headroom t w)
    (cover : ∀ r ∈ rowsOf t pub w, ∃ i, i < 2^n ∧ rows i = r) :
    Satisfies t pub (decode t w) := by
  apply valid_satisfies layout
  apply rows_sound layout room
  intro r hr
  obtain ⟨i,hi,rfl⟩ := cover r hr
  exact row_challenge_sound n rows S nd nz long forks i hi

end Direct

/-! ## Positive-cone extraction from opened folds

A panel locates one table in a common padded wire space. A basis fork
selects one column of every panel simultaneously. Only the integer
relations after opening and removal of the random projections are used
below. The distinction between a wire mode tag and the number K of
columns in a panel is important.
-/

namespace Folded
open Table Srel
open PositiveConeGram.SchwartzZippel

structure Panel (K : Nat) where
  table : TableSpec
  base : Nat
  publicBits : Fin K → Nat → Bool
  active : Nat
  complements : Bool
  bounds : 0 < active ∧ active ≤ K ∧ (active < K → complements)

def localWires {K : Nat} (p : Panel K) (x : Wires) : Wires := fun i => x (p.base+i)

/-- Use the same literal pruning and row order as cone_forms and
transpose_v_spec in the folded verifier. -/
def virtual (w : Wires) (g : SparseRow) : List Int :=
  let z := output w g
  match g.kind with
  | .linear | .weighted => []
  | .affineBit => [z]
  | .product a b => [z,w a + w b - 2*z]
  | .bilinearProduct a b =>
    let u := form w false a.toList
    let v := form w false b.toList
    let zCheck := if Table.literal a.toList || Table.literal b.toList || Table.literal g.terms.toList
      then [] else [z]
    factorChecks w a.toList ++ factorChecks w b.toList ++ zCheck ++ [u+v-2*z]

/-- Rust inserts the complements in every panel of a partially filled table. -/
def physicalRows (w : Wires) (extra : Bool) (i : Nat) :=
  if extra then [w i, w 1 - w i] else [w i]

def cone (t : TableSpec) (w : Wires) (extra : Bool) :=
  (List.range t.numWires).flatMap (physicalRows w extra) ++
    t.constraints.toList.flatMap (virtual w)

def V {K : Nat} (panels : List (Panel K)) (x : Wires) :=
  panels.flatMap fun p => cone p.table (localWires p x) p.complements

private theorem physical_bit {t : TableSpec} {w : Wires} {extra : Bool}
    (bits : ∀ x ∈ cone t w extra, Bit x) (i : Nat) (hi : i < t.numWires) : Bit (w i) :=
  bits _ (List.mem_append_left _ (List.mem_flatMap.mpr
    ⟨i,List.mem_range.mpr hi, by cases extra <;> exact .head _⟩))

/-- V8 at a basis column, with the sum of each chunk tied to wire one. -/
structure Ports (t : TableSpec) (pub : Nat → Bool) (w : Wires) : Prop where
  zero : w 0 = 0
  one : w 1 = 1
  inputs : ∀ i, i < t.publicTies → w (2+i) = (pub i).toNat
  chunks : ∀ c ∈ t.onehotChunks.toList, chunkSum w c - w 1 = 0
  linear : ∀ g ∈ t.constraints.toList,
    g.kind = .linear ∨ g.kind = .weighted → output w g = 0

theorem cone_sound {extra : Bool} {t : TableSpec} {pub : Nat → Bool} {w : Wires}
    (layout : Layout t w) (ports : Ports t pub w) (bits : ∀ x ∈ cone t w extra, Bit x) :
    Satisfies t pub (decode t w) := by
  have physical (i) (hi : i < t.numWires) : Bit (w i) :=
    physical_bit bits i hi
  apply valid_satisfies layout
  refine ⟨physical,ports.zero,ports.one,ports.inputs,?_,?_⟩
  · intro c hc
    have h := ports.chunks c hc
    rw [ports.one] at h
    omega
  · intro g hg
    have vb (x) (hx : x ∈ virtual w g) : Bit x :=
      bits _ (List.mem_append_right _ (List.mem_flatMap.mpr ⟨g,hg,hx⟩))
    have shape := (layout.2.2 g hg).2
    unfold Gate
    unfold virtual at vb
    cases e : g.kind <;> rw [e] at vb shape <;> dsimp only at vb shape ⊢
    · exact ports.linear g hg (.inl e)
    · have xor := (boolDefect_eq_zero_iff _).mpr (vb _ (.tail _ (.head _)))
      exact ((topological_and_one_row_iff _ _ _
        (physical _ shape.1) (physical _ shape.2)).mp xor).1
    · exact vb _ (.head _)
    · exact ports.linear g hg (.inr e)
    · have a := factor_bit physical ports.one shape.1 fun mem =>
        vb _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ mem)))
      have b := factor_bit physical ports.one shape.2 fun mem =>
        vb _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ mem)))
      have xor := (boolDefect_eq_zero_iff _).mpr (vb _ (List.mem_append_right _ (.head _)))
      exact ⟨a,b,((topological_and_one_row_iff _ _ _ a b).mp xor).1⟩

/-- Transcript label after the verifier has selected its layout. For B4,
`wide` means the separate linked K=1024 domain, not just a large table. -/
def stageOneDomain (columns : Nat) (wide : Bool) : Option String :=
  match columns, wide with
  | 3, false => some "folded/hiding/v6"
  | 3, true => some "folded/hiding/v6/k1024"
  | 5, false => some "folded/b4/hiding/v4"
  | 5, true => some "folded/b4/hiding/v4/linked/k1024"
  | _, _ => none

theorem b4_domain_separation :
    stageOneDomain 5 true ≠ stageOneDomain 5 false ∧
    stageOneDomain 5 true ≠ stageOneDomain 3 true ∧
    stageOneDomain 5 true ≠ none := by decide

/-- Prefix of the standalone folded transcript through the stage-one digest.
The terminal transcript separately binds the complete table summaries. -/
def stageOne (columns : Nat) (wide : Bool) (tag : Nat) (vk stmt : ByteArray)
    (tables : Array TableSummaryV2) (uc : SinterVerifier.Words) :
    Option (ByteArray × TranscriptV2) := do
  guard (1 ≤ tag && tag ≤ 4 && vk.size == 32 && stmt.size == 32)
  guard (!tables.isEmpty && uc.size == FastHidingPcs.PCS_RANK_FAST * 64)
  guard (uc.all fun v => v.toNat < 2^32)
  let domain ← stageOneDomain columns wide
  let tr := (TranscriptV2.new beginDomain vk).absorbBytes domain.toUTF8
    (ByteArray.mk #[tag.toUInt8, columns.toUInt8])
  let tr := (tr.absorbBytes "statement".toUTF8 stmt).absorbU64 tables.size.toUInt64
  let tr := tables.foldl (fun acc t =>
    (acc.absorbU64 t.tableIdx.toUInt64).absorbU64 t.activeRows) tr
  let (digest, tr) := (tr.absorbRings "folded/u-c".toUTF8 uc).squeezeDigest "folded/stage1".toUTF8
  guard (tables.all fun t => ByteArray.beq t.stage1Digest digest)
  return (digest, tr)

/-- The 768 independent rows of the three-axis tensor. Each factor
is the difference of two bits drawn by the verifier. -/
structure TensorBin1 where
  logM : Nat
  limit : logM ≤ 38
  draws : Fin 3 → Fin BIN1_R → Nat → Bool × Bool

def TensorBin1.entry (j : TensorBin1) (r : Fin BIN1_R) (i : Nat) : Int :=
  let n3 := 2^(j.logM / 3)
  let n2 := 2^((j.logM - j.logM / 3) / 2)
  let factor := fun a k =>
    let b := j.draws a r k
    (b.1.toNat : Int) - b.2.toNat
  factor 0 (i / n3 / n2) * factor 1 (i / n3 % n2) * factor 2 (i % n3)

/-- Z at the K selector challenges, before decoding its signs to bits. -/
structure Openings (K : Nat) where
  C : Fin K → Wires
  Y : Fin K → Fin BIN1_R → Int
  G : Fin K → Fin K → Int
  Z : Fin K → Wires

variable {K : Nat} {panels : List (Panel K)} {o : Openings K} {j : TensorBin1}

/-- Exact integer checks for the basis forks. A pair of distinct basis
columns in V7 reads an off-diagonal entry of the same Gram matrix. -/
structure BasisChecks (panels : List (Panel K)) (j : TensorBin1) (o : Openings K) : Prop where
  layout : ∀ p ∈ panels, ∀ a, Layout p.table (localWires p (o.Z a))
  v5 : ∀ a r, ip (2^j.logM) (j.entry r) (o.Z a) = o.Y a r
  v6 : ∀ a, o.G a a = (V panels (o.Z a)).sum
  v7 : ∀ a b, listDot (V panels (o.Z a)) (V panels (o.Z b)) = o.G a b
  v8 : ∀ p ∈ panels, ∀ a : Fin K, let w := localWires p (o.Z a)
    if a.val < p.active then Ports p.table (p.publicBits a) w else w 1 = 0

def TablesValid (panels : List (Panel K)) (W : Fin K → Wires) : Prop :=
  ∀ p ∈ panels, ∀ a : Fin K, let w := localWires p (W a)
    if a.val < p.active then Satisfies p.table (p.publicBits a) (decode p.table w)
    else ∀ i, i < p.table.numWires → w i = 0

private theorem self_dot (l : List Int) : listDot l l = sqNorm l := by
  induction l <;> simp [listDot, sqNorm, *]

theorem basis_extraction (checks : BasisChecks panels j o) :
    TablesValid panels o.Z ∧
    (∀ a b, o.G a b = listDot (V panels (o.Z a)) (V panels (o.Z b))) ∧
    ∀ a r, o.Y a r = ip (2^j.logM) (j.entry r) (o.Z a) := by
  refine ⟨?_,fun a b => (checks.v7 a b).symm,fun a r => (checks.v5 a r).symm⟩
  intro p hp a
  let col := V panels (o.Z a)
  have diag : sqNorm col = col.sum :=
    (self_dot col).symm.trans ((checks.v7 a a).trans (checks.v6 a))
  have all := (shared_gram_diagonal_iff [col]).mp (by simpa using diag) col (.head _)
  let w := localWires p (o.Z a)
  have bits (x) (hx : x ∈ cone p.table w p.complements) :=
    all x (List.mem_flatMap.mpr ⟨p,hp,hx⟩)
  have ports := checks.v8 p hp a
  dsimp only at ports ⊢
  split
  · rename_i active
    rw [ite_eq_left active] at ports
    exact cone_sound (checks.layout p hp a) ports bits
  · rename_i padded
    rw [ite_eq_right padded] at ports
    have extra := p.bounds.2.2 (by omega)
    intro i hi
    have b := physical_bit bits i hi
    have c := bits (w 1 - w i) (List.mem_append_left _ (List.mem_flatMap.mpr
      ⟨i,List.mem_range.mpr hi,by rw [extra]; exact .tail _ (.head _)⟩))
    change w 1 = 0 at ports
    change w i = 0
    unfold Bit at b c
    omega

/-- Standalone B4 residuals for one signed key row and one fold. The
bounds and both congruences are checked before recombining the limbs. -/
structure SplitCheck {M : Nat} (lo hi z : Fin M → Int) (C α : Fin K → Int)
    (q0 q1 carry prime : Int) : Prop where
  primeOk : prime = 2013265921 ∨ prime = 2130706433
  width : M ≤ 1048576
  cols : K ≤ 1024
  low : ∀ i, (lo i).natAbs ≤ 32767
  high : ∀ i, (hi i).natAbs ≤ 65024
  response : ∀ i, (z i).natAbs ≤ 16384
  image : ∀ i, (C i).natAbs ≤ 16384*(1+2048+2048^2)
  challenge : ∀ i, (α i).natAbs ≤ 127
  quotient0 : q0.natAbs ≤ 16384
  quotient1 : q1.natAbs ≤ 16384*(1+512)
  carryBound : carry.natAbs ≤ 16384*(1+4096+4096^2)
  res0 : ((finSum fun i => lo i * z i) - (finSum fun a => C a * α a) - q0) % (P60:Int) =
    (32768*carry) % (P60:Int)
  res1 : ((finSum fun i => hi i * z i) + carry - (prime / 32768) * q0) % (P60:Int) =
    (prime*q1) % (P60:Int)

theorem b4_opening {M : Nat} {lo hi z : Fin M → Int} {C α : Fin K → Int}
    {q0 q1 carry prime : Int} (h : SplitCheck lo hi z C α q0 q1 carry prime) :
    let d := (finSum fun i => lo i * z i) + 32768 * (finSum fun i => hi i * z i)
    let c := finSum fun a => C a * α a
    d - c = prime * (q0 + 32768*q1) ∧ d % prime = c % prime :=
  (b4_split_to_pm60_nowrap_sound lo hi z C α q0 q1 carry prime h.primeOk h.width h.cols
    h.low h.high h.response h.image h.challenge h.quotient0 h.quotient1 h.carryBound).2.2
    h.res0 h.res1

end Folded

/-! ## Consistency of a further response with the selector openings -/

open PositiveConeGram.SchwartzZippel PositiveConeGram.Extraction

/-- The key is a parameter, so the collision cannot change which matrix
was used. B4 is represented by a single CRT lift of its two residue rows. -/
structure WholeSystemMsisCollision (id : DeployedKeyId) (key : Key) (n : Nat) where
  modulus : key.q = keyModulus id
  dimension : key.rows = keyDim id
  vector : Vec
  nonzero : ∃ i, i < n ∧ ¬ (key.q : Int) ∣ vector i
  kernel : ∀ r, r < key.rows → key.apply n vector r = 0
  infinity : Small n (betaInfExtracted id) vector
  squared : sq n vector ≤ (betaExtractedSq id : Int)

/-- Binding of two short openings on a fixed key. The dimension
and coefficient budgets are supplied by the calling branch. -/
theorem opening_consistency_difference {id : DeployedKeyId} {key : Key} {n b : Nat} {x y : Vec}
    (modulus : key.q = keyModulus id) (dim : key.rows = keyDim id)
    (inf : 2*b ≤ betaInfExtracted id) (sqBound : n*(2*b)*(2*b) ≤ betaExtractedSq id)
    (hx : Small n b x) (hy : Small n b y)
    (eq : ∀ r, r < key.rows → key.apply n x r = key.apply n y r) :
    (∀ i, i < n → x i = y i) ∨
    ∃ c : WholeSystemMsisCollision id key n, c.vector = fun i => x i - y i := by
  have safe : 2*b < key.q := by
    have := (deployed_keys_no_wrap id).1
    rw [modulus]
    omega
  rcases opening_unique_or_msis safe hx hy eq with same | col
  · exact .inl same
  · refine .inr ⟨⟨modulus,dim,_,col.1,col.2.1,?_,?_⟩, rfl⟩
    · intro i hi
      have := hx i hi
      have := hy i hi
      dsimp only
      omega
    · apply Int.le_trans col.2.2
      exact_mod_cast sqBound

theorem opening_consistency {id : DeployedKeyId} {key : Key} {n b : Nat} {x y : Vec}
    (modulus : key.q = keyModulus id) (dim : key.rows = keyDim id)
    (inf : 2*b ≤ betaInfExtracted id) (sqBound : n*(2*b)*(2*b) ≤ betaExtractedSq id)
    (hx : Small n b x) (hy : Small n b y)
    (eq : ∀ r, r < key.rows → key.apply n x r = key.apply n y r) :
    (∀ i, i < n → x i = y i) ∨ Nonempty (WholeSystemMsisCollision id key n) := by
  exact (opening_consistency_difference modulus dim inf sqBound hx hy eq).imp_right
    fun ⟨c,_⟩ => ⟨c⟩

namespace Folded

def mix {K : Nat} (W : Fin K → Vec) (α : Fin K → Int) : Vec :=
  fun i => finSum fun a => W a i * α a

private theorem mix_ip {K : Nat} (W : Fin K → Vec) (α : Fin K → Int)
    (n : Nat) (a : Vec) :
    ip n a (mix W α) = finSum fun i => ip n a (W i) * α i := by
  induction K with
  | zero =>
    unfold ip mix
    simp only [finSum, Int.mul_zero]
    induction n <;> simp [sumR, *]
  | succ k ih =>
    let up := fun i : Fin k => (⟨i.val, Nat.lt_succ_of_lt i.isLt⟩ : Fin (k+1))
    have h := ih (fun i => W (up i)) (fun i => α (up i))
    unfold ip mix at h ⊢
    rw [finSum]
    simp only [finSum, Int.mul_add, sumR_add_ext, ← Int.mul_assoc, sumR_mul_right_ext]
    rw [h]

variable {K : Nat} {o : Openings K} {j : TensorBin1} {panels : List (Panel K)}
  {id : DeployedKeyId} {key : Key} {n b : Nat}

-- A B4 opening supplies both short residual checks. The two layout
-- equalities identify the split products with the corresponding CRT rows.
def SplitRow (n K : Nat) (lhs rhs prime : Int) : Prop :=
  ∃ (lo hi z : Fin n → Int) (C α : Fin K → Int) (q0 q1 carry : Int),
    SplitCheck lo hi z C α q0 q1 carry prime ∧
    lhs % prime = ((finSum fun i => lo i * z i) +
      32768 * (finSum fun i => hi i * z i)) % prime ∧
    rhs % prime = (finSum fun a => C a * α a) % prime

def CheckedRow (id : DeployedKeyId) (n K : Nat) (lhs rhs : Int) :=
  if id = .stage1B4Rank6 then
    SplitRow n K lhs rhs 2013265921 ∧ SplitRow n K lhs rhs 2130706433
  else lhs % (P60 : Int) = rhs % (P60 : Int)

theorem checked_row_eq {x y : Int} (h : CheckedRow id n K x y) :
    x % (keyModulus id : Int) = y % (keyModulus id : Int) := by
  have residue (p) (hp : SplitRow n K x y p) : x % p = y % p := by
    obtain ⟨_,_,_,_,_,_,_,_,check,left,right⟩ := hp
    exact left.trans ((b4_opening check).2.trans right.symm)
  cases id <;> try exact h
  simp only [CheckedRow, ↓reduceIte] at h
  have h0 := residue _ h.1
  have h1 := residue _ h.2
  apply Int.emod_eq_emod_iff_emod_sub_eq_zero.mpr
  apply Int.emod_eq_zero_of_dvd
  obtain ⟨u,hu⟩ := Int.dvd_of_emod_eq_zero (Int.emod_eq_emod_iff_emod_sub_eq_zero.mp h0)
  obtain ⟨v,hv⟩ := Int.dvd_of_emod_eq_zero (Int.emod_eq_emod_iff_emod_sub_eq_zero.mp h1)
  refine ⟨913159918 * v + (-862828269) * u,?_⟩
  have bez : (2013265921:Int) * 913159918 + 2130706433 * (-862828269) = 1 := by decide +kernel
  change x-y = (2013265921 * 2130706433 : Int) * _
  rw [Int.mul_add]
  calc
    x - y = (2013265921 * 913159918 + 2130706433 * (-862828269)) * (x-y) := by
      rw [bez, Int.one_mul]
    _ = _ := by
      rw [Int.add_mul]
      congr 1
      · rw [hv]; ac_rfl
      · rw [hu]; ac_rfl

/-- V4 on K selector forks and one further opening of the same C. -/
structure FoldCheck (id : DeployedKeyId) (key : Key) (n b : Nat)
    (o : Openings K) (α : Fin K → Int) (z : Vec) : Prop where
  kind : id = .pcsUniversal12 ∨ id = .stage1B4Rank6
  modulus : key.q = keyModulus id
  dimension : key.rows = keyDim id
  infBudget : 2*b ≤ betaInfExtracted id
  sqBudget : n*(2*b)*(2*b) ≤ betaExtractedSq id
  selector : ∀ a r, r < key.rows → CheckedRow id n K (ip n (key.A r) (o.Z a)) (o.C a r)
  response : ∀ r, r < key.rows → CheckedRow id n K (ip n (key.A r) z) (mix o.C α r)
  shortZ : Small n b z
  shortMix : Small n b (mix o.Z α)

private theorem mix_mod {K : Nat} (x y α : Fin K → Int) (q : Int)
    (h : ∀ a, x a % q = y a % q) :
    (finSum fun i => x i * α i) % q = (finSum fun i => y i * α i) % q := by
  induction K with
  | zero => rfl
  | succ k ih =>
    let up := fun i : Fin k => (⟨i.val, Nat.lt_succ_of_lt i.isLt⟩ : Fin (k+1))
    have s := ih (fun i => x (up i)) (fun i => y (up i)) (fun i => α (up i))
      (fun i => h (up i))
    rw [finSum, finSum, Int.add_emod, Int.add_emod _ (y _ * _), s,
      Int.mul_emod, Int.mul_emod (y _), h]

/-- Identify the short kernel vector from this particular response. -/
theorem fold_consistency_difference {α : Fin K → Int} {z : Vec} (h : FoldCheck id key n b o α z) :
    (∀ i, i < n → z i = mix o.Z α i) ∨
    ∃ c : WholeSystemMsisCollision id key n, c.vector = fun i => z i - mix o.Z α i := by
  have eq (r) (hr : r < key.rows) : key.apply n z r = key.apply n (mix o.Z α) r := by
    rw [Key.apply, Key.apply, h.modulus, checked_row_eq (h.response r hr), mix_ip]
    exact (mix_mod (fun a => ip n (key.A r) (o.Z a)) (fun a => o.C a r)
      α _ (fun a => checked_row_eq (h.selector a r hr))).symm
  exact opening_consistency_difference h.modulus h.dimension h.infBudget h.sqBudget h.shortZ h.shortMix eq

theorem fold_consistency {α : Fin K → Int} {z : Vec} (h : FoldCheck id key n b o α z) :
    (∀ i, i < n → z i = mix o.Z α i) ∨ Nonempty (WholeSystemMsisCollision id key n) := by
  exact (fold_consistency_difference h).imp_right fun ⟨c,_⟩ => ⟨c⟩

theorem opened_folds_sound {α : Fin K → Int} {z : Vec}
    (basis : BasisChecks panels j o) (extra : FoldCheck id key n b o α z) :
    (TablesValid panels o.Z ∧
     (∀ a b, o.G a b = listDot (V panels (o.Z a)) (V panels (o.Z b))) ∧
     (∀ a r, o.Y a r = ip (2^j.logM) (j.entry r) (o.Z a)) ∧
     (∀ i, i < n → z i = mix o.Z α i)) ∨
    Nonempty (WholeSystemMsisCollision id key n) := by
  obtain ⟨tables, gram, proj⟩ := basis_extraction basis
  exact (fold_consistency extra).imp_left fun same => ⟨tables,gram,proj,same⟩

end Folded

namespace Radix
open FastHidingPcs

/-- range.rs evaluates the quartic using a shared product. -/
theorem quartic (x : E4) :
    let y := x * (x + 1)
    y * (y - 2) = vanish2Bit x := by
  unfold vanish2Bit
  grind only

/-- The verifier's two offsets, in integer representatives. -/
def value (narrow : Bool) (d : Nat → Int) :=
  recomposeCentered2Bit 8 d + if narrow then -5462 else 10922

theorem wide_offset (d : Nat → Int) :
    value false d = DigitMode.twoBit.recomposeFold d := by
  simp [value,DigitMode.recomposeFold,recomposeSigned2Bit,recomposeUnsigned2Bit,
    recomposeCentered2Bit,sumR]
  omega

/-- W0 has seven centered radix-four digits and a binary top plane.
The sign check is additional to the quartic check at every coordinate. -/
theorem narrow_range (d : Nat → Int) (digits : ∀ i, i < 8 → IsDigit2Int (d i))
    (sign : vanish1Bit (Slot.embedE4 (d 7)) = 0) :
    -16384 ≤ value true d ∧ value true d < 16384 := by
  have h := DigitMode.twoBit.validDigit_natAbs_le (d 7) (digits 7 (by decide))
  have signBit := (vanish1Bit_int_nowrap (d 7) (by
    change _ ≤ 2 at h
    unfold P60
    omega)).mp sign
  have lo := recomposeUnsigned2Bit_bound 7 d (fun i hi => digits i (by omega))
  have eq : value true d = recomposeUnsigned2Bit 7 d + 16384 * d 7 - 16384 := by
    simp [value,recomposeCentered2Bit,recomposeUnsigned2Bit,sumR]
    omega
  rw [eq]
  rcases signBit with h | h <;> omega

/-- Consecutive groups of eight coefficients within a ring encode one
logical coordinate, with the plane as the least significant index. -/
abbrev Blocks (m : Nat) := Fin m → Fin R_BLK_STEPPED → Fin 64 → Int
abbrev Matrix := Fin 12 → Fin R_BLK_STEPPED → R60
abbrev Roots (m : Nat) := Fin m → Fin 12 → R60

def planes {m : Nat} (w : Blocks m) (j : Fin m) (i : Fin R_BLK_STEPPED) (k : Fin 8) (p : Nat) :=
  w j i ⟨8*k.val + p%8, by omega⟩

def narrow {m : Nat} (w : Blocks m) (j : Fin m) (i : Fin R_BLK_STEPPED) (k : Fin 8) :=
  value true (planes w j i k)

def Ranged {m : Nat} (w : Blocks m) :=
  ∀ j i k, -16384 ≤ narrow w j i k ∧ narrow w j i k < 16384

def SignCheck {m : Nat} (w : Blocks m) :=
  ∀ j i k, vanish1Bit (Slot.embedE4 (planes w j i k 7)) = 0

def Opens {m : Nat} (A : Matrix) (T : Roots m) (w : Blocks m) :=
  (∀ j i k, IsDigit2Int (w j i k)) ∧
  ∀ j r, dotR60 (A r) (fun i => intToRq P60 64 (w j i)) = T j r

variable {m tag width data B depth : Nat} {A : Matrix}
  {term : Fin (profileRank tag) → Fin width → R60}
  {root : Fin (profileRank tag) → R60}

abbrev Chain (m tag width data B depth : Nat) (A : Matrix)
    (term : Fin (profileRank tag) → Fin width → R60) (root : Fin (profileRank tag) → R60) :=
  FastPcsChain .twoBit 12 m R_BLK_STEPPED (profileRank tag) width data B A term root depth

def leafBudget (B : Nat) := 2 * (2 * (B+B) + 256 * 256 * B)

abbrev Collision (A : Matrix) (tag width B : Nat)
    (term : Fin (profileRank tag) → Fin width → R60) :=
  FastPcsMsisCollision 12 R_BLK_STEPPED (profileRank tag) width A term
    (betaInfExtracted .pcsUniversal12) (leafBudget B)

/-- The original stepped schedules use Rice k = 26. The 1152 rings include the
1140 leaf positions and twelve low root remainders, followed by the bank. -/
def foldedTerminalSq (tag : Nat) :=
  (8 * profileMaxOp tag)^2 *
    (2 * (LEAF_RINGS_STEPPED + bankWidth tag 0 + profileRank tag) * 64 * 2^(2 * 26))

theorem folded_terminal_parameters (tag : Nat) (lo : 1 ≤ tag) (hi : tag ≤ 4) :
    receiptRiceK tag 3 = 26 ∧ receiptRiceK tag 5 = 26 ∧
    LEAF_RINGS_STEPPED + bankWidth tag 0 =
      (if tag == 1 then 1188 else if tag == 2 then 1190 else 1230) ∧
    4 * foldedTerminalSq tag < P60^2 := by
  have : tag = 1 ∨ tag = 2 ∨ tag = 3 ∨ tag = 4 := by omega
  rcases this with rfl | rfl | rfl | rfl <;> decide +kernel

private theorem rice_min_bits {bytes : ByteArray} {count k maxAbs maxNorm norm : Nat}
    {z : Array Int} (ok : riceUnpackV2 bytes count k maxAbs maxNorm = some (z, norm)) :
    count * (k + 1) ≤ 8 * bytes.size := by
  unfold riceUnpackV2 at ok
  split at ok
  · cases ok
  · rename_i valid
    apply Nat.le_of_not_gt
    intro tooShort
    exact valid (by simp only [Bool.or_eq_true, decide_eq_true_eq, tooShort, or_true])

/-- Response floor for the original full-width eight-plane leaf. -/
theorem folded_response_floor {bytes : ByteArray} {columns maxAbs maxNorm norm : Nat}
    {z : Array Int} (lo : 1 ≤ tag) (hi : tag ≤ 4) (family : columns = 3 ∨ columns = 5)
    (ok : riceUnpackV2 bytes ((LEAF_RINGS_STEPPED + bankWidth tag 0) * 64)
      (receiptRiceK tag columns) maxAbs maxNorm = some (z, norm)) :
    256608 ≤ bytes.size ∧ 90 * 1024 < bytes.size := by
  obtain ⟨pm, b4, widthEq, _⟩ := folded_terminal_parameters tag lo hi
  have rice : receiptRiceK tag columns = 26 := by
    rcases family with rfl | rfl
    · exact pm
    · exact b4
  rw [rice] at ok
  have lower := rice_min_bits ok
  rw [widthEq] at lower
  split at lower <;> first | omega | (split at lower <;> omega)

/-- Width includes the full non-identity part of the folded terminal. -/
theorem collision_budgets (lo : 1 ≤ tag) (hi : tag ≤ 4)
    (widthOk : width ≤ LEAF_RINGS_STEPPED + bankWidth tag 0)
    (bOk : B ≤ 2 * (width + profileRank tag) * 64 * 2^(2 * 26)) :
    leafBudget B ≤ foldedTerminalSq tag ∧
    R_BLK_STEPPED * (64 * (66048 * 66048)) = betaExtractedSq .pcsUniversal12 := by
  refine ⟨?_,by decide +kernel⟩
  have casesTag : tag = 1 ∨ tag = 2 ∨ tag = 3 ∨ tag = 4 := by omega
  rcases casesTag with rfl | rfl | rfl | rfl <;>
    simp [leafBudget, foldedTerminalSq, profileRank, profileMaxOp, LEAF_RINGS_STEPPED,
      bankWidth, profileSecretRings]
      at widthOk bOk ⊢ <;> omega

def directOpeningSq (tag width : Nat) :=
  2 * (width + profileRank tag) * 64 * 2^(2 * profileRiceK tag)

/-- A direct competitor uses the direct width allowance, zero-extended
under the common key. Full-width folded competitors use foldedTerminalSq. -/
def directPrefix (tag width : Nat) := min width (256 + bankWidth tag 0)

theorem stepped_terminal_budget (lo : 1 ≤ tag) (hi : tag ≤ 4)
    (widthOk : width ≤ LEAF_RINGS_STEPPED + bankWidth tag 0)
    (bOk : B ≤ 2 * (width + profileRank tag) * 64 * 2^(2 * 26)) :
    2 * (2 * (B + B) + 256 * 256 * directOpeningSq tag (directPrefix tag width)) ≤
      betaExtractedSq (terminalKey tag) := by
  rw [(terminal_profile_parameters tag lo hi).2.2]
  have casesTag : tag = 1 ∨ tag = 2 ∨ tag = 3 ∨ tag = 4 := by omega
  rcases casesTag with rfl | rfl | rfl | rfl <;>
    simp [directOpeningSq, directPrefix, profileRank, profileMaxOp, profileRiceK, LEAF_RINGS_STEPPED,
      bankWidth, profileSecretRings, V03.foldedLeafRings, V03.pcsRank] at widthOk bOk ⊢ <;> omega

/-- Every node opens its own commitments. A different valid opening at
any recursive node gives a collision on the same 8192-column key.
At the signed terminal we give both the direct and folded budgets,
with the corresponding bounds on the competing opening. -/
theorem stepped_rblk_to_1col_whiteout_leaf_extract {n : Nat} {d : Stepped.Planes n}
    (chain : Stepped.Chain A term B R_BLK_STEPPED depth n d)
    (lo : 1 ≤ tag) (hi : tag ≤ 4)
    (widthOk : width ≤ LEAF_RINGS_STEPPED + bankWidth tag 0)
    (bOk : B ≤ 2 * (width + profileRank tag) * 64 * 2^(2 * 26)) :
    Stepped.Valid d ∧
    chain.Extracted (directOpeningSq tag (directPrefix tag width)) (betaExtractedSq (terminalKey tag)) ∧
    chain.Extracted B (foldedTerminalSq tag) ∧
    keyRank (terminalKey tag) = profileRank tag ∧ keyModulus (terminalKey tag) = P60 ∧
    betaInfExtracted .pcsUniversal12 = 66048 ∧
    R_BLK_STEPPED * (64 * (66048 * 66048)) = betaExtractedSq .pcsUniversal12 ∧
    4 * betaExtractedSq .pcsUniversal12 < P60^2 ∧
    4 * betaExtractedSq (terminalKey tag) < P60^2 ∧ 4 * foldedTerminalSq tag < P60^2 := by
  obtain ⟨folded, sq⟩ := collision_budgets lo hi widthOk bOk
  obtain ⟨rank, modulus, _⟩ := terminal_profile_parameters tag lo hi
  obtain ⟨digits, direct⟩ := Stepped.bottom_up chain (stepped_terminal_budget lo hi widthOk bOk)
  have termSmall := (deployed_keys_no_wrap (terminalKey tag)).2
  rw [modulus] at termSmall
  exact ⟨digits, direct, (Stepped.bottom_up chain (alt := B) folded).2, rank, modulus,
    rfl, sq, (deployed_keys_no_wrap .pcsUniversal12).2, termSmall,
    (folded_terminal_parameters tag lo hi).2.2.2⟩

/-- Align any number of separately opened views with the extracted root.
A disagreement retains the actual universal matrix and terminal matrix. -/
theorem extract_root (chain : Chain m tag width data B depth A term root)
    {T : Roots m} (ht : chain.rootBlocks = some T) :
    ∃ w, Opens A T w ∧
      ((∀ v, Opens A T v → v = w) ∨ Nonempty (Collision A tag width B term)) := by
  cases chain with
  | leaf fork => simp [FastPcsChain.rootBlocks] at ht
  | layer step next =>
    simp only [FastPcsChain.rootBlocks] at ht
    injection ht with hT
    subst hT
    obtain ⟨hd, ho, bind⟩ := (fast_hiding_pcs_bottom_up_extraction (.layer step next)).1
    refine ⟨step.witness, ⟨hd, ho⟩, ?_⟩
    by_cases c : Nonempty (Collision A tag width B term)
    · exact .inr c
    left
    intro v hv
    funext j i k
    apply Classical.byContradiction
    intro h
    obtain ⟨col, _⟩ := bind j (v j) (hv.1 j) (hv.2 j) ⟨i,k,h⟩
    exact c ⟨.inner 0 col⟩

/-- Logical coefficient in layers.rs. A ring takes 512 consecutive
small digits, with the plane index varying fastest. -/
def logical (w : Blocks m) (ring k : Nat) : Int :=
  if h : ring / 1024 < m then
    narrow w ⟨ring/1024,h⟩ ⟨8*(ring%1024) + k%64/8, by unfold R_BLK_STEPPED; omega⟩ ⟨k%8,by omega⟩
  else 0

/-- The layout supplies the aligned offsets for one stage-one key block
and one response index. The Z segments map padded tensor coordinates
to a physical panel and word. G uses a shared lower triangle. -/
structure Segments (K : Nat) where
  b4 : Bool
  cBase : Nat
  cStride : Nat
  yBase : Nat
  gBase : Nat
  gStride : Nat
  zWord : Nat → Option (Nat × Nat)
  response : Fin foldedTau

variable {K : Nat}

def Segments.id (s : Segments K) :=
  if s.b4 then DeployedKeyId.stage1B4Rank6 else DeployedKeyId.pcsUniversal12

def word60 (d : Nat → Int) : Int :=
  (d 0 + 16384) + 32768 * ((d 1 + 16384) + 32768 * ((d 2 + 16384) + 32768 * (d 3 + 16384)))

def joinB4 (x y : Int) := x + 2013265921 * (((y-x)*913159918) % 2130706433)

theorem joinB4_residues (x y : Int) :
    joinB4 x y % 2013265921 = x % 2013265921 ∧
    joinB4 x y % 2130706433 = y % 2130706433 := by
  unfold joinB4
  omega

def Segments.image (s : Segments K) (w : Blocks m) (a : Fin K) (r : Nat) :=
  let d := fun i => logical w (s.cBase + i*s.cStride + a.val) (r%64)
  if s.b4 then
    let limb := fun p =>
      let base := 3 * ((2*(r/256)+p)*4 + r%256/64)
      d base + 2048*(d (base+1) + 2048*d (base+2))
    joinB4 (limb 0) (limb 1)
  else word60 (fun i => d (4*(r/64)+i))

def Segments.projection (s : Segments K) (w : Blocks m) (a : Fin K) (r : Fin BIN1_R) :=
  let idx := s.yBase + a.val*16 + r.val/64
  logical w idx r.val + 1024 * logical w (idx + 16*K) r.val

def Segments.gram (s : Segments K) (w : Blocks m) (a b : Fin K) :=
  let i := max a.val b.val
  let index := i*(i+1)/2 + min a.val b.val
  word60 (fun d => logical w (s.gBase + d*s.gStride + index/64) index)

def Segments.z (s : Segments K) (w : Blocks m) (i : Nat) :=
  match s.zWord (i/64) with
  | none => 0
  | some (base,stride) =>
    let d := fun n => logical w (base + n*stride) i
    zResponse s.b4 K s.response.val d

/-- Each selector gets a separate W0 since Z is committed after Alpha.
The extra response is indexed by none. C, Y and G precede this draw. -/
abbrev Rewinds (K m : Nat) := Option (Fin K) → Blocks m

def Segments.common (s : Segments K) (v : Rewinds K m) : Prop :=
  ∀ a, s.image (v (some a)) = s.image (v none) ∧
    s.projection (v (some a)) = s.projection (v none) ∧
    s.gram (v (some a)) = s.gram (v none)

def Segments.readout (s : Segments K) (v : Rewinds K m) : Folded.Openings K :=
  ⟨s.image (v none),s.projection (v none),s.gram (v none),fun a => s.z (v (some a))⟩

/-- Conditional on checked offsets, common earlier commitments and
unprojected integer relations. Each range, Gram and fold view must open
the corresponding root. The roots may change with the Alpha challenge. -/
theorem opened_root_sound {n b : Nat} {key : Key} {panels : List (Folded.Panel K)}
    {j : Folded.TensorBin1} {α : Fin K → Int} (s : Segments K)
    {T : Option (Fin K) → Roots m}
    (roots : ∀ a, ∃ w, Opens A (T a) w ∧
      ((∀ v, Opens A (T a) v → v = w) ∨ Nonempty (Collision A tag width B term)))
    {rng gram fold : Rewinds K m}
    (hr : ∀ a, Opens A (T a) (rng a)) (hg : ∀ a, Opens A (T a) (gram a))
    (hf : ∀ a, Opens A (T a) (fold a)) (sign : ∀ a, SignCheck (rng a))
    (common : s.common gram) (checks : Folded.BasisChecks panels j (s.readout gram))
    (v4 : Folded.FoldCheck s.id key n b (s.readout fold) α (s.z (fold none))) :
    ((∀ a, Opens A (T a) (rng a) ∧ Ranged (rng a)) ∧ s.common rng ∧
      Folded.TablesValid panels (s.readout rng).Z ∧
      ∀ i, i < n → s.z (rng none) i = Folded.mix (s.readout rng).Z α i) ∨
    Nonempty (Collision A tag width B term) ∨ Nonempty (WholeSystemMsisCollision s.id key n) := by
  by_cases col : Nonempty (Collision A tag width B term)
  · exact .inr (.inl col)
  have agree (v : Rewinds K m) (hv : ∀ a, Opens A (T a) (v a)) : v = rng := by
    funext a
    obtain ⟨w,_,bind⟩ := roots a
    have same := bind.resolve_right col
    exact (same _ (hv a)).trans (same _ (hr a)).symm
  rw [agree gram hg] at checks common
  rw [agree fold hf] at v4
  rcases Folded.opened_folds_sound checks v4 with good | alt
  · refine .inl ⟨fun a => ⟨hr a,?_⟩,common,good.1,good.2.2.2⟩
    intro u i k
    exact narrow_range _ (fun _ _ => (hr a).1 u i _) (sign a u i k)
  · exact .inr (.inr alt)

theorem fixed_opened_root_sound {n b : Nat} {key : Key} {panels : List (Folded.Panel K)}
    {j : Folded.TensorBin1} {α : Fin K → Int} (s : Segments K)
    {terminal : Option (Fin K) → Fin (profileRank tag) → R60}
    (chain : ∀ a, Chain m tag width data B depth A term (terminal a))
    {T : Option (Fin K) → Roots m} (ht : ∀ a, (chain a).rootBlocks = some (T a))
    {rng gram fold : Rewinds K m}
    (hr : ∀ a, Opens A (T a) (rng a)) (hg : ∀ a, Opens A (T a) (gram a))
    (hf : ∀ a, Opens A (T a) (fold a)) (sign : ∀ a, SignCheck (rng a))
    (common : s.common gram) (checks : Folded.BasisChecks panels j (s.readout gram))
    (v4 : Folded.FoldCheck s.id key n b (s.readout fold) α (s.z (fold none))) :
    ((∀ a, Opens A (T a) (rng a) ∧ Ranged (rng a)) ∧ s.common rng ∧
      Folded.TablesValid panels (s.readout rng).Z ∧
      ∀ i, i < n → s.z (rng none) i = Folded.mix (s.readout rng).Z α i) ∨
    Nonempty (Collision A tag width B term) ∨ Nonempty (WholeSystemMsisCollision s.id key n) := by
  exact opened_root_sound s (fun a => extract_root (chain a) (ht a)) hr hg hf sign common checks v4

/-- One fork at the full-width outer commitment. Both descendants can
shrink independently down to signed Whiteout leaves. -/
structure RootFork (A : Matrix) (term : Fin (profileRank tag) → Fin width → R60)
    (B depth : Nat) (T : Roots m) where
  step : LayerFork .twoBit 12 m R_BLK_STEPPED A
  root : step.T = T
  left : ∀ j, Stepped.Chain A term B R_BLK_STEPPED depth R_BLK_STEPPED (step.wDigits1 j)
  right : ∀ j, Stepped.Chain A term B R_BLK_STEPPED depth R_BLK_STEPPED (step.wDigits2 j)

variable {T₀ : Roots m}

/-- The actual field expression cleared by the outer fork, before centering. -/
def RootFork.xExt (f : RootFork A term B depth T₀) (j : Fin m) (i : Fin R_BLK_STEPPED) : R60 :=
  let δ := intToRq P60 64 (fun t => f.step.cFork1 j t - f.step.cFork2 j t)
  let w₁ t := DigitMode.twoBit.recomposeFold (f.step.wDigits1 j i t)
  let w₂ t := DigitMode.twoBit.recomposeFold (f.step.wDigits2 j i t)
  mulRq P60 64 (invRq P60 3 ZETA16 δ)
    (fun t => intToRq P60 64 w₁ t - intToRq P60 64 w₂ t)

private theorem extract_step (depth : Nat) (f : LayerFork .twoBit 12 m R_BLK_STEPPED A)
    (root : f.T = T₀) (left : ∀ j, Stepped.Valid (f.wDigits1 j))
    (right : ∀ j, Stepped.Valid (f.wDigits2 j)) :
    Opens A T₀ f.witness ∧
    ((∀ v, Opens A T₀ v → v = f.witness) ∨ Nonempty (Collision A tag width B term)) := by
  let step : RecursiveLayerStep .twoBit 12 m R_BLK_STEPPED A := ⟨f, left, right⟩
  obtain ⟨digits, opened, bind⟩ := layer_fork_extract step
  refine ⟨⟨digits, fun j r => (opened j r).trans (congrFun (congrFun root j) r)⟩, ?_⟩
  by_cases col : Nonempty (Collision A tag width B term)
  · exact .inr col
  left
  intro v hv
  funext j i k
  apply Classical.byContradiction
  intro ne
  obtain ⟨c, _⟩ := bind j (v j) (hv.1 j)
    (fun r => (hv.2 j r).trans (congrFun (congrFun root.symm j) r)) ⟨i,k,ne⟩
  exact col ⟨.inner depth c⟩

theorem RootFork.extract (f : RootFork A term B depth T₀) :
    Opens A T₀ f.step.witness ∧
    ((∀ v, Opens A T₀ v → v = f.step.witness) ∨ Nonempty (Collision A tag width B term)) :=
  extract_step depth f.step f.root
    (fun j => (Stepped.bottom_up (f.left j) (alt := B) (budget := leafBudget B) (Nat.le_refl _)).1)
    (fun j => (Stepped.bottom_up (f.right j) (alt := B) (budget := leafBudget B) (Nat.le_refl _)).1)

/-- The structured message fixes its public root on each rewind. The
three extraction trees have the same key and images, but can have
different responses. The mode selects the stage-one arithmetic. -/
structure FoldedSplf60V2Receipt (K m tag width B depth : Nat) (A : Matrix)
    (term : Fin (profileRank tag) → Fin width → R60) where
  columns : Nat
  layout : Segments K
  profile : 1 ≤ tag ∧ tag ≤ 4
  mode : columns = if layout.b4 then 5 else 3
  widthOk : width ≤ LEAF_RINGS_STEPPED + bankWidth tag 0
  budget : B ≤ 2 * (width + profileRank tag) * 64 * 2^(2 * 26)
  roots : Option (Fin K) → Roots m
  rangeFork : ∀ a, RootFork A term B depth (roots a)
  gramFork : ∀ a, RootFork A term B depth (roots a)
  foldFork : ∀ a, RootFork A term B depth (roots a)

variable (r : FoldedSplf60V2Receipt K m tag width B depth A term)

def FoldedSplf60V2Receipt.W : Rewinds K m := fun a => (r.rangeFork a).step.witness
def FoldedSplf60V2Receipt.G : Rewinds K m := fun a => (r.gramFork a).step.witness
def FoldedSplf60V2Receipt.Z : Rewinds K m := fun a => (r.foldFork a).step.witness

/-- Center the independently cleared Gram responses before reading any
table coordinates. The range fork need not use the same responses. -/
def FoldedSplf60V2Receipt.xExt : Rewinds K m :=
  fun a u i t => centeredF60 ((r.gramFork a).xExt u i t)

/-- Conditional special soundness. No digit-valid opening or equality of
the extracted views is supplied. The fork equations, top sign, common
pre-challenge data and exact unprojected checks are required. -/
theorem folded_receipt_tables_or_msis_collision {n b : Nat} {key : Key}
    {panels : List (Folded.Panel K)} {j : Folded.TensorBin1} {α : Fin K → Int}
    (sign : ∀ a, SignCheck (r.W a)) (common : r.layout.common r.G)
    (checks : Folded.BasisChecks panels j (r.layout.readout r.G))
    (v4 : Folded.FoldCheck r.layout.id key n b (r.layout.readout r.Z) α (r.layout.z (r.Z none))) :
    ((r.columns = 3 ∨ r.columns = 5) ∧ leafBudget B ≤ foldedTerminalSq tag ∧
     (∀ a, Opens A (r.roots a) (r.W a) ∧ Ranged (r.W a)) ∧
     r.xExt = r.W ∧
     (∀ a u i, (r.gramFork a).xExt u i = intToRq P60 64 (r.W a u i)) ∧
     Folded.TablesValid panels (r.layout.readout r.W).Z ∧
     ∀ i, i < n → r.layout.z (r.W none) i = Folded.mix (r.layout.readout r.W).Z α i) ∨
    Nonempty (Collision A tag width B term) ∨ Nonempty (WholeSystemMsisCollision r.layout.id key n) := by
  have hr (a) := (r.rangeFork a).extract
  have hg (a) := (r.gramFork a).extract
  have hf (a) := (r.foldFork a).extract
  rcases opened_root_sound r.layout (T := r.roots) (fun a => ⟨r.W a, hr a⟩) (rng := r.W) (gram := r.G)
      (fold := r.Z) (fun a => (hr a).1) (fun a => (hg a).1) (fun a => (hf a).1)
      sign common checks v4 with good | col
  · by_cases col : Nonempty (Collision A tag width B term)
    · exact .inr (.inl col)
    have same (a) : r.W a = (r.gramFork a).step.witness :=
      ((hg a).2.resolve_right col) _ (hr a).1
    refine .inl ⟨by rw [r.mode]; split <;> simp,
      (collision_budgets r.profile.1 r.profile.2 r.widthOk r.budget).1,
      good.1, funext fun a => (same a).symm, ?_, good.2.2⟩
    intro a u i
    rw [same]
    funext t
    exact (intToFq_centeredF60 ((r.gramFork a).xExt u i t)).symm
  · exact .inr col

/-! ### Folded LogUp leaf

These parameters describe the 512-ring column layout. The earlier
1152-ring stepped calculation remains specific to its original layout.
The probability here covers the fractional identity at a fixed leaf.
Sumcheck reductions, transcript sampling and the fold tie are separate
premises, as in the algebraic fork interface above. -/
namespace LogUp12

open Spliff.AdaptiveQrom.Splf60 (e4Coins e4Coins_spec)

def column : Nat := 512
def leafRank : Nat := 12
def riceK : Nat := 26
def leafWidth := column + 24 + 64 + 10
def leafData := leafWidth + leafRank
def encoded (tag : Nat) := leafData + bankWidth tag 0
def bound (tag : Nat) := LogUp.responseBound (encoded tag) (profileRank tag) riceK

/-- Multi-column LogUp uses the full bank. A single image can instead
use a shorter vector, so the encoded count is essential here. -/
theorem response_floor {bytes : ByteArray} {mode maxAbs maxNorm norm : Nat}
    {z : Array Int} (family : mode = 3 ∨ mode = 5)
    (ok : riceUnpackV2 bytes (encoded 2 * 64) (receiptRiceK 2 mode)
      maxAbs maxNorm = some (z, norm)) : 142560 ≤ bytes.size := by
  have lower := rice_min_bits ok
  have bits : encoded 2 * 64 * (receiptRiceK 2 mode + 1) = 1140480 := by
    rcases family with rfl | rfl <;> decide +kernel
  rw [bits] at lower
  omega

/-- Width includes the partials, blind bank, linear masks, low remainders
and terminal bank. The identity block is counted separately. -/
theorem profile (tag : Nat) (lo : 1 ≤ tag) (hi : tag ≤ 4) :
    leafRank = PCS_RANK_FAST ∧ leafWidth = 610 ∧ leafData = 622 ∧
    receiptRiceK tag 3 = riceK ∧ receiptRiceK tag 5 = riceK ∧
    profileRank tag = (if tag == 1 then 22 else if tag == 2 then 24 else 26) ∧
    encoded tag = (if tag == 1 then 658 else if tag == 2 then 660 else 700) ∧
    bound tag = 2 * (encoded tag + profileRank tag) * 64 * 2^(2 * 26) := by
  have casesTag : tag = 1 ∨ tag = 2 ∨ tag = 3 ∨ tag = 4 := by omega
  rcases casesTag with rfl | rfl | rfl | rfl <;> decide +kernel

def bins (narrow : Bool) := 4096 + 2 * LogUp.highBound narrow
def domain (logical : Nat) (narrow : Bool) :=
  (2 * logical * 64 + bins narrow).nextPowerOfTwo
def pads (d : Nat) := 8 * d + 3 * d * (d - 1) / 2
def rings (logical : Nat) (narrow : Bool) :=
  2 * logical + (2 * bins narrow + 63) / 64 + (pads (domain logical narrow).log2 + 2) / 3
def columns (logical : Nat) (narrow : Bool) := (rings logical narrow + column - 1) / column

theorem layout (logical : Nat) (narrow : Bool) (fits : 8 * logical ≤ 24576) :
    (2 * bins narrow + 63) / 64 = 129 ∧
    2 * logical * 64 + bins narrow ≤ domain logical narrow ∧
    domain logical narrow ≤ 2^19 ∧ (domain logical narrow).log2 ≤ 19 ∧
    pads (domain logical narrow).log2 ≤ 665 ∧
    rings logical narrow ≤ 6495 ∧ columns logical narrow ≤ 13 := by
  have hb : bins narrow = 4104 ∨ bins narrow = 4112 := by cases narrow <;> decide
  have low := Nat.le_nextPowerOfTwo (2 * logical * 64 + bins narrow)
  have high : domain logical narrow ≤ 2^19 :=
    Nat.nextPowerOfTwo_le (by omega) ⟨19, rfl⟩
  have pos : domain logical narrow ≠ 0 := by unfold domain; omega
  have hd : (domain logical narrow).log2 < 20 := (Nat.log2_lt pos).mpr (by omega)
  have hp : pads (domain logical narrow).log2 ≤ 665 := by
    have mul := Nat.mul_le_mul (Nat.mul_le_mul_left 3 (show (domain logical narrow).log2 ≤ 19 by omega))
      (show (domain logical narrow).log2 - 1 ≤ 18 by omega)
    unfold pads
    omega
  refine ⟨by omega, low, high, by omega, hp, ?_, ?_⟩
  · unfold rings; omega
  · unfold columns rings column; omega

theorem max_layout (narrow : Bool) :
    domain 3072 narrow = 2^19 ∧ (domain 3072 narrow).log2 = 19 ∧
    pads 19 = 665 ∧ (pads 19 + 2) / 3 = 222 ∧
    rings 3072 narrow = 6495 ∧ columns 3072 narrow = 13 := by
  cases narrow <;> decide +kernel

/-- The product experiment covers every pair, including draws rejected
by the verifier. Its denominator is the square of the field size. -/
theorem full_draws :
    (LogUp.draws e4Coins).length = (P60 ^ 4) ^ 2 ∧
    ∀ p : E4 × E4, p ∈ LogUp.draws e4Coins := by
  constructor
  · rw [LogUp.draws_length, e4Coins_spec.2, Nat.pow_two]
  have pair (x : Slot.E2) : x ∈ Spliff.AdaptiveQrom.Splf60.e2Coins := by
    unfold Spliff.AdaptiveQrom.Splf60.e2Coins
    exact List.mem_flatMap.mpr ⟨x.a, List.mem_finRange _,
      List.mem_map.mpr ⟨x.b, List.mem_finRange _, rfl⟩⟩
  have mem (x : E4) : x ∈ e4Coins := by
    unfold e4Coins
    exact List.mem_flatMap.mpr ⟨x.a, pair _, List.mem_map.mpr ⟨x.b, pair _, rfl⟩⟩
  intro p
  exact List.mem_flatMap.mpr ⟨p.1, mem _, List.mem_map.mpr ⟨p.2, mem _, rfl⟩⟩

/-- A single low digit lookup on the full extension field. -/
theorem low_soundness (w : List F) (short : w.length < P60)
    (m : Fin 4096 → F) (mask : E4 → E4)
    (bad : ¬ ∀ x ∈ w, -2048 ≤ centeredF60 x ∧ centeredF60 x ≤ 2047) :
    Frac.ofDiv (e4Coins.filter fun γ => LogUp.check 2048 w m (mask γ) γ).length
        e4Coins.length ≤ Frac.ofDiv (w.length + 4096) (P60 ^ 4) := by
  apply LogUp.sound_error (by decide) (by decide) w short m mask _ e4Coins
    e4Coins_spec.1 e4Coins_spec.2
  intro valid
  apply bad
  intro x hx
  have bounds := valid x hx
  unfold LogUp.InRange at bounds
  omega

abbrev Terminal (tag : Nat) := Fin (profileRank tag) → Fin (encoded tag) → R60

variable {keyT : Terminal tag} {n : Nat} {d : Stepped.Planes n}

/-- At most 3072 logical rings, including the linear mask rings. The
extra one in the numerator is for the high-plane batching challenge. -/
theorem lookup_error (l : LogUp.Tail keyT riceK column n) (fits : 8 * l.logical ≤ 24576) :
    Frac.ofDiv (l.exceptions e4Coins).length (LogUp.draws e4Coins).length ≤
      Frac.ofDiv (l.logical * 64 + 4096 + 1) (P60 ^ 4) ∧
    Frac.ofDiv (l.logical * 64 + 4096 + 1) (P60 ^ 4) < Frac.twoNeg 222 := by
  refine ⟨l.exceptions_error e4Coins e4Coins_spec.1 e4Coins_spec.2, ?_⟩
  rw [Frac.lt_def]
  simp only [Frac.ofDiv, Frac.twoNeg, dite_eq_left (show 0 < P60 ^ 4 by decide), Nat.one_mul]
  exact Nat.lt_of_le_of_lt (Nat.mul_le_mul_right _ (show l.logical * 64 + 4096 + 1 ≤ 200705 by
    omega)) (by decide +kernel)

abbrev Branch (A : Matrix) (keyT : Terminal tag) (depth : Nat) {n : Nat} (d : Stepped.Planes n) :=
  LogUp.Chain A keyT riceK column R_BLK_STEPPED depth n d

/-- Algebraic output of the masked fraction-tree reduction. The last
column is zero-extended after the pad bank. The tree itself is padded
with zero numerators to the next power of two. -/
structure LeafCheck (l : LogUp.Tail keyT riceK column n) (p : E4 × E4) : Prop where
  fits : 8 * l.logical ≤ 24576
  cols : l.cols = columns l.logical l.narrow
  padded : ∀ j, rings l.logical l.narrow * 64 ≤ j → j < l.cols * column * 64 → l.words j = 0
  outside : p.1 ≠ embedF4 p.1.a.a
  weight : p.2 ≠ 0
  root : ∃ num den mask : E4,
    LogUp.FractionTree p.1 (l.rows p.2
      (domain l.logical l.narrow - (2 * l.logical * 64 + bins l.narrow))) num den ∧
    num + mask = mask

theorem padded_length (l : LogUp.Tail keyT riceK column n) (fits : 8 * l.logical ≤ 24576)
    (α : E4) :
    (l.rows α (domain l.logical l.narrow - (2 * l.logical * 64 + bins l.narrow))).length =
      domain l.logical l.narrow := by
  rw [l.rows_length]
  exact Nat.add_sub_of_le (layout _ _ fits).2.1

def Checks (c : Branch A keyT depth d) : Prop := c.All LeafCheck

def Good (c : Branch A keyT depth d) : Prop :=
  c.All fun l p => p ∉ l.exceptions e4Coins

theorem chain_extract (c : Branch A keyT depth d) (checks : Checks c) (good : Good c) :
    Stepped.Valid d ∧ c.Extracted ∧
    c.All (fun l _ => Frac.ofDiv (l.exceptions e4Coins).length (LogUp.draws e4Coins).length ≤
      Frac.ofDiv (l.logical * 64 + 4096 + 1) (P60 ^ 4) ∧
      Frac.ofDiv (l.logical * 64 + 4096 + 1) (P60 ^ 4) < Frac.twoNeg 222) := by
  have ok : c.All fun l p => p ∈ LogUp.draws e4Coins ∧ l.accept p = true := by
    apply c.map_all (P := @LeafCheck tag keyT) checks
    intro j l p h
    obtain ⟨_, _, _, tree, root⟩ := h.root
    exact ⟨full_draws.2 p, l.accept_of_root h.outside h.weight tree root⟩
  obtain ⟨digits, opened⟩ := c.bottom_up e4Coins ok good
  refine ⟨digits, opened, ?_⟩
  apply c.map_all (P := @LeafCheck tag keyT) checks
  exact fun l _ h => lookup_error l h.fits

/-- The full-width root has two independently rewound descendants for
each block. The term key and data layout stay fixed on both sides. -/
structure Root (A : Matrix) (keyT : Terminal tag) (depth : Nat) (T : Roots m) where
  step : LayerFork .twoBit 12 m R_BLK_STEPPED A
  root : step.T = T
  left : ∀ j, Branch A keyT depth (step.wDigits1 j)
  right : ∀ j, Branch A keyT depth (step.wDigits2 j)
  checked : ∀ j, Checks (left j) ∧ Checks (right j)

def Root.GoodDraws (r : Root A keyT depth T₀) : Prop :=
  ∀ j, Good (r.left j) ∧ Good (r.right j)

theorem Root.extract (r : Root A keyT depth T₀) (good : r.GoodDraws) :
    Opens A T₀ r.step.witness ∧
    ((∀ v, Opens A T₀ v → v = r.step.witness) ∨
      Nonempty (Collision A tag (encoded tag) (bound tag) keyT)) :=
  extract_step depth r.step r.root
    (fun j => (chain_extract (r.left j) (r.checked j).1 (good j).1).1)
    (fun j => (chain_extract (r.right j) (r.checked j).2 (good j).2).1)

/-- Conditional folded soundness with the two-bit upper layers and
the interleaved LogUp tail on all three views. Each view uses the
same root for a given rewind. The range check on the initial sign
plane and the unprojected integer checks are separate premises. -/
theorem receipt_sound {n b : Nat} {key : Key} {panels : List (Folded.Panel K)}
    {j : Folded.TensorBin1} {α : Fin K → Int} (s : Segments K)
    {T : Option (Fin K) → Roots m}
    (rng gram fold : ∀ a, Root A keyT depth (T a))
    (good : ∀ a, (rng a).GoodDraws ∧ (gram a).GoodDraws ∧ (fold a).GoodDraws)
    (sign : ∀ a, SignCheck (rng a).step.witness)
    (common : s.common (fun a => (gram a).step.witness))
    (checks : Folded.BasisChecks panels j (s.readout fun a => (gram a).step.witness))
    (v4 : Folded.FoldCheck s.id key n b (s.readout fun a => (fold a).step.witness)
      α (s.z (fold none).step.witness)) :
    ((∀ a, Opens A (T a) (rng a).step.witness ∧ Ranged (rng a).step.witness) ∧
      s.common (fun a => (rng a).step.witness) ∧
      Folded.TablesValid panels (s.readout fun a => (rng a).step.witness).Z ∧
      ∀ i, i < n → s.z (rng none).step.witness i =
        Folded.mix (s.readout fun a => (rng a).step.witness).Z α i) ∨
    Nonempty (Collision A tag (encoded tag) (bound tag) keyT) ∨
    Nonempty (WholeSystemMsisCollision s.id key n) := by
  have hr (a) := (rng a).extract (good a).1
  exact opened_root_sound s (T := T) (fun a => ⟨_, hr a⟩)
    (rng := fun a => (rng a).step.witness) (gram := fun a => (gram a).step.witness)
    (fold := fun a => (fold a).step.witness) (fun a => (hr a).1)
    (fun a => ((gram a).extract (good a).2.1).1)
    (fun a => ((fold a).extract (good a).2.2).1) sign common checks v4

end LogUp12

end Radix

/-! ## An inhabited two-gate example

The two hints cover the AND truth table. The second constraint tests
that the virtual XOR is a bit. The Rust integration test uses the same
table, cycling these four columns sixteen times.
-/

namespace Honest
open Table Srel Direct Slot

def table : TableSpec where
  name := "truth-table"
  numWires := 5
  numHints := 2
  constraints := #[⟨#[(4,1)], .product 2 3⟩,
    ⟨#[(2,1),(3,1),(4,-2)], .affineBit⟩]
  forwardSchedule := #[.hint 2 0,.hint 3 1,.and 4 2 3]

def wires (x y : Bool) : Wires
  | 1 => 1
  | 2 => x.toNat
  | 3 => y.toNat
  | 4 => (x && y).toNat
  | _ => 0

def pub (_ : Nat) := false

def rows (x y : Bool) (i : Nat) : Values :=
  (rowsOf table pub (wires x y))[i]?.getD ⟨0,0,0⟩

private theorem layout (x y : Bool) : Layout table (wires x y) := by
  simp [Layout, table, TermsInBounds, decode]
  rintro a b (⟨rfl,rfl⟩ | ⟨rfl,rfl⟩ | ⟨rfl,rfl⟩) <;> decide +kernel

private theorem room (x y : Bool) : Headroom table (wires x y) := by
  constructor
  · intro i hi
    change i < 5 at hi
    have : i = 0 ∨ i = 1 ∨ i = 2 ∨ i = 3 ∨ i = 4 := by omega
    rcases this with rfl | rfl | rfl | rfl | rfl <;> cases x <;> cases y <;> decide +kernel
  · simp [table]
  · simp only [table, List.mem_cons, List.not_mem_nil, or_false]
    rintro g (rfl|rfl) <;> cases x <;> cases y <;> decide +kernel

private theorem cover (x y : Bool) :
    ∀ r ∈ rowsOf table pub (wires x y), ∃ i, i < 2^4 ∧ rows x y i = r := by
  intro r hr
  obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem hr
  have len : (rowsOf table pub (wires x y)).length = 7 := rfl
  exact ⟨i, by omega, by simp [rows,List.getElem?_eq_getElem hi]⟩

private theorem defects (x y : Bool) (i : Nat) : defect (rows x y i) = 0 := by
  by_cases h : i < 7
  · have : i = 0 ∨ i = 1 ∨ i = 2 ∨ i = 3 ∨ i = 4 ∨ i = 5 ∨ i = 6 := by omega
    rcases this with rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
      cases x <;> cases y <;> decide +kernel
  · have sz : (rowsOf table pub (wires x y)).length = 7 := rfl
    unfold rows
    rw [List.getElem?_eq_none (by omega)]
    change (0 : E) * 0 - 0 = 0
    grind only

theorem all_row_draws (x y : Bool) (γ : E) :
    Forks 4 (weighted (rows x y) γ) 0 0 := by
  have zero (i) : defect (weighted (rows x y) γ i) = 0 := by
    have h := defects x y i
    simp only [weighted,defect] at h ⊢
    grind only
  rw [forks_iff]
  have z (n : Nat) : total n (fun i => defect (weighted (rows x y) γ i)) = 0 := by
    induction n with
    | zero => rfl
    | succ n ih => rw [total,zero,ih,Semiring.add_zero]
  rw [z,Semiring.add_zero]

def draws := (List.range 17).map fun i => embed (i+1 : Nat)

theorem direct (x y : Bool) : Satisfies table pub (decode table (wires x y)) := by
  have nz : draws.all (fun x => decide (x ≠ 0)) = true := by decide +kernel
  exact table_sound 4 (rows x y) draws (by decide +kernel)
    (fun a ha => of_decide_eq_true (List.all_eq_true.mp nz a ha))
    (by decide +kernel) (fun x' _ => all_row_draws x y x')
    (layout x y) (room x y) (cover x y)

def panel : Folded.Panel 4 := ⟨table,0,(fun _ => pub),4,false,by decide⟩

def column (a : Fin 4) := wires (a.val.testBit 0) (a.val.testBit 1)

def openings (j : Folded.TensorBin1) (C : Fin 4 → Wires) : Folded.Openings 4 :=
  ⟨C, fun a r => ip (2^j.logM) (j.entry r) (column a),
    fun a b => listDot (Folded.V [panel] (column a)) (Folded.V [panel] (column b)), column⟩

private theorem local_eq (a : Fin 4) :
    Folded.localWires panel (column a) = column a := by
  funext i
  change column a (0+i) = column a i
  rw [Nat.zero_add]

theorem basis (j : Folded.TensorBin1) (C : Fin 4 → Wires) :
    Folded.BasisChecks [panel] j (openings j C) := by
  constructor
  · intro p hp a
    obtain rfl := List.mem_singleton.mp hp
    change Layout _ (Folded.localWires panel (column a))
    rw [local_eq]
    exact layout _ _
  · intros; rfl
  · intro a
    change listDot (Folded.V [panel] (column a)) (Folded.V [panel] (column a)) =
      (Folded.V [panel] (column a)).sum
    have : a = 0 ∨ a = 1 ∨ a = 2 ∨ a = 3 := by omega
    rcases this with rfl | rfl | rfl | rfl <;> decide +kernel
  · intros; rfl
  · intro p hp a
    obtain rfl := List.mem_singleton.mp hp
    dsimp only
    rw [ite_eq_left (show a.val < panel.active from a.isLt)]
    change Folded.Ports table pub (Folded.localWires panel (column a))
    rw [local_eq]
    refine ⟨rfl,rfl,?_,?_,?_⟩ <;> simp [table]

abbrev Entries := Nat → Nat → Fin 64 → F
def matrix (entries : Entries) := PM.RingKey.flat ⟨1,12,entries⟩
def images (entries : Entries) (a : Fin 4) := (matrix entries).apply 64 (column a)

/-- Commit the four columns with one common rank-12 key. An additional
opening can use any signed challenge within the protocol cap. -/
theorem response (j : Folded.TensorBin1) (e : Entries) (α : Fin 4 → Int)
    (cap : ∀ a, (α a).natAbs ≤ 127) :
    Folded.FoldCheck .pcsUniversal12 (matrix e) 64 508 (openings j (images e)) α
      (Folded.mix column α) := by
  have short : Spliff.Small 64 508 (Folded.mix column α) := by
    intro i _
    have bound (a : Fin 4) : (column a i * α a).natAbs ≤ 127 := by
      have bit : Bit (column a i) := by
        unfold column
        match i with
        | 0 | 1 | 2 | 3 | 4 | _+5 =>
          cases a.val.testBit 0 <;> cases a.val.testBit 1 <;> simp [wires,Bit]
      rcases bit with h | h <;> simp [h,cap a]
    have b0 := bound ⟨0,by decide⟩
    have b1 := bound ⟨1,by decide⟩
    have b2 := bound ⟨2,by decide⟩
    have b3 := bound ⟨3,by decide⟩
    simp only [Folded.mix,finSum]
    omega
  refine ⟨.inl rfl,rfl,rfl,by decide +kernel,by decide +kernel,?_,?_,short,short⟩
  · intro a r _
    simp only [Folded.CheckedRow, reduceCtorEq, ↓reduceIte]
    simp only [openings, images, Key.apply, show (matrix e).q = P60 from rfl, Int.emod_emod]
  · intro r _
    simp only [Folded.CheckedRow, reduceCtorEq, ↓reduceIte]
    rw [Folded.mix_ip]
    apply Folded.mix_mod
    intro a
    simp only [openings, images, Key.apply, show (matrix e).q = P60 from rfl, Int.emod_emod]

end Honest

/-- Non-vacuity of the direct projected rewind equations and folded
basis checks. This concerns the algebraic interfaces and makes no
existence claim about a particular hash output or serialized proof. -/
theorem whole_system_honest_prover_inhabited :
    Honest.table.constraints.size = 2 ∧
    (∀ x y γ, Direct.Forks 4 (Direct.weighted (Honest.rows x y) γ) 0 0) ∧
    (∀ x y, Table.Satisfies Honest.table Honest.pub
      (Table.decode Honest.table (Honest.wires x y))) ∧
    ∀ j e, Folded.BasisChecks [Honest.panel] j (Honest.openings j (Honest.images e)) ∧
      Folded.TablesValid [Honest.panel] Honest.column ∧
      ∀ α : Fin 4 → Int, (∀ a, (α a).natAbs ≤ 127) →
        Folded.FoldCheck .pcsUniversal12 (Honest.matrix e) 64 508
          (Honest.openings j (Honest.images e)) α (Folded.mix Honest.column α) :=
  ⟨rfl,Honest.all_row_draws,Honest.direct,fun j e =>
    let basis := Honest.basis j (Honest.images e)
    ⟨basis,(Folded.basis_extraction basis).1,Honest.response j e⟩⟩

/-! ## Direct receipt and common-opening consistency

An interactive rewind at a new row challenge can give a different short
opening. Compare each such opening with the one cleared from the byte
receipt. Only the common data prefix enters the table compiler.
-/

namespace Direct
open Srel Slot

def coeffRing (slots : Words) (r : Nat) : R60 :=
  fun k => Fin.ofNat P60 (atW (invTransform slots (64*r)) (64*r+k.val)).toNat

def width (linear : Array Words) := linear[0]!.size / 64

def coeffRows (linear : Array Words) (t : Fin 3) (i : Fin (width linear)) :=
  coeffRing linear[t.val]! i.val

def coeffTies (p : ParsedSplf60V2) (t : Fin 3) := coeffRing p.linearTieRings t.val

/-- Coefficient matrix [A | I] using the rank-specific prefix of
the 26-row slot key and the stride from the byte verifier. -/
def terminalMatrix (key : Words) (tag cols : Nat) : Key :=
  let stride := key.size / (26*64)
  let K : PM.RingKey := ⟨cols, profileRank tag, fun r i => coeffRing key (r*stride+i)⟩
  { K.flat with A := fun r i =>
      if i < cols*64 then K.flat.A r i else if i = cols*64+r then 1 else 0 }

structure Fork (linear : Array Words) (proof : ByteArray) where
  p : ParsedSplf60V2
  c : Array Int
  z : Array Int
  parsed : parseSplf60V2 proof = some p
  decoded : responseData p (width linear) = some (c,z)
  trace : ∀ t, Fin.ofNat P60 8 * coeffTies p t 0 = tieTrace p t
  challenge : PM.Poly
  alternate : Fin (width linear) → R60
  short : ∀ i, (challenge i).natAbs ≤ 31
  distinct : ∃ i, liftPoly c i % 4 ≠ challenge i % 4
  nonce : sameNonce (coeffRows linear) (coeffTies p) (liftPoly c) challenge
    (signedRings _ z) alternate

variable {linear : Array Words} {proof : ByteArray}

def Fork.opened (f : Fork linear proof) :=
  clear (liftPoly f.c) f.challenge (signedRings _ f.z) f.alternate

def Fork.vector (f : Fork linear proof) (err : Vec) : Vec := fun i =>
  if hi : i / 64 < width linear then
    centeredF60 (f.opened ⟨i / 64,hi⟩ ⟨i%64,by omega⟩)
  else err (i - width linear * 64)

def Fork.active (f : Fork linear proof) :=
  f.p.tables.map fun t => t.activeRows.toNat

/-- The standalone header parser and the direct body parser refer to the
same tables. This also ties the digests to the caller's statement and key. -/
theorem receipt_binding (f : Fork linear proof) (s : SrelBundle) (stmt : ByteArray)
    {required : Option String} (ok : checkStandaloneBinding s stmt proof required) :
    f.active.size = s.tables.size ∧ verifyStatementTrailer s f.active stmt ∧
    ByteArray.beq f.p.statementDigest (SinterVerifier.Blake3.hash stmt) ∧
    ∃ digest, vkDigest s = some digest ∧ ByteArray.beq f.p.vkDigest digest := by
  have step {α β : Type} {x : Option α} {k : α → Option β} {y : β} :
      (x >>= k) = some y ↔ ∃ a, x = some a ∧ k a = some y := by
    cases x <;> simp [bind, Option.bind]
  have parsed := f.parsed
  simp only [parseSplf60V2,step] at parsed
  obtain ⟨_,_,_,_,_,_,_,_,_,_,tables,ht,_,_,_,_,_,_,_,_,_,_,_,_,_,_,hp⟩ := parsed
  dsimp only [Pure.pure] at hp
  injection hp with hp
  unfold checkStandaloneBinding at ok
  split at ok
  · contradiction
  dsimp only at ok
  split at ok
  · contradiction
  rw [ht] at ok
  cases hd : vkDigest s <;> rw [hd] at ok <;>
    simp only [Bool.and_eq_true, Bool.false_eq_true, and_false] at ok
  obtain ⟨⟨⟨_,trailer⟩,stmtOk⟩,vkOk⟩ := ok
  have size := (Bool.and_eq_true_iff.mp trailer).1
  unfold Fork.active
  rw [← hp]
  exact ⟨of_decide_eq_true size,trailer,stmtOk,_,rfl,vkOk⟩

def wireOffset (s : SrelBundle) (active : Array Nat) (i : Nat) :=
  (List.range i).foldl (fun n j =>
    n + active.getD j 0 * (s.tables.getD j {name := ""}).numWires) 0

def rowWires (s : SrelBundle) (active : Array Nat) (x : Vec) (i : Fin s.tables.size)
    (r : Nat) : Vec :=
  fun k => x (wireOffset s active i.val + r*s.tables[i].numWires + k)

def rowPublic (s : SrelBundle) (active : Array Nat) (stmt : ByteArray)
    (i : Fin s.tables.size) (r : Nat) (k : Nat) :=
  readStmtBit stmt (tablePubBitOffset s active i.val + r*s.tables[i].publicTies + k)

def compiled (s : SrelBundle) (active : Array Nat) (stmt : ByteArray) (x : Vec) :=
  (List.finRange s.tables.size).flatMap fun i =>
    (List.range (active.getD i.val 0)).flatMap fun r =>
      rowsOf s.tables[i] (rowPublic s active stmt i r) (rowWires s active x i r)

def truncate (n : Nat) (x : Vec) : Vec := fun i => if i < n then x i else 0

/-- The final two vertices are (padA,0,0) and (0,padB,0). -/
def padded (l : List Values) (n : Nat) (a b : E) (i : Nat) : Values :=
  l[i]?.getD (if i+2 = 2^n then ⟨a,0,0⟩ else if i+1 = 2^n then ⟨0,b,0⟩ else ⟨0,0,0⟩)

def ValidTables (s : SrelBundle) (active : Array Nat) (stmt : ByteArray) (x : Vec) :=
  ∀ i : Fin s.tables.size, ∀ r, r < active.getD i.val 0 →
    Table.Satisfies s.tables[i] (rowPublic s active stmt i r)
      (Table.decode s.tables[i] (rowWires s active x i r))

/-- Conditional direct special soundness. The hypotheses separate the wire
check from the public-coin rewind, its short openings under the same root,
and the compiler's coverage and headroom requirements. The byte verifier
alone supplies neither the rewinds nor the shortness of a cleared response. -/
theorem receipt_tables_or_collision {key rhs : Words}
    (f : Fork linear proof) (ok : sinterVerifySplf60V2 key linear rhs proof == true)
    (s : SrelBundle) (stmt : ByteArray)
    {required : Option String} (binding : checkStandaloneBinding s stmt proof required)
    (err : Vec) (b : Nat) (S : List E) (nd : S.Nodup) (nz : ∀ x ∈ S, x ≠ 0)
    (padA padB : E)
    (view : E → Vec) :
    (let id := terminalKey f.p.profileTag
     let n := (width linear + profileRank f.p.profileTag)*64
     let M := terminalMatrix key f.p.profileTag (width linear)
     let x := f.vector err
     let rounds := f.p.sumcheckRounds.size - 1
     let vals := fun v => compiled s f.active stmt (truncate (width linear*64) v)
     2*b ≤ betaInfExtracted id ∧ n*(2*b)*(2*b) ≤ betaExtractedSq id ∧
     Spliff.Small n b x ∧
     (∀ γ ∈ S, Spliff.Small n b (view γ) ∧
       (∀ r, r < M.rows → M.apply n x r = M.apply n (view γ) r) ∧
       Forks rounds (weighted (padded (vals (view γ)) rounds padA padB) γ) 0 0) ∧
     (vals x).length + 2 ≤ 2^rounds ∧ 2^rounds < S.length ∧
     ∀ i : Fin s.tables.size, ∀ r, r < f.active.getD i.val 0 →
       let w := rowWires s f.active (truncate (width linear*64) x) i r
       Table.Layout s.tables[i] w ∧ Headroom s.tables[i] w) →
    let id := terminalKey f.p.profileTag
    let n := (width linear + profileRank f.p.profileTag)*64
    let M := terminalMatrix key f.p.profileTag (width linear)
    ((∀ t, Fin.ofNat P60 8 * dotR60 (coeffRows linear t) f.opened 0 =
        Fin.ofNat P60 8 * target rhs t) ∧
      f.active.size = s.tables.size ∧ verifyStatementTrailer s f.active stmt ∧
      ValidTables s f.active stmt (truncate (width linear*64) (f.vector err))) ∨
    Nonempty (WholeSystemMsisCollision id M n) := by
  intro conditions id n M
  obtain ⟨tables,framing,_⟩ := receipt_binding f s stmt binding
  obtain ⟨inf,sqB,hx,views,len,long,shape⟩ := conditions
  obtain ⟨p,_,_,parsed,_,lo,hi,_⟩ := receipt_sound ok
  rw [f.parsed] at parsed
  cases parsed
  have params := terminal_profile_parameters _ lo hi
  have hdim : M.rows = keyDim id := by
    change 64 * profileRank f.p.profileTag = keyRank (terminalKey f.p.profileTag) * _
    rw [params.1,Nat.mul_comm]
    unfold id terminalKey
    split
    · rfl
    · split <;> rfl
  by_cases col : Nonempty (WholeSystemMsisCollision id M n)
  · exact .inr col
  have ties := receipt_fork_ties ok f.parsed f.decoded (coeffRows linear) (coeffTies f.p)
    f.trace f.challenge f.alternate f.short f.distinct f.nonce
  refine .inl ⟨ties,tables,framing,?_⟩
  let x := truncate (width linear * 64) (f.vector err)
  let vals := compiled s f.active stmt x
  let rounds := f.p.sumcheckRounds.size - 1
  have all (γ) (hγ : γ ∈ S) : Forks rounds (weighted (padded vals rounds padA padB) γ) 0 0 := by
    obtain ⟨hy,eq,sc⟩ := views γ hγ
    have same := (opening_consistency (id := id) (key := M) (n := n)
      params.2.1.symm hdim inf sqB hx hy eq).resolve_right col
    have agree : truncate (width linear*64) (view γ) = x := by
      funext i
      unfold x truncate
      split
      · exact (same i (by unfold n; omega)).symm
      · rfl
    dsimp only at sc
    rw [agree] at sc
    exact sc
  intro i r hr
  obtain ⟨layout,room⟩ := shape i r hr
  apply table_sound rounds _ S nd nz long all layout room
  intro v hv
  have mem : v ∈ vals := List.mem_flatMap.mpr ⟨i,List.mem_finRange i,
    List.mem_flatMap.mpr ⟨r,List.mem_range.mpr hr,hv⟩⟩
  obtain ⟨k,hk,rfl⟩ := List.getElem_of_mem mem
  change vals.length + 2 ≤ 2^rounds at len
  exact ⟨k,by omega,by simp [padded,List.getElem?_eq_getElem hk]⟩

end Direct

end Spliff.WholeSystemSecurity

open PositiveConeGram.AxiomAudit in
#assert_std_axioms
  Spliff.WholeSystemSecurity.Radix.folded_response_floor
  Spliff.WholeSystemSecurity.Radix.LogUp12.profile
  Spliff.WholeSystemSecurity.Radix.LogUp12.layout
  Spliff.WholeSystemSecurity.Radix.LogUp12.max_layout
  Spliff.WholeSystemSecurity.Radix.LogUp12.full_draws
  Spliff.WholeSystemSecurity.Radix.LogUp12.padded_length
  Spliff.WholeSystemSecurity.Radix.LogUp12.low_soundness
  Spliff.WholeSystemSecurity.Radix.LogUp12.lookup_error
  Spliff.WholeSystemSecurity.Radix.LogUp12.chain_extract
  Spliff.WholeSystemSecurity.Radix.LogUp12.Root.extract
  Spliff.WholeSystemSecurity.Radix.LogUp12.receipt_sound
