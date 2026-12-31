import Spliff.Recursion.Projection
import PositiveConeGram.SchwartzZippel

namespace Spliff.Recursion.Direct
open Spliff.SinterVerifier Spliff.SinterVerifier.Splf60V2
set_option autoImplicit false
set_option maxRecDepth 4096
set_option maxHeartbeats 800000

/-- At a stage boundary the same physical word can be copied to several
consumers. A copy includes the full length, even for a partial last ring. -/
def Copies {α : Type} (a b : Array α) : Prop :=
  a.size = b.size ∧ ∀ i (ha : i < a.size) (hb : i < b.size), a[i] = b[i]

theorem copy_sound {α : Type} {a b : Array α} (h : Copies a b) : a = b :=
  Array.ext h.1 h.2

open Spliff.SingleRingZeroBridge Spliff.PaperProofs

/-- CRT evaluations in the physical order of the eight slots. -/
def TransformRows (input output : Words) : Prop :=
  input.size = 64 ∧ output.size = 64 ∧ ∃ f : Rq P60 64,
    (∀ i : Fin 64, (atW input i.val).toNat = (f i).val) ∧
    ∀ s r : Fin 8, (atW output (8*s.val+r.val)).toNat =
      (rqToSlots P60 8 ZETA16 f (Leaf.slotIndex s) r).val

private theorem butterfly_length (w : UInt64) (half n i : Nat) (a : Words) :
    (butterflies w half n i a).size = a.size := by
  induction n generalizing i a with
  | zero => rfl
  | succ n ih => simp only [butterflies, ih, Array.size_set!]

theorem transform_rows_sound {input output : Words} (h : TransformRows input output) :
    transform input 0 = output := by
  obtain ⟨len, size, f, enc, eval⟩ := h
  apply Array.ext
  · simp only [transform, butterfly_length, len, size]
  intro i hi hj
  let s : Fin 8 := ⟨i/8, by omega⟩
  let r : Fin 8 := ⟨i%8, by omega⟩
  have e := (Leaf.transform_spec input 0 f (by omega) (by simpa using enc) s r).trans
    (eval s r).symm
  have index : 8*s.val+r.val = i := by dsimp [s,r]; omega
  have read (a : Words) (h : i < a.size) : atW a i = a[i] := by
    simp only [atW, Array.get!Internal, Array.getD, dite_eq_left h]
    rfl
  rw [index, Nat.zero_add, read _ hi, read _ hj] at e
  exact UInt64.toNat_inj.mp e

def RingRows (zs : Array Int) : Nat → Nat → Words → Words → Prop
  | 0, _, acc, out => Copies acc out
  | n+1, off, acc, out =>
    let a := (Array.range 64).map fun j => intToField60 zs[off+j]!
    ∃ slots, TransformRows a slots ∧ RingRows zs n (off+64) (acc ++ slots) out

theorem ring_rows_sound {zs : Array Int} {n off : Nat} {acc out : Words}
    (h : RingRows zs n off acc out) : intsToSlotRingsAux zs n off acc = out := by
  induction n generalizing off acc with
  | zero => exact copy_sound h
  | succ n ih =>
    obtain ⟨slots, check, rest⟩ := h
    rw [intsToSlotRingsAux]
    dsimp only
    rw [transform_rows_sound check]
    exact ih rest

def popcount : Nat → Nat → Nat
  | 0, _ => 0
  | n+1, x => x%2 + popcount n (x/2)

/-- The high limb is the sum of 51 distinct bit weights. Its population
is 51 precisely at the all-ones word. The carry is the tenth low-sum bit. -/
def CanonicalRow (x : UInt64) : Prop :=
  ∃ hi lo count carry slack : Nat,
    x.toNat = hi * 512 + lo ∧ hi < 2^51 ∧ lo < 512 ∧
    count = popcount 51 hi ∧ carry = (lo+399)/512 ∧ count+carry+slack = 51

theorem canonical_sound {x : UInt64} (h : CanonicalRow x) : x < Spliff.SinterVerifier.p := by
  obtain ⟨hi, lo, count, carry, slack, hx, hh, hl, hc, he, hs⟩ := h
  apply UInt64.lt_iff_toNat_lt.mpr
  change x.toNat < 1152921504606846577
  by_cases full : hi = 2^51-1
  · rw [full] at hc
    have ones : popcount 51 (2^51-1) = 51 := by decide
    omega
  · omega

private theorem canonical_valid (a : Words) (n : Nat)
    (h : ∀ i, i < n → CanonicalRow (atW a i)) : valid a n = true := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [valid, ite_eq_left (canonical_sound (h n (by omega)))]
    exact ih fun i hi => h i (by omega)

def TieConstants (ties rhs : Words) : Prop :=
  rhs.size = 3 ∧ (∀ i, i < 3 → CanonicalRow (atW rhs i)) ∧
  ∀ j, j < 3 → tieSum8Aux ties (64*j) 8 0 = mul 8 (atW rhs j)

theorem tie_constants_sound {ties rhs : Words} (h : TieConstants ties rhs) :
    checkConstantsV2 ties rhs = true := by
  obtain ⟨sz, c, rows⟩ := h
  exact Bool.and_eq_true_iff.mpr ⟨Bool.and_eq_true_iff.mpr ⟨Bool.and_eq_true_iff.mpr
    ⟨Bool.and_eq_true_iff.mpr ⟨beq_iff_eq.mpr sz, canonical_valid rhs 3 c⟩,
      beq_iff_eq.mpr (rows 0 (by decide))⟩, beq_iff_eq.mpr (rows 1 (by decide))⟩,
      beq_iff_eq.mpr (rows 2 (by decide))⟩

def OperatorRows (c : Array Int) (cap : Nat) : Prop :=
  c.size = 64 ∧ ∃ margin : Nat,
    (margin : Int) + (c.toList.map fun x => (x.natAbs : Int)).sum = (cap : Int)*2^30 ∧
    ∀ i, i < 32 →
      let v := dftFreqAux c (2*i+1) 64 0 0
      ∃ slack : Nat, v.1*v.1 + v.2*v.2 + slack = (margin : Int)*margin

theorem operator_sound {c : Array Int} {cap : Nat} (h : OperatorRows c cap) :
    operatorBoundDirectV2 c cap = true := by
  obtain ⟨size, m, eq, rows⟩ := h
  have cut : ∀ n, n ≤ 32 → checkOpFreqs c ((m : Int)*m) n = true := by
    intro n
    induction n with
    | zero => intro; rfl
    | succ n ih =>
      intro hn
      obtain ⟨s, hs⟩ := rows n hn
      rw [checkOpFreqs]
      dsimp only
      rw [ite_eq_right (by omega)]
      exact ih (by omega)
  have e : (cap : Int)*2^30 - (c.toList.map fun x => (x.natAbs : Int)).sum = m := by omega
  simp only [operatorBoundDirectV2, size, bne_self_eq_false, Bool.false_eq_true, ↓reduceIte, e]
  exact (ite_eq_right (Int.not_lt.mpr (Int.natCast_nonneg m))).trans (cut 32 (by decide))

abbrev Oracle := TranscriptV2 → ByteArray → Words

def Matches (oracle : Oracle) : Prop :=
  ∀ tr label, oracle tr label = (tr.drawSlot8 label).1

/-- Each pair is absorbed before the challenge. The list of row-point
coordinates is also used by the sparse projector. -/
def Rounds (oracle : Oracle) (pairs : Array (Words × Words)) (final : Words) (out : TranscriptV2) :
    List Words → Nat → Words → TranscriptV2 → Prop
  | [], _, claim, tr => claim = final ∧ tr = out
  | x :: xs, i, claim, tr =>
    let (a,b) := pairs[i]!
    let t := (tr.absorbSlot8 a).absorbSlot8 b
    x = oracle t "quadratic".toUTF8 ∧ x.size = 8 ∧
    Rounds oracle pairs final out xs (i+1) (nextEval claim a b x) (t.drawSlot8 "quadratic".toUTF8).2

theorem rounds_sound {oracle : Oracle} (ro : Matches oracle)
    {pairs : Array (Words × Words)} {final : Words} {out : TranscriptV2}
    {xs : List Words} {i : Nat} {claim : Words} {tr : TranscriptV2}
    (h : Rounds oracle pairs final out xs i claim tr) :
    runSumcheckV2 pairs xs.length i claim tr = some (final, out) := by
  induction xs generalizing i claim tr with
  | nil => exact congrArg some (Prod.ext h.1 h.2)
  | cons x xs ih =>
    obtain ⟨eq, sz, tail⟩ := h
    rw [ro] at eq
    subst x
    rw [List.length_cons, runSumcheckV2]
    dsimp only
    split
    · exact ih tail
    · next bad => exact False.elim (bad (beq_iff_eq.mpr sz))

def Mixes (oracle : Oracle) (out : TranscriptV2) : List Words → TranscriptV2 → Prop
  | [], tr => tr = out
  | x :: xs, tr => x = oracle tr "project".toUTF8 ∧ x.size = 8 ∧
    Mixes oracle out xs (tr.drawSlot8 "project".toUTF8).2

theorem mixes_sound {oracle : Oracle} (ro : Matches oracle) {out tr : TranscriptV2}
    {xs : List Words} (h : Mixes oracle out xs tr) :
    drawProjectMixes tr xs.length = some out := by
  induction xs generalizing tr with
  | nil => exact congrArg some h
  | cons x xs ih =>
    obtain ⟨eq, sz, tail⟩ := h
    rw [ro] at eq
    subst x
    rw [List.length_cons, drawProjectMixes]
    dsimp only
    split
    · exact ih tail
    · next bad => exact False.elim (bad (beq_iff_eq.mpr sz))

def replayRounds (pairs : Array (Words × Words)) :
    Nat → Nat → Words → TranscriptV2 → List Words × Words × TranscriptV2
  | 0, _, claim, tr => ([], claim, tr)
  | n+1, i, claim, tr =>
    let (a,b) := pairs[i]!
    let (x,t) := ((tr.absorbSlot8 a).absorbSlot8 b).drawSlot8 "quadratic".toUTF8
    let rest := replayRounds pairs n (i+1) (nextEval claim a b x) t
    (x::rest.1, rest.2)

theorem replay_rounds {oracle : Oracle} (ro : Matches oracle)
    {pairs : Array (Words × Words)} {final : Words} {out : TranscriptV2}
    {xs : List Words} {i : Nat} {claim : Words} {tr : TranscriptV2}
    (h : Rounds oracle pairs final out xs i claim tr) :
    replayRounds pairs xs.length i claim tr = (xs, final, out) := by
  induction xs generalizing i claim tr with
  | nil => exact Prod.ext rfl (Prod.ext h.1 h.2)
  | cons x xs ih =>
    obtain ⟨eq, _, tail⟩ := h
    rw [ro] at eq
    subst x
    rw [List.length_cons, replayRounds]
    dsimp only
    have first := congrArg Prod.fst (ih tail)
    have second := congrArg Prod.snd (ih tail)
    exact Prod.ext (congrArg (List.cons _) first) second

def replayMixes : Nat → TranscriptV2 → List Words
  | 0, _ => []
  | n+1, tr =>
    let (x,t) := tr.drawSlot8 "project".toUTF8
    x :: replayMixes n t

theorem replay_mixes {oracle : Oracle} (ro : Matches oracle) {out tr : TranscriptV2}
    {xs : List Words} (h : Mixes oracle out xs tr) : replayMixes xs.length tr = xs := by
  induction xs generalizing tr with
  | nil => rfl
  | cons x xs ih =>
    obtain ⟨eq, _, tail⟩ := h
    rw [ro] at eq
    rw [List.length_cons, replayMixes]
    dsimp only
    rw [ih tail, eq]

/-- The signed quotient and the radix-23 carry rows of a residue check.
D is the vector of digit sums, including the quotient terms. -/
def ResidueRows (x : Int) : Prop :=
  ∃ (m : Nat) (D carry : Nat → Int) (q : Int),
    x - 1152921504606846577 * q =
      PositiveConeGram.SchwartzZippel.sumR m (fun i => (2 : Int) ^ (23*i) * D i) ∧
    carry 0 = 0 ∧ carry m = 0 ∧
    ∀ i, i < m → D i + carry i - 2^23 * carry (i+1) = 0

/-- At each coefficient, A z - c T and the value supplied to the hint
decoder must give the same rounded image with the same signed error.
The two quotients need not be supplied by the same physical row. -/
def MatrixRows (computed base high : Words) (err : Array Int) (drop : Nat) : Prop :=
  computed.size = base.size ∧ err.size = base.size ∧ high.size = base.size ∧
  ∀ i, i < base.size →
    let rounded := ((atW high i).toNat : Int) * 2^drop
    let x := (atW computed i).toNat
    let y := (atW base i).toNat
    x < 1152921504606846577 ∧ CanonicalRow (atW base i) ∧
    ResidueRows ((x : Int) + err[i]! - rounded) ∧
    ((y : Int) + err[i]! - rounded) % 1152921504606846577 = 0

theorem matrix_sound {computed base high : Words} {err : Array Int} {drop : Nat}
    (reduce : ∀ x, ResidueRows x → x % 1152921504606846577 = 0)
    (h : MatrixRows computed base high err drop) : computed = base := by
  apply Array.ext h.1
  intro i hi hj
  obtain ⟨hx, hy, a, b⟩ := h.2.2.2 i hj
  have congr := reduce _ a
  have bound := UInt64.lt_iff_toNat_lt.mp (canonical_sound hy)
  change (atW base i).toNat < 1152921504606846577 at bound
  have e : (atW computed i).toNat = (atW base i).toNat := by omega
  have read (a : Words) (h : i < a.size) : atW a i = a[i] := by
    simp only [atW, Array.get!Internal, Array.getD, dite_eq_left h]
    rfl
  rw [read _ hi, read _ hj] at e
  exact UInt64.toNat_inj.mp e

def squares (v : Array Int) : Nat → Nat
  | 0 => 0
  | i+1 => squares v i + v[i]!.natAbs * v[i]!.natAbs

/-- The same signed errors are used in the terminal equation, the norm
and reconstruction from the compressed carry hint. -/
def Residuals (base high : Words) (err : Array Int) (drop n : Nat) : Prop :=
  err.size = n ∧ ∀ i, i < n →
    err[i]! = centered60 (sub (canon (atW high i <<< drop.toUInt64)) (atW base i))

theorem residual_norm {base high : Words} {err : Array Int} {drop n : Nat}
    (h : Residuals base high err drop n) : hintEnergy base high drop n = squares err n := by
  have aux : ∀ k, k ≤ n → hintEnergy base high drop k = squares err k := by
    intro k
    induction k with
    | zero => intro; rfl
    | succ k ih =>
      intro hk
      rw [hintEnergy, squares, ih (by omega), h.2 k hk]
  exact aux n (Nat.le_refl _)

end Spliff.Recursion.Direct
