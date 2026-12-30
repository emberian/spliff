import Spliff.SingleRingZeroBridge
import Spliff.ZeroKnowledge

/-! Integer rows, off-diagonal Gram calculus, 3-ring projection soundness,
    Hotwire cycle coverage, and composed SPLF60 v0.3 protocol soundness.
    Coordinates follow `Spliff.mle` (least significant bit first). -/
namespace Spliff.UnifiedProtocol
open Spliff.SingleRingZeroBridge Lean.Grind PositiveConeGram.Gates
open PositiveConeGram.SchwartzZippel
set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 800000

/-- The four centered digit planes used for X_YGZ reconstruct the exact
integer Gram entry after restoring the common offset. -/
theorem gram_four_digits (g : Int) (hg : 0 ≤ g ∧ g < 2^60) :
    let d0 := g % 32768 - 16384
    let d1 := (g / 32768) % 32768 - 16384
    let d2 := (g / 1073741824) % 32768 - 16384
    let d3 := (g / 35184372088832) % 32768 - 16384
    g = d0 + 32768*d1 + 1073741824*d2 + 35184372088832*d3 +
      16384*(1 + 32768 + 1073741824 + 35184372088832) := by
  dsimp only
  omega

private theorem supportSize {α : Type} (e : α → Int)
    (bit : ∀ i, e i = 0 ∨ e i = 1) (l : List α) :
    (l.map e).sum = ((l.filter fun i => e i == 1).length : Int) := by
  induction l with
  | nil => rfl
  | cons i l ih =>
    rcases bit i with h | h <;> simp [h, ih, Int.add_comm]

/-- Strict one-hotness with uniqueness written out (no field reduction). -/
theorem z_onehot_linear_iff {N : Nat} (e : Fin N → Int)
    (bit : ∀ i, e i = 0 ∨ e i = 1) :
    ((List.finRange N).map e).sum = 1 ↔
      ∃ y, (e y = 1 ∧ ∀ i, i ≠ y → e i = 0) ∧
        ∀ z, (e z = 1 ∧ ∀ i, i ≠ z → e i = 0) → z = y := by
  let l := (List.finRange N).filter fun i => e i == 1
  have mem (i) : i ∈ l ↔ e i = 1 := by simp [l]
  rw [supportSize e bit]
  change (l.length : Int) = 1 ↔ _
  rw [show (l.length : Int) = 1 ↔ l.length = 1 by omega, List.length_eq_one_iff]
  constructor
  · rintro ⟨y, hy⟩
    have h (i) : e i = 1 ↔ i = y := by rw [← mem, hy]; simp
    exact ⟨y, ⟨(h y).mpr rfl, fun i hi => (bit i).resolve_right (mt (h i).mp hi)⟩,
      fun z hz => (h z).mp hz.1⟩
  · rintro ⟨y, ⟨hy, rest⟩, _⟩
    have nd : l.Nodup := List.Pairwise.filter _ (List.nodup_finRange _)
    have sub : l ⊆ [y] := by
      intro i hi
      have he := (mem i).mp hi
      by_cases eq : i = y
      · simp [eq]
      · have := rest i eq
        omega
    have len := nd.length_le_of_subset sub
    have pos := List.length_pos_of_mem ((mem y).mpr hy)
    simp only [List.length_cons, List.length_nil] at len
    obtain ⟨z, hz⟩ := List.length_eq_one_iff.mp (show l.length = 1 by omega)
    exact ⟨z, hz⟩

/-- Little-endian base-256 value of the first n bytes. -/
def packed (n : Nat) (x : Nat → Int) := total n fun i => (256 : Int)^i * x i

def Bytes (n : Nat) (x : Nat → Int) := ∀ i, i < n → 0 ≤ x i ∧ x i < 256

def CarryChain (n : Nat) (a b s c : Nat → Int) : Prop :=
  c 0 = 0 ∧ ∀ i, i < n → (c (i+1) = 0 ∨ c (i+1) = 1) ∧
    a i + b i + c i = s i + 256 * c (i+1)

private theorem packedBound (n : Nat) (x : Nat → Int) (h : Bytes n x) :
    0 ≤ packed n x ∧ packed n x < 256^n := by
  induction n with
  | zero => simp [packed, total]
  | succ n ih =>
    obtain ⟨lo,hi⟩ := ih fun i hi => h i (by omega)
    obtain ⟨l,u⟩ := h n (by omega)
    have pos : 0 < (256:Int)^n := Int.pow_pos (by decide)
    have p := Int.mul_nonneg (Int.le_of_lt pos) l
    have q := Int.mul_le_mul_of_nonneg_left (show x n ≤ 255 by omega) (Int.le_of_lt pos)
    change 0 ≤ packed n x + 256^n * x n ∧ packed n x + 256^n * x n < 256^(n+1)
    rw [Int.pow_succ]
    omega

private theorem telescope (n : Nat) (a b s c : Nat → Int) (h : CarryChain n a b s c) :
    packed n a + packed n b = packed n s + 256^n * c n := by
  induction n with
  | zero => simp [packed, total, h.1]
  | succ n ih =>
    have prev := ih ⟨h.1, fun i hi => h.2 i (by omega)⟩
    have step := (h.2 n (by omega)).2
    unfold packed at *
    rw [total, total, total, Int.pow_succ]
    have scaled := congrArg (fun z => (256:Int)^n * z) step
    grind only

private theorem carryExists (n : Nat) (a b s : Nat → Int)
    (ha : Bytes n a) (hb : Bytes n b) (hs : Bytes n s) (out : Int)
    (eq : packed n a + packed n b = packed n s + 256^n * out) :
    ∃ c, CarryChain n a b s c ∧ c n = out := by
  induction n generalizing out with
  | zero =>
    simp [packed, total] at eq
    exact ⟨fun _ => 0, ⟨rfl, by simp⟩, eq⟩
  | succ n ih =>
    have bit : out = 0 ∨ out = 1 := by
      have ua := packedBound (n+1) a ha
      have ub := packedBound (n+1) b hb
      have us := packedBound (n+1) s hs
      have pos : 0 < (256:Int)^(n+1) := Int.pow_pos (by decide)
      by_cases neg : out < 0
      · have := Int.mul_le_mul_of_nonneg_left (show out ≤ -1 by omega) (Int.le_of_lt pos)
        omega
      by_cases big : 2 ≤ out
      · have := Int.mul_le_mul_of_nonneg_left big (Int.le_of_lt pos)
        omega
      omega
    let prev := s n + 256 * out - a n - b n
    have pe : packed n a + packed n b = packed n s + 256^n * prev := by
      unfold packed at *
      rw [total, total, total, Int.pow_succ] at eq
      unfold prev
      grind only
    obtain ⟨c, hc, last⟩ := ih (fun i hi => ha i (by omega)) (fun i hi => hb i (by omega))
      (fun i hi => hs i (by omega)) prev pe
    refine ⟨fun i => if i ≤ n then c i else out, ⟨by simp [hc.1], ?_⟩, by simp [Nat.not_succ_le_self]⟩
    intro i hi
    by_cases h : i < n
    · simpa [show i ≤ n by omega, show i+1 ≤ n by omega] using hc.2 i h
    · have : i = n := by omega
      subst i
      simp only [Nat.le_refl, ite_true, Nat.not_succ_le_self, ite_false]
      exact ⟨bit, by unfold prev at last; omega⟩

/-- The final carry is fixed. Internal carries are witnesses, since changing
    an internal bit cannot affect the packed equation. -/
theorem virtual_byte_carry_add64_iff (a b s : Nat → Int)
    (ha : Bytes 8 a) (hb : Bytes 8 b) (hs : Bytes 8 s) (out : Int) :
    (∃ c, CarryChain 8 a b s c ∧ c 8 = out) ↔
    packed 8 a + packed 8 b = packed 8 s + 2^64 * out := by
  rw [show (2:Int)^64 = 256^8 by decide]
  constructor
  · rintro ⟨c,h,rfl⟩
    exact telescope 8 a b s c h
  · exact carryExists 8 a b s ha hb hs out

private theorem dotBound {n a z : Nat} (A Z : Fin n → Int)
    (ha : ∀ i, (A i).natAbs ≤ a) (hz : ∀ i, (Z i).natAbs ≤ z) :
    (finSum fun i => A i * Z i).natAbs ≤ n * (a*z) := by
  induction n with
  | zero => simp [finSum]
  | succ n ih =>
    rw [finSum, Nat.succ_mul]
    apply Nat.le_trans (Int.natAbs_add_le ..)
    apply Nat.add_le_add
    · exact ih (fun i => A i.castSucc) (fun i => Z i.castSucc)
        (fun i => ha _) (fun i => hz _)
    · rw [Int.natAbs_mul]
      exact Nat.mul_le_mul (ha _) (hz _)

private theorem liftSmall (a b : Int) (small : (a-b).natAbs < P60 / 2)
    (congr : a % (P60:Int) = b % (P60:Int)) : a = b := by
  have dv := Int.dvd_of_emod_eq_zero (Int.emod_eq_emod_iff_emod_sub_eq_zero.mp congr)
  exact Int.sub_eq_zero.mp (Int.eq_zero_of_dvd_of_natAbs_lt_natAbs dv (by unfold P60 at *; omega))

/-- Residue equality is expressed using Lean's Euclidean remainder. -/
theorem b4_to_pm60_nowrap_sound {M : Nat} (A Z : Fin M → Int) (C Q p : Int)
    (hp : p = 2013265921 ∨ p = 2130706433) (hm : M ≤ 65536)
    (hz : ∀ m, (Z m).natAbs ≤ 2048) (ha : ∀ m, (A m).natAbs < p)
    (hc : 0 ≤ C ∧ C < p) (hq : Q.natAbs ≤ 2^27) :
    let d := finSum fun m => A m * Z m
    (d - C - p * Q).natAbs < P60 / 2 ∧
    ((d - C) % (P60:Int) = (p * Q) % (P60:Int) →
      d - C = p * Q ∧ d % p = C % p) := by
  intro d
  have bound := dotBound (a := 2130706432) A Z (fun i => by have := ha i; omega) hz
  have mul : (p * Q).natAbs ≤ 2130706433 * 2^27 := by
    rw [Int.natAbs_mul]
    exact Nat.mul_le_mul (by omega) hq
  have small : (d - C - p * Q).natAbs < P60 / 2 := by
    have := Int.natAbs_sub_le d C
    have := Int.natAbs_sub_le (d-C) (p*Q)
    unfold d P60 at *
    omega
  refine ⟨small, fun congr => ?_⟩
  have e := liftSmall _ _ small congr
  exact ⟨e, Int.emod_eq_emod_iff_emod_sub_eq_zero.mpr
    (by rw [show d-C = p*Q by omega, Int.mul_emod_right])⟩

/-- Standalone coefficient check with a split key. Both key digits carry
    the negacyclic sign. The image is an unreduced inner product against
    Alpha. Its digits have radix 2048, the carry radix 4096 and the upper
    quotient radix 512. Each digit is bounded in magnitude by 16384.
    The two residuals lift separately, even when their weighted sum
    would be too large for the single-residue lemma. -/
theorem b4_split_to_pm60_nowrap_sound {M K : Nat}
    (L H Z : Fin M → Int) (C α : Fin K → Int) (q₀ q₁ t p : Int)
    (hp : p = 2013265921 ∨ p = 2130706433) (hm : M ≤ 1048576) (hk : K ≤ 1024)
    (hl : ∀ i, (L i).natAbs ≤ 32767) (hh : ∀ i, (H i).natAbs ≤ 65024)
    (hz : ∀ i, (Z i).natAbs ≤ 16384)
    (hc : ∀ i, (C i).natAbs ≤ 16384*(1+2048+2048^2)) (ha : ∀ i, (α i).natAbs ≤ 127)
    (h₀ : q₀.natAbs ≤ 16384) (h₁ : q₁.natAbs ≤ 16384*(1+512))
    (ht : t.natAbs ≤ 16384*(1+4096+4096^2)) :
    let l := finSum fun i => L i * Z i
    let h := finSum fun i => H i * Z i
    let c := finSum fun i => C i * α i
    let a := l - c - q₀
    let b := h + t - (p / 32768) * q₀
    (a - 32768*t).natAbs < P60 / 2 ∧ (b - p*q₁).natAbs < P60 / 2 ∧
    (a % (P60:Int) = (32768*t) % (P60:Int) →
     b % (P60:Int) = (p*q₁) % (P60:Int) →
     l + 32768*h - c = p * (q₀ + 32768*q₁) ∧
     (l + 32768*h) % p = c % p) := by
  intro l h c a b
  have dl := dotBound L Z hl hz
  have dh := dotBound H Z hh hz
  have dc := dotBound C α hc ha
  have low : (a - 32768*t).natAbs < P60 / 2 := by
    unfold a l c P60
    omega
  have high : (b - p*q₁).natAbs < P60 / 2 := by
    unfold b h P60
    rcases hp with rfl | rfl <;> omega
  refine ⟨low, high, fun x y => ?_⟩
  have le := liftSmall _ _ low x
  have he := liftSmall _ _ high y
  have eq : l + 32768*h - c = p * (q₀ + 32768*q₁) := by
    unfold a at le
    unfold b at he
    rcases hp with rfl | rfl <;> omega
  exact ⟨eq, Int.emod_eq_emod_iff_emod_sub_eq_zero.mpr (by rw [eq, Int.mul_emod_right])⟩

/-! ## v0.3 split, shared block and terminal -/

/-- In little-endian order only the most significant byte is signed. -/
structure Split4 where
  b0 : Int
  b1 : Int
  b2 : Int
  b3 : Int

def Split4.valid (d : Split4) :=
  0 ≤ d.b0 ∧ d.b0 ≤ 255 ∧ 0 ≤ d.b1 ∧ d.b1 ≤ 255 ∧ 0 ≤ d.b2 ∧ d.b2 ≤ 255 ∧
    -128 ≤ d.b3 ∧ d.b3 ≤ 127

def Split4.value (d : Split4) :=
  d.b0 + 256*d.b1 + 256^2*d.b2 + 256^3*d.b3

def split4 (v : Int) : Split4 :=
  ⟨v%256, v/256%256, v/65536%256, v/16777216⟩

/-- Euclidean division also handles the most negative i32 without taking its
    signed absolute value. Uniqueness is among all tuples in the byte box. -/
theorem i32_split4_bijection (v : Int) (lo : -(2^31) ≤ v) (hi : v < 2^31) :
    let b := split4 v
    b.valid ∧ b.value = v ∧
    (∀ x ∈ [b.b0,b.b1,b.b2,b.b3], x.natAbs ≤ 255) ∧
    ∀ d : Split4, d.valid → d.value = v → d = b := by
  have box : (split4 v).valid := by unfold Split4.valid split4; dsimp; omega
  have eq : (split4 v).value = v := by unfold Split4.value split4; dsimp; omega
  refine ⟨box,eq,?_,?_⟩
  · intro x hx
    unfold Split4.valid at box
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hx
    omega
  · rintro ⟨a,b,c,d⟩ h e
    simp only [Split4.valid, Split4.value] at h e
    unfold split4
    congr 1 <;> omega

private theorem weightedBound {L : Nat} (γ x : Fin L → Int)
    (hx : ∀ l, (x l).natAbs ≤ 255) :
    ((finSum fun l => γ l * x l).natAbs : Int) ≤
      255 * finSum (fun l => ((γ l).natAbs : Int)) := by
  induction L with
  | zero => simp [finSum]
  | succ L ih =>
    rw [finSum, finSum]
    have prev := ih (fun i => γ i.castSucc) (fun i => x i.castSucc) (fun i => hx _)
    have h := Int.natAbs_add_le
      (finSum fun i : Fin L => γ i.castSucc * x i.castSucc) (γ (Fin.last L) * x (Fin.last L))
    rw [Int.natAbs_mul] at h
    have := Nat.mul_le_mul_left (γ (Fin.last L)).natAbs (hx (Fin.last L))
    simp only [Fin.castSucc, Fin.castAdd, Fin.castLE, Fin.last] at *
    omega

private theorem dotLinear {M : Nat} (A x y : Fin M → Int) (k : Int) :
    finSum (fun m => A m * (x m + k * y m)) =
      finSum (fun m => A m * x m) + k * finSum (fun m => A m * y m) := by
  induction M with
  | zero => simp [finSum]
  | succ m ih =>
    simp only [finSum]
    have h := ih (fun i => A i.castSucc) (fun i => x i.castSucc) (fun i => y i.castSucc)
    simp only [Fin.castSucc, Fin.castAdd, Fin.castLE] at h
    rw [h]
    grind only

def prefold {L M : Nat} (γ : Fin L → Int) (Z : Fin L → Fin M → Int) (m : Fin M) :=
  finSum fun l => γ l * Z l m

private theorem foldedResidue {L M : Nat} (A : Fin M → Int) (p : Int)
    (γ : Fin L → Int) (Z : Fin L → Fin M → Int) (C : Fin L → Int)
    (hc : ∀ l, (finSum fun m => A m * Z l m) % p = C l % p) :
    (finSum fun m => A m * prefold γ Z m) % p = (finSum fun l => γ l * C l) % p := by
  induction L with
  | zero =>
    suffices (finSum fun _ : Fin M => (0:Int)) = 0 by simp [prefold, finSum, this]
    clear A Z hc
    induction M <;> simp [finSum, *]
  | succ n ih =>
    let g := fun i : Fin n => γ i.castSucc
    let z := fun i : Fin n => Z i.castSucc
    let c := fun i : Fin n => C i.castSucc
    have h := ih g z c (fun i => hc _)
    let j := Fin.last n
    change (finSum fun m => A m * (prefold g z m + γ j * Z j m)) % p =
      ((finSum fun i => g i * c i) + γ j * C j) % p
    rw [dotLinear A (prefold g z) (Z j), Int.add_emod, h, Int.mul_emod, hc j,
      ← Int.mul_emod, ← Int.add_emod]

/-- The quotient belongs to the wide split path. The direct 23-bit check
    alone need not accept a full 65536-entry column. -/
private theorem quotientBound {M : Nat} (A Z : Fin M → Int) (C p : Int)
    (hp : p = 2013265921 ∨ p = 2130706433) (hm : M ≤ 65536)
    (hz : ∀ m, (Z m).natAbs ≤ 2040) (ha : ∀ m, (A m).natAbs < p)
    (hc : 0 ≤ C ∧ C < p) :
    (((finSum fun m => A m * Z m) - C) / p).natAbs ≤ 2^27 := by
  suffices aux : (finSum fun m => A m * Z m).natAbs ≤ M * ((p.toNat-1)*2040) by
    rcases hp with rfl | rfl <;> simp at aux <;> omega
  induction M with
  | zero => simp [finSum]
  | succ n ih =>
    rw [finSum, Nat.succ_mul]
    apply Nat.le_trans (Int.natAbs_add_le ..)
    refine Nat.add_le_add (ih (fun i => A i.castSucc) (fun i => Z i.castSucc)
      (by omega) (fun i => hz _) (fun i => ha _)) ?_
    rw [Int.natAbs_mul]
    exact Nat.mul_le_mul (by have := ha ⟨n, Nat.lt_succ_self n⟩; omega) (hz _)

/-- One shared key, with a prime per image coordinate. Negacyclic rows may
    negate canonical coefficients. The quotient vector exists, and any
    bounded vector passing the PM60 test agrees with it coordinatewise. -/
theorem shared_b4_cross_table_prefold_sound {L M : Nat} (hm : M ≤ 65536)
    (p : Fin 4096 → Int) (hp : ∀ j, p j = 2013265921 ∨ p j = 2130706433)
    (A : Fin 4096 → Fin M → Int) (ha : ∀ j m, (A j m).natAbs < p j)
    (Z : Fin L → Fin M → Int) (hz : ∀ l m, (Z l m).natAbs ≤ 255)
    (C : Fin L → Fin 4096 → Int)
    (hc : ∀ l j, (finSum fun m => A j m * Z l m) % p j = C l j % p j)
    (γ : Fin L → Int) (hg : finSum (fun l => ((γ l).natAbs : Int)) ≤ 8) :
    let z := prefold γ Z
    let c := fun j => (finSum fun l => γ l * C l j) % p j
    let d := fun j => finSum fun m => A j m * z m
    (∀ m, (z m).natAbs ≤ 2040) ∧
    ∃ Q : Fin 4096 → Int, ∀ j,
      (d j).natAbs < 2^58 ∧ (d j - c j).natAbs < P60 / 2 ∧
      (Q j).natAbs ≤ 2^27 ∧ d j - c j = p j * Q j ∧ d j % p j = c j ∧
      ∀ q : Int, q.natAbs ≤ 2^27 →
        (d j - c j - p j * q).natAbs < P60 / 2 ∧
        ((d j - c j) % (P60:Int) = (p j * q) % (P60:Int) → q = Q j) := by
  intro z c d
  have short (m) : (z m).natAbs ≤ 2040 := by
    have := weightedBound γ (fun l => Z l m) (fun l => hz l m)
    unfold z prefold
    omega
  refine ⟨short,fun j => (d j - c j) / p j,?_⟩
  intro j
  have pos : 0 < p j := by have := hp j; omega
  have range : 0 ≤ c j ∧ c j < p j :=
    ⟨Int.emod_nonneg _ (by omega),Int.emod_lt_of_pos _ pos⟩
  have residue : d j % p j = c j :=
    foldedResidue (A j) (p j) γ Z (fun l => C l j) (fun l => hc l j)
  have dv : p j ∣ d j - c j := by
    exact Int.dvd_of_emod_eq_zero (Int.emod_eq_emod_iff_emod_sub_eq_zero.mp
      (residue.trans (Int.emod_eq_of_lt range.1 range.2).symm))
  have exactQ := Int.mul_ediv_cancel' dv
  have physical (m) : (z m).natAbs ≤ 2048 := Nat.le_trans (short m) (by decide)
  have bound : (d j).natAbs < 2^58 := by
    have hd := dotBound (a := 2130706432) (A j) z (fun m => by have := ha j m; have := hp j; omega) physical
    unfold d
    omega
  have diff : (d j - c j).natAbs < P60 / 2 := by
    have := Int.natAbs_sub_le (d j) (c j)
    have := hp j
    unfold P60
    omega
  refine ⟨bound,diff,quotientBound (A j) z (c j) (p j) (hp j) hm short (ha j) range,
    exactQ.symm,residue,?_⟩
  intro q hq
  obtain ⟨small,lift⟩ := b4_to_pm60_nowrap_sound (A j) z (c j) q (p j) (hp j) hm
    physical (ha j) range hq
  refine ⟨small,fun eq => ?_⟩
  exact Int.eq_of_mul_eq_mul_left (by omega : p j ≠ 0) ((lift eq).1.symm.trans exactQ.symm)

open Spliff.PaperProofs
attribute [local instance] Semiring.natCast Ring.intCast

structure Quinary where
  coeff : PM.Poly
  short : PM.short coeff
  nonzero : ∃ i, coeff i ≠ 0

def signedChallenge (b : Bool) (c : Quinary) : PM.Poly :=
  fun i => (-1 : Int)^b.toNat * c.coeff i

private theorem signedShort (b : Bool) (c : Quinary) : PM.short (signedChallenge b c) := by
  intro i
  cases b <;> simpa [signedChallenge] using c.short i

abbrev R60 := Rq P60 64

def response (y x : R60) (b : Bool) (c : Quinary) : R60 :=
  fun j => y j + mulRq P60 64 (intToRq P60 64 (signedChallenge b c)) x j

private theorem mulDiff (a b : PM.Poly) (x : R60) (j : Fin 64) :
    mulRq P60 64 (intToRq P60 64 (fun i => a i - b i)) x j =
      mulRq P60 64 (intToRq P60 64 a) x j - mulRq P60 64 (intToRq P60 64 b) x j := by
  have add (i : Fin 64) : intToRq P60 64 (fun k => a k-b k) i + intToRq P60 64 b i =
      intToRq P60 64 a i := by
    apply Fin.ext
    let residue := fun x : Int => (x % (P60:Int) + P60).toNat % P60
    change (residue (a i-b i) + residue (b i)) % P60 = residue (a i)
    unfold residue P60
    omega
  suffices h : mulRq P60 64 (intToRq P60 64 (fun i => a i-b i)) x j +
      mulRq P60 64 (intToRq P60 64 b) x j = mulRq P60 64 (intToRq P60 64 a) x j by
    grind only
  unfold mulRq
  rw [← sumFq_add]
  apply congrArg (sumFq P60 64)
  funext i
  dsimp only
  rw [← add]
  split <;> grind only

/-- Opposite signs on opposite polynomials can collide. Distinct effective
    challenges imply distinct pairs and are the condition needed here. -/
theorem bliss_bimodal_unit_diff_sound (y x : R60) (b₁ b₂ : Bool) (c₁ c₂ : Quinary)
    (ne : signedChallenge b₁ c₁ ≠ signedChallenge b₂ c₂) :
    let a := signedChallenge b₁ c₁
    let b := signedChallenge b₂ c₂
    let δ := fun i => a i - b i
    let f := intToRq P60 64 δ
    let u := invRq P60 3 ZETA16 f
    (b₁,c₁) ≠ (b₂,c₂) ∧ (∃ i, δ i ≠ 0) ∧ (∀ i, (δ i).natAbs ≤ 4) ∧
    (∀ j, response y x b₁ c₁ j - response y x b₂ c₂ j = mulRq P60 64 f x j) ∧
    mulRq P60 64 f u = oneRq P60 64 ∧ mulRq P60 64 u f = oneRq P60 64 := by
  intro a b δ f u
  have ha := signedShort b₁ c₁
  have hb := signedShort b₂ c₂
  refine ⟨fun eq => ne (congrArg (fun z => signedChallenge z.1 z.2) eq),?_,?_,?_,
    PM.challenge_units a b ha hb ne⟩
  · apply Classical.byContradiction
    intro h
    exact ne (funext fun i => Int.sub_eq_zero.mp (Classical.byContradiction fun e => h ⟨i,e⟩))
  · exact fun i => Nat.le_trans (Int.natAbs_sub_le ..) (Nat.add_le_add (ha i) (hb i))
  · intro j
    rw [show mulRq P60 64 f x j = _ from mulDiff a b x j]
    unfold response a b
    grind only

private theorem gather {N : Nat} (A e : Fin N → Int) (y : Fin N)
    (h : e y = 1 ∧ ∀ i, i ≠ y → e i = 0) :
    ((List.finRange N).map (fun i => A i * e i)).sum = A y := by
  suffices aux : ∀ l : List (Fin N), l.Nodup →
      (l.map (fun i => A i * e i)).sum = if y ∈ l then A y else 0 by
    simpa using aux _ (List.nodup_finRange N)
  intro l
  induction l with
  | nil => simp
  | cons i l ih =>
    intro nd
    obtain ⟨hn,hl⟩ := List.nodup_cons.mp nd
    by_cases eq : i = y
    · subst i; simp [ih hl, hn, h.1]
    · simp [ih hl, h.2 _ eq, Ne.symm eq]

theorem onehot_column_gather_eq {w : Nat} (A : Nat → Int) (base : Nat)
    (e : Fin (2^w) → Int) (y : Fin (2^w))
    (ind : ∀ v, e v = if v = y then 1 else 0) :
    ((List.finRange (2^w)).map (fun v => A (base + v.val) * e v)).sum = A (base + y.val) :=
  gather (fun v => A (base + v.val)) e y
    ⟨by simp [ind], fun i hi => by simp [ind,hi]⟩

/-- Coefficientwise integer action on the negacyclic ring. -/
def select {N : Nat} (e : Fin N → Int) (C : Fin N → R60) : R60 :=
  fun j => Int.cast ((List.finRange N).map (fun i => ((C i j).val : Int) * e i)).sum

/-- Unique routing for arbitrary expert counts. In the uniform-pad hybrid
    every masked ring element has precisely one preimage for each router.
    This concerns only the masked value, not leakage from access patterns. -/
theorem private_router_moe_shout_sound {N : Nat} (e : Fin N → Int)
    (bit : ∀ i, e i = 0 ∨ e i = 1) (one : ((List.finRange N).map e).sum = 1)
    (C : Fin N → R60) :
    (∃ y, e y = 1 ∧ (∀ i, e i = 1 → i = y) ∧ select e C = C y) ∧
    PositiveConeGram.Gadgets.OnePreimage (fun u : R60 => fun j => select e C j + u j) := by
  obtain ⟨y,hy,_⟩ := (z_onehot_linear_iff e bit).mp one
  refine ⟨⟨y,hy.1,?_,?_⟩,?_⟩
  · intro i hi
    exact Classical.byContradiction fun ne => by have := hy.2 i ne; omega
  · funext j
    unfold select
    rw [gather (fun i => ((C i j).val : Int)) e y hy]
    change (Nat.cast ((C y j).val) : F) = C y j
    apply Fin.ext
    exact Nat.mod_eq_of_lt (C y j).isLt
  · intro t
    refine ⟨fun j => t j - select e C j,?_,?_⟩
    · funext j; grind only
    · intro z hz
      funext j
      have := congrFun hz j
      grind only

/-- Distinct mod-four labels exclude equal lifts. No distributional
    hypothesis about the bounded lifts is needed for invertibility. -/
theorem mod4_lift_unit_diff (a b : PM.Poly) (ha : ∀ i, (a i).natAbs ≤ 31)
    (hb : ∀ i, (b i).natAbs ≤ 31) (ne : ∃ i, a i % 4 ≠ b i % 4) :
    let δ := fun i => a i - b i
    let f := intToRq P60 64 δ
    let u := invRq P60 3 ZETA16 f
    (∀ i, (δ i).natAbs ≤ 62) ∧
    mulRq P60 64 f u = oneRq P60 64 ∧ mulRq P60 64 u f = oneRq P60 64 := by
  intro δ f u
  obtain ⟨i,hi⟩ := ne
  have nz : δ i ≠ 0 := fun h => hi (congrArg (· % 4) (Int.sub_eq_zero.mp h))
  have bd (j) : (δ j).natAbs ≤ 62 :=
    Nat.le_trans (Int.natAbs_sub_le ..) (Nat.add_le_add (ha j) (hb j))
  exact ⟨bd,(p60_lyubashevsky_seiler 3 δ ⟨i,nz⟩ (fun j => Nat.le_trans (bd j) (by decide))).2⟩

theorem shout_one_chunk_linear {N : Nat} (T e : Fin N → Int)
    (bit : ∀ i, e i = 0 ∨ e i = 1) (one : ((List.finRange N).map e).sum = 1) :
    ∃ y, e y = 1 ∧ ((List.finRange N).map (fun i => T i * e i)).sum = T y := by
  obtain ⟨y,h,_⟩ := (z_onehot_linear_iff e bit).mp one
  exact ⟨y,h.1,gather T e y h⟩

/-- Each list is a column of a table block. Adding the diagonals of
    their Gram matrices cannot cancel a non-Boolean integer defect. -/
theorem shared_gram_diagonal_iff (blocks : List (List Int)) :
    (blocks.map sqNorm).sum = (blocks.map List.sum).sum ↔
      ∀ v ∈ blocks, ∀ x ∈ v, x = 0 ∨ x = 1 := by
  have aux (l : List (List Int)) : (l.map sqNorm).sum - (l.map List.sum).sum =
      sumBoolDefect l.flatten := by
    induction l with
    | nil => rfl
    | cons v vs ih =>
      have append (a b : List Int) : sumBoolDefect (a ++ b) =
          sumBoolDefect a + sumBoolDefect b := by
        induction a <;> simp [sumBoolDefect, *, Int.add_assoc]
      simp only [List.map_cons,List.sum_cons,List.flatten_cons,append,← ih,
        sumBoolDefect_eq_sqNorm_sub_sum v]
      omega
  rw [← Int.sub_eq_zero, aux, sumBoolDefect_eq_zero_iff]
  constructor
  · exact fun h v hv x hx => h x (List.mem_flatten.mpr ⟨v,hv,hx⟩)
  · intro h x hx
    obtain ⟨v,hv,hx⟩ := List.mem_flatten.mp hx
    exact h v hv x hx

/-! ## Hotwire -/
open Slot

/-- One update per coordinate, as in `lt_prefix_mle`. The accumulator is
    the lower bits' contribution when the remaining high bits tie. -/
def prefixFold (T : Nat) (tie : E) : List E → E
  | [] => if T = 0 then tie else 1
  | x :: xs => prefixFold (T/2)
      (if T % 2 = 0 then (1-x)*tie else (1-x) + x*tie) xs

def ltPrefix (T : Nat) (r : List E) := prefixFold T 0 r

private def threshold (T : Nat) (tie : E) (i : Nat) : E :=
  if i < T then 1 else if i = T then tie else 0

private theorem prefixFold_eq (r : List E) (T : Nat) (tie : E) :
    prefixFold T tie r = mle (threshold T tie) r := by
  induction r generalizing T tie with
  | nil =>
    simp only [prefixFold, mle, threshold]
    split <;> split <;> first | rfl | omega | (split <;> first | rfl | omega)
  | cons x xs ih =>
    rw [prefixFold, mle, ih]
    apply congrArg (fun f : Nat → E => mle f xs)
    funext i
    unfold restrictBit threshold
    grind

/-- All widths, including the empty point and T equal to the full cube. -/
theorem hotwire_lt_prefix_closed (T : Nat) (r : List E) :
    ltPrefix T r = mle (fun j => if j < T then (1:E) else 0) r := by
  rw [ltPrefix, prefixFold_eq]
  apply congrArg (fun f : Nat → E => mle f r)
  funext j
  simp [threshold]

def cyclePoint (j : Nat) (r : List E) := mle (fun i => if i = j then (1:E) else 0) r

def cycleMass (cycles : List Nat) (r : List E) := (cycles.map (fun j => cyclePoint j r)).sum

private theorem mleZero (r : List E) : mle (fun _ => (0:E)) r = 0 := by
  induction r with
  | nil => rfl
  | cons x xs ih =>
    rw [mle, show restrictBit x (fun _ => (0:E)) = (fun _ => 0) from
      funext fun i => by unfold restrictBit; grind only]
    exact ih

private theorem snocSum (l : List E) (x : E) : (l ++ [x]).sum = l.sum + x := by
  induction l with
  | nil => simp only [List.nil_append, List.sum_cons, List.sum_nil]; grind only
  | cons y l ih => simp only [List.cons_append, List.sum_cons, ih, Semiring.add_assoc]

private theorem rangeMass (T : Nat) (r : List E) :
    cycleMass (List.range T) r = ltPrefix T r := by
  unfold cycleMass
  induction T with
  | zero => simp [hotwire_lt_prefix_closed, mleZero]
  | succ T ih =>
    rw [List.range_succ, List.map_append, List.map_cons, List.map_nil, snocSum, ih,
      hotwire_lt_prefix_closed, hotwire_lt_prefix_closed]
    have eq : (fun i => if i < T+1 then (1:E) else 0) =
        (fun i => (if i < T then (1:E) else 0) + 1 * (if i = T then 1 else 0)) := by
      funext i
      split <;> split <;> split <;> grind
    rw [eq, PM.mle_lin]
    simp [cyclePoint, Semiring.one_mul]

private theorem permMass {a b : List Nat} (p : a.Perm b) (r : List E) :
    cycleMass a r = cycleMass b r := by
  induction p with
  | nil => rfl
  | cons x _ ih => simp only [cycleMass, List.map_cons, List.sum_cons] at *; rw [ih]
  | swap x y l => simp only [cycleMass, List.map_cons, List.sum_cons]; grind only
  | trans _ _ ih jh => exact ih.trans jh

private def corner : Nat → Nat → List E
  | 0, _ => []
  | w+1, j => (if j % 2 = 0 then 0 else 1) :: corner w (j/2)

private theorem cornerLength (w j : Nat) : (corner w j).length = w := by
  induction w generalizing j <;> simp [corner, *]

private theorem cornerEval (w j : Nat) (hj : j < 2^w) (f : Nat → E) :
    mle f (corner w j) = f j := by
  induction w generalizing j f with
  | zero =>
    have : j = 0 := by omega
    subst j
    rfl
  | succ w ih =>
    rw [Nat.pow_succ] at hj
    rw [corner, mle, ih _ (by omega)]
    unfold restrictBit
    split
    · rw [show 2*(j/2) = j by omega]
      grind only
    · rw [show 2*(j/2)+1 = j by omega]
      grind only

private theorem covers {l xs : List Nat} (nd : l.Nodup) (sub : l ⊆ xs)
    (len : l.length = xs.length) : xs.Perm l := by
  induction l generalizing xs with
  | nil =>
    have : xs = [] := List.eq_nil_of_length_eq_zero len.symm
    subst xs
    exact .nil
  | cons j l ih =>
    have hj : j ∈ xs := sub (by simp)
    obtain ⟨no,nd⟩ := List.nodup_cons.mp nd
    apply (List.perm_cons_erase hj).trans
    apply List.Perm.cons
    apply ih nd
    · intro i hi
      have ne : i ≠ j := by intro e; subst i; contradiction
      exact (List.mem_erase_of_ne ne).mpr (sub (by simp [hi]))
    · rw [List.length_erase_of_mem hj, ← len]
      simp

/-- Equality as functions on the extension field characterizes coverage.
    At Boolean corners every required pointer occurs, and the length then
    excludes duplicates and out-of-range pointers even in small characteristic. -/
theorem hotwire_cycle_permutation_iff {W T : Nat} (bound : T ≤ 2^W)
    (cycles : List Nat) (len : cycles.length = T) :
    (∀ r : List E, r.length = W → cycleMass cycles r = ltPrefix T r) ↔
      cycles.Perm (List.range T) := by
  constructor
  · intro h
    apply covers List.nodup_range _ (by simp [len])
    intro j hj
    have lt := List.mem_range.mp hj
    have cube := Nat.lt_of_lt_of_le lt bound
    have eq := h (corner W j) (cornerLength W j)
    rw [hotwire_lt_prefix_closed, cornerEval W j cube, ite_eq_left lt] at eq
    apply Classical.byContradiction
    intro missing
    have zero : cycleMass cycles (corner W j) = 0 := by
      unfold cycleMass
      suffices ∀ l : List Nat, j ∉ l → (l.map (fun k => cyclePoint k (corner W j))).sum = 0 from
        this cycles missing
      intro l
      induction l with
      | nil => intro; rfl
      | cons k l ih =>
        simp only [List.mem_cons, _root_.not_or]
        rintro ⟨ne, hn⟩
        rw [List.map_cons, List.sum_cons, ih hn, cyclePoint, cornerEval W j cube, ite_eq_right ne,
          Semiring.add_zero]
    exact (by decide : (1 : F) ≠ 0) (congrArg (fun x : E => x.a.a.a) (eq.symm.trans zero))
  · intro p r _
    exact (permMass p r).trans (rangeMass T r)

/-! ## Off-diagonal and cross-block positive-cone Gram calculus

Outside the negligible Gram folding error, every entry `G_{a,b} = ⟨v_a, v_b⟩`
of the committed integer Gram matrix is authenticated over `ℤ`. Because bit
columns lie in the positive cone `{0, 1}^n`, column equality, disjointness,
pointwise implication, and bitwise conjunction are exact zero-randomness
linear identities on Gram entries. For cross-block private wiring `H = V_outᵀ V_in`,
the nonsymmetric bilinear fold `Αᵀ Δ Β` (independent folds) and `Αᵀ Δ Α` (shared
fold) satisfy exact Schwartz–Zippel bounds `≤ 2 / |S|^τ` and `≤ 2 / |S|^{τ-1}`. -/

/-- Exact integer inner product of two lists (alias of `PositiveConeGram.Gates.listDot`). -/
abbrev dotList := listDot

private theorem sqNorm_add_sub_two_dot_nonneg : ∀ (u v : List Int), u.length = v.length →
    0 ≤ sqNorm u + sqNorm v - 2 * dotList u v
  | [], [], _ => by simp [sqNorm, dotList, listDot]
  | _ :: _, [], h => by simp at h
  | [], _ :: _, h => by simp at h
  | x :: xs, y :: ys, h => by
    have hlen : xs.length = ys.length := by simpa using h
    have ih := sqNorm_add_sub_two_dot_nonneg xs ys hlen
    have hsq := mul_self_nonneg (x - y)
    have hid : (x - y) * (x - y) = x * x + y * y - 2 * (x * y) := by
      rw [Int.sub_mul, Int.mul_sub, Int.mul_sub, Int.mul_comm y x]
      omega
    simp only [sqNorm, dotList, listDot] at *
    omega

/-- **Off-diagonal Gram equality (`v_a = v_b`)**: for equal-length bit columns
`u, v ∈ {0, 1}^n`, `G_{aa} + G_{bb} - 2 G_{ab} = 0` holds iff `u = v`. -/
theorem gram_offdiag_eq_iff (u v : List Int)
    (_hu : ∀ x ∈ u, x = 0 ∨ x = 1) (_hv : ∀ y ∈ v, y = 0 ∨ y = 1)
    (hlen : u.length = v.length) :
    sqNorm u + sqNorm v - 2 * dotList u v = 0 ↔ u = v := by
  induction u generalizing v with
  | nil =>
    cases v with
    | nil => simp [sqNorm, dotList, listDot]
    | cons _ _ => simp at hlen
  | cons x xs ih =>
    cases v with
    | nil => simp at hlen
    | cons y ys =>
      have hlen' : xs.length = ys.length := by simpa using hlen
      have hrest := sqNorm_add_sub_two_dot_nonneg xs ys hlen'
      have hsq := mul_self_nonneg (x - y)
      have hid : (x - y) * (x - y) = x * x + y * y - 2 * (x * y) := by
        rw [Int.sub_mul, Int.mul_sub, Int.mul_sub, Int.mul_comm y x]
        omega
      have ih' := ih ys (fun a ha => _hu a (.tail _ ha)) (fun b hb => _hv b (.tail _ hb)) hlen'
      simp only [sqNorm, dotList, listDot, List.cons.injEq] at *
      constructor
      · intro hz
        have hxy0 : (x - y) * (x - y) = 0 := by omega
        have hxy : x = y := by
          have := (mul_self_eq_zero_iff (x - y)).mp hxy0
          omega
        exact ⟨hxy, ih'.mp (by omega)⟩
      · rintro ⟨rfl, rfl⟩
        have := ih'.mpr rfl
        omega

private theorem dotList_nonneg_of_bits : ∀ (u v : List Int),
    (∀ x ∈ u, x = 0 ∨ x = 1) → (∀ y ∈ v, y = 0 ∨ y = 1) → 0 ≤ dotList u v
  | [], _, _, _ => by simp [dotList, listDot]
  | _ :: _, [], _, _ => by simp [dotList, listDot]
  | x :: xs, y :: ys, hu, hv => by
    have hx := hu x (.head _)
    have hy := hv y (.head _)
    have hxy : 0 ≤ x * y := by rcases hx with rfl | rfl <;> rcases hy with rfl | rfl <;> decide
    have ih := dotList_nonneg_of_bits xs ys (fun a ha => hu a (.tail _ ha))
      (fun b hb => hv b (.tail _ hb))
    simp only [dotList, listDot] at *
    omega

/-- **Off-diagonal Gram disjointness (`v_a ⊥ v_b`)**: for equal-length bit columns
`u, v ∈ {0, 1}^n`, `G_{ab} = 0` holds iff `u` and `v` never simultaneously equal `1`. -/
theorem gram_offdiag_disjoint_iff (u v : List Int)
    (hu : ∀ x ∈ u, x = 0 ∨ x = 1) (hv : ∀ y ∈ v, y = 0 ∨ y = 1)
    (hlen : u.length = v.length) :
    dotList u v = 0 ↔ ∀ (i : Nat) (hi : i < u.length), ¬(u[i] = 1 ∧ v[i]'(hlen ▸ hi) = 1) := by
  induction u generalizing v with
  | nil =>
    cases v with
    | nil => simp [dotList, listDot]
    | cons _ _ => simp at hlen
  | cons x xs ih =>
    cases v with
    | nil => simp at hlen
    | cons y ys =>
      have hlen' : xs.length = ys.length := by simpa using hlen
      have hx := hu x (.head _)
      have hy := hv y (.head _)
      have hxy : 0 ≤ x * y := by rcases hx with rfl | rfl <;> rcases hy with rfl | rfl <;> decide
      have htail : 0 ≤ dotList xs ys :=
        dotList_nonneg_of_bits xs ys (fun a ha => hu a (.tail _ ha)) (fun b hb => hv b (.tail _ hb))
      have ih' := ih ys (fun a ha => hu a (.tail _ ha)) (fun b hb => hv b (.tail _ hb)) hlen'
      constructor
      · intro hz i hi
        simp only [dotList, listDot] at hz htail
        have hhead0 : x * y = 0 := by omega
        have htail0 : dotList xs ys = 0 := by simp only [dotList]; omega
        cases i with
        | zero =>
          simp only [List.getElem_cons_zero]
          rcases hx with rfl | rfl <;> rcases hy with rfl | rfl <;> simp at hhead0 ⊢
        | succ k =>
          have hk : k < xs.length := by simpa using hi
          exact ih'.mp htail0 k hk
      · intro hall
        have h0 := hall 0 (by simp)
        simp only [List.getElem_cons_zero] at h0
        have hhead0 : x * y = 0 := by
          rcases hx with rfl | rfl <;> rcases hy with rfl | rfl
          · decide
          · decide
          · decide
          · exact False.elim (h0 ⟨rfl, rfl⟩)
        have htail0 : dotList xs ys = 0 := ih'.mpr (fun k hk => hall (k + 1) (by simpa using hk))
        simp only [dotList, listDot] at htail0 ⊢
        omega

private theorem dotList_le_sqNorm_of_bits : ∀ (u v : List Int),
    (∀ x ∈ u, x = 0 ∨ x = 1) → (∀ y ∈ v, y = 0 ∨ y = 1) → u.length = v.length →
    dotList u v ≤ sqNorm u
  | [], [], _, _, _ => by simp [dotList, listDot, sqNorm]
  | _ :: _, [], _, _, h => by simp at h
  | [], _ :: _, _, _, h => by simp at h
  | x :: xs, y :: ys, hu, hv, h => by
    have hlen' : xs.length = ys.length := by simpa using h
    have hx := hu x (.head _)
    have hy := hv y (.head _)
    have hhead : x * y ≤ x * x := by
      rcases hx with rfl | rfl <;> rcases hy with rfl | rfl <;> decide
    have ih := dotList_le_sqNorm_of_bits xs ys
      (fun a ha => hu a (.tail _ ha)) (fun b hb => hv b (.tail _ hb)) hlen'
    simp only [dotList, listDot, sqNorm] at *
    omega

/-- **Off-diagonal Gram implication (`v_a ≤ v_b`)**: for equal-length bit columns
`u, v ∈ {0, 1}^n`, `G_{ab} = G_{aa}` holds iff `u[i] ≤ v[i]` pointwise. -/
theorem gram_offdiag_le_iff (u v : List Int)
    (hu : ∀ x ∈ u, x = 0 ∨ x = 1) (hv : ∀ y ∈ v, y = 0 ∨ y = 1)
    (hlen : u.length = v.length) :
    dotList u v = sqNorm u ↔ ∀ (i : Nat) (hi : i < u.length), u[i] ≤ v[i]'(hlen ▸ hi) := by
  induction u generalizing v with
  | nil =>
    cases v with
    | nil => simp [dotList, listDot, sqNorm]
    | cons _ _ => simp at hlen
  | cons x xs ih =>
    cases v with
    | nil => simp at hlen
    | cons y ys =>
      have hlen' : xs.length = ys.length := by simpa using hlen
      have hx := hu x (.head _)
      have hy := hv y (.head _)
      have hhead : x * y ≤ x * x := by
        rcases hx with rfl | rfl <;> rcases hy with rfl | rfl <;> decide
      have htail : dotList xs ys ≤ sqNorm xs := dotList_le_sqNorm_of_bits xs ys
        (fun a ha => hu a (.tail _ ha)) (fun b hb => hv b (.tail _ hb)) hlen'
      have ih' := ih ys (fun a ha => hu a (.tail _ ha)) (fun b hb => hv b (.tail _ hb)) hlen'
      constructor
      · intro heq i hi
        simp only [dotList, listDot, sqNorm] at heq htail
        have hheadEq : x * y = x * x := by omega
        have htailEq : dotList xs ys = sqNorm xs := by simp only [dotList]; omega
        cases i with
        | zero =>
          simp only [List.getElem_cons_zero]
          rcases hx with rfl | rfl <;> rcases hy with rfl | rfl <;> omega
        | succ k =>
          exact ih'.mp htailEq k (by simpa using hi)
      · intro hall
        have h0 := hall 0 (by simp)
        simp only [List.getElem_cons_zero] at h0
        have hheadEq : x * y = x * x := by
          rcases hx with rfl | rfl <;> rcases hy with rfl | rfl <;> omega
        have htailEq : dotList xs ys = sqNorm xs :=
          ih'.mpr (fun k hk => hall (k + 1) (by simpa using hk))
        simp only [dotList, listDot, sqNorm] at htailEq ⊢
        omega

/-- **Off-diagonal Gram conjunction (`v_z = v_a ∧ v_b`)**: for equal-length bit
columns `z, u, v ∈ {0, 1}^n`, `G_{zu} = G_{zz}`, `G_{zv} = G_{zz}`, and
`G_{uv} = G_{zz}` hold iff `z[i] = u[i] * v[i]` pointwise. -/
theorem gram_offdiag_and_iff (z u v : List Int)
    (hz : ∀ x ∈ z, x = 0 ∨ x = 1) (hu : ∀ x ∈ u, x = 0 ∨ x = 1) (hv : ∀ y ∈ v, y = 0 ∨ y = 1)
    (hzu : z.length = u.length) (huv : u.length = v.length) :
    (dotList z u = sqNorm z ∧ dotList z v = sqNorm z ∧ dotList u v = sqNorm z) ↔
      ∀ (i : Nat) (hi : i < z.length), z[i] = u[i]'(hzu ▸ hi) * v[i]'(huv ▸ hzu ▸ hi) := by
  have aux : ∀ (z u v : List Int),
      (∀ x ∈ z, x = 0 ∨ x = 1) → (∀ x ∈ u, x = 0 ∨ x = 1) → (∀ y ∈ v, y = 0 ∨ y = 1) →
      (h1 : z.length = u.length) → (h2 : u.length = v.length) →
      (∀ (i : Nat) (hi : i < z.length), z[i] ≤ u[i]'(h1 ▸ hi) ∧ z[i] ≤ v[i]'(h2 ▸ h1 ▸ hi)) →
      (sqNorm z ≤ dotList u v ∧
       (dotList u v = sqNorm z ↔
         ∀ (i : Nat) (hi : i < z.length), z[i] = u[i]'(h1 ▸ hi) * v[i]'(h2 ▸ h1 ▸ hi))) := by
    intro z
    induction z with
    | nil =>
      intro u v _ _ _ h1 h2 _
      cases u with
      | nil =>
        cases v with
        | nil => simp [sqNorm, dotList, listDot]
        | cons _ _ => simp at h2
      | cons _ _ => simp at h1
    | cons a as ih =>
      intro u v hz' hu' hv' h1 h2 hle
      cases u with
      | nil => simp at h1
      | cons b bs =>
        cases v with
        | nil => simp at h2
        | cons c cs =>
          have h1' : as.length = bs.length := by simpa using h1
          have h2' : bs.length = cs.length := by simpa using h2
          have ha := hz' a (.head _)
          have hb := hu' b (.head _)
          have hc := hv' c (.head _)
          have h0 := hle 0 (by simp)
          simp only [List.getElem_cons_zero] at h0
          have hheadLe : a * a ≤ b * c := by
            rcases ha with rfl | rfl <;> rcases hb with rfl | rfl <;> rcases hc with rfl | rfl <;> omega
          have ⟨htailLe, htailIff⟩ := ih bs cs
            (fun x hx => hz' x (.tail _ hx)) (fun x hx => hu' x (.tail _ hx))
            (fun x hx => hv' x (.tail _ hx)) h1' h2' (fun k hk => hle (k + 1) (by simpa using hk))
          simp only [sqNorm, dotList, listDot] at htailLe htailIff ⊢
          refine ⟨by omega, ?_⟩
          constructor
          · intro heq i hi
            have hheadEq : b * c = a * a := by omega
            have htailEq : listDot bs cs = sqNorm as := by omega
            cases i with
            | zero =>
              simp only [List.getElem_cons_zero]
              rcases ha with rfl | rfl <;> rcases hb with rfl | rfl <;> rcases hc with rfl | rfl <;> omega
            | succ k => exact htailIff.mp htailEq k (by simpa using hi)
          · intro hall
            have he0 := hall 0 (by simp)
            simp only [List.getElem_cons_zero] at he0
            have hheadEq : b * c = a * a := by
              rcases ha with rfl | rfl <;> rcases hb with rfl | rfl <;> rcases hc with rfl | rfl <;> omega
            have htailEq := htailIff.mpr (fun k hk => hall (k + 1) (by simpa using hk))
            omega
  rw [gram_offdiag_le_iff z u hz hu hzu, gram_offdiag_le_iff z v hz hv (hzu.trans huv)]
  constructor
  · rintro ⟨hlu, hlv, heq⟩
    exact (aux z u v hz hu hv hzu huv (fun i hi => ⟨hlu i hi, hlv i hi⟩)).2.mp heq
  · intro hall
    have hle : ∀ (i : Nat) (hi : i < z.length),
        z[i] ≤ u[i]'(hzu ▸ hi) ∧ z[i] ≤ v[i]'(huv ▸ hzu ▸ hi) := by
      intro i hi
      have eq := hall i hi
      have hu_i := hu _ (List.getElem_mem (hzu ▸ hi))
      have hv_i := hv _ (List.getElem_mem (huv ▸ hzu ▸ hi))
      rcases hu_i with h0 | h1 <;> rcases hv_i with k0 | k1
      · rw [h0, k0] at eq ⊢; omega
      · rw [h0, k1] at eq ⊢; omega
      · rw [h1, k0] at eq ⊢; omega
      · rw [h1, k1] at eq ⊢; omega
    exact ⟨fun i hi => (hle i hi).1, fun i hi => (hle i hi).2,
      (aux z u v hz hu hv hzu huv hle).2.mpr hall⟩

/-! ### Nonsymmetric cross-block bilinear Schwartz–Zippel bounds (`Fable §4.2`) -/

/-- General rectangular bilinear form `uᵀ D v` over `ℤ` for `D ∈ ℤ^{K₁ × K₂}`. -/
def bilinForm (K₁ K₂ : Nat) (D : Mat) (u v : Vec) : Int :=
  sumR K₁ (fun r => u r * sumR K₂ (fun c => D r c * v c))

/-- Decidable check that `Alphaᵀ D Beta = 0` (`τ × τ`) for `Alpha ∈ S^{K₁ × τ}`, `Beta ∈ S^{K₂ × τ}`. -/
def bilinZeroBool (K₁ K₂ tau : Nat) (D : Mat) (Alpha Beta : Nat → Vec) : Bool :=
  allRangeBool tau (fun i => allRangeBool tau (fun j =>
    decide (bilinForm K₁ K₂ D (Alpha i) (Beta j) = 0)))

/-- Exact cardinality `|{(Alpha, Beta) ∈ S^{K₁ × τ} × S^{K₂ × τ} : Alphaᵀ D Beta = 0}|`. -/
def countBilinZero (S : List Int) (K₁ K₂ tau : Nat) (D : Mat) : Nat :=
  sumOverMat S K₁ tau (fun Alpha =>
    sumOverMat S K₂ tau (fun Beta => if bilinZeroBool K₁ K₂ tau D Alpha Beta then 1 else 0))

private theorem listSumNat_le_local : ∀ {α : Type} (xs : List α) (f g : α → Nat),
    (∀ x ∈ xs, f x ≤ g x) → listSumNat (xs.map f) ≤ listSumNat (xs.map g)
  | _, [], _, _, _ => Nat.le_refl 0
  | _, x :: xs, f, g, h =>
    Nat.add_le_add (h x (.head _)) (listSumNat_le_local xs f g (fun y hy => h y (.tail _ hy)))

private theorem listSumNat_add_local : ∀ {α : Type} (xs : List α) (f g : α → Nat),
    listSumNat (xs.map (fun x => f x + g x)) = listSumNat (xs.map f) + listSumNat (xs.map g)
  | _, [], _, _ => rfl
  | _, x :: xs, f, g => by
    simp only [List.map_cons, listSumNat, listSumNat_add_local xs f g]; omega

private theorem listSumNat_mul_right_local : ∀ {α : Type} (xs : List α) (f : α → Nat) (c : Nat),
    listSumNat (xs.map (fun x => f x * c)) = listSumNat (xs.map f) * c
  | _, [], _, _ => by simp [listSumNat]
  | _, x :: xs, f, c => by
    simp only [List.map_cons, listSumNat, listSumNat_mul_right_local xs f c, Nat.add_mul]

private theorem sumOverVec_le_local (S : List Int) : ∀ (K : Nat) (F G : Vec → Nat),
    (∀ v, F v ≤ G v) → sumOverVec S K F ≤ sumOverVec S K G
  | 0, _, _, h => h _
  | k + 1, _, _, h =>
    listSumNat_le_local S _ _ (fun x _ => sumOverVec_le_local S k _ _ (fun v => h (updateAt v k x)))

private theorem sumOverVec_add_local (S : List Int) : ∀ (K : Nat) (F G : Vec → Nat),
    sumOverVec S K (fun v => F v + G v) = sumOverVec S K F + sumOverVec S K G
  | 0, _, _ => rfl
  | k + 1, _, _ => by simp only [sumOverVec, sumOverVec_add_local S k, listSumNat_add_local]

private theorem sumOverVec_mul_right_local (S : List Int) : ∀ (K : Nat) (F : Vec → Nat) (c : Nat),
    sumOverVec S K (fun v => F v * c) = sumOverVec S K F * c
  | 0, _, _ => rfl
  | k + 1, _, c => by simp only [sumOverVec, sumOverVec_mul_right_local S k _ c, listSumNat_mul_right_local]

private theorem sumOverMat_le_local (S : List Int) (K : Nat) :
    ∀ (tau : Nat) (F G : (Nat → Vec) → Nat),
    (∀ M, F M ≤ G M) → sumOverMat S K tau F ≤ sumOverMat S K tau G
  | 0, _, _, h => h _
  | t + 1, _, _, h =>
    sumOverVec_le_local S K _ _ (fun col => sumOverMat_le_local S K t _ _ (fun M => h (updateCol M t col)))

private theorem sumOverMat_add_local (S : List Int) (K : Nat) :
    ∀ (tau : Nat) (F G : (Nat → Vec) → Nat),
    sumOverMat S K tau (fun M => F M + G M) = sumOverMat S K tau F + sumOverMat S K tau G
  | 0, _, _ => rfl
  | t + 1, F, G => by
    simp only [sumOverMat]
    have h : (fun col => sumOverMat S K t (fun M => F (updateCol M t col) + G (updateCol M t col))) =
        (fun col => sumOverMat S K t (fun M => F (updateCol M t col)) +
                    sumOverMat S K t (fun M => G (updateCol M t col))) := by
      funext col; exact sumOverMat_add_local S K t _ _
    rw [h, sumOverVec_add_local]

private theorem sumOverMat_mul_right_local (S : List Int) (K : Nat) :
    ∀ (tau : Nat) (F : (Nat → Vec) → Nat) (c : Nat),
    sumOverMat S K tau (fun M => F M * c) = sumOverMat S K tau F * c
  | 0, _, _ => rfl
  | t + 1, F, c => by
    simp only [sumOverMat]
    have h : (fun col => sumOverMat S K t (fun M => F (updateCol M t col) * c)) =
        (fun col => sumOverMat S K t (fun M => F (updateCol M t col)) * c) := by
      funext col; exact sumOverMat_mul_right_local S K t _ c
    rw [h, sumOverVec_mul_right_local]

private theorem sumOverMat_const_local (S : List Int) (K tau c : Nat) :
    sumOverMat S K tau (fun _ => c) = S.length ^ (K * tau) * c := by
  have h := sumOverMat_mul_right_local S K tau (fun _ => 1) c
  simpa [Nat.one_mul, sumOverMat_total] using h

private theorem allRangeBool_iff (n : Nat) (p : Nat → Bool) :
    allRangeBool n p = true ↔ ∀ i, i < n → p i = true := by
  induction n with
  | zero => simp [allRangeBool]
  | succ n ih =>
    simp only [allRangeBool, Bool.and_eq_true, ih]
    constructor
    · rintro ⟨h1, h2⟩ i hi
      by_cases e : i = n
      · subst e; exact h2
      · exact h1 i (by omega)
    · intro h
      exact ⟨fun i hi => h i (by omega), h n (Nat.lt_succ_self n)⟩

private theorem sumOverMat_prod_pred_local (S : List Int) (K : Nat) (P : Vec → Bool) :
    ∀ (tau : Nat),
    sumOverMat S K tau (fun M => if allRangeBool tau (fun j => P (M j)) then 1 else 0) =
      (countVec S K P) ^ tau
  | 0 => by simp [sumOverMat, allRangeBool]
  | t + 1 => by
    simp only [sumOverMat]
    have hstep : ∀ col : Vec,
        sumOverMat S K t (fun M =>
          if allRangeBool (t + 1) (fun j => P (updateCol M t col j)) then 1 else 0) =
        (if P col then 1 else 0) * ((countVec S K P) ^ t) := by
      intro col
      have hcongr : ∀ M : Nat → Vec,
          allRangeBool (t + 1) (fun j => P (updateCol M t col j)) =
          (allRangeBool t (fun j => P (M j)) && P col) := by
        intro M
        simp only [allRangeBool]
        have hpref : allRangeBool t (fun j => P (updateCol M t col j)) =
            allRangeBool t (fun j => P (M j)) := by
          have aux : ∀ m, m ≤ t →
              allRangeBool m (fun j => P (updateCol M t col j)) = allRangeBool m (fun j => P (M j)) := by
            intro m hm
            induction m with
            | zero => rfl
            | succ m ihm =>
              rw [allRangeBool, allRangeBool, ihm (by omega)]
              simp only [updateCol, show m ≠ t by omega, ↓reduceIte]
          exact aux t (Nat.le_refl t)
        rw [hpref]; simp [updateCol]
      by_cases hp : P col = true
      · have heq : (fun M => if allRangeBool (t + 1) (fun j => P (updateCol M t col j)) then 1 else 0) =
            (fun M => if allRangeBool t (fun j => P (M j)) then 1 else 0) := by
          funext M; rw [hcongr M, hp, Bool.and_true]
        rw [heq, sumOverMat_prod_pred_local S K P t, hp]; simp
      · have hpf : P col = false := Bool.eq_false_iff.mpr hp
        have heq : (fun M => if allRangeBool (t + 1) (fun j => P (updateCol M t col j)) then 1 else 0) =
            (fun _ => 0) := by
          funext M; rw [hcongr M, hpf]; simp
        rw [heq, sumOverMat_const_local, Nat.mul_zero, hpf]; simp
    have hfn : (fun col => sumOverMat S K t (fun M =>
        if allRangeBool (t + 1) (fun j => P (updateCol M t col j)) then 1 else 0)) =
        (fun col => (if P col then 1 else 0) * ((countVec S K P) ^ t)) := funext hstep
    rw [hfn, sumOverVec_mul_right_local]
    unfold countVec
    rw [Nat.pow_succ, Nat.mul_comm]

private theorem swapSumR (m n : Nat) (f : Nat → Nat → Int) :
    sumR m (fun i => sumR n (f i)) = sumR n (fun j => sumR m (fun i => f i j)) := by
  induction m with
  | zero =>
    simp only [sumR]
    induction n with
    | zero => rfl
    | succ n ih => rw [sumR, Int.add_zero]; exact ih
  | succ m ih => simp only [sumR, ih, PositiveConeGram.Extraction.sumR_add_ext]

/-- **Nonsymmetric Cross-Block Bilinear Fold Bound (`Alphaᵀ D Beta = 0`)**:
For ANY nonzero rectangular matrix `D ∈ ℤ^{K₁ × K₂}` (no symmetry required)
and independent fold matrices `Alpha ∈ S^{K₁ × τ}`, `Beta ∈ S^{K₂ × τ}`
(`S.Nodup`, `1 ≤ |S|`),
`Pr_{Alpha, Beta}[Alphaᵀ D Beta = 0] ≤ 2 / |S|^τ`. -/
theorem nonsym_cross_block_bilin_bound (S : List Int) (hNodup : S.Nodup) (hPos : 1 ≤ S.length)
    (K₁ K₂ tau : Nat) (D : Mat) (hNz : ∃ r, r < K₁ ∧ ∃ c, c < K₂ ∧ D r c ≠ 0) :
    Frac.ofDiv (countBilinZero S K₁ K₂ tau D) (S.length ^ (K₁ * tau + K₂ * tau)) ≤
      Frac.ofDiv 2 (S.length ^ tau) := by
  obtain ⟨r0, hr0, c0, hc0, hD0⟩ := hNz
  let m := S.length
  have hm_pos : 0 < m := by omega
  have hK1 : 1 ≤ K₁ := by omega
  have hK2 : 1 ≤ K₂ := by omega
  -- Left-annihilated predicate: `∀ i < tau, ∀ c < K₂, ∑_r Alpha i r * D r c = 0`
  let leftVec (Alpha : Nat → Vec) (i c : Nat) : Int := sumR K₁ (fun r => Alpha i r * D r c)
  let leftZero (Alpha : Nat → Vec) : Bool :=
    allRangeBool tau (fun i => allRangeBool K₂ (fun c => decide (leftVec Alpha i c = 0)))
  have hbilin_eq (u v : Vec) :
      bilinForm K₁ K₂ D u v = ip K₂ v (fun c => sumR K₁ (fun r => u r * D r c)) := by
    unfold bilinForm ip
    have h1 : sumR K₁ (fun r => u r * sumR K₂ (fun c => D r c * v c)) =
        sumR K₁ (fun r => sumR K₂ (fun c => u r * (D r c * v c))) :=
      PositiveConeGram.Extraction.sumR_congr_ext K₁ _ _
        (fun r _ => (PositiveConeGram.Extraction.sumR_mul_left_ext K₂ (u r) _).symm)
    rw [h1, swapSumR]
    apply PositiveConeGram.Extraction.sumR_congr_ext
    intro c _
    rw [← PositiveConeGram.Extraction.sumR_mul_left_ext]
    apply PositiveConeGram.Extraction.sumR_congr_ext
    intro r _
    ac_rfl
  -- Pointwise bound on inner `Beta` count for each fixed `Alpha`:
  have hinner (Alpha : Nat → Vec) :
      sumOverMat S K₂ tau (fun Beta => if bilinZeroBool K₁ K₂ tau D Alpha Beta then 1 else 0) ≤
        (if allRangeBool tau (fun i => decide (ip K₁ (Alpha i) (fun r => D r c0) = 0)) then 1 else 0) *
          m ^ (K₂ * tau) +
        m ^ ((K₂ - 1) * tau) := by
    by_cases hlz : leftZero Alpha = true
    · have hcol0 : allRangeBool tau (fun i => decide (ip K₁ (Alpha i) (fun r => D r c0) = 0)) = true := by
        apply (allRangeBool_iff ..).mpr
        intro i hi
        have h1 := (allRangeBool_iff ..).mp hlz i hi
        have h2 := (allRangeBool_iff ..).mp h1 c0 hc0
        exact h2
      rw [hcol0]; simp only [↓reduceIte, Nat.one_mul]
      have htriv : sumOverMat S K₂ tau (fun Beta => if bilinZeroBool K₁ K₂ tau D Alpha Beta then 1 else 0) ≤
          m ^ (K₂ * tau) := by
        have h0 : sumOverMat S K₂ tau (fun Beta => if bilinZeroBool K₁ K₂ tau D Alpha Beta then 1 else 0) ≤
            sumOverMat S K₂ tau (fun _ => 1) :=
          sumOverMat_le_local S K₂ tau _ _ (fun _ => by split <;> omega)
        rwa [sumOverMat_total] at h0
      omega
    · have hex : ∃ i, i < tau ∧ ∃ c, c < K₂ ∧ leftVec Alpha i c ≠ 0 := by
        apply Classical.byContradiction
        intro hno
        apply hlz
        apply (allRangeBool_iff ..).mpr
        intro i hi
        apply (allRangeBool_iff ..).mpr
        intro c hc
        exact decide_eq_true (Classical.byContradiction fun ne => hno ⟨i, hi, c, hc, ne⟩)
      obtain ⟨i0, hi0, c1, hc1, hne1⟩ := hex
      let w : Vec := fun c => leftVec Alpha i0 c
      have hle_prod : sumOverMat S K₂ tau (fun Beta => if bilinZeroBool K₁ K₂ tau D Alpha Beta then 1 else 0) ≤
          sumOverMat S K₂ tau (fun Beta =>
            if allRangeBool tau (fun j => decide (ip K₂ (Beta j) w = 0)) then 1 else 0) := by
        apply sumOverMat_le_local
        intro Beta
        by_cases hb : bilinZeroBool K₁ K₂ tau D Alpha Beta = true
        · have hall : allRangeBool tau (fun j => decide (ip K₂ (Beta j) w = 0)) = true := by
            apply (allRangeBool_iff ..).mpr
            intro j hj
            have hr := (allRangeBool_iff ..).mp hb i0 hi0
            have h0 := _root_.of_decide_eq_true ((allRangeBool_iff ..).mp hr j hj)
            rw [hbilin_eq] at h0
            exact decide_eq_true h0
          simp [hb, hall]
        · simp [hb]
      have hcnt := countVec_linear_zero_le S hNodup K₂ w ⟨c1, hc1, hne1⟩
      have hpow : (countVec S K₂ (fun v => decide (ip K₂ v w = 0))) ^ tau ≤ m ^ ((K₂ - 1) * tau) := by
        rw [Nat.pow_mul]
        exact Nat.pow_le_pow_left hcnt tau
      rw [sumOverMat_prod_pred_local S K₂ (fun v => decide (ip K₂ v w = 0)) tau] at hle_prod
      have := Nat.le_trans hle_prod hpow
      omega
  have htot : countBilinZero S K₁ K₂ tau D ≤
      m ^ ((K₁ - 1) * tau) * m ^ (K₂ * tau) + m ^ (K₁ * tau) * m ^ ((K₂ - 1) * tau) := by
    unfold countBilinZero
    have h1 := sumOverMat_le_local S K₁ tau _ _ hinner
    rw [sumOverMat_add_local, sumOverMat_mul_right_local,
      sumOverMat_prod_pred_local S K₁ (fun v => decide (ip K₁ v (fun r => D r c0) = 0)) tau,
      sumOverMat_const_local] at h1
    have hc1 := countVec_linear_zero_le S hNodup K₁ (fun r => D r c0) ⟨r0, hr0, hD0⟩
    have hp1 : (countVec S K₁ (fun v => decide (ip K₁ v (fun r => D r c0) = 0))) ^ tau ≤
        m ^ ((K₁ - 1) * tau) := by
      rw [Nat.pow_mul]; exact Nat.pow_le_pow_left hc1 tau
    exact Nat.le_trans h1 (Nat.add_le_add_right (Nat.mul_le_mul_right _ hp1) _)
  have hd1 : 0 < S.length ^ (K₁ * tau + K₂ * tau) := Nat.pow_pos hm_pos
  have hd2 : 0 < S.length ^ tau := Nat.pow_pos hm_pos
  unfold Frac.ofDiv
  rw [dite_eq_left hd1, dite_eq_left hd2, Frac.le_def]
  change countBilinZero S K₁ K₂ tau D * m ^ tau ≤ 2 * m ^ (K₁ * tau + K₂ * tau)
  have e1 : (K₁ - 1) * tau + tau = K₁ * tau := by
    have : (K₁ - 1) * tau + 1 * tau = (K₁ - 1 + 1) * tau := (Nat.add_mul ..).symm
    rw [Nat.one_mul] at this
    rw [this, Nat.sub_add_cancel hK1]
  have e2 : (K₂ - 1) * tau + tau = K₂ * tau := by
    have : (K₂ - 1) * tau + 1 * tau = (K₂ - 1 + 1) * tau := (Nat.add_mul ..).symm
    rw [Nat.one_mul] at this
    rw [this, Nat.sub_add_cancel hK2]
  have hA : m ^ ((K₁ - 1) * tau) * m ^ tau = m ^ (K₁ * tau) := by rw [← Nat.pow_add, e1]
  have hB : m ^ ((K₂ - 1) * tau) * m ^ tau = m ^ (K₂ * tau) := by rw [← Nat.pow_add, e2]
  calc countBilinZero S K₁ K₂ tau D * m ^ tau
      ≤ (m ^ ((K₁ - 1) * tau) * m ^ (K₂ * tau) + m ^ (K₁ * tau) * m ^ ((K₂ - 1) * tau)) * m ^ tau :=
        Nat.mul_le_mul_right _ htot
    _ = (m ^ ((K₁ - 1) * tau) * m ^ tau) * m ^ (K₂ * tau) +
        m ^ (K₁ * tau) * (m ^ ((K₂ - 1) * tau) * m ^ tau) := by
        rw [Nat.add_mul]; congr 1 <;> ac_rfl
    _ = m ^ (K₁ * tau) * m ^ (K₂ * tau) + m ^ (K₁ * tau) * m ^ (K₂ * tau) := by
        rw [hA, hB]
    _ = 2 * m ^ (K₁ * tau + K₂ * tau) := by
        rw [Nat.pow_add, Nat.two_mul]

/-- **Nonsymmetric Cross-Block Shared-Fold Kernel Bound (`Alphaᵀ D Alpha = 0`, `Fable §4.2`)**:
For EVERY nonzero `K × K` integer matrix `D` (NOT assumed symmetric — e.g. cross-block
wiring error `H - V_outᵀ V_in`), every nodup alphabet `S : List Int` with `2 ≤ |S|`,
and every `1 ≤ tau`:
`Pr_{Alpha ← S^{K × tau}}[Alphaᵀ D Alpha = 0] ≤ 2 / |S|^{tau - 1}`. -/
theorem nonsym_gram_fold_kernel_bound (S : List Int) (hNodup : S.Nodup) (hLen : 2 ≤ S.length)
    (K tau : Nat) (hTau : 1 ≤ tau) (D : Mat) (hNz : IsNonzeroMat K D) :
    Frac.ofDiv (countGramZero S K tau D) (S.length ^ (K * tau)) ≤
      Frac.ofDiv 2 (S.length ^ (tau - 1)) := by
  let m := S.length
  have hm_pos : 0 < m := by omega
  have hm1_pos : 0 < m - 1 := by omega
  have hd1 : 0 < S.length ^ (K * tau) := Nat.pow_pos hm_pos
  have hd2 : 0 < S.length ^ (tau - 1) := Nat.pow_pos hm_pos
  unfold Frac.ofDiv
  rw [dite_eq_left hd1, dite_eq_left hd2, Frac.le_def]
  change countGramZero S K tau D * m ^ (tau - 1) ≤ 2 * m ^ (K * tau)
  by_cases hMinor : HasNonzero2x2Minor K D
  · have hk2 : 2 ≤ K := by
      obtain ⟨r1, r2, c1, c2, hr1, hr2, _, _, hdet⟩ := hMinor
      have : r1 ≠ r2 := by
        intro h; subst h
        rw [Int.mul_comm (D r1 c1) (D r1 c2)] at hdet
        omega
      omega
    -- Induction on `t`: `(m - 1) * countGramZero S K t D ≤ (m - 1) * m^{(K-2)*t} + m^{(K-2)*t + 2} * (m^t - 1)`
    have hnat : ∀ t : Nat,
        (m - 1) * countGramZero S K t D ≤
          (m - 1) * m ^ ((K - 2) * t) + m ^ ((K - 2) * t + 2) * (m ^ t - 1) := by
      intro t
      induction t with
      | zero =>
        simp [countGramZero, sumOverMat, gramZeroBool, allRangeBool]
      | succ t ih =>
        -- Split by last column `col = Alpha t`: `matVec K D col = 0` vs `≠ 0`
        have hstep_col (col : Vec) :
            sumOverMat S K t (fun M => if gramZeroBool K (t + 1) D (updateCol M t col) then 1 else 0) ≤
              (if allRangeBool K (fun r => decide (matVec K D col r = 0)) then 1 else 0) *
                countGramZero S K t D +
              m ^ ((K - 1) * t) := by
          by_cases hker : allRangeBool K (fun r => decide (matVec K D col r = 0)) = true
          · rw [hker]; simp only [↓reduceIte, Nat.one_mul]
            have hsub : sumOverMat S K t
                (fun M => if gramZeroBool K (t + 1) D (updateCol M t col) then 1 else 0) ≤
                countGramZero S K t D := by
              unfold countGramZero
              apply sumOverMat_le_local
              intro M
              by_cases hg : gramZeroBool K (t + 1) D (updateCol M t col) = true
              · have hg' : gramZeroBool K t D M = true := by
                  apply (allRangeBool_iff ..).mpr
                  intro i hi
                  apply (allRangeBool_iff ..).mpr
                  intro j hj
                  have hr := (allRangeBool_iff ..).mp hg i (by omega)
                  have hc := (allRangeBool_iff ..).mp hr j (by omega)
                  simpa [updateCol, show i ≠ t by omega, show j ≠ t by omega] using hc
                simp [hg, hg']
              · simp [hg]
            omega
          · have hex : ∃ r, r < K ∧ matVec K D col r ≠ 0 := by
              apply Classical.byContradiction
              intro hno
              apply hker
              apply (allRangeBool_iff ..).mpr
              intro r hr
              exact decide_eq_true (Classical.byContradiction fun ne => hno ⟨r, hr, ne⟩)
            have hle_lin : sumOverMat S K t
                (fun M => if gramZeroBool K (t + 1) D (updateCol M t col) then 1 else 0) ≤
                sumOverMat S K t (fun M =>
                  if allRangeBool t (fun i => decide (ip K (M i) (matVec K D col) = 0)) then 1 else 0) := by
              apply sumOverMat_le_local
              intro M
              by_cases hg : gramZeroBool K (t + 1) D (updateCol M t col) = true
              · have hall : allRangeBool t (fun i => decide (ip K (M i) (matVec K D col) = 0)) = true := by
                  apply (allRangeBool_iff ..).mpr
                  intro i hi
                  have hr := (allRangeBool_iff ..).mp hg i (by omega)
                  have hc := _root_.of_decide_eq_true ((allRangeBool_iff ..).mp hr t (by omega))
                  exact _root_.decide_eq_true (by simpa [updateCol, show i ≠ t by omega, quadForm, ip] using hc)
                simp [hg, hall]
              · simp [hg]
            rw [sumOverMat_prod_pred_local S K (fun v => decide (ip K v (matVec K D col) = 0)) t] at hle_lin
            have hcnt := countVec_linear_zero_le S hNodup K (matVec K D col) hex
            have hpow : (countVec S K (fun v => decide (ip K v (matVec K D col) = 0))) ^ t ≤
                m ^ ((K - 1) * t) := by
              rw [Nat.pow_mul]; exact Nat.pow_le_pow_left hcnt t
            have := Nat.le_trans hle_lin hpow
            omega
        have hrec : countGramZero S K (t + 1) D ≤
            m ^ (K - 2) * countGramZero S K t D + m ^ K * m ^ ((K - 1) * t) := by
          unfold countGramZero
          simp only [sumOverMat]
          have h1 := sumOverVec_le_local S K _ _ hstep_col
          rw [sumOverVec_add_local, sumOverVec_mul_right_local] at h1
          have hconst : sumOverVec S K (fun _ => m ^ ((K - 1) * t)) =
              m ^ K * m ^ ((K - 1) * t) := by
            have htot1 : sumOverVec S K (fun _ => 1) = m ^ K := countVec_total S K
            have hmul1 := sumOverVec_mul_right_local S K (fun _ => 1) (m ^ ((K - 1) * t))
            simpa [Nat.one_mul, htot1] using hmul1
          rw [hconst] at h1
          have hker_bd := countVec_kernel_minor2_le S hNodup K D hMinor
          exact Nat.le_trans h1 (Nat.add_le_add_right (Nat.mul_le_mul_right _ hker_bd) _)
        have hmul_rec : (m - 1) * countGramZero S K (t + 1) D ≤
            m ^ (K - 2) * ((m - 1) * countGramZero S K t D) +
            (m - 1) * (m ^ K * m ^ ((K - 1) * t)) := by
          calc (m - 1) * countGramZero S K (t + 1) D
              ≤ (m - 1) * (m ^ (K - 2) * countGramZero S K t D + m ^ K * m ^ ((K - 1) * t)) :=
                Nat.mul_le_mul_left _ hrec
            _ = m ^ (K - 2) * ((m - 1) * countGramZero S K t D) +
                (m - 1) * (m ^ K * m ^ ((K - 1) * t)) := by
                rw [Nat.mul_add]; congr 1; ac_rfl
        have hstep2 := Nat.mul_le_mul_left (m ^ (K - 2)) ih
        have hp1 : m ^ (K - 2) * ((m - 1) * m ^ ((K - 2) * t)) =
            (m - 1) * m ^ ((K - 2) * (t + 1)) := by
          rw [Nat.mul_succ, Nat.pow_add]; ac_rfl
        have hp2 : m ^ (K - 2) * (m ^ ((K - 2) * t + 2) * (m ^ t - 1)) =
            m ^ ((K - 2) * (t + 1) + 2) * (m ^ t - 1) := by
          have he : (K - 2) + ((K - 2) * t + 2) = (K - 2) * (t + 1) + 2 := by
            rw [Nat.mul_succ]; omega
          rw [← Nat.mul_assoc, ← Nat.pow_add, he]
        have hp3 : (m - 1) * (m ^ K * m ^ ((K - 1) * t)) =
            m ^ ((K - 2) * (t + 1) + 2) * ((m - 1) * m ^ t) := by
          have hk1 : K - 1 = (K - 2) + 1 := by omega
          have hexp : K + (K - 1) * t = ((K - 2) * (t + 1) + 2) + t := by
            rw [hk1, Nat.add_mul, Nat.one_mul, Nat.mul_succ]; omega
          rw [← Nat.pow_add, hexp, Nat.pow_add]
          ac_rfl
        have hgeom : (m ^ t - 1) + (m - 1) * m ^ t = m ^ (t + 1) - 1 := by
          have hprod : (m - 1) * m ^ t = m ^ (t + 1) - m ^ t := by
            rw [Nat.sub_mul, Nat.one_mul, Nat.pow_succ, Nat.mul_comm (m ^ t) m]
          rw [hprod]
          have hle_pow : m ^ t ≤ m ^ (t + 1) := by
            rw [Nat.pow_succ]; exact Nat.le_mul_of_pos_right _ hm_pos
          have h1 : 1 ≤ m ^ t := Nat.pow_pos hm_pos
          omega
        calc (m - 1) * countGramZero S K (t + 1) D
            ≤ m ^ (K - 2) * ((m - 1) * m ^ ((K - 2) * t) + m ^ ((K - 2) * t + 2) * (m ^ t - 1)) +
              (m - 1) * (m ^ K * m ^ ((K - 1) * t)) :=
              Nat.le_trans hmul_rec (Nat.add_le_add_right hstep2 _)
          _ = (m - 1) * m ^ ((K - 2) * (t + 1)) +
              (m ^ ((K - 2) * (t + 1) + 2) * (m ^ t - 1) +
               m ^ ((K - 2) * (t + 1) + 2) * ((m - 1) * m ^ t)) := by
              rw [Nat.mul_add, hp1, hp2, hp3, Nat.add_assoc]
          _ = (m - 1) * m ^ ((K - 2) * (t + 1)) +
              m ^ ((K - 2) * (t + 1) + 2) * (m ^ (t + 1) - 1) := by
              rw [← Nat.mul_add, hgeom]
    -- Now cancel `(m - 1)` from `(m - 1) * countGramZero * m^{tau - 1} ≤ (m - 1) * 2 * m^{K * tau}`
    apply Nat.le_of_mul_le_mul_left _ hm1_pos
    have hpow_k : (K - 2) * tau + 2 * tau = K * tau := by
      rw [← Nat.add_mul, show K - 2 + 2 = K by omega]
    have hscale : ((m - 1) + m ^ 2 * (m ^ tau - 1)) * m ^ (tau - 1) ≤
        2 * (m - 1) * m ^ (2 * tau) := by
      have hm2t : m ^ (2 * tau) = m ^ tau * m ^ tau := by rw [Nat.two_mul, Nat.pow_add]
      have hmt1 : m ^ tau = m * m ^ (tau - 1) := by
        have : tau = (tau - 1) + 1 := by omega
        conv => lhs; rw [this, Nat.pow_succ, Nat.mul_comm]
      have h2 : m ^ 2 * m ^ tau * m ^ (tau - 1) = m * m ^ (2 * tau) := by
        rw [hm2t, hmt1, Nat.pow_two]; ac_rfl
      have hsub_le : (m - 1) * m ^ (tau - 1) ≤ m ^ 2 * m ^ (tau - 1) :=
        Nat.mul_le_mul_right _ (by
          have : m ≤ m * m := Nat.le_mul_of_pos_right m hm_pos
          rw [Nat.pow_two]; omega)
      have hprod_sub : m ^ 2 * (m ^ tau - 1) * m ^ (tau - 1) =
          m * m ^ (2 * tau) - m ^ 2 * m ^ (tau - 1) := by
        rw [Nat.mul_sub, Nat.mul_one, Nat.sub_mul, h2]
      have hle_m : m * m ^ (2 * tau) ≤ 2 * (m - 1) * m ^ (2 * tau) :=
        Nat.mul_le_mul_right _ (by omega)
      have hterm_ge : m ^ 2 * m ^ (tau - 1) ≤ m * m ^ (2 * tau) := by
        rw [← h2]
        exact Nat.mul_le_mul_right _ (Nat.le_mul_of_pos_right _ (Nat.pow_pos hm_pos))
      rw [Nat.add_mul, hprod_sub]
      omega
    calc (m - 1) * (countGramZero S K tau D * m ^ (tau - 1))
        = ((m - 1) * countGramZero S K tau D) * m ^ (tau - 1) := by ac_rfl
      _ ≤ ((m - 1) * m ^ ((K - 2) * tau) + m ^ ((K - 2) * tau + 2) * (m ^ tau - 1)) *
            m ^ (tau - 1) := Nat.mul_le_mul_right _ (hnat tau)
      _ = m ^ ((K - 2) * tau) * (((m - 1) + m ^ 2 * (m ^ tau - 1)) * m ^ (tau - 1)) := by
          rw [Nat.pow_add, Nat.add_mul, Nat.add_mul, Nat.mul_add]
          congr 1 <;> ac_rfl
      _ ≤ m ^ ((K - 2) * tau) * (2 * (m - 1) * m ^ (2 * tau)) := Nat.mul_le_mul_left _ hscale
      _ = (m - 1) * (2 * (m ^ ((K - 2) * tau) * m ^ (2 * tau))) := by ac_rfl
      _ = (m - 1) * (2 * m ^ (K * tau)) := by rw [← Nat.pow_add, hpow_k]
  · -- Rank 1 nonsymmetric: `D p q * (uᵀ D v) = ⟨u, col q⟩ * ⟨v, row p⟩`
    have hall_minors : ∀ r1 r2 c1 c2, r1 < K → r2 < K → c1 < K → c2 < K →
        D r1 c1 * D r2 c2 = D r1 c2 * D r2 c1 := by
      intro r1 r2 c1 c2 hr1 hr2 hc1 hc2
      by_cases h : D r1 c1 * D r2 c2 - D r1 c2 * D r2 c1 = 0
      · omega
      · exact False.elim (hMinor ⟨r1, r2, c1, c2, hr1, hr2, hc1, hc2, h⟩)
    obtain ⟨p, hp, q, hq, hDpq⟩ := hNz
    have hk1 : 1 ≤ K := by omega
    have hfactor (u v : Vec) :
        D p q * quadForm K D u v = ip K u (fun r => D r q) * ip K v (fun c => D p c) := by
      unfold quadForm matVec ip
      rw [← PositiveConeGram.Extraction.sumR_mul_left_ext]
      have h1 : sumR K (fun r => D p q * (u r * sumR K (fun c => D r c * v c))) =
          sumR K (fun r => (u r * D r q) * sumR K (fun c => v c * D p c)) := by
        apply PositiveConeGram.Extraction.sumR_congr_ext
        intro r hr
        have hinner : D p q * sumR K (fun c => D r c * v c) =
            D r q * sumR K (fun c => v c * D p c) := by
          rw [← PositiveConeGram.Extraction.sumR_mul_left_ext,
              ← PositiveConeGram.Extraction.sumR_mul_left_ext]
          apply PositiveConeGram.Extraction.sumR_congr_ext
          intro c hc
          have hm := hall_minors p r q c hp hr hq hc
          calc D p q * (D r c * v c) = (D p q * D r c) * v c := by ac_rfl
            _ = (D p c * D r q) * v c := by rw [hm]
            _ = D r q * (v c * D p c) := by ac_rfl
        calc D p q * (u r * sumR K (fun c => D r c * v c))
            = u r * (D p q * sumR K (fun c => D r c * v c)) := Int.mul_left_comm ..
          _ = u r * (D r q * sumR K (fun c => v c * D p c)) := by rw [hinner]
          _ = (u r * D r q) * sumR K (fun c => v c * D p c) := by ac_rfl
      rw [h1, ← PositiveConeGram.Extraction.sumR_mul_right_ext]
    have hsplit (M : Nat → Vec) (hg : gramZeroBool K tau D M = true) :
        allRangeBool tau (fun i => decide (ip K (M i) (fun r => D r q) = 0)) = true ∨
        allRangeBool tau (fun j => decide (ip K (M j) (fun c => D p c) = 0)) = true := by
      by_cases hL : allRangeBool tau (fun i => decide (ip K (M i) (fun r => D r q) = 0)) = true
      · exact .inl hL
      · right
        have hex : ∃ i, i < tau ∧ ip K (M i) (fun r => D r q) ≠ 0 := by
          apply Classical.byContradiction
          intro hno
          apply hL
          apply (allRangeBool_iff ..).mpr
          intro i hi
          exact decide_eq_true (Classical.byContradiction fun ne => hno ⟨i, hi, ne⟩)
        obtain ⟨i0, hi0, hne0⟩ := hex
        apply (allRangeBool_iff ..).mpr
        intro j hj
        have hr := (allRangeBool_iff ..).mp hg i0 hi0
        have hc := _root_.of_decide_eq_true ((allRangeBool_iff ..).mp hr j hj)
        have hf := hfactor (M i0) (M j)
        rw [hc, Int.mul_zero] at hf
        exact decide_eq_true ((Int.mul_eq_zero.mp hf.symm).resolve_left hne0)
    have hcnt : countGramZero S K tau D ≤ 2 * m ^ ((K - 1) * tau) := by
      unfold countGramZero
      have h1 : sumOverMat S K tau (fun M => if gramZeroBool K tau D M then 1 else 0) ≤
          sumOverMat S K tau (fun M =>
            (if allRangeBool tau (fun i => decide (ip K (M i) (fun r => D r q) = 0)) then 1 else 0) +
            (if allRangeBool tau (fun j => decide (ip K (M j) (fun c => D p c) = 0)) then 1 else 0)) := by
        apply sumOverMat_le_local
        intro M
        by_cases hg : gramZeroBool K tau D M = true
        · rcases hsplit M hg with hL | hR
          · simp [hg, hL]
          · simp [hg, hR]
        · simp [hg]
      rw [sumOverMat_add_local,
        sumOverMat_prod_pred_local S K (fun v => decide (ip K v (fun r => D r q) = 0)) tau,
        sumOverMat_prod_pred_local S K (fun v => decide (ip K v (fun c => D p c) = 0)) tau] at h1
      have hcL := countVec_linear_zero_le S hNodup K (fun r => D r q) ⟨p, hp, hDpq⟩
      have hcR := countVec_linear_zero_le S hNodup K (fun c => D p c) ⟨q, hq, hDpq⟩
      have hpL : (countVec S K (fun v => decide (ip K v (fun r => D r q) = 0))) ^ tau ≤
          m ^ ((K - 1) * tau) := by rw [Nat.pow_mul]; exact Nat.pow_le_pow_left hcL tau
      have hpR : (countVec S K (fun v => decide (ip K v (fun c => D p c) = 0))) ^ tau ≤
          m ^ ((K - 1) * tau) := by rw [Nat.pow_mul]; exact Nat.pow_le_pow_left hcR tau
      omega
    have hpow_k1 : (K - 1) * tau + tau = K * tau := by
      have : (K - 1) * tau + 1 * tau = (K - 1 + 1) * tau := (Nat.add_mul ..).symm
      rw [Nat.one_mul] at this
      rw [this, Nat.sub_add_cancel hk1]
    have htau_le : m ^ (tau - 1) ≤ m ^ tau := Nat.pow_le_pow_right hm_pos (by omega)
    calc countGramZero S K tau D * m ^ (tau - 1)
        ≤ (2 * m ^ ((K - 1) * tau)) * m ^ tau := Nat.mul_le_mul hcnt htau_le
      _ = 2 * (m ^ ((K - 1) * tau) * m ^ tau) := by ac_rfl
      _ = 2 * m ^ (K * tau) := by rw [← Nat.pow_add, hpow_k1]

/-! ## 3-ring constant-term projection soundness & negacyclic adjoint tie (`Fable §3.1 S-1`) -/

/-- Exact dot product in `F = Fin P60` over `Fin n`. -/
def finDotF {n : Nat} (a b : Fin n → F) : F :=
  (List.finRange n).foldr (fun i acc => a i * b i + acc) 0

private theorem finDotF_extract {n : Nat} (a b : Fin n → F) (i0 : Fin n) :
    finDotF a b = a i0 * b i0 + finDotF a (fun j => if j = i0 then 0 else b j) := by
  have aux : ∀ l : List (Fin n), l.Nodup →
      l.foldr (fun i acc => a i * b i + acc) 0 =
        (if i0 ∈ l then a i0 * b i0 else 0) +
        l.foldr (fun i acc => a i * (if i = i0 then 0 else b i) + acc) 0 := by
    intro l
    induction l with
    | nil => intro _; simp [Semiring.add_zero]
    | cons x xs ih =>
      intro nd
      obtain ⟨hx, hnd⟩ := List.nodup_cons.mp nd
      simp only [List.foldr_cons, List.mem_cons]
      rw [ih hnd]
      by_cases heq : x = i0
      · subst x
        simp only [true_or, ↓reduceIte, hx, Semiring.mul_zero]
      · have hne : ¬(i0 = x) := fun h => heq h.symm
        simp only [hne, false_or, heq, ↓reduceIte]
        grind only
  have h := aux (List.finRange n) (List.nodup_finRange n)
  simpa [finDotF, List.mem_finRange] using h

private theorem finDotF_eq_zero_iff_pivot {n : Nat} (δ m : Fin n → F)
    (i0 : Fin n) (hδ : δ i0 ≠ 0) :
    finDotF δ m = 0 ↔
      m i0 = -(finDotF δ (fun j => if j = i0 then 0 else m j)) * invFq P60 (δ i0) := by
  have hinv := (invFq_spec P60 (by decide) (by decide) lucas60.2 (δ i0) hδ).1
  rw [finDotF_extract δ m i0]
  let rem := finDotF δ (fun j => if j = i0 then 0 else m j)
  change δ i0 * m i0 + rem = 0 ↔ m i0 = -rem * invFq P60 (δ i0)
  constructor
  · intro h
    have h1 : δ i0 * m i0 = -rem := by grind only
    have h2 : invFq P60 (δ i0) * (δ i0 * m i0) = invFq P60 (δ i0) * (-rem) :=
      congrArg (invFq P60 (δ i0) * ·) h1
    rw [← Semiring.mul_assoc, hinv, Semiring.one_mul] at h2
    grind only
  · intro hm
    rw [hm]
    have h1 : δ i0 * (-rem * invFq P60 (δ i0)) = -rem * (invFq P60 (δ i0) * δ i0) := by grind only
    rw [h1, hinv, Semiring.mul_one]
    grind only

/-- Negacyclic adjoint of a 64-coefficient vector `a : Fin 64 → F` in `R_60`
(`spliff-verify/src/terminal.rs:adjoint`): `r[0] = a[0]`, `r[64 - j] = -a[j]`. -/
def adjointRq (a : Fin 64 → F) : R60 :=
  fun k => if h : k.val = 0 then a 0 else -a ⟨64 - k.val, by have := k.isLt; omega⟩

private theorem sumFq_eq_foldr_range (n : Nat) (f : Nat → F) :
    sumFq P60 n f = ((List.range n).reverse.map f).foldr (· + ·) 0 := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [sumFq, List.range_succ, List.reverse_append, List.reverse_singleton,
      List.singleton_append, List.map_cons, List.foldr_cons, ih]
    grind only

private theorem foldr_perm_F {α : Type} {l₁ l₂ : List α} (hp : l₁.Perm l₂) (f : α → F) :
    l₁.foldr (fun x acc => f x + acc) 0 = l₂.foldr (fun x acc => f x + acc) 0 := by
  induction hp with
  | nil => rfl
  | cons x _ ih => simp only [List.foldr_cons, ih]
  | swap x y l => simp only [List.foldr_cons]; grind only
  | trans _ _ ih1 ih2 => exact ih1.trans ih2

private theorem coversGen {α : Type} [DecidableEq α] {l xs : List α} (nd : l.Nodup) (sub : l ⊆ xs)
    (len : l.length = xs.length) : xs.Perm l := by
  induction l generalizing xs with
  | nil =>
    have : xs = [] := List.eq_nil_of_length_eq_zero len.symm
    subst xs
    exact .nil
  | cons j l ih =>
    have hj : j ∈ xs := sub (by simp)
    obtain ⟨no, nd⟩ := List.nodup_cons.mp nd
    apply (List.perm_cons_erase hj).trans
    apply List.Perm.cons
    apply ih nd
    · intro i hi
      have ne : i ≠ j := by intro e; subst i; contradiction
      exact (List.mem_erase_of_ne ne).mpr (sub (by simp [hi]))
    · rw [List.length_erase_of_mem hj, ← len]
      simp

/-- **Exact negacyclic constant-term inner product**: for every `a, x : Fin 64 → F`,
the constant coefficient `(mulRq P60 64 (adjointRq a) x) 0` equals `finDotF a x`. -/
theorem negacyclic_adjoint_constant_term (a x : Fin 64 → F) :
    mulRq P60 64 (adjointRq a) x 0 = finDotF a x := by
  unfold mulRq finDotF
  rw [sumFq_eq_foldr_range]
  have hmap : ∀ i : Nat, i < 64 →
      (let j := if i ≤ (0 : Fin 64).val then (0 : Fin 64).val - i else (0 : Fin 64).val + 64 - i
       let term := adjointRq a ⟨i % 64, Nat.mod_lt _ (by decide)⟩ *
         x ⟨j % 64, Nat.mod_lt _ (by decide)⟩
       if i ≤ (0 : Fin 64).val then term else -term) =
      let k : Fin 64 := ⟨(64 - i) % 64, Nat.mod_lt _ (by decide)⟩
      a k * x k := by
    intro i hi
    simp only [Fin.val_zero]
    by_cases h0 : i = 0
    · subst h0
      simp [adjointRq]
    · have hle : ¬(i ≤ 0) := by omega
      have hmod_i : i % 64 = i := Nat.mod_eq_of_lt hi
      have hmod_j : (64 - i) % 64 = 64 - i := Nat.mod_eq_of_lt (by omega)
      simp only [hle, ↓reduceIte, Nat.zero_add, hmod_j]
      have hadj : adjointRq a ⟨i % 64, Nat.mod_lt _ (by decide)⟩ = -a ⟨64 - i, by omega⟩ := by
        unfold adjointRq
        simp [hmod_i, h0]
      rw [hadj]
      grind only
  let idxList : List (Fin 64) :=
    (List.range 64).reverse.map (fun i => (⟨(64 - i) % 64, Nat.mod_lt _ (by decide)⟩ : Fin 64))
  have hperm : idxList.Perm (List.finRange 64) := by
    have hnd : idxList.Nodup := by decide +kernel
    have hlen : idxList.length = (List.finRange 64).length := by decide +kernel
    have hsub : List.finRange 64 ⊆ idxList := by
      intro y _
      have hall : ∀ k : Fin 64, k ∈ idxList := by decide +kernel
      exact hall y
    exact coversGen (List.nodup_finRange 64) hsub hlen.symm
  have hfold_eq :
      ((List.range 64).reverse.map fun i =>
        let j := if i ≤ (0 : Fin 64).val then (0 : Fin 64).val - i else (0 : Fin 64).val + 64 - i
        let term := adjointRq a ⟨i % 64, Nat.mod_lt _ (by decide)⟩ *
          x ⟨j % 64, Nat.mod_lt _ (by decide)⟩
        if i ≤ (0 : Fin 64).val then term else -term).foldr (· + ·) 0 =
      ((List.range 64).reverse.map fun i =>
        let k : Fin 64 := ⟨(64 - i) % 64, Nat.mod_lt _ (by decide)⟩
        a k * x k).foldr (· + ·) 0 := by
    congr 1
    apply List.map_congr_left
    intro i hi
    exact hmap i (List.mem_range.mp (List.mem_reverse.mp hi))
  change ((List.range 64).reverse.map fun i =>
      let j := if i ≤ (0 : Fin 64).val then (0 : Fin 64).val - i else (0 : Fin 64).val + 64 - i
      let term := adjointRq a ⟨i % 64, Nat.mod_lt _ (by decide)⟩ *
        x ⟨j % 64, Nat.mod_lt _ (by decide)⟩
      if i ≤ (0 : Fin 64).val then term else -term).foldr (· + ·) 0 = _
  rw [hfold_eq]
  have hmap_fold : ∀ (l : List (Fin 64)),
      (l.map (fun k => a k * x k)).foldr (· + ·) 0 = l.foldr (fun k acc => a k * x k + acc) 0 := by
    intro l; induction l <;> simp [*]
  have hcomp : ((List.range 64).reverse.map fun i =>
        let k : Fin 64 := ⟨(64 - i) % 64, Nat.mod_lt _ (by decide)⟩
        a k * x k) = idxList.map (fun k => a k * x k) := by
    simp [idxList, List.map_map]
  rw [hcomp, hmap_fold]
  exact foldr_perm_F hperm (fun k => a k * x k)

/-- Kernel of `k` independent linear projections on `F^n` against a residual `δ : Fin n → F`. -/
abbrev MultiLinearKernel (k n : Nat) (δ : Fin n → F) :=
  { M : Fin k → Fin n → F // ∀ t : Fin k, finDotF δ (M t) = 0 }

private theorem frac_eqv_pow_cancel (q a b c : Nat) (hq : 0 < q) (hab : a + b = c) :
    Frac.eqv (Frac.ofDiv (q ^ a) (q ^ c)) (Frac.ofDiv 1 (q ^ b)) := by
  have h1 : 0 < q ^ c := Nat.pow_pos hq
  have h2 : 0 < q ^ b := Nat.pow_pos hq
  unfold Frac.eqv Frac.ofDiv
  rw [dite_eq_left h1, dite_eq_left h2]
  dsimp only
  rw [Nat.one_mul, ← Nat.pow_add, hab]

private theorem frac_inv_cube_lt_twoNeg179 (q : Nat) (hq : 7 * 2 ^ 57 ≤ q) :
    Frac.ofDiv 1 (q ^ 3) < Frac.twoNeg 179 := by
  have hpos : 0 < q := Nat.lt_of_lt_of_le (by decide : 0 < 7 * 2 ^ 57) hq
  have hpos3 : 0 < q ^ 3 := Nat.pow_pos hpos
  unfold Frac.ofDiv Frac.twoNeg
  rw [dite_eq_left hpos3, Frac.lt_def]
  dsimp only
  rw [Nat.one_mul, Nat.one_mul]
  have hcube : (7 * 2 ^ 57) ^ 3 ≤ q ^ 3 := Nat.pow_le_pow_left hq 3
  have hlt : 2 ^ 179 < (7 * 2 ^ 57) ^ 3 := by
    rw [Nat.mul_pow, ← Nat.pow_mul]
    have h179 : 2 ^ 179 = 256 * 2 ^ 171 := by
      rw [show (256 : Nat) = 2 ^ 8 by decide, ← Nat.pow_add]
    rw [h179]
    exact Nat.mul_lt_mul_of_pos_right (by decide : 256 < 7 ^ 3) (Nat.pow_pos (by decide))
  exact Nat.lt_of_lt_of_le hlt hcube

/-- **3-Ring Constant-Term Projection Soundness (`Fable §3.1 S-1`, LaBRADOR §5.2)**:
For ANY nonzero 24-coordinate `Slot8` residual `δ : Fin 24 → F` (`∃ i, δ i ≠ 0`),
the set of 3 independent random projections `M : Fin 3 → Fin 24 → F` that all fail
to detect `δ` (`∀ t : Fin 3, finDotF δ (M t) = 0`) is in **explicit bijection** with
`Fin 3 → Fin 23 → F` (cardinality `P60^69` out of `P60^72`), yielding exact failure
probability `1 / P60^3 < 2^{-179}` (closing the `1 / P60` single-projection gap). -/
theorem three_ring_constant_term_projection_sound (δ : Fin 24 → F) (hnz : ∃ i, δ i ≠ 0) :
    (∃ (fwd : MultiLinearKernel 3 24 δ → (Fin 3 → Fin 23 → F))
       (bwd : (Fin 3 → Fin 23 → F) → MultiLinearKernel 3 24 δ),
       (∀ x, bwd (fwd x) = x) ∧ (∀ y, fwd (bwd y) = y)) ∧
    Frac.eqv (Frac.ofDiv (P60 ^ (3 * 23)) (P60 ^ (3 * 24))) (Frac.ofDiv 1 (P60 ^ 3)) ∧
    Frac.ofDiv 1 (P60 ^ 3) < Frac.twoNeg 179 := by
  obtain ⟨i0, hδ⟩ := hnz
  let skip (j : Fin 23) : Fin 24 :=
    if h : j.val < i0.val then ⟨j.val, by omega⟩ else ⟨j.val + 1, by omega⟩
  have hskip_ne (j : Fin 23) : skip j ≠ i0 := by
    unfold skip
    split <;> intro eq <;> have h := congrArg Fin.val eq <;> dsimp only at h <;> omega
  let unskip (k : Fin 24) (hne : k ≠ i0) : Fin 23 :=
    if h : k.val < i0.val then ⟨k.val, by omega⟩ else ⟨k.val - 1, by
      have : k.val ≠ i0.val := fun e => hne (Fin.ext e)
      omega⟩
  have hskip_unskip (k : Fin 24) (hne : k ≠ i0) : skip (unskip k hne) = k := by
    have hval : k.val ≠ i0.val := fun e => hne (Fin.ext e)
    unfold skip unskip
    by_cases hlt : k.val < i0.val
    · simp [hlt]
    · have hge : ¬(k.val - 1 < i0.val) := by omega
      apply Fin.ext
      simp only [hlt, ↓reduceDIte, hge]
      omega
  have hunskip_skip (j : Fin 23) : unskip (skip j) (hskip_ne j) = j := by
    unfold skip unskip
    by_cases hlt : j.val < i0.val
    · simp [hlt]
    · have hge : ¬(j.val + 1 < i0.val) := by omega
      apply Fin.ext
      simp only [hlt, ↓reduceDIte, hge]
      omega
  let fwd : MultiLinearKernel 3 24 δ → (Fin 3 → Fin 23 → F) :=
    fun M t j => M.1 t (skip j)
  let fillRow (r : Fin 23 → F) : Fin 24 → F :=
    fun k =>
      if h : k = i0 then
        -(finDotF δ (fun j => if hj : j = i0 then 0 else r (unskip j hj))) * invFq P60 (δ i0)
      else r (unskip k h)
  have hfill_zero (r : Fin 23 → F) :
      (fun j => if j = i0 then 0 else fillRow r j) =
      (fun j => if hj : j = i0 then 0 else r (unskip j hj)) := by
    funext j
    by_cases hj : j = i0 <;> simp [fillRow, hj]
  have hfill_ker (r : Fin 23 → F) : finDotF δ (fillRow r) = 0 := by
    rw [finDotF_eq_zero_iff_pivot δ (fillRow r) i0 hδ, hfill_zero]
    simp [fillRow]
  let bwd : (Fin 3 → Fin 23 → F) → MultiLinearKernel 3 24 δ :=
    fun Y => ⟨fun t => fillRow (Y t), fun t => hfill_ker (Y t)⟩
  refine ⟨⟨fwd, bwd, ?_, ?_⟩, ?_, ?_⟩
  · intro M
    apply Subtype.ext
    funext t k
    by_cases hk : k = i0
    · subst k
      have hm := (finDotF_eq_zero_iff_pivot δ (M.1 t) i0 hδ).mp (M.2 t)
      change fillRow (fwd M t) i0 = M.1 t i0
      rw [hm]
      simp only [fillRow, ↓reduceDIte]
      apply congrArg (fun v => -v * invFq P60 (δ i0))
      apply congrArg (finDotF δ)
      funext j
      by_cases hj : j = i0
      · simp [hj]
      · simp [hj, fwd, hskip_unskip j hj]
    · change fillRow (fwd M t) k = M.1 t k
      simp only [fillRow, hk, ↓reduceDIte, fwd, hskip_unskip k hk]
  · intro Y
    funext t j
    change fillRow (Y t) (skip j) = Y t j
    simp only [fillRow, hskip_ne j, ↓reduceDIte, hunskip_skip j]
  · exact frac_eqv_pow_cancel P60 (3 * 23) 3 (3 * 24) (by decide) (by decide)
  · exact frac_inv_cube_lt_twoNeg179 P60 (by decide)

/-! ## `R_60` commutative ring laws and end-to-end composed `SPLF60` v0.3 soundness -/

private def packGen (z : F) (x : Slot.Double (Slot.Double.gen (Slot.Double.gen z))) :
    Tower2 P60 3 :=
  (((x.a.a.a, x.a.a.b), (x.a.b.a, x.a.b.b)), ((x.b.a.a, x.b.a.b), (x.b.b.a, x.b.b.b)))

private def unpackGen (z : F) (u : Tower2 P60 3) :
    Slot.Double (Slot.Double.gen (Slot.Double.gen z)) :=
  ⟨⟨⟨u.1.1.1, u.1.1.2⟩, ⟨u.1.2.1, u.1.2.2⟩⟩, ⟨⟨u.2.1.1, u.2.1.2⟩, ⟨u.2.2.1, u.2.2.2⟩⟩⟩

private theorem packGen_unpackGen (z : F) (u : Tower2 P60 3) :
    packGen z (unpackGen z u) = u := rfl

private theorem packGen_mul (z : F) (x y : Slot.Double (Slot.Double.gen (Slot.Double.gen z))) :
    packGen z (x * y) = towerMul P60 z 3 (packGen z x) (packGen z y) := by
  let p2 : Slot.Double z → Tower2 P60 1 := fun a => (a.a, a.b)
  let p4 : Slot.Double (Slot.Double.gen z) → Tower2 P60 2 := fun a => (p2 a.a, p2 a.b)
  have h2 (a b : Slot.Double z) : p2 (a * b) = towerMul P60 z 1 (p2 a) (p2 b) := rfl
  have a2 (a b : Slot.Double z) : p2 (a + b) = towerAdd P60 1 (p2 a) (p2 b) := rfl
  have y2 (a : Slot.Double z) : p2 (Slot.Double.gen z * a) = towerMulY P60 z 1 (p2 a) := by
    rw [Slot.Double.gen_mul]; rfl
  have h4 (a b : Slot.Double (Slot.Double.gen z)) :
      p4 (a * b) = towerMul P60 z 2 (p4 a) (p4 b) := by
    rw [Slot.Double.mul]; unfold p4; dsimp only; rw [a2, a2, y2, h2, h2, h2, h2]; rfl
  have a4 (a b : Slot.Double (Slot.Double.gen z)) :
      p4 (a + b) = towerAdd P60 2 (p4 a) (p4 b) := rfl
  have y4 (a : Slot.Double (Slot.Double.gen z)) :
      p4 (Slot.Double.gen (Slot.Double.gen z) * a) = towerMulY P60 z 2 (p4 a) := by
    rw [Slot.Double.gen_mul]; unfold p4; dsimp only; rw [y2]; rfl
  rw [Slot.Double.mul]
  change (p4 _, p4 _) = _
  rw [a4, a4, y4, h4, h4, h4, h4]
  rfl

private theorem towerMul_comm (z : F) (u v : Tower2 P60 3) :
    towerMul P60 z 3 u v = towerMul P60 z 3 v u := by
  have h := congrArg (packGen z) (CommSemiring.mul_comm (unpackGen z u) (unpackGen z v))
  simpa only [packGen_mul, packGen_unpackGen] using h

private theorem towerMul_assoc (z : F) (u v w : Tower2 P60 3) :
    towerMul P60 z 3 (towerMul P60 z 3 u v) w = towerMul P60 z 3 u (towerMul P60 z 3 v w) := by
  have h := congrArg (packGen z)
    (Semiring.mul_assoc (unpackGen z u) (unpackGen z v) (unpackGen z w))
  simpa only [packGen_mul, packGen_unpackGen] using h

private theorem mulRq_comm (a b : R60) : mulRq P60 64 a b = mulRq P60 64 b a := by
  have ⟨hleft, _, hmul, _⟩ := p60_eight_slot_splitting 3
  have hslot : rqToSlots P60 8 ZETA16 (mulRq P60 64 a b) =
      rqToSlots P60 8 ZETA16 (mulRq P60 64 b a) := by
    funext j
    have h1 : rqToSlots P60 8 ZETA16 (mulRq P60 64 a b) j =
        mulSlot P60 8 (root j) (rqToSlots P60 8 ZETA16 a j) (rqToSlots P60 8 ZETA16 b j) :=
      hmul a b j
    have h2 : rqToSlots P60 8 ZETA16 (mulRq P60 64 b a) j =
        mulSlot P60 8 (root j) (rqToSlots P60 8 ZETA16 b j) (rqToSlots P60 8 ZETA16 a j) :=
      hmul b a j
    have ⟨hTS, _⟩ := slotToTower_roundtrip P60 3
    have ⟨_, _, hTm⟩ := towerToSlot_mul_hom P60 (root j) 3
    let sa := slotToTower P60 3 (rqToSlots P60 8 ZETA16 a j)
    let sb := slotToTower P60 3 (rqToSlots P60 8 ZETA16 b j)
    have ha : rqToSlots P60 8 ZETA16 a j = towerToSlot P60 3 sa := (hTS _).symm
    have hb : rqToSlots P60 8 ZETA16 b j = towerToSlot P60 3 sb := (hTS _).symm
    calc rqToSlots P60 8 ZETA16 (mulRq P60 64 a b) j
        = mulSlot P60 8 (root j) (towerToSlot P60 3 sa) (towerToSlot P60 3 sb) := by
          rw [h1, ha, hb]
      _ = towerToSlot P60 3 (towerMul P60 (root j) 3 sa sb) := (hTm sa sb).symm
      _ = towerToSlot P60 3 (towerMul P60 (root j) 3 sb sa) := by rw [towerMul_comm]
      _ = mulSlot P60 8 (root j) (towerToSlot P60 3 sb) (towerToSlot P60 3 sa) := hTm sb sa
      _ = rqToSlots P60 8 ZETA16 (mulRq P60 64 b a) j := by rw [← ha, ← hb, ← h2]
  exact (hleft (mulRq P60 64 a b)).symm.trans
    ((congrArg (slotsToRq P60 8 ZETA16) hslot).trans (hleft (mulRq P60 64 b a)))

private theorem mulRq_assoc (a b c : R60) :
    mulRq P60 64 (mulRq P60 64 a b) c = mulRq P60 64 a (mulRq P60 64 b c) := by
  have ⟨hleft, _, hmul, _⟩ := p60_eight_slot_splitting 3
  have hslot : rqToSlots P60 8 ZETA16 (mulRq P60 64 (mulRq P60 64 a b) c) =
      rqToSlots P60 8 ZETA16 (mulRq P60 64 a (mulRq P60 64 b c)) := by
    funext j
    have h1 : rqToSlots P60 8 ZETA16 (mulRq P60 64 (mulRq P60 64 a b) c) j =
        mulSlot P60 8 (root j)
          (mulSlot P60 8 (root j) (rqToSlots P60 8 ZETA16 a j) (rqToSlots P60 8 ZETA16 b j))
          (rqToSlots P60 8 ZETA16 c j) := by
      have hm1 := hmul (mulRq P60 64 a b) c j
      have hm2 := hmul a b j
      exact hm1.trans (congrArg (fun u => mulSlot P60 8 (root j) u (rqToSlots P60 8 ZETA16 c j)) hm2)
    have h2 : rqToSlots P60 8 ZETA16 (mulRq P60 64 a (mulRq P60 64 b c)) j =
        mulSlot P60 8 (root j)
          (rqToSlots P60 8 ZETA16 a j)
          (mulSlot P60 8 (root j) (rqToSlots P60 8 ZETA16 b j) (rqToSlots P60 8 ZETA16 c j)) := by
      have hm1 := hmul a (mulRq P60 64 b c) j
      have hm2 := hmul b c j
      exact hm1.trans (congrArg (mulSlot P60 8 (root j) (rqToSlots P60 8 ZETA16 a j)) hm2)
    have ⟨hTS, _⟩ := slotToTower_roundtrip P60 3
    have ⟨_, _, hTm⟩ := towerToSlot_mul_hom P60 (root j) 3
    let sa := slotToTower P60 3 (rqToSlots P60 8 ZETA16 a j)
    let sb := slotToTower P60 3 (rqToSlots P60 8 ZETA16 b j)
    let sc := slotToTower P60 3 (rqToSlots P60 8 ZETA16 c j)
    have ha : rqToSlots P60 8 ZETA16 a j = towerToSlot P60 3 sa := (hTS _).symm
    have hb : rqToSlots P60 8 ZETA16 b j = towerToSlot P60 3 sb := (hTS _).symm
    have hc : rqToSlots P60 8 ZETA16 c j = towerToSlot P60 3 sc := (hTS _).symm
    calc rqToSlots P60 8 ZETA16 (mulRq P60 64 (mulRq P60 64 a b) c) j
        = mulSlot P60 8 (root j)
            (mulSlot P60 8 (root j) (towerToSlot P60 3 sa) (towerToSlot P60 3 sb))
            (towerToSlot P60 3 sc) := by rw [h1, ha, hb, hc]
      _ = mulSlot P60 8 (root j) (towerToSlot P60 3 (towerMul P60 (root j) 3 sa sb))
            (towerToSlot P60 3 sc) := by rw [← hTm sa sb]
      _ = towerToSlot P60 3 (towerMul P60 (root j) 3 (towerMul P60 (root j) 3 sa sb) sc) :=
          (hTm _ sc).symm
      _ = towerToSlot P60 3 (towerMul P60 (root j) 3 sa (towerMul P60 (root j) 3 sb sc)) := by
          rw [towerMul_assoc]
      _ = mulSlot P60 8 (root j) (towerToSlot P60 3 sa)
            (towerToSlot P60 3 (towerMul P60 (root j) 3 sb sc)) := hTm sa _
      _ = mulSlot P60 8 (root j) (towerToSlot P60 3 sa)
            (mulSlot P60 8 (root j) (towerToSlot P60 3 sb) (towerToSlot P60 3 sc)) := by
          rw [hTm sb sc]
      _ = rqToSlots P60 8 ZETA16 (mulRq P60 64 a (mulRq P60 64 b c)) j := by
          rw [← ha, ← hb, ← hc, ← h2]
  exact (hleft (mulRq P60 64 (mulRq P60 64 a b) c)).symm.trans
    ((congrArg (slotsToRq P60 8 ZETA16) hslot).trans (hleft (mulRq P60 64 a (mulRq P60 64 b c))))

private theorem mulRq_one_left (x : R60) : mulRq P60 64 (oneRq P60 64) x = x := by
  funext k
  unfold mulRq oneRq
  rw [sumFq_eq_foldr_range]
  have h1 : ∀ l : List Nat, l.Nodup → (∀ i ∈ l, i < 64) →
      (l.map fun i =>
        let j := if i ≤ k.val then k.val - i else k.val + 64 - i
        let term := (if i % 64 = 0 then (1 : F) else 0) * x ⟨j % 64, Nat.mod_lt _ (by decide)⟩
        if i ≤ k.val then term else -term).foldr (· + ·) 0 =
      if 0 ∈ l then x k else 0 := by
    intro l
    induction l with
    | nil => intros; rfl
    | cons i ls ih =>
      intro nd hlt
      obtain ⟨hni, hnd⟩ := List.nodup_cons.mp nd
      simp only [List.map_cons, List.foldr_cons, List.mem_cons]
      rw [ih hnd (fun y hy => hlt y (.tail _ hy))]
      have hi : i < 64 := hlt i (.head _)
      by_cases hi0 : i = 0
      · subst i
        simp [hni, Nat.mod_eq_of_lt k.isLt, Semiring.one_mul, Semiring.add_zero]
      · have hmod : i % 64 ≠ 0 := by rw [Nat.mod_eq_of_lt hi]; exact hi0
        have hne : ¬(0 = i) := fun e => hi0 e.symm
        simp only [hmod, ↓reduceIte, Semiring.zero_mul, hne, false_or]
        split <;> grind only
  have hnd64 : (List.range 64).reverse.Nodup := by decide +kernel
  have hrev := h1 (List.range 64).reverse hnd64
    (fun i hi => List.mem_range.mp (List.mem_reverse.mp hi))
  rw [hrev]
  have h0 : 0 ∈ (List.range 64).reverse := by decide +kernel
  simp [h0]

private theorem mulRq_add_right (a x y : R60) :
    mulRq P60 64 a (fun k => x k + y k) = fun k => mulRq P60 64 a x k + mulRq P60 64 a y k := by
  funext k
  unfold mulRq
  rw [← sumFq_add]
  apply congrArg (sumFq P60 64)
  funext i
  dsimp only
  split <;> grind only

private theorem mulRq_sub_right (a x y : R60) :
    mulRq P60 64 a (fun k => x k - y k) = fun k => mulRq P60 64 a x k - mulRq P60 64 a y k := by
  have h := mulRq_add_right a (fun k => x k - y k) y
  have hxy : (fun k => (x k - y k) + y k) = x := funext fun k => by grind only
  rw [hxy] at h
  funext k
  have hk := congrFun h k
  grind only

/-- Ring-vector inner product in `R_60` over `Fin width`. -/
def dotR60 {width : Nat} (row x : Fin width → R60) : R60 :=
  fun k => (List.finRange width).foldr (fun col acc => mulRq P60 64 (row col) (x col) k + acc) 0

private theorem dotR60_sub {width : Nat} (row x y : Fin width → R60) :
    dotR60 row (fun col k => x col k - y col k) =
      fun k => dotR60 row x k - dotR60 row y k := by
  funext k
  unfold dotR60
  have aux : ∀ l : List (Fin width),
      l.foldr (fun col acc => mulRq P60 64 (row col) (fun j => x col j - y col j) k + acc) (0 : F) =
      l.foldr (fun col acc => mulRq P60 64 (row col) (x col) k + acc) (0 : F) -
      l.foldr (fun col acc => mulRq P60 64 (row col) (y col) k + acc) (0 : F) := by
    intro l
    induction l with
    | nil => simp only [List.foldr_nil]; decide
    | cons col ls ih =>
      rw [List.foldr_cons, List.foldr_cons, List.foldr_cons, ih, mulRq_sub_right]
      grind only
  exact aux (List.finRange width)

private theorem dotR60_scale {width : Nat} (s : R60) (row x : Fin width → R60) :
    dotR60 row (fun col => mulRq P60 64 s (x col)) = mulRq P60 64 s (dotR60 row x) := by
  have aux : ∀ l : List (Fin width),
      (fun k => l.foldr (fun col acc => mulRq P60 64 (row col) (mulRq P60 64 s (x col)) k + acc) (0 : F)) =
      mulRq P60 64 s (fun k => l.foldr (fun col acc => mulRq P60 64 (row col) (x col) k + acc) (0 : F)) := by
    intro l
    induction l with
    | nil =>
      funext k
      change (0 : F) = mulRq P60 64 s (fun _ => (0 : F)) k
      unfold mulRq
      have hz : ∀ n, sumFq P60 n (fun _ => (0 : F)) = 0 := by
        intro n; induction n with
        | zero => rfl
        | succ n ihn => rw [sumFq, ihn]; decide
      have h0 : (fun i =>
          let j := if i ≤ k.val then k.val - i else k.val + 64 - i
          let term := s ⟨i % 64, Nat.mod_lt _ (by decide)⟩ * (0 : F)
          if i ≤ k.val then term else -term) = (fun _ => (0 : F)) := by
        funext i
        dsimp only
        rw [Semiring.mul_zero]
        split
        · rfl
        · decide
      rw [h0, hz]
    | cons col ls ih =>
      simp only [List.foldr_cons]
      rw [mulRq_add_right, ← ih]
      funext k
      have hcomm : mulRq P60 64 (row col) (mulRq P60 64 s (x col)) =
          mulRq P60 64 s (mulRq P60 64 (row col) (x col)) := by
        rw [← mulRq_assoc, mulRq_comm (row col) s, mulRq_assoc]
      rw [hcomm]
  exact aux (List.finRange width)

/-- Pad a 24-coordinate `Slot8` projection vector into a 64-coefficient `R_60` vector. -/
def pad64 (v : Fin 24 → F) : Fin 64 → F :=
  fun k => if h : k.val < 24 then v ⟨k.val, h⟩ else 0

/-- Public statement and witness data for the composed `SPLF60` v0.3 protocol:
global cross-table positive-cone Gram blocks, `(V8)` linear one-hot + `d = 1` Shout ROM,
8-byte virtual carry arithmetic, Hotwire cycle coverage, shared-`B4` cross-table pre-fold
with no-wrap `B4 -> PM60` quotient, 3-ring masked constant-term tie projection, and
two-fork Whiteout Mod-4 terminal opening in `R_60`. -/
structure Splf60V03Instance where
  L : Nat
  M : Nat
  N_lut : Nat
  W_cyc : Nat
  T_cyc : Nat
  rank : Nat
  width : Nat
  -- Global cross-table Gram blocks & `(V8)` linear Shout table
  blocks : List (List Int)
  e : Fin N_lut → Int
  lut : Fin N_lut → Int
  -- 64-bit virtual byte-carry arithmetic
  aByte : Nat → Int
  bByte : Nat → Int
  sByte : Nat → Int
  cOut : Int
  -- Hotwire cycle trace
  cycles : List Nat
  -- Shared-`B4` cross-table pre-fold & `PM60` bridge quotient
  p : Fin 4096 → Int
  A_b4 : Fin 4096 → Fin M → Int
  Z_b4 : Fin L → Fin M → Int
  C_b4 : Fin L → Fin 4096 → Int
  γ : Fin L → Int
  qClaim : Fin 4096 → Int
  -- Two-fork Whiteout Mod-4 terminal in `R_60`
  A_term : Fin rank → Fin width → R60
  T_term : Fin rank → R60
  w_term : Fin rank → R60
  c₁ : PM.Poly
  c₂ : PM.Poly
  z₁ : Fin width → R60
  z₂ : Fin width → R60
  -- 3-ring masked constant-term ties
  mix : Fin 3 → Fin 24 → F
  x_tie : R60
  tieMask : Fin 3 → Spliff.ZK.LinearTail
  rhs : Fin 3 → F

/-- All concrete verifier checks across every layer of `SPLF60` v0.3. -/
structure Splf60V03Verified (inst : Splf60V03Instance) : Prop where
  -- (1) Global cross-table positive-cone Gram diagonal check
  gramDiag : (inst.blocks.map sqNorm).sum = (inst.blocks.map List.sum).sum
  -- (2) `(V8)` one-hot wires sit inside the checked global blocks and sum to 1
  onehotInBlocks : ∀ i, ∃ v ∈ inst.blocks, inst.e i ∈ v
  onehotSum : ((List.finRange inst.N_lut).map inst.e).sum = 1
  -- (3) 64-bit virtual byte-carry packed equation
  aBytes : Bytes 8 inst.aByte
  bBytes : Bytes 8 inst.bByte
  sBytes : Bytes 8 inst.sByte
  add64Eq : packed 8 inst.aByte + packed 8 inst.bByte = packed 8 inst.sByte + 2 ^ 64 * inst.cOut
  -- (4) Hotwire prefix coverage on `T_cyc ≤ 2^{W_cyc}`
  cycBound : inst.T_cyc ≤ 2 ^ inst.W_cyc
  cycLen : inst.cycles.length = inst.T_cyc
  cycMass : ∀ r : List E, r.length = inst.W_cyc →
    cycleMass inst.cycles r = ltPrefix inst.T_cyc r
  -- (5) Shared-`B4` pre-fold parameters & `PM60` no-wrap quotient congruence
  mBound : inst.M ≤ 65536
  primes : ∀ j, inst.p j = 2013265921 ∨ inst.p j = 2130706433
  aBound : ∀ j m, (inst.A_b4 j m).natAbs < inst.p j
  zBound : ∀ l m, (inst.Z_b4 l m).natAbs ≤ 255
  b4Commit : ∀ l j, (finSum fun m => inst.A_b4 j m * inst.Z_b4 l m) % inst.p j =
    inst.C_b4 l j % inst.p j
  gammaBound : finSum (fun l => ((inst.γ l).natAbs : Int)) ≤ 8
  qBound : ∀ j, (inst.qClaim j).natAbs ≤ 2 ^ 27
  pm60Congr : ∀ j,
    ((finSum fun m => inst.A_b4 j m * prefold inst.γ inst.Z_b4 m) -
      (finSum fun l => inst.γ l * inst.C_b4 l j) % inst.p j) % (P60 : Int) =
    (inst.p j * inst.qClaim j) % (P60 : Int)
  -- (6) Whiteout Mod-4 bounded lifts with distinct mod-4 labels & two accepting terminal forks
  c1Bound : ∀ i, (inst.c₁ i).natAbs ≤ 31
  c2Bound : ∀ i, (inst.c₂ i).natAbs ≤ 31
  mod4Distinct : ∃ i, inst.c₁ i % 4 ≠ inst.c₂ i % 4
  fork1 : ∀ r : Fin inst.rank, ∀ k : Fin 64,
    dotR60 (inst.A_term r) inst.z₁ k =
      inst.w_term r k + mulRq P60 64 (intToRq P60 64 inst.c₁) (inst.T_term r) k
  fork2 : ∀ r : Fin inst.rank, ∀ k : Fin 64,
    dotR60 (inst.A_term r) inst.z₂ k =
      inst.w_term r k + mulRq P60 64 (intToRq P60 64 inst.c₂) (inst.T_term r) k
  -- (7) 3-ring masked constant-term tie checks
  tieConstant : ∀ t : Fin 3,
    Spliff.ZK.maskedTie (mulRq P60 64 (adjointRq (pad64 (inst.mix t))) inst.x_tie)
      (inst.tieMask t) 0 = inst.rhs t

/-- **End-to-End Composed `SPLF60` v0.3 Knowledge-Soundness & Zero-Knowledge Theorem**:
Composes every active layer of the unified `SPLF60` v0.3 verifier into one theorem:
1. Global cross-table positive-cone Gram bitness (`shared_gram_diagonal_iff`),
2. `(V8)` strict `ℤ` one-hotness (`z_onehot_linear_iff`) and exact `d = 1` linear
   `Shout` lookup (`shout_one_chunk_linear`),
3. Exact 8-byte virtual carry chain (`virtual_byte_carry_add64_iff`),
4. Exact non-power-of-two `Hotwire` cycle permutation (`hotwire_cycle_permutation_iff`),
5. Exact no-wrap `B4 -> PM60` integer quotient & residue agreement across all 4,096
   image coordinates (`shared_b4_cross_table_prefold_sound`),
6. Constructive Whiteout Mod-4 two-fork extraction in `R_60` (`mod4_lift_unit_diff`):
   extracts `x_ext` satisfying `A_term · x_ext = T_term` over `R_60`,
7. 3-ring `Slot8 -> F_{P60}^3` projection soundness (`< 2^{-179}`) together with
   exact constant-term preservation and bijective `OnePreimage` zero-knowledge
   hiding of all 63 non-constant coefficients of each tie ring. -/
theorem spliff_v03_unified_composed_soundness (inst : Splf60V03Instance)
    (hv : Splf60V03Verified inst) :
    let zFold := prefold inst.γ inst.Z_b4
    let cFold := fun j => (finSum fun l => inst.γ l * inst.C_b4 l j) % inst.p j
    let dFold := fun j => finSum fun m => inst.A_b4 j m * zFold m
    let δc := fun i => inst.c₁ i - inst.c₂ i
    let fDiff := intToRq P60 64 δc
    let uInv := invRq P60 3 ZETA16 fDiff
    let xExt : Fin inst.width → R60 :=
      fun col => mulRq P60 64 uInv (fun k => inst.z₁ col k - inst.z₂ col k)
    -- (1) Global cross-table Booleanity
    (∀ v ∈ inst.blocks, ∀ x ∈ v, x = 0 ∨ x = 1) ∧
    -- (2) Strict `(V8)` one-hotness and exact `d = 1` Shout lookup
    (∃ y : Fin inst.N_lut,
      (inst.e y = 1 ∧ ∀ i, i ≠ y → inst.e i = 0) ∧
      ((List.finRange inst.N_lut).map (fun i => inst.lut i * inst.e i)).sum = inst.lut y) ∧
    -- (3) Exact 8-byte carry chain
    (∃ c, CarryChain 8 inst.aByte inst.bByte inst.sByte c ∧ c 8 = inst.cOut) ∧
    -- (4) Exact non-power-of-two Hotwire cycle permutation
    inst.cycles.Perm (List.range inst.T_cyc) ∧
    -- (5) Exact zero-wrap `B4 -> PM60` integer quotient & residue equality
    (∀ j : Fin 4096,
      (dFold j - cFold j).natAbs < P60 / 2 ∧
      dFold j - cFold j = inst.p j * inst.qClaim j ∧
      dFold j % inst.p j = cFold j) ∧
    -- (6) Whiteout Mod-4 unit invertibility AND constructive `R_60` witness extraction
    (mulRq P60 64 fDiff uInv = oneRq P60 64 ∧
     mulRq P60 64 uInv fDiff = oneRq P60 64 ∧
     ∀ r : Fin inst.rank, dotR60 (inst.A_term r) xExt = inst.T_term r) ∧
    -- (7) 3-ring constant-term projection soundness (`< 2^{-179}`) & non-constant tie hiding
    ((∀ δ : Fin 24 → F, (∃ i, δ i ≠ 0) →
        (∃ (fwd : MultiLinearKernel 3 24 δ → (Fin 3 → Fin 23 → F))
           (bwd : (Fin 3 → Fin 23 → F) → MultiLinearKernel 3 24 δ),
           (∀ x, bwd (fwd x) = x) ∧ (∀ y, fwd (bwd y) = y)) ∧
        Frac.ofDiv 1 (P60 ^ 3) < Frac.twoNeg 179) ∧
     ∀ t : Fin 3,
       finDotF (pad64 (inst.mix t)) inst.x_tie = inst.rhs t ∧
       PositiveConeGram.Gadgets.OnePreimage (fun m : Spliff.ZK.LinearTail =>
         fun j : Fin 63 =>
           Spliff.ZK.maskedTie (mulRq P60 64 (adjointRq (pad64 (inst.mix t))) inst.x_tie)
             m j.succ)) := by
  intro zFold cFold dFold δc fDiff uInv xExt
  -- (1) Global cross-table Booleanity
  have hbits : ∀ v ∈ inst.blocks, ∀ x ∈ v, x = 0 ∨ x = 1 :=
    (shared_gram_diagonal_iff inst.blocks).mp hv.gramDiag
  -- (2) Derive `e` Booleanity from global Gram blocks, then compose `(V8)` one-hot + Shout
  have heBits : ∀ i, inst.e i = 0 ∨ inst.e i = 1 := by
    intro i
    obtain ⟨v, hvMem, heMem⟩ := hv.onehotInBlocks i
    exact hbits v hvMem (inst.e i) heMem
  obtain ⟨y, hyOne, hyUniq⟩ := (z_onehot_linear_iff inst.e heBits).mp hv.onehotSum
  obtain ⟨y', hy'1, hy'Lookup⟩ := shout_one_chunk_linear inst.lut inst.e heBits hv.onehotSum
  have hyEq : y' = y := by
    apply Classical.byContradiction
    intro hne
    have := hyOne.2 y' hne
    omega
  subst hyEq
  -- (3) Exact 8-byte carry chain
  have hcarry : ∃ c, CarryChain 8 inst.aByte inst.bByte inst.sByte c ∧ c 8 = inst.cOut :=
    (virtual_byte_carry_add64_iff inst.aByte inst.bByte inst.sByte hv.aBytes hv.bBytes hv.sBytes
      inst.cOut).mpr hv.add64Eq
  -- (4) Hotwire cycle permutation
  have hcyc : inst.cycles.Perm (List.range inst.T_cyc) :=
    (hotwire_cycle_permutation_iff hv.cycBound inst.cycles hv.cycLen).mp hv.cycMass
  -- (5) Shared-B4 pre-fold & no-wrap PM60 quotient
  obtain ⟨_, Q, hQ⟩ := shared_b4_cross_table_prefold_sound hv.mBound inst.p hv.primes
    inst.A_b4 hv.aBound inst.Z_b4 hv.zBound inst.C_b4 hv.b4Commit inst.γ hv.gammaBound
  have hb4 : ∀ j : Fin 4096,
      (dFold j - cFold j).natAbs < P60 / 2 ∧
      dFold j - cFold j = inst.p j * inst.qClaim j ∧
      dFold j % inst.p j = cFold j := by
    intro j
    obtain ⟨_, hdiff, _, hexact, hres, huniq⟩ := hQ j
    have hqEq : inst.qClaim j = Q j := (huniq (inst.qClaim j) (hv.qBound j)).2 (hv.pm60Congr j)
    exact ⟨hdiff, hqEq ▸ hexact, hres⟩
  -- (6) Whiteout Mod-4 unit invertibility + constructive R_60 extraction
  obtain ⟨_, hfu, huf⟩ := mod4_lift_unit_diff inst.c₁ inst.c₂ hv.c1Bound hv.c2Bound hv.mod4Distinct
  have hExtract : ∀ r : Fin inst.rank, dotR60 (inst.A_term r) xExt = inst.T_term r := by
    intro r
    have hsub : dotR60 (inst.A_term r) (fun col k => inst.z₁ col k - inst.z₂ col k) =
        mulRq P60 64 fDiff (inst.T_term r) := by
      rw [dotR60_sub]
      funext k
      rw [hv.fork1 r k, hv.fork2 r k, mulDiff inst.c₁ inst.c₂ (inst.T_term r) k]
      grind only
    change dotR60 (inst.A_term r) (fun col => mulRq P60 64 uInv (fun k => inst.z₁ col k - inst.z₂ col k)) = _
    rw [dotR60_scale, hsub, ← mulRq_assoc, huf, mulRq_one_left]
  -- (7) 3-ring constant-term projection soundness & zero-ct masking
  refine ⟨hbits, ⟨y', hyOne, hy'Lookup⟩, hcarry, hcyc, hb4, ⟨hfu, huf, hExtract⟩, ?_, ?_⟩
  · intro δ hnz
    obtain ⟨hbij, _, hlt⟩ := three_ring_constant_term_projection_sound δ hnz
    exact ⟨hbij, hlt⟩
  · intro t
    have hzk := Spliff.ZK.linear_tie_zero_ct_mask_hides_nonconstant
      (mulRq P60 64 (adjointRq (pad64 (inst.mix t))) inst.x_tie)
    refine ⟨?_, hzk.2⟩
    have hct := (hzk.1 (inst.tieMask t)).2
    have htie := hv.tieConstant t
    rw [hct, negacyclic_adjoint_constant_term] at htie
    exact htie

/-! ## Lean-to-Rust Alignment Upgrades (Cold-Eyes Audit Lens 4)

Four formal-to-Rust theorems closing the remaining model gaps between Lean 4.37.1
and the live `spliff-verify` / `spliff-core` crates:
1. `spliff_v03_linked_end_to_end_soundness`: True cross-layer linked `SPLF60` v0.3
   theorem tying Stage-1 `W` -> `blocks` -> `Z_b4 = W · Alpha` -> `B4 -> PM60` quotient
   -> SHUTTLE `CompressT` (`T = 2^{18} T_1 + T_0`, `|T_0| ≤ 2^{17}`) + `use_hint`
   2-fork extraction `(xExt, eExt)` -> 3-ring masked constant-term ties directly on `xExt`.
2. `spectral_norm_unit_in_R60`: Pure-integer degree-8 norm bound `norm8Int a ≤ (sq8 a)^4`,
   exact `180^8 < P60 < 181^8` boundary, and two-sided unit invertibility in `R_60` for
   every nonzero `g` with `∀ r, norm8Int (slice r) < P60` (in particular `||g||_2 ≤ 180`,
   covering `63 < ||g||_∞ ≤ 126`).
3. `kronecker_bin1_fractional_clearing`: Exact 2-level Kronecker `Bin1^{(2)}`
   (`J_2 (I_blocks ⊗ J_1)`, matching `spliff-verify/src/links/bin1.rs`) fractional
   clearing bound `≤ 2^{-R_1} + 2^{-R_2}` (`2^{-255}` at `R_1 = R_2 = 256`, zero CLT).
4. `two_column_hop_three_fork_sound`: 2-column `hop::fold` (`spliff-verify/src/hop.rs`)
   3-fork Vandermonde quadratic extraction recovering `D = L_0 x_0 + L_1 x_1`,
   `E_0 = L_1 x_0`, `E_2 = L_0 x_1`, plus 2-fork commitment extraction `A x_0 = T_0 ∧ A x_1 = T_1`. -/

local macro:max "paper% " n:ident : term =>
  pure (Lean.mkIdentFrom n (Lean.mkPrivateNameCore `Spliff.PaperProofs
    (`Spliff.PaperProofs ++ n.getId)))

/-! ### 1. Cross-Layer Linked `SPLF60` v0.3 + SHUTTLE `CompressT` + `use_hint` Extraction -/

private theorem mulRq_add_left (a b x : R60) :
    mulRq P60 64 (fun k => a k + b k) x = fun k => mulRq P60 64 a x k + mulRq P60 64 b x k := by
  rw [mulRq_comm, mulRq_add_right, mulRq_comm x a, mulRq_comm x b]

private theorem mulRq_sub_left (a b x : R60) :
    mulRq P60 64 (fun k => a k - b k) x = fun k => mulRq P60 64 a x k - mulRq P60 64 b x k := by
  rw [mulRq_comm, mulRq_sub_right, mulRq_comm x a, mulRq_comm x b]

private theorem mulRq_zero_right (a : R60) : mulRq P60 64 a (zeroRq P60 64) = zeroRq P60 64 := by
  funext k
  unfold mulRq zeroRq
  have hz : ∀ n, sumFq P60 n (fun _ => (0 : F)) = 0 := by
    intro n; induction n with
    | zero => rfl
    | succ n ih => rw [sumFq, ih]; decide
  have hfun : (fun i =>
      let j := if i ≤ k.val then k.val - i else k.val + 64 - i
      let term := a ⟨i % 64, Nat.mod_lt _ (by decide)⟩ * (0 : F)
      if i ≤ k.val then term else -term) = (fun _ => (0 : F)) := by
    funext i; dsimp only; rw [Semiring.mul_zero]; split
    · rfl
    · decide
  rw [hfun, hz]

private theorem dotR60_add {width : Nat} (row x y : Fin width → R60) :
    dotR60 row (fun col k => x col k + y col k) =
      fun k => dotR60 row x k + dotR60 row y k := by
  funext k
  unfold dotR60
  have aux : ∀ l : List (Fin width),
      l.foldr (fun col acc => mulRq P60 64 (row col) (fun j => x col j + y col j) k + acc) (0 : F) =
      l.foldr (fun col acc => mulRq P60 64 (row col) (x col) k + acc) (0 : F) +
      l.foldr (fun col acc => mulRq P60 64 (row col) (y col) k + acc) (0 : F) := by
    intro l
    induction l with
    | nil => simp only [List.foldr_nil]; decide
    | cons col ls ih =>
      rw [List.foldr_cons, List.foldr_cons, List.foldr_cons, ih, mulRq_add_right]
      grind only
  exact aux (List.finRange width)

private theorem dotR60_add_row {width : Nat} (row₁ row₂ x : Fin width → R60) :
    dotR60 (fun col k => row₁ col k + row₂ col k) x =
      fun k => dotR60 row₁ x k + dotR60 row₂ x k := by
  funext k
  unfold dotR60
  have aux : ∀ l : List (Fin width),
      l.foldr (fun col acc => mulRq P60 64 (fun j => row₁ col j + row₂ col j) (x col) k + acc) (0 : F) =
      l.foldr (fun col acc => mulRq P60 64 (row₁ col) (x col) k + acc) (0 : F) +
      l.foldr (fun col acc => mulRq P60 64 (row₂ col) (x col) k + acc) (0 : F) := by
    intro l
    induction l with
    | nil => simp only [List.foldr_nil]; decide
    | cons col ls ih =>
      rw [List.foldr_cons, List.foldr_cons, List.foldr_cons, ih, mulRq_add_left]
      grind only
  exact aux (List.finRange width)

private theorem dotR60_scale_row {width : Nat} (s : R60) (row x : Fin width → R60) :
    dotR60 (fun col => mulRq P60 64 s (row col)) x = mulRq P60 64 s (dotR60 row x) := by
  have h1 : (fun col => mulRq P60 64 s (row col)) = fun col => mulRq P60 64 (row col) s :=
    funext fun col => mulRq_comm s (row col)
  have aux : ∀ l : List (Fin width),
      (fun k => l.foldr (fun col acc => mulRq P60 64 (mulRq P60 64 s (row col)) (x col) k + acc) (0 : F)) =
      mulRq P60 64 s (fun k => l.foldr (fun col acc => mulRq P60 64 (row col) (x col) k + acc) (0 : F)) := by
    intro l
    induction l with
    | nil =>
      funext k
      change (0 : F) = mulRq P60 64 s (zeroRq P60 64) k
      rw [mulRq_zero_right]; rfl
    | cons col ls ih =>
      simp only [List.foldr_cons]
      rw [mulRq_add_right, ← ih]
      funext k
      rw [mulRq_assoc]
  exact aux (List.finRange width)

private theorem dotR60_adjoint_const_term {width : Nat} (coeff : Fin width → Fin 64 → F)
    (x : Fin width → R60) :
    dotR60 (fun col => adjointRq (coeff col)) x 0 =
      (List.finRange width).foldr (fun col acc => finDotF (coeff col) (x col) + acc) (0 : F) := by
  unfold dotR60
  have aux : ∀ l : List (Fin width),
      l.foldr (fun col acc => mulRq P60 64 (adjointRq (coeff col)) (x col) 0 + acc) (0 : F) =
      l.foldr (fun col acc => finDotF (coeff col) (x col) + acc) (0 : F) := by
    intro l
    induction l with
    | nil => simp only [List.foldr_nil]
    | cons col ls ih =>
      rw [List.foldr_cons, List.foldr_cons, ih]
      exact congrArg (· + _) (negacyclic_adjoint_constant_term (coeff col) (x col))
  exact aux (List.finRange width)

/-- Integer negacyclic convolution of two 64-coefficient signed integer vectors,
used to bound the exact `CompressT` rounding error `(c₁ - c₂) * T₀`. -/
def mulPoly64Int (a b : Fin 64 → Int) (k : Fin 64) : Int :=
  sumR 64 (fun i =>
    let j := if i ≤ k.val then k.val - i else k.val + 64 - i
    let term := a ⟨i % 64, Nat.mod_lt _ (by decide)⟩ * b ⟨j % 64, Nat.mod_lt _ (by decide)⟩
    if i ≤ k.val then term else -term)

private theorem mulPoly64Int_bound (a b : Fin 64 → Int) (Ba Bb : Nat)
    (ha : ∀ i, (a i).natAbs ≤ Ba) (hb : ∀ i, (b i).natAbs ≤ Bb) (k : Fin 64) :
    (mulPoly64Int a b k).natAbs ≤ 64 * (Ba * Bb) := by
  unfold mulPoly64Int
  have aux : ∀ n, (sumR n fun i =>
      let j := if i ≤ k.val then k.val - i else k.val + 64 - i
      let term := a ⟨i % 64, Nat.mod_lt _ (by decide)⟩ * b ⟨j % 64, Nat.mod_lt _ (by decide)⟩
      if i ≤ k.val then term else -term).natAbs ≤ n * (Ba * Bb) := by
    intro n
    induction n with
    | zero => simp [sumR]
    | succ n ih =>
      rw [sumR, Nat.succ_mul]
      apply Nat.le_trans (Int.natAbs_add_le ..)
      apply Nat.add_le_add ih
      dsimp only
      split
      · rw [Int.natAbs_mul]; exact Nat.mul_le_mul (ha _) (hb _)
      · rw [Int.natAbs_neg, Int.natAbs_mul]; exact Nat.mul_le_mul (ha _) (hb _)
  exact aux 64

private theorem intToRq_mulPoly64Int (a b : Fin 64 → Int) :
    intToRq P60 64 (mulPoly64Int a b) = mulRq P60 64 (intToRq P60 64 a) (intToRq P60 64 b) := by
  obtain ⟨_, _, hNeg, hMul⟩ := paper% intToFq_hom P60
  funext k
  change paper% intToFq P60 (mulPoly64Int a b k) =
    mulRq P60 64 (fun i => paper% intToFq P60 (a i)) (fun i => paper% intToFq P60 (b i)) k
  unfold mulPoly64Int mulRq
  rw [paper% intToFq_sumR]
  apply congrArg (sumFq P60 64)
  funext i
  dsimp only
  split
  · exact hMul _ _
  · rw [hNeg, hMul]

/-- **Cross-Layer Linked `SPLF60` v0.3 Instance** tying Stage-1 witness matrix `W`,
global Gram blocks, folded `Z_b4 = W · Alpha`, `B4 -> PM60` quotient `qClaim`,
SHUTTLE `CompressT` (`T = 2^{18} T_1 + T_0`, `|T_0| ≤ 2^{17}`) + `use_hint`
omitted-error 2-fork openings, and 3-ring masked tie rings directly on the extracted
terminal witness `xExt`. -/
structure Splf60V03LinkedInstance where
  L : Nat
  M : Nat
  K : Nat
  N_lut : Nat
  W_cyc : Nat
  T_cyc : Nat
  rank : Nat
  width : Nat
  -- Stage-1 witness matrix `W[table][row][col]` & integer fold vector `Alpha`
  W : Fin L → Fin M → Fin K → Int
  Alpha : Fin K → Int
  -- `(V8)` linear Shout table & index map slicing `e` directly out of `W`
  eTable : Fin N_lut → Fin L
  eRow : Fin N_lut → Fin M
  eCol : Fin N_lut → Fin K
  lut : Fin N_lut → Int
  -- 64-bit virtual byte-carry arithmetic
  aByte : Nat → Int
  bByte : Nat → Int
  sByte : Nat → Int
  cOut : Int
  -- Hotwire cycle trace
  cycles : List Nat
  -- Shared-`B4` commitment & `PM60` bridge quotient
  p : Fin 4096 → Int
  A_b4 : Fin 4096 → Fin M → Int
  C_b4 : Fin L → Fin 4096 → Int
  γ : Fin L → Int
  qClaim : Fin 4096 → Int
  -- SHUTTLE `CompressT` (`T_true = 2^{18} T_1 + T_0`, `|T_0| ≤ 2^{17}`) + `use_hint` terminal
  A_term : Fin rank → Fin width → R60
  T1_term : Fin rank → R60
  T0_int : Fin rank → Fin 64 → Int
  w_term : Fin rank → R60
  c₁ : PM.Poly
  c₂ : PM.Poly
  z1_1 : Fin width → R60
  z1_2 : Fin width → R60
  z2_1 : Fin rank → R60
  z2_2 : Fin rank → R60
  -- 3-ring masked constant-term ties bound directly to the terminal witness `xExt`
  tieCoeff : Fin 3 → Fin width → Fin 64 → F
  tieRing : Fin 3 → R60
  w_tie : Fin 3 → R60
  tieMask : Fin 3 → Spliff.ZK.LinearTail
  rhs : Fin 3 → F

/-- Global Gram column blocks derived directly from `W`. -/
def Splf60V03LinkedInstance.blocks (inst : Splf60V03LinkedInstance) : List (List Int) :=
  (List.finRange inst.L).flatMap fun l =>
    (List.finRange inst.K).map fun a =>
      (List.finRange inst.M).map fun m => inst.W l m a

/-- Stage-1 folded witness `Z_b4[l, m] = ∑_a W[l, m, a] * Alpha[a]` linked directly to `W`. -/
def Splf60V03LinkedInstance.Z_b4 (inst : Splf60V03LinkedInstance) (l : Fin inst.L) (m : Fin inst.M) :
    Int :=
  finSum fun a => inst.W l m a * inst.Alpha a

/-- `(V8)` one-hot vector sliced directly from `W`. -/
def Splf60V03LinkedInstance.e (inst : Splf60V03LinkedInstance) (i : Fin inst.N_lut) : Int :=
  inst.W (inst.eTable i) (inst.eRow i) (inst.eCol i)

/-- Uncompressed true commitment `T_true = 2^{18} T_1 + T_0` in `R_60` (`DROP_T = 18`). -/
def Splf60V03LinkedInstance.T_true (inst : Splf60V03LinkedInstance) (r : Fin inst.rank) : R60 :=
  fun k => ((2 ^ 18 : Nat) : F) * inst.T1_term r k + intToRq P60 64 (inst.T0_int r) k

/-- All linked verifier checks for `Splf60V03LinkedInstance` (including SHUTTLE `CompressT`
`DROP_T = 18`, `use_hint` omitted-error equations, and terminal tie-ring checks). -/
structure Splf60V03LinkedVerified (inst : Splf60V03LinkedInstance) : Prop where
  -- (1) Global cross-table Gram diagonal check on `inst.blocks` (built from `W`)
  gramDiag : (inst.blocks.map sqNorm).sum = (inst.blocks.map List.sum).sum
  -- (2) `(V8)` one-hot sum on `inst.e` (sliced from `W`)
  onehotSum : ((List.finRange inst.N_lut).map inst.e).sum = 1
  -- (3) 64-bit virtual byte-carry packed equation
  aBytes : Bytes 8 inst.aByte
  bBytes : Bytes 8 inst.bByte
  sBytes : Bytes 8 inst.sByte
  add64Eq : packed 8 inst.aByte + packed 8 inst.bByte = packed 8 inst.sByte + 2 ^ 64 * inst.cOut
  -- (4) Hotwire prefix coverage
  cycBound : inst.T_cyc ≤ 2 ^ inst.W_cyc
  cycLen : inst.cycles.length = inst.T_cyc
  cycMass : ∀ r : List E, r.length = inst.W_cyc →
    cycleMass inst.cycles r = ltPrefix inst.T_cyc r
  -- (5) Shared-`B4` fold magnitude & `PM60` no-wrap quotient congruence on `inst.Z_b4 = W · Alpha`
  mBound : inst.M ≤ 65536
  alphaL1 : finSum (fun a => ((inst.Alpha a).natAbs : Int)) ≤ 255
  primes : ∀ j, inst.p j = 2013265921 ∨ inst.p j = 2130706433
  aBound : ∀ j m, (inst.A_b4 j m).natAbs < inst.p j
  b4Commit : ∀ l j, (finSum fun m => inst.A_b4 j m * inst.Z_b4 l m) % inst.p j =
    inst.C_b4 l j % inst.p j
  gammaBound : finSum (fun l => ((inst.γ l).natAbs : Int)) ≤ 8
  qBound : ∀ j, (inst.qClaim j).natAbs ≤ 2 ^ 27
  pm60Congr : ∀ j,
    ((finSum fun m => inst.A_b4 j m * prefold inst.γ inst.Z_b4 m) -
      (finSum fun l => inst.γ l * inst.C_b4 l j) % inst.p j) % (P60 : Int) =
    (inst.p j * inst.qClaim j) % (P60 : Int)
  -- (6) SHUTTLE `CompressT` (`|T_0| ≤ 2^{17}`) + `use_hint` 2-fork Whiteout Mod-4 checks
  t0Bound : ∀ r k, (inst.T0_int r k).natAbs ≤ 2 ^ 17
  c1Bound : ∀ i, (inst.c₁ i).natAbs ≤ 31
  c2Bound : ∀ i, (inst.c₂ i).natAbs ≤ 31
  mod4Distinct : ∃ i, inst.c₁ i % 4 ≠ inst.c₂ i % 4
  fork1 : ∀ r : Fin inst.rank, ∀ k : Fin 64,
    dotR60 (inst.A_term r) inst.z1_1 k + inst.z2_1 r k =
      inst.w_term r k +
        mulRq P60 64 (intToRq P60 64 inst.c₁) (fun j => ((2 ^ 18 : Nat) : F) * inst.T1_term r j) k
  fork2 : ∀ r : Fin inst.rank, ∀ k : Fin 64,
    dotR60 (inst.A_term r) inst.z1_2 k + inst.z2_2 r k =
      inst.w_term r k +
        mulRq P60 64 (intToRq P60 64 inst.c₂) (fun j => ((2 ^ 18 : Nat) : F) * inst.T1_term r j) k
  -- (7) 3-ring masked tie checks bound to the SAME two forks (`terminal.rs:239`)
  tieFork1 : ∀ t : Fin 3, ∀ k : Fin 64,
    dotR60 (fun col => adjointRq (inst.tieCoeff t col)) inst.z1_1 k =
      inst.w_tie t k + mulRq P60 64 (intToRq P60 64 inst.c₁) (inst.tieRing t) k
  tieFork2 : ∀ t : Fin 3, ∀ k : Fin 64,
    dotR60 (fun col => adjointRq (inst.tieCoeff t col)) inst.z1_2 k =
      inst.w_tie t k + mulRq P60 64 (intToRq P60 64 inst.c₂) (inst.tieRing t) k
  tieConstant : ∀ t : Fin 3,
    Spliff.ZK.maskedTie (inst.tieRing t) (inst.tieMask t) 0 = inst.rhs t

/-- **True Cross-Layer Linked `SPLF60` v0.3 End-to-End Soundness & SHUTTLE `CompressT` Extraction**:
With explicit linking equations across every layer (`blocks` built from `W`, `Z_b4 = W · Alpha`,
`e` sliced from `W`, SHUTTLE `CompressT` `T_true = 2^{18} T_1 + T_0` with `|T_0| ≤ 2^{17}` and
`use_hint` omitted error rings `z2_i`, and 3-ring ties bound to the same 2 forks):
1. Derives global Booleanity of EVERY coordinate `W l m a ∈ {0, 1}`,
2. Derives strict `(V8)` one-hotness and `d = 1` Shout lookup directly on `e` sliced from `W`,
3. Derives `|Z_b4 l m| ≤ 255` from `W ∈ {0,1}` + `||Alpha||_1 ≤ 255`, then exact no-wrap
   `B4 -> PM60` integer quotient & residue equality on `Z_b4 = W · Alpha`,
4. Derives exact 8-byte carry chain and Hotwire cycle permutation,
5. From the two `use_hint` forks on compressed `2^{18} T_1`, extracts BOTH:
   - The true relaxed short opening `(Δz1, Δz2_true)` of uncompressed `T_true = 2^{18} T_1 + T_0`
     with `Δz2_true = (z2_1 - z2_2) + (c₁ - c₂) * T_0` and exact `CompressT` residual bound
     `|(c₁ - c₂) * T_0| ≤ 64 * 62 * 2^{17}`, AND
   - The unit-cleared witness `(xExt, eExt)` satisfying `A_term · xExt + eExt = T_true` in `R_60`,
6. Proves `dotR60 (adjointRq (tieCoeff t)) xExt = tieRing t` and therefore the 3-ring
   constant-term equations `∑_col finDotF (tieCoeff t col) (xExt col) = rhs t` hold
   **directly on the extracted witness `xExt`** (with `< 2^{-179}` projection error and
   bijective `OnePreimage` hiding of all 63 non-constant tie coefficients)! -/
theorem spliff_v03_linked_end_to_end_soundness (inst : Splf60V03LinkedInstance)
    (hv : Splf60V03LinkedVerified inst) :
    let zFold := prefold inst.γ inst.Z_b4
    let cFold := fun j => (finSum fun l => inst.γ l * inst.C_b4 l j) % inst.p j
    let dFold := fun j => finSum fun m => inst.A_b4 j m * zFold m
    let δc : Fin 64 → Int := fun i => inst.c₁ i - inst.c₂ i
    let fDiff := intToRq P60 64 δc
    let uInv := invRq P60 3 ZETA16 fDiff
    let Δz1 : Fin inst.width → R60 := fun col k => inst.z1_1 col k - inst.z1_2 col k
    let t0Shift : Fin inst.rank → Fin 64 → Int := fun r => mulPoly64Int δc (inst.T0_int r)
    let Δz2_true : Fin inst.rank → R60 :=
      fun r k => (inst.z2_1 r k - inst.z2_2 r k) + intToRq P60 64 (t0Shift r) k
    let xExt : Fin inst.width → R60 := fun col => mulRq P60 64 uInv (Δz1 col)
    let eExt : Fin inst.rank → R60 := fun r => mulRq P60 64 uInv (Δz2_true r)
    -- (1) Global Booleanity of `W`
    (∀ l m a, inst.W l m a = 0 ∨ inst.W l m a = 1) ∧
    -- (2) Strict `(V8)` one-hotness and `d = 1` Shout on `e` sliced from `W`
    (∃ y : Fin inst.N_lut,
      (inst.e y = 1 ∧ ∀ i, i ≠ y → inst.e i = 0) ∧
      ((List.finRange inst.N_lut).map (fun i => inst.lut i * inst.e i)).sum = inst.lut y) ∧
    -- (3) Exact 8-byte carry chain & Hotwire cycle permutation
    ((∃ c, CarryChain 8 inst.aByte inst.bByte inst.sByte c ∧ c 8 = inst.cOut) ∧
     inst.cycles.Perm (List.range inst.T_cyc)) ∧
    -- (4) Exact zero-wrap `B4 -> PM60` integer quotient on linked `Z_b4 = W · Alpha`
    ((∀ l m, (inst.Z_b4 l m).natAbs ≤ 255) ∧
     ∀ j : Fin 4096,
       (dFold j - cFold j).natAbs < P60 / 2 ∧
       dFold j - cFold j = inst.p j * inst.qClaim j ∧
       dFold j % inst.p j = cFold j) ∧
    -- (5) SHUTTLE `CompressT` + `use_hint` 2-fork short opening & unit-cleared extraction of `T_true`
    ((∀ r k, (t0Shift r k).natAbs ≤ 64 * (62 * 2 ^ 17)) ∧
     (∀ r : Fin inst.rank, ∀ k : Fin 64,
       dotR60 (inst.A_term r) Δz1 k + Δz2_true r k = mulRq P60 64 fDiff (inst.T_true r) k) ∧
     (mulRq P60 64 fDiff uInv = oneRq P60 64 ∧ mulRq P60 64 uInv fDiff = oneRq P60 64) ∧
     (∀ r : Fin inst.rank, ∀ k : Fin 64,
       dotR60 (inst.A_term r) xExt k + eExt r k = inst.T_true r k)) ∧
    -- (6) 3-ring constant-term tie equations bound directly to extracted `xExt` + hiding
    (∀ t : Fin 3,
      dotR60 (fun col => adjointRq (inst.tieCoeff t col)) xExt = inst.tieRing t ∧
      (List.finRange inst.width).foldr
        (fun col acc => finDotF (inst.tieCoeff t col) (xExt col) + acc) (0 : F) = inst.rhs t ∧
      PositiveConeGram.Gadgets.OnePreimage (fun m : Spliff.ZK.LinearTail =>
        fun j : Fin 63 => Spliff.ZK.maskedTie (inst.tieRing t) m j.succ)) := by
  intro zFold cFold dFold δc fDiff uInv Δz1 t0Shift Δz2_true xExt eExt
  -- (1) Global Booleanity of `W` from `inst.blocks`
  have hblocks := (shared_gram_diagonal_iff inst.blocks).mp hv.gramDiag
  have hWbits : ∀ l m a, inst.W l m a = 0 ∨ inst.W l m a = 1 := by
    intro l m a
    have hcolMem : ((List.finRange inst.M).map fun m' => inst.W l m' a) ∈ inst.blocks := by
      unfold Splf60V03LinkedInstance.blocks
      exact List.mem_flatMap.mpr ⟨l, List.mem_finRange l,
        List.mem_map.mpr ⟨a, List.mem_finRange a, rfl⟩⟩
    have hxMem : inst.W l m a ∈ ((List.finRange inst.M).map fun m' => inst.W l m' a) :=
      List.mem_map.mpr ⟨m, List.mem_finRange m, rfl⟩
    exact hblocks _ hcolMem _ hxMem
  -- (2) `(V8)` one-hotness and `d = 1` Shout on `e` sliced from `W`
  have heBits : ∀ i, inst.e i = 0 ∨ inst.e i = 1 := fun i =>
    hWbits (inst.eTable i) (inst.eRow i) (inst.eCol i)
  obtain ⟨y, hyOne, _⟩ := (z_onehot_linear_iff inst.e heBits).mp hv.onehotSum
  obtain ⟨y', hy'1, hy'Lookup⟩ := shout_one_chunk_linear inst.lut inst.e heBits hv.onehotSum
  have hyEq : y' = y := Classical.byContradiction fun hne => by
    have := hyOne.2 y' hne; omega
  subst hyEq
  -- (3) Carry chain & Hotwire
  have hcarry := (virtual_byte_carry_add64_iff inst.aByte inst.bByte inst.sByte
    hv.aBytes hv.bBytes hv.sBytes inst.cOut).mpr hv.add64Eq
  have hcyc := (hotwire_cycle_permutation_iff hv.cycBound inst.cycles hv.cycLen).mp hv.cycMass
  -- (4) Derive `|Z_b4 l m| ≤ 255` from `W ∈ {0, 1}` and `||Alpha||_1 ≤ 255`
  have hzBound : ∀ l m, (inst.Z_b4 l m).natAbs ≤ 255 := by
    intro l m
    have haux : ∀ (n : Nat) (w α : Fin n → Int),
        (∀ a, w a = 0 ∨ w a = 1) →
        ((finSum fun a => w a * α a).natAbs : Int) ≤ finSum fun a => ((α a).natAbs : Int) := by
      intro n
      induction n with
      | zero => intros; simp [finSum]
      | succ n ih =>
        intro w α hw
        rw [finSum, finSum]
        have h1 := Int.natAbs_add_le
          (finSum fun a : Fin n => w ⟨a.val, Nat.lt_succ_of_lt a.isLt⟩ * α ⟨a.val, Nat.lt_succ_of_lt a.isLt⟩)
          (w ⟨n, Nat.lt_succ_self n⟩ * α ⟨n, Nat.lt_succ_self n⟩)
        have hprev := ih (fun a => w ⟨a.val, Nat.lt_succ_of_lt a.isLt⟩)
          (fun a => α ⟨a.val, Nat.lt_succ_of_lt a.isLt⟩) (fun a => hw _)
        have hlast : (w ⟨n, Nat.lt_succ_self n⟩ * α ⟨n, Nat.lt_succ_self n⟩).natAbs ≤
            (α ⟨n, Nat.lt_succ_self n⟩).natAbs := by
          rcases hw ⟨n, Nat.lt_succ_self n⟩ with h0 | h1'
          · rw [h0]; simp
          · rw [h1']; simp
        omega
    have hle := haux inst.K (fun a => inst.W l m a) inst.Alpha (fun a => hWbits l m a)
    have hα := hv.alphaL1
    unfold Splf60V03LinkedInstance.Z_b4
    omega
  obtain ⟨_, Q, hQ⟩ := shared_b4_cross_table_prefold_sound hv.mBound inst.p hv.primes
    inst.A_b4 hv.aBound inst.Z_b4 hzBound inst.C_b4 hv.b4Commit inst.γ hv.gammaBound
  have hb4 : ∀ j : Fin 4096,
      (dFold j - cFold j).natAbs < P60 / 2 ∧
      dFold j - cFold j = inst.p j * inst.qClaim j ∧
      dFold j % inst.p j = cFold j := by
    intro j
    obtain ⟨_, hdiff, _, hexact, hres, huniq⟩ := hQ j
    have hqEq : inst.qClaim j = Q j := (huniq (inst.qClaim j) (hv.qBound j)).2 (hv.pm60Congr j)
    exact ⟨hdiff, hqEq ▸ hexact, hres⟩
  -- (5) Whiteout Mod-4 unit diff + SHUTTLE `CompressT` (`2^{18} T_1 + T_0`) + `use_hint` extraction
  obtain ⟨hδBnd, hfu, huf⟩ := mod4_lift_unit_diff inst.c₁ inst.c₂ hv.c1Bound hv.c2Bound hv.mod4Distinct
  have ht0ShiftBnd : ∀ r k, (t0Shift r k).natAbs ≤ 64 * (62 * 2 ^ 17) := fun r k =>
    mulPoly64Int_bound δc (inst.T0_int r) 62 (2 ^ 17) hδBnd (hv.t0Bound r) k
  have hRelaxed : ∀ r : Fin inst.rank, ∀ k : Fin 64,
      dotR60 (inst.A_term r) Δz1 k + Δz2_true r k = mulRq P60 64 fDiff (inst.T_true r) k := by
    intro r k
    have hsub : dotR60 (inst.A_term r) Δz1 k + (inst.z2_1 r k - inst.z2_2 r k) =
        mulRq P60 64 fDiff (fun j => ((2 ^ 18 : Nat) : F) * inst.T1_term r j) k := by
      have hdot := congrFun (dotR60_sub (inst.A_term r) inst.z1_1 inst.z1_2) k
      have hf1 := hv.fork1 r k
      have hf2 := hv.fork2 r k
      have hmd := mulDiff inst.c₁ inst.c₂ (fun j => ((2 ^ 18 : Nat) : F) * inst.T1_term r j) k
      change dotR60 (inst.A_term r) Δz1 k =
        dotR60 (inst.A_term r) inst.z1_1 k - dotR60 (inst.A_term r) inst.z1_2 k at hdot
      change mulRq P60 64 fDiff (fun j => ((2 ^ 18 : Nat) : F) * inst.T1_term r j) k = _ at hmd
      grind only
    have ht0Eq : intToRq P60 64 (t0Shift r) = mulRq P60 64 fDiff (intToRq P60 64 (inst.T0_int r)) :=
      intToRq_mulPoly64Int δc (inst.T0_int r)
    have hadd := congrFun (mulRq_add_right fDiff
      (fun j => ((2 ^ 18 : Nat) : F) * inst.T1_term r j) (intToRq P60 64 (inst.T0_int r))) k
    change dotR60 (inst.A_term r) Δz1 k + ((inst.z2_1 r k - inst.z2_2 r k) +
        intToRq P60 64 (t0Shift r) k) =
      mulRq P60 64 fDiff (fun j => ((2 ^ 18 : Nat) : F) * inst.T1_term r j +
        intToRq P60 64 (inst.T0_int r) j) k
    rw [hadd, ht0Eq]
    grind only
  have hExt : ∀ r : Fin inst.rank, ∀ k : Fin 64,
      dotR60 (inst.A_term r) xExt k + eExt r k = inst.T_true r k := by
    intro r k
    have hfun : (fun j => dotR60 (inst.A_term r) Δz1 j + Δz2_true r j) =
        mulRq P60 64 fDiff (inst.T_true r) := funext (hRelaxed r)
    have hmulU := congrArg (mulRq P60 64 uInv) hfun
    rw [mulRq_add_right, ← dotR60_scale, ← mulRq_assoc, huf, mulRq_one_left] at hmulU
    exact congrFun hmulU k
  -- (6) Tie extraction directly on `xExt`
  have hTie : ∀ t : Fin 3,
      dotR60 (fun col => adjointRq (inst.tieCoeff t col)) xExt = inst.tieRing t ∧
      (List.finRange inst.width).foldr
        (fun col acc => finDotF (inst.tieCoeff t col) (xExt col) + acc) (0 : F) = inst.rhs t ∧
      PositiveConeGram.Gadgets.OnePreimage (fun m : Spliff.ZK.LinearTail =>
        fun j : Fin 63 => Spliff.ZK.maskedTie (inst.tieRing t) m j.succ) := by
    intro t
    have hsub : dotR60 (fun col => adjointRq (inst.tieCoeff t col)) Δz1 =
        mulRq P60 64 fDiff (inst.tieRing t) := by
      rw [dotR60_sub]
      funext k
      rw [hv.tieFork1 t k, hv.tieFork2 t k, mulDiff inst.c₁ inst.c₂ (inst.tieRing t) k]
      grind only
    have htieEq : dotR60 (fun col => adjointRq (inst.tieCoeff t col)) xExt = inst.tieRing t := by
      change dotR60 (fun col => adjointRq (inst.tieCoeff t col)) (fun col => mulRq P60 64 uInv (Δz1 col)) = _
      rw [dotR60_scale, hsub, ← mulRq_assoc, huf, mulRq_one_left]
    have hzk := Spliff.ZK.linear_tie_zero_ct_mask_hides_nonconstant (inst.tieRing t)
    refine ⟨htieEq, ?_, hzk.2⟩
    have hct := (hzk.1 (inst.tieMask t)).2
    have h0 := hv.tieConstant t
    rw [hct, ← htieEq, dotR60_adjoint_const_term] at h0
    exact h0
  exact ⟨hWbits, ⟨y', hyOne, hy'Lookup⟩, ⟨hcarry, hcyc⟩, ⟨hzBound, hb4⟩,
    ⟨ht0ShiftBnd, hRelaxed, ⟨hfu, huf⟩, hExt⟩, hTie⟩

/-! ### 2. Spectral-Norm & `ℓ_2` Lyubashevsky–Seiler Unit Theorem in `R_60` -/

/-- Squared `ℓ_2` norm of an 8-coefficient integer polynomial `a : Poly8Int`. -/
def sq8 (a : Poly8Int) : Int :=
  sumR 8 (fun i =>
    let x := a ⟨i % 8, Nat.mod_lt _ (by decide)⟩
    x * x)

/-- Squared `ℓ_2` norm of a 64-coefficient integer polynomial `g : Fin 64 → Int`. -/
def sq64 (g : Fin 64 → Int) : Int :=
  sumR 64 (fun i =>
    let x := g ⟨i % 64, Nat.mod_lt _ (by decide)⟩
    x * x)

private theorem sq_cauchy_2 (a b x y : Int) (ha : 0 ≤ a) (hx : 0 ≤ x)
    (hab : 2 * (b * b) ≤ a * a) (hxy : 2 * (y * y) ≤ x * x) :
    2 * (b * y) ≤ a * x := by
  have h1 : (2 * (b * y)) * (2 * (b * y)) ≤ (a * x) * (a * x) := by
    have hL : (2 * (b * y)) * (2 * (b * y)) = (2 * (b * b)) * (2 * (y * y)) := by grind only
    have hR : (a * x) * (a * x) = (a * a) * (x * x) := by grind only
    rw [hL, hR]
    exact Int.mul_le_mul hab hxy (Int.mul_nonneg (by decide) (mul_self_nonneg y)) (mul_self_nonneg a)
  have hnn : 0 ≤ a * x := Int.mul_nonneg ha hx
  by_cases hle : 2 * (b * y) ≤ a * x
  · exact hle
  · exfalso
    have hgt : a * x < 2 * (b * y) := by omega
    have hpos : 0 < 2 * (b * y) := by omega
    have hlt1 : (a * x) * (a * x) ≤ (a * x) * (2 * (b * y)) :=
      Int.mul_le_mul_of_nonneg_left (by omega) hnn
    have hlt2 : (a * x) * (2 * (b * y)) < (2 * (b * y)) * (2 * (b * y)) :=
      Int.mul_lt_mul_of_pos_right hgt hpos
    omega

/-- **Exact Pure-Integer Degree-8 Hadamard / AM–GM Norm Bound**:
For EVERY `a : Poly8Int`, `norm8Int a ≤ (sq8 a) ^ 4` over `ℤ` (zero complex analysis!). -/
theorem norm8Int_le_sq8_pow4 (a : Poly8Int) :
    norm8Int a ≤ (sq8 a) ^ 4 := by
  let a0 := a ⟨0, by decide⟩; let a1 := a ⟨1, by decide⟩
  let a2 := a ⟨2, by decide⟩; let a3 := a ⟨3, by decide⟩
  let a4 := a ⟨4, by decide⟩; let a5 := a ⟨5, by decide⟩
  let a6 := a ⟨6, by decide⟩; let a7 := a ⟨7, by decide⟩
  let p1 := mulPoly8Int a (galPoly8Int a 15)
  let p2 := mulPoly8Int p1 (galPoly8Int p1 7)
  have hp1_0 : p1 ⟨0, by decide⟩ = a0*a0 + a1*a1 + a2*a2 + a3*a3 + a4*a4 + a5*a5 + a6*a6 + a7*a7 := by
    simp (config := { decide := true }) only [p1, mulPoly8Int, galPoly8Int, sumR]; grind only
  have hp1_1 : p1 ⟨1, by decide⟩ = a1*a0 + a2*a1 + a3*a2 + a4*a3 + a5*a4 + a6*a5 + a7*a6 - a0*a7 := by
    simp (config := { decide := true }) only [p1, mulPoly8Int, galPoly8Int, sumR]; grind only
  have hp1_2 : p1 ⟨2, by decide⟩ = a2*a0 + a3*a1 + a4*a2 + a5*a3 + a6*a4 + a7*a5 - a0*a6 - a1*a7 := by
    simp (config := { decide := true }) only [p1, mulPoly8Int, galPoly8Int, sumR]; grind only
  have hp1_3 : p1 ⟨3, by decide⟩ = a3*a0 + a4*a1 + a5*a2 + a6*a3 + a7*a4 - a0*a5 - a1*a6 - a2*a7 := by
    simp (config := { decide := true }) only [p1, mulPoly8Int, galPoly8Int, sumR]; grind only
  have hp1_4 : p1 ⟨4, by decide⟩ = 0 := by
    simp (config := { decide := true }) only [p1, mulPoly8Int, galPoly8Int, sumR]; grind only
  have hp1_5 : p1 ⟨5, by decide⟩ = -(p1 ⟨3, by decide⟩) := by
    rw [hp1_3]; simp (config := { decide := true }) only [p1, mulPoly8Int, galPoly8Int, sumR]; grind only
  have hp1_6 : p1 ⟨6, by decide⟩ = -(p1 ⟨2, by decide⟩) := by
    rw [hp1_2]; simp (config := { decide := true }) only [p1, mulPoly8Int, galPoly8Int, sumR]; grind only
  have hp1_7 : p1 ⟨7, by decide⟩ = -(p1 ⟨1, by decide⟩) := by
    rw [hp1_1]; simp (config := { decide := true }) only [p1, mulPoly8Int, galPoly8Int, sumR]; grind only
  let b0 := p1 ⟨0, by decide⟩
  let b1 := p1 ⟨1, by decide⟩
  let b2 := p1 ⟨2, by decide⟩
  let b3 := p1 ⟨3, by decide⟩
  have hsqEq : sq8 a = b0 := by
    dsimp only [sq8, b0]; rw [hp1_0]
    simp (config := { decide := true }) only [sumR]; grind only
  have hp2_0 : p2 ⟨0, by decide⟩ = b0*b0 + 2*(b2*b2) - 2*(b1*b1) - 2*(b3*b3) := by
    simp (config := { decide := true }) only [p2, mulPoly8Int, galPoly8Int, sumR]
    rw [hp1_4, hp1_5, hp1_6, hp1_7]; grind only
  have hp2_1 : p2 ⟨1, by decide⟩ = 0 := by
    simp (config := { decide := true }) only [p2, mulPoly8Int, galPoly8Int, sumR]
    rw [hp1_4, hp1_5, hp1_6, hp1_7]; grind only
  have hp2_2 : p2 ⟨2, by decide⟩ = 2*(b0*b2) - b1*b1 - 2*(b1*b3) + b3*b3 := by
    simp (config := { decide := true }) only [p2, mulPoly8Int, galPoly8Int, sumR]
    rw [hp1_4, hp1_5, hp1_6, hp1_7]; grind only
  have hp2_3 : p2 ⟨3, by decide⟩ = 0 := by
    simp (config := { decide := true }) only [p2, mulPoly8Int, galPoly8Int, sumR]
    rw [hp1_4, hp1_5, hp1_6, hp1_7]; grind only
  have hp2_4 : p2 ⟨4, by decide⟩ = 0 := by
    simp (config := { decide := true }) only [p2, mulPoly8Int, galPoly8Int, sumR]
    rw [hp1_4, hp1_5, hp1_6, hp1_7]; grind only
  have hp2_5 : p2 ⟨5, by decide⟩ = 0 := by
    simp (config := { decide := true }) only [p2, mulPoly8Int, galPoly8Int, sumR]
    rw [hp1_4, hp1_5, hp1_6, hp1_7]; grind only
  have hp2_6 : p2 ⟨6, by decide⟩ = -(p2 ⟨2, by decide⟩) := by
    rw [hp2_2]; simp (config := { decide := true }) only [p2, mulPoly8Int, galPoly8Int, sumR]
    rw [hp1_4, hp1_5, hp1_6, hp1_7]; grind only
  have hp2_7 : p2 ⟨7, by decide⟩ = 0 := by
    simp (config := { decide := true }) only [p2, mulPoly8Int, galPoly8Int, sumR]
    rw [hp1_4, hp1_5, hp1_6, hp1_7]; grind only
  let c0 := p2 ⟨0, by decide⟩
  let c2 := p2 ⟨2, by decide⟩
  have hp3_0 : norm8Int a = c0*c0 - 2*(c2*c2) := by
    unfold norm8Int norm8ChainPoly
    change mulPoly8Int p2 (galPoly8Int p2 5) ⟨0, by decide⟩ = c0*c0 - 2*(c2*c2)
    simp (config := { decide := true }) only [mulPoly8Int, galPoly8Int, sumR]
    rw [hp2_1, hp2_3, hp2_4, hp2_5, hp2_6, hp2_7]; grind only
  -- Step 1: `c0 ≥ 0` via the 4-term sum-of-squares decomposition from `PaperProofs.norm8Int_pos_and_upper_bound`
  let es0 := a0*a0 - a4*a4 - 2*a2*a6
  let es1 := 2*a0*a2 - 2*a4*a6
  let es2 := 2*a0*a4 + a2*a2 - a6*a6
  let es3 := 2*a0*a6 + 2*a2*a4
  let os0 := a1*a1 - a5*a5 - 2*a3*a7
  let os1 := 2*a1*a3 - 2*a5*a7
  let os2 := 2*a1*a5 + a3*a3 - a7*a7
  let os3 := 2*a1*a7 + 2*a3*a5
  let f0 := es0 + os3; let f1 := es1 - os0; let f2 := es2 - os1; let f3 := es3 - os2
  let be0 := a0*a0 + a2*a2 + a4*a4 + a6*a6
  let bo0 := a1*a1 + a3*a3 + a5*a5 + a7*a7
  let be2 := a0*(a2 - a6) + a4*(a2 + a6)
  let bo2 := a1*(a3 - a7) + a5*(a3 + a7)
  have hb0Eq : b0 = be0 + bo0 := by dsimp only [b0, be0, bo0]; rw [hp1_0]; grind only
  have hb2Eq : b2 = be2 + bo2 := by dsimp only [b2, be2, bo2]; rw [hp1_2]; grind only
  have hc0_eq : f0*f0 + f1*f1 + f2*f2 + f3*f3 = c0 := by
    have hePart : es0*es0 + es1*es1 + es2*es2 + es3*es3 = be0*be0 + 2*(be2*be2) := by
      dsimp only [es0, es1, es2, es3, be0, be2]; grind only
    have hoPart : os0*os0 + os1*os1 + os2*os2 + os3*os3 = bo0*bo0 + 2*(bo2*bo2) := by
      dsimp only [os0, os1, os2, os3, bo0, bo2]; grind only
    have hCrossPart : 2*(es0*os3 - es1*os0 - es2*os1 - es3*os2) =
        2*(be0*bo0) + 4*(be2*bo2) - 2*(b1*b1) - 2*(b3*b3) := by
      dsimp only [es0, es1, es2, es3, os0, os1, os2, os3, be0, bo0, be2, bo2, b1, b3]
      rw [hp1_1, hp1_3]
      grind (ringSteps := 1000000) only
    have hSplit : f0*f0 + f1*f1 + f2*f2 + f3*f3 =
        (es0*es0 + es1*es1 + es2*es2 + es3*es3) + (os0*os0 + os1*os1 + os2*os2 + os3*os3) +
        2*(es0*os3 - es1*os0 - es2*os1 - es3*os2) := by
      dsimp only [f0, f1, f2, f3]; grind only
    dsimp only [c0]
    rw [hp2_0, hb0Eq, hb2Eq, hSplit, hePart, hoPart, hCrossPart]; grind only
  have hc0_nn : 0 ≤ c0 := by
    rw [← hc0_eq]
    have := mul_self_nonneg f0; have := mul_self_nonneg f1
    have := mul_self_nonneg f2; have := mul_self_nonneg f3
    omega
  have hnorm_nn : 0 ≤ norm8Int a :=
    (norm8Int_pos_and_upper_bound a
      ((a0.natAbs) + (a1.natAbs) + (a2.natAbs) + (a3.natAbs) +
       (a4.natAbs) + (a5.natAbs) + (a6.natAbs) + (a7.natAbs)) (fun ⟨iv, hil⟩ => by
        have h : iv = 0 ∨ iv = 1 ∨ iv = 2 ∨ iv = 3 ∨ iv = 4 ∨ iv = 5 ∨ iv = 6 ∨ iv = 7 := by omega
        rcases h with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> dsimp only [a0,a1,a2,a3,a4,a5,a6,a7] <;> omega)).2.1
  -- Step 2: `(b0^2 - 2*b2^2)^2 - norm8Int a = (X^2 - 2*Y^2) + 2*(c0*X - 2*c2*Y) ≥ 0`
  let X := 2 * (b1 * b1 + b3 * b3)
  let Y := b1 * b1 + 2 * (b1 * b3) - b3 * b3
  have hX_nn : 0 ≤ X := by
    have := mul_self_nonneg b1; have := mul_self_nonneg b3; dsimp only [X]; omega
  have hXY : 2 * (Y * Y) ≤ X * X := by
    have hid : X * X - 2 * (Y * Y) =
        2 * ((b1 * b1 - 2 * (b1 * b3) - b3 * b3) * (b1 * b1 - 2 * (b1 * b3) - b3 * b3)) := by
      dsimp only [X, Y]; grind only
    have := mul_self_nonneg (b1 * b1 - 2 * (b1 * b3) - b3 * b3)
    omega
  have hc0c2 : 2 * (c2 * c2) ≤ c0 * c0 := by omega
  have hcs1 := sq_cauchy_2 c0 c2 X Y hc0_nn hX_nn hc0c2 hXY
  have hstep1 : norm8Int a ≤ (b0 * b0 - 2 * (b2 * b2)) * (b0 * b0 - 2 * (b2 * b2)) := by
    have hid : (b0 * b0 - 2 * (b2 * b2)) * (b0 * b0 - 2 * (b2 * b2)) - (c0 * c0 - 2 * (c2 * c2)) =
        (X * X - 2 * (Y * Y)) + 2 * (c0 * X - 2 * (c2 * Y)) := by
      dsimp only [c0, c2, X, Y]
      rw [hp2_0, hp2_2]
      grind only
    rw [hp3_0]; omega
  -- Step 3: `0 ≤ b0^2 - 2*b2^2 ≤ b0^2` via `be0^2 ≥ 2*be2^2` and `bo0^2 ≥ 2*bo2^2`
  have hquad : ∀ x0 x1 x2 x3 : Int,
      2 * ((x0*(x1 - x3) + x2*(x1 + x3)) * (x0*(x1 - x3) + x2*(x1 + x3))) ≤
      (x0*x0 + x1*x1 + x2*x2 + x3*x3) * (x0*x0 + x1*x1 + x2*x2 + x3*x3) := by
    intro x0 x1 x2 x3
    have hid : (x0*x0 + x1*x1 + x2*x2 + x3*x3) * (x0*x0 + x1*x1 + x2*x2 + x3*x3) -
        2 * ((x0*(x1 - x3) + x2*(x1 + x3)) * (x0*(x1 - x3) + x2*(x1 + x3))) =
        (x0*x0 - x2*x2 + 2*x1*x3) * (x0*x0 - x2*x2 + 2*x1*x3) +
        (2*x0*x2 - x1*x1 + x3*x3) * (2*x0*x2 - x1*x1 + x3*x3) := by grind only
    have := mul_self_nonneg (x0*x0 - x2*x2 + 2*x1*x3)
    have := mul_self_nonneg (2*x0*x2 - x1*x1 + x3*x3)
    omega
  have hbe_nn : 0 ≤ be0 := by
    have := mul_self_nonneg a0; have := mul_self_nonneg a2
    have := mul_self_nonneg a4; have := mul_self_nonneg a6; dsimp only [be0]; omega
  have hbo_nn : 0 ≤ bo0 := by
    have := mul_self_nonneg a1; have := mul_self_nonneg a3
    have := mul_self_nonneg a5; have := mul_self_nonneg a7; dsimp only [bo0]; omega
  have hbe2 : 2 * (be2 * be2) ≤ be0 * be0 := hquad a0 a2 a4 a6
  have hbo2 : 2 * (bo2 * bo2) ≤ bo0 * bo0 := hquad a1 a3 a5 a7
  have hcs2 := sq_cauchy_2 be0 be2 bo0 bo2 hbe_nn hbo_nn hbe2 hbo2
  have hb02_nn : 0 ≤ b0 * b0 - 2 * (b2 * b2) := by
    have hid : b0 * b0 - 2 * (b2 * b2) =
        (be0 * be0 - 2 * (be2 * be2)) + (bo0 * bo0 - 2 * (bo2 * bo2)) +
        2 * (be0 * bo0 - 2 * (be2 * bo2)) := by
      rw [hb0Eq, hb2Eq]; grind only
    omega
  have hb02_le : b0 * b0 - 2 * (b2 * b2) ≤ b0 * b0 := by
    have := mul_self_nonneg b2; omega
  have hsq4 : (b0 * b0 - 2 * (b2 * b2)) * (b0 * b0 - 2 * (b2 * b2)) ≤ (b0 * b0) * (b0 * b0) :=
    Int.mul_le_mul hb02_le hb02_le hb02_nn (mul_self_nonneg b0)
  have hpow4 : (sq8 a) ^ 4 = (b0 * b0) * (b0 * b0) := by
    rw [hsqEq]; grind only
  rw [hpow4]
  exact Int.le_trans hstep1 hsq4

private theorem sq8_slice_le_sq64 (g : Fin 64 → Int) (r : Fin 8) :
    sq8 (fun k => g ⟨k.val * 8 + r.val, by have := k.isLt; have := r.isLt; omega⟩) ≤ sq64 g := by
  let f (i : Nat) : Int :=
    let x := g ⟨i % 64, Nat.mod_lt _ (by decide)⟩
    x * x
  have hnn : ∀ i, 0 ≤ f i := fun i => mul_self_nonneg _
  have hsplit : ∀ m : Nat, m ≤ 8 →
      sumR m (fun k => f (k * 8 + r.val)) ≤ sumR (m * 8) f := by
    intro m hm
    induction m with
    | zero => simp [sumR]
    | succ m ih =>
      rw [sumR, Nat.succ_mul]
      have hprev := ih (by omega)
      have hstep : ∀ d : Nat, d ≤ 8 →
          (if r.val < d then f (m * 8 + r.val) else 0) ≤
          sumR (m * 8 + d) f - sumR (m * 8) f := by
        intro d hd
        induction d with
        | zero => simp
        | succ d ihd =>
          have hprevd := ihd (by omega)
          rw [show m * 8 + (d + 1) = (m * 8 + d) + 1 by omega, sumR]
          have hd_nn := hnn (m * 8 + d)
          by_cases heq : r.val = d
          · subst heq
            simp only [Nat.lt_irrefl, ↓reduceIte, Nat.lt_succ_self] at hprevd ⊢
            omega
          · by_cases hlt : r.val < d
            · simp only [hlt, show r.val < d + 1 by omega, ↓reduceIte] at hprevd ⊢
              omega
            · simp only [hlt, show ¬(r.val < d + 1) by omega, ↓reduceIte] at hprevd ⊢
              omega
      have h8 := hstep 8 (Nat.le_refl 8)
      rw [ite_eq_left r.isLt] at h8
      omega
  have h8 := hsplit 8 (Nat.le_refl 8)
  have heqL : sq8 (fun k => g ⟨k.val * 8 + r.val, by have := k.isLt; have := r.isLt; omega⟩) =
      sumR 8 (fun k => f (k * 8 + r.val)) := by
    unfold sq8
    apply PositiveConeGram.Extraction.sumR_congr_ext
    intro k hk
    have hmk : k % 8 = k := Nat.mod_eq_of_lt hk
    have hlt64 : k * 8 + r.val < 64 := by have := r.isLt; omega
    dsimp only [f]
    simp only [hmk, Nat.mod_eq_of_lt hlt64]
  rw [heqL]
  exact h8

/-- **Spectral-Norm & `ℓ_2` Lyubashevsky–Seiler Unit Theorem in `R_60`**:
1. Exact boundary: `181 ^ 8 < P60 < 182 ^ 8` (`181` is the largest integer below `P60^{1/8}`).
2. **Algebraic/Spectral-Norm Unit Criterion**: For ANY nonzero `g : Fin 64 → Int`, if its
   degree-8 slot slices `a_r(k) = g(8k + r)` satisfy `norm8Int a_r < P60` (which holds
   whenever `||g||_op ≤ 181` since `norm8Int a_r = ∏_{j<8} |a_r(ζ_j)| ≤ ||g||_op^8 ≤ 181^8 < P60`),
   then `f = intToRq P60 64 g` is nonzero in all 8 slots and `u = invRq P60 3 ZETA16 f` is a
   two-sided inverse in `R_60`.
3. **Direct `ℓ_2`-Norm Unit Criterion (`||g||_2 ≤ 181`, covering `63 < ||g||_∞ ≤ 181`)**:
   Every nonzero `g : Fin 64 → Int` with `sq64 g ≤ 181 * 181` satisfies `∀ r, norm8Int a_r < P60`
   via `norm8Int_le_sq8_pow4`, and is therefore a two-sided unit in `R_60` even when `||g||_∞ > 63`! -/
theorem spectral_norm_unit_in_R60 :
    (181 ^ 8 < P60 ∧ P60 < 182 ^ 8) ∧
    (∀ (g : Fin 64 → Int), (∃ i, g i ≠ 0) →
      (∀ r : Fin 8,
        norm8Int (fun k => g ⟨k.val * 8 + r.val, by have := k.isLt; have := r.isLt; omega⟩) <
          (P60 : Int)) →
      let f := intToRq P60 64 g
      let u := invRq P60 3 ZETA16 f
      (∀ j : Fin 8, rqToSlots P60 8 ZETA16 f j ≠ zeroSlot P60 8) ∧
      mulRq P60 64 f u = oneRq P60 64 ∧ mulRq P60 64 u f = oneRq P60 64) ∧
    (∀ (g : Fin 64 → Int), (∃ i, g i ≠ 0) → sq64 g ≤ 181 * 181 →
      let f := intToRq P60 64 g
      let u := invRq P60 3 ZETA16 f
      (∀ j : Fin 8, rqToSlots P60 8 ZETA16 f j ≠ zeroSlot P60 8) ∧
      mulRq P60 64 f u = oneRq P60 64 ∧ mulRq P60 64 u f = oneRq P60 64) := by
  have hcert : checkEightSlotCert P60 ZETA16 = true := by decide +kernel
  have hCore : ∀ (g : Fin 64 → Int), (∃ i, g i ≠ 0) →
      (∀ r : Fin 8,
        norm8Int (fun k => g ⟨k.val * 8 + r.val, by have := k.isLt; have := r.isLt; omega⟩) <
          (P60 : Int)) →
      let f := intToRq P60 64 g
      let u := invRq P60 3 ZETA16 f
      (∀ j : Fin 8, rqToSlots P60 8 ZETA16 f j ≠ zeroSlot P60 8) ∧
      mulRq P60 64 f u = oneRq P60 64 ∧ mulRq P60 64 u f = oneRq P60 64 := by
    intro g ⟨i, hi⟩ hnormBnd
    dsimp only
    let r : Fin 8 := ⟨i.val % 8, Nat.mod_lt _ (by decide)⟩
    let s : Fin 8 := ⟨i.val / 8, Nat.div_lt_of_lt_mul (by have := i.isLt; omega)⟩
    let a : Poly8Int := fun k => g ⟨k.val * 8 + r.val, by have := k.isLt; have := r.isLt; omega⟩
    have ha : a s ≠ 0 := by
      have he : s.val * 8 + r.val = i.val := by dsimp only [s, r]; omega
      intro h0
      have hidx : (⟨s.val * 8 + r.val, by have := s.isLt; have := r.isLt; omega⟩ : Fin 64) = i :=
        Fin.ext he
      exact hi ((congrArg g hidx).symm.trans h0)
    let B : Nat := sumNat 8 (fun k => (a ⟨k % 8, Nat.mod_lt _ (by decide)⟩).natAbs)
    have hB : ∀ k : Fin 8, (a k).natAbs ≤ B := fun ⟨kv, hkl⟩ => by
      have hc : kv = 0 ∨ kv = 1 ∨ kv = 2 ∨ kv = 3 ∨ kv = 4 ∨ kv = 5 ∨ kv = 6 ∨ kv = 7 := by omega
      rcases hc with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
        simp [B, sumNat] <;> omega
    have hpos : 0 < norm8Int a := (norm8Int_pos_and_upper_bound a B hB).2.2.2 ⟨s, ha⟩
    have hlt : norm8Int a < (P60 : Int) := hnormBnd r
    have hnz : ∀ j : Fin 8, rqToSlots P60 8 ZETA16 (intToRq P60 64 g) j ≠ zeroSlot P60 8 := by
      intro j hj
      have hdvd : ((P60 : Int) ∣ norm8Int a) :=
        paper% evalPoly8_norm8Chain_mod_q P60 ZETA16 hcert a j (congrFun hj r)
      have hle := Int.le_of_dvd hpos hdvd
      omega
    exact ⟨hnz, (eight_slot_crt_ring_iso_and_inv P60 3 ZETA16
      (by decide) (by decide) (by decide) lucas60.2 hcert).2.2.2 _ hnz⟩
  refine ⟨⟨by decide, by decide⟩, hCore, ?_⟩
  intro g hnz hsq
  apply hCore g hnz
  intro r
  let a : Poly8Int := fun k => g ⟨k.val * 8 + r.val, by have := k.isLt; have := r.isLt; omega⟩
  have h1 := norm8Int_le_sq8_pow4 a
  have h2 : sq8 a ≤ 181 * 181 := Int.le_trans (sq8_slice_le_sq64 g r) hsq
  have hnn : 0 ≤ sq8 a := by
    unfold sq8
    have aux : ∀ n, 0 ≤ sumR n (fun i =>
        let x := a ⟨i % 8, Nat.mod_lt _ (by decide)⟩; x * x) := by
      intro n; induction n with
      | zero => simp [sumR]
      | succ n ih => rw [sumR]; exact Int.add_nonneg ih (mul_self_nonneg _)
    exact aux 8
  have hpow : (sq8 a) ^ 4 ≤ (181 * 181 : Int) ^ 4 := by
    have hsq2 : sq8 a * sq8 a ≤ (181 * 181) * (181 * 181) :=
      Int.mul_le_mul h2 h2 hnn (by decide)
    have hsq4 : (sq8 a * sq8 a) * (sq8 a * sq8 a) ≤
        ((181 * 181) * (181 * 181)) * ((181 * 181) * (181 * 181)) :=
      Int.mul_le_mul hsq2 hsq2 (mul_self_nonneg _) (by decide)
    have e1 : (sq8 a) ^ 4 = (sq8 a * sq8 a) * (sq8 a * sq8 a) := by grind only
    have e2 : (181 * 181 : Int) ^ 4 = ((181 * 181) * (181 * 181)) * ((181 * 181) * (181 * 181)) := by
      decide
    omega
  have hcap : (181 * 181 : Int) ^ 4 < (P60 : Int) := by decide
  change norm8Int a < (P60 : Int)
  omega

/-! ### 3. Two-Level Kronecker `Bin1^{(2)}` (`J_2 (I_blocks ⊗ J_1)`) Fractional Reference Clearing -/

open PositiveConeGram.SecurityReduction PositiveConeGram.Extraction

/-- Intermediate vector `v = (I_blocks ⊗ J_1) u` for `blocks` blocks of length `n1`
and `R1` inner rows (`idx = b * R1 + r1`). -/
def kronMid (n1 R1 : Nat) (J1 : Mat) (u : Vec) (idx : Nat) : Int :=
  ip n1 (J1 (idx % R1)) (fun i => u ((idx / R1) * n1 + i))

/-- Exact 2-level Kronecker projection `J_2 (I_blocks ⊗ J_1) w` evaluated at outer row `r2`. -/
def kronApply (blocks n1 R1 : Nat) (J1 J2 : Mat) (w : Vec) (r2 : Nat) : Int :=
  ip (blocks * R1) (J2 r2) (kronMid n1 R1 J1 w)

/-- Exact count of `(J_1, J_2)` pairs in `Bin1^{R_1 × n_1} × Bin1^{R_2 × (blocks * R_1)}`
whose 2-level Kronecker projection passes `(V1)` (`||ctr_q(J_2 (I ⊗ J_1) wMod)||_2 ≤ bProj`). -/
def countKronBin1PassV1 (q blocks n1 R1 R2 : Nat) (bProj : Int) (wMod : Vec) : Nat :=
  sumBin1MatNat n1 R1 (fun J1 =>
    sumBin1MatNat (blocks * R1) R2 (fun J2 =>
      if sq R2 (fun r2 => ctrMod q (kronApply blocks n1 R1 J1 J2 wMod r2)) ≤ bProj * bProj
      then 1 else 0))

private theorem sumBin1RowNat_const (M c : Nat) :
    sumBin1RowNat M (fun _ => c) = c * 4 ^ M := by
  induction M with
  | zero => simp [sumBin1RowNat]
  | succ m ih =>
    simp only [sumBin1RowNat, ih, Nat.pow_succ]
    have h4 : c * (4 ^ m * 4) = 4 * (c * 4 ^ m) := by ac_rfl
    omega

private theorem sumBin1MatNat_const (M R c : Nat) :
    sumBin1MatNat M R (fun _ => c) = c * 4 ^ (R * M) := by
  induction R with
  | zero => simp [sumBin1MatNat]
  | succ r ih =>
    simp only [sumBin1MatNat, ih, sumBin1RowNat_const, Nat.succ_mul, Nat.pow_add]
    ac_rfl

private theorem sumBin1RowNat_le : ∀ (M : Nat) (F G : Vec → Nat),
    (∀ row, (∀ i, i < M → row i = 0 ∨ row i = -1 ∨ row i = 1) → F row ≤ G row) →
    sumBin1RowNat M F ≤ sumBin1RowNat M G
  | 0, F, G, h => h _ (fun _ hi => absurd hi (Nat.not_lt_zero _))
  | m + 1, F, G, h => by
    have hstep (x : Int) (hx : x = 0 ∨ x = -1 ∨ x = 1) :
        sumBin1RowNat m (fun j => F (updateAt j m x)) ≤
        sumBin1RowNat m (fun j => G (updateAt j m x)) :=
      sumBin1RowNat_le m _ _ (fun j hj => h (updateAt j m x) (fun i hi => by
        by_cases e : i = m
        · subst e; simpa [updateAt] using hx
        · simpa [updateAt, e] using hj i (by omega)))
    have h0 := hstep 0 (.inl rfl)
    have hm := hstep (-1) (.inr (.inl rfl))
    have hp := hstep 1 (.inr (.inr rfl))
    simp only [sumBin1RowNat]
    omega

private theorem sumBin1RowNat_add (M : Nat) (F G : Vec → Nat) :
    sumBin1RowNat M (fun r => F r + G r) = sumBin1RowNat M F + sumBin1RowNat M G := by
  induction M generalizing F G with
  | zero => rfl
  | succ m ih =>
    simp only [sumBin1RowNat, ih]
    omega

private theorem sumBin1RowNat_mul_right (M : Nat) (F : Vec → Nat) (c : Nat) :
    sumBin1RowNat M (fun r => F r * c) = sumBin1RowNat M F * c := by
  induction M generalizing F with
  | zero => rfl
  | succ m ih =>
    simp only [sumBin1RowNat, ih, Nat.add_mul]

private theorem sumBin1MatNat_le : ∀ (M R : Nat) (F G : Mat → Nat),
    (∀ J, (∀ r, r < R → ∀ i, i < M → J r i = 0 ∨ J r i = -1 ∨ J r i = 1) → F J ≤ G J) →
    sumBin1MatNat M R F ≤ sumBin1MatNat M R G
  | _, 0, F, G, h => h _ (fun _ hr => absurd hr (Nat.not_lt_zero _))
  | M, r + 1, F, G, h => by
    simp only [sumBin1MatNat]
    apply sumBin1RowNat_le M
    intro row hrow
    apply sumBin1MatNat_le M r
    intro J hJ
    apply h (updateRow J r row)
    intro r' hr' i hi
    by_cases e : r' = r
    · subst e; simpa [updateRow] using hrow i hi
    · simpa [updateRow, e] using hJ r' (by omega) i hi

private theorem sumBin1MatNat_add (M : Nat) : ∀ (R : Nat) (F G : Mat → Nat),
    sumBin1MatNat M R (fun J => F J + G J) = sumBin1MatNat M R F + sumBin1MatNat M R G
  | 0, _, _ => rfl
  | r + 1, F, G => by
    simp only [sumBin1MatNat]
    have h : (fun row => sumBin1MatNat M r (fun J => F (updateRow J r row) + G (updateRow J r row))) =
        (fun row => sumBin1MatNat M r (fun J => F (updateRow J r row)) +
                    sumBin1MatNat M r (fun J => G (updateRow J r row))) :=
      funext fun row => sumBin1MatNat_add M r _ _
    rw [h, sumBin1RowNat_add]

private theorem sumBin1MatNat_mul_right (M : Nat) : ∀ (R : Nat) (F : Mat → Nat) (c : Nat),
    sumBin1MatNat M R (fun J => F J * c) = sumBin1MatNat M R F * c
  | 0, _, _ => rfl
  | r + 1, F, c => by
    simp only [sumBin1MatNat]
    have h : (fun row => sumBin1MatNat M r (fun J => F (updateRow J r row) * c)) =
        (fun row => sumBin1MatNat M r (fun J => F (updateRow J r row)) * c) :=
      funext fun row => sumBin1MatNat_mul_right M r _ c
    rw [h, sumBin1RowNat_mul_right]

/-- 1-coordinate fiber bound on `sumBin1RowNat`: if varying coordinate `iStar < M` across
`{0, -1, +1, 0}` gives at most `C` hits for every fixed assignment of the other coordinates,
then `sumBin1RowNat M F ≤ C * 4^{M - 1}`. -/
private theorem sumBin1RowNat_fiber_bound :
    ∀ (M iStar : Nat), iStar < M → ∀ (F : Vec → Nat) (C : Nat),
      (∀ row : Vec, F (updateAt row iStar 0) + F (updateAt row iStar (-1)) +
        F (updateAt row iStar 1) + F (updateAt row iStar 0) ≤ C) →
      sumBin1RowNat M F ≤ C * 4 ^ (M - 1)
  | 0, _, hi, _, _, _ => by omega
  | m + 1, iStar, hi, F, C, hC => by
    simp only [Nat.add_sub_cancel]
    by_cases heq : iStar = m
    · subst heq
      simp only [sumBin1RowNat]
      rw [← sumBin1RowNat_add, ← sumBin1RowNat_add, ← sumBin1RowNat_add]
      calc sumBin1RowNat iStar (fun j => F (updateAt j iStar 0) + F (updateAt j iStar (-1)) +
              F (updateAt j iStar 1) + F (updateAt j iStar 0))
          ≤ sumBin1RowNat iStar (fun _ => C) := sumBin1RowNat_le iStar _ _ (fun j _ => hC j)
        _ = C * 4 ^ iStar := sumBin1RowNat_const iStar C
    · have hi' : iStar < m := by omega
      have hm1 : (m - 1).succ = m := by omega
      have hcomm (j : Vec) (x y : Int) :
          updateAt (updateAt j iStar y) m x = updateAt (updateAt j m x) iStar y := by
        funext k; unfold updateAt
        by_cases h1 : k = m <;> by_cases h2 : k = iStar <;> simp [h1, h2, heq, Ne.symm heq]
      have hstep (x : Int) :
          sumBin1RowNat m (fun j => F (updateAt j m x)) ≤ C * 4 ^ (m - 1) := by
        apply sumBin1RowNat_fiber_bound m iStar hi' (fun j => F (updateAt j m x)) C
        intro j
        rw [hcomm j x 0, hcomm j x (-1), hcomm j x 1]
        exact hC (updateAt j m x)
      simp only [sumBin1RowNat]
      have h0 := hstep 0; have hm := hstep (-1); have hp := hstep 1
      have hpow : 4 ^ m = 4 ^ (m - 1) * 4 := by rw [← Nat.pow_succ, hm1]
      have h4 : C * (4 ^ (m - 1) * 4) = 4 * (C * 4 ^ (m - 1)) := by ac_rfl
      rw [hpow, h4]
      omega

private theorem sumBin1MatNat_prod_pred (M : Nat) (P : Vec → Bool) :
    ∀ (R : Nat),
    sumBin1MatNat M R (fun J => if allRangeBool R (fun r => P (J r)) then 1 else 0) =
      (sumBin1RowNat M (fun row => if P row then 1 else 0)) ^ R
  | 0 => by simp [sumBin1MatNat, allRangeBool]
  | r + 1 => by
    simp only [sumBin1MatNat]
    have hstep (row : Vec) :
        sumBin1MatNat M r (fun J =>
          if allRangeBool (r + 1) (fun k => P (updateRow J r row k)) then 1 else 0) =
        (if P row then 1 else 0) * (sumBin1RowNat M (fun v => if P v then 1 else 0)) ^ r := by
      have hcongr (J : Mat) :
          allRangeBool (r + 1) (fun k => P (updateRow J r row k)) =
          (allRangeBool r (fun k => P (J k)) && P row) := by
        simp only [allRangeBool]
        have hpref : ∀ m, m ≤ r →
            allRangeBool m (fun k => P (updateRow J r row k)) = allRangeBool m (fun k => P (J k)) := by
          intro m hm; induction m with
          | zero => rfl
          | succ m ihm =>
            rw [allRangeBool, allRangeBool, ihm (by omega)]
            simp only [updateRow, show m ≠ r by omega, ↓reduceIte]
        rw [hpref r (Nat.le_refl r)]; simp [updateRow]
      by_cases hp : P row = true
      · have heq : (fun J => if allRangeBool (r + 1) (fun k => P (updateRow J r row k)) then 1 else 0) =
            (fun J => if allRangeBool r (fun k => P (J k)) then 1 else 0) :=
          funext fun J => by rw [hcongr J, hp, Bool.and_true]
        rw [heq, sumBin1MatNat_prod_pred M P r, hp]; simp
      · have hpf : P row = false := Bool.eq_false_iff.mpr hp
        have heq : (fun J => if allRangeBool (r + 1) (fun k => P (updateRow J r row k)) then 1 else 0) =
            (fun _ => 0) :=
          funext fun J => by rw [hcongr J, hpf]; simp
        rw [heq, sumBin1MatNat_const, Nat.zero_mul, hpf]; simp
    have hfn : (fun row => sumBin1MatNat M r (fun J =>
        if allRangeBool (r + 1) (fun k => P (updateRow J r row k)) then 1 else 0)) =
        (fun row => (if P row then 1 else 0) * (sumBin1RowNat M (fun v => if P v then 1 else 0)) ^ r) :=
      funext hstep
    rw [hfn, sumBin1RowNat_mul_right, Nat.pow_succ, Nat.mul_comm]

private theorem ip_bin1_bound (n1 : Nat) (row u : Vec) (B : Int) (hB : 0 ≤ B)
    (hrow : ∀ i, i < n1 → row i = 0 ∨ row i = -1 ∨ row i = 1)
    (hu : ∀ i, i < n1 → -B ≤ u i ∧ u i ≤ B) :
    -((n1 : Int) * B) ≤ ip n1 row u ∧ ip n1 row u ≤ (n1 : Int) * B := by
  induction n1 with
  | zero => simp [ip, sumR]
  | succ n ih =>
    have hprev := ih (fun i hi => hrow i (by omega)) (fun i hi => hu i (by omega))
    have hr := hrow n (Nat.lt_succ_self n)
    have hvn := hu n (Nat.lt_succ_self n)
    simp only [ip, sumR, Int.natCast_add, Int.add_mul] at hprev ⊢
    rcases hr with h0 | hm | hp
    · rw [h0, Int.zero_mul]; omega
    · rw [hm]; omega
    · rw [hp, Int.one_mul]; omega

private theorem ip_congr_mod (q M : Nat) (J u v : Vec)
    (h : ∀ i, i < M → u i % (q : Int) = v i % (q : Int)) :
    ip M J u % (q : Int) = ip M J v % (q : Int) := by
  induction M with
  | zero => rfl
  | succ m ih =>
    simp only [ip, sumR] at ih ⊢
    rw [Int.add_emod, ih (fun i hi => h i (by omega)), Int.mul_emod, h m (Nat.lt_succ_self m),
      ← Int.mul_emod, ← Int.add_emod]

/-- **Two-Level Kronecker `Bin1^{(2)}` Fractional Reference Clearing (`spliff-verify/src/links/bin1.rs`)**:
Suppose a reduced rational vector `u / d_a` (`2 ≤ d_a ≤ deltaMax`, `gcd(d_a, q) = 1`,
`∀ k < blocks * n1, |u k| ≤ 2 * bColVal`) is fractional in block `bStar < blocks` at
offset `iStar < n1` (`¬ (d_a ∣ u (bStar * n1 + iStar))`), under the 2-level margin
`2 * deltaMax * bProj + 2 * (n1 * bColVal) < q`:
1. **Level 1 (Inner `J_1` Fractional Preservation)**: Each single `Bin1` inner row kills
   the fractionality of block `bStar` (`d_a ∣ ⟨row, u_bStar⟩`) with count `≤ 2 * 4^{n1 - 1}`
   (`≤ 1/2`); across `R1` independent inner rows, all `R1` rows fail to stay fractional
   with probability `≤ 2^{-R1}`.
2. **Level 2 (Outer `J_2` Clearing)**: Conditioned on ANY `J_1` that leaves at least one
   fractional intermediate coordinate `rStar < R1` in block `bStar`, the outer `R2`-row `Bin1`
   matrix `J_2` clears `(V1)` with failure probability `≤ 2^{-R2}`.
3. **Combined Exact Bound**: Over the joint product `(J_1, J_2)` of size
   `4^{R1 * n1 + R2 * (blocks * R1)}`, passing `(V1)` occurs with exact `Frac` probability
   **`≤ Frac.twoNeg R1 + Frac.twoNeg R2`** (`≤ 2^{-255}` at `R1 = R2 = 256`, zero CLT!). -/
theorem kronecker_bin1_fractional_clearing
    (q blocks n1 R1 R2 d_a bStar iStar : Nat) (deltaMax bProj bColVal : Int) (u : Vec)
    (hq3 : 3 ≤ q) (hOdd : q % 2 = 1)
    (hbStar : bStar < blocks) (hiStar : iStar < n1) (hR1 : 0 < R1)
    (hd2 : 2 ≤ d_a) (hdMax : (d_a : Int) ≤ deltaMax) (hCop : Nat.gcd d_a q = 1)
    (hbProj : 0 ≤ bProj) (hbCol : 0 ≤ bColVal)
    (huBnd : ∀ k, k < blocks * n1 → -(2 * bColVal) ≤ u k ∧ u k ≤ 2 * bColVal)
    (hNotDvd : ¬ ((d_a : Int) ∣ u (bStar * n1 + iStar)))
    (hMargin : 2 * deltaMax * bProj + 2 * ((n1 : Int) * bColVal) < (q : Int)) :
    let wMod : Vec := fun i => ctrMod q (modInv (d_a : Int) q * u i)
    let uBlock : Vec := fun i => u (bStar * n1 + i)
    -- (1) Level-1 single inner row: at most `2 * 4^{n1 - 1}` of `4^{n1}` rows are divisible by `d_a`
    (sumBin1RowNat n1 (fun row => if decide ((d_a : Int) ∣ ip n1 row uBlock) then 1 else 0) ≤
      2 * 4 ^ (n1 - 1)) ∧
    -- (2) Level-1 `R1` inner rows: probability all `R1` rows of block `bStar` become divisible is `≤ 2^{-R1}`
    (sumBin1MatNat n1 R1 (fun J1 =>
      if allRangeBool R1 (fun r1 => decide ((d_a : Int) ∣ ip n1 (J1 r1) uBlock)) then 1 else 0) ≤
      (2 * 4 ^ (n1 - 1)) ^ R1) ∧
    -- (3) Combined 2-level Kronecker clearing bound `≤ 2^{-R1} + 2^{-R2}`
    Frac.ofDiv (countKronBin1PassV1 q blocks n1 R1 R2 bProj wMod)
      (4 ^ (R1 * n1 + R2 * (blocks * R1))) ≤
      Frac.twoNeg R1 + Frac.twoNeg R2 := by
  dsimp only
  let wMod : Vec := fun i => ctrMod q (modInv (d_a : Int) q * u i)
  let uBlock : Vec := fun i => u (bStar * n1 + i)
  have hqPos : 0 < q := by omega
  have hInner1 : sumBin1RowNat n1 (fun row => if decide ((d_a : Int) ∣ ip n1 row uBlock) then 1 else 0) ≤
      2 * 4 ^ (n1 - 1) := by
    apply sumBin1RowNat_fiber_bound n1 iStar hiStar _ 2
    intro row
    let S : Int := sumR n1 (fun i => if i = iStar then 0 else row i * uBlock i)
    have hexp (x : Int) : ip n1 (updateAt row iStar x) uBlock = x * uBlock iStar + S := by
      have extract : ∀ n (a : Nat), a < n → ∀ f : Nat → Int,
          sumR n f = f a + sumR n (fun i => if i = a then 0 else f i) := by
        intro n
        induction n with
        | zero => intro _ ha; omega
        | succ n ih =>
          intro a ha f
          simp only [sumR]
          by_cases e : a = n
          · subst e
            have hr : sumR a (fun i => if i = a then 0 else f i) = sumR a f :=
              PositiveConeGram.Extraction.sumR_congr_ext a _ _ (fun i hi => by
                simp [show i ≠ a by omega])
            simp only [↓reduceIte, hr]; omega
          · rw [ih a (by omega) f, ite_eq_right (show n ≠ a by omega)]; omega
      unfold ip
      rw [extract n1 iStar hiStar]
      simp only [updateAt, ↓reduceIte]
      have hrest : sumR n1 (fun i => if i = iStar then 0 else (if i = iStar then x else row i) * uBlock i) = S :=
        PositiveConeGram.Extraction.sumR_congr_ext n1 _ _ (fun i _ => by by_cases e : i = iStar <;> simp [e])
      rw [hrest]
    have h0 : ip n1 (updateAt row iStar 0) uBlock = S := by rw [hexp 0, Int.zero_mul, Int.zero_add]
    have hp : ip n1 (updateAt row iStar 1) uBlock = S + uBlock iStar := by
      rw [hexp 1, Int.one_mul, Int.add_comm]
    have hm : ip n1 (updateAt row iStar (-1)) uBlock = S - uBlock iStar := by
      rw [hexp (-1)]; grind only
    rw [h0, hp, hm]
    by_cases hS : (d_a : Int) ∣ S
    · have hnp : ¬ ((d_a : Int) ∣ (S + uBlock iStar)) := fun h => by
        obtain ⟨k1, hk1⟩ := hS; obtain ⟨k2, hk2⟩ := h
        exact hNotDvd ⟨k2 - k1, by rw [Int.mul_sub]; dsimp only [uBlock] at hk2; omega⟩
      have hnm : ¬ ((d_a : Int) ∣ (S - uBlock iStar)) := fun h => by
        obtain ⟨k1, hk1⟩ := hS; obtain ⟨k2, hk2⟩ := h
        exact hNotDvd ⟨k1 - k2, by rw [Int.mul_sub]; dsimp only [uBlock] at hk2; omega⟩
      simp [hS, hnp, hnm]
    · simp only [hS, decide_false, Bool.false_eq_true, ↓reduceIte, Nat.zero_add, Nat.add_zero]
      split <;> split <;> omega
  have hInnerMat : sumBin1MatNat n1 R1 (fun J1 =>
      if allRangeBool R1 (fun r1 => decide ((d_a : Int) ∣ ip n1 (J1 r1) uBlock)) then 1 else 0) ≤
      (2 * 4 ^ (n1 - 1)) ^ R1 := by
    rw [sumBin1MatNat_prod_pred n1 (fun row => decide ((d_a : Int) ∣ ip n1 row uBlock)) R1]
    exact Nat.pow_le_pow_left hInner1 R1
  refine ⟨hInner1, hInnerMat, ?_⟩
  -- For any `J1` in `Bin1^{R1 × n1}` support, prove outer `J2` clearing when any row of block `bStar` is fractional
  have hOuter (J1 : Mat) (hJ1 : ∀ r, r < R1 → ∀ i, i < n1 → J1 r i = 0 ∨ J1 r i = -1 ∨ J1 r i = 1) :
      sumBin1MatNat (blocks * R1) R2 (fun J2 =>
        if sq R2 (fun r2 => ctrMod q (kronApply blocks n1 R1 J1 J2 wMod r2)) ≤ bProj * bProj
        then 1 else 0) ≤
      (if allRangeBool R1 (fun r1 => decide ((d_a : Int) ∣ ip n1 (J1 r1) uBlock)) then 1 else 0) *
        4 ^ (R2 * (blocks * R1)) +
      2 ^ (2 * R2 * (blocks * R1) - R2) := by
    by_cases hall : allRangeBool R1 (fun r1 => decide ((d_a : Int) ∣ ip n1 (J1 r1) uBlock)) = true
    · rw [hall]; simp only [↓reduceIte, Nat.one_mul]
      have htriv : sumBin1MatNat (blocks * R1) R2 (fun J2 =>
          if sq R2 (fun r2 => ctrMod q (kronApply blocks n1 R1 J1 J2 wMod r2)) ≤ bProj * bProj
          then 1 else 0) ≤ sumBin1MatNat (blocks * R1) R2 (fun _ => 1) :=
        sumBin1MatNat_le _ _ _ _ (fun _ _ => by split <;> omega)
      rw [sumBin1MatNat_const, Nat.one_mul] at htriv
      exact Nat.le_trans htriv (Nat.le_add_right _ _)
    · have hex : ∃ rStar, rStar < R1 ∧ ¬ ((d_a : Int) ∣ ip n1 (J1 rStar) uBlock) := by
        apply Classical.byContradiction
        intro hno
        apply hall
        apply (allRangeBool_iff ..).mpr
        intro r1 hr1
        exact _root_.decide_eq_true (Classical.byContradiction fun nd => hno ⟨r1, hr1, nd⟩)
      obtain ⟨rStar, hrStar, hndStar⟩ := hex
      let v : Vec := kronMid n1 R1 J1 u
      let vMod : Vec := fun idx => ctrMod q (modInv (d_a : Int) q * v idx)
      let idxStar : Nat := bStar * R1 + rStar
      have hidxLt : idxStar < blocks * R1 := by
        have h1 : (bStar + 1) * R1 ≤ blocks * R1 := Nat.mul_le_mul_right R1 hbStar
        rw [Nat.succ_mul] at h1; omega
      have hdiv_r : idxStar / R1 = bStar := by
        dsimp only [idxStar]
        rw [Nat.add_comm, Nat.add_mul_div_right _ _ hR1, Nat.div_eq_of_lt hrStar, Nat.zero_add]
      have hmod_r : idxStar % R1 = rStar := by
        dsimp only [idxStar]
        rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hrStar]
      have hvStarEq : v idxStar = ip n1 (J1 rStar) uBlock := by
        unfold v kronMid uBlock
        rw [hdiv_r, hmod_r]
      have hvBnd : -(2 * ((n1 : Int) * bColVal)) ≤ v idxStar ∧ v idxStar ≤ 2 * ((n1 : Int) * bColVal) := by
        rw [hvStarEq]
        have hb := ip_bin1_bound n1 (J1 rStar) uBlock (2 * bColVal) (by omega) (hJ1 rStar hrStar)
          (fun i hi => huBnd (bStar * n1 + i) (by
            have h1 : (bStar + 1) * n1 ≤ blocks * n1 := Nat.mul_le_mul_right n1 hbStar
            rw [Nat.succ_mul] at h1; omega))
        have hmul : (n1 : Int) * (2 * bColVal) = 2 * ((n1 : Int) * bColVal) := by grind only
        omega
      have hvModEq (idx : Nat) (_hidx : idx < blocks * R1) :
          kronMid n1 R1 J1 wMod idx % (q : Int) = vMod idx % (q : Int) := by
        unfold kronMid vMod v
        have hstep1 : ip n1 (J1 (idx % R1)) (fun i => wMod ((idx / R1) * n1 + i)) % (q : Int) =
            ip n1 (J1 (idx % R1)) (fun i => modInv (d_a : Int) q * u ((idx / R1) * n1 + i)) % (q : Int) :=
          ip_congr_mod q n1 _ _ _ (fun i _ => ctrMod_emod_eq q _ hqPos)
        have hpull : ip n1 (J1 (idx % R1)) (fun i => modInv (d_a : Int) q * u ((idx / R1) * n1 + i)) =
            modInv (d_a : Int) q * ip n1 (J1 (idx % R1)) (fun i => u ((idx / R1) * n1 + i)) := by
          unfold ip
          rw [← PositiveConeGram.Extraction.sumR_mul_left_ext]
          apply PositiveConeGram.Extraction.sumR_congr_ext
          intro i _; exact Int.mul_left_comm _ _ _
        rw [hstep1, hpull, ctrMod_emod_eq q _ hqPos]; rfl
      have hkronEq (J2 : Mat) (r2 : Nat) :
          ctrMod q (kronApply blocks n1 R1 J1 J2 wMod r2) = ctrMod q (ip (blocks * R1) (J2 r2) vMod) := by
        have hmod := ip_congr_mod q (blocks * R1) (J2 r2) (kronMid n1 R1 J1 wMod) vMod hvModEq
        unfold kronApply
        have ht1 := ctrMod_two_mul_abs_lt q (ip (blocks * R1) (J2 r2) (kronMid n1 R1 J1 wMod)) hq3 hOdd
        have ht2 := ctrMod_two_mul_abs_lt q (ip (blocks * R1) (J2 r2) vMod) hq3 hOdd
        have hcm : ctrMod q (ip (blocks * R1) (J2 r2) (kronMid n1 R1 J1 wMod)) % (q : Int) =
            ctrMod q (ip (blocks * R1) (J2 r2) vMod) % (q : Int) := by
          rw [ctrMod_emod_eq q _ hqPos, ctrMod_emod_eq q _ hqPos, hmod]
        exact ctrMod_eq_of_dvd_sub q _ _ hqPos ht1 ht2
          (Int.dvd_of_emod_eq_zero (Int.emod_eq_emod_iff_emod_sub_eq_zero.mp hcm))
      have hclear : countBin1MatPassV1 q R2 (blocks * R1) bProj vMod ≤
          2 ^ (2 * R2 * (blocks * R1) - R2) :=
        (bin1_disjoint_coset_fractional_clearing q R2 (blocks * R1) d_a idxStar
          deltaMax bProj ((n1 : Int) * bColVal) v hq3 hOdd hd2 hdMax hCop hidxLt hbProj
          (Int.mul_nonneg (Int.natCast_nonneg n1) hbCol) hvBnd (hvStarEq ▸ hndStar) hMargin).2.2.1.1
      have heqCount : sumBin1MatNat (blocks * R1) R2 (fun J2 =>
          if sq R2 (fun r2 => ctrMod q (kronApply blocks n1 R1 J1 J2 wMod r2)) ≤ bProj * bProj
          then 1 else 0) = countBin1MatPassV1 q R2 (blocks * R1) bProj vMod := by
        unfold countBin1MatPassV1
        congr 1; funext J2
        have hfn : (fun r2 => ctrMod q (kronApply blocks n1 R1 J1 J2 wMod r2)) =
            (fun r2 => ctrMod q (ip (blocks * R1) (J2 r2) vMod)) := funext (hkronEq J2)
        rw [hfn]
        simp only [decide_eq_true_eq]
      rw [heqCount]
      exact Nat.le_trans hclear (Nat.le_add_left _ _)
  -- Sum over `J1` and assemble `Frac.twoNeg R1 + Frac.twoNeg R2`
  have hTotal : countKronBin1PassV1 q blocks n1 R1 R2 bProj wMod ≤
      (2 * 4 ^ (n1 - 1)) ^ R1 * 4 ^ (R2 * (blocks * R1)) +
      4 ^ (R1 * n1) * 2 ^ (2 * R2 * (blocks * R1) - R2) := by
    unfold countKronBin1PassV1
    have h1 := sumBin1MatNat_le n1 R1 _ _ hOuter
    rw [sumBin1MatNat_add, sumBin1MatNat_mul_right, sumBin1MatNat_const, Nat.mul_comm _ (4 ^ (R1 * n1))] at h1
    exact Nat.le_trans h1 (Nat.add_le_add_right (Nat.mul_le_mul_right _ hInnerMat) _)
  -- Convert `4^a = 2^{2a}` and verify fraction bound cleanly
  have hposTot : 0 < 4 ^ (R1 * n1 + R2 * (blocks * R1)) := Nat.pow_pos (by decide)
  unfold Frac.ofDiv Frac.twoNeg
  rw [dite_eq_left hposTot, Frac.le_def]
  change countKronBin1PassV1 q blocks n1 R1 R2 bProj wMod * (2 ^ R1 * 2 ^ R2) ≤
    (1 * 2 ^ R2 + 1 * 2 ^ R1) * 4 ^ (R1 * n1 + R2 * (blocks * R1))
  have hA : (2 * 4 ^ (n1 - 1)) ^ R1 * 2 ^ R1 = 4 ^ (R1 * n1) := by
    have hn1 : 1 ≤ n1 := by omega
    have h1 : (2 * 4 ^ (n1 - 1)) * 2 = 4 ^ n1 := by
      have : 4 ^ n1 = 4 * 4 ^ (n1 - 1) := by
        conv => lhs; rw [show n1 = (n1 - 1) + 1 by omega, Nat.pow_succ, Nat.mul_comm]
      omega
    rw [← Nat.mul_pow, h1, Nat.mul_comm R1 n1, Nat.pow_mul]
  have hB : 2 ^ (2 * R2 * (blocks * R1) - R2) * 2 ^ R2 = 4 ^ (R2 * (blocks * R1)) := by
    have hge : R2 ≤ 2 * R2 * (blocks * R1) := by
      have hposBR : 1 ≤ blocks * R1 := Nat.mul_pos (by omega) hR1
      have : R2 * 1 ≤ R2 * (2 * (blocks * R1)) := Nat.mul_le_mul_left R2 (by omega)
      rw [Nat.mul_one] at this
      have hcomm : 2 * R2 * (blocks * R1) = R2 * (2 * (blocks * R1)) := by ac_rfl
      omega
    rw [← Nat.pow_add, Nat.sub_add_cancel hge, show 2 * R2 * (blocks * R1) = 2 * (R2 * (blocks * R1)) by ac_rfl,
      Nat.pow_mul]
  calc countKronBin1PassV1 q blocks n1 R1 R2 bProj wMod * (2 ^ R1 * 2 ^ R2)
      ≤ ((2 * 4 ^ (n1 - 1)) ^ R1 * 4 ^ (R2 * (blocks * R1)) +
         4 ^ (R1 * n1) * 2 ^ (2 * R2 * (blocks * R1) - R2)) * (2 ^ R1 * 2 ^ R2) :=
        Nat.mul_le_mul_right _ hTotal
    _ = ((2 * 4 ^ (n1 - 1)) ^ R1 * 2 ^ R1) * (4 ^ (R2 * (blocks * R1)) * 2 ^ R2) +
        (4 ^ (R1 * n1) * 2 ^ R1) * (2 ^ (2 * R2 * (blocks * R1) - R2) * 2 ^ R2) := by
        rw [Nat.add_mul]; congr 1 <;> ac_rfl
    _ = 4 ^ (R1 * n1) * (4 ^ (R2 * (blocks * R1)) * 2 ^ R2) +
        (4 ^ (R1 * n1) * 2 ^ R1) * 4 ^ (R2 * (blocks * R1)) := by rw [hA, hB]
    _ = (1 * 2 ^ R2 + 1 * 2 ^ R1) * 4 ^ (R1 * n1 + R2 * (blocks * R1)) := by
        rw [Nat.pow_add, Nat.add_mul, Nat.one_mul, Nat.one_mul]
        congr 1 <;> ac_rfl

/-! ### 4. Two-Column `hop::fold` 3-Fork Quadratic Vandermonde Extraction (`spliff-verify/src/hop.rs`) -/

private theorem hop_fold_expand {width : Nat} (L₀ L₁ x₀ x₁ : Fin width → R60) (c : R60) :
    dotR60 (fun col k => L₁ col k + mulRq P60 64 c (L₀ col) k)
           (fun col k => x₀ col k + mulRq P60 64 c (x₁ col) k) =
    fun k =>
      dotR60 L₁ x₀ k +
      mulRq P60 64 c (fun j => dotR60 L₀ x₀ j + dotR60 L₁ x₁ j) k +
      mulRq P60 64 (mulRq P60 64 c c) (dotR60 L₀ x₁) k := by
  rw [dotR60_add_row, dotR60_add, dotR60_add, dotR60_scale_row, dotR60_scale_row,
    dotR60_scale, dotR60_scale, ← mulRq_assoc, mulRq_add_right]
  funext k
  grind only

/-- **2-Column `hop::fold` 3-Fork Quadratic Extraction (`spliff-verify/src/hop.rs`)**:
1. **General 3-fork Vandermonde extraction over `R_60`**: From any 3 challenges
   `c₀, c₁, c₂ : R_60` whose pairwise differences `c₁ - c₀`, `c₂ - c₀`, `c₂ - c₁` have
   inverses in `R_60`, if the folded tie identity
   `(L₁ + c_m L₀) · (x₀ + c_m x₁) = E₀ + c_m D + c_m² E₂`
   holds for `m ∈ {0, 1, 2}`, then ALL THREE unmixed terms are uniquely recovered:
   - `D = L₀ · x₀ + L₁ · x₁` (diagonal tie),
   - `E₀ = L₁ · x₀` and `E₂ = L₀ · x₁` (both cross terms).
2. **Concrete quinary instantiation**: Any 3 distinct quinary challenges `q₀, q₁, q₂ : PM.Poly`
   (as sampled by `hop::fold` via `Transcript::draw_quinary_unit`) automatically supply all
   three pairwise inverses via `PM.challenge_units`!
3. **Companion 2-fork commitment extraction (`T_fold = T₀ + c T₁`)**: From any 2 distinct
   quinary challenges `q₀, q₁` where `A · (x₀ + c_m x₁) = T₀ + c_m T₁`, both unmixed
   commitments `A · x₀ = T₀` and `A · x₁ = T₁` are recovered! -/
theorem two_column_hop_three_fork_sound {width : Nat}
    (L₀ L₁ x₀ x₁ : Fin width → R60) (D E₀ E₂ : R60) :
    -- (1) General 3-fork Vandermonde extraction over `R_60`
    (∀ (c₀ c₁ c₂ u₁₀ u₂₀ u₂₁ : R60),
      mulRq P60 64 u₁₀ (fun k => c₁ k - c₀ k) = oneRq P60 64 →
      mulRq P60 64 u₂₀ (fun k => c₂ k - c₀ k) = oneRq P60 64 →
      mulRq P60 64 u₂₁ (fun k => c₂ k - c₁ k) = oneRq P60 64 →
      (∀ c ∈ [c₀, c₁, c₂],
        dotR60 (fun col k => L₁ col k + mulRq P60 64 c (L₀ col) k)
               (fun col k => x₀ col k + mulRq P60 64 c (x₁ col) k) =
        fun k => E₀ k + mulRq P60 64 c D k + mulRq P60 64 (mulRq P60 64 c c) E₂ k) →
      D = (fun k => dotR60 L₀ x₀ k + dotR60 L₁ x₁ k) ∧
      E₀ = dotR60 L₁ x₀ ∧
      E₂ = dotR60 L₀ x₁) ∧
    -- (2) Quinary challenge specialization (`PM.challenge_units` supplies all 3 inverses)
    (∀ (q₀ q₁ q₂ : PM.Poly), PM.short q₀ → PM.short q₁ → PM.short q₂ →
      q₀ ≠ q₁ → q₀ ≠ q₂ → q₁ ≠ q₂ →
      (∀ q ∈ [q₀, q₁, q₂],
        let c := intToRq P60 64 q
        dotR60 (fun col k => L₁ col k + mulRq P60 64 c (L₀ col) k)
               (fun col k => x₀ col k + mulRq P60 64 c (x₁ col) k) =
        fun k => E₀ k + mulRq P60 64 c D k + mulRq P60 64 (mulRq P60 64 c c) E₂ k) →
      D = (fun k => dotR60 L₀ x₀ k + dotR60 L₁ x₁ k) ∧
      E₀ = dotR60 L₁ x₀ ∧
      E₂ = dotR60 L₀ x₁) ∧
    -- (3) 2-fork commitment unmixing: `A · (x₀ + c x₁) = T₀ + c T₁` for 2 distinct quinary `q₀ ≠ q₁`
    (∀ {rank : Nat} (A : Fin rank → Fin width → R60) (T₀ T₁ : Fin rank → R60)
       (q₀ q₁ : PM.Poly), PM.short q₀ → PM.short q₁ → q₀ ≠ q₁ →
      (∀ q ∈ [q₀, q₁],
        let c := intToRq P60 64 q
        ∀ r : Fin rank,
          dotR60 (A r) (fun col k => x₀ col k + mulRq P60 64 c (x₁ col) k) =
          fun k => T₀ r k + mulRq P60 64 c (T₁ r) k) →
      (∀ r : Fin rank, dotR60 (A r) x₀ = T₀ r) ∧
      (∀ r : Fin rank, dotR60 (A r) x₁ = T₁ r)) := by
  have hGeneral :
      ∀ (c₀ c₁ c₂ u₁₀ u₂₀ u₂₁ : R60),
        mulRq P60 64 u₁₀ (fun k => c₁ k - c₀ k) = oneRq P60 64 →
        mulRq P60 64 u₂₀ (fun k => c₂ k - c₀ k) = oneRq P60 64 →
        mulRq P60 64 u₂₁ (fun k => c₂ k - c₁ k) = oneRq P60 64 →
        (∀ c ∈ [c₀, c₁, c₂],
          dotR60 (fun col k => L₁ col k + mulRq P60 64 c (L₀ col) k)
                 (fun col k => x₀ col k + mulRq P60 64 c (x₁ col) k) =
          fun k => E₀ k + mulRq P60 64 c D k + mulRq P60 64 (mulRq P60 64 c c) E₂ k) →
        D = (fun k => dotR60 L₀ x₀ k + dotR60 L₁ x₁ k) ∧
        E₀ = dotR60 L₁ x₀ ∧
        E₂ = dotR60 L₀ x₁ := by
    intro c₀ c₁ c₂ u₁₀ u₂₀ u₂₁ hu₁₀ hu₂₀ hu₂₁ h3
    let Δ₀ : R60 := fun k => dotR60 L₁ x₀ k - E₀ k
    let Δ₁ : R60 := fun k => (dotR60 L₀ x₀ k + dotR60 L₁ x₁ k) - D k
    let Δ₂ : R60 := fun k => dotR60 L₀ x₁ k - E₂ k
    have hpoly (c : R60) (hc : c ∈ [c₀, c₁, c₂]) :
        (fun k => Δ₀ k + mulRq P60 64 c Δ₁ k + mulRq P60 64 (mulRq P60 64 c c) Δ₂ k) =
        zeroRq P60 64 := by
      have heq := h3 c hc
      rw [hop_fold_expand] at heq
      funext k
      have hk := congrFun heq k
      have h1 := congrFun (mulRq_sub_right c (fun j => dotR60 L₀ x₀ j + dotR60 L₁ x₁ j) D) k
      have h2 := congrFun (mulRq_sub_right (mulRq P60 64 c c) (dotR60 L₀ x₁) E₂) k
      change Δ₀ k + mulRq P60 64 c Δ₁ k + mulRq P60 64 (mulRq P60 64 c c) Δ₂ k = 0
      dsimp only [Δ₀, Δ₁, Δ₂]
      rw [h1, h2]
      grind only
    have hdiff_factor (a b : R60) (ha : a ∈ [c₀, c₁, c₂]) (hb : b ∈ [c₀, c₁, c₂]) :
        mulRq P60 64 (fun k => a k - b k)
          (fun k => Δ₁ k + mulRq P60 64 (fun j => a j + b j) Δ₂ k) = zeroRq P60 64 := by
      have hpa := hpoly a ha
      have hpb := hpoly b hb
      have hsq : mulRq P60 64 (fun k => a k - b k) (fun k => a k + b k) =
          fun k => mulRq P60 64 a a k - mulRq P60 64 b b k := by
        rw [mulRq_add_right, mulRq_sub_left, mulRq_sub_left, mulRq_comm b a]
        funext k; grind only
      rw [mulRq_add_right, ← mulRq_assoc, hsq, mulRq_sub_left, mulRq_sub_left]
      funext k
      have hka := congrFun hpa k
      have hkb := congrFun hpb k
      change (mulRq P60 64 a Δ₁ k - mulRq P60 64 b Δ₁ k) +
          (mulRq P60 64 (mulRq P60 64 a a) Δ₂ k - mulRq P60 64 (mulRq P60 64 b b) Δ₂ k) = 0
      change Δ₀ k + mulRq P60 64 a Δ₁ k + mulRq P60 64 (mulRq P60 64 a a) Δ₂ k = 0 at hka
      change Δ₀ k + mulRq P60 64 b Δ₁ k + mulRq P60 64 (mulRq P60 64 b b) Δ₂ k = 0 at hkb
      grind only
    have hlin10 : (fun k => Δ₁ k + mulRq P60 64 (fun j => c₁ j + c₀ j) Δ₂ k) = zeroRq P60 64 := by
      have hf := congrArg (mulRq P60 64 u₁₀) (hdiff_factor c₁ c₀ (.tail _ (.head _)) (.head _))
      rwa [← mulRq_assoc, hu₁₀, mulRq_one_left, mulRq_zero_right] at hf
    have hlin20 : (fun k => Δ₁ k + mulRq P60 64 (fun j => c₂ j + c₀ j) Δ₂ k) = zeroRq P60 64 := by
      have hf := congrArg (mulRq P60 64 u₂₀)
        (hdiff_factor c₂ c₀ (.tail _ (.tail _ (.head _))) (.head _))
      rwa [← mulRq_assoc, hu₂₀, mulRq_one_left, mulRq_zero_right] at hf
    have hΔ2_mul : mulRq P60 64 (fun k => c₂ k - c₁ k) Δ₂ = zeroRq P60 64 := by
      have hsub : (fun k => c₂ k - c₁ k) = fun k => (c₂ k + c₀ k) - (c₁ k + c₀ k) :=
        funext fun k => by grind only
      rw [hsub, mulRq_sub_left]
      funext k
      have h1 := congrFun hlin10 k
      have h2 := congrFun hlin20 k
      change mulRq P60 64 (fun j => c₂ j + c₀ j) Δ₂ k - mulRq P60 64 (fun j => c₁ j + c₀ j) Δ₂ k = 0
      change Δ₁ k + mulRq P60 64 (fun j => c₁ j + c₀ j) Δ₂ k = 0 at h1
      change Δ₁ k + mulRq P60 64 (fun j => c₂ j + c₀ j) Δ₂ k = 0 at h2
      grind only
    have hΔ2 : Δ₂ = zeroRq P60 64 := by
      have hf := congrArg (mulRq P60 64 u₂₁) hΔ2_mul
      rwa [← mulRq_assoc, hu₂₁, mulRq_one_left, mulRq_zero_right] at hf
    have hΔ1 : Δ₁ = zeroRq P60 64 := by
      funext k
      have h1 := congrFun hlin10 k
      change Δ₁ k + mulRq P60 64 (fun j => c₁ j + c₀ j) Δ₂ k = 0 at h1
      rw [hΔ2, mulRq_zero_right] at h1
      change Δ₁ k + 0 = 0 at h1
      exact (Fin.add_zero (Δ₁ k)).symm.trans h1
    have hΔ0 : Δ₀ = zeroRq P60 64 := by
      funext k
      have h0 := congrFun (hpoly c₀ (.head _)) k
      change Δ₀ k + mulRq P60 64 c₀ Δ₁ k + mulRq P60 64 (mulRq P60 64 c₀ c₀) Δ₂ k = 0 at h0
      rw [hΔ1, hΔ2, mulRq_zero_right, mulRq_zero_right] at h0
      change Δ₀ k + 0 + 0 = 0 at h0
      rw [Fin.add_zero, Fin.add_zero] at h0
      exact h0
    refine ⟨funext fun k => ?_, funext fun k => ?_, funext fun k => ?_⟩
    · have := congrFun hΔ1 k; dsimp only [Δ₁, zeroRq] at this; grind only
    · have := congrFun hΔ0 k; dsimp only [Δ₀, zeroRq] at this; grind only
    · have := congrFun hΔ2 k; dsimp only [Δ₂, zeroRq] at this; grind only
  have hDiffRq (a b : PM.Poly) :
      intToRq P60 64 (fun i => a i - b i) = fun k => intToRq P60 64 a k - intToRq P60 64 b k := by
    obtain ⟨_, hAdd, hNeg, _⟩ := paper% intToFq_hom P60
    funext k
    change paper% intToFq P60 (a k - b k) = paper% intToFq P60 (a k) - paper% intToFq P60 (b k)
    rw [Int.sub_eq_add_neg, hAdd, hNeg]
    grind only
  refine ⟨hGeneral, ?_, ?_⟩
  · intro q₀ q₁ q₂ hs0 hs1 hs2 h01 h02 h12 hq3
    have hu10 : mulRq P60 64 (invRq P60 3 ZETA16 (intToRq P60 64 fun i => q₁ i - q₀ i))
        (fun k => intToRq P60 64 q₁ k - intToRq P60 64 q₀ k) = oneRq P60 64 := by
      rw [← hDiffRq q₁ q₀]; exact (PM.challenge_units q₁ q₀ hs1 hs0 (Ne.symm h01)).2
    have hu20 : mulRq P60 64 (invRq P60 3 ZETA16 (intToRq P60 64 fun i => q₂ i - q₀ i))
        (fun k => intToRq P60 64 q₂ k - intToRq P60 64 q₀ k) = oneRq P60 64 := by
      rw [← hDiffRq q₂ q₀]; exact (PM.challenge_units q₂ q₀ hs2 hs0 (Ne.symm h02)).2
    have hu21 : mulRq P60 64 (invRq P60 3 ZETA16 (intToRq P60 64 fun i => q₂ i - q₁ i))
        (fun k => intToRq P60 64 q₂ k - intToRq P60 64 q₁ k) = oneRq P60 64 := by
      rw [← hDiffRq q₂ q₁]; exact (PM.challenge_units q₂ q₁ hs2 hs1 (Ne.symm h12)).2
    apply hGeneral (intToRq P60 64 q₀) (intToRq P60 64 q₁) (intToRq P60 64 q₂)
      (invRq P60 3 ZETA16 (intToRq P60 64 fun i => q₁ i - q₀ i))
      (invRq P60 3 ZETA16 (intToRq P60 64 fun i => q₂ i - q₀ i))
      (invRq P60 3 ZETA16 (intToRq P60 64 fun i => q₂ i - q₁ i)) hu10 hu20 hu21
    intro c hc
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hc
    rcases hc with rfl | rfl | rfl
    · exact hq3 q₀ (.head _)
    · exact hq3 q₁ (.tail _ (.head _))
    · exact hq3 q₂ (.tail _ (.tail _ (.head _)))
  · intro rank A T₀ T₁ q₀ q₁ hs0 hs1 h01 hq2
    let c₀ := intToRq P60 64 q₀
    let c₁ := intToRq P60 64 q₁
    let u₁₀ := invRq P60 3 ZETA16 (intToRq P60 64 fun i => q₁ i - q₀ i)
    have hu10 : mulRq P60 64 u₁₀ (fun k => c₁ k - c₀ k) = oneRq P60 64 := by
      rw [← hDiffRq q₁ q₀]; exact (PM.challenge_units q₁ q₀ hs1 hs0 (Ne.symm h01)).2
    have hAx1 : ∀ r : Fin rank, dotR60 (A r) x₁ = T₁ r := by
      intro r
      have h0 := hq2 q₀ (.head _) r
      have h1 := hq2 q₁ (.tail _ (.head _)) r
      rw [dotR60_add, dotR60_scale] at h0 h1
      have hsub : mulRq P60 64 (fun k => c₁ k - c₀ k) (fun k => dotR60 (A r) x₁ k - T₁ r k) =
          zeroRq P60 64 := by
        rw [mulRq_sub_right, mulRq_sub_left, mulRq_sub_left]
        funext k
        have hk0 := congrFun h0 k
        have hk1 := congrFun h1 k
        change (mulRq P60 64 c₁ (dotR60 (A r) x₁) k - mulRq P60 64 c₀ (dotR60 (A r) x₁) k) -
          (mulRq P60 64 c₁ (T₁ r) k - mulRq P60 64 c₀ (T₁ r) k) = 0
        grind only
      have hmul := congrArg (mulRq P60 64 u₁₀) hsub
      rw [← mulRq_assoc, hu10, mulRq_one_left, mulRq_zero_right] at hmul
      funext k
      have hk := congrFun hmul k
      change dotR60 (A r) x₁ k - T₁ r k = 0 at hk
      grind only
    refine ⟨fun r => ?_, hAx1⟩
    have h0 := hq2 q₀ (.head _) r
    rw [dotR60_add, dotR60_scale, hAx1 r] at h0
    funext k
    have hk := congrFun h0 k
    grind only

end Spliff.UnifiedProtocol
