import Spliff.SingleRingZeroBridge
import Spliff.ZeroKnowledge.Base

/-! Integer rows, off-diagonal Gram calculus, 3-ring projection soundness,
    Hotwire cycle coverage, and composed SPLF60 v0.3.0 equations.
    The standalone B4 branch uses two split-key residuals. The linked
    pre-fold theorems below are conditional on their single-residue
    hypotheses. The two-column hop at the end is historical.
    Coordinates follow `Spliff.mle` (least significant bit first).

    The host selects `folded/hiding/v6`, `folded/hiding/v6/k1024` or
    `folded/b4/hiding/v4`. It draws `tensor-bin1/v3` after `folded/u-c`
    and `shared-alpha` after `folded/u-ygz`. B4 also binds `folded/u-z`
    before `folded/u-0` and draws separate `b4/lo` and `b4/hi` weights.
    The equations take these challenges as inputs. -/
namespace Spliff.UnifiedProtocol
open Spliff.SingleRingZeroBridge Lean.Grind PositiveConeGram.Gates
open PositiveConeGram.SchwartzZippel
set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 800000

/-- The three-axis folded projection and the two-prime B4 image. The explicit
SPLL60 protocol has a separate pair of 256-row projections. -/
def BIN1_R : Nat := V03.tensorRows
def B4_RANK : Nat := V03.b4Rank
def foldedTau : Nat := 18
def Z_BASE : Int := 181

/-- Z uses one signed W0 digit except on PM60 panels with K > 128. The low
plane of a split response precedes the high plane for each challenge. -/
def zPlanes (b4 : Bool) (k : Nat) : Nat :=
  if k ≤ 128 || b4 then 1 else 2

def zResponse (b4 : Bool) (k h : Nat) (d : Nat → Int) : Int :=
  if zPlanes b4 k == 1 then d h else d (2*h) + Z_BASE * d (2*h+1)

theorem folded_dimensions :
    B4_RANK * 2 * 256 = 3072 ∧ BIN1_R / 64 = 12 ∧
    zPlanes false 128 * foldedTau = 18 ∧ zPlanes false 1024 * foldedTau = 36 ∧
    zPlanes true 1024 * foldedTau = 18 := by decide

/-- The B4 key stream uses `spliff/b4/key` at index zero. The same Shoup
pair represents a key coefficient or an odd-root twiddle. The Metal and
Vulkan butterflies can pass either lazy output to the next high multiply. -/
theorem b4_shoup (p w x : Nat) (hp : p = 2013265921 ∨ p = 2130706433)
    (hw : w < p) (hx : x < 2*p) :
    let k := w * 2^32 / p
    let q := x * k / 2^32
    let y := x * w - q * p
    k < 2^32 ∧ q*p ≤ x*w ∧ y < 2*p ∧ 2*p < 2^32 ∧
      (if y ≥ p then y - p else y) = x*w % p := by
  intro k q y
  have pos : 0 < p := by omega
  have key : w * 2^32 % p + p*k = w * 2^32 := Nat.mod_add_div _ _
  have high : x*k % 2^32 + 2^32*q = x*k := Nat.mod_add_div _ _
  have eq : x * (w * 2^32 % p) + p * (x*k % 2^32) + 2^32 * (q*p) =
      2^32 * (x*w) := by
    calc
      _ = x * (w * 2^32 % p) + p * (x*k % 2^32 + 2^32*q) := by
        rw [Nat.mul_add, ← Nat.add_assoc]
        ac_rfl
      _ = x * (w * 2^32 % p + p*k) := by rw [high, Nat.mul_add]; ac_rfl
      _ = _ := by rw [key]; ac_rfl
  have rem := Nat.mul_le_mul (show x ≤ 2^32 by omega)
    (Nat.le_of_lt (Nat.mod_lt (w * 2^32) pos))
  have low := Nat.mod_lt (x*k) (show 0 < 2^32 by decide)
  have bounds : k < 2^32 ∧ q*p ≤ x*w ∧ y < 2*p := by
    unfold y
    rcases hp with rfl | rfl <;> omega
  obtain ⟨hk, hq, hy⟩ := bounds
  refine ⟨hk, hq, hy, by omega, ?_⟩
  have decomp : x*w = y + q*p := by unfold y; omega
  conv => rhs; rw [decomp, Nat.add_mul_mod_self_right]
  split
  · rw [Nat.mod_eq_sub_mod (by omega), Nat.mod_eq_of_lt (by omega)]
  · exact (Nat.mod_eq_of_lt (by omega)).symm

/-- Each lane canonicalizes the first input and the Shoup product.
Both lazy outputs and the intermediate sum before subtraction fit a u32. -/
theorem b4_butterfly (p w u x : Nat) (hp : p = 2013265921 ∨ p = 2130706433)
    (hw : w < p) (hu : u < 2*p) (hx : x < 2*p) :
    let a := if u ≥ p then u - p else u
    let y := x*w - x * (w * 2^32 / p) / 2^32 * p
    let b := if y ≥ p then y - p else y
    a = u % p ∧ b = x*w % p ∧ a+b < 2*p ∧ b ≤ a+p ∧ a+p < 2^32 ∧ a+p-b < 2*p := by
  intro a y b
  obtain ⟨_, _, _, size, product⟩ := b4_shoup p w x hp hw hx
  have canon : a = u % p := by
    unfold a
    split
    · rw [Nat.mod_eq_sub_mod (by omega), Nat.mod_eq_of_lt (by omega)]
    · exact (Nat.mod_eq_of_lt (by omega)).symm
  have pos : 0 < p := by omega
  have ha : a < p := canon ▸ Nat.mod_lt u pos
  have hb : b < p := by rw [show b = x*w % p from product]; exact Nat.mod_lt _ pos
  exact ⟨canon, product, by omega⟩

/-! ## Three independent Bin1 factors per row -/

/-- One bit of the support and negative masks produced by the tensor
kernel. Subtracting the negative population after the XOR popcount
recovers the signed product, even when a factor vanishes. -/
theorem tensor_mask_bit (a b c : Int) (w : Bool)
    (ha : a = -1 ∨ a = 0 ∨ a = 1) (hb : b = -1 ∨ b = 0 ∨ b = 1)
    (hc : c = -1 ∨ c = 0 ∨ c = 1) :
    let s := a * b
    let support := decide (s ≠ 0 ∧ c ≠ 0)
    let neg := decide (if s < 0 then c > 0 else s > 0 ∧ c < 0)
    (((w ^^ neg) && support).toNat : Int) - neg.toNat = w.toNat * (s * c) := by
  rcases ha with rfl | rfl | rfl <;> rcases hb with rfl | rfl | rfl <;>
    rcases hc with rfl | rfl | rfl <;> cases w <;> decide

/-- CUDA and Metal subtract two disjoint populations for the inner axis
and multiply by the signs of the remaining axes. Metal folds short
trailing axes into the masks to form complete 32-bit words. -/
theorem tensor_disjoint_bit (s c : Int) (w : Bool) (hc : c = -1 ∨ c = 0 ∨ c = 1) :
    s * (((w && decide (c = 1)).toNat : Int) - (w && decide (c = -1)).toNat) =
      w.toNat * (s * c) := by
  rcases hc with rfl | rfl | rfl <;> cases w <;> simp

/-- The resident trace fits in 4 GiB across all tables. Each of the K
columns contributes at most one signed unit per bit to a projection.
The same bound covers the partial sums before the warp reduction. -/
theorem tensor_resident_i32 (k words : Nat) (y : Int) (hk : 32 ≤ k)
    (hsize : words * k * 8 ≤ 2^32) (hy : y.natAbs ≤ words * 64) :
    y.natAbs ≤ 2^30 ∧ y.natAbs < 2^31 := by
  have := Nat.mul_le_mul_left words hk
  omega

/-- Raising to the fifth power expresses 147.8 bits exactly, since 5·147.8 = 739.
The two estimates count live rows only. Padding Y to 16 rings adds no trials. -/
theorem tensor_bin1_rates :
    BIN1_R = 768 ∧ (7 ^ BIN1_R)^5 * 2^739 < (8 ^ BIN1_R)^5 ∧
    7^1024 * 2^197 < 8^1024 := by
  decide +kernel

/-- Convert the three-factor bound on the joint pass count into exact
integer inequalities for the two supported row budgets. -/
theorem tensor_bin1_clearing (pass draws : Nat → Nat)
    (pos : ∀ r, 0 < draws r)
    (count : ∀ r, 8^r * pass r ≤ 7^r * draws r) :
    (pass BIN1_R)^5 * 2^739 < (draws BIN1_R)^5 ∧
    pass 1024 * 2^197 < draws 1024 := by
  have lift (r n k : Nat) (tail : (7^r)^n * 2^k < (8^r)^n) :
      (pass r)^n * 2^k < (draws r)^n := by
    have bound := Nat.pow_le_pow_left (count r) n
    rw [Nat.mul_pow, Nat.mul_pow] at bound
    apply Nat.lt_of_mul_lt_mul_left (a := (8^r)^n)
    rw [← Nat.mul_assoc]
    apply Nat.lt_of_le_of_lt (Nat.mul_le_mul_right _ bound)
    rw [Nat.mul_right_comm]
    exact Nat.mul_lt_mul_of_pos_right tail (Nat.pow_pos (pos r))
  refine ⟨lift BIN1_R 5 739 tensor_bin1_rates.2.1, ?_⟩
  simpa only [Nat.pow_one] using
    lift 1024 1 197 (by simpa only [Nat.pow_one] using tensor_bin1_rates.2.2)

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

/-! ## Folded response layout -/

/-- The coefficients come from accepted bytes 0 through 254, shifted by 127. -/
def foldedZ {K : Nat} (w : Fin K → Int) (α : Nat → Fin K → Int) (h : Nat) : Int :=
  finSum fun i => w i * α h i

private theorem foldedZ_bound {K : Nat} (w : Fin K → Int) (α : Nat → Fin K → Int)
    (bit : ∀ i, w i = 0 ∨ w i = 1) (small : ∀ h i, (α h i).natAbs ≤ 127) (h : Nat) :
    (foldedZ w α h).natAbs ≤ K * 127 :=
  dotBound (a := 1) w (α h) (fun i => by rcases bit i with e | e <;> simp [e]) (small h)

/-- Segment length before packing, with the panel and ring axes already padded. -/
def zSegment (k panels rings : Nat) := zPlanes false k * foldedTau * panels * rings

/-- At most 128 live columns fit directly in the signed 15-bit interval.
Holding the padded axes fixed halves the length of each PM60 segment. -/
theorem folded_z_one_plane {K : Nat} (hk : K ≤ 128) (w : Fin K → Int)
    (α : Nat → Fin K → Int) (bit : ∀ i, w i = 0 ∨ w i = 1)
    (small : ∀ h i, (α h i).natAbs ≤ 127) (panels rings : Nat) :
    zPlanes false K = 1 ∧ 2 * zSegment K panels rings = zSegment 1024 panels rings ∧
    ∀ h, (foldedZ w α h).natAbs ≤ 16256 ∧ (foldedZ w α h).natAbs ≤ 16383 ∧
      zResponse false K h (foldedZ w α) = foldedZ w α h := by
  have one : zPlanes false K = 1 := by simp [zPlanes, hk]
  refine ⟨one, ?_, fun h => ?_⟩
  · unfold zSegment
    rw [one, show zPlanes false 1024 = 2 by decide, Nat.one_mul, ← Nat.mul_assoc, ← Nat.mul_assoc]
  · have := foldedZ_bound w α bit small h
    exact ⟨by omega, by omega, by simp [zResponse, one]⟩

/-- Low digit followed by high digit, as in the shifted division in decomp_z_181. -/
def zSplit181 (z : Nat → Int) (i : Nat) : Int :=
  let shifted := z (i / 2) + 90 + 90 * Z_BASE
  (if i % 2 = 0 then shifted % Z_BASE else shifted / Z_BASE) - 90

/-- The raw wide accumulator fits i32. The verifier's linear weights recover
its full range with a centered low digit and a high digit of magnitude ≤ 718.
The prover additionally checks the balanced range of the high digit. -/
theorem folded_z_two_planes (w : Fin 1024 → Int) (α : Nat → Fin 1024 → Int)
    (bit : ∀ i, w i = 0 ∨ w i = 1) (small : ∀ h i, (α h i).natAbs ≤ 127) :
    let z := foldedZ w α
    let d := zSplit181 z
    zPlanes false 1024 = 2 ∧ ∀ h, (z h).natAbs ≤ 130048 ∧
      (d (2*h)).natAbs ≤ 90 ∧ (d (2*h+1)).natAbs ≤ 718 ∧
      zResponse false 1024 h d = z h := by
  intro z d
  refine ⟨by decide, fun h => ?_⟩
  have bound : (z h).natAbs ≤ 1024 * 127 := foldedZ_bound w α bit small h
  rw [zResponse, ite_eq_right (by decide)]
  simp only [d, zSplit181, Z_BASE,
    show (2*h)/2 = h by omega, show (2*h+1)/2 = h by omega,
    show (2*h)%2 = 0 by omega, show (2*h+1)%2 = 1 by omega, ↓reduceIte,
    Nat.one_ne_zero]
  omega

/-- Exact acceptance guard and unique balanced decomposition of the Rust codec.
In particular the bound on the raw accumulator alone cannot discharge the guard. -/
theorem z_base181_codec_iff (z : Nat → Int) (h : Nat) :
    let shifted := z h + 90 + 90 * Z_BASE
    let d := zSplit181 z
    (0 ≤ shifted ∧ shifted < Z_BASE * Z_BASE ↔ (z h).natAbs ≤ 16380) ∧
    ((z h).natAbs ≤ 16380 ↔
      (d (2*h)).natAbs ≤ 90 ∧ (d (2*h+1)).natAbs ≤ 90 ∧
      z h = d (2*h) + Z_BASE * d (2*h+1)) ∧
    ∀ lo hi : Int, lo.natAbs ≤ 90 → hi.natAbs ≤ 90 → z h = lo + Z_BASE * hi →
      lo = d (2*h) ∧ hi = d (2*h+1) := by
  simp only [zSplit181, Z_BASE, show (2*h)/2 = h by omega, show (2*h+1)/2 = h by omega,
    show (2*h)%2 = 0 by omega, show (2*h+1)%2 = 1 by omega, ↓reduceIte, Nat.one_ne_zero]
  refine ⟨by omega, by omega, ?_⟩
  intro lo hi hlo hhi he
  omega

/-- Dense, zero-padded response weights. In the split layout the digit
selector is the least significant variable of the MLE. -/
def zPlaneWeight {X : Type} [CommRing X] (k : Nat) (w : Nat → X) (i : Nat) : X :=
  let padded := fun j => if j < foldedTau then w j else 0
  if zPlanes false k == 1 then padded i
  else padded (i / 2) * (if i % 2 = 0 then 1 else 181)

/-- The factor used by eval_z_planes, including padding past response 17. -/
theorem eval_z_planes {X : Type} [CommRing X] (k : Nat) (w : Nat → X)
    (x : X) (r : List X) :
    let weight := mle (fun j => if j < foldedTau then w j else 0) r
    mle (zPlaneWeight k w) (if k ≤ 128 then r else x :: r) =
      if k ≤ 128 then weight else weight * (1 - x + x * 181) := by
  intro weight
  by_cases hk : k ≤ 128
  · unfold zPlaneWeight
    simp [zPlanes, hk, weight]
  rw [ite_eq_right hk, ite_eq_right hk, mle]
  have pair : restrictBit x (zPlaneWeight k w) =
      fun j => (if j < foldedTau then w j else 0) * (1 - x + x * 181) := by
    funext j
    simp [restrictBit, zPlaneWeight, zPlanes, hk, show (2*j+1)/2 = j by omega,
      show (2*j+1)%2 = 1 by omega, Nat.mul_div_cancel_left _ (by decide : 0 < 2)]
    grind only
  rw [pair]
  exact mle_mul_const _ _ _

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

/-- The two NTT roots have order 512. Four products and one canonical
residue fit a u64. Each split dot, even with signed i16 input and all
32 stacked panels, lies in the centered interval of the CRT product. -/
theorem b4_transform_bounds :
    949217896^256 % 2013265921 = 2013265920 ∧
    665670555^256 % 2130706433 = 2130706432 ∧
    4 * 2130706432^2 + 2130706432 < 2^64 ∧
    2 * (32 * 32768) * 65024 * 32768 < 2013265921 * 2130706433 := by
  decide +kernel

/-- The CUDA reciprocal product can underestimate the quotient by one.
The low word of the subtraction therefore contains the full remainder
before the final conditional subtraction, even when the quotient wraps. -/
theorem b4_reciprocal (p v : Nat) (hp : p = 2013265921 ∨ p = 2130706433) (hv : v < 2^64) :
    let q := v * ((2^64 - 1) / p) / 2^64
    let r := v - q * p
    q * p ≤ v ∧ r < 2*p ∧ 2*p < 2^32 ∧ (if r ≥ p then r - p else r) = v % p := by
  intro q r
  have h : q * p ≤ v ∧ r < 2*p ∧ 2*p < 2^32 := by
    unfold r q
    rcases hp with rfl | rfl <;> omega
  refine ⟨h.1, h.2.1, h.2.2, ?_⟩
  have eq : v = r + q * p := (Nat.sub_add_cancel h.1).symm
  conv => rhs; rw [eq, Nat.add_mul_mod_self_right]
  split
  · rw [Nat.mod_eq_sub_mod (by omega), Nat.mod_eq_of_lt (by omega)]
  · exact (Nat.mod_eq_of_lt (by omega)).symm

/-- The key transform splits canonical coefficients before applying
the negacyclic sign. Both moduli have low digit one. -/
theorem b4_key_digits (p a : Nat) (hp : p = 2013265921 ∨ p = 2130706433) (ha : a < p) :
    p = 1 + 32768 * (p / 32768) ∧
    a = a % 32768 + 32768 * (a / 32768) ∧
    a % 32768 ≤ 32767 ∧ a / 32768 ≤ 65024 := by
  omega

/-- The host subtracts C·Alpha from the centered low dot before taking
its balanced remainder. Exact division of the second residual gives q₁. -/
theorem b4_split_quotient (lo hi image p : Int) (hp : p = 2013265921 ∨ p = 2130706433) :
    let q₀ := (lo - image + 16384) % 32768 - 16384
    let t := (lo - image - q₀) / 32768
    let q := hi + t - (p / 32768) * q₀
    (-16384 : Int) ≤ q₀ ∧ q₀ < 16384 ∧ lo - image - q₀ - 32768*t = 0 ∧
    (q % p = 0 → hi + t - (p / 32768) * q₀ - p * (q / p) = 0) := by
  dsimp only
  rcases hp with rfl | rfl <;> omega

/-- The two full digit boxes in `b4_folded::residual_bounds`. The dot
length counts padded wires across the panels in one packed group. -/
def b4ResidualBounds (m : Nat) : Nat × Nat :=
  let p := 2130706433
  let b := 32768
  let c := 2048
  let t := 4096
  let q := 512
  let lo := m * (b - 1) + 1024 * 127 * (1 + c + c*c) + 1 + b * (1 + t + t*t)
  let hi := m * (p / b) + (1 + t + t*t) + p / b + p * (1 + q)
  (lo * 16384, hi * 16384)

private theorem b4_residual_cap (m : Nat) (hm : m ≤ 1048576) :
    (b4ResidualBounds m).1 < P60 / 2 ∧ (b4ResidualBounds m).2 < P60 / 2 := by
  have cap : (b4ResidualBounds 1048576).1 < P60 / 2 ∧
      (b4ResidualBounds 1048576).2 < P60 / 2 := by decide +kernel
  refine ⟨Nat.lt_of_le_of_lt ?_ cap.1, Nat.lt_of_le_of_lt ?_ cap.2⟩ <;>
    simp only [b4ResidualBounds] <;> omega

/-- Both residuals lift for every admitted pack. Even after rounding
the width up to whole B4 rings, a pack of eight always fits. -/
theorem b4_keccak_131072_wire_residual_nowrap (width pack stride : Nat)
    (hw : width ≤ 131072) (hm : pack * stride ≤ 1048576) :
    (b4ResidualBounds (pack * stride)).1 < P60 / 2 ∧
    (b4ResidualBounds (pack * stride)).2 < P60 / 2 ∧
    8 * ((width + 255) / 256 * 256) ≤ 1048576 := by
  obtain ⟨lo, hi⟩ := b4_residual_cap _ hm
  exact ⟨lo, hi, by omega⟩

/-- `panel_pack` first rounds the wire count to PM60 rings, then to
groups of four such rings. `Shape::stride` rounds to B4 rings directly. -/
def b4PanelStride (width : Nat) := ((width + 63) / 64 + 3) / 4 * 256

def b4PanelPack (width panels : Nat) :=
  min (min panels.nextPowerOfTwo 32) (2 ^ (1048576 / b4PanelStride width).log2)

theorem b4_panel_pack_cap (width panels : Nat) (pos : 0 < width) (hw : width ≤ 131072) :
    b4PanelStride width = (width + 255) / 256 * 256 ∧
    b4PanelPack width panels * b4PanelStride width ≤ 1048576 := by
  have stride : b4PanelStride width = (width + 255) / 256 * 256 := by
    unfold b4PanelStride
    omega
  have positive : 0 < b4PanelStride width := by omega
  have bounded : b4PanelStride width ≤ 1048576 := by omega
  exact ⟨stride, (Nat.le_div_iff_mul_le positive).mp
    (Nat.le_trans (Nat.min_le_right _ _)
      (Nat.log2_self_le (Nat.ne_of_gt (Nat.div_pos bounded positive))))⟩

theorem b4_keccak_packed_layout :
    b4PanelStride 102724 = 102912 ∧
    b4PanelPack 102724 (65536 / 1024) = 8 ∧ 65536 / 1024 = 8 * 8 ∧
    (b4ResidualBounds (8 * 102912)).1 < P60 / 2 ∧
    (b4ResidualBounds (8 * 102912)).2 < P60 / 2 := by decide +kernel

/-- Standalone coefficient check with a split key. Both key digits carry
    the negacyclic sign. The unreduced inner product uses image coefficients
    C and the shared Alpha. C has radix 2048, the carry radix 4096 and the upper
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
  obtain ⟨lo, hi⟩ := b4_residual_cap M hm
  have low : (a - 32768*t).natAbs < P60 / 2 := by
    apply Nat.lt_of_le_of_lt _ lo
    simp only [a, l, c, b4ResidualBounds]
    omega
  have high : (b - p*q₁).natAbs < P60 / 2 := by
    apply Nat.lt_of_le_of_lt _ hi
    simp only [b, h, b4ResidualBounds]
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

/-- Vulkan packs α + 128 into unsigned bytes. For a binary row the
second sum is its population count, shared by all 18 responses. -/
theorem folded_z_unsigned_dot {K : Nat} (w : Fin K → Int) (α : Nat → Fin K → Int) (h : Nat) :
    finSum (fun i => w i * (α h i + 128)) - 128 * finSum w = foldedZ w α h := by
  have eq := dotLinear w (α h) (fun _ => 1) 128
  simp only [Int.mul_one] at eq
  rw [eq, Int.add_sub_cancel]
  rfl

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
    bounded vector passing the PM60 test agrees with it coordinatewise.
    The v0.3.0 image has 3072 coordinates (two primes, six rows, degree 256).
    The single-residue pre-fold is a restricted model. For the standalone
    split-key check use `b4_split_to_pm60_nowrap_sound`. -/
theorem shared_b4_cross_table_prefold_sound {imgDim L M : Nat} (hm : M ≤ 65536)
    (p : Fin imgDim → Int) (hp : ∀ j, p j = 2013265921 ∨ p j = 2130706433)
    (A : Fin imgDim → Fin M → Int) (ha : ∀ j m, (A j m).natAbs < p j)
    (Z : Fin L → Fin M → Int) (hz : ∀ l m, (Z l m).natAbs ≤ 255)
    (C : Fin L → Fin imgDim → Int)
    (hc : ∀ l j, (finSum fun m => A j m * Z l m) % p j = C l j % p j)
    (γ : Fin L → Int) (hg : finSum (fun l => ((γ l).natAbs : Int)) ≤ 8) :
    let z := prefold γ Z
    let c := fun j => (finSum fun l => γ l * C l j) % p j
    let d := fun j => finSum fun m => A j m * z m
    (∀ m, (z m).natAbs ≤ 2040) ∧
    ∃ Q : Fin imgDim → Int, ∀ j,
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

export Spliff.SingleRingZeroBridge (R60)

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

/-! ## Shout and Twist -/

/-- For a binary pointer the linear sum check is equivalent to selecting
one common address for every value column, including constant columns. -/
theorem shout_one_chunk_iff {N : Nat} (e : Fin N → Int)
    (bit : ∀ i, e i = 0 ∨ e i = 1) :
    ((List.finRange N).map e).sum = 1 ↔
      ∃ y, (∀ i, e i = 1 ↔ i = y) ∧ ∀ T : Fin N → Int,
        ((List.finRange N).map (fun i => T i * e i)).sum = T y := by
  constructor
  · intro one
    obtain ⟨y, h, _⟩ := (z_onehot_linear_iff e bit).mp one
    refine ⟨y, fun i => ?_, fun T => gather T e y h⟩
    by_cases eq : i = y
    · simp [eq, h.1]
    · simp [eq, h.2 i eq]
  · rintro ⟨_, _, read⟩
    simpa using read (fun _ => 1)

theorem shout_one_chunk_linear {N : Nat} (T e : Fin N → Int)
    (bit : ∀ i, e i = 0 ∨ e i = 1) (one : ((List.finRange N).map e).sum = 1) :
    ∃ y, e y = 1 ∧ ((List.finRange N).map (fun i => T i * e i)).sum = T y := by
  obtain ⟨y,h,read⟩ := (shout_one_chunk_iff e bit).mp one
  exact ⟨y,(h y).mpr rfl,read T⟩

structure ShoutChunk where
  width : Nat
  wire : Fin (2^width) → Int

def ShoutChunk.valid (c : ShoutChunk) :=
  (∀ i, c.wire i = 0 ∨ c.wire i = 1) ∧ ((List.finRange _).map c.wire).sum = 1

def shoutSize : List ShoutChunk → Nat
  | [] => 1
  | c :: cs => 2^c.width * shoutSize cs

/-- Tensor contraction with the least significant address chunk first. -/
def shoutRead : List ShoutChunk → (Nat → Int) → Int
  | [], T => T 0
  | c :: cs, T => ((List.finRange _).map fun i =>
      shoutRead cs (fun j => T (i.val + 2^c.width * j)) * c.wire i).sum

def shoutIndex (cs : List ShoutChunk) := (shoutRead cs (fun i => i)).toNat

/-- The address recovered from the identity column is in range and selects
every other column, for arbitrarily many chunks of different widths. -/
theorem shout_multi_chunk (cs : List ShoutChunk) (valid : ∀ c ∈ cs, c.valid) :
    shoutIndex cs < shoutSize cs ∧ ∀ T, shoutRead cs T = T (shoutIndex cs) := by
  induction cs with
  | nil => exact ⟨by decide, fun _ => rfl⟩
  | cons c cs ih =>
    obtain ⟨lt, read⟩ := ih fun d hd => valid d (List.mem_cons_of_mem _ hd)
    obtain ⟨bits, one⟩ := valid c (.head _)
    obtain ⟨i, _, pick⟩ := (shout_one_chunk_iff c.wire bits).mp one
    have step (T : Nat → Int) :
        shoutRead (c :: cs) T = T (i.val + 2^c.width * shoutIndex cs) := by
      rw [shoutRead, pick, read]
    have idx : shoutIndex (c :: cs) = i.val + 2^c.width * shoutIndex cs := by
      unfold shoutIndex at *
      rw [step, Int.toNat_natCast]
    rw [idx, shoutSize]
    refine ⟨?_, step⟩
    have le := Nat.mul_le_mul_left (2^c.width) lt
    rw [Nat.mul_succ] at le
    have := i.isLt
    omega

/-- The virtual read window shifts only the low chunk. The layout check
keeps the shifted position in that chunk, so higher chunks are unchanged. -/
theorem twist_shifted_pointer (c : ShoutChunk) (cs : List ShoutChunk)
    (valid : ∀ d ∈ c :: cs, d.valid) (shift : Nat)
    (window : ∀ i, c.wire i = 1 → i.val + shift < 2^c.width) (T : Nat → Int) :
    ((List.finRange _).map fun i =>
      (if i.val + shift < 2^c.width then
        shoutRead cs (fun j => T (i.val + shift + 2^c.width * j)) else 0) * c.wire i).sum =
        T (shoutIndex (c :: cs) + shift) := by
  obtain ⟨bits, one⟩ := valid c (.head _)
  obtain ⟨i, atIndex, pick⟩ := (shout_one_chunk_iff c.wire bits).mp one
  have read := (shout_multi_chunk _ valid).2 (fun j => T (j + shift))
  rw [shoutRead, pick] at read
  rw [pick, ite_eq_left (window i ((atIndex i).mpr rfl)), ← read]
  exact congrArg (shoutRead cs) (funext fun j => congrArg T (by omega))

/-- Zero-initialized memory immediately before time t. Each access contributes
its signed increment to exactly one address. -/
def twistValue (addr : Nat → Nat) (delta : Nat → Int) (t cell : Nat) : Int :=
  total t fun u => if addr u = cell then delta u else 0

def twistState (addr : Nat → Nat) (write : Nat → Int) : Nat → Nat → Int
  | 0, _ => 0
  | t+1, cell => if addr t = cell then write t else twistState addr write t cell

/-- Consistency of the prefix-sum read and increment constraints is equivalent
to ordinary read-before-write execution. The states agree at every cell,
including the final state and addresses never touched by the trace. -/
theorem twist_read_write_iff (n : Nat) (addr : Nat → Nat) (delta read write : Nat → Int) :
    (∀ t, t < n → read t = twistValue addr delta t (addr t) ∧ delta t = write t - read t) ↔
    (∀ t, t < n → read t = twistState addr write t (addr t) ∧ delta t = write t - read t) ∧
    ∀ t, t ≤ n → ∀ cell, twistValue addr delta t cell = twistState addr write t cell := by
  constructor
  · intro checked
    have state (t : Nat) (ht : t ≤ n) (cell : Nat) :
        twistValue addr delta t cell = twistState addr write t cell := by
      induction t with
      | zero => rfl
      | succ t ih =>
        obtain ⟨before, increment⟩ := checked t ht
        rw [twistState]
        change twistValue addr delta t cell + (if addr t = cell then delta t else 0) = _
        split
        · next e => rw [← e, ← before, increment]; omega
        · rw [Int.add_zero, ih (by omega)]
    exact ⟨fun t ht => ⟨(checked t ht).1.trans (state t (Nat.le_of_lt ht) _),
      (checked t ht).2⟩, state⟩
  · rintro ⟨executed, state⟩ t ht
    rw [state t (Nat.le_of_lt ht)]
    exact executed t ht

/-- A read sees the latest write at that address even across interleaved accesses. -/
theorem twist_last_write (addr : Nat → Nat) (write : Nat → Int) (s t : Nat) (prior : s < t)
    (quiet : ∀ u, s < u → u < t → addr u ≠ addr s) :
    twistState addr write t (addr s) = write s := by
  induction t with
  | zero => omega
  | succ t ih =>
    rw [twistState]
    by_cases eq : t = s
    · simp [eq]
    · rw [ite_eq_right (quiet t (by omega) (by omega))]
      exact ih (by omega) (fun u hu hut => quiet u hu (by omega))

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

/-! ## Hotwire link equations -/
open Slot

/-- Restrict a column to its live prefix and extend it by zero. This includes
the short final cube of the stride protocol. -/
def linkColumn (count : Nat) (f : Nat → Int) (i : Nat) : E4 :=
  if i < count then embedE4 (f i) else 0

def linkEval (count : Nat) (f : Nat → Int) := mle (linkColumn count f)

private theorem embedE4_eq {a b : Int} (small : (a-b).natAbs < P60) :
    embedE4 a = embedE4 b ↔ a = b := by
  refine ⟨fun h => ?_, fun h => congrArg _ h⟩
  have zero : embedE4 (a-b) = 0 := by
    unfold embedE4 at *
    rw [Int.sub_eq_add_neg, Ring.intCast_add, Ring.intCast_neg, h]
    grind only
  exact Int.sub_eq_zero.mp (Int.eq_zero_of_dvd_of_natAbs_lt_natAbs
    (Int.dvd_of_emod_eq_zero (residueE4 _ zero)) small)

private theorem linkEval_iff (m count : Nat) (fits : count ≤ 2^m) (f g : Nat → Int)
    (small : ∀ i, i < count → (f i - g i).natAbs < P60) :
    (∀ r : List E4, r.length = m → linkEval count f r = linkEval count g r) ↔
      ∀ i, i < count → f i = g i := by
  unfold linkEval
  rw [mle_eq_iff]
  constructor
  · intro h i hi
    have e := h i (Nat.lt_of_lt_of_le hi fits)
    simpa only [linkColumn, hi, ↓reduceIte, embedE4_eq (small i hi)] using e
  · intro h i _
    by_cases hi : i < count
    · simp [linkColumn, hi, h i hi]
    · simp [linkColumn, hi]

/-- For a fixed false link the equality test accepts on at most
m·|S|^(m−1) evaluation points. This counts a single limb before batching. -/
theorem hotwire_false_link_count (S : List E4) (nd : S.Nodup) (m count : Nat)
    (fits : count ≤ 2^m) (f g : Nat → Int)
    (bad : ∃ i, i < count ∧ f i ≠ g i ∧ (f i - g i).natAbs < P60) :
    ((tuples S m).filter fun r => decide (linkEval count f r = linkEval count g r)).length ≤
      m * S.length ^ (m-1) := by
  obtain ⟨i, hi, ne, small⟩ := bad
  let diff := fun j => linkColumn count f j + (-1 : E4) * linkColumn count g j
  have test (r : List E4) : (linkEval count f r = linkEval count g r) = (mle diff r = 0) := by
    unfold linkEval diff
    rw [mle_lin]
    apply propext
    grind only
  simp only [test]
  apply mle_zero_count_le S nd
  refine ⟨i, Nat.lt_of_lt_of_le hi fits, ?_⟩
  have e := mt (embedE4_eq small).mp ne
  simp only [diff, linkColumn, hi, ↓reduceIte]
  grind only

/-- One unsigned limb per run. The same repetition index selects the two
physical rows, even when the start rows and steps differ. -/
theorem hotwire_copy_stride_iff (m count a b da db : Nat) (fits : count ≤ 2^m)
    (src dst : Nat → Int)
    (limbs : ∀ i, i < count → 0 ≤ src (a+i*da) ∧ src (a+i*da) < 2^32 ∧
      0 ≤ dst (b+i*db) ∧ dst (b+i*db) < 2^32) :
    (∀ r : List E4, r.length = m →
      linkEval count (fun i => src (a+i*da)) r = linkEval count (fun i => dst (b+i*db)) r) ↔
      ∀ i, i < count → src (a+i*da) = dst (b+i*db) := by
  apply linkEval_iff m count fits
  intro i hi
  have := limbs i hi
  unfold P60
  omega

/-- PinStride weights the public limb by the mass of the live repetitions.
The unused suffix contributes zero on both sides. -/
theorem hotwire_pin_stride_iff (m count a da : Nat) (fits : count ≤ 2^m)
    (src : Nat → Int) (x : Int) (pin : 0 ≤ x ∧ x < 2^32)
    (limbs : ∀ i, i < count → 0 ≤ src (a+i*da) ∧ src (a+i*da) < 2^32) :
    (∀ r : List E4, r.length = m → linkEval count (fun i => src (a+i*da)) r =
      mle (fun i => if i < count then (1 : E4) else 0) r * embedE4 x) ↔
      ∀ i, i < count → src (a+i*da) = x := by
  have mass (r : List E4) : mle (fun i => if i < count then (1 : E4) else 0) r * embedE4 x =
      linkEval count (fun _ => x) r := by
    rw [← mle_mul_const]
    apply congrArg (fun f => mle f r)
    funext i
    simp only [linkColumn]
    split <;> simp only [Semiring.one_mul, Semiring.zero_mul]
  simp only [mass]
  apply linkEval_iff m count fits
  intro i hi
  have := limbs i hi
  unfold P60
  omega

/-- Product forms A(i)B(i) before interpolating. The validated 59-bit
combined width makes field equality equivalent to exact unsigned multiplication. -/
theorem hotwire_product_iff (m count u v : Nat) (fits : count ≤ 2^m) (width : u+v ≤ 59)
    (a b out : Nat → Nat)
    (limbs : ∀ i, i < count → a i < 2^u ∧ b i < 2^v ∧ out i < 2^(u+v)) :
    (∀ r : List E4, r.length = m →
      mle (fun i => linkColumn count (fun j => a j) i * linkColumn count (fun j => b j) i) r =
        linkEval count (fun i => out i) r) ↔
      ∀ i, i < count → a i * b i = out i := by
  have point : (fun i => linkColumn count (fun j => a j) i * linkColumn count (fun j => b j) i) =
      linkColumn count (fun i => (↑(a i * b i) : Int)) := by
    funext i
    simp only [linkColumn, embedE4, Int.natCast_mul, Ring.intCast_mul]
    split
    · rfl
    · exact Semiring.zero_mul _
  rw [point]
  have small (i : Nat) (hi : i < count) : ((↑(a i * b i) : Int) - out i).natAbs < P60 := by
    obtain ⟨ha, hb, ho⟩ := limbs i hi
    have le := Nat.mul_le_mul (Nat.le_of_lt ha) (Nat.le_of_lt hb)
    rw [← Nat.pow_add] at le
    have := Nat.pow_le_pow_right (by decide : 0 < 2) width
    unfold P60
    omega
  simpa only [linkEval, Int.ofNat_inj] using
    linkEval_iff m count fits (fun i => ↑(a i * b i)) (fun i => out i) small

/-- A virtual operand reads the target memory at the cycle selected by
the source chunks, before that cycle's increment. The validated offset is
zero for separate lanes and the word shift for a shared block window. -/
theorem hotwire_virtual_iff (m count cycles shift : Nat) (fits : count ≤ 2^m)
    (ptr : Nat → List ShoutChunk) (valid : ∀ i, i < count → ∀ c ∈ ptr i, c.valid)
    (live : ∀ i, i < count → shoutIndex (ptr i) < cycles)
    (addr : Nat → Nat) (delta read write dst : Nat → Int)
    (checked : ∀ t, t < cycles → read t = twistValue addr delta t (addr t) ∧ delta t = write t - read t)
    (bounded : ∀ i, i < count →
      let t := shoutIndex (ptr i)
      (twistState addr write t (addr t + shift) - dst i).natAbs < P60) :
    (∀ r : List E4, r.length = m →
      linkEval count (fun i => shoutRead (ptr i) (fun t => twistValue addr delta t (addr t + shift))) r =
        linkEval count dst r) ↔
    ∀ i, i < count →
      let t := shoutIndex (ptr i)
      twistState addr write t (addr t + shift) = dst i := by
  have state := ((twist_read_write_iff cycles addr delta read write).mp checked).2
  have value (i : Nat) (hi : i < count) :
      shoutRead (ptr i) (fun t => twistValue addr delta t (addr t + shift)) =
        twistState addr write (shoutIndex (ptr i)) (addr (shoutIndex (ptr i)) + shift) := by
    rw [(shout_multi_chunk _ (valid i hi)).2, state _ (Nat.le_of_lt (live i hi))]
  rw [linkEval_iff m count fits _ _ (fun i hi => by rw [value i hi]; exact bounded i hi)]
  exact forall_congr' fun i => forall_congr' fun hi => by rw [value i hi]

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

private theorem snocSum (l : List E) (x : E) : (l ++ [x]).sum = l.sum + x := by
  induction l with
  | nil => simp only [List.nil_append, List.sum_cons, List.sum_nil]; grind only
  | cons y l ih => simp only [List.cons_append, List.sum_cons, ih, Semiring.add_assoc]

private theorem rangeMass (T : Nat) (r : List E) :
    cycleMass (List.range T) r = ltPrefix T r := by
  unfold cycleMass
  induction T with
  | zero => simp [hotwire_lt_prefix_closed, mle_const]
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
    have eq := h (cubeCorner W j) (cubeCorner_length W j)
    rw [hotwire_lt_prefix_closed, mle_cubeCorner W j cube, ite_eq_left lt] at eq
    apply Classical.byContradiction
    intro missing
    have zero : cycleMass cycles (cubeCorner W j) = 0 := by
      unfold cycleMass
      suffices ∀ l : List Nat, j ∉ l → (l.map (fun k => cyclePoint k (cubeCorner W j))).sum = 0 from
        this cycles missing
      intro l
      induction l with
      | nil => intro; rfl
      | cons k l ih =>
        simp only [List.mem_cons, _root_.not_or]
        rintro ⟨ne, hn⟩
        rw [List.map_cons, List.sum_cons, ih hn, cyclePoint, mle_cubeCorner W j cube, ite_eq_right ne,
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

private theorem dotList_self : ∀ (u : List Int), dotList u u = sqNorm u
  | [] => rfl
  | x :: xs => by simp only [dotList, listDot, sqNorm, dotList_self xs]

private theorem dotList_comm : ∀ (u v : List Int), dotList u v = dotList v u
  | [], [] => rfl
  | [], _ :: _ => rfl
  | _ :: _, [] => rfl
  | x :: xs, y :: ys => by
    simp only [dotList, listDot, Int.mul_comm x y, dotList_comm xs ys]

private theorem gram_offdiag_eq_iff_int (u v : List Int) (hlen : u.length = v.length) :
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
      have ih' := ih ys hlen'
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

/-- Global multi-panel integer Gram entry `G(a, b) = ∑_{p ∈ panels} ⟨p(a), p(b)⟩`. -/
def globalGram (panels : List (Nat → List Int)) (a b : Nat) : Int :=
  (panels.map (fun p => dotList (p a) (p b))).sum

/-- Adjacent-column telescoping Gram chain energy
`∑_{a = 0}^{L - 2} (G(a, a) + G(a + 1, a + 1) - 2 G(a + 1, a))` over the lower triangle `b ≤ a`. -/
def offDiagChainSum (L : Nat) (G : Nat → Nat → Int) : Int :=
  sumR (L - 1) (fun a => G a a + G (a + 1) (a + 1) - 2 * G (a + 1) a)

private theorem panel_pair_energy_nonneg (panels : List (Nat → List Int)) (a b : Nat)
    (hlen : ∀ p ∈ panels, (p a).length = (p b).length) :
    0 ≤ globalGram panels a a + globalGram panels b b - 2 * globalGram panels b a := by
  induction panels with
  | nil => simp [globalGram]
  | cons p ps ih =>
    have hp := sqNorm_add_sub_two_dot_nonneg (p a) (p b) (hlen p (.head _))
    have hps := ih (fun q hq => hlen q (.tail _ hq))
    have hda : dotList (p a) (p a) = sqNorm (p a) := dotList_self (p a)
    have hdb : dotList (p b) (p b) = sqNorm (p b) := dotList_self (p b)
    have hcomm : dotList (p b) (p a) = dotList (p a) (p b) := dotList_comm (p b) (p a)
    simp only [globalGram, List.map_cons, List.sum_cons, hda, hdb, hcomm] at *
    omega

private theorem panel_pair_energy_zero_iff (panels : List (Nat → List Int)) (a b : Nat)
    (hlen : ∀ p ∈ panels, (p a).length = (p b).length) :
    globalGram panels a a + globalGram panels b b - 2 * globalGram panels b a = 0 ↔
      ∀ p ∈ panels, p a = p b := by
  induction panels with
  | nil => simp [globalGram]
  | cons p ps ih =>
    have hpLen := hlen p (.head _)
    have hpNonneg := sqNorm_add_sub_two_dot_nonneg (p a) (p b) hpLen
    have hpsNonneg := panel_pair_energy_nonneg ps a b (fun q hq => hlen q (.tail _ hq))
    have hda : dotList (p a) (p a) = sqNorm (p a) := dotList_self (p a)
    have hdb : dotList (p b) (p b) = sqNorm (p b) := dotList_self (p b)
    have hcomm : dotList (p b) (p a) = dotList (p a) (p b) := dotList_comm (p b) (p a)
    have ih' := ih (fun q hq => hlen q (.tail _ hq))
    simp only [globalGram, List.map_cons, List.sum_cons, hda, hdb, hcomm] at *
    constructor
    · intro hz q hq
      have hp0 : sqNorm (p a) + sqNorm (p b) - 2 * dotList (p a) (p b) = 0 := by omega
      have hps0 : globalGram ps a a + globalGram ps b b - 2 * globalGram ps b a = 0 := by
        simp only [globalGram]; omega
      cases hq with
      | head => exact (gram_offdiag_eq_iff_int (p a) (p b) hpLen).mp hp0
      | tail _ hq' => exact ih'.mp hps0 q hq'
    · intro hall
      have hp0 := (gram_offdiag_eq_iff_int (p a) (p b) hpLen).mpr (hall p (.head _))
      have hps0 := ih'.mpr (fun q hq => hall q (.tail _ hq))
      omega

private theorem sumR_nonneg_int (n : Nat) (f : Nat → Int) (hf : ∀ a, a < n → 0 ≤ f a) :
    0 ≤ sumR n f := by
  induction n with
  | zero => simp [sumR]
  | succ k ih =>
    have h1 := ih (fun a ha => hf a (by omega))
    have h2 := hf k (by omega)
    simp only [sumR]; omega

private theorem sumR_eq_zero_iff_nonneg_int (n : Nat) (f : Nat → Int) (hf : ∀ a, a < n → 0 ≤ f a) :
    sumR n f = 0 ↔ ∀ a, a < n → f a = 0 := by
  induction n with
  | zero => simp [sumR]
  | succ k ih =>
    have h1 := sumR_nonneg_int k f (fun a ha => hf a (by omega))
    have h2 := hf k (by omega)
    have ih' := ih (fun a ha => hf a (by omega))
    simp only [sumR]
    constructor
    · intro hz a ha
      by_cases hlt : a < k
      · exact ih'.mp (by omega) a hlt
      · have heq : a = k := by omega
        subst heq; omega
    · intro hall
      have hk := hall k (by omega)
      have hrest := ih'.mpr (fun a ha => hall a (by omega))
      omega

/-- **Off-diagonal Gram chain column equality (`∀ p ∈ panels, V_{p,:,0} = ⋯ = V_{p,:,L-1}`)**:
Because every panel pair energy `‖p(a) - p(a+1)‖₂² = G_p(a,a) + G_p(a+1,a+1) - 2 G_p(a+1,a) ≥ 0`
is nonnegative over `ℤ`, a single linear sum over the committed global lower-triangular Gram
matrix vanishes iff every panel's `L` columns are bit-for-bit identical (`0` extra commitments,
`0` sumcheck rounds). -/
theorem off_diag_chain_column_equality_iff (L : Nat) (panels : List (Nat → List Int))
    (hL : 1 ≤ L)
    (hlen : ∀ p ∈ panels, ∀ a, a < L → (p a).length = (p 0).length) :
    0 ≤ offDiagChainSum L (globalGram panels) ∧
    (offDiagChainSum L (globalGram panels) = 0 ↔
      ∀ p ∈ panels, ∀ a, a < L → p a = p 0) := by
  have htermLen (a : Nat) (ha : a < L - 1) :
      ∀ p ∈ panels, (p a).length = (p (a + 1)).length := by
    intro p hp
    rw [hlen p hp a (by omega), hlen p hp (a + 1) (by omega)]
  have htermNonneg (a : Nat) (ha : a < L - 1) :
      0 ≤ globalGram panels a a + globalGram panels (a + 1) (a + 1) -
          2 * globalGram panels (a + 1) a :=
    panel_pair_energy_nonneg panels a (a + 1) (htermLen a ha)
  refine ⟨sumR_nonneg_int (L - 1) _ htermNonneg, ?_⟩
  unfold offDiagChainSum
  rw [sumR_eq_zero_iff_nonneg_int (L - 1) _ htermNonneg]
  constructor
  · intro hall p hp a ha
    induction a with
    | zero => rfl
    | succ k ih =>
      have hstep := (panel_pair_energy_zero_iff panels k (k + 1) (htermLen k (by omega))).mp
        (hall k (by omega)) p hp
      exact hstep.symm.trans (ih (by omega))
  · intro hall a ha
    refine (panel_pair_energy_zero_iff panels a (a + 1) (htermLen a ha)).mpr ?_
    intro p hp
    rw [hall p hp a (by omega), hall p hp (a + 1) (by omega)]

/-- Exact sparse lower-triangular weight form implemented by `folded.rs`:
`G(0,0) + G(L-1,L-1) + 2 ∑_{a=1}^{L-2} G(a,a) - 2 ∑_{a=0}^{L-2} G(a+1,a)`. -/
theorem off_diag_chain_weighted_form (L : Nat) (G : Nat → Nat → Int) (hL : 2 ≤ L) :
    offDiagChainSum L G =
      G 0 0 + G (L - 1) (L - 1) +
      2 * sumR (L - 2) (fun a => G (a + 1) (a + 1)) -
      2 * sumR (L - 1) (fun a => G (a + 1) a) := by
  obtain ⟨k, rfl⟩ : ∃ k, L = k + 2 := ⟨L - 2, by omega⟩
  induction k with
  | zero =>
    simp [offDiagChainSum, sumR]
  | succ m ih =>
    have hih := ih (by omega)
    have hm1 : m + 2 - 1 = m + 1 := by omega
    have hm2 : m + 2 - 2 = m := by omega
    have h1 : m + 1 + 2 - 1 = (m + 1) + 1 := by omega
    have h2 : m + 1 + 2 - 2 = m + 1 := by omega
    unfold offDiagChainSum at hih ⊢
    rw [hm1, hm2] at hih
    rw [h1, h2]
    have hlhs :
        sumR ((m + 1) + 1) (fun a => G a a + G (a + 1) (a + 1) - 2 * G (a + 1) a) =
        sumR (m + 1) (fun a => G a a + G (a + 1) (a + 1) - 2 * G (a + 1) a) +
          (G (m + 1) (m + 1) + G ((m + 1) + 1) ((m + 1) + 1) - 2 * G ((m + 1) + 1) (m + 1)) := rfl
    have hr1 :
        sumR (m + 1) (fun a => G (a + 1) (a + 1)) =
        sumR m (fun a => G (a + 1) (a + 1)) + G (m + 1) (m + 1) := rfl
    have hr2 :
        sumR ((m + 1) + 1) (fun a => G (a + 1) a) =
        sumR (m + 1) (fun a => G (a + 1) a) + G ((m + 1) + 1) (m + 1) := rfl
    rw [hlhs, hr1, hr2, hih]
    omega

/-- Constant offset invariance: the sum of chain weights is identically `0`, so shifting
every committed Gram entry by `G_OFFSET` cancels identically with `0` target adjustment. -/
theorem off_diag_chain_shift_invariant (L : Nat) (G : Nat → Nat → Int) (c : Int) :
    offDiagChainSum L (fun a b => G a b - c) = offDiagChainSum L G := by
  unfold offDiagChainSum
  apply PositiveConeGram.Extraction.sumR_congr_ext
  intro a _
  dsimp only
  omega

private theorem sqNorm_le_len_of_bits : ∀ (u : List Int),
    (∀ x ∈ u, x = 0 ∨ x = 1) → sqNorm u ≤ (u.length : Int)
  | [], _ => by simp [sqNorm]
  | x :: xs, hu => by
    have hx := hu x (.head _)
    have hxx : x * x ≤ 1 := by rcases hx with rfl | rfl <;> decide
    have ih := sqNorm_le_len_of_bits xs (fun a ha => hu a (.tail _ ha))
    simp only [sqNorm, List.length_cons] at *
    omega

private theorem globalGram_le_rows (panels : List (Nat → List Int)) (a b : Nat)
    (ha : ∀ p ∈ panels, ∀ x ∈ p a, x = 0 ∨ x = 1)
    (hb : ∀ p ∈ panels, ∀ x ∈ p b, x = 0 ∨ x = 1)
    (hlen : ∀ p ∈ panels, (p a).length = (p b).length) :
    globalGram panels a b ≤ (((panels.map (fun p => (p a).length)).sum : Nat) : Int) := by
  induction panels with
  | nil => simp [globalGram]
  | cons p ps ih =>
    have hp := Int.le_trans (dotList_le_sqNorm_of_bits (p a) (p b) (ha p (.head _))
      (hb p (.head _)) (hlen p (.head _))) (sqNorm_le_len_of_bits (p a) (ha p (.head _)))
    have hps := ih (fun q hq => ha q (.tail _ hq)) (fun q hq => hb q (.tail _ hq))
      (fun q hq => hlen q (.tail _ hq))
    simp only [globalGram, List.map_cons, List.sum_cons, Int.natCast_add] at *
    omega

private theorem globalGram_nonneg_of_bits (panels : List (Nat → List Int)) (a b : Nat)
    (ha : ∀ p ∈ panels, ∀ x ∈ p a, x = 0 ∨ x = 1)
    (hb : ∀ p ∈ panels, ∀ y ∈ p b, y = 0 ∨ y = 1) :
    0 ≤ globalGram panels a b := by
  induction panels with
  | nil => simp [globalGram]
  | cons p ps ih =>
    have hp := dotList_nonneg_of_bits (p a) (p b) (ha p (.head _)) (hb p (.head _))
    have hps := ih (fun q hq => ha q (.tail _ hq)) (fun q hq => hb q (.tail _ hq))
    simp only [globalGram, List.map_cons, List.sum_cons] at *
    omega

private theorem sumR_le_const_mul (n : Nat) (f : Nat → Int) (B : Int)
    (hf : ∀ a, a < n → f a ≤ B) : sumR n f ≤ (n : Int) * B := by
  induction n with
  | zero => simp [sumR]
  | succ k ih =>
    have h1 := ih (fun a ha => hf a (by omega))
    have h2 := hf k (by omega)
    simp only [sumR]
    have hmul : ((k + 1 : Nat) : Int) * B = (k : Int) * B + B := by
      rw [Int.natCast_add, Int.natCast_one, Int.add_mul, Int.one_mul]
    omega

/-- The folded layout bounds the number of Boolean rows before accumulating
the triangular Gram matrix in u64. Every entry fits the four digit planes. -/
theorem globalGram_u64 (panels : List (Nat → List Int)) (a b : Nat)
    (ha : ∀ p ∈ panels, ∀ x ∈ p a, x = 0 ∨ x = 1)
    (hb : ∀ p ∈ panels, ∀ x ∈ p b, x = 0 ∨ x = 1)
    (hlen : ∀ p ∈ panels, (p a).length = (p b).length)
    (hrows : (panels.map (fun p => (p a).length)).sum < P60 / 2) :
    let g := globalGram panels a b
    0 ≤ g ∧ g.toNat < P60 / 2 ∧ g.toNat < 2^60 ∧ (UInt64.ofNat g.toNat).toNat = g.toNat := by
  have := globalGram_le_rows panels a b ha hb hlen
  have := globalGram_nonneg_of_bits panels a b ha hb
  dsimp only
  rw [UInt64.toNat_ofNat']
  unfold P60 at *
  rw [Nat.mod_eq_of_lt (show (globalGram panels a b).toNat < 2^64 by omega)]
  omega

private theorem binary_distance_le : ∀ (u v : List Int),
    (∀ x ∈ u, x = 0 ∨ x = 1) → (∀ y ∈ v, y = 0 ∨ y = 1) → u.length = v.length →
    dotList u u + dotList v v - 2 * dotList v u ≤ (u.length : Int)
  | [], [], _, _, _ => by simp [dotList, listDot]
  | _ :: _, [], _, _, h => by simp at h
  | [], _ :: _, _, _, h => by simp at h
  | x :: xs, y :: ys, hu, hv, h => by
    have head : x*x + y*y - 2*(y*x) ≤ 1 := by
      rcases hu x (.head _) with rfl | rfl <;> rcases hv y (.head _) with rfl | rfl <;> decide
    have tail := binary_distance_le xs ys (fun a ha => hu a (.tail _ ha))
      (fun b hb => hv b (.tail _ hb)) (by simpa using h)
    simp only [dotList, listDot, List.length_cons, Int.natCast_add, Int.natCast_one] at *
    omega

/-- Each adjacent distance counts differing bits, at most one per row.
This gives the exact layout guard `gram_rows * (uniform_chain - 1) < P60`. -/
theorem off_diag_chain_folded_no_wrap (L : Nat) (panels : List (Nat → List Int))
    (hL : 1 ≤ L)
    (hbits : ∀ p ∈ panels, ∀ a, a < L → ∀ x ∈ p a, x = 0 ∨ x = 1)
    (hlen : ∀ p ∈ panels, ∀ a, a < L → (p a).length = (p 0).length)
    (hrows : (panels.map (fun p => (p 0).length)).sum * (L - 1) < P60) :
    0 ≤ offDiagChainSum L (globalGram panels) ∧
    offDiagChainSum L (globalGram panels) < (P60 : Int) ∧
    (offDiagChainSum L (globalGram panels) % (P60 : Int) = 0 ↔
      ∀ p ∈ panels, ∀ a, a < L → p a = p 0) := by
  have ⟨hNonneg, hEq⟩ := off_diag_chain_column_equality_iff L panels hL hlen
  let M := (panels.map (fun p => (p 0).length)).sum
  have term (a : Nat) (ha : a < L - 1) :
      globalGram panels a a + globalGram panels (a + 1) (a + 1) -
        2 * globalGram panels (a + 1) a ≤ (M : Int) := by
    dsimp only [M]
    clear hNonneg hEq hrows
    induction panels with
    | nil => simp [globalGram]
    | cons p ps ih =>
      have hp := binary_distance_le (p a) (p (a+1)) (hbits p (.head _) a (by omega))
        (hbits p (.head _) (a+1) (by omega))
        ((hlen p (.head _) a (by omega)).trans (hlen p (.head _) (a+1) (by omega)).symm)
      rw [hlen p (.head _) a (by omega)] at hp
      have tail := ih (fun q hq => hbits q (.tail _ hq)) (fun q hq => hlen q (.tail _ hq))
      simp only [globalGram, List.map_cons, List.sum_cons, Int.natCast_add] at *
      omega
  have lt : offDiagChainSum L (globalGram panels) < (P60 : Int) := by
    apply Int.lt_of_le_of_lt (sumR_le_const_mul (L-1) _ M term)
    rw [Int.mul_comm, ← Int.natCast_mul]
    exact Int.ofNat_lt.mpr hrows
  refine ⟨hNonneg, lt, ?_⟩
  rw [Int.emod_eq_of_lt hNonneg lt]
  exact hEq

/-- The 32-bit row budget implies the folded layout guard for up to 1024 columns. -/
theorem off_diag_chain_no_wrap_mod_p60 (L : Nat) (panels : List (Nat → List Int))
    (hL : 1 ≤ L) (hLmax : L ≤ 1024)
    (hbits : ∀ p ∈ panels, ∀ a, a < L → ∀ x ∈ p a, x = 0 ∨ x = 1)
    (hlen : ∀ p ∈ panels, ∀ a, a < L → (p a).length = (p 0).length)
    (hrows : (panels.map (fun p => (p 0).length)).sum < 2 ^ 32) :
    0 ≤ offDiagChainSum L (globalGram panels) ∧
    offDiagChainSum L (globalGram panels) < (P60 : Int) ∧
    (offDiagChainSum L (globalGram panels) % (P60 : Int) = 0 ↔
      ∀ p ∈ panels, ∀ a, a < L → p a = p 0) := by
  apply off_diag_chain_folded_no_wrap L panels hL hbits hlen
  exact Nat.lt_of_le_of_lt (Nat.mul_le_mul (Nat.le_of_lt hrows)
    (show L - 1 ≤ 1023 by omega)) (by decide)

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

theorem swapSumR (m n : Nat) (f : Nat → Nat → Int) :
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
  p : Fin V03.b4Image → Int
  A_b4 : Fin V03.b4Image → Fin M → Int
  Z_b4 : Fin L → Fin M → Int
  C_b4 : Fin L → Fin V03.b4Image → Int
  γ : Fin L → Int
  qClaim : Fin V03.b4Image → Int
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

/-- Hypotheses of the single-residue algebraic model, including two accepting forks. -/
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

/-- **Composed algebraic checks for SPLF60 v0.3.0.**
The hiding conclusion is limited to the tie tails. The standalone B4
verifier checks two split residuals as in `b4_split_to_pm60_nowrap_sound`.
1. Global cross-table positive-cone Gram bitness (`shared_gram_diagonal_iff`),
2. `(V8)` strict `ℤ` one-hotness (`z_onehot_linear_iff`) and exact `d = 1` linear
   `Shout` lookup (`shout_one_chunk_linear`),
3. Exact 8-byte virtual carry chain (`virtual_byte_carry_add64_iff`),
4. Exact non-power-of-two `Hotwire` cycle permutation (`hotwire_cycle_permutation_iff`),
5. Exact no-wrap `B4 -> PM60` integer quotient & residue agreement across all 3,072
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
    (∀ j : Fin V03.b4Image,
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
  have hb4 : ∀ j : Fin V03.b4Image,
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

/-! ## Linked equations, auxiliary projection models and historical hop
1. `spliff_v03_linked_end_to_end_soundness`: Cross-layer linked `SPLF60` v0.3
   theorem tying Stage-1 `W` -> `blocks` -> `Z_b4 = W · Alpha` -> `B4 -> PM60` quotient
   -> SHUTTLE `CompressT` (`T = 2^{18} T_1 + T_0`, `|T_0| ≤ 2^{17}`) + `use_hint`
   2-fork extraction `(xExt, eExt)` -> 3-ring masked constant-term ties directly on `xExt`.
2. `spectral_norm_unit_in_R60`: Pure-integer degree-8 norm bound `norm8Int a ≤ (sq8 a)^4`,
   exact `181^8 < P60 < 182^8` boundary, and two-sided unit invertibility in `R_60` for
   every nonzero `g` with `∀ r, norm8Int (slice r) < P60` (in particular `||g||_2 ≤ 181`,
   covering `63 < ||g||_∞ ≤ 181`).
3. `kronecker_bin1_fractional_clearing`: Exact 2-level Kronecker `Bin1^{(2)}`
   (`J_2 (I_blocks ⊗ J_1)`, matching `spliff-verify/src/links/bin1.rs`) fractional
   clearing bound `≤ 2^{-R_1} + 2^{-R_2}` (`2^{-255}` at `R_1 = R_2 = 256`, zero CLT).
4. `two_column_hop_three_fork_sound`: retired two-column `hop::fold`,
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

/-- Centered signed lift of a canonical `F = Fin P60` residue into `[-P60 / 2, P60 / 2]`
(`spliff-core/src/codec.rs::centered`). -/
def centeredF60 (x : F) : Int :=
  if x.val ≤ P60 / 2 then (x.val : Int) else (x.val : Int) - (P60 : Int)

theorem centeredF60_natAbs_le (x : F) : (centeredF60 x).natAbs ≤ P60 / 2 := by
  unfold centeredF60
  have hx := x.isLt
  unfold P60 at hx ⊢
  split <;> omega

theorem intToFq_centeredF60 (x : F) : paper% intToFq P60 (centeredF60 x) = x := by
  apply Fin.ext
  let residue := fun z : Int => (z % (P60 : Int) + P60).toNat % P60
  change residue (centeredF60 x) = x.val
  have hx := x.isLt
  unfold residue centeredF60 P60 at *
  split <;> omega

theorem centeredF60_intToFq (z : Int) (hz : z.natAbs ≤ P60 / 2) :
    centeredF60 (paper% intToFq P60 z) = z := by
  let v := (z % (P60 : Int) + (P60 : Int)).toNat % P60
  change (if v ≤ P60 / 2 then (v : Int) else (v : Int) - (P60 : Int)) = z
  by_cases hle : v ≤ P60 / 2
  · simp only [hle, ↓reduceIte]
    dsimp only [v] at hle ⊢
    unfold P60 at hz hle ⊢
    omega
  · simp only [hle, ↓reduceIte]
    dsimp only [v] at hle ⊢
    unfold P60 at hz hle ⊢
    omega

/-- Rounded high bits after dropping `drop` low bits (`spliff-core/src/codec.rs::high_bits`). -/
def highBits60 (drop : Nat) (x : F) : Nat :=
  ((x.val + 2 ^ (drop - 1)) / 2 ^ drop) % (2 ^ (60 - drop))

/-- Recovered `(60 - drop)`-bit high bin from base residue `x` and signed carry hint `d`
(`spliff-core/src/codec.rs::use_hint`, `w = (h as i64 + d) as u64 & mask`). -/
def useHintHigh (drop : Nat) (x : F) (d : Int) : Nat :=
  (((highBits60 drop x : Int) + d) % ((2 ^ (60 - drop) : Nat) : Int)).toNat

/-- Centered residual error `centered((w << drop) - x)` reconstructed by `use_hint`
at nonce drop `drop = riceK + 2` (`spliff-verify/src/terminal.rs:477`). -/
def useHintResidual (drop : Nat) (x : F) (d : Int) : Int :=
  centeredF60 (((useHintHigh drop x d * 2 ^ drop : Nat) : F) - x)

theorem useHintResidual_spec (drop : Nat) (x : F) (d : Int) :
    (useHintResidual drop x d).natAbs ≤ P60 / 2 ∧
    x + paper% intToFq P60 (useHintResidual drop x d) =
      ((useHintHigh drop x d * 2 ^ drop : Nat) : F) := by
  refine ⟨centeredF60_natAbs_le _, ?_⟩
  unfold useHintResidual
  rw [intToFq_centeredF60]
  grind only

/-- Squared Euclidean norm of one 64-coefficient integer ring vector. -/
def ringSq64 (g : Fin 64 → Int) : Nat :=
  ((List.finRange 64).map fun k => (g k).natAbs * (g k).natAbs).sum

/-- Squared Euclidean norm of an `n`-ring integer vector. -/
def vecSq64 {n : Nat} (v : Fin n → Fin 64 → Int) : Nat :=
  ((List.finRange n).map fun i => ringSq64 (v i)).sum

/-- Total squared Euclidean norm `‖z_1‖_2^2 + ‖z_2‖_2^2` checked by `terminal.rs:468-479`. -/
def l2Sq {width rank : Nat} (z1 : Fin width → Fin 64 → Int)
    (z2 : Fin rank → Fin 64 → Int) : Nat :=
  vecSq64 z1 + vecSq64 z2

private theorem natAbs_mul_self_eq_int (x : Int) :
    (x.natAbs : Int) * (x.natAbs : Int) = x * x := by
  cases x with
  | ofNat m => simp [Int.natAbs]
  | negSucc m =>
    simp only [Int.natAbs, Int.negSucc_eq]
    grind only

private theorem natAbs_sub_sq_le_two (a b : Int) :
    (a - b).natAbs * (a - b).natAbs ≤ 2 * (a.natAbs * a.natAbs + b.natAbs * b.natAbs) := by
  apply Int.ofNat_le.mp
  simp only [Int.natCast_mul, Int.natCast_add, natAbs_mul_self_eq_int]
  have hnn := mul_self_nonneg (a + b)
  have hid : 2 * (a * a + b * b) - (a - b) * (a - b) = (a + b) * (a + b) := by grind only
  omega

private theorem natAbs_add_sq_le_two (a b : Int) :
    (a + b).natAbs * (a + b).natAbs ≤ 2 * (a.natAbs * a.natAbs + b.natAbs * b.natAbs) := by
  apply Int.ofNat_le.mp
  simp only [Int.natCast_mul, Int.natCast_add, natAbs_mul_self_eq_int]
  have hnn := mul_self_nonneg (a - b)
  have hid : 2 * (a * a + b * b) - (a + b) * (a + b) = (a - b) * (a - b) := by grind only
  omega

private theorem list_map_sum_le_two_add {α : Type} (l : List α) (f a b : α → Nat)
    (h : ∀ x ∈ l, f x ≤ 2 * (a x + b x)) :
    (l.map f).sum ≤ 2 * ((l.map a).sum + (l.map b).sum) := by
  induction l with
  | nil => simp
  | cons x xs ih =>
    have hx := h x (.head _)
    have hxs := ih (fun y hy => h y (.tail _ hy))
    simp only [List.map_cons, List.sum_cons]
    omega

private theorem list_mem_le_sum : ∀ {x : Nat} {l : List Nat}, x ∈ l → x ≤ l.sum
  | _, [], h => nomatch h
  | _, _ :: _, .head _ => by simp
  | _, _ :: _, .tail _ h => Nat.le_trans (list_mem_le_sum h) (by simp)

private theorem list_map_sum_const_le {α : Type} (l : List α) (f : α → Nat) (C : Nat)
    (h : ∀ x ∈ l, f x ≤ C) : (l.map f).sum ≤ l.length * C := by
  induction l with
  | nil => simp
  | cons x xs ih =>
    have hx := h x (.head _)
    have hxs := ih (fun y hy => h y (.tail _ hy))
    simp only [List.map_cons, List.sum_cons, List.length_cons, Nat.succ_mul]
    omega

private theorem vecSq64_sub_le {n : Nat} (u v : Fin n → Fin 64 → Int) :
    vecSq64 (fun i k => u i k - v i k) ≤ 2 * (vecSq64 u + vecSq64 v) := by
  unfold vecSq64 ringSq64
  apply list_map_sum_le_two_add
  intro i _
  apply list_map_sum_le_two_add
  intro k _
  exact natAbs_sub_sq_le_two (u i k) (v i k)

private theorem vecSq64_add_le {n : Nat} (u v : Fin n → Fin 64 → Int) :
    vecSq64 (fun i k => u i k + v i k) ≤ 2 * (vecSq64 u + vecSq64 v) := by
  unfold vecSq64 ringSq64
  apply list_map_sum_le_two_add
  intro i _
  apply list_map_sum_le_two_add
  intro k _
  exact natAbs_add_sq_le_two (u i k) (v i k)

private theorem coord_sq_le_vecSq64 {n : Nat} (v : Fin n → Fin 64 → Int)
    (i : Fin n) (k : Fin 64) :
    (v i k).natAbs * (v i k).natAbs ≤ vecSq64 v := by
  have hk : (v i k).natAbs * (v i k).natAbs ≤ ringSq64 (v i) :=
    list_mem_le_sum (List.mem_map.mpr ⟨k, List.mem_finRange k, rfl⟩)
  have hi : ringSq64 (v i) ≤ vecSq64 v :=
    list_mem_le_sum (List.mem_map.mpr ⟨i, List.mem_finRange i, rfl⟩)
  exact Nat.le_trans hk hi

private theorem vecSq64_bound_const {n : Nat} (v : Fin n → Fin 64 → Int) (B : Nat)
    (h : ∀ i k, (v i k).natAbs ≤ B) : vecSq64 v ≤ n * (64 * (B * B)) := by
  unfold vecSq64
  have h1 := list_map_sum_const_le (List.finRange n) (fun i => ringSq64 (v i)) (64 * (B * B))
    (fun i _ => by
      unfold ringSq64
      have h2 := list_map_sum_const_le (List.finRange 64)
        (fun k => (v i k).natAbs * (v i k).natAbs) (B * B)
        (fun k _ => Nat.mul_le_mul (h i k) (h i k))
      simpa [List.length_finRange] using h2)
  simpa [List.length_finRange] using h1

/-- **Cross-Layer Linked `SPLF60` v0.3 Instance** tying Stage-1 witness matrix `W` directly to
the extracted terminal witness `xExt`, global Gram blocks, folded `Z_b4 = W · Alpha`,
the rank-six `B4` image (`2 * 6 * 256 = 3072` coordinates),
SHUTTLE `CompressT` (`T_true = 2^{18} T_1 + T_0`, `|T_0| ≤ 2^{17}`), explicit `use_hint`
nonce-drop (`riceK + 2`) reconstruction of `z2Int_1, z2Int_2`, verifier response norm gates
(`|z_1| ≤ 12 · 2^k` and `l2Sq z_1 z_2 ≤ 2 (width + rank) · 64 · 2^{2k}`), and 3-ring masked
constant-term ties on `xExt`. -/
structure Splf60V03LinkedInstance where
  L : Nat
  M : Nat
  K : Nat
  N_lut : Nat
  W_cyc : Nat
  T_cyc : Nat
  rank : Nat
  width : Nat
  riceK : Nat
  -- Stage-1 witness matrix `W[table][row][col]`, fold vector `Alpha`, and terminal coordinates `(wCol, wSlot)`
  W : Fin L → Fin M → Fin K → Int
  Alpha : Fin K → Int
  wCol : Fin L → Fin M → Fin K → Fin width
  wSlot : Fin L → Fin M → Fin K → Fin 64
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
  -- Shared-`B4` commitment (`2 * 6 * 256` image coordinates) & `PM60` bridge quotient
  p : Fin V03.b4Image → Int
  A_b4 : Fin V03.b4Image → Fin M → Int
  C_b4 : Fin L → Fin V03.b4Image → Int
  γ : Fin L → Int
  qClaim : Fin V03.b4Image → Int
  -- SHUTTLE `CompressT` (`T_true = 2^{18} T_1 + T_0`, `|T_0| ≤ 2^{17}`) + integer responses + `use_hint` carries
  A_term : Fin rank → Fin width → R60
  T1_term : Fin rank → R60
  T0_int : Fin rank → Fin 64 → Int
  c₁ : PM.Poly
  c₂ : PM.Poly
  z1Int_1 : Fin width → Fin 64 → Int
  z1Int_2 : Fin width → Fin 64 → Int
  hintDelta_1 : Fin rank → Fin 64 → Int
  hintDelta_2 : Fin rank → Fin 64 → Int
  -- 3-ring masked constant-term ties bound directly to the terminal witness `xExt`
  tieCoeff : Fin 3 → Fin width → Fin 64 → F
  tieRing : Fin 3 → R60
  w_tie : Fin 3 → R60
  tieMask : Fin 3 → Spliff.ZK.LinearTail
  rhs : Fin 3 → F

/-- Ring projections of the Rice-decoded integer responses `z1Int_1, z1Int_2`. -/
def Splf60V03LinkedInstance.z1_1 (inst : Splf60V03LinkedInstance) (col : Fin inst.width) : R60 :=
  intToRq P60 64 (inst.z1Int_1 col)

def Splf60V03LinkedInstance.z1_2 (inst : Splf60V03LinkedInstance) (col : Fin inst.width) : R60 :=
  intToRq P60 64 (inst.z1Int_2 col)

/-- Unrounded verifier base `A_term · z_1 - c · 2^{18} T_1` (`terminal.rs::hint_base`). -/
def Splf60V03LinkedInstance.hintBase_1 (inst : Splf60V03LinkedInstance) (r : Fin inst.rank) : R60 :=
  fun k => dotR60 (inst.A_term r) inst.z1_1 k -
    mulRq P60 64 (intToRq P60 64 inst.c₁) (fun j => ((2 ^ 18 : Nat) : F) * inst.T1_term r j) k

def Splf60V03LinkedInstance.hintBase_2 (inst : Splf60V03LinkedInstance) (r : Fin inst.rank) : R60 :=
  fun k => dotR60 (inst.A_term r) inst.z1_2 k -
    mulRq P60 64 (intToRq P60 64 inst.c₂) (fun j => ((2 ^ 18 : Nat) : F) * inst.T1_term r j) k

/-- High-bin nonce vector `high` recovered by `use_hint` at drop `riceK + 2` (`terminal.rs:477`). -/
def Splf60V03LinkedInstance.wHigh_1 (inst : Splf60V03LinkedInstance)
    (r : Fin inst.rank) (k : Fin 64) : Nat :=
  useHintHigh (inst.riceK + 2) (inst.hintBase_1 r k) (inst.hintDelta_1 r k)

def Splf60V03LinkedInstance.wHigh_2 (inst : Splf60V03LinkedInstance)
    (r : Fin inst.rank) (k : Fin 64) : Nat :=
  useHintHigh (inst.riceK + 2) (inst.hintBase_2 r k) (inst.hintDelta_2 r k)

/-- Implicit identity-block error response `z_2 = centered((high << (riceK + 2)) - hintBase)`
reconstructed by `use_hint` (`codec.rs:203`, `terminal.rs:477`). -/
def Splf60V03LinkedInstance.z2Int_1 (inst : Splf60V03LinkedInstance)
    (r : Fin inst.rank) (k : Fin 64) : Int :=
  useHintResidual (inst.riceK + 2) (inst.hintBase_1 r k) (inst.hintDelta_1 r k)

def Splf60V03LinkedInstance.z2Int_2 (inst : Splf60V03LinkedInstance)
    (r : Fin inst.rank) (k : Fin 64) : Int :=
  useHintResidual (inst.riceK + 2) (inst.hintBase_2 r k) (inst.hintDelta_2 r k)

def Splf60V03LinkedInstance.z2_1 (inst : Splf60V03LinkedInstance) (r : Fin inst.rank) : R60 :=
  intToRq P60 64 (inst.z2Int_1 r)

def Splf60V03LinkedInstance.z2_2 (inst : Splf60V03LinkedInstance) (r : Fin inst.rank) : R60 :=
  intToRq P60 64 (inst.z2Int_2 r)

/-- Extracted unit-cleared terminal witness `xExt = (c₁ - c₂)^{-1} (z1_1 - z1_2)` in `R_60`. -/
def Splf60V03LinkedInstance.xExt (inst : Splf60V03LinkedInstance) (col : Fin inst.width) : R60 :=
  let fDiff := intToRq P60 64 (fun i => inst.c₁ i - inst.c₂ i)
  let uInv := invRq P60 3 ZETA16 fDiff
  mulRq P60 64 uInv (fun k => inst.z1_1 col k - inst.z1_2 col k)

/-- Verifier L2 acceptance bound `2 * (width + rank) * 64 * 2^{2 * riceK}` (`terminal.rs::verify_direct`). -/
def Splf60V03LinkedInstance.termNormBoundSq (inst : Splf60V03LinkedInstance) : Nat :=
  2 * (inst.width + inst.rank) * 64 * 2 ^ (2 * inst.riceK)

/-- Exact squared-L2 relaxed opening bound `B_relaxed` for `(Δz1Int, Δz2TrueInt)`. -/
def Splf60V03LinkedInstance.B_relaxed (inst : Splf60V03LinkedInstance) : Nat :=
  8 * inst.termNormBoundSq + 2 * inst.rank * (64 * ((64 * (62 * 2 ^ 17)) * (64 * (62 * 2 ^ 17))))

/-- Exact infinity-norm relaxed opening bound `B_inf_relaxed` (`2 * B_inf_relaxed < P60`). -/
def Splf60V03LinkedInstance.B_inf_relaxed (inst : Splf60V03LinkedInstance) : Nat :=
  818 * 2 ^ inst.riceK + 64 * (62 * 2 ^ 17)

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

/-- All linked verifier checks for `Splf60V03LinkedInstance`:
includes SHUTTLE `CompressT` (`DROP_T = 18`), explicit `use_hint` nonce-drop (`riceK + 2`)
reconstruction, real Rice `ℓ_∞` and `ℓ_2` verifier norm gates (`terminal.rs:468-479`),
direct binding of `xExt` to `W`, and 3-ring masked tie checks. -/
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
  -- (6) SHUTTLE `CompressT` + `use_hint` (`riceK + 2`) 2-fork Whiteout Mod-4 + real norm bounds
  riceKBound : inst.riceK ≤ 30
  dimBound : inst.width + inst.rank ≤ V03.terminalWidth + 26
  t0Bound : ∀ r k, (inst.T0_int r k).natAbs ≤ 2 ^ 17
  c1Bound : ∀ i, (inst.c₁ i).natAbs ≤ 31
  c2Bound : ∀ i, (inst.c₂ i).natAbs ≤ 31
  mod4Distinct : ∃ i, inst.c₁ i % 4 ≠ inst.c₂ i % 4
  hintDeltaBound1 : ∀ r k, -16 ≤ inst.hintDelta_1 r k ∧ inst.hintDelta_1 r k < 16
  hintDeltaBound2 : ∀ r k, -16 ≤ inst.hintDelta_2 r k ∧ inst.hintDelta_2 r k < 16
  sameHigh : ∀ r k, inst.wHigh_1 r k = inst.wHigh_2 r k
  z1InfBound1 : ∀ col k, (inst.z1Int_1 col k).natAbs ≤ 12 * 2 ^ inst.riceK
  z1InfBound2 : ∀ col k, (inst.z1Int_2 col k).natAbs ≤ 12 * 2 ^ inst.riceK
  l2Bound1 : l2Sq inst.z1Int_1 inst.z2Int_1 ≤ inst.termNormBoundSq
  l2Bound2 : l2Sq inst.z1Int_2 inst.z2Int_2 ≤ inst.termNormBoundSq
  -- (7) Direct witness binding (`xExt` embeds `W`) + 3-ring masked tie checks on the same 2 forks
  xExtBindsW : ∀ l m a,
    inst.xExt (inst.wCol l m a) (inst.wSlot l m a) = paper% intToFq P60 (inst.W l m a)
  tieFork1 : ∀ t : Fin 3, ∀ k : Fin 64,
    dotR60 (fun col => adjointRq (inst.tieCoeff t col)) inst.z1_1 k =
      inst.w_tie t k + mulRq P60 64 (intToRq P60 64 inst.c₁) (inst.tieRing t) k
  tieFork2 : ∀ t : Fin 3, ∀ k : Fin 64,
    dotR60 (fun col => adjointRq (inst.tieCoeff t col)) inst.z1_2 k =
      inst.w_tie t k + mulRq P60 64 (intToRq P60 64 inst.c₂) (inst.tieRing t) k
  tieConstant : ∀ t : Fin 3,
    Spliff.ZK.maskedTie (inst.tieRing t) (inst.tieMask t) 0 = inst.rhs t

/-- **Bounded Witness-Extended Cross-Layer Linked `SPLF60` v0.3 AoK Soundness**:
With explicit `use_hint` nonce-drop (`riceK + 2`) reconstruction (`z2Int_i`), real verifier
norm gates (`|z_1| ≤ 12 · 2^k` and `l2Sq z_1 z_2 ≤ 2 (width + rank) · 64 · 2^{2k}`), and
direct binding between the extracted terminal witness `xExt` and the Stage-1 table witness `W`:
1. Global Booleanity `W l m a ∈ {0, 1}` AND exact centered readout
   `centeredF60 (xExt (wCol l m a) (wSlot l m a)) = W l m a` (uniquely determining `W` over `ℤ`
   directly from `xExt`!),
2. Strict `(V8)` one-hotness and `d = 1` Shout lookup on `e` sliced from `W`,
3. Exact 8-byte carry chain and Hotwire cycle permutation,
4. Exact zero-wrap `B4 -> PM60` integer quotient across all `2 * 6 * 256` coordinates,
5. Explicit `use_hint` (`riceK + 2`) 2-fork equation derivation + non-vacuous relaxed short
   opening `(Δz1Int, Δz2TrueInt)` of `T_true = 2^{18} T_1 + T_0` satisfying:
   - `l2Sq Δz1Int Δz2TrueInt ≤ inst.B_relaxed`,
   - `∀ col k, (Δz1Int col k).natAbs ≤ 24 * 2 ^ inst.riceK ∧ 2 * (Δz1Int col k).natAbs < P60`,
   - `∀ r k, (Δz2TrueInt r k).natAbs ≤ inst.B_inf_relaxed ∧ 2 * inst.B_inf_relaxed < P60`,
   - `A_term · Δz1 + Δz2_true = (c₁ - c₂) · T_true` and `A_term · xExt + eExt = T_true` in `R_60`,
6. 3-ring constant-term tie equations `∑_col finDotF (tieCoeff t col) (xExt col) = rhs t`
   directly on `xExt` + bijective `OnePreimage` non-constant tie hiding. -/
theorem spliff_v03_linked_end_to_end_soundness (inst : Splf60V03LinkedInstance)
    (hv : Splf60V03LinkedVerified inst) :
    let zFold := prefold inst.γ inst.Z_b4
    let cFold := fun j => (finSum fun l => inst.γ l * inst.C_b4 l j) % inst.p j
    let dFold := fun j => finSum fun m => inst.A_b4 j m * zFold m
    let δc : Fin 64 → Int := fun i => inst.c₁ i - inst.c₂ i
    let fDiff := intToRq P60 64 δc
    let uInv := invRq P60 3 ZETA16 fDiff
    let Δz1Int : Fin inst.width → Fin 64 → Int :=
      fun col k => inst.z1Int_1 col k - inst.z1Int_2 col k
    let Δz1 : Fin inst.width → R60 := fun col k => inst.z1_1 col k - inst.z1_2 col k
    let t0Shift : Fin inst.rank → Fin 64 → Int := fun r => mulPoly64Int δc (inst.T0_int r)
    let Δz2TrueInt : Fin inst.rank → Fin 64 → Int :=
      fun r k => (inst.z2Int_1 r k - inst.z2Int_2 r k) + t0Shift r k
    let Δz2_true : Fin inst.rank → R60 :=
      fun r k => (inst.z2_1 r k - inst.z2_2 r k) + intToRq P60 64 (t0Shift r) k
    let xExt : Fin inst.width → R60 := inst.xExt
    let eExt : Fin inst.rank → R60 := fun r => mulRq P60 64 uInv (Δz2_true r)
    -- (1) Global Booleanity of `W` & exact centered recovery of `W` from `xExt`
    ((∀ l m a, inst.W l m a = 0 ∨ inst.W l m a = 1) ∧
     (∀ l m a, centeredF60 (xExt (inst.wCol l m a) (inst.wSlot l m a)) = inst.W l m a)) ∧
    -- (2) Strict `(V8)` one-hotness and `d = 1` Shout on `e` sliced from `W`
    (∃ y : Fin inst.N_lut,
      (inst.e y = 1 ∧ ∀ i, i ≠ y → inst.e i = 0) ∧
      ((List.finRange inst.N_lut).map (fun i => inst.lut i * inst.e i)).sum = inst.lut y) ∧
    -- (3) Exact 8-byte carry chain & Hotwire cycle permutation
    ((∃ c, CarryChain 8 inst.aByte inst.bByte inst.sByte c ∧ c 8 = inst.cOut) ∧
     inst.cycles.Perm (List.range inst.T_cyc)) ∧
    -- (4) Exact zero-wrap `B4 -> PM60` integer quotient on linked `Z_b4 = W · Alpha`
    ((∀ l m, (inst.Z_b4 l m).natAbs ≤ 255) ∧
     ∀ j : Fin V03.b4Image,
       (dFold j - cFold j).natAbs < P60 / 2 ∧
       dFold j - cFold j = inst.p j * inst.qClaim j ∧
       dFold j % inst.p j = cFold j) ∧
    -- (5) `use_hint` (`riceK + 2`) 2-fork bounded relaxed short opening & unit-cleared extraction
    ((∀ r k, (t0Shift r k).natAbs ≤ 64 * (62 * 2 ^ 17)) ∧
     l2Sq Δz1Int Δz2TrueInt ≤ inst.B_relaxed ∧
     2 * inst.B_inf_relaxed < P60 ∧
     (∀ col k, (Δz1Int col k).natAbs ≤ 24 * 2 ^ inst.riceK ∧
       2 * (Δz1Int col k).natAbs < P60 ∧
       intToRq P60 64 (Δz1Int col) k = Δz1 col k) ∧
     (∀ r k, (Δz2TrueInt r k).natAbs ≤ inst.B_inf_relaxed ∧
       2 * (Δz2TrueInt r k).natAbs < P60 ∧
       intToRq P60 64 (Δz2TrueInt r) k = Δz2_true r k) ∧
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
  intro zFold cFold dFold δc fDiff uInv Δz1Int Δz1 t0Shift Δz2TrueInt Δz2_true xExt eExt
  -- (1) Global Booleanity of `W` from `inst.blocks` + centered recovery from `xExt`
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
  have hWrec : ∀ l m a, centeredF60 (xExt (inst.wCol l m a) (inst.wSlot l m a)) = inst.W l m a := by
    intro l m a
    change centeredF60 (inst.xExt (inst.wCol l m a) (inst.wSlot l m a)) = inst.W l m a
    rw [hv.xExtBindsW l m a]
    apply centeredF60_intToFq
    rcases hWbits l m a with h0 | h1
    · rw [h0]; decide
    · rw [h1]; decide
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
  have hb4 : ∀ j : Fin V03.b4Image,
      (dFold j - cFold j).natAbs < P60 / 2 ∧
      dFold j - cFold j = inst.p j * inst.qClaim j ∧
      dFold j % inst.p j = cFold j := by
    intro j
    obtain ⟨_, hdiff, _, hexact, hres, huniq⟩ := hQ j
    have hqEq : inst.qClaim j = Q j := (huniq (inst.qClaim j) (hv.qBound j)).2 (hv.pm60Congr j)
    exact ⟨hdiff, hqEq ▸ hexact, hres⟩
  -- (5) Whiteout Mod-4 unit diff + explicit `use_hint` (`riceK + 2`) reconstruction + norm bounds
  obtain ⟨hδBnd, hfu, huf⟩ := mod4_lift_unit_diff inst.c₁ inst.c₂ hv.c1Bound hv.c2Bound hv.mod4Distinct
  have ht0ShiftBnd : ∀ r k, (t0Shift r k).natAbs ≤ 64 * (62 * 2 ^ 17) := fun r k =>
    mulPoly64Int_bound δc (inst.T0_int r) 62 (2 ^ 17) hδBnd (hv.t0Bound r) k
  -- Squared-L2 bound `l2Sq Δz1Int Δz2TrueInt ≤ inst.B_relaxed`
  have hl2Relaxed : l2Sq Δz1Int Δz2TrueInt ≤ inst.B_relaxed := by
    have hdz1 : vecSq64 Δz1Int ≤ 2 * (vecSq64 inst.z1Int_1 + vecSq64 inst.z1Int_2) :=
      vecSq64_sub_le inst.z1Int_1 inst.z1Int_2
    have hdz2sub : vecSq64 (fun r k => inst.z2Int_1 r k - inst.z2Int_2 r k) ≤
        2 * (vecSq64 inst.z2Int_1 + vecSq64 inst.z2Int_2) :=
      vecSq64_sub_le inst.z2Int_1 inst.z2Int_2
    have hdz2tot : vecSq64 Δz2TrueInt ≤
        2 * (vecSq64 (fun r k => inst.z2Int_1 r k - inst.z2Int_2 r k) + vecSq64 t0Shift) :=
      vecSq64_add_le (fun r k => inst.z2Int_1 r k - inst.z2Int_2 r k) t0Shift
    have ht0Sq : vecSq64 t0Shift ≤
        inst.rank * (64 * ((64 * (62 * 2 ^ 17)) * (64 * (62 * 2 ^ 17)))) :=
      vecSq64_bound_const t0Shift (64 * (62 * 2 ^ 17)) ht0ShiftBnd
    have hb1 := hv.l2Bound1
    have hb2 := hv.l2Bound2
    unfold l2Sq at hb1 hb2
    unfold l2Sq Splf60V03LinkedInstance.B_relaxed
    omega
  -- Exact `< P60` non-wrap infinity bounds from `riceK ≤ 30` and `width + rank ≤ 1306`
  have hpowK : 2 ^ inst.riceK ≤ 2 ^ 30 := Nat.pow_le_pow_right (by decide) hv.riceKBound
  have hBinfNoWrap : 2 * inst.B_inf_relaxed < P60 := by
    unfold Splf60V03LinkedInstance.B_inf_relaxed P60
    omega
  have hintHomSub (a b : Fin 64 → Int) (k : Fin 64) :
      intToRq P60 64 (fun j => a j - b j) k = intToRq P60 64 a k - intToRq P60 64 b k := by
    obtain ⟨_, hAdd, hNeg, _⟩ := paper% intToFq_hom P60
    change paper% intToFq P60 (a k - b k) = paper% intToFq P60 (a k) - paper% intToFq P60 (b k)
    rw [Int.sub_eq_add_neg, hAdd, hNeg]
    grind only
  have hintHomAdd (a b : Fin 64 → Int) (k : Fin 64) :
      intToRq P60 64 (fun j => a j + b j) k = intToRq P60 64 a k + intToRq P60 64 b k := by
    obtain ⟨_, hAdd, _, _⟩ := paper% intToFq_hom P60
    exact hAdd (a k) (b k)
  have hΔz1Props : ∀ col k, (Δz1Int col k).natAbs ≤ 24 * 2 ^ inst.riceK ∧
      2 * (Δz1Int col k).natAbs < P60 ∧
      intToRq P60 64 (Δz1Int col) k = Δz1 col k := by
    intro col k
    have h1 := hv.z1InfBound1 col k
    have h2 := hv.z1InfBound2 col k
    have htri := Int.natAbs_sub_le (inst.z1Int_1 col k) (inst.z1Int_2 col k)
    have hle : (Δz1Int col k).natAbs ≤ 24 * 2 ^ inst.riceK := by dsimp only [Δz1Int]; omega
    have hlt : 2 * (Δz1Int col k).natAbs < P60 := by unfold P60; omega
    exact ⟨hle, hlt, hintHomSub (inst.z1Int_1 col) (inst.z1Int_2 col) k⟩
  have hz2CoordLe (z1 : Fin inst.width → Fin 64 → Int) (z2 : Fin inst.rank → Fin 64 → Int)
      (hl2 : l2Sq z1 z2 ≤ inst.termNormBoundSq) (r : Fin inst.rank) (k : Fin 64) :
      (z2 r k).natAbs ≤ 409 * 2 ^ inst.riceK := by
    have hcsq : (z2 r k).natAbs * (z2 r k).natAbs ≤ vecSq64 z2 := coord_sq_le_vecSq64 z2 r k
    have hleTot : vecSq64 z2 ≤ inst.termNormBoundSq := by
      unfold l2Sq at hl2; omega
    have hdim : inst.width + inst.rank ≤ 1306 := hv.dimBound
    have htermLe : inst.termNormBoundSq ≤ 167168 * (2 ^ inst.riceK * 2 ^ inst.riceK) := by
      unfold Splf60V03LinkedInstance.termNormBoundSq
      rw [Nat.two_mul inst.riceK, Nat.pow_add]
      have h1 : 2 * (inst.width + inst.rank) * 64 ≤ 167168 := by omega
      exact Nat.mul_le_mul_right _ h1
    have hsqLt : (z2 r k).natAbs * (z2 r k).natAbs <
        (409 * 2 ^ inst.riceK + 1) * (409 * 2 ^ inst.riceK + 1) := by
      have hSquare : 167168 * (2 ^ inst.riceK * 2 ^ inst.riceK) <
          (409 * 2 ^ inst.riceK + 1) * (409 * 2 ^ inst.riceK + 1) := by
        have hpos : 0 < 2 ^ inst.riceK := Nat.pow_pos (by decide)
        have hexp : (409 * 2 ^ inst.riceK + 1) * (409 * 2 ^ inst.riceK + 1) =
            167281 * (2 ^ inst.riceK * 2 ^ inst.riceK) + 818 * 2 ^ inst.riceK + 1 := by
          grind only
        rw [hexp]; omega
      exact Nat.lt_of_le_of_lt (Nat.le_trans hcsq (Nat.le_trans hleTot htermLe)) hSquare
    apply Classical.byContradiction
    intro hgt
    have hge : 409 * 2 ^ inst.riceK + 1 ≤ (z2 r k).natAbs := by omega
    have := Nat.mul_le_mul hge hge
    omega
  have hΔz2Props : ∀ r k, (Δz2TrueInt r k).natAbs ≤ inst.B_inf_relaxed ∧
      2 * (Δz2TrueInt r k).natAbs < P60 ∧
      intToRq P60 64 (Δz2TrueInt r) k = Δz2_true r k := by
    intro r k
    have hz2_1 := hz2CoordLe inst.z1Int_1 inst.z2Int_1 hv.l2Bound1 r k
    have hz2_2 := hz2CoordLe inst.z1Int_2 inst.z2Int_2 hv.l2Bound2 r k
    have ht0 := ht0ShiftBnd r k
    have htri1 := Int.natAbs_sub_le (inst.z2Int_1 r k) (inst.z2Int_2 r k)
    have htri2 := Int.natAbs_add_le (inst.z2Int_1 r k - inst.z2Int_2 r k) (t0Shift r k)
    have hle : (Δz2TrueInt r k).natAbs ≤ inst.B_inf_relaxed := by
      dsimp only [Δz2TrueInt]; unfold Splf60V03LinkedInstance.B_inf_relaxed; omega
    have hlt : 2 * (Δz2TrueInt r k).natAbs < P60 := Nat.lt_of_le_of_lt (Nat.mul_le_mul_left 2 hle) hBinfNoWrap
    have hRq : intToRq P60 64 (Δz2TrueInt r) k = Δz2_true r k := by
      dsimp only [Δz2TrueInt, Δz2_true]
      rw [hintHomAdd (fun j => inst.z2Int_1 r j - inst.z2Int_2 r j) (t0Shift r) k,
        hintHomSub (inst.z2Int_1 r) (inst.z2Int_2 r) k]
      rfl
    exact ⟨hle, hlt, hRq⟩
  -- Derive `fork1` and `fork2` directly from `useHintResidual_spec` at drop `riceK + 2`
  have hfork1 (r : Fin inst.rank) (k : Fin 64) :
      dotR60 (inst.A_term r) inst.z1_1 k + inst.z2_1 r k =
        ((inst.wHigh_1 r k * 2 ^ (inst.riceK + 2) : Nat) : F) +
          mulRq P60 64 (intToRq P60 64 inst.c₁) (fun j => ((2 ^ 18 : Nat) : F) * inst.T1_term r j) k := by
    have hu := (useHintResidual_spec (inst.riceK + 2) (inst.hintBase_1 r k) (inst.hintDelta_1 r k)).2
    change dotR60 (inst.A_term r) inst.z1_1 k +
        paper% intToFq P60 (useHintResidual (inst.riceK + 2) (inst.hintBase_1 r k) (inst.hintDelta_1 r k)) =
      ((useHintHigh (inst.riceK + 2) (inst.hintBase_1 r k) (inst.hintDelta_1 r k) * 2 ^ (inst.riceK + 2) : Nat) : F) + _
    unfold Splf60V03LinkedInstance.hintBase_1 at hu ⊢
    grind only
  have hfork2 (r : Fin inst.rank) (k : Fin 64) :
      dotR60 (inst.A_term r) inst.z1_2 k + inst.z2_2 r k =
        ((inst.wHigh_1 r k * 2 ^ (inst.riceK + 2) : Nat) : F) +
          mulRq P60 64 (intToRq P60 64 inst.c₂) (fun j => ((2 ^ 18 : Nat) : F) * inst.T1_term r j) k := by
    rw [hv.sameHigh r k]
    have hu := (useHintResidual_spec (inst.riceK + 2) (inst.hintBase_2 r k) (inst.hintDelta_2 r k)).2
    change dotR60 (inst.A_term r) inst.z1_2 k +
        paper% intToFq P60 (useHintResidual (inst.riceK + 2) (inst.hintBase_2 r k) (inst.hintDelta_2 r k)) =
      ((useHintHigh (inst.riceK + 2) (inst.hintBase_2 r k) (inst.hintDelta_2 r k) * 2 ^ (inst.riceK + 2) : Nat) : F) + _
    unfold Splf60V03LinkedInstance.hintBase_2 at hu ⊢
    grind only
  have hRelaxed : ∀ r : Fin inst.rank, ∀ k : Fin 64,
      dotR60 (inst.A_term r) Δz1 k + Δz2_true r k = mulRq P60 64 fDiff (inst.T_true r) k := by
    intro r k
    have hsub : dotR60 (inst.A_term r) Δz1 k + (inst.z2_1 r k - inst.z2_2 r k) =
        mulRq P60 64 fDiff (fun j => ((2 ^ 18 : Nat) : F) * inst.T1_term r j) k := by
      have hdot := congrFun (dotR60_sub (inst.A_term r) inst.z1_1 inst.z1_2) k
      have hf1 := hfork1 r k
      have hf2 := hfork2 r k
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
    change dotR60 (inst.A_term r) (fun col => mulRq P60 64 uInv (Δz1 col)) k +
      mulRq P60 64 uInv (Δz2_true r) k = inst.T_true r k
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
  exact ⟨⟨hWbits, hWrec⟩, ⟨y', hyOne, hy'Lookup⟩, ⟨hcarry, hcyc⟩, ⟨hzBound, hb4⟩,
    ⟨ht0ShiftBnd, hl2Relaxed, hBinfNoWrap, hΔz1Props, hΔz2Props, hRelaxed, ⟨hfu, huf⟩, hExt⟩, hTie⟩

/-- Named theorem `spliff_v03_bounded_aok_soundness` upgrading the linked end-to-end AoK
soundness claim with explicit `use_hint` (`k + 2`) reconstruction, verifier response norm gates,
and direct `xExt -> W` witness recovery (`lean-a.md` `#3`). -/
theorem spliff_v03_bounded_aok_soundness (inst : Splf60V03LinkedInstance)
    (hv : Splf60V03LinkedVerified inst) :
    let zFold := prefold inst.γ inst.Z_b4
    let cFold := fun j => (finSum fun l => inst.γ l * inst.C_b4 l j) % inst.p j
    let dFold := fun j => finSum fun m => inst.A_b4 j m * zFold m
    let δc : Fin 64 → Int := fun i => inst.c₁ i - inst.c₂ i
    let fDiff := intToRq P60 64 δc
    let uInv := invRq P60 3 ZETA16 fDiff
    let Δz1Int : Fin inst.width → Fin 64 → Int :=
      fun col k => inst.z1Int_1 col k - inst.z1Int_2 col k
    let Δz1 : Fin inst.width → R60 := fun col k => inst.z1_1 col k - inst.z1_2 col k
    let t0Shift : Fin inst.rank → Fin 64 → Int := fun r => mulPoly64Int δc (inst.T0_int r)
    let Δz2TrueInt : Fin inst.rank → Fin 64 → Int :=
      fun r k => (inst.z2Int_1 r k - inst.z2Int_2 r k) + t0Shift r k
    let Δz2_true : Fin inst.rank → R60 :=
      fun r k => (inst.z2_1 r k - inst.z2_2 r k) + intToRq P60 64 (t0Shift r) k
    let xExt : Fin inst.width → R60 := inst.xExt
    let eExt : Fin inst.rank → R60 := fun r => mulRq P60 64 uInv (Δz2_true r)
    ((∀ l m a, inst.W l m a = 0 ∨ inst.W l m a = 1) ∧
     (∀ l m a, centeredF60 (xExt (inst.wCol l m a) (inst.wSlot l m a)) = inst.W l m a)) ∧
    (∃ y : Fin inst.N_lut,
      (inst.e y = 1 ∧ ∀ i, i ≠ y → inst.e i = 0) ∧
      ((List.finRange inst.N_lut).map (fun i => inst.lut i * inst.e i)).sum = inst.lut y) ∧
    ((∃ c, CarryChain 8 inst.aByte inst.bByte inst.sByte c ∧ c 8 = inst.cOut) ∧
     inst.cycles.Perm (List.range inst.T_cyc)) ∧
    ((∀ l m, (inst.Z_b4 l m).natAbs ≤ 255) ∧
     ∀ j : Fin V03.b4Image,
       (dFold j - cFold j).natAbs < P60 / 2 ∧
       dFold j - cFold j = inst.p j * inst.qClaim j ∧
       dFold j % inst.p j = cFold j) ∧
    ((∀ r k, (t0Shift r k).natAbs ≤ 64 * (62 * 2 ^ 17)) ∧
     l2Sq Δz1Int Δz2TrueInt ≤ inst.B_relaxed ∧
     2 * inst.B_inf_relaxed < P60 ∧
     (∀ col k, (Δz1Int col k).natAbs ≤ 24 * 2 ^ inst.riceK ∧
       2 * (Δz1Int col k).natAbs < P60 ∧
       intToRq P60 64 (Δz1Int col) k = Δz1 col k) ∧
     (∀ r k, (Δz2TrueInt r k).natAbs ≤ inst.B_inf_relaxed ∧
       2 * (Δz2TrueInt r k).natAbs < P60 ∧
       intToRq P60 64 (Δz2TrueInt r) k = Δz2_true r k) ∧
     (∀ r : Fin inst.rank, ∀ k : Fin 64,
       dotR60 (inst.A_term r) Δz1 k + Δz2_true r k = mulRq P60 64 fDiff (inst.T_true r) k) ∧
     (mulRq P60 64 fDiff uInv = oneRq P60 64 ∧ mulRq P60 64 uInv fDiff = oneRq P60 64) ∧
     (∀ r : Fin inst.rank, ∀ k : Fin 64,
       dotR60 (inst.A_term r) xExt k + eExt r k = inst.T_true r k)) ∧
    (∀ t : Fin 3,
      dotR60 (fun col => adjointRq (inst.tieCoeff t col)) xExt = inst.tieRing t ∧
      (List.finRange inst.width).foldr
        (fun col acc => finDotF (inst.tieCoeff t col) (xExt col) + acc) (0 : F) = inst.rhs t ∧
      PositiveConeGram.Gadgets.OnePreimage (fun m : Spliff.ZK.LinearTail =>
        fun j : Fin 63 => Spliff.ZK.maskedTie (inst.tieRing t) m j.succ)) :=
  spliff_v03_linked_end_to_end_soundness inst hv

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

/-! ### 4. Historical two-column `hop::fold` Vandermonde extraction
Decoded columns 2, 4 and 6 are retired. Every v0.3.0 direct or folded receipt
opens one terminal column. The wire stores the decoded column tag plus one. -/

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

/-- **Retired two-column `hop::fold` three-fork extraction**
1. **General 3-fork Vandermonde extraction over `R_60`**: From any 3 challenges
   `c₀, c₁, c₂ : R_60` whose pairwise differences `c₁ - c₀`, `c₂ - c₀`, `c₂ - c₁` have
   inverses in `R_60`, if the folded tie identity
   `(L₁ + c_m L₀) · (x₀ + c_m x₁) = E₀ + c_m D + c_m² E₂`
   holds for `m ∈ {0, 1, 2}`, then ALL THREE unmixed terms are uniquely recovered:
   - `D = L₀ · x₀ + L₁ · x₁` (diagonal tie),
   - `E₀ = L₁ · x₀` and `E₂ = L₀ · x₁` (both cross terms).
2. **Concrete quinary instantiation**: Any 3 distinct quinary challenges `q₀, q₁, q₂ : PM.Poly`
   (as in the earlier hop construction) automatically supply all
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

open PositiveConeGram.AxiomAudit in
#assert_std_axioms
  Spliff.UnifiedProtocol.gram_four_digits
  Spliff.UnifiedProtocol.tensor_mask_bit
  Spliff.UnifiedProtocol.tensor_disjoint_bit
  Spliff.UnifiedProtocol.tensor_resident_i32
  Spliff.UnifiedProtocol.folded_z_unsigned_dot
  Spliff.UnifiedProtocol.globalGram_u64
  Spliff.UnifiedProtocol.off_diag_chain_folded_no_wrap
  Spliff.UnifiedProtocol.b4_shoup
  Spliff.UnifiedProtocol.b4_butterfly
  Spliff.UnifiedProtocol.b4_transform_bounds
  Spliff.UnifiedProtocol.b4_reciprocal
  Spliff.UnifiedProtocol.b4_key_digits
  Spliff.UnifiedProtocol.b4_split_quotient
  Spliff.UnifiedProtocol.b4_split_to_pm60_nowrap_sound
  Spliff.UnifiedProtocol.spliff_v03_unified_composed_soundness
  Spliff.UnifiedProtocol.spliff_v03_linked_end_to_end_soundness
