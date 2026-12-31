import Spliff.WholeSystemSecurity
import Spliff.TensorCompleteness
import Spliff.CompletenessProofs

/-!
# Honest TensorBin1 projections and the two-digit Y codec

The host computes an integer contraction, checks narrowing to i32 and
stores two signed digits. We compare it to centering modulo either stage-one
modulus over the full virtual address space. The probability result uses
ideal challenge marginals. Neither the hash nor SIMD code is modeled here.
-/

namespace Spliff.ProjectionCodec
open Spliff.ConfidenceTheorems Spliff.TensorCompleteness
open Spliff.SingleRingZeroBridge
open PositiveConeGram.SchwartzZippel PositiveConeGram.GameExtractor
open PositiveConeGram.Extraction (ctrMod ctrMod_eq_of_dvd_sub ctrMod_two_mul_abs_lt ctrMod_dvd_sub)
set_option autoImplicit false
set_option maxHeartbeats 800000

variable {a b c k r : Nat} {Ω : Type}

/-- The two masks in folded.rs::decomp_y_1024 are applied after the sign check. -/
def decompY (v : Int) : Option (Int × Int) :=
  let shifted := v + 512 + 512 * 1024
  if shifted < 0 ∨ shifted ≥ 1024^2 then none else
    some (((shifted.toNat &&& 1023) : Nat) - (512 : Int),
      (((shifted.toNat >>> 10) &&& 1023) : Nat) - (512 : Int))

/-- The final checked conversion in PackedWitness::compute_y followed by packing. -/
def encode (v : Int) : Option (Int × Int) :=
  if -2^31 ≤ v ∧ v < 2^31 then decompY v else none

theorem encode_none (v : Int) :
    encode v = none ↔ v < -524800 ∨ 523776 ≤ v := by
  unfold encode decompY
  dsimp only
  split
  · split <;> simp <;> omega
  · simp; omega

private theorem mask (n : Nat) : n &&& 1023 = n % 1024 :=
  Nat.and_two_pow_sub_one_eq_mod n 10

/-- Both digit ranges, readout and the reverse direction (uniqueness). -/
theorem encode_some (v lo hi : Int) :
    encode v = some (lo,hi) ↔
      -512 ≤ lo ∧ lo < 512 ∧ -512 ≤ hi ∧ hi < 512 ∧ v = lo + 1024*hi := by
  unfold encode decompY
  dsimp only
  simp only [mask, Nat.shiftRight_eq_div_pow]
  split
  · split
    · simp only [reduceCtorEq, false_iff]; omega
    · simp only [Option.some.injEq, Prod.mk.injEq]
      omega
  · simp only [reduceCtorEq, false_iff]; omega

theorem endpoints :
    encode (-524801) = none ∧ encode (-524800) = some (-512,-512) ∧
    encode 523775 = some (511,511) ∧ encode 523776 = none := by decide +kernel

abbrev Column (a b c : Nat) := Fin c → Fin b → Fin a → Int
abbrev Signs (a b c : Nat) := (Draw a × Draw b) × Draw c
def Binary (w : Column a b c) := ∀ i j l, w i j l = 0 ∨ w i j l = 1
def rational (w : Column a b c) := fun i j l => (w i j l : Rat)

/-- Bias-corrected bit count in folded/bin1.rs, on the inner axis.
The bias counts every negative sign, including positions holding zero. -/
def counts : {n : Nat} → (Fin n → Int) → Draw n → Int × Int
  | 0, _, _ => (0,0)
  | _+1, w, s =>
    let tail := counts (fun i => w i.succ) (fun i => s i.succ)
    let z := bin1Val (s 0)
    let bit := decide (w 0 = 1)
    let negative := decide (z < 0)
    (((bit ^^ negative) && decide (z ≠ 0)).toNat + tail.1,
      negative.toNat + tail.2)

def biasedDot {n : Nat} (w : Fin n → Int) (s : Draw n) : Int :=
  (counts w s).1 - (counts w s).2

private theorem ternary (x : Fin 4) :
    bin1Val x = -1 ∨ bin1Val x = 0 ∨ bin1Val x = 1 := by
  revert x; decide

theorem bias_correct {n : Nat} (w : Fin n → Int) (s : Draw n)
    (hw : ∀ i, w i = 0 ∨ w i = 1) :
    biasedDot w s = dotFin w (fun i => bin1Val (s i)) := by
  unfold biasedDot
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [counts, dotFin, ← ih _ _ (fun i => hw i.succ)]
    rcases hw 0 with h|h <;> rcases ternary (s 0) with e|e|e <;>
      simp [h,e] <;> omega

def contract {n : Nat} (w : Fin n → Int) (s : Draw n) :=
  dotFin w (fun i => bin1Val (s i))

def hostY (w : Column a b c) (s : Signs a b c) :=
  contract (fun i => contract (fun j => biasedDot (w i j) s.1.1) s.1.2) s.2

private theorem cast_contract {n : Nat} (w : Fin n → Int) (s : Draw n) :
    (contract w s : Rat) = dot (fun i => (w i : Rat)) s := by
  unfold contract
  induction n with
  | zero => rfl
  | succ n ih => simp only [dotFin, dot, Rat.intCast_add, Rat.intCast_mul, ih]

theorem projection_eq (w : Column a b c) (s : Signs a b c) (hw : Binary w) :
    (hostY w s : Rat) = projection (rational w) s := by
  have eq i j : biasedDot (w i j) s.1.1 = contract (w i j) s.1.1 :=
    bias_correct _ _ (hw i j)
  simp only [hostY, eq, cast_contract, projection]
  rfl

private theorem contract_bound {n : Nat} (w : Fin n → Int) (s : Draw n) (m : Nat)
    (hw : ∀ i, (w i).natAbs ≤ m) :
    (contract w s).natAbs ≤ n*m := by
  unfold contract
  induction n with
  | zero => simp [dotFin]
  | succ n ih =>
    rw [dotFin, Nat.succ_mul, Nat.add_comm (n*m)]
    apply Nat.le_trans (Int.natAbs_add_le _ _)
    refine Nat.add_le_add ?_ (ih _ _ (fun i => hw i.succ))
    rcases ternary (s 0) with h|h|h <;> simp [h, hw 0]

theorem host_bound (w : Column a b c) (s : Signs a b c) (hw : Binary w) :
    (hostY w s).natAbs ≤ c*(b*a) := by
  apply contract_bound
  intro i
  apply contract_bound
  intro j
  rw [bias_correct _ _ (hw i j)]
  have h := contract_bound (w i j) s.1.1 1 (by
    intro l; rcases hw i j l with e|e <;> simp [e])
  rwa [Nat.mul_one] at h

/-- No modular correction is needed even at the largest supported address.
The i64 accumulator has room, although an arbitrary full column need not fit i32. -/
theorem centered {q : Nat} (hq : q = P60 ∨ q = Q_B4)
    (size : c*(b*a) ≤ 2^38) (w : Column a b c) (s : Signs a b c) (hw : Binary w) :
    ctrMod q (hostY w s) = hostY w s ∧ (hostY w s).natAbs < 2^63 := by
  have h := host_bound w s hw
  have facts : 2^39 < q ∧ q % 2 = 1 := by rcases hq with rfl|rfl <;> decide
  refine ⟨?_, by omega⟩
  exact ctrMod_eq_of_dvd_sub q _ _ (by omega)
    (ctrMod_two_mul_abs_lt q _ (by omega) facts.2) (by omega) (ctrMod_dvd_sub q _)

theorem readout {q : Nat} (hq : q = P60 ∨ q = Q_B4)
    (size : c*(b*a) ≤ 2^38) (w : Column a b c) (s : Signs a b c) (hw : Binary w)
    (lo hi : Int) :
    encode (hostY w s) = some (lo,hi) ↔
      -512 ≤ lo ∧ lo < 512 ∧ -512 ≤ hi ∧ hi < 512 ∧
        ctrMod q (hostY w s) = lo + 1024*hi := by
  rw [(centered hq size w s hw).1, encode_some]

/-- The generic host path's combined narrowing and digit rejection event. -/
def badY (w : Fin k → Column a b c) (draw : Fin r → Signs a b c) :=
  anyHit fun i => anyHit fun j => (encode (hostY (w i) (draw j))).isNone

private theorem rat_guard (v : Int) :
    (encode v).isNone = decide ((v : Rat) < -524800 ∨ 523776 ≤ (v : Rat)) := by
  apply Bool.eq_iff_iff.mpr
  rw [Option.isNone_iff_eq_none, encode_none, decide_eq_true_eq]
  change _ ↔ (v : Rat) < ((-524800 : Int) : Rat) ∨ ((523776 : Int) : Rat) ≤ (v : Rat)
  rw [Rat.intCast_lt_intCast, Rat.intCast_le_intCast]

theorem badY_eq (w : Fin k → Column a b c) (hw : ∀ i, Binary (w i))
    (draw : Fin r → Signs a b c) :
    badY w draw = failures (fun i => rational (w i)) draw := by
  have eq i j := projection_eq (w i) (draw j) (hw i)
  simp only [badY, rat_guard, eq, failures]

/-- The sum of bits of the whole zero-padded column. -/
def ones (w : Column a b c) : Rat :=
  mass (fun i => mass (fun j => mass (rational w i j)))

theorem weight_eq (w : Column a b c) (hw : Binary w) :
    weight (rational w) = ones w := by
  apply binary_weight
  intro i j l
  rcases hw i j l with h|h <;> simp [rational, h]

theorem host_guard (μ : LinExpect Ω)
    (w : Fin k → Column a b c) (hw : ∀ i, Binary (w i))
    (draw : Ω → Fin r → Signs a b c)
    (marginal : ∀ j f, μ.E (fun x => f (draw x j)) = (tensorLaw a b c).E f)
    (badZ : Ω → Bool) (rows : Nat)
    (hz : μ.E (fun x => ind (badZ x)) ≤ 18 * (rows : Rat) / 2^35) :
    523776^8 * μ.E (fun x => ind (badZ x || badY w (draw x))) ≤
      523776^8 * (18 * (rows : Rat) / 2^35) +
      mass (fun i => (r : Rat) * (105^3 * (ones (w i) / 8)^4)) := by
  have h := combined_guard μ (fun i => rational (w i)) draw marginal badZ rows hz
  have e i := weight_eq (w i) (hw i)
  simpa only [badY_eq w hw, e] using h

/-- Uniform matrix marginal, with all 18 shared challenge columns. -/
def ResponseLaw (μ : LinExpect Ω) (α : Ω → Mat) :=
  ∀ test : Mat → Bool, μ.E (fun x => ind (!(test (α x)))) * ((255^(1024*18) : Nat) : Rat) =
    ((sumOverMat int8ChallengeAlphabet 1024 18 (fun z => if test z then 0 else 1) : Nat) : Rat)

def responseFits (w : Mat) (rows : Nat) (α : Mat) :=
  allRangeBool 18 (fun j => allRangeBool rows fun i =>
    decide ((ip 1024 (w i) (α j)).natAbs < 16384))

private theorem normalize (n d rows : Nat) (p : Rat) (pos : 0 < d)
    (h : n * 2^35 ≤ 18 * rows * d) (e : p * d = n) : p ≤ 18 * (rows : Rat) / 2^35 := by
  have le := Rat.natCast_le_natCast.mpr h
  simp only [Rat.natCast_mul, Rat.natCast_pow, Rat.natCast_ofNat] at le
  apply Rat.le_of_mul_le_mul_right _ (show (0:Rat) < 2^35 by decide)
  rw [Rat.div_mul_cancel (by decide)]
  apply Rat.le_of_mul_le_mul_right _ (Rat.natCast_pos.mpr pos)
  rw [Rat.mul_assoc, Rat.mul_comm _ (d : Rat), ← Rat.mul_assoc, e]
  exact le

theorem response_guard (μ : LinExpect Ω) (α : Ω → Mat) (law : ResponseLaw μ α)
    (w : Mat) (rows : Nat)
    (hw : ∀ i, i < rows → ∀ l, l < 1024 → w i l = 0 ∨ w i l = 1) :
    μ.E (fun x => ind (!(responseFits w rows (α x)))) ≤ 18 * (rows : Rat) / 2^35 := by
  exact normalize _ _ _ _ (Nat.pow_pos (by decide))
    (CompletenessProofs.B4Tail.b4_k1024_response_completeness w rows hw)
    (law (responseFits w rows))

/-- Rust TensorBin1::dimensions, in contraction order (b3, s2, s1). -/
def inner (log : Nat) := 2^(log/3)
def middle (log : Nat) := 2^((log-log/3)/2)
def outer (log : Nat) := 2^(log-log/3-(log-log/3)/2)

theorem tensor_size (log : Nat) :
    outer log * (middle log * inner log) = 2^log := by
  unfold inner middle outer
  rw [← Nat.pow_add, ← Nat.pow_add]
  congr 1
  omega

/-- One table with panels separated by the padded wire stride. The input
matrix has a row per physical panel/wire and a column per fold position.
The virtual tensor includes the unused wire and panel suffixes. -/
def padded (w : Mat) (panels width stride x col : Nat) : Int :=
  if x / stride < panels ∧ x % stride < width then
    w (x / stride * width + x % stride) col
  else 0

theorem padded_read (w : Mat) (panels width stride p l col : Nat)
    (hp : p < panels) (hl : l < width) (hw : width ≤ stride) :
    padded w panels width stride (p * stride + l) col = w (p * width + l) col := by
  have le : l < stride := by omega
  unfold padded
  rw [Nat.mul_comm p stride, Nat.mul_add_div (by omega), Nat.div_eq_of_lt le,
    Nat.mul_add_mod, Nat.mod_eq_of_lt le, Nat.add_zero, ite_eq_left ⟨hp,hl⟩]

def columns (w : Mat) (panels width stride : Nat) : Fin k → Column a b c :=
  fun col i j l => padded w panels width stride ((i.val*b+j.val)*a+l.val) col.val

theorem columns_binary (w : Mat) (panels width stride : Nat)
    (hw : ∀ i, i < panels*width → ∀ l, l < k → w i l = 0 ∨ w i l = 1)
    (col : Fin k) : Binary (columns (a:=a) (b:=b) (c:=c) w panels width stride col) := by
  intro i j l
  unfold columns padded
  split
  next h =>
    apply hw _ _ _ col.isLt
    have t := Nat.mul_le_mul_right width h.1
    rw [Nat.succ_mul] at t
    omega
  next => exact .inl rfl

/-- An address at the last partial panel still indexes a genuine triple
of tensor coordinates. This is the inverse of the LSB-first indexing of
the three factors by j_entry. -/
theorem address {x : Nat} (ha : 0 < a) (hb : 0 < b) (hx : x < c*(b*a)) :
    ∃ i : Fin c, ∃ j : Fin b, ∃ l : Fin a,
      (i.val*b+j.val)*a+l.val = x := by
  have h : x / a / b < c := by
    rw [Nat.div_lt_iff_lt_mul hb, Nat.div_lt_iff_lt_mul ha, Nat.mul_assoc]
    exact hx
  refine ⟨⟨_,h⟩, ⟨x/a % b, Nat.mod_lt _ hb⟩, ⟨x % a, Nat.mod_lt _ ha⟩, ?_⟩
  change (x/a/b*b+x/a%b)*a+x%a = x
  rw [Nat.div_add_mod', Nat.div_add_mod']

/-- On the ideal marginals the actual checked codecs for all 768 Y rows
and all 18 B4 responses have a joint bound on the same matrix. -/
theorem b4_joint (μ : LinExpect Ω) (log panels width stride : Nat)
    (limit : log ≤ 38) (width_ok : width ≤ stride) (fits : panels * stride ≤ 2^log)
    (w : Mat) (hw : ∀ i, i < panels*width → ∀ l, l < 1024 → w i l = 0 ∨ w i l = 1)
    (draw : Ω → Fin 768 → Signs (inner log) (middle log) (outer log))
    (marginal : ∀ j f, μ.E (fun x => f (draw x j)) =
      (tensorLaw (inner log) (middle log) (outer log)).E f)
    (α : Ω → Mat) (law : ResponseLaw μ α) :
    let cols : Fin 1024 → Column (inner log) (middle log) (outer log) :=
      columns w panels width stride
    let rows := panels * width
    (∀ p l, p < panels → l < width →
      ∃ i j t, ∀ col, cols col i j t = w (p*width+l) col.val) ∧
    (∀ col s lo hi, encode (hostY (cols col) s) = some (lo,hi) ↔
        -512 ≤ lo ∧ lo < 512 ∧ -512 ≤ hi ∧ hi < 512 ∧
        ctrMod Q_B4 (hostY (cols col) s) = lo + 1024*hi) ∧
    523776^8 * μ.E (fun x => ind (!(responseFits w rows (α x)) || badY cols (draw x))) ≤
      523776^8 * (18 * (rows : Rat) / 2^35) +
      mass (fun i => 768 * (105^3 * (ones (cols i) / 8)^4)) := by
  intro cols rows
  have binary (i) : Binary (cols i) := columns_binary _ _ _ _ hw i
  refine ⟨?_, ?_, ?_⟩
  · intro p l hp hl
    have h : p*stride+l < outer log * (middle log * inner log) := by
      rw [tensor_size]
      have t := Nat.mul_le_mul_right stride hp
      rw [Nat.succ_mul] at t
      omega
    obtain ⟨i,j,t,e⟩ := address (a:=inner log) (b:=middle log) (Nat.pow_pos (by decide)) (Nat.pow_pos (by decide)) h
    refine ⟨i,j,t,fun col => ?_⟩
    unfold cols columns
    rw [e, padded_read w _ _ _ _ _ _ hp hl width_ok]
  · intro col s lo hi
    apply readout (.inr rfl) _ _ _ (binary col)
    rw [tensor_size]
    exact Nat.pow_le_pow_right (by decide) limit
  · exact host_guard μ cols binary draw marginal (fun x => !(responseFits w rows (α x)))
      rows (response_guard μ α law w rows hw)

/-! ## i32 accumulator in b4_folded::project

Each panel adds nonnegative popcounts to the previously corrected sum,
then subtracts one nonnegative bias. The intermediate maximum can occur
before subtraction. Z uses a ring for each panel-word and challenge.
The checked W0 layer capacity bounds that product across *all* stacks.
-/

theorem counts_range {n : Nat} (w : Fin n → Int) (s : Draw n) :
    0 ≤ (counts w s).1 ∧ (counts w s).1 ≤ n ∧
    0 ≤ (counts w s).2 ∧ (counts w s).2 ≤ n := by
  induction n with
  | zero => simp [counts]
  | succ n ih =>
    have := ih (fun i => w i.succ) (fun i => s i.succ)
    rw [counts]
    dsimp only
    have a := Bool.toNat_le ((decide (w 0 = 1) ^^ decide (bin1Val (s 0) < 0)) &&
      decide (bin1Val (s 0) ≠ 0))
    have b := Bool.toNat_le (decide (bin1Val (s 0) < 0))
    omega

private theorem panel_sum {n : Nat} (w : Nat → Fin n → Int)
    (s : Nat → Draw n) (p : Nat) :
    (sumR p (fun i => biasedDot (w i) (s i))).natAbs ≤ p*n := by
  induction p with
  | zero => simp [sumR]
  | succ p ih =>
    rw [sumR, Nat.succ_mul]
    apply Nat.le_trans (Int.natAbs_add_le _ _)
    refine Nat.add_le_add ih ?_
    have := counts_range (w p) (s p)
    unfold biasedDot
    omega

/-- Physical capacity from b4_folded::shapes, inclusion of the initial Z
level in W0, and pcs::layers::Shape::new(data, true). -/
theorem b4_capacity {panels wr pp wpr w0 : Nat}
    (hp : panels ≤ pp) (hw : wr ≤ wpr)
    (z : pp * (wpr * 18) ≤ w0) (cap : w0 ≤ 4 * 2048 * 65536 / 8) :
    panels * (wr * 64) ≤ 238609280 := by
  have le := Nat.mul_le_mul hp hw
  rw [← Nat.mul_assoc] at z ⊢
  omega

/-- A prefix of the current panel may be empty, or extend through the
last word. The sign vector here includes the public outer signs.
Both additions and the subtraction have signed i32 headroom. -/
theorem b4_accumulator {panels wr pp wpr w0 : Nat}
    (hp : panels ≤ pp) (hw : wr ≤ wpr)
    (z : pp * (wpr * 18) ≤ w0) (cap : w0 ≤ 4 * 2048 * 65536 / 8)
    (w : Nat → Fin (wr*64) → Int) (s : Nat → Draw (wr*64))
    (p : Nat) (live : p < panels)
    (n : Nat) (prefixLen : n ≤ wr*64) (v : Fin n → Int) (signs : Draw n) :
    let prev := sumR p (fun i => biasedDot (w i) (s i))
    let xy := counts v signs
    prev.natAbs < 2^31 ∧ xy.2.natAbs < 2^31 ∧
      (prev + xy.1).natAbs < 2^31 ∧ (prev + xy.1 - xy.2).natAbs < 2^31 := by
  have bound := b4_capacity hp hw z cap
  have h := Nat.mul_le_mul_right (wr*64) live
  rw [Nat.succ_mul] at h
  have prior := panel_sum w s p
  have current := counts_range v signs
  dsimp only
  omega

/-! ## Physical readout

Store both Y planes for every column in one W0. The following construction
sets unrelated rings to zero. It does not construct a commitment.
-/
open Spliff.WholeSystemSecurity.Radix Spliff.FastHidingPcs Spliff.UnifiedProtocol
variable {m : Nat}

private theorem realize (m : Nat) (v : Nat → Nat → Int)
    (hv : ∀ i t, -16384 ≤ v i t ∧ v i t < 16384) :
    ∃ w : Blocks m, (∀ u i t, IsDigit2Int (w u i t)) ∧ SignCheck w ∧ Ranged w ∧
      ∀ i t, i / 1024 < m → logical w i t = v i (t % 64) := by
  let w : Blocks m := fun u i t =>
    layerDigit true (v (1024*u.val+i.val/8) (8*(i.val%8)+t.val/8)) (t.val%8)
  let x (u : Fin m) (i : Fin R_BLK_STEPPED) (j : Fin 8) :=
    v (1024*u.val+i.val/8) (8*(i.val%8)+j.val)
  have plane (u i j p) (hp : p < 8) : planes w u i j p = layerDigit true (x u i j) p := by
    simp only [planes, w, x]
    rw [show (8*j.val + p%8)/8 = j.val by omega, show (8*j.val + p%8)%8 = p by omega]
  have coord (u i j) : narrow w u i j = x u i j := by
    unfold narrow value
    refine Eq.trans ?_ (layer_digits_exact true (x u i j) (hv _ _)).2.2
    apply congrArg (· + (if true then -5462 else 10922 : Int))
    apply sumR_congr
    intro p hp
    rw [plane _ _ _ _ hp]
  refine ⟨w, ?_, ?_, ?_, ?_⟩
  · intro u i t
    exact (layer_digits_exact true _ (hv _ _)).1 _ (by omega)
  · intro u i j
    rw [plane _ _ _ _ (by decide)]
    have h := (layer_digits_exact true (x u i j) (hv _ _)).2.1 rfl
    exact (vanish1Bit_int_nowrap _ (by unfold IsBit1Int at h; unfold P60; omega)).mpr h
  · intro u i j
    rw [coord]
    exact hv _ _
  · intro i t hi
    unfold logical
    rw [dite_eq_left hi, coord]
    dsimp only [x]
    congr 1 <;> omega

private theorem noHit {n : Nat} (f : Fin n → Bool) (h : anyHit f = false) :
    ∀ i, f i = false := by
  induction n with
  | zero => exact fun i => Fin.elim0 i
  | succ n ih =>
    rw [anyHit, Bool.or_eq_false_iff] at h
    exact Fin.cases h.1 (ih _ h.2)

/-- The sixteen rings per column contain twelve live rings and four
zero rings. The high plane starts after all low columns. -/
private def planeAt (d : Fin k → Fin 768 → Int × Int) (high : Bool) (i t : Nat) : Int :=
  if hi : i/16 < k then
    if hr : i%16*64+t < 768 then
      let y := d ⟨i/16, hi⟩ ⟨i%16*64+t,hr⟩
      if high then y.2 else y.1
    else 0
  else 0

private theorem planeAt_read (d : Fin k → Fin 768 → Int × Int) (high : Bool)
    (i : Fin k) (t : Fin 768) :
    planeAt d high (i.val*16+t.val/64) (t.val%64) =
      if high then (d i t).2 else (d i t).1 := by
  unfold planeAt
  have e : (i.val*16+t.val/64)/16 = i.val := by omega
  have f : (i.val*16+t.val/64)%16*64+t.val%64 = t.val := by omega
  rw [dite_eq_left (by omega), dite_eq_left (by omega)]
  have he : (⟨(i.val*16+t.val/64)/16, by omega⟩ : Fin k) = i := Fin.ext e
  have hf : (⟨(i.val*16+t.val/64)%16*64+t.val%64, by omega⟩ : Fin 768) = t := Fin.ext f
  rw [he,hf]

theorem physical_readout {q : Nat} (hq : q = P60 ∨ q = Q_B4)
    (size : c*(b*a) ≤ 2^38) (cols : Fin k → Column a b c) (hw : ∀ i, Binary (cols i))
    (draw : Fin 768 → Signs a b c) (ok : badY cols draw = false)
    (s : Segments k) (covered : s.yBase + 32*k ≤ m*1024) :
    ∃ w : Blocks m, (∀ u i t, IsDigit2Int (w u i t)) ∧ SignCheck w ∧ Ranged w ∧
      ∀ i t, s.projection w i t = ctrMod q (hostY (cols i) (draw t)) := by
  let y i t := hostY (cols i) (draw t)
  let d i t := (encode (y i t)).getD (0,0)
  have success (i t) : encode (y i t) = some (d i t) := by
    have e : (encode (y i t)).isNone = false :=
      noHit _ (noHit _ ok i) t
    unfold d
    cases h : encode (y i t) with
    | none => rw [h] at e; contradiction
    | some d => rfl
  have digits i t := (readout hq size (cols i) (draw t) (hw i) (d i t).1 (d i t).2).mp
    (success i t)
  let v := fun i t =>
    if i < s.yBase then 0 else
    if i < s.yBase + 16*k then planeAt d false (i-s.yBase) t
    else planeAt d true (i-s.yBase-16*k) t
  have range (i t) : -16384 ≤ v i t ∧ v i t < 16384 := by
    have h (high : Bool) (j : Nat) : -16384 ≤ planeAt d high j t ∧ planeAt d high j t < 16384 := by
      unfold planeAt
      split
      next hj =>
        split
        next hr =>
          have := digits ⟨_,hj⟩ ⟨_,hr⟩
          dsimp only
          split <;> omega
        next => decide
      next => decide
    unfold v
    split
    · decide
    · split <;> exact h _ _
  obtain ⟨w,ds,sign,ranged,read⟩ := realize m v range
  refine ⟨w,ds,sign,ranged,?_⟩
  intro i t
  have ht : t.val < 768 := t.isLt
  dsimp only [Segments.projection]
  rw [read _ _ (by omega), read _ _ (by omega)]
  unfold v
  rw [ite_eq_right (by omega), ite_eq_left (by omega), ite_eq_right (by omega),
    ite_eq_right (by omega),
    show s.yBase + i.val*16 + t.val/64 - s.yBase = i.val*16 + t.val/64 by omega,
    show s.yBase + i.val*16 + t.val/64 + 16*k - s.yBase - 16*k =
      i.val*16 + t.val/64 by omega,
    planeAt_read d false i t, planeAt_read d true i t]
  exact (digits i t).2.2.2.2.symm

end Spliff.ProjectionCodec

open PositiveConeGram.AxiomAudit
#assert_std_axioms
  Spliff.ProjectionCodec.encode_none
  Spliff.ProjectionCodec.encode_some
  Spliff.ProjectionCodec.endpoints
  Spliff.ProjectionCodec.bias_correct
  Spliff.ProjectionCodec.projection_eq
  Spliff.ProjectionCodec.centered
  Spliff.ProjectionCodec.readout
  Spliff.ProjectionCodec.badY_eq
  Spliff.ProjectionCodec.host_guard
  Spliff.ProjectionCodec.response_guard
  Spliff.ProjectionCodec.b4_joint
  Spliff.ProjectionCodec.b4_capacity
  Spliff.ProjectionCodec.b4_accumulator
  Spliff.ProjectionCodec.physical_readout
