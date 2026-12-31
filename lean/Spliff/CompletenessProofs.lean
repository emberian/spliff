import Spliff.Builder
import Spliff.Binding
import Spliff.ConfidenceTheorems
import Spliff.FastHidingPcs
import Spliff.SinterVerifier

/-!
# Integer circuits, finite sampling and composition of folds

All vector equalities and differences are scoped to the declared dimensions.
Probabilities are compared by cross multiplication of finite counts.
-/

namespace Spliff.CompletenessProofs

open PositiveConeGram.Gates PositiveConeGram.SchwartzZippel
open PositiveConeGram.Extraction PositiveConeGram.Composition
open PositiveConeGram.TopLevel
open Spliff.Circuits

set_option autoImplicit false

/-! ## Secret four-input lookup -/

def Bit (x : Int) : Prop := x = 0 ∨ x = 1

def lutIndex (b : Fin 4 → Bool) : Fin 16 :=
  ⟨(b 0).toNat + 2 * (b 1).toNat + 4 * (b 2).toNat + 8 * (b 3).toNat, by
    have := Bool.toNat_le (b 0)
    have := Bool.toNat_le (b 1)
    have := Bool.toNat_le (b 2)
    have := Bool.toNat_le (b 3)
    omega⟩

def literal (b : Fin 4 → Bool) (m : Fin 16) (i : Fin 4) : Int :=
  if m.val.testBit i.val then boolToInt (b i) else 1 - boolToInt (b i)

private theorem literal_bit (b : Fin 4 → Bool) (m : Fin 16) (i : Fin 4) :
    Bit (literal b m i) := by
  have := boolToInt_bit (b i)
  unfold literal Bit
  split <;> omega

private theorem literal_eval (b : Fin 4 → Bool) (m : Fin 16) (i : Fin 4) :
    literal b m i = if m.val / 2 ^ i.val % 2 = (b i).toNat then 1 else 0 := by
  unfold literal
  rw [Nat.testBit_eq_decide_div_mod_eq]
  rcases Nat.mod_two_eq_zero_or_one (m.val / 2 ^ i.val) with h | h <;>
    cases he : b i <;> simp [h, boolToInt]

private theorem indicator (b : Fin 4 → Bool) (m : Fin 16) :
    (literal b m 0 * literal b m 1) * (literal b m 2 * literal b m 3) =
      if m = lutIndex b then 1 else 0 := by
  have idx : m = lutIndex b ↔
      (m.val / 1 % 2 = (b 0).toNat ∧ m.val / 2 % 2 = (b 1).toNat) ∧
      (m.val / 4 % 2 = (b 2).toNat ∧ m.val / 8 % 2 = (b 3).toNat) := by
    have := Bool.toNat_le (b 0)
    have := Bool.toNat_le (b 1)
    have := Bool.toNat_le (b 2)
    have := Bool.toNat_le (b 3)
    rw [Fin.ext_iff]
    unfold lutIndex
    dsimp only
    omega
  have product (P Q : Prop) [Decidable P] [Decidable Q] :
      (if P then (1 : Int) else 0) * (if Q then 1 else 0) = if P ∧ Q then 1 else 0 := by
    by_cases h : P <;> simp [h]
  simp only [literal_eval, product, idx]
  rfl

private theorem spike (n j : Nat) (v : Int) :
    finSum (fun m : Fin n => if m.val = j then v else 0) =
      if j < n then v else 0 := by
  induction n with
  | zero => simp [finSum]
  | succ n ih =>
    simp only [finSum, ih]
    split <;> split <;> split <;> omega

def andRow (x y z : Int) : Prop := boolDefect (x + y - 2 * z) = 0

private theorem andRow_iff {x y z : Int} (hx : Bit x) (hy : Bit y) :
    andRow x y z ↔ Bit z ∧ z = x * y := by
  rw [andRow, boolDefect_eq_zero_iff]
  rcases hx with rfl | rfl <;> rcases hy with rfl | rfl <;> unfold Bit <;> omega

structure LutWires where
  p01 : Fin 16 → Int
  p23 : Fin 16 → Int
  e : Fin 16 → Int
  u : Fin 16 → Int
  out : Int

/-- Each product costs one parity row. The output equality uses an even residual. -/
def LutRows (T : Fin 16 → Bool) (b : Fin 4 → Bool) (w : LutWires) : Prop :=
  (∀ m, andRow (literal b m 0) (literal b m 1) (w.p01 m) ∧
        andRow (literal b m 2) (literal b m 3) (w.p23 m) ∧
        andRow (w.p01 m) (w.p23 m) (w.e m) ∧
        andRow (boolToInt (T m)) (w.e m) (w.u m)) ∧
  boolDefect (2 * (w.out - finSum w.u)) = 0

/-- The reverse direction fixes the intermediate wires too. Their ranges alone
would allow arbitrary changes to a carry or an unselected table product. -/
theorem secret_lut4_positive_cone_iff (T : Fin 16 → Bool) (b : Fin 4 → Bool) (w : LutWires) :
    LutRows T b w ↔
      (∀ m, (Bit (w.p01 m) ∧ w.p01 m = literal b m 0 * literal b m 1) ∧
            (Bit (w.p23 m) ∧ w.p23 m = literal b m 2 * literal b m 3) ∧
            (Bit (w.e m) ∧ (w.e m = 1 ↔ m = lutIndex b)) ∧
            (Bit (w.u m) ∧ w.u m = boolToInt (T m) * w.e m)) ∧
      Bit w.out ∧ w.out = ((T (lutIndex b)).toNat : Int) := by
  have rows (m : Fin 16) (h : andRow (literal b m 0) (literal b m 1) (w.p01 m) ∧
      andRow (literal b m 2) (literal b m 3) (w.p23 m) ∧
      andRow (w.p01 m) (w.p23 m) (w.e m) ∧
      andRow (boolToInt (T m)) (w.e m) (w.u m)) := by
    have lo := (andRow_iff (literal_bit b m 0) (literal_bit b m 1)).mp h.1
    have hi := (andRow_iff (literal_bit b m 2) (literal_bit b m 3)).mp h.2.1
    have e := (andRow_iff lo.1 hi.1).mp h.2.2.1
    have val := e.2
    rw [lo.2, hi.2, indicator] at val
    exact And.intro lo (And.intro hi (And.intro
      (And.intro e.1 (show w.e m = 1 ↔ m = lutIndex b by simp [val]))
      ((andRow_iff (boolToInt_bit _) e.1).mp h.2.2.2)))
  have readout (h : ∀ m, (Bit (w.e m) ∧ (w.e m = 1 ↔ m = lutIndex b)) ∧
      (Bit (w.u m) ∧ w.u m = boolToInt (T m) * w.e m)) :
      finSum w.u = ((T (lutIndex b)).toNat : Int) := by
    have single : w.u = fun m => if m.val = (lutIndex b).val then boolToInt (T (lutIndex b)) else 0 := by
      funext m
      obtain ⟨⟨bit, hit⟩, _, hu⟩ := h m
      rw [hu]
      split
      · next eq => rw [Fin.ext eq, (h _).1.2.mpr rfl, Int.mul_one]
      · next ne =>
        have off := mt hit.mp (fun e => ne (congrArg Fin.val e))
        rw [bit.resolve_right off, Int.mul_zero]
    rw [single, spike, ite_eq_left (lutIndex b).isLt]
    cases T (lutIndex b) <;> rfl
  unfold LutRows
  rw [boolDefect_eq_zero_iff]
  constructor
  · rintro ⟨hr, hout⟩
    have valid := fun m => rows m (hr m)
    have val := readout fun m => (valid m).2.2
    refine ⟨valid, ?_, by omega⟩
    unfold Bit
    have := Bool.toNat_le (T (lutIndex b))
    omega
  · rintro ⟨h, _, hout⟩
    refine ⟨fun m => ?_, Or.inl ?_⟩
    · obtain ⟨lo, hi, ⟨bit, hit⟩, hu⟩ := h m
      refine ⟨(andRow_iff (literal_bit ..) (literal_bit ..)).mpr lo,
        (andRow_iff (literal_bit ..) (literal_bit ..)).mpr hi,
        (andRow_iff lo.1 hi.1).mpr ⟨bit, ?_⟩, (andRow_iff (boolToInt_bit _) bit).mpr hu⟩
      rw [lo.2, hi.2, indicator]
      split
      · exact hit.mpr ‹_›
      · exact bit.resolve_right (mt hit.mp ‹_›)
    · rw [readout (fun m => (h m).2.2), hout]
      omega

/-! ## INT8 rejection sampling -/

-- The same two recurrences as the INT8 squeeze in Reduction. Keeping these
-- here avoids loading the full metaprogramming environment for this module.
/-- A truncated row of the weighted Pascal triangle. Only two rows are
resident, and no entry beyond the requested threshold is computed. -/
private def row (base coeff n cap : Nat) : Array Nat :=
  n.fold (fun i _ last => Array.ofFn fun j : Fin (cap+1) =>
    match j.val with
    | 0 => base^(i+1)
    | r+1 => last.getD r 0 + coeff * last.getD (r+1) 0)
    (Array.ofFn fun j : Fin (cap+1) => if j.val = 0 then 1 else 0)

private theorem entry (n i : Nat) (f : Fin (n+1) → Nat) (h : i ≤ n) :
    (Array.ofFn f).getD i 0 = f ⟨i, Nat.lt_succ_of_le h⟩ := by
  rw [Array.getD_eq_getD_getElem?, Array.getElem?_ofFn, dite_eq_left (Nat.lt_succ_of_le h)]
  rfl

private theorem row_start (b c k r : Nat) (h : r ≤ k) :
    (row b c 0 k).getD r 0 = if r = 0 then 1 else 0 := by
  unfold row
  rw [Nat.fold_zero, entry _ _ _ h]

private theorem row_next (b c n k r : Nat) (h : r+1 ≤ k) :
    (row b c (n+1) k).getD (r+1) 0 =
    (row b c n k).getD r 0 + c * (row b c n k).getD (r+1) 0 := by
  unfold row
  rw [Nat.fold_succ, entry _ _ _ h]

private theorem row_first (b c n k : Nat) :
    (row b c n k).getD 0 0 = b^n := by
  cases n with
  | zero => exact row_start b c k _ (Nat.zero_le _)
  | succ n =>
    unfold row
    rw [Nat.fold_succ, entry _ _ _ (Nat.zero_le _)]

private def weighted (b c n r : Nat) := (row b c n r).getD r 0

private theorem truncate_row (b c n k r : Nat) (h : r ≤ k) :
    (row b c n k).getD r 0 = weighted b c n r := by
  induction n generalizing k r with
  | zero => rw [weighted, row_start _ _ _ _ h, row_start _ _ _ _ (Nat.le_refl _)]
  | succ n ih =>
    cases r with
    | zero => rw [weighted, row_first, row_first]
    | succ r =>
      rw [weighted, row_next _ _ _ _ _ h, row_next _ _ _ _ _ (Nat.le_refl _),
        ih _ r (by omega), ih _ (r+1) h, ih (r+1) r (by omega)]
      rfl

private theorem weighted_step (b c n r : Nat) : weighted b c (n+1) (r+1) =
    weighted b c n r + c * weighted b c n (r+1) := by
  unfold weighted
  rw [row_next _ _ _ _ _ (Nat.le_refl _), truncate_row _ _ _ _ r (Nat.le_succ r)]
  rfl

def rejected := weighted 256 255

def binomial := weighted 1 1

theorem reject_zero (n : Nat) : rejected n 0 = 256^n := row_first _ _ _ _
theorem reject_empty (r : Nat) : rejected 0 (r+1) = 0 :=
  (row_start _ _ _ _ (Nat.le_refl (r+1))).trans (ite_eq_right (Nat.succ_ne_zero _))
theorem reject_step (n r : Nat) :
    rejected (n+1) (r+1) = rejected n r + 255 * rejected n (r+1) := weighted_step ..

theorem choose_zero (n : Nat) : binomial n 0 = 1 := (row_first _ _ _ _).trans (Nat.one_pow _)
theorem choose_empty (r : Nat) : binomial 0 (r+1) = 0 :=
  (row_start _ _ _ _ (Nat.le_refl (r+1))).trans (ite_eq_right (Nat.succ_ne_zero _))
theorem choose_step (n r : Nat) :
    binomial (n+1) (r+1) = binomial n r + binomial n (r+1) := by
  unfold binomial
  rw [weighted_step, Nat.one_mul]
/-- A full product enumeration. The alphabet contains each byte once. -/
def byteStreams (n : Nat) : List (List Nat) :=
  Nat.rec (motive := fun _ => List (List Nat)) [[]]
    (fun _ tail => (List.range 256).flatMap fun b => tail.map (b :: ·)) n

private theorem extend_bytes (n : Nat) :
    byteStreams (n+1) = (List.range 256).flatMap fun b => (byteStreams n).map (b :: ·) := rfl

theorem byte_space (n : Nat) :
    (byteStreams n).length = 256^n ∧ ∀ s ∈ byteStreams n, s.length = n := by
  induction n with
  | zero => rw [show byteStreams 0 = [[]] by rfl]; simp
  | succ n ih =>
    rw [extend_bytes]
    constructor
    · simp only [List.length_flatMap, List.length_map, List.map_const', List.sum_replicate_nat,
        List.length_range, ih.1, Nat.pow_succ, Nat.mul_comm]
    · intro s hs
      obtain ⟨b, _, hb⟩ := List.mem_flatMap.mp hs
      obtain ⟨t, ht, rfl⟩ := List.mem_map.mp hb
      exact congrArg Nat.succ (ih.2 t ht)

def accepted (s : List Nat) := s.countP (fun b => decide (b < 255))

private theorem byte_step (tail : List (List Nat)) (n r : Nat) :
    ((List.range 256).flatMap fun b => tail.map (b :: ·)).countP
        (fun s => decide (accepted s + (r+1) ≤ n+1)) =
    tail.countP (fun s => decide (accepted s + r ≤ n)) +
      255 * tail.countP (fun s => decide (accepted s + (r+1) ≤ n)) := by
  let f := fun b => (tail.map (b :: ·)).countP (fun s => decide (accepted s + (r+1) ≤ n+1))
  have yes : (List.range 255).map f = (List.range 255).map
      (fun _ => tail.countP (fun s => decide (accepted s + (r+1) ≤ n))) := by
    apply List.map_congr_left
    intro b hb
    unfold f
    rw [List.countP_map]
    apply List.countP_congr
    intro s _
    change decide (accepted (b :: s) + (r+1) ≤ n+1) = true ↔ decide (accepted s + (r+1) ≤ n) = true
    rw [decide_eq_true_eq, decide_eq_true_eq]
    have inc : accepted (b :: s) = accepted s + 1 := by
      simp [accepted, List.mem_range.mp hb]
    rw [inc]
    omega
  have no : f 255 = tail.countP (fun s => decide (accepted s + r ≤ n)) := by
    unfold f
    rw [List.countP_map]
    apply List.countP_congr
    intro s _
    change decide (accepted (255 :: s) + (r+1) ≤ n+1) = true ↔ decide (accepted s + r ≤ n) = true
    rw [decide_eq_true_eq, decide_eq_true_eq]
    have skip : accepted (255 :: s) = accepted s := by simp [accepted]
    rw [skip]
    omega
  rw [List.countP_flatMap]
  change ((List.range (255+1)).map f).sum = _
  rw [List.range_succ, List.map_append, List.sum_append, yes, List.map_const',
    List.sum_replicate_nat, List.length_range, List.map_singleton, List.sum_singleton, no,
    Nat.add_comm]

/-- Relate the recurrence to the actual number of streams with at most
`n - r` accepted bytes, using an addition to handle `r > n` exactly. -/
theorem count_streams (n r : Nat) :
    (byteStreams n).countP (fun s => decide (accepted s + r ≤ n)) = rejected n r := by
  induction n generalizing r with
  | zero => rw [show byteStreams 0 = [[]] by rfl]; cases r <;> simp [accepted, reject_zero, reject_empty]
  | succ n ih =>
    cases r with
    | zero =>
      rw [reject_zero, ← (byte_space (n+1)).1]
      apply List.countP_eq_length.mpr
      intro s hs
      exact decide_eq_true (Nat.le_trans List.countP_le_length (Nat.le_of_eq ((byte_space _).2 s hs)))
    | succ r =>
      rw [extend_bytes, byte_step, ih, ih, reject_step]

private def falling (n k : Nat) : Nat :=
  Nat.rec (motive := fun _ => Nat) 1 (fun j a => Nat.mul a (Nat.sub n j)) k

private theorem fallRight (n r : Nat) :
    falling n (r+1) = falling n r * (n-r) := rfl

private theorem fallLeft (n r : Nat) :
    falling (n+1) (r+1) = (n+1) * falling n r := by
  induction r with
  | zero => change 1 * (n+1) = (n+1) * 1; rw [Nat.mul_comm]
  | succ r ih => rw [fallRight, ih, Nat.succ_sub_succ_eq_sub, Nat.mul_assoc, ← fallRight]

private theorem factorial_pos (r : Nat) : 0 < falling r r := by
  induction r with
  | zero => exact Nat.one_pos
  | succ r ih => rw [fallLeft]; exact Nat.mul_pos (Nat.succ_pos _) ih

private theorem choose_fact (n r : Nat) : binomial n r * falling r r = falling n r := by
  induction n generalizing r with
  | zero =>
    cases r with
    | zero => rfl
    | succ r => rw [choose_empty, Nat.zero_mul, fallRight, Nat.zero_sub, Nat.mul_zero]
  | succ n ih =>
    cases r with
    | zero => rw [choose_zero]; rfl
    | succ r =>
      rw [choose_step, Nat.add_mul, ih (r+1), fallLeft r, Nat.mul_left_comm, ih,
        fallRight n, fallLeft n, Nat.mul_comm (n+1), Nat.mul_comm (r+1), ← Nat.mul_add]
      by_cases h : r ≤ n
      · rw [show r+1+(n-r) = n+1 by omega]
      · have vanish : ∀ a k, a < k → falling a k = 0 := by
          intro a k
          cases k with
          | zero => omega
          | succ k =>
            intro hlt
            rw [fallRight, Nat.sub_eq_zero_of_le (by omega), Nat.mul_zero]
        rw [vanish n r (by omega), Nat.zero_mul, Nat.zero_mul]

/-- Bound a stream by the union over subsets of rejected positions, without
dividing by the size of the sample space. -/
theorem rejection_tail (n r : Nat) :
    rejected n r * 256^r ≤ binomial n r * 256^n := by
  induction n generalizing r with
  | zero => cases r <;> simp [reject_zero, reject_empty, choose_zero]
  | succ n ih =>
    cases r with
    | zero => simp [reject_zero, choose_zero]
    | succ r =>
      rw [reject_step, choose_step, Nat.add_mul, Nat.add_mul, Nat.pow_succ _ n]
      apply Nat.add_le_add
      · rw [Nat.pow_succ, ← Nat.mul_assoc, ← Nat.mul_assoc]
        exact Nat.mul_le_mul_right _ (ih r)
      · rw [Nat.mul_assoc, Nat.mul_comm 255, ← Nat.mul_assoc]
        exact Nat.mul_le_mul (ih (r+1)) (by decide)

set_option maxRecDepth 4096 in
private theorem byte_budget :
    falling 4768 161 / falling 161 161 * 2^128 < 256^161 := by decide

private theorem apply_tail (n r : Nat) (h : binomial n r * 2^128 < 256^r) :
    rejected n r * 2^128 < 256^n := by
  apply Nat.lt_of_mul_lt_mul_right (a := 256^r)
  rw [Nat.mul_right_comm]
  apply Nat.lt_of_le_of_lt (Nat.mul_le_mul_right _ (rejection_tail n r))
  rw [Nat.mul_right_comm, Nat.mul_comm (256^n)]
  exact Nat.mul_lt_mul_of_pos_right h (Nat.pow_pos (by decide))

/-- Only byte 255 is discarded. Fewer than 4608 accepted bytes requires 161
discards. The second inequality counts entire streams, including overlaps. -/
theorem byte_stream_rejection_exhaustion_lt_two_neg_128 :
    binomial 4768 161 * 2^128 < 256^161 ∧
    rejected 4768 161 * 2^128 < 256^4768 := by
  suffices h : binomial 4768 161 * 2^128 < 256^161 from ⟨h, apply_tail 4768 161 h⟩
  have fast (n r : Nat) : binomial n r = falling n r / falling r r := by
    rw [← choose_fact n r, Nat.mul_div_cancel _ (factorial_pos r)]
  rw [fast]
  exact byte_budget

/-- The probability comparison with the failure event expressed directly as
a shortage of challenge coordinates. -/
theorem byte_stream_exhaustion_count :
    (byteStreams 4768).countP (fun s => decide (accepted s < 4608)) * 2^128 <
      (byteStreams 4768).length := by
  have eq : (byteStreams 4768).countP (fun s => decide (accepted s < 4608)) =
      (byteStreams 4768).countP (fun s => decide (accepted s + 161 ≤ 4768)) := by
    apply List.countP_congr
    intro s _
    simp only [decide_eq_true_eq]
    omega
  rw [eq, count_streams, (byte_space 4768).1]
  exact byte_stream_rejection_exhaustion_lt_two_neg_128.2

/-! ## Separate block images -/

/-- Search in increasing index order. Also used to identify a failed column. -/
def firstIndex (n : Nat) (p : Nat → Bool) := (List.range n).findIdx p

private theorem firstIndex_spec {n : Nat} {p : Nat → Bool}
    (h : ∃ i, i < n ∧ p i = true) :
    let a := firstIndex n p
    a < n ∧ p a = true ∧ ∀ i, i < a → p i = false := by
  obtain ⟨i, hi, hit⟩ := h
  have lt := List.findIdx_lt_length_of_exists (xs := List.range n)
    ⟨i, List.mem_range.mpr hi, hit⟩
  obtain ⟨yes, no⟩ := (List.findIdx_eq lt).mp rfl
  simp only [List.getElem_range] at yes no
  exact ⟨by simpa only [firstIndex, List.length_range] using lt, yes, no⟩

def different (h : Nat) (w v : Mat) (b : Nat) :=
  (List.range h).any fun i => decide (w b i ≠ v b i)

private theorem summand_le (n : Nat) (f : Vec) (hf : ∀ i, 0 ≤ f i) :
    0 ≤ sumR n f ∧ ∀ i, i < n → f i ≤ sumR n f := by
  induction n with
  | zero => exact ⟨Int.le_refl _, fun _ h => False.elim (Nat.not_lt_zero _ h)⟩
  | succ n ih =>
    rw [sumR]
    refine ⟨Int.add_nonneg ih.1 (hf n), fun i hi => ?_⟩
    have := hf n
    rcases Nat.eq_or_lt_of_le (Nat.le_of_lt_succ hi) with rfl | hl
    · have := ih.1; omega
    · have := ih.2 i hl; omega

/-- Binding reduction for *separately* checked images. The radius bounds
differences. The coordinate condition excludes differences divisible by the
modulus and is automatic for binary openings when the modulus is at least two. -/
theorem shared_block_separate_images_exact_msis (key : Key) (B H : Nat)
    (β : Int) (w v : Mat)
    (diff : ∃ b, b < B ∧ ∃ i, i < H ∧ w b i ≠ v b i)
    (images : ∀ b, b < B → ∀ r, r < key.rows → key.apply H (w b) r = key.apply H (v b) r)
    (nowrap : ∀ b, b < B → ∀ i, i < H → (w b i - v b i).natAbs < key.q)
    (bound : (∀ b, b < B → sq H (fun i => w b i - v b i) ≤ β * β) ∨
      sumR B (fun b => sq H (fun i => w b i - v b i)) ≤ β * β) :
    let b := firstIndex B (different H w v)
    let z := fun i => w b i - v b i
    b < B ∧ (∀ a, a < b → ∀ i, i < H → w a i = v a i) ∧
    (∃ i, i < H ∧ z i ≠ 0) ∧ MSISCollisionLe (key.params H) key.A β z := by
  have search : ∃ b, b < B ∧ different H w v b = true := by
    simpa only [different, List.any_eq_true, List.mem_range, decide_eq_true_eq] using diff
  let b := firstIndex B (different H w v)
  obtain ⟨hb, hit, prior⟩ := firstIndex_spec search
  obtain ⟨i, hi, ne⟩ := List.any_eq_true.mp hit
  have lt := List.mem_range.mp hi
  have nz : w b i - v b i ≠ 0 := by
    have hne : w b i ≠ v b i := of_decide_eq_true ne
    omega
  refine ⟨hb, ?_, ⟨i, lt, nz⟩, ⟨i, lt, fun hd => nz
    (Int.eq_zero_of_dvd_of_natAbs_lt_natAbs hd (nowrap b hb i lt))⟩, ?_, ?_⟩
  · intro a ha j hj
    exact Decidable.byContradiction fun neq =>
      List.any_eq_false.mp (prior a ha) j (List.mem_range.mpr hj) (decide_eq_true neq)
  · intro r hr
    rw [ip_difference]
    exact Int.emod_eq_emod_iff_emod_sub_eq_zero.mp
      (images b hb r (by simpa [Key.params, nSis] using hr))
  · exact bound.elim (fun h => h b hb) fun h => Int.le_trans
      ((summand_le B _ (fun a => sq_nonneg H (fun j => w a j - v a j))).2 b hb) h

/-! ## Homogeneous block sums and signed planes -/

def zeroBlock (H : Nat) (w : Vec) : Bool :=
  (List.range H).all fun i => decide (w i = 0)

def sparseDot (B H : Nat) (x w : Mat) : Int :=
  sumR B fun a => if zeroBlock H (w a) then 0 else ip H (x a) (w a)

def sparseGram (B H : Nat) (u v : Mat) : Int :=
  sumR B fun a => if zeroBlock H (u a) || zeroBlock H (v a) then 0 else ip H (u a) (v a)

def blockDot (B H : Nat) (x w : Mat) : Int := sumR B fun a => ip H (x a) (w a)

private theorem sum_zero (n : Nat) (f : Vec) (h : ∀ i, i < n → f i = 0) : sumR n f = 0 := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [sumR, h n (Nat.lt_succ_self _), Int.add_zero]
    exact ih fun i hi => h i (Nat.lt_succ_of_lt hi)

private theorem zero_dot (H : Nat) (x w : Vec) (h : zeroBlock H w = true) :
    ip H x w = 0 ∧ ip H w x = 0 := by
  simp only [zeroBlock, List.all_eq_true, List.mem_range, decide_eq_true_eq] at h
  constructor <;> apply sum_zero <;> intro i hi <;> simp [h i hi]

/-- An unsigned binary plane, with the same convention as the reset gadget. -/
def plane (v : Int) (j : Nat) : Int := ((v.toNat / 2^j % 2 : Nat) : Int)

private theorem reconstruct (v : Int) (k : Nat) :
    sumR k (fun j => ((2^j : Nat) : Int) * plane v j) = ((v.toNat % 2^k : Nat) : Int) := by
  induction k with
  | zero => simp [sumR]
  | succ k ih =>
    rw [sumR, ih, Nat.pow_succ, Nat.mod_mul, Int.natCast_add, Int.natCast_mul]
    rfl

/-- A linear row can be a key row, a projection row or a fold column.
Gram entries permit skipping on either side, even for signed integer inputs. -/
theorem zero_ring_elision_and_moe_gate_invariance (B H q k : Nat) (hk : 1 ≤ k)
    (x sel : Int) (hs : Bit sel) (hx : -bitResetShift k ≤ x ∧ x < bitResetShift k) :
    (∀ A w : Mat, sparseDot B H A w = blockDot B H A w ∧
      sparseDot B H A w % (q : Int) = blockDot B H A w % (q : Int)) ∧
    (∀ u v : Mat, sparseGram B H u v = blockDot B H u v ∧
      sparseGram B H u v % (q : Int) = blockDot B H u v % (q : Int) ∧
      sparseGram B H u v = sparseGram B H v u) ∧
    (let v := sel * (x + bitResetShift k)
     (sel = 0 → (∀ j, j < k → plane v j = 0) ∧
       plane (sel*x + bitResetShift k) (k-1) = 1) ∧
     (sel = 1 → sumR k (fun j => ((2^j : Nat) : Int) * plane v j) - bitResetShift k = x)) := by
  have gram (u v : Mat) : sparseGram B H u v = blockDot B H u v := by
    apply sumR_congr_ext
    intro a _
    split
    · next h =>
      rcases Bool.or_eq_true_iff.mp h with hu | hv
      · exact (zero_dot H (v a) (u a) hu).2.symm
      · exact (zero_dot H (u a) (v a) hv).1.symm
    · rfl
  refine ⟨fun A w => ?_, fun u v => ?_, ?_⟩
  · have eq : sparseDot B H A w = blockDot B H A w := by
      apply sumR_congr_ext
      intro a _
      split
      · exact (zero_dot H (A a) (w a) ‹_›).1.symm
      · rfl
    exact ⟨eq, congrArg (· % (q : Int)) eq⟩
  · refine ⟨gram u v, congrArg (· % (q : Int)) (gram u v), ?_⟩
    rw [gram, gram]
    exact sumR_congr_ext _ _ _ fun _ _ => sumR_congr_ext _ _ _ fun _ _ => Int.mul_comm _ _
  · dsimp only
    rcases hs with rfl | rfl
    · simp only [Int.zero_mul, Int.zero_add, plane, bitResetShift, Int.toNat_natCast,
        Nat.div_self (Nat.pow_pos (by decide : 0 < 2))]
      simp
    · have pow := Nat.two_pow_pred_mul_two hk
      unfold bitResetShift at hx ⊢
      have hv : 0 ≤ x + ((2^(k-1) : Nat) : Int) := by omega
      have lt : (x + ((2^(k-1) : Nat) : Int)).toNat < 2^k := by omega
      simp only [Int.one_mul, reconstruct, Nat.mod_eq_of_lt lt, Int.toNat_of_nonneg hv]
      omega

/-! ## Bitwise dot products and exact 12-bit partial sums -/

def binary (M : Nat) (w : Vec) : Prop := ∀ i, i < M → Bit (w i)

/-- Intersect two bit masks and count the selected positions. -/
def popAnd (M : Nat) (u v : Vec) : Nat :=
  (List.range M).countP fun i => (u i == 1) && (v i == 1)

private theorem popAnd_eq (M : Nat) (u v : Vec) (hu : binary M u) (hv : binary M v) :
    ip M u v = (popAnd M u v : Int) := by
  induction M with
  | zero => rfl
  | succ m ih =>
    have pre := ih (fun i hi => hu i (Nat.lt_succ_of_lt hi))
      (fun i hi => hv i (Nat.lt_succ_of_lt hi))
    unfold ip popAnd at pre ⊢
    rw [sumR, pre, List.range_succ, List.countP_append, Int.natCast_add]
    rcases hu m (Nat.lt_succ_self _) with hx | hx <;>
      rcases hv m (Nat.lt_succ_self _) with hy | hy <;> simp [hx, hy]

def limb12 (a : Int) : Nat → Int
  | 0 => a % 4096
  | 1 => a / 4096 % 4096
  | _ => a / 16777216

def digits12 (a l m h : Int) : Prop :=
  0 ≤ l ∧ l ≤ 4095 ∧ 0 ≤ m ∧ m ≤ 4095 ∧ 0 ≤ h ∧ h ≤ 4095 ∧
    a = l + 4096*m + 16777216*h

private theorem split12 (a : Int) (ha : 0 ≤ a ∧ a < 2^36) :
    digits12 a (limb12 a 0) (limb12 a 1) (limb12 a 2) := by
  unfold digits12
  simp only [limb12]
  omega

private theorem limb_range {a : Int} (ha : 0 ≤ a ∧ a < 2^36) (l : Nat) :
    0 ≤ limb12 a l ∧ limb12 a l ≤ 4095 := by
  obtain ⟨lo, lo', mi, mi', hi, hi', _⟩ := split12 a ha
  match l with
  | 0 => exact ⟨lo, lo'⟩
  | 1 => exact ⟨mi, mi'⟩
  | _ + 2 => exact ⟨hi, hi'⟩

def limbSum (T : Nat) (a d : Vec) (l : Nat) := ip T (fun i => limb12 (a i) l) d

private theorem limb_limit (T : Nat) (a d : Vec) (l : Nat)
    (ha : ∀ i, i < T → 0 ≤ a i ∧ a i < 2^36)
    (hd : ∀ i, i < T → (d i).natAbs ≤ 42) :
    (limbSum T a d l).natAbs ≤ 171990*T := by
  induction T with
  | zero => exact Nat.le_refl 0
  | succ t ih =>
    have pre := ih (fun i hi => ha i (Nat.lt_succ_of_lt hi))
      (fun i hi => hd i (Nat.lt_succ_of_lt hi))
    have h := limb_range (ha t (Nat.lt_succ_self _)) l
    have term : (limb12 (a t) l * d t).natAbs ≤ 4095 * 42 := by
      rw [Int.natAbs_mul]
      exact Nat.mul_le_mul (by omega) (hd t (Nat.lt_succ_self _))
    exact Nat.le_trans (Int.natAbs_add_le _ _) (Nat.add_le_add pre term)

/-- The limb bound holds for every prefix as well as for the final result.
This is an integer representability guarantee for binary32 accumulation. -/
theorem bmma_popc_and_amx_24bit_limb_exactness :
    (∀ M x d w, binary M x → binary M d → binary M w →
      (∀ i, i < M → x i * d i = 0) →
      (∀ i, i < M → (x i - d i).natAbs = (x i + d i).toNat) ∧
      ip M (fun i => x i - d i) w = (popAnd M x w : Int) - (popAnd M d w : Int)) ∧
    (∀ M u v, binary M u → binary M v → ip M u v = (popAnd M u v : Int)) ∧
    (∀ a : Int, 0 ≤ a ∧ a < 2^36 →
      digits12 a (limb12 a 0) (limb12 a 1) (limb12 a 2) ∧
      ∀ l m h, digits12 a l m h → l = limb12 a 0 ∧ m = limb12 a 1 ∧ h = limb12 a 2) ∧
    (11007360 < (2^24 : Nat)) ∧
    (∀ (T : Nat) (a d : Vec), T ≤ 64 →
      (∀ i, i < T → 0 ≤ a i ∧ a i < 2^36) →
      (∀ i, i < T → (d i).natAbs ≤ 42) →
      (∀ n, n ≤ T → ∀ l, l < 3 → (limbSum n a d l).natAbs ≤ 11007360) ∧
      limbSum T a d 0 + 4096 * limbSum T a d 1 + 16777216 * limbSum T a d 2 = ip T a d) := by
  refine ⟨?_, popAnd_eq, fun a ha => ⟨split12 a ha, ?_⟩, by decide, ?_⟩
  · intro M x d w hx hd hw disj
    constructor
    · intro i hi
      have h := disj i hi
      rcases hx i hi with ex | ex <;> rcases hd i hi with ed | ed <;> simp [ex, ed] at *
    · rw [← popAnd_eq M x w hx hw, ← popAnd_eq M d w hd hw]
      simp only [ip, Int.sub_mul, sumR_sub_ext]
  · intro l m h spec
    unfold digits12 at spec
    simp only [limb12]
    omega
  · intro T a d ht ha hd
    constructor
    · intro n hn l _
      exact Nat.le_trans (limb_limit n a d l (fun i hi => ha i (Nat.lt_of_lt_of_le hi hn))
        (fun i hi => hd i (Nat.lt_of_lt_of_le hi hn)))
        (Nat.mul_le_mul_left 171990 (Nat.le_trans hn ht))
    · unfold limbSum ip
      rw [← sumR_mul_left_ext, ← sumR_mul_left_ext, ← sumR_add_ext, ← sumR_add_ext]
      apply sumR_congr_ext
      intro i hi
      simp only [← Int.mul_assoc, ← Int.add_mul]
      exact congrArg (· * d i) (split12 _ (ha i hi)).2.2.2.2.2.2.symm

/-! ## Column accountability at the descriptor boundary -/

private theorem linear (M K : Nat) (u : Vec) (W : Mat) (v : Vec) :
    ip M u (fun i => sumR K (fun a => W a i * v a)) =
      sumR K (fun a => ip M u (W a) * v a) := by
  induction K with
  | zero => exact sum_zero _ _ (fun i _ => Int.mul_zero _)
  | succ k ih =>
    unfold ip at *
    simp only [sumR, Int.mul_add, ← Int.mul_assoc, sumR_add_ext, sumR_mul_right_ext]
    exact congrArg (· + ip M u (W k) * v k) ih

namespace Batch

structure Instance where
  cone : ConeDesc
  input : Nat → Nat → Bool
  output : Nat → Nat → Bool
  projection : Mat
  rows : Nat
  limit : Int

def valid (s : Instance) (W : Mat) (a : Nat) : Prop :=
  binary s.cone.n (W a) ∧ evalCone s.cone (s.input a) (s.output a) (W a) = true ∧
    sq s.rows (fun i => ip s.cone.n (s.projection i) (W a)) ≤ s.limit * s.limit

def blame (s : Instance) (W : Mat) (a : Nat) : Bool :=
  !((List.range s.cone.n).all (fun i => W a i == 0 || W a i == 1) &&
    evalCone s.cone (s.input a) (s.output a) (W a) &&
    decide (sq s.rows (fun i => ip s.cone.n (s.projection i) (W a)) ≤ s.limit * s.limit))

theorem cleared (s : Instance) (W : Mat) (a : Nat) :
    blame s W a = false ↔ valid s W a := by
  simp [blame, valid, binary, Bit, List.all_eq_true, and_assoc]

def virtual (s : Instance) (W : Mat) (a : Nat) : Vec :=
  fun r => s.cone.evalWire (s.input a) (W a) (s.cone.rows.getD r 0)

private theorem virtual_binary (s : Instance) (W : Mat) (a : Nat) (h : valid s W a) :
    binary s.cone.n (virtual s W a) := by
  have he := h.2.1
  simp only [evalCone, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true] at he
  intro i hi
  apply he.1.1.2
  have lt := he.1.1.1.symm ▸ hi
  rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem lt, Option.getD_some]
  exact List.getElem_mem lt

/-- Form a linear combination of just the selected columns. -/
def mix (V : Mat) (S : List Nat) (α : Vec) : Vec :=
  fun i => sumR S.length fun a => V (S.getD a 0) i * α a

/-- The coupled check uses two weight vectors, so it includes all off-diagonal
pairs of fold columns. The right side reads the packed Gram. -/
def coupled (M : Nat) (V : Mat) (S : List Nat) : Prop :=
  ∀ α β : Vec, ip M (mix V S α) (mix V S β) =
    sumR S.length fun a => sumR S.length fun b =>
      α a * ((popAnd M (V (S.getD a 0)) (V (S.getD b 0)) : Int) * β b)

private theorem ip_commute (M : Nat) (u v : Vec) : ip M u v = ip M v u :=
  sumR_congr_ext _ _ _ fun _ _ => Int.mul_comm _ _

private theorem coupled_of_entries (M : Nat) (V : Mat) (S : List Nat)
    (entries : ∀ a ∈ S, ∀ b ∈ S, ip M (V a) (V b) = (popAnd M (V a) (V b) : Int)) :
    coupled M V S := by
  have member (i) (hi : i < S.length) : S.getD i 0 ∈ S := by
    rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hi, Option.getD_some]
    exact List.getElem_mem hi
  intro α β
  rw [ip_commute]
  unfold mix
  rw [linear M S.length _ (fun a => V (S.getD a 0)) α]
  apply sumR_congr_ext
  intro a ha
  rw [ip_commute, linear M S.length _ (fun b => V (S.getD b 0)) β, Int.mul_comm,
    ← sumR_mul_left_ext]
  apply sumR_congr_ext
  intro b hb
  exact congrArg (fun z => α a * (z * β b)) (entries _ (member a ha) _ (member b hb))

/-- Integer diagonal ties and every pairwise packed Gram entry on a set of
columns. Both evaluations use the same authenticated columns. -/
def subGram (M : Nat) (V : Mat) (S : List Nat) : Prop :=
  (∀ a ∈ S, sq M (V a) = sumR M (V a)) ∧
  coupled M V S

def checks (s : Instance) (W : Mat) (S : List Nat) : Prop :=
  subGram s.cone.n W S ∧ subGram s.cone.n (virtual s W) S ∧
    ∀ a ∈ S, sq s.rows (fun i => ip s.cone.n (s.projection i) (W a)) ≤ s.limit * s.limit

private theorem gram_of_bits {M : Nat} {V : Mat} {S : List Nat}
    (h : ∀ a ∈ S, binary M (V a)) : subGram M V S := by
  refine ⟨fun a ha => ?_, coupled_of_entries M V S
    (fun a ha b hb => popAnd_eq M _ _ (h a ha) (h b hb))⟩
  apply sumR_congr_ext
  intro i hi
  rcases h a ha i hi with he | he <;> simp [he]

/-- Arbitrary subsets work, so a diagnostic can also test two halves separately. -/
theorem failed_subset {s : Instance} {W : Mat} {S : List Nat} (h : ¬ checks s W S) :
    ∃ a ∈ S, blame s W a = true := by
  apply Classical.byContradiction
  intro none
  have hv (a) (ha : a ∈ S) : valid s W a :=
    (cleared s W a).mp (Bool.eq_false_iff.mpr (fun hit => none ⟨a, ha, hit⟩))
  exact h ⟨gram_of_bits (fun a ha => (hv a ha).1),
    gram_of_bits (fun a ha => virtual_binary s W a (hv a ha)), fun a ha => (hv a ha).2.2⟩

end Batch

/-- Strict savings require a nonempty column. A failed recomputation selects
the first independently invalid column, with no reliance on an alleged Gram. -/
theorem positive_cone_comm_threshold_and_fault_localization
    (s : Batch.Instance) (W : Mat) (K τ b : Nat) (hm : 0 < s.cone.n) :
    (τ * s.cone.n * b < K * s.cone.n ↔ τ * b < K) ∧
    (∀ a, a < K → Batch.valid s W a → Batch.blame s W a = false) ∧
    (¬ Batch.checks s W (List.range K) →
      let a := firstIndex K (Batch.blame s W)
      a < K ∧ ¬ Batch.valid s W a ∧ ∀ i, i < a → Batch.valid s W i) := by
  refine ⟨?_, fun a _ => (Batch.cleared s W a).mpr, ?_⟩
  · rw [Nat.mul_right_comm τ]
    exact ⟨Nat.lt_of_mul_lt_mul_right, fun h => Nat.mul_lt_mul_of_pos_right h hm⟩
  · intro h
    obtain ⟨a, ha, hit⟩ := Batch.failed_subset h
    obtain ⟨lt, bad, pre⟩ := firstIndex_spec ⟨a, List.mem_range.mp ha, hit⟩
    exact ⟨lt, fun good => Bool.noConfusion (bad.symm.trans ((Batch.cleared ..).mpr good)),
      fun i hi => (Batch.cleared ..).mp (pre i hi)⟩

/-! ## Streaming with a fixed-width carry

An epoch certificate consists of an anchor and one unit shift per input
column. Shift differences provide the columns on which we check the raw
diagonal, the new circuit rows, and the link to the previous response.
Carried planes need only pass raw Booleanity, not the new circuit.
-/

namespace Stream

structure Transcript where
  C : Mat
  α : Mat
  Z : Mat
  fork : Mat

def columns (t : Transcript) : Mat := fun a i => t.fork a i - t.Z 0 i

def expected (p : GramParams) (t : Transcript) : Mat := honestFold p (columns t) t.α

def Valid (p : GramParams) (A L : Mat) (N b : Nat) (prev : Mat) (t : Transcript) : Prop :=
  AlphaBounded p t.α ∧ AcceptV3 p t.Z ∧ AcceptV4 p A t.C t.α t.Z ∧
  (∀ a, a < p.K → ∀ r, r < nSis p →
    ip p.M (A r) (t.fork a) % (p.q : Int) =
      (t.C a r + ip p.M (A r) (t.Z 0)) % (p.q : Int)) ∧
  (∀ a, a < p.K → sq p.M (columns t a) = sumR p.M (columns t a)) ∧
  (∀ a, b * p.tau ≤ a → a < p.K →
    energy p.M (wireExpansionSpec p.M N L) (columns t a) = 0) ∧
  ValidBitDecomposition p.M b p.tau prev (columns t)

def Extracted (p : GramParams) (A L : Mat) (N : Nat) (b : Nat) (t : Transcript) : Prop :=
  (∀ a, a < p.K →
    binary p.M (columns t a) ∧ sq p.M (columns t a) ≤ (p.M : Int) ∧
    (∀ r, r < nSis p → honestCommit p A (columns t) a r = t.C a r % (p.q : Int)) ∧
    (b * p.tau ≤ a → ∀ r, r < N → Bit (ip p.M (L r) (columns t a)))) ∧
  (∀ j, j < p.tau → ∀ i, i < p.M → t.Z j i = expected p t j i)

private theorem diagonal {w : Vec} {M : Nat} (h : sq M w = sumR M w) :
    binary M w ∧ sq M w ≤ (M : Int) := by
  have zero : sumR M (fun i => boolDefect (w i)) = 0 := by
    simp only [boolDefect, Int.mul_sub, Int.mul_one, sumR_sub_ext]
    exact Int.sub_eq_zero.mpr h
  have bits : binary M w := by
    intro i hi
    have le := (summand_le M (fun j => boolDefect (w j))
      (fun j => boolDefect_nonneg _)).2 i hi
    rw [zero] at le
    exact (boolDefect_eq_zero_iff _).mp (Int.le_antisymm le (boolDefect_nonneg _))
  have small : Small M 1 w := by
    intro i hi
    rcases bits i hi with hx | hx <;> simp [hx]
  exact ⟨bits, by simpa using small_sq small⟩

private theorem sum_mod (n : Nat) (q : Int) (f g : Vec)
    (h : ∀ i, i < n → f i % q = g i % q) : sumR n f % q = sumR n g % q := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [sumR, sumR, Int.add_emod, ih (fun i hi => h i (Nat.lt_succ_of_lt hi)),
      h n (Nat.lt_succ_self _), ← Int.add_emod]

def Inconsistent (p : GramParams) (A : Mat) (t : Transcript) : Prop :=
  ∃ j, j < p.tau ∧ MSISCollisionLe p A (2 * bCol p) (fun i => t.Z j i - expected p t j i)

private theorem one_epoch {p : GramParams} {A L prev : Mat} {N b : Nat} {t : Transcript}
    (hα : 0 ≤ p.bAlpha) (hβ : 0 ≤ p.beta0) (size : (p.M : Int) ≤ p.beta0 * p.beta0)
    (nowrap : 2 * bCol p < (p.q : Int)) (h : Valid p A L N b prev t) :
    Extracted p A L N b t ∨ Inconsistent p A t := by
  obtain ⟨weights, short, image, forks, raw, fresh, _⟩ := h
  have hw (a) (ha : a < p.K) := diagonal (raw a ha)
  have opening (a) (ha : a < p.K) (r) (hr : r < nSis p) :
      honestCommit p A (columns t) a r = t.C a r % (p.q : Int) := by
    unfold honestCommit columns
    rw [ip_difference, Int.sub_emod, forks a ha r hr, Int.emod_sub_emod, Int.sub_emod_emod,
      Int.add_sub_cancel]
  by_cases ok : ∀ j, j < p.tau → ∀ i, i < p.M → t.Z j i = expected p t j i
  · exact .inl ⟨fun a ha => ⟨(hw a ha).1, (hw a ha).2, opening a ha,
      fun hnew => (wireExpansion_energy_eq_zero_iff ..).mp (fresh a hnew ha)⟩, ok⟩
  right
  apply Classical.byContradiction
  intro no
  apply ok
  intro j hj i hi
  apply Classical.byContradiction
  intro neq
  apply no
  refine ⟨j, hj, ?_⟩
  have bpos : 0 ≤ bCol p :=
    Int.mul_nonneg (Int.mul_nonneg hα (Int.natCast_nonneg _)) hβ
  have norm : sq p.M (expected p t j) ≤ bCol p * bCol p := by
    have eq : expected p t j = fun i => sumR p.K (fun a => t.α a j * columns t a i) := by
      funext k
      exact sumR_congr_ext _ _ _ fun a _ => Int.mul_comm _ _
    rw [eq]
    exact minkowski_combine_le p.M p.bAlpha p.beta0 hα hβ p.K (fun a => t.α a j)
      (columns t) (fun a ha => weights a ha j hj) (fun a ha => Int.le_trans (hw a ha).2 size)
  have diff : sq p.M (fun k => t.Z j k - expected p t j k) ≤ 2*bCol p * (2*bCol p) := by
    rw [Int.two_mul]
    exact minkowski_le _ _ _ bpos bpos (t.Z j) (fun k => -expected p t j k) (short j hj)
      (by rw [sq_neg]; exact norm)
  refine ⟨⟨i, hi, ?_⟩, ?_, diff⟩
  · intro dvd
    have lim := abs_le_of_sq_le _ _ (by omega : 0 ≤ 2*bCol p)
      (Int.le_trans (coord_sq_le_sq _ _ i hi) diff)
    exact neq (Int.eq_of_sub_eq_zero
      (Int.eq_zero_of_dvd_of_natAbs_lt_natAbs dvd (by simpa only [Int.natAbs_natCast] using
        (show (t.Z j i - expected p t j i).natAbs < p.q by omega))))
  · intro r hr
    rw [ip_difference, ← Int.emod_eq_emod_iff_emod_sub_eq_zero, image r hr j hj]
    unfold expected honestFold
    rw [linear p.M p.K (A r) (columns t) (fun a => t.α a j)]
    apply sum_mod
    intro a ha
    have ap := opening a ha r hr
    unfold honestCommit at ap
    rw [Int.mul_emod, ← ap, ← Int.mul_emod]

/-- The verifier retains just the previous response of shape τ × M. -/
def carry (f : Transcript → Mat) (ts : Nat → Transcript) : Nat → Mat
  | 0 => fun _ _ => 0
  | e + 1 => f (ts e)

end Stream

open Spliff.CompletenessProofs.Stream

/-- Every carried plane and every new column has squared norm at most M at
every epoch. The link in the conclusion uses the recomputed previous fold.
The alternative gives both indices and the exact difference at that epoch. -/
theorem streaming_epoch_norm_reset_soundness (p : GramParams) (A L : Mat) (N b E : Nat)
    (ts : Nat → Stream.Transcript) (hα : 0 ≤ p.bAlpha) (hβ : 0 ≤ p.beta0)
    (size : (p.M : Int) ≤ p.beta0 * p.beta0) (nowrap : 2 * bCol p < (p.q : Int))
    (width : 0 < b ∧ 0 < p.tau ∧ b * p.tau < p.K)
    (valid : ∀ e, e < E → Stream.Valid p A L N b (carry Transcript.Z ts e) (ts e)) :
    (∀ e, e < E → Extracted p A L N b (ts e) ∧
      ValidBitDecomposition p.M b p.tau (carry (expected p) ts e) (columns (ts e)) ∧
      ∀ a, a < b*p.tau → sq p.M (columns (ts e) a) ≤ (p.M : Int)) ∨
    (∃ e, e < E ∧ ∃ j, j < p.tau ∧ MSISCollisionLe p A (2 * bCol p)
      (fun i => (ts e).Z j i - honestFold p (columns (ts e)) (ts e).α j i)) := by
  induction E with
  | zero => exact .inl (fun e h => False.elim (Nat.not_lt_zero e h))
  | succ E ih =>
    rcases ih (fun e he => valid e (Nat.lt_succ_of_lt he)) with past | ⟨e, he, bad⟩
    · have now := valid E (Nat.lt_succ_self _)
      rcases one_epoch hα hβ size nowrap now with good | bad
      · refine .inl (fun e he => ?_)
        rcases Nat.eq_or_lt_of_le (Nat.le_of_lt_succ he) with rfl | lt
        · refine ⟨good, ?_, fun a ha => (good.1 a (Nat.lt_trans ha width.2.2)).2.1⟩
          intro j hj i hi
          have link := now.2.2.2.2.2.2 j hj i hi
          refine Eq.trans (congrArg (· + bitResetShift b) ?_) link
          cases e with
          | zero => rfl
          | succ k => exact ((past k (Nat.lt_succ_self k)).1.2 j hj i hi).symm
        · exact past e lt
      · exact .inr ⟨E, Nat.lt_succ_self _, bad⟩
    · exact .inr ⟨e, Nat.lt_succ_of_lt he, bad⟩

/-! ## Bounded adaptive classical oracle queries

An address consists of a round tag and a finite prefix identifier. Every
prefix names its earlier prefixes and the answers it claims for them.
The verifier checks those links against the same table the prover used.
Local validity may depend on the full prefix and the next challenge.

Each decision tree models one fixing of prover coins. There is no assumption
that different queries, or even their round tags, are chosen in advance.
-/

namespace ROM

variable {r : Nat} {D : Fin r → Nat}

abbrev Address (D : Fin r → Nat) := (i : Fin r) × Fin (D i)
abbrev Table (D : Fin r → Nat) := Address D → Nat
abbrev Path (D : Fin r → Nat) := (i : Fin r) → Fin (D i)

def addresses (D : Fin r → Nat) : List (Address D) :=
  (List.finRange r).flatMap fun i => (List.finRange (D i)).map fun j => ⟨i, j⟩

private theorem listed (a : Address D) : a ∈ addresses D := by
  obtain ⟨i, j⟩ := a
  exact List.mem_flatMap.mpr ⟨i, List.mem_finRange i, List.mem_map.mpr
    ⟨j, List.mem_finRange j, rfl⟩⟩

def write (t : Table D) (a : Address D) (c : Nat) : Table D :=
  fun x => if x = a then c else t x

/-- Enumerate the Cartesian product of challenge alphabets, one factor per
address. A table is total, with zero in cells still to be enumerated. -/
def tables (C : Fin r → Nat) (xs : List (Address D)) : List (Table D) :=
  xs.reverse.foldl (fun tail a => tail.flatMap fun t =>
    (List.range (C a.1)).map (write t a)) [fun _ => 0]

private theorem tables_cons (C : Fin r → Nat) (a : Address D) (xs : List (Address D)) :
    tables C (a :: xs) =
      (tables C xs).flatMap fun t => (List.range (C a.1)).map (write t a) := by
  simp [tables, List.foldl_append]

def total {α : Type} (xs : List α) (f : α → Nat) : Nat := (xs.map f).sum

section
variable {α β : Type}

private theorem add (xs : List α) (f g : α → Nat) :
    total xs (fun x => f x + g x) = total xs f + total xs g := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    simp only [total, List.map_cons, List.sum_cons] at ih ⊢
    rw [ih]; omega

private theorem fixed (xs : List α) (k : Nat) :
    total xs (fun _ => k) = xs.length * k := by
  simp [total, List.map_const', List.sum_replicate_nat]

private theorem count (xs : List α) (p : α → Bool) (k : Nat) :
    total xs (fun x => if p x then k else 0) = xs.countP p * k := by
  induction xs with
  | nil => simp [total]
  | cons x xs ih =>
    simp only [total, List.map_cons, List.sum_cons, List.countP_cons] at ih ⊢
    rw [ih, Nat.add_mul]
    cases p x <;> simp [Nat.add_comm]

private theorem mono (xs : List α) (f g : α → Nat) (h : ∀ x ∈ xs, f x ≤ g x) :
    total xs f ≤ total xs g := by
  induction xs with
  | nil => exact Nat.le_refl _
  | cons x xs ih =>
    exact Nat.add_le_add (h x (.head _)) (ih fun y hy => h y (.tail _ hy))

private theorem swap (xs : List α) (ys : List β) (f : α → β → Nat) :
    total xs (fun x => total ys (f x)) = total ys (fun y => total xs (fun x => f x y)) := by
  induction xs with
  | nil => simp [total, List.map_const', List.sum_replicate_nat]
  | cons x xs ih =>
    change total ys (f x) + total xs (fun z => total ys (f z)) =
      total ys (fun y => f x y + total xs (fun z => f z y))
    rw [add, ih]

private theorem product (xs : List α) (ys : α → List β) {γ : Type} (pair : (x : α) → β → γ)
    (f : γ → Nat) :
    total (xs.flatMap fun x => (ys x).map (pair x)) f =
    total xs (fun x => total (ys x) (fun y => f (pair x y))) := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    simp only [total, List.flatMap_cons, List.map_append, List.sum_append, List.map_cons,
      List.sum_cons, List.map_map, Function.comp_def] at ih ⊢
    rw [ih]

end

private theorem byRound (f : Address D → Nat) :
    total (addresses D) f = total (List.finRange r) (fun i =>
      total (List.finRange (D i)) (fun j => f ⟨i,j⟩)) := by
  unfold addresses
  induction List.finRange r with
  | nil => rfl
  | cons i is ih =>
    simp only [total, List.flatMap_cons, List.map_append, List.sum_append, List.map_cons,
      List.sum_cons, List.map_map, Function.comp_def] at ih ⊢
    rw [ih]

/-- The exact sample space cardinality, also for unequal round alphabets. -/
theorem table_size (C : Fin r → Nat) (xs : List (Address D)) :
    (tables C xs).length = (xs.map (fun a => C a.1)).prod := by
  induction xs with
  | nil => rfl
  | cons a xs ih =>
    simp only [tables_cons, List.length_flatMap, List.length_map, List.length_range,
      List.map_cons, List.prod_cons]
    rw [show ((tables C xs).map (fun _ => C a.1)).sum = _ from fixed _ _, ih, Nat.mul_comm]

private theorem distinct (D : Fin r → Nat) : (addresses D).Nodup := by
  apply List.pairwise_flatMap.mpr
  constructor
  · intro i _
    apply List.pairwise_map.mpr
    refine List.Pairwise.imp ?_ (List.nodup_finRange (D i))
    intro x y h eq
    exact h (eq_of_heq (Sigma.mk.inj eq).2)
  · refine List.Pairwise.imp ?_ (List.nodup_finRange r)
    intro i j ne x hx y hy
    obtain ⟨a, _, rfl⟩ := List.mem_map.mp hx
    obtain ⟨b, _, rfl⟩ := List.mem_map.mp hy
    exact fun eq => ne (Sigma.mk.inj eq).1

theorem table_support (C : Fin r → Nat) (xs : List (Address D)) (nd : xs.Nodup) (t : Table D) :
    t ∈ tables C xs ↔ (∀ a ∈ xs, t a < C a.1) ∧ ∀ a, a ∉ xs → t a = 0 := by
  induction xs generalizing t with
  | nil =>
    simp only [tables, List.reverse_nil, List.foldl_nil, List.mem_singleton, List.not_mem_nil, false_implies, implies_true,
      not_false_eq_true, true_implies, true_and]
    exact ⟨fun h => h ▸ fun _ => rfl, fun h => funext h⟩
  | cons q xs ih =>
    obtain ⟨fresh, tail⟩ := List.nodup_cons.mp nd
    rw [tables_cons, List.mem_flatMap]
    constructor
    · rintro ⟨u, hu, h⟩
      obtain ⟨c, hc, rfl⟩ := List.mem_map.mp h
      obtain ⟨inside, outside⟩ := (ih tail u).mp hu
      constructor
      · intro a ha
        rcases List.mem_cons.mp ha with rfl | hmem
        · simpa [write] using List.mem_range.mp hc
        · have ne : a ≠ q := fun e => fresh (e ▸ hmem)
          simpa [write, ne] using inside a hmem
      · intro a ha
        simp only [List.mem_cons, not_or] at ha
        simpa [write, ha.1] using outside a ha.2
    · rintro ⟨inside, outside⟩
      refine ⟨write t q 0, (ih tail _).mpr ⟨?_, ?_⟩, List.mem_map.mpr
        ⟨t q, List.mem_range.mpr (inside q (.head _)), ?_⟩⟩
      · intro a ha
        have ne : a ≠ q := fun e => fresh (e ▸ ha)
        simpa [write, ne] using inside a (.tail _ ha)
      · intro a ha
        by_cases h : a = q
        · simp [write, h]
        · simpa [write, h] using outside a (by simp [h, ha])
      · funext a
        by_cases h : a = q <;> simp [write, h]

theorem table_nodup (C : Fin r → Nat) (xs : List (Address D)) (nd : xs.Nodup) :
    (tables C xs).Nodup := by
  induction xs with
  | nil => simp [tables]
  | cons q xs ih =>
    obtain ⟨fresh, tail⟩ := List.nodup_cons.mp nd
    rw [tables_cons]
    apply List.pairwise_flatMap.mpr
    constructor
    · intro t _
      apply List.pairwise_map.mpr
      refine List.Pairwise.imp ?_ List.nodup_range
      intro c d ne eq
      exact ne (by simpa [write] using congrFun eq q)
    · refine List.Pairwise.imp_of_mem ?_ (ih tail)
      intro t u ht hu ne x hx y hy
      obtain ⟨c, _, rfl⟩ := List.mem_map.mp hx
      obtain ⟨d, _, rfl⟩ := List.mem_map.mp hy
      intro eq
      apply ne
      funext a
      by_cases h : a = q
      · subst a
        rw [((table_support C xs tail t).mp ht).2 q fresh,
          ((table_support C xs tail u).mp hu).2 q fresh]
      · simpa [write, h] using congrFun eq a

inductive Prover (D : Fin r → Nat) where
  | submit (path : Path D)
  | ask (a : Address D) (resume : Nat → Prover D)

private def walk (t : Table D) : List (Address D) → Prover D → List (Address D) × Path D
  | log, .submit path => (log.reverse, path)
  | log, .ask a resume => walk t (a :: log) (resume (t a))

def run (t : Table D) (p : Prover D) := walk t [] p

private theorem run_ask (t : Table D) (a : Address D) (k : Nat → Prover D) :
    run t (.ask a k) = (a :: (run t (k (t a))).1, (run t (k (t a))).2) := by
  have prepend (p : Prover D) (xs : List (Address D)) :
      walk t (xs ++ [a]) p = (a :: (walk t xs p).1, (walk t xs p).2) := by
    induction p generalizing xs with
    | submit path => simp [walk]
    | ask q f ih => exact ih (t q) (q :: xs)
  exact prepend (k (t a)) []

def chosen (p : Prover D) (t : Table D) (i : Fin r) : Address D := ⟨i, (run t p).2 i⟩

def queried (p : Prover D) (t : Table D) (a : Address D) : Bool :=
  decide (a ∈ (run t p).1)

def used (p : Prover D) (t : Table D) (a : Address D) : Bool :=
  let trace := run t p
  decide (a ∈ trace.1) || decide (trace.2 a.1 = a.2)

/-- Changing one response cannot affect whether this cell is *ever*
evaluated. After the first read, the rest of the trace can change freely. -/
theorem stable (p : Prover D) (t : Table D) (a : Address D) (c : Nat) :
    used p (write t a c) a = used p t a := by
  induction p with
  | submit path => rfl
  | ask q k ih =>
    by_cases h : a = q
    · subst q
      simp [used, run_ask]
    · simp only [used, run_ask, List.mem_cons, h, false_or] at ih ⊢
      simp only [show write t a c q = t q by simp [write, Ne.symm h]]
      exact ih (t q)

structure Protocol (D : Fin r → Nat) where
  C : Fin r → Nat
  parent : Address D → Path D
  answer : Address D → Fin r → Nat
  step : Address D → Nat → Bool

def prior (g : Protocol D) (a : Address D) : Bool :=
  (List.finRange r).all fun i =>
    if i.val < a.1.val then g.step ⟨i, g.parent a i⟩ (g.answer a i) else true

def bad (g : Protocol D) (a : Address D) (c : Nat) : Bool := prior g a && !g.step a c

def linked (g : Protocol D) (p : Prover D) (t : Table D) : Prop :=
  ∀ i j : Fin r, j.val < i.val →
    g.parent (chosen p t i) j = (run t p).2 j ∧ g.answer (chosen p t i) j = t (chosen p t j)

def hit (g : Protocol D) (p : Prover D) (t : Table D) : Bool :=
  (addresses D).any fun a => used p t a && bad g a (t a)

def invariant (g : Protocol D) (p : Prover D) (t : Table D) : Prop :=
  ∀ i, g.step (chosen p t i) (t (chosen p t i)) = true

private theorem path_valid (g : Protocol D) (p : Prover D) (t : Table D)
    (links : linked g p t) (clean : hit g p t ≠ true) : invariant g p t := by
  have aux (n : Nat) (i : Fin r) (hi : i.val = n) :
      g.step (chosen p t i) (t (chosen p t i)) = true := by
    induction n using Nat.strongRecOn generalizing i with
    | ind n ih =>
      have pre : prior g (chosen p t i) = true := by
        apply List.all_eq_true.mpr
        intro j _
        split
        · next h =>
          have lt : j.val < i.val := h
          obtain ⟨hp, ha⟩ := links i j lt
          rw [hp, ha]
          exact ih j.val (hi ▸ lt) j rfl
        · rfl
      apply Decidable.byContradiction
      intro fail
      apply clean
      apply List.any_eq_true.mpr
      refine ⟨chosen p t i, listed _, Bool.and_eq_true_iff.mpr ⟨?_, ?_⟩⟩
      · simp [used, chosen]
      · simp [bad, pre, Bool.eq_false_iff.mpr fail]
  exact fun i => aux i.val i rfl

/-- Count the fiber at a fixed address. The use predicate may inspect every
other cell. The only required independence is proved by `stable` for a prover. -/
private theorem fiber (C : Fin r → Nat) (a : Address D) (failure : Nat → Bool)
    (den fee : Nat) (localBound : (List.range (C a.1)).countP failure * den ≤ C a.1 * fee)
    (xs : List (Address D)) (ha : a ∈ xs)
    (useAt : Table D → Bool) (st : ∀ t c, useAt (write t a c) = useAt t) :
    total (tables C xs) (fun t => if useAt t && failure (t a) then den else 0) ≤
    total (tables C xs) (fun t => if useAt t then fee else 0) := by
  induction xs generalizing useAt with
  | nil => cases ha
  | cons q xs ih =>
    rw [tables_cons, product, product]
    by_cases h : a = q
    · subst q
      apply mono
      intro t _
      simp only [st, show ∀ x, write t a x a = x from fun _ => by simp [write]]
      cases useAt t with
      | false => simp
      | true =>
        simp only [Bool.true_and, ↓reduceIte, count, fixed, List.length_range]
        exact localBound
    · rw [swap, swap (tables C xs)]
      apply mono
      intro x _
      have commute (t : Table D) (c : Nat) :
          write (write t a c) q x = write (write t q x) a c := by
        funext j
        by_cases hj : j = a
        · subst j; simp [write, h]
        · simp [write, hj]
      simp only [show ∀ t : Table D, write t q x a = t a from fun _ => by simp [write, h]]
      exact ih (List.mem_cons.mp ha |>.resolve_left h) (fun t => useAt (write t q x))
        (fun t c => by rw [commute, st])

private theorem singleton_fee {n : Nat} (xs : List (Fin n)) (nd : xs.Nodup)
    (j : Fin n) (k : Nat) : total xs (fun x => if j = x then k else 0) ≤ k := by
  induction xs with
  | nil => exact Nat.zero_le _
  | cons x xs ih =>
    have hx := List.nodup_cons.mp nd
    change (if j = x then k else 0) + total xs _ ≤ k
    by_cases h : j = x
    · subst x
      have off : total xs (fun x => if j = x then k else 0) = total xs (fun _ => 0) := by
        apply congrArg List.sum
        exact List.map_congr_left fun y hy => ite_eq_right (show j ≠ y from fun he => hx.1 (he.symm ▸ hy))
      rw [off, fixed, Nat.mul_zero, Nat.add_zero, ite_eq_left rfl]
      exact Nat.le_refl _
    · rw [ite_eq_right h, Nat.zero_add]
      exact ih hx.2

/-- Distinct prover reads plus at most the verifier's one evaluation.
The two sets may overlap. -/
private theorem charge (p : Prover D) (t : Table D) (i : Fin r) (k Q : Nat)
    (budget : (List.finRange (D i)).countP (fun j => queried p t ⟨i,j⟩) ≤ Q) :
    total (List.finRange (D i)) (fun j => if used p t ⟨i,j⟩ then k else 0) ≤ (Q+1)*k := by
  let js := List.finRange (D i)
  calc
    _ ≤ total js (fun j => (if queried p t ⟨i,j⟩ then k else 0) +
          (if (run t p).2 i = j then k else 0)) := by
        apply mono
        intro j _
        change (if queried p t ⟨i,j⟩ || decide ((run t p).2 i = j) then k else 0) ≤ _
        simp only [Bool.or_eq_true, decide_eq_true_eq]
        by_cases hq : queried p t ⟨i,j⟩ = true
        · simp [hq]
        · simp [hq]
    _ ≤ _ := by
        rw [add, count, Nat.succ_mul]
        exact Nat.add_le_add (Nat.mul_le_mul_right _ budget)
          (singleton_fee _ (List.nodup_finRange _) _ _)

private theorem union (g : Protocol D) (p : Prover D) (t : Table D) (den : Nat) :
    (if hit g p t then den else 0) ≤ total (addresses D)
      (fun a => if used p t a && bad g a (t a) then den else 0) := by
  rw [count]
  by_cases h : hit g p t = true
  · rw [ite_eq_left h]
    have pos : 0 < (addresses D).countP (fun a => used p t a && bad g a (t a)) := by
      apply Nat.pos_of_ne_zero
      intro zero
      obtain ⟨a, ha, hh⟩ := List.any_eq_true.mp h
      exact List.countP_eq_zero.mp zero a ha hh
    exact Nat.le_mul_of_pos_left _ pos
  · rw [ite_eq_right h]
    exact Nat.zero_le _

def cost (Q eps : Fin r → Nat) :=
  total (List.finRange r) fun i => (Q i + 1) * eps i

/-- Bind the challenge alphabet of each query to its round tag. -/
def space (g : Protocol D) := tables g.C (addresses D)

/-- Each in-range oracle table occurs exactly once. -/
theorem uniform_space (g : Protocol D) :
    (space g).Nodup ∧ ∀ t, t ∈ space g ↔ ∀ a, t a < g.C a.1 := by
  refine ⟨table_nodup _ _ (distinct D), fun t => ?_⟩
  unfold space
  rw [table_support _ _ (distinct D)]
  exact ⟨fun h a => h.1 a (listed _), fun h => ⟨fun a _ => h a,
    fun a ha => False.elim (ha (listed a))⟩⟩

private theorem aggregate (g : Protocol D) (p : Prover D) (Q eps : Fin r → Nat) (den : Nat)
    (budget : ∀ t ∈ space g, ∀ i, (List.finRange (D i)).countP
      (fun j => queried p t ⟨i,j⟩) ≤ Q i)
    (small : ∀ a, prior g a = true →
      (List.range (g.C a.1)).countP (fun c => !g.step a c) * den ≤ g.C a.1 * eps a.1) :
    (space g).countP (hit g p) * den ≤ (space g).length * cost Q eps := by
  let loss := fun (t : Table D) (a : Address D) =>
    if used p t a && bad g a (t a) then den else 0
  let price := fun (t : Table D) (a : Address D) => if used p t a then eps a.1 else 0
  rw [← count, ← fixed]
  calc
    _ ≤ total (space g) (fun t => total (addresses D) (loss t)) :=
      mono _ _ _ (fun t _ => union g p t den)
    _ ≤ total (space g) (fun t => total (addresses D) (price t)) := by
      rw [swap, swap (space g)]
      apply mono
      intro a ha
      have lim : (List.range (g.C a.1)).countP (bad g a) * den ≤ g.C a.1 * eps a.1 := by
        unfold bad
        cases eq : prior g a with
        | true => simpa only [Bool.true_and] using small a eq
        | false => simp [List.countP_eq_zero.mpr]
      exact fiber g.C a (bad g a) den (eps a.1) lim _ ha (fun t => used p t a)
        (fun t c => stable p t a c)
    _ ≤ _ := by
      apply mono
      intro t ht
      rw [byRound]
      exact mono _ _ _ fun i _ => charge p t i (eps i) (Q i) (budget t ht i)

end ROM

open ROM

/-- A finite classical ROM invariant theorem. On every transcript passing
the prefix links, every round satisfies its invariant or a bad evaluation
occurred. Its probability is at most `Σᵢ (Qᵢ + 1) εᵢ`, with εᵢ represented by
`eps i / den`. This counts all bad evaluations, even on rejected transcripts.
An application must supply its own local invariant and challenge counts. -/
theorem fiat_shamir_bounded_rom_knowledge_soundness {r : Nat} {D : Fin r → Nat}
    (g : Protocol D) (p : Prover D) (Q eps : Fin r → Nat) (den : Nat)
    (positive : ∀ i, 0 < g.C i) (scale : 0 < den)
    (budget : ∀ t ∈ space g, ∀ i, (List.finRange (D i)).countP
      (fun j => queried p t ⟨i,j⟩) ≤ Q i)
    (small : ∀ a, prior g a = true →
      (List.range (g.C a.1)).countP (fun c => !g.step a c) * den ≤ g.C a.1 * eps a.1) :
    (∀ t, linked g p t → invariant g p t ∨ hit g p t = true) ∧
    0 < (space g).length * den ∧
    (space g).countP (hit g p) * den ≤ (space g).length * cost Q eps := by
  refine ⟨?_, Nat.mul_pos ?_ scale, aggregate g p Q eps den budget small⟩
  · intro t links
    by_cases h : hit g p t = true
    · exact .inr h
    · exact .inl (path_valid g p t links h)
  · unfold space
    rw [table_size]
    induction addresses D with
    | nil => exact Nat.one_pos
    | cons a xs ih => exact Nat.mul_pos (positive a.1) ih

/-! ## Terminal retries -/

private theorem count_cover {Ω : Type} (xs : List Ω) {bad a b : Ω → Bool}
    (cover : ∀ x ∈ xs, bad x = true → a x = true ∨ b x = true) :
    xs.countP bad ≤ xs.countP a + xs.countP b := by
  induction xs with
  | nil => exact Nat.le_refl _
  | cons x xs ih =>
    have tail := ih fun y h => cover y (.tail _ h)
    have head := cover x (.head _)
    simp only [List.countP_cons]
    split <;> split <;> split <;> first | omega | grind

private theorem count_union {Ω : Type} (coins : List Ω) (bad : Nat → Ω → Bool) (n den : Nat)
    (single : ∀ i, i < n → coins.countP (bad i) * den ≤ coins.length) :
    coins.countP (fun ω => (List.range n).any fun i => bad i ω) * den ≤ n * coins.length := by
  induction n with
  | zero => simp
  | succ n ih =>
    have h := count_cover coins (bad := fun ω => (List.range (n+1)).any fun i => bad i ω)
      (a := fun ω => (List.range n).any fun i => bad i ω) (b := bad n)
      (fun _ _ hit => by simpa [List.range_succ] using hit)
    apply Nat.le_trans (Nat.mul_le_mul_right _ h)
    rw [Nat.add_mul, Nat.succ_mul]
    exact Nat.add_le_add (ih (fun i hi => single i (Nat.lt_succ_of_lt hi))) (single n (Nat.lt_succ_self _))

namespace Terminal

open V03 ConfidenceTheorems

/-- `terminal::respond` for ordinary receipts, `co_spliff::direct::opening`
for the opt-in three-party receipt. Tag four shares tag three's parameters. -/
def attempts (r : Receipt) : Nat :=
  if r.tag = 5 then 256 else if r.tag = 1 then 128 else 8

/-- Pin every route to the executable verifier's parameters, including the
folded Rice override. Only the dedicated direct route uses the three-party cap. -/
theorem profile_alignment (r : Receipt) (rounds : Nat) :
    let p := receiptSpec r
    ReceiptBudget r ∧
    SinterVerifier.Splf60V2.profileRank r.tag = p.rank ∧
    SinterVerifier.Splf60V2.profileSecretRings r.tag = p.lSec ∧
    SinterVerifier.Splf60V2.receiptRiceK r.tag r.columns = p.riceK ∧
    SinterVerifier.Splf60V2.profileMaxOp r.tag = p.cOp ∧
    SinterVerifier.Splf60V2.bankWidth r.tag rounds = bankWidth r rounds ∧
    attempts r = (match r with
      | .direct .compact _ | .foldedPm60 .compact _ | .foldedB4 .compact => 128
      | .coSpliff => 256
      | _ => 8) := by
  refine ⟨receipt_budget r, ?_⟩
  cases r with
  | coSpliff => exact ⟨rfl, rfl, rfl, rfl, by cases rounds <;> rfl, rfl⟩
  | direct p _ | foldedPm60 p _ | foldedB4 p =>
    cases p <;> exact ⟨rfl, rfl, rfl, rfl, by cases rounds <;> rfl, rfl⟩

/-- `commit_reserved` leaves room for all data bits and the reserved link
pads. This proves the secret-norm test in `Kernel::new` at the direct
Rice width. It imposes no Whiteout admission test on the co-SPLIFF path. -/
theorem direct_admission (p : Ordinary) (bank pads bits : Nat)
    (small : bits ≤ 2^20) :
    let k := (ordinarySpec p).riceK
    let a := if p = .compact then 109 else 4
    let b := if p = .compact then 25 else 1
    let cap := b*b * 2^(2*k) / (a*a)
    bank + pads ≤ cap - 2^20 →
      (bank + pads + bits) * (a*a) ≤ 2^(2*k) * (b*b) := by
  intro k a b cap reserved
  have room : 2^20 ≤ cap := by
    unfold cap k a b
    cases p <;> decide
  have fit : bank + pads + bits ≤ cap := by omega
  apply Nat.le_trans (Nat.mul_le_mul_right _ fit)
  rw [Nat.mul_comm (2^(2*k))]
  exact Nat.div_mul_le_self _ _

/-- Exact 64-step ideal Whiteout kernel abort fractions, using the fixed
normalizers in `Kernel::with`. Other retries and sampler error are separate. -/
theorem whiteout_kernel_abort :
    let compact := (1099739136083 * 1099511639543)^64
    let other := ((2^20 + 5) * (2^61 + 1))^64
    (compact - (2^80)^64) * 64 < compact ∧
    (other - (2^81)^64) * 3200 < other := by decide +kernel

/-- A draw summarizes one attempted opening. The first flag includes
the profile-specific transition, encoding and hint checks. The operator
predicate takes the verifier's bound. Energy includes the recovered hint. -/
structure Attempt where
  ready : Bool
  operatorOK : Nat → Bool
  liftMax : Nat
  responseMax : Nat
  responseSq : Nat
  hintSq : Nat

def passes (r : Receipt) (width : Nat) (a : Attempt) : Bool :=
  let p := receiptSpec r
  a.ready && a.operatorOK p.cOp && a.liftMax ≤ p.cInf &&
    a.responseMax ≤ 12 * 2^p.riceK &&
    a.responseSq + a.hintSq ≤ 2 * (width + p.rank) * 64 * 2^(2*p.riceK)

variable {Ω : Type}

/-- Entire finite executions that still need a response after n trials.
Multiplicities in the list represent probability mass. -/
def pending (r : Receipt) (width : Nat) (draw : Ω → Nat → Attempt) (n : Nat) (ω : Ω) : Bool :=
  (List.range n).all (fun i => !(passes r width (draw ω i)))

/-- For each receipt route, rejection after the retry loop costs at most
`(num/den)^attempts`, plus the measured probability of other errors.
The rate is conditional on the preceding failures, so draws need not
be independent. Fatal setup, entropy and serialization errors must be
charged to `other`. No bound on the fixed-point sampler is assumed silently. -/
theorem honest_failure_bound (r : Receipt) (width : Nat) (coins : List Ω)
    (draw : Ω → Nat → Attempt) (other accepted : Ω → Bool)
    (num den : Nat) (positive : 0 < den)
    (rate : ∀ i, i < attempts r →
      coins.countP (pending r width draw (i+1)) * den ≤
      coins.countP (pending r width draw i) * num)
    (complete : ∀ ω ∈ coins, other ω = false → ∀ i, i < attempts r →
      passes r width (draw ω i) = true → accepted ω = true) :
    0 < den^attempts r ∧
    coins.countP (fun ω => !accepted ω) * den^attempts r ≤
      coins.countP other * den^attempts r + coins.length * num^attempts r := by
  refine ⟨Nat.pow_pos positive, ?_⟩
  have retries (n : Nat) (hn : n ≤ attempts r) :
      coins.countP (pending r width draw n) * den^n ≤ coins.length * num^n := by
    induction n with
    | zero => simpa using (List.countP_le_length (l := coins) (p := pending r width draw 0))
    | succ n ih =>
      rw [Nat.pow_succ' (m := den), ← Nat.mul_assoc]
      apply Nat.le_trans (Nat.mul_le_mul_right _ (rate n hn))
      rw [Nat.mul_right_comm, Nat.pow_succ, ← Nat.mul_assoc]
      exact Nat.mul_le_mul_right _ (ih (Nat.le_of_succ_le hn))
  have cover (ω : Ω) (hω : ω ∈ coins) (ha : accepted ω = false) :
      other ω = true ∨ pending r width draw (attempts r) ω = true := by
    cases e : other ω with
    | true => exact .inl rfl
    | false =>
      right
      apply List.all_eq_true.mpr
      intro i hi
      have h := complete ω hω e i (List.mem_range.mp hi)
      simp [ha] at h
      simp [h]
  have union : coins.countP (fun ω => !accepted ω) ≤
      coins.countP other + coins.countP (pending r width draw (attempts r)) := by
    apply count_cover
    intro ω hω reject
    exact cover ω hω (by simpa using reject)
  have scaled := Nat.mul_le_mul_right (den^attempts r) union
  rw [Nat.add_mul] at scaled
  exact Nat.le_trans scaled (Nat.add_le_add (Nat.le_refl _) (retries _ (Nat.le_refl _)))

end Terminal

/-! ## Honest B4 bridge -/

open SingleRingZeroBridge (P60)

/-- The two independent worst-case residuals of `b4_folded::residual_bounds`.
These use the full digit box, including noncanonical reconstructed images. -/
theorem b4_p60_residual_margin :
    let bounds := UnifiedProtocol.b4ResidualBounds 1048576
    bounds.1 + 557947224386944824 = P60 / 2 ∧
    bounds.2 + 557434801955503928 = P60 / 2 ∧
    (2013265921 : Nat) % 32768 = 1 ∧ (2130706433 : Nat) % 32768 = 1 := by decide +kernel

/-- For an honest image (at most 1024 canonical residues times signed
challenges), the original B4 congruence suffices for the prover's
divisibility test. All six emitted digits fit and the two checks hold
over the integers. The high carry and quotient digits are unshifted. -/
theorem b4_honest_aux_complete (lo hi image p : Int)
    (hp : p = 2013265921 ∨ p = 2130706433)
    (hl : lo.natAbs ≤ 1048576 * 32767 * 16384)
    (hh : hi.natAbs ≤ 1048576 * 65024 * 16384)
    (hc : image.natAbs ≤ 1024 * 127 * 2130706432)
    (valid : (lo + 32768*hi) % p = image % p) :
    let q₀ := (lo - image + 16384) % 32768 - 16384
    let t := (lo - image - q₀) / 32768
    let q := hi + t - (p / 32768) * q₀
    let q₁ := q / p
    let d := (q₁ + 256) % 512 - 256
    let e := (q₁ - d) / 512
    let a := (t + 2048) % 4096 - 2048
    let u := (t - a) / 4096
    let b := (u + 2048) % 4096 - 2048
    let c := (u - b) / 4096
    q % p = 0 ∧ (∀ z ∈ [q₀,d,e,a,b,c], Int.natAbs z ≤ 16384) ∧
    lo - image - q₀ = 32768 * (a + 4096*(b + 4096*c)) ∧
    hi + t - (p / 32768) * q₀ = p * (d + 512*e) := by
  intro q₀ t q q₁ d e a u b c
  obtain ⟨k, eq⟩ := Int.dvd_of_emod_eq_zero (Int.emod_eq_emod_iff_emod_sub_eq_zero.mp valid)
  have low : lo - image - q₀ = 32768 * t := by unfold t q₀; omega
  have div : q % p = 0 := by
    have shift : 32768 * q = p * (k - q₀) := by
      unfold q
      rcases hp with rfl | rfl <;> omega
    have mult : q = p * (q - (p / 32768) * (k - q₀)) := by
      rcases hp with rfl | rfl <;> omega
    exact Int.emod_eq_zero_of_dvd ⟨_, mult⟩
  have high := Int.mul_ediv_cancel' (Int.dvd_of_emod_eq_zero div)
  have td : t = a + 4096*(b + 4096*c) := by unfold c b u a; omega
  have qd : q₁ = d + 512*e := by unfold e d; omega
  refine ⟨div, ?_, by rw [← td, low], by rw [← qd]; exact high.symm⟩
  have tBound : t.natAbs ≤ 26000000000 := by unfold t q₀; omega
  have qBound : q₁.natAbs ≤ 600000 := by
    unfold q₁ q
    rcases hp with rfl | rfl <;> unfold q₀ <;> omega
  intro z hz
  simp only [List.mem_cons, List.not_mem_nil, or_false] at hz
  rcases hz with rfl | rfl | rfl | rfl | rfl | rfl <;> omega

/-! ## Single-digit B4 completeness

The exponential bound is applied to the exact signed-byte law. A sum of
uniform centered boxes preserves comparisons of centered interval sums.
This lets the score just below the digit limit pay for part of the tail.
-/
namespace B4Tail

open PositiveConeGram.GameExtractor
set_option maxRecDepth 4096
set_option maxHeartbeats 1200000

-- Sum a payoff over an integer interval. A centered box of radius r
-- contains 2r+1 points, with both endpoints included.
private def band : Nat → (Int → Nat) → Int → Nat
  | 0, _, _ => 0
  | n+1, f, z => band n f z + f (z+n)

private def box (r : Nat) (f : Int → Nat) (z : Int) := band (2*r+1) f (z-r)

private theorem bandHead (m : Nat) (f : Int → Nat) (z : Int) :
    band (m+1) f z = f z + band m f (z+1) := by
  induction m with
  | zero => simp [band]
  | succ m ih =>
    rw [band, ih, band.eq_2 f (z+1) m, show z + (↑(m+1 : Nat) : Int) = z+1+m by omega, Nat.add_assoc]

private theorem bandSplit (m n : Nat) (f : Int → Nat) (z : Int) :
    band (m+n) f z = band m f z + band n f (z+m) := by
  induction n with
  | zero => simp [band]
  | succ n ih => rw [← Nat.add_assoc, band, band.eq_2 f (z+m) n, ih, Int.natCast_add, Int.add_assoc,
      Nat.add_assoc]

private theorem bandAdd (n : Nat) (f g : Int → Nat) (z : Int) :
    band n (fun x => f x + g x) z = band n f z + band n g z := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [band, ih]; omega

private theorem bandMul (n : Nat) (f : Int → Nat) (z : Int) (c : Nat) :
    band n (fun x => f x * c) z = band n f z * c := by
  induction n with
  | zero => simp [band]
  | succ n ih => simp only [band, ih, Nat.add_mul]

private theorem bandShift (n : Nat) (f : Int → Nat) (z c : Int) :
    band n (fun x => f (x+c)) z = band n f (z+c) := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [band, ih, Int.add_right_comm z (n : Int) c]

-- Peel a row and the opposite column from a rectangle, grouping by
-- the sum of the two indices. Peeling twice restores odd side lengths.
private theorem peel (m n : Nat) (f : Int → Nat) (z : Int) :
    band (m+1) (band (n+1) f) z = band (m+n+1) f z + band m (band n f) (z+1) := by
  rw [bandHead, show (band (n+1) f) = (fun x => band n f x + f (x+n)) from rfl,
    bandAdd, bandShift, show m+n+1 = n+1+m by omega, bandSplit]
  rw [show z + 1 + n = z + (↑(n+1 : Nat) : Int) by omega, band.eq_2 f z n]
  dsimp only
  omega

private theorem boxCompare {f g : Int → Nat} (h : ∀ r, box r f 0 ≤ box r g 0)
    (m n : Nat) : box m (box n f) 0 ≤ box m (box n g) 0 := by
  have recEq (a b : Nat) (u : Int → Nat) :
      box (a+1) (box (b+1) u) 0 =
      box (a+b+2) u 0 + (box (a+b+1) u 0 + box a (box b u) 0) := by
    unfold box
    simp only [Int.sub_eq_add_neg, bandShift]
    rw [show 2*(a+1)+1 = 2*a+1+1+1 by omega, show 2*(b+1)+1 = 2*b+1+1+1 by omega,
      peel, peel]
    congr 2 <;> try congr 1
    all_goals omega
  have empty (u : Int → Nat) : box 0 u = u := by funext x; simp [box, band]
  induction m generalizing n with
  | zero => simpa [box, band] using h n
  | succ m ih =>
    cases n with
    | zero => simpa only [empty] using h (m+1)
    | succ n =>
      rw [recEq, recEq]
      exact Nat.add_le_add (h _) (Nat.add_le_add (h _) (ih n))

private def total (w : Vec) (n : Nat) (f : Int → Nat) (z : Int) :=
  sumOverVec int8ChallengeAlphabet n (fun α => f (z + ip n w α))

private theorem bandList (f : Int → Nat) (z : Int) (n : Nat) :
    listSumNat ((List.range n).map fun (i : Nat) => f (z+i)) = band n f z := by
  have eq (xs : List Nat) : listSumNat xs = xs.sum := by induction xs <;> simp_all [listSumNat]
  rw [eq]
  induction n with
  | zero => rfl
  | succ n ih => simp only [List.range_succ, List.map_append, List.sum_append, ih,
      List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, Nat.add_zero, band]

private theorem totalStep (w : Vec) (n : Nat) (f : Int → Nat) (z : Int) :
    total w (n+1) f z = if w n = 0 then total w n f z * 255
      else band 255 (fun a => total w n f (z + w n * a)) (-127) := by
  have ipStep (v : Vec) (x : Int) :
      ip (n+1) w (updateAt v n x) = ip n w v + w n * x := by
    unfold ip
    rw [sumR, show updateAt v n x n = x by simp [updateAt]]
    congr 1
    exact sumR_congr_ext _ _ _ fun i hi => by simp [updateAt, Nat.ne_of_lt hi]
  have aux (x : Int) : sumOverVec int8ChallengeAlphabet n
      (fun v => f (z + ip (n+1) w (updateAt v n x))) = total w n f (z + w n * x) := by
    simp only [total, ipStep, ← Int.add_assoc, Int.add_right_comm z _ (w n * x)]
  unfold total at *
  rw [sumOverVec]
  simp only [aux]
  split
  · rename_i hz
    simp only [hz, Int.zero_mul, Int.add_zero]
    rw [listSumNat_const, int8ChallengeAlphabet_length, Nat.mul_comm]
  · conv => lhs; arg 1; arg 2; unfold int8ChallengeAlphabet symmBoxList
    rw [List.map_map]
    simpa only [Function.comp_def, Int.sub_eq_add_neg, Int.add_comm _ (-(↑(127 : Nat) : Int))] using!
      bandList (fun a => sumOverVec int8ChallengeAlphabet n (fun α => f (z + w n * a + ip n w α)))
        (-127) 255


private theorem stepOne (w : Vec) (n : Nat) (h : w n = 1) (f : Int → Nat) :
    total w (n+1) f = box 127 (total w n f) := by
  funext z
  rw [totalStep, h, ite_eq_right (by decide : ¬ (1 : Int) = 0)]
  simp only [Int.one_mul, Int.add_comm z, bandShift, box]
  congr 1
  omega

private theorem totalCompare (w : Vec) (n : Nat) (hw : ∀ i, i < n → w i = 0 ∨ w i = 1)
    {f g : Int → Nat} (h : ∀ r, box r f 0 ≤ box r g 0) (r : Nat) :
    box r (total w n f) 0 ≤ box r (total w n g) 0 := by
  induction n generalizing r with
  | zero =>
    have eq (u : Int → Nat) : total w 0 u = u := by funext z; simp [total, sumOverVec, ip, sumR]
    rw [eq, eq]; exact h r
  | succ n ih =>
    have step := ih (fun i hi => hw i (by omega))
    rcases hw n (by omega) with e|e
    · have eq (u : Int → Nat) : total w (n+1) u = fun z => total w n u z * 255 := by
        funext z; rw [totalStep, ite_eq_left e]
      rw [eq, eq, box, box, bandMul, bandMul]
      exact Nat.mul_le_mul_right _ (step r)
    · rw [stepOne w n e, stepOne w n e]
      exact boxCompare step _ _

private theorem reflect (r : Nat) (f : Int → Nat) :
    box r (fun z => f (-z)) 0 = box r f 0 := by
  have rev (n : Nat) (z : Int) :
      band n (fun x => f (-x)) z = band n f (-z-n+1) := by
    induction n with
    | zero => rfl
    | succ n ih =>
      rw [band, ih, bandHead, show -z - (↑(n+1 : Nat) : Int) + 1 = -(z+n) by omega,
          show -(z+n)+1 = -z-n+1 by omega, Nat.add_comm]
  unfold box
  rw [rev]
  congr 1
  omega

-- The ordinary two-sided exponential Markov bound loses close to a factor
-- of two here. Compare cumulative mass on centered intervals instead.
-- The tilted score has ratio 339/338, with denominators cleared.
private def score (m : Nat) (x : Int) :=
  339^((m : Int) + x).toNat * 338^((m : Int) - x).toNat

private theorem scoreStep (m i : Nat) (hi : i < m) :
    338 * score m (↑(i+1 : Nat)) = 339 * score m i := by
  unfold score
  rw [show ((m : Int) + (↑(i+1 : Nat))).toNat = ((m : Int) + i).toNat+1 by omega,
    show ((m : Int) - i).toNat = ((m : Int) - (↑(i+1 : Nat))).toNat+1 by omega,
    Nat.pow_succ, Nat.pow_succ]
  ac_rfl

private theorem scoreMono (m i j : Nat) (h : i ≤ j) : score m i ≤ score m j := by
  induction h with
  | refl => exact Nat.le_refl _
  | @step j _ ih =>
    apply Nat.le_trans ih
    by_cases hj : j < m
    · apply Nat.le_of_mul_le_mul_left (c := 338) _ (by decide)
      rw [scoreStep m j hj]
      exact Nat.mul_le_mul_right _ (by decide)
    · simp only [score, show ((m : Int) - (↑(j+1 : Nat))).toNat = 0 by omega,
        show ((m : Int) - j).toNat = 0 by omega, Nat.pow_zero, Nat.mul_one]
      exact Nat.pow_le_pow_right (by decide) (by omega)

private theorem geom (m n : Nat) (hn : n ≤ m) :
    band n (score m) 0 + 338 * score m 0 = 338 * score m n := by
  induction n with
  | zero => simp [band]
  | succ n ih =>
    rw [band, Int.zero_add, scoreStep m n hn]
    have := ih (by omega)
    omega

private def upper (z : Int) : Nat := if 16384 ≤ z then 1 else 0

private theorem upperCount (n : Nat) (z : Int) (hz : z ≤ 16384) :
    band n upper z = (z + n - 16384).toNat := by
  induction n with
  | zero => simp only [band]; omega
  | succ n ih => rw [band, ih, upper]; split <;> omega

set_option exponentiation.threshold 20000 in
private theorem headroom (m : Nat) (hm : 16684 ≤ m) :
    301 * score m 16684 ≤ band 16684 (score m) 0 := by
  have h : 338 * score m 0 ≤ 37 * score m 16684 := by
    have small : 338 * 338^16684 ≤ 37 * 339^16684 := by decide +kernel
    have mul := Nat.mul_le_mul_right (339^m * 338^(m-16684)) small
    unfold score
    rw [show ((m : Int)+0).toNat = m by omega, show ((m : Int)-0).toNat = m by omega,
        show ((m : Int)+16684).toNat = m+16684 by omega,
        show ((m : Int)-16684).toNat = m-16684 by omega,
        Nat.pow_add, show 338^m = 338^16684 * 338^(m-16684) by
          rw [← Nat.pow_add, Nat.add_sub_of_le hm]]
    have algebra (a b c d : Nat) (le : 338 * a * (c*d) ≤ 37 * b * (c*d)) :
        338 * (c * (a*d)) ≤ 37 * (c*b*d) := by
      exact Nat.le_trans (Nat.le_of_eq (by ac_rfl)) (Nat.le_trans le (Nat.le_of_eq (by ac_rfl)))
    exact algebra _ _ _ _ mul
  have g := geom m 16684 hm
  change band 16684 (score m) 0 + 338 * score m 0 = 338 * score m 16684 at g
  omega

private theorem bandLe (n : Nat) (z : Int) {f g : Int → Nat}
    (h : ∀ x, z ≤ x → x < z+n → f x ≤ g x) : band n f z ≤ band n g z := by
  induction n with
  | zero => exact Nat.le_refl _
  | succ n ih =>
    rw [band, band]
    exact Nat.add_le_add (ih (fun x a b => h x a (by omega))) (h _ (by omega) (by omega))

private theorem bandConst (n c : Nat) (z : Int) : band n (fun _ => c) z = n*c := by
  induction n with
  | zero => simp [band]
  | succ n ih => rw [band, ih, Nat.succ_mul]

-- Below 16684, extending the sum to 16684 costs at most the last
-- score per added point. Beyond it, every new point pays at least that
-- score. It therefore suffices to check the one geometric sum above.
private theorem tiltedPrefix (m n : Nat) (hm : 16684 ≤ m) :
    (n-16384) * score m 16684 ≤ band n (score m) 0 := by
  let c := score m 16684
  have reserve : 300 * c ≤ band 16684 (score m) 0 :=
    Nat.le_trans (Nat.mul_le_mul_right _ (by decide)) (headroom m hm)
  by_cases hn : 16684 ≤ n
  · have tail : (n-16684)*c ≤ band (n-16684) (score m) 16684 := by
      rw [← bandConst _ _ 16684]
      apply bandLe
      intro x hx _
      have h := scoreMono m 16684 x.toNat (by omega)
      rw [Int.toNat_of_nonneg (by omega : 0 ≤ x)] at h
      exact h
    conv => rhs; rw [← Nat.add_sub_of_le hn, bandSplit]
    rw [show n-16384 = 300 + (n-16684) by omega, Nat.add_mul]
    exact Nat.add_le_add reserve tail
  by_cases lo : n ≤ 16384
  · rw [Nat.sub_eq_zero_of_le lo, Nat.zero_mul]; exact Nat.zero_le _
  have tail : band (16684-n) (score m) (0+n) ≤ (16684-n)*c := by
    rw [← bandConst _ _ (0+n)]
    apply bandLe
    intro x hx hi
    have h := scoreMono m x.toNat 16684 (by omega)
    rw [Int.toNat_of_nonneg (by omega : 0 ≤ x)] at h
    exact h
  have sum := bandSplit n (16684-n) (score m) 0
  rw [Nat.add_sub_of_le (by omega)] at sum
  rw [show 300 = (n-16384)+(16684-n) by omega, Nat.add_mul, sum] at reserve
  exact Nat.le_of_add_le_add_right (Nat.le_trans reserve (Nat.add_le_add (Nat.le_refl _) tail))

private def bad (x : Int) : Nat := if 16384 ≤ x.natAbs then 1 else 0

private theorem tiltedBox (m : Nat) (hm : 16684 ≤ m) (r : Nat) :
    box r (fun z => bad z * score m 16684) 0 ≤
      box r (fun z => score m z + score m (-z)) 0 := by
  have rhs : box r upper 0 * score m 16684 ≤ box r (score m) 0 := by
    unfold box
    rw [upperCount _ _ (by omega), show 2*r+1 = r+(r+1) by omega, bandSplit,
      show (0 : Int) - r + r = 0 by omega,
      show ((0 : Int) - r + (↑(r+(r+1) : Nat)) - 16384).toNat = r+1-16384 by omega]
    exact Nat.le_trans (tiltedPrefix m (r+1) hm) (Nat.le_add_left ..)
  have eq : bad = fun x => upper x + upper (-x) := by
    funext x; unfold bad upper; split <;> split <;> split <;> omega
  have add (u v : Int → Nat) : box r (fun x => u x + v x) 0 = box r u 0 + box r v 0 :=
    bandAdd _ _ _ _
  have mul (u : Int → Nat) (c : Nat) : box r (fun x => u x * c) 0 = box r u 0 * c :=
    bandMul _ _ _ _
  rw [mul, eq, add, add, reflect, reflect, Nat.add_mul]
  exact Nat.add_le_add rhs rhs

private theorem shift (m : Nat) (x y : Int) (hx : x.natAbs ≤ m) (hy : y.natAbs ≤ 127) :
    score (m+127) (x+y) = score m x * score 127 y := by
  unfold score
  rw [show ((↑(m+127 : Nat) : Int)+ (x+y)).toNat =
        ((m : Int)+x).toNat + (127+y).toNat by omega,
      show ((↑(m+127 : Nat) : Int)- (x+y)).toNat =
        ((m : Int)-x).toNat + (127-y).toNat by omega, Nat.pow_add, Nat.pow_add]
  ac_rfl

private def step := box 127 (score 127) 0

private theorem moment (w : Vec) (n : Nat) (hw : ∀ i, i < n → w i = 0 ∨ w i = 1)
    (m : Nat) (z : Int) (hz : z.natAbs ≤ m) :
    total w n (score (m+127*n)) z ≤ score m z * step^n := by
  induction n generalizing m z with
  | zero => simp [total, ip, sumR, sumOverVec]
  | succ n ih =>
    rw [show m + 127*(n+1) = m+127+127*n by omega, Nat.pow_succ', ← Nat.mul_assoc]
    have sub (x : Int) (hx : x.natAbs ≤ m+127) :=
      ih (fun i hi => hw i (by omega)) (m+127) x hx
    rcases hw n (by omega) with e|e
    · rw [totalStep, ite_eq_left e]
      apply Nat.le_trans (Nat.mul_le_mul_right 255 (sub z (by omega)))
      rw [Nat.mul_right_comm]
      apply Nat.mul_le_mul_right
      rw [show score (m+127) z = score m z * score 127 0 by
        simpa using shift m z 0 hz (by decide), Nat.mul_assoc]
      exact Nat.mul_le_mul_left _ (by decide +kernel : score 127 0 * 255 ≤ step)
    rw [totalStep, ite_eq_right (by omega : w n ≠ 0)]
    have bd : band 255 (fun a => total w n (score (m+127+127*n)) (z + w n * a)) (-127) ≤
        band 255 (fun a => score 127 a * (score m z * step^n)) (-127) := by
      apply bandLe
      intro a ha hb
      rw [e, Int.one_mul]
      apply Nat.le_trans (sub (z+a) (by omega))
      rw [shift m z a hz (by omega), Nat.mul_comm (score m z), Nat.mul_assoc]
      exact Nat.le_refl _
    rw [bandMul] at bd
    exact Nat.le_trans bd (Nat.le_of_eq (by
      change step * (score m z * step^n) = _
      ac_rfl))

private theorem compareAtZero (w : Vec) (n : Nat) (hw : ∀ i, i < n → w i = 0 ∨ w i = 1)
    {f g : Int → Nat} (h : ∀ r, box r f 0 ≤ box r g 0) :
    total w n f 0 ≤ total w n g 0 := by
  have empty (u : Int → Nat) : box 0 u 0 = u 0 := by simp [box, band]
  simpa only [empty] using totalCompare w n hw h 0

private theorem tail (w : Vec) (n : Nat) (hw : ∀ i, i < n → w i = 0 ∨ w i = 1)
    (hm : 16684 ≤ 127*n)
    (rate : (step^n + step^n) * 2^35 < 255^n * score (127*n) 16684) :
    countVec int8ChallengeAlphabet n (fun α => decide (16384 ≤ (ip n w α).natAbs)) * 2^35 <
      255^n := by
  let m := 127*n
  have h := compareAtZero w n hw (tiltedBox m hm)
  have right : total w n (score m) 0 ≤ step^n := by
    have h0 : score 0 0 = 1 := rfl
    simpa only [Nat.zero_add, h0, Nat.one_mul] using moment w n hw 0 0 (by decide)
  have left : total w n (fun x => score m (-x)) 0 ≤ step^n :=
    Nat.le_trans (compareAtZero w n hw (fun r => Nat.le_of_eq (reflect r (score m)))) right
  have lhs : (countVec int8ChallengeAlphabet n (fun α => decide (16384 ≤ (ip n w α).natAbs))) *
      score m 16684 ≤ step^n + step^n := by
    simp only [total, sumOverVec_mul_right, sumOverVec_add, Int.zero_add] at h left right
    simpa only [countVec, bad, decide_eq_true_eq] using Nat.le_trans h (Nat.add_le_add right left)
  apply Nat.lt_of_mul_lt_mul_right (a := score m 16684)
  rw [Nat.mul_right_comm]
  exact Nat.lt_of_le_of_lt (Nat.mul_le_mul_right _ lhs) rate

set_option exponentiation.threshold 200000 in
/-- Under the uniform product law on the 255 signed bytes, the probability
that one honest binary fold reaches either excluded endpoint is below 2⁻³⁵.
Both sides count strings, including the coins at zero-weight positions. -/
theorem b4_k1024_per_coordinate_completeness (w : Vec)
    (hw : ∀ i, i < 1024 → w i = 0 ∨ w i = 1) :
    countVec int8ChallengeAlphabet 1024 (fun α => decide (16384 ≤ (ip 1024 w α).natAbs)) *
      2^35 < 255^1024 := by
  exact tail w 1024 hw (by decide) (by decide +kernel)

private def fits (w : Mat) (rows : Nat) (α : Vec) :=
  allRangeBool rows (fun i => decide ((ip 1024 (w i) α).natAbs < 16384))

-- Wires and panels reuse the same column of challenges.
set_option exponentiation.threshold 2048 in
private theorem sharedColumn (w : Mat) (rows : Nat)
    (hw : ∀ i, i < rows → ∀ a, a < 1024 → w i a = 0 ∨ w i a = 1) :
    countVec int8ChallengeAlphabet 1024 (fun α => !(fits w rows α)) * 2^35 ≤ rows * 255^1024 := by
  induction rows with
  | zero => simp [countVec, fits, allRangeBool, sumOverVec_const]
  | succ n ih =>
    let p := fun α => !(fits w n α)
    let q := fun α => decide (16384 ≤ (ip 1024 (w n) α).natAbs)
    have le : countVec int8ChallengeAlphabet 1024 (fun α => !(fits w (n+1) α)) ≤
        countVec int8ChallengeAlphabet 1024 p + countVec int8ChallengeAlphabet 1024 q := by
      unfold countVec
      rw [← sumOverVec_add]
      apply sumOverVec_le
      intro α
      change (if !(fits w n α && decide ((ip 1024 (w n) α).natAbs < 16384)) then 1 else 0) ≤ _
      unfold p q
      cases fits w n α <;> simp <;> split <;> omega
    rw [Nat.succ_mul]
    apply Nat.le_trans (Nat.mul_le_mul_right _ le)
    rw [Nat.add_mul]
    exact Nat.add_le_add (ih (fun i hi => hw i (by omega)))
      (Nat.le_of_lt (b4_k1024_per_coordinate_completeness (w n) (hw n (by omega))))

private theorem powUnion (a b c d t : Nat) (le : a ≤ b) (h : (b-a)*d ≤ c*b) :
    (b^t-a^t)*d ≤ t*c*b^t := by
  induction t with
  | zero => simp
  | succ t ih =>
    have l := Nat.pow_le_pow_left le t
    have eq : b^(t+1) - a^(t+1) = (b^t-a^t)*a + b^t*(b-a) := by
      rw [Nat.pow_succ, Nat.pow_succ, Nat.sub_mul, Nat.mul_sub]
      have := Nat.mul_le_mul_right a l
      have := Nat.mul_le_mul_left (b^t) le
      omega
    rw [eq, Nat.add_mul, Nat.succ_mul, Nat.add_mul, Nat.pow_succ, Nat.mul_right_comm _ a d,
      Nat.mul_assoc (b^t), ← Nat.mul_assoc (t*c), Nat.mul_comm c (b^t*b), Nat.mul_right_comm (b^t) b]
    exact Nat.add_le_add (Nat.mul_le_mul ih le) (by rw [Nat.mul_assoc]; exact Nat.mul_le_mul_left _ h)

set_option exponentiation.threshold 20000 in
/-- Union bound over all live response coordinates, including the shared
challenge columns across panels. Only the 18 challenge vectors are iid. -/
theorem b4_k1024_response_completeness (w : Mat) (rows : Nat)
    (hw : ∀ i, i < rows → ∀ a, a < 1024 → w i a = 0 ∨ w i a = 1) :
    (sumOverMat int8ChallengeAlphabet 1024 18 fun α =>
      if allRangeBool 18 (fun j => allRangeBool rows fun i =>
        decide ((ip 1024 (w i) (α j)).natAbs < 16384)) then 0 else 1) * 2^35 ≤
      18 * rows * 255^(1024*18) := by
  let p := fits w rows
  let b := 255^1024
  let a := countVec int8ChallengeAlphabet 1024 p
  have eq : countVec int8ChallengeAlphabet 1024 (fun α => !(p α)) + a = b := by
    unfold a countVec
    rw [← sumOverVec_add, sumOverVec_congr _ _ _ (fun _ => 1)
      (fun α => by cases e : p α <;> simp [e]), sumOverVec_const, int8ChallengeAlphabet_length, Nat.one_mul]
  have bd := sharedColumn w rows hw
  change countVec int8ChallengeAlphabet 1024 (fun α => !(p α)) * 2^35 ≤ rows * b at bd
  have h := powUnion a b rows (2^35) 18 (by omega) (by rwa [show b-a =
    countVec int8ChallengeAlphabet 1024 (fun α => !(p α)) by omega])
  let check := fun α : Mat => allRangeBool 18 (fun j => p (α j))
  have complements :
      (sumOverMat int8ChallengeAlphabet 1024 18 fun α => if check α then 0 else 1) + a^18 = b^18 := by
    unfold a
    rw [← sumOverMat_prod_pred, ← sumOverMat_add, sumOverMat_congr _ _ _ _ (fun _ => 1)
      (fun α => by change (if check α then 0 else 1) + (if check α then 1 else 0) = 1
                   cases check α <;> decide), sumOverMat_total, int8ChallengeAlphabet_length, Nat.pow_mul]
  rw [← Nat.eq_sub_of_add_eq complements] at h
  rw [Nat.pow_mul]
  exact h

end B4Tail

namespace QuinaryFold

/-- Sum one signed convolution coordinate against all quinary strings.
Each position of the list counts one string, including repeated values. -/
def draws : List Int → Int → List Int
  | [], x => [x]
  | w :: ws, x => draws ws (x - 2*w) ++ draws ws (x - w) ++ draws ws x ++
      draws ws (x + w) ++ draws ws (x + 2*w)

/-- `draw_quinary_unit` resamples the all-zero polynomial. It contributes
one copy of the incoming sum. Erase just that copy, even for zero weights. -/
def sums : List (List Int) → Int → List Int
  | [], x => [x]
  | ws :: bs, x => ((draws ws x).erase x).flatMap (sums bs)

private theorem space (ws : List Int) (x : Int) :
    x ∈ draws ws x ∧ (draws ws x).length = 5^ws.length := by
  induction ws generalizing x with
  | nil => exact ⟨.head _, rfl⟩
  | cons w ws ih =>
    simp only [draws, List.mem_append, List.length_append, List.length_cons, Nat.pow_succ]
    exact ⟨.inl (.inl (.inr (ih x).1)), by simp only [fun y => (ih y).2]; omega⟩

private theorem size (bs : List (List Int)) (x : Int) (hw : ∀ ws ∈ bs, ws.length = 64) :
    (sums bs x).length = (5^64 - 1)^bs.length := by
  induction bs generalizing x with
  | nil => rfl
  | cons ws bs ih =>
    have len y := ih y (fun u hu => hw u (.tail _ hu))
    rw [sums, List.length_flatMap, List.length_cons, Nat.pow_succ, Nat.mul_comm]
    simp only [len, List.map_const', List.sum_replicate_nat,
      List.length_erase_of_mem (space ws x).1, (space ws x).2, hw ws (.head _)]

-- At the extreme digit -2, the five increments are 4, 2, 0, -2, -4.
private theorem draw_average (f : Int → Int) (d : Int)
    (step : ∀ x, f (x+4) + f (x+2) + f x + f (x-2) + f (x-4) = 5 * (f x + d))
    (n : Nat) (x : Int) :
    ((draws (List.replicate n (-2)) x).map f).sum = 5^n * (f x + n*d) := by
  induction n generalizing x with
  | zero => simp [draws]
  | succ n ih =>
    have h := step x
    simp only [List.replicate_succ, draws, List.map_append, List.sum_append, ih,
      show (2 : Int)*(-2) = -4 by decide, Int.sub_neg, Int.add_neg_eq_sub, Int.pow_succ,
      Int.natCast_succ]
    grind

private theorem erase_average (xs : List Int) (f : Int → Int) (x : Int) (hx : x ∈ xs) :
    (xs.map f).sum = f x + ((xs.erase x).map f).sum := by
  induction xs with
  | nil => simp at hx
  | cons y ys ih =>
    by_cases e : y = x
    · subst y; simp
    simp only [List.mem_cons, Ne.symm e, false_or] at hx
    have t := ih hx
    simp only [List.erase_cons, beq_iff_eq, e, ↓reduceIte, List.map_cons, List.sum_cons]
    omega

/-- Weights of the last negacyclic coefficient for the all-minus-two input. -/
def denseBlocks (n : Nat) : List (List Int) :=
  List.replicate n (List.replicate 64 (-2))

private theorem dense_average (f : Int → Int) (d : Int)
    (step : ∀ x, f (x+4) + f (x+2) + f x + f (x-2) + f (x-4) = 5 * (f x + d))
    (n : Nat) (x : Int) :
    let D : Int := 5^64 - 1
    D * ((sums (denseBlocks n) x).map f).sum =
      D^n * (D * f x + n * (5^64 * 64 * d)) := by
  intro D
  induction n generalizing x with
  | zero => simp [denseBlocks, sums]
  | succ n ih =>
    let ws := List.replicate 64 (-2 : Int)
    let ys := (draws ws x).erase x
    have len : (ys.length : Int) = D := by
      rw [show ys.length = 5^64-1 by
        rw [List.length_erase_of_mem (space ws x).1, (space ws x).2, List.length_replicate]]
      decide +kernel
    have one : (ys.map f).sum = D * f x + 5^64 * 64 * d := by
      have h := draw_average f d step 64 x
      rw [erase_average _ f x (space ws x).1] at h
      unfold ys ws D
      grind
    have flat (us : List Int) :
        D * (((us.flatMap (sums (denseBlocks n))).map f).sum) =
          D^n * (D * (us.map f).sum + us.length * (n * (5^64 * 64 * d))) := by
      induction us with
      | nil => simp
      | cons y us hy =>
        rw [List.flatMap_cons, List.map_append, List.sum_append, Int.mul_add, ih, hy,
          List.map_cons, List.sum_cons, List.length_cons, Int.natCast_succ]
        grind
    rw [show denseBlocks (n+1) = ws :: denseBlocks n from List.replicate_succ, sums, flat,
      len, one, Int.pow_succ, Int.natCast_succ]
    grind

/-- Exact first and second moments for a valid dense extremal coordinate.
Conditioning on a nonzero polynomial removes one zero increment per
block, hence the factor 5^64 / (5^64 - 1) in the variance. -/
theorem dense_quinary_moments (n : Nat) :
    let xs := sums (denseBlocks n) 0
    xs.sum = 0 ∧
    (5^64 - 1) * (xs.map (fun x => x*x)).sum = (xs.length : Int) * (n * (5^64 * 64 * 8)) := by
  intro xs
  constructor
  · have mean := dense_average id 0 (by intro x; simp; omega) n 0
    simp only [List.map_id_fun, id_eq, Int.mul_zero, Int.add_zero] at mean
    exact Int.eq_of_mul_eq_mul_left (by decide : (5^64-1 : Int) ≠ 0)
      (mean.trans (Int.mul_zero _).symm)
  · have len : (xs.length : Int) = (5^64 - 1 : Int)^n := by
      unfold xs denseBlocks
      rw [size _ _ (by
        intro ws hw
        rw [(List.mem_replicate.mp hw).2, List.length_replicate]), List.length_replicate,
        Int.natCast_pow, Int.ofNat_sub (by decide), Int.natCast_pow]
      rfl
    rw [len]
    simpa only [Int.mul_zero, Int.zero_add] using
      dense_average (fun x => x*x) 8 (by intro x; grind) n 0

open FastHidingPcs in
/-- A dense coefficient rules out an eight-sigma bound even at 32768. -/
theorem dense_quinary_eight_sigma_exceeds_encoding :
    let xs := sums (denseBlocks MAX_BLOCKS_STEPPED) 0
    xs.sum = 0 ∧ (xs.length : Int) * 32768^2 < 64 * (xs.map (fun x => x*x)).sum := by
  have large (N S : Int) (hpos : 0 < N)
      (h : (5^64 - 1)*S = N * (65536 * (5^64 * 64 * 8))) :
      N * 32768^2 < 64 * S := by
    apply Int.lt_of_mul_lt_mul_left (a := 5^64 - 1) _ (by decide)
    rw [Int.mul_left_comm _ N, Int.mul_left_comm _ 64, h, Int.mul_left_comm 64]
    exact Int.mul_lt_mul_of_pos_left (by decide +kernel) hpos
  intro xs
  obtain ⟨mean, second⟩ := dense_quinary_moments MAX_BLOCKS_STEPPED
  refine ⟨mean, ?_⟩
  have pos : 0 < xs.length := by
    unfold xs denseBlocks
    rw [size _ _ (by
      intro ws hw
      rw [(List.mem_replicate.mp hw).2, List.length_replicate])]
    exact Nat.pow_pos (by decide)
  exact large _ _ (Int.natCast_pos.mpr pos) second

-- Clear denominators in the two exponential moments with base (d+1)/d.
-- The optimizer changes with the block count and the tested threshold.
private inductive Tilt where
  | small
  | original
  | dense
  | packed

private def Tilt.base : Tilt → Nat
  | .small => 64
  | .original => 256
  | .dense => 724
  | .packed => 1024

section
variable (q : Tilt)

private def score (m : Nat) (x : Int) :=
  (q.base + 1)^((m : Int) + x).toNat * q.base^((m : Int) - x).toNat

private def both (m : Nat) (x : Int) := score q m x + score q m (-x)
private def step := score q 4 (-4) + score q 4 (-2) + score q 4 0 + score q 4 2 + score q 4 4

private theorem shift {m : Nat} {x y : Int} (hx : x.natAbs ≤ m) (hy : y.natAbs ≤ 4) :
    score q (m + 4) (x + y) = score q m x * score q 4 y := by
  unfold score
  rw [show ((↑(m+4 : Nat) : Int) + (x+y)).toNat = ((m : Int)+x).toNat + (4+y).toNat by omega,
      show ((↑(m+4 : Nat) : Int) - (x+y)).toNat = ((m : Int)-x).toNat + (4-y).toNat by omega,
      Nat.pow_add, Nat.pow_add]
  ac_rfl

private theorem oneStep {m : Nat} {x w : Int} (hx : x.natAbs ≤ m) (hw : w.natAbs ≤ 2) :
    both q (m+4) (x-2*w) + both q (m+4) (x-w) + both q (m+4) x +
      both q (m+4) (x+w) + both q (m+4) (x+2*w) ≤ both q m x * step q := by
  have cap (v : Int) (hv : v.natAbs ≤ 2) :
      score q 4 (-(2*v)) + score q 4 (-v) + score q 4 0 + score q 4 v + score q 4 (2*v) ≤ step q := by
    have : v = -2 ∨ v = -1 ∨ v = 0 ∨ v = 1 ∨ v = 2 := by omega
    rcases this with rfl | rfl | rfl | rfl | rfl <;> cases q <;> decide +kernel
  have main (u v : Int) (hu : u.natAbs ≤ m) (hv : v.natAbs ≤ 2) :
      score q (m+4) (u-2*v) + score q (m+4) (u-v) + score q (m+4) u +
      score q (m+4) (u+v) + score q (m+4) (u+2*v) ≤ score q m u * step q := by
    rw [Int.sub_eq_add_neg, Int.sub_eq_add_neg, shift q hu (by omega), shift q hu (by omega),
      shift q hu (by omega), shift q hu (by omega),
      show score q (m+4) u = score q m u * score q 4 0 by simpa using shift q hu (y := 0) (by decide),
      ← Nat.mul_add, ← Nat.mul_add, ← Nat.mul_add, ← Nat.mul_add]
    exact Nat.mul_le_mul_left _ (cap _ hv)
  have neg := main (-x) (-w) (by omega) (by omega)
  simp only [Int.mul_neg, Int.neg_neg, Int.sub_eq_add_neg] at neg
  have pos := main x w hx hw
  unfold both
  rw [Nat.add_mul]
  simp only [Int.sub_eq_add_neg, Int.neg_add, Int.neg_neg] at pos ⊢
  omega

private def mass (m : Nat) (xs : List Int) := (xs.map (both q m)).sum

private theorem drawMoment (ws : List Int) (x : Int) (m : Nat)
    (hw : ∀ w ∈ ws, Int.natAbs w ≤ 2) (hx : x.natAbs ≤ m) :
    (∀ y ∈ draws ws x, y.natAbs ≤ m + 4*ws.length) ∧
    mass q (m + 4*ws.length) (draws ws x) ≤ both q m x * step q^ws.length := by
  induction ws generalizing m x with
  | nil => simp [draws, mass, hx]
  | cons w ws ih =>
    have hw' := hw w (.head _)
    have sub (y : Int) (hy : y.natAbs ≤ m+4) :=
      ih y (m+4) (fun a ha => hw a (.tail _ ha)) hy
    obtain ⟨a, a'⟩ := sub (x-2*w) (by omega)
    obtain ⟨b, b'⟩ := sub (x-w) (by omega)
    obtain ⟨c, c'⟩ := sub x (by omega)
    obtain ⟨d, d'⟩ := sub (x+w) (by omega)
    obtain ⟨e, e'⟩ := sub (x+2*w) (by omega)
    rw [draws, List.length_cons, show m + 4*(ws.length+1) = m+4 + 4*ws.length by omega]
    constructor
    · simp only [List.mem_append]
      rintro y ((((h|h)|h)|h)|h)
      · exact a y h
      · exact b y h
      · exact c y h
      · exact d y h
      · exact e y h
    · have bound := Nat.mul_le_mul_right (step q^ws.length) (oneStep q hx hw')
      rw [Nat.mul_assoc, ← Nat.pow_succ'] at bound
      simp only [Nat.add_mul] at bound
      apply Nat.le_trans _ bound
      simp only [mass, List.map_append, List.sum_append]
      exact Nat.add_le_add (Nat.add_le_add (Nat.add_le_add (Nat.add_le_add a' b') c') d') e'

private theorem massFlat {xs ys : List Int} {m n k : Nat} {f : Int → List Int}
    (sub : xs.Sublist ys)
    (h : ∀ x ∈ ys, mass q n (f x) ≤ both q m x * k) :
    mass q n (xs.flatMap f) ≤ mass q m ys * k := by
  induction sub with
  | slnil => simp [mass]
  | cons x _ ih =>
    apply Nat.le_trans (ih (fun y hy => h y (.tail _ hy)))
    exact Nat.mul_le_mul_right k (Nat.le_add_left ..)
  | cons_cons x _ ih =>
    have ht := ih (fun y hy => h y (.tail _ hy))
    simp only [mass, List.flatMap_cons, List.map_append, List.sum_append,
      List.map_cons, List.sum_cons, Nat.add_mul]
    exact Nat.add_le_add (h x (.head _)) ht

private theorem foldMoment (bs : List (List Int)) (x : Int) (m : Nat)
    (hw : ∀ ws ∈ bs, ws.length = 64 ∧ ∀ w ∈ ws, Int.natAbs w ≤ 2) (hx : x.natAbs ≤ m) :
    mass q (m + 256*bs.length) (sums bs x) ≤ both q m x * (step q^64)^bs.length := by
  induction bs generalizing x m with
  | nil => simp [mass, sums]
  | cons ws bs ih =>
    obtain ⟨len, small⟩ := hw ws (.head _)
    obtain ⟨rng, moment⟩ := drawMoment q ws x m small hx
    rw [len] at rng moment
    rw [sums, List.length_cons, Nat.mul_succ, Nat.add_comm (256 * bs.length), ← Nat.add_assoc,
      Nat.pow_succ', ← Nat.mul_assoc]
    exact Nat.le_trans
      (massFlat q List.erase_sublist (fun y hy => ih y (m+256) (fun a ha => hw a (.tail _ ha)) (rng y hy)))
      (Nat.mul_le_mul_right _ moment)

private theorem large {m b : Nat} {x : Int} (h : (b : Int) ≤ x) :
    ((q.base + 1)*q.base)^m * (q.base + 1)^b ≤ score q m x * q.base^b := by
  unfold score
  rw [Nat.mul_pow, Nat.mul_right_comm, ← Nat.pow_add,
      show ((m : Int)+x).toNat = m+b+(x.toNat-b) by omega, Nat.pow_add _ (m+b),
      Nat.mul_assoc, Nat.mul_assoc, ← Nat.pow_add]
  apply Nat.mul_le_mul_left
  calc
    q.base^m ≤ q.base^((x.toNat-b) + (((m : Int)-x).toNat+b)) := Nat.pow_le_pow_right (by cases q <;> decide) (by omega)
    _ ≤ _ := by
      rw [Nat.pow_add]
      exact Nat.mul_le_mul_right _ (Nat.pow_le_pow_left (Nat.le_succ _) _)

private theorem markov (xs : List Int) (m b : Nat) :
    xs.countP (fun x => decide (b ≤ x.natAbs)) * (((q.base + 1)*q.base)^m * (q.base + 1)^b) ≤
      mass q m xs * q.base^b := by
  induction xs with
  | nil => simp [mass]
  | cons x xs ih =>
    simp only [List.countP_cons, mass, List.map_cons, List.sum_cons]
    rw [Nat.add_mul, Nat.add_mul (both q m x), Nat.add_comm]
    apply Nat.add_le_add _ ih
    split
    · next h =>
      rw [Nat.one_mul, both, Nat.add_mul (score q m x)]
      have := of_decide_eq_true h
      rcases show (b : Int) ≤ x ∨ (b : Int) ≤ -x by omega with pos | neg
      · exact Nat.le_trans (large q pos) (Nat.le_add_right ..)
      · exact Nat.le_trans (large q neg) (Nat.le_add_left ..)
    · simp

-- Bound the conditioned ratio once per polynomial. The numerator of
-- the MGF includes the erased string, so this rounds outwards.
private theorem momentRatio {n limit b bits u : Nat} (hn : n ≤ limit) (hu : 1000000 ≤ u)
    (one : (step q)^64 * 1000000 ≤ ((5^64-1) * ((q.base+1)*q.base)^256) * u)
    (cap : u^limit * (2^(bits+1) * q.base^b) ≤ 1000000^limit * (q.base+1)^b) :
    ((step q)^64)^n * (2^(bits+1) * q.base^b) ≤
      ((5^64-1) * ((q.base+1)*q.base)^256)^n * (q.base+1)^b := by
  have ratio : u^n * (2^(bits+1) * q.base^b) ≤ 1000000^n * (q.base+1)^b := by
    apply Nat.le_of_mul_le_mul_left (c := 1000000^(limit-n)) _ (Nat.pow_pos (by decide))
    rw [← Nat.mul_assoc, ← Nat.mul_assoc _ (1000000^n), ← Nat.pow_add, Nat.sub_add_cancel hn]
    apply Nat.le_trans _ cap
    apply Nat.mul_le_mul_right
    conv => rhs; rw [← Nat.sub_add_cancel hn, Nat.pow_add]
    exact Nat.mul_le_mul_right _ (Nat.pow_le_pow_left hu _)
  have power := Nat.pow_le_pow_left one n
  rw [Nat.mul_pow, Nat.mul_pow] at power
  apply Nat.le_of_mul_le_mul_left (c := 1000000^n) _ (Nat.pow_pos (by decide))
  rw [← Nat.mul_assoc, Nat.mul_comm (1000000^n), Nat.mul_left_comm (1000000^n)]
  exact Nat.le_trans (Nat.mul_le_mul_right _ power)
    (by rw [Nat.mul_assoc]; exact Nat.mul_le_mul_left _ ratio)

private theorem chernoff (bs : List (List Int)) {limit b bits : Nat} (u : Nat)
    (hn : bs.length ≤ limit)
    (hw : ∀ ws ∈ bs, ws.length = 64 ∧ ∀ w ∈ ws, Int.natAbs w ≤ 2)
    (hu : 1000000 ≤ u)
    (one : (step q)^64 * 1000000 ≤ ((5^64-1) * ((q.base+1)*q.base)^256) * u)
    (cap : u^limit * (2^(bits+1) * q.base^b) ≤ 1000000^limit * (q.base+1)^b) :
    (sums bs 0).countP (fun x => decide (b ≤ x.natAbs)) * 2^bits ≤ (sums bs 0).length := by
  have moment := foldMoment q bs 0 0 hw (Nat.le_refl 0)
  rw [Nat.zero_add, show both q 0 0 = 2 by simp [both, score]] at moment
  have cost := Nat.le_trans (markov q _ _ b) (Nat.mul_le_mul_right _ moment)
  have rate := momentRatio q hn hu one cap
  rw [Nat.mul_pow (5^64-1), ← Nat.pow_mul ((q.base+1)*q.base)] at rate
  rw [size bs 0 (fun ws h => (hw ws h).1)]
  apply Nat.le_of_mul_le_mul_right (c := ((q.base+1)*q.base)^(256*bs.length) * (q.base+1)^b) _
    (Nat.mul_pos (Nat.pow_pos (by cases q <;> decide)) (Nat.pow_pos (Nat.succ_pos _)))
  rw [Nat.mul_right_comm]
  apply Nat.le_trans (Nat.mul_le_mul_right _ cost)
  rw [← Nat.mul_assoc ((5^64-1)^bs.length)]
  apply Nat.le_trans _ rate
  rw [show 2^(bits+1) = 2 * 2^bits from Nat.pow_succ']
  exact Nat.le_of_eq (by ac_rfl)

end

set_option exponentiation.threshold 20000 in
private theorem tail (bs : List (List Int)) (hn : bs.length ≤ 8192)
    (hw : ∀ ws ∈ bs, ws.length = 64 ∧ ∀ w ∈ ws, Int.natAbs w ≤ 2) :
    (sums bs 0).countP (fun x => decide (16384 ≤ x.natAbs)) * 2^44 ≤ (sums bs 0).length := by
  apply chernoff .original bs 1003899 hn hw <;> decide +kernel

private def twice (x : Int) := 2*x

private theorem doubled (bs : List (List Int)) (x : Int) :
    sums (bs.map (List.map twice)) (twice x) = (sums bs x).map twice := by
  have scale (ws : List Int) (u : Int) :
      draws (ws.map twice) (twice u) = (draws ws u).map twice := by
    induction ws generalizing u with
    | nil => rfl
    | cons w ws ih =>
      simp only [List.map_cons, draws, List.map_append, ← ih, twice, Int.mul_add, Int.mul_sub]
  have erase (xs : List Int) (u : Int) :
      (xs.map twice).erase (twice u) = (xs.erase u).map twice := by
    induction xs with
    | nil => rfl
    | cons y ys ih =>
      have eq : twice y = twice u ↔ y = u := Int.mul_eq_mul_left_iff (by decide)
      simp only [List.map_cons, List.erase_cons, beq_iff_eq, eq]
      split <;> simp only [List.map_cons, ih]
  induction bs generalizing x with
  | nil => rfl
  | cons ws bs ih =>
    simp only [List.map_cons, sums, scale, erase, List.flatMap_map, List.map_flatMap, ih]

open FastHidingPcs

set_option exponentiation.threshold 65536 in
/-- Per-coordinate tails for independent, nonzero quinary polynomials.
The dense eight-sigma threshold exceeds the signed encoding range.
The second estimate counts both endpoints of the encoding box as
failures, so it also bounds rejection by the signed conversion. -/
theorem fast_pcs_65536_blocks_8sigma_and_msis_certified (bs : List (List Int))
    (hn : bs.length ≤ MAX_BLOCKS_STEPPED)
    (hw : ∀ ws ∈ bs, ws.length = 64 ∧ ∀ w ∈ ws, Int.natAbs w ≤ DigitMode.twoBit.dMax) :
    quinaryEightSigmaSq bs.length ≤ 46341^2 ∧
    (sums bs 0).countP (fun x => decide (46341 ≤ x.natAbs)) * 2^45 ≤ (sums bs 0).length ∧
    (sums bs 0).countP (fun x => decide (DigitMode.twoBit.foldBound ≤ x.natAbs)) * 2^22 ≤
      (sums bs 0).length ∧
    PCS_RANK_FAST = 12 ∧ 2 * DigitMode.twoBit.foldBound + 256 * DigitMode.twoBit.dMax = 66048 ∧
    2 * 66048 < P60 ∧ R_BLK_STEPPED * 64 * 66048^2 < 2^52 := by
  obtain ⟨_, _, _, upper, _, _, _, norm⟩ := stepped_fold_margins
  refine ⟨Nat.le_trans (Nat.mul_le_mul_right _ (Nat.mul_le_mul_left 64
    (Nat.mul_le_mul_left 128 hn))) upper, ?_, ?_, norm⟩
  · apply chernoff .dense bs 1000488 hn hw <;> decide +kernel
  · apply chernoff .packed bs 1000244 hn hw <;> decide +kernel

set_option exponentiation.threshold 4096 in
/-- The 4096 threshold applies to folds with at most 512 dense blocks. -/
theorem quinary_4096_leaf_margin (bs : List (List Int)) (hn : bs.length ≤ 512)
    (hw : ∀ ws ∈ bs, ws.length = 64 ∧ ∀ w ∈ ws, Int.natAbs w ≤ DigitMode.twoBit.dMax) :
    quinaryEightSigmaSq bs.length ≤ 4096^2 ∧ 8 * 4096 = DigitMode.twoBit.foldBound ∧
    4096 ≤ 16384 ∧
    (sums bs 0).countP (fun x => decide (4096 ≤ x.natAbs)) * 2^45 ≤ (sums bs 0).length := by
  refine ⟨Nat.le_trans (Nat.mul_le_mul_right _ (Nat.mul_le_mul_left 64
    (Nat.mul_le_mul_left 128 hn))) (by decide), rfl, by decide, ?_⟩
  apply chernoff .small bs 1063457 hn hw <;> decide +kernel

def activeBlock (ws : List Int) : Bool := ws.any (· != 0)

private theorem inactive_draws {ws : List Int} (h : activeBlock ws = false) (x : Int) :
    ∀ y ∈ draws ws x, y = x := by
  induction ws with
  | nil => simp [draws]
  | cons w ws ih =>
    simp only [activeBlock, List.any_cons, Bool.or_eq_false_iff, bne_eq_false_iff_eq] at h
    have sub := ih h.2
    simp only [draws, h.1, Int.mul_zero, Int.sub_zero, Int.add_zero, List.mem_append,
      or_self]
    exact sub

-- Erasing an inactive block divides the count of every event by
-- exactly the same factor, even after excluding the zero challenge.
private theorem active_counts (bs : List (List Int)) :
    ∃ scale : Nat, ∀ x test,
      (sums bs x).countP test = (sums (bs.filter activeBlock) x).countP test * scale := by
  induction bs with
  | nil => exact ⟨1, fun _ _ => (Nat.mul_one _).symm⟩
  | cons ws bs ih =>
    obtain ⟨scale, eq⟩ := ih
    cases h : activeBlock ws with
    | true =>
      refine ⟨scale, fun x test => ?_⟩
      rw [List.filter_cons_of_pos h, sums, sums]
      generalize (draws ws x).erase x = ys
      induction ys with
      | nil => simp
      | cons y ys ih =>
        rw [List.flatMap_cons, List.flatMap_cons, List.countP_append, List.countP_append,
          Nat.add_mul, eq, ih]
    | false =>
      refine ⟨scale * (5^ws.length - 1), fun x test => ?_⟩
      simp only [List.filter_cons, h, Bool.false_eq_true, ↓reduceIte, sums]
      have mult (ys : List Int) (same : ∀ y ∈ ys, y = x) :
          (ys.flatMap (sums bs)).countP test = (sums bs x).countP test * ys.length := by
        induction ys with
        | nil => simp
        | cons y ys ih =>
          rw [List.flatMap_cons, List.countP_append, same y (.head _),
            ih (fun z hz => same z (.tail _ hz)), List.length_cons, Nat.mul_succ, Nat.add_comm]
      rw [mult _ (fun y hy => inactive_draws h x y (List.mem_of_mem_erase hy)),
        List.length_erase_of_mem (space ws x).1, (space ws x).2, eq, Nat.mul_assoc]

/-- The 4096 estimate also holds in a padded 65536-block layout when at
most 512 blocks contribute to the particular coefficient being tested. -/
theorem sparse_quinary_4096 (bs : List (List Int))
    (hn : (bs.filter activeBlock).length ≤ 512)
    (hw : ∀ ws ∈ bs, ws.length = 64 ∧ ∀ w ∈ ws, Int.natAbs w ≤ DigitMode.twoBit.dMax) :
    (sums bs 0).countP (fun x => decide (4096 ≤ x.natAbs)) * 2^45 ≤ (sums bs 0).length := by
  obtain ⟨scale, eq⟩ := active_counts bs
  have len := eq 0 (fun _ => true)
  simp only [List.countP_eq_length.mpr (fun _ _ => rfl)] at len
  have small := (quinary_4096_leaf_margin _ hn
    (fun ws hs => hw ws (List.mem_filter.mp hs).1)).2.2.2
  rw [eq, len, Nat.mul_right_comm]
  exact Nat.mul_le_mul_right scale small

/-- Nominal eight-sigma threshold for the full 8192-block layer. The signed
recomposition capacity may be larger than the honest folding threshold. -/
def threshold : DigitMode → Nat
  | .oneBit => FOLD_BOUND_1BIT
  | .twoBit => FOLD_BOUND_2BIT

/-- Per-coordinate failure for fixed signed convolution weights, under
independent uniform nonzero quinary polynomials as in `pcs/layers.rs`.
The first bound uses the unconditioned variance. The second counts the
actual conditioned space and includes both tails and the endpoints. -/
theorem quinary_eight_sigma (mode : DigitMode) (bs : List (List Int))
    (hn : bs.length ≤ MAX_BLOCKS_FAST)
    (hw : ∀ ws ∈ bs, ws.length = 64 ∧ ∀ w ∈ ws, Int.natAbs w ≤ mode.dMax) :
    64 * (128 * bs.length) * mode.dMax^2 ≤ (threshold mode)^2 ∧
    threshold mode ≤ mode.foldBound ∧
    (sums bs 0).countP (fun x => decide (threshold mode ≤ x.natAbs)) * 2^44 ≤
      (sums bs 0).length := by
  refine ⟨Nat.le_trans (Nat.mul_le_mul_right _ (Nat.mul_le_mul_left 64
    (Nat.mul_le_mul_left 128 hn))) (by cases mode <;> decide), by cases mode <;> decide, ?_⟩
  cases mode with
  | twoBit => exact tail bs hn hw
  | oneBit =>
    have cap : ∀ ws ∈ bs.map (List.map twice), ws.length = 64 ∧ ∀ w ∈ ws, Int.natAbs w ≤ 2 := by
      intro ws hs
      obtain ⟨us, hu, rfl⟩ := List.mem_map.mp hs
      obtain ⟨len, small⟩ := hw us hu
      refine ⟨by simpa using len, ?_⟩
      intro v hv
      obtain ⟨w, h, rfl⟩ := List.mem_map.mp hv
      rw [twice, Int.natAbs_mul]
      exact Nat.mul_le_mul_left 2 (show w.natAbs ≤ 1 from small w h)
    have h := tail _ (by rw [List.length_map]; exact hn) cap
    rw [show (0 : Int) = twice 0 by rfl, doubled, List.countP_map, List.length_map] at h
    apply Nat.le_trans _ h
    apply Nat.mul_le_mul_right
    apply Nat.le_of_eq
    apply List.countP_congr
    intro x _
    simp only [Function.comp_apply, decide_eq_true_eq, twice, Int.natAbs_mul]
    change 8192 ≤ x.natAbs ↔ 16384 ≤ 2 * x.natAbs
    omega

/-- At most 2048 rings of 64 coefficients. Only the marginal law of each
coordinate is needed, so all coordinates may use the same polynomials.
A coordinate's weights can include the signs of negacyclic rotation. -/
theorem layer_failure_bound {Ω : Type} (coins : List Ω) (mode : DigitMode) (n : Nat)
    (hn : n ≤ R_BLK_FAST * 64) (weights : Nat → List (List Int)) (value : Nat → Ω → Int)
    (blocks : ∀ i, i < n → (weights i).length ≤ MAX_BLOCKS_FAST)
    (digits : ∀ i, i < n → ∀ ws ∈ weights i, ws.length = 64 ∧ ∀ w ∈ ws, Int.natAbs w ≤ mode.dMax)
    (law : ∀ i, i < n → ∀ test : Int → Bool,
      coins.countP (fun ω => test (value i ω)) * (sums (weights i) 0).length =
        (sums (weights i) 0).countP test * coins.length) :
    coins.countP (fun ω => (List.range n).any fun i =>
      decide (threshold mode ≤ (value i ω).natAbs)) * 2^27 ≤ coins.length := by
  let bad (i : Nat) (ω : Ω) := decide (threshold mode ≤ (value i ω).natAbs)
  have single (i : Nat) (hi : i < n) : coins.countP (bad i) * 2^44 ≤ coins.length := by
    have count := (quinary_eight_sigma mode _ (blocks i hi) (digits i hi)).2.2
    have pos : 0 < (sums (weights i) 0).length := by
      rw [size _ _ (fun ws h => (digits i hi ws h).1)]
      exact Nat.pow_pos (by decide)
    apply Nat.le_of_mul_le_mul_right _ pos
    unfold bad
    rw [Nat.mul_right_comm, law i hi (fun x => decide (threshold mode ≤ x.natAbs)),
      Nat.mul_right_comm, Nat.mul_comm coins.length]
    exact Nat.mul_le_mul_right _ count
  have all := count_union coins bad n _ single
  change n ≤ 131072 at hn
  apply Nat.le_of_mul_le_mul_right (c := 131072) _ (by decide)
  rw [Nat.mul_assoc, Nat.mul_comm coins.length]
  exact Nat.le_trans all (Nat.mul_le_mul_right coins.length hn)

set_option exponentiation.threshold 32768 in
/-- Signed narrowing in the stepped implementation. Up to 16384 blocks
cover all inputs through 2^27 digit rings. The per-coordinate estimate
uses the actual i16 cutoff, counting even -32768 as a failure. The union
over 8192 rings needs no independence between output coordinates. -/
theorem stepped_narrowing_bound {Ω : Type} (coins : List Ω) (n : Nat)
    (hn : n ≤ R_BLK_STEPPED * 64) (weights : Nat → List (List Int)) (value : Nat → Ω → Int)
    (blocks : ∀ i, i < n → (weights i).length ≤ 16384)
    (digits : ∀ i, i < n → ∀ ws ∈ weights i, ws.length = 64 ∧ ∀ w ∈ ws, Int.natAbs w ≤ 2)
    (law : ∀ i, i < n → ∀ test : Int → Bool,
      coins.countP (fun ω => test (value i ω)) * (sums (weights i) 0).length =
        (sums (weights i) 0).countP test * coins.length) :
    coins.countP (fun ω => (List.range n).any fun i =>
      decide (32768 ≤ (value i ω).natAbs)) * 2^72 ≤ coins.length := by
  let bad (i : Nat) (ω : Ω) := decide (32768 ≤ (value i ω).natAbs)
  have single (i : Nat) (hi : i < n) : coins.countP (bad i) * 2^91 ≤ coins.length := by
    have pos : 0 < (sums (weights i) 0).length := by
      rw [size _ _ (fun ws h => (digits i hi ws h).1)]
      exact Nat.pow_pos (by decide)
    apply Nat.le_of_mul_le_mul_right _ pos
    unfold bad
    rw [Nat.mul_right_comm, law i hi (fun x => decide (32768 ≤ x.natAbs)),
      Nat.mul_right_comm, Nat.mul_comm coins.length]
    apply Nat.mul_le_mul_right
    apply chernoff .original _ 1003899 (blocks i hi) (digits i hi) <;> decide +kernel
  have all := count_union coins bad n _ single
  change n ≤ 524288 at hn
  apply Nat.le_of_mul_le_mul_right (c := 524288) _ (by decide)
  rw [Nat.mul_assoc, Nat.mul_comm coins.length]
  exact Nat.le_trans all (Nat.mul_le_mul_right coins.length hn)

/-- Combine d layers with the terminal retry loop. Each layer may use
`layer_failure_bound` with its own digit mode and coordinate count.
All probabilities refer to the same finite executions. The loss for the
layers is d / 2^27, even with shared coins. -/
theorem honest_layer_terminal_bound {Ω : Type} (r : V03.Receipt) (width : Nat) (coins : List Ω)
    (draw : Ω → Nat → Terminal.Attempt) (setup accepted : Ω → Bool)
    (d : Nat) (layer : Nat → Ω → Bool) (num den : Nat) (positive : 0 < den)
    (fold : ∀ j, j < d → coins.countP (layer j) * 2^27 ≤ coins.length)
    (rate : ∀ i, i < Terminal.attempts r →
      coins.countP (Terminal.pending r width draw (i+1)) * den ≤
      coins.countP (Terminal.pending r width draw i) * num)
    (complete : ∀ ω ∈ coins, setup ω = false → (∀ j, j < d → layer j ω = false) →
      ∀ i, i < Terminal.attempts r → Terminal.passes r width (draw ω i) = true → accepted ω = true) :
    let t := Terminal.attempts r
    coins.countP (fun ω => !accepted ω) * den^t * 2^27 ≤
      (coins.countP setup * 2^27 + d * coins.length) * den^t + coins.length * num^t * 2^27 := by
  intro t
  let failed (ω : Ω) := (List.range d).any (fun j => layer j ω)
  have h := (Terminal.honest_failure_bound r width coins draw (fun ω => setup ω || failed ω)
    accepted num den positive rate (by
      intro ω hω ok
      simp only [Bool.or_eq_false_iff, failed, List.any_eq_false, List.mem_range] at ok
      exact complete ω hω ok.1 (fun j hj => Bool.eq_false_iff.mpr (ok.2 j hj)))).2
  have other : coins.countP (fun ω => setup ω || failed ω) * 2^27 ≤
      coins.countP setup * 2^27 + d * coins.length := by
    have hcount := count_cover coins (bad := fun ω => setup ω || failed ω)
      (a := setup) (b := failed) (fun _ _ hit => Bool.or_eq_true_iff.mp hit)
    apply Nat.le_trans (Nat.mul_le_mul_right _ hcount)
    rw [Nat.add_mul]
    exact Nat.add_le_add (Nat.le_refl _) (count_union coins layer d _ fold)
  apply Nat.le_trans (Nat.mul_le_mul_right _ h)
  rw [Nat.add_mul, Nat.mul_right_comm _ (den^t)]
  exact Nat.add_le_add (Nat.mul_le_mul_right _ other) (Nat.le_refl _)

end QuinaryFold

end Spliff.CompletenessProofs

open PositiveConeGram.AxiomAudit in
#assert_std_axioms
  Spliff.CompletenessProofs.B4Tail.b4_k1024_per_coordinate_completeness
  Spliff.CompletenessProofs.B4Tail.b4_k1024_response_completeness
  Spliff.CompletenessProofs.QuinaryFold.stepped_narrowing_bound
