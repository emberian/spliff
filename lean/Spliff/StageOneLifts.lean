import Spliff.WholeSystemSecurity

/-!
# Lifting unbatched stage-one checks

The inputs are field checks on opened, ranged W0 views. V5 works at every
supported tensor width, including split Z. For selectors, V6 and diagonal
V7 cancel the *same* Gram entry before lifting. This avoids imposing an
integer bound on an untrusted 60-bit header. Off-diagonal entries can
then be read canonically. Selector checks are additional rewind evidence.
-/

namespace Spliff.WholeSystemSecurity.Radix
open PositiveConeGram.Gates PositiveConeGram.SchwartzZippel
open Spliff.SingleRingZeroBridge Spliff.UnifiedProtocol Lean.Grind
open Folded Table

set_option autoImplicit false

variable {m K : Nat} {w : Blocks m} {s : Segments K}

theorem logical_range (hw : Ranged w) (ring k : Nat) :
    -16384 ≤ logical w ring k ∧ logical w ring k ≤ 16383 := by
  unfold logical
  split
  · have upper (x : Int) (h : x < 16384) : x ≤ 16383 := by omega
    exact ⟨(hw _ _ _).1, upper _ (hw _ _ _).2⟩
  · decide

/-- Both limbs receive the full W0 check, even though the honest
encoder uses a smaller alphabet for Y. -/
theorem Segments.projection_range (s : Segments K) (hw : Ranged w)
    (a : Fin K) (r : Fin BIN1_R) :
    -16793600 ≤ s.projection w a r ∧ s.projection w a r ≤ 16792575 := by
  have := logical_range hw (s.yBase + a.val*16 + r.val/64) r.val
  have := logical_range hw (s.yBase + a.val*16 + r.val/64 + 16*K) r.val
  dsimp only [Segments.projection]
  omega

open Spliff.FastHidingPcs in
/-- The endpoints x = -16384 and x = 16383 are attainable in the
range and sign checks on any in-bounds Y pair. This is a statement
about the alphabet alone, independent of the projection equation. -/
theorem Segments.projection_attainable (s : Segments K) (a : Fin K) (r : Fin BIN1_R)
    (covered : (s.yBase + a.val*16 + r.val/64 + 16*K) / 1024 < m)
    (x : Int) (hx : -16384 ≤ x ∧ x < 16384) :
    ∃ w : Blocks m, (∀ u i t, IsDigit2Int (w u i t)) ∧ SignCheck w ∧
        Ranged w ∧ s.projection w a r = x + 1024*x := by
  let w : Blocks m := fun _ _ t => layerDigit true x (t.val % 8)
  obtain ⟨digits,bit,eq⟩ := layer_digits_exact true x hx
  have plane (u i k p) (hp : p < 8) : planes w u i k p = layerDigit true x p := by
    simp only [planes, w]
    congr 1
    omega
  have coord (u i k) : narrow w u i k = x := by
    unfold narrow value
    refine Eq.trans ?_ eq
    apply congrArg (· + (if true then -5462 else 10922 : Int))
    apply sumR_congr
    intro p hp
    rw [plane _ _ _ _ hp]
  have read (i : Nat) (hi : i / 1024 < m) : logical w i r.val = x := by
    unfold logical
    rw [dite_eq_left hi, coord]
  refine ⟨w, fun _ _ _ => digits _ (by omega), ?_, ?_, ?_⟩
  · intro u i k
    rw [plane _ _ _ _ (by decide)]
    have h := bit rfl
    exact (vanish1Bit_int_nowrap _ (by unfold IsBit1Int at h; unfold P60; omega)).mpr h
  · intro u i k
    rw [coord]
    exact hx
  · dsimp only [Segments.projection]
    rw [read _ (by omega), read _ covered]

theorem Segments.gram_range (s : Segments K) (hw : Ranged w) (a b : Fin K) :
    0 ≤ s.gram w a b ∧ s.gram w a b < 2^60 := by
  have bounds (d : Nat → Int) (hd : ∀ i, -16384 ≤ d i ∧ d i ≤ 16383) :
      0 ≤ word60 d ∧ word60 d < 2^60 := by
    have := hd 0
    have := hd 1
    have := hd 2
    have := hd 3
    unfold word60
    omega
  dsimp only [Segments.gram]
  apply bounds
  exact fun _ => logical_range hw _ _

def Segments.zCap (s : Segments K) : Nat :=
  if zPlanes s.b4 K == 1 then 16384 else 2981888

theorem Segments.z_bound (s : Segments K) (hw : Ranged w) (i : Nat) :
    (s.z w i).natAbs ≤ s.zCap := by
  unfold Segments.z Segments.zCap
  split
  · split <;> decide
  · rename_i base stride _
    dsimp only [zResponse, Z_BASE]
    split
    · have := logical_range hw (base + s.response.val * stride) i
      omega
    · have cap (n) : (logical w n i).natAbs ≤ 16384 := by
        have := logical_range hw n i
        omega
      refine Nat.le_trans (Int.natAbs_add_le _ _) ?_
      rw [Int.natAbs_mul]
      exact Nat.add_le_add (cap _) (Nat.mul_le_mul_left _ (cap _))

private theorem congruent {x y : Int} (eq : Slot.embedE4 x = Slot.embedE4 y) :
    x % (P60 : Int) = y % (P60 : Int) := by
  apply Int.emod_eq_emod_iff_emod_sub_eq_zero.mpr
  apply Slot.residueE4
  unfold Slot.embedE4 at *
  grind only

private theorem lift_residual {x y : Int} (eq : Slot.embedE4 x = Slot.embedE4 y)
    (small : (x-y).natAbs < P60) : x = y :=
  Int.sub_eq_zero.mp (Int.eq_zero_of_dvd_of_natAbs_lt_natAbs
    (Int.dvd_of_emod_eq_zero (Int.emod_eq_emod_iff_emod_sub_eq_zero.mp (congruent eq))) small)

private theorem entry_bound (j : TensorBin1) (r : Fin BIN1_R) (i : Nat) :
    (j.entry r i).natAbs ≤ 1 := by
  have factor (b : Bool × Bool) : ((b.1.toNat : Int) - b.2.toNat).natAbs ≤ 1 := by
    obtain ⟨a,b⟩ := b
    cases a <;> cases b <;> decide
  unfold TensorBin1.entry
  dsimp only
  rw [Int.natAbs_mul, Int.natAbs_mul]
  exact Nat.mul_le_mul (Nat.mul_le_mul (factor _) (factor _)) (factor _)

theorem Segments.tensor_bound (s : Segments K) (hw : Ranged w)
    (j : TensorBin1) (r : Fin BIN1_R) (n : Nat) :
    (ip n (j.entry r) (s.z w)).natAbs ≤ n * s.zCap := by
  unfold ip
  induction n with
  | zero => simp [sumR]
  | succ n ih =>
    rw [sumR, Nat.succ_mul]
    refine Nat.le_trans (Int.natAbs_add_le _ _) (Nat.add_le_add ih ?_)
    rw [Int.natAbs_mul]
    exact Nat.le_trans (Nat.mul_le_mul (entry_bound j r n) (s.z_bound hw n))
      (by simp)

private theorem sum_bound {n B : Nat} (f : Fin n → Int) (hf : ∀ i, (f i).natAbs ≤ B) :
    (finSum f).natAbs ≤ n * B := by
  induction n with
  | zero => simp [finSum]
  | succ n ih =>
    rw [finSum, Nat.succ_mul]
    exact Nat.le_trans (Int.natAbs_add_le _ _) (Nat.add_le_add (ih _ (fun i => hf _)) (hf _))

private theorem lift_tensor (s : Segments K) (hw : Ranged w) (j : TensorBin1)
    (r : Fin BIN1_R) (rhs : Int) (bound : rhs.natAbs ≤ 1024 * (16793600 * 127))
    (eq : Slot.embedE4 (ip (2^j.logM) (j.entry r) (s.z w)) = Slot.embedE4 rhs) :
    ip (2^j.logM) (j.entry r) (s.z w) = rhs := by
  apply lift_residual eq
  have width : 2^j.logM ≤ 2^38 := Nat.pow_le_pow_right (by decide) j.limit
  have cap : s.zCap ≤ 2981888 := by unfold Segments.zCap; split <;> decide
  exact Nat.lt_of_le_of_lt (Nat.le_trans (Int.natAbs_sub_le _ _)
    (Nat.add_le_add (Nat.le_trans (s.tensor_bound hw j r _) (Nat.mul_le_mul width cap)) bound))
      (by decide +kernel)

/-- V5 for any response index and any admissible challenge column.
The Y view and Z view can be different ranged openings. -/
theorem Segments.lift_v5 (s : Segments K) {u : Blocks m} (hu : Ranged u) (hw : Ranged w)
    (j : TensorBin1) (r : Fin BIN1_R) (α : Fin K → Int)
    (cols : K ≤ 1024) (challenge : ∀ a, (α a).natAbs ≤ 127)
    (eq : Slot.embedE4 (ip (2^j.logM) (j.entry r) (s.z w)) =
      Slot.embedE4 (finSum fun a => s.projection u a r * α a)) :
    ip (2^j.logM) (j.entry r) (s.z w) = finSum fun a => s.projection u a r * α a := by
  apply lift_tensor s hw j r _ _ eq
  refine Nat.le_trans (sum_bound _ ?_) (Nat.mul_le_mul_right _ cols)
  intro a
  rw [Int.natAbs_mul]
  have := s.projection_range hu a r
  exact Nat.mul_le_mul (by omega) (challenge a)

private theorem tensor_cast (n : Nat) (x y : Wires) :
    Spliff.total n (fun i => Slot.embedE4 (x i) * Slot.embedE4 (y i)) =
      Slot.embedE4 (ip n x y) := by
  unfold Slot.embedE4 ip
  induction n with
  | zero => exact Ring.intCast_zero.symm
  | succ n ih => rw [Spliff.total, ih, sumR, Ring.intCast_add, Ring.intCast_mul]

private theorem column_cast {n : Nat} (z : Fin n → Int) (f : Nat → Slot.E4)
    (eq : ∀ i : Fin n, f i.val = Slot.embedE4 (z i)) :
    Spliff.total n f = Slot.embedE4 (finSum z) := by
  induction n with
  | zero => exact Ring.intCast_zero.symm
  | succ n ih =>
    rw [Spliff.total, finSum, ih _ (fun i => eq ⟨i.val,Nat.lt_succ_of_lt i.isLt⟩),
      eq ⟨n,Nat.lt_succ_self n⟩]
    exact (Ring.intCast_add _ _).symm

/-- V5 written as two sums of products in E4. -/
theorem Segments.lift_v5_e4 (s : Segments K) {u : Blocks m} (hu : Ranged u) (hw : Ranged w)
    (j : TensorBin1) (r : Fin BIN1_R) (α : Fin K → Int)
    (cols : K ≤ 1024) (challenge : ∀ a, (α a).natAbs ≤ 127)
    (eq : Spliff.total (2^j.logM) (fun i => Slot.embedE4 (j.entry r i) * Slot.embedE4 (s.z w i)) =
      Spliff.total K (fun i => if h : i < K then
        Slot.embedE4 (s.projection u ⟨i,h⟩ r) * Slot.embedE4 (α ⟨i,h⟩) else 0)) :
    ip (2^j.logM) (j.entry r) (s.z w) = finSum fun a => s.projection u a r * α a := by
  apply s.lift_v5 hu hw j r α cols challenge
  rw [tensor_cast] at eq
  refine eq.trans (column_cast _ _ ?_)
  intro i
  rw [dite_eq_left i.isLt]
  exact (Ring.intCast_mul _ _).symm

theorem Segments.lift_selector_v5 (s : Segments K) {u : Blocks m} (hu : Ranged u)
    (hw : Ranged w) (j : TensorBin1) (r : Fin BIN1_R) (a : Fin K)
    (eq : Slot.embedE4 (ip (2^j.logM) (j.entry r) (s.z w)) =
      Slot.embedE4 (s.projection u a r)) :
    ip (2^j.logM) (j.entry r) (s.z w) = s.projection u a r := by
  apply lift_tensor s hw j r _ _ eq
  have := s.projection_range hu a r
  omega

/-! ### Selector Gram and port checks -/

private theorem dot_bounds (xs ys : List Int) (hx : ∀ x ∈ xs, Bit x) (hy : ∀ y ∈ ys, Bit y) :
    0 ≤ listDot xs ys ∧ listDot xs ys ≤ (xs.length : Int) := by
  induction xs generalizing ys with
  | nil => simp [listDot]
  | cons x xs ih =>
    cases ys with
    | nil => simp [listDot]; omega
    | cons y ys =>
      rw [List.forall_mem_cons] at hx hy
      have := ih ys hx.2 hy.2
      rw [listDot, List.length_cons]
      rcases hx.1 with rfl | rfl <;> rcases hy.1 with rfl | rfl <;> simp only
        [Int.zero_mul, Int.one_mul] <;> omega

private theorem dot_self (xs : List Int) : listDot xs xs = sqNorm xs := by
  induction xs <;> simp [listDot, sqNorm, *]

/-- Comparing the two field equations eliminates the unbounded diagonal.
The defect is even, so the strict limit is twice the odd field modulus. -/
theorem selector_bits (xs : List Int) (g : Int)
    (v6 : Slot.embedE4 g = Slot.embedE4 xs.sum)
    (v7 : Slot.embedE4 (listDot xs xs) = Slot.embedE4 g)
    (room : sumBoolDefect xs < 2 * (P60 : Int)) :
    ∀ x ∈ xs, Bit x := by
  apply (Defect.mod_p60_zero_iff xs room).mp
  rw [sumBoolDefect_eq_sqNorm_sub_sum, ← dot_self]
  exact Int.emod_eq_emod_iff_emod_sub_eq_zero.mp (congruent (v7.trans v6))

/-- A 60-bit word is not necessarily canonical. Only G changes under
this interpretation of the opened header. -/
def Segments.canonicalReadout (s : Segments K) (v : Rewinds K m) : Openings K :=
  { s.readout v with G := fun a b => s.gram (v none) a b % (P60 : Int) }

open Spliff.Srel (TableSpec SparseRow Wire)

/-- Sum of absolute coefficients including the encoded shift. -/
def formWeight (b : Bool) : List (Wire × Int8) → Nat
  | [] => 0
  | (id,k) :: ts =>
    (k.toInt * (2 : Int)^(if b then id >>> 24 else 0)).natAbs + formWeight b ts

private theorem form_bound {u : Wires} {B : Nat} (b : Bool) (ts : List (Wire × Int8))
    (hu : ∀ t ∈ ts, (u (if b then t.1 % 2^24 else t.1)).natAbs ≤ B) :
    (form u b ts).natAbs ≤ formWeight b ts * B := by
  induction ts with
  | nil => simp [form, formWeight]
  | cons t ts ih =>
    obtain ⟨id,k⟩ := t
    rw [List.forall_mem_cons] at hu
    rw [form, formWeight, Nat.add_mul]
    refine Nat.le_trans (Int.natAbs_add_le _ _) (Nat.add_le_add ?_ (ih hu.2))
    rw [Int.natAbs_mul]
    exact Nat.mul_le_mul_left _ hu.1

def LinearRoom (t : TableSpec) : Prop :=
  ∀ g ∈ t.constraints.toList, g.kind = .linear ∨ g.kind = .weighted →
    formWeight (g.kind == .weighted) g.terms.toList < P60

structure FieldPorts (t : TableSpec) (pub : Nat → Bool) (u : Wires) : Prop where
  zero : Slot.embedE4 (u 0) = Slot.embedE4 0
  one : Slot.embedE4 (u 1) = Slot.embedE4 1
  inputs : ∀ i, i < t.publicTies → Slot.embedE4 (u (2+i)) = Slot.embedE4 (pub i).toNat
  chunks : ∀ c ∈ t.onehotChunks.toList, Slot.embedE4 (chunkSum u c) = Slot.embedE4 (u 1)
  linear : ∀ g ∈ t.constraints.toList, g.kind = .linear ∨ g.kind = .weighted →
    Slot.embedE4 (output u g) = Slot.embedE4 0

private theorem lift_bit {x y : Int} (hx : Bit x) (hy : Bit y)
    (eq : Slot.embedE4 x = Slot.embedE4 y) : x = y :=
  lift_residual eq (by rcases hx with rfl | rfl <;> rcases hy with rfl | rfl <;> decide +kernel)

theorem FieldPorts.lift {t : TableSpec} {pub : Nat → Bool} {u : Wires}
    (f : FieldPorts t pub u) (layout : Layout t u) (room : LinearRoom t)
    (bits : ∀ i, i < t.numWires → Bit (u i)) : Ports t pub u := by
  have size := layout.1
  refine ⟨lift_bit (bits 0 (by omega)) (.inl rfl) f.zero,
    lift_bit (bits 1 (by omega)) (.inr rfl) f.one,
    fun i hi => lift_bit (bits _ (by omega)) (by cases pub i <;> decide) (f.inputs i hi), ?_, ?_⟩
  · intro c hc
    obtain ⟨log, inside⟩ := layout.2.1 c hc
    have width : 2^c.logWidth.toNat ≤ 2^29 :=
      Nat.pow_le_pow_right (by decide) (UInt8.le_iff_toNat_le.mp log)
    have vals : ∀ x ∈ (List.finRange _).map (chunk u c), Bit x := by
      intro x hx
      obtain ⟨j,_,rfl⟩ := List.mem_map.mp hx
      exact bits _ (Nat.lt_of_lt_of_le (Nat.add_lt_add_left j.isLt _) inside)
    have bound := PositiveConeGram.Gates.Srel.sum_bits_bounds _ vals
    rw [List.length_map, List.length_finRange] at bound
    have unit := bits 1 (by omega)
    apply Int.sub_eq_zero.mpr
    apply lift_residual (f.chunks c hc)
    unfold Bit at unit
    unfold chunkSum P60
    omega
  · intro g hg kind
    have hb := (layout.2.2 g hg).1
    have cap := form_bound (u := u) (B := 1) (g.kind == .weighted) g.terms.toList (by
      intro a ha
      have b := bits (if g.kind == .weighted then a.1 % 2^24 else a.1)
        (by simpa [decode] using (hb a ha).2)
      rcases b with b | b <;> rw [b] <;> decide)
    apply lift_residual (f.linear g hg kind)
    rw [Int.sub_zero]
    rw [Nat.mul_one] at cap
    exact Nat.lt_of_le_of_lt cap (room g hg kind)

/-- Unbatched E4 equalities on **raw** readouts. Pairwise selector
evidence is required, in addition to the diagonal equations. -/
structure FieldBasisChecks (panels : List (Panel K)) (j : TensorBin1) (o : Openings K) : Prop where
  layout : ∀ p ∈ panels, ∀ a, Layout p.table (localWires p (o.Z a))
  v5 : ∀ a r, Slot.embedE4 (ip (2^j.logM) (j.entry r) (o.Z a)) = Slot.embedE4 (o.Y a r)
  v6 : ∀ a, Slot.embedE4 (o.G a a) = Slot.embedE4 (V panels (o.Z a)).sum
  v7 : ∀ a b, Slot.embedE4 (listDot (V panels (o.Z a)) (V panels (o.Z b))) =
    Slot.embedE4 (o.G a b)
  v8 : ∀ p ∈ panels, ∀ a : Fin K, let u := localWires p (o.Z a)
    if a.val < p.active then FieldPorts p.table (p.publicBits a) u
    else Slot.embedE4 (u 1) = Slot.embedE4 0

variable {panels : List (Panel K)} {j : TensorBin1} {v : Rewinds K m}

theorem Segments.lift_basis (s : Segments K) (range : ∀ a, Ranged (v a))
    (checks : FieldBasisChecks panels j (s.readout v))
    (linear : ∀ p ∈ panels, LinearRoom p.table)
    (rows : ∀ a, (V panels ((s.readout v).Z a)).length < P60)
    (room : ∀ a, sumBoolDefect (V panels ((s.readout v).Z a)) < 2 * (P60 : Int)) :
    BasisChecks panels j (s.canonicalReadout v) := by
  let col (a : Fin K) := V panels ((s.readout v).Z a)
  have all (a) : ∀ x ∈ col a, Bit x :=
    selector_bits _ _ (checks.v6 a) (checks.v7 a a) (room a)
  have size (a) : (col a).length < P60 := rows a
  refine ⟨checks.layout, fun a r =>
    s.lift_selector_v5 (range none) (range (some a)) j r a (checks.v5 a r), ?_, ?_, ?_⟩
  · intro a
    have h := congruent (checks.v6 a)
    have b := PositiveConeGram.Gates.Srel.sum_bits_bounds _ (all a)
    exact h.trans (Int.emod_eq_of_lt b.1 (Int.lt_of_le_of_lt b.2 (Int.ofNat_lt.mpr (size a))))
  · intro a b
    have h := congruent (checks.v7 a b)
    have d := dot_bounds _ _ (all a) (all b)
    exact (Int.emod_eq_of_lt d.1 (Int.lt_of_le_of_lt d.2 (Int.ofNat_lt.mpr (size a)))).symm.trans h
  · intro p hp a
    let u := localWires p ((s.readout v).Z a)
    have phys (i) (hi : i < p.table.numWires) : Bit (u i) :=
      all a _ (List.mem_flatMap.mpr ⟨p,hp,List.mem_append_left _ (List.mem_flatMap.mpr
        ⟨i,List.mem_range.mpr hi, by cases p.complements <;> exact .head _⟩)⟩)
    have ports := checks.v8 p hp a
    dsimp only at ports ⊢
    split
    · rename_i active
      rw [ite_eq_left active] at ports
      exact ports.lift (checks.layout p hp a) (linear p hp) phys
    · rename_i inactive
      rw [ite_eq_right inactive] at ports
      have size := (checks.layout p hp a).1
      exact lift_bit (phys 1 (by omega)) (.inl rfl) ports

/-! ### A sufficient budget using only public row shapes

Charge each nonlinear form at most L times the physical Z cap. This
includes both product factors. The final XOR row can use up to four
such charges. Linear and weighted constraints do not occur in V.
-/

def NonlinearRoom (L : Nat) (g : SparseRow) : Prop :=
  (g.kind ≠ .linear → g.kind ≠ .weighted → formWeight false g.terms.toList ≤ L) ∧
  ∀ a b, g.kind = .bilinearProduct a b →
    formWeight false a.toList ≤ L ∧ formWeight false b.toList ≤ L

private theorem virtual_bound {u : Wires} {B L : Nat} (hu : ∀ i, (u i).natAbs ≤ B)
    (pos : 1 ≤ L) (g : SparseRow) (room : NonlinearRoom L g)
    (x : Int) (hx : x ∈ virtual u g) : x.natAbs ≤ 4 * (L * B) := by
  have phys (i) := Nat.le_trans (hu i) (Nat.le_mul_of_pos_left B pos)
  have cap (ts) (ht : formWeight false ts ≤ L) : (form u false ts).natAbs ≤ L * B :=
    Nat.le_trans (form_bound _ _ (fun _ _ => hu _)) (Nat.mul_le_mul_right _ ht)
  have factors (ts) (ht : formWeight false ts ≤ L) (h : x ∈ factorChecks u ts) :
      x.natAbs ≤ L * B := by
    unfold factorChecks at h
    split at h
    · contradiction
    · rw [List.mem_singleton] at h
      exact h.symm ▸ cap ts ht
  have zcap (hn : g.kind ≠ .linear) (hw : g.kind ≠ .weighted)
      (hy : (g.kind == .weighted) = false) : (output u g).natAbs ≤ L * B := by
    rw [output, hy]
    exact cap _ (room.1 hn hw)
  unfold virtual at hx
  cases e : g.kind <;> rw [e] at hx <;> dsimp only at hx
  · contradiction
  · rename_i a b
    have ha := phys a
    have hb := phys b
    have hz := zcap (by simp [e]) (by simp [e]) (by rw [e]; rfl)
    simp at hx
    rcases hx with rfl | rfl <;> omega
  · have hz := zcap (by simp [e]) (by simp [e]) (by rw [e]; rfl)
    simp at hx
    subst x
    omega
  · contradiction
  · rename_i a b
    obtain ⟨sa,sb⟩ := room.2 a b e
    have ha := cap _ sa
    have hb := cap _ sb
    have hz := zcap (by simp [e]) (by simp [e]) (by rw [e]; rfl)
    simp only [List.mem_append, List.mem_singleton] at hx
    rcases hx with ((h | h) | h) | h
    · have := factors _ sa h
      omega
    · have := factors _ sb h
      omega
    · split at h
      · contradiction
      · simp at h
        subst x
        omega
    · subst x
      omega

theorem Segments.expanded_bound (s : Segments K) (hw : Ranged w) {L : Nat}
    (pos : 1 ≤ L) (weights : ∀ p ∈ panels, ∀ g ∈ p.table.constraints.toList, NonlinearRoom L g)
    (x : Int) (hx : x ∈ V panels (s.z w)) : x.natAbs ≤ 4 * (L * s.zCap) := by
  obtain ⟨p,hp,mem⟩ := List.mem_flatMap.mp hx
  have phys (i) : (localWires p (s.z w) i).natAbs ≤ s.zCap := s.z_bound hw _
  rcases List.mem_append.mp mem with h | h
  · obtain ⟨i,_,hi⟩ := List.mem_flatMap.mp h
    have := Nat.le_trans (phys i) (Nat.le_mul_of_pos_left _ pos)
    have := Nat.le_trans (phys 1) (Nat.le_mul_of_pos_left _ pos)
    unfold physicalRows at hi
    split at hi <;> simp only [List.mem_cons, List.not_mem_nil, or_false] at hi
    · rcases hi with rfl | rfl <;> omega
    · subst x
      omega
  · obtain ⟨g,hg,hx⟩ := List.mem_flatMap.mp h
    exact virtual_bound phys pos g (weights p hp g hg) x hx

private theorem virtual_length (u v : Wires) (g : SparseRow) :
    (virtual u g).length = (virtual v g).length := by
  unfold virtual
  cases g.kind <;> simp only [factorChecks, List.length_append, List.length_cons, List.length_nil]
  split <;> split <;> split <;> rfl

theorem expanded_length (panels : List (Panel K)) (u v : Wires) :
    (V panels u).length = (V panels v).length := by
  have len (p : Panel K) :
      (cone p.table (localWires p u) p.complements).length =
      (cone p.table (localWires p v) p.complements).length := by
    simp only [cone, List.length_append, List.length_flatMap]
    congr 1
    · cases p.complements <;> simp [physicalRows]
    · simp only [virtual_length (localWires p u) (localWires p v)]
  simp only [V, List.length_flatMap, len]

/-- The shape guard is sufficient before Booleanity. It is stronger than
the deployed Boolean-row weight guard and must be checked separately. -/
theorem Segments.lift_basis_of_shape (s : Segments K) (range : ∀ a, Ranged (v a))
    (checks : FieldBasisChecks panels j (s.readout v))
    (linear : ∀ p ∈ panels, LinearRoom p.table)
    {L : Nat} (pos : 1 ≤ L)
    (weights : ∀ p ∈ panels, ∀ g ∈ p.table.constraints.toList, NonlinearRoom L g)
    (budget : let B := 4 * (L * s.zCap)
      (V panels (fun _ => 0)).length * (B * (B+1)) < 2 * P60) :
    BasisChecks panels j (s.canonicalReadout v) := by
  let B := 4 * (L * s.zCap)
  have cap (u : Wires) : (V panels u).length * (B * (B+1)) < 2 * P60 := by
    rw [expanded_length panels u (fun _ => 0)]
    exact budget
  apply s.lift_basis range checks linear
  · intro a
    have one : 1 ≤ s.zCap := by unfold Segments.zCap; split <;> decide
    have b : 1 ≤ B := Nat.mul_le_mul (by decide : 1 ≤ 4) (Nat.mul_le_mul pos one)
    have two : 2 ≤ B * (B+1) := Nat.mul_le_mul b (by omega : 2 ≤ B+1)
    have h := Nat.lt_of_le_of_lt (Nat.mul_le_mul_left _ two) (cap ((s.readout v).Z a))
    omega
  · intro a
    have small := (Defect.uniform_cap_iff _ _ _).mpr (cap ((s.readout v).Z a)) _ rfl
      (s.expanded_bound (range (some a)) pos weights)
    rw [Int.natCast_mul] at small
    exact small

/-- A concrete sufficient shape for B4 at every K and for PM60 up to
K = 128. The limit counts expanded rows, including complements. -/
theorem Segments.single_plane_budget (s : Segments K)
    (mode : s.b4 = true ∨ K ≤ 128)
    (rows : (V panels (fun _ => 0)).length ≤ 2^24) :
    let B := 4 * (4 * s.zCap)
    (V panels (fun _ => 0)).length * (B * (B+1)) < 2 * P60 := by
  have cap : s.zCap = 16384 := by
    rcases mode with h | h <;> simp [Segments.zCap, zPlanes, h]
  rw [cap]
  exact Nat.lt_of_le_of_lt (Nat.mul_le_mul_right _ rows) (by decide +kernel)

open Spliff.PaperProofs Spliff.SinterVerifier.Splf60V2
open PositiveConeGram.Extraction

/-- Compose the field lifts with the full-width fork interface. Range
and common-view transport are proved from binding. The selector rewinds,
unbatched field checks on those selectors, and the V4 checks on the fold
tree remain inputs. The integer Gram conclusion uses canonical residues. -/
theorem folded_field_tables_or_collision {tag width B depth n b : Nat}
    {A : Matrix} {term : Fin (profileRank tag) → Fin width → R60}
    (r : FoldedSplf60V2Receipt K m tag width B depth A term)
    {key : Key} {α : Fin K → Int}
    (sign : ∀ a, SignCheck (r.W a)) (common : r.layout.common r.G)
    (checks : FieldBasisChecks panels j (r.layout.readout r.G))
    (v4 : FoldCheck r.layout.id key n b (r.layout.readout r.Z) α (r.layout.z (r.Z none)))
    (linear : ∀ p ∈ panels, LinearRoom p.table)
    {L : Nat} (pos : 1 ≤ L)
    (weights : ∀ p ∈ panels, ∀ g ∈ p.table.constraints.toList, NonlinearRoom L g)
    (budget : let C := 4 * (L * r.layout.zCap)
      (V panels (fun _ => 0)).length * (C * (C+1)) < 2 * P60) :
    ((∀ a, Opens A (r.roots a) (r.W a) ∧ Ranged (r.W a)) ∧ r.layout.common r.W ∧
      TablesValid panels (r.layout.readout r.W).Z ∧
      (∀ a b, r.layout.gram (r.W none) a b % (P60 : Int) =
        listDot (V panels ((r.layout.readout r.W).Z a)) (V panels ((r.layout.readout r.W).Z b))) ∧
      (∀ a row, r.layout.projection (r.W none) a row =
        ip (2^j.logM) (j.entry row) ((r.layout.readout r.W).Z a)) ∧
      ∀ i, i < n → r.layout.z (r.W none) i = mix (r.layout.readout r.W).Z α i) ∨
    Nonempty (Collision A tag width B term) ∨
    Nonempty (WholeSystemMsisCollision r.layout.id key n) := by
  by_cases col : Nonempty (Collision A tag width B term)
  · exact .inr (.inl col)
  have root (a) := (r.rangeFork a).extract
  have gram : r.G = r.W :=
    funext fun a => ((root a).2.resolve_right col) _ (r.gramFork a).extract.1
  have fold : r.Z = r.W :=
    funext fun a => ((root a).2.resolve_right col) _ (r.foldFork a).extract.1
  rw [gram] at checks common
  rw [fold] at v4
  have opened (a) : Opens A (r.roots a) (r.W a) := (root a).1
  have range (a) : Ranged (r.W a) :=
    fun u i k => narrow_range (planes (r.W a) u i k)
      (fun _ _ => (opened a).1 u i _) (sign a u i k)
  obtain ⟨tables, dots, proj⟩ := basis_extraction
    (r.layout.lift_basis_of_shape range checks linear pos weights budget)
  rcases fold_consistency v4 with same | collision
  · exact .inl ⟨fun a => ⟨opened a, range a⟩, common, tables, dots, proj, same⟩
  · exact .inr (.inr collision)

end Spliff.WholeSystemSecurity.Radix

open PositiveConeGram.AxiomAudit in
#assert_std_axioms
  Spliff.WholeSystemSecurity.Radix.Segments.projection_range
  Spliff.WholeSystemSecurity.Radix.Segments.projection_attainable
  Spliff.WholeSystemSecurity.Radix.Segments.gram_range
  Spliff.WholeSystemSecurity.Radix.Segments.z_bound
  Spliff.WholeSystemSecurity.Radix.Segments.lift_v5_e4
  Spliff.WholeSystemSecurity.Radix.Segments.lift_basis_of_shape
  Spliff.WholeSystemSecurity.Radix.Segments.single_plane_budget
  Spliff.WholeSystemSecurity.Radix.folded_field_tables_or_collision
