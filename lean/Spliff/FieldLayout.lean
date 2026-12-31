import Spliff.ReceiptLayout
import Spliff.StageOneLifts

/-!
# Field checks for the two-table PM60 receipt

The generic four-form budget is too large for the split Z in this receipt.
Both tables have only physical wires and their complements. Before testing
Booleanity, V8 already fixes the unit wire in every panel, including inactive
columns. Each complement therefore costs at most one more than a split Z.
-/

namespace Spliff.WholeSystemSecurity.ReceiptLayout
open PositiveConeGram.Gates PositiveConeGram.SchwartzZippel
open Spliff.SingleRingZeroBridge Spliff.UnifiedProtocol Lean.Grind
open Folded Table Radix

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 800000

private theorem no_constraints {pub : Nat → Bool} {p : Panel 1024} (hp : p ∈ panels pub) :
    p.table.constraints.toList = [] := by
  obtain ⟨t,_,hp⟩ := List.mem_flatMap.mp hp
  obtain ⟨i,_,rfl⟩ := List.mem_map.mp hp
  cases t <;> rfl

private theorem pair_length (u : Wires) (xs : List Nat) :
    (xs.flatMap (physicalRows u true)).length = xs.length * 2 := by
  induction xs with
  | nil => rfl
  | cons i xs ih =>
    rw [List.flatMap_cons,List.length_append,ih,List.length_cons]
    change 2 + _ = _
    omega

/-- The three first-table panels and two second-table panels all include
complements, even in full panels. This counts V rows per selector. -/
theorem expanded_rows (pub : Nat → Bool) (x : Wires) :
    (V (panels pub) x).length = 180234 := by
  have count (t : Bool) (i : Nat) :
      (cone (panel pub t i).table (localWires (panel pub t i) x)
        (panel pub t i).complements).length = (table t).numWires * 2 := by
    have empty : (table t).constraints.toList = [] := by cases t <;> rfl
    simp only [panel,cone,empty,List.flatMap_nil,List.append_nil,pair_length,List.length_range]
  have five : panels pub = [panel pub false 0, panel pub false 1, panel pub false 2,
      panel pub true 0, panel pub true 1] := rfl
  simp only [V, five, List.flatMap_cons, List.flatMap_nil, List.length_append, count]
  rfl

private theorem lift_unit {x y : Int} (cap : x.natAbs ≤ 2981888) (hy : Bit y)
    (eq : Slot.embedE4 x = Slot.embedE4 y) : x = y := by
  have zero : Slot.embedE4 (x-y) = 0 := by
    unfold Slot.embedE4 at *
    rw [Int.sub_eq_add_neg, Ring.intCast_add, Ring.intCast_neg, eq]
    grind only
  apply Int.sub_eq_zero.mp
  apply Int.eq_zero_of_dvd_of_natAbs_lt_natAbs (Int.dvd_of_emod_eq_zero (Slot.residueE4 _ zero))
  unfold P60
  rcases hy with rfl | rfl <;> omega

variable {m : Nat} {pub : Nat → Bool} {j : TensorBin1} {v : Rewinds 1024 m}

/-- This uses only range on the selector opening and the unit part of V8.
In particular the cap does not use V6 or V7. -/
theorem split_cone_bound (s : Segments 1024) (pm : s.b4 = false)
    (checks : FieldBasisChecks (panels pub) j (s.readout v))
    (a : Fin 1024) (range : Ranged (v (some a))) :
    ∀ x ∈ V (panels pub) ((s.readout v).Z a), x.natAbs ≤ 2981889 := by
  intro x hx
  obtain ⟨p,hp,hx⟩ := List.mem_flatMap.mp hx
  let u := localWires p ((s.readout v).Z a)
  have cap (i : Nat) : (u i).natAbs ≤ 2981888 := by
    have h := s.z_bound range (p.base+i)
    rw [show s.zCap = 2981888 by rw [Segments.zCap,pm]; rfl] at h
    exact h
  have unit : Bit (u 1) := by
    have test := checks.v8 p hp a
    dsimp only at test
    split at test
    · exact .inr (lift_unit (cap 1) (.inr rfl) test.one)
    · exact .inl (lift_unit (cap 1) (.inl rfl) test)
  simp only [cone, no_constraints hp, List.flatMap_nil, List.append_nil] at hx
  obtain ⟨i,_,hx⟩ := List.mem_flatMap.mp hx
  change x ∈ physicalRows u p.complements i at hx
  have := cap i
  unfold Bit at unit
  unfold physicalRows at hx
  split at hx <;> simp only [List.mem_cons, List.not_mem_nil, or_false] at hx <;> omega

/-- The exact pre-Booleanity defect budget for this shape. -/
theorem split_defect_room (s : Segments 1024) (pm : s.b4 = false)
    (checks : FieldBasisChecks (panels pub) j (s.readout v))
    (a : Fin 1024) (range : Ranged (v (some a))) :
    sumBoolDefect (V (panels pub) ((s.readout v).Z a)) < 2 * (P60 : Int) := by
  have small := (Defect.uniform_cap_iff 180234 2981889 (2 * P60)).mpr
    (by decide +kernel) _ (expanded_rows pub _) (split_cone_bound s pm checks a range)
  rw [Int.natCast_mul] at small
  exact small

private theorem dot_comm (xs ys : List Int) : listDot xs ys = listDot ys xs := by
  induction xs generalizing ys with
  | nil => cases ys <;> rfl
  | cons x xs ih =>
    cases ys with
    | nil => rfl
    | cons y ys => rw [listDot,listDot,ih ys,Int.mul_comm x y]

private theorem panel_layout {p : Panel 1024} (hp : p ∈ panels pub) (u : Wires) :
    Layout p.table u := by
  obtain ⟨t,_,hp⟩ := List.mem_flatMap.mp hp
  obtain ⟨i,_,rfl⟩ := List.mem_map.mp hp
  change Layout (table t) u
  have chunks : (table t).onehotChunks.toList = [] := by cases t <;> rfl
  have empty : (table t).constraints.toList = [] := by cases t <;> rfl
  refine ⟨?_,by simp [chunks],by simp [empty]⟩
  cases t <;> decide +kernel

/-- The raw lower triangle at the physical G addresses suffices. The
other half uses symmetry of both the storage index and the integer dot.
The fixed SREL tables discharge layout for any opened wire values. -/
theorem packed_field_checks (pub : Nat → Bool) (j : TensorBin1) (v : Rewinds 1024 m)
    (r : Fin foldedTau) (b : KeyBlock) :
    let o := (globalSegments b r).readout v
    let g := fun a c => word60 (fun d => logical (v none) (gRing a c d) (triangle a c))
    (∀ a k, Slot.embedE4 (ip (2^j.logM) (j.entry k) (o.Z a)) = Slot.embedE4 (o.Y a k)) →
    (∀ a, Slot.embedE4 (g a a) = Slot.embedE4 (V (panels pub) (o.Z a)).sum) →
    (∀ a c, c.val ≤ a.val →
      Slot.embedE4 (listDot (V (panels pub) (o.Z a)) (V (panels pub) (o.Z c))) =
        Slot.embedE4 (g a c)) →
    (∀ p ∈ panels pub, ∀ a : Fin 1024, let u := localWires p (o.Z a)
      if a.val < p.active then FieldPorts p.table (p.publicBits a) u
      else Slot.embedE4 (u 1) = Slot.embedE4 0) →
    FieldBasisChecks (panels pub) j o := by
  intro o g v5 v6 v7 v8
  refine ⟨fun _ hp _ => panel_layout hp _,v5,v6,?_,v8⟩
  intro a c
  rcases Nat.le_total c.val a.val with h | h
  · exact v7 a c h
  · have symm : g c a = g a c := by
      have t : triangle c a = triangle a c := by
        simp only [triangle,Nat.max_comm c.val a.val,Nat.min_comm c.val a.val]
      simp only [g,gRing,t]
    rw [dot_comm,v7 c a h,symm]
    rfl

/-- A single set of selector checks gives the canonical basis on every
global key view. The block-dependent C projection does not occur in V5–V8. -/
theorem field_basis_block (pub : Nat → Bool) (j : TensorBin1) (v : Rewinds 1024 m)
    (range : ∀ a, Ranged (v a)) (r : Fin foldedTau)
    (checks : FieldBasisChecks (panels pub) j ((globalSegments ⟨false,0,0⟩ r).readout v))
    (b : KeyBlock) :
    BasisChecks (panels pub) j ((globalSegments b r).canonicalReadout v) := by
  let s := globalSegments ⟨false,0,0⟩ r
  have h : BasisChecks (panels pub) j (s.canonicalReadout v) := by
    apply s.lift_basis range checks
    · intro p hp
      simp [LinearRoom,no_constraints hp]
    · intro a
      rw [expanded_rows]
      decide +kernel
    · exact fun a => split_defect_room s rfl checks a (range (some a))
  exact ⟨h.layout,h.v5,h.v6,h.v7,h.v8⟩

theorem field_basis (pub : Nat → Bool) (j : TensorBin1) (v : Rewinds 1024 897)
    (range : ∀ a, Ranged (v a))
    (checks : ∀ r, FieldBasisChecks (panels pub) j ((globalSegments ⟨false,0,0⟩ r).readout v)) :
    ∀ r, BasisChecks (panels pub) j ((globalSegments ⟨false,0,0⟩ r).canonicalReadout v) :=
  fun r => field_basis_block pub j v range r (checks r) _

/-- To interpret the packed 60-bit word itself as an integer Gram entry,
check its upper bound once. Y, G and the Z tensor do not depend on which
key block supplies C, and all responses share the same packed triangle. -/
theorem raw_field_basis (pub : Nat → Bool) (j : TensorBin1) (v : Rewinds 1024 897)
    (range : ∀ a, Ranged (v a))
    (checks : ∀ r, FieldBasisChecks (panels pub) j ((globalSegments ⟨false,0,0⟩ r).readout v))
    (canonical : ∀ a b, (globalSegments ⟨false,0,0⟩ ⟨0,by decide⟩).gram (v none) a b < (P60 : Int)) :
    ∀ r, BasisChecks (panels pub) j ((globalSegments ⟨false,0,0⟩ r).readout v) := by
  intro r
  let s := globalSegments ⟨false,0,0⟩ r
  have eq : s.canonicalReadout v = s.readout v := by
    have same : (fun a b => s.gram (v none) a b % (P60 : Int)) = s.gram (v none) :=
      funext fun a => funext fun b =>
        Int.emod_eq_of_lt (s.gram_range (range none) a b).1 (canonical a b)
    unfold Segments.canonicalReadout
    rw [same]
    rfl
  exact eq ▸ field_basis pub j v range checks r

/-- Mixed receipt soundness with only field checks at the selectors.
The canonical reading changes G alone, leaving the raw V4, V5 and
padding coordinates available to later consumers of the tensor. -/
theorem mixed_field_sound {key : Key} {bound : Nat} (pub : Nat → Bool)
    (α : Fin foldedTau → Fin 1024 → Int) (v : Rewinds 1024 897)
    (j : TensorBin1) (width : j.logM = 19)
    (range : ∀ a, Ranged (v a))
    (pads : ∀ r a, Padded r (v a))
    (checks : ∀ r, ∀ b : KeyBlock, b.Live →
      FoldCheck .pcsUniversal12 key 32768 bound
        ((segments b r).readout v) (α r) ((segments b r).z (v none)))
    (basis : ∀ r, FieldBasisChecks (panels pub) j ((globalSegments ⟨false,0,0⟩ r).readout v)) :
    (∀ r, let s := globalSegments ⟨false,0,0⟩ r
          let o := s.readout v
          TablesValid (panels pub) o.Z ∧
          (∀ a k, o.Y a k = ip (2^19) (j.entry k) (o.Z a)) ∧
          (∀ a b, o.G a b % (P60 : Int) = listDot (V (panels pub) (o.Z a))
            (V (panels pub) (o.Z b))) ∧
          s.z (v none) = mix o.Z (α r)) ∨
    Nonempty (WholeSystemMsisCollision .pcsUniversal12 key 32768) := by
  by_cases col : Nonempty (WholeSystemMsisCollision .pcsUniversal12 key 32768)
  · exact .inr col
  left
  intro r
  obtain ⟨valid,gram,proj⟩ := basis_extraction (field_basis pub j v range basis r)
  rw [width] at proj
  exact ⟨valid,proj,gram,((global_fold_consistency r v (pads r) (checks r)).resolve_right col) _⟩

end Spliff.WholeSystemSecurity.ReceiptLayout

open PositiveConeGram.AxiomAudit in
#assert_std_axioms
  Spliff.WholeSystemSecurity.ReceiptLayout.expanded_rows
  Spliff.WholeSystemSecurity.ReceiptLayout.split_defect_room
  Spliff.WholeSystemSecurity.ReceiptLayout.packed_field_checks
  Spliff.WholeSystemSecurity.ReceiptLayout.field_basis_block
  Spliff.WholeSystemSecurity.ReceiptLayout.raw_field_basis
  Spliff.WholeSystemSecurity.ReceiptLayout.mixed_field_sound
