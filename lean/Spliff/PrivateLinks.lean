import Spliff.PrivateFixture

/-!
# Recover the linked private-product witness

For each selector, the four physical panels begin at slots 0, 64, 128
and 192. The bundle grid uses slots 0, 5, 10 and 15. Restricting each
panel to its five wires preserves the entire cone, including the virtual
product rows and the complement rows of inactive selectors.
-/
namespace Spliff.WholeSystemSecurity.PrivateFixture
open Srel Folded Folded.Bundle Table PositiveConeGram.SchwartzZippel
set_option autoImplicit false
set_option maxHeartbeats 600000

theorem compact_wire (pub : Nat → Bool) (Z : Columns) (t : Bool) (q : Nat) (a : Fin 128)
    (i : Nat) (hi : i < 5) :
    localWires (compact pub t q) (dense Z a) i = localWires (panel pub t q) (Z a) i := by
  change Z a (64 * ((5*(2*t.toNat+q)+i)/5) + (5*(2*t.toNat+q)+i)%5) =
    Z a (64*(2*t.toNat+q) + i)
  apply congrArg (Z a)
  omega

private theorem cone_eq {t : Bool} {u v : Wires} (eq : ∀ i, i < 5 → u i = v i) :
    cone (table t) u true = cone (table t) v true := by
  have bits : (List.range 5).flatMap (physicalRows u true) =
      (List.range 5).flatMap (physicalRows v true) := by
    rw [show List.range 5 = [0,1,2,3,4] by decide]
    simp only [List.flatMap_cons,List.flatMap_nil,physicalRows,eq 0 (by decide),
      eq 1 (by decide),eq 2 (by decide),eq 3 (by decide),eq 4 (by decide)]
  let gate : SparseRow := ⟨#[(2,1)], .product 3 4⟩
  have xy : virtual u gate = virtual v gate := by
    change [1 * 2^0 * u 2 + 0,u 3 + u 4 - 2*(1 * 2^0 * u 2 + 0)] =
      [1 * 2^0 * v 2 + 0,v 3 + v 4 - 2*(1 * 2^0 * v 2 + 0)]
    rw [eq 2 (by decide),eq 3 (by decide),eq 4 (by decide)]
  change (List.range 5).flatMap (physicalRows u true) ++ (virtual u gate ++ []) =
    (List.range 5).flatMap (physicalRows v true) ++ (virtual v gate ++ [])
  rw [bits,xy]

theorem compact_cone (pub : Nat → Bool) (Z : Columns) (a : Fin 128) :
    V (compactPanels pub) (dense Z a) = V (panels pub) (Z a) := by
  have each (t : Bool) (q : Nat) :
      cone (compact pub t q).table (localWires (compact pub t q) (dense Z a))
          (compact pub t q).complements =
        cone (panel pub t q).table (localWires (panel pub t q) (Z a))
          (panel pub t q).complements :=
    cone_eq (t := t) (compact_wire pub Z t q a)
  have full : panels pub =
      [panel pub false 0,panel pub false 1,panel pub true 0,panel pub true 1] := rfl
  have packed : compactPanels pub =
      [compact pub false 0,compact pub false 1,compact pub true 0,compact pub true 1] := rfl
  simp only [V,full,packed,List.flatMap_cons,List.flatMap_nil,each]

/-- The dense view uses the original Gram entries. Its projection is
recomputed for the new numbering, and is used only in bundle extraction. -/
def compactOpening (j : TensorBin1) (o : Openings 128) : Openings 128 :=
  { o with Z := dense o.Z, Y := fun a k => ip (2^j.logM) (j.entry k) (dense o.Z a) }

theorem compact_basis {pub : Nat → Bool} {j : TensorBin1} {o : Openings 128}
    (basis : BasisChecks (panels pub) j o) :
    BasisChecks (compactPanels pub) j (compactOpening j o) := by
  constructor
  · intro p hp a
    obtain ⟨t,_,hp⟩ := List.mem_flatMap.mp hp
    obtain ⟨q,_,rfl⟩ := List.mem_map.mp hp
    simp [Layout,compact,panel,table,TermsInBounds,decode]
  · intros; rfl
  · intro a
    simp only [compactOpening,compact_cone]
    exact basis.v6 a
  · intro a b
    simp only [compactOpening,compact_cone]
    exact basis.v7 a b
  · intro p hp a
    obtain ⟨t,ht,hp⟩ := List.mem_flatMap.mp hp
    obtain ⟨q,hq,rfl⟩ := List.mem_map.mp hp
    have h := basis.v8 (panel pub t q)
      (List.mem_flatMap.mpr ⟨t,ht,List.mem_map.mpr ⟨q,hq,rfl⟩⟩) a
    dsimp only [compactOpening] at *
    change if a.val < (panel pub t q).active then
      Ports (table t) ((panel pub t q).publicBits a) (localWires (compact pub t q) (dense o.Z a))
      else localWires (compact pub t q) (dense o.Z a) 1 = 0
    split
    · rename_i live
      rw [ite_eq_left live] at h
      refine ⟨(compact_wire pub o.Z t q a 0 (by decide)).trans h.zero,
        (compact_wire pub o.Z t q a 1 (by decide)).trans h.one,?_,by simp [table],by simp [table]⟩
      intro i hi
      change i < 1 at hi
      exact (compact_wire pub o.Z t q a (2+i) (by omega)).trans (h.inputs i hi)
    · rename_i dead
      rw [ite_eq_right dead] at h
      exact (compact_wire pub o.Z t q a 1 (by decide)).trans h

private theorem compact_mem {pub : Nat → Bool} {t : Bool} {q : Nat} (hq : q < 2) :
    compact pub t q ∈ compactPanels pub :=
  List.mem_flatMap.mpr ⟨t,by cases t <;> simp,List.mem_map.mpr ⟨q,List.mem_range.mpr hq,rfl⟩⟩

private theorem second_offset (stmt : ByteArray) : (grid stmt).offset 1 = 10 := by
  simp [Grid.offset,Grid.count,Grid.spec,grid,bundle,List.range_succ,table]

theorem aligned (stmt : ByteArray) (framed : verifyStatementTrailer bundle #[129,129] stmt) :
    (grid stmt).Aligned (compactPanels (readStmtBit stmt)) := by
  refine ⟨rfl,of_decide_eq_true rfl,framed,?_,?_⟩
  · intro t ht
    change t < 2 at ht
    have : t = 0 ∨ t = 1 := by omega
    rcases this with rfl | rfl <;> exact of_decide_eq_true rfl
  rintro ⟨t,ht⟩ r hr
  change t < 2 at ht
  have : t = 0 ∨ t = 1 := by omega
  have row : r / 128 * 128 + r % 128 = r := by omega
  rcases this with rfl | rfl <;> change r < 129 at hr
  · refine ⟨compact _ false (r/128),compact_mem (by omega),rfl,?_,?_,?_⟩
    · change 5*(2*0 + r/128) = 0 + r/128*5
      omega
    · change (if r/128 = 0 then 128 else 1) = min 128 (129 - 128*(r/128))
      split <;> omega
    · funext i
      change readStmtBit stmt (0*129+(r/128*128+r%128)+i) = readStmtBit stmt (0+r*1+i)
      rw [row,Nat.mul_one]
  · refine ⟨compact _ true (r/128),compact_mem (by omega),rfl,?_,?_,?_⟩
    · change 5*(2*1 + r/128) = (grid stmt).offset 1 + r/128*5
      rw [second_offset]
      omega
    · change (if r/128 = 0 then 128 else 1) = min 128 (129 - 128*(r/128))
      split <;> omega
    · funext i
      change readStmtBit stmt (1*129+(r/128*128+r%128)+i) = readStmtBit stmt (129+r*1+i)
      rw [row,Nat.mul_one]

theorem supported (stmt : ByteArray) (W : Columns) : (grid stmt).Supported W := by
  constructor
  · intro hw h
    change some _ = some hw at h
    cases Option.some.inj h
    exact ⟨rfl,rfl⟩
  · intro i
    exact Fin.elim0 i
  · intro i
    exact Fin.elim0 i

theorem link_scoped (stmt : ByteArray) (W : Columns) : (grid stmt).Scoped W link := by
  change (grid stmt).CopyFits _ _ 1 1 0 0
  constructor <;> refine ⟨⟨of_decide_eq_true rfl,by decide,of_decide_eq_true rfl⟩,by decide,?_⟩ <;>
    intro i hi <;> obtain rfl : i = 0 := by omega
  all_goals exact of_decide_eq_true rfl

/-- Decode a live row directly against its original tensor address. -/
theorem live_coord {stmt : ByteArray} {Z : Columns}
    (coord : (grid stmt).Coordinates (dense Z)) (t : Bool) (r : Nat) (hr : r < 129)
    (i : Nat) (hi : i < 5) :
    (((grid stmt).row (dense Z) t.toNat r)[i]!.toNat : Int) =
      Z ((grid stmt).col r) (64*(2*t.toNat + r/128) + i) := by
  have ht : t.toNat < (grid stmt).s.tables.size := by cases t <;> exact of_decide_eq_true rfl
  have count : (grid stmt).count t.toNat = 129 := by cases t <;> rfl
  have width : ((grid stmt).spec t.toNat).numWires = 5 := by cases t <;> rfl
  have off : (grid stmt).offset t.toNat = 10*t.toNat := by
    cases t
    · rfl
    · exact second_offset stmt
  rw [coord _ ht _ (by rwa [count]) _ (by rwa [width]),dense,Grid.base,off,width]
  apply congrArg (Z ((grid stmt).col r))
  omega

theorem copy_holds {stmt : ByteArray} {Z : Columns}
    (coord : (grid stmt).Coordinates (dense Z)) (copy : Copies Z) :
    (grid stmt).Holds (dense Z) link := by
  intro i hi
  change i < 1 at hi
  obtain rfl : i = 0 := by omega
  have l := live_coord coord false 128 (by decide) 3 (by decide)
  have r := live_coord coord true 128 (by decide) 3 (by decide)
  have inj (b c : Bool) : (b.toNat : Int) = c.toNat → b = c := by cases b <;> cases c <;> decide
  change ((grid stmt).row (dense Z) 0 128)[3]! = ((grid stmt).row (dense Z) 1 128)[3]!
  exact inj _ _ (l.trans (copy.trans r.symm))

/-- Every recovered private bit remains the very coordinate used in the
nonlinear constraint and in the copy. Framing concerns only statement
bytes and the two row counts. -/
theorem linked_bundle {j : TensorBin1} {o : Openings 128} (stmt : ByteArray)
    (framed : verifyStatementTrailer bundle #[129,129] stmt)
    (basis : BasisChecks (panels (readStmtBit stmt)) j o) (copy : Copies o.Z) :
    (grid stmt).BundleValid (compactPanels (readStmtBit stmt)) (dense o.Z) := by
  have align := aligned stmt framed
  have checks := compact_basis basis
  have valid := (basis_extraction checks).1
  have coord := (grid stmt).coordinates align checks
  refine ⟨align,valid,(grid stmt).rows_hold align valid,coord,(grid stmt).padding align valid,
    supported stmt _,?_⟩
  intro l hl
  change l ∈ [link] at hl
  obtain rfl := List.mem_singleton.mp hl
  exact ⟨link_scoped stmt _,copy_holds coord copy⟩

/-- The recovered factors are bits from the selector tensor, including
the last active row in each table. Only their product is public. -/
theorem private_product {stmt : ByteArray} {Z : Columns}
    (valid : (grid stmt).BundleValid (compactPanels (readStmtBit stmt)) (dense Z))
    (t : Bool) (r : Nat) (hr : r < 129) :
    let x := Z ((grid stmt).col r) (64*(2*t.toNat + r/128) + 3)
    let y := Z ((grid stmt).col r) (64*(2*t.toNat + r/128) + 4)
    Bit x ∧ Bit y ∧ x*y = (readStmtBit stmt (t.toNat*129 + r)).toNat := by
  let g := grid stmt
  let idx : Fin g.s.tables.size := ⟨t.toNat,by cases t <;> exact of_decide_eq_true rfl⟩
  have count : g.count idx.val = 129 := by cases t <;> rfl
  have spec : g.spec idx.val = table t := by cases t <;> rfl
  have row := valid.rows idx r (by rwa [count])
  change Satisfies (g.spec idx.val) (Direct.rowPublic g.s g.active g.stmt idx r)
    (g.row (dense Z) t.toNat r) at row
  rw [spec] at row
  let w := g.row (dense Z) t.toNat r
  have out : w[2]! = readStmtBit stmt (t.toNat*129 + r) := by
    have h := row.2.2.2.1 0 (of_decide_eq_true rfl)
    change w[2]! = Direct.rowPublic g.s g.active g.stmt idx r 0 at h
    rw [h]
    cases t <;> simp [Direct.rowPublic,idx,g,grid,bundle,table,tablePubBitOffset,List.range_succ]
  have product := (row.2.2.2.2.2 ⟨#[(2,1)],.product 3 4⟩ (.head _)).2.2.2
  change (if w[2]! then (1:Int) * 2^0 else 0) + 0 =
    (w[3]!.toNat : Int) * w[4]!.toNat at product
  have bit (b : Bool) : Bit b.toNat := by cases b <;> simp [Bit]
  dsimp only
  rw [← live_coord valid.coordinates t r hr 3 (by decide),
      ← live_coord valid.coordinates t r hr 4 (by decide),← out]
  refine ⟨bit _,bit _,?_⟩
  change (w[3]!.toNat : Int) * w[4]!.toNat = w[2]!.toNat
  rw [← product]
  cases w[2]! <;> decide

end Spliff.WholeSystemSecurity.PrivateFixture
