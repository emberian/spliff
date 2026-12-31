import Spliff.PrivateFixture

/-!
# Two private assignments for one linked statement

Each table can choose its own secret before the copy check. The two
equal choices work. Opposite choices pass all the local basis checks
but disagree on the private bit of the last row.
-/

namespace Spliff.WholeSystemSecurity.PrivateFixture.Witness

open Srel Folded Table PositiveConeGram.Gates PositiveConeGram.SchwartzZippel

set_option autoImplicit false
set_option maxRecDepth 4096

/-- 258 public bits, packed continuously across the table boundary.
The first bit of the second table is bit 1 of byte 16. -/
def publicBytes : ByteArray :=
  ⟨(List.replicate 16 (0xaa : UInt8) ++ [0x54] ++ List.replicate 15 0x55 ++ [1]).toArray⟩

/-- The application trailer has an empty payload and two little-endian counts. -/
def stmt : ByteArray :=
  publicBytes ++ appHeaderBytes ++ ByteArray.mk #[23,0,0,0] ++ bundle.name.toUTF8 ++
    ByteArray.mk #[0,0,0,0,0,0,0,0] ++ encodeRowsLe64 #[129,129]

def outputs := readStmtBit stmt

theorem framed : verifyStatementTrailer bundle #[129,129] stmt = true := by decide +kernel

theorem schedule : ∀ t : Bool, ∀ r : Fin 129,
    outputs (t.toNat * 129 + r.val) = (r.val % 2 == 1) := by
  decide +kernel

/-- The two private hints multiply to the public result.
Inactive rows have no constant one and no nonzero hint. -/
def row (active out secret : Bool) : Wires
  | 1 => active.toNat
  | 2 => (active && out).toNat
  | 3 => (active && (out || secret)).toNat
  | 4 => (active && (out || !secret)).toNat
  | _ => 0

theorem product : ∀ live out s : Bool,
    row live out s 2 = row live out s 3 * row live out s 4 := by decide

/-- Four 64-coefficient blocks, with five physical wires per block. -/
def matrix (pub : Nat → Bool) (secrets : Bool → Bool) : Columns := fun a i =>
  let t := decide (128 ≤ i)
  let p := panel pub t (i % 128 / 64)
  if i < 256 then row (decide (a.val < p.active)) (p.publicBits a 0) (secrets t) (i % 64)
  else 0

theorem physical (pub : Nat → Bool) (secrets : Bool → Bool)
    (t : Bool) (q : Nat) (hq : q < 2) (a : Fin 128) (i : Nat) (hi : i < 5) :
    let p := panel pub t q
    localWires p (matrix pub secrets a) i =
      row (decide (a.val < p.active)) (p.publicBits a 0) (secrets t) i := by
  let n := (panel pub t q).base + i
  have idx : decide (128 ≤ n) = t ∧ n % 128 / 64 = q ∧ n % 64 = i ∧ n < 256 := by
    cases t <;> simp [n,panel] <;> omega
  intro p
  change matrix pub secrets a n = _
  simp only [matrix,idx.1,idx.2.1,idx.2.2.1,idx.2.2.2,↓reduceIte]
  rfl

private theorem shape (t : Bool) (w : Wires) : Layout (table t) w := by
  simp [Layout,table,TermsInBounds,decode]

private theorem cone_bits (t live out s : Bool) (w : Wires)
    (eq : ∀ i, i < 5 → w i = row live out s i) :
    ∀ x ∈ cone (table t) w true, Bit x := by
  have same : cone (table t) w true = cone (table t) (row live out s) true := by
    let z : Wires → Int := fun v => 1 * 2^0 * v 2 + 0
    let rows : Wires → List Int := fun v =>
      [v 0,v 1-v 0,v 1,v 1-v 1,v 2,v 1-v 2,v 3,v 1-v 3,v 4,v 1-v 4,z v,v 3+v 4-2*z v]
    change rows w = rows (row live out s)
    simp only [rows,z,eq 0 (by decide),eq 1 (by decide),eq 2 (by decide),
      eq 3 (by decide),eq 4 (by decide)]
  have all : ∀ a b c d : Bool,
      (cone (table a) (row b c d) true).all (fun x => decide (x = 0 ∨ x = 1)) = true :=
    by decide +kernel
  rw [same]
  exact fun x hx => of_decide_eq_true (List.all_eq_true.mp (all t live out s) x hx)

private theorem diagonal (xs : List Int) (bits : ∀ x ∈ xs, Bit x) :
    listDot xs xs = xs.sum := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    have sq : x*x = x := by rcases bits x (.head _) with h | h <;> rw [h] <;> decide
    rw [listDot, sq, ih (fun y hy => bits y (.tail _ hy)), List.sum_cons]

/-- C is supplied separately because the basis predicate reads only Y, G
and Z. Compute all three from the same padded matrix and tensor. -/
def openings (pub : Nat → Bool) (secrets : Bool → Bool) (j : TensorBin1) (C : Columns) :
    Openings 128 :=
  let Z := matrix pub secrets
  ⟨C, fun a r => ip (2^j.logM) (j.entry r) (Z a),
    fun a b => listDot (V (panels pub) (Z a)) (V (panels pub) (Z b)), Z⟩

theorem basis (pub : Nat → Bool) (secrets : Bool → Bool) (j : TensorBin1) (C : Columns) :
    BasisChecks (panels pub) j (openings pub secrets j C) := by
  constructor
  · intro p hp a
    obtain ⟨t,_,hp⟩ := List.mem_flatMap.mp hp
    obtain ⟨q,_,rfl⟩ := List.mem_map.mp hp
    exact shape t _
  · intros; rfl
  · intro a
    apply diagonal
    intro x hx
    obtain ⟨p,hp,hx⟩ := List.mem_flatMap.mp hx
    obtain ⟨t,_,hp⟩ := List.mem_flatMap.mp hp
    obtain ⟨q,hq,rfl⟩ := List.mem_map.mp hp
    exact cone_bits t _ _ _ _ (physical pub secrets t q (List.mem_range.mp hq) a) x hx
  · intros; rfl
  · intro p hp a
    obtain ⟨t,_,hp⟩ := List.mem_flatMap.mp hp
    obtain ⟨q,hq,rfl⟩ := List.mem_map.mp hp
    have eq := physical pub secrets t q (List.mem_range.mp hq) a
    dsimp only [openings]
    split
    · rename_i ha
      refine ⟨?_,?_,?_,by simp [panel,table],by simp [panel,table]⟩
      · rw [eq 0 (by decide)]; rfl
      · rw [eq 1 (by decide),decide_eq_true ha]; rfl
      · intro i hi
        obtain rfl : i = 0 := by change i < 1 at hi; omega
        rw [eq (2+0) (by decide),decide_eq_true ha]; rfl
    · rename_i ha
      rw [eq 1 (by decide),decide_eq_false ha]; rfl

/-! ## One public statement and two genuinely different witnesses -/

def assignment (s : Bool) := matrix outputs (fun _ => s)

/-- Recover every physical wire of every active Rust fixture row directly
from the padded matrix, including row 128 in the second panel. -/
theorem fixture_row (s t : Bool) (r : Fin 129) (i : Nat) (hi : i < 5) :
    assignment s ⟨r.val % 128, by omega⟩ (64 * (2*t.toNat + r.val / 128) + i) =
      row true (r.val % 2 == 1) s i := by
  let a : Fin 128 := ⟨r.val % 128, by omega⟩
  let p := panel outputs t (r.val / 128)
  have live : a.val < p.active := by
    change r.val % 128 < if r.val / 128 = 0 then 128 else 1
    split <;> omega
  have out : p.publicBits a 0 = (r.val % 2 == 1) := by
    change outputs (t.toNat * 129 + (r.val / 128 * 128 + r.val % 128) + 0) = _
    rw [Nat.add_zero,show r.val / 128 * 128 + r.val % 128 = r.val by omega,schedule]
  change localWires p (matrix outputs (fun _ => s) a) i = _
  rw [physical outputs (fun _ => s) t (r.val / 128) (by omega) a i hi,decide_eq_true live,out]

def honest (key : Key) (seed : ByteArray) (s : Bool) :=
  openings outputs (fun _ => s) (FoldedPrefix.tensor seed 8 (by decide))
    (fun a => key.apply 256 (assignment s a))

theorem copied : ∀ s : Bool, assignment s 0 67 = s.toNat ∧ assignment s 0 195 = s.toNat := by
  decide +kernel

theorem copies (s : Bool) : Copies (assignment s) :=
  (copied s).1.trans (copied s).2.symm

theorem distinct : assignment false ≠ assignment true := by
  intro eq
  have h : assignment false 0 67 = assignment true 0 67 := by rw [eq]
  rw [(copied false).1, (copied true).1] at h
  contradiction

theorem honest_basis (key : Key) (seed : ByteArray) (s : Bool) :
    BasisChecks (panels outputs) (FoldedPrefix.tensor seed 8 (by decide)) (honest key seed s) :=
  basis outputs (fun _ => s) _ _

/-- The same statement, key and tensor seed work for both choices of the
copied private bit. The commitments are recomputed on each assignment. -/
theorem two_witnesses (key : Key) (seed : ByteArray) :
    verifyStatementTrailer bundle #[129,129] stmt = true ∧
    (honest key seed false).Z ≠ (honest key seed true).Z ∧
    ∀ s : Bool, let o := honest key seed s
      BasisChecks (panels (readStmtBit stmt)) (FoldedPrefix.tensor seed 8 (by decide)) o ∧
      TablesValid (panels (readStmtBit stmt)) o.Z ∧ Copies o.Z ∧
      o.Z 0 67 = s.toNat ∧ o.Z 0 195 = s.toNat := by
  refine ⟨framed,distinct,?_⟩
  intro s
  have h := honest_basis key seed s
  exact ⟨h,(basis_extraction h).1,copies s,copied s⟩

/-! ## The product and copy obligations are independent -/

/-- Flip just x on the first row of the false assignment.
The public product stays zero and both private factors are now one. -/
def broken : Columns := fun a i =>
  if a = 0 ∧ i = 3 then 1 else assignment false a i

theorem broken_product :
    Copies broken ∧ broken 0 2 ≠ broken 0 3 * broken 0 4 ∧
    ¬ TablesValid (panels outputs) broken := by
  refine ⟨by unfold Copies; decide +kernel, by decide +kernel, ?_⟩
  intro valid
  let p := panel outputs false 0
  have hp : p ∈ panels outputs := .head _
  have h := valid p hp 0
  dsimp only at h
  rw [ite_eq_left (by decide : (0 : Fin 128).val < p.active)] at h
  let gate : SparseRow := ⟨#[(2,1)], .product 3 4⟩
  have pass := (checkRow_iff_rowSatisfied _ gate).mpr (h.2.2.2.2.2 gate (.head _))
  have fail : checkRow (decode p.table (localWires p (broken 0))) gate = false := by
    unfold p gate
    decide +kernel
  rw [fail] at pass
  contradiction

/-- Opposite secrets still pass the product checks on all 258 live rows. -/
theorem mismatched_copy (j : TensorBin1) (C : Columns) :
    BasisChecks (panels outputs) j (openings outputs id j C) ∧
    TablesValid (panels outputs) (matrix outputs id) ∧ ¬ Copies (matrix outputs id) :=
  ⟨basis outputs id j C,(basis_extraction (basis outputs id j C)).1,
    by unfold Copies; decide +kernel⟩

end Spliff.WholeSystemSecurity.PrivateFixture.Witness
