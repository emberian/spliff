import Spliff.PrivateFixture

/-!
# The two 129-row product tables in W0

Each table uses one packed key with two columns of 64 coefficients. Its
two panels start at distinct ring addresses even though only five wires
of each are live. V4 reads one table at a time, while the tensor reads all
four rings together. Every Z plane belongs to one of the 18 challenges.

The outer commitment uses 4096-column prefixes of the universal key. Pairing
two such digit arrays is only a reindexing for the logical reader. The
individual commitments and their keys are unchanged.
-/

namespace Spliff.WholeSystemSecurity.PrivateLayout
open PrivateFixture Folded Table Radix
open Spliff.UnifiedProtocol Spliff.FastHidingPcs Spliff.SingleRingZeroBridge
open PositiveConeGram.Gates PositiveConeGram.SchwartzZippel

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000

private def ceilDiv (n d : Nat) := (n + d - 1) / d
private def bits (n : Nat) := n.nextPowerOfTwo.log2

/-- Every private fixture constraint is a product. In addition to the
physical rows and their complements, it contributes the output and XOR. -/
def shape (t : Bool) :=
  let spec := table t
  let s := ReceiptLayout.shape 128 129 spec
  { s with cone := s.cone + 2 * spec.constraints.size }

/-- Specialize `with_shapes` to the single cross-table copy, with no
projection ports. Link pads consist of the constant, two per row variable,
the two opened limbs, three extra masks, and the column partials. -/
def withShapes : Option ReceiptLayout.Plan := do
  let k := (min 129 128 : Nat).nextPowerOfTwo
  let a := shape false
  let b := shape true
  let pp := max a.pPad b.pPad
  let wp := max a.wPad b.wPad
  let gamma := V03.pcsRank * V03.gramDigits
  let c := ReceiptLayout.pack [gamma * a.cStride k, gamma * b.cStride k]
  let linkPads := 1 + 2 * bits 129 + 2 + 3 + k
  let cl ← ReceiptLayout.blindedLevels 8 (c.size + ceilDiv linkPads 4)
  let yStride := (BIN1_R / 64).nextPowerOfTwo * k
  let gStride := (ceilDiv (k*(k+1)/2) 64).nextPowerOfTwo
  let gramPads := 7 + 2 * (bits (max a.cone b.cone) + bits pp + bits bundle.tables.size)
  let yg := ReceiptLayout.pack [2*yStride, V03.gramDigits*gStride, ceilDiv gramPads 4]
  let yl ← ReceiptLayout.blindedLevels 8 yg.size
  let planes := zPlanes false k * foldedTau
  let z := ReceiptLayout.pack [planes * a.zStride, planes * b.zStride]
  let low := 2 * V03.pcsRank
  let w0 := ReceiptLayout.pack (cl ++ yl ++ [z.size,low,low,0])
  return ⟨a,b,wp,pp*wp,c,yg,gStride,z,cl,yl,w0⟩

def plan : ReceiptLayout.Plan :=
  { first := ⟨2,2,1,1,1,1,2,12⟩
    second := ⟨2,2,1,1,1,1,2,12⟩
    jPanel := 1, jTable := 2
    c := ⟨[0,8192],14336⟩
    yg := ⟨[0,4096,5120],5125⟩
    gStride := 256
    z := ⟨[0,64],100⟩
    cLevels := [14374,819]
    ygLevels := [5125,819]
    w0 := ⟨[0,22528,16384,23552,24448,24576,24608,0],24632⟩ }

theorem generated : withShapes = some plan ∧
    2 * plan.jTable * 64 = 2^8 ∧ zPlanes false 128 = 1 ∧ foldedTau = 18 ∧
    plan.first.cStride 128 = 128 ∧ plan.second.cStride 128 = 128 := by decide +kernel

/-- Exact compact branch of `pcs::layers::Layer::new`. Emit the logical
data size, digit width and number of images at each level. At the leaf
report the LogUp column width and count. Reject the large-tree branch. -/
def schedule : Nat → Nat → Option (List (Nat × Nat × Nat))
  | 0, _ => none
  | fuel+1, data => do
    let logical := data + ceilDiv (2 * (6 + bits data)) 4
    let size := 8 * logical
    if size ≤ 24576 then
      return [(data, LogUp12.column, LogUp12.columns logical false)]
    let width := Stepped.scheduledWidth size
    let m := ceilDiv size width
    guard (m ≤ 128)
    let masks := 9 + (6 + bits size - 1)*5 + 1
    let blind := ceilDiv (V03.pcsRank * 8 * 60 + 264) (8 * 15)
    let low := 2 * V03.pcsRank
    let packed := ReceiptLayout.pack [width,low,low]
    let t := V03.pcsRank * V03.gramDigits * m + ceilDiv masks 4 + blind
    let z := 4 * V03.gramDigits * m + blind
    guard (t ≤ R_BLK_STEPPED ∧ z ≤ R_BLK_STEPPED)
    let rest ← schedule fuel (packed.size + t + z)
    return (data,width,m) :: rest

theorem layers : ReceiptLayout.outerSize plan = 197144 ∧
    schedule 5 plan.w0.size = some
      [(24632,4096,49), (7422,2048,30), (4155,2048,17), (3323,1024,27), (2938,512,13)] ∧
    FastHidingPcs.PCS_RANK_FAST = 12 ∧ LogUp12.encoded 2 = 660 := by decide +kernel

abbrev SplitBlocks := Fin 49 → Fin 4096 → Fin 64 → Int

/-- No wrapping at block 48. The unused half of the last pair is filled
with the all-zero digit vector. Its logical value is never addressed. -/
def pair (x : SplitBlocks) : Blocks 25 :=
  fun j i =>
    if h : 2*j.val + i.val/4096 < 49 then
      x ⟨2*j.val + i.val/4096,h⟩ ⟨i.val%4096,by omega⟩
    else fun _ => 0

def splitPlanes (x : SplitBlocks) (j : Fin 49) (i : Fin 4096) (k : Fin 8) (p : Nat) :=
  x j i ⟨8*k.val + p%8,by omega⟩

def SplitSign (x : SplitBlocks) : Prop :=
  ∀ j i k, vanish1Bit (Slot.embedE4 (splitPlanes x j i k 7)) = 0

theorem split_range (x : SplitBlocks) (digits : ∀ j i k, IsDigit2Int (x j i k))
    (sign : SplitSign x) : Ranged (pair x) := by
  intro j i k
  apply narrow_range
  · intro p _
    unfold planes pair
    split
    · exact digits _ _ _
    · exact .inr (.inr (.inl rfl))
  · unfold planes pair
    split
    · exact sign _ _ k
    · exact (vanish1Bit_int_nowrap 0 (by decide +kernel)).mpr (.inl rfl)

/-- The actual W0 prefix key with 512 logical rings per block. -/
def splitLogical (x : SplitBlocks) (ring k : Nat) :=
  if h : ring / 512 < 49 then
    value true (splitPlanes x ⟨ring/512,h⟩ ⟨8*(ring%512) + k%64/8,by omega⟩ ⟨k%8,by omega⟩)
  else 0

/-- All data and all eleven linear mask rings survive the conversion. -/
theorem pair_logical (x : SplitBlocks) (ring k : Nat) (h : ring < 24643) :
    logical (pair x) ring k = splitLogical x ring k := by
  unfold logical splitLogical
  rw [dite_eq_left (by omega),dite_eq_left (by omega)]
  apply congrArg (value true)
  funext p
  unfold planes splitPlanes pair
  dsimp only
  rw [dite_eq_left (by omega)]
  congr 1 <;> apply Fin.ext <;> dsimp only <;> omega


def cBase (t : Bool) := plan.w0.base 0 + plan.c.base t.toNat
def ygBase := plan.w0.base plan.cLevels.length
def zBase (t : Bool) :=
  plan.w0.base (plan.cLevels.length + plan.ygLevels.length) + plan.z.base t.toNat

def segments (t : Bool) (r : Fin foldedTau) : Segments 128 :=
  { b4 := false
    cBase := cBase t
    cStride := plan.first.cStride 128
    yBase := ygBase + plan.yg.base 0
    gBase := ygBase + plan.yg.base 1
    gStride := plan.gStride
    zWord := fun i => if i < 2 then some (zBase t + i, 2) else none
    response := r }

/-- C is only used by the two local checks. V5–V8 read the shared Y
and G, together with the concatenation of both two-ring Z vectors. -/
def globalSegments (r : Fin foldedTau) : Segments 128 :=
  { segments false r with
    zWord := fun i =>
      if i < 4 then some (zBase (decide (2 ≤ i)) + i%2, 2) else none }

def zRing (t : Bool) (p : Nat) (r : Fin foldedTau) :=
  zBase t + 2*r.val + p

def cRing (t : Bool) (a : Fin 128) (d : Nat) := cBase t + d*128 + a.val

def yRing (a : Fin 128) (j : Fin BIN1_R) (d : Nat) :=
  ygBase + plan.yg.base 0 + a.val*16 + j.val/64 + d*2048

def triangle (a b : Fin 128) :=
  let i := max a.val b.val
  i*(i+1)/2 + min a.val b.val

def gRing (a b : Fin 128) (d : Nat) :=
  ygBase + plan.yg.base 1 + d*plan.gStride + triangle a b / 64

theorem z_placement (t : Bool) (p : Nat) (hp : p < 2) (r : Fin foldedTau) :
    (if t then 24512 else 24448) ≤ zRing t p r ∧
    zRing t p r < (if t then 24548 else 24484) := by
  have hr : r.val < 18 := r.isLt
  cases t <;> simp [zRing,zBase,plan,ReceiptLayout.Packed.base] <;> omega

theorem z_injective {t u : Bool} {p q : Nat} (hp : p < 2) (hq : q < 2)
    {r s : Fin foldedTau} (eq : zRing t p r = zRing u q s) :
    t = u ∧ p = q ∧ r = s := by
  have hr : r.val < 18 := r.isLt
  have hs : s.val < 18 := s.isLt
  cases t <;> cases u <;>
    simp [zRing,zBase,plan,ReceiptLayout.Packed.base,Fin.ext_iff] at * <;> omega

theorem slice_bounds (t : Bool) (a b : Fin 128) (row : Fin (keyDim .pcsUniversal12))
    (j : Fin BIN1_R) (d : Fin 4) (f : Fin 2) :
    let image := cRing t a (4*(row.val/64)+d.val)
    (if t then 8192 else 0) ≤ image ∧ image < (if t then 14336 else 6144) ∧
    16384 ≤ yRing a j f.val ∧ yRing a j f.val < 20480 ∧ j.val/64 < 12 ∧
    20480 ≤ gRing a b d.val ∧ gRing a b d.val < 21504 ∧ triangle a b < 8256 := by
  have hr : row.val < 768 := row.isLt
  have hj : j.val < 768 := j.isLt
  have hi : max a.val b.val ≤ 127 := by omega
  have bound := Nat.mul_le_mul hi (Nat.add_le_add_right hi 1)
  cases t <;>
    simp [cRing,cBase,yRing,gRing,triangle,ygBase,ReceiptLayout.Packed.base,plan] <;> omega

variable {m : Nat}

theorem slices (t : Bool) (r : Fin foldedTau) (v : Rewinds 128 m)
    (a b : Fin 128) (row : Fin (keyDim .pcsUniversal12)) (j : Fin BIN1_R) :
    let o := (globalSegments r).readout v
    ((segments t r).readout v).C a row.val = word60 (fun d =>
      logical (v none) (cRing t a (4*(row.val/64)+d)) (row.val%64)) ∧
    o.Y a j = logical (v none) (yRing a j 0) j.val +
      1024 * logical (v none) (yRing a j 1) j.val ∧
    o.G a b = word60 (fun d => logical (v none) (gRing a b d) (triangle a b)) := by
  exact ⟨rfl,rfl,rfl⟩

private theorem logical_slot (x : Blocks m) (ring k i : Nat)
    (h : k%64 = i%64) : logical x ring k = logical x ring i := by
  have h8 : k%8 = i%8 := by omega
  unfold logical
  split
  · congr 1 <;> apply Fin.ext <;> simp only [h,h8]
  · rfl

theorem z_local (t : Bool) (r : Fin foldedTau) (x : Blocks m) (i : Nat) (hi : i < 128) :
    (segments t r).z x i = logical x (zRing t (i/64) r) (i%64) := by
  have h : i / 64 < 2 := by omega
  have eq : zBase t + i/64 + r.val * 2 = zRing t (i/64) r := by unfold zRing; omega
  simp only [Segments.z,segments,h,↓reduceIte]
  change logical x (zBase t + i/64 + r.val * 2) i = _
  rw [eq]
  exact logical_slot _ _ _ _ (by omega)

theorem z_global (t : Bool) (r : Fin foldedTau) (x : Blocks m) (i : Nat) (hi : i < 128) :
    (globalSegments r).z x (128*t.toNat+i) = (segments t r).z x i := by
  let q := (128*t.toNat+i)/64
  have idx : q < 4 ∧ decide (2 ≤ q) = t ∧ q%2 = i/64 := by
    cases t <;> simp [q] <;> omega
  rw [z_local t r x i hi]
  dsimp only [q] at idx
  simp only [Segments.z,globalSegments,idx.1,idx.2.1,idx.2.2,↓reduceIte]
  change logical x (zBase t + i/64 + r.val * 2) (128*t.toNat+i) = _
  rw [show zBase t + i/64 + r.val * 2 = zRing t (i/64) r by unfold zRing; omega]
  exact logical_slot _ _ _ _ (by omega)

/-- Both the live wires and all 59 padding slots per panel have the
same physical location under the indexed SREL row and the local key. -/
theorem physical (pub : Nat → Bool) (t : Bool) (q : Nat) (hq : q < 2)
    (r : Fin foldedTau) (x : Blocks m) (k : Fin 64) :
    localWires (panel pub t q) ((globalSegments r).z x) k.val =
      logical x (zRing t q r) k.val ∧
    (segments t r).z x (64*q+k.val) = logical x (zRing t q r) k.val := by
  have fit : 64*q+k.val < 128 := by omega
  have localEq := z_local t r x _ fit
  rw [show (64*q+k.val)/64 = q by omega, show (64*q+k.val)%64 = k.val by omega] at localEq
  refine ⟨?_,localEq⟩
  unfold localWires
  rw [show (panel pub t q).base + k.val = 128*t.toNat + (64*q+k.val) by
    simp only [panel]; omega, z_global _ _ _ _ fit,localEq]

theorem zero_extension (t : Bool) (r : Fin foldedTau) (x : Blocks m) (i : Nat) :
    (128 ≤ i → (segments t r).z x i = 0) ∧
    (256 ≤ i → (globalSegments r).z x i = 0) := by
  constructor
  · intro hi
    simp [Segments.z,segments,show ¬i/64 < 2 by omega]
  · intro hi
    simp [Segments.z,globalSegments,show ¬i/64 < 4 by omega]


private theorem zero_sum (n : Nat) : finSum (fun _ : Fin n => 0) = 0 := by
  induction n <;> simp [finSum, *]

/-- A single 128-coefficient prefix of the same PM60 key is used on each
table. All 256 coefficients, including the wire padding, are covered. -/
theorem global_fold_consistency {key : Key} {bound : Nat} {α : Fin 128 → Int}
    (r : Fin foldedTau) (v : Rewinds 128 m)
    (checks : ∀ t, FoldCheck .pcsUniversal12 key 128 bound
        ((segments t r).readout v) α ((segments t r).z (v none))) :
    (globalSegments r).z (v none) = mix ((globalSegments r).readout v).Z α ∨
    Nonempty (WholeSystemMsisCollision .pcsUniversal12 key 128) := by
  by_cases col : Nonempty (WholeSystemMsisCollision .pcsUniversal12 key 128)
  · exact .inr col
  left
  funext i
  by_cases hi : i < 256
  · let t := decide (128 ≤ i)
    have idx : i = 128*t.toNat + i%128 := by
      by_cases h : 128 ≤ i <;> simp [t,h] <;> omega
    have small : i%128 < 128 := by omega
    have eq := (fold_consistency (checks t)).resolve_right col
    rw [idx,z_global _ _ _ _ small,eq _ small]
    unfold mix
    apply congrArg finSum
    funext a
    exact congrArg (· * α a) (z_global t r (v (some a)) _ small).symm
  · have h (x : Blocks m) := (zero_extension false r x i).2 (by omega)
    rw [h]
    change 0 = finSum (fun a => (globalSegments r).z (v (some a)) i * α a)
    simp only [h,Int.zero_mul,zero_sum]

/-- Layout is independent of the wire values, including any as-yet
unproved Booleanity of the two private multiplicands. -/
theorem panel_layout {pub : Nat → Bool} {p : Panel 128}
    (hp : p ∈ panels pub) (x : Wires) : Layout p.table x := by
  obtain ⟨t,_,hm⟩ := List.mem_flatMap.mp hp
  obtain ⟨q,_,rfl⟩ := List.mem_map.mp hm
  change Layout (table t) x
  simp [Layout,table,Srel.TermsInBounds,decode]

theorem expanded_rows (pub : Nat → Bool) (x : Wires) :
    (V (panels pub) x).length = 48 := by rfl

private theorem dot_symm (xs ys : List Int) : listDot xs ys = listDot ys xs := by
  induction xs generalizing ys with
  | nil => cases ys <;> rfl
  | cons x xs ih =>
    cases ys with
    | nil => rfl
    | cons y ys => rw [listDot,listDot,ih ys,Int.mul_comm x y]

/-- Construct the field premise from the packed lower triangle and
the only three active public checks. The product has no linear V8
check. Its two cone rows are included in both V6 and V7. -/
theorem packed_field_checks (pub : Nat → Bool) (j : TensorBin1) (v : Rewinds 128 m)
    (r : Fin foldedTau) :
    let o := (globalSegments r).readout v
    let g := fun a b => word60 (fun d => logical (v none) (gRing a b d) (triangle a b))
    (∀ a k, Slot.embedE4 (ip (2^j.logM) (j.entry k) (o.Z a)) = Slot.embedE4 (o.Y a k)) →
    (∀ a, Slot.embedE4 (g a a) = Slot.embedE4 (V (panels pub) (o.Z a)).sum) →
    (∀ a b, b.val ≤ a.val →
      Slot.embedE4 (listDot (V (panels pub) (o.Z a)) (V (panels pub) (o.Z b))) =
        Slot.embedE4 (g a b)) →
    (∀ t q, q < 2 → ∀ a : Fin 128, let p := panel pub t q
      let u := localWires p (o.Z a)
      if a.val < p.active then
        Slot.embedE4 (u 0) = Slot.embedE4 0 ∧ Slot.embedE4 (u 1) = Slot.embedE4 1 ∧
        Slot.embedE4 (u 2) = Slot.embedE4 (p.publicBits a 0).toNat
      else Slot.embedE4 (u 1) = Slot.embedE4 0) →
    FieldBasisChecks (panels pub) j o := by
  intro o g v5 v6 v7 v8
  refine ⟨fun _ hp _ => panel_layout hp _,v5,v6,?_,?_⟩
  · intro a b
    rcases Nat.le_total b.val a.val with h | h
    · exact v7 a b h
    · have symm : g b a = g a b := by
        have t : triangle b a = triangle a b := by
          simp only [triangle,Nat.max_comm b.val a.val,Nat.min_comm b.val a.val]
        simp only [g,gRing,t]
      rw [dot_symm,v7 b a h,symm]
      rfl
  · intro p hp a
    obtain ⟨t,_,hm⟩ := List.mem_flatMap.mp hp
    obtain ⟨q,hq,rfl⟩ := List.mem_map.mp hm
    have h := v8 t q (List.mem_range.mp hq) a
    dsimp only at h ⊢
    split at h
    · rename_i active
      rw [ite_eq_left active]
      refine ⟨h.1,h.2.1,?_,?_,?_⟩
      · intro i hi
        change i < 1 at hi
        rw [show i = 0 by omega]
        exact h.2.2
      · simp [panel,table]
      · simp [panel,table]
    · rename_i inactive
      rw [ite_eq_right inactive]
      exact h

/-- The product output has weight 1. The pre-Booleanity bound therefore
charges each of the 48 expanded rows at most 4 × 16384. Canonicalization
affects only G. All 18 Z responses use the same W0 openings. -/
theorem field_basis (pub : Nat → Bool) (j : TensorBin1) (v : Rewinds 128 m)
    (range : ∀ a, Ranged (v a))
    (fields : ∀ r, FieldBasisChecks (panels pub) j ((globalSegments r).readout v)) :
    ∀ r, BasisChecks (panels pub) j ((globalSegments r).canonicalReadout v) := by
  intro r
  apply (globalSegments r).lift_basis_of_shape range (fields r) _ (L := 1) (by decide)
  · intro p hp
    obtain ⟨t,_,hm⟩ := List.mem_flatMap.mp hp
    obtain ⟨q,_,rfl⟩ := List.mem_map.mp hm
    simp [panel,table,NonlinearRoom,formWeight]
  · rw [expanded_rows]
    change 48 * (65536 * (65536 + 1)) < 2 * P60
    decide +kernel
  · intro p hp
    obtain ⟨t,_,hm⟩ := List.mem_flatMap.mp hp
    obtain ⟨q,_,rfl⟩ := List.mem_map.mp hm
    simp [LinearRoom,panel,table]


/-- V8-pad after undoing the random linear combination. There are no
unused panels. Each of the four rings contains 59 unused coefficients. -/
def FieldPadding (r : Fin foldedTau) (x : Blocks m) : Prop :=
  ∀ t q, q < 2 → ∀ k : Fin 64, 5 ≤ k.val →
    Slot.embedE4 (logical x (zRing t q r) k.val) = 0

theorem lift_padding (r : Fin foldedTau) (x : Blocks m) (range : Ranged x)
    (pad : FieldPadding r x) (i : Nat) (dead : 5 ≤ i%64) :
    (globalSegments r).z x i = 0 := by
  by_cases hi : i < 256
  · let t := decide (128 ≤ i)
    let q := i%128/64
    let k : Fin 64 := ⟨i%64,by omega⟩
    have hq : q < 2 := by unfold q; omega
    have h := (physical (fun _ => false) t q hq r x k).1
    unfold localWires at h
    have eq : (panel (fun _ => false) t q).base + k.val = i := by
      by_cases e : 128 ≤ i <;> simp [panel,t,q,k,e] <;> omega
    rw [eq] at h
    have small : ((globalSegments r).z x i).natAbs ≤ 16384 :=
      (globalSegments r).z_bound range i
    apply Int.eq_zero_of_dvd_of_natAbs_lt_natAbs
    · rw [h]
      exact Int.dvd_of_emod_eq_zero (Slot.residueE4 _ (pad t q hq k dead))
    · exact Nat.lt_of_le_of_lt small (by decide +kernel)
  · exact (zero_extension false r x i).2 (by omega)

/-- The private geometry supplies the input length for the paired reader
and the exact shape budget for the lifted Gram and port checks. -/
theorem paired_basis (pub : Nat → Bool) (j : TensorBin1)
    (v : Option (Fin 128) → SplitBlocks)
    (digits : ∀ a b i k, IsDigit2Int (v a b i k))
    (sign : ∀ a, SplitSign (v a))
    (fields : ∀ r, FieldBasisChecks (panels pub) j
      ((globalSegments r).readout (fun a => pair (v a)))) :
    ∀ r, BasisChecks (panels pub) j
      ((globalSegments r).canonicalReadout (fun a => pair (v a))) :=
  field_basis pub j _ (fun a => split_range _ (digits a) (sign a)) fields

end Spliff.WholeSystemSecurity.PrivateLayout

open PositiveConeGram.AxiomAudit in
#assert_std_axioms
  Spliff.WholeSystemSecurity.PrivateLayout.generated
  Spliff.WholeSystemSecurity.PrivateLayout.layers
  Spliff.WholeSystemSecurity.PrivateLayout.pair_logical
  Spliff.WholeSystemSecurity.PrivateLayout.z_injective
  Spliff.WholeSystemSecurity.PrivateLayout.slice_bounds
  Spliff.WholeSystemSecurity.PrivateLayout.slices
  Spliff.WholeSystemSecurity.PrivateLayout.physical
  Spliff.WholeSystemSecurity.PrivateLayout.global_fold_consistency
  Spliff.WholeSystemSecurity.PrivateLayout.packed_field_checks
  Spliff.WholeSystemSecurity.PrivateLayout.lift_padding
  Spliff.WholeSystemSecurity.PrivateLayout.paired_basis
