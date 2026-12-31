import Spliff.ReceiptLayout
import Spliff.BundleValidity

/-!
# From the mixed PM60 tensor to the linked two-table witness

The link verifier concatenates physical panels. V5 instead leaves a whole
power-of-two stride between them. Recover the former by pulling back the
latter along the physical address map. The copy is the one between the
first public input of the two final rows, both in selector column zero.
-/

namespace Spliff.WholeSystemSecurity.LinkedLayout
open Spliff.Srel Spliff.UnifiedProtocol Spliff.SingleRingZeroBridge
open Spliff.SingleRingZeroBridge.Slot PositiveConeGram.Gates
open PositiveConeGram.SchwartzZippel Lean.Grind
open ReceiptLayout Folded Folded.Bundle Table Radix
set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1100000

def grid (stmt : ByteArray) : Grid 1024 := ⟨bundle, #[2049,1025], stmt, by decide⟩

def compact (pub : Nat → Bool) (t : Bool) (p : Nat) : Panel 1024 :=
  { panel pub t p with base := (if t then 3*8193 else 0) + p*(table t).numWires }

def compactPanels (pub : Nat → Bool) :=
  [false,true].flatMap fun t => (List.range (dims t).panels).map (compact pub t)

def address (i : Nat) :=
  if i < 3*8193 then 65536 * (i / 8193) + i % 8193
  else 262144 + 65536 * ((i-3*8193) / 32769) + (i-3*8193) % 32769

def dense (Z : Fin 1024 → Wires) (a : Fin 1024) (i : Nat) := Z a (address i)

theorem physical (pub : Nat → Bool) (Z : Fin 1024 → Wires) (t : Bool)
    (p : Nat) (hp : p < (dims t).panels) (a : Fin 1024)
    (i : Nat) (hi : i < (table t).numWires) :
    localWires (compact pub t p) (dense Z a) i = localWires (panel pub t p) (Z a) i := by
  unfold localWires dense
  apply congrArg (Z a)
  cases t
  · change p < 3 at hp
    change i < 8193 at hi
    change address (0 + p*8193 + i) = 64*(0*4096 + p*1024 + 0) + i
    unfold address
    split <;> omega
  · change p < 2 at hp
    change i < 32769 at hi
    change address (3*8193 + p*32769 + i) = 64*(1*4096 + p*1024 + 0) + i
    unfold address
    split <;> omega

private theorem mem {pub : Nat → Bool} {t : Bool} {p : Nat} (hp : p < (dims t).panels) :
    compact pub t p ∈ compactPanels pub :=
  List.mem_flatMap.mpr ⟨t,by cases t <;> simp,List.mem_map.mpr ⟨p,List.mem_range.mpr hp,rfl⟩⟩

theorem aligned (stmt : ByteArray) (framed : verifyStatementTrailer bundle #[2049,1025] stmt) :
    (grid stmt).Aligned (compactPanels (readStmtBit stmt)) := by
  refine ⟨rfl,of_decide_eq_true rfl,framed,?_,?_⟩
  · intro t ht
    change t < 2 at ht
    have : t = 0 ∨ t = 1 := by omega
    rcases this with rfl | rfl <;> exact of_decide_eq_true rfl
  rintro ⟨t,ht⟩ r hr
  change t < 2 at ht
  have : t = 0 ∨ t = 1 := by omega
  have row : r / 1024 * 1024 + r % 1024 = r := by omega
  rcases this with rfl | rfl
  · change r < 2049 at hr
    refine ⟨compact _ false (r/1024),mem (by change r/1024 < 3; omega),rfl,rfl,?_,?_⟩
    · change (if r/1024 + 1 = 3 then 1 else 1024) = min 1024 (2049 - 1024*(r/1024))
      split <;> omega
    · funext i
      change readStmtBit stmt (0 + (r/1024*1024 + r%1024)*8191 + i) =
        readStmtBit stmt (0 + r*8191 + i)
      rw [row]
  · change r < 1025 at hr
    refine ⟨compact _ true (r/1024),mem (by change r/1024 < 2; omega),rfl,?_,?_,?_⟩
    · change 3*8193 + (r/1024)*32769 = (grid stmt).offset 1 + (r/1024)*32769
      simp [Grid.offset,Grid.count,Grid.spec,grid,bundle,List.range_succ]
    · change (if r/1024 + 1 = 2 then 1 else 1024) = min 1024 (1025 - 1024*(r/1024))
      split <;> omega
    · funext i
      simp [compact,panel,Grid.col,grid,Direct.rowPublic,tablePubBitOffset,List.range_succ,rows,table,bundle,row]

theorem supported (stmt : ByteArray) (W : Fin 1024 → Wires) : (grid stmt).Supported W := by
  constructor
  · intro hw h
    change some _ = some hw at h
    cases Option.some.inj h
    exact ⟨rfl,rfl⟩
  · intro i
    exact Fin.elim0 i
  · intro i
    exact Fin.elim0 i

def link : WireLink := .copy ⟨0,2048,2⟩ ⟨1,1024,2⟩ 1

theorem link_scoped (stmt : ByteArray) (W : Fin 1024 → Wires) : (grid stmt).Scoped W link := by
  change (grid stmt).CopyFits _ _ 1 1 0 0
  constructor <;> refine ⟨⟨of_decide_eq_true rfl, by decide, of_decide_eq_true rfl⟩,by decide,?_⟩ <;>
    intro i hi <;> obtain rfl : i = 0 := by omega
  all_goals exact of_decide_eq_true rfl

/-- These tables consist entirely of the two constants and the public inputs. -/
def expected (pub : Nat → Bool) (i : Nat) : Int :=
  if i = 0 then 0 else if i = 1 then 1 else (pub (i-2)).toNat

def Exact (pub : Nat → Bool) (Z : Fin 1024 → Wires) :=
  ∀ t p, p < (dims t).panels → ∀ a : Fin 1024, ∀ i, i < (table t).numWires →
    let q := panel pub t p
    localWires q (Z a) i = if a.val < q.active then expected (q.publicBits a) i else 0

private theorem sizes (t : Bool) :
    (table t).publicTies + 2 = (table t).numWires ∧
    (table t).onehotChunks.toList = [] ∧ (table t).constraints.toList = [] := by
  cases t <;> exact ⟨rfl,rfl,rfl⟩

theorem exact_of_basis {pub : Nat → Bool} {j : TensorBin1} {o : Openings 1024}
    (basis : BasisChecks (panels pub) j o) (tables : TablesValid (panels pub) o.Z) :
    Exact pub o.Z := by
  intro t p hp a i hi
  have h : panel pub t p ∈ panels pub :=
    List.mem_flatMap.mpr ⟨t,by cases t <;> simp,List.mem_map.mpr ⟨p,List.mem_range.mpr hp,rfl⟩⟩
  have ports := basis.v8 _ h a
  have valid := tables _ h a
  dsimp only at ports valid ⊢
  split
  · rename_i ha
    rw [ite_eq_left ha] at ports
    unfold expected
    split
    · subst i; exact ports.zero
    split
    · subst i; exact ports.one
    have bound : i-2 < (table t).publicTies := by have := (sizes t).1; omega
    simpa only [show 2 + (i-2) = i by omega] using ports.inputs (i-2) bound
  · rename_i ha
    rw [ite_eq_right ha] at valid
    exact valid i hi

/-- A wire-level specification shared by the packed panels and their
compact reindexing. Only physical indices are constrained. -/
def Realizes (ps : List (Panel 1024)) (Z : Fin 1024 → Wires) :=
  ∀ q ∈ ps, (q.table.publicTies + 2 = q.table.numWires ∧
    q.table.onehotChunks.toList = [] ∧ q.table.constraints.toList = []) ∧
    ∀ a : Fin 1024, ∀ i, i < q.table.numWires →
      localWires q (Z a) i = if a.val < q.active then expected (q.publicBits a) i else 0

theorem compact_exact {pub : Nat → Bool} {Z : Fin 1024 → Wires} (h : Exact pub Z) :
    Realizes (compactPanels pub) (dense Z) := by
  intro q hq
  obtain ⟨t,_,hq⟩ := List.mem_flatMap.mp hq
  obtain ⟨p,hp,rfl⟩ := List.mem_map.mp hq
  have hp := List.mem_range.mp hp
  refine ⟨sizes t,?_⟩
  intro a i hi
  rw [physical pub Z t p hp a i hi]
  exact h t p hp a i hi

/-- Recompute Y and G for a local proof of Booleanity in either coordinate
system. Only the original tensor readout is used for the receipt equations. -/
def canonical (ps : List (Panel 1024)) (j : TensorBin1) (Z : Fin 1024 → Wires) :
    Openings 1024 :=
  ⟨fun _ _ => 0, fun a r => ip (2^j.logM) (j.entry r) (Z a),
    fun a b => listDot (V ps (Z a)) (V ps (Z b)), Z⟩

private theorem expected_bit (pub : Nat → Bool) (i : Nat) : Bit (expected pub i) := by
  unfold expected
  split
  · exact .inl rfl
  split
  · exact .inr rfl
  cases pub (i-2) <;> simp [Bit]

theorem canonical_basis {ps : List (Panel 1024)} {Z : Fin 1024 → Wires}
    (h : Realizes ps Z) (j : TensorBin1) : BasisChecks ps j (canonical ps j Z) := by
  constructor
  · intro q hq a
    obtain ⟨⟨size,chunks,gates⟩,_⟩ := h q hq
    simp [Layout,size,chunks,gates]
  · intros; rfl
  · intro a
    have bits (x) (hx : x ∈ V ps (Z a)) : Bit x := by
      obtain ⟨q,hq,mem⟩ := List.mem_flatMap.mp hx
      obtain ⟨⟨size,_,gates⟩,eq⟩ := h q hq
      simp only [cone,gates,List.flatMap_nil,List.append_nil] at mem
      obtain ⟨i,hi,hx⟩ := List.mem_flatMap.mp mem
      have e := eq a i (List.mem_range.mp hi)
      have one := eq a 1 (by omega)
      have bit := expected_bit (q.publicBits a) i
      have oneval : expected (q.publicBits a) 1 = 1 := rfl
      cases ec : q.complements <;>
        simp only [physicalRows,ec,Bool.false_eq_true,↓reduceIte,List.mem_cons,List.not_mem_nil,
          or_false,e,one,oneval] at hx <;>
        split at hx <;> unfold Bit at * <;> omega
    have self (l : List Int) : listDot l l = sqNorm l := by
      induction l <;> simp [listDot,sqNorm, *]
    have diag := (shared_gram_diagonal_iff [V ps (Z a)]).mpr
      (by intro v hv; rw [List.mem_singleton.mp hv]; exact bits)
    change listDot (V ps (Z a)) (V ps (Z a)) = (V ps (Z a)).sum
    rw [self]
    simpa using diag
  · intros; rfl
  · intro q hq a
    obtain ⟨⟨size,chunks,gates⟩,eq⟩ := h q hq
    dsimp only [canonical]
    split
    · rename_i ha
      refine ⟨?_,?_,?_,by simp [chunks],by simp [gates]⟩
      · rw [eq a 0 (by omega),ite_eq_left ha]; rfl
      · rw [eq a 1 (by omega),ite_eq_left ha]; rfl
      · intro i hi
        rw [eq a (2+i) (by omega),ite_eq_left ha]
        simp [expected,show 2+i ≠ 1 by omega,show 2+i-2 = i by omega]
    · rename_i ha
      rw [eq a 1 (by omega),ite_eq_right ha]

/-! ## The single fixed tie in links/protocol.rs

Both heights exceed 64, so the two terms are Select × Limbs, with opposite
coefficients. At Boolean row forks the low ten bits select a column. For
the second table the high twelfth bit gates the *term*, while the terminal
wire form uses eleven bits. Unused panel indices contribute zero.
-/

abbrev Columns := Fin 1024 → Wires

def column (Z : Columns) (t : Bool) (i : Nat) : E4 :=
  let r := if t then i % 2048 else i
  if r / 1024 < (dims t).panels then
    embedE4 (Z ⟨r % 1024,by omega⟩ (64*tensorWord t (r/1024) 0 + 2))
  else 0

def pos (coin : E4) (i : Nat) : E4 := if i = 2048 then coin else 0
def neg (coin : E4) (i : Nat) : E4 := if i = 1024 then -coin else 0

def summand (Z : Columns) (coin : E4) (i : Nat) :=
  pos coin i * column Z false i + neg coin i * column Z true i

def endpoint (v pad x : E4) := (1-x) * ((1-x)*v + x*pad)

private theorem endpoint_degree (v pad : E4) : Degree 3 (endpoint v pad) := by
  let g : Quad E4 := ⟨v,pad-v,0⟩
  have eq : endpoint v pad = fun x => (-1:E4)*((x-1)*g.eval x) := by
    funext x
    simp only [endpoint,g,Quad.eval]
    grind only
  rw [eq]
  exact degree_scale (degree_linear g.degree 1) (-1)

/-- Four admissible extra-variable forks. Neither 0 nor 1 is available
to the verifier in the hidden protocol. -/
def points : List E4 := [2,3,4,5]

/-- A projected ledger, evaluated on one fixed opening of the pads.
`root` is the row claim after removing 2^13 times the constant pad.
`q` is the extra grid with the shift and zero-sum mask removed.
`l,r` are the two values sent under the two wire pads. At Boolean row
points the unpadded column partial is selected by one low-bit index.
The three oblige coins and the two column-batch coins can be forked.
No distribution over such rewinds is postulated here. -/
def Ledger (Z : Columns) (coin root leftPad rightPad : E4) (i : Nat) (c : E4) :=
  ∃ q : E4 → E4, Degree 3 q ∧ q 0 + q 1 = c ∧
    ∀ x ∈ points, ∃ l r : E4, ∀ u v a b d : E4,
      a*root +
      b*(q x - (1-x)*(pos coin i * l + neg coin i * r)) +
      d*((1-x)*(u*column Z false i + v*column Z true i) -
        (u*(l-x*leftPad) + v*(r-x*rightPad))) = 0

theorem ledger_sound {Z : Columns} {coin root leftPad rightPad : E4} {i : Nat} {c : E4}
    (h : Ledger Z coin root leftPad rightPad i c) :
    root = 0 ∧ c = summand Z coin i := by
  obtain ⟨q,deg,sum,tests⟩ := h
  constructor
  · obtain ⟨_,_,eq⟩ := tests 2 (.head _)
    simpa only [Semiring.one_mul,Semiring.zero_mul,Semiring.add_zero] using eq 0 0 1 0 0
  let pad := pos coin i * leftPad + neg coin i * rightPad
  have atPoint (x) (hx : x ∈ points) : q x = endpoint (summand Z coin i) pad x := by
    obtain ⟨l,r,eq⟩ := tests x hx
    have term := eq 0 0 0 1 0
    have col := eq (pos coin i) (neg coin i) 0 0 1
    unfold endpoint summand pad
    grind only
  have same (x) : q x = endpoint (summand Z coin i) pad x := by
    apply Classical.byContradiction
    intro ne
    have bound := roots_le (degree_sub deg (endpoint_degree (summand Z coin i) pad))
      points (by decide +kernel) (fun y hy => by rw [atPoint y hy]; grind only)
      ⟨x,by grind only⟩
    exact (by decide : ¬ points.length ≤ 3) bound
  rw [← sum,same 0,same 1]
  unfold endpoint
  grind only

/-- The two children of each row round open the same unmasked parent.
Unmasking commutes with this equation because the two basis evaluations
sum to zero and the shift is halved on each child. -/
def RowForks : Nat → (Nat → E4 → Prop) → E4 → Prop
  | 0, test, c => test 0 c
  | n+1, test, c => ∃ l r, l+r = c ∧
      RowForks n (fun i => test (2*i)) l ∧ RowForks n (fun i => test (2*i+1)) r

def LinkCheck (Z : Columns) :=
  ∃ coin root leftPad rightPad : E4, coin ≠ 0 ∧
    RowForks 12 (Ledger Z coin root leftPad rightPad) root

private theorem split_total (n : Nat) (f : Nat → E4) :
    total n (fun i => f (2*i)) + total n (fun i => f (2*i+1)) = total (2*n) f := by
  induction n with
  | zero => simp [total,Semiring.add_zero]
  | succ n ih =>
    simp only [Nat.mul_succ,total]
    grind only

private theorem row_sum (n : Nat) (test : Nat → E4 → Prop) (c : E4)
    (f : Nat → E4) (P : Prop) (good : ∀ i v, test i v → P ∧ v = f i)
    (forks : RowForks n test c) : P ∧ c = total (2^n) f := by
  induction n generalizing test c f with
  | zero =>
    simpa only [Nat.pow_zero,total,show ∀ x : E4, 0+x=x by intro x; grind only] using good 0 c forks
  | succ n ih =>
    obtain ⟨l,r,eq,hl,hr⟩ := forks
    obtain ⟨hp,el⟩ := ih _ l (fun i => f (2*i)) (fun i => good (2*i)) hl
    obtain ⟨_,er⟩ := ih _ r (fun i => f (2*i+1)) (fun i => good (2*i+1)) hr
    refine ⟨hp,?_⟩
    rw [← eq,el,er,split_total,Nat.pow_succ,Nat.mul_comm]

private theorem delta_sum (n a : Nat) (k : E4) (f : Nat → E4) :
    total n (fun i => (if i = a then k else 0) * f i) = if a < n then k * f a else 0 := by
  induction n with
  | zero => simp [total]
  | succ n ih =>
    rw [total,ih]
    by_cases e : n = a
    · subst n; simp [show ∀ x : E4, 0+x=x by intro x; grind only]
    have : a < n+1 ↔ a < n := by omega
    simp only [e,↓reduceIte,Semiring.zero_mul,Semiring.add_zero,this]

private theorem total_add (n : Nat) (f g : Nat → E4) :
    total n (fun i => f i + g i) = total n f + total n g := by
  induction n with
  | zero => simp [total,show ∀ x : E4, 0+x=x by intro x; grind only]
  | succ n ih =>
    simp only [total,ih]
    grind only

theorem selected (Z : Columns) (coin : E4) :
    total (2^12) (summand Z coin) =
      coin * (embedE4 (Z 0 131074) - embedE4 (Z 0 327682)) := by
  unfold summand pos neg
  rw [total_add,delta_sum,delta_sum,ite_eq_left (by decide),ite_eq_left (by decide)]
  change coin * embedE4 (Z 0 131074) + -coin * embedE4 (Z 0 327682) = _
  grind only

theorem projected {Z : Columns} (h : LinkCheck Z) :
    embedE4 (Z 0 131074) = embedE4 (Z 0 327682) := by
  obtain ⟨coin,root,leftPad,rightPad,nz,forks⟩ := h
  obtain ⟨zero,sum⟩ := row_sum 12 _ root (summand Z coin) (root = 0)
    (fun _ _ => ledger_sound) forks
  rw [selected] at sum
  have := Domain.cancel nz (sum.symm.trans zero)
  grind only

private theorem singleton_copy {f g : Bits} {a b : Nat}
    (eq : embedE4 ((f a 0).toNat : Int) = embedE4 ((g b 0).toNat : Int)) :
    CopyTest 1 1 a b 0 0 f g := by
  refine ⟨0,by decide,?_⟩
  intro k hk xs hx
  obtain rfl : k = 0 := by omega
  obtain rfl := List.length_eq_zero_iff.mp hx
  simp only [linkEval,mle,linkColumn,Nat.zero_lt_one,↓reduceIte,Nat.mul_zero,Nat.add_zero,
    Bundle.limb,show min 32 (1-0) = 1 by decide,packBits]
  exact eq

/-- The physical read coincides with the compact, decoded one-bit limb.
No claim about an unconstrained high bit in the last ring is required. -/
theorem copy_projected {Z : Columns} {stmt : ByteArray}
    (coord : (grid stmt).Coordinates (dense Z)) (h : LinkCheck Z) :
    CopyTest 1 1 2048 1024 0 0 ((grid stmt).bits (dense Z) 0 2)
      ((grid stmt).bits (dense Z) 1 2) := by
  have l := coord 0 (of_decide_eq_true rfl) 2048 (of_decide_eq_true rfl) 2 (of_decide_eq_true rfl)
  have r := coord 1 (of_decide_eq_true rfl) 1024 (of_decide_eq_true rfl) 2 (of_decide_eq_true rfl)
  have off : (grid stmt).offset 1 = 24579 := by
    simp [Grid.offset,Grid.count,Grid.spec,grid,bundle,List.range_succ]
  have h₀ : address ((grid stmt).base 0 2048 + 2) = 131074 := by
    simp [address,Grid.base,Grid.offset,Grid.spec,grid,bundle]
  have h₁ : address ((grid stmt).base 1 1024 + 2) = 327682 := by
    rw [Grid.base,off]
    simp [address,Grid.spec,grid,bundle]
  rw [dense,h₀] at l
  rw [dense,h₁] at r
  change (((grid stmt).row (dense Z) 0 2048)[2]!.toNat : Int) = Z 0 131074 at l
  change (((grid stmt).row (dense Z) 1 1024)[2]!.toNat : Int) = Z 0 327682 at r
  exact singleton_copy ((congrArg embedE4 l).trans ((projected h).trans (congrArg embedE4 r).symm))

theorem linked_bundle {j : TensorBin1} {o : Openings 1024} (stmt : ByteArray)
    (framed : verifyStatementTrailer bundle #[2049,1025] stmt)
    (basis : BasisChecks (panels (readStmtBit stmt)) j o) (check : LinkCheck o.Z) :
    (grid stmt).BundleValid (compactPanels (readStmtBit stmt)) (dense o.Z) := by
  have layout := aligned stmt framed
  have cb := canonical_basis (compact_exact (exact_of_basis basis (basis_extraction basis).1)) j
  apply (grid stmt).bundle_valid layout cb (supported stmt _)
  intro l hl
  change l ∈ [link] at hl
  obtain rfl := List.mem_singleton.mp hl
  exact ⟨link_scoped stmt _,copy_projected ((grid stmt).coordinates layout cb) check⟩

/-- All 18 responses decode the same bundle on the physical coordinates:
the relation has no private wires, and V8 fixes every live input.
This assertion also covers all inactive slots of a ragged panel. -/
theorem same_witness {pub : Nat → Bool} {j : TensorBin1} {o o' : Openings 1024}
    (b : BasisChecks (panels pub) j o) (b' : BasisChecks (panels pub) j o') :
    ∀ q ∈ panels pub, ∀ a i, i < q.table.numWires →
      localWires q (o.Z a) i = localWires q (o'.Z a) i := by
  intro q hq a i hi
  obtain ⟨t,_,hq⟩ := List.mem_flatMap.mp hq
  obtain ⟨p,hp,rfl⟩ := List.mem_map.mp hq
  have hp := List.mem_range.mp hp
  exact (exact_of_basis b (basis_extraction b).1 t p hp a i hi).trans
    (exact_of_basis b' (basis_extraction b').1 t p hp a i hi).symm

def firstResponse : Fin foldedTau := ⟨0,by decide⟩

theorem linked_layout_sound {key : Key} {bound : Nat} (stmt : ByteArray)
    (α : Fin foldedTau → Fin 1024 → Int) (v : Rewinds 1024 897)
    (j : TensorBin1) (width : j.logM = 19)
    (pads : ∀ r a, Padded r (v a))
    (checks : ∀ r, ∀ b : KeyBlock, b.Live →
      FoldCheck .pcsUniversal12 key 32768 bound
        ((segments b r).readout v) (α r) ((segments b r).z (v none)))
    (basis : ∀ r, BasisChecks (panels (readStmtBit stmt)) j
      ((globalSegments ⟨false,0,0⟩ r).readout v))
    (framed : verifyStatementTrailer bundle #[2049,1025] stmt)
    (check : LinkCheck ((globalSegments ⟨false,0,0⟩ firstResponse).readout v).Z) :
    (let first := (globalSegments ⟨false,0,0⟩ firstResponse).readout v
     let ps := panels (readStmtBit stmt)
     (grid stmt).BundleValid (compactPanels (readStmtBit stmt)) (dense first.Z) ∧
     ∀ r, let s := globalSegments ⟨false,0,0⟩ r
          let o := s.readout v
          TablesValid ps o.Z ∧
          (∀ q ∈ ps, ∀ a i, i < q.table.numWires →
            localWires q (o.Z a) i = localWires q (first.Z a) i) ∧
          (∀ a k, o.Y a k = ip (2^19) (j.entry k) (o.Z a)) ∧
          (∀ a b, o.G a b = listDot (V ps (o.Z a)) (V ps (o.Z b))) ∧
          s.z (v none) = mix o.Z (α r)) ∨
    Nonempty (WholeSystemMsisCollision .pcsUniversal12 key 32768) := by
  apply (mixed_layout_sound (readStmtBit stmt) α v j width pads checks basis).imp_left
  intro ok
  refine ⟨linked_bundle stmt framed (basis firstResponse) check,?_⟩
  intro r
  exact ⟨(ok r).1,same_witness (basis r) (basis firstResponse),(ok r).2⟩

/-! ## Inhabited selector and row forks -/

private theorem complete_rows (n : Nat) (test : Nat → E4 → Prop) (f : Nat → E4)
    (good : ∀ i, test i (f i)) : RowForks n test (total (2^n) f) := by
  induction n generalizing test f with
  | zero =>
    rw [Nat.pow_zero,total,total,show (0:E4) + f 0 = f 0 by grind only]
    exact good 0
  | succ n ih =>
    refine ⟨_,_,?_,ih _ (fun i => f (2*i)) (fun i => good (2*i)),
      ih _ (fun i => f (2*i+1)) (fun i => good (2*i+1))⟩
    rw [split_total,Nat.pow_succ,Nat.mul_comm]

theorem check_of_copy {Z : Columns} (same : Z 0 131074 = Z 0 327682) (p q : E4) :
    RowForks 12 (Ledger Z 1 0 p q) 0 := by
  have good (i) : Ledger Z 1 0 p q i (summand Z 1 i) := by
    let pad := pos 1 i * p + neg 1 i * q
    refine ⟨endpoint (summand Z 1 i) pad,endpoint_degree _ _,?_,?_⟩
    · unfold endpoint; grind only
    intro x _
    refine ⟨(1-x)*column Z false i + x*p,(1-x)*column Z true i + x*q,?_⟩
    intro u v a b d
    unfold endpoint summand pad
    grind only
  have h := complete_rows 12 _ _ good
  rw [selected,same,show (1:E4)*(embedE4 (Z 0 327682)-embedE4 (Z 0 327682)) = 0 by grind only] at h
  exact h

def honest (pub : Nat → Bool) : Columns := fun a i =>
  let t := decide (262144 ≤ i)
  let p := i % 262144 / 65536
  let w := i % 65536
  let q := panel pub t p
  if p < (dims t).panels ∧ w < (table t).numWires then
    if a.val < q.active then expected (q.publicBits a) w else 0
  else 0

theorem honest_exact (pub : Nat → Bool) : Exact pub (honest pub) := by
  intro t p hp a i hi
  let n := (panel pub t p).base + i
  have idx : decide (262144 ≤ n) = t ∧ n % 262144 / 65536 = p ∧ n % 65536 = i := by
    cases t <;> simp [n,panel,tensorWord,plan,dims,table,bundle] at * <;> omega
  change honest pub a n = _
  simp only [honest,idx.1,idx.2.1,idx.2.2,hp,hi,and_self,↓reduceIte]

theorem honest_basis (pub : Nat → Bool) (j : TensorBin1) :
    BasisChecks (panels pub) j (canonical (panels pub) j (honest pub)) := by
  apply canonical_basis
  intro q hq
  obtain ⟨t,_,hq⟩ := List.mem_flatMap.mp hq
  obtain ⟨p,hp,rfl⟩ := List.mem_map.mp hq
  exact ⟨sizes t,honest_exact pub t p (List.mem_range.mp hp)⟩

theorem honest_copy (pub : Nat → Bool) :
    honest pub 0 131074 = honest pub 0 327682 ↔ pub 16775168 = pub 50336767 := by
  have h₀ := honest_exact pub false 2 (by decide) 0 2 (by decide)
  have h₁ := honest_exact pub true 1 (by decide) 0 2 (by decide)
  change honest pub 0 131074 = (pub 16775168).toNat at h₀
  change honest pub 0 327682 = (pub 50336767).toNat at h₁
  rw [h₀,h₁]
  cases pub 16775168 <;> cases pub 50336767 <;> decide

theorem honest_check (pub : Nat → Bool) (same : pub 16775168 = pub 50336767) :
    LinkCheck (honest pub) :=
  ⟨1,0,0,0,Domain.distinct,check_of_copy ((honest_copy pub).mpr same) 0 0⟩

theorem honest_check_iff (pub : Nat → Bool) :
    LinkCheck (honest pub) ↔ pub 16775168 = pub 50336767 := by
  refine ⟨fun h => ?_,honest_check pub⟩
  have h₀ := honest_exact pub false 2 (by decide) 0 2 (by decide)
  have h₁ := honest_exact pub true 1 (by decide) 0 2 (by decide)
  change honest pub 0 131074 = (pub 16775168).toNat at h₀
  change honest pub 0 327682 = (pub 50336767).toNat at h₁
  have eq := projected h
  rw [h₀,h₁] at eq
  revert eq
  cases pub 16775168 <;> cases pub 50336767 <;> decide +kernel


theorem inhabited (j : TensorBin1) :
    let pub := fun _ : Nat => false
    let o := canonical (panels pub) j (honest pub)
    BasisChecks (panels pub) j o ∧ LinkCheck o.Z :=
  ⟨honest_basis (fun _ => false) j,honest_check (fun _ => false) rfl⟩

theorem honest_bundle (stmt : ByteArray) (j : TensorBin1)
    (framed : verifyStatementTrailer bundle #[2049,1025] stmt)
    (same : readStmtBit stmt 16775168 = readStmtBit stmt 50336767) :
    (grid stmt).BundleValid (compactPanels (readStmtBit stmt)) (dense (honest (readStmtBit stmt))) :=
  linked_bundle stmt framed (honest_basis (readStmtBit stmt) j) (honest_check (readStmtBit stmt) same)

end Spliff.WholeSystemSecurity.LinkedLayout
