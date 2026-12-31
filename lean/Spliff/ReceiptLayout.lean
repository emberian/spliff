import Spliff.WholeSystemSecurity

/-!
# A wide PM60 receipt with two different stage-one key geometries

This is the arithmetic of `FoldedLayout::with_shapes` for two public-input
tables joined by one copy, with no projection ports. The first table packs
two panels per key. The second needs two blocks per panel. Both have a partial
last panel and a partial last ring. The PM60 schedule binds Z directly in W0.

The local V4 key vector and the global V5 tensor have *different* orderings.
They are related below on the same radix blocks, for each of the 18 responses.
This does not assume that unused bits in a live ring vanish on arbitrary
openings. It also does not derive field checks or a fork from a byte string.
-/

namespace Spliff.WholeSystemSecurity.ReceiptLayout
open Spliff.Srel Spliff.UnifiedProtocol Radix
set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1200000

private def ceilDiv (n d : Nat) := (n + d - 1) / d
private def bits (n : Nat) := n.nextPowerOfTwo.log2

/-- Aligned offsets, in original order, and the final cursor. -/
structure Packed where
  offsets : List Nat
  size : Nat
  deriving DecidableEq, Repr

def Packed.base (s : Packed) (i : Nat) := s.offsets[i]?.getD 0

private def align (n : Nat) := if n = 0 then 0 else n.nextPowerOfTwo

private def insertAligned (p : Nat × Nat) : List (Nat × Nat) → List (Nat × Nat)
  | [] => [p]
  | q :: qs =>
    if align p.1 ≥ align q.1 then p :: q :: qs else q :: insertAligned p qs

/-- Stable descending alignment order, with no cursor movement for zero
lengths. Advance by the actual length, as in `pcs::pack_aligned`. -/
def pack (lengths : List Nat) : Packed :=
  let order := lengths.zipIdx.foldr insertAligned []
  order.foldl (fun s p =>
    if p.1 = 0 then s else
    let a := align p.1
    let off := ceilDiv s.size a * a
    ⟨s.offsets.set p.2 off, off + p.1⟩) ⟨List.replicate lengths.length 0, 0⟩

private def blockWidth (s : Nat) :=
  if s > 16384 then 2048 else if s > 6144 then 1024 else
  if s > 2048 then 512 else 256

private def gamma := V03.pcsRank * V03.gramDigits
private def blind := ceilDiv (V03.pcsRank * 8 * 60 + 264) (8 * 15)

/-- The top alone gets a statistical bank. Exhausting fuel rejects. -/
def blindedLevels : Nat → Nat → Option (List Nat)
  | 0, _ => none
  | fuel+1, n =>
    if n ≤ 1024 then some [n + blind] else
    let blocks := ceilDiv n (blockWidth n)
    (blindedLevels fuel (gamma * blocks.nextPowerOfTwo)).map (n :: ·)

structure Shape where
  panels : Nat
  pPad : Nat
  words : Nat
  wPad : Nat
  subblocks : Nat
  sbPad : Nat
  lanes : Nat
  cone : Nat
  deriving DecidableEq, Repr

/-- Specialize `table_v_count` to a table without constraints. -/
def shape (k n : Nat) (t : TableSpec) : Shape :=
  let p := ceilDiv n k
  let w := ceilDiv t.numWires 64
  let b := ceilDiv w 512
  let lanes := min (max (512 / w.nextPowerOfTwo) 1) p.nextPowerOfTwo
  ⟨p, p.nextPowerOfTwo, w, w.nextPowerOfTwo, b, b.nextPowerOfTwo, lanes,
    t.numWires * (if n % k = 0 then 1 else 2)⟩

def Shape.cStride (s : Shape) (k : Nat) := s.pPad / s.lanes * s.sbPad * k
def Shape.zStride (s : Shape) := s.pPad * s.wPad

structure Plan where
  first : Shape
  second : Shape
  jPanel : Nat
  jTable : Nat
  c : Packed
  yg : Packed
  gStride : Nat
  z : Packed
  cLevels : List Nat
  ygLevels : List Nat
  w0 : Packed
  deriving DecidableEq, Repr

/-- Wide PM60 with a single one-bit copy between tall tables. The row
sumcheck allocates one constant, two masks per row variable, one pad
per opened limb, three masks for the extra grid, and K column partials
(`links/protocol.rs::run`). The ordinary terminal profile does not change
any of these stage-one dimensions. This computes geometry only. -/
def withShapes (bundle : SrelBundle) (n₀ n₁ : Nat) : Option Plan := do
  let [a,b] := bundle.tables.toList | none
  let some links := bundle.hotwire | none
  let [.copy u v 1] := links.bindings.toList | none
  guard (u.table = 0 ∧ v.table = 1 ∧ u.row < n₀ ∧ v.row < n₁ ∧
    u.wire < a.numWires ∧ v.wire < b.numWires)
  guard (a.constraints.isEmpty && b.constraints.isEmpty && links.regions.isEmpty &&
    links.virtualReads.isEmpty && bundle.shoutRoms.isEmpty && bundle.twistMemories.isEmpty)
  guard (min n₀ n₁ ≥ 64 ∧ max n₀ n₁ > 512 ∧ n₀+n₁ ≤ 2^30)
  let k := 1024
  let x := shape k n₀ a
  let y := shape k n₁ b
  let pp := max x.pPad y.pPad
  let wp := max x.wPad y.wPad
  let c := pack [gamma * x.cStride k, gamma * y.cStride k]
  let linkPads := 1 + 2 * bits (max n₀ n₁) + 2 + 3 + k
  let cLevels ← blindedLevels 8 (c.size + ceilDiv linkPads 4)
  let yStride := (BIN1_R / 64).nextPowerOfTwo * k
  let gStride := (ceilDiv (k*(k+1)/2) 64).nextPowerOfTwo
  let gramPads := 7 + 2 * (bits (max x.cone y.cone) + bits pp + bits 2)
  let yg := pack [2 * yStride, V03.gramDigits * gStride, ceilDiv gramPads 4]
  let ygLevels ← blindedLevels 8 yg.size
  let planes := zPlanes false k * foldedTau
  let z := pack [planes * x.zStride, planes * y.zStride]
  let low := 2 * V03.pcsRank
  let w0 := pack (cLevels ++ ygLevels ++ [z.size,low,low,0])
  return ⟨x,y,wp,pp*wp,c,yg,gStride,z,cLevels,ygLevels,w0⟩

def bundle : SrelBundle :=
  { name := "two-key-geometries"
    tables := #[{ name := "packed", numWires := 8193, publicTies := 8191 },
                { name := "blocked", numWires := 32769, publicTies := 32767 }]
    hotwire := some ⟨#[], #[], #[.copy ⟨0,2048,2⟩ ⟨1,1024,2⟩ 1]⟩ }

/-- Normal form for the address proofs below. All four packings are
computed from the two SREL tables in `generated`. -/
def plan : Plan :=
  { first := ⟨3,4,129,256,1,1,2,16386⟩
    second := ⟨2,2,513,1024,2,2,1,65538⟩
    jPanel := 1024, jTable := 4096
    c := ⟨[262144,0],360448⟩
    yg := ⟨[65536,0,98304],98316⟩
    gStride := 16384
    z := ⟨[131072,0],167936⟩
    cLevels := [360712,12288,819]
    ygLevels := [98316,3072,435]
    w0 := ⟨[0,901120,916480,786432,913408,917504,524288,917952,917984,0],918008⟩ }

theorem generated : withShapes bundle 2049 1025 = some plan := by decide +kernel

/-- The outer radix expansion includes the linear sumcheck pads. The
width selected by the stepped schedule is the full width used by Blocks. -/
def outerSize (p : Plan) :=
  (p.w0.size + ceilDiv (2 * (6 + bits p.w0.size)) 4) * 8

theorem outer_geometry :
    FastHidingPcs.Stepped.scheduledWidth (outerSize plan) = FastHidingPcs.R_BLK_STEPPED ∧
    ceilDiv (outerSize plan) FastHidingPcs.R_BLK_STEPPED = 897 ∧
    plan.w0.size ≤ 897 * 1024 ∧ 2 * plan.jTable * 64 = 2^19 := by decide +kernel

/-- Table zero uses lanes, table one uses subblocks. -/
def dims (t : Bool) := if t then plan.second else plan.first

structure KeyBlock where
  table : Bool
  group : Nat
  subblock : Nat
  deriving DecidableEq

def KeyBlock.Live (b : KeyBlock) : Prop :=
  b.group < ceilDiv (dims b.table).panels (dims b.table).lanes ∧
  b.subblock < (dims b.table).subblocks

def live (t : Bool) (p w : Nat) : Prop := p < (dims t).panels ∧ w < (dims t).words

def allocated (t : Bool) (p w : Nat) : Prop := p < (dims t).pPad ∧ w < (dims t).wPad

theorem live_allocated (t : Bool) (p w : Nat) (h : live t p w) : allocated t p w := by
  cases t <;> simp [live,allocated,dims,plan] at * <;> omega

def block (t : Bool) (p w : Nat) : KeyBlock :=
  ⟨t, p / (dims t).lanes, w / 512⟩

def keyWord (t : Bool) (p w : Nat) :=
  p % (dims t).lanes * (dims t).words + w % 512

def tensorWord (t : Bool) (p w : Nat) :=
  t.toNat * plan.jTable + p * plan.jPanel + w

/-- Decode the packed column into a panel and ring. A partial group
has no key contribution from its missing panel. -/
def unpack (b : KeyBlock) (q : Nat) : Option (Nat × Nat) :=
  let s := dims b.table
  let lane := q / s.words
  let p := b.group * s.lanes + lane
  let w := b.subblock * 512 + q % s.words
  if q < 512 ∧ lane < s.lanes ∧ p < s.panels ∧ w < s.words then some (p,w)
  else none

theorem coverage (t : Bool) (p w : Nat) (h : live t p w) :
    (block t p w).Live ∧ keyWord t p w < 512 ∧
    unpack (block t p w) (keyWord t p w) = some (p,w) ∧
    tensorWord t p w < 8192 := by
  cases t <;>
    simp [KeyBlock.Live, live, block, keyWord, tensorWord, unpack, dims, plan, ceilDiv] at *
  all_goals omega

theorem ordering (b : KeyBlock) (q p w : Nat) (h : unpack b q = some (p,w)) :
    live b.table p w ∧ block b.table p w = b ∧ keyWord b.table p w = q := by
  rcases b with ⟨t,g,s⟩
  cases t <;> simp [live, block, keyWord, unpack, dims, plan] at *
  all_goals omega

def zBase (t : Bool) :=
  plan.w0.base (plan.cLevels.length + plan.ygLevels.length) + plan.z.base t.toNat

def zWord (t : Bool) (p w : Nat) :=
  (zBase t + p * (dims t).wPad + w, (dims t).zStride)

/-- V5 reads the whole allocated Z rectangle, including the coordinates
tested by V8-pad. Unallocated gaps in the larger J tensor have no store. -/
def tensor (i : Nat) : Option (Nat × Nat) :=
  let t := decide (plan.jTable ≤ i)
  let p := i % plan.jTable / plan.jPanel
  let w := i % plan.jPanel
  if i < 2 * plan.jTable ∧ p < (dims t).pPad ∧ w < (dims t).wPad then
    some (zWord t p w)
  else none

theorem tensor_coverage (t : Bool) (p w : Nat) (h : allocated t p w) :
    tensor (tensorWord t p w) = some (zWord t p w) := by
  have idx :
      decide (plan.jTable ≤ tensorWord t p w) = t ∧
      tensorWord t p w % plan.jTable / plan.jPanel = p ∧
      tensorWord t p w % plan.jPanel = w := by
    cases t <;> simp [tensorWord, allocated, dims, plan] at * <;> omega
  unfold tensor
  simp only [idx.1,idx.2.1,idx.2.2]
  refine ite_eq_left ⟨?_, h⟩
  cases t <;> simp [tensorWord, allocated, dims, plan] at * <;> omega

def cBase (b : KeyBlock) :=
  plan.w0.base 0 + plan.c.base b.table.toNat +
    (b.group * (dims b.table).sbPad + b.subblock) * 1024

def ygBase := plan.w0.base plan.cLevels.length

def segments (b : KeyBlock) (r : Fin foldedTau) : Segments 1024 :=
  { b4 := false
    cBase := cBase b
    cStride := (dims b.table).cStride 1024
    yBase := ygBase + plan.yg.base 0
    gBase := ygBase + plan.yg.base 1
    gStride := plan.gStride
    zWord := fun q => (unpack b q).map (fun pw => zWord b.table pw.1 pw.2)
    response := r }

/-- The C slice still refers to b. Only Z changes to the global tensor
for the projection and Gram checks. -/
def globalSegments (b : KeyBlock) (r : Fin foldedTau) : Segments 1024 :=
  { segments b r with zWord := tensor }

def zRing (t : Bool) (p w : Nat) (r : Fin foldedTau) (d : Fin 2) :=
  zBase t + (2*r.val + d.val) * (dims t).zStride + p * (dims t).wPad + w

theorem z_bounds (t : Bool) (p w : Nat) (h : allocated t p w)
    (r : Fin foldedTau) (d : Fin 2) :
    (if t then 524288 else 655360) ≤ zRing t p w r d ∧
    zRing t p w r d < (if t then 598016 else 692224) := by
  have hr : r.val < 18 := r.isLt
  cases t <;> simp [zRing,zBase,allocated,dims,plan,Shape.zStride,Packed.base] at * <;> omega

/-- In particular no two different challenges or digits alias one another. -/
theorem z_injective {t u : Bool} {p w i j : Nat} (h : allocated t p w) (g : allocated u i j)
    {r s : Fin foldedTau} {d e : Fin 2} (same : zRing t p w r d = zRing u i j s e) :
    t = u ∧ p = i ∧ w = j ∧ r = s ∧ d = e := by
  have hr : r.val < 18 := r.isLt
  have hs : s.val < 18 := s.isLt
  cases t <;> cases u <;>
    simp [zRing,zBase,allocated,dims,plan,Shape.zStride,Packed.base,Fin.ext_iff] at * <;> omega

variable {m : Nat}

def responseValue (x : Blocks m) (t : Bool) (p w : Nat) (r : Fin foldedTau) (c : Fin 64) :=
  logical x (zRing t p w r 0) c.val + 181 * logical x (zRing t p w r 1) c.val

private theorem logical_slot (x : Blocks m) (addr q : Nat) (c : Fin 64) :
    logical x addr (64*q+c.val) = logical x addr c.val := by
  have m64 : (64*q + c.val) % 64 = c.val % 64 := by omega
  have m8 : (64*q + c.val) % 8 = c.val % 8 := by omega
  unfold logical
  split
  · congr 1 <;> apply Fin.ext <;> simp only [m64,m8]
  · rfl

private theorem response_read (s : Segments 1024) (x : Blocks m) (q : Nat)
    (c : Fin 64) (t : Bool) (p w : Nat) (pm : s.b4 = false)
    (a : s.zWord q = some (zWord t p w)) :
    s.z x (64*q+c.val) = responseValue x t p w s.response c := by
  have qeq : (64*q+c.val) / 64 = q := by omega
  simp only [Segments.z,qeq,a,pm,zResponse,zPlanes, Z_BASE, logical_slot]
  have addr (d : Fin 2) :
      (zWord t p w).1 + (2*s.response.val + d.val) * (zWord t p w).2 =
        zRing t p w s.response d := by
    unfold zWord zRing
    dsimp
    ac_rfl
  unfold responseValue
  rw [← addr 0, ← addr 1]
  rfl

/-- All live words of all panels read the same lo and hi from W0 in
both views, even in the second lane and the second key block. -/
theorem same_response (t : Bool) (p w : Nat) (h : live t p w)
    (r : Fin foldedTau) (c : Fin 64) (x : Blocks m) :
    (segments (block t p w) r).z x (64*keyWord t p w+c.val) = responseValue x t p w r c ∧
    (globalSegments (block t p w) r).z x (64*tensorWord t p w+c.val) =
      responseValue x t p w r c := by
  constructor
  · apply response_read _ _ _ _ _ _ _ rfl
    simp only [segments,(coverage t p w h).2.2.1]
    rfl
  · apply response_read _ _ _ _ _ _ _ rfl
    exact tensor_coverage _ _ _ (live_allocated _ _ _ h)

/-- Missing lanes, the unused suffix of the last key block, and unallocated
rings in J read zero, without reading any digit in the gaps. -/
theorem zero_padding (b : KeyBlock) (r : Fin foldedTau) (x : Blocks m) (i : Nat) :
    (unpack b (i/64) = none → (segments b r).z x i = 0) ∧
    (tensor (i/64) = none → (globalSegments b r).z x i = 0) := by
  constructor <;> intro h <;> simp [Segments.z, globalSegments, segments, h]

def cRing (b : KeyBlock) (d : Nat) (a : Fin 1024) :=
  cBase b + d * (dims b.table).cStride 1024 + a.val

theorem c_bounds (b : KeyBlock) (h : b.Live) (d : Nat) (hd : d < 48) (a : Fin 1024) :
    (if b.table then 0 else 262144) ≤ cRing b d a ∧
    cRing b d a < (if b.table then 196608 else 360448) := by
  rcases b with ⟨t,g,s⟩
  cases t <;>
    simp [KeyBlock.Live,ceilDiv,cRing,cBase,dims,plan,Packed.base,Shape.cStride] at * <;> omega

theorem c_injective {b b' : KeyBlock} (h : b.Live) (h' : b'.Live)
    {d e : Nat} (hd : d < 48) (he : e < 48) {a a' : Fin 1024}
    (eq : cRing b d a = cRing b' e a') : b = b' ∧ d = e ∧ a = a' := by
  rcases b with ⟨t,g,s⟩
  rcases b' with ⟨u,i,j⟩
  cases t <;> cases u <;>
    simp [KeyBlock.Live,ceilDiv,cRing,cBase,dims,plan,Packed.base,Shape.cStride,Fin.ext_iff]
      at * <;> omega

def yRing (a : Fin 1024) (j : Fin BIN1_R) (d : Nat) :=
  ygBase + plan.yg.base 0 + a.val * 16 + j.val / 64 + d * (16 * 1024)

def triangle (a b : Fin 1024) :=
  let i := max a.val b.val
  i*(i+1)/2 + min a.val b.val

def gRing (a b : Fin 1024) (d : Nat) :=
  ygBase + plan.yg.base 1 + d * plan.gStride + triangle a b / 64

/-- The image uses rank-major, digit-minor planes. The Y index stops
before the four spare rings of each column. G ends before the masks. -/
theorem slice_bounds (row : Fin (keyDim .pcsUniversal12)) (a b : Fin 1024)
    (j : Fin BIN1_R) (d : Fin 4) (f : Fin 2) :
    4*(row.val/64) + d.val < 48 ∧
    851968 ≤ yRing a j f.val ∧ yRing a j f.val < 884736 ∧ j.val/64 < 12 ∧
    786432 ≤ gRing a b d.val ∧ gRing a b d.val < 851968 ∧ triangle a b < 524800 := by
  have hr : row.val < 768 := row.isLt
  have hj : j.val < 768 := j.isLt
  have hi : max a.val b.val ≤ 1023 := by omega
  have bound := Nat.mul_le_mul hi (Nat.add_le_add_right hi 1)
  simp [yRing, gRing, triangle, ygBase, Packed.base, plan]
  omega

/-- Decompose the same `readout` used by the folded checks. The C address
uses the key block, while the Y and G readouts are shared by all blocks. -/
theorem slices (b : KeyBlock) (r : Fin foldedTau) (v : Rewinds 1024 m)
    (a a' : Fin 1024) (row : Fin (keyDim .pcsUniversal12)) (j : Fin BIN1_R) :
    let o := (segments b r).readout v
    o.C a row.val = word60 (fun d =>
      logical (v none) (cRing b (4*(row.val/64)+d) a) (row.val%64)) ∧
    o.Y a j = logical (v none) (yRing a j 0) j.val +
      1024 * logical (v none) (yRing a j 1) j.val ∧
    o.G a a' = word60 (fun d => logical (v none) (gRing a a' d) (triangle a a')) := by
  exact ⟨rfl,rfl,rfl⟩

def table (t : Bool) := if t then bundle.tables[1] else bundle.tables[0]

/-- Unprojected V8-pad, on the response after combining both planes.
This is required even inside the final live ring. -/
def Padded (r : Fin foldedTau) (x : Blocks m) : Prop :=
  ∀ t p w, allocated t p w → ∀ c : Fin 64,
    (p ≥ (dims t).panels ∨ 64*w+c.val ≥ (table t).numWires) →
    responseValue x t p w r c = 0

theorem tensor_padding (b : KeyBlock) (r : Fin foldedTau) (x : Blocks m) (pad : Padded r x)
    (t : Bool) (p w : Nat) (h : allocated t p w) (c : Fin 64)
    (dead : p ≥ (dims t).panels ∨ 64*w+c.val ≥ (table t).numWires) :
    (globalSegments b r).z x (64*tensorWord t p w+c.val) = 0 :=
  (response_read _ _ _ _ t p w rfl (tensor_coverage _ _ _ h)).trans (pad t p w h c dead)

open PositiveConeGram.Gates

private theorem sum_zero (n : Nat) : finSum (fun _ : Fin n => 0) = 0 := by
  induction n <;> simp [finSum, *]

private theorem tensor_hit (q : Nat) (h : tensor q ≠ none) :
    ∃ t p w, allocated t p w ∧ q = tensorWord t p w := by
  refine ⟨decide (plan.jTable ≤ q),q % plan.jTable / plan.jPanel,q % plan.jPanel,?_⟩
  unfold tensor at h
  dsimp only at h
  split at h
  · rename_i hit
    refine ⟨hit.2,?_⟩
    by_cases e : plan.jTable ≤ q
    · simp [tensorWord,e]
      change 4096 ≤ q at e
      change q < 2*4096 ∧ _ at hit
      simp only [plan]
      omega
    · simp [tensorWord,e]
      change ¬4096 ≤ q at e
      simp only [plan]
      omega
  · exact False.elim (h rfl)

/-- V4 checks on the six individual key images suffice for a *single*
global fold equality across the whole padded J domain. The shortness
and row checks are still hypotheses. The same key is reused in every
group. No global image of a fictitious 2^19-column key is required. -/
theorem global_fold_consistency {key : Key} {bound : Nat} {α : Fin 1024 → Int}
    (r : Fin foldedTau) (v : Rewinds 1024 m)
    (pads : ∀ a, Padded r (v a))
    (checks : ∀ b : KeyBlock, b.Live →
      Folded.FoldCheck .pcsUniversal12 key 32768 bound
        ((segments b r).readout v) α ((segments b r).z (v none))) :
    (∀ b : KeyBlock, (globalSegments b r).z (v none) =
      Folded.mix ((globalSegments b r).readout v).Z α) ∨
    Nonempty (WholeSystemMsisCollision .pcsUniversal12 key 32768) := by
  by_cases col : Nonempty (WholeSystemMsisCollision .pcsUniversal12 key 32768)
  · exact .inr col
  left
  intro b
  funext i
  by_cases gap : tensor (i/64) = none
  · have zero (x : Blocks m) := (zero_padding b r x i).2 gap
    rw [zero]
    change 0 = finSum (fun a => (globalSegments b r).z (v (some a)) i * α a)
    simp only [zero,Int.zero_mul,sum_zero]
  obtain ⟨t,p,w,h,hq⟩ := tensor_hit (i/64) gap
  let c : Fin 64 := ⟨i%64, by omega⟩
  have hi : i = 64 * tensorWord t p w + c.val := by dsimp [c]; omega
  by_cases liveWord : live t p w
  · have cov := coverage t p w liveWord
    have align (x : Blocks m) : (globalSegments b r).z x i =
        (segments (block t p w) r).z x (64 * keyWord t p w + c.val) := by
      rw [hi]
      exact (same_response t p w liveWord r c x).2.trans (same_response t p w liveWord r c x).1.symm
    have chk := (Folded.fold_consistency (checks _ cov.1)).resolve_right col
    rw [align,chk _ (by have := cov.2.1; omega)]
    unfold Folded.mix
    apply congrArg finSum
    funext a
    exact congrArg (· * α a) (align (v (some a))).symm
  have dead : p ≥ (dims t).panels ∨ 64*w+c.val ≥ (table t).numWires := by
    cases t
    · change p ≥ 3 ∨ 64*w+c.val ≥ 8193
      change ¬ (p < 3 ∧ w < 129) at liveWord
      omega
    · change p ≥ 2 ∨ 64*w+c.val ≥ 32769
      change ¬ (p < 2 ∧ w < 513) at liveWord
      omega
  have hz (a) : (globalSegments b r).z (v a) i = 0 := by
    rw [hi]
    exact tensor_padding b r _ (pads a) t p w h c dead
  rw [hz]
  change 0 = finSum (fun a => (globalSegments b r).z (v (some a)) i * α a)
  simp only [hz,Int.zero_mul,sum_zero]

def rows (t : Bool) := if t then 1025 else 2049

/-- Public bits in table-major, row-major order. Both tables use the
complement rows in every panel since each has a partial final panel. -/
def panel (pub : Nat → Bool) (t : Bool) (p : Nat) : Folded.Panel 1024 :=
  { table := table t
    base := 64 * tensorWord t p 0
    publicBits := fun a i =>
      let start := if t then rows false * (table false).publicTies else 0
      pub (start + (p * 1024 + a.val) * (table t).publicTies + i)
    active := if p+1 = (dims t).panels then 1 else 1024
    complements := true
    bounds := by split <;> decide }

def panels (pub : Nat → Bool) :=
  [false,true].flatMap fun t => (List.range (dims t).panels).map (panel pub t)

theorem panel_membership (pub : Nat → Bool) (t : Bool) (p : Nat) (a : Fin 1024) :
    (p < (dims t).panels ∧ a.val < (panel pub t p).active) ↔ p*1024+a.val < rows t := by
  cases t <;> simp [panel,dims,plan,rows] <;> split <;> omega

/-- Every physical SREL wire in every active row reaches the corresponding
coefficient of a live key block through the tensor used for V5–V8. -/
theorem physical_wire (pub : Nat → Bool) (t : Bool) (p : Nat) (a : Fin 1024)
    (row : p*1024+a.val < rows t) (i : Nat) (wire : i < (table t).numWires)
    (b : KeyBlock) (r : Fin foldedTau) (x : Blocks m) :
    panel pub t p ∈ panels pub ∧ a.val < (panel pub t p).active ∧
    (block t p (i/64)).Live ∧
    Folded.localWires (panel pub t p) ((globalSegments b r).z x) i =
      (segments (block t p (i/64)) r).z x (64 * keyWord t p (i/64) + i%64) := by
  obtain ⟨hp,ha⟩ := (panel_membership pub t p a).mpr row
  have h : live t p (i/64) := by
    refine ⟨hp,?_⟩
    cases t
    · change i < 8193 at wire
      change i/64 < 129
      omega
    · change i < 32769 at wire
      change i/64 < 513
      omega
  refine ⟨List.mem_flatMap.mpr ⟨t,by cases t <;> simp,
    List.mem_map.mpr ⟨p,List.mem_range.mpr hp,rfl⟩⟩,ha,(coverage t p _ h).1,?_⟩
  let c : Fin 64 := ⟨i%64, by omega⟩
  have idx : (panel pub t p).base + i = 64 * tensorWord t p (i/64) + c.val := by
    simp only [panel, tensorWord, c]
    omega
  unfold Folded.localWires
  rw [idx]
  exact (same_response t p _ h r c x).2.trans (same_response t p _ h r c x).1.symm

/-- Special soundness for the mixed layout, conditional on the unprojected
integer checks on these very blocks. The conclusion concerns both tables
locally. Link satisfaction requires a separate check of the copy. -/
theorem mixed_layout_sound {key : Key} {bound : Nat} (pub : Nat → Bool)
    (α : Fin foldedTau → Fin 1024 → Int) (v : Rewinds 1024 897)
    (j : Folded.TensorBin1) (width : j.logM = 19)
    (pads : ∀ r a, Padded r (v a))
    (checks : ∀ r, ∀ b : KeyBlock, b.Live →
      Folded.FoldCheck .pcsUniversal12 key 32768 bound
        ((segments b r).readout v) (α r) ((segments b r).z (v none)))
    (basis : ∀ r, Folded.BasisChecks (panels pub) j
      ((globalSegments ⟨false,0,0⟩ r).readout v)) :
    (∀ r, let s := globalSegments ⟨false,0,0⟩ r
          let o := s.readout v
          Folded.TablesValid (panels pub) o.Z ∧
          (∀ a k, o.Y a k = PositiveConeGram.SchwartzZippel.ip (2^19) (j.entry k) (o.Z a)) ∧
          (∀ a b, o.G a b = listDot (Folded.V (panels pub) (o.Z a))
            (Folded.V (panels pub) (o.Z b))) ∧
          s.z (v none) = Folded.mix o.Z (α r)) ∨
    Nonempty (WholeSystemMsisCollision .pcsUniversal12 key 32768) := by
  by_cases col : Nonempty (WholeSystemMsisCollision .pcsUniversal12 key 32768)
  · exact .inr col
  left
  intro r
  obtain ⟨valid,gram,proj⟩ := Folded.basis_extraction (basis r)
  rw [width] at proj
  exact ⟨valid,proj,gram,((global_fold_consistency r v (pads r) (checks r)).resolve_right col) _⟩

end Spliff.WholeSystemSecurity.ReceiptLayout
