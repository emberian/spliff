import Spliff.WholeSystemSecurity

/-!
# Bundle obligations on the folded opening

A panel names part of a column, while an SREL port names a physical row.
Here both resolve to the same bit array. The hypotheses are *separated*
identities (all row points, each limb or read separately) after link
sumcheck and opening consistency. Deriving those identities from one
masked ledger, or sampling a family of accepting forks, is a separate step.
-/
namespace Spliff.WholeSystemSecurity.Folded.Bundle
open Spliff.Srel Table Spliff.UnifiedProtocol Spliff.SingleRingZeroBridge
open Spliff.SingleRingZeroBridge.Slot PositiveConeGram.Gates
open PositiveConeGram.SchwartzZippel Lean.Grind

set_option autoImplicit false
set_option maxHeartbeats 800000

variable {K : Nat}

structure Grid (K : Nat) where
  s : SrelBundle
  active : Array Nat
  stmt : ByteArray
  positive : 0 < K

namespace Grid

variable (g : Grid K)

def count (t : Nat) := g.active.getD t 0

def spec (t : Nat) := g.s.tables.getD t { name := "" }

def col (r : Nat) : Fin K := ⟨r % K, Nat.mod_lt _ g.positive⟩

/-- Each table contributes ceil(n/K) panels, without ring alignment gaps. -/
def offset (t : Nat) :=
  (List.range t).foldl (fun acc i =>
    acc + ((g.count i + K - 1) / K) * (g.spec i).numWires) 0

def base (t r : Nat) := g.offset t + r / K * (g.spec t).numWires

def row (W : Fin K → Wires) (t r : Nat) :=
  decode (g.spec t) (fun i => W (g.col r) (g.base t r + i))

/-- The public statement, row counts and physical coordinates used in the
selector forks. Each live row must be covered by its actual panel. -/
structure Aligned (panels : List (Panel K)) : Prop where
  size : g.active.size = g.s.tables.size
  nonempty : 0 < g.s.tables.size
  framed : verifyStatementTrailer g.s g.active g.stmt
  live : ∀ t, t < g.s.tables.size → 0 < g.count t
  cover : ∀ t : Fin g.s.tables.size, ∀ r, r < g.count t.val →
    ∃ p ∈ panels, p.table = g.spec t.val ∧ p.base = g.base t.val r ∧
      p.active = min K (g.count t.val - K * (r / K)) ∧
      p.publicBits (g.col r) = Direct.rowPublic g.s g.active g.stmt t r

def RowsHold (W : Fin K → Wires) :=
  ∀ t : Fin g.s.tables.size, ∀ r, r < g.count t.val →
    Satisfies (g.spec t.val) (Direct.rowPublic g.s g.active g.stmt t r) (g.row W t.val r)

theorem rows_hold {panels : List (Panel K)} {W : Fin K → Wires}
    (layout : g.Aligned panels) (valid : TablesValid panels W) : g.RowsHold W := by
  intro t r hr
  obtain ⟨p,hp,table,base,span,pub⟩ := layout.cover t r hr
  have live : (g.col r).val < p.active := by
    rw [span]
    change r % K < _
    have := Nat.mod_add_div r K
    have := Nat.mod_lt r g.positive
    omega
  have h := valid p hp (g.col r)
  dsimp only at h
  rw [ite_eq_left live,table,pub] at h
  unfold localWires at h
  rwa [base] at h

/-- In the final partial panel the unused columns are zero in the
integer opening itself, before the test for equality to one in decode. -/
def Padding (W : Fin K → Wires) :=
  ∀ t, t < g.s.tables.size → ∀ q, K*q < g.count t →
    ∀ a : Fin K, g.count t ≤ K*q + a.val → ∀ i, i < (g.spec t).numWires →
      W a (g.offset t + q * (g.spec t).numWires + i) = 0

theorem padding {panels : List (Panel K)} {W : Fin K → Wires}
    (layout : g.Aligned panels) (valid : TablesValid panels W) : g.Padding W := by
  intro t ht q hq a ha i hi
  obtain ⟨p,hp,tab,addr,span,_⟩ := layout.cover ⟨t,ht⟩ (K*q) hq
  change p.active = min K (g.count t - K * (K*q / K)) at span
  rw [Nat.mul_div_cancel_left _ g.positive] at span
  have inactive : ¬ a.val < p.active := by omega
  have h := valid p hp a
  dsimp only at h
  rw [ite_eq_right inactive,tab] at h
  have result := h i hi
  unfold localWires at result
  rwa [addr,base,Nat.mul_div_cancel_left _ g.positive] at result

def Fits (t wire bits : Nat) :=
  t < g.s.tables.size ∧ 0 < bits ∧ wire + bits ≤ (g.spec t).numWires

def PortsFit (a : Port) (bits count step : Nat) :=
  g.Fits a.table a.wire bits ∧ 0 < count ∧
  ∀ i, i < count → a.row + i * step < g.count a.table

end Grid

/-- Little-endian unsigned value. -/
def packBits : Nat → (Nat → Bool) → Nat
  | 0, _ => 0
  | n+1, f => (f 0).toNat + 2 * packBits n (fun i => f (i+1))

theorem packBits_lt (n : Nat) (f : Nat → Bool) : packBits n f < 2^n := by
  induction n generalizing f with
  | zero => exact Nat.zero_lt_one
  | succ n ih =>
    have := ih (fun i => f (i+1))
    rw [packBits, Nat.pow_succ]
    cases f 0 <;> simp only [Bool.toNat_true, Bool.toNat_false] <;> omega

theorem packBits_inj (n : Nat) (f h : Nat → Bool) (eq : packBits n f = packBits n h) :
    ∀ j, j < n → f j = h j := by
  induction n generalizing f h with
  | zero => intro j hj; omega
  | succ n ih =>
    rw [packBits,packBits] at eq
    have heads : f 0 = h 0 := by
      cases hf : f 0 <;> cases hh : h 0 <;> simp only [hf,hh,Bool.toNat_true,Bool.toNat_false] at eq <;>
        first | rfl | omega
    rw [heads] at eq
    intro j hj
    cases j with
    | zero => exact heads
    | succ j => exact ih (fun i => f (i+1)) (fun i => h (i+1)) (by omega) j (by omega)

abbrev Bits := Nat → Nat → Bool

def limb (bits : Nat) (f : Bits) (off r : Nat) : Int :=
  packBits (min 32 (bits-off)) (fun j => f r (off+j))

private theorem limb_bound (bits : Nat) (f : Bits) (off r : Nat) :
    0 ≤ limb bits f off r ∧ limb bits f off r < 2^32 := by
  have h := Nat.lt_of_lt_of_le (packBits_lt (min 32 (bits-off)) (fun j => f r (off+j)))
    (Nat.pow_le_pow_right (by decide : 0 < 2) (Nat.min_le_left _ _))
  unfold limb
  omega

/-- One equation per 32-bit limb, including the last short limb. Fixed
links are singleton runs. Pinning scales the public limb by live mass. -/
def CopyTest (bits count a b da db : Nat) (f h : Bits) :=
  ∃ m : Nat, count ≤ 2^m ∧ ∀ k, 32*k < bits → ∀ r : List E4, r.length = m →
    linkEval count (fun i => limb bits f (32*k) (a+i*da)) r =
    linkEval count (fun i => limb bits h (32*k) (b+i*db)) r

def PinTest (bits count a da value : Nat) (f : Bits) :=
  ∃ m : Nat, count ≤ 2^m ∧ ∀ k, 32*k < bits → ∀ r : List E4, r.length = m →
    linkEval count (fun i => limb bits f (32*k) (a+i*da)) r =
      mle (fun i => if i < count then (1 : E4) else 0) r *
        embedE4 (limb bits (fun _ => value.testBit) (32*k) 0)

private theorem bit_of_limbs {bits a b : Nat} {f h : Bits}
    (eq : ∀ k, 32*k < bits → limb bits f (32*k) a = limb bits h (32*k) b) :
    ∀ j, j < bits → f a j = h b j := by
  intro j hj
  let off := 32 * (j / 32)
  have lo : off ≤ j := by unfold off; omega
  have hi : j-off < min 32 (bits-off) := by unfold off; omega
  have e := Int.ofNat_inj.mp (eq (j/32) (by omega))
  have bit := packBits_inj (min 32 (bits-off)) (fun i => f a (off+i))
    (fun i => h b (off+i)) e (j-off) hi
  rwa [Nat.add_sub_of_le lo] at bit

theorem copy_sound {bits count a b da db : Nat} {f h : Bits}
    (check : CopyTest bits count a b da db f h) :
    ∀ i, i < count → ∀ j, j < bits → f (a+i*da) j = h (b+i*db) j := by
  obtain ⟨m,fit,test⟩ := check
  intro i hi
  apply bit_of_limbs (bits := bits)
  intro k hk
  exact (hotwire_copy_stride_iff m count a b da db fit (limb bits f (32*k))
    (limb bits h (32*k)) (fun _ _ => ⟨(limb_bound ..).1,(limb_bound ..).2,limb_bound ..⟩)).mp
    (test k hk) i hi

theorem pin_sound {bits count a da value : Nat} {f : Bits}
    (check : PinTest bits count a da value f) :
    ∀ i, i < count → ∀ j, j < bits → f (a+i*da) j = value.testBit j := by
  obtain ⟨m,fit,test⟩ := check
  intro i hi
  apply bit_of_limbs (bits := bits) (h := fun _ => value.testBit) (b := 0)
  intro k hk
  exact (hotwire_pin_stride_iff m count a da fit (limb bits f (32*k))
    (limb bits (fun _ => value.testBit) (32*k) 0) (limb_bound ..)
    (fun _ _ => limb_bound ..)).mp (test k hk) i hi

def ProductTest (n u v : Nat) (a b dst : Bits) :=
  ∃ m : Nat, n ≤ 2^m ∧ u+v ≤ 59 ∧ ∀ r : List E4, r.length = m →
    mle (fun i => linkColumn n (fun j => packBits u (a j)) i *
      linkColumn n (fun j => packBits v (b j)) i) r =
        linkEval n (fun i => packBits (u+v) (dst i)) r

theorem product_sound {n u v : Nat} {a b dst : Bits} (test : ProductTest n u v a b dst) :
    ∀ i, i < n → packBits u (a i) * packBits v (b i) = packBits (u+v) (dst i) := by
  obtain ⟨m,fit,width,eq⟩ := test
  exact (hotwire_product_iff m n u v fit width (fun i => packBits u (a i))
    (fun i => packBits v (b i)) (fun i => packBits (u+v) (dst i))
    (fun i _ => ⟨packBits_lt ..,packBits_lt ..,packBits_lt ..⟩)).mp eq

/-! The uniform marker is a single modular equation on the recovered
Gram entries. Use the combined cone as one block, then recover all its
physical coordinates, including those in tables after the first one. -/

private theorem flat_length {α : Type} (l : List α) {f h : α → List Int}
    (len : ∀ a, (f a).length = (h a).length) :
    (l.flatMap f).length = (l.flatMap h).length := by
  induction l <;> simp [*]

private theorem flat_eq {α : Type} {l : List α} {f h : α → List Int}
    (len : ∀ a, (f a).length = (h a).length) (e : l.flatMap f = l.flatMap h) :
    ∀ a ∈ l, f a = h a := by
  induction l with
  | nil => simp
  | cons x xs ih =>
    rw [List.flatMap_cons,List.flatMap_cons] at e
    obtain ⟨first,tail⟩ := List.append_inj e (len x)
    intro a ha
    cases ha with
    | head => exact first
    | tail _ ht => exact ih tail a ht

private theorem phys_len (w v : Wires) (extra : Bool) (i : Nat) :
    (physicalRows w extra i).length = (physicalRows v extra i).length := by
  cases extra <;> rfl

private theorem cone_length (t : TableSpec) (w v : Wires) (extra : Bool) :
    (cone t w extra).length = (cone t v extra).length := by
  unfold cone
  rw [List.length_append,List.length_append,flat_length _ (phys_len w v extra)]
  apply congrArg (Nat.add _)
  apply flat_length
  intro gate
  unfold virtual
  cases gate.kind <;> try rfl
  simp only [factorChecks,List.length_append]
  repeat' first | rfl | split

private theorem decoded_eq {panels : List (Panel K)} {x y : Wires}
    (e : V panels x = V panels y) (p : Panel K) (hp : p ∈ panels) :
    decode p.table (localWires p x) = decode p.table (localWires p y) := by
  unfold V at e
  have hc := flat_eq (fun q : Panel K => cone_length q.table (localWires q x)
    (localWires q y) q.complements) e p hp
  unfold cone at hc
  have he := phys_len (localWires p x) (localWires p y) p.complements
  have hs := flat_eq he (List.append_inj hc (flat_length _ he)).1
  have physical (i) (hi : i < p.table.numWires) : localWires p x i = localWires p y i := by
    have same := hs i (List.mem_range.mpr hi)
    unfold physicalRows at same
    split at same <;> exact (List.cons.inj same).1
  apply Array.ext
  · simp [decode]
  intro i hi _
  have bound : i < p.table.numWires := by simpa [decode] using hi
  simp [decode,physical i bound]

private theorem cone_bits {panels : List (Panel K)} {o : Openings K} {j : TensorBin1}
    (basis : BasisChecks panels j o) (a : Fin K) :
    ∀ x ∈ V panels (o.Z a), Bit x := by
  have self (l : List Int) : listDot l l = sqNorm l := by
    induction l <;> simp [listDot,sqNorm, *]
  let v := V panels (o.Z a)
  have diag : sqNorm v = v.sum :=
    (self v).symm.trans ((basis.v7 a a).trans (basis.v6 a))
  exact (shared_gram_diagonal_iff [v]).mp (by simpa using diag) v (.head _)

namespace Grid

variable (g : Grid K) {panels : List (Panel K)} {o : Openings K} {j : TensorBin1}

/-- Projected reads of decoded bits also read the exact integer coordinates
of the opened columns, including for rows past the first panel. -/
def Coordinates (Z : Fin K → Wires) :=
  ∀ t, t < g.s.tables.size → ∀ r, r < g.count t → ∀ i, i < (g.spec t).numWires →
    ((g.row Z t r)[i]!.toNat : Int) = Z (g.col r) (g.base t r+i)

theorem coordinates (layout : g.Aligned panels) (basis : BasisChecks panels j o) :
    g.Coordinates o.Z := by
  intro t ht r hr i hi
  obtain ⟨p,hp,tab,addr,_,_⟩ := layout.cover ⟨t,ht⟩ r hr
  have bound : i < p.table.numWires := by rw [tab]; exact hi
  have bit : Bit (localWires p (o.Z (g.col r)) i) :=
    cone_bits basis (g.col r) _ (List.mem_flatMap.mpr ⟨p,hp,
      List.mem_append_left _ (List.mem_flatMap.mpr ⟨i,List.mem_range.mpr bound,
        by cases p.complements <;> exact .head _⟩)⟩)
  change p.base = g.base t r at addr
  unfold localWires at bit
  rw [addr] at bit
  have size : i < (g.row o.Z t r).size := by simpa [row,decode] using hi
  rw [getElem!_pos (g.row o.Z t r) i size]
  rcases bit with h | h <;> simp [row,decode,h]

def UniformTest (ps : List (Panel K)) (openings : Openings K) :=
  ∃ L, 1 ≤ L ∧ L ≤ K ∧ (∀ t, t < g.s.tables.size → g.count t = L) ∧
    (V ps (openings.Z (g.col 0))).length * (L-1) < P60 ∧
    offDiagChainSum L (fun a b => openings.G (g.col a) (g.col b)) % (P60 : Int) = 0

def Uniform (W : Fin K → Wires) :=
  ∀ t, t < g.s.tables.size → ∀ r, r < g.count t → g.row W t r = g.row W t 0

theorem uniform_sound (layout : g.Aligned panels) (basis : BasisChecks panels j o)
    (test : g.UniformTest panels o) : g.Uniform o.Z := by
  obtain ⟨L,pos,fit,counts,budget,zero⟩ := test
  let v := fun a => V panels (o.Z (g.col a))
  have bits : ∀ p ∈ [v], ∀ a, a < L → ∀ x ∈ p a, Bit x := by
    intro p hp a _
    rw [List.mem_singleton.mp hp]
    exact cone_bits basis _
  have len : ∀ p ∈ [v], ∀ a, a < L → (p a).length = (p 0).length := by
    intro p hp a _
    rw [List.mem_singleton.mp hp]
    unfold v V
    exact flat_length _ (fun q => cone_length q.table _ _ q.complements)
  have gram : globalGram [v] = fun a b => o.G (g.col a) (g.col b) := by
    funext a b
    simpa [globalGram,dotList,v] using basis.v7 (g.col a) (g.col b)
  have eq := (off_diag_chain_folded_no_wrap L [v] pos bits len
    (by simpa [v] using budget)).2.2.mp (by rw [gram]; exact zero) v (.head _)
  intro t ht r hr
  obtain ⟨p,hp,tab,addr,_,_⟩ := layout.cover ⟨t,ht⟩ r hr
  have lt : r < L := (counts t ht) ▸ hr
  have div : r / K = 0 := Nat.div_eq_of_lt (Nat.lt_of_lt_of_le lt fit)
  have h := decoded_eq (eq r lt) p hp
  change p.table = g.spec t at tab
  change p.base = g.base t r at addr
  unfold localWires at h
  simpa only [row,tab,addr,base,div,Nat.zero_div] using h

end Grid

/-- The row identity for a signed read. The no-wrap premise matters for
accumulated Twist deltas even when the physical output has only 32 bits. -/
def ReadTest (n : Nat) (src dst : Nat → Int) :=
  (∀ i, i < n → (src i - dst i).natAbs < P60) ∧
  ∃ m : Nat, n ≤ 2^m ∧ ∀ r : List E4, r.length = m → linkEval n src r = linkEval n dst r

theorem read_sound {n : Nat} {src dst : Nat → Int} (test : ReadTest n src dst) :
    ∀ i, i < n → src i = dst i := by
  obtain ⟨small,m,fit,eq⟩ := test
  intro i hi
  have e := (mle_eq_iff m (linkColumn n src) (linkColumn n dst)).mp eq i
    (Nat.lt_of_lt_of_le hi fit)
  simp only [linkColumn,hi,↓reduceIte,embedE4] at e
  have zero : embedE4 (src i - dst i) = 0 := by
    unfold embedE4
    rw [Int.sub_eq_add_neg,Ring.intCast_add,Ring.intCast_neg,e]
    grind only
  exact Int.sub_eq_zero.mp (Int.eq_zero_of_dvd_of_natAbs_lt_natAbs
    (Int.dvd_of_emod_eq_zero (residueE4 _ zero)) (small i hi))

namespace Grid

variable (g : Grid K) (W : Fin K → Wires)

def bits (t wire : Nat) : Bits := fun r j => (g.row W t r)[wire+j]!

def value (t wire n : Nat) (r : Nat) : Int := packBits n (g.bits W t wire r)

def pointer (t : Nat) (cs : Array OneHotChunkSpec) (r : Nat) : List ShoutChunk :=
  cs.toList.map fun c =>
    ⟨c.logWidth.toNat,fun i => (g.bits W t c.baseWire r i.val).toNat⟩

/-- Registered chunks can include addresses beyond TableSpec.onehotChunks.
Their live one-hot sums are additional linear port checks. -/
def Addresses (t : Nat) (cs : Array OneHotChunkSpec) :=
  t < g.s.tables.size ∧
  (∀ c ∈ cs.toList, c.logWidth ≤ 29 ∧ g.Fits t c.baseWire (2^c.logWidth.toNat)) ∧
  ∀ r, r < g.count t → ∀ c ∈ g.pointer W t cs r, c.valid

def addr (mem : TwistMemSpec) (r : Nat) :=
  shoutIndex (g.pointer W mem.accessorTable mem.addrChunks r)

def delta (mem : TwistMemSpec) (r : Nat) : Int :=
  (mem.deltaWires.toList.map fun x =>
    x.2.toInt * ((g.row W mem.accessorTable r)[x.1]!.toNat : Int)).sum

def romValue (col : Array Int64) (i : Nat) : Int := (col.getD i 0).toInt

def bindings : List WireLink :=
  match g.s.hotwire with
  | none => []
  | some hw => hw.bindings.toList

/-- Every non-unary ROM column and Twist trace must have a consumer.
A unary ROM contributes only a one-hot pointer. Regions and virtual
operands require the separate cycle and state argument. -/
structure Supported : Prop where
  noRegions : ∀ hw, g.s.hotwire = some hw → hw.regions = #[] ∧ hw.virtualReads = #[]
  roms : ∀ i : Fin g.s.shoutRoms.size, let rom := g.s.shoutRoms[i]
    g.Addresses W rom.readerTable rom.addrChunks ∧
    ∀ j : Fin rom.valueCols.size, 2 ≤ rom.addrChunks.size →
      ∃ w n, WireLink.rom i.val j.val w n ∈ g.bindings
  memories : ∀ i : Fin g.s.twistMemories.size, let mem := g.s.twistMemories[i]
    g.Addresses W mem.accessorTable mem.addrChunks ∧
    (∀ x ∈ mem.deltaWires.toList, x.1 < (g.spec mem.accessorTable).numWires) ∧
    ∃ w n, WireLink.memory i.val w n ∈ g.bindings

def CopyFits (a b : Port) (n c da db : Nat) :=
  g.PortsFit a n c da ∧ g.PortsFit b n c db

def PinFits (a : Port) (n v c da : Nat) :=
  g.PortsFit a n c da ∧ n ≤ 64 ∧ v < 2^n

def Scoped : WireLink → Prop
  | .copy a b n => g.CopyFits a b n 1 0 0
  | .pin a n v => g.PinFits a n.toNat v.toNat 1 0
  | .copyStride a b n c da db => 2 ≤ c ∧ 0 < da ∧ 0 < db ∧ g.CopyFits a b n c da db
  | .pinStride a n v c da => 2 ≤ c ∧ 0 < da ∧ g.PinFits a n.toNat v.toNat c da
  | .product t a b dst u v =>
    g.Fits t a u.toNat ∧ g.Fits t b v.toNat ∧ g.Fits t dst (u.toNat + v.toNat)
  | .uniformColumns => True
  | .rom i j w n =>
    ∃ rom col, g.s.shoutRoms[i]? = some rom ∧ rom.valueCols[j]? = some col ∧
      n.toNat ≤ 32 ∧ g.Fits rom.readerTable w n.toNat ∧ 2 ≤ rom.addrChunks.size ∧
      (∀ r, r < g.count rom.readerTable →
        shoutSize (g.pointer W rom.readerTable rom.addrChunks r) = col.size) ∧
      ∀ k, k < col.size → 0 ≤ romValue col k ∧ romValue col k < 2^n.toNat
  | .memory i w n =>
    ∃ mem, g.s.twistMemories[i]? = some mem ∧ n.toNat ≤ 32 ∧ g.Fits mem.accessorTable w n.toNat
  | .virtualRead .. => False

/-- A reduction identity for each descriptor on the selector openings. -/
def Projected (ps : List (Panel K)) (o : Openings K) : WireLink → Prop
  | .copy a b n => CopyTest n 1 a.row b.row 0 0 (g.bits o.Z a.table a.wire) (g.bits o.Z b.table b.wire)
  | .pin a n v => PinTest n.toNat 1 a.row 0 v.toNat (g.bits o.Z a.table a.wire)
  | .copyStride a b n c da db =>
    CopyTest n c a.row b.row da db (g.bits o.Z a.table a.wire) (g.bits o.Z b.table b.wire)
  | .pinStride a n v c da => PinTest n.toNat c a.row da v.toNat (g.bits o.Z a.table a.wire)
  | .product t a b dst u v =>
    ProductTest (g.count t) u.toNat v.toNat (g.bits o.Z t a) (g.bits o.Z t b) (g.bits o.Z t dst)
  | .uniformColumns => g.UniformTest ps o
  | .rom i j w n =>
    ∀ rom col, g.s.shoutRoms[i]? = some rom → rom.valueCols[j]? = some col →
      ReadTest (g.count rom.readerTable)
        (fun r => shoutRead (g.pointer o.Z rom.readerTable rom.addrChunks r) (romValue col))
        (g.value o.Z rom.readerTable w n.toNat)
  | .memory i w n =>
    ∀ mem, g.s.twistMemories[i]? = some mem →
      ReadTest (g.count mem.accessorTable)
        (fun r => twistValue (g.addr o.Z mem) (g.delta o.Z mem) r (g.addr o.Z mem r))
        (g.value o.Z mem.accessorTable w n.toNat)
  | .virtualRead .. => False

/-- Bitwise copies and pins, exact integer products, equality of decoded
rows, direct ROM lookup and reads from the previous write at each address. -/
def Holds : WireLink → Prop
  | .copy a b n => ∀ j, j < n → g.bits W a.table a.wire a.row j = g.bits W b.table b.wire b.row j
  | .pin a n v => ∀ j, j < n.toNat → g.bits W a.table a.wire a.row j = v.toNat.testBit j
  | .copyStride a b n c da db =>
    ∀ i, i < c → ∀ j, j < n →
      g.bits W a.table a.wire (a.row+i*da) j = g.bits W b.table b.wire (b.row+i*db) j
  | .pinStride a n v c da =>
    ∀ i, i < c → ∀ j, j < n.toNat → g.bits W a.table a.wire (a.row+i*da) j = v.toNat.testBit j
  | .product t a b dst u v =>
    ∀ r, r < g.count t → packBits u.toNat (g.bits W t a r) * packBits v.toNat (g.bits W t b r) =
      packBits (u.toNat + v.toNat) (g.bits W t dst r)
  | .uniformColumns => g.Uniform W
  | .rom i j w n =>
    ∃ rom col, g.s.shoutRoms[i]? = some rom ∧ rom.valueCols[j]? = some col ∧
      ∀ r, r < g.count rom.readerTable →
        let index := shoutIndex (g.pointer W rom.readerTable rom.addrChunks r)
        index < col.size ∧ g.value W rom.readerTable w n.toNat r = romValue col index
  | .memory i w n =>
    ∃ mem, g.s.twistMemories[i]? = some mem ∧
      let read := g.value W mem.accessorTable w n.toNat
      let write := fun r => read r + g.delta W mem r
      ∀ r, r < g.count mem.accessorTable →
        read r = twistState (g.addr W mem) write r (g.addr W mem r)
  | .virtualRead .. => False

variable {panels : List (Panel K)} {o : Openings K} {j : TensorBin1}

theorem link_sound (layout : g.Aligned panels) (basis : BasisChecks panels j o)
    (scope : g.Supported o.Z) (l : WireLink) (ok : g.Scoped o.Z l)
    (test : g.Projected panels o l) : g.Holds o.Z l := by
  cases l <;> simp only [Scoped,Projected,Holds] at ok test ⊢
  case copy => exact copy_sound test 0 Nat.zero_lt_one
  case pin => exact pin_sound test 0 Nat.zero_lt_one
  case copyStride => exact copy_sound test
  case pinStride => exact pin_sound test
  case product => exact product_sound test
  case uniformColumns => exact g.uniform_sound layout basis test
  case rom i colIdx w n =>
    obtain ⟨rom,col,hr,hc,_,_,_,size,_⟩ := ok
    obtain ⟨hi,hrom⟩ := Array.getElem?_eq_some_iff.mp hr
    have valid : g.Addresses o.Z rom.readerTable rom.addrChunks := by
      rw [← hrom]
      exact (scope.roms ⟨i,hi⟩).1
    refine ⟨rom,col,hr,hc,?_⟩
    intro r live
    obtain ⟨lt,read⟩ := shout_multi_chunk _ (valid.2.2 r live)
    exact ⟨Nat.lt_of_lt_of_eq lt (size r live),
      (read_sound (test rom col hr hc) r live).symm.trans (read (romValue col))⟩
  case memory i w n =>
    obtain ⟨mem,hm,_,_⟩ := ok
    let read := g.value o.Z mem.accessorTable w n.toNat
    let write := fun r => read r + g.delta o.Z mem r
    have state := (twist_read_write_iff (g.count mem.accessorTable)
      (g.addr o.Z mem) (g.delta o.Z mem) read write).mp
      (fun r hr => ⟨(read_sound (test mem hm) r hr).symm, by unfold write; omega⟩)
    exact ⟨mem,hm,fun r hr => (state.1 r hr).1⟩

/-- Local satisfaction retains zero padding on every selector panel.
RowsHold identifies every physical live row and its dense public slice. -/
structure BundleValid (ps : List (Panel K)) (Z : Fin K → Wires) : Prop where
  aligned : g.Aligned ps
  tables : TablesValid ps Z
  rows : g.RowsHold Z
  coordinates : g.Coordinates Z
  padding : g.Padding Z
  supported : g.Supported Z
  links : ∀ l ∈ g.bindings, g.Scoped Z l ∧ g.Holds Z l

theorem bundle_valid (layout : g.Aligned panels) (basis : BasisChecks panels j o)
    (scope : g.Supported o.Z)
    (links : ∀ l ∈ g.bindings, g.Scoped o.Z l ∧ g.Projected panels o l) :
    g.BundleValid panels o.Z := by
  have tables := (basis_extraction basis).1
  refine ⟨layout,tables,g.rows_hold layout tables,g.coordinates layout basis,
    g.padding layout tables,scope,?_⟩
  intro l hl
  obtain ⟨ok,test⟩ := links l hl
  exact ⟨ok,g.link_sound layout basis scope l ok test⟩

/-- Special soundness with one additional short fold. Every panel must
lie inside the prefix on which the key enforces consistency. -/
theorem opened_bundle_sound {id : DeployedKeyId} {key : Key} {n b : Nat}
    {α : Fin K → Int} {z : Vec}
    (layout : g.Aligned panels) (basis : BasisChecks panels j o)
    (scope : g.Supported o.Z)
    (links : ∀ l ∈ g.bindings, g.Scoped o.Z l ∧ g.Projected panels o l)
    (inside : ∀ p ∈ panels, p.base + p.table.numWires ≤ n)
    (extra : FoldCheck id key n b o α z) :
    (g.BundleValid panels o.Z ∧
      (∀ a d, o.G a d = listDot (V panels (o.Z a)) (V panels (o.Z d))) ∧
      (∀ a r, o.Y a r = ip (2^j.logM) (j.entry r) (o.Z a)) ∧
      (∀ p ∈ panels, ∀ i, i < p.table.numWires →
        localWires p z i = localWires p (mix o.Z α) i)) ∨
      Nonempty (WholeSystemMsisCollision id key n) := by
  apply (opened_folds_sound basis extra).imp_left
  rintro ⟨_,gram,proj,same⟩
  refine ⟨g.bundle_valid layout basis scope links,gram,proj,?_⟩
  intro p hp i hi
  exact same (p.base+i) (Nat.lt_of_lt_of_le (Nat.add_lt_add_left hi _) (inside p hp))

end Grid

end Spliff.WholeSystemSecurity.Folded.Bundle
