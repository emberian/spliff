import Spliff.Srel.Codec

namespace Spliff.Recursion.Direct
open Spliff.Srel

/-- The two halves receive the recomputed nonce and the digest that supplied
the low challenge bits. Each row identifies one pair of physical wires. -/
def digestRow (i : Nat) : SparseRow :=
  { terms := #[(2 + i, 1), (258 + i, -1)] }

def digestTable : TableSpec :=
  { Build.startTable "digest" 512 0 with constraints := (Array.range 256).map digestRow }

def digestBundle : SrelBundle :=
  { name := "direct-digest", tables := #[digestTable] }

def packDigest (bits : Fin 256 → Bool) : ByteArray :=
  ⟨(Array.range 32).map fun i =>
    ((List.range 8).foldl (fun n j => n + (bits (Fin.ofNat 256 (8*i+j))).toNat * 2^j) 0).toUInt8⟩

def readDigest (w : Array Bool) (off : Nat) : ByteArray :=
  packDigest fun i => w[off+i.val]!

theorem digest_rows_sound (w : Array Bool)
    (rows : ∀ i (h : i < digestTable.constraints.size),
      RowSatisfied w digestTable.constraints[i]) :
    readDigest w 2 = readDigest w 258 := by
  apply congrArg packDigest
  funext ⟨i, hi⟩
  have h := (rows i (by simpa [digestTable] using hi)).2
  have hkind : (RowKind.linear == RowKind.weighted) = false := rfl
  simp [digestTable, digestRow, evalTermsInt, hkind] at h
  change w[2+i]! = w[258+i]!
  cases a : w[2+i]! <;> cases b : w[258+i]! <;> simp [a,b] at h ⊢

/-- Physical addresses use (table, row, wire) in the SREL key. -/
abbrev Memory := Nat → Nat → Array Bool

def bitAt (m : Memory) (p : Port) : Bool := (m p.table p.row)[p.wire]!

def offset (p : Port) (row bit : Nat) : Port :=
  ⟨p.table, p.row + row, p.wire + bit⟩

def copySatisfied (m : Memory) : WireLink → Prop
  | .copy a b n => ∀ i, i < n → bitAt m (offset a 0 i) = bitAt m (offset b 0 i)
  | .copyStride a b n count da db => ∀ j, j < count → ∀ i, i < n →
    bitAt m (offset a (j*da) i) = bitAt m (offset b (j*db) i)
  | _ => True

/-- A route is evidence from the wiring, independently of the assignment.
Fanout is represented by two paths through the first physical occurrence. -/
inductive Route (links : Array WireLink) : Port → Port → Prop
  | same (a) : Route links a a
  | copy {a b n i} (mem : WireLink.copy a b n ∈ links) (hi : i < n) :
      Route links (offset a 0 i) (offset b 0 i)
  | stride {a b n count da db i j} (mem : WireLink.copyStride a b n count da db ∈ links)
      (hj : j < count) (hi : i < n) :
      Route links (offset a (j*da) i) (offset b (j*db) i)
  | reverse {a b} (edge : Route links a b) : Route links b a
  | join {a b c} (left : Route links a b) (right : Route links b c) : Route links a c

theorem route_sound {m : Memory} {links : Array WireLink} {a b : Port}
    (sat : ∀ l ∈ links, copySatisfied m l) (path : Route links a b) :
    bitAt m a = bitAt m b := by
  induction path with
  | same => rfl
  | copy mem hi => exact sat _ mem _ hi
  | stride mem hj hi => exact sat _ mem _ hj _ hi
  | reverse _ ih => exact ih.symm
  | join _ _ left right => exact left.trans right

structure Routing where
  memory : Memory
  links : Array WireLink
  table : Nat
  row : Nat
  nonce : Fin 256 → Port
  challenge : Fin 256 → Port

def Routing.digest (r : Routing) := r.memory r.table r.row
def Routing.read (r : Routing) (ports : Fin 256 → Port) :=
  packDigest (fun i => bitAt r.memory (ports i))

structure DigestRows (r : Routing) : Prop where
  copies : ∀ l ∈ r.links, copySatisfied r.memory l
  nonce : ∀ i, Route r.links (r.nonce i) ⟨r.table, r.row, 2+i.val⟩
  challenge : ∀ i, Route r.links (r.challenge i) ⟨r.table, r.row, 258+i.val⟩
  width : r.digest.size = digestTable.numWires
  rows : ∀ i (hi : i < digestTable.constraints.size),
    RowSatisfied r.digest digestTable.constraints[i]

theorem nonce_rows_sound {r : Routing} (h : DigestRows r) :
    r.read r.nonce = r.read r.challenge := by
  have routed (src : Fin 256 → Port) (off : Nat)
      (path : ∀ i, Route r.links (src i) ⟨r.table, r.row, off+i.val⟩) :
      r.read src = readDigest r.digest off := by
    apply congrArg packDigest
    funext i
    exact route_sound h.copies (path i)
  rw [routed _ 2 h.nonce, routed _ 258 h.challenge]
  exact digest_rows_sound _ h.rows

end Spliff.Recursion.Direct
