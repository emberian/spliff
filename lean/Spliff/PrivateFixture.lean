import Spliff.FoldedBinding

/-! Two PM60 tables with the same public outputs and distinct private inputs.
Wire 2 is the public product of private wires 3 and 4. A copy constrains
wire 3 of the final row of each table, both at column zero of panel one. -/
namespace Spliff.WholeSystemSecurity.PrivateFixture

open Srel Folded Table
set_option autoImplicit false

def table (t : Bool) : TableSpec where
  name := if t then "right" else "left"
  numWires := 5
  publicTies := 1
  numHints := 2
  constraints := #[⟨#[(2,1)], .product 3 4⟩]
  forwardSchedule := #[.hint 3 0, .hint 4 1]

def link : WireLink := .copy ⟨0,128,3⟩ ⟨1,128,3⟩ 1

def bundle : SrelBundle :=
  { name := "linked-private-products"
    tables := #[table false, table true]
    hotwire := some ⟨#[], #[], #[link]⟩ }

def grid (stmt : ByteArray) : Bundle.Grid 128 := ⟨bundle, #[129,129], stmt, by decide⟩

def panel (pub : Nat → Bool) (t : Bool) (q : Nat) : Panel 128 :=
  { table := table t
    base := 64 * (2*t.toNat + q)
    publicBits := fun a i => pub (t.toNat * 129 + (q * 128 + a.val) + i)
    active := if q = 0 then 128 else 1
    complements := true
    bounds := by split <;> decide }

def panels (pub : Nat → Bool) :=
  [false,true].flatMap fun t => (List.range 2).map (panel pub t)

abbrev Columns := Fin 128 → Wires

def compact (pub : Nat → Bool) (t : Bool) (q : Nat) : Panel 128 :=
  { panel pub t q with base := 5 * (2*t.toNat + q) }

def compactPanels (pub : Nat → Bool) :=
  [false,true].flatMap fun t => (List.range 2).map (compact pub t)

def dense (Z : Columns) : Columns := fun a i => Z a (64 * (i / 5) + i % 5)

def Copies (Z : Columns) : Prop := Z 0 67 = Z 0 195

end Spliff.WholeSystemSecurity.PrivateFixture
