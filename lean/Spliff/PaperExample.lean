import Spliff.CoSpliff
import Spliff.FastHidingPcs

/-!
# The two executions in the paper

The inputs are two pairs of bits, two independent addresses and a public ROM.
Vectors use the indexing of `PositiveConeGram.Extraction` (column first for W,
row first for L, O and the challenge matrix). This is an arithmetic example
with no claim about serialization or the sampling of a key.
-/

namespace Spliff.PaperExample

open PositiveConeGram.SchwartzZippel PositiveConeGram.Extraction
open PositiveConeGram.Gates.Srel (bit)
open Spliff.UnifiedProtocol Spliff.SingleRingZeroBridge Spliff.FastHidingPcs

set_option autoImplicit false
set_option maxRecDepth 4096

/-- Coordinates 3 through 6 store the one-hot selector. -/
def stored (a b : Bool) (address : Fin 4) : Vec
  | 0 => bit a
  | 1 => bit b
  | 2 => bit (a && b)
  | k + 3 => if k = address.val then 1 else 0

def W (c : Nat) : Vec :=
  if c = 0 then stored true true 2 else stored true false 0

def basis (i : Nat) : Vec := fun j => if j = i then 1 else 0

/-- Copy the first three entries, insert parity, then copy the selector. -/
def L (r : Nat) : Vec :=
  if r = 3 then fun j => if j < 2 then 1 else if j = 2 then -2 else 0
  else basis (if r < 3 then r else r - 1)

def rom : Vec := fun i => ([9, 4, 6, 2] : List Int).getD i 0

def O (p i : Nat) : Int :=
  if i < 3 then 0 else if p = 0 then 1 else rom (i - 3)

/-- Public targets given independently of the witness. -/
def U (c p : Nat) : Int := if p = 0 then 1 else if c = 0 then 6 else 9

def D : Mat := fun _ _ => 0
def V (c : Nat) := perColAffineWire 7 L D c (W c)
def G (a b : Nat) := ip 8 (V a) (V b)

def entries (n : Nat) (v : Vec) := (List.range n).map v

/-- Exercise the same sparse rows on all 16 combinations of inputs and addresses. -/
theorem gates_and_rom :
    ∀ a b : Bool, ∀ y : Fin 4,
      let w := stored a b y
      ip 7 (L 2) w = bit (a && b) ∧ ip 7 (L 3) w = bit (a ^^ b) ∧
      ip 7 (O 0) w = 1 ∧ ip 7 (O 1) w = rom y.val := by
  decide +kernel

theorem columns :
    entries 7 (W 0) = [1,1,1,0,0,1,0] ∧ entries 7 (W 1) = [1,0,0,1,0,0,0] ∧
    entries 8 (V 0) = [1,1,1,0,0,0,1,0] ∧ entries 8 (V 1) = [1,0,0,1,1,0,0,0] ∧
    entries 2 (matVec 7 O (W 0)) = [1,6] ∧ entries 2 (matVec 7 O (W 1)) = [1,9] := by
  decide +kernel

theorem overlap :
    entries 8 (fun r => V 0 r * V 1 r) = [1,0,0,0,0,0,0,0] ∧
    sumR 8 (V 0) = 4 ∧ sumR 8 (V 1) = 3 ∧
    entries 2 (G 0) = [4,1] ∧ entries 2 (G 1) = [1,3] := by
  decide +kernel

/-- Remove the overlap while leaving both lengths unchanged. -/
def discrepancy (i j : Nat) := G i j - (if i = j then G i i else 0)

theorem discrepancy_exchange :
    (∀ i j : Fin 2, discrepancy i j = offDiag2 i j) ∧
    quadForm 2 discrepancy (basis 0) (basis 0) = 0 ∧
    quadForm 2 discrepancy (basis 1) (basis 1) = 0 ∧
    quadForm 2 discrepancy (basis 0) (basis 1) = 1 := by
  decide +kernel

/-! ## Public-coin verifier with one projection row -/

def params (width : Nat) : GramParams where
  d := 256
  kappa := 6
  M := 7
  K := 2
  tau := width
  nProj := 1
  q := 2013265921 * 2130706433
  beta0 := 2
  bAlpha := 127
  deltaMax := 254
  bProj := 1
  theta := 1024

def J : Mat := fun _ => basis 0

theorem commitments (A : Mat) (k : Nat) :
    honestCommit (params 1) A W 0 k =
      (A k 0 + A k 1 + A k 2 + A k 5) % ((params 1).q : Int) ∧
    honestCommit (params 1) A W 1 k = (A k 0 + A k 3) % ((params 1).q : Int) := by
  simp [honestCommit, params, ip, sumR, W, stored, bit]

/-- All eight checks, including the two independent public targets. -/
theorem accepts (A : Mat) (width : Nat) (α : Mat) (hα : AlphaBounded (params width) α) :
    let p := params width
    AcceptPerColPublicIoGram p 8 2 L D O U A J
      (honestCommit p A W) (honestProj p J W) G α (honestFold p W α) := by
  have bits : ∀ c : Fin 2, ∀ r : Fin 8, V c r = 0 ∨ V c r = 1 := by decide +kernel
  have ports : ∀ c p : Fin 2, ip 7 (O p) (W c) = U c p := by decide +kernel
  have norms : ∀ c : Fin 2, sq 7 (W c) ≤ 2 * 2 := by decide +kernel
  have proj : ∀ c : Fin 2, sq 1 (honestProj (params 1) J W c) ≤ 1 * 1 := by decide +kernel
  exact honest_per_column_public_io_gram_complete (params width) 8 2 L D O U A J W α
    (by change 0 < (params 1).q; decide)
    (by change (0 : Int) ≤ 127; decide) (by change (0 : Int) ≤ 2; decide) hα
    (fun c hc r hr => bits ⟨c,hc⟩ ⟨r,hr⟩)
    (fun c hc p hp => ports ⟨c,hc⟩ ⟨p,hp⟩)
    (fun c hc => norms ⟨c,hc⟩) (fun c hc => proj ⟨c,hc⟩)

def α (t : Int) (c : Nat) : Int := if c = 0 then t else -2

/-- Take both the original and changed challenge together, so V7 also checks
the cross term. The single-column calculations below use the same columns. -/
def challenges (c j : Nat) : Int := α (if j = 0 then 3 else 4) c

theorem two_folds_accept (A : Mat) :
    let p := params 2
    AcceptPerColPublicIoGram p 8 2 L D O U A J
      (honestCommit p A W) (honestProj p J W) G challenges
      (honestFold p W challenges) := by
  apply accepts
  intro c hc j hj
  have bounds : ∀ a b : Fin 2, -127 ≤ challenges a b ∧ challenges a b ≤ 127 := by decide
  exact bounds ⟨c,hc⟩ ⟨j,hj⟩

def Z (t : Int) := honestFold (params 1) W (fun c _ => α t c) 0
def expanded (t : Int) := foldedPerColAffineWire 7 2 L D
  (fun c _ => α t c) (fun _ => Z t) 0

theorem expansion_commutes (t : Int) (r : Nat) :
    expanded t r = sumR 2 (fun c => V c r * α t c) :=
  foldedPerColAffineWire_eq_combine 7 2 L D W (fun c _ => α t c) 0 r

theorem first_fold :
    entries 7 (Z 3) = [1,3,3,-2,0,3,0] ∧
    entries 8 (expanded 3) = [1,3,3,-2,-2,0,3,0] ∧
    honestProj (params 1) J W 0 0 = 1 ∧ honestProj (params 1) J W 1 0 = 1 ∧
    ip 7 (J 0) (Z 3) = 3 - 2 ∧
    sumR 8 (expanded 3) = 6 ∧ ip 2 (fun i => G i i) (α 3) = 6 ∧
    sq 8 (expanded 3) = 36 ∧ quadForm 2 G (α 3) (α 3) = 36 ∧
    entries 2 (matVec 7 O (Z 3)) = [1,0] ∧
    entries 2 (fun p => ip 2 (fun i => U i p) (α 3)) = [1,0] := by
  decide +kernel

theorem changed_fold :
    entries 7 (fun i => Z 4 i - Z 3 i) = entries 7 (W 0) ∧
    sumR 8 (expanded 4) - sumR 8 (expanded 3) = G 0 0 ∧
    sq 8 (expanded 4) = 60 ∧ quadForm 2 G (α 4) (α 4) = 60 ∧
    ip 8 (expanded 3) (expanded 4) = 46 ∧ quadForm 2 G (α 3) (α 4) = 46 ∧
    α 5 0 - α 3 0 = 2 ∧
    entries 7 (fun i => Z 5 i - Z 3 i) = entries 7 (fun i => 2 * W 0 i) := by
  decide +kernel

/-- Quotients use the canonical residue of the folded key row. -/
theorem quotient_rows (p : Int) (hp : p = 2013265921 ∨ p = 2130706433) :
    let x := ip 7 (basis 0) (Z 3)
    let y := ip 7 (basis 3) (Z 3)
    x % p = 1 ∧ x / p = 0 ∧ x = 1 + p * 0 ∧
    y % p = p - 2 ∧ y / p = -1 ∧ y = (p - 2) + p * (-1) := by
  rcases hp with rfl | rfl <;> decide +kernel

/-! ## The unmasked, one-column sumcheck -/

def wires := expanded 3
def g := honest 3 wires wires []
def message := (g.eval 0, g.eval 2)
def claim := quadForm 2 G (α 3) (α 3)
def atOne := claim - message.1
def leading := (message.2 - 2 * atOne + message.1) / 2
def update (r : Int) := message.1 + r * (atOne - message.1 + (r - 1) * leading)

theorem first_message :
    g.c = 23 ∧ g.b = -52 ∧ g.a = 42 ∧ g.eval 1 = 13 ∧
    g.eval 0 + g.eval 1 = claim ∧ message = (23,87) ∧ atOne = 13 ∧ leading = 42 := by
  decide +kernel

/-- The compressed message interpolates the actual sum over the four
remaining pairs at every integer challenge. -/
theorem interpolation (r : Int) :
    update r = 23 - 52 * r + 42 * r * r ∧ update r = roundTrue 2 wires wires r := by
  obtain ⟨hc, hb, ha, _, _, hm, h1, h2⟩ := first_message
  have eval : g.eval r = roundTrue 2 wires wires r := honest_eval wires wires r 4
  rw [← eval]
  simp only [update, h1, h2, hm, Quad.eval, hc, hb, ha]
  grind only

theorem all_rounds (r s t : Int) :
    passes claim (honest 3 wires wires) wires wires [r,s,t] = true := by
  rw [show claim = inner 3 wires wires by decide +kernel]
  exact honest_complete wires wires [r,s,t]

theorem corner :
    mle wires [0,0,0] = ip 7 (basis 0) (Z 3) ∧
    mle wires [0,0,0] = 3 * W 0 0 - 2 * W 1 0 ∧ mle wires [0,0,0] = 1 := by
  decide +kernel

/-- The folded verifier can use an extension-field challenge outside the image
of the integers. Reconstruct the leading coefficient using its inverse of 2. -/
def fieldWires (i : Nat) := Slot.embedE4 (wires i)

theorem field_interpolation (r : Slot.E4) :
    let y₀ := Slot.embedE4 message.1
    let y₁ := Slot.embedE4 claim - y₀
    let y₂ := Slot.embedE4 message.2
    let a₂ := (y₂ - 2 * y₁ + y₀) * inv2E4
    a₂ = 42 ∧ y₀ + r * (y₁ - y₀ + (r - 1) * a₂) = roundTrue 2 fieldWires fieldWires r := by
  intro y₀ y₁ y₂ a₂
  let q := honestQuad fieldWires fieldWires 4
  have coeff : q.c = 23 ∧ q.b = -52 ∧ q.a = 42 := by
    unfold q
    decide +kernel
  have values : a₂ = 42 ∧ y₀ = 23 ∧ y₁ = 13 := by
    unfold a₂ y₂ y₁ y₀
    decide +kernel
  have eval : q.eval r = roundTrue 2 fieldWires fieldWires r :=
    honest_eval fieldWires fieldWires r 4
  rw [← eval, Quad.eval, coeff.1, coeff.2.1, coeff.2.2, values.1, values.2.1, values.2.2]
  grind only

theorem field_rounds (r s t : Slot.E4) :
    passes (Slot.embedE4 claim) (honest 3 fieldWires fieldWires) fieldWires fieldWires
      [r,s,t] = true := by
  rw [show Slot.embedE4 claim = inner 3 fieldWires fieldWires by decide +kernel]
  exact honest_complete fieldWires fieldWires [r,s,t]

attribute [local instance] Lean.Grind.Ring.intCast

def padded (i : Fin 64) : F := if i.val < 8 then Int.cast (wires i.val) else 0

theorem constant_coefficient :
    PaperProofs.mulRq P60 64 (adjointRq padded) padded 0 = 36 := by
  rw [negacyclic_adjoint_constant_term]
  decide +kernel

/-! ## Unshifted examples versus the actual offset digit planes -/

def twoDigits (lo hi : Int) : Vec := fun k => if k = 0 then lo else if k = 1 then hi else 0

theorem short_digits :
    Z 3 1 = recomposeCentered2Bit 2 (twoDigits (-1) 1) ∧
    Z 3 3 = recomposeCentered2Bit 2 (twoDigits (-2) 0) ∧
    (∀ i : Fin 2, IsDigit2Int (twoDigits (-1) 1 i) ∧ IsDigit2Int (twoDigits (-2) 0 i)) := by
  unfold IsDigit2Int
  decide +kernel

theorem initial_digits :
    entries 8 (layerDigit true (Z 3 1)) = [1,-2,-2,-2,-2,-2,-2,1] ∧
    entries 8 (layerDigit true (Z 3 3)) = [0,1,1,1,1,1,1,0] ∧
    (∀ i : Fin 7, recomposeCentered2Bit 8 (layerDigit true (Z 3 i)) - 5462 = Z 3 i) := by
  decide +kernel

/-- The initial layer must also pass the binary test on plane seven. -/
theorem initial_field_checks (i : Fin 7) :
    let d := layerDigit true (Z 3 i)
    (∀ k : Fin 8, vanish2Bit (Slot.embedE4 (d k)) = 0) ∧
      vanish1Bit (Slot.embedE4 (d 7)) = 0 := by
  intro d
  have bound : ∀ j : Fin 7, -16384 ≤ Z 3 j ∧ Z 3 j < 16384 := by decide +kernel
  obtain ⟨digits, top, _⟩ := layer_digits_exact true (Z 3 i) (bound i)
  constructor
  · intro k
    have hd : IsDigit2Int (d k) := digits k k.isLt
    apply (vanish2Bit_int_nowrap _ _).mpr hd
    unfold P60
    unfold IsDigit2Int at hd
    omega
  · have hb : IsBit1Int (d 7) := top rfl
    apply (vanish1Bit_int_nowrap _ _).mpr hb
    unfold P60
    unfold IsBit1Int at hb
    omega

/-! ## Three-party Gram reconstruction for an arbitrary additive split -/

theorem shared_gram (a b c : Fin 8 → Fin 2 → Int)
    (split : ∀ r i, a r i + b r i + c r i = V i r) (i j : Fin 2) :
    CoSpliff.rep3LocalGram a b i j + CoSpliff.rep3LocalGram b c i j +
      CoSpliff.rep3LocalGram c a i j = G i j := by
  rw [(CoSpliff.rep3_local_gram_decomposition a b c).1 i j]
  have eq : (fun r i => a r i + b r i + c r i) = (fun (r : Fin 8) (i : Fin 2) => V i r) :=
    funext fun r => funext (split r)
  rw [eq]
  have vals : ∀ x y : Fin 2,
      CoSpliff.gramMat (N := 8) (K := 2) (fun r i => V i r) (fun r i => V i r) x y = G x y :=
    by decide +kernel
  exact vals i j

/-! ## Appendix byte addition, least significant byte first -/

def bytesA := twoDigits 255 1
def bytesB := twoDigits 2 1
def bytesS := twoDigits 1 3
def carries := basis 1

theorem byte_addition :
    Bytes 8 bytesA ∧ Bytes 8 bytesB ∧ Bytes 8 bytesS ∧
    CarryChain 8 bytesA bytesB bytesS carries ∧ carries 8 = 0 ∧
    entries 2 (fun i => bytesA i + bytesB i + carries i) = [257,3] ∧
    packed 8 bytesA = 0x01ff ∧ packed 8 bytesB = 0x0102 ∧ packed 8 bytesS = 0x0301 ∧
    packed 8 bytesA + packed 8 bytesB = packed 8 bytesS + 2^64 * carries 8 := by
  have ha : ∀ i : Fin 8, 0 ≤ bytesA i ∧ bytesA i < 256 := by decide +kernel
  have hb : ∀ i : Fin 8, 0 ≤ bytesB i ∧ bytesB i < 256 := by decide +kernel
  have hs : ∀ i : Fin 8, 0 ≤ bytesS i ∧ bytesS i < 256 := by decide +kernel
  have rows : ∀ i : Fin 8, (carries (i.val+1) = 0 ∨ carries (i.val+1) = 1) ∧
      bytesA i + bytesB i + carries i = bytesS i + 256 * carries (i.val+1) := by decide +kernel
  have chain : CarryChain 8 bytesA bytesB bytesS carries :=
    ⟨by decide, fun i hi => rows ⟨i,hi⟩⟩
  have rangeA : Bytes 8 bytesA := fun i hi => ha ⟨i,hi⟩
  have rangeB : Bytes 8 bytesB := fun i hi => hb ⟨i,hi⟩
  have rangeS : Bytes 8 bytesS := fun i hi => hs ⟨i,hi⟩
  exact ⟨rangeA, rangeB, rangeS, chain, by decide, by decide, by decide, by decide, by decide,
    (virtual_byte_carry_add64_iff _ _ _ rangeA rangeB rangeS _).mp ⟨carries, chain, rfl⟩⟩

end Spliff.PaperExample
