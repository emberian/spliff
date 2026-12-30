import ZkEvm.ConeAbi
import ZkEvm.BusSpec

namespace ZkEvm

set_option autoImplicit false
set_option maxHeartbeats 2000000

/-!
# `ZkEvm.KeccakSponge` — Single-Source Lean 4 `Keccak-f[1600]` & Byte-Accurate Rate-136 Sponge Cone

Eliminates handwritten C++ Keccak circuits and closes **Exploit A6** (`KECCAK256` preimage
substitution):
1. Pure executable Ethereum `keccakF1600` and `keccak256Bytes` specification in Lean 4, with
   kernel-checked `decide +kernel` verification of Ethereum's `EMPTY_CODE_HASH` (`keccak256([])`)
   and `EMPTY_TRIE_HASH` (`keccak256([0x80])`).
2. Three eight-round `keccakRound8Program` stages implement all 24 rounds of
   `Keccak-f[1600]` (`θ, ρ, π, χ, ι`) on `keccakPermPort`.
3. Single-source `ZBuild` Positive-Cone circuit `keccakSpongeBlockProgram` for multi-block rate-136
   byte absorption and Ethereum `0x01 ... 0x80` padding (including the `validBytes = 135 ↦ 0x81`
   overlap case), zero-masking all bytes `j ≥ validBytes` and linking every byte `j < validBytes`
   to `keccakSpongeByte`.
-/

/-- 24 round constants of `Keccak-f[1600]`. -/
def keccakRC : Array UInt64 := #[
  0x0000000000000001, 0x0000000000008082, 0x800000000000808a, 0x8000000080008000,
  0x000000000000808b, 0x0000000080000001, 0x8000000080008081, 0x8000000000008009,
  0x000000000000008a, 0x0000000000000088, 0x0000000080008009, 0x000000008000000a,
  0x000000008000808b, 0x800000000000008b, 0x8000000000008089, 0x8000000000008003,
  0x8000000000008002, 0x8000000000000080, 0x000000000000800a, 0x800000008000000a,
  0x8000000080008081, 0x8000000000008080, 0x0000000080000001, 0x8000000080008008
]

/-- Rotation offsets `rot[x + 5*y]` for `Keccak-f[1600]`. -/
def keccakRot : Array Nat := #[
   0,  1, 62, 28, 27,
  36, 44,  6, 55, 20,
   3, 10, 43, 25, 39,
  41, 45, 15, 21,  8,
  18,  2, 61, 56, 14
]

def rol64 (x : UInt64) (r : Nat) : UInt64 :=
  if r == 0 then x else (x <<< r.toUInt64) ||| (x >>> (64 - r).toUInt64)

/-- Structural kernel-reducible 24-round `Keccak-f[1600]` on a 25-element `List UInt64`! -/
private def getLane (s : List UInt64) (i : Nat) : UInt64 := s.getD i 0

def keccakRoundList (a : List UInt64) (rc : UInt64) : List UInt64 :=
  let c0 := getLane a 0 ^^^ getLane a 5 ^^^ getLane a 10 ^^^ getLane a 15 ^^^ getLane a 20
  let c1 := getLane a 1 ^^^ getLane a 6 ^^^ getLane a 11 ^^^ getLane a 16 ^^^ getLane a 21
  let c2 := getLane a 2 ^^^ getLane a 7 ^^^ getLane a 12 ^^^ getLane a 17 ^^^ getLane a 22
  let c3 := getLane a 3 ^^^ getLane a 8 ^^^ getLane a 13 ^^^ getLane a 18 ^^^ getLane a 23
  let c4 := getLane a 4 ^^^ getLane a 9 ^^^ getLane a 14 ^^^ getLane a 19 ^^^ getLane a 24
  let d0 := c4 ^^^ rol64 c1 1
  let d1 := c0 ^^^ rol64 c2 1
  let d2 := c1 ^^^ rol64 c3 1
  let d3 := c2 ^^^ rol64 c4 1
  let d4 := c3 ^^^ rol64 c0 1
  let ds := [d0, d1, d2, d3, d4]
  let aTheta := (List.range 25).map (fun i => getLane a i ^^^ getLane ds (i % 5))
  -- b[y + 5 * ((2*x + 3*y) % 5)] = rol64 aTheta[x + 5*y] rot[x + 5*y]
  -- Inverse of `(x, y) ↦ (y, (2x + 3y) % 5)`: for `dst = u + 5*v` (`u = y`, `v = (2x + 3u) % 5`),
  -- `2x ≡ v - 3u ≡ v + 2u (mod 5) ⟹ x = (3 * (v + 2*u)) % 5`!
  let b := (List.range 25).map fun dst =>
    let u := dst % 5
    let v := dst / 5
    let x := (3 * (v + 2 * u)) % 5
    let src := x + 5 * u
    rol64 (getLane aTheta src) (keccakRot.toList.getD src 0)
  (List.range 25).map fun i =>
    let base := (i / 5) * 5
    let x := i % 5
    let chi := getLane b i ^^^ ((~~~getLane b (base + (x + 1) % 5)) &&& getLane b (base + (x + 2) % 5))
    if i == 0 then chi ^^^ rc else chi

def keccakRoundsList : List UInt64 → List UInt64 → List UInt64
  | st, [] => st
  | st, rc :: rcs => keccakRoundsList (keccakRoundList st rc) rcs

def keccakF1600List (state : List UInt64) : List UInt64 :=
  keccakRoundsList state keccakRC.toList

/-- Exact padded byte at index `j < 136` of the final Ethereum Keccak-256 rate block
    (`validBytes < 136`): zeroes bytes `j ≥ validBytes`, XORs `0x01` at `validBytes`, and
    XORs `0x80` at `135`. -/
def keccakFinalPadByte (msg : Nat → UInt8) (validBytes j : Nat) : UInt8 :=
  let dataByte : UInt8 := if j < validBytes then msg j else 0
  let padStart : UInt8 := if j = validBytes then 0x01 else 0
  let padEnd   : UInt8 := if j = 135 then 0x80 else 0
  dataByte ^^^ padStart ^^^ padEnd

/-- Boundary theorem: when `validBytes = 135`, byte `135` receives `0x81` (`0x01 ^^^ 0x80`) while all
    bytes `< 135` equal `msg j` unchanged. -/
theorem keccakFinalPadByte_135_overlap (msg : Nat → UInt8) :
    keccakFinalPadByte msg 135 135 = 0x81 ∧
    ∀ j, j < 135 → keccakFinalPadByte msg 135 j = msg j := by
  constructor
  · have hlt : ¬ (135 < 135) := Nat.lt_irrefl 135
    simp only [keccakFinalPadByte, hlt, ↓reduceIte]
    decide
  · intro j hj
    have h1 : j ≠ 135 := by omega
    simp only [keccakFinalPadByte, hj, ↓reduceIte, h1]
    change (msg j ^^^ 0) ^^^ 0 = msg j
    cases h : msg j
    simp

private def packLeLane (byteFn : Nat → UInt8) (base : Nat) : UInt64 :=
  (List.range 8).foldl (fun acc b =>
    acc ||| ((byteFn (base + b)).toUInt64 <<< (8 * b).toUInt64)) 0

private def absorbFullBlocks : Nat → Nat → (Nat → UInt8) → List UInt64 → List UInt64
  | 0, _, _, st => st
  | k + 1, base, byteFn, st =>
    let xored := (List.range 25).map fun lane =>
      if lane < 17 then getLane st lane ^^^ packLeLane byteFn (base + 8 * lane)
      else getLane st lane
    absorbFullBlocks k (base + 136) byteFn (keccakF1600List xored)

/-- Pure kernel-evaluable Ethereum Keccak-256 over a byte list, returning `List UInt8` (32 bytes). -/
def keccak256Bytes (msg : List UInt8) : List UInt8 :=
  let fullBlocks := msg.length / 136
  let st0 := List.replicate 25 (0 : UInt64)
  let st1 := absorbFullBlocks fullBlocks 0 (fun i => msg.getD i 0) st0
  let remBase := fullBlocks * 136
  let validBytes := msg.length - remBase
  let padFn := fun j => keccakFinalPadByte (fun k => msg.getD (remBase + k) 0) validBytes j
  let xoredFinal := (List.range 25).map fun lane =>
    if lane < 17 then getLane st1 lane ^^^ packLeLane padFn (8 * lane)
    else getLane st1 lane
  let stFinal := keccakF1600List xoredFinal
  (List.range 32).map fun i =>
    ((getLane stFinal (i / 8)) >>> (8 * (i % 8)).toUInt64).toUInt8

def emptyCodeHashBytes : List UInt8 := [
  0xc5, 0xd2, 0x46, 0x01, 0x86, 0xf7, 0x23, 0x3c,
  0x92, 0x7e, 0x7d, 0xb2, 0xdc, 0xc7, 0x03, 0xc0,
  0xe5, 0x00, 0xb6, 0x53, 0xca, 0x82, 0x27, 0x3b,
  0x7b, 0xfa, 0xd8, 0x04, 0x5d, 0x85, 0xa4, 0x70
]

def emptyTrieHashBytes : List UInt8 := [
  0x56, 0xe8, 0x1f, 0x17, 0x1b, 0xcc, 0x55, 0xa6,
  0xff, 0x83, 0x45, 0xe6, 0x92, 0xc0, 0xf8, 0x6e,
  0x5b, 0x48, 0xe0, 0x1b, 0x99, 0x6c, 0xad, 0xc0,
  0x01, 0x62, 0x2f, 0xb5, 0xe3, 0x63, 0xb4, 0x21
]

/-- Kernel-verified Ethereum `EMPTY_CODE_HASH = Keccak256([])`. -/
theorem keccak256_empty_code_kat : keccak256Bytes [] = emptyCodeHashBytes := by
  decide +kernel

/-- Kernel-verified Ethereum `EMPTY_TRIE_HASH = Keccak256([0x80])`. -/
theorem keccak256_empty_trie_kat : keccak256Bytes [0x80] = emptyTrieHashBytes := by
  decide +kernel

/-! ## Single-Source Positive-Cone `Keccak-f[1600]` Permutation Circuit -/

/-- Place bit i in base-four digit i. Each digit has room for the
    population count of three bits without carrying into the next digit. -/
def keccakSpread (bits : Nat → Bool) : Nat → Nat
  | 0 => 0
  | n+1 => (bits 0).toNat + 4 * keccakSpread (fun i => bits (i+1)) n

private theorem spread_three (n : Nat) (x y z : Nat → Bool) :
    keccakSpread x n + keccakSpread y n + keccakSpread z n =
      keccakSpread (fun i => x i ^^ y i ^^ z i) n +
      2 * keccakSpread (fun i => (x i && y i) || (x i && z i) || (y i && z i)) n := by
  induction n generalizing x y z with
  | zero => rfl
  | succ n ih =>
    have low : (x 0).toNat + (y 0).toNat + (z 0).toNat = (x 0 ^^ y 0 ^^ z 0).toNat +
        2 * ((x 0 && y 0) || (x 0 && z 0) || (y 0 && z 0)).toNat := by
      cases x 0 <;> cases y 0 <;> cases z 0 <;> decide
    have high := ih (fun i => x (i+1)) (fun i => y (i+1)) (fun i => z (i+1))
    simp only [keccakSpread]
    omega

/-- The eight independent θ parity and majority outputs are the low and
    high planes of one ordinary sum of three spread bytes. -/
theorem keccak_byte_spread (a b c : UInt8) :
    let x := a.toNat.testBit
    let y := b.toNat.testBit
    let z := c.toNat.testBit
    keccakSpread x 8 + keccakSpread y 8 + keccakSpread z 8 =
      keccakSpread (fun i => x i ^^ y i ^^ z i) 8 +
      2 * keccakSpread (fun i => (x i && y i) || (x i && z i) || (y i && z i)) 8 :=
  spread_three 8 _ _ _

/-- Five-way parity uses the unit digit of one counter, with two carries. -/
def zXor5 (a b c d e : SymWire) : ZBuild SymWire := do
  let (_, _, parity) ← zSkip7 a b c d e .constFalse .constFalse
  return parity

def zXor3 (a b c : SymWire) : ZBuild SymWire := do
  let (_, s) ← zFullAdder a b c
  return s

theorem chi_parity (x y z : Bool) :
    (x ^^ ((!y) && z)) = (x ^^ z ^^ (y && z)) := by
  cases x <;> cases y <;> cases z <;> decide

/-- Store the ρ/π row as (a, !b, c, !d, e). Columns 0 and 2 now use
    plain AND. These are the three remaining χ identities. The last
    result stays complemented until θ or the output port. -/
theorem chi_complemented_lanes (a b c d e : Bool) :
    (b ^^ ((!c) && d)) = ((!b) ^^ (c || !d)) ∧
    (d ^^ ((!e) && a)) = ((!d) ^^ (e || !a)) ∧
    (e ^^ ((!a) && b)) = ! (e ^^ (a || !b)) := by
  decide +revert

private def chiTerm (x : Nat) (next after : SymWire) : ZBuild SymWire := do
  if x == 0 || x == 2 then return ← zAnd next after
  let rhs ← if x == 3 then zNot after else pure after
  return (← zDirectAdder .constTrue next rhs).1

/-- A flipped column 4 changes the parity of five bits in column 4.
    Consequently θ changes at x=4 itself and at both neighbors. π sends
    y to the new x, so the two odd y lanes need the opposite polarity. -/
private def invertTheta (split : Bool) (x y : Nat) : Bool :=
  (y % 2 == 1) ^^ (split && (x == 0 || x == 3 || x == 4))

theorem theta_lane_flip (x : Nat) (hx : x < 5) (y : Nat) (split : Bool) :
    ((split && x == 4) ^^ (split && (x+4)%5 == 4) ^^ (split && (x+1)%5 == 4) ^^
      invertTheta split x y) = (y % 2 == 1) := by
  have h : x = 0 ∨ x = 1 ∨ x = 2 ∨ x = 3 ∨ x = 4 := by omega
  rcases h with rfl | rfl | rfl | rfl | rfl <;> cases split <;> simp [invertTheta]

/-- In the split representation a state bit is `a xor p`. Reduce seven of
    the ten bits of a column, leaving the pair at y=0 and p at y=4. -/
private def column7 (a p : Array BitWord) (x j : Nat) : ZBuild SymWire := do
  let (_, _, u) ← zSkip7 a[x+5]![j]! p[x+5]![j]! a[x+10]![j]! p[x+10]![j]!
    a[x+15]![j]! p[x+15]![j]! a[x+20]![j]!
  return u

theorem column7_parity (a b c d e p q r s t : Bool) :
    ((a ^^ p) ^^ (b ^^ q) ^^ (c ^^ r) ^^ (d ^^ s) ^^ (e ^^ t)) =
      ((b ^^ q ^^ c ^^ r ^^ d ^^ s ^^ e) ^^ a ^^ p ^^ t) := by
  simp only [Bool.xor_comm, Bool.xor_left_comm]

/-- θ joins columns at j and j-1 (mod 64). Exactly one index is odd.
    On the odd side the y=0 pair was combined by χ, leaving just three
    terms. Thus the two columns fit in one counter, shared by all five y. -/
private def thetaD (a p u : Array BitWord) (x j : Nat) : ZBuild SymWire := do
  let l := (x + 4) % 5
  let r := (x + 1) % 5
  let k := (j + 63) % 64
  let extra := if j % 2 == 0 then p[l]![j]! else p[r]![k]!
  let (_, _, parity) ← zSkip7 u[l]![j]! a[l]![j]! p[l+20]![j]!
    u[r]![k]! a[r]![k]! p[r+20]![k]! extra
  return parity

theorem thetaD_parity (j : Nat) (u a t v b s p q : Bool)
    (hp : j % 2 = 1 → p = false) (hq : ((j + 63) % 64) % 2 = 1 → q = false) :
    ((u ^^ a ^^ p ^^ t) ^^ (v ^^ b ^^ q ^^ s)) =
      (u ^^ a ^^ t ^^ v ^^ b ^^ s ^^ (if j % 2 == 0 then p else q)) := by
  by_cases h : j % 2 = 0
  · rw [ite_eq_left (by simp [h]), hq (by omega), Bool.xor_false]
    simp only [Bool.xor_comm, Bool.xor_left_comm]
  · rw [ite_eq_right (by simp [h]), hp (by omega), Bool.xor_false]
    simp only [Bool.xor_comm, Bool.xor_left_comm]

/-- One third of Keccak-f. The first θ reads ordinary lanes. At internal
    boundaries χ leaves most XORs for the next θ. Only the last χ must
    return every bit to the single-wire permutation port representation. -/
def keccakRound8Program : ZBuild Unit := do
  let isActive ← zHintBit
  let stage ← zHintWord 2 -- 0 -> rounds 0..7, 1 -> rounds 8..15, 2 -> rounds 16..23
  -- Enforce `stage < 3` (i.e. `!(stage[0] && stage[1])`)
  let bothStage ← zAnd stage[0]! stage[1]!
  zAssertZeroWhen isActive bothStage
  let isStage0 ← zEqWord stage (zConstWord 2 0)
  let isStage1 ← zEqWord stage (zConstWord 2 1)
  let isStage2 ← zEqWord stage (zConstWord 2 2)
  let permId ← zHintWord 32

  -- 25 lanes × 64 bits = 1600 input state bits
  let mut a : Array BitWord := Array.mkEmpty 25
  for _ in [:25] do
    a := a.push (← zHintWord 64)
  let inBits : Array SymWire := a.foldl (· ++ ·) #[]

  let mut p : Array BitWord := Array.replicate 25 (zConstWord 64 0)
  for rOff in [:8] do
    let rc0 := keccakRC[rOff]!
    let rc1 := keccakRC[8 + rOff]!
    let rc2 := keccakRC[16 + rOff]!

    let mut c : Array BitWord := Array.mkEmpty 5
    for x in [:5] do
      let mut col := Array.mkEmpty 64
      for j in [:64] do
        let parity ← if rOff == 0 then
            zXor5 a[x]![j]! a[x+5]![j]! a[x+10]![j]! a[x+15]![j]! a[x+20]![j]!
          else column7 a p x j
        col := col.push parity
      c := c.push col

    -- θ, ρ and π. At entry both C bits fit in the adder with A.
    -- In subsequent rounds the adder takes the two χ terms and D.
    let mut b : Array BitWord := Array.replicate 25 #[]
    for x in [:5] do
      let mut d := Array.mkEmpty 64
      if rOff != 0 then
        for j in [:64] do d := d.push (← thetaD a p c x j)
      for y in [:5] do
        let i := x + 5 * y
        let dst := y + 5 * ((2 * x + 3 * y) % 5)
        let rot := keccakRot[i]!
        let mut lane := Array.replicate 64 .constFalse
        for j in [:64] do
          let (left, right) := if rOff == 0 then
              (c[(x + 4) % 5]![j]!, c[(x + 1) % 5]![(j + 63) % 64]!)
            else (p[i]![j]!, d[j]!)
          -- Inverting the shared input costs one affine op per column.
          let rhs ← if invertTheta (rOff != 0) x y then zNot right else pure right
          let (_, bit) ← zDirectAdder a[i]![j]! left rhs
          lane := lane.set! ((j + rot) % 64) bit
        b := b.set! dst lane

    -- χ and ι. Fixed ι bits only change the sign of the first term.
    -- A stage-dependent ι uses the third adder input, even at j = 0.
    a := #[]
    p := #[]
    for y in [:5] do
      let base := 5 * y
      for x in [:5] do
        let i := base + x
        let mut lane := Array.mkEmpty 64
        let mut products := Array.mkEmpty 64
        for j in [:64] do
          let product ← chiTerm x b[base + (x + 1) % 5]![j]! b[base + (x + 2) % 5]![j]!
          let k0 := i == 0 && rc0.toNat.testBit j
          let k1 := i == 0 && rc1.toNat.testBit j
          let k2 := i == 0 && rc2.toNat.testBit j
          let varies := k0 != k1 || k1 != k2
          let flip := (k0 && !varies) || (rOff == 7 && x == 4)
          let bit ← if flip then zNot b[i]![j]! else pure b[i]![j]!
          if rOff == 7 || (y == 0 && j % 2 == 1) || varies then
            let rc ← if varies then zDisjointSum #[if k0 then isStage0 else .constFalse,
                if k1 then isStage1 else .constFalse, if k2 then isStage2 else .constFalse]
              else pure .constFalse
            lane := lane.push (← zXor3 bit product rc)
            products := products.push .constFalse
          else
            lane := lane.push bit
            products := products.push product
        a := a.push lane
        p := p.push products

  let outBits : Array SymWire := a.foldl (· ++ ·) #[]
  -- Stage 0 consumes initial state from `keccakPermPort` (subtag 0) and sends mid1 (subtag 1);
  -- Stage 1 consumes mid1 (subtag 1) and sends mid2 (subtag 2);
  -- Stage 2 consumes mid2 (subtag 2) and sends final output (subtag 3)!
  let en0 ← zAnd isActive isStage0
  let en1 ← zAnd isActive isStage1
  let en2 ← zAnd isActive isStage2
  zEmitBusPort BusChannel.keccakPermPort.toNat false en0 (#[zConst false, zConst false] ++ permId ++ inBits)
  zEmitBusPort BusChannel.keccakPermPort.toNat true  en0 (#[zConst true,  zConst false] ++ permId ++ outBits)
  zEmitBusPort BusChannel.keccakPermPort.toNat false en1 (#[zConst true,  zConst false] ++ permId ++ inBits)
  zEmitBusPort BusChannel.keccakPermPort.toNat true  en1 (#[zConst false, zConst true]  ++ permId ++ outBits)
  zEmitBusPort BusChannel.keccakPermPort.toNat false en2 (#[zConst false, zConst true]  ++ permId ++ inBits)
  zEmitBusPort BusChannel.keccakPermPort.toNat true  en2 (#[zConst true,  zConst true]  ++ permId ++ outBits)

/-- Single-source Rate-136 Byte-Accurate Keccak Sponge Absorption & Padding Cone!
    Processes 1 rate block (`136` bytes = `1,088` bits = `17 × 64`-bit lanes) of a Keccak-256 sponge:
    - Enforces `prevState == 0^{1600}` on `isFirst = 1`, else links via `keccakSpongeSeq`
    - Enforces `validBytes == 136` on `isLast = 0`, and `validBytes ≤ 135` on `isLast = 1`
    - Zero-masks every `msgByte[j]` for `j ≥ validBytes` and XORs exact `0x01` at `validBytes`
      and `0x80` at `135` when `isLast = 1`
    - When `streamedOnBus = 1` (pinned `1` by `0x20 KECCAK256` and `BytecodeRom`!), receives every
      active 8-byte lane `(hashId, chunkIdx, chunkValid, lane64)` from `keccakSpongeByte` (`17` ports
      instead of `136`, `6.4×` faster LogUp-GKR while 100% byte-accurate!)
    - Calls 24-round `Keccak-f[1600]` via `keccakPermPort` (`permId`, stage 0 in, stage 2 out)
    - Emits `(hashId, streamedOnBus, totalByteLen, outDigest256)` on `keccakSpongePort` when `isLast = 1`! -/
def keccakSpongeBlockProgram : ZBuild Unit := do
  let isActive      ← zHintBit
  let streamedOnBus ← zHintBit
  let hashId        ← zHintWord 32
  let permId        ← zHintWord 32
  let blockIdx      ← zHintWord 24
  let byteOffset    ← zHintWord 32 -- `136 * blockIdx`
  let isFirst       ← zHintBit
  let isLast        ← zHintBit
  let validBytes    ← zHintWord 8

  let prevState  ← zHintWord 1600
  let permOut    ← zHintWord 1600
  let mut msgBytes : Array BitWord := Array.mkEmpty 136
  for _ in [:136] do
    msgBytes := msgBytes.push (← zHintWord 8)

  -- 1. First-block boundary: `isFirst = 1 → blockIdx == 0 ∧ byteOffset == 0 ∧ prevState == 0`
  let enFirst ← zAnd isActive isFirst
  zAssertEqWordWhen enFirst blockIdx (zConstWord 24 0)
  zAssertEqWordWhen enFirst byteOffset (zConstWord 32 0)
  zAssertEqWordWhen enFirst prevState (zConstWord 1600 0)

  -- Non-first block consumes `(hashId, streamedOnBus, blockIdx, byteOffset, prevState)` from `keccakSpongeSeq`
  let notFirst ← zNot isFirst
  let enCont ← zAnd isActive notFirst
  zEmitBusPort BusChannel.keccakSpongeSeq.toNat false enCont
    (hashId ++ #[streamedOnBus] ++ blockIdx ++ byteOffset ++ prevState)

  -- 2. Last-block vs full-block `validBytes` bound
  let notLast ← zNot isLast
  let enMid ← zAnd isActive notLast
  let enLast ← zAnd isActive isLast
  zAssertEqWordWhen enMid validBytes (zConstWord 8 136)
  -- Decode the chunk and byte within the chunk once. After byte j the
  -- remaining indicator is 1 - sum_{k ≤ j} [validBytes = k].
  let atChunk ← zDecode (validBytes.extract 3 8)
  let atByte ← zDecode (validBytes.extract 0 3)
  let mut more := SymWire.constTrue
  let mut live := Array.mkEmpty 136
  let mut maskedBytes : Array BitWord := Array.mkEmpty 136
  let mut paddedBits : BitWord := Array.mkEmpty 1088
  for j in [:136] do
    let boundary ← zAnd atChunk[j/8]! atByte[j%8]!
    more ← zEmitOp [(more,1), (boundary,-1)]
    live := live.push more
    let masked ← msgBytes[j]!.mapM (zAnd more)
    maskedBytes := maskedBytes.push masked
    -- The start marker and live data are disjoint. On a non-final
    -- active block the boundary is 136, outside every rate byte.
    let b0 ← zEmitOp [(masked[0]!,1), (boundary,1)]
    paddedBits := paddedBits.push b0 ++ masked.extract 1 8
  zAssertZeroWhen enLast more

  -- Each active chunk is either full or has validBytes % 8 live bytes.
  let enStream ← zAnd isActive streamedOnBus
  let chunkBase := byteOffset.extract 3 32
  for cIdx in [:17] do
    let startByte := 8 * cIdx
    let enChunk ← zAnd enStream live[startByte]!
    let full := live[startByte+7]!
    let partialLen := (validBytes.extract 0 3).push .constFalse
    let chunkValid4 ← zMuxWord full (zConstWord 4 8) partialLen
    let (_, absChunk) ← zAddWord chunkBase (zConstWord 29 cIdx)
    let mut lane64 : Array SymWire := Array.mkEmpty 64
    for bOff in [:8] do
      lane64 := lane64 ++ maskedBytes[startByte + bOff]!
    zEmitBusPort BusChannel.keccakSpongeByte.toNat false enChunk
      (hashId ++ absChunk ++ chunkValid4 ++ lane64)

  -- 4. XOR rate bits `0..1087` into `prevState[0..1087]` (capacity `1088..1599` unchanged!)
  let mut xorState : Array SymWire := Array.mkEmpty 1600
  for i in [:1088] do
    -- Fuse the final 0x80 marker into the last absorption parity.
    let endMarker := if i == 1087 then isLast else SymWire.constFalse
    xorState := xorState.push (← zXor3 prevState[i]! paddedBits[i]! endMarker)
  for i in [1088:1600] do
    xorState := xorState.push prevState[i]!

  -- 5. Invoke `Keccak-f[1600]` via `keccakPermPort` (send stage-0 input, receive stage-2 output)
  zEmitBusPort BusChannel.keccakPermPort.toNat true  isActive (#[zConst false, zConst false] ++ permId ++ xorState)
  zEmitBusPort BusChannel.keccakPermPort.toNat false isActive (#[zConst true,  zConst true]  ++ permId ++ permOut)

  -- 6. Continuation vs final digest output
  let (ovBlk, nextBlockIdx) ← zAddWord blockIdx (zConstWord 24 1)
  zAssertZeroWhen enMid ovBlk
  let (ovOff, nextByteOffset) ← zAddWord byteOffset (zConstWord 32 136)
  zAssertZeroWhen enMid ovOff
  zEmitBusPort BusChannel.keccakSpongeSeq.toNat true enMid
    (hashId ++ #[streamedOnBus] ++ nextBlockIdx ++ nextByteOffset ++ permOut)

  let validBytes32 := validBytes ++ zConstWord 24 0
  let (ovTot, totalByteLen) ← zAddWord byteOffset validBytes32
  zAssertZeroWhen enLast ovTot
  let digest256 := permOut.extract 0 256
  let lookupMult ← zHintWord 24
  zEmitBusLookupTablePort BusChannel.keccakSpongePort.toNat enLast lookupMult
    (hashId ++ #[streamedOnBus] ++ totalByteLen ++ digest256)

end ZkEvm
