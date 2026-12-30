import ZkEvm.ConeAbi
import ZkEvm.BusSpec

namespace ZkEvm

set_option autoImplicit false
set_option maxHeartbeats 1500000

/-!
# `ZkEvm.BytecodeRom` — Single-Source Bytecode ROM, `PUSH1..32` Immediate Shadow & `JUMPDEST` Cone

Closes **Exploit A3** (unauthenticated contract bytecode substitution) and models `JUMPDEST`
validity **100% inside Positive-Cone**:
1. Proves the exact 3-bit `PUSH1..32` decode law `isPush1To32_bits_iff` (`0x60 ≤ b ≤ 0x7f ↔
   !b[7] ∧ b[6] ∧ b[5]`, with `b - 0x5f = (b % 32) + 1`) across all 256 byte values.
2. Defines `jauneScanStarts` (verbatim `Jaune/Machine.lean:3146` forward scan) and proves
   **`romPushRemScan_eq_jauneScanStarts`** — universal equivalence for **every** bytecode
   `List UInt8` and initial countdown `rem : Nat` between our circuit's `pushRem` recurrence
   `isValidJumpdest = (pushRem == 0) ∧ (byte == 0x5b)` and `Jaune`'s `jumpdestOk`!
3. Emits `bytecodeRomRowProgram : ZBuild Unit`, proving `Keccak256(code[0..codeLen)) == codeHash`
   via `keccakSpongeByte` + `keccakSpongePort`, zero-padding virtual trailing `STOP` rows at
   `pc ≥ codeLen`, shifting 256-bit `PUSH` immediates in-cone, and serving `bytecodeRomFetch`.
-/

/-- Pure `PUSH1..32` immediate byte count (`Jaune/Machine.lean:3143` `pushWidth`). -/
def pushImmediateWidth (b : UInt8) : Nat :=
  if 0x60 ≤ b.toNat ∧ b.toNat ≤ 0x7f then b.toNat - 0x5f else 0

/-- Hardware boolean factorization of `PUSH1..32` (`0x60..0x7f`):
    `0x60 = 0b0110_0000`, `0x7f = 0b0111_1111` — a byte is `PUSH1..32` iff `(b[7], b[6], b[5]) = (0, 1, 1)`,
    and its width `1..32` equals `(b % 32) + 1`! -/
def pushWidthBitFormula (b : UInt8) : Nat :=
  let n := b.toNat
  if !n.testBit 7 && n.testBit 6 && n.testBit 5 then (n % 32) + 1 else 0

/-- Kernel-checked equivalence over all 256 `UInt8` values! -/
theorem isPush1To32_bits_iff :
    ∀ b : Fin 256,
      pushImmediateWidth (UInt8.ofNat b.val) = pushWidthBitFormula (UInt8.ofNat b.val) := by
  decide +kernel

theorem pushImmediateWidth_eq_bitFormula (b : UInt8) :
    pushImmediateWidth b = pushWidthBitFormula b := by
  have h := isPush1To32_bits_iff ⟨b.toNat, b.toNat_lt⟩
  have hb : UInt8.ofNat b.toNat = b := UInt8.ofNat_toNat
  simpa [hb] using h

/-- Verbatim `Jaune/Machine.lean:3146` linear forward instruction-start scan. -/
def jauneScanStarts : List UInt8 → Nat → List Bool
  | [], _ => []
  | _ :: bs, n + 1 => false :: jauneScanStarts bs n
  | b :: bs, 0 => true :: jauneScanStarts bs (pushImmediateWidth b)

/-- One step of our Positive-Cone `pushRem` state machine: returns `(isOpStart, nextPushRem)`. -/
def romPushRemStep (pushRem : Nat) (b : UInt8) : Bool × Nat :=
  if pushRem == 0 then
    (true, pushImmediateWidth b)
  else
    (false, pushRem - 1)

/-- Full trace of `isOpStart` flags produced by our circuit's `romPushRemStep` recurrence. -/
def romPushRemScan : List UInt8 → Nat → List Bool
  | [], _ => []
  | b :: bs, rem =>
    let (isStart, rem') := romPushRemStep rem b
    isStart :: romPushRemScan bs rem'

/-- **Universal Equivalence Theorem (`BytecodeRom` Cone ↔ `Jaune` `scanStarts`)**:
    For **every** EVM bytecode sequence `code : List UInt8` and **every** initial countdown
    `rem : Nat`, the `pushRem` countdown recurrence produces the **exact same** instruction-start
    list as `Jaune`'s `scanStarts`! -/
theorem romPushRemScan_eq_jauneScanStarts :
    ∀ (code : List UInt8) (rem : Nat),
      romPushRemScan code rem = jauneScanStarts code rem
  | [], _ => rfl
  | b :: bs, 0 => by
    have h0 : (0 == 0) = true := rfl
    simp only [romPushRemScan, romPushRemStep, h0, ↓reduceIte, jauneScanStarts]
    rw [romPushRemScan_eq_jauneScanStarts bs (pushImmediateWidth b)]
  | b :: bs, n + 1 => by
    have hne : (n + 1 == 0) = false := rfl
    simp only [romPushRemScan, romPushRemStep, hne, Bool.false_eq_true, ↓reduceIte,
      Nat.add_sub_cancel, jauneScanStarts]
    rw [romPushRemScan_eq_jauneScanStarts bs n]

/-- Corollary: `JUMPDEST` validity `(pushRem == 0) && (byte == 0x5b)` at index `pc < code.length`
    agrees identically with `Jaune`'s `(code[pc] == 0x5b) && (scanStarts code 0).getD pc false`! -/
theorem romJumpdest_eq_jauneJumpdestOk (code : List UInt8) (pc : Nat) :
    ((code.getD pc 0 == 0x5b) && (romPushRemScan code 0).getD pc false) =
    ((code.getD pc 0 == 0x5b) && (jauneScanStarts code 0).getD pc false) := by
  rw [romPushRemScan_eq_jauneScanStarts]

/-! ## Single-Source Positive-Cone `BytecodeRom` Circuit (`ZBuild`) -/

/-- Each row of `BytecodeRom` represents one `(codeHash, pc)` byte slot (`0 ≤ pc < paddedLen`,
    covering `0 .. codeLen - 1` plus up to 32 virtual zero-padded `STOP` bytes `codeLen .. codeLen + 32`
    so out-of-bounds `PC` fetches and truncated `PUSH1..32` immediates at the end of `code` are
    served uniformly in O(1) without C++ bounds branches!).
    In-cone constraints:
    1. `isPastEnd = (codeLen ≤ pc)` via 16-bit unsigned subtraction `zSubWord pc codeLen`.
    2. If `isPastEnd = 1`: `byte == 0x00` and `isValidJumpdest == 0`.
    3. If `isPastEnd = 0`: streams `(spongeId, pc, byte)` to `keccakSpongeByte`; at `pc == 0`
       consumes `(keccakSpongePort, spongeId, codeLen, codeHash)` proving `Keccak256(code) == codeHash`!
    4. `isPush = (!isPastEnd) ∧ !byte[7] ∧ byte[6] ∧ byte[5]`; `pushWidth = byte[4:0] + 1` (`1..32`).
    5. `pushRem' = if pushRem == 0 then (if isPush then pushWidth else 0) else pushRem - 1`.
    6. `isValidJumpdest = (!isPastEnd) ∧ (pushRem == 0) ∧ (byte == 0x5b)`.
    7. Big-endian immediate lookahead window `window256` (`code[pc+1 .. pc+32]`):
       `window256[248..255] == nextByte` and `window256[0..247] == nextWindow256[8..255]`!
       (At `pc`, `PUSH_w` simply masks the top `w` bytes of `window256` right-aligned — or shifts —
       giving the exact `U256` immediate in 1 lookup!). -/
def bytecodeRomRowProgram : ZBuild Unit := do
  let isActive     ← zHintBit
  let isFirstRow   ← zHintBit
  let isLastRowOfCode ← zHintBit
  let codeHash     ← zHintWord 256
  let spongeId     ← zHintWord 32
  let codeLen      ← zHintWord 16
  let pc           ← zHintWord 16
  let byte         ← zHintWord 8
  let pushRem      ← zHintWord 6
  let window256    ← zHintWord 256  -- big-endian 32 bytes `code[pc+1 .. pc+32]` (0-padded past `codeLen`)
  let nextByte     ← zHintWord 8
  let nextWindow256 ← zHintWord 256
  let fetchMult    ← zHintWord 24   -- 24-bit lookup multiplicity (`0 .. 16,777,215` reads per ROM byte!)

  -- 1. Check `isPastEnd = (pc ≥ codeLen)` via `zSubWord pc codeLen` (`geBit = 1 ↔ pc ≥ codeLen`)
  let (isPastEnd, _) ← zSubWord pc codeLen
  let inBounds ← zNot isPastEnd

  -- When `isPastEnd = 1`, `byte` MUST be `0x00` (`STOP`)
  let enPast ← zAnd isActive isPastEnd
  zAssertEqWordWhen enPast byte (zConstWord 8 0)

  -- 2. When `inBounds = 1 ∧ (pc % 8 == 0)`, stream the 8-byte zero-padded chunk `(byte :: window256[top 7 bytes])`
  --    into `keccakSpongeByte`! Notice `window256` already holds `code[pc+1 .. pc+7]` (zero-padded past `codeLen`
  --    by the `bytecodeSeq` recurrence + `isPastEnd → byte == 0`!), so every 8-byte lane is 100% authenticated!
  let pcMod8Zero ← zIsZeroWord (pc.extract 0 3)
  let enChunk ← zAnd isActive (← zAnd inBounds pcMod8Zero)
  let chunkIdx29 := (pc.extract 3 16) ++ zConstWord 16 0
  let (_, remCode) ← zSubWord codeLen pc
  let shortLane ← zIsZeroWord (remCode.extract 3 16)
  let chunkValid4 ← zMuxWord shortLane ((remCode.extract 0 3).push .constFalse) (zConstWord 4 8)
  -- `byte` is `code[pc]`; `code[pc+1 + k]` (`k = 0..6`) sits at `window256[248 - 8*k .. 256 - 8*k]`!
  let mut romLane64 : Array SymWire := byte
  for k in [:7] do
    let lo := 248 - 8 * k
    romLane64 := romLane64 ++ window256.extract lo (lo + 8)
  zEmitBusPort BusChannel.keccakSpongeByte.toNat true enChunk
    (spongeId ++ chunkIdx29 ++ chunkValid4 ++ romLane64)

  -- At `isFirstRow = 1`: `pc == 0`, `pushRem == 0`, and bind `(spongeId, streamedOnBus=1, codeLen32, codeHash)` to `keccakSpongePort`!
  let enFirst ← zAnd isActive isFirstRow
  zAssertEqWordWhen enFirst pc (zConstWord 16 0)
  zAssertEqWordWhen enFirst pushRem (zConstWord 6 0)
  let codeLen32 := codeLen ++ zConstWord 16 0
  let mut codeHashRaw : Array SymWire := Array.mkEmpty 256
  for bIdx in [:32] do
    let lo := 8 * (31 - bIdx)
    codeHashRaw := codeHashRaw ++ codeHash.extract lo (lo + 8)
  zEmitBusPort BusChannel.keccakSpongePort.toNat false enFirst
    (spongeId ++ #[zConst true] ++ codeLen32 ++ codeHashRaw)

  -- Non-first row of same contract consumes `(codeHash, spongeId, codeLen, pc, byte, pushRem, window256)` from `bytecodeSeq`
  let notFirst ← zNot isFirstRow
  let enSeqIn ← zAnd isActive notFirst
  zEmitBusPort BusChannel.bytecodeSeq.toNat false enSeqIn
    (codeHash ++ spongeId ++ codeLen ++ pc ++ byte ++ pushRem ++ window256)

  -- 3. `PUSH1..32` detection & `pushRem` 6-bit countdown FSM
  let remIsZero ← zIsZeroWord pushRem
  let nb7 ← zNot byte[7]!
  let b65 ← zAnd byte[6]! byte[5]!
  let rawPush ← zAnd nb7 b65
  let isPushOp ← zAnd inBounds (← zAnd remIsZero rawPush)

  -- `pushWidth = byte[0..4] + 1` in 6 bits
  let low5As6 : BitWord := (byte.extract 0 5).push .constFalse
  let (_, pushWidth6) ← zAddWord low5As6 (zConstWord 6 1)
  let freshRem ← zMuxWord isPushOp pushWidth6 (zConstWord 6 0)
  let (_, decRem) ← zSubWord pushRem (zConstWord 6 1)
  -- A fresh push implies remIsZero, so the two terms are disjoint.
  let decEnabled ← zNot remIsZero
  let mut nextPushRem := Array.mkEmpty 6
  for i in [:6] do
    let remaining ← zAnd decEnabled decRem[i]!
    nextPushRem := nextPushRem.push (← zEmitOp [(freshRem[i]!,1), (remaining,1)])

  -- 4. `isValidJumpdest = inBounds ∧ (pushRem == 0) ∧ (byte == 0x5b)`
  let is5b ← zEqWord byte (zConstWord 8 0x5b)
  let isValidJumpdest ← zAnd inBounds (← zAnd remIsZero is5b)

  -- 5. 32-byte sliding immediate lookahead window:
  --    `window256` (little-endian bits of 32-byte word where MSB byte `248..255` is `code[pc+1]` and
  --    bytes `0..247` are `code[pc+2 .. pc+32]`) links to `nextByte` (`code[pc+1]`) and
  --    `nextWindow256` (`code[pc+2 .. pc+33]`):
  --    Specifically, `window256[248..255] == nextByte` and `window256[0..247] == nextWindow256[8..255]`!
  let notLast ← zNot isLastRowOfCode
  let enSeqOut ← zAnd isActive notLast
  zAssertEqWordWhen enSeqOut (window256.extract 248 256) nextByte
  zAssertEqWordWhen enSeqOut (window256.extract 0 248) (nextWindow256.extract 8 256)
  -- On the final padded row (`isLastRowOfCode = 1`, which must have `isPastEnd = 1`!), `window256 == 0`!
  let enLast ← zAnd isActive isLastRowOfCode
  zAssertZeroWhen enLast inBounds
  zAssertEqWordWhen enLast window256 (zConstWord 256 0)

  let (ovPc, nextPc) ← zAddWord pc (zConstWord 16 1)
  zAssertZeroWhen enSeqOut ovPc
  zEmitBusPort BusChannel.bytecodeSeq.toNat true enSeqOut
    (codeHash ++ spongeId ++ codeLen ++ nextPc ++ nextByte ++ nextPushRem ++ nextWindow256)

  -- 6. Serve `(codeHash, pc, byte, isValidJumpdest, window256)` on `bytecodeRomFetch` with 24-bit multiplicity!
  zEmitBusLookupTablePort BusChannel.bytecodeRomFetch.toNat isActive fetchMult
    (codeHash ++ pc ++ byte ++ #[isValidJumpdest] ++ window256)

end ZkEvm
