import Spliff.Builder
import PositiveConeGram.TopLevel
import SolanaSlot.Cones

/-! Local instruction decoding, address and privilege predicates, and
    truncated Merkle sibling routing. The surrounding VM must supply the
    authenticated instruction, account permissions and path. -/

namespace SolanaSlot.RomAndFrameCones

open Spliff.Circuits PositiveConeGram.TopLevel
open SolanaSlot.Cones

set_option autoImplicit false
set_option maxHeartbeats 2000000

/-! ## 1. Circuit 13: sBPF `v0 + v3` 64-bit Instruction Word ROM Decoder (`sbpf_rom_decode.cone`) -/

/-- Pure reference for 64-bit sBPF `v0 + v3` instruction word decode:
    `insn64 = opc(0..7) | dst(8..11) | src(12..15) | off(16..31) | imm(32..63)`.
    Outputs `10` class flags + `64`-bit sign-extended `off64` + `64`-bit sign-extended `imm64` = `138` bits:
    - `cls = opc &&& 7`:
      - `bit 0`: `isLdx` (`cls == 1`)
      - `bit 1`: `isSt`  (`cls == 2`)
      - `bit 2`: `isStx` (`cls == 3`)
      - `bit 3`: `isAlu32` (`cls == 4`)
      - `bit 4`: `isJmp64` (`cls == 5`)
      - `bit 5`: `isJmp32` (`cls == 6`)
      - `bit 6`: `isAlu64` (`cls == 7`)
      - `bit 7`: `isRegSrc` (`opc.testBit 3`)
      - `bit 8`: `isCallOrExit` (`opc == 0x85 || opc == 0x8d || opc == 0x95`)
      - `bit 9`: `isV3Hor64` (`opc == 0xf7`, sBPF `v3` 64-bit high-OR immediate) -/
def evalSbpfRomDecode (insn64 : Nat) : Array Bool :=
  let w := insn64 % (2^64)
  let opc := w % 256
  let cls := opc % 8
  let off16 := (w >>> 16) % 65536
  let imm32 := (w >>> 32) % (2^32)
  let offNeg := off16.testBit 15
  let immNeg := imm32.testBit 31
  let isCallOrExit := (opc == 0x85) || (opc == 0x8d) || (opc == 0x95)
  let isV3Hor64 := (opc == 0xf7)
  Id.run do
    let mut out := #[
      cls == 1,
      cls == 2,
      cls == 3,
      cls == 4,
      cls == 5,
      cls == 6,
      cls == 7,
      opc.testBit 3,
      isCallOrExit,
      isV3Hor64
    ]
    for i in [:64] do
      out := out.push (if i < 16 then off16.testBit i else offNeg)
    for i in [:64] do
      out := out.push (if i < 32 then imm32.testBit i else immNeg)
    return out

def eqConst8 {s : Shape} (b : Word) (val : Nat) : Build s Ref := do
  let mut acc := oneRef
  for i in [:8] do
    let bitMatch ← if val.testBit i then pure b[i]! else complement b[i]!
    acc ← band acc bitMatch
  return acc

def eqConst3 {s : Shape} (b : Word) (val : Nat) : Build s Ref := do
  let m0 ← if val.testBit 0 then pure b[0]! else complement b[0]!
  let m1 ← if val.testBit 1 then pure b[1]! else complement b[1]!
  let m2 ← if val.testBit 2 then pure b[2]! else complement b[2]!
  let t ← band m0 m1
  band t m2

def sbpfRomDecodeProgram {s : Shape} : Build s Word := do
  let _ ← literal false
  let _ ← literal true
  let insn ← inputWord 64
  let opc := insn.extract 0 8
  let cls := insn.extract 0 3

  let isLdx   ← eqConst3 cls 1
  let isSt    ← eqConst3 cls 2
  let isStx   ← eqConst3 cls 3
  let isAlu32 ← eqConst3 cls 4
  let isJmp64 ← eqConst3 cls 5
  let isJmp32 ← eqConst3 cls 6
  let isAlu64 ← eqConst3 cls 7
  let isRegSrc := opc[3]!

  let is85 ← eqConst8 opc 0x85
  let is8d ← eqConst8 opc 0x8d
  let is95 ← eqConst8 opc 0x95
  let c12  ← bor is85 is8d
  let isCallOrExit ← bor c12 is95
  let isV3Hor64 ← eqConst8 opc 0xf7

  let mut off64 := #[]
  for i in [:64] do
    off64 := off64.push (if i < 16 then insn[16 + i]! else insn[31]!)
  let mut imm64 := #[]
  for i in [:64] do
    imm64 := imm64.push (if i < 32 then insn[32 + i]! else insn[63]!)

  let out := #[isLdx, isSt, isStx, isAlu32, isJmp64, isJmp32, isAlu64,
               isRegSrc, isCallOrExit, isV3Hor64] ++ off64 ++ imm64
  outputWord out 138
  return out

-- Witness bit count for `sbpfRomDecodeProgram`:
-- inputs: 64
-- 7 × eqConst3 (2 bands each) = 14
-- 4 × eqConst8 (8 bands each) = 32
-- 2 × bor (1 band each) = 2
-- total m = 64 + 14 + 32 + 2 = 112!
def romDecodeShape (insn64 : Nat) : Shape :=
  ⟨64, 112, 64, packBits #[(insn64, 64)]⟩

def romDecodeRun (insn64 : Nat) : Word × Machine (romDecodeShape insn64) :=
  sbpfRomDecodeProgram (start (romDecodeShape insn64))

theorem romDecodeCone_wf (insn64 : Nat) :
    WfDag (romDecodeRun insn64).2.dag ∧ DistinctInputs (romDecodeRun insn64).2.dag :=
  ⟨(romDecodeRun insn64).2.wf, (romDecodeRun insn64).2.dist⟩

/-! ## 2. Circuit 14: Guest Memory Effective Address + Write Permission + CPI Privilege Cone (`sbpf_mem_priv.cone`) -/

/-- Pure reference for Guest Memory Address + Region Write Permission + CPI Privilege Non-Escalation:
    Inputs (`86` bits):
    - `base64` (64b), `off16` (16b): `vaddr = (base64 + sext16(off16)) % 2^{64}`
    - `flags` (`6` bits, `[isStore, regionWritable, parentWritable, childWritable, parentSigner, childSigner]`)
    Checks:
    1. `regionValid`: `vaddr >>> 32` is in `{1, 2, 3, 4}` (`0 < (vaddr >>> 32) ≤ 4`)
    2. `storePermOk`: `isStore → (regionWritable ∧ (vaddr >>> 32) ≠ 1)` (`rodata` at `0x1_0000_0000` is NEVER writable!)
    3. `cpiPrivOk`: `(childWritable → parentWritable) ∧ (childSigner → parentSigner)`
    Outputs: `vaddr` (64b) ++ `[regionValid, storePermOk, cpiPrivOk, allOk]` (4b) = `68` bits! -/
def evalSbpfMemPriv (base64 off16 flags6 : Nat) : Array Bool :=
  let b64 := base64 % (2^64)
  let o16 := off16 % 65536
  let sext := if o16.testBit 15 then o16 ||| (((2^48 - 1) <<< 16)) else o16
  let vaddr := (b64 + sext) % (2^64)
  let regHi := vaddr >>> 32
  let isStore   := flags6.testBit 0
  let regWr     := flags6.testBit 1
  let parWr     := flags6.testBit 2
  let chWr      := flags6.testBit 3
  let parSig    := flags6.testBit 4
  let chSig     := flags6.testBit 5
  let regionValid := decide (1 ≤ regHi ∧ regHi ≤ 4)
  let storePermOk := !isStore || (regWr && decide (regHi != 1))
  let cpiPrivOk   := (!chWr || parWr) && (!chSig || parSig)
  let allOk       := regionValid && storePermOk && cpiPrivOk
  Id.run do
    let mut out := #[]
    for i in [:64] do out := out.push (vaddr.testBit i)
    out := out ++ #[regionValid, storePermOk, cpiPrivOk, allOk]
    return out

def sbpfMemPrivProgram {s : Shape} : Build s Word := do
  let _ ← literal false
  let _ ← literal true
  let base64 ← inputWord 64
  let off16  ← inputWord 16
  let flags  ← inputWord 6

  let mut sextOff := #[]
  for i in [:64] do
    sextOff := sextOff.push (if i < 16 then off16[i]! else off16[15]!)
  let (vaddr, _) ← addWithCarry base64 sextOff zeroRef 64

  -- High 32 bits `regHi = vaddr[32..63]`: must have `vaddr[35..63] == 0` and `reg3 ∈ {1, 2, 3, 4}`!
  let hiZero ← wordIsZero (vaddr.extract 35 64) 29
  let reg3 := vaddr.extract 32 35
  let isR1 ← eqConst3 reg3 1
  let isR2 ← eqConst3 reg3 2
  let isR3 ← eqConst3 reg3 3
  let isR4 ← eqConst3 reg3 4
  let r12  ← bor isR1 isR2
  let r34  ← bor isR3 isR4
  let r14  ← bor r12 r34
  let regionValid ← band hiZero r14

  let isStore := flags[0]!
  let regWr   := flags[1]!
  let parWr   := flags[2]!
  let chWr    := flags[3]!
  let parSig  := flags[4]!
  let chSig   := flags[5]!

  let notR1 ← complement isR1
  let canStore ← band regWr notR1
  let notStore ← complement isStore
  let storePermOk ← bor notStore canStore

  let notChWr  ← complement chWr
  let wrPrivOk ← bor notChWr parWr
  let notChSig ← complement chSig
  let sigPrivOk ← bor notChSig parSig
  let cpiPrivOk ← band wrPrivOk sigPrivOk

  let t12 ← band regionValid storePermOk
  let allOk ← band t12 cpiPrivOk
  publicPinBit allOk
  let out := vaddr ++ #[regionValid, storePermOk, cpiPrivOk, allOk]
  outputWord out 68
  return out

-- Witness bit count for `sbpfMemPrivProgram`:
-- inputs: 64 + 16 + 6 = 86
-- addWithCarry(64) -> 64
-- wordIsZero(29) -> 29
-- 4 × eqConst3 (2 each) -> 8
-- 3 × bor -> 3
-- band -> 1
-- band(1) + bor(1) -> 2
-- bor(1) + bor(1) + band(1) -> 3
-- band(1) + band(1) -> 2
-- total m = 86 + 64 + 29 + 8 + 3 + 1 + 2 + 3 + 2 = 198!
def memPrivShape (base64 off16 flags6 : Nat) : Shape :=
  ⟨86, 198, 86, packBits #[(base64, 64), (off16, 16), (flags6, 6)]⟩

def memPrivRun (base64 off16 flags6 : Nat) : Word × Machine (memPrivShape base64 off16 flags6) :=
  sbpfMemPrivProgram (start (memPrivShape base64 off16 flags6))

theorem memPrivCone_wf (base64 off16 flags6 : Nat) :
    WfDag (memPrivRun base64 off16 flags6).2.dag ∧ DistinctInputs (memPrivRun base64 off16 flags6).2.dag :=
  ⟨(memPrivRun base64 off16 flags6).2.wf, (memPrivRun base64 off16 flags6).2.dist⟩

/-- Formal CPI Privilege Non-Escalation Theorem (`Negative Control #5`):
    Escalating `childWritable = 1` with `parentWritable = 0` (`flags = 0b001000`) or
    `childSigner = 1` with `parentSigner = 0` (`flags = 0b100000`), or storing to read-only `rodata`
    `0x1_0000_0000` (`flags = 0b000011`), forces `allOk = false` (`REJECT`)! -/
theorem memPriv_blocks_cpi_escalation_and_rodata_write :
    (evalSbpfMemPriv 0x400000000 0 0b001000)[67]! = false ∧
    (evalSbpfMemPriv 0x400000000 0 0b100000)[67]! = false ∧
    (evalSbpfMemPriv 0x100000000 0 0b000011)[67]! = false ∧
    (evalSbpfMemPriv 0x400000010 8 0b111111)[67]! = true := by
  decide +kernel

/-! ## 3. Circuit 15: Dynamic Alpenglow 20-Byte Truncated Shred Merkle Path Swap (`shred_merkle_step.cone`) -/

/-- Pure reference for Agave 4.5 160-bit (`20`-byte) truncated Merkle sibling swap:
    Inputs: `cur160` (160b), `sib160` (160b), `posBit` (1b).
    If `posBit = 0`, `(left, right) = (cur160, sib160)`; if `posBit = 1`, `(left, right) = (sib160, cur160)`.
    Outputs `left160 ++ right160` (`320` bits), fed directly into `sha256.cone` with `"\x01SOLANA_MERKLE_SHREDS_NODE"`! -/
def evalShredMerkleStep (cur160 sib160 posBit : Nat) : Array Bool :=
  let c := cur160 % (2^160)
  let s := sib160 % (2^160)
  let swap := posBit % 2 == 1
  let l := if swap then s else c
  let r := if swap then c else s
  Id.run do
    let mut out := #[]
    for i in [:160] do out := out.push (l.testBit i)
    for i in [:160] do out := out.push (r.testBit i)
    return out

def shredMerkleStepProgram {s : Shape} : Build s Word := do
  let _ ← literal false
  let _ ← literal true
  let cur ← inputWord 160
  let sib ← inputWord 160
  let pos ← inputBit1
  let left  ← wordMux pos sib cur 160
  let right ← wordMux pos cur sib 160
  let out := left ++ right
  outputWord out 320
  return out

-- Witness bit count: inputs = 321, 2 × wordMux(160) = 640 -> total m = 961!
def shredMerkleShape (cur160 sib160 posBit : Nat) : Shape :=
  ⟨321, 961, 321, packBits #[(cur160, 160), (sib160, 160), (posBit, 1)]⟩

def shredMerkleRun (c s p : Nat) : Word × Machine (shredMerkleShape c s p) :=
  shredMerkleStepProgram (start (shredMerkleShape c s p))

theorem shredMerkleCone_wf (c s p : Nat) :
    WfDag (shredMerkleRun c s p).2.dag ∧ DistinctInputs (shredMerkleRun c s p).2.dag :=
  ⟨(shredMerkleRun c s p).2.wf, (shredMerkleRun c s p).2.dist⟩

end SolanaSlot.RomAndFrameCones
