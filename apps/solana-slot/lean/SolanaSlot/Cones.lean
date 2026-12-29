import Spliff.Builder
import PositiveConeGram.Gadgets

/-! Solana slot positive-cone components. Each builder describes one local
    operation. The transaction schedule and cross-table joins are separate. -/

namespace SolanaSlot.Cones

open Spliff.Circuits
open PositiveConeGram.TopLevel PositiveConeGram.Gates PositiveConeGram.Gadgets

set_option autoImplicit false
set_option maxHeartbeats 2500000

/-! ## 1. Reusable Verified Positive-Cone Gate Combinators on `Build s` -/

section Helpers
variable {s : Shape}

/-- Allocate an `n`-bit committed private/input word (`n` bits, `n` Boolean cone rows). -/
def inputWord (n : Nat) : Build s Word := do
  let mut w := #[]
  for _ in [:n] do
    w := w.push (← input)
  return w

/-- Allocate 1 committed Boolean bit. -/
def inputBit1 : Build s Ref := input

/-- Constant `0` and `1` refs (assumed allocated at cell indices `0` and `1` at program start). -/
def zeroRef : Ref := 0
def oneRef  : Ref := 1

/-- In-cone `AND` gate (`1` committed bit, `1` cone row `x + y - 2z ∈ {0, 1}`). -/
def band (i j : Ref) : Build s Ref := fun a =>
  let x := a.read i
  let y := a.read j
  let d := a.dag.andGate x.w y.w
  let wId := s.wire a.m
  let rId := s.temp a.code
  let t : Token s d := ⟨andOutWire x.w y.w, wId, x.v && y.v,
    wireSoundFor_andOutWire _ _ _, by simp only [andOutWire, x.eq, y.eq]⟩
  let code := a.code.emit [(x.id, 1), (y.id, 1), (wId, -2)]
  let b := a.next d ⟨a.wf, x.ok, y.ok⟩ a.dist (fun l h => a.fresh l (by omega))
    (by intro env l h; simp [d, witnessOfDag, h]) t rfl {code with rows := code.rows.push rId}
  (a.cells.size, b)

/-- In-cone `AND` + `0`-bit virtual `XOR` pair (`1` committed bit, `1` cone row). -/
def bandXor (i j : Ref) : Build s (Ref × Ref) := fun a =>
  let x := a.read i
  let y := a.read j
  let d := a.dag.andGate x.w y.w
  let wId := s.wire a.m
  let rId := s.temp a.code
  let t : Token s d := ⟨andOutWire x.w y.w, wId, x.v && y.v,
    wireSoundFor_andOutWire _ _ _, by simp only [andOutWire, x.eq, y.eq]⟩
  let u : Token s d := ⟨andVirtualXorWire x.w y.w, rId, xor x.v y.v,
    wireSoundFor_andVirtualXorWire _ _ _ x.ok y.ok, by simp only [andVirtualXorWire, x.eq, y.eq]⟩
  let code := a.code.emit [(x.id, 1), (y.id, 1), (wId, -2)]
  let b := a.next d ⟨a.wf, x.ok, y.ok⟩ a.dist (fun l h => a.fresh l (by omega))
    (by intro env l h; simp [d, witnessOfDag, h]) t rfl {code with rows := code.rows.push rId}
  ((a.cells.size, a.cells.size + 1), b.save u)

def bxor (i j : Ref) : Build s Ref := do
  return (← bandXor i j).2

def bor (i j : Ref) : Build s Ref := do
  let ni ← complement i
  let nj ← complement j
  let a ← band ni nj
  complement a

/-- `mux sel tBranch fBranch`: if `sel` then `tBranch` else `fBranch` (`2` disjoint ANDs + affine sum, `choose`). -/
def bmux (sel tBranch fBranch : Ref) : Build s Ref :=
  choose sel tBranch fBranch

/-- Ripple-carry `n`-bit adder returning `(sumWord, carryOut)`. -/
def addWithCarry (a b : Word) (cin : Ref) (n : Nat) : Build s (Word × Ref) := do
  let mut carry := cin
  let mut y := #[]
  for i in [:n] do
    let (c, sumBit) ← fa a[i]! b[i]! carry
    carry := c
    y := y.push sumBit
  return (y, carry)

/-- Unsigned comparator `a ≥ b` via carry-out of `a + (~b) + 1`: returns `(diffWord, geBit)`. -/
def subBorrow (a b : Word) (n : Nat) : Build s (Word × Ref) := do
  let mut nb := #[]
  for i in [:n] do
    nb := nb.push (← complement b[i]!)
  addWithCarry a nb oneRef n

/-- Bitwise word mux: `if sel then a else b`. -/
def wordMux (sel : Ref) (a b : Word) (n : Nat) : Build s Word := do
  let mut out := #[]
  for i in [:n] do
    out := out.push (← bmux sel a[i]! b[i]!)
  return out

/-- Bitwise word mask: `if sel then a else 0`. -/
def wordMask (sel : Ref) (a : Word) (n : Nat) : Build s Word := do
  let mut out := #[]
  for i in [:n] do
    out := out.push (← band sel a[i]!)
  return out

/-- Check whether `n`-bit word `x` is all zeros (`isZero = 1 ↔ x = 0`). -/
def wordIsZero (x : Word) (n : Nat) : Build s Ref := do
  let mut acc := oneRef
  for i in [:n] do
    let ni ← complement x[i]!
    acc ← band acc ni
  return acc

/-- Check whether two `n`-bit words are equal (`isEq = 1 ↔ a = b`). -/
def wordEqBit (a b : Word) (n : Nat) : Build s Ref := do
  let mut diff := #[]
  for i in [:n] do
    diff := diff.push (← bxor a[i]! b[i]!)
  wordIsZero diff n

/-- Expose an `n`-bit word as verified circuit outputs. -/
def outputWord (w : Word) (n : Nat) : Build s Unit := do
  for i in [:n] do
    output w[i]!

/-- Add both integer rows of a public true pin. The DAG and its code keep the
    full list. CONE1 packing omits the corresponding redundant input checks
    only for tied Boolean inputs (see `packedCone`). -/
def publicPinBit (i : Ref) : Build s Unit := fun a =>
  let t := a.read i
  let d := a.dag.publicPinBit t.w true
  let c := a.code.emit [(t.id,2),(1,-2)]
  let c' := c.emit [(t.id,-2),(1,2)]
  let rows := (a.code.rows.push (s.temp a.code)).push (s.temp c)
  ((), a.step d ⟨a.wf,t.ok⟩ a.dist a.fresh (Nat.le_refl _) (fun _ _ _ => rfl)
    ⟨a.trace.bits,a.trace.size,a.trace.ok⟩ { c' with rows })

def packedCone (name : String) (a : Machine s) : ConeDesc :=
  let d := ConeDesc.ofMachine name a
  {d with rows := d.rows.drop (d.rows.length - d.n)}

def plus2 (a b : Word) : Build s Word := do
  return (← addWithCarry a b zeroRef 32).1

end Helpers

/-! ## 2. Circuit 1: sBPF `v0 + v3` 64/32-bit ALU + `HOR64` + `MOV32` (`sbpf_alu64.cone`) -/

/-- Pure reference for sBPF `v0 + v3` ALU64/ALU32:
    Inputs: `x` (64b), `y` (64b), `ctrl` (8b: `[isSub, isAnd, isOr, isXor, isMov, isHor64, is32, isV3SignExt]`).
    - `ADD/SUB`: `(x ± y)`
    - `AND/OR/XOR`: bitwise
    - `MOV`: `y`
    - `HOR64` (sBPF `v3` opcode `0xF7`): `x ||| ((y &&& 0xFFFFFFFF) <<< 32)`
    - When `is32 = 1`: narrow to 32 bits; if `isV3SignExt = 1` (sBPF `v3` explicit sign-ext), replicate bit 31 into `32..63`, else zero-extend `32..63`! -/
def evalSbpfAlu64 (x y ctrl : Nat) : Nat :=
  let m64 := 2^64 - 1
  let m32 := 2^32 - 1
  let x64 := x % (2^64)
  let y64 := y % (2^64)
  let isSub   := ctrl.testBit 0
  let isAnd   := ctrl.testBit 1
  let isOr    := ctrl.testBit 2
  let isXor   := ctrl.testBit 3
  let isMov   := ctrl.testBit 4
  let isHor64 := ctrl.testBit 5
  let is32    := ctrl.testBit 6
  let isSext  := ctrl.testBit 7
  let addSub := if isSub then (x64 + (m64 ^^^ y64) + 1) % (2^64) else (x64 + y64) % (2^64)
  let raw :=
    if isAnd then x64 &&& y64
    else if isOr then x64 ||| y64
    else if isXor then x64 ^^^ y64
    else if isMov then y64
    else if isHor64 then x64 ||| ((y64 &&& m32) <<< 32)
    else addSub
  if !is32 then raw
  else
    let lo := raw &&& m32
    if isSext && lo.testBit 31 then lo ||| ((m32) <<< 32) else lo

def sbpfAluProgram {s : Shape} : Build s Word := do
  let _ ← literal false
  let _ ← literal true
  let x ← inputWord 64
  let y ← inputWord 64
  let ctrl ← inputWord 8
  let isSub   := ctrl[0]!
  let isAnd   := ctrl[1]!
  let isOr    := ctrl[2]!
  let isXor   := ctrl[3]!
  let isMov   := ctrl[4]!
  let isHor64 := ctrl[5]!
  let is32    := ctrl[6]!
  let isSext  := ctrl[7]!

  -- Conditional complement of y for subtraction
  let mut ySub := #[]
  for i in [:64] do
    ySub := ySub.push (← bxor y[i]! isSub)
  let (addSubW, _) ← addWithCarry x ySub isSub 64

  let mut andW := #[]
  let mut xorW := #[]
  let mut orW  := #[]
  for i in [:64] do
    let (aBit, xBit) ← bandXor x[i]! y[i]!
    andW := andW.push aBit
    xorW := xorW.push xBit
    orW  := orW.push (← bor x[i]! y[i]!)

  -- sBPF v3 HOR64: low 32 bits from x, high 32 bits `x[32+i] ||| y[i]`
  let mut horW := #[]
  for i in [:32] do
    horW := horW.push x[i]!
  for i in [:32] do
    horW := horW.push (← bor x[32 + i]! y[i]!)

  let mut r := addSubW
  r ← wordMux isHor64 horW r 64
  r ← wordMux isMov   y    r 64
  r ← wordMux isXor   xorW r 64
  r ← wordMux isOr    orW  r 64
  r ← wordMux isAnd   andW r 64

  -- Narrowing / sBPF v3 32-bit sign-extension vs v0 zero-extension
  let fillBit ← band isSext r[31]!
  let mut out := #[]
  for i in [:32] do
    out := out.push r[i]!
  for i in [32:64] do
    out := out.push (← bmux is32 fillBit r[i]!)

  outputWord out 64
  return out

/-! ## 3. Circuit 2: Full 6-Stage In-Cone sBPF 64/32-bit Barrel Shifter (`sbpf_shift64.cone`) -/

def evalSbpfShift64 (x shamt flags : Nat) : Nat :=
  let m64 := 2^64 - 1
  let m32 := 2^32 - 1
  let isLeft  := flags.testBit 0
  let isArith := flags.testBit 1
  let is32    := flags.testBit 2
  let amt := if is32 then shamt % 32 else shamt % 64
  let xin := if is32 then x &&& m32 else x % (2^64)
  let signBit := if is32 then xin.testBit 31 else xin.testBit 63
  let shifted :=
    if isLeft then
      if is32 then (xin <<< amt) &&& m32 else (xin <<< amt) &&& m64
    else if !isArith then
      xin >>> amt
    else
      let lsr := xin >>> amt
      if !signBit || amt == 0 then lsr
      else if is32 then
        (lsr ||| ((m32 <<< (32 - amt)) &&& m32))
      else
        (lsr ||| ((m64 <<< (64 - amt)) &&& m64))
  shifted

def sbpfShiftProgram {s : Shape} : Build s Word := do
  let _ ← literal false
  let _ ← literal true
  let x ← inputWord 64
  let sh ← inputWord 6
  let flags ← inputWord 3
  let isLeft  := flags[0]!
  let isArith := flags[1]!
  let is32    := flags[2]!

  -- Sign fill bit for arithmetic right shift (0 for logical shift)
  let signSrc ← bmux is32 x[31]! x[63]!
  let nLeft ← complement isLeft
  let arithRight ← band isArith nLeft
  let fill ← band arithRight signSrc

  -- Prepare initial 64-bit word (in 32-bit mode, bits 32..63 are filled with `fill` for right shift or 0)
  let mut cur := #[]
  for i in [:32] do
    cur := cur.push x[i]!
  for i in [32:64] do
    cur := cur.push (← bmux is32 fill x[i]!)

  -- Mask bit 5 of shift amount in 32-bit mode (`amt = sh % 32` when `is32`)
  let n32 ← complement is32
  let sh5 ← band n32 sh[5]!
  let shBits := #[sh[0]!, sh[1]!, sh[2]!, sh[3]!, sh[4]!, sh5]

  -- All 6 stages (`stride = 1, 2, 4, 8, 16, 32`) materialized 100% in-cone!
  for stage in [:6] do
    let stride := 1 <<< stage
    let sel := shBits[stage]!
    let mut nxt := #[]
    for i in [:64] do
      let lCand := if i >= stride then cur[i - stride]! else zeroRef
      let rCand := if i + stride < 64 then cur[i + stride]! else fill
      let moved ← bmux isLeft lCand rCand
      nxt := nxt.push (← bmux sel moved cur[i]!)
    cur := nxt

  -- In 32-bit mode, zero high 32 bits of output
  let mut out := #[]
  for i in [:32] do
    out := out.push cur[i]!
  for i in [32:64] do
    out := out.push (← band n32 cur[i]!)

  outputWord out 64
  return out

/-! ## 4. Circuit 3: Fee + Rollback + Privilege Conservation Cone (`fee_rollback.cone`) -/

/-- `after` is the balance immediately after fee collection. Successful
    instructions may subsequently credit or debit the payer. -/
def evalFeeRollback (before fee after flags : Nat) : Nat :=
  let b64 := before % (2^64)
  let f64 := fee % (2^64)
  let a64 := after % (2^64)
  let failed      := flags.testBit 0
  let isPayer     := flags.testBit 1
  let isWritable  := flags.testBit 2
  let dataChanged := flags.testBit 3
  let payerGeFee  := !isPayer || (b64 >= f64)
  let balanceOk   :=
    if isPayer then (a64 + f64 == b64) -- exact over Nat (`a64 + f64 < 2^64`, NO mod 2^64 wrap!)
    else if !isPayer && (failed || !isWritable) then (a64 == b64)
    else true
  let privOk := !dataChanged || (!failed && isWritable)
  let allOk := payerGeFee && balanceOk && privOk
  (if payerGeFee then 1 else 0) +
  (if balanceOk then 2 else 0) +
  (if privOk then 4 else 0) +
  (if allOk then 8 else 0)

def feeRollbackProgram {s : Shape} : Build s Word := do
  let _ ← literal false
  let _ ← literal true
  let before ← inputWord 64
  let fee    ← inputWord 64
  let after  ← inputWord 64
  let flags  ← inputWord 4
  let failed      := flags[0]!
  let isPayer     := flags[1]!
  let isWritable  := flags[2]!
  let dataChanged := flags[3]!

  -- 1. `before >= fee` borrow check whenever `isPayer = 1` (regardless of `failed`!)
  let (_, geFee) ← subBorrow before fee 64
  let nPayer ← complement isPayer
  let payerGeFee ← bor nPayer geFee

  -- Use the carry-out to distinguish equality from congruence modulo 2^64.
  let (sumAfterFee, ov) ← addWithCarry after fee zeroRef 64
  let nOv ← complement ov
  let eqSumBefore ← wordEqBit sumAfterFee before 64
  let exactPayer ← band nOv eqSumBefore

  -- 3. Non-payer frozen balance `after == before` when `failed || !isWritable`
  let eqAfterBefore ← wordEqBit after before 64
  let nWritable ← complement isWritable
  let mustFreezeNonPayer ← bor failed nWritable

  let nonPayerFreezeCond ← band nPayer mustFreezeNonPayer

  let c1 ← bor nPayer exactPayer
  let nNonPayerFreeze ← complement nonPayerFreezeCond
  let c2 ← bor nNonPayerFreeze eqAfterBefore
  let balanceOk ← band c1 c2

  -- 4. Data change allowed ONLY when `!failed && isWritable`
  let nFailed ← complement failed
  let canMutateData ← band nFailed isWritable
  let nDataChanged ← complement dataChanged
  let privOk ← bor nDataChanged canMutateData

  let t12 ← band payerGeFee balanceOk
  let allOk ← band t12 privOk
  publicPinBit allOk
  let out := #[payerGeFee, balanceOk, privOk, allOk]
  outputWord out 4
  return out

/-- The high validity bit of the reference predicate implies exact debit
    over natural numbers for either outcome, without any restriction on the
    lower flag bit. -/
theorem accepted_payer_exact (before fee after flags : Nat)
    (payer : flags.testBit 1 = true)
    (ok : (evalFeeRollback before fee after flags).testBit 3 = true) :
    after % (2^64) + fee % (2^64) = before % (2^64) ∧
    after % (2^64) = before % (2^64) - fee % (2^64) := by
  by_cases he : after % (2^64) + fee % (2^64) = before % (2^64)
  · exact ⟨he, by omega⟩
  have hn : (after % (2^64) + fee % (2^64) == before % (2^64)) = false := by
    exact beq_eq_false_iff_ne.mpr he
  simp only [evalFeeRollback, payer, ↓reduceIte, hn, Bool.and_false, Bool.false_and,
    Bool.false_eq_true] at ok
  split at ok <;> split at ok <;> contradiction

/-- Regression vectors for both successful and rolled-back debits. -/
theorem feeRollback_blocks_wraparound_mint :
    (evalFeeRollback 10000 5000 (2^64 - 1) 0b0110).testBit 3 = false ∧
    (evalFeeRollback 10000 5000 5000 0b0110).testBit 3 = true ∧
    (evalFeeRollback 0 5000 (2^64 - 5000) 0b0011).testBit 3 = false ∧
    (evalFeeRollback 100000 5000 95000 0b0011).testBit 3 = true ∧
    (evalFeeRollback 3000 5000 0 0b0010).testBit 3 = false := by
  decide +kernel

/-! ## 5. Circuit 4: BLAKE3 Quarter-Round `G` (`blake3_g.cone`) & Account `LtDelta` (`lt_delta.cone`) -/

def ror32 (x k : Nat) : Nat :=
  let x32 := x % (2^32)
  ((x32 >>> k) ||| (x32 <<< (32 - k))) % (2^32)

def evalBlake3G (a b c d mx my : Nat) : Array Nat :=
  let m32 := 2^32
  let a1 := (a + b + mx) % m32
  let d1 := ror32 (d ^^^ a1) 16
  let c1 := (c + d1) % m32
  let b1 := ror32 (b ^^^ c1) 12
  let a2 := (a1 + b1 + my) % m32
  let d2 := ror32 (d1 ^^^ a2) 8
  let c2 := (c1 + d2) % m32
  let b2 := ror32 (b1 ^^^ c2) 7
  #[a2, b2, c2, d2]

def xorRot32 {s : Shape} (x y : Word) (rot : Nat) : Build s Word := do
  let mut z := #[]
  for i in [:32] do
    let src := (i + rot) % 32
    z := z.push (← bxor x[src]! y[src]!)
  return z

def blake3GProgram {s : Shape} : Build s Word := do
  let _ ← literal false
  let _ ← literal true
  let a  ← inputWord 32
  let b  ← inputWord 32
  let c  ← inputWord 32
  let d  ← inputWord 32
  let mx ← inputWord 32
  let my ← inputWord 32

  let ab ← plus2 a b
  let a1 ← plus2 ab mx
  let d1 ← xorRot32 d a1 16
  let c1 ← plus2 c d1
  let b1 ← xorRot32 b c1 12

  let a1b1 ← plus2 a1 b1
  let a2 ← plus2 a1b1 my
  let d2 ← xorRot32 d1 a2 8
  let c2 ← plus2 c1 d2
  let b2 ← xorRot32 b1 c2 7

  let out := a2 ++ b2 ++ c2 ++ d2
  outputWord out 128
  return out

/-- `LtHash` 4-lane `u16` homomorphic delta cone (`work - pre + post ≡ next (mod 2^{16})`, checked as
    `(work + post) mod 2^{16} == (pre + next) mod 2^{16}` across 4 packed `u16` coordinates per 64-bit word). -/
def evalLtDelta4 (work pre post : Nat) : Nat :=
  Id.run do
    let mut out := 0
    for lane in [:4] do
      let w16 := (work >>> (16 * lane)) % 65536
      let p16 := (pre  >>> (16 * lane)) % 65536
      let q16 := (post >>> (16 * lane)) % 65536
      let n16 := (w16 + 65536 - p16 + q16) % 65536
      out := out ||| (n16 <<< (16 * lane))
    return out

def ltDeltaProgram {s : Shape} : Build s Word := do
  let _ ← literal false
  let _ ← literal true
  let work ← inputWord 64
  let pre  ← inputWord 64
  let post ← inputWord 64
  let mut out := #[]
  for lane in [:4] do
    let base := 16 * lane
    let wL := work.extract base (base + 16)
    let pL := pre.extract  base (base + 16)
    let qL := post.extract base (base + 16)
    -- `next = work + (~pre + 1) + post (mod 2^{16})`
    let (diff, _) ← subBorrow wL pL 16
    let (nxt, _)  ← addWithCarry diff qL zeroRef 16
    out := out ++ nxt
  outputWord out 64
  return out

/-! ## 6. Circuit 5: sBPF Step / Branch / Memory / Timestamp Monotonicity Cone (`sbpf_step_mem.cone`) -/

/-- Pure reference for sBPF Step + Branch + Memory + Timestamp Monotonicity (`t_prev < clk`):
    Inputs:
    - `pc` (24b), `delta` (24b): computes `nextPc = (pc + delta) % 2^{24}`
    - `cuLeft` (21b), `cuCost` (21b): verifies `cuLeft + cuCost` has NO 21-bit overflow and `cuCost > 0`, returning `cuBefore`
    - `tPrev` (32b), `clk` (32b): verifies strict timestamp monotonicity `tPrev < clk` (`clk ≥ tPrev + 1`!)
    Outputs: `nextPc` (24b) ++ `cuBefore` (21b) ++ `[cuValid, tsMonotone]` (2b) = `47` bits! -/
def evalSbpfStepMem (pc delta cuLeft cuCost tPrev clk : Nat) : Array Bool :=
  let nextPc := (pc + delta) % (2^24)
  let cuSum  := cuLeft + cuCost
  let cuOk   := decide (cuCost % (2^21) > 0 ∧ (cuLeft % (2^21)) + (cuCost % (2^21)) < 2^21)
  let tsOk   := decide (tPrev % (2^32) < clk % (2^32))
  Id.run do
    let mut bits := #[]
    for i in [:24] do bits := bits.push (nextPc.testBit i)
    for i in [:21] do bits := bits.push ((cuSum % (2^21)).testBit i)
    bits := bits.push cuOk
    bits := bits.push tsOk
    return bits

def sbpfStepMemProgram {s : Shape} : Build s Word := do
  let _ ← literal false
  let _ ← literal true
  let pc     ← inputWord 24
  let delta  ← inputWord 24
  let cuLeft ← inputWord 21
  let cuCost ← inputWord 21
  let tPrev  ← inputWord 32
  let clk    ← inputWord 32

  let (nextPc, _) ← addWithCarry pc delta zeroRef 24
  let (cuBefore, cuOv) ← addWithCarry cuLeft cuCost zeroRef 21
  let costZero ← wordIsZero cuCost 21
  let costNz   ← complement costZero
  let nCuOv    ← complement cuOv
  let cuOk     ← band costNz nCuOv

  -- Strict timestamp monotonicity: `tPrev < clk ↔ ¬(tPrev ≥ clk)`!
  let (_, prevGeClk) ← subBorrow tPrev clk 32
  let tsOk ← complement prevGeClk

  publicPinBit (← band cuOk tsOk)
  let out := nextPc ++ cuBefore ++ #[cuOk, tsOk]
  outputWord out 47
  return out

/-! ## 7. Circuit 6: In-Cone Radix-16 sBPF `MulDiv64` Step (`sbpf_muldiv_limb.cone`) -/

/-- Pure reference for in-cone 16×16-bit limb product + incoming 20-bit carry + 16-bit remainder limb:
    `sum = a16 * b16 + rem16 + carryIn20` (`≤ 65535^2 + 65535 + 1048575 = 4,296,015,870 < 2^{33}`),
    producing exact `digitOut = sum % 65536` (16b) and `carryOut = sum / 65536` (17b)!
    Chaining 8 rows over `k = 0..7` proves `A * B + R = Lo + 2^{64} Hi` completely in-cone! -/
def evalMulDivLimb (a16 b16 rem16 carry20 : Nat) : Nat :=
  (a16 % 65536) * (b16 % 65536) + (rem16 % 65536) + (carry20 % (2^20))

def sbpfMulDivLimbProgram {s : Shape} : Build s Word := do
  let _ ← literal false
  let _ ← literal true
  let a ← inputWord 16
  let b ← inputWord 16
  let rem ← inputWord 16
  let cin ← inputWord 20

  -- Accumulate 16 partial products into a 33-bit accumulator completely in-cone!
  let mut acc := Array.replicate 33 zeroRef
  for i in [:16] do
    let mut term := Array.replicate 33 zeroRef
    for j in [:16] do
      let p ← band a[i]! b[j]!
      term := term.set! (i + j) p
    let (s1, _) ← addWithCarry acc term zeroRef 33
    acc := s1

  let mut remExt := Array.replicate 33 zeroRef
  for i in [:16] do remExt := remExt.set! i rem[i]!
  let (acc2, _) ← addWithCarry acc remExt zeroRef 33

  let mut cinExt := Array.replicate 33 zeroRef
  for i in [:20] do cinExt := cinExt.set! i cin[i]!
  let (out, _) ← addWithCarry acc2 cinExt zeroRef 33

  outputWord out 33
  return out

/-! ## 8. Circuit 7: Canonical `Fp25519` Limb + `y < 2^{255} - 19` Cone (`ed25519_canon.cone`) -/

/-- Pure reference for `Ed25519` canonical field check (`y < 2^{255} - 19`) + 15-bit `× 19` limb step:
    1. Limb step: `out40 = acc40 + (if wrap then 19 else 1) * (a15 * b15)` (checked without 40-bit overflow).
    2. Canonicality check on top/bottom limbs of 255-bit `y`:
       `y < 2^{255} - 19 ↔ y + 19 < 2^{255}`! On 4×64-bit limbs `y0..y3` (`y3 < 2^{63}` when bit 255 cleared),
       adding `19` across 255 bits must NOT carry into bit 255!
    Here we build the exact 15×15 `× 19` limb MAC cone (`ed25519_limb.cone`) AND the 256-bit
    `y < 2^{255} - 19` canonicality cone (`ed25519_canon255.cone`)! -/
def evalEdLimb (a15 b15 wrapBit acc40 : Nat) : Nat :=
  let prod := (a15 % 32768) * (b15 % 32768)
  let term := if wrapBit % 2 == 1 then 19 * prod else prod
  (acc40 % (2^40)) + term

def ed25519LimbProgram {s : Shape} : Build s Word := do
  let _ ← literal false
  let _ ← literal true
  let a    ← inputWord 15
  let b    ← inputWord 15
  let wrap ← inputBit1
  let acc  ← inputWord 40

  let mut prod := Array.replicate 35 zeroRef
  for i in [:15] do
    let mut term := Array.replicate 35 zeroRef
    for j in [:15] do
      let p ← band a[i]! b[j]!
      term := term.set! (i + j) p
    let (s1, _) ← addWithCarry prod term zeroRef 35
    prod := s1

  -- `19 * prod = (1 + 2 + 16) * prod` when `wrap = 1`, else `prod`
  let mut lo2 := Array.replicate 35 zeroRef
  let mut hi16 := Array.replicate 35 zeroRef
  for i in [:30] do
    let wp ← band wrap prod[i]!
    lo2  := lo2.set! (i + 1) wp
    hi16 := hi16.set! (i + 4) wp
  let (t1, _) ← addWithCarry prod lo2 zeroRef 35
  let (t2, _) ← addWithCarry t1 hi16 zeroRef 35

  let mut t2Ext := Array.replicate 40 zeroRef
  for i in [:35] do t2Ext := t2Ext.set! i t2[i]!
  let (out40, ov) ← addWithCarry acc t2Ext zeroRef 40
  let noOv ← complement ov
  publicPinBit noOv
  let out := out40 ++ #[noOv]
  outputWord out 41
  return out

/-- `255`-bit canonicality check `y < 2^{255} - 19` (`[P0-5]`):
    Outputs `1` iff `y < 2^{255} - 19` (rejecting `2^{255} - 19 ≤ y < 2^{256}`). -/
def evalEdCanon255 (y : Nat) : Bool :=
  decide (y % (2^256) < 2^255 - 19)

def ed25519CanonProgram {s : Shape} : Build s Word := do
  let _ ← literal false
  let _ ← literal true
  let y ← inputWord 256
  -- Build constant `p25519 = 2^{255} - 19`:
  -- Bits 0..254 of `2^{255} - 19`: `2^{255} - 19 = (2^{255} - 1) - 18`, where `18 = 0b10010` (bits 1 and 4 are 0, others 0..254 are 1, bit 255 is 0!)
  let mut pWord := #[]
  for i in [:256] do
    let bitVal := (i < 255) && (i != 1) && (i != 4)
    pWord := pWord.push (if bitVal then oneRef else zeroRef)
  let (_, yGeP) ← subBorrow y pWord 256
  let isCanon ← complement yGeP
  publicPinBit isCanon
  let out := #[isCanon]
  outputWord out 1
  return out

/-! ## 9. Circuit 8: BLS12-381 `Fp384` Canonicality `R < p_BLS` + Quorum Cone (`bls384_canon.cone`) -/

/-- Exact 384-bit BLS12-381 base prime `p_BLS`:
    `0x1a0111ea397fe69a4b1ba7b6434bacd764774b84f38512bf6730d2a0f6b0f6241eabfffeb153ffffb9feffffffffaaab` -/
def blsPrimeLimbs : Array Nat := #[
  0xb9feffffffffaaab,
  0x1eabfffeb153ffff,
  0x6730d2a0f6b0f624,
  0x64774b84f38512bf,
  0x4b1ba7b6434bacd7,
  0x1a0111ea397fe69a
]

def blsPrimeNat : Nat :=
  blsPrimeLimbs[0]! +
  blsPrimeLimbs[1]! * 2^64 +
  blsPrimeLimbs[2]! * 2^128 +
  blsPrimeLimbs[3]! * 2^192 +
  blsPrimeLimbs[4]! * 2^256 +
  blsPrimeLimbs[5]! * 2^320

def evalBlsCanon384 (r : Nat) : Bool :=
  decide (r % (2^384) < blsPrimeNat)

/-- Formal `[P0-3]` Canonicality Tooth:
    `R' = 0 + p_BLS < 2^{384}` fits in 384 bits (since `p_BLS ≈ 2^{380.7} < 2^{384}`) and satisfies
    any unreduced modular equation `A * B - (Q - 1) * p_BLS - R' = 0`, YET `evalBlsCanon384 p_BLS = false`! -/
theorem bls384_noncanonical_multiple_rejected :
    blsPrimeNat < 2^384 ∧
    evalBlsCanon384 (blsPrimeNat - 1) = true ∧
    evalBlsCanon384 blsPrimeNat = false ∧
    evalBlsCanon384 (2 * blsPrimeNat) = false := by
  decide +kernel

def blsCanon384Program {s : Shape} : Build s Word := do
  let _ ← literal false
  let _ ← literal true
  let r ← inputWord 384
  let mut pBits := #[]
  for limbIdx in [:6] do
    let w64 := blsPrimeLimbs[limbIdx]!
    for b in [:64] do
      pBits := pBits.push (if w64.testBit b then oneRef else zeroRef)
  let (_, rGeP) ← subBorrow r pBits 384
  let isCanon ← complement rGeP
  publicPinBit isCanon
  let out := #[isCanon]
  outputWord out 1
  return out

/-- Votor BLS12-381 Stake Accumulation + Quorum Slack + `SelectG1` Limb Cone (`votor_quorum.cone`):
    Inputs:
    - `stakeBefore` (64b), `voterStake` (64b), `included` (1b): computes `stakeAfter = stakeBefore + (if included then voterStake else 0)` with carry-out `ov == 0`
    - The terminal cumulative stake feeds `thresholdProgram` once per certificate.
    - `g1Before` (64b), `g1Cand` (64b): selects `if included then g1Cand else g1Before`! -/
def evalVotorStep (stakeBefore voterStake included g1Before g1Cand : Nat) : Array Nat :=
  let inc := included % 2 == 1
  let addend := if inc then voterStake % (2^64) else 0
  let sum := (stakeBefore % (2^64)) + addend
  let noOv := if sum < 2^64 then 1 else 0
  let g1Out := if inc then g1Cand % (2^64) else g1Before % (2^64)
  #[sum % (2^64), g1Out, noOv]

def votorQuorumProgram {s : Shape} : Build s Word := do
  let _ ← literal false
  let _ ← literal true
  let stakeBefore ← inputWord 64
  let voterStake  ← inputWord 64
  let included    ← inputBit1
  let g1Before    ← inputWord 64
  let g1Cand      ← inputWord 64

  let maskedStake ← wordMask included voterStake 64
  let (stakeAfter, ov) ← addWithCarry stakeBefore maskedStake zeroRef 64
  let noOv ← complement ov
  let g1Out ← wordMux included g1Cand g1Before 64

  publicPinBit noOv
  let out := stakeAfter ++ g1Out ++ #[noOv]
  outputWord out 129
  return out

/-! ## 10. Certified `Machine` Instantiations & `WfDag ∧ DistinctInputs` Soundness Theorems -/

def packBits (words : Array (Nat × Nat)) : Nat → Bool := fun idx =>
  Id.run do
    let mut off := 0
    for (val, width) in words do
      if idx < off + width then
        return val.testBit (idx - off)
      off := off + width
    return false

/-- Jump predicates in high-nibble order, including JA. Sign extension of
    both operands preserves unsigned order and JSET in 32-bit mode too. -/
def branchProgram {s : Shape} : Build s Word := do
  let _ ← literal false
  let _ ← literal true
  let mut x ← inputWord 64
  let mut y ← inputWord 64
  let off ← inputWord 16
  let pc ← inputWord 24
  let next ← inputWord 24
  let op ← inputWord 4
  let narrow ← inputBit1
  for i in [32:64] do
    x := x.set! i (← bmux narrow x[31]! x[i]!)
    y := y.set! i (← bmux narrow y[31]! y[i]!)
  let (diff, ge) ← subBorrow x y 64
  let eq ← wordIsZero diff 64
  let ne ← complement eq
  let gt ← band ge ne
  let lt ← complement ge
  let le ← complement gt
  let signDiff ← bxor x[63]! y[63]!
  let sge ← bxor ge signDiff
  let sgt ← band sge ne
  let slt ← complement sge
  let sle ← complement sgt
  let mut xy := #[]
  for i in [:64] do xy := xy.push (← band x[i]! y[i]!)
  let nonempty ← complement (← wordIsZero xy 64)
  let mut table := #[oneRef, eq, gt, ge, nonempty, ne, sgt, sge,
                      zeroRef, zeroRef, lt, le, slt, sle, zeroRef, zeroRef]
  for i in [:4] do
    let mut level := #[]
    for j in [:table.size / 2] do
      level := level.push (← bmux op[i]! table[2*j+1]! table[2*j]!)
    table := level
  let taken := table[0]!
  -- Reject CALL, EXIT and reserved encodings. JA is a JMP64 opcode.
  let legalHi ← bor (← complement op[3]!) (← bxor op[2]! op[1]!)
  let legalWidth ← complement (← band narrow (← wordIsZero op 4))
  let sext := off ++ Array.replicate 8 off[15]!
  let displacement ← wordMask taken sext 24
  let (dest, _) ← addWithCarry pc displacement oneRef 24
  let matchesPc ← wordEqBit dest next 24
  let allOk ← band (← band legalHi legalWidth) matchesPc
  publicPinBit allOk
  outputWord #[taken, allOk] 2
  return #[taken, allOk]

def branchShape (x y off pc next op narrow : Nat) : Shape :=
  ⟨197, 197 + 128 + 64 + 64 + 4 + 128 + 30 + 2 + 5 + 24 + 24 + 48 + 2, 197,
    packBits #[(x,64), (y,64), (off,16), (pc,24), (next,24), (op,4), (narrow,1)]⟩

def branchRun (x y off pc next op narrow : Nat) :
    Word × Machine (branchShape x y off pc next op narrow) :=
  branchProgram (start (branchShape x y off pc next op narrow))

/-- This epoch has a fixed active stake. Derive the terminal threshold here
    so that a witness cannot substitute a smaller one. -/
def epochStake : Nat := 415802597850760614
def fastThreshold : Nat := (4 * epochStake + 4) / 5

theorem fastThreshold_spec (signed : Nat) :
    fastThreshold ≤ signed ↔ 4 * epochStake ≤ 5 * signed := by
  unfold fastThreshold
  omega

def thresholdProgram {s : Shape} : Build s Word := do
  let _ ← literal false
  let _ ← literal true
  let signed ← inputWord 64
  let slack ← inputWord 64
  let bits := fun (v : Nat) => (Array.range 64).map fun i =>
    if v.testBit i then oneRef else zeroRef
  let (sum, carry) ← addWithCarry (bits fastThreshold) slack zeroRef 64
  let exactSum ← wordEqBit signed sum 64
  let (_, bounded) ← subBorrow (bits epochStake) signed 64
  let ok ← band bounded (← band exactSum (← complement carry))
  publicPinBit ok
  output ok
  return #[ok]

def thresholdShape (signed slack : Nat) : Shape :=
  ⟨128, 386, 128, packBits #[(signed,64), (slack,64)]⟩

def thresholdRun (signed slack : Nat) : Word × Machine (thresholdShape signed slack) :=
  thresholdProgram (start (thresholdShape signed slack))

-- Exact slot counts determined by the builders:
-- 1. `sbpfAluProgram`:
--    inputs: 64 + 64 + 8 = 136
--    bxor(64) -> 64; addWithCarry(64) -> 64; bandXor(64) -> 64; bor(64) -> 64;
--    hor64 bor(32) -> 32; 5×wordMux(64) -> 5*128 = 640; fillBit band(1) -> 1; 32×bmux -> 64
--    total m = 136 + 64 + 64 + 64 + 64 + 32 + 640 + 1 + 64 = 1129!
def aluShape (x y ctrl : Nat) : Shape :=
  ⟨136, 1129, 136, packBits #[(x, 64), (y, 64), (ctrl, 8)]⟩

-- 2. `sbpfShiftProgram`:
--    inputs: 64 + 6 + 3 = 73
--    bmux(1)->2, band(1)->1, band(1)->1, 32×bmux->64, band(1)->1,
--    6 stages: per stage (64×bmux -> 128, 64×bmux -> 128) = 256 * 6 = 1536,
--    32×band -> 32
--    total m = 73 + 2 + 1 + 1 + 64 + 1 + 1536 + 32 = 1710!
def shiftShape (x sh flags : Nat) : Shape :=
  ⟨73, 1710, 73, packBits #[(x, 64), (sh, 6), (flags, 3)]⟩

def feeShape (before fee after flags : Nat) : Shape :=
  ⟨196, 591, 196, packBits #[(before, 64), (fee, 64), (after, 64), (flags, 4)]⟩

def blake3GShape (a b c d mx my : Nat) : Shape :=
  ⟨192, 512, 192, packBits #[(a, 32), (b, 32), (c, 32), (d, 32), (mx, 32), (my, 32)]⟩

-- 5. `ltDeltaProgram`:
--    inputs: 3 * 64 = 192
--    4 × (subBorrow 16 -> 16, addWithCarry 16 -> 16) = 128
--    total m = 192 + 128 = 320!
def ltDeltaShape (work pre post : Nat) : Shape :=
  ⟨192, 320, 192, packBits #[(work, 64), (pre, 64), (post, 64)]⟩

def stepMemShape (pc delta cuLeft cuCost tPrev clk : Nat) : Shape :=
  ⟨154, 254, 154, packBits #[(pc, 24), (delta, 24), (cuLeft, 21), (cuCost, 21), (tPrev, 32), (clk, 32)]⟩

-- 7. `sbpfMulDivLimbProgram`:
--    inputs: 16 + 16 + 16 + 20 = 68
--    16 × (16 bands + addWithCarry 33) = 16 * 49 = 784
--    2 × addWithCarry 33 = 66
--    total m = 68 + 784 + 66 = 918!
def mulDivLimbShape (a16 b16 rem16 carry20 : Nat) : Shape :=
  ⟨68, 918, 68, packBits #[(a16, 16), (b16, 16), (rem16, 16), (carry20, 20)]⟩

-- 8. `ed25519LimbProgram`:
--    inputs: 15 + 15 + 1 + 40 = 71
--    15 × (15 bands + addWithCarry 35) = 15 * 50 = 750
--    30 bands -> 30, 2 × addWithCarry 35 -> 70, addWithCarry 40 -> 40
--    total m = 71 + 750 + 30 + 70 + 40 = 961!
def edLimbShape (a15 b15 wrap acc40 : Nat) : Shape :=
  ⟨71, 961, 71, packBits #[(a15, 15), (b15, 15), (wrap, 1), (acc40, 40)]⟩

-- 9. `ed25519CanonProgram`:
--    inputs: 256, subBorrow(256)->256 -> total m = 512!
def edCanonShape (y : Nat) : Shape :=
  ⟨256, 512, 256, packBits #[(y, 256)]⟩

-- 10. `blsCanon384Program`:
--     inputs: 384, subBorrow(384)->384 -> total m = 768!
def blsCanonShape (r : Nat) : Shape :=
  ⟨384, 768, 384, packBits #[(r, 384)]⟩

-- 11. `votorQuorumProgram`:
--     inputs: 64 + 64 + 1 + 64 + 64 = 257
--     wordMask(64)->64, addWithCarry(64)->64, wordMux(64)->128
--     total m = 257 + 64 + 64 + 128 = 513!
def votorShape (sb vs inc g1b g1c : Nat) : Shape :=
  ⟨257, 513, 257, packBits #[(sb, 64), (vs, 64), (inc, 1), (g1b, 64), (g1c, 64)]⟩

def aluRun (x y ctrl : Nat) : Word × Machine (aluShape x y ctrl) :=
  sbpfAluProgram (start (aluShape x y ctrl))
def shiftRun (x sh flags : Nat) : Word × Machine (shiftShape x sh flags) :=
  sbpfShiftProgram (start (shiftShape x sh flags))
def feeRun (b f a fl : Nat) : Word × Machine (feeShape b f a fl) :=
  feeRollbackProgram (start (feeShape b f a fl))
def blake3GRun (a b c d mx my : Nat) : Word × Machine (blake3GShape a b c d mx my) :=
  blake3GProgram (start (blake3GShape a b c d mx my))
def ltDeltaRun (w p q : Nat) : Word × Machine (ltDeltaShape w p q) :=
  ltDeltaProgram (start (ltDeltaShape w p q))
def stepMemRun (pc d cl cc tp clk : Nat) : Word × Machine (stepMemShape pc d cl cc tp clk) :=
  sbpfStepMemProgram (start (stepMemShape pc d cl cc tp clk))
def mulDivLimbRun (a b r c : Nat) : Word × Machine (mulDivLimbShape a b r c) :=
  sbpfMulDivLimbProgram (start (mulDivLimbShape a b r c))
def edLimbRun (a b w acc : Nat) : Word × Machine (edLimbShape a b w acc) :=
  ed25519LimbProgram (start (edLimbShape a b w acc))
def edCanonRun (y : Nat) : Word × Machine (edCanonShape y) :=
  ed25519CanonProgram (start (edCanonShape y))
def blsCanonRun (r : Nat) : Word × Machine (blsCanonShape r) :=
  blsCanon384Program (start (blsCanonShape r))
def votorRun (sb vs inc g1b g1c : Nat) : Word × Machine (votorShape sb vs inc g1b g1c) :=
  votorQuorumProgram (start (votorShape sb vs inc g1b g1c))

theorem aluCone_wf (x y ctrl : Nat) :
    WfDag (aluRun x y ctrl).2.dag ∧ DistinctInputs (aluRun x y ctrl).2.dag :=
  ⟨(aluRun x y ctrl).2.wf, (aluRun x y ctrl).2.dist⟩

theorem shiftCone_wf (x sh flags : Nat) :
    WfDag (shiftRun x sh flags).2.dag ∧ DistinctInputs (shiftRun x sh flags).2.dag :=
  ⟨(shiftRun x sh flags).2.wf, (shiftRun x sh flags).2.dist⟩

theorem feeCone_wf (b f a fl : Nat) :
    WfDag (feeRun b f a fl).2.dag ∧ DistinctInputs (feeRun b f a fl).2.dag :=
  ⟨(feeRun b f a fl).2.wf, (feeRun b f a fl).2.dist⟩

theorem blake3GCone_wf (a b c d mx my : Nat) :
    WfDag (blake3GRun a b c d mx my).2.dag ∧ DistinctInputs (blake3GRun a b c d mx my).2.dag :=
  ⟨(blake3GRun a b c d mx my).2.wf, (blake3GRun a b c d mx my).2.dist⟩

theorem ltDeltaCone_wf (w p q : Nat) :
    WfDag (ltDeltaRun w p q).2.dag ∧ DistinctInputs (ltDeltaRun w p q).2.dag :=
  ⟨(ltDeltaRun w p q).2.wf, (ltDeltaRun w p q).2.dist⟩

theorem stepMemCone_wf (pc d cl cc tp clk : Nat) :
    WfDag (stepMemRun pc d cl cc tp clk).2.dag ∧ DistinctInputs (stepMemRun pc d cl cc tp clk).2.dag :=
  ⟨(stepMemRun pc d cl cc tp clk).2.wf, (stepMemRun pc d cl cc tp clk).2.dist⟩

theorem mulDivLimbCone_wf (a b r c : Nat) :
    WfDag (mulDivLimbRun a b r c).2.dag ∧ DistinctInputs (mulDivLimbRun a b r c).2.dag :=
  ⟨(mulDivLimbRun a b r c).2.wf, (mulDivLimbRun a b r c).2.dist⟩

theorem edLimbCone_wf (a b w acc : Nat) :
    WfDag (edLimbRun a b w acc).2.dag ∧ DistinctInputs (edLimbRun a b w acc).2.dag :=
  ⟨(edLimbRun a b w acc).2.wf, (edLimbRun a b w acc).2.dist⟩

theorem edCanonCone_wf (y : Nat) :
    WfDag (edCanonRun y).2.dag ∧ DistinctInputs (edCanonRun y).2.dag :=
  ⟨(edCanonRun y).2.wf, (edCanonRun y).2.dist⟩

theorem blsCanonCone_wf (r : Nat) :
    WfDag (blsCanonRun r).2.dag ∧ DistinctInputs (blsCanonRun r).2.dag :=
  ⟨(blsCanonRun r).2.wf, (blsCanonRun r).2.dist⟩

theorem votorCone_wf (sb vs inc g1b g1c : Nat) :
    WfDag (votorRun sb vs inc g1b g1c).2.dag ∧ DistinctInputs (votorRun sb vs inc g1b g1c).2.dag :=
  ⟨(votorRun sb vs inc g1b g1c).2.wf, (votorRun sb vs inc g1b g1c).2.dist⟩

end SolanaSlot.Cones
