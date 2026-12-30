-- SPDX-License-Identifier: AGPL-3.0-only
import Budget
import Audit
open Sinter.Splice Trjitt.Sbpf Trjitt.SvmSyscalls PM60 PM60.Order

def insist (ok : Bool) (msg : String) : IO Unit := do
  unless ok do throw (IO.userError msg)

def verify (b : ByteArray) : IO VerifiedProgram := do
  match verifyProgramWithConfig .v3 b with
  | .ok p => return p
  | .error e => throw (IO.userError (reprStr e))

def runVm (p : VerifiedProgram) (init : VmState) : IO VmState := do
  match runFuel p (solanaBuiltinSyscallHandler (.ofProgram p)) 200000 init with
  | .halt .ok t => return t
  | .halt e t => throw (IO.userError s!"VM halt {repr e} pc={t.pc} cu={t.cu}")
  | .cont _ => throw (IO.userError "out of fuel")

def samples : List (String × ByteArray × ByteArray × Nat) :=
  let (a,b) := fixture
  [("settle",a,b,0),("unsigned",a,b,1),("readonly",a,b,1),("owner",a,b,1),
   ("length",a.extract 0 136,b,1),("tag",put a 0 0,b,1),("inactive",put a 8 2,b,1),("truncated",a,b.extract 0 831,1),("zero",put a 32 0,b,2),("underflow",put a 16 1,b,2),
   ("overflow",put a 24 (2^64-1),b,2),("price",put a 40 P60,b,2),
   ("opening",a,put b 0 1,3),("canonical",a,put b 576 P60,4),
   ("r1",a,put b 640 13,5),("round",a,put b 704 13,5),("claim",put a 80 123,b,5)]

def programId := put (zeros 32) 0 42

def orderAccount (name : String) (a : ByteArray) : SolanaAccountInput :=
  {key := put (zeros 32) 0 12, data := a, lamports := 10000000,
   owner := if name == "owner" then put (zeros 32) 24 42 else programId,
   isSigner := name != "unsigned", isWritable := name != "readonly"}

def inputBytes (account : SolanaAccountInput) (b : ByteArray) : ByteArray :=
  (serializeSolanaInput programId #[account] b).1

def testSplice (dir : String) (slot : Bool) : IO Unit := do
  let sp := if slot then pm60Slot8MulSplice else pm60MulSplice
  let regs := if slot then slotRegs else scalarRegs
  let text := encode (sp.emitBody regs)
  IO.FS.writeBinFile (dir ++ "/" ++ sp.name ++ ".bin") text
  let mut vectors := ByteArray.empty
  for (same,binding) in [(false,regs),(true,regs),(true,shared regs)] do
    let p ← verify (encode (sp.emitBody binding ++ [.exit]))
    let os := [if same then 64 else 0,64,128,192].take sp.sliceParams.length
    let refs := (if same then inPlace else PM60.args).take sp.sliceParams.length
    insist (checkSliceCallSite arena sp.sliceParams refs && checkSpliceWeave sp refs binding []) "weave"
    for n in [0:12] do
      let x := if n == 0 then Vector.replicate 8 (P60-1) else sample (n+13)
      let y := if n == 1 then Vector.replicate 8 0 else sample (n+27)
      let heap := zeros 64 ++ bytes x ++ bytes y ++ zeros 64
      let some (_,expected) := sp.pureSpec [] heap os | throw (IO.userError "rejected input")
      let init := (binding.sliceRegs.zip os).foldl
        (fun s (i,k) => s.setReg i (VADDR_HEAP_V3 + UInt64.ofNat k)) (mkContractVmState heap 200000)
      let t ← runVm p init
      insist (t.mem.heap.data == expected && 200000-t.cu.toInt.toNat == sp.bodyCuBound+1)
        s!"{sp.name} parity {same} {n}"
      let width := if slot then 64 else 8
      let off := os.headD 0
      vectors := vectors ++ heap.extract 64 (64+width) ++ heap.extract 128 (128+width) ++
        t.mem.heap.data.extract off (off+width)
  IO.FS.writeBinFile (dir ++ "/" ++ sp.name ++ ".vectors") vectors
  IO.println s!"{sp.name}  {sp.bodyCuBound} instructions  {text.size} bytes  36 passes"

def probeStart : Text :=
  [.alu64Imm .mov 9 3, .alu64Imm .lsh 9 32] ++ ptr 1 0 ++ ptr 2 64 ++ ptr 3 128 ++ ptr 4 192
def probeEnd : Text := [.alu64Imm .mov 0 0,.exit]

def meterBodies (dir : String) : IO Unit := do
  IO.FS.writeBinFile (dir ++ "/probe.bin") (encode (probeStart ++ probeEnd))
  for c in [[],pm60MulSplice.emitBody scalarRegs,slotBody] do
    let p ← verify (encode (probeStart ++ c ++ probeEnd))
    let t ← runVm p (mkContractVmState (zeros 32768) 200000)
    insist (t.getReg 0 == 0 && 200000-t.cu.toInt.toNat == c.length+12) "body meter"

def main (argv : List String) : IO Unit := do
  let [dir] := argv | throw (IO.userError "expected an output directory")
  IO.FS.createDirAll dir
  testSplice dir false
  testSplice dir true
  meterBodies dir
  insist (checkArenaLayout heapLayout && !body.contains (.alu64Imm .mov 0 6)) "splice refused"
  insist (checkResourceBudget ⟨units, 0⟩ 200000) "budget"
  let text := encode linkedText
  let p ← verify text
  insist (p.insns.toList == linkedText.map some) "decoded instruction mismatch"
  IO.FS.writeBinFile (dir ++ "/settle.bin") text
  IO.println s!"settle  slots={p.numSlots}  entry={body.length}  instructions={dynamicInsns}  hash_cu={syscallUnits}  total={units}"
  let mut rows := "case,status,trjitt_cu\n"
  for (name,a,b,status) in samples do
    let account := orderAccount name a
    let (code,result) := settleInput programId account b
    insist (code == status) s!"{name} spec status {code}"
    let input := inputBytes account b
    let s0 := mkContractVmState (zeros 32768) 200000
    let st := {s0 with mem := {s0.mem with input := {s0.mem.input with data := input}}}
    let t ← runVm p st
    let used := 200000-t.cu.toInt.toNat
    IO.println s!"{name}  r0={t.getReg 0}  cu={used}"
    insist ((t.getReg 0).toNat == code && t.mem.input.data == inputBytes {account with data := result} b &&
      t.mem.stack.data == st.mem.stack.data && t.frames.isEmpty) s!"{name} parity"
    if code == 0 then
      let replay ← runVm p {st with mem := t.mem}
      insist (replay.getReg 0 == 1 && replay.mem.input.data == t.mem.input.data) "replay"
      insist (used == units) "success meter"
      IO.FS.writeBinFile (dir ++ "/order.bin") a
      IO.FS.writeBinFile (dir ++ "/opening.bin") b
      IO.FS.writeBinFile (dir ++ "/expected.bin") result
    rows := rows ++ s!"{name},{code},{used}\n"
  IO.FS.writeFile (dir ++ "/trjitt.csv") rows
