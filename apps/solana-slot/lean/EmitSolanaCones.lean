import SolanaSlot
import Spliff.Circuits

open Spliff.Circuits PositiveConeGram.TopLevel SolanaSlot.Cones SolanaSlot.RomAndFrameCones

namespace EmitSolana

def require (ok : Bool) (what : String) : IO Unit :=
  unless ok do throw (IO.userError what)

def expectedBitsFromWords (words : Array Nat) (width : Nat) : Array Bool :=
  Id.run do
    let mut out := #[]
    for w in words do
      for j in [:width] do
        out := out.push (w.testBit j)
    return out

/-- Verify every affine cone row, input tie, topological solvability, and KAT output bit
    on the certified `ConeDag` witness before emitting `.cone` bytes! -/
def checkBits {s : Shape} (name : String) (run : Word × Machine s) (expected : Array Bool) : IO Unit := do
  let a := run.2
  let d := a.code
  require (a.m == s.slots && d.rows.size ≥ a.m && d.rows.size - a.m ≤ s.ties && s.ties ≤ s.slots && d.outputs.size == expected.size &&
    run.1.size == expected.size)
    s!"{name}: dimensions m={a.m} slots={s.slots} rows={d.rows.size} out={d.outputs.size} exp={expected.size}"
  for j in [:d.rows.size - a.m] do
    require (d.rows[j]! == s.wire j) s!"{name}: omitted row is not an input tie"
  let mut mem : Array Int := #[0, 1]
  for i in [:s.inputs] do mem := mem.push (boolToInt (s.sample i))
  for b in a.trace.bits do mem := mem.push (boolToInt b)
  for j in [:s.ties] do
    require (mem[s.wire j]! == mem[2 + j]!) s!"{name}: input tie {j}"
  for op in d.ops do
    require (!op.isEmpty && op.length ≤ 9) s!"{name}: wrong arity"
    let mut v := 0
    for (i, k) in op do
      require (0 < i && i < mem.size && k.toInt8.toInt == k) s!"{name}: invalid affine term"
      v := v + k * mem[i]!
    require (v == 0 || v == 1) s!"{name}: non-Boolean intermediate {v} at {mem.size}"
    mem := mem.push v
  for r in d.rows do
    require (r < mem.size && (mem[r]! == 0 || mem[r]! == 1)) s!"{name}: invalid row {r}"
  for j in [:expected.size] do
    let bit := expected[j]!
    let cellV := (a.read run.1[j]!).v
    let id := d.outputs[j]!
    require (cellV == bit && id < mem.size && mem[id]! == boolToInt bit)
      s!"{name}: output bit {j} mismatch (got {cellV}, expected {bit})"

/-- Require the actual pin rows to reject an invalid sample, independently
    of any choice of output bits. -/
def checkRejected {s : Shape} (name : String) (run : Word × Machine s) : IO Unit := do
  let a := run.2
  let d := packedCone name a
  let mut mem : Array Int := #[0, 1]
  for i in [:s.inputs] do mem := mem.push (boolToInt (s.sample i))
  for b in a.trace.bits do mem := mem.push (boolToInt b)
  for op in d.ops do
    let mut val := 0
    for (i, k) in op do val := val + k * mem[i]!
    mem := mem.push val
  require (d.rows.any fun r => mem[r]! < 0 || mem[r]! > 1) s!"{name}: invalid input accepted"

def emitCone {s1 s2 : Shape} (dir : System.FilePath) (name : String)
    (run1 : Word × Machine s1) (exp1 : Array Bool)
    (run2 : Word × Machine s2) (exp2 : Array Bool) : IO (String × Nat × Nat × Nat × Nat) := do
  checkBits (name ++ "#1") run1 exp1
  checkBits (name ++ "#2") run2 exp2
  let desc := packedCone name run1.2
  let bytes1 := encodeCone desc
  let bytes2 := encodeCone (packedCone name run2.2)
  require (decodeCone bytes1 == some desc) s!"{name}: CONE1 round trip"
  require (bytes1 == bytes2) s!"{name}: descriptor depends on witness sample!"
  IO.FS.writeBinFile (dir / (name ++ ".cone")) bytes1
  IO.println s!"[EMIT] {name}.cone: KAT#1 & KAT#2 OK, inputs={s1.inputs}, ties={s1.ties}, m={run1.2.m} bits, outputs={run1.2.code.outputs.size}, ops={run1.2.code.ops.size}, {bytes1.size} bytes"
  return (name, s1.inputs, s1.ties, run1.2.m, bytes1.size)

end EmitSolana

def main (args : List String) : IO Unit := do
  let dir : System.FilePath ← match args with
    | [] => pure "../cones"
    | ["--out-dir", d] => pure d
    | _ => throw (IO.userError "usage: emit-solana-cones [--out-dir PATH]")
  IO.FS.createDirAll dir

  let mut manifestLines : Array String := #["name\tinputs\tties\twitness_bits\tcone_bytes"]
  let addEntry := fun (e : String × Nat × Nat × Nat × Nat) =>
    s!"{e.1}\t{e.2.1}\t{e.2.2.1}\t{e.2.2.2.1}\t{e.2.2.2.2}"

  -- 1. SHA-256 (PoH chain, tx-signature Merkle, BankHash, Alpenglow Shred Merkle opening)
  let e1 ← EmitSolana.emitCone dir "sha256"
    (shaRun "abc") (EmitSolana.expectedBitsFromWords (evalSha256Pure "abc") 32)
    (shaRun "")    (EmitSolana.expectedBitsFromWords (evalSha256Pure "") 32)
  manifestLines := manifestLines.push (addEntry e1)

  -- 2. sBPF v0 + v3 ALU64 / ALU32 / HOR64 / MOV32
  let x1 := 0x123456789abcdef0
  let y1 := 0xfedcba9876543210
  let c1 := 0b11000001 -- 32-bit v3 sign-extended SUB
  let x2 := 0x00000000cafebabe
  let y2 := 0x00000000deadbeef
  let c2 := 0b00100000 -- sBPF v3 HOR64
  let e2 ← EmitSolana.emitCone dir "sbpf_alu64"
    (aluRun x1 y1 c1) (EmitSolana.expectedBitsFromWords #[evalSbpfAlu64 x1 y1 c1] 64)
    (aluRun x2 y2 c2) (EmitSolana.expectedBitsFromWords #[evalSbpfAlu64 x2 y2 c2] 64)
  manifestLines := manifestLines.push (addEntry e2)

  -- 3. sBPF 6-Stage Barrel Shifter (64/32-bit LSH/RSH/ARSH)
  let e3 ← EmitSolana.emitCone dir "sbpf_shift64"
    (shiftRun 0xfedcba9887654321 19 0b010) (EmitSolana.expectedBitsFromWords #[evalSbpfShift64 0xfedcba9887654321 19 0b010] 64)
    (shiftRun 0x0000000081234567 13 0b110) (EmitSolana.expectedBitsFromWords #[evalSbpfShift64 0x0000000081234567 13 0b110] 64)
  manifestLines := manifestLines.push (addEntry e3)

  -- 4. Overflow-Safe Fee, Rollback, & Privilege Conservation ([P0-4] verified on honest + wraparound-exploit inputs!)
  let e4 ← EmitSolana.emitCone dir "fee_rollback"
    (feeRun 100000 5000 95000 0b0011) (EmitSolana.expectedBitsFromWords #[evalFeeRollback 100000 5000 95000 0b0011] 4)
    (feeRun 10000 5000 5000 0b0110) (EmitSolana.expectedBitsFromWords #[15] 4)
  EmitSolana.checkRejected "fee success" (feeRun 10000 5000 (2^64 - 1) 0b0110)
  EmitSolana.checkRejected "fee failure" (feeRun 0 5000 (2^64 - 5000) 0b0011)
  manifestLines := manifestLines.push (addEntry e4)

  -- 5. BLAKE3 Quarter-Round G (Account LtHash XOF)
  let e5 ← EmitSolana.emitCone dir "blake3_g"
    (blake3GRun 0x6a09e667 0xbb67ae85 0x3c6ef372 0xa54ff53a 0x11223344 0x55667788)
    (EmitSolana.expectedBitsFromWords (evalBlake3G 0x6a09e667 0xbb67ae85 0x3c6ef372 0xa54ff53a 0x11223344 0x55667788) 32)
    (blake3GRun 0xdeadbeef 0xcafebabe 0x01234567 0x89abcdef 0x99aabbcc 0xddeeff00)
    (EmitSolana.expectedBitsFromWords (evalBlake3G 0xdeadbeef 0xcafebabe 0x01234567 0x89abcdef 0x99aabbcc 0xddeeff00) 32)
  manifestLines := manifestLines.push (addEntry e5)

  -- 6. Account LtHash 4-Lane u16 Delta (`work - pre + post = next mod 2^16`)
  let e6 ← EmitSolana.emitCone dir "lt_delta"
    (ltDeltaRun 0x123456789abcdef0 0x0111022203330444 0x1000200030004000)
    (EmitSolana.expectedBitsFromWords #[evalLtDelta4 0x123456789abcdef0 0x0111022203330444 0x1000200030004000] 64)
    (ltDeltaRun 0x0001000200030004 0xffff000500060007 0x0010002000300040)
    (EmitSolana.expectedBitsFromWords #[evalLtDelta4 0x0001000200030004 0xffff000500060007 0x0010002000300040] 64)
  manifestLines := manifestLines.push (addEntry e6)

  -- 7. sBPF Step / PC / CU / Timestamp Monotonicity (`t_prev < clk`)
  let e7 ← EmitSolana.emitCone dir "sbpf_step_mem"
    (stepMemRun 1024 1 199999 1 41 42) (evalSbpfStepMem 1024 1 199999 1 41 42)
    (stepMemRun 2048 15 50000 100 49 50) (evalSbpfStepMem 2048 15 50000 100 49 50)
  EmitSolana.checkRejected "time" (stepMemRun 2048 15 50000 100 99 50)
  EmitSolana.checkRejected "meter" (stepMemRun 2048 15 50000 0 49 50)
  manifestLines := manifestLines.push (addEntry e7)

  -- 8. In-Cone Radix-16 sBPF MulDiv64 Limb Step
  let e8 ← EmitSolana.emitCone dir "sbpf_muldiv_limb"
    (mulDivLimbRun 65535 65535 65535 1048575)
    (EmitSolana.expectedBitsFromWords #[evalMulDivLimb 65535 65535 65535 1048575] 33)
    (mulDivLimbRun 12345 54321 777 88888)
    (EmitSolana.expectedBitsFromWords #[evalMulDivLimb 12345 54321 777 88888] 33)
  manifestLines := manifestLines.push (addEntry e8)

  -- 9. Ed25519 Fp25519 15-bit ×19 Limb MAC + Canonical `y < 2^255 - 19`
  let e9 ← EmitSolana.emitCone dir "ed25519_limb"
    (edLimbRun 32767 32767 1 123456789)
    (EmitSolana.expectedBitsFromWords #[evalEdLimb 32767 32767 1 123456789] 40 ++ #[true])
    (edLimbRun 11111 22222 0 987654321)
    (EmitSolana.expectedBitsFromWords #[evalEdLimb 11111 22222 0 987654321] 40 ++ #[true])
  manifestLines := manifestLines.push (addEntry e9)

  let e10 ← EmitSolana.emitCone dir "ed25519_canon255"
    (edCanonRun (2^255 - 20)) #[true]
    (edCanonRun 0) #[true]
  EmitSolana.checkRejected "ed canonicality" (edCanonRun (2^255 - 19))
  EmitSolana.checkRejected "ed overflow" (edLimbRun 1 1 0 (2^40 - 1))
  manifestLines := manifestLines.push (addEntry e10)

  -- 10. BLS12-381 Canonicality `R < p_BLS` ([P0-3]) + Votor Stake/Quorum/SelectG1
  let e11 ← EmitSolana.emitCone dir "bls384_canon"
    (blsCanonRun (blsPrimeNat - 1)) #[true]
    (blsCanonRun 0) #[true]
  EmitSolana.checkRejected "bls canonicality" (blsCanonRun blsPrimeNat)
  manifestLines := manifestLines.push (addEntry e11)

  let vs1 := evalVotorStep 1000000000 250000000 1 0x1111111122222222 0x99999999aaaaaaaa
  let vs2 := evalVotorStep 1000000000 250000000 0 0x1111111122222222 0x99999999aaaaaaaa
  let e12 ← EmitSolana.emitCone dir "votor_quorum"
    (votorRun 1000000000 250000000 1 0x1111111122222222 0x99999999aaaaaaaa)
    (EmitSolana.expectedBitsFromWords #[vs1[0]!, vs1[1]!] 64 ++ #[vs1[2]! == 1])
    (votorRun 1000000000 250000000 0 0x1111111122222222 0x99999999aaaaaaaa)
    (EmitSolana.expectedBitsFromWords #[vs2[0]!, vs2[1]!] 64 ++ #[vs2[2]! == 1])
  manifestLines := manifestLines.push (addEntry e12)

  -- 13. sBPF v0 + v3 64-bit ROM Instruction Word Decoder
  let iw1 := 0xdeadbeeffff012f7 -- sBPF v3 HOR64 with negative off16 & negative imm32
  let iw2 := 0x0000001000082185 -- CALL_IMM
  let e13 ← EmitSolana.emitCone dir "sbpf_rom_decode"
    (romDecodeRun iw1) (evalSbpfRomDecode iw1)
    (romDecodeRun iw2) (evalSbpfRomDecode iw2)
  manifestLines := manifestLines.push (addEntry e13)

  -- 14. Guest Memory Address + Read-Only Enforcement + CPI Privilege Non-Escalation
  let e14 ← EmitSolana.emitCone dir "sbpf_mem_priv"
    (memPrivRun 0x400000010 0xfff8 0b111111) (evalSbpfMemPriv 0x400000010 0xfff8 0b111111)
    (memPrivRun 0x400000000 0 0) (evalSbpfMemPriv 0x400000000 0 0)
  EmitSolana.checkRejected "privilege" (memPrivRun 0x400000000 0 0b001000)
  manifestLines := manifestLines.push (addEntry e14)

  -- 15. Dynamic Alpenglow 20-Byte Shred Merkle Sibling Swap
  let c160 := 0x11223344556677889900aabbccddeeff00112233
  let s160 := 0xffeeddccbbaa00998877665544332211ffeeddcc
  let e15 ← EmitSolana.emitCone dir "shred_merkle_step"
    (shredMerkleRun c160 s160 0) (evalShredMerkleStep c160 s160 0)
    (shredMerkleRun c160 s160 1) (evalShredMerkleStep c160 s160 1)
  manifestLines := manifestLines.push (addEntry e15)

  let branch ← EmitSolana.emitCone dir "sbpf_branch"
    (branchRun 0xffffffff 1 65532 9 6 12 1) #[true, true]
    (branchRun 0xffffffff 1 65532 9 10 12 0) #[false, true]
  EmitSolana.checkRejected "branch" (branchRun 1 2 5 9 15 1 0)
  EmitSolana.checkRejected "reserved jump" (branchRun 1 2 5 9 10 14 0)
  manifestLines := manifestLines.push (addEntry branch)
  let terminal ← EmitSolana.emitCone dir "votor_threshold"
    (thresholdRun fastThreshold 0) #[true]
    (thresholdRun epochStake (epochStake - fastThreshold)) #[true]
  EmitSolana.checkRejected "low quorum" (thresholdRun (fastThreshold - 1) (2^64 - 1))
  EmitSolana.checkRejected "bad slack" (thresholdRun fastThreshold 1)
  EmitSolana.checkRejected "overflow" (votorRun (2^64 - 1) 1 1 0 1)
  manifestLines := manifestLines.push (addEntry terminal)
  IO.FS.writeFile (dir / "cones_manifest.tsv") ("\n".intercalate manifestLines.toList ++ "\n")
  IO.println s!"All {manifestLines.size - 1} CONE1 descriptors emitted to {dir}"
