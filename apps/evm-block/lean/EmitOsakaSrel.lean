import ZkEvm
import Spliff.Srel.Codec

/-! Emit the nineteen templates directly from the Osaka builder. The
    execution frontend specializes the template set for the recorded block.
    There are no intermediate descriptor files. -/
open ZkEvm Spliff.Srel
set_option autoImplicit false

namespace OsakaSrel

private def require (ok : Bool) (msg : String) : IO Unit :=
  unless ok do throw (IO.userError msg)

private def sources : GateStep → List Nat
  | .inputHint _ => []
  | .andGate a b => [a,b]
  | .fullAdder a b c => [a,b,c]
  | .skip7 a b c d e f g => [a,b,c,d,e,f,g]

/-- Cone rows, gate inputs and port wires denote bits. Other affine
    temporaries (e.g. partial sums) need not be bits over the integers. -/
private def exported (d : Cone1Desc) (m : ZMetaDesc) : IO (Array Bool) := do
  let mut mark := Array.replicate d.totalWires false
  let mut uses := d.rows ++ d.outputs
  for gate in m.gates do
    for i in sources gate do uses := uses.push i
  for p in m.busPorts do uses := uses ++ p.multWires ++ p.bitWires
  for p in m.polyPorts do
    uses := (uses.push p.enableWire) ++ p.aWires ++ p.bWires ++ p.qWires ++ p.rWires ++ p.carryWires
  for i in uses do
    require (i < mark.size) s!"{d.key}: invalid port or gate reference {i}"
    mark := mark.set! i true
  return mark

/-- Eliminate only internal affine nodes. Combine like terms before i8
    encoding so even the wide ALU rows fit the u16 term count. -/
private def equations (d : Cone1Desc) (mark : Array Bool) : IO (Array SparseRow) := do
  let mut rows := #[]
  let mut expansions : Array (List (Nat × Int)) := #[]
  for expr in d.ops, i in [:d.ops.size] do
    let mut terms : Std.TreeMap Nat Int := ∅
    for (w,k) in expr do
      if w < d.base || mark[w]! then
        terms := terms.insert w (terms.getD w 0 + k)
      else
        for (u,c) in expansions[w-d.base]! do
          terms := terms.insert u (terms.getD u 0 + k*c)
    let coalesced := terms.toList.filter fun x => x.2 != 0
    let dst := d.base+i
    if mark[dst]! then
      let mut eq : Array (Wire × Int8) := #[(dst,-1)]
      for (w,k) in coalesced do
        require (-128 ≤ k && k ≤ 127) s!"{d.key}: coefficient overflow at {dst}"
        eq := eq.push (w,k.toInt8)
      rows := rows.push (SparseRow.mk eq .linear)
      expansions := expansions.push []
    else
      expansions := expansions.push coalesced
  return rows

/-- Compute the parity of each affine intermediate. Only the final bit
    of an exported expression is used outside this schedule. The integer
    equation above checks the entire value, not merely its low bit. -/
private def advance (d : Cone1Desc) (ops : Array BitSliceOp) (start stop : Nat) :
    IO (Array BitSliceOp) := do
  let mut ops := ops
  for i in [start:stop] do
    let some expr := d.ops[i]? | throw (IO.userError s!"{d.key}: bad affine cursor")
    let odd := (expr.filter fun t => t.2 % 2 != 0).toArray
    let dst := d.base+i
    let mut a := (odd.getD 0 (0,0)).1
    for j in [1:odd.size] do
      let w := if j+1 == odd.size then dst else d.totalWires
      ops := ops.push (.xor w a odd[j]!.1)
      a := w
    if a != dst then ops := ops.push (.xor dst a 0)
  return ops

private def lower (d : Cone1Desc) (m : ZMetaDesc) : IO TableSpec := do
  require (d.wf && d.outputs.isEmpty && d.ties == d.inputs) s!"{d.key}: unexpected cone ABI"
  let mark ← exported d m
  let mut rows ← equations d mark
  let mut ops := #[]
  let mut done := 0
  let mut dst := 2+d.inputs
  for g in m.gates do
    let stop := (sources g).foldl (fun top w => max top (w+1-d.base)) done
    if done < stop then
      ops ← advance d ops done stop
      done := stop
    match g with
    | .inputHint x =>
      if dst < 2+d.inputs+d.ties then
        ops := ops.push (.xor dst (dst-d.inputs) 0)
        rows := rows.push ⟨#[(dst,1),(dst-d.inputs,-1)],.linear⟩
      else ops := ops.push (.hint dst x)
    | .andGate a b =>
      ops := ops.push (.and dst a b)
      rows := rows.push ⟨#[(dst,1)],.product a b⟩
    | .fullAdder a b c =>
      ops := ops.push (.maj3 dst a b c)
      rows := rows.push ⟨#[(a,1),(b,1),(c,1),(dst,-2)],.affineBit⟩
    | .skip7 a b c e f g h =>
      let v := #v[a,b,c,e,f,g,h]
      ops := ops.push (.skipAdd dst (dst+1) v)
      rows := rows.push ⟨(v.toArray.map (·,1)) ++ #[(dst,-2),(dst+1,-4)],.affineBit⟩
      dst := dst+1
    dst := dst+1
  require (dst == d.base) s!"{d.key}: incomplete witness"
  ops ← advance d ops done d.ops.size
  -- Keep the builder's numbering for ports. Clear every parity-only slot
  -- and the XOR accumulator, with a corresponding zero equation.
  for i in [d.base:d.totalWires+1] do
    if i == d.totalWires || !mark[i]! then
      ops := ops.push (.xor i 0 0)
      rows := rows.push ⟨#[(i,1)],.linear⟩
  return {
    name := d.key, numWires := d.totalWires+1, numHints := m.hintCount,
    publicTies := d.inputs, constraints := rows, forwardSchedule := ops}

private def opcodeColumns : Array (Array Int64) := Id.run do
  let mut cols := Array.replicate 10 #[]
  for op in [:256] do
    let s := osakaOpcodeSpec op
    let values := #[s.isValid.toNat,s.family.toNat,s.popCount,s.pushCount,s.baseGas,
      s.pushImmBytes,s.forbidsStatic.toNat,s.isJump.toNat,s.isJumpi.toNat,s.isHalting.toNat]
    for i in [:10] do cols := cols.modify i (·.push values[i]!.toInt64)
  return cols

/-- The first eight payload bits after rowActive are the opcode. A pair
    (1-b,b) is its width-one pointer chunk, in little-endian order. -/
private def opcodeReader (t : TableSpec) : TableSpec := Id.run do
  let mut t := t
  for bit in [3:11] do
    let w := t.numWires
    t := {t with
      numWires := w+2
      onehotChunks := t.onehotChunks.push ⟨w,1⟩
      constraints := #[⟨#[(w+1,1),(bit,-1)],.linear⟩] ++ t.constraints
      forwardSchedule := #[.not w bit,.xor (w+1) bit 0] ++ t.forwardSchedule}
  return t

def emit (path : System.FilePath) : IO Unit := do
  let mut starts := Array.replicate 29 false
  let mut ends := Array.replicate 29 false
  let mut widths : Array (Option Nat) := Array.replicate 29 none
  let mut tables := #[]
  let mut roms := #[]
  let mut polys := 0
  for (name,program) in allOsakaZkEvmTables do
    let (_,raw) := program {}
    let d := raw.toCone1 name
    let m := raw.toZMeta name
    let expected := if name == "block_anchor" then 768 else if name == "opcode_lut" then 50 else 0
    require (d.inputs == expected) s!"{name}: public trace inputs"
    for p in m.busPorts do
      let i := p.busTag
      require (1 ≤ i && i ≤ 28) s!"{name}: invalid channel"
      require ((widths[i]!.getD p.bitWires.size) == p.bitWires.size) s!"{name}: channel {i} width"
      widths := widths.set! i (some p.bitWires.size)
      if p.isSend then starts := starts.set! i true else ends := ends.set! i true
    polys := polys + m.polyPorts.size
    let mut t ← lower d m
    if name == "opcode_lut" then
      t := opcodeReader t
      roms := roms.push (ShoutRomSpec.mk name 8 opcodeColumns tables.size t.onehotChunks 0)
    require (checkSchedule t) s!"{name}: invalid schedule"
    require (checkForwardSatisfiesMatrix t (Array.replicate t.publicTies false)
      (Array.replicate t.numHints false)) s!"{name}: inactive row failed"
    IO.println s!"{name} {t.numWires} wires, {t.constraints.size} constraints"
    tables := tables.push t
  for i in [1:29] do require (starts[i]! && ends[i]!) s!"orphaned channel {i}"
  require (tables.size == 19 && polys == 3 && roms.size == 1) "incomplete Osaka template set"
  let s : SrelBundle := { name := "osaka_evm", tables, shoutRoms := roms }
  let some bytes := checkedEncode s | throw (IO.userError "Osaka round trip")
  IO.FS.writeBinFile path bytes
  IO.println s!"{s.name}: {tables.size} tables, {bytes.size} bytes"

end OsakaSrel

def main (args : List String) : IO Unit := do
  let [path] := args | throw (IO.userError "usage: EmitOsakaSrel.lean FILE")
  OsakaSrel.emit path
