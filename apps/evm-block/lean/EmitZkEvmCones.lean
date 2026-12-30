import ZkEvm
import ZkEvm.Bitsliced

open ZkEvm

private def require (ok : Bool) (msg : String) : IO Unit :=
  unless ok do throw (IO.userError msg)

private def pushNat48BE (b : ByteArray) (val : Nat) : ByteArray := Id.run do
  let mut out := b
  for i in [:48] do
    let shift := 8 * (47 - i)
    out := out.push (UInt8.ofNat ((val >>> shift) % 256))
  return out

private structure Options where
  dir : Option System.FilePath := none
  kernels : Option System.FilePath := none
  binary : Bool := false
  binaryDir : Option System.FilePath := none

private def options (o : Options) : List String → IO Options
  | [] => pure o
  | "--out-dir" :: d :: xs => options {o with dir := some d} xs
  | "--emit-binary" :: xs =>
    match xs with
    | d :: rest =>
      if d.startsWith "--" then options {o with binary := true} (d :: rest)
      else options {o with binary := true, binaryDir := some d} rest
    | [] => pure {o with binary := true}
  | "--emit-bitsliced" :: d :: xs | "--emit-c-kernels" :: d :: xs =>
    options {o with kernels := some d} xs
  | _ => throw (IO.userError "usage: emit-zkevm-cones [--out-dir DIR] [--emit-binary [DIR]] [--emit-c-kernels DIR | --emit-bitsliced DIR]")
termination_by args => args.length

-- Hash both inputs to the generated code, including the nonlinear schedule.
private def hashes (cone zm : System.FilePath) : IO (String × String) := do
  let script := "import hashlib,sys\nfor p in sys.argv[1:]: print(hashlib.sha256(open(p,'rb').read()).hexdigest())"
  let s ← IO.Process.run {cmd := "python3", args := #["-c",script,cone.toString,zm.toString]}
  let [a,b] := s.trimAscii.toString.splitOn "\n" | throw (IO.userError "SHA-256 output")
  require (a.length == 64 && b.length == 64) "SHA-256 length"
  return (a,b)

def main (args : List String) : IO Unit := do
  let o ← options {} args
  let outDir := o.dir.getD (o.kernels.getD (o.binaryDir.getD "../emitted"))
  let binaryDir := o.binaryDir.getD outDir
  IO.FS.createDirAll outDir
  if o.binary then IO.FS.createDirAll binaryDir
  let mut header := Bitsliced.preamble

  let mut totalBits : Nat := 0
  let mut manifestLines : Array String := #["{", "  \"format\": \"CONE1+ZMETA1\","]
  manifestLines := manifestLines.push "  \"tables\": ["

  let mut sendCounts : Array Nat := Array.replicate 29 0
  let mut recvCounts : Array Nat := Array.replicate 29 0
  let mut chanWidths : Array (Option Nat) := Array.replicate 29 none

  let tables := allOsakaZkEvmTables
  for idx in [:tables.length] do
    let (name, prog) := tables.getD idx ("", pure ())
    let (_, rawCirc) := prog {}
    let cone := rawCirc.toCone1 name
    let metaDesc := rawCirc.toZMeta name

    -- 1. Enforce `Cone1Desc.wf` (`2 + p + n < 65536`, `1 <= op.len <= 9`, `|k| <= 127`)!
    require cone.wf
      s!"{name}: failed Cone1Desc.wf (n={cone.n}, inputs={cone.inputs}, ops={cone.ops.size})"

    -- 2. Enforce zero-trace-leak invariant: ONLY `block_anchor` (768 public bits = `cfg_digest || parent_hash || block_hash`)
    --    and `opcode_lut` (50 static Osaka VK bits = `rowActive :: op :: meta`) may have `inputs > 0`!
    if name == "block_anchor" then
      require (cone.inputs == 768 && cone.ties == 768)
        s!"block_anchor must have 768 tied public bits, got inputs={cone.inputs} ties={cone.ties}"
    else if name == "opcode_lut" then
      require (cone.inputs == 50 && cone.ties == 50)
        s!"opcode_lut must have 50 tied static VK bits, got inputs={cone.inputs} ties={cone.ties}"
    else
      require (cone.inputs == 0 && cone.ties == 0)
        s!"{name} leaked public trace inputs: inputs={cone.inputs} ties={cone.ties} (MUST BE 0!)"

    -- 3. Audit every BusPort tag & bit-width across the entire 19-table system!
    for bp in metaDesc.busPorts do
      require (1 ≤ bp.busTag && bp.busTag ≤ 28)
        s!"{name}: invalid busTag={bp.busTag}"
      let w := bp.bitWires.size
      match chanWidths[bp.busTag]! with
      | none => chanWidths := chanWidths.set! bp.busTag (some w)
      | some prevW =>
        require (prevW == w)
          s!"BusChannel {bp.busTag} bit-width mismatch in {name}: expected {prevW}, got {w}!"
      if bp.isSend then
        sendCounts := sendCounts.set! bp.busTag (sendCounts[bp.busTag]! + 1)
      else
        recvCounts := recvCounts.set! bp.busTag (recvCounts[bp.busTag]! + 1)

    -- 4. Encode `CONE1` bytes AND verify canonical `decodeCone1` roundtrip + trailing-byte rejection!
    let coneBytes := encodeCone1 cone
    require (decodeCone1 coneBytes == some cone)
      s!"{name}: decodeCone1 roundtrip mismatch!"
    require (decodeCone1 (coneBytes.push 0) == none)
      s!"{name}: decodeCone1 failed to reject trailing byte!"

    let metaBytes := encodeZMeta metaDesc
    let conePath := outDir / (name ++ ".cone")
    let metaPath := outDir / (name ++ ".zmeta")
    IO.FS.writeBinFile conePath coneBytes
    IO.FS.writeBinFile metaPath metaBytes
    if o.binary then
      IO.FS.writeBinFile (binaryDir / (name ++ ".bcone")) (← Bitsliced.binary cone)
    if o.kernels.isSome then
      let (a,b) ← hashes conePath metaPath
      header := header ++ (← Bitsliced.kernel cone metaDesc a b)

    totalBits := totalBits + cone.n
    let comma := if idx + 1 < tables.length then "," else ""
    manifestLines := manifestLines.push
      s!"    \{\"name\": \"{name}\", \"witness_bits\": {cone.n}, \"public_bits\": {cone.inputs}, \"ops\": {cone.ops.size}, \"bus_ports\": {metaDesc.busPorts.size}, \"poly_ports\": {metaDesc.polyPorts.size}, \"cone_bytes\": {coneBytes.size}, \"zmeta_bytes\": {metaBytes.size}}{comma}"
    IO.println
      s!"EMITTED {name}.cone: n={cone.n} pub={cone.inputs} ops={cone.ops.size} busPorts={metaDesc.busPorts.size} polyPorts={metaDesc.polyPorts.size} ({coneBytes.size} B + {metaBytes.size} B)"

  -- 5. Enforce Global Closed-World 28-Channel Bus Completeness (`∀ ch ∈ 1..28, send > 0 ∧ recv > 0`)!
  for ch in [1:29] do
    let sc := sendCounts[ch]!
    let rc := recvCounts[ch]!
    require (sc > 0 && rc > 0)
      s!"BusChannel {ch} orphaned: sendPorts={sc}, recvPorts={rc} (must both be > 0!)"
    IO.println s!"  BUS_CH {ch}: width={chanWidths[ch]!.getD 0} bits, senders={sc}, receivers={rc} [CLOSED]"

  -- 6. Emit static 256-entry Osaka opcode lookup table (`osaka_opcode_lut.bin`) & EIP-4844 KZG G2 parameters (`osaka_kzg_g2.bin`)!
  let mut lutBytes : ByteArray := ByteArray.empty
  for op in [:256] do
    let sp := osakaOpcodeSpec op
    for v in [
      if sp.isValid then 1 else 0,
      sp.family.toNat,
      sp.popCount,
      sp.pushCount,
      sp.baseGas,
      sp.pushImmBytes,
      if sp.forbidsStatic then 1 else 0,
      if sp.isJump then 1 else 0,
      if sp.isJumpi then 1 else 0,
      if sp.isHalting then 1 else 0
    ] do
      lutBytes := pushU32LE lutBytes v
  IO.FS.writeBinFile (outDir / "osaka_opcode_lut.bin") lutBytes

  let mut kzgBytes : ByteArray := ByteArray.empty
  for coord in [blsG1GenX, blsG1GenY, blsG2GenXc0, blsG2GenXc1, blsG2GenYc0, blsG2GenYc1,
                kzgSetupG2TauXc0, kzgSetupG2TauXc1, kzgSetupG2TauYc0, kzgSetupG2TauYc1] do
    kzgBytes := pushNat48BE kzgBytes coord
  IO.FS.writeBinFile (outDir / "osaka_kzg_g2.bin") kzgBytes

  manifestLines := manifestLines.push "  ],"
  manifestLines := manifestLines.push s!"  \"total_template_witness_bits\": {totalBits}"
  manifestLines := manifestLines.push "}\n"
  IO.FS.writeFile (outDir / "manifest.json") ("\n".intercalate manifestLines.toList)
  if let some dir := o.kernels then
    IO.FS.createDirAll dir
    header := header ++ "}\n#undef ZKEVM_CONE_FN\n#define ZKEVM_FOR_EACH_CONE(F)"
    for (name,_) in tables do header := header ++ s!" F({name})"
    IO.FS.writeFile (dir / "emitted_zkevm_bitsliced.hpp") (header ++ "\n")
  IO.println s!"ALL {tables.length} SINGLE-SOURCE OSAKA ZKEVM CONES & 28 CLOSED BUS CHANNELS EMITTED (total template bits = {totalBits})"
