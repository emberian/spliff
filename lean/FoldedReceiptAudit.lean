import Spliff.PrivateReplay
import Spliff.PrivateWitness

/-! Compare production Rust fixtures to the executable Lean reader.
The Rust plan supplies the public K, W0 image count and response width.
Malformed encodings test the wire decoder. Mutating the committed C
image tests its binding to the digest in the first table summary. -/

open Spliff Spliff.SinterVerifier Spliff.SinterVerifier.Splf60V2
open Spliff.WholeSystemSecurity

private def decoded (receipt : ParsedFoldedV2) (t : FoldedTerminalV2) : ByteArray := Id.run do
  let mut out := ByteArray.empty
  for a in #[receipt.rootCommitment,receipt.cascadeCommitments,receipt.linearTieRings] do
    out := writeWords a a.size 0 out
  for (a,b) in receipt.sumcheckRounds do
    out := writeWords b b.size 0 (writeWords a a.size 0 out)
  for c in t.lift do
    out := out.push (c % 256).toNat.toUInt8
  out := out ++ t.hint
  for z in t.z do
    out := put64 out (z % (2^64)).toNat.toUInt64
  return out

private def checkBytes (label : String) (xs ys : ByteArray) : IO Unit := do
  unless xs == ys do
    for i in [:min xs.size ys.size] do
      if xs[i]! != ys[i]! then throw <| IO.userError s!"{label} differs at byte {i}"
    throw <| IO.userError s!"{label} lengths {xs.size} and {ys.size}"

private def audit (dir : System.FilePath) (job : String) : IO Unit := do
  let read := fun name => IO.FS.readBinFile (dir / job / name)
  let raw ← read "receipt"
  let plan ← read "plan"
  unless plan.size == 24 do throw <| IO.userError "expected three public layout counts"
  let k := (read64 plan 0).toNat
  let w0 := (read64 plan 8).toNat
  let width := (read64 plan 16).toNat
  let relation ← read "relation"
  let statement ← read "statement"
  let isPrivate := job.startsWith "private"
  if isPrivate then
    checkBytes "private statement" statement PrivateFixture.Witness.stmt
  let some view := (if isPrivate then
      (PrivateFixture.readPrivate relation statement raw).map (·.view)
      else if job == "linked" then FoldedBinding.linked relation statement raw
      else FoldedBinding.read relation statement raw k w0 width)
    | throw <| IO.userError s!"{job} binding"
  let receipt := view.receipt
  let t := view.terminal
  checkBytes s!"{job} decoding" (decoded receipt t) (← read "decoded")
  checkBytes s!"{job} prefix" (FoldedPrefix.packet view.draws) (← read "prefix")
  let flip := fun i => raw.set! i (raw[i]! ^^^ 1)
  let badField := (List.range 8).foldl (fun b i =>
    b.set! (FoldedWire.roundCountAt raw + 2 + i) 255) raw
  for bad in [flip 0, raw.set! 72 0, raw.set! 73 2, raw.extract 0 (raw.size-1),
              raw.push 0, badField] do
    if (parseFoldedV2 bad).isSome then throw <| IO.userError s!"{job} accepted malformed wire"
  let some changed := parseFoldedV2 (flip (FoldedWire.cascadeCountAt raw + 2))
    | throw <| IO.userError s!"{job} expected well-formed changed C"
  if (FoldedPrefix.replay view.relation changed.columns changed.profileTag changed.vkDigest
      changed.statementDigest changed.tables changed.cascadeCommitments k w0 changed.sumcheckRounds).isSome
    then throw <| IO.userError s!"{job} accepted changed stage one"
  let key ← read "key"
  let anchor ← read "anchor"
  let ties ← read "tie"
  let expected ← read "norm"
  unless expected.size == 16 && ties.size == 192*8 && key.size == profileRank receipt.profileTag * width * 64 * 8 do
    throw <| IO.userError s!"{job} malformed terminal fixture"
  let keyWords := load key 0 (key.size/8)
  let tieWords := load ties 0 192
  let some (high,norm) := view.finish keyWords width anchor tieWords
    | throw <| IO.userError s!"{job} failed to recover the terminal nonce"
  unless norm == (read64 expected 0).toNat + 2^64 * (read64 expected 8).toNat do
    throw <| IO.userError s!"{job} full response norm mismatch"
  let changedAnchor := anchor.set! 0 (anchor[0]! ^^^ 1)
  if nonceV2 changedAnchor high tieWords == receipt.schnorrDigest then
    throw <| IO.userError s!"{job} accepted changed anchor"
  if isPrivate then
    -- The second quadratic message starts after three 30-byte E4 values.
    -- Its first sample plus its second must equal the previous evaluation.
    let bad := flip (FoldedWire.roundCountAt raw + 2 + 3*30)
    unless (parseFoldedV2 bad).isSome do throw <| IO.userError "expected a canonical changed link"
    if (PrivateFixture.readPrivate relation statement bad).isSome then
      throw <| IO.userError s!"{job} accepted an inconsistent masked link grid"
  let controls := if isPrivate then 9 else 8
  IO.println s!"{job} columns={receipt.columns} K={k} response={t.z.size} match, {controls} negative controls"
  (← IO.getStdout).flush

#eval show IO Unit from do
  let some dir ← IO.getEnv "SPLIFF_FOLDED_FIXTURES"
    | throw <| IO.userError "set SPLIFF_FOLDED_FIXTURES to the fixture directory"
  for name in ["private0","private1","simon128","sha256","linked"] do
    audit (System.FilePath.mk dir) name
