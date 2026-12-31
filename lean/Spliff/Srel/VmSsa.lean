import Spliff.Srel.Codec

/-! Independent SSA builder for the integer operations used by the VM
    emitter. Handles 0 and 1 are literals. Only external nodes name table
    wires before lowering. Count live uses, then revisit the graph after
    reassociation and parity cancellation. -/
namespace Spliff.Srel.Vm.Ssa
open Build
set_option autoImplicit false

abbrev Bits := Array Nat
inductive Node where
  | port (w : Wire)
  | inv (a : Nat)
  | logic (f a b : Nat)
  | sum (base : Nat)
  deriving BEq, Hashable, Inhabited

structure Sum where
  a : Bits
  b : Bits
  sub : Bool
  lo : Nat
  base : Nat
  deriving Inhabited

structure Graph where
  nodes : Array Node := #[.port 0, .port 1]
  keys : Std.HashMap Node Nat := {}
  sums : Std.HashMap Nat Sum := {}
  pairs : Std.HashMap (Bits × Bits × Bool) Nat := {}

abbrev Dag := StateM Graph

private def intern (node : Node) : Dag Nat := do
  if let some w := (← get).keys[node]? then return w
  let w := (← get).nodes.size
  modify fun g => {g with nodes := g.nodes.push node, keys := g.keys.insert node w}
  return w

def external (ws : Bits) : Dag Bits :=
  ws.mapM fun w => if w < 2 then pure w else intern (.port w)

def inv (a : Nat) : Dag Nat := do
  if a < 2 then return 1-a
  if let .inv x := (← get).nodes[a]! then return x
  intern (.inv a)

def logic (f x y : Nat) : Dag Nat := do
  let a := min x y
  let b := max x y
  let opposite := (← get).nodes[b]! == .inv a
  if f == 4 then
    if a == b then return 0
    if a == 0 then return b
    if a == 1 then return ← inv b
    if opposite then return 1
  else if f == 6 then
    if a == 1 || opposite then return 1
    if a == 0 || a == b then return b
  else
    if a == 0 || opposite then return 0
    if a == 1 || a == b then return b
  intern (.logic f a b)

private def Sum.bit (s : Sum) (i : Nat) :=
  if i ≥ s.lo then s.base + (i-s.lo)
  else if s.sub && s.a[i]! == s.b[i]! then 0 else max s.a[i]! s.b[i]!

def plus (a b : Bits) (sub := false) : Dag Bits := do
  let mut lo := 0
  for x in a, y in b do
    if y != 0 && (if sub then x != y else x != 0) then break
    lo := lo+1
  if lo == a.size then
    return (a.zip b).map fun (x,y) => if sub && x == y then 0 else max x y
  if a.all (· ≤ 1) && b.all (· ≤ 1) then
    let mut c := sub.toNat
    let mut z := #[]
    for x in a, y in b do
      let n := x + (if sub then 1-y else y) + c
      z := z.push (n%2)
      c := n/2
    return z
  let key := (a,b,sub)
  let old := (← get).pairs[key]?
  let base := old.getD (← get).nodes.size
  let s : Sum := ⟨a,b,sub,lo,base⟩
  if old.isNone then
    modify fun g => { g with
      nodes := g.nodes ++ Array.replicate (a.size-lo+1) (.sum base)
      sums := g.sums.insert base s
      pairs := if sub then g.pairs.insert key base else (g.pairs.insert key base).insert (b,a,false) base }
  return (Array.range a.size).map s.bit

private abbrev Operands := Array (Bits × Bool)
private def terms (g : Graph) (counts : Bits) (s : Sum) (stop : Nat) : Operands := Id.run do
  let mut xs := #[(s.a,false),(s.b,s.sub)]
  if counts.isEmpty || counts[s.bit s.a.size]! != 0 then return xs
  let mut j := 0
  for _ in [:32] do
    if j ≥ xs.size || xs.size ≥ 16 then break
    let (word,neg) := xs[j]!
    if let .sum p := g.nodes[word[stop-1]!]! then
      let child := g.sums[p]!
      let mut ok := child.lo ≥ s.lo && child.lo < stop && stop ≤ child.a.size
      for k in [s.lo:stop] do
        if word[k]! != child.bit k || (k ≥ child.lo && counts[child.bit k]! != 1) then ok := false
      for k in [stop:child.a.size+1] do
        if counts[child.bit k]! != 0 then ok := false
      if ok then
        xs := (xs.set! j (child.a,neg)).push (child.b,neg != child.sub)
        continue
    j := j+1
  return xs

private def parity (g : Graph) (counts : Bits) (dst : Nat) : Bits × Bool := Id.run do
  let mut xs := #[dst]
  let mut flip := false
  let mut j := 0
  for _ in [:g.nodes.size+32] do
    if j == xs.size then break
    let w := xs[j]!
    if w == dst || counts[w]! == 1 then
      match g.nodes[w]! with
      | .logic 4 a b =>
        if xs.size < 31 then
          xs := (xs.set! j a).push b
          continue
      | .inv a =>
        xs := xs.set! j a
        flip := !flip
        continue
      | _ => pure ()
    j := j+1
  let mut odd : Bits := #[]
  for w in xs.qsort (· < ·) do
    odd := if odd.back? == some w then odd.pop else odd.push w
  return (odd,flip)

private inductive Step where
  | gate (i : Nat) (op : Node)
  | parity (i : Nat) (args : Bits) (flip : Bool)
  | sum (s : Sum) (stop : Nat) (args : Operands)

private def plan (g : Graph) (roots counts : Bits) : Bits × List Step := Id.run do
  let mut uses := Array.replicate g.nodes.size 0
  for r in roots do uses := uses.modify r (·+1)
  let mut steps := []
  for j in [:g.nodes.size-2] do
    let i := g.nodes.size-1-j
    let node := g.nodes[i]!
    if let .sum p := node then
      if i != p then continue
      let s := g.sums[p]!
      let mut stop := 0
      for k in [s.lo:s.a.size+1] do
        if uses[s.bit k]! != 0 then stop := min s.a.size (k+1)
      if stop == 0 then continue
      let xs := terms g counts s stop
      for (x,_) in xs do
        for k in [s.lo:stop] do uses := uses.modify x[k]! (·+1)
      steps := .sum s stop xs :: steps
      continue
    if uses[i]! == 0 then continue
    if !counts.isEmpty && (match node with | .inv _ | .logic 4 .. => true | _ => false) then
      let (xs,flip) := parity g counts i
      for x in xs do uses := uses.modify x (·+1)
      steps := .parity i xs flip :: steps
    else
      match node with
      | .logic _ a b => uses := (uses.modify a (·+1)).modify b (·+1)
      | .inv a => uses := uses.modify a (·+1)
      | _ => pure ()
      steps := .gate i node :: steps
  return (uses,steps)

private def alloc (n : Nat) : Gen Nat := do
  let w := (← get).numWires
  modify fun t => {t with numWires := w+n}
  return w

private def op (a : BitSliceOp) : Gen Unit :=
  modify fun t => {t with forwardSchedule := t.forwardSchedule.push a}

private def row (xs : Array (Wire × Int8)) (kind := RowKind.linear) : Gen Unit :=
  modify fun t => {t with constraints := t.constraints.push ⟨xs,kind⟩}

private def count (d : Nat) (xs low : Bits) (flip := false) : Gen Unit := do
  if xs.size ≤ 3 then
    op (.skipAdd d (d+1) (fullInputs xs[0]! xs[1]! (xs[2]?.getD 0) 0))
  else if xs.size ≤ 7 then
    op (.skipAdd (d+1) (d+2) (Vector.ofFn fun i => xs[i.val]?.getD 0))
    let mut a := low[0]!
    for b in low.extract 1 low.size do
      op (.xor d a b)
      a := d
    if flip then op (.not d d)
  else op (.popCount d xs)

private def emitParity (xs : Bits) (flip : Bool) : Gen Wire := do
  if xs.isEmpty then return flip.toNat
  if xs.size == 1 then
    if !flip then return xs[0]!
    let d ← alloc 1
    op (.not d xs[0]!)
    row #[(xs[0]!,1),(d,1),(1,-1)]
    return d
  let n := xs.size.log2+1
  let d ← alloc n
  let mut eq : Array (Wire × Int8) := xs.map (·,1)
  eq := if flip then eq ++ #[(d,1),(1,-1)] else eq.push (d,-1)
  for j in [1:n] do eq := eq.push (d+j,-(2^j : Nat).toInt8)
  row eq
  count d xs xs
  if flip then op (.not d d)
  return d

private def emitAdd (w : Bits) (s : Sum) (stop : Nat) (xs : Operands) : Gen (Bits × Nat) := do
  let m := (xs.size-1).log2+1
  let negs := (xs.filter (·.2)).size
  let mut carry := (Array.range m).map fun i => (negs.testBit i).toNat
  let mut wires := w
  let mut scratch := 0
  for limb in [:(stop-s.lo+31)/32] do
    let start := s.lo+32*limb
    let n := min (stop-start) 32
    let base ← alloc (n+m)
    let mut eq := #[]
    for x in carry, j in [:m] do
      if x != 0 then eq := eq.push (Weighted.packTerm x 1 j)
    for j in [:n] do
      let dst := base+j
      let mut col := #[]
      let mut low := #[carry[0]!]
      let mut tmp := dst+m
      for (word,neg) in xs do
        let x := wires[word[start+j]!]!
        low := low.push x
        if x != 0 then eq := eq.push (Weighted.packTerm x (if neg then -1 else 1) j)
        if neg && x > 1 then
          op (.not tmp x)
          col := col.push tmp
          tmp := tmp+1
        else col := col.push (if neg then 1-x else x)
      if negs > 0 then eq := eq.push (Weighted.packTerm 1 negs.toInt8 j)
      scratch := max scratch tmp
      for x in carry, h in [:m] do col := col ++ Array.replicate (2^h) x
      count dst col low (negs%2 == 1)
      wires := wires.set! (s.bit (start+j)) dst
      eq := eq.push (Weighted.packTerm dst (-1) j)
      carry := (Array.range m).map (dst+1+·)
    for x in carry, j in [:m] do eq := eq.push (Weighted.packTerm x (-1) (n+j))
    row eq .weighted
  return (wires,scratch)

def lower (g : Graph) (roots : Bits) : Gen Bits := do
  let counts := (plan g roots #[]).1
  let mut wires := (Array.replicate g.nodes.size 0).set! 1 1
  let mut high := 0
  for step in (plan g roots counts).2 do
    match step with
    | .gate i (.port w) => wires := wires.set! i w
    | .gate i (.logic f a b) =>
      let x := wires[a]!
      let y := wires[b]!
      let d ← alloc 1
      if f == 7 then
        op (.and d x y)
        row #[(d,1)] (.product x y)
      else
        op (.maj3 d x y 1)
        row #[(x,1),(y,1),(d,-1)] (.product x y)
      wires := wires.set! i d
    | .parity i args flip =>
      let d ← emitParity (args.map (wires[·]!)) flip
      wires := wires.set! i d
    | .sum s stop args =>
      let (w,h) ← emitAdd wires s stop args
      wires := w
      high := max high h
    | _ => unreachable!
  for _ in [(← get).numWires:high] do
    let d ← alloc 1
    op (.xor d 0 0)
    row #[(d,1)]
  return wires

-- Reuse only pinned temporary planes. Inputs refer to the bindings
-- before this operation, even when SkipAdd overwrites both operands.
def finish (scratch : Nat) : Gen Unit := do
  let base := (← get).numWires
  let ops := (← get).forwardSchedule
  let mut last := Array.replicate base 0
  let mut n := 0
  for o in ops, i in [:ops.size] do
    for w in o.outputs do last := last.set! w i
    if let .popCount _ xs := o then n := max n (popcountWidth xs.size)
  modify fun t => {t with forwardSchedule := #[]}
  let mut slots : Bits := #[]
  let mut loc := Array.range base
  for o in ops, i in [:ops.size] do
    let args := o.inputs.toArray.map (loc[·]!)
    let mut dest := #[]
    for w in o.outputs do
      if w < scratch || w ≥ scratch+2 then
        if last[w]! == i then
          if loc[w]! != w then slots := slots.set! (loc[w]!-base-n) 0
          loc := loc.set! w w
        else if loc[w]! == w then
          let j := slots.findIdx (· == 0)
          slots := if j == slots.size then slots.push w else slots.set! j w
          loc := loc.set! w (base+n+j)
      dest := dest.push loc[w]!
    let d := dest[0]!
    match o with
    | .hint _ h => op (.hint d h)
    | .and .. => op (.and d args[0]! args[1]!)
    | .xor .. => op (.xor d args[0]! args[1]!)
    | .not .. => op (.not d args[0]!)
    | .maj3 .. => op (.maj3 d args[0]! args[1]! args[2]!)
    | .skipAdd .. => op (.skipAdd d dest[1]! (Vector.ofFn fun k => args[k.val]!))
    | .popCount .. =>
      op (.popCount base args)
      for w in dest, j in [:dest.size] do op (.xor w (base+j) 0)
  let _ ← alloc (n+slots.size)
  for w in #[scratch,scratch+1] ++ (Array.range (n+slots.size)).map (base+·) do
    op (.xor w 0 0)
    row #[(w,1)]

end Spliff.Srel.Vm.Ssa
