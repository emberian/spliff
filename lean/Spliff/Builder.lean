import PositiveConeGram.TopLevel
open PositiveConeGram.TopLevel PositiveConeGram.SchwartzZippel
namespace Spliff.Circuits
set_option maxHeartbeats 1000000

/-- Additional rows can read any stored coordinate, including internal gate
outputs. Both directions use the same assignment for the DAG and the ports. -/
def DagRows {n m : Nat} (d : ConeDag n m) (w : Vec) : Prop :=
  let cc := compileDag d
  ∀ r, r < cc.N → PositiveConeGram.Extraction.affineWire cc.M cc.L cc.c w r = 0 ∨ PositiveConeGram.Extraction.affineWire cc.M cc.L cc.c w r = 1

theorem compileDag_restrict_iff {n m : Nat} (d : ConeDag n m)
    (wf : WfDag d) (distinct : DistinctInputs d) (rows : (Fin m → Int) → Prop) :
    (∃ w, DagRows d w ∧ rows (fun i => w i.val)) ↔
    ∃ env, evalDag d env = true ∧ rows (fun i => witnessOfDag d env i.val) := by
  constructor
  · rintro ⟨w, hw, hr⟩
    obtain ⟨_, eq, ok, _⟩ := compileDag_sound_over_Z d wf distinct w hw
    refine ⟨_, ok, ?_⟩
    exact (funext (fun i : Fin m => eq i.val i.isLt) : (fun i : Fin m => w i.val) = _) ▸ hr
  · rintro ⟨env, ok, hr⟩
    exact ⟨_, (compileDag_complete d wf env ok).2, hr⟩

structure Shape where
  inputs : Nat
  slots : Nat
  ties : Nat
  sample : Nat → Bool

abbrev Op := List (Nat × Int)
structure Code where
  ops : Array Op := #[]
  rows : Array Nat := #[]
  outputs : Array Nat := #[]

def Code.emit (c : Code) (op : Op) : Code :=
  {c with ops := c.ops.push (op.filter fun t => t.1 != 0)}

def Shape.wire (s : Shape) (i : Nat) := 2+s.inputs+i
def Shape.temp (s : Shape) (c : Code) := s.wire s.slots+c.ops.size

/-- A wire carries its width at birth. Weakening is delayed until a read, so
    appending a gate does not traverse the store. -/
structure Cell (s : Shape) where
  birth : Nat
  wire : BoolWire birth s.inputs
  id : Nat
  value : Bool
  correct : wire.sem s.sample = value

variable {s : Shape} {m n : Nat}

def Valid (d : ConeDag s.inputs m) (c : Cell s) :=
  c.birth ≤ m ∧ ∀ env w, (∀ i, i < m → w i = witnessOfDag d env i) →
    c.wire.expr.eval w = boolToInt (c.wire.sem env)

structure Token (s : Shape) {m : Nat} (d : ConeDag s.inputs m) where
  w : BoolWire m s.inputs
  id : Nat
  v : Bool
  ok : WireSoundFor d w
  eq : w.sem s.sample = v

def Cell.load (c : Cell s) (d : ConeDag s.inputs m) (h : Valid d c) : Token s d :=
  let eq := Nat.add_sub_of_le h.1
  ⟨eq ▸ c.wire.weaken (m-c.birth), c.id, c.value, by
    intro env w hw
    have aux (k : Nat) (e : c.birth+k=m) :
        (e ▸ c.wire.weaken k : BoolWire m s.inputs).expr.eval w = c.wire.expr.eval w ∧
        (e ▸ c.wire.weaken k : BoolWire m s.inputs).sem = c.wire.sem := by
      subst m
      exact ⟨LinExpr.eval_weaken ..,rfl⟩
    rw [(aux _ eq).1, (aux _ eq).2]
    exact h.2 env w hw, by
    have aux (k : Nat) (e : c.birth+k=m) :
        (e ▸ c.wire.weaken k : BoolWire m s.inputs).sem = c.wire.sem := by subst m; rfl
    rw [aux _ eq,c.correct]⟩

/-- An efficient materialization of the otherwise recursively expanded witness. -/
structure Trace (s : Shape) {m : Nat} (d : ConeDag s.inputs m) where
  bits : Array Bool
  size : bits.size = m
  ok : ∀ i (h : i < bits.size), witnessOfDag d s.sample i = boolToInt bits[i]

structure Machine (s : Shape) where
  m : Nat
  dag : ConeDag s.inputs m
  wf : WfDag dag
  dist : DistinctInputs dag
  fresh : ∀ i, m ≤ i → FreshInputs dag i = true
  cells : Array (Cell s)
  safe : ∀ c ∈ cells, Valid dag c
  trace : Trace s dag
  code : Code

def start (s : Shape) : Machine s :=
  ⟨0,.empty,trivial,trivial,fun _ _ => rfl,#[],by simp,⟨#[],rfl,by simp⟩,{}⟩

def lit (d : ConeDag s.inputs m) (id : Nat) (b : Bool) : Token s d :=
  ⟨.const _ _ b,id,b,wireSoundFor_const d b,rfl⟩

def Machine.read (a : Machine s) (i : Nat) : Token s a.dag :=
  if h : i < a.cells.size then a.cells[i].load _ (a.safe _ (Array.getElem_mem h))
  else lit a.dag 0 false

def Machine.save (a : Machine s) (t : Token s a.dag) : Machine s :=
  { a with cells := a.cells.push ⟨a.m,t.w,t.id,t.v,t.eq⟩
           safe := by
             intro c hc
             rcases Array.mem_push.mp hc with h | rfl
             · exact a.safe _ h
             · exact ⟨Nat.le_refl _,t.ok⟩ }

def Machine.step (a : Machine s) (d : ConeDag s.inputs n)
    (wf : WfDag d) (dist : DistinctInputs d) (fr : ∀ i, n ≤ i → FreshInputs d i = true)
    (h : a.m ≤ n) (ext : ∀ env i, i < a.m → witnessOfDag d env i = witnessOfDag a.dag env i)
    (tr : Trace s d) (code : Code) : Machine s :=
  ⟨n,d,wf,dist,fr,a.cells,by
    intro c hc
    obtain ⟨le,v⟩ := a.safe c hc
    refine ⟨Nat.le_trans le h,fun env w hw => v env w fun i hi => ?_⟩
    rw [hw i (by omega),ext env i hi],tr,code⟩

def Machine.next (a : Machine s) (d : ConeDag s.inputs (a.m+1))
    (wf : WfDag d) (dist : DistinctInputs d) (fr : ∀ i, a.m+1 ≤ i → FreshInputs d i = true)
    (ext : ∀ env i, i < a.m → witnessOfDag d env i = witnessOfDag a.dag env i)
    (t : Token s d) (var : t.w.expr = LinExpr.var (a.m+1) a.m) (code : Code) : Machine s :=
  (a.step d wf dist fr (by omega) ext
    ⟨a.trace.bits.push t.v,by simp [a.trace.size],by
      intro i hi
      rw [Array.getElem_push]
      split
      · next h => rw [ext _ _ (by rw [← a.trace.size]; exact h),a.trace.ok i h]
      · next h =>
        have sz := a.trace.size
        simp only [Array.size_push] at hi
        have eq : i = a.m := by omega
        subst i
        have e := t.ok s.sample (witnessOfDag d s.sample) (fun _ _ => rfl)
        rwa [var,LinExpr.eval_var _ _ (by omega),t.eq] at e⟩ code).save t

abbrev Build (s : Shape) := StateM (Machine s)
abbrev Ref := Nat
abbrev Word := Array Ref
def literal (b : Bool) : Build s Ref := fun a =>
  (a.cells.size,a.save (lit _ b.toNat b))

def publicBit (i : Nat) : Build s Ref := fun a =>
  (a.cells.size,a.save (lit _ (2+i) (s.sample i)))

def input : Build s Ref := fun a =>
  let i := a.m
  let z := s.wire i
  let t : Token s (.inputBit a.dag i) :=
    ⟨inputBitWire i,z,s.sample i,wireSoundFor_inputBitWire _ _,rfl⟩
  (a.cells.size,a.next (.inputBit a.dag i) a.wf ⟨a.dist,a.fresh i (Nat.le_refl _)⟩
    (by intro j hj; simp [FreshInputs,show j ≠ i by unfold i; omega,a.fresh j (by omega)])
    (by intro env k hk; simp [witnessOfDag,hk]) t rfl
    {a.code with rows := a.code.rows.push z})

def complement (i : Ref) : Build s Ref := fun a =>
  let x := a.read i
  let t : Token s a.dag :=
    ⟨x.w.vnot,s.temp a.code,!x.v,wireSoundFor_vnot x.ok,by simp [BoolWire.vnot,x.eq]⟩
  (a.cells.size,{a.save t with code := a.code.emit [(1,1),(x.id,-1)]})

def fa (i j k : Ref) : Build s (Ref × Ref) := fun a =>
  let x := a.read i
  let y := a.read j
  let z := a.read k
  let d := ConeDag.fullAdder a.dag x.w y.w z.w
  let w := s.wire a.m
  let r := s.temp a.code
  let t : Token s d := ⟨fullAdderCarryWire x.w y.w z.w,w,
    (x.v && y.v) || (x.v && z.v) || (y.v && z.v),wireSoundFor_fullAdderCarryWire _ _ _ _,
    by simp only [fullAdderCarryWire,x.eq,y.eq,z.eq]⟩
  let u : Token s d := ⟨fullAdderVirtualSumWire x.w y.w z.w,r,xor (xor x.v y.v) z.v,
    wireSoundFor_fullAdderVirtualSumWire _ _ _ _ x.ok y.ok z.ok,
    by simp only [fullAdderVirtualSumWire,x.eq,y.eq,z.eq]⟩
  let code := a.code.emit [(x.id,1),(y.id,1),(z.id,1),(w,-2)]
  let b := a.next d ⟨a.wf,x.ok,y.ok,z.ok⟩ a.dist (fun l h => a.fresh l (by omega))
    (by intro env l h; simp [d,witnessOfDag,h]) t rfl {code with rows := code.rows.push r}
  ((a.cells.size,a.cells.size+1),b.save u)

def skip (i j k l o q r : Ref) : Build s (Ref × Ref × Ref) := fun a =>
  let x := a.read i
  let y := a.read j
  let z := a.read k
  let w := a.read l
  let v := a.read o
  let f := a.read q
  let g := a.read r
  let d := ConeDag.skipAdder7 a.dag x.w y.w z.w w.w v.w f.w g.w
  let m := a.m
  let count := sum7Bool x.v y.v z.v w.v v.v f.v g.v
  let low : Token s d := ⟨skipAdder7LowCarryWire x.w y.w z.w w.w v.w f.w g.w,s.wire m,
    count / 2 % 2 == 1,wireSoundFor_skipAdder7LowCarryWire _ _ _ _ _ _ _ _,
    by simp only [skipAdder7LowCarryWire,x.eq,y.eq,z.eq,w.eq,v.eq,f.eq,g.eq,count]⟩
  let high : Token s d := ⟨skipAdder7HighCarryWire x.w y.w z.w w.w v.w f.w g.w,s.wire (m+1),
    count / 4 == 1,wireSoundFor_skipAdder7HighCarryWire _ _ _ _ _ _ _ _,
    by simp only [skipAdder7HighCarryWire,x.eq,y.eq,z.eq,w.eq,v.eq,f.eq,g.eq,count]⟩
  let unit : Token s d := ⟨skipAdder7VirtualUnitWire x.w y.w z.w w.w v.w f.w g.w,s.temp a.code,
    count % 2 == 1,wireSoundFor_skipAdder7VirtualUnitWire _ _ _ _ _ _ _ _ x.ok y.ok z.ok w.ok v.ok f.ok g.ok,
    by simp only [skipAdder7VirtualUnitWire,x.eq,y.eq,z.eq,w.eq,v.eq,f.eq,g.eq,count]⟩
  let code := a.code.emit [(x.id,1),(y.id,1),(z.id,1),(w.id,1),(v.id,1),(f.id,1),(g.id,1),
    (low.id,-2),(high.id,-4)]
  have ext : ∀ env i, i < m → witnessOfDag d env i = witnessOfDag a.dag env i := by
    intro env i hi; simp [d,witnessOfDag,show i < a.m from hi]
  let trace : Trace s d :=
    ⟨(a.trace.bits.push low.v).push high.v,by simp [a.trace.size],by
      intro idx hi
      rw [Array.getElem_push]
      have sz : a.trace.bits.size = m := a.trace.size
      simp only [Array.size_push] at hi
      split
      · next h =>
        rw [Array.getElem_push]
        simp only [Array.size_push] at h
        split
        · next h' => rw [ext _ _ (by omega),a.trace.ok idx h']
        · have eq : idx = m := by omega
          subst idx
          have e := low.ok s.sample (witnessOfDag d s.sample) (fun _ _ => rfl)
          rw [show low.w.expr = LinExpr.var (m+2) m from rfl,LinExpr.eval_var _ _ (by omega),low.eq] at e
          exact e
      · next h =>
        simp only [Array.size_push] at h
        have eq : idx = m+1 := by omega
        subst idx
        have e := high.ok s.sample (witnessOfDag d s.sample) (fun _ _ => rfl)
        rw [show high.w.expr = LinExpr.var (m+2) (m+1) from rfl,LinExpr.eval_var _ _ (by omega),high.eq] at e
        exact e⟩
  let b := a.step d ⟨a.wf,x.ok,y.ok,z.ok,w.ok,v.ok,f.ok,g.ok⟩ a.dist
    (fun l h => a.fresh l (by omega)) (by omega) ext trace
    {code with rows := (code.rows.push low.id).push unit.id}
  ((a.cells.size,a.cells.size+1,a.cells.size+2),((b.save low).save high).save unit)

/-- The two products in Ch are disjoint for every input. Their affine sum
    is Boolean without another witness slot. -/
def choose (i j k : Ref) : Build s Ref := fun a =>
  let e := a.read i
  let f := a.read j
  let g := a.read k
  let d := a.dag.andGate e.w f.w
  let p : Token s d := ⟨andOutWire e.w f.w,s.wire a.m,e.v && f.v,
    wireSoundFor_andOutWire _ _ _,by simp only [andOutWire,e.eq,f.eq]⟩
  let u := s.temp a.code
  let code := a.code.emit [(e.id,1),(f.id,1),(p.id,-2)]
  let b := a.next d ⟨a.wf,e.ok,f.ok⟩ a.dist (fun l h => a.fresh l (by omega))
    (by intro env l h; simp [d,witnessOfDag,h]) p rfl {code with rows := code.rows.push u}
  let x := (e.w.weaken 1).vnot
  let y := g.w.weaken 1
  let d' := d.andGate x y
  let t : Token s d' := ⟨andOutWire x y,s.wire (a.m+1),(!e.v) && g.v,
    wireSoundFor_andOutWire _ _ _,by simp only [andOutWire,x,y,BoolWire.vnot,BoolWire.weaken,e.eq,g.eq]⟩
  let neg := s.temp code
  let code := b.code.emit [(1,1),(e.id,-1)]
  let v := s.temp code
  let code := code.emit [(neg,1),(g.id,1),(t.id,-2)]
  let c := b.next d' ⟨b.wf,wireSoundFor_vnot (wireSoundFor_weaken_andGate _ _ _ e.ok),
      wireSoundFor_weaken_andGate _ _ _ g.ok⟩ b.dist (fun l h => b.fresh l (by omega))
    (by intro env l h; change witnessOfDag (.andGate d x y) env l = witnessOfDag d env l; simp [witnessOfDag,show l < a.m+1 from h]) t rfl
    {code with rows := code.rows.push v}
  let out : BoolWire (a.m+2) s.inputs :=
    ⟨LinExpr.comb 1 (p.w.weaken 1).expr 1 t.w.expr 0, fun env => p.w.sem env || t.w.sem env⟩
  have sound : WireSoundFor d' out := by
    intro env w hw
    have hp := wireSoundFor_weaken_andGate d x y p.ok env w hw
    simp only [out,LinExpr.eval_comb,hp,t.ok env w hw]
    simp only [p,t,x,y,andOutWire,BoolWire.vnot,BoolWire.weaken]
    cases e.w.sem env <;> cases f.w.sem env <;> cases g.w.sem env <;> decide
  let merged : Token s d' := ⟨out,s.temp code,p.v || t.v,sound,by simp only [out,p.eq,t.eq]⟩
  (c.cells.size,{c.save merged with code := c.code.emit [(p.id,1),(t.id,1)]})

def output (i : Ref) : Build s Unit := fun a =>
  ((),{a with code := {a.code with outputs := a.code.outputs.push (a.read i).id}})

theorem cached_wire (a : Machine s) (i : Ref) :
    (a.read i).w.expr.eval (witnessOfDag a.dag s.sample) = boolToInt (a.read i).v := by
  rw [(a.read i).ok s.sample _ (fun _ _ => rfl), (a.read i).eq]

/-! ## `Machine.code` ↔ `compileDag` Evaluation Equivalence & `CONE1` Binary Codec

Proves the compositional invariant `CodeInvariant` across all builder operations, establishing
exact row-by-row evaluation equivalence over **all** integer vectors `w : Vec` (`ℤ^M`) between
the emitted `CONE1` affine wire program `Machine.code` and `TopLevel.compileDag a.dag`, plus
canonical `CONE1` binary serialization (`encodeConeBytes` / `decodeConeBytes`) with exact
round-trip and trailing-byte rejection theorems. -/

/-- The structural equations allow rewriting at a single term. As for
Nat.fold, the compiled evaluator uses a proved tail-recursive fold. -/
noncomputable def evalOpTerm (mem : Nat → Int) : Op → Int
  | [] => 0
  | (src, k) :: rest => k * mem src + evalOpTerm mem rest

private def evalTerms (mem : Nat → Int) (op : Op) : Int :=
  op.foldl (fun acc t => acc + t.2 * mem t.1) 0

@[csimp] private theorem evalOpTerm_eq_evalTerms : evalOpTerm = evalTerms := by
  funext mem op
  have sum (xs : Op) (acc : Int) :
      xs.foldl (fun a t => a + t.2 * mem t.1) acc = acc + evalOpTerm mem xs := by
    induction xs generalizing acc with
    | nil => simp [evalOpTerm]
    | cons t xs ih => simp [evalOpTerm,ih,Int.add_assoc]
  simp [evalTerms,sum]

theorem evalOpTerm_congr {m1 m2 : Nat → Int} :
    ∀ (op : Op), (∀ t ∈ op, m1 t.1 = m2 t.1) → evalOpTerm m1 op = evalOpTerm m2 op
  | [], _ => rfl
  | (src, k) :: rest, h => by
    simp only [evalOpTerm]
    rw [h (src, k) (.head _), evalOpTerm_congr rest (fun t ht => h t (.tail _ ht))]

theorem evalOpTerm_filter_nonzero (mem : Nat → Int) (h0 : mem 0 = 0) :
    ∀ (op : Op), evalOpTerm mem (op.filter fun t => t.1 != 0) = evalOpTerm mem op
  | [] => rfl
  | (src, k) :: rest => by
    by_cases hs : src = 0
    · subst hs
      simp [evalOpTerm, h0, evalOpTerm_filter_nonzero mem h0 rest]
    · have hne : (src != 0) = true := bne_iff_ne.mpr hs
      simp [hne, evalOpTerm, evalOpTerm_filter_nonzero mem h0 rest]

def stepMem (idx : Nat) (op : Op) (mem : Nat → Int) : Nat → Int :=
  fun id => if id = idx then evalOpTerm mem op else mem id

def evalOpsList (idx : Nat) (mem : Nat → Int) : List Op → (Nat → Int)
  | [] => mem
  | op :: rest => evalOpsList (idx + 1) (stepMem idx op mem) rest

theorem evalOpsList_append (idx : Nat) (mem : Nat → Int) (ops : List Op) (op : Op) :
    evalOpsList idx mem (ops ++ [op]) =
      stepMem (idx + ops.length) op (evalOpsList idx mem ops) := by
  induction ops generalizing idx mem with
  | nil => simp [evalOpsList]
  | cons o os ih =>
    simp only [List.cons_append, evalOpsList, ih (idx + 1), List.length_cons]
    have heq : idx + 1 + os.length = idx + (os.length + 1) := by omega
    rw [heq]

theorem evalOpsList_lt (idx : Nat) (mem : Nat → Int) (ops : List Op) (id : Nat)
    (hid : id < idx) : evalOpsList idx mem ops id = mem id := by
  induction ops generalizing idx mem with
  | nil => rfl
  | cons o os ih =>
    simp only [evalOpsList]
    rw [ih (idx + 1) _ (by omega)]
    unfold stepMem
    have hne : id ≠ idx := by omega
    simp [hne]

def baseWireMem (inputs slots : Nat) (pub : Nat → Bool) (w : Vec) (id : Nat) : Int :=
  if id = 0 then 0
  else if id = 1 then 1
  else if id < 2 + inputs then boolToInt (pub (id - 2))
  else if id < 2 + inputs + slots then w (id - (2 + inputs))
  else 0

def evalCodeWire (inputs slots : Nat) (c : Code) (pub : Nat → Bool) (w : Vec) (id : Nat) : Int :=
  evalOpsList (2 + inputs + slots) (baseWireMem inputs slots pub w) c.ops.toList id

theorem evalCodeWire_zero (inputs slots : Nat) (c : Code) (pub : Nat → Bool) (w : Vec) :
    evalCodeWire inputs slots c pub w 0 = 0 := by
  unfold evalCodeWire
  rw [evalOpsList_lt _ _ _ 0 (by omega)]
  rfl

theorem evalCodeWire_one (inputs slots : Nat) (c : Code) (pub : Nat → Bool) (w : Vec) :
    evalCodeWire inputs slots c pub w 1 = 1 := by
  unfold evalCodeWire
  rw [evalOpsList_lt _ _ _ 1 (by omega)]
  rfl

theorem evalCodeWire_pub (inputs slots : Nat) (c : Code) (pub : Nat → Bool) (w : Vec)
    (i : Nat) (hi : i < inputs) :
    evalCodeWire inputs slots c pub w (2 + i) = boolToInt (pub i) := by
  unfold evalCodeWire
  rw [evalOpsList_lt _ _ _ (2 + i) (by omega)]
  unfold baseWireMem
  have h1 : 2 + i ≠ 1 := by omega
  have h2 : 2 + i < 2 + inputs := by omega
  have h3 : 2 + i - 2 = i := by omega
  simp [h1, h2, h3]

theorem evalCodeWire_slot (inputs slots : Nat) (c : Code) (pub : Nat → Bool) (w : Vec)
    (i : Nat) (hi : i < slots) :
    evalCodeWire inputs slots c pub w (2 + inputs + i) = w i := by
  unfold evalCodeWire
  rw [evalOpsList_lt _ _ _ (2 + inputs + i) (by omega)]
  unfold baseWireMem
  have h1 : 2 + inputs + i ≠ 1 := by omega
  have h2 : ¬ (2 + inputs + i < 2 + inputs) := by omega
  have h3 : 2 + inputs + i < 2 + inputs + slots := by omega
  have h4 : 2 + inputs + i - (2 + inputs) = i := by omega
  simp [h1, h2, h3, h4]

theorem evalCodeWire_wire (s : Shape) (c : Code) (w : Vec) (i : Nat) (hi : i < s.slots) :
    evalCodeWire s.inputs s.slots c s.sample w (s.wire i) = w i :=
  evalCodeWire_slot s.inputs s.slots c s.sample w i hi

theorem evalCodeWire_emit_lt (s : Shape) (c : Code) (op : Op) (pub : Nat → Bool) (w : Vec)
    (id : Nat) (hid : id < s.temp c) :
    evalCodeWire s.inputs s.slots (c.emit op) pub w id =
      evalCodeWire s.inputs s.slots c pub w id := by
  unfold evalCodeWire Code.emit
  rw [Array.toList_push, evalOpsList_append]
  unfold stepMem
  have hsz : 2 + s.inputs + s.slots + c.ops.toList.length = s.temp c := by
    simp [Shape.temp, Shape.wire]
  rw [hsz]
  have hne : id ≠ s.temp c := by omega
  simp [hne]

theorem evalCodeWire_emit_self (s : Shape) (c : Code) (op : Op) (pub : Nat → Bool) (w : Vec) :
    evalCodeWire s.inputs s.slots (c.emit op) pub w (s.temp c) =
      evalOpTerm (evalCodeWire s.inputs s.slots c pub w) op := by
  unfold evalCodeWire Code.emit
  rw [Array.toList_push, evalOpsList_append]
  have hsz : 2 + s.inputs + s.slots + c.ops.toList.length = s.temp c := by
    simp [Shape.temp, Shape.wire]
  rw [hsz]
  unfold stepMem
  simp only [↓reduceIte]
  exact evalOpTerm_filter_nonzero _ (evalCodeWire_zero s.inputs s.slots c pub w) op

/-- Wire `id` is either an allocated primary/witness wire `< s.wire m` or an already-emitted
    intermediate op `[s.wire s.slots, s.temp c)`. -/
def ValidWireId (s : Shape) (m : Nat) (c : Code) (id : Nat) : Prop :=
  id < s.wire m ∨ (s.wire s.slots ≤ id ∧ id < s.temp c)

theorem ValidWireId.lt_temp {s : Shape} {m : Nat} {c : Code} {id : Nat}
    (hm : m ≤ s.slots) (h : ValidWireId s m c id) : id < s.temp c := by
  rcases h with h1 | h2
  · simp only [Shape.temp, Shape.wire] at h1 ⊢; omega
  · exact h2.2

theorem ValidWireId.mono {s : Shape} {m m' : Nat} {c c' : Code} {id : Nat}
    (hm : m ≤ m') (hc : c.ops.size ≤ c'.ops.size) (h : ValidWireId s m c id) :
    ValidWireId s m' c' id := by
  rcases h with h1 | ⟨h2a, h2b⟩
  · left; simp only [Shape.wire] at h1 ⊢; omega
  · right; refine ⟨h2a, ?_⟩; simp only [Shape.temp] at h2b ⊢; omega

/-- Compositional builder invariant coupling `a.code` and `TopLevel.compileDag a.dag` over all `ℤ^M`. -/
def CodeInvariant (a : Machine s) : Prop :=
  a.m ≤ s.slots ∧
  (∀ cell ∈ a.cells.toList,
    ValidWireId s a.m a.code cell.id ∧
    ∀ w : Vec, evalCodeWire s.inputs s.slots a.code s.sample w cell.id = cell.wire.expr.eval w) ∧
  (∀ r ∈ a.code.rows.toList, ValidWireId s a.m a.code r) ∧
  (∀ o ∈ a.code.outputs.toList, ValidWireId s a.m a.code o) ∧
  (∀ w : Vec,
    a.code.rows.toList.map (evalCodeWire s.inputs s.slots a.code s.sample w) =
    (compileDagRows a.dag).map (fun row => row.eval w)) ∧
  (∀ k, FreshInputs a.dag k = false →
    k < a.m ∧ ∀ w : Vec, envOfInputSlots a.dag w k = (w k == 1))

theorem read_code_sound {a : Machine s} (ha : CodeInvariant a) (i : Ref) :
    ValidWireId s a.m a.code (a.read i).id ∧
    ∀ w : Vec, evalCodeWire s.inputs s.slots a.code s.sample w (a.read i).id =
      (a.read i).w.expr.eval w := by
  unfold Machine.read
  split
  · next hi =>
    have hmem : a.cells[i] ∈ a.cells.toList := by
      rw [← Array.mem_def]; exact Array.getElem_mem hi
    obtain ⟨hvid, hev⟩ := ha.2.1 a.cells[i] hmem
    refine ⟨hvid, fun w => ?_⟩
    dsimp only [Cell.load]
    have haux : ∀ (m0 k : Nat) (e : a.cells[i].birth + k = m0),
        (e ▸ a.cells[i].wire.weaken k : BoolWire m0 s.inputs).expr.eval w =
          a.cells[i].wire.expr.eval w := by
      intro m0 k e; subst m0; exact LinExpr.eval_weaken k a.cells[i].wire.expr w
    rw [haux a.m _ (Nat.add_sub_of_le (a.safe _ (Array.getElem_mem hi)).1)]
    exact hev w
  · refine ⟨Or.inl (by simp [lit, Shape.wire]; omega), fun w => ?_⟩
    simp only [lit, evalCodeWire_zero, BoolWire.const, LinExpr.eval_const]
    rfl

omit m n in
@[simp] theorem Machine.save_m (a : Machine s) (t : Token s a.dag) : (a.save t).m = a.m := rfl
omit m n in
@[simp] theorem Machine.save_code (a : Machine s) (t : Token s a.dag) : (a.save t).code = a.code := rfl
omit m in
@[simp] theorem Machine.step_m (a : Machine s) (d : ConeDag s.inputs n)
    (wf : WfDag d) (dist : DistinctInputs d) (fr : ∀ i, n ≤ i → FreshInputs d i = true)
    (h : a.m ≤ n) (ext : ∀ env i, i < a.m → witnessOfDag d env i = witnessOfDag a.dag env i)
    (tr : Trace s d) (code : Code) :
    (a.step d wf dist fr h ext tr code).m = n := rfl
omit m in
@[simp] theorem Machine.step_code (a : Machine s) (d : ConeDag s.inputs n)
    (wf : WfDag d) (dist : DistinctInputs d) (fr : ∀ i, n ≤ i → FreshInputs d i = true)
    (h : a.m ≤ n) (ext : ∀ env i, i < a.m → witnessOfDag d env i = witnessOfDag a.dag env i)
    (tr : Trace s d) (code : Code) :
    (a.step d wf dist fr h ext tr code).code = code := rfl
omit m n in
@[simp] theorem Machine.next_m (a : Machine s) (d : ConeDag s.inputs (a.m + 1))
    (wf : WfDag d) (dist : DistinctInputs d) (fr : ∀ i, a.m + 1 ≤ i → FreshInputs d i = true)
    (ext : ∀ env i, i < a.m → witnessOfDag d env i = witnessOfDag a.dag env i)
    (t : Token s d) (var : t.w.expr = LinExpr.var (a.m + 1) a.m) (code : Code) :
    (a.next d wf dist fr ext t var code).m = a.m + 1 := rfl
omit m n in
@[simp] theorem Machine.next_code (a : Machine s) (d : ConeDag s.inputs (a.m + 1))
    (wf : WfDag d) (dist : DistinctInputs d) (fr : ∀ i, a.m + 1 ≤ i → FreshInputs d i = true)
    (ext : ∀ env i, i < a.m → witnessOfDag d env i = witnessOfDag a.dag env i)
    (t : Token s d) (var : t.w.expr = LinExpr.var (a.m + 1) a.m) (code : Code) :
    (a.next d wf dist fr ext t var code).code = code := rfl
omit s m n in
@[simp] theorem Code.emit_ops_size (c : Code) (op : Op) :
    (c.emit op).ops.size = c.ops.size + 1 := by simp [Code.emit]

theorem codeInvariant_save {a : Machine s} (ha : CodeInvariant a) (t : Token s a.dag)
    (hvid : ValidWireId s a.m a.code t.id)
    (hev : ∀ w : Vec, evalCodeWire s.inputs s.slots a.code s.sample w t.id = t.w.expr.eval w) :
    CodeInvariant (a.save t) := by
  refine ⟨ha.1, ?_, ha.2.2.1, ha.2.2.2.1, ha.2.2.2.2.1, ha.2.2.2.2.2⟩
  intro cell hcell
  change cell ∈ (a.cells.push ⟨a.m, t.w, t.id, t.v, t.eq⟩).toList at hcell
  rw [Array.toList_push, List.mem_append, List.mem_singleton] at hcell
  rcases hcell with hprev | rfl
  · exact ha.2.1 cell hprev
  · exact ⟨hvid, hev⟩

theorem codeInvariant_step {a : Machine s} (ha : CodeInvariant a)
    (d : ConeDag s.inputs n) (wf : WfDag d) (dist : DistinctInputs d)
    (fr : ∀ i, n ≤ i → FreshInputs d i = true) (h : a.m ≤ n)
    (ext : ∀ env i, i < a.m → witnessOfDag d env i = witnessOfDag a.dag env i)
    (tr : Trace s d) (code : Code)
    (hn_slots : n ≤ s.slots)
    (hc_sz : a.code.ops.size ≤ code.ops.size)
    (hstab : ∀ id, id < s.temp a.code → ∀ w : Vec,
      evalCodeWire s.inputs s.slots code s.sample w id =
      evalCodeWire s.inputs s.slots a.code s.sample w id)
    (hrows_vid : ∀ r ∈ code.rows.toList, ValidWireId s n code r)
    (houts_vid : ∀ o ∈ code.outputs.toList, ValidWireId s n code o)
    (hrows_ev : ∀ w : Vec,
      code.rows.toList.map (evalCodeWire s.inputs s.slots code s.sample w) =
      (compileDagRows d).map (fun row => row.eval w))
    (hfresh_env : ∀ k, FreshInputs d k = false →
      k < n ∧ ∀ w : Vec, envOfInputSlots d w k = (w k == 1)) :
    CodeInvariant (a.step d wf dist fr h ext tr code) := by
  refine ⟨hn_slots, ?_, hrows_vid, houts_vid, hrows_ev, hfresh_env⟩
  intro cell hcell
  change cell ∈ a.cells.toList at hcell
  obtain ⟨hvid, hev⟩ := ha.2.1 cell hcell
  refine ⟨hvid.mono h hc_sz, fun w => ?_⟩
  change evalCodeWire s.inputs s.slots code s.sample w cell.id = cell.wire.expr.eval w
  rw [hstab cell.id (hvid.lt_temp ha.1) w, hev w]

theorem codeInvariant_start (s : Shape) : CodeInvariant (start s) := by
  refine ⟨Nat.zero_le _, ?_, ?_, ?_, ?_, ?_⟩
  · intro c hc; simp [start] at hc
  · intro r hr; simp [start] at hr
  · intro o ho; simp [start] at ho
  · intro w; rfl
  · intro k hk; simp [start, FreshInputs] at hk

theorem codeInvariant_literal (b : Bool) {a : Machine s} (ha : CodeInvariant a) :
    CodeInvariant (literal b a).2 ∧ (literal b a).2.m = a.m := by
  refine ⟨codeInvariant_save ha (lit a.dag b.toNat b)
    (Or.inl (by cases b <;> simp [lit, Shape.wire] <;> omega)) (fun w => ?_), rfl⟩
  cases b <;> simp [lit, BoolWire.const, LinExpr.eval_const, boolToInt,
    evalCodeWire_zero, evalCodeWire_one]

theorem codeInvariant_publicBit {i : Nat} (hi : i < s.inputs) {a : Machine s} (ha : CodeInvariant a) :
    CodeInvariant (publicBit i a).2 ∧ (publicBit i a).2.m = a.m := by
  refine ⟨codeInvariant_save ha (lit a.dag (2 + i) (s.sample i))
    (Or.inl (by simp [lit, Shape.wire]; omega)) (fun w => ?_), rfl⟩
  dsimp only [lit, BoolWire.const]
  rw [LinExpr.eval_const, evalCodeWire_pub s.inputs s.slots a.code s.sample w i hi]

private theorem map_weakenRows_eval {M : Nat} (k : Nat) (rows : List (LinExpr M)) (w : Vec) :
    (weakenRows k rows).map (fun r => r.eval w) = rows.map (fun r => r.eval w) := by
  unfold weakenRows
  rw [List.map_map]
  apply List.map_congr_left
  intro r _; exact LinExpr.eval_weaken k r w

theorem codeInvariant_input {a : Machine s} (ha : CodeInvariant a) (hm : a.m < s.slots) :
    CodeInvariant (input a).2 ∧ (input a).2.m = a.m + 1 := by
  dsimp only [input, Machine.next]
  refine ⟨?_, rfl⟩
  apply codeInvariant_save
  · apply codeInvariant_step ha
    · omega
    · exact Nat.le_refl _
    · intro _ _ _; rfl
    · intro r hr
      change r ∈ (a.code.rows.push (s.wire a.m)).toList at hr
      rw [Array.toList_push, List.mem_append, List.mem_singleton] at hr
      rcases hr with hprev | rfl
      · exact (ha.2.2.1 r hprev).mono (by omega) (Nat.le_refl _)
      · exact Or.inl (by simp [Shape.wire])
    · intro o ho; exact (ha.2.2.2.1 o ho).mono (by omega) (Nat.le_refl _)
    · intro w
      change (a.code.rows.push (s.wire a.m)).toList.map (evalCodeWire s.inputs s.slots a.code s.sample w) = _
      rw [Array.toList_push, List.map_append, List.map, ha.2.2.2.2.1 w,
        evalCodeWire_wire s a.code w a.m hm]
      simp [compileDagRows, map_weakenRows_eval, LinExpr.eval_var (a.m + 1) a.m (by omega)]
    · intro k hk
      simp only [FreshInputs] at hk
      by_cases hkm : k = a.m
      · subst hkm; exact ⟨by omega, fun w => by simp [envOfInputSlots]⟩
      · simp only [hkm, ↓reduceIte] at hk
        obtain ⟨hlt, henv⟩ := ha.2.2.2.2.2 k hk
        exact ⟨by omega, fun w => by simp [envOfInputSlots, hkm, henv w]⟩
  · exact Or.inl (by dsimp [Machine.step, Shape.wire]; omega)
  · intro w
    change evalCodeWire s.inputs s.slots a.code s.sample w (s.wire a.m) =
      (inputBitWire (numIn := s.inputs) a.m).expr.eval w
    rw [evalCodeWire_wire s a.code w a.m hm]
    simp [inputBitWire, LinExpr.eval_var (a.m + 1) a.m (by omega)]

theorem codeInvariant_complement (i : Ref) {a : Machine s} (ha : CodeInvariant a) :
    CodeInvariant (complement i a).2 ∧ (complement i a).2.m = a.m := by
  obtain ⟨hx_vid, hx_ev⟩ := read_code_sound ha i
  let op := [((1 : Nat), (1 : Int)), ((a.read i).id, -1)]
  let code' := a.code.emit op
  have hc_sz : a.code.ops.size ≤ code'.ops.size := by simp [code', Code.emit]
  refine ⟨⟨ha.1, ?_, ?_, ?_, ?_, ha.2.2.2.2.2⟩, rfl⟩
  · intro cell hcell
    change cell ∈ (a.cells.push ⟨a.m, (a.read i).w.vnot, s.temp a.code, !(a.read i).v, _⟩).toList at hcell
    rw [Array.toList_push, List.mem_append, List.mem_singleton] at hcell
    rcases hcell with hprev | rfl
    · obtain ⟨hvid, hev⟩ := ha.2.1 cell hprev
      refine ⟨hvid.mono (Nat.le_refl _) hc_sz, fun w => ?_⟩
      change evalCodeWire s.inputs s.slots code' s.sample w cell.id = _
      rw [evalCodeWire_emit_lt s a.code op s.sample w cell.id (hvid.lt_temp ha.1), hev w]
    · refine ⟨Or.inr ⟨by simp [Shape.wire, Shape.temp], by simp [complement, Shape.temp]⟩, fun w => ?_⟩
      change evalCodeWire s.inputs s.slots code' s.sample w (s.temp a.code) =
        (a.read i).w.vnot.expr.eval w
      rw [evalCodeWire_emit_self]
      simp only [op, evalOpTerm, evalCodeWire_one, hx_ev w, BoolWire.vnot, LinExpr.eval_vnot]
      omega
  · intro r hr; exact (ha.2.2.1 r hr).mono (Nat.le_refl _) hc_sz
  · intro o ho; exact (ha.2.2.2.1 o ho).mono (Nat.le_refl _) hc_sz
  · intro w
    change a.code.rows.toList.map (evalCodeWire s.inputs s.slots code' s.sample w) =
      (compileDagRows a.dag).map (fun row => row.eval w)
    have hmap : a.code.rows.toList.map (evalCodeWire s.inputs s.slots code' s.sample w) =
        a.code.rows.toList.map (evalCodeWire s.inputs s.slots a.code s.sample w) := by
      apply List.map_congr_left
      intro r hr
      exact evalCodeWire_emit_lt s a.code op s.sample w r ((ha.2.2.1 r hr).lt_temp ha.1)
    rw [hmap, ha.2.2.2.2.1 w]

theorem codeInvariant_fa (i j k : Ref) {a : Machine s} (ha : CodeInvariant a) (hm : a.m < s.slots) :
    CodeInvariant (fa i j k a).2 ∧ (fa i j k a).2.m = a.m + 1 := by
  obtain ⟨hx_vid, hx_ev⟩ := read_code_sound ha i
  obtain ⟨hy_vid, hy_ev⟩ := read_code_sound ha j
  obtain ⟨hz_vid, hz_ev⟩ := read_code_sound ha k
  let x := a.read i; let y := a.read j; let z := a.read k
  let op := [(x.id, (1 : Int)), (y.id, 1), (z.id, 1), (s.wire a.m, -2)]
  let code1 := a.code.emit op
  let code2 : Code := { code1 with rows := code1.rows.push (s.temp a.code) }
  have hc_sz : a.code.ops.size ≤ code2.ops.size := by simp [code2, code1, Code.emit]
  have hr_ev : ∀ w, evalCodeWire s.inputs s.slots code1 s.sample w (s.temp a.code) =
      (fullAdderVirtualSumWire x.w y.w z.w).expr.eval w := by
    intro w
    rw [evalCodeWire_emit_self]
    simp only [op, x, y, z, evalOpTerm, hx_ev w, hy_ev w, hz_ev w,
      evalCodeWire_wire s a.code w a.m hm,
      fullAdderVirtualSumWire, LinExpr.eval_comb, LinExpr.eval_weaken,
      LinExpr.eval_var (a.m + 1) a.m (by omega)]
    omega
  dsimp only [fa, Machine.next]
  refine ⟨?_, rfl⟩
  apply codeInvariant_save
  · apply codeInvariant_save
    · apply codeInvariant_step ha
      · omega
      · exact hc_sz
      · intro id hid w
        exact evalCodeWire_emit_lt s a.code op s.sample w id hid
      · intro r hr
        change r ∈ (a.code.rows.push (s.temp a.code)).toList at hr
        rw [Array.toList_push, List.mem_append, List.mem_singleton] at hr
        rcases hr with hprev | rfl
        · exact (ha.2.2.1 r hprev).mono (by omega) hc_sz
        · exact Or.inr ⟨by simp [Shape.wire, Shape.temp], by simp [Code.emit, Shape.temp]⟩
      · intro o ho; exact (ha.2.2.2.1 o ho).mono (by omega) hc_sz
      · intro w
        change (a.code.rows.push (s.temp a.code)).toList.map (evalCodeWire s.inputs s.slots code1 s.sample w) = _
        rw [Array.toList_push, List.map_append, List.map]
        have hmap : a.code.rows.toList.map (evalCodeWire s.inputs s.slots code1 s.sample w) =
            a.code.rows.toList.map (evalCodeWire s.inputs s.slots a.code s.sample w) := by
          apply List.map_congr_left
          intro r hr
          exact evalCodeWire_emit_lt s a.code op s.sample w r ((ha.2.2.1 r hr).lt_temp ha.1)
        rw [hmap, ha.2.2.2.2.1 w, hr_ev w]
        simp [x, y, z, compileDagRows, map_weakenRows_eval]
      · intro idx hk
        obtain ⟨hlt, henv⟩ := ha.2.2.2.2.2 idx hk
        exact ⟨by omega, henv⟩
    · exact Or.inl (by dsimp [Machine.step, Shape.wire]; omega)
    · intro w
      change evalCodeWire s.inputs s.slots code1 s.sample w (s.wire a.m) =
        (fullAdderCarryWire x.w y.w z.w).expr.eval w
      rw [evalCodeWire_wire s code1 w a.m hm]
      simp [fullAdderCarryWire, LinExpr.eval_var (a.m + 1) a.m (by omega)]
  · exact Or.inr (by dsimp [Machine.save, Machine.step, Code.emit, Shape.wire, Shape.temp]; simp)
  · intro w; exact hr_ev w

theorem codeInvariant_skip (i j k l o q r : Ref) {a : Machine s} (ha : CodeInvariant a)
    (hm : a.m + 1 < s.slots) :
    CodeInvariant (skip i j k l o q r a).2 ∧ (skip i j k l o q r a).2.m = a.m + 2 := by
  obtain ⟨h1_vid, h1_ev⟩ := read_code_sound ha i
  obtain ⟨h2_vid, h2_ev⟩ := read_code_sound ha j
  obtain ⟨h3_vid, h3_ev⟩ := read_code_sound ha k
  obtain ⟨h4_vid, h4_ev⟩ := read_code_sound ha l
  obtain ⟨h5_vid, h5_ev⟩ := read_code_sound ha o
  obtain ⟨h6_vid, h6_ev⟩ := read_code_sound ha q
  obtain ⟨h7_vid, h7_ev⟩ := read_code_sound ha r
  let x := a.read i; let y := a.read j; let z := a.read k; let w0 := a.read l
  let v := a.read o; let f := a.read q; let g := a.read r
  let op := [(x.id, (1 : Int)), (y.id, 1), (z.id, 1), (w0.id, 1), (v.id, 1), (f.id, 1), (g.id, 1),
    (s.wire a.m, -2), (s.wire (a.m + 1), -4)]
  let code1 := a.code.emit op
  let code2 : Code := { code1 with rows := (code1.rows.push (s.wire a.m)).push (s.temp a.code) }
  have hc_sz : a.code.ops.size ≤ code2.ops.size := by simp [code2, code1, Code.emit]
  have hunit_ev : ∀ w, evalCodeWire s.inputs s.slots code1 s.sample w (s.temp a.code) =
      (skipAdder7VirtualUnitWire x.w y.w z.w w0.w v.w f.w g.w).expr.eval w := by
    intro w
    rw [evalCodeWire_emit_self]
    simp only [op, x, y, z, w0, v, f, g, evalOpTerm, h1_ev w, h2_ev w, h3_ev w, h4_ev w, h5_ev w, h6_ev w, h7_ev w,
      evalCodeWire_wire s a.code w a.m (by omega),
      evalCodeWire_wire s a.code w (a.m + 1) hm,
      skipAdder7VirtualUnitWire, LinExpr.eval_comb, eval_sum7LinExpr,
      LinExpr.eval_var (a.m + 2) a.m (by omega), LinExpr.eval_var (a.m + 2) (a.m + 1) (by omega)]
    omega
  dsimp only [skip]
  refine ⟨?_, rfl⟩
  apply codeInvariant_save
  · apply codeInvariant_save
    · apply codeInvariant_save
      · apply codeInvariant_step ha
        · omega
        · exact hc_sz
        · intro id hid w
          exact evalCodeWire_emit_lt s a.code op s.sample w id hid
        · intro r0 hr0
          change r0 ∈ ((a.code.rows.push (s.wire a.m)).push (s.temp a.code)).toList at hr0
          rw [Array.toList_push, Array.toList_push, List.mem_append, List.mem_append,
            List.mem_singleton, List.mem_singleton] at hr0
          rcases hr0 with (hprev | rfl) | rfl
          · exact (ha.2.2.1 r0 hprev).mono (by omega) hc_sz
          · exact Or.inl (by simp [Shape.wire])
          · exact Or.inr ⟨by simp [Shape.wire, Shape.temp], by simp [Shape.temp]⟩
        · intro o0 ho0; exact (ha.2.2.2.1 o0 ho0).mono (by omega) hc_sz
        · intro w
          change ((a.code.rows.push (s.wire a.m)).push (s.temp a.code)).toList.map
              (evalCodeWire s.inputs s.slots code1 s.sample w) = _
          rw [Array.toList_push, Array.toList_push, List.map_append, List.map_append]
          simp only [List.map]
          have hmap : a.code.rows.toList.map (evalCodeWire s.inputs s.slots code1 s.sample w) =
              a.code.rows.toList.map (evalCodeWire s.inputs s.slots a.code s.sample w) := by
            apply List.map_congr_left
            intro r0 hr0
            exact evalCodeWire_emit_lt s a.code op s.sample w r0 ((ha.2.2.1 r0 hr0).lt_temp ha.1)
          rw [hmap, ha.2.2.2.2.1 w, evalCodeWire_wire s code1 w a.m (by omega),
            hunit_ev w, compileDagRows, List.map_append, map_weakenRows_eval]
          simp [x, y, z, w0, v, f, g, LinExpr.eval_var (a.m + 2) a.m (by omega)]
        · intro idx hk
          obtain ⟨hlt, henv⟩ := ha.2.2.2.2.2 idx hk
          exact ⟨by omega, henv⟩
      · exact Or.inl (by dsimp [Machine.step, Shape.wire]; omega)
      · intro w
        change evalCodeWire s.inputs s.slots code1 s.sample w (s.wire a.m) =
          (skipAdder7LowCarryWire x.w y.w z.w w0.w v.w f.w g.w).expr.eval w
        rw [evalCodeWire_wire s code1 w a.m (by omega)]
        simp [skipAdder7LowCarryWire, LinExpr.eval_var (a.m + 2) a.m (by omega)]
    · exact Or.inl (by dsimp [Machine.save, Machine.step, Shape.wire]; omega)
    · intro w
      change evalCodeWire s.inputs s.slots code1 s.sample w (s.wire (a.m + 1)) =
        (skipAdder7HighCarryWire x.w y.w z.w w0.w v.w f.w g.w).expr.eval w
      rw [evalCodeWire_wire s code1 w (a.m + 1) hm]
      simp [skipAdder7HighCarryWire, LinExpr.eval_var (a.m + 2) (a.m + 1) (by omega)]
  · exact Or.inr (by dsimp [Machine.save, Machine.step, Code.emit, Shape.wire, Shape.temp]; simp)
  · intro w; exact hunit_ev w

theorem codeInvariant_choose (i j k : Ref) {a : Machine s} (ha : CodeInvariant a)
    (hm : a.m + 1 < s.slots) :
    CodeInvariant (choose i j k a).2 ∧ (choose i j k a).2.m = a.m + 2 := by
  obtain ⟨he_vid, he_ev⟩ := read_code_sound ha i
  obtain ⟨hf_vid, hf_ev⟩ := read_code_sound ha j
  obtain ⟨hg_vid, hg_ev⟩ := read_code_sound ha k
  let e := a.read i; let f := a.read j; let g := a.read k
  let op1 := [(e.id, (1 : Int)), (f.id, 1), (s.wire a.m, -2)]
  let code1 := a.code.emit op1
  let code1r : Code := { code1 with rows := code1.rows.push (s.temp a.code) }
  have hc_sz1 : a.code.ops.size ≤ code1r.ops.size := by simp [code1r, code1, Code.emit]
  have hu_ev1 : ∀ w, evalCodeWire s.inputs s.slots code1 s.sample w (s.temp a.code) =
      (andVirtualXorWire e.w f.w).expr.eval w := by
    intro w
    rw [evalCodeWire_emit_self]
    simp only [op1, e, f, evalOpTerm, he_ev w, hf_ev w, evalCodeWire_wire s a.code w a.m (by omega),
      andVirtualXorWire, LinExpr.eval_comb, LinExpr.eval_weaken,
      LinExpr.eval_var (a.m + 1) a.m (by omega)]
    omega
  -- Stage 1: `b`:
  let b := a.next (a.dag.andGate e.w f.w) ⟨a.wf, e.ok, f.ok⟩ a.dist
      (fun l h => a.fresh l (by omega)) (by intro env l h; simp [witnessOfDag, h])
      ⟨andOutWire e.w f.w, s.wire a.m, e.v && f.v, wireSoundFor_andOutWire _ _ _,
        by simp only [andOutWire, e.eq, f.eq]⟩ rfl code1r
  have hb : CodeInvariant b := by as_aux_lemma =>
    dsimp only [b, Machine.next]
    apply codeInvariant_save
    · apply codeInvariant_step ha
      · omega
      · exact hc_sz1
      · intro id hid w; exact evalCodeWire_emit_lt s a.code op1 s.sample w id hid
      · intro r0 hr0
        change r0 ∈ (a.code.rows.push (s.temp a.code)).toList at hr0
        rw [Array.toList_push, List.mem_append, List.mem_singleton] at hr0
        rcases hr0 with hprev | rfl
        · exact (ha.2.2.1 r0 hprev).mono (by omega) hc_sz1
        · exact Or.inr (by dsimp [code1r, code1, Code.emit, Shape.wire, Shape.temp]; simp)
      · intro o0 ho0; exact (ha.2.2.2.1 o0 ho0).mono (by omega) hc_sz1
      · intro w
        change (a.code.rows.push (s.temp a.code)).toList.map (evalCodeWire s.inputs s.slots code1 s.sample w) = _
        rw [Array.toList_push, List.map_append, List.map]
        have hmap : a.code.rows.toList.map (evalCodeWire s.inputs s.slots code1 s.sample w) =
            a.code.rows.toList.map (evalCodeWire s.inputs s.slots a.code s.sample w) := by
          apply List.map_congr_left
          intro r0 hr0
          exact evalCodeWire_emit_lt s a.code op1 s.sample w r0 ((ha.2.2.1 r0 hr0).lt_temp ha.1)
        rw [hmap, ha.2.2.2.2.1 w, hu_ev1 w]
        simp [compileDagRows, map_weakenRows_eval]
      · intro idx hk
        obtain ⟨hlt, henv⟩ := ha.2.2.2.2.2 idx hk
        exact ⟨by omega, henv⟩
    · exact Or.inl (by dsimp [Machine.step, Shape.wire]; omega)
    · intro w
      change evalCodeWire s.inputs s.slots code1 s.sample w (s.wire a.m) = (andOutWire e.w f.w).expr.eval w
      rw [evalCodeWire_wire s code1 w a.m (by omega)]
      simp [andOutWire, LinExpr.eval_var (a.m + 1) a.m (by omega)]
  -- Stage 2: `c`:
  let op2 := [(1, (1 : Int)), (e.id, -1)]
  let code2 := b.code.emit op2
  let neg := s.temp code1
  let v := s.temp code2
  let op3 := [(neg, (1 : Int)), (g.id, 1), (s.wire (a.m + 1), -2)]
  let code3 := code2.emit op3
  let code3r : Code := { code3 with rows := code3.rows.push v }
  have hb_code : b.code = code1r := rfl
  have hb_m : b.m = a.m + 1 := rfl
  have hc_sz23 : b.code.ops.size ≤ code3r.ops.size := by
    dsimp [b, Machine.next, Machine.save, Machine.step, code3r, code3, code2, code1r, code1, Code.emit]
    simp
  have hstab13 : ∀ id, id < s.temp b.code → ∀ w : Vec,
      evalCodeWire s.inputs s.slots code3r s.sample w id =
      evalCodeWire s.inputs s.slots b.code s.sample w id := by
    intro id hid w
    change evalCodeWire s.inputs s.slots (code2.emit op3) s.sample w id = _
    rw [evalCodeWire_emit_lt s code2 op3 s.sample w id
      (by dsimp [b, Machine.next, Machine.save, Machine.step, code2, code1r, code1, Code.emit, Shape.temp] at hid ⊢; simp at hid ⊢; omega)]
    exact evalCodeWire_emit_lt s b.code op2 s.sample w id hid
  have hv_ev : ∀ w, evalCodeWire s.inputs s.slots code3 s.sample w v =
      (andVirtualXorWire (e.w.weaken 1).vnot (g.w.weaken 1)).expr.eval w := by
    intro w
    change evalCodeWire s.inputs s.slots (code2.emit op3) s.sample w (s.temp code2) = _
    rw [evalCodeWire_emit_self]
    have hneg : evalCodeWire s.inputs s.slots code2 s.sample w neg = 1 - e.w.expr.eval w := by
      change evalCodeWire s.inputs s.slots (code1r.emit op2) s.sample w (s.temp code1r) = _
      rw [evalCodeWire_emit_self]
      have he1 : evalCodeWire s.inputs s.slots code1r s.sample w e.id = e.w.expr.eval w := by
        change evalCodeWire s.inputs s.slots code1 s.sample w e.id = _
        rw [evalCodeWire_emit_lt s a.code op1 s.sample w e.id (he_vid.lt_temp ha.1), he_ev w]
      simp only [op2, e, evalOpTerm, evalCodeWire_one, he1]; omega
    have hg2 : evalCodeWire s.inputs s.slots code2 s.sample w g.id = g.w.expr.eval w := by
      change evalCodeWire s.inputs s.slots (code1r.emit op2) s.sample w g.id = _
      rw [evalCodeWire_emit_lt s code1r op2 s.sample w g.id
        (by have := hg_vid.lt_temp ha.1; dsimp [g, code1r, code1, Code.emit, Shape.temp] at *; simp at *; omega)]
      change evalCodeWire s.inputs s.slots code1 s.sample w g.id = _
      rw [evalCodeWire_emit_lt s a.code op1 s.sample w g.id (hg_vid.lt_temp ha.1), hg_ev w]
    simp only [op3, g, evalOpTerm, hneg, hg2, evalCodeWire_wire s code2 w (a.m + 1) hm,
      andVirtualXorWire, BoolWire.vnot, BoolWire.weaken, LinExpr.eval_comb,
      LinExpr.eval_weaken, LinExpr.eval_vnot, LinExpr.eval_var (a.m + 1 + 1) (a.m + 1) (by omega)]
    omega
  let c := b.next ((a.dag.andGate e.w f.w).andGate (e.w.weaken 1).vnot (g.w.weaken 1))
      ⟨b.wf, wireSoundFor_vnot (wireSoundFor_weaken_andGate _ _ _ e.ok),
        wireSoundFor_weaken_andGate _ _ _ g.ok⟩ b.dist (fun l h => b.fresh l (by omega))
      (by intro env l h; change witnessOfDag (.andGate _ _ _) env l = witnessOfDag (a.dag.andGate e.w f.w) env l;
          have hl : l < a.m + 1 := h; simp [witnessOfDag, hl])
      ⟨andOutWire (e.w.weaken 1).vnot (g.w.weaken 1), s.wire (a.m + 1), (!e.v) && g.v,
        wireSoundFor_andOutWire _ _ _,
        by simp only [andOutWire, BoolWire.vnot, BoolWire.weaken, e.eq, g.eq]⟩ rfl code3r
  have hc : CodeInvariant c := by as_aux_lemma =>
    dsimp only [c, Machine.next]
    apply codeInvariant_save
    · apply codeInvariant_step hb
      · dsimp [b, Machine.next, Machine.save, Machine.step]; omega
      · exact hc_sz23
      · exact hstab13
      · intro r0 hr0
        change r0 ∈ (b.code.rows.push v).toList at hr0
        rw [Array.toList_push, List.mem_append, List.mem_singleton] at hr0
        rcases hr0 with hprev | rfl
        · exact (hb.2.2.1 r0 hprev).mono (by dsimp [b, Machine.next, Machine.save, Machine.step]; omega) hc_sz23
        · exact Or.inr (by dsimp [v, code3r, code3, code2, b, Machine.next, Machine.save, Machine.step, code1r, code1, Code.emit, Shape.wire, Shape.temp]; simp)
      · intro o0 ho0; exact (hb.2.2.2.1 o0 ho0).mono (by dsimp [b, Machine.next, Machine.save, Machine.step]; omega) hc_sz23
      · intro w
        change (b.code.rows.push v).toList.map (evalCodeWire s.inputs s.slots code3r s.sample w) =
          (compileDagRows ((a.dag.andGate e.w f.w).andGate (e.w.weaken 1).vnot (g.w.weaken 1))).map (fun row => row.eval w)
        rw [Array.toList_push, List.map_append, List.map]
        have hmap : b.code.rows.toList.map (evalCodeWire s.inputs s.slots code3r s.sample w) =
            b.code.rows.toList.map (evalCodeWire s.inputs s.slots b.code s.sample w) := by
          apply List.map_congr_left
          intro r0 hr0
          exact hstab13 r0 ((hb.2.2.1 r0 hr0).lt_temp hb.1) w
        have hb_rows : b.code.rows.toList.map (evalCodeWire s.inputs s.slots b.code s.sample w) =
            (compileDagRows (a.dag.andGate e.w f.w)).map (fun row => row.eval w) := hb.2.2.2.2.1 w
        rw [hmap, hb_rows]
        change _ ++ [evalCodeWire s.inputs s.slots code3 s.sample w v] = _
        rw [hv_ev w]
        simp [compileDagRows, map_weakenRows_eval]
      · intro idx hk
        obtain ⟨hlt, henv⟩ := hb.2.2.2.2.2 idx hk
        exact ⟨by dsimp [b, Machine.next, Machine.save, Machine.step] at hlt; omega, henv⟩
    · exact Or.inl (by dsimp [Machine.step, b, Machine.next, Machine.save, Shape.wire]; omega)
    · intro w
      change evalCodeWire s.inputs s.slots code3 s.sample w (s.wire (a.m + 1)) =
        (andOutWire (e.w.weaken 1).vnot (g.w.weaken 1)).expr.eval w
      rw [evalCodeWire_wire s code3 w (a.m + 1) hm]
      simp [andOutWire, LinExpr.eval_var (a.m + 1 + 1) (a.m + 1) (by omega)]
  -- Stage 3: save `merged` and emit `[(p.id, 1), (t.id, 1)]`:
  let op4 := [(s.wire a.m, (1 : Int)), (s.wire (a.m + 1), 1)]
  let code4 := c.code.emit op4
  have hc_code : c.code = code3r := rfl
  have hc_sz4 : c.code.ops.size ≤ code4.ops.size := by simp [code4]
  dsimp only [choose]
  refine ⟨⟨hc.1, ?_, ?_, ?_, ?_, hc.2.2.2.2.2⟩, rfl⟩
  · intro cell hcell
    change cell ∈ (c.cells.push _).toList at hcell
    rw [Array.toList_push, List.mem_append, List.mem_singleton] at hcell
    rcases hcell with hprev | rfl
    · obtain ⟨hvid, hev⟩ := hc.2.1 cell hprev
      refine ⟨hvid.mono (Nat.le_refl _) hc_sz4, fun w => ?_⟩
      change evalCodeWire s.inputs s.slots code4 s.sample w cell.id = _
      rw [evalCodeWire_emit_lt s c.code op4 s.sample w cell.id (hvid.lt_temp hc.1), hev w]
    · refine ⟨Or.inr (by dsimp [code4, c, b, Machine.next, Machine.save, Machine.step, code3r, code3, code2, code1r, code1, Code.emit, Shape.wire, Shape.temp]; simp), fun w => ?_⟩
      change evalCodeWire s.inputs s.slots (c.code.emit op4) s.sample w (s.temp c.code) =
        (LinExpr.comb 1 ((andOutWire e.w f.w).weaken 1).expr 1
          (andOutWire (e.w.weaken 1).vnot (g.w.weaken 1)).expr 0).eval w
      rw [evalCodeWire_emit_self]
      simp only [op4, evalOpTerm, evalCodeWire_wire s c.code w a.m (by omega),
        evalCodeWire_wire s c.code w (a.m + 1) hm,
        andOutWire, BoolWire.weaken, LinExpr.eval_comb, LinExpr.eval_weaken,
        LinExpr.eval_var (a.m + 1) a.m (by omega), LinExpr.eval_var (a.m + 1 + 1) (a.m + 1) (by omega)]
      omega
  · intro r0 hr0; exact (hc.2.2.1 r0 hr0).mono (Nat.le_refl _) hc_sz4
  · intro o0 ho0; exact (hc.2.2.2.1 o0 ho0).mono (Nat.le_refl _) hc_sz4
  · intro w
    change c.code.rows.toList.map (evalCodeWire s.inputs s.slots code4 s.sample w) =
      (compileDagRows c.dag).map (fun row => row.eval w)
    have hmap : c.code.rows.toList.map (evalCodeWire s.inputs s.slots code4 s.sample w) =
        c.code.rows.toList.map (evalCodeWire s.inputs s.slots c.code s.sample w) := by
      apply List.map_congr_left
      intro r0 hr0
      exact evalCodeWire_emit_lt s c.code op4 s.sample w r0 ((hc.2.2.1 r0 hr0).lt_temp hc.1)
    rw [hmap, hc.2.2.2.2.1 w]

theorem codeInvariant_output (i : Ref) {a : Machine s} (ha : CodeInvariant a) :
    CodeInvariant (output i a).2 ∧ (output i a).2.m = a.m := by
  obtain ⟨hx_vid, _⟩ := read_code_sound ha i
  refine ⟨⟨ha.1, ha.2.1, ha.2.2.1, ?_, ha.2.2.2.2.1, ha.2.2.2.2.2⟩, rfl⟩
  intro o ho
  change o ∈ (a.code.outputs.push (a.read i).id).toList at ho
  rw [Array.toList_push, List.mem_append, List.mem_singleton] at ho
  rcases ho with hprev | rfl
  · exact ha.2.2.2.1 o hprev
  · exact hx_vid

private theorem boolToInt_inj_eq {b1 b2 : Bool} (h : boolToInt b1 = boolToInt b2) : b1 = b2 := by
  cases b1 <;> cases b2 <;> first | rfl | cases h

private theorem wire_sem_eq {inputs m : Nat} {d : ConeDag inputs m}
    {p q : Nat → Bool} {x : BoolWire m inputs}
    (eq : witnessOfDag d p = witnessOfDag d q) (h : WireSoundFor d x) : x.sem p = x.sem q := by
  apply boolToInt_inj_eq
  rw [← h p (witnessOfDag d p) (fun _ _ => rfl),eq,h q _ (fun _ _ => rfl)]

/-- Environments agreeing at the input nodes give identical witnesses and
assertion results, including the unused zero tail of the witness. -/
private theorem dag_congr {inputs m : Nat} {p q : Nat → Bool} (d : ConeDag inputs m)
    (wf : WfDag d) (agree : ∀ i, FreshInputs d i = false → p i = q i) :
    witnessOfDag d p = witnessOfDag d q ∧ evalDag d p = evalDag d q := by
  induction d with
  | empty => exact ⟨rfl,rfl⟩
  | inputBit prev i ih =>
    have hp := ih wf (fun k hk => agree k (by unfold FreshInputs; by_cases h : k = i <;> simp [h,hk]))
    exact ⟨by simp only [witnessOfDag,hp.1,agree i (by simp [FreshInputs])],hp.2⟩
  | virtualNot prev _ ih => exact ih wf.1 agree
  | virtualAffine prev _ ih => exact ih wf agree
  | andGate prev _ _ ih =>
    obtain ⟨wf,h1,h2⟩ := wf
    have hp := ih wf agree
    exact ⟨by simp only [witnessOfDag,hp.1,wire_sem_eq hp.1 h1,wire_sem_eq hp.1 h2],hp.2⟩
  | fullAdder prev _ _ _ ih =>
    obtain ⟨wf,h1,h2,h3⟩ := wf
    have hp := ih wf agree
    exact ⟨by simp only [witnessOfDag,hp.1,wire_sem_eq hp.1 h1,wire_sem_eq hp.1 h2,
      wire_sem_eq hp.1 h3],hp.2⟩
  | skipAdder5 prev _ _ _ _ _ ih =>
    obtain ⟨wf,h1,h2,h3,h4,h5⟩ := wf
    have hp := ih wf agree
    exact ⟨by simp only [witnessOfDag,hp.1,wire_sem_eq hp.1 h1,wire_sem_eq hp.1 h2,
      wire_sem_eq hp.1 h3,wire_sem_eq hp.1 h4,wire_sem_eq hp.1 h5],hp.2⟩
  | skipAdder7 prev _ _ _ _ _ _ _ ih =>
    obtain ⟨wf,h1,h2,h3,h4,h5,h6,h7⟩ := wf
    have hp := ih wf agree
    exact ⟨by simp only [witnessOfDag,hp.1,wire_sem_eq hp.1 h1,wire_sem_eq hp.1 h2,
      wire_sem_eq hp.1 h3,wire_sem_eq hp.1 h4,wire_sem_eq hp.1 h5,
      wire_sem_eq hp.1 h6,wire_sem_eq hp.1 h7],hp.2⟩
  | publicAssertEq prev _ _ ih =>
    have hp := ih wf agree
    exact ⟨hp.1,by simp only [evalDag,hp.1,hp.2]⟩
  | publicPinBit prev _ _ ih =>
    have hp := ih wf.1 agree
    exact ⟨hp.1,by simp only [evalDag,hp.2,wire_sem_eq hp.1 wf.2]⟩

/-- **Main Bridge Theorem (`machine_code_compileDag_sound_over_Z`)**:
    For ANY `Machine s` satisfying `CodeInvariant a` (and `∀ k, FreshInputs a.dag k = false → k < s.ties`)
    and ANY integer vector `w : Vec` (`ℤ^M`, including arbitrary negative cheating integers!):
    if every row `r ∈ a.code.rows` evaluates to `0` or `1` under `evalCodeWire` AND every input tie
    `j < s.ties` satisfies `w j = boolToInt (s.sample j)`, then:
    1. Every witness slot `i < a.m` is strictly Boolean and equals `witnessOfDag a.dag s.sample i`,
    2. `evalDag a.dag s.sample = true`, and
    3. Every wire ref `ref : Ref` evaluates under `a.code` on `w` to `boolToInt (a.read ref).v`! -/
theorem machine_code_compileDag_sound_over_Z {a : Machine s} (ha : CodeInvariant a)
    (hTiesCover : ∀ k, FreshInputs a.dag k = false → k < s.ties)
    (w : Vec)
    (hCodeRows : ∀ r ∈ a.code.rows.toList,
      evalCodeWire s.inputs s.slots a.code s.sample w r = 0 ∨
      evalCodeWire s.inputs s.slots a.code s.sample w r = 1)
    (hInputTies : ∀ j, j < s.ties → w j = boolToInt (s.sample j)) :
    (∀ i, i < a.m → (w i = 0 ∨ w i = 1)) ∧
    (∀ i, i < a.m → w i = witnessOfDag a.dag s.sample i) ∧
    evalDag a.dag s.sample = true ∧
    (∀ ref : Ref, evalCodeWire s.inputs s.slots a.code s.sample w (a.read ref).id =
      boolToInt (a.read ref).v) := by
  -- 1. Transfer `hCodeRows` across `ha.2.2.2.2.1 w` to `AllRowsBoolean (compileDagRows a.dag) w`:
  have hAll : AllRowsBoolean (compileDagRows a.dag) w := by
    intro row hrow
    have hmem_val : row.eval w ∈ (compileDagRows a.dag).map (fun r => r.eval w) :=
      List.mem_map_of_mem hrow
    rw [← ha.2.2.2.2.1 w] at hmem_val
    obtain ⟨r_id, hr_mem, hr_eq⟩ := List.mem_map.mp hmem_val
    rw [← hr_eq]
    exact hCodeRows r_id hr_mem
  have hAffRows := (allRowsBoolean_iff_affineWire_bits (compileDag a.dag) w).mp hAll
  -- 2. Apply `compileDag_sound_over_Z`:
  obtain ⟨hBits, hWitEnv, hEvalEnv, _⟩ := compileDag_sound_over_Z a.dag a.wf a.dist w hAffRows
  -- 3. Show `envOfInputSlots a.dag w` agrees with `s.sample` on all non-fresh inputs:
  have hEnvAgree : ∀ k, FreshInputs a.dag k = false → envOfInputSlots a.dag w k = s.sample k := by
    intro k hk
    have hkt : k < s.ties := hTiesCover k hk
    obtain ⟨_, hEnvK⟩ := ha.2.2.2.2.2 k hk
    rw [hEnvK w, hInputTies k hkt]
    cases s.sample k <;> rfl
  -- 4. Transfer `witnessOfDag` and `evalDag` from `envOfInputSlots a.dag w` to `s.sample`:
  obtain ⟨sameWitness,sameEval⟩ := dag_congr a.dag a.wf hEnvAgree
  have hWitSample : ∀ i, i < a.m → w i = witnessOfDag a.dag s.sample i :=
    fun i hi => (hWitEnv i hi).trans (congrFun sameWitness i)
  have hEvalSample := sameEval.symm.trans hEvalEnv
  refine ⟨hBits, hWitSample, hEvalSample, fun ref => ?_⟩
  rw [(read_code_sound ha ref).2 w, (a.read ref).ok s.sample w hWitSample, (a.read ref).eq]

/-- Completeness direction of `Machine.code` ↔ `compileDag`:
    under `CodeInvariant a`, if `evalDag a.dag s.sample = true`, the witness
    `w := witnessOfDag a.dag s.sample` makes EVERY row `r ∈ a.code.rows` evaluate to `{0, 1}`! -/
theorem machine_code_compileDag_complete {a : Machine s} (ha : CodeInvariant a)
    (hEval : evalDag a.dag s.sample = true) :
    let w := witnessOfDag a.dag s.sample
    ∀ r ∈ a.code.rows.toList,
      evalCodeWire s.inputs s.slots a.code s.sample w r = 0 ∨
      evalCodeWire s.inputs s.slots a.code s.sample w r = 1 := by
  intro w r hr
  have hComp := (compileDag_complete a.dag a.wf s.sample hEval).2
  have hAll := (allRowsBoolean_iff_affineWire_bits (compileDag a.dag) w).mpr hComp
  have hmem_val : evalCodeWire s.inputs s.slots a.code s.sample w r ∈
      a.code.rows.toList.map (evalCodeWire s.inputs s.slots a.code s.sample w) :=
    List.mem_map_of_mem hr
  rw [ha.2.2.2.2.1 w] at hmem_val
  obtain ⟨row, hrow, heq⟩ := List.mem_map.mp hmem_val
  rw [← heq]
  exact hAll row hrow

/-! ## Standalone `ConeDesc` Runtime Interpreter & `CONE1` Binary Codec (`encodeCone` / `decodeCone`) -/

/-- Pure `Shape`-independent `CONE1` circuit descriptor matching `spliff::ConeDesc` (`cone.hpp`). -/
structure ConeDesc where
  key : String
  n : Nat
  inputs : Nat
  ties : Nat
  rows : List Nat
  outputs : List Nat
  ops : List Op
  deriving DecidableEq, Repr

def ConeDesc.ofMachine (key : String) (a : Machine s) : ConeDesc :=
  { key := key,
    n := a.m,
    inputs := s.inputs,
    ties := s.ties,
    rows := a.code.rows.toList,
    outputs := a.code.outputs.toList,
    ops := a.code.ops.toList }

def ConeDesc.evalWire (d : ConeDesc) (pubIn : Nat → Bool) (w : Vec) (id : Nat) : Int :=
  evalOpsList (2 + d.inputs + d.n) (baseWireMem d.inputs d.n pubIn w) d.ops id

/-- Executable `.cone` constraint & public I/O port checker over arbitrary `w : Vec` (`ℤ^n`). -/
def evalCone (d : ConeDesc) (pubIn pubOut : Nat → Bool) (w : Vec) : Bool :=
  decide (d.rows.length = d.n) &&
  d.rows.all (fun r => decide (d.evalWire pubIn w r = 0 ∨ d.evalWire pubIn w r = 1)) &&
  (List.range d.ties).all (fun j => decide (w j = boolToInt (pubIn j))) &&
  (List.range d.outputs.length).all (fun j =>
    decide (d.evalWire pubIn w (d.outputs.getD j 0) = boolToInt (pubOut j)))

/-- Project a single output without unfolding the interpreter in clients. -/
theorem evalCone_output {d : ConeDesc} {x y : Nat → Bool} {w : Vec}
    (h : evalCone d x y w = true) {i : Nat} (hi : i < d.outputs.length) :
    d.evalWire x w (d.outputs.getD i 0) = boolToInt (y i) :=
  of_decide_eq_true (List.all_eq_true.mp (Bool.and_eq_true_iff.mp h).2 i (List.mem_range.mpr hi))

theorem evalCone_sound_over_Z {a : Machine s} (key : String) (ha : CodeInvariant a)
    (hm_slots : a.m = s.slots)
    (hTiesCover : ∀ k, FreshInputs a.dag k = false → k < s.ties)
    (outRefs : Word)
    (hOutputs : a.code.outputs.toList = outRefs.toList.map (fun r => (a.read r).id))
    (pubOut : Nat → Bool) (w : Vec)
    (hSat : evalCone (ConeDesc.ofMachine key a) s.sample pubOut w = true) :
    (∀ i, i < a.m → (w i = 0 ∨ w i = 1)) ∧
    (∀ i, i < a.m → w i = witnessOfDag a.dag s.sample i) ∧
    evalDag a.dag s.sample = true ∧
    (∀ j (hj : j < outRefs.size), pubOut j = (a.read outRefs[j]).v) := by
  unfold evalCone at hSat
  simp only [Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true, List.mem_range] at hSat
  obtain ⟨⟨⟨_, hRows⟩, hTies⟩, hOuts⟩ := hSat
  have hew_eq : (ConeDesc.ofMachine key a).evalWire s.sample w =
      evalCodeWire s.inputs s.slots a.code s.sample w := by
    funext id
    unfold ConeDesc.evalWire evalCodeWire ConeDesc.ofMachine
    simp [hm_slots]
  have hCodeRows : ∀ r ∈ a.code.rows.toList,
      evalCodeWire s.inputs s.slots a.code s.sample w r = 0 ∨
      evalCodeWire s.inputs s.slots a.code s.sample w r = 1 := by
    intro r hr
    rw [← hew_eq]
    exact hRows r hr
  obtain ⟨hBits, hWit, hEv, hRead⟩ :=
    machine_code_compileDag_sound_over_Z ha hTiesCover w hCodeRows hTies
  refine ⟨hBits, hWit, hEv, fun j hj => ?_⟩
  have hlen : (ConeDesc.ofMachine key a).outputs.length = outRefs.size := by
    simp [ConeDesc.ofMachine, hOutputs]
  have hj_out := hOuts j (by rw [hlen]; exact hj)
  have hget : (ConeDesc.ofMachine key a).outputs.getD j 0 = (a.read outRefs[j]).id := by
    simp only [ConeDesc.ofMachine, hOutputs]
    have hj_l : j < outRefs.toList.length := by simpa using hj
    rw [List.getD_eq_getElem?_getD, List.getElem?_map,
      List.getElem?_eq_getElem hj_l, Option.map_some, Option.getD_some]
    rfl
  rw [hget, hew_eq, hRead outRefs[j]] at hj_out
  exact (boolToInt_inj_eq hj_out).symm

theorem evalCone_complete {a : Machine s} (key : String) (ha : CodeInvariant a)
    (hm_slots : a.m = s.slots)
    (hRowsLen : a.code.rows.size = a.m)
    (hEval : evalDag a.dag s.sample = true)
    (hInputTies : ∀ j, j < s.ties → witnessOfDag a.dag s.sample j = boolToInt (s.sample j))
    (outRefs : Word)
    (hOutputs : a.code.outputs.toList = outRefs.toList.map (fun r => (a.read r).id))
    (pubOut : Nat → Bool)
    (hPubOut : ∀ j (hj : j < outRefs.size), pubOut j = (a.read outRefs[j]).v) :
    evalCone (ConeDesc.ofMachine key a) s.sample pubOut (witnessOfDag a.dag s.sample) = true := by
  let w := witnessOfDag a.dag s.sample
  have hew_eq : (ConeDesc.ofMachine key a).evalWire s.sample w =
      evalCodeWire s.inputs s.slots a.code s.sample w := by
    funext id
    unfold ConeDesc.evalWire evalCodeWire ConeDesc.ofMachine
    simp [hm_slots]
  unfold evalCone
  simp only [Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true, List.mem_range]
  refine ⟨⟨⟨by simp [ConeDesc.ofMachine, hRowsLen], ?_⟩, hInputTies⟩, ?_⟩
  · intro r hr
    rw [hew_eq]
    exact machine_code_compileDag_complete ha hEval r hr
  · intro j hj
    have hlen : (ConeDesc.ofMachine key a).outputs.length = outRefs.size := by
      simp [ConeDesc.ofMachine, hOutputs]
    have hj' : j < outRefs.size := by rwa [← hlen]
    have hget : (ConeDesc.ofMachine key a).outputs.getD j 0 = (a.read (outRefs[j]'hj')).id := by
      simp only [ConeDesc.ofMachine, hOutputs]
      have hj_l : j < outRefs.toList.length := by simpa using hj'
      rw [List.getD_eq_getElem?_getD, List.getElem?_map,
        List.getElem?_eq_getElem hj_l, Option.map_some, Option.getD_some]
      rfl
    rw [hget, hew_eq, (read_code_sound ha (outRefs[j]'hj')).2 w,
      (a.read (outRefs[j]'hj')).ok s.sample w (fun _ _ => rfl),
      (a.read (outRefs[j]'hj')).eq, hPubOut j hj']

/-! ### Canonical `CONE1` Binary Serialization & Verified Round-Trip Parser -/

def coneMagicBytes : List UInt8 := [67, 79, 78, 69, 49, 32] -- `"CONE1 "`

def encodeU32LE (n : Nat) : List UInt8 :=
  [UInt8.ofNat (n % 256),
   UInt8.ofNat ((n / 256) % 256),
   UInt8.ofNat ((n / 65536) % 256),
   UInt8.ofNat ((n / 16777216) % 256)]

def decodeU32LE : List UInt8 → Option (Nat × List UInt8)
  | b0 :: b1 :: b2 :: b3 :: rest =>
      some (b0.toNat + 256 * b1.toNat + 65536 * b2.toNat + 16777216 * b3.toNat, rest)
  | _ => none

private theorem uint8_ofNat_toNat (x : Nat) : (UInt8.ofNat x).toNat = x % 256 :=
  UInt8.toNat_ofNat'

theorem decodeU32LE_encodeU32LE (n : Nat) (hn : n < 2^32) (rest : List UInt8) :
    decodeU32LE (encodeU32LE n ++ rest) = some (n, rest) := by
  simp only [encodeU32LE, List.cons_append, List.nil_append, decodeU32LE, uint8_ofNat_toNat]
  congr 1; congr 1
  omega

def encodeU32List (xs : List Nat) : List UInt8 :=
  xs.flatMap encodeU32LE

/-- Decode a counted vector without retaining a stack frame per row. -/
private def readMany {α : Type} (read : List UInt8 → Option (α × List UInt8)) :
    Nat → List UInt8 → List α → Option (List α × List UInt8)
  | 0, bs, acc => some (acc.reverse,bs)
  | n+1, bs, acc =>
    match read bs with
    | none => none
    | some (x,rest) => readMany read n rest (x :: acc)

private theorem readMany_encode {α : Type} {ok : α → Prop}
    {read : List UInt8 → Option (α × List UInt8)} {emit : α → List UInt8}
    (item : ∀ x, ok x → ∀ rest, read (emit x ++ rest) = some (x,rest))
    (xs : List α) (h : ∀ x ∈ xs, ok x) (rest : List UInt8) (acc : List α) :
    readMany read xs.length (xs.flatMap emit ++ rest) acc = some (acc.reverse ++ xs,rest) := by
  induction xs generalizing acc with
  | nil => simp [readMany]
  | cons x xs ih =>
    simp only [List.length_cons,List.flatMap_cons,List.append_assoc,readMany,
      item x (h x (.head _))]
    rw [ih (fun y hy => h y (.tail _ hy))]
    simp

def decodeU32List (n : Nat) (bs : List UInt8) := readMany decodeU32LE n bs []

theorem decodeU32List_encodeU32List (xs : List Nat)
    (h : ∀ x ∈ xs, x < 2^32) (rest : List UInt8) :
    decodeU32List xs.length (encodeU32List xs ++ rest) = some (xs, rest) :=
  readMany_encode (ok := fun x => x < 2^32) (emit := encodeU32LE)
    decodeU32LE_encodeU32LE xs h rest []

def encodeI8 (k : Int) : UInt8 :=
  UInt8.ofNat (if k < 0 then (k + 256).toNat else k.toNat)

def decodeI8 (b : UInt8) : Int :=
  if b.toNat < 128 then (b.toNat : Int) else (b.toNat : Int) - 256

theorem decodeI8_encodeI8 (k : Int) (hlo : -128 ≤ k) (hhi : k ≤ 127) :
    decodeI8 (encodeI8 k) = k := by
  unfold encodeI8 decodeI8
  by_cases hk : k < 0
  · simp only [hk, ↓reduceIte]
    rw [uint8_ofNat_toNat]
    have h1 : (k + 256).toNat % 256 = (k + 256).toNat := Nat.mod_eq_of_lt (by omega)
    have h2 : ¬ ((k + 256).toNat < 128) := by omega
    rw [h1]; simp only [h2, ↓reduceIte]; omega
  · simp only [hk, ↓reduceIte]
    rw [uint8_ofNat_toNat]
    have h1 : k.toNat % 256 = k.toNat := Nat.mod_eq_of_lt (by omega)
    have h2 : k.toNat < 128 := by omega
    rw [h1]; simp only [h2, ↓reduceIte]; omega

private def encodeTerm (t : Nat × Int) := encodeU32LE t.1 ++ [encodeI8 t.2]

def encodeOpTerms (op : Op) := op.flatMap encodeTerm

private def decodeTerm (bs : List UInt8) : Option ((Nat × Int) × List UInt8) :=
  match decodeU32LE bs with
  | some (src,b :: rest) =>
    let k := decodeI8 b
    if src = 0 ∨ k = 0 then none else some ((src,k),rest)
  | _ => none

def decodeOpTerms (n : Nat) (bs : List UInt8) := readMany decodeTerm n bs []

def WfOpTerm (t : Nat × Int) : Prop :=
  0 < t.1 ∧ t.1 < 2^32 ∧ -128 ≤ t.2 ∧ t.2 ≤ 127 ∧ t.2 ≠ 0

theorem decodeOpTerms_encodeOpTerms (op : Op)
    (h : ∀ t ∈ op, WfOpTerm t) (rest : List UInt8) :
    decodeOpTerms op.length (encodeOpTerms op ++ rest) = some (op, rest) := by
  refine readMany_encode (emit := encodeTerm) (read := decodeTerm) ?_ op h rest []
  rintro ⟨src,k⟩ ⟨pos,bound,lo,hi,nz⟩ bs
  simp only [encodeTerm,List.append_assoc,decodeTerm,decodeU32LE_encodeU32LE src bound,
    List.cons_append,List.nil_append,decodeI8_encodeI8 k lo hi]
  simp [Nat.ne_of_gt pos,nz]

def encodeOp (op : Op) : List UInt8 :=
  UInt8.ofNat op.length :: encodeOpTerms op

def encodeOps (ops : List Op) : List UInt8 :=
  ops.flatMap encodeOp

private def decodeOp : List UInt8 → Option (Op × List UInt8)
  | [] => none
  | lenByte :: bs =>
    let n := lenByte.toNat
    if n = 0 ∨ 9 < n then none else decodeOpTerms n bs

def decodeOps (n : Nat) (bs : List UInt8) := readMany decodeOp n bs []

def WfOp (op : Op) : Prop :=
  1 ≤ op.length ∧ op.length ≤ 9 ∧ ∀ t ∈ op, WfOpTerm t

theorem decodeOps_encodeOps (ops : List Op)
    (h : ∀ op ∈ ops, WfOp op) (rest : List UInt8) :
    decodeOps ops.length (encodeOps ops ++ rest) = some (ops, rest) := by
  refine readMany_encode (emit := encodeOp) (read := decodeOp) ?_ ops h rest []
  rintro op ⟨lo,hi,terms⟩ bs
  have lt : op.length < 256 := by omega
  simp [encodeOp,decodeOp,Nat.mod_eq_of_lt lt,
    Nat.ne_of_gt lo,Nat.not_lt.mpr hi,decodeOpTerms_encodeOpTerms op terms]

private def readHeader : List UInt8 → List UInt8 → Option (List UInt8 × List UInt8)
  | [], _ => none
  | b :: bs, acc =>
    if b = 10 then some (acc.reverse,bs)
    else if b = 13 then none else readHeader bs (b :: acc)

def takeUntilNewline (bs : List UInt8) := readHeader bs []

theorem takeUntilNewline_append (ks : List UInt8)
    (hno : ∀ b ∈ ks, b ≠ 10 ∧ b ≠ 13) (rest : List UInt8) :
    takeUntilNewline (ks ++ 10 :: rest) = some (ks, rest) := by
  suffices ∀ acc, readHeader (ks ++ 10 :: rest) acc = some (acc.reverse ++ ks,rest) from this []
  induction ks with
  | nil => simp [readHeader]
  | cons b bs ih =>
    obtain ⟨hne10,hne13⟩ := hno b (.head _)
    intro acc
    simp [readHeader,hne10,hne13,ih (fun x hx => hno x (.tail _ hx))]

def decodeConeHeader : List UInt8 → Option (String × List UInt8)
  | 67 :: 79 :: 78 :: 69 :: 49 :: 32 :: rest =>
      match takeUntilNewline rest with
      | none => none
      | some ([], _) => none
      | some (b :: ks, tail) =>
          match String.fromUTF8? (ByteArray.mk (b :: ks).toArray) with
          | none => none
          | some key => some (key, tail)
  | _ => none

def WfConeKey (key : String) : Prop :=
  key.toUTF8.data.toList ≠ [] ∧
  (∀ b ∈ key.toUTF8.data.toList, b ≠ 10 ∧ b ≠ 13) ∧
  String.fromUTF8? key.toUTF8 = some key

theorem decodeConeHeader_encode (key : String) (hk : WfConeKey key) (rest : List UInt8) :
    decodeConeHeader (coneMagicBytes ++ (key.toUTF8.data.toList ++ (10 :: rest))) =
      some (key, rest) := by
  obtain ⟨hne, hno, hutf8⟩ := hk
  simp only [coneMagicBytes, List.cons_append, List.nil_append, decodeConeHeader]
  rw [takeUntilNewline_append key.toUTF8.data.toList hno rest]
  cases hkl : key.toUTF8.data.toList with
  | nil => exact False.elim (hne hkl)
  | cons b ks =>
    have hba : ByteArray.mk (b :: ks).toArray = key.toUTF8 := by
      cases h1 : key.toUTF8 with
      | mk arr =>
        cases arr with
        | mk lst =>
          simp only [h1] at hkl
          subst hkl; rfl
    dsimp only
    rw [hba, hutf8]

/-- Well-formedness predicate for lossless `CONE1` binary serialization (`spliff::ConeDesc::from_bytes`). -/
def WfConeCodec (d : ConeDesc) : Prop :=
  WfConeKey d.key ∧
  d.n < 2^32 ∧ d.inputs < 2^32 ∧ d.outputs.length < 2^32 ∧ d.ties < 2^32 ∧ d.ops.length < 2^32 ∧
  d.rows.length = d.n ∧
  (∀ r ∈ d.rows, r < 2^32) ∧
  (∀ o ∈ d.outputs, o < 2^32) ∧
  (∀ op ∈ d.ops, WfOp op)

def encodeConeBytes (d : ConeDesc) : List UInt8 :=
  coneMagicBytes ++ d.key.toUTF8.data.toList ++ [10] ++
  encodeU32List [d.n, d.inputs, d.outputs.length, d.ties, d.ops.length] ++
  encodeU32List d.rows ++
  encodeU32List d.outputs ++
  encodeOps d.ops

def decodeConeBytes (raw : List UInt8) : Option ConeDesc :=
  match decodeConeHeader raw with
  | none => none
  | some (key, bs0) =>
      match decodeU32List 5 bs0 with
      | some ([n, inputs, nOut, ties, nOps], bs1) =>
          match decodeU32List n bs1 with
          | none => none
          | some (rows, bs2) =>
              match decodeU32List nOut bs2 with
              | none => none
              | some (outputs, bs3) =>
                  match decodeOps nOps bs3 with
                  | none => none
                  | some (ops, []) =>
                      some { key := key, n := n, inputs := inputs, ties := ties,
                             rows := rows, outputs := outputs, ops := ops }
                  | some (_, _ :: _) => none
      | _ => none

def encodeCone (d : ConeDesc) : ByteArray :=
  ByteArray.mk (encodeConeBytes d).toArray

def decodeCone (raw : ByteArray) : Option ConeDesc :=
  decodeConeBytes raw.data.toList

theorem decodeConeBytes_encodeConeBytes_aux (d : ConeDesc) (hwf : WfConeCodec d)
    (extra : List UInt8) :
    decodeConeBytes (encodeConeBytes d ++ extra) =
      match extra with
      | [] => some d
      | _ :: _ => none := by
  obtain ⟨hkey, hn, hin, houtL, hties, hopsL, hrowsEq, hrows, houts, hops⟩ := hwf
  unfold decodeConeBytes encodeConeBytes
  simp only [List.append_assoc, List.cons_append, List.nil_append]
  rw [decodeConeHeader_encode d.key hkey]
  dsimp only
  have h5 : ∀ x ∈ [d.n, d.inputs, d.outputs.length, d.ties, d.ops.length], x < 2^32 := by
    intro x hx
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hx
    rcases hx with rfl | rfl | rfl | rfl | rfl <;> assumption
  have h5_dec := decodeU32List_encodeU32List
    [d.n, d.inputs, d.outputs.length, d.ties, d.ops.length] h5
    (encodeU32List d.rows ++ (encodeU32List d.outputs ++ (encodeOps d.ops ++ extra)))
  change decodeU32List 5 _ = _ at h5_dec
  rw [h5_dec]
  dsimp only
  rw [← hrowsEq, decodeU32List_encodeU32List d.rows hrows]
  dsimp only
  rw [decodeU32List_encodeU32List d.outputs houts]
  dsimp only
  rw [decodeOps_encodeOps d.ops hops]
  cases extra with
  | nil =>
    cases d
    simp only at hrowsEq
    subst hrowsEq
    rfl
  | cons _ _ => rfl

/-- **Exact `CONE1` Binary Round-Trip Theorem**:
    Decoding the canonical `CONE1` bytes of any well-formed `ConeDesc` recovers `some d`! -/
theorem decodeConeBytes_encodeConeBytes (d : ConeDesc) (hwf : WfConeCodec d) :
    decodeConeBytes (encodeConeBytes d) = some d := by
  have h := decodeConeBytes_encodeConeBytes_aux d hwf []
  simpa using h

/-- **`ByteArray` `CONE1` Round-Trip Theorem (`decodeCone (encodeCone d) = some d`)**. -/
theorem decodeCone_encodeCone (d : ConeDesc) (hwf : WfConeCodec d) :
    decodeCone (encodeCone d) = some d := by
  unfold decodeCone encodeCone
  exact decodeConeBytes_encodeConeBytes d hwf

/-- **Strict Trailing-Byte Rejection Theorem**:
    Any non-empty trailing suffix appended to a valid `CONE1` payload is rejected (`= none`)! -/
theorem decodeConeBytes_rejects_trailing (d : ConeDesc) (hwf : WfConeCodec d)
    (extra : List UInt8) (hne : extra ≠ []) :
    decodeConeBytes (encodeConeBytes d ++ extra) = none := by
  rw [decodeConeBytes_encodeConeBytes_aux d hwf extra]
  cases extra with
  | nil => exact False.elim (hne rfl)
  | cons _ _ => rfl

end Spliff.Circuits

namespace Spliff.Circuits.Compact

/-! A weighted column sum of value x < 2^(n+1) needs n slots. The rows check
the first n-1 slots directly and the remaining affine bit x - 2 * packed.
Integrality forces the last slot, including at the most significant column.
The intermediate affine wires are signed integers. Only rows and the wires
exported by the gate are Boolean. -/

abbrev Public := Nat → Bool
def IsBit (x : Int) := x = 0 ∨ x = 1

def weight (n : Nat) (f : Nat → Int) : Int :=
  (List.range n).foldr (fun i s => f i + 2*s) 0

theorem weight_succ (n : Nat) (f : Nat → Int) :
    weight (n+1) f = f 0 + 2 * weight n (fun i => f (i+1)) := by
  simp only [weight, List.range_succ_eq_map, List.foldr_cons, List.foldr_map]

theorem weight_add (n : Nat) (f g : Nat → Int) :
    weight n (fun i => f i + g i) = weight n f + weight n g := by
  induction n generalizing f g with
  | zero => rfl
  | succ n ih =>
    rw [weight_succ, weight_succ n f, weight_succ n g,
      ih (fun i => f (i+1)) (fun i => g (i+1))]
    omega

theorem weight_bits (n x : Nat) (lt : x < 2^n) :
    weight n (fun i => boolToInt (x.testBit i)) = x := by
  induction n generalizing x with
  | zero =>
    have : x = 0 := by omega
    subst x
    rfl
  | succ n ih =>
    rw [Nat.pow_succ] at lt
    rw [weight_succ]
    simp only [Nat.testBit_succ, ih (x/2) (by omega)]
    simp only [Nat.testBit_zero, boolToInt,
      decide_eq_true_eq]
    split <;> omega

private theorem low_bit (x : Nat) (y : Int) :
    IsBit (x - 2*y) ↔ y = ↑(x/2) := by
  unfold IsBit
  omega

/-- The reverse direction constructs a satisfying block. The forward direction
also rules out non-Boolean values in the unchecked top slot. -/
theorem weighted_gate_iff (n x : Nat) (lt : x < 2^(n+1)) (v : Nat → Int) :
    ((∀ i, i+1 < n → IsBit (v i)) ∧ IsBit (x - 2 * weight n v)) ↔
      ∀ i, i < n → v i = boolToInt (x.testBit (i+1)) := by
  induction n generalizing x v with
  | zero =>
    change ((∀ i, i+1 < 0 → IsBit (v i)) ∧ IsBit (x - 2 * 0)) ↔ _
    simp [IsBit]
    omega
  | succ n ih =>
    rw [low_bit, weight_succ]
    have next := ih (x/2) (by rw [Nat.pow_succ] at lt; omega) (fun i => v (i+1))
    have bit0 : boolToInt (x.testBit 1) = ↑(x/2 % 2) := by
      simp only [Nat.testBit_succ, Nat.testBit_zero, boolToInt, decide_eq_true_eq]
      split <;> omega
    constructor
    · rintro ⟨bits,eq⟩
      have b : IsBit (v 0) := by
        cases n with
        | zero =>
          change v 0 + 2 * 0 = _ at eq
          unfold IsBit
          omega
        | succ n => exact bits 0 (by omega)
      have tail := next.mp ⟨fun i hi => bits (i+1) (by omega), by
        rwa [show (↑(x/2) : Int) - 2 * weight n (fun i => v (i+1)) = v 0 by omega]⟩
      rintro (_|i) hi
      · rw [bit0]
        unfold IsBit at b
        omega
      · rw [Nat.testBit_succ]
        exact tail i (by omega)
    · intro h
      have tail := next.mpr (fun i hi => by
        rw [← Nat.testBit_succ]
        exact h (i+1) (by omega))
      have b := h 0 (by omega)
      rw [bit0] at b
      refine ⟨fun i hi => ?_, ?_⟩
      · rw [h i (by omega)]
        cases x.testBit (i+1) <;> simp [IsBit, boolToInt]
      · have low := (low_bit _ _).mp tail.2
        omega

private def layout (cap : Nat) : Shape := ⟨768,cap,768,fun _ => false⟩
def limit (cap : Nat) (a : Code) := (layout cap).temp a
def slot (i : Nat) := 770 + i
abbrev mem (cap : Nat) (a : Code) (p : Public) (w : Vec) :=
  evalCodeWire 768 cap a p w

private theorem slot_value {cap i : Nat} (a : Code) (p : Public) (w : Vec) (h : i < cap) :
    mem cap a p w (slot i) = w i := evalCodeWire_slot 768 cap a p w i h

private theorem slot_lt {cap i : Nat} (a : Code) (h : i < cap) : slot i < limit cap a := by
  simp only [slot, limit, Shape.temp, Shape.wire, layout]
  omega

def Sat (cap : Nat) (a : Code) (p : Public) (w : Vec) :=
  (∀ i, i < 768 → w i = boolToInt (p i)) ∧
  ∀ r ∈ a.rows.toList, IsBit (mem cap a p w r)

structure Good (cap : Nat) (p : Public) (a : Code) : Prop where
  valid : ∀ r ∈ a.rows.toList, r < limit cap a
  exactTrace : ∃ t : Vec, (∀ i, i < a.rows.size → IsBit (t i)) ∧
    ∀ w, Sat cap a p w ↔ ∀ i, i < a.rows.size → w i = t i

def Known (cap : Nat) (p : Public) (a : Code) (r : Ref) (x : Int) :=
  r < limit cap a ∧ ∀ w, Sat cap a p w → mem cap a p w r = x

def Preserves (cap : Nat) (p : Public) (a b : Code) :=
  ∀ r x, Known cap p a r x → Known cap p b r x

variable {cap n : Nat} {a b : Code} {p : Public}

private def horner (cap n : Nat) (cols : Nat → Op) (a : Code) : Ref × Code :=
  (List.range n).foldr (fun i z =>
    (limit cap z.2, z.2.emit ((z.1,2) :: (slot (a.rows.size+i),-2) :: cols i))) (0,a)

private theorem horner_spec (cols : Nat → Op) (w : Vec)
    (bound : a.rows.size + n ≤ cap)
    (top : ∀ i, i < n → ∀ t ∈ cols i, t.1 < limit cap a) :
    let z := horner cap n cols a
    z.2.rows = a.rows ∧ limit cap a ≤ limit cap z.2 ∧ z.1 < limit cap z.2 ∧
    (∀ i, i < limit cap a → mem cap z.2 p w i = mem cap a p w i) ∧
    mem cap z.2 p w z.1 =
      weight n (fun i => evalOpTerm (mem cap a p w) (cols i)) -
      2 * weight n (fun i => w (a.rows.size+i)) := by
  suffices aux : ∀ (l : List Nat), (∀ i ∈ l, i < n) →
      let z := l.foldr (fun i (z : Ref × Code) =>
        (limit cap z.2, z.2.emit ((z.1,2) :: (slot (a.rows.size+i),-2) :: cols i))) (0,a)
      z.2.rows = a.rows ∧ limit cap a ≤ limit cap z.2 ∧ z.1 < limit cap z.2 ∧
      (∀ i, i < limit cap a → mem cap z.2 p w i = mem cap a p w i) ∧
      mem cap z.2 p w z.1 =
        l.foldr (fun i s => evalOpTerm (mem cap a p w) (cols i) + 2*s) 0 -
        2 * l.foldr (fun i s => w (a.rows.size+i) + 2*s) 0 from
    aux (List.range n) (fun _ hi => List.mem_range.mp hi)
  intro l
  induction l with
  | nil =>
    intro _
    refine ⟨rfl, Nat.le_refl _, ?_, fun _ _ => rfl, evalCodeWire_zero 768 cap a p w⟩
    change 0 < 770 + cap + a.ops.size
    omega
  | cons i l ih =>
    intro h
    have hi := h i (.head _)
    let z := l.foldr (fun j (z : Ref × Code) =>
      (limit cap z.2, z.2.emit ((z.1,2) :: (slot (a.rows.size+j),-2) :: cols j))) (0,a)
    obtain ⟨rows,le,_,keep,eq⟩ := ih (fun j hj => h j (.tail _ hj))
    let op : Op := (z.1,2) :: (slot (a.rows.size+i),-2) :: cols i
    have inc : limit cap z.2 < limit cap (z.2.emit op) := by
      simp [limit, Shape.temp, Code.emit]
    refine ⟨rows, Nat.le_trans le (Nat.le_of_lt inc), inc, fun j hj => ?_, ?_⟩
    · exact (evalCodeWire_emit_lt (layout cap) z.2 op p w j
        (Nat.lt_of_lt_of_le hj le)).trans (keep j hj)
    · rw [List.foldr_cons, List.foldr_cons, List.foldr_cons]
      have ev : mem cap (z.2.emit op) p w (limit cap z.2) =
          evalOpTerm (mem cap z.2 p w) op := evalCodeWire_emit_self (layout cap) z.2 op p w
      rw [ev]
      simp only [op,evalOpTerm,slot_value z.2 p w (show a.rows.size+i < cap by omega)]
      rw [evalOpTerm_congr (m2 := mem cap a p w) (cols i)
          (fun t ht => keep t.1 (top i hi t ht))]
      change mem cap z.2 p w z.1 = _ at eq
      omega

/-- Low bit first. The last slot is determined by the final row's divisibility
condition. Keeping the rows in slot order also makes witness generation local. -/
def gate (cap n : Nat) (cols : Nat → Op) (a : Code) : (Nat → Ref) × Code :=
  let z := horner cap n cols a
  let slots := fun i => slot (a.rows.size+i)
  let rows := (a.rows ++ ((List.range (n-1)).map slots).toArray).push z.1
  (fun i => if i = 0 then z.1 else slots (i-1), {z.2 with rows})

private theorem bit_int (b : Bool) : IsBit (boolToInt b) := by
  cases b <;> simp [IsBit,boolToInt]

private theorem extend_trace (x : Nat) (ha : Good cap p a)
    (size : b.rows.size = a.rows.size + n)
    (sat : ∀ w, Sat cap b p w ↔ Sat cap a p w ∧
      ∀ i, i < n → w (a.rows.size+i) = boolToInt (x.testBit (i+1))) :
    ∃ t : Vec, (∀ i, i < b.rows.size → IsBit (t i)) ∧
      ∀ w, Sat cap b p w ↔ ∀ i, i < b.rows.size → w i = t i := by
  obtain ⟨t,bits,exactly⟩ := ha.exactTrace
  refine ⟨fun i => if i < a.rows.size then t i else
    boolToInt (x.testBit (i-a.rows.size+1)), fun i hi => ?_, fun w => ?_⟩
  · dsimp only
    split
    · exact bits i ‹_›
    · exact bit_int _
  · rw [sat, exactly, size]
    constructor
    · rintro ⟨old,new⟩ i hi
      dsimp only
      split
      · exact old i ‹_›
      · simpa only [Nat.add_sub_of_le (show a.rows.size ≤ i by omega)] using
          new (i-a.rows.size) (by omega)
    · intro h
      exact ⟨fun i hi => by simpa [hi] using h i (by omega),
        fun i hi => by simpa [show ¬ a.rows.size+i < a.rows.size by omega] using h (a.rows.size+i) (by omega)⟩

structure Columns (cap : Nat) (p : Public) (a : Code) (n : Nat) (cols : Nat → Op)
    (x : Nat) : Prop where
  top : ∀ i, i < n → ∀ t ∈ cols i, t.1 < limit cap a
  value : ∀ w, Sat cap a p w →
    weight n (fun i => evalOpTerm (mem cap a p w) (cols i)) = x

theorem gate_spec {cols : Nat → Op} {x : Nat}
    (ha : Good cap p a) (bound : a.rows.size + n ≤ cap)
    (pos : 0 < n) (fit : x < 2^(n+1)) (h : Columns cap p a n cols x) :
    let z := gate cap n cols a
    Good cap p z.2 ∧ z.2.rows.size = a.rows.size + n ∧ Preserves cap p a z.2 ∧
      ∀ i, i ≤ n → Known cap p z.2 (z.1 i) (boolToInt (x.testBit i)) := by
  let z := horner cap n cols a
  let b := (gate cap n cols a).2
  have spec (w : Vec) := horner_spec (p := p) cols w bound h.top
  have size : b.rows.size = a.rows.size + n := by
    simp [b,gate]
    omega
  have rows (r : Nat) : r ∈ b.rows.toList ↔
      (r ∈ a.rows.toList ∨ ∃ i, i+1 < n ∧ slot (a.rows.size+i) = r) ∨ r = z.1 := by
    simp only [b,gate,Array.toList_push,Array.toList_append,
      List.mem_append,List.mem_singleton,List.mem_map,List.mem_range,z]
    simp only [show ∀ i, i < n-1 ↔ i+1 < n from fun i => by omega]
  have le : limit cap a ≤ limit cap b := (spec (fun _ => 0)).2.1
  have lt : z.1 < limit cap b := (spec (fun _ => 0)).2.2.1
  have keep (w : Vec) (r : Nat) (hr : r < limit cap a) :
      mem cap b p w r = mem cap a p w r := (spec w).2.2.2.1 r hr
  have old (w : Vec) (sat : Sat cap b p w) : Sat cap a p w :=
    ⟨sat.1, fun r hr => by rw [← keep w r (ha.valid r hr)]; exact sat.2 r ((rows r).2 (.inl (.inl hr)))⟩
  have residual (w : Vec) (hw : Sat cap a p w) :
      mem cap b p w z.1 = x - 2 * weight n (fun i => w (a.rows.size+i)) := by
    exact (spec w).2.2.2.2.trans (by rw [h.value w hw])
  have sat (w : Vec) : Sat cap b p w ↔ Sat cap a p w ∧
      ∀ i, i < n → w (a.rows.size+i) = boolToInt (x.testBit (i+1)) := by
    rw [← weighted_gate_iff n x fit (fun i => w (a.rows.size+i))]
    constructor
    · intro hw
      refine ⟨old w hw, fun i hi => ?_, ?_⟩
      · rw [← slot_value b p w (show a.rows.size+i < cap by omega)]
        exact hw.2 _ ((rows _).2 (.inl (.inr ⟨i,hi,rfl⟩)))
      · rw [← residual w (old w hw)]
        exact hw.2 _ ((rows _).2 (.inr rfl))
    · rintro ⟨hw,bits,unit⟩
      refine ⟨hw.1, fun r hr => ?_⟩
      rcases (rows r).1 hr with (hr|⟨i,hi,rfl⟩)|rfl
      · rw [keep w r (ha.valid r hr)]
        exact hw.2 r hr
      · rw [slot_value b p w (show a.rows.size+i < cap by omega)]
        exact bits i hi
      · rwa [residual w hw]
  refine ⟨⟨?_,extend_trace x ha size sat⟩,size,?_,?_⟩
  · intro r hr
    rcases (rows r).1 hr with (hr|⟨i,hi,rfl⟩)|rfl
    · exact Nat.lt_of_lt_of_le (ha.valid r hr) le
    · exact slot_lt b (by omega)
    · exact lt
  · intro r v hv
    exact ⟨Nat.lt_of_lt_of_le hv.1 le,fun w hw =>
      (keep w r hv.1).trans (hv.2 w (old w hw))⟩
  · rintro (_|i) hi
    · refine ⟨lt,fun w hw => ?_⟩
      change mem cap b p w z.1 = _
      have bit := hw.2 _ ((rows _).2 (.inr rfl))
      rw [residual w (old w hw)] at bit ⊢
      unfold IsBit at bit
      simp only [boolToInt, Nat.testBit_zero, decide_eq_true_eq]
      split <;> omega
    · exact ⟨slot_lt b (show a.rows.size+i < cap by omega), fun w hw =>
        (slot_value b p w (show a.rows.size+i < cap by omega)).trans
          (((sat w).mp hw).2 i hi)⟩

/-- A port relates the generated references to a pure value for every public
input. It can only use wires proved correct on the current row prefix. -/
structure Port where
  R : Type
  V : Type
  rel : (Ref → Int → Prop) → R → V → Prop
  mono : ∀ {f g : Ref → Int → Prop} {x y}, (∀ r v, f r v → g r v) → rel f x y → rel g x y

abbrev pair (X Y : Port) : Port where
  R := X.R × Y.R
  V := X.V × Y.V
  rel f x y := X.rel f x.1 y.1 ∧ Y.rel f x.2 y.2
  mono h v := ⟨X.mono h v.1,Y.mono h v.2⟩

abbrev bit : Port where
  R := Ref
  V := Bool
  rel f r x := f r (boolToInt x)
  mono h v := h _ _ v

abbrev W := BitVec 32
abbrev word : Port where
  R := Nat → Ref
  V := W
  rel f r x := ∀ i, i < 32 → f (r i) (boolToInt (x.toNat.testBit i))
  mono h v i hi := h _ _ (v i hi)

abbrev many (X : Port) : Port where
  R := Array X.R
  V := Array X.V
  rel f x y := x.size = y.size ∧ ∀ i (hi : i < x.size) (hj : i < y.size), X.rel f x[i] y[i]
  mono h v := ⟨v.1,fun i hi hj => X.mono h (v.2 i hi hj)⟩

abbrev regs := many word
variable {X Y Z : Port} {m : Nat}

structure Route (X Y : Port) where
  refs : X.R → Y.R
  vals : X.V → Y.V
  ok : ∀ {cap p a x y}, X.rel (Known cap p a) x y →
    Y.rel (Known cap p a) (refs x) (vals y)

def here : Route X X := ⟨id,id,fun v => v⟩

namespace Route

def fst (r : Route X (pair Y Z)) : Route X Y :=
  ⟨fun x => (r.refs x).1,fun y => (r.vals y).1,fun v => (r.ok v).1⟩
def snd (r : Route X (pair Y Z)) : Route X Z :=
  ⟨fun x => (r.refs x).2,fun y => (r.vals y).2,fun v => (r.ok v).2⟩
def both (r : Route X Y) (s : Route X Z) : Route X (pair Y Z) :=
  ⟨fun x => (r.refs x,s.refs x),fun y => (r.vals y,s.vals y),fun v => ⟨r.ok v,s.ok v⟩⟩

def lit (b : Bool) : Route X bit where
  refs _ := b.toNat
  vals _ := b
  ok := by
    intro cap p a x y _
    refine ⟨?_,fun w _ => ?_⟩
    · change b.toNat < 770 + cap + a.ops.size
      have := b.toNat_le
      omega
    · cases b
      · exact evalCodeWire_zero 768 cap a p w
      · exact evalCodeWire_one 768 cap a p w

def atBit (r : Route X word) (i : Nat) : Route X bit :=
  if hi : i < 32 then
    ⟨fun x => r.refs x i, fun y => (r.vals y).toNat.testBit i,fun v => r.ok v i hi⟩
  else lit false

def constant (k : W) : Route X word :=
  ⟨fun _ i => (k.toNat.testBit i).toNat,fun _ => k,
    fun v i _ => (lit (X := X) (k.toNat.testBit i)).ok v⟩

def nil : Route X (many Y) := ⟨fun _ => #[],fun _ => #[],fun _ => ⟨rfl,by simp⟩⟩

def reg (r : Route X regs) (i : Nat) : Route X word where
  refs x := (r.refs x)[i]?.getD (fun _ => 0)
  vals y := (r.vals y)[i]?.getD 0
  ok := by
    intro cap p a x y v
    obtain ⟨sz,h⟩ := r.ok v
    by_cases hi : i < (r.refs x).size
    · have hj := sz ▸ hi
      rw [Array.getElem?_eq_getElem hi, Array.getElem?_eq_getElem hj]
      exact h _ hi hj
    · rw [Array.getElem?_eq_none (Nat.le_of_not_lt hi),
        Array.getElem?_eq_none (show (r.vals y).size ≤ i by omega)]
      intro j _
      change Known cap p a 0 (boolToInt ((0 : Nat).testBit j))
      rw [Nat.zero_testBit]
      exact (lit (X := X) false).ok v

def push (r : Route X (many Y)) (s : Route X Y) : Route X (many Y) where
  refs x := (r.refs x).push (s.refs x)
  vals y := (r.vals y).push (s.vals y)
  ok := by
    intro cap p a x y v
    obtain ⟨sz,h⟩ := r.ok v
    refine ⟨by simp [sz],fun i hi hj => ?_⟩
    rw [Array.getElem_push,Array.getElem_push]
    split <;> split
    · exact h i _ _
    · omega
    · omega
    · exact s.ok v

end Route

structure Block (n : Nat) (X Y : Port) where
  run : Nat → X.R → Code → Y.R × Code
  model : X.V → Y.V
  sound : ∀ {cap p a x y}, Good cap p a → a.rows.size + n ≤ cap →
    X.rel (Known cap p a) x y →
    let z := run cap x a
    Good cap p z.2 ∧ z.2.rows.size = a.rows.size + n ∧ Preserves cap p a z.2 ∧
      Y.rel (Known cap p z.2) z.1 (model y)

def Route.pure (r : Route X Y) : Block 0 X Y :=
  ⟨fun _ x a => (r.refs x,a),r.vals,fun h _ v => ⟨h,rfl,fun _ _ hv => hv,r.ok v⟩⟩

namespace Block
def feed (f : Block n Y Z) (r : Route X Y) : Block n X Z :=
  ⟨fun cap x => f.run cap (r.refs x),fun y => f.model (r.vals y),
   fun h l v => f.sound h l (r.ok v)⟩

def seq (f : Block n X Y) (g : Block m Y Z) : Block (n+m) X Z where
  run cap x a := let z := f.run cap x a; g.run cap z.1 z.2
  model y := g.model (f.model y)
  sound := by
    intro cap p a x y h l v
    obtain ⟨b,sz,e,w⟩ := f.sound h (by omega) v
    obtain ⟨c,sz',e',u⟩ := g.sound b (by omega) w
    exact ⟨c,sz'.trans (by rw [sz,Nat.add_assoc]),fun i t k => e' i t (e i t k),u⟩

def fork (f : Block n X Y) (g : Block m X Z) : Block (n+m) X (pair Y Z) where
  run cap x a :=
    let b := f.run cap x a
    let c := g.run cap x b.2
    ((b.1,c.1),c.2)
  model y := (f.model y,g.model y)
  sound := by
    intro cap p a x y h l v
    obtain ⟨b,sz,e,w⟩ := f.sound h (by omega) v
    obtain ⟨c,sz',e',u⟩ := g.sound b (by omega) (X.mono e v)
    exact ⟨c,sz'.trans (by rw [sz,Nat.add_assoc]),fun i t k => e' i t (e i t k),Y.mono e' w,u⟩

def keep (f : Block n X Y) : Block n X (pair X Y) where
  run cap x a := let z := f.run cap x a; ((x,z.1),z.2)
  model y := (y,f.model y)
  sound := by
    intro cap p a x y h l v
    obtain ⟨b,sz,e,w⟩ := f.sound h l v
    exact ⟨b,sz,e,X.mono e v,w⟩

def map (f : Block n X Y) (r : Route Y Z) : Block n X Z := f.seq r.pure

def withModel (f : Block n X Y) (g : X.V → Y.V) (eq : ∀ y, f.model y = g y) :
    Block n X Y where
  run := f.run
  model := g
  sound := by
    intro cap p a x y h l v
    rw [← eq y]
    exact f.sound h l v

end Block

private theorem eval_append (f : Nat → Int) (u v : Op) :
    evalOpTerm f (u ++ v) = evalOpTerm f u + evalOpTerm f v := by
  induction u with
  | nil => simp [evalOpTerm]
  | cons h t ih => simp [evalOpTerm, ih, Int.add_assoc]

theorem Columns.add {u v : Nat → Op} {x y : Nat}
    (hu : Columns cap p a n u x) (hv : Columns cap p a n v y) :
    Columns cap p a n (fun i => u i ++ v i) (x+y) := by
  constructor
  · intro i hi t ht
    rcases List.mem_append.mp ht with h|h
    · exact hu.top i hi t h
    · exact hv.top i hi t h
  · intro w hw
    simp only [eval_append, weight_add, hu.value w hw, hv.value w hw, Int.natCast_add]

private theorem single {i : Ref} {x : Bool} (v : Known cap p a i (boolToInt x)) :
    Columns cap p a 1 (fun _ => [(i,1)]) x.toNat := by
  constructor
  · intro j hj t ht
    obtain rfl := List.mem_singleton.mp ht
    exact v.1
  · intro w hw
    rw [weight_succ]
    simp only [evalOpTerm,v.2 w hw]
    cases x <;> rfl

abbrev triple := pair bit (pair bit bit)
def Route.three (x y z : Route X bit) : Route X triple := x.both (y.both z)

def adder : Block 1 triple (pair bit bit) where
  run cap x a :=
    let z := gate cap 1 (fun _ => [(x.1,1),(x.2.1,1),(x.2.2,1)]) a
    ((z.1 1,z.1 0),z.2)
  model x := ((x.1 && x.2.1) || (x.1 && x.2.2) || (x.2.1 && x.2.2),
    xor (xor x.1 x.2.1) x.2.2)
  sound := by
    rintro cap p a x ⟨u,v,w⟩ h l ⟨hu,hv,hw⟩
    have eq (u v w : Bool) :
        ((u && v) || (u && w) || (v && w), xor (xor u v) w) =
        ((u.toNat+v.toNat+w.toNat).testBit 1,(u.toNat+v.toNat+w.toNat).testBit 0) := by
      cases u <;> cases v <;> cases w <;> rfl
    have lt : u.toNat+v.toNat+w.toNat < 2^(1+1) := by
      have := u.toNat_le
      have := v.toNat_le
      have := w.toNat_le
      omega
    obtain ⟨g,sz,e,out⟩ := gate_spec h l (by decide) lt
      (((single hu).add (single hv)).add (single hw))
    rw [eq u v w]
    exact ⟨g,sz,e,out 1 (by decide),out 0 (by decide)⟩

/-- Build column operands independently of the number of carry bits. -/
structure Terms (X : Port) (k : Nat) where
  cols : X.R → Nat → Op
  value : X.V → Nat
  bound : ∀ y, value y < k * 2^32
  ok : ∀ {cap p a x y n}, 32 ≤ n → X.rel (Known cap p a) x y →
    Columns cap p a n (cols x) (value y)

def Route.term (r : Route X word) : Terms X 1 where
  cols x i := [((r.atBit i).refs x,1)]
  value y := (r.vals y).toNat
  bound y := (r.vals y).isLt
  ok := by
    intro cap p a x y n hn v
    constructor
    · intro i hi t ht
      obtain rfl := List.mem_singleton.mp ht
      exact ((r.atBit i).ok v).1
    · intro w hw
      have at_i (i : Nat) : evalOpTerm (mem cap a p w) [((r.atBit i).refs x,1)] =
          boolToInt ((r.vals y).toNat.testBit i) := by
        rw [evalOpTerm, ((r.atBit i).ok v).2 w hw, evalOpTerm, Int.one_mul, Int.add_zero]
        unfold atBit
        split
        · rfl
        · next h =>
          rw [BitVec.testBit_toNat, BitVec.getLsbD_of_ge _ _ (Nat.le_of_not_lt h)]
          rfl
      simp only [at_i]
      exact weight_bits _ _ (Nat.lt_of_lt_of_le (r.vals y).isLt (Nat.pow_le_pow_right (by decide) hn))

def Terms.add (u : Terms X n) (v : Terms X m) : Terms X (n+m) where
  cols x i := u.cols x i ++ v.cols x i
  value y := u.value y + v.value y
  bound y := by rw [Nat.add_mul]; exact Nat.add_lt_add (u.bound y) (v.bound y)
  ok hn h := (u.ok hn h).add (v.ok hn h)

def Terms.sum {k : Nat} (u : Terms X k) (n : Nat) (lo : 32 ≤ n)
    (hi : k * 2^32 ≤ 2^(n+1)) : Block n X word where
  run cap x a := gate cap n (u.cols x) a
  model y := BitVec.ofNat 32 (u.value y)
  sound := by
    intro cap p a x y h l v
    obtain ⟨g,sz,e,out⟩ := gate_spec h l (by omega) (Nat.lt_of_lt_of_le (u.bound y) hi) (u.ok lo v)
    refine ⟨g,sz,e,fun i hi => ?_⟩
    rw [BitVec.toNat_ofNat,Nat.testBit_mod_two_pow,decide_eq_true hi,Bool.true_and]
    exact out i (by omega)

def plus2 (x y : Route X word) : Block 32 X word :=
  ((x.term.add y.term).sum 32 (by decide) (by decide)).withModel
    (fun v => x.vals v + y.vals v) (by
      intro v
      simp only [Terms.sum,Terms.add,Route.term,BitVec.ofNat_add,BitVec.ofNat_toNat,
        BitVec.setWidth_eq])

def plus3 (x y z : Route X word) : Block 33 X word :=
  (((x.term.add y.term).add z.term).sum 33 (by decide) (by decide)).withModel
    (fun v => x.vals v + y.vals v + z.vals v) (by
      intro v
      simp only [Terms.sum,Terms.add,Route.term,BitVec.ofNat_add,BitVec.ofNat_toNat,
        BitVec.setWidth_eq])

end Spliff.Circuits.Compact
