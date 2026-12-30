-- SPDX-License-Identifier: AGPL-3.0-only
import Sinter.Splice.SbpfBackend

/-! A straight-line fragment with logical ports. Pointer ports may coincide.
Scratch ports must be distinct, including from every pointer. -/
set_option autoImplicit false
set_option maxHeartbeats 1800000
namespace PM60
open Sinter.Splice Trjitt.Sbpf

abbrev R := Fin 5
abbrev Ptr := Fin 4
abbrev Off := Ptr → Nat
structure Alloc where
  r : R → Reg
  p : Ptr → Reg

structure Fits (a : Alloc) : Prop where
  bound : ∀ i, (a.r i).toNat < 9
  inj : ∀ i j, a.r i = a.r j → i = j
  sep : ∀ i j, a.p i ≠ a.r j

structure File where
  mem : ByteArray
  r : R → UInt64

def File.put (s : File) (d : R) (x : UInt64) : File :=
  ⟨s.mem, fun i => if i = d then x else s.r i⟩

inductive U where
  | imm (op : AluOp) (d : R) (v : Int32)
  | reg (op : AluOp) (d s : R)
  | ld (d : R) (p : Ptr) (k : Nat)
  | st (p : Ptr) (k : Nat) (s : R)

abbrev Code := List U

def emit (a : Alloc) : U → Insn
  | .imm op d v => .alu64Imm op (a.r d) v
  | .reg op d s => .alu64Reg op (a.r d) (a.r s)
  | .ld d p k => .ldx .b8 (a.r d) (a.p p) (.ofNat k)
  | .st p k s => .stx .b8 (a.p p) (a.r s) (.ofNat k)

def tick (o : Off) (f : File) : U → File
  | .imm op d v => f.put d ((evalAlu64 .v3 op true (f.r d) (sext32To64 v)).getD 0)
  | .reg op d s => f.put d ((evalAlu64 .v3 op false (f.r d) (f.r s)).getD 0)
  | .ld d p k => f.put d (readU64LE f.mem (o p + k))
  | .st p k s => {f with mem := writeBytesLE f.mem (o p + k) .b8 (f.r s)}

def ready (o : Off) (f : File) : U → Prop
  | .imm op d v => (evalAlu64 .v3 op true (f.r d) (sext32To64 v)).isSome = true
  | .reg op d s => (evalAlu64 .v3 op false (f.r d) (f.r s)).isSome = true
  | .ld _ p k | .st p k _ => k < 32768 ∧ o p + k + 8 ≤ f.mem.size

def exec (o : Off) (f : File) (c : Code) : File := c.foldl (tick o) f
def Safe (o : Off) (f : File) : Code → Prop
  | [] => True
  | i :: t => ready o f i ∧ Safe o (tick o f i) t

theorem exec_cat (o : Off) (f : File) (u v : Code) :
    exec o f (u ++ v) = exec o (exec o f u) v := List.foldl_append

theorem safe_cat {o : Off} {f : File} {u v : Code}
    (h : Safe o f u) (t : Safe o (exec o f u) v) : Safe o f (u ++ v) := by
  induction u generalizing f with
  | nil => exact t
  | cons i u ih => exact ⟨h.1, ih h.2 t⟩

structure Models (a : Alloc) (o : Off) (s : VmState) (f : File) : Prop where
  wf : RegsWf s
  heap : HeapMemWf s.mem
  bytes : s.mem.heap.data = f.mem
  ptr : ∀ i, s.getReg (a.p i) = VADDR_HEAP_V3 + UInt64.ofNat (o i)
  val : ∀ i, s.getReg (a.r i) = f.r i

variable {a : Alloc} {o : Off} {s : VmState} {f : File}

theorem Models.put (m : Models a o s f) (fit : Fits a) (d : R) (v : UInt64) :
    Models a o {s.setReg (a.r d) v with pc := s.pc+1, cu := s.cu-1} (f.put d v) := by
  refine ⟨setReg_preserves_regsWf _ _ _ m.wf, m.heap, m.bytes, ?_, ?_⟩
  · exact fun i => (vmState_getReg_setReg_ne _ _ _ _ (fit.sep i d)).trans (m.ptr i)
  intro i
  change (s.setReg _ v).getReg _ = if i = d then v else f.r i
  split
  · subst i
    have := fit.bound d
    have hw := m.wf
    unfold RegsWf at hw
    exact vmState_getReg_setReg_self _ _ _ (by omega)
  · rename_i ne
    exact (vmState_getReg_setReg_ne _ _ _ _ (fun h => ne (fit.inj _ _ h))).trans (m.val i)

private theorem addr (m : Models a o s f) (p : Ptr) (k : Nat) (hk : k < 32768) :
    s.getReg (a.p p) + Int64.toUInt64 (Int64.ofInt (Int16.ofNat k).toInt) =
      VADDR_HEAP_V3 + UInt64.ofNat (o p + k) := by
  rw [m.ptr, sextInt64_ofNat_int16 hk, UInt64.add_assoc, UInt64.ofNat_add]

private theorem charge {c : Int64} (h : 1 ≤ c.toInt) :
    ¬ c ≤ 0 ∧ (c - 1).toInt = c.toInt - 1 := by
  have lo : -9223372036854775808 ≤ c.toInt := c.le_toInt
  have hi : c.toInt < 9223372036854775808 := c.toInt_lt
  rw [Int64.le_iff_toInt_le, Int64.toInt_sub, show (1 : Int64).toInt = 1 from rfl,
      show (0 : Int64).toInt = 0 from rfl, Int.bmod_eq_of_le (by omega) (by omega)]
  omega

private theorem getD_eq {x : Option UInt64} (h : x.isSome = true) : x = some (x.getD 0) := by
  cases x <;> simp_all

variable {p : VerifiedProgram} {sys : SyscallHandler}

theorem simulateOne (i : U) (fit : Fits a) (m : Models a o s f)
    (ok : ready o f i) (hv : p.version = .v3) (hg : p.cfg.enableStackFrameGaps = false)
    (hlt : s.pc < p.numSlots) (fetch : p.insns[s.pc]! = some (emit a i)) (gas : 1 ≤ s.cu.toInt) :
    ∃ t, stepInsn p sys s = .cont t ∧ Models a o t (tick o f i) ∧
      t.pc = s.pc + 1 ∧ t.cu.toInt = s.cu.toInt - 1 ∧
      t.mem.stack = s.mem.stack ∧ t.mem.input = s.mem.input ∧ t.mem.rodata = s.mem.rodata := by
  obtain ⟨nc,sub⟩ := charge gas
  have ng : ¬ s.pc ≥ p.numSlots := by omega
  have same (j : Reg) : ({s with cu := s.cu - 1} : VmState).getReg j = s.getReg j := rfl
  cases i with
  | imm op d v =>
    refine ⟨_, ?_, m.put fit d _, rfl, sub, rfl, rfl, rfl⟩
    simp only [stepInsn, nc, ng, ↓reduceIte, fetch, emit, hv, same, m.val]
    rw [getD_eq ok]
    rfl
  | reg op d j =>
    refine ⟨_, ?_, m.put fit d _, rfl, sub, rfl, rfl, rfl⟩
    simp only [stepInsn, nc, ng, ↓reduceIte, fetch, emit, hv, same, m.val]
    rw [getD_eq ok]
    rfl
  | ld d q k =>
    obtain ⟨hk,hb⟩ := ok
    rw [← m.bytes] at hb
    have load := heap_load_word hg m.heap .b8 (off := o q + k) hb
    refine ⟨_, ?_, m.put fit d _, rfl, sub, rfl, rfl, rfl⟩
    simp only [stepInsn, nc, ng, ↓reduceIte, fetch, emit, same, addr m q k hk,
      load, readRegionBytes, m.bytes]
    rfl
  | st q k j =>
    obtain ⟨hk,hb⟩ := ok
    rw [← m.bytes] at hb
    obtain ⟨store,hw⟩ := heap_store_word hg m.heap .b8 (off := o q + k) hb (f.r j)
    let t := {s with pc := s.pc+1, cu := s.cu-1, mem := {s.mem with heap := {s.mem.heap with
      data := writeBytesLE s.mem.heap.data (o q + k) .b8 (f.r j)}}}
    refine ⟨t, ?_, ⟨m.wf, hw, ?_, m.ptr, m.val⟩, rfl, sub, rfl, rfl, rfl⟩
    · simp only [stepInsn, nc, ng, ↓reduceIte, fetch, emit, same, addr m q k hk, m.val, store]
      rfl
    · exact congrArg (fun b => writeBytesLE b (o q+k) .b8 (f.r j)) m.bytes

theorem simulate (c : Code) (fit : Fits a) (m : Models a o s f)
    (ok : Safe o f c) (embed : SlotsEmbeddedAt p s.pc (insnsToSlots (c.map (emit a))))
    (gas : (c.length : Int) ≤ s.cu.toInt) :
    ∃ t, ExecSteps p sys c.length s t ∧ Models a o t (exec o f c) ∧
      t.pc = s.pc + c.length ∧ t.cu.toInt = s.cu.toInt - c.length ∧
      t.mem.stack = s.mem.stack ∧ t.mem.input = s.mem.input ∧ t.mem.rodata = s.mem.rodata := by
  induction c generalizing s f with
  | nil => exact ⟨s,.zero _,m,rfl,by simp,rfl,rfl,rfl⟩
  | cons i c ih =>
    have one : insnsToSlots ((i::c).map (emit a)) =
        some (emit a i) :: insnsToSlots (c.map (emit a)) := by cases i <;> rfl
    rw [one] at embed
    obtain ⟨hv,hg,lt,fetch,rest⟩ := slotsEmbeddedAt_cons_single embed
    simp only [List.length_cons] at gas ⊢
    obtain ⟨t,e,n,pc,cu,st,inp,ro⟩ := simulateOne (sys := sys) i fit m ok.1 hv hg lt fetch (by omega)
    rw [← pc] at rest
    obtain ⟨u,x,y,pc',cu',st',inp',ro'⟩ := ih n ok.2 rest (by omega)
    exact ⟨u,.step e x,y,by omega,by omega,st'.trans st,inp'.trans inp,ro'.trans ro⟩

#trjitt_verify_axioms simulate
end PM60
