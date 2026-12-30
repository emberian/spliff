-- SPDX-License-Identifier: AGPL-3.0-only
import Machine

set_option autoImplicit false
set_option maxHeartbeats 2000000
namespace PM60
open Sinter.Splice Trjitt.Sbpf Trjitt.SvmSyscalls

structure Region where
  params : List SliceParam
  name : String
  code : Code
  guard : Off → ByteArray → Bool
  spec : Off → ByteArray → ByteArray

namespace Region
variable (w : Region)

def idx (i : Ptr) := i.val % w.params.length
def layout (os : List Nat) : Off := fun i => os[w.idx i]!
def alloc (b : SpliceRegBinding) : Alloc :=
  ⟨fun i => b.scratchRegs[i.val]!, fun i => b.sliceRegs[w.idx i]!⟩

def splice : SbpfSplice where
  name := w.name
  sliceParams := w.params
  numScratch := 5
  bodyCuBound := w.code.length
  pureSpec _ mem os :=
    let o := w.layout os
    if w.guard o mem then some ([], w.spec o mem) else none
  emitBody b := w.code.map (emit (w.alloc b))

theorem nodup {xs : List Reg} (h : listNodupU8 xs = true) : xs.Nodup := by
  induction xs with
  | nil => simp
  | cons i xs ih =>
    simp only [listNodupU8, Bool.and_eq_true, Bool.not_eq_true'] at h
    exact List.nodup_cons.mpr ⟨fun e => by
      have := List.contains_iff_mem.mpr e; simp_all, ih h.2⟩

theorem binding {args : List SliceRef} {b : SpliceRegBinding}
    (pos : 0 < w.params.length) (plain : ∀ q ∈ w.params, q.consumablePtr = false)
    (h : checkBindingWf w.splice args b = true) :
    Fits (w.alloc b) ∧ b.sliceRegs.length = w.params.length ∧
    args.length = w.params.length ∧ b.outRegs = [] := by
  unfold checkBindingWf at h
  simp only [Bool.and_eq_true, decide_eq_true_eq] at h
  obtain ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨ar, _⟩, sl⟩, out⟩, len⟩,_⟩,_⟩,_⟩,_⟩,_⟩,nd⟩,_⟩,_⟩,_⟩,lt⟩,_⟩,_⟩,sep⟩ := h
  change b.scratchRegs.length = 5 at len
  change b.sliceRegs.length = w.params.length at sl
  have hs (i : R) : i.val < b.scratchRegs.length := by omega
  have mem (j : R) : (w.alloc b).r j ∈ b.scratchRegs := by
    unfold alloc
    simp only [getElem!_pos b.scratchRegs j.val (hs j)]
    exact List.getElem_mem _
  refine ⟨⟨?_,?_,?_⟩,sl,ar,List.eq_nil_of_length_eq_zero out⟩
  · intro i
    have le := of_decide_eq_true (List.all_eq_true.mp lt _ (mem i))
    exact UInt8.lt_iff_toNat_lt.mp le
  · intro i j e
    change b.scratchRegs[i.val]! = b.scratchRegs[j.val]! at e
    rw [getElem!_pos b.scratchRegs _ (hs i), getElem!_pos b.scratchRegs _ (hs j)] at e
    exact Fin.ext ((List.Nodup.getElem_inj (nodup nd)).mp e)
  · intro i j eq
    have valid : w.idx i < w.params.length := Nat.mod_lt _ pos
    have q := List.all_eq_true.mp sep _ (mem j)
    simp only [Bool.and_eq_true] at q
    have t := List.all_eq_true.mp q.2 (w.idx i) (List.mem_range.mpr valid)
    change b.sliceRegs[w.idx i]! = (w.alloc b).r j at eq
    have nc := plain w.params[w.idx i] (List.getElem_mem _)
    simp only [eq, beq_self_eq_true, ↓reduceIte] at t
    change (w.params[w.idx i]!.consumablePtr && _ && _) = true at t
    rw [getElem!_pos w.params _ valid,nc] at t
    contradiction

theorem certificate
    (pos : 0 < w.params.length) (plain : ∀ q ∈ w.params, q.consumablePtr = false)
    (correct : ∀ o f, w.guard o f.mem = true →
      Safe o f w.code ∧ (exec o f w.code).mem = w.spec o f.mem) :
    SbpfSpliceCert w.splice where
  refines := by
    intro arena args os b ins outs result p cfg base s call res bind audit emb vm al wf hw
      capacity pc gas input ptr pre spec
    obtain ⟨fit,bl,ar,out⟩ := w.binding pos plain bind
    have ol : os.length = w.params.length := (resolveSliceOffsets_length res).trans ar
    let o := w.layout os
    let f : File := ⟨s.mem.heap.data,fun i => s.getReg ((w.alloc b).r i)⟩
    have models : Models (w.alloc b) o s f := by
      refine ⟨wf,hw,rfl,?_,fun _ => rfl⟩
      intro i
      have l : w.idx i < w.params.length := Nat.mod_lt _ pos
      have bo : w.idx i < b.sliceRegs.length := by omega
      have oo : w.idx i < os.length := by omega
      change s.getReg b.sliceRegs[w.idx i]! = VADDR_HEAP_V3 + UInt64.ofNat os[w.idx i]!
      rw [getElem!_pos b.sliceRegs _ bo, getElem!_pos os _ oo]
      exact ptr _ bo oo
    change (if w.guard o f.mem then some ([],w.spec o f.mem) else none) = some (outs,result) at spec
    split at spec
    · rename_i good
      obtain ⟨rfl,rfl⟩ := Prod.mk.inj (Option.some.inj spec)
      obtain ⟨safe,eq⟩ := correct o f good
      rw [← pc] at emb
      obtain ⟨t,steps,model,pc',cu,st,inp,ro⟩ := simulate
        (sys := solanaBuiltinSyscallHandler cfg) w.code fit models safe emb gas
      change (w.code.length : Int) ≤ s.cu.toInt at gas
      simp only [splice,List.length_map]
      exact ⟨t,steps,by rw [pc',pc],by omega,by omega,model.bytes.trans eq,
        st,inp,ro,by simp,by simp⟩
    · contradiction

#trjitt_verify_axioms binding
#trjitt_verify_axioms certificate
end Region
end PM60
