-- SPDX-License-Identifier: AGPL-3.0-only
import Weave
import Store

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 3000000
namespace PM60
open Sinter.Splice Trjitt.Sbpf

attribute [local irreducible] product slotCode scalar

def params (n : Nat) : List SliceParam :=
  [{name := "dst", mode := .mutMayAliasInput 1, byteLen := n, align := 8},
   {name := "a", mode := .refSlice, byteLen := n, align := 8},
   {name := "b", mode := .refSlice, byteLen := n, align := 8}]

def baseRegion : Region where
  params := params 8
  name := "pm60_mul"
  code := scalar
  guard o b := decide ((∀ i, o i + 8 ≤ b.size) ∧ value b (o 1) < P60 ∧ value b (o 2) < P60)
  spec := scalarSpec

instance (x : Poly) : Decidable (Canon x) := by unfold Canon; infer_instance
instance (a b : Nat) : Decidable (Apart a b) := by unfold Apart; infer_instance

def slotRegion : Region where
  params := params 64 ++ [{name := "scratch", mode := .mutDisjoint, byteLen := 64, align := 8}]
  name := "pm60_slot8_mul"
  code := slotCode
  guard o b := decide ((∀ i, o i + 64 ≤ b.size) ∧
    Canon (slotAt b (o 1)) ∧ Canon (slotAt b (o 2)) ∧
    Apart (o 3) (o 1) ∧ Apart (o 3) (o 2) ∧ Apart (o 0) (o 3))
  spec := slotSpec

def pm60MulSplice := baseRegion.splice
def pm60Slot8MulSplice := slotRegion.splice

theorem pm60Mul_cert : SbpfSpliceCert pm60MulSplice := by
  refine baseRegion.certificate (by decide) (by simp [baseRegion,params]) ?_
  intro o f h
  simp only [baseRegion,decide_eq_true_eq] at h
  exact scalar_correct o f h.1 h.2.1 h.2.2

theorem pm60Slot8Mul_cert : SbpfSpliceCert pm60Slot8MulSplice := by
  refine slotRegion.certificate (by decide) (by simp [slotRegion,params]) ?_
  intro o f h
  simp only [slotRegion,decide_eq_true_eq] at h
  obtain ⟨cap,cx,cy,a,b,d⟩ := h
  exact slot_correct (f := f) (o := o) ⟨cap,rfl,rfl,cx,cy⟩ a b d

/-- The Sinter linking theorem instantiated for an arbitrary embedding and caller. -/
abbrev linked (slot : Bool) :=
  @checkSpliceWeave_sound (if slot then pm60Slot8MulSplice else pm60MulSplice)
    (by split <;> first | exact pm60Slot8Mul_cert | exact pm60Mul_cert)

def scalarRegs : SpliceRegBinding := {sliceRegs := [1,2,3],scratchRegs := [0,4,5,6,7]}
def slotRegs : SpliceRegBinding := {sliceRegs := [1,2,3,4],scratchRegs := [0,5,6,7,8]}
def arena : ArenaLayout :=
  (ArenaLayout.allocAll 0 256 (["dst","a","b","scratch"].map fun n => ⟨n,64,8⟩)).getD default
def ref (i : Nat) : SliceRef := ⟨i,0,64⟩
def args := [ref 0,ref 1,ref 2,ref 3]
def inPlace := [ref 1,ref 1,ref 2,ref 3]

theorem layouts :
    checkSliceCallSite arena pm60Slot8MulSplice.sliceParams args = true ∧
    checkSliceCallSite arena pm60Slot8MulSplice.sliceParams inPlace = true ∧
    checkSliceCallSite arena pm60MulSplice.sliceParams (args.take 3) = true ∧
    checkSliceCallSite arena pm60MulSplice.sliceParams (inPlace.take 3) = true := by decide +kernel

/-- #tooth An output may coincide with a but never with b or the staging slice. -/
theorem tooth_alias :
    checkSliceCallSite arena pm60Slot8MulSplice.sliceParams [ref 2,ref 1,ref 2,ref 3] = false ∧
    checkSliceCallSite arena pm60Slot8MulSplice.sliceParams [ref 0,ref 1,ref 2,ref 0] = false :=
  by decide +kernel

/-- #tooth Change only the first instruction, keeping the same budget and register counts. -/
theorem tooth_clobber :
    let sp := pm60MulSplice
    checkSpliceWeave sp (args.take 3) scalarRegs [8] = true ∧
    checkSpliceWeave {sp with emitBody := fun b => Insn.alu64Imm .mov 8 42 :: (sp.emitBody b).drop 1} (args.take 3) scalarRegs [8] = false ∧
    checkSpliceWeave sp (args.take 3) scalarRegs [7] = false := by decide +kernel

/-- #tooth Tight CU and frame boundaries, including successful controls. -/
theorem tooth_budget :
    let n := pm60MulSplice.bodyCuBound
    checkResourceBudget ⟨n,4096⟩ n = true ∧
    checkResourceBudget ⟨n,4097⟩ n = false ∧
    checkResourceBudget ⟨n,4096⟩ (n-1) = false := by decide +kernel

#trjitt_verify_axioms pm60Mul_cert
#trjitt_verify_axioms pm60Slot8Mul_cert
#trjitt_verify_axioms linked
#trjitt_verify_axioms layouts
#trjitt_verify_axioms tooth_alias
#trjitt_verify_axioms tooth_clobber
#trjitt_verify_axioms tooth_budget
end PM60
