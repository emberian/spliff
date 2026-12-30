-- SPDX-License-Identifier: AGPL-3.0-only
import Handler
namespace PM60.Order
open Trjitt.Sbpf Sinter.Splice
set_option maxRecDepth 65536
set_option maxHeartbeats 7000000

/-- Static checks on the linked instruction list, independent of VM tests. -/
theorem size_and_calls :
    checkArenaLayout heapLayout = true ∧ body.contains (.alu64Imm .mov 0 6) = false ∧
    body.length = 2114 ∧ linkedText.length = 7995 ∧
    body.count (.callImm 0) = 11 ∧
    body.count (.callSyscall Trjitt.SvmSyscalls.SYS_SOL_SHA256) = 5 ∧
    dynamicInsns = 66521 ∧ syscallUnits = 1401 ∧ units = 67922 ∧
    checkResourceBudget ⟨units,0⟩ 200000 = true := by decide +kernel

/-- Every memory access uses a base other than the frame pointer.
The only internal target is the leaf slot subroutine. -/
def noFrameAccess : Insn → Bool
  | .ldx _ _ src _ => src != 10
  | .stx _ dst _ _ | .stImm _ dst _ _ => dst != 10
  | .callImm toPc => toPc == 2114
  | .callReg _ | .lddw .. => false
  | _ => true

theorem frame :
    linkedText.all noFrameAccess = true ∧
    slotBody.all (fun i => match i with | .callImm _ => false | _ => true) = true := by
  decide +kernel

#trjitt_verify_axioms size_and_calls
#trjitt_verify_axioms frame
end PM60.Order
