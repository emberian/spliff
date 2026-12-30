-- SPDX-License-Identifier: AGPL-3.0-only
import Splices

namespace PM60
open Sinter.Splice
set_option maxRecDepth 65536
set_option maxHeartbeats 6000000

theorem costs : pm60MulSplice.bodyCuBound = 79 ∧ pm60Slot8MulSplice.bodyCuBound = 5880 ∧
    pm60MulSplice.stackBytes = 0 ∧ pm60Slot8MulSplice.stackBytes = 0 := by decide +kernel

theorem accepts :
    checkSpliceWeave pm60MulSplice (args.take 3) scalarRegs [8] = true ∧
    checkSpliceWeave pm60MulSplice (inPlace.take 3) scalarRegs [8] = true ∧
    checkSpliceWeave pm60Slot8MulSplice args slotRegs [] = true ∧
    checkSpliceWeave pm60Slot8MulSplice inPlace slotRegs [] = true := by decide +kernel

def shared (b : SpliceRegBinding) : SpliceRegBinding :=
  {b with sliceRegs := [2,2,3,4].take b.sliceRegs.length}

theorem shared_register :
    checkSpliceWeave pm60MulSplice (inPlace.take 3) (shared scalarRegs) [8] = true ∧
    checkSpliceWeave pm60Slot8MulSplice inPlace (shared slotRegs) [] = true ∧
    checkSpliceWeave pm60Slot8MulSplice args (shared slotRegs) [] = false := by decide +kernel

/-- #tooth Move the 8-byte output store just past the end of its declared slice. -/
theorem tooth_footprint :
    let sp := pm60MulSplice
    let shifted := {sp with emitBody := fun b =>
      (sp.emitBody b).dropLast ++ [.stx .b8 1 4 8]}
    checkSpliceWeave sp (args.take 3) scalarRegs [] = true ∧
    checkSpliceWeave shifted (args.take 3) scalarRegs [] = false := by decide +kernel

#trjitt_verify_axioms tooth_footprint
#trjitt_verify_axioms shared_register
#trjitt_verify_axioms costs
#trjitt_verify_axioms accepts
end PM60
