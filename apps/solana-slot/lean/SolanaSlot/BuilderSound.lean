import SolanaSlot.Cones

namespace SolanaSlot.Cones
open Spliff.Circuits PositiveConeGram.TopLevel PositiveConeGram.SchwartzZippel
set_option autoImplicit false
set_option maxHeartbeats 2000000

variable {s : Shape}

/-- The same carry and parity wires are produced whether or not the caller
    wants the second result. -/
theorem codeInvariant_band (i j : Ref) {a : Machine s}
    (ha : CodeInvariant a) (hm : a.m < s.slots) :
    CodeInvariant (band i j a).2 ∧ (band i j a).2.m = a.m + 1 := by
  obtain ⟨he_vid, he_ev⟩ := read_code_sound ha i
  obtain ⟨hf_vid, hf_ev⟩ := read_code_sound ha j
  let e := a.read i; let f := a.read j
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
  refine ⟨?_, rfl⟩
  dsimp only [band, Machine.next]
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
      simp [e, f, compileDagRows, weakenRows, List.map_map, Function.comp_def, LinExpr.eval_weaken]
    · intro idx hk
      obtain ⟨hlt, henv⟩ := ha.2.2.2.2.2 idx hk
      exact ⟨by omega, henv⟩
  · exact Or.inl (by dsimp [Machine.step, Shape.wire]; omega)
  · intro w
    change evalCodeWire s.inputs s.slots code1 s.sample w (s.wire a.m) = (andOutWire e.w f.w).expr.eval w
    rw [evalCodeWire_wire s code1 w a.m (by omega)]
    simp [andOutWire, LinExpr.eval_var (a.m + 1) a.m (by omega)]

theorem codeInvariant_bandXor (i j : Ref) {a : Machine s}
    (ha : CodeInvariant a) (hm : a.m < s.slots) :
    CodeInvariant (bandXor i j a).2 ∧ (bandXor i j a).2.m = a.m + 1 := by
  let x := a.read i
  let y := a.read j
  let op := [(x.id,(1 : Int)),(y.id,1),(s.wire a.m,-2)]
  refine ⟨?_, rfl⟩
  dsimp only [bandXor]
  apply codeInvariant_save
  · exact (codeInvariant_band i j ha hm).1
  · exact Or.inr (by dsimp [Machine.next,Machine.save,Machine.step,Code.emit,Shape.temp]; simp)
  · intro w
    change evalCodeWire s.inputs s.slots (a.code.emit op) s.sample w (s.temp a.code) =
      (andVirtualXorWire x.w y.w).expr.eval w
    rw [evalCodeWire_emit_self]
    simp only [op,x,y,evalOpTerm,(read_code_sound ha i).2 w,(read_code_sound ha j).2 w,
      evalCodeWire_wire s a.code w a.m hm,andVirtualXorWire,LinExpr.eval_comb,
      LinExpr.eval_weaken,LinExpr.eval_var (a.m + 1) a.m (by omega)]
    omega

theorem codeInvariant_publicPinBit (i : Ref) {a : Machine s} (ha : CodeInvariant a) :
    CodeInvariant (publicPinBit i a).2 := by
  let t := a.read i
  let op : Op := [(t.id,2),(1,-2)]
  let neg : Op := [(t.id,-2),(1,2)]
  let c := a.code.emit op
  let d := c.emit neg
  have hsz : a.code.ops.size ≤ d.ops.size := by simp [d,c]; omega
  have hlt : s.temp a.code < s.temp c := by simp [Shape.temp,c]
  have stable (id : Nat) (h : id < s.temp a.code) (w : Vec) :
      evalCodeWire s.inputs s.slots d s.sample w id =
      evalCodeWire s.inputs s.slots a.code s.sample w id := by
    rw [evalCodeWire_emit_lt s c neg _ _ _ (Nat.lt_trans h hlt),
        evalCodeWire_emit_lt s a.code op _ _ _ h]
  dsimp only [publicPinBit]
  apply codeInvariant_step ha
  · exact ha.1
  · exact hsz
  · exact stable
  · intro r hr
    change r ∈ ((a.code.rows.push (s.temp a.code)).push (s.temp c)).toList at hr
    simp only [Array.toList_push,List.mem_append,List.mem_singleton] at hr
    rcases hr with (hr | rfl) | rfl
    · exact (ha.2.2.1 r hr).mono (Nat.le_refl _) hsz
    · exact Or.inr (by simp [Shape.temp,Code.emit]; omega)
    · exact Or.inr (by simp [Shape.temp,Code.emit,c])
  · intro o ho
    exact (ha.2.2.2.1 o ho).mono (Nat.le_refl _) hsz
  · intro w
    have old : a.code.rows.toList.map (evalCodeWire s.inputs s.slots d s.sample w) =
        a.code.rows.toList.map (evalCodeWire s.inputs s.slots a.code s.sample w) :=
      List.map_congr_left (fun r hr => stable r ((ha.2.2.1 r hr).lt_temp ha.1) w)
    change ((a.code.rows.push (s.temp a.code)).push (s.temp c)).toList.map
      (evalCodeWire s.inputs s.slots d s.sample w) = _
    simp only [Array.toList_push,List.map_append,List.map,old,ha.2.2.2.2.1 w]
    rw [evalCodeWire_emit_lt s c neg _ _ _ hlt, evalCodeWire_emit_self s c neg,
        evalCodeWire_emit_self s a.code op]
    have ht := (read_code_sound ha i).1.lt_temp ha.1
    have ht' : evalCodeWire s.inputs s.slots c s.sample w (a.read i).id =
        (a.read i).w.expr.eval w :=
      (evalCodeWire_emit_lt s a.code op s.sample w _ ht).trans ((read_code_sound ha i).2 w)
    simp only [compileDagRows,List.map_append,List.map,op,neg,t,evalOpTerm,
      evalCodeWire_one,ht',
      (read_code_sound ha i).2 w,LinExpr.eval_comb,LinExpr.eval_const,boolToInt]
    simp [List.append_assoc]
    <;> omega
  · exact ha.2.2.2.2.2

/-- Packing preserves soundness provided every omitted row is already a
    tied input. The emitter checks this condition before serialization. -/
theorem packedCone_sound_over_Z {a : Machine s} (key : String) (ha : CodeInvariant a)
    (hm : a.m = s.slots)
    (cover : ∀ k, FreshInputs a.dag k = false → k < s.ties)
    (omitted : ∀ r ∈ a.code.rows.toList.take (a.code.rows.toList.length - a.m),
      ∃ j, j < s.ties ∧ j < s.slots ∧ r = s.wire j)
    (out : Nat → Bool) (w : Vec)
    (sat : evalCone (packedCone key a) s.sample out w = true) :
    (∀ i, i < a.m → w i = witnessOfDag a.dag s.sample i) ∧ evalDag a.dag s.sample = true := by
  simp only [evalCone,Bool.and_eq_true,List.all_eq_true,List.mem_range,decide_eq_true_eq] at sat
  obtain ⟨⟨⟨_,rows⟩,ties⟩,_⟩ := sat
  have valid : ∀ r ∈ a.code.rows.toList,
      evalCodeWire s.inputs s.slots a.code s.sample w r = 0 ∨
      evalCodeWire s.inputs s.slots a.code s.sample w r = 1 := by
    intro r hr
    rw [← List.take_append_drop (a.code.rows.toList.length - a.m) a.code.rows.toList] at hr
    rcases List.mem_append.mp hr with h | h
    · obtain ⟨j,hj,hslot,rfl⟩ := omitted r h
      rw [evalCodeWire_wire s a.code w j hslot,ties j hj]
      cases s.sample j <;> decide
    · have hrow := rows r h
      simpa only [packedCone,ConeDesc.evalWire,ConeDesc.ofMachine,hm,evalCodeWire] using hrow
  obtain ⟨_,wit,ok,_⟩ := machine_code_compileDag_sound_over_Z ha cover w valid ties
  exact ⟨wit,ok⟩

/-- A concrete two-input instance of the custom gate, including the input
    ties and both output ports. No invariant is assumed of the caller. -/
def gateShape (bits : Nat → Bool) : Shape := ⟨2,3,2,bits⟩

def gateRun (bits : Nat → Bool) : Machine (gateShape bits) :=
  let a := (input (start (gateShape bits))).2
  let b := (input a).2
  let c := (bandXor 0 1 b).2
  (output 3 (output 2 c).2).2

theorem gate_sound_over_Z (bits out : Nat → Bool) (w : Vec)
    (sat : evalCone (ConeDesc.ofMachine "bandXor" (gateRun bits)) bits out w = true) :
    (∀ i, i < 3 → w i = witnessOfDag (gateRun bits).dag bits i) ∧
    out 0 = (bits 0 && bits 1) ∧ out 1 = xor (bits 0) (bits 1) := by
  have ha := (codeInvariant_input (codeInvariant_start (gateShape bits)) (by change 0 < 3; decide)).1
  have hb := (codeInvariant_input ha (by change 1 < 3; decide)).1
  have hc := (codeInvariant_bandXor 0 1 hb (by exact Nat.lt_succ_self 2)).1
  have hd := (codeInvariant_output 3 (codeInvariant_output 2 hc).1).1
  have cover : ∀ k, FreshInputs (gateRun bits).dag k = false → k < 2 := by
    intro k hk
    change FreshInputs (.inputBit (.inputBit (.empty (numIn := 2)) 0) 1) k = false at hk
    simp [FreshInputs] at hk
    omega
  obtain ⟨_, wit, _, ports⟩ := evalCone_sound_over_Z (a := gateRun bits)
    "bandXor" hd rfl cover #[2,3] rfl out w sat
  exact ⟨wit, ports 0 (by decide), ports 1 (by decide)⟩

end SolanaSlot.Cones
