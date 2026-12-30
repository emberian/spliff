-- SPDX-License-Identifier: AGPL-3.0-only
import Field
import Sinter.Splice.NativeContract

set_option autoImplicit false
set_option linter.unusedSimpArgs false
set_option maxHeartbeats 2800000
set_option maxRecDepth 8192
namespace PM60.Native
open Sinter.Splice Sinter.Backend Sinter.Ir
open ZellicX86 ZellicX86.Decode
open Trjitt.Tactics.ZellicX86Sim Trjitt.Tactics.LnsymSim

def add2 (x y : F) := (hi x + hi y) ++ (lo x + lo y)

theorem lazy_add (x y : Limb) (a : x.toNat < 15 * P60) (b : y.toNat < P60) :
    (x+y).toNat = x.toNat + y.toNat ∧ (x+y).toNat < 16 * P60 ∧
    (x+y).toNat % P60 = (x.toNat % P60 + y.toNat) % P60 := by
  unfold P60 at *
  rw [BitVec.toNat_add, Nat.mod_eq_of_lt (by omega)]
  exact ⟨rfl,by omega,(Nat.mod_add_mod _ _ _).symm⟩

def xenc (d m : X86.V) : List Byte := [0x66,X86.rex d m,0x0f,0xd4,X86.modrm d m]

open X86 in
theorem xdecode (f : Fetch) (feat : Features) (r m : Byte)
    (hr : validRex r) (hm : m.toNat / 64 = 3) :
    Decode.decode feat (feed f [0x66,r,0x0f,0xd4,m]) =
      .ok (regular .paddq (dst r m) (src r m) 5) := by
  refine Eq.trans (b := finishResult (finishForm feat.hle { osz := true, rex := r.toNat } false 0xf 0xd4
    (some m.toNat) (some (.sse .paddq)) [.V, .W .dq] {}
    (feed f [0x66,r,0x0f,0xd4,m]) 5)) ?_ ?_
  · rcases hr with rfl|rfl|rfl|rfl <;> rfl
  simp only [finishForm, decodeRM, hm, ↓reduceIte, Bool.and_false, Bool.false_and, D_bind_eval, D_pure]
  rcases hr with rfl|rfl|rfl|rfl <;> rfl

theorem xstep (d m : X86.V) (p : Profile) (s : State)
    (ht : s.cpu.rflags.tf = false) (hr : s.cpu.rflags.rf = false)
    (h : FetchMatches (fetchByte p.feat s) (xenc d m)) :
    X86.instructionPlus p s = .pure (.running (X86.put s 5 (xmmOf d)
      (add2 (X86.read s (xmmOf d)) (X86.read s (xmmOf m)))) none) := by
  have hd : Decode.decode p.feat (fetchByte p.feat s) =
      .ok (X86.regular .paddq d.val m.val 5) := by
    obtain ⟨a,b,c,e⟩ := X86.fields d m
    rw [← X86.feed_eq h]
    exact (xdecode _ p.feat _ _ e c).trans (by rw [a,b])
  have hf : { s.cpu.rflags with rf := false } = s.cpu.rflags := by rw [← hr]
  simp only [X86.instructionPlus, ht, hd, instruction]
  simp only [State.modCpu, hf]
  rfl

def aenc (d m : A64.V) := A64.rr 0x4ee08400 d d m

def adec (d m : A64.V) : ArmInst :=
  .DPSFP (.Advanced_simd_three_same
    { Q := 1, U := 0, size := 3, Rm := m, opcode := 16, Rn := d, Rd := d })

theorem adecode (d m : A64.V) : decode_raw_inst (aenc d m) = some (adec d m) := by
  simp only [aenc, A64.rr, adec, decode_raw_inst, decode_data_proc_sfp,
    Trjitt.Tactics.bv_zeroExtend_eq_setWidth, Trjitt.Tactics.bv_extractLsb'_or,
    trjittLnsymExtractSimproc, BitVec.reduceOr, BitVec.zero_or, BitVec.or_zero,
    BitVec.reduceEq, BitVec.reduceNe, trjittBvBeqConstSimproc,
    Bool.true_and, Bool.and_true, Bool.false_and, Bool.and_false, ite_true, ite_false]
  <;> try rfl

theorem lanes (x y : F) : DPSFP.binary_vector_op 64 BitVec.add x y = add2 x y := by
  change DPSFP.binary_vector_op_aux 0 2 64 _ _ _ _ = _
  rw [DPSFP.binary_vector_op_aux_of_lt (by decide), DPSFP.binary_vector_op_aux_of_lt (by decide),
      DPSFP.binary_vector_op_aux_of_not_lt (by decide)]
  change BitVec.partInstall (0 + 64) 64 (hi x + hi y)
    (BitVec.partInstall 0 64 (lo x + lo y) (0 : F)) = _
  rw [BitVec.partInstall_partInstall, BitVec.partInstall_eq]
  rfl

theorem astep (d m : A64.V) (s : ArmState) (ok : read_err s = .None)
    (h : fetch_inst (read_pc s) s = some (aenc d m)) :
    stepi s = A64.put s d (add2 (read_sfp 128 d s) (read_sfp 128 m s)) := by
  simp only [stepi, ok, h, adecode, ← lanes]
  rfl

abbrev B := Site 0 2
def effects : Effects 0 2 := {clobbersSimd := [0], outSimd := [0]}
def spec (v : Values 0 2) : Values 0 2 :=
  {v with simd := fun i => if i = 0 then add2 (v.simd 0) (v.simd 1) else v.simd i}

def kernel : NativeSpliceSpec 0 2 where
  toEffects := effects
  spec := spec
  emitX64 b := xenc (b.xv 0) (b.xv 1)
  emitArm64 b := A64.le (aenc (b.av 0) (b.av 1))
  stepsX64 := 1
  stepsArm64 := 1
  wholeWords _ := rfl
  aligned := by
    intro b tail
    have h : A64.words (A64.le (aenc (b.av 0) (b.av 1))) = [aenc (b.av 0) (b.av 1)] :=
      A64.words_le _ []
    rw [A64.words_le, h]
    rfl
  refineX64 := by
    intro b _ p s ht hr code
    let d := xmmOf (b.xv 0)
    let v := add2 ((b.readsX s).simd 0) ((b.readsX s).simd 1)
    refine ⟨X86.put s 5 d v, ?_, rfl,rfl,rfl,rfl,⟨by simp [effects],?_⟩,fun _ _ => rfl,?_,fun _ => rfl⟩
    · rw [X86.steps, xstep _ _ _ _ ht hr code.toFetchMatches]
      rfl
    · intro i hi
      simp only [effects,List.mem_singleton] at hi
      subst i
      exact (X86.read_put s 5 d d v).trans (ite_eq_left rfl)
    · intro j hj
      exact ite_eq_right (hj 0 (by simp [effects]))
  refineArm64 := by
    intro b _ s ok code
    have h : A64.words (A64.le (aenc (b.av 0) (b.av 1))) = [aenc (b.av 0) (b.av 1)] :=
      A64.words_le _ []
    rw [h] at code
    rw [run_opener_general, astep _ _ _ ok code.fetch_zero]
    simp only [_root_.run]
    refine ⟨?_, A64.pc_put .., ?_, ?_, ⟨by simp [effects],?_⟩,?_,?_,?_⟩
    · unfold read_err at *
      simp [A64.put, write_pc, write_sfp, r_of_w_different, ok]
    · simp only [A64.put, write_pc, write_sfp, ArmState.mem_w_eq_mem]
    · simp only [A64.put, write_pc, write_sfp, w_program]
    · intro i hi
      simp only [effects,List.mem_singleton] at hi
      subst i
      dsimp only [Site.readsA, A64.view]
      rw [A64.read_put, ite_eq_left rfl]
      rfl
    · intro j _
      simp [read_gpr, A64.put, write_pc, write_sfp, r_of_w_different]
    · intro j hj
      rw [A64.read_put, ite_eq_right (hj 0 (by simp [effects]))]
    · intro _ j
      simp [read_flag, A64.put, write_pc, write_sfp, r_of_w_different]

def block : SinterFunc :=
  SinterFunc.ofSlots "pm60_pair_sum" 3 .i64 #[.v128,.v128,.i64,.tok]
    #[{startOp := 0, endOp := 1, paramsOff := 0, paramsCnt := 3, tokParam := 3}]
    #[.ret .i64 2 3] #[0,1,2]

def allocated : B where
  xp := linearScanAlloc block 10 12
  ap := linearScanAlloc block 16 16
  gpr := Fin.elim0
  simd i := i.val.toUInt16
  liveThrough := [1,2]
  flagsLive := true

theorem fit : allocated.Fits kernel.toEffects := by decide +kernel
def image := weaveNativeSplice kernel allocated fit ⟨[],[]⟩
abbrev linked (b : B) (h : b.Fits kernel.toEffects) (tail : Image) :=
  weaveNativeSplice_sound kernel b h tail

def laneAt (x : F) (upper : Bool) := if upper then hi x else lo x

theorem add2_lanes (x y : F) (upper : Bool) :
    laneAt (add2 x y) upper = laneAt x upper + laneAt y upper := by
  apply BitVec.eq_of_getLsbD_eq_iff.mpr
  intro j hj
  cases upper
  · change (((hi x + hi y) ++ (lo x + lo y)).extractLsb' 0 64).getLsbD j = _
    rw [BitVec.getLsbD_extractLsb', bits_append (hi x + hi y) (lo x + lo y),
        Nat.zero_add, ite_eq_left hj]
    simp [hj, laneAt]
  · change (((hi x + hi y) ++ (lo x + lo y)).extractLsb' 64 64).getLsbD j = _
    rw [BitVec.getLsbD_extractLsb', bits_append (hi x + hi y) (lo x + lo y),
        ite_eq_right (by omega), Nat.add_sub_cancel_left]
    simp [hj, laneAt]

/-- Each output lane is a bounded integer sum whose residue is the
PM60 coefficient sum. This permits up to sixteen canonical summands. -/
theorem output_eq (a t : Values 0 2) (post : Outputs kernel.toEffects t (kernel.spec a))
    (i : Bool) (ha : (laneAt (a.simd 0) i).toNat < 15 * P60)
    (hb : (laneAt (a.simd 1) i).toNat < P60) :
    let out := (laneAt (t.simd 0) i).toNat
    out < 16 * P60 ∧
      out % P60 = ((laneAt (a.simd 0) i).toNat % P60 + (laneAt (a.simd 1) i).toNat) % P60 := by
  have result : t.simd 0 = add2 (a.simd 0) (a.simd 1) := post.2 0 (by decide)
  rw [result,add2_lanes]
  exact (lazy_add _ _ ha hb).2

theorem registers :
    allocated.xv 0 = 1 ∧ allocated.xv 1 = 0 ∧ allocated.av 0 = 1 ∧ allocated.av 1 = 0 ∧
    image.x64.length = 5 ∧ image.arm64.length = 4 := by decide +kernel

/-- #tooth Register allocation must protect the destination and the source. -/
theorem live_alias_refused :
    (bindSite kernel.toEffects {allocated with liveThrough := [0]}).isSome = false ∧
    (bindSite kernel.toEffects {allocated with simd := fun _ => 0}).isSome = false := by decide +kernel

#trjitt_verify_axioms registers
#trjitt_verify_axioms live_alias_refused
#trjitt_verify_axioms output_eq
#trjitt_verify_axioms lazy_add
#trjitt_verify_axioms xstep
#trjitt_verify_axioms astep
#trjitt_verify_axioms kernel
#trjitt_verify_axioms fit
#trjitt_verify_axioms linked
end PM60.Native
