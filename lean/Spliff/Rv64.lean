import Spliff.Circuits
namespace Spliff.Circuits
open PositiveConeGram.TopLevel PositiveConeGram.SchwartzZippel PositiveConeGram.Gates
open Route Fragment

/-! An RV64IM basic block on three 64-bit registers,

    mul x4, x1, x2
    add x5, x4, x3
    xor x6, x5, x2

built from the full adder of `Spliff.Builder`. The multiplier is schoolbook
shift-and-add: row `i` adds `x1 * 2^i` into the accumulator when bit `i` of `x2`
is set, with a ripple carry that drops out at bit 64. -/

def rvReference (x y z : Nat) : Nat := ((x * y + z) ^^^ y) % 2 ^ 64

variable {X : Port}

/-- The low `k` wires of a word. -/
def rvPrefix (r : Route X wordP) : Nat → Route X wordP
  | 0 => empty
  | k + 1 => (rvPrefix r k).snoc (r.wire k)

/-- The three input registers and the accumulator. -/
abbrev rvState := pair bank wordP
abbrev rvCarry := pair bit wordP

/-- Bit `i + t` of row `i`: the partial product bit, then the accumulator
    bit, the product bit and the carry through one full adder. -/
def rvMulStep (i t : Nat) : Fragment 2 (pair rvState rvCarry) rvCarry :=
  let a := here (X := pair rvState rvCarry)
  let x := a.fst.fst.word 0
  let y := a.fst.fst.word 1
  let p := (adder.feed ((x.wire t).three (y.wire i) (constBit false))).map here.fst
  let f := p.keep.seq (adder.feed
    ((here.fst.fst.snd.wire (i + t)).three here.snd here.fst.snd.fst))
  f.keep.map (here.snd.fst.both (here.fst.snd.snd.snoc here.snd.snd))

def rvMulRow (i : Nat) : Fragment (2 * (64 - i)) rvState rvState :=
  (scan ((constBit false).both (rvPrefix here.snd i)) (rvMulStep i) (64 - i)).keep.map
    (here.fst.fst.both here.snd.snd)

def rvMulCost : Nat → Nat
  | 0 => 0
  | k + 1 => rvMulCost k + 2 * (64 - k)

def rvMulRows : (k : Nat) → Fragment (rvMulCost k) rvState rvState
  | 0 => here.pure
  | k + 1 => (rvMulRows k).seq (rvMulRow k)

def rvXorBit (i : Nat) : Fragment 1 rvState bit :=
  (adder.feed
    (((here (X := rvState)).snd.wire i).three ((here.fst.word 1).wire i) (constBit false))).map
      here.snd

def rvXor : Fragment 64 rvState wordP := tabulate rvXorBit 64

def rvBody : Fragment (rvMulCost 64 + 64) bank wordP :=
  ((rvMulRows 64).feed (here.both (here.word 2))).seq rvXor

/-- 192 tied input bits, then two slots for each of the 2,080 partial
    product bits and one for each output bit. -/
def rvShape (pub : Nat → Bool) : Shape := ⟨192, 4416, 192, pub⟩
def rvKey := "rv64im_mul_add_xor"
def rvProgram {s : Shape} : Build s Word := program true 64 3 rvBody
def rvRun (pub : Nat → Bool) : Word × Machine (rvShape pub) := rvProgram (start (rvShape pub))

theorem rvProgram_certified (pub : Nat → Bool) :
    Certificate (rvRun pub) (rvBody.model (inputBank (rvShape pub) 64 3)) := by
  unfold rvRun rvProgram
  exact program_certificate (rvShape pub) true 64 3 rvBody rfl rfl (show 192 ≤ 4416 by decide)
    (show 192 + (rvMulCost 64 + 64) = 4416 by decide)

/-! ### The Boolean model is the basic block

The certificate ties the descriptor to `rvBody.model`. The rest of the file
shows that this model is `rvReference` on every input. -/

private theorem iterate_induct {α : Type} (step : Nat → α → α) (x : α) (P : Nat → α → Prop)
    (n : Nat) (h0 : P 0 x) (hs : ∀ i a, i < n → P i a → P (i + 1) (step i a)) :
    P n (iterate step x n) := by
  induction n with
  | zero => exact h0
  | succ k ih =>
    exact hs k _ (Nat.lt_succ_self k) (ih fun i a hi => hs i a (Nat.lt_succ_of_lt hi))

private theorem push_spec (v : Bits) (b : Bool) (h : v.data < 2 ^ v.size) :
    (v.push b).size = v.size + 1 ∧ (v.push b).data = v.data + b.toNat * 2 ^ v.size ∧
      (v.push b).data < 2 ^ (v.size + 1) := by
  have e : (v.push b).data = v.data + b.toNat * 2 ^ v.size := by
    simp only [Bits.push]
    rw [Nat.or_comm, ← Nat.shiftLeft_add_eq_or_of_lt h, Nat.shiftLeft_eq, Nat.add_comm]
  refine ⟨rfl, e, ?_⟩
  rw [e, Nat.pow_succ]
  cases b <;> simp <;> omega

private theorem mod_succ (a k : Nat) :
    a % 2 ^ (k + 1) = a % 2 ^ k + (a.testBit k).toNat * 2 ^ k := by
  rw [Nat.mod_pow_succ, Nat.toNat_testBit, Nat.mul_comm]

private theorem bits_eq {v : Bits} {n d : Nat} (hs : v.size = n) (hd : v.data = d) : v = ⟨n, d⟩ := by
  cases v; simp only at hs hd; rw [hs, hd]

private theorem rvPrefix_vals (r : Route X wordP) (v : X.V) (k : Nat) :
    ((rvPrefix r k).vals v).size = k ∧ ((rvPrefix r k).vals v).data = (r.vals v).data % 2 ^ k := by
  induction k with
  | zero => exact ⟨rfl, by simp [rvPrefix, empty, Nat.mod_one]⟩
  | succ k ih =>
    have lt : ((rvPrefix r k).vals v).data < 2 ^ ((rvPrefix r k).vals v).size := by
      rw [ih.1, ih.2]; exact Nat.mod_lt _ (Nat.two_pow_pos k)
    obtain ⟨sz, dt, _⟩ := push_spec _ ((r.vals v).data.testBit k) lt
    change (((rvPrefix r k).vals v).push ((r.vals v).data.testBit k)).size = k + 1 ∧
      (((rvPrefix r k).vals v).push ((r.vals v).data.testBit k)).data = _
    rw [sz, dt, ih.1, ih.2, mod_succ]
    exact ⟨rfl, rfl⟩

/-- One accumulator bit: the invariant of the ripple carry. -/
private theorem ripple (d u a p q t : Nat) (x y c : Bool)
    (h : d + c.toNat * u = a + p * q)
    (hu : u = t * q) :
    (d + (xor (xor x y) c).toNat * u) + ((x && y) || (x && c) || (y && c)).toNat * (2 * u) =
      (a + x.toNat * u) + (p + y.toNat * t) * q := by
  rw [Nat.add_mul, Nat.mul_assoc, ← hu]
  cases x <;> cases y <;> cases c <;> simp at h ⊢ <;> omega

/-- What a route reads for a bank word that is absent. -/
abbrev rvEmpty : Bits := ⟨0, 0⟩

theorem rvMulRow_model (i : Nat) (hi : i < 64) (ins : Array Bits) (acc : Bits)
    (hd : acc.data < 2 ^ 64) :
    (rvMulRow i).model (ins, acc) =
      (ins, ⟨64, (acc.data +
        (if (ins[1]?.getD rvEmpty).data.testBit i then (ins[0]?.getD rvEmpty).data else 0) * 2 ^ i) %
          2 ^ 64⟩) := by
  let x := (ins[0]?.getD rvEmpty).data
  let y := (ins[1]?.getD rvEmpty).data
  let p := if y.testBit i then x else 0
  have bit (t : Nat) : (x.testBit t && y.testBit i) = p.testBit t := by
    simp only [p]; cases y.testBit i <;> simp
  let step (t : Nat) (z : Bool × Bits) : Bool × Bits := (rvMulStep i t).model ((ins, acc), z)
  let init : Bool × Bits := (false, (rvPrefix (here (X := rvState)).snd i).vals (ins, acc))
  let P (t : Nat) (z : Bool × Bits) : Prop := z.2.size = i + t ∧ z.2.data < 2 ^ (i + t) ∧
    z.2.data + z.1.toNat * 2 ^ (i + t) = acc.data % 2 ^ (i + t) + p % 2 ^ t * 2 ^ i
  have inv : P (64 - i) (iterate step init (64 - i)) := by
    refine iterate_induct step init P (64 - i) ?_ ?_
    · obtain ⟨sz, dt⟩ := rvPrefix_vals (here (X := rvState)).snd (ins, acc) i
      refine ⟨sz, ?_, ?_⟩
      · rw [dt]; exact Nat.mod_lt _ (Nat.two_pow_pos i)
      · simp only [init, Nat.add_zero]; rw [dt]; simp [Nat.mod_one]; rfl
    · rintro t ⟨c, wd⟩ _ ⟨sz, lt, eq⟩
      simp only at sz lt eq
      have e : step t (c, wd) =
          (((acc.data.testBit (i + t) && p.testBit t) || (acc.data.testBit (i + t) && c) ||
              (p.testBit t && c)),
            wd.push (xor (xor (acc.data.testBit (i + t)) (p.testBit t)) c)) := by
        have raw : step t (c, wd) =
            (let b := (x.testBit t && y.testBit i) || (x.testBit t && false) ||
               (y.testBit i && false)
             let a := acc.data.testBit (i + t)
             ((a && b) || (a && c) || (b && c), wd.push (xor (xor a b) c))) := rfl
        rw [raw]
        simp only [Bool.and_false, Bool.or_false, bit t]
      rw [e]
      obtain ⟨psz, pdt, plt⟩ := push_spec wd
        (xor (xor (acc.data.testBit (i + t)) (p.testBit t)) c) (sz ▸ lt)
      rw [sz] at psz pdt plt
      refine ⟨psz, plt, ?_⟩
      simp only
      rw [pdt, ← Nat.add_assoc i t 1, mod_succ acc.data (i + t), mod_succ p t, Nat.pow_succ,
        Nat.mul_comm (2 ^ (i + t)) 2]
      exact ripple _ _ _ _ _ _ _ _ _ eq (by rw [Nat.pow_add, Nat.mul_comm])
  obtain ⟨sz, lt, eq⟩ := inv
  have n64 : i + (64 - i) = 64 := by omega
  rw [n64] at sz lt eq
  change (ins, (iterate step init (64 - i)).2) = _
  refine congrArg (Prod.mk ins) (bits_eq sz ?_)
  have split : 2 ^ (64 - i) * 2 ^ i = 2 ^ 64 := by rw [← Nat.pow_add, Nat.add_comm, n64]
  rw [Nat.mod_eq_of_lt hd, ← Nat.mul_mod_mul_right, split] at eq
  have := congrArg (· % 2 ^ 64) eq
  simp only [Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt lt, Nat.add_mod_mod] at this
  exact this

theorem rvMulRows_model (k : Nat) (hk : k ≤ 64) (ins : Array Bits) (acc : Bits)
    (hs : acc.size = 64) (hd : acc.data < 2 ^ 64) :
    (rvMulRows k).model (ins, acc) =
      (ins, ⟨64, (acc.data + (ins[0]?.getD rvEmpty).data * ((ins[1]?.getD rvEmpty).data % 2 ^ k)) %
        2 ^ 64⟩) := by
  induction k with
  | zero =>
    change (ins, acc) = _
    rw [Nat.pow_zero, Nat.mod_one, Nat.mul_zero, Nat.add_zero, Nat.mod_eq_of_lt hd]
    exact congrArg (Prod.mk ins) (bits_eq hs rfl)
  | succ k ih =>
    change (rvMulRow k).model ((rvMulRows k).model (ins, acc)) = _
    rw [ih (Nat.le_of_succ_le hk), rvMulRow_model k hk ins _ (Nat.mod_lt _ (Nat.two_pow_pos 64))]
    refine congrArg (Prod.mk ins) (congrArg (Bits.mk 64) ?_)
    simp only
    rw [Nat.mod_add_mod, mod_succ _ k, Nat.mul_add, Nat.add_assoc]
    cases (ins[1]?.getD rvEmpty).data.testBit k <;> simp

private theorem tabulate_model {n : Nat} (step : Nat → Fragment n X bit) (k : Nat) (y : X.V) :
    (tabulate step k).model y = iterate (fun i wd => wd.push ((step i).model y)) rvEmpty k := rfl

private theorem feed_seq_model {Y Z U : Port} {n m : Nat} (f : Fragment n Y Z) (r : Route X Y)
    (g : Fragment m Z U) (y : X.V) :
    ((f.feed r).seq g).model y = g.model (f.model (r.vals y)) := rfl

theorem rvXor_model (ins : Array Bits) (acc : Bits) :
    rvXor.model (ins, acc) = ⟨64, (acc.data ^^^ (ins[1]?.getD rvEmpty).data) % 2 ^ 64⟩ := by
  let y := (ins[1]?.getD rvEmpty).data
  let step (i : Nat) (wd : Bits) : Bits :=
    wd.push (xor (xor (acc.data.testBit i) (y.testBit i)) false)
  let P (k : Nat) (wd : Bits) : Prop := wd.size = k ∧ wd.data = (acc.data ^^^ y) % 2 ^ k
  have e : rvXor.model (ins, acc) = iterate step rvEmpty 64 := by
    unfold rvXor
    rw [tabulate_model]
    rfl
  have inv : P 64 (iterate step rvEmpty 64) := by
    refine iterate_induct step rvEmpty P 64 ?_ ?_
    · exact ⟨rfl, by simp [Nat.mod_one]⟩
    · rintro k wd _ ⟨sz, dt⟩
      have lt : wd.data < 2 ^ wd.size := by rw [sz, dt]; exact Nat.mod_lt _ (Nat.two_pow_pos k)
      obtain ⟨psz, pdt, _⟩ := push_spec wd (xor (xor (acc.data.testBit k) (y.testBit k)) false) lt
      refine ⟨psz.trans (congrArg (· + 1) sz), ?_⟩
      rw [pdt, sz, dt, mod_succ, Nat.testBit_xor, Bool.xor_false]
  rw [e]
  exact bits_eq inv.1 inv.2

/-- On three registers the model is the reference, for every input. -/
theorem rvBody_model (b : Array Bits) (hy : (b[1]?.getD rvEmpty).data < 2 ^ 64)
    (hs : (b[2]?.getD rvEmpty).size = 64) (hz : (b[2]?.getD rvEmpty).data < 2 ^ 64) :
    rvBody.model b =
      ⟨64, rvReference (b[0]?.getD rvEmpty).data (b[1]?.getD rvEmpty).data (b[2]?.getD rvEmpty).data⟩ := by
  have e : rvBody.model b = rvXor.model ((rvMulRows 64).model (b, b[2]?.getD rvEmpty)) := by
    have v : (here.both (here.word 2) : Route bank rvState).vals b = (b, b[2]?.getD rvEmpty) := rfl
    unfold rvBody
    rw [feed_seq_model, v]
  rw [e, rvMulRows_model 64 (Nat.le_refl _) b _ hs hz, rvXor_model, Nat.mod_eq_of_lt hy]
  refine congrArg (Bits.mk 64) (Nat.eq_of_testBit_eq fun j => ?_)
  simp only [rvReference, Nat.testBit_mod_two_pow, Nat.testBit_xor]
  rw [Nat.add_comm]
  cases decide (j < 64) <;> simp

/-! ### The descriptor computes the basic block -/

/-- Register `k`, read from its 64 tied public input bits. -/
def rvRegister (pub : Nat → Bool) (k : Nat) : Nat := (pack (fun j => pub (64 * k + j)) 64).data

theorem rvRegister_spec (pub : Nat → Bool) (k : Nat) :
    rvRegister pub k < 2 ^ 64 ∧ ∀ j, j < 64 → (rvRegister pub k).testBit j = pub (64 * k + j) := by
  obtain ⟨sz, fit, bits⟩ := pack_spec (fun j => pub (64 * k + j)) 64
  exact ⟨Nat.lt_pow_two_of_testBit _ fun i hi => fit i (sz ▸ hi), bits⟩

theorem rvRegister_eq (pub : Nat → Bool) (k v : Nat) (hv : v < 2 ^ 64)
    (h : ∀ j, j < 64 → pub (64 * k + j) = v.testBit j) : rvRegister pub k = v := by
  obtain ⟨lt, bits⟩ := rvRegister_spec pub k
  refine Nat.eq_of_testBit_eq fun j => ?_
  by_cases hj : j < 64
  · rw [bits j hj, h j hj]
  · have le : 2 ^ 64 ≤ 2 ^ j := Nat.pow_le_pow_right (by decide) (Nat.le_of_not_lt hj)
    rw [Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le lt le),
      Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hv le)]

theorem rvBody_inputBank (pub : Nat → Bool) :
    rvBody.model (inputBank (rvShape pub) 64 3) =
      ⟨64, rvReference (rvRegister pub 0) (rvRegister pub 1) (rvRegister pub 2)⟩ := by
  have get (k : Nat) (hk : k < 3) : (inputBank (rvShape pub) 64 3)[k]?.getD rvEmpty =
      pack (fun j => pub (64 * k + j)) 64 := by
    simp [inputBank, hk, rvShape]
  have fits (k : Nat) : (pack (fun j => pub (64 * k + j)) 64).data < 2 ^ 64 :=
    (rvRegister_spec pub k).1
  rw [rvBody_model _ (by rw [get 1 (by decide)]; exact fits 1)
    (by rw [get 2 (by decide)]; exact (pack_spec _ 64).1) (by rw [get 2 (by decide)]; exact fits 2),
    get 0 (by decide), get 1 (by decide), get 2 (by decide)]
  rfl

/-- Soundness over the integers, for every public input: an integer vector
    accepted by the emitted descriptor is the canonical Boolean trace, and
    its 64 public output bits are those of the basic block. -/
theorem rv64im_sound_over_Z (pub out : Nat → Bool) (w : Vec)
    (sat : evalCone (ConeDesc.ofMachine rvKey (rvRun pub).2) pub out w = true) :
    ExactRun (rvRun pub) out w ∧ ∀ j, j < 64 → out j =
      (rvReference (rvRegister pub 0) (rvRegister pub 1) (rvRegister pub 2)).testBit j := by
  have cert := rvProgram_certified pub
  have run := cert.sound rvKey out w sat
  refine ⟨run, fun j hj => ?_⟩
  obtain ⟨sz, _, live⟩ := cert.values
  rw [rvBody_inputBank] at sz live
  have lt : j < (rvRun pub).1.size := sz ▸ hj
  rw [run.2.2.2 j lt]
  exact (live j lt).2

/-- Completeness: the canonical witness is accepted with the output of the
    basic block. By soundness no other witness or output is. -/
theorem rv64im_round_trip (pub : Nat → Bool) :
    let out := (rvReference (rvRegister pub 0) (rvRegister pub 1) (rvRegister pub 2)).testBit
    let w := witnessOfDag (rvRun pub).2.dag pub
    evalCone (ConeDesc.ofMachine rvKey (rvRun pub).2) pub out w = true ∧
      ExactRun (rvRun pub) out w := by
  have cert := rvProgram_certified pub
  have ok := cert.complete rvKey
  rw [rvBody_inputBank] at ok
  exact ⟨ok, cert.sound rvKey _ _ ok⟩

/-- The output wires of the builder run carry `rvReference`, for all
    register values. -/
theorem rv64im_agrees (x y z : Nat) (hx : x < 2 ^ 64) (hy : y < 2 ^ 64) (hz : z < 2 ^ 64) :
    Agrees (rvRun (unpack #[x, y, z] 64)) (unpack #[x, y, z] 64) #[rvReference x y z] 64 := by
  have reg (k v : Nat) (hv : v < 2 ^ 64) (hk : #[x, y, z][k]? = some v) :
      rvRegister (unpack #[x, y, z] 64) k = v := by
    refine rvRegister_eq _ k v hv fun j hj => ?_
    simp only [unpack]
    rw [Nat.mul_add_div (by decide), Nat.div_eq_of_lt hj, Nat.add_zero, Nat.mul_add_mod,
      Nat.mod_eq_of_lt hj, hk, Option.getD_some]
  refine (rvProgram_certified _).kat_true ?_
  rw [rvBody_inputBank, reg 0 x hx rfl, reg 1 y hy rfl, reg 2 z hz rfl]
  simp only [matchesBits, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true, List.mem_range,
    beq_iff_eq]
  refine ⟨rfl, fun j hj => ?_⟩
  have lt : j < 64 := hj
  simp only [unpack]
  rw [Nat.div_eq_of_lt lt, Nat.mod_eq_of_lt lt]
  rfl

/-- Wrapping after MUL and ADD gives the same low word as truncating
once after the final XOR. -/
theorem rvReference_uint64 (x y z : UInt64) :
    rvReference x.toNat y.toNat z.toNat = ((x*y + z) ^^^ y).toNat := by
  rw [rvReference,Nat.xor_mod_two_pow,Nat.mod_eq_of_lt y.toNat_lt,UInt64.toNat_xor,
    UInt64.toNat_add,UInt64.toNat_mul,Nat.mod_add_mod]

/-- The three-instruction block accepts a proposed result on exactly
the 64 output wires, with no assumptions on the operand values. -/
def RvAccepts (x y z result : UInt64) : Prop :=
  let pub := unpack #[x.toNat,y.toNat,z.toNat] 64
  ∃ w, evalCone (ConeDesc.ofMachine rvKey (rvRun pub).2) pub result.toNat.testBit w = true

theorem rv64im_uint64_iff (x y z result : UInt64) :
    RvAccepts x y z result ↔ result = ((x*y + z) ^^^ y) := by
  let pub := unpack #[x.toNat,y.toNat,z.toNat] 64
  let expected := (x*y + z) ^^^ y
  have agree : Agrees (rvRun pub) pub #[expected.toNat] 64 := by
    unfold expected
    rw [← rvReference_uint64]
    exact rv64im_agrees _ _ _ x.toNat_lt y.toNat_lt z.toNat_lt
  have iff' (w : Vec) := kat_iff_pinned (rvProgram_certified pub)
    (show 192 ≤ 4416 by decide) rvKey agree w result.toNat.testBit
  have read (i : Nat) (hi : i < 64) : unpack #[expected.toNat] 64 i = expected.toNat.testBit i := by
    rw [unpack,Nat.div_eq_of_lt hi,Nat.mod_eq_of_lt hi]
    rfl
  constructor
  · rintro ⟨w,h⟩
    apply UInt64.toBitVec_inj.mp
    apply BitVec.eq_of_getLsbD_eq
    intro i hi
    have eq := ((iff' w).mp h).2 i hi
    rw [read i hi] at eq
    exact eq
  · rintro rfl
    exact ⟨witnessOfDag (rvRun pub).2.dag pub, (iff' _).mpr
      ⟨fun _ _ => rfl,fun i hi => (read i hi).symm⟩⟩

/-- The vector checked by the emitter before it writes any bytes. -/
theorem rvReference_vector :
    rvReference 0xffffffffffffffff 0x123456789abcdef 0x7777777777777777 = 0x7777776864606467 := by
  decide

/-! ### Whole-Guest Multi-Cycle RV64IM zkVM Execution & `MemCheck` Refinement -/

/-- Architectural state of the 64-bit RV64IM guest machine (`pc`, 32 64-bit general-purpose
    registers with `x0 = 0`, and word-addressed 32-bit RAM). -/
structure Rv64ArchState where
  pc   : BitVec 64
  regs : Fin 32 → BitVec 64
  mem  : BitVec 64 → BitVec 32

theorem Rv64ArchState.fields_spec (st : Rv64ArchState) :
    Rv64ArchState.mk st.pc st.regs st.mem = st := by
  cases st; rfl

/-- Architectural `x0 = 0` invariant. -/
def Rv64ArchState.wfX0 (st : Rv64ArchState) : Prop :=
  st.regs ⟨0, by decide⟩ = 0#64

/-- Register write respecting hardwired `x0 = 0` and advancing `pc` to `nextPc`. -/
def Rv64ArchState.stepReg (st : Rv64ArchState) (nextPc : BitVec 64)
    (rd : Fin 32) (val : BitVec 64) : Rv64ArchState :=
  { pc   := nextPc
    regs := fun r => if r.val = 0 then 0#64 else if r = rd then val else st.regs r
    mem  := st.mem }

/-- 32-bit RAM store advancing `pc` to `nextPc`. -/
def Rv64ArchState.stepStore32 (st : Rv64ArchState) (nextPc addr : BitVec 64)
    (val : BitVec 32) : Rv64ArchState :=
  { pc   := nextPc
    regs := st.regs
    mem  := fun a => if a = addr then val else st.mem a }

theorem Rv64ArchState.stepReg_wfX0 (st : Rv64ArchState) (nextPc : BitVec 64)
    (rd : Fin 32) (val : BitVec 64) :
    (st.stepReg nextPc rd val).wfX0 := by
  unfold wfX0 stepReg; simp

theorem Rv64ArchState.stepStore32_wfX0 {st : Rv64ArchState} (h : st.wfX0)
    (nextPc addr : BitVec 64) (val : BitVec 32) :
    (st.stepStore32 nextPc addr val).wfX0 := h

/-- Multi-cycle RV64IM guest instruction set coupling the verified `rv64im.cone` 64-bit
    multiply-add-xor block (`mulAddXor`), 32-bit unsigned loads (`lwu`), 32-bit stores (`sw`),
    and 64-bit conditional branches (`beq`). -/
inductive Rv64Insn where
  | mulAddXor (rd rs1 rs2 rs3 : Fin 32)
  | lwu       (rd rs1 : Fin 32) (imm : BitVec 64)
  | sw        (rs1 rs2 : Fin 32) (imm : BitVec 64)
  | beq       (rs1 rs2 : Fin 32) (offset : BitVec 64)
  deriving DecidableEq, Repr

abbrev Rv64Rom := BitVec 64 → Option Rv64Insn

/-- Single-cycle architectural transition `rv64Step`. -/
def rv64Step (rom : Rv64Rom) (st : Rv64ArchState) : Option Rv64ArchState :=
  match rom st.pc with
  | none => none
  | some (.mulAddXor rd rs1 rs2 rs3) =>
    let res := rvReference (st.regs rs1).toNat (st.regs rs2).toNat (st.regs rs3).toNat
    some (st.stepReg (st.pc + 4#64) rd (BitVec.ofNat 64 res))
  | some (.lwu rd rs1 imm) =>
    let addr := st.regs rs1 + imm
    let w32  := st.mem addr
    some (st.stepReg (st.pc + 4#64) rd (BitVec.ofNat 64 w32.toNat))
  | some (.sw rs1 rs2 imm) =>
    let addr := st.regs rs1 + imm
    let w32  := BitVec.ofNat 32 ((st.regs rs2).toNat % 2 ^ 32)
    some (st.stepStore32 (st.pc + 4#64) addr w32)
  | some (.beq rs1 rs2 offset) =>
    let nextPc := if st.regs rs1 == st.regs rs2 then st.pc + offset else st.pc + 4#64
    some { st with pc := nextPc }

/-- `N`-cycle deterministic RV64IM architectural execution. -/
def rv64ExecN (rom : Rv64Rom) : Nat → Rv64ArchState → Option Rv64ArchState
  | 0, st => some st
  | n + 1, st =>
    match rv64Step rom st with
    | none => none
    | some st' => rv64ExecN rom n st'

theorem rv64Step_preserves_wfX0 (rom : Rv64Rom) {st st' : Rv64ArchState}
    (hWf : st.wfX0) (hStep : rv64Step rom st = some st') :
    st'.wfX0 := by
  unfold rv64Step at hStep
  cases hRom : rom st.pc with
  | none => simp [hRom] at hStep
  | some insn =>
    rw [hRom] at hStep
    cases insn with
    | mulAddXor rd rs1 rs2 rs3 =>
      simp only [Option.some.injEq] at hStep
      rw [← hStep]; exact st.stepReg_wfX0 _ _ _
    | lwu rd rs1 imm =>
      simp only [Option.some.injEq] at hStep
      rw [← hStep]; exact st.stepReg_wfX0 _ _ _
    | sw rs1 rs2 imm =>
      simp only [Option.some.injEq] at hStep
      rw [← hStep]; exact st.stepStore32_wfX0 hWf _ _ _
    | beq rs1 rs2 offset =>
      simp only [Option.some.injEq] at hStep
      rw [← hStep]; exact hWf

/-- One cycle witness in a multi-cycle RV64IM zkVM execution trace (pure data fields). -/
structure Rv64CycleWitness where
  pre     : Rv64ArchState
  post    : Rv64ArchState
  insn    : Rv64Insn
  conePub : Nat → Bool
  coneOut : Nat → Bool
  coneWit : Vec

theorem Rv64CycleWitness.fields_spec (c : Rv64CycleWitness) :
    Rv64CycleWitness.mk c.pre c.post c.insn c.conePub c.coneOut c.coneWit = c := by
  cases c; rfl

/-- One sorted RAM access row authenticated by the positive-cone `MemCheck` address/timestamp
    monotonicity gadget (`memCheck_cone_no_teleport_iff`). -/
structure Rv64MemScanRow where
  addr        : BitVec 64
  clk         : Nat
  isWrite     : Bool
  valPrev     : BitVec 32
  valNext     : BitVec 32
  sameAddrBit : Int
  addrDiff    : List Int
  clkDiff     : List Int

theorem Rv64MemScanRow.fields_spec (m : Rv64MemScanRow) :
    Rv64MemScanRow.mk m.addr m.clk m.isWrite m.valPrev m.valNext
      m.sameAddrBit m.addrDiff m.clkDiff = m := by
  cases m; rfl

/-- Per-cycle positive-cone & memory-bus constraint predicate:
    every `.mulAddXor` cycle is verified directly over `ℤ` by `evalCone` on the real emitted
    `rvRun` descriptor (`rv64im.cone`, `4,416` rows)! -/
def ValidRv64CycleCone (rom : Rv64Rom) (c : Rv64CycleWitness) : Prop :=
  rom c.pre.pc = some c.insn ∧
  match c.insn with
  | .mulAddXor rd rs1 rs2 rs3 =>
    evalCone (ConeDesc.ofMachine rvKey (rvRun c.conePub).2) c.conePub c.coneOut c.coneWit = true ∧
    rvRegister c.conePub 0 = (c.pre.regs rs1).toNat ∧
    rvRegister c.conePub 1 = (c.pre.regs rs2).toNat ∧
    rvRegister c.conePub 2 = (c.pre.regs rs3).toNat ∧
    c.post = c.pre.stepReg (c.pre.pc + 4#64) rd (BitVec.ofNat 64 (pack c.coneOut 64).data)
  | .lwu rd rs1 imm =>
    ∃ addr : BitVec 64, addr.toNat = ((c.pre.regs rs1).toNat + imm.toNat) % 2^64 ∧
      (∀ j, j < 64 → c.coneOut j = (c.pre.mem addr).toNat.testBit j) ∧
      c.post.pc.toNat = (c.pre.pc.toNat + 4) % 2^64 ∧
      (∀ r, c.post.regs r = if r.val = 0 then 0#64 else if r = rd then
        BitVec.ofNat 64 (pack c.coneOut 64).data else c.pre.regs r) ∧
      ∀ a, c.post.mem a = c.pre.mem a
  | .sw rs1 rs2 imm =>
    ∃ addr : BitVec 64, addr.toNat = ((c.pre.regs rs1).toNat + imm.toNat) % 2^64 ∧
      c.post.pc.toNat = (c.pre.pc.toNat + 4) % 2^64 ∧
      (∀ r, c.post.regs r = c.pre.regs r) ∧
      (c.post.mem addr).toNat = (c.pre.regs rs2).toNat % 2^32 ∧
      ∀ a, a ≠ addr → c.post.mem a = c.pre.mem a
  | .beq rs1 rs2 offset =>
    let take := c.coneOut 0
    (take = true ↔ ∀ j, j < 64 →
      (c.pre.regs rs1).getLsbD j = (c.pre.regs rs2).getLsbD j) ∧
    c.post.pc.toNat = (c.pre.pc.toNat + if take then offset.toNat else 4) % 2^64 ∧
    (∀ r, c.post.regs r = c.pre.regs r) ∧ ∀ a, c.post.mem a = c.pre.mem a

/-- Inductive state-bus linking across `N` consecutive cycles from `initState` to `finalState`. -/
def LinkedRv64CycleChain (rom : Rv64Rom) :
    Rv64ArchState → List Rv64CycleWitness → Rv64ArchState → Prop
  | st, [], finalSt => finalSt = st
  | st, c :: cs, finalSt =>
    c.pre = st ∧ ValidRv64CycleCone rom c ∧ LinkedRv64CycleChain rom c.post cs finalSt

/-- Positive-cone `MemCheck` sorted RAM scan predicate over `64`-bit addresses and `32`-bit clocks:
    enforces `memCheck_cone_no_teleport_iff` on consecutive `(addr, clk)` rows plus read/write
    value forwarding. -/
def ValidRv64MemScan : List Rv64MemScanRow → Prop
  | [] => True
  | [m] => (m.isWrite = false → m.valNext = m.valPrev)
  | m0 :: m1 :: rest =>
    (m0.isWrite = false → m0.valNext = m0.valPrev) ∧
    m1.addrDiff.length = 64 ∧
    m1.clkDiff.length = 32 ∧
    (boolDefect m1.sameAddrBit + sumBoolDefect m1.addrDiff +
      sumBoolDefect (m1.addrDiff.map (fun b => m1.sameAddrBit + b)) = 0 ∧
     (m1.addr.toNat : Int) - (m0.addr.toNat : Int) = bitsToInt m1.addrDiff + 1 - m1.sameAddrBit) ∧
    (m1.sameAddrBit = 1 →
      sumBoolDefect m1.clkDiff = 0 ∧
      (m1.clk : Int) - (m0.clk : Int) = bitsToInt m1.clkDiff + 1 ∧
      m1.valPrev = m0.valNext) ∧
    ValidRv64MemScan (m1 :: rest)

private theorem pack_eq_of_testBit_eq (f : Nat → Bool) (v : Nat) (hv : v < 2 ^ 64)
    (hBits : ∀ j, j < 64 → f j = v.testBit j) :
    (pack f 64).data = v := by
  obtain ⟨sz, fit, pbits⟩ := pack_spec f 64
  have hlt : (pack f 64).data < 2 ^ 64 :=
    Nat.lt_pow_two_of_testBit _ fun i hi => fit i (sz ▸ hi)
  refine Nat.eq_of_testBit_eq fun j => ?_
  by_cases hj : j < 64
  · rw [pbits j hj, hBits j hj]
  · have le : 2 ^ 64 ≤ 2 ^ j := Nat.pow_le_pow_right (by decide) (Nat.le_of_not_lt hj)
    rw [Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hlt le),
        Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hv le)]

private theorem state_ext (s t : Rv64ArchState) (pc : s.pc.toNat = t.pc.toNat)
    (regs : ∀ r, s.regs r = t.regs r) (mem : ∀ a, s.mem a = t.mem a) : s = t := by
  cases s; cases t
  rw [Rv64ArchState.mk.injEq]
  exact ⟨BitVec.eq_of_toNat_eq pc, funext regs, funext mem⟩

theorem validRv64CycleCone_step (rom : Rv64Rom) (c : Rv64CycleWitness)
    (hCone : ValidRv64CycleCone rom c) :
    rv64Step rom c.pre = some c.post := by
  obtain ⟨hRom, hBody⟩ := hCone
  unfold rv64Step
  rw [hRom]
  cases hInsn : c.insn with
  | mulAddXor rd rs1 rs2 rs3 =>
    rw [hInsn] at hBody
    obtain ⟨hSat, hR0, hR1, hR2, hPost⟩ := hBody
    have hSound := (rv64im_sound_over_Z c.conePub c.coneOut c.coneWit hSat).2
    rw [hR0, hR1, hR2] at hSound
    have hRefLt : rvReference (c.pre.regs rs1).toNat (c.pre.regs rs2).toNat (c.pre.regs rs3).toNat < 2 ^ 64 := by
      unfold rvReference; exact Nat.mod_lt _ (Nat.two_pow_pos 64)
    have hPack := pack_eq_of_testBit_eq c.coneOut _ hRefLt hSound
    rw [hPost, hPack]
  | lwu rd rs1 imm =>
    rw [hInsn] at hBody
    obtain ⟨addr,ha,hbits,pc,regs,mem⟩ := hBody
    have eq : addr = c.pre.regs rs1 + imm := BitVec.eq_of_toNat_eq (ha.trans (BitVec.toNat_add ..).symm)
    subst addr
    have packed := pack_eq_of_testBit_eq c.coneOut _
      (BitVec.toNat_lt_twoPow_of_le (by decide : 32 ≤ 64)) hbits
    rw [packed] at regs
    exact congrArg some (state_ext _ _ (by dsimp only [Rv64ArchState.stepReg]; rw [BitVec.toNat_add]; exact pc.symm)
      (fun r => (regs r).symm) (fun a => (mem a).symm))
  | sw rs1 rs2 imm =>
    rw [hInsn] at hBody
    obtain ⟨addr,ha,pc,regs,val,mem⟩ := hBody
    have eq : addr = c.pre.regs rs1 + imm := BitVec.eq_of_toNat_eq (ha.trans (BitVec.toNat_add ..).symm)
    subst addr
    apply congrArg some
    apply state_ext
    · dsimp only [Rv64ArchState.stepStore32]
      rw [BitVec.toNat_add]; exact pc.symm
    · exact fun r => (regs r).symm
    · intro a
      simp only [Rv64ArchState.stepStore32]
      split
      · next e =>
        subst a
        apply BitVec.eq_of_toNat_eq
        rw [BitVec.toNat_ofNat, Nat.mod_mod, val]
      · next ne => exact (mem a ne).symm
  | beq rs1 rs2 offset =>
    rw [hInsn] at hBody
    obtain ⟨cmp,pc,regs,mem⟩ := hBody
    have take : c.coneOut 0 = true ↔ c.pre.regs rs1 = c.pre.regs rs2 :=
      ⟨fun h => BitVec.eq_of_getLsbD_eq (cmp.mp h), fun e => cmp.mpr (by simp [e])⟩
    simp only [take] at pc
    apply congrArg some
    apply state_ext
    · simp only [beq_iff_eq]
      split <;> rename_i h <;> simp only [h, ↓reduceIte, BitVec.toNat_add] at pc ⊢ <;> exact pc.symm
    · exact fun r => (regs r).symm
    · exact fun a => (mem a).symm

private theorem bitsToInt_nonneg_of_all_bool :
    ∀ (bs : List Int), (∀ b ∈ bs, b = 0 ∨ b = 1) → 0 ≤ bitsToInt bs
  | [], _ => Int.le_refl 0
  | b :: bs, h => by
    have hb := h b (.head _)
    have hbs := bitsToInt_nonneg_of_all_bool bs (fun x hx => h x (.tail _ hx))
    unfold bitsToInt
    rcases hb with rfl | rfl <;> omega

private theorem validRv64MemScan_no_teleport :
    ∀ (scan : List Rv64MemScanRow), ValidRv64MemScan scan →
      ∀ k (hk : k + 1 < scan.length),
        let m0 := scan[k]'(Nat.lt_of_succ_lt hk)
        let m1 := scan[k + 1]'hk
        (m0.addr.toNat < m1.addr.toNat) ∨
        (m0.addr = m1.addr ∧ m0.clk < m1.clk ∧ m1.valPrev = m0.valNext)
  | [], _, k, hk => by simp at hk
  | [_], _, k, hk => by simp at hk
  | m0 :: m1 :: rest, hValid, k, hk => by
    obtain ⟨_, hLenA, _, hConeA, hWhenSame, hTail⟩ := hValid
    cases k with
    | zero =>
      dsimp only [List.getElem_cons_zero, List.getElem_cons_succ]
      have hm := (memCheck_cone_no_teleport_iff 64 (m0.addr.toNat : Int) (m1.addr.toNat : Int)
        m1.sameAddrBit m1.addrDiff hLenA).mp hConeA
      rcases hm.2.2 with ⟨hs1, hAddrEq, _⟩ | ⟨_, hAddrLt, _, _⟩
      · obtain ⟨hClkBits, hClkEq, hValEq⟩ := hWhenSame hs1
        have hBitsNonneg : 0 ≤ bitsToInt m1.clkDiff :=
          bitsToInt_nonneg_of_all_bool _ ((sumBoolDefect_eq_zero_iff _).mp hClkBits)
        right
        have hNatEq : m1.addr.toNat = m0.addr.toNat := by omega
        exact ⟨BitVec.eq_of_toNat_eq hNatEq.symm, by omega, hValEq⟩
      · left; omega
    | succ k' =>
      have hk' : k' + 1 < (m1 :: rest).length := by simp only [List.length_cons] at hk ⊢; omega
      exact validRv64MemScan_no_teleport (m1 :: rest) hTail k' hk'

/-- Did any `.sw` instruction in `trace` write to word address `addr`? -/
def rv64TraceTouchesAddr (addr : BitVec 64) : List Rv64CycleWitness → Bool
  | [] => false
  | c :: cs =>
    let hit := match c.insn with
      | .sw rs1 _ imm => c.pre.regs rs1 + imm == addr
      | _ => false
    hit || rv64TraceTouchesAddr addr cs

/-- Only the access payload is permuted. Scan-local difference bits
are absent from the execution-order bus. -/
structure Rv64Access where
  addr : BitVec 64
  clk : Nat
  write : Bool
  before : BitVec 32
  after : BitVec 32

def Rv64MemScanRow.access (m : Rv64MemScanRow) : Rv64Access :=
  ⟨m.addr,m.clk,m.isWrite,m.valPrev,m.valNext⟩

def rv64Accesses : Nat → List Rv64CycleWitness → List Rv64Access
  | _, [] => []
  | clk, c :: cs =>
    let tail := rv64Accesses (clk+1) cs
    match c.insn with
    | .lwu _ r imm =>
      let a := c.pre.regs r + imm
      ⟨a,clk,false,c.pre.mem a,c.post.mem a⟩ :: tail
    | .sw r _ imm =>
      let a := c.pre.regs r + imm
      ⟨a,clk,true,c.pre.mem a,c.post.mem a⟩ :: tail
    | _ => tail

private theorem stores_on_bus (addr : BitVec 64) (clk : Nat) (cs : List Rv64CycleWitness)
    (none : ∀ e ∈ rv64Accesses clk cs, e.addr = addr → e.write = false) :
    rv64TraceTouchesAddr addr cs = false := by
  induction cs generalizing clk with
  | nil => rfl
  | cons c cs ih =>
    rw [rv64TraceTouchesAddr, Bool.or_eq_false_iff]
    rw [rv64Accesses] at none
    cases h : c.insn <;> rw [h] at none
    · exact ⟨rfl,ih _ none⟩
    · exact ⟨rfl,ih (clk+1) fun e he => none e (.tail _ he)⟩
    · refine ⟨?_,ih (clk+1) fun e he => none e (.tail _ he)⟩
      apply beq_eq_false_iff_ne.mpr
      intro eq
      exact Bool.noConfusion (none _ (.head _) eq)
    · exact ⟨rfl,ih _ none⟩

/-- **Multi-cycle soundness for the four modeled operations
    (`rv64_zkvm_whole_execution_soundness`)**:
    Composes per-cycle `rv64im.cone` integer verification (`rv64im_sound_over_Z`), state-bus
    register/PC linking (`LinkedRv64CycleChain`), and `MemCheck` sorted RAM scan soundness
    (`ValidRv64MemScan` via `memCheck_cone_no_teleport_iff`) into one whole-guest refinement guarantee:
    1. Exact `N`-cycle deterministic execution: `rv64ExecN rom trace.length initState = some finalState`,
    2. Preservation of hardwired `x0 = 0#64`: `finalState.wfX0`,
    3. Strict `(addr, clk)` RAM monotonicity & write-to-read value forwarding with zero teleportation
       across every consecutive pair in `memScan`, AND
    4. Exact frame preservation on every unstored RAM address:
       `rv64TraceTouchesAddr addr trace = false → finalState.mem addr = initState.mem addr`! -/
theorem rv64_zkvm_whole_execution_soundness
    (rom : Rv64Rom) (initState finalState : Rv64ArchState)
    (trace : List Rv64CycleWitness) (memScan : List Rv64MemScanRow)
    (hInitX0 : initState.wfX0)
    (hChain : LinkedRv64CycleChain rom initState trace finalState)
    (bus : (rv64Accesses 0 trace).Perm (memScan.map Rv64MemScanRow.access))
    (hMem : ValidRv64MemScan memScan) :
    rv64ExecN rom trace.length initState = some finalState ∧
    finalState.wfX0 ∧
    (∀ k (hk : k + 1 < memScan.length),
      let m0 := memScan[k]'(Nat.lt_of_succ_lt hk)
      let m1 := memScan[k + 1]'hk
      (m0.addr.toNat < m1.addr.toNat) ∨
      (m0.addr = m1.addr ∧ m0.clk < m1.clk ∧ m1.valPrev = m0.valNext)) ∧
    (∀ addr : BitVec 64, (∀ m ∈ memScan, m.addr = addr → m.isWrite = false) →
        finalState.mem addr = initState.mem addr) ∧
    (∀ addr : BitVec 64,
      rv64TraceTouchesAddr addr trace = false → finalState.mem addr = initState.mem addr) := by
  have hExecAndFrame :
      ∀ (st : Rv64ArchState) (cs : List Rv64CycleWitness),
        st.wfX0 →
        LinkedRv64CycleChain rom st cs finalState →
        rv64ExecN rom cs.length st = some finalState ∧
        finalState.wfX0 ∧
        (∀ addr : BitVec 64,
          rv64TraceTouchesAddr addr cs = false → finalState.mem addr = st.mem addr) := by
    intro st cs
    induction cs generalizing st with
    | nil =>
      intro hWf hLink
      subst hLink
      exact ⟨rfl, hWf, fun _ _ => rfl⟩
    | cons c rest ih =>
      intro hWf hLink
      obtain ⟨hPreEq, hCone, hRest⟩ := hLink
      subst hPreEq
      have hStep := validRv64CycleCone_step rom c hCone
      have hPostWf := rv64Step_preserves_wfX0 rom hWf hStep
      obtain ⟨hRestExec, hFinalWf, hRestFrame⟩ := ih c.post hPostWf hRest
      refine ⟨?_, hFinalWf, ?_⟩
      · simp only [List.length_cons, rv64ExecN, hStep]
        exact hRestExec
      · intro addr hUnt
        simp only [rv64TraceTouchesAddr, Bool.or_eq_false_iff] at hUnt
        rw [hRestFrame addr hUnt.2]
        unfold rv64Step at hStep
        rw [hCone.1] at hStep
        cases hi : c.insn <;> rw [hi] at hStep hUnt <;>
          simp only [Option.some.injEq] at hStep <;> rw [← hStep]
        · rfl
        · rfl
        · simp only [beq_eq_false_iff_ne] at hUnt
          simp [Rv64ArchState.stepStore32, Ne.symm hUnt.1]
  obtain ⟨hEx, hWfF, hFr⟩ := hExecAndFrame initState trace hInitX0 hChain
  refine ⟨hEx, hWfF, validRv64MemScan_no_teleport memScan hMem, ?_, hFr⟩
  intro addr quiet
  apply hFr addr
  apply stores_on_bus addr 0
  intro e he
  obtain ⟨m,hm,rfl⟩ := List.mem_map.mp (bus.mem_iff.mp he)
  exact quiet m hm

/-- Kernel-checked 4-instruction RV64IM guest execution vector exercising `.mulAddXor`, `.sw`,
    `.lwu`, and `.beq` (including `x0 = 0` hardwiring). -/
theorem rv64_four_cycle_guest_kat :
    let rom : Rv64Rom := fun pc =>
      if pc == 0#64  then some (.mulAddXor ⟨4, by decide⟩ ⟨1, by decide⟩ ⟨2, by decide⟩ ⟨3, by decide⟩)
      else if pc == 4#64  then some (.sw ⟨0, by decide⟩ ⟨4, by decide⟩ 0x100#64)
      else if pc == 8#64  then some (.lwu ⟨5, by decide⟩ ⟨0, by decide⟩ 0x100#64)
      else if pc == 12#64 then some (.beq ⟨5, by decide⟩ ⟨5, by decide⟩ 16#64)
      else none
    let st0 : Rv64ArchState :=
      { pc   := 0#64
        regs := fun r =>
          if r.val == 1 then 7#64
          else if r.val == 2 then 9#64
          else if r.val == 3 then 5#64
          else 0#64
        mem  := fun _ => 0#32 }
    (match rv64ExecN rom 4 st0 with
     | none => false
     | some stF =>
       (stF.pc == 28#64) &&
       (stF.regs ⟨0, by decide⟩ == 0#64) &&
       (stF.regs ⟨4, by decide⟩ == 77#64) &&
       (stF.regs ⟨5, by decide⟩ == 77#64) &&
       (stF.mem 0x100#64 == 77#32) &&
       (stF.mem 0x200#64 == 0#32)) = true := by
  decide +kernel

end Spliff.Circuits
