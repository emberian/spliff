-- SPDX-License-Identifier: AGPL-3.0-only
import Field
import Machine

set_option autoImplicit false
set_option maxHeartbeats 4000000
set_option maxRecDepth 16384
namespace PM60
open Sinter.Splice Trjitt.Sbpf

/-! Registers 1 and 2 hold successive convolution coefficients, 3 and 4
hold extracted digits. Register 0 survives the multiply and can supply
the left operand of the twist. Offsets below are in bytes. -/
inductive Source where
  | pair (i j : Nat)
  | twist

def digit (r : R) : Nat → Code
  | 0 => [.imm .and r 1048575]
  | 1 => [.imm .rsh r 20, .imm .and r 1048575]
  | _ => [.imm .rsh r 40]

def term (src : Source) (x y : Nat) : Code :=
  let operands := match src with
    | .pair i j => [.ld 3 1 i] ++ digit 3 x ++ [.ld 4 2 j] ++ digit 4 y
    | .twist => [.reg .mov 3 0] ++ digit 3 x ++
        [.imm .mov 4 (Int32.ofNat ((ZETA16 / radix^y) % radix))]
  operands ++ [.reg .mul 3 4]

def reduce (d : R) : Code :=
  [.imm .mov 4 1073741824, .imm .lsh 4 30, .imm .add 4 (-399), .reg .mod d 4]

def partials (src : Source) : Code :=
  term src 1 2 ++ [.reg .mov 1 3] ++ term src 2 1 ++
  [.reg .add 1 3, .imm .mul 1 399] ++ term src 0 0 ++ [.reg .add 1 3] ++
  term src 2 2 ++ [.reg .mov 2 3, .imm .mul 2 399] ++
  term src 0 1 ++ [.reg .add 2 3] ++ term src 1 0 ++
  [.reg .add 2 3, .reg .mov 3 2, .imm .and 3 1048575, .imm .lsh 3 20,
   .reg .add 1 3, .imm .rsh 2 20] ++
  term src 0 2 ++ [.reg .add 2 3] ++
  term src 1 1 ++ [.reg .add 2 3] ++ term src 2 0 ++
  [.reg .add 2 3, .reg .mov 3 2, .imm .and 3 1048575, .imm .lsh 3 40,
   .reg .add 1 3, .imm .rsh 2 20, .imm .mul 2 399, .reg .add 1 2]

def product (src : Source) : Code := partials src ++ reduce 1

def load (o : Off) (b : ByteArray) (p : Ptr) (k : Nat) := readU64LE b (o p + k)

def ValidPair (o : Off) (f : File) (i j : Nat) : Prop :=
  i < 32768 ∧ o 1 + i + 8 ≤ f.mem.size ∧ j < 32768 ∧ o 2 + j + 8 ≤ f.mem.size

private theorem rotate (a b c d : UInt64) :
    a+b+c+d = d+a+b+c := by rw [UInt64.add_comm _ d, ← UInt64.add_assoc, ← UInt64.add_assoc]

def pairPost (o : Off) (f : File) (i j : Nat) (t : File) : Prop :=
  t.mem = f.mem ∧ t.r 0 = f.r 0 ∧
  t.r 1 = mul64 (load o f.mem 1 i) (load o f.mem 2 j)

theorem pair_run (o : Off) (f : File) (i j : Nat) :
    pairPost o f i j (exec o f (product (.pair i j))) := by
  unfold pairPost
  simp only [exec, product, partials, term, digit, reduce, List.cons_append, List.nil_append,
    List.foldl_cons, List.foldl_nil, tick, File.put, show (0 : R) ≠ 1 by decide,
    Fin.isValue, Fin.reduceEq, ↓reduceIte, evalAlu64, Option.getD_some]
  simp only [true_and]
  conv => rhs; unfold mul64 combine; rw [rotate (_ * _) (_ * _) (_ * _) (_ >>> _)]
  rfl

theorem twist_run (o : Off) (f : File) :
    let t := exec o f (product .twist)
    t.mem = f.mem ∧ t.r 1 = mul64 (f.r 0) (UInt64.ofNat ZETA16) := by
  simp only [exec, product, partials, term, digit, reduce, List.cons_append, List.nil_append,
    List.foldl_cons, List.foldl_nil, tick, File.put, Fin.isValue, Fin.reduceEq, ↓reduceIte,
    evalAlu64, Option.getD_some]
  simp only [true_and]
  conv => rhs; unfold mul64 combine; rw [rotate (_ * _) (_ * _) (_ * _) (_ >>> _)]
  rfl

private def Simple (o : Off) (n : Nat) : U → Prop
  | .ld _ p k | .st p k _ => k < 32768 ∧ o p + k + 8 ≤ n
  | .imm op _ v => ∀ x, (evalAlu64 .v3 op true x (sext32To64 v)).isSome = true
  | .reg op _ _ => ∀ x y, (evalAlu64 .v3 op false x y).isSome = true

private theorem simple_safe (o : Off) (f : File) (c : Code)
    (h : ∀ i ∈ c, Simple o f.mem.size i) : Safe o f c := by
  induction c generalizing f with
  | nil => exact True.intro
  | cons i c ih =>
    have r := h i (by simp)
    refine ⟨?_,ih _ ?_⟩
    · cases i with
      | imm _ _ _ => exact r _
      | reg _ _ _ => exact r _ _
      | ld _ _ _ | st _ _ _ => exact r
    · have sz : (tick o f i).mem.size = f.mem.size := by
        cases i <;> simp [tick, File.put, writeBytesLE_size]
      rw [sz]
      exact fun j hj => h _ (List.mem_cons_of_mem _ hj)

theorem reduce_safe (o : Off) (f : File) (d : R) :
    Safe o f (reduce d) := by
  simp only [reduce, Safe, ready, tick, File.put, evalAlu64, Option.getD_some,
    Option.isSome_some, true_and, and_true, ↓reduceIte]
  rfl

theorem product_safe (o : Off) (f : File) (src : Source)
    (h : match src with | .pair i j => ValidPair o f i j | .twist => True) :
    Safe o f (product src) := by
  refine safe_cat (simple_safe o f (partials src) ?_) (reduce_safe o _ 1)
  cases src with
  | pair i j =>
    obtain ⟨hi,bi,hj,bj⟩ := h
    simp only [partials, term, digit, List.cons_append, List.nil_append, List.forall_mem_cons,
      Simple, evalAlu64, Option.isSome_some, forall_const, hi, hj, bi, bj, true_and] <;> simp
  | twist => simp only [partials, term, digit, List.cons_append, List.nil_append,
      List.forall_mem_cons, Simple, evalAlu64, Option.isSome_some, forall_const, true_and] <;> simp

def scalar := product (.pair 0 0) ++ [.st 0 0 1]
def value (b : ByteArray) (p : Nat) := (readU64LE b p).toNat
def scalarSpec (o : Off) (b : ByteArray) :=
  writeBytesLE b (o 0) .b8 (UInt64.ofNat (value b (o 1) * value b (o 2) % P60))

theorem asWord {v : UInt64} {n : Nat} (h : v.toNat = n) : v = UInt64.ofNat n := by
  rw [← h, UInt64.ofNat_toNat]

theorem scalar_correct (o : Off) (f : File)
    (bounds : ∀ i, o i + 8 ≤ f.mem.size)
    (x : value f.mem (o 1) < P60) (y : value f.mem (o 2) < P60) :
    Safe o f scalar ∧ (exec o f scalar).mem = scalarSpec o f.mem := by
  have run := pair_run o f 0 0
  have safe := product_safe o f (.pair 0 0) ⟨by decide,bounds 1,by decide,bounds 2⟩
  unfold scalar
  rw [exec_cat]
  suffices h : ∀ t : File, t.mem = f.mem →
      t.r 1 = mul64 (load o f.mem 1 0) (load o f.mem 2 0) →
      Safe o t [.st 0 0 1] ∧ (exec o t [.st 0 0 1]).mem = scalarSpec o f.mem by
    have ht := h _ run.1 run.2.2
    exact ⟨safe_cat safe ht.1, ht.2⟩
  intro t m v
  constructor
  · exact ⟨⟨by decide,by rw [m]; exact bounds 0⟩,trivial⟩
  change writeBytesLE t.mem (o 0) .b8 (t.r 1) = _
  rw [m,v,asWord (mul64_eq (load o f.mem 1 0) (load o f.mem 2 0) x y)]
  rfl

#trjitt_verify_axioms pair_run
#trjitt_verify_axioms twist_run
#trjitt_verify_axioms product_safe
#trjitt_verify_axioms scalar_correct
end PM60
