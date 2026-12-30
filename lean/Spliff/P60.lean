import Spliff.PaperProofs

/-! PM60 arithmetic shared by the bridge and the statistical simulator. -/

namespace Spliff.SingleRingZeroBridge

open Spliff.PaperProofs Lean.Grind

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1600000

local macro:max "paper% " n:ident : term =>
  pure (Lean.mkIdentFrom n (Lean.mkPrivateNameCore `Spliff.PaperProofs
    (`Spliff.PaperProofs ++ n.getId)))

/-! ## Arithmetic in the single modulus -/

def P60 : Nat := 1152921504606846577
def ZETA16 : Nat := 155081206635847819
instance : NeZero P60 := ⟨by decide⟩
abbrev F := Fin P60
abbrev root := slotRoot P60 ZETA16

private def factors60 : List (Nat × Nat) :=
  [(2,1),(2,1),(2,1),(2,1),(3,1),(7,2),(23,4),(71,8),(555767,745),(3780781,1944)]

theorem lucas60 :
    (∀ d, d ∣ P60 → d = 1 ∨ d = P60) ∧ (∀ x : F, x ≠ 0 → x ^ (P60 - 1) = 1) :=
  lucas_fermat_and_prime P60 15 factors60 (by decide) (by decide)
    (by decide) (by decide +kernel) (by decide +kernel)

theorem p60_prime : ∀ d : Nat, d ∣ P60 → d = 1 ∨ d = P60 := lucas60.1

theorem zeta16_order :
    P60 = 2^60 - 399 ∧ P60 - 1 = 16 * (2^56 - 25) ∧ ((P60-1)/16)%2 = 1 ∧
    (Fin.ofNat P60 ZETA16 : F)^8 = -1 ∧ (Fin.ofNat P60 ZETA16 : F)^16 = 1 ∧
    ∀ i : Fin 16, i.val ≠ 0 → (Fin.ofNat P60 ZETA16 : F)^i.val ≠ 1 := by
  decide +kernel

private theorem slots60 : checkEightSlotCert P60 ZETA16 = true := by decide +kernel

theorem odd_roots : ∀ j : Fin 8, root j = (Fin.ofNat P60 ZETA16 : F)^(2*j.val+1) ∧
    root j ^ 8 = -1 := by decide +kernel

/-- A constant Bézout combination of each pair of monic binomials. -/
theorem binomial_coprime (i j : Fin 8) (hne : i ≠ j) :
    ∃ c : F, ∀ x : F, c * (x - root i) - c * (x - root j) = 1 := by
  have nz : root j - root i ≠ 0 :=
    (show ∀ a b : Fin 8, a ≠ b → root b - root a ≠ 0 by decide +kernel) i j hne
  refine ⟨invFq P60 (root j - root i), fun x => ?_⟩
  have inv := (invFq_spec P60 (by decide) (by decide) lucas60.2 _ nz).1
  rw [← inv]
  grind only

/-- The forward map reduces modulo X^(2^t) - ζ^(2j+1). The two
round trips establish the splitting, including surjectivity. The last
clause gives irreducibility in quotient form by inverting every nonzero
remainder. Use t = 3 and t = 4 for degrees 64 and 128 respectively. -/
theorem p60_eight_slot_splitting (t : Nat) :
    let m := 2^t
    let _ : NeZero m := ⟨Nat.ne_of_gt (Nat.pow_pos (by decide))⟩
    let _ : NeZero (8*m) := ⟨Nat.ne_of_gt (Nat.mul_pos (by decide) (Nat.pow_pos (by decide)))⟩
    let toSlots := rqToSlots P60 m ZETA16
    let join := slotsToRq P60 m ZETA16
    (∀ f, join (toSlots f) = f) ∧ (∀ u, toSlots (join u) = u) ∧
    (∀ f g j, toSlots (mulRq P60 (8*m) f g) j = mulSlot P60 m (root j) (toSlots f j) (toSlots g j)) ∧
    ∀ j : Fin 8, ∀ f : SlotRing P60 m, f ≠ zeroSlot P60 m →
      ∃ u, mulSlot P60 m (root j) f u = oneSlot P60 m ∧
           mulSlot P60 m (root j) u f = oneSlot P60 m := by
  dsimp only
  obtain ⟨l,r,mul,inv⟩ := eight_slot_crt_ring_iso_and_inv P60 t ZETA16
    (by decide) (by decide) (by decide) lucas60.2 slots60
  refine ⟨l,r,mul,fun j f nf => ?_⟩
  let g := slotsToRq P60 (2^t) ZETA16 (fun _ => f)
  have eg := r (fun _ => f)
  obtain ⟨a,b⟩ := inv g (fun i => by unfold g; rw [eg]; exact nf)
  have one : rqToSlots P60 (2^t) ZETA16 (oneRq P60 (8*2^t)) j = oneSlot P60 (2^t) := by
    funext k
    have nz (s : Nat) (hs : 0 < s) : s * 2^t + k.val ≠ 0 :=
      Nat.ne_of_gt (Nat.add_pos_left (Nat.mul_pos hs (Nat.pow_pos (by decide))) _)
    simp only [rqToSlots, sumFq, oneRq, oneSlot]
    simp only [Nat.reduceMod, nz 2 (by decide), nz 3 (by decide),
      nz 4 (by decide), nz 5 (by decide), nz 6 (by decide), nz 7 (by decide),
      ↓reduceIte, Semiring.mul_zero, Semiring.add_zero, Semiring.pow_zero, Semiring.one_mul]
    simp [Semiring.mul_zero, Semiring.add_zero]
  refine ⟨rqToSlots P60 (2^t) ZETA16 (invRq P60 t ZETA16 g) j, ?_, ?_⟩
  · have h := (mul g (invRq P60 t ZETA16 g) j).symm.trans ((congrArg
      (fun z => rqToSlots P60 (2^t) ZETA16 z j) a).trans one)
    rw [show rqToSlots P60 (2^t) ZETA16 g = _ from eg] at h
    exact h
  · have h := (mul (invRq P60 t ZETA16 g) g j).symm.trans ((congrArg
      (fun z => rqToSlots P60 (2^t) ZETA16 z j) b).trans one)
    rw [show rqToSlots P60 (2^t) ZETA16 g = _ from eg] at h
    exact h

/-- A nonzero *reduced* integer representative has a two-sided inverse.
There is no restriction on which coefficient is nonzero. -/
theorem p60_lyubashevsky_seiler (t : Nat) (g : Fin (8 * 2^t) → Int)
    (nz : ∃ i, g i ≠ 0) (bd : ∀ i, (g i).natAbs ≤ 63) :
    let _ : NeZero (8*2^t) := ⟨Nat.ne_of_gt (Nat.mul_pos (by decide) (Nat.pow_pos (by decide)))⟩
    let f := intToRq P60 (8*2^t) g
    let u := invRq P60 t ZETA16 f
    (∀ j, rqToSlots P60 (2^t) ZETA16 f j ≠ zeroSlot P60 (2^t)) ∧
    mulRq P60 (8*2^t) f u = oneRq P60 (8*2^t) ∧ mulRq P60 (8*2^t) u f = oneRq P60 (8*2^t) := by
  dsimp only
  obtain ⟨i,hi⟩ := nz
  let m := 2^t
  have hm : 0 < m := Nat.pow_pos (by decide)
  let r : Fin m := ⟨i.val % m, Nat.mod_lt _ hm⟩
  let s : Fin 8 := ⟨i.val / m, Nat.div_lt_of_lt_mul (by
    have h : i.val < 8 * m := i.isLt
    exact Nat.lt_of_lt_of_eq h (Nat.mul_comm 8 m))⟩
  let a : Poly8Int := fun k => g ⟨k.val*m + r.val, paper% slot_idx_lt k.isLt r.isLt⟩
  have ha : a s ≠ 0 := by
    have e : s.val*m + r.val = i.val := by
      dsimp only [s,r]; rw [Nat.mul_comm,Nat.div_add_mod]
    intro h
    have ix : (⟨s.val*m+r.val, paper% slot_idx_lt s.isLt r.isLt⟩ : Fin (8*2^t)) = i := Fin.ext e
    exact hi ((congrArg g ix).symm.trans h)
  obtain ⟨_,_,upper,pos⟩ := norm8Int_pos_and_upper_bound a 63 (fun _ => bd _)
  have hp := pos ⟨s,ha⟩
  have limit : 4096 * ((63 : Nat) : Int)^8 < (P60 : Int) := by decide
  have nonzero : ∀ j, rqToSlots P60 m ZETA16 (intToRq P60 (8*m) g) j ≠ zeroSlot P60 m := by
    intro j h
    have dv := paper% evalPoly8_norm8Chain_mod_q P60 ZETA16 slots60 a j (congrFun h r)
    have le := Int.le_of_dvd hp dv
    omega
  exact ⟨nonzero,(eight_slot_crt_ring_iso_and_inv P60 t ZETA16
    (by decide) (by decide) (by decide) lucas60.2 slots60).2.2.2 _ nonzero⟩

end Spliff.SingleRingZeroBridge
