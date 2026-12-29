import Std

namespace Spliff
open Lean.Grind
set_option maxRecDepth 12000
set_option maxHeartbeats 3000000

def p : Nat := 2305843009213693951
instance : NeZero p := ⟨by decide⟩
abbrev Fp := Fin p

/-- Repeated squaring, with an explicit bit budget for kernel evaluation. -/
def squarePow (m a : Nat) : Nat → Nat → Nat
  | 0, _ => 1
  | t+1, n =>
    let b := squarePow m a t (n/2)
    (b*b % m * (if n%2 = 1 then a else 1)) % m

def modPow (a n m : Nat) := squarePow m a 64 n

theorem squarePow_spec (a t n : Nat) (h : n < 2^t) :
    squarePow p a t n = a^n % p := by
  induction t generalizing n with
  | zero =>
    have : n = 0 := by simp at h; omega
    subst n
    rw [Nat.pow_zero, squarePow]
    decide
  | succ t ih =>
    rw [Nat.pow_succ] at h
    rw [squarePow, ih _ (by omega)]
    dsimp only
    rw [← Nat.mul_mod, Nat.mod_mul_mod]
    have hn : a^n = (a^(n/2) * a^(n/2)) * (if n%2 = 1 then a else 1) := by
      rw [← Nat.pow_add]
      split
      · rw [← Nat.pow_succ]; congr 1; omega
      · rw [Nat.mul_one]; congr 1; omega
    rw [hn]

theorem modPow_spec (a : Fp) (n : Nat) (h : n < 2^64) :
    modPow a.val n p = (a^n).val := by
  rw [modPow, squarePow_spec _ _ _ h, Fin.val_pow]

theorem noncube_certificate : modPow 5 ((p-1)/3) p = 1669582390241348315 ∧
    modPow 5 ((p-1)/3) p ≠ 1 := by decide +kernel

def factors : List Nat := [2,3,3,5,5,7,11,13,31,41,61,151,331,1321]

def factorOK (q : Nat) : Bool :=
  (1 < q) && (List.range (q+1)).all (fun i => decide (i ∣ q → i = 1 ∨ i = q)) &&
    modPow 37 ((p-1)/q) p != 1

theorem generator_certificate : factors.prod = p-1 ∧ factors.all factorOK = true ∧
    modPow 37 (p-1) p = 1 := by decide +kernel

theorem has_factor (l : List Nat) (hl : l.all factorOK = true)
    (d : Nat) (hd : d ∣ l.prod) (hne : d ≠ 1) : ∃ q ∈ l, q ∣ d := by
  suffices aux : d.gcd l.prod ≠ 1 → ∃ q ∈ l, q ∣ d from aux (by rwa [Nat.gcd_eq_left hd])
  clear hd hne
  induction l with
  | nil => simp
  | cons q l ih =>
    simp only [List.all_cons, Bool.and_eq_true] at hl
    intro h
    by_cases eq : d.gcd q = 1
    · rw [List.prod_cons, Nat.gcd_mul_right_right_of_gcd_eq_one eq] at h
      obtain ⟨r,hr,e⟩ := ih hl.2 h
      exact ⟨r,by simp [hr],e⟩
    · have ok := hl.1
      simp only [factorOK, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true] at ok
      have dv := Nat.gcd_dvd_right d q
      have e := (ok.1.2 _ (List.mem_range.mpr (Nat.lt_succ_of_le
        (Nat.le_of_dvd (by have := ok.1.1; omega) dv))) dv).resolve_left eq
      exact ⟨q,by simp, e ▸ Nat.gcd_dvd_left d q⟩

theorem fp_pow_mul (a : Fp) (n k : Nat) : a^(n*k) = (a^n)^k := by
  induction k with
  | zero => rw [Nat.mul_zero, Semiring.pow_zero, Semiring.pow_zero]
  | succ k ih => rw [Nat.mul_succ, Semiring.pow_add, ih, Semiring.pow_succ]

theorem power_multiple {a : Fp} {n k : Nat} (h : a^n = 1) (hd : n ∣ k) : a^k = 1 := by
  obtain ⟨t,rfl⟩ := hd
  rw [fp_pow_mul, h, Semiring.one_pow]

theorem gen_period : (37 : Fp)^(p-1) = 1 := by
  apply Fin.ext
  rw [← modPow_spec _ _ (by decide)]
  exact generator_certificate.2.2

theorem gen_min (k : Nat) (hk : 0 < k) (he : (37 : Fp)^k = 1) : p-1 ≤ k := by
  induction k using Nat.strongRecOn with
  | ind k ih =>
    by_cases hd : k ∣ p-1
    · apply Classical.byContradiction; intro h
      obtain ⟨d,ed⟩ := hd
      have hne : d ≠ 1 := by intro eq; rw [eq,Nat.mul_one] at ed; omega
      have dv : d ∣ factors.prod := by rw [generator_certificate.1, ed]; exact Nat.dvd_mul_left .. 
      obtain ⟨q,hq,hqd⟩ := has_factor _ generator_certificate.2.1 _ dv hne
      have bad := List.all_eq_true.mp generator_certificate.2.1 q hq
      simp only [factorOK, Bool.and_eq_true, bne_iff_ne] at bad
      apply bad.2
      have d' : k ∣ (p-1)/q := Nat.dvd_div_of_mul_dvd (by
        rw [Nat.mul_comm, ed]; exact Nat.mul_dvd_mul_left k hqd)
      have ev := power_multiple he d'
      have v := modPow_spec (37 : Fp) ((p-1)/q) (Nat.lt_of_le_of_lt (Nat.div_le_self ..) (by decide))
      rw [ev] at v
      exact v
    · have lt := Nat.mod_lt (p-1) hk
      have pos : 0 < (p-1)%k := Nat.pos_of_ne_zero (fun e => hd (Nat.dvd_of_mod_eq_zero e))
      have eq := gen_period
      conv at eq => lhs; arg 2; rw [← Nat.mod_add_div (p-1) k]
      rw [Semiring.pow_add, fp_pow_mul, he, Semiring.one_pow, Semiring.mul_one] at eq
      exact Nat.le_trans (ih _ lt pos eq) (Nat.le_of_lt lt)

theorem coverAux (n : Nat) (hnp : n+1=p) (period : (37 : Fp)^n = 1)
    (minimal : ∀ k : Nat, 0 < k → (37 : Fp)^k = 1 → n ≤ k) (x : Fp) (hx : x ≠ 0) : ∃ i : Nat, (37 : Fp)^i = x := by
  let xs := (List.range (n)).map fun i => (37 : Fp)^i
  have hn : xs.Nodup := by
    apply List.pairwise_map.mpr
    refine List.pairwise_lt_range.imp_of_mem ?_
    intro i j _ hj hij eq
    have jlt := List.mem_range.mp hj
    have h := congrArg (fun y : Fp => y * (37 : Fp)^(n-i)) eq
    rw [← Semiring.pow_add, ← Semiring.pow_add, show i+(n-i) = n by omega,
      show j+(n-i) = (j-i)+(n) by omega, Semiring.pow_add, period, Semiring.mul_one] at h
    have := minimal (j-i) (by omega) h.symm
    omega
  have hz : (0 : Fp) ∉ xs := by
    intro h
    obtain ⟨i,hi,e⟩ := List.mem_map.mp h
    have ilt := List.mem_range.mp hi
    have hp := period
    conv at hp => lhs; arg 2; rw [show n = i+(n-i) by omega]
    rw [Semiring.pow_add,e,Semiring.zero_mul] at hp
    exact (by decide : (0 : Fp) ≠ 1) hp
  by_cases hm : x ∈ xs
  · obtain ⟨i,_,e⟩ := List.mem_map.mp hm
    exact ⟨i,e⟩
  have nd : (x :: 0 :: xs).Nodup := List.nodup_cons.mpr
    ⟨by simp [hx,hm], List.nodup_cons.mpr ⟨hz,hn⟩⟩
  have len := nd.length_le_of_subset (l₂ := List.finRange p) (fun _ _ => List.mem_finRange _)
  simp only [xs, List.length_cons, List.length_map, List.length_range, List.length_finRange] at len
  omega

theorem fermat (x : Fp) (hx : x ≠ 0) : x^(p-1) = 1 := by
  obtain ⟨i,rfl⟩ := coverAux (p-1) (by decide) gen_period gen_min _ hx
  rw [← fp_pow_mul, Nat.mul_comm, fp_pow_mul, gen_period, Semiring.one_pow]

def invFp (a : Fp) : Fp := Fin.ofNat p (modPow a.val (p-2) p)

theorem invFp_spec (a : Fp) (ha : a ≠ 0) : invFp a * a = 1 := by
  have e : invFp a = a^(p-2) := by
    unfold invFp
    rw [modPow_spec _ _ (by decide)]
    exact Fin.ext (Nat.mod_eq_of_lt (Fin.isLt _))
  rw [e, ← Semiring.pow_succ]
  exact fermat a ha

theorem no_cube (a : Fp) : a^3 ≠ 5 := by
  intro h
  have ha : a ≠ 0 := by intro e; subst a; revert h; decide
  have e := modPow_spec (5 : Fp) ((p-1)/3) (by decide)
  apply noncube_certificate.2
  change modPow (5 : Fp).val _ p = _
  rw [e, ← h, ← fp_pow_mul, show 3 * ((p-1)/3) = p-1 by decide, fermat _ ha]
  rfl

end Spliff
