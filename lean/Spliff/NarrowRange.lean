import Spliff.WholeSystemSecurity

/-!
# Narrow internal radix sumcheck

A narrow layer draws τ, β and σ in that order. The top-plane test uses precisely
τ.drop 3. The Boolean sum, degree schedule, and endpoint below all use the same
padded witness. The counting experiment fixes the tables and mask coefficients
before the draws. It does not identify a table extracted after a rewind with
a table fixed before sampling.
-/

namespace Spliff.NarrowRange

open Lean.Grind FastHidingPcs PositiveConeGram.SchwartzZippel
open Spliff.SingleRingZeroBridge Spliff.PaperProofs
open Spliff.WholeSystemSecurity.Radix

attribute [local instance] Semiring.natCast Ring.intCast
set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000

local macro:max "pcs% " n:ident : term =>
  pure (Lean.mkIdentFrom n (Lean.mkPrivateNameCore `Spliff.FastHidingPcs
    (`Spliff.FastHidingPcs ++ n.getId)))

abbrev Pair := List E4 × E4
abbrev Batch := Pair × E4

def extend {α γ : Type} (xs : List α) (ys : List γ) :=
  xs.flatMap fun x => ys.map fun y => (x,y)

theorem extend_length {α γ : Type} (xs : List α) (ys : List γ) :
    (extend xs ys).length = xs.length * ys.length := by
  simp only [extend, List.length_flatMap, List.length_map, pcs% sum_const]

private theorem extend_cap {α γ : Type} (xs : List α) (ys : List γ)
    (ok : α × γ → Bool) (bad : α → Bool) (k : Nat)
    (h : ∀ x ∈ xs, bad x ≠ true → (ys.filter fun y => ok (x,y)).length ≤ k) :
    ((extend xs ys).filter ok).length ≤
      (xs.filter bad).length * ys.length + xs.length * k := by
  simp only [extend, List.filter_flatMap, List.length_flatMap, List.filter_map,
    List.length_map, Function.comp_def]
  apply pcs% sum_cap_mem
  intro x hx
  split
  · exact List.length_filter_le ..
  · exact h x hx ‹_›

private theorem extend_filter_fst {α γ : Type} (xs : List α) (ys : List γ) (bad : α → Bool) :
    ((extend xs ys).filter fun p => bad p.1).length = (xs.filter bad).length * ys.length := by
  rw [← extend_length]
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    have ht : (ys.filter fun _ => true) = ys := List.filter_eq_self.mpr (fun _ _ => rfl)
    have hf : (ys.filter fun _ => false) = [] := List.filter_eq_nil_iff.mpr (fun _ _ => by decide)
    cases hx : bad x <;>
      simp [extend, List.filter_map, Function.comp_def, hx, ht, hf] at ih ⊢ <;> exact ih

def batches (S : List E4) (n : Nat) := extend (extend (tuples S n) S) S

theorem batches_length (S : List E4) (n : Nat) :
    (batches S n).length = S.length ^ (n+2) := by
  rw [batches, extend_length, extend_length, tuples_size, Nat.pow_succ, Nat.pow_succ]

def top (W : Nat → E4) (j : Nat) := W (8*j+7)

def signPoint (τ : List E4) : List E4 := 1 :: 1 :: 1 :: τ.drop 3

theorem top_sum (W : Nat → E4) (τ : List E4) :
    eqVanishSum vanish1Bit W (signPoint τ) =
      eqVanishSum vanish1Bit (top W) (τ.drop 3) := by
  have one (f : Nat → E4) : restrictBit 1 f = fun i => f (2*i+1) := by
    funext i
    unfold restrictBit
    grind only
  simp only [eqVanishSum_eq_mle, signPoint, mle, one]
  apply congrArg (fun f => mle f (τ.drop 3))
  funext i
  unfold top
  rw [show 2*(2*(2*i+1)+1)+1 = 8*i+7 by omega]

def batchValue (L W : Nat → E4) (p : Batch) : E4 :=
  fusedLinearVanishSum vanish2Bit L W p.1.1 p.1.2 +
    p.2 * eqVanishSum vanish1Bit (top W) (p.1.1.drop 3)

def Fails (n : Nat) (L W : Nat → E4) (target : E4) : Prop :=
  total (2^n) (fun x => L x * W x) ≠ target ∨
  (∃ x, x < 2^n ∧ vanish2Bit (W x) ≠ 0) ∨
  ∃ j, j < 2^(n-3) ∧ vanish1Bit (top W j) ≠ 0

private theorem drop_count (S : List E4) (m k : Nat) (bad : List E4 → Bool) :
    ((tuples S (m+k)).filter fun τ => bad (τ.drop k)).length =
      S.length ^ k * ((tuples S m).filter bad).length := by
  induction k with
  | zero => simp
  | succ k ih =>
    rw [← Nat.add_assoc, tuples, List.filter_flatMap, List.length_flatMap]
    simp only [List.filter_map, List.length_map, Function.comp_def, List.drop_succ_cons,
      pcs% sum_const, ih]
    rw [Nat.pow_succ]
    ac_rfl

theorem affine_count (S : List E4) (nd : S.Nodup) (a b : E4) (fail : a ≠ 0 ∨ b ≠ 0) :
    (S.filter fun x => decide (a + x*b = 0)).length ≤ 1 := by
  apply roots_le (degree_affine a b) _ (nd.filter _)
  · exact fun x hx => of_decide_eq_true (List.mem_filter.mp hx).2
  · by_cases h : a = 0
    · exact ⟨1, fun hz => fail.elim (fun ne => ne h) (fun ne => ne (by grind only))⟩
    · exact ⟨0, fun hz => h (by grind only)⟩

/-- A nonbinary top plane costs only (n-3) equality coordinates and one σ
root. β may be arbitrary, even when the quartic defect is nonzero too. -/
theorem sign_count (S : List E4) (nd : S.Nodup) (n : Nat) (hn : 3 ≤ n)
    (L W : Nat → E4) (target : E4)
    (fail : ∃ j, j < 2^(n-3) ∧ vanish1Bit (top W j) ≠ 0) :
    ((batches S n).filter fun p => decide (batchValue L W p = target)).length ≤
      (n-3+1) * S.length ^ (n+1) := by
  let bad (τ : List E4) := decide (eqVanishSum vanish1Bit (top W) τ = 0)
  apply Nat.le_trans (extend_cap (extend (tuples S n) S) S _
    (fun p => bad (p.1.drop 3)) 1 ?_)
  · rw [extend_filter_fst (tuples S n) S (fun τ => bad (τ.drop 3)), extend_length, tuples_size, Nat.mul_one]
    have drop : ((tuples S n).filter fun τ => bad (τ.drop 3)).length =
        S.length ^ 3 * ((tuples S (n-3)).filter bad).length := by
      have h := drop_count S (n-3) 3 bad
      rwa [Nat.sub_add_cancel hn] at h
    have bound : ((tuples S (n-3)).filter bad).length * S.length ≤
        (n-3) * S.length ^ (n-3) := by
      have cnt := eqVanishSum_sound_count_le S nd (n-3) vanish1Bit (top W) fail
      apply Nat.le_trans (Nat.mul_le_mul_right _ cnt)
      generalize n-3 = m
      cases m with
      | zero => simp
      | succ m => rw [Nat.succ_sub_one, Nat.pow_succ]; exact Nat.le_of_eq (by ac_rfl)
    rw [drop, Nat.mul_assoc (S.length ^ 3)]
    apply Nat.le_trans (Nat.add_le_add_right
      (Nat.mul_le_mul_right _ (Nat.mul_le_mul_left _ bound)) _)
    have hpow : S.length ^ n = S.length ^ 3 * S.length ^ (n-3) := by
      rw [← Nat.pow_add, Nat.add_sub_of_le hn]
    rw [Nat.pow_succ S.length n, hpow, Nat.add_mul, Nat.one_mul]
    exact Nat.le_of_eq (by congr 1; ac_rfl)
  · intro p _ good
    let c := fusedLinearVanishSum vanish2Bit L W p.1 p.2
    let b := eqVanishSum vanish1Bit (top W) (p.1.drop 3)
    have ne : b ≠ 0 := fun hz => good (decide_eq_true hz)
    have eq : (fun σ => decide (batchValue L W (p,σ) = target)) =
        (fun σ => decide (c - target + σ*b = 0)) := by
      funext σ
      simp only [batchValue, c, b]
      grind only
    rw [eq]
    exact affine_count S nd _ _ (.inr ne)

/-- Sign-valid tables reduce to the existing linear/quartic check. This
split avoids charging two independent equality tests on the shared τ. -/
theorem batch_count (S : List E4) (nd : S.Nodup) (n : Nat) (hn : 3 ≤ n)
    (L W : Nat → E4) (target : E4) (fail : Fails n L W target) :
    ((batches S n).filter fun p => decide (batchValue L W p = target)).length ≤
      (n+1) * S.length ^ (n+1) := by
  by_cases h : ∃ j, j < 2^(n-3) ∧ vanish1Bit (top W j) ≠ 0
  · exact Nat.le_trans (sign_count S nd n hn L W target h) (Nat.mul_le_mul_right _ (by omega))
  let bad (p : Pair) := decide (fusedLinearVanishSum vanish2Bit L W p.1 p.2 = target)
  apply Nat.le_trans (extend_cap (extend (tuples S n) S) S _ bad 0 ?_)
  · rw [Nat.mul_zero, Nat.add_zero, Nat.pow_succ, ← Nat.mul_assoc]
    apply Nat.mul_le_mul_right
    apply fusedLinearVanish_joint_sound_count_le S nd
    exact fail.elim Or.inl (fun e => e.elim Or.inr (fun f => False.elim (h f)))
  · rintro ⟨u, v⟩ hp good
    simp only [extend, List.mem_flatMap, List.mem_map, Prod.mk.injEq] at hp
    obtain ⟨τ, hτ, β, _, rfl, rfl⟩ := hp
    have len := pcs% tuples_length S n _ hτ
    have hz : eqVanishSum vanish1Bit (top W) (τ.drop 3) = 0 := by
      rw [eqVanishSum_eq_mle, ← mle_const (0:E4) (τ.drop 3)]
      apply (mle_eq_iff (n-3) _ _).2 _ _ (by rw [List.length_drop, len])
      exact fun j hj => Classical.byContradiction fun ne => h ⟨j,hj,ne⟩
    have ne : fusedLinearVanishSum vanish2Bit L W τ β ≠ target :=
      fun e => good (decide_eq_true e)
    simp [batchValue, hz, Semiring.mul_zero, Semiring.add_zero, ne]

/-! ## Mixed-degree Libra ledger -/

/-- Row i stores the coefficients of basis elements 0 through dᵢ-1, in
the order of range::mask_weights. The extra endpoint coefficient q is separate. -/
abbrev Ledger := Nat → Nat → E4

def row (z : Ledger) (i : Nat) : E4 → E4 :=
  maskTerm (radixDegree false i) (z i 0) (fun m => z i (m.val+1))

def mask (z : Ledger) (i : Nat) : List E4 → E4
  | [] => 0
  | x :: xs => row z i x + mask z (i+1) xs

private theorem cube_add (n : Nat) (f g : List E4 → E4) :
    sumcheckTrueSum n (fun r => f r + g r) = sumcheckTrueSum n f + sumcheckTrueSum n g := by
  induction n generalizing f g with
  | zero => rfl
  | succ n ih =>
    simp only [sumcheckTrueSum]
    rw [ih (fun r => f (0::r)) (fun r => g (0::r)),
        ih (fun r => f (1::r)) (fun r => g (1::r))]
    grind only

private theorem cube_zero (n : Nat) : sumcheckTrueSum n (fun _ => (0:E4)) = 0 := by
  induction n <;> simp [sumcheckTrueSum, *, Semiring.add_zero]

theorem mask_zero (n : Nat) (z : Ledger) (i : Nat) :
    sumcheckTrueSum n (mask z i) = 0 := by
  induction n generalizing i with
  | zero => rfl
  | succ n ih =>
    rw [sumcheckTrueSum]
    simp only [mask]
    rw [cube_add n (fun _ => row z i 0) (mask z (i+1)),
        cube_add n (fun _ => row z i 1) (mask z (i+1)),
        ih, Semiring.add_zero, Semiring.add_zero, ← cube_add]
    simp only [row, maskTerm_sum01]
    exact cube_zero n

theorem mask_degree (z : Ledger) (i : Nat) (pre suf : List E4) :
    Degree (radixDegree false (i+pre.length)) (fun x => mask z i (pre ++ x::suf)) := by
  induction pre generalizing i with
  | nil =>
    simp only [List.nil_append, List.length_nil, Nat.add_zero, mask]
    apply pcs% degree_add _ (degree_const _ _)
    exact maskTerm_degree _ (by unfold radixDegree; omega) _ _
  | cons a pre ih =>
    rw [List.length_cons, show i+(pre.length+1) = i+1+pre.length by omega]
    simp only [List.cons_append, mask]
    exact pcs% degree_add (degree_const _ _) (ih (i+1))

def padded (W : Nat → E4) (q : E4) (rs : List E4) :=
  mle W rs + q * vanish1Bit (rs.headD 0)

def atPoint (p : Batch) (rs : List E4) (l w : E4) : E4 :=
  l*w + (p.1.2 * mle (eqBasisE4 p.1.1) rs * vanish2Bit w +
    p.2 * mle (eqBasisE4 (signPoint p.1.1)) rs * vanish1Bit w)

def integrand (L W : Nat → E4) (q : E4) (z : Ledger) (p : Batch) (rs : List E4) :=
  atPoint p rs (mle L rs) (padded W q rs) + mask z 0 rs

/-- Peeling one low coordinate gives the factor used by range::eq_points. -/
theorem eq_step (a x : E4) (τ rs : List E4) :
    mle (eqBasisE4 (a::τ)) (x::rs) =
      mle (eqBasisE4 τ) rs * (1-a-x+a*x+a*x) := by
  rw [mle, ← mle_mul_const]
  apply congrArg (fun f => mle f rs)
  funext i
  simp only [restrictBit, eqBasisE4, eqBasis,
    show 2*i%2 = 0 by omega, show (2*i+1)%2 = 1 by omega,
    show 2*i/2 = i by omega, show (2*i+1)/2 = i by omega,
    show ¬ (1:Nat) = 0 by decide, ↓reduceIte]
  grind only

/-- The verifier factors out the shared high equality. The second
summand vanishes automatically when σ = 0. -/
theorem vanish_at (a b c β σ x y t l w : E4) (τ rs : List E4) :
    atPoint (((a::b::c::τ),β),σ) (x::y::t::rs) l w =
      l*w + mle (eqBasisE4 τ) rs *
        (β * mle (eqBasisE4 [a,b,c]) [x,y,t] * vanish2Bit w +
          σ * (x*y*t) * vanish1Bit w) := by
  have base : mle (eqBasisE4 []) [] = 1 := rfl
  have one (u : E4) : 1-1-u+1*u+1*u = u := by grind only
  simp only [atPoint, signPoint, List.drop_succ_cons, List.drop_zero, eq_step, base, one]
  grind only

private theorem sign_cube (W : Nat → E4) (q σ : E4) (τ : List E4) :
    sumcheckTrueSum τ.length (fun rs =>
      σ * mle (eqBasisE4 τ) rs * vanish1Bit (padded W q rs)) =
      σ * eqVanishSum vanish1Bit W τ := by
  have h := fusedIntegrand_cube_sum vanish1Bit (fun _ => 0) W τ σ
  have zero (k : Nat) : total k (fun i => (0:E4) * W i) = 0 := by
    induction k with
    | zero => rfl
    | succ k ih => rw [total, ih, Semiring.zero_mul, Semiring.add_zero]
  have zero_add (a:E4) : 0 + a = a := by grind only
  rw [fusedLinearVanish_splits, zero, zero_add] at h
  unfold fusedIntegrand at h
  simp only [mle_const, Semiring.zero_mul, zero_add,
    ← Semiring.mul_assoc] at h
  rw [← h]
  have p0 : q * vanish1Bit 0 = 0 := by unfold vanish1Bit; grind only
  have p1 : q * vanish1Bit 1 = 0 := by unfold vanish1Bit; grind only
  generalize τ.length = n
  cases n <;> simp only [sumcheckTrueSum, padded, List.headD_nil, List.headD_cons, p0, p1,
    Semiring.add_zero]

theorem cube_sum (L W : Nat → E4) (q : E4) (z : Ledger) (p : Batch) (hn : 3 ≤ p.1.1.length) :
    sumcheckTrueSum p.1.1.length (integrand L W q z p) = batchValue L W p := by
  have len : (signPoint p.1.1).length = p.1.1.length := by
    simp only [signPoint, List.length_cons, List.length_drop]; omega
  have hs := sign_cube W q p.2 (signPoint p.1.1)
  rw [len, top_sum] at hs
  have eq : integrand L W q z p = fun rs =>
      (radixIntegrand L W q p.1.1 p.1.2 rs +
        p.2 * mle (eqBasisE4 (signPoint p.1.1)) rs * vanish1Bit (padded W q rs)) +
      mask z 0 rs := by
    funext rs
    simp only [integrand, atPoint, padded, vanish1Bit, radixIntegrand, Semiring.add_assoc,
      Semiring.mul_assoc]
  rw [eq, cube_add _ _ (mask z 0), mask_zero, Semiring.add_zero,
    cube_add _ (radixIntegrand L W q p.1.1 p.1.2), radixIntegrand_cube_sum, hs]
  rfl

theorem integrand_degree (L W : Nat → E4) (q : E4) (z : Ledger) (p : Batch)
    (pre suf : List E4) :
    Degree (radixDegree false pre.length) (fun x => integrand L W q z p (pre ++ x::suf)) := by
  have dw : Degree (radixWitnessDegree false pre.length)
      (fun x => padded W q (pre ++ x::suf)) := by
    have h := pcs% mle_coord_degree_one W pre suf
    cases pre with
    | nil =>
      have dx : Degree 1 (fun x : E4 => x) := by
        rw [show (fun x : E4 => x) = fun x => 0 + x * 1 by funext x; grind only]
        exact degree_affine 0 1
      exact pcs% degree_add (pcs% degree_le_of_le (by decide : 1 ≤ 2) h)
        (degree_scale (pcs% degree_mul dx (degree_sub dx (degree_const 1 1))) q)
    | cons r pre => exact pcs% degree_add h (degree_const 1 (q * vanish1Bit r))
  have dm := mask_degree z 0 pre suf
  rw [Nat.zero_add] at dm
  exact degree_radix_round false pre.length _ _ _ _ _
    (pcs% mle_coord_degree_one L pre suf) dw
    (degree_scale (pcs% mle_coord_degree_one (eqBasisE4 p.1.1) pre suf) p.1.2)
    (degree_scale (pcs% mle_coord_degree_one (eqBasisE4 (signPoint p.1.1)) pre suf) p.2) dm

/-! ## The adaptive polynomial experiment -/

structure Rounds where
  first : Batch → Fin 10 → E4
  rest : Batch → E4 → PolyDStrategy E4 5

abbrev Coin := Batch × List E4

def coins (S : List E4) (n : Nat) := extend (batches S n) (tuples S n)

theorem coins_length (S : List E4) (n : Nat) : (coins S n).length = S.length ^ (2*n+2) := by
  rw [coins, extend_length, batches_length, tuples_size, ← Nat.pow_add,
    show n+2+n = 2*n+2 by omega]

def check (L W : Nat → E4) (q target : E4) (z : Ledger) (P : Rounds) (c : Coin) :=
  verifyRadixSumcheck target (P.first c.1) (P.rest c.1)
    (integrand L W q z c.1 c.2) c.2

/-- The masks, shared high coordinates and extra sign challenge preserve the
(6n+5)/|S| fixed-table bound. This version checks the oracle endpoint directly. -/
theorem total_sound (S : List E4) (nd : S.Nodup) (n : Nat) (hn : 3 ≤ n)
    (L W : Nat → E4) (q target : E4) (z : Ledger) (P : Rounds)
    (fail : Fails n L W target) :
    ((coins S n).filter (check L W q target z P)).length ≤ (6*n+5) * S.length ^ (2*n+1) := by
  let bad (p : Batch) := decide (batchValue L W p = target)
  apply Nat.le_trans (extend_cap (batches S n) (tuples S n) _ bad
    ((5*n+4)*S.length^(n-1)) ?_)
  · rw [tuples_size, batches_length]
    apply Nat.le_trans (Nat.add_le_add_right
      (Nat.mul_le_mul_right _ (batch_count S nd n hn L W target fail)) _)
    have ha : S.length ^ (n+1) * S.length ^ n = S.length ^ (2*n+1) := by
      rw [← Nat.pow_add, show n+1+n = 2*n+1 by omega]
    have hb : S.length ^ (n+2) * S.length ^ (n-1) = S.length ^ (2*n+1) := by
      rw [← Nat.pow_add, show n+2+(n-1) = 2*n+1 by omega]
    rw [Nat.mul_assoc, ha, Nat.mul_left_comm (S.length^(n+2)), hb, ← Nat.add_mul,
      show n+1+(5*n+4) = 6*n+5 by omega]
    exact Nat.le_refl _
  · intro p hp good
    have len : p.1.1.length = n := by
      simp only [batches, extend, List.mem_flatMap, List.mem_map] at hp
      obtain ⟨_, ⟨τ, hτ, _, _, rfl⟩, _, _, rfl⟩ := hp
      exact pcs% tuples_length S n τ hτ
    have hc : target ≠ sumcheckTrueSum n (integrand L W q z p) := by
      rw [← len, cube_sum L W q z p (by omega)]
      exact fun h => good (decide_eq_true h.symm)
    cases n with
    | zero => omega
    | succ m =>
      rw [Nat.succ_sub_one, show 5*(m+1)+4 = 5*m+9 by omega]
      exact radixSumcheck_sound_count_le S nd m target (P.first p) (P.rest p)
        (integrand L W q z p)
        (fun suf _ => integrand_degree L W q z p [] suf)
        (fun r pre suf _ => integrand_degree L W q z p (r::pre) suf) hc

/-! ## The additional endpoint challenge -/

/-- The announced witness evaluation and the end claim are available
before sampling the endpoint mix. The latter must pass the round checks. -/
structure Prover extends Rounds where
  w : Coin → E4
  last : Coin → E4

abbrev endpoint (L W : Nat → E4) (q : E4) (z : Ledger) (p : Batch) (rs : List E4)
    (w last mix : E4) : Prop :=
  w + mix * (last - atPoint p rs (mle L rs) w) = padded W q rs + mix * mask z 0 rs

/-- Dot product against one physical row of range::mask_weights.
At the endpoint k=0, so the scale for still-unbound coordinates is one. -/
def rowDot (z : Ledger) (i : Nat) (x mix : E4) : E4 :=
  z i 0 * ((1-(x+x))*mix) +
    ((List.finRange (radixDegree false i - 1)).map fun m =>
      z i (m.val+1) * ((vanish1Bit x * x^m.val) * mix)).sum

def ledgerDot (z : Ledger) (mix : E4) (i : Nat) : List E4 → E4
  | [] => 0
  | x::xs => rowDot z i x mix + ledgerDot z mix (i+1) xs

theorem ledger_dot (z : Ledger) (mix : E4) (i : Nat) (rs : List E4) :
    ledgerDot z mix i rs = mix * mask z i rs := by
  induction rs generalizing i with
  | nil => simp [ledgerDot, mask, Semiring.mul_zero]
  | cons x xs ih =>
    have hrow : rowDot z i x mix = mix * row z i x := by
      unfold rowDot row maskTerm vanish1Bit
      generalize List.finRange (radixDegree false i - 1) = l
      induction l with
      | nil => simp only [List.map_nil, List.sum_nil]; grind only
      | cons a l ihl =>
        simp only [List.map_cons, List.sum_cons]
        grind only
    rw [ledgerDot, hrow, ih, mask, Semiring.left_distrib]

/-- The final appended coefficient is q. Its weight is P₂(r₀), with
no endpoint mix. All the preceding ledger weights receive the mix. -/
theorem endpoint_iff (L W : Nat → E4) (q : E4) (z : Ledger) (p : Batch)
    (rs : List E4) (w last mix : E4) :
    endpoint L W q z p rs w last mix ↔
    w + mix * (last - atPoint p rs (mle L rs) w) =
      mle W rs + (ledgerDot z mix 0 rs + q * vanish1Bit (rs.headD 0)) := by
  unfold endpoint padded
  rw [ledger_dot]
  grind only

/-- The left side uses Endpoint::new. The right side pairs the witness
and q with their opening weights, and the ledger with its mixed weights. -/
theorem endpoint_count (S : List E4) (nd : S.Nodup)
    (L W : Nat → E4) (q : E4) (z : Ledger) (p : Batch) (rs : List E4)
    (w last : E4) (fail : last ≠ integrand L W q z p rs) :
    (S.filter fun mix => decide (endpoint L W q z p rs w last mix)).length ≤ 1 := by
  let a := w - padded W q rs
  let b := last - atPoint p rs (mle L rs) w - mask z 0 rs
  have ne : a ≠ 0 ∨ b ≠ 0 := by
    by_cases hw : w = padded W q rs
    · right
      intro hz
      apply fail
      unfold integrand
      dsimp only [b] at hz
      rw [hw] at hz
      grind only
    · left; unfold a; grind only
  have eq : (fun mix => decide (w + mix * (last - atPoint p rs (mle L rs) w) =
      padded W q rs + mix * mask z 0 rs)) = (fun mix => decide (a + mix*b = 0)) := by
    funext mix
    apply decide_eq_decide.mpr
    dsimp only [a,b]
    grind only
  unfold endpoint
  rw [eq]
  exact affine_count S nd a b ne

def accepts (L W : Nat → E4) (q target : E4) (z : Ledger) (P : Prover) (d : Coin × E4) : Bool :=
  let c := d.1
  let mix := d.2
  verifyRadixSumcheck target (P.first c.1) (P.rest c.1) (P.last c) c.2 &&
    decide (endpoint L W q z c.1 c.2 (P.w c) (P.last c) mix)

/-- Soundness with a single mixed endpoint equality against the fixed tables.
This assumes exact evaluation of the next opening, before its own reductions. -/
theorem endpoint_sound (S : List E4) (nd : S.Nodup) (n : Nat) (hn : 3 ≤ n)
    (L W : Nat → E4) (q target : E4) (z : Ledger) (P : Prover)
    (fail : Fails n L W target) :
    ((extend (coins S n) S).filter (accepts L W q target z P)).length ≤
      (6*n+6) * S.length ^ (2*n+2) := by
  apply Nat.le_trans (extend_cap (coins S n) S _ (check L W q target z P.toRounds) 1 ?_)
  · rw [coins_length, Nat.mul_one]
    apply Nat.le_trans (Nat.add_le_add_right
      (Nat.mul_le_mul_right _ (total_sound S nd n hn L W q target z P.toRounds fail)) _)
    rw [Nat.mul_assoc, ← Nat.pow_succ]
    exact Nat.le_of_eq (Nat.succ_mul _ _).symm
  · intro c _ hc
    by_cases v : verifyRadixSumcheck target (P.first c.1) (P.rest c.1) (P.last c) c.2 = true
    · have ne : P.last c ≠ integrand L W q z c.1 c.2 := by
        intro e
        rw [e] at v
        exact hc v
      simp only [accepts, v, Bool.true_and]
      exact endpoint_count S nd L W q z c.1 c.2 (P.w c) (P.last c) ne
    · have f : verifyRadixSumcheck target (P.first c.1) (P.rest c.1) (P.last c) c.2 = false :=
        Bool.eq_false_iff.mpr v
      simp only [accepts, f, Bool.false_and]
      rw [List.filter_eq_nil_iff.mpr (fun _ _ => by decide)]
      decide

theorem endpoint_error (S : List E4) (nd : S.Nodup) (full : S.length = P60^4)
    (n : Nat) (hn : 3 ≤ n) (hi : n ≤ 64)
    (L W : Nat → E4) (q target : E4) (z : Ledger) (P : Prover)
    (fail : Fails n L W target) :
    Frac.ofDiv ((extend (coins S n) S).filter (accepts L W q target z P)).length
      (extend (coins S n) S).length < Frac.twoNeg 231 := by
  have count := endpoint_sound S nd n hn L W q target z P fail
  have pos : 0 < S.length := by rw [full]; decide
  have room : 390 * 2^231 < S.length := by rw [full]; decide
  rw [extend_length, coins_length]
  have hp : 0 < S.length ^ (2*n+2) := Nat.pow_pos pos
  have den := Nat.mul_pos hp pos
  unfold Frac.ofDiv Frac.twoNeg
  simp only [den, ↓reduceDIte, Frac.lt_def, Nat.one_mul]
  calc _ ≤ (6*n+6) * S.length ^ (2*n+2) * 2^231 := Nat.mul_le_mul_right _ count
    _ ≤ 390 * S.length ^ (2*n+2) * 2^231 :=
        Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _ (by omega))
    _ < _ := by
      rw [Nat.mul_comm 390, Nat.mul_assoc]
      exact Nat.mul_lt_mul_of_pos_left room hp

/-! ## The extracted planes

The fork already includes the per-entry quartic condition. Its narrow
recomposition additionally needs the binary condition on its own seventh
plane. Agreement below is with the table used by the sumcheck, at each
physical block/ring/coordinate index. -/

variable {m : Nat} {A : Matrix}

def rowIndex (j : Fin m) (i : Fin R_BLK_STEPPED) (k : Fin 8) :=
  (j.val * R_BLK_STEPPED + i.val)*8 + k.val

def Covers (n : Nat) (W : Nat → E4) (f : LayerFork .twoBit 12 m R_BLK_STEPPED A) : Prop :=
  ∀ j i k, rowIndex j i k < 2^(n-3) ∧
    ∀ p, p < 8 → W (8*rowIndex j i k+p) = Slot.embedE4 (planes f.witness j i k p)

theorem fork_range (n : Nat) (L W : Nat → E4) (target : E4)
    (f : LayerFork .twoBit 12 m R_BLK_STEPPED A) (agree : Covers n W f)
    (ok : ¬ Fails n L W target) :
    SignCheck f.witness ∧ Ranged f.witness := by
  have sign : SignCheck f.witness := by
    intro j i k
    rw [← (agree j i k).2 7 (by decide)]
    exact Classical.byContradiction fun ne =>
      ok (.inr (.inr ⟨rowIndex j i k, (agree j i k).1, ne⟩))
  refine ⟨sign, fun j i k => narrow_range _ ?_ (sign j i k)⟩
  intro p _
  exact (DigitMode.twoBit.vanish_centeredF60_iff _).mp (f.vanishOk j i _)

theorem fork_sound (S : List E4) (nd : S.Nodup) (n : Nat) (hn : 3 ≤ n)
    (L W : Nat → E4) (q target : E4) (z : Ledger) (P : Prover)
    (f : LayerFork .twoBit 12 m R_BLK_STEPPED A) (agree : Covers n W f)
    (bad : ¬ (SignCheck f.witness ∧ Ranged f.witness)) :
    ((extend (coins S n) S).filter (accepts L W q target z P)).length ≤
      (6*n+6) * S.length ^ (2*n+2) :=
  endpoint_sound S nd n hn L W q target z P
    (Classical.byContradiction fun ok => bad (fork_range n L W target f agree ok))

/-! ## Compressed grids

The internal rounds use the prefix/suffix branch of links::protocol::interpolate.
The table below contains the inverse factorials through 9 in F60. -/

namespace Grid

private def invFact : Nat → E4
  | 0 | 1 => 1
  | 2 => inv2E4
  | 3 => inv6E4
  | 4 => inv24E4
  | 5 => embedF4 ⟨451560922637681576, by decide⟩
  | 6 => embedF4 ⟨843874490177511314, by decide⟩
  | 7 => embedF4 ⟨614662714856864435, by decide⟩
  | 8 => embedF4 ⟨797408779736387165, by decide⟩
  | 9 => embedF4 ⟨985317701331590356, by decide⟩
  | _ => 0

def falling (a : Nat) : Nat → E4 → E4
  | 0, _ => 1
  | k+1, x => (x - ((a+k : Nat) : E4)) * falling a k x

def weight (d i : Nat) (x : E4) :=
  (if (d-i)%2 = 0 then 1 else (-1:E4)) * (invFact i * invFact (d-i)) *
    (falling 0 i x * falling (i+1) (d-i) x)

private theorem falling_degree (a k : Nat) : Degree k (falling a k) := by
  induction k with
  | zero => exact degree_const _ _
  | succ k ih => exact degree_linear ih _

private theorem falling_zero (a k j : Nat) (lo : a ≤ j) (hi : j < a+k) :
    falling a k j = 0 := by
  induction k with
  | zero => omega
  | succ k ih =>
    rw [falling]
    by_cases e : j = a+k
    · rw [e]; grind only
    · rw [ih (by omega), Semiring.mul_zero]

private theorem weight_diag (d i : Nat) (hd : d = 5 ∨ d = 9) (hi : i ≤ d) :
    weight d i i = 1 := by
  suffices ∀ j : Fin (d+1), weight d j.val j.val = 1 from this ⟨i,by omega⟩
  rcases hd with rfl | rfl <;> decide +kernel

def interpolate (d : Nat) (grid : Nat → E4) (x : E4) :=
  total (d+1) fun i => grid i * weight d i x

theorem interpolate_degree (d : Nat) (grid : Nat → E4) :
    Degree d (interpolate d grid) := by
  apply pcs% degree_total d (d+1) (fun i x => grid i * weight d i x)
  intro i hi
  have h := pcs% degree_mul (falling_degree 0 i) (falling_degree (i+1) (d-i))
  rw [Nat.add_sub_of_le (by omega : i ≤ d)] at h
  exact degree_scale (degree_scale h _) _

theorem interpolate_grid (d : Nat) (hd : d = 5 ∨ d = 9) (grid : Nat → E4)
    (j : Nat) (hj : j ≤ d) : interpolate d grid j = grid j := by
  have atj (i : Nat) (hi : i < d+1) :
      grid i * weight d i j = if i = j then grid j else 0 := by
    split
    · subst i; rw [weight_diag d j hd hj, Semiring.mul_one]
    · unfold weight
      by_cases lt : i < j
      · rw [falling_zero (i+1) (d-i) j (by omega) (by omega)]; grind only
      · rw [falling_zero 0 i j (by omega) (by omega)]; grind only
  have sum (k : Nat) :
      total k (fun i => if i = j then grid j else 0) = if j < k then grid j else 0 := by
    induction k with
    | zero => simp [total]
    | succ k ih =>
      rw [total, ih]
      split <;> split <;> split <;> first | omega | grind only
  rw [interpolate, total_congr atj, sum, ite_eq_left (by omega)]

private theorem repr (d : Nat) (f : E4 → E4) (h : Degree d f) :
    ∃ c : Nat → E4, ∀ x, total (d+1) (fun i => c i * x^i) = f x := by
  induction d generalizing f with
  | zero =>
    refine ⟨fun _ => f 0, fun x => ?_⟩
    simp only [total, Semiring.pow_zero, Semiring.mul_one]
    have := h 0 x
    grind only
  | succ d ih =>
    obtain ⟨g,hg,e⟩ := h 0
    obtain ⟨cs, fit⟩ := ih g hg
    let c : Nat → E4 := fun i => if i = 0 then f 0 else cs (i-1)
    refine ⟨c, fun x => ?_⟩
    have horner (n : Nat) :
        total (n+1) (fun i => c i * x^i) =
          f 0 + x * total n (fun i => cs i * x^i) := by
      induction n with
      | zero => simp only [total, c, ↓reduceIte, Semiring.pow_zero]; grind only
      | succ n ihn =>
        rw [total, ihn, total, Semiring.pow_succ]
        have hc : c (n+1) = cs n := by simp [c]
        rw [hc]
        grind only
    rw [horner, fit]
    have := e x
    grind only

theorem coeffs_exist (d : Nat) (grid : Nat → E4) :
    ∃ c : Fin (d+1) → E4, ∀ x, evalPolyD d c x = interpolate d grid x := by
  obtain ⟨c,h⟩ := repr d _ (interpolate_degree d grid)
  refine ⟨fun i => c i.val, fun x => ?_⟩
  exact (pcs% finRange_map_sum_eq_total (d+1) (fun i => c i * x^i)).trans (h x)

noncomputable def coeffs (d : Nat) (grid : Nat → E4) :=
  Classical.choose (coeffs_exist d grid)

/-- The sent word sequence is y₀, y₂, ..., y_d. -/
def fill (claim : E4) (wire : Nat → E4) : Nat → E4
  | 0 => wire 0
  | 1 => claim - wire 0
  | i+2 => wire (i+1)

theorem bind (d : Nat) (hd : d = 5 ∨ d = 9) (claim : E4) (wire : Nat → E4) :
    let c := coeffs d (fill claim wire)
    evalPolyD d c 0 + evalPolyD d c 1 = claim ∧
    ∀ x, evalPolyD d c x = interpolate d (fill claim wire) x := by
  have he := Classical.choose_spec (coeffs_exist d (fill claim wire))
  refine ⟨?_,he⟩
  dsimp only [coeffs]
  rw [he, he]
  have h0 := interpolate_grid d hd (fill claim wire) 0 (by omega)
  have h1 := interpolate_grid d hd (fill claim wire) 1 (by omega)
  change interpolate d (fill claim wire) 0 = wire 0 at h0
  change interpolate d (fill claim wire) 1 = claim - wire 0 at h1
  rw [h0,h1]
  grind only

abbrev Wire := List E4 → Nat → E4

/-- A round uses the grid chosen on the already revealed prefix. -/
def next (d : Nat) (wire : Wire) (s : List E4 × E4) (x : E4) :=
  (s.1 ++ [x], interpolate d (fill s.2 (wire s.1)) x)

def finish (wire : Wire) (target : E4) : List E4 → E4
  | [] => target
  | x::xs => (xs.foldl (next 5 wire) (next 9 wire ([],target) x)).2

noncomputable def tail (wire : Wire) (s : List E4 × E4) : PolyDStrategy E4 5 :=
  fun xs =>
    let t := xs.foldl (next 5 wire) s
    coeffs 5 (fill t.2 (wire t.1))

private theorem tail_verify (wire : Wire) (s : List E4 × E4) (xs : List E4) (endVal : E4) :
    verifyPolyDSumcheck 5 s.2 (tail wire s) endVal xs =
      decide ((xs.foldl (next 5 wire) s).2 = endVal) := by
  induction xs generalizing s with
  | nil => rfl
  | cons x xs ih =>
    have b := bind 5 (.inl rfl) s.2 (wire s.1)
    have q : tail wire s [] = coeffs 5 (fill s.2 (wire s.1)) := rfl
    rw [verifyPolyDSumcheck]
    simp only [q, b.1, b.2 x, decide_true, Bool.true_and, List.foldl_cons]
    exact ih (next 5 wire s x)

noncomputable def asProver (target : E4) (wire : Batch → Wire) (w : Coin → E4) : Prover where
  first p := coeffs 9 (fill target (wire p []))
  rest p x := tail (wire p) (next 9 (wire p) ([],target) x)
  last c := finish (wire c.1) target c.2
  w := w

theorem verify (target : E4) (wire : Batch → Wire) (w : Coin → E4)
    (p : Batch) (xs : List E4) (endVal : E4) :
    let P := asProver target wire w
    verifyRadixSumcheck target (P.first p) (P.rest p) endVal xs =
      decide (finish (wire p) target xs = endVal) := by
  cases xs with
  | nil => rfl
  | cons x xs =>
    have b := bind 9 (.inr rfl) target (wire p [])
    simp only [asProver, verifyRadixSumcheck, b.1, b.2 x, decide_true, Bool.true_and, finish]
    exact tail_verify (wire p) (next 9 (wire p) ([],target) x) xs endVal

/-- The endpoint check on the actual interpolated end claim. Rejecting
0 and 1 at any round only removes accepting transcripts. -/
def pass (L W : Nat → E4) (q target : E4) (z : Ledger)
    (wire : Batch → Wire) (w : Coin → E4) (d : Coin × E4) : Bool :=
  let c := d.1
  (c.2.all fun x => x != 0 && x != 1) &&
    decide (endpoint L W q z c.1 c.2 (w c) (finish (wire c.1) target c.2) d.2)

theorem sound (S : List E4) (nd : S.Nodup) (n : Nat) (hn : 3 ≤ n)
    (L W : Nat → E4) (q target : E4) (z : Ledger) (wire : Batch → Wire) (w : Coin → E4)
    (fail : Fails n L W target) :
    ((extend (coins S n) S).filter (pass L W q target z wire w)).length ≤
      (6*n+6) * S.length ^ (2*n+2) := by
  let P := asProver target wire w
  let valid (d : Coin × E4) := d.1.2.all fun x => x != 0 && x != 1
  have eq : pass L W q target z wire w =
      (fun d => valid d && accepts L W q target z P d) := by
    funext d
    have h : verifyRadixSumcheck target (P.first d.1.1) (P.rest d.1.1)
        (P.last d.1) d.1.2 = true := by
      rw [verify target wire w d.1.1 d.1.2]
      exact decide_eq_true rfl
    simp only [accepts, h, Bool.true_and]
    rfl
  rw [eq, ← List.filter_filter]
  exact Nat.le_trans (List.length_filter_le ..) (endpoint_sound S nd n hn L W q target z P fail)

theorem fork_sound (S : List E4) (nd : S.Nodup) (n : Nat) (hn : 3 ≤ n)
    (L W : Nat → E4) (q target : E4) (z : Ledger) (wire : Batch → Wire) (w : Coin → E4)
    (f : LayerFork .twoBit 12 m R_BLK_STEPPED A) (agree : Covers n W f)
    (bad : ¬ (SignCheck f.witness ∧ Ranged f.witness)) :
    ((extend (coins S n) S).filter (pass L W q target z wire w)).length ≤
      (6*n+6) * S.length ^ (2*n+2) :=
  sound S nd n hn L W q target z wire w
    (Classical.byContradiction fun ok => bad (fork_range n L W target f agree ok))

end Grid

end Spliff.NarrowRange

open PositiveConeGram.AxiomAudit in
#assert_std_axioms
  Spliff.NarrowRange.sign_count
  Spliff.NarrowRange.batch_count
  Spliff.NarrowRange.vanish_at
  Spliff.NarrowRange.cube_sum
  Spliff.NarrowRange.total_sound
  Spliff.NarrowRange.endpoint_iff
  Spliff.NarrowRange.endpoint_error
  Spliff.NarrowRange.fork_range
  Spliff.NarrowRange.Grid.interpolate_grid
  Spliff.NarrowRange.Grid.verify
  Spliff.NarrowRange.Grid.sound
  Spliff.NarrowRange.Grid.fork_sound
