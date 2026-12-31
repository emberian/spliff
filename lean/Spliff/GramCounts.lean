import Spliff.AdaptiveQrom

/-! Exact counts for the Gram comparison, the width table and field contractions. -/

namespace Spliff.GramCounts
open PositiveConeGram.SchwartzZippel Lean.Grind

set_option autoImplicit false

/-- Count the tests with only the diagonal of the folded Gram discrepancy exposed. -/
def countDiagonal (S : List Int) (K t : Nat) (D : Mat) :=
  sumOverMat S K t (fun A =>
    if allRangeBool t (fun j => decide (quadForm K D (A j) (A j) = 0)) then 1 else 0)

/-- Diagonal checks separate across columns. One column is itself a full Gram test. -/
theorem countDiagonal_product (S : List Int) (K t : Nat) (D : Mat) :
    countDiagonal S K t D = countGramZero S K 1 D ^ t := by
  unfold countDiagonal
  rw [sumOverMat_prod_pred S K (fun v => decide (quadForm K D v v = 0))]
  rfl

/-- The same exchange discrepancy, checked on the diagonal or on every pair.
Both counts use the same Cartesian product of challenges. -/
theorem exchange_counts (S : List Int) (nd : S.Nodup) (hz : 0 ∈ S) (t : Nat) :
    countDiagonal S 2 t offDiag2 = (2 * S.length - 1) ^ t ∧
    countGramZero S 2 t offDiag2 = 2 * S.length ^ t - 1 ∧
    sumOverMat S 2 t (fun _ => 1) = S.length ^ (2 * t) := by
  refine ⟨?_, gram_zero_tight_offdiag_2x2 S nd hz t⟩
  rw [countDiagonal_product, (gram_zero_tight_offdiag_2x2 S nd hz 1).1, Nat.pow_one]

/-- An open half-unit interval for the rounded value of `-100 log₂ p`.
Raising to the 200th power makes both comparisons exact rational arithmetic. -/
def roundedBits (p : Frac) (b : Nat) : Prop :=
  Frac.twoNeg (2*b+1) < p ^ (200 : Nat) ∧ p ^ (200 : Nat) < Frac.twoNeg (2*b-1)

theorem exchange_rounding :
    roundedBits (Frac.ofDiv ((2*255-1)^18) (255^(2*18))) 12595 ∧
    roundedBits (Frac.ofDiv (2^18) (255^18)) 12590 ∧
    roundedBits (Frac.ofDiv (2*255^18-1) (255^(2*18))) 14290 ∧
    roundedBits (epsGramExact 255 18) 14289 := by
  unfold roundedBits
  decide +kernel

/-! ## Least widths -/

/-- `none` is the diagonal upper bound. `some k` adds `k / m^t` to the coupled
bound, including `k = 0` for the Gram test alone. -/
def error (m : Nat) (k : Option Nat) (t : Nat) : Frac :=
  match k with
  | none => Frac.ofDiv (2^t) (m^t)
  | some n => epsGramExact m t + Frac.ofDiv n (m^t)

private theorem scale_le {a b c d : Nat} (hb : 0 < b) (hd : 0 < d)
    (h : c ≤ a*d) : Frac.ofDiv c (b*d) ≤ Frac.ofDiv a b := by
  simp only [Frac.ofDiv, Nat.mul_pos hb hd, hb, ↓reduceDIte, Frac.le_def]
  exact Nat.le_trans (Nat.mul_le_mul_right b h) (Nat.le_of_eq (by ac_rfl))

theorem coupled_step (m t : Nat) (hm : 2 ≤ m) (ht : 1 ≤ t) :
    epsGramExact m (t+1) ≤ epsGramExact m t := by
  have pos : 0 < m := by omega
  have ht2 : 2 ≤ m^t := Nat.le_trans hm (by simpa using Nat.pow_le_pow_right pos ht)
  unfold epsGramExact
  rw [Nat.mul_succ 2 t, Nat.pow_add m (2*t) 2, ← Nat.mul_assoc (m-1)]
  apply scale_le (Nat.mul_pos (by omega) (Nat.pow_pos pos)) (Nat.pow_pos pos)
  have h1 : m*m^t ≤ (m-1) + 2*m*(m^t-1) := by
    have h := Nat.mul_le_mul_left m ht2
    rw [Nat.mul_sub, Nat.mul_one, Nat.mul_assoc]
    omega
  calc
    (m-1) + 2*m*(m^(t+1)-1) ≤ 2*m*m^(t+1) := by
      rw [Nat.mul_sub, Nat.mul_one]
      have h := Nat.mul_le_mul_left (2*m) (show 1 ≤ m^(t+1) from Nat.pow_pos pos)
      omega
    _ ≤ m*m*m^(t+1) := Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _ hm)
    _ = m*m^t*m^2 := by rw [Nat.pow_succ m t, Nat.pow_two]; ac_rfl
    _ ≤ ((m-1) + 2*m*(m^t-1))*m^2 := Nat.mul_le_mul_right _ h1

theorem error_antitone (m : Nat) (hm : 2 ≤ m) (k : Option Nat) (s t : Nat)
    (hs : 1 ≤ s) (hst : s ≤ t) : error m k t ≤ error m k s := by
  have pos : 0 < m := by omega
  induction hst with
  | refl => exact Frac.le_refl _
  | @step t hst ih =>
    apply Frac.le_trans _ ih
    cases k with
    | none =>
      simp only [error, Nat.pow_succ]
      exact scale_le (Nat.pow_pos pos) pos (Nat.mul_le_mul_left _ hm)
    | some n =>
      apply Frac.add_le_add (coupled_step m t hm (Nat.le_trans hs hst))
      rw [Nat.pow_succ]
      exact scale_le (Nat.pow_pos pos) pos (by
        simpa using Nat.mul_le_mul_left n (show 1 ≤ m from pos))

/-- The threshold is crossed at `w` and fails at every smaller positive width. -/
def Least (m : Nat) (k : Option Nat) (w : Nat) : Prop :=
  1 ≤ w ∧ error m k w ≤ Frac.twoNeg 128 ∧
  ∀ t, 1 ≤ t → t < w → Frac.twoNeg 128 < error m k t

theorem least_of_adjacent (m : Nat) (k : Option Nat) (w : Nat) (hm : 2 ≤ m) (hw : 1 ≤ w)
    (below : error m k w ≤ Frac.twoNeg 128) (above : Frac.twoNeg 128 < error m k (w-1)) :
    Least m k w := by
  refine ⟨hw, below, fun t ht htw => ?_⟩
  have h := error_antitone m hm k t (w-1) ht (by omega)
  rw [Frac.lt_def]
  apply Nat.lt_of_not_ge
  intro contra
  exact Nat.not_le_of_gt above (Frac.le_trans h contra)

def WidthRow (m a b c d : Nat) : Prop :=
  Least m none a ∧ Least m (some 0) b ∧ Least m (some 257) c ∧ Least m (some 1025) d

theorem width_table :
    WidthRow 3 219 82 86 88 ∧
    WidthRow 15 45 34 35 36 ∧
    WidthRow 255 19 17 18 18 ∧
    WidthRow 65535 9 9 9 9 := by
  unfold WidthRow
  repeat' first | apply least_of_adjacent | apply And.intro | decide +kernel

/-! ## Contraction on a finite alphabet -/

private theorem swap_count {A B : Type} (xs : List A) (ys : List B) (P : A → B → Bool) :
    (xs.flatMap fun x => ys.filter (P x)).length =
    (ys.flatMap fun y => xs.filter (fun x => P x y)).length := by
  induction xs with
  | nil =>
    induction ys with
    | nil => rfl
    | cons y ys ih => exact ih
  | cons x xs ih =>
    rw [List.flatMap_cons, List.length_append, ih]
    clear ih
    induction ys with
    | nil => simp
    | cons y ys hy =>
      cases h : P x y <;>
        simp only [List.flatMap_cons, List.length_append, List.filter_cons, h, Bool.false_eq_true,
          ↓reduceIte, List.length_cons] at * <;> omega

/-- Charge the baseline for every fiber, and only its excess for an exceptional fiber. -/
private theorem sum_excess {A : Type} (s : List A) (f : A → Nat) (bad : A → Bool)
    (base extra : Nat) (h : ∀ x, f x ≤ if bad x then base + extra else base) :
    (s.map f).sum ≤ (s.filter bad).length * extra + s.length * base := by
  induction s with
  | nil => simp
  | cons x xs ih =>
    have hx := h x
    cases e : bad x <;> simp [e, Nat.succ_mul] at hx ⊢ <;> omega

variable {F : Type} [CommRing F] [DecidableEq F] [Domain F]

/-- The right vector may have an extra coordinate for the independent diagonal mixer. -/
def rect (n m : Nat) (D : Nat → Nat → F) (x y : List F) : F :=
  total n (fun j => x.getD j 0 * total m (fun k => D j k * y.getD k 0))

def zeroCount (S : List F) (n m : Nat) (P : List F → List F → F) :=
  ((tuples S n).flatMap fun x => (tuples S m).filter fun y => decide (P x y = 0)).length

/-- Condition on the right vector. A single nonzero row bounds the exceptional
set. On its complement the left-vector test has a nonzero coefficient, so only
a `1/|S|` fraction can vanish. The combined bound is `(2|S|-1)/|S|²`. -/
theorem rectangular_count (S : List F) (nd : S.Nodup) (pos : 0 < S.length)
    (n m : Nat) (D : Nat → Nat → F)
    (ne : ∃ j, j < n ∧ ∃ k, k < m ∧ D j k ≠ 0) :
    zeroCount S n m (rect n m D) * S.length^2 ≤
      (2*S.length-1) * S.length^(n+m) := by
  obtain ⟨i,hi,k,hk,hD⟩ := ne
  let a := S.length^(n-1)
  let b := S.length^(m-1)
  have ha : S.length^n = a * S.length := by
    unfold a
    rw [← Nat.pow_succ, show (n-1).succ = n by omega]
  have hb : S.length^m = b * S.length := by
    unfold b
    rw [← Nat.pow_succ, show (m-1).succ = m by omega]
  let row := fun (y : List F) (j : Nat) => total m (fun l => D j l * y.getD l 0)
  let bad := fun y => decide (row y i = 0)
  let cost := fun y => ((tuples S n).filter fun x => decide (rect n m D x y = 0)).length
  have cap : ((tuples S m).filter bad).length ≤ b :=
    domain_linear_zero_count_le S nd m (D i) ⟨k,hk,hD⟩
  have fiber (y : List F) : cost y ≤ if bad y then a + a*(S.length-1) else a := by
    split
    · apply Nat.le_trans (List.length_filter_le _ _)
      rw [tuples_size, ha, Nat.add_comm, ← Nat.mul_succ, show (S.length-1).succ = S.length by omega]
      exact Nat.le_refl _
    · next good =>
      have nz : row y i ≠ 0 := fun e => good (decide_eq_true e)
      have eq (x : List F) : rect n m D x y = total n (fun j => row y j * x.getD j 0) :=
        total_congr (fun _ _ => CommSemiring.mul_comm _ _)
      simp only [cost, eq]
      exact domain_linear_zero_count_le S nd n (row y) ⟨i,hi,nz⟩
  have h : zeroCount S n m (rect n m D) ≤ a*b*(2*S.length-1) := by
    unfold zeroCount
    rw [swap_count _ _ (fun x y => decide (rect n m D x y = 0)), List.length_flatMap]
    apply Nat.le_trans (sum_excess (tuples S m) cost bad _ _ fiber)
    rw [tuples_size, hb]
    apply Nat.le_trans (Nat.add_le_add_right (Nat.mul_le_mul_right _ cap) _)
    exact Nat.le_of_eq (by
      rw [show 2*S.length-1 = (S.length-1) + S.length by omega, Nat.mul_add (a*b)]
      congr 1 <;> ac_rfl)
  apply Nat.le_trans (Nat.mul_le_mul_right _ h)
  rw [Nat.pow_add, ha, hb, Nat.pow_two]
  exact Nat.le_of_eq (by ac_rfl)

/-- Same tuple order and form as `Spliff.domain_bilinear_zero_count_le`. -/
theorem bilateral_count (S : List F) (nd : S.Nodup) (pos : 0 < S.length)
    (t : Nat) (D : Nat → Nat → F)
    (ne : ∃ j, j < t ∧ ∃ k, k < t ∧ D j k ≠ 0) :
    let pairs := (tuples S t).flatMap (fun x =>
      (tuples S t).filter fun y =>
        decide (quadFormField t D (fun j => x.getD j 0) (fun k => y.getD k 0) = 0))
    Frac.ofDiv pairs.length (S.length^(2*t)) ≤ Frac.ofDiv (2*S.length-1) (S.length^2) := by
  intro pairs
  have p : 0 < S.length^(2*t) := Nat.pow_pos pos
  have q : 0 < S.length^2 := Nat.pow_pos pos
  simp only [Frac.ofDiv, p, q, ↓reduceDIte, Frac.le_def]
  rw [Nat.two_mul t]
  exact rectangular_count S nd pos t t D ne

/-! ## Folded field claim

The right tuple contains μ followed by γ. The final column is the negative
of the (V6) target, so the same count covers a false (V6), (V7), or both. -/

def augment (t : Nat) (G : Nat → Nat → F) (d : Nat → F) (j k : Nat) :=
  if k = t then -d j else G j k

def mix (t : Nat) (v : Nat → F) (x : List F) :=
  total t fun j => x.getD j 0 * v j

def joint (t : Nat) (G : Nat → Nat → F) (d : Nat → F) (x y : List F) :=
  mix t (fun j => mix t (G j) y - y.getD t 0 * d j) x

omit [Domain F] [DecidableEq F] in
theorem joint_eq_rect (t : Nat) (G : Nat → Nat → F) (d : Nat → F) (x y : List F) :
    joint t G d x y = rect t (t+1) (augment t G d) x y := by
  apply total_congr
  intro i _
  have h : total t (fun k => augment t G d i k * y.getD k 0) = mix t (G i) y := by
    apply total_congr
    intro k hk
    rw [augment, ite_eq_right (Nat.ne_of_lt hk), CommSemiring.mul_comm]
  rw [total, h, augment, ite_eq_left rfl]
  grind only

/-- A padded table, with both target objects already folded by α. The
indicator is zero on the unused suffix of each axis of a padded grid. -/
structure Claim (F : Type) where
  active : Nat → Bool
  values : Nat → Nat → F
  gram : Nat → Nat → F
  diag : Nat → F

namespace Claim

variable (C : Claim F)

def indicator (i : Nat) : F := if C.active i then 1 else 0
def col (j i : Nat) : F := if C.active i then C.values i j else 0
def lhs (t : Nat) (x : List F) (i : Nat) := mix t (fun j => C.col j i) x
def rhs (t : Nat) (y : List F) (i : Nat) := C.lhs t y i - y.getD t 0 * C.indicator i
def gap (m : Nat) (j k : Nat) := inner m (C.col j) (C.col k) - C.gram j k
def linearGap (m : Nat) (j : Nat) := inner m (C.col j) C.indicator - C.diag j

def Invalid (m t : Nat) : Prop :=
  (∃ j, j < t ∧ ∃ k, k < t ∧ C.gap m j k ≠ 0) ∨
  (∃ j, j < t ∧ C.linearGap m j ≠ 0)

section
omit [Domain F] [DecidableEq F]

private theorem total_sub (n : Nat) (f g : Nat → F) :
    total n (fun i => f i - g i) = total n f - total n g := by
  induction n with
  | zero => simp only [total]; grind only
  | succ n ih => simp only [total, ih]; grind only

private theorem mix_inner (m t : Nat) (f : Nat → Nat → F) (x : List F) (g : Nat → F) :
    inner m (fun i => mix t (fun j => f j i) x) g = mix t (fun j => inner m (f j) g) x := by
  unfold inner mix
  generalize 2^m = n
  induction t with
  | zero =>
    induction n with
    | zero => rfl
    | succ n ih => simp only [total] at ih ⊢; grind only
  | succ t ih =>
    simp only [total, ← ih]
    clear ih
    induction n with
    | zero => simp only [total]; grind only
    | succ n hn => simp only [total, hn]; grind only

private theorem inner_swap (m : Nat) (f g : Nat → F) :
    inner m f g = inner m g f := total_congr (fun _ _ => CommSemiring.mul_comm _ _)

private theorem mix_rhs (m t : Nat) (y : List F) (j : Nat) :
    inner m (C.col j) (C.rhs t y) =
    mix t (fun k => inner m (C.col j) (C.col k)) y -
      y.getD t 0 * inner m (C.col j) C.indicator := by
  have h : inner m (C.col j) (C.rhs t y) =
      inner m (C.lhs t y) (C.col j) - y.getD t 0 * inner m (C.col j) C.indicator := by
    unfold inner rhs
    generalize 2^m = n
    induction n with
    | zero => simp only [total]; grind only
    | succ n ih => simp only [total, ih]; grind only
  rw [h]
  unfold lhs
  rw [mix_inner m t C.col y]
  exact congrArg (fun z => z - _) (congrArg (fun f => mix t f y)
    (funext fun k => inner_swap m (C.col k) (C.col j)))

theorem discrepancy (m t : Nat) (x y : List F) :
    inner m (C.lhs t x) (C.rhs t y) - joint t C.gram C.diag x y =
    rect t (t+1) (augment t (C.gap m) (C.linearGap m)) x y := by
  rw [← joint_eq_rect]
  unfold lhs
  rw [mix_inner m t C.col x]
  unfold joint mix
  rw [← total_sub]
  apply total_congr
  intro j _
  dsimp only
  rw [C.mix_rhs]
  have h : total t (fun k => y.getD k 0 * C.gap m j k) =
      total t (fun k => y.getD k 0 * inner m (C.col j) (C.col k)) -
      total t (fun k => y.getD k 0 * C.gram j k) := by
    rw [← total_sub]
    apply total_congr
    intro k _
    unfold gap
    grind only
  rw [h]
  unfold mix linearGap
  grind only

end

theorem joint_count (S : List F) (nd : S.Nodup) (pos : 0 < S.length)
    (m t : Nat) (ne : C.Invalid m t) :
    zeroCount S t (t+1) (fun x y =>
      inner m (C.lhs t x) (C.rhs t y) - joint t C.gram C.diag x y) * S.length^2 ≤
    (2*S.length-1) * S.length^(t+(t+1)) := by
  simp only [C.discrepancy]
  apply rectangular_count S nd pos
  rcases ne with ⟨j,hj,k,hk,hg⟩ | ⟨j,hj,hd⟩
  · exact ⟨j,hj,k,by omega,by rw [augment, ite_eq_right (Nat.ne_of_lt hk)]; exact hg⟩
  · exact ⟨j,hj,t,by omega,by rw [augment, ite_eq_left rfl]; grind only⟩

end Claim

/-! ## Exact openings and the extra cubic round

Here the quadratic strategy is expressed after subtracting the round masks.
The last round is the extra product in `gram_finish`, with its own three
zero-sum mask coefficients and committed endpoint pads. The checks below
assume exact ledger obligations and exact openings of those affine forms. -/

def blind (v p x : F) := (1-x)*v + x*p

def endpoint (a b p q x : F) := (1-x) * blind a p x * blind b q x

omit [DecidableEq F] [Domain F] in
theorem endpoint_degree (a b p q : F) : Degree 3 (endpoint a b p q) := by
  let g : Quad F := ⟨a*b, a*(q-b)+b*(p-a), (p-a)*(q-b)⟩
  have h : endpoint a b p q = fun x => (-1) * ((x-1)*g.eval x) := by
    funext x
    unfold endpoint blind
    simp only [g, Quad.eval]
    grind only
  rw [h]
  exact degree_scale (degree_linear g.degree 1) (-1)

structure Last (F : Type) [CommRing F] where
  sent : F → F
  deg : Degree 3 sent
  shift : F
  u : F
  v : F
  w : F
  p : F
  q : F

namespace Last
variable (L : Last F)

def mask (x : F) := L.shift + L.u * (1-(x+x)) + L.v * (x*(x-1)) + L.w * (x*(x-1)*x)
def clear (x : F) := L.sent x - L.mask x
def input := L.sent 0 + L.sent 1 - (L.shift + L.shift)

omit [DecidableEq F] [Domain F] in
theorem clear_degree : Degree 3 L.clear := by
  apply degree_sub L.deg
  let g : Quad F := ⟨L.u+L.u+L.v, L.w-L.v, -L.w⟩
  have h : L.mask = fun x => (L.shift + L.u) - (x-0)*g.eval x := by
    funext x
    simp only [mask, g, Quad.eval]
    grind only
  rw [h]
  exact degree_sub (degree_const _ _) (degree_linear g.degree 0)

omit [DecidableEq F] [Domain F] in
/-- Exact ledger and opening checks force the wire values to be the blinded factors. -/
theorem ledger (a b x y z : F)
    (left : y-x*L.p = (1-x)*a) (right : z-x*L.q = (1-x)*b)
    (obligation : L.clear x - (1-x)*y*z = 0) :
    L.clear x = endpoint a b L.p L.q x := by
  have hy : y = blind a L.p x := by unfold blind; grind only
  have hz : z = blind b L.q x := by unfold blind; grind only
  rw [hy,hz] at obligation
  unfold endpoint
  grind only

theorem roots (S : List F) (nd : S.Nodup) (a b : F) (ne : L.input ≠ a*b) :
    (S.filter (fun x => decide (L.clear x = endpoint a b L.p L.q x))).length ≤ 3 := by
  apply roots_le (degree_sub L.clear_degree (endpoint_degree a b L.p L.q)) _ (nd.filter _)
  · intro x hx
    have e := _root_.of_decide_eq_true (List.mem_filter.mp hx).2
    grind only
  · apply Classical.byContradiction
    intro none
    have eq (x : F) : L.clear x - endpoint a b L.p L.q x = 0 :=
      Classical.byContradiction fun hn => none ⟨x,hn⟩
    have h0 := eq 0
    have h1 := eq 1
    unfold clear mask endpoint blind at h0 h1
    unfold input at ne
    grind only

end Last

omit [Domain F] in
private theorem terminal_congr (c : F) (P : Strategy F) (rs : List F) (a b d e : F)
    (h : a*b = d*e) :
    verifyQuadSumcheck c P a b rs = verifyQuadSumcheck c P d e rs := by
  induction rs generalizing c P with
  | nil => simp only [verifyQuadSumcheck,h]
  | cons r rs ih => simp only [verifyQuadSumcheck,ih]

/-- One strategy for the quadratic rounds. The cubic may depend on all `m`
previous challenges, and is fixed before its own challenge. -/
structure Play (F : Type) [CommRing F] where
  rounds : Strategy F
  last : List F → Last F

def Play.count (P : Play F) (S : List F) (m : Nat) (c : F) (f g : Nat → F) :=
  ((tuples S m).map fun rs =>
    let L := P.last rs
    if verifyQuadSumcheck c P.rounds L.input 1 rs then
      (S.filter fun x => decide (L.clear x = endpoint (mle f rs) (mle g rs) L.p L.q x)).length
    else 0).sum

theorem Play.sound (P : Play F) (S : List F) (nd : S.Nodup) (pos : 0 < S.length)
    (m : Nat) (c : F) (f g : Nat → F) (ne : c ≠ inner m f g) :
    P.count S m c f g ≤ (2*m+3)*S.length^m := by
  unfold count
  refine Nat.le_trans (sum_cap (tuples S m) _ (passes c P.rounds f g) S.length 3 ?_) ?_
  · intro rs
    dsimp only
    split
    · next h =>
      split
      · exact List.length_filter_le _ _
      · next fail =>
        apply Last.roots _ S nd
        intro he
        apply fail
        unfold passes
        rw [← terminal_congr c P.rounds rs (P.last rs).input 1 _ _ (by
          rw [Semiring.mul_one, he])]
        exact h
    · exact Nat.zero_le _
  · have bound := quadSumcheck_sound_frac S nd pos m c P.rounds f g ne
    simp only [Frac.ofDiv, Nat.pow_pos pos, pos, ↓reduceDIte, Frac.le_def, accepted] at bound
    rw [tuples_size, Nat.add_mul, Nat.mul_comm 3]
    exact Nat.add_le_add_right bound _

omit [Domain F] [DecidableEq F] in
/-- Subtracting the active-row correction on the cube and adding it back
to the opened right factor are inverse at every multilinear point. -/
theorem Claim.restore (C : Claim F) (t : Nat) (y rs : List F) :
    mle (C.rhs t y) rs + y.getD t 0 * mle C.indicator rs = mle (C.lhs t y) rs := by
  have h (f g : Nat → F) :
      mle (fun i => f i - y.getD t 0 * g i) rs + y.getD t 0 * mle g rs = mle f rs := by
    induction rs generalizing f g with
    | nil => simp only [mle]; grind only
    | cons r rs ih =>
      simp only [mle]
      have e : restrictBit r (fun i => f i - y.getD t 0 * g i) =
          fun i => restrictBit r f i - y.getD t 0 * restrictBit r g i := by
        funext i
        unfold restrictBit
        grind only
      rw [e]
      exact ih _ _
  exact h _ _

omit [Domain F] [DecidableEq F] in
/-- The exact affine-opening obligations used by `gram_finish` and the public
correction of `val_g`. Multiplying through by `1-r` also covers the rejected
case `r=1`. The count can safely include rejected challenges. -/
theorem Claim.endpoint_iff (C : Claim F) (t : Nat) (x y rs : List F) (L : Last F) (r : F) :
    (∃ a b : F,
      a-r*L.p = (1-r)*mle (C.lhs t x) rs ∧
      b-r*L.q + (1-r)*(y.getD t 0 * mle C.indicator rs) = (1-r)*mle (C.lhs t y) rs ∧
      L.clear r - (1-r)*a*b = 0) ↔
    L.clear r = endpoint (mle (C.lhs t x) rs) (mle (C.rhs t y) rs) L.p L.q r := by
  rw [← C.restore t y rs]
  constructor
  · rintro ⟨a,b,ha,hb,ob⟩
    exact L.ledger _ _ r a b ha (by grind only) ob
  · intro h
    refine ⟨blind (mle (C.lhs t x) rs) L.p r, blind (mle (C.rhs t y) rs) L.q r,
      ?_, ?_, ?_⟩
    · unfold blind; grind only
    · unfold blind; grind only
    · rw [h]; unfold endpoint; grind only

private theorem sum_const {A : Type} (s : List A) (k : Nat) :
    (s.map (fun _ => k)).sum = s.length*k := by
  induction s with
  | nil => simp
  | cons a s ih => simp [ih, Nat.succ_mul, Nat.add_comm]

omit [Domain F] in
theorem Play.cap (P : Play F) (S : List F) (m : Nat) (c : F) (f g : Nat → F) :
    P.count S m c f g ≤ S.length^m*S.length := by
  unfold count
  rw [← tuples_size S m]
  generalize tuples S m = l
  induction l with
  | nil => simp
  | cons r rs ih =>
    rw [List.map_cons, List.sum_cons, List.length_cons, Nat.succ_mul, Nat.add_comm _ S.length]
    apply Nat.add_le_add _ ih
    dsimp only
    split
    · exact List.length_filter_le _ _
    · exact Nat.zero_le _

def challenges (S : List F) (t : Nat) :=
  (tuples S t).flatMap (fun x => (tuples S (t+1)).map (Prod.mk x))

omit [CommRing F] [DecidableEq F] [Domain F] in
theorem challenges_size (S : List F) (t : Nat) :
    (challenges S t).length = S.length^(t+(t+1)) := by
  simp only [challenges, List.length_flatMap, List.length_map, sum_const, tuples_size, Nat.pow_add]

def Claim.count (C : Claim F) (S : List F) (m t : Nat)
    (P : List F → List F → Play F) :=
  ((challenges S t).map fun z =>
    (P z.1 z.2).count S m (joint t C.gram C.diag z.1 z.2) (C.lhs t z.1) (C.rhs t z.2)).sum

/-- Fixed false field claim with exact openings. For `q = |S|`, the error is
`(2q−1)/q² + (2m+3)/q`, allowing a different adaptive play for every mixer
tuple. The last summand includes the extra cubic product challenge. -/
theorem Claim.sound (C : Claim F) (S : List F) (nd : S.Nodup) (pos : 0 < S.length)
    (m t : Nat) (ne : C.Invalid m t) (P : List F → List F → Play F) :
    C.count S m t P * S.length^2 ≤
      ((2*S.length-1) + (2*m+3)*S.length) * (S.length^(t+(t+1)) * (S.length^m*S.length)) := by
  let bad := fun z : List F × List F =>
    decide (inner m (C.lhs t z.1) (C.rhs t z.2) - joint t C.gram C.diag z.1 z.2 = 0)
  have h : ((challenges S t).filter bad).length * S.length^2 ≤
      (2*S.length-1) * S.length^(t+(t+1)) := by
    have hj := C.joint_count S nd pos m t ne
    simp only [challenges, bad, List.filter_flatMap, List.filter_map, List.length_flatMap,
      List.length_map, Function.comp_def, zeroCount] at hj ⊢
    exact hj
  unfold count
  refine Nat.le_trans (Nat.mul_le_mul_right _
    (sum_cap (challenges S t) _ bad (S.length^m*S.length) ((2*m+3)*S.length^m) ?_)) ?_
  · intro z
    split
    · exact Play.cap ..
    · next good =>
      apply Play.sound _ _ nd pos
      intro he
      apply good
      unfold bad
      exact _root_.decide_eq_true (by rw [he]; grind only)
  · rw [challenges_size, Nat.add_mul, Nat.add_mul (2*S.length-1)]
    apply Nat.add_le_add
    · rw [Nat.mul_right_comm _ _ (S.length^2), ← Nat.mul_assoc (2*S.length-1)]
      exact Nat.mul_le_mul_right _ h
    · rw [Nat.pow_two]
      exact Nat.le_of_eq (by ac_rfl)

/-- Contraction and masked sumcheck bounds for the same field enumerator. -/
def FieldRates (S : List F) (q : Nat) : Prop :=
  (∀ (t : Nat) (D : Nat → Nat → F), (∃ j, j < t ∧ ∃ k, k < t ∧ D j k ≠ 0) →
    zeroCount S t t (rect t t D) * q^2 ≤ (2*q-1) * q^(2*t)) ∧
  (∀ (C : Claim F) (m t : Nat), C.Invalid m t → ∀ (P : List F → List F → Play F),
    C.count S m t P * q^2 ≤ ((2*q-1) + (2*m+3)*q) * (q^(t+(t+1)) * (q^m*q)))

theorem field_rates (S : List F) (q : Nat) (spec : S.Nodup ∧ S.length = q) (pos : 0 < q) :
    FieldRates S q := by
  rw [← spec.2] at pos ⊢
  refine ⟨fun t D ne => ?_, fun C m t ne P => C.sound S spec.1 pos m t ne P⟩
  rw [Nat.two_mul t]
  exact rectangular_count S spec.1 pos t t D ne

open SingleRingZeroBridge AdaptiveQrom.Splf60

theorem e4_rates : FieldRates e4Coins (P60^4) :=
  field_rates e4Coins _ e4Coins_spec (Nat.pow_pos (by decide))

theorem slot8_rates : FieldRates slot8Coins (P60^8) :=
  field_rates slot8Coins _ slot8Coins_spec (Nat.pow_pos (by decide))

/-! ## The active-row correction for a ragged padded grid -/
section
omit [DecidableEq F] [Domain F]

/-- Low bits first, as in `lt_prefix_e4`. A remaining high bit means that the
bound reaches the entire cube. -/
def prefixLoop : Nat → F → List F → F
  | n, a, [] => if n = 0 then a else 1
  | n, a, r::rs =>
    prefixLoop (n/2) (if n%2 = 1 then 1-r+r*a else (1-r)*a) rs

private theorem prefix_loop_spec (n : Nat) (a : F) (rs : List F) :
    mle (fun i => if i < n then 1 else if i = n then a else 0) rs = prefixLoop n a rs := by
  induction rs generalizing n a with
  | nil => cases n <;> simp [mle, prefixLoop]
  | cons r rs ih =>
    rw [mle, prefixLoop, ← ih]
    apply congrArg (fun f => mle f rs)
    funext i
    unfold restrictBit
    dsimp only
    grind

theorem prefix_mle (n : Nat) (rs : List F) :
    mle (fun i => if i < n then 1 else 0) rs = prefixLoop n 0 rs := by
  simpa using prefix_loop_spec n 0 rs

/-- The `OuterCascade.mle_split` identity, generalized to both extension fields. -/
private theorem split_axis (f : Nat → F) (rs ts : List F) :
    mle f (rs++ts) = mle (fun j => mle (fun i => f (2^rs.length*j+i)) rs) ts := by
  induction rs generalizing f with
  | nil => simp [mle]
  | cons x rs ih =>
    rw [List.cons_append,mle,ih,List.length_cons,Nat.pow_succ]
    apply congrArg (fun g => mle g ts)
    funext j
    rw [mle]
    apply congrArg (fun g => mle g rs)
    funext i
    unfold restrictBit
    rw [show 2*(2^rs.length*j+i) = 2^rs.length*2*j+2*i by grind only,Nat.add_assoc]

private theorem axis_ext (rs : List F) (f g : Nat → F)
    (h : ∀ i, i < 2^rs.length → f i = g i) : mle f rs = mle g rs :=
  (mle_eq_iff _ _ _).2 h rs rfl

private theorem total_trim (f g : Nat → F) (n m : Nat) (nm : n ≤ m)
    (eq : ∀ i, i < m → f i = if i < n then g i else 0) :
    total m f = total n g := by
  induction nm with
  | refl => exact total_congr fun i hi => by rw [eq i hi, ite_eq_left hi]
  | @step m h ih =>
    rw [total, ih (fun i hi => eq i (by omega)), eq _ (by omega),
      ite_eq_right (Nat.not_lt_of_ge h), Semiring.add_zero]

/-- Evaluate only the table axis explicitly. Each table can have its own
number of valid panels and its own number of valid wires per panel. -/
theorem Claim.active_grid (C : Claim F) (rv rp rt : List F) (T : Nat)
    (panels wires : Nat → Nat) (fit : T ≤ 2^rt.length)
    (grid : ∀ i, i < 2^rt.length → ∀ j, j < 2^rp.length → ∀ k, k < 2^rv.length →
      C.active (2^rv.length*(2^rp.length*i+j)+k) =
        decide (i < T ∧ j < panels i ∧ k < wires i)) :
    mle C.indicator (rv ++ rp ++ rt) =
      total T (fun i => eqBasis rt i * prefixLoop (panels i) 0 rp * prefixLoop (wires i) 0 rv) := by
  rw [List.append_assoc, split_axis, split_axis, mle_eq_total_eqBasis]
  apply total_trim _ _ _ _ fit
  intro i hi
  have e (j : Nat) (hj : j < 2^rp.length) :
      mle (fun k => C.indicator (2^rv.length*(2^rp.length*i+j)+k)) rv =
        if i < T ∧ j < panels i then prefixLoop (wires i) 0 rv else 0 := by
    by_cases valid : i < T ∧ j < panels i
    · rw [ite_eq_left valid, ← prefix_mle]
      apply axis_ext
      intro k hk
      simp [Claim.indicator, grid i hi j hj k hk, valid.1, valid.2]
    · rw [ite_eq_right valid, ← mle_const (0 : F) rv]
      apply axis_ext
      intro k hk
      have no : ¬ (i < T ∧ j < panels i ∧ k < wires i) := fun h => valid ⟨h.1,h.2.1⟩
      simp [Claim.indicator, grid i hi j hj k hk, no]
  rw [axis_ext rp _ _ e]
  by_cases valid : i < T
  · rw [ite_eq_left valid, ← prefix_mle (panels i), Semiring.mul_assoc, ← mle_mul_const]
    apply congrArg (eqBasis rt i * ·)
    apply axis_ext
    intro j _
    by_cases h : j < panels i <;> simp [valid, h, Semiring.one_mul, Semiring.zero_mul]
  · simp [valid, mle_const, Semiring.mul_zero]

end
end Spliff.GramCounts
