import PositiveConeGram.Extraction
open PositiveConeGram.Extraction PositiveConeGram.SchwartzZippel
namespace Spliff

structure Key where
  q : Nat
  rows : Nat
  A : Mat

def Key.apply (k : Key) (n : Nat) (x : Vec) : Vec :=
  fun r => ip n (k.A r) x % (k.q : Int)

def Key.params (k : Key) (n : Nat) : GramParams :=
  {profileB4_M20_K256_Bin1 with q := k.q, M := n, kappa := 1, d := k.rows}

def Small (n b : Nat) (x : Vec) := ∀ i, i < n → (x i).natAbs ≤ b

/-- Squared bound avoids rounding the Euclidean radius up to a coarse integer. -/
def Collision (k : Key) (n b : Nat) (z : Vec) :=
  (∃ i, i < n ∧ ¬ (k.q : Int) ∣ z i) ∧
  (∀ r, r < k.rows → k.apply n z r = 0) ∧
  sq n z ≤ (n : Int) * b * b

theorem Collision.msis {k : Key} {n b : Nat} {z : Vec} (h : Collision k n b z)
    {β : Int} (size : (n : Int) * b * b ≤ β * β) :
    MSISCollisionLe (k.params n) k.A β z := by
  exact ⟨h.1,fun r hr => h.2.1 r (by simpa [Key.params,nSis] using hr),Int.le_trans h.2.2 size⟩

theorem small_sq {n b : Nat} {z : Vec} (h : Small n b z) :
    sq n z ≤ (n : Int) * b * b := by
  induction n with
  | zero => simp [sq,sumR]
  | succ n ih =>
    have e := ih fun i hi => h i (by omega)
    have hz := h n (by omega)
    have p : 0 ≤ ((b : Int) - z n) * (b + z n) := Int.mul_nonneg (by omega) (by omega)
    have s : z n * z n ≤ (b : Int)*b := by
      rw [show ((b : Int) - z n) * (b + z n) = (b : Int)*b - z n*z n by grind only] at p
      omega
    have eq : ((↑(n+1 : Nat)) : Int) * b * b = (n : Int) * b * b + (b : Int)*b := by
      rw [Int.natCast_succ]; grind only
    rw [eq]
    exact Int.add_le_add e s

theorem ip_difference (n : Nat) (a x y : Vec) :
    ip n a (fun i => x i-y i) = ip n a x - ip n a y := by
  simp only [ip,Int.mul_sub,sumR_sub_ext]

theorem opening_unique_or_msis {n b : Nat} {k : Key} {x y : Vec}
    (small : 2*b < k.q) (hx : Small n b x) (hy : Small n b y)
    (eq : ∀ r, r < k.rows → k.apply n x r = k.apply n y r) :
    (∀ i, i < n → x i = y i) ∨ Collision k n (2*b) (fun i => x i-y i) := by
  by_cases same : ∀ i, i < n → x i = y i
  · exact .inl same
  have lim : Small n (2*b) (fun i => x i-y i) := by
    intro i hi
    have := hx i hi
    have := hy i hi
    dsimp; omega
  right
  refine ⟨?_,?_,small_sq lim⟩
  · apply Classical.byContradiction
    intro bad
    apply same
    intro i hi
    have dvd : (k.q : Int) ∣ x i-y i := Classical.byContradiction (fun h => bad ⟨i,hi,h⟩)
    have hz := Int.eq_zero_of_dvd_of_natAbs_lt_natAbs dvd
      (Nat.lt_of_le_of_lt (lim i hi) small)
    omega
  · intro r hr
    unfold Key.apply
    rw [ip_difference]
    exact Int.emod_eq_emod_iff_emod_sub_eq_zero.mp (eq r hr)

/-- Four limbs per signed integer. The last limb is signed. The verifier
    bounds it explicitly, so there is no silent truncation of high bits. -/
def limb (z : Int) : Nat → Int
  | 0 => z % 65536
  | 1 => z / 65536 % 65536
  | 2 => z / 65536 / 65536 % 65536
  | _ => z / 65536 / 65536 / 65536

theorem recombine (z : Int) :
    limb z 0 + 65536*(limb z 1 + 65536*(limb z 2 + 65536*limb z 3)) = z := by
  simp only [limb,Int.emod_add_mul_ediv]

def digitDecomp (x : Vec) : Vec := fun i => limb (x (i/4)) (i%4)

theorem decomp_at (x : Vec) (i j : Nat) (h : j < 4) :
    digitDecomp x (4*i+j) = limb (x i) j := by
  unfold digitDecomp
  rw [show (4*i+j)/4 = i by omega,show (4*i+j)%4 = j by omega]

def Key.root (k : Key) (n : Nat) (x : Vec) := k.apply (4*n) (digitDecomp x)

def Opens (k : Key) (n : Nat) (root x : Vec) :=
  Small (4*n) 65535 (digitDecomp x) ∧ ∀ r, r < k.rows → k.root n x r = root r

theorem roots_bind {k : Key} {n : Nat} {u x y : Vec} (hq : 131070 < k.q)
    (hx : Opens k n u x) (hy : Opens k n u y) :
    (∀ i, i < n → x i = y i) ∨
      Collision k (4*n) 131070 (fun i => digitDecomp x i - digitDecomp y i) := by
  rcases opening_unique_or_msis (k := k) hq hx.1 hy.1
      (fun r hr => (hx.2 r hr).trans (hy.2 r hr).symm) with eq|col
  · left
    intro i hi
    have e (j : Nat) (hj : j < 4) : limb (x i) j = limb (y i) j := by
      rw [← decomp_at _ i j hj,← decomp_at _ i j hj]; apply eq; omega
    calc
      x i = _ := (recombine (x i)).symm
      _ = y i := by rw [e 0 (by decide),e 1 (by decide),e 2 (by decide),e 3 (by decide),recombine]
  · exact .inr col

def allBelow (n : Nat) (test : Nat → Bool) := (List.range n).all test

theorem allBelow_iff {n : Nat} {test : Nat → Bool} :
    allBelow n test = true ↔ ∀ i, i < n → test i = true := by
  simp [allBelow,List.all_eq_true]

def checkRoot (k : Key) (n : Nat) (u x : Vec) : Bool :=
  allBelow (4*n) (fun i => decide ((digitDecomp x i).natAbs ≤ 65535)) &&
    allBelow k.rows (fun r => decide (k.root n x r = u r))

theorem checkRoot_iff (k : Key) (n : Nat) (u x : Vec) :
    checkRoot k n u x = true ↔ Opens k n u x := by
  simp only [checkRoot, Bool.and_eq_true,allBelow_iff,decide_eq_true_eq,Opens,Small]

theorem digit_small {x : Vec} {n : Nat} (h : Small n (2^63) x) :
    Small (4*n) 65535 (digitDecomp x) := by
  intro i hi
  have hz := h (i/4) (by omega)
  unfold digitDecomp
  have e : i%4 = 0 ∨ i%4 = 1 ∨ i%4 = 2 ∨ i%4 = 3 := by omega
  rcases e with e|e|e|e <;> rw [e] <;> simp only [limb] <;> omega

/-- A second word handles unreduced projections against full-width key entries. -/
def wide (v : Vec) : Vec := fun i =>
  if i%2 = 0 then v (i/2) % (2^63) else v (i/2) / (2^63)

theorem wide_small {n : Nat} {x : Vec} (h : Small n (2^126) x) : Small (2*n) (2^63) (wide x) := by
  intro i hi
  have hx := h (i/2) (by omega)
  unfold wide
  split <;> omega

theorem wide_injective {x y : Vec} {n : Nat} (eq : ∀ i, i < 2*n → wide x i = wide y i) :
    ∀ i, i < n → x i = y i := by
  intro i hi
  have e := eq (2*i) (by omega)
  have f := eq (2*i+1) (by omega)
  simp only [wide,show 2*i%2 = 0 by omega,show (2*i+1)%2 = 1 by omega,
    show 2*i/2 = i by omega,show (2*i+1)/2 = i by omega,Nat.one_ne_zero,↓reduceIte] at e f
  omega

/-- Explicit-collision binding for `wide`-encoded tables.
    **Anti-vacuity law**: Never replace the constructed difference vector
    `fun i => digitDecomp (wide x) i - digitDecomp (wide y) i` with a bare existential
    `∃ z, Collision ...`! Whenever a root compresses (`65536^{4*(2*n)} > q^rows`, or
    `2^M > q^{n_SIS}`), a bare existential collision holds unconditionally by Dirichlet's
    pigeonhole principle, turning `P ∨ (∃ z, Collision ...)` into `P ∨ True`. -/
theorem wide_bind {k : Key} {n : Nat} {u x y : Vec} (hq : 131070 < k.q)
    (hx : checkRoot k (2*n) u (wide x) = true) (hy : checkRoot k (2*n) u (wide y) = true) :
    (∀ i, i < n → x i = y i) ∨
      Collision k (4*(2*n)) 131070 (fun i => digitDecomp (wide x) i - digitDecomp (wide y) i) := by
  rcases roots_bind hq ((checkRoot_iff ..).mp hx) ((checkRoot_iff ..).mp hy) with h|h
  · exact Or.inl (wide_injective h)
  · exact Or.inr h

end Spliff
