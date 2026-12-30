import Spliff.Srel.Codec

/-!
# `PositiveConeGram.Gates` — Positive-Cone Integer Arithmetization & Topological Cone Pruning

Mechanizes the positive-cone gate, multi-operand carry, 2D `√N_lut` lookup, and `MemCheck`
address-monotonicity gadgets over `ℤ` using Lean’s standard library:

1. **Boolean Defect (`boolDefect`)**:
   `boolDefect a = a * (a - 1) ≥ 0`, `(boolDefect a) % 2 = 0`, and
   `boolDefect a = 0 ↔ (a = 0 ∨ a = 1)`.
2. **Parity-Pruned `AND` + 0-Bit Virtual `XOR` (`Williams–Xi` Lemma 3.2 & 1-Row Inductive Form)**:
   - Full 3-term cone (dropping `boolDefect z`):
     `0 ≤ boolDefect x + boolDefect y + boolDefect (x + y - 2 * z)`, vanishing iff
     `(x = 0 ∨ x = 1) ∧ (y = 0 ∨ y = 1) ∧ z = x * y ∧ (x + y - 2 * z) = xorInt x y`.
   - 1-Row Topological Inductive `AND`: assuming `(x = 0 ∨ x = 1) ∧ (y = 0 ∨ y = 1)` from upstream
     gates, `boolDefect (x + y - 2 * z) = 0 ↔ (z = x * y ∧ (z = 0 ∨ z = 1) ∧ x + y - 2 * z = xorInt x y)`.
3. **1-Row Topological Inductive Full-Adder (`3`-Way `XOR` + `Maj`)**:
   Assuming `x, y, cin ∈ {0, 1}`,
   `boolDefect (x + y + cin - 2 * cout) = 0 ↔ (cout = majInt x y cin ∧ (cout = 0 ∨ cout = 1) ∧ x + y + cin - 2 * cout = xor3Int x y cin)`.
4. **Multi-Operand Carry & 2-Row 5-Input Skip-Adder Cone (`SHA-256` 5-operand add & `Keccak` 5/7-way `XOR`)**:
   - 3-term carry cone (`multi_operand_carry_cone_iff`): for `S ∈ [0..7]`,
     `boolDefect c1 + boolDefect c2 + boolDefect (S - 2*c1 - 4*c2) = 0` iff
     `c1, c2, (S - 2*c1 - 4*c2) ∈ {0, 1}`, `S = (S % 2) + 2*c1 + 4*c2`, `c1 = (S / 2) % 2`, `c2 = S / 4`.
   - **2-Row 5-Input Skip-Adder (`five_input_skip_adder_two_row_iff`)**: for `0 ≤ s ≤ 7` and
     `u = s - 2*l - 4*h`, `boolDefect u + boolDefect l = 0` **already** forces `h = s / 4 ∈ {0, 1}`
     with **zero** `boolDefect h` row (saving another `11.5%` positive-cone rows per `SHA-256`).
5. **2D `√N_lut` Positive-Cone Lookup (`Williams–Xi` Lemma 3.3)**:
   `psi w = sumBoolDefect w + 2 * (w.sum - 1)^2` satisfies `0 ≤ psi w`, `(psi w) % 2 = 0`,
   `psi w = 0 ↔ IsOneHot w`, and `sqNorm w ≤ psi w + 1` for **every** `w : List Int`.
   Via exact integer Cauchy–Schwarz (`int_cauchy_schwarz`), `lambdaLookup H table r c` satisfies
   `0 ≤ lambdaLookup H table r c` and `lambdaLookup H table r c = 0 ↔ ValidTableRead H table r c`
   over **all** `(r, c) : List Int × List Int` (including arbitrary negative cheating integers).
6. **`MemCheck` Positive-Cone Address-Monotonicity Gadget (`SECURITY_AUDIT.md` §5.1)**:
   `a1 - a0 = u + 1 - s` with `s ∈ {0, 1}`, `u = ∑_{b < W} 2^b u_b` (`u_b ∈ {0, 1}`), and virtual
   wires `boolDefect (s + u_b) = 0` holds iff
   `(s = 1 ∧ a1 = a0 ∧ u = 0) ∨ (s = 0 ∧ a1 ≥ a0 + 1 ∧ a1 - a0 - 1 = u ∧ u < 2^W)`.
-/

namespace PositiveConeGram.Gates

set_option autoImplicit false

/-! ## 1. Core Positive-Cone Boolean Defect -/

/-- Positive-cone quadratic booleanity defect `a * (a - 1)` over `ℤ`. -/
def boolDefect (a : Int) : Int := a * (a - 1)

/-- Integer parity / Boolean `XOR` on `{0, 1}`: `(x + y) % 2 ∈ {0, 1}`. -/
def xorInt (x y : Int) : Int := (x + y) % 2

/-- Integer 3-way Boolean `XOR` on `{0, 1}`: `(x + y + cin) % 2 ∈ {0, 1}`. -/
def xor3Int (x y cin : Int) : Int := (x + y + cin) % 2

/-- Integer 3-input Boolean `Majority` on `{0, 1}`: `(x + y + cin) / 2 ∈ {0, 1}`. -/
def majInt (x y cin : Int) : Int := (x + y + cin) / 2

theorem mul_self_nonneg (x : Int) : 0 ≤ x * x := by
  by_cases h : 0 ≤ x
  · exact Int.mul_nonneg h h
  · have h2 : 0 ≤ (-x) * (-x) := Int.mul_nonneg (by omega) (by omega)
    have heq : (-x) * (-x) = x * x := by rw [Int.neg_mul, Int.mul_neg, Int.neg_neg]
    omega

theorem mul_self_eq_zero_iff (x : Int) : x * x = 0 ↔ x = 0 := by
  constructor
  · intro h; exact (Int.mul_eq_zero.mp h).elim id id
  · intro h; subst h; rfl

/-- Over all `a : Int`, `0 ≤ boolDefect a`. -/
theorem boolDefect_nonneg (a : Int) : 0 ≤ boolDefect a := by
  unfold boolDefect
  by_cases h1 : 1 ≤ a
  · exact Int.mul_nonneg (by omega) (by omega)
  · have h0 : a ≤ 0 := by omega
    have h : 0 ≤ (-a) * (1 - a) := Int.mul_nonneg (by omega) (by omega)
    have heq : (-a) * (1 - a) = a * (a - 1) := by
      rw [Int.neg_mul, Int.mul_sub, Int.mul_sub, Int.mul_one]
      omega
    omega

/-- `boolDefect a = 0` iff `a = 0 ∨ a = 1`. -/
theorem boolDefect_eq_zero_iff (a : Int) : boolDefect a = 0 ↔ (a = 0 ∨ a = 1) := by
  unfold boolDefect
  constructor
  · intro h
    rcases Int.mul_eq_zero.mp h with h0 | h1
    · exact Or.inl h0
    · exact Or.inr (by omega)
  · intro h
    rcases h with rfl | rfl <;> rfl

/-- For every integer `a`, `a * (a - 1)` is even (`% 2 = 0`). -/
theorem boolDefect_even (a : Int) : boolDefect a % 2 = 0 := by
  unfold boolDefect
  have hdiv : 2 * (a / 2) + a % 2 = a := by omega
  have hrem : a % 2 = 0 ∨ a % 2 = 1 := by omega
  rcases hrem with h0 | h1
  · have ha : a = 2 * (a / 2) := by omega
    have hm : a * (a - 1) = 2 * ((a / 2) * (a - 1)) := by
      conv => lhs; arg 1; rw [ha]
      rw [Int.mul_assoc]
    omega
  · have ha1 : a - 1 = 2 * (a / 2) := by omega
    have hm : a * (a - 1) = 2 * (a * (a / 2)) := by
      rw [ha1, ← Int.mul_assoc, Int.mul_comm a 2, Int.mul_assoc]
    omega

/-- Minimum nonzero Boolean defect over `ℤ` is `2`: if `a ∉ {0, 1}`, then `2 ≤ boolDefect a`. -/
theorem boolDefect_ge_two_of_non_bool (a : Int) (h0 : a ≠ 0) (h1 : a ≠ 1) : 2 ≤ boolDefect a := by
  have hnn := boolDefect_nonneg a
  have hev := boolDefect_even a
  have hne : boolDefect a ≠ 0 := by
    intro hz
    rcases (boolDefect_eq_zero_iff a).mp hz with rfl | rfl <;> contradiction
  omega

/-- Sum of positive-cone boolean defects `∑ x_i (x_i - 1)`. -/
def sumBoolDefect : List Int → Int
  | [] => 0
  | x :: xs => boolDefect x + sumBoolDefect xs

theorem sumBoolDefect_nonneg : ∀ w : List Int, 0 ≤ sumBoolDefect w
  | [] => Int.le_refl 0
  | x :: xs => Int.add_nonneg (boolDefect_nonneg x) (sumBoolDefect_nonneg xs)

theorem sumBoolDefect_even : ∀ w : List Int, sumBoolDefect w % 2 = 0
  | [] => rfl
  | x :: xs => by
    simp only [sumBoolDefect]
    rw [Int.add_emod, boolDefect_even x, sumBoolDefect_even xs]
    decide

theorem sumBoolDefect_eq_zero_iff : ∀ w : List Int,
    sumBoolDefect w = 0 ↔ ∀ x ∈ w, x = 0 ∨ x = 1
  | [] => by simp [sumBoolDefect]
  | x :: xs => by
    simp only [sumBoolDefect, List.mem_cons]
    have hx := boolDefect_nonneg x
    have hxs := sumBoolDefect_nonneg xs
    constructor
    · intro h a ha
      rcases ha with rfl | hmem
      · exact (boolDefect_eq_zero_iff a).mp (by omega)
      · exact (sumBoolDefect_eq_zero_iff xs).mp (by omega) a hmem
    · intro hall
      have h1 := (boolDefect_eq_zero_iff x).mpr (hall x (Or.inl rfl))
      have h2 := (sumBoolDefect_eq_zero_iff xs).mpr (fun a ha => hall a (Or.inr ha))
      omega

/-- Convert a whole cone into interval bounds before doing linear arithmetic. -/
theorem sumBoolDefect_eq_zero_iff_bounds (xs : List Int) :
    sumBoolDefect xs = 0 ↔ ∀ x ∈ xs, 0 ≤ x ∧ x ≤ 1 := by
  rw [sumBoolDefect_eq_zero_iff]
  exact ⟨fun h x hx => by have := h x hx; omega, fun h x hx => by have := h x hx; omega⟩

/-- On Boolean inputs `x, y ∈ {0, 1}`, `xorInt x y` equals standard Boolean disequilibrium. -/
theorem xorInt_eq_ite_of_bits (x y : Int) (hx : x = 0 ∨ x = 1) (hy : y = 0 ∨ y = 1) :
    xorInt x y = (if x = y then 0 else 1) := by
  unfold xorInt
  rcases hx with rfl | rfl <;> rcases hy with rfl | rfl <;> decide

/-- On Boolean inputs `x, y, cin ∈ {0, 1}`, `majInt x y cin` equals the multilinear majority polynomial. -/
theorem majInt_eq_poly_of_bits (x y cin : Int)
    (hx : x = 0 ∨ x = 1) (hy : y = 0 ∨ y = 1) (hcin : cin = 0 ∨ cin = 1) :
    majInt x y cin = x * y + x * cin + y * cin - 2 * x * y * cin := by
  unfold majInt
  rcases hx with rfl | rfl <;> rcases hy with rfl | rfl <;> rcases hcin with rfl | rfl <;> decide

/-! ## 2. Parity-Pruned `AND` + 0-Bit Virtual `XOR` (`Williams–Xi` Lemma 3.2 & Topological Form) -/

/-- **Full 3-Term Parity-Pruned `AND` Cone Nonnegativity** (`boolDefect z` is NOT needed!). -/
theorem and_cone3_nonneg (x y z : Int) :
    0 ≤ boolDefect x + boolDefect y + boolDefect (x + y - 2 * z) := by
  have hx := boolDefect_nonneg x
  have hy := boolDefect_nonneg y
  have hu := boolDefect_nonneg (x + y - 2 * z)
  omega

/-- **1-Row Topological Inductive `AND` + Virtual `XOR` Theorem**:
Given upstream booleanity `(x = 0 ∨ x = 1)` and `(y = 0 ∨ y = 1)`, a **single** positive-cone
row `boolDefect (x + y - 2 * z) = 0` simultaneously enforces `z = x * y`, `z ∈ {0, 1}`, and
that the virtual linear wire `x + y - 2 * z` equals `xorInt x y`! -/
theorem topological_and_one_row_iff (x y z : Int)
    (hx : x = 0 ∨ x = 1) (hy : y = 0 ∨ y = 1) :
    boolDefect (x + y - 2 * z) = 0 ↔
      (z = x * y ∧ (z = 0 ∨ z = 1) ∧ (x + y - 2 * z = xorInt x y)) := by
  rw [boolDefect_eq_zero_iff]
  unfold xorInt
  rcases hx with rfl | rfl <;> rcases hy with rfl | rfl <;> omega

/-- **Williams–Xi Lemma 3.2 (Full 3-Term `AND` + `XOR` Cone Without `boolDefect z`)**:
Over all `(x, y, z) ∈ ℤ³`, `boolDefect x + boolDefect y + boolDefect (x + y - 2 * z) = 0` iff
`x, y ∈ {0, 1}`, `z = x * y`, and `x + y - 2 * z = xorInt x y`. -/
theorem and_cone3_eq_zero_iff (x y z : Int) :
    boolDefect x + boolDefect y + boolDefect (x + y - 2 * z) = 0 ↔
      ((x = 0 ∨ x = 1) ∧ (y = 0 ∨ y = 1) ∧ z = x * y ∧ (x + y - 2 * z) = xorInt x y) := by
  have hnx := boolDefect_nonneg x
  have hny := boolDefect_nonneg y
  have hnu := boolDefect_nonneg (x + y - 2 * z)
  constructor
  · intro h
    have hx0 : boolDefect x = 0 := by omega
    have hy0 : boolDefect y = 0 := by omega
    have hu0 : boolDefect (x + y - 2 * z) = 0 := by omega
    have hx := (boolDefect_eq_zero_iff x).mp hx0
    have hy := (boolDefect_eq_zero_iff y).mp hy0
    have hand := (topological_and_one_row_iff x y z hx hy).mp hu0
    exact ⟨hx, hy, hand.1, hand.2.2⟩
  · rintro ⟨hx, hy, hz, hxor⟩
    have hx0 := (boolDefect_eq_zero_iff x).mpr hx
    have hy0 := (boolDefect_eq_zero_iff y).mpr hy
    have hz_bit : z = 0 ∨ z = 1 := by
      rcases hx with rfl | rfl <;> rcases hy with rfl | rfl <;> omega
    have hu0 := (topological_and_one_row_iff x y z hx hy).mpr ⟨hz, hz_bit, hxor⟩
    omega

/-- Tag 4 checks two integer forms and their product. No sign or
    range assumptions on any of the three evaluations are needed. -/
theorem bilinear_product_cone_nonneg (u v z : Int) :
    0 ≤ boolDefect u + boolDefect v + boolDefect z + boolDefect (u + v - 2*z) := by
  have := and_cone3_nonneg u v z
  have := boolDefect_nonneg z
  omega

theorem bilinear_product_cone_iff (u v z : Int) :
    boolDefect u + boolDefect v + boolDefect z + boolDefect (u + v - 2*z) = 0 ↔
      (u = 0 ∨ u = 1) ∧ (v = 0 ∨ v = 1) ∧ z = u * v := by
  constructor
  · intro h
    have := boolDefect_nonneg z
    have := and_cone3_nonneg u v z
    obtain ⟨hu,hv,hz,_⟩ := (and_cone3_eq_zero_iff u v z).mp (by omega)
    exact ⟨hu,hv,hz⟩
  · rintro ⟨hu,hv,rfl⟩
    rcases hu with rfl | rfl <;> rcases hv with rfl | rfl <;> decide

theorem bilinear_product_cone_left (u v z : Int) (hu : u = 0 ∨ u = 1) :
    boolDefect v + boolDefect z + boolDefect (u + v - 2*z) = 0 ↔
      (v = 0 ∨ v = 1) ∧ z = u * v := by
  simpa only [(boolDefect_eq_zero_iff u).mpr hu, Int.zero_add, hu, true_and]
    using bilinear_product_cone_iff u v z

theorem bilinear_product_cone_right (u v z : Int) (hv : v = 0 ∨ v = 1) :
    boolDefect u + boolDefect z + boolDefect (u + v - 2*z) = 0 ↔
      (u = 0 ∨ u = 1) ∧ z = u * v := by
  simpa only [(boolDefect_eq_zero_iff v).mpr hv, Int.add_zero, hv, true_and]
    using bilinear_product_cone_iff u v z

theorem bilinear_product_cone_bits (u v z : Int)
    (hu : u = 0 ∨ u = 1) (hv : v = 0 ∨ v = 1) :
    boolDefect z + boolDefect (u + v - 2*z) = 0 ↔ z = u * v := by
  simpa only [(boolDefect_eq_zero_iff v).mpr hv, Int.zero_add, hv, true_and]
    using bilinear_product_cone_left u v z hu

/-- Tag 4 omits a literal input's defect. If either input is a
    literal or the output is already a bit, it also omits the output
    defect. This is the order and pruning used by cone_forms. -/
theorem bilinear_product_cone_forms_iff (u v z : Int) (a b c : Bool)
    (ha : a → u = 0 ∨ u = 1) (hb : b → v = 0 ∨ v = 1) (_hc : c → z = 0 ∨ z = 1) :
    (if a then 0 else boolDefect u) + (if b then 0 else boolDefect v) +
        (if a || b || c then 0 else boolDefect z) + boolDefect (u + v - 2*z) = 0 ↔
      (u = 0 ∨ u = 1) ∧ (v = 0 ∨ v = 1) ∧ z = u * v := by
  have drop (x : Int) (p : Bool) (h : p → x = 0 ∨ x = 1) :
      (if p then 0 else boolDefect x) = boolDefect x := by
    split
    · exact ((boolDefect_eq_zero_iff x).mpr (h ‹_›)).symm
    · rfl
  rw [drop u a ha, drop v b hb]
  split
  · rw [Int.add_zero, and_cone3_eq_zero_iff]
    constructor
    · exact fun ⟨hu,hv,hz,_⟩ => ⟨hu,hv,hz⟩
    · rintro ⟨hu,hv,rfl⟩
      exact ⟨hu,hv,rfl,by rcases hu with rfl | rfl <;> rcases hv with rfl | rfl <;> decide⟩
  · exact bilinear_product_cone_iff u v z

/-! ## 3. 1-Row Topological Inductive Full-Adder (`3`-Way `XOR` + `Maj`) -/

/-- **1-Row Topological Inductive Full-Adder Theorem**:
Assuming `x, y, cin ∈ {0, 1}`, a single positive-cone row `boolDefect (x + y + cin - 2 * cout) = 0`
simultaneously enforces `cout = majInt x y cin`, `cout ∈ {0, 1}`, and virtual sum wire
`x + y + cin - 2 * cout = xor3Int x y cin` (dropping `boolDefect cout` completely!). -/
theorem topological_full_adder_one_row_iff (x y cin cout : Int)
    (hx : x = 0 ∨ x = 1) (hy : y = 0 ∨ y = 1) (hcin : cin = 0 ∨ cin = 1) :
    boolDefect (x + y + cin - 2 * cout) = 0 ↔
      (cout = majInt x y cin ∧ (cout = 0 ∨ cout = 1) ∧
       (x + y + cin - 2 * cout = xor3Int x y cin)) := by
  rw [boolDefect_eq_zero_iff]
  unfold majInt xor3Int
  omega

/-- Full 4-term Full-Adder cone over all `(x, y, cin, cout) ∈ ℤ⁴` (dropping `boolDefect cout`). -/
theorem full_adder_cone4_eq_zero_iff (x y cin cout : Int) :
    boolDefect x + boolDefect y + boolDefect cin + boolDefect (x + y + cin - 2 * cout) = 0 ↔
      ((x = 0 ∨ x = 1) ∧ (y = 0 ∨ y = 1) ∧ (cin = 0 ∨ cin = 1) ∧
       cout = majInt x y cin ∧ (cout = 0 ∨ cout = 1) ∧
       (x + y + cin - 2 * cout = xor3Int x y cin)) := by
  have hnx := boolDefect_nonneg x
  have hny := boolDefect_nonneg y
  have hnc := boolDefect_nonneg cin
  have hnu := boolDefect_nonneg (x + y + cin - 2 * cout)
  constructor
  · intro h
    have hx := (boolDefect_eq_zero_iff x).mp (by omega)
    have hy := (boolDefect_eq_zero_iff y).mp (by omega)
    have hc := (boolDefect_eq_zero_iff cin).mp (by omega)
    have hu := (topological_full_adder_one_row_iff x y cin cout hx hy hc).mp (by omega)
    exact ⟨hx, hy, hc, hu.1, hu.2.1, hu.2.2⟩
  · rintro ⟨hx, hy, hc, hcout, hcout_bit, hxor⟩
    have hx0 := (boolDefect_eq_zero_iff x).mpr hx
    have hy0 := (boolDefect_eq_zero_iff y).mpr hy
    have hc0 := (boolDefect_eq_zero_iff cin).mpr hc
    have hu0 := (topological_full_adder_one_row_iff x y cin cout hx hy hc).mpr
      ⟨hcout, hcout_bit, hxor⟩
    omega

/-! ## 4. Multi-Operand Carry Cone (`SHA-256` 5-Operand Add & `Keccak` 5/7-Way `XOR`) -/

theorem multi_operand_carry_cone_nonneg (S c1 c2 : Int) :
    0 ≤ boolDefect c1 + boolDefect c2 + boolDefect (S - 2 * c1 - 4 * c2) := by
  have h1 := boolDefect_nonneg c1
  have h2 := boolDefect_nonneg c2
  have h3 := boolDefect_nonneg (S - 2 * c1 - 4 * c2)
  omega

/-- **Multi-Operand Carry Cone Theorem (`S ∈ [0..7]`)**:
`boolDefect c1 + boolDefect c2 + boolDefect (S - 2*c1 - 4*c2) = 0` holds iff `c1 ∈ {0, 1}`,
`c2 ∈ {0, 1}`, `S - 2*c1 - 4*c2 ∈ {0, 1}`, `S = (S % 2) + 2*c1 + 4*c2`, `c1 = (S / 2) % 2`,
and `c2 = S / 4`. -/
theorem multi_operand_carry_cone_iff (S c1 c2 : Int) (_hS : 0 ≤ S ∧ S ≤ 7) :
    boolDefect c1 + boolDefect c2 + boolDefect (S - 2 * c1 - 4 * c2) = 0 ↔
      ((c1 = 0 ∨ c1 = 1) ∧
       (c2 = 0 ∨ c2 = 1) ∧
       ((S - 2 * c1 - 4 * c2) = 0 ∨ (S - 2 * c1 - 4 * c2) = 1) ∧
       S = (S % 2) + 2 * c1 + 4 * c2 ∧
       c1 = (S / 2) % 2 ∧
       c2 = S / 4) := by
  have rows := sumBoolDefect_eq_zero_iff_bounds [c1, c2, S - 2*c1 - 4*c2]
  simp only [sumBoolDefect, Int.add_zero, ← Int.add_assoc, List.forall_mem_cons,
    List.not_mem_nil, false_implies, implies_true, and_true] at rows
  rw [rows]
  omega

/-- Completeness of the multi-operand carry cone for every sum `S ∈ [0..7]`. -/
theorem multi_operand_carry_cone_complete (S : Int) (hS : 0 ≤ S ∧ S ≤ 7) :
    let c1 := (S / 2) % 2
    let c2 := S / 4
    boolDefect c1 + boolDefect c2 + boolDefect (S - 2 * c1 - 4 * c2) = 0 := by
  dsimp only
  apply (multi_operand_carry_cone_iff S ((S / 2) % 2) (S / 4) hS).mpr
  omega

/-- **2-Row 5-Input Skip-Adder Cone Theorem (Zero `boolDefect h` Row!)**:
When `0 ≤ s ∧ s ≤ 7` (the sum of up to 7 upstream Boolean wires, e.g. `SHA-256` 5-operand add with
carries or `Keccak` 5/7-way `XOR`) and `u := s - 2 * l - 4 * h`, ONLY **two** positive-cone rows
`boolDefect u + boolDefect l = 0` are needed: `4 * h = s - (u + 2 * l) ∈ [-3 .. 7]` automatically
forces `h ∈ {0, 1}`, `h = s / 4`, `l = (s / 2) % 2`, and `u = s % 2` with **zero** `boolDefect h`
row (eliminating `11.5%` of `SHA-256` positive-cone rows for free)! -/
theorem five_input_skip_adder_two_row_iff (s l h : Int) (hs : 0 ≤ s ∧ s ≤ 7) :
    let u := s - 2 * l - 4 * h
    boolDefect u + boolDefect l = 0 ↔
      ((l = 0 ∨ l = 1) ∧
       (h = 0 ∨ h = 1) ∧
       (u = 0 ∨ u = 1) ∧
       s = (s % 2) + 2 * l + 4 * h ∧
       u = s % 2 ∧
       l = (s / 2) % 2 ∧
       h = s / 4) := by
  have rows := sumBoolDefect_eq_zero_iff_bounds [s - 2*l - 4*h, l]
  simp only [sumBoolDefect, Int.add_zero, List.forall_mem_cons,
    List.not_mem_nil, false_implies, implies_true, and_true] at rows
  dsimp only
  rw [rows]
  omega

/-- Completeness of the 2-row 5-input skip-adder for every `s ∈ [0..7]`. -/
theorem five_input_skip_adder_two_row_complete (s : Int) (hs : 0 ≤ s ∧ s ≤ 7) :
    let l := (s / 2) % 2
    let h := s / 4
    let u := s - 2 * l - 4 * h
    boolDefect u + boolDefect l = 0 := by
  dsimp only
  apply (five_input_skip_adder_two_row_iff s ((s / 2) % 2) (s / 4) hs).mpr
  omega

/-- **15-Input Zero-AND Population-Count Compressor Cone Theorem**:
For any integer sum `0 ≤ S ≤ 15` of up to 15 upstream Boolean wires (`S = ∑_{i=0}^{14} x_i`),
three carry wires `c1, c2, c3` plus one virtual LSB wire `u := S - 2*c1 - 4*c2 - 8*c3`
satisfy `boolDefect c1 + boolDefect c2 + boolDefect c3 + boolDefect u = 0` **iff**
`c1, c2, c3, u ∈ {0, 1}` and `(u, c1, c2, c3)` is the exact 4-bit binary decomposition
`S = (S % 2) + 2*c1 + 4*c2 + 8*c3` with **zero** AND gates. -/
theorem fifteen_input_popcount_cone_iff (S c1 c2 c3 : Int) (_hS : 0 ≤ S ∧ S ≤ 15) :
    let u := S - 2 * c1 - 4 * c2 - 8 * c3
    boolDefect c1 + boolDefect c2 + boolDefect c3 + boolDefect u = 0 ↔
      ((c1 = 0 ∨ c1 = 1) ∧
       (c2 = 0 ∨ c2 = 1) ∧
       (c3 = 0 ∨ c3 = 1) ∧
       (u = 0 ∨ u = 1) ∧
       S = (S % 2) + 2 * c1 + 4 * c2 + 8 * c3 ∧
       u = S % 2 ∧
       c1 = (S / 2) % 2 ∧
       c2 = (S / 4) % 2 ∧
       c3 = S / 8) := by
  have rows := sumBoolDefect_eq_zero_iff_bounds [c1, c2, c3, S - 2*c1 - 4*c2 - 8*c3]
  simp only [sumBoolDefect, Int.add_zero, ← Int.add_assoc, List.forall_mem_cons,
    List.not_mem_nil, false_implies, implies_true, and_true] at rows
  dsimp only
  rw [rows]
  omega

/-- **3-Row 15-Input Zero-AND Popcount Compressor (Zero `boolDefect c3` Row!)**:
When `0 ≤ S ≤ 15` and `u := S - 2*c1 - 4*c2 - 8*c3`, ONLY **three** positive-cone rows
`boolDefect c1 + boolDefect c2 + boolDefect u = 0` are needed: `8*c3 = S - (u + 2*c1 + 4*c2) ∈ [-7..15]`
forces `c3 ∈ {0, 1}` automatically with zero `boolDefect c3` row. -/
theorem fifteen_input_popcount_three_row_iff (S c1 c2 c3 : Int) (hS : 0 ≤ S ∧ S ≤ 15) :
    let u := S - 2 * c1 - 4 * c2 - 8 * c3
    boolDefect c1 + boolDefect c2 + boolDefect u = 0 ↔
      ((c1 = 0 ∨ c1 = 1) ∧
       (c2 = 0 ∨ c2 = 1) ∧
       (c3 = 0 ∨ c3 = 1) ∧
       (u = 0 ∨ u = 1) ∧
       S = (S % 2) + 2 * c1 + 4 * c2 + 8 * c3 ∧
       u = S % 2 ∧
       c1 = (S / 2) % 2 ∧
       c2 = (S / 4) % 2 ∧
       c3 = S / 8) := by
  have rows := sumBoolDefect_eq_zero_iff_bounds [c1, c2, S - 2*c1 - 4*c2 - 8*c3]
  simp only [sumBoolDefect, Int.add_zero, ← Int.add_assoc, List.forall_mem_cons,
    List.not_mem_nil, false_implies, implies_true, and_true] at rows
  dsimp only
  rw [rows]
  omega

/-- Completeness of the 15-input zero-AND popcount compressor for every `S ∈ [0..15]`. -/
theorem fifteen_input_popcount_cone_complete (S : Int) (hS : 0 ≤ S ∧ S ≤ 15) :
    let c1 := (S / 2) % 2
    let c2 := (S / 4) % 2
    let c3 := S / 8
    let u := S - 2 * c1 - 4 * c2 - 8 * c3
    boolDefect c1 + boolDefect c2 + boolDefect c3 + boolDefect u = 0 := by
  dsimp only
  apply (fifteen_input_popcount_cone_iff S ((S / 2) % 2) ((S / 4) % 2) (S / 8) hS).mpr
  omega

/-- **31-Input Zero-AND Population-Count Compressor Cone Theorem**:
For any integer sum `0 ≤ S ≤ 31` of up to 31 upstream Boolean wires (`S = ∑_{i=0}^{30} x_i`),
four carry wires `c1, c2, c3, c4` plus one virtual LSB wire
`u := S - 2*c1 - 4*c2 - 8*c3 - 16*c4` satisfy
`boolDefect c1 + boolDefect c2 + boolDefect c3 + boolDefect c4 + boolDefect u = 0` **iff**
`c1, c2, c3, c4, u ∈ {0, 1}` and `(u, c1, c2, c3, c4)` is the exact 5-bit binary decomposition
`S = (S % 2) + 2*c1 + 4*c2 + 8*c3 + 16*c4` with **zero** AND product gates. -/
theorem thirtyone_input_popcount_cone_iff (S c1 c2 c3 c4 : Int) (_hS : 0 ≤ S ∧ S ≤ 31) :
    let u := S - 2 * c1 - 4 * c2 - 8 * c3 - 16 * c4
    boolDefect c1 + boolDefect c2 + boolDefect c3 + boolDefect c4 + boolDefect u = 0 ↔
      ((c1 = 0 ∨ c1 = 1) ∧
       (c2 = 0 ∨ c2 = 1) ∧
       (c3 = 0 ∨ c3 = 1) ∧
       (c4 = 0 ∨ c4 = 1) ∧
       (u = 0 ∨ u = 1) ∧
       S = (S % 2) + 2 * c1 + 4 * c2 + 8 * c3 + 16 * c4 ∧
       u = S % 2 ∧
       c1 = (S / 2) % 2 ∧
       c2 = (S / 4) % 2 ∧
       c3 = (S / 8) % 2 ∧
       c4 = S / 16) := by
  have rows := sumBoolDefect_eq_zero_iff_bounds [c1, c2, c3, c4, S - 2*c1 - 4*c2 - 8*c3 - 16*c4]
  simp only [sumBoolDefect, Int.add_zero, ← Int.add_assoc, List.forall_mem_cons,
    List.not_mem_nil, false_implies, implies_true, and_true] at rows
  dsimp only
  rw [rows]
  omega

/-- **4-Row 31-Input Zero-AND Popcount Compressor (Zero `boolDefect c4` Row!)**:
When `0 ≤ S ≤ 31` and `u := S - 2*c1 - 4*c2 - 8*c3 - 16*c4`, ONLY **four** positive-cone rows
`boolDefect c1 + boolDefect c2 + boolDefect c3 + boolDefect u = 0` are needed:
`16*c4 = S - (u + 2*c1 + 4*c2 + 8*c3) ∈ [-15..31]` forces `c4 ∈ {0, 1}` automatically with zero
`boolDefect c4` row and zero AND product gates. -/
theorem thirtyone_input_popcount_four_row_iff (S c1 c2 c3 c4 : Int) (hS : 0 ≤ S ∧ S ≤ 31) :
    let u := S - 2 * c1 - 4 * c2 - 8 * c3 - 16 * c4
    boolDefect c1 + boolDefect c2 + boolDefect c3 + boolDefect u = 0 ↔
      ((c1 = 0 ∨ c1 = 1) ∧
       (c2 = 0 ∨ c2 = 1) ∧
       (c3 = 0 ∨ c3 = 1) ∧
       (c4 = 0 ∨ c4 = 1) ∧
       (u = 0 ∨ u = 1) ∧
       S = (S % 2) + 2 * c1 + 4 * c2 + 8 * c3 + 16 * c4 ∧
       u = S % 2 ∧
       c1 = (S / 2) % 2 ∧
       c2 = (S / 4) % 2 ∧
       c3 = (S / 8) % 2 ∧
       c4 = S / 16) := by
  have rows := sumBoolDefect_eq_zero_iff_bounds [c1, c2, c3, S - 2*c1 - 4*c2 - 8*c3 - 16*c4]
  simp only [sumBoolDefect, Int.add_zero, ← Int.add_assoc, List.forall_mem_cons,
    List.not_mem_nil, false_implies, implies_true, and_true] at rows
  dsimp only
  rw [rows]
  omega

/-- Completeness of the 31-input zero-AND popcount compressor for every `S ∈ [0..31]`. -/
theorem thirtyone_input_popcount_cone_complete (S : Int) (hS : 0 ≤ S ∧ S ≤ 31) :
    let c1 := (S / 2) % 2
    let c2 := (S / 4) % 2
    let c3 := (S / 8) % 2
    let c4 := S / 16
    let u := S - 2 * c1 - 4 * c2 - 8 * c3 - 16 * c4
    boolDefect c1 + boolDefect c2 + boolDefect c3 + boolDefect c4 + boolDefect u = 0 := by
  dsimp only
  apply (thirtyone_input_popcount_cone_iff S ((S / 2) % 2) ((S / 4) % 2) ((S / 8) % 2) (S / 16) hS).mpr
  omega

/-- Completeness of the 4-row 31-input zero-AND popcount compressor for every `S ∈ [0..31]`. -/
theorem thirtyone_input_popcount_four_row_complete (S : Int) (hS : 0 ≤ S ∧ S ≤ 31) :
    let c1 := (S / 2) % 2
    let c2 := (S / 4) % 2
    let c3 := (S / 8) % 2
    let c4 := S / 16
    let u := S - 2 * c1 - 4 * c2 - 8 * c3 - 16 * c4
    boolDefect c1 + boolDefect c2 + boolDefect c3 + boolDefect u = 0 := by
  dsimp only
  apply (thirtyone_input_popcount_four_row_iff S ((S / 2) % 2) ((S / 4) % 2) ((S / 8) % 2) (S / 16) hS).mpr
  omega

/-- Four certified physical bits are uniquely fixed by one integer linear row.
The upstream sum S may include repeated bit forms. No product rows occur. -/
theorem popcount15_zero_and_iff (S c0 c1 c2 c3 : Int) (hs : 0 ≤ S ∧ S ≤ 15) :
    ((0 ≤ c0 ∧ c0 ≤ 1) ∧ (0 ≤ c1 ∧ c1 ≤ 1) ∧
     (0 ≤ c2 ∧ c2 ≤ 1) ∧ (0 ≤ c3 ∧ c3 ≤ 1) ∧
     S - c0 - 2*c1 - 4*c2 - 8*c3 = 0) ↔
    (c0 = S % 2 ∧ c1 = (S / 2) % 2 ∧ c2 = (S / 4) % 2 ∧ c3 = S / 8) := by
  omega

/-- The same single-row characterization at five physical bits. -/
theorem popcount31_zero_and_iff (S c0 c1 c2 c3 c4 : Int) (hs : 0 ≤ S ∧ S ≤ 31) :
    ((0 ≤ c0 ∧ c0 ≤ 1) ∧ (0 ≤ c1 ∧ c1 ≤ 1) ∧
     (0 ≤ c2 ∧ c2 ≤ 1) ∧ (0 ≤ c3 ∧ c3 ≤ 1) ∧ (0 ≤ c4 ∧ c4 ≤ 1) ∧
     S - c0 - 2*c1 - 4*c2 - 8*c3 - 16*c4 = 0) ↔
    (c0 = S % 2 ∧ c1 = (S / 2) % 2 ∧ c2 = (S / 4) % 2 ∧
     c3 = (S / 8) % 2 ∧ c4 = S / 16) := by
  omega

/-! ## 5. 2D `√N_lut` Positive-Cone Lookup (`Williams–Xi` Lemma 3.3) -/

/-- Exact squared Euclidean norm `∑ x_i^2` over `ℤ`. -/
def sqNorm : List Int → Int
  | [] => 0
  | x :: xs => x * x + sqNorm xs

/-- Inner product of two integer lists (truncating at the shorter list, i.e. 0-padded). -/
def listDot : List Int → List Int → Int
  | [], _ => 0
  | _, [] => 0
  | x :: xs, y :: ys => x * y + listDot xs ys

/-- Exact one-hot predicate over `List Int`: exactly one entry equals `1` and all others equal `0`. -/
def IsOneHot : List Int → Prop
  | [] => False
  | x :: xs => (x = 1 ∧ ∀ y ∈ xs, y = 0) ∨ (x = 0 ∧ IsOneHot xs)

/-- Canonical length-`n` one-hot vector with `1` at index `idx`. -/
def oneHotVec (n idx : Nat) : List Int :=
  (List.range n).map (fun j => if j = idx then 1 else 0)

/-- `Williams–Xi` one-hot positive-cone penalty `Ψ(w) = ∑ b(w_j) + 2 (∑ w_j - 1)^2`. -/
def psi (w : List Int) : Int :=
  sumBoolDefect w + 2 * (w.sum - 1) * (w.sum - 1)

theorem sqNorm_nonneg : ∀ w : List Int, 0 ≤ sqNorm w
  | [] => Int.le_refl 0
  | x :: xs => Int.add_nonneg (mul_self_nonneg x) (sqNorm_nonneg xs)

theorem sumBoolDefect_eq_sqNorm_sub_sum : ∀ w : List Int,
    sumBoolDefect w = sqNorm w - w.sum
  | [] => rfl
  | x :: xs => by
    rw [sumBoolDefect, sqNorm, List.sum_cons, sumBoolDefect_eq_sqNorm_sub_sum xs]
    unfold boolDefect
    rw [Int.mul_sub, Int.mul_one]
    omega

private theorem sum_nonneg_of_bits : ∀ xs : List Int,
    (∀ y ∈ xs, y = 0 ∨ y = 1) → 0 ≤ xs.sum
  | [], _ => Int.le_refl 0
  | x :: xs, h => by
    rw [List.sum_cons]
    have hx := h x (List.Mem.head xs)
    have hxs := sum_nonneg_of_bits xs (fun y hy => h y (List.Mem.tail x hy))
    rcases hx with rfl | rfl <;> omega

private theorem sum_eq_zero_iff_all_zero_of_bits : ∀ xs : List Int,
    (∀ y ∈ xs, y = 0 ∨ y = 1) → (xs.sum = 0 ↔ ∀ y ∈ xs, y = 0)
  | [], _ => by simp
  | x :: xs, h => by
    rw [List.sum_cons]
    have hx := h x (List.Mem.head xs)
    have htail : ∀ y ∈ xs, y = 0 ∨ y = 1 := fun y hy => h y (List.Mem.tail x hy)
    have hnn := sum_nonneg_of_bits xs htail
    constructor
    · intro hsum y hy
      have hx0 : x = 0 := by rcases hx with rfl | rfl <;> omega
      have hxs0 : xs.sum = 0 := by omega
      rcases List.mem_cons.mp hy with rfl | hmem
      · exact hx0
      · exact (sum_eq_zero_iff_all_zero_of_bits xs htail).mp hxs0 y hmem
    · intro hall
      have hx0 : x = 0 := hall x (List.Mem.head xs)
      have hxs0 : xs.sum = 0 :=
        (sum_eq_zero_iff_all_zero_of_bits xs htail).mpr (fun y hy => hall y (List.Mem.tail x hy))
      omega

theorem bits_and_sum_one_iff_isOneHot : ∀ w : List Int,
    ((∀ x ∈ w, x = 0 ∨ x = 1) ∧ w.sum = 1) ↔ IsOneHot w
  | [] => by simp [IsOneHot]
  | x :: xs => by
    rw [List.sum_cons]
    simp only [IsOneHot, List.mem_cons]
    constructor
    · rintro ⟨hbits, hsum⟩
      have hx := hbits x (Or.inl rfl)
      have htail : ∀ y ∈ xs, y = 0 ∨ y = 1 := fun y hy => hbits y (Or.inr hy)
      rcases hx with rfl | rfl
      · right
        exact ⟨rfl, (bits_and_sum_one_iff_isOneHot xs).mp ⟨htail, by omega⟩⟩
      · left
        exact ⟨rfl, (sum_eq_zero_iff_all_zero_of_bits xs htail).mp (by omega)⟩
    · intro hoh
      rcases hoh with ⟨rfl, hall0⟩ | ⟨rfl, htail_oh⟩
      · have htail_bits : ∀ y ∈ xs, y = 0 ∨ y = 1 := fun y hy => Or.inl (hall0 y hy)
        have hxs0 : xs.sum = 0 := (sum_eq_zero_iff_all_zero_of_bits xs htail_bits).mpr hall0
        refine ⟨?_, by omega⟩
        intro y hy
        rcases hy with rfl | hmem
        · exact Or.inr rfl
        · exact Or.inl (hall0 y hmem)
      · obtain ⟨htail_bits, htail_sum⟩ := (bits_and_sum_one_iff_isOneHot xs).mpr htail_oh
        refine ⟨?_, by omega⟩
        intro y hy
        rcases hy with rfl | hmem
        · exact Or.inl rfl
        · exact htail_bits y hmem

/-- `0 ≤ psi w` for every `w : List Int`. -/
theorem psi_nonneg (w : List Int) : 0 ≤ psi w := by
  unfold psi
  have h1 := sumBoolDefect_nonneg w
  have h2 := mul_self_nonneg (w.sum - 1)
  have h3 : 2 * (w.sum - 1) * (w.sum - 1) = 2 * ((w.sum - 1) * (w.sum - 1)) :=
    Int.mul_assoc 2 _ _
  omega

/-- `(psi w) % 2 = 0` for every `w : List Int`. -/
theorem psi_even (w : List Int) : psi w % 2 = 0 := by
  unfold psi
  have h1 := sumBoolDefect_even w
  have h2 : (2 * (w.sum - 1) * (w.sum - 1)) % 2 = 0 := by
    rw [Int.mul_assoc]
    omega
  rw [Int.add_emod, h1, h2]
  decide

/-- Because `psi w ≥ 0` and `psi w % 2 = 0`, any nonzero `psi w` is at least `2`. -/
theorem psi_eq_zero_or_ge_two (w : List Int) : psi w = 0 ∨ 2 ≤ psi w := by
  have h1 := psi_nonneg w
  have h2 := psi_even w
  omega

/-- `psi w = 0 ↔ IsOneHot w` over all `w : List Int`. -/
theorem psi_eq_zero_iff_isOneHot (w : List Int) : psi w = 0 ↔ IsOneHot w := by
  unfold psi
  have h1 := sumBoolDefect_nonneg w
  have h2 := mul_self_nonneg (w.sum - 1)
  have hassoc : 2 * (w.sum - 1) * (w.sum - 1) = 2 * ((w.sum - 1) * (w.sum - 1)) :=
    Int.mul_assoc 2 _ _
  rw [← bits_and_sum_one_iff_isOneHot, ← sumBoolDefect_eq_zero_iff]
  constructor
  · intro h
    have hsbd : sumBoolDefect w = 0 := by omega
    have hsq : (w.sum - 1) * (w.sum - 1) = 0 := by omega
    have hsum1 : w.sum - 1 = 0 := (mul_self_eq_zero_iff _).mp hsq
    exact ⟨hsbd, by omega⟩
  · rintro ⟨hsbd, hsum⟩
    have hsub : w.sum - 1 = 0 := by omega
    rw [hsbd, hsub]
    decide

/-- **Key Integer Norm-to-Defect Bound**: `sqNorm w ≤ psi w + 1` for **every** `w : List Int`!
Proof uses the exact integer factorization `psi w + 1 - sqNorm w = (w.sum - 1) * (2 * w.sum - 3) ≥ 0`
(since no integer lies strictly between `1` and `2`). -/
theorem sqNorm_le_psi_add_one (w : List Int) : sqNorm w ≤ psi w + 1 := by
  unfold psi
  rw [sumBoolDefect_eq_sqNorm_sub_sum]
  have hid : (sqNorm w - w.sum + 2 * (w.sum - 1) * (w.sum - 1) + 1) - sqNorm w =
      (w.sum - 1) * (2 * w.sum - 3) := by
    have h1 : 2 * (w.sum - 1) * (w.sum - 1) = 2 * (w.sum * w.sum) - 4 * w.sum + 2 := by
      rw [Int.mul_assoc, Int.sub_mul, Int.mul_sub, Int.mul_sub]
      simp only [Int.one_mul, Int.mul_one, Int.mul_sub]
      omega
    have h2 : (w.sum - 1) * (2 * w.sum - 3) = 2 * (w.sum * w.sum) - 5 * w.sum + 3 := by
      rw [Int.sub_mul, Int.mul_sub, Int.mul_sub]
      have : w.sum * (2 * w.sum) = 2 * (w.sum * w.sum) := by
        rw [← Int.mul_assoc, Int.mul_comm w.sum 2, Int.mul_assoc]
      omega
    omega
  have hnn : 0 ≤ (w.sum - 1) * (2 * w.sum - 3) := by
    by_cases hs : 2 ≤ w.sum
    · exact Int.mul_nonneg (by omega) (by omega)
    · have hp : 0 ≤ (1 - w.sum) * (3 - 2 * w.sum) := Int.mul_nonneg (by omega) (by omega)
      have heq : (1 - w.sum) * (3 - 2 * w.sum) = (w.sum - 1) * (2 * w.sum - 3) := by
        rw [Int.sub_mul, Int.mul_sub, Int.mul_sub, Int.sub_mul, Int.mul_sub, Int.mul_sub]
        omega
      omega
  omega

/-- **Exact Integer Cauchy–Schwarz Inequality** over `List Int`:
`(listDot u v)^2 ≤ sqNorm u * sqNorm v`. -/
theorem int_cauchy_schwarz : ∀ (u v : List Int),
    listDot u v * listDot u v ≤ sqNorm u * sqNorm v
  | [], _ => by simp [listDot, sqNorm]
  | _ :: _, [] => by simp [listDot, sqNorm]
  | x :: xs, y :: ys => by
    simp only [listDot, sqNorm]
    have ih := int_cauchy_schwarz xs ys
    have hnx : 0 ≤ sqNorm xs := sqNorm_nonneg xs
    have hny : 0 ≤ sqNorm ys := sqNorm_nonneg ys
    have hcross : 0 ≤ (x * x) * sqNorm ys + (y * y) * sqNorm xs - 2 * (x * y) * listDot xs ys := by
      by_cases hny0 : sqNorm ys = 0
      · have hdx2 : listDot xs ys * listDot xs ys ≤ 0 := by
          calc listDot xs ys * listDot xs ys ≤ sqNorm xs * sqNorm ys := ih
            _ = 0 := by rw [hny0, Int.mul_zero]
        have hdx0 : listDot xs ys = 0 :=
          (mul_self_eq_zero_iff (listDot xs ys)).mp (by have := mul_self_nonneg (listDot xs ys); omega)
        rw [hny0, hdx0]
        have : 0 ≤ (y * y) * sqNorm xs := Int.mul_nonneg (mul_self_nonneg y) hnx
        omega
      · have hny_pos : 0 < sqNorm ys := by omega
        have hsq1 : 0 ≤ (x * sqNorm ys - y * listDot xs ys) * (x * sqNorm ys - y * listDot xs ys) :=
          mul_self_nonneg _
        have hsq2 : 0 ≤ (y * y) * (sqNorm xs * sqNorm ys - listDot xs ys * listDot xs ys) :=
          Int.mul_nonneg (mul_self_nonneg y) (by omega)
        have hprod : sqNorm ys * ((x * x) * sqNorm ys + (y * y) * sqNorm xs - 2 * (x * y) * listDot xs ys) =
            (x * sqNorm ys - y * listDot xs ys) * (x * sqNorm ys - y * listDot xs ys) +
            (y * y) * (sqNorm xs * sqNorm ys - listDot xs ys * listDot xs ys) := by
          let dx := listDot xs ys
          let nx := sqNorm xs
          let ny := sqNorm ys
          change ny * ((x * x) * ny + (y * y) * nx - 2 * (x * y) * dx) =
            (x * ny - y * dx) * (x * ny - y * dx) + (y * y) * (nx * ny - dx * dx)
          have e1 : (x * ny - y * dx) * (x * ny - y * dx) =
              (x * ny) * (x * ny) - (x * ny) * (y * dx) - (y * dx) * (x * ny) + (y * dx) * (y * dx) := by
            rw [Int.sub_mul, Int.mul_sub, Int.mul_sub]; omega
          have e2 : (x * ny) * (x * ny) = ny * ((x * x) * ny) := by ac_rfl
          have e3 : (x * ny) * (y * dx) = ny * ((x * y) * dx) := by ac_rfl
          have e4 : (y * dx) * (x * ny) = ny * ((x * y) * dx) := by ac_rfl
          have e5 : (y * dx) * (y * dx) = (y * y) * (dx * dx) := by ac_rfl
          have e6 : (y * y) * (nx * ny - dx * dx) = ny * ((y * y) * nx) - (y * y) * (dx * dx) := by
            rw [Int.mul_sub]
            have : (y * y) * (nx * ny) = ny * ((y * y) * nx) := by ac_rfl
            rw [this]
          rw [e1, e2, e3, e4, e5, e6, Int.mul_sub, Int.mul_add]
          have : ny * (2 * (x * y) * dx) = ny * ((x * y) * dx) + ny * ((x * y) * dx) := by
            have htwo : 2 * (x * y) * dx = (x * y) * dx + (x * y) * dx := by
              rw [Int.two_mul, Int.add_mul]
            rw [htwo, Int.mul_add]
          omega
        by_cases hneg : (x * x) * sqNorm ys + (y * y) * sqNorm xs - 2 * (x * y) * listDot xs ys < 0
        · have : sqNorm ys * ((x * x) * sqNorm ys + (y * y) * sqNorm xs - 2 * (x * y) * listDot xs ys) <
              sqNorm ys * 0 := Int.mul_lt_mul_of_pos_left hneg hny_pos
          omega
        · omega
    have hexp1 : (x * x + sqNorm xs) * (y * y + sqNorm ys) =
        (x * x) * (y * y) + (x * x) * sqNorm ys + sqNorm xs * (y * y) + sqNorm xs * sqNorm ys := by
      rw [Int.add_mul, Int.mul_add, Int.mul_add]; omega
    have hexp2 : (x * y + listDot xs ys) * (x * y + listDot xs ys) =
        (x * y) * (x * y) + 2 * (x * y) * listDot xs ys + listDot xs ys * listDot xs ys := by
      rw [Int.add_mul, Int.mul_add, Int.mul_add, Int.mul_comm (listDot xs ys) (x * y)]
      have : 2 * (x * y) * listDot xs ys = (x * y) * listDot xs ys + (x * y) * listDot xs ys := by
        rw [Int.two_mul, Int.add_mul]
      omega
    have hxy : (x * y) * (x * y) = (x * x) * (y * y) := by ac_rfl
    have hnxy : sqNorm xs * (y * y) = (y * y) * sqNorm xs := Int.mul_comm _ _
    omega

/-- Finite sum over `Fin n`. -/
def finSum : {n : Nat} → (Fin n → Int) → Int
  | 0, _ => 0
  | n + 1, f =>
    finSum (fun i : Fin n => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩) + f ⟨n, Nat.lt_succ_self n⟩

/-- Row index `(a, o) ↦ 2 * a + o` in the `2H`-entry row-and-output vector `r`. -/
def rowIdx (a : Nat) (o : Bool) : Nat :=
  2 * a + (if o then 1 else 0)

/-- Bilinear lookup mismatch `r^T J_X c = ∑_{a, b < H} ∑_{o : Bool} 1[o ≠ X_{a,b}] r_{(a,o)} c_b`. -/
def bilinearMismatch (H : Nat) (table : Fin H → Fin H → Bool) (r c : List Int) : Int :=
  finSum fun a : Fin H =>
    finSum fun b : Fin H =>
      (if false != table a b then r.getD (rowIdx a.val false) 0 * c.getD b.val 0 else 0) +
      (if true != table a b then r.getD (rowIdx a.val true) 0 * c.getD b.val 0 else 0)

/-- `Williams–Xi` Lemma 3.3 positive-cone 2D lookup form `Λ(r, c) = (2H + 1)(Ψ(r) + Ψ(c)) + 2 r^T J_X c`. -/
def lambdaLookup (H : Nat) (table : Fin H → Fin H → Bool) (r c : List Int) : Int :=
  (2 * (H : Int) + 1) * (psi r + psi c) + 2 * bilinearMismatch H table r c

/-- Valid 2D table read: `r` and `c` are one-hot vectors over `ℤ`, and any active pair `(a, o)` in `r`
and `b` in `c` satisfies `o = table a b`. -/
def ValidTableRead (H : Nat) (table : Fin H → Fin H → Bool) (r c : List Int) : Prop :=
  IsOneHot r ∧ IsOneHot c ∧
  ∀ (a b : Fin H) (o : Bool),
    r.getD (rowIdx a.val o) 0 = 1 → c.getD b.val 0 = 1 → o = table a b

theorem finSum_nonneg : ∀ {n : Nat} (_f : Fin n → Int),
    (∀ i : Fin n, 0 ≤ _f i) → 0 ≤ finSum _f
  | 0, _, _ => Int.le_refl 0
  | n + 1, _, h =>
    Int.add_nonneg
      (finSum_nonneg _ (fun i => h ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩))
      (h ⟨n, Nat.lt_succ_self n⟩)

private theorem finSum_le : ∀ {n : Nat} (_f _g : Fin n → Int),
    (∀ i : Fin n, _f i ≤ _g i) → finSum _f ≤ finSum _g
  | 0, _, _, _ => Int.le_refl 0
  | n + 1, _, _, h =>
    Int.add_le_add
      (finSum_le _ _ (fun i => h ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩))
      (h ⟨n, Nat.lt_succ_self n⟩)

private theorem finSum_add : ∀ {n : Nat} (f g : Fin n → Int),
    finSum (fun i => f i + g i) = finSum f + finSum g
  | 0, _, _ => rfl
  | n + 1, f, g => by
    simp only [finSum]
    rw [finSum_add]
    omega

private theorem finSum_neg : ∀ {n : Nat} (f : Fin n → Int),
    finSum (fun i => -f i) = -finSum f
  | 0, _ => rfl
  | n + 1, f => by
    simp only [finSum]
    rw [finSum_neg]
    omega

private theorem finSum_mul_left : ∀ {n : Nat} (k : Int) (f : Fin n → Int),
    finSum (fun i => k * f i) = k * finSum f
  | 0, _, _ => by simp [finSum]
  | n + 1, k, f => by
    simp only [finSum]
    rw [finSum_mul_left, Int.mul_add]

private theorem finSum_const : ∀ (n : Nat) (c : Int),
    finSum (fun _ : Fin n => c) = (n : Int) * c
  | 0, _ => by simp [finSum]
  | n + 1, c => by
    simp only [finSum, finSum_const n c, Int.natCast_add, Int.add_mul]
    omega

theorem finSum_eq_zero_iff_of_nonneg : ∀ {n : Nat} (f : Fin n → Int),
    (∀ i : Fin n, 0 ≤ f i) → (finSum f = 0 ↔ ∀ i : Fin n, f i = 0)
  | 0, _, _ => by
    simp only [finSum, true_iff]
    intro i; exact Fin.elim0 i
  | n + 1, f, h => by
    simp only [finSum]
    have hinit : 0 ≤ finSum (fun i : Fin n => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩) :=
      finSum_nonneg _ (fun i => h ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)
    have hlast : 0 ≤ f ⟨n, Nat.lt_succ_self n⟩ := h ⟨n, Nat.lt_succ_self n⟩
    constructor
    · intro hz ⟨k, hk⟩
      by_cases hkn : k = n
      · subst hkn; omega
      · have hk' : k < n := by omega
        have hrec := (finSum_eq_zero_iff_of_nonneg
          (fun i : Fin n => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)
          (fun i => h ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)).mp (by omega)
        exact hrec ⟨k, hk'⟩
    · intro hall
      have hrec := (finSum_eq_zero_iff_of_nonneg
        (fun i : Fin n => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)
        (fun i => h ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)).mpr
        (fun i => hall ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)
      have hl := hall ⟨n, Nat.lt_succ_self n⟩
      omega

/-- Flat list of all `H^2` mismatch pairs `(r_{(a, ¬X_{a,b})}, c_b)` so `bilinearMismatch` is
literally `listDot (mismatchRowList H table r) (mismatchColList H c)`. -/
private def finToList : {n : Nat} → (Fin n → Int) → List Int
  | 0, _ => []
  | n + 1, f => finToList (fun i : Fin n => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩) ++ [f ⟨n, Nat.lt_succ_self n⟩]

private theorem listDot_append : ∀ (u1 u2 v1 v2 : List Int),
    u1.length = v1.length →
    listDot (u1 ++ u2) (v1 ++ v2) = listDot u1 v1 + listDot u2 v2
  | [], u2, [], v2, _ => by simp [listDot]
  | [], _, _ :: _, _, h => by simp at h
  | _ :: _, _, [], _, h => by simp at h
  | x :: xs, u2, y :: ys, v2, h => by
    simp only [List.cons_append, listDot]
    rw [listDot_append xs u2 ys v2 (by simp at h; exact h)]
    omega

private theorem sqNorm_append : ∀ (u1 u2 : List Int),
    sqNorm (u1 ++ u2) = sqNorm u1 + sqNorm u2
  | [], u2 => by simp [sqNorm]
  | x :: xs, u2 => by
    simp only [List.cons_append, sqNorm, sqNorm_append xs u2]
    omega

private theorem finToList_length : ∀ {n : Nat} (f : Fin n → Int),
    (finToList f).length = n
  | 0, _ => rfl
  | n + 1, f => by simp [finToList, finToList_length]

private theorem listDot_finToList : ∀ {n : Nat} (f g : Fin n → Int),
    listDot (finToList f) (finToList g) = finSum (fun i => f i * g i)
  | 0, _, _ => rfl
  | n + 1, f, g => by
    simp only [finToList, finSum]
    rw [listDot_append _ _ _ _ (by rw [finToList_length, finToList_length])]
    rw [listDot_finToList]
    simp [listDot]

private theorem sqNorm_finToList : ∀ {n : Nat} (f : Fin n → Int),
    sqNorm (finToList f) = finSum (fun i => f i * f i)
  | 0, _ => rfl
  | n + 1, f => by
    simp only [finToList, finSum]
    rw [sqNorm_append, sqNorm_finToList]
    simp [sqNorm]

private def natSum : Nat → (Nat → Int) → Int
  | 0, _ => 0
  | n + 1, g => natSum n g + g n

private theorem finSum_eq_natSum : ∀ (n : Nat) (g : Nat → Int),
    finSum (fun i : Fin n => g i.val) = natSum n g
  | 0, _ => rfl
  | n + 1, g => by simp [finSum, natSum, finSum_eq_natSum n g]

private theorem natSum_getD_sq_le_sqNorm : ∀ (m : Nat) (w : List Int),
    natSum m (fun i => w.getD i 0 * w.getD i 0) ≤ sqNorm w
  | 0, w => by simp only [natSum]; exact sqNorm_nonneg w
  | m + 1, [] => by
    have h0 := natSum_getD_sq_le_sqNorm m []
    simp only [natSum, List.getD, List.getElem?_nil, Option.getD_none, Int.mul_zero, Int.add_zero]
    exact h0
  | m + 1, x :: xs => by
    have hshift : ∀ (k : Nat),
        natSum (k + 1) (fun i => (x :: xs).getD i 0 * (x :: xs).getD i 0) =
        x * x + natSum k (fun i => xs.getD i 0 * xs.getD i 0) := by
      intro k
      induction k with
      | zero => simp [natSum, List.getD]
      | succ k ih =>
        change natSum (k + 1) (fun i => (x :: xs).getD i 0 * (x :: xs).getD i 0) +
            (x :: xs).getD (k + 1) 0 * (x :: xs).getD (k + 1) 0 =
            x * x + (natSum k (fun i => xs.getD i 0 * xs.getD i 0) + xs.getD k 0 * xs.getD k 0)
        rw [ih]
        have hget : (x :: xs).getD (k + 1) 0 = xs.getD k 0 := by simp [List.getD]
        rw [hget]
        omega
    rw [hshift m, sqNorm]
    exact Int.add_le_add_left (natSum_getD_sq_le_sqNorm m xs) (x * x)

private theorem finSum_getD_sq_le_sqNorm (m : Nat) (w : List Int) :
    finSum (fun i : Fin m => w.getD i.val 0 * w.getD i.val 0) ≤ sqNorm w := by
  rw [finSum_eq_natSum m (fun i => w.getD i 0 * w.getD i 0)]
  exact natSum_getD_sq_le_sqNorm m w

private theorem finSum_pair_getD_sq_le_sqNorm (H : Nat) (r : List Int) :
    finSum (fun a : Fin H =>
      r.getD (rowIdx a.val false) 0 * r.getD (rowIdx a.val false) 0 +
      r.getD (rowIdx a.val true) 0 * r.getD (rowIdx a.val true) 0) ≤ sqNorm r := by
  rw [finSum_eq_natSum H (fun a =>
    r.getD (rowIdx a false) 0 * r.getD (rowIdx a false) 0 +
    r.getD (rowIdx a true) 0 * r.getD (rowIdx a true) 0)]
  have heq : ∀ k : Nat,
      natSum k (fun a =>
        r.getD (rowIdx a false) 0 * r.getD (rowIdx a false) 0 +
        r.getD (rowIdx a true) 0 * r.getD (rowIdx a true) 0) =
      natSum (2 * k) (fun i => r.getD i 0 * r.getD i 0) := by
    intro k
    induction k with
    | zero => rfl
    | succ k ih =>
      have h2k : 2 * (k + 1) = (2 * k + 1) + 1 := by omega
      rw [h2k]
      simp only [natSum, ih]
      have hr0 : rowIdx k false = 2 * k := rfl
      have hr1 : rowIdx k true = 2 * k + 1 := rfl
      rw [hr0, hr1]
      omega
  rw [heq H]
  exact natSum_getD_sq_le_sqNorm (2 * H) r

private theorem bilinearMismatch_term_eq (H : Nat) (table : Fin H → Fin H → Bool)
    (r c : List Int) (a b : Fin H) :
    (if false != table a b then r.getD (rowIdx a.val false) 0 * c.getD b.val 0 else 0) +
    (if true != table a b then r.getD (rowIdx a.val true) 0 * c.getD b.val 0 else 0) =
    r.getD (rowIdx a.val (!table a b)) 0 * c.getD b.val 0 := by
  cases table a b <;> simp

private def finRowsToList (H : Nat) : {k : Nat} → (Fin k → Fin H → Int) → List Int
  | 0, _ => []
  | k + 1, F =>
    finRowsToList H (fun a : Fin k => F ⟨a.val, Nat.lt_succ_of_lt a.isLt⟩) ++
    finToList (F ⟨k, Nat.lt_succ_self k⟩)

private theorem finRowsToList_length (H : Nat) : ∀ {k : Nat} (F : Fin k → Fin H → Int),
    (finRowsToList H F).length = k * H
  | 0, _ => by simp [finRowsToList]
  | k + 1, F => by
    simp only [finRowsToList, List.length_append, finRowsToList_length H, finToList_length,
      Nat.add_mul, Nat.one_mul]

private theorem listDot_finRowsToList (H : Nat) : ∀ {k : Nat} (F G : Fin k → Fin H → Int),
    listDot (finRowsToList H F) (finRowsToList H G) =
      finSum (fun a : Fin k => finSum (fun b : Fin H => F a b * G a b))
  | 0, _, _ => rfl
  | k + 1, F, G => by
    simp only [finRowsToList, finSum]
    rw [listDot_append _ _ _ _ (by rw [finRowsToList_length, finRowsToList_length])]
    rw [listDot_finRowsToList H, listDot_finToList]

private theorem sqNorm_finRowsToList (H : Nat) : ∀ {k : Nat} (F : Fin k → Fin H → Int),
    sqNorm (finRowsToList H F) =
      finSum (fun a : Fin k => finSum (fun b : Fin H => F a b * F a b))
  | 0, _ => rfl
  | k + 1, F => by
    simp only [finRowsToList, finSum, sqNorm_append, sqNorm_finRowsToList H, sqNorm_finToList]

private theorem finSum_congr : ∀ {n : Nat} (f g : Fin n → Int),
    (∀ i : Fin n, f i = g i) → finSum f = finSum g
  | 0, _, _, _ => rfl
  | n + 1, f, g, h => by
    simp only [finSum]
    rw [finSum_congr _ _ (fun i => h ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩),
        h ⟨n, Nat.lt_succ_self n⟩]

/-- **Exact Cauchy–Schwarz Bilinear Mismatch Bound**:
`(bilinearMismatch H table r c)^2 ≤ (H * sqNorm r) * (H * sqNorm c)` over **all** `r, c : List Int`! -/
theorem bilinearMismatch_cauchy_schwarz_sq (H : Nat) (table : Fin H → Fin H → Bool)
    (r c : List Int) :
    bilinearMismatch H table r c * bilinearMismatch H table r c ≤
      ((H : Int) * sqNorm r) * ((H : Int) * sqNorm c) := by
  let F : Fin H → Fin H → Int := fun a b => r.getD (rowIdx a.val (!table a b)) 0
  let G : Fin H → Fin H → Int := fun _ b => c.getD b.val 0
  have hbm : bilinearMismatch H table r c = listDot (finRowsToList H F) (finRowsToList H G) := by
    rw [listDot_finRowsToList]
    unfold bilinearMismatch
    apply finSum_congr
    intro a
    apply finSum_congr
    intro b
    exact bilinearMismatch_term_eq H table r c a b
  have hcs := int_cauchy_schwarz (finRowsToList H F) (finRowsToList H G)
  rw [← hbm, sqNorm_finRowsToList, sqNorm_finRowsToList] at hcs
  have hF : finSum (fun a : Fin H => finSum (fun b : Fin H => F a b * F a b)) ≤
      (H : Int) * sqNorm r := by
    have hrow : ∀ a : Fin H, finSum (fun b : Fin H => F a b * F a b) ≤
        (H : Int) * (r.getD (rowIdx a.val false) 0 * r.getD (rowIdx a.val false) 0 +
                     r.getD (rowIdx a.val true) 0 * r.getD (rowIdx a.val true) 0) := by
      intro a
      rw [← finSum_const H]
      apply finSum_le
      intro b
      dsimp only [F]
      have hf := mul_self_nonneg (r.getD (rowIdx a.val false) 0)
      have ht := mul_self_nonneg (r.getD (rowIdx a.val true) 0)
      cases table a b
      · change r.getD (rowIdx a.val true) 0 * r.getD (rowIdx a.val true) 0 ≤ _
        omega
      · change r.getD (rowIdx a.val false) 0 * r.getD (rowIdx a.val false) 0 ≤ _
        omega
    calc finSum (fun a : Fin H => finSum (fun b : Fin H => F a b * F a b))
        ≤ finSum (fun a : Fin H => (H : Int) *
            (r.getD (rowIdx a.val false) 0 * r.getD (rowIdx a.val false) 0 +
             r.getD (rowIdx a.val true) 0 * r.getD (rowIdx a.val true) 0)) := finSum_le _ _ hrow
      _ = (H : Int) * finSum (fun a : Fin H =>
            r.getD (rowIdx a.val false) 0 * r.getD (rowIdx a.val false) 0 +
            r.getD (rowIdx a.val true) 0 * r.getD (rowIdx a.val true) 0) := finSum_mul_left _ _
      _ ≤ (H : Int) * sqNorm r :=
            Int.mul_le_mul_of_nonneg_left (finSum_pair_getD_sq_le_sqNorm H r) (Int.natCast_nonneg H)
  have hG' : finSum (fun a : Fin H => finSum (fun b : Fin H => G a b * G a b)) ≤
      (H : Int) * sqNorm c := by
    dsimp only [G]
    have hconst : finSum (fun _ : Fin H => finSum (fun b : Fin H => c.getD b.val 0 * c.getD b.val 0)) =
        (H : Int) * finSum (fun b : Fin H => c.getD b.val 0 * c.getD b.val 0) :=
      finSum_const H _
    rw [hconst]
    exact Int.mul_le_mul_of_nonneg_left (finSum_getD_sq_le_sqNorm H c) (Int.natCast_nonneg H)
  have hG_nn : 0 ≤ finSum (fun a : Fin H => finSum (fun b : Fin H => G a b * G a b)) :=
    finSum_nonneg _ (fun a => finSum_nonneg _ (fun b => mul_self_nonneg (G a b)))
  have hHr_nn : 0 ≤ (H : Int) * sqNorm r :=
    Int.mul_nonneg (Int.natCast_nonneg H) (sqNorm_nonneg r)
  calc bilinearMismatch H table r c * bilinearMismatch H table r c
      ≤ finSum (fun a : Fin H => finSum (fun b : Fin H => F a b * F a b)) *
        finSum (fun a : Fin H => finSum (fun b : Fin H => G a b * G a b)) := hcs
    _ ≤ ((H : Int) * sqNorm r) *
        finSum (fun a : Fin H => finSum (fun b : Fin H => G a b * G a b)) :=
          Int.mul_le_mul_of_nonneg_right hF hG_nn
    _ ≤ ((H : Int) * sqNorm r) * ((H : Int) * sqNorm c) :=
          Int.mul_le_mul_of_nonneg_left hG' hHr_nn

/-- Linearized Cauchy–Schwarz + AM–GM bound:
`-2 * bilinearMismatch H table r c ≤ H * (sqNorm r + sqNorm c)` and
`2 * bilinearMismatch H table r c ≤ H * (sqNorm r + sqNorm c)` over **all** `r, c : List Int`! -/
theorem bilinearMismatch_two_abs_le (H : Nat) (table : Fin H → Fin H → Bool) (r c : List Int) :
    -2 * bilinearMismatch H table r c ≤ (H : Int) * (sqNorm r + sqNorm c) ∧
     2 * bilinearMismatch H table r c ≤ (H : Int) * (sqNorm r + sqNorm c) := by
  have hcs := bilinearMismatch_cauchy_schwarz_sq H table r c
  let X := 2 * bilinearMismatch H table r c
  let B := (H : Int) * (sqNorm r + sqNorm c)
  have hB_nn : 0 ≤ B :=
    Int.mul_nonneg (Int.natCast_nonneg H) (Int.add_nonneg (sqNorm_nonneg r) (sqNorm_nonneg c))
  -- `X^2 = 4 * bm^2 ≤ 4 * (H * nr) * (H * nc) = H^2 * (4 * nr * nc) ≤ H^2 * (nr + nc)^2 = B^2`!
  have hamgm : 4 * (sqNorm r * sqNorm c) ≤ (sqNorm r + sqNorm c) * (sqNorm r + sqNorm c) := by
    have hdiff : 0 ≤ (sqNorm r - sqNorm c) * (sqNorm r - sqNorm c) := mul_self_nonneg _
    have hid : (sqNorm r + sqNorm c) * (sqNorm r + sqNorm c) -
        (sqNorm r - sqNorm c) * (sqNorm r - sqNorm c) = 4 * (sqNorm r * sqNorm c) := by
      rw [Int.add_mul, Int.mul_add, Int.mul_add, Int.sub_mul, Int.mul_sub, Int.mul_sub,
          Int.mul_comm (sqNorm c) (sqNorm r)]
      omega
    omega
  have hX2 : X * X ≤ B * B := by
    have h1 : X * X = 4 * (bilinearMismatch H table r c * bilinearMismatch H table r c) := by
      dsimp only [X]
      have : (2 * bilinearMismatch H table r c) * (2 * bilinearMismatch H table r c) =
          (2 * 2) * (bilinearMismatch H table r c * bilinearMismatch H table r c) := by
        simp only [Int.mul_assoc, Int.mul_left_comm (bilinearMismatch H table r c) 2]
      exact this
    have h2 : 4 * (((H : Int) * sqNorm r) * ((H : Int) * sqNorm c)) =
        ((H : Int) * (H : Int)) * (4 * (sqNorm r * sqNorm c)) := by
      ac_rfl
    have h3 : B * B = ((H : Int) * (H : Int)) * ((sqNorm r + sqNorm c) * (sqNorm r + sqNorm c)) := by
      dsimp only [B]
      simp only [Int.mul_assoc, Int.mul_left_comm (sqNorm r + sqNorm c) (H : Int)]
    rw [h1, h3]
    calc 4 * (bilinearMismatch H table r c * bilinearMismatch H table r c)
        ≤ 4 * (((H : Int) * sqNorm r) * ((H : Int) * sqNorm c)) :=
          Int.mul_le_mul_of_nonneg_left hcs (by decide)
      _ = ((H : Int) * (H : Int)) * (4 * (sqNorm r * sqNorm c)) := h2
      _ ≤ ((H : Int) * (H : Int)) * ((sqNorm r + sqNorm c) * (sqNorm r + sqNorm c)) :=
          Int.mul_le_mul_of_nonneg_left hamgm (mul_self_nonneg (H : Int))
  -- From `X * X ≤ B * B` with `0 ≤ B`, deduce `-B ≤ X ∧ X ≤ B`
  have hle_pos : X ≤ B := by
    by_cases hgt : B < X
    · have hlt : B * B < X * X := by
        have hX_pos : 0 < X := by omega
        calc B * B ≤ B * X := Int.mul_le_mul_of_nonneg_left (by omega) hB_nn
          _ < X * X := Int.mul_lt_mul_of_pos_right hgt hX_pos
      omega
    · omega
  have hle_neg : -X ≤ B := by
    by_cases hgt : B < -X
    · have hlt : B * B < (-X) * (-X) := by
        have hnegX_pos : 0 < -X := by omega
        calc B * B ≤ B * (-X) := Int.mul_le_mul_of_nonneg_left (by omega) hB_nn
          _ < (-X) * (-X) := Int.mul_lt_mul_of_pos_right hgt hnegX_pos
      rw [Int.neg_mul, Int.mul_neg, Int.neg_neg] at hlt
      omega
    · omega
  have hneg2 : -2 * bilinearMismatch H table r c = -X := by
    dsimp only [X]; omega
  rw [hneg2]
  exact ⟨hle_neg, hle_pos⟩

private theorem getD_zero_of_all_zero : ∀ (xs : List Int) (i : Nat),
    (∀ y ∈ xs, y = 0) → xs.getD i 0 = 0
  | [], _, _ => rfl
  | x :: xs, 0, h => h x (List.Mem.head xs)
  | x :: xs, i + 1, h => getD_zero_of_all_zero xs i (fun y hy => h y (List.Mem.tail x hy))

private theorem isOneHot_getD_bit : ∀ (w : List Int) (i : Nat),
    IsOneHot w → (w.getD i 0 = 0 ∨ w.getD i 0 = 1)
  | [], _, h => False.elim h
  | x :: xs, 0, h => by
    rcases h with ⟨rfl, _⟩ | ⟨rfl, _⟩
    · exact Or.inr rfl
    · exact Or.inl rfl
  | x :: xs, i + 1, h => by
    rcases h with ⟨_, hall0⟩ | ⟨_, hoh⟩
    · exact Or.inl (getD_zero_of_all_zero xs i hall0)
    · exact isOneHot_getD_bit xs i hoh

/-- Whenever `r` or `c` fails to be one-hot (`psi r + psi c ≥ 2`), `2 ≤ lambdaLookup H table r c`
strictly over **all** `(r, c) : List Int × List Int`! -/
theorem lambdaLookup_ge_two_of_defect (H : Nat) (table : Fin H → Fin H → Bool) (r c : List Int)
    (hdef : ¬ (IsOneHot r ∧ IsOneHot c)) :
    2 ≤ lambdaLookup H table r c := by
  let Δ := psi r + psi c
  have hpr := psi_nonneg r
  have hpc := psi_nonneg c
  have hΔ_ge2 : 2 ≤ Δ := by
    rcases psi_eq_zero_or_ge_two r with hr0 | hr2
    · rcases psi_eq_zero_or_ge_two c with hc0 | hc2
      · exfalso
        exact hdef ⟨(psi_eq_zero_iff_isOneHot r).mp hr0, (psi_eq_zero_iff_isOneHot c).mp hc0⟩
      · dsimp only [Δ]; omega
    · dsimp only [Δ]; omega
  have hbm := (bilinearMismatch_two_abs_le H table r c).1
  have hnr := sqNorm_le_psi_add_one r
  have hnc := sqNorm_le_psi_add_one c
  have hH_nn : 0 ≤ (H : Int) := Int.natCast_nonneg H
  have hbm2 : -2 * bilinearMismatch H table r c ≤ (H : Int) * (Δ + 2) := by
    calc -2 * bilinearMismatch H table r c
        ≤ (H : Int) * (sqNorm r + sqNorm c) := hbm
      _ ≤ (H : Int) * (Δ + 2) := Int.mul_le_mul_of_nonneg_left (by dsimp only [Δ]; omega) hH_nn
  unfold lambdaLookup
  change 2 ≤ (2 * (H : Int) + 1) * Δ + 2 * bilinearMismatch H table r c
  have hmargin : 2 ≤ (2 * (H : Int) + 1) * Δ - (H : Int) * (Δ + 2) := by
    have hid : (2 * (H : Int) + 1) * Δ - (H : Int) * (Δ + 2) =
        ((H : Int) + 1) * (Δ - 2) + 2 := by
      have e1 : (2 * (H : Int) + 1) * Δ = (H : Int) * Δ + (H : Int) * Δ + Δ := by
        rw [Int.add_mul, Int.one_mul, Int.two_mul, Int.add_mul]
      have e2 : (H : Int) * (Δ + 2) = (H : Int) * Δ + 2 * (H : Int) := by
        rw [Int.mul_add, Int.mul_comm (H : Int) 2]
      have e3 : ((H : Int) + 1) * (Δ - 2) = (H : Int) * Δ - 2 * (H : Int) + Δ - 2 := by
        rw [Int.add_mul, Int.one_mul, Int.mul_sub, Int.mul_comm (H : Int) 2]
        omega
      omega
    have hpos : 0 ≤ ((H : Int) + 1) * (Δ - 2) := Int.mul_nonneg (by omega) (by omega)
    omega
  omega

/-- **Williams–Xi Lemma 3.3 Nonnegativity**:
Over **all** `(r, c) : List Int × List Int` (including arbitrary negative integers and arbitrary
lengths), `0 ≤ lambdaLookup H table r c`! -/
theorem lambdaLookup_nonneg (H : Nat) (table : Fin H → Fin H → Bool) (r c : List Int) :
    0 ≤ lambdaLookup H table r c := by
  by_cases hoh : IsOneHot r ∧ IsOneHot c
  · have hpr0 : psi r = 0 := (psi_eq_zero_iff_isOneHot r).mpr hoh.1
    have hpc0 : psi c = 0 := (psi_eq_zero_iff_isOneHot c).mpr hoh.2
    unfold lambdaLookup
    rw [hpr0, hpc0]
    have hbm_nn : 0 ≤ bilinearMismatch H table r c := by
      unfold bilinearMismatch
      apply finSum_nonneg
      intro a
      apply finSum_nonneg
      intro b
      rw [bilinearMismatch_term_eq]
      rcases isOneHot_getD_bit r (rowIdx a.val (!table a b)) hoh.1 with h1 | h1 <;>
      rcases isOneHot_getD_bit c b.val hoh.2 with h2 | h2 <;>
      rw [h1, h2] <;> decide
    omega
  · have h2 := lambdaLookup_ge_two_of_defect H table r c hoh
    omega

/-- **Williams–Xi Lemma 3.3 Exact Zero-Characterization**:
Over **all** `(r, c) : List Int × List Int`, `lambdaLookup H table r c = 0 ↔ ValidTableRead H table r c`! -/
theorem lambdaLookup_eq_zero_iff (H : Nat) (table : Fin H → Fin H → Bool) (r c : List Int) :
    lambdaLookup H table r c = 0 ↔ ValidTableRead H table r c := by
  constructor
  · intro hz
    have hoh : IsOneHot r ∧ IsOneHot c := by
      by_cases h : IsOneHot r ∧ IsOneHot c
      · exact h
      · have h2 := lambdaLookup_ge_two_of_defect H table r c h
        omega
    have hpr0 : psi r = 0 := (psi_eq_zero_iff_isOneHot r).mpr hoh.1
    have hpc0 : psi c = 0 := (psi_eq_zero_iff_isOneHot c).mpr hoh.2
    unfold lambdaLookup at hz
    rw [hpr0, hpc0] at hz
    have hbm0 : bilinearMismatch H table r c = 0 := by omega
    unfold bilinearMismatch at hbm0
    have hterm_nn : ∀ (a b : Fin H),
        0 ≤ (if false != table a b then r.getD (rowIdx a.val false) 0 * c.getD b.val 0 else 0) +
            (if true != table a b then r.getD (rowIdx a.val true) 0 * c.getD b.val 0 else 0) := by
      intro a b
      rw [bilinearMismatch_term_eq]
      rcases isOneHot_getD_bit r (rowIdx a.val (!table a b)) hoh.1 with h1 | h1 <;>
      rcases isOneHot_getD_bit c b.val hoh.2 with h2 | h2 <;>
      rw [h1, h2] <;> decide
    have hall_a := (finSum_eq_zero_iff_of_nonneg _ (fun a => finSum_nonneg _ (hterm_nn a))).mp hbm0
    refine ⟨hoh.1, hoh.2, ?_⟩
    intro a b o hro hcb
    have hall_b := (finSum_eq_zero_iff_of_nonneg _ (hterm_nn a)).mp (hall_a a) b
    rw [bilinearMismatch_term_eq] at hall_b
    cases ho : o <;> cases ht : table a b
    · rfl
    · simp only [ht, Bool.not_true] at hall_b
      simp only [ho] at hro
      rw [hro, hcb] at hall_b; omega
    · simp only [ht, Bool.not_false] at hall_b
      simp only [ho] at hro
      rw [hro, hcb] at hall_b; omega
    · rfl
  · rintro ⟨hohr, hohc, hread⟩
    have hpr0 : psi r = 0 := (psi_eq_zero_iff_isOneHot r).mpr hohr
    have hpc0 : psi c = 0 := (psi_eq_zero_iff_isOneHot c).mpr hohc
    unfold lambdaLookup
    rw [hpr0, hpc0]
    have hbm0 : bilinearMismatch H table r c = 0 := by
      unfold bilinearMismatch
      apply (finSum_eq_zero_iff_of_nonneg _ _).mpr
      · intro a
        apply (finSum_eq_zero_iff_of_nonneg _ _).mpr
        · intro b
          rw [bilinearMismatch_term_eq]
          rcases isOneHot_getD_bit r (rowIdx a.val (!table a b)) hohr with hr0 | hr1
          · rw [hr0, Int.zero_mul]
          · rcases isOneHot_getD_bit c b.val hohc with hc0 | hc1
            · rw [hc0, Int.mul_zero]
            · have heq := hread a b (!table a b) hr1 hc1
              cases table a b <;> simp at heq
        · intro b
          rw [bilinearMismatch_term_eq]
          rcases isOneHot_getD_bit r (rowIdx a.val (!table a b)) hohr with h1 | h1 <;>
          rcases isOneHot_getD_bit c b.val hohc with h2 | h2 <;>
          rw [h1, h2] <;> decide
      · intro a
        apply finSum_nonneg
        intro b
        rw [bilinearMismatch_term_eq]
        rcases isOneHot_getD_bit r (rowIdx a.val (!table a b)) hohr with h1 | h1 <;>
        rcases isOneHot_getD_bit c b.val hohc with h2 | h2 <;>
        rw [h1, h2] <;> decide
    rw [hbm0]
    omega

/-! ## 6. `MemCheck` Positive-Cone Address-Monotonicity Gadget (`SECURITY_AUDIT.md` §5.1) -/

/-- Little-endian binary evaluation `∑_{b < W} 2^b u_b` over `List Int`. -/
def bitsToInt : List Int → Int
  | [] => 0
  | b :: bs => b + 2 * bitsToInt bs

theorem bitsToInt_bounds_of_bits : ∀ (uBits : List Int),
    (∀ b ∈ uBits, b = 0 ∨ b = 1) →
    0 ≤ bitsToInt uBits ∧
    bitsToInt uBits < ((2 ^ uBits.length : Nat) : Int) ∧
    (bitsToInt uBits = 0 ↔ ∀ b ∈ uBits, b = 0)
  | [], _ => by simp [bitsToInt]
  | b :: bs, h => by
    have hb := h b (List.Mem.head bs)
    have htail : ∀ x ∈ bs, x = 0 ∨ x = 1 := fun x hx => h x (List.Mem.tail b hx)
    obtain ⟨hlo, hhi, hzero⟩ := bitsToInt_bounds_of_bits bs htail
    simp only [bitsToInt, List.length_cons, Nat.pow_succ, Int.natCast_mul]
    have hcast2 : ((2 : Nat) : Int) = 2 := rfl
    rw [hcast2]
    refine ⟨?_, ?_, ?_⟩
    · rcases hb with rfl | rfl <;> omega
    · rcases hb with rfl | rfl <;> omega
    · constructor
      · intro hz x hx
        have hb0 : b = 0 := by rcases hb with rfl | rfl <;> omega
        have hbs0 : bitsToInt bs = 0 := by omega
        rcases List.mem_cons.mp hx with rfl | hmem
        · exact hb0
        · exact hzero.mp hbs0 x hmem
      · intro hall
        have hb0 : b = 0 := hall b (List.Mem.head bs)
        have hbs0 : bitsToInt bs = 0 := hzero.mpr (fun x hx => hall x (List.Mem.tail b hx))
        omega

/-- **`MemCheck` Positive-Cone Address-Monotonicity Theorem (`SECURITY_AUDIT.md` §5.1)**:
Given `s ∈ {0, 1}` and `W`-bit decomposition `uBits` (`u_b ∈ {0, 1}`, `u = bitsToInt uBits`),
the linear constraint `a1 - a0 = u + 1 - s` together with the `W` zero-commitment virtual positive-cone
wires `boolDefect (s + u_b) = 0` holds **iff**:
`(s = 1 ∧ a1 = a0 ∧ u = 0) ∨ (s = 0 ∧ a1 ≥ a0 + 1 ∧ a1 - a0 - 1 = u ∧ u < 2^W)`! -/
theorem memCheck_address_monotonicity_iff (W : Nat) (a0 a1 s : Int) (uBits : List Int)
    (hlen : uBits.length = W)
    (hs : s = 0 ∨ s = 1)
    (huBits : ∀ b ∈ uBits, b = 0 ∨ b = 1) :
    let u := bitsToInt uBits
    (a1 - a0 = u + 1 - s ∧ ∀ b ∈ uBits, boolDefect (s + b) = 0) ↔
      ((s = 1 ∧ a1 = a0 ∧ u = 0) ∨
       (s = 0 ∧ a1 ≥ a0 + 1 ∧ a1 - a0 - 1 = u ∧ u < ((2 ^ W : Nat) : Int))) := by
  dsimp only
  obtain ⟨hu_lo, hu_hi, hu_zero⟩ := bitsToInt_bounds_of_bits uBits huBits
  rw [hlen] at hu_hi
  constructor
  · rintro ⟨hlin, hvirt⟩
    rcases hs with rfl | rfl
    · right
      exact ⟨rfl, by omega, by omega, hu_hi⟩
    · left
      have hall0 : ∀ b ∈ uBits, b = 0 := by
        intro b hb
        have hvb := (boolDefect_eq_zero_iff (1 + b)).mp (hvirt b hb)
        rcases huBits b hb with rfl | rfl <;> omega
      have hu0 : bitsToInt uBits = 0 := hu_zero.mpr hall0
      exact ⟨rfl, by omega, hu0⟩
  · intro hor
    rcases hor with ⟨rfl, ha_eq, hu0⟩ | ⟨rfl, _, hdiff, _⟩
    · have hall0 : ∀ b ∈ uBits, b = 0 := hu_zero.mp hu0
      refine ⟨by omega, ?_⟩
      intro b hb
      rw [hall0 b hb]
      decide
    · refine ⟨by omega, ?_⟩
      intro b hb
      rw [Int.zero_add]
      exact (boolDefect_eq_zero_iff b).mpr (huBits b hb)

/-- Single-sum positive-cone packaging of `MemCheck` address monotonicity:
`boolDefect s + sumBoolDefect uBits + sumBoolDefect (uBits.map (s + ·)) = 0 ∧ a1 - a0 = u + 1 - s`
never permits backward jumps `a1 < a0` or `s = 1` address-teleportation `a1 > a0`! -/
theorem memCheck_cone_no_teleport_iff (W : Nat) (a0 a1 s : Int) (uBits : List Int)
    (hlen : uBits.length = W) :
    let u := bitsToInt uBits
    (boolDefect s + sumBoolDefect uBits + sumBoolDefect (uBits.map (fun b => s + b)) = 0 ∧
     a1 - a0 = u + 1 - s) ↔
    ((s = 0 ∨ s = 1) ∧
     (∀ b ∈ uBits, b = 0 ∨ b = 1) ∧
     ((s = 1 ∧ a1 = a0 ∧ u = 0) ∨
      (s = 0 ∧ a1 ≥ a0 + 1 ∧ a1 - a0 - 1 = u ∧ u < ((2 ^ W : Nat) : Int)))) := by
  dsimp only
  have hns := boolDefect_nonneg s
  have hnu := sumBoolDefect_nonneg uBits
  have hnv := sumBoolDefect_nonneg (uBits.map (fun b => s + b))
  constructor
  · rintro ⟨hcone, hlin⟩
    have hs := (boolDefect_eq_zero_iff s).mp (by omega)
    have hu := (sumBoolDefect_eq_zero_iff uBits).mp (by omega)
    have hv_map := (sumBoolDefect_eq_zero_iff (uBits.map (fun b => s + b))).mp (by omega)
    have hvirt : ∀ b ∈ uBits, boolDefect (s + b) = 0 := by
      intro b hb
      exact (boolDefect_eq_zero_iff (s + b)).mpr (hv_map (s + b) (List.mem_map_of_mem hb))
    have hm := (memCheck_address_monotonicity_iff W a0 a1 s uBits hlen hs hu).mp ⟨hlin, hvirt⟩
    exact ⟨hs, hu, hm⟩
  · rintro ⟨hs, hu, hm⟩
    obtain ⟨hlin, hvirt⟩ := (memCheck_address_monotonicity_iff W a0 a1 s uBits hlen hs hu).mpr hm
    have hs0 := (boolDefect_eq_zero_iff s).mpr hs
    have hu0 := (sumBoolDefect_eq_zero_iff uBits).mpr hu
    have hv0 : sumBoolDefect (uBits.map (fun b => s + b)) = 0 := by
      apply (sumBoolDefect_eq_zero_iff _).mpr
      intro y hy
      rcases List.mem_map.mp hy with ⟨b, hb, rfl⟩
      exact (boolDefect_eq_zero_iff (s + b)).mp (hvirt b hb)
    exact ⟨by omega, hlin⟩

/-! ## SREL schedule outputs and sparse rows

Work at the inputs read by one instruction. Physical inputs are bits and proposed
outputs are arbitrary integers. Wire allocation and scheduling are separate checks.
-/

namespace Srel
open Spliff.Srel

/-- Embed a physical bit into the integer row. -/
def bit (b : Bool) : Int := b.toNat

theorem bit_cases (b : Bool) : bit b = 0 ∨ bit b = 1 := by
  cases b <;> decide

/-- One doubled residual is an exact integer equality pin. -/
theorem linear_iff (d : Int) : boolDefect (2*d) = 0 ↔ d = 0 := by
  rw [boolDefect_eq_zero_iff]
  omega

theorem hint_iff (h : Bool) (z : Int) :
    boolDefect (2 * (z - bit h)) = 0 ↔ z = bit h := by
  rw [linear_iff, Int.sub_eq_zero]

theorem and_iff (x y : Int) (hx : x = 0 ∨ x = 1) (hy : y = 0 ∨ y = 1) (z : Int) :
    boolDefect (x + y - 2*z) = 0 ↔ z = x*y := by
  constructor
  · exact fun h => ((topological_and_one_row_iff x y z hx hy).mp h).1
  · rintro rfl
    rcases hx with rfl | rfl <;> rcases hy with rfl | rfl <;> decide

theorem and_bit_iff (a b : Bool) (z : Int) :
    boolDefect (bit a + bit b - 2*z) = 0 ↔ z = bit (a && b) := by
  rw [and_iff _ _ (bit_cases a) (bit_cases b)]
  cases a <;> cases b <;> rfl

theorem xor_iff (a b : Bool) (z : Int) :
    (∃ c : Int, boolDefect (bit a + bit b - 2*c) = 0 ∧ z = bit a + bit b - 2*c) ↔
      z = bit (a ^^ b) := by
  simp only [and_iff _ _ (bit_cases a) (bit_cases b), exists_eq_left]
  cases a <;> cases b <;> rfl

theorem not_iff (a : Bool) (z : Int) :
    boolDefect (2 * (bit a + z - 1)) = 0 ↔ z = bit (!a) := by
  rw [linear_iff]
  cases a <;> simp [bit] <;> omega

theorem maj3_iff (a b c : Bool) (z : Int) :
    boolDefect (bit a + bit b + bit c - 2*z) = 0 ↔ z = bit (majority a b c) := by
  have hm : bit (majority a b c) = majInt (bit a) (bit b) (bit c) := by
    cases a <;> cases b <;> cases c <;> decide
  rw [hm, boolDefect_eq_zero_iff, majInt]
  omega

/-- The two committed SkipAdd outputs are bits 1 and 2. The unit bit is virtual. -/
theorem skipAdd_iff (s lo hi : Int) (hs : 0 ≤ s ∧ s ≤ 7) :
    boolDefect (s - 2*lo - 4*hi) + boolDefect lo = 0 ↔
      lo = s / 2 % 2 ∧ hi = s / 4 := by
  have rows := five_input_skip_adder_two_row_iff s lo hi hs
  dsimp only at rows
  rw [rows]
  omega

theorem sum_bits_bounds (xs : List Int) (hx : ∀ x ∈ xs, x = 0 ∨ x = 1) :
    0 ≤ xs.sum ∧ xs.sum ≤ (xs.length : Int) := by
  induction xs with
  | nil => simp
  | cons x xs ih =>
    rw [List.forall_mem_cons] at hx
    have := ih hx.2
    rw [List.sum_cons, List.length_cons]
    omega

/-- A five-input instruction pads its last two planes with zero. -/
theorem skipAdd5_7_iff (xs : List Int) (lo hi : Int)
    (arity : xs.length = 5 ∨ xs.length = 7) (hx : ∀ x ∈ xs, x = 0 ∨ x = 1) :
    boolDefect (xs.sum - 2*lo - 4*hi) + boolDefect lo = 0 ↔
      lo = xs.sum / 2 % 2 ∧ hi = xs.sum / 4 := by
  have := sum_bits_bounds xs hx
  exact skipAdd_iff _ _ _ (by omega)

/-- The seven-plane evaluator writes exactly the two integer solutions.
Set the last two arguments to false for the five-input schedule. -/
theorem skip_forward_iff (a b c d e f g : Bool) (lo hi : Int) :
    let s := bit a + bit b + bit c + bit d + bit e + bit f + bit g
    let outputs := skip majority (fun p q r => p ^^ q ^^ r) #v[a,b,c,d,e,f,g]
    boolDefect (s - 2*lo - 4*hi) + boolDefect lo = 0 ↔
      lo = bit outputs.1 ∧ hi = bit outputs.2 := by
  let n := a.toNat + b.toNat + c.toNat + d.toNat + e.toNat + f.toNat + g.toNat
  have small (x : Bool) : x.toNat ≤ 1 := by cases x <;> decide
  have hn : n ≤ 7 := Nat.add_le_add (Nat.add_le_add (Nat.add_le_add (Nat.add_le_add
    (Nat.add_le_add (Nat.add_le_add (small a) (small b)) (small c)) (small d)) (small e))
      (small f)) (small g)
  have read (m : Nat) (hm : m ≤ 1) : bit (m == 1) = (m : Int) := by
    rcases (show m = 0 ∨ m = 1 by omega) with rfl | rfl <;> rfl
  have eq : bit a + bit b + bit c + bit d + bit e + bit f + bit g = (n : Int) := by
    simp only [n, bit, Int.natCast_add]
  have schedule := skip_correct a b c d e f g
  dsimp only at schedule ⊢
  rw [eq, skipAdd_iff _ _ _ (by omega), schedule]
  change _ ↔ lo = bit (n / 2 % 2 == 1) ∧ hi = bit (n / 4 == 1)
  rw [read _ (by omega), read _ (by omega)]
  omega

/-- Reading off the low bit and halving proves uniqueness at every width. -/
theorem binary_row_iff (width n : Nat) (hn : n < 2^width) (out : List Int) :
    (out.length = width ∧ sumBoolDefect out = 0 ∧ (n : Int) - bitsToInt out = 0) ↔
      out = (countBits width n).map bit := by
  induction width generalizing n out with
  | zero =>
    have : n = 0 := by simpa using hn
    cases out <;> simp [bitsToInt, sumBoolDefect, countBits, this]
  | succ width ih =>
    rw [Nat.pow_succ] at hn
    cases out with
    | nil => simp [countBits]
    | cons b bs =>
      have low : bit (n % 2 == 1) = (n : Int) % 2 := by
        unfold bit
        by_cases h : n % 2 = 1
        · rw [h, show (1 == (1 : Nat)) = true from rfl]; change (1 : Int) = _; omega
        · rw [show (n % 2 == 1) = false from beq_eq_false_iff_ne.mpr h]; change (0 : Int) = _; omega
      have tail := ih (n / 2) (by omega) bs
      simp only [List.length_cons, Nat.succ.injEq, countBits, List.map_cons, List.cons.injEq,
        low, ← tail, sumBoolDefect_eq_zero_iff, List.forall_mem_cons, bitsToInt]
      constructor
      · rintro ⟨len, ⟨hb, hbs⟩, value⟩
        exact ⟨by omega, len, hbs, by omega⟩
      · rintro ⟨hb, len, hbs, value⟩
        exact ⟨len, ⟨by omega, hbs⟩, by omega⟩

/-- All valid arities of PopCount, with the actual four/five-bit width and LSB-first order.
There is only one linear equation in addition to the physical bit checks. -/
theorem popCount_zero_and_iff (xs out : List Int) (arity : 1 ≤ xs.length ∧ xs.length ≤ 31)
    (hx : ∀ x ∈ xs, x = 0 ∨ x = 1) :
    (out.length = popcountWidth xs.length ∧ sumBoolDefect out = 0 ∧ xs.sum - bitsToInt out = 0) ↔
      out = (countBits (popcountWidth xs.length) xs.sum.toNat).map bit := by
  obtain ⟨h0, hlen⟩ := sum_bits_bounds xs hx
  have h : xs.sum.toNat < 2 ^ popcountWidth xs.length := by
    unfold popcountWidth
    split <;> omega
  simpa only [Int.toNat_of_nonneg h0] using binary_row_iff _ _ h out

theorem popcountForward_iff (xs : List Bool) (out : List Int)
    (arity : 1 ≤ xs.length ∧ xs.length ≤ 31) :
    (out.length = popcountWidth xs.length ∧ sumBoolDefect out = 0 ∧
      (xs.map bit).sum - bitsToInt out = 0) ↔ out = (popcountForward xs).map bit := by
  have hsum : (xs.map bit).sum = ((xs.map Bool.toNat).sum : Int) := by
    clear arity
    induction xs with
    | nil => rfl
    | cons b bs ih => simp only [List.map_cons, List.sum_cons, ih, bit, Int.natCast_add]
  have hb : ∀ x ∈ xs.map bit, x = 0 ∨ x = 1 := by
    intro x hx
    obtain ⟨b, _, rfl⟩ := List.mem_map.mp hx
    exact bit_cases b
  simpa only [List.length_map, hsum, Int.toNat_natCast, popcountForward] using
    popCount_zero_and_iff (xs.map bit) out (by simpa using arity) hb

/-! The following statements use the executable checker and packed terms of the codec.
They retain all reference checks, including checks on terms with coefficient zero. -/

abbrev Terms := Array (Wire × Int8)

theorem linear_row_iff (w : Array Bool) (ts : Terms) :
    checkRow w ⟨ts,.linear⟩ = true ↔ TermsInBounds w ts.toList false ∧
      boolDefect (2 * evalTermsInt w ts.toList false) = 0 := by
  rw [checkRow_iff_rowSatisfied, linear_iff]
  rfl

theorem affineBit_iff (w : Array Bool) (ts : Terms) :
    checkRow w ⟨ts,.affineBit⟩ = true ↔ TermsInBounds w ts.toList false ∧
      boolDefect (evalTermsInt w ts.toList false) = 0 := by
  rw [checkRow_iff_rowSatisfied, boolDefect_eq_zero_iff]
  rfl

theorem product_iff (w : Array Bool) (ts : Terms) (a b : Wire) :
    checkRow w ⟨ts,.product a b⟩ = true ↔ TermsInBounds w ts.toList false ∧
      a < w.size ∧ b < w.size ∧
      boolDefect (bit w[a]! + bit w[b]! - 2 * evalTermsInt w ts.toList false) = 0 := by
  rw [checkRow_iff_rowSatisfied, and_iff _ _ (bit_cases _) (bit_cases _)]
  rfl

/-- Signed shift of one packed Rust term before cancellation. -/
def shiftedTerm (w : Array Bool) (t : Wire × Int8) : Int :=
  (t.2.toInt * bit w[t.1 % 2^24]!) <<< (t.1 >>> 24)

theorem weighted_iff (w : Array Bool) (ts : Terms) :
    checkRow w ⟨ts,.weighted⟩ = true ↔
      (∀ t ∈ ts.toList, t.1 >>> 24 ≤ 45 ∧ t.1 % 2^24 < w.size) ∧
      (ts.toList.map (shiftedTerm w)).sum = 0 := by
  have he (xs : List (Wire × Int8)) :
      evalTermsInt w xs true = (xs.map (shiftedTerm w)).sum := by
    induction xs with
    | nil => rfl
    | cons t xs ih =>
      simp only [evalTermsInt, List.map_cons, List.sum_cons, shiftedTerm, Int.shiftLeft_eq,
        ih, ↓reduceIte]
      cases w[t.1 % 2^24]! <;> simp [bit]
  rw [checkRow_iff_rowSatisfied]
  change TermsInBounds w ts.toList true ∧ evalTermsInt w ts.toList true = 0 ↔ _
  rw [he]
  rfl

/-- The syntax test from Rust's BilinearProduct.is_literal. -/
def literal : List (Wire × Int8) → Bool
  | [] => true
  | [(_, k)] => k == 1
  | [(i,k), (_,l)] => i == 1 && k == 1 && l == -1
  | _ => false

private theorem literal_bit (w : Array Bool) (hone : w[1]! = true)
    (xs : List (Wire × Int8)) (h : literal xs) :
    evalTermsInt w xs false = 0 ∨ evalTermsInt w xs false = 1 := by
  match xs with
  | [] => exact Or.inl rfl
  | [(i,k)] =>
    simp [literal] at h
    subst k
    cases hv : w[i]! <;> simp [evalTermsInt, hv] <;> decide
  | [(i,k), (j,l)] =>
    simp [literal] at h
    obtain ⟨⟨rfl,rfl⟩,rfl⟩ := h
    cases hv : w[j]! <;> simp [evalTermsInt, hv, hone] <;> decide
  | _ :: _ :: _ :: _ => contradiction

/-- Literal factors use their upstream bit checks. Both nonliteral factors are checked
even if their product happens to vanish. -/
theorem bilinearProduct_iff (w : Array Bool) (hone : w[1]! = true) (out lhs rhs : Terms) :
    let u := evalTermsInt w lhs.toList false
    let v := evalTermsInt w rhs.toList false
    let z := evalTermsInt w out.toList false
    let a := literal lhs.toList
    let b := literal rhs.toList
    let c := literal out.toList
    checkRow w ⟨out,.bilinearProduct lhs rhs⟩ = true ↔
      TermsInBounds w out.toList false ∧ TermsInBounds w lhs.toList false ∧
      TermsInBounds w rhs.toList false ∧
      (if a then 0 else boolDefect u) + (if b then 0 else boolDefect v) +
        (if a || b || c then 0 else boolDefect z) + boolDefect (u + v - 2*z) = 0 := by
  dsimp only
  rw [checkRow_iff_rowSatisfied, bilinear_product_cone_forms_iff _ _ _ _ _ _
    (literal_bit w hone _) (literal_bit w hone _) (literal_bit w hone _)]
  rfl

end Srel

/-! ## Integer headroom and machine accumulation -/

namespace Srel

/-- The outer modulus used by the Rust field and row headroom checks. -/
abbrev p60 : Nat := 2^60 - 399

def weight (t : Nat × Int8) : Int := t.2.toInt * (2 : Int)^(t.1 >>> 24)

/-- The asymmetric endpoints of an i8 coefficient survive the largest legal shift. -/
theorem weight_bounds (t : Nat × Int8) (h : t.1 >>> 24 ≤ 45) :
    -(2^52) ≤ weight t ∧ weight t ≤ 127 * 2^45 := by
  have hpow : (2 : Int) ^ (t.1 >>> 24) ≤ 2^45 := by
    exact_mod_cast Nat.pow_le_pow_right (show 0 < 2 by decide) h
  have hn : 0 ≤ (2 : Int) ^ (t.1 >>> 24) := Int.pow_nonneg (by decide)
  have hlo := Int.mul_le_mul_of_nonneg_right (Int8.le_toInt t.2) hn
  have hcoeff : t.2.toInt ≤ 127 := by have := Int8.toInt_lt t.2; omega
  have hhi := Int.mul_le_mul_of_nonneg_right hcoeff hn
  unfold weight
  omega

private theorem shiftedTerm_eq (w : Array Bool) (t : Nat × Int8) :
    shiftedTerm w t = if w[t.1 % 2^24]! then weight t else 0 := by
  rw [shiftedTerm, Int.shiftLeft_eq]
  cases w[t.1 % 2^24]! <;> simp [bit, weight]

/-- A full u16 row and every shorter partial sum fit in i128 before cancellation. -/
theorem weighted_sum_bounds (w : Array Bool) (xs : List (Nat × Int8))
    (hs : ∀ t ∈ xs, t.1 >>> 24 ≤ 45) :
    -((xs.length : Int) * 2^52) ≤ (xs.map (shiftedTerm w)).sum ∧
    (xs.map (shiftedTerm w)).sum ≤ (xs.length : Int) * (127 * 2^45) := by
  induction xs with
  | nil => simp
  | cons t ts ih =>
    rw [List.forall_mem_cons] at hs
    have := weight_bounds t hs.1
    have := ih hs.2
    rw [List.map_cons, List.sum_cons, shiftedTerm_eq, List.length_cons]
    split <;> omega

theorem weighted_fits_i128 (w : Array Bool) (xs : List (Nat × Int8))
    (hs : ∀ t ∈ xs, t.1 >>> 24 ≤ 45) (hlen : xs.length < 2^16) :
    -(2^127) ≤ (xs.map (shiftedTerm w)).sum ∧ (xs.map (shiftedTerm w)).sum < 2^127 := by
  have := weighted_sum_bounds w xs hs
  omega

/-- For direct binary wires the two sides are charged separately. -/
theorem weighted_direct_headroom (w : Array Bool) (xs : List (Nat × Int8))
    (hp : (xs.map fun t => (weight t).toNat).sum < p60 / 2)
    (hn : (xs.map fun t => (-weight t).toNat).sum < p60 / 2) :
    (xs.map (shiftedTerm w)).sum.natAbs < p60 / 2 := by
  have sides (ts : List (Nat × Int8)) :
      -((ts.map fun t => (-weight t).toNat).sum : Int) ≤ (ts.map (shiftedTerm w)).sum ∧
      (ts.map (shiftedTerm w)).sum ≤ ((ts.map fun t => (weight t).toNat).sum : Int) := by
    induction ts with
    | nil => simp
    | cons t ts ih =>
      simp only [List.map_cons, List.sum_cons, shiftedTerm_eq]
      split <;> omega
  have := sides xs
  omega

/-- For a signed fold all terms charge the same L1 budget, including when k = 1. -/
theorem folded_headroom (xs : List (Nat × Int8)) (coeff : Nat × Int8 → Int)
    (v : Nat × Int8 → Int) (k : Nat) (hv : ∀ t ∈ xs, (v t).natAbs ≤ 127*k)
    (budget : (xs.map fun t => (coeff t).natAbs).sum * (127*k) < p60 / 2) :
    (xs.map fun t => coeff t * v t).sum.natAbs < p60 / 2 := by
  refine Nat.lt_of_le_of_lt ?_ budget
  clear budget
  induction xs with
  | nil => simp
  | cons t ts ih =>
    rw [List.forall_mem_cons] at hv
    simp only [List.map_cons, List.sum_cons, Nat.add_mul]
    refine Nat.le_trans (Int.natAbs_add_le _ _) (Nat.add_le_add ?_ (ih hv.2))
    rw [Int.natAbs_mul]
    exact Nat.mul_le_mul_left _ hv.1

end Srel

namespace Defect
open Srel (p60)

/-- The negative endpoint is extremal on the symmetric integer interval. -/
theorem boolDefect_le {x : Int} {B : Nat} (hx : x.natAbs ≤ B) :
    boolDefect x ≤ (B : Int) * (B + 1) := by
  unfold boolDefect
  by_cases h : 1 ≤ x
  · exact Int.mul_le_mul (by omega) (by omega) (by omega) (by omega)
  · rw [← Int.neg_mul_neg]
    exact Int.mul_le_mul (by omega) (by omega) (by omega) (by omega)

theorem sum_le (xs : List Int) (B : Nat) (hx : ∀ x ∈ xs, x.natAbs ≤ B) :
    sumBoolDefect xs ≤ (xs.length : Int) * ((B : Int) * (B + 1)) := by
  induction xs with
  | nil => simp [sumBoolDefect]
  | cons x xs ih =>
    rw [List.forall_mem_cons] at hx
    rw [sumBoolDefect, List.length_cons, Int.natCast_add, Int.add_mul, Int.add_comm]
    exact Int.add_le_add (ih hx.2) (by simpa using boolDefect_le hx.1)

theorem worst_case (n B : Nat) :
    sumBoolDefect (List.replicate n (-(B : Int))) = (n : Int) * ((B : Int) * (B + 1)) := by
  induction n with
  | zero => simp [sumBoolDefect]
  | succ n ih =>
    rw [List.replicate_succ, sumBoolDefect, ih, boolDefect, Int.natCast_add]
    grind

/-- Necessary and sufficient worst-case budget for any strict cap. -/
theorem uniform_cap_iff (n B cap : Nat) :
    (∀ xs : List Int, xs.length = n → (∀ x ∈ xs, x.natAbs ≤ B) →
      sumBoolDefect xs < (cap : Int)) ↔ n * (B * (B+1)) < cap := by
  constructor
  · intro h
    have bound := h (List.replicate n (-(B : Int))) List.length_replicate (by
      intro x hx
      rw [(List.mem_replicate.mp hx).2]
      simp)
    rw [worst_case] at bound
    apply Int.ofNat_lt.mp
    simpa only [Int.natCast_mul, Int.natCast_add, Int.natCast_one] using bound
  · intro h xs len hx
    have bound := sum_le xs B hx
    rw [len] at bound
    apply Int.lt_of_le_of_lt bound
    simpa only [Int.natCast_mul, Int.natCast_add, Int.natCast_one] using Int.ofNat_lt.mpr h

/-- Machine addition, with the exact nonnegative defect of each input converted to u64. -/
def accumulate (xs : List Int) (init : UInt64 := 0) : UInt64 :=
  xs.foldl (fun acc x => acc + UInt64.ofNat (boolDefect x).toNat) init

theorem accumulate_mod (xs : List Int) (init : UInt64) :
    (accumulate xs init).toNat = (init.toNat + (sumBoolDefect xs).toNat) % 2^64 := by
  induction xs generalizing init with
  | nil =>
    simp [accumulate, sumBoolDefect]
  | cons x xs ih =>
    change (accumulate xs (init + UInt64.ofNat (boolDefect x).toNat)).toNat = _
    rw [ih, UInt64.toNat_add, UInt64.toNat_ofNat', Nat.add_mod_mod, Nat.mod_add_mod,
      Nat.add_assoc, sumBoolDefect, Int.toNat_add (boolDefect_nonneg x) (sumBoolDefect_nonneg xs)]

/-- With arbitrary starting word, equality with the integer sum is exact up to the first wrap. -/
theorem accumulate_exact_iff (xs : List Int) (init : UInt64) :
    ((accumulate xs init).toNat : Int) = (init.toNat : Int) + sumBoolDefect xs ↔
      (init.toNat : Int) + sumBoolDefect xs < 2^64 := by
  have := sumBoolDefect_nonneg xs
  constructor
  · intro h
    have := UInt64.toNat_lt (accumulate xs init)
    omega
  · intro h
    rw [accumulate_mod, Nat.mod_eq_of_lt (by omega)]
    omega

/-- Evenness excludes the odd residue P60, so the first possible positive zero is 2 P60. -/
theorem mod_p60_zero_iff (xs : List Int) (h : sumBoolDefect xs < 2 * (p60 : Int)) :
    sumBoolDefect xs % (p60 : Int) = 0 ↔ ∀ x ∈ xs, x = 0 ∨ x = 1 := by
  rw [← sumBoolDefect_eq_zero_iff]
  constructor
  · intro hm
    obtain ⟨k, hk⟩ := Int.dvd_of_emod_eq_zero hm
    have nn := sumBoolDefect_nonneg xs
    have choices : k = 0 ∨ k = 1 := by
      clear hm
      unfold p60 at *
      omega
    rcases choices with rfl | rfl
    · simpa using hk
    · have even := sumBoolDefect_even xs
      rw [hk, Int.mul_one] at even
      exact False.elim ((by decide : (p60 : Int) % 2 ≠ 0) even)
  · intro hz
    rw [hz, Int.zero_emod]

/-- For every prefix we retain the strict Rust guard, exact machine value and bit test. -/
theorem accumulate_prefix (xs : List Int) (h : sumBoolDefect xs < ((p60 / 2 : Nat) : Int))
    (k : Nat) :
    (accumulate (xs.take k)).toNat < p60 / 2 ∧
    ((accumulate (xs.take k)).toNat : Int) = sumBoolDefect (xs.take k) ∧
    ((accumulate (xs.take k)).toNat % p60 = 0 ↔ ∀ x ∈ xs.take k, x = 0 ∨ x = 1) := by
  have mono : sumBoolDefect (xs.take k) ≤ sumBoolDefect xs := by
    clear h
    induction xs generalizing k with
    | nil => simp
    | cons x xs ih =>
      cases k with
      | zero => exact sumBoolDefect_nonneg _
      | succ k => exact Int.add_le_add_left (ih k) _
  have nn := sumBoolDefect_nonneg (xs.take k)
  have eq := (accumulate_exact_iff (xs.take k) 0).mpr (by unfold p60 at h; simp; omega)
  simp only [UInt64.toNat_zero, Int.natCast_zero, Int.zero_add] at eq
  have small : (accumulate (xs.take k)).toNat < p60 / 2 := by
    unfold p60 at h ⊢
    omega
  refine ⟨small, eq, ?_⟩
  rw [Nat.mod_eq_of_lt (Nat.lt_trans small (by decide)), ← sumBoolDefect_eq_zero_iff]
  omega

/-- The exact length and magnitude budget for strict headroom at every prefix. -/
theorem uniform_prefix_iff (n B : Nat) :
    (∀ xs : List Int, xs.length = n → (∀ x ∈ xs, x.natAbs ≤ B) → ∀ k,
      (accumulate (xs.take k)).toNat < p60 / 2 ∧
      ((accumulate (xs.take k)).toNat : Int) = sumBoolDefect (xs.take k)) ↔
      n * (B * (B+1)) < p60 / 2 := by
  rw [← uniform_cap_iff]
  constructor
  · intro safe xs len hx
    have full := safe xs len hx xs.length
    rw [List.take_length] at full
    rw [← full.2]
    exact Int.ofNat_lt.mpr full.1
  · intro bound xs len hx k
    obtain ⟨guard, eq, _⟩ := accumulate_prefix xs (bound xs len hx) k
    exact ⟨guard, eq⟩

end Defect

end PositiveConeGram.Gates

