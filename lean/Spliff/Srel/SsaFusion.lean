import Spliff.Srel.Weighted
import PositiveConeGram.Gates

/-!
# Fusion of bit-vector expressions into integer rows

Use the codec's little-endian count digits for both population counts and
addition windows. The equivalences are local to one row. The final section
treats liveness on an arbitrary topologically numbered graph of total gates.
-/
namespace Spliff.Srel.SsaFusion
open PositiveConeGram.Gates
open PositiveConeGram.Gates.Srel (bit bit_cases p60)
set_option autoImplicit false

private theorem digits_lt (xs : List Bool) : countValue xs < 2^xs.length := by
  induction xs with
  | nil => decide
  | cons x xs ih =>
    rw [List.length_cons, Nat.pow_succ, countValue]
    cases x <;> simp <;> omega

private theorem digits_exact (n w : Nat) (h : n < 2^w) :
    (countBits w n).length = w ∧ countValue (countBits w n) = n := by
  induction w generalizing n with
  | zero => simp at h; simp [countBits, countValue, h]
  | succ w ih =>
    rw [Nat.pow_succ] at h
    obtain ⟨l,v⟩ := ih (n/2) (by omega)
    simp only [countBits, List.length_cons, l, countValue, v, true_and]
    rcases (show n % 2 = 0 ∨ n % 2 = 1 by omega) with h0 | h1 <;> simp [*] <;> omega

private theorem parity_mod (xs : List Bool) :
    (xs.foldr Bool.xor false).toNat = (xs.map Bool.toNat).sum % 2 := by
  induction xs with
  | nil => rfl
  | cons b bs ih =>
    simp only [List.foldr_cons, List.map_cons, List.sum_cons]
    cases h : bs.foldr Bool.xor false <;> rw [h] at ih <;>
      cases b <;> simp at ih ⊢ <;> omega

/-- The equivalence itself holds for every arity and any proposed carry width. -/
theorem multi_xor_popcount_iff (xs : List Bool) (r : Bool) (p : List Bool) :
    ((xs.map Bool.toNat).sum : Int) = bit r + 2 * (countValue p : Int) ↔
      r = xs.foldr Bool.xor false ∧ 2 * (countValue p : Int) = 2 * (((xs.map Bool.toNat).sum : Int) / 2) := by
  have h := parity_mod xs
  unfold bit
  cases he : xs.foldr Bool.xor false <;> rw [he] at h <;>
    cases r <;> simp at h ⊢ <;> omega

/-- The minimum-width row always has a solution, unique even among integer
assignments satisfying the positive-cone bit checks. -/
theorem multi_xor_witness (xs : List Bool) (out : List Int) :
    let n := (xs.map Bool.toNat).sum
    let width := xs.length.log2 + 1
    (out.length = width ∧ sumBoolDefect out = 0 ∧ (n : Int) - bitsToInt out = 0) ↔
      out = (countBits width n).map bit := by
  have bound : (xs.map Bool.toNat).sum ≤ xs.length := by
    induction xs with
    | nil => simp
    | cons x xs ih => cases x <;> simp <;> omega
  exact PositiveConeGram.Gates.Srel.binary_row_iff _ _ (Nat.lt_of_le_of_lt bound Nat.lt_log2_self) _

/-- For arities 8 through 31 the compact width agrees with the native opcode.
Smaller counts use the two SkipAdd ports (and a parity plane for 4..7). -/
theorem native_popcount_iff (xs : List Bool) (r : Bool) (p : List Bool)
    (arity : 8 ≤ xs.length ∧ xs.length ≤ 31) (hp : p.length = xs.length.log2) :
    r :: p = popcountForward xs ↔ r = xs.foldr Bool.xor false ∧
      2 * (countValue p : Int) = 2 * (((xs.map Bool.toNat).sum : Int) / 2) := by
  have width : (r :: p).length = popcountWidth xs.length := by
    rw [List.length_cons,hp,popcountWidth]
    have log := @Nat.log2_lt xs.length
    have hn : xs.length ≠ 0 := by omega
    have := log (k := 3) hn
    have := log (k := 4) hn
    have := log (k := 5) hn
    split <;> omega
  rw [popcount_forward_iff_matrix _ _ (by omega) width, ← multi_xor_popcount_iff]
  simp only [countValue, bit, Int.natCast_add, Int.natCast_mul]
  omega

/-- Signed power-of-two coefficients, starting at the result bit. -/
def negativeDigits : Nat → List Wire → List (Wire × Int8)
  | _, [] => []
  | j, i :: tail => (i,Int8.ofInt (-2^j)) :: negativeDigits (j+1) tail

def parityRow (xs out : List Wire) : SparseRow :=
  ⟨((xs.map fun i => (i,1)) ++ negativeDigits 0 out).toArray,.linear⟩

private theorem negativeDigits_eval (w : Array Bool) (out : List Wire)
    (j : Nat) (bound : j + out.length ≤ 5) :
    evalTermsInt w (negativeDigits j out) false =
      -(2^j * (countValue (out.map fun i => w[i]!) : Int)) := by
  induction out generalizing j with
  | nil => simp [negativeDigits,evalTermsInt,countValue]
  | cons i tail ih =>
    rw [List.length_cons] at bound
    have small : (2 : Nat)^j ≤ 2^4 := Nat.pow_le_pow_right (by decide) (by omega)
    have cast : (2 : Int)^j = ((2^j : Nat) : Int) := by rw [Int.natCast_pow]; rfl
    have pos : 0 ≤ (2 : Int)^j := by rw [cast]; exact Int.natCast_nonneg _
    have coeff : (Int8.ofInt (-2^j)).toInt = -(2 : Int)^j :=
      Int8.toInt_ofInt_of_le (by rw [cast]; omega) (by omega)
    simp only [negativeDigits,evalTermsInt, Bool.false_eq_true, ↓reduceIte, Int.pow_zero,
      Int.mul_one,coeff,ih (j+1) (by omega),List.map_cons,countValue,Int.natCast_add,
      Int.natCast_mul, Int.mul_add,Int.pow_succ, Int.mul_assoc]
    cases w[i]! <;> simp <;> omega

private theorem input_eval (w : Array Bool) (xs : List Wire) (rest : List (Wire × Int8)) :
    evalTermsInt w ((xs.map fun i => (i,1)) ++ rest) false =
      (((xs.map fun i => w[i]!).map Bool.toNat).sum : Int) + evalTermsInt w rest false := by
  induction xs with
  | nil => simp
  | cons i xs ih =>
    simp only [List.map_cons,List.cons_append,evalTermsInt,ih,List.sum_cons,Int.natCast_add]
    cases he : w[i]! <;> simp [he, Int.add_assoc]

/-- A concrete linear SparseRow needs no product constraint. References must
be valid even if operands repeat or a result aliases a public port. -/
theorem check_parity_row_iff (w : Array Bool) (xs p : List Wire) (r : Wire)
    (hp : p.length ≤ 4)
    (bounds : TermsInBounds w (parityRow xs (r::p)).terms.toList false) :
    let bs := xs.map fun i => w[i]!
    checkRow w (parityRow xs (r::p)) = true ↔
      w[r]! = bs.foldr Bool.xor false ∧
      2 * (countValue (p.map fun i => w[i]!) : Int) = 2 * (((bs.map Bool.toNat).sum : Int) / 2) := by
  dsimp only
  rw [show ((2 : Nat) : Int) = 2 from rfl]
  simp only [parityRow] at bounds
  rw [← multi_xor_popcount_iff, parityRow, PositiveConeGram.Gates.Srel.linear_row_iff,
    PositiveConeGram.Gates.Srel.linear_iff, and_iff_right bounds, List.toList_toArray,
    input_eval, negativeDigits_eval w (r::p) 0 (by simp; omega)]
  simp only [List.map_cons,countValue,bit,Int.natCast_add,Int.natCast_mul,Int.pow_zero,Int.one_mul]
  omega

/-- Width, format and signed-fold budget. One extra unit covers inversion. -/
theorem multi_xor_cost (k K : Nat) (hk : 2 ≤ k ∧ k ≤ 31) (hK : K ≤ 1024) :
    let width := k.log2 + 1
    k < 2^width ∧ 2^(width-1) ≤ k ∧ width ≤ 2*(k-1) ∧
    (∀ xs out, (parityRow xs out).kind = .linear) ∧
    (k + 2^width) * (127*K) < p60 / 2 := by
  have hn : k ≠ 0 := by omega
  have upper : k.log2 < 5 := (Nat.log2_lt hn).mpr (by omega)
  have lower : 2^k.log2 ≤ k := Nat.le_of_not_lt fun h =>
    (Nat.lt_irrefl _) ((Nat.log2_lt hn).mpr h)
  have cap : 2^(k.log2+1) ≤ 2^5 := Nat.pow_le_pow_right (by decide) upper
  have := (Nat.log2_lt hn (k := 2))
  have := (Nat.log2_lt hn (k := 3))
  refine ⟨Nat.lt_log2_self,lower,by omega,fun _ _ => rfl,?_⟩
  exact Nat.lt_of_le_of_lt (Nat.mul_le_mul (show k + 2^(k.log2+1) ≤ 63 by omega)
    (show 127*K ≤ 127*1024 by omega)) (by decide)

theorem parity_examples :
    ([3,6,15,31] : List Nat).map (fun k => (2*(k-1), k.log2+1)) =
      [(4,2),(10,3),(28,4),(60,5)] := by decide

/-! ## Modular windows -/

/-- Materialized shared words form the leaves of a maximal single-use tree. -/
inductive AddTree (W : Nat) where
  | leaf (x : BitVec W)
  | pair (sub : Bool) (a b : AddTree W)

variable {W : Nat}

def AddTree.eval : AddTree W → BitVec W
  | .leaf x => x
  | .pair sub a b => if sub then a.eval - b.eval else a.eval + b.eval

/-- Push signs down to the leaves. Each complemented word contributes
one unit to the initial carry, regardless of its position in the tree. -/
def AddTree.collect : AddTree W → Bool → List Nat × Nat
  | .leaf x, neg => ([(if neg then ~~~x else x).toNat], neg.toNat)
  | .pair sub a b, neg =>
    let (xs,c) := a.collect neg
    let (ys,d) := b.collect (neg ^^ sub)
    (xs ++ ys,c+d)

theorem collect_add_tree (t : AddTree W) (neg : Bool) :
    BitVec.ofNat W ((t.collect neg).1.sum + (t.collect neg).2) =
      (if neg then -t.eval else t.eval) := by
  induction t generalizing neg with
  | leaf x =>
    cases neg <;> simp [AddTree.collect, AddTree.eval, BitVec.ofNat_add,
      BitVec.neg_eq_not_add, -BitVec.toNat_not]
  | pair sub a b ia ib =>
    simp only [AddTree.collect, List.sum_append]
    rw [show (a.collect neg).1.sum + (b.collect (neg ^^ sub)).1.sum +
        ((a.collect neg).2 + (b.collect (neg ^^ sub)).2) =
        ((a.collect neg).1.sum + (a.collect neg).2) +
        ((b.collect (neg ^^ sub)).1.sum + (b.collect (neg ^^ sub)).2) by omega,
      BitVec.ofNat_add,ia,ib]
    cases neg <;> cases sub <;>
      simp [AddTree.eval,BitVec.neg_add,BitVec.sub_eq_add_neg]

theorem multi_add_window_iff (xs : List Nat) (cin : Nat) (z carry : List Bool) :
    let n := xs.sum + cin
    let base : Nat := 2^z.length
    (n : Int) = (countValue z : Int) + (base : Int) * (countValue carry : Int) ↔
      countValue z = n % base ∧ countValue carry = n / base := by
  dsimp only
  rw [← Int.natCast_mul, ← Int.natCast_add, Int.ofNat_inj]
  have hz := digits_lt z
  constructor
  · intro h
    rw [h, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hz,
      Nat.add_mul_div_left _ _ (Nat.pow_pos (by decide)), Nat.div_eq_of_lt hz, Nat.zero_add]
    exact ⟨rfl,rfl⟩
  · rintro ⟨h₁,h₂⟩
    rw [h₁,h₂,Nat.mod_add_div]

/-- A single window checks the original modular tree, including subtraction
of a subtree whose own internal overflows have been discarded. -/
theorem add_tree_window_iff (t : AddTree W) (z carry : List Bool) (hz : z.length = W) :
    let n := (t.collect false).1.sum + (t.collect false).2
    (n : Int) = (countValue z : Int) + 2^W * (countValue carry : Int) ↔
      countValue z = t.eval.toNat ∧ countValue carry = n / 2^W := by
  intro n
  have eq := congrArg BitVec.toNat (collect_add_tree t false)
  simp only [BitVec.toNat_ofNat, Bool.false_eq_true, ↓reduceIte] at eq
  have iff := multi_add_window_iff (t.collect false).1 (t.collect false).2 z carry
  simp only [hz,Int.natCast_pow,eq] at iff
  exact iff

private theorem sum_le (xs : List Nat) (b : Nat) (h : ∀ x ∈ xs, x < b) :
    xs.sum ≤ xs.length * (b-1) := by
  induction xs with
  | nil => simp
  | cons x xs ih =>
    rw [List.forall_mem_cons] at h
    rw [List.length_cons,Nat.succ_mul,List.sum_cons]
    have := ih h.2
    omega

/-- The capacity hypothesis ensures existence as well as uniqueness of
the two values. No intermediate sum word occurs in this witness. -/
theorem multi_add_witness (xs : List Nat) (cin cmax W m : Nat)
    (hx : ∀ x ∈ xs, x < 2^W) (hc : cin < cmax)
    (capacity : xs.length * (2^W-1) + (cmax-1) < 2^W * 2^m) :
    ∃ z carry : List Bool, z.length = W ∧ carry.length = m ∧
      ((xs.sum + cin : Nat) : Int) = (countValue z : Int) + 2^W * (countValue carry : Int) := by
  let n := xs.sum + cin
  have hn : n < 2^W * 2^m :=
    Nat.lt_of_le_of_lt (Nat.add_le_add (sum_le _ _ hx) (by omega)) capacity
  have hq : n / 2^W < 2^m := (Nat.div_lt_iff_lt_mul (Nat.pow_pos (by decide))).mpr
    (by rw [Nat.mul_comm]; exact hn)
  obtain ⟨hl,hz⟩ := digits_exact _ W (Nat.mod_lt n (Nat.pow_pos (by decide)))
  obtain ⟨hm,ho⟩ := digits_exact _ m hq
  refine ⟨_,_,hl,hm,?_⟩
  rw [hz,ho,← show ((2^W : Nat) : Int) = 2^W by rw [Int.natCast_pow]; rfl,
    ← Int.natCast_mul, ← Int.natCast_add, Nat.mod_add_div]

/-- The inductive invariant of the in-place population-count schedule.
A carry digit of weight 2^j can be presented as 2^j identical inputs. -/
theorem column_capacity (k m cin pop : Nat) (hk : 2 ≤ k ∧ k ≤ 16)
    (hm : m = (k-1).log2 + 1) (hc : cin < k) (hp : pop ≤ k) :
    k ≤ 2^m ∧ m ≤ 4 ∧ k + (2^m - 1) ≤ 31 ∧ (pop + cin) / 2 < k := by
  subst m
  have h : (k-1).log2 < 4 := (Nat.log2_lt (by omega)).mpr (by omega)
  have := Nat.lt_log2_self (n := k-1)
  have : 2^((k-1).log2+1) ≤ 2^4 := Nat.pow_le_pow_right (by decide) h
  omega

/-- Each complemented input can cost two unit terms (1 and -x).
The two carries are charged at their respective ends of the window. -/
def windowNorm (W k m : Nat) :=
  (2*k+1)*(2^W-1) + (2^m-1) + 2^W*(2^m-1)

theorem multi_add_folded_headroom_ok (W k m K : Nat)
    (hW : W ≤ 32) (hk : k ≤ 16) (hm : m ≤ 4) (hK : K ≤ 1024) :
    windowNorm W k m * (127*K) < p60 / 2 := by
  have w : 2^W ≤ 2^32 := Nat.pow_le_pow_right (by decide) hW
  have c : 2^m ≤ 2^4 := Nat.pow_le_pow_right (by decide) hm
  have bound : windowNorm W k m ≤ windowNorm 32 16 4 := by
    unfold windowNorm
    exact Nat.add_le_add (Nat.add_le_add (Nat.mul_le_mul (by omega) (by omega)) (by omega))
      (Nat.mul_le_mul w (by omega))
  exact Nat.lt_of_le_of_lt (Nat.mul_le_mul bound (Nat.mul_le_mul_left 127 hK)) (by decide)

/-- Apply the same bound to a signed fold of the actual packed coefficients. -/
theorem folded_residual_lt (W k m K : Nat) (ts : List (Wire × Int8))
    (v : Wire × Int8 → Int) (hW : W ≤ 32) (hk : k ≤ 16) (hm : m ≤ 4) (hK : K ≤ 1024)
    (bounds : ∀ t ∈ ts, (v t).natAbs ≤ 127*K)
    (norm : (ts.map fun t => (PositiveConeGram.Gates.Srel.weight t).natAbs).sum ≤
      windowNorm W k m) :
    (ts.map fun t => PositiveConeGram.Gates.Srel.weight t * v t).sum.natAbs < p60 / 2 :=
  PositiveConeGram.Gates.Srel.folded_headroom _ _ _ _ bounds
    (Nat.lt_of_le_of_lt (Nat.mul_le_mul_right _ norm)
      (multi_add_folded_headroom_ok W k m K hW hk hm hK))

/-! ## Packed window checker

A column holds the summand terms followed by one negative output.
This permits literal bits, repeated operands and complements represented
by signed terms and a shared constant. The incoming and outgoing carries
are binary words, with shifts starting at zero and W respectively.
-/
abbrev Column := List (Wire × Int8) × Wire

def carryColumns (k : Int8) : Nat → List Wire → List Weighted.Column
  | _, [] => []
  | j, i::xs => (j,if i = 0 then [] else [(i,k)]) :: carryColumns k (j+1) xs

def dataColumns : Nat → List Column → List Weighted.Column
  | _, [] => []
  | j, (ts,i)::xs => (j,ts ++ [(i,-1)]) :: dataColumns (j+1) xs

def windowColumns (cin : List Wire) (xs : List Column) (cout : List Wire) :=
  carryColumns 1 0 cin ++ dataColumns 0 xs ++ carryColumns (-1) xs.length cout

def columnValue (w : Array Bool) : List Column → Int
  | [] => 0
  | (ts,_)::xs => evalTermsInt w ts false + 2*columnValue w xs

def readWord (w : Array Bool) (xs : List Wire) := xs.map fun i => w[i]!

private def weightedTotal (w : Array Bool) (xs : List Weighted.Column) :=
  (xs.map fun x => evalTermsInt w x.2 false * 2^x.1).sum

private theorem carry_eval (w : Array Bool) (zero : w[0]! = false) (xs : List Wire) (k : Int8) (j : Nat) :
    weightedTotal w (carryColumns k j xs) =
      k.toInt * (countValue (readWord w xs) : Int) * 2^j := by
  induction xs generalizing j with
  | nil => simp [weightedTotal,carryColumns,readWord,countValue]
  | cons i xs ih =>
    change evalTermsInt w (if i = 0 then [] else [(i,k)]) false * 2^j +
      weightedTotal w (carryColumns k (j+1) xs) = _
    have skip : evalTermsInt w (if i = 0 then [] else [(i,k)]) false =
        evalTermsInt w [(i,k)] false := by
      split
      · subst i; simp [evalTermsInt,zero]
      · rfl
    rw [skip, ih]
    simp only [readWord,List.map_cons,countValue,Int.natCast_add,Int.natCast_mul,Int.mul_add,
      Int.add_mul, Int.pow_succ,evalTermsInt, Bool.false_eq_true, ↓reduceIte,Int.pow_zero,
      Int.mul_one,Int.add_zero]
    cases w[i]! <;> simp <;> ac_rfl

private theorem append_output (w : Array Bool) (ts : List (Wire × Int8)) (i : Wire) :
    evalTermsInt w (ts ++ [(i,-1)]) false = evalTermsInt w ts false - bit w[i]! := by
  induction ts with
  | nil => cases h : w[i]! <;> simp [evalTermsInt,h,bit]
  | cons t ts ih =>
    cases t
    simp only [List.cons_append,evalTermsInt,ih, Int.add_sub_assoc]

private theorem data_eval (w : Array Bool) (xs : List Column) (j : Nat) :
    weightedTotal w (dataColumns j xs) =
      (columnValue w xs - (countValue (readWord w (xs.map Prod.snd)) : Int)) * 2^j := by
  induction xs generalizing j with
  | nil => simp [weightedTotal,dataColumns,readWord,countValue,columnValue]
  | cons x xs ih =>
    obtain ⟨ts,i⟩ := x
    change evalTermsInt w (ts ++ [(i,-1)]) false * 2^j +
      weightedTotal w (dataColumns (j+1) xs) = _
    rw [ih, append_output]
    simp only [columnValue, readWord, List.map_cons,countValue,bit,Int.natCast_add,
      Int.natCast_mul,Int.pow_succ,Int.add_mul,Int.sub_mul,Int.mul_assoc]
    rw [Int.mul_comm (2^j : Int) 2]
    simp only [← Int.mul_assoc, Int.mul_comm _ (2 : Int)]
    grind

private theorem check_window_eq (w : Array Bool) (cin cout : List Wire) (xs : List Column)
    (zero : w[0]! = false)
    (bounds : ∀ x ∈ windowColumns cin xs cout, x.1 ≤ Weighted.MAX_SHIFT ∧
      ∀ t ∈ x.2, t.1 < 2^24 ∧ t.1 < w.size) :
    let total := columnValue w xs + (countValue (readWord w cin) : Int)
    let result := (countValue (readWord w (xs.map Prod.snd)) : Int)
    let overflow := (countValue (readWord w cout) : Int)
    checkRow w ⟨(Weighted.packColumns (windowColumns cin xs cout)).toArray,.weighted⟩ = true ↔
      total = result + 2^xs.length * overflow := by
  intro total result overflow
  rw [Weighted.checkRow_columns_iff w _ bounds]
  have app (as bs : List Weighted.Column) :
      weightedTotal w (as ++ bs) = weightedTotal w as + weightedTotal w bs := by
    simp [weightedTotal]
  change weightedTotal w (windowColumns cin xs cout) = 0 ↔ _
  rw [windowColumns,app,app,carry_eval w zero,carry_eval w zero,data_eval]
  simp only [Int.pow_zero, Int.mul_one,show (1 : Int8).toInt = 1 from rfl,
    show (-1 : Int8).toInt = -1 from rfl, Int.neg_mul, Int.one_mul]
  rw [Int.mul_comm (countValue (readWord w cout) : Int)]
  change _ + (_ - result) + -(2^xs.length * overflow) = 0 ↔ _
  unfold total
  omega

theorem check_window_row_iff (w : Array Bool) (cin cout : List Wire) (xs : List Column)
    (zero : w[0]! = false)
    (bounds : ∀ x ∈ windowColumns cin xs cout, x.1 ≤ Weighted.MAX_SHIFT ∧
      ∀ t ∈ x.2, t.1 < 2^24 ∧ t.1 < w.size) :
    let total := columnValue w xs + (countValue (readWord w cin) : Int)
    let result := (countValue (readWord w (xs.map Prod.snd)) : Int)
    let overflow := (countValue (readWord w cout) : Int)
    checkRow w ⟨(Weighted.packColumns (windowColumns cin xs cout)).toArray,.weighted⟩ = true ↔
      result = total % (2^xs.length) ∧ overflow = total / (2^xs.length) := by
  intro total result overflow
  have lo : 0 ≤ result := Int.natCast_nonneg _
  have hi : result < 2^xs.length := by
    have h := digits_lt (readWord w (xs.map Prod.snd))
    simp only [readWord,List.length_map] at h
    unfold result readWord
    exact_mod_cast h
  refine (check_window_eq w cin cout xs zero bounds).trans ?_
  change total = result + 2^xs.length * overflow ↔ _
  constructor
  · intro he
    rw [he,Int.add_mul_emod_self_left,Int.emod_eq_of_lt lo hi,
      Int.add_mul_ediv_left _ _ (by omega),Int.ediv_eq_zero_of_lt lo hi,Int.zero_add]
    exact ⟨rfl,rfl⟩
  · rintro ⟨hr,hc⟩
    rw [hr,hc,Int.emod_add_mul_ediv]

/-- A column count emits its parity and passes the upper digits on as
the incoming carry. Intermediate carries have no physical row terms. -/
def Propagates (w : Array Bool) : List Column → Int → Int → Prop
  | [], cin, cout => cin = cout
  | (ts,i)::xs, cin, cout =>
    let n := evalTermsInt w ts false + cin
    bit w[i]! = n % 2 ∧ Propagates w xs (n/2) cout

private theorem propagate_eq (w : Array Bool) (xs : List Column) (cin cout : Int) :
    Propagates w xs cin cout ↔
      columnValue w xs + cin =
        (countValue (readWord w (xs.map Prod.snd)) : Int) + 2^xs.length * cout := by
  induction xs generalizing cin with
  | nil => simp [Propagates,columnValue,readWord,countValue]
  | cons x xs ih =>
    obtain ⟨ts,i⟩ := x
    have h := bit_cases w[i]!
    simp only [Propagates, ih, columnValue, List.map_cons, readWord,
      countValue, Int.natCast_add, Int.natCast_mul, List.length_cons, Int.pow_succ]
    rw [Int.mul_comm (2^xs.length : Int) 2, Int.mul_assoc 2]
    unfold bit at *
    omega

theorem check_window_forward_iff (w : Array Bool) (cin cout : List Wire) (xs : List Column)
    (zero : w[0]! = false)
    (bounds : ∀ x ∈ windowColumns cin xs cout, x.1 ≤ Weighted.MAX_SHIFT ∧
      ∀ t ∈ x.2, t.1 < 2^24 ∧ t.1 < w.size) :
    checkRow w ⟨(Weighted.packColumns (windowColumns cin xs cout)).toArray,.weighted⟩ = true ↔
      Propagates w xs (countValue (readWord w cin)) (countValue (readWord w cout)) :=
  (check_window_eq w cin cout xs zero bounds).trans (propagate_eq w xs _ _).symm

/-! ## Pruning -/

/-- Reducing operands before a modular addition preserves every live bit. -/
theorem low_add (a b W w : Nat) (hw : w ≤ W) :
    (a+b) % 2^W % 2^w = (a % 2^w + b % 2^w) % 2^w := by
  rw [Nat.mod_mod_of_dvd _ (Nat.pow_dvd_pow _ hw), ← Nat.add_mod]

theorem bit_dependency (a b W i : Nat) (hi : i < W) :
    ((a+b) % 2^W).testBit i =
      (a % 2^(i+1) + b % 2^(i+1)).testBit i := by
  have h := congrArg (fun n : Nat => n.testBit i) (low_add a b W (i+1) hi)
  simpa only [Nat.testBit_mod_two_pow, hi, Nat.lt_succ_self, decide_true, Bool.true_and] using h

/-- The last carry is still constrained even when it is unobserved.
Existentially hiding it gives precisely the low projection of the full sum. -/
theorem truncated_add_dead_upper_iff (a b W : Nat) (z : List Bool) (hw : z.length ≤ W) :
    (∃ carry : Bool, ((a % 2^z.length + b % 2^z.length : Nat) : Int) =
      (countValue z : Int) + ((2^z.length : Nat) : Int) * bit carry) ↔
      countValue z = (a+b) % 2^W % 2^z.length := by
  rw [low_add _ _ _ _ hw]
  let base := 2^z.length
  let n := a % base + b % base
  have hb : 0 < base := Nat.pow_pos (by decide)
  have hz : countValue z < base := digits_lt z
  have hq : n / base < 2 := by
    apply (Nat.div_lt_iff_lt_mul hb).mpr
    have := Nat.mod_lt a hb
    have := Nat.mod_lt b hb
    unfold n
    omega
  simp only [bit, ← Int.natCast_mul, ← Int.natCast_add,Int.ofNat_inj]
  change (∃ c : Bool, n = countValue z + base * c.toNat) ↔ countValue z = n % base
  constructor
  · rintro ⟨c,h⟩
    rw [h,Nat.add_mul_mod_self_left,Nat.mod_eq_of_lt hz]
  · intro h
    have e := Nat.mod_add_div n base
    rcases (show n / base = 0 ∨ n / base = 1 by have := Nat.zero_le (n / base); omega) with eq | eq
    · exact ⟨false,by rw [h]; rw [eq] at e; exact e.symm⟩
    · exact ⟨true,by rw [h]; rw [eq] at e; exact e.symm⟩

/-- Nodes are numbered in construction order. A node can inspect only its
listed predecessors. Constants and fixed external inputs are nullary gates.
The value type may include whole words or several outputs. -/
structure Dag (α : Type) where
  inputs : (i : Nat) → List (Fin i)
  gate : Nat → List α → α

variable {α : Type}

inductive Live (d : Dag α) (roots : List Nat) : Nat → Prop
  | root {i} : i ∈ roots → Live d roots i
  | input {i} (j : Fin i) : Live d roots i → j ∈ d.inputs i → Live d roots j.val

def Equation (d : Dag α) (v : Nat → α) (i : Nat) :=
  v i = d.gate i ((d.inputs i).map fun j => v j.val)

/-- Complete the graph by evaluating its total gates in topological order. -/
def run (d : Dag α) (i : Nat) : α :=
  d.gate i ((d.inputs i).map fun j => run d j.val)
termination_by i
decreasing_by exact j.isLt

theorem extend_live (d : Dag α) (roots : List Nat) (v : Nat → α)
    (ok : ∀ i, Live d roots i → Equation d v i) :
    (∀ i, Equation d (run d) i) ∧ ∀ i, Live d roots i → run d i = v i := by
  constructor
  · intro i
    unfold Equation
    rw [run]
  · intro i
    induction i using Nat.strongRecOn with
    | ind i ih =>
      intro live
      rw [run, ok i live]
      exact congrArg (d.gate i) (List.map_congr_left fun j hj =>
        ih j.val j.isLt (Live.input j live hj))

/-- For every requested root assignment, existence is identical before
and after pruning. The extension lemma also preserves all shared live nodes. -/
theorem dead_cone_elimination_iff (d : Dag α) (roots : List Nat) (wanted : List α) :
    (∃ v, (∀ i, Equation d v i) ∧ roots.map v = wanted) ↔
    (∃ v, (∀ i, Live d roots i → Equation d v i) ∧ roots.map v = wanted) := by
  constructor
  · rintro ⟨v,hv,h⟩
    exact ⟨v,fun i _ => hv i,h⟩
  · rintro ⟨v,hv,h⟩
    obtain ⟨ok,eq⟩ := extend_live d roots v hv
    exact ⟨run d,ok,(List.map_congr_left fun i hi => eq i (.root hi)).trans h⟩

/-- Inverted parity uses +dst - 1 for the low digit. -/
def invertedParityRow (xs : List Wire) (r : Wire) (p : List Wire) : SparseRow :=
  ⟨((xs.map fun i => (i,1)) ++ (r,1) :: (1,-1) :: negativeDigits 1 p).toArray,.linear⟩

theorem check_inverted_parity_iff (w : Array Bool) (one : w[1]! = true)
    (xs p : List Wire) (r : Wire) (hp : p.length ≤ 4)
    (bounds : TermsInBounds w (invertedParityRow xs r p).terms.toList false) :
    let bs := xs.map fun i => w[i]!
    checkRow w (invertedParityRow xs r p) = true ↔
      w[r]! = !(bs.foldr Bool.xor false) ∧
      countValue (p.map fun i => w[i]!) = (bs.map Bool.toNat).sum / 2 := by
  dsimp only
  have h := parity_mod (xs.map fun i => w[i]!)
  simp only [invertedParityRow] at bounds
  rw [invertedParityRow, PositiveConeGram.Gates.Srel.linear_row_iff,
    PositiveConeGram.Gates.Srel.linear_iff, and_iff_right bounds, List.toList_toArray, input_eval]
  simp only [evalTermsInt, negativeDigits_eval w p 1 (by omega)]
  cases e : (xs.map fun i => w[i]!).foldr Bool.xor false <;> rw [e] at h <;>
    cases er : w[r]! <;> simp [er, one] at h ⊢ <;> omega

/-- A fused ADD/SUB tree has a single carry between the 32-bit limbs.
The second equation consumes exactly the first one's quotient. -/
theorem chained_add_sub (t : AddTree 64) (lo hi carry out : Nat)
    (low : lo < 2^32) (high : hi < 2^32)
    (first : let x := t.collect false
             (x.1.map (· % 2^32)).sum + x.2 = lo + 2^32 * carry)
    (last : ((t.collect false).1.map (· / 2^32)).sum + carry = hi + 2^32 * out) :
    t.eval.toNat = lo + 2^32 * hi := by
  have limbs (xs : List Nat) :
      xs.sum = (xs.map (· % 2^32)).sum + 2^32 * (xs.map (· / 2^32)).sum := by
    induction xs with
    | nil => rfl
    | cons a as ih =>
      simp only [List.map_cons, List.sum_cons]
      omega
  have h := congrArg BitVec.toNat (collect_add_tree t false)
  simp only [BitVec.toNat_ofNat, Bool.false_eq_true, ↓reduceIte] at h
  dsimp only at first
  have := limbs (t.collect false).1
  omega

/-- One limb of a packed ADD/SUB. The wiring condition identifies just
the signed source columns, independently of all output and carry bits. -/
structure Limb (w : Array Bool) (cin cout : List Wire) (xs : List Column)
    (inputs : List Nat) : Prop where
  width : xs.length = 32
  sources : columnValue w xs = (inputs.sum : Int)
  bounds : ∀ x ∈ windowColumns cin xs cout, x.1 ≤ Weighted.MAX_SHIFT ∧
    ∀ t ∈ x.2, t.1 < 2^24 ∧ t.1 < w.size
  row : checkRow w ⟨(Weighted.packColumns (windowColumns cin xs cout)).toArray,.weighted⟩ = true

def limbValue (w : Array Bool) (xs : List Column) :=
  countValue (readWord w (xs.map Prod.snd))

theorem Limb.exact {w : Array Bool} {a b : List Wire} {xs : List Column} {inputs : List Nat}
    (h : Limb w a b xs inputs) (zero : w[0]! = false) :
    limbValue w xs < 2^32 ∧
    inputs.sum + countValue (readWord w a) =
      limbValue w xs + 2^32 * countValue (readWord w b) := by
  have eq := (check_window_eq w a b xs zero h.bounds).mp h.row
  rw [h.width,h.sources] at eq
  have lo := digits_lt (readWord w (xs.map Prod.snd))
  simp only [readWord, List.length_map, h.width] at lo
  unfold limbValue
  exact ⟨lo,by omega⟩

/-- Decode both actual weighted rows with one shared middle carry.
Even with a complemented input at every negative leaf, all legal arities
fit the count plane and both rows have folded headroom. -/
theorem checked_add_sub (t : AddTree 64) (w : Array Bool) (zero : w[0]! = false)
    (cin mid cout : List Wire) (lo hi : List Column) (k m K : Nat)
    (arity : k = (t.collect false).1.length) (hk : 2 ≤ k ∧ k ≤ 16)
    (width : m = (k-1).log2 + 1) (hK : K ≤ 1024)
    (carry : countValue (readWord w cin) = (t.collect false).2)
    (low : Limb w cin mid lo ((t.collect false).1.map (· % 2^32)))
    (high : Limb w mid cout hi ((t.collect false).1.map (· / 2^32))) :
    t.eval.toNat = limbValue w lo + 2^32 * limbValue w hi ∧
    (t.collect false).1.length ≤ 2^m ∧ k + (2^m - 1) ≤ 31 ∧
    windowNorm 32 k m * (127*K) < p60 / 2 := by
  obtain ⟨cap,hm,count,_⟩ := column_capacity k m 0 0 hk width (by omega) (by omega)
  obtain ⟨hl,e⟩ := low.exact zero
  obtain ⟨hh,f⟩ := high.exact zero
  rw [carry] at e
  exact ⟨chained_add_sub t _ _ _ _ hl hh e f, arity ▸ cap, count,
    multi_add_folded_headroom_ok _ _ _ _ (by decide) hk.2 hm hK⟩

/-- Active-bit demand for arithmetic, bitwise operations and bitwise mux.
The selector is another bit mask. Shifts and addressing require their own
backwards demand and cannot silently be treated as low-bit operations. -/
inductive Consumer where
  | input (i : Nat)
  | add (a b : Consumer)
  | sub (a b : Consumer)
  | xor (a b : Consumer)
  | and (a b : Consumer)
  | or (a b : Consumer)
  | inv (a : Consumer)
  | mux (mask a b : Consumer)

def Consumer.eval (v : Nat → BitVec 64) : Consumer → BitVec 64
  | .input i => v i
  | .add a b => a.eval v + b.eval v
  | .sub a b => a.eval v - b.eval v
  | .xor a b => a.eval v ^^^ b.eval v
  | .and a b => a.eval v &&& b.eval v
  | .or a b => a.eval v ||| b.eval v
  | .inv a => ~~~a.eval v
  | .mux m a b => (m.eval v &&& a.eval v) ||| (~~~m.eval v &&& b.eval v)

theorem Consumer.demand {d : Nat} (hd : d ≤ 64) (v w : Nat → BitVec 64)
    (eq : ∀ i, (v i).setWidth d = (w i).setWidth d) (c : Consumer) :
    (c.eval v).setWidth d = (c.eval w).setWidth d := by
  induction c <;> simp only [Consumer.eval, BitVec.sub_eq_add_neg, BitVec.neg_eq_not_add,
    BitVec.setWidth_add _ _ hd, BitVec.setWidth_xor, BitVec.setWidth_and,
    BitVec.setWidth_or, BitVec.setWidth_not hd, *]

theorem truncate_producers (v : Nat → BitVec 64) (stop : Nat → Nat)
    (c : Consumer) {d : Nat} (hd : d ≤ 64) (live : ∀ i, d ≤ stop i) :
    (c.eval (fun i => ((v i).setWidth (stop i)).setWidth 64)).toNat % 2^d =
    (c.eval v).toNat % 2^d := by
  rw [← BitVec.toNat_setWidth, ← BitVec.toNat_setWidth]
  apply congrArg BitVec.toNat
  apply Consumer.demand hd
  intro i
  have := live i
  rw [BitVec.setWidth_setWidth (by omega), BitVec.setWidth_setWidth (by omega)]

end Spliff.Srel.SsaFusion
