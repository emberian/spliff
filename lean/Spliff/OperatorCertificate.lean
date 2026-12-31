import Spliff.TerminalBudget

/-!
# Exact integer operator certificate

For the negacyclic convolution matrix M of a decoded lift, test whether
cap² I − MᵀM is positive semidefinite. The test covers singular matrices
and accepts equality. Each positive pivot uses an integer Schur complement.
Division by the preceding pivot keeps the numbers small and is used only
when exact. The checker needs neither floating point nor a witness on the
wire. It is a separate test from the rounded Q30 frequency comparison.
-/

namespace Spliff.TerminalBridge.OperatorCertificate

open Spliff.UnifiedProtocol Spliff.SingleRingZeroBridge
open PositiveConeGram.Gates (mul_self_nonneg)
open PositiveConeGram.SchwartzZippel Lean.Grind

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 600000

abbrev Matrix (n : Nat) := Fin n → Fin n → Int

variable {n m : Nat}

private def sum : {n : Nat} → (Fin n → Int) → Int
  | 0, _ => 0
  | _ + 1, f => f 0 + sum (fun i => f i.succ)

private theorem sum_list (f : Fin n → Int) : sum f = ((List.finRange n).map f).sum := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [sum, ih, List.finRange_succ, List.map_cons, List.map_map, List.sum_cons]; rfl

private theorem add (f g : Fin n → Int) :
    sum (fun i => f i + g i) = sum f + sum g := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [sum, ih]; omega

private theorem sub (f g : Fin n → Int) :
    sum (fun i => f i - g i) = sum f - sum g := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [sum, ih]; omega

private theorem mul (a : Int) (f : Fin n → Int) :
    sum (fun i => a * f i) = a * sum f := by
  induction n with
  | zero => simp [sum]
  | succ n ih => rw [sum, ih, sum, Int.mul_add]

private theorem mul' (f : Fin n → Int) (a : Int) :
    sum (fun i => f i * a) = sum f * a := by
  simp only [Int.mul_comm _ a, mul]

private theorem zero_sum : sum (fun _ : Fin n => (0 : Int)) = 0 := by
  induction n with
  | zero => rfl
  | succ n ih => rw [sum, ih]; rfl

private theorem swap (f : Fin n → Fin m → Int) :
    sum (fun i => sum (f i)) = sum (fun j => sum (fun i => f i j)) := by
  induction n with
  | zero => simp only [sum, zero_sum]
  | succ n ih => simp only [sum, add, ih]

private theorem single (j : Fin n) (f : Fin n → Int) :
    sum (fun i => if i = j then f i else 0) = f j := by
  induction n with
  | zero => exact Fin.elim0 j
  | succ n ih =>
    cases j using Fin.cases with
    | zero =>
      have ne (i : Fin n) : i.succ ≠ 0 := fun h => Nat.succ_ne_zero _ (congrArg Fin.val h)
      simp [sum, ne, zero_sum]
    | succ j =>
      have ne : (0 : Fin (n+1)) ≠ j.succ := fun h => Nat.succ_ne_zero _ (congrArg Fin.val h.symm)
      simp only [sum, ne, ↓reduceIte, Fin.succ_inj, Int.zero_add]
      exact ih j (fun i => f i.succ)

private def dot (a x : Fin n → Int) := sum (fun i => a i * x i)

private def form (M : Matrix n) (x : Fin n → Int) := sum (fun i => dot (M i) x * x i)

def PSD (M : Matrix n) := ∀ x, 0 ≤ form M x
def Symmetric (M : Matrix n) := ∀ i j, M i j = M j i

private theorem form_sub (M N : Matrix n) (x : Fin n → Int) :
    form (fun i j => M i j - N i j) x = form M x - form N x := by
  simp only [form, dot, Int.sub_mul, sub]

private theorem form_mul (a : Int) (M : Matrix n) (x : Fin n → Int) :
    form (fun i j => a * M i j) x = a * form M x := by
  simp only [form, dot, Int.mul_assoc, mul]

private theorem dot_scale (a : Int) (u x : Fin n → Int) :
    dot u (fun i => a * x i) = a * dot u x := by
  unfold dot
  simp only [Int.mul_left_comm _ a, mul]

private theorem form_scale (a : Int) (M : Matrix n) (x : Fin n → Int) :
    form M (fun i => a * x i) = a * a * form M x := by
  unfold form
  simp only [dot_scale]
  rw [← mul]
  apply congrArg sum
  funext i
  ac_rfl

private theorem outer (a x : Fin n → Int) :
    form (fun i j => a i * a j) x = dot a x * dot a x := by
  unfold form dot
  have eq (i : Fin n) : sum (fun j => a i * a j * x j) * x i =
      (a i * x i) * sum (fun j => a j * x j) := by
    simp only [Int.mul_assoc, mul]
    ac_rfl
  simp only [eq, mul']

private def row (M : Matrix (n+1)) (i : Fin n) := M 0 i.succ
private def tail (M : Matrix (n+1)) (i j : Fin n) := M i.succ j.succ

private def cons (t : Int) (x : Fin n → Int) : Fin (n+1) → Int :=
  Fin.cases (motive := fun _ => Int) t x

private theorem cons_zero (t : Int) (x : Fin n → Int) : cons t x 0 = t := rfl

private theorem cons_succ (t : Int) (x : Fin n → Int) (i : Fin n) :
    cons t x i.succ = x i := rfl

private theorem form_split (M : Matrix (n+1)) (h : Symmetric M)
    (t : Int) (x : Fin n → Int) :
    form M (cons t x) =
      M 0 0 * t * t + 2 * t * dot (row M) x + form (tail M) x := by
  have sym (i : Fin n) : M i.succ 0 = M 0 i.succ := h _ _
  have eq (i : Fin n) : M 0 i.succ * t * x i = t * (M 0 i.succ * x i) := by ac_rfl
  simp only [form, dot, sum, cons_zero, cons_succ, Int.add_mul, add,
    sym, eq, mul, row, tail]
  grind only

private theorem psd_split (M : Matrix (n+1)) (h : Symmetric M) :
    PSD M ↔ ∀ t (x : Fin n → Int),
      0 ≤ M 0 0 * t * t + 2 * t * dot (row M) x + form (tail M) x := by
  constructor
  · intro ok t x
    rw [← form_split M h]
    exact ok _
  · intro ok y
    have e : y = cons (y 0) (fun i => y i.succ) := by
      funext i
      cases i using Fin.cases <;> rfl
    rw [e, form_split M h]
    exact ok _ _

private theorem pivot_nonneg (M : Matrix (n+1)) (h : Symmetric M) (ok : PSD M) :
    0 ≤ M 0 0 := by
  have test := (psd_split M h).mp ok 1 (fun _ => 0)
  simpa [form, dot, zero_sum] using test

private theorem linear_zero (b q : Int) (h : ∀ t : Int, 0 ≤ 2 * t * b + q) : b = 0 := by
  have qpos : 0 ≤ q := by simpa using h 0
  have aux := h (-((q+1) * b))
  have e : 2 * -((q+1) * b) * b = -(2 * ((q+1) * (b*b))) := by grind only
  rw [e] at aux
  by_cases hz : b = 0
  · exact hz
  have pos : 1 ≤ b*b := by
    have := mul_self_nonneg b
    have ne := Int.mul_ne_zero hz hz
    omega
  have := Int.mul_le_mul_of_nonneg_left pos (show 0 ≤ q+1 by omega)
  omega

private theorem zero_pivot (M : Matrix (n+1)) (h : Symmetric M) (z : M 0 0 = 0) :
    PSD M ↔ (∀ i, row M i = 0) ∧ PSD (tail M) := by
  rw [psd_split M h]
  simp only [z, Int.zero_mul, Int.zero_add]
  constructor
  · intro ok
    refine ⟨fun j => ?_, fun x => by simpa using ok 0 x⟩
    let x (i : Fin n) : Int := if i = j then 1 else 0
    have eq : dot (row M) x = row M j := by
      unfold dot x
      rw [← single j (row M)]
      apply congrArg sum
      funext i
      split <;> simp
    rw [← eq]
    exact linear_zero _ _ (fun t => ok t x)
  · rintro ⟨hz, ht⟩ t x
    simpa [dot, hz, zero_sum] using ht x

private def schur (M : Matrix (n+1)) : Matrix n :=
  fun i j => M 0 0 * tail M i j - row M i * row M j

private theorem positive_pivot (M : Matrix (n+1)) (h : Symmetric M) (pos : 0 < M 0 0) :
    PSD M ↔ PSD (schur M) := by
  rw [psd_split M h]
  have eq (x : Fin n → Int) : form (schur M) x =
      M 0 0 * form (tail M) x - dot (row M) x * dot (row M) x := by
    unfold schur
    rw [form_sub, form_mul, outer]
  constructor
  · intro ok x
    have aux := ok (-(dot (row M) x)) (fun i => M 0 0 * x i)
    rw [dot_scale, form_scale] at aux
    rw [eq]
    apply Int.nonneg_of_mul_nonneg_right _ pos
    grind only
  · intro ok t x
    have test := ok x
    rw [eq] at test
    have sq := mul_self_nonneg (M 0 0 * t + dot (row M) x)
    apply Int.nonneg_of_mul_nonneg_right _ pos
    grind only

/-- Cache each entry before descending, so an evaluation does not
recompute the previous stages at each matrix access. -/
-- Force materialization at every pivot, including under Lean's interpreter.
-- Returning a function here can move construction underneath its two arguments.
private abbrev Dense (n : Nat) := Vector (Vector Int n) n
private def store (M : Matrix n) : Dense n :=
  Vector.ofFn fun i => Vector.ofFn fun j => M i j

private def view (a : Dense n) : Matrix n := fun i j => a[i.val][j.val]

private theorem store_eq (M : Matrix n) : view (store M) = M := by
  funext i j
  simp [view,store]

/-- Exact positive rescaling. If a candidate divisor is unsuitable
the unscaled matrix is valid for the same test. -/
private def rescale (d : Int) (M : Matrix n) : Matrix n :=
  if 0 < d ∧ ∀ i j, d * (M i j / d) = M i j then (fun i j => M i j / d)
  else M

private theorem rescale_spec (d : Int) (M : Matrix n) (h : Symmetric M) :
    Symmetric (rescale d M) ∧ (PSD (rescale d M) ↔ PSD M) := by
  unfold rescale
  split
  · next test =>
    refine ⟨fun i j => congrArg (· / d) (h i j), ?_⟩
    let N : Matrix n := fun i j => M i j / d
    have e : (fun i j => d * N i j) = M := funext fun i => funext fun j => test.2 i j
    have eq (x) : d * form N x = form M x := (form_mul d N x).symm.trans
      (congrArg (fun L => form L x) e)
    constructor
    · intro ok x
      rw [← eq]
      exact Int.mul_nonneg (Int.le_of_lt test.1) (ok x)
    · intro ok x
      exact Int.nonneg_of_mul_nonneg_right ((eq x).symm ▸ ok x : 0 ≤ d * form N x) test.1
  · exact ⟨h, Iff.rfl⟩

-- Choose the divisor once per matrix. Building "store (rescale d M)"
-- directly makes the interpreter repeat the divisibility scan per cell.
private def reduced (d : Int) (a : Dense n) : Dense n :=
  if 0 < d ∧ ∀ i j, d * (view a i j / d) = view a i j then
    store (fun i j => view a i j / d)
  else a

private theorem reduced_eq (M : Matrix n) (d : Int) :
    reduced d (store M) = store (rescale d M) := by
  unfold reduced rescale
  simp only [store_eq]
  split <;> rfl

private def runTest : {n : Nat} → Dense n → Int → Bool
  | 0, _, _ => true
  | _+1, a, d =>
    let M := view a
    if M 0 0 < 0 then false
    else if M 0 0 = 0 then
      decide (∀ i, row M i = 0) && runTest (store (tail M)) d
    else runTest (reduced d (store (schur M))) (M 0 0)

private def test (M : Matrix n) (d : Int) := runTest (store M) d

private theorem test_iff (M : Matrix n) (d : Int) (h : Symmetric M) :
    test M d = true ↔ PSD M := by
  induction n generalizing d with
  | zero =>
    exact ⟨fun _ _ => Int.le_refl 0, fun _ => rfl⟩
  | succ n ih =>
    rw [test,runTest]
    simp only [store_eq]
    split
    · next neg =>
      exact ⟨by simp, fun ok => absurd (pivot_nonneg M h ok) (by omega)⟩
    · next nn =>
      split
      · next z =>
        rw [Bool.and_eq_true, decide_eq_true_eq]
        change _ ∧ test (tail M) d = true ↔ _
        rw [ih (tail M) d (fun i j => h i.succ j.succ),
          zero_pivot M h z]
      · next nz =>
        have sym : Symmetric (schur M) := by
          intro i j
          unfold schur tail
          rw [h i.succ j.succ, Int.mul_comm (row M i) (row M j)]
        obtain ⟨hs, eq⟩ := rescale_spec d (schur M) sym
        rw [reduced_eq]
        change test (rescale d (schur M)) (M 0 0) = true ↔ _
        rw [ih _ _ hs, eq, positive_pivot M h (by omega)]

private def gram (M : Matrix n) : Matrix n := fun i j => sum fun k => M k i * M k j

private theorem gram_form (M : Matrix n) (x : Fin n → Int) :
    form (gram M) x = sum (fun k => dot (M k) x * dot (M k) x) := by
  have linear (N : Fin n → Matrix n) (i : Fin n) :
      dot (fun j => sum (fun k => N k i j)) x * x i =
        sum (fun k => dot (N k i) x * x i) := by
    unfold dot
    simp only [← mul']
    rw [swap (fun j k => N k i j * x j * x i)]
  let N : Fin n → Matrix n := fun k i j => M k i * M k j
  change form (fun i j => sum (fun k => N k i j)) x = _
  unfold form
  simp only [linear N]
  rw [swap (fun i k => dot (N k i) x * x i)]
  exact congrArg sum (funext fun k => outer (M k) x)

private def diag (n : Nat) : Matrix n := fun i j => if j = i then 1 else 0

private theorem diag_form (x : Fin n → Int) :
    form (diag n) x = sum (fun i => x i * x i) := by
  have eq (i : Fin n) : dot (diag n i) x = x i := by
    unfold dot diag
    rw [← single i x]
    apply congrArg sum
    funext j
    split <;> simp
  simp only [form, eq]

private def slack (M : Matrix n) (cap : Nat) : Matrix n :=
  fun i j => (cap : Int) * cap * diag n i j - gram M i j

private theorem slack_symmetric (M : Matrix n) (cap : Nat) : Symmetric (slack M cap) := by
  intro i j
  unfold slack diag gram
  simp only [eq_comm (a := j) (b := i)]
  have e : (fun k => M k i * M k j) = fun k => M k j * M k i :=
    funext fun _ => Int.mul_comm _ _
  rw [e]

private theorem slack_form (M : Matrix n) (cap : Nat) (x : Fin n → Int) :
    form (slack M cap) x =
      (cap : Int) * cap * sum (fun i => x i * x i) -
        sum (fun k => dot (M k) x * dot (M k) x) := by
  unfold slack
  rw [form_sub, form_mul, diag_form, gram_form]

/-- Coefficient matrix for multiplication modulo X⁶⁴ + 1. -/
private def index (k i : Fin 64) : Fin 64 :=
  ⟨(if i.val ≤ k.val then k.val - i.val else k.val + 64 - i.val) % 64,
    Nat.mod_lt _ (by decide)⟩

private def convolution (c : PM.Poly) : Matrix 64 :=
  fun k i => if i.val ≤ k.val then c (index k i) else -c (index k i)

private theorem perm (f : Fin n → Int) (g : Fin n → Fin n) (h : ∀ i, g (g i) = i) :
    sum f = sum (fun i => f (g i)) := by
  have inj : ∀ i j, g i = g j → i = j := by
    intro i j hij
    simpa only [h] using congrArg g hij
  have nd : ((List.finRange n).map g).Nodup := by
    rw [List.Nodup, List.pairwise_map]
    exact (List.nodup_finRange n).imp fun {i j} ne eq => ne (inj i j eq)
  have pe : List.Perm ((List.finRange n).map g) (List.finRange n) := by
    apply (List.perm_ext_iff_of_nodup nd (List.nodup_finRange n)).mpr
    intro i
    exact ⟨fun _ => List.mem_finRange i, fun _ =>
      List.mem_map.mpr ⟨g i, List.mem_finRange _, h i⟩⟩
  have eq {a b : List Int} (hp : a.Perm b) : a.sum = b.sum := by
    induction hp with
    | nil => rfl
    | cons _ _ ih => simp [ih]
    | swap => simp; omega
    | trans _ _ ih₁ ih₂ => exact ih₁.trans ih₂
  have hp := eq (pe.map f)
  rw [List.map_map] at hp
  rw [sum_list, sum_list]
  exact hp.symm

private theorem sumR_eq (f : Nat → Int) (r : Nat) :
    sumR r f = sum (fun i : Fin r => f i.val) := by
  have aux (m : Nat) : sumR m f = ((List.finRange m).map fun i => f i.val).sum := by
    induction m with
    | zero => rfl
    | succ m ih =>
      rw [sumR, ih, List.finRange_succ_last, List.map_append, List.sum_append, List.map_map,
        List.map_singleton, List.sum_singleton]; rfl
  rw [sum_list, aux]

private theorem convolution_dot (c x : PM.Poly) (k : Fin 64) :
    dot (convolution c k) x = mulPoly64Int c x k := by
  have inv (i : Fin 64) : index k (index k i) = i := by
    apply Fin.ext
    dsimp only [index]
    split <;> split <;> omega
  have side (i : Fin 64) : (index k i).val ≤ k.val ↔ i.val ≤ k.val := by
    unfold index
    split <;> simp only <;> omega
  unfold dot mulPoly64Int
  rw [perm _ (index k) inv, sumR_eq]
  apply congrArg sum
  funext i
  have hi : (⟨i.val % 64, Nat.mod_lt _ (by decide)⟩ : Fin 64) = i :=
    Fin.ext (Nat.mod_eq_of_lt i.isLt)
  simp only [convolution, inv, side, hi]
  split <;> simp [index, *, Int.neg_mul]

private theorem sq (x : PM.Poly) : sum (fun i => x i * x i) = (ringSq64 x : Int) := by
  rw [sum_list, ringSq64]
  have entry (a : Int) : a * a = ((a.natAbs * a.natAbs : Nat) : Int) := by
    cases a with
    | ofNat n => simp [Int.natAbs]
    | negSucc n =>
      simp only [Int.natAbs, Int.negSucc_eq, Int.natCast_mul]
      grind only
  generalize List.finRange 64 = l
  induction l with
  | nil => rfl
  | cons i l ih =>
    simp only [List.map_cons, List.sum_cons, Int.natCast_add, ih]
    rw [entry]

/-- Executable integer gate on the 64 decoded coefficients. -/
def check (c : PM.Poly) (cap : Nat) : Bool :=
  test (slack (view (store (convolution c))) cap) 1

theorem check_iff (c : PM.Poly) (cap : Nat) : check c cap = true ↔ OperatorBound c cap := by
  unfold check
  rw [store_eq, test_iff _ _ (slack_symmetric _ _)]
  unfold PSD OperatorBound
  apply forall_congr'
  intro x
  rw [slack_form, sq]
  simp only [convolution_dot, sq, Int.sub_nonneg, ← Int.natCast_mul, Int.ofNat_le]

open Spliff.FastHidingPcs Spliff.ConfidenceTheorems Spliff.PaperProofs

/-- The two finite checks discharge the operator hypotheses in the
receipt budget. The alternative opening still needs its own norm bound. -/
theorem binding (r : V03.Receipt) {width : Nat}
    {A : Fin (receiptSpec r).rank → Fin width → R60}
    {T : Fin (receiptSpec r).rank → R60}
    (p : Pair A T (receiptSpec r).riceK) (size : width ≤ V03.terminalWidth)
    (left : check p.left.c (receiptSpec r).cOp = true)
    (right : check p.right.c (receiptSpec r).cOp = true) :
    let s := receiptSpec r
    let B := LogUp.responseBound width s.rank s.riceK
    let tight := collisionBudget B (2 * s.cOp) B
    let allowance := (8 * s.cOp) * (8 * s.cOp) * B
    p.Binding B tight ∧ tight ≤ allowance ∧ allowance < (P60 / 2) * (P60 / 2) := by
  obtain ⟨_, _, bind, bounds⟩ := receipt_binding r p size
  exact ⟨bind ((check_iff ..).mp left) ((check_iff ..).mp right), bounds⟩

/-- The shared high-bin example has two nonzero challenges. Both meet
the compact cap. The same proof covers every cap of at least 64. -/
theorem example_pair (cap : Nat) (size : 64 ≤ cap) :
    check Example.pair.left.c cap = true ∧ check Example.pair.right.c cap = true := by
  have mono (c : PM.Poly) (h : ∀ i, (c i).natAbs ≤ 1) : check c cap = true := by
    apply (check_iff ..).mpr
    intro x
    exact Nat.le_trans (OperatorBound.of_coeff h x)
      (Nat.mul_le_mul_right _ (Nat.mul_le_mul size size))
  exact ⟨mono _ (fun _ => by change (1 : Int).natAbs ≤ 1; decide),
    mono _ (fun _ => by change (-1 : Int).natAbs ≤ 1; decide)⟩

end Spliff.TerminalBridge.OperatorCertificate
