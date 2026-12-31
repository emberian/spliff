import Spliff.ProjectionCodec

/-!
# Joint honest failure at the stepped layer capacities

One joint experiment, with correlated coordinates and history-dependent
fold inputs. Each reached prefix uses its own conditional coin list.
The initial digit layer may have 65,536 blocks. Packing the next layer
puts every subsequent fold inside the 16,384-block Chernoff estimate.

The terminal calculation charges unrecoverable errors separately from
retries. The fixed-point error and post-transition check rates are inputs.
-/

namespace Spliff.JointCompletion

open Spliff.ConfidenceTheorems Spliff.TensorCompleteness Spliff.ProjectionCodec
open Spliff.FastHidingPcs Spliff.FastHidingPcs.Stepped
open Spliff.CompletenessProofs Spliff.CompletenessProofs.QuinaryFold
open PositiveConeGram.SchwartzZippel
open Lean.Grind
set_option autoImplicit false
set_option maxHeartbeats 800000

variable {Ω : Type}

def blocks (size : Nat) := (size + scheduledWidth size - 1) / scheduledWidth size

theorem block_caps {size : Nat} (cap : size ≤ MAX_BLOCKS_STEPPED * R_BLK_STEPPED) :
    scheduledWidth size ≤ 8192 ∧ blocks size ≤ 65536 ∧
    (blocks size ≤ 16384 ↔ size ≤ 2^27) := by
  obtain ⟨_,w,b⟩ := schedule_bounds (Nat.le_refl _) cap
  refine ⟨w,b,?_⟩
  unfold blocks scheduledWidth R_BLK_STEPPED
  repeat' split
  all_goals omega

private theorem rounded {n : Nat} (pos : 0 < n) : n.nextPowerOfTwo < 2*n := by
  obtain ⟨d,hd⟩ := Nat.isPowerOfTwo_nextPowerOfTwo n
  cases d with
  | zero => rw [hd]; omega
  | succ d =>
    by_cases h : n ≤ 2^d
    · have e := Nat.nextPowerOfTwo_le h ⟨d,rfl⟩
      have := Nat.pow_pos (n:=d) (show 0 < 2 by decide)
      rw [hd, Nat.pow_succ] at e
      omega
    · rw [hd, Nat.pow_succ]; omega

/-- Alignment charge for aligned_tree_levels, including the blind and
mask rings of its last level. Tree block widths are at least 256. -/
inductive Tree : Nat → Nat → Prop
  | top {n pads : Nat} (small : n ≤ 1024) (extra : pads ≤ 48) :
      Tree n (n + pads + 51).nextPowerOfTwo
  | node {n width rest : Nat} (large : 1024 < n) (wide : 256 ≤ width)
      (child : Tree (48 * ((n + width - 1) / width).nextPowerOfTwo) rest) :
      Tree n (n.nextPowerOfTwo + rest)

theorem Tree.bound {n charge : Nat} (tree : Tree n charge) : 2*charge ≤ 7*n+4096 := by
  induction tree with
  | top small extra =>
    have b : Nat.nextPowerOfTwo _ ≤ 2048 :=
      Nat.nextPowerOfTwo_le (Nat.le_trans (Nat.add_le_add_right
        (Nat.add_le_add small extra) 51) (by decide)) ⟨11,rfl⟩
    omega
  | @node n width rest large wide child ih =>
    have hn := rounded (n:=n) (by omega)
    have q : (n + width - 1) / width ≤ (n + 255) / 256 := by
      apply Nat.le_of_lt_succ
      rw [Nat.div_lt_iff_lt_mul (by omega), Nat.succ_mul]
      have := Nat.mul_le_mul_left ((n+255)/256) wide
      omega
    have h : 0 < (n + width - 1) / width := (Nat.div_pos (by omega) (by omega))
    have := rounded h
    omega

/-- Layout interface for a successful Layer::new step. Alignment gaps
can only decrease the sum of the independently rounded segment sizes.
The compact case stores both tops at their actual lengths. -/
inductive Packed : Nat → Nat → Prop
  | compact {size data pads : Nat} (few : blocks size ≤ 128) (extra : pads ≤ 48)
      (fit : data ≤ scheduledWidth size + 2*32 +
          (48 * blocks size + pads + 51) + (16 * blocks size + 51)) : Packed size data
  | large {size data t z : Nat}
      (images : Tree (48 * (blocks size).nextPowerOfTwo) t)
      (partials : Tree (16 * (blocks size).nextPowerOfTwo) z)
      (fit : data ≤ scheduledWidth size + t + z + 2*32) : Packed size data

/-- Shape::new adds two wide masks per variable at four masks/ring.
The logical input cap is 2^26, hence at most 32 variables. -/
def expanded (data : Nat) := 8 * (data + (2*(6 + data.nextPowerOfTwo.log2)+3)/4)

theorem next_small {size data : Nat} (cap : size ≤ MAX_BLOCKS_STEPPED * R_BLK_STEPPED)
    (step : Packed size data) : expanded data ≤ 2^27 := by
  obtain ⟨width,upper,_⟩ := block_caps cap
  have budget : data ≤ 2^24 - 16 := by
    cases step with
    | compact few extra fit => omega
    | large images partials fit =>
      have mp : (blocks size).nextPowerOfTwo ≤ 65536 := Nat.nextPowerOfTwo_le upper ⟨16,rfl⟩
      have := images.bound
      have := partials.bound
      omega
  have hi : data.nextPowerOfTwo ≤ 2^26 := Nat.nextPowerOfTwo_le (by omega) ⟨26,rfl⟩
  have lo : data.nextPowerOfTwo ≠ 0 := by
    obtain ⟨k,h⟩ := Nat.isPowerOfTwo_nextPowerOfTwo data
    rw [h]; exact Nat.ne_of_gt (Nat.pow_pos (by decide))
  have log := (Nat.log2_lt lo (k:=27)).mpr (by omega)
  unfold expanded
  omega

/-- Shape::masks charges degree nine in the first round, five
thereafter and one endpoint. Four wide masks share one ring. -/
theorem top_masks {size : Nat} (cap : size ≤ MAX_BLOCKS_STEPPED * R_BLK_STEPPED) :
    let rounds := 6 + size.nextPowerOfTwo.log2
    (9 + (rounds-1)*5 + 1 + 3) / 4 ≤ 45 := by
  have hi : size.nextPowerOfTwo ≤ 2^29 := Nat.nextPowerOfTwo_le cap ⟨29,rfl⟩
  have lo : size.nextPowerOfTwo ≠ 0 := by
    obtain ⟨k,h⟩ := Nat.isPowerOfTwo_nextPowerOfTwo size
    rw [h]; exact Nat.ne_of_gt (Nat.pow_pos (by decide))
  have := (Nat.log2_lt lo (k:=30)).mpr (by omega)
  dsimp only
  omega

/-! ## Narrowing one layer -/

private theorem sums_pos (bs : List (List Int)) (x : Int)
    (hw : ∀ ws ∈ bs, ws.length = 64) : 0 < (sums bs x).length := by
  have count (ws : List Int) (z : Int) : (draws ws z).length = 5^ws.length := by
    induction ws generalizing z with
    | nil => rfl
    | cons w ws ih => simp only [draws, List.length_append, ih, List.length_cons, Nat.pow_succ]; omega
  induction bs generalizing x with
  | nil => simp [sums]
  | cons ws bs ih =>
    have h := List.le_length_erase (l:=draws ws x) (a:=x)
    rw [count, hw ws (.head _)] at h
    rw [sums]
    cases e : (draws ws x).erase x with
    | nil => rw [e, List.length_nil] at h; omega
    | cons y ys =>
      rw [List.flatMap_cons,List.length_append]
      have := ih y (fun u hu => hw u (.tail _ hu))
      omega

private theorem union_count (coins : List Ω) (p : Nat → Ω → Bool) (n den : Nat)
    (h : ∀ i, i < n → coins.countP (p i) * den ≤ coins.length) :
    coins.countP (fun x => (List.range n).any (fun i => p i x)) * den ≤ n * coins.length := by
  induction n with
  | zero => simp
  | succ n ih =>
    have add (f g : Ω → Bool) : coins.countP (fun x => f x || g x) ≤
        coins.countP f + coins.countP g := by
      clear h ih
      induction coins with
      | nil => simp
      | cons x xs tail => cases e : f x <;> cases q : g x <;> simp [e,q] <;> omega
    simp only [List.range_succ,List.any_append,List.any_cons,List.any_nil,Bool.or_false]
    apply Nat.le_trans (Nat.mul_le_mul_right _ (add _ _))
    rw [Nat.add_mul,Nat.succ_mul]
    exact Nat.add_le_add (ih (fun i hi => h i (by omega))) (h n (by omega))

/-- Charge the actual i16 conversion. The symmetric tail used to
majorize it also includes the accepted value -32768. -/
def overflow (n : Nat) (value : Nat → Ω → Int) (x : Ω) :=
  (List.range n).any fun i => decide (value i x < -32768 ∨ 32768 ≤ value i x)

def divisor (size : Nat) := if size ≤ 2^27 then 2^72 else 8

theorem narrowing (size : Nat) (cap : size ≤ MAX_BLOCKS_STEPPED * R_BLK_STEPPED)
    (coins : List Ω) (weights : Nat → List (List Int)) (value : Nat → Ω → Int)
    (count : ∀ i, i < scheduledWidth size * 64 → (weights i).length = blocks size)
    (digits : ∀ i, i < scheduledWidth size * 64 →
      ∀ ws ∈ weights i, ws.length = 64 ∧ ∀ w ∈ ws, Int.natAbs w ≤ 2)
    (law : ∀ i, i < scheduledWidth size * 64 → ∀ test : Int → Bool,
      coins.countP (fun x => test (value i x)) * (sums (weights i) 0).length =
        (sums (weights i) 0).countP test * coins.length) :
    coins.countP (overflow (scheduledWidth size * 64) value) * divisor size ≤ coins.length := by
  let n := scheduledWidth size * 64
  let bad := fun i x => decide (32768 ≤ (value i x).natAbs)
  have dom : coins.countP (overflow n value) ≤
      coins.countP (fun x => (List.range n).any fun i => bad i x) := by
    apply List.countP_mono_left
    intro x _ hit
    obtain ⟨i,hi,h⟩ := List.any_eq_true.mp hit
    exact List.any_eq_true.mpr ⟨i,hi, _root_.decide_eq_true (by have := _root_.of_decide_eq_true h; omega)⟩
  apply Nat.le_trans (Nat.mul_le_mul_right _ dom)
  obtain ⟨width,upper,small⟩ := block_caps cap
  have hn : n ≤ 524288 := by unfold n; omega
  unfold divisor
  split
  next h =>
    apply stepped_narrowing_bound coins n hn weights value _ digits law
    exact fun i hi => (count i hi).symm ▸ small.mpr h
  next =>
    have single (i : Nat) (hi : i < n) : coins.countP (bad i) * 2^22 ≤ coins.length := by
      have tail := (fast_pcs_65536_blocks_8sigma_and_msis_certified (weights i)
        (by rw [count i hi]; exact upper) (digits i hi)).2.2.1
      have pos := sums_pos (weights i) 0 (fun ws h => (digits i hi ws h).1)
      apply Nat.le_of_mul_le_mul_right _ pos
      unfold bad
      rw [Nat.mul_right_comm, law i hi (fun z => decide (32768 ≤ z.natAbs)),
        Nat.mul_right_comm, Nat.mul_comm coins.length]
      exact Nat.mul_le_mul_right _ tail
    have union := union_count coins bad n (2^22) single
    have := Nat.mul_le_mul_right coins.length hn
    omega

/-! ## Adaptive tower of folds -/

def prob (μ : LinExpect Ω) (f : Ω → Bool) := μ.E fun x => ind (f x)

private theorem union (μ : LinExpect Ω) (a b : Ω → Bool) :
    prob μ (fun x => a x || b x) ≤ prob μ a + prob μ b := by
  unfold prob
  rw [← μ.add]
  apply μ.mono
  intro x
  dsimp only
  cases a x <;> cases b x <;> simp [ind] <;> grind only

private theorem add {a b c d : Rat} (h : a ≤ b) (e : c ≤ d) : a+c ≤ b+d :=
  Rat.le_trans (Rat.add_le_add_right.mpr h) (Rat.add_le_add_left.mpr e)

private theorem ratio {a b d : Nat} (hb : 0 < b) (hd : 0 < d)
    (h : a * d ≤ b) : (a : Rat) / b ≤ 1 / d := by
  apply Rat.le_of_mul_le_mul_right _ (Rat.natCast_pos.mpr hb)
  rw [Rat.div_mul_cancel (by exact Rat.ne_of_gt (Rat.natCast_pos.mpr hb))]
  apply Rat.le_of_mul_le_mul_right _ (Rat.natCast_pos.mpr hd)
  rw [Rat.mul_assoc, Rat.mul_comm (b : Rat), ← Rat.mul_assoc,
    Rat.div_mul_cancel (Rat.ne_of_gt (Rat.natCast_pos.mpr hd)), Rat.one_mul, ← Rat.natCast_mul]
  exact Rat.natCast_le_natCast.mpr h

/-- A disintegration of the joint experiment by pre-fold history. The
weights and the finite conditional sample space may vary with history.
Each marginal uses independent nonzero quinary polynomials across blocks,
and coefficients within the layer can share every challenge. -/
structure LayerLaw (μ : LinExpect Ω) (size : Nat) (v : Nat → Ω → Int) where
  fiber : Ω → List Ω
  weights : Ω → Nat → List (List Int)
  nonempty : ∀ y, 0 < (fiber y).length
  total : ∀ test : Ω → Bool, prob μ test =
    μ.E (fun y => ((fiber y).countP test : Rat) / (fiber y).length)
  count : ∀ y i, i < scheduledWidth size * 64 → (weights y i).length = blocks size
  digits : ∀ y i, i < scheduledWidth size * 64 →
    ∀ ws ∈ weights y i, ws.length = 64 ∧ ∀ w ∈ ws, Int.natAbs w ≤ 2
  law : ∀ y i, i < scheduledWidth size * 64 → ∀ test : Int → Bool,
    (fiber y).countP (fun x => test (v i x)) * (sums (weights y i) 0).length =
      (sums (weights y i) 0).countP test * (fiber y).length

theorem layer_bound {μ : LinExpect Ω} {size : Nat} {v : Nat → Ω → Int}
    (cap : size ≤ MAX_BLOCKS_STEPPED * R_BLK_STEPPED) (law : LayerLaw μ size v) :
    prob μ (overflow (scheduledWidth size * 64) v) ≤ 1 / (divisor size : Rat) := by
  rw [law.total, ← μ.const (1 / (divisor size : Rat))]
  exact μ.mono fun y => ratio (law.nonempty y) (by unfold divisor; split <;> decide)
    (narrowing size cap _ _ v (law.count y) (law.digits y) (law.law y))

/-- The final logical width includes the leaf's linear masks. A LogUp
leaf does not narrow a stepped convolution to i16. -/
inductive Path (μ : LinExpect Ω) : Nat → Nat → List (Ω → Bool) → Prop
  | leaf {logical : Nat} (small : 8*logical ≤ 24576) : Path μ (8*logical) logical []
  | step {size data logical : Nat} {tail : List (Ω → Bool)}
      (internal : 24576 < size) (packed : Packed size data)
      (containsW : scheduledWidth size ≤ data) (shrinks : expanded data < size)
      (v : Nat → Ω → Int) (law : LayerLaw μ size v)
      (next : Path μ (expanded data) logical tail) :
      Path μ size logical (overflow (scheduledWidth size * 64) v :: tail)

def failed (layers : List (Ω → Bool)) (x : Ω) := layers.any (fun f => f x)

def cost (size : Nat) : Nat → Rat
  | 0 => 0
  | d+1 => 1 / (divisor size : Rat) + (d : Rat) / 2^72

theorem cost_small {size : Nat} (small : size ≤ 2^27) (d : Nat) :
    cost size d = (d : Rat) / 2^72 := by
  cases d with
  | zero => simp [cost,Rat.div_def]
  | succ d =>
    simp only [cost, divisor, ite_eq_left small, Rat.natCast_pow, Rat.natCast_ofNat, Rat.natCast_add]
    grind only

theorem path_bound {μ : LinExpect Ω} {size logical : Nat} {layers : List (Ω → Bool)}
    (path : Path μ size logical layers) (cap : size ≤ MAX_BLOCKS_STEPPED * R_BLK_STEPPED) :
    8*logical ≤ 24576 ∧ prob μ (failed layers) ≤ cost size layers.length := by
  induction path with
  | leaf small =>
    refine ⟨small, ?_⟩
    simp [prob,failed,ind,cost,μ.const]
  | @step size data logical tail _ packed _ _ v law _ ih =>
    have small := next_small cap packed
    obtain ⟨leaf,rest⟩ := ih (Nat.le_trans small (by decide))
    rw [cost_small small] at rest
    exact ⟨leaf, Rat.le_trans (union μ _ (failed tail)) (add (layer_bound cap law) rest)⟩


/-- Strict decrease applied in units of eight digit rings. The initial
bound works even when the caller has not supplied divisibility by eight. -/
theorem Path.depth {μ : LinExpect Ω} {size logical : Nat} {layers : List (Ω → Bool)}
    (path : Path μ size logical layers) : 8*layers.length ≤ size + 7 := by
  induction path with
  | leaf => simp
  | step _ _ _ shrinks _ _ _ ih =>
    rw [List.length_cons]
    unfold expanded at ih shrinks
    omega

private theorem accumulated {n : Nat} (bound : n ≤ 2^24) :
    (n : Rat) / 2^72 ≤ 1 / 2^48 := by
  have h := Rat.natCast_le_natCast.mpr bound
  simp only [Rat.natCast_pow, Rat.natCast_ofNat] at h
  apply Rat.le_of_mul_le_mul_right _ (show (0:Rat) < 2^72 by decide +kernel)
  rw [Rat.div_mul_cancel (by decide +kernel),
    show (1:Rat) / 2^48 * 2^72 = 2^24 by decide +kernel]
  exact h

/-- A depth-free fallback. The sharper path_bound preserves the
actual number of layers for any specified layout. -/
theorem path_uniform {μ : LinExpect Ω} {size logical : Nat} {layers : List (Ω → Bool)}
    (path : Path μ size logical layers) (cap : size ≤ MAX_BLOCKS_STEPPED * R_BLK_STEPPED) :
    prob μ (failed layers) ≤ (if size ≤ 2^27 then 0 else 1/8) + 1/2^48 := by
  apply Rat.le_trans (path_bound path cap).2
  split
  next small =>
    rw [cost_small small, Rat.zero_add]
    have := path.depth
    exact accumulated (by omega)
  next large =>
    cases path with
    | leaf small => omega
    | step _ packed _ _ _ _ next =>
      have := next.depth
      have := next_small cap packed
      rw [List.length_cons,cost,divisor,ite_eq_right large]
      exact Rat.add_le_add_left.mpr (accumulated (by omega))

/-! ## Terminal retry budget -/
open V03 WholeSystemSecurity.Radix.LogUp12

/-- The single-image witness omits the partial bank. The longer branch
uses 610 rings plus twelve low remainders. Both use zero terminal rounds. -/
def termWidth (p : Ordinary) (logical : Nat) (narrow : Bool) :=
  let n := rings logical narrow
  let payload := if WholeSystemSecurity.Radix.LogUp12.columns logical narrow = 1 then
    n + 64 + (2 * (6 + n.nextPowerOfTwo.log2) + 3) / 4 else leafWidth
  payload + leafRank + bankWidth (.foldedB4 p) 0

theorem profile_params (p : Ordinary) (logical : Nat) (narrow : Bool)
    (multi : 1 < WholeSystemSecurity.Radix.LogUp12.columns logical narrow) :
    termWidth p logical narrow =
      (match p with | .compact => 658 | .zeroAbort => 660 | _ => 700) ∧
    (receiptSpec (.foldedB4 p)).riceK = 26 ∧
    (receiptSpec (.foldedB4 p)).cOp = (if p = .compact then 80 else 160) ∧
    Terminal.attempts (.foldedB4 p) = (if p = .compact then 128 else 8) := by
  unfold termWidth
  dsimp only
  rw [ite_eq_right (by omega)]
  cases p <;> decide

def ideal (p : Ordinary) : Rat :=
  let n := if p = .compact then (1099739136083 * 1099511639543 : Nat)^64
    else ((2^20 + 5) * (2^61 + 1))^64
  let good := if p = .compact then (2^80 : Nat)^64 else (2^81 : Nat)^64
  ((n - good : Nat) : Rat) / n

def kernelCap (p : Ordinary) : Rat :=
  if p = .compact then 1 / 64 else 1 / 3200

theorem ideal_le (p : Ordinary) : ideal p ≤ kernelCap p := by
  obtain ⟨h,k⟩ := Terminal.whiteout_kernel_abort
  unfold ideal kernelCap
  by_cases e : p = .compact
  · simp only [ite_eq_left e]
    exact ratio (by decide +kernel) (by decide) (Nat.le_of_lt h)
  · simp only [ite_eq_right e]
    exact ratio (by decide +kernel) (by decide) (Nat.le_of_lt k)

abbrev Trial (Ω : Type) := Ω → Nat → Terminal.Attempt
def pending (p : Ordinary) (w : Nat) (a : Trial Ω) :=
  Terminal.pending (.foldedB4 p) w a

/-- Here ready indicates a successful kernel transition. Post includes
packing the lift, the operator check, and the two response gates.
A fatal hint error in terminal::respond is charged outside the loop.
The conditional inequalities use multiplication even on zero-mass prefixes. -/
structure RetryLaw (μ : LinExpect Ω) (p : Ordinary) (w : Nat)
    (a : Trial Ω) (error post : Rat) : Prop where
  error_nn : 0 ≤ error
  post_nn : 0 ≤ post
  transition : ∀ i, i < Terminal.attempts (.foldedB4 p) →
    prob μ (fun x => pending p w a i x && !(a x i).ready) ≤
      prob μ (pending p w a i) * (ideal p + error)
  checks : ∀ i, i < Terminal.attempts (.foldedB4 p) →
    prob μ (fun x => pending p w a i x && (a x i).ready &&
      !(Terminal.passes (.foldedB4 p) w (a x i))) ≤ prob μ (pending p w a i) * post

theorem retry_bound {μ : LinExpect Ω} {p : Ordinary} {w : Nat} {a : Trial Ω}
    {error post : Rat} (law : RetryLaw μ p w a error post)
    (n : Nat) (hn : n ≤ Terminal.attempts (.foldedB4 p)) :
    prob μ (pending p w a n) ≤ (kernelCap p + error + post)^n := by
  induction n with
  | zero => simp [prob, pending, Terminal.pending, ind, μ.const]
  | succ i ih =>
    let pre := pending p w a i
    let fail := fun x => !(Terminal.passes (.foldedB4 p) w (a x i))
    let reject := fun x => pre x && !(a x i).ready
    let after := fun x => pre x && (a x i).ready && fail x
    have split : pending p w a (i+1) = fun x => reject x || after x := by
      funext x
      have next : pending p w a (i+1) x = (pre x && fail x) := by
        simp only [pre, fail, pending, Terminal.pending, List.range_succ, List.all_append,
          List.all_cons, List.all_nil, Bool.and_true]
      rw [next]
      unfold after reject fail Terminal.passes
      cases pre x <;> cases (a x i).ready <;> simp
    have nn : 0 ≤ prob μ pre := μ.nonneg fun x => by
      change 0 ≤ ind (pre x)
      cases pre x <;> decide
    have rate : 0 ≤ kernelCap p + error + post := by
      apply Rat.add_nonneg _ law.post_nn
      exact Rat.add_nonneg (by unfold kernelCap; split <;> grind only) law.error_nn
    rw [split, Rat.pow_succ]
    apply Rat.le_trans (union μ reject after)
    apply Rat.le_trans (add (law.transition i hn) (law.checks i hn))
    rw [← Rat.mul_add]
    apply Rat.le_trans _ (Rat.mul_le_mul_of_nonneg_right (ih (by omega)) rate)
    exact Rat.mul_le_mul_of_nonneg_left
      (add (add (ideal_le p) Rat.le_refl) Rat.le_refl) nn

/-! ## The LogUp leaf's exceptional coins -/
open SingleRingZeroBridge SingleRingZeroBridge.Slot

private theorem mono (μ : LinExpect Ω) {f g : Ω → Bool}
    (cover : ∀ x, f x = true → g x = true) : prob μ f ≤ prob μ g := by
  apply μ.mono
  intro x
  cases h : f x with
  | true => rw [cover x h]; exact Rat.le_refl
  | false => cases g x <;> decide

private theorem many (μ : LinExpect Ω) (n : Nat) (f : Fin n → Ω → Bool) (b : Rat)
    (bound : ∀ i, prob μ (f i) ≤ b) :
    prob μ (fun x => anyHit (fun i => f i x)) ≤ (n : Rat) * b := by
  induction n with
  | zero => simp [prob, anyHit, ind, μ.const]
  | succ n ih =>
    apply Rat.le_trans (union μ (f 0) (fun x => anyHit (fun i : Fin n => f i.succ x)))
    rw [show ((n+1 : Nat) : Rat)*b = b + (n:Rat)*b by
      rw [show ((n+1 : Nat) : Rat) = n + 1 by simp]; grind only]
    exact add (bound 0) (ih (fun i => f i.succ) (fun i => bound i.succ))

private theorem hits {n : Nat} (f : Fin n → Bool) (i : Fin n) (h : f i = true) :
    anyHit f = true := by
  induction n with
  | zero => exact Fin.elim0 i
  | succ n ih =>
    rw [anyHit]
    cases i using Fin.cases with
    | zero => simp [h]
    | succ i => simp [ih (fun j => f j.succ) i h]

def atom : Rat := 1 / (P60 : Rat)^4
def Uniform (μ : LinExpect Ω) (draw : Ω → E4) :=
  ∀ x, prob μ (fun y => decide (draw y = x)) = atom

def leafFailure (multi : Bool) (γ η t : Ω → E4) (x : Ω) :=
  decide (γ x = embedF4 (γ x).a.a) || decide (η x = 0) ||
    (multi && (decide (t x = 0) || decide (t x = 1)))

def leafCost (multi : Bool) :=
  (P60 : Rat)*atom + atom + if multi then atom + atom else 0

theorem leaf_bound (μ : LinExpect Ω) (multi : Bool) (γ η t : Ω → E4)
    (pole : Uniform μ γ) (mix : Uniform μ η) (last : multi = true → Uniform μ t) :
    prob μ (leafFailure multi γ η t) ≤ leafCost multi := by
  have base : prob μ (fun x => decide (γ x = embedF4 (γ x).a.a)) ≤ (P60 : Rat)*atom := by
    apply Rat.le_trans _ (many μ P60 (fun i y => decide (γ y = embedF4 i)) atom
      (fun i => by rw [pole]; exact Rat.le_refl))
    apply mono
    intro x e
    exact hits _ (γ x).a.a e
  apply Rat.le_trans (union μ _ _)
  apply add
  · apply Rat.le_trans (union μ _ _)
    exact add base (by rw [mix]; exact Rat.le_refl)
  · cases multi with
    | false => simp [prob,ind,μ.const]
    | true =>
      simp only [Bool.true_and, ↓reduceIte]
      apply Rat.le_trans (union μ _ _)
      rw [last rfl, last rfl]
      exact Rat.le_refl

/-! ## Joint execution -/

def multi (logical : Nat) (narrow : Bool) : Bool :=
  decide (1 < WholeSystemSecurity.Radix.LogUp12.columns logical narrow)

def codecCost {a b c : Nat} (rows : Nat) (cols : Fin 1024 → Column a b c) : Rat :=
  18 * (rows : Rat) / 2^35 +
    mass (fun i => 768 * (105^3 * (ones (cols i) / 8)^4)) / 523776^8

private theorem unscale {a b c : Rat}
    (h : 523776^8 * a ≤ 523776^8 * b + c) : a ≤ b + c / 523776^8 := by
  apply Rat.le_of_mul_le_mul_right _ (show (0:Rat) < 523776^8 by decide +kernel)
  rw [Rat.add_mul,Rat.div_mul_cancel (by decide +kernel),Rat.mul_comm a,Rat.mul_comm b]
  exact h

/-- All internal digit folds, both leaf layouts and the terminal loop.
The experiment has potential draws even after a previous guard fails.
The fatal event includes admission, entropy, layout, hint, serialization
and other unrecoverable errors, which never count as additional retries. -/
theorem completion (μ : LinExpect Ω) (p : Ordinary) (size logical : Nat)
    (layers : List (Ω → Bool)) (cap : size ≤ MAX_BLOCKS_STEPPED * R_BLK_STEPPED)
    (path : Path μ size logical layers)
    (fatal stage : Ω → Bool) (stageCost : Rat) (stage_bound : prob μ stage ≤ stageCost)
    (γ η t : Ω → E4) (pole : Uniform μ γ) (mix : Uniform μ η)
    (last : multi logical layers.isEmpty = true → Uniform μ t)
    (a : Trial Ω) (error post : Rat)
    (retry : RetryLaw μ p (termWidth p logical layers.isEmpty) a error post) :
    let more := multi logical layers.isEmpty
    let tries := Terminal.attempts (.foldedB4 p)
    let width := termWidth p logical layers.isEmpty
    WholeSystemSecurity.Radix.LogUp12.columns logical layers.isEmpty ≤ 13 ∧
    prob μ (fun x => fatal x || stage x || failed layers x || leafFailure more γ η t x ||
        pending p width a tries x) ≤
      prob μ fatal + stageCost + cost size layers.length + leafCost more +
        (kernelCap p + error + post)^tries := by
  intro more tries width
  obtain ⟨fits,rest⟩ := path_bound path cap
  refine ⟨(layout logical layers.isEmpty fits).2.2.2.2.2.2, ?_⟩
  apply Rat.le_trans (union μ _ _)
  refine add ?_ (retry_bound retry tries (Nat.le_refl _))
  apply Rat.le_trans (union μ _ _)
  refine add ?_ (leaf_bound μ more γ η t pole mix last)
  apply Rat.le_trans (union μ _ _)
  refine add ?_ rest
  exact Rat.le_trans (union μ fatal stage) (add Rat.le_refl stage_bound)

def b4Width : Ordinary → Nat
  | .compact => 658
  | .zeroAbort => 660
  | _ => 700

/-- Every recursive step stores at least the entire folded vector.
A K=1024 Y segment by itself rules out landing directly on a leaf. -/
theorem b4_route {μ : LinExpect Ω} {w0 logical : Nat} {layers : List (Ω → Bool)}
    (path : Path μ (expanded w0) logical layers) (y : 2*16*1024 ≤ w0) (p : Ordinary) :
    multi logical layers.isEmpty = true ∧ termWidth p logical layers.isEmpty = b4Width p := by
  have lower {sz n : Nat} {ls : List (Ω → Bool)} (h : Path μ sz n ls) :
      8*1024 ≤ sz → 1024 ≤ n := by
    induction h with
    | leaf => omega
    | @step size data _ _ _ _ containsW _ _ _ _ ih =>
      intro _
      apply ih
      have : 1024 ≤ scheduledWidth size := by
        unfold scheduledWidth R_BLK_STEPPED
        repeat' split
        all_goals omega
      unfold expanded
      omega
  have l := lower path (by unfold expanded; omega)
  have more : 1 < WholeSystemSecurity.Radix.LogUp12.columns logical layers.isEmpty := by
    unfold WholeSystemSecurity.Radix.LogUp12.columns rings column
    omega
  refine ⟨_root_.decide_eq_true more, ?_⟩
  have e := (profile_params p _ _ more).1
  rw [e]
  cases p <;> rfl

/-- One padded B4 table, K = 1024. The 18 response columns and 768
projection rows see the same matrix. The W0 size includes linear pads.
The path determines the terminal width and whether t must avoid 0 and 1. -/
theorem b4_completion (μ : LinExpect Ω) (p : Ordinary)
    (log panels width stride : Nat)
    (limit : log ≤ 38) (width_ok : width ≤ stride) (fits : panels * stride ≤ 2^log)
    (w : Mat) (hw : ∀ i, i < panels*width → ∀ l, l < 1024 → w i l = 0 ∨ w i l = 1)
    (draw : Ω → Fin 768 → Signs (ProjectionCodec.inner log) (middle log) (outer log))
    (marginal : ∀ j f, μ.E (fun x => f (draw x j)) =
      (tensorLaw (ProjectionCodec.inner log) (middle log) (outer log)).E f)
    (α : Ω → Mat) (law : ResponseLaw μ α)
    (w0 logical : Nat) (layers : List (Ω → Bool))
    (y : 2*16*1024 ≤ w0) (cap : expanded w0 ≤ 4 * 2048 * 65536)
    (path : Path μ (expanded w0) logical layers)
    (fatal : Ω → Bool)
    (γ η t : Ω → E4) (pole : Uniform μ γ) (mix : Uniform μ η)
    (last : Uniform μ t)
    (a : Trial Ω) (error post : Rat)
    (retry : RetryLaw μ p (b4Width p) a error post) :
    let cols : Fin 1024 → Column (ProjectionCodec.inner log) (middle log) (outer log) :=
      ProjectionCodec.columns w panels width stride
    let rows := panels * width
    let stage := fun x => !(responseFits w rows (α x)) || badY cols (draw x)
    let tries := Terminal.attempts (.foldedB4 p)
    prob μ (fun x => fatal x || stage x || failed layers x || leafFailure true γ η t x ||
        pending p (b4Width p) a tries x) ≤
      prob μ fatal + codecCost rows cols + cost (expanded w0) layers.length + leafCost true +
        (kernelCap p + error + post)^tries := by
  intro cols rows stage tries
  obtain ⟨more,term⟩ := b4_route path y p
  have first := (b4_joint μ log panels width stride limit width_ok fits w hw draw marginal α law).2.2
  rw [← term] at retry
  have all := (completion μ p _ logical layers cap path fatal stage (codecCost rows cols)
    (unscale first) γ η t pole mix (fun _ => last) a error post retry).2
  rw [more,term] at all
  exact all

end Spliff.JointCompletion

open PositiveConeGram.AxiomAudit
#assert_std_axioms
  Spliff.JointCompletion.block_caps
  Spliff.JointCompletion.Tree.bound
  Spliff.JointCompletion.next_small
  Spliff.JointCompletion.narrowing
  Spliff.JointCompletion.layer_bound
  Spliff.JointCompletion.top_masks
  Spliff.JointCompletion.b4_route
  Spliff.JointCompletion.path_uniform
  Spliff.JointCompletion.path_bound
  Spliff.JointCompletion.profile_params
  Spliff.JointCompletion.retry_bound
  Spliff.JointCompletion.leaf_bound
  Spliff.JointCompletion.completion
  Spliff.JointCompletion.b4_completion
