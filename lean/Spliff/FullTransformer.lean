import Spliff.CoInference

/-!
# Integer transformer checks

The arithmetic statements specify exact rounding conventions. In particular,
signed Euclidean division gives floor, even on negative channels. The ring
identity for DeltaNet places the decay on the old state and uses the old
state for the innovation. Rounding intermediate products changes that law.
-/

namespace Spliff.FullTransformer

open Lean.Grind PositiveConeGram.SchwartzZippel CoInference

set_option autoImplicit false
set_option maxHeartbeats 800000
set_option maxRecDepth 4096

/-! ## Inverse RMS and signed division -/

def rmsDenominator (x : List Int) (epsilon : Nat) :=
  (x.map fun a => a.natAbs ^ 2).sum + epsilon

def Bracket (D target s : Nat) :=
  s^2 * D ≤ target ∧ target < (s+1)^2 * D

/-- Both inequalities are witnessed by unsigned slack. The extra one
excludes the upper endpoint even for perfect squares. -/
theorem rmsnorm_positive_cone_bracket_iff (D S s : Nat) :
    (∃ u v : Nat, s^2 * D + u = S^2 ∧ S^2 + 1 + v = (s+1)^2 * D) ↔
      (s^2 * D ≤ S^2 ∧ S^2 < (s+1)^2 * D) := by
  constructor
  · rintro ⟨u,v,hu,hv⟩
    omega
  · rintro ⟨hl,hu⟩
    exact ⟨S^2 - s^2 * D, (s+1)^2 * D - (S^2+1), by omega, by omega⟩

/-- The target may also contain a width factor that is not a square. -/
theorem rmsnorm_bracket_unique {D target s₁ s₂ : Nat}
    (a : Bracket D target s₁) (b : Bracket D target s₂) : s₁ = s₂ := by
  have bound {i j : Nat} (hi : Bracket D target i) (hj : Bracket D target j) : j ≤ i :=
    Nat.le_of_not_lt fun h => Nat.not_le_of_lt hi.2
      (Nat.le_trans (Nat.mul_le_mul_right D (Nat.pow_le_pow_left h 2)) hj.1)
  exact Nat.le_antisymm (bound b a) (bound a b)

private def bisect (D target lo hi : Nat) : Nat :=
  if lo + 1 < hi then
    let mid := (lo+hi)/2
    if mid^2 * D ≤ target then bisect D target mid hi else bisect D target lo mid
  else lo
termination_by hi - lo
decreasing_by all_goals omega

private theorem bisect_spec (D target lo hi : Nat)
    (a : lo^2 * D ≤ target) (b : target < hi^2 * D) (lt : lo < hi) :
    Bracket D target (bisect D target lo hi) := by
  rw [bisect]
  split
  · dsimp only
    split
    · exact bisect_spec _ _ _ _ (by assumption) b (by omega)
    · exact bisect_spec _ _ _ _ a (by omega) (by omega)
  · have eq : hi = lo + 1 := by omega
    exact ⟨a, eq ▸ b⟩
termination_by hi - lo
decreasing_by all_goals omega

def inverseScale (D target : Nat) := bisect D target 0 (target+1)

theorem inverseScale_spec {D : Nat} (hd : 0 < D) (target : Nat) :
    Bracket D target (inverseScale D target) := by
  apply bisect_spec _ _ _ _ (by simp) _ (by omega)
  have h := Nat.mul_le_mul_left (target+1) (show 1 ≤ target+1 by omega)
  have g := Nat.mul_le_mul_left ((target+1)^2) hd
  rw [Nat.pow_two] at g ⊢
  omega

private theorem division_iff (n y : Int) (d r : Nat) (hd : 0 < d) (hr : r < d) :
    n = y * (d : Int) + r ↔ y = n / d ∧ (r : Int) = n % d := by
  have h := Int.ediv_emod_unique (a := n) (q := y) (r := (r : Int))
    (show 0 < (d : Int) by omega)
  rw [Int.mul_comm (d : Int), Int.add_comm (r : Int)] at h
  omega

theorem rmsnorm_scaled_channel_quotient_iff (x gamma : Int) (s k : Nat)
    (y : Int) (r : Nat) (hr : r < 2^k) :
    let n := x * gamma * (s : Int)
    n = y * (2 : Int)^k + r ↔ y = n / 2^k ∧ (r : Int) = n % 2^k := by
  intro n
  simpa using division_iff n y (2^k) r (Nat.pow_pos (by decide)) hr

/-- The signed Q20 projection convention, including half ties and saturation. -/
def roundDiv (n : Int) (d : Nat) : Int :=
  let m := ((n.natAbs + d/2) / d : Nat)
  max (-(2^31)) (min (2^31-1) (if n < 0 then -(m : Int) else m))

def roundShift (n : Int) (k : Nat) := roundDiv n (2^k)

theorem roundDiv_from_remainder (n : Int) (d y r : Nat) (hr : r < d)
    (row : n.natAbs + d/2 = y*d + r) :
    roundDiv n d = max (-(2^31)) (min (2^31-1) (if n < 0 then -(y : Int) else y)) := by
  have h : (n.natAbs + d/2) / d = y := by
    rw [row, Nat.add_comm, Nat.mul_comm y, Nat.add_mul_div_left _ _ (by omega),
      Nat.div_eq_of_lt hr, Nat.zero_add]
  simp only [roundDiv,h]

theorem roundShift_from_remainder (n : Int) (k y r : Nat) (hr : r < 2^k)
    (row : n.natAbs + (2^k)/2 = y * 2^k + r) :
    roundShift n k = max (-(2^31)) (min (2^31-1) (if n < 0 then -(y : Int) else y)) := by
  exact roundDiv_from_remainder n _ y r hr row

/-! ## Stable greedy decoding -/

variable {V : Nat}

def Winner (L : Fin V → Int) (w : Fin V) : Prop :=
  (∀ v, L v ≤ L w) ∧ (∀ v : Fin V, v.val < w.val → L v < L w)

def Margins (width : Nat) (L : Fin V → Int) (w : Fin V) : Prop :=
  ∀ v : Fin V, v ≠ w → ∃ m : Nat, m < 2^width ∧
    L w - L v - (if v.val < w.val then 1 else 0) = (m : Int)

private theorem margins_iff {width : Nat} {L : Fin V → Int} (w : Fin V)
    (spread : ∀ i j, L i - L j < (2^width : Nat)) :
    Margins width L w ↔ Winner L w := by
  constructor
  · intro h
    constructor
    · intro v
      by_cases eq : v = w
      · exact eq ▸ Int.le_refl _
      obtain ⟨m,_,hm⟩ := h v eq
      split at hm <;> omega
    · intro v lt
      obtain ⟨m,_,hm⟩ := h v (by omega)
      rw [ite_eq_left lt] at hm
      omega
  · rintro ⟨h,s⟩ v _
    have ub := spread w v
    have lb := h v
    split
    · next lt =>
      have := s v lt
      exact ⟨(L w - L v - 1).toNat, by omega, by omega⟩
    · exact ⟨(L w - L v).toNat, by omega, by omega⟩

theorem vocab_argmax_tiebreak_iff {L : Fin V → Int}
    (range : ∀ v, (L v).natAbs < 2^23) (w : Fin V) :
    Margins 25 L w ↔ Winner L w :=
  margins_iff w fun i j => by have := range i; have := range j; omega

theorem vocab_i32_tiebreak_iff {L : Fin V → Int}
    (range : ∀ v, (L v).natAbs ≤ 2^31) (w : Fin V) :
    Margins 33 L w ↔ Winner L w :=
  margins_iff w fun i j => by have := range i; have := range j; omega

private def better (L : Fin V → Int) (a b : Fin V) : Fin V :=
  if L a > L b ∨ (L a = L b ∧ a.val ≤ b.val) then a else b

def greedy (L : Fin V → Int) (pos : 0 < V) : Fin V :=
  (List.finRange V).foldl (better L) ⟨0,pos⟩

theorem greedy_wins (L : Fin V → Int) (pos : 0 < V) : Winner L (greedy L pos) := by
  let dom := fun a b : Fin V => L b < L a ∨ (L b = L a ∧ a.val ≤ b.val)
  have aux (xs : List (Fin V)) (a : Fin V) :
      ∀ b, b = a ∨ b ∈ xs → dom (xs.foldl (better L) a) b := by
    induction xs generalizing a with
    | nil => simp [dom]
    | cons c xs ih =>
      intro b hb
      rw [List.foldl_cons]
      rw [List.mem_cons] at hb
      rcases hb with rfl | rfl | mem
      · have h := ih (better L b c) _ (.inl rfl)
        unfold dom better at *
        split at h <;> split <;> omega
      · have h := ih (better L a b) _ (.inl rfl)
        unfold dom better at *
        split at h <;> split <;> omega
      · exact ih _ _ (.inr mem)
  have best (v : Fin V) : dom (greedy L pos) v :=
    aux _ _ v (.inr (List.mem_finRange v))
  constructor
  · intro v; have h := best v; unfold dom at h; omega
  · intro v lt; have h := best v; unfold dom at h; omega

theorem winner_unique {L : Fin V → Int} {u w : Fin V}
    (a : Winner L u) (b : Winner L w) : u = w := by
  have := a.1 w
  have := b.1 u
  have := a.2 w
  have := b.2 u
  omega

theorem vocab_argmax_exists_unique (pos : 0 < V) (L : Fin V → Int)
    (range : ∀ v, (L v).natAbs < 2^23) :
    ∃ w, Margins 25 L w ∧ ∀ u, Margins 25 L u → u = w := by
  have win := greedy_wins L pos
  exact ⟨_, (vocab_argmax_tiebreak_iff range _).mpr win, fun u h =>
    winner_unique ((vocab_argmax_tiebreak_iff range u).mp h) win⟩

open Spliff.SingleRingZeroBridge

private theorem total_bound (f : Nat → Int) (n b : Nat)
    (h : ∀ i, i < n → (f i).natAbs ≤ b) : (total n f).natAbs ≤ n*b := by
  induction n with
  | zero => simp [total]
  | succ n ih =>
    rw [total, Nat.succ_mul]
    exact Nat.le_trans (Int.natAbs_add_le ..)
      (Nat.add_le_add (ih fun i hi => h i (by omega)) (h n (by omega)))

/-- Bound the folded *residual*, even for dishonest margins. The tie bit
is a public coefficient. No product of witness wires is required. -/
theorem vocab_v8_folded_headroom (K : Nat) (hk : K ≤ 1024)
    (a win other : Nat → Int) (early : Nat → Bool) (margin : Nat → Nat)
    (ha : ∀ t, t < K → (a t).natAbs ≤ 127)
    (hw : ∀ t, t < K → (win t).natAbs ≤ 2^31)
    (hv : ∀ t, t < K → (other t).natAbs ≤ 2^31)
    (hm : ∀ t, t < K → margin t < 2^33) :
    let row := fun t => win t - other t - (if early t then 1 else 0) - (margin t : Int)
    (total K fun t => a t * row t).natAbs < P60 / 2 := by
  intro row
  apply Nat.lt_of_le_of_lt (total_bound _ K (127 * (2*2^31 + 1 + 2^33)) _)
  · exact Nat.lt_of_le_of_lt (Nat.mul_le_mul_right _ hk) (by decide)
  intro t ht
  rw [Int.natAbs_mul]
  apply Nat.mul_le_mul (ha t ht)
  have := hw t ht
  have := hv t ht
  have := hm t ht
  unfold row
  split <;> omega

/-! ## Causal attention -/

def mass (T : Nat) (e : Nat → Nat) := ((List.range T).map e).sum

def numerator (T : Nat) (e : Nat → Nat) (v : Nat → Int) :=
  total T fun j => (e j : Int) * v j

def SoftmaxRow (T : Nat) (e : Nat → Nat) (v : Nat → Int) (y : Int) (r : Nat) :=
  y * (mass T e : Int) + r = numerator T e v ∧ r < mass T e

/-- Specialize v to any head and channel. The witness is the canonical
Euclidean pair even when the weighted sum is negative. -/
theorem causal_softmax_quotient_iff (t : Nat) (e : Nat → Nat) (v : Nat → Int)
    (pos : 0 < mass (t+1) e) (y : Int) (r : Nat) :
    let z : Int := mass (t+1) e
    let n := numerator (t+1) e v
    SoftmaxRow (t+1) e v y r ↔ y = n / z ∧ (r : Int) = n % z := by
  intro z n
  constructor
  · rintro ⟨eq,hr⟩
    exact (division_iff n y _ r pos hr).mp eq.symm
  · rintro ⟨hy,hr⟩
    have lt := Int.emod_lt_of_pos n (show 0 < z by unfold z; omega)
    rw [← hr] at lt
    have small : r < mass (t+1) e := Int.ofNat_lt.mp lt
    exact ⟨((division_iff n y _ r pos small).mpr ⟨hy,hr⟩).symm,small⟩

theorem causal_softmax_quotient_unique (t : Nat) (e : Nat → Nat) (v : Nat → Int)
    (pos : 0 < mass (t+1) e) {y y' : Int} {r r' : Nat}
    (a : SoftmaxRow (t+1) e v y r) (b : SoftmaxRow (t+1) e v y' r') :
    y = y' ∧ r = r' := by
  obtain ⟨a₁,a₂⟩ := (causal_softmax_quotient_iff t e v pos _ _).mp a
  obtain ⟨b₁,b₂⟩ := (causal_softmax_quotient_iff t e v pos _ _).mp b
  exact ⟨a₁.trans b₁.symm, Int.ofNat_inj.mp (a₂.trans b₂.symm)⟩

private theorem mass_bound (T : Nat) (e : Nat → Nat) (v : Nat → Int)
    (he : ∀ j, j < T → e j < 2^16) (hv : ∀ j, j < T → (v j).natAbs < 2^15) :
    mass T e ≤ T * 65535 ∧ (numerator T e v).natAbs ≤ mass T e * 32767 := by
  induction T with
  | zero => simp [mass,numerator,total]
  | succ t ih =>
    obtain ⟨h₁,h₂⟩ := ih (fun j hj => he j (by omega)) (fun j hj => hv j (by omega))
    have h₃ := he t (by omega)
    have h₄ := hv t (by omega)
    have add : mass (t+1) e = mass t e + e t := by simp [mass,List.range_succ]
    rw [add, Nat.succ_mul, Nat.add_mul]
    refine ⟨by omega, ?_⟩
    rw [numerator, total]
    apply Nat.le_trans (Int.natAbs_add_le ..)
    apply Nat.add_le_add h₂
    rw [Int.natAbs_mul, Int.natAbs_natCast]
    exact Nat.mul_le_mul_left _ (by omega)

/-- The headroom condition follows from the integer row and input ranges. -/
theorem causal_softmax_headroom {T : Nat} {e : Nat → Nat} {v : Nat → Int}
    (len : T ≤ 65536) (he : ∀ j, j < T → e j < 2^16)
    (hv : ∀ j, j < T → (v j).natAbs < 2^15) {y : Int} {r : Nat}
    (row : SoftmaxRow T e v y r) :
    y.natAbs * mass T e + mass T e < P60 / 2 := by
  obtain ⟨hz,hn⟩ := mass_bound T e v he hv
  have h := Int.natAbs_sub_le (numerator T e v) r
  rw [← row.1, Int.add_sub_cancel, Int.natAbs_mul, Int.natAbs_natCast,
    Int.natAbs_natCast, row.1] at h
  have := row.2
  unfold P60
  omega

/-- Modular equality suffices with bounds on *both* sides. Derive the
right side from LUT and value bounds without trusting the quotient. -/
theorem causal_softmax_mod_iff {T : Nat} {e : Nat → Nat} {v : Nat → Int}
    (len : T ≤ 65536) (he : ∀ j, j < T → e j < 2^16)
    (hv : ∀ j, j < T → (v j).natAbs < 2^15) {y : Int} {r : Nat} (hr : r < mass T e)
    (room : y.natAbs * mass T e + mass T e < P60 / 2) :
    (y * (mass T e : Int) + r) % P60 = numerator T e v % P60 ↔ SoftmaxRow T e v y r := by
  obtain ⟨hz,hn⟩ := mass_bound T e v he hv
  have h := Int.natAbs_add_le (y * (mass T e : Int)) r
  rw [Int.natAbs_mul, Int.natAbs_natCast, Int.natAbs_natCast] at h
  unfold P60 at *
  unfold SoftmaxRow
  omega

/-! ## Gated DeltaNet -/

section GDN

variable {A : Type} [CommRing A]

def dot (d : Nat) (x y : Nat → A) := total d fun i => x i * y i

/-- Product of a half-open interval of decays. -/
def decay (a : Nat → A) (start : Nat) : Nat → A
  | 0 => 1
  | t+1 => if start ≤ t then decay a start t * a t else 1

def innovation (d : Nat) (S : Matrix A) (b : A) (v k : Nat → A) (c : Nat) :=
  b * (v c - dot d (S c) k)

def gdnState (d : Nat) (init : Matrix A) (a b : Nat → A) (v k : Matrix A) :
    Nat → Matrix A
  | 0 => init
  | t+1 =>
    let S := gdnState d init a b v k t
    fun c i => a t * S c i + innovation d S (b t) (v t) (k t) c * k t i

def delta (d : Nat) (init : Matrix A) (a b : Nat → A) (v k : Matrix A) (j : Nat) :=
  innovation d (gdnState d init a b v k j) (b j) (v j) (k j)

private theorem dot_update (d : Nat) (a b : A) (s k q : Nat → A) :
    dot d (fun i => a * s i + b * k i) q = a * dot d s q + b * dot d k q := by
  unfold dot
  induction d with
  | zero => simp only [total]; grind only
  | succ d ih => simp only [total]; grind only

private theorem advance (t : Nat) (a u : Nat → A) :
    a t * total t (fun j => decay a (j+1) t * u j) =
      total t (fun j => decay a (j+1) (t+1) * u j) := by
  have scale (n : Nat) (f : Nat → A) :
      a t * total n f = total n (fun i => a t * f i) := by
    induction n with
    | zero => exact Semiring.mul_zero _
    | succ n ih => rw [total, Semiring.left_distrib, ih, total]
  rw [scale]
  apply total_congr
  intro j hj
  rw [decay.eq_2 _ _ t, ite_eq_left (show j+1 ≤ t from hj)]
  grind only

private theorem state_apply (d : Nat) (init : Matrix A) (a b : Nat → A)
    (v k : Matrix A) (q : Nat → A) (c t : Nat) :
    dot d (gdnState d init a b v k t c) q =
      decay a 0 t * dot d (init c) q +
      total t (fun j => decay a (j+1) t * (dot d (k j) q * delta d init a b v k j c)) := by
  induction t with
  | zero => simp only [gdnState,decay,total]; grind only
  | succ t ih =>
    rw [gdnState]
    dsimp only
    rw [dot_update, ih, Semiring.left_distrib, advance, total.eq_2 _ t,
      decay.eq_2 a 0 t, ite_eq_left (Nat.zero_le t), decay.eq_2 a (t+1) t,
      ite_eq_right (Nat.not_succ_le_self _)]
    unfold delta
    grind only

/-- All output channels, with an arbitrary checkpoint. The innovations
can themselves be computed from the same causal kernel at query k. -/
theorem gdn_recurrent_kernel_unfold_eq (d : Nat) (init : Matrix A) (a b : Nat → A)
    (v k q : Matrix A) (t c : Nat) :
    dot d (gdnState d init a b v k (t+1) c) (q t) =
      decay a 0 (t+1) * dot d (init c) (q t) +
      total (t+1) (fun j => decay a (j+1) (t+1) *
        (dot d (k j) (q t) * delta d init a b v k j c)) :=
  state_apply ..

theorem gdn_zero_init_kernel_eq (d : Nat) (a b : Nat → A)
    (v k q : Matrix A) (t c : Nat) :
    dot d (gdnState d (fun _ _ => 0) a b v k (t+1) c) (q t) =
      total (t+1) (fun j => decay a (j+1) (t+1) *
        (dot d (k j) (q t) * delta d (fun _ _ => 0) a b v k j c)) := by
  have z : dot d (fun _ => 0) (q t) = 0 := by
    unfold dot
    induction d with
    | zero => rfl
    | succ d ih => rw [total, ih, Semiring.zero_mul, Semiring.add_zero]
  rw [gdn_recurrent_kernel_unfold_eq, z, Semiring.mul_zero, Semiring.add_comm, Semiring.add_zero]

end GDN

/-! ## Local checks

A projection address identifies a matrix, including its shape. Rows are
zero padded to a power of two. Each use of a matrix must consume the X and
Y of the *same* column. A session holds 64 epochs of 1024 columns per
address. Distinct shards can have distinct addresses.
-/

structure Address where
  id : String
  firstRow : Nat
  n : Nat
  m : Fin 19

abbrev Bank := Address → Matrix Int
abbrev Panels := Address → Nat → Panel
abbrev Rows (p : Address) := Fin (2^p.m.val) → Int

def project (W : Bank) (p : Address) (x : Vec) : Rows p :=
  fun i => total p.n fun k => W p i.val k * x k

def Accurate (W : Bank) (P : Panels) :=
  ∀ p e, e < 64 → ∀ i, i < 2^p.m.val → ∀ t, t < 1024 →
    (P p e).Y i t = mm p.n (W p) (P p e).X i t

def Consumes (P : Panels) (p : Address) (x : Vec) (y : Rows p) : Prop :=
  ∃ e t : Nat, e < 64 ∧ t < 1024 ∧
    (∀ k, k < p.n → (P p e).X k t = x k) ∧ ∀ i, (P p e).Y i.val t = y i

theorem projection_of_column {W : Bank} {P : Panels} (ok : Accurate W P)
    {p : Address} {x : Vec} {y : Rows p} (column : Consumes P p x y) :
    y = project W p x := by
  obtain ⟨e,t,he,ht,hx,hy⟩ := column
  funext i
  rw [← hy, ok p e he _ i.isLt t ht]
  exact total_congr fun k hk => congrArg (W p i.val k * ·) (hx k hk)

/-- Signed i16 by i32, using an unsigned Product link on the biased values. -/
theorem signed_projection_product_exact (w x : Int) (z : Nat)
    (hw : -32768 ≤ w ∧ w < 32768) (hx : -(2^31) ≤ x ∧ x < 2^31)
    (hz : z < 2^48) (link :
      (w+32768).toNat * (x+2^31).toNat % P60 = z % P60) :
    (z : Int) - 32768*x - 2^31*w - 2^46 = w*x := by
  have h := Srel.Vm.Mul.product_exact _ _ z 16 32 (by omega) (by omega) hz (by decide) link
  rw [← h, Int.natCast_mul, Int.toNat_of_nonneg (by omega), Int.toNat_of_nonneg (by omega)]
  grind only

/-- The reference normalization uses a width-scaled target and rounds
before applying gamma. L2 normalization sets n to one. -/
def q20Norm (x : List Int) (n : Nat) : List Int :=
  let s := inverseScale (rmsDenominator x (n*1099512)) (n*2^96)
  x.map fun xi => roundShift (xi * s) 28

theorem q20_norm_from_slacks (x : List Int) (n s u v : Nat) (hn : 0 < n)
    (lo : s^2 * rmsDenominator x (n*1099512) + u = n*2^96)
    (hi : n*2^96 + 1 + v = (s+1)^2 * rmsDenominator x (n*1099512)) :
    q20Norm x n = x.map fun xi => roundShift (xi * (s : Int)) 28 := by
  have hd : 0 < rmsDenominator x (n*1099512) := by unfold rmsDenominator; omega
  have b : Bracket (rmsDenominator x (n*1099512)) (n*2^96) s := ⟨by omega,by omega⟩
  unfold q20Norm
  rw [rmsnorm_bracket_unique (inverseScale_spec hd _) b]

def ahead (score : Vec) (a b : Nat) :=
  decide (score b < score a ∨ (score b = score a ∧ a ≤ b))

def topEight (score : Vec) := ((List.range 256).mergeSort (ahead score)).take 8

def RankRow (score : Vec) (a b : Nat) : Prop :=
  ∃ slack : Nat, slack < 2^33 ∧
    score a - score b - (if b < a then 1 else 0) = (slack : Int)

/-- Only adjacent winners and the last winner against each loser. -/
def RankChain (score : Vec) (losers : List Nat) : List Nat → Prop
  | [] => True
  | [a] => ∀ b ∈ losers, RankRow score a b
  | a :: b :: rest => RankRow score a b ∧ RankChain score losers (b :: rest)

theorem top_eight_from_rows {score : Vec} {ids losers : List Nat}
    (perm : (ids ++ losers).Perm (List.range 256)) (size : ids.length = 8)
    (checks : RankChain score losers ids) :
    ids = topEight score ∧ losers.length = 248 := by
  let rel := fun a b => ahead score a b = true
  have trans : ∀ a b c, rel a b → rel b c → rel a c := by
    simp only [rel, ahead, decide_eq_true_eq]
    intros; omega
  have all : ∀ a b, (ahead score a b || ahead score b a) = true := by
    simp only [Bool.or_eq_true, ahead, decide_eq_true_eq]
    intros; omega
  have row : ∀ a b, RankRow score a b → rel a b := by
    rintro a b ⟨_,_,h⟩
    simp only [rel,ahead,decide_eq_true_eq]
    split at h <;> omega
  have chain (l : List Nat) (ok : RankChain score losers l) :
      l.Pairwise rel ∧ ∀ a ∈ l, ∀ b ∈ losers, rel a b := by
    induction l with
    | nil => simp
    | cons a l ih =>
      cases l with
      | nil =>
        rw [RankChain] at ok
        exact ⟨by simp, fun x hx y hy => by
          obtain rfl := List.mem_singleton.mp hx
          exact row _ _ (ok _ hy)⟩
      | cons b rest =>
        rw [RankChain] at ok
        obtain ⟨sorted,win⟩ := ih ok.2
        have h := row a b ok.1
        refine ⟨List.pairwise_cons.mpr ⟨?_,sorted⟩,?_⟩
        · intro x hx
          rcases List.mem_cons.mp hx with rfl | mem
          · exact h
          exact trans _ _ _ h ((List.pairwise_cons.mp sorted).1 _ mem)
        · intro x hx y hy
          rcases List.mem_cons.mp hx with rfl | mem
          · exact trans _ _ _ h (win _ (.head _) y hy)
          exact win x mem y hy
  have sorted (l : List Nat) : (l.mergeSort (ahead score)).Pairwise rel :=
    List.pairwise_mergeSort trans all l
  obtain ⟨ordered,beats⟩ := chain ids checks
  have tail := List.mergeSort_perm losers (ahead score)
  have eq : ids ++ losers.mergeSort (ahead score) = (List.range 256).mergeSort (ahead score) := by
    apply List.Perm.eq_of_pairwise (le := rel) _ _ (sorted _)
      (((List.Perm.refl ids).append tail).trans (perm.trans (List.mergeSort_perm ..).symm))
    · simp only [rel,ahead,decide_eq_true_eq]; intros; omega
    · exact List.pairwise_append.mpr ⟨ordered, sorted _, fun a ha b hb =>
        beats a ha b (tail.mem_iff.mp hb)⟩
  have len := perm.length_eq
  rw [List.length_append, List.length_range] at len
  exact ⟨by rw [topEight, ← eq, ← size, List.take_left], by omega⟩

/-- The doubled nonnegative residual avoids division by two in the circuit. -/
theorem softmax_double_row {n : Int} {d y : Nat} (hn : 0 ≤ n)
    (row : 0 ≤ 2*n + d - 2*(y:Int)*d ∧ 2*n + d - 2*(y:Int)*d < 2*(d:Int)) :
    ∃ r, r < d ∧ n.natAbs + d/2 = y*d + r := by
  rw [Int.mul_assoc, ← Int.natCast_mul] at row
  exact ⟨n.natAbs + d/2 - y*d,by omega,by omega⟩

/-- The continuation may depend on earlier checked values, including
router decisions. All pure operations are fixed by the graph. -/
inductive Program (α : Type) where
  | done (out : α)
  | route (score : Vec) (next : List Nat → Program α)
  | linear (p : Address) (count : Nat) (x : Vec) (next : Rows p → Program α)
  | norm (x : List Int) (n : Nat) (next : List Int → Program α)
  | inverse (D S : Nat) (next : Nat → Program α)
  | channel (x gamma : Int) (s k : Nat) (next : Int → Program α)
  | ratio (n : Int) (d : Nat) (next : Int → Program α)
  | attention (t : Nat) (e : Nat → Nat) (v : Vec) (next : Int → Program α)
  | recurrent (d t c : Nat) (init : Mat) (a b : Vec) (v k q : Mat) (next : Int → Program α)

variable {α : Type}

/-- The panel interface uses padded row addresses. Only the requested
matrix rows are active in a Q20 projection (e.g. 12288, not 16384). -/
def activeRows {p : Address} (count : Nat) (x : Rows p) : Rows p :=
  fun i => if i.val < count then x i else 0

def Program.eval (W : Bank) : Program α → α
  | .done y => y
  | .route score f => (f (topEight score)).eval W
  | .linear p count x f => (f (activeRows (p := p) count (project W p x))).eval W
  | .norm x n f => (f (q20Norm x n)).eval W
  | .inverse D S f => (f (inverseScale D (S^2))).eval W
  | .channel x g s k f => (f (x * g * s / 2^k)).eval W
  | .ratio n d f => (f (roundDiv n d)).eval W
  | .attention t e v f => (f (numerator (t+1) e v / mass (t+1) e)).eval W
  | .recurrent d t c init a b v k q f =>
    (f (dot d (gdnState d init a b v k (t+1) c) (q t))).eval W

/-- Local relation on extracted private wires. The recurrence check
uses a sum of dot products, while evaluation maintains a matrix. -/
inductive Runs (P : Panels) : Program α → α → Prop where
  | done (out : α) : Runs P (.done out) out
  | route {score ids losers f out} (perm : (ids ++ losers).Perm (List.range 256))
      (size : ids.length = 8) (ok : RankChain score losers ids)
      (tail : Runs P (f ids) out) : Runs P (.route score f) out
  | linear {p count x f y out} (column : Consumes P p x y)
      (tail : Runs P (f (activeRows (p := p) count y)) out) : Runs P (.linear p count x f) out
  | norm {x n f out} (s u v : Nat) (hn : 0 < n)
      (lo : s^2 * rmsDenominator x (n*1099512) + u = n*2^96)
      (hi : n*2^96 + 1 + v = (s+1)^2 * rmsDenominator x (n*1099512))
      (tail : Runs P (f (x.map fun xi => roundShift (xi * (s : Int)) 28)) out) :
      Runs P (.norm x n f) out
  | inverse {D S f out} (s u v : Nat) (hd : 0 < D)
      (lo : s^2 * D + u = S^2) (hi : S^2 + 1 + v = (s+1)^2 * D)
      (tail : Runs P (f s) out) : Runs P (.inverse D S f) out
  | channel {x g : Int} {s k : Nat} {f out} (y : Int) (r : Nat) (hr : r < 2^k)
      (row : x * g * (s : Int) = y * 2^k + r) (tail : Runs P (f y) out) :
      Runs P (.channel x g s k f) out
  | ratio {n : Int} {d : Nat} {f out} (y r : Nat) (hr : r < d)
      (row : n.natAbs + d/2 = y*d + r)
      (tail : Runs P (f (max (-(2^31)) (min (2^31-1) (if n < 0 then -(y : Int) else y)))) out) :
      Runs P (.ratio n d f) out
  | attention {t e v f out} (y : Int) (r : Nat)
      (row : SoftmaxRow (t+1) e v y r) (tail : Runs P (f y) out) :
      Runs P (.attention t e v f) out
  | recurrent {d t c init a b v k q f out}
      (tail : Runs P (f (decay a 0 (t+1) * dot d (init c) (q t) +
        total (t+1) fun j => decay a (j+1) (t+1) *
          (dot d (k j) (q t) * delta d init a b v k j c))) out) :
      Runs P (.recurrent d t c init a b v k q f) out

theorem runs_sound {W : Bank} {P : Panels} (ok : Accurate W P)
    {p : Program α} {y : α} (h : Runs P p y) : p.eval W = y := by
  induction h with
  | done => rfl
  | route perm size chain _ ih =>
    rw [Program.eval, ← (top_eight_from_rows perm size chain).1]; exact ih
  | linear col _ ih => rw [Program.eval, ← projection_of_column ok col]; exact ih
  | norm s u v hn lo hi _ ih => rw [Program.eval, q20_norm_from_slacks _ _ s u v hn lo hi]; exact ih
  | inverse s u v hd lo hi _ ih =>
    have br := (rmsnorm_positive_cone_bracket_iff _ _ s).mp ⟨u,v,lo,hi⟩
    rw [Program.eval, rmsnorm_bracket_unique (inverseScale_spec hd _) br]; exact ih
  | channel y r hr row _ ih =>
    have eq := ((rmsnorm_scaled_channel_quotient_iff _ _ _ _ y r hr).mp row).1
    rw [Program.eval, ← eq]; exact ih
  | ratio y r hr row _ ih => rw [Program.eval, roundDiv_from_remainder _ _ y r hr row]; exact ih
  | attention y r row _ ih =>
    have pos := Nat.lt_of_le_of_lt (Nat.zero_le r) row.2
    have eq := ((causal_softmax_quotient_iff _ _ _ pos y r).mp row).1
    rw [Program.eval, ← eq]; exact ih
  | recurrent _ ih => rw [Program.eval, gdn_recurrent_kernel_unfold_eq]; exact ih

/-! ## Gram-backed linear argmax rows -/

abbrev Token := Fin 248320
abbrev Logits := Token → Int

/-- The anchor supplies the diagonal by the ordinary column-sum check.
Off-diagonal claims must also be symmetric. -/
structure Cone where
  size : Nat
  wires : Mat
  gram : Mat
  symmetric : IsSymm 1024 gram
  diagonal : ∀ i, i < 1024 → gram i i = sumR size (wires i)

def Cone.error (C : Cone) : Mat :=
  fun i j => ip C.size (C.wires i) (C.wires j) - C.gram i j

def BooleanCone (C : Cone) :=
  ∀ i, i < 1024 → ∀ j, j < C.size → C.wires i j = 0 ∨ C.wires i j = 1

private theorem cone_symm (C : Cone) : IsSymm 1024 C.error := by
  intro i j hi hj
  unfold Cone.error ip
  rw [C.symmetric i j hi hj]
  exact congrArg (· - C.gram j i) (sumR_congr _ _ _ (fun _ _ => Int.mul_comm ..))

theorem boolean_of_gram {C : Cone} (h : ¬ IsNonzeroMat 1024 C.error) :
    BooleanCone C := by
  intro i hi
  apply (PositiveConeGram.Extraction.ip_self_eq_sum_iff_bits ..).mp
  rw [← C.diagonal i hi, ← Int.sub_eq_zero]
  exact Classical.byContradiction fun ne => h ⟨i,hi,i,hi,ne⟩

/-- Big-endian unsigned linear row on a slice of a physical column. -/
def word (x : Vec) (offset : Nat) : Nat → Int
  | 0 => 0
  | n+1 => 2 * word x offset n + x (offset+n)

private theorem word_bound {C : Cone} (ok : BooleanCone C)
    (i : Nat) (hi : i < 1024) (offset n : Nat) (fits : offset+n ≤ C.size) :
    ∃ m : Nat, m < 2^n ∧ word (C.wires i) offset n = (m : Int) := by
  induction n with
  | zero => exact ⟨0,by decide,rfl⟩
  | succ n ih =>
    obtain ⟨m,hm,h⟩ := ih (by omega)
    rw [word,h,Nat.pow_succ]
    rcases ok i hi (offset+n) (by omega) with b|b
    · exact ⟨2*m,by omega,by omega⟩
    · exact ⟨2*m+1,by omega,by omega⟩

def LinearMargins (C : Cone) (width : Nat) (L : Logits) (w : Token) :=
  ∀ v, v ≠ w → ∃ i offset : Nat, i < 1024 ∧ offset + width ≤ C.size ∧
    L w - L v - (if v.val < w.val then 1 else 0) = word (C.wires i) offset width

theorem linear_margins_sound {C : Cone} (bits : BooleanCone C)
    {width : Nat} {L : Logits} {w : Token} (h : LinearMargins C width L w) :
    Margins width L w := by
  intro v hv
  obtain ⟨i,o,hi,ho,row⟩ := h v hv
  obtain ⟨m,hm,he⟩ := word_bound bits i hi o width ho
  exact ⟨m,hm,row.trans he⟩

/-! ## The deterministic graph

Each private boundary contains a zero-padded sequence. The four initial
streams repeat the 2048-channel token embedding. A block program includes
its causal cache computation over that prefix. The model fixes all forty
programs and the final mixer independently of the proof. -/

abbrev Hidden (m : Nat) := Fin (2^m) → Int

inductive Readout where
  | raw
  | q20 (shift : Token → Nat)

def Readout.width : Readout → Nat
  | .raw => 25
  | .q20 _ => 33

def headAddress (id : String) : Address := ⟨id,0,2048,18⟩

def logits (mode : Readout) {id : String} (raw : Rows (headAddress id)) : Logits :=
  fun v =>
    let x := raw ⟨v.val,Nat.lt_of_lt_of_le v.isLt (show 248320 ≤ 2^18 by decide)⟩
    match mode with
    | .raw => x
    | .q20 shift => roundShift x (shift v)

structure Model (m : Nat) where
  weights : Bank
  embedding : Token → Fin 2048 → Int
  block : Fin 40 → List Token → Hidden m → Program (Hidden m)
  mixer : List Token → Hidden m → Program Vec
  headId : String
  mode : Readout

variable {m : Nat}

def token_embd (M : Model m) (tokens : List Token) : Hidden m :=
  fun i => match tokens[i.val / 8192]? with
    | none => 0
    | some t => M.embedding t ⟨i.val % 2048, Nat.mod_lt _ (by decide)⟩

def trajectory (M : Model m) (tokens : List Token) : Nat → Hidden m
  | 0 => token_embd M tokens
  | l+1 => if h : l < 40 then
      (M.block ⟨l,h⟩ tokens (trajectory M tokens l)).eval M.weights
    else trajectory M tokens l

def lm_head (M : Model m) (tokens : List Token) (h : Hidden m) : Logits :=
  let x := (M.mixer tokens h).eval M.weights
  logits M.mode (id := M.headId) (project M.weights (headAddress M.headId) x)

def nextToken (M : Model m) (tokens : List Token) : Token :=
  greedy (lm_head M tokens (trajectory M tokens 40)) (by decide)

/-- Generate exactly count tokens. Each step consumes the previous outputs. -/
def evalFullQwen4 (M : Model m) (prompt : List Token) : Nat → List Token
  | 0 => []
  | t+1 =>
    let prev := evalFullQwen4 M prompt t
    prev ++ [nextToken M (prompt ++ prev)]

/-- A public receipt has one commitment per boundary. No activation,
projection input, logit, or opening randomness is a public field. -/
structure Statement where
  prompt : List Token
  generated : List Token
  root : Nat → Fin 41 → Vec

def context (s : Statement) (t : Nat) := s.prompt ++ s.generated.take t

structure Opening (m : Nat) where
  hidden : Hidden m
  blind : Vec

structure Trace (m : Nat) where
  panels : Panels
  cone : Cone
  pinned : Nat → Fin 41 → Opening m
  producer : Nat → Fin 41 → Hidden m
  consumer : Nat → Fin 41 → Hidden m

def HeadRows (M : Model m) (P : Panels) (C : Cone) (tokens : List Token)
    (h : Hidden m) (w : Token) : Prop :=
  ∃ x y, Runs P (M.mixer tokens h) x ∧ Consumes P (headAddress M.headId) x y ∧
    let L := logits M.mode (id := M.headId) y
    (M.mode = .raw → ∀ v, (L v).natAbs < 2^23) ∧ LinearMargins C M.mode.width L w

private theorem head_sound {M : Model m} {P : Panels} {C : Cone} {tokens : List Token}
    {h : Hidden m} {w : Token} (ok : Accurate M.weights P) (bits : BooleanCone C)
    (rows : HeadRows M P C tokens h w) : Winner (lm_head M tokens h) w := by
  obtain ⟨x,y,mix,col,small,checks⟩ := rows
  have margins := linear_margins_sound bits checks
  simp only [lm_head]
  rw [runs_sound ok mix, ← projection_of_column ok col]
  cases hmode : M.mode with
  | raw =>
    specialize small hmode
    rw [hmode] at small margins
    exact (vocab_argmax_tiebreak_iff small w).mp margins
  | q20 shift =>
    rw [hmode] at margins
    apply (vocab_i32_tiebreak_iff _ w).mp margins
    intro v
    simp only [logits,roundShift,roundDiv,Int.max_def,Int.min_def]
    split <;> split <;> omega

structure PanelChecks (M : Model m) (s : Statement) (T : Trace m) : Prop where
  embed : ∀ t, t < s.generated.length →
    T.producer t 0 = token_embd M (context s t)
  capacity : ∀ t, t < s.generated.length → (context s t).length * 8192 ≤ 2^m
  blocks : ∀ t, t < s.generated.length → ∀ l : Fin 40,
    Runs T.panels (M.block l (context s t) (T.consumer t l.castSucc)) (T.producer t l.succ)
  head : ∀ t (ht : t < s.generated.length),
    HeadRows M T.panels T.cone (context s t) (T.consumer t (Fin.last 40)) s.generated[t]

def Linked (s : Statement) (T : Trace m) :=
  ∀ t, t < s.generated.length → ∀ l, T.producer t l = (T.pinned t l).hidden ∧
    T.consumer t l = (T.pinned t l).hidden

def Agrees (M : Model m) (s : Statement) (T : Trace m) :=
  evalFullQwen4 M s.prompt s.generated.length = s.generated ∧
  ∀ t, t < s.generated.length → ∀ l : Fin 41,
    (T.pinned t l).hidden = trajectory M (context s t) l.val

/-- Deterministic consequences of the checked arithmetic and wiring. -/
structure LocalChecks (M : Model m) (s : Statement) (T : Trace m) : Prop where
  embed : ∀ t, t < s.generated.length → T.producer t 0 = token_embd M (context s t)
  blocks : ∀ t, t < s.generated.length → ∀ l : Fin 40,
    (M.block l (context s t) (T.consumer t l.castSucc)).eval M.weights = T.producer t l.succ
  head : ∀ t (ht : t < s.generated.length),
    Winner (lm_head M (context s t) (T.consumer t (Fin.last 40))) s.generated[t]

theorem LocalChecks.agrees {M : Model m} {s : Statement} {T : Trace m}
    (localRows : LocalChecks M s T) (link : Linked s T) : Agrees M s T := by
  have state (t : Nat) (ht : t < s.generated.length) (l : Fin 41) :
      (T.pinned t l).hidden = trajectory M (context s t) l.val := by
    induction l using Fin.induction with
    | zero => exact (link t ht 0).1.symm.trans (localRows.embed t ht)
    | succ i ih =>
      rw [Fin.val_succ, trajectory, dite_eq_left i.isLt, ← (link t ht i.succ).1]
      have step := localRows.blocks t ht i
      rw [(link t ht i.castSucc).2, ih] at step
      exact step.symm
  have generated (t : Nat) (ht : t ≤ s.generated.length) :
      evalFullQwen4 M s.prompt t = s.generated.take t := by
    induction t with
    | zero => simp [evalFullQwen4]
    | succ t ih =>
      have h : t < s.generated.length := ht
      have win := localRows.head t h
      rw [(link t h _).2, state t h] at win
      rw [evalFullQwen4, ih (by omega), List.take_succ_eq_append_getElem h]
      exact congrArg (fun w => s.generated.take t ++ [w]) (winner_unique (greedy_wins _ _) win)
  exact ⟨(generated _ (Nat.le_refl _)).trans List.take_length, state⟩

theorem hidden_trajectory_exact {M : Model m} {s : Statement} {T : Trace m}
    (localRows : PanelChecks M s T) (ok : Accurate M.weights T.panels)
    (bits : BooleanCone T.cone) (link : Linked s T) : Agrees M s T := by
  exact LocalChecks.agrees ⟨localRows.embed,
    fun t ht i => runs_sound ok (localRows.blocks t ht i),
    fun t ht => head_sound ok bits (localRows.head t ht)⟩ link

/-! ## Sealed public-coin experiment

Fix the extracted local trace and panels before any draws. An opening
response may depend on the entire draw. The key commits to a concatenation
of the activation and private blinding coordinates via the four-limb root.
The binding reduction needs no assumption about the distribution of the
blinds. Privacy of a concrete key and sampler is a separate requirement.
-/

open Slot PositiveConeGram.GameExtractor
attribute [local instance] Semiring.natCast Ring.intCast

def Opening.vector (o : Opening m) : Vec :=
  fun i => if h : i < 2^m then o.hidden ⟨i,h⟩ else o.blind (i - 2^m)

structure Commitment where
  key : Key
  pads : Nat
  large : 131070 < key.q
  fresh : 0 < pads

def Com (k : Commitment) (o : Opening m) : Vec :=
  k.key.root (2^m + k.pads) o.vector

def OpensAt (k : Commitment) (u : Vec) (o : Opening m) :=
  Small (4 * (2^m + k.pads)) 65535 (digitDecomp o.vector) ∧
  ∀ r, r < k.key.rows → Com k o r = u r

def Breaks (k : Commitment) (x y : Opening m) :=
  Collision k.key (4 * (2^m + k.pads)) 131070
    (fun i => digitDecomp x.vector i - digitDecomp y.vector i)

theorem hidden_binding_or_msis {k : Commitment} {u : Vec} {x y : Opening m}
    (hx : OpensAt k u x) (hy : OpensAt k u y) :
    x.hidden = y.hidden ∨ Breaks k x y := by
  rcases roots_bind (n := 2^m + k.pads) (x := x.vector) (y := y.vector) (u := u) k.large hx hy with eq|col
  · left
    funext i
    have h := eq i.val (Nat.lt_of_lt_of_le i.isLt (Nat.le_add_right ..))
    simpa only [Opening.vector,i.isLt,↓reduceDIte] using h
  · exact .inr col

def table (x : Hidden m) (i : Nat) : E4 :=
  if h : i < 2^m then embedE4 (x ⟨i,h⟩) else 0

def Fits (x : Hidden m) := ∀ i, (x i).natAbs ≤ 2^31

private theorem distinct_tables {x y : Hidden m} (hx : Fits x) (hy : Fits y) (ne : x ≠ y) :
    ∃ i, i < 2^m ∧ table x i + (-1 : E4) * table y i ≠ 0 := by
  apply Classical.byContradiction
  intro h
  apply ne
  funext i
  have eq : table x i.val + (-1 : E4) * table y i.val = 0 :=
    Classical.byContradiction fun nz => h ⟨_,i.isLt,nz⟩
  simp only [table,i.isLt,↓reduceDIte] at eq
  have e : embedE4 (x i - y i) = 0 := by
    unfold embedE4 at *
    rw [Ring.intCast_sub]
    grind only
  have res := residueE4 _ e
  have := hx i
  have := hy i
  unfold P60 at res
  omega

structure MatrixCoins where
  tape : List Alpha
  gamma : E4
  r : List E4

structure Draw where
  point : Nat → Fin 41 → List E4
  alpha : Nat → Vec
  weights : Address → MatrixCoins

abbrev Response (m : Nat) := Nat → Fin 41 → Opening m

def played (P : Panels) (p : Address) : Play :=
  fun h => if h.length < 64 then P p h.length else zeroPanel

def weightTest (W : Bank) (P : Panels) (p : Address) (c : MatrixCoins) : Bool :=
  verify p.n (W p) (logFolds 1024 (played P p) c.tape) c.gamma c.r

/-- The active set is finite. Outside this list no nonzero panel can
supply a column to any local program. -/
structure Sealed (M : Model m) (k : Commitment) (s : Statement) (T : Trace m)
    (active : List Address) : Prop where
  pinned : ∀ t, t < s.generated.length → ∀ l, OpensAt k (s.root t l) (T.pinned t l)
  range : ∀ t, t < s.generated.length → ∀ l,
    Fits (T.pinned t l).hidden ∧ Fits (T.producer t l) ∧ Fits (T.consumer t l)
  inactive : ∀ p, p ∉ active → ∀ e, T.panels p e = zeroPanel
  safe : ∀ p ∈ active, ∀ e, e < 64 →
    NoWrap p.m.val p.n 1024 (M.weights p) (T.panels p e)

structure Accepted (M : Model m) (k : Commitment) (s : Statement) (T : Trace m)
    (active : List Address) (d : Draw) (o : Response m) : Prop where
  panelRows : PanelChecks M s T
  matrices : ∀ p ∈ active, weightTest M.weights T.panels p (d.weights p) = true
  gram : gramZeroBool 1024 18 T.cone.error d.alpha = true
  links : ∀ t, t < s.generated.length → ∀ l,
    OpensAt k (s.root t l) (o t l) ∧
    mle (table (T.producer t l)) (d.point t l) = mle (table (o t l).hidden) (d.point t l) ∧
    mle (table (T.consumer t l)) (d.point t l) = mle (table (o t l).hidden) (d.point t l)

def CollisionEvent (k : Commitment) (s : Statement) (T : Trace m) (o : Response m) :=
  ∃ t, t < s.generated.length ∧ ∃ l, Breaks k (T.pinned t l) (o t l)

/-! ### Counting with multiplicity

A joint experiment only needs the indicated marginals. Correlation
between different tests is allowed. Each marginal is specified for
*every* Boolean test, before choosing any faulty index. -/

variable {Ω : Type}

open Classical in
noncomputable def chance (coins : List Ω) (event : Ω → Prop) : Frac :=
  Frac.ofDiv (coins.filter fun w => decide (event w)).length coins.length

def matrixLaw (p : Address) (test : MatrixCoins → Bool) :=
  let tapes := tuples (masks 1024) 64
  Frac.ofDiv (tapes.map fun tape => (field.map fun g =>
    ((tuples field p.m.val).filter (fun r => test ⟨tape,g,r⟩)).length).sum).sum
    (tapes.length * (field.length * field.length^p.m.val))

def gramLaw (test : (Nat → Vec) → Bool) :=
  Frac.ofDiv (sumOverMat int8ChallengeAlphabet 1024 18 (fun a => if test a then 1 else 0))
    (int8ChallengeAlphabet.length^(1024*18))

def pointLaw (m : Nat) (test : List E4 → Bool) :=
  Frac.ofDiv ((tuples field m).filter test).length (field.length^m)

def SameMass (a b : Frac) := a.num * b.den = b.num * a.den

structure Uniform (coins : List Ω) (draw : Ω → Draw) (m : Nat) : Prop where
  live : 0 < coins.length
  point : ∀ t l test, SameMass
    (chance coins fun w => test ((draw w).point t l) = true) (pointLaw m test)
  gram : ∀ test, SameMass (chance coins fun w => test (draw w).alpha = true) (gramLaw test)
  matrix : ∀ p test, SameMass
    (chance coins fun w => test ((draw w).weights p) = true) (matrixLaw p test)

private theorem subevent {coins : List Ω} (live : 0 < coins.length)
    {a b : Ω → Prop} (h : ∀ w, a w → b w) : chance coins a ≤ chance coins b := by
  classical
  have le (xs : List Ω) :
      (xs.filter fun w => decide (a w)).length ≤ (xs.filter fun w => decide (b w)).length := by
    induction xs with
    | nil => exact Nat.le_refl _
    | cons w xs ih =>
      have := h w
      by_cases ha : a w <;> by_cases hb : b w <;> simp [ha,hb] at * <;> omega
  simp only [chance, Frac.ofDiv, live, ↓reduceDIte, Frac.le_def]
  exact Nat.mul_le_mul_right _ (le coins)

private theorem split_event {coins : List Ω} (live : 0 < coins.length)
    (a b : Ω → Prop) :
    chance coins a ≤ chance coins (fun w => a w ∧ ¬ b w) + chance coins b := by
  classical
  let c := fun w => a w ∧ ¬ b w
  let count := fun (xs : List Ω) (f : Ω → Prop) => (xs.filter fun w => decide (f w)).length
  have le (xs : List Ω) : count xs a ≤ count xs c + count xs b := by
    induction xs with
    | nil => exact Nat.le_refl _
    | cons w xs ih =>
      by_cases ha : a w <;> by_cases hb : b w <;> simp [count,c,ha,hb] at * <;> omega
  simp only [chance, Frac.ofDiv, live, ↓reduceDIte, Frac.le_def]
  change count coins a * (coins.length * coins.length) ≤
    (count coins c * coins.length + count coins b * coins.length) * coins.length
  rw [← Nat.add_mul, ← Nat.mul_assoc]
  exact Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _ (le coins))

private theorem impossible {coins : List Ω} (live : 0 < coins.length)
    {a : Ω → Prop} (h : ∀ w, ¬ a w) (f : Frac) : chance coins a ≤ f := by
  classical
  have eq : (coins.filter fun w => decide (a w)) = [] := by
    apply List.filter_eq_nil_iff.mpr
    intro w _
    simp [h w]
  simp [chance, eq, Frac.ofDiv, live, Frac.le_def]

private theorem left_le (a b : Frac) : a ≤ a+b := by
  rw [Frac.le_def]
  change a.num * (a.den * b.den) ≤ (a.num * b.den + b.num * a.den) * a.den
  rw [Nat.mul_comm a.den, ← Nat.mul_assoc]
  exact Nat.mul_le_mul_right _ (Nat.le_add_right ..)

private theorem right_le (a b : Frac) : b ≤ a+b := by
  rw [Frac.le_def]
  change b.num * (a.den * b.den) ≤ (a.num * b.den + b.num * a.den) * b.den
  rw [← Nat.mul_assoc]
  exact Nat.mul_le_mul_right _ (Nat.le_add_left ..)

/-! ### Soundness of the three kinds of draw -/

def weightError := Frac.ofDiv 64 (255^18) + Frac.ofDiv (63+18) (P60^4)
def gramError := epsGramExact 255 18
def linkError (m : Nat) := Frac.ofDiv m (P60^4)
def algebraicError (m : Nat) := weightError + gramError + linkError m

private theorem mono_num {a b d : Nat} (le : a ≤ b) :
    Frac.ofDiv a d ≤ Frac.ofDiv b d := by
  unfold Frac.ofDiv
  split
  · exact Nat.mul_le_mul_right _ le
  · exact Frac.le_refl _

variable {coins : List Ω} {draw : Ω → Draw} {M : Model m} {k : Commitment}
  {s : Statement} {T : Trace m} {active : List Address} {response : Ω → Response m}

private theorem SameMass.le {a b : Frac} (h : SameMass a b) : a ≤ b :=
  Nat.le_of_eq h

private theorem weight_bound (uniform : Uniform coins draw m)
    (frozen : Sealed M k s T active) (wrong : ¬ Accurate M.weights T.panels)
    {event : Ω → Prop}
    (pass : ∀ w, event w → Accepted M k s T active (draw w) (response w)) :
    chance coins event ≤ weightError := by
  classical
  have witness : ∃ (p : Address) (e : Nat), e < 64 ∧ ∃ i, i < 2^p.m.val ∧ ∃ t, t < 1024 ∧
      (T.panels p e).Y i t ≠ mm p.n (M.weights p) (T.panels p e).X i t := by
    apply Classical.byContradiction
    intro h
    exact wrong fun p e he i hi t ht => Classical.byContradiction fun ne =>
      h ⟨p,e,he,i,hi,t,ht,ne⟩
  obtain ⟨p,e,he,i,hi,t,ht,ne⟩ := witness
  have live : p ∈ active := by
    apply Classical.byContradiction
    intro dead
    apply ne
    rw [frozen.inactive p dead]
    have z (n : Nat) : mm n (M.weights p) zeroPanel.X i t = 0 := by
      unfold mm
      induction n with
      | zero => rfl
      | succ n ih => rw [total, ih]; simp [zeroPanel]
    rw [z]; rfl
  have h := fixed_session_acceptance p.m.val p.n 1024 64 (M.weights p) (T.panels p)
    (frozen.safe p live) ⟨e,he,i,hi,t,ht,ne⟩
  let test := weightTest M.weights T.panels p
  have bound : chance coins (fun w => test ((draw w).weights p) = true) ≤ matrixLaw p test :=
    SameMass.le (uniform.matrix p test)
  apply Frac.le_trans (subevent uniform.live (fun w hw => (pass w hw).matrices p live))
  apply Frac.le_trans bound
  exact Frac.le_trans h (Frac.add_le_add (Frac.le_refl _) (mono_num
    (show (64-1)+p.m.val ≤ 63+18 by omega)))

private theorem gram_bound (uniform : Uniform coins draw m)
    (wrong : ¬ BooleanCone T.cone) {event : Ω → Prop}
    (pass : ∀ w, event w → Accepted M k s T active (draw w) (response w)) :
    chance coins event ≤ gramError := by
  have nz : IsNonzeroMat 1024 T.cone.error :=
    Classical.byContradiction fun h => wrong (boolean_of_gram h)
  let test := gramZeroBool 1024 18 T.cone.error
  have bound : chance coins (fun w => test (draw w).alpha = true) ≤ gramLaw test :=
    SameMass.le (uniform.gram test)
  apply Frac.le_trans (subevent uniform.live (fun w hw => (pass w hw).gram))
  apply Frac.le_trans bound
  have h := (gram_zero_prob_theorem_2_1 int8ChallengeAlphabet int8ChallengeAlphabet_nodup
    (by rw [int8ChallengeAlphabet_length]; decide) 1024 18 (by decide)
    T.cone.error (cone_symm _) nz).1
  unfold gramError
  rw [← int8ChallengeAlphabet_length]
  exact h

private theorem count_to_frac {q hits : Nat} (pos : 0 < q)
    (cap : hits ≤ m * q^(m-1)) :
    Frac.ofDiv hits (q^m) ≤ Frac.ofDiv m q := by
  apply Frac.le_trans (mono_num cap)
  simp only [Frac.ofDiv, Nat.pow_pos pos, pos, ↓reduceDIte, Frac.le_def]
  cases m with
  | zero => simp
  | succ m =>
    rw [Nat.succ_sub_one, Nat.pow_succ, Nat.mul_assoc]
    exact Nat.le_refl _

/-- A single mismatching integer coordinate suffices. A field comparison
alone would be unsound for inputs differing by a multiple of P60. -/
theorem hidden_mle_sound (uniform : Uniform coins draw m) (t : Nat) (l : Fin 41)
    {x y : Hidden m} (hx : Fits x) (hy : Fits y) (ne : x ≠ y) :
    chance coins (fun w => mle (table x) ((draw w).point t l) =
      mle (table y) ((draw w).point t l)) ≤ linkError m := by
  let diff := fun i => table x i + (-1 : E4) * table y i
  let test := fun rs => decide (mle diff rs = 0)
  have eq (r : List E4) (h : mle (table x) r = mle (table y) r) : test r = true := by
    apply _root_.decide_eq_true
    unfold diff
    rw [mle_lin,h]
    grind only
  have bound : chance coins (fun w => test ((draw w).point t l) = true) ≤ pointLaw m test :=
    SameMass.le (uniform.point t l test)
  refine Frac.le_trans (b := chance coins (fun w => test ((draw w).point t l) = true))
    (subevent uniform.live (fun w hw => eq ((draw w).point t l) hw)) (Frac.le_trans bound ?_)
  obtain ⟨nd,len,_⟩ := full_field_draw
  have pos : 0 < field.length := by rw [len]; decide
  have cap := mle_zero_count_le field nd m diff (distinct_tables hx hy ne)
  have h := count_to_frac pos cap
  unfold linkError
  rw [← len]
  exact h

private theorem link_bound (uniform : Uniform coins draw m)
    (frozen : Sealed M k s T active) (wrong : ¬ Linked s T) {event : Ω → Prop}
    (pass : ∀ w, event w → Accepted M k s T active (draw w) (response w))
    (noBreak : ∀ w, event w → ¬ CollisionEvent k s T (response w)) :
    chance coins event ≤ linkError m := by
  classical
  have mismatch : ∃ t, t < s.generated.length ∧ ∃ l,
      T.producer t l ≠ (T.pinned t l).hidden ∨ T.consumer t l ≠ (T.pinned t l).hidden := by
    apply Classical.byContradiction
    intro none
    apply wrong
    intro t ht l
    exact ⟨Classical.byContradiction fun ne => none ⟨t,ht,l,.inl ne⟩,
      Classical.byContradiction fun ne => none ⟨t,ht,l,.inr ne⟩⟩
  obtain ⟨t,ht,l,ne⟩ := mismatch
  obtain ⟨hp,ha,hb⟩ := frozen.range t ht l
  have links (w : Ω) (hw : event w) :
      let r := (draw w).point t l
      mle (table (T.producer t l)) r = mle (table (T.pinned t l).hidden) r ∧
      mle (table (T.consumer t l)) r = mle (table (T.pinned t l).hidden) r := by
    obtain ⟨op,ea,eb⟩ := (pass w hw).links t ht l
    have binding := (hidden_binding_or_msis (frozen.pinned t ht l) op).resolve_right
      (fun col => noBreak w hw ⟨t,ht,l,col⟩)
    rw [← binding] at ea eb
    exact ⟨ea,eb⟩
  rcases ne with ne|ne
  · exact Frac.le_trans (subevent uniform.live fun w hw => (links w hw).1)
      (hidden_mle_sound uniform t l ha hp ne)
  · exact Frac.le_trans (subevent uniform.live fun w hw => (links w hw).2)
      (hidden_mle_sound uniform t l hb hp ne)

/-- False acceptance, including wrong *intermediate* states, for the
fixed extracted trace. Since all checks must pass, one can fix a bad
address or edge before the coins. No independence between edges and
no multiplier for the number of layers or matrices is needed. -/
theorem full_transformer_reduction (uniform : Uniform coins draw m)
    (frozen : Sealed M k s T active) (answer : Ω → Response m) :
    chance coins (fun w => Accepted M k s T active (draw w) (answer w) ∧ ¬ Agrees M s T) ≤
    algebraicError m + chance coins (fun w => CollisionEvent k s T (answer w)) := by
  let fail := fun w => Accepted M k s T active (draw w) (answer w) ∧ ¬ Agrees M s T
  let coll := fun w => CollisionEvent k s T (answer w)
  let bad := fun w => fail w ∧ ¬ coll w
  have pass (w : Ω) (hw : bad w) := hw.1.1
  apply Frac.le_trans (split_event uniform.live fail coll)
  refine Frac.add_le_add ?_ (Frac.le_refl _)
  by_cases accurate : Accurate M.weights T.panels
  · by_cases bits : BooleanCone T.cone
    · by_cases link : Linked s T
      · exact impossible uniform.live (a := bad) (fun w h => h.1.2
          (hidden_trajectory_exact (pass w h).panelRows accurate bits link)) _
      · exact Frac.le_trans (link_bound uniform frozen link pass (fun _ h => h.2)) (right_le ..)
    · exact Frac.le_trans (gram_bound uniform bits pass)
        (Frac.le_trans (right_le ..) (left_le ..))
  · exact Frac.le_trans (weight_bound uniform frozen accurate pass)
      (Frac.le_trans (left_le ..) (left_le ..))

theorem full_transformer_error_budget (dims : m ≤ 40) {msis : Frac}
    (binding : msis ≤ Frac.twoNeg 130) :
    algebraicError m + msis < Frac.twoNeg 128 := by
  have cap : algebraicError 40 + Frac.twoNeg 130 < Frac.twoNeg 128 := by decide +kernel
  exact Frac.lt_of_le_of_lt
    (Frac.add_le_add (Frac.add_le_add (Frac.le_refl _) (mono_num dims)) binding) cap

/-- K = 1024, τ = 18, uniform E4 challenges. The computational term
bounds the probability of actually producing a bounded collision in
this experiment. It is an explicit security assumption. -/
theorem full_transformer_hidden_chain_sound (uniform : Uniform coins draw m)
    (frozen : Sealed M k s T active) (answer : Ω → Response m) (dims : m ≤ 40)
    (binding : chance coins (fun w => CollisionEvent k s T (answer w)) ≤ Frac.twoNeg 130) :
    let error := algebraicError m + chance coins (fun w => CollisionEvent k s T (answer w))
    chance coins (fun w => Accepted M k s T active (draw w) (answer w) ∧ ¬ Agrees M s T) ≤
      error ∧ error < Frac.twoNeg 128 :=
  ⟨full_transformer_reduction uniform frozen answer, full_transformer_error_budget dims binding⟩


/-! ## Q20 integer decoder

The concrete instance below takes decoded integer matrices, their row
shifts, the remaining tensor entries and the fixed lookup tables as data.
The layer-major evaluator rebuilds each causal cache from the beginning
of the prefix. The graph uses rounded rank-one recalls, and rounds the
softmax probabilities before the value dot product.
-/

def Program.bind {β : Type} (f : α → Program β) : Program α → Program β
  | .done x => f x
  | .route score g => .route score fun ids => (g ids).bind f
  | .linear p count x g => .linear p count x fun y => (g y).bind f
  | .norm x n g => .norm x n fun y => (g y).bind f
  | .inverse D S g => .inverse D S fun y => (g y).bind f
  | .channel x a s k g => .channel x a s k fun y => (g y).bind f
  | .ratio n d g => .ratio n d fun y => (g y).bind f
  | .attention t e v g => .attention t e v fun y => (g y).bind f
  | .recurrent d t c init a b v k q g =>
    .recurrent d t c init a b v k q fun y => (g y).bind f

instance : Monad Program where
  pure := .done
  bind p f := p.bind f

namespace Q20

abbrev Row := Array Int
abbrev History := Array Row

inductive Lut where
  | silu | sigmoid | softplus | exp

structure Weights where
  matrices : Bank
  shift : Address → Nat → Nat
  tensor : String → Nat → Int
  sample : Lut → Nat → Int
  phase : Nat → Int × Int
  multiplier : Nat → Nat
  offset : Nat → Nat
  size : Nat → Nat
  eos : Token

private def get (x : Row) (i : Nat) := x.getD i 0
private def row (n : Nat) (f : Vec) := (Array.range n).map f
private def slice (x : Row) (i d : Nat) := x.extract (i*d) ((i+1)*d)
private def sat (x : Int) := max (-(2^31)) (min (2^31-1) x)
private def add (x y : Int) := sat (x+y)
private def sub (x y : Int) := sat (x-y)
private def mul (x y : Int) := roundShift (x*y) 20
private def dot20 (x y : Row) :=
  roundShift ((Array.zipWith (· * ·) x y).foldl (· + ·) 0) 20

private def lut (W : Weights) (kind : Lut) (x : Int) :=
  let i := x.natAbs / 16384
  let r : Int := x.natAbs % 16384
  let sample := fun j => if j < 1024 then W.sample kind j else 0
  let y := roundShift ((16384-r)*sample i + r*sample (i+1)) 14
  if x ≤ 0 then y else
    match kind with
    | .exp => 2^20
    | .sigmoid => 2^20 - y
    | .silu | .softplus => add x y

private def softmax (W : Weights) (x : Row) : Program Row := do
  let top := x.foldl max (-(2^31))
  let e := x.map fun z => lut W .exp (sub z top)
  let mass := (e.foldl (· + ·) 0).toNat
  e.mapM fun z => Program.ratio (z * 2^20) mass .done

private def top (x : Row) (k : Nat) : Array Nat :=
  let le := fun i j => decide (get x j < get x i ∨ (get x j = get x i ∧ i ≤ j))
  (((List.range x.size).mergeSort le).take k).toArray

private def linear (W : Weights) (name : String) (count : Nat) (x : Row) (first := 0) :
    Program Row :=
  let p : Address := ⟨name,first,x.size,⟨min 18 ((count-1).log2+1),by omega⟩⟩
  .linear p count (get x) fun y => .done (row count fun i =>
    if hi : i < 2^p.m.val then roundShift (y ⟨i,hi⟩) (W.shift p i) else 0)

private def norm (W : Weights) (name : String) (x : Row) (width : Nat)
    (l2 := false) : Program Row := do
  let ys ← (Array.range (x.size / width)).mapM fun i =>
    Program.norm (slice x i width).toList (if l2 then 1 else width) (fun y => .done y.toArray)
  if l2 then return ys.flatten
  return ys.flatten.mapIdx fun i y => mul y (W.tensor name (if width = 2048 then i else i % width))

private def conv (W : Weights) (name : String) (old : History) (x : Row) (stride : Nat) :=
  let h := old.push x
  row x.size fun i =>
    let taps := row 4 fun j =>
      let lag := (3-j)*stride
      if lag < h.size then get (h.getD (h.size-1-lag) #[]) i else 0
    lut W .silu (dot20 taps (row 4 fun j => W.tensor name (4*i+j)))

private def pleRow (W : Weights) (tokens : List Token) (h : Nat) :=
  let rev := tokens.reverse
  let t := fun i => rev.getD i W.eos
  let a : Nat → Nat := fun i => (if i = 2 ∧ t 1 = W.eos then W.eos else t i).val * W.multiplier i % 2^64
  let hash := if h < 8 then a 0 ^^^ a 1 else a 0 ^^^ a 1 ^^^ a 2
  W.offset h + hash % W.size h

private def ple (W : Weights) (old : History) (tokens : List Token) (x : Row) :
    Program (Row × History) := do
  let embed := row 2048 fun i =>
    W.tensor "per_layer_token_embd.weight" (128 * pleRow W tokens (i/128) + i%128)
  let key ← linear W "blk.1.ple_key.weight" 8192 embed
  let value ← linear W "blk.1.ple_value.weight" 2048 embed
  let k ← norm W "blk.1.ple_norm_key.weight" key 2048
  let q ← norm W "blk.1.ple_norm_query.weight" x 2048
  let gates := row 4 fun h =>
    let score := mul (dot20 (slice k h 2048) (slice q h 2048)) 23170
    let mag := inverseScale 1 (max (score.natAbs * 2^20) 1099512)
    lut W .sigmoid (score.sign * mag)
  let gated := row 8192 fun i => mul (get gates (i/2048)) (get value (i%2048))
  let n ← norm W "blk.1.ple_norm_conv.weight" gated 2048
  let c := conv W "blk.1.ple_conv1d.weight" old n 3
  return (Array.zipWith add (Array.zipWith add x gated) c, old.push n)

private def mixer (W : Weights) (name : String) (x : Row) (inject : Bool) :
    Program (Row × Row) := do
  let n ← norm W (name ++ "_norm.weight") x 2048
  let suffix := if inject then "_down_inject.weight" else "_down.weight"
  let down ← linear W (name ++ suffix) (if inject then 260 else 256) n
  let mid := (down.extract 0 256).map fun z => lut W .silu (roundShift z 2)
  let up ← linear W (name ++ "_up.weight") 8192 mid
  let mixed := row 2048 fun j =>
    let vs := row 4 fun h =>
      let i := h*2048+j
      mul (get n i) (lut W .sigmoid (get up i))
    roundShift (vs.foldl add 0) 2
  return (mixed, down.extract 256)

private def combine (W : Weights) (x out inject : Row) :=
  row 8192 fun i =>
    let y := lut W .sigmoid (roundShift (get inject (i/2048)) 2)
    add (get x i) (mul (add y y) (get out (i%2048)))

private def moe (W : Weights) (name : String) (x : Row) : Program Row := do
  let scores ← linear W (name ++ "ffn_gate_inp.weight") 256 x
  let chosen := (← Program.route (get scores) .done).toArray
  let ps ← softmax W (chosen.map (get scores))
  let shared ← linear W (name ++ "ffn_gate_inp_shexp.weight") 1 x
  let routes := (chosen.zip ps).push (256,lut W .sigmoid (get shared 0))
  routes.foldlM (init := Array.replicate 2048 0) fun acc (e,p) => do
    let suffix := if e = 256 then "_shexp.weight" else "_exps.weight"
    let run := fun role n z => linear W (name ++ "ffn_" ++ role ++ suffix) n z (e%256*n)
    let gate ← run "gate" 512 x
    let up ← run "up" 512 x
    let down ← run "down" 2048 (Array.zipWith mul (gate.map (lut W .silu)) up)
    return Array.zipWith (fun a d => add a (mul p d)) acc down

private structure Cache where
  pleRows : History := #[]
  convRows : History := #[]
  keys : History := #[]
  values : History := #[]
  decays : History := #[]
  indexRows : History := #[]
  blocks : History := #[]

/-- Contract after rounding the decayed coefficient, once per head. -/
private def recallHead (s : Cache) (h : Nat) (x : Row) : Row :=
  let coeff := Array.zipWith (fun k decay =>
    mul (dot20 x (slice k (h%16) 128)) (get decay h)) s.keys s.decays
  row 128 fun i => dot20 coeff (s.values.map fun v => get v (128*h+i))

private def gdn (W : Weights) (name : String) (old : Cache) (x : Row) :
    Program (Row × Cache) := do
  let packed ← linear W (name ++ "attn_qkv_gate.weight") 12288 x
  let ba ← linear W (name ++ "ssm_beta_alpha.weight") 64 x
  let pre := packed.extract 0 8192
  let c := conv W (name ++ "ssm_conv1d.weight") old.convRows pre 1
  let beta := (ba.extract 0 32).map (lut W .sigmoid)
  let a := row 32 fun h =>
    let dt := W.tensor (name ++ "ssm_dt.bias") h
    let rate := lut W .softplus (add (get ba (32+h)) dt)
    lut W .exp (mul (W.tensor (name ++ "ssm_a") h) rate)
  let query ← norm W "" (c.extract 0 2048) 128 true
  let q := query.map fun y => mul y 92682
  let k ← norm W "" (c.extract 2048 4096) 128 true
  let v := c.extract 4096
  let decayed := {old with decays := old.decays.map (Array.zipWith mul a)}
  let delta := (Array.range 32).flatMap fun h =>
    let mem := recallHead decayed h (slice k (h%16) 128)
    Array.zipWith (fun z u => mul (get beta h) (sub z u)) (slice v h 128) mem
  let s := {decayed with
    convRows := old.convRows.push pre
    keys := old.keys.push k
    values := old.values.push delta
    decays := decayed.decays.push (Array.replicate 32 (2^20))}
  let ctx := (Array.range 32).flatMap fun h => recallHead s h (slice q (h%16) 128)
  let z ← norm W (name ++ "ssm_norm.weight") ctx 128
  let y := Array.zipWith mul z ((packed.extract 8192).map (lut W .sigmoid))
  let out ← linear W (name ++ "ssm_out.weight") 2048 y
  return (out,s)

private def cmul (u v : Int × Int) :=
  let shift := fun x : Int => x.sign * ((x.natAbs + 2^47) / 2^48 : Nat)
  (shift (u.1*v.1 - u.2*v.2), shift (u.1*v.2 + u.2*v.1))

private def phasePow (p r : Int × Int) (n : Nat) : Int × Int :=
  if n = 0 then r
  else phasePow (cmul p p) (if n%2 = 1 then cmul r p else r) (n/2)
termination_by n
decreasing_by omega

private def rotate (W : Weights) (pos width : Nat) (x : Row) : Row :=
  let phase := (Array.range 32).map fun j =>
    let p := phasePow (W.phase j) (2^48,0) pos
    (roundShift p.1 28, roundShift p.2 28)
  row x.size fun i =>
    let j := i%width
    let (cos,sin) := phase.getD (j%32) (0,0)
    if j < 32 then sub (mul (get x i) cos) (mul (get x (i+32)) sin)
    else if j < 64 then add (mul (get x (i-32)) sin) (mul (get x i) cos)
    else get x i

private def selectBlocks (q : Row) (blocks : History) (len : Nat) : Array Nat :=
  if blocks.size ≤ 512 then Array.range len else
  let scores := blocks.map fun key =>
    let relu := row 4 fun h => max 0 (dot20 (slice q h 128) key)
    mul (relu.foldl add 0) 92682
  let order := (top scores 512).toList.mergeSort
  let live := order.toArray.flatMap fun j => (Array.range 4).map (4*j + ·)
  let start := 4*blocks.size
  live ++ (Array.range (len-start)).map (start + ·)

private def gqa (W : Weights) (name : String) (old : Cache) (x : Row) (pos : Nat) :
    Program (Row × Cache) := do
  let run := fun role n => linear W (name ++ role ++ ".weight") n x
  let packed ← run "attn_q" 8192
  let qs := (Array.range 16).flatMap fun h => slice packed (2*h) 256
  let gates := (Array.range 16).flatMap fun h => slice packed (2*h+1) 256
  let q := rotate W pos 256 (← norm W (name ++ "attn_q_norm.weight") qs 256)
  let k := rotate W pos 256 (← norm W (name ++ "attn_k_norm.weight") (← run "attn_k" 512) 256)
  let v ← run "attn_v" 512
  let iq ← run "indexer.q_proj" 512
  let indexQ := rotate W pos 128 (← norm W (name ++ "indexer.q_norm.weight") iq 128)
  let idx := old.indexRows.push (← run "indexer.k_proj" 128)
  let (indexRows,blocks) ← if idx.size = 4 then do
      let pooled := row 128 fun j => roundShift (idx.foldl (fun a z => add a (get z j)) 0) 2
      let unit ← norm W (name ++ "indexer.k_norm.weight") pooled 128
      pure (#[],old.blocks.push (rotate W (pos-3) 128 unit))
    else pure (idx,old.blocks)
  let keys := old.keys.push k
  let values := old.values.push v
  let chosen := selectBlocks indexQ blocks keys.size
  let heads ← (Array.range 16).mapM fun h => do
    let query := slice q h 256
    let scores := chosen.map fun j =>
      roundShift (dot20 query (slice (keys.getD j #[]) (h/8) 256)) 4
    let ps ← softmax W scores
    pure (row 256 fun i => dot20 ps
      (chosen.map fun j => get (values.getD j #[]) ((h/8)*256+i)))
  let y := Array.zipWith mul heads.flatten (gates.map (lut W .sigmoid))
  let out ← linear W (name ++ "attn_output.weight") 2048 y
  return (out,{old with keys,values,indexRows,blocks})

private def tokenBlock (W : Weights) (l : Fin 40) (tokens : List Token)
    (old : Cache) (input : Row) : Program (Row × Cache) := do
  let name := "blk." ++ toString l.val ++ "."
  let (x,pleRows) ← if l.val = 1 then ple W old.pleRows tokens input else pure (input,old.pleRows)
  let (h,gates) ← mixer W (name ++ "hc_attn") x true
  let (attn,s) ← if l.val % 4 = 3 then gqa W name old h (tokens.length-1) else gdn W name old h
  let res := combine W x attn gates
  let (z,inject) ← mixer W (name ++ "hc_ffn") res true
  let out ← moe W name z
  return (combine W res out inject,{s with pleRows})

private def unpack (x : Hidden m) (t : Nat) : Row :=
  row 8192 fun i => if hi : 8192*t+i < 2^m then x ⟨_,hi⟩ else 0

private def layer (W : Weights) (l : Fin 40) (tokens : List Token) (x : Hidden m) :
    Program (Hidden m) := do
  let (_,ys) ← (Array.range tokens.length).foldlM
    (init := (({} : Cache), (#[] : History))) fun (s,out) t => do
      let (y,s') ← tokenBlock W l (tokens.take (t+1)) s (unpack x t)
      pure (s',out.push y)
  return fun i => get (ys.getD (i.val/8192) #[]) (i.val%8192)

/-- Decoder blocks 0 through 39. Only the last position is read by
the main vocabulary head. The separate draft head is outside this graph. -/
def model (W : Weights) (m : Nat) : Model m where
  weights := W.matrices
  embedding t i := W.tensor "token_embd.weight" (t.val*2048+i.val)
  block := layer W
  mixer tokens x := do
    let (mixed,_) ← mixer W "output_hc" (unpack x (tokens.length-1)) false
    return get mixed
  headId := "output.weight"
  mode := .q20 fun i => W.shift (headAddress "output.weight") i.val

end Q20

/-! ## Signed projection headroom for the concrete graph

At width 8192, two signed minima give a dot product of exactly 2^59.
A symmetric 2^59 magnitude check on both sides would lose 399 units.
The negative endpoint is strictly smaller in magnitude.
-/

def RawRange (n : Nat) (z : Int) :=
  -(n : Int) * (32768 * (2^31-1)) ≤ z ∧ z ≤ (n : Int) * (32768 * 2^31)

structure PanelRange (p : Address) (W : Matrix Int) (e : Panel) : Prop where
  width : p.n ≤ 8192
  weights : ∀ i, i < 2^p.m.val → ∀ j, j < p.n → -32768 ≤ W i j ∧ W i j < 32768
  inputs : ∀ j, j < p.n → ∀ t, t < 1024 → -(2^31) ≤ e.X j t ∧ e.X j t < 2^31
  outputs : ∀ i, i < 2^p.m.val → ∀ t, t < 1024 → RawRange p.n (e.Y i t)

private theorem raw_term (w x : Int) (hw : -32768 ≤ w ∧ w < 32768)
    (hx : -(2^31) ≤ x ∧ x < 2^31) : RawRange 1 (w*x) := by
  unfold RawRange
  by_cases h : 0 ≤ x
  · have := Int.mul_le_mul_of_nonneg_right hw.1 h
    have := Int.mul_le_mul_of_nonneg_right (show w ≤ 32767 by omega) h
    omega
  · have := Int.mul_le_mul_of_nonpos_right hw.1 (show x ≤ 0 by omega)
    have := Int.mul_le_mul_of_nonpos_right (show w ≤ 32767 by omega) (show x ≤ 0 by omega)
    omega

theorem q20_projection_nowrap {p : Address} {W : Matrix Int} {e : Panel}
    (bounds : PanelRange p W e) : NoWrap p.m.val p.n 1024 W e := by
  intro i hi t ht
  have acc (n : Nat) (hn : n ≤ p.n) : RawRange n (mm n W e.X i t) := by
    induction n with
    | zero => simp [RawRange,mm,total]
    | succ n ih =>
      have old := ih (by omega)
      have step := raw_term _ _ (bounds.weights i hi n hn) (bounds.inputs n hn t ht)
      unfold RawRange mm at *
      rw [total]
      omega
  have pred := acc p.n (Nat.le_refl _)
  have obs := bounds.outputs i hi t ht
  have size := bounds.width
  unfold RawRange at pred obs
  unfold residual P60
  omega

/-- Specialization to the 30 GDN and 10 GQA decoder blocks with the
integer tensor tables fixed by W. The hypotheses concern the extracted
panel and commitment data, not the correctness of any block or output. -/
theorem qwen4_panel_graph_sound (W : Q20.Weights) (uniform : Uniform coins draw m)
    (dims : m ≤ 40) (answer : Ω → Response m)
    (pinned : ∀ t, t < s.generated.length → ∀ l, OpensAt k (s.root t l) (T.pinned t l))
    (ranges : ∀ t, t < s.generated.length → ∀ l,
      Fits (T.pinned t l).hidden ∧ Fits (T.producer t l) ∧ Fits (T.consumer t l))
    (inactive : ∀ p, p ∉ active → ∀ e, T.panels p e = zeroPanel)
    (panels : ∀ p ∈ active, ∀ e, e < 64 → PanelRange p (W.matrices p) (T.panels p e))
    (binding : chance coins (fun w => CollisionEvent k s T (answer w)) ≤ Frac.twoNeg 130) :
    chance coins (fun w =>
      Accepted (Q20.model W m) k s T active (draw w) (answer w) ∧
      ¬ Agrees (Q20.model W m) s T) < Frac.twoNeg 128 := by
  have frozen : Sealed (Q20.model W m) k s T active :=
    ⟨pinned,ranges,inactive,fun p hp e he => q20_projection_nowrap (panels p hp e he)⟩
  have result := full_transformer_hidden_chain_sound uniform frozen answer dims binding
  exact Frac.lt_of_le_of_lt result.1 result.2

/-! ## Quotient substitution for a two-sided projection

The negative tie adjustment is subtracted in the biased dividend, hence
added back in the reconstruction. There is no adjustment at shift zero.
The only sign tested by the verifier is that of the reconstructed value.
-/

inductive TieRule where
  | halfUp
  | away

def TieRule.adjust : TieRule → Nat → Int → Bool
  | .halfUp, _, _ => false
  | .away, s, v => decide (0 < s ∧ v < 0)

def biased (rule : TieRule) (s : Nat) (v : Int) :=
  v + (((2^s : Nat)/2 : Nat) : Int) - (rule.adjust s v).toNat

def roundRem (rule : TieRule) (s : Nat) (v : Int) : Int × Int :=
  (biased rule s v / ((2^s : Nat) : Int), biased rule s v % ((2^s : Nat) : Int))

structure QuotientRow where
  y : Int
  r : Nat
  negativeTie : Bool

def QuotientRow.reconstruct (q : QuotientRow) (s : Nat) :=
  q.y * ((2^s : Nat) : Int) + q.r - (((2^s : Nat)/2 : Nat) : Int) + q.negativeTie.toNat

structure QuotientRow.Valid (q : QuotientRow) (rule : TieRule) (s : Nat) : Prop where
  shift : s ≤ 24
  output : -(2^31) ≤ q.y ∧ q.y < 2^31
  remainder : q.r < 2^s
  sign : q.negativeTie = rule.adjust s (q.reconstruct s)

/-- Agreement with the signed magnitude convention of the integer graph.
Saturation is applied *after* rounding. A valid exact row never needs it. -/
theorem roundRem_away (s : Nat) (v : Int) :
    roundShift v s = max (-(2^31)) (min (2^31-1) (roundRem .away s v).1) := by
  unfold roundShift roundDiv roundRem
  dsimp only
  congr 2
  rw [Int.natCast_ediv, Int.natCast_add]
  by_cases neg : v < 0
  · rw [ite_eq_left neg]
    let d := ((2^s : Nat) : Int)
    let a := (v.natAbs : Int) + (((2^s : Nat)/2 : Nat) : Int)
    have pos : 0 < d := by
      have : 0 < (2^s : Nat) := Nat.pow_pos (by decide)
      unfold d; omega
    have rel : biased .away s v = d - 1 - a := by
      unfold a d biased TieRule.adjust
      cases s with
      | zero => simp; omega
      | succ k => simp only [Nat.pow_succ, decide_eq_true (And.intro (Nat.succ_pos k) neg),
          Bool.toNat_true]; omega
    have split := Int.emod_add_mul_ediv a d
    have lo := Int.emod_nonneg a (Int.ne_of_gt pos)
    have hi := Int.emod_lt_of_pos a pos
    exact ((Int.ediv_emod_unique (a := biased .away s v) (q := -(a / d))
      (r := d - 1 - a % d) pos).mpr ⟨by rw [Int.mul_neg]; omega, by omega, by omega⟩).1.symm
  · rw [ite_eq_right neg]
    have abs : (v.natAbs : Int) = v := by omega
    simp [biased, TieRule.adjust, neg, abs]

variable {s : Nat} {rule : TieRule} {q : QuotientRow}

theorem QuotientRow.exact_iff (ok : q.Valid rule s) (v : Int) :
    q.reconstruct s = v ↔ (q.y, (q.r : Int)) = roundRem rule s v := by
  unfold roundRem
  rw [Prod.mk.injEq, ← division_iff _ _ _ _ (Nat.pow_pos (by decide)) ok.remainder]
  have sign := ok.sign
  constructor
  · intro eq
    rw [← eq, biased, ← sign]
    unfold reconstruct
    omega
  · intro h
    unfold biased at h
    unfold reconstruct at sign ⊢
    cases rule <;> simp only [TieRule.adjust] at sign h
    · rw [sign]; omega
    · by_cases adj : 0 < s ∧ v < 0
      · rw [decide_eq_true adj] at h
        cases bit : q.negativeTie <;> simp [bit] at sign h ⊢ <;> omega
      · rw [decide_eq_false adj] at h
        cases bit : q.negativeTie <;> simp [bit] at sign h ⊢ <;> omega

/-- Construct the committed row from a representable rounded output.
The quotient is taken before saturation. -/
theorem quotient_witness (v : Int) (hs : s ≤ 24)
    (fits : -(2^31) ≤ (roundRem rule s v).1 ∧ (roundRem rule s v).1 < 2^31) :
    ∃ row : QuotientRow, row.Valid rule s ∧
      (row.y, (row.r : Int)) = roundRem rule s v ∧ row.reconstruct s = v := by
  let d := ((2^s : Nat) : Int)
  let a := biased rule s v
  let row : QuotientRow := ⟨a / d, (a % d).toNat, rule.adjust s v⟩
  have pos : 0 < d := by
    have : 0 < (2^s : Nat) := Nat.pow_pos (by decide)
    unfold d; omega
  have lo := Int.emod_nonneg a (Int.ne_of_gt pos)
  have hi := Int.emod_lt_of_pos a pos
  have eq : row.reconstruct s = v := by
    have div := Int.emod_add_mul_ediv a d
    rw [Int.mul_comm d] at div
    change a / d * d + ((a % d).toNat : Int) - _ + _ = v
    rw [Int.toNat_of_nonneg lo]
    have bias : a = v + (((2^s : Nat)/2 : Nat) : Int) - (rule.adjust s v).toNat := rfl
    dsimp only [row]
    omega
  have ok : row.Valid rule s := by
    refine ⟨hs,fits,?_,?_⟩
    · change (a % d).toNat < 2^s
      unfold d at *
      omega
    · rw [eq]
  exact ⟨row,ok,(QuotientRow.exact_iff ok v).mp eq,eq⟩

theorem QuotientRow.magnitude (ok : q.Valid rule s) :
    (q.reconstruct s).natAbs ≤ 2^55 + 2^23 := by
  have size := Nat.pow_le_pow_right (show 0 < 2 by decide) ok.shift
  have y := ok.output
  have rem := ok.remainder
  have b := Nat.mul_le_mul (show q.y.natAbs ≤ 2^31 by omega) size
  have prod : (q.y * ((2^s : Nat) : Int)).natAbs ≤ 2^31 * 2^24 := by
    rw [Int.natAbs_mul, Int.natAbs_natCast]
    exact b
  have upper := Int.mul_le_mul_of_nonneg_right (show q.y ≤ 2^31 - 1 by omega)
    (show 0 ≤ ((2^s : Nat) : Int) by omega)
  unfold reconstruct
  cases q.negativeTie <;> simp only [Bool.toNat_true, Bool.toNat_false] <;> omega

theorem quotient_substitution_exact (ok : q.Valid rule s) {v : Int} (bound : v.natAbs < 2^57) :
    v.natAbs < P60 / 2 ∧ (q.reconstruct s).natAbs < P60 / 2 ∧
    (q.reconstruct s % P60 = v % P60 ↔ q.reconstruct s = v) ∧
    (embedE4 (q.reconstruct s) = embedE4 v ↔ q.reconstruct s = v) ∧
    (q.reconstruct s = v ↔ (q.y, (q.r : Int)) = roundRem rule s v) := by
  have hv := Nat.lt_trans bound (show 2^57 < P60 / 2 by decide)
  have hq := Nat.lt_of_le_of_lt (QuotientRow.magnitude ok) (show 2^55 + 2^23 < P60 / 2 by decide)
  refine ⟨hv,hq,?_,⟨small_inj ?_,congrArg _⟩,QuotientRow.exact_iff ok v⟩ <;>
    unfold P60 at * <;> omega

/-- Independent field coordinates, with no multilinear basis restriction. -/
def rowProject (m : Nat) (R : List E4) (v : Vec) :=
  total m fun j => embedE4 (v j) * R.getD j 0

def twoSided (m d : Nat) (W : Matrix Int) (x : Vec) (R : List E4) :=
  total d fun i => rowProject m R (fun j => W j i) * embedE4 (x i)

private theorem mul_sum {A : Type} [CommRing A] (n : Nat) (f : Nat → A) (x : A) :
    total n f * x = total n (fun i => f i * x) := by
  rw [CommSemiring.mul_comm, scale]
  exact total_congr fun _ _ => CommSemiring.mul_comm ..

private theorem twoSided_eq (m d : Nat) (W : Matrix Int) (x : Vec) (R : List E4) :
    twoSided m d W x R = rowProject m R (fun j => dot d (W j) x) := by
  unfold twoSided rowProject dot
  simp only [cast_total]
  simp only [embedE4, Ring.intCast_mul]
  simp only [mul_sum]
  rw [CoInference.swap]
  apply total_congr
  intro j _
  apply total_congr
  intro i _
  grind only

private theorem project_sub (m : Nat) (R : List E4) (u v : Vec) :
    rowProject m R (fun j => u j - v j) = rowProject m R u - rowProject m R v := by
  unfold rowProject embedE4
  rw [sum_sub]
  apply total_congr
  intro j _
  rw [Ring.intCast_sub]
  grind only

private theorem project_zero (m : Nat) (R : List E4) (u : Vec)
    (h : ∀ j, j < m → u j = 0) : rowProject m R u = 0 := by
  unfold rowProject
  rw [← sum_zero m]
  apply total_congr
  intro j hj
  rw [h _ hj, show embedE4 0 = 0 from Ring.intCast_zero, Semiring.zero_mul]

def fieldHits (m : Nat) (test : List E4 → Bool) :=
  ((tuples field m).filter test).length

private theorem project_count (m : Nat) (u : Vec)
    (nz : ∃ j, j < m ∧ embedE4 (u j) ≠ 0) (test : List E4 → Bool)
    (vanish : ∀ R, test R → rowProject m R u = 0) :
    fieldHits m test ≤ (P60^4)^(m-1) := by
  have cap := domain_linear_zero_count_le _ full_field_draw.1 m (fun j => embedE4 (u j)) nz
  rw [full_field_draw.2.1] at cap
  apply Nat.le_trans _ cap
  apply subcount
  exact fun R _ pass => decide_eq_true (vanish R pass)

private theorem project_probability {m hits : Nat} (pos : 0 < m)
    (h : hits ≤ (P60^4)^(m-1)) :
    Frac.ofDiv hits (tuples field m).length ≤ Frac.ofDiv 1 (P60^4) := by
  have hq : 0 < P60^4 := by decide
  rw [tuples_size, full_field_draw.2.1, Frac.le_def]
  simp only [Frac.ofDiv, dite_eq_left hq, dite_eq_left (Nat.pow_pos hq), Nat.one_mul]
  apply Nat.le_trans (Nat.mul_le_mul_right _ h)
  rw [← Nat.pow_succ, show (m-1).succ = m by omega]
  exact Nat.le_refl _

def quotientCheck (m d : Nat) (W : Matrix Int) (x : Vec)
    (shift : Nat → Nat) (rows : Nat → QuotientRow) (R : List E4) :=
  decide (twoSided m d W x R = rowProject m R (fun j => (rows j).reconstruct (shift j)))

theorem quotient_substituted_complete {m d : Nat} {W : Matrix Int} {x : Vec}
    {shift : Nat → Nat} {rows : Nat → QuotientRow}
    (ok : ∀ j, j < m → (rows j).Valid rule (shift j))
    (correct : ∀ j, j < m → ((rows j).y, ((rows j).r : Int)) =
      roundRem rule (shift j) (dot d (W j) x)) (R : List E4) :
    quotientCheck m d W x shift rows R = true := by
  apply _root_.decide_eq_true
  rw [twoSided_eq]
  apply total_congr
  intro j hj
  dsimp only
  rw [(QuotientRow.exact_iff (ok _ hj) _).mpr (correct _ hj)]

theorem dot_headroom {d w a : Nat} {u x : Vec}
    (hw : ∀ i, i < d → (u i).natAbs ≤ w) (hx : ∀ i, i < d → (x i).natAbs ≤ a)
    (room : d * (w * a) < 2^57) : (dot d u x).natAbs < 2^57 := by
  apply Nat.lt_of_le_of_lt (total_bound _ _ _ _) room
  intro i hi
  rw [Int.natAbs_mul]
  exact Nat.mul_le_mul (hw i hi) (hx i hi)

private theorem matvec_count {m d : Nat} {W : Matrix Int} {x u : Vec}
    (bad : ∃ j, j < m ∧ embedE4 (u j) ≠ embedE4 (dot d (W j) x)) :
    let hits := fieldHits m (fun R => decide (twoSided m d W x R = rowProject m R u))
    hits ≤ (P60^4)^(m-1) ∧ Frac.ofDiv hits (tuples field m).length ≤ Frac.ofDiv 1 (P60^4) ∧
    Frac.ofDiv 1 (P60^4) < Frac.twoNeg 239 := by
  intro hits
  obtain ⟨j,hj,sep⟩ := bad
  let v := fun i => dot d (W i) x
  have cap : hits ≤ (P60^4)^(m-1) := by
    apply project_count m (fun i => u i - v i) ⟨j,hj,?_⟩
    · intro R pass
      have eq := _root_.of_decide_eq_true pass
      rw [twoSided_eq] at eq
      change rowProject m R v = rowProject m R u at eq
      rw [project_sub, eq]
      grind only
    · change embedE4 (u j) ≠ embedE4 (v j) at sep
      unfold embedE4 at sep ⊢
      rw [Ring.intCast_sub]
      grind only
  exact ⟨cap,project_probability (by omega) cap,by decide +kernel⟩

/-- The fixed witness contains only quotient, remainder and bias bit.
One wrong pair forces a nonzero field coefficient before the draw. -/
theorem quotient_substituted_two_sided_matvec_sound {m d : Nat} {W : Matrix Int} {x : Vec}
    {shift : Nat → Nat} {rows : Nat → QuotientRow}
    (range : ∀ j, j < m → (dot d (W j) x).natAbs ≤ 2^59)
    (ok : ∀ j, j < m → (rows j).Valid rule (shift j))
    (bad : ∃ j, j < m ∧ ((rows j).y, ((rows j).r : Int)) ≠
      roundRem rule (shift j) (dot d (W j) x)) :
    let hits := fieldHits m (quotientCheck m d W x shift rows)
    hits ≤ (P60^4)^(m-1) ∧ Frac.ofDiv hits (tuples field m).length ≤ Frac.ofDiv 1 (P60^4) ∧
    Frac.ofDiv 1 (P60^4) < Frac.twoNeg 239 := by
  intro hits
  obtain ⟨j,hj,wrong⟩ := bad
  let u := fun i => (rows i).reconstruct (shift i)
  let v := fun i => dot d (W i) x
  have size := QuotientRow.magnitude (ok j hj)
  have bound := range j hj
  have sep : embedE4 (u j) ≠ embedE4 (v j) := fun e =>
    wrong ((QuotientRow.exact_iff (ok j hj) _).mp (small_inj (by unfold P60; omega) e))
  exact matvec_count (m := m) (d := d) (W := W) (x := x) (u := u) ⟨j,hj,sep⟩

/-! ### Signed remainder ports

The circuit uses a centered signed s-bit remainder and the quotient's
sign port. At y = 0 the lower endpoint must be excluded. Conversion to
the Euclidean row is local, including when a negative input rounds to zero.
-/

def signedRaw (s : Nat) (y r : Int) :=
  y * ((2^s : Nat) : Int) + r + (if 0 < s ∧ y < 0 then 1 else 0)

structure SignedPort (s : Nat) (y r : Int) : Prop where
  shift : s ≤ 24
  output : -(2^31) ≤ y ∧ y < 2^31
  zero : s = 0 → r = 0
  centered : 0 < s →
    let h := (((2^s : Nat) / 2 : Nat) : Int)
    (-h) ≤ r ∧ r < h ∧ (y = 0 → r ≠ -h)

theorem signed_port_conversion {y r : Int} (port : SignedPort s y r) :
    ∃ q : QuotientRow, q.Valid .away s ∧ q.y = y ∧ q.reconstruct s = signedRaw s y r := by
  let v := signedRaw s y r
  let d := ((2^s : Nat) : Int)
  let u := biased .away s v - y * d
  have size : 0 ≤ u ∧ u < d := by
    by_cases hs : s = 0
    · simp [u, v, d, biased, TieRule.adjust, signedRaw, hs, port.zero hs]
    have pos : 0 < s := by omega
    have hd : 0 < d := by
      have : 0 < (2^s : Nat) := Nat.pow_pos (by decide)
      unfold d; omega
    have limits := port.centered pos
    dsimp only at limits
    have raw : v = y * d + r + (if 0 < s ∧ y < 0 then 1 else 0) := rfl
    have neg (h : y < 0) : y*d ≤ -d := by
      have := Int.mul_le_mul_of_nonneg_right (show y ≤ -1 by omega) (show 0 ≤ d by omega)
      omega
    have plus (h : 0 < y) : d ≤ y*d := by
      have := Int.mul_le_mul_of_nonneg_right (show 1 ≤ y by omega) (show 0 ≤ d by omega)
      omega
    have even : 2 * (((2^s : Nat) / 2 : Nat) : Int) = d := by
      unfold d
      cases s with
      | zero => omega
      | succ s => rw [Nat.pow_succ]; omega
    simp only [u, biased, TieRule.adjust]
    by_cases n : v < 0
    · rw [decide_eq_true (And.intro pos n), Bool.toNat_true]
      split at raw
      · omega
      · by_cases hp : 0 < y
        · have := plus hp; omega
        · have hy : y = 0 := by omega
          rw [hy, Int.zero_mul] at raw ⊢
          omega
    · rw [decide_eq_false (show ¬ (0 < s ∧ v < 0) by omega), Bool.toNat_false]
      split at raw
      · have := neg (by omega); omega
      · omega
  let w : QuotientRow := ⟨y,u.toNat,TieRule.away.adjust s v⟩
  have recov : w.reconstruct s = v := by
    unfold QuotientRow.reconstruct
    dsimp only [w]
    rw [Int.toNat_of_nonneg size.1]
    unfold u biased d
    omega
  refine ⟨w,⟨port.shift,port.output,?_,?_⟩,rfl,recov⟩
  · change u.toNat < 2^s
    unfold d at size
    omega
  · rw [recov]

/-- The larger i16 by i32 graph admits the signed-minima endpoint 2^59.
Bounding the difference still makes the field comparison injective. -/
theorem signed_port_exact {y r v : Int} (port : SignedPort s y r)
    (bound : v.natAbs ≤ 2^59) (eq : embedE4 (signedRaw s y r) = embedE4 v) :
    signedRaw s y r = v ∧ y = roundShift v s := by
  obtain ⟨w,ok,rfl,recov⟩ := signed_port_conversion port
  have size := QuotientRow.magnitude ok
  have exactInt : w.reconstruct s = v := small_inj (by unfold P60; omega)
    ((congrArg embedE4 recov).trans eq)
  have rounded := congrArg Prod.fst ((QuotientRow.exact_iff ok v).mp exactInt)
  refine ⟨recov.symm.trans exactInt,?_⟩
  rw [roundRem_away, ← rounded]
  dsimp only
  have := ok.output
  omega

theorem signed_projection_sound {m d : Nat} {W : Matrix Int} {x : Vec}
    {shift : Nat → Nat} {y r : Vec} (width : d ≤ 8192)
    (hw : ∀ j, j < m → ∀ i, i < d → (W j i).natAbs ≤ 2^15)
    (hx : ∀ i, i < d → (x i).natAbs ≤ 2^31)
    (ports : ∀ j, j < m → SignedPort (shift j) (y j) (r j))
    (bad : ∃ j, j < m ∧ y j ≠ roundShift (dot d (W j) x) (shift j)) :
    let u := fun j => signedRaw (shift j) (y j) (r j)
    let hits := fieldHits m (fun R => decide (twoSided m d W x R = rowProject m R u))
    hits ≤ (P60^4)^(m-1) ∧ Frac.ofDiv hits (tuples field m).length ≤ Frac.ofDiv 1 (P60^4) ∧
    Frac.ofDiv 1 (P60^4) < Frac.twoNeg 239 := by
  intro u hits
  obtain ⟨j,hj,ne⟩ := bad
  have h : (dot d (W j) x).natAbs ≤ 2^59 := by
    apply Nat.le_trans (total_bound _ d (2^15 * 2^31) _)
    · exact Nat.le_trans (Nat.mul_le_mul_right _ width) (by decide)
    intro i hi
    rw [Int.natAbs_mul]
    exact Nat.mul_le_mul (hw j hj i hi) (hx i hi)
  exact matvec_count (m := m) (d := d) (W := W) (x := x) (u := u)
    ⟨j,hj,fun e => ne (signed_port_exact (ports j hj) h e).2⟩

/-! ## Token-synchronized shared down projection

Rows index channels and columns index tokens. The expert bank includes
the shared expert. Only the hidden inputs and the single mixed output
are supplied. Each token reuses one challenge across all nine calls.
-/

structure DownLayer where
  tokens : Nat
  limit : tokens ≤ 65536
  inputs : Nat
  outputs : Nat
  W : Nat → Matrix Int
  route : Nat → Nat → Fin 257
  weight : Nat → Int
  weights : ∀ r, r < 9 → weight r = 1 ∨ weight r = 4
  hidden : Nat → Nat → Vec
  mixed : Matrix Int

namespace DownLayer

variable (L : DownLayer)

def expected (c t : Nat) :=
  total 9 fun r => L.weight r * dot L.inputs (L.W (L.route t r).val c) (L.hidden t r)

def error (c t : Nat) := L.mixed c t - L.expected c t

def selected (e : Nat) : Matrix Int := fun i t =>
  total 9 fun r => if (L.route t r).val = e then L.weight r * L.hidden t r i else 0

def zH (a : Alpha) (e : Nat) := mm L.tokens (L.selected e) (coeff a)
def zM (a : Alpha) := mm L.tokens L.mixed (coeff a)
def zError (a : Alpha) := mm L.tokens L.error (coeff a)

structure Folds where
  H : Nat → Matrix Int
  M : Matrix Int

def folds (a : Alpha) : Folds := ⟨L.zH a, L.zM a⟩

def left (z : Folds) (R : List E4) (j : Nat) :=
  total 257 fun e => twoSided L.outputs L.inputs (L.W e) (fun i => z.H e i j) R

def right (z : Folds) (R : List E4) (j : Nat) :=
  rowProject L.outputs R (fun c => z.M c j)

private def compareRows (n : Nat) (lhs rhs : Nat → E4) : Bool :=
  decide (∀ j : Nat, j < n → lhs j = rhs j)

private theorem compareRows_iff (n : Nat) (x y : Nat → E4) :
    compareRows n x y = true ↔ ∀ j : Nat, j < n → x j = y j := by
  unfold compareRows
  rw [decide_eq_true_eq]

private theorem compareRows_zero {n : Nat} (x y : Nat → E4) (j : Nat) (hj : j < n)
    (pass : compareRows n x y) : y j - x j = 0 := by
  have eq := (compareRows_iff _ _ _).mp pass j hj
  grind only

def check (z : Folds) (R : List E4) : Bool :=
  compareRows 18 (L.left z R) (L.right z R)

private theorem select_one (n k : Nat) (hk : k < n) (f : Vec) :
    (total n fun e => if k = e then f e else 0) = f k := by
  induction n with
  | zero => omega
  | succ n ih =>
    rw [total]
    by_cases eq : k = n
    · have off : (total n fun e => if k = e then f e else 0) = 0 := by
        apply Eq.trans _ (sum_zero n)
        apply total_congr
        intro e he
        exact ite_eq_right (show k ≠ e by omega)
      rw [off, ite_eq_left eq, Int.zero_add, eq]
    · rw [ih (by omega), ite_eq_right eq, Int.add_zero]

private theorem regroup (c t : Nat) :
    (total 257 fun e => mm L.inputs (L.W e) (L.selected e) c t) = L.expected c t := by
  simp only [mm, selected, scale]
  rw [CoInference.swap]
  have inner (i : Nat) :
      (total 257 fun e => total 9 fun r =>
        L.W e c i * (if (L.route t r).val = e then L.weight r * L.hidden t r i else 0)) =
      total 9 fun r => L.weight r * (L.W (L.route t r).val c i * L.hidden t r i) := by
    rw [CoInference.swap]
    apply total_congr
    intro r _
    have cond (u v : Int) (p : Prop) [Decidable p] :
        u * (if p then v else 0) = if p then u * v else 0 := by split <;> simp
    simp only [cond]
    rw [select_one _ _ (L.route t r).isLt]
    grind only
  simp only [inner, expected, dot, scale]
  rw [CoInference.swap]

private theorem folded_regroup (c : Nat) (a : Alpha) (j : Nat) :
    (total 257 fun e => mm L.inputs (L.W e) (L.zH a e) c j) =
      mm L.tokens L.expected (coeff a) c j := by
  simp only [zH, mm_assoc L.inputs L.tokens]
  change (total 257 fun e => total L.tokens fun t =>
    mm L.inputs (L.W e) (L.selected e) c t * coeff a t j) =
    total L.tokens fun t => L.expected c t * coeff a t j
  rw [CoInference.swap]
  apply total_congr
  intro t _
  rw [← mul_sum, regroup]

private theorem project_sum (m n : Nat) (R : List E4) (f : Nat → Vec) :
    (total n fun e => rowProject m R (f e)) =
      rowProject m R (fun i => total n fun e => f e i) := by
  unfold rowProject
  simp only [cast_total, mul_sum]
  rw [CoInference.swap]

theorem residual_identity (a : Alpha) (R : List E4) (j : Nat) :
    L.right (L.folds a) R j - L.left (L.folds a) R j =
      rowProject L.outputs R (fun c => L.zError a c j) := by
  simp only [right, left, folds, twoSided_eq]
  rw [project_sum, ← project_sub]
  congr 1
  funext c
  change L.zM a c j - (total 257 fun e => mm L.inputs (L.W e) (L.zH a e) c j) = _
  rw [folded_regroup]
  unfold zM zError mm
  rw [sum_sub]
  apply total_congr
  intro t _
  exact (Int.sub_mul ..).symm

/-- All challenges, even those outside the sampled support. -/
theorem complete (honest : ∀ c, c < L.outputs → ∀ t, t < L.tokens →
    L.mixed c t = L.expected c t) (a : Alpha) (R : List E4) (j : Nat) :
    L.left (L.folds a) R j = L.right (L.folds a) R j := by
  have eq := L.residual_identity a R j
  rw [project_zero] at eq
  · grind only
  intro c hc
  unfold zError mm
  apply Eq.trans _ (sum_zero L.tokens)
  apply total_congr
  intro t ht
  simp only [error, honest c hc t ht, Int.sub_self, Int.zero_mul]

def Headroom : Prop :=
  ∀ c, c < L.outputs → ∀ t, t < L.tokens →
    (L.error c t).natAbs * L.tokens * 127 < P60 / 2

/-- Even allowing all nine weights to be four, a signed i32 mixed
output leaves room for the entire 65,536-token context, including
the 4,096-token configuration. The claim itself must be bounded. -/
theorem i32_headroom (width : L.inputs ≤ 512)
    (weights : ∀ e, e < 257 → ∀ c, c < L.outputs → ∀ i, i < L.inputs →
      (L.W e c i).natAbs ≤ 31)
    (hidden : ∀ t, t < L.tokens → ∀ r, r < 9 → ∀ i, i < L.inputs →
      (L.hidden t r i).natAbs ≤ 128)
    (mixed : ∀ c, c < L.outputs → ∀ t, t < L.tokens → (L.mixed c t).natAbs ≤ 2^31) :
    L.Headroom := by
  intro c hc t ht
  have pred : (L.expected c t).natAbs ≤ 9 * (4 * (512 * (31*128))) := by
    apply total_bound
    intro r hr
    rw [Int.natAbs_mul]
    have w := L.weights r hr
    apply Nat.mul_le_mul (by omega)
    apply Nat.le_trans _ (Nat.mul_le_mul_right _ width)
    apply total_bound
    intro i hi
    rw [Int.natAbs_mul]
    exact Nat.mul_le_mul (weights _ (L.route t r).isLt c hc i hi) (hidden t ht r hr i hi)
  have err := Nat.le_trans (Int.natAbs_sub_le ..) (Nat.add_le_add (mixed c hc t ht) pred)
  exact Nat.lt_of_le_of_lt (Nat.mul_le_mul_right 127 (Nat.mul_le_mul err L.limit)) (by decide)

private theorem in_tuple {A : Type} {xs : List A} {S : List A} {n : Nat}
    (h : xs ∈ tuples S n) : ∀ x ∈ xs, x ∈ S := by
  induction n generalizing xs with
  | zero => simp [tuples] at h; simp [h]
  | succ n ih =>
    obtain ⟨u,hu,hs⟩ := List.mem_flatMap.mp h
    obtain ⟨ys,hy,rfl⟩ := List.mem_map.mp hs
    intro x hx
    rcases List.mem_cons.mp hx with rfl | mem
    · exact hu
    · exact ih hy x mem

private theorem get_or {A : Type} (xs : List A) (n : Nat) (d : A) :
    xs.getD n d ∈ xs ∨ xs.getD n d = d := by
  rw [List.getD_eq_getElem?_getD]
  by_cases h : n < xs.length
  · rw [List.getElem?_eq_getElem h]
    exact .inl (List.getElem_mem h)
  · rw [List.getElem?_eq_none (by omega)]
    exact .inr rfl

private theorem mask_bound {a : Alpha} (ha : a ∈ masks L.tokens) (t j : Nat) :
    (coeff a t j).natAbs ≤ 127 := by
  unfold coeff
  rcases get_or (a.getD j []) t 0 with mem | eq
  · rcases get_or a j [] with col | nil
    · have h := (signed_challenge_support _).mp (in_tuple (in_tuple ha _ col) _ mem)
      omega
    · rw [nil] at mem; simp at mem
  · rw [eq]; decide

theorem folded_headroom (room : L.Headroom) {a : Alpha} (ha : a ∈ masks L.tokens)
    (c : Nat) (hc : c < L.outputs) (j : Nat) : (L.zError a c j).natAbs < P60 / 2 := by
  by_cases h : 0 < L.tokens
  · let b := P60 / 2 - 1
    apply Nat.lt_of_le_of_lt (total_bound _ L.tokens (b / L.tokens) _)
    · exact Nat.lt_of_le_of_lt (Nat.mul_div_le b L.tokens) (by unfold b; decide)
    intro t ht
    rw [Int.natAbs_mul]
    apply Nat.le_trans (Nat.mul_le_mul_left _ (L.mask_bound ha t j))
    apply (Nat.le_div_iff_mul_le h).mpr
    rw [Nat.mul_right_comm]
    have e := room c hc t ht
    unfold b
    omega
  · have e : L.tokens = 0 := by omega
    rw [zError, mm, e, total]
    decide

def lost (a : Alpha) : Bool :=
  decide (∀ c : Nat, c < L.outputs → ∀ j : Nat, j < (18 : Nat) → L.zError a c j = 0)

def Wrong := ∃ c, c < L.outputs ∧ ∃ t, t < L.tokens ∧ L.error c t ≠ 0

theorem token_fold_count (bad : L.Wrong) :
    ((masks L.tokens).filter L.lost).length * 255^18 ≤ (masks L.tokens).length := by
  obtain ⟨c,hc,t,ht,ne⟩ := bad
  apply repeat_bound L.tokens id (by simpa using alphabet_nd) (L.error c) ⟨t,ht,ne⟩
  intro a pass j hj
  rw [List.map_id]
  exact _root_.of_decide_eq_true pass c hc j hj

theorem token_fold_probability (bad : L.Wrong) :
    Frac.ofDiv (((masks L.tokens).filter L.lost).length) (masks L.tokens).length ≤
      Frac.ofDiv 1 (255^18) ∧ Frac.ofDiv 1 (255^18) < Frac.twoNeg 143 := by
  refine ⟨?_, by decide +kernel⟩
  rw [Frac.le_def]
  simp only [Frac.ofDiv, dite_eq_left (masks_pos L.tokens),
    dite_eq_left (show 0 < 255^18 by decide), Nat.one_mul]
  exact L.token_fold_count bad

theorem shared_row_count (room : L.Headroom) {a : Alpha} (ha : a ∈ masks L.tokens)
    (live : L.lost a ≠ true) :
    fieldHits L.outputs (L.check (L.folds a)) ≤ (P60^4)^(L.outputs-1) := by
  have nz : ∃ c, c < L.outputs ∧ ∃ j, j < 18 ∧ L.zError a c j ≠ 0 := by
    apply Classical.byContradiction
    intro h
    exact live (_root_.decide_eq_true fun c hc j hj =>
      Classical.byContradiction fun ne => h ⟨c,hc,j,hj,ne⟩)
  obtain ⟨c,hc,j,hj,hne⟩ := nz
  have sep : embedE4 (L.zError a c j) ≠ 0 := by
    intro eq
    have h := residueE4 _ eq
    have b := L.folded_headroom room ha c hc j
    unfold P60 at h b
    omega
  refine project_count L.outputs (fun i => L.zError a i j) ⟨c,hc,sep⟩ (L.check (L.folds a)) ?_
  intro R pass
  exact (L.residual_identity a R j).symm.trans
    (compareRows_zero (L.left (L.folds a) R) (L.right (L.folds a) R) j hj pass)

theorem shared_row_probability (room : L.Headroom) {a : Alpha} (ha : a ∈ masks L.tokens)
    (live : L.lost a ≠ true) :
    Frac.ofDiv (fieldHits L.outputs (L.check (L.folds a))) (tuples field L.outputs).length ≤
      Frac.ofDiv 1 (P60^4) ∧ Frac.ofDiv 1 (P60^4) < Frac.twoNeg 239 := by
  have pos : 0 < L.outputs := by
    apply Nat.pos_of_ne_zero
    intro h
    exact live (_root_.decide_eq_true fun c hc => by omega)
  exact ⟨project_probability pos (L.shared_row_count room ha live), by decide +kernel⟩

/-- The product distribution counts all masks and independent row vectors.
A test may depend on the whole draw, including through its B4 responses. -/
def probability (test : Alpha → List E4 → Bool) : Frac :=
  Frac.ofDiv ((masks L.tokens).map (fun a => fieldHits L.outputs (test a))).sum
    ((masks L.tokens).length * (tuples field L.outputs).length)

def algebraicTest (a : Alpha) := L.check (L.folds a)

theorem mixture_bound (room : L.Headroom) (bad : L.Wrong)
    (test : Alpha → List E4 → Bool)
    (refines : ∀ a ∈ masks L.tokens, ∀ R, test a R → L.algebraicTest a R) :
    L.probability test ≤ Frac.ofDiv 1 (255^18) + Frac.ofDiv 1 (P60^4) := by
  classical
  let A := masks L.tokens
  let q := P60^4
  let r := q^(L.outputs-1)
  have pos : 0 < L.outputs := by obtain ⟨c,hc,_⟩ := bad; omega
  have size : (tuples field L.outputs).length = q*r := by
    rw [tuples_size, full_field_draw.2.1]
    unfold r q
    rw [Nat.mul_comm, ← Nat.pow_succ, show (L.outputs-1).succ = L.outputs by omega]
  let cost := fun a => fieldHits L.outputs (test a)
  let f := fun a => if a ∈ A then cost a else 0
  have same : A.map cost = A.map f :=
    List.map_congr_left fun a ha => (ite_eq_left ha).symm
  have step (a) : f a ≤ if L.lost a then q*r else r := by
    unfold f
    split
    · rename_i ha
      split
      · rw [← size]
        exact List.length_filter_le ..
      · rename_i live
        apply Nat.le_trans _ (L.shared_row_count room ha live)
        apply subcount
        exact fun R _ => refines a ha R
    · exact Nat.zero_le _
  have cap := sum_cap A f L.lost (q*r) r step
  have localCap := L.token_fold_count bad
  have pq : 0 < q := by decide
  unfold probability
  rw [size, same]
  apply CoInference.combine (masks_pos _) pq (Nat.pow_pos pq) (by decide)
  · simpa only [Nat.one_mul] using localCap
  · simpa only [Nat.one_mul] using cap

/-! ### Binding the second fold to the Stage-1 panels

A pack may permute tokens, use multiple panels, and pad the last one.
The routing check counts occurrences, independently of the values or
coins. Within each rank the B4 coefficients are the unscaled token
challenges. Apply the weight only after opening the bit planes.
-/

open WholeSystemSecurity
open PositiveConeGram.Gates (finSum listDot sqNorm)

structure DownKey where
  key : Key
  width : Nat
  bound : Nat

structure TokenPack where
  blocks : Nat
  columns : Nat
  slot : Nat → Nat → Nat
  basis : Nat → Folded.Openings columns
  tables : Nat → List (Folded.Panel columns)
  tensor : Nat → Folded.TensorBin1
  port : Nat → Nat → Vec

namespace TokenPack

variable (P : TokenPack) (k : DownKey)

/-- An out-of-context slot is padding and receives coefficient zero. -/
def beta (T : Nat) (a : Alpha) (p j u : Nat) :=
  if P.slot p u < T then coeff a (P.slot p u) j else 0

def occurrences (t : Nat) :=
  total P.blocks fun p => total P.columns fun u => if P.slot p u = t then (1 : Int) else 0

structure Sealed (T d : Nat) (useToken : Nat → Bool) (source : Matrix Int) : Prop where
  coverage : ∀ t, t < T → P.occurrences t = if useToken t then 1 else 0
  certified : ∀ p, p < P.blocks →
    Folded.BasisChecks (P.tables p) (P.tensor p) (P.basis p)
  physical : ∀ p, p < P.blocks → ∀ i, i < d → ∀ w, w < k.width → P.port p i w ≠ 0 →
    ∃ panel ∈ P.tables p, ∃ v, v < panel.table.numWires ∧ w = panel.base + v
  decode : ∀ p, p < P.blocks → ∀ u : Fin P.columns, P.slot p u.val < T →
    ∀ i, i < d → dot k.width (P.port p i) (fun w => if (P.basis p).Z u w = 1 then 1 else 0) =
      source i (P.slot p u.val)

abbrev Response := Nat → Nat → Vec

/-- The two CRT rows of A z = C β are checked on the very same key and
selector commitments. The shortness checks are those of FoldCheck. -/
def Checked (T : Nat) (a : Alpha) (z : Response) :=
  ∀ p, p < P.blocks → ∀ j, j < 18 →
    Folded.FoldCheck .stage1B4Rank6 k.key k.width k.bound (P.basis p)
      (fun u => P.beta T a p j u.val) (z p j)

/-- This event names the actual difference extracted from a given response,
not the existence of some unrelated short vector on the same key. -/
def Collision (T : Nat) (a : Alpha) (z : Response) :=
  ∃ p, p < P.blocks ∧ ∃ j, j < 18 ∧
    ∃ c : WholeSystemMsisCollision .stage1B4Rank6 k.key k.width,
      c.vector = fun w => z p j w -
        Folded.mix (P.basis p).Z (fun u => P.beta T a p j u.val) w

def read (z : Response) (i j : Nat) :=
  total P.blocks fun p => dot k.width (P.port p i) (z p j)

private theorem fin_total (n : Nat) (v : Fin n → Int) (f : Vec) (e : ∀ u, v u = f u.val) :
    finSum v = total n f := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [finSum, total, ih _ (fun u => e ⟨u.val,Nat.lt_succ_of_lt u.isLt⟩), e]

private theorem dot_mix (n K : Nat) (b : Vec) (V : Fin K → Vec) (α : Fin K → Int) :
    dot n b (Folded.mix V α) = finSum fun u => dot n b (V u) * α u := by
  induction K with
  | zero =>
    simp only [dot, Folded.mix, finSum, Int.mul_zero]
    exact sum_zero n
  | succ K ih =>
    let up (i : Fin K) : Fin (K+1) := ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩
    have h := ih (fun i => V (up i)) (fun i => α (up i))
    rw [finSum, ← h]
    unfold dot Folded.mix
    rw [mul_sum]
    rw [sum_add]
    apply total_congr
    intro i _
    dsimp only [up]
    rw [finSum, Int.mul_add, Int.mul_assoc (b i) (V _ i)]

private theorem scatter {T : Nat} {useToken : Nat → Bool}
    (cover : ∀ t, t < T → P.occurrences t = if useToken t then 1 else 0) (f : Vec) :
    (total P.blocks fun p => total P.columns fun u =>
      if P.slot p u < T then f (P.slot p u) else 0) =
    total T fun t => if useToken t then f t else 0 := by
  have slotSum (v : Nat) : (if v < T then f v else 0) =
      total T (fun t => (if v = t then 1 else 0) * f t) := by
    by_cases h : v < T
    · rw [ite_eq_left h, ← select_one T v h f]
      apply total_congr
      intro t _
      split <;> simp
    · rw [ite_eq_right h]
      symm
      apply Eq.trans _ (sum_zero T)
      apply total_congr
      intro t ht
      simp [show v ≠ t by omega]
  simp only [slotSum]
  have rearrange (p : Nat) := CoInference.swap P.columns T
    (fun u t => (if P.slot p u = t then (1 : Int) else 0) * f t)
  simp only [rearrange]
  rw [CoInference.swap]
  apply total_congr
  intro t ht
  simp only [← mul_sum]
  change P.occurrences t * f t = _
  rw [cover t ht]
  split <;> simp

private theorem read_basis {T d : Nat} {useToken : Nat → Bool} {source : Matrix Int}
    (fixed : P.Sealed k T d useToken source) (p : Nat) (hp : p < P.blocks)
    (u : Fin P.columns) (ht : P.slot p u.val < T) (i : Nat) (hi : i < d) :
    dot k.width (P.port p i) ((P.basis p).Z u) = source i (P.slot p u.val) := by
  let col := Folded.V (P.tables p) ((P.basis p).Z u)
  have self (l : List Int) : listDot l l = sqNorm l := by
    induction l <;> simp [listDot, sqNorm, *]
  have cert := fixed.certified p hp
  have diag : sqNorm col = col.sum :=
    (self col).symm.trans ((cert.v7 u u).trans (cert.v6 u))
  have bits := (UnifiedProtocol.shared_gram_diagonal_iff [col]).mp (by simpa using diag) col (.head _)
  rw [← fixed.decode p hp u ht i hi]
  apply total_congr
  intro w hw
  by_cases zero : P.port p i w = 0
  · simp [zero]
  obtain ⟨panel,hp',v,hv,rfl⟩ := fixed.physical p hp i hi w hw zero
  have mem : (P.basis p).Z u (panel.base + v) ∈ col := by
    apply List.mem_flatMap.mpr
    refine ⟨panel,hp',List.mem_append_left _ (List.mem_flatMap.mpr ⟨v,List.mem_range.mpr hv,?_⟩)⟩
    unfold Folded.physicalRows
    split <;> exact .head _
  rcases bits _ mem with h | h <;> simp [h]

theorem binding {T d : Nat} {useToken : Nat → Bool} {source : Matrix Int}
    (fixed : P.Sealed k T d useToken source) {a : Alpha} {z : Response}
    (second : P.Checked k T a z) (i j : Nat) (hi : i < d) (hj : j < 18) :
    P.read k z i j =
      (total T fun t => if useToken t then source i t * coeff a t j else 0) ∨ P.Collision k T a z := by
  by_cases col : P.Collision k T a z
  · exact .inr col
  left
  rw [← P.scatter fixed.coverage (fun t => source i t * coeff a t j)]
  apply total_congr
  intro p hp
  have eq := (Folded.fold_consistency_difference (second p hp j hj)).resolve_right
    (fun diff => col ⟨p,hp,j,hj,diff⟩)
  have dotEq : dot k.width (P.port p i) (z p j) = dot k.width (P.port p i)
      (Folded.mix (P.basis p).Z (fun u => P.beta T a p j u.val)) := by
    apply total_congr
    intro w hw
    exact congrArg (P.port p i w * ·) (eq w hw)
  rw [dotEq, dot_mix]
  apply fin_total
  intro u
  dsimp only [beta]
  split
  · next ht => rw [P.read_basis k fixed p hp u ht i hi]
  · exact Int.mul_zero _

end TokenPack

structure Packs where
  H : Nat → Nat → TokenPack
  M : TokenPack

structure Answers where
  H : Nat → Nat → TokenPack.Response
  M : TokenPack.Response

variable (L : DownLayer) (k : DownKey) (P : Packs)

def routed (e r t : Nat) := decide ((L.route t r).val = e)

structure Pinned : Prop where
  hidden : ∀ e, e < 257 → ∀ r, r < 9 →
    (P.H e r).Sealed k L.tokens L.inputs (L.routed e r) (fun i t => L.hidden t r i)
  mixed : P.M.Sealed k L.tokens L.outputs (fun _ => true) L.mixed

structure Checked (a : Alpha) (z : Answers) : Prop where
  hidden : ∀ e, e < 257 → ∀ r, r < 9 → (P.H e r).Checked k L.tokens a (z.H e r)
  mixed : P.M.Checked k L.tokens a z.M

def Break (a : Alpha) (z : Answers) :=
  (∃ e, e < 257 ∧ ∃ r, r < 9 ∧ (P.H e r).Collision k L.tokens a (z.H e r)) ∨
  P.M.Collision k L.tokens a z.M

def opened (z : Answers) : Folds where
  H e i j := total 9 fun r => L.weight r * (P.H e r).read k (z.H e r) i j
  M := P.M.read k z.M

structure Matches (a : Alpha) (z : Folds) : Prop where
  hidden : ∀ e, e < 257 → ∀ i, i < L.inputs → ∀ j, j < 18 → z.H e i j = L.zH a e i j
  mixed : ∀ c, c < L.outputs → ∀ j, j < 18 → z.M c j = L.zM a c j

theorem binding_or_msis (fixed : L.Pinned k P) {a : Alpha} {z : Answers}
    (second : L.Checked k P a z) :
    L.Matches a (L.opened k P z) ∨ L.Break k P a z := by
  by_cases col : L.Break k P a z
  · exact .inr col
  left
  constructor
  · intro e he i hi j hj
    unfold opened zH mm selected
    dsimp only
    simp only [mul_sum]
    rw [CoInference.swap L.tokens 9]
    apply total_congr
    intro r hr
    have h := ((P.H e r).binding k (fixed.hidden e he r hr) (second.hidden e he r hr)
      i j hi hj).resolve_right (fun v => col (.inl ⟨e,he,r,hr,v⟩))
    rw [h, scale]
    apply total_congr
    intro t _
    simp only [routed, decide_eq_true_eq]
    split <;> simp [Int.mul_assoc]
  · intro c hc j hj
    have h := (P.M.binding k fixed.mixed second.mixed c j hc hj).resolve_right
      (fun v => col (.inr v))
    simpa only [ite_true, opened, zM, mm] using h

private theorem matches_check {a : Alpha} {z : Folds} {R : List E4} (eq : L.Matches a z)
    (pass : L.check z R) : L.algebraicTest a R := by
  apply (compareRows_iff 18 (L.left (L.folds a) R) (L.right (L.folds a) R)).mpr
  intro j hj
  have h := (compareRows_iff 18 (L.left z R) (L.right z R)).mp pass j hj
  refine Eq.trans ?_ (h.trans ?_)
  · apply total_congr
    intro e he
    apply total_congr
    intro i hi
    exact congrArg (fun x => rowProject L.outputs R (fun c => L.W e c i) * embedE4 x)
      (eq.hidden e he i hi j hj).symm
  · apply total_congr
    intro c hc
    exact congrArg (fun x => embedE4 x * R.getD c 0) (eq.mixed c hc j hj)

open Classical in
/-- Accepting a response without extracting the displayed B4 collision.
Both the B4 response and the extraction event refer to the very same draw. -/
noncomputable def acceptedWithoutBreak (answer : Alpha → List E4 → Answers)
    (a : Alpha) (R : List E4) : Bool :=
  let z := answer a R
  decide (L.Checked k P a z ∧ L.check (L.opened k P z) R ∧ ¬ L.Break k P a z)

theorem bound_opened (room : L.Headroom) (bad : L.Wrong) (fixed : L.Pinned k P)
    (answer : Alpha → List E4 → Answers) :
    L.probability (L.acceptedWithoutBreak k P answer) ≤
      Frac.ofDiv 1 (255^18) + Frac.ofDiv 1 (P60^4) := by
  apply L.mixture_bound room bad
  intro a _ R accepted
  simp only [acceptedWithoutBreak, decide_eq_true_eq] at accepted
  obtain ⟨checked,passed,safe⟩ := accepted
  exact L.matches_check ((L.binding_or_msis k P fixed checked).resolve_right safe) passed

end DownLayer

/-- A fixed wrong mixture with one synchronized draw per token. The bound
holds on the canonical folds and on arbitrary checked responses outside
the extracted MSIS event. No statistical cost is assigned to key binding. -/
theorem token_synced_shared_rdown_mixture_sound (L : DownLayer)
    (room : L.Headroom) (bad : L.Wrong) :
    let ε := Frac.ofDiv 1 (255^18) + Frac.ofDiv 1 (P60^4)
    L.probability L.algebraicTest ≤ ε ∧
    (∀ k P, L.Pinned k P → ∀ answer, L.probability (L.acceptedWithoutBreak k P answer) ≤ ε) ∧
    ε < Frac.twoNeg 142 := by
  exact ⟨L.mixture_bound room bad _ (fun _ _ _ pass => pass),
    fun k P => L.bound_opened k P room bad, by decide +kernel⟩

def ceiling (limit : Int) (shift : Nat) : Int :=
  let d := ((2^shift : Nat) : Int)
  limit*d + d/2 - (if shift ≠ 0 ∧ 0 ≤ limit then 1 else 0)

theorem ceiling_sound {limit x : Int} {shift : Nat} (lo : -(2^31) ≤ limit)
    (bound : x ≤ ceiling limit shift) : roundShift x shift ≤ limit := by
  rw [roundRem_away]
  suffices (roundRem .away shift x).1 ≤ limit by omega
  simp only [roundRem, biased, TieRule.adjust, Int.ediv_le_iff_le_mul
    (show 0 < ((2^shift : Nat) : Int) by exact_mod_cast Nat.two_pow_pos _)]
  unfold ceiling at bound
  dsimp only at bound
  cases shift with
  | zero => simp at bound ⊢; omega
  | succ t =>
    have nonpos (h : limit < 0) : limit * ((2^(t+1) : Nat) : Int) ≤ -((2^(t+1) : Nat) : Int) := by
      have := Int.mul_le_mul_of_nonneg_right (show limit ≤ -1 by omega)
        (Int.natCast_nonneg (2^(t+1)))
      simpa using this
    simp only [Nat.pow_succ, Int.natCast_mul, Int.cast_ofNat_Int] at nonpos bound ⊢
    simp only [Nat.succ_ne_zero, ne_eq, not_false_eq_true, true_and, Nat.succ_pos] at bound ⊢
    by_cases hl : limit < 0
    · have := nonpos hl
      simp only [show ¬ 0 ≤ limit by omega, ↓reduceIte] at bound
      have pow := Nat.two_pow_pos t
      have hx : x < 0 := by omega
      simp only [hx, decide_true, Bool.toNat_true]; omega
    · simp only [show 0 ≤ limit by omega, ↓reduceIte] at bound
      omega

/-! ## Fixed extracted Q20 wires

Each projected equation uses a uniform field vector. Only its marginal law
is needed. The checked data, including the routing lists, are fixed before
that draw. These are equations after separating the batched projections.
-/
namespace Circuit

structure Test where
  arity : Nat
  check : List E4 → Bool

def Test.mass (t : Test) :=
  Frac.ofDiv (fieldHits t.arity t.check) (tuples field t.arity).length

def Safe (tests : List Test) :=
  ∀ t ∈ tests, ¬ t.mass ≤ Frac.ofDiv 1 (P60^4)

def Pass (tests : List Test) (draw : Test → List E4) :=
  ∀ t ∈ tests, t.check (draw t) = true

structure Draws (coins : List Ω) (draw : Ω → Test → List E4) (tests : List Test) : Prop where
  live : 0 < coins.length
  marginal : ∀ t ∈ tests, SameMass (chance coins fun w => t.check (draw w t) = true) t.mass

variable {tests : List Test} {W : Q20.Weights}

def projection (n d : Nat) (A : Matrix Int) (x u : Vec) : Test :=
  ⟨n, fun R => decide (twoSided n d A x R = rowProject n R u)⟩

private theorem projected {n d : Nat} {A : Matrix Int} {x u : Vec}
    (safe : Safe tests) (tested : projection n d A x u ∈ tests) (j : Nat) (hj : j < n) :
    embedE4 (u j) = embedE4 (dot d (A j) x) := by
  apply Classical.byContradiction
  intro ne
  exact safe _ tested (matvec_count (m := n) (W := A) (x := x) (u := u) (d := d)
    ⟨j,hj,ne⟩).2.1

private theorem dot_bound {d : Nat} {a x : Vec} (width : d ≤ 8192)
    (hw : ∀ i, i < d → (a i).natAbs ≤ 2^15)
    (hx : ∀ i, i < d → (x i).natAbs ≤ 2^31) :
    (dot d a x).natAbs ≤ 2^59 := by
  apply Nat.le_trans (total_bound _ d (2^15 * 2^31) _)
  · exact Nat.le_trans (Nat.mul_le_mul_right _ width) (by decide)
  intro i hi
  rw [Int.natAbs_mul]
  exact Nat.mul_le_mul (hw i hi) (hx i hi)

def RoundRow (x : Int) (k : Nat) (z : Int) : Prop :=
  ∃ y r : Nat, r < 2^k ∧ x.natAbs + (2^k)/2 = y*2^k + r ∧
    z = (if x < 0 then -(y : Int) else y) ∧ -(2^31) ≤ z ∧ z < 2^31

theorem RoundRow.sound {x z k} (row : RoundRow x k z) : roundShift x k = z := by
  obtain ⟨y,r,hr,eq,hz,lo,hi⟩ := row
  rw [roundShift_from_remainder _ _ y r hr eq, ← hz]
  omega

/-- The scale has two base-2^22 limbs. The high limb of the biased
product is corrected by 64*s before its signed 36-bit range check. -/
def RmsRow (x : Int) (s : Nat) (y : Int) : Prop :=
  ∃ a b p q carry hi r : Int,
    0 ≤ a ∧ a < 2^22 ∧ 0 ≤ b ∧ b < 2^22 ∧ (s:Int) = a + 2^22*b ∧
    p = (x + 2^28)*a ∧ q = (x + 2^28)*b ∧
    0 ≤ p - 2^22*carry ∧ p - 2^22*carry < 2^22 ∧
    hi = q + carry - 64*s ∧ -(2^35) ≤ hi ∧ hi < 2^35 ∧
    -(2^31) ≤ y ∧ y < 2^31 ∧ -(2^27) ≤ r ∧ r < 2^27 ∧ (y = 0 → r ≠ -(2^27)) ∧
    (p - 2^22*carry + hi*2^22) % (P60:Int) = signedRaw 28 y r % (P60:Int)

theorem RmsRow.sound {x y : Int} {s : Nat} (ok : RmsRow x s y) :
    roundShift (x * s) 28 = y := by
  obtain ⟨a,b,p,q,c,h,r,_,_,_,_,scale,hp,hq,low,high,he,hl,hh,yl,yh,rl,rh,tie,eq⟩ := ok
  have num : x * (s:Int) = p - 2^22*c + h*2^22 := by
    rw [he,hp,hq,scale]
    grind only
  have exactNum : x * (s:Int) = signedRaw 28 y r := by
    unfold P60 at eq
    unfold signedRaw at eq ⊢
    simp only [show (2^28:Nat) = 268435456 by decide, show 0 < (28:Nat) by decide,
      true_and] at eq ⊢
    split at eq <;> split <;> omega
  rw [exactNum,roundRem_away]
  simp only [roundRem,biased,TieRule.adjust,signedRaw,show 0 < (28:Nat) by decide,
    true_and, show (2^28:Nat) = 268435456 by decide]
  by_cases neg : y < 0
  · simp only [neg,↓reduceIte]
    have hn : y * (((268435456 : Nat)) : Int) + r + 1 < 0 := by omega
    simp only [hn,decide_true,Bool.toNat_true]
    omega
  · simp only [neg,↓reduceIte]
    by_cases hn : y * (((268435456 : Nat)) : Int) + r + 0 < 0
    · simp only [hn,decide_true,Bool.toNat_true]; omega
    · simp only [hn,decide_false,Bool.toNat_false]; omega

/-- Each continuation consumes the values on the preceding wires. The
matrix port uses the quotient, centered remainder and sign correction.
There is no private vector of unrounded dot products. -/
inductive Checked (W : Q20.Weights) (tests : List Test) : Program α → α → Prop where
  | done (out : α) : Checked W tests (.done out) out
  | linear {p : Address} {count : Nat} {x : Vec} {f out} (y r : Vec)
      (width : p.n ≤ 8192) (fits : count ≤ 2^p.m.val)
      (hw : ∀ j, j < count → ∀ i, i < p.n → (W.matrices p j i).natAbs ≤ 2^15)
      (hx : ∀ i, i < p.n → (x i).natAbs ≤ 2^31)
      (ports : ∀ j, j < count → SignedPort (W.shift p j) (y j) (r j))
      (tested : projection count p.n (W.matrices p) x
        (fun j => signedRaw (W.shift p j) (y j) (r j)) ∈ tests)
      (tail : Checked W tests (f (activeRows (p := p) count fun i =>
        signedRaw (W.shift p i.val) (y i.val) (r i.val))) out) :
      Checked W tests (.linear p count x f) out
  | norm {x : List Int} {n f out} (s : Nat) (z : Int → Int)
      (hn : 0 < n) (hs : 0 < s ∧ s < 2^39) (small : ∀ a ∈ x, -(2^28) ≤ a ∧ a < 2^28)
      (lo : s^2 * rmsDenominator x (n*1099512) ≤ n*2^96)
      (hi : n*2^96 < (s+1)^2 * rmsDenominator x (n*1099512))
      (round : ∀ a ∈ x, RmsRow a s (z a))
      (tail : Checked W tests (f (x.map z)) out) : Checked W tests (.norm x n f) out
  | ratio {n : Int} {d : Nat} {f out} (y : Nat) (hn : 0 ≤ n)
      (sum : 0 < d ∧ d < 2^29) (hy : y < 2^21)
      (row : 0 ≤ 2*n + d - 2*(y:Int)*d ∧ 2*n + d - 2*(y:Int)*d < 2*(d:Int))
      (tail : Checked W tests (f (y:Int)) out) : Checked W tests (.ratio n d f) out
  | route {score ids losers f out} (perm : (ids ++ losers).Perm (List.range 256))
      (size : ids.length = 8) (chain : RankChain score losers ids)
      (tail : Checked W tests (f ids) out) : Checked W tests (.route score f) out

theorem Checked.sound {p : Program α} {out : α} (safe : Safe tests)
    (rows : Checked W tests p out) : p.eval W.matrices = out := by
  induction rows with
  | done => rfl
  | @linear p count x f out y r width _ hw hx ports tested _ ih =>
    have eq : activeRows (p := p) count (project W.matrices p x) =
        activeRows (p := p) count (fun i => signedRaw (W.shift p i.val) (y i.val) (r i.val)) := by
      funext j
      unfold activeRows
      split
      · next hj =>
        exact (signed_port_exact (ports _ hj) (dot_bound width (hw _ hj) hx)
          (projected safe tested _ hj)).1.symm
      · rfl
    rw [Program.eval, eq]; exact ih
  | @norm x n f out s z hn _ _ lo hi round _ ih =>
    have norm : q20Norm x n = x.map z := by
      rw [q20_norm_from_slacks x n s (n*2^96 - s^2 * rmsDenominator x (n*1099512))
        ((s+1)^2 * rmsDenominator x (n*1099512) - (n*2^96 + 1)) hn (by omega) (by omega)]
      exact List.map_congr_left fun a ha => (round a ha).sound
    rw [Program.eval,norm]; exact ih
  | @ratio n d f out y hn _ hy row _ ih =>
    obtain ⟨r,hr,eq⟩ := softmax_double_row hn row
    have correct : roundDiv n d = (y:Int) := by
      rw [roundDiv_from_remainder _ _ y r hr eq, ite_eq_right (by omega)]
      omega
    rw [Program.eval,correct]; exact ih
  | route perm size chain _ ih =>
    rw [Program.eval, ← (top_eight_from_rows perm size chain).1]; exact ih

def output := headAddress "output.weight"

/-- The winner has a signed 59-bit raw port. Each other coordinate is
reconstructed from one of two thresholds and an unsigned 58-bit slack. -/
def Head (W : Q20.Weights) (tests : List Test) (tokens : List Token) (h : Hidden m)
    (w : Token) : Prop :=
  ∃ x u : Vec, ∃ score : Int,
    Checked W tests ((Q20.model W m).mixer tokens h) x ∧
    (∀ j, j < 248320 → ∀ i, i < 2048 → (W.matrices output j i).natAbs ≤ 2^15) ∧
    (∀ i, i < 2048 → (x i).natAbs ≤ 2^31) ∧
    (∀ v : Token, W.shift output v.val ≤ 24) ∧
    (-(2^58) ≤ u w.val ∧ u w.val < 2^58) ∧
    RoundRow (u w.val) (W.shift output w.val) score ∧ -(2^31) ≤ score - 1 ∧
    (∀ v : Token, v ≠ w → ∃ slack : Nat, slack < 2^58 ∧
      u v.val = ceiling (score - if v.val < w.val then 1 else 0) (W.shift output v.val) - slack) ∧
    projection 248320 2048 (W.matrices output) x u ∈ tests

private theorem threshold_range {b : Int} {s : Nat}
    (hb : b.natAbs ≤ 2^31) (hs : s ≤ 24) : (ceiling b s).natAbs ≤ 2^56 := by
  have hd := Nat.pow_le_pow_right (show 0 < 2 by decide) hs
  have h : (b * ((2^s : Nat) : Int)).natAbs ≤ 2^31 * 2^24 := by
    rw [Int.natAbs_mul,Int.natAbs_natCast]
    exact Nat.mul_le_mul hb hd
  have nonneg := Int.natCast_nonneg (2^s)
  unfold ceiling
  dsimp only
  split <;> omega

theorem Head.sound {tokens : List Token} {h : Hidden m} {w : Token}
    (safe : Safe tests) (rows : Head W tests tokens h w) :
    Winner (lm_head (Q20.model W m) tokens h) w := by
  obtain ⟨x,u,score,mix,hw,hx,hs,win,rounded,lo,slacks,tested⟩ := rows
  have hi : score < 2^31 := by obtain ⟨_,_,_,_,_,_,hi⟩ := rounded; exact hi
  have exactDot (v : Token) : u v.val = dot 2048 (W.matrices output v.val) x := by
    have mag : (u v.val).natAbs ≤ 2^59 := by
      by_cases eq : v = w
      · subst v; omega
      obtain ⟨a,ha,row⟩ := slacks v eq
      have := threshold_range (b := score - if v.val < w.val then 1 else 0)
        (by split <;> omega) (hs v)
      omega
    have dotMag : (dot 2048 (W.matrices output v.val) x).natAbs ≤ 2048 * (2^15 * 2^31) := by
      apply total_bound
      intro i hi
      rw [Int.natAbs_mul]
      exact Nat.mul_le_mul (hw _ v.isLt i hi) (hx i hi)
    exact small_inj (by unfold P60; omega) (projected safe tested _ v.isLt)
  have eq (v : Token) : lm_head (Q20.model W m) tokens h v =
      roundShift (u v.val) (W.shift output v.val) := by
    unfold lm_head
    rw [show ((Q20.model W m).mixer tokens h).eval (Q20.model W m).weights = x from
      mix.sound safe, exactDot v]
    rfl
  have beats (v : Token) (ne : v ≠ w) :
      lm_head (Q20.model W m) tokens h v ≤ score - if v.val < w.val then 1 else 0 := by
    obtain ⟨a,_,row⟩ := slacks v ne
    rw [eq]
    exact ceiling_sound (by split <;> omega) (by omega)
  constructor
  · intro v
    by_cases same : v = w
    · rw [same]; omega
    have := beats v same
    rw [eq w,rounded.sound]
    split at this <;> omega
  · intro v hv
    have := beats v (by intro e; subst v; omega)
    rw [ite_eq_left hv] at this
    rw [eq w,rounded.sound]
    omega

/-- The flattened key has one row per coefficient of each of 26 ring
elements. Its construction from ring keys is external to the experiment. -/
structure Edges where
  key : Key
  root : Fin 40 → Vec
  left : Fin 40 → Vec
  right : Fin 40 → Nat → Vec

def masksLen := 144 * 64

def edgeLen (s : Statement) :=
  masksLen + 2 * ((s.prompt.length + (s.generated.length - 1)) * 8192)

def digitRange (n : Nat) (d : Vec) :=
  ∀ i, i < n → if i < masksLen then -2048 ≤ d i ∧ d i < 2048
    else if (i - masksLen) % 2 = 0 then 0 ≤ d i ∧ d i < 65536
    else -32768 ≤ d i ∧ d i < 32768

private theorem digit_small {n : Nat} {d : Vec} (ok : digitRange n d) :
    Small n 65535 d := by
  intro i hi
  have := ok i hi
  split at this
  · omega
  split at this <;> omega

def edgeRead (m len : Nat) (d : Vec) : Hidden m := fun i =>
  if i.val < len then d (masksLen + 2*i.val) + 65536*d (masksLen + 2*i.val+1) else 0

def edgeTest (k : Key) (n : Nat) (d root : Vec) : Test :=
  ⟨26*64, fun R => decide (rowProject (26*64) R (k.apply n d) = rowProject (26*64) R root)⟩

private theorem edge_count (n : Nat) (u v : Vec) (j : Nat) (hj : j < n)
    (nz : embedE4 (u j - v j) ≠ 0) :
    Test.mass ⟨n, fun R => decide (rowProject n R u = rowProject n R v)⟩ ≤
      Frac.ofDiv 1 (P60^4) := by
  apply project_probability (m := n) (by omega)
  apply project_count n (fun i => u i - v i) ⟨j,hj,nz⟩
    (fun R => decide (rowProject n R u = rowProject n R v))
  intro R pass
  rw [project_sub,_root_.of_decide_eq_true pass]
  grind only

private theorem edge_exact {k : Key} {n : Nat} {d root : Vec} (safe : Safe tests)
    (modulus : k.q = P60) (rank : k.rows = 26*64)
    (canon : ∀ j, j < 26*64 → 0 ≤ root j ∧ root j < (P60:Int))
    (tested : edgeTest k n d root ∈ tests) :
    ∀ j, j < k.rows → k.apply n d j = root j := by
  intro j hj
  rw [rank] at hj
  apply Classical.byContradiction
  intro ne
  have nz : embedE4 (k.apply n d j - root j) ≠ 0 := by
    intro eq
    apply ne
    apply small_inj
    · have := canon j hj
      unfold Key.apply
      rw [modulus]
      have pos : 0 < (P60:Int) := by decide
      have lo := Int.emod_nonneg (ip n (k.A j) d) (Int.ne_of_gt pos)
      have hi := Int.emod_lt_of_pos (ip n (k.A j) d) pos
      omega
    unfold embedE4 at eq ⊢
    rw [Ring.intCast_sub] at eq
    grind only
  exact safe _ tested (edge_count _ (k.apply n d) root j hj nz)

def Edges.Break (E : Edges) (s : Statement) :=
  ∃ l t, t < s.generated.length ∧ Collision E.key (edgeLen s) 131070
    (fun i => E.left l i - E.right l t i)

structure BoundaryRows (E : Edges) (tests : List Test) (s : Statement) (T : Trace m) : Prop where
  modulus : E.key.q = P60
  rank : E.key.rows = 26*64
  canonical : ∀ l j, j < 26*64 → 0 ≤ E.root l j ∧ E.root l j < (P60:Int)
  start : ∀ t, t < s.generated.length →
    T.consumer t 0 = T.producer t 0 ∧ (T.pinned t 0).hidden = T.producer t 0
  left : ∀ l, digitRange (edgeLen s) (E.left l) ∧
    edgeTest E.key (edgeLen s) (E.left l) (E.root l) ∈ tests
  right : ∀ l t, t < s.generated.length → digitRange (edgeLen s) (E.right l t) ∧
    edgeTest E.key (edgeLen s) (E.right l t) (E.root l) ∈ tests
  wires : ∀ (l : Fin 40) t, t < s.generated.length →
    let len := (context s t).length * 8192
    T.producer t l.succ = edgeRead m len (E.left l) ∧
    (T.pinned t l.succ).hidden = T.producer t l.succ ∧
    T.consumer t l.succ = edgeRead m len (E.right l t)

theorem BoundaryRows.linked {E : Edges} {s : Statement} {T : Trace m}
    (rows : BoundaryRows E tests s T) (safe : Safe tests) (bound : ¬ E.Break s) : Linked s T := by
  intro t ht i
  cases i using Fin.cases with
  | zero =>
    obtain ⟨a,b⟩ := rows.start t ht
    exact ⟨b.symm,a.trans b.symm⟩
  | succ l =>
    obtain ⟨x,xt⟩ := rows.left l
    obtain ⟨y,yt⟩ := rows.right l t ht
    have le := edge_exact safe rows.modulus rows.rank (rows.canonical l) xt
    have re := edge_exact safe rows.modulus rows.rank (rows.canonical l) yt
    rcases opening_unique_or_msis (k := E.key) (by rw [rows.modulus]; decide)
        (digit_small x) (digit_small y) (fun j hj => (le j hj).trans (re j hj).symm) with eq | col
    · obtain ⟨left,pin,right⟩ := rows.wires l t ht
      refine ⟨pin.symm,?_⟩
      rw [right,pin,left]
      funext j
      unfold edgeRead
      split
      · simp only [context, List.length_append, List.length_take] at *
        unfold edgeLen at eq
        rw [eq (masksLen + 2*j.val) (by omega),eq (masksLen + 2*j.val + 1) (by omega)]
      · rfl
    exact False.elim (bound ⟨l,t,ht,col⟩)

structure Certificate (W : Q20.Weights) (E : Edges) (tests : List Test) (s : Statement)
    (T : Trace m) : Prop where
  prompt : 0 < s.prompt.length
  generated : 0 < s.generated.length
  capacity : (s.prompt.length + (s.generated.length-1))*8192 ≤ 2^m
  input : ∀ t, t < s.generated.length → ∀ i, T.producer t 0 i =
    match (context s t)[i.val / 8192]? with
    | none => 0
    | some v => W.tensor "token_embd.weight" (v.val*2048 + i.val%2048)
  blocks : ∀ t, t < s.generated.length → ∀ l : Fin 40, Checked W tests
    ((Q20.model W m).block l (context s t) (T.consumer t l.castSucc)) (T.producer t l.succ)
  heads : ∀ t (ht : t < s.generated.length), Head W tests (context s t)
    (T.consumer t (Fin.last 40)) s.generated[t]
  edges : BoundaryRows E tests s T

theorem Certificate.discharge {E : Edges} {s : Statement} {T : Trace m}
    (rows : Certificate W E tests s T) (safe : Safe tests) :
    LocalChecks (Q20.model W m) s T :=
  ⟨fun t ht => funext (rows.input t ht), fun t ht l => (rows.blocks t ht l).sound safe,
   fun t ht => (rows.heads t ht).sound safe⟩

end Circuit

open Circuit in
/-- For a fixed certificate, a wrong graph either extracts a short
difference of two rank-26 openings or forces at least one fixed projection
to hit a proper hyperplane. No independence across tests is needed. -/
theorem qwen4_integer_graph_sound {W : Q20.Weights} {s : Statement} {T : Trace m}
    {E : Edges} {tests : List Test} {sample : Ω → Test → List E4}
    (law : Draws coins sample tests) (rows : Certificate W E tests s T) :
    Agrees (Q20.model W m) s T ∨ E.Break s ∨
    (chance coins (fun w => Pass tests (sample w)) ≤ Frac.ofDiv 1 (P60^4) ∧
      Frac.ofDiv 1 (P60^4) < Frac.twoNeg 239) := by
  by_cases safe : Safe tests
  · by_cases col : E.Break s
    · exact .inr (.inl col)
    exact .inl ((rows.discharge safe).agrees (rows.edges.linked safe col))
  right; right
  refine ⟨?_,by decide +kernel⟩
  have bad : ∃ t ∈ tests, t.mass ≤ Frac.ofDiv 1 (P60^4) := by
    apply Classical.byContradiction
    exact fun no => safe fun t ht small => no ⟨t,ht,small⟩
  obtain ⟨t,ht,small⟩ := bad
  exact Frac.le_trans (subevent law.live fun w pass => pass t ht)
    (Frac.le_trans (law.marginal t ht).le small)

namespace Circuit

/-- A single field equation, viewed as an affine function of the fresh
coefficient of any one call. Other calls can share the output-row draw.
The constant and slope must be independent of the selected coefficient,
but they need not be independent of each other. -/
structure Batch (coins : List Ω) (sample : Ω → Test → List E4) (tests : List Test)
    (accept : Ω → Prop) where
  slope : Test → Ω → E4
  other : Test → Ω → E4
  alpha : Test → Ω → E4
  zero : ∀ t ∈ tests, ∀ w, slope t w = 0 ↔ t.check (sample w t) = true
  equation : ∀ t ∈ tests, ∀ w, accept w → other t w + alpha t w * slope t w = 0
  uniform : ∀ t ∈ tests, ∀ f : E4 → E4 → E4 → Bool, SameMass
    (chance coins fun w => f (other t w) (slope t w) (alpha t w) = true)
    (Frac.ofDiv ((coins.map fun w => (field.filter (f (other t w) (slope t w))).length).sum)
      (coins.length * field.length))

private theorem affine_hits (b a : E4) :
    (field.filter fun r => decide (a ≠ 0 ∧ b + r*a = 0)).length ≤ 1 := by
  by_cases ha : a = 0
  · rw [List.filter_eq_nil_iff.mpr (by intro x _; simp [ha])]
    decide
  apply roots_le (degree_affine b a) _ (full_field_draw.1.filter _)
  · intro r hr
    exact (_root_.of_decide_eq_true (List.mem_filter.mp hr).2).2
  by_cases hb : b = 0
  · exact ⟨1,by grind only⟩
  exact ⟨0,by grind only⟩

theorem Batch.bound {tests : List Test} {sample : Ω → Test → List E4} {accept : Ω → Prop}
    (batch : Batch coins sample tests accept) (law : Draws coins sample tests)
    {t : Test} (ht : t ∈ tests) (rare : t.mass ≤ Frac.ofDiv 1 (P60^4)) :
    chance coins accept ≤ Frac.ofDiv 1 (P60^4) + Frac.ofDiv 1 (P60^4) := by
  let f := fun b a r : E4 => decide (a ≠ 0 ∧ b + r*a = 0)
  have count (xs : List Ω) :
      ((xs.map fun w => (field.filter (f (batch.other t w) (batch.slope t w))).length).sum)
      ≤ xs.length := by
    induction xs with
    | nil => exact Nat.le_refl _
    | cons w xs ih =>
      simp only [List.map_cons,List.sum_cons,List.length_cons]
      have := affine_hits (batch.other t w) (batch.slope t w)
      unfold f at ih ⊢
      omega
  apply Frac.le_trans (split_event law.live accept (fun w => t.check (sample w t) = true))
  refine Frac.add_le_add ?_ (Frac.le_trans (law.marginal t ht).le rare)
  apply Frac.le_trans _ (Frac.le_trans (batch.uniform t ht f).le ?_)
  · apply subevent law.live
    intro w h
    exact decide_eq_true ⟨fun e => h.2 ((batch.zero t ht w).mp e),batch.equation t ht w h.1⟩
  · have pos : 0 < P60^4 := by decide
    rw [full_field_draw.2.1, Frac.le_def]
    simp only [Frac.ofDiv, dite_eq_left pos, dite_eq_left (Nat.mul_pos law.live pos), Nat.one_mul]
    exact Nat.mul_le_mul_right _ (count coins)

end Circuit

open Circuit in
/-- One more field draw suffices to separate a selected projection in an
affine batch. The certificate is fixed before either stage of the test. -/
theorem qwen4_batched_graph_sound {W : Q20.Weights} {s : Statement} {T : Trace m}
    {E : Edges} {tests : List Test} {sample : Ω → Test → List E4} {accept : Ω → Prop}
    (law : Draws coins sample tests) (rows : Certificate W E tests s T)
    (batch : Batch coins sample tests accept) :
    Agrees (Q20.model W m) s T ∨ E.Break s ∨ chance coins accept < Frac.twoNeg 238 := by
  by_cases safe : Safe tests
  · by_cases col : E.Break s
    · exact .inr (.inl col)
    exact .inl ((rows.discharge safe).agrees (rows.edges.linked safe col))
  right; right
  have bad : ∃ t ∈ tests, t.mass ≤ Frac.ofDiv 1 (P60^4) := by
    apply Classical.byContradiction
    exact fun no => safe fun t ht small => no ⟨t,ht,small⟩
  obtain ⟨t,ht,small⟩ := bad
  exact Frac.lt_of_le_of_lt (batch.bound law ht small) (by decide +kernel)

end Spliff.FullTransformer
