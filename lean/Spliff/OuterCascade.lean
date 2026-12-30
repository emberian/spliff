import Spliff.LeafSumcheck
open PositiveConeGram.Extraction PositiveConeGram.SchwartzZippel

namespace Spliff.OuterCascade

def Q36 : Nat := 2^36 - 303
def P61 : Nat := 2^61 - 1
def M_crt : Nat := Q36 * P61

theorem modulus_bounds : 0 < Q36 ∧ 2^35 < Q36 ∧ Q36 < 2^36 ∧
    P61 = Spliff.p ∧ 2^96 < M_crt ∧ M_crt < 2^97 := by decide +kernel

instance : NeZero Q36 := ⟨Nat.ne_of_gt modulus_bounds.1⟩

/-! Euclidean division after adding 42 implements the centered remainder
also for negative coefficients. The residual is part of the decomposition. -/

def digit (x : Int) := (x+42) % 85 - 42
def carry (x : Int) := (x+42) / 85

def digits : Nat → Int → List Int
  | 0, _ => []
  | n+1, x => digit x :: digits n (carry x)

def residual : Nat → Int → Int
  | 0, x => x
  | n+1, x => residual n (carry x)

def value : List Int → Int
  | [] => 0
  | d :: ds => d + 85 * value ds

def Balanced (ds : List Int) := ∀ d ∈ ds, -42 ≤ d ∧ d ≤ 42

theorem digit_spec (x : Int) : -42 ≤ digit x ∧ digit x ≤ 42 ∧ digit x + 85*carry x = x := by
  unfold digit carry
  omega

theorem digits_spec (n : Nat) (x : Int) :
    (digits n x).length = n ∧ Balanced (digits n x) ∧
    value (digits n x) + 85^n * residual n x = x := by
  induction n generalizing x with
  | zero => simp [digits,Balanced,value,residual]
  | succ n ih =>
    obtain ⟨len,bal,eq⟩ := ih (carry x)
    obtain ⟨lo,hi,h⟩ := digit_spec x
    rw [digits]
    refine ⟨by simp [len],?_,?_⟩
    · intro d hd
      rcases List.mem_cons.mp hd with rfl|hd
      · exact ⟨lo,hi⟩
      · exact bal d hd
    · rw [value,residual,Int.pow_succ,Int.mul_comm (85^n),Int.mul_assoc,
        Int.add_assoc,← Int.mul_add,eq,h]

theorem balanced_bound {ds : List Int} (h : Balanced ds) :
    2 * (value ds).natAbs < 85^ds.length := by
  induction ds with
  | nil => decide
  | cons d ds ih =>
    have hd := h d (.head _)
    have ht := ih (fun x hx => h x (.tail _ hx))
    rw [value,List.length_cons,Nat.pow_succ]
    omega

theorem balanced_decomposition (n : Nat) (x : Int) (h : 2*x.natAbs < 85^n) :
    residual n x = 0 ∧ value (digits n x) = x := by
  obtain ⟨len,bal,eq⟩ := digits_spec n x
  have bound := balanced_bound bal
  rw [len] at bound
  have zero : 85^n * residual n x = 0 := by
    apply Int.eq_zero_of_dvd_of_natAbs_lt_natAbs (Int.dvd_mul_right (85^n) _)
    rw [Int.natAbs_pow]
    change _ < 85^n
    omega
  have pos : (85:Int)^n ≠ 0 := Int.pow_ne_zero (by decide)
  exact ⟨(Int.mul_eq_zero.mp zero).resolve_left pos,by omega⟩

theorem centered_six_planes (x : Int) (h : 2*x.natAbs ≤ Q36) :
    Balanced (digits 6 x) ∧ value (digits 6 x) = x :=
  ⟨(digits_spec 6 x).2.1,(balanced_decomposition 6 x
    (Nat.lt_of_le_of_lt h (show Q36 < 85^6 by decide))).2⟩

/-- The two checks must use the same signed integer on both sides.
The constants below certify the Bézout identity for the two moduli. -/
theorem crt_dvd (z : Int) (a : (Q36 : Int) ∣ z) (b : (P61 : Int) ∣ z) :
    (M_crt : Int) ∣ z := by
  obtain ⟨u,hu⟩ := a
  obtain ⟨v,hv⟩ := b
  have bez : (Q36 : Int) * 853506912590727176 + (P61 : Int) * (-25436488057) = 1 := by decide +kernel
  refine ⟨853506912590727176 * v + (-25436488057) * u,?_⟩
  rw [M_crt,Int.natCast_mul,Int.mul_add]
  calc
    z = ((Q36 : Int) * 853506912590727176 + (P61 : Int) * (-25436488057)) * z :=
      by rw [bez,Int.one_mul]
    _ = _ := by
      rw [Int.add_mul]
      congr 1
      · rw [hv]; ac_rfl
      · rw [hu]; ac_rfl

def DualCheck (X p Q : Int) :=
  X % (Q36 : Int) = p*Q % (Q36 : Int) ∧ X % (P61 : Int) = p*Q % (P61 : Int)

theorem tight_limb_bridge {X p Q : Int} (check : DualCheck X p Q)
    (bound : 2 * (X.natAbs + p.natAbs * Q.natAbs) < M_crt) : X = p*Q := by
  have dvd := crt_dvd (X-p*Q)
    (Int.dvd_of_emod_eq_zero (Int.emod_eq_emod_iff_emod_sub_eq_zero.mp check.1))
    (Int.dvd_of_emod_eq_zero (Int.emod_eq_emod_iff_emod_sub_eq_zero.mp check.2))
  apply Int.eq_of_sub_eq_zero
  apply Int.eq_zero_of_dvd_of_natAbs_lt_natAbs dvd
  have h := Int.natAbs_sub_le X (p*Q)
  rw [Int.natAbs_mul] at h
  change _ < M_crt
  omega

theorem five_plane_bridge {X : Int} {ds : List Int} (len : ds.length = 5)
    (digitsOK : Balanced ds) (size : X.natAbs ≤ 2^95)
    (check : DualCheck X P61 (value ds)) :
    X = (P61 : Int) * value ds := by
  have q := balanced_bound digitsOK
  rw [len] at q
  apply tight_limb_bridge check
  change 2 * (X.natAbs + 2305843009213693951 * (value ds).natAbs) <
    158456324329858243326619156783
  omega

/-- Exact, local signed carry checks. Both boundary carries are checked. -/
def LimbCheck (p : Int) : Int → List Int → List Int → Prop
  | c, [], [] => c = 0
  | c, x::xs, q::qs => ∃ d, c + x - p*q = 85*d ∧ LimbCheck p d xs qs
  | _, _, _ => False

theorem LimbCheck.sound {p c : Int} {xs qs : List Int} (h : LimbCheck p c xs qs) :
    c + value xs = p * value qs := by
  induction xs generalizing c qs with
  | nil =>
    cases qs with
    | nil => simp only [LimbCheck] at h; simp [h,value]
    | cons => cases h
  | cons x xs ih =>
    cases qs with
    | nil => cases h
    | cons q qs =>
      obtain ⟨d,eq,tail⟩ := h
      rw [value,value,Int.mul_add p,Int.mul_left_comm p 85,← ih tail]
      omega

/-- A signed two-limb carry, and a five-plane quotient at the negative
endpoint. This exercises both bridge checks with nonzero carries. -/
theorem bridge_vectors :
    value [35,1] = 3 * value [40,0] ∧
    value (digits 5 (-2218526562)) = -2218526562 ∧
    (-(2305843009213693951 * 2218526562) : Int) =
      (P61 : Int) * value (digits 5 (-2218526562)) ∧
    value (digits 6 (-34359738216)) = -34359738216 := by
  have e := LimbCheck.sound (show LimbCheck 3 0 [35,1] [40,0] from ⟨-1,by decide,0,by decide,rfl⟩)
  rw [Int.zero_add] at e
  have decomp := balanced_decomposition 5 (-2218526562) (by decide)
  exact ⟨e,decomp.2,five_plane_bridge (digits_spec 5 (-2218526562)).1
    (digits_spec 5 (-2218526562)).2.1 (by decide) ⟨by decide +kernel,by decide +kernel⟩,
    (centered_six_planes (-34359738216) (by decide)).2⟩

def signed5 (z : Fin (85^5)) : Int := (z.val : Int) - 2218526562

theorem signed5_check (z : Fin (85^5)) :
    DualCheck (P61 * signed5 z) P61 (value (digits 5 (signed5 z))) := by
  have e := (balanced_decomposition 5 (signed5 z) (by have := z.isLt; unfold signed5; omega)).2
  rw [e]
  exact ⟨rfl,rfl⟩

theorem signed5_size (z : Fin (85^5)) :
    2 * (((P61 : Int)*signed5 z).natAbs +
      (P61 : Int).natAbs * (value (digits 5 (signed5 z))).natAbs) < M_crt := by
  have tight := balanced_bound (digits_spec 5 (signed5 z)).2.1
  rw [(digits_spec 5 (signed5 z)).1] at tight
  rw [Int.natAbs_mul]
  change 2 * (2305843009213693951 * (signed5 z).natAbs + 2305843009213693951 *
    (value (digits 5 (signed5 z))).natAbs) < 158456324329858243326619156783
  have bound : 2*(signed5 z).natAbs < 85^5 := by have := z.isLt; unfold signed5; omega
  omega

/-- The whole signed five-plane range fits the bridge with room to spare. -/
theorem quotient_certificate (z : Fin (85^5)) :
    let q := signed5 z
    let ds := digits 5 q
    ds.length = 5 ∧ Balanced ds ∧ 2*(value ds).natAbs < 85^5 ∧
    (M_crt : Int) ∣ (P61 : Int)*q - (P61 : Int)*value ds ∧
    (P61 : Int)*q = (P61 : Int)*value ds := by
  have tight := balanced_bound (digits_spec 5 (signed5 z)).2.1
  rw [(digits_spec 5 (signed5 z)).1] at tight
  have dvd := crt_dvd ((P61 : Int)*signed5 z - (P61 : Int)*value (digits 5 (signed5 z)))
    (Int.dvd_of_emod_eq_zero (Int.emod_eq_emod_iff_emod_sub_eq_zero.mp (signed5_check z).1))
    (Int.dvd_of_emod_eq_zero (Int.emod_eq_emod_iff_emod_sub_eq_zero.mp (signed5_check z).2))
  exact ⟨(digits_spec 5 (signed5 z)).1,(digits_spec 5 (signed5 z)).2.1,tight,dvd,
    tight_limb_bridge (signed5_check z) (signed5_size z)⟩

/-! The coefficient matrix of a module map over
R₃₆ = (ℤ/Q36)[X]/(X^64 + 1). A wraparound negates the coefficient.
The existing collision predicate measures the flattened integer norm. -/

open Lean.Grind
attribute [local instance] Ring.intCast
abbrev F := Fin Q36
abbrev R36 := Fin 64 → F

structure ModuleKey where
  rank : Nat
  width : Nat
  entry : Nat → Nat → Nat → Int

def ModuleKey.key (A : ModuleKey) : Key :=
  { q := Q36, rows := 64*A.rank
    A := fun r i =>
      let k := r%64
      let j := i%64
      let a := A.entry (r/64) (i/64)
      if j ≤ k then a (k-j) else -a (64+k-j) }

def ModuleKey.layer (A : ModuleKey) (n : Nat) : Split.Layer :=
  { height := 64*A.width, cols := n, width := 1, key := A.key,
    nJ := 0, J := fun _ _ => 0 }

theorem module_coefficients (A : ModuleKey) (n r i : Nat) :
    (A.layer n).height = 64*A.width ∧ (A.layer n).key.rows = 64*A.rank ∧
    (A.layer n).key.A r i =
      (if i%64 ≤ r%64 then A.entry (r/64) (i/64) (r%64-i%64)
       else -A.entry (r/64) (i/64) (64+r%64-i%64)) := ⟨rfl,rfl,rfl⟩

def embed (x : Int) : F := Int.cast x

/-- Zero extension outside the committed vector is enforced even for
non-power-of-two heights. -/
def padded (h : Nat) (w : Vec) (i : Nat) : F := if i < h then embed (w i) else 0

def evalAt (h : Nat) (w : Vec) (r : List F) : F := mle (padded h w) r

def mix (n : Nat) (c : Vec) (v : Nat → F) : F :=
  total n fun j => v j * embed (c j)

def weights (c : Vec) : Mat := fun i _ => c i

private theorem mle_affine (r : List F) (f g : Nat → F) (a : F) :
    mle (fun i => f i + g i * a) r = mle f r + mle g r * a := by
  induction r generalizing f g with
  | nil => rfl
  | cons x rs ih =>
    simp only [mle]
    rw [← ih]
    congr 1
    funext i
    simp only [restrictBit]
    grind only

private theorem mle_zero (r : List F) : mle (fun _ => (0:F)) r = 0 := by
  induction r with
  | nil => rfl
  | cons x rs ih =>
    rw [mle,show restrictBit x (fun _ => (0:F)) = fun _ => 0 from by
      funext i; unfold restrictBit; grind only]
    exact ih

theorem eval_fold (h n : Nat) (W : Mat) (c : Vec) (r : List F) :
    evalAt h (Split.fold n W (weights c) 0) r = mix n c (fun j => evalAt h (W j) r) := by
  induction n with
  | zero =>
    unfold evalAt mix
    have z : padded h (Split.fold 0 W (weights c) 0) = fun _ => 0 := by
      funext i
      simp [padded,Split.fold,sumR,embed,Ring.intCast_zero]
    rw [z,mle_zero,total]
  | succ n ih =>
    have e : padded h (Split.fold (n+1) W (weights c) 0) = fun i =>
        padded h (Split.fold n W (weights c) 0) i + padded h (W n) i * embed (c n) := by
      funext i
      simp only [padded,Split.fold,sumR,weights,embed,Ring.intCast_add,Ring.intCast_mul]
      split
      · rfl
      · simp only [Semiring.zero_mul,Semiring.add_zero]
    unfold evalAt mix at *
    rw [e,mle_affine,ih,total]

/-- A fixed pre-sumcheck commitment and a prefix-only polynomial strategy.
The post-sumcheck message can see the whole evaluation point. The response
also sees the mixing challenge. -/
structure Hop where
  A : ModuleKey
  cols : Nat
  claim : F
  q : Nat → F
  T : Mat
  rounds : Strategy F
  post : List F → Nat → F
  response : List F → Vec → Vec

def Hop.layer (s : Hop) := s.A.layer s.cols
def Hop.height (s : Hop) := 64*s.A.width
def Hop.Z (s : Hop) (r : List F) (c : Vec) : Mat := fun _ => s.response r c

def Hop.Committed (s : Hop) (W : Mat) (b : Nat) :=
  Split.Short s.height s.cols b W ∧ s.T = s.layer.observe W

/-- Public checks before discharging the response evaluation. -/
def Hop.Check (s : Hop) (b : Nat) (r t : List F) (c : Vec) :=
  s.cols = 2^t.length ∧ s.height ≤ 2^r.length ∧
  verifyQuadSumcheck s.claim s.rounds (mle (s.post (r++t)) t) (mle s.q (r++t)) (r++t) = true ∧
  Split.ValidAlpha s.cols 1 (weights c) ∧
  s.layer.Open s.T (weights c) (s.Z (r++t) c) (Split.bound s.cols b)

def Hop.Accept (s : Hop) (b : Nat) (r t : List F) (c : Vec) :=
  s.Check b r t c ∧
  evalAt s.height (s.response (r++t) c) r = mix s.cols c (s.post (r++t))

def Hop.ErrorVector (s : Hop) (W : Mat) (r : List F) (c : Vec) : Vec :=
  fun i => s.response r c i - Split.fold s.cols W (weights c) 0 i

def Hop.MSIS (s : Hop) (b : Nat) (W : Mat) (r : List F) (c : Vec) :=
  Collision s.A.key s.height (2 * Split.bound s.cols b) (s.ErrorVector W r c)

variable {s : Hop} {W : Mat} {b : Nat} {r t : List F}

/-- Bind the whole response, including coordinates invisible at the evaluation point. -/
theorem response_eq_fold_or_msis (pre : s.Committed W b)
    (safe : 2 * Split.bound s.cols b < Q36) {c : Vec} (acc : s.Check b r t c) :
    (∀ i, i < s.height → s.response (r++t) c i = Split.fold s.cols W (weights c) 0 i) ∨
    s.MSIS b W (r++t) c := by
  obtain ⟨_,_,_,ha,op⟩ := acc
  have good : s.layer.Open s.T (weights c) (Split.fold s.cols W (weights c)) (Split.bound s.cols b) := by
    refine ⟨Split.short_fold pre.1 ha,fun j _ i _ => ?_⟩
    rw [pre.2]
    exact s.layer.hom W (weights c) j i
  exact Split.Layer.unique_or_msis safe op good 0 (show 0 < 1 by decide)

/-- A single mixing challenge authenticates exactly its linear combination.
This reduction has no assumption of injectivity of the commitment. -/
theorem commit_before_sumcheck_step_sound (pre : s.Committed W b)
    (safe : 2 * Split.bound s.cols b < Q36) {c : Vec} (acc : s.Accept b r t c) :
    mix s.cols c (s.post (r++t)) = mix s.cols c (fun j => evalAt s.height (W j) r) ∨
    s.MSIS b W (r++t) c := by
  obtain ⟨check,tie⟩ := acc
  rcases response_eq_fold_or_msis pre safe check with same|bad
  · left
    have eq : padded s.height (s.response (r++t) c) =
        padded s.height (Split.fold s.cols W (weights c) 0) := by
      funext i
      unfold padded
      split
      · next hi => exact congrArg embed (same i hi)
      · rfl
    rw [← tie,← eval_fold]
    exact congrArg (fun v => mle v r) eq
  · exact .inr bad

def unitWeight (a : Nat) : Vec := fun j => if j = a then 1 else 0

theorem mix_unit (n a : Nat) (v : Nat → F) (h : a < n) : mix n (unitWeight a) v = v a := by
  have off (k : Nat) (hk : k ≤ a) : mix k (unitWeight a) v = 0 := by
    induction k with
    | zero => rfl
    | succ k ih =>
      unfold mix at *
      rw [total,ih (by omega)]
      simp [unitWeight,show k ≠ a by omega,embed,Ring.intCast_zero,Semiring.mul_zero]
  induction n with
  | zero => omega
  | succ n ih =>
    unfold mix at *
    rw [total]
    rcases Nat.lt_or_eq_of_le (Nat.le_of_lt_succ h) with lt|rfl
    · rw [ih lt]
      simp [unitWeight,show n ≠ a by omega,embed,Ring.intCast_zero,Semiring.mul_zero,Semiring.add_zero]
    · rw [off _ (Nat.le_refl _)]
      simp [unitWeight,embed,Ring.intCast_one,Semiring.mul_one]

private theorem mle_ext (rs : List F) (f g : Nat → F)
    (h : ∀ i, i < 2^rs.length → f i = g i) : mle f rs = mle g rs := by
  induction rs generalizing f g with
  | nil => exact h 0 (by decide)
  | cons x rs ih =>
    rw [mle,mle]
    apply ih
    intro i hi
    rw [List.length_cons,Nat.pow_succ] at h
    rw [restrictBit,restrictBit,h _ (by omega),h _ (by omega)]

theorem mle_split (f : Nat → F) (rs ts : List F) :
    mle f (rs++ts) =
      mle (fun j => mle (fun i => f (2^rs.length*j+i)) rs) ts := by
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

def table (h m : Nat) (W : Mat) (i : Nat) := padded h (W (i / 2^m)) (i % 2^m)

theorem mle_table (h : Nat) (W : Mat) (r t : List F) :
    mle (table h r.length W) (r++t) = mle (fun j => evalAt h (W j) r) t := by
  rw [mle_split]
  apply mle_ext
  intro j _
  apply mle_ext
  intro i hi
  have pos := Nat.pow_pos (n := r.length) (show 0 < 2 by decide)
  simp only [table,Nat.mul_add_div pos,Nat.div_eq_of_lt hi,Nat.add_zero,
    Nat.mul_add_mod,Nat.mod_eq_of_lt hi]

/-- Special soundness. Rewind only after the post commitment. Every unit
challenge sees exactly the same evaluation table and polynomial transcript.
On success the original sumcheck now has the actual committed table at
its terminal. Its separate polynomial soundness error still applies. -/
theorem sumcheck_reduction (pre : s.Committed W b) (safe : 2 * Split.bound s.cols b < Q36)
    (nonempty : 0 < s.cols) (forks : ∀ j, j < s.cols → s.Accept b r t (unitWeight j)) :
    ((∀ j, j < s.cols → s.post (r++t) j = evalAt s.height (W j) r) ∧
      passes s.claim s.rounds (table s.height r.length W) s.q (r++t) = true) ∨
    (∃ j, j < s.cols ∧ s.MSIS b W (r++t) (unitWeight j)) := by
  by_cases bad : ∃ j, j < s.cols ∧ s.MSIS b W (r++t) (unitWeight j)
  · exact .inr bad
  have same (j : Nat) (hj : j < s.cols) : s.post (r++t) j = evalAt s.height (W j) r := by
    have eq := (commit_before_sumcheck_step_sound pre safe (forks j hj)).resolve_right
      (fun e => bad ⟨j,hj,e⟩)
    rw [mix_unit _ _ _ hj,mix_unit _ _ _ hj] at eq
    exact eq
  obtain ⟨sz,_,ok,_⟩ := (forks 0 nonempty).1
  refine .inl ⟨same,?_⟩
  unfold passes
  rw [mle_table,← mle_ext t (s.post (r++t)) _ (fun j hj => same j (by rwa [sz]))]
  exact ok

/-! A one-ring, one-column instance with six nonempty sumcheck rounds.
The table is constant one. The public selector is the indicator at zero.
The reduction holds for every choice of module coefficients. -/
namespace Example

def point : List F := List.replicate 6 0
def ones : Mat := fun _ _ => 1
def selector (i : Nat) : F := if i = 0 then 1 else 0

def step (a : Vec) : Hop :=
  let A : ModuleKey := ⟨1,1,fun _ _ => a⟩
  { A := A, cols := 1, claim := 1, q := selector
    T := (A.layer 1).observe ones
    rounds := fun _ => ⟨1,-1,0⟩
    post := fun _ _ => 1
    response := fun _ c => Split.fold 1 ones (weights c) 0 }

theorem committed (a : Vec) : (step a).Committed ones 1 :=
  ⟨fun _ _ _ _ => Nat.le_refl 1,rfl⟩

theorem step_accepts (a : Vec) : (step a).Accept 1 point [] (unitWeight 0) := by
  have weightsOK : Split.ValidAlpha 1 1 (weights (unitWeight 0)) := by
    intro i hi j _
    have : i = 0 := by omega
    subst i
    exact show 1 ≤ 127 by decide
  refine ⟨⟨rfl,show 64 ≤ 2^6 by decide,?_,weightsOK,⟨Split.short_fold (committed a).1 weightsOK,?_⟩⟩,?_⟩
  · change verifyQuadSumcheck (1:F) (fun _ => ⟨1,-1,0⟩) 1 (mle selector point) point = true
    decide +kernel
  · intro j hj r _
    have eq : j = 0 := Nat.eq_zero_of_le_zero (Nat.le_of_lt_succ hj)
    subst j
    exact (step a).layer.hom ones (weights (unitWeight 0)) 0 r
  · change evalAt 64 (Split.fold 1 ones (weights (unitWeight 0)) 0) point =
      mix 1 (unitWeight 0) (fun _ => 1)
    rw [eval_fold,mix_unit 1 0 _ (by decide),mix_unit 1 0 _ (by decide)]
    decide +kernel

private theorem all_units (a : Vec) : ∀ j, j < (step a).cols → (step a).Accept 1 point [] (unitWeight j) := by
  intro j hj
  have : j = 0 := Nat.eq_zero_of_le_zero (Nat.le_of_lt_succ hj)
  subst j
  exact step_accepts a

theorem reduction (a : Vec) :
    mix 1 (unitWeight 0) ((step a).post point) = 1 ∧
    (mix 1 (unitWeight 0) ((step a).post point) =
      mix 1 (unitWeight 0) (fun j => evalAt 64 (ones j) point) ∨
      (step a).MSIS 1 ones point (unitWeight 0)) ∧
    (passes (step a).claim (step a).rounds (table 64 6 ones) selector point = true ∨
      ∃ j, j < 1 ∧ (step a).MSIS 1 ones point (unitWeight j)) :=
  ⟨mix_unit 1 0 ((step a).post point) (by decide),
    commit_before_sumcheck_step_sound (committed a)
      (show 2 * Split.bound 1 1 < Q36 by decide) (step_accepts a),
    (sumcheck_reduction (committed a) (show 2 * Split.bound 1 1 < Q36 by decide)
      (show 0 < 1 by decide) (all_units a)).imp_left And.right⟩

end Example

/-! Blinding after putting an invertible block of the published linear
equations in pivot form. A count of variables alone gives no rank
certificate. The systematic construction below has an explicit section. -/

abbrev Rings (n : Nat) := Fin n → R36
abbrev RingMatrix (e k : Nat) := Fin e → Fin k → R36

variable {e k d : Nat}

/-- A coefficient of the negacyclic convolution. -/
def mul36 (a b : R36) (i : Fin 64) : F :=
  total 64 fun j =>
    if h : j < 64 then
      let x := if hj : j ≤ i.val then a ⟨i.val-j,by omega⟩ else -a ⟨64+i.val-j,by omega⟩
      x * b ⟨j,h⟩
    else 0

def mat36 (D : RingMatrix e k) (v : Rings k) : Rings e :=
  fun i t => total k fun j => if h : j < k then mul36 (D i ⟨j,h⟩) (v ⟨j,h⟩) t else 0

def first (x : Rings (e+k)) : Rings e := fun i => x (Fin.castAdd k i)
def last (x : Rings (e+k)) : Rings k := fun i => x (Fin.natAdd e i)
def concat (u : Rings e) (v : Rings k) : Rings (e+k) :=
  Fin.addCases (motive := fun _ => R36) u v

@[simp] theorem first_concat (u : Rings e) (v : Rings k) : first (concat u v) = u := by
  funext i
  exact Fin.addCases_left (motive := fun _ => R36) i

@[simp] theorem last_concat (u : Rings e) (v : Rings k) : last (concat u v) = v := by
  funext i
  exact Fin.addCases_right (motive := fun _ => R36) i

def zeroRings (n : Nat) : Rings n := fun _ _ => 0

def blind (pivot : Rings e → Rings e) (D : RingMatrix e k) (x : Rings (e+k)) : Rings e :=
  fun i t => pivot (first x) i t + mat36 D (last x) i t

def liftBlind (rightInv : Rings e → Rings e) (D : RingMatrix e k) (y : Rings e)
    (secret : Rings k) : Rings (e+k) :=
  concat (rightInv fun i t => y i t - mat36 D secret i t) secret

theorem lift_blind_spec {pivot inv : Rings e → Rings e} (sectionEq : ∀ y, pivot (inv y) = y)
    (D : RingMatrix e k) (y : Rings e) (secret : Rings k) :
    blind pivot D (liftBlind inv D y secret) = y ∧
    last (e := e) (liftBlind inv D y secret) = secret := by
  constructor
  · funext i t
    simp only [blind,liftBlind,first_concat,last_concat,sectionEq]
    grind only
  · exact last_concat _ _

def FullRowRank {m : Nat} (A : Rings m → Rings e) :=
  ∀ y, ∃ x, A x = y

def NoLeftKernel {m : Nat} (A : Rings m → Rings e) :=
  ∀ φ : Rings e → R36, (∀ x, φ (A x) = fun _ => 0) → ∀ y, φ y = fun _ => 0

def FreeKernel {m : Nat} (A : Rings m → Rings e) (d : Nat) :=
  ∃ f : Rings d → Rings m, Function.Injective f ∧ ∀ z, A (f z) = zeroRings e

def extendSecret (_h : d ≤ k) (z : Rings d) : Rings k :=
  fun i => if hi : i.val < d then z ⟨i.val,hi⟩ else fun _ => 0

theorem surjective_blinding_rank {pivot inv : Rings e → Rings e}
    (sectionEq : ∀ y, pivot (inv y) = y) (D : RingMatrix e k) (space : e+d ≤ e+k) :
    FullRowRank (blind pivot D) ∧ NoLeftKernel (blind pivot D) ∧
    FreeKernel (blind pivot D) d := by
  have full : FullRowRank (blind pivot D) := fun y =>
    ⟨_,(lift_blind_spec sectionEq D y (zeroRings k)).1⟩
  refine ⟨full,?_,?_⟩
  · intro φ h y
    obtain ⟨x,rfl⟩ := full y
    exact h x
  · have le : d ≤ k := by omega
    refine ⟨fun z => liftBlind inv D (zeroRings e) (extendSecret le z),?_,
      fun z => (lift_blind_spec sectionEq D _ _).1⟩
    intro x y eq
    have h := congrArg (last (e := e) (k := k)) eq
    simp only [liftBlind,last_concat] at h
    funext i
    have t := congrFun h (Fin.castLE le i)
    simpa only [extendSecret,Fin.val_castLE,i.isLt,↓reduceDIte,Fin.eta] using t

/-- Systematic [I₂₆ | D] with 36 rings. All ten free ring coordinates
are recoverable from the secret part of a preimage of any target. -/
theorem blinding_36_26 (D : RingMatrix 26 10) :
    26+10 ≤ 36 ∧ 26 < 36 ∧ FullRowRank (blind id D) ∧ NoLeftKernel (blind id D) ∧
    FreeKernel (blind id D) 10 :=
  ⟨by decide,by decide,surjective_blinding_rank (inv := id) (fun _ => rfl) D (Nat.le_refl _)⟩

theorem systematic_fibres (D : RingMatrix e k) (y : Rings e) (z : Rings k) :
    blind id D (liftBlind id D y z) = y ∧ last (e := e) (liftBlind id D y z) = z :=
  lift_blind_spec (pivot := id) (inv := id) (fun _ => rfl) D y z

/-- The systematic matrix has an exact parametrization of each fibre.
In particular the zero fibre has one element per tuple of k secret rings. -/
theorem systematic_inverse (D : RingMatrix e k) (x : Rings (e+k)) :
    liftBlind id D (blind id D x) (last x) = x := by
  funext i
  induction i using Fin.addCases with
  | left i =>
    change first (liftBlind id D (blind id D x) (last x)) i = first x i
    funext t
    simp only [liftBlind,first_concat,blind,id]
    grind only
  | right i =>
    exact congrFun (systematic_fibres D (blind id D x) (last x)).2 i

/-! ## General-`δ` (`0 < |δ| ≤ 2 B_c`) Lyubashevsky–Seiler Difference Invertibility
    & Multi-Hop Inductive Cascade Composition -/

/-- Every nonzero difference magnitude `1 ≤ d ≤ 254` (such as `INT8` differences `|c' - c| ≤ 254`)
    is coprime to `Q36 = 2^36 - 303`. -/
theorem q36_coprime_up_to_254 :
    ((List.range 255).drop 1).all (fun d => decide (Nat.gcd d Q36 = 1)) = true := by
  decide +kernel

theorem q36_gcd_eq_one_of_le_254 (δ : Int)
    (hPos : 0 < δ.natAbs) (hLe : δ.natAbs ≤ 254) :
    Int.gcd δ (Q36 : Int) = 1 := by
  have hAll := q36_coprime_up_to_254
  rw [List.all_eq_true] at hAll
  have hlt : δ.natAbs < (List.range 255).length := by simp; omega
  have hget : (List.range 255)[δ.natAbs]'hlt = δ.natAbs := List.getElem_range hlt
  have hMem : δ.natAbs ∈ (List.range 255).drop 1 := by
    have hlt2 : δ.natAbs - 1 < ((List.range 255).drop 1).length := by simp; omega
    have hget2 : ((List.range 255).drop 1)[δ.natAbs - 1]'hlt2 = δ.natAbs := by simp; omega
    exact hget2 ▸ List.getElem_mem hlt2
  have hDec := _root_.of_decide_eq_true (hAll δ.natAbs hMem)
  unfold Int.gcd
  simpa using hDec

private theorem embed_q36_zero : embed (Q36 : Int) = (0 : F) := by
  decide +kernel

private theorem embed_eq_of_emod_eq (a b : Int) (h : a % (Q36 : Int) = b % (Q36 : Int)) :
    embed a = embed b := by
  have ha := Int.emod_add_mul_ediv a (Q36 : Int)
  have hb := Int.emod_add_mul_ediv b (Q36 : Int)
  have ca := congrArg embed ha
  have cb := congrArg embed hb
  unfold embed at ca cb ⊢
  rw [Ring.intCast_add, Ring.intCast_mul] at ca cb
  have hz : (Int.cast (Q36 : Int) : F) = 0 := embed_q36_zero
  rw [hz, Semiring.zero_mul, Semiring.add_zero] at ca cb
  rw [← ca, ← cb, h]

/-- Explicit Bézout multiplicative inverse of `embed δ` in `F = Fin Q36` whenever
    `Int.gcd δ Q36 = 1`! -/
theorem embed_mul_modInv_q36 (δ : Int) (hCop : Int.gcd δ (Q36 : Int) = 1) :
    embed δ * embed (modInv δ Q36) = (1 : F) := by
  have hCopNat : Nat.gcd δ.natAbs Q36 = 1 := by
    unfold Int.gcd at hCop
    simpa using hCop
  obtain ⟨m1, hm1⟩ := modInv_mul_dvd_sub_one δ Q36 hCopNat
  have hEq : embed (δ * modInv δ Q36) = embed 1 := by
    apply embed_eq_of_emod_eq
    have h1 : δ * modInv δ Q36 = 1 + (Q36 : Int) * m1 := by omega
    rw [h1, Int.add_mul_emod_self_left]
  unfold embed at hEq ⊢
  rw [← Ring.intCast_mul]
  exact hEq

/-- Subtracting two mixed evaluations `mix n c1 v` and `mix n c0 v` whose challenge vectors
    differ only at coordinate `j < n` isolates `v j * embed (c1 j - c0 j)`. -/
theorem mix_diff_single_coord (n j : Nat) (hj : j < n) (c0 c1 : Vec) (v : Nat → F)
    (hSame : ∀ k, k < n → k ≠ j → c1 k = c0 k) :
    mix n c1 v - mix n c0 v = v j * embed (c1 j - c0 j) := by
  induction n with
  | zero => omega
  | succ m ih =>
    unfold mix at *
    rw [total, total]
    rcases Nat.lt_or_eq_of_le (Nat.le_of_lt_succ hj) with hlt | rfl
    · have hm_ne : m ≠ j := by omega
      have hcm : c1 m = c0 m := hSame m (Nat.lt_succ_self m) hm_ne
      have ih' := ih hlt (fun k hk hkj => hSame k (Nat.lt_succ_of_lt hk) hkj)
      rw [hcm]
      calc (total m (fun k => v k * embed (c1 k)) + v m * embed (c0 m)) -
           (total m (fun k => v k * embed (c0 k)) + v m * embed (c0 m))
          = total m (fun k => v k * embed (c1 k)) - total m (fun k => v k * embed (c0 k)) := by
            grind only
        _ = v j * embed (c1 j - c0 j) := ih'
    · have hall : ∀ k, k < j → c1 k = c0 k :=
        fun k hk => hSame k (Nat.lt_succ_of_lt hk) (by omega)
      have htot_eq : ∀ m0, m0 ≤ j →
          total m0 (fun k => v k * embed (c1 k)) =
          total m0 (fun k => v k * embed (c0 k)) := by
        intro m0 hm0
        induction m0 with
        | zero => rfl
        | succ m1 ihm1 =>
          rw [total, total, ihm1 (by omega), hall m1 (by omega)]
      rw [htot_eq j (Nat.le_refl _)]
      unfold embed
      rw [Ring.intCast_sub]
      grind only

/-- Non-vacuous general-`δ` hop extraction outcome (ZERO existential `∃ z, Collision` disjuncts:
    every Module-SIS collision is an explicit `ErrorVector` on `cBase` or `cFork j`!). -/
inductive HopGeneralOutcome (s : Hop) (W : Mat) (b : Nat) (r t : List F)
    (cBase : Vec) (cFork : Nat → Vec) : Prop where
  | msisBase (hCol : s.MSIS b W (r ++ t) cBase)
  | msisFork (j : Nat) (hj : j < s.cols) (hCol : s.MSIS b W (r ++ t) (cFork j))
  | verified
      (hEval : ∀ j, j < s.cols → s.post (r ++ t) j = evalAt s.height (W j) r)
      (hPasses : passes s.claim s.rounds (table s.height r.length W) s.q (r ++ t) = true)

theorem HopGeneralOutcome.elim_spec {s : Hop} {W : Mat} {b : Nat} {r t : List F}
    {cBase : Vec} {cFork : Nat → Vec}
    (out : HopGeneralOutcome s W b r t cBase cFork) :
    Collision s.A.key s.height (2 * Split.bound s.cols b) (s.ErrorVector W (r ++ t) cBase) ∨
    (∃ j, j < s.cols ∧
      Collision s.A.key s.height (2 * Split.bound s.cols b) (s.ErrorVector W (r ++ t) (cFork j))) ∨
    ((∀ j, j < s.cols → s.post (r ++ t) j = evalAt s.height (W j) r) ∧
      passes s.claim s.rounds (table s.height r.length W) s.q (r ++ t) = true) := by
  cases out with
  | msisBase hCol => exact .inl hCol
  | msisFork j hj hCol => exact .inr (.inl ⟨j, hj, hCol⟩)
  | verified hEval hPasses => exact .inr (.inr ⟨hEval, hPasses⟩)

/-- **Single-Column (`m_leaf = 1`) Lyubashevsky–Seiler General-`δ` Hop Soundness
    (`lyubashevsky_seiler_single_col_sound`)**:
    When `s.cols = 1`, ANY two accepting scalar challenges `c0, c1` with `Int.gcd (c1 0 - c0 0) Q36 = 1`
    (in particular ANY `0 < |c1 0 - c0 0| ≤ 254` by `q36_gcd_eq_one_of_le_254`) authenticate
    `s.post (r ++ t) 0 = evalAt s.height (W 0) r` and `passes = true`, or construct an explicit
    short `Q36` Module-SIS collision vector! -/
theorem lyubashevsky_seiler_single_col_sound
    (pre : s.Committed W b) (safe : 2 * Split.bound s.cols b < Q36)
    (hCol1 : s.cols = 1) {c0 c1 : Vec}
    (acc0 : s.Accept b r t c0) (acc1 : s.Accept b r t c1)
    (hCop : Int.gcd (c1 0 - c0 0) (Q36 : Int) = 1) :
    HopGeneralOutcome s W b r t c0 (fun _ => c1) := by
  -- Forward directly via `cBase = c0, cFork = fun _ => c1`:
  rcases commit_before_sumcheck_step_sound pre safe acc0 with eq0 | bad0
  · rcases commit_before_sumcheck_step_sound pre safe acc1 with eq1 | bad1
    · have h0 : s.post (r ++ t) 0 = evalAt s.height (W 0) r := by
        have hdiff_l := mix_diff_single_coord s.cols 0 (by omega) c0 c1 (s.post (r ++ t))
          (fun k hk hne => False.elim (hne (by omega)))
        have hdiff_r := mix_diff_single_coord s.cols 0 (by omega) c0 c1
          (fun k => evalAt s.height (W k) r)
          (fun k hk hne => False.elim (hne (by omega)))
        have hsub : mix s.cols c1 (s.post (r ++ t)) - mix s.cols c0 (s.post (r ++ t)) =
            mix s.cols c1 (fun k => evalAt s.height (W k) r) -
            mix s.cols c0 (fun k => evalAt s.height (W k) r) := by
          rw [eq0, eq1]
        rw [hdiff_l, hdiff_r] at hsub
        have hInv := embed_mul_modInv_q36 (c1 0 - c0 0) hCop
        calc s.post (r ++ t) 0
            = s.post (r ++ t) 0 * 1 := by grind only
          _ = s.post (r ++ t) 0 * (embed (c1 0 - c0 0) * embed (modInv (c1 0 - c0 0) Q36)) := by
              rw [hInv]
          _ = (s.post (r ++ t) 0 * embed (c1 0 - c0 0)) * embed (modInv (c1 0 - c0 0) Q36) := by
              grind only
          _ = (evalAt s.height (W 0) r * embed (c1 0 - c0 0)) * embed (modInv (c1 0 - c0 0) Q36) := by
              rw [hsub]
          _ = evalAt s.height (W 0) r * (embed (c1 0 - c0 0) * embed (modInv (c1 0 - c0 0) Q36)) := by
              grind only
          _ = evalAt s.height (W 0) r := by rw [hInv]; grind only
      apply HopGeneralOutcome.verified
      · intro j hj
        have hjeq : j = 0 := by omega
        subst hjeq
        exact h0
      · obtain ⟨sz, _, ok, _⟩ := acc0.1
        unfold passes
        have hEqPost : mle (s.post (r ++ t)) t = mle (fun j => evalAt s.height (W j) r) t := by
          apply mle_ext
          intro j hj
          have hjeq : j = 0 := by omega
          subst hjeq
          exact h0
        rw [mle_table, ← hEqPost]
        exact ok
    · exact HopGeneralOutcome.msisFork 0 (by omega) bad1
  · exact HopGeneralOutcome.msisBase bad0

/-- **General Multi-Column `0 < |δ| ≤ 2 B_c` Hop Sumcheck Reduction
    (`general_delta_sumcheck_reduction`)**:
    Generalizes `sumcheck_reduction` from `unitWeight j` (`δ = 1`) to arbitrary challenge forks
    `(cBase, cFork j)` differing at coordinate `j < s.cols` by ANY `δ_j = cFork j j - cBase j`
    coprime to `Q36` (including all `0 < |δ_j| ≤ 254`!). -/
theorem general_delta_sumcheck_reduction
    (pre : s.Committed W b) (safe : 2 * Split.bound s.cols b < Q36)
    (cBase : Vec) (cFork : Nat → Vec)
    (accBase : s.Accept b r t cBase)
    (hForks : ∀ j, j < s.cols →
      s.Accept b r t (cFork j) ∧
      (∀ k, k < s.cols → k ≠ j → cFork j k = cBase k) ∧
      Int.gcd (cFork j j - cBase j) (Q36 : Int) = 1) :
    HopGeneralOutcome s W b r t cBase cFork := by
  rcases commit_before_sumcheck_step_sound pre safe accBase with eqBase | badBase
  · by_cases hAnyForkBad : ∃ j, j < s.cols ∧ s.MSIS b W (r ++ t) (cFork j)
    · obtain ⟨j, hj, hCol⟩ := hAnyForkBad
      exact HopGeneralOutcome.msisFork j hj hCol
    · have hSame : ∀ j, j < s.cols → s.post (r ++ t) j = evalAt s.height (W j) r := by
        intro j hj
        obtain ⟨accJ, hOff, hCop⟩ := hForks j hj
        have eqJ := (commit_before_sumcheck_step_sound pre safe accJ).resolve_right
          (fun e => hAnyForkBad ⟨j, hj, e⟩)
        have hdiff_l := mix_diff_single_coord s.cols j hj cBase (cFork j) (s.post (r ++ t)) hOff
        have hdiff_r := mix_diff_single_coord s.cols j hj cBase (cFork j)
          (fun k => evalAt s.height (W k) r) hOff
        have hsub : mix s.cols (cFork j) (s.post (r ++ t)) - mix s.cols cBase (s.post (r ++ t)) =
            mix s.cols (cFork j) (fun k => evalAt s.height (W k) r) -
            mix s.cols cBase (fun k => evalAt s.height (W k) r) := by
          rw [eqBase, eqJ]
        rw [hdiff_l, hdiff_r] at hsub
        have hInv := embed_mul_modInv_q36 (cFork j j - cBase j) hCop
        calc s.post (r ++ t) j
            = s.post (r ++ t) j * 1 := by grind only
          _ = s.post (r ++ t) j * (embed (cFork j j - cBase j) *
                embed (modInv (cFork j j - cBase j) Q36)) := by rw [hInv]
          _ = (s.post (r ++ t) j * embed (cFork j j - cBase j)) *
                embed (modInv (cFork j j - cBase j) Q36) := by grind only
          _ = (evalAt s.height (W j) r * embed (cFork j j - cBase j)) *
                embed (modInv (cFork j j - cBase j) Q36) := by rw [hsub]
          _ = evalAt s.height (W j) r * (embed (cFork j j - cBase j) *
                embed (modInv (cFork j j - cBase j) Q36)) := by grind only
          _ = evalAt s.height (W j) r := by rw [hInv]; grind only
      obtain ⟨sz, _, ok, _⟩ := accBase.1
      apply HopGeneralOutcome.verified hSame
      unfold passes
      rw [mle_table, ← mle_ext t (s.post (r ++ t)) _ (fun j hj => hSame j (by rwa [sz]))]
      exact ok
  · exact HopGeneralOutcome.msisBase badBase

/-- Pure data tuple for one hop in an `H`-hop Outer Cascade (zero `Prop` fields inside the record). -/
structure CascadeHopData where
  hop   : Hop
  W     : Mat
  b     : Nat
  r     : List F
  t     : List F
  cBase : Vec
  cFork : Nat → Vec

theorem CascadeHopData.fields_spec (nd : CascadeHopData) :
    CascadeHopData.mk nd.hop nd.W nd.b nd.r nd.t nd.cBase nd.cFork = nd := by
  cases nd; rfl

namespace CascadeHopData

def response (nd : CascadeHopData) := nd.hop.response (nd.r ++ nd.t) nd.cBase
def folded (nd : CascadeHopData) := Split.fold nd.hop.cols nd.W (weights nd.cBase) 0
def Tie (nd : CascadeHopData) :=
  evalAt nd.hop.height nd.response nd.r = mix nd.hop.cols nd.cBase (nd.hop.post (nd.r ++ nd.t))

/-- The forks open their own responses directly. The base evaluation may be
delegated to the next table. None of these tests reads the extracted W. -/
def PublicChecks (nd : CascadeHopData) (B_c : Nat) : Prop :=
  2 * B_c ≤ 254 ∧
  2 * Split.bound nd.hop.cols nd.b < Q36 ∧
  nd.hop.Check nd.b nd.r nd.t nd.cBase ∧
  ∀ j, j < nd.hop.cols →
    nd.hop.Accept nd.b nd.r nd.t (nd.cFork j) ∧
    (∀ k, k < nd.hop.cols → k ≠ j → nd.cFork j k = nd.cBase k) ∧
    0 < (nd.cFork j j - nd.cBase j).natAbs ∧
    (nd.cFork j j - nd.cBase j).natAbs ≤ 2 * B_c

def Authenticated (nd : CascadeHopData) :=
  (∀ i, i < nd.hop.height → nd.response i = nd.folded i) ∧
  (∀ j, j < nd.hop.cols → nd.hop.post (nd.r ++ nd.t) j = evalAt nd.hop.height (nd.W j) nd.r) ∧
  passes nd.hop.claim nd.hop.rounds (table nd.hop.height nd.r.length nd.W)
    nd.hop.q (nd.r ++ nd.t) = true

def CollisionAtHop (nd : CascadeHopData) :=
  nd.hop.MSIS nd.b nd.W (nd.r ++ nd.t) nd.cBase ∨
  ∃ j, j < nd.hop.cols ∧ nd.hop.MSIS nd.b nd.W (nd.r ++ nd.t) (nd.cFork j)

theorem authenticate {nd : CascadeHopData} {B_c : Nat} (checks : nd.PublicChecks B_c)
    (pre : nd.hop.Committed nd.W nd.b) (tie : nd.Tie) :
    nd.Authenticated ∨ nd.CollisionAtHop := by
  obtain ⟨cap,safe,base,forks⟩ := checks
  rcases response_eq_fold_or_msis pre safe base with heq | col
  · have units := fun j hj =>
      let f := forks j hj
      And.intro f.1 (And.intro f.2.1
        (q36_gcd_eq_one_of_le_254 _ f.2.2.1 (Nat.le_trans f.2.2.2 cap)))
    cases general_delta_sumcheck_reduction pre safe nd.cBase nd.cFork ⟨base,tie⟩ units with
    | msisBase h => exact .inr (.inl h)
    | msisFork j hj h => exact .inr (.inr ⟨j,hj,h⟩)
    | verified ev pass => exact .inl ⟨heq,ev,pass⟩
  · exact .inr (.inl col)

theorem true_mix {nd : CascadeHopData} (auth : nd.Authenticated) (tie : nd.Tie) :
    mix nd.hop.cols nd.cBase (nd.hop.post (nd.r ++ nd.t)) =
      evalAt nd.hop.height nd.folded nd.r := by
  rw [← tie]
  have eq : padded nd.hop.height nd.response = padded nd.hop.height nd.folded := by
    funext i
    unfold padded
    split
    · next hi => exact congrArg embed (auth.1 i hi)
    · rfl
  exact congrArg (fun f => mle f nd.r) eq

end CascadeHopData

def ValidCascadeHop (B_c : Nat) (nd : CascadeHopData) :=
  nd.PublicChecks B_c ∧ nd.hop.Committed nd.W nd.b ∧ nd.Tie

/-- Inter-hop claim chaining: hop `h + 1`'s sumcheck claim authenticates the `cBase`-folded
    evaluation of hop `h` at `nd_h.r`. -/
def ValidCascadeChain : List CascadeHopData → Prop
  | [] => True
  | [_] => True
  | nd :: nxt :: rest =>
    nxt.hop.claim = evalAt nd.hop.height (Split.fold nd.hop.cols nd.W (weights nd.cBase) 0) nd.r ∧
    ValidCascadeChain (nxt :: rest)

/-- Verified inter-hop transcript link: hop `h + 1`'s sumcheck claim equals the `cBase`-mixed
    `post` claims of hop `h`! -/
def VerifiedCascadeTranscriptChain : List CascadeHopData → Prop
  | [] => True
  | [_] => True
  | nd :: nxt :: rest =>
    nxt.hop.claim = mix nd.hop.cols nd.cBase (nd.hop.post (nd.r ++ nd.t)) ∧
    VerifiedCascadeTranscriptChain (nxt :: rest)

/-- With direct response checks, the public mixed claims imply the semantic
chain of committed folds or an explicit base/fork collision. Truth of the
incoming claims and delegated digit checks are treated below. -/
theorem cascade_multi_hop_composed_soundness (B_c : Nat) (hops : List CascadeHopData)
    (hValid : ∀ nd ∈ hops, ValidCascadeHop B_c nd)
    (hChain : VerifiedCascadeTranscriptChain hops) :
    ((∀ nd ∈ hops, nd.Authenticated) ∧ ValidCascadeChain hops) ∨
      (∃ nd ∈ hops, nd.CollisionAtHop) := by
  by_cases bad : ∃ nd ∈ hops, nd.CollisionAtHop
  · exact .inr bad
  have auth : ∀ nd ∈ hops, nd.Authenticated := by
    intro nd hn
    obtain ⟨checks,pre,tie⟩ := hValid nd hn
    exact (CascadeHopData.authenticate checks pre tie).resolve_right (fun h => bad ⟨nd,hn,h⟩)
  refine .inl ⟨auth,?_⟩
  clear bad
  induction hops with
  | nil => trivial
  | cons nd rest ih =>
    cases rest with
    | nil => trivial
    | cons nxt tail =>
      obtain ⟨link,links⟩ := hChain
      exact ⟨link.trans (CascadeHopData.true_mix (auth nd (.head _)) (hValid nd (.head _)).2.2),
        ih (fun x hx => hValid x (.tail _ hx)) links (fun x hx => auth x (.tail _ hx))⟩


/-! ## Delegated base evaluations and balanced digit commitments -/

/-- The bad round is located on the actual verifier path. Its polynomial
is fixed by the strategy prefix and the restricted committed tables. -/
def BadRound (P : Strategy F) (f g : Nat → F) : List F → Prop
  | [] => False
  | x :: xs =>
    let diff := fun u => (P []).eval u - roundTrue xs.length f g u
    (Degree 2 diff ∧ (∃ u, diff u ≠ 0) ∧ diff x = 0) ∨
    BadRound (afterRound P x) (restrictBit x f) (restrictBit x g) xs

theorem claim_or_bad_round {c : F} {P : Strategy F} {f g : Nat → F} {rs : List F}
    (ok : passes c P f g rs = true) :
    c = inner rs.length f g ∨ BadRound P f g rs := by
  induction rs generalizing c P f g with
  | nil =>
    left
    have e : c = f 0 * g 0 := of_decide_eq_true ok
    simp [inner, total, e]
  | cons x xs ih =>
    simp only [passes, verifyQuadSumcheck, Bool.and_eq_true, decide_eq_true_eq, mle] at ok
    rcases ih (c := (P []).eval x) (P := afterRound P x)
        (f := restrictBit x f) (g := restrictBit x g) ok.2 with hit | later
    · by_cases good : c = inner (xs.length + 1) f g
      · exact .inl good
      refine .inr (.inl ⟨degree_sub (P []).degree (degree_round _ _ _),?_,?_⟩)
      · apply Classical.byContradiction
        intro none
        have eq (u : F) : (P []).eval u - roundTrue xs.length f g u = 0 :=
          Classical.byContradiction (fun h => none ⟨u,h⟩)
        apply good
        rw [← ok.1, ← round_sum]
        have := eq 0
        have := eq 1
        grind only
      · change (P []).eval x - inner xs.length (restrictBit x f) (restrictBit x g) = 0
        rw [hit]
        grind only
    · exact .inr (.inr later)

private def evalWeightAcc : List F → Nat → F → F
  | [], _, acc => acc
  | x :: xs, i, acc => evalWeightAcc xs (i/2) ((if i%2 = 0 then 1-x else x) * acc)

/-- Equality weights for a multilinear evaluation, low bit first. -/
def evalWeight (xs : List F) (i : Nat) := evalWeightAcc xs i 1

private theorem evalWeight_cons (x : F) (xs : List F) (i : Nat) :
    evalWeight (x :: xs) i = evalWeight xs (i/2) * (if i%2 = 0 then 1-x else x) := by
  have mul (ys : List F) (k : Nat) (a b : F) :
      evalWeightAcc ys k (a*b) = evalWeightAcc ys k a * b := by
    induction ys generalizing k a with
    | nil => rfl
    | cons y ys ih => rw [evalWeightAcc,evalWeightAcc,← Semiring.mul_assoc,ih]
  unfold evalWeight
  rw [evalWeightAcc,← mul,Semiring.one_mul,Semiring.mul_one]

theorem inner_evalWeight (f : Nat → F) (xs : List F) :
    inner xs.length f (evalWeight xs) = mle f xs := by
  induction xs generalizing f with
  | nil => simp only [inner,mle,List.length_nil,Nat.pow_zero,total,evalWeight,evalWeightAcc]; grind only
  | cons x xs ih =>
    rw [mle, ← ih, inner, inner, List.length_cons, Nat.pow_succ, Nat.mul_comm _ 2]
    generalize 2^xs.length = n
    induction n with
    | zero => rfl
    | succ n hn =>
      simp only [Nat.mul_succ,total]
      rw [hn,evalWeight_cons,evalWeight_cons]
      simp only [show 2*n/2=n by omega,show (2*n+1)/2=n by omega,show 2*n%2=0 by omega,
        show (2*n+1)%2=1 by omega,Nat.one_ne_zero,↓reduceIte,restrictBit]
      grind only

/-- Six balanced planes, followed by two zero planes to fill a binary index.
The next table may split each plane across multiple shorter columns. -/
def plane (h : Nat) (z : Vec) (j i : Nat) : Int :=
  if i < h then (digits 6 (z i)).getD j 0 else 0

def digitTable (h m stride : Nat) (z : Vec) : Mat :=
  fun a i => plane h z ((stride*a+i) / 2^m) ((stride*a+i) % 2^m)

def radixQuery (r : List F) (k : Nat) : F :=
  embed (85 ^ (k / 2^r.length)) * evalWeight r (k % 2^r.length)

private theorem plane_small (h : Nat) (z : Vec) (j i : Nat) : (plane h z j i).natAbs ≤ 42 := by
  unfold plane
  split
  · rw [List.getD_eq_getElem?_getD]
    by_cases hj : j < (digits 6 (z i)).length
    · rw [List.getElem?_eq_getElem hj, Option.getD_some]
      have := (digits_spec 6 (z i)).2.1 _ (List.getElem_mem hj)
      omega
    · rw [List.getElem?_eq_none (Nat.le_of_not_lt hj)]
      decide
  · decide

private theorem total_congr (n : Nat) (f g : Nat → F)
    (h : ∀ i, i < n → f i = g i) : total n f = total n g := by
  induction n with
  | zero => rfl
  | succ n ih => rw [total, total, ih (fun i hi => h i (by omega)), h n (by omega)]

private theorem total_blocks (rows cols : Nat) (f : Nat → F) :
    total (rows * cols) f = total rows (fun i => total cols (fun j => f (rows*j+i))) := by
  have add (n l : Nat) : total (n+l) f = total n f + total l (fun i => f (n+i)) := by
    induction l with
    | zero => simp [total, Semiring.add_zero]
    | succ l ih => rw [Nat.add_succ,total,ih,total,Semiring.add_assoc]
  induction cols with
  | zero =>
    simp only [Nat.mul_zero,total]
    induction rows with
    | zero => rfl
    | succ n ih => rw [total,Semiring.add_zero]; exact ih
  | succ j ih =>
    rw [Nat.mul_succ, add, ih]
    suffices aux : ∀ l, total l (fun i => total j (fun k => f (rows*k+i))) +
        total l (fun i => f (rows*j+i)) = total l (fun i => total (j+1) (fun k => f (rows*k+i))) from aux rows
    intro l
    induction l with
    | zero => simp [total,Semiring.add_zero]
    | succ l ih =>
      simp only [total] at ih ⊢
      grind only

private theorem plane_value (x : Int) (small : 2*x.natAbs ≤ Q36) :
    sumR 8 (fun j => (digits 6 x).getD j 0 * 85^j) = x := by
  have v := (centered_six_planes x small).2
  simp only [digits,value] at v
  simp [sumR, digits, List.getD_eq_getElem?_getD]
  omega

private theorem recompose_row (h : Nat) (z : Vec) (i : Nat) (w : F)
    (small : ∀ k, k < h → 2*(z k).natAbs ≤ Q36) :
    total 8 (fun j => embed (plane h z j i) * (embed (85^j) * w)) = padded h z i * w := by
  have cast (l : Nat) :
      total l (fun j => embed (plane h z j i) * (embed (85^j) * w)) =
        embed (sumR l (fun j => plane h z j i * 85^j)) * w := by
    induction l with
    | zero => simp [total, sumR, embed, Ring.intCast_zero, Semiring.zero_mul]
    | succ l ih =>
      rw [total, ih, sumR]
      unfold embed
      rw [Ring.intCast_add, Ring.intCast_mul]
      grind only
  rw [cast]
  by_cases hi : i < h
  · simp only [plane, padded, hi, ↓reduceIte, plane_value (z i) (small i hi)]
  · simp [plane, padded, hi, sumR, embed, Ring.intCast_zero]


/-- The next sumcheck's public query computes the radix recomposition at
the previous point. A shortened column uses a full binary stride. With no
split the previous height can instead be padded up to that stride. -/
theorem digit_evaluation (h h' m n : Nat) (rs : List F) (z : Vec) (W : Mat)
    (small : ∀ i, i < h → 2*(z i).natAbs ≤ Q36)
    (shorter : m ≤ rs.length) (size : m+n = rs.length+3)
    (layout : h' = 2^m ∨ h ≤ h')
    (planes : ∀ a, a < 2^n → ∀ i, i < h' → W a i = digitTable h rs.length (2^m) z a i) :
    inner (m+n) (table h' m W) (radixQuery rs) = evalAt h z rs := by
  have pos : 0 < 2^m := Nat.pow_pos (by decide)
  have entry (k : Nat) (hk : k < 2^(m+n)) :
      table h' m W k = embed (plane h z (k / 2^rs.length) (k % 2^rs.length)) := by
    unfold table padded
    split
    · next hi =>
      have ha : k / 2^m < 2^n := Nat.div_lt_of_lt_mul (by rwa [← Nat.pow_add])
      rw [planes _ ha _ hi, digitTable, Nat.div_add_mod]
    · next hi =>
      have off : ¬ k % 2^rs.length < h := by
        intro live
        apply hi
        rcases layout with eq | le
        · rw [eq]; exact Nat.mod_lt k pos
        · rw [← Nat.mod_mod_of_dvd k (Nat.pow_dvd_pow 2 shorter)]
          exact Nat.lt_of_le_of_lt (Nat.mod_le _ _) (Nat.lt_of_lt_of_le live le)
      simp [plane,off,embed,Ring.intCast_zero]
  rw [evalAt, ← inner_evalWeight, inner, inner]
  refine Eq.trans (b := total (2^(m+n)) (fun k => embed (plane h z (k / 2^rs.length) (k % 2^rs.length)) *
    radixQuery rs k)) ?_ ?_
  · exact total_congr _ _ _ (fun k hk => congrArg (· * radixQuery rs k) (entry k hk))
  rw [size, Nat.pow_add, total_blocks]
  apply total_congr
  intro i hi
  have big : 0 < 2^rs.length := Nat.pow_pos (by decide)
  simp only [radixQuery, Nat.mul_add_div big, Nat.div_eq_of_lt hi, Nat.add_zero,
    Nat.mul_add_mod, Nat.mod_eq_of_lt hi]
  exact recompose_row h z i _ small

/-- The pair of roots for a hop and the auxiliary public payload used by
the second root. The verifier uses the same keys and roots for both checks. -/
structure RootTranscript where
  keys : Split.Roots
  u : Vec
  v : Vec
  aux : Vec

namespace CascadeHopData

def digitColumns (nd nxt : CascadeHopData) :=
  digitTable nd.hop.height nd.r.length (2^nxt.r.length) nd.response

def RootCheck (nd : CascadeHopData) (rt : RootTranscript) :=
  131070 < rt.keys.B₁.q ∧ 131070 < rt.keys.B₂.q ∧
  Split.checkRoots rt.keys nd.hop.layer rt.u rt.v nd.hop.T rt.aux = true

/-- The response and the next public commitment must open the same roots.
The next sumcheck uses the radix query instead of directly evaluating the
previous response. All dimensions and both padding planes are public. -/
structure DigitCheck (nd nxt : CascadeHopData) (rt : RootTranscript) : Prop where
  width : nxt.b = 42
  shorter : nxt.r.length ≤ nd.r.length
  size : nxt.r.length + nxt.t.length = nd.r.length + 3
  layout : nxt.hop.height = 2^nxt.r.length ∨ nd.hop.height ≤ nxt.hop.height
  query : ∀ k, k < 2^(nxt.r ++ nxt.t).length → nxt.hop.q k = radixQuery nd.r k
  recommit : Split.checkRoots rt.keys nxt.hop.layer rt.u rt.v
    (nxt.hop.layer.observe (nd.digitColumns nxt)) rt.aux = true

/-- Finite inter-hop check on the public data. Query coefficients outside
the next binary domain cannot affect either sumcheck or recomposition. -/
def checkDigits (nd nxt : CascadeHopData) (rt : RootTranscript) : Bool :=
  decide (nxt.b = 42 ∧ nxt.r.length ≤ nd.r.length ∧
    nxt.r.length + nxt.t.length = nd.r.length + 3 ∧
    (nxt.hop.height = 2^nxt.r.length ∨ nd.hop.height ≤ nxt.hop.height)) &&
  allBelow (2^(nxt.r ++ nxt.t).length) (fun k => decide (nxt.hop.q k = radixQuery nd.r k)) &&
  Split.checkRoots rt.keys nxt.hop.layer rt.u rt.v
    (nxt.hop.layer.observe (nd.digitColumns nxt)) rt.aux

theorem checkDigits_iff (nd nxt : CascadeHopData) (rt : RootTranscript) :
    nd.checkDigits nxt rt = true ↔ nd.DigitCheck nxt rt := by
  simp only [checkDigits, Bool.and_eq_true, decide_eq_true_eq, allBelow_iff]
  constructor
  · rintro ⟨⟨⟨w,s,n,l⟩,q⟩,c⟩
    exact ⟨w,s,n,l,q,c⟩
  · intro h
    exact ⟨⟨⟨h.width,h.shorter,h.size,h.layout⟩,h.query⟩,h.recommit⟩

def DigitCollision (nd nxt : CascadeHopData) (rt : RootTranscript) :=
  Split.RootCollision rt.keys nxt.hop.layer nxt.hop.T
    (nxt.hop.layer.observe (nd.digitColumns nxt)) rt.aux rt.aux ∨
  ∃ a, a < nxt.hop.cols ∧ Collision nxt.hop.A.key nxt.hop.height (2*42)
    (fun i => nxt.W a i - nd.digitColumns nxt a i)

def DigitOpening (nd nxt : CascadeHopData) :=
  ∀ a, a < nxt.hop.cols → ∀ i, i < nxt.hop.height →
    nxt.W a i = nd.digitColumns nxt a i

theorem bind_digits {nd nxt : CascadeHopData} {rt : RootTranscript}
    (roots : nxt.RootCheck rt) (link : nd.DigitCheck nxt rt)
    (pre : nxt.hop.Committed nxt.W nxt.b) :
    nd.DigitOpening nxt ∨ nd.DigitCollision nxt rt := by
  have extracted : Split.Extracted nxt.hop.layer nxt.hop.T nxt.W := by
    intro a _ r _
    rw [pre.2]
    unfold Split.Layer.observe Split.Layer.reduce
    split
    · exact (Int.emod_emod ..).symm
    · rfl
  have short : Split.Short nxt.hop.height nxt.hop.cols 42 nxt.W := link.width ▸ pre.1
  exact Split.extracted_or_msis roots.1 roots.2.1 (show 2*42 < Q36 by decide)
    roots.2.2 link.recommit extracted short (fun _ _ _ _ => plane_small ..)

def Incoming (nd : CascadeHopData) :=
  nd.hop.claim = inner (nd.r ++ nd.t).length (table nd.hop.height nd.r.length nd.W) nd.hop.q

def BadChallenge (nd : CascadeHopData) :=
  BadRound nd.hop.rounds (table nd.hop.height nd.r.length nd.W) nd.hop.q (nd.r ++ nd.t)

theorem delegated_tie {nd nxt : CascadeHopData} {rt : RootTranscript} {B_c : Nat}
    (first : nd.PublicChecks B_c) (second : nxt.PublicChecks B_c)
    (eq : nxt.hop.claim = mix nd.hop.cols nd.cBase (nd.hop.post (nd.r ++ nd.t)))
    (link : nd.DigitCheck nxt rt) (digitsOK : nd.DigitOpening nxt) (truth : nxt.Incoming) :
    nd.Tie := by
  obtain ⟨_,safe,⟨_,_,_,_,short,_⟩,_⟩ := first
  have small (i : Nat) (hi : i < nd.hop.height) : 2*(nd.response i).natAbs ≤ Q36 :=
    Nat.le_trans (Nat.mul_le_mul_left 2 (short 0 Nat.zero_lt_one i hi)) (Nat.le_of_lt safe)
  unfold Tie
  have query : inner (nxt.r ++ nxt.t).length (table nxt.hop.height nxt.r.length nxt.W) nxt.hop.q =
      inner (nxt.r ++ nxt.t).length (table nxt.hop.height nxt.r.length nxt.W) (radixQuery nd.r) :=
    total_congr _ _ _ (fun k hk => congrArg (table nxt.hop.height nxt.r.length nxt.W k * ·)
      (link.query k hk))
  rw [← eq, truth, query, List.length_append]
  exact (digit_evaluation _ _ _ _ _ _ _ small link.shorter link.size link.layout
    (fun a ha => digitsOK a (by rw [second.2.2.1.1]; exact ha))).symm

end CascadeHopData


abbrev CascadeRoots := Hop → RootTranscript

/-- Only the last base response has a direct evaluation test. -/
def DelegatedChecks (roots : CascadeRoots) : List CascadeHopData → Prop
  | [] => True
  | [nd] => nd.Tie
  | nd :: nxt :: rest =>
    nd.checkDigits nxt (roots nxt.hop) = true ∧ DelegatedChecks roots (nxt :: rest)

/-- Public transcript acceptance, independent of every extracted opening. -/
def CascadeVerifierAccepts (B_c : Nat) (roots : CascadeRoots) (hops : List CascadeHopData) :=
  (∀ nd ∈ hops, nd.PublicChecks B_c ∧ nd.RootCheck (roots nd.hop)) ∧
  VerifiedCascadeTranscriptChain hops ∧ DelegatedChecks roots hops

/-- The next committed columns are exactly the balanced planes of the
actual fold, including the zero columns after plane five. -/
def ValidDigitChain : List CascadeHopData → Prop
  | [] => True
  | [_] => True
  | nd :: nxt :: rest =>
    (∀ a, a < nxt.hop.cols → ∀ i, i < nxt.hop.height →
      nxt.W a i = digitTable nd.hop.height nd.r.length (2^nxt.r.length) nd.folded a i) ∧
    ValidDigitChain (nxt :: rest)

/-- A bad opening identifies the hop and its base or fork. A failed
recommitment identifies the adjacent pair and the precise differing
root payload or column. A bad sumcheck identifies a nonzero polynomial
vanishing at a challenge on this transcript. -/
def CascadeFailure (roots : CascadeRoots) (hops : List CascadeHopData) :=
  (∃ nd ∈ hops, nd.CollisionAtHop ∨ nd.BadChallenge) ∨
  ∃ before nd nxt after, hops = before ++ nd :: nxt :: after ∧
    nd.DigitCollision nxt (roots nxt.hop)

private theorem CascadeFailure.cons {roots : CascadeRoots} {rest : List CascadeHopData}
    (h : CascadeFailure roots rest) (nd : CascadeHopData) : CascadeFailure roots (nd :: rest) := by
  rcases h with ⟨x,hx,bad⟩ | ⟨l,x,y,r,eq,bad⟩
  · exact .inl ⟨x,.tail _ hx,bad⟩
  · exact .inr ⟨nd::l,x,y,r,congrArg (nd :: ·) eq,bad⟩

/-- Work from the terminal response back to the initial claim. At each
step the authenticated incoming claim of the successor discharges the
missing base evaluation of its predecessor. -/
theorem cascade_verifier_soundness (B_c : Nat) (roots : CascadeRoots) (hops : List CascadeHopData)
    (accepted : CascadeVerifierAccepts B_c roots hops)
    (openings : ∀ nd ∈ hops, nd.hop.Committed nd.W nd.b) :
    ((∀ nd ∈ hops, nd.Authenticated ∧ nd.Incoming) ∧
      ValidCascadeChain hops ∧ ValidDigitChain hops) ∨ CascadeFailure roots hops := by
  by_cases bad : CascadeFailure roots hops
  · exact .inr bad
  left
  induction hops with
  | nil => exact ⟨fun _ h => (by cases h), trivial, trivial⟩
  | cons nd rest ih =>
    obtain ⟨checks,links,delegated⟩ := accepted
    have current (tie : nd.Tie) : nd.Authenticated ∧ nd.Incoming := by
      have auth := (CascadeHopData.authenticate (checks nd (.head _)).1
        (openings nd (.head _)) tie).resolve_right
        (fun col => bad (.inl ⟨nd,.head _,.inl col⟩))
      exact ⟨auth, (claim_or_bad_round auth.2.2).resolve_right
        (fun hit => bad (.inl ⟨nd,.head _,.inr hit⟩))⟩
    cases rest with
    | nil =>
      refine ⟨?_,trivial,trivial⟩
      intro x hx
      have : x = nd := List.mem_singleton.mp hx
      subst x
      exact current delegated
    | cons nxt tail =>
      obtain ⟨eq,links'⟩ := links
      obtain ⟨digitTest,delegated'⟩ := delegated
      have link := (nd.checkDigits_iff nxt _).mp digitTest
      obtain ⟨verified,semantic,planes⟩ := ih
        ⟨fun x hx => checks x (.tail _ hx),links',delegated'⟩
        (fun x hx => openings x (.tail _ hx)) (fun h => bad (h.cons nd))
      have nextChecks := checks nxt (.tail _ (.head _))
      have digitsOK := (CascadeHopData.bind_digits nextChecks.2 link
        (openings nxt (.tail _ (.head _)))).resolve_right
        (fun col => bad (.inr ⟨[],nd,nxt,tail,rfl,col⟩))
      have tie := CascadeHopData.delegated_tie (checks nd (.head _)).1 nextChecks.1
        eq link digitsOK (verified nxt (.head _)).2
      have now := current tie
      refine ⟨?_, ⟨eq.trans (CascadeHopData.true_mix now.1 tie),semantic⟩, ⟨?_,planes⟩⟩
      · intro x hx
        rcases List.mem_cons.mp hx with rfl | later
        · exact now
        · exact verified x later
      · intro a ha i hi
        rw [digitsOK a ha i hi]
        unfold CascadeHopData.digitColumns digitTable plane
        split
        · next live => rw [now.1.1 _ live]
        · rfl

/-- Forward extraction for a nonempty cascade starting with a public MLE
query. The initial point can differ from the sumcheck coins. No semantic
claim equality or digit equality is supplied by the extractor. -/
theorem cascade_verifier_extracts_valid_chain_or_msis_collision
    (B_c : Nat) (roots : CascadeRoots) (first : CascadeHopData) (rest : List CascadeHopData)
    (point : List F) (dim : point.length = (first.r ++ first.t).length)
    (query : first.hop.q = evalWeight point)
    (accepted : CascadeVerifierAccepts B_c roots (first :: rest))
    (openings : ∀ nd ∈ first :: rest, nd.hop.Committed nd.W nd.b) :
    (first.hop.claim = mle (table first.hop.height first.r.length first.W) point ∧
      (∀ nd ∈ first :: rest, nd.Authenticated ∧ nd.Incoming) ∧
      ValidCascadeChain (first :: rest) ∧ ValidDigitChain (first :: rest)) ∨
    CascadeFailure roots (first :: rest) := by
  rcases cascade_verifier_soundness B_c roots _ accepted openings with good | failed
  · refine .inl ⟨?_,good⟩
    rw [(good.1 first (.head _)).2, query, ← dim, inner_evalWeight]
  · exact .inr failed

namespace Example.TwoHop

def key : ModuleKey := ⟨1,1,fun _ _ j => if j = 0 then 1 else 0⟩
def fork (j : Nat) : Vec := fun i => unitWeight 0 i + if i = j then 1 else 0
def roots : CascadeRoots := fun s =>
  let keys : Split.Roots := ⟨key.key,key.key,0⟩
  ⟨keys, Split.preJ keys s.layer s.T, Split.postJ keys s.layer s.T (fun _ => 0), fun _ => 0⟩
def build (W : Mat) (b : Nat) (t : List F) (q : Nat → F) (P : Strategy F) : CascadeHopData :=
  let n := 2^t.length
  let s : Hop := ⟨key,n,86,q,(key.layer n).observe W,P,
    fun _ j => evalAt 64 (W j) Example.point, fun _ c => Split.fold n W (weights c) 0⟩
  ⟨s,W,b,Example.point,t,unitWeight 0,fork⟩

def first := build (fun _ _ => 86) 86 [] (evalWeight Example.point) (fun _ => ⟨86,-86,0⟩)
def last := build (digitTable 64 6 64 first.response) 42 [0,0,0] (radixQuery Example.point)
    (fun xs => if xs.isEmpty then ⟨1,84,0⟩ else ⟨1,-1,0⟩)
def SC (d : CascadeHopData) := verifyQuadSumcheck d.hop.claim d.hop.rounds
    (mle (d.hop.post (d.r++d.t)) d.t) (mle d.hop.q (d.r++d.t)) (d.r++d.t) = true
private theorem zero (n : Nat) (f : Nat → F) : mle f (List.replicate n 0) = f 0 := by
  induction n generalizing f with
  | zero => rfl
  | succ n ih =>
    rw [List.replicate_succ,mle,ih]
    unfold restrictBit
    simp [Semiring.zero_mul,Semiring.add_zero]
private theorem scFirst : SC first := by
  simp only [SC, first, build, Example.point, evalAt, List.append_nil, zero, mle]
  decide +kernel
private theorem scLast : SC last := by
  change verifyQuadSumcheck (86:F) (fun xs => if xs.isEmpty then ⟨1,84,0⟩ else ⟨1,-1,0⟩)
    (mle (fun j => evalAt 64 (last.W j) Example.point) (List.replicate 3 0))
    (mle (radixQuery Example.point) (List.replicate 9 0)) (List.replicate 9 0) = true
  rw [zero,zero]
  unfold evalAt Example.point
  rw [zero]
  decide +kernel

private theorem checks (W : Mat) (b : Nat) (t : List F) (q : Nat → F) (P : Strategy F)
    (short : Split.Short 64 (2^t.length) b W) (safe : 2 * Split.bound (2^t.length) b < Q36)
    (sc : SC (build W b t q P)) :
    let d := build W b t q P
    (d.PublicChecks 1 ∧ d.RootCheck (roots d.hop)) ∧ d.hop.Committed d.W d.b ∧ d.Tie := by
  intro d
  have acc (c : Vec) (a : Split.ValidAlpha (2^t.length) 1 (weights c)) :
      d.hop.Accept d.b d.r d.t c := by
    refine ⟨⟨rfl, show 64 ≤ 2^6 by decide,sc,a,Split.short_fold short a,?_⟩,eval_fold ..⟩
    intro j hj i _
    have j0 : j = 0 := Nat.eq_zero_of_le_zero (Nat.le_of_lt_succ hj)
    subst j
    exact d.hop.layer.hom W (weights c) 0 i
  have base := acc (unitWeight 0) (by
    intro i _ j _
    simp [weights,unitWeight]
    split <;> decide)
  refine ⟨⟨⟨by decide,safe,base.1,?_⟩,?_,?_,?_⟩,⟨short,rfl⟩,base.2⟩
  · intro j hj
    refine ⟨acc (fork j) ?_,?_,?_,?_⟩
    · intro i _ l _
      simp only [weights, fork, unitWeight]
      split <;> split <;> decide
    · intro i _ h
      simp [d,build,fork,h]
    · simp [d,build,fork] <;> omega
    · simp [d,build,fork] <;> omega
  · exact show 131070 < Q36 by decide
  · exact show 131070 < Q36 by decide
  · apply Split.roots_complete
    · intro i _
      change (Split.tWords (key.layer (2^t.length)) ((key.layer (2^t.length)).observe W) i).natAbs ≤ 2^63
      have hr : i % (key.layer (2^t.length)).key.rows < (key.layer (2^t.length)).key.rows :=
        Nat.mod_lt i (show 0 < 64 by decide)
      simp only [Split.tWords,Split.Layer.observe,Split.Layer.reduce,hr,↓reduceIte]
      change (_ % (Q36 : Int)).natAbs ≤ 2^63
      unfold Q36
      omega
    · intro i hi
      change i < 2^t.length * 0 + 0 at hi
      omega

private theorem lastShort : Split.Short 64 8 42 last.W :=
  fun _ _ _ _ => plane_small ..

/-- An accepted two-hop transcript with short openings and a nonzero
carry. The first coordinate of 86 has balanced digits 1 and 1. -/
theorem two_hop_accepts :
    CascadeVerifierAccepts 1 roots [first,last] ∧
      (∀ nd ∈ [first,last], nd.hop.Committed nd.W nd.b) ∧
      first.hop.claim = mle (table 64 6 first.W) Example.point := by
  have f := checks (fun _ _ => 86) 86 [] _ _ (fun _ _ _ _ => Nat.le_refl 86) (by decide) scFirst
  have l := checks _ 42 [0,0,0] _ _ lastShort (by decide) scLast
  refine ⟨⟨?_, ⟨?_,trivial⟩, ?_,l.2.2⟩,?_,?_⟩
  · intro nd hn
    simp at hn
    rcases hn with rfl | rfl
    · exact f.1
    · exact l.1
  · change (86:F) = mix 1 (unitWeight 0) (fun _ => evalAt 64 (fun _ => 86) Example.point)
    rw [mix_unit _ 0 _ (show 0 < 1 by decide)]
    change (86:F) = evalAt 64 (fun _ => 86) (List.replicate 6 0)
    rw [evalAt,zero]
    decide +kernel
  · apply (first.checkDigits_iff last _).mpr
    exact ⟨rfl,Nat.le_refl _,rfl,.inl rfl,fun _ _ => rfl,l.1.2.2.2⟩
  · intro nd hn
    simp at hn
    rcases hn with rfl | rfl
    · exact f.2.1
    · exact l.2.1
  · unfold Example.point
    rw [zero]
    decide +kernel

end Example.TwoHop

end Spliff.OuterCascade
