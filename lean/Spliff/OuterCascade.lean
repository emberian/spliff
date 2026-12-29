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

def Hop.Accept (s : Hop) (b : Nat) (r t : List F) (c : Vec) :=
  s.cols = 2^t.length ∧ s.height ≤ 2^r.length ∧
  verifyQuadSumcheck s.claim s.rounds (mle (s.post (r++t)) t) (mle s.q (r++t)) (r++t) = true ∧
  Split.ValidAlpha s.cols 1 (weights c) ∧
  s.layer.Open s.T (weights c) (s.Z (r++t) c) (Split.bound s.cols b) ∧
  evalAt s.height (s.response (r++t) c) r = mix s.cols c (s.post (r++t))

def Hop.ErrorVector (s : Hop) (W : Mat) (r : List F) (c : Vec) : Vec :=
  fun i => s.response r c i - Split.fold s.cols W (weights c) 0 i

def Hop.MSIS (s : Hop) (b : Nat) (W : Mat) (r : List F) (c : Vec) :=
  Collision s.A.key s.height (2 * Split.bound s.cols b) (s.ErrorVector W r c)

variable {s : Hop} {W : Mat} {b : Nat} {r t : List F}

/-- A single mixing challenge authenticates exactly its linear combination.
This reduction has no assumption of injectivity of the commitment. -/
theorem commit_before_sumcheck_step_sound (pre : s.Committed W b)
    (safe : 2 * Split.bound s.cols b < Q36) {c : Vec} (acc : s.Accept b r t c) :
    mix s.cols c (s.post (r++t)) = mix s.cols c (fun j => evalAt s.height (W j) r) ∨
    s.MSIS b W (r++t) c := by
  obtain ⟨_,_,_,ha,op,tie⟩ := acc
  have good : s.layer.Open s.T (weights c) (Split.fold s.cols W (weights c)) (Split.bound s.cols b) := by
    refine ⟨Split.short_fold pre.1 ha,fun j _ i _ => ?_⟩
    rw [pre.2]
    exact s.layer.hom W (weights c) j i
  rcases Split.Layer.unique_or_msis safe op good 0 (show 0 < 1 by decide) with same|bad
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
  obtain ⟨sz,_,ok,_⟩ := forks 0 nonempty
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
  refine ⟨rfl,show 64 ≤ 2^6 by decide,?_,weightsOK,⟨Split.short_fold (committed a).1 weightsOK,?_⟩,?_⟩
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
      · obtain ⟨sz, _, ok, _⟩ := acc0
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
      obtain ⟨sz, _, ok, _⟩ := accBase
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

/-- Per-hop acceptance and `0 < |δ| ≤ 2 B_c` fork predicate (`2 B_c ≤ 254` ensures automatic
    coprimality to `Q36` via `q36_gcd_eq_one_of_le_254`!). -/
def ValidCascadeHop (B_c : Nat) (nd : CascadeHopData) : Prop :=
  2 * B_c ≤ 254 ∧
  nd.hop.Committed nd.W nd.b ∧
  2 * Split.bound nd.hop.cols nd.b < Q36 ∧
  nd.hop.Accept nd.b nd.r nd.t nd.cBase ∧
  ∀ j, j < nd.hop.cols →
    nd.hop.Accept nd.b nd.r nd.t (nd.cFork j) ∧
    (∀ k, k < nd.hop.cols → k ≠ j → nd.cFork j k = nd.cBase k) ∧
    0 < (nd.cFork j j - nd.cBase j).natAbs ∧
    (nd.cFork j j - nd.cBase j).natAbs ≤ 2 * B_c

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

/-- **Multi-Hop Inductive Outer Cascade Composition Theorem
    (`cascade_multi_hop_composed_soundness`)**:
    Chains `H` general-`δ` (`0 < |δ| ≤ 2 B_c ≤ 254`) commit-before-sumcheck hops end-to-end:
    EITHER:
    1. **Every** hop `nd ∈ hops` has its post-sumcheck evaluation table `nd.hop.post` authenticated
       equal to the true committed witness evaluations `evalAt nd.hop.height (nd.W j) nd.r`,
       satisfies `passes nd.hop.claim nd.hop.rounds (table nd.hop.height nd.r.length nd.W) nd.hop.q (nd.r ++ nd.t) = true`,
       AND chains `nxt.hop.claim = mix nd.hop.cols nd.cBase (nd.hop.post (nd.r ++ nd.t))` across
       every adjacent pair of hops,
    OR:
    2. An **explicit hop `nd ∈ hops` and explicit named `ErrorVector`** (either on `nd.cBase` or
       `nd.cFork j`) yields a short Module-SIS collision of norm `≤ 2 * Split.bound nd.hop.cols nd.b < Q36`
       under `nd.hop.A.key`! -/
theorem cascade_multi_hop_composed_soundness (B_c : Nat) (hops : List CascadeHopData)
    (hValid : ∀ nd ∈ hops, ValidCascadeHop B_c nd)
    (hChain : ValidCascadeChain hops) :
    ((∀ nd ∈ hops,
        (∀ j, j < nd.hop.cols → nd.hop.post (nd.r ++ nd.t) j = evalAt nd.hop.height (nd.W j) nd.r) ∧
        passes nd.hop.claim nd.hop.rounds (table nd.hop.height nd.r.length nd.W) nd.hop.q (nd.r ++ nd.t) = true) ∧
      VerifiedCascadeTranscriptChain hops) ∨
    (∃ nd ∈ hops,
      Collision nd.hop.A.key nd.hop.height (2 * Split.bound nd.hop.cols nd.b)
        (nd.hop.ErrorVector nd.W (nd.r ++ nd.t) nd.cBase) ∨
      ∃ j, j < nd.hop.cols ∧
        Collision nd.hop.A.key nd.hop.height (2 * Split.bound nd.hop.cols nd.b)
          (nd.hop.ErrorVector nd.W (nd.r ++ nd.t) (nd.cFork j))) := by
  induction hops with
  | nil =>
    exact .inl ⟨fun _ h => by simp at h, trivial⟩
  | cons nd rest ih =>
    obtain ⟨hBc, hCom, hSafe, hAccBase, hForks0⟩ := hValid nd (.head _)
    have hForks : ∀ j, j < nd.hop.cols →
        nd.hop.Accept nd.b nd.r nd.t (nd.cFork j) ∧
        (∀ k, k < nd.hop.cols → k ≠ j → nd.cFork j k = nd.cBase k) ∧
        Int.gcd (nd.cFork j j - nd.cBase j) (Q36 : Int) = 1 := by
      intro j hj
      obtain ⟨hA, hO, hP, hL⟩ := hForks0 j hj
      exact ⟨hA, hO, q36_gcd_eq_one_of_le_254 _ hP (Nat.le_trans hL hBc)⟩
    cases general_delta_sumcheck_reduction hCom hSafe nd.cBase nd.cFork hAccBase hForks with
    | msisBase hCol =>
      exact .inr ⟨nd, .head _, .inl hCol⟩
    | msisFork j hj hCol =>
      exact .inr ⟨nd, .head _, .inr ⟨j, hj, hCol⟩⟩
    | verified hEval hPass =>
      cases rest with
      | nil =>
        refine .inl ⟨?_, trivial⟩
        intro x hx
        rcases List.mem_cons.mp hx with rfl | hnil
        · exact ⟨hEval, hPass⟩
        · simp at hnil
      | cons nxt tail =>
        obtain ⟨hLinkEq, hTailChain⟩ := hChain
        rcases ih (fun x hx => hValid x (.tail _ hx)) hTailChain with ⟨⟨hRestOk, hRestTr⟩⟩ | ⟨badNd, hMem, hCol⟩
        · refine .inl ⟨?_, ?_⟩
          · intro x hx
            rcases List.mem_cons.mp hx with rfl | htail
            · exact ⟨hEval, hPass⟩
            · exact hRestOk x htail
          · refine ⟨?_, hRestTr⟩
            rw [hLinkEq, eval_fold]
            have hMixEq : ∀ m, m ≤ nd.hop.cols →
                mix m nd.cBase (fun j => evalAt nd.hop.height (nd.W j) nd.r) =
                mix m nd.cBase (nd.hop.post (nd.r ++ nd.t)) := by
              intro m hm; induction m with
              | zero => rfl
              | succ m0 ihm0 =>
                unfold mix at *
                rw [total, total, ihm0 (by omega), hEval m0 (by omega)]
            exact hMixEq nd.hop.cols (Nat.le_refl _)
        · exact .inr ⟨badNd, .tail _ hMem, hCol⟩

end Spliff.OuterCascade
