import Spliff.SuccinctSplitFold
import Spliff.Polynomial
import PositiveConeGram.Composition

namespace Spliff
open Lean.Grind PositiveConeGram.SchwartzZippel
variable {F : Type} [CommRing F]

def inner (m : Nat) (f g : Nat → F) := total (2^m) (fun i => f i * g i)

def roundTrue (m : Nat) (f g : Nat → F) (x : F) :=
  inner m (restrictBit x f) (restrictBit x g)

theorem round_sum (m : Nat) (f g : Nat → F) :
    roundTrue m f g 0 + roundTrue m f g 1 = inner (m+1) f g := by
  unfold roundTrue inner
  rw [Nat.pow_succ, Nat.mul_comm _ 2]
  generalize 2^m = n
  induction n with
  | zero => simp only [total,Semiring.add_zero]
  | succ n ih =>
    simp only [Nat.mul_succ,total]
    unfold restrictBit at *
    grind only

theorem degree_round (m : Nat) (f g : Nat → F) : Degree 2 (roundTrue m f g) := by
  unfold roundTrue inner
  generalize 2^m = n
  induction n with
  | zero => exact degree_const _ _
  | succ n ih =>
    let h := fun x => 0 - restrictBit x f n * restrictBit x g n
    have dh : Degree 2 h := by
      let a := f (2*n)
      let b := f (2*n+1)-a
      let c := g (2*n)
      let d := g (2*n+1)-c
      intro r
      refine ⟨fun x => -(a*d+b*c+(x+r)*b*d), ?_, fun x => ?_⟩
      · intro s
        exact ⟨_,degree_const _ (-(b*d)),fun x => by grind only⟩
      · simp only [h,restrictBit,a,b,c,d]
        grind only
    have eq : (fun x => total (n+1) (fun i => restrictBit x f i * restrictBit x g i)) =
        (fun x => total n (fun i => restrictBit x f i * restrictBit x g i) - h x) := by
      funext x
      rw [total]; unfold h; grind only
    rw [eq]
    exact degree_sub ih dh

structure Quad (F : Type) where
  c : F
  b : F
  a : F
  deriving Repr

def Quad.eval (q : Quad F) (r : F) := q.c + r*(q.b+r*q.a)

theorem Quad.degree (q : Quad F) : Degree 2 q.eval := by
  intro r
  refine ⟨fun x => q.b+(x+r)*q.a,?_,fun x => by unfold eval; grind only⟩
  intro s
  exact ⟨_,degree_const _ q.a,fun x => by grind only⟩

/-- The strategy receives precisely the already revealed prefix. -/
abbrev Strategy (F : Type) := List F → Quad F
def afterRound (P : Strategy F) (r : F) : Strategy F := fun rs => P (r::rs)

variable [DecidableEq F]

def verifyQuadSumcheck (claim : F) (P : Strategy F) (ft gt : F) : List F → Bool
  | [] => decide (claim = ft * gt)
  | r::rs =>
    let q := P []
    decide (q.eval 0 + q.eval 1 = claim) &&
      verifyQuadSumcheck (q.eval r) (afterRound P r) ft gt rs

def verifyTranscript (m : Nat) (claim : F) (qs : Array (Quad F)) (rs : List F) (ft gt : F) :=
  if qs.size = m ∧ rs.length = m then
    verifyQuadSumcheck claim (fun xs => qs[xs.length]?.getD ⟨0,0,0⟩) ft gt rs
  else false

def passes (c : F) (P : Strategy F) (f g : Nat → F) (rs : List F) :=
  verifyQuadSumcheck c P (mle f rs) (mle g rs) rs

def tuples (S : List F) : Nat → List (List F)
  | 0 => [[]]
  | n+1 => S.flatMap fun x => (tuples S n).map (x :: ·)

theorem sum_cap {α : Type} (s : List α) (cost : α → Nat) (bad : α → Bool)
    (a b : Nat) (h : ∀ r, cost r ≤ if bad r then a else b) :
    (s.map cost).sum ≤ (s.filter bad).length*a + s.length*b := by
  induction s with
  | nil => simp
  | cons r s ih =>
    have hr := h r
    cases e : bad r <;> simp [e,Nat.succ_mul] at hr ⊢ <;> omega

omit [CommRing F] [DecidableEq F] in
theorem tuples_size (S : List F) (m : Nat) : (tuples S m).length = S.length^m := by
  induction m with
  | zero => simp [tuples]
  | succ m ih =>
    rw [tuples, List.length_flatMap,Nat.pow_succ,Nat.mul_comm]
    simp only [List.length_map, ih]
    clear ih
    generalize S.length^m = t
    induction S with
    | nil => simp
    | cons _ _ h => simp only [List.map_cons,List.sum_cons,List.length_cons,Nat.succ_mul]; omega

def accepted (S : List F) (m : Nat) (c : F) (P : Strategy F) (f g : Nat → F) :=
  ((tuples S m).filter (passes c P f g)).length

theorem accept_cap (S : List F) (m : Nat) (c : F) (P : Strategy F) (f g : Nat → F) :
    accepted S m c P f g ≤ S.length^m := by
  rw [← tuples_size]
  exact List.length_filter_le .. 

variable [Domain F]

theorem quadSumcheck_sound_count_le (S : List F) (nd : S.Nodup) (_pos : 0 < S.length)
    (m : Nat) (c : F) (P : Strategy F) (f g : Nat → F) (hc : c ≠ inner m f g) :
    accepted S m c P f g ≤ 2*m*S.length^(m-1) := by
  induction m generalizing c P f g with
  | zero =>
    simp only [inner, Nat.pow_zero, total, show ∀ x : F, 0+x=x by intro x; grind only] at hc
    simp [accepted,tuples,passes,verifyQuadSumcheck,mle,hc]
  | succ m ih =>
    let q := P []
    by_cases check : q.eval 0 + q.eval 1 = c
    · let bad := fun r => decide (q.eval r = roundTrue m f g r)
      have roots : (S.filter bad).length ≤ 2 := by
        apply roots_le (degree_sub q.degree (degree_round m f g)) _ (nd.filter _)
        · intro x hx
          have e := _root_.of_decide_eq_true (List.mem_filter.mp hx).2
          grind only
        · apply Classical.byContradiction
          intro hn
          have eq : ∀ x, q.eval x - roundTrue m f g x = 0 := by
            intro x; exact Classical.byContradiction (fun h => hn ⟨x,h⟩)
          have := eq 0
          have := eq 1
          have := round_sum m f g
          grind only
      let cost := fun r => accepted S m (q.eval r) (afterRound P r)
        (restrictBit r f) (restrictBit r g)
      have e : accepted S (m+1) c P f g = (S.map cost).sum := by
        simp only [accepted,tuples,List.filter_flatMap,List.length_flatMap,List.filter_map,
          List.length_map,cost,Function.comp_def,passes,mle,verifyQuadSumcheck,← show q = P [] from rfl,
          check,decide_true,Bool.true_and]
        rfl
      rw [e]
      have cap : ∀ r, cost r ≤ if bad r then S.length^m else 2*m*S.length^(m-1) := by
        intro r
        split
        · exact accept_cap .. 
        · next hn => exact ih _ _ _ _ (fun h => hn (decide_eq_true h))
      apply Nat.le_trans (sum_cap S cost bad _ _ cap)
      rw [Nat.add_sub_cancel]
      have hpow : S.length * (2*m*S.length^(m-1)) = 2*m*S.length^m := by
        cases m with
        | zero => simp
        | succ k => rw [Nat.succ_sub_one, Nat.pow_succ]; ac_rfl
      rw [hpow, Nat.mul_succ 2, Nat.add_mul]
      have := Nat.mul_le_mul_right (S.length^m) roots
      omega
    · change ¬ ((P []).eval 0 + (P []).eval 1 = c) at check
      simp [accepted,tuples,List.filter_flatMap,List.filter_map,Function.comp_def,passes,
        verifyQuadSumcheck,check]
      have e : ∀ l : List (List F), l.filter (fun _ => false) = [] := by
        intro l; induction l <;> simp_all
      have z : ∀ l : List F, (l.map (fun _ => (0 : Nat))).sum = 0 := by
        intro l; induction l <;> simp_all
      simp [e,z]

theorem quadSumcheck_sound_frac (S : List F) (nd : S.Nodup) (pos : 0 < S.length)
    (m : Nat) (c : F) (P : Strategy F) (f g : Nat → F) (hc : c ≠ inner m f g) :
    Frac.ofDiv (accepted S m c P f g) (S.length^m) ≤ Frac.ofDiv (2*m) S.length := by
  have h := quadSumcheck_sound_count_le S nd pos m c P f g hc
  simp only [Frac.le_def,Frac.ofDiv,pos,Nat.pow_pos pos,↓reduceDIte]
  cases m with
  | zero => simp_all
  | succ m =>
    rw [Nat.succ_sub_one] at h
    rw [Nat.pow_succ,← Nat.mul_assoc]
    exact Nat.mul_le_mul_right _ h

/-- **Schwartz–Zippel Multilinear Zero-Count Bound (`mle_zero_count_le`)**:
Over any integral domain `K`, a multilinear polynomial `mle f` that is nonzero at some
Boolean vertex `i0 < 2^m` vanishes on at most `m · |S|^{m - 1}` points of `S^m`. -/
theorem mle_zero_count_le {K : Type} [CommRing K] [DecidableEq K] [Domain K]
    (S : List K) (nd : S.Nodup) (m : Nat) (f : Nat → K)
    (hnz : ∃ i, i < 2 ^ m ∧ f i ≠ 0) :
    ((tuples S m).filter (fun rs => decide (mle f rs = 0))).length ≤
      m * S.length ^ (m - 1) := by
  induction m generalizing f with
  | zero =>
    obtain ⟨i, hi, hfi⟩ := hnz
    have hi0 : i = 0 := by simpa using hi
    subst hi0
    simp [tuples, mle, hfi]
  | succ m ih =>
    obtain ⟨i0, hi0, hfi0⟩ := hnz
    let q : Nat := i0 / 2
    have hqLt : q < 2 ^ m := by rw [Nat.pow_succ] at hi0; omega
    let bad (r : K) : Bool := decide (∀ j < 2 ^ m, restrictBit r f j = 0)
    have hbadRoots : (S.filter bad).length ≤ 1 := by
      let lin (r : K) : K := f (2 * q) + r * (f (2 * q + 1) - f (2 * q))
      have hdeg : Degree 1 lin := degree_affine (f (2 * q)) (f (2 * q + 1) - f (2 * q))
      apply roots_le hdeg _ (nd.filter _)
      · intro r hr
        exact (_root_.of_decide_eq_true (List.mem_filter.mp hr).2) q hqLt
      · by_cases heven : i0 % 2 = 0
        · refine ⟨0, ?_⟩
          have h2q : 2 * q = i0 := by omega
          dsimp only [lin]; rw [h2q]; intro hz; apply hfi0; grind only
        · refine ⟨1, ?_⟩
          have h2q1 : 2 * q + 1 = i0 := by omega
          dsimp only [lin]; rw [h2q1]; intro hz; apply hfi0; grind only
    let cost (r : K) : Nat :=
      ((tuples S m).filter (fun rs => decide (mle (restrictBit r f) rs = 0))).length
    have hexpand :
        ((tuples S (m + 1)).filter (fun rs => decide (mle f rs = 0))).length =
        (S.map cost).sum := by
      simp only [tuples, List.filter_flatMap, List.length_flatMap, List.filter_map,
        List.length_map, Function.comp_def, mle, cost]
      rfl
    rw [hexpand]
    have hcap : ∀ r, cost r ≤ if bad r then S.length ^ m else m * S.length ^ (m - 1) := by
      intro r
      split
      · rw [← tuples_size S m]; exact List.length_filter_le ..
      · next hnb =>
        have hex : ∃ j, j < 2 ^ m ∧ restrictBit r f j ≠ 0 := by
          apply Classical.byContradiction
          intro hno; apply hnb
          exact decide_eq_true (fun j hj => Classical.byContradiction fun ne => hno ⟨j, hj, ne⟩)
        exact ih (restrictBit r f) hex
    apply Nat.le_trans (sum_cap S cost bad _ _ hcap)
    rw [Nat.add_sub_cancel]
    cases m with
    | zero =>
      simp only [Nat.pow_zero, Nat.zero_mul, Nat.mul_zero, Nat.add_zero, Nat.mul_one]
      exact hbadRoots
    | succ k =>
      have hpow : S.length * ((k + 1) * S.length ^ k) = (k + 1) * S.length ^ (k + 1) := by
        rw [Nat.pow_succ]; ac_rfl
      simp only [Nat.add_sub_cancel]
      rw [hpow, show (k + 1 + 1) * S.length ^ (k + 1) =
          1 * S.length ^ (k + 1) + (k + 1) * S.length ^ (k + 1) by
        rw [Nat.add_comm (k + 1) 1, Nat.add_mul]]
      exact Nat.add_le_add_right (Nat.mul_le_mul_right (S.length ^ (k + 1)) hbadRoots) _
end Spliff

namespace Spliff.Leaf
open Lean.Grind PositiveConeGram.SchwartzZippel PositiveConeGram.Extraction
open PositiveConeGram.Composition
attribute [local instance] Ring.intCast
set_option maxHeartbeats 1000000

def embed (a : Int) : Fp3 := Int.cast a

theorem cast_residue (x : Int) (h : embed x = 0) : x % (p:Int) = 0 := by
  have e : Int.cast (R:=Fp) x = 0 := congrArg Fp3.a h
  exact fp_cast_zero x e

theorem mod_p_lift (x : Int) (small : 2*x.natAbs < p) (h : embed x = 0) : x = 0 :=
  mod_p_zero_lifts_to_Z_of_abs_lt_half p x small (cast_residue x h)

def weight : List Fp3 → Nat → Fp3
  | [], _ => 1
  | r::rs, i => weight rs (i/2) * (if i%2 = 0 then 1-r else r)

/-- Leaf weights ignore high bits. On the Boolean cube they agree with the
zero-extended basis used for PCS and link queries. -/
theorem weight_eq_basis (rs : List Fp3) (i : Nat) (hi : i < 2^rs.length) :
    weight rs i = eqBasis rs i := by
  induction rs generalizing i with
  | nil =>
    have : i = 0 := by simpa using hi
    simp [weight, eqBasis, this]
  | cons r rs ih =>
    rw [List.length_cons, Nat.pow_succ] at hi
    rw [weight, eqBasis, ih _ (by omega), CommSemiring.mul_comm]

theorem expand_mle (f : Nat → Fp3) (rs : List Fp3) :
    mle f rs = total (2^rs.length) (fun i => weight rs i * f i) := by
  rw [mle_eq_total_eqBasis]
  apply total_congr
  intro i hi
  rw [weight_eq_basis rs i hi]

def component (x : Fp3) : Vec
  | 0 => x.a.val
  | 1 => x.b.val
  | _ => x.c.val

def pack (x : Vec) : Fp3 := ⟨Int.cast (x 0), Int.cast (x 1), Int.cast (x 2)⟩

theorem component_pack (x : Fp3) : pack (component x) = x := by
  apply Fp3.ext
  · exact Fin.ext (Nat.mod_eq_of_lt x.a.isLt)
  · exact Fin.ext (Nat.mod_eq_of_lt x.b.isLt)
  · exact Fin.ext (Nat.mod_eq_of_lt x.c.isLt)

theorem pack_add (x y : Vec) :
    pack (fun k => x k+y k) = pack x + pack y := by
  simp only [pack,Fp3.add_def,Ring.intCast_add]

theorem pack_scale (x : Vec) (y : Int) :
    pack (fun k => x k * y) = pack x * embed y := by
  change _ = pack x * Fp3.base (Int.cast y)
  simp only [pack,Fp3.base,Fp3.mul_def,Ring.intCast_mul,Semiring.mul_zero,Semiring.add_zero,
    show ∀ x : Fp, 0+x=x by intro x; grind only]

def weights (rs : List Fp3) (k : Nat) : Vec := fun i => component (weight rs i) k

theorem total_linear (rs : List Fp3) (f : Vec) (n : Nat) :
    total n (fun i => weight rs i * embed (f i)) = pack (fun k => ip n (weights rs k) f) := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [total,ih]
    change _ = pack (fun k => ip n (weights rs k) f + component (weight rs n) k * f n)
    rw [pack_add (fun k => ip n (weights rs k) f) (fun k => component (weight rs n) k * f n),
      pack_scale,component_pack]

def mix (τ : Nat) (V : Mat) (a : Vec) : Vec := Split.fold τ V (fun i _ => a i) 0

theorem mix_ip (n τ : Nat) (w : Vec) (V : Mat) (a : Vec) :
    ip n w (mix τ V a) = sumR τ (fun j => ip n w (V j) * a j) :=
  Split.ip_fold n τ w V (fun i _ => a i) 0

structure Instance where
  M : Nat
  K : Nat
  τ : Nat
  m : Nat
  L : Mat
  c : Vec
  α : Mat
  Z : Mat
  G : Mat

namespace Instance
def V (d : Instance) := foldedAffineWire d.M d.K d.L d.c d.α d.Z
def target (d : Instance) : Mat := fun j k =>
  sumR d.K (fun x => sumR d.K (fun y => d.α x j * (d.G x y * d.α y k)))
def residual (d : Instance) : Mat := fun j k => ip (2^d.m) (d.V j) (d.V k) - d.target j k
def table (d : Instance) (a : Vec) := fun i => embed (mix d.τ d.V a i)

theorem target_eq_quadForm (d : Instance) (j k : Nat) :
    d.target j k = quadForm d.K d.G (fun x => d.α x j) (fun y => d.α y k) := by
  unfold target quadForm matVec
  apply sumR_congr_ext
  intro x _
  rw [← sumR_mul_left_ext]

/-- Three integer transpose claims, with the affine constant term retained. -/
def linearClaim (d : Instance) (a : Vec) (rs : List Fp3) : Fp3 :=
  pack fun k =>
    let w := weights rs k
    sumR d.τ fun j =>
      (ip d.M (transposeApply (2^rs.length) d.L w) (d.Z j) +
        sumR d.K (fun x => d.α x j) * ip (2^rs.length) w d.c) * a j

theorem terminal (d : Instance) (a : Vec) (rs : List Fp3) :
    mle (d.table a) rs = d.linearClaim a rs := by
  unfold table
  rw [expand_mle,total_linear]
  apply congrArg pack
  funext k
  rw [mix_ip]
  apply sumR_congr_ext
  intro j _
  have t := transpose_tie_identity_over_Z d.M (2^rs.length) d.K d.L d.c
    (weights rs k) d.α d.Z j
  exact congrArg (· * a j) t

theorem ip_swap (n : Nat) (x y : Vec) : ip n x y = ip n y x :=
  sumR_congr_ext n _ _ fun _ _ => Int.mul_comm .. 

theorem contraction_identity (d : Instance) (a b : Vec) :
    quadForm d.τ d.residual a b =
      ip (2^d.m) (mix d.τ d.V a) (mix d.τ d.V b) - quadForm d.τ d.target a b := by
  rw [ip_swap,mix_ip]
  unfold quadForm matVec residual
  rw [← sumR_sub_ext]
  apply sumR_congr_ext
  intro j _
  rw [ip_swap, mix_ip]
  simp only [Int.sub_mul,sumR_sub_ext]
  grind only

theorem inner_int (f g : Vec) (n : Nat) :
    total n (fun i => embed (f i) * embed (g i)) = embed (ip n f g) := by
  unfold embed ip
  induction n with
  | zero => exact Ring.intCast_zero.symm
  | succ n ih => rw [total,ih,sumR,Ring.intCast_add,Ring.intCast_mul]

def claim (d : Instance) (a b : Vec) := embed (quadForm d.τ d.target a b)
def verify (d : Instance) (a b : Vec) (P : Strategy Fp3) (rs : List Fp3) :=
  verifyQuadSumcheck (d.claim a b) P (d.linearClaim a rs) (d.linearClaim b rs) rs

theorem contracted_sound (d : Instance) (a b : Vec)
    (ne : quadForm d.τ d.residual a b ≠ 0)
    (small : 2*(quadForm d.τ d.residual a b).natAbs < p)
    (S : List Fp3) (nd : S.Nodup) (pos : 0 < S.length) (P : Strategy Fp3) :
    ((tuples S d.m).filter (d.verify a b P)).length ≤ 2*d.m*S.length^(d.m-1) := by
  have hc : d.claim a b ≠ inner d.m (d.table a) (d.table b) := by
    intro h
    apply ne
    apply mod_p_lift _ small
    rw [contraction_identity]
    unfold table inner claim at h
    rw [inner_int] at h
    unfold embed at *
    rw [Ring.intCast_sub,← h]; grind only
  have ev : d.verify a b P = passes (d.claim a b) P (d.table a) (d.table b) := by
    funext rs
    unfold verify passes
    rw [terminal,terminal]
  rw [ev]
  exact quadSumcheck_sound_count_le _ nd pos _ _ _ _ _ hc

theorem leaf_closure (d : Instance) (A : List Int) (ha : A.Nodup) (pa : 1 ≤ A.length)
    (bad : ∃ i, i < d.τ ∧ ∃ j, j < d.τ ∧ d.residual i j ≠ 0)
    (S : List Fp3) (hs : S.Nodup) (ps : 0 < S.length) :
    (countBilinearZero A d.τ d.residual ≤ 2 * A.length^(2*d.τ-1) ∧
      Frac.ofDiv (countBilinearZero A d.τ d.residual) (A.length^(2*d.τ)) ≤ Frac.ofDiv 2 A.length) ∧
    ∀ a b, quadForm d.τ d.residual a b ≠ 0 →
      2*(quadForm d.τ d.residual a b).natAbs < p → ∀ P,
      ((tuples S d.m).filter (d.verify a b P)).length ≤ 2*d.m*S.length^(d.m-1) :=
  ⟨bilinear_contraction_zero_count_le d.τ A d.residual ha pa bad,
   fun a b hn hb => d.contracted_sound a b hn hb S hs ps⟩
end Instance
end Spliff.Leaf

namespace Spliff
open Lean.Grind
variable {F : Type} [CommRing F]

def honestQuad (f g : Nat → F) : Nat → Quad F
  | 0 => ⟨0,0,0⟩
  | n+1 =>
    let q := honestQuad f g n
    let u := f (2*n)
    let v := g (2*n)
    let x := f (2*n+1)-u
    let y := g (2*n+1)-v
    ⟨q.c+u*v,q.b+(u*y+v*x),q.a+x*y⟩

theorem honest_eval (f g : Nat → F) (r : F) (n : Nat) :
    (honestQuad f g n).eval r = total n (fun i => restrictBit r f i * restrictBit r g i) := by
  induction n with
  | zero => simp only [honestQuad,Quad.eval,total]; grind only
  | succ n ih =>
    rw [total,← ih,honestQuad]
    simp only [Quad.eval,restrictBit]
    grind only

def honest (m : Nat) (f g : Nat → F) : Strategy F
  | [] => honestQuad f g (2^(m-1))
  | r::rs => honest (m-1) (restrictBit r f) (restrictBit r g) rs

theorem honest_complete [DecidableEq F] (f g : Nat → F) (rs : List F) :
    passes (inner rs.length f g) (honest rs.length f g) f g rs = true := by
  induction rs generalizing f g with
  | nil =>
    simp only [passes,verifyQuadSumcheck,inner,List.length_nil,Nat.pow_zero,total,mle,decide_eq_true_eq]
    grind only
  | cons r rs ih =>
    have e : afterRound (honest (rs.length+1) f g) r =
        honest rs.length (restrictBit r f) (restrictBit r g) := by
      funext t; simp only [afterRound,honest,Nat.add_sub_cancel]
    have h (s : F) : (honest (rs.length+1) f g []).eval s = roundTrue rs.length f g s := by
      rw [honest,Nat.add_sub_cancel]; exact honest_eval .. 
    simp only [passes,List.length_cons,verifyQuadSumcheck,h,e,round_sum,decide_true,
      Bool.true_and,mle]
    exact ih _ _

/-- Moving the existential for the message inside the tuple count is false.
    Three different quadratics accept at three different points in one round. -/
theorem post_challenge_counterexample :
    let ok := fun (q : Quad Fp3) (r : Fp3) =>
      verifyQuadSumcheck 1 (fun _ => q) 0 0 [r]
    ok ⟨0,1,0⟩ 0 = true ∧ ok ⟨1,-1,0⟩ 1 = true ∧ ok ⟨2,-5,2⟩ 2 = true ∧
    (1 : Fp3) ≠ inner 1 (fun _ => 0) (fun _ => 0) ∧ ([0,1,2] : List Fp3).Nodup := by
  decide +kernel

end Spliff

namespace Spliff.Leaf.Instance
attribute [local instance] Lean.Grind.Ring.intCast
open PositiveConeGram.SchwartzZippel PositiveConeGram.Composition PositiveConeGram.Extraction

def rowWeight (d : Instance) (rs : List Fp3) (k : Nat) :=
  transposeApply (2^rs.length) d.L (weights rs k)

def fromBlocks (d : Instance) (a : Vec) (rs : List Fp3) (B : Nat)
    (values : Nat → Nat → Nat → Int) : Fp3 :=
  pack fun k => sumR d.τ fun j =>
    (sumR B (fun b => values k b j) +
      sumR d.K (fun x => d.α x j) * ip (2^rs.length) (weights rs k) d.c) * a j

/-- Read the three transpose evaluations from exact projection rows of
    the split opening. Unrelated weights may be chosen for each block. -/
theorem terminal_from_blocks (d : Instance) (a : Vec) (rs : List Fp3) (B : Nat)
    (l : Split.Layer) (T : Mat) (row : Nat → Nat → Nat)
    (size : d.M = B*l.height) (cols : l.cols = B*d.τ)
    (valid : ∀ k b, k < 3 → b < B → row k b < l.nJ)
    (tie : ∀ k b, k < 3 → b < B → ∀ i, i < l.height →
      l.J (row k b) i = d.rowWeight rs k (l.height*b+i))
    (opened : Split.Extracted l T (Split.reshape l.height d.τ d.Z)) :
    mle (d.table a) rs =
      d.fromBlocks a rs B (fun k b j => T (d.τ*b+j) (l.key.rows+row k b)) := by
  rw [terminal]
  have eq (k : Nat) (hk : k < 3) (j : Nat) (hj : j < d.τ) :
      ip d.M (d.rowWeight rs k) (d.Z j) =
        sumR B (fun b => T (d.τ*b+j) (l.key.rows+row k b)) := by
    rw [size, Split.split_functional B _ d.τ j hj]
    apply sumR_congr_ext
    intro b hb
    have e := opened (d.τ*b+j) (by rw [cols]; exact Split.block_index _ _ hb hj)
      (l.key.rows+row k b) (Nat.add_lt_add_left (valid k b hk hb) _)
    simp only [Split.Layer.observe,Split.Layer.reduce,Split.Layer.form,
      Nat.not_lt_of_ge (Nat.le_add_right ..),↓reduceIte,Nat.add_sub_cancel_left] at e
    rw [← e]
    apply sumR_congr_ext
    intro i hi
    rw [tie _ _ hk hb i hi]
  unfold linearClaim fromBlocks
  have eq' (k : Nat) (hk : k < 3) :
      sumR d.τ (fun j => (ip d.M (d.rowWeight rs k) (d.Z j) +
        sumR d.K (fun x => d.α x j) * ip (2^rs.length) (weights rs k) d.c) * a j) =
      sumR d.τ (fun j => (sumR B (fun b => T (d.τ*b+j) (l.key.rows+row k b)) +
        sumR d.K (fun x => d.α x j) * ip (2^rs.length) (weights rs k) d.c) * a j) := by
    apply sumR_congr_ext
    intro j hj
    rw [eq k hk j hj]
  apply Fp3.ext
  · exact congrArg (Int.cast (R:=Fp)) (eq' 0 (by decide))
  · exact congrArg (Int.cast (R:=Fp)) (eq' 1 (by decide))
  · exact congrArg (Int.cast (R:=Fp)) (eq' 2 (by decide))

end Spliff.Leaf.Instance

namespace Spliff
open Lean.Grind PositiveConeGram.SchwartzZippel

/-- **`functional_to_point` — Linear Functional to Single Multilinear Point Evaluation Reduction**:
    Reduces an inner product claim `claim = ⟨ω, W⟩` (`inner m ω W`) against a public weight table
    `ω : Nat → F` (where the verifier evaluates `mle ω rs` directly on `rs ∈ S^m` and opens the
    committed witness table at the single multilinear point `wPoint = mle W rs`) via one `m`-round
    degree-2 product sumcheck.
    1. **Completeness**: `honest m ω W` passes `verifyQuadSumcheck (inner m ω W) ... (mle ω rs) (mle W rs) rs`
       with probability `1` for every `rs` of length `m`.
    2. **Soundness**: Whenever `claim ≠ inner m ω W`, at most `2 * m * |S|^{m - 1}` out of `|S|^m`
       challenge tuples `rs ∈ tuples S m` satisfy `verifyQuadSumcheck claim P (mle ω rs) (mle W rs) rs = true`
       (`Frac` probability `≤ 2m / |S|`). -/
theorem functional_to_point {F : Type} [CommRing F] [DecidableEq F] [Domain F]
    (S : List F) (nd : S.Nodup) (pos : 0 < S.length)
    (m : Nat) (ω W : Nat → F) :
    (∀ rs : List F, rs.length = m →
      verifyQuadSumcheck (inner m ω W) (honest m ω W) (mle ω rs) (mle W rs) rs = true) ∧
    (∀ (claim : F) (P : Strategy F), claim ≠ inner m ω W →
      ((tuples S m).filter (fun rs =>
        verifyQuadSumcheck claim P (mle ω rs) (mle W rs) rs)).length ≤ 2 * m * S.length ^ (m - 1) ∧
      Frac.ofDiv (((tuples S m).filter (fun rs =>
        verifyQuadSumcheck claim P (mle ω rs) (mle W rs) rs)).length) (S.length ^ m) ≤
        Frac.ofDiv (2 * m) S.length) := by
  refine ⟨?_, ?_⟩
  · intro rs hrs
    subst hrs
    exact honest_complete ω W rs
  · intro claim P hne
    exact ⟨quadSumcheck_sound_count_le S nd pos m claim P ω W hne,
           quadSumcheck_sound_frac S nd pos m claim P ω W hne⟩

/-- Affine linear zero count over any `Domain F`: for any vector `v : Nat → F` with `v k0 ≠ 0` at
    `k0 < τ` and any constant `c : F`, at most `|S|^{τ - 1}` tuples `xs ∈ tuples S τ` satisfy
    `total τ (fun k => v k * xs.getD k 0) + c = 0`. -/
theorem domain_affine_zero_count_le {F : Type} [CommRing F] [DecidableEq F] [Domain F]
    (S : List F) (nd : S.Nodup) (τ : Nat) (v : Nat → F) (c : F)
    (hNz : ∃ k0, k0 < τ ∧ v k0 ≠ 0) :
    ((tuples S τ).filter (fun xs =>
      decide (total τ (fun k => v k * xs.getD k 0) + c = 0))).length ≤ S.length ^ (τ - 1) := by
  induction τ generalizing v c with
  | zero =>
    obtain ⟨k0, hk0, _⟩ := hNz
    omega
  | succ t ih =>
    simp only [Nat.add_sub_cancel]
    have hsplit : ∀ (x : F) (tl : List F),
        total (t + 1) (fun k => v k * (x :: tl).getD k 0) =
          v 0 * x + total t (fun k => v (k + 1) * tl.getD k 0) := by
      intro x tl
      clear ih hNz
      induction t generalizing tl v with
      | zero => simp only [total]; change 0 + v 0 * x = v 0 * x + 0; grind only
      | succ t' iht =>
        have h1 := iht (v := v) tl
        simp only [total] at h1 ⊢
        rw [h1]
        have hget : (x :: tl).getD (t' + 1) 0 = tl.getD t' 0 := rfl
        rw [hget]; grind only
    obtain ⟨k0, hk0, hvk0⟩ := hNz
    by_cases h0 : k0 = 0
    · subst h0
      have hswap : ∀ (A : List F) (B : List (List F)) (P : F → List F → Bool),
          ((A.flatMap fun x => B.map (x :: ·)).filter (fun ys =>
            match ys with | x :: tl => P x tl | [] => false)).length =
          (B.map (fun tl => (A.filter (fun x => P x tl)).length)).sum := by
        intro A B P
        induction A with
        | nil =>
          simp only [List.flatMap_nil, List.filter_nil, List.length_nil]
          induction B with
          | nil => rfl
          | cons _ tls ihB =>
            simp only [List.map_cons, List.sum_cons, Nat.zero_add]
            exact ihB
        | cons a as iha =>
          simp only [List.flatMap_cons, List.filter_append, List.length_append, iha]
          clear iha
          induction B with
          | nil => rfl
          | cons tl tls ihB =>
            have h1 : (List.map (fun x => a :: x) (tl :: tls)).filter
                (fun ys => match ys with | x :: tl => P x tl | [] => false) =
                (if P a tl then [a :: tl] else []) ++
                (List.map (fun x => a :: x) tls).filter
                  (fun ys => match ys with | x :: tl => P x tl | [] => false) := by
              rw [List.map_cons, List.filter_cons]
              dsimp only
              by_cases hp : P a tl = true
              · simp [hp]
              · simp [hp]
            have h2 : (List.filter (fun x => P x tl) (a :: as)).length =
                (if P a tl then 1 else 0) + (List.filter (fun x => P x tl) as).length := by
              by_cases hp : P a tl = true
              · simp [hp, Nat.add_comm]
              · simp [hp]
            rw [h1, List.length_append]
            change ((if P a tl then [a :: tl] else []).length +
                (List.filter (fun ys => match ys with | x :: tl => P x tl | [] => false)
                  (List.map (fun x => a :: x) tls)).length) +
              ((List.filter (fun x => P x tl) as).length +
                (List.map (fun tl => (List.filter (fun x => P x tl) as).length) tls).sum) =
              (List.filter (fun x => P x tl) (a :: as)).length +
                (List.map (fun tl => (List.filter (fun x => P x tl) (a :: as)).length) tls).sum
            rw [h2, ← ihB]
            by_cases hp : P a tl = true
            · simp [hp]; omega
            · simp [hp]; omega
      have hfilt_eq : ((tuples S (t + 1)).filter (fun xs =>
          decide (total (t + 1) (fun k => v k * xs.getD k 0) + c = 0))) =
          ((S.flatMap fun x => (tuples S t).map (x :: ·)).filter (fun ys =>
            match ys with
            | x :: tl => decide (v 0 * x + total t (fun k => v (k + 1) * tl.getD k 0) + c = 0)
            | [] => false)) := by
        rw [tuples]
        apply List.filter_congr
        intro ys hys
        rcases List.mem_flatMap.mp hys with ⟨x, _, hmap⟩
        rcases List.mem_map.mp hmap with ⟨tl, _, rfl⟩
        simp only [hsplit x tl]
      rw [hfilt_eq, hswap]
      have hle1 : ∀ tl : List F,
          (S.filter (fun x =>
            decide (v 0 * x + total t (fun k => v (k + 1) * tl.getD k 0) + c = 0))).length ≤ 1 := by
        intro tl
        let c0 := total t (fun k => v (k + 1) * tl.getD k 0) + c
        let poly : F → F := fun x => v 0 * x - (-c0)
        have hdeg1 : Degree 1 poly := by
          have hd : Degree 1 (fun x => v 0 * ((x - 0) * 1)) :=
            degree_scale (degree_linear (degree_const 0 (1 : F)) 0) (v 0)
          have hsub := degree_sub hd (degree_const 1 (-c0))
          have hpeq : (fun x => v 0 * ((x - 0) * 1) - (-c0)) = poly := by
            funext x; dsimp only [poly]; grind only
          simpa [hpeq] using hsub
        apply roots_le hdeg1 _ (nd.filter _)
        · intro x hx
          have he := _root_.of_decide_eq_true (List.mem_filter.mp hx).2
          dsimp only [poly, c0] at he ⊢; grind only
        · by_cases hp0 : poly 0 = 0
          · refine ⟨1, ?_⟩
            intro hp1
            have hdiff : poly 1 - poly 0 = v 0 := by dsimp only [poly]; grind only
            rw [hp1, hp0] at hdiff
            exact hvk0 (by grind only)
          · exact ⟨0, hp0⟩
      have hsum_le : ∀ (B : List (List F)) (f : List F → Nat),
          (∀ b ∈ B, f b ≤ 1) → (B.map f).sum ≤ B.length := by
        intro B f hf
        induction B with
        | nil => simp
        | cons b bs ihB =>
          simp only [List.map_cons, List.sum_cons, List.length_cons]
          have h1 := hf b (List.Mem.head bs)
          have h2 := ihB (fun y hy => hf y (List.Mem.tail b hy))
          omega
      calc ((tuples S t).map (fun tl =>
              (S.filter (fun x =>
                decide (v 0 * x + total t (fun k => v (k + 1) * tl.getD k 0) + c = 0))).length)).sum
          ≤ (tuples S t).length := hsum_le _ _ (fun tl _ => hle1 tl)
        _ = S.length ^ t := tuples_size S t
    · have hk_pred : k0 - 1 < t := by omega
      have hvk_pred : v ((k0 - 1) + 1) ≠ 0 := by
        have : (k0 - 1) + 1 = k0 := by omega
        rw [this]; exact hvk0
      rw [tuples, List.filter_flatMap, List.length_flatMap]
      have hmap_le : ∀ x ∈ S,
          (((tuples S t).map (x :: ·)).filter (fun xs =>
            decide (total (t + 1) (fun k => v k * xs.getD k 0) + c = 0))).length ≤
            S.length ^ (t - 1) := by
        intro x _
        rw [List.filter_map, List.length_map]
        have hcongr : (tuples S t).filter ((fun xs =>
            decide (total (t + 1) (fun k => v k * xs.getD k 0) + c = 0)) ∘ (x :: ·)) =
            (tuples S t).filter (fun tl =>
              decide (total t (fun k => v (k + 1) * tl.getD k 0) + (v 0 * x + c) = 0)) := by
          apply List.filter_congr
          intro tl _
          dsimp only [Function.comp_def]
          rw [hsplit x tl]
          have heq : (v 0 * x + total t (fun k => v (k + 1) * tl.getD k 0) + c = 0) ↔
              (total t (fun k => v (k + 1) * tl.getD k 0) + (v 0 * x + c) = 0) := by
            constructor <;> (intro h; grind only)
          simp only [heq]
        rw [hcongr]
        exact ih (fun k => v (k + 1)) (v 0 * x + c) ⟨k0 - 1, hk_pred, hvk_pred⟩
      have hsum_cap : ∀ (A : List F) (f : F → Nat) (cap : Nat),
          (∀ x ∈ A, f x ≤ cap) → (A.map f).sum ≤ A.length * cap := by
        intro A f cap hf
        induction A with
        | nil => simp
        | cons a as iha =>
          simp only [List.map_cons, List.sum_cons, List.length_cons, Nat.succ_mul]
          have h1 := hf a (List.Mem.head as)
          have h2 := iha (fun y hy => hf y (List.Mem.tail a hy))
          omega
      have hpow_t : S.length * (S.length ^ (t - 1)) = S.length ^ t := by
        have ht_pos : 1 ≤ t := by omega
        have hs : (t - 1).succ = t := by omega
        rw [Nat.mul_comm, ← Nat.pow_succ, hs]
      calc (S.map (fun x =>
              (((tuples S t).map (x :: ·)).filter (fun xs =>
                decide (total (t + 1) (fun k => v k * xs.getD k 0) + c = 0))).length)).sum
          ≤ S.length * (S.length ^ (t - 1)) := hsum_cap S _ _ hmap_le
        _ = S.length ^ t := hpow_t

theorem domain_linear_zero_count_le {F : Type} [CommRing F] [DecidableEq F] [Domain F]
    (S : List F) (nd : S.Nodup) (τ : Nat) (v : Nat → F)
    (hNz : ∃ k0, k0 < τ ∧ v k0 ≠ 0) :
    ((tuples S τ).filter (fun xs =>
      decide (total τ (fun k => v k * xs.getD k 0) = 0))).length ≤ S.length ^ (τ - 1) := by
  have h := domain_affine_zero_count_le S nd τ v 0 hNz
  have hfc : (tuples S τ).filter (fun xs => decide (total τ (fun k => v k * xs.getD k 0) = 0)) =
      (tuples S τ).filter (fun xs => decide (total τ (fun k => v k * xs.getD k 0) + 0 = 0)) := by
    apply List.filter_congr; intro xs _; simp [Semiring.add_zero]
  rw [hfc]; exact h

/-- Bilinear form `λ^T E μ` over any `CommRing F`. -/
def quadFormField {F : Type} [CommRing F] (τ : Nat) (E : Nat → Nat → F) (lam mu : Nat → F) : F :=
  total τ (fun j => lam j * total τ (fun k => E j k * mu k))

/-- **Bilinear Zero Count Over Any `Domain F` (`domain_bilinear_zero_count_le`)**:
    For any duplicate-free finite subset `S ⊆ F` (`|S| > 0`) and any nonzero `τ × τ` matrix `E`
    over `Domain F` (`∃ j0 < τ, ∃ k0 < τ, E j0 k0 ≠ 0`), at most `2 * |S|^{2τ - 1}` of `|S|^{2τ}`
    pairs `(λ, μ) ∈ S^τ × S^τ` satisfy `λ^T E μ = 0` (`Frac` fraction `≤ 2 / |S|`). -/
theorem domain_bilinear_zero_count_le {F : Type} [CommRing F] [DecidableEq F] [Domain F]
    (S : List F) (nd : S.Nodup) (pos : 0 < S.length) (τ : Nat) (E : Nat → Nat → F)
    (hNz : ∃ j0, j0 < τ ∧ ∃ k0, k0 < τ ∧ E j0 k0 ≠ 0) :
    let pairs := (tuples S τ).flatMap (fun lam =>
      (tuples S τ).filter (fun mu =>
        decide (quadFormField τ E (fun j => lam.getD j 0) (fun k => mu.getD k 0) = 0)))
    pairs.length ≤ 2 * S.length ^ (2 * τ - 1) ∧
    Frac.ofDiv pairs.length (S.length ^ (2 * τ)) ≤ Frac.ofDiv 2 S.length := by
  intro pairs
  obtain ⟨j0, hj0, k0, hk0, hEjk⟩ := hNz
  have hτ_pos : 1 ≤ τ := by omega
  let rowComb : List F → Nat → F := fun lam k => total τ (fun j => E j k * lam.getD j 0)
  have hqf_swap : ∀ (lam mu : List F),
      quadFormField τ E (fun j => lam.getD j 0) (fun k => mu.getD k 0) =
      total τ (fun k => rowComb lam k * mu.getD k 0) := by
    intro lam mu
    unfold quadFormField rowComb
    have hdist : ∀ (n : Nat) (c : F) (g : Nat → F),
        c * total n g = total n (fun k => c * g k) := by
      intro n c g; induction n with
      | zero => simp [total, Semiring.mul_zero]
      | succ n ihn => simp only [total]; rw [← ihn]; grind only
    have hcomm_tot : ∀ (n m : Nat) (H : Nat → Nat → F),
        total n (fun j => total m (fun k => H j k)) =
        total m (fun k => total n (fun j => H j k)) := by
      intro n m H; induction n with
      | zero =>
        have hz : ∀ r, total r (fun _ => (0 : F)) = 0 := by
          intro r; induction r with | zero => rfl | succ r ihr => simp [total, ihr, Semiring.add_zero]
        simp [total, hz]
      | succ n ihn =>
        simp only [total, ihn]
        have hadd_tot : ∀ (r : Nat) (A B : Nat → F),
            total r A + total r B = total r (fun k => A k + B k) := by
          intro r A B; induction r with
          | zero => simp [total, Semiring.add_zero]
          | succ r ihr => simp only [total, ← ihr]; grind only
        rw [hadd_tot]
    have h1 : total τ (fun j => lam.getD j 0 * total τ (fun k => E j k * mu.getD k 0)) =
        total τ (fun j => total τ (fun k => (E j k * lam.getD j 0) * mu.getD k 0)) := by
      have haux : ∀ n, total n (fun j => lam.getD j 0 * total τ (fun k => E j k * mu.getD k 0)) =
          total n (fun j => total τ (fun k => (E j k * lam.getD j 0) * mu.getD k 0)) := by
        intro n; induction n with
        | zero => rfl
        | succ n ihn =>
          simp only [total]
          rw [ihn, hdist]
          congr 1
          have h2 : ∀ m, total m (fun k => lam.getD n 0 * (E n k * mu.getD k 0)) =
              total m (fun k => E n k * lam.getD n 0 * mu.getD k 0) := by
            intro m; induction m with
            | zero => rfl
            | succ m ihm => simp only [total, ihm]; grind only
          exact h2 τ
      exact haux τ
    rw [h1, hcomm_tot]
    have h3 : ∀ m, total m (fun k => total τ (fun j => E j k * lam.getD j 0 * mu.getD k 0)) =
        total m (fun k => total τ (fun j => E j k * lam.getD j 0) * mu.getD k 0) := by
      intro m; induction m with
      | zero => rfl
      | succ m ihm =>
        simp only [total, ihm]
        congr 1
        have h4 : total τ (fun j => E j m * lam.getD j 0) * mu.getD m 0 =
            mu.getD m 0 * total τ (fun j => E j m * lam.getD j 0) := by grind only
        rw [h4, hdist]
        have h5 : ∀ n, total n (fun j => E j m * lam.getD j 0 * mu.getD m 0) =
            total n (fun j => mu.getD m 0 * (E j m * lam.getD j 0)) := by
          intro n; induction n with
          | zero => rfl
          | succ n ihn => simp only [total, ihn]; grind only
        exact h5 τ
    exact h3 τ
  let badLam : List F → Bool := fun lam => decide (rowComb lam k0 = 0)
  let cost : List F → Nat := fun lam =>
    ((tuples S τ).filter (fun mu =>
      decide (quadFormField τ E (fun j => lam.getD j 0) (fun k => mu.getD k 0) = 0))).length
  have hcap : ∀ lam : List F, cost lam ≤ if badLam lam then S.length ^ τ else S.length ^ (τ - 1) := by
    intro lam
    dsimp only [cost, badLam]
    split
    · calc ((tuples S τ).filter _).length
          ≤ (tuples S τ).length := List.length_filter_le _ _
        _ = S.length ^ τ := tuples_size S τ
    · next hnb =>
      have hnz_k0 : rowComb lam k0 ≠ 0 := fun h => hnb (decide_eq_true h)
      have hfc : (tuples S τ).filter (fun mu =>
          decide (quadFormField τ E (fun j => lam.getD j 0) (fun k => mu.getD k 0) = 0)) =
          (tuples S τ).filter (fun mu =>
            decide (total τ (fun k => rowComb lam k * mu.getD k 0) = 0)) := by
        apply List.filter_congr; intro mu _; rw [hqf_swap]
      rw [hfc]
      exact domain_linear_zero_count_le S nd τ (rowComb lam) ⟨k0, hk0, hnz_k0⟩
  have hBadLamCount : ((tuples S τ).filter badLam).length ≤ S.length ^ (τ - 1) :=
    domain_linear_zero_count_le S nd τ (fun j => E j k0) ⟨j0, hj0, hEjk⟩
  have hpairs_len : pairs.length = ((tuples S τ).map cost).sum := by
    dsimp only [pairs, cost]
    rw [List.length_flatMap]
  have hCountBound : pairs.length ≤ 2 * S.length ^ (2 * τ - 1) := by
    rw [hpairs_len]
    apply Nat.le_trans (sum_cap (tuples S τ) cost badLam (S.length ^ τ) (S.length ^ (τ - 1)) hcap)
    rw [tuples_size S τ]
    have h1 : ((tuples S τ).filter badLam).length * (S.length ^ τ) ≤
        (S.length ^ (τ - 1)) * (S.length ^ τ) := Nat.mul_le_mul_right _ hBadLamCount
    have hpow : (S.length ^ (τ - 1)) * (S.length ^ τ) = S.length ^ (2 * τ - 1) := by
      rw [← Nat.pow_add]
      have : (τ - 1) + τ = 2 * τ - 1 := by omega
      rw [this]
    have hpow2 : (S.length ^ τ) * (S.length ^ (τ - 1)) = S.length ^ (2 * τ - 1) := by
      rw [Nat.mul_comm, hpow]
    omega
  refine ⟨hCountBound, ?_⟩
  have hd_pos : 0 < S.length ^ (2 * τ) := Nat.pow_pos pos
  simp only [Frac.ofDiv, hd_pos, pos, ↓reduceDIte, Frac.le_def]
  calc pairs.length * S.length
      ≤ (2 * S.length ^ (2 * τ - 1)) * S.length := Nat.mul_le_mul_right _ hCountBound
    _ = 2 * (S.length ^ (2 * τ - 1) * S.length) := by ac_rfl
    _ = 2 * S.length ^ (2 * τ) := by
        rw [← Nat.pow_succ]
        have : (2 * τ - 1).succ = 2 * τ := by omega
        rw [this]

end Spliff

namespace Spliff.Leaf
open Lean.Grind PositiveConeGram.SchwartzZippel PositiveConeGram.Extraction
open PositiveConeGram.Composition
attribute [local instance] Ring.intCast
set_option maxHeartbeats 2000000

/-- Per-column public-offset & public-output-port Leaf Sumcheck Instance (`PerColInstance`),
    unifying `(V6)` linear tie, `(V7)` quadratic Gram tie via **`Fp3` field mixers `λ, μ ∈ S_mix^τ`**
    (after entrywise `2 * |E_{j,k}| < p` lift), and `(V8)` output-port ties into one closed system! -/
structure PerColInstance where
  M : Nat
  K : Nat
  τ : Nat
  m : Nat
  nPub : Nat
  L : Mat
  c_col : Nat → Vec
  L_pub : Mat
  pubTarget : Nat → Vec
  α : Mat
  Z : Mat
  G : Mat

namespace PerColInstance

def V (d : PerColInstance) : Mat :=
  foldedPerColAffineWire d.M d.K d.L d.c_col d.α d.Z

def target (d : PerColInstance) : Mat :=
  fun j k => sumR d.K (fun x => sumR d.K (fun y => d.α x j * (d.G x y * d.α y k)))

def residual (d : PerColInstance) : Mat :=
  fun j k => ip (2^d.m) (d.V j) (d.V k) - d.target j k

def embedMat (d : PerColInstance) : Nat → Nat → Fp3 :=
  fun j k => embed (d.residual j k)

/-- Worst-case entrywise upper bound on `|E_{j,k}| = |⟨V'_j, V'_k⟩ - (α^T G α)_{j,k}|` derived directly
    from `(V2)` (`|G_{x,y}| ≤ bG`), `(V3)` (`|V'_{j,i}| ≤ bV`), and `ValidAlpha` (`|α_{x,j}| ≤ bAlpha`)
    **before** any `Fp3` mixer contraction. -/
def residualEntryBound (d : PerColInstance) (bV bG bAlpha : Nat) : Nat :=
  2^d.m * bV * bV + d.K * d.K * bAlpha * bAlpha * bG

theorem residual_entry_bound_of_V2_V3 (d : PerColInstance) (bV bG bAlpha : Nat)
    (hV : ∀ j, j < d.τ → ∀ i, i < 2^d.m → (d.V j i).natAbs ≤ bV)
    (hG : ∀ x, x < d.K → ∀ y, y < d.K → (d.G x y).natAbs ≤ bG)
    (hA : ∀ x, x < d.K → ∀ j, j < d.τ → (d.α x j).natAbs ≤ bAlpha) :
    ∀ j, j < d.τ → ∀ k, k < d.τ →
      (d.residual j k).natAbs ≤ d.residualEntryBound bV bG bAlpha := by
  intro j hj k hk
  unfold residual residualEntryBound target
  have h1 : (ip (2^d.m) (d.V j) (d.V k)).natAbs ≤ 2^d.m * (bV * bV) := by
    apply Split.sum_abs
    intro i hi
    dsimp only
    rw [Int.natAbs_mul]
    exact Nat.mul_le_mul (hV j hj i hi) (hV k hk i hi)
  have h2 : (sumR d.K (fun x => sumR d.K (fun y => d.α x j * (d.G x y * d.α y k)))).natAbs ≤
      d.K * (d.K * (bAlpha * (bG * bAlpha))) := by
    apply Split.sum_abs
    intro x hx
    apply Split.sum_abs
    intro y hy
    dsimp only
    rw [Int.natAbs_mul, Int.natAbs_mul]
    exact Nat.mul_le_mul (hA x hx j hj) (Nat.mul_le_mul (hG x hx y hy) (hA y hy k hk))
  have hsub : (ip (2^d.m) (d.V j) (d.V k) -
      sumR d.K (fun x => sumR d.K (fun y => d.α x j * (d.G x y * d.α y k)))).natAbs ≤
      (ip (2^d.m) (d.V j) (d.V k)).natAbs +
      (sumR d.K (fun x => sumR d.K (fun y => d.α x j * (d.G x y * d.α y k)))).natAbs := by
    have := Int.natAbs_add_le (ip (2^d.m) (d.V j) (d.V k))
      (-sumR d.K (fun x => sumR d.K (fun y => d.α x j * (d.G x y * d.α y k))))
    rw [Int.natAbs_neg] at this
    exact this
  have hmul1 : 2^d.m * (bV * bV) = 2^d.m * bV * bV := by ac_rfl
  have hmul2 : d.K * (d.K * (bAlpha * (bG * bAlpha))) = d.K * d.K * bAlpha * bAlpha * bG := by ac_rfl
  omega

/-- Kernel-certified no-wraparound at SHA-256 scale (`2^21` padded rows, `K = 256`, `|V'| ≤ 32512`,
    `|G| ≤ 2^21`, `|α| ≤ 127`): `2 * residualEntryBound < p = 2^61 - 1` holds with >7 bits of
    headroom BEFORE `Fp3` mixing (whereas contracting over `ℤ` first overflowed `p` even at `B_A = 1`!). -/
theorem sha256_entrywise_residual_no_wrap :
    2 * ((2^21) * 32512 * 32512 + 256 * 256 * 127 * 127 * (2^21)) < p := by
  decide +kernel

/-- Field-mixed folded wire table `∑_{j < τ} λ_j V'_{j, i} ∈ Fp3` (`λ ∈ Fp3^τ`). -/
def tableFp3 (d : PerColInstance) (lam : Nat → Fp3) (i : Nat) : Fp3 :=
  total d.τ (fun j => lam j * embed (d.V j i))

/-- Exact per-column transpose linear functional identity over `ℤ`:
    `⟨e, L Z_j + ∑_x c_x α_{x,j}⟩ = ⟨L^T e, Z_j⟩ + ∑_x α_{x,j} ⟨e, c_x⟩`. -/
theorem perCol_transpose_tie_over_Z (d : PerColInstance) (N : Nat) (e : Vec) (j : Nat) :
    ip N e (d.V j) =
      ip d.M (transposeApply N d.L e) (d.Z j) +
      sumR d.K (fun x => d.α x j * ip N e (d.c_col x)) := by
  unfold V foldedPerColAffineWire transposeApply ip
  dsimp only
  have hcomm : ∀ (a b : Nat) (f : Nat → Nat → Int),
      sumR a (fun r => sumR b (fun i => f r i)) = sumR b (fun i => sumR a (fun r => f r i)) := by
    intro a b f; induction a with
    | zero =>
      have hz : ∀ k, sumR k (fun _ => (0 : Int)) = 0 := by
        intro k; induction k with | zero => rfl | succ k ih => simp [sumR, ih]
      simp [sumR, hz]
    | succ a iha => simp only [sumR, iha, sumR_add_ext]
  calc sumR N (fun r => e r * (sumR d.M (fun i => d.L r i * d.Z j i) +
          sumR d.K (fun x => d.c_col x r * d.α x j)))
      = sumR N (fun r => e r * sumR d.M (fun i => d.L r i * d.Z j i)) +
        sumR N (fun r => e r * sumR d.K (fun x => d.c_col x r * d.α x j)) := by
          rw [← sumR_add_ext]; apply sumR_congr_ext; intro r _; rw [Int.mul_add]
    _ = sumR d.M (fun i => sumR N (fun r => d.L r i * e r) * d.Z j i) +
        sumR d.K (fun x => d.α x j * sumR N (fun r => e r * d.c_col x r)) := by
          congr 1
          · calc sumR N (fun r => e r * sumR d.M (fun i => d.L r i * d.Z j i))
                = sumR N (fun r => sumR d.M (fun i => (d.L r i * e r) * d.Z j i)) := by
                    apply sumR_congr_ext; intro r _; rw [← sumR_mul_left_ext]
                    apply sumR_congr_ext; intro i _; ac_rfl
              _ = sumR d.M (fun i => sumR N (fun r => (d.L r i * e r) * d.Z j i)) := hcomm N d.M _
              _ = sumR d.M (fun i => sumR N (fun r => d.L r i * e r) * d.Z j i) := by
                    apply sumR_congr_ext; intro i _; rw [← sumR_mul_right_ext]
          · calc sumR N (fun r => e r * sumR d.K (fun x => d.c_col x r * d.α x j))
                = sumR N (fun r => sumR d.K (fun x => d.α x j * (e r * d.c_col x r))) := by
                    apply sumR_congr_ext; intro r _; rw [← sumR_mul_left_ext]
                    apply sumR_congr_ext; intro x _; ac_rfl
              _ = sumR d.K (fun x => sumR N (fun r => d.α x j * (e r * d.c_col x r))) := hcomm N d.K _
              _ = sumR d.K (fun x => d.α x j * sumR N (fun r => e r * d.c_col x r)) := by
                    apply sumR_congr_ext; intro x _; exact sumR_mul_left_ext N _ _

/-- `Fp3` terminal evaluation of `d.tableFp3 lam` at `rs : List Fp3` via transpose tie. -/
def linearClaimFp3 (d : PerColInstance) (lam : Nat → Fp3) (rs : List Fp3) : Fp3 :=
  total d.τ (fun j =>
    lam j * pack (fun k =>
      let w := weights rs k
      ip d.M (transposeApply (2^rs.length) d.L w) (d.Z j) +
      sumR d.K (fun x => d.α x j * ip (2^rs.length) w (d.c_col x))))

theorem terminalFp3 (d : PerColInstance) (lam : Nat → Fp3) (rs : List Fp3) :
    mle (d.tableFp3 lam) rs = d.linearClaimFp3 lam rs := by
  unfold tableFp3 linearClaimFp3
  rw [expand_mle]
  have hcomm_tot : ∀ (n m : Nat) (H : Nat → Nat → Fp3),
      total n (fun i => total m (fun j => H i j)) =
      total m (fun j => total n (fun i => H i j)) := by
    intro n m H; induction n with
    | zero =>
      have hz : ∀ r, total r (fun _ => (0 : Fp3)) = 0 := by
        intro r; induction r with | zero => rfl | succ r ihr => simp [total, ihr, Semiring.add_zero]
      simp [total, hz]
    | succ n ihn =>
      simp only [total, ihn]
      have hadd : ∀ (r : Nat) (A B : Nat → Fp3),
          total r A + total r B = total r (fun j => A j + B j) := by
        intro r A B; induction r with
        | zero => simp [total, Semiring.add_zero]
        | succ r ihr => simp only [total, ← ihr]; grind only
      rw [hadd]
  have hdist : ∀ (n : Nat) (c : Fp3) (g : Nat → Fp3),
      c * total n g = total n (fun j => c * g j) := by
    intro n c g; induction n with
    | zero => simp [total, Semiring.mul_zero]
    | succ n ihn => simp only [total]; rw [← ihn]; grind only
  have h1 : total (2^rs.length) (fun i => weight rs i * total d.τ (fun j => lam j * embed (d.V j i))) =
      total (2^rs.length) (fun i => total d.τ (fun j => lam j * (weight rs i * embed (d.V j i)))) := by
    have haux : ∀ n, total n (fun i => weight rs i * total d.τ (fun j => lam j * embed (d.V j i))) =
        total n (fun i => total d.τ (fun j => lam j * (weight rs i * embed (d.V j i)))) := by
      intro n; induction n with
      | zero => rfl
      | succ n ihn =>
        simp only [total]; rw [ihn, hdist]
        congr 1
        have h2 : ∀ t, total t (fun j => weight rs n * (lam j * embed (d.V j n))) =
            total t (fun j => lam j * (weight rs n * embed (d.V j n))) := by
          intro t; induction t with | zero => rfl | succ t iht => simp only [total, iht]; grind only
        exact h2 d.τ
    exact haux (2^rs.length)
  rw [h1, hcomm_tot]
  have h3 : ∀ t, total t (fun j => total (2^rs.length) (fun i => lam j * (weight rs i * embed (d.V j i)))) =
      total t (fun j => lam j * pack (fun k =>
        ip d.M (transposeApply (2^rs.length) d.L (weights rs k)) (d.Z j) +
        sumR d.K (fun x => d.α x j * ip (2^rs.length) (weights rs k) (d.c_col x)))) := by
    intro t; induction t with
    | zero => rfl
    | succ t iht =>
      simp only [total, iht]
      congr 1
      rw [← hdist, total_linear]
      congr 1; apply congrArg pack; funext k
      exact d.perCol_transpose_tie_over_Z (2^rs.length) (weights rs k) t
  exact h3 d.τ

def claimFp3 (d : PerColInstance) (lam mu : Nat → Fp3) : Fp3 :=
  quadFormField d.τ (fun j k => embed (d.target j k)) lam mu

theorem contraction_identity_Fp3 (d : PerColInstance) (lam mu : Nat → Fp3) :
    quadFormField d.τ d.embedMat lam mu =
      inner d.m (d.tableFp3 lam) (d.tableFp3 mu) - d.claimFp3 lam mu := by
  unfold claimFp3 quadFormField embedMat inner tableFp3
  have hdist_l : ∀ (n : Nat) (c : Fp3) (g : Nat → Fp3),
      c * total n g = total n (fun k => c * g k) := by
    intro n c g; induction n with
    | zero => simp [total, Semiring.mul_zero]
    | succ n ihn => simp only [total]; rw [← ihn]; grind only
  have hdist_r : ∀ (n : Nat) (c : Fp3) (g : Nat → Fp3),
      total n g * c = total n (fun k => g k * c) := by
    intro n c g; induction n with
    | zero => simp [total, Semiring.zero_mul]
    | succ n ihn => simp only [total]; rw [← ihn]; grind only
  have hcomm_tot : ∀ (n m : Nat) (H : Nat → Nat → Fp3),
      total n (fun i => total m (fun j => H i j)) =
      total m (fun j => total n (fun i => H i j)) := by
    intro n m H; induction n with
    | zero =>
      have hz : ∀ r, total r (fun _ => (0 : Fp3)) = 0 := by
        intro r; induction r with | zero => rfl | succ r ihr => simp [total, ihr, Semiring.add_zero]
      simp [total, hz]
    | succ n ihn =>
      simp only [total, ihn]
      have hadd : ∀ (r : Nat) (A B : Nat → Fp3),
          total r A + total r B = total r (fun j => A j + B j) := by
        intro r A B; induction r with
        | zero => simp [total, Semiring.add_zero]
        | succ r ihr => simp only [total, ← ihr]; grind only
      rw [hadd]
  have hsub_tot : ∀ (n : Nat) (A B : Nat → Fp3),
      total n (fun j => A j - B j) = total n A - total n B := by
    intro n A B; induction n with
    | zero => simp [total]; grind only
    | succ n ihn => simp only [total, ihn]; grind only
  -- Expand `inner`:
  have hinner : total (2^d.m) (fun i =>
      total d.τ (fun j => lam j * embed (d.V j i)) *
      total d.τ (fun k => mu k * embed (d.V k i))) =
      total d.τ (fun j => lam j * total d.τ (fun k => embed (ip (2^d.m) (d.V j) (d.V k)) * mu k)) := by
    have s1 : ∀ n, total n (fun i =>
        total d.τ (fun j => lam j * embed (d.V j i)) *
        total d.τ (fun k => mu k * embed (d.V k i))) =
        total n (fun i => total d.τ (fun j => total d.τ (fun k =>
          lam j * ((embed (d.V j i) * embed (d.V k i)) * mu k)))) := by
      intro n; induction n with
      | zero => rfl
      | succ n ihn =>
        simp only [total]; rw [ihn]; congr 1
        rw [hdist_r]
        have s2 : ∀ t, total t (fun j => lam j * embed (d.V j n) * total d.τ (fun k => mu k * embed (d.V k n))) =
            total t (fun j => total d.τ (fun k => lam j * ((embed (d.V j n) * embed (d.V k n)) * mu k))) := by
          intro t; induction t with
          | zero => rfl
          | succ t iht =>
            simp only [total]; rw [iht, hdist_l]; congr 1
            have s3 : ∀ u, total u (fun k => lam t * embed (d.V t n) * (mu k * embed (d.V k n))) =
                total u (fun k => lam t * ((embed (d.V t n) * embed (d.V k n)) * mu k)) := by
              intro u; induction u with | zero => rfl | succ u ihu => simp only [total, ihu]; grind only
            exact s3 d.τ
        exact s2 d.τ
    rw [s1 (2^d.m), hcomm_tot (2^d.m) d.τ]
    have s4 : ∀ t, total t (fun j => total (2^d.m) (fun i => total d.τ (fun k =>
        lam j * ((embed (d.V j i) * embed (d.V k i)) * mu k)))) =
        total t (fun j => lam j * total d.τ (fun k => embed (ip (2^d.m) (d.V j) (d.V k)) * mu k)) := by
      intro t; induction t with
      | zero => rfl
      | succ t iht =>
        simp only [total, iht]; congr 1
        rw [hcomm_tot (2^d.m) d.τ, hdist_l]
        have s5 : ∀ u, total u (fun k => total (2^d.m) (fun i =>
            lam t * ((embed (d.V t i) * embed (d.V k i)) * mu k))) =
            total u (fun k => lam t * (embed (ip (2^d.m) (d.V t) (d.V k)) * mu k)) := by
          intro u; induction u with
          | zero => rfl
          | succ u ihu =>
            simp only [total, ihu]; congr 1
            rw [← hdist_l, ← hdist_r, Instance.inner_int]
        exact s5 d.τ
    exact s4 d.τ
  rw [hinner, ← hsub_tot]
  have s6 : ∀ t, total t (fun j => lam j * total d.τ (fun k => embed (d.residual j k) * mu k)) =
      total t (fun j =>
        lam j * total d.τ (fun k => embed (ip (2^d.m) (d.V j) (d.V k)) * mu k) -
        lam j * total d.τ (fun k => embed (d.target j k) * mu k)) := by
    intro t; induction t with
    | zero => rfl
    | succ t iht =>
      simp only [total, iht]; congr 1
      have hsub_m : lam t * total d.τ (fun k => embed (ip (2^d.m) (d.V t) (d.V k)) * mu k) -
          lam t * total d.τ (fun k => embed (d.target t k) * mu k) =
          lam t * (total d.τ (fun k => embed (ip (2^d.m) (d.V t) (d.V k)) * mu k) -
                   total d.τ (fun k => embed (d.target t k) * mu k)) := by grind only
      rw [hsub_m, ← hsub_tot]; congr 1
      have s7 : ∀ u, total u (fun k => embed (d.residual t k) * mu k) =
          total u (fun k => embed (ip (2^d.m) (d.V t) (d.V k)) * mu k - embed (d.target t k) * mu k) := by
        intro u; induction u with
        | zero => rfl
        | succ u ihu =>
          simp only [total, ihu]; congr 1
          unfold residual embed; rw [Ring.intCast_sub]; grind only
      exact s7 d.τ
  exact s6 d.τ

/-- Executable verifier for `(V6)` linear tie + `(V8)` output ports + `Fp3`-mixed `(V7)` leaf sumcheck! -/
def checkV6AndPorts (d : PerColInstance) : Bool :=
  allBelow d.τ (fun j =>
    decide (sumR (2^d.m) (fun r => d.V j r) = sumR d.K (fun x => d.G x x * d.α x j))) &&
  allBelow d.nPub (fun p_idx => allBelow d.τ (fun j =>
    decide (ip d.M (d.L_pub p_idx) (d.Z j) = sumR d.K (fun x => d.pubTarget x p_idx * d.α x j))))

def verifyFp3 (d : PerColInstance) (lam mu : Nat → Fp3) (P : Strategy Fp3) (rs : List Fp3) : Bool :=
  d.checkV6AndPorts &&
  verifyQuadSumcheck (d.claimFp3 lam mu) P (d.linearClaimFp3 lam rs) (d.linearClaimFp3 mu rs) rs

/-- Joint accepting triple count over `(λ, μ, rs) ∈ S_mix^τ × S_mix^τ × S_sc^m` where the adaptive
    sumcheck strategy `P lam mu` may depend on the revealed field mixers `(λ, μ)`. -/
def countJointLeafAcceptFp3 (d : PerColInstance) (S_mix S_sc : List Fp3)
    (P : (Nat → Fp3) → (Nat → Fp3) → Strategy Fp3) : Nat :=
  (((tuples S_mix d.τ).flatMap fun lam =>
    (tuples S_mix d.τ).map fun mu =>
      let lf : Nat → Fp3 := fun j => lam.getD j 0
      let mf : Nat → Fp3 := fun k => mu.getD k 0
      ((tuples S_sc d.m).filter (d.verifyFp3 lf mf (P lf mf))).length)).sum

/-- **Closed Single-Count `Fp3`-Mixed Leaf Soundness (`leaf_closure_Fp3`)**:
    Fixes `[P0-2]` & Fable `P0 #4, P1 #17, #21`:
    1. Derives entrywise `|E_{j,k}| ≤ residualEntryBound` directly from `(V2)/(V3)/ValidAlpha`
       **before** mixing, and lifts `E ≠ 0` over `ℤ` to `embedMat ≠ 0` over `Fp3` under
       `2 * residualEntryBound < p` (which holds with >7 bits of headroom at SHA-256 scale!).
    2. Contracts in `Fp3` via field mixers `λ, μ ∈ S_mix^τ ⊆ Fp3^τ` (never over `ℤ`!).
    3. Enforces `(V6)` linear tie and `(V8)` output ports (`checkV6AndPorts = true`) and combines
       both mixer and sumcheck failure events into **one single closed count and `Frac` bound**
       over `(λ, μ, rs) ∈ S_mix^{2τ} × S_sc^m`:
       if `(V6)` fails, `(V8)` fails, OR `E = (V')^T V' - α^T G α ≠ 0` over `ℤ`, the joint accepting
       count is at most `2 * |S_mix|^{2τ - 1} * |S_sc|^m + |S_mix|^{2τ} * (2 m |S_sc|^{m - 1})`,
       so the joint acceptance fraction is at most `2 / |S_mix| + 2m / |S_sc|`! -/
theorem leaf_closure_Fp3 (d : PerColInstance) (bV bG bAlpha : Nat)
    (hV : ∀ j, j < d.τ → ∀ i, i < 2^d.m → (d.V j i).natAbs ≤ bV)
    (hG : ∀ x, x < d.K → ∀ y, y < d.K → (d.G x y).natAbs ≤ bG)
    (hA : ∀ x, x < d.K → ∀ j, j < d.τ → (d.α x j).natAbs ≤ bAlpha)
    (hNoWrap : 2 * d.residualEntryBound bV bG bAlpha < p)
    (hInvalid : d.checkV6AndPorts = false ∨ (∃ j, j < d.τ ∧ ∃ k, k < d.τ ∧ d.residual j k ≠ 0))
    (S_mix S_sc : List Fp3) (hndM : S_mix.Nodup) (hposM : 0 < S_mix.length)
    (hndS : S_sc.Nodup) (hposS : 0 < S_sc.length)
    (P : (Nat → Fp3) → (Nat → Fp3) → Strategy Fp3) :
    let totalSpace := S_mix.length ^ (2 * d.τ) * S_sc.length ^ d.m
    let errCount := 2 * S_mix.length ^ (2 * d.τ - 1) * S_sc.length ^ d.m +
                    S_mix.length ^ (2 * d.τ) * (2 * d.m * S_sc.length ^ (d.m - 1))
    d.countJointLeafAcceptFp3 S_mix S_sc P ≤ errCount ∧
    Frac.ofDiv (d.countJointLeafAcceptFp3 S_mix S_sc P) totalSpace ≤
      Frac.ofDiv 2 S_mix.length + Frac.ofDiv (2 * d.m) S_sc.length := by
  intro totalSpace errCount
  have hDich : d.countJointLeafAcceptFp3 S_mix S_sc P = 0 ∨
      (1 ≤ d.τ ∧ d.countJointLeafAcceptFp3 S_mix S_sc P ≤ errCount) := by
    rcases hInvalid with hV68False | ⟨j0, hj0, k0, hk0, hResNz⟩
    · -- `(V6)` or `(V8)` fails: `verifyFp3` rejects EVERY `(λ, μ, rs)` (`0` accepting triples)!
      left
      unfold countJointLeafAcceptFp3
      have hfilt0 : ∀ (lf mf : Nat → Fp3),
          ((tuples S_sc d.m).filter (d.verifyFp3 lf mf (P lf mf))).length = 0 := by
        intro lf mf
        have hf : ∀ (L : List (List Fp3)), L.filter (fun _ => false) = [] := by
          intro L; induction L <;> simp_all
        have hcongr : (tuples S_sc d.m).filter (d.verifyFp3 lf mf (P lf mf)) =
            (tuples S_sc d.m).filter (fun _ => false) := by
          apply List.filter_congr; intro rs _
          unfold verifyFp3; rw [hV68False]; rfl
        rw [hcongr, hf]; rfl
      have hsum0 : ∀ (A : List (List Fp3)),
          ((A.flatMap fun lam => (tuples S_mix d.τ).map fun mu =>
            let lf : Nat → Fp3 := fun j => lam.getD j 0
            let mf : Nat → Fp3 := fun k => mu.getD k 0
            ((tuples S_sc d.m).filter (d.verifyFp3 lf mf (P lf mf))).length)).sum = 0 := by
        intro A; induction A with
        | nil => rfl
        | cons lam lams ihl =>
          rw [List.flatMap_cons, List.sum_append, ihl, Nat.add_zero]
          have hm0 : ∀ (B : List (List Fp3)),
              ((B.map fun mu =>
                let lf : Nat → Fp3 := fun j => lam.getD j 0
                let mf : Nat → Fp3 := fun k => mu.getD k 0
                ((tuples S_sc d.m).filter (d.verifyFp3 lf mf (P lf mf))).length)).sum = 0 := by
            intro B; induction B with
            | nil => rfl
            | cons mu mus ihm =>
              rw [List.map_cons, List.sum_cons, hfilt0, Nat.zero_add, ihm]
          exact hm0 (tuples S_mix d.τ)
      exact hsum0 (tuples S_mix d.τ)
    · -- `d.residual j0 k0 ≠ 0`: lift to `d.embedMat j0 k0 ≠ 0` in `Fp3` using `hNoWrap`!
      right
      refine ⟨by omega, ?_⟩
      have hBnd := d.residual_entry_bound_of_V2_V3 bV bG bAlpha hV hG hA j0 hj0 k0 hk0
      have hSmallEntry : 2 * (d.residual j0 k0).natAbs < p :=
        Nat.lt_of_le_of_lt (Nat.mul_le_mul_left 2 hBnd) hNoWrap
      have hEmbedNz : d.embedMat j0 k0 ≠ 0 := by
        intro h0
        exact hResNz (mod_p_lift (d.residual j0 k0) hSmallEntry h0)
      have hBilin := domain_bilinear_zero_count_le S_mix hndM hposM d.τ d.embedMat
        ⟨j0, hj0, k0, hk0, hEmbedNz⟩
      -- Flatten pairs `(lam, mu) ∈ allPairs` of length `|S_mix|^{2τ}`:
      let allPairs := (tuples S_mix d.τ).flatMap (fun lam => (tuples S_mix d.τ).map (fun mu => (lam, mu)))
      have hallPairs_len : allPairs.length = S_mix.length ^ (2 * d.τ) := by
        dsimp only [allPairs]
        rw [List.length_flatMap]
        have hconst : ∀ (A : List (List Fp3)),
            (A.map (fun lam => ((tuples S_mix d.τ).map (fun mu => (lam, mu))).length)).sum =
              A.length * S_mix.length ^ d.τ := by
          intro A; induction A with
          | nil => simp
          | cons _ as iha =>
            rw [List.map_cons, List.sum_cons, iha, List.length_map, tuples_size,
              List.length_cons, Nat.succ_mul]
            omega
        rw [hconst, tuples_size, ← Nat.pow_add, Nat.two_mul]
      let badPair : List Fp3 × List Fp3 → Bool := fun pr =>
        decide (quadFormField d.τ d.embedMat (fun j => pr.1.getD j 0) (fun k => pr.2.getD k 0) = 0)
      let pairCost : List Fp3 × List Fp3 → Nat := fun pr =>
        let lf : Nat → Fp3 := fun j => pr.1.getD j 0
        let mf : Nat → Fp3 := fun k => pr.2.getD k 0
        ((tuples S_sc d.m).filter (d.verifyFp3 lf mf (P lf mf))).length
      have hPairCap : ∀ pr : List Fp3 × List Fp3,
          pairCost pr ≤ if badPair pr then S_sc.length ^ d.m else 2 * d.m * S_sc.length ^ (d.m - 1) := by
        intro ⟨lam, mu⟩
        dsimp only [pairCost, badPair]
        let lf : Nat → Fp3 := fun j => lam.getD j 0
        let mf : Nat → Fp3 := fun k => mu.getD k 0
        split
        · calc ((tuples S_sc d.m).filter _).length
              ≤ (tuples S_sc d.m).length := List.length_filter_le _ _
            _ = S_sc.length ^ d.m := tuples_size S_sc d.m
        · next hnb =>
          have hqf_nz : quadFormField d.τ d.embedMat lf mf ≠ 0 :=
            fun h => hnb (decide_eq_true h)
          have hclaim_ne : d.claimFp3 lf mf ≠ inner d.m (d.tableFp3 lf) (d.tableFp3 mf) := by
            intro heq
            have hcid := d.contraction_identity_Fp3 lf mf
            rw [← heq] at hcid
            exact hqf_nz (by rw [hcid]; grind only)
          have hle_filter : ((tuples S_sc d.m).filter (d.verifyFp3 lf mf (P lf mf))).length ≤
              ((tuples S_sc d.m).filter (passes (d.claimFp3 lf mf) (P lf mf)
                (d.tableFp3 lf) (d.tableFp3 mf))).length := by
            have hsub_len : ∀ (L : List (List Fp3)) (p1 p2 : List Fp3 → Bool),
                (∀ x, p1 x = true → p2 x = true) → (L.filter p1).length ≤ (L.filter p2).length := by
              intro L p1 p2 himp; induction L with
              | nil => simp
              | cons r rs ihr =>
                cases hp1 : p1 r
                · cases hp2 : p2 r <;> simp [hp1, hp2] <;> omega
                · have hp2 : p2 r = true := himp r hp1
                  simp [hp1, hp2]; omega
            apply hsub_len
            intro rs hrs
            unfold verifyFp3 at hrs
            have hq := (Bool.and_eq_true_iff.mp hrs).2
            unfold passes
            rw [d.terminalFp3 lf rs, d.terminalFp3 mf rs]
            exact hq
          exact Nat.le_trans hle_filter
            (quadSumcheck_sound_count_le S_sc hndS hposS d.m (d.claimFp3 lf mf) (P lf mf)
              (d.tableFp3 lf) (d.tableFp3 mf) hclaim_ne)
      have hCountEq : d.countJointLeafAcceptFp3 S_mix S_sc P = (allPairs.map pairCost).sum := by
        unfold countJointLeafAcceptFp3
        dsimp only [allPairs, pairCost]
        have hfm : ∀ (A B : List (List Fp3)) (g : List Fp3 → List Fp3 → Nat),
            (A.flatMap fun a => B.map (g a)) =
            (A.flatMap fun a => B.map (fun b => (a, b))).map (fun pr => g pr.1 pr.2) := by
          intro A B g; induction A with
          | nil => rfl
          | cons a as iha => simp only [List.flatMap_cons, List.map_append, List.map_map, iha]; rfl
        rw [hfm]
      have hBadPairsLen : (allPairs.filter badPair).length ≤ 2 * S_mix.length ^ (2 * d.τ - 1) := by
        have hfeq : (allPairs.filter badPair).length =
            ((tuples S_mix d.τ).flatMap (fun lam =>
              (tuples S_mix d.τ).filter (fun mu =>
                decide (quadFormField d.τ d.embedMat (fun j => lam.getD j 0) (fun k => mu.getD k 0) = 0)))).length := by
          dsimp only [allPairs, badPair]
          have haux : ∀ (A B : List (List Fp3)) (Q : List Fp3 → List Fp3 → Bool),
              ((A.flatMap fun a => B.map (fun b => (a, b))).filter (fun pr => Q pr.1 pr.2)).length =
              (A.flatMap fun a => B.filter (fun b => Q a b)).length := by
            intro A B Q; induction A with
            | nil => rfl
            | cons a as iha =>
              simp only [List.flatMap_cons, List.filter_append, List.length_append, iha,
                List.filter_map, List.length_map]
              rfl
          exact haux (tuples S_mix d.τ) (tuples S_mix d.τ)
            (fun lam mu => decide (quadFormField d.τ d.embedMat (fun j => lam.getD j 0) (fun k => mu.getD k 0) = 0))
        rw [hfeq]; exact hBilin.1
      rw [hCountEq]
      apply Nat.le_trans (sum_cap allPairs pairCost badPair
        (S_sc.length ^ d.m) (2 * d.m * S_sc.length ^ (d.m - 1)) hPairCap)
      rw [hallPairs_len]
      exact Nat.add_le_add_right (Nat.mul_le_mul_right _ hBadPairsLen) _
  have hCountLe : d.countJointLeafAcceptFp3 S_mix S_sc P ≤ errCount := by
    rcases hDich with hZero | ⟨_, hle⟩
    · rw [hZero]; exact Nat.zero_le _
    · exact hle
  refine ⟨hCountLe, ?_⟩
  have hM2_pos : 0 < S_mix.length ^ (2 * d.τ) := Nat.pow_pos hposM
  have hSc_pos : 0 < S_sc.length ^ d.m := Nat.pow_pos hposS
  have hTot_pos : 0 < totalSpace := Nat.mul_pos hM2_pos hSc_pos
  simp only [Frac.ofDiv, hTot_pos, hposM, hposS, ↓reduceDIte, Frac.le_def]
  change d.countJointLeafAcceptFp3 S_mix S_sc P * (S_mix.length * S_sc.length) ≤
    (2 * S_sc.length + 2 * d.m * S_mix.length) * totalSpace
  rcases hDich with hZero | ⟨hτ_pos, hle⟩
  · rw [hZero, Nat.zero_mul]; exact Nat.zero_le _
  · have h1 : d.countJointLeafAcceptFp3 S_mix S_sc P * (S_mix.length * S_sc.length) ≤
        errCount * (S_mix.length * S_sc.length) := Nat.mul_le_mul_right _ hle
    have h2 : errCount * (S_mix.length * S_sc.length) ≤
        (2 * S_sc.length + 2 * d.m * S_mix.length) * totalSpace := by
      dsimp only [errCount, totalSpace]
      rw [Nat.add_mul, Nat.add_mul]
      apply Nat.add_le_add
      · have hs : (2 * d.τ - 1).succ = 2 * d.τ := by omega
        calc (2 * S_mix.length ^ (2 * d.τ - 1) * S_sc.length ^ d.m) * (S_mix.length * S_sc.length)
            = (2 * S_sc.length) * ((S_mix.length ^ (2 * d.τ - 1) * S_mix.length) * S_sc.length ^ d.m) := by ac_rfl
          _ = (2 * S_sc.length) * (S_mix.length ^ (2 * d.τ) * S_sc.length ^ d.m) := by
              rw [← Nat.pow_succ, hs]
          _ ≤ _ := Nat.le_refl _
      · by_cases hm0 : d.m = 0
        · simp [hm0]
        · have hs : (d.m - 1).succ = d.m := by omega
          calc (S_mix.length ^ (2 * d.τ) * (2 * d.m * S_sc.length ^ (d.m - 1))) * (S_mix.length * S_sc.length)
              = (2 * d.m * S_mix.length) * (S_mix.length ^ (2 * d.τ) * (S_sc.length ^ (d.m - 1) * S_sc.length)) := by ac_rfl
            _ = (2 * d.m * S_mix.length) * (S_mix.length ^ (2 * d.τ) * S_sc.length ^ d.m) := by
                rw [← Nat.pow_succ, hs]
            _ ≤ _ := Nat.le_refl _
    exact Nat.le_trans h1 h2

/-- Mod-`p` reduced transpose row weights `(L^T w_k) mod p ∈ [0, p)` (`< 2^{61}`), fixing `[P0-2]`'s
    `2^{192}`-bit overflow of `SuccinctSplitFold.Fits` (`2^{126}`) on SHA-256's 111-bit expanded `L`! -/
def rowWeightModP (d : PerColInstance) (rs : List Fp3) (k : Nat) : Vec :=
  fun i => transposeApply (2^rs.length) d.L (weights rs k) i % (p : Int)

theorem rowWeightModP_nonneg_and_lt (d : PerColInstance) (rs : List Fp3) (k i : Nat) :
    0 ≤ d.rowWeightModP rs k i ∧ d.rowWeightModP rs k i < (p : Int) := by
  unfold rowWeightModP
  have hp : (0 : Int) < (p : Int) := by decide
  exact ⟨Int.emod_nonneg _ (Int.ne_of_gt hp), Int.emod_lt_of_pos _ hp⟩

theorem ip_rowWeightModP_fits_2pow126 (d : PerColInstance) (rs : List Fp3) (k : Nat)
    (h bZ : Nat) (zBlk : Vec) (offset : Nat → Nat → Nat)
    (hZ : Small h bZ zBlk)
    (hBound : h * p * bZ ≤ 2^126) :
    (ip h (fun i => d.rowWeightModP rs k (offset k i)) zBlk).natAbs ≤ 2^126 := by
  have h1 : (ip h (fun i => d.rowWeightModP rs k (offset k i)) zBlk).natAbs ≤ h * (p * bZ) := by
    apply Split.sum_abs
    intro i hi
    dsimp only
    rw [Int.natAbs_mul]
    have hw := d.rowWeightModP_nonneg_and_lt rs k (offset k i)
    have hwa : (d.rowWeightModP rs k (offset k i)).natAbs ≤ p := by omega
    exact Nat.mul_le_mul hwa (hZ i hi)
  have hmul : h * (p * bZ) = h * p * bZ := by ac_rfl
  omega

/-- Kernel-checked certification that mod-`p` reduced transpose weights fit inside `2^{126}`
    with >30 bits of headroom even on full `M = 2^{21}` unsplit SHA-256 columns (`|Z| ≤ 32,512`)! -/
theorem sha256_rowWeightModP_fits_2pow126 :
    (2^21) * p * 32512 ≤ 2^126 := by
  decide +kernel

/-- Block-projected terminal evaluation using **mod-`p` reduced transpose weights** (`rowWeightModP`),
    matching C++ `apple-metal/leaf.hpp` / `cuda-tensorcore/leaf.hpp` and fitting cleanly inside
    `SuccinctSplitFold.Fits` (`< 2^{126}`). -/
def fromBlocksModP (d : PerColInstance) (lam : Nat → Fp3) (rs : List Fp3) (B : Nat)
    (values : Nat → Nat → Nat → Int) : Fp3 :=
  total d.τ (fun j =>
    lam j * pack (fun k =>
      sumR B (fun b => values k b j) +
      sumR d.K (fun x => d.α x j * ip (2^rs.length) (weights rs k) (d.c_col x))))

theorem terminalFp3_from_blocks_mod_p (d : PerColInstance) (lam : Nat → Fp3) (rs : List Fp3)
    (B : Nat) (l : Split.Layer) (T : Mat) (row : Nat → Nat → Nat)
    (size : d.M = B * l.height) (cols : l.cols = B * d.τ)
    (valid : ∀ k b, k < 3 → b < B → row k b < l.nJ)
    (tie : ∀ k b, k < 3 → b < B → ∀ i, i < l.height →
      l.J (row k b) i = d.rowWeightModP rs k (l.height * b + i))
    (opened : Split.Extracted l T (Split.reshape l.height d.τ d.Z)) :
    mle (d.tableFp3 lam) rs =
      d.fromBlocksModP lam rs B (fun k b j => T (d.τ * b + j) (l.key.rows + row k b)) := by
  rw [terminalFp3]
  unfold linearClaimFp3 fromBlocksModP
  have hmod_ip : ∀ (n : Nat) (u z : Vec),
      ip n (fun i => u i % (p : Int)) z % (p : Int) = ip n u z % (p : Int) := by
    intro n u z; unfold ip
    apply Split.mod_sum
    intro i _
    rw [Int.mul_emod, Int.emod_emod, ← Int.mul_emod]
  have hcast_mod_eq : ∀ (x y : Int), x % (p : Int) = y % (p : Int) →
      Int.cast (R := Fp) x = Int.cast (R := Fp) y := by
    intro x y hxy
    have hx := Int.emod_add_mul_ediv x (p : Int)
    have hy := Int.emod_add_mul_ediv y (p : Int)
    have cx := congrArg (Int.cast (R := Fp)) hx
    have cy := congrArg (Int.cast (R := Fp)) hy
    rw [Ring.intCast_add, Ring.intCast_mul, show Int.cast (R := Fp) (p : Int) = 0 by decide +kernel,
        Semiring.zero_mul, Semiring.add_zero] at cx cy
    rw [← cx, ← cy, hxy]
  have hpack_mod : ∀ (u v : Vec),
      (∀ k, k < 3 → u k % (p : Int) = v k % (p : Int)) → pack u = pack v := by
    intro u v huv
    apply Fp3.ext
    · exact hcast_mod_eq _ _ (huv 0 (by decide))
    · exact hcast_mod_eq _ _ (huv 1 (by decide))
    · exact hcast_mod_eq _ _ (huv 2 (by decide))
  have hterm : ∀ j, j < d.τ →
      pack (fun k =>
        ip d.M (transposeApply (2^rs.length) d.L (weights rs k)) (d.Z j) +
        sumR d.K (fun x => d.α x j * ip (2^rs.length) (weights rs k) (d.c_col x))) =
      pack (fun k =>
        sumR B (fun b => T (d.τ * b + j) (l.key.rows + row k b)) +
        sumR d.K (fun x => d.α x j * ip (2^rs.length) (weights rs k) (d.c_col x))) := by
    intro j hj
    apply hpack_mod
    intro k hk
    rw [Int.add_emod, Int.add_emod (sumR B _)]
    congr 1; congr 1
    rw [← hmod_ip d.M (transposeApply (2^rs.length) d.L (weights rs k)) (d.Z j)]
    have heq_ip : ip d.M (d.rowWeightModP rs k) (d.Z j) =
        sumR B (fun b => T (d.τ * b + j) (l.key.rows + row k b)) := by
      rw [size, Split.split_functional B _ d.τ j hj]
      apply sumR_congr_ext; intro b hb
      have e := opened (d.τ * b + j) (by rw [cols]; exact Split.block_index _ _ hb hj)
        (l.key.rows + row k b) (Nat.add_lt_add_left (valid k b hk hb) _)
      simp only [Split.Layer.observe, Split.Layer.reduce, Split.Layer.form,
        Nat.not_lt_of_ge (Nat.le_add_right ..), ↓reduceIte, Nat.add_sub_cancel_left] at e
      rw [← e]
      apply sumR_congr_ext; intro i hi
      rw [tie k b hk hb i hi]
    exact congrArg (· % (p : Int)) heq_ip
  have htot : ∀ t, t ≤ d.τ →
      total t (fun j => lam j * pack (fun k =>
        ip d.M (transposeApply (2^rs.length) d.L (weights rs k)) (d.Z j) +
        sumR d.K (fun x => d.α x j * ip (2^rs.length) (weights rs k) (d.c_col x)))) =
      total t (fun j => lam j * pack (fun k =>
        sumR B (fun b => T (d.τ * b + j) (l.key.rows + row k b)) +
        sumR d.K (fun x => d.α x j * ip (2^rs.length) (weights rs k) (d.c_col x)))) := by
    intro t ht; induction t with
    | zero => rfl
    | succ t iht =>
      simp only [total, iht (by omega), hterm t (by omega)]
  exact htot d.τ (Nat.le_refl _)

end PerColInstance
end Spliff.Leaf
