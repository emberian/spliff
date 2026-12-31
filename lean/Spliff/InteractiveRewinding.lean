import Spliff.PaperProofs
import Spliff.AdaptiveQrom
import Spliff.SystemTheorems

/-!
# Strict affine extraction and interactive knowledge soundness

The rows of a challenge are resampled after fixing the header. The reference
for a commitment is computed from the law of *whole* attempts, including the
projection draw. Neither reduction queries the reference.
-/

namespace Spliff.InteractiveRewinding

open PositiveConeGram.SchwartzZippel PositiveConeGram.Extraction
open PositiveConeGram.SecurityReduction PositiveConeGram.GameExtractor
open PositiveConeGram.TopLevel PositiveConeGram.Gates Spliff.PaperProofs
open Spliff.AdaptiveQrom (vectors matrices bin)

set_option autoImplicit false
set_option maxHeartbeats 800000

variable {p : GramParams} {g : InteractiveResamplingGame p} {A : Mat}

structure Strict (p : GramParams) : Prop where
  modulus : 3 ≤ p.q
  odd : p.q % 2 = 1
  alpha : 0 ≤ p.bAlpha
  col : 0 ≤ bCol p
  delta : 1 ≤ p.deltaMax
  proj : 0 ≤ p.bProj
  center : 2 * p.bProj < (p.q : Int)
  margin : 2 * p.deltaMax * p.bProj + 2 * bCol p < (p.q : Int)
  uniq : betaUniq p < (p.q : Int)
  cons : betaConsUncond p < (p.q : Int)

private theorem Strict.pos (h : Strict p) : 0 < p.q := Nat.lt_of_lt_of_le (by decide) h.modulus

/-- The strict parameter certificates supply the extraction margins. -/
theorem Strict.ofCertified (hc : CertifiedStrictProfile p) : Strict p := by
  obtain ⟨q,odd,_,_,_,ba,b0,bp,dm,_,_,_,_,_,margin,uniq,cons,_⟩ := hc
  have col : 0 ≤ bCol p := Int.mul_nonneg (Int.mul_nonneg (Int.le_of_lt ba)
    (Int.natCast_nonneg _)) b0
  have hle := Int.mul_le_mul_of_nonneg_right
    (show 2 ≤ 2 * p.deltaMax by omega) (Int.le_of_lt bp)
  exact ⟨q,odd,Int.le_of_lt ba,col,dm,Int.le_of_lt bp,by omega,margin,uniq,cons⟩

/-- Only differences that actually occur in the alphabet must be units. -/
def ChallengeAlphabet (p : GramParams) (S : List Int) :=
  S.Nodup ∧ 2 ≤ S.length ∧
  (∀ x ∈ S, -p.bAlpha ≤ x ∧ x ≤ p.bAlpha) ∧
  ∀ x ∈ S, ∀ y ∈ S, x ≠ y →
    (-p.deltaMax ≤ x - y ∧ x - y ≤ p.deltaMax) ∧ Nat.gcd (x - y).natAbs p.q = 1

theorem ChallengeAlphabet.ofValid {S : List Int} (h : ValidChallengeAlphabet p S) :
    ChallengeAlphabet p S := by
  obtain ⟨nd,len,bd,dmax,cop⟩ := h
  refine ⟨nd,len,bd,?_⟩
  intro x hx y hy ne
  have bx := bd x hx
  have by' := bd y hy
  exact ⟨by omega,cop _ (by omega) (by omega)⟩

/-- Challenges are arrays of columns, as in the finite matrix sums. -/
structure Transcript where
  J : Mat
  M : Mat
  Z : Mat
  fork : Nat → Mat
  reply : Nat → Mat
  j : Nat → Nat

def delta (t : Transcript) (a : Nat) := t.fork a (t.j a) a - t.M (t.j a) a
def dz (t : Transcript) (a : Nat) : Vec := fun i => t.reply a (t.j a) i - t.Z (t.j a) i

structure Verified (g : InteractiveResamplingGame p) (A : Mat) (t : Transcript) : Prop where
  bounded : AlphaBounded p (matOfCols t.M)
  anchor : AcceptPerColPublicIoGram p g.N g.nPub g.L g.c_col g.O g.U A t.J
    (g.commit A) (g.header A t.J).1 (g.header A t.J).2 (matOfCols t.M) t.Z
  forks : ∀ a, a < p.K → AcceptPerColV1ToV6 p g.N g.L g.c_col A t.J
    (g.commit A) (g.header A t.J).1 (g.header A t.J).2 (matOfCols (t.fork a)) (t.reply a)
  index : ∀ a, a < p.K → t.j a < p.tau
  same : ∀ a, a < p.K → ∀ b, b < p.K → b ≠ a → t.fork a (t.j a) b = t.M (t.j a) b
  changed : ∀ a, a < p.K → delta t a ≠ 0
  small : ∀ a, a < p.K → -p.deltaMax ≤ delta t a ∧ delta t a ≤ p.deltaMax
  unit : ∀ a, a < p.K → Nat.gcd (delta t a).natAbs p.q = 1

abbrev RefPair := Nat × Vec

def Opens (p : GramParams) (A : Mat) (c : Vec) (d : Int) (u : Vec) :=
  ∀ k, k < nSis p → ip p.M (A k) u % (p.q : Int) = (d * c k) % (p.q : Int)

def Short (p : GramParams) (u : Vec) := sq p.M u ≤ (2 * bCol p) * (2 * bCol p)

structure Reference (p : GramParams) (A : Mat) (c : Vec) (x : RefPair) : Prop where
  pos : 1 ≤ x.1
  small : (x.1 : Int) ≤ p.deltaMax
  unit : Nat.gcd x.1 p.q = 1
  norm : Short p x.2
  opens : Opens p A c x.1 x.2

def integralCols (x : Nat → RefPair) : Mat := fun a i => (x a).2 i / ((x a).1 : Int)
def Integral (p : GramParams) (x : Nat → RefPair) :=
  ∀ a, a < p.K → ∀ i, i < p.M → ((x a).1 : Int) * integralCols x a i = (x a).2 i

def modImage (p : GramParams) (x : RefPair) : Vec :=
  fun i => ctrMod p.q (modInv (x.1 : Int) p.q * x.2 i)

def Fractional (p : GramParams) (x : RefPair) :=
  ∃ i, i < p.M ∧ ¬ ((x.1 : Int) ∣ x.2 i)

def Pass (p : GramParams) (x : RefPair) (J : Mat) :=
  sq p.nProj (fun r => ctrMod p.q (ip p.M (J r) (modImage p x))) ≤ p.bProj * p.bProj

def wires (g : InteractiveResamplingGame p) (W : Mat) (a : Nat) :=
  perColAffineWire p.M g.L g.c_col a (W a)

def gramError (g : InteractiveResamplingGame p) (W G : Mat) : Mat :=
  fun a b => ip g.N (wires g W a) (wires g W b) - G a b

def portError (g : InteractiveResamplingGame p) (W : Mat) : Mat :=
  fun r a => ip p.M (g.O r) (W a) - g.U a r

def GramEscape (p : GramParams) (D M : Mat) :=
  IsSymm p.K D ∧ IsNonzeroMat p.K D ∧
  ∀ j, j < p.tau → ∀ k, k < p.tau → quadForm p.K D (M j) (M k) = 0

def PortEscape (g : InteractiveResamplingGame p) (E M : Mat) :=
  (∃ r, r < g.nPub ∧ IsNonzeroVec p.K (E r)) ∧
  ∀ r, r < g.nPub → ∀ j, j < p.tau → ip p.K (M j) (E r) = 0

def Witness (g : InteractiveResamplingGame p) (A W : Mat) :=
  ∀ a, a < p.K →
    (∀ k, k < nSis p → ip p.M (A k) (W a) % (p.q : Int) = g.commit A a k % (p.q : Int)) ∧
    Short p (W a) ∧
    (∀ r, r < g.N → wires g W a r = 0 ∨ wires g W a r = 1) ∧
    (∀ r, r < g.nPub → ip p.M (g.O r) (W a) = g.U a r)

def cross (d e : Int) (u v : Vec) : Vec := fun i => e * u i - d * v i

def residual (p : GramParams) (t : Transcript) (W : Mat) (j : Nat) : Vec :=
  fun i => t.Z j i - sumR p.K (fun a => W a i * t.M j a)

variable {t : Transcript} {a : Nat}

private theorem swapSum (m n : Nat) (f : Nat → Nat → Int) :
    sumR m (fun i => sumR n (f i)) = sumR n (fun j => sumR m (fun i => f i j)) := by
  induction m with
  | zero =>
    simp only [sumR]
    induction n with
    | zero => rfl
    | succ n ih => rw [sumR, Int.add_zero]; exact ih
  | succ m ih => simp only [sumR, ih, sumR_add_ext]

private theorem foldIp (m n : Nat) (v : Vec) (W : Mat) (u : Vec) :
    ip m v (fun i => sumR n (fun a => W a i * u a)) =
      sumR n (fun a => ip m v (W a) * u a) := by
  unfold ip
  simp only [← sumR_mul_left_ext, ← sumR_mul_right_ext, Int.mul_assoc]
  exact swapSum m n _

private def shift (G c : Mat) (N : Nat) : Mat :=
  fun i j => if i = j then G i i - sumR N (c i) else G i j

private theorem linearize {N : Nat} {L c J C Y G B Z : Mat}
    (h : AcceptPerColV1ToV6 p N L c A J C Y G B Z) :
    AcceptV1ToV6 p (wireExpansionSpec p.M N L) A J C Y (shift G c N) B Z := by
  obtain ⟨v1,v2,v3,v4,v5,v6⟩ := h
  refine ⟨v1, ?_, v3, v4, v5, ?_⟩
  · intro i j hi hj
    by_cases e : i = j
    · subst j; rfl
    simp [shift,e,Ne.symm e,v2 i j hi hj]
  intro j hj
  have hj' := v6 j hj
  unfold foldedPerColAffineWire at hj'
  rw [sumR_add_ext, swapSum N p.K] at hj'
  change sumR p.M (fun i => sumR N (fun r => L r i) * Z j i) = _
  simp only [shift, ↓reduceIte, Int.sub_mul, sumR_sub_ext, ← sumR_mul_right_ext]
  rw [swapSum p.M N]
  unfold ip at hj'
  omega

theorem differences (s : Strict p) (h : Verified g A t) (ha : a < p.K) :
    Opens p A (g.commit A a) (delta t a) (dz t a) ∧
    (∀ r, r < p.nProj → ip p.M (t.J r) (dz t a) % (p.q : Int) =
      (delta t a * (g.header A t.J).1 a r) % (p.q : Int)) ∧
    ip p.M (wireExpansionSpec p.M g.N g.L).ell (dz t a) =
      delta t a * ((g.header A t.J).2 a a - sumR g.N (g.c_col a)) ∧ Short p (dz t a) := by
  have hd := row_fork_difference_relations p _ A t.J _ _ _ _ _ t.Z (t.reply a) a (t.j a)
    ha (h.index a ha) s.col (h.same a ha) (linearize h.anchor.1) (linearize (h.forks a ha))
  have hl := hd.2.2.1
  simp only [shift, ↓reduceIte] at hl
  exact ⟨hd.1, hd.2.1, hl, hd.2.2.2⟩

private theorem modMul {q x y : Int} (d : Int) (h : x % q = y % q) :
    d * x % q = d * y % q := by rw [Int.mul_emod, h, ← Int.mul_emod]

theorem cancelMod {q : Nat} {d x y : Int} (hd : Nat.gcd d.natAbs q = 1)
    (h : d * x % (q : Int) = d * y % (q : Int)) : x % (q : Int) = y % (q : Int) := by
  obtain ⟨k,hk⟩ := modInv_mul_dvd_sub_one d q hd
  have hi (u : Int) : modInv d q * (d * u) % (q : Int) = u % (q : Int) := by
    rw [show modInv d q * (d * u) = u + (q : Int) * (k * u) by
      rw [Int.mul_left_comm, ← Int.mul_assoc, show d * modInv d q = 1 + (q : Int) * k by omega]
      grind only, Int.add_mul_emod_self_left]
  rw [← hi x, ← hi y]
  exact modMul _ h

private theorem sumMod {n : Nat} {q : Int} {f k : Vec}
    (h : ∀ i, i < n → f i % q = k i % q) : sumR n f % q = sumR n k % q := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [sumR, sumR, Int.add_emod, ih (fun i hi => h i (by omega)), h n (by omega), ← Int.add_emod]

private theorem scaleIp {n : Nat} {u v : Vec} {d : Int}
    (h : ∀ i, i < n → u i = d * v i) (w : Vec) : ip n w u = d * ip n w v := by
  unfold ip
  rw [← sumR_mul_left_ext]
  apply sumR_congr_ext
  intro i hi
  rw [h i hi, Int.mul_left_comm]

private theorem scaleModIp (q n : Nat) (d : Int) (u v w : Vec)
    (h : ∀ i, i < n → d * v i % (q : Int) = u i % (q : Int)) :
    d * ip n w v % (q : Int) = ip n w u % (q : Int) := by
  unfold ip
  rw [← sumR_mul_left_ext]
  apply sumMod
  intro i hi
  rw [Int.mul_left_comm]
  exact modMul _ (h i hi)

theorem projection {x : RefPair} (s : Strict p) (h : Verified g A t) (ha : a < p.K)
    (hx : Reference p A (g.commit A a) x)
    (eq : ∀ i, i < p.M → (x.1 : Int) * dz t a i = delta t a * x.2 i) :
    Pass p x t.J := by
  have hn : Nat.gcd (x.1 : Int).natAbs p.q = 1 := by simpa using hx.unit
  have hm (i : Nat) : (x.1 : Int) * modImage p x i % (p.q : Int) = x.2 i % (p.q : Int) := by
    have hu := Int.emod_eq_emod_iff_emod_sub_eq_zero.mpr
      (Int.emod_eq_zero_of_dvd (modInv_mul_dvd_sub_one _ _ hn))
    unfold modImage
    rw [modMul _ (ctrMod_emod_eq _ _ s.pos), ← Int.mul_assoc, Int.mul_comm _ (x.2 i),
        modMul _ hu, Int.mul_one]
  have hd (i : Nat) (hi : i < p.M) : delta t a * modImage p x i % (p.q : Int) =
      dz t a i % (p.q : Int) := by
    apply cancelMod hn
    rw [Int.mul_left_comm, modMul _ (hm i), eq i hi]
  have hv := h.anchor.1.1 a ha
  apply Int.le_trans _ hv
  apply Int.le_of_eq
  unfold sq
  apply sumR_congr_ext
  intro r hr
  have he := cancelMod (h.unit a ha) ((scaleModIp p.q p.M _ _ _ (t.J r) hd).trans
    ((differences s h ha).2.1 r hr))
  have b := abs_le_of_sq_le _ _ s.proj (Int.le_trans (coord_sq_le_sq _ _ r hr) hv)
  have hc := s.center
  have ht := ctrMod_two_mul_abs_lt p.q (ip p.M (t.J r) (modImage p x)) s.modulus s.odd
  have e := ctrMod_eq_of_dvd_sub p.q _ ((g.header A t.J).1 a r) s.pos ht
    (by omega) (Int.dvd_of_emod_eq_zero (Int.emod_eq_emod_iff_emod_sub_eq_zero.mp
      ((ctrMod_emod_eq _ _ s.pos).trans he)))
  exact congrArg (fun z => z * z) e

def Matches (p : GramParams) (t : Transcript) (x : Nat → RefPair) :=
  ∀ a, a < p.K → ∀ i, i < p.M → ((x a).1 : Int) * dz t a i = delta t a * (x a).2 i

def Cleared (p : GramParams) (t : Transcript) (W : Mat) :=
  ∀ a, a < p.K → ∀ i, i < p.M → dz t a i = delta t a * W a i

theorem clearRows {x : Nat → RefPair} (s : Strict p) (h : Verified g A t)
    (ref : ∀ a, a < p.K → Reference p A (g.commit A a) (x a))
    (m : Matches p t x) (integ : Integral p x) :
    let W := integralCols x
    Cleared p t W ∧ ∀ a, a < p.K →
      (∀ k, k < nSis p → ip p.M (A k) (W a) % (p.q : Int) = g.commit A a k % (p.q : Int)) ∧
      Short p (W a) ∧ sumR g.N (wires g W a) = (g.header A t.J).2 a a := by
  let W := integralCols x
  have clear : Cleared p t W := by
    intro a ha i hi
    have hp := (ref a ha).pos
    apply Int.eq_of_mul_eq_mul_left (show ((x a).1 : Int) ≠ 0 by omega)
    rw [m a ha i hi, Int.mul_left_comm, integ a ha i hi]
  refine ⟨clear, ?_⟩
  intro a ha
  obtain ⟨op,_,lin,nm⟩ := differences s h ha
  have ne := h.changed a ha
  refine ⟨?_, ?_, ?_⟩
  · intro k hk
    apply cancelMod (h.unit a ha)
    rw [← scaleIp (clear a ha)]
    exact op k hk
  · have e : sq p.M (dz t a) = delta t a * delta t a * sq p.M (W a) := by
      rw [← sq_smul]
      exact sumR_congr_ext _ _ _ fun i hi => congrArg (fun z => z * z) (clear a ha i hi)
    have d1 : 1 ≤ delta t a * delta t a := by
      have hz := mul_self_nonneg (delta t a)
      have hn := Int.mul_ne_zero ne ne
      omega
    have hle := Int.mul_le_mul_of_nonneg_right d1 (sq_nonneg p.M (W a))
    rw [Int.one_mul, ← e] at hle
    exact Int.le_trans hle nm
  · rw [scaleIp (clear a ha)] at lin
    have e := Int.eq_of_mul_eq_mul_left ne lin
    change sumR p.M (fun i => sumR g.N (fun r => g.L r i) * W a i) = _ at e
    simp only [← sumR_mul_right_ext] at e
    rw [swapSum] at e
    change sumR g.N (fun r => ip p.M (g.L r) (W a) + g.c_col a r) = _
    rw [sumR_add_ext]
    unfold ip
    omega

theorem consistency {W : Mat} (s : Strict p) (h : Verified g A t)
    (rows : ∀ a, a < p.K →
      (∀ k, k < nSis p → ip p.M (A k) (W a) % (p.q : Int) = g.commit A a k % (p.q : Int)) ∧
      Short p (W a) ∧ sumR g.N (wires g W a) = (g.header A t.J).2 a a)
    (j : Nat) (hj : j < p.tau) (nz : IsNonzeroVec p.M (residual p t W j)) :
    MSISCollisionLe p A (betaConsUncond p) (residual p t W j) := by
  let b := p.bAlpha * (p.K : Int) * (2 * bCol p)
  have bc := s.col
  have hb : 0 ≤ b := Int.mul_nonneg (Int.mul_nonneg s.alpha (Int.natCast_nonneg _)) (by omega)
  have rad : bCol p + b = betaConsUncond p := by
    unfold b betaConsUncond
    rw [Int.add_mul, Int.one_mul]
    congr 1; ac_rfl
  have norm : sq p.M (residual p t W j) ≤ betaConsUncond p * betaConsUncond p := by
    have comb := minkowski_combine_le p.M p.bAlpha (2 * bCol p) s.alpha (by omega) p.K
      (t.M j) W (fun a ha => h.bounded a ha j hj) (fun a ha => (rows a ha).2.1)
    have eq : residual p t W j =
        fun i => t.Z j i + -sumR p.K (fun a => t.M j a * W a i) := by
      funext i
      unfold residual
      rw [Int.sub_eq_add_neg]
      exact congrArg (fun z => t.Z j i + -z)
        (sumR_congr_ext p.K _ _ fun a _ => Int.mul_comm _ _)
    rw [eq, ← rad]
    exact minkowski_le _ _ _ bc hb _ _ (h.anchor.1.2.2.1 j hj) (by rw [sq_neg]; exact comb)
  refine ⟨?_, ?_, norm⟩
  · obtain ⟨i,hi,ne⟩ := nz
    refine ⟨i,hi,fun dv => ne ?_⟩
    have bd := abs_le_of_sq_le _ _ (show 0 ≤ betaConsUncond p by omega)
      (Int.le_trans (coord_sq_le_sq _ _ i hi) norm)
    have c := s.cons
    exact eq_zero_of_dvd_of_abs_lt _ _ s.pos dv (by omega) (by omega)
  intro k hk
  have e : ip p.M (A k) (residual p t W j) =
      ip p.M (A k) (t.Z j) - sumR p.K (fun a => ip p.M (A k) (W a) * t.M j a) := by
    rw [← foldIp p.M p.K (A k) W (t.M j)]
    simp only [ip, residual, Int.mul_sub, sumR_sub_ext]
  rw [e, ← Int.emod_eq_emod_iff_emod_sub_eq_zero, h.anchor.1.2.2.2.1 k hk j hj]
  apply sumMod
  intro a ha
  rw [Int.mul_comm, Int.mul_comm (ip _ _ _)]
  exact modMul _ ((rows a ha).1 k hk).symm

private theorem ipComm (n : Nat) (u v : Vec) : ip n u v = ip n v u :=
  sumR_congr_ext n _ _ (fun _ _ => Int.mul_comm _ _)

theorem foldedTests {W : Mat} (h : Verified g A t)
    (ok : ∀ j, j < p.tau → ∀ i, i < p.M → t.Z j i = sumR p.K (fun a => W a i * t.M j a)) :
    let D := gramError g W (g.header A t.J).2
    IsSymm p.K D ∧
    (∀ j, j < p.tau → ∀ k, k < p.tau → quadForm p.K D (t.M j) (t.M k) = 0) ∧
    ∀ r, r < g.nPub → ∀ j, j < p.tau → ip p.K (t.M j) (portError g W r) = 0 := by
  have fold (v : Vec) (j : Nat) (hj : j < p.tau) :
      ip p.M v (t.Z j) = sumR p.K (fun a => ip p.M v (W a) * t.M j a) := by
    rw [← foldIp _ _ _ W (t.M j)]
    exact sumR_congr_ext _ _ _ fun i hi => congrArg (v i * ·) (ok j hj i hi)
  refine ⟨?_, ?_, ?_⟩
  · intro a b ha hb
    unfold gramError
    rw [ipComm, h.anchor.1.2.1 a b ha hb]
  · intro j hj k hk
    let V := wires g W
    let F := foldedPerColAffineWire p.M p.K g.L g.c_col (matOfCols t.M) t.Z
    have ef (l : Nat) (hl : l < p.tau) : F l = fun r => sumR p.K (fun a => V a r * t.M l a) := by
      funext r
      unfold F foldedPerColAffineWire
      rw [fold _ _ hl, ← sumR_add_ext]
      exact sumR_congr_ext _ _ _ fun a _ => (Int.add_mul _ _ _).symm
    have v7 := h.anchor.2.1 j hj k hk
    change ip g.N (F j) (F k) = _ at v7
    rw [ef j hj, ipComm, foldIp, ef k hk] at v7
    have bi (a : Nat) : ip g.N (fun r => sumR p.K (fun b => V b r * t.M k b)) (V a) =
        sumR p.K (fun b => ip g.N (V a) (V b) * t.M k b) := by rw [ipComm, foldIp]
    let G := (g.header A t.J).2
    have form : quadForm p.K (gramError g W G) (t.M j) (t.M k) =
        sumR p.K (fun a => ip g.N (fun r => sumR p.K (fun b => V b r * t.M k b)) (V a) * t.M j a) -
        sumR p.K (fun a => sumR p.K (fun b => t.M j a * (G a b * t.M k b))) := by
      unfold quadForm matVec
      rw [← sumR_sub_ext]
      apply sumR_congr_ext
      intro a _
      rw [bi a, Int.mul_comm (sumR _ _), sumR_mul_left_ext]
      simp only [gramError, Int.sub_mul, sumR_sub_ext, Int.mul_sub]
      rfl
    rw [form]
    exact Int.sub_eq_zero.mpr v7
  · intro r hr j hj
    have v8 := h.anchor.2.2 r hr j hj
    rw [fold _ j hj] at v8
    rw [ipComm]
    change sumR p.K (fun a => (ip p.M (g.O r) (W a) - g.U a r) * t.M j a) = 0
    simp only [Int.sub_mul, sumR_sub_ext]
    exact Int.sub_eq_zero.mpr v8

private theorem sphere (v : Vec) (n : Nat) (h : ip n v v = sumR n v) :
    ∀ i, i < n → v i = 0 ∨ v i = 1 := by
  have aux (m : Nat) : 0 ≤ sumR m (fun i => boolDefect (v i)) ∧
      (sumR m (fun i => boolDefect (v i)) = 0 → ∀ i, i < m → v i = 0 ∨ v i = 1) := by
    induction m with
    | zero => simp [sumR]
    | succ m ih =>
      rw [sumR]
      have nn := boolDefect_nonneg (v m)
      refine ⟨Int.add_nonneg ih.1 nn, fun hz i hi => ?_⟩
      by_cases e : i = m
      · subst i; exact (boolDefect_eq_zero_iff _).mp (by omega)
      exact ih.2 (by omega) i (by omega)
  apply (aux n).2
  simp only [boolDefect, Int.mul_sub, Int.mul_one, sumR_sub_ext]
  exact Int.sub_eq_zero.mpr h

/-- Theorem 2. The reference can be any short rational opening, including a
non-reduced one. All comparisons and both collision vectors are over ℤ. -/
theorem theorem2_strict_deterministic_affine_extraction
    (s : Strict p) (h : Verified g A t) (x : Nat → RefPair)
    (ref : ∀ a, a < p.K → Reference p A (g.commit A a) (x a)) :
    let W := integralCols x
    (Integral p x ∧ Cleared p t W ∧ Witness g A W) ∨
    ((∃ a, a < p.K ∧ MSISCollisionLe p A (betaUniq p)
        (cross (delta t a) (x a).1 (dz t a) (x a).2)) ∨
     (Integral p x ∧ ∃ j, j < p.tau ∧ MSISCollisionLe p A (betaConsUncond p)
        (residual p t W j))) ∨
    (∃ a, a < p.K ∧ Fractional p (x a) ∧ Pass p (x a) t.J) ∨
    (Integral p x ∧ GramEscape p (gramError g W (g.header A t.J).2) t.M) ∨
    (Integral p x ∧ PortEscape g (portError g W) t.M) := by
  let W := integralCols x
  by_cases m : Matches p t x
  case neg =>
    obtain ⟨a,ha⟩ := Classical.not_forall.mp m
    obtain ⟨ha,ne⟩ := Classical.not_imp.mp ha
    have d := differences s h ha
    have r := ref a ha
    have pos := r.pos
    have dm := s.delta
    have u := (pre_J_rational_pinning_or_msis p A (g.commit A a) _ (x a).1 _ (x a).2
      s.pos s.col (by omega) s.uniq (h.changed a ha) (by omega) (h.small a ha)
      ⟨by omega, r.small⟩ d.1 r.opens d.2.2.2 r.norm).1
    exact .inr (.inl (.inl ⟨a,ha,u.resolve_right fun e => ne e.1⟩))
  by_cases frac : ∃ a, a < p.K ∧ Fractional p (x a)
  · obtain ⟨a,ha,hf⟩ := frac
    exact .inr (.inr (.inl ⟨a,ha,hf,projection s h ha (ref a ha) (m a ha)⟩))
  have integ : Integral p x := by
    intro a ha i hi
    exact Int.mul_ediv_cancel' (Classical.byContradiction fun ne => frac ⟨a,ha,i,hi,ne⟩)
  obtain ⟨clear,rows⟩ := clearRows s h ref m integ
  by_cases nz : ∃ j, j < p.tau ∧ IsNonzeroVec p.M (residual p t W j)
  · obtain ⟨j,hj,hz⟩ := nz
    exact .inr (.inl (.inr ⟨integ,j,hj,consistency s h rows j hj hz⟩))
  have ok (j : Nat) (hj : j < p.tau) (i : Nat) (hi : i < p.M) :
      t.Z j i = sumR p.K (fun a => W a i * t.M j a) :=
    Int.sub_eq_zero.mp (Classical.byContradiction fun ne => nz ⟨j,hj,i,hi,ne⟩)
  obtain ⟨sym,quad,lin⟩ := foldedTests h ok
  by_cases gram : IsNonzeroMat p.K (gramError g W (g.header A t.J).2)
  · exact .inr (.inr (.inr (.inl ⟨integ,sym,gram,quad⟩)))
  by_cases port : ∃ r, r < g.nPub ∧ IsNonzeroVec p.K (portError g W r)
  · exact .inr (.inr (.inr (.inr ⟨integ,port,lin⟩)))
  refine .inl ⟨integ,clear,fun a ha => ?_⟩
  obtain ⟨op,nm,diag⟩ := rows a ha
  refine ⟨op,nm,sphere _ _ ?_,fun r hr => ?_⟩
  · rw [diag]
    exact Int.sub_eq_zero.mp (Classical.byContradiction fun ne => gram ⟨a,ha,a,ha,ne⟩)
  exact Int.sub_eq_zero.mp (Classical.byContradiction fun ne => port ⟨r,hr,a,ha,ne⟩)

/-! ## Exact finite experiments

An experiment exposes its finite support for analysis and its expectation
operator for execution. We use Rat only to reason about equivalent Frac
representations, whose denominators need not be reduced.
-/

variable {α β : Type}

local instance : Std.Commutative (α := Rat) (· * ·) := ⟨Rat.mul_comm⟩
local instance : Std.Commutative (α := Rat) (· + ·) := ⟨Rat.add_comm⟩
local instance : Std.Associative (α := Rat) (· * ·) := ⟨Rat.mul_assoc⟩

private theorem leEq {x y : Rat} (h : x = y) : x ≤ y := h ▸ Rat.le_refl

private def val (x : Frac) : Rat := x.num / (x.den : Rat)

private theorem denPos (x : Frac) : 0 < (x.den : Rat) := Rat.natCast_pos.mpr x.pos

private theorem valNN (x : Frac) : 0 ≤ val x := by
  rw [val, Rat.div_def]
  exact Rat.mul_nonneg Rat.natCast_nonneg (Rat.le_of_lt (Rat.inv_pos.mpr (denPos x)))

private theorem valDen (x : Frac) : val x * x.den = x.num :=
  Rat.div_mul_cancel (Rat.ne_of_gt (denPos x))

private theorem valLE {x y : Frac} : x ≤ y ↔ val x ≤ val y := by
  have pos := Rat.mul_pos (denPos x) (denPos y)
  have e : val x * ((x.den : Rat) * y.den) ≤ val y * ((x.den : Rat) * y.den) ↔ x ≤ y := by
    rw [← Rat.mul_assoc, valDen, Rat.mul_comm (x.den : Rat), ← Rat.mul_assoc, valDen,
        ← Rat.natCast_mul, ← Rat.natCast_mul, Rat.natCast_le_natCast]
    rfl
  exact ⟨fun h => Rat.le_of_mul_le_mul_right (e.mpr h) pos,
    fun h => e.mp (Rat.mul_le_mul_of_nonneg_right h (Rat.le_of_lt pos))⟩

private theorem valEq {x : Frac} {y : Rat} (h : (x.num : Rat) = y * x.den) : val x = y := by
  rw [val, h, Rat.mul_div_cancel (Rat.ne_of_gt (denPos x))]

@[simp] private theorem vZero : val 0 = 0 := by apply valEq; simp
@[simp] private theorem vOne : val 1 = 1 := by apply valEq; simp
@[simp] private theorem vNat (n : Nat) : val n = (n : Rat) := by apply valEq; simp
@[simp] private theorem vAdd (x y : Frac) : val (x + y) = val x + val y := by
  apply valEq
  simp only [Frac.add_num, Frac.add_den, Rat.natCast_add, Rat.natCast_mul, Rat.add_mul]
  rw [← Rat.mul_assoc, valDen, Rat.mul_comm (x.den : Rat), ← Rat.mul_assoc, valDen]

@[simp] private theorem vMul (x y : Frac) : val (x * y) = val x * val y := by
  apply valEq
  simp only [Frac.mul_num, Frac.mul_den, Rat.natCast_mul]
  rw [← valDen x, ← valDen y]
  ac_rfl

private theorem vDiv (m n : Nat) (hn : 0 < n) : val (Frac.ofDiv m n) = (m : Rat) / n := by
  simp only [val, Frac.ofDiv, hn, ↓reduceDIte]

private theorem vSubLe (x y z : Frac) (h : val x ≤ val y + val z) : Frac.sub x y ≤ z := by
  by_cases le : y ≤ x
  · rw [Frac.sub_le_iff_le_add le, valLE, vAdd]
    exact h
  rw [Frac.le_def] at le
  rw [Frac.le_def]
  simp only [Frac.sub, Nat.sub_eq_zero_of_le (Nat.le_of_not_ge le), Nat.zero_mul, Nat.zero_le]

private theorem vSub {x y : Frac} (h : val y ≤ val x) :
    val y + val (Frac.sub x y) = val x := by
  have le := valLE.mpr h
  have e : Frac.eqv (y + Frac.sub x y) x := by
    rw [Frac.le_def] at le
    unfold Frac.eqv Frac.sub
    simp only [Frac.add_num, Frac.add_den]
    rw [← Nat.mul_assoc, Nat.mul_comm y.num x.den, Nat.mul_comm x.den y.num,
        ← Nat.add_mul, Nat.add_sub_of_le le]
    ac_rfl
  rw [← vAdd]
  obtain ⟨l,r⟩ := (Frac.eqv_iff_le_and_ge _ _).mp e
  exact Rat.le_antisymm (valLE.mp l) (valLE.mp r)

private theorem plus {w x y z : Rat} (h : w ≤ x) (k : y ≤ z) : w + y ≤ x + z :=
  Rat.le_trans (Rat.add_le_add_right.mpr h) (Rat.add_le_add_left.mpr k)

def hit (b : Bool) : Frac := if b then 1 else 0

def total (l : List α) (f : α → Frac) := l.foldr (fun x z => f x + z) 0

private theorem vTotal (l : List α) (f : α → Frac) :
    val (total l f) = (l.map (fun x => val (f x))).sum := by
  induction l <;> simp_all [total]

private theorem rsumConst (l : List α) (a : Rat) :
    (l.map fun _ => a).sum = l.length * a := by
  induction l with
  | nil => simp
  | cons x l ih =>
    simp only [List.map_cons, List.sum_cons, ih, List.length_cons, Rat.natCast_add,
      Rat.add_mul, Rat.natCast_ofNat, Rat.one_mul, Rat.add_comm a]

private theorem rsumMul (l : List α) (a : Rat) (f : α → Rat) :
    (l.map fun x => a * f x).sum = a * (l.map f).sum := by
  induction l <;> simp_all [Rat.mul_add]

private theorem rsumAdd (l : List α) (f k : α → Rat) :
    (l.map fun x => f x + k x).sum = (l.map f).sum + (l.map k).sum := by
  induction l with
  | nil => simp [Rat.add_zero]
  | cons x l ih =>
    simp only [List.map_cons, List.sum_cons, ih]
    ac_rfl

private theorem rsumLe (l : List α) (f k : α → Rat) (h : ∀ x ∈ l, f x ≤ k x) :
    (l.map f).sum ≤ (l.map k).sum := by
  induction l with
  | nil => exact Rat.le_refl
  | cons x l ih =>
    simp only [List.map_cons, List.sum_cons]
    exact plus (h x (.head _)) (ih fun y hy => h y (.tail _ hy))

structure Experiment (α : Type) where
  support : List α
  eval : (α → Frac) → Frac
  calls : Frac

namespace Experiment

def pure (x : α) : Experiment α := ⟨[x], fun f => f x, 0⟩

def draw (l : List α) : Experiment α :=
  ⟨l, fun f => Frac.ofDiv 1 l.length * total l f, 0⟩

def bind (d : Experiment α) (k : α → Experiment β) : Experiment β :=
  ⟨d.support.flatMap (fun x => (k x).support), fun f => d.eval fun x => (k x).eval f,
    d.calls + d.eval (fun x => (k x).calls)⟩

def prob (d : Experiment α) (f : α → Bool) : Frac := d.eval fun x => hit (f x)

private def E (d : Experiment α) (f : α → Frac) : Rat := val (d.eval f)

private structure Law (d : Experiment α) : Prop where
  mono : ∀ {f k : α → Frac}, (∀ x ∈ d.support, val (f x) ≤ val (k x)) → d.E f ≤ d.E k
  const : ∀ c, d.E (fun _ => c) = val c
  add : ∀ f k, d.E (fun x => f x + k x) = d.E f + d.E k
  mul : ∀ c f, d.E (fun x => c * f x) = val c * d.E f

variable {d : Experiment α}

private theorem Law.congr (h : d.Law) {f k : α → Frac}
    (eq : ∀ x ∈ d.support, val (f x) = val (k x)) : d.E f = d.E k :=
  Rat.le_antisymm (h.mono fun x hx => leEq (eq x hx))
    (h.mono fun x hx => leEq (eq x hx).symm)

private theorem Law.upper (h : d.Law) {f : α → Frac} {c : Frac}
    (le : ∀ x ∈ d.support, val (f x) ≤ val c) : d.E f ≤ val c :=
  Rat.le_trans (h.mono (k := fun _ => c) le) (leEq (h.const c))

private theorem Law.sum (h : d.Law) (n : Nat) (f : Nat → α → Frac) :
    d.E (fun x => sumFrac n (fun i => f i x)) = val (sumFrac n (fun i => d.eval (f i))) := by
  induction n with
  | zero => exact h.const _
  | succ n ih =>
    simp only [sumFrac, h.add, ih, vAdd]
    rfl

private theorem lawPure (x : α) : (pure x).Law :=
  ⟨fun h => h x (.head _), fun _ => rfl, fun _ _ => vAdd _ _, fun _ _ => vMul _ _⟩

private theorem drawE (l : List α) (f : α → Frac) :
    (draw l).E f = val (Frac.ofDiv 1 l.length) * (l.map fun x => val (f x)).sum := by
  simp only [E, draw, vMul, vTotal]

private theorem lawDraw {l : List α} (pos : 0 < l.length) : (draw l).Law := by
  constructor
  · intro f k le
    rw [drawE, drawE]
    exact Rat.mul_le_mul_of_nonneg_left (rsumLe _ _ _ le) (valNN _)
  · intro c
    rw [drawE, rsumConst, ← Rat.mul_assoc, vDiv _ _ pos,
        Rat.div_mul_cancel (Rat.ne_of_gt (Rat.natCast_pos.mpr pos)), Rat.natCast_ofNat, Rat.one_mul]
  · intro f k
    simp only [drawE, vAdd, rsumAdd, Rat.mul_add]
  · intro c f
    simp only [drawE, vMul, rsumMul]
    ac_rfl

private theorem Law.bind {k : α → Experiment β} (h : d.Law)
    (hk : ∀ x ∈ d.support, (k x).Law) : (d.bind k).Law := by
  constructor
  · intro f g le
    exact h.mono fun x hx => (hk x hx).mono fun y hy =>
      le y (List.mem_flatMap.mpr ⟨x,hx,hy⟩)
  · intro c
    exact (h.congr (k := fun _ => c) fun x hx => (hk x hx).const c).trans (h.const c)
  · intro f g
    refine Eq.trans (h.congr (k := fun x => (k x).eval f + (k x).eval g) ?_) (h.add _ _)
    intro x hx
    rw [vAdd]
    exact (hk x hx).add f g
  · intro c f
    refine Eq.trans (h.congr (k := fun x => c * (k x).eval f) ?_) (h.mul _ _)
    intro x hx
    rw [vMul]
    exact (hk x hx).mul c f

end Experiment
open Experiment

private theorem nflat (xs : List α) (g : α → List β) (f : β → Nat) :
    ((xs.flatMap g).map f).sum = (xs.map fun x => ((g x).map f).sum).sum := by
  induction xs with
  | nil => rfl
  | cons _ _ ih => simp only [List.flatMap_cons, List.map_append, List.sum_append,
      List.map_cons, List.sum_cons, ih]

private theorem rflat (xs : List α) (g : α → List β) (f : β → Rat) :
    ((xs.flatMap g).map f).sum = (xs.map fun x => ((g x).map f).sum).sum := by
  induction xs with
  | nil => rfl
  | cons _ _ ih => simp only [List.flatMap_cons, List.map_append, List.sum_append,
      List.map_cons, List.sum_cons, ih]

private theorem nlist (xs : List Nat) : xs.sum = listSumNat xs := by
  induction xs <;> simp_all [listSumNat]

private theorem nvec (S : List Int) (k : Nat) (f : Vec → Nat) :
    ((vectors S k).map f).sum = sumOverVec S k f := by
  induction k generalizing f with
  | zero => simp [vectors, sumOverVec]
  | succ k ih =>
    simp only [vectors, nflat, List.map_map, Function.comp_def, ih, sumOverVec]
    exact nlist _

private theorem nmat (S : List Int) (k t : Nat) (f : Mat → Nat) :
    ((matrices S k t).map f).sum = sumOverMat S k t f := by
  induction t generalizing f with
  | zero => simp [matrices, sumOverMat]
  | succ t ih => simp only [matrices, nflat, List.map_map, Function.comp_def, ih,
      nvec, sumOverMat]

private theorem nbin (m r : Nat) (f : Mat → Nat) :
    sumOverMat bin m r f = sumBin1MatNat m r f := by
  have row (k : Nat) (u : Vec → Nat) : sumOverVec bin k u = sumBin1RowNat k u := by
    induction k generalizing u with
    | zero => rfl
    | succ k ih =>
      rw [sumOverVec]
      simp only [ih]
      change listSumNat ([0,-1,1,0].map _) = _
      simp only [List.map_cons, List.map_nil, listSumNat, Nat.add_zero, sumBin1RowNat, Nat.add_assoc]
  induction r generalizing f with
  | zero => rfl
  | succ r ih =>
    simp only [sumOverMat, row, ih, sumBin1MatNat]
    rfl

private theorem countMap (l : List α) (f : α → Bool) :
    (l.filter f).length = (l.map fun x => if f x then 1 else 0).sum := by
  induction l with
  | nil => rfl
  | cons x l ih => cases e : f x <;> simp [e, ih, Nat.add_comm]

private theorem nconst (l : List α) (c : Nat) :
    (l.map fun _ => c).sum = l.length * c := by
  induction l <;> simp_all [Nat.succ_mul, Nat.add_comm]

private theorem vecSize (S : List Int) (n : Nat) : (vectors S n).length = S.length ^ n := by
  induction n <;> simp_all [vectors, List.length_flatMap, nconst, Nat.pow_succ, Nat.mul_comm]

private theorem matSize (S : List Int) (k t : Nat) :
    (matrices S k t).length = S.length ^ (k*t) := by
  have h := nmat S k t (fun _ => 1)
  rwa [nconst, Nat.mul_one, sumOverMat_total] at h

private theorem drawProb (l : List α) (f : α → Bool) (pos : 0 < l.length) :
    val ((draw l).prob f) = val (Frac.ofDiv (l.filter f).length l.length) := by
  have e (xs : List α) : (xs.map fun x => val (hit (f x))).sum = ((xs.filter f).length : Rat) := by
    induction xs with
    | nil => simp
    | cons x xs ih =>
      rw [List.map_cons, List.sum_cons, ih]
      cases a : f x <;> simp [a, hit, Rat.zero_add, Rat.add_comm (1 : Rat)]
  change (draw l).E _ = _
  rw [drawE, e, vDiv _ _ pos, vDiv _ _ pos, Rat.natCast_ofNat, Rat.div_def,
      Rat.one_mul, Rat.mul_comm, ← Rat.div_def]

private theorem matProb (S : List Int) (k t : Nat) (pos : 0 < S.length) (f : Mat → Bool) :
    val ((draw (matrices S k t)).prob f) =
    val (Frac.ofDiv (sumOverMat S k t fun M => if f M then 1 else 0) (S.length ^ (k*t))) := by
  rw [drawProb _ _ (by rw [matSize]; exact Nat.pow_pos pos), countMap, nmat, matSize]

private theorem vecMem {S : List Int} {n : Nat} {v : Vec} (h : v ∈ vectors S n) :
    InAlphabetVec S n v := by
  induction n generalizing v with
  | zero => intro _ hi; omega
  | succ n ih =>
    rw [vectors] at h
    obtain ⟨x,hx,h⟩ := List.mem_flatMap.mp h
    obtain ⟨u,hu,rfl⟩ := List.mem_map.mp h
    intro i hi
    by_cases e : i = n
    · simp [updateAt,e,hx]
    simpa [updateAt,e] using ih hu i (by omega)

private theorem matMem {S : List Int} {k n : Nat} {M : Mat} (h : M ∈ matrices S k n) :
    InAlphabetMat S k n M := by
  induction n generalizing M with
  | zero => intro _ hi; omega
  | succ n ih =>
    rw [matrices] at h
    obtain ⟨x,hx,h⟩ := List.mem_flatMap.mp h
    obtain ⟨u,hu,rfl⟩ := List.mem_map.mp h
    intro i hi j hj
    by_cases e : i = n
    · simpa [updateCol,e] using vecMem hx j hj
    simpa [updateCol,e] using ih hu i (by omega) j hj

/-- Exactly one encoding of an alphabet row. The Bin₁ alphabet is used
only for matrices J, where multiplicities must instead be retained. -/
private theorem rowCount {S : List Int} (nd : S.Nodup) (n : Nat) (v : Vec)
    (mem : InAlphabetVec S n v) :
    ((vectors S n).filter (sameVecBool n v)).length = 1 := by
  induction n with
  | zero => rfl
  | succ n ih =>
    have recN := ih (fun i hi => mem i (by omega))
    have step (x : Int) :
        (((vectors S n).map fun u => updateAt u n x).filter (sameVecBool (n+1) v)).length =
          if x = v n then 1 else 0 := by
      rw [List.filter_map, List.length_map]
      by_cases e : x = v n
      · have eq : sameVecBool (n+1) v ∘ (fun u => updateAt u n x) = sameVecBool n v := by
          funext u
          simp only [Function.comp_apply, sameVecBool, allRangeBool, updateAt, ↓reduceIte,
            e, decide_true, Bool.and_true]
          rw [Bool.eq_iff_iff, allRangeBool_eq_true_iff, allRangeBool_eq_true_iff]
          constructor <;> intro H i hi <;> simpa [Nat.ne_of_lt hi] using H i hi
        rw [eq, recN, ite_eq_left e]
      · simp [sameVecBool, allRangeBool, Function.comp_def, updateAt,e]
    rw [vectors, List.filter_flatMap, List.length_flatMap]
    simp only [step]
    have m := mem n (Nat.lt_succ_self _)
    suffices ∀ l : List Int, l.Nodup →
        (l.map fun x => if x = v n then 1 else 0).sum = if v n ∈ l then 1 else 0 by
      rw [this S nd, ite_eq_left m]
    intro l hl
    induction l with
    | nil => simp
    | cons x l ih =>
      obtain ⟨hx,hl⟩ := List.nodup_cons.mp hl
      rw [List.map_cons,List.sum_cons,ih hl]
      by_cases eq : x = v n
      · subst x; simp [hx]
      simp [eq,Ne.symm eq]

def accFiber (S : List Int) (n : Nat) (accept : Mat → Bool) (M : Mat) (a : Nat) :=
  (vectors S n).filter fun r => accept (setMatRow n M a r)

private theorem fiberSize (S : List Int) (n : Nat) (accept : Mat → Bool) (M : Mat) (a : Nat) :
    (accFiber S n accept M a).length = rowFiberAcceptCount S n accept a M := by
  rw [accFiber, countMap, nvec]; rfl

private theorem fiberPos {S : List Int} {K n : Nat} {acc : Mat → Bool} {M : Mat}
    (nd : S.Nodup) (hm : InAlphabetMat S K n M) (ok : acc M) (ha : a < K) :
    0 < (accFiber S n acc M a).length := by
  have rc := rowCount nd n (getMatRow M a) (fun i hi => hm i hi a ha)
  obtain ⟨r,hr,same⟩ := List.length_filter_pos_iff.mp (show 0 <
    ((vectors S n).filter (sameVecBool n (getMatRow M a))).length by omega)
  have e : setMatRow n M a r = M := by
    have hs := (allRangeBool_eq_true_iff _ _).mp same
    funext j b
    by_cases hj : j < n
    · have he : r j = M j a := of_decide_eq_true (hs j hj)
      by_cases hb : b = a <;> simp [setMatRow,updateAt,hj,hb,he]
    simp [setMatRow,hj]
  exact List.length_filter_pos_iff.mpr ⟨r,hr,by rw [e]; exact ok⟩

variable {S : List Int} {K n : Nat} {acc : Mat → Bool} {M : Mat}

private theorem vecTotal (S : List Int) (n : Nat) (f : Vec → Frac) :
    val (sumOverVecFrac S n f) = val (total (vectors S n) f) := by
  induction n generalizing f with
  | zero => simp [sumOverVecFrac,vectors,total,Rat.add_zero]
  | succ n ih =>
    rw [sumOverVecFrac, vectors, vTotal, rflat]
    change val (total S _) = _
    simp only [vTotal, ih, List.map_map, Function.comp_def]

private theorem vFilter (l : List α) (b : α → Bool) (f : α → Frac) :
    val (total l fun x => if b x then f x else 0) = val (total (l.filter b) f) := by
  induction l with
  | nil => rfl
  | cons x l ih =>
    unfold total at *
    cases e : b x <;> simp only [List.filter_cons,e,List.foldr_cons, ↓reduceIte,
      Bool.false_eq_true,vAdd,vZero,Rat.zero_add,ih]

/-- Support enumerates every tuple once for every way of drawing it. -/
def fibers (S : List Int) (n : Nat) (acc : Mat → Bool) (M : Mat) : Nat → Experiment Mat
  | 0 => Experiment.pure (fun _ _ => 0)
  | a+1 => (draw (accFiber S n acc M a)).bind fun r =>
      (fibers S n acc M a).bind fun rs => Experiment.pure (updateForkTuple rs a r)

private theorem fiberLaw (nd : S.Nodup) (hm : InAlphabetMat S K n M) (ok : acc M)
    (k : Nat) (hk : k ≤ K) : (fibers S n acc M k).Law := by
  induction k with
  | zero => exact lawPure _
  | succ k ih =>
    rw [fibers]
    exact (lawDraw (fiberPos nd hm ok hk)).bind fun _ _ =>
      (ih (by omega)).bind fun _ _ => lawPure _

theorem fibers_expectation (S : List Int) (n : Nat) (acc : Mat → Bool) (M : Mat)
    (k : Nat) (f : Mat → Frac) :
    Frac.eqv (expectRowFibers S n acc M k f) ((fibers S n acc M k).eval f) := by
  suffices val (expectRowFibers S n acc M k f) = (fibers S n acc M k).E f from
    (Frac.eqv_iff_le_and_ge _ _).mpr ⟨valLE.mpr (leEq this), valLE.mpr (leEq this.symm)⟩
  induction k generalizing f with
  | zero => rfl
  | succ k ih =>
    rw [expectRowFibers, fibers]
    let l := accFiber S n acc M k
    change val (if rowFiberAcceptCount S n acc k M = 0 then 0 else _) =
      (draw l).E (fun r => (fibers S n acc M k).eval fun rs => f (updateForkTuple rs k r))
    rw [← fiberSize]
    by_cases z : l.length = 0
    · have emp := List.eq_nil_of_length_eq_zero z
      rw [ite_eq_left z, drawE, emp]
      simp [Rat.mul_zero]
    rw [ite_eq_right z, vMul, vecTotal, vFilter, vTotal, drawE]
    simp only [ih, E, l, accFiber]

private theorem supportedRows (k : Nat) {rs : Mat} (h : rs ∈ (fibers S n acc M k).support) :
    ∀ i, i < k → rs i ∈ accFiber S n acc M i := by
  induction k generalizing rs with
  | zero => intro _ hi; omega
  | succ k ih =>
    rw [fibers] at h
    obtain ⟨r,hr,h⟩ := List.mem_flatMap.mp h
    obtain ⟨u,hu,h⟩ := List.mem_flatMap.mp h
    have e : rs = updateForkTuple u k r := List.mem_singleton.mp h
    subst rs
    intro i hi
    by_cases eq : i = k
    · subst i; simpa [updateForkTuple,draw] using hr
    simpa [updateForkTuple,eq] using ih hu i (by omega)

private theorem marginal (nd : S.Nodup) (hm : InAlphabetMat S K n M) (ok : acc M)
    (k : Nat) (hk : k ≤ K) (ha : a < k) (f : Vec → Frac) :
    (fibers S n acc M k).E (fun rs => f (rs a)) = (draw (accFiber S n acc M a)).E f := by
  induction k with
  | zero => omega
  | succ k ih =>
    rw [fibers]
    have d := lawDraw (fiberPos nd hm ok (show k < K by omega))
    have b := fiberLaw nd hm ok k (by omega)
    change (draw (accFiber S n acc M k)).E (fun r =>
      (fibers S n acc M k).eval fun rs => f (updateForkTuple rs k r a)) = _
    by_cases e : a = k
    · subst a
      apply d.congr
      intro r _
      simp only [updateForkTuple, ↓reduceIte]
      exact b.const _
    simp only [updateForkTuple,e,↓reduceIte]
    exact (d.const _).trans (ih (by omega) (by omega))

private theorem repeatConditional (nd : S.Nodup) (hm : InAlphabetMat S K n M) (ok : acc M)
    (ha : a < K) :
    (fibers S n acc M K).E (fun rs => hit (sameVecBool n (getMatRow M a) (rs a))) ≤
      val (Frac.ofDiv 1 (accFiber S n acc M a).length) := by
  have pos := fiberPos nd hm ok ha
  let b := sameVecBool n (getMatRow M a)
  rw [marginal nd hm ok K (Nat.le_refl _) ha (fun r => hit (b r))]
  change val ((draw _).prob b) ≤ _
  rw [drawProb _ _ pos]
  apply valLE.mp
  apply Frac.ofDiv_le_ofDiv_same_den pos
  unfold accFiber
  rw [List.filter_filter, show (fun x => b x && acc (setMatRow n M a x)) =
    (fun x => acc (setMatRow n M a x) && b x) by funext x; rw [Bool.and_comm], ← List.filter_filter]
  exact Nat.le_trans (List.length_filter_le _ _) (Nat.le_of_eq
    (rowCount nd n (getMatRow M a) fun i hi => hm i hi a ha))

private theorem permSum {l r : List α} (h : List.Perm l r) (f : α → Rat) :
    (l.map f).sum = (r.map f).sum := by
  induction h with
  | nil => rfl
  | cons _ _ ih => simp only [List.map_cons,List.sum_cons,ih]
  | swap => simp only [List.map_cons,List.sum_cons]; ac_rfl
  | trans _ _ ih1 ih2 => exact ih1.trans ih2

/-- Replacing one row by a fresh uniform row preserves the unconditioned
challenge law. Lift the natural-number double count by permutation. -/
private theorem replaceRow (S : List Int) (K n a : Nat) (ha : a < K) (pos : 0 < S.length)
    (f : Mat → Frac) :
    let d := draw (matrices S K n)
    d.E (fun B => (draw (vectors S n)).eval (fun r => f (setMatRow n B a r))) = d.E f := by
  classical
  let l := matrices S K n
  let v := vectors S n
  have perm : (l.flatMap fun B => v.map (setMatRow n B a)).Perm (v.flatMap fun _ => l) := by
    apply List.perm_iff_count.mpr
    intro x
    simp only [List.count_eq_length_filter, countMap, nflat, List.map_map, Function.comp_def,
      l,v,nvec,nmat,nconst,vecSize]
    exact sumOverMat_sumOverVec_setMatRow S K a ha n (fun B => if B == x then 1 else 0)
  have e := permSum perm (fun B => val (f B))
  simp only [rflat,List.map_map,Function.comp_def,rsumConst] at e
  dsimp only
  rw [drawE, drawE]
  change _ * (l.map (fun B => (draw v).E (fun r => f (setMatRow n B a r)))).sum = _
  simp only [drawE, rsumMul]
  rw [e, ← Rat.mul_assoc (val (Frac.ofDiv 1 v.length)), vDiv 1 v.length (by
       unfold v; rw [vecSize]; exact Nat.pow_pos pos),
      Rat.div_mul_cancel (Rat.ne_of_gt (Rat.natCast_pos.mpr (show 0 < v.length by
        unfold v; rw [vecSize]; exact Nat.pow_pos pos))), Rat.natCast_ofNat, Rat.one_mul]

private theorem weightedHit (l : List α) (f : α → Bool) (c : Frac) (pos : 0 < l.length) :
    (draw l).E (fun x => if f x then c else 0) =
    val (Frac.ofDiv (l.filter f).length l.length * c) := by
  have d := lawDraw pos
  rw [vMul, ← drawProb _ _ pos, Rat.mul_comm]
  refine Eq.trans (d.congr (k := fun x => c * hit (f x)) ?_) (d.mul c _)
  intro x _
  cases e : f x <;> simp [hit,Rat.mul_one,Rat.mul_zero]

private theorem fiberAverage (S : List Int) (K n a : Nat) (ha : a < K) (pos : 0 < S.length)
    (acc : Mat → Bool) (f : Nat → Frac) (c : Frac)
    (bd : ∀ k, k ≤ S.length ^ n → (if 0 < k then fiberEnterProb k (S.length ^ n) * f k else 0) ≤ c) :
    (draw (matrices S K n)).E (fun M => if acc M then f (accFiber S n acc M a).length else 0)
      ≤ val c := by
  rw [← replaceRow S K n a ha pos]
  apply (lawDraw (show 0 < (matrices S K n).length by rw [matSize]; exact Nat.pow_pos pos)).upper
  intro B _
  have same (r : Vec) : accFiber S n acc (setMatRow n B a r) a = accFiber S n acc B a := by
    simp only [accFiber, setMatRow_idem]
  simp only [same]
  change (draw (vectors S n)).E _ ≤ _
  rw [weightedHit _ _ _ (by rw [vecSize]; exact Nat.pow_pos pos), vecSize]
  let k := (accFiber S n acc B a).length
  have cap := bd k (by rw [← vecSize]; exact List.length_filter_le _ _)
  change val (Frac.ofDiv k (S.length ^ n) * f k) ≤ _
  by_cases hk : 0 < k
  · rw [ite_eq_left hk] at cap
    exact valLE.mp cap
  rw [vMul, vDiv _ _ (Nat.pow_pos pos), show k = 0 by omega]
  simpa [Rat.div_def,Rat.zero_mul] using valNN c

private theorem rowBudget (S : List Int) (K n a : Nat) (ha : a < K) (pos : 0 < S.length)
    (acc : Mat → Bool) :
    let d := draw (matrices S K n)
    let F := S.length ^ n
    (d.E (fun M => if acc M then fiberGeomCondExpectedCalls (accFiber S n acc M a).length F
      else 0) ≤ val 1) ∧
    (d.E (fun M => if acc M then Frac.ofDiv 1 (accFiber S n acc M a).length else 0) ≤
      val (Frac.ofDiv 1 F)) := by
  let F := S.length ^ n
  have b (k : Nat) (hk : k ≤ F) := fiber_resampling_expected_calls_and_repeat F k 1
    (fun _ => k) (Nat.pow_pos pos) hk (fun _ _ => hk)
  constructor
  · apply fiberAverage S K n a ha pos acc (fun k => fiberGeomCondExpectedCalls k F)
    exact fun k hk => (b k hk).2.2.1.2.1
  · apply fiberAverage S K n a ha pos acc (fun k => Frac.ofDiv 1 k)
    exact fun k hk => (b k hk).2.2.2.2.1

/-! ## The resettable prover

Alpha and all replacement rows are in column and row order respectively.
A rejected anchor makes no further calls. Accepted rows are sampled from
the full verifier, so they also meet the weaker fork requirements.
-/

structure Coins where
  J : Mat
  M : Mat
  rs : Mat

/-- A uniform finite draw with multiplicities. The same draw feeds acceptance,
the whole-attempt mode, and each reset of the ideal and finite-fuel runners. -/
class ProjectionLaw (p : GramParams) where
  samples : List Mat
  nonempty : 0 < samples.length

instance (priority := low) denseBin1 (p : GramParams) : ProjectionLaw p where
  samples := matrices bin p.M p.nProj
  nonempty := by rw [matSize]; exact Nat.pow_pos (by decide)

def projections (p : GramParams) [law : ProjectionLaw p] := draw law.samples
def challenges (p : GramParams) (S : List Int) := draw (matrices S p.K p.tau)

def rowCost (S : List Int) (p : GramParams) (acc : Mat → Bool) (B : Mat) (a : Nat) :=
  if acc B then fiberGeomCondExpectedCalls (accFiber S p.tau acc B a).length
    (S.length ^ p.tau) else 0

def afterAnchor (S : List Int) (g : InteractiveResamplingGame p) (A J M : Mat) : Experiment Mat :=
  let acc := gameAnchorAcceptBool p g A J
  let rows := if acc M then
    (⟨(fibers S p.tau acc M p.K).support, expectRowFibers S p.tau acc M p.K, 0⟩ : Experiment Mat)
    else Experiment.pure (fun _ _ => 0)
  { rows with calls := 1 + sumFrac p.K (rowCost S p acc M) }

section
variable [law : ProjectionLaw p]

def attempts (S : List Int) (g : InteractiveResamplingGame p) (A : Mat) : Experiment Coins :=
  (projections p).bind fun J => (challenges p S).bind fun M =>
    (afterAnchor S g A J M).bind fun rs => Experiment.pure ⟨J,M,rs⟩

def accepts (g : InteractiveResamplingGame p) (A : Mat) (c : Coins) :=
  gameAnchorAcceptBool p g A c.J c.M

def repeats (p : GramParams) (c : Coins) (a : Nat) :=
  sameVecBool p.tau (getMatRow c.M a) (c.rs a)

def repeated (g : InteractiveResamplingGame p) (A : Mat) (c : Coins) :=
  accepts g A c && anyRangeBool p.K (repeats p c)

def complete (g : InteractiveResamplingGame p) (A : Mat) (c : Coins) :=
  accepts g A c && !anyRangeBool p.K (repeats p c)

private theorem projLaw (p : GramParams) [law : ProjectionLaw p] : (projections p).Law :=
  lawDraw law.nonempty

private theorem chalLaw (p : GramParams) (hs : ChallengeAlphabet p S) :
    (challenges p S).Law :=
  lawDraw (by rw [matSize]; exact Nat.pow_pos (Nat.lt_of_lt_of_le (by decide) hs.2.1))

omit law in
private theorem afterE {J : Mat} (ok : gameAnchorAcceptBool p g A J M) (f : Mat → Frac) :
    (afterAnchor S g A J M).E f = (fibers S p.tau (gameAnchorAcceptBool p g A J) M p.K).E f := by
  have e := (Frac.eqv_iff_le_and_ge _ _).mp
    (fibers_expectation S p.tau (gameAnchorAcceptBool p g A J) M p.K f)
  simp only [afterAnchor,ok,↓reduceIte,E]
  exact Rat.le_antisymm (valLE.mp e.1) (valLE.mp e.2)

omit law in
private theorem afterLaw (hs : ChallengeAlphabet p S) (g : InteractiveResamplingGame p)
    (A J : Mat) (hm : M ∈ (challenges p S).support) : (afterAnchor S g A J M).Law := by
  by_cases ok : gameAnchorAcceptBool p g A J M
  · have d := fiberLaw hs.1 (matMem hm) ok p.K (Nat.le_refl _)
    constructor
    · intro f k h
      rw [afterE ok,afterE ok]
      apply d.mono
      simpa only [afterAnchor,ok,↓reduceIte] using h
    · intro c; rw [afterE ok,d.const]
    · intro f k; rw [afterE ok,afterE ok,afterE ok,d.add]
    · intro c f; rw [afterE ok,afterE ok,d.mul]
  simp only [afterAnchor,ok]
  exact ⟨fun h => h _ (.head _), fun _ => rfl, fun _ _ => vAdd _ _, fun _ _ => vMul _ _⟩

private theorem attemptsLaw (hs : ChallengeAlphabet p S) (g : InteractiveResamplingGame p)
    (A : Mat) : (attempts S g A).Law :=
  (projLaw p).bind fun J _ => (chalLaw p hs).bind fun _ hm =>
    (afterLaw hs g A J hm).bind fun _ _ => lawPure _

private theorem anchorE (hs : ChallengeAlphabet p S) (g : InteractiveResamplingGame p)
    (A : Mat) (f : Mat → Mat → Frac) :
    (attempts S g A).E (fun c => f c.J c.M) =
      (projections p).E (fun J => (challenges p S).eval (f J)) := by
  apply (projLaw p).congr
  intro J _
  apply (chalLaw p hs).congr
  intro B hB
  exact (afterLaw hs g A J hB).const (f J B)

def expectedCalls (S : List Int) (g : InteractiveResamplingGame p) (A : Mat) : Frac :=
  1 + sumFrac p.K (fun a =>
    (projections p).eval fun J => (challenges p S).eval fun B =>
      rowCost S p (gameAnchorAcceptBool p g A J) B a)

private theorem rowCosts (hs : ChallengeAlphabet p S) (g : InteractiveResamplingGame p)
    (A : Mat) (ha : a < p.K) :
    (attempts S g A).E (fun c => hit (accepts g A c && repeats p c a)) ≤
      val (Frac.ofDiv 1 (S.length ^ p.tau)) := by
  have sp : 0 < S.length := Nat.lt_of_lt_of_le (by decide) hs.2.1
  apply (projLaw p).upper
  intro J _
  let b := gameAnchorAcceptBool p g A J
  refine Rat.le_trans ((chalLaw p hs).mono (k := fun B =>
    if b B then Frac.ofDiv 1 (accFiber S p.tau b B a).length else 0) ?_)
    (rowBudget S p.K p.tau a ha sp b).2
  intro B hB
  change (afterAnchor S g A J B).E (fun rs =>
    hit (b B && sameVecBool p.tau (getMatRow B a) (rs a))) ≤ _
  by_cases ok : b B = true
  · simp only [ok, Bool.true_and, ↓reduceIte]
    rw [afterE ok]
    exact repeatConditional hs.1 (matMem hB) ok ha
  simp only [Bool.eq_false_iff.mpr ok,Bool.false_and, ↓reduceIte, Bool.false_eq_true]
  exact leEq ((afterLaw hs g A J hB).const _)

theorem expectedCalls_le (hs : ChallengeAlphabet p S) (g : InteractiveResamplingGame p)
    (A : Mat) : expectedCalls S g A ≤ ((p.K + 1 : Nat) : Frac) := by
  have sp : 0 < S.length := Nat.lt_of_lt_of_le (by decide) hs.2.1
  have h : sumFrac p.K (fun _ => (1 : Frac)) ≤ (p.K : Frac) :=
    ((Frac.eqv_iff_le_and_ge _ _).mp (sumFrac_const_one _)).1
  unfold expectedCalls
  refine Frac.le_trans (Frac.add_le_add (Frac.le_refl _) (Frac.le_trans (sumFrac_le ?_) h)) ?_
  · intro a ha
    apply valLE.mpr
    apply (projLaw p).upper
    intro J _
    exact (rowBudget S p.K p.tau a ha sp (gameAnchorAcceptBool p g A J)).1
  · rw [valLE, vAdd, vOne, vNat, vNat, Rat.natCast_add, Rat.natCast_ofNat, Rat.add_comm]
    exact Rat.le_refl

private theorem leL (u v : Frac) : val u ≤ val (u + v) := by
  rw [vAdd]
  exact Rat.le_trans (leEq (Rat.add_zero _).symm) (Rat.add_le_add_left.mpr (valNN v))

private theorem leR (u v : Frac) : val v ≤ val (u + v) := by
  rw [vAdd, Rat.add_comm, ← vAdd]
  exact leL _ _

private theorem summand (k : Nat) (f : Nat → Frac) (ha : a < k) :
    val (f a) ≤ val (sumFrac k f) := by
  induction k with
  | zero => omega
  | succ k ih =>
    rw [sumFrac]
    by_cases e : a = k
    · subst a; exact leR _ _
    exact Rat.le_trans (ih (by omega)) (leL _ _)

private theorem unionBound {d : Experiment α} (h : d.Law) (k m n : Nat) (hn : 0 < n)
    (b : α → Bool) (f : Nat → α → Bool)
    (cover : ∀ x ∈ d.support, b x → ∃ i, i < k ∧ f i x)
    (bd : ∀ i, i < k → val (d.prob (f i)) ≤ val (Frac.ofDiv m n)) :
    d.prob b ≤ Frac.ofDiv (k * m) n := by
  have step := h.mono (f := fun x => hit (b x))
    (k := fun x => sumFrac k (fun i => hit (f i x))) (by
      intro x hx
      by_cases e : b x
      · obtain ⟨i,hi,hf⟩ := cover x hx e
        rw [e,← hf]
        exact summand k (fun j => hit (f j x)) hi
      simpa [hit,e] using valNN (sumFrac k (fun i => hit (f i x))))
  rw [h.sum k (fun i x => hit (f i x))] at step
  exact Frac.le_trans (valLE.mpr step) (Frac.le_trans
    (sumFrac_le (fun i hi => valLE.mpr (bd i hi)))
    ((Frac.eqv_iff_le_and_ge _ _).mp (sumFrac_const_ofDiv k m n hn)).1)

private theorem repeatBound (hs : ChallengeAlphabet p S) (g : InteractiveResamplingGame p)
    (A : Mat) : (attempts S g A).prob (repeated g A) ≤ Frac.ofDiv p.K (S.length ^ p.tau) := by
  have sp : 0 < S.length := Nat.lt_of_lt_of_le (by decide) hs.2.1
  have bd := unionBound (attemptsLaw hs g A) p.K 1 _ (Nat.pow_pos (n := p.tau) sp)
    (repeated g A) (fun i c => accepts g A c && repeats p c i) (by
      intro c _ h
      obtain ⟨ok,ex⟩ := Bool.and_eq_true_iff.mp h
      obtain ⟨i,hi,hr⟩ := (anyRangeBool_eq_true_iff _ _).mp ex
      exact ⟨i,hi,Bool.and_eq_true_iff.mpr ⟨ok,hr⟩⟩) (fun _ hi => rowCosts hs g A hi)
  rwa [Nat.mul_one] at bd

def first (n : Nat) (b : Nat → Bool) := ((List.range n).find? b).getD 0

private theorem first_spec {b : Nat → Bool} (ex : ∃ i, i < n ∧ b i) :
    first n b < n ∧ b (first n b) := by
  obtain ⟨i,hi,hb⟩ := ex
  unfold first
  cases e : (List.range n).find? b with
  | none => exact False.elim ((List.find?_eq_none.mp e i (List.mem_range.mpr hi)) hb)
  | some j => exact ⟨List.mem_range.mp (List.mem_of_find?_eq_some e),List.find?_some e⟩

def transcript (g : InteractiveResamplingGame p) (A : Mat) (c : Coins) : Transcript where
  J := c.J
  M := c.M
  Z := g.reply A c.J (matOfCols c.M)
  fork a := setMatRow p.tau c.M a (c.rs a)
  reply a := g.reply A c.J (matOfCols (setMatRow p.tau c.M a (c.rs a)))
  j a := first p.tau fun j => decide (c.rs a j ≠ c.M j a)

theorem complete_attempt_rows {c : Coins}
    (hc : c ∈ (attempts S g A).support) (ok : complete g A c) :
    InAlphabetMat S p.K p.tau c.M ∧
    ∀ a, a < p.K → c.rs a ∈ accFiber S p.tau (gameAnchorAcceptBool p g A c.J) c.M a := by
  obtain ⟨J,_,hc⟩ := List.mem_flatMap.mp hc
  obtain ⟨B,hB,hc⟩ := List.mem_flatMap.mp hc
  obtain ⟨rs,hr,hc⟩ := List.mem_flatMap.mp hc
  have ec : c = ⟨J,B,rs⟩ := List.mem_singleton.mp hc
  subst c
  have ab : gameAnchorAcceptBool p g A J B := (Bool.and_eq_true_iff.mp ok).1
  simp only [afterAnchor,ab,↓reduceIte] at hr
  exact ⟨matMem hB,supportedRows p.K hr⟩

theorem realized {c : Coins} (hs : ChallengeAlphabet p S)
    (hc : c ∈ (attempts S g A).support) (ok : complete g A c) :
    Verified g A (transcript g A c) := by
  obtain ⟨J,B,rs⟩ := c
  obtain ⟨mb,rows⟩ := complete_attempt_rows hc ok
  obtain ⟨ab,no⟩ := Bool.and_eq_true_iff.mp ok
  change gameAnchorAcceptBool p g A J B = true at ab
  let t := transcript g A ⟨J,B,rs⟩
  have idx (a : Nat) (ha : a < p.K) : t.j a < p.tau ∧ rs a (t.j a) ≠ B (t.j a) a := by
    have ex : ∃ j, j < p.tau ∧ decide (rs a j ≠ B j a) := by
      apply Classical.byContradiction
      intro bad
      have rep : repeats p ⟨J,B,rs⟩ a := by
        apply (allRangeBool_eq_true_iff _ _).mpr
        intro j hj
        apply decide_eq_true
        exact Classical.byContradiction fun ne => bad ⟨j,hj,decide_eq_true ne⟩
      have hx := (anyRangeBool_eq_true_iff _ _).mpr ⟨a,ha,rep⟩
      rw [hx] at no
      contradiction
    have e := first_spec ex
    exact ⟨e.1,of_decide_eq_true e.2⟩
  have del (a : Nat) (ha : a < p.K) :
      delta t a ≠ 0 ∧ (-p.deltaMax ≤ delta t a ∧ delta t a ≤ p.deltaMax) ∧
        Nat.gcd (delta t a).natAbs p.q = 1 := by
    obtain ⟨hj,ne⟩ := idx a ha
    have e : delta t a = rs a (t.j a) - B (t.j a) a := by
      change setMatRow p.tau B a (rs a) (t.j a) a - B (t.j a) a = _
      simp [setMatRow,updateAt,hj]
    rw [e]
    exact ⟨by omega,hs.2.2.2 _ (vecMem (List.mem_filter.mp (rows a ha)).1 _ hj) _ (mb _ hj a ha) ne⟩
  refine ⟨alphaBounded_of_inAlphabetMat hs.2.2.1 mb,
    (checkPerColPublicIoGramBool_eq_true_iff ..).mp ab, ?_, fun a ha => (idx a ha).1,
    ?_, fun a ha => (del a ha).1,fun a ha => (del a ha).2.1,fun a ha => (del a ha).2.2⟩
  · intro a ha
    have hf := (List.mem_filter.mp (rows a ha)).2
    exact ((checkPerColPublicIoGramBool_eq_true_iff ..).mp hf).1
  intro a ha b _ ne
  change setMatRow p.tau B a (rs a) (t.j a) b = B (t.j a) b
  simp [setMatRow,updateAt,ne,(idx a ha).1]

/-- Finite, decidably comparable encoding of a reduced rational column.
Entries beyond the M stored coordinates play no role in comparisons. -/
abbrev Code := Nat × List Int

def encode (p : GramParams) (x : RefPair) : Code := (x.1,(List.range p.M).map x.2)
def decode (x : Code) : RefPair := (x.1, fun i => x.2[i]?.getD 0)

def candidate (p : GramParams) (t : Transcript) (a : Nat) :=
  encode p (canonicalReducedWitness p.M (delta t a) (dz t a))

def columns (p : GramParams) (f : Nat → Code) (a : Nat) : RefPair :=
  if a < p.K then decode (f a) else (1,fun _ => 0)

def candidates (p : GramParams) (t : Transcript) := columns p (candidate p t)

omit law in
theorem candidate_spec (s : Strict p) (h : Verified g A t) :
    (∀ a, a < p.K → Reference p A (g.commit A a) (candidates p t a)) ∧
    Matches p t (candidates p t) := by
  have both (a : Nat) (ha : a < p.K) :
      Reference p A (g.commit A a) (candidates p t a) ∧
      ∀ i, i < p.M → ((candidates p t a).1 : Int) * dz t a i =
        delta t a * (candidates p t a).2 i := by
    have d := differences s h ha
    have dm := s.delta
    obtain ⟨⟨pos,bd,cop⟩,⟨nm,_⟩,eq,op,_⟩ :=
      (pre_J_rational_pinning_or_msis p A (g.commit A a) _ _ _ _
        s.pos s.col (by omega) s.uniq (h.changed a ha) (h.changed a ha)
        (h.small a ha) (h.small a ha) d.1 d.1 d.2.2.2 d.2.2.2).2 (h.unit a ha)
    let u := canonicalReducedWitness p.M (delta t a) (dz t a)
    have e (i : Nat) (hi : i < p.M) : (candidates p t a).2 i = u.2 i := by
      simp only [candidates,columns,ha,↓reduceIte,decode,candidate,encode,List.getElem?_map,
        List.getElem?_range hi,Option.map_some,Option.getD_some,u]
    have den : (candidates p t a).1 = u.1 := by simp [candidates,columns,ha,decode,candidate,encode,u]
    refine ⟨⟨by rw [den]; exact pos,by rw [den]; exact bd,by rw [den]; exact cop,?_,?_⟩,?_⟩
    · apply Int.le_trans _ nm
      apply Int.le_of_eq
      exact sumR_congr_ext _ _ _ fun i hi => congrArg (fun z => z * z) (e i hi)
    · intro k hk
      rw [den, ← op k hk]
      exact congrArg (fun y => y % (p.q : Int)) (sumR_congr_ext _ _ _ fun i hi =>
        congrArg (A k i * ·) (e i hi))
    intro i hi
    rw [den,e i hi]
    exact eq i hi
  exact ⟨fun a ha => (both a ha).1,fun a ha => (both a ha).2⟩

def witnessCheck (g : InteractiveResamplingGame p) (A W : Mat) : Bool :=
  allRangeBool p.K fun a =>
    allRangeBool (nSis p) (fun k => decide
      (ip p.M (A k) (W a) % (p.q : Int) = g.commit A a k % (p.q : Int))) &&
    decide (sq p.M (W a) ≤ (2 * bCol p) * (2 * bCol p)) &&
    allRangeBool g.N (fun r => decide (wires g W a r = 0 ∨ wires g W a r = 1)) &&
    allRangeBool g.nPub (fun r => decide (ip p.M (g.O r) (W a) = g.U a r))

omit law in
private theorem check_iff (g : InteractiveResamplingGame p) (A W : Mat) :
    witnessCheck g A W ↔ Witness g A W := by
  simp only [witnessCheck, Witness, Short, allRangeBool_eq_true_iff, Bool.and_eq_true,
    decide_eq_true_eq, and_assoc]

def clearedCheck (p : GramParams) (t : Transcript) (W : Mat) :=
  allRangeBool p.K fun a =>
    allRangeBool p.M fun i => decide (dz t a i = delta t a * W a i)

private theorem cleared_iff (p : GramParams) (t : Transcript) (W : Mat) :
    clearedCheck p t W ↔ Cleared p t W := by
  simp only [clearedCheck,Cleared,allRangeBool_eq_true_iff,decide_eq_true_eq]

def extract (g : InteractiveResamplingGame p) (A : Mat) (c : Coins) : Option Mat :=
  let t := transcript g A c
  let W := integralCols (candidates p t)
  if complete g A c && clearedCheck p t W && witnessCheck g A W then some W else none

def runExtractor (S : List Int) (g : InteractiveResamplingGame p) (A : Mat) :=
  (attempts S g A).bind fun c => Experiment.pure (extract g A c)

omit law in
theorem extract_spec {c : Coins} {W : Mat} (hw : extract g A c = some W) :
    complete g A c ∧ Cleared p (transcript g A c) W ∧ Witness g A W := by
  unfold extract at hw
  dsimp only at hw
  split at hw
  · rename_i h
    obtain ⟨oc,cl,check⟩ := (show complete g A c ∧
        clearedCheck p (transcript g A c) (integralCols (candidates p (transcript g A c))) ∧
        witnessCheck g A (integralCols (candidates p (transcript g A c))) by
          simpa only [Bool.and_eq_true,and_assoc] using h)
    cases hw
    exact ⟨oc,(cleared_iff ..).mp cl,(check_iff ..).mp check⟩
  contradiction

theorem extractor_sound {W : Mat} (hw : some W ∈ (runExtractor S g A).support) : Witness g A W := by
  obtain ⟨c,_,hc⟩ := List.mem_flatMap.mp hw
  have e : some W = extract g A c := List.mem_singleton.mp hc
  exact (extract_spec e.symm).2.2

def consVector (g : InteractiveResamplingGame p) (A : Mat) (c : Coins) : Option Vec :=
  let t := transcript g A c
  let W := integralCols (candidates p t)
  let e := residual p t W
  if complete g A c && clearedCheck p t W then
    ((List.range p.tau).find? fun j => msisCollisionLeBool p A (betaConsUncond p) (e j)).map e
  else none

def runBcons (S : List Int) (g : InteractiveResamplingGame p) (A : Mat) :=
  (attempts S g A).bind fun c => Experiment.pure (consVector g A c)

def codeAt (g : InteractiveResamplingGame p) (A : Mat) (a : Nat) (c : Coins) :=
  candidate p (transcript g A c) a

def uniqVector (g : InteractiveResamplingGame p) (A : Mat) (c d : Coins) : Option Vec :=
  if complete g A c && complete g A d then
    let u := transcript g A c
    let v := transcript g A d
    ((List.range p.K).find? fun a => decide (candidate p u a ≠ candidate p v a)).map
      fun a => cross (delta v a) (delta u a) (dz v a) (dz u a)
  else none

def runBuniq (S : List Int) (g : InteractiveResamplingGame p) (A : Mat) :=
  (attempts S g A).bind fun c => (attempts S g A).bind fun d => Experiment.pure (uniqVector g A c d)

def won (p : GramParams) (A : Mat) (b : Int) : Option Vec → Bool
  | none => false
  | some e => msisCollisionLeBool p A b e

omit law in
theorem consWins {c : Coins} (ok : complete g A c)
    (cl : Cleared p (transcript g A c) (integralCols (candidates p (transcript g A c))))
    (ex : ∃ j, j < p.tau ∧ MSISCollisionLe p A (betaConsUncond p)
      (residual p (transcript g A c) (integralCols (candidates p (transcript g A c))) j)) :
    won p A (betaConsUncond p) (consVector g A c) := by
  let e := residual p (transcript g A c) (integralCols (candidates p (transcript g A c)))
  let b := fun j => msisCollisionLeBool p A (betaConsUncond p) (e j)
  simp only [consVector, ok, (cleared_iff ..).mpr cl, Bool.and_self, ↓reduceIte]
  change won _ _ _ (((List.range p.tau).find? b).map e)
  cases he : (List.range p.tau).find? b with
  | none =>
    obtain ⟨j,hj,col⟩ := ex
    exact False.elim (List.find?_eq_none.mp he j (List.mem_range.mpr hj)
      ((msisCollisionLeBool_eq_true_iff ..).mpr col))
  | some j => have h := List.find?_some he; exact h

omit law in
private theorem disagree {u v : Transcript} (s : Strict p) (hu : Verified g A u)
    (hv : Verified g A v) (ha : a < p.K) (ne : candidate p u a ≠ candidate p v a) :
    MSISCollisionLe p A (betaUniq p) (cross (delta v a) (delta u a) (dz v a) (dz u a)) := by
  have dm := s.delta
  have du := differences s hu ha
  have dv := differences s hv ha
  have pin := (pre_J_rational_pinning_or_msis p A (g.commit A a) _ _ _ _
    s.pos s.col (by omega) s.uniq (hv.changed a ha) (hu.changed a ha)
    (hv.small a ha) (hu.small a ha) dv.1 du.1 dv.2.2.2 du.2.2.2).1
  refine pin.resolve_right fun eq => ne (Eq.symm ?_)
  exact Prod.ext eq.2.1 (List.map_congr_left fun i hi => eq.2.2 i (List.mem_range.mp hi))

private theorem uniqWins {c d : Coins} (s : Strict p) (hs : ChallengeAlphabet p S)
    (hc : c ∈ (attempts S g A).support) (hd : d ∈ (attempts S g A).support)
    (oc : complete g A c) (od : complete g A d) (ha : a < p.K)
    (ne : codeAt g A a c ≠ codeAt g A a d) :
    won p A (betaUniq p) (uniqVector g A c d) := by
  let b := fun i => decide (codeAt g A i c ≠ codeAt g A i d)
  simp only [uniqVector,oc,od,Bool.and_self,↓reduceIte]
  change won _ _ _ (((List.range p.K).find? b).map _)
  cases he : (List.range p.K).find? b with
  | none => exact False.elim (List.find?_eq_none.mp he a (List.mem_range.mpr ha) (decide_eq_true ne))
  | some i =>
    apply (msisCollisionLeBool_eq_true_iff ..).mpr
    have h := List.find?_some he
    exact disagree s (realized hs hc oc) (realized hs hd od)
      (List.mem_range.mp (List.mem_of_find?_eq_some he)) (of_decide_eq_true h)

/-! ## Modal references and two independent attempts -/

private theorem nodupDistinct (l : List Code) : l.eraseDups.Nodup := by
  suffices ∀ n, l.length ≤ n → l.eraseDups.Nodup from this l.length (Nat.le_refl _)
  intro n
  induction n generalizing l with
  | zero =>
    intro h
    rw [List.eq_nil_of_length_eq_zero (show l.length = 0 by omega)]
    exact List.nodup_nil
  | succ n ih =>
    intro h
    cases l with
    | nil => exact List.nodup_nil
    | cons x l =>
      rw [List.eraseDups_cons,List.nodup_cons]
      exact ⟨by simp,ih _ (Nat.le_trans (List.length_filter_le _ _) (Nat.le_of_succ_le_succ h))⟩

private def peak (ms : List Frac) := ms.foldr (fun x y => if y ≤ x then x else y) 0

private def best (m : Code → Frac) (l : List Code) : Code × Frac :=
  l.foldr (fun x acc => let w := m x; if acc.2 ≤ w then (x,w) else acc) ((1,[]),0)

private def winner (m : Code → Frac) (l : List Code) := (best m l).1

private theorem bestMass (m : Code → Frac) (l : List Code) :
    (best m l).2 = peak (l.map m) := by
  induction l with
  | nil => rfl
  | cons x l ih =>
    change (if (best m l).2 ≤ m x then (x,m x) else best m l).2 =
      if peak (l.map m) ≤ m x then m x else peak (l.map m)
    rw [← ih]
    split <;> rfl

private theorem winnerSpec (m : Code → Frac) (l : List Code) :
    (l = [] ∧ winner m l = (1,[]) ∧ peak (l.map m) = 0) ∨
    (winner m l ∈ l ∧ peak (l.map m) = m (winner m l)) := by
  induction l with
  | nil => exact .inl ⟨rfl,rfl,rfl⟩
  | cons x l ih =>
    right
    have e : peak ((x :: l).map m) = if peak (l.map m) ≤ m x then m x else peak (l.map m) := rfl
    have pick : winner m (x :: l) =
        if peak (l.map m) ≤ m x then x else winner m l := by
      change (if (best m l).2 ≤ m x then (x,m x) else best m l).1 = _
      rw [← bestMass]
      split <;> rfl
    rw [e,pick]
    split
    · exact ⟨.head _,rfl⟩
    rename_i h
    rcases ih with ⟨_,_,z⟩ | ⟨mem,eq⟩
    · rw [z] at h
      exact False.elim (h (valLE.mpr (by rw [vZero]; exact valNN _)))
    exact ⟨.tail _ mem,eq⟩

private theorem peakLe (l : List Frac) (x : Frac) (hx : x ∈ l) : x ≤ peak l := by
  induction l with
  | nil => contradiction
  | cons y l ih =>
    change x ≤ if peak l ≤ y then y else peak l
    rcases List.mem_cons.mp hx with eq | mem
    · subst x
      split
      · exact Frac.le_refl _
      rename_i h
      exact valLE.mpr (Rat.le_total.resolve_right fun e => h (valLE.mpr e))
    split
    · exact Frac.le_trans (ih mem) (by assumption)
    exact ih mem

def outcomes (S : List Int) (g : InteractiveResamplingGame p) (A : Mat) (a : Nat) :=
  (((attempts S g A).support.filter (complete g A)).map (codeAt g A a)).eraseDups

def cell (g : InteractiveResamplingGame p) (A : Mat) (a : Nat) (x : Code) (c : Coins) :=
  complete g A c && decide (codeAt g A a c = x)

def mass (S : List Int) (g : InteractiveResamplingGame p) (A : Mat) (a : Nat) (x : Code) :=
  (attempts S g A).prob (cell g A a x)

def masses (S : List Int) (g : InteractiveResamplingGame p) (A : Mat) (a : Nat) :=
  (outcomes S g A a).map (mass S g A a)

/-- Fixed at the commitment state. Only the analysis enumerates this list. -/
def mode (S : List Int) (g : InteractiveResamplingGame p) (A : Mat) (a : Nat) :=
  winner (mass S g A a) (outcomes S g A a)

def modalReference (S : List Int) (g : InteractiveResamplingGame p) (A : Mat) :=
  columns p (mode S g A)

def offMode (S : List Int) (g : InteractiveResamplingGame p) (A : Mat) (a : Nat) (c : Coins) :=
  complete g A c && decide (codeAt g A a c ≠ mode S g A a)

private theorem outcomeMem {c : Coins} (hc : c ∈ (attempts S g A).support) (oc : complete g A c)
    (a : Nat) : codeAt g A a c ∈ outcomes S g A a :=
  List.mem_eraseDups.mpr (List.mem_map.mpr ⟨c,List.mem_filter.mpr ⟨hc,oc⟩,rfl⟩)

theorem mode_maximizes (hs : ChallengeAlphabet p S) (g : InteractiveResamplingGame p)
    (A : Mat) (a : Nat) (x : Code) :
    mass S g A a x ≤ mass S g A a (mode S g A a) := by
  by_cases hx : x ∈ outcomes S g A a
  case neg =>
    apply valLE.mpr
    apply (attemptsLaw hs g A).upper
    intro c hc
    have miss : ¬ cell g A a x c := by
      intro hitCell
      obtain ⟨ok,eq⟩ := Bool.and_eq_true_iff.mp hitCell
      exact hx ((of_decide_eq_true eq : codeAt g A a c = x) ▸ outcomeMem hc ok a)
    rw [show hit (cell g A a x c) = 0 by simp [hit,miss],vZero]
    exact valNN _
  rcases winnerSpec (mass S g A a) (outcomes S g A a) with ⟨z,_⟩ | ⟨_,eq⟩
  · rw [z] at hx; contradiction
  unfold mode
  rw [← eq]
  exact peakLe _ _ (List.mem_map.mpr ⟨x,hx,rfl⟩)

/-- Each modal column comes from a complete attempt, possibly a different
attempt for each row. With empty support its denominator defaults to one. -/
theorem modalReference_spec (s : Strict p) (hs : ChallengeAlphabet p S)
    (g : InteractiveResamplingGame p) (A : Mat) (ha : a < p.K) :
    let x := modalReference S g A a
    ((∀ c ∈ (attempts S g A).support, ¬ complete g A c) ∧ x.1 = 1) ∨
    (Reference p A (g.commit A a) x ∧
      ∃ c ∈ (attempts S g A).support, complete g A c ∧
        x = candidates p (transcript g A c) a ∧
        ∀ y, mass S g A a y ≤ mass S g A a (codeAt g A a c)) := by
  rcases winnerSpec (mass S g A a) (outcomes S g A a) with ⟨z,emp,_⟩ | ⟨mem,_⟩
  · left
    refine ⟨fun c hc ok => ?_,by simp [modalReference,columns,ha,mode,emp,decode]⟩
    have e := outcomeMem hc ok a
    rw [z] at e
    contradiction
  obtain ⟨c,hc,eq⟩ := List.mem_map.mp (List.mem_eraseDups.mp mem)
  obtain ⟨hc,ok⟩ := List.mem_filter.mp hc
  change codeAt g A a c = mode S g A a at eq
  have same : modalReference S g A a = candidates p (transcript g A c) a := by
    simp only [modalReference,candidates,columns,ha,↓reduceIte,← eq,codeAt]
  right
  refine ⟨?_,c,hc,ok,same,fun y => ?_⟩
  · rw [same]
    exact (candidate_spec s (realized hs hc ok)).1 a ha
  rw [eq]
  exact mode_maximizes hs g A a y

private theorem sumZero (l : List α) (f : α → Frac) (h : ∀ x ∈ l, f x = 0) :
    val (total l f) = 0 := by
  rw [vTotal, List.map_congr_left (g := fun _ => (0 : Rat)) (fun x hx => by rw [h x hx,vZero]),
    rsumConst,Rat.mul_zero]

private theorem sumSingle (l : List Code) (nd : l.Nodup) (x : Code) (hx : x ∈ l)
    (f : Code → Frac) (h : ∀ y ∈ l, x ≠ y → f y = 0) : val (total l f) = val (f x) := by
  induction l with
  | nil => contradiction
  | cons y l ih =>
    obtain ⟨ny,nd⟩ := List.nodup_cons.mp nd
    change val (f y + total l f) = _
    rw [vAdd]
    rcases List.mem_cons.mp hx with eq | mem
    · subst y
      rw [sumZero l f (fun z hz => h z (.tail _ hz) fun e => ny (e.symm ▸ hz)),Rat.add_zero]
    rw [h y (.head _) (fun e => ny (e ▸ mem)),vZero,Rat.zero_add]
    exact ih nd mem (fun z hz => h z (.tail _ hz))

private theorem totalE {d : Experiment α} (h : d.Law) (l : List β) (f : β → α → Frac) :
    d.E (fun x => total l (fun i => f i x)) = val (total l (fun i => d.eval (f i))) := by
  induction l with
  | nil => exact h.const _
  | cons y l ih =>
    unfold total at *
    simp only [List.foldr_cons,h.add,ih,vAdd]
    rfl

private theorem piEq (hs : ChallengeAlphabet p S) (g : InteractiveResamplingGame p)
    (A : Mat) (a : Nat) :
    val ((masses S g A a).foldr (· + ·) 0) = val ((attempts S g A).prob (complete g A)) := by
  let d := attempts S g A
  let l := outcomes S g A a
  have h := attemptsLaw hs g A
  have eq := totalE h l (fun i c => hit (cell g A a i c))
  simp only [masses,List.foldr_map]
  refine Eq.trans eq.symm (h.congr ?_)
  intro c hc
  by_cases ok : complete g A c
  · rw [sumSingle l (nodupDistinct _) _ (outcomeMem hc ok a) _ (by
      intro y _ ne
      simp [cell,ne,hit])]
    simp [cell,ok]
  rw [sumZero _ _ (fun y _ => by simp [cell,ok,hit])]
  simp [hit,ok]

private theorem offBound (hs : ChallengeAlphabet p S) (g : InteractiveResamplingGame p)
    (A : Mat) (a : Nat) :
    let ms := masses S g A a
    (attempts S g A).prob (offMode S g A a) ≤ Frac.sub (ms.foldr (· + ·) 0) (peak ms) := by
  let ms := masses S g A a
  have le : peak ms ≤ ms.foldr (· + ·) 0 := (modal_reference_two_attempt_disagreement_frac ms).1
  have h := attemptsLaw hs g A
  have split : val ((attempts S g A).prob (complete g A)) =
      val (mass S g A a (mode S g A a)) + val ((attempts S g A).prob (offMode S g A a)) := by
    refine Eq.trans (h.congr (k := fun c => hit (cell g A a (mode S g A a) c) +
        hit (offMode S g A a c)) ?_) (h.add _ _)
    intro c _
    by_cases e : codeAt g A a c = mode S g A a <;>
      simp [offMode,cell,e,hit,Rat.zero_add,Rat.add_zero]
  have mx : val (peak ms) ≤ val (mass S g A a (mode S g A a)) := by
    rcases winnerSpec (mass S g A a) (outcomes S g A a) with ⟨_,_,z⟩ | ⟨_,eq⟩
    · change val (peak ((outcomes S g A a).map _)) ≤ _
      rw [z,vZero]; exact valNN _
    exact leEq (congrArg val eq)
  apply valLE.mpr
  apply (Rat.add_le_add_left (c := val (peak ms))).mp
  rw [vSub (valLE.mp le),piEq hs g A a,split]
  exact Rat.add_le_add_right.mpr mx

private def twice (d : Experiment α) := d.bind fun c => d.bind fun u => Experiment.pure (c,u)

private theorem twiceLaw {d : Experiment α} (h : d.Law) : (twice d).Law :=
  h.bind fun _ _ => h.bind fun _ _ => lawPure _

private theorem independent {d : Experiment α} (h : d.Law) (b : α → Bool) :
    (twice d).E (fun z => hit (b z.1 && b z.2)) = val (d.prob b * d.prob b) := by
  rw [vMul]
  refine Eq.trans (h.congr (k := fun c => d.prob b * hit (b c)) ?_) (h.mul _ _)
  intro c _
  change d.E (fun u => hit (b c && b u)) = _
  cases e : b c
  · simp only [Bool.false_and,h.const,vMul,hit,Bool.false_eq_true,↓reduceIte,vZero,Rat.mul_zero]
  simp only [Bool.true_and,vMul,show hit true = 1 from rfl,vOne,Rat.mul_one]
  rfl

private theorem totalMember (l : List α) (f : α → Frac) (x : α) (hx : x ∈ l) :
    val (f x) ≤ val (total l f) := by
  induction l with
  | nil => contradiction
  | cons y l ih =>
    change _ ≤ val (f y + total l f)
    rcases List.mem_cons.mp hx with eq | mem
    · subst y; exact leL _ _
    exact Rat.le_trans (ih mem) (leR _ _)

theorem two_attempt_disagreement_le (s : Strict p) (hs : ChallengeAlphabet p S)
    (g : InteractiveResamplingGame p) (A : Mat) (ha : a < p.K) :
    let ms := masses S g A a
    let pi := ms.foldr (· + ·) 0
    Frac.sub (pi * pi) (ms.foldr (fun x z => x * x + z) 0) ≤
      (runBuniq S g A).prob (won p A (betaUniq p)) := by
  let d := attempts S g A
  let l := outcomes S g A a
  let both := fun (z : Coins × Coins) => hit (complete g A z.1 && complete g A z.2)
  let same := fun x (z : Coins × Coins) => hit (cell g A a x z.1 && cell g A a x z.2)
  let diag := fun z => total l (fun x => same x z)
  let win := fun z : Coins × Coins => hit (won p A (betaUniq p) (uniqVector g A z.1 z.2))
  have h := attemptsLaw hs g A
  have h2 := twiceLaw h
  have bd : (twice d).E both ≤ (twice d).E diag + (twice d).E win := by
    rw [← h2.add]
    apply h2.mono
    intro z hz
    obtain ⟨c,hc,hz⟩ := List.mem_flatMap.mp hz
    obtain ⟨u,hu,hz⟩ := List.mem_flatMap.mp hz
    have e : z = (c,u) := List.mem_singleton.mp hz
    subst z
    by_cases ok : complete g A c && complete g A u
    · obtain ⟨oc,ou⟩ := Bool.and_eq_true_iff.mp ok
      by_cases eq : codeAt g A a c = codeAt g A a u
      · apply Rat.le_trans _ (leL _ _)
        have mem := outcomeMem hc oc a
        have hitEq : both (c,u) = same (codeAt g A a c) (c,u) := by
          simp [both,same,cell,eq,oc,ou]
        rw [hitEq]
        exact totalMember l (fun x => same x (c,u)) _ mem
      have hw := uniqWins s hs hc hu oc ou ha eq
      have eqv : both (c,u) = win (c,u) := by simp [both,win,oc,ou,hw]
      rw [eqv]
      exact leR _ _
    change val (hit (complete g A c && complete g A u)) ≤ _
    rw [show hit (complete g A c && complete g A u) = 0 by simp [hit,ok],vZero]
    exact valNN _
  have eqDiag : (twice d).E diag =
      val ((masses S g A a).foldr (fun x z => x * x + z) 0) := by
    rw [show (twice d).E diag = _ from totalE h2 l same]
    simp only [masses,List.foldr_map]
    change val (total l _) = val (total l (fun x => mass S g A a x * mass S g A a x))
    rw [vTotal,vTotal]
    exact congrArg List.sum (List.map_congr_left fun x _ => independent h (cell g A a x))
  apply vSubLe
  rw [vMul,piEq hs g A a,← vMul,← independent h,← eqDiag]
  exact bd

/-! ## Tests on the original, unconditioned challenges -/

private theorem hitLe {b c : Bool} (h : b → c) : val (hit b) ≤ val (hit c) := by
  by_cases e : b
  · rw [e,h e]; exact Rat.le_refl
  rw [show hit b = 0 by simp [hit,e],vZero]
  exact valNN _

private theorem testBound {d : Experiment α} (h : d.Law) {b : α → Bool} {r : Frac}
    (k : (∃ x, b x) → ∃ f : α → Bool, (∀ x, b x → f x) ∧ val (d.prob f) ≤ val r) :
    val (d.prob b) ≤ val r := by
  by_cases ex : ∃ x, b x
  · obtain ⟨f,cov,bd⟩ := k ex
    exact Rat.le_trans (h.mono (k := fun x => hit (f x)) fun x _ => hitLe (cov x)) bd
  apply h.upper
  intro x _
  rw [show hit (b x) = 0 by simp [hit,show ¬ b x from fun hx => ex ⟨x,hx⟩],vZero]
  exact valNN _

def fractionalCheck (p : GramParams) (x : RefPair) :=
  anyRangeBool p.M fun i => decide (¬ ((x.1 : Int) ∣ x.2 i))

def fracTest (p : GramParams) (x : RefPair) (J : Mat) :=
  fractionalCheck p x && decide
    (sq p.nProj (fun r => ctrMod p.q (ip p.M (J r) (modImage p x))) ≤ p.bProj * p.bProj)

def anyFrac (p : GramParams) (x : Nat → RefPair) (J : Mat) :=
  anyRangeBool p.K fun a => fracTest p (x a) J

def integralCheck (p : GramParams) (x : Nat → RefPair) :=
  allRangeBool p.K fun a => allRangeBool p.M fun i =>
    decide (((x a).1 : Int) * integralCols x a i = (x a).2 i)

def gramTest (g : InteractiveResamplingGame p) (x : Nat → RefPair) (G M : Mat) :=
  let D := gramError g (integralCols x) G
  integralCheck p x &&
  allRangeBool p.K (fun i => allRangeBool p.K fun j => decide (D i j = D j i)) &&
  anyRangeBool p.K (fun i => anyRangeBool p.K fun j => decide (D i j ≠ 0)) &&
  gramZeroBool p.K p.tau D M

def nzRow (p : GramParams) (E : Mat) (r : Nat) :=
  anyRangeBool p.K fun a => decide (E r a ≠ 0)

def portTest (g : InteractiveResamplingGame p) (x : Nat → RefPair) (M : Mat) :=
  let E := portError g (integralCols x)
  integralCheck p x && anyRangeBool g.nPub (nzRow p E) &&
    allRangeBool g.nPub fun r => allRangeBool p.tau fun j => decide (ip p.K (M j) (E r) = 0)

private theorem frac_iff (p : GramParams) (x : RefPair) (J : Mat) :
    fracTest p x J ↔ Fractional p x ∧ Pass p x J := by
  simp only [fracTest,fractionalCheck,Bool.and_eq_true,anyRangeBool_eq_true_iff,
    decide_eq_true_eq,Fractional,Pass]

omit law in
theorem gram_iff (g : InteractiveResamplingGame p) (x : Nat → RefPair) (G M : Mat) :
    gramTest g x G M ↔ Integral p x ∧ GramEscape p (gramError g (integralCols x) G) M := by
  simp only [gramTest,integralCheck,Integral,GramEscape,gramZeroBool,IsSymm,IsNonzeroMat,
    Bool.and_eq_true,allRangeBool_eq_true_iff,anyRangeBool_eq_true_iff,decide_eq_true_eq,and_assoc]
  exact ⟨fun ⟨i,s,n,z⟩ => ⟨i,fun a b ha hb => s a ha b hb,n,z⟩,
    fun ⟨i,s,n,z⟩ => ⟨i,fun a ha b hb => s a b ha hb,n,z⟩⟩

omit law in
private theorem port_iff (g : InteractiveResamplingGame p) (x : Nat → RefPair) (M : Mat) :
    portTest g x M ↔ Integral p x ∧ PortEscape g (portError g (integralCols x)) M := by
  simp only [portTest,integralCheck,Integral,PortEscape,nzRow,IsNonzeroVec,
    Bool.and_eq_true,allRangeBool_eq_true_iff,anyRangeBool_eq_true_iff,decide_eq_true_eq,and_assoc]

end

/-- A bound on a fixed reference, chosen independently of the fresh draw.
No conditioning on the header or the success of the prover is permitted. -/
def Clearing (p : GramParams) [ProjectionLaw p] (num den : Nat) : Prop :=
  0 < den ∧ ∀ {A c x}, Reference p A c x →
    (projections p).prob (fracTest p x) ≤ Frac.ofDiv num den

private theorem clearingUnion [ProjectionLaw p] {num den : Nat} (clear : Clearing p num den)
    (x : Nat → RefPair) {C : Mat} (refs : ∀ i, i < p.K → Reference p A (C i) (x i)) :
    (projections p).prob (anyFrac p x) ≤ Frac.ofDiv (p.K * num) den :=
  unionBound (projLaw p) p.K num den clear.1 (anyFrac p x) (fun i => fracTest p (x i))
    (fun _ _ h => (anyRangeBool_eq_true_iff _ _).mp h)
    (fun i hi => valLE.mp (clear.2 (refs i hi)))

/-- Outer-to-inner order as in the CPU contraction. -/
def tensorMatrix (n₂ n₃ : Nat) (U V W : Mat) : Mat :=
  fun r i => U r (i / n₃ / n₂) * V r (i / n₃ % n₂) * W r (i % n₃)

private def tensorSamples (n₁ n₂ n₃ R : Nat) : List Mat :=
  (matrices bin n₁ R).flatMap fun U => (matrices bin n₂ R).flatMap fun V =>
    (matrices bin n₃ R).map (tensorMatrix n₂ n₃ U V)

private theorem tensorSize (a b c r : Nat) :
    (tensorSamples a b c r).length = 4 ^ (r * (a+b+c)) := by
  simp only [tensorSamples, List.length_flatMap, List.length_map, matSize, nconst,
    show bin.length = 4 from rfl, Nat.mul_add, Nat.pow_add, Nat.mul_assoc,
    Nat.mul_comm r a, Nat.mul_comm r b, Nat.mul_comm r c]

/-- Three independent matrices. Multiplicities of zero and repeated
tensor products are retained by the finite draw. -/
@[instance_reducible] def tensorBin1 (p : GramParams) (a b c : Nat) : ProjectionLaw p where
  samples := tensorSamples a b c p.nProj
  nonempty := by rw [tensorSize]; exact Nat.pow_pos (by decide)

private theorem mapSumMono (xs : List α) (f g : α → Nat) (h : ∀ x, f x ≤ g x) :
    (xs.map f).sum ≤ (xs.map g).sum := by
  induction xs with
  | nil => exact Nat.le_refl _
  | cons x xs ih => exact Nat.add_le_add (h x) ih

/-- Transfer a product count to the actual probability in the rewinding
experiment. The cover only has to hold for a fractional fixed reference. -/
theorem tensorClearingOfCount (p : GramParams) (a b c : Nat)
    (pass : RefPair → Mat → Mat → Mat → Bool)
    (cover : ∀ x U V W, Pass p x (tensorMatrix b c U V W) → pass x U V W)
    (bound : ∀ {A C x}, Reference p A C x → Fractional p x →
      Frac.ofDiv (sumBin1MatNat a p.nProj fun U => sumBin1MatNat b p.nProj fun V =>
        sumBin1MatNat c p.nProj fun W => if pass x U V W then 1 else 0)
          (4 ^ (p.nProj * (a+b+c))) ≤ Frac.ofDiv (7^p.nProj) (8^p.nProj)) :
    @Clearing p (tensorBin1 p a b c) (7^p.nProj) (8^p.nProj) := by
  letI := tensorBin1 p a b c
  refine ⟨Nat.pow_pos (by decide), ?_⟩
  intro A C x ref
  apply valLE.mpr
  apply testBound (projLaw p)
  rintro ⟨J,hJ⟩
  refine ⟨fracTest p x, fun _ h => h, ?_⟩
  apply valLE.mp
  change (draw (tensorSamples a b c p.nProj)).prob _ ≤ _
  apply Frac.le_trans _ (bound ref ((frac_iff ..).mp hJ).1)
  apply valLE.mpr
  rw [drawProb _ _ (by rw [tensorSize]; exact Nat.pow_pos (by decide)), countMap, tensorSize]
  apply valLE.mp
  have mono {m n d : Nat} (h : m ≤ n) : Frac.ofDiv m d ≤ Frac.ofDiv n d := by
    unfold Frac.ofDiv
    split
    · exact Nat.mul_le_mul_right _ h
    · exact Frac.le_refl _
  apply mono
  simp only [tensorSamples, nflat, List.map_map, Function.comp_def]
  simp only [← nbin, ← nmat]
  apply mapSumMono
  intro U
  apply mapSumMono
  intro V
  apply mapSumMono
  intro W
  split
  · rename_i h
    simp only [cover x U V W ((frac_iff ..).mp h).2, ↓reduceIte, Nat.le_refl]
  · exact Nat.zero_le _

theorem denseClearing (s : Strict p) : Clearing p 1 (2 ^ p.nProj) := by
  refine ⟨Nat.pow_pos (by decide), ?_⟩
  intro A c x ref
  apply valLE.mpr
  apply testBound (projLaw p)
  rintro ⟨J, hj⟩
  obtain ⟨i, hi, nd⟩ := ((frac_iff ..).mp hj).1
  have nonunit : x.1 ≠ 1 := by
    intro u
    change ¬ ((x.1 : Int) ∣ x.2 i) at nd
    rw [u] at nd
    exact nd (by simp)
  have two : 2 ≤ x.1 := by have pos := ref.pos; omega
  have bc := s.col
  have coord := abs_le_of_sq_le _ (2 * bCol p) (by omega)
    (Int.le_trans (coord_sq_le_sq _ _ i hi) ref.norm)
  have bd := (bin1_disjoint_coset_fractional_clearing p.q p.nProj p.M x.1 i
    p.deltaMax p.bProj (bCol p) x.2 s.modulus s.odd two ref.small ref.unit hi s.proj bc
    coord nd s.margin).2.2.1.2
  refine ⟨fun B => decide (sq p.nProj (fun r => ctrMod p.q (ip p.M (B r) (modImage p x))) ≤
    p.bProj * p.bProj), fun B h => decide_eq_true ((frac_iff ..).mp h).2, ?_⟩
  rw [projections, show (denseBin1 p).samples = matrices bin p.M p.nProj from rfl,
    matProb _ _ _ (by decide), nbin, Nat.mul_comm p.M, show bin.length = 4 from rfl]
  apply valLE.mp
  have pos : 0 < 2 ^ p.nProj := Nat.pow_pos (by decide)
  rw [show Frac.ofDiv 1 (2 ^ p.nProj) = Frac.twoNeg p.nProj by
    simp only [Frac.ofDiv, pos, ↓reduceDIte, Frac.twoNeg]]
  exact bd

theorem fracRowBound (s : Strict p) (hs : ChallengeAlphabet p S)
    (g : InteractiveResamplingGame p) (A : Mat) (ha : a < p.K) :
    (projections p).prob (fracTest p (modalReference S g A a)) ≤
      Frac.ofDiv 1 (2 ^ p.nProj) := by
  apply valLE.mpr
  let x := modalReference S g A a
  apply testBound (projLaw p)
  rintro ⟨J,hj⟩
  obtain ⟨i,hi,nd⟩ := ((frac_iff ..).mp hj).1
  have nonunit : x.1 ≠ 1 := by
    intro u
    change ¬ ((x.1 : Int) ∣ x.2 i) at nd
    rw [u] at nd
    exact nd (by simp)
  obtain ⟨ref,_⟩ := (modalReference_spec s hs g A ha).resolve_left fun e => nonunit e.2
  exact ⟨fracTest p x, fun _ h => h, valLE.mp ((denseClearing s).2 ref)⟩

theorem fracBound (s : Strict p) (hs : ChallengeAlphabet p S)
    (g : InteractiveResamplingGame p) (A : Mat) :
    (projections p).prob (anyFrac p (modalReference S g A)) ≤ Frac.ofDiv p.K (2 ^ p.nProj) := by
  have bd := unionBound (projLaw p) p.K 1 (2 ^ p.nProj) (Nat.pow_pos (by decide))
    (anyFrac p (modalReference S g A)) (fun i => fracTest p (modalReference S g A i))
    (fun _ _ h => (anyRangeBool_eq_true_iff _ _).mp h) (fun _ hi => valLE.mp (fracRowBound s hs g A hi))
  rwa [Nat.mul_one] at bd

private theorem gramBound (hs : ChallengeAlphabet p S) (ht : 1 ≤ p.tau)
    (g : InteractiveResamplingGame p) (x : Nat → RefPair) (G : Mat) :
    val ((challenges p S).prob (gramTest g x G)) ≤ val (epsGramExact S.length p.tau) := by
  apply testBound (chalLaw p hs)
  rintro ⟨M,h⟩
  obtain ⟨sym,nz,_⟩ := ((gram_iff ..).mp h).2
  let D := gramError g (integralCols x) G
  refine ⟨gramZeroBool p.K p.tau D,fun _ e => (Bool.and_eq_true_iff.mp e).2,?_⟩
  have len := hs.2.1
  rw [challenges,matProb _ _ _ (by omega)]
  exact valLE.mp (gram_zero_prob_theorem_2_1 S hs.1 len p.K p.tau ht D sym nz).1

private theorem portBound (hs : ChallengeAlphabet p S) (g : InteractiveResamplingGame p)
    (x : Nat → RefPair) :
    val ((challenges p S).prob (portTest g x)) ≤ val (Frac.ofDiv 1 (S.length ^ p.tau)) := by
  apply testBound (chalLaw p hs)
  rintro ⟨M,h⟩
  let E := portError g (integralCols x)
  have nonzero : anyRangeBool g.nPub (nzRow p E) := (Bool.and_eq_true_iff.mp
    (Bool.and_eq_true_iff.mp h).1).2
  let r := first g.nPub (nzRow p E)
  have hr := first_spec ((anyRangeBool_eq_true_iff _ _).mp nonzero)
  have nz : IsNonzeroVec p.K (E r) := by
    simpa only [nzRow,anyRangeBool_eq_true_iff,decide_eq_true_eq,IsNonzeroVec,r] using hr.2
  refine ⟨fun B => allRangeBool p.tau (fun j => decide (ip p.K (B j) (E r) = 0)), ?_, ?_⟩
  · intro B hb
    exact (allRangeBool_eq_true_iff ..).mpr fun j hj =>
      decide_eq_true (((port_iff ..).mp hb).2.2 r hr.1 j hj)
  have len := hs.2.1
  rw [challenges,matProb _ _ _ (by omega)]
  exact valLE.mp (countMatLinearZero_le S hs.1 (by omega) p.K p.tau (E r) nz).2

/-! ## Exhaustion of the accepting mass -/

theorem accepting_attempt_cases [ProjectionLaw p] (s : Strict p) (hs : ChallengeAlphabet p S)
    {c : Coins} (hc : c ∈ (attempts S g A).support) (ac : accepts g A c) :
    let x := modalReference S g A
    (extract g A c).isSome ∨ repeated g A c ∨ anyFrac p x c.J ∨
    gramTest g x (g.header A c.J).2 c.M ∨ portTest g x c.M ∨
    won p A (betaConsUncond p) (consVector g A c) ∨
    ∃ a, a < p.K ∧ offMode S g A a c := by
  by_cases rep : anyRangeBool p.K (repeats p c)
  · exact .inr (.inl (Bool.and_eq_true_iff.mpr ⟨ac,rep⟩))
  have oc : complete g A c := by simp [complete,ac,rep]
  by_cases diff : ∃ a, a < p.K ∧ offMode S g A a c
  · exact .inr (.inr (.inr (.inr (.inr (.inr diff)))))
  let t := transcript g A c
  have eq : modalReference S g A = candidates p t := by
    funext a
    by_cases ha : a < p.K
    · have m : codeAt g A a c = mode S g A a := by
        apply Classical.byContradiction
        intro ne
        exact diff ⟨a,ha,by simp [offMode,oc,ne]⟩
      simp only [modalReference,candidates,columns,ha,↓reduceIte,← m,codeAt,t]
    simp [modalReference,candidates,columns,ha]
  have ht := realized hs hc oc
  obtain ⟨refs,m⟩ := candidate_spec s ht
  dsimp only
  rw [eq]
  rcases theorem2_strict_deterministic_affine_extraction s ht _ refs with
    ⟨_,cl,w⟩ | (⟨a,ha,col⟩ | ⟨integ,ex⟩) | ⟨a,ha,fr,pass⟩ | gram | port
  · left
    simp only [extract,oc,(cleared_iff ..).mpr cl,(check_iff ..).mpr w,Bool.and_self,
      ↓reduceIte,Option.isSome_some]
  · obtain ⟨i,hi,ne⟩ := col.1
    exact False.elim (ne (by unfold cross; rw [m a ha i hi,Int.sub_self]; exact Int.dvd_zero _))
  · have cl := (clearRows s ht refs m integ).1
    exact .inr (.inr (.inr (.inr (.inr (.inl (consWins oc cl ex))))))
  · exact .inr (.inr (.inl ((anyRangeBool_eq_true_iff ..).mpr
      ⟨a,ha,(frac_iff ..).mpr ⟨fr,pass⟩⟩)))
  · exact .inr (.inr (.inr (.inl ((gram_iff ..).mpr gram))))
  exact .inr (.inr (.inr (.inr (.inl ((port_iff ..).mpr port)))))

def acceptance [ProjectionLaw p] (S : List Int) (g : InteractiveResamplingGame p) (A : Mat) :=
  (projections p).eval fun J => (challenges p S).prob (gameAnchorAcceptBool p g A J)

def concreteKeyAccount (p : GramParams) (S : List Int) (g : InteractiveResamplingGame p)
    (A : Mat) : KeyResamplingAccount p.K where
  epsKey := acceptance S g A
  epsExtKey := (runExtractor S g A).prob Option.isSome
  repeatKey := (attempts S g A).prob (repeated g A)
  fracSurvKey := (projections p).prob (anyFrac p (modalReference S g A))
  badGramKey := (projections p).eval fun J =>
    (challenges p S).prob (gramTest g (modalReference S g A) (g.header A J).2)
  badPortKey := (challenges p S).prob (portTest g (modalReference S g A))
  advConsKey := (runBcons S g A).prob (won p A (betaConsUncond p))
  advUniqKey := (runBuniq S g A).prob (won p A (betaUniq p))
  rowCandMass := masses S g A

private theorem pushL {x y z : Frac} (h : val x ≤ val y) : val x ≤ val (y + z) :=
  Rat.le_trans h (leL _ _)

private theorem pointwise {b e r f u v w : Bool} (k : Nat) (off : Nat → Bool)
    (h : b → e ∨ r ∨ f ∨ u ∨ v ∨ w ∨ ∃ a, a < k ∧ off a) :
    val (hit b) ≤ val (hit e + hit r + hit f + hit u + hit v + hit w +
      sumFrac k (fun a => hit (off a))) := by
  by_cases ok : b
  case neg =>
    rw [show hit b = 0 by simp [hit,ok],vZero]
    exact valNN _
  rcases h ok with he|hr|hf|hu|hv|hw|⟨a,ha,ho⟩
  · rw [ok,← he]
    exact pushL (pushL (pushL (pushL (pushL (leL _ _)))))
  · rw [ok,← hr]
    exact pushL (pushL (pushL (pushL (pushL (leR _ _)))))
  · rw [ok,← hf]
    exact pushL (pushL (pushL (pushL (leR _ _))))
  · rw [ok,← hu]
    exact pushL (pushL (pushL (leR _ _)))
  · rw [ok,← hv]
    exact pushL (pushL (leR _ _))
  · rw [ok,← hw]
    exact Rat.le_trans (leR _ _) (leL _ _)
  rw [ok,← ho]
  exact Rat.le_trans (summand k (fun i => hit (off i)) ha) (leR _ _)

private theorem partitionBound (s : Strict p) (hs : ChallengeAlphabet p S)
    (g : InteractiveResamplingGame p) (A : Mat) :
    let b := concreteKeyAccount p S g A
    b.epsKey ≤ b.epsExtKey + b.repeatKey + b.fracSurvKey +
      b.badGramKey + b.badPortKey + b.advConsKey + sumFrac p.K (rowOffModeMass b) := by
  let b := concreteKeyAccount p S g A
  let d := attempts S g A
  let x := modalReference S g A
  have h := attemptsLaw hs g A
  have ac : d.E (fun c => hit (accepts g A c)) = val b.epsKey :=
    anchorE hs g A (fun J M => hit (gameAnchorAcceptBool p g A J M))
  have fr : d.E (fun c => hit (anyFrac p x c.J)) = val b.fracSurvKey :=
    (anchorE hs g A (fun J _ => hit (anyFrac p x J))).trans
      ((projLaw p).congr fun J _ => (chalLaw p hs).const _)
  have gr : d.E (fun c => hit (gramTest g x (g.header A c.J).2 c.M)) = val b.badGramKey :=
    anchorE hs g A (fun J M => hit (gramTest g x (g.header A J).2 M))
  have po : d.E (fun c => hit (portTest g x c.M)) = val b.badPortKey :=
    (anchorE hs g A (fun _ M => hit (portTest g x M))).trans ((projLaw p).const _)
  have step : d.E (fun c => hit (accepts g A c)) ≤ d.E (fun c =>
      hit (extract g A c).isSome + hit (repeated g A c) + hit (anyFrac p x c.J) +
      hit (gramTest g x (g.header A c.J).2 c.M) + hit (portTest g x c.M) +
      hit (won p A (betaConsUncond p) (consVector g A c)) +
      sumFrac p.K (fun a => hit (offMode S g A a c))) :=
    h.mono fun c hc => pointwise p.K (fun a => offMode S g A a c)
      (fun ok => accepting_attempt_cases s hs hc ok)
  rw [ac,h.add,h.add,h.add,h.add,h.add,h.add,fr,gr,po,
      h.sum p.K (fun i c => hit (offMode S g A i c))] at step
  apply valLE.mpr
  simp only [vAdd]
  exact Rat.le_trans step (Rat.add_le_add_left.mpr (valLE.mp
    (sumFrac_le fun a ha => offBound hs g A a)))

/-- The per-key account follows from the experiment and scalar hypotheses.
There is no premise about the prover's success, its fibers or its modes. -/
theorem concreteKeyAccount_valid (s : Strict p) (hs : ChallengeAlphabet p S)
    (ht : 1 ≤ p.tau) (g : InteractiveResamplingGame p) (A : Mat) :
    ValidKeyResamplingAccount p.K S.length p.tau p.nProj (concreteKeyAccount p S g A) := by
  refine ⟨repeatBound hs g A, fracBound s hs g A, ?_,
    valLE.mpr (portBound hs g _), fun _ ha => two_attempt_disagreement_le s hs g A ha,
    partitionBound s hs g A⟩
  exact valLE.mpr ((projLaw p).upper fun J _ => gramBound hs ht g _ (g.header A J).2)

/-! ## Call counts and key averaging -/

private theorem finishCalls {d : Experiment α} (h : d.Law) (f : α → β) :
    val (d.bind (fun x => Experiment.pure (f x))).calls = val d.calls := by
  change val (d.calls + d.eval (fun _ => 0)) = _
  rw [vAdd,show val (d.eval (fun _ => 0)) = _ from h.const 0,vZero,Rat.add_zero]

private def anchors (p : GramParams) [ProjectionLaw p] (S : List Int) :=
  (projections p).bind fun J => (challenges p S).bind fun M => Experiment.pure (J,M)

section
variable [law : ProjectionLaw p]

private theorem attemptCost (hs : ChallengeAlphabet p S) (g : InteractiveResamplingGame p)
    (A : Mat) : val (attempts S g A).calls = val (expectedCalls S g A) := by
  let cost := fun i (z : Mat × Mat) => rowCost S p (gameAnchorAcceptBool p g A z.1) z.2 i
  have h : (anchors p S).Law := (projLaw p).bind fun _ _ =>
    (chalLaw p hs).bind fun _ _ => lawPure _
  have avg : (anchors p S).E (fun z => 1 + sumFrac p.K (fun i => cost i z)) =
      val (expectedCalls S g A) := by
    rw [h.add,h.const,h.sum p.K cost,expectedCalls,vAdd]
    rfl
  refine Eq.trans ?_ avg
  let k := fun J => (challenges p S).bind fun B =>
    (afterAnchor S g A J B).bind fun rs => Experiment.pure (Coins.mk J B rs)
  change val (0 + (projections p).eval fun J => (k J).calls) = _
  rw [vAdd,vZero,Rat.zero_add]
  apply (projLaw p).congr
  intro J _
  change val (0 + (challenges p S).eval (fun B =>
    ((afterAnchor S g A J B).bind fun rs => Experiment.pure (Coins.mk J B rs)).calls)) = _
  rw [vAdd,vZero,Rat.zero_add]
  apply (chalLaw p hs).congr
  intro B hb
  exact finishCalls (afterLaw hs g A J hb) (Coins.mk J B)

theorem run_calls (hs : ChallengeAlphabet p S) (g : InteractiveResamplingGame p) (A : Mat) :
    (runExtractor S g A).calls ≤ ((p.K + 1 : Nat) : Frac) ∧
    (runBcons S g A).calls ≤ ((p.K + 1 : Nat) : Frac) ∧
    (runBuniq S g A).calls ≤ ((2 * (p.K + 1) : Nat) : Frac) := by
  have h := attemptsLaw hs g A
  have cost := attemptCost hs g A
  have bd := valLE.mp (expectedCalls_le hs g A)
  have one := Rat.le_trans (leEq cost) bd
  refine ⟨valLE.mpr (Rat.le_trans (leEq (finishCalls h (extract g A))) one),
    valLE.mpr (Rat.le_trans (leEq (finishCalls h (consVector g A))) one), ?_⟩
  let d := attempts S g A
  have second : d.E (fun c => (d.bind fun u => Experiment.pure (uniqVector g A c u)).calls)
      = val d.calls :=
    (h.congr (k := fun _ => d.calls) (fun c _ => finishCalls h (uniqVector g A c))).trans
      (h.const _)
  apply valLE.mpr
  change val (d.calls + d.eval (fun c =>
    (d.bind fun u => Experiment.pure (uniqVector g A c u)).calls)) ≤ _
  unfold Experiment.E at second
  rw [vAdd,second,vNat,Nat.two_mul,Rat.natCast_add,← vNat]
  exact plus one one

end

def keyAvg (keys : List Mat) (f : Mat → Frac) :=
  Frac.ofDiv 1 keys.length * sumFrac keys.length (fun i => f (keys[i]?.getD (fun _ _ => 0)))

/-- A uniform bound over the actual fibers for the auxiliary per-fiber
statement of the accounting theorem. The game call counts use the average
over anchors proved in run_calls. -/
private def largestFiber (S : List Int) (g : InteractiveResamplingGame p) (A : Mat) (a : Nat) :=
  listMaxNat ((anchors p S).support.map fun z =>
    (accFiber S p.tau (gameAnchorAcceptBool p g A z.1) z.2 a).length)

private theorem largestFiber_le (S : List Int) (g : InteractiveResamplingGame p) (A : Mat) (a : Nat) :
    largestFiber S g A a ≤ S.length ^ p.tau := by
  unfold largestFiber
  induction (anchors p S).support with
  | nil => exact Nat.zero_le _
  | cons z l ih =>
    have le : (accFiber S p.tau (gameAnchorAcceptBool p g A z.1) z.2 a).length ≤
        S.length ^ p.tau := by rw [← vecSize]; exact List.length_filter_le _ _
    simp only [List.map_cons,listMaxNat]
    split <;> assumption

/-- Theorem 3 for an arbitrary fixed-tape resettable prover. All four
probabilities are computed from the game. Frac.sub clips at zero, so the
squared inequality also holds when the statistical budget exceeds acceptance. -/
theorem theorem3_complete_interactive_rewinding_knowledge_soundness
    (p : GramParams) (S : List Int) (g : InteractiveResamplingGame p)
    (keys : List Mat) (hk : 0 < keys.length)
    (s : Strict p) (hs : ChallengeAlphabet p S) (ht : 1 ≤ p.tau) :
    let eps := keyAvg keys (acceptance S g)
    let epsExt := keyAvg keys (fun A => (runExtractor S g A).prob Option.isSome)
    let advCons := keyAvg keys (fun A => (runBcons S g A).prob (won p A (betaConsUncond p)))
    let advUniq := keyAvg keys (fun A => (runBuniq S g A).prob (won p A (betaUniq p)))
    let err := Frac.ofDiv (p.K + 1) (S.length ^ p.tau) + epsGramExact S.length p.tau +
      Frac.ofDiv p.K (2 ^ p.nProj) + advCons
    (∀ A, (runExtractor S g A).calls ≤ ((p.K + 1 : Nat) : Frac) ∧
      (runBcons S g A).calls ≤ ((p.K + 1 : Nat) : Frac) ∧
      (runBuniq S g A).calls ≤ ((2 * (p.K + 1) : Nat) : Frac)) ∧
    (∀ A W, some W ∈ (runExtractor S g A).support → Witness g A W) ∧
    Frac.sub eps (epsExt + err) * Frac.sub eps (epsExt + err) ≤
      ((p.K * p.K : Nat) : Frac) * advUniq := by
  refine ⟨run_calls hs g,fun _ _ hw => extractor_sound hw,?_⟩
  let key := fun i : Nat => keys[i]?.getD (fun _ _ => 0)
  let acct := fun i => concreteKeyAccount p S g (key i)
  let kRow := fun i => largestFiber S g (key i)
  have cs := theorem3_interactive_knowledge_soundness_cauchy_schwarz keys.length p.K
    S.length p.tau p.nProj kRow acct hk hs.2.1 (fun i _ a _ => largestFiber_le S g (key i) a)
    (fun i _ => concreteKeyAccount_valid s hs ht g (key i))
  obtain ⟨off,cover,second⟩ := cs.2.1
  have le := vSubLe _ _ _ (by rw [← vAdd]; exact valLE.mp cover)
  exact Frac.le_trans (Frac.mul_le_mul le le) second

open Spliff.Circuits Spliff.System

/-- A descriptor emitted by the builder, together with its public output bits.
The shape fixes the public input supplied to the interpreter. -/
structure CompiledInstance where
  shape : Shape
  machine : Machine shape
  key : String
  refs : Word
  out : Nat → Bool

def CompiledInstance.desc (c : CompiledInstance) := ConeDesc.ofMachine c.key c.machine

/-- Match only the active rows and ports. Zero coefficients on the padded
tail let the game commit more slots than the descriptor reads. -/
structure CompiledInstance.Matches (c : CompiledInstance) (g : InteractiveResamplingGame p)
    (a : Nat) : Prop where
  code : CodeInvariant c.machine
  slots : c.machine.m = c.shape.slots
  cover : ∀ k, FreshInputs c.machine.dag k = false → k < c.shape.ties
  outputs : c.machine.code.outputs.toList = c.refs.toList.map (fun r => (c.machine.read r).id)
  rows : c.desc.rows.length = c.desc.n
  ties : c.desc.ties ≤ c.desc.n
  width : c.desc.n ≤ p.M
  height : c.desc.n ≤ g.N
  ports : c.desc.ties + c.desc.outputs.length ≤ g.nPub
  linear : ∀ r, r < c.desc.n → ∀ i, i < p.M →
    g.L r i = paddedConeLinearOp c.desc c.shape.sample r i
  offset : ∀ r, r < c.desc.n → g.c_col a r = coneConstVec c.desc c.shape.sample r
  port : ∀ r, r < c.desc.ties + c.desc.outputs.length → ∀ i, i < p.M →
    g.O r i = paddedConePubMatrix c.desc c.shape.sample r i
  target : ∀ r, r < c.desc.ties + c.desc.outputs.length →
    g.U a r = conePubTarget c.desc c.shape.sample (fun _ => c.shape.sample) (fun _ => c.out) a r

/-- Instantiate the game's public relation for one compiled descriptor
and a vector of requested outputs. Keep the prover's message functions. -/
def compiledGame (g : InteractiveResamplingGame p) (d : ConeDesc)
    (input : Nat → Bool) (outputs : Nat → Nat → Bool) : InteractiveResamplingGame p :=
  { g with
    N := d.n
    nPub := d.ties + d.outputs.length
    L := paddedConeLinearOp d input
    c_col := fun _ => coneConstVec d input
    O := paddedConePubMatrix d input
    U := conePubTarget d input (fun _ => input) outputs }

theorem compiledGame_matches (g : InteractiveResamplingGame p) (c : CompiledInstance)
    (outputs : Nat → Nat → Bool)
    (code : CodeInvariant c.machine) (slots : c.machine.m = c.shape.slots)
    (cover : ∀ k, FreshInputs c.machine.dag k = false → k < c.shape.ties)
    (refs : c.machine.code.outputs.toList = c.refs.toList.map (fun r => (c.machine.read r).id))
    (rows : c.desc.rows.length = c.desc.n) (ties : c.desc.ties ≤ c.desc.n)
    (width : c.desc.n ≤ p.M) (a : Nat) :
    ({ c with out := outputs a } : CompiledInstance).Matches
      (compiledGame g c.desc c.shape.sample outputs) a :=
  ⟨code, slots, cover, refs, rows, ties, width, Nat.le_refl _, Nat.le_refl _,
    fun _ _ _ _ => rfl, fun _ _ => rfl, fun _ _ _ _ => rfl, fun _ _ => rfl⟩

/-- Booleanity and equality with the DAG witness concern the actual slots.
The full padded column remains bound to the commitment by `Witness`. -/
def CompiledInstance.Executes (c : CompiledInstance) (w : Vec) :=
  evalCone c.desc c.shape.sample c.out w = true ∧
  (∀ i, i < c.machine.m → w i = 0 ∨ w i = 1) ∧
  (∀ i, i < c.machine.m → w i = witnessOfDag c.machine.dag c.shape.sample i) ∧
  evalDag c.machine.dag c.shape.sample = true ∧
  ∀ j (hj : j < c.refs.size), c.out j = (c.machine.read c.refs[j]).v

theorem Witness.compiled_column {W : Mat} (hw : Witness g A W)
    (a : Nat) (ha : a < p.K) (c : CompiledInstance) (hc : c.Matches g a) :
    c.Executes (W a) := by
  obtain ⟨_,_,bits,ports⟩ := hw a ha
  have sat : evalCone c.desc c.shape.sample c.out (W a) = true := by
    refine (evalCone_padded_per_col_of_ports c.desc p.M c.shape.sample
      (fun _ => c.shape.sample) (fun _ => c.out) a (W a)
      hc.width hc.rows hc.ties ?_ ?_).2.1 (fun _ _ => rfl)
    · intro r hr
      by_cases live : r < c.desc.n
      · have eq : ip p.M (g.L r) (W a) =
            ip p.M (paddedConeLinearOp c.desc c.shape.sample r) (W a) :=
          sumR_congr_ext _ _ _ (fun i hi => congrArg (· * W a i) (hc.linear r live i hi))
        have h := bits r (Nat.lt_of_lt_of_le live hc.height)
        unfold wires perColAffineWire at h
        rw [eq, hc.offset r live] at h
        exact h
      · left
        have off : ¬ r < c.desc.rows.length := by rwa [hc.rows]
        have zero : ∀ n, sumR n (fun _ => 0) = 0 := by
          intro n
          induction n <;> simp_all only [sumR, Int.add_zero]
        simp [perColAffineWire, ip, paddedConeLinearOp, coneLinearOp, coneConstVec, off, zero]
    · intro r hr
      rw [← hc.target r hr, ← ports r (Nat.lt_of_lt_of_le hr hc.ports)]
      exact sumR_congr_ext _ _ _ (fun i hi => congrArg (· * W a i) (hc.port r hr i hi).symm)
  exact ⟨sat, evalCone_sound_over_Z c.key hc.code hc.slots hc.cover c.refs hc.outputs c.out (W a) sat⟩

/-- The same fixed-tape experiment and key average as Theorem 3. Each
successful extractor output supplies executions for all K compiled columns. -/
theorem theorem3_compiled_circuit_knowledge_soundness
    (p : GramParams) (S : List Int) (g : InteractiveResamplingGame p)
    (keys : List Mat) (hk : 0 < keys.length)
    (s : Strict p) (hs : ChallengeAlphabet p S) (ht : 1 ≤ p.tau)
    (C : Nat → CompiledInstance) (hc : ∀ a, a < p.K → (C a).Matches g a) :
    let eps := keyAvg keys (acceptance S g)
    let epsExt := keyAvg keys (fun A => (runExtractor S g A).prob Option.isSome)
    let advCons := keyAvg keys (fun A => (runBcons S g A).prob (won p A (betaConsUncond p)))
    let advUniq := keyAvg keys (fun A => (runBuniq S g A).prob (won p A (betaUniq p)))
    let err := Frac.ofDiv (p.K + 1) (S.length ^ p.tau) + epsGramExact S.length p.tau +
      Frac.ofDiv p.K (2 ^ p.nProj) + advCons
    (∀ A W, some W ∈ (runExtractor S g A).support →
      Witness g A W ∧ ∀ a, a < p.K → (C a).Executes (W a)) ∧
    Frac.sub eps (epsExt + err) * Frac.sub eps (epsExt + err) ≤
      ((p.K * p.K : Nat) : Frac) * advUniq := by
  obtain ⟨_,sound,bound⟩ :=
    theorem3_complete_interactive_rewinding_knowledge_soundness p S g keys hk s hs ht
  exact ⟨fun A W hw => ⟨sound A W hw, fun a ha =>
    (sound A W hw).compiled_column a ha (C a) (hc a ha)⟩, bound⟩

/-! ## Conditional completion and linear uniqueness

`completeCond` represents the conditional draw and assigns its expected
cost by a formula. The finite-fuel programs below instead count explicit
queries along each execution path. Both models use fresh independent
draws after fixing the commitment state.
-/

private theorem val_mul_recip {x : Frac} (h : 0 < x.num) :
    val x * val ⟨x.den, x.num, h⟩ = 1 := by
  rw [← vMul]
  apply valEq
  simp only [Frac.mul_num, Frac.mul_den, Rat.one_mul, Nat.mul_comm]

private theorem val_zero_of_num_zero {x : Frac} (h : x.num = 0) : val x = 0 := by
  apply valEq
  simp [h]

/-- Exact rational algebra behind Wald linear uniqueness: for any finite list of
outcome masses with total `π = ∑_x π_x` and mode `maxF = max_x π_x`,
`π · (π - maxF) ≤ π^2 - ∑_x π_x^2`. -/
theorem wald_linear_disagreement_frac (ms : List Frac) :
    let pi := ms.foldr (· + ·) 0
    let maxF := peak ms
    let sumSq := ms.foldr (fun x z => x * x + z) 0
    maxF ≤ pi ∧
    sumSq ≤ maxF * pi ∧
    pi * Frac.sub pi maxF ≤ Frac.sub (pi * pi) sumSq := by
  dsimp only
  have hmax : peak ms ≤ ms.foldr (· + ·) 0 :=
    (modal_reference_two_attempt_disagreement_frac ms).1
  have hsq_aux : ∀ (l : List Frac) (b : Frac), (∀ x ∈ l, x ≤ b) →
      val (l.foldr (fun x z => x * x + z) 0) ≤ val b * val (l.foldr (· + ·) 0) := by
    intro l b hb
    induction l with
    | nil => simp [Rat.mul_zero]
    | cons x l ih =>
      simp only [List.foldr_cons, vAdd, vMul]
      have hx : val x ≤ val b := valLE.mp (hb x (.head _))
      have htail := ih (fun y hy => hb y (.tail _ hy))
      have hxx : val x * val x ≤ val b * val x :=
        Rat.mul_le_mul_of_nonneg_right hx (valNN x)
      rw [Rat.mul_add]
      exact plus hxx htail
  have hsumSq : ms.foldr (fun x z => x * x + z) 0 ≤ peak ms * ms.foldr (· + ·) 0 :=
    valLE.mpr (by rw [vMul]; exact hsq_aux ms (peak ms) (fun x hx => peakLe ms x hx))
  refine ⟨hmax, hsumSq, ?_⟩
  let pi := ms.foldr (· + ·) 0
  let maxF := peak ms
  let sumSq := ms.foldr (fun x z => x * x + z) 0
  have hsub1 : val maxF + val (Frac.sub pi maxF) = val pi := vSub (valLE.mp hmax)
  have hsq_le : val sumSq ≤ val (pi * pi) := by
    have h1 := valLE.mp hsumSq
    have h2 : val (maxF * pi) ≤ val (pi * pi) := by
      rw [vMul, vMul]
      exact Rat.mul_le_mul_of_nonneg_right (valLE.mp hmax) (valNN pi)
    exact Rat.le_trans h1 h2
  have hsub2 : val sumSq + val (Frac.sub (pi * pi) sumSq) = val (pi * pi) := vSub hsq_le
  apply valLE.mpr
  have hprod : val maxF * val pi + val (pi * Frac.sub pi maxF) = val (pi * pi) := by
    rw [vMul, vMul, Rat.mul_comm (val pi) (val (Frac.sub pi maxF)), ← Rat.add_mul, hsub1]
  have hle_prod : val sumSq ≤ val maxF * val pi := by
    simpa only [vMul] using valLE.mp hsumSq
  have hlin : val sumSq + val (pi * Frac.sub pi maxF) ≤
      val sumSq + val (Frac.sub (pi * pi) sumSq) := by
    rw [hsub2, ← hprod]
    exact Rat.add_le_add_right.mpr hle_prod
  exact (Rat.add_le_add_left (c := val sumSq)).mp hlin

section
variable [law : ProjectionLaw p]

/-- Conditional experiment on completion. For positive completion
mass `π`, charge the cost of one attempt divided by `π`. -/
def completeCond (S : List Int) (g : InteractiveResamplingGame p) (A : Mat) : Experiment Coins :=
  let d := attempts S g A
  let pi := d.prob (complete g A)
  if h : 0 < pi.num then
    { support := d.support.filter (complete g A)
      eval := fun f =>
        ⟨pi.den, pi.num, h⟩ * d.eval (fun u => if complete g A u then f u else 0)
      calls := ⟨pi.den, pi.num, h⟩ * d.calls }
  else
    Experiment.pure ⟨fun _ _ => 0, fun _ _ => 0, fun _ _ => 0⟩

/-- Second phase of `runBuniqWald`: only entered when the first attempt completes. -/
def afterFirstComplete (S : List Int) (g : InteractiveResamplingGame p) (A : Mat)
    (c : Coins) : Experiment (Option Vec) :=
  if complete g A c then
    (completeCond S g A).bind fun u => Experiment.pure (uniqVector g A c u)
  else
    Experiment.pure none

/-- Repeat-until-second-complete-attempt uniqueness reduction `B'_uniq`. -/
def runBuniqWald (S : List Int) (g : InteractiveResamplingGame p) (A : Mat) :
    Experiment (Option Vec) :=
  (attempts S g A).bind (afterFirstComplete S g A)

private theorem completeCondLaw (hs : ChallengeAlphabet p S) (g : InteractiveResamplingGame p)
    (A : Mat) : (completeCond S g A).Law := by
  let d := attempts S g A
  let pi := d.prob (complete g A)
  have hd := attemptsLaw hs g A
  unfold completeCond
  dsimp only
  split
  · rename_i hpos
    let invPi : Frac := ⟨pi.den, pi.num, hpos⟩
    constructor
    · intro f k hle
      change val (invPi * d.eval _) ≤ val (invPi * d.eval _)
      rw [vMul, vMul]
      apply Rat.mul_le_mul_of_nonneg_left _ (valNN invPi)
      apply hd.mono
      intro u hu
      by_cases ok : complete g A u
      · simp only [ok, ↓reduceIte]
        exact hle u (List.mem_filter.mpr ⟨hu, ok⟩)
      · simp only [ok, Bool.false_eq_true, ↓reduceIte]
        exact Rat.le_refl
    · intro c
      change val (invPi * d.eval (fun u => if complete g A u then c else 0)) = val c
      have eq : d.E (fun u => if complete g A u then c else 0) = val c * val pi := by
        refine Eq.trans (hd.congr (k := fun u => c * hit (complete g A u)) ?_) (hd.mul c _)
        intro u _
        cases complete g A u <;> simp [hit, Rat.mul_zero, Rat.mul_one]
      rw [vMul]
      change val invPi * d.E _ = val c
      rw [eq, ← Rat.mul_assoc, Rat.mul_comm (val invPi) (val c), Rat.mul_assoc,
        Rat.mul_comm (val invPi) (val pi), val_mul_recip hpos, Rat.mul_one]
    · intro f k
      change val (invPi * d.eval _) = val (invPi * d.eval _) + val (invPi * d.eval _)
      rw [vMul, vMul, vMul, ← Rat.mul_add]
      congr 1
      refine Eq.trans (hd.congr (k := fun u =>
        (if complete g A u then f u else 0) + (if complete g A u then k u else 0)) ?_)
        (hd.add _ _)
      intro u _
      cases complete g A u <;> simp [Rat.add_zero]
    · intro c f
      change val (invPi * d.eval _) = val c * val (invPi * d.eval _)
      rw [vMul, vMul, ← Rat.mul_assoc, Rat.mul_comm (val c) (val invPi), Rat.mul_assoc]
      congr 1
      refine Eq.trans (hd.congr (k := fun u => c * (if complete g A u then f u else 0)) ?_)
        (hd.mul c _)
      intro u _
      cases complete g A u <;> simp [Rat.mul_zero]
  · exact lawPure _

/-- The conditional experiment's assigned cost is at most `2(K + 1)`. -/
theorem runBuniqWald_calls_le (hs : ChallengeAlphabet p S) (g : InteractiveResamplingGame p)
    (A : Mat) : (runBuniqWald S g A).calls ≤ ((2 * (p.K + 1) : Nat) : Frac) := by
  let d := attempts S g A
  let pi := d.prob (complete g A)
  have hd := attemptsLaw hs g A
  have hc := completeCondLaw hs g A
  have one : val d.calls ≤ val ((p.K + 1 : Nat) : Frac) :=
    Rat.le_trans (leEq (attemptCost hs g A)) (valLE.mp (expectedCalls_le hs g A))
  have stepCalls (c : Coins) :
      val (afterFirstComplete S g A c).calls =
        if complete g A c then val (completeCond S g A).calls else 0 := by
    unfold afterFirstComplete
    by_cases ok : complete g A c
    · simp only [ok, ↓reduceIte]
      exact finishCalls hc (uniqVector g A c)
    · simp only [ok, Bool.false_eq_true, ↓reduceIte]
      exact vZero
  have secondLe : d.E (fun c => (afterFirstComplete S g A c).calls) ≤ val d.calls := by
    have eq1 : d.E (fun c => (afterFirstComplete S g A c).calls) =
        val (completeCond S g A).calls * val pi := by
      refine Eq.trans (hd.congr (k := fun c => (completeCond S g A).calls * hit (complete g A c)) ?_)
        (hd.mul _ _)
      intro c _
      rw [stepCalls c]
      cases complete g A c <;> simp [hit, Rat.mul_zero, Rat.mul_one]
    rw [eq1]
    unfold completeCond
    dsimp only
    split
    · rename_i hpos
      rw [vMul, Rat.mul_assoc, Rat.mul_comm (val d.calls) (val pi), ← Rat.mul_assoc,
        Rat.mul_comm (val ⟨pi.den, pi.num, hpos⟩) (val pi), val_mul_recip hpos, Rat.one_mul]
      exact Rat.le_refl
    · rename_i hzero
      have h0 : val (Experiment.pure (⟨fun _ _ => 0, fun _ _ => 0, fun _ _ => 0⟩ : Coins)).calls = 0 :=
        vZero
      rw [h0, Rat.zero_mul]
      exact valNN _
  apply valLE.mpr
  change val (d.calls + d.eval (fun c => (afterFirstComplete S g A c).calls)) ≤ _
  rw [vAdd, vNat, Nat.two_mul, Rat.natCast_add, ← vNat]
  exact plus one (Rat.le_trans secondLe one)

/-- Exact scaling relation between repeat-until-complete (`runBuniqWald`) and
two independent attempts (`runBuniq`): `π · Pr[B'_uniq wins] = Pr[B_uniq wins]`. -/
private theorem wald_prob_eq_indep (hs : ChallengeAlphabet p S)
    (g : InteractiveResamplingGame p) (A : Mat) :
    let d := attempts S g A
    let pi := d.prob (complete g A)
    val pi * val ((runBuniqWald S g A).prob (won p A (betaUniq p))) =
      val ((runBuniq S g A).prob (won p A (betaUniq p))) := by
  dsimp only
  let d := attempts S g A
  let pi := d.prob (complete g A)
  let win := fun c u => hit (won p A (betaUniq p) (uniqVector g A c u))
  have hd := attemptsLaw hs g A
  have winZeroL (c u : Coins) (h : complete g A c = false) : win c u = 0 := by
    simp [win, uniqVector, h, won, hit]
  have winZeroR (c u : Coins) (h : complete g A u = false) : win c u = 0 := by
    simp [win, uniqVector, h, won, hit]
  by_cases hpos : 0 < pi.num
  · let invPi : Frac := ⟨pi.den, pi.num, hpos⟩
    have hwald : val ((runBuniqWald S g A).prob (won p A (betaUniq p))) =
        val invPi * val ((runBuniq S g A).prob (won p A (betaUniq p))) := by
      change d.E (fun c => (afterFirstComplete S g A c).eval (fun e => hit (won p A (betaUniq p) e))) = _
      have inner : ∀ c ∈ d.support,
          val ((afterFirstComplete S g A c).eval (fun e => hit (won p A (betaUniq p) e))) =
            val (invPi * d.eval (fun u => win c u)) := by
        intro c _
        by_cases ok : complete g A c
        · simp only [afterFirstComplete, ok, ↓reduceIte, Experiment.bind, Experiment.pure,
            completeCond]
          rw [dite_eq_left hpos, vMul, vMul]
          congr 1
          apply hd.congr
          intro u _
          by_cases ou : complete g A u
          · simp [ou, win]
          · have hfu : complete g A u = false := Bool.eq_false_iff.mpr ou
            simp [hfu, winZeroR c u hfu]
        · have hfc : complete g A c = false := Bool.eq_false_iff.mpr ok
          simp only [afterFirstComplete, hfc, Bool.false_eq_true, ↓reduceIte, Experiment.pure,
            won, hit, vZero, vMul]
          have hz : d.E (fun u => win c u) = 0 :=
            ((hd.congr (k := fun _ => (0 : Frac)) fun u _ => by rw [winZeroL c u hfc]).trans
              (hd.const 0)).trans vZero
          change (0 : Rat) = val invPi * d.E (fun u => win c u)
          rw [hz, Rat.mul_zero]
      exact (hd.congr inner).trans (hd.mul invPi _)
    change val pi * val ((runBuniqWald S g A).prob (won p A (betaUniq p))) = _
    rw [hwald, ← Rat.mul_assoc, val_mul_recip hpos, Rat.one_mul]
  · have hpi0 : val pi = 0 := val_zero_of_num_zero (by omega)
    change val pi * val ((runBuniqWald S g A).prob (won p A (betaUniq p))) = _
    rw [hpi0, Rat.zero_mul]
    have hle : val ((runBuniq S g A).prob (won p A (betaUniq p))) ≤ val pi := by
      change d.E (fun c => d.eval (fun u => win c u)) ≤ d.E (fun c => hit (complete g A c))
      apply hd.mono
      intro c _
      by_cases ok : complete g A c
      · rw [show hit (complete g A c) = 1 by simp [hit, ok]]
        apply hd.upper
        intro u _
        cases hw : won p A (betaUniq p) (uniqVector g A c u) <;> simp [win, hit, hw]
        decide
      · have hfc : complete g A c = false := Bool.eq_false_iff.mpr ok
        rw [show hit (complete g A c) = 0 by simp [hit, hfc], vZero]
        have hz : d.E (fun u => win c u) = 0 :=
          ((hd.congr (k := fun _ => (0 : Frac)) fun u _ => by rw [winZeroL c u hfc]).trans
            (hd.const 0)).trans vZero
        exact leEq hz
    exact (Rat.le_antisymm (Rat.le_trans hle (leEq hpi0)) (valNN _)).symm

/-- For one column, bound the conditional experiment's cost,
the denominator-cleared disagreement mass and the off-mode probability. -/
theorem wald_repeat_until_complete_linear_uniqueness
    (s : Strict p) (hs : ChallengeAlphabet p S)
    (g : InteractiveResamplingGame p) (A : Mat) (ha : a < p.K) :
    let d := attempts S g A
    let ms := masses S g A a
    let pi := ms.foldr (· + ·) 0
    let sumSq := ms.foldr (fun x z => x * x + z) 0
    let advWald := (runBuniqWald S g A).prob (won p A (betaUniq p))
    (runBuniqWald S g A).calls ≤ ((2 * (p.K + 1) : Nat) : Frac) ∧
    Frac.sub (pi * pi) sumSq ≤ pi * advWald ∧
    d.prob (offMode S g A a) ≤ advWald := by
  dsimp only
  let d := attempts S g A
  let ms := masses S g A a
  let pi := ms.foldr (· + ·) 0
  let sumSq := ms.foldr (fun x z => x * x + z) 0
  let advWald := (runBuniqWald S g A).prob (won p A (betaUniq p))
  have hpiEq : val pi = val (d.prob (complete g A)) := piEq hs g A a
  have hscale : val (pi * advWald) = val ((runBuniq S g A).prob (won p A (betaUniq p))) := by
    rw [vMul, hpiEq]
    exact wald_prob_eq_indep hs g A
  have hdis := two_attempt_disagreement_le s hs g A ha
  have hquad : Frac.sub (pi * pi) sumSq ≤ pi * advWald :=
    valLE.mpr (Rat.le_trans (valLE.mp hdis) (leEq hscale.symm))
  refine ⟨runBuniqWald_calls_le hs g A, hquad, ?_⟩
  have hoff := offBound hs g A a
  apply Frac.le_trans hoff
  have halg := (wald_linear_disagreement_frac ms).2.2
  have hcomb : val (pi * Frac.sub pi (peak ms)) ≤ val (pi * advWald) :=
    valLE.mp (Frac.le_trans halg hquad)
  rw [vMul, vMul] at hcomb
  apply valLE.mpr
  by_cases hpos : 0 < pi.num
  · have hp : 0 < val pi := by
      rw [val, Rat.div_def]
      exact Rat.mul_pos (Rat.natCast_pos.mpr hpos) (Rat.inv_pos.mpr (denPos pi))
    exact Rat.le_of_mul_le_mul_left hcomb hp
  · have hpi0 : val pi = 0 := val_zero_of_num_zero (by omega)
    have hle : val (Frac.sub pi (peak ms)) ≤ val pi := by
      have hsub := vSub (valLE.mp (wald_linear_disagreement_frac ms).1)
      have hnn := valNN (peak ms)
      grind only
    exact Rat.le_trans (Rat.le_trans hle (leEq hpi0)) (valNN advWald)

/-! ### Joint mode of the entire witness -/

private abbrev JointCode := List Code

private def jointCode (g : InteractiveResamplingGame p) (A : Mat) (c : Coins) : JointCode :=
  (List.range p.K).map (fun a => codeAt g A a c)

omit law in
private theorem jointCode_ne_iff {c u : Coins} :
    jointCode g A c ≠ jointCode g A u ↔ ∃ a, a < p.K ∧ codeAt g A a c ≠ codeAt g A a u := by
  constructor
  · intro hne
    apply Classical.byContradiction
    intro hall
    apply hne
    apply List.map_congr_left
    intro a ha
    have hlt := List.mem_range.mp ha
    exact Classical.byContradiction fun ne => hall ⟨a, hlt, ne⟩
  · rintro ⟨a, ha, hne⟩ eq
    have := congrArg (fun l => l[a]?) eq
    simp only [jointCode, List.getElem?_map, List.getElem?_range ha, Option.map_some,
      Option.some.injEq] at this
    exact hne this

private def jointOutcomes (S : List Int) (g : InteractiveResamplingGame p) (A : Mat) :
    List JointCode :=
  (((attempts S g A).support.filter (complete g A)).map (jointCode g A)).eraseDups

private def jointCell (g : InteractiveResamplingGame p) (A : Mat) (xs : JointCode) (c : Coins) :
    Bool :=
  complete g A c && decide (jointCode g A c = xs)

private def jointMass (S : List Int) (g : InteractiveResamplingGame p) (A : Mat)
    (xs : JointCode) : Frac :=
  (attempts S g A).prob (jointCell g A xs)

private def jointBest (m : JointCode → Frac) (l : List JointCode) : JointCode × Frac :=
  l.foldr (fun x acc => let w := m x; if acc.2 ≤ w then (x, w) else acc) ([], 0)

private def jointMode (S : List Int) (g : InteractiveResamplingGame p) (A : Mat) : JointCode :=
  (jointBest (jointMass S g A) (jointOutcomes S g A)).1

private def offJoint (S : List Int) (g : InteractiveResamplingGame p) (A : Mat) (c : Coins) :
    Bool :=
  complete g A c && decide (jointCode g A c ≠ jointMode S g A)

private theorem nodupJoint (l : List JointCode) : l.eraseDups.Nodup := by
  suffices ∀ n, l.length ≤ n → l.eraseDups.Nodup from this l.length (Nat.le_refl _)
  intro n
  induction n generalizing l with
  | zero =>
    intro h
    rw [List.eq_nil_of_length_eq_zero (show l.length = 0 by omega)]
    exact List.nodup_nil
  | succ n ih =>
    intro h
    cases l with
    | nil => exact List.nodup_nil
    | cons x l =>
      rw [List.eraseDups_cons, List.nodup_cons]
      exact ⟨by simp, ih _ (Nat.le_trans (List.length_filter_le _ _) (Nat.le_of_succ_le_succ h))⟩

private theorem jointBestMass (m : JointCode → Frac) (l : List JointCode) :
    (jointBest m l).2 = peak (l.map m) := by
  induction l with
  | nil => rfl
  | cons x l ih =>
    change (if (jointBest m l).2 ≤ m x then (x, m x) else jointBest m l).2 =
      if peak (l.map m) ≤ m x then m x else peak (l.map m)
    rw [← ih]
    split <;> rfl

private theorem jointWinnerSpec (m : JointCode → Frac) (l : List JointCode) :
    (l = [] ∧ (jointBest m l).1 = [] ∧ peak (l.map m) = 0) ∨
    ((jointBest m l).1 ∈ l ∧ peak (l.map m) = m (jointBest m l).1) := by
  induction l with
  | nil => exact .inl ⟨rfl, rfl, rfl⟩
  | cons x l ih =>
    right
    have e : peak ((x :: l).map m) = if peak (l.map m) ≤ m x then m x else peak (l.map m) := rfl
    have pick : (jointBest m (x :: l)).1 =
        if peak (l.map m) ≤ m x then x else (jointBest m l).1 := by
      change (if (jointBest m l).2 ≤ m x then (x, m x) else jointBest m l).1 = _
      rw [← jointBestMass]
      split <;> rfl
    rw [e, pick]
    split
    · exact ⟨.head _, rfl⟩
    rename_i h
    rcases ih with ⟨_, _, z⟩ | ⟨mem, eq⟩
    · rw [z] at h
      exact False.elim (h (valLE.mpr (by rw [vZero]; exact valNN _)))
    exact ⟨.tail _ mem, eq⟩

private theorem sumSingleJoint (l : List JointCode) (nd : l.Nodup) (x : JointCode) (hx : x ∈ l)
    (f : JointCode → Frac) (h : ∀ y ∈ l, x ≠ y → f y = 0) : val (total l f) = val (f x) := by
  induction l with
  | nil => contradiction
  | cons y l ih =>
    obtain ⟨ny, nd⟩ := List.nodup_cons.mp nd
    change val (f y + total l f) = _
    rw [vAdd]
    rcases List.mem_cons.mp hx with eq | mem
    · subst y
      rw [sumZero l f (fun z hz => h z (.tail _ hz) fun e => ny (e.symm ▸ hz)), Rat.add_zero]
    rw [h y (.head _) (fun e => ny (e ▸ mem)), vZero, Rat.zero_add]
    exact ih nd mem (fun z hz => h z (.tail _ hz))

private theorem jointOutcomeMem {c : Coins} (hc : c ∈ (attempts S g A).support)
    (oc : complete g A c) : jointCode g A c ∈ jointOutcomes S g A :=
  List.mem_eraseDups.mpr (List.mem_map.mpr ⟨c, List.mem_filter.mpr ⟨hc, oc⟩, rfl⟩)

private theorem jointPiEq (hs : ChallengeAlphabet p S) (g : InteractiveResamplingGame p)
    (A : Mat) :
    let ms := (jointOutcomes S g A).map (jointMass S g A)
    val (ms.foldr (· + ·) 0) = val ((attempts S g A).prob (complete g A)) := by
  let l := jointOutcomes S g A
  have h := attemptsLaw hs g A
  have eq := totalE h l (fun i c => hit (jointCell g A i c))
  simp only [List.foldr_map]
  refine Eq.trans eq.symm (h.congr ?_)
  intro c hc
  by_cases ok : complete g A c
  · rw [sumSingleJoint l (nodupJoint _) _ (jointOutcomeMem hc ok) _ (by
      intro y _ ne; simp [jointCell, ne, hit])]
    simp [jointCell, ok]
  rw [sumZero _ _ (fun y _ => by simp [jointCell, ok, hit])]
  simp [hit, ok]

private theorem jointOffBound (hs : ChallengeAlphabet p S) (g : InteractiveResamplingGame p)
    (A : Mat) :
    let ms := (jointOutcomes S g A).map (jointMass S g A)
    (attempts S g A).prob (offJoint S g A) ≤ Frac.sub (ms.foldr (· + ·) 0) (peak ms) := by
  let ms := (jointOutcomes S g A).map (jointMass S g A)
  have le : peak ms ≤ ms.foldr (· + ·) 0 := (modal_reference_two_attempt_disagreement_frac ms).1
  have h := attemptsLaw hs g A
  have split : val ((attempts S g A).prob (complete g A)) =
      val (jointMass S g A (jointMode S g A)) + val ((attempts S g A).prob (offJoint S g A)) := by
    refine Eq.trans (h.congr (k := fun c => hit (jointCell g A (jointMode S g A) c) +
        hit (offJoint S g A c)) ?_) (h.add _ _)
    intro c _
    by_cases e : jointCode g A c = jointMode S g A <;>
      simp [offJoint, jointCell, e, hit, Rat.zero_add, Rat.add_zero]
  have mx : val (peak ms) ≤ val (jointMass S g A (jointMode S g A)) := by
    rcases jointWinnerSpec (jointMass S g A) (jointOutcomes S g A) with ⟨_, _, z⟩ | ⟨_, eq⟩
    · change val (peak ((jointOutcomes S g A).map _)) ≤ _
      rw [z, vZero]; exact valNN _
    exact leEq (congrArg val eq)
  apply valLE.mpr
  apply (Rat.add_le_add_left (c := val (peak ms))).mp
  rw [vSub (valLE.mp le), jointPiEq hs g A, split]
  exact Rat.add_le_add_right.mpr mx

private theorem jointWaldOffLe (s : Strict p) (hs : ChallengeAlphabet p S)
    (g : InteractiveResamplingGame p) (A : Mat) :
    (attempts S g A).prob (offJoint S g A) ≤
      (runBuniqWald S g A).prob (won p A (betaUniq p)) := by
  let d := attempts S g A
  let l := jointOutcomes S g A
  let ms := l.map (jointMass S g A)
  let pi := ms.foldr (· + ·) 0
  let sumSq := ms.foldr (fun x z => x * x + z) 0
  let advWald := (runBuniqWald S g A).prob (won p A (betaUniq p))
  have h := attemptsLaw hs g A
  have h2 := twiceLaw h
  let both := fun (z : Coins × Coins) => hit (complete g A z.1 && complete g A z.2)
  let same := fun x (z : Coins × Coins) => hit (jointCell g A x z.1 && jointCell g A x z.2)
  let diag := fun z => total l (fun x => same x z)
  let win := fun z : Coins × Coins => hit (won p A (betaUniq p) (uniqVector g A z.1 z.2))
  have bd : (twice d).E both ≤ (twice d).E diag + (twice d).E win := by
    rw [← h2.add]
    apply h2.mono
    intro z hz
    obtain ⟨c, hc, hz⟩ := List.mem_flatMap.mp hz
    obtain ⟨u, hu, hz⟩ := List.mem_flatMap.mp hz
    have e : z = (c, u) := List.mem_singleton.mp hz
    subst z
    by_cases ok : complete g A c && complete g A u
    · obtain ⟨oc, ou⟩ := Bool.and_eq_true_iff.mp ok
      by_cases eq : jointCode g A c = jointCode g A u
      · apply Rat.le_trans _ (leL _ _)
        have hitEq : both (c, u) = same (jointCode g A c) (c, u) := by
          simp [both, same, jointCell, eq, oc, ou]
        rw [hitEq]
        exact totalMember l (fun x => same x (c, u)) _ (jointOutcomeMem hc oc)
      obtain ⟨a, ha, hne⟩ := jointCode_ne_iff.mp eq
      have hw := uniqWins s hs hc hu oc ou ha hne
      have eqv : both (c, u) = win (c, u) := by simp [both, win, oc, ou, hw]
      rw [eqv]
      exact leR _ _
    change val (hit (complete g A c && complete g A u)) ≤ _
    rw [show hit (complete g A c && complete g A u) = 0 by simp [hit, ok], vZero]
    exact valNN _
  have eqDiag : (twice d).E diag = val sumSq := by
    rw [show (twice d).E diag = _ from totalE h2 l same]
    simp only [sumSq, ms, List.foldr_map]
    change val (total l _) = val (total l (fun x => jointMass S g A x * jointMass S g A x))
    rw [vTotal, vTotal]
    exact congrArg List.sum (List.map_congr_left fun x _ => independent h (jointCell g A x))
  have hdis : Frac.sub (pi * pi) sumSq ≤ (runBuniq S g A).prob (won p A (betaUniq p)) := by
    apply vSubLe
    rw [vMul, jointPiEq hs g A, ← vMul, ← independent h, ← eqDiag]
    exact bd
  have hscale : val (pi * advWald) = val ((runBuniq S g A).prob (won p A (betaUniq p))) := by
    rw [vMul, jointPiEq hs g A]
    exact wald_prob_eq_indep hs g A
  have hquad : Frac.sub (pi * pi) sumSq ≤ pi * advWald :=
    valLE.mpr (Rat.le_trans (valLE.mp hdis) (leEq hscale.symm))
  apply Frac.le_trans (jointOffBound hs g A)
  have hcomb : val (pi * Frac.sub pi (peak ms)) ≤ val (pi * advWald) :=
    valLE.mp (Frac.le_trans (wald_linear_disagreement_frac ms).2.2 hquad)
  rw [vMul, vMul] at hcomb
  apply valLE.mpr
  by_cases hpos : 0 < pi.num
  · have hp : 0 < val pi := by
      rw [val, Rat.div_def]
      exact Rat.mul_pos (Rat.natCast_pos.mpr hpos) (Rat.inv_pos.mpr (denPos pi))
    exact Rat.le_of_mul_le_mul_left hcomb hp
  · have hpi0 : val pi = 0 := val_zero_of_num_zero (by omega)
    have hle : val (Frac.sub pi (peak ms)) ≤ val pi := by
      have hsub := vSub (valLE.mp (wald_linear_disagreement_frac ms).1)
      have hnn := valNN (peak ms)
      grind only
    exact Rat.le_trans (Rat.le_trans hle (leEq hpi0)) (valNN advWald)

/-- An extractor can postcheck the same attempt, provided any failure
is accounted for by that attempt's Gram or consistency event. The joint
mode fixes the reference before the projection and fold draws. -/
theorem perKeyWithPostcheck {num den : Nat} (clear : Clearing p num den)
    (s : Strict p) (hs : ChallengeAlphabet p S) (ht : 1 ≤ p.tau)
    (g : InteractiveResamplingGame p) (A : Mat)
    (success : Coins → Bool)
    (cover : ∀ c ∈ (attempts S g A).support, (extract g A c).isSome →
      success c ∨ gramTest g (candidates p (transcript g A c)) (g.header A c.J).2 c.M ∨
      won p A (betaConsUncond p) (consVector g A c)) :
    let err := Frac.ofDiv (p.K + 1) (S.length ^ p.tau) + epsGramExact S.length p.tau +
      Frac.ofDiv (p.K * num) den
    acceptance S g A ≤
      (attempts S g A).prob success + err +
      (runBcons S g A).prob (won p A (betaConsUncond p)) +
      (runBuniqWald S g A).prob (won p A (betaUniq p)) := by
  dsimp only
  let d := attempts S g A
  have hd := attemptsLaw hs g A
  have sp : 0 < S.length := Nat.lt_of_lt_of_le (by decide) hs.2.1
  have hpow : 0 < S.length ^ p.tau := Nat.pow_pos sp
  have hK1 : val (Frac.ofDiv p.K (S.length ^ p.tau)) + val (Frac.ofDiv 1 (S.length ^ p.tau)) =
      val (Frac.ofDiv (p.K + 1) (S.length ^ p.tau)) := by
    rw [vDiv _ _ hpow, vDiv _ _ hpow, vDiv _ _ hpow, Rat.div_def, Rat.div_def, Rat.div_def,
      ← Rat.add_mul, Rat.natCast_add, Rat.natCast_ofNat]
  rcases jointWinnerSpec (jointMass S g A) (jointOutcomes S g A) with ⟨emp, _, _⟩ | ⟨mem, _⟩
  · -- No complete attempt in support: every accepting attempt must repeat a row
    have hrep : d.E (fun c => hit (accepts g A c)) ≤ d.E (fun c => hit (repeated g A c)) := by
      apply hd.mono
      intro c hc
      by_cases ac : accepts g A c
      · by_cases rep : anyRangeBool p.K (repeats p c)
        · simp [repeated, ac, rep, hit]
        · have oc : complete g A c := by simp [complete, ac, rep]
          have hm := jointOutcomeMem hc oc
          rw [emp] at hm
          contradiction
      · simp [ac, hit]
        exact valNN _
    have hac : d.E (fun c => hit (accepts g A c)) = val (acceptance S g A) :=
      anchorE hs g A (fun J M => hit (gameAnchorAcceptBool p g A J M))
    have hrb := valLE.mp (repeatBound hs g A)
    have hle1 : val (Frac.ofDiv p.K (S.length ^ p.tau)) ≤
        val (Frac.ofDiv (p.K + 1) (S.length ^ p.tau)) := by
      rw [← hK1]
      exact Rat.le_trans (leEq (Rat.add_zero _).symm)
        (Rat.add_le_add_left.mpr (valNN _))
    apply valLE.mpr
    rw [← hac]
    refine Rat.le_trans hrep (Rat.le_trans hrb ?_)
    simp only [vAdd]
    have hnn1 := valNN ((attempts S g A).prob success)
    have hnn2 := valNN (epsGramExact S.length p.tau)
    have hnn3 := valNN (Frac.ofDiv (p.K * num) den)
    have hnn4 := valNN ((runBcons S g A).prob (won p A (betaConsUncond p)))
    have hnn5 := valNN ((runBuniqWald S g A).prob (won p A (betaUniq p)))
    grind only
  · -- Modal complete attempt c* supplies one fixed Reference vector across all K columns
    obtain ⟨c0, hc0, eq0⟩ := List.mem_map.mp (List.mem_eraseDups.mp mem)
    obtain ⟨hc0, oc0⟩ := List.mem_filter.mp hc0
    change jointCode g A c0 = jointMode S g A at eq0
    let x := candidates p (transcript g A c0)
    have href : ∀ a, a < p.K → Reference p A (g.commit A a) (x a) :=
      (candidate_spec s (realized hs hc0 oc0)).1
    have hfrac := clearingUnion clear x href
    have hcases : ∀ c ∈ d.support, accepts g A c →
        success c ∨ repeated g A c ∨ anyFrac p x c.J ∨
        gramTest g x (g.header A c.J).2 c.M ∨ portTest g x c.M ∨
        won p A (betaConsUncond p) (consVector g A c) ∨ offJoint S g A c := by
      intro c hc ac
      by_cases rep : anyRangeBool p.K (repeats p c)
      · exact .inr (.inl (Bool.and_eq_true_iff.mpr ⟨ac, rep⟩))
      have oc : complete g A c := by simp [complete, ac, rep]
      by_cases diff : jointCode g A c ≠ jointMode S g A
      · exact .inr (.inr (.inr (.inr (.inr (.inr (by simp [offJoint, oc, diff]))))))
      have heqJ : jointCode g A c = jointCode g A c0 :=
        (Classical.not_not.mp diff).trans eq0.symm
      have heqX : x = candidates p (transcript g A c) := by
        funext a
        by_cases ha : a < p.K
        · have hca : codeAt g A a c = codeAt g A a c0 :=
            Classical.byContradiction fun hne =>
              (jointCode_ne_iff.mpr ⟨a, ha, hne⟩) heqJ
          simp only [x, candidates, columns, ha, ↓reduceIte]
          exact congrArg decode hca.symm
        · simp [x, candidates, columns, ha]
      have htC := realized hs hc oc
      obtain ⟨refs, m⟩ := candidate_spec s htC
      rw [heqX]
      rcases theorem2_strict_deterministic_affine_extraction s htC _ refs with
        ⟨_, cl, w⟩ | (⟨a, ha, col⟩ | ⟨integ, ex⟩) | ⟨a, ha, fr, pass⟩ | gram | port
      · have ok : (extract g A c).isSome := by
          simp only [extract, oc, (cleared_iff ..).mpr cl, (check_iff ..).mpr w, Bool.and_self,
            ↓reduceIte, Option.isSome_some]
        rcases cover c hc ok with z | gr | win
        · exact .inl z
        · exact .inr (.inr (.inr (.inl gr)))
        · exact .inr (.inr (.inr (.inr (.inr (.inl win)))))
      · obtain ⟨i, hi, ne⟩ := col.1
        exact False.elim (ne (by unfold cross; rw [m a ha i hi, Int.sub_self]; exact Int.dvd_zero _))
      · have cl := (clearRows s htC refs m integ).1
        exact .inr (.inr (.inr (.inr (.inr (.inl (consWins oc cl ex))))))
      · exact .inr (.inr (.inl ((anyRangeBool_eq_true_iff ..).mpr
          ⟨a, ha, (frac_iff ..).mpr ⟨fr, pass⟩⟩)))
      · exact .inr (.inr (.inr (.inl ((gram_iff ..).mpr gram))))
      · exact .inr (.inr (.inr (.inr (.inl ((port_iff ..).mpr port)))))
    have hstep : d.E (fun c => hit (accepts g A c)) ≤ d.E (fun c =>
        hit (success c) + hit (repeated g A c) + hit (anyFrac p x c.J) +
        hit (gramTest g x (g.header A c.J).2 c.M) + hit (portTest g x c.M) +
        hit (won p A (betaConsUncond p) (consVector g A c)) + hit (offJoint S g A c)) := by
      apply hd.mono
      intro c hc
      have hc' : accepts g A c →
          success c ∨ repeated g A c ∨ anyFrac p x c.J ∨
          gramTest g x (g.header A c.J).2 c.M ∨ portTest g x c.M ∨
          won p A (betaConsUncond p) (consVector g A c) ∨
          ∃ i : Nat, i < 1 ∧ offJoint S g A c := by
        simpa using hcases c hc
      have z := pointwise 1 (fun _ => offJoint S g A c) hc'
      simpa only [sumFrac, vAdd, vZero, Rat.zero_add] using z
    have hac : d.E (fun c => hit (accepts g A c)) = val (acceptance S g A) :=
      anchorE hs g A (fun J M => hit (gameAnchorAcceptBool p g A J M))
    have hfr : d.E (fun c => hit (anyFrac p x c.J)) ≤ val (Frac.ofDiv (p.K * num) den) := by
      have e := (anchorE hs g A (fun J _ => hit (anyFrac p x J))).trans
        ((projLaw p).congr fun J _ => (chalLaw p hs).const _)
      exact Rat.le_trans (leEq e) (valLE.mp hfrac)
    have hgr : d.E (fun c => hit (gramTest g x (g.header A c.J).2 c.M)) ≤
        val (epsGramExact S.length p.tau) :=
      Rat.le_trans (leEq (anchorE hs g A (fun J M => hit (gramTest g x (g.header A J).2 M))))
        ((projLaw p).upper fun J _ => gramBound hs ht g x (g.header A J).2)
    have hpo : d.E (fun c => hit (portTest g x c.M)) ≤ val (Frac.ofDiv 1 (S.length ^ p.tau)) :=
      Rat.le_trans (leEq ((anchorE hs g A (fun _ M => hit (portTest g x M))).trans
        ((projLaw p).const _))) (portBound hs g x)
    have hrb := valLE.mp (repeatBound hs g A)
    have hoffW := valLE.mp (jointWaldOffLe s hs g A)
    rw [hac, hd.add, hd.add, hd.add, hd.add, hd.add, hd.add] at hstep
    have hext : d.E (fun c => hit (success c)) =
        val ((attempts S g A).prob success) := rfl
    have hcons : d.E (fun c => hit (won p A (betaConsUncond p) (consVector g A c))) =
        val ((runBcons S g A).prob (won p A (betaConsUncond p))) := rfl
    rw [hext, hcons] at hstep
    apply valLE.mpr
    simp only [vAdd]
    have htot := Rat.le_trans hstep
      (plus (plus (plus (plus (plus (plus (Rat.le_refl (a := val ((attempts S g A).prob success)))
        hrb) hfr) hgr) hpo) (Rat.le_refl (a := val ((runBcons S g A).prob (won p A (betaConsUncond p))))))
        hoffW)
    have hre :
        val ((attempts S g A).prob success) +
          val (Frac.ofDiv p.K (S.length ^ p.tau)) +
          val (Frac.ofDiv (p.K * num) den) +
          val (epsGramExact S.length p.tau) +
          val (Frac.ofDiv 1 (S.length ^ p.tau)) +
          val ((runBcons S g A).prob (won p A (betaConsUncond p))) +
          val ((runBuniqWald S g A).prob (won p A (betaUniq p))) =
        val ((attempts S g A).prob success) +
          (val (Frac.ofDiv (p.K + 1) (S.length ^ p.tau)) +
            val (epsGramExact S.length p.tau) +
            val (Frac.ofDiv (p.K * num) den)) +
          val ((runBcons S g A).prob (won p A (betaConsUncond p))) +
          val ((runBuniqWald S g A).prob (won p A (betaUniq p))) := by
      rw [← hK1]; ac_rfl
    exact Rat.le_trans htot (leEq hre)

private theorem perKeyLinear {num den : Nat} (clear : Clearing p num den)
    (s : Strict p) (hs : ChallengeAlphabet p S) (ht : 1 ≤ p.tau)
    (g : InteractiveResamplingGame p) (A : Mat) :
    let err := Frac.ofDiv (p.K + 1) (S.length ^ p.tau) + epsGramExact S.length p.tau +
      Frac.ofDiv (p.K * num) den
    acceptance S g A ≤
      (runExtractor S g A).prob Option.isSome + err +
      (runBcons S g A).prob (won p A (betaConsUncond p)) +
      (runBuniqWald S g A).prob (won p A (betaUniq p)) := by
  exact perKeyWithPostcheck clear s hs ht g A (fun c => (extract g A c).isSome)
    (fun _ _ ok => .inl ok)

/-- Using the joint witness mode, the key-averaged bound charges
the conditional uniqueness probability once. The cost bounds refer to
the `Experiment.calls` fields of these idealized experiments. -/
theorem theorem3_wald_linear_knowledge_soundness_of_clearing
    (p : GramParams) [ProjectionLaw p] {num den : Nat} (clear : Clearing p num den) (S : List Int) (g : InteractiveResamplingGame p)
    (keys : List Mat) (hk : 0 < keys.length)
    (s : Strict p) (hs : ChallengeAlphabet p S) (ht : 1 ≤ p.tau) :
    let eps := keyAvg keys (acceptance S g)
    let epsExt := keyAvg keys (fun A => (runExtractor S g A).prob Option.isSome)
    let advCons := keyAvg keys (fun A => (runBcons S g A).prob (won p A (betaConsUncond p)))
    let advUniqWald := keyAvg keys (fun A => (runBuniqWald S g A).prob (won p A (betaUniq p)))
    let err := Frac.ofDiv (p.K + 1) (S.length ^ p.tau) + epsGramExact S.length p.tau +
      Frac.ofDiv (p.K * num) den
    (∀ A, (runExtractor S g A).calls ≤ ((p.K + 1 : Nat) : Frac) ∧
      (runBcons S g A).calls ≤ ((p.K + 1 : Nat) : Frac) ∧
      (runBuniqWald S g A).calls ≤ ((2 * (p.K + 1) : Nat) : Frac)) ∧
    (∀ A W, some W ∈ (runExtractor S g A).support → Witness g A W) ∧
    eps ≤ epsExt + err + advCons + advUniqWald := by
  refine ⟨fun A => ⟨(run_calls hs g A).1, (run_calls hs g A).2.1, runBuniqWald_calls_le hs g A⟩,
    fun _ _ hw => extractor_sound hw, ?_⟩
  let err := Frac.ofDiv (p.K + 1) (S.length ^ p.tau) + epsGramExact S.length p.tau +
    Frac.ofDiv (p.K * num) den
  have havgAdd (f h : Mat → Frac) :
      val (keyAvg keys (fun A => f A + h A)) = val (keyAvg keys f) + val (keyAvg keys h) := by
    unfold keyAvg
    rw [vMul, vMul, vMul, ← Rat.mul_add]
    congr 1
    generalize keys.length = n
    induction n with
    | zero => simp only [sumFrac, vZero, Rat.add_zero]
    | succ n ih =>
      simp only [sumFrac, vAdd, ih]
      ac_rfl
  have havgConst (e : Frac) : val (keyAvg keys (fun _ => e)) = val e := by
    have eq (n : Nat) : val (sumFrac n (fun _ => e)) = (n : Rat) * val e := by
      induction n with
      | zero => exact vZero.trans (Rat.zero_mul _).symm
      | succ n ih =>
        rw [sumFrac, vAdd, ih, Rat.natCast_add, Rat.natCast_ofNat, Rat.add_mul, Rat.one_mul]
    unfold keyAvg
    rw [vMul, eq, ← Rat.mul_assoc, vDiv _ _ hk,
      Rat.div_mul_cancel (Rat.ne_of_gt (Rat.natCast_pos.mpr hk)), Rat.natCast_ofNat, Rat.one_mul]
  have hmono : keyAvg keys (acceptance S g) ≤ keyAvg keys (fun A =>
      (runExtractor S g A).prob Option.isSome + err +
      (runBcons S g A).prob (won p A (betaConsUncond p)) +
      (runBuniqWald S g A).prob (won p A (betaUniq p))) :=
    Frac.mul_le_mul (Frac.le_refl _) (sumFrac_le fun i _ =>
      perKeyLinear clear s hs ht g (keys[i]?.getD (fun _ _ => 0)))
  apply valLE.mpr
  have h1 := valLE.mp hmono
  rw [havgAdd, havgAdd, havgAdd, havgConst] at h1
  simpa only [err, vAdd] using h1

/-- Per-key form with ordinary rational averages over both finite
challenge spaces. This exposes the same extractor and two reductions to
a classical random-oracle simulation with the tape fixed. -/
theorem finite_draw_extraction {num den : Nat} (clear : Clearing p num den)
    (s : Strict p) (hs : ChallengeAlphabet p S) (ht : 1 ≤ p.tau)
    (g : InteractiveResamplingGame p) (A : Mat) :
    (∀ W, some W ∈ (runExtractor S g A).support → Witness g A W) ∧
    AdaptiveQrom.avg law.samples (fun J => AdaptiveQrom.avg (matrices S p.K p.tau)
      (fun M => AdaptiveQrom.bit (gameAnchorAcceptBool p g A J M))) ≤
    AdaptiveQrom.value ((runExtractor S g A).prob Option.isSome +
      (Frac.ofDiv (p.K + 1) (S.length ^ p.tau) + epsGramExact S.length p.tau +
        Frac.ofDiv (p.K * num) den) +
      (runBcons S g A).prob (won p A (betaConsUncond p)) +
      (runBuniqWald S g A).prob (won p A (betaUniq p))) := by
  refine ⟨fun _ h => extractor_sound h, ?_⟩
  have convert (l : List Mat) (pos : 0 < l.length) (f : Mat → Frac) :
      val ((draw l).eval f) = AdaptiveQrom.avg l (fun x => val (f x)) := by
    rw [← show (draw l).E f = val ((draw l).eval f) from rfl, drawE, vDiv _ _ pos]
    simp only [AdaptiveQrom.avg, Rat.div_def, Rat.natCast_ofNat, Rat.one_mul]
    rw [Rat.mul_comm]
  have h := valLE.mp (perKeyLinear clear s hs ht g A)
  have pos : 0 < (matrices S p.K p.tau).length := by
    rw [matSize]
    exact Nat.pow_pos (by have := hs.2.1; omega)
  have hb (b : Bool) : val (hit b) = AdaptiveQrom.bit b := by cases b <;> simp [hit,AdaptiveQrom.bit]
  unfold acceptance projections challenges Experiment.prob at h
  rw [convert _ law.nonempty] at h
  simp only [convert _ pos, hb] at h
  exact h

end

/-- Independent-entry Bin1 specialization. -/
theorem theorem3_wald_linear_knowledge_soundness
    (p : GramParams) (S : List Int) (g : InteractiveResamplingGame p)
    (keys : List Mat) (hk : 0 < keys.length)
    (s : Strict p) (hs : ChallengeAlphabet p S) (ht : 1 ≤ p.tau) :
    let eps := keyAvg keys (acceptance S g)
    let epsExt := keyAvg keys (fun A => (runExtractor S g A).prob Option.isSome)
    let advCons := keyAvg keys (fun A => (runBcons S g A).prob (won p A (betaConsUncond p)))
    let advUniqWald := keyAvg keys (fun A => (runBuniqWald S g A).prob (won p A (betaUniq p)))
    let err := Frac.ofDiv (p.K + 1) (S.length ^ p.tau) + epsGramExact S.length p.tau +
      Frac.ofDiv p.K (2 ^ p.nProj)
    (∀ A, (runExtractor S g A).calls ≤ ((p.K + 1 : Nat) : Frac) ∧
      (runBcons S g A).calls ≤ ((p.K + 1 : Nat) : Frac) ∧
      (runBuniqWald S g A).calls ≤ ((2 * (p.K + 1) : Nat) : Frac)) ∧
    (∀ A W, some W ∈ (runExtractor S g A).support → Witness g A W) ∧
    eps ≤ epsExt + err + advCons + advUniqWald := by
  simpa only [Nat.mul_one] using theorem3_wald_linear_knowledge_soundness_of_clearing
    p (denseClearing s) S g keys hk s hs ht

/-! ## Reply queries and finite-fuel resampling

The runners use `ProverView` and explicit `ReplyProg.queryReply` nodes.
`evalOracleReply` counts these nodes along each path. The counts cover
the modeled reply interface only. They do not measure evaluation of
arbitrary Lean functions, header computation or sampling work.

A row can time out after `T` trials. The uniqueness runner restricts
its second phase to `W` attempts. The finite-fuel theorem bounds the combined
error using both fuel caps and the expected costs averaged over anchors.
-/

/-- Statement, commitment and header functions supplied to the
runners. The reply function is a separate input to the interpreter. -/
structure ProverView (p : GramParams) where
  N      : Nat
  nPub   : Nat
  L      : Mat
  c_col  : Nat → Vec
  O      : Mat
  U      : Nat → Vec
  commit : Mat → (Nat → Vec)
  header : Mat → Mat → (Nat → Vec) × Mat

def proverView (g : InteractiveResamplingGame p) : ProverView p :=
  ⟨g.N, g.nPub, g.L, g.c_col, g.O, g.U, g.commit, g.header⟩

private theorem allRangeBool_congr (n : Nat) {f h : Nat → Bool}
    (eq : ∀ i, i < n → f i = h i) : allRangeBool n f = allRangeBool n h := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [allRangeBool, ih (fun i hi => eq i (by omega)), eq n (Nat.lt_succ_self _)]

/-- Pure anchor verifier checking an explicitly supplied prover reply `Z`
    without reading `g.reply`. -/
def checkAnchorReply (p : GramParams) (v : ProverView p) (A J M : Mat) (Z : Nat → Vec) : Bool :=
  let C := v.commit A
  let YG := v.header A J
  checkPerColPublicIoGramBool p v.N v.nPub v.L v.c_col v.O v.U A J C YG.1 YG.2
    (matOfCols M) Z

def wiresView (p : GramParams) (v : ProverView p) (W : Mat) (a : Nat) :=
  perColAffineWire p.M v.L v.c_col a (W a)

def witnessCheckView (p : GramParams) (v : ProverView p) (A W : Mat) : Bool :=
  allRangeBool p.K fun a =>
    allRangeBool (nSis p) (fun k => decide
      (ip p.M (A k) (W a) % (p.q : Int) = v.commit A a k % (p.q : Int))) &&
    decide (sq p.M (W a) ≤ (2 * bCol p) * (2 * bCol p)) &&
    allRangeBool v.N (fun r => decide (wiresView p v W a r = 0 ∨ wiresView p v W a r = 1)) &&
    allRangeBool v.nPub (fun r => decide (ip p.M (v.O r) (W a) = v.U a r))

/-- Syntax of the finite programs, with one constructor for an explicit reply query. -/
inductive ReplyProg (α : Type) : Type where
  | ret (x : α) : ReplyProg α
  | sampleVec (xs : List Vec) (k : Vec → ReplyProg α) : ReplyProg α
  | sampleMat (xs : List Mat) (k : Mat → ReplyProg α) : ReplyProg α
  | queryReply (J M : Mat) (k : (Nat → Vec) → ReplyProg α) : ReplyProg α

namespace ReplyProg

def bind {α β : Type} : ReplyProg α → (α → ReplyProg β) → ReplyProg β
  | .ret x, f => f x
  | .sampleVec xs k, f => .sampleVec xs (fun v => (k v).bind f)
  | .sampleMat xs k, f => .sampleMat xs (fun M => (k M).bind f)
  | .queryReply J M k, f => .queryReply J M (fun Z => (k Z).bind f)

/-- Every uniform draw list in the program is nonempty. -/
inductive Nonempty {α : Type} : ReplyProg α → Prop where
  | ret (x : α) : Nonempty (.ret x)
  | sampleVec {xs : List Vec} {k : Vec → ReplyProg α} (pos : 0 < xs.length)
      (hk : ∀ v ∈ xs, Nonempty (k v)) : Nonempty (.sampleVec xs k)
  | sampleMat {xs : List Mat} {k : Mat → ReplyProg α} (pos : 0 < xs.length)
      (hk : ∀ M ∈ xs, Nonempty (k M)) : Nonempty (.sampleMat xs k)
  | queryReply (J M : Mat) {k : (Nat → Vec) → ReplyProg α}
      (hk : ∀ Z, Nonempty (k Z)) : Nonempty (.queryReply J M k)

theorem Nonempty.bind {α β : Type} {prog : ReplyProg α} {f : α → ReplyProg β}
    (hp : prog.Nonempty) (hf : ∀ x, (f x).Nonempty) : (prog.bind f).Nonempty := by
  induction hp with
  | ret x => exact hf x
  | sampleVec pos _ ih => exact .sampleVec pos (fun v hv => ih v hv)
  | sampleMat pos _ ih => exact .sampleMat pos (fun M hM => ih M hM)
  | queryReply J M _ ih => exact .queryReply J M (fun Z => ih Z)

end ReplyProg

/-- Interpret draws and reply requests. Each `queryReply` increments
the per-path natural-number counter and adds one to `Experiment.calls`. -/
def evalOracleReply {α : Type} (g : InteractiveResamplingGame p) (A : Mat) :
    ReplyProg α → Experiment (α × Nat)
  | .ret x => Experiment.pure (x, 0)
  | .sampleVec xs k => (Experiment.draw xs).bind fun v => evalOracleReply g A (k v)
  | .sampleMat xs k => (Experiment.draw xs).bind fun M => evalOracleReply g A (k M)
  | .queryReply J M k =>
      let Z := g.reply A J (matOfCols M)
      let d := evalOracleReply g A (k Z)
      { support := d.support.map (fun res => (res.1, res.2 + 1))
        eval := fun f => d.eval (fun res => f (res.1, res.2 + 1))
        calls := 1 + d.calls }

/-- True operational expected `g.reply` invocation count: the exact expectation of
    the per-path `Nat` invocation counter `res.2` over the execution tree. -/
def opExpectedCalls {α : Type} (g : InteractiveResamplingGame p) (A : Mat)
    (prog : ReplyProg α) : Frac :=
  (evalOracleReply g A prog).eval (fun res => (res.2 : Frac))

/-- Operational probability of an output predicate `q : α → Bool`. -/
def opProb {α : Type} (g : InteractiveResamplingGame p) (A : Mat)
    (prog : ReplyProg α) (q : α → Bool) : Frac :=
  (evalOracleReply g A prog).prob (fun res => q res.1)

private theorem evalOracleReply_law {α : Type} (g : InteractiveResamplingGame p) (A : Mat)
    {prog : ReplyProg α} (h : prog.Nonempty) : (evalOracleReply g A prog).Law := by
  induction h with
  | ret x => exact lawPure (x, 0)
  | sampleVec pos _ ih => exact (lawDraw pos).bind fun v hv => ih v hv
  | sampleMat pos _ ih => exact (lawDraw pos).bind fun M hM => ih M hM
  | queryReply J M _ ih =>
      have hd := ih (g.reply A J (matOfCols M))
      constructor
      · intro f k hle
        exact hd.mono fun res hres => hle (res.1, res.2 + 1) (List.mem_map.mpr ⟨res, hres, rfl⟩)
      · intro c; exact hd.const c
      · intro f k; exact hd.add _ _
      · intro c f; exact hd.mul c _

/-- `Experiment.calls` on `evalOracleReply` is provably equal to the expected value
    of the exact per-path `Nat` invocation counter `res.2`. -/
theorem evalOracleReply_calls_eq_opExpectedCalls {α : Type} (g : InteractiveResamplingGame p)
    (A : Mat) {prog : ReplyProg α} (h : prog.Nonempty) :
    val (evalOracleReply g A prog).calls = val (opExpectedCalls g A prog) := by
  unfold opExpectedCalls
  induction h with
  | ret x => simp [evalOracleReply, Experiment.pure]
  | sampleVec pos _ ih =>
      change val (0 + (draw _).eval (fun v => (evalOracleReply g A _).calls)) =
        (draw _).E (fun v => (evalOracleReply g A _).eval (fun res => (res.2 : Frac)))
      rw [vAdd, vZero, Rat.zero_add]
      exact (lawDraw pos).congr fun v hv => ih v hv
  | sampleMat pos _ ih =>
      change val (0 + (draw _).eval (fun M => (evalOracleReply g A _).calls)) =
        (draw _).E (fun M => (evalOracleReply g A _).eval (fun res => (res.2 : Frac)))
      rw [vAdd, vZero, Rat.zero_add]
      exact (lawDraw pos).congr fun M hM => ih M hM
  | queryReply J M hk ih =>
      rename_i k
      let sub := k (g.reply A J (matOfCols M))
      have hd := evalOracleReply_law g A (hk (g.reply A J (matOfCols M)))
      change val (1 + (evalOracleReply g A sub).calls) =
        (evalOracleReply g A sub).E (fun res => ((res.2 + 1 : Nat) : Frac))
      rw [vAdd, vOne, ih (g.reply A J (matOfCols M))]
      have heq : (evalOracleReply g A sub).E (fun res => ((res.2 + 1 : Nat) : Frac)) =
          (evalOracleReply g A sub).E (fun res => (1 : Frac) + (res.2 : Frac)) := by
        apply hd.congr
        intro res _
        rw [vAdd, vOne, vNat, vNat, Rat.natCast_add, Rat.natCast_ofNat, Rat.add_comm]
      rw [heq, hd.add, hd.const, vOne]
      rfl

private theorem evalOracleReply_bind_val {α β : Type} (g : InteractiveResamplingGame p) (A : Mat)
    {prog : ReplyProg α} (h : prog.Nonempty) (f : α → ReplyProg β) (_hf : ∀ x, (f x).Nonempty)
    (k : β → Frac) :
    (evalOracleReply g A (prog.bind f)).E (fun res => k res.1) =
      (evalOracleReply g A prog).E (fun r => (evalOracleReply g A (f r.1)).eval (fun r' => k r'.1)) := by
  induction h with
  | ret x => rfl
  | sampleVec pos _ ih =>
      exact (lawDraw pos).congr fun v hv => ih v hv
  | sampleMat pos _ ih =>
      exact (lawDraw pos).congr fun M hM => ih M hM
  | queryReply J M _ ih =>
      exact ih (g.reply A J (matOfCols M))

private theorem evalOracleReply_bind_support {α β : Type} (g : InteractiveResamplingGame p) (A : Mat)
    (prog : ReplyProg α) (f : α → ReplyProg β) {y : β} {n : Nat}
    (hy : (y, n) ∈ (evalOracleReply g A (prog.bind f)).support) :
    ∃ x m n', (x, m) ∈ (evalOracleReply g A prog).support ∧
      (y, n') ∈ (evalOracleReply g A (f x)).support ∧ n = m + n' := by
  induction prog generalizing n with
  | ret x =>
      exact ⟨x, 0, n, List.mem_singleton.mpr rfl, hy, (Nat.zero_add n).symm⟩
  | sampleVec xs k ih =>
      obtain ⟨v, hv, hmem⟩ := List.mem_flatMap.mp hy
      obtain ⟨x, m, n', hx, hy', hn⟩ := ih v hmem
      exact ⟨x, m, n', List.mem_flatMap.mpr ⟨v, hv, hx⟩, hy', hn⟩
  | sampleMat xs k ih =>
      obtain ⟨M, hM, hmem⟩ := List.mem_flatMap.mp hy
      obtain ⟨x, m, n', hx, hy', hn⟩ := ih M hmem
      exact ⟨x, m, n', List.mem_flatMap.mpr ⟨M, hM, hx⟩, hy', hn⟩
  | queryReply J M k ih =>
      obtain ⟨res, hres, heq⟩ := List.mem_map.mp hy
      cases heq
      obtain ⟨x, m, n', hx, hy', hn⟩ := ih (g.reply A J (matOfCols M)) hres
      exact ⟨x, m + 1, n', List.mem_map.mpr ⟨(x, m), hx, rfl⟩, hy', by omega⟩

/-- Exact operational additivity of expected `g.reply` call counts under sequential composition. -/
theorem opExpectedCalls_bind {α β : Type} (g : InteractiveResamplingGame p) (A : Mat)
    {prog : ReplyProg α} (h : prog.Nonempty) (f : α → ReplyProg β) (hf : ∀ x, (f x).Nonempty) :
    val (opExpectedCalls g A (prog.bind f)) =
      val (opExpectedCalls g A prog) +
        (evalOracleReply g A prog).E (fun r => opExpectedCalls g A (f r.1)) := by
  rw [← evalOracleReply_calls_eq_opExpectedCalls g A (h.bind hf),
      ← evalOracleReply_calls_eq_opExpectedCalls g A h]
  have hcongr : (evalOracleReply g A prog).E (fun r => opExpectedCalls g A (f r.1)) =
      (evalOracleReply g A prog).E (fun r => (evalOracleReply g A (f r.1)).calls) :=
    (evalOracleReply_law g A h).congr fun r _ =>
      (evalOracleReply_calls_eq_opExpectedCalls g A (hf r.1)).symm
  rw [hcongr]
  clear hcongr
  induction h with
  | ret x =>
      simp [ReplyProg.bind, evalOracleReply, Experiment.pure, Experiment.E, Rat.zero_add]
  | sampleVec pos hk ih =>
      rename_i xs k
      change val (0 + (draw xs).eval (fun v => (evalOracleReply g A ((k v).bind f)).calls)) =
        val (0 + (draw xs).eval (fun v => (evalOracleReply g A (k v)).calls)) +
          (draw xs).E (fun v => (evalOracleReply g A (k v)).eval (fun r => (evalOracleReply g A (f r.1)).calls))
      simp only [vAdd, vZero, Rat.zero_add]
      change (draw xs).E _ = (draw xs).E _ + (draw xs).E _
      rw [← (lawDraw pos).add]
      exact (lawDraw pos).congr fun v hv => by rw [vAdd]; exact ih v hv
  | sampleMat pos hk ih =>
      rename_i xs k
      change val (0 + (draw xs).eval (fun M => (evalOracleReply g A ((k M).bind f)).calls)) =
        val (0 + (draw xs).eval (fun M => (evalOracleReply g A (k M)).calls)) +
          (draw xs).E (fun M => (evalOracleReply g A (k M)).eval (fun r => (evalOracleReply g A (f r.1)).calls))
      simp only [vAdd, vZero, Rat.zero_add]
      change (draw xs).E _ = (draw xs).E _ + (draw xs).E _
      rw [← (lawDraw pos).add]
      exact (lawDraw pos).congr fun M hM => by rw [vAdd]; exact ih M hM
  | queryReply J M hk ih =>
      rename_i k
      let sub := k (g.reply A J (matOfCols M))
      change val (1 + (evalOracleReply g A (sub.bind f)).calls) =
        val (1 + (evalOracleReply g A sub).calls) +
          (evalOracleReply g A sub).E (fun r => (evalOracleReply g A (f r.1)).calls)
      rw [vAdd, vAdd, ih (g.reply A J (matOfCols M)), Rat.add_assoc]

/-! ### Geometric series and Bernoulli helpers over `Rat` -/

private theorem vPow (x : Frac) (n : Nat) : val (x ^ n) = (val x) ^ n := by
  induction n with
  | zero => rw [Rat.pow_zero]; exact vOne
  | succ n ih =>
      change val (x ^ n * x) = (val x) ^ (n + 1)
      rw [vMul, ih, Rat.pow_succ]

private def geoSum (r : Rat) : Nat → Rat
  | 0 => 0
  | n + 1 => 1 + r * geoSum r n

private def geoSumFrac (r : Frac) : Nat → Frac
  | 0 => 0
  | n + 1 => 1 + r * geoSumFrac r n

private theorem geoSumFrac_val (r : Frac) (n : Nat) :
    val (geoSumFrac r n) = geoSum (val r) n := by
  induction n with
  | zero => exact vZero
  | succ n ih => rw [geoSumFrac, vAdd, vOne, vMul, ih, geoSum]

private theorem geoSum_telescope (x : Rat) (n : Nat) :
    x * geoSum (1 - x) n = 1 - (1 - x) ^ n := by
  induction n with
  | zero =>
      simp only [geoSum, Rat.mul_zero, Rat.pow_zero]
      grind only
  | succ n ih =>
      rw [geoSum, Rat.mul_add, Rat.mul_one, ← Rat.mul_assoc, Rat.mul_comm x (1 - x),
          Rat.mul_assoc, ih, Rat.pow_succ]
      grind only

private theorem geoSum_nonneg {r : Rat} (hr : 0 ≤ r) (n : Nat) : 0 ≤ geoSum r n := by
  induction n with
  | zero => exact Rat.le_refl
  | succ n ih =>
      rw [geoSum]
      exact Rat.add_nonneg (by decide) (Rat.mul_nonneg hr ih)

private theorem pow_le_one_of_unit {r : Rat} (h0 : 0 ≤ r) (h1 : r ≤ 1) (n : Nat) :
    0 ≤ r ^ n ∧ r ^ n ≤ 1 := by
  induction n with
  | zero =>
      rw [Rat.pow_zero]
      exact ⟨by decide, Rat.le_refl⟩
  | succ n ih =>
      rw [Rat.pow_succ]
      exact ⟨Rat.mul_nonneg ih.1 h0,
        Rat.le_trans (Rat.mul_le_mul_of_nonneg_right ih.2 h0) (by simpa [Rat.one_mul] using h1)⟩

private theorem pow_mono_unit {a b : Rat} (ha0 : 0 ≤ a) (hab : a ≤ b) (n : Nat) :
    a ^ n ≤ b ^ n := by
  have hb0 : 0 ≤ b := Rat.le_trans ha0 hab
  induction n with
  | zero => rw [Rat.pow_zero, Rat.pow_zero]; exact Rat.le_refl
  | succ n ih =>
      rw [Rat.pow_succ, Rat.pow_succ]
      exact Rat.le_trans (Rat.mul_le_mul_of_nonneg_right ih ha0)
        (Rat.mul_le_mul_of_nonneg_left hab (Rat.pow_nonneg (n := n) hb0))

private theorem unit_mul_pow_le_inv {x : Rat} (h0 : 0 ≤ x) (h1 : x ≤ 1) (W : Nat) :
    ((W + 1 : Nat) : Rat) * (x * (1 - x) ^ W) ≤ 1 := by
  have hr0 : 0 ≤ 1 - x := by grind only
  have hr1 : 1 - x ≤ 1 := by grind only
  have hgeo : ∀ n : Nat, ((n + 1 : Nat) : Rat) * (1 - x) ^ n ≤ geoSum (1 - x) (n + 1) := by
    intro n
    induction n with
    | zero =>
        simp only [geoSum, Rat.pow_zero, Rat.mul_zero, Rat.add_zero, Nat.zero_add]
        rw [Rat.natCast_ofNat, Rat.one_mul]
        exact Rat.le_refl
    | succ n ih =>
        rw [geoSum, Rat.pow_succ]
        have hstep : ((n + 2 : Nat) : Rat) * ((1 - x) ^ n * (1 - x)) =
            (1 - x) ^ (n + 1) + (1 - x) * (((n + 1 : Nat) : Rat) * (1 - x) ^ n) := by
          rw [Rat.pow_succ, Rat.natCast_add, Rat.natCast_ofNat]
          grind only
        rw [hstep]
        exact plus (pow_le_one_of_unit hr0 hr1 (n + 1)).2
          (Rat.mul_le_mul_of_nonneg_left ih hr0)
  have hmul := Rat.mul_le_mul_of_nonneg_left (hgeo W) h0
  rw [geoSum_telescope] at hmul
  have hpow := (pow_le_one_of_unit hr0 hr1 (W + 1)).1
  have hre : x * (((W + 1 : Nat) : Rat) * (1 - x) ^ W) =
      ((W + 1 : Nat) : Rat) * (x * (1 - x) ^ W) := by grind only
  rw [hre] at hmul
  grind only

private theorem fiberPartialGeomCalls_eq_geoSum (k F T : Nat) (hF : 0 < F) :
    val (fiberPartialGeomCalls k F T) = geoSum (((F - k : Nat) : Rat) / (F : Rat)) T := by
  induction T with
  | zero => simp [fiberPartialGeomCalls, geoSum]
  | succ T ih =>
      rw [fiberPartialGeomCalls, vAdd, vOne, vMul, vDiv _ _ hF, ih, geoSum]

private theorem bernoulli_step {k : Nat} {d a h : Rat}
    (hd0 : 0 ≤ d) (hd1 : d ≤ 1) (ha : a ≤ d) (hlo : 1 - (k : Rat) * d ≤ h) (hh0 : 0 ≤ h) :
    1 - ((k + 1 : Nat) : Rat) * d ≤ (1 - a) * h := by
  have h1 : (1 - d) * h ≤ (1 - a) * h :=
    Rat.mul_le_mul_of_nonneg_right (by grind only) hh0
  have h2 : 0 ≤ (k : Rat) * (d * d) :=
    Rat.mul_nonneg Rat.natCast_nonneg (Rat.mul_nonneg hd0 hd0)
  have h3 : (1 - d) * (1 - (k : Rat) * d) ≤ (1 - d) * h :=
    Rat.mul_le_mul_of_nonneg_left hlo (by grind only)
  have h4 : 1 - ((k + 1 : Nat) : Rat) * d ≤ (1 - d) * (1 - (k : Rat) * d) := by
    rw [Rat.natCast_add, Rat.natCast_ofNat]; grind only
  exact Rat.le_trans h4 (Rat.le_trans h3 h1)

/-! ### Fuel-bounded operational geometric fiber resampling -/

/-- Fuel-bounded geometric resampling loop on row `a` of anchor `(J, M)`.
    Uses ONLY `v : ProverView p` and `ReplyProg.queryReply`.
    On acceptance returns `some (r, Z)` carrying both the accepted row `r` and its
    already-queried prover reply `Z` so post-processing makes ZERO further calls. -/
def resampleRowProg (p : GramParams) (v : ProverView p) (S : List Int)
    (A J M : Mat) (a : Nat) : Nat → ReplyProg (Option (Vec × (Nat → Vec)))
  | 0 => .ret none
  | T + 1 =>
      .sampleVec (vectors S p.tau) fun r =>
        let M' := setMatRow p.tau M a r
        .queryReply J M' fun Z =>
          if checkAnchorReply p v A J M' Z then
            .ret (some (r, Z))
          else
            resampleRowProg p v S A J M a T

private theorem resampleRowProg_nonempty (p : GramParams) (v : ProverView p) {S : List Int}
    (sp : 0 < S.length) (A J M : Mat) (a T : Nat) :
    (resampleRowProg p v S A J M a T).Nonempty := by
  induction T with
  | zero => exact .ret none
  | succ T ih =>
      refine .sampleVec (by rw [vecSize]; exact Nat.pow_pos sp) fun r _ =>
        .queryReply _ _ fun Z => ?_
      split
      · exact .ret _
      · exact ih

/-- Every halted output `some (r, Z)` of `resampleRowProg` lies in `accFiber` and
    carries the exact prover reply `g.reply A J (matOfCols (setMatRow p.tau M a r))`. -/
theorem resampleRowProg_support (g : InteractiveResamplingGame p) (S : List Int)
    (A J M : Mat) (a T : Nat) {r : Vec} {Z : Nat → Vec} {n : Nat}
    (h : (some (r, Z), n) ∈ (evalOracleReply g A (resampleRowProg p (proverView g) S A J M a T)).support) :
    r ∈ accFiber S p.tau (gameAnchorAcceptBool p g A J) M a ∧
    Z = g.reply A J (matOfCols (setMatRow p.tau M a r)) := by
  induction T generalizing n with
  | zero => simp [resampleRowProg, evalOracleReply, Experiment.pure] at h
  | succ T ih =>
      obtain ⟨r0, hr0, hmem⟩ := List.mem_flatMap.mp h
      obtain ⟨res, hres, heq⟩ := List.mem_map.mp hmem
      rcases res with ⟨opt, m⟩
      simp only [Prod.mk.injEq] at heq
      obtain ⟨rfl, rfl⟩ := heq
      by_cases ok : gameAnchorAcceptBool p g A J (setMatRow p.tau M a r0)
      · have hchk : checkAnchorReply p (proverView g) A J (setMatRow p.tau M a r0)
            (g.reply A J (matOfCols (setMatRow p.tau M a r0))) = true := ok
        simp only [hchk, ↓reduceIte, evalOracleReply, Experiment.pure, List.mem_singleton,
          Prod.mk.injEq, Option.some.injEq] at hres
        obtain ⟨⟨rfl, rfl⟩, _⟩ := hres
        exact ⟨List.mem_filter.mpr ⟨hr0, ok⟩, rfl⟩
      · have hchk : checkAnchorReply p (proverView g) A J (setMatRow p.tau M a r0)
            (g.reply A J (matOfCols (setMatRow p.tau M a r0))) = false :=
          Bool.eq_false_iff.mpr ok
        simp only [hchk, Bool.false_eq_true, ↓reduceIte] at hres
        exact ih hres

/-- **Exact Operational Single-Row Halting Law & Call Count**:
    For every finite fuel `T : Nat`:
    1. Expected value of `f` on the halted output equals `(1 - ((F - k)/F)^T) * (draw accFiber).E f`
       when `0 < k` (and `0` when `k = 0`). In particular, for ALL `T ≥ 1` on any nonempty
       accepting fiber, halting probability is `1 - ((F - k)/F)^T > 0` and the **conditional
       output law given halting equals `draw (accFiber S p.tau acc M a)` identically**.
    2. The **true operational expected `g.reply` invocation count** equals
       `fiberPartialGeomCalls k F T`, which is `≤ fiberGeomCondExpectedCalls k F = F / k`
       whenever `0 < k`. -/
theorem resampleRowProg_halting_law_and_calls (g : InteractiveResamplingGame p) {S : List Int}
    (sp : 0 < S.length) (A J M : Mat) (a T : Nat) :
    let acc := gameAnchorAcceptBool p g A J
    let F := S.length ^ p.tau
    let k := (accFiber S p.tau acc M a).length
    let q : Rat := ((F - k : Nat) : Rat) / (F : Rat)
    let prog := resampleRowProg p (proverView g) S A J M a T
    (∀ f : Vec → Frac,
      (evalOracleReply g A prog).E (fun res => match res.1 with | some rz => f rz.1 | none => 0) =
        if 0 < k then (1 - q ^ T) * (draw (accFiber S p.tau acc M a)).E f else 0) ∧
    (0 < k → 1 ≤ T →
      let pHalt := val (opProb g A prog Option.isSome)
      0 < pHalt ∧ pHalt = 1 - q ^ T ∧
      ∀ f : Vec → Frac,
        (evalOracleReply g A prog).E (fun res => match res.1 with | some rz => f rz.1 | none => 0) / pHalt =
          (draw (accFiber S p.tau acc M a)).E f) ∧
    val (opExpectedCalls g A prog) = val (fiberPartialGeomCalls k F T) ∧
    (0 < k → val (opExpectedCalls g A prog) ≤ val (fiberGeomCondExpectedCalls k F)) := by
  dsimp only
  let acc := gameAnchorAcceptBool p g A J
  let F := S.length ^ p.tau
  let k := (accFiber S p.tau acc M a).length
  let q : Rat := ((F - k : Nat) : Rat) / (F : Rat)
  have hF : 0 < F := Nat.pow_pos sp
  have hkLe : k ≤ F := by dsimp only [k, F]; rw [← vecSize S p.tau]; exact List.length_filter_le _ _
  have hvecPos : 0 < (vectors S p.tau).length := by rw [vecSize]; exact hF
  have hnotCount : ((vectors S p.tau).filter (fun r => !acc (setMatRow p.tau M a r))).length = F - k := by
    have hpart : ∀ (l : List Vec) (b : Vec → Bool),
        (l.filter b).length + (l.filter (fun x => !b x)).length = l.length := by
      intro l b; induction l with
      | nil => rfl
      | cons x l ih =>
          cases hb : b x <;> simp only [List.filter_cons, hb, Bool.not_true, Bool.not_false,
            ↓reduceIte, Bool.false_eq_true, List.length_cons] <;> omega
    have hp := hpart (vectors S p.tau) (fun r => acc (setMatRow p.tau M a r))
    have hl : (vectors S p.tau).length = F := vecSize S p.tau
    have hkEq : ((vectors S p.tau).filter (fun r => acc (setMatRow p.tau M a r))).length = k := rfl
    rw [hkEq, hl] at hp
    omega
  have hfailRate : (draw (vectors S p.tau)).E (fun r => if acc (setMatRow p.tau M a r) then 0 else (1 : Frac)) = q := by
    have heq : (draw (vectors S p.tau)).E (fun r => if acc (setMatRow p.tau M a r) then 0 else (1 : Frac)) =
        (draw (vectors S p.tau)).E (fun r => if !acc (setMatRow p.tau M a r) then (1 : Frac) else 0) :=
      (lawDraw hvecPos).congr fun r _ => by cases acc (setMatRow p.tau M a r) <;> rfl
    rw [heq, weightedHit _ _ 1 hvecPos, hnotCount, vecSize, vMul, vDiv _ _ hF, vOne, Rat.mul_one]
  have hlaw : ∀ (T : Nat) (f : Vec → Frac),
      (evalOracleReply g A (resampleRowProg p (proverView g) S A J M a T)).E
        (fun res => match res.1 with | some rz => f rz.1 | none => 0) =
        if 0 < k then (1 - q ^ T) * (draw (accFiber S p.tau acc M a)).E f else 0 := by
    intro T
    induction T with
    | zero =>
        intro f
        simp only [resampleRowProg, evalOracleReply, Experiment.pure, Experiment.E, Rat.pow_zero, vZero]
        split <;> grind only
    | succ T ih =>
        intro f
        let prevE : Rat := if 0 < k then (1 - q ^ T) * (draw (accFiber S p.tau acc M a)).E f else 0
        have hstep : (evalOracleReply g A (resampleRowProg p (proverView g) S A J M a (T + 1))).E
            (fun res => match res.1 with | some rz => f rz.1 | none => 0) =
            (draw (vectors S p.tau)).E (fun r => if acc (setMatRow p.tau M a r) then f r else 0) +
            q * prevE := by
          have h1 : (evalOracleReply g A (resampleRowProg p (proverView g) S A J M a (T + 1))).E
              (fun res => match res.1 with | some rz => f rz.1 | none => 0) =
              (draw (vectors S p.tau)).E (fun r =>
                (if acc (setMatRow p.tau M a r) then f r else 0) +
                (if acc (setMatRow p.tau M a r) then 0 else
                  (evalOracleReply g A (resampleRowProg p (proverView g) S A J M a T)).eval
                    (fun res => match res.1 with | some rz => f rz.1 | none => 0))) := by
            apply (lawDraw hvecPos).congr
            intro r _
            by_cases ok : acc (setMatRow p.tau M a r)
            · have hchk : checkAnchorReply p (proverView g) A J (setMatRow p.tau M a r)
                  (g.reply A J (matOfCols (setMatRow p.tau M a r))) = true := ok
              simp [evalOracleReply, hchk, ok, Experiment.pure, vAdd, Rat.add_zero]
            · have hchk : checkAnchorReply p (proverView g) A J (setMatRow p.tau M a r)
                  (g.reply A J (matOfCols (setMatRow p.tau M a r))) = false :=
                Bool.eq_false_iff.mpr ok
              simp [evalOracleReply, hchk, ok, vAdd, Rat.zero_add]
          rw [h1, (lawDraw hvecPos).add]
          congr 1
          let cVal : Frac := (evalOracleReply g A (resampleRowProg p (proverView g) S A J M a T)).eval
            (fun res => match res.1 with | some rz => f rz.1 | none => 0)
          have h2 : (draw (vectors S p.tau)).E (fun r =>
              if acc (setMatRow p.tau M a r) then 0 else cVal) =
              val cVal * (draw (vectors S p.tau)).E (fun r => if acc (setMatRow p.tau M a r) then 0 else (1 : Frac)) := by
            rw [← (lawDraw hvecPos).mul]
            apply (lawDraw hvecPos).congr
            intro r _
            by_cases ok : acc (setMatRow p.tau M a r) <;> simp [ok, Rat.mul_zero, Rat.mul_one]
          rw [h2, hfailRate, Rat.mul_comm]
          exact congrArg (q * ·) (ih f)
        rw [hstep]
        have hhit : (draw (vectors S p.tau)).E (fun r => if acc (setMatRow p.tau M a r) then f r else 0) =
            if 0 < k then ((k : Rat) / (F : Rat)) * (draw (accFiber S p.tau acc M a)).E f else 0 := by
          rw [drawE, ← vTotal, vFilter, vecSize, vDiv _ _ hF, Rat.natCast_ofNat]
          by_cases hk : 0 < k
          · simp only [hk, ↓reduceIte, drawE, ← vTotal]
            rw [vDiv 1 (accFiber S p.tau acc M a).length hk, Rat.natCast_ofNat]
            have hkNe : (k : Rat) ≠ 0 := Rat.ne_of_gt (Rat.natCast_pos.mpr hk)
            change (1 : Rat) / (F : Rat) * val (total (accFiber S p.tau acc M a) f) =
              (k : Rat) / (F : Rat) * ((1 : Rat) / (k : Rat) * val (total (accFiber S p.tau acc M a) f))
            rw [Rat.div_def, Rat.one_mul, ← Rat.mul_assoc,
                Rat.div_def, Rat.div_def, Rat.one_mul, Rat.mul_assoc (k : Rat),
                Rat.mul_comm (F : Rat)⁻¹ (k : Rat)⁻¹, ← Rat.mul_assoc (k : Rat),
                Rat.mul_inv_cancel _ hkNe, Rat.one_mul]
          · have hk0 : k = 0 := by omega
            have hnil : accFiber S p.tau acc M a = [] := List.eq_nil_of_length_eq_zero hk0
            simp only [hk, ↓reduceIte]
            change (1 : Rat) / (F : Rat) * val (total (accFiber S p.tau acc M a) f) = 0
            rw [hnil]; simp [total, Rat.mul_zero]
        rw [hhit]
        by_cases hk : 0 < k
        · simp only [hk, ↓reduceIte, prevE]
          have hkq : (k : Rat) / (F : Rat) + q = 1 := by
            unfold q
            rw [Rat.div_def, Rat.div_def, ← Rat.add_mul, ← Rat.natCast_add,
                Nat.add_sub_of_le hkLe, Rat.mul_inv_cancel _ (Rat.ne_of_gt (Rat.natCast_pos.mpr hF))]
          rw [Rat.pow_succ]
          grind only
        · simp [hk, prevE, Rat.mul_zero, Rat.add_zero]
  have hcalls : ∀ T : Nat,
      val (opExpectedCalls g A (resampleRowProg p (proverView g) S A J M a T)) =
        val (fiberPartialGeomCalls k F T) := by
    intro T
    induction T with
    | zero =>
        unfold opExpectedCalls resampleRowProg evalOracleReply Experiment.pure fiberPartialGeomCalls
        rfl
    | succ T ih =>
        rw [← evalOracleReply_calls_eq_opExpectedCalls g A (resampleRowProg_nonempty p (proverView g) sp A J M a (T + 1))]
        rw [fiberPartialGeomCalls, vAdd, vOne, vMul, vDiv _ _ hF]
        change val (0 + (draw (vectors S p.tau)).eval (fun r =>
          1 + (evalOracleReply g A (if checkAnchorReply p (proverView g) A J (setMatRow p.tau M a r)
                (g.reply A J (matOfCols (setMatRow p.tau M a r)))
              then ReplyProg.ret (some (r, g.reply A J (matOfCols (setMatRow p.tau M a r))))
              else resampleRowProg p (proverView g) S A J M a T)).calls)) = _
        rw [vAdd, vZero, Rat.zero_add]
        change (draw (vectors S p.tau)).E _ = _
        have hSplitIf : (draw (vectors S p.tau)).E (fun r =>
            1 + (evalOracleReply g A (if checkAnchorReply p (proverView g) A J (setMatRow p.tau M a r)
                  (g.reply A J (matOfCols (setMatRow p.tau M a r)))
                then ReplyProg.ret (some (r, g.reply A J (matOfCols (setMatRow p.tau M a r))))
                else resampleRowProg p (proverView g) S A J M a T)).calls) =
            (draw (vectors S p.tau)).E (fun r =>
              1 + (if acc (setMatRow p.tau M a r) then (0 : Frac)
                else (evalOracleReply g A (resampleRowProg p (proverView g) S A J M a T)).calls)) := by
          apply (lawDraw hvecPos).congr
          intro r _
          by_cases ok : acc (setMatRow p.tau M a r)
          · have hchk : checkAnchorReply p (proverView g) A J (setMatRow p.tau M a r)
                (g.reply A J (matOfCols (setMatRow p.tau M a r))) = true := ok
            simp [hchk, ok, evalOracleReply, Experiment.pure]
          · have hchk : checkAnchorReply p (proverView g) A J (setMatRow p.tau M a r)
                (g.reply A J (matOfCols (setMatRow p.tau M a r))) = false := Bool.eq_false_iff.mpr ok
            simp [hchk, ok]
        rw [hSplitIf]
        have hstep : (draw (vectors S p.tau)).E (fun r =>
            1 + (if acc (setMatRow p.tau M a r) then (0 : Frac)
              else (evalOracleReply g A (resampleRowProg p (proverView g) S A J M a T)).calls)) =
            1 + q * val (fiberPartialGeomCalls k F T) := by
          rw [(lawDraw hvecPos).add, (lawDraw hvecPos).const, vOne]
          congr 1
          let cT := (evalOracleReply g A (resampleRowProg p (proverView g) S A J M a T)).calls
          have hcT : val cT = val (fiberPartialGeomCalls k F T) :=
            (evalOracleReply_calls_eq_opExpectedCalls g A
              (resampleRowProg_nonempty p (proverView g) sp A J M a T)).trans ih
          have h2 : (draw (vectors S p.tau)).E (fun r => if acc (setMatRow p.tau M a r) then 0 else cT) =
              val cT * (draw (vectors S p.tau)).E (fun r => if acc (setMatRow p.tau M a r) then 0 else (1 : Frac)) := by
            rw [← (lawDraw hvecPos).mul]
            apply (lawDraw hvecPos).congr
            intro r _
            by_cases ok : acc (setMatRow p.tau M a r) <;> simp [ok, Rat.mul_zero, Rat.mul_one]
          rw [h2, hfailRate, hcT, Rat.mul_comm]
        exact hstep
  refine ⟨hlaw T, ?_, hcalls T, ?_⟩
  · intro hk hT
    have hpHalt : val (opProb g A (resampleRowProg p (proverView g) S A J M a T) Option.isSome) = 1 - q ^ T := by
      have h1 := hlaw T (fun _ => 1)
      rw [ite_eq_left hk, (lawDraw hk).const 1, vOne, Rat.mul_one] at h1
      have h2 : val (opProb g A (resampleRowProg p (proverView g) S A J M a T) Option.isSome) =
          (evalOracleReply g A (resampleRowProg p (proverView g) S A J M a T)).E
            (fun res => match res.1 with | some _ => (1 : Frac) | none => 0) := by
        apply (evalOracleReply_law g A (resampleRowProg_nonempty p (proverView g) sp A J M a T)).congr
        intro ⟨opt, _⟩ _
        cases opt <;> simp [hit]
      exact h2.trans h1
    have hq0 : 0 ≤ q := by
      unfold q; rw [Rat.div_def]
      exact Rat.mul_nonneg Rat.natCast_nonneg (Rat.le_of_lt (Rat.inv_pos.mpr (Rat.natCast_pos.mpr hF)))
    have hkq : (k : Rat) / (F : Rat) + q = 1 := by
      unfold q
      rw [Rat.div_def, Rat.div_def, ← Rat.add_mul, ← Rat.natCast_add,
          Nat.add_sub_of_le hkLe, Rat.mul_inv_cancel _ (Rat.ne_of_gt (Rat.natCast_pos.mpr hF))]
    have hkPosR : (0 : Rat) < (k : Rat) / (F : Rat) := by
      rw [Rat.div_def]
      exact Rat.mul_pos (Rat.natCast_pos.mpr hk) (Rat.inv_pos.mpr (Rat.natCast_pos.mpr hF))
    have hqLt1 : q < 1 := by grind only
    have hqPowLt1 : q ^ T < 1 := by
      cases T with
      | zero => omega
      | succ t =>
          rw [Rat.pow_succ]
          have hle := (pow_le_one_of_unit hq0 (Rat.le_of_lt hqLt1) t).2
          have hm1 : q ^ t * q ≤ 1 * q := Rat.mul_le_mul_of_nonneg_right hle hq0
          rw [Rat.one_mul] at hm1
          grind only
    have hpPos : 0 < val (opProb g A (resampleRowProg p (proverView g) S A J M a T) Option.isSome) := by
      rw [hpHalt]; grind only
    refine ⟨hpPos, hpHalt, fun f => ?_⟩
    rw [hlaw T f, ite_eq_left hk, hpHalt, Rat.mul_comm,
        Rat.mul_div_cancel (Rat.ne_of_gt (by rw [← hpHalt]; exact hpPos))]
  · intro hk
    rw [hcalls T, fiberPartialGeomCalls_eq_geoSum k F T hF]
    unfold fiberGeomCondExpectedCalls
    rw [ite_eq_left hk, vDiv _ _ hk]
    have hkq : 1 - (k : Rat) / (F : Rat) = q := by
      have hsum : (k : Rat) / (F : Rat) + q = 1 := by
        unfold q
        rw [Rat.div_def, Rat.div_def, ← Rat.add_mul, ← Rat.natCast_add,
            Nat.add_sub_of_le hkLe, Rat.mul_inv_cancel _ (Rat.ne_of_gt (Rat.natCast_pos.mpr hF))]
      grind only
    have htel := geoSum_telescope ((k : Rat) / (F : Rat)) T
    rw [hkq] at htel
    have hq0 : 0 ≤ q := by
      unfold q; rw [Rat.div_def]
      exact Rat.mul_nonneg Rat.natCast_nonneg (Rat.le_of_lt (Rat.inv_pos.mpr (Rat.natCast_pos.mpr hF)))
    have hle1 : (k : Rat) / (F : Rat) * geoSum q T ≤ 1 := by
      rw [htel]
      have hnn := Rat.pow_nonneg (n := T) hq0
      grind only
    have hFkPos : (0 : Rat) < (F : Rat) / (k : Rat) := by
      rw [Rat.div_def]
      exact Rat.mul_pos (Rat.natCast_pos.mpr hF) (Rat.inv_pos.mpr (Rat.natCast_pos.mpr hk))
    have hmul := Rat.mul_le_mul_of_nonneg_left hle1 (Rat.le_of_lt hFkPos)
    have hcancel : (F : Rat) / (k : Rat) * ((k : Rat) / (F : Rat) * geoSum q T) = geoSum q T := by
      rw [← Rat.mul_assoc, Rat.div_def, Rat.div_def]
      have hkNe := Rat.ne_of_gt (Rat.natCast_pos.mpr hk)
      have hFNe := Rat.ne_of_gt (Rat.natCast_pos.mpr hF)
      have hprod : (F : Rat) * (k : Rat)⁻¹ * ((k : Rat) * (F : Rat)⁻¹) = 1 := by
        rw [Rat.mul_assoc, ← Rat.mul_assoc (k : Rat)⁻¹, Rat.inv_mul_cancel _ hkNe,
            Rat.one_mul, Rat.mul_inv_cancel _ hFNe]
      rw [hprod, Rat.one_mul]
    rw [hcancel, Rat.mul_one] at hmul
    exact hmul

/-- All-`k`-row fuel-bounded operational fiber sampler. -/
def resampleRowsProg (p : GramParams) (v : ProverView p) (S : List Int)
    (A J M : Mat) (T : Nat) : Nat → ReplyProg (Option (Mat × (Nat → Nat → Vec)))
  | 0 => .ret (some (fun _ _ => 0, fun _ _ _ => 0))
  | a + 1 =>
      (resampleRowProg p v S A J M a T).bind fun optR =>
        match optR with
        | none => .ret none
        | some (r, Z) =>
            (resampleRowsProg p v S A J M T a).bind fun optRs =>
              match optRs with
              | none => .ret none
              | some (rs, Zs) =>
                  .ret (some (updateForkTuple rs a r, fun b => if b = a then Z else Zs b))

private theorem resampleRowsProg_nonempty (p : GramParams) (v : ProverView p) {S : List Int}
    (sp : 0 < S.length) (A J M : Mat) (T k : Nat) :
    (resampleRowsProg p v S A J M T k).Nonempty := by
  induction k with
  | zero => exact .ret _
  | succ k ih =>
      refine (resampleRowProg_nonempty p v sp A J M k T).bind fun optR => ?_
      cases optR with
      | none => exact .ret none
      | some rz =>
          refine ih.bind fun optRs => ?_
          cases optRs with
          | none => exact .ret none
          | some _ => exact .ret _

/-- Product halting probability across rows `0 .. k-1` at fuel `T`. -/
def rowsHaltProb (S : List Int) (n : Nat) (acc : Mat → Bool) (M : Mat) (T : Nat) : Nat → Rat
  | 0 => 1
  | a + 1 =>
      let F := S.length ^ n
      let ka := (accFiber S n acc M a).length
      (1 - (((F - ka : Nat) : Rat) / (F : Rat)) ^ T) * rowsHaltProb S n acc M T a

private theorem rowsHaltProb_bounds {S : List Int} {K n : Nat} {acc : Mat → Bool} {M : Mat}
    (nd : S.Nodup) (sp : 0 < S.length) (hm : InAlphabetMat S K n M) (ok : acc M)
    (T k : Nat) (hk : k ≤ K) :
    let F := S.length ^ n
    let d : Rat := (((F - 1 : Nat) : Rat) / (F : Rat)) ^ T
    1 - (k : Rat) * d ≤ rowsHaltProb S n acc M T k ∧
    0 ≤ rowsHaltProb S n acc M T k ∧
    rowsHaltProb S n acc M T k ≤ 1 ∧
    (1 ≤ T → 0 < rowsHaltProb S n acc M T k) := by
  dsimp only
  let F := S.length ^ n
  have hF : 0 < F := Nat.pow_pos sp
  have hFpos : (0 : Rat) < (F : Rat) := Rat.natCast_pos.mpr hF
  have hd0 : 0 ≤ (((F - 1 : Nat) : Rat) / (F : Rat)) := by
    rw [Rat.div_def]; exact Rat.mul_nonneg Rat.natCast_nonneg (Rat.le_of_lt (Rat.inv_pos.mpr hFpos))
  have hd1 : (((F - 1 : Nat) : Rat) / (F : Rat)) ≤ 1 := by
    rw [Rat.div_def]
    have hle : ((F - 1 : Nat) : Rat) ≤ (F : Rat) := Rat.natCast_le_natCast.mpr (by omega)
    have hmul := Rat.mul_le_mul_of_nonneg_right hle (Rat.le_of_lt (Rat.inv_pos.mpr hFpos))
    rwa [Rat.mul_inv_cancel _ (Rat.ne_of_gt hFpos)] at hmul
  have hdPow := pow_le_one_of_unit hd0 hd1 T
  induction k with
  | zero =>
      simp only [rowsHaltProb, Rat.natCast_ofNat, Rat.zero_mul, Rat.sub_eq_add_neg, Rat.neg_zero,
        Rat.add_zero]
      exact ⟨Rat.le_refl, by decide, Rat.le_refl, fun _ => by decide⟩
  | succ k ih =>
      obtain ⟨hlo, hnn, hle1, hpos⟩ := ih (by omega)
      have hkaPos : 0 < (accFiber S n acc M k).length := fiberPos nd hm ok hk
      have hkaLe : (accFiber S n acc M k).length ≤ F := by
        dsimp only [F]; rw [← vecSize S n]; exact List.length_filter_le _ _
      let qa : Rat := (((F - (accFiber S n acc M k).length : Nat) : Rat) / (F : Rat))
      have hqa0 : 0 ≤ qa := by
        unfold qa; rw [Rat.div_def]
        exact Rat.mul_nonneg Rat.natCast_nonneg (Rat.le_of_lt (Rat.inv_pos.mpr hFpos))
      have hqaLeD : qa ≤ (((F - 1 : Nat) : Rat) / (F : Rat)) := by
        unfold qa; rw [Rat.div_def, Rat.div_def]
        exact Rat.mul_le_mul_of_nonneg_right (Rat.natCast_le_natCast.mpr (by omega))
          (Rat.le_of_lt (Rat.inv_pos.mpr hFpos))
      have hqaPowLe : qa ^ T ≤ (((F - 1 : Nat) : Rat) / (F : Rat)) ^ T := pow_mono_unit hqa0 hqaLeD T
      have hqaPow := pow_le_one_of_unit hqa0 (Rat.le_trans hqaLeD hd1) T
      have h1m0 : 0 ≤ 1 - qa ^ T := by grind only
      have h1m1 : 1 - qa ^ T ≤ 1 := by grind only
      rw [rowsHaltProb]
      change 1 - ((k + 1 : Nat) : Rat) * _ ≤ (1 - qa ^ T) * _ ∧ _
      refine ⟨bernoulli_step hdPow.1 hdPow.2 hqaPowLe hlo hnn,
        Rat.mul_nonneg h1m0 hnn,
        Rat.le_trans (Rat.mul_le_mul_of_nonneg_right h1m1 hnn) (by simpa [Rat.one_mul] using hle1),
        fun hT => ?_⟩
      have hkaSum : ((accFiber S n acc M k).length : Rat) / (F : Rat) + qa = 1 := by
        unfold qa
        rw [Rat.div_def, Rat.div_def, ← Rat.add_mul, ← Rat.natCast_add,
            Nat.add_sub_of_le hkaLe, Rat.mul_inv_cancel _ (Rat.ne_of_gt hFpos)]
      have hkaPosR : (0 : Rat) < ((accFiber S n acc M k).length : Rat) / (F : Rat) := by
        rw [Rat.div_def]
        exact Rat.mul_pos (Rat.natCast_pos.mpr hkaPos) (Rat.inv_pos.mpr hFpos)
      have hqaLt1 : qa < 1 := by grind only
      have hqaPowLt1 : qa ^ T < 1 := by
        cases T with
        | zero => omega
        | succ t =>
            rw [Rat.pow_succ]
            have hle := (pow_le_one_of_unit hqa0 (Rat.le_of_lt hqaLt1) t).2
            have hm1 := Rat.mul_le_mul_of_nonneg_right hle hqa0
            rw [Rat.one_mul] at hm1
            grind only
      exact Rat.mul_pos (by grind only) (hpos hT)

private theorem resampleRowsProg_support (g : InteractiveResamplingGame p) (S : List Int)
    (A J M : Mat) (T k : Nat) {rs : Mat} {Zs : Nat → Nat → Vec} {n : Nat}
    (h : (some (rs, Zs), n) ∈ (evalOracleReply g A (resampleRowsProg p (proverView g) S A J M T k)).support) :
    rs ∈ (fibers S p.tau (gameAnchorAcceptBool p g A J) M k).support ∧
    ∀ a, a < k → Zs a = g.reply A J (matOfCols (setMatRow p.tau M a (rs a))) := by
  induction k generalizing rs Zs n with
  | zero =>
      simp only [resampleRowsProg, evalOracleReply, Experiment.pure, List.mem_singleton,
        Prod.mk.injEq, Option.some.injEq] at h
      obtain ⟨⟨rfl, rfl⟩, _⟩ := h
      exact ⟨List.mem_singleton.mpr rfl, fun _ ha => by omega⟩
  | succ k ih =>
      obtain ⟨optR, _, _, hR, hRest, _⟩ := evalOracleReply_bind_support g A _ _ h
      cases optR with
      | none => simp [evalOracleReply, Experiment.pure] at hRest
      | some rz =>
          obtain ⟨r, Z⟩ := rz
          obtain ⟨hrMem, hZeq⟩ := resampleRowProg_support g S A J M k T hR
          obtain ⟨optRs, _, _, hRs, hFin, _⟩ := evalOracleReply_bind_support g A _ _ hRest
          cases optRs with
          | none => simp [evalOracleReply, Experiment.pure] at hFin
          | some pRs =>
              obtain ⟨rs0, Zs0⟩ := pRs
              simp only [evalOracleReply, Experiment.pure, List.mem_singleton,
                Prod.mk.injEq, Option.some.injEq] at hFin
              obtain ⟨⟨rfl, rfl⟩, _⟩ := hFin
              obtain ⟨hrs0Mem, hZs0Eq⟩ := ih hRs
              refine ⟨?_, fun a ha => ?_⟩
              · rw [fibers]
                exact List.mem_flatMap.mpr ⟨r, hrMem, List.mem_flatMap.mpr ⟨rs0, hrs0Mem,
                  List.mem_singleton.mpr rfl⟩⟩
              · by_cases eq : a = k
                · subst eq; simp [updateForkTuple, hZeq]
                · simp [updateForkTuple, eq, hZs0Eq a (by omega)]

/-- At an accepting anchor in the alphabet, the expectation on
successful outputs is the fiber expectation scaled by `rowsHaltProb`.
The expected query count is at most the sum of the row cost bounds. -/
theorem resampleRowsProg_halting_law_and_calls (hs : ChallengeAlphabet p S)
    (g : InteractiveResamplingGame p) (A J M : Mat) (hm : InAlphabetMat S p.K p.tau M)
    (ok : gameAnchorAcceptBool p g A J M) (T k : Nat) (hk : k ≤ p.K) :
    let acc := gameAnchorAcceptBool p g A J
    let F := S.length ^ p.tau
    let prog := resampleRowsProg p (proverView g) S A J M T k
    (∀ f : Mat → Frac,
      (evalOracleReply g A prog).E (fun res => match res.1 with | some pRs => f pRs.1 | none => 0) =
        rowsHaltProb S p.tau acc M T k * (fibers S p.tau acc M k).E f) ∧
    val (opExpectedCalls g A prog) ≤
      val (sumFrac k (fun i => fiberGeomCondExpectedCalls (accFiber S p.tau acc M i).length F)) := by
  dsimp only
  have sp : 0 < S.length := Nat.lt_of_lt_of_le (by decide) hs.2.1
  let acc := gameAnchorAcceptBool p g A J
  let F := S.length ^ p.tau
  induction k with
  | zero =>
      refine ⟨fun f => ?_, ?_⟩
      · simp [resampleRowsProg, evalOracleReply, Experiment.pure, Experiment.E, rowsHaltProb,
          fibers, Rat.one_mul]
      · simp [opExpectedCalls, resampleRowsProg, evalOracleReply, Experiment.pure, sumFrac]
  | succ k ih =>
      obtain ⟨ihLaw, ihCalls⟩ := ih (by omega)
      have hRow := resampleRowProg_halting_law_and_calls g sp A J M k T
      have hkPos : 0 < (accFiber S p.tau acc M k).length := fiberPos hs.1 hm ok hk
      have hRowNE := resampleRowProg_nonempty p (proverView g) sp A J M k T
      have hRowsNE := resampleRowsProg_nonempty p (proverView g) sp A J M T k
      let cont : Option (Vec × (Nat → Vec)) → ReplyProg (Option (Mat × (Nat → Nat → Vec))) :=
        fun optR => match optR with
        | none => ReplyProg.ret none
        | some (r, Z) => (resampleRowsProg p (proverView g) S A J M T k).bind fun optRs =>
            match optRs with
            | none => ReplyProg.ret none
            | some (rs, Zs) => ReplyProg.ret (some (updateForkTuple rs k r,
                fun b => if b = k then Z else Zs b))
      have hContNE : ∀ optR : Option (Vec × (Nat → Vec)), (cont optR).Nonempty := by
        intro optR
        cases optR with
        | none => exact .ret none
        | some rz =>
            refine hRowsNE.bind fun optRs => ?_
            cases optRs with
            | none => exact .ret none
            | some _ => exact .ret _
      constructor
      · intro f
        let gF : Option (Mat × (Nat → Nat → Vec)) → Frac := fun opt =>
          match opt with | some pRs => f pRs.1 | none => 0
        rw [resampleRowsProg]
        change (evalOracleReply g A ((resampleRowProg p (proverView g) S A J M k T).bind cont)).E (fun res => gF res.1) = _
        rw [evalOracleReply_bind_val g A hRowNE cont hContNE gF]
        have hInner : (evalOracleReply g A (resampleRowProg p (proverView g) S A J M k T)).E
            (fun r => (evalOracleReply g A (cont r.1)).eval (fun r' => gF r'.1)) =
            (evalOracleReply g A (resampleRowProg p (proverView g) S A J M k T)).E
              (fun r => match r.1 with
                | some rz =>
                    (evalOracleReply g A (resampleRowsProg p (proverView g) S A J M T k)).eval
                      (fun r' => match r'.1 with
                        | some pRs => f (updateForkTuple pRs.1 k rz.1)
                        | none => 0)
                | none => 0) := by
          apply (evalOracleReply_law g A hRowNE).congr
          intro r _
          cases hr : r.1 with
          | none => simp [cont, evalOracleReply, Experiment.pure, gF]
          | some rz =>
              let wrapRow : Option (Mat × (Nat → Nat → Vec)) → ReplyProg (Option (Mat × (Nat → Nat → Vec))) :=
                fun optRs => match optRs with
                | none => ReplyProg.ret none
                | some (rs, Zs) => ReplyProg.ret (some (updateForkTuple rs k rz.1, fun b => if b = k then rz.2 else Zs b))
              change (evalOracleReply g A ((resampleRowsProg p (proverView g) S A J M T k).bind wrapRow)).E (fun r' => gF r'.1) = _
              rw [evalOracleReply_bind_val g A hRowsNE wrapRow (fun optRs => by cases optRs <;> exact .ret _) gF]
              exact (evalOracleReply_law g A hRowsNE).congr fun r' _ => by
                cases r'.1 <;> simp [wrapRow, gF, evalOracleReply, Experiment.pure]
        rw [hInner]
        have hRowApply := hRow.1 (fun r =>
          (evalOracleReply g A (resampleRowsProg p (proverView g) S A J M T k)).eval
            (fun r' => match r'.1 with | some pRs => f (updateForkTuple pRs.1 k r) | none => 0))
        rw [hRowApply, ite_eq_left hkPos]
        rw [rowsHaltProb, Rat.mul_assoc]
        congr 1
        have hDrawEq : (draw (accFiber S p.tau acc M k)).E
            (fun r => (evalOracleReply g A (resampleRowsProg p (proverView g) S A J M T k)).eval
              (fun r' => match r'.1 with | some pRs => f (updateForkTuple pRs.1 k r) | none => 0)) =
            rowsHaltProb S p.tau acc M T k *
              (draw (accFiber S p.tau acc M k)).E
                (fun r => (fibers S p.tau acc M k).eval fun rs => f (updateForkTuple rs k r)) := by
          rw [drawE, drawE, Rat.mul_comm (rowsHaltProb S p.tau acc M T k), Rat.mul_assoc]
          congr 1
          rw [Rat.mul_comm _ (rowsHaltProb S p.tau acc M T k), ← rsumMul]
          apply congrArg List.sum
          apply List.map_congr_left
          intro r _
          exact ihLaw (fun rs => f (updateForkTuple rs k r))
        exact hDrawEq
      · rw [resampleRowsProg]
        change val (opExpectedCalls g A ((resampleRowProg p (proverView g) S A J M k T).bind cont)) ≤ _
        rw [opExpectedCalls_bind g A hRowNE cont hContNE, sumFrac, vAdd]
        have hRowLe := hRow.2.2.2 hkPos
        have hTailLe : (evalOracleReply g A (resampleRowProg p (proverView g) S A J M k T)).E
            (fun r => opExpectedCalls g A (cont r.1)) ≤
            val (opExpectedCalls g A (resampleRowsProg p (proverView g) S A J M T k)) := by
          apply (evalOracleReply_law g A hRowNE).upper
          intro r _
          cases hr : r.1 with
          | none =>
              simp only [cont, opExpectedCalls, evalOracleReply, Experiment.pure, vNat, Rat.natCast_ofNat]
              exact valNN _
          | some rz =>
              simp only [cont]
              let wrapRow : Option (Mat × (Nat → Nat → Vec)) → ReplyProg (Option (Mat × (Nat → Nat → Vec))) :=
                fun optRs => match optRs with
                | none => ReplyProg.ret none
                | some (rs, Zs) => ReplyProg.ret (some (updateForkTuple rs k rz.1, fun b => if b = k then rz.2 else Zs b))
              rw [opExpectedCalls_bind g A hRowsNE wrapRow
                (fun optRs => by cases optRs <;> exact .ret _)]
              have hzero : (evalOracleReply g A (resampleRowsProg p (proverView g) S A J M T k)).E
                  (fun r' => opExpectedCalls g A (wrapRow r'.1)) = 0 := by
                have hc : (evalOracleReply g A (resampleRowsProg p (proverView g) S A J M T k)).E
                    (fun r' => opExpectedCalls g A (wrapRow r'.1)) =
                    (evalOracleReply g A (resampleRowsProg p (proverView g) S A J M T k)).E (fun _ => 0) :=
                  (evalOracleReply_law g A hRowsNE).congr fun r' _ => by
                    cases r'.1 <;> simp [wrapRow, opExpectedCalls, evalOracleReply, Experiment.pure]
                rw [hc, (evalOracleReply_law g A hRowsNE).const 0, vZero]
              rw [hzero, Rat.add_zero]
              exact Rat.le_refl
        rw [Rat.add_comm]
        exact plus (Rat.le_trans hTailLe ihCalls) hRowLe

/-! ### Operational `OpAttempt`, `runExtractorOp`, `runBconsOp`, and `runBuniqWaldOp` -/

/-- Recorded operational attempt carrying the coins AND the prover replies returned
    by `ReplyProg.queryReply`, so post-processing makes ZERO additional `g.reply` calls. -/
structure OpAttempt where
  coins : Coins
  anchorReply : Nat → Vec
  forkReplies : Nat → (Nat → Vec)
  anchorOk : Bool

def OpAttempt.isComplete (p : GramParams) (att : OpAttempt) : Bool :=
  att.anchorOk && !anyRangeBool p.K (repeats p att.coins)

def OpAttempt.toTranscript (p : GramParams) (att : OpAttempt) : Transcript where
  J := att.coins.J
  M := att.coins.M
  Z := att.anchorReply
  fork a := setMatRow p.tau att.coins.M a (att.coins.rs a)
  reply a := att.forkReplies a
  j a := first p.tau fun j => decide (att.coins.rs a j ≠ att.coins.M j a)

def extractFromOp (p : GramParams) (v : ProverView p) (A : Mat) (att : OpAttempt) : Option Mat :=
  let t := att.toTranscript p
  let W := integralCols (candidates p t)
  if att.isComplete p && clearedCheck p t W && witnessCheckView p v A W then some W else none

def consVectorFromOp (p : GramParams) (A : Mat) (att : OpAttempt) : Option Vec :=
  let t := att.toTranscript p
  let W := integralCols (candidates p t)
  let e := residual p t W
  if att.isComplete p && clearedCheck p t W then
    ((List.range p.tau).find? fun j => msisCollisionLeBool p A (betaConsUncond p) (e j)).map e
  else none

def uniqVectorFromOp (p : GramParams) (att1 att2 : OpAttempt) : Option Vec :=
  if att1.isComplete p && att2.isComplete p then
    let u := att1.toTranscript p
    let v := att2.toTranscript p
    ((List.range p.K).find? fun a => decide (candidate p u a ≠ candidate p v a)).map
      fun a => cross (delta v a) (delta u a) (dz v a) (dz u a)
  else none

section
variable [law : ProjectionLaw p]

/-- Full operational single-attempt black-box program with per-row resampling fuel `T`.
    Takes ONLY `v : ProverView p` (no access to `g.reply`). -/
def attemptProg (p : GramParams) [law : ProjectionLaw p] (v : ProverView p) (S : List Int)
    (A : Mat) (T : Nat) : ReplyProg (Option OpAttempt) :=
  .sampleMat law.samples fun J =>
    .sampleMat (matrices S p.K p.tau) fun M =>
      .queryReply J M fun Z =>
        if checkAnchorReply p v A J M Z then
          (resampleRowsProg p v S A J M T p.K).bind fun optRs =>
            match optRs with
            | some (rs, Zs) => .ret (some ⟨⟨J, M, rs⟩, Z, Zs, true⟩)
            | none => .ret none
        else
          .ret (some ⟨⟨J, M, fun _ _ => 0⟩, Z, fun _ _ _ => 0, false⟩)

/-- Operational black-box extractor `runExtractorOp` (zero extra `g.reply` calls). -/
def runExtractorOp (p : GramParams) [law : ProjectionLaw p] (v : ProverView p) (S : List Int)
    (A : Mat) (T : Nat) : ReplyProg (Option Mat) :=
  (attemptProg p v S A T).bind fun optAtt =>
    match optAtt with
    | some att => .ret (extractFromOp p v A att)
    | none => .ret none

/-- Operational black-box consistency adversary `runBconsOp` (zero extra `g.reply` calls). -/
def runBconsOp (p : GramParams) [law : ProjectionLaw p] (v : ProverView p) (S : List Int)
    (A : Mat) (T : Nat) : ReplyProg (Option Vec) :=
  (attemptProg p v S A T).bind fun optAtt =>
    match optAtt with
    | some att => .ret (consVectorFromOp p A att)
    | none => .ret none

/-- Operational fuel-bounded repeat-until-complete loop (`W` attempts max). -/
def repeatCompleteProg (p : GramParams) [law : ProjectionLaw p] (v : ProverView p) (S : List Int)
    (A : Mat) (T : Nat) : Nat → ReplyProg (Option OpAttempt)
  | 0 => .ret none
  | W + 1 =>
      (attemptProg p v S A T).bind fun optAtt =>
        match optAtt with
        | some att =>
            if att.isComplete p then .ret (some att)
            else repeatCompleteProg p v S A T W
        | none => repeatCompleteProg p v S A T W

/-- Operational black-box Wald uniqueness adversary `runBuniqWaldOp` (zero extra `g.reply` calls). -/
def runBuniqWaldOp (p : GramParams) [law : ProjectionLaw p] (v : ProverView p) (S : List Int)
    (A : Mat) (T W : Nat) : ReplyProg (Option Vec) :=
  (attemptProg p v S A T).bind fun optAtt1 =>
    match optAtt1 with
    | some att1 =>
        if att1.isComplete p then
          (repeatCompleteProg p v S A T W).bind fun optAtt2 =>
            match optAtt2 with
            | some att2 => .ret (uniqVectorFromOp p att1 att2)
            | none => .ret none
        else .ret none
    | none => .ret none

private theorem attemptProg_nonempty (p : GramParams) [law : ProjectionLaw p] (v : ProverView p) {S : List Int}
    (sp : 0 < S.length) (A : Mat) (T : Nat) :
    (attemptProg p v S A T).Nonempty := by
  refine .sampleMat law.nonempty fun J _ =>
    .sampleMat (by rw [matSize]; exact Nat.pow_pos sp) fun M _ =>
      .queryReply J M fun Z => ?_
  split
  · refine (resampleRowsProg_nonempty p v sp A J M T p.K).bind fun optRs => ?_
    cases optRs <;> exact .ret _
  · exact .ret _

private theorem repeatCompleteProg_nonempty (p : GramParams) [law : ProjectionLaw p] (v : ProverView p) {S : List Int}
    (sp : 0 < S.length) (A : Mat) (T W : Nat) :
    (repeatCompleteProg p v S A T W).Nonempty := by
  induction W with
  | zero => exact .ret none
  | succ W ih =>
      refine (attemptProg_nonempty p v sp A T).bind fun optAtt => ?_
      cases optAtt with
      | none => exact ih
      | some att =>
          by_cases hc : att.isComplete p
          · simp only [hc, ↓reduceIte]; exact .ret _
          · simp only [hc, Bool.false_eq_true, ↓reduceIte]; exact ih

private theorem runExtractorOp_nonempty (p : GramParams) [law : ProjectionLaw p] (v : ProverView p) {S : List Int}
    (sp : 0 < S.length) (A : Mat) (T : Nat) :
    (runExtractorOp p v S A T).Nonempty :=
  (attemptProg_nonempty p v sp A T).bind fun optAtt => by cases optAtt <;> exact .ret _

private theorem runBconsOp_nonempty (p : GramParams) [law : ProjectionLaw p] (v : ProverView p) {S : List Int}
    (sp : 0 < S.length) (A : Mat) (T : Nat) :
    (runBconsOp p v S A T).Nonempty :=
  (attemptProg_nonempty p v sp A T).bind fun optAtt => by cases optAtt <;> exact .ret _

private theorem runBuniqWaldOp_nonempty (p : GramParams) [law : ProjectionLaw p] (v : ProverView p) {S : List Int}
    (sp : 0 < S.length) (A : Mat) (T W : Nat) :
    (runBuniqWaldOp p v S A T W).Nonempty := by
  refine (attemptProg_nonempty p v sp A T).bind fun optAtt1 => ?_
  cases optAtt1 with
  | none => exact .ret none
  | some att1 =>
      by_cases hc : att1.isComplete p
      · simp only [hc, ↓reduceIte]
        exact (repeatCompleteProg_nonempty p v sp A T W).bind fun optAtt2 => by
          cases optAtt2 <;> exact .ret _
      · simp only [hc, Bool.false_eq_true, ↓reduceIte]; exact .ret none

/-- Support soundness of `attemptProg`: every recorded `OpAttempt` matches the game's
    `attempts` support and agrees with `transcript g A att.coins` on all active rows `< K`. -/
private theorem attemptProg_support (g : InteractiveResamplingGame p) (S : List Int)
    (A : Mat) (T : Nat) {att : OpAttempt} {n : Nat}
    (h : (some att, n) ∈ (evalOracleReply g A (attemptProg p (proverView g) S A T)).support) :
    att.coins ∈ (attempts S g A).support ∧
    att.anchorOk = accepts g A att.coins ∧
    att.anchorReply = g.reply A att.coins.J (matOfCols att.coins.M) ∧
    (att.anchorOk = true → ∀ a, a < p.K →
      att.forkReplies a = g.reply A att.coins.J (matOfCols (setMatRow p.tau att.coins.M a (att.coins.rs a)))) := by
  obtain ⟨J, hJ, hmem⟩ := List.mem_flatMap.mp h
  obtain ⟨M, hM, hmem⟩ := List.mem_flatMap.mp hmem
  obtain ⟨res, hres, heq⟩ := List.mem_map.mp hmem
  rcases res with ⟨opt, m⟩
  simp only [Prod.mk.injEq] at heq
  obtain ⟨rfl, rfl⟩ := heq
  by_cases ok : gameAnchorAcceptBool p g A J M
  · have hchk : checkAnchorReply p (proverView g) A J M (g.reply A J (matOfCols M)) = true := ok
    simp only [hchk, ↓reduceIte] at hres
    obtain ⟨optRs, _, _, hRs, hFin, _⟩ := evalOracleReply_bind_support g A _ _ hres
    cases optRs with
    | none => simp [evalOracleReply, Experiment.pure] at hFin
    | some pRs =>
        obtain ⟨rs, Zs⟩ := pRs
        simp only [evalOracleReply, Experiment.pure, List.mem_singleton,
          Prod.mk.injEq, Option.some.injEq] at hFin
        obtain ⟨rfl, _⟩ := hFin
        obtain ⟨hrsMem, hZsEq⟩ := resampleRowsProg_support g S A J M T p.K hRs
        refine ⟨?_, ok.symm, rfl, fun _ a ha => hZsEq a ha⟩
        exact List.mem_flatMap.mpr ⟨J, hJ, List.mem_flatMap.mpr ⟨M, hM,
          List.mem_flatMap.mpr ⟨rs, by simp only [afterAnchor, ok, ↓reduceIte]; exact hrsMem,
            List.mem_singleton.mpr rfl⟩⟩⟩
  · have hchk : checkAnchorReply p (proverView g) A J M (g.reply A J (matOfCols M)) = false :=
      Bool.eq_false_iff.mpr ok
    simp only [hchk, Bool.false_eq_true, ↓reduceIte, evalOracleReply, Experiment.pure,
      List.mem_singleton, Prod.mk.injEq, Option.some.injEq] at hres
    obtain ⟨rfl, _⟩ := hres
    refine ⟨?_, hchk.symm, rfl, fun h => by contradiction⟩
    exact List.mem_flatMap.mpr ⟨J, hJ, List.mem_flatMap.mpr ⟨M, hM,
      List.mem_flatMap.mpr ⟨fun _ _ => 0, by simp [afterAnchor, ok, Experiment.pure],
        List.mem_singleton.mpr rfl⟩⟩⟩

omit law in
private theorem opAttempt_post_eq (g : InteractiveResamplingGame p) (A : Mat) {att : OpAttempt}
    (hok : att.anchorOk = accepts g A att.coins)
    (hZ : att.anchorReply = g.reply A att.coins.J (matOfCols att.coins.M))
    (hF : att.anchorOk = true → ∀ a, a < p.K →
      att.forkReplies a = g.reply A att.coins.J (matOfCols (setMatRow p.tau att.coins.M a (att.coins.rs a)))) :
    att.isComplete p = complete g A att.coins ∧
    extractFromOp p (proverView g) A att = extract g A att.coins ∧
    consVectorFromOp p A att = consVector g A att.coins ∧
    (∀ a, a < p.K → att.anchorOk = true →
      candidate p (att.toTranscript p) a = candidate p (transcript g A att.coins) a ∧
      delta (att.toTranscript p) a = delta (transcript g A att.coins) a ∧
      dz (att.toTranscript p) a = dz (transcript g A att.coins) a) := by
  have hcomp : att.isComplete p = complete g A att.coins := by
    simp [OpAttempt.isComplete, complete, hok]
  have hrow : ∀ a, a < p.K → att.anchorOk = true →
      candidate p (att.toTranscript p) a = candidate p (transcript g A att.coins) a ∧
      delta (att.toTranscript p) a = delta (transcript g A att.coins) a ∧
      dz (att.toTranscript p) a = dz (transcript g A att.coins) a := by
    intro a ha ht
    have hdz : dz (att.toTranscript p) a = dz (transcript g A att.coins) a := by
      funext i; simp [dz, OpAttempt.toTranscript, transcript, hZ, hF ht a ha]
    have hdel : delta (att.toTranscript p) a = delta (transcript g A att.coins) a := rfl
    exact ⟨by simp [candidate, hdel, hdz], hdel, hdz⟩
  have hcands : att.anchorOk = true →
      candidates p (att.toTranscript p) = candidates p (transcript g A att.coins) := by
    intro ht
    funext a
    by_cases ha : a < p.K
    · simp only [candidates, columns, ha, ↓reduceIte, (hrow a ha ht).1]
    · simp [candidates, columns, ha]
  have hclear : att.anchorOk = true →
      clearedCheck p (att.toTranscript p) (integralCols (candidates p (att.toTranscript p))) =
      clearedCheck p (transcript g A att.coins) (integralCols (candidates p (transcript g A att.coins))) := by
    intro ht
    rw [hcands ht]
    apply allRangeBool_congr p.K; intro a ha
    apply allRangeBool_congr p.M; intro i _
    rw [(hrow a ha ht).2.1, (hrow a ha ht).2.2]
  have hres : att.anchorOk = true →
      residual p (att.toTranscript p) (integralCols (candidates p (att.toTranscript p))) =
      residual p (transcript g A att.coins) (integralCols (candidates p (transcript g A att.coins))) := by
    intro ht
    rw [hcands ht]
    funext j i; simp [residual, OpAttempt.toTranscript, transcript, hZ]
  refine ⟨hcomp, ?_, ?_, hrow⟩
  · unfold extractFromOp extract
    dsimp only
    by_cases hc : complete g A att.coins
    · have ht : att.anchorOk = true := by rw [hok]; exact (Bool.and_eq_true_iff.mp hc).1
      rw [hcomp, hc, hclear ht, hcands ht]; rfl
    · have hf : complete g A att.coins = false := Bool.eq_false_iff.mpr hc
      rw [hcomp, hf]; rfl
  · unfold consVectorFromOp consVector
    dsimp only
    by_cases hc : complete g A att.coins
    · have ht : att.anchorOk = true := by rw [hok]; exact (Bool.and_eq_true_iff.mp hc).1
      rw [hcomp, hc, hclear ht, hres ht]
    · have hf : complete g A att.coins = false := Bool.eq_false_iff.mpr hc
      rw [hcomp, hf]; rfl

private theorem opAttempt_uniq_eq (g : InteractiveResamplingGame p) (A : Mat) {T : Nat}
    {att1 att2 : OpAttempt} {n1 n2 : Nat}
    (h1 : (some att1, n1) ∈ (evalOracleReply g A (attemptProg p (proverView g) S A T)).support)
    (h2 : (some att2, n2) ∈ (evalOracleReply g A (attemptProg p (proverView g) S A T)).support) :
    uniqVectorFromOp p att1 att2 = uniqVector g A att1.coins att2.coins := by
  obtain ⟨_, hok1, hZ1, hF1⟩ := attemptProg_support g S A T h1
  obtain ⟨_, hok2, hZ2, hF2⟩ := attemptProg_support g S A T h2
  obtain ⟨hc1, _, _, hr1⟩ := opAttempt_post_eq g A hok1 hZ1 hF1
  obtain ⟨hc2, _, _, hr2⟩ := opAttempt_post_eq g A hok2 hZ2 hF2
  unfold uniqVectorFromOp uniqVector
  rw [hc1, hc2]
  by_cases hboth : complete g A att1.coins && complete g A att2.coins
  · obtain ⟨c1, c2⟩ := Bool.and_eq_true_iff.mp hboth
    have ht1 : att1.anchorOk = true := by rw [hok1]; exact (Bool.and_eq_true_iff.mp c1).1
    have ht2 : att2.anchorOk = true := by rw [hok2]; exact (Bool.and_eq_true_iff.mp c2).1
    simp only [hboth, ↓reduceIte]
    have hfind : (List.range p.K).find? (fun a => decide (candidate p (att1.toTranscript p) a ≠ candidate p (att2.toTranscript p) a)) =
        (List.range p.K).find? (fun a => decide (candidate p (transcript g A att1.coins) a ≠ candidate p (transcript g A att2.coins) a)) := by
      have haux : ∀ (l : List Nat), (∀ a ∈ l, a < p.K) →
          l.find? (fun a => decide (candidate p (att1.toTranscript p) a ≠ candidate p (att2.toTranscript p) a)) =
          l.find? (fun a => decide (candidate p (transcript g A att1.coins) a ≠ candidate p (transcript g A att2.coins) a)) := by
        intro l hl; induction l with
        | nil => rfl
        | cons a l ihl =>
            have ha := hl a (.head _)
            simp only [List.find?, (hr1 a ha ht1).1, (hr2 a ha ht2).1]
            split
            · rfl
            · exact ihl fun b hb => hl b (.tail _ hb)
      exact haux (List.range p.K) fun a ha => List.mem_range.mp ha
    rw [hfind]
    cases hf : (List.range p.K).find? (fun a => decide (candidate p (transcript g A att1.coins) a ≠ candidate p (transcript g A att2.coins) a)) with
    | none => rfl
    | some a =>
        have ha := List.mem_range.mp (List.mem_of_find?_eq_some hf)
        simp only [Option.map_some, (hr1 a ha ht1).2.1, (hr1 a ha ht1).2.2,
          (hr2 a ha ht2).2.1, (hr2 a ha ht2).2.2]
  · simp [hboth]

/-- Expected reply calls are at most `K + 1`. Timeout has probability
at most `K * ((F - 1)/F)^T`. Returned attempts are dominated by the ideal
law and counting timeouts as accepted recovers the acceptance mass. -/
theorem attemptProg_calls_and_law (hs : ChallengeAlphabet p S)
    (g : InteractiveResamplingGame p) (A : Mat) (T : Nat) :
    let F := S.length ^ p.tau
    opExpectedCalls g A (attemptProg p (proverView g) S A T) ≤ ((p.K + 1 : Nat) : Frac) ∧
    (evalOracleReply g A (attemptProg p (proverView g) S A T)).prob (fun res => res.1.isNone) ≤
      Frac.ofDiv p.K 1 * (Frac.ofDiv (F - 1) F) ^ T ∧
    (∀ Q : Coins → Bool,
      (evalOracleReply g A (attemptProg p (proverView g) S A T)).prob
        (fun res => match res.1 with | some att => Q att.coins | none => false) ≤
      (attempts S g A).prob Q) ∧
    val (acceptance S g A) =
      (evalOracleReply g A (attemptProg p (proverView g) S A T)).E
        (fun res => match res.1 with | some att => hit (accepts g A att.coins) | none => 1) := by
  dsimp only
  have sp : 0 < S.length := Nat.lt_of_lt_of_le (by decide) hs.2.1
  let F := S.length ^ p.tau
  have hF : 0 < F := Nat.pow_pos sp
  have hAttNE := attemptProg_nonempty p (proverView g) sp A T
  let afterProg (J M : Mat) : ReplyProg (Option OpAttempt) :=
    ReplyProg.queryReply J M fun Z =>
      if checkAnchorReply p (proverView g) A J M Z then
        (resampleRowsProg p (proverView g) S A J M T p.K).bind fun optRs =>
          match optRs with
          | some (rs, Zs) => ReplyProg.ret (some (OpAttempt.mk ⟨J, M, rs⟩ Z Zs true))
          | none => ReplyProg.ret none
      else ReplyProg.ret (some (OpAttempt.mk ⟨J, M, fun _ _ => 0⟩ Z (fun _ _ _ => 0) false))
  have hAfterNE (J M : Mat) : (afterProg J M).Nonempty := by
    refine .queryReply J M fun Z => ?_
    split
    · exact (resampleRowsProg_nonempty p (proverView g) sp A J M T p.K).bind fun optRs => by
        cases optRs <;> exact .ret _
    · exact .ret _
  have hAfterCalls : ∀ J M, M ∈ (challenges p S).support →
      val (opExpectedCalls g A (afterProg J M)) ≤
      val (1 + sumFrac p.K (rowCost S p (gameAnchorAcceptBool p g A J) M)) := by
    intro J M hM
    let sub : ReplyProg (Option OpAttempt) :=
      if checkAnchorReply p (proverView g) A J M (g.reply A J (matOfCols M)) then
        (resampleRowsProg p (proverView g) S A J M T p.K).bind fun optRs =>
          match optRs with
          | some (rs, Zs) => ReplyProg.ret (some (OpAttempt.mk ⟨J, M, rs⟩ (g.reply A J (matOfCols M)) Zs true))
          | none => ReplyProg.ret none
      else ReplyProg.ret (some (OpAttempt.mk ⟨J, M, fun _ _ => 0⟩ (g.reply A J (matOfCols M)) (fun _ _ _ => 0) false))
    have hsubNE : sub.Nonempty := by
      unfold sub; split
      · exact (resampleRowsProg_nonempty p (proverView g) sp A J M T p.K).bind fun optRs => by
          cases optRs <;> exact .ret _
      · exact .ret _
    rw [← evalOracleReply_calls_eq_opExpectedCalls g A (hAfterNE J M)]
    change val (1 + (evalOracleReply g A sub).calls) ≤ _
    rw [vAdd, vAdd, evalOracleReply_calls_eq_opExpectedCalls g A hsubNE]
    apply Rat.add_le_add_left.mpr
    by_cases ok : gameAnchorAcceptBool p g A J M
    · have hchk : checkAnchorReply p (proverView g) A J M (g.reply A J (matOfCols M)) = true := ok
      let wrap : Option (Mat × (Nat → Nat → Vec)) → ReplyProg (Option OpAttempt) := fun optRs =>
        match optRs with
        | some (rs, Zs) => ReplyProg.ret (some (OpAttempt.mk ⟨J, M, rs⟩ (g.reply A J (matOfCols M)) Zs true))
        | none => ReplyProg.ret none
      have hsubEq : sub = (resampleRowsProg p (proverView g) S A J M T p.K).bind wrap :=
        ite_eq_left hchk
      rw [hsubEq, opExpectedCalls_bind g A (resampleRowsProg_nonempty p (proverView g) sp A J M T p.K) wrap
        (fun optRs => by cases optRs <;> exact .ret _)]
      have hz : (evalOracleReply g A (resampleRowsProg p (proverView g) S A J M T p.K)).E
          (fun r => opExpectedCalls g A (wrap r.1)) = 0 := by
        have hc : (evalOracleReply g A (resampleRowsProg p (proverView g) S A J M T p.K)).E
            (fun r => opExpectedCalls g A (wrap r.1)) =
            (evalOracleReply g A (resampleRowsProg p (proverView g) S A J M T p.K)).E (fun _ => (0 : Frac)) :=
          (evalOracleReply_law g A (resampleRowsProg_nonempty p (proverView g) sp A J M T p.K)).congr fun r _ => by
            cases r.1 <;> simp [wrap, opExpectedCalls, evalOracleReply, Experiment.pure]
        exact (hc.trans ((evalOracleReply_law g A (resampleRowsProg_nonempty p (proverView g) sp A J M T p.K)).const 0)).trans vZero
      rw [hz, Rat.add_zero]
      have hle := (resampleRowsProg_halting_law_and_calls hs g A J M (matMem hM) ok T p.K (Nat.le_refl _)).2
      have hrowEq : sumFrac p.K (fun i => fiberGeomCondExpectedCalls (accFiber S p.tau (gameAnchorAcceptBool p g A J) M i).length F) =
          sumFrac p.K (rowCost S p (gameAnchorAcceptBool p g A J) M) := by
        have hcongr : ∀ k, sumFrac k (fun i => fiberGeomCondExpectedCalls (accFiber S p.tau (gameAnchorAcceptBool p g A J) M i).length F) =
            sumFrac k (rowCost S p (gameAnchorAcceptBool p g A J) M) := by
          intro k; induction k with
          | zero => rfl
          | succ k ihk => simp only [sumFrac, ihk, rowCost, ok, ↓reduceIte, F]
        exact hcongr p.K
      rwa [← hrowEq]
    · have hchk : checkAnchorReply p (proverView g) A J M (g.reply A J (matOfCols M)) = false :=
        Bool.eq_false_iff.mpr ok
      have hsubEq : sub = ReplyProg.ret (some (OpAttempt.mk ⟨J, M, fun _ _ => 0⟩ (g.reply A J (matOfCols M)) (fun _ _ _ => 0) false)) :=
        ite_eq_right (by simp [hchk])
      rw [hsubEq]
      simpa [opExpectedCalls, evalOracleReply, Experiment.pure] using valNN _
  refine ⟨?_, ?_, ?_, ?_⟩
  · -- (1) `opExpectedCalls ≤ K + 1`
    apply valLE.mpr
    have hCostLe : val (opExpectedCalls g A (attemptProg p (proverView g) S A T)) ≤
        val (expectedCalls S g A) := by
      rw [← attemptCost hs g A]
      rw [← evalOracleReply_calls_eq_opExpectedCalls g A hAttNE]
      change val (0 + (projections p).eval (fun J => (0 + (challenges p S).eval (fun M =>
        (evalOracleReply g A (afterProg J M)).calls)))) ≤
        val (0 + (projections p).eval (fun J => (0 + (challenges p S).eval (fun M =>
          ((afterAnchor S g A J M).bind fun rs => Experiment.pure (Coins.mk J M rs)).calls))))
      simp only [vAdd, vZero, Rat.zero_add]
      apply (projLaw p).mono; intro J _
      simp only [vAdd, vZero, Rat.zero_add]
      apply (chalLaw p hs).mono; intro M hM
      rw [finishCalls (afterLaw hs g A J hM) (Coins.mk J M)]
      rw [evalOracleReply_calls_eq_opExpectedCalls g A (hAfterNE J M)]
      exact hAfterCalls J M hM
    exact Rat.le_trans hCostLe (valLE.mp (expectedCalls_le hs g A))
  · -- (2) Timeout probability `≤ K * ((F - 1)/F)^T`
    apply valLE.mpr
    have hRhs : val (Frac.ofDiv p.K 1 * (Frac.ofDiv (F - 1) F) ^ T) =
        (p.K : Rat) * (((F - 1 : Nat) : Rat) / (F : Rat)) ^ T := by
      rw [vMul, valEq (x := Frac.ofDiv p.K 1) (y := (p.K : Rat)) (by simp [Frac.ofDiv]),
          vPow, vDiv (F - 1) F hF]
    change (projections p).E (fun J => (challenges p S).eval (fun M =>
      (evalOracleReply g A (afterProg J M)).eval (fun res => hit res.1.isNone))) ≤ _
    apply (projLaw p).upper; intro J _
    apply (chalLaw p hs).upper; intro M hM
    let wrapOk : Option (Mat × (Nat → Nat → Vec)) → ReplyProg (Option OpAttempt) := fun optRs =>
      match optRs with
      | some (rs, Zs) => ReplyProg.ret (some (OpAttempt.mk ⟨J, M, rs⟩ (g.reply A J (matOfCols M)) Zs true))
      | none => ReplyProg.ret none
    by_cases ok : gameAnchorAcceptBool p g A J M
    · have hchk : checkAnchorReply p (proverView g) A J M (g.reply A J (matOfCols M)) = true := ok
      have heq : (evalOracleReply g A (afterProg J M)).E (fun res => hit res.1.isNone) =
          1 - rowsHaltProb S p.tau (gameAnchorAcceptBool p g A J) M T p.K := by
        have hrowsNE := resampleRowsProg_nonempty p (proverView g) sp A J M T p.K
        have h1 : (evalOracleReply g A (afterProg J M)).E (fun res => hit res.1.isNone) =
            (evalOracleReply g A (resampleRowsProg p (proverView g) S A J M T p.K)).E
              (fun r => match r.1 with | some _ => 0 | none => (1 : Frac)) := by
          change (evalOracleReply g A (if checkAnchorReply p (proverView g) A J M (g.reply A J (matOfCols M))
              then (resampleRowsProg p (proverView g) S A J M T p.K).bind wrapOk
              else ReplyProg.ret (some (OpAttempt.mk ⟨J, M, fun _ _ => 0⟩ (g.reply A J (matOfCols M)) (fun _ _ _ => 0) false)))).E
            (fun res => hit res.1.isNone) = _
          rw [ite_eq_left hchk, evalOracleReply_bind_val g A hrowsNE wrapOk
            (fun optRs => by cases optRs <;> exact .ret _) (fun opt : Option OpAttempt => hit opt.isNone)]
          exact (evalOracleReply_law g A hrowsNE).congr fun r _ => by
            cases r.1 <;> simp [wrapOk, evalOracleReply, Experiment.pure, hit]
        have hsum : (evalOracleReply g A (resampleRowsProg p (proverView g) S A J M T p.K)).E
            (fun r => match r.1 with | some _ => (1 : Frac) | none => 0) +
            (evalOracleReply g A (resampleRowsProg p (proverView g) S A J M T p.K)).E
            (fun r => match r.1 with | some _ => 0 | none => (1 : Frac)) = 1 := by
          rw [← (evalOracleReply_law g A hrowsNE).add]
          have hc : (evalOracleReply g A (resampleRowsProg p (proverView g) S A J M T p.K)).E
              (fun r => (match r.1 with | some _ => (1 : Frac) | none => 0) +
                (match r.1 with | some _ => 0 | none => (1 : Frac))) =
              (evalOracleReply g A (resampleRowsProg p (proverView g) S A J M T p.K)).E (fun _ => (1 : Frac)) :=
            (evalOracleReply_law g A hrowsNE).congr fun r _ => by
              cases r.1 <;> simp [vAdd, Rat.add_zero, Rat.zero_add]
          exact (hc.trans ((evalOracleReply_law g A hrowsNE).const 1)).trans vOne
        have hsome := (resampleRowsProg_halting_law_and_calls hs g A J M (matMem hM) ok T p.K (Nat.le_refl _)).1
          (fun _ => 1)
        rw [(fiberLaw hs.1 (matMem hM) ok p.K (Nat.le_refl _)).const 1, vOne, Rat.mul_one] at hsome
        rw [h1]
        grind only
      have hlo := (rowsHaltProb_bounds hs.1 sp (matMem hM) ok T p.K (Nat.le_refl _)).1
      change (evalOracleReply g A (afterProg J M)).E (fun res => hit res.1.isNone) ≤ _
      rw [heq, hRhs]
      grind only
    · have hchk : checkAnchorReply p (proverView g) A J M (g.reply A J (matOfCols M)) = false :=
        Bool.eq_false_iff.mpr ok
      have hz : (evalOracleReply g A (afterProg J M)).E (fun res => hit res.1.isNone) = 0 := by
        change (evalOracleReply g A (if checkAnchorReply p (proverView g) A J M (g.reply A J (matOfCols M))
            then (resampleRowsProg p (proverView g) S A J M T p.K).bind wrapOk
            else ReplyProg.ret (some (OpAttempt.mk ⟨J, M, fun _ _ => 0⟩ (g.reply A J (matOfCols M)) (fun _ _ _ => 0) false)))).E _ = 0
        rw [ite_eq_right (by simp [hchk])]
        simp [evalOracleReply, Experiment.pure, Experiment.E, hit]
      change (evalOracleReply g A (afterProg J M)).E (fun res => hit res.1.isNone) ≤ _
      rw [hz]
      exact valNN _
  · -- (3) Domination by `attempts`
    intro Q
    apply valLE.mpr
    change (projections p).E (fun J => (challenges p S).eval (fun M =>
      (evalOracleReply g A (afterProg J M)).eval (fun res => hit (match res.1 with | some att => Q att.coins | none => false)))) ≤
      (projections p).E (fun J => (challenges p S).eval (fun M =>
        ((afterAnchor S g A J M).bind fun rs => Experiment.pure (Coins.mk J M rs)).eval (fun c => hit (Q c))))
    apply (projLaw p).mono; intro J _
    apply (chalLaw p hs).mono; intro M hM
    let wrapOk : Option (Mat × (Nat → Nat → Vec)) → ReplyProg (Option OpAttempt) := fun optRs =>
      match optRs with
      | some (rs, Zs) => ReplyProg.ret (some (OpAttempt.mk ⟨J, M, rs⟩ (g.reply A J (matOfCols M)) Zs true))
      | none => ReplyProg.ret none
    by_cases ok : gameAnchorAcceptBool p g A J M
    · have hchk : checkAnchorReply p (proverView g) A J M (g.reply A J (matOfCols M)) = true := ok
      have hrowsNE := resampleRowsProg_nonempty p (proverView g) sp A J M T p.K
      have hlhs : (evalOracleReply g A (afterProg J M)).E
            (fun res => hit (match res.1 with | some att => Q att.coins | none => false)) =
          rowsHaltProb S p.tau (gameAnchorAcceptBool p g A J) M T p.K *
            (fibers S p.tau (gameAnchorAcceptBool p g A J) M p.K).E (fun rs => hit (Q ⟨J, M, rs⟩)) := by
        change (evalOracleReply g A (if checkAnchorReply p (proverView g) A J M (g.reply A J (matOfCols M))
            then (resampleRowsProg p (proverView g) S A J M T p.K).bind wrapOk
            else ReplyProg.ret (some (OpAttempt.mk ⟨J, M, fun _ _ => 0⟩ (g.reply A J (matOfCols M)) (fun _ _ _ => 0) false)))).E _ = _
        rw [ite_eq_left hchk, evalOracleReply_bind_val g A hrowsNE wrapOk
          (fun optRs => by cases optRs <;> exact .ret _)
          (fun opt : Option OpAttempt => hit (match opt with | some att => Q att.coins | none => false))]
        have hc : (evalOracleReply g A (resampleRowsProg p (proverView g) S A J M T p.K)).E
            (fun r => (evalOracleReply g A (wrapOk r.1)).eval
              (fun r' => hit (match r'.1 with | some att => Q att.coins | none => false))) =
            (evalOracleReply g A (resampleRowsProg p (proverView g) S A J M T p.K)).E
              (fun r => match r.1 with | some pRs => hit (Q ⟨J, M, pRs.1⟩) | none => 0) :=
          (evalOracleReply_law g A hrowsNE).congr fun r _ => by
            cases r.1 <;> simp [wrapOk, evalOracleReply, Experiment.pure, hit]
        exact hc.trans ((resampleRowsProg_halting_law_and_calls hs g A J M (matMem hM) ok T p.K
          (Nat.le_refl _)).1 (fun rs => hit (Q ⟨J, M, rs⟩)))
      have hrhs : ((afterAnchor S g A J M).bind fun rs => Experiment.pure (Coins.mk J M rs)).E
          (fun c => hit (Q c)) =
          (fibers S p.tau (gameAnchorAcceptBool p g A J) M p.K).E (fun rs => hit (Q ⟨J, M, rs⟩)) :=
        afterE ok (fun rs => hit (Q ⟨J, M, rs⟩))
      change (evalOracleReply g A (afterProg J M)).E _ ≤
        ((afterAnchor S g A J M).bind fun rs => Experiment.pure (Coins.mk J M rs)).E _
      rw [hlhs, hrhs]
      have hle1 := (rowsHaltProb_bounds hs.1 sp (matMem hM) ok T p.K (Nat.le_refl _)).2.2.1
      have hnn := valNN ((fibers S p.tau (gameAnchorAcceptBool p g A J) M p.K).eval (fun rs => hit (Q ⟨J, M, rs⟩)))
      have hmul := Rat.mul_le_mul_of_nonneg_right hle1 hnn
      rwa [Rat.one_mul] at hmul
    · have hchk : checkAnchorReply p (proverView g) A J M (g.reply A J (matOfCols M)) = false :=
        Bool.eq_false_iff.mpr ok
      change (evalOracleReply g A (if checkAnchorReply p (proverView g) A J M (g.reply A J (matOfCols M))
          then (resampleRowsProg p (proverView g) S A J M T p.K).bind wrapOk
          else ReplyProg.ret (some (OpAttempt.mk ⟨J, M, fun _ _ => 0⟩ (g.reply A J (matOfCols M)) (fun _ _ _ => 0) false)))).E _ ≤ _
      rw [ite_eq_right (by simp [hchk])]
      simp [evalOracleReply, afterAnchor, ok, Experiment.bind, Experiment.pure, Experiment.E]
  · -- (4) Exact anchor acceptance identity
    unfold acceptance
    change (projections p).E (fun J => (challenges p S).eval (fun M => hit (gameAnchorAcceptBool p g A J M))) =
      (projections p).E (fun J => (challenges p S).eval (fun M =>
        (evalOracleReply g A (afterProg J M)).eval (fun res => match res.1 with | some att => hit (accepts g A att.coins) | none => 1)))
    apply (projLaw p).congr; intro J _
    apply (chalLaw p hs).congr; intro M hM
    let wrapOk : Option (Mat × (Nat → Nat → Vec)) → ReplyProg (Option OpAttempt) := fun optRs =>
      match optRs with
      | some (rs, Zs) => ReplyProg.ret (some (OpAttempt.mk ⟨J, M, rs⟩ (g.reply A J (matOfCols M)) Zs true))
      | none => ReplyProg.ret none
    by_cases ok : gameAnchorAcceptBool p g A J M
    · have hchk : checkAnchorReply p (proverView g) A J M (g.reply A J (matOfCols M)) = true := ok
      have hrowsNE := resampleRowsProg_nonempty p (proverView g) sp A J M T p.K
      change val (hit (gameAnchorAcceptBool p g A J M)) =
        (evalOracleReply g A (if checkAnchorReply p (proverView g) A J M (g.reply A J (matOfCols M))
            then (resampleRowsProg p (proverView g) S A J M T p.K).bind wrapOk
            else ReplyProg.ret (some (OpAttempt.mk ⟨J, M, fun _ _ => 0⟩ (g.reply A J (matOfCols M)) (fun _ _ _ => 0) false)))).E _
      rw [ite_eq_left hchk, evalOracleReply_bind_val g A hrowsNE wrapOk
        (fun optRs => by cases optRs <;> exact .ret _)
        (fun opt : Option OpAttempt => match opt with | some att => hit (accepts g A att.coins) | none => 1)]
      have hc : (evalOracleReply g A (resampleRowsProg p (proverView g) S A J M T p.K)).E
          (fun r => (evalOracleReply g A (wrapOk r.1)).eval
            (fun r' => match r'.1 with | some att => hit (accepts g A att.coins) | none => 1)) =
          (evalOracleReply g A (resampleRowsProg p (proverView g) S A J M T p.K)).E (fun _ => (1 : Frac)) :=
        (evalOracleReply_law g A hrowsNE).congr fun r _ => by
          cases r.1 <;> simp [wrapOk, evalOracleReply, Experiment.pure, accepts, ok, hit]
      rw [hc, (evalOracleReply_law g A hrowsNE).const 1]
      simp [ok, hit]
    · have hchk : checkAnchorReply p (proverView g) A J M (g.reply A J (matOfCols M)) = false :=
        Bool.eq_false_iff.mpr ok
      change val (hit _) =
        (evalOracleReply g A (if checkAnchorReply p (proverView g) A J M (g.reply A J (matOfCols M))
            then (resampleRowsProg p (proverView g) S A J M T p.K).bind wrapOk
            else ReplyProg.ret (some (OpAttempt.mk ⟨J, M, fun _ _ => 0⟩ (g.reply A J (matOfCols M)) (fun _ _ _ => 0) false)))).E _
      rw [ite_eq_right (by simp [hchk])]
      simp [evalOracleReply, Experiment.pure, Experiment.E, accepts, ok, hit]

/-- With one-attempt completion probability `π_T`, successful
expectations and expected query cost both scale by `geoSum (1 - π_T) W`.
For the expectation, the single-attempt contribution is restricted to
completed attempts. This identity includes zero fuel and zero success mass. -/
theorem repeatCompleteProg_halting_law_and_calls (hs : ChallengeAlphabet p S)
    (g : InteractiveResamplingGame p) (A : Mat) (T W : Nat) :
    let attP := attemptProg p (proverView g) S A T
    let piT : Rat := val (opProb g A attP (fun opt => match opt with | some a => a.isComplete p | none => false))
    let cT : Rat := val (opExpectedCalls g A attP)
    let repP := repeatCompleteProg p (proverView g) S A T W
    (∀ f : OpAttempt → Frac,
      (evalOracleReply g A repP).E (fun res => match res.1 with | some a => f a | none => 0) =
        geoSum (1 - piT) W *
          (evalOracleReply g A attP).E (fun res => match res.1 with
            | some a => if a.isComplete p then f a else 0
            | none => 0)) ∧
    val (opExpectedCalls g A repP) = cT * geoSum (1 - piT) W := by
  dsimp only
  have sp : 0 < S.length := Nat.lt_of_lt_of_le (by decide) hs.2.1
  let attP := attemptProg p (proverView g) S A T
  have hAttNE := attemptProg_nonempty p (proverView g) sp A T
  have hAttLaw := evalOracleReply_law g A hAttNE
  let isComp : Option OpAttempt → Bool := fun opt => match opt with | some a => a.isComplete p | none => false
  let piT : Rat := val (opProb g A attP isComp)
  have hNotComp : (evalOracleReply g A attP).E (fun res => hit (!isComp res.1)) = 1 - piT := by
    have hsum : (evalOracleReply g A attP).E (fun res => hit (isComp res.1)) +
        (evalOracleReply g A attP).E (fun res => hit (!isComp res.1)) = 1 := by
      rw [← hAttLaw.add]
      have hc : (evalOracleReply g A attP).E (fun res => hit (isComp res.1) + hit (!isComp res.1)) =
          (evalOracleReply g A attP).E (fun _ => (1 : Frac)) :=
        hAttLaw.congr fun res _ => by cases isComp res.1 <;> simp [hit, vAdd, Rat.add_zero, Rat.zero_add]
      exact (hc.trans (hAttLaw.const 1)).trans vOne
    have hpi : (evalOracleReply g A attP).E (fun res => hit (isComp res.1)) = piT := rfl
    grind only
  let stepCont (W : Nat) : Option OpAttempt → ReplyProg (Option OpAttempt) := fun opt =>
    match opt with
    | some att => if att.isComplete p then ReplyProg.ret (some att) else repeatCompleteProg p (proverView g) S A T W
    | none => repeatCompleteProg p (proverView g) S A T W
  have hstepCont (W : Nat) : ∀ opt : Option OpAttempt, (stepCont W opt).Nonempty := by
    intro opt
    cases opt with
    | none => exact repeatCompleteProg_nonempty p (proverView g) sp A T W
    | some att =>
        by_cases hc : att.isComplete p
        · simp only [stepCont, hc, ↓reduceIte]; exact .ret _
        · simp only [stepCont, hc, Bool.false_eq_true, ↓reduceIte]
          exact repeatCompleteProg_nonempty p (proverView g) sp A T W
  induction W with
  | zero =>
      refine ⟨fun f => ?_, ?_⟩
      · simp [repeatCompleteProg, evalOracleReply, Experiment.pure, Experiment.E, geoSum, Rat.zero_mul]
      · simp [opExpectedCalls, repeatCompleteProg, evalOracleReply, Experiment.pure, geoSum, Rat.mul_zero]
  | succ W ih =>
      obtain ⟨ihLaw, ihCalls⟩ := ih
      constructor
      · intro f
        let gF : Option OpAttempt → Frac := fun opt => match opt with | some a => f a | none => 0
        rw [repeatCompleteProg]
        change (evalOracleReply g A (attP.bind (stepCont W))).E (fun res => gF res.1) = _
        rw [evalOracleReply_bind_val g A hAttNE (stepCont W) (hstepCont W) gF]
        let prev := (evalOracleReply g A (repeatCompleteProg p (proverView g) S A T W)).eval
          (fun res => gF res.1)
        have hsplit : (evalOracleReply g A attP).E
            (fun r => (evalOracleReply g A (stepCont W r.1)).eval (fun r' => gF r'.1)) =
            (evalOracleReply g A attP).E (fun r =>
              (match r.1 with | some a => if a.isComplete p then f a else 0 | none => 0) +
              prev * hit (!isComp r.1)) := by
          apply hAttLaw.congr
          intro r _
          cases hr : r.1 with
          | none =>
              simp [stepCont, isComp, hit, vAdd, vMul, Rat.zero_add, Rat.mul_one, prev]
          | some att =>
              by_cases hc : att.isComplete p
              · simp [stepCont, isComp, hc, hit, gF, evalOracleReply, Experiment.pure, vAdd, vMul, Rat.mul_zero, Rat.add_zero]
              · simp [stepCont, isComp, hc, hit, vAdd, vMul, Rat.zero_add, Rat.mul_one, prev]
        rw [hsplit, hAttLaw.add, hAttLaw.mul, hNotComp, geoSum]
        change _ + val prev * (1 - piT) = _
        have hprev : val prev = geoSum (1 - piT) W *
            (evalOracleReply g A attP).E (fun res => match res.1 with
              | some a => if a.isComplete p then f a else 0 | none => 0) := ihLaw f
        rw [hprev]
        grind only
      · rw [repeatCompleteProg]
        change val (opExpectedCalls g A (attP.bind (stepCont W))) = _
        rw [opExpectedCalls_bind g A hAttNE (stepCont W) (hstepCont W)]
        let prevC := opExpectedCalls g A (repeatCompleteProg p (proverView g) S A T W)
        have hsplit : (evalOracleReply g A attP).E (fun r => opExpectedCalls g A (stepCont W r.1)) =
            (evalOracleReply g A attP).E (fun r => prevC * hit (!isComp r.1)) := by
          apply hAttLaw.congr
          intro r _
          cases hr : r.1 with
          | none => simp [stepCont, isComp, hit, vMul, Rat.mul_one, prevC]
          | some att =>
              by_cases hc : att.isComplete p
              · simp [stepCont, isComp, hc, hit, opExpectedCalls, evalOracleReply, Experiment.pure, vMul, Rat.mul_zero]
              · simp [stepCont, isComp, hc, hit, vMul, Rat.mul_one, prevC]
        rw [hsplit, hAttLaw.mul, hNotComp, ihCalls, geoSum]
        grind only

/-- **True Operational `g.reply` Expected Call Bounds** for ALL finite fuels `T, W : Nat`:
    - `opExpectedCalls (runExtractorOp T) ≤ K + 1`
    - `opExpectedCalls (runBconsOp T) ≤ K + 1`
    - `opExpectedCalls (runBuniqWaldOp T W) ≤ 2 * (K + 1)` -/
theorem op_runners_calls_le (hs : ChallengeAlphabet p S) (g : InteractiveResamplingGame p)
    (A : Mat) (T W : Nat) :
    opExpectedCalls g A (runExtractorOp p (proverView g) S A T) ≤ ((p.K + 1 : Nat) : Frac) ∧
    opExpectedCalls g A (runBconsOp p (proverView g) S A T) ≤ ((p.K + 1 : Nat) : Frac) ∧
    opExpectedCalls g A (runBuniqWaldOp p (proverView g) S A T W) ≤ ((2 * (p.K + 1) : Nat) : Frac) := by
  have sp : 0 < S.length := Nat.lt_of_lt_of_le (by decide) hs.2.1
  let attP := attemptProg p (proverView g) S A T
  have hAttNE := attemptProg_nonempty p (proverView g) sp A T
  have hAttLaw := evalOracleReply_law g A hAttNE
  have hAttCalls : val (opExpectedCalls g A attP) ≤ val ((p.K + 1 : Nat) : Frac) :=
    valLE.mp (attemptProg_calls_and_law hs g A T).1
  have hPostZero : ∀ {β : Type} (f : Option OpAttempt → β),
      val (opExpectedCalls g A (attP.bind fun opt => .ret (f opt))) = val (opExpectedCalls g A attP) := by
    intro β f
    rw [opExpectedCalls_bind g A hAttNE _ (fun _ => .ret _)]
    have hz : (evalOracleReply g A attP).E (fun r => opExpectedCalls g A (.ret (f r.1))) = 0 :=
      ((hAttLaw.congr (k := fun _ => (0 : Frac)) fun _ _ => by
        simp [opExpectedCalls, evalOracleReply, Experiment.pure]).trans (hAttLaw.const 0)).trans vZero
    rw [hz, Rat.add_zero]
  refine ⟨?_, ?_, ?_⟩
  · apply valLE.mpr
    have heq := hPostZero (fun opt => match opt with | some att => extractFromOp p (proverView g) A att | none => none)
    have hprog : runExtractorOp p (proverView g) S A T =
        attP.bind (fun opt => .ret (match opt with | some att => extractFromOp p (proverView g) A att | none => none)) := by
      unfold runExtractorOp attP; congr 1; funext opt; cases opt <;> rfl
    rw [hprog, heq]; exact hAttCalls
  · apply valLE.mpr
    have heq := hPostZero (fun opt => match opt with | some att => consVectorFromOp p A att | none => none)
    have hprog : runBconsOp p (proverView g) S A T =
        attP.bind (fun opt => .ret (match opt with | some att => consVectorFromOp p A att | none => none)) := by
      unfold runBconsOp attP; congr 1; funext opt; cases opt <;> rfl
    rw [hprog, heq]; exact hAttCalls
  · apply valLE.mpr
    let isComp : Option OpAttempt → Bool := fun opt => match opt with | some a => a.isComplete p | none => false
    let piT : Rat := val (opProb g A attP isComp)
    have hpi0 : 0 ≤ piT := valNN _
    have hpi1 : piT ≤ 1 := by
      have hle := hAttLaw.upper (f := fun res => hit (isComp res.1)) (c := 1) fun res _ => by
        cases isComp res.1 <;> simp [hit]; decide
      rwa [vOne] at hle
    let cont : Option OpAttempt → ReplyProg (Option Vec) := fun opt =>
      match opt with
      | some att1 =>
          if att1.isComplete p then
            (repeatCompleteProg p (proverView g) S A T W).bind fun optAtt2 =>
              match optAtt2 with
              | some att2 => ReplyProg.ret (uniqVectorFromOp p att1 att2)
              | none => ReplyProg.ret none
          else ReplyProg.ret none
      | none => ReplyProg.ret none
    have hContNE : ∀ opt : Option OpAttempt, (cont opt).Nonempty := by
      intro opt; cases opt with
      | none => exact .ret none
      | some att1 =>
          by_cases hc : att1.isComplete p
          · simp only [cont, hc, ↓reduceIte]
            exact (repeatCompleteProg_nonempty p (proverView g) sp A T W).bind fun o2 => by
              cases o2 <;> exact .ret _
          · simp only [cont, hc, Bool.false_eq_true, ↓reduceIte]; exact .ret none
    rw [runBuniqWaldOp, opExpectedCalls_bind g A hAttNE cont hContNE]
    let repC := opExpectedCalls g A (repeatCompleteProg p (proverView g) S A T W)
    have hrepEq : val repC = val (opExpectedCalls g A attP) * geoSum (1 - piT) W :=
      (repeatCompleteProg_halting_law_and_calls hs g A T W).2
    have hSecEq : (evalOracleReply g A attP).E (fun r => opExpectedCalls g A (cont r.1)) =
        val repC * piT := by
      have hc : (evalOracleReply g A attP).E (fun r => opExpectedCalls g A (cont r.1)) =
          (evalOracleReply g A attP).E (fun r => repC * hit (isComp r.1)) := by
        apply hAttLaw.congr; intro r _
        cases hr : r.1 with
        | none => simp [cont, isComp, hit, opExpectedCalls, evalOracleReply, Experiment.pure, vMul, Rat.mul_zero]
        | some att1 =>
            by_cases hc1 : att1.isComplete p
            · simp only [cont, isComp, hc1, ↓reduceIte, hit, vMul, vOne, Rat.mul_one]
              have hrepNE := repeatCompleteProg_nonempty p (proverView g) sp A T W
              let post2 : Option OpAttempt → ReplyProg (Option Vec) := fun optAtt2 =>
                match optAtt2 with
                | some att2 => ReplyProg.ret (uniqVectorFromOp p att1 att2)
                | none => ReplyProg.ret none
              rw [opExpectedCalls_bind g A hrepNE post2 (fun o2 => by cases o2 <;> exact .ret _)]
              have hz : (evalOracleReply g A (repeatCompleteProg p (proverView g) S A T W)).E
                  (fun r' => opExpectedCalls g A (post2 r'.1)) = 0 :=
                (((evalOracleReply_law g A hrepNE).congr (k := fun _ => (0 : Frac)) fun r' _ => by
                  cases r'.1 <;> simp [post2, opExpectedCalls, evalOracleReply, Experiment.pure]).trans
                    ((evalOracleReply_law g A hrepNE).const 0)).trans vZero
              rw [hz, Rat.add_zero]
            · simp [cont, isComp, hc1, hit, opExpectedCalls, evalOracleReply, Experiment.pure, vMul, Rat.mul_zero]
      rw [hc, hAttLaw.mul]
      rfl
    rw [hSecEq, hrepEq]
    have htel := geoSum_telescope piT W
    have hpow := (pow_le_one_of_unit (show 0 ≤ 1 - piT by grind only) (show 1 - piT ≤ 1 by grind only) W).1
    have hprodLe1 : piT * geoSum (1 - piT) W ≤ 1 := by rw [htel]; grind only
    have hSecLe : val (opExpectedCalls g A attP) * geoSum (1 - piT) W * piT ≤
        val (opExpectedCalls g A attP) := by
      have hre : val (opExpectedCalls g A attP) * geoSum (1 - piT) W * piT =
          val (opExpectedCalls g A attP) * (piT * geoSum (1 - piT) W) := by grind only
      rw [hre]
      have hm := Rat.mul_le_mul_of_nonneg_left hprodLe1 (valNN (opExpectedCalls g A attP))
      rwa [Rat.mul_one] at hm
    rw [vNat, Nat.two_mul, Rat.natCast_add, ← vNat]
    exact plus hAttCalls (Rat.le_trans hSecLe hAttCalls)

theorem extractorOp_sound (g : InteractiveResamplingGame p) (S : List Int) (A : Mat) (T : Nat)
    {W : Mat} {n : Nat}
    (hw : (some W, n) ∈ (evalOracleReply g A (runExtractorOp p (proverView g) S A T)).support) :
    Witness g A W := by
  obtain ⟨optAtt, _, _, hAtt, hFin, _⟩ := evalOracleReply_bind_support g A _ _ hw
  cases optAtt with
  | none => simp [evalOracleReply, Experiment.pure] at hFin
  | some att =>
      simp only [evalOracleReply, Experiment.pure, List.mem_singleton, Prod.mk.injEq] at hFin
      obtain ⟨hEq, _⟩ := hFin
      obtain ⟨_, hok, hZ, hF⟩ := attemptProg_support g S A T hAtt
      obtain ⟨_, hExtEq, _, _⟩ := opAttempt_post_eq g A hok hZ hF
      rw [hExtEq] at hEq
      exact (extract_spec hEq.symm).2.2

/-- Per-key finite-fuel bound for the operational runners. -/
private theorem perKeyOperationalLinear {num den : Nat} (clear : Clearing p num den)
    (s : Strict p) (hs : ChallengeAlphabet p S) (ht : 1 ≤ p.tau)
    (g : InteractiveResamplingGame p) (A : Mat) (T W : Nat) :
    let F := S.length ^ p.tau
    let err := Frac.ofDiv (p.K + 1) F + epsGramExact S.length p.tau + Frac.ofDiv (p.K * num) den
    acceptance S g A ≤
      opProb g A (runExtractorOp p (proverView g) S A T) Option.isSome + err +
      Frac.ofDiv p.K 1 * (Frac.ofDiv (F - 1) F) ^ T +
      opProb g A (runBconsOp p (proverView g) S A T) (won p A (betaConsUncond p)) +
      opProb g A (runBuniqWaldOp p (proverView g) S A T W) (won p A (betaUniq p)) +
      Frac.ofDiv 1 (W + 1) := by
  dsimp only
  have sp : 0 < S.length := Nat.lt_of_lt_of_le (by decide) hs.2.1
  let F := S.length ^ p.tau
  have hF : 0 < F := Nat.pow_pos sp
  let attP := attemptProg p (proverView g) S A T
  have hAttNE := attemptProg_nonempty p (proverView g) sp A T
  have hAttLaw := evalOracleReply_law g A hAttNE
  have hAttSpec := attemptProg_calls_and_law hs g A T
  -- Define operational joint mode directly over the support of `evalOracleReply g A attP`!
  let opComp : Option OpAttempt × Nat → Bool := fun r =>
    match r.1 with | some att => att.isComplete p | none => false
  let opJointCode : Option OpAttempt × Nat → JointCode := fun r =>
    match r.1 with | some att => jointCode g A att.coins | none => []
  let opOuts : List JointCode :=
    (((evalOracleReply g A attP).support.filter opComp).map opJointCode).eraseDups
  let opCell (xs : JointCode) (r : Option OpAttempt × Nat) : Bool :=
    opComp r && decide (opJointCode r = xs)
  let opMass (xs : JointCode) : Frac := (evalOracleReply g A attP).prob (opCell xs)
  let opMs : List Frac := opOuts.map opMass
  let opMode : JointCode := (jointBest opMass opOuts).1
  let opOff (r : Option OpAttempt × Nat) : Bool :=
    opComp r && decide (opJointCode r ≠ opMode)
  let piT : Frac := (evalOracleReply g A attP).prob opComp
  -- Relate `opProb (runExtractorOp)` and `opProb (runBconsOp)` to `evalOracleReply g A attP`
  have hExtEq : val (opProb g A (runExtractorOp p (proverView g) S A T) Option.isSome) =
      (evalOracleReply g A attP).E (fun r => hit (match r.1 with
        | some att => (extract g A att.coins).isSome | none => false)) := by
    change (evalOracleReply g A (runExtractorOp p (proverView g) S A T)).E (fun res => hit res.1.isSome) = _
    rw [runExtractorOp, evalOracleReply_bind_val g A hAttNE _ (fun o => by cases o <;> exact .ret _)
      (fun o : Option Mat => hit o.isSome)]
    apply hAttLaw.congr; intro ⟨opt, m⟩ hr
    cases opt with
    | none => simp [evalOracleReply, Experiment.pure, hit]
    | some att =>
        obtain ⟨_, hok, hZ, hF'⟩ := attemptProg_support g S A T hr
        obtain ⟨_, he, _, _⟩ := opAttempt_post_eq g A hok hZ hF'
        simp [evalOracleReply, Experiment.pure, he]
  have hConsEq : val (opProb g A (runBconsOp p (proverView g) S A T) (won p A (betaConsUncond p))) =
      (evalOracleReply g A attP).E (fun r => hit (match r.1 with
        | some att => won p A (betaConsUncond p) (consVector g A att.coins) | none => false)) := by
    change (evalOracleReply g A (runBconsOp p (proverView g) S A T)).E (fun res => hit (won p A (betaConsUncond p) res.1)) = _
    rw [runBconsOp, evalOracleReply_bind_val g A hAttNE _ (fun o => by cases o <;> exact .ret _)
      (fun o : Option Vec => hit (won p A (betaConsUncond p) o))]
    apply hAttLaw.congr; intro ⟨opt, m⟩ hr
    cases opt with
    | none => simp [evalOracleReply, Experiment.pure, won, hit]
    | some att =>
        obtain ⟨_, hok, hZ, hF'⟩ := attemptProg_support g S A T hr
        obtain ⟨_, _, hc, _⟩ := opAttempt_post_eq g A hok hZ hF'
        simp [evalOracleReply, Experiment.pure, hc]
  -- Operational Wald uniqueness inequality: `val (opProb opOff) ≤ val (advWaldOp) + 1 / (W + 1)`
  have hWaldOpBound : (evalOracleReply g A attP).E (fun r => hit (opOff r)) ≤
      val (opProb g A (runBuniqWaldOp p (proverView g) S A T W) (won p A (betaUniq p))) +
      val (Frac.ofDiv 1 (W + 1)) := by
    -- Express `advWaldOp` in terms of `geoSum (1 - piT) W` and two independent `attP` runs
    let winPair (r1 r2 : Option OpAttempt × Nat) : Bool :=
      match r1.1, r2.1 with
      | some a1, some a2 => won p A (betaUniq p) (uniqVectorFromOp p a1 a2)
      | _, _ => false
    have hAdvEq : val (opProb g A (runBuniqWaldOp p (proverView g) S A T W) (won p A (betaUniq p))) =
        geoSum (1 - val piT) W *
          (twice (evalOracleReply g A attP)).E (fun z => hit (winPair z.1 z.2)) := by
      let cont : Option OpAttempt → ReplyProg (Option Vec) := fun opt =>
        match opt with
        | some att1 =>
            if att1.isComplete p then
              (repeatCompleteProg p (proverView g) S A T W).bind fun optAtt2 =>
                match optAtt2 with
                | some att2 => ReplyProg.ret (uniqVectorFromOp p att1 att2)
                | none => ReplyProg.ret none
            else ReplyProg.ret none
        | none => ReplyProg.ret none
      have hContNE : ∀ opt : Option OpAttempt, (cont opt).Nonempty := by
        intro opt; cases opt with
        | none => exact .ret none
        | some att1 =>
            by_cases hc : att1.isComplete p
            · simp only [cont, hc, ↓reduceIte]
              exact (repeatCompleteProg_nonempty p (proverView g) sp A T W).bind fun o2 => by
                cases o2 <;> exact .ret _
            · simp only [cont, hc, Bool.false_eq_true, ↓reduceIte]; exact .ret none
      change (evalOracleReply g A (attP.bind cont)).E
        (fun res => hit (won p A (betaUniq p) res.1)) = _
      rw [evalOracleReply_bind_val g A hAttNE cont hContNE
        (fun o : Option Vec => hit (won p A (betaUniq p) o))]
      have hrepLaw := (repeatCompleteProg_halting_law_and_calls hs g A T W).1
      have hpiSame : val (opProb g A attP (fun opt => match opt with | some a => a.isComplete p | none => false)) =
          val piT := rfl
      have hinner : ∀ r1 ∈ (evalOracleReply g A attP).support,
          val ((evalOracleReply g A (cont r1.1)).eval (fun res => hit (won p A (betaUniq p) res.1))) =
          geoSum (1 - val piT) W *
            (evalOracleReply g A attP).E (fun r2 => hit (winPair r1 r2)) := by
        intro r1 _
        cases h1 : r1.1 with
        | none =>
            have hz : (evalOracleReply g A attP).E (fun r2 => hit (winPair r1 r2)) = 0 :=
              ((hAttLaw.congr (k := fun _ => (0 : Frac)) fun r2 _ => by
                simp [winPair, h1, hit]).trans (hAttLaw.const 0)).trans vZero
            rw [hz, Rat.mul_zero]
            simp [cont, evalOracleReply, Experiment.pure, won, hit]
        | some att1 =>
            by_cases hc1 : att1.isComplete p
            · simp only [cont, hc1, ↓reduceIte]
              let post2 : Option OpAttempt → ReplyProg (Option Vec) := fun optAtt2 =>
                match optAtt2 with
                | some att2 => ReplyProg.ret (uniqVectorFromOp p att1 att2)
                | none => ReplyProg.ret none
              change (evalOracleReply g A ((repeatCompleteProg p (proverView g) S A T W).bind post2)).E
                (fun res => hit (won p A (betaUniq p) res.1)) = _
              rw [evalOracleReply_bind_val g A (repeatCompleteProg_nonempty p (proverView g) sp A T W) post2
                (fun o2 => by cases o2 <;> exact .ret _) (fun o : Option Vec => hit (won p A (betaUniq p) o))]
              have hc : (evalOracleReply g A (repeatCompleteProg p (proverView g) S A T W)).E
                  (fun r => (evalOracleReply g A (post2 r.1)).eval (fun r' => hit (won p A (betaUniq p) r'.1))) =
                  (evalOracleReply g A (repeatCompleteProg p (proverView g) S A T W)).E
                    (fun r => match r.1 with
                      | some a2 => hit (won p A (betaUniq p) (uniqVectorFromOp p att1 a2))
                      | none => 0) :=
                (evalOracleReply_law g A (repeatCompleteProg_nonempty p (proverView g) sp A T W)).congr fun r _ => by
                  cases r.1 <;> simp [post2, evalOracleReply, Experiment.pure, won, hit]
              rw [hc, hrepLaw, hpiSame]
              congr 1
              apply hAttLaw.congr; intro r2 _
              cases h2 : r2.1 with
              | none => simp [winPair, h1, h2, hit]
              | some att2 =>
                  by_cases hc2 : att2.isComplete p
                  · simp [winPair, h1, h2, hc2]
                  · simp [winPair, h1, h2, hc2, uniqVectorFromOp, won, hit]
            · have hz : (evalOracleReply g A attP).E (fun r2 => hit (winPair r1 r2)) = 0 :=
                ((hAttLaw.congr (k := fun _ => (0 : Frac)) fun r2 _ => by
                  cases h2 : r2.1 <;> simp [winPair, h1, h2, uniqVectorFromOp, hc1, won, hit]).trans
                    (hAttLaw.const 0)).trans vZero
              rw [hz, Rat.mul_zero]
              simp [cont, hc1, evalOracleReply, Experiment.pure, won, hit]
      -- Pull `geoSum` out of the outer expectation over `r1`
      have hOuter : (evalOracleReply g A attP).E (fun r1 => (evalOracleReply g A (cont r1.1)).eval (fun res => hit (won p A (betaUniq p) res.1))) =
          geoSum (1 - val piT) W * (evalOracleReply g A attP).E (fun r1 => (evalOracleReply g A attP).eval (fun r2 => hit (winPair r1 r2))) := by
        have hpi1 : val piT ≤ 1 := by
          have hle := hAttLaw.upper (f := fun r => hit (opComp r)) (c := 1) fun r _ => by
            cases opComp r <;> simp [hit]; decide
          rwa [vOne] at hle
        have h1mp : val (Frac.sub 1 piT) = 1 - val piT := by
          have hs := vSub (x := (1 : Frac)) (y := piT) (by rwa [vOne])
          rw [vOne] at hs; grind only
        let gFrac : Frac := geoSumFrac (Frac.sub 1 piT) W
        have hgEq : val gFrac = geoSum (1 - val piT) W := by
          rw [geoSumFrac_val, h1mp]
        rw [← hgEq, ← hAttLaw.mul]
        apply hAttLaw.congr; intro r1 hr1
        rw [vMul, hgEq]
        exact hinner r1 hr1
      exact hOuter
    -- Bound `(twice attP).E winPair` from below by `piT^2 - ∑ opMass^2`
    have hPiSum : val (opMs.foldr (· + ·) 0) = val piT := by
      have eq := totalE hAttLaw opOuts (fun i r => hit (opCell i r))
      simp only [opMs, List.foldr_map]
      refine Eq.trans eq.symm (hAttLaw.congr ?_)
      intro r hr
      by_cases ok : opComp r
      · have hmem : opJointCode r ∈ opOuts :=
          List.mem_eraseDups.mpr (List.mem_map.mpr ⟨r, List.mem_filter.mpr ⟨hr, ok⟩, rfl⟩)
        rw [sumSingleJoint opOuts (nodupJoint _) _ hmem _ (fun y _ ne => by simp [opCell, ne, hit])]
        simp [opCell, ok]
      · rw [sumZero _ _ (fun y _ => by simp [opCell, ok, hit])]
        simp [hit, ok]
    have hOffLeSub : (evalOracleReply g A attP).E (fun r => hit (opOff r)) ≤
        val (Frac.sub (opMs.foldr (· + ·) 0) (peak opMs)) := by
      have hmaxLe : peak opMs ≤ opMs.foldr (· + ·) 0 := (modal_reference_two_attempt_disagreement_frac opMs).1
      have hsplit : val piT = val (opMass opMode) + (evalOracleReply g A attP).E (fun r => hit (opOff r)) := by
        refine Eq.trans (hAttLaw.congr (k := fun r => hit (opCell opMode r) + hit (opOff r)) ?_) (hAttLaw.add _ _)
        intro r _
        by_cases e : opJointCode r = opMode <;> simp [opOff, opCell, e, hit, Rat.zero_add, Rat.add_zero]
      have hmx : val (peak opMs) ≤ val (opMass opMode) := by
        rcases jointWinnerSpec opMass opOuts with ⟨_, _, z⟩ | ⟨_, eq⟩
        · change val (peak (opOuts.map opMass)) ≤ _; rw [z, vZero]; exact valNN _
        · exact leEq (congrArg val eq)
      apply (Rat.add_le_add_left (c := val (peak opMs))).mp
      rw [vSub (valLE.mp hmaxLe), hPiSum, hsplit]
      exact Rat.add_le_add_right.mpr hmx
    have hDisLeWin : val (Frac.sub (opMs.foldr (· + ·) 0 * opMs.foldr (· + ·) 0)
        (opMs.foldr (fun x z => x * x + z) 0)) ≤
        (twice (evalOracleReply g A attP)).E (fun z => hit (winPair z.1 z.2)) := by
      let h2 := twiceLaw hAttLaw
      let both (z : (Option OpAttempt × Nat) × (Option OpAttempt × Nat)) := hit (opComp z.1 && opComp z.2)
      let same (x : JointCode) (z : (Option OpAttempt × Nat) × (Option OpAttempt × Nat)) :=
        hit (opCell x z.1 && opCell x z.2)
      let diag (z : (Option OpAttempt × Nat) × (Option OpAttempt × Nat)) := total opOuts (fun x => same x z)
      have hbd : (twice (evalOracleReply g A attP)).E both ≤
          (twice (evalOracleReply g A attP)).E diag +
          (twice (evalOracleReply g A attP)).E (fun z => hit (winPair z.1 z.2)) := by
        rw [← h2.add]
        apply h2.mono; intro z hz
        obtain ⟨r1, hr1, hz⟩ := List.mem_flatMap.mp hz
        obtain ⟨r2, hr2, hz⟩ := List.mem_flatMap.mp hz
        have e : z = (r1, r2) := List.mem_singleton.mp hz; subst z
        by_cases ok : opComp r1 && opComp r2
        · obtain ⟨oc1, oc2⟩ := Bool.and_eq_true_iff.mp ok
          by_cases eq : opJointCode r1 = opJointCode r2
          · apply Rat.le_trans _ (leL _ _)
            have hmem : opJointCode r1 ∈ opOuts :=
              List.mem_eraseDups.mpr (List.mem_map.mpr ⟨r1, List.mem_filter.mpr ⟨hr1, oc1⟩, rfl⟩)
            have hitEq : both (r1, r2) = same (opJointCode r1) (r1, r2) := by
              simp [both, same, opCell, eq, oc1, oc2]
            rw [hitEq]
            exact totalMember opOuts (fun x => same x (r1, r2)) _ hmem
          · rcases r1 with ⟨o1, m1⟩
            rcases r2 with ⟨o2, m2⟩
            cases o1 with
            | none => simp [opComp] at oc1
            | some a1 =>
                cases o2 with
                | none => simp [opComp] at oc2
                | some a2 =>
                    obtain ⟨hc1, hok1, hZ1, hF1⟩ := attemptProg_support g S A T hr1
                    obtain ⟨hc2, hok2, hZ2, hF2⟩ := attemptProg_support g S A T hr2
                    obtain ⟨hcomp1, _, _, _⟩ := opAttempt_post_eq g A hok1 hZ1 hF1
                    obtain ⟨hcomp2, _, _, _⟩ := opAttempt_post_eq g A hok2 hZ2 hF2
                    have hne : jointCode g A a1.coins ≠ jointCode g A a2.coins := by
                      simpa [opJointCode] using eq
                    obtain ⟨a, ha, hnea⟩ := jointCode_ne_iff.mp hne
                    have hw : won p A (betaUniq p) (uniqVector g A a1.coins a2.coins) = true :=
                      uniqWins s hs hc1 hc2 (hcomp1 ▸ (by simpa [opComp] using oc1))
                        (hcomp2 ▸ (by simpa [opComp] using oc2)) ha hnea
                    have hwOp : winPair (some a1, m1) (some a2, m2) = true := by
                      simp only [winPair, opAttempt_uniq_eq g A hr1 hr2, hw]
                    have eqv : both ((some a1, m1), (some a2, m2)) = hit (winPair (some a1, m1) (some a2, m2)) := by
                      simp [both, oc1, oc2, hwOp]
                    rw [eqv]; exact leR _ _
        · change val (hit (opComp r1 && opComp r2)) ≤ _
          rw [show hit (opComp r1 && opComp r2) = 0 by simp [hit, ok], vZero]
          exact valNN _
      have eqDiag : (twice (evalOracleReply g A attP)).E diag =
          val (opMs.foldr (fun x z => x * x + z) 0) := by
        rw [show (twice (evalOracleReply g A attP)).E diag = _ from totalE h2 opOuts same]
        simp only [opMs, List.foldr_map]
        change val (total opOuts _) = val (total opOuts (fun x => opMass x * opMass x))
        rw [vTotal, vTotal]
        exact congrArg List.sum (List.map_congr_left fun x _ => independent hAttLaw (opCell x))
      apply valLE.mp
      apply vSubLe
      rw [vMul, hPiSum, ← vMul, ← independent hAttLaw, ← eqDiag]
      exact hbd
    -- Combine Wald algebra + `geoSum` telescoping + `piT * (1 - piT)^W ≤ 1 / (W + 1)`
    have hpi0 : 0 ≤ val piT := valNN _
    have hpi1 : val piT ≤ 1 := by
      have hle := hAttLaw.upper (f := fun r => hit (opComp r)) (c := 1) fun r _ => by
        cases opComp r <;> simp [hit]; decide
      rwa [vOne] at hle
    have hWaldAlg := valLE.mp (wald_linear_disagreement_frac opMs).2.2
    rw [vMul, hPiSum] at hWaldAlg
    have hProdLe : val piT * val (Frac.sub (opMs.foldr (· + ·) 0) (peak opMs)) ≤
        (twice (evalOracleReply g A attP)).E (fun z => hit (winPair z.1 z.2)) :=
      Rat.le_trans hWaldAlg hDisLeWin
    have hOffLePi : val (Frac.sub (opMs.foldr (· + ·) 0) (peak opMs)) ≤ val piT := by
      have hsub := vSub (valLE.mp (wald_linear_disagreement_frac opMs).1)
      rw [hPiSum] at hsub
      have hnn := valNN (peak opMs)
      grind only
    have hgNN : 0 ≤ geoSum (1 - val piT) W := geoSum_nonneg (by grind only) W
    have hScaled := Rat.mul_le_mul_of_nonneg_left hProdLe hgNN
    rw [← hAdvEq] at hScaled
    have hTel := geoSum_telescope (val piT) W
    have hLhsEq : geoSum (1 - val piT) W * (val piT * val (Frac.sub (opMs.foldr (· + ·) 0) (peak opMs))) =
        (1 - (1 - val piT) ^ W) * val (Frac.sub (opMs.foldr (· + ·) 0) (peak opMs)) := by
      rw [← Rat.mul_assoc, Rat.mul_comm (geoSum _ W) (val piT), hTel]
    rw [hLhsEq] at hScaled
    have hPowNN : 0 ≤ (1 - val piT) ^ W := Rat.pow_nonneg (by grind only)
    have hRem : (1 - val piT) ^ W * val (Frac.sub (opMs.foldr (· + ·) 0) (peak opMs)) ≤
        val (Frac.ofDiv 1 (W + 1)) := by
      have h1 : (1 - val piT) ^ W * val (Frac.sub (opMs.foldr (· + ·) 0) (peak opMs)) ≤
          val piT * (1 - val piT) ^ W := by
        rw [Rat.mul_comm (val piT)]
        exact Rat.mul_le_mul_of_nonneg_left hOffLePi hPowNN
      have h2 := unit_mul_pow_le_inv hpi0 hpi1 W
      have hWpos : (0 : Rat) < ((W + 1 : Nat) : Rat) := Rat.natCast_pos.mpr (Nat.succ_pos W)
      have h3 : val piT * (1 - val piT) ^ W ≤ 1 / ((W + 1 : Nat) : Rat) := by
        rw [Rat.div_def, Rat.one_mul]
        have hm := Rat.mul_le_mul_of_nonneg_left h2 (Rat.le_of_lt (Rat.inv_pos.mpr hWpos))
        rw [← Rat.mul_assoc, Rat.inv_mul_cancel _ (Rat.ne_of_gt hWpos), Rat.one_mul, Rat.mul_one] at hm
        exact hm
      rw [vDiv 1 (W + 1) (Nat.succ_pos W), Rat.natCast_ofNat]
      exact Rat.le_trans h1 h3
    refine Rat.le_trans hOffLeSub ?_
    have hSplit1 : val (Frac.sub (opMs.foldr (· + ·) 0) (peak opMs)) =
        (1 - (1 - val piT) ^ W) * val (Frac.sub (opMs.foldr (· + ·) 0) (peak opMs)) +
        (1 - val piT) ^ W * val (Frac.sub (opMs.foldr (· + ·) 0) (peak opMs)) := by grind only
    rw [hSplit1]
    exact plus hScaled hRem
  -- Now split on whether any complete attempt appears in `evalOracleReply g A attP`'s support!
  have hK1 : val (Frac.ofDiv p.K F) + val (Frac.ofDiv 1 F) = val (Frac.ofDiv (p.K + 1) F) := by
    rw [vDiv _ _ hF, vDiv _ _ hF, vDiv _ _ hF, Rat.div_def, Rat.div_def, Rat.div_def,
        ← Rat.add_mul, Rat.natCast_add, Rat.natCast_ofNat]
  apply valLE.mpr
  rw [hAttSpec.2.2.2]
  rcases jointWinnerSpec opMass opOuts with ⟨emp, _, _⟩ | ⟨mem, _⟩
  · -- No complete operational attempt: every accepting outcome either timed out or repeated a row!
    have hDom : (evalOracleReply g A attP).E
        (fun res => match res.1 with | some att => hit (accepts g A att.coins) | none => 1) ≤
        (evalOracleReply g A attP).E (fun res => hit res.1.isNone) +
        (evalOracleReply g A attP).E (fun res => hit (match res.1 with
          | some att => repeated g A att.coins | none => false)) := by
      rw [← hAttLaw.add]
      apply hAttLaw.mono; intro ⟨opt, m⟩ hres
      cases opt with
      | none =>
          simp only [Option.isNone_none, hit, ↓reduceIte, Bool.false_eq_true, vAdd, vOne, vZero, Rat.add_zero]
          exact Rat.le_refl
      | some att =>
          simp only [Option.isNone_some, hit, Bool.false_eq_true, ↓reduceIte, vAdd, vZero, Rat.zero_add]
          by_cases ac : accepts g A att.coins
          · by_cases rep : anyRangeBool p.K (repeats p att.coins)
            · simp [repeated, ac, rep]
            · obtain ⟨_, hok, _, _⟩ := attemptProg_support g S A T hres
              have hoc : opComp (some att, m) = true := by
                simp [opComp, OpAttempt.isComplete, hok, ac, rep]
              have hm : opJointCode (some att, m) ∈ opOuts :=
                List.mem_eraseDups.mpr (List.mem_map.mpr ⟨(some att, m), List.mem_filter.mpr ⟨hres, hoc⟩, rfl⟩)
              rw [emp] at hm; contradiction
          · simp [ac]; exact valNN _
    have hTmo := valLE.mp hAttSpec.2.1
    have hRep := Rat.le_trans (valLE.mp (hAttSpec.2.2.1 (repeated g A))) (valLE.mp (repeatBound hs g A))
    refine Rat.le_trans hDom (Rat.le_trans (plus hTmo hRep) ?_)
    simp only [vAdd]
    have hnn1 := valNN (opProb g A (runExtractorOp p (proverView g) S A T) Option.isSome)
    have hnn2 := valNN (epsGramExact S.length p.tau)
    have hnn3 := valNN (Frac.ofDiv (p.K * num) den)
    have hnn4 := valNN (Frac.ofDiv 1 F)
    have hnn5 := valNN (opProb g A (runBconsOp p (proverView g) S A T) (won p A (betaConsUncond p)))
    have hnn6 := valNN (opProb g A (runBuniqWaldOp p (proverView g) S A T W) (won p A (betaUniq p)))
    have hnn7 := valNN (Frac.ofDiv 1 (W + 1))
    rw [← hK1]
    grind only
  · -- Operational modal complete attempt supplies one fixed `Reference` vector across all `K` columns!
    obtain ⟨⟨o0, m0⟩, hr0, eq0⟩ := List.mem_map.mp (List.mem_eraseDups.mp mem)
    obtain ⟨hr0, oc0⟩ := List.mem_filter.mp hr0
    cases o0 with
    | none => simp [opComp] at oc0
    | some att0 =>
        obtain ⟨hc0, hok0, hZ0, hF0⟩ := attemptProg_support g S A T hr0
        obtain ⟨hcomp0, _, _, _⟩ := opAttempt_post_eq g A hok0 hZ0 hF0
        have hoc0 : complete g A att0.coins = true := hcomp0 ▸ (by simpa [opComp] using oc0)
        change jointCode g A att0.coins = opMode at eq0
        let x := candidates p (transcript g A att0.coins)
        have href : ∀ a, a < p.K → Reference p A (g.commit A a) (x a) :=
          (candidate_spec s (realized hs hc0 hoc0)).1
        have hfrac := clearingUnion clear x href
        have hstep : (evalOracleReply g A attP).E
            (fun res => match res.1 with | some att => hit (accepts g A att.coins) | none => 1) ≤
            (evalOracleReply g A attP).E (fun res =>
              hit res.1.isNone +
              (hit (match res.1 with | some att => (extract g A att.coins).isSome | none => false) +
               hit (match res.1 with | some att => repeated g A att.coins | none => false) +
               hit (match res.1 with | some att => anyFrac p x att.coins.J | none => false) +
               hit (match res.1 with | some att => gramTest g x (g.header A att.coins.J).2 att.coins.M | none => false) +
               hit (match res.1 with | some att => portTest g x att.coins.M | none => false) +
               hit (match res.1 with | some att => won p A (betaConsUncond p) (consVector g A att.coins) | none => false) +
               hit (opOff res))) := by
          apply hAttLaw.mono; intro ⟨opt, m⟩ hres
          cases opt with
          | none =>
              change val (1 : Frac) ≤ val (1 + (hit false + hit false + hit false + hit false + hit false + hit false + hit (opOff (none, m))))
              rw [vAdd, vOne]
              have hnn := valNN (hit false + hit false + hit false + hit false + hit false + hit false + hit (opOff (none, m)))
              grind only
          | some att =>
              change val (hit (accepts g A att.coins)) ≤
                val (0 + (hit (extract g A att.coins).isSome +
                  hit (repeated g A att.coins) +
                  hit (anyFrac p x att.coins.J) +
                  hit (gramTest g x (g.header A att.coins.J).2 att.coins.M) +
                  hit (portTest g x att.coins.M) +
                  hit (won p A (betaConsUncond p) (consVector g A att.coins)) +
                  hit (opOff (some att, m))))
              rw [vAdd, vZero, Rat.zero_add]
              obtain ⟨hc, hok, _, _⟩ := attemptProg_support g S A T hres
              have hcase : accepts g A att.coins →
                  (extract g A att.coins).isSome ∨ repeated g A att.coins ∨
                  anyFrac p x att.coins.J ∨ gramTest g x (g.header A att.coins.J).2 att.coins.M ∨
                  portTest g x att.coins.M ∨ won p A (betaConsUncond p) (consVector g A att.coins) ∨
                  ∃ _ : Nat, 0 < 1 ∧ opOff (some att, m) := by
                intro ac
                by_cases rep : anyRangeBool p.K (repeats p att.coins)
                · exact .inr (.inl (Bool.and_eq_true_iff.mpr ⟨ac, rep⟩))
                have oc : complete g A att.coins := by simp [complete, ac, rep]
                by_cases diff : jointCode g A att.coins ≠ opMode
                · exact .inr (.inr (.inr (.inr (.inr (.inr ⟨0, by decide, by
                    simp [opOff, opComp, opJointCode, OpAttempt.isComplete, hok, ac, rep, diff]⟩)))))
                have heqJ : jointCode g A att.coins = jointCode g A att0.coins :=
                  (Classical.not_not.mp diff).trans eq0.symm
                have heqX : x = candidates p (transcript g A att.coins) := by
                  funext a
                  by_cases ha : a < p.K
                  · have hca : codeAt g A a att.coins = codeAt g A a att0.coins :=
                      Classical.byContradiction fun hne => (jointCode_ne_iff.mpr ⟨a, ha, hne⟩) heqJ
                    simp only [x, candidates, columns, ha, ↓reduceIte]
                    exact congrArg decode hca.symm
                  · simp [x, candidates, columns, ha]
                have htC := realized hs hc oc
                obtain ⟨refs, m⟩ := candidate_spec s htC
                rw [heqX]
                rcases theorem2_strict_deterministic_affine_extraction s htC _ refs with
                  ⟨_, cl, w⟩ | (⟨a, ha, col⟩ | ⟨integ, ex⟩) | ⟨a, ha, fr, pass⟩ | gram | port
                · left
                  simp only [extract, oc, (cleared_iff ..).mpr cl, (check_iff ..).mpr w, Bool.and_self,
                    ↓reduceIte, Option.isSome_some]
                · obtain ⟨i, hi, ne⟩ := col.1
                  exact False.elim (ne (by unfold cross; rw [m a ha i hi, Int.sub_self]; exact Int.dvd_zero _))
                · have cl := (clearRows s htC refs m integ).1
                  exact .inr (.inr (.inr (.inr (.inr (.inl (consWins oc cl ex))))))
                · exact .inr (.inr (.inl ((anyRangeBool_eq_true_iff ..).mpr
                    ⟨a, ha, (frac_iff ..).mpr ⟨fr, pass⟩⟩)))
                · exact .inr (.inr (.inr (.inl ((gram_iff ..).mpr gram))))
                · exact .inr (.inr (.inr (.inr (.inl ((port_iff ..).mpr port)))))
              have z := pointwise 1 (fun _ => opOff (some att, m)) (by simpa using hcase)
              simpa only [sumFrac, vAdd, vZero, Rat.zero_add] using z
        rw [hAttLaw.add, hAttLaw.add, hAttLaw.add, hAttLaw.add, hAttLaw.add, hAttLaw.add, hAttLaw.add] at hstep
        rw [← hExtEq, ← hConsEq] at hstep
        have hTmo : (evalOracleReply g A attP).E (fun res => hit res.1.isNone) ≤
            val (Frac.ofDiv p.K 1 * (Frac.ofDiv (F - 1) F) ^ T) := valLE.mp hAttSpec.2.1
        have hRep : (evalOracleReply g A attP).E (fun res => hit (match res.1 with | some att => repeated g A att.coins | none => false)) ≤
            val (Frac.ofDiv p.K F) :=
          Rat.le_trans (valLE.mp (hAttSpec.2.2.1 (repeated g A))) (valLE.mp (repeatBound hs g A))
        have hFr : (evalOracleReply g A attP).E (fun res => hit (match res.1 with | some att => anyFrac p x att.coins.J | none => false)) ≤
            val (Frac.ofDiv (p.K * num) den) :=
          Rat.le_trans (valLE.mp (hAttSpec.2.2.1 (fun c => anyFrac p x c.J)))
            (Rat.le_trans (leEq ((anchorE hs g A (fun J _ => hit (anyFrac p x J))).trans
              ((projLaw p).congr fun J _ => (chalLaw p hs).const _))) (valLE.mp hfrac))
        have hGr : (evalOracleReply g A attP).E (fun res => hit (match res.1 with | some att => gramTest g x (g.header A att.coins.J).2 att.coins.M | none => false)) ≤
            val (epsGramExact S.length p.tau) :=
          Rat.le_trans (valLE.mp (hAttSpec.2.2.1 (fun c => gramTest g x (g.header A c.J).2 c.M)))
            (Rat.le_trans (leEq (anchorE hs g A (fun J M => hit (gramTest g x (g.header A J).2 M))))
              ((projLaw p).upper fun J _ => gramBound hs ht g x (g.header A J).2))
        have hPo : (evalOracleReply g A attP).E (fun res => hit (match res.1 with | some att => portTest g x att.coins.M | none => false)) ≤
            val (Frac.ofDiv 1 F) :=
          Rat.le_trans (valLE.mp (hAttSpec.2.2.1 (fun c => portTest g x c.M)))
            (Rat.le_trans (leEq ((anchorE hs g A (fun _ M => hit (portTest g x M))).trans
              ((projLaw p).const _))) (portBound hs g x))
        simp only [vAdd]
        rw [← hK1]
        grind only

/-- For each key, bound the expected reply queries of the three
finite-fuel runners and certify every returned witness. In the average
acceptance bound the timeout terms are `K * ((F - 1)/F)^T` and `1/(W + 1)`,
with `F = |S|^τ`. Both reduction probabilities remain on the right. -/
theorem theorem3_operational_wald_linear_knowledge_soundness_of_clearing
    (p : GramParams) [ProjectionLaw p] {num den : Nat} (clear : Clearing p num den) (S : List Int) (g : InteractiveResamplingGame p)
    (keys : List Mat) (hk : 0 < keys.length)
    (s : Strict p) (hs : ChallengeAlphabet p S) (ht : 1 ≤ p.tau) (T W : Nat) :
    let F := S.length ^ p.tau
    let eps := keyAvg keys (acceptance S g)
    let epsExtOp := keyAvg keys (fun A => opProb g A (runExtractorOp p (proverView g) S A T) Option.isSome)
    let advConsOp := keyAvg keys (fun A => opProb g A (runBconsOp p (proverView g) S A T) (won p A (betaConsUncond p)))
    let advUniqWaldOp := keyAvg keys (fun A => opProb g A (runBuniqWaldOp p (proverView g) S A T W) (won p A (betaUniq p)))
    let err := Frac.ofDiv (p.K + 1) F + epsGramExact S.length p.tau + Frac.ofDiv (p.K * num) den
    let fuelSlack := Frac.ofDiv p.K 1 * (Frac.ofDiv (F - 1) F) ^ T + Frac.ofDiv 1 (W + 1)
    (∀ A, opExpectedCalls g A (runExtractorOp p (proverView g) S A T) ≤ ((p.K + 1 : Nat) : Frac) ∧
      opExpectedCalls g A (runBconsOp p (proverView g) S A T) ≤ ((p.K + 1 : Nat) : Frac) ∧
      opExpectedCalls g A (runBuniqWaldOp p (proverView g) S A T W) ≤ ((2 * (p.K + 1) : Nat) : Frac)) ∧
    (∀ A Wmat n, (some Wmat, n) ∈ (evalOracleReply g A (runExtractorOp p (proverView g) S A T)).support →
      Witness g A Wmat) ∧
    eps ≤ epsExtOp + err + advConsOp + advUniqWaldOp + fuelSlack := by
  refine ⟨fun A => op_runners_calls_le hs g A T W,
    fun A _ _ hw => extractorOp_sound g S A T hw, ?_⟩
  let F := S.length ^ p.tau
  let err := Frac.ofDiv (p.K + 1) F + epsGramExact S.length p.tau + Frac.ofDiv (p.K * num) den
  have havgAdd (f h : Mat → Frac) :
      val (keyAvg keys (fun A => f A + h A)) = val (keyAvg keys f) + val (keyAvg keys h) := by
    unfold keyAvg
    rw [vMul, vMul, vMul, ← Rat.mul_add]
    congr 1
    generalize keys.length = n
    induction n with
    | zero => simp only [sumFrac, vZero, Rat.add_zero]
    | succ n ih => simp only [sumFrac, vAdd, ih]; ac_rfl
  have havgConst (e : Frac) : val (keyAvg keys (fun _ => e)) = val e := by
    have eq (n : Nat) : val (sumFrac n (fun _ => e)) = (n : Rat) * val e := by
      induction n with
      | zero => exact vZero.trans (Rat.zero_mul _).symm
      | succ n ih =>
          rw [sumFrac, vAdd, ih, Rat.natCast_add, Rat.natCast_ofNat, Rat.add_mul, Rat.one_mul]
    unfold keyAvg
    rw [vMul, eq, ← Rat.mul_assoc, vDiv _ _ hk,
      Rat.div_mul_cancel (Rat.ne_of_gt (Rat.natCast_pos.mpr hk)), Rat.natCast_ofNat, Rat.one_mul]
  have hmono : keyAvg keys (acceptance S g) ≤ keyAvg keys (fun A =>
      opProb g A (runExtractorOp p (proverView g) S A T) Option.isSome + err +
      Frac.ofDiv p.K 1 * (Frac.ofDiv (F - 1) F) ^ T +
      opProb g A (runBconsOp p (proverView g) S A T) (won p A (betaConsUncond p)) +
      opProb g A (runBuniqWaldOp p (proverView g) S A T W) (won p A (betaUniq p)) +
      Frac.ofDiv 1 (W + 1)) :=
    Frac.mul_le_mul (Frac.le_refl _) (sumFrac_le fun i _ =>
      perKeyOperationalLinear clear s hs ht g (keys[i]?.getD (fun _ _ => 0)) T W)
  apply valLE.mpr
  have h1 := valLE.mp hmono
  rw [havgAdd, havgAdd, havgAdd, havgAdd, havgAdd, havgConst, havgConst, havgConst] at h1
  simp only [err, F, vAdd] at h1 ⊢
  grind only

end

/-- Independent-entry Bin1 specialization. -/
theorem theorem3_operational_wald_linear_knowledge_soundness
    (p : GramParams) (S : List Int) (g : InteractiveResamplingGame p)
    (keys : List Mat) (hk : 0 < keys.length)
    (s : Strict p) (hs : ChallengeAlphabet p S) (ht : 1 ≤ p.tau) (T W : Nat) :
    let F := S.length ^ p.tau
    let eps := keyAvg keys (acceptance S g)
    let epsExtOp := keyAvg keys (fun A => opProb g A (runExtractorOp p (proverView g) S A T) Option.isSome)
    let advConsOp := keyAvg keys (fun A => opProb g A (runBconsOp p (proverView g) S A T) (won p A (betaConsUncond p)))
    let advUniqWaldOp := keyAvg keys (fun A => opProb g A (runBuniqWaldOp p (proverView g) S A T W) (won p A (betaUniq p)))
    let err := Frac.ofDiv (p.K + 1) F + epsGramExact S.length p.tau + Frac.ofDiv p.K (2 ^ p.nProj)
    let fuelSlack := Frac.ofDiv p.K 1 * (Frac.ofDiv (F - 1) F) ^ T + Frac.ofDiv 1 (W + 1)
    (∀ A, opExpectedCalls g A (runExtractorOp p (proverView g) S A T) ≤ ((p.K + 1 : Nat) : Frac) ∧
      opExpectedCalls g A (runBconsOp p (proverView g) S A T) ≤ ((p.K + 1 : Nat) : Frac) ∧
      opExpectedCalls g A (runBuniqWaldOp p (proverView g) S A T W) ≤ ((2 * (p.K + 1) : Nat) : Frac)) ∧
    (∀ A Wmat n, (some Wmat, n) ∈ (evalOracleReply g A (runExtractorOp p (proverView g) S A T)).support →
      Witness g A Wmat) ∧
    eps ≤ epsExtOp + err + advConsOp + advUniqWaldOp + fuelSlack := by
  simpa only [Nat.mul_one] using theorem3_operational_wald_linear_knowledge_soundness_of_clearing
    p (denseClearing s) S g keys hk s hs ht T W

/-! ## Finite fuel budgets -/

/-- Each block of `F` trials cuts the remaining timeout bound by at least
half. The proof works with symbolic exponents, including `F = 255^18`. -/
theorem geometric_timeout_le_twoNeg {F T bits : Nat} (hF : 0 < F) (fuel : F * bits ≤ T) :
    (Frac.ofDiv (F - 1) F) ^ T ≤ Frac.twoNeg bits := by
  have step (n : Nat) : (F + n) * (F - 1) ^ n ≤ F * F ^ n := by
    induction n with
    | zero => simp
    | succ n ih =>
      have h : (F + (n + 1)) * (F - 1) ≤ (F + n) * F := by
        rw [Nat.mul_sub, Nat.mul_one, ← Nat.add_assoc, Nat.add_mul, Nat.one_mul]
        omega
      rw [Nat.pow_succ, Nat.pow_succ]
      calc
        _ = ((F + (n + 1)) * (F - 1)) * (F - 1) ^ n := by ac_rfl
        _ ≤ ((F + n) * F) * (F - 1) ^ n := Nat.mul_le_mul_right _ h
        _ = ((F + n) * (F - 1) ^ n) * F := by ac_rfl
        _ ≤ (F * F ^ n) * F := Nat.mul_le_mul_right _ ih
        _ = _ := Nat.mul_assoc _ _ _
  have half : (F - 1) ^ F * 2 ≤ F ^ F := by
    apply Nat.le_of_mul_le_mul_left _ hF
    rw [Nat.mul_comm _ 2, ← Nat.mul_assoc, Nat.mul_two]
    exact step F
  have blocks := Nat.pow_le_pow_left half bits
  rw [Nat.mul_pow, ← Nat.pow_mul, ← Nat.pow_mul] at blocks
  simp only [Frac.ofDiv, hF, ↓reduceDIte, Frac.le_def]
  change (F - 1) ^ T * 2 ^ bits ≤ 1 * F ^ T
  rw [Nat.one_mul, ← Nat.add_sub_of_le fuel, Nat.pow_add, Nat.pow_add,
    Nat.mul_right_comm]
  exact Nat.mul_le_mul blocks (Nat.pow_le_pow_left (Nat.sub_le F 1) _)

private theorem fraction_mono {a b c d : Nat} (h : a ≤ b) (hc : 0 < c) (hd : c ≤ d) :
    Frac.ofDiv a d ≤ Frac.ofDiv b c := by
  simp only [Frac.ofDiv, hc, Nat.lt_of_lt_of_le hc hd, ↓reduceDIte, Frac.le_def]
  exact Nat.mul_le_mul h hd

/-- Uniform budget for the independent Bin1 experiment. The row and
repeat fuels are worst-case caps, separate from the expected call counts. -/
theorem operational_error_lt_2neg133 {K R T W : Nat}
    (hk : K ≤ 1024) (hr : 256 ≤ R)
    (ht : 255 ^ 18 * 146 ≤ T) (hw : 2 ^ 136 ≤ W + 1) :
    let F := 255 ^ 18
    let err := Frac.ofDiv (K + 1) F + epsGramExact 255 18 + Frac.ofDiv K (2 ^ R)
    let slack := Frac.ofDiv K 1 * (Frac.ofDiv (F - 1) F) ^ T + Frac.ofDiv 1 (W + 1)
    err + slack < Frac.twoNeg 133 := by
  have numerical :
      (Frac.ofDiv 1025 (255 ^ 18) + epsGramExact 255 18 + Frac.ofDiv 1024 (2 ^ 256)) +
        (Frac.ofDiv 1024 1 * Frac.twoNeg 146 + Frac.ofDiv 1 (2 ^ 136)) <
        Frac.twoNeg 133 := by decide +kernel
  refine Frac.lt_of_le_of_lt (Frac.add_le_add (Frac.add_le_add
    (Frac.add_le_add ?_ (Frac.le_refl _)) ?_) (Frac.add_le_add
      (Frac.mul_le_mul ?_ (geometric_timeout_le_twoNeg (by decide) ht)) ?_)) numerical
  · exact fraction_mono (Nat.succ_le_succ hk) (by decide) (Nat.le_refl _)
  · exact fraction_mono hk (by decide) (Nat.pow_le_pow_right (by decide) hr)
  · exact fraction_mono hk (by decide) (Nat.le_refl _)
  · exact fraction_mono (Nat.le_refl _) (by decide) hw

theorem operational_wald_133_of_clearing
    (p : GramParams) [ProjectionLaw p] {num den : Nat} (clear : Clearing p num den) (S : List Int) (g : InteractiveResamplingGame p)
    (keys : List Mat) (hk : 0 < keys.length)
    (s : Strict p) (hs : ChallengeAlphabet p S)
    (hS : S.length = 255) (hTau : p.tau = 18) (hK : p.K ≤ 1024)
    (T W : Nat)
    (budget : (Frac.ofDiv (p.K + 1) (255^18) + epsGramExact 255 18 + Frac.ofDiv (p.K*num) den) +
      (Frac.ofDiv p.K 1 * (Frac.ofDiv (255^18 - 1) (255^18)) ^ T + Frac.ofDiv 1 (W + 1)) <
      Frac.twoNeg 133) :
    let ext := runExtractorOp p (proverView g) S
    let cons := runBconsOp p (proverView g) S
    let uniq := runBuniqWaldOp p (proverView g) S
    (∀ A, opExpectedCalls g A (ext A T) + opExpectedCalls g A (cons A T) +
      opExpectedCalls g A (uniq A T W) ≤ (4100 : Frac)) ∧
    (∀ A w n, (some w, n) ∈ (evalOracleReply g A (ext A T)).support → Witness g A w) ∧
    keyAvg keys (acceptance S g) <
      keyAvg keys (fun A => opProb g A (ext A T) Option.isSome) +
      keyAvg keys (fun A => opProb g A (cons A T) (won p A (betaConsUncond p))) +
      keyAvg keys (fun A => opProb g A (uniq A T W) (won p A (betaUniq p))) +
      Frac.twoNeg 133 := by
  obtain ⟨calls, sound, bound⟩ := theorem3_operational_wald_linear_knowledge_soundness_of_clearing
    p clear S g keys hk s hs (by omega) T W
  refine ⟨fun A => ?_, sound, ?_⟩
  · obtain ⟨e, c, u⟩ := calls A
    apply Frac.le_trans (Frac.add_le_add (Frac.add_le_add e c) u)
    simp only [Frac.le_def, Frac.add_num, Frac.add_den, Nat.mul_one]
    change (p.K + 1 + (p.K + 1) + 2 * (p.K + 1)) * 1 ≤ 4100
    omega
  · have combine (a x e c u f b : Frac) (h : a ≤ x + e + c + u + f) (he : e + f < b) :
        a < x + c + u + b := by
      apply Frac.lt_of_le_of_lt h
      have order (r t : Frac) : r < t ↔ ¬ t ≤ r := by
        rw [Frac.lt_def, Frac.le_def]
        omega
      rw [order, valLE] at he ⊢
      simp only [vAdd] at he ⊢
      grind only
    simp only [hS, hTau] at bound
    exact combine _ _ _ _ _ _ _ bound budget

/-- Compose finite-fuel Theorem 3 with the numerical budget. For the
independent-row game this covers 256 or more projection rows. All three
runners together use at most 4100 expected reply queries per key. The
two reduction probabilities and the extraction probability remain explicit.
This does not bound the running time or give a tensor projection law. -/
theorem operational_wald_knowledge_soundness_133
    (p : GramParams) (S : List Int) (g : InteractiveResamplingGame p)
    (keys : List Mat) (hk : 0 < keys.length)
    (s : Strict p) (hs : ChallengeAlphabet p S)
    (hS : S.length = 255) (hTau : p.tau = 18) (hK : p.K ≤ 1024) (hR : 256 ≤ p.nProj)
    (T W : Nat) (hT : 255 ^ 18 * 146 ≤ T) (hW : 2 ^ 136 ≤ W + 1) :
    let ext := runExtractorOp p (proverView g) S
    let cons := runBconsOp p (proverView g) S
    let uniq := runBuniqWaldOp p (proverView g) S
    (∀ A, opExpectedCalls g A (ext A T) + opExpectedCalls g A (cons A T) +
      opExpectedCalls g A (uniq A T W) ≤ (4100 : Frac)) ∧
    (∀ A w n, (some w, n) ∈ (evalOracleReply g A (ext A T)).support → Witness g A w) ∧
    keyAvg keys (acceptance S g) <
      keyAvg keys (fun A => opProb g A (ext A T) Option.isSome) +
      keyAvg keys (fun A => opProb g A (cons A T) (won p A (betaConsUncond p))) +
      keyAvg keys (fun A => opProb g A (uniq A T W) (won p A (betaUniq p))) +
      Frac.twoNeg 133 := by
  apply operational_wald_133_of_clearing p (denseClearing s) S g keys hk s hs hS hTau hK T W
  rw [Nat.mul_one]
  exact operational_error_lt_2neg133 hK hR hT hW

end Spliff.InteractiveRewinding

open PositiveConeGram.AxiomAudit in
#assert_std_axioms
  Spliff.InteractiveRewinding.theorem2_strict_deterministic_affine_extraction
  Spliff.InteractiveRewinding.concreteKeyAccount_valid
  Spliff.InteractiveRewinding.theorem3_complete_interactive_rewinding_knowledge_soundness
  Spliff.InteractiveRewinding.theorem3_compiled_circuit_knowledge_soundness
  Spliff.InteractiveRewinding.wald_linear_disagreement_frac
  Spliff.InteractiveRewinding.runBuniqWald_calls_le
  Spliff.InteractiveRewinding.wald_repeat_until_complete_linear_uniqueness
  Spliff.InteractiveRewinding.theorem3_wald_linear_knowledge_soundness_of_clearing
  Spliff.InteractiveRewinding.theorem3_operational_wald_linear_knowledge_soundness_of_clearing
  Spliff.InteractiveRewinding.theorem3_wald_linear_knowledge_soundness
  Spliff.InteractiveRewinding.evalOracleReply_calls_eq_opExpectedCalls
  Spliff.InteractiveRewinding.opExpectedCalls_bind
  Spliff.InteractiveRewinding.resampleRowProg_support
  Spliff.InteractiveRewinding.resampleRowProg_halting_law_and_calls
  Spliff.InteractiveRewinding.resampleRowsProg_halting_law_and_calls
  Spliff.InteractiveRewinding.attemptProg_calls_and_law
  Spliff.InteractiveRewinding.repeatCompleteProg_halting_law_and_calls
  Spliff.InteractiveRewinding.op_runners_calls_le
  Spliff.InteractiveRewinding.extractorOp_sound
  Spliff.InteractiveRewinding.theorem3_operational_wald_linear_knowledge_soundness
  Spliff.InteractiveRewinding.geometric_timeout_le_twoNeg
  Spliff.InteractiveRewinding.operational_error_lt_2neg133
  Spliff.InteractiveRewinding.operational_wald_knowledge_soundness_133
