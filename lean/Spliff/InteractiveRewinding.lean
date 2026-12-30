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

private theorem cancelMod {q : Nat} {d x y : Int} (hd : Nat.gcd d.natAbs q = 1)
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

private theorem clearRows {x : Nat → RefPair} (s : Strict p) (h : Verified g A t)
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

private theorem foldedTests {W : Mat} (h : Verified g A t)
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

def projections (p : GramParams) := draw (matrices bin p.M p.nProj)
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

private theorem projLaw (p : GramParams) : (projections p).Law :=
  lawDraw (by rw [matSize]; exact Nat.pow_pos (by decide))

private theorem chalLaw (p : GramParams) (hs : ChallengeAlphabet p S) :
    (challenges p S).Law :=
  lawDraw (by rw [matSize]; exact Nat.pow_pos (Nat.lt_of_lt_of_le (by decide) hs.2.1))

private theorem afterE {J : Mat} (ok : gameAnchorAcceptBool p g A J M) (f : Mat → Frac) :
    (afterAnchor S g A J M).E f = (fibers S p.tau (gameAnchorAcceptBool p g A J) M p.K).E f := by
  have e := (Frac.eqv_iff_le_and_ge _ _).mp
    (fibers_expectation S p.tau (gameAnchorAcceptBool p g A J) M p.K f)
  simp only [afterAnchor,ok,↓reduceIte,E]
  exact Rat.le_antisymm (valLE.mp e.1) (valLE.mp e.2)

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

private theorem consWins {c : Coins} (ok : complete g A c)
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

private theorem gram_iff (g : InteractiveResamplingGame p) (x : Nat → RefPair) (G M : Mat) :
    gramTest g x G M ↔ Integral p x ∧ GramEscape p (gramError g (integralCols x) G) M := by
  simp only [gramTest,integralCheck,Integral,GramEscape,gramZeroBool,IsSymm,IsNonzeroMat,
    Bool.and_eq_true,allRangeBool_eq_true_iff,anyRangeBool_eq_true_iff,decide_eq_true_eq,and_assoc]
  exact ⟨fun ⟨i,s,n,z⟩ => ⟨i,fun a b ha hb => s a ha b hb,n,z⟩,
    fun ⟨i,s,n,z⟩ => ⟨i,fun a ha b hb => s a b ha hb,n,z⟩⟩

private theorem port_iff (g : InteractiveResamplingGame p) (x : Nat → RefPair) (M : Mat) :
    portTest g x M ↔ Integral p x ∧ PortEscape g (portError g (integralCols x)) M := by
  simp only [portTest,integralCheck,Integral,PortEscape,nzRow,IsNonzeroVec,
    Bool.and_eq_true,allRangeBool_eq_true_iff,anyRangeBool_eq_true_iff,decide_eq_true_eq,and_assoc]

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
  have two : 2 ≤ x.1 := by
    have pos : 1 ≤ x.1 := ref.pos
    omega
  have bc := s.col
  have coord := abs_le_of_sq_le _ (2 * bCol p) (by omega)
    (Int.le_trans (coord_sq_le_sq _ _ i hi) ref.norm)
  have bd := (bin1_disjoint_coset_fractional_clearing p.q p.nProj p.M x.1 i
    p.deltaMax p.bProj (bCol p) x.2 s.modulus s.odd two ref.small ref.unit hi s.proj bc
    coord nd s.margin).2.2.1.2
  refine ⟨fun B => decide (sq p.nProj (fun r => ctrMod p.q (ip p.M (B r) (modImage p x))) ≤
    p.bProj * p.bProj),fun B h => decide_eq_true ((frac_iff ..).mp h).2,?_⟩
  rw [projections, matProb _ _ _ (by decide), nbin, Nat.mul_comm p.M,show bin.length = 4 from rfl]
  apply valLE.mp
  have pos : 0 < 2 ^ p.nProj := Nat.pow_pos (by decide)
  rw [show Frac.ofDiv 1 (2 ^ p.nProj) = Frac.twoNeg p.nProj by
    simp only [Frac.ofDiv,pos,↓reduceDIte,Frac.twoNeg]]
  exact bd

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

theorem accepting_attempt_cases (s : Strict p) (hs : ChallengeAlphabet p S)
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

def acceptance (S : List Int) (g : InteractiveResamplingGame p) (A : Mat) :=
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

private def anchors (p : GramParams) (S : List Int) :=
  (projections p).bind fun J => (challenges p S).bind fun M => Experiment.pure (J,M)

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

/-! ## Wald repeat-until-complete linear uniqueness (square-root-free Theorem 3)

Conditioned on the post-commitment state with completion probability `π > 0`,
running one attempt and—whenever it completes—repeating fresh independent
attempts until a second complete attempt yields:
  * Expected attempts `1 + π · (1/π) = 2`, hence `≤ 2(K + 1)` expected calls by
    Wald's identity (identical to `runBuniq`).
  * Disagreement probability `∑_x π_x (1 - π_x / π) = π - (∑_x π_x^2) / π ≥ π - max_x π_x`,
    eliminating the square root completely (and, with the joint whole-witness mode,
    eliminating the factor `K` as well).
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

/-- Conditional distribution of `attempts S g A` given completion (`complete g A`),
modeling "repeat i.i.d. attempts until complete" with Wald expected call cost
`(1 / π) * (attempts S g A).calls` whenever `π > 0`. -/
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

/-- Wald's identity for `runBuniqWald`: expected calls are `≤ 2 * (K + 1)`,
matching the two-independent-attempt reduction `runBuniq`. -/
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

/-- **Wald Repeat-Until-Complete Square-Root-Free Uniqueness Reduction**:
Conditioned on the post-`C` state, repeating attempts until a second complete
attempt costs at most `2(K + 1)` expected calls and achieves linear uniqueness:
`π - (∑_x π_x^2) / π ≤ Pr[B'_uniq wins]` (cleared of denominators as
`Frac.sub (π^2) (∑ π_x^2) ≤ π · Adv'_uniq`) and `Pr[offMode a] ≤ Adv'_uniq`
with **no square root**. -/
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

/-! ### Whole-witness joint mode: square-root-free AND factor-1 Theorem 3 -/

private abbrev JointCode := List Code

private def jointCode (g : InteractiveResamplingGame p) (A : Mat) (c : Coins) : JointCode :=
  (List.range p.K).map (fun a => codeAt g A a c)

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

private theorem perKeyLinear (s : Strict p) (hs : ChallengeAlphabet p S) (ht : 1 ≤ p.tau)
    (g : InteractiveResamplingGame p) (A : Mat) :
    let err := Frac.ofDiv (p.K + 1) (S.length ^ p.tau) + epsGramExact S.length p.tau +
      Frac.ofDiv p.K (2 ^ p.nProj)
    acceptance S g A ≤
      (runExtractor S g A).prob Option.isSome + err +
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
    have hnn1 := valNN ((runExtractor S g A).prob Option.isSome)
    have hnn2 := valNN (epsGramExact S.length p.tau)
    have hnn3 := valNN (Frac.ofDiv p.K (2 ^ p.nProj))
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
    have hfracRow (a : Nat) (ha : a < p.K) :
        (projections p).prob (fracTest p (x a)) ≤ Frac.ofDiv 1 (2 ^ p.nProj) := by
      apply valLE.mpr
      apply testBound (projLaw p)
      rintro ⟨J, hj⟩
      obtain ⟨i, hi, nd⟩ := ((frac_iff ..).mp hj).1
      have ref := href a ha
      have nonunit : (x a).1 ≠ 1 := by
        intro u
        change ¬ (((x a).1 : Int) ∣ (x a).2 i) at nd
        rw [u] at nd
        exact nd (by simp)
      have two : 2 ≤ (x a).1 := by have pos := ref.pos; omega
      have bc := s.col
      have coord := abs_le_of_sq_le _ (2 * bCol p) (by omega)
        (Int.le_trans (coord_sq_le_sq _ _ i hi) ref.norm)
      have bd := (bin1_disjoint_coset_fractional_clearing p.q p.nProj p.M (x a).1 i
        p.deltaMax p.bProj (bCol p) (x a).2 s.modulus s.odd two ref.small ref.unit hi s.proj bc
        coord nd s.margin).2.2.1.2
      refine ⟨fun B => decide (sq p.nProj (fun r => ctrMod p.q (ip p.M (B r) (modImage p (x a)))) ≤
        p.bProj * p.bProj), fun B h => decide_eq_true ((frac_iff ..).mp h).2, ?_⟩
      rw [projections, matProb _ _ _ (by decide), nbin, Nat.mul_comm p.M, show bin.length = 4 from rfl]
      apply valLE.mp
      have pos : 0 < 2 ^ p.nProj := Nat.pow_pos (by decide)
      rw [show Frac.ofDiv 1 (2 ^ p.nProj) = Frac.twoNeg p.nProj by
        simp only [Frac.ofDiv, pos, ↓reduceDIte, Frac.twoNeg]]
      exact bd
    have hfrac : (projections p).prob (anyFrac p x) ≤ Frac.ofDiv p.K (2 ^ p.nProj) := by
      have bd := unionBound (projLaw p) p.K 1 (2 ^ p.nProj) (Nat.pow_pos (by decide))
        (anyFrac p x) (fun i => fracTest p (x i))
        (fun _ _ h => (anyRangeBool_eq_true_iff _ _).mp h) (fun _ hi => valLE.mp (hfracRow _ hi))
      rwa [Nat.mul_one] at bd
    have hcases : ∀ c ∈ d.support, accepts g A c →
        (extract g A c).isSome ∨ repeated g A c ∨ anyFrac p x c.J ∨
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
    have hstep : d.E (fun c => hit (accepts g A c)) ≤ d.E (fun c =>
        hit (extract g A c).isSome + hit (repeated g A c) + hit (anyFrac p x c.J) +
        hit (gramTest g x (g.header A c.J).2 c.M) + hit (portTest g x c.M) +
        hit (won p A (betaConsUncond p) (consVector g A c)) + hit (offJoint S g A c)) := by
      apply hd.mono
      intro c hc
      have hc' : accepts g A c →
          (extract g A c).isSome ∨ repeated g A c ∨ anyFrac p x c.J ∨
          gramTest g x (g.header A c.J).2 c.M ∨ portTest g x c.M ∨
          won p A (betaConsUncond p) (consVector g A c) ∨
          ∃ i : Nat, i < 1 ∧ offJoint S g A c := by
        simpa using hcases c hc
      have z := pointwise 1 (fun _ => offJoint S g A c) hc'
      simpa only [sumFrac, vAdd, vZero, Rat.zero_add] using z
    have hac : d.E (fun c => hit (accepts g A c)) = val (acceptance S g A) :=
      anchorE hs g A (fun J M => hit (gameAnchorAcceptBool p g A J M))
    have hfr : d.E (fun c => hit (anyFrac p x c.J)) ≤ val (Frac.ofDiv p.K (2 ^ p.nProj)) := by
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
    have hext : d.E (fun c => hit (extract g A c).isSome) =
        val ((runExtractor S g A).prob Option.isSome) := rfl
    have hcons : d.E (fun c => hit (won p A (betaConsUncond p) (consVector g A c))) =
        val ((runBcons S g A).prob (won p A (betaConsUncond p))) := rfl
    rw [hext, hcons] at hstep
    apply valLE.mpr
    simp only [vAdd]
    have htot := Rat.le_trans hstep
      (plus (plus (plus (plus (plus (plus (Rat.le_refl (a := val ((runExtractor S g A).prob Option.isSome)))
        hrb) hfr) hgr) hpo) (Rat.le_refl (a := val ((runBcons S g A).prob (won p A (betaConsUncond p))))))
        hoffW)
    have hre :
        val ((runExtractor S g A).prob Option.isSome) +
          val (Frac.ofDiv p.K (S.length ^ p.tau)) +
          val (Frac.ofDiv p.K (2 ^ p.nProj)) +
          val (epsGramExact S.length p.tau) +
          val (Frac.ofDiv 1 (S.length ^ p.tau)) +
          val ((runBcons S g A).prob (won p A (betaConsUncond p))) +
          val ((runBuniqWald S g A).prob (won p A (betaUniq p))) =
        val ((runExtractor S g A).prob Option.isSome) +
          (val (Frac.ofDiv (p.K + 1) (S.length ^ p.tau)) +
            val (epsGramExact S.length p.tau) +
            val (Frac.ofDiv p.K (2 ^ p.nProj))) +
          val ((runBcons S g A).prob (won p A (betaConsUncond p))) +
          val ((runBuniqWald S g A).prob (won p A (betaUniq p))) := by
      rw [← hK1]; ac_rfl
    exact Rat.le_trans htot (leEq hre)

/-- **Square-Root-Free, Factor-1 Theorem 3 (`theorem3_wald_linear_knowledge_soundness`)**:
Replacing the two-independent-attempt uniqueness reduction with `runBuniqWald`
eliminates BOTH the square root (no Cauchy-Schwarz loss!) AND the factor `K`,
with the exact same `≤ 2(K + 1)` expected calls by Wald's identity:
`eps ≤ epsExt + (K + 1) / |S|^τ + ε_Gram + K / 2^{nProj} + advCons + advUniqWald`. -/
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
  refine ⟨fun A => ⟨(run_calls hs g A).1, (run_calls hs g A).2.1, runBuniqWald_calls_le hs g A⟩,
    fun _ _ hw => extractor_sound hw, ?_⟩
  let err := Frac.ofDiv (p.K + 1) (S.length ^ p.tau) + epsGramExact S.length p.tau +
    Frac.ofDiv p.K (2 ^ p.nProj)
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
      perKeyLinear s hs ht g (keys[i]?.getD (fun _ _ => 0)))
  apply valLE.mpr
  have h1 := valLE.mp hmono
  rw [havgAdd, havgAdd, havgAdd, havgConst] at h1
  simpa only [err, vAdd] using h1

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
  Spliff.InteractiveRewinding.theorem3_wald_linear_knowledge_soundness
