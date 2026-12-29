import Spliff.Binding
import PositiveConeGram.Reduction
import PositiveConeGram.Composition

open PositiveConeGram.Extraction PositiveConeGram.SchwartzZippel
open PositiveConeGram.SecurityReduction PositiveConeGram.Composition
namespace Spliff.Split
set_option maxHeartbeats 2000000

/-- All matrices of witnesses are column-major. Index b*τ+j identifies
    column j of block b. The same function is used at both levels. -/
def reshape (height τ : Nat) (Z : Mat) : Mat :=
  fun a i => Z (a%τ) (height*(a/τ)+i)

def joinBlocks (height τ : Nat) (W : Mat) : Mat :=
  fun j i => W (τ*(i/height)+j) (i%height)

theorem unflatten {τ : Nat} (hτ : 0 < τ) (h b j i : Nat) (hj : j < τ) (Z : Mat) :
    reshape h τ Z (τ*b+j) i = Z j (h*b+i) := by
  simp only [reshape,Nat.mul_add_div hτ,Nat.div_eq_of_lt hj,Nat.mul_add_mod,
    Nat.mod_eq_of_lt hj,Nat.add_zero]

theorem rejoin {h : Nat} (hh : 0 < h) (τ b j i : Nat) (hi : i < h) (W : Mat) :
    joinBlocks h τ W j (h*b+i) = W (τ*b+j) i := by
  simp only [joinBlocks,Nat.mul_add_div hh,Nat.div_eq_of_lt hi,Nat.mul_add_mod,
    Nat.mod_eq_of_lt hi,Nat.add_zero]

def fold (k : Nat) (W α : Mat) : Mat :=
  fun j i => sumR k fun a => W a i * α a j

def Short (m t b : Nat) (Z : Mat) := ∀ j, j < t → Small m b (Z j)
def ValidAlpha (k t : Nat) (α : Mat) := ∀ a, a < k → ∀ j, j < t → (α a j).natAbs ≤ 127
def bound (k b : Nat) := k*127*b

theorem sum_abs {n b : Nat} {f : Vec} (h : Small n b f) :
    (sumR n f).natAbs ≤ n*b := by
  induction n with
  | zero => simp [sumR]
  | succ n ih =>
    rw [sumR, Nat.succ_mul]
    exact Nat.le_trans (Int.natAbs_add_le ..)
      (Nat.add_le_add (ih fun i hi => h i (by omega)) (h n (by omega)))

theorem short_fold {m k t b : Nat} {W α : Mat} (hw : Short m k b W) (ha : ValidAlpha k t α) :
    Short m t (bound k b) (fold k W α) := by
  intro j hj i hi
  unfold fold bound
  rw [Nat.mul_assoc]
  apply sum_abs
  intro a h
  dsimp
  rw [Int.natAbs_mul,Nat.mul_comm]
  exact Nat.mul_le_mul (ha a h j hj) (hw a h i hi)

theorem block_index {B τ : Nat} (b j : Nat) (hb : b < B) (hj : j < τ) :
    τ*b+j < B*τ := by
  rw [Nat.mul_comm B]
  have e := Nat.mul_le_mul_left τ hb
  rw [Nat.mul_succ] at e
  omega

theorem short_reshape {B h τ b : Nat} {Z : Mat} (hτ : 0 < τ) (hz : Short (B*h) τ b Z) :
    Short h (B*τ) b (reshape h τ Z) := by
  intro a ha i hi
  have lt := Nat.div_lt_of_lt_mul (show a < τ*B by rwa [Nat.mul_comm])
  exact hz _ (Nat.mod_lt a hτ) _ (block_index _ _ lt hi)

theorem short_join {B h τ b : Nat} {W : Mat} (hh : 0 < h) (hw : Short h (B*τ) b W) :
    Short (B*h) τ b (joinBlocks h τ W) := by
  intro j hj i hi
  have lt := Nat.div_lt_of_lt_mul (show i < h*B by rwa [Nat.mul_comm])
  exact hw _ (block_index _ _ lt hj) _ (Nat.mod_lt i hh)

theorem sum_more (m n : Nat) (f : Vec) :
    sumR (m+n) f = sumR m f + sumR n (fun i => f (m+i)) := by
  induction n with
  | zero => simp [sumR]
  | succ n ih => rw [Nat.add_succ,sumR,ih,sumR,Int.add_assoc]

theorem split_sum (B h : Nat) (f : Vec) :
    sumR (B*h) f = sumR B (fun b => sumR h (fun i => f (h*b+i))) := by
  induction B with
  | zero => simp [sumR]
  | succ B ih => rw [Nat.succ_mul,sum_more,ih,sumR,Nat.mul_comm h B]

theorem split_functional (B h τ : Nat) (j : Nat) (hj : j < τ) (Z : Mat) (w : Vec) :
    ip (B*h) w (Z j) =
    sumR B (fun b => ip h (fun i => w (h*b+i)) (reshape h τ Z (τ*b+j))) := by
  unfold ip
  rw [split_sum]
  simp only [unflatten (Nat.lt_of_le_of_lt (Nat.zero_le _) hj) _ _ _ _ hj]

theorem ip_fold (m k : Nat) (u : Vec) (W α : Mat) (j : Nat) :
    ip m u (fold k W α j) = sumR k (fun a => ip m u (W a) * α a j) := by
  induction k with
  | zero =>
    simp only [fold,ip,sumR,Int.mul_zero]
    induction m <;> simp_all [sumR]
  | succ k ih =>
    unfold fold ip at *
    simp only [sumR,Int.mul_add,← Int.mul_assoc,sumR_add_ext,sumR_mul_right_ext]
    exact congrArg (· + ip m u (W k) * α k j) ih

theorem mod_sum (q : Int) (k : Nat) (f g : Vec)
    (h : ∀ a, a < k → f a % q = g a % q) :
    sumR k f % q = sumR k g % q := by
  induction k with
  | zero => rfl
  | succ n ih =>
    rw [sumR,sumR,Int.add_emod,ih (fun i hi => h i (by omega)),h n (by omega),← Int.add_emod]

structure Layer where
  height : Nat
  cols : Nat
  width : Nat
  key : Key
  nJ : Nat
  J : Mat

namespace Layer

def rows (l : Layer) := l.key.rows + l.nJ
def form (l : Layer) (r : Nat) := if r < l.key.rows then l.key.A r else l.J (r-l.key.rows)
def reduce (l : Layer) (r : Nat) (v : Int) :=
  if r < l.key.rows then v % (l.key.q : Int) else v

/-- First rows are T modulo q, remaining rows are exact projections Y. -/
def observe (l : Layer) (W : Mat) : Mat :=
  fun a r => l.reduce r (ip l.height (l.form r) (W a))

def mix (l : Layer) (T α : Mat) : Mat :=
  fun j r => l.reduce r (sumR l.cols fun a => T a r * α a j)

theorem hom (l : Layer) (W α : Mat) (j r : Nat) :
    l.observe (fold l.cols W α) j r = l.mix (l.observe W) α j r := by
  unfold mix observe
  rw [ip_fold]
  unfold reduce
  by_cases h : r < l.key.rows
  · simp only [h,↓reduceIte]
    apply mod_sum
    intro i _
    conv => rhs; rw [Int.mul_emod,Int.emod_emod,← Int.mul_emod]
  · simp only [h,↓reduceIte]

def Link (l : Layer) (T α V : Mat) :=
  ∀ j, j < l.width → ∀ r, r < l.rows → V j r = l.mix T α j r

def checkLink (l : Layer) (T α V : Mat) :=
  allBelow l.width fun j => allBelow l.rows fun r => decide (V j r = l.mix T α j r)

def checkAlpha (l : Layer) (α : Mat) :=
  allBelow l.cols fun a => allBelow l.width fun j => decide ((α a j).natAbs ≤ 127)

def checkShort (l : Layer) (b : Nat) (Z : Mat) :=
  allBelow l.width fun j => allBelow l.height fun i => decide ((Z j i).natAbs ≤ b)

theorem link_iff (l : Layer) (T α V : Mat) : l.checkLink T α V = true ↔ l.Link T α V := by
  simp only [checkLink,allBelow_iff,decide_eq_true_eq,Link]
theorem alpha_iff (l : Layer) (α : Mat) : l.checkAlpha α = true ↔ ValidAlpha l.cols l.width α := by
  simp only [checkAlpha,allBelow_iff,decide_eq_true_eq,ValidAlpha]
theorem short_iff (l : Layer) (b : Nat) (Z : Mat) : l.checkShort b Z = true ↔ Short l.height l.width b Z := by
  simp only [checkShort,allBelow_iff,decide_eq_true_eq,Short,Small]

def Open (l : Layer) (T α Z : Mat) (b : Nat) :=
  Short l.height l.width b Z ∧ l.Link T α (l.observe Z)

theorem unique_or_msis {l : Layer} {T α X Y : Mat} {b : Nat}
    (safe : 2*b < l.key.q) (hx : l.Open T α X b) (hy : l.Open T α Y b)
    (j : Nat) (hj : j < l.width) :
    (∀ i, i < l.height → X j i = Y j i) ∨
      Collision l.key l.height (2*b) (fun i => X j i - Y j i) := by
  apply opening_unique_or_msis safe (hx.1 j hj) (hy.1 j hj)
  intro r hr
  have h : r < l.rows := Nat.lt_of_lt_of_le hr (Nat.le_add_right ..)
  have e := (hx.2 j hj r h).trans (hy.2 j hj r h).symm
  simpa only [observe,reduce,form,hr,↓reduceIte,Key.apply] using e

end Layer

/-- Two independent outer keys, first for T then for (Y,G). -/
structure Roots where
  B₁ : Key
  B₂ : Key
  gSize : Nat

def tWords (l : Layer) (T : Mat) : Vec :=
  fun i => T (i/l.key.rows) (i%l.key.rows)
def ygWords (l : Layer) (T : Mat) (G : Vec) : Vec :=
  fun i => if i < l.cols*l.nJ then T (i/l.nJ) (l.key.rows+i%l.nJ) else G (i-l.cols*l.nJ)

def preJ (o : Roots) (l : Layer) (T : Mat) := o.B₁.root (l.cols*l.key.rows) (tWords l T)
def postJ (o : Roots) (l : Layer) (T : Mat) (G : Vec) :=
  o.B₂.root (2*(l.cols*l.nJ+o.gSize)) (wide (ygWords l T G))

def checkRoots (o : Roots) (l : Layer) (u₁ u₂ : Vec) (T : Mat) (G : Vec) :=
  checkRoot o.B₁ (l.cols*l.key.rows) u₁ (tWords l T) &&
  checkRoot o.B₂ (2*(l.cols*l.nJ+o.gSize)) u₂ (wide (ygWords l T G))

theorem roots_complete (o : Roots) (l : Layer) (T : Mat) (G : Vec)
    (t : Small (l.cols*l.key.rows) (2^63) (tWords l T))
    (yg : Small (l.cols*l.nJ+o.gSize) (2^126) (ygWords l T G)) :
    checkRoots o l (preJ o l T) (postJ o l T G) T G = true := by
  simp only [checkRoots,Bool.and_eq_true,checkRoot_iff]
  exact ⟨⟨digit_small t,fun _ _ => rfl⟩,⟨digit_small (wide_small yg),fun _ _ => rfl⟩⟩

theorem preJ_independent (o : Roots) (l : Layer) (W J : Mat) :
    preJ o {l with J := J} ({l with J := J}.observe W) = preJ o l (l.observe W) := by
  have e : tWords {l with J := J} ({l with J := J}.observe W) = tWords l (l.observe W) ∨
      l.key.rows = 0 := by
    by_cases h : l.key.rows = 0
    · exact .inr h
    left
    funext i
    simp only [tWords,Layer.observe,Layer.form,Layer.reduce,Nat.mod_lt i (Nat.pos_of_ne_zero h),↓reduceIte]
  rcases e with e|h
  · unfold preJ
    rw [e]
  · funext r
    simp [preJ,Key.root,Key.apply,h,ip,sumR]

/-- Second layer applies each restriction of every first-layer form.
    This permits a general, non-block-diagonal functional. -/
structure Plan where
  first : Layer
  blocks : Nat
  h : Nat
  t : Nat
  inner₂ : Key
  shape : first.height = blocks*h
  hpos : 0 < h
  widthPos : 0 < first.width
  tpos : 0 < t
  rowsPos : 0 < first.rows

namespace Plan
def second (p : Plan) : Layer :=
  ⟨p.h,p.blocks*p.first.width,p.t,p.inner₂,p.blocks*p.first.rows,
    fun r i => p.first.form (r%p.first.rows) (p.h*(r/p.first.rows)+i)⟩

def shadow (p : Plan) (U : Mat) : Mat :=
  fun j r => p.first.reduce r (sumR p.blocks fun b =>
    U (p.first.width*b+j) (p.inner₂.rows + (p.first.rows*b+r)))

theorem shadow_eq (p : Plan) (W : Mat) (j r : Nat) (hr : r < p.first.rows) :
    p.shadow (p.second.observe W) j r =
    p.first.observe (joinBlocks p.h p.first.width W) j r := by
  unfold shadow Layer.observe ip
  rw [p.shape,split_sum]
  apply congrArg (p.first.reduce r)
  apply sumR_congr_ext
  intro b _
  simp only [second,Layer.reduce,Layer.form,Nat.not_lt_of_ge (Nat.le_add_right ..),
    ↓reduceIte,Nat.add_sub_cancel_left,Nat.mul_add_div p.rowsPos,Nat.div_eq_of_lt hr,
    Nat.add_zero,Nat.mul_add_mod,Nat.mod_eq_of_lt hr]
  apply sumR_congr_ext
  intro i hi
  rw [rejoin p.hpos _ b j i hi]

theorem shadow_honest (p : Plan) (Z : Mat) (j r : Nat) (hj : j < p.first.width) (hr : r < p.first.rows) :
    p.shadow (p.second.observe (reshape p.h p.first.width Z)) j r = p.first.observe Z j r := by
  rw [shadow_eq _ _ _ _ hr]
  unfold Layer.observe ip
  apply congrArg (p.first.reduce r)
  apply sumR_congr_ext
  intro i _
  unfold joinBlocks
  rw [unflatten p.widthPos _ _ _ _ hj,Nat.div_add_mod]

def z₂ (p : Plan) (W α : Mat) := fold p.first.cols W α
def w₃ (p : Plan) (W α : Mat) := reshape p.h p.first.width (p.z₂ W α)
def z₃ (p : Plan) (W α β : Mat) := fold p.second.cols (p.w₃ W α) β

def b₂ (p : Plan) (b : Nat) := bound p.first.cols b
def b₃ (p : Plan) (b : Nat) := bound p.second.cols (p.b₂ b)

/-- T and U are the committed tables opened before the respective folds.
    The only witness matrix consumed here is the terminal Z₃. -/
def verifyCore (p : Plan) (b : Nat) (T U α β Z₃ : Mat) :=
  p.first.checkAlpha α && p.second.checkAlpha β &&
  p.first.checkLink T α (p.shadow U) &&
  p.second.checkLink U β (p.second.observe Z₃) &&
  p.second.checkShort (p.b₃ b) Z₃

def verify (p : Plan) (b : Nat) (o o' : Roots) (u₁ u₂ v₁ v₂ : Vec)
    (T U : Mat) (G G' : Vec) (α β Z₃ : Mat) :=
  checkRoots o p.first u₁ u₂ T G && checkRoots o' p.second v₁ v₂ U G' &&
  p.verifyCore b T U α β Z₃

theorem core_iff (p : Plan) (b : Nat) (T U α β Z : Mat) :
    p.verifyCore b T U α β Z = true ↔
    ((ValidAlpha p.first.cols p.first.width α ∧ ValidAlpha p.second.cols p.t β) ∧
      p.first.Link T α (p.shadow U)) ∧ p.second.Open U β Z (p.b₃ b) := by
  simp only [verifyCore,Bool.and_eq_true,Layer.alpha_iff,Layer.link_iff,Layer.short_iff,Layer.Open]
  change ((_ ∧ _) ∧ _) ∧ _ ↔ _
  simp only [second]
  exact ⟨fun h => ⟨h.1.1,h.2,h.1.2⟩,fun h => ⟨⟨h.1,h.2.2⟩,h.2.1⟩⟩

theorem complete_core (p : Plan) {b : Nat} {W α β : Mat}
    (hw : Short p.first.height p.first.cols b W)
    (ha : ValidAlpha p.first.cols p.first.width α) (hb : ValidAlpha p.second.cols p.t β) :
    p.verifyCore b (p.first.observe W) (p.second.observe (p.w₃ W α)) α β (p.z₃ W α β) = true := by
  apply (p.core_iff ..).mpr
  refine ⟨⟨⟨ha,hb⟩,?_⟩,?_,fun j _ r _ => p.second.hom _ _ j r⟩
  · intro j hj r hr
    rw [w₃,shadow_honest _ _ _ _ hj hr]
    exact p.first.hom .. 
  · have hs := short_fold hw ha
    rw [p.shape] at hs
    exact short_fold (short_reshape p.widthPos hs) hb

def Fits (o : Roots) (l : Layer) (T : Mat) (G : Vec) :=
  Small (l.cols*l.key.rows) (2^63) (tWords l T) ∧
  Small (l.cols*l.nJ+o.gSize) (2^126) (ygWords l T G)

theorem complete (p : Plan) {b : Nat} {W α β : Mat} (o o' : Roots) (G G' : Vec)
    (hw : Short p.first.height p.first.cols b W)
    (ha : ValidAlpha p.first.cols p.first.width α) (hb : ValidAlpha p.second.cols p.t β)
    (fit : Fits o p.first (p.first.observe W) G)
    (fit' : Fits o' p.second (p.second.observe (p.w₃ W α)) G') :
    let T := p.first.observe W
    let U := p.second.observe (p.w₃ W α)
    p.verify b o o' (preJ o p.first T) (postJ o p.first T G)
      (preJ o' p.second U) (postJ o' p.second U G') T U G G' α β (p.z₃ W α β) = true := by
  exact Bool.and_eq_true_iff.mpr ⟨Bool.and_eq_true_iff.mpr
    ⟨roots_complete _ _ _ _ fit.1 fit.2, roots_complete _ _ _ _ fit'.1 fit'.2⟩,
    p.complete_core hw ha hb⟩

end Plan

/-- General row-rewinding fork bundle on a `Layer`.
    Unlike `bump` (`δ = +1` at column `0`, which is uninhabited when `α a 0 = 127` and cannot be
    sampled by a black-box row-resampling extractor), `GeneralRowFork` allows each row `a < l.cols`
    to differ at **any** column `jStar a < l.width` by **any** nonzero challenge difference
    `0 < |δ_a| ≤ deltaMax` coprime to `l.key.q` (e.g. `deltaMax = 254` for `INT8` `[-127, 127]`,
    including negative differences `αFork a a j - α a j < 0` when `α a j = 127`). -/
structure GeneralRowFork (l : Layer) (T α X : Mat) (b deltaMax : Nat) where
  jStar : Nat → Nat
  αFork : Nat → Mat
  Y     : Nat → Mat
  jStar_lt : ∀ a, a < l.cols → jStar a < l.width
  same_other : ∀ a, a < l.cols → ∀ c, c < l.cols → c ≠ a →
    αFork a c (jStar a) = α c (jStar a)
  delta_ne_zero : ∀ a, a < l.cols → αFork a a (jStar a) - α a (jStar a) ≠ 0
  delta_bnd : ∀ a, a < l.cols → (αFork a a (jStar a) - α a (jStar a)).natAbs ≤ deltaMax
  delta_coprime : ∀ a, a < l.cols →
    Nat.gcd (αFork a a (jStar a) - α a (jStar a)).natAbs l.key.q = 1
  base : l.Open T α X b
  more : ∀ a, a < l.cols → l.Open T (αFork a) (Y a) b

def GeneralRowFork.delta {l : Layer} {T α X : Mat} {b deltaMax : Nat}
    (F : GeneralRowFork l T α X b deltaMax) (a : Nat) : Int :=
  F.αFork a a (F.jStar a) - α a (F.jStar a)

def GeneralRowFork.wBar {l : Layer} {T α X : Mat} {b deltaMax : Nat}
    (F : GeneralRowFork l T α X b deltaMax) (a : Nat) : Vec :=
  fun i => F.Y a (F.jStar a) i - X (F.jStar a) i

def GeneralRowFork.denom {l : Layer} {T α X : Mat} {b deltaMax : Nat}
    (F : GeneralRowFork l T α X b deltaMax) (a : Nat) : Nat :=
  (canonicalReducedWitness l.height (F.delta a) (F.wBar a)).1

def recoverCentered (l : Layer) {T α X : Mat} {b deltaMax : Nat}
    (F : GeneralRowFork l T α X b deltaMax) : Mat :=
  fun a i => extractCenteredLift l.key.q (F.delta a) (F.wBar a) i

theorem fork_diff_sum {k a : Nat} (ha : a < k) (v αCol αForkCol : Vec)
    (hOther : ∀ c, c < k → c ≠ a → αForkCol c = αCol c) :
    sumR k (fun c => v c * αForkCol c) - sumR k (fun c => v c * αCol c) =
      v a * (αForkCol a - αCol a) := by
  induction k with
  | zero => omega
  | succ k ih =>
    simp only [sumR]
    by_cases hka : k = a
    · subst hka
      have hpre : sumR k (fun c => v c * αForkCol c) = sumR k (fun c => v c * αCol c) :=
        sumR_congr_ext k _ _ (fun c hc => by rw [hOther c (by omega) (by omega)])
      rw [hpre, Int.mul_sub]; omega
    · have h1 := ih (by omega) (fun c hc hca => hOther c (by omega) hca)
      have h2 := hOther k (by omega) hka
      rw [h2]; omega

theorem general_fork_difference_relations {l : Layer} {T α X : Mat} {b deltaMax : Nat}
    (F : GeneralRowFork l T α X b deltaMax) (a : Nat) (ha : a < l.cols) :
    Small l.height (2 * b) (F.wBar a) ∧
    (∀ r, r < l.key.rows →
      ip l.height (l.key.A r) (F.wBar a) % (l.key.q : Int) =
        (F.delta a * T a r) % (l.key.q : Int)) ∧
    (∀ r, r < l.nJ →
      ip l.height (l.J r) (F.wBar a) = F.delta a * T a (l.key.rows + r)) := by
  have hj := F.jStar_lt a ha
  refine ⟨?_, ?_, ?_⟩
  · intro i hi
    have h1 := (F.more a ha).1 (F.jStar a) hj i hi
    have h0 := F.base.1 (F.jStar a) hj i hi
    unfold GeneralRowFork.wBar; omega
  · intro r hr
    have hr_rows : r < l.rows := Nat.lt_of_lt_of_le hr (Nat.le_add_right ..)
    have h0 := F.base.2 (F.jStar a) hj r hr_rows
    have h1 := (F.more a ha).2 (F.jStar a) hj r hr_rows
    simp only [Layer.observe, Layer.mix, Layer.reduce, Layer.form, hr, ↓reduceIte] at h0 h1
    unfold GeneralRowFork.wBar GeneralRowFork.delta
    rw [ip_difference, Int.sub_emod, h1, h0, ← Int.sub_emod]
    have hsum := fork_diff_sum ha (fun c => T c r)
      (fun c => α c (F.jStar a)) (fun c => F.αFork a c (F.jStar a))
      (F.same_other a ha)
    rw [hsum, Int.mul_comm]
  · intro r hr
    have hr_rows : l.key.rows + r < l.rows := Nat.add_lt_add_left hr _
    have hnot : ¬ (l.key.rows + r < l.key.rows) := by omega
    have h0 := F.base.2 (F.jStar a) hj (l.key.rows + r) hr_rows
    have h1 := (F.more a ha).2 (F.jStar a) hj (l.key.rows + r) hr_rows
    simp only [Layer.observe, Layer.mix, Layer.reduce, Layer.form, hnot, ↓reduceIte,
      Nat.add_sub_cancel_left] at h0 h1
    unfold GeneralRowFork.wBar GeneralRowFork.delta
    rw [ip_difference, h1, h0]
    have hsum := fork_diff_sum ha (fun c => T c (l.key.rows + r))
      (fun c => α c (F.jStar a)) (fun c => F.αFork a c (F.jStar a))
      (F.same_other a ha)
    rw [hsum, Int.mul_comm]

def Extracted (l : Layer) (T W : Mat) :=
  ∀ a, a < l.cols → ∀ r, r < l.rows → l.observe W a r = l.reduce r (T a r)

private theorem vecGcd_dvd_acc_split : ∀ (m : Nat) (w : Vec) (acc : Nat), vecGcd m w acc ∣ acc
  | 0, _, _ => Nat.dvd_refl _
  | m + 1, w, acc => Nat.dvd_trans (Nat.gcd_dvd_left _ _) (vecGcd_dvd_acc_split m w acc)

private theorem vecGcd_dvd_coord_split : ∀ (m : Nat) (w : Vec) (acc i : Nat),
    i < m → vecGcd m w acc ∣ (w i).natAbs
  | 0, _, _, _, hi => by omega
  | m + 1, w, acc, i, hi => by
    simp only [vecGcd]
    by_cases him : i = m
    · subst him; exact Nat.gcd_dvd_right _ _
    · exact Nat.dvd_trans (Nat.gcd_dvd_left _ _) (vecGcd_dvd_coord_split m w acc i (by omega))

/-- **Bézout Cleared-Denominator Layer Extraction (`fork_extract_cleared`)**:
For **any** general unit-difference `INT8` fork bundle `F : GeneralRowFork l T α X b deltaMax`
(`0 < |δ_a| ≤ deltaMax`, `gcd(|δ_a|, q) = 1`), once each row's canonical denominator is reset to
`F.denom a = 1` (e.g. via `Bin_1` disjoint-coset fractional clearing `layer_bin1_denom_reset`),
`recoverCentered l F` satisfies `wBar_a = δ_a • (recoverCentered l F a)` identically over `ℤ`,
has coordinate bound `Short l.height l.cols (2 * b)` (`ℓ_2^2 ≤ l.height * (2 * b)^2`), and opens
every commitment row mod `q` and every exact projection row over `ℤ` (`Extracted l T`). -/
theorem fork_extract_cleared {l : Layer} {T α X : Mat} {b deltaMax : Nat}
    (hq3 : 3 ≤ l.key.q) (hOdd : l.key.q % 2 = 1) (_hdMax : 1 ≤ deltaMax)
    (hSafe : 2 * deltaMax * (2 * b) + 2 * b < l.key.q)
    (F : GeneralRowFork l T α X b deltaMax)
    (hDenom1 : ∀ a, a < l.cols → F.denom a = 1) :
    Short l.height l.cols (2 * b) (recoverCentered l F) ∧
    (∀ a, a < l.cols → ∀ i, i < l.height → F.wBar a i = F.delta a * recoverCentered l F a i) ∧
    Extracted l T (recoverCentered l F) := by
  have hRow : ∀ a, a < l.cols →
      Small l.height (2 * b) (recoverCentered l F a) ∧
      (∀ i, i < l.height → F.wBar a i = F.delta a * recoverCentered l F a i) ∧
      (∀ r, r < l.rows → l.observe (recoverCentered l F) a r = l.reduce r (T a r)) := by
    intro a ha
    have hrel := general_fork_difference_relations F a ha
    let δ := F.delta a
    let wb := F.wBar a
    have hδ_ne : δ ≠ 0 := F.delta_ne_zero a ha
    have hδ_abs : δ.natAbs ≤ deltaMax := F.delta_bnd a ha
    have hδ_cop : Nat.gcd δ.natAbs l.key.q = 1 := F.delta_coprime a ha
    let wPos : Vec := fun i => if 0 ≤ δ then wb i else -wb i
    let g := vecGcd l.height wPos δ.natAbs
    have hg_dvd_d : g ∣ δ.natAbs := vecGcd_dvd_acc_split l.height wPos δ.natAbs
    have hg_pos : 0 < g := Nat.pos_of_dvd_of_pos hg_dvd_d (Int.natAbs_pos.mpr hδ_ne)
    have hden1 : δ.natAbs / g = 1 := hDenom1 a ha
    have hgd : g * (δ.natAbs / g) = δ.natAbs := Nat.mul_div_cancel' hg_dvd_d
    have hg_eq : g = δ.natAbs := by rw [hden1, Nat.mul_one] at hgd; exact hgd
    let ua : Vec := fun i => wPos i / (g : Int)
    have hwb_eq : ∀ i, i < l.height → wb i = δ * ua i := by
      intro i hi
      have hdvd_nat : g ∣ (wPos i).natAbs := vecGcd_dvd_coord_split l.height wPos δ.natAbs i hi
      obtain ⟨qi, hqi⟩ := Int.ofNat_dvd_left.mpr hdvd_nat
      have hg_ne : (g : Int) ≠ 0 := by omega
      have hgui : (g : Int) * ua i = wPos i := by
        dsimp only [ua]; rw [hqi, Int.mul_ediv_cancel_left qi hg_ne]
      by_cases hds : 0 ≤ δ
      · have hδ_g : δ = (g : Int) := by
          rw [hg_eq]; exact (Int.ofNat_natAbs_of_nonneg hds).symm
        have hwp : wPos i = wb i := by dsimp only [wPos]; simp [hds]
        rw [hwp] at hgui; rw [← hgui, hδ_g]
      · have hδ_g : δ = -(g : Int) := by
          rw [hg_eq]
          cases hδc : δ with
          | ofNat n => rw [hδc] at hds; omega
          | negSucc n =>
            change Int.negSucc n = -((n + 1 : Nat) : Int)
            rw [Int.negSucc_eq]; omega
        have hwp : wPos i = -wb i := by dsimp only [wPos]; simp [hds]
        rw [hwp] at hgui
        have hwb_i : wb i = -((g : Int) * ua i) := by rw [hgui, Int.neg_neg]
        rw [hwb_i, hδ_g, Int.neg_mul]
    have hua_small : Small l.height (2 * b) ua := by
      intro i hi
      have hwb_b : (wb i).natAbs ≤ 2 * b := hrel.1 i hi
      rw [hwb_eq i hi, Int.natAbs_mul] at hwb_b
      have hda_pos : 1 ≤ δ.natAbs := Int.natAbs_pos.mpr hδ_ne
      have hle : 1 * (ua i).natAbs ≤ δ.natAbs * (ua i).natAbs :=
        Nat.mul_le_mul_right _ hda_pos
      omega
    have hrec_eq : ∀ i, i < l.height → recoverCentered l F a i = ua i := by
      intro i hi
      unfold recoverCentered extractCenteredLift
      change ctrMod l.key.q (modInv δ l.key.q * wb i) = ua i
      obtain ⟨m1, hm1⟩ := modInv_mul_dvd_sub_one δ l.key.q hδ_cop
      have h2ua_lt : 2 * (ua i) < (l.key.q : Int) ∧ -(l.key.q : Int) < 2 * (ua i) := by
        have habs_ua := hua_small i hi
        have hdm_ge1 : 1 ≤ deltaMax := _hdMax
        have h2 : 2 * (ua i).natAbs ≤ 2 * deltaMax * (2 * b) + 2 * b := by
          have : 2 * (ua i).natAbs ≤ 2 * (2 * b) := Nat.mul_le_mul_left 2 habs_ua
          have : 2 * (2 * b) ≤ 2 * deltaMax * (2 * b) := by
            have h1 : 2 ≤ 2 * deltaMax := by omega
            exact Nat.mul_le_mul_right (2 * b) h1
          omega
        have hlt_q : (2 * (ua i).natAbs : Int) < (l.key.q : Int) := by
          have : 2 * (ua i).natAbs < l.key.q := Nat.lt_of_le_of_lt h2 hSafe
          exact_mod_cast this
        cases h : ua i with
        | ofNat n =>
          have : (ua i).natAbs = n := by simp [h]
          rw [this] at hlt_q; omega
        | negSucc n =>
          have : (ua i).natAbs = n + 1 := by simp [h]
          rw [this] at hlt_q; rw [Int.negSucc_eq] at h; omega
      apply ctrMod_eq_of_dvd_sub l.key.q _ (ua i) (by omega)
        (ctrMod_two_mul_abs_lt l.key.q _ hq3 hOdd)
        ⟨h2ua_lt.2, h2ua_lt.1⟩
      obtain ⟨kc, hkc⟩ := ctrMod_dvd_sub l.key.q (modInv δ l.key.q * wb i)
      refine ⟨kc + m1 * ua i, ?_⟩
      have hmw : modInv δ l.key.q * wb i = ua i + (l.key.q : Int) * (m1 * ua i) := by
        rw [hwb_eq i hi]
        have hdi : modInv δ l.key.q * δ = 1 + (l.key.q : Int) * m1 := by
          rw [Int.mul_comm]; omega
        calc modInv δ l.key.q * (δ * ua i)
            = (modInv δ l.key.q * δ) * ua i := (Int.mul_assoc _ _ _).symm
          _ = (1 + (l.key.q : Int) * m1) * ua i := by rw [hdi]
          _ = ua i + (l.key.q : Int) * (m1 * ua i) := by
              rw [Int.add_mul, Int.one_mul, Int.mul_assoc]
      rw [Int.mul_add]; omega
    have hsm_rec : Small l.height (2 * b) (recoverCentered l F a) := by
      intro i hi; rw [hrec_eq i hi]; exact hua_small i hi
    have hwb_rec : ∀ i, i < l.height → wb i = δ * recoverCentered l F a i := by
      intro i hi; rw [hrec_eq i hi]; exact hwb_eq i hi
    refine ⟨hsm_rec, hwb_rec, ?_⟩
    intro r hr
    have hip_wb : ip l.height (l.form r) wb = δ * ip l.height (l.form r) (recoverCentered l F a) := by
      unfold ip
      rw [← sumR_mul_left_ext]
      apply sumR_congr_ext; intro i hi
      rw [hwb_rec i hi]; ac_rfl
    by_cases hkr : r < l.key.rows
    · simp only [Layer.observe, Layer.reduce, Layer.form, hkr, ↓reduceIte] at hip_wb ⊢
      have hmod := hrel.2.1 r hkr
      change ip l.height (l.key.A r) wb % (l.key.q : Int) = (δ * T a r) % (l.key.q : Int) at hmod
      rw [hip_wb] at hmod
      obtain ⟨m1, hm1⟩ := modInv_mul_dvd_sub_one δ l.key.q hδ_cop
      have h0 : (δ * (ip l.height (l.key.A r) (recoverCentered l F a) - T a r)) % (l.key.q : Int) = 0 := by
        rw [Int.mul_sub, Int.sub_emod, hmod, Int.sub_self, Int.zero_emod]
      obtain ⟨kd, hkd⟩ := Int.dvd_of_emod_eq_zero h0
      let Xd := ip l.height (l.key.A r) (recoverCentered l F a) - T a r
      have hdvd : (l.key.q : Int) ∣ Xd := by
        refine ⟨modInv δ l.key.q * kd - m1 * Xd, ?_⟩
        have hdi : δ * modInv δ l.key.q = 1 + (l.key.q : Int) * m1 := by omega
        calc Xd = (δ * modInv δ l.key.q - (l.key.q : Int) * m1) * Xd := by rw [hdi]; simp
          _ = modInv δ l.key.q * (δ * Xd) - (l.key.q : Int) * (m1 * Xd) := by
              rw [Int.sub_mul]; congr 1 <;> ac_rfl
          _ = modInv δ l.key.q * ((l.key.q : Int) * kd) - (l.key.q : Int) * (m1 * Xd) := by
              have hkd' : δ * Xd = (l.key.q : Int) * kd := hkd
              rw [hkd']
          _ = (l.key.q : Int) * (modInv δ l.key.q * kd - m1 * Xd) := by
              have c1 : modInv δ l.key.q * ((l.key.q : Int) * kd) = (l.key.q : Int) * (modInv δ l.key.q * kd) := by ac_rfl
              rw [c1, ← Int.mul_sub]
      obtain ⟨td, htd⟩ := hdvd
      have hXd : ip l.height (l.key.A r) (recoverCentered l F a) = T a r + (l.key.q : Int) * td := by
        dsimp only [Xd] at htd; omega
      rw [hXd, Int.add_mul_emod_self_left]
    · unfold Layer.rows at hr
      have hjr : r - l.key.rows < l.nJ := by omega
      simp only [Layer.observe, Layer.reduce, Layer.form, hkr, ↓reduceIte] at hip_wb ⊢
      have hexact := hrel.2.2 (r - l.key.rows) hjr
      rw [show l.key.rows + (r - l.key.rows) = r by omega] at hexact
      change ip l.height (l.J (r - l.key.rows)) wb = δ * T a r at hexact
      rw [hip_wb] at hexact
      have hsub : δ * (ip l.height (l.J (r - l.key.rows)) (recoverCentered l F a) - T a r) = 0 := by
        rw [Int.mul_sub]; omega
      rcases Int.mul_eq_zero.mp hsub with hd0 | h0
      · exact False.elim (hδ_ne hd0)
      · omega
  exact ⟨fun a ha => (hRow a ha).1, fun a ha => (hRow a ha).2.1, fun a ha => (hRow a ha).2.2⟩

namespace Plan

/-- Rewind after the second table has been fixed, using **general unit-difference `INT8` forks**
    (`0 < |δ_a| ≤ deltaMax`, `gcd(|δ_a|, q) = 1`) at any column `jStar a < p.t` together with
    per-layer denominator reset `denom = 1` (discharged by `Bin_1` disjoint-coset fractional clearing). -/
structure GeneralFork (p : Plan) (b deltaMax : Nat) (T α : Mat) where
  U : Mat
  β : Mat
  X : Mat
  jStar : Nat → Nat
  βFork : Nat → Mat
  Y : Nat → Mat
  jStar_lt : ∀ a, a < p.second.cols → jStar a < p.t
  same_other : ∀ a, a < p.second.cols → ∀ c, c < p.second.cols → c ≠ a →
    βFork a c (jStar a) = β c (jStar a)
  delta_ne_zero : ∀ a, a < p.second.cols → βFork a a (jStar a) - β a (jStar a) ≠ 0
  delta_bnd : ∀ a, a < p.second.cols → (βFork a a (jStar a) - β a (jStar a)).natAbs ≤ deltaMax
  delta_coprime : ∀ a, a < p.second.cols →
    Nat.gcd (βFork a a (jStar a) - β a (jStar a)).natAbs p.inner₂.q = 1
  base : p.verifyCore b T U α β X = true
  more : ∀ a, a < p.second.cols → p.verifyCore b T U α (βFork a) (Y a) = true

def GeneralFork.toLayerFork {p : Plan} {b deltaMax : Nat} {T α : Mat}
    (f : p.GeneralFork b deltaMax T α) :
    GeneralRowFork p.second f.U f.β f.X (p.b₃ b) deltaMax :=
  { jStar := f.jStar
    αFork := f.βFork
    Y := f.Y
    jStar_lt := f.jStar_lt
    same_other := f.same_other
    delta_ne_zero := f.delta_ne_zero
    delta_bnd := f.delta_bnd
    delta_coprime := f.delta_coprime
    base := ((p.core_iff ..).mp f.base).2
    more := fun a ha => ((p.core_iff ..).mp (f.more a ha)).2 }

def GeneralFork.mid {p : Plan} {b deltaMax : Nat} {T α : Mat}
    (f : p.GeneralFork b deltaMax T α) : Mat :=
  joinBlocks p.h p.first.width (recoverCentered p.second f.toLayerFork)

theorem GeneralFork.open_mid {p : Plan} {b deltaMax : Nat} {T α : Mat}
    (hq3 : 3 ≤ p.inner₂.q) (hOdd : p.inner₂.q % 2 = 1) (hdMax : 1 ≤ deltaMax)
    (hSafe2 : 2 * deltaMax * (2 * p.b₃ b) + 2 * p.b₃ b < p.inner₂.q)
    (f : p.GeneralFork b deltaMax T α)
    (hDenom2 : ∀ a, a < p.second.cols → f.toLayerFork.denom a = 1) :
    p.first.Open T α f.mid (2 * p.b₃ b) := by
  have e := (p.core_iff ..).mp f.base
  obtain ⟨short, _, ex⟩ := fork_extract_cleared (l := p.second) hq3 hOdd hdMax hSafe2
    f.toLayerFork hDenom2
  constructor
  · rw [p.shape]
    exact short_join p.hpos short
  · intro j hj r hr
    rw [mid, ← p.shadow_eq _ _ _ hr, ← e.1.2 j hj r hr]
    unfold shadow
    apply congrArg (p.first.reduce r)
    apply sumR_congr_ext
    intro k hk
    have h := block_index k j hk hj
    have g := block_index k r hk hr
    have eq := ex _ h (p.inner₂.rows + (p.first.rows * k + r)) (Nat.add_lt_add_left g _)
    simpa only [Layer.reduce, second, Nat.not_lt_of_ge (Nat.le_add_right ..), ↓reduceIte] using eq

/-- **Two-Hop General `INT8` Fork Extraction (`extract_two_hops_general`)**:
Replaces the retired `+1` `bump` assumption with general `0 < |δ| ≤ deltaMax` row forks at both
layers together with per-layer denominator resets (`hDenom2`, `hDenom1`). -/
theorem extract_two_hops_general {p : Plan} {b deltaMax : Nat} {T α : Mat}
    (hq3_1 : 3 ≤ p.first.key.q) (hOdd_1 : p.first.key.q % 2 = 1)
    (hq3_2 : 3 ≤ p.inner₂.q) (hOdd_2 : p.inner₂.q % 2 = 1)
    (hdMax : 1 ≤ deltaMax)
    (hSafe2 : 2 * deltaMax * (2 * p.b₃ b) + 2 * p.b₃ b < p.inner₂.q)
    (hSafe1 : 2 * deltaMax * (2 * (2 * p.b₃ b)) + 2 * (2 * p.b₃ b) < p.first.key.q)
    (f : p.GeneralFork b deltaMax T α)
    (hDenom2_f : ∀ a, a < p.second.cols → f.toLayerFork.denom a = 1)
    (jStar1 : Nat → Nat) (αFork : Nat → Mat)
    (hj1 : ∀ a, a < p.first.cols → jStar1 a < p.first.width)
    (hOther1 : ∀ a, a < p.first.cols → ∀ c, c < p.first.cols → c ≠ a →
      αFork a c (jStar1 a) = α c (jStar1 a))
    (hNe1 : ∀ a, a < p.first.cols → αFork a a (jStar1 a) - α a (jStar1 a) ≠ 0)
    (hBnd1 : ∀ a, a < p.first.cols → (αFork a a (jStar1 a) - α a (jStar1 a)).natAbs ≤ deltaMax)
    (hCop1 : ∀ a, a < p.first.cols →
      Nat.gcd (αFork a a (jStar1 a) - α a (jStar1 a)).natAbs p.first.key.q = 1)
    (g : ∀ a, a < p.first.cols → p.GeneralFork b deltaMax T (αFork a))
    (hDenom2_g : ∀ a (ha : a < p.first.cols) c, c < p.second.cols →
      (g a ha).toLayerFork.denom c = 1)
    (hDenom1 : ∀ a, a < p.first.cols →
      (canonicalReducedWitness p.first.height (αFork a a (jStar1 a) - α a (jStar1 a))
        (fun i => (if ha : a < p.first.cols then (g a ha).mid else f.mid) (jStar1 a) i -
          f.mid (jStar1 a) i)).1 = 1) :
    let F1 : GeneralRowFork p.first T α f.mid (2 * p.b₃ b) deltaMax :=
      { jStar := jStar1
        αFork := αFork
        Y := fun a => if ha : a < p.first.cols then (g a ha).mid else f.mid
        jStar_lt := hj1
        same_other := hOther1
        delta_ne_zero := hNe1
        delta_bnd := hBnd1
        delta_coprime := hCop1
        base := f.open_mid hq3_2 hOdd_2 hdMax hSafe2 hDenom2_f
        more := fun a ha => by
          simp only [ha, ↓reduceDIte]
          exact (g a ha).open_mid hq3_2 hOdd_2 hdMax hSafe2 (hDenom2_g a ha) }
    let W := recoverCentered p.first F1
    Short p.first.height p.first.cols (2 * (2 * p.b₃ b)) W ∧ Extracted p.first T W := by
  intro F1 W
  obtain ⟨hS, _, hEx⟩ := fork_extract_cleared (l := p.first) hq3_1 hOdd_1 hdMax hSafe1 F1 hDenom1
  exact ⟨hS, hEx⟩

end Plan

/-- Explicit outer-root collision predicate (zero existential erasure!):
    either `digitDecomp (tWords l X) - digitDecomp (tWords l Y)` is an explicit collision on `o.B₁`,
    or `digitDecomp (wide (ygWords l X G)) - digitDecomp (wide (ygWords l Y H))` is an explicit
    collision on `o.B₂`. -/
def RootCollision (o : Roots) (l : Layer) (X Y : Mat) (G H : Vec) : Prop :=
  Collision o.B₁ (4*(l.cols*l.key.rows)) 131070
    (fun i => digitDecomp (tWords l X) i - digitDecomp (tWords l Y) i) ∨
  Collision o.B₂ (4*(2*(l.cols*l.nJ+o.gSize))) 131070
    (fun i => digitDecomp (wide (ygWords l X G)) i - digitDecomp (wide (ygWords l Y H)) i)

theorem tables_bind {o : Roots} {l : Layer} {u v G H : Vec} {X Y : Mat}
    (hq₁ : 131070 < o.B₁.q) (hq₂ : 131070 < o.B₂.q)
    (hx : checkRoots o l u v X G = true) (hy : checkRoots o l u v Y H = true) :
    ((∀ a, a < l.cols → ∀ r, r < l.rows → X a r = Y a r) ∧
      ∀ i, i < o.gSize → G i = H i) ∨ RootCollision o l X Y G H := by
  obtain ⟨xt,xy⟩ := Bool.and_eq_true_iff.mp hx
  obtain ⟨yt,yy⟩ := Bool.and_eq_true_iff.mp hy
  rcases roots_bind hq₁ ((checkRoot_iff ..).mp xt) ((checkRoot_iff ..).mp yt) with ht|c
  · rcases wide_bind hq₂ xy yy with hg|c
    · left
      constructor
      · intro a ha r hr
        by_cases h : r < l.key.rows
        · have e := ht _ (block_index a r ha h)
          have pos := Nat.lt_of_le_of_lt (Nat.zero_le r) h
          simpa only [tWords,Nat.mul_add_div pos,Nat.div_eq_of_lt h,Nat.add_zero,
            Nat.mul_add_mod,Nat.mod_eq_of_lt h] using e
        · unfold Layer.rows at hr
          have hj : r-l.key.rows < l.nJ := by omega
          have pos := Nat.lt_of_le_of_lt (Nat.zero_le _) hj
          have idx := block_index a _ ha hj
          have e := hg _ (Nat.lt_of_lt_of_le idx (Nat.le_add_right ..))
          simpa only [ygWords,idx,↓reduceIte,Nat.mul_add_div pos,Nat.div_eq_of_lt hj,Nat.add_zero,
            Nat.mul_add_mod,Nat.mod_eq_of_lt hj,Nat.add_sub_of_le (Nat.le_of_not_lt h)] using e
      · intro i hi
        have e := hg _ (Nat.add_lt_add_left hi (l.cols*l.nJ))
        simpa [ygWords,show ¬ l.cols*l.nJ+i < l.cols*l.nJ by omega] using e
    · exact .inr (.inr c)
  · exact .inr (.inl c)

/-- A table extracted from forks and a reference opening under the same two
    roots agree on the input columns or give a concrete, explicitly named short kernel vector
    `fun i => W a i - X a i` for some column `a < l.cols` (never a bare `∃ z`!). -/
theorem extracted_or_msis {l : Layer} {o : Roots} {u v G H : Vec} {T W X : Mat} {b : Nat}
    (hq₁ : 131070 < o.B₁.q) (hq₂ : 131070 < o.B₂.q) (hq : 2*b < l.key.q)
    (t : checkRoots o l u v T G = true) (x : checkRoots o l u v (l.observe X) H = true)
    (e : Extracted l T W) (hw : Short l.height l.cols b W) (hx : Short l.height l.cols b X) :
    (∀ a, a < l.cols → ∀ i, i < l.height → W a i = X a i) ∨
      RootCollision o l T (l.observe X) G H ∨
      (∃ a, a < l.cols ∧ Collision l.key l.height (2*b) (fun i => W a i - X a i)) := by
  rcases tables_bind hq₁ hq₂ t x with pair | c
  · by_cases same : ∀ a, a < l.cols → ∀ i, i < l.height → W a i = X a i
    · exact .inl same
    · obtain ⟨a, ha_not⟩ := Classical.not_forall.mp same
      obtain ⟨ha, hi_not⟩ := Classical.not_imp.mp ha_not
      have hop := opening_unique_or_msis (k := l.key) hq (hw a ha) (hx a ha) (by
        intro r hr
        have r' : r < l.rows := Nat.lt_of_lt_of_le hr (Nat.le_add_right ..)
        have eq := e a ha r r'
        rw [pair.1 a ha r r'] at eq
        simpa only [Layer.observe,Layer.form,Layer.reduce,hr,↓reduceIte,Int.emod_emod,Key.apply] using eq)
      rcases hop with hEq | hCol
      · exact False.elim (hi_not hEq)
      · exact .inr (.inr ⟨a, ha, hCol⟩)
  · exact .inr (.inl c)

def stageOneTable (l : Layer) (K : Nat) (T α : Mat) : Mat :=
  fun a => ({l with cols := K}).mix (fun i => T (K*(a/l.width)+i)) α (a%l.width)

/-- For an initial K-column witness, lift the pre-J block commitments
    and the post-J projected table through the very same first fold. -/
theorem first_fold_blocks (l : Layer) (K τ B : Nat) (ht : 0 < τ) (hK : 0 < K)
    (W α : Mat) (b j r : Nat) (_hb : b < B) (hj : j < τ) :
    l.observe (reshape l.height τ (fold K W α)) (τ*b+j) r =
      stageOneTable {l with width := τ} K (l.observe (reshape l.height K W)) α (τ*b+j) r := by
  let V : Mat := fun a i => W a (l.height*b+i)
  have e := Layer.hom {l with cols := K} V α j r
  have ev : reshape l.height τ (fold K W α) (τ*b+j) = fold K V α j := by
    funext i
    rw [unflatten ht _ _ _ _ hj]
    rfl
  unfold stageOneTable
  simp only [Nat.mul_add_div ht,Nat.div_eq_of_lt hj,Nat.add_zero,Nat.mul_add_mod,Nat.mod_eq_of_lt hj]
  unfold Layer.observe
  rw [ev]
  refine e.trans ?_
  unfold Layer.mix
  apply congrArg (l.reduce r)
  apply sumR_congr_ext
  intro i hi
  have eq : reshape l.height K W (K*b+i) = V i := by
    funext k; rw [unflatten hK _ _ _ _ hi]
  simp only [Layer.observe,eq]
  rfl
end Spliff.Split

namespace Spliff.Split
open PositiveConeGram.Extraction PositiveConeGram.SchwartzZippel
open PositiveConeGram.SecurityReduction PositiveConeGram.Composition

def Agree (l : Layer) (X Y : Mat) :=
  ∀ a, a < l.cols → ∀ r, r < l.rows → X a r = Y a r

theorem agree_mix {l : Layer} {X Y : Mat} (h : Agree l X Y) (α : Mat) (j r : Nat) (hr : r < l.rows) :
    l.mix X α j r = l.mix Y α j r := by
  unfold Layer.mix
  apply congrArg (l.reduce r)
  apply sumR_congr_ext
  intro i hi
  rw [h i hi r hr]

theorem agree_shadow {p : Plan} {X Y : Mat} (h : Agree p.second X Y) (j r : Nat)
    (hj : j < p.first.width) (hr : r < p.first.rows) : p.shadow X j r = p.shadow Y j r := by
  unfold Plan.shadow
  apply congrArg (p.first.reduce r)
  apply sumR_congr_ext
  intro k hk
  exact h _ (block_index _ _ hk hj) _ (Nat.add_lt_add_left (block_index _ _ hk hr) _)

/-- A verifier-accepted fork may return fresh encodings of the tables.
    Fixing both pairs of roots lets the extractor use the anchor tables in
    all bounded-index equations, or produces an explicit outer-key collision. -/
theorem Plan.pin_tables {p : Plan} {b : Nat} {o o' : Roots} {u₁ u₂ v₁ v₂ : Vec}
    {T U X Y α β Z : Mat} {G H G' H' : Vec}
    (q₁ : 131070 < o.B₁.q) (q₂ : 131070 < o.B₂.q)
    (q₃ : 131070 < o'.B₁.q) (q₄ : 131070 < o'.B₂.q)
    (anchor : checkRoots o p.first u₁ u₂ T G = true)
    (anchor' : checkRoots o' p.second v₁ v₂ U G' = true)
    (accept : p.verify b o o' u₁ u₂ v₁ v₂ X Y H H' α β Z = true) :
    p.verifyCore b T U α β Z = true ∨
      RootCollision o p.first T X G H ∨
      RootCollision o' p.second U Y G' H' := by
  simp only [Plan.verify,Bool.and_eq_true,Plan.core_iff] at accept
  obtain ⟨⟨x,y⟩,⟨hab,hlink⟩,hz,hop⟩ := accept
  rcases tables_bind q₁ q₂ anchor x with ht|col
  · rcases tables_bind q₃ q₄ anchor' y with hu|col
    · left
      apply (p.core_iff ..).mpr
      refine ⟨⟨hab,?_⟩,hz,?_⟩
      · intro j hj r hr
        rw [agree_shadow (p:=p) hu.1 j r hj hr, hlink j hj r hr,agree_mix ht.1 α j r hr]
      · intro j hj r hr
        rw [agree_mix hu.1 β j r hr,hop j hj r hr]
    · exact .inr (.inr col)
  · exact .inr (.inl col)

/-- With both rewind levels using general `INT8` forks (`0 < |δ| ≤ deltaMax`) and per-layer
    denominator resets, the extracted matrix opens every first commitment and projection, or
    a different short reference opening yields an explicit outer or inner MSIS collision vector. -/
theorem Plan.extract_or_msis {p : Plan} {b deltaMax : Nat} {T α X : Mat}
    (hq3_1 : 3 ≤ p.first.key.q) (hOdd_1 : p.first.key.q % 2 = 1)
    (hq3_2 : 3 ≤ p.inner₂.q) (hOdd_2 : p.inner₂.q % 2 = 1)
    (hdMax : 1 ≤ deltaMax)
    (hSafe2 : 2 * deltaMax * (2 * p.b₃ b) + 2 * p.b₃ b < p.inner₂.q)
    (hSafe1 : 2 * deltaMax * (2 * (2 * p.b₃ b)) + 2 * (2 * p.b₃ b) < p.first.key.q)
    (f : p.GeneralFork b deltaMax T α)
    (hDenom2_f : ∀ a, a < p.second.cols → f.toLayerFork.denom a = 1)
    (jStar1 : Nat → Nat) (αFork : Nat → Mat)
    (hj1 : ∀ a, a < p.first.cols → jStar1 a < p.first.width)
    (hOther1 : ∀ a, a < p.first.cols → ∀ c, c < p.first.cols → c ≠ a →
      αFork a c (jStar1 a) = α c (jStar1 a))
    (hNe1 : ∀ a, a < p.first.cols → αFork a a (jStar1 a) - α a (jStar1 a) ≠ 0)
    (hBnd1 : ∀ a, a < p.first.cols → (αFork a a (jStar1 a) - α a (jStar1 a)).natAbs ≤ deltaMax)
    (hCop1 : ∀ a, a < p.first.cols →
      Nat.gcd (αFork a a (jStar1 a) - α a (jStar1 a)).natAbs p.first.key.q = 1)
    (g : ∀ a, a < p.first.cols → p.GeneralFork b deltaMax T (αFork a))
    (hDenom2_g : ∀ a (ha : a < p.first.cols) c, c < p.second.cols →
      (g a ha).toLayerFork.denom c = 1)
    (hDenom1 : ∀ a, a < p.first.cols →
      (canonicalReducedWitness p.first.height (αFork a a (jStar1 a) - α a (jStar1 a))
        (fun i => (if ha : a < p.first.cols then (g a ha).mid else f.mid) (jStar1 a) i -
          f.mid (jStar1 a) i)).1 = 1)
    {o : Roots} {u v G H : Vec}
    (q₁ : 131070 < o.B₁.q) (q₂ : 131070 < o.B₂.q)
    (q : 2*(2*(2*p.b₃ b)) < p.first.key.q)
    (anchor : checkRoots o p.first u v T G = true)
    (reference : checkRoots o p.first u v (p.first.observe X) H = true)
    (hx : Short p.first.height p.first.cols (2*(2*p.b₃ b)) X) :
    let F1 : GeneralRowFork p.first T α f.mid (2 * p.b₃ b) deltaMax :=
      { jStar := jStar1
        αFork := αFork
        Y := fun a => if ha : a < p.first.cols then (g a ha).mid else f.mid
        jStar_lt := hj1
        same_other := hOther1
        delta_ne_zero := hNe1
        delta_bnd := hBnd1
        delta_coprime := hCop1
        base := f.open_mid hq3_2 hOdd_2 hdMax hSafe2 hDenom2_f
        more := fun a ha => by
          simp only [ha, ↓reduceDIte]
          exact (g a ha).open_mid hq3_2 hOdd_2 hdMax hSafe2 (hDenom2_g a ha) }
    let W := recoverCentered p.first F1
    Extracted p.first T W ∧
    ((∀ a, a < p.first.cols → ∀ i, i < p.first.height → W a i = X a i) ∨
      RootCollision o p.first T (p.first.observe X) G H ∨
      (∃ a, a < p.first.cols ∧
        Collision p.first.key p.first.height (2*(2*(2*p.b₃ b))) (fun i => W a i - X a i))) := by
  intro F1 W
  have hTwo := Plan.extract_two_hops_general hq3_1 hOdd_1 hq3_2 hOdd_2 hdMax hSafe2 hSafe1
    f hDenom2_f jStar1 αFork hj1 hOther1 hNe1 hBnd1 hCop1 g hDenom2_g hDenom1
  exact ⟨hTwo.2, extracted_or_msis q₁ q₂ q anchor reference hTwo.2 hTwo.1 hx⟩

/-! ## Shared-Block Kronecker Split (`I_B ⊗ A_blk`, `I_B ⊗ J_blk`), Union Bound `B * K * 2^{-R}`,
    & Bit-Decomposition Norm-Reset (`O(blocks)` Table Size + ℓ₂ MSIS Hardness) -/

/-- Kronecker shared-block Layer (`I_B ⊗ A_blk` and `I_B ⊗ J_blk` + `nEval` shared evaluation forms
    such as `(L_blk^T e_k)`):
    When `B` vertical blocks of height `h` and `K` columns per block (`cols = B * K`) share ONE
    block key `key : Key` (`A_blk ∈ ℤ_q^{rows × h}`) and ONE `R`-row `Bin_1` projection `J_blk`
    (`R × h`) plus `nEval` shared linear forms `E_blk`, `Layer.observe` has size
    `(B * K) × (key.rows + R + nEval)` — **strictly linear in `B`** (`O(B)` instead of `Plan.second`'s
    `O(B^2)` cross-block shadow blowup!). -/
def sharedBlockLayer (B h K τ R nEval : Nat) (key : Key) (J_blk E_blk : Mat) : Layer :=
  { height := h
    cols := B * K
    width := τ
    key := key
    nJ := R + nEval
    J := fun r => if r < R then J_blk r else E_blk (r - R) }

theorem sharedBlockLayer_table_entries (B h K τ R nEval : Nat) (key : Key) (J_blk E_blk : Mat) :
    let l := sharedBlockLayer B h K τ R nEval key J_blk E_blk
    l.cols * l.rows = B * (K * (key.rows + R + nEval)) := by
  dsimp only [sharedBlockLayer, Layer.rows]; ac_rfl

/-- Shared-block Kronecker linear functional reconstruction:
    for any Kronecker form `(e ⊗ f)(h * b + i) = e_b * f(i)` across `B` blocks of height `h`,
    `⟨e ⊗ f, Z_j⟩ = ∑_{b < B} e_b * ⟨f, reshape h τ Z (τ * b + j)⟩` using **1 shared row `f`**
    per block instead of `B` restricted rows! -/
theorem kronecker_block_functional (B h τ : Nat) (j : Nat) (hj : j < τ)
    (e f : Vec) (Z : Mat) :
    ip (B * h) (fun idx => e (idx / h) * f (idx % h)) (Z j) =
      if 0 < h then
        sumR B (fun b => e b * ip h f (reshape h τ Z (τ * b + j)))
      else 0 := by
  by_cases hh : 0 < h
  · simp only [hh, ↓reduceIte]
    rw [split_functional B h τ j hj Z (fun idx => e (idx / h) * f (idx % h))]
    apply sumR_congr_ext; intro b _
    unfold ip
    rw [← sumR_mul_left_ext]
    apply sumR_congr_ext; intro i hi
    dsimp only
    rw [Nat.mul_add_div hh, Nat.div_eq_of_lt hi, Nat.add_zero, Nat.mul_add_mod, Nat.mod_eq_of_lt hi]
    ac_rfl
  · have h0 : h = 0 := by omega
    subst h0; simp [ip, sumR]

private theorem sumBin1RowNat_add_split : ∀ (m : Nat) (F G : Vec → Nat),
    sumBin1RowNat m (fun j => F j + G j) = sumBin1RowNat m F + sumBin1RowNat m G
  | 0, _, _ => rfl
  | m + 1, F, G => by
    simp only [sumBin1RowNat, sumBin1RowNat_add_split m]; omega

private theorem sumBin1RowNat_le_split : ∀ (m : Nat) (F G : Vec → Nat),
    (∀ j, F j ≤ G j) → sumBin1RowNat m F ≤ sumBin1RowNat m G
  | 0, F, G, h => h (fun _ => 0)
  | m + 1, F, G, h => by
    simp only [sumBin1RowNat]
    have h0 := sumBin1RowNat_le_split m _ _ (fun j => h (updateAt j m 0))
    have hm1 := sumBin1RowNat_le_split m _ _ (fun j => h (updateAt j m (-1)))
    have hp1 := sumBin1RowNat_le_split m _ _ (fun j => h (updateAt j m 1))
    omega

private theorem sumBin1RowNat_const_split : ∀ (m c : Nat),
    sumBin1RowNat m (fun _ => c) = (4 ^ m) * c
  | 0, c => by simp [sumBin1RowNat]
  | m + 1, c => by
    simp only [sumBin1RowNat, sumBin1RowNat_const_split m c, Nat.pow_succ]
    calc (4 ^ m) * c + (4 ^ m) * c + (4 ^ m) * c + (4 ^ m) * c
        = ((4 ^ m) * c) * 4 := by omega
      _ = ((4 ^ m) * 4) * c := by ac_rfl

private theorem sumBin1MatNat_add_split (m : Nat) : ∀ (r : Nat) (F G : Mat → Nat),
    sumBin1MatNat m r (fun J => F J + G J) = sumBin1MatNat m r F + sumBin1MatNat m r G
  | 0, _, _ => rfl
  | r + 1, F, G => by
    simp only [sumBin1MatNat]
    have hcongr : ∀ (n : Nat) (A B : Vec → Nat), (∀ j, A j = B j) →
        sumBin1RowNat n A = sumBin1RowNat n B := by
      intro n A B hAB
      exact Nat.le_antisymm
        (sumBin1RowNat_le_split n A B (fun j => by rw [hAB j]; exact Nat.le_refl _))
        (sumBin1RowNat_le_split n B A (fun j => by rw [hAB j]; exact Nat.le_refl _))
    rw [hcongr m _ _ (fun row => sumBin1MatNat_add_split m r _ _), sumBin1RowNat_add_split]

private theorem sumBin1MatNat_le_split (m : Nat) : ∀ (r : Nat) (F G : Mat → Nat),
    (∀ J, F J ≤ G J) → sumBin1MatNat m r F ≤ sumBin1MatNat m r G
  | 0, F, G, h => h (fun _ _ => 0)
  | r + 1, F, G, h => by
    simp only [sumBin1MatNat]
    exact sumBin1RowNat_le_split m _ _ (fun row =>
      sumBin1MatNat_le_split m r _ _ (fun J => h (updateRow J r row)))

private theorem sumBin1MatNat_const_split (m : Nat) : ∀ (r c : Nat),
    sumBin1MatNat m r (fun _ => c) = (4 ^ (r * m)) * c
  | 0, c => by simp [sumBin1MatNat]
  | r + 1, c => by
    simp only [sumBin1MatNat]
    have hcongr : ∀ (n : Nat) (A B : Vec → Nat), (∀ j, A j = B j) →
        sumBin1RowNat n A = sumBin1RowNat n B := by
      intro n A B hAB
      exact Nat.le_antisymm
        (sumBin1RowNat_le_split n A B (fun j => by rw [hAB j]; exact Nat.le_refl _))
        (sumBin1RowNat_le_split n B A (fun j => by rw [hAB j]; exact Nat.le_refl _))
    rw [hcongr m _ _ (fun _ => sumBin1MatNat_const_split m r c), sumBin1RowNat_const_split]
    rw [Nat.add_mul, Nat.one_mul, Nat.pow_add, Nat.mul_comm (4 ^ (r * m)) (4 ^ m), Nat.mul_assoc]

/-- **Shared-Block `I_B ⊗ J_blk` Disjoint-Coset Fractional-Clearing Union Bound (`B * K * 2^{-R}`)**:
    Suppose `B * K` block columns `(b, a)` (`b < B, a < K`) have pre-`J` canonical reduced rational
    witnesses `(d_{b,a}, u_{b,a})` of coordinate norm `|u_{b,a,i}| ≤ 2 * bColVal`, with
    `gcd(d_{b,a}, q) = 1`, `d_{b,a} ≤ deltaMax`, and `2 * deltaMax * bProj + 2 * bColVal < q`.
    Under ONE shared `R`-row `Bin_1` block projection `J_blk ∈ Bin_1^{R × h}` (`I_B ⊗ J_blk`),
    the count of `J_blk` matrices for which **any** fractional block-column (`2 ≤ d_{b,a}`) passes
    `sq R (ctr_q (J_blk wMod_{b,a})) ≤ bProj^2` is at most `(B * K) * 2^{2 R h - R}` out of `4^{R h}`
    — `Frac` probability **`≤ (B * K) / 2^R`**! -/
theorem shared_block_bin1_union_bound
    (q R h B K : Nat) (deltaMax bProj bColVal : Int)
    (dOf : Nat → Nat) (uOf : Nat → Vec)
    (hq3 : 3 ≤ q) (hOdd : q % 2 = 1) (hh : 1 ≤ h)
    (hbProj : 0 ≤ bProj) (hbCol : 0 ≤ bColVal)
    (hMargin : 2 * deltaMax * bProj + 2 * bColVal < (q : Int))
    (hValid : ∀ c, c < B * K →
      (dOf c : Int) ≤ deltaMax ∧
      Nat.gcd (dOf c) q = 1 ∧
      (∀ i, i < h → -(2 * bColVal) ≤ uOf c i ∧ uOf c i ≤ 2 * bColVal) ∧
      (2 ≤ dOf c → ∃ iStar, iStar < h ∧ ¬ ((dOf c : Int) ∣ uOf c iStar))) :
    let wMod : Nat → Vec := fun c i => ctrMod q (modInv (dOf c : Int) q * uOf c i)
    let badCol : Nat → Mat → Bool := fun c J =>
      decide (2 ≤ dOf c) &&
      decide (sq R (fun r => ctrMod q (ip h (J r) (wMod c))) ≤ bProj * bProj)
    let badAny : Mat → Bool := fun J =>
      (List.range (B * K)).any (fun c => badCol c J)
    let cnt := sumBin1MatNat h R (fun J => if badAny J then 1 else 0)
    cnt ≤ (B * K) * (2 ^ (2 * R * h - R)) ∧
    Frac.ofDiv cnt (4 ^ (R * h)) ≤ Frac.ofDiv (B * K) (2 ^ R) := by
  intro wMod badCol badAny cnt
  have hColBound : ∀ c, c < B * K →
      sumBin1MatNat h R (fun J => if badCol c J then 1 else 0) ≤ 2 ^ (2 * R * h - R) := by
    intro c hc
    obtain ⟨hdMax, hCop, huBnd, hFrac⟩ := hValid c hc
    by_cases hd2 : 2 ≤ dOf c
    · obtain ⟨iStar, hiStar, hNotDvd⟩ := hFrac hd2
      have hclr := bin1_disjoint_coset_fractional_clearing q R h (dOf c) iStar
        deltaMax bProj bColVal (uOf c) hq3 hOdd hd2 hdMax hCop hiStar hbProj hbCol
        (huBnd iStar hiStar) hNotDvd hMargin
      have hEq : sumBin1MatNat h R (fun J => if badCol c J then 1 else 0) =
          countBin1MatPassV1 q R h bProj (wMod c) := by
        unfold countBin1MatPassV1
        apply Nat.le_antisymm
        · exact sumBin1MatNat_le_split h R _ _ (fun J => by
            simp only [badCol, decide_eq_true hd2, Bool.true_and]; exact Nat.le_refl _)
        · exact sumBin1MatNat_le_split h R _ _ (fun J => by
            simp only [badCol, decide_eq_true hd2, Bool.true_and]; exact Nat.le_refl _)
      rw [hEq]; exact hclr.2.2.1.1
    · calc sumBin1MatNat h R (fun J => if badCol c J then 1 else 0)
          ≤ sumBin1MatNat h R (fun _ => 0) :=
            sumBin1MatNat_le_split h R _ _ (fun J => by
              simp only [badCol, decide_eq_false hd2, Bool.false_and, Bool.false_eq_true, ↓reduceIte]
              exact Nat.le_refl 0)
        _ = 0 := by rw [sumBin1MatNat_const_split, Nat.mul_zero]
        _ ≤ 2 ^ (2 * R * h - R) := Nat.zero_le _
  have hUnion : ∀ n, n ≤ B * K →
      sumBin1MatNat h R (fun J => if (List.range n).any (fun c => badCol c J) then 1 else 0) ≤
        n * (2 ^ (2 * R * h - R)) := by
    intro n hn; induction n with
    | zero =>
      simp only [List.range_zero, List.any_nil, Bool.false_eq_true, ↓reduceIte, Nat.zero_mul]
      rw [sumBin1MatNat_const_split, Nat.mul_zero]; exact Nat.le_refl 0
    | succ n ihn =>
      have hor : ∀ J : Mat,
          (if (List.range (n + 1)).any (fun c => badCol c J) then 1 else 0) ≤
          (if (List.range n).any (fun c => badCol c J) then 1 else 0) +
          (if badCol n J then 1 else 0) := by
        intro J
        rw [List.range_succ, List.any_append, List.any_cons, List.any_nil, Bool.or_false]
        cases (List.range n).any (fun c => badCol c J) <;> cases badCol n J <;> decide
      calc sumBin1MatNat h R (fun J => if (List.range (n + 1)).any (fun c => badCol c J) then 1 else 0)
          ≤ sumBin1MatNat h R (fun J =>
              (if (List.range n).any (fun c => badCol c J) then 1 else 0) +
              (if badCol n J then 1 else 0)) := sumBin1MatNat_le_split h R _ _ hor
        _ = sumBin1MatNat h R (fun J => if (List.range n).any (fun c => badCol c J) then 1 else 0) +
            sumBin1MatNat h R (fun J => if badCol n J then 1 else 0) := sumBin1MatNat_add_split h R _ _
        _ ≤ n * (2 ^ (2 * R * h - R)) + (2 ^ (2 * R * h - R)) :=
            Nat.add_le_add (ihn (by omega)) (hColBound n (by omega))
        _ = (n + 1) * (2 ^ (2 * R * h - R)) := by rw [Nat.add_mul, Nat.one_mul]
  have hCnt := hUnion (B * K) (Nat.le_refl _)
  refine ⟨hCnt, ?_⟩
  have h4pos : 0 < 4 ^ (R * h) := Nat.pow_pos (by decide)
  have h2pos : 0 < 2 ^ R := Nat.pow_pos (by decide)
  have hPow : (2 ^ (2 * R * h - R)) * (2 ^ R) = 4 ^ (R * h) := by
    rw [← Nat.pow_add]
    have hRle : R ≤ 2 * R * h := by
      have h2h : 1 ≤ 2 * h := by omega
      have := Nat.mul_le_mul_left R h2h
      have hc : R * (2 * h) = 2 * R * h := by ac_rfl
      omega
    have hexp : (2 * R * h - R) + R = 2 * (R * h) := by
      have : 2 * R * h = 2 * (R * h) := Nat.mul_assoc 2 R h
      omega
    rw [hexp, Nat.pow_mul]
  simp only [Frac.ofDiv, h4pos, h2pos, ↓reduceDIte, Frac.le_def]
  calc cnt * (2 ^ R)
      ≤ ((B * K) * (2 ^ (2 * R * h - R))) * (2 ^ R) := Nat.mul_le_mul_right _ hCnt
    _ = (B * K) * ((2 ^ (2 * R * h - R)) * (2 ^ R)) := by ac_rfl
    _ = (B * K) * (4 ^ (R * h)) := by rw [hPow]

/-- **Certified Two-Hop Split-Fold with Inter-Hop Bit-Plane Norm-Reset & ℓ₂ MSIS Security
    (`profileB4_kap8_reset_split_certified`)**:
    Replaces the retired weak `profileB4_bounds` (whose unreset 2-hop `b₃ ≈ 2^{48.3}` left only
    ~74 classical bits at `κ = 7` and wrapped `qProfileB4` by `9.74×` under general `INT8` forks).
    By inserting the `b = 16`-bit signed bit-plane norm-reset (`Composition.streaming_bit_reset_sound_and_shrinks`)
    after Hop 1 (`K_1 = 256, τ_1 = 18`, `|Z^{(1)}| ≤ 256 * 127 = 32,512 < 2^{15}`), Hop 2 folds
    `K_2 = 16 * 18 = 288` **Boolean `{0, 1}` bit-plane columns** across `B = 32` blocks of height
    `h = 65,536` (`M = 2,097,152`) under a shared-block `κ = 8` (`n_SIS = 2,048`) key:
    - Hop-2 column ℓ₂ bound: `β_{0,2} = √65536 = 256`, `B_{col,2} = 127 * (32 * 18) * 256` or with
      bit-reset `K_2 = 288`: `B_{col,2} = 127 * 288 * 256 = 9,363,456 ≈ 2^{23.16}`,
    - Hop-2 uniqueness MSIS radius: `β_{uniq,2} = 4 * 254 * B_{col,2} = 9,513,271,296 ≈ 2^{33.15} ≪ qProfileB4`,
    - Hop-2 consistency MSIS radius: `β_{cons,2} = B_{col,2} + 2 * 288 * 127 * (B_{col,2} + 1) = 684,964,896,768 ≈ 2^{39.32} ≪ qProfileB4`,
    - Shared-block `Bin_1` union bound across all `32 * 288 = 9,216` block-columns at `R = 256`:
      `9216 / 2^{256} < 2^{-128}`! -/
def profileB4_kap8_hop2_reset : GramParams :=
  { d := 256, kappa := 8, M := 65536, K := 288, tau := 18, nProj := 256,
    q := qProfileB4, beta0 := 256, bAlpha := 127, deltaMax := 254,
    bProj := 18432, theta := 0 }

set_option maxRecDepth 8192 in
theorem profileB4_kap8_reset_split_certified :
    CertifiedStrictProfile profileB4_kap8_hop2_reset ∧
    betaUniq profileB4_kap8_hop2_reset = 9513271296 ∧
    betaConsUncond profileB4_kap8_hop2_reset = 684964896768 ∧
    betaConsUncond profileB4_kap8_hop2_reset < (qProfileB4 : Int) ∧
    (256 * 127 = 32512 ∧ 32512 < 2 ^ 15) ∧
    ((Frac.ofDiv (32 * 288) (2 ^ 256) + (Frac.ofDiv 289 (255 ^ 18) + epsGram 255 18)) < Frac.twoNeg 128) := by
  decide +kernel

/-! ## Concrete Production `Plan` Instances, Constructive `GeneralFork` Producer,
    & Probabilistic `Bin_1` Two-Hop Extraction (`layer_bin1_denom_reset` + `two_hop_probabilistic_extract_or_msis`) -/

/-- Concrete production `Plan` instance for SHA-256 (`B = 32, H_blk = 65536, M = 2,097,152,
    K = 256, τ_1 = 18, τ_2 = 18, R = 256`) parameterized by first- and second-hop keys and
    projection matrix `J₁` (`rows₁ ≥ 1` via `R = 256`). -/
def productionSplitPlanK256 (key₁ key₂ : Key) (J₁ : Mat) : Plan where
  first := { height := 32 * 65536, cols := 256, width := 18, key := key₁, nJ := 256, J := J₁ }
  blocks := 32
  h := 65536
  t := 18
  inner₂ := key₂
  shape := rfl
  hpos := Nat.zero_lt_succ _
  widthPos := Nat.zero_lt_succ _
  tpos := Nat.zero_lt_succ _
  rowsPos := by dsimp [Layer.rows]; omega

/-- Concrete production `Plan` instance for high-arity `K = 1,024` compression
    (`B = 27, H_blk = 65536, M = 1,769,472, K = 1024, τ_1 = 19, τ_2 = 19, R = 256`). -/
def productionSplitPlanK1024 (key₁ key₂ : Key) (J₁ : Mat) : Plan where
  first := { height := 27 * 65536, cols := 1024, width := 19, key := key₁, nJ := 256, J := J₁ }
  blocks := 27
  h := 65536
  t := 19
  inner₂ := key₂
  shape := rfl
  hpos := Nat.zero_lt_succ _
  widthPos := Nat.zero_lt_succ _
  tpos := Nat.zero_lt_succ _
  rowsPos := by dsimp [Layer.rows]; omega

theorem productionSplitPlan_dims (key₁ key₂ : Key) (J₁ : Mat) :
    (productionSplitPlanK256 key₁ key₂ J₁).first.height = 2097152 ∧
    (productionSplitPlanK256 key₁ key₂ J₁).t = 18 ∧
    (productionSplitPlanK1024 key₁ key₂ J₁).first.height = 1769472 ∧
    (productionSplitPlanK1024 key₁ key₂ J₁).t = 19 :=
  ⟨rfl, rfl, rfl, rfl⟩

/-- Unit-difference challenge perturbation at `(a, 0)` that stays strictly inside `[-127, 127]`:
    steps by `+1` whenever `β a 0 < 127`, and by `-1` at the upper boundary `β a 0 = 127`! -/
def signedUnitStep (β : Mat) (a : Nat) : Mat :=
  fun r c =>
    if r = a ∧ c = 0 then
      if β a 0 < 127 then β a 0 + 1 else β a 0 - 1
    else β r c

theorem signedUnitStep_valid {cols t : Nat} {β : Mat} (hβ : ValidAlpha cols t β) (a : Nat) :
    ValidAlpha cols t (signedUnitStep β a) := by
  intro r hr c hc
  unfold signedUnitStep
  have h0 := hβ r hr c hc
  by_cases hrc : r = a ∧ c = 0
  · obtain ⟨rfl, rfl⟩ := hrc
    simp only [and_self, ↓reduceIte]
    split <;> omega
  · simp only [hrc, ↓reduceIte]; exact h0

/-- Constructive producer building a `Plan.GeneralFork` directly from any short witness `W` and
    valid challenge matrices `α, β` (including at the boundary `β a 0 = 127`, where `signedUnitStep`
    steps by `-1`), proving `Plan.GeneralFork` is inhabited on every valid challenge! -/
def Plan.mkHonestGeneralFork (p : Plan) {b deltaMax : Nat} (hdMax : 1 ≤ deltaMax)
    (W α β : Mat) (hw : Short p.first.height p.first.cols b W)
    (ha : ValidAlpha p.first.cols p.first.width α)
    (hb : ValidAlpha p.second.cols p.t β) :
    p.GeneralFork b deltaMax (p.first.observe W) α where
  U := p.second.observe (p.w₃ W α)
  β := β
  X := p.z₃ W α β
  jStar := fun _ => 0
  βFork := fun a => signedUnitStep β a
  Y := fun a => p.z₃ W α (signedUnitStep β a)
  jStar_lt := fun _ _ => p.tpos
  same_other := fun a _ c _ hca => by
    unfold signedUnitStep; simp [hca]
  delta_ne_zero := fun a _ => by
    unfold signedUnitStep; simp only [and_self, ↓reduceIte]; split <;> omega
  delta_bnd := fun a _ => by
    unfold signedUnitStep; simp only [and_self, ↓reduceIte]; split <;> omega
  delta_coprime := fun a _ => by
    have habs : (signedUnitStep β a a 0 - β a 0).natAbs = 1 := by
      unfold signedUnitStep; simp only [and_self, ↓reduceIte]; split <;> omega
    rw [habs]; exact Nat.gcd_one_left p.inner₂.q
  base := p.complete_core hw ha hb
  more := fun a _ => p.complete_core hw ha (signedUnitStep_valid hb a)

/-- Explicit elimination lemma projecting all fields of `Plan.GeneralFork` (`jStar`, `jStar_lt`,
    `same_other`, `delta_ne_zero`, `delta_bnd`, `delta_coprime`, `p.tpos`). -/
theorem Plan.GeneralFork.delta_unit_props {p : Plan} {b deltaMax : Nat} {T α : Mat}
    (f : p.GeneralFork b deltaMax T α) (a : Nat) (ha : a < p.second.cols) :
    0 < p.t ∧
    f.jStar a < p.t ∧
    (∀ c, c < p.second.cols → c ≠ a → f.βFork a c (f.jStar a) = f.β c (f.jStar a)) ∧
    f.βFork a a (f.jStar a) - f.β a (f.jStar a) ≠ 0 ∧
    (f.βFork a a (f.jStar a) - f.β a (f.jStar a)).natAbs ≤ deltaMax ∧
    Nat.gcd (f.βFork a a (f.jStar a) - f.β a (f.jStar a)).natAbs p.inner₂.q = 1 :=
  ⟨p.tpos, f.jStar_lt a ha, f.same_other a ha, f.delta_ne_zero a ha,
   f.delta_bnd a ha, f.delta_coprime a ha⟩

/-- **`Bin_1` Layer Denominator-Reset Dichotomy (`layer_bin1_denom_reset`)**:
    Closes `P1-1`: for any `GeneralRowFork F` on a layer `l` whose first `R` exact projection rows
    (`R ≤ l.nJ`) carry a projection matrix `J_blk` with `(V1)` norm bound
    `sq R (fun r => T a (l.key.rows + r)) ≤ bProj^2` (`a < l.cols`) and no-wrap margin
    `2 * deltaMax * bProj + 2 * (2 * b) < l.key.q`:
    **EITHER** every column's canonical denominator is reset to `F.denom a = 1` (so
    `fork_extract_cleared` extracts an exact integer opening `W` of `T`!),
    **OR** `J_blk` hits the explicit `Bin_1` fractional-clearing bad event (whose count over all
    `4^{R * l.height}` `Bin_1` matrices is bounded by `l.cols * 2^{2 R h - R}`, `Frac ≤ l.cols / 2^R`
    by `shared_block_bin1_union_bound`!). -/
theorem layer_bin1_denom_reset {l : Layer} {T α X : Mat} {b deltaMax R : Nat} {bProj : Int}
    (hq3 : 3 ≤ l.key.q) (hOdd : l.key.q % 2 = 1) (hdMax : 1 ≤ deltaMax)
    (hR : R ≤ l.nJ) (hbProj : 0 ≤ bProj)
    (hProjMargin : 2 * (deltaMax : Int) * bProj + 2 * (2 * (b : Int)) < (l.key.q : Int))
    (hSafe : 2 * deltaMax * (2 * b) + 2 * b < l.key.q)
    (hV1 : ∀ a, a < l.cols → sq R (fun r => T a (l.key.rows + r)) ≤ bProj * bProj)
    (F : GeneralRowFork l T α X b deltaMax) :
    (Short l.height l.cols (2 * b) (recoverCentered l F) ∧
     (∀ a, a < l.cols → ∀ i, i < l.height → F.wBar a i = F.delta a * recoverCentered l F a i) ∧
     Extracted l T (recoverCentered l F)) ∨
    (∃ a, a < l.cols ∧ 2 ≤ F.denom a ∧
      sq R (fun r => ctrMod l.key.q (ip l.height (l.J r) (recoverCentered l F a))) ≤ bProj * bProj) := by
  by_cases hAll1 : ∀ a, a < l.cols → F.denom a = 1
  · exact Or.inl (fork_extract_cleared hq3 hOdd hdMax hSafe F hAll1)
  · right
    obtain ⟨a, ha_not⟩ := Classical.not_forall.mp hAll1
    obtain ⟨ha, hne1⟩ := Classical.not_imp.mp ha_not
    have hrel := general_fork_difference_relations F a ha
    have hδ_ne : F.delta a ≠ 0 := F.delta_ne_zero a ha
    have hδ_cop : Nat.gcd (F.delta a).natAbs l.key.q = 1 := F.delta_coprime a ha
    let wPos : Vec := fun i => if 0 ≤ F.delta a then F.wBar a i else -F.wBar a i
    have hg_dvd : vecGcd l.height wPos (F.delta a).natAbs ∣ (F.delta a).natAbs :=
      vecGcd_dvd_acc_split l.height wPos (F.delta a).natAbs
    have hg_pos : 0 < vecGcd l.height wPos (F.delta a).natAbs :=
      Nat.pos_of_dvd_of_pos hg_dvd (Int.natAbs_pos.mpr hδ_ne)
    have hg_le : vecGcd l.height wPos (F.delta a).natAbs ≤ (F.delta a).natAbs :=
      Nat.le_of_dvd (Int.natAbs_pos.mpr hδ_ne) hg_dvd
    have hd_pos : 1 ≤ F.denom a := Nat.div_pos hg_le hg_pos
    have hd2 : 2 ≤ F.denom a := by omega
    refine ⟨a, ha, hd2, ?_⟩
    -- Show `ctrMod q (ip h (l.J r) (recoverCentered l F a)) = T a (l.key.rows + r)` for all `r < R`!
    have hrow_eq : ∀ r, r < R →
        ctrMod l.key.q (ip l.height (l.J r) (recoverCentered l F a)) = T a (l.key.rows + r) := by
      intro r hr
      have hrJ : r < l.nJ := Nat.lt_of_lt_of_le hr hR
      have hexact := hrel.2.2 r hrJ
      -- Multiply `ip h (l.J r) (recoverCentered l F a)` by `F.delta a` mod `q`:
      obtain ⟨m1, hm1⟩ := modInv_mul_dvd_sub_one (F.delta a) l.key.q hδ_cop
      have hcoord_dvd : ∀ i, (l.key.q : Int) ∣ (F.delta a * recoverCentered l F a i - F.wBar a i) := by
        intro i
        unfold recoverCentered extractCenteredLift
        obtain ⟨mc, hmc⟩ := ctrMod_dvd_sub l.key.q (modInv (F.delta a) l.key.q * F.wBar a i)
        refine ⟨F.delta a * mc + m1 * F.wBar a i, ?_⟩
        have h1 : F.delta a * modInv (F.delta a) l.key.q - 1 = (l.key.q : Int) * m1 := hm1
        have h2 : ctrMod l.key.q (modInv (F.delta a) l.key.q * F.wBar a i) -
            modInv (F.delta a) l.key.q * F.wBar a i = (l.key.q : Int) * mc := hmc
        calc F.delta a * ctrMod l.key.q (modInv (F.delta a) l.key.q * F.wBar a i) - F.wBar a i
            = F.delta a * (ctrMod l.key.q (modInv (F.delta a) l.key.q * F.wBar a i) -
                           modInv (F.delta a) l.key.q * F.wBar a i) +
              (F.delta a * modInv (F.delta a) l.key.q - 1) * F.wBar a i := by grind only
          _ = F.delta a * ((l.key.q : Int) * mc) + ((l.key.q : Int) * m1) * F.wBar a i := by rw [h2, h1]
          _ = (l.key.q : Int) * (F.delta a * mc + m1 * F.wBar a i) := by grind only
      have hip_dvd : (l.key.q : Int) ∣
          (F.delta a * ip l.height (l.J r) (recoverCentered l F a) - ip l.height (l.J r) (F.wBar a)) := by
        have hsum_dvd : ∀ m, (l.key.q : Int) ∣
            sumR m (fun i => l.J r i * (F.delta a * recoverCentered l F a i - F.wBar a i)) := by
          intro m; induction m with
          | zero => exact ⟨0, by simp [sumR]⟩
          | succ m ihm =>
            simp only [sumR]
            exact Int.dvd_add ihm (Int.dvd_mul_of_dvd_right (hcoord_dvd m))
        have hlin : F.delta a * ip l.height (l.J r) (recoverCentered l F a) - ip l.height (l.J r) (F.wBar a) =
            sumR l.height (fun i => l.J r i * (F.delta a * recoverCentered l F a i - F.wBar a i)) := by
          unfold ip
          rw [← sumR_mul_left_ext, ← sumR_sub_ext]
          apply sumR_congr_ext; intro i _; grind only
        rw [hlin]; exact hsum_dvd l.height
      rw [hexact, ← Int.mul_sub] at hip_dvd
      obtain ⟨kd, hkd⟩ := hip_dvd
      let Xd := ip l.height (l.J r) (recoverCentered l F a) - T a (l.key.rows + r)
      have hXd_dvd : (l.key.q : Int) ∣ Xd := by
        refine ⟨modInv (F.delta a) l.key.q * kd - m1 * Xd, ?_⟩
        have hdi : F.delta a * modInv (F.delta a) l.key.q = 1 + (l.key.q : Int) * m1 := by omega
        have hkd' : F.delta a * Xd = (l.key.q : Int) * kd := hkd
        calc Xd = (F.delta a * modInv (F.delta a) l.key.q - (l.key.q : Int) * m1) * Xd := by rw [hdi]; simp
          _ = modInv (F.delta a) l.key.q * (F.delta a * Xd) - (l.key.q : Int) * (m1 * Xd) := by grind only
          _ = modInv (F.delta a) l.key.q * ((l.key.q : Int) * kd) - (l.key.q : Int) * (m1 * Xd) := by rw [hkd']
          _ = (l.key.q : Int) * (modInv (F.delta a) l.key.q * kd - m1 * Xd) := by grind only
      obtain ⟨mc2, hmc2⟩ := ctrMod_dvd_sub l.key.q (ip l.height (l.J r) (recoverCentered l F a))
      have hsub_dvd : (l.key.q : Int) ∣
          (ctrMod l.key.q (ip l.height (l.J r) (recoverCentered l F a)) - T a (l.key.rows + r)) := by
        obtain ⟨tx, htx⟩ := hXd_dvd
        refine ⟨mc2 + tx, ?_⟩
        dsimp only [Xd] at htx
        rw [Int.mul_add]
        omega
      -- Bound `|T a (l.key.rows + r)| ≤ bProj < q / 2` from `hV1 a ha`:
      have hT_sq := Int.le_trans (coord_sq_le_sq R (fun r' => T a (l.key.rows + r')) r hr) (hV1 a ha)
      have hT_abs := abs_le_of_sq_le _ bProj hbProj hT_sq
      have h2T : -(l.key.q : Int) < 2 * T a (l.key.rows + r) ∧ 2 * T a (l.key.rows + r) < (l.key.q : Int) := by
        have hbp_le : 2 * bProj ≤ 2 * (deltaMax : Int) * bProj := by
          have hd1 : (1 : Int) ≤ (deltaMax : Int) := by omega
          have h1 := Int.mul_le_mul_of_nonneg_right hd1 hbProj
          have h2 : (1 : Int) * bProj = bProj := Int.one_mul bProj
          rw [h2] at h1
          have h3 := Int.mul_le_mul_of_nonneg_left h1 (by decide : (0 : Int) ≤ 2)
          have h4 : 2 * ((deltaMax : Int) * bProj) = 2 * (deltaMax : Int) * bProj := by ac_rfl
          rw [h4] at h3
          exact h3
        omega
      exact ctrMod_eq_of_dvd_sub l.key.q _ _ (by omega)
        (ctrMod_two_mul_abs_lt l.key.q _ hq3 hOdd) h2T hsub_dvd
    have hsq_eq : sq R (fun r => ctrMod l.key.q (ip l.height (l.J r) (recoverCentered l F a))) =
        sq R (fun r => T a (l.key.rows + r)) :=
      sumR_congr_ext R _ _ (fun r hr => by dsimp only; rw [hrow_eq r hr])
    rw [hsq_eq]
    exact hV1 a ha

private theorem dvd_vecGcd_split : ∀ (m : Nat) (v : Vec) (acc k : Nat),
    k ∣ acc → (∀ i, i < m → k ∣ (v i).natAbs) → k ∣ vecGcd m v acc
  | 0, _, _, _, hacc, _ => hacc
  | m + 1, v, acc, k, hacc, hcoord =>
    Nat.dvd_gcd (dvd_vecGcd_split m v acc k hacc (fun i hi => hcoord i (by omega)))
      (hcoord m (by omega))

private theorem denom_eq_one_of_exact_mul {M : Nat} {δ : Int} {wb wStar : Vec}
    (hδ_ne : δ ≠ 0) (hex : ∀ i, i < M → wb i = δ * wStar i) :
    (canonicalReducedWitness M δ wb).1 = 1 := by
  dsimp only [canonicalReducedWitness]
  let wPos : Vec := fun i => if 0 ≤ δ then wb i else -wb i
  have hdvd_all : ∀ i, i < M → δ.natAbs ∣ (wPos i).natAbs := by
    intro i hi
    dsimp only [wPos]
    by_cases hds : 0 ≤ δ
    · simp only [hds, ↓reduceIte, hex i hi, Int.natAbs_mul]; exact Nat.dvd_mul_right _ _
    · simp only [hds, ↓reduceIte, hex i hi, Int.natAbs_neg, Int.natAbs_mul]; exact Nat.dvd_mul_right _ _
  have h1 : δ.natAbs ∣ vecGcd M wPos δ.natAbs :=
    dvd_vecGcd_split M wPos δ.natAbs δ.natAbs (Nat.dvd_refl _) hdvd_all
  have h2 : vecGcd M wPos δ.natAbs ∣ δ.natAbs :=
    vecGcd_dvd_acc_split M wPos δ.natAbs
  have heq : vecGcd M wPos δ.natAbs = δ.natAbs := Nat.dvd_antisymm h2 h1
  rw [heq]
  exact Nat.div_self (Int.natAbs_pos.mpr hδ_ne)

/-- **Probabilistic Two-Hop Extraction Without External `hDenom = 1` Assumptions
    (`Plan.extract_two_hops_or_bad_bin1`)**:
    Composes `Plan.extract_two_hops_general` with `layer_bin1_denom_reset` at both hops so NO
    unjustified `hDenom = 1` hypothesis is assumed: either `W := recoverCentered p.first F1` is an
    exact short integer witness opening `T`, OR one of the two layers' `Bin_1` projections hit its
    explicit fractional-clearing bad event (bounded by `cols / 2^R` via `shared_block_bin1_union_bound`!). -/
theorem Plan.extract_two_hops_or_bad_bin1 {p : Plan} {b deltaMax R1 R2 : Nat} {bProj1 bProj2 : Int}
    {T α : Mat}
    (hq3_1 : 3 ≤ p.first.key.q) (hOdd_1 : p.first.key.q % 2 = 1)
    (hq3_2 : 3 ≤ p.inner₂.q) (hOdd_2 : p.inner₂.q % 2 = 1)
    (hdMax : 1 ≤ deltaMax)
    (hR1 : R1 ≤ p.first.nJ) (hR2 : R2 ≤ p.second.nJ)
    (hbProj1 : 0 ≤ bProj1) (hbProj2 : 0 ≤ bProj2)
    (hMargin2 : 2 * (deltaMax : Int) * bProj2 + 2 * (2 * (p.b₃ b : Int)) < (p.inner₂.q : Int))
    (hMargin1 : 2 * (deltaMax : Int) * bProj1 + 2 * (2 * ((2 * p.b₃ b : Nat) : Int)) < (p.first.key.q : Int))
    (hSafe2 : 2 * deltaMax * (2 * p.b₃ b) + 2 * p.b₃ b < p.inner₂.q)
    (hSafe1 : 2 * deltaMax * (2 * (2 * p.b₃ b)) + 2 * (2 * p.b₃ b) < p.first.key.q)
    (f : p.GeneralFork b deltaMax T α)
    (hV1_f : ∀ c, c < p.second.cols → sq R2 (fun r => f.U c (p.inner₂.rows + r)) ≤ bProj2 * bProj2)
    (jStar1 : Nat → Nat) (αFork : Nat → Mat)
    (hj1 : ∀ a, a < p.first.cols → jStar1 a < p.first.width)
    (hOther1 : ∀ a, a < p.first.cols → ∀ c, c < p.first.cols → c ≠ a →
      αFork a c (jStar1 a) = α c (jStar1 a))
    (hNe1 : ∀ a, a < p.first.cols → αFork a a (jStar1 a) - α a (jStar1 a) ≠ 0)
    (hBnd1 : ∀ a, a < p.first.cols → (αFork a a (jStar1 a) - α a (jStar1 a)).natAbs ≤ deltaMax)
    (hCop1 : ∀ a, a < p.first.cols →
      Nat.gcd (αFork a a (jStar1 a) - α a (jStar1 a)).natAbs p.first.key.q = 1)
    (g : ∀ a, a < p.first.cols → p.GeneralFork b deltaMax T (αFork a))
    (hV1_g : ∀ a (ha : a < p.first.cols) c, c < p.second.cols →
      sq R2 (fun r => (g a ha).U c (p.inner₂.rows + r)) ≤ bProj2 * bProj2)
    (hV1_1 : ∀ a, a < p.first.cols → sq R1 (fun r => T a (p.first.key.rows + r)) ≤ bProj1 * bProj1) :
    (∃ (hD2_f : ∀ c, c < p.second.cols → f.toLayerFork.denom c = 1)
       (hD2_g : ∀ a (ha : a < p.first.cols) c, c < p.second.cols → (g a ha).toLayerFork.denom c = 1),
       let F1 : GeneralRowFork p.first T α f.mid (2 * p.b₃ b) deltaMax :=
         { jStar := jStar1
           αFork := αFork
           Y := fun a => if ha : a < p.first.cols then (g a ha).mid else f.mid
           jStar_lt := hj1
           same_other := hOther1
           delta_ne_zero := hNe1
           delta_bnd := hBnd1
           delta_coprime := hCop1
           base := f.open_mid hq3_2 hOdd_2 hdMax hSafe2 hD2_f
           more := fun a ha => by
             simp only [ha, ↓reduceDIte]
             exact (g a ha).open_mid hq3_2 hOdd_2 hdMax hSafe2 (hD2_g a ha) }
       Short p.first.height p.first.cols (2 * (2 * p.b₃ b)) (recoverCentered p.first F1) ∧
       Extracted p.first T (recoverCentered p.first F1)) ∨
    (∃ c, c < p.second.cols ∧ 2 ≤ f.toLayerFork.denom c ∧
      sq R2 (fun r => ctrMod p.inner₂.q (ip p.second.height (p.second.J r)
        (recoverCentered p.second f.toLayerFork c))) ≤ bProj2 * bProj2) ∨
    (∃ (a : Nat) (ha : a < p.first.cols) (c : Nat), c < p.second.cols ∧ 2 ≤ (g a ha).toLayerFork.denom c ∧
      sq R2 (fun r => ctrMod p.inner₂.q (ip p.second.height (p.second.J r)
        (recoverCentered p.second (g a ha).toLayerFork c))) ≤ bProj2 * bProj2) ∨
    (∃ (hD2_f : ∀ c, c < p.second.cols → f.toLayerFork.denom c = 1)
       (hD2_g : ∀ a (ha : a < p.first.cols) c, c < p.second.cols → (g a ha).toLayerFork.denom c = 1),
       let F1 : GeneralRowFork p.first T α f.mid (2 * p.b₃ b) deltaMax :=
         { jStar := jStar1
           αFork := αFork
           Y := fun a => if ha : a < p.first.cols then (g a ha).mid else f.mid
           jStar_lt := hj1
           same_other := hOther1
           delta_ne_zero := hNe1
           delta_bnd := hBnd1
           delta_coprime := hCop1
           base := f.open_mid hq3_2 hOdd_2 hdMax hSafe2 hD2_f
           more := fun a ha => by
             simp only [ha, ↓reduceDIte]
             exact (g a ha).open_mid hq3_2 hOdd_2 hdMax hSafe2 (hD2_g a ha) }
       ∃ a, a < p.first.cols ∧ 2 ≤ F1.denom a ∧
         sq R1 (fun r => ctrMod p.first.key.q (ip p.first.height (p.first.J r)
           (recoverCentered p.first F1 a))) ≤ bProj1 * bProj1) := by
  by_cases hD2_f : ∀ c, c < p.second.cols → f.toLayerFork.denom c = 1
  · by_cases hD2_g : ∀ a (ha : a < p.first.cols) c, c < p.second.cols →
        (g a ha).toLayerFork.denom c = 1
    · let F1 : GeneralRowFork p.first T α f.mid (2 * p.b₃ b) deltaMax :=
        { jStar := jStar1
          αFork := αFork
          Y := fun a => if ha : a < p.first.cols then (g a ha).mid else f.mid
          jStar_lt := hj1
          same_other := hOther1
          delta_ne_zero := hNe1
          delta_bnd := hBnd1
          delta_coprime := hCop1
          base := f.open_mid hq3_2 hOdd_2 hdMax hSafe2 hD2_f
          more := fun a ha => by
            simp only [ha, ↓reduceDIte]
            exact (g a ha).open_mid hq3_2 hOdd_2 hdMax hSafe2 (hD2_g a ha) }
      rcases layer_bin1_denom_reset hq3_1 hOdd_1 hdMax hR1 hbProj1 hMargin1 hSafe1 hV1_1 F1 with
        ⟨hShort1, _, hExt1⟩ | hBad1
      · exact Or.inl ⟨hD2_f, hD2_g, hShort1, hExt1⟩
      · exact Or.inr (Or.inr (Or.inr ⟨hD2_f, hD2_g, hBad1⟩))
    · obtain ⟨a, ha_not⟩ := Classical.not_forall.mp hD2_g
      obtain ⟨ha, hc_not⟩ := Classical.not_forall.mp ha_not
      rcases layer_bin1_denom_reset hq3_2 hOdd_2 hdMax hR2 hbProj2 hMargin2 hSafe2
        (hV1_g a ha) (g a ha).toLayerFork with ⟨_, hExEq, _⟩ | ⟨c, hc, hd2, hSq⟩
      · exfalso
        exact hc_not (fun c hc => denom_eq_one_of_exact_mul
          ((g a ha).toLayerFork.delta_ne_zero c hc) (hExEq c hc))
      · exact Or.inr (Or.inr (Or.inl ⟨a, ha, c, hc, hd2, hSq⟩))
  · rcases layer_bin1_denom_reset hq3_2 hOdd_2 hdMax hR2 hbProj2 hMargin2 hSafe2
      hV1_f f.toLayerFork with ⟨_, hExEq, _⟩ | ⟨c, hc, hd2, hSq⟩
    · exfalso
      exact hD2_f (fun c hc => denom_eq_one_of_exact_mul
        (f.toLayerFork.delta_ne_zero c hc) (hExEq c hc))
    · exact Or.inr (Or.inl ⟨c, hc, hd2, hSq⟩)

/-- **`O(blocks)` Shared-Block Hop-2 Extraction (`sharedBlock_hop2_extract_or_bad_bin1`)**:
    Extracts an exact integer opening across `B * τ_1` reshaped vertical slices on
    `sharedBlockLayer B h τ_1 τ_2 R nEval key J_blk E_blk` (whose committed table size
    `(B * τ_1) * (key.rows + R + nEval)` is strictly **`O(B)` linear in `B`**, with zero `O(B^2)`
    cross-block restriction rows!) and simultaneously reconstructs any Kronecker terminal functional
    `⟨e ⊗ E_blk k, Z_1_j⟩` via `kronecker_block_functional` unless `J_blk` hits the `(B * τ_1) / 2^R`
    `Bin_1` fractional-clearing event! -/
theorem sharedBlock_hop2_extract_or_bad_bin1
    (B h τ1 τ2 R nEval b deltaMax : Nat) (bProj : Int)
    (key : Key) (J_blk E_blk T α X : Mat)
    (hq3 : 3 ≤ key.q) (hOdd : key.q % 2 = 1) (hh : 0 < h) (hdMax : 1 ≤ deltaMax)
    (hbProj : 0 ≤ bProj)
    (hProjMargin : 2 * (deltaMax : Int) * bProj + 2 * (2 * (b : Int)) < (key.q : Int))
    (hSafe : 2 * deltaMax * (2 * b) + 2 * b < key.q)
    (hV1 : ∀ c, c < B * τ1 →
      sq R (fun r => T c (key.rows + r)) ≤ bProj * bProj)
    (F : GeneralRowFork (sharedBlockLayer B h τ1 τ2 R nEval key J_blk E_blk) T α X b deltaMax) :
    let l := sharedBlockLayer B h τ1 τ2 R nEval key J_blk E_blk
    let W_slices := recoverCentered l F
    let Z1 := joinBlocks h τ1 W_slices
    (l.cols * l.rows = B * (τ1 * (key.rows + R + nEval)) ∧
     Short (B * h) τ1 (2 * b) Z1 ∧
     Extracted l T W_slices ∧
     ∀ (k : Nat) (_hk : k < nEval) (e : Vec) (j : Nat) (_hj : j < τ1),
       ip (B * h) (fun idx => e (idx / h) * E_blk k (idx % h)) (Z1 j) =
         sumR B (fun blk => e blk * T (τ1 * blk + j) (key.rows + R + k))) ∨
    (∃ c, c < B * τ1 ∧ 2 ≤ F.denom c ∧
      sq R (fun r => ctrMod key.q (ip h (J_blk r) (recoverCentered l F c))) ≤ bProj * bProj) := by
  intro l W_slices Z1
  have hR_le : R ≤ l.nJ := by dsimp [l, sharedBlockLayer]; omega
  rcases layer_bin1_denom_reset (l := l) (R := R) (bProj := bProj)
      hq3 hOdd hdMax hR_le hbProj hProjMargin hSafe hV1 F with
    ⟨hShortSlices, _, hExtSlices⟩ | ⟨c, hc, hd2, hSq⟩
  · left
    refine ⟨sharedBlockLayer_table_entries B h τ1 τ2 R nEval key J_blk E_blk,
      short_join hh hShortSlices, hExtSlices, ?_⟩
    intro k hk e j hj
    rw [kronecker_block_functional B h τ1 j hj e (E_blk k) Z1]
    simp only [hh, ↓reduceIte]
    apply sumR_congr_ext; intro blk hblk
    congr 1
    have hip_eq : ip h (E_blk k) (reshape h τ1 Z1 (τ1 * blk + j)) =
        ip h (E_blk k) (W_slices (τ1 * blk + j)) := by
      have hτ1_pos : 0 < τ1 := by omega
      unfold ip
      apply sumR_congr_ext; intro i hi
      rw [unflatten hτ1_pos h blk j i hj Z1]
      dsimp only [Z1]
      rw [rejoin hh τ1 blk j i hi W_slices]
    rw [hip_eq]
    have hc_lt : τ1 * blk + j < l.cols := by
      dsimp [l, sharedBlockLayer]; exact block_index blk j hblk hj
    have hr_lt : key.rows + (R + k) < l.rows := by
      dsimp [l, sharedBlockLayer, Layer.rows]; omega
    have hobs := hExtSlices (τ1 * blk + j) hc_lt (key.rows + (R + k)) hr_lt
    have hnot1 : ¬ (key.rows + (R + k) < key.rows) := by omega
    have hnot2 : ¬ (R + k < R) := by omega
    dsimp [l, sharedBlockLayer, Layer.observe, Layer.reduce, Layer.form] at hobs
    simp only [hnot1, hnot2, ↓reduceIte, Nat.add_sub_cancel_left] at hobs
    rw [← Nat.add_assoc] at hobs
    exact hobs
  · right
    refine ⟨c, hc, hd2, ?_⟩
    have hJ_eq : sq R (fun r => ctrMod key.q (ip h (J_blk r) (recoverCentered l F c))) =
        sq R (fun r => ctrMod l.key.q (ip l.height (l.J r) (recoverCentered l F c))) := by
      unfold sq
      apply sumR_congr_ext; intro r hr
      dsimp [l, sharedBlockLayer]
      simp only [hr, ↓reduceIte]
    rw [hJ_eq]; exact hSq

end Spliff.Split
