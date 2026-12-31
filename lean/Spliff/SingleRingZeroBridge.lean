import Spliff.P60
import Spliff.InteractiveRewinding
import Spliff.LeafSumcheck

/-!
# PM60 and shared-block Gram folding

* `Replay` describes CPU, CUDA, Metal and Vulkan panel arithmetic with 256 signed mask rows
  and a single signed fold. The shared PM60 experiments below have their
  own projection counts. The folded receipt uses 768 rows of the
  three-factor tensor in `Spliff.ConfidenceTheorems`.
* `Shared.verify` uses explicit Y, G and Z. The same A, J and challenge
  appear in every block. Theorem 3′ includes resampling, key averaging
  and output checks. The unmasked experiment has no privacy claim.
* `PM.verify` is a separate public-coin construction. It commits to a
  mask and a witness and to two coefficients of their homogeneous cone
  energy before e. The wire then carries the scalar opening, quadratic
  rounds, block observations, digit observations and one Schnorr reply.
  A function of later coins represents the prover strategy, not a
  message containing all continuations.
* `PM.AcceptTree` specifies the rewinds. It requires all three e values,
  more accepting paths than the degree-two sumcheck error count, and
  coordinate openings of both balanced planes. It makes no claim about
  the cost of obtaining such a tree from a single successful receipt.
* `PM.HV` treats accepted box draws. The concrete remaining security
  term is the hiding advantage of a pair of padded commitments. The
  reduction exposes even the continuation strategy after the e draw.

The four-plane mixed-response range lemma concerns the historical
PM60V01 construction. The two balanced planes in `PM.verify` belong to
that public-coin experiment. Standalone SPLF60 v2 B4 uses a single
signed Z digit per challenge.
-/

namespace Spliff.SingleRingZeroBridge

open PositiveConeGram.Gates PositiveConeGram.SchwartzZippel PositiveConeGram.Extraction
open PositiveConeGram.SecurityReduction PositiveConeGram.GameExtractor PositiveConeGram.TopLevel
open Spliff.PaperProofs Spliff.InteractiveRewinding Lean.Grind

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1600000

-- Legacy (non-module) imports don't support 'import all'. Resolve the
-- existing local lemmas by their full names without exporting aliases.
local macro:max "rewind% " n:ident : term =>
  pure (Lean.mkIdentFrom n (Lean.mkPrivateNameCore `Spliff.InteractiveRewinding
    (`Spliff.InteractiveRewinding ++ n.getId)))

namespace Replay

/-- The packed CUDA and Metal folds store an accepted byte minus 127 in eight
planes. The last plane has weight −128. -/
theorem signed_planes (byte : Fin 255) :
    let a : Int := byte.val - 127
    let x := a % 256
    x%2 + 2*(x/2%2) + 4*(x/4%2) + 8*(x/8%2) + 16*(x/16%2) +
      32*(x/32%2) + 64*(x/64%2) - 128*(x/128%2) = a := by
  dsimp only
  have := byte.isLt
  omega

/-- Per-bit identity behind the packed projection. The positive and negative
masks are the two halves of the `spliff/bin1` stream at index zero. -/
theorem signed_mask (w pos neg : Bool) :
    (((w ^^ neg) && (pos ^^ neg)).toNat : Int) - (neg && (pos ^^ neg)).toNat =
      (w.toNat : Int) * ((pos.toNat : Int) - neg.toNat) := by
  cases w <;> cases pos <;> cases neg <;> decide

/-- The low bit of the first `spliff/beta` byte at the panel index.
The first panel always has positive sign. -/
def beta (panel : Nat) (odd : Bool) : Int :=
  if panel = 0 ∨ odd = false then 1 else -1

/-- One coordinate across the packed columns of a table. Each column uses
its panel's sign and an accepted XOF byte (255 is rejected). The session
checks the column count before accumulating signed 32-bit results. -/
theorem fold_i32 (cols : Nat) (panel : Nat → Nat) (odd : Nat → Bool)
    (byte : Nat → Fin 255) (w : Nat → Bool) (fit : cols ≤ (2^31 - 1) / 127) :
    (sumR cols fun i => beta (panel i) (odd (panel i)) *
      ((byte i).val - 127 : Int) * (w i).toNat).natAbs ≤ 2^31 - 1 := by
  apply Nat.le_trans (Split.sum_abs (b := 127) ?_) (by omega)
  intro i _
  have := (byte i).isLt
  dsimp only [beta]
  cases w i <;> split <;> simp <;> omega

end Replay

/-! ## PM60 device arithmetic -/

/-- The folded high nibble of a 64-bit word needs at most one subtraction.
The tree dot product uses the same congruence one limb higher. -/
theorem pm60_word_reduction (x : Nat) (hx : x < 2^64) :
    let t := x % 2^60 + x / 2^60 * 399
    (if t ≥ P60 then t - P60 else t) = x % P60 ∧ 2^64 % P60 = 6384 := by
  intro t
  refine ⟨?_, by decide⟩
  have h : x = t + x / 2^60 * P60 := by unfold t P60; omega
  have ht : t < 2 * P60 := by unfold t P60; omega
  conv => rhs; rw [h, Nat.add_mul_mod_self_right]
  split
  · rw [Nat.mod_eq_sub_mod (by omega), Nat.mod_eq_of_lt (by omega)]
  · exact (Nat.mod_eq_of_lt (by omega)).symm

/-- Spectrum evaluation and W0 contraction split each weight at bit 32.
The signed high sum uses arithmetic shift by 28, including for negative
digits. Biasing by P60 gives a nonnegative input to the word reduction. -/
theorem pm60_signed_dot (lo hi : Int) (hl : lo.natAbs ≤ 64 * 2^15 * 2^32)
    (hh : hi.natAbs ≤ 64 * 2^15 * 2^28) :
    let t := lo + (hi % 2^28) * 2^32 + (hi / 2^28) * 399 + P60
    0 ≤ t ∧ t < 2^63 ∧ t % P60 = (lo + hi * 2^32) % P60 := by
  intro t
  refine ⟨by unfold t P60; omega, by unfold t P60; omega, ?_⟩
  apply Int.emod_eq_emod_iff_emod_sub_eq_zero.mpr
  have h : t - (lo + hi * 2^32) = (P60 : Int) * (1 - hi / 2^28) := by
    unfold t P60
    omega
  rw [h, Int.mul_emod_right]

/-- The CUDA tree dot folds the high limb with 6384, then includes
the carry above bit 63 in the next fold at bit 60. -/
theorem pm60_tree_reduction (lo hi : Nat) (hl : lo < 2^64) (hh : hi < 2^64) :
    let x := lo + hi * 6384
    let v := x % 2^64
    let carry := x / 2^64
    let t := v % 2^60 + (v / 2^60 + carry * 16) * 399
    t < 2^64 ∧ t % P60 = (lo + hi * 2^64) % P60 := by
  intro x v carry t
  have split : lo + hi * 2^64 = t + (16 * hi + v / 2^60 + carry * 16) * P60 := by
    unfold t v carry x P60
    omega
  refine ⟨by unfold t v carry x; omega, ?_⟩
  rw [split, Nat.add_mul_mod_self_right]

/-- In the Vulkan wide reduction, the upper 32 bits of the high limb
are multiplied by 6384 before the split at bit 28. The resulting sum
fits one word and can be passed directly to `pm60_word_reduction`. -/
theorem pm60_wide_reduction (lo hi : Nat) (hl : lo < 2^64) (hh : hi < 2^64) :
    let carry := hi / 2^32 * 6384
    let t := lo % 2^60 + lo / 2^60 * 399 + hi % 2^32 * 6384 +
      carry % 2^28 * 2^32 + carry / 2^28 * 399
    t < 2^64 ∧ t % P60 = (lo + hi * 2^64) % P60 := by
  intro carry t
  have split : lo + hi * 2^64 = t + (lo / 2^60 + 16 * hi + carry / 2^28) * P60 := by
    unfold t carry P60
    omega
  refine ⟨by unfold t carry; omega, ?_⟩
  rw [split, Nat.add_mul_mod_self_right]

/-- The prepared key stores both axes in bit-reversed order. Slot j uses
the odd root of the CRT map and frequency i uses a cyclic sixteenth root. -/
def spectrumSlot (j : Fin 8) : Fin 8 :=
  ⟨4 * (j.val % 2) + 2 * (j.val / 2 % 2) + j.val / 4, by omega⟩

def spectrumFrequency (i : Fin 16) : Nat :=
  8 * (i.val % 2) + 4 * (i.val / 2 % 2) + 2 * (i.val / 4 % 2) + i.val / 8

theorem pm60_spectrum_order :
    (List.finRange 8).map (fun j => 2 * (spectrumSlot j).val + 1) = [1,9,5,13,3,11,7,15] ∧
    (List.finRange 16).map spectrumFrequency = [0,8,4,12,2,10,6,14,1,9,5,13,3,11,7,15] ∧
    ∀ j : Fin 8, root (spectrumSlot j) =
      (Fin.ofNat P60 ZETA16 : F) ^ (2 * (spectrumSlot j).val + 1) := by
  exact ⟨by decide +kernel, by decide +kernel, fun j => (odd_roots (spectrumSlot j)).1⟩

/-! ## A common challenge for a stack of blocks

The key and the Bin1 matrix are applied separately to each block. The
affine operator can mix blocks arbitrarily. Its first public row carries
the diagonal test V6, so one linear error event covers V6 and V8.
-/

namespace Shared

structure Game (p : GramParams) where
  B : Nat
  blocks : 0 < B
  height : p.M = 65536
  radius : p.beta0 = 256
  rounds : 1 ≤ p.tau
  N : Nat
  ports : Nat
  L : Mat
  offset : Mat
  O : Mat
  U : Mat
  C : Mat → Nat → Mat
  Y : Mat → Mat → Nat → Mat
  G : Mat → Mat → Mat
  Z : Mat → Mat → Mat → Nat → Mat

def pm60Params : GramParams :=
  { profileB4_M20_K256_Bin1 with
    d := 64, kappa := 20, M := 65536, q := P60, beta0 := 256, bProj := 9216, nProj := 128 }

def pm60Params1024 := { pm60Params with K := 1024, tau := 19 }

theorem pm60Strict1024 : Strict pm60Params1024 := by constructor <;> decide +kernel

theorem pm60Strict : Strict pm60Params := by constructor <;> decide +kernel

def pm60Game (blocks N ports : Nat) (L offset O U : Mat) (C : Mat → Nat → Mat)
    (Y : Mat → Mat → Nat → Mat) (G : Mat → Mat → Mat) (Z : Mat → Mat → Mat → Nat → Mat) :
    Game pm60Params :=
  ⟨blocks+1,Nat.succ_pos _,rfl,rfl,by decide,N,ports,L,offset,O,U,C,Y,G,Z⟩

variable {p : GramParams} {S : List Int} (g : Game p) (A : Mat)

def wide := { p with M := g.B * p.M }
def stack (W : Nat → Mat) : Mat := fun a i => W (i / p.M) a (i % p.M)

@[inline] def globalGame (G : Mat) : InteractiveResamplingGame (wide g) where
  N := g.N
  nPub := g.ports + 1
  L := g.L
  c_col := g.offset
  O r := if r = g.ports then fun i => sumR g.N (fun k => g.L k i) else g.O r
  U a r := if r = g.ports then G a a - sumR g.N (g.offset a) else g.U a r
  commit _ _ _ := 0
  header _ _ := (fun _ _ => 0,G)
  reply _ _ _ _ _ := 0

def block (b : Nat) : InteractiveResamplingGame p where
  N := 0
  nPub := 0
  L _ _ := 0
  c_col _ _ := 0
  O _ _ := 0
  U _ _ := 0
  commit K := g.C K b
  header K J := (g.Y K J b, fun _ _ => 0)
  reply K J α := g.Z K J α b

def tests (G α Z : Mat) : Bool :=
  let u := globalGame g G
  let V := foldedPerColAffineWire (wide g).M p.K g.L g.offset α Z
  allRangeBool p.K (fun a => allRangeBool p.K (fun b => decide (G a b = G b a))) &&
  allRangeBool p.tau (fun j => allRangeBool p.tau (fun k =>
    decide (ip g.N (V j) (V k) =
      sumR p.K (fun a => sumR p.K (fun b => α a j * (G a b * α b k)))))) &&
  allRangeBool u.nPub (fun r => allRangeBool p.tau (fun j =>
    decide (ip (wide g).M (u.O r) (Z j) = sumR p.K (fun a => u.U a r * α a j))))

def verify (J M : Mat) : Bool :=
  allRangeBool g.B (fun b => gameAnchorAcceptBool p (block g b) A J M) &&
    tests g (g.G A J) (matOfCols M) (stack (p := p) (g.Z A J (matOfCols M)))

/-- The rejection branch ensures the fibers are identical in all block
experiments, including when a different block fails. -/
def gated (b : Nat) : InteractiveResamplingGame p :=
  { block g b with
    reply := fun K J α => if (verify g K J (matOfCols α)) then g.Z K J α b else fun _ _ => bCol p + 1 }

theorem gate (s : Strict p) (b : Nat) (hb : b < g.B) (J M : Mat) :
    gameAnchorAcceptBool p (gated g b) A J M = verify g A J M := by
  by_cases yes : verify g A J M
  · have ok := (allRangeBool_eq_true_iff ..).mp (Bool.and_eq_true_iff.mp yes).1 b hb
    rw [yes]
    unfold gameAnchorAcceptBool gated
    dsimp only
    rw [ite_eq_left (show verify g A J (matOfCols (matOfCols M)) from yes)]
    exact ok
  apply Bool.eq_iff_iff.mpr
  refine ⟨fun h => ?_,fun h => False.elim (yes h)⟩
  have v3 := ((checkPerColPublicIoGramBool_eq_true_iff ..).mp h).1.2.2.1 0 g.rounds
  change sq p.M ((gated g b).reply A J (matOfCols M) 0) ≤ _ at v3
  simp only [gated,ite_eq_right (show ¬verify g A J (matOfCols (matOfCols M)) from yes)] at v3
  have le := Int.le_trans (coord_sq_le_sq _ _ 0 (by rw [g.height]; decide)) v3
  have nn := s.col
  simp only [Int.add_mul,Int.mul_add,Int.one_mul,Int.mul_one] at le
  omega

abbrev base := gated g 0

theorem sync (s : Strict p) (b : Nat) (hb : b < g.B) :
    attempts S (gated g b) A = attempts S (base g) A ∧
    complete (gated g b) A = complete (base g) A := by
  have same : gameAnchorAcceptBool p (gated g b) A = gameAnchorAcceptBool p (base g) A := by
    funext J M
    exact (gate g A s b hb J M).trans (gate g A s 0 g.blocks J M).symm
  constructor
  · simp only [attempts,afterAnchor,same]
  · funext c; simp only [complete,accepts,same]

theorem block_checks {J M : Mat} (ok : verify g A J M) (b : Nat) (hb : b < g.B) :
    let α := matOfCols M
    let z := g.Z A J α b
    AcceptV1 p (g.Y A J b) ∧
    (∀ j, j < p.tau → sq p.M (z j) ≤ (p.bAlpha * p.K * 256) * (p.bAlpha * p.K * 256)) ∧
    AcceptV4 p A (g.C A b) α z ∧ AcceptV5 p J (g.Y A J b) α z := by
  have h := (allRangeBool_eq_true_iff ..).mp (Bool.and_eq_true_iff.mp ok).1 b hb
  obtain ⟨v1,_,v3,v4,v5,_⟩ := ((checkPerColPublicIoGramBool_eq_true_iff ..).mp h).1
  unfold AcceptV3 bCol at v3
  rw [g.radius] at v3
  exact ⟨v1,v3,v4,v5⟩


private theorem contracts {g : InteractiveResamplingGame p} {G W : Mat} {t : Transcript}
    (sym : IsSymm p.K G)
    (quad : AcceptPerColV7 p g.N g.L g.c_col G (matOfCols t.M) t.Z)
    (lin : AcceptV8 p g.nPub g.O g.U (matOfCols t.M) t.Z)
    (ok : ∀ j, j < p.tau → ∀ i, i < p.M → t.Z j i = sumR p.K (fun a => W a i * t.M j a)) :
    let D := gramError g W G
    IsSymm p.K D ∧
    (∀ j, j < p.tau → ∀ k, k < p.tau → quadForm p.K D (t.M j) (t.M k) = 0) ∧
    ∀ r, r < g.nPub → ∀ j, j < p.tau → ip p.K (t.M j) (portError g W r) = 0 := by
  have fold (v : Vec) (j : Nat) (hj : j < p.tau) :
      ip p.M v (t.Z j) = sumR p.K (fun a => ip p.M v (W a) * t.M j a) := by
    rw [← (rewind% foldIp) _ _ _ W (t.M j)]
    exact sumR_congr_ext _ _ _ fun i hi => congrArg (v i * ·) (ok j hj i hi)
  refine ⟨?_, ?_, ?_⟩
  · intro a b ha hb
    unfold gramError
    rw [(rewind% ipComm), sym a b ha hb]
  · intro j hj k hk
    let V := wires g W
    let F := foldedPerColAffineWire p.M p.K g.L g.c_col (matOfCols t.M) t.Z
    have ef (l : Nat) (hl : l < p.tau) : F l = fun r => sumR p.K (fun a => V a r * t.M l a) := by
      funext r
      unfold F foldedPerColAffineWire
      rw [fold _ _ hl, ← sumR_add_ext]
      exact sumR_congr_ext _ _ _ fun a _ => (Int.add_mul _ _ _).symm
    have v7 := quad j hj k hk
    change ip g.N (F j) (F k) = _ at v7
    rw [ef j hj, (rewind% ipComm), (rewind% foldIp), ef k hk] at v7
    have bi (a : Nat) : ip g.N (fun r => sumR p.K (fun b => V b r * t.M k b)) (V a) =
        sumR p.K (fun b => ip g.N (V a) (V b) * t.M k b) := by rw [(rewind% ipComm), (rewind% foldIp)]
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
    have v8 := lin r hr j hj
    rw [fold _ j hj] at v8
    rw [(rewind% ipComm)]
    change sumR p.K (fun a => (ip p.M (g.O r) (W a) - g.U a r) * t.M j a) = 0
    simp only [Int.sub_mul, sumR_sub_ext]
    exact Int.sub_eq_zero.mpr v8


def liftW (W : Mat) : Nat → RefPair := fun a => (1,W a)

def Semantic (W : Mat) : Prop :=
  ∀ a, a < p.K →
    (∀ r, r < g.N → let v := ip (wide g).M (g.L r) (W a) + g.offset a r
                    v = 0 ∨ v = 1) ∧
    (∀ r, r < g.ports → ip (wide g).M (g.O r) (W a) = g.U a r)

private theorem semantics (G M Z W : Mat)
    (check : tests g G (matOfCols M) Z)
    (correct : ∀ j, j < p.tau → ∀ i, i < (wide g).M → Z j i = sumR p.K (fun a => W a i * M j a)) :
    Semantic g W ∨ gramTest (globalGame g G) (liftW W) G M ∨
      portTest (globalGame g G) (liftW W) M := by
  let u := globalGame g G
  simp only [tests,Bool.and_eq_true,allRangeBool_eq_true_iff,decide_eq_true_eq] at check
  let t : Transcript := ⟨M,M,Z,fun _ => M,fun _ => Z,fun _ => 0⟩
  obtain ⟨sym,quad,lin⟩ := contracts (g := u) (W := W) (G := G) (t := t)
    (fun a b ha hb => check.1.1 a ha b hb) check.1.2 check.2 correct
  have eq : integralCols (liftW W) = W := by funext a i; simp [integralCols,liftW]
  have intg : Integral (wide g) (liftW W) := by intro a _ i _; rw [eq]; simp [liftW]
  by_cases gram : IsNonzeroMat p.K (gramError u W G)
  · right; left; apply (InteractiveRewinding.gram_iff _ _ _ _).mpr
    exact ⟨intg, by rw [eq]; exact ⟨sym,gram,quad⟩⟩
  by_cases port : ∃ r, r < u.nPub ∧ IsNonzeroVec p.K (portError u W r)
  · right; right; apply (rewind% port_iff _ _ _).mpr
    exact ⟨intg, by rw [eq]; exact ⟨port,lin⟩⟩
  have ports (r a : Nat) (hr : r < u.nPub) (ha : a < p.K) :
      ip (wide g).M (u.O r) (W a) = u.U a r :=
    Int.sub_eq_zero.mp (Classical.byContradiction fun h => port ⟨r,hr,a,ha,h⟩)
  left
  intro a ha
  refine ⟨?_,fun r hr => ?_⟩
  · let v := wires u W a
    have d : ip g.N v v = G a a :=
      Int.sub_eq_zero.mp (Classical.byContradiction fun h => gram ⟨a,ha,a,ha,h⟩)
    apply rewind% sphere v g.N
    rw [d]
    have h := ports g.ports a (Nat.lt_succ_self _) ha
    simp only [u,globalGame,↓reduceIte,ip,← sumR_mul_right_ext] at h
    rw [rewind% swapSum] at h
    change G a a = sumR g.N (fun r => ip (wide g).M (g.L r) (W a) + g.offset a r)
    rw [sumR_add_ext]
    unfold ip
    omega
  · simpa only [u,globalGame,ite_eq_right (Nat.ne_of_lt hr)] using ports r a (Nat.lt_succ_of_lt hr) ha


abbrev Sample := Nat → Nat → Code
def refs (x : Sample) (b : Nat) := columns p (x b)
def sample (c : Coins) : Sample := fun b a =>
  if complete (base g) A c then codeAt (gated g b) A a c else (1,[])

def differ (x y : Sample) : Bool :=
  anyRangeBool g.B fun b => anyRangeBool p.K fun a => decide (x b a ≠ y b a)

def off (x : Sample) (c : Coins) := complete (base g) A c && differ g x (sample g A c)

def W (x : Sample) := fun b => integralCols (refs (p := p) x b)

def fracEvent (x : Sample) (J : Mat) :=
  anyRangeBool g.B fun b => anyFrac p (refs (p := p) x b) J

def consistencyWin (c : Coins) := anyRangeBool g.B fun b =>
  won p A (betaConsUncond p) (consVector (gated g b) A c)

def uniquenessWin (c d : Coins) := anyRangeBool g.B fun b =>
  won p A (betaUniq p) (uniqVector (gated g b) A c d)

def gramEvent (x : Sample) (J M : Mat) :=
  gramTest (globalGame g (g.G A J)) (liftW (stack (p := p) (W (p := p) x))) (g.G A J) M

def portEvent (x : Sample) (J M : Mat) :=
  portTest (globalGame g (g.G A J)) (liftW (stack (p := p) (W (p := p) x))) M

def witness (V : Nat → Mat) :=
  (∀ b, b < g.B → ∀ a, a < p.K →
    InteractiveRewinding.Opens p A (g.C A b a) 1 (V b a) ∧ Short p (V b a)) ∧
  Semantic g (stack (p := p) V)

def success (c : Coins) :=
  let V := W (p := p) (sample g A c)
  let v := stack (p := p) V
  complete (base g) A c &&
    allRangeBool g.B (fun b => witnessCheck (gated g b) A (V b)) &&
    allRangeBool p.K (fun a =>
      allRangeBool g.N (fun r =>
        let u := ip (wide g).M (g.L r) (v a) + g.offset a r
        decide (u = 0 ∨ u = 1)) &&
      allRangeBool g.ports (fun r => decide (ip (wide g).M (g.O r) (v a) = g.U a r)))

theorem success_iff (c : Coins) :
    success g A c ↔ complete (base g) A c ∧ witness g A (W (p := p) (sample g A c)) := by
  simp only [success,witness,Semantic,Bool.and_eq_true,allRangeBool_eq_true_iff,
    decide_eq_true_eq,rewind% check_iff,Witness,gated,block,InteractiveRewinding.Opens,Int.one_mul,and_assoc]
  simp

abbrev dist (S : List Int) := attempts S (base g) A
def advUniq (S : List Int) := (dist g A S).eval fun c => (dist g A S).prob (uniquenessWin g A c)
def advCons (S : List Int) := (dist g A S).prob (consistencyWin g A)
def epsExt (S : List Int) := (dist g A S).prob (success g A)
def eps (S : List Int) := (projections p).eval fun J => (challenges p S).prob (verify g A J)

/-- Second stage of `runUniqWald`. It is entered only after a complete
first attempt, and draws from the complete attempts alone. -/
def afterFirst (S : List Int) (c : Coins) : Experiment Bool :=
  if complete (base g) A c then
    (completeCond S (base g) A).bind fun d => Experiment.pure (uniquenessWin g A c d)
  else
    Experiment.pure false

/-- One attempt, followed by a second one repeated until it completes.
The output is the uniqueness test of `advUniq` on the two attempts. -/
def runUniqWald (S : List Int) : Experiment Bool := (dist g A S).bind (afterFirst g A S)

def advUniqWald (S : List Int) := (runUniqWald g A S).prob id

variable {g A} {c d : Coins}

private theorem realizeBlock (s : Strict p) (hs : ChallengeAlphabet p S)
    (hc : c ∈ (dist g A S).support) (ok : complete (base g) A c) {b : Nat} (hb : b < g.B) :
    Verified (gated g b) A (transcript (gated g b) A c) := by
  apply realized (c := c) hs
  · rw [(sync (S := S) g A s b hb).1]; exact hc
  · rw [(sync (S := S) g A s b hb).2]; exact ok

private theorem collide (s : Strict p) (hs : ChallengeAlphabet p S)
    (hc : c ∈ (dist g A S).support) (hd : d ∈ (dist g A S).support)
    (ok : complete (base g) A c) (diff : off g A (sample g A c) d) :
    uniquenessWin g A c d := by
  obtain ⟨od,ne⟩ := Bool.and_eq_true_iff.mp diff
  obtain ⟨b,hb,e⟩ := (anyRangeBool_eq_true_iff ..).mp ne
  obtain ⟨a,ha,en⟩ := (anyRangeBool_eq_true_iff ..).mp e
  simp only [sample,ok,od,↓reduceIte,decide_eq_true_eq] at en
  obtain ⟨co,ce⟩ := sync (S := S) g A s b hb
  refine (anyRangeBool_eq_true_iff ..).mpr ⟨b,hb,?_⟩
  apply rewind% uniqWins s hs _ _ _ _ ha en
  · rw [co]; exact hc
  · rw [co]; exact hd
  · rw [ce]; exact ok
  · rw [ce]; exact od

private theorem minimizer {α : Type} (f : α → Frac) (l : List α) (a : α) :
    ∃ x, (x = a ∨ x ∈ l) ∧ f x ≤ f a ∧ ∀ y ∈ l, f x ≤ f y := by
  induction l with
  | nil => exact ⟨a,Or.inl rfl,Frac.le_refl _,by simp⟩
  | cons y l ih =>
    obtain ⟨x,hx,le,lt⟩ := ih
    by_cases h : f x ≤ f y
    · exact ⟨x,hx.imp_right (List.mem_cons_of_mem _),le,fun z hz =>
        (List.mem_cons.mp hz).elim (fun e => e.symm ▸ h) (lt z)⟩
    have hl : f y ≤ f x := by rw [Frac.le_def] at h ⊢; omega
    refine ⟨y,.inr (.head _),Frac.le_trans hl le,fun z hz => ?_⟩
    rcases List.mem_cons.mp hz with rfl|hz
    · exact Frac.le_refl _
    exact Frac.le_trans hl (lt z hz)

private abbrev value := rewind% val
private theorem ratLE {x y : Frac} : x ≤ y ↔ value x ≤ value y := rewind% valLE

set_option maxHeartbeats 140000
/-- The mode of the whole matrix minimizes the mass missed by one fixed
reference. Two independent attempts expose at least its squared miss mass. -/
private theorem modal (g : Game p) (A : Mat) (s : Strict p) (hs : ChallengeAlphabet p S) :
    ∃ x : Sample, (∀ b, b < g.B → ∀ a, a < p.K →
      let r := refs (p := p) x b a
      r.1 = 1 ∨ Reference p A (g.C A b a) r) ∧
      (dist g A S).prob (off g A x) * (dist g A S).prob (off g A x) ≤ advUniq g A S := by
  let D := dist g A S
  let miss := fun x => D.prob (off g A x)
  have law := rewind% attemptsLaw hs (base g) A
  obtain ⟨x,hx,_,best⟩ := minimizer miss (D.support.map (sample g A)) (fun _ _ => (1,[]))
  refine ⟨x,?_,?_⟩
  · intro b hb a ha
    rcases hx with rfl | hx
    · left; simp [refs,columns,ha,decode]
    obtain ⟨c,hc,rfl⟩ := List.mem_map.mp hx
    by_cases ok : complete (base g) A c
    · right
      unfold refs sample
      simp only [ok,↓reduceIte]
      exact (candidate_spec s (realizeBlock s hs hc ok hb)).1 a ha
    left; simp [refs,sample,ok,columns,ha,decode]
  apply (ratLE).mpr
  change (rewind% val) (miss x * miss x) ≤ (rewind% val) (advUniq g A S)
  rw [rewind% vMul]
  change (rewind% val) (miss x) * rewind% Experiment.E (attempts S (base g) A) (fun c => hit (off g A x c)) ≤ _
  rw [← rewind% Experiment.Law.mul law (miss x) (fun c => hit (off g A x c))]
  apply rewind% Experiment.Law.mono law (k := fun c => D.prob (uniquenessWin g A c))
  intro c hc
  by_cases h : off g A x c
  · rw [show hit (off g A x c) = 1 by simp [hit,h],rewind% vMul,rewind% vOne,Rat.mul_one]
    apply Rat.le_trans ((ratLE).mp (best _ (List.mem_map.mpr ⟨c,hc,rfl⟩)))
    exact rewind% Experiment.Law.mono law (f := fun d => hit (off g A (sample g A c) d))
      (k := fun d => hit (uniquenessWin g A c d)) fun d hd =>
        rewind% hitLe (collide s hs hc hd (Bool.and_eq_true_iff.mp h).1)
  rw [show hit (off g A x c) = 0 by simp [hit,h],rewind% vMul,rewind% vZero,Rat.mul_zero]
  exact rewind% valNN _


open Spliff.AdaptiveQrom (bin)

private theorem fraction (s : Strict p) {v : Vec} (x : RefPair)
    (hr : x.1 = 1 ∨ Reference p A v x) :
    value ((projections p).prob (fracTest p x)) ≤ value (Frac.ofDiv 1 (2 ^ p.nProj)) := by
  apply rewind% testBound (rewind% projLaw p)
  rintro ⟨J,hj⟩
  obtain ⟨i,hi,nd⟩ := ((rewind% frac_iff _ _ _).mp hj).1
  have nonunit : x.1 ≠ 1 := by
    intro u
    change ¬ ((x.1 : Int) ∣ x.2 i) at nd
    rw [u] at nd
    exact nd (by simp)
  have ref := hr.resolve_left nonunit
  exact ⟨fracTest p x, fun _ h => h, ratLE.mp ((denseClearing s).2 ref)⟩

private theorem fracMass (s : Strict p) (x : Sample)
    (h : ∀ b, b < g.B → ∀ a, a < p.K → let r := refs (p := p) x b a
       r.1 = 1 ∨ Reference p A (g.C A b a) r) :
    (projections p).prob (fracEvent g x) ≤ Frac.ofDiv (g.B * p.K) (2^p.nProj) := by
  have l := rewind% projLaw p
  apply rewind% unionBound l g.B p.K _ (Nat.pow_pos (by decide)) _
    (fun b => anyFrac p (refs (p := p) x b)) (fun _ _ e => (anyRangeBool_eq_true_iff ..).mp e)
  intro b hb
  have bd := rewind% unionBound l p.K 1 (2^p.nProj) (Nat.pow_pos (by decide))
    (anyFrac p (refs (p := p) x b)) (fun a => fracTest p (refs (p := p) x b a))
    (fun _ _ e => (anyRangeBool_eq_true_iff ..).mp e) (fun a ha => fraction s _ (h b hb a ha))
  rw [Nat.mul_one] at bd
  exact ratLE.mp bd

private theorem goodRows {u : InteractiveResamplingGame p}
    (s : Strict p) (ok : complete u A c) (h : Verified u A (transcript u A c))
    (fr : ¬anyFrac p (candidates p (transcript u A c)) c.J)
    (co : ¬won p A (betaConsUncond p) (consVector u A c)) :
    let t := transcript u A c
    let V := integralCols (candidates p t)
    (∀ a, a < p.K → InteractiveRewinding.Opens p A (u.commit A a) 1 (V a) ∧ Short p (V a)) ∧
    ∀ j, j < p.tau → ∀ i, i < p.M → t.Z j i = sumR p.K (fun a => V a i * c.M j a) := by
  let t := transcript u A c
  obtain ⟨ref,m⟩ := candidate_spec s h
  have intg : Integral p (candidates p t) := by
    intro a ha i hi
    have pass := projection s h ha (ref a ha) (m a ha)
    apply Int.mul_ediv_cancel'
    apply Classical.byContradiction
    intro nd
    exact fr ((anyRangeBool_eq_true_iff ..).mpr ⟨a,ha,
      (rewind% frac_iff p (candidates p t a) c.J).mpr ⟨⟨i,hi,nd⟩,pass⟩⟩)
  obtain ⟨cl,rs⟩ := InteractiveRewinding.clearRows s h ref m intg
  refine ⟨fun a ha => ⟨fun k hk => by rw [Int.one_mul]; exact (rs a ha).1 k hk,
    (rs a ha).2.1⟩,fun j hj i hi => ?_⟩
  apply Int.sub_eq_zero.mp
  apply Classical.byContradiction
  intro ne
  exact co (InteractiveRewinding.consWins ok cl ⟨j,hj,consistency s h rs j hj ⟨i,hi,ne⟩⟩)

private theorem partition (s : Strict p) (hs : ChallengeAlphabet p S)
    (x : Sample) (hc : c ∈ (dist g A S).support) (ac : accepts (base g) A c) :
    success g A c ∨ repeated (base g) A c ∨ fracEvent g x c.J ∨
    gramEvent g A x c.J c.M ∨ portEvent g A x c.J c.M ∨ consistencyWin g A c ∨ off g A x c := by
  by_cases rep : anyRangeBool p.K (repeats p c)
  · exact .inr (.inl (Bool.and_eq_true_iff.mpr ⟨ac,rep⟩))
  have oc : complete (base g) A c := by simp [complete,ac,rep]
  have pass : verify g A c.J c.M := (gate g A s 0 g.blocks c.J c.M).symm.trans
    (show gameAnchorAcceptBool p (gated g 0) A c.J c.M from ac)
  by_cases diff : differ g x (sample g A c)
  · exact .inr (.inr (.inr (.inr (.inr (.inr (Bool.and_eq_true_iff.mpr ⟨oc,diff⟩))))))
  have eq (b : Nat) (hb : b < g.B) :
      refs (p := p) x b = candidates p (transcript (gated g b) A c) ∧
      refs (p := p) (sample g A c) b = refs (p := p) x b := by
    have same : refs (p := p) (sample g A c) b = refs (p := p) x b := by
      funext a
      by_cases ha : a < p.K
      · have e : x b a = sample g A c b a := Classical.byContradiction fun ne =>
          diff ((anyRangeBool_eq_true_iff ..).mpr ⟨b,hb,(anyRangeBool_eq_true_iff ..).mpr
            ⟨a,ha,decide_eq_true ne⟩⟩)
        simp only [refs,columns,ha,↓reduceIte,e]
      simp [refs,columns,ha]
    refine ⟨?_,same⟩
    rw [← same]
    unfold refs sample
    simp only [oc,↓reduceIte]
    rfl
  by_cases fr : fracEvent g x c.J
  · exact .inr (.inr (.inl fr))
  by_cases co : consistencyWin g A c
  · exact .inr (.inr (.inr (.inr (.inr (.inl co)))))
  let V := W (p := p) x
  have rows (b : Nat) (hb : b < g.B) :
      (∀ a, a < p.K → InteractiveRewinding.Opens p A (g.C A b a) 1 (V b a) ∧ Short p (V b a)) ∧
      ∀ j, j < p.tau → ∀ i, i < p.M →
        g.Z A c.J (matOfCols c.M) b j i = sumR p.K (fun a => V b a i * c.M j a) := by
    let u := gated g b
    let t := transcript u A c
    have h := realizeBlock s hs hc oc hb
    have ok : complete u A c := by rw [show complete u A = _ from (sync (S := S) g A s b hb).2]; exact oc
    have good := goodRows s ok h (fun e => fr ((anyRangeBool_eq_true_iff ..).mpr
      ⟨b,hb,by rw [(eq b hb).1]; exact e⟩)) (fun e => co ((anyRangeBool_eq_true_iff ..).mpr ⟨b,hb,e⟩))
    have ev : V b = integralCols (candidates p t) := congrArg integralCols (eq b hb).1
    have z : t.Z = g.Z A c.J (matOfCols c.M) b := by
      change (gated g b).reply A c.J (matOfCols c.M) = _
      simp only [gated,ite_eq_left (show verify g A c.J (matOfCols (matOfCols c.M)) from pass)]
    rw [ev,← z]
    exact good
  have hi (i : Nat) (h : i < (wide g).M) : i / p.M < g.B := by
    exact Nat.div_lt_of_lt_mul (Nat.lt_of_lt_of_eq h (Nat.mul_comm g.B p.M))
  have stackEq : ∀ a i, i < (wide g).M →
      stack (p := p) (W (p := p) (sample g A c)) a i = stack (p := p) V a i := by
    intro a i h
    unfold stack V W
    rw [(eq _ (hi i h)).2]
  rcases semantics g (g.G A c.J) c.M _ (stack (p := p) V) (Bool.and_eq_true_iff.mp pass).2
      (fun j hj i h => (rows _ (hi i h)).2 j hj (i % p.M) (Nat.mod_lt _ (by rw [g.height]; decide)))
      with sem|gr|po
  · left
    refine (success_iff g A c).mpr ⟨oc,fun b hb => ?_,?_⟩
    · unfold W
      rw [(eq b hb).2]
      exact (rows b hb).1
    intro a ha
    have e (v : Vec) : ip (wide g).M v (stack (p := p) (W (p := p) (sample g A c)) a) =
        ip (wide g).M v (stack (p := p) V a) :=
      sumR_congr_ext _ _ _ fun i h => congrArg (v i * ·) (stackEq a i h)
    constructor
    · intro r hr; rw [e]; exact (sem a ha).1 r hr
    intro r hr; rw [e]; exact (sem a ha).2 r hr
  · exact .inr (.inr (.inr (.inl gr)))
  exact .inr (.inr (.inr (.inr (.inl po))))


private theorem cover {α : Type} {D : Experiment α} (law : rewind% Experiment.Law D)
    (b e r f u v w o : α → Bool)
    (h : ∀ c ∈ D.support, b c → e c ∨ r c ∨ f c ∨ u c ∨ v c ∨ w c ∨ o c) :
    D.prob b ≤ D.prob e + D.prob r + D.prob f + D.prob u + D.prob v + D.prob w + D.prob o := by
  have step := rewind% Experiment.Law.mono law (f := fun c => hit (b c))
    (k := fun c => hit (e c) + hit (r c) + hit (f c) + hit (u c) + hit (v c) + hit (w c) + hit (o c))
    (by
      intro c hc
      have hc' : b c → e c ∨ r c ∨ f c ∨ u c ∨ v c ∨ w c ∨ ∃ i : Nat, i < 1 ∧ o c := by
        simpa using h c hc
      have z := rewind% pointwise 1 (fun _ => o c) hc'
      simpa only [sumFrac,rewind% vAdd,rewind% vZero,Rat.zero_add] using z)
  simp only [rewind% Experiment.Law.add law] at step
  apply ratLE.mpr
  unfold value Experiment.prob
  simp only [rewind% vAdd]
  exact step

/-- Acceptance is covered by extraction, the four statistical events, a
consistency collision and disagreement with one fixed reference. -/
private theorem offCover (g : Game p) (A : Mat) (s : Strict p) (hs : ChallengeAlphabet p S)
    (x : Sample) (ref : ∀ b, b < g.B → ∀ a, a < p.K →
      let r := refs (p := p) x b a
      r.1 = 1 ∨ Reference p A (g.C A b a) r) :
    let err := Frac.ofDiv p.K (S.length^p.tau) + Frac.ofDiv (g.B*p.K) (2^p.nProj) +
      epsGramExact S.length p.tau + Frac.ofDiv 1 (S.length^p.tau)
    value (eps g A S) ≤
      value (epsExt g A S + err + advCons g A S) + value ((dist g A S).prob (off g A x)) := by
  let D := dist g A S
  let law := rewind% attemptsLaw hs (base g) A
  let proj := rewind% projLaw p
  let ch := rewind% chalLaw p hs
  have acc : value (D.prob (accepts (base g) A)) = value (eps g A S) := by
    have e := rewind% anchorE hs (base g) A (fun J M => hit (gameAnchorAcceptBool p (base g) A J M))
    refine e.trans ?_
    simp only [base,gate g A s 0 g.blocks]
    rfl
  have fr : value (D.prob (fun c => fracEvent g x c.J)) ≤
      value (Frac.ofDiv (g.B*p.K) (2^p.nProj)) := by
    have e := (rewind% anchorE hs (base g) A (fun J _ => hit (fracEvent g x J))).trans
      (rewind% Experiment.Law.congr proj (k := fun J => hit (fracEvent g x J))
        fun J _ => rewind% Experiment.Law.const ch _)
    exact Rat.le_trans (rewind% leEq e) (ratLE.mp (fracMass s x ref))
  have hg : value (D.prob (fun c => gramEvent g A x c.J c.M)) ≤
      value (epsGramExact S.length p.tau) :=
    Rat.le_trans (rewind% leEq (rewind% anchorE hs (base g) A
      (fun J M => hit (gramEvent g A x J M)))) (rewind% Experiment.Law.upper proj fun J _ =>
        rewind% gramBound (show ChallengeAlphabet (wide g) S from hs) g.rounds (globalGame g (g.G A J))
          (liftW (stack (p := p) (W (p := p) x))) (g.G A J))
  have hp : value (D.prob (fun c => portEvent g A x c.J c.M)) ≤
      value (Frac.ofDiv 1 (S.length ^ p.tau)) :=
    Rat.le_trans (rewind% leEq (rewind% anchorE hs (base g) A
      (fun J M => hit (portEvent g A x J M)))) (rewind% Experiment.Law.upper proj fun J _ =>
        rewind% portBound (show ChallengeAlphabet (wide g) S from hs) (globalGame g (g.G A J))
          (liftW (stack (p := p) (W (p := p) x))))
  have bd := cover law (accepts (base g) A) (success g A) (repeated (base g) A)
    (fun c => fracEvent g x c.J) (fun c => gramEvent g A x c.J c.M)
    (fun c => portEvent g A x c.J c.M) (consistencyWin g A) (off g A x)
    (fun _ => partition s hs x)
  let err := Frac.ofDiv p.K (S.length^p.tau) + Frac.ofDiv (g.B*p.K) (2^p.nProj) +
      epsGramExact S.length p.tau + Frac.ofDiv 1 (S.length^p.tau)
  change value (eps g A S) ≤ value (epsExt g A S + err + advCons g A S) + value (D.prob (off g A x))
  unfold value at acc ⊢
  rw [← acc]
  refine Rat.le_trans (ratLE.mp bd) ?_
  unfold value err epsExt advCons
  simp only [rewind% vAdd,← Rat.add_assoc]
  exact rewind% plus (rewind% plus (rewind% plus (rewind% plus (rewind% plus
    (rewind% plus Rat.le_refl (ratLE.mp (rewind% repeatBound hs (base g) A))) fr) hg) hp)
      Rat.le_refl) Rat.le_refl

private theorem perKey (g : Game p) (A : Mat) (s : Strict p) (hs : ChallengeAlphabet p S) :
    let err := Frac.ofDiv p.K (S.length^p.tau) + Frac.ofDiv (g.B*p.K) (2^p.nProj) +
      epsGramExact S.length p.tau + Frac.ofDiv 1 (S.length^p.tau)
    let gap := Frac.sub (eps g A S) (epsExt g A S + err + advCons g A S)
    gap * gap ≤ advUniq g A S := by
  obtain ⟨x,ref,uniq⟩ := modal g A s hs
  have le := rewind% vSubLe _ _ _ (offCover g A s hs x ref)
  exact Frac.le_trans (Frac.mul_le_mul le le) uniq

/-- The reference that minimizes the missed mass is missed no more often
than a repeated second attempt exposes a uniqueness collision. -/
private theorem modalLinear (g : Game p) (A : Mat) (s : Strict p) (hs : ChallengeAlphabet p S) :
    ∃ x : Sample, (∀ b, b < g.B → ∀ a, a < p.K →
      let r := refs (p := p) x b a
      r.1 = 1 ∨ Reference p A (g.C A b a) r) ∧
      (dist g A S).prob (off g A x) ≤ advUniqWald g A S := by
  let D := dist g A S
  let miss := fun x => D.prob (off g A x)
  let pi := D.prob (complete (base g) A)
  have law := rewind% attemptsLaw hs (base g) A
  obtain ⟨x,hx,_,best⟩ := minimizer miss (D.support.map (sample g A)) (fun _ _ => (1,[]))
  refine ⟨x,?_,?_⟩
  · intro b hb a ha
    rcases hx with rfl | hx
    · left; simp [refs,columns,ha,decode]
    obtain ⟨c,hc,rfl⟩ := List.mem_map.mp hx
    by_cases ok : complete (base g) A c
    · right
      unfold refs sample
      simp only [ok,↓reduceIte]
      exact (candidate_spec s (realizeBlock s hs hc ok hb)).1 a ha
    left; simp [refs,sample,ok,columns,ha,decode]
  apply ratLE.mpr
  change value (miss x) ≤ _
  by_cases hpos : 0 < pi.num
  · let invPi : Frac := ⟨pi.den, pi.num, hpos⟩
    have second (c : Coins) (hc : c ∈ D.support) (ok : complete (base g) A c) :
        value (miss x) ≤ value (D.eval fun u =>
          if complete (base g) A u then hit (id (uniquenessWin g A c u)) else 0) := by
      refine Rat.le_trans (ratLE.mp (best _ (List.mem_map.mpr ⟨c,hc,rfl⟩))) ?_
      apply rewind% Experiment.Law.mono law
      intro u hu
      by_cases h : off g A (sample g A c) u
      · have cu := (Bool.and_eq_true_iff.mp h).1
        rw [ite_eq_left cu]
        exact rewind% hitLe fun _ => collide s hs hc hu ok h
      rw [show hit (off g A (sample g A c) u) = 0 by simp [hit,h],rewind% vZero]
      exact rewind% valNN _
    have step : ∀ c ∈ D.support,
        value (invPi * miss x * hit (complete (base g) A c)) ≤
          value ((afterFirst g A S c).eval fun b => hit (id b)) := by
      intro c hc
      by_cases ok : complete (base g) A c
      · have e : (afterFirst g A S c).eval (fun b => hit (id b)) =
            invPi * D.eval (fun u =>
              if complete (base g) A u then hit (id (uniquenessWin g A c u)) else 0) := by
          simp only [afterFirst,ok,↓reduceIte,Experiment.bind,Experiment.pure,completeCond]
          rw [dite_eq_left hpos]
        rw [e]
        unfold value
        simp only [rewind% vMul,ok,hit,↓reduceIte,rewind% vOne,Rat.mul_one]
        exact Rat.mul_le_mul_of_nonneg_left (second c hc ok) (rewind% valNN invPi)
      have z : hit (complete (base g) A c) = 0 := by simp [hit,ok]
      unfold value
      rw [z,rewind% vMul,rewind% vZero,Rat.mul_zero]
      exact rewind% valNN _
    have bd := rewind% Experiment.Law.mono law step
    have scale : value (invPi * miss x) * value pi = value (miss x) := by
      unfold value
      rw [rewind% vMul,Rat.mul_comm (rewind% val invPi),Rat.mul_assoc,
        Rat.mul_comm (rewind% val invPi),rewind% val_mul_recip hpos,Rat.mul_one]
    exact Rat.le_trans (rewind% leEq (scale.symm.trans
      (rewind% Experiment.Law.mul law (invPi * miss x) fun c => hit (complete (base g) A c)).symm)) bd
  have zero : value pi = 0 := rewind% val_zero_of_num_zero (by omega)
  have le : value (miss x) ≤ value pi :=
    rewind% Experiment.Law.mono law fun c _ => rewind% hitLe fun h => (Bool.and_eq_true_iff.mp h).1
  exact Rat.le_trans (Rat.le_trans le (rewind% leEq zero)) (rewind% valNN _)

/-- The repeated second stage has the expected cost of one attempt. -/
private theorem waldCalls (g : Game p) (A : Mat) (hs : ChallengeAlphabet p S) :
    (runUniqWald g A S).calls ≤ ((2 * (p.K + 1) : Nat) : Frac) := by
  let D := dist g A S
  let pi := D.prob (complete (base g) A)
  have law := rewind% attemptsLaw hs (base g) A
  have cond := rewind% completeCondLaw hs (base g) A
  have one : value D.calls ≤ value ((p.K + 1 : Nat) : Frac) :=
    Rat.le_trans (rewind% leEq (rewind% attemptCost hs (base g) A))
      (ratLE.mp (expectedCalls_le hs (base g) A))
  have stage (c : Coins) : value (afterFirst g A S c).calls =
      value ((completeCond S (base g) A).calls * hit (complete (base g) A c)) := by
    unfold afterFirst value
    by_cases ok : complete (base g) A c
    · simp only [ok,↓reduceIte,hit,rewind% vMul,rewind% vOne,Rat.mul_one]
      exact rewind% finishCalls cond (uniquenessWin g A c)
    simp only [ok,Bool.false_eq_true,↓reduceIte,hit,rewind% vMul,rewind% vZero,Rat.mul_zero]
    exact rewind% vZero
  have second : value (D.eval fun c => (afterFirst g A S c).calls) ≤ value D.calls := by
    have e : value (D.eval fun c => (afterFirst g A S c).calls) =
        value (completeCond S (base g) A).calls * value pi :=
      (rewind% Experiment.Law.congr law fun c _ => stage c).trans
        (rewind% Experiment.Law.mul law _ _)
    rw [e]
    unfold completeCond value
    dsimp only
    split
    · rename_i hpos
      rw [rewind% vMul,Rat.mul_assoc,Rat.mul_comm (rewind% val D.calls),← Rat.mul_assoc,
        Rat.mul_comm (rewind% val _) (rewind% val pi),rewind% val_mul_recip hpos,Rat.one_mul]
      exact Rat.le_refl
    · have z : rewind% val (Experiment.pure (⟨fun _ _ => 0,fun _ _ => 0,fun _ _ => 0⟩ : Coins)).calls = 0 :=
        rewind% vZero
      rw [z,Rat.zero_mul]
      exact rewind% valNN _
  apply ratLE.mpr
  change value (D.calls + D.eval fun c => (afterFirst g A S c).calls) ≤ _
  unfold value at one second ⊢
  rw [rewind% vAdd,rewind% vNat,Nat.two_mul,Rat.natCast_add,← rewind% vNat]
  exact rewind% plus one (Rat.le_trans second one)

private theorem perKeyLinear (g : Game p) (A : Mat) (s : Strict p) (hs : ChallengeAlphabet p S) :
    let err := Frac.ofDiv p.K (S.length^p.tau) + Frac.ofDiv (g.B*p.K) (2^p.nProj) +
      epsGramExact S.length p.tau + Frac.ofDiv 1 (S.length^p.tau)
    eps g A S ≤ epsExt g A S + err + advCons g A S + advUniqWald g A S := by
  obtain ⟨x,ref,uniq⟩ := modalLinear g A s hs
  apply ratLE.mpr
  unfold value
  rw [rewind% vAdd]
  exact Rat.le_trans (offCover g A s hs x ref) (Rat.add_le_add_left.mpr (ratLE.mp uniq))


private theorem avgAdd (keys : List Mat) (f h : Mat → Frac) :
    value (keyAvg keys (fun A => f A + h A)) = value (keyAvg keys f) + value (keyAvg keys h) := by
  unfold value keyAvg
  rw [rewind% vMul,rewind% vMul,rewind% vMul,← Rat.mul_add]
  congr 1
  generalize keys.length = n
  induction n with
  | zero => simp only [sumFrac,rewind% vZero,Rat.add_zero]
  | succ n ih =>
    simp only [sumFrac,rewind% vAdd,ih]
    rw [Rat.add_assoc,← Rat.add_assoc _ (rewind% val (f _)) _,Rat.add_comm _ (rewind% val (f _))]
    simp only [Rat.add_assoc]

private theorem avgConst (keys : List Mat) (hk : 0 < keys.length) (e : Frac) :
    value (keyAvg keys (fun _ => e)) = value e := by
  have eq (n : Nat) : value (sumFrac n (fun _ => e)) = (n : Rat) * value e := by
    unfold value
    induction n with
    | zero => exact (rewind% vZero).trans (Rat.zero_mul _).symm
    | succ n ih =>
      rw [sumFrac,rewind% vAdd,ih,Rat.natCast_add,Rat.natCast_ofNat,Rat.add_mul,Rat.one_mul]
  unfold keyAvg value
  unfold value at eq
  rw [rewind% vMul,eq,← Rat.mul_assoc,rewind% vDiv _ _ hk,
    Rat.div_mul_cancel (Rat.ne_of_gt (Rat.natCast_pos.mpr hk)),Rat.natCast_ofNat,Rat.one_mul]

private theorem average (keys : List Mat) (hk : 0 < keys.length) (e : Frac)
    (f ex co un : Mat → Frac)
    (h : ∀ A, let m := Frac.sub (f A) (ex A + e + co A)
              m * m ≤ un A) :
    let r := Frac.sub (keyAvg keys f) (keyAvg keys ex + e + keyAvg keys co)
    r * r ≤ keyAvg keys un := by
  let m := fun A => Frac.sub (f A) (ex A + e + co A)
  have le (A : Mat) : f A ≤ ex A + e + co A + m A := by
    by_cases b : ex A + e + co A ≤ f A
    · exact (Frac.sub_le_iff_le_add b).mp (Frac.le_refl _)
    have z : f A ≤ ex A + e + co A := by rw [Frac.le_def] at b ⊢; omega
    exact ratLE.mpr (Rat.le_trans (ratLE.mp z) (rewind% leL _ _))
  have kmono (a b : Mat → Frac) (h : ∀ A, a A ≤ b A) : keyAvg keys a ≤ keyAvg keys b :=
    Frac.mul_le_mul (Frac.le_refl _) (sumFrac_le fun _ _ => h _)
  have bd := ratLE.mp (kmono _ _ le)
  rw [avgAdd keys (fun A => ex A + e + co A) m,avgAdd keys (fun A => ex A + e) co,
    avgAdd keys ex (fun _ => e),avgConst keys hk] at bd
  have cover' : Frac.sub (keyAvg keys f) (keyAvg keys ex + e + keyAvg keys co) ≤ keyAvg keys m := by
    apply rewind% vSubLe
    rw [rewind% vAdd,rewind% vAdd]
    exact bd
  exact Frac.le_trans (Frac.mul_le_mul cover' cover') (Frac.le_trans
    (discrete_cauchy_schwarz_frac _ hk (fun i => m (keys[i]?.getD (fun _ _ => 0))))
    (kmono (fun A => m A * m A) un h))

private theorem averageLinear (keys : List Mat) (hk : 0 < keys.length) (e : Frac)
    (f ex co un : Mat → Frac) (h : ∀ A, f A ≤ ex A + e + co A + un A) :
    keyAvg keys f ≤ keyAvg keys ex + e + keyAvg keys co + keyAvg keys un := by
  have bd := ratLE.mp (show keyAvg keys f ≤ keyAvg keys fun A => ex A + e + co A + un A from
    Frac.mul_le_mul (Frac.le_refl _) (sumFrac_le fun _ _ => h _))
  rw [avgAdd keys (fun A => ex A + e + co A) un,avgAdd keys (fun A => ex A + e) co,
    avgAdd keys ex (fun _ => e),avgConst keys hk] at bd
  apply ratLE.mpr
  unfold value at bd ⊢
  rw [rewind% vAdd,rewind% vAdd,rewind% vAdd]
  exact bd

theorem collision_of_win {β : Int} {v : Nat → Option Vec}
    (h : anyRangeBool g.B (fun b => won p A β (v b))) :
    ∃ b, b < g.B ∧ ∃ z, v b = some z ∧ MSISCollisionLe p A β z := by
  obtain ⟨b,hb,ok⟩ := (anyRangeBool_eq_true_iff ..).mp h
  refine ⟨b,hb,?_⟩
  cases e : v b with
  | none => rw [e] at ok; contradiction
  | some z => rw [e] at ok; exact ⟨z,rfl,(msisCollisionLeBool_eq_true_iff ..).mp ok⟩

end Shared

open Shared in
/-- Shared-block Theorem 3′ for a fixed-tape resettable prover. The
single joint mode yields even the coefficient 1 in place of K on the
square-root term. All probabilities include the projection draw. -/
theorem shared_block_theorem3_prime_knowledge_soundness {p : GramParams}
    (g : Game p) (S : List Int) (keys : List Mat) (hk : 0 < keys.length)
    (s : Strict p) (hs : ChallengeAlphabet p S) :
    let err := Frac.ofDiv p.K (S.length^p.tau) + Frac.ofDiv (g.B*p.K) (2^p.nProj) +
      epsGramExact S.length p.tau + Frac.ofDiv 1 (S.length^p.tau)
    let gap := Frac.sub (keyAvg keys (fun A => eps g A S))
      (keyAvg keys (fun A => epsExt g A S) + err + keyAvg keys (fun A => advCons g A S))
    (∀ A, (dist g A S).calls ≤ ((p.K + 1 : Nat) : Frac)) ∧
    (∀ A c, success g A c → witness g A (W (p := p) (sample g A c))) ∧
    (∀ A c, consistencyWin g A c → ∃ b, b < g.B ∧ ∃ z,
      consVector (gated g b) A c = some z ∧ MSISCollisionLe p A (betaConsUncond p) z) ∧
    (∀ A c d, uniquenessWin g A c d → ∃ b, b < g.B ∧ ∃ z,
      uniqVector (gated g b) A c d = some z ∧ MSISCollisionLe p A (betaUniq p) z) ∧
    gap * gap ≤ keyAvg keys (fun A => advUniq g A S) := by
  refine ⟨fun A => ?_,fun A c h => ((success_iff g A c).mp h).2,
    fun A c h => collision_of_win (g := g) (v := fun b => consVector (gated g b) A c) h,
    fun A c d h => collision_of_win (g := g) (v := fun b => uniqVector (gated g b) A c d) h,
    average keys hk _ _ _ _ _ (fun A => perKey g A s hs)⟩
  apply Shared.ratLE.mpr
  exact Rat.le_trans (rewind% leEq (rewind% attemptCost hs (base g) A))
    (Shared.ratLE.mp (expectedCalls_le hs (base g) A))

#print axioms p60_prime
#print axioms p60_eight_slot_splitting
#print axioms p60_lyubashevsky_seiler
#print axioms shared_block_theorem3_prime_knowledge_soundness

open Shared in
/-- Shared-block Theorem 3′ with the second attempt repeated until it
completes. The uniqueness term enters once, with coefficient one, where
the two-attempt statement bounds a squared gap. The acceptance,
extraction and consistency terms are those of the two-attempt statement.
The cost bounds refer to the `Experiment.calls` fields. -/
theorem shared_block_theorem3_prime_wald_linear_soundness {p : GramParams}
    (g : Game p) (S : List Int) (keys : List Mat) (hk : 0 < keys.length)
    (s : Strict p) (hs : ChallengeAlphabet p S) :
    let err := Frac.ofDiv p.K (S.length^p.tau) + Frac.ofDiv (g.B*p.K) (2^p.nProj) +
      epsGramExact S.length p.tau + Frac.ofDiv 1 (S.length^p.tau)
    (∀ A, (dist g A S).calls ≤ ((p.K + 1 : Nat) : Frac) ∧
      (runUniqWald g A S).calls ≤ ((2 * (p.K + 1) : Nat) : Frac)) ∧
    (∀ A c, success g A c → witness g A (W (p := p) (sample g A c))) ∧
    (∀ A c, consistencyWin g A c → ∃ b, b < g.B ∧ ∃ z,
      consVector (gated g b) A c = some z ∧ MSISCollisionLe p A (betaConsUncond p) z) ∧
    (∀ A c d, uniquenessWin g A c d → ∃ b, b < g.B ∧ ∃ z,
      uniqVector (gated g b) A c d = some z ∧ MSISCollisionLe p A (betaUniq p) z) ∧
    keyAvg keys (fun A => eps g A S) ≤
      keyAvg keys (fun A => epsExt g A S) + err + keyAvg keys (fun A => advCons g A S) +
        keyAvg keys (fun A => advUniqWald g A S) := by
  refine ⟨fun A => ⟨?_,waldCalls g A hs⟩,fun A c h => ((success_iff g A c).mp h).2,
    fun A c h => collision_of_win (g := g) (v := fun b => consVector (gated g b) A c) h,
    fun A c d h => collision_of_win (g := g) (v := fun b => uniqVector (gated g b) A c d) h,
    averageLinear keys hk _ _ _ _ _ (fun A => perKeyLinear g A s hs)⟩
  apply Shared.ratLE.mpr
  exact Rat.le_trans (rewind% leEq (rewind% attemptCost hs (base g) A))
    (Shared.ratLE.mp (expectedCalls_le hs (base g) A))

#print axioms shared_block_theorem3_prime_wald_linear_soundness


/-! ## Two compression rounds

Each block has H integer coefficients. A key entry is a negacyclic
polynomial. Rows 0 through 64κ−1 of a readout are its coefficient
equations. Later rows can be arbitrary slot-valued linear forms, so
rotations of those rows have to be posted separately. The fork tree
below uses coordinate challenges, including the two Schnorr openings
of the same first message. No opening table occurs in the verifier.
-/

namespace PM
open Slot
open Spliff.System Spliff.Circuits
attribute [local instance] Ring.intCast Semiring.natCast
set_option maxHeartbeats 85000

structure RingKey where
  width : Nat
  rank : Nat
  entry : Nat → Nat → Fin 64 → F

def rot (v : Vec) (k s : Nat) : Int :=
  let i := k % 64
  let start := k - i
  if s ≤ i then v (start + (i-s)) else -v (start + (i+64-s))

@[inline] def RingKey.flat (K : RingKey) : Key where
  q := P60
  rows := 64*K.rank
  A k i :=
    let a := K.entry (k/64) (i/64)
    rot (fun j => ((a ⟨j%64, Nat.mod_lt _ (by decide)⟩).val : Int)) (k%64) (i%64)

abbrev H (K : RingKey) := 64*K.width
abbrev Image := Nat → E
abbrev Poly := Fin 64 → Int
def short (x : Poly) := ∀ i, (x i).natAbs ≤ 2

theorem challenge_units (c d : Poly) (hc : short c) (hd : short d) (ne : c ≠ d) :
    let f := intToRq P60 64 (fun i => c i - d i)
    let u := invRq P60 3 ZETA16 f
    mulRq P60 64 f u = oneRq P60 64 ∧ mulRq P60 64 u f = oneRq P60 64 := by
  have nz : ∃ i, c i - d i ≠ 0 := by
    apply Classical.byContradiction
    intro h
    exact ne (funext fun i => Int.sub_eq_zero.mp (Classical.byContradiction fun e => h ⟨i,e⟩))
  exact (p60_lyubashevsky_seiler 3 (fun i => c i - d i) nz
    (fun i => by have := hc i; have := hd i; omega)).2

def lin (x y : Vec) (a : Int) : Vec := fun i => x i + a * y i

theorem ip_lin (n : Nat) (v x y : Vec) (a : Int) :
    ip n v (lin x y a) = ip n v x + a * ip n v y := by
  unfold ip lin
  rw [← sumR_mul_left_ext,← sumR_add_ext]
  exact sumR_congr_ext _ _ _ fun _ _ => by grind only

theorem embed_lin (x y a : Int) :
    embed (x + a*y) = embed x + embed a * embed y := by
  unfold embed; rw [Ring.intCast_add,Ring.intCast_mul]

export Spliff (mle_lin)

theorem mle_ip (rs : List E) (n : Nat) (L : Mat) (x y : Vec) (a : Int) :
    mle (fun r => embed (ip n (L r) (lin x y a))) rs =
      mle (fun r => embed (ip n (L r) x)) rs + embed a * mle (fun r => embed (ip n (L r) y)) rs := by
  simp only [ip_lin,embed_lin]
  exact mle_lin ..

structure Probe (n : Nat) where
  run : Vec → Image
  linear : ∀ x y a k, run (lin x y a) k = run x k + embed a * run y k

def commit (K : RingKey) (x : Vec) : Image := fun k => embed (ip (H K) (K.flat.A k) x)

theorem commit_lin (K : RingKey) (x y : Vec) (a : Int) (k : Nat) :
    commit K (lin x y a) k = commit K x k + embed a * commit K y k := by
  unfold commit; rw [ip_lin,embed_lin]

theorem embed_sub (a b : Int) : embed (a-b) = embed a - embed b := by
  unfold embed; rw [Ring.intCast_sub]

theorem bind_or_collision {K : RingKey} {x y : Vec} {b : Nat} (safe : 2*b < P60)
    (hx : Small (H K) b x) (hy : Small (H K) b y)
    (eq : ∀ k, k < K.flat.rows → commit K x k = commit K y k) :
    (∀ i, i < H K → x i = y i) ∨ Collision K.flat (H K) (2*b) (fun i => x i-y i) := by
  apply opening_unique_or_msis (k := K.flat) safe hx hy
  intro k hk
  apply Int.emod_eq_emod_iff_emod_sub_eq_zero.mpr
  change (_ - _) % (P60 : Int) = 0
  apply residue
  rw [embed_sub]
  change commit K x k - commit K y k = 0
  rw [eq k hk]
  exact (show ∀ {X : Type} [CommRing X] (x : X), x-x=0 by intros; grind only) _

/-- Slot-valued linear observations are packed into columns. For a
commitment row the orbit is computed publicly by signed cyclic shifts.
The orbit for a query row is supplied before the challenge. -/
def orbit (rows : Nat) (x : Image) (extra : Nat → Image) (s k : Nat) : E :=
  if s = 0 then x k else
  if k < rows then
    let i := k%64
    if s ≤ i then x (k-i+(i-s)) else -x (k-i+(i+64-s))
  else extra s k

inductive Scalar where
  | zero
  | one
  | poly (c : Poly) (h : short c)

def action (c : Scalar) (rows : Nat) (x : Image) (extra : Nat → Image) : Image :=
  match c with
  | .zero => fun _ => 0
  | .one => x
  | .poly u _ => fun k => Spliff.total 64 fun s =>
      embed (u ⟨s%64,Nat.mod_lt _ (by decide)⟩) * orbit rows x extra s k

inductive Challenge (n : Nat) where
  | basis (i : Fin n)
  | dense (γ : Fin n → Scalar)

def fold {n : Nat} (rows : Nat) (v : Fin n → Image) (extra : Fin n → Nat → Image)
    (γ : Challenge n) : Image :=
  match γ with
  | .basis i => v i
  | .dense a => fun k => (List.finRange n).foldr
      (fun i y => action (a i) rows (v i) (extra i) k + y) 0

structure Schnorr where
  t : Image
  shifts : Nat → Image
  response : Scalar → Vec

def terminal {n : Nat} (P : Probe n) (rows size limit : Nat) (x : Image)
    (s : Schnorr) (c : Scalar) : Prop :=
  let z := s.response c
  Small n limit z ∧ ∀ k, k < size → P.run z k = s.t k + action c rows x s.shifts k

def digit (s : Schnorr) : Vec := lin (s.response .one) (s.response .zero) (-1)

theorem single_column {n rows size : Nat} (P : Probe n) (x : Image) (s : Schnorr)
    (h0 : terminal P rows size 64 x s .zero) (h1 : terminal P rows size 64 x s .one) :
    Small n 128 (digit s) ∧ ∀ k, k < size → P.run (digit s) k = x k := by
  constructor
  · intro i hi
    have := h0.1 i hi
    have := h1.1 i hi
    unfold digit lin
    omega
  intro k hk
  rw [digit,P.linear,h1.2 k hk,h0.2 k hk,show embed (-1) = -1 by decide +kernel]
  simp only [action]
  exact (show ∀ {X : Type} [CommRing X] (t x : X), t+x+ -1*(t+0)=x by intros; grind only) _ _

structure Cascade (B : Nat) where
  src : Fin B → Image
  shifts : Fin B → Nat → Image
  digits : Challenge B → Fin 2 → Image
  digitShifts : Challenge B → Fin 2 → Nat → Image
  leaf : Challenge B → Challenge 2 → Schnorr

/-- Only the coordinate opening has a balanced digit as its
message. The dense two-digit mixture and a polynomial challenge
can each increase the infinity norm by a factor 64 * 2. -/
def responseLimit (δ : Challenge 2) (c : Scalar) : Nat :=
  match δ, c with
  | .basis _, .zero | .basis _, .one => 64
  | _, _ => 2^23

def verifyPath {B n : Nat} (P : Probe n) (rows size : Nat) (t : Cascade B)
    (γ : Challenge B) (δ : Challenge 2) (c : Scalar) : Prop :=
  let x := fold rows t.src t.shifts γ
  let D := t.digits γ
  (∀ k, k < size → x k = D 0 k + embed 257 * D 1 k) ∧
  terminal P rows size (responseLimit δ c) (fold rows D (t.digitShifts γ) δ) (t.leaf γ δ) c

def Rewound {B n : Nat} (P : Probe n) (rows size : Nat) (t : Cascade B) :=
  ∀ b : Fin B, ∀ d : Fin 2, let path := verifyPath P rows size t (.basis b) (.basis d)
    path .zero ∧ path .one

def recover {B : Nat} (t : Cascade B) (b : Fin B) : Vec :=
  lin (digit (t.leaf (.basis b) (.basis 0))) (digit (t.leaf (.basis b) (.basis 1))) 257

def radius : Nat := 128 + 257 * 128

theorem recover_spec {B n rows size : Nat} {P : Probe n} {t : Cascade B}
    (h : Rewound P rows size t) (b : Fin B) :
    Small n radius (recover t b) ∧ ∀ k, k < size → P.run (recover t b) k = t.src b k := by
  have d (i : Fin 2) := single_column (rows := rows) (size := size) P (t.digits (.basis b) i)
    (t.leaf (.basis b) (.basis i)) (h b i).1.2 (h b i).2.2
  constructor
  · intro i hi
    have := (d 0).1 i hi
    have := (d 1).1 i hi
    unfold recover lin radius
    omega
  intro k hk
  rw [recover,P.linear,(d 0).2 k hk,(d 1).2 k hk]
  exact ((h b 0).1.1 k hk).symm


/-! ## One homogeneous quadratic relation

Rows through d.n are the Booleanity defects, followed by squares of
the tied input and public output residuals. The outer scalar e
homogenizes constants. Every row beyond the ports is zero. -/

structure Statement where
  d : ConeDesc
  input : Nat → Bool
  output : Nat → Bool
  B : Nat
  K : RingKey
  Q : RingKey
  m : Nat
  bound : Nat
  amount : Nat

namespace Statement

def n (s : Statement) := s.B * H s.K
def ports (s : Statement) := s.d.ties + s.d.outputs.length
def target (s : Statement) := conePubTarget s.d s.input (fun _ => s.input) (fun _ => s.output) 0

def L (s : Statement) : Mat := fun r =>
  if r < s.d.n then paddedConeLinearOp s.d s.input r
  else if r - s.d.n < s.ports then paddedConePubMatrix s.d s.input (r-s.d.n)
  else fun _ => 0

def offset (s : Statement) (bit : Bool) : Vec := fun r =>
  if r < s.d.n then coneConstVec s.d s.input r - (if bit then 1 else 0)
  else if r-s.d.n < s.ports then -s.target (r-s.d.n)
  else 0

def fieldRow (s : Statement) (e : Int) (x : Vec) (bit : Bool) : Vec :=
  fun r => ip s.n (s.L r) x + e * s.offset bit r

def energy (s : Statement) (e : Int) (x : Vec) :=
  ip (2^s.m) (s.fieldRow e x false) (s.fieldRow e x true)

def table (s : Statement) (e : Int) (x : Vec) (bit : Bool) := fun r => embed (s.fieldRow e x bit r)

def cost (a : Vec) (n : Nat) :=
  (List.range n).foldl (fun v i => v + (a i).natAbs * radius) 0

theorem cost_step (a : Vec) (n : Nat) :
    cost a (n+1) = cost a n + (a n).natAbs * radius := by simp [cost,List.range_succ]

structure Safe (s : Statement) : Prop where
  rows : s.d.rows.length = s.d.n
  ties : s.d.ties ≤ s.d.n
  width : s.d.n ≤ s.n
  height : s.d.n + s.ports ≤ 2^s.m
  positive : 0 < H s.K
  qpositive : 0 < H s.Q
  linear : ∀ i, i < 2^s.m → ∀ bit,
    cost (s.L i) s.n + (s.offset bit i).natAbs ≤ s.bound
  lift : 2 * (2^s.m * s.bound^2 + s.amount) < P60
  scalar : 4*s.amount < P60

variable (s : Statement)
private theorem ip_cost (a x : Vec) (n : Nat) (hx : Small n radius x) :
    (ip n a x).natAbs ≤ cost a n := by
  unfold ip
  induction n with
  | zero => exact Nat.le_refl _
  | succ n ih =>
    rw [sumR,cost_step]
    apply Nat.le_trans (Int.natAbs_add_le ..)
    rw [Int.natAbs_mul]
    exact Nat.add_le_add (ih (fun i hi => hx i (by omega))) (Nat.mul_le_mul_left _ (hx n (by omega)))

theorem energy_bound (safe : s.Safe) (e : Int) (he : e.natAbs ≤ 1)
    (x : Vec) (hx : Small s.n radius x) : (s.energy e x).natAbs ≤ 2^s.m * s.bound^2 := by
  have row (i : Nat) (hi : i < 2^s.m) (bit : Bool) : (s.fieldRow e x bit i).natAbs ≤ s.bound := by
    apply Nat.le_trans (Int.natAbs_add_le ..)
    apply Nat.le_trans _ (safe.linear i hi bit)
    rw [Int.natAbs_mul]
    exact Nat.add_le_add (ip_cost _ _ _ hx)
      (Nat.le_trans (Nat.mul_le_mul_right _ he) (Nat.le_of_eq (Nat.one_mul _)))
  have bd : (s.energy e x).natAbs ≤ 2^s.m * s.bound^2 := by
    apply Split.sum_abs
    intro i hi
    dsimp
    rw [Int.natAbs_mul,Nat.pow_two]
    exact Nat.mul_le_mul (row i hi _) (row i hi _)
  exact bd

theorem lift (safe : s.Safe) (e : Int) (he : e.natAbs ≤ 1) (x : Vec) (hx : Small s.n radius x)
    (a : Int) (ha : a.natAbs ≤ s.amount)
    (h : embed a = inner s.m (s.table e x false) (s.table e x true)) : a = s.energy e x := by
  have bd := s.energy_bound safe e he x hx
  have eq : embed a = embed (s.energy e x) :=
    h.trans (inner_cast _ (s.fieldRow e x false) (s.fieldRow e x true))
  apply Int.sub_eq_zero.mp
  apply PositiveConeGram.Composition.mod_p_zero_lifts_to_Z_of_abs_lt_half P60
  · have := Int.natAbs_sub_le a (s.energy e x)
    have := safe.lift
    omega
  apply residue
  rw [embed_sub,eq]
  exact (show ∀ {X : Type} [CommRing X] (x : X), x-x=0 by intros; grind only) _

private theorem vanish (f : Vec) (n : Nat) (nn : ∀ i, i < n → 0 ≤ f i) :
    0 ≤ sumR n f ∧ (sumR n f = 0 → ∀ i, i < n → f i = 0) := by
  induction n with
  | zero => simp [sumR]
  | succ n ih =>
    obtain ⟨a,b⟩ := ih fun i h => nn i (by omega)
    have := nn n (by omega)
    rw [sumR]
    refine ⟨by omega,fun e i hi => ?_⟩
    by_cases he : i = n
    · subst i; omega
    exact b (by omega) i (by omega)

theorem executes (safe : s.Safe) (x : Vec) (h : s.energy 1 x = 0) :
    evalCone s.d s.input s.output x = true := by
  let f := fun i => s.fieldRow 1 x false i * s.fieldRow 1 x true i
  have nn (i : Nat) (_ : i < 2^s.m) : 0 ≤ f i := by
    by_cases live : i < s.d.n
    · simp only [f,fieldRow,offset,live,Bool.false_eq_true,↓reduceIte,Int.sub_zero,Int.one_mul,← Int.add_sub_assoc]
      exact boolDefect_nonneg _
    simp only [f,fieldRow,offset,live,↓reduceIte]
    exact mul_self_nonneg _
  have zero := (vanish f _ nn).2 h
  have height := safe.height
  have port (j : Nat) (hj : j < s.ports) :
      ip s.n (paddedConePubMatrix s.d s.input j) x = s.target j := by
    have z := zero (s.d.n+j) (by omega)
    simp only [f,fieldRow,L,offset,show ¬s.d.n+j < s.d.n by omega,↓reduceIte,
      Nat.add_sub_cancel_left,hj,Int.one_mul] at z
    rcases Int.mul_eq_zero.mp z with e|e <;> omega
  have bits (i : Nat) (hi : i < s.n) :
      perColAffineWire s.n (paddedConeLinearOp s.d s.input) (fun _ => coneConstVec s.d s.input) 0 x i = 0 ∨
      perColAffineWire s.n (paddedConeLinearOp s.d s.input) (fun _ => coneConstVec s.d s.input) 0 x i = 1 := by
    by_cases live : i < s.d.n
    · have z := zero i (by omega)
      simp only [f,fieldRow,L,offset,live,Bool.false_eq_true,↓reduceIte,Int.sub_zero,Int.one_mul] at z
      simp only [perColAffineWire]
      rcases Int.mul_eq_zero.mp z with e|e <;> omega
    have out : ¬i < s.d.rows.length := by rwa [safe.rows]
    have zz (n : Nat) : sumR n (fun _ => 0) = 0 := by induction n <;> simp_all only [sumR,Int.add_zero]
    left
    simp [perColAffineWire,ip,paddedConeLinearOp,coneLinearOp,coneConstVec,out,zz]
  exact (evalCone_padded_per_col_of_ports s.d s.n s.input (fun _ => s.input) (fun _ => s.output)
    0 x safe.width safe.rows safe.ties bits port).2.1 (fun _ _ => rfl)

def chunk (s : Statement) (b : Nat) : Mat := fun r i => s.L r (H s.K * b + i)
def join (s : Statement) (V : Mat) : Vec := fun i => V (i/H s.K) (i%H s.K)

def probe (s : Statement) (rs : List E) : Probe (H s.K) where
  run x k := if k < s.K.flat.rows then commit s.K x k else
    mle (fun r => embed (ip (H s.K) (s.chunk (k-s.K.flat.rows) r) x)) rs
  linear x y a k := by
    split
    · exact commit_lin ..
    exact mle_ip ..

def readBlocks (s : Statement) (t : Cascade s.B) : Mat :=
  fun b => if h : b < s.B then recover t ⟨b,h⟩ else fun _ => 0

def terminalValue (s : Statement) (e : Int) (rs : List E) (t : Cascade s.B) (bit : Bool) : E :=
  mle (fun r => embed (e * s.offset bit r)) rs +
  Spliff.total s.B (fun b => if h : b < s.B then t.src ⟨b,h⟩ (s.K.flat.rows+b) else 0)

private theorem mle_sum (rs : List E) (c : Vec) (V : Mat) (k : Nat) :
    mle (fun r => embed (c r + sumR k (fun i => V i r))) rs =
      mle (fun r => embed (c r)) rs + Spliff.total k (fun i => mle (fun r => embed (V i r)) rs) := by
  induction k with
  | zero => simp only [sumR,Spliff.total,Semiring.add_zero]
  | succ k ih =>
    have e : (fun r => embed (c r + sumR (k+1) (fun i => V i r))) = fun r =>
        embed (c r + sumR k (fun i => V i r)) + (1 : E) * embed (V k r) := by
      funext r; rw [sumR,← Int.add_assoc,Semiring.one_mul]; exact Ring.intCast_add ..
    rw [e,mle_lin,Semiring.one_mul,ih,Spliff.total,Semiring.add_assoc]

theorem terminal_auth (safe : s.Safe) (e : Int) (rs : List E) (t : Cascade s.B)
    (h : Rewound (s.probe rs) s.K.flat.rows (s.K.flat.rows+s.B) t) (bit : Bool) :
    s.terminalValue e rs t bit = mle (s.table e (s.join (s.readBlocks t)) bit) rs := by
  let V := s.readBlocks t
  let v := fun b r => ip (H s.K) (s.chunk b r) (V b)
  have eq : s.table e (s.join V) bit = fun r =>
      embed (e * s.offset bit r + sumR s.B (fun b => v b r)) := by
    funext r
    unfold table fieldRow ip n
    rw [Split.split_sum,Int.add_comm]
    apply congrArg embed
    apply congrArg (e * s.offset bit r + ·)
    apply sumR_congr_ext
    intro b _
    apply sumR_congr_ext
    intro i hi
    simp only [join,chunk,Nat.mul_add_div safe.positive,Nat.mul_add_mod,
      Nat.div_eq_of_lt hi,Nat.mod_eq_of_lt hi,Nat.add_zero]
  rw [eq,mle_sum]
  apply congrArg (mle (fun r => embed (e*s.offset bit r)) rs + ·)
  apply total_congr
  intro b hb
  have val := (recover_spec h ⟨b,hb⟩).2 (s.K.flat.rows+b) (by omega)
  simp only [probe,Nat.add_sub_cancel_left,show ¬s.K.flat.rows+b < s.K.flat.rows by omega,
    ↓reduceIte] at val
  simpa only [V,v,readBlocks,hb,↓reduceDIte] using val.symm

end Statement


/-- Commit to the mask and slope before the scalar challenge. Q0 and
Q1 bind the constant and linear terms of the masked energy. The
quadratic coefficient must vanish. -/
structure Header where
  C0 : Nat → Image
  C1 : Nat → Image
  Q0 : Image
  Q1 : Image

structure Reply (s : Statement) where
  amount : Vec
  rounds : Strategy E
  opening : List E → Cascade s.B

def combine (x y : Image) (e : Int) : Image := fun k => x k + embed e * y k

def verify (s : Statement) (u : Header) (e : Int) (t : Reply s) (rs : List E)
    (γ : Challenge s.B) (δ : Challenge 2) (c : Scalar) : Prop :=
  let p := t.opening rs
  s.Safe ∧ e.natAbs ≤ 1 ∧ rs.length = s.m ∧
  Small (H s.Q) s.amount t.amount ∧
  (∀ k, k < s.Q.flat.rows → commit s.Q t.amount k = combine u.Q0 u.Q1 e k) ∧
  verifyQuadSumcheck (embed (t.amount 0)) t.rounds (s.terminalValue e rs p false)
    (s.terminalValue e rs p true) rs ∧
  (∀ b : Fin s.B, ∀ k, k < s.K.flat.rows → p.src b k = combine (u.C0 b.val) (u.C1 b.val) e k) ∧
  verifyPath (s.probe rs) s.K.flat.rows (s.K.flat.rows+s.B) p γ δ c

def Forks (s : Statement) (u : Header) (e : Int) (t : Reply s) (rs : List E) :=
  ∀ b : Fin s.B, ∀ i : Fin 2,
    verify s u e t rs (.basis b) (.basis i) .zero ∧ verify s u e t rs (.basis b) (.basis i) .one

/-- Sampling coordinates one at a time is enforced by Strategy. The
subset of accepted paths need not contain every challenge tuple. -/
structure Tree (s : Statement) where
  header : Header
  reply : Int → Reply s
  alphabet : List E
  keep : Int → List E → Bool

def paths {s : Statement} (T : Tree s) (e : Int) :=
  (tuples T.alphabet s.m).filter (T.keep e)

def AcceptTree (s : Statement) (T : Tree s) :=
  0 < s.B ∧ T.alphabet.Nodup ∧ 0 < T.alphabet.length ∧
  ∀ e : Int, e.natAbs ≤ 1 →
    2 * s.m * T.alphabet.length^(s.m-1) < (paths T e).length ∧
    ∀ rs ∈ paths T e, Forks s T.header e (T.reply e) rs

def Break (s : Statement) :=
  (∃ z, Collision s.K.flat (H s.K) (4*radius) z) ∨
  (∃ z, Collision s.Q.flat (H s.Q) (4*s.amount) z)

def Bounded (s : Statement) (V : Mat) := ∀ b, b < s.B → Small (H s.K) radius (V b)

def Opened (s : Statement) (u : Header) (e : Int) (V : Mat) :=
  ∀ b, b < s.B → ∀ k, k < s.K.flat.rows → commit s.K (V b) k = combine (u.C0 b) (u.C1 b) e k

variable {s : Statement} {T : Tree s} {e : Int} {rs : List E}

private theorem fromForks (hb : 0 < s.B) (h : Forks s T.header e (T.reply e) rs) :
    let t := T.reply e
    let V := s.readBlocks (t.opening rs)
    s.Safe ∧ Small (H s.Q) s.amount t.amount ∧
    (∀ k, k < s.Q.flat.rows → commit s.Q t.amount k = combine T.header.Q0 T.header.Q1 e k) ∧
    Bounded s V ∧ Opened s T.header e V ∧
    passes (embed (t.amount 0)) t.rounds (s.table e (s.join V) false) (s.table e (s.join V) true) rs := by
  let t := T.reply e
  let p := t.opening rs
  obtain ⟨safe,_,_,small,qv,leaf,roots,_⟩ := (h ⟨0,hb⟩ 0).1
  have r : Rewound (s.probe rs) s.K.flat.rows (s.K.flat.rows+s.B) p := fun b i =>
    ⟨(h b i).1.2.2.2.2.2.2.2,(h b i).2.2.2.2.2.2.2.2⟩
  refine ⟨safe,small,qv,fun b hB => ?_,fun b hB k hk => ?_,?_⟩
  · simp only [Statement.readBlocks,hB,↓reduceDIte]
    exact (recover_spec r ⟨b,hB⟩).1
  · have val := (recover_spec r ⟨b,hB⟩).2 k (by omega)
    simp only [Statement.probe,hk,↓reduceIte] at val
    simp only [Statement.readBlocks,hB,↓reduceDIte]
    exact val.trans (roots ⟨b,hB⟩ k hk)
  unfold passes
  rw [← s.terminal_auth safe e rs p r false,← s.terminal_auth safe e rs p r true]
  exact leaf

private theorem collisionK {x y : Vec} (hx : Small (H s.K) (2*radius) x)
    (hy : Small (H s.K) (2*radius) y)
    (eq : ∀ k, k < s.K.flat.rows → commit s.K x k = commit s.K y k)
    (no : ¬Break s) : ∀ i, i < H s.K → x i = y i := by
  rcases bind_or_collision (K := s.K) (by decide) hx hy eq with same | z
  · exact same
  exact False.elim (no (.inl ⟨_,z⟩))

private theorem index (i : Nat) (hi : i < s.n) : i/H s.K < s.B :=
  Nat.div_lt_of_lt_mul (Nat.lt_of_lt_of_eq hi (Nat.mul_comm s.B _))

private theorem join_small (safe : s.Safe) {V : Mat} (h : Bounded s V) :
    Small s.n radius (s.join V) := fun i hi => h _ (index i hi) _ (Nat.mod_lt _ safe.positive)

private theorem table_congr {x y : Vec} (h : ∀ i, i < s.n → x i = y i) (e : Int) (bit : Bool) :
    s.table e x bit = s.table e y bit := by
  funext i
  have eq : ip s.n (s.L i) x = ip s.n (s.L i) y :=
    sumR_congr_ext _ _ _ fun j hj => congrArg (s.L i j * ·) (h j hj)
  unfold Statement.table Statement.fieldRow
  rw [eq]

private theorem count_mono {α : Type} (l : List α) (f h : α → Bool)
    (subset : ∀ x ∈ l.filter f, h x) : (l.filter f).length ≤ (l.filter h).length := by
  have eq : (l.filter h).filter f = l.filter f := by
    rw [List.filter_filter]
    apply List.filter_congr
    intro x hx
    by_cases fx : f x
    · simp [fx,subset x (List.mem_filter.mpr ⟨hx,fx⟩)]
    simp [fx]
  exact Nat.le_trans (Nat.le_of_eq (congrArg List.length eq.symm)) (List.length_filter_le ..)

private theorem branch (ac : AcceptTree s T) (no : ¬Break s) (he : e.natAbs ≤ 1) :
    let a := (T.reply e).amount
    s.Safe ∧ Small (H s.Q) s.amount a ∧
    (∀ k, k < s.Q.flat.rows → commit s.Q a k = combine T.header.Q0 T.header.Q1 e k) ∧
    ∃ V, Bounded s V ∧ Opened s T.header e V ∧ a 0 = s.energy e (s.join V) := by
  obtain ⟨hb,nd,pos,ok⟩ := ac
  obtain ⟨many,pass⟩ := ok e he
  obtain ⟨r,hr⟩ := List.exists_mem_of_ne_nil _ (show paths T e ≠ [] by
    intro empty; rw [empty] at many; simp at many)
  obtain ⟨safe,sm,q,bd,op,_⟩ := fromForks hb (pass r hr)
  let t := T.reply e
  let V := s.readBlocks (t.opening r)
  refine ⟨safe,sm,q,V,bd,op,s.lift safe e he _ (join_small safe bd) _ (sm _ safe.qpositive) ?_⟩
  apply Classical.byContradiction
  intro ne
  have cap := quadSumcheck_sound_count_le T.alphabet nd pos s.m _ t.rounds _ _ ne
  apply Nat.not_le_of_lt many
  apply Nat.le_trans _ cap
  apply count_mono
  intro rs hrs
  obtain ⟨_,_,_,bd',op',leaf⟩ := fromForks hb (pass rs hrs)
  have same (i : Nat) (hi : i < s.n) :
      s.join V i = s.join (s.readBlocks (t.opening rs)) i := by
    have b := index i hi
    apply collisionK (s := s) _ _ _ no _ (Nat.mod_lt i safe.positive)
    · exact fun j hj => Nat.le_trans (bd _ b j hj) (by decide)
    · exact fun j hj => Nat.le_trans (bd' _ b j hj) (by decide)
    exact fun k hk => (op _ b _ hk).trans (op' _ b _ hk).symm
  change passes _ _ (s.table e (s.join V) false) (s.table e (s.join V) true) rs
  rw [table_congr same e false,table_congr same e true]
  exact leaf


private theorem midpoint {K : RingKey} {a b c : Vec} {x y : Image}
    (ha : ∀ k, k < K.flat.rows → commit K a k = combine x y (-1) k)
    (hb : ∀ k, k < K.flat.rows → commit K b k = combine x y 0 k)
    (hc : ∀ k, k < K.flat.rows → commit K c k = combine x y 1 k) :
    ∀ k, k < K.flat.rows → commit K (lin a c 1) k = commit K (lin b b 1) k := by
  intro k hk
  rw [commit_lin,commit_lin,ha k hk,hb k hk,hc k hk]
  unfold combine
  rw [show embed 1 = 1 by decide +kernel,show embed 0 = 0 by decide +kernel,
      show embed (-1) = -1 by decide +kernel]
  exact (show ∀ {X : Type} [CommRing X] (u v : X),
    (u + -1*v) + 1*(u+1*v) = (u+0*v) + 1*(u+0*v) by intros; grind only) _ _

private theorem sum_size {n b : Nat} {x y : Vec} (a : Small n b x) (h : Small n b y) :
    Small n (2*b) (lin x y 1) := by
  intro i hi
  have := a i hi
  have := h i hi
  simp only [lin,Int.one_mul]
  omega

private theorem energy_second (s : Statement) (a b c : Vec)
    (h : ∀ i, i < s.n → a i + c i = b i + b i) :
    s.energy (-1) a + s.energy 1 c =
      s.energy 0 b + s.energy 0 b + 2 * s.energy 1 (fun i => c i - b i) := by
  have ipmid (v : Vec) : ip s.n v a + ip s.n v c = ip s.n v b + ip s.n v b := by
    unfold ip
    rw [← sumR_add_ext,← sumR_add_ext]
    apply sumR_congr_ext
    intro i hi
    rw [← Int.mul_add,← Int.mul_add,h i hi]
  unfold Statement.energy ip
  rw [← sumR_add_ext,← sumR_add_ext,← sumR_mul_left_ext,← sumR_add_ext]
  apply sumR_congr_ext
  intro i _
  unfold Statement.fieldRow
  rw [ip_difference]
  have hm := ipmid (s.L i)
  rw [show ip s.n (s.L i) a = ip s.n (s.L i) b + ip s.n (s.L i) b - ip s.n (s.L i) c by omega]
  grind only

end PM

open PM Spliff.Circuits in
/-- Special soundness of the public-coin PM60 protocol. The three
outer replies share their header. Within a reply all sumcheck paths
share the same polynomial strategy. All digit and Schnorr forks share
their respective prefixes. No short openings or semantic links occur
in the hypothesis. -/
theorem pm60_zero_bridge_succinct_composed_soundness (s : Statement) (T : Tree s)
    (accepted : AcceptTree s T) :
    (∃ w, evalCone s.d s.input s.output w = true) ∨ Break s := by
  by_cases bad : Break s
  · exact .inr bad
  obtain ⟨safe,ma,qa,A,ba,oa,ea⟩ := branch accepted bad (e := -1) (by decide)
  obtain ⟨_,mb,qb,B,bb,ob,eb⟩ := branch accepted bad (e := 0) (by decide)
  obtain ⟨_,mc,qc,C,bc,oc,ec⟩ := branch accepted bad (e := 1) (by decide)
  have hm (i : Nat) (hi : i < s.n) : s.join A i + s.join C i = s.join B i + s.join B i := by
    have bj := PM.index i hi
    have h := collisionK (s := s) (sum_size (ba _ bj) (bc _ bj))
      (sum_size (bb _ bj) (bb _ bj)) (midpoint (oa _ bj) (ob _ bj) (oc _ bj)) bad
      (i % H s.K) (Nat.mod_lt _ safe.positive)
    simpa only [lin,Int.one_mul,Statement.join] using h
  have size : 2*(2*s.amount) < P60 := by have := safe.scalar; omega
  rcases bind_or_collision (K := s.Q) size (sum_size ma mc) (sum_size mb mb)
      (midpoint qa qb qc) with same | col
  · have q := same 0 safe.qpositive
    simp only [lin,Int.one_mul,ea,eb,ec] at q
    have eq := energy_second s (s.join A) (s.join B) (s.join C) hm
    exact .inl ⟨_,s.executes safe (fun i => s.join C i - s.join B i) (by omega)⟩
  exact .inr (.inr ⟨_,by rw [show 4*s.amount = 2*(2*s.amount) by omega]; exact col⟩)

#print axioms pm60_zero_bridge_succinct_composed_soundness


namespace PM
open Slot Spliff.Circuits Spliff.System
attribute [local instance] Ring.intCast Semiring.natCast

theorem expanded_key (K : RingKey) (x : Vec) (k : Nat) (hk : k < 64*K.rank) :
    k < K.flat.rows ∧ commit K x k =
    embed (sumR K.width fun j => sumR 64 fun i =>
      rot (fun l => ((K.entry (k/64) j ⟨l%64,Nat.mod_lt _ (by decide)⟩).val : Int)) (k%64) i *
        x (64*j+i)) := by
  refine ⟨hk,?_⟩
  unfold commit ip H
  rw [Nat.mul_comm,Split.split_sum]
  apply congrArg embed
  apply sumR_congr_ext
  intro j _
  apply sumR_congr_ext
  intro i hi
  simp only [RingKey.flat,Nat.mul_add_div (by decide : 0 < 64),Nat.mul_add_mod,
    Nat.div_eq_of_lt hi,Nat.mod_eq_of_lt hi,Nat.add_zero]

def coefficients : Scalar → Poly
  | .zero => fun _ => 0
  | .one => fun i => if i.val = 0 then 1 else 0
  | .poly c _ => c

theorem coefficients_bound (a : Scalar) : short (coefficients a) := by
  cases a with
  | zero => intro _; exact Nat.zero_le _
  | one => intro i; simp only [coefficients]; split <;> decide
  | poly c h => exact h

theorem scalar_units (c d : Scalar) (ne : coefficients c ≠ coefficients d) :
    let f := intToRq P60 64 (fun i => coefficients c i - coefficients d i)
    let u := invRq P60 3 ZETA16 f
    mulRq P60 64 f u = oneRq P60 64 ∧ mulRq P60 64 u f = oneRq P60 64 :=
  challenge_units _ _ (coefficients_bound c) (coefficients_bound d) ne

/-- In the block commitments the prover cannot choose the rotated rows. -/
theorem fold_public {B : Nat} (v : Fin B → Image) (x y : Fin B → Nat → Image)
    (γ : Challenge B) (rows k : Nat) (hk : k < rows) :
    fold rows v x γ k = fold rows v y γ k := by
  have orbitEq (i : Fin B) (s : Nat) : orbit rows (v i) (x i) s k =
      orbit rows (v i) (y i) s k := by simp only [orbit,hk,↓reduceIte]
  cases γ with
  | basis b => rfl
  | dense a =>
    have eq (i : Fin B) : action (a i) rows (v i) (x i) k = action (a i) rows (v i) (y i) k := by
      cases a i <;> simp only [action,orbitEq]
    simp only [fold,eq]

theorem kept_paths {s : Statement} (T : Tree s) (e : Int) (rs : List E) :
    rs ∈ paths T e ↔ rs ∈ tuples T.alphabet s.m ∧ T.keep e rs := List.mem_filter

/-- A two-block example with a witness-dependent row and a public output. -/
def oneBit : Statement :=
  let K : RingKey := ⟨1,1,fun _ _ i => if i.val = 0 then 1 else 0⟩
  ⟨⟨"bit",1,0,0,[2],[2],[]⟩,fun _ => false,fun _ => true,2,K,K,1,33025,2^32⟩

theorem oneBit_safe : oneBit.Safe := by
  constructor
  · decide
  · decide
  · decide
  · decide
  · decide
  · decide
  · intro i hi bit
    change i < 2 at hi
    have cases : i = 0 ∨ i = 1 := by omega
    rcases cases with rfl|rfl <;> cases bit <;> decide +kernel
  · decide
  · decide


/-! ## Honest messages, including the digit table and terminal mask -/

def low (x : Vec) : Vec := fun i => (x i+128)%257-128
def high (x : Vec) : Vec := fun i => (x i+128)/257
def digits (x : Vec) (d : Fin 2) : Vec := if d.val = 0 then low x else high x

theorem recompose (x : Vec) : lin (digits x 0) (digits x 1) 257 = x := by
  funext i
  change (x i+128)%257-128 + 257*((x i+128)/257) = x i
  omega

theorem digit_range {n : Nat} {x : Vec} (h : Small n radius x) (d : Fin 2) :
    Small n 128 (digits x d) := by
  intro i hi
  have hx := h i hi
  unfold radius at hx
  unfold digits low high
  split <;> dsimp only <;> omega

def rotated (x : Vec) (s : Nat) : Vec := fun k => rot x k s
def act (c : Scalar) (x : Vec) : Vec :=
  match c with
  | .zero => fun _ => 0
  | .one => x
  | .poly u _ => fun i => sumR 64 fun j =>
      u ⟨j%64,Nat.mod_lt _ (by decide)⟩ * rotated x j i

def foldVec {n : Nat} (W : Fin n → Vec) : Challenge n → Vec
  | .basis b => W b
  | .dense γ => fun i => (List.finRange n).foldr (fun j y => act (γ j) (W j) i + y) 0

def mask (x : Vec) : Vec := fun i => -(x i / 2)
def schnorr {n : Nat} (P : Probe n) (x : Vec) : Schnorr where
  t := P.run (mask x)
  shifts j := P.run (rotated x j)
  response c := lin (mask x) (act c x) 1

def cascade {B n : Nat} (P : Probe n) (V : Fin B → Vec) : Cascade B where
  src b := P.run (V b)
  shifts b j := P.run (rotated (V b) j)
  digits γ d := P.run (digits (foldVec V γ) d)
  digitShifts γ d j := P.run (rotated (digits (foldVec V γ) d) j)
  leaf γ δ := schnorr P (foldVec (digits (foldVec V γ)) δ)

theorem honest_opening {n B : Nat} (P : Probe n) (rows size : Nat) (V : Fin B → Vec)
    (bd : ∀ b, Small n radius (V b)) : Rewound P rows size (cascade P V) := by
  intro b d
  let x := digits (V b) d
  have small : Small n 128 x := digit_range (bd b) d
  have link (k : Nat) (_ : k < size) : P.run (V b) k =
      P.run (digits (V b) 0) k + embed 257 * P.run (digits (V b) 1) k := by
    rw [← P.linear,recompose]
  constructor
  · refine ⟨link,?_,?_⟩
    · change Small n 64 (lin (mask x) (fun _ => 0) 1)
      intro i hi
      have := small i hi
      simp only [lin,mask,Int.mul_zero,Int.add_zero]; omega
    · intro k _
      change P.run (lin (mask x) (fun _ => 0) 1) k = P.run (mask x) k + 0
      rw [show lin (mask x) (fun _ => 0) 1 = mask x by funext i; simp [lin],Semiring.add_zero]
  · refine ⟨link,?_,?_⟩
    · change Small n 64 (lin (mask x) x 1)
      intro i hi
      have := small i hi
      unfold lin mask; omega
    · intro k _
      change P.run (lin (mask x) x 1) k = P.run (mask x) k + P.run x k
      rw [P.linear,show embed 1 = 1 by decide +kernel,Semiring.one_mul]

theorem honest_recover {n B : Nat} (P : Probe n) (V : Fin B → Vec) (b : Fin B) :
    recover (cascade P V) b = V b := by
  have d (x : Vec) : digit (schnorr P x) = x := by
    funext i
    change (mask x i + 1 * x i) + -1 * (mask x i + 1*0) = x i
    omega
  change lin (digit (schnorr P (digits (V b) 0))) (digit (schnorr P (digits (V b) 1))) 257 = V b
  rw [d,d,recompose]

/-- The first component contains the blocks, including blinding
coordinates in the padded tail. The second supplies opening randomness
for the two scalar commitments. Its coordinate zero is overwritten. -/
abbrev Tape := Mat × Vec

@[inline] def shift (y x : Tape) (e : Int) : Tape := (fun b => lin (y.1 b) (x.1 b) e,lin y.2 x.2 e)
def replace0 (v : Vec) (a : Int) : Vec := fun i => if i = 0 then a else v i
def amount (s : Statement) (e : Int) (z : Tape) :=
  replace0 z.2 (s.energy e (s.join z.1))

def slope (s : Statement) (x y : Tape) := replace0 x.2
  (s.energy 1 (s.join (shift y x 1).1) - s.energy 0 (s.join y.1))

def header (s : Statement) (x y : Tape) : Header where
  C0 b := commit s.K (y.1 b)
  C1 b := commit s.K (x.1 b)
  Q0 := commit s.Q (amount s 0 y)
  Q1 := commit s.Q (slope s x y)

def answer (s : Statement) (e : Int) (z : Tape) : Reply s where
  amount := amount s e z
  rounds := honest s.m (s.table e (s.join z.1) false) (s.table e (s.join z.1) true)
  opening rs := cascade (s.probe rs) (fun b => z.1 b.val)

variable {s : Statement} {x y : Tape} {e : Int}

theorem valid_energy (safe : s.Safe) (ok : evalCone s.d s.input s.output (s.join x.1) = true) :
    s.energy 1 (s.join x.1) = 0 := by
  let w := s.join x.1
  obtain ⟨bits,ports⟩ := (evalCone_iff_linear_and_ports s.d s.input (fun _ => s.input)
    (fun _ => s.output) 0 w safe.rows safe.ties (fun _ _ => rfl)).mp ok
  have pad (v : Vec) : ip s.n (fun i => if i < s.d.n then v i else 0) w = ip s.d.n v w := by
    have aux (n : Nat) (hn : s.d.n ≤ n) :
        ip n (fun i => if i < s.d.n then v i else 0) w = ip s.d.n v w := by
      induction n with
      | zero =>
        have hz : s.d.n = 0 := by omega
        rw [hz]; rfl
      | succ n ih =>
        by_cases eq : s.d.n = n+1
        · rw [← eq]
          exact sumR_congr_ext _ _ _ fun i hi => by simp [hi]
        have le : s.d.n ≤ n := by omega
        unfold ip at *
        simp only [sumR,ite_eq_right (by omega : ¬n < s.d.n),Int.zero_mul,Int.add_zero]
        exact ih le
    exact aux _ safe.width
  have term (i : Nat) : s.fieldRow 1 w false i * s.fieldRow 1 w true i = 0 := by
    by_cases live : i < s.d.n
    · have b := bits i live
      change ip _ _ w + coneConstVec s.d s.input i = 0 ∨
        ip _ _ w + coneConstVec s.d s.input i = 1 at b
      simp only [Statement.fieldRow,Statement.L,Statement.offset,live,Bool.false_eq_true,↓reduceIte,
        Int.one_mul,Int.sub_zero]
      rw [show ip s.n (paddedConeLinearOp s.d s.input i) w = _ from pad (coneLinearOp s.d s.input i)]
      apply Int.mul_eq_zero.mpr
      omega
    by_cases port : i-s.d.n < s.ports
    · have h : ip s.d.n (conePubMatrix s.d s.input (i-s.d.n)) w = s.target (i-s.d.n) :=
        ports _ port
      simp only [Statement.fieldRow,Statement.L,Statement.offset,live,port,↓reduceIte,
        Int.one_mul]
      rw [show ip s.n (paddedConePubMatrix s.d s.input (i-s.d.n)) w = _ from pad (conePubMatrix s.d s.input (i-s.d.n)),h]
      grind only
    have zz (n : Nat) : sumR n (fun _ => 0) = 0 := by induction n <;> simp_all only [sumR,Int.add_zero]
    simp [Statement.fieldRow,Statement.L,Statement.offset,live,port,ip,zz]
  unfold Statement.energy ip
  change sumR (2^s.m) (fun i => s.fieldRow 1 w false i * s.fieldRow 1 w true i) = 0
  simp only [term]
  generalize 2^s.m = n
  induction n <;> simp_all only [sumR,Int.add_zero]

theorem amount_shift (safe : s.Safe) (ok : evalCone s.d s.input s.output (s.join x.1) = true)
    (y : Tape) (he : e.natAbs ≤ 1) :
    amount s e (shift y x e) = lin (amount s 0 y) (slope s x y) e := by
  funext i
  by_cases h : i = 0
  case neg => simp [amount,replace0,slope,h,lin,shift]
  subst i
  change s.energy e (s.join (shift y x e).1) = s.energy 0 (s.join y.1) +
    e*(s.energy 1 (s.join (shift y x 1).1) - s.energy 0 (s.join y.1))
  have cases : e = -1 ∨ e = 0 ∨ e = 1 := by omega
  rcases cases with rfl|rfl|rfl
  · have identity := energy_second s (s.join (shift y x (-1)).1) (s.join y.1) (s.join (shift y x 1).1)
      (by intro i _; unfold Statement.join shift lin; dsimp; omega)
    have d : (fun i => s.join (shift y x 1).1 i - s.join y.1 i) = s.join x.1 := by
      funext i; simp [Statement.join,shift,lin]; omega
    rw [d,valid_energy safe ok] at identity
    omega
  · have z : shift y x 0 = y := by
      apply Prod.ext
      · funext b i; simp [shift,lin]
      funext i; simp [shift,lin]
    rw [z]; omega
  omega


theorem honest_forks (safe : s.Safe) (ok : evalCone s.d s.input s.output (s.join x.1) = true)
    (y : Tape) (he : e.natAbs ≤ 1) (rs : List E) (len : rs.length = s.m)
    (bd : Bounded s (shift y x e).1) (amt : Small (H s.Q) s.amount (amount s e (shift y x e))) :
    Forks s (header s x y) e (answer s e (shift y x e)) rs := by
  let z := shift y x e
  let v : Fin s.B → Vec := fun b => z.1 b.val
  let t := answer s e z
  let P := s.probe rs
  have h := honest_opening P s.K.flat.rows (s.K.flat.rows+s.B) v (fun b => bd b.val b.isLt)
  have hv (bit : Bool) : s.terminalValue e rs (t.opening rs) bit =
      mle (s.table e (s.join z.1) bit) rs := by
    change s.terminalValue e rs (cascade P v) bit = _
    rw [s.terminal_auth safe e rs _ h]
    apply congrArg (fun f => mle f rs)
    apply table_congr
    intro i hi
    have bj := index i hi
    change s.join (s.readBlocks (cascade P v)) i = _
    simp only [Statement.join,Statement.readBlocks,bj,↓reduceDIte,honest_recover]
    rfl
  have sc : verifyQuadSumcheck (embed (t.amount 0)) t.rounds
      (s.terminalValue e rs (t.opening rs) false) (s.terminalValue e rs (t.opening rs) true) rs := by
    rw [hv,hv]
    have hsc := honest_complete (s.table e (s.join z.1) false) (s.table e (s.join z.1) true) rs
    rw [len] at hsc
    change verifyQuadSumcheck (embed (s.energy e (s.join z.1))) _ _ _ _ = true
    rw [Statement.energy,← inner_cast]
    exact hsc
  have qa (k : Nat) (_ : k < s.Q.flat.rows) : commit s.Q t.amount k =
      combine (header s x y).Q0 (header s x y).Q1 e k := by
    change commit s.Q (amount s e (shift y x e)) k = _
    rw [amount_shift safe ok y he,commit_lin]; rfl
  have ca (b : Fin s.B) (k : Nat) (hk : k < s.K.flat.rows) : (t.opening rs).src b k =
      combine ((header s x y).C0 b.val) ((header s x y).C1 b.val) e k := by
    change (s.probe rs).run (z.1 b.val) k = _
    simp only [Statement.probe,hk,↓reduceIte]
    exact commit_lin ..
  intro b i
  exact ⟨⟨safe,he,len,amt,qa,sc,ca,(h b i).1⟩,⟨safe,he,len,amt,qa,sc,ca,(h b i).2⟩⟩

theorem oneBit_accepted (e : Int) (he : e.natAbs ≤ 1) (rs : List E) (len : rs.length = 1) :
    let x : Tape := (fun _ i => if i = 0 then 1 else 0,fun _ => 0)
    let y : Tape := (fun _ _ => 0,fun _ => 0)
    Forks oneBit (header oneBit x y) e (answer oneBit e (shift y x e)) rs := by
  let x : Tape := (fun _ i => if i = 0 then 1 else 0,fun _ => 0)
  let y : Tape := (fun _ _ => 0,fun _ => 0)
  have sat : evalCone oneBit.d oneBit.input oneBit.output (oneBit.join x.1) = true := by decide +kernel
  refine honest_forks oneBit_safe sat y he rs len ?_ ?_
  · intro b _ i _
    change (0 + e * (if i = 0 then (1 : Int) else 0)).natAbs ≤ radius
    unfold radius
    split <;> omega
  · rw [amount_shift oneBit_safe sat y he]
    have a : amount oneBit 0 y = fun _ => 0 := by
      have z : oneBit.energy 0 (oneBit.join y.1) = 0 := by decide +kernel
      funext i; simp [amount,replace0,y,z]
    have b : slope oneBit x y = fun _ => 0 := by
      have z : oneBit.energy 0 (oneBit.join y.1) = 0 := by decide +kernel
      have l : oneBit.energy 1 (oneBit.join (shift y x 1).1) = 0 := by decide +kernel
      funext i; unfold slope; rw [z,l]; simp [replace0,x]
    rw [a,b]
    intro i _; simp [lin]

def oneBitTree : Tree oneBit :=
  let x : Tape := (fun _ i => if i = 0 then 1 else 0,fun _ => 0)
  let y : Tape := (fun _ _ => 0,fun _ => 0)
  ⟨header oneBit x y,fun e => answer oneBit e (shift y x e),[0,1,-1],fun _ _ => true⟩

theorem oneBit_tree_accepted : AcceptTree oneBit oneBitTree := by
  refine ⟨by decide,by decide +kernel,by decide,fun e he => ⟨?_,?_⟩⟩
  · change 2 < ((tuples ([0,1,-1] : List E) 1).filter (fun _ => true)).length
    decide +kernel
  intro rs hrs
  have h : rs ∈ tuples ([0,1,-1] : List E) 1 := (List.mem_filter.mp hrs).1
  simp [tuples] at h
  rcases h with rfl|rfl|rfl <;> exact oneBit_accepted _ he _ rfl

#print axioms oneBit_tree_accepted


/-! ## Honest-verifier simulation on successful box draws

The outer mask is applied before the sumcheck. All subsequent prover
messages, including the commitment and rotation rows, digits and the
terminal responses, are computed from the shifted tape. Only the two
slope commitments need a hiding hybrid. We compare the exact finite
counts for their real and dummy distributions, with a concrete
distinguisher. The simulator below receives no circuit witness.
-/

namespace HV

def blind (s : Statement) (w : Vec) (r : Tape) : Tape :=
  (fun b i => if i < H s.K then
    if H s.K*b+i < s.d.n then w (H s.K*b+i) else r.1 b i
    else 0, r.2)

theorem blind_sat (safe : s.Safe) {w : Vec} (ok : evalCone s.d s.input s.output w = true)
    (r : Tape) : evalCone s.d s.input s.output (s.join (blind s w r).1) = true := by
  have eq (i : Nat) (hi : i < s.d.n) : s.join (blind s w r).1 i = w i := by
    simp only [Statement.join,blind,Nat.mod_lt i safe.positive,Nat.div_add_mod,hi,↓reduceIte]
  have dot (v : Vec) : ip s.d.n v (s.join (blind s w r).1) = ip s.d.n v w :=
    sumR_congr_ext _ _ _ fun i h => congrArg (v i * ·) (eq i h)
  have sem := evalCone_iff_linear_and_ports s.d s.input (fun _ => s.input) (fun _ => s.output)
    0 (s.join (blind s w r).1) safe.rows safe.ties (fun _ _ => rfl)
  rw [sem]
  simp only [perColAffineWire,dot]
  exact (evalCone_iff_linear_and_ports s.d s.input (fun _ => s.input) (fun _ => s.output)
    0 w safe.rows safe.ties (fun _ _ => rfl)).mp ok

/-- Public commitment coordinates only. The second component is a
single scalar commitment, with independent random padding. -/
abbrev Pads (s : Statement) :=
  (Fin s.B → Fin s.K.flat.rows → E) × (Fin s.Q.flat.rows → E)

def pads (s : Statement) (a : Mat) (v : Vec) : Pads s :=
  (fun b k => commit s.K (a b.val) k.val,fun k => commit s.Q v k.val)

def combinePads (s : Statement) (p q : Pads s) (e : Int) : Pads s :=
  (fun b k => p.1 b k + embed e * q.1 b k,fun k => p.2 k + embed e * q.2 k)

/-- Include even the continuation strategy for this response. A wire
view that reads only the challenged path is a deterministic projection. -/
abbrev View (s : Statement) := Pads s × Pads s × Reply s

def real (s : Statement) (e : Int) (x y : Tape) : View s :=
  let h := header s x y
  ((fun b k => h.C0 b.val k.val,fun k => h.Q0 k.val),
   (fun b k => h.C1 b.val k.val,fun k => h.Q1 k.val),answer s e (shift y x e))

def finish (s : Statement) (e : Int) (z : Tape) (p : Pads s) : View s :=
  (combinePads s (pads s z.1 (amount s e z)) p (-e),p,answer s e z)

def message (s : Statement) (e : Int) (w : Vec) (r z : Tape) : Pads s :=
  let x := blind s w r
  pads s x.1 (slope s x (shift z x (-e)))

def dummy (s : Statement) (r : Tape) : Pads s :=
  pads s (blind s (fun _ => 0) r).1 (replace0 r.2 0)

def simulate (s : Statement) (e : Int) (r z : Tape) : View s := finish s e z (dummy s r)

theorem back (x y : Tape) (e : Int) : shift (shift y x e) x (-e) = y := by
  apply Prod.ext
  · funext b i; simp only [shift,lin]; grind only
  funext i; simp only [shift,lin]; grind only

private theorem undo (K : RingKey) (u v : Vec) (e : Int) (k : Nat) :
    commit K (lin u v e) k + embed (-e) * commit K v k = commit K u k := by
  rw [commit_lin,show embed (-e) = -embed e from Ring.intCast_neg e]
  exact (show ∀ {X : Type} [CommRing X] (a b c : X), a+b*c + -b*c = a by intros; grind only) _ _ _

theorem reconstruction (safe : s.Safe) {w : Vec} (sat : evalCone s.d s.input s.output w = true)
    (he : e.natAbs ≤ 1) (r y : Tape) :
    let z := shift y (blind s w r) e
    real s e (blind s w r) y = finish s e z (message s e w r z) := by
  have ok := blind_sat safe sat r
  simp only [real,header,finish,message,pads,combinePads,back,amount_shift safe ok y he]
  refine Prod.ext ?_ rfl
  apply Prod.ext
  · funext b k
    exact (undo s.K _ _ e k.val).symm
  funext k
  exact (undo s.Q _ _ e k.val).symm

/-- Zero tails make the box a finite set even though the vectors are
represented as functions on Nat. -/
def Box (s : Statement) (b : Nat) (u : Tape) : Prop :=
  (∀ j i, (u.1 j i).natAbs ≤ b ∧ (s.B ≤ j ∨ H s.K ≤ i → u.1 j i = 0)) ∧
  (∀ i, (u.2 i).natAbs ≤ b ∧ (H s.Q ≤ i → u.2 i = 0))

theorem unshift_box {b d : Nat} {z : Tape} (hz : Box s b z) (hx : Box s d x)
    (he : e.natAbs ≤ 1) : Box s (b+d) (shift z x (-e)) := by
  have bd (a c : Int) (ha : a.natAbs ≤ b) (hc : c.natAbs ≤ d) :
      (a + -e*c).natAbs ≤ b+d := by
    apply Nat.le_trans (Int.natAbs_add_le ..)
    rw [Int.natAbs_mul,Int.natAbs_neg]
    exact Nat.add_le_add ha (Nat.le_trans (Nat.mul_le_mul he hc) (Nat.le_of_eq (Nat.one_mul _)))
  constructor
  · intro j i
    exact ⟨bd _ _ (hz.1 j i).1 (hx.1 j i).1,fun h => by
      simp [shift,lin,(hz.1 j i).2 h,(hx.1 j i).2 h]⟩
  intro i
  exact ⟨bd _ _ (hz.2 i).1 (hx.2 i).1,fun h => by simp [shift,lin,(hz.2 i).2 h,(hx.2 i).2 h]⟩

def inside (s : Statement) (b : Nat) (z : Tape) : Bool :=
  allRangeBool s.B (fun j => allRangeBool (H s.K) (fun i => decide ((z.1 j i).natAbs ≤ b))) &&
  allRangeBool (H s.Q) (fun i => decide ((z.2 i).natAbs ≤ b))

private theorem box_shift {b d : Nat} (hy : Box s (b+d) y) (hx : Box s d x) :
    inside s b (shift y x e) ↔ Box s b (shift y x e) := by
  simp only [inside,Bool.and_eq_true,allRangeBool_eq_true_iff,decide_eq_true_eq]
  constructor
  · rintro ⟨a,c⟩
    constructor
    · intro j i
      by_cases tail : s.B ≤ j ∨ H s.K ≤ i
      · simp [shift,lin,(hy.1 j i).2 tail,(hx.1 j i).2 tail]
      exact ⟨a j (by omega) i (by omega),fun h => False.elim (tail h)⟩
    intro i
    by_cases tail : H s.Q ≤ i
    · simp [shift,lin,(hy.2 i).2 tail,(hx.2 i).2 tail]
    exact ⟨c i (by omega),fun h => False.elim (tail h)⟩
  exact fun h => ⟨fun j _ i _ => (h.1 j i).1,fun i _ => (h.2 i).1⟩

def Enumerates (s : Statement) (n : Nat) (l : List Tape) :=
  l.Nodup ∧ ∀ x, x ∈ l ↔ Box s n x

def selected (s : Statement) (e : Int) (b : Nat) (wide : List Tape) (x : Tape) :=
  wide.filter fun y => inside s b (shift y x e)

theorem accepted_uniform {b d : Nat} {wide small : List Tape}
    (hw : Enumerates s (b+d) wide) (hs : Enumerates s b small) (he : e.natAbs ≤ 1)
    (hx : Box s d x) :
    ((selected s e b wide x).map (fun y => shift y x e)).Perm small := by
  have nd : (selected s e b wide x).Nodup := List.Pairwise.filter _ hw.1
  have nd' : ((selected s e b wide x).map (fun y => shift y x e)).Nodup := by
    unfold List.Nodup
    rw [List.pairwise_map]
    exact nd.imp fun {a c} ne eq => ne (by
      have t := congrArg (fun u => shift u x (-e)) eq
      simpa only [back] using t)
  apply (List.perm_ext_iff_of_nodup nd' hs.1).mpr
  intro z
  rw [List.mem_map,hs.2]
  constructor
  · rintro ⟨y,hy,rfl⟩
    obtain ⟨mem,ok⟩ := List.mem_filter.mp hy
    exact (box_shift ((hw.2 _).mp mem) hx).mp ok
  intro hz
  have w := unshift_box hz hx he
  have eq : shift (shift z x (-e)) x e = z := by simpa only [Int.neg_neg] using back x z (-e)
  exact ⟨_,List.mem_filter.mpr ⟨(hw.2 _).mpr w,(box_shift w hx).mpr (eq.symm ▸ hz)⟩,eq⟩


private theorem inactive (s : Statement) (i j : Nat) (hj : s.d.n ≤ j) : s.L i j = 0 := by
  unfold Statement.L
  split
  · simp [paddedConeLinearOp,Nat.not_lt.mpr hj]
  split
  · simp [paddedConePubMatrix,Nat.not_lt.mpr hj]
  rfl

private theorem energy_agree {u v : Vec} (a : Int) (eq : ∀ j, j < s.d.n → u j = v j) :
    s.energy a u = s.energy a v := by
  have h (i : Nat) : ip s.n (s.L i) u = ip s.n (s.L i) v := by
    apply sumR_congr_ext
    intro j _
    by_cases live : j < s.d.n
    · rw [eq j live]
    rw [inactive s i j (by omega),Int.zero_mul,Int.zero_mul]
  have row (bit : Bool) : s.fieldRow a u bit = s.fieldRow a v bit := by
    funext i; simp only [Statement.fieldRow,h]
  rw [Statement.energy,row,row]; rfl

def zeroTape : Tape := (fun _ _ => 0,fun _ => 0)

def crossTerm (s : Statement) (e : Int) (w : Vec) (z : Tape) :=
  let x := blind s w zeroTape
  slope s x (shift z x (-e)) 0

/-- Ordinary simultaneous message hiding. Neither the masks nor any
sumcheck or digit data enter this commitment experiment. -/
def hide (s : Statement) (w : Vec) (a : Int) (r : Tape) :=
  pads s (blind s w r).1 (replace0 r.2 a)

theorem separate (s : Statement) (e : Int) (w : Vec) (r z : Tape) :
    message s e w r z = hide s w (crossTerm s e w z) r := by
  let x := blind s w r
  let t := blind s w zeroTape
  let y := shift z x (-e)
  let u := shift z t (-e)
  have same (j : Nat) (h : j < s.d.n) :
      x.1 (j/H s.K) (j%H s.K) = t.1 (j/H s.K) (j%H s.K) := by
    simp only [x,t,blind,Nat.div_add_mod,h,↓reduceIte]
  have v0 : s.energy 0 (s.join y.1) = s.energy 0 (s.join u.1) := by
    apply energy_agree
    intro j hj
    simp only [y,u,Statement.join,shift,lin,same j hj]
  have v1 : s.energy 1 (s.join (shift y x 1).1) = s.energy 1 (s.join (shift u t 1).1) := by
    apply energy_agree
    intro j hj
    simp only [y,u,Statement.join,shift,lin,same j hj]
  change pads s x.1 (slope s x y) = pads s x.1 (replace0 r.2 (slope s t u 0))
  apply congrArg (pads s x.1)
  funext i
  simp only [slope,replace0,v0,v1,↓reduceIte]
  rfl

def count {α : Type} (l : List α) (f : α → Nat) := (l.map f).sum

private theorem count_add {α : Type} (l : List α) (f g : α → Nat) :
    count l (fun x => f x + g x) = count l f + count l g := by
  induction l with
  | nil => rfl
  | cons x l ih => simp only [count,List.map_cons,List.sum_cons] at *; omega

private theorem exchange {α β : Type} (l : List α) (m : List β) (f : α → β → Nat) :
    count l (fun x => count m (f x)) = count m (fun y => count l (fun x => f x y)) := by
  induction l with
  | nil =>
    change 0 = (m.map (fun _ => 0)).sum
    induction m with
    | nil => rfl
    | cons _ _ ih => rw [List.map_cons,List.sum_cons,← ih,Nat.add_zero]
  | cons x l ih =>
    change count m (f x) + count l (fun x => count m (f x)) =
      count m (fun y => f x y + count l (fun x => f x y))
    rw [count_add,ih]

private theorem perm_sum {l m : List Nat} (p : l.Perm m) : l.sum = m.sum := by
  induction p with
  | nil => rfl
  | cons _ _ ih => simp only [List.sum_cons,ih]
  | swap => simp only [List.sum_cons]; omega
  | trans _ _ ih ih' => exact ih.trans ih'

private theorem count_congr {α : Type} (l : List α) {f g : α → Nat}
    (h : ∀ x ∈ l, f x = g x) : count l f = count l g :=
  congrArg List.sum (List.map_congr_left h)

def realCount (s : Statement) (w : Vec) (e : Int) (b : Nat) (coins wide : List Tape)
    (test : View s → Bool) :=
  count coins fun r =>
    let x := blind s w r
    count (selected s e b wide x) fun y => (test (real s e x y)).toNat

def simCount (s : Statement) (e : Int) (coins small : List Tape) (test : View s → Bool) :=
  count small fun z => count coins fun r => (test (simulate s e r z)).toNat

def hideCount (s : Statement) (coins : List Tape) (w : Vec) (a : Int) (test : Pads s → Bool) :=
  count coins fun r => (test (hide s w a r)).toNat

/-- Full-view reduction, valid for every fixed honest challenge and
every test of the entire continuation. Both counts have denominator
coins.length * small.length. A δ bound in counts on chosen-message
hiding gives a δ / coins.length bound on distinguishing probability. -/
theorem pm60_hvzk_reduction {b d : Nat} {coins wide small : List Tape} {w : Vec}
    (safe : s.Safe) (sat : evalCone s.d s.input s.output w = true)
    (hw : Enumerates s (b+d) wide) (hs : Enumerates s b small)
    (hx : ∀ r ∈ coins, Box s d (blind s w r)) (he : e.natAbs ≤ 1)
    (test : View s → Bool) :
    (∀ r ∈ coins, (selected s e b wide (blind s w r)).length = small.length) ∧
    (realCount s w e b coins wide test =
      count small (fun z => hideCount s coins w (crossTerm s e w z) (fun p => test (finish s e z p)))) ∧
    (simCount s e coins small test =
      count small (fun z => hideCount s coins (fun _ => 0) 0 (fun p => test (finish s e z p)))) := by
  refine ⟨fun r hr => ?_,?_,rfl⟩
  · simpa only [List.length_map] using (accepted_uniform hw hs he (hx r hr)).length_eq
  unfold realCount hideCount
  rw [exchange small coins]
  apply count_congr
  intro r hr
  let x := blind s w r
  let f (z : Tape) := (test (finish s e z (hide s w (crossTerm s e w z) r))).toNat
  have perm := (accepted_uniform hw hs he (hx r hr)).map f
  have sum : count (selected s e b wide x) (fun y => f (shift y x e)) = count small f := by
    unfold count
    simpa only [List.map_map,Function.comp_def,x] using perm_sum perm
  refine Eq.trans ?_ sum
  apply count_congr
  intro y _
  unfold f x
  rw [reconstruction safe sat he,separate]

def distance (a b : Nat) := (a-b)+(b-a)

private theorem count_gap {α : Type} (l : List α) (f g : α → Nat) (δ : Nat)
    (bound : ∀ x ∈ l, distance (f x) (g x) ≤ δ) :
    distance (count l f) (count l g) ≤ l.length * δ := by
  induction l with
  | nil => simp [count,distance]
  | cons a l ih =>
    have h := bound a (.head _)
    have i := ih fun x hx => bound x (List.mem_cons_of_mem _ hx)
    simp only [count,List.map_cons,List.sum_cons,List.length_cons,Nat.succ_mul,distance] at *
    omega

theorem pm60_hvzk {b d δ : Nat} {coins wide small : List Tape} {w : Vec}
    (safe : s.Safe) (sat : evalCone s.d s.input s.output w = true)
    (hw : Enumerates s (b+d) wide) (hs : Enumerates s b small)
    (hx : ∀ r ∈ coins, Box s d (blind s w r)) (he : e.natAbs ≤ 1)
    (test : View s → Bool)
    (hideBound : ∀ z ∈ small, ∀ D : Pads s → Bool,
      distance (hideCount s coins w (crossTerm s e w z) D)
        (hideCount s coins (fun _ => 0) 0 D) ≤ δ) :
    distance (realCount s w e b coins wide test) (simCount s e coins small test) ≤
      small.length * δ := by
  obtain ⟨_,r,h⟩ := pm60_hvzk_reduction safe sat hw hs hx he test
  rw [r,h]
  exact count_gap _ _ _ _ (fun z hz => hideBound z hz (fun p => test (finish s e z p)))

end HV
end PM
#print axioms PM.HV.pm60_hvzk_reduction
#print axioms PM.HV.pm60_hvzk


namespace PM

open Slot Spliff.Circuits
attribute [local instance] Ring.intCast Semiring.natCast
set_option maxHeartbeats 260000

private def twist (a : Vec) (u i : Nat) : Int :=
  if i ≤ u then a (u-i) else -a (u+64-i)

private theorem rot_block (v : Vec) (b i s : Nat) (hi : i < 64) :
    rot v (64*b+i) s = twist (fun j => v (64*b+j)) i s := by
  simp only [rot,twist,Nat.mul_add_mod,Nat.mod_eq_of_lt hi,Nat.add_sub_cancel]

private theorem twist_mul (a v : Vec) (k s : Nat) (hk : k < 64) (hs : s < 64) :
    sumR 64 (fun i => twist a k i * twist v i s) =
      (if s ≤ k then 1 else -1) *
        sumR 64 (fun j => twist a (if s ≤ k then k-s else k+64-s) j * v j) := by
  let f := fun i => twist a k i * twist v i s
  let g := fun j => (if s ≤ k then (1 : Int) else -1) *
    (twist a (if s ≤ k then k-s else k+64-s) j * v j)
  have step (i : Nat) (hi : i < 64) :
      f i = g (if s ≤ i then i-s else i+64-s) := by
    unfold f g twist
    by_cases a1 : i ≤ k <;> by_cases a2 : s ≤ i <;> by_cases a3 : s ≤ k <;>
      simp only [a1,a2,a3,↓reduceIte] <;> split <;>
      first | omega | (simp only [Int.one_mul,Int.neg_mul,Int.mul_neg,Int.neg_neg] <;>
        first | (congr 2 <;> omega) | (congr 3 <;> omega))
  have split (x y : Nat) (e : x+y=64) (w : Vec) :
      sumR 64 w = sumR x w + sumR y (fun i => w (x+i)) := by
    rw [← e,Split.sum_more]
  rw [← sumR_mul_left_ext]
  change sumR 64 f = sumR 64 g
  rw [split s (64-s) (by omega), split (64-s) s (by omega) g,Int.add_comm]
  congr 1
  · apply sumR_congr_ext
    intro i hi
    rw [step (s+i) (by omega),ite_eq_left (by omega : s ≤ s+i),Nat.add_sub_cancel_left]
  apply sumR_congr_ext
  intro i hi
  rw [step i (by omega),ite_eq_right (by omega : ¬s ≤ i),show i+64-s = 64-s+i by omega]

theorem commit_rotation (K : RingKey) (x : Vec) (k j : Nat) (hj : j < 64) :
    commit K (rotated x j) k =
      if j ≤ k%64 then commit K x (k-k%64+(k%64-j))
      else -commit K x (k-k%64+(k%64+64-j)) := by
  let a := fun b l => ((K.entry (k/64) b ⟨l%64,Nat.mod_lt _ (by decide)⟩).val : Int)
  let v := fun b i => x (64*b+i)
  have eq (r : Nat) (hr : r < 64) :
      commit K x (k-k%64+r) =
        embed (sumR K.width fun b => sumR 64 fun i => twist (a b) r i * v b i) := by
    have base : k-k%64 = 64*(k/64) := by omega
    unfold commit ip H
    rw [base,Nat.mul_comm 64 K.width,Split.split_sum]
    apply congrArg embed
    apply sumR_congr_ext
    intro b _
    apply sumR_congr_ext
    intro i hi
    simp only [RingKey.flat,Nat.mul_add_div (by decide : 0 < 64),Nat.mul_add_mod,Nat.mod_eq_of_lt hr,Nat.div_eq_of_lt hr,
      Nat.mod_eq_of_lt hi,Nat.div_eq_of_lt hi,Nat.add_zero,rot,Nat.sub_self,Nat.zero_add,twist,a,v]
  have raw : commit K (rotated x j) k =
      embed (sumR K.width fun b => sumR 64 fun i => twist (a b) (k%64) i * twist (v b) i j) := by
    unfold commit ip H
    rw [Nat.mul_comm 64 K.width,Split.split_sum]
    apply congrArg embed
    apply sumR_congr_ext
    intro b _
    apply sumR_congr_ext
    intro i hi
    rw [rotated,rot_block _ _ _ _ hi]
    simp only [RingKey.flat,Nat.mul_add_div (by decide : 0 < 64),Nat.mul_add_mod,Nat.mod_eq_of_lt hi,Nat.div_eq_of_lt hi,
      Nat.add_zero,rot,Nat.mod_mod,Nat.sub_self,Nat.zero_add,twist,a,v]
  rw [raw]
  simp only [twist_mul _ _ _ j (Nat.mod_lt k (by decide)) hj, sumR_mul_left_ext]
  split
  · rw [eq _ (by omega),Int.one_mul]
  · rw [eq _ (by omega)]
    simp only [Int.neg_mul,Int.one_mul]
    exact Ring.intCast_neg _


private theorem probe_zero {n : Nat} (P : Probe n) (k : Nat) : P.run (fun _ => 0) k = 0 := by
  have h := P.linear (fun _ => 0) (fun _ => 0) 1 k
  rw [show lin (fun _ => 0) (fun _ => 0) 1 = fun _ => 0 by funext i; simp [lin],
    show embed 1 = 1 by decide +kernel,Semiring.one_mul] at h
  exact (show ∀ {X : Type} [CommRing X] (a : X), a = a+a → a=0 by intros; grind only) _ h

theorem probe_action (s : Statement) (rs : List E) (c : Scalar) (x : Vec) (k : Nat) :
    let P := s.probe rs
    P.run (act c x) k = action c s.K.flat.rows (P.run x) (fun j => P.run (rotated x j)) k := by
  let P := s.probe rs
  have shiftEq (j : Nat) (hj : j < 64) :
      P.run (rotated x j) k = orbit s.K.flat.rows (P.run x) (fun l => P.run (rotated x l)) j k := by
    by_cases z : j = 0
    · subst j
      have hz : rotated x 0 = x := by
        funext i
        simp only [rotated,rot,Nat.zero_le,↓reduceIte,Nat.sub_zero]
        congr 1; omega
      rw [hz]; simp [orbit]
    by_cases hk : k < s.K.flat.rows
    case neg => simp [orbit,z,hk]
    have top : k-k%64+64 ≤ s.K.flat.rows := by
      change k < 64*s.K.rank at hk
      change _ ≤ 64*s.K.rank
      omega
    simp only [P,Statement.probe,hk,↓reduceIte,orbit,z,commit_rotation _ _ _ j hj]
    split <;> rename_i h
    · rw [ite_eq_left (by omega : k-k%64+(k%64-j) < s.K.flat.rows)]
    rw [ite_eq_left (by omega : k-k%64+(k%64+64-j) < s.K.flat.rows)]
  cases c with
  | zero => exact probe_zero P k
  | one => rfl
  | poly u _ =>
    let a (j : Nat) := u ⟨j%64,Nat.mod_lt _ (by decide)⟩
    let v (m i : Nat) := sumR m fun j => a j * rotated x j i
    have aux (m : Nat) (hm : m ≤ 64) :
        P.run (v m) k = Spliff.total m (fun j => embed (a j) *
          orbit s.K.flat.rows (P.run x) (fun l => P.run (rotated x l)) j k) := by
      induction m with
      | zero => exact probe_zero P k
      | succ m ih =>
        rw [show v (m+1) = lin (v m) (rotated x m) (a m) by funext i; rfl,
          P.linear,ih (by omega),shiftEq m hm,Spliff.total]
    exact aux 64 (Nat.le_refl _)

theorem fold_commit (s : Statement) (rs : List E) {B : Nat} (V : Fin B → Vec)
    (γ : Challenge B) (k : Nat) :
    let P := s.probe rs
    P.run (foldVec V γ) k =
      fold s.K.flat.rows (fun b => P.run (V b)) (fun b j => P.run (rotated (V b) j)) γ k := by
  cases γ with
  | basis _ => rfl
  | dense a =>
    let P := s.probe rs
    let v (l : List (Fin B)) (i : Nat) := l.foldr (fun j y => act (a j) (V j) i + y) 0
    have aux (l : List (Fin B)) : P.run (v l) k = l.foldr
        (fun b y => action (a b) s.K.flat.rows (P.run (V b)) (fun j => P.run (rotated (V b) j)) k + y) 0 := by
      induction l with
      | nil => exact probe_zero P k
      | cons i l ih =>
        have eq : v (i::l) = lin (act (a i) (V i)) (v l) 1 := by funext j; simp [v,lin]
        rw [eq,P.linear,ih,show embed 1 = 1 by decide +kernel,Semiring.one_mul,List.foldr_cons]
        exact congrArg (· + _) (probe_action s rs (a i) (V i) k)
    exact aux (List.finRange B)

private theorem action_small {w b : Nat} {x : Vec} (c : Scalar) (h : Small (64*w) b x) :
    Small (64*w) (64*2*b) (act c x) := by
  intro i hi
  cases c with
  | zero => exact Nat.zero_le _
  | one => exact Nat.le_trans (h i hi) (by omega)
  | poly u hu =>
    rw [Nat.mul_assoc]
    apply Split.sum_abs
    intro j hj
    rw [Int.natAbs_mul]
    apply Nat.mul_le_mul (hu _)
    simp only [rotated,rot]
    split
    · exact h _ (by omega)
    rw [Int.natAbs_neg]
    exact h _ (by omega)

private theorem fold_small {B w b : Nat} (V : Fin B → Vec) (h : ∀ i, Small (64*w) b (V i))
    (γ : Challenge B) (pos : 0 < B) : Small (64*w) (B*(64*2*b)) (foldVec V γ) := by
  intro i hi
  cases γ with
  | basis j =>
    apply Nat.le_trans (h j i hi)
    exact Nat.le_trans (by omega : b ≤ 64*2*b) (Nat.le_mul_of_pos_left _ pos)
  | dense a =>
    have aux (l : List (Fin B)) :
        (l.foldr (fun j y => act (a j) (V j) i + y) 0).natAbs ≤ l.length*(64*2*b) := by
      induction l with
      | nil => exact Nat.zero_le _
      | cons j l ih =>
        rw [List.foldr_cons,List.length_cons,Nat.succ_mul,Nat.add_comm]
        exact Nat.le_trans (Int.natAbs_add_le ..) (Nat.add_le_add (action_small (a j) (h j) i hi) ih)
    simpa only [List.length_finRange,foldVec] using aux (List.finRange B)


private theorem reply_size {w : Nat} (V : Fin 2 → Vec) (bd : ∀ d, Small (64*w) 128 (V d))
    (δ : Challenge 2) (c : Scalar) :
    let x := foldVec V δ
    Small (64*w) (responseLimit δ c) (lin (mask x) (act c x) 1) := by
  dsimp only
  have general (d : Challenge 2) (a : Scalar) :
      Small (64*w) (2^23) (lin (mask (foldVec V d)) (act a (foldVec V d)) 1) := by
    intro i hi
    have lo := fold_small V bd d (by decide)
    have u := lo i hi
    have v := action_small a lo i hi
    unfold lin mask
    omega
  cases δ with
  | dense y => exact general (.dense y) c
  | basis j =>
    cases c with
    | poly a ha => exact general (.basis j) (.poly a ha)
    | zero =>
      intro i hi
      have := bd j i hi
      change (-(V j i / 2) + 1*0).natAbs ≤ 64
      omega
    | one =>
      intro i hi
      have := bd j i hi
      change (-(V j i / 2) + 1*V j i).natAbs ≤ 64
      omega

/-- Includes both dense ring challenges. The first response must fit
the signed two-digit range. The second and terminal growth bounds are
derived from the entire polynomial alphabet. -/
theorem honest_path (s : Statement) (rs : List E) (V : Fin s.B → Vec)
    (γ : Challenge s.B) (δ : Challenge 2) (c : Scalar)
    (bd : Small (H s.K) radius (foldVec V γ)) :
    let P := s.probe rs
    verifyPath P s.K.flat.rows (s.K.flat.rows+s.B) (cascade P V) γ δ c := by
  let P := s.probe rs
  let x := foldVec V γ
  let u := foldVec (digits x) δ
  have h (i : Fin 2) : Small (H s.K) 128 (digits x i) := digit_range bd i
  refine ⟨fun k _ => ?_,reply_size _ h δ c,fun k _ => ?_⟩
  · exact (fold_commit s rs V γ k).symm.trans (show P.run x k =
        P.run (digits x 0) k + embed 257 * P.run (digits x 1) k by rw [← P.linear,recompose])
  have actEq : P.run (act c u) k = action c s.K.flat.rows
      (fold s.K.flat.rows (fun i => P.run (digits x i))
        (fun i j => P.run (rotated (digits x i) j)) δ) (fun j => P.run (rotated u j)) k := by
    have eq : P.run u = fold s.K.flat.rows (fun i => P.run (digits x i))
        (fun i j => P.run (rotated (digits x i) j)) δ :=
      funext (fold_commit s rs (digits x) δ)
    rw [← eq]
    exact probe_action ..
  change P.run (lin (mask u) (act c u) 1) k = _
  rw [P.linear,show embed 1 = 1 by decide +kernel,Semiring.one_mul,actEq]
  rfl

theorem pm60_honest_complete {s : Statement} {x : Tape} {e : Int}
    (safe : s.Safe) (hb : 0 < s.B)
    (ok : evalCone s.d s.input s.output (s.join x.1) = true)
    (y : Tape) (he : e.natAbs ≤ 1) (rs : List E) (len : rs.length = s.m)
    (bd : Bounded s (shift y x e).1) (amt : Small (H s.Q) s.amount (amount s e (shift y x e)))
    (γ : Challenge s.B) (δ : Challenge 2) (c : Scalar)
    (fit : Small (H s.K) radius (foldVec (fun b => (shift y x e).1 b.val) γ)) :
    verify s (header s x y) e (answer s e (shift y x e)) rs γ δ c := by
  obtain ⟨_,_,_,_,q,sc,cm,_⟩ := (honest_forks safe ok y he rs len bd amt ⟨0,hb⟩ 0).1
  exact ⟨safe,he,len,amt,q,sc,cm,honest_path s rs _ γ δ c fit⟩

theorem oneBit_all_challenges (e : Int) (he : e.natAbs ≤ 1) (rs : List E) (len : rs.length = 1)
    (γ : Challenge oneBit.B) (δ : Challenge 2) (c : Scalar) :
    verify oneBit oneBitTree.header e (oneBitTree.reply e) rs γ δ c := by
  let x : Tape := (fun _ i => if i = 0 then 1 else 0,fun _ => 0)
  let y : Tape := (fun _ _ => 0,fun _ => 0)
  let V : Fin oneBit.B → Vec := fun b => (shift y x e).1 b.val
  have bd (b : Fin oneBit.B) : Small (H oneBit.K) 1 (V b) := by
    intro i _
    change (0 + e * (if i = 0 then (1 : Int) else 0)).natAbs ≤ 1
    split <;> omega
  have sel := fold_small V bd γ (by decide)
  have fit : Small (H oneBit.K) radius (foldVec V γ) :=
    fun i hi => Nat.le_trans (sel i hi) (by decide)
  obtain ⟨a,b,d,f,q,sc,cm,_⟩ := (oneBit_accepted e he rs len ⟨0,by decide⟩ 0).1
  exact ⟨a,b,d,f,q,sc,cm,honest_path oneBit rs V γ δ c fit⟩

end PM

#print axioms PM.pm60_honest_complete
#print axioms PM.oneBit_all_challenges


/-! ## Concrete shared-block parameters and mixed images -/

namespace Shared

theorem int8PM60 : ChallengeAlphabet pm60Params int8ChallengeAlphabet := by
  apply ChallengeAlphabet.ofValid
  refine ⟨int8ChallengeAlphabet_nodup,?_,?_,by decide,?_⟩
  · rw [int8ChallengeAlphabet_length]; decide
  · intro x hx; exact (mem_symmBoxList_iff 127 x).mp hx
  intro d hd hi
  have h := List.all_eq_true.mp
    (show (List.range 254).all (fun i => Nat.gcd (i+1) P60 == 1) = true by decide +kernel)
    (d-1) (List.mem_range.mpr (by change d ≤ 254 at hi; omega))
  rw [Nat.sub_add_cancel hd] at h
  exact beq_iff_eq.mp h

theorem int8PM601024 : ChallengeAlphabet pm60Params1024 int8ChallengeAlphabet := int8PM60

/-- Shared key, one reused projection, independent block and column
weights. This identity concerns the public images of the actual
responses. It does not require a relation between block witnesses. -/
def mix {p : GramParams} (g : Game p) (A J M : Mat) (γ β : Vec) : Vec :=
  fun i => sumR p.tau fun j => (sumR g.B fun b => g.Z A J (matOfCols M) b j i * γ b) * β j

def imageMix {p : GramParams} (g : Game p) (T : Nat → Mat) (M : Mat) (γ β : Vec) (k : Nat) :=
  sumR p.tau fun j => (sumR g.B fun b => (sumR p.K fun a => T b a k * M j a) * γ b) * β j

theorem homomorphic_block_fold {p : GramParams} (g : Game p) (A J M : Mat) (γ β : Vec)
    (acc : verify g A J M) :
    (∀ k, k < nSis p → ip p.M (A k) (mix g A J M γ β) % (p.q : Int) =
      imageMix g (g.C A) M γ β k % (p.q : Int)) ∧
    (∀ k, k < p.nProj → ip p.M (J k) (mix g A J M γ β) % (p.q : Int) =
      imageMix g (g.Y A J) M γ β k % (p.q : Int)) := by
  have aux (T : Nat → Mat) (v : Vec) (k : Nat)
      (h : ∀ b, b < g.B → ∀ j, j < p.tau →
        ip p.M v (g.Z A J (matOfCols M) b j) % (p.q : Int) =
          (sumR p.K fun a => T b a k * M j a) % (p.q : Int)) :
      ip p.M v (mix g A J M γ β) % (p.q : Int) = imageMix g T M γ β k % (p.q : Int) := by
    let Z := g.Z A J (matOfCols M)
    let z := fun j i => sumR g.B fun b => Z b j i * γ b
    have eq := rewind% foldIp p.M p.tau v z β
    change ip p.M v (fun i => sumR p.tau fun j => z j i * β j) % (p.q : Int) = _
    rw [eq]
    apply rewind% sumMod
    intro j hj
    rw [Int.mul_comm _ (β j),Int.mul_comm _ (β j)]
    apply rewind% modMul
    have ej : ip p.M v (z j) = sumR g.B (fun b => ip p.M v (Z b j) * γ b) :=
      rewind% foldIp p.M g.B v (fun b => Z b j) γ
    rw [ej]
    apply rewind% sumMod
    intro b hb
    rw [Int.mul_comm _ (γ b),Int.mul_comm _ (γ b)]
    exact rewind% modMul _ (h b hb j hj)
  exact ⟨fun k hk => aux _ _ _ fun b hb => (block_checks g A acc b hb).2.2.1 k hk,
         fun k hk => aux _ _ _ fun b hb => (block_checks g A acc b hb).2.2.2 k hk⟩

/-- Both profiles use 128 projections per block. These are the
clearing terms before adding any other loss. -/
theorem clearing_profiles :
    108 * pm60Params.K = 27648 ∧ 27 * pm60Params1024.K = 27648 ∧
    pm60Params.nProj = 128 ∧ pm60Params1024.nProj = 128 ∧
    2^14 < 27648 ∧ 27648 < 2^15 ∧ 2 * 27648 * 127^2 < 257^4 := by decide

end Shared

namespace PM

/-- A four-plane expansion for the mixed integer response. Each
coefficient uses the balanced representatives −128 through 128. -/
theorem four_planes (z : Vec) (i : Nat) (fit : 2 * (z i).natAbs < 257^4) :
    let a := low z i
    let b := low (high z) i
    let c := low (high (high z)) i
    let d := low (high (high (high z))) i
    a.natAbs ≤ 128 ∧ b.natAbs ≤ 128 ∧ c.natAbs ≤ 128 ∧ d.natAbs ≤ 128 ∧
    high (high (high (high z))) i = 0 ∧ z i = a + 257*(b + 257*(c + 257*d)) := by
  dsimp only [low,high]
  omega

theorem mixed_four_planes {p : GramParams} (g : Shared.Game p) (A J M : Mat) (γ : Vec)
    (budget : g.B * p.K ≤ 27648) (hg : ∀ b, b < g.B → (γ b).natAbs ≤ 127)
    (j i : Nat) (hz : ∀ b, b < g.B → (g.Z A J (matOfCols M) b j i).natAbs ≤ p.K * 127) :
    let z := fun r => sumR g.B fun b => g.Z A J (matOfCols M) b j r * γ b
    z i = low z i + 257 * (low (high z) i +
      257 * (low (high (high z)) i + 257 * low (high (high (high z))) i)) := by
  let z := fun r => sumR g.B fun b => g.Z A J (matOfCols M) b j r * γ b
  have bound : (z i).natAbs ≤ g.B * (p.K * 127 * 127) := by
    apply Split.sum_abs
    intro b hb
    rw [Int.natAbs_mul]
    exact Nat.mul_le_mul (hz b hb) (hg b hb)
  rw [← Nat.mul_assoc,← Nat.mul_assoc] at bound
  exact (four_planes z i (by omega)).2.2.2.2.2

/-- Compressed quadratic round in endpoint/leading-coefficient form. -/
theorem next_claim {X : Type} [Lean.Grind.CommRing X] (q : Quad X) (claim r : X)
    (endpoints : q.eval 0 + q.eval 1 = claim) :
    q.eval r = q.c + r * ((claim-q.c-q.c) + (r-1)*q.a) := by
  unfold Quad.eval at *
  rw [← endpoints]; grind only

end PM


namespace Shared
open Spliff.Circuits Spliff.System

/-- Compile a descriptor directly into the shared experiment. Distinct
columns may request distinct outputs for the common public input. -/
def coneGame (blocks : Nat) (d : ConeDesc) (input : Nat → Bool) (out : Nat → Nat → Bool)
    (C : Mat → Nat → Mat) (Y : Mat → Mat → Nat → Mat)
    (G : Mat → Mat → Mat) (Z : Mat → Mat → Mat → Nat → Mat) :=
  pm60Game blocks ((blocks+1)*65536) (d.ties+d.outputs.length)
    (paddedConeLinearOp d input) (fun _ => coneConstVec d input)
    (paddedConePubMatrix d input) (conePubTarget d input (fun _ => input) out) C Y G Z

theorem cone_knowledge (blocks : Nat) (d : ConeDesc) (input : Nat → Bool) (out : Nat → Nat → Bool)
    (C : Mat → Nat → Mat) (Y : Mat → Mat → Nat → Mat)
    (G : Mat → Mat → Mat) (Z : Mat → Mat → Mat → Nat → Mat)
    (width : d.n ≤ (blocks+1)*65536) (height : d.rows.length = d.n) (ties : d.ties ≤ d.n)
    (keys : List Mat) (hk : 0 < keys.length) :
    let g := coneGame blocks d input out C Y G Z
    let S := int8ChallengeAlphabet
    let stat := Frac.ofDiv 256 (255^18) + Frac.ofDiv ((blocks+1)*256) (2^128) +
      epsGramExact 255 18 + Frac.ofDiv 1 (255^18)
    let gap := Frac.sub (keyAvg keys (fun A => eps g A S))
      (keyAvg keys (fun A => epsExt g A S) + stat + keyAvg keys (fun A => advCons g A S))
    (∀ A c, success g A c → ∀ a, a < 256 →
      evalCone d input (out a)
        (stack (p := pm60Params) (W (p := pm60Params) (sample g A c)) a) = true) ∧
    gap * gap ≤ keyAvg keys (fun A => advUniq g A S) := by
  let g := coneGame blocks d input out C Y G Z
  obtain ⟨_,sound,_,_,bound⟩ := shared_block_theorem3_prime_knowledge_soundness
    g _ keys hk pm60Strict int8PM60
  refine ⟨?_,?_⟩
  · intro A c ac a ha
    let w := stack (p := pm60Params) (W (p := pm60Params) (sample g A c)) a
    obtain ⟨bits,io⟩ := (sound A c ac).2 a ha
    exact (evalCone_padded_per_col_of_ports d _ input (fun _ => input) out a w width height ties
      bits io).2.1 (fun _ _ => rfl)
  rw [int8ChallengeAlphabet_length] at bound
  exact bound

/-- The repeated-attempt bound at the same descriptor, key and alphabet. -/
theorem cone_knowledge_wald_linear (blocks : Nat) (d : ConeDesc) (input : Nat → Bool)
    (out : Nat → Nat → Bool) (C : Mat → Nat → Mat) (Y : Mat → Mat → Nat → Mat)
    (G : Mat → Mat → Mat) (Z : Mat → Mat → Mat → Nat → Mat)
    (keys : List Mat) (hk : 0 < keys.length) :
    let g := coneGame blocks d input out C Y G Z
    let S := int8ChallengeAlphabet
    let stat := Frac.ofDiv 256 (255^18) + Frac.ofDiv ((blocks+1)*256) (2^128) +
      epsGramExact 255 18 + Frac.ofDiv 1 (255^18)
    (∀ A, (runUniqWald g A S).calls ≤ ((514 : Nat) : Frac)) ∧
    keyAvg keys (fun A => eps g A S) ≤
      keyAvg keys (fun A => epsExt g A S) + stat + keyAvg keys (fun A => advCons g A S) +
        keyAvg keys (fun A => advUniqWald g A S) := by
  let g := coneGame blocks d input out C Y G Z
  obtain ⟨calls,_,_,_,bound⟩ := shared_block_theorem3_prime_wald_linear_soundness
    g _ keys hk pm60Strict int8PM60
  rw [int8ChallengeAlphabet_length] at bound
  exact ⟨fun A => (calls A).2,bound⟩

end Shared

namespace PM.HV

/-- A finite product of arbitrary lists can represent a zero-extended
array, including the case of zero active coordinates. -/
private theorem arrays {α : Type} (l : List α) (zero : α) (n : Nat) :
    ∃ L : List (Nat → α), ∀ x, x ∈ L ↔
      (∀ i, i < n → x i ∈ l) ∧ ∀ i, n ≤ i → x i = zero := by
  induction n with
  | zero =>
    refine ⟨[fun _ => zero],fun x => ?_⟩
    simp only [List.mem_singleton]
    exact ⟨fun e => ⟨fun _ h => by omega,fun i _ => congrFun e i⟩,
      fun h => funext fun i => h.2 i (Nat.zero_le _)⟩
  | succ n ih =>
    obtain ⟨L,hL⟩ := ih
    refine ⟨l.flatMap fun a => L.map fun y i => if i = n then a else y i,fun x => ?_⟩
    rw [List.mem_flatMap]
    constructor
    · rintro ⟨a,ha,mem⟩
      obtain ⟨y,hy,rfl⟩ := List.mem_map.mp mem
      obtain ⟨live,tail⟩ := (hL y).mp hy
      constructor
      · intro i hi
        change (if i = n then a else y i) ∈ l
        split
        · exact ha
        exact live _ (by omega)
      intro i hi; simp only [ite_eq_right (by omega : i ≠ n)]; exact tail i (by omega)
    rintro ⟨live,tail⟩
    let y (i : Nat) := if i = n then zero else x i
    have mem : y ∈ L := by
      apply (hL _).mpr
      constructor
      · intro i hi; simp only [y,ite_eq_right (by omega : i ≠ n)]; exact live i (by omega)
      intro i hi; unfold y; split
      · rfl
      exact tail _ (by omega)
    refine ⟨x n,live n (by omega),List.mem_map.mpr ⟨y,mem,?_⟩⟩
    funext i; by_cases h : i = n <;> simp [y,h]

private theorem uniqueList {α : Type} (l : List α) : ∃ u : List α, u.Nodup ∧ ∀ a, a ∈ u ↔ a ∈ l := by
  classical
  induction l with
  | nil => exact ⟨[],List.nodup_nil,fun _ => Iff.rfl⟩
  | cons a l ih =>
    obtain ⟨u,nd,mem⟩ := ih
    by_cases h : a ∈ u
    · refine ⟨u,nd,fun b => ?_⟩
      rw [List.mem_cons,← mem]
      exact ⟨Or.inr,fun e => e.elim (fun eq => eq.symm ▸ h) id⟩
    exact ⟨a::u,List.nodup_cons.mpr ⟨h,nd⟩,fun b => by rw [List.mem_cons,List.mem_cons,mem]⟩

theorem finite_boxes (s : Statement) (b : Nat) :
    ∃ L, Enumerates s b L ∧ 0 < L.length := by
  obtain ⟨rows,hr⟩ := arrays (symmBoxList b) 0 (H s.K)
  obtain ⟨matrix,hm⟩ := arrays rows (fun _ => 0) s.B
  obtain ⟨aux,hq⟩ := arrays (symmBoxList b) 0 (H s.Q)
  obtain ⟨L,nd,mem⟩ := uniqueList (matrix.flatMap fun a => aux.map fun c => (a,c))
  have spec (x : Tape) : x ∈ L ↔ Box s b x := by
    rw [mem,List.mem_flatMap]
    constructor
    · rintro ⟨a,ha,e⟩
      obtain ⟨c,hc,rfl⟩ := List.mem_map.mp e
      obtain ⟨ma,ta⟩ := (hm _).mp ha
      obtain ⟨mc,tc⟩ := (hq _).mp hc
      constructor
      · intro j i
        change (a j i).natAbs ≤ _ ∧ (_ → a j i = 0)
        by_cases jb : j < s.B
        case neg => rw [ta j (by omega)]; simp
        obtain ⟨live,tail⟩ := (hr _).mp (ma j jb)
        by_cases hi : i < H s.K
        · have := (mem_symmBoxList_iff _ _).mp (live _ hi)
          omega
        rw [tail i (by omega)]; simp
      intro i; change (c i).natAbs ≤ _ ∧ (_ → c i = 0)
      by_cases hi : i < H s.Q
      · have := (mem_symmBoxList_iff _ _).mp (mc _ hi)
        omega
      rw [tc i (by omega)]; simp
    rintro ⟨a,c⟩
    refine ⟨x.1,(hm _).mpr ⟨?_,?_⟩,List.mem_map.mpr ⟨x.2,(hq _).mpr ⟨?_,?_⟩,rfl⟩⟩
    · intro j _
      refine (hr _).mpr ⟨fun i _ => ?_,fun i hi => (a j i).2 (.inr hi)⟩
      rw [mem_symmBoxList_iff]; have := (a j i).1; omega
    · exact fun j hj => funext fun i => (a j i).2 (.inl hj)
    · intro i _; rw [mem_symmBoxList_iff]; have := (c i).1; omega
    exact fun i => (c i).2
  have hz := (spec zeroTape).mpr (by simp [Box,zeroTape])
  exact ⟨L,⟨nd,spec⟩,List.length_pos_of_mem hz⟩


open Spliff.Circuits
variable {s : Statement}

theorem blind_box (safe : s.Safe) {w : Vec} {d : Nat} (bd : Small s.d.n d w)
    {r : Tape} (hr : Box s d r) : Box s d (blind s w r) := by
  refine ⟨fun j i => ?_,hr.2⟩
  simp only [blind]
  split
  · rename_i hi
    split
    · rename_i live
      refine ⟨bd _ live,?_⟩
      intro tail
      have lt : j < s.B := by
        have w := safe.width
        unfold Statement.n at w
        apply Classical.byContradiction
        intro bad
        have h := Nat.mul_le_mul_left (H s.K) (Nat.le_of_not_gt bad)
        rw [Nat.mul_comm _ s.B] at h
        omega
      omega
    exact hr.1 j i
  simp

/-- Exact advantage in counts for the two commitments seen by the
constructed distinguisher. It receives z as independent public randomness. -/
def padGap (s : Statement) (w : Vec) (e : Int) (coins small : List Tape)
    (D : Tape → Pads s → Bool) :=
  distance
    (count small fun z => hideCount s coins w (crossTerm s e w z) (D z))
    (count small fun z => hideCount s coins (fun _ => 0) 0 (D z))

/-- The same accepted draws pass the public verifier at all subsequent
challenges. This gives a complete finite experiment with a quantified
hiding loss and nonzero denominator. No equality of commitment laws
is needed for the reduction. -/
theorem accepted_hvzk_and_completeness {w : Vec} (b d : Nat)
    (safe : s.Safe) (hb : 0 < s.B) (sat : evalCone s.d s.input s.output w = true)
    (bd : Small s.d.n d w)
    (capacity : s.B * (64*2*b) ≤ radius)
    (scalar : 2^s.m * s.bound^2 ≤ s.amount) (pad : b ≤ s.amount) :
    ∃ coins wide small,
      Enumerates s d coins ∧ Enumerates s (b+d) wide ∧ Enumerates s b small ∧
      0 < coins.length * small.length ∧
      ∀ e : Int, e.natAbs ≤ 1 →
        (∀ r ∈ coins, let x := blind s w r
          (selected s e b wide x).length = small.length ∧
          ∀ y ∈ selected s e b wide x, ∀ rs, rs.length = s.m →
            ∀ γ δ c, verify s (header s x y) e (answer s e (shift y x e)) rs γ δ c) ∧
        ∀ test : View s → Bool,
          distance (realCount s w e b coins wide test) (simCount s e coins small test) =
            padGap s w e coins small (fun z p => test (finish s e z p)) := by
  obtain ⟨coins,hc,pc⟩ := finite_boxes s d
  obtain ⟨wide,hw,_⟩ := finite_boxes s (b+d)
  obtain ⟨small,hs,ps⟩ := finite_boxes s b
  refine ⟨coins,wide,small,hc,hw,hs,Nat.mul_pos pc ps,fun e he => ?_⟩
  have hx (r : Tape) (hr : r ∈ coins) := blind_box safe bd ((hc.2 _).mp hr)
  constructor
  · intro r hr
    have eq := (accepted_uniform hw hs he (hx r hr)).length_eq
    rw [List.length_map] at eq
    refine ⟨eq,?_⟩
    intro y hy rs len γ δ c
    let x := blind s w r
    let z := shift y x e
    obtain ⟨mem,insideBox⟩ := List.mem_filter.mp hy
    have box : Box s b z := (box_shift ((hw.2 _).mp mem) (hx r hr)).mp insideBox
    have bound : b ≤ radius := by
      have h := Nat.le_mul_of_pos_left (64*2*b) hb
      omega
    have bz : Bounded s z.1 := fun j _ i _ => Nat.le_trans (box.1 j i).1 bound
    have amt : Small (H s.Q) s.amount (amount s e z) := by
      intro i _
      unfold amount replace0
      split
      · exact Nat.le_trans (s.energy_bound safe e he _ (join_small safe bz)) scalar
      exact Nat.le_trans (box.2 i).1 pad
    have fit := fold_small (w := s.K.width) (b := b) (fun j : Fin s.B => z.1 j.val)
      (fun j i _ => (box.1 j.val i).1) γ hb
    exact pm60_honest_complete safe hb (blind_sat safe sat r) y he rs len bz amt γ δ c
      (fun i hi => Nat.le_trans (fit i hi) capacity)
  intro test
  obtain ⟨_,realEq,simEq⟩ := pm60_hvzk_reduction safe sat hw hs hx he test
  rw [realEq,simEq]
  rfl

end PM.HV

#print axioms PM.HV.accepted_hvzk_and_completeness
#print axioms Shared.cone_knowledge
#print axioms Shared.homomorphic_block_fold
#print axioms PM.HV.finite_boxes

end Spliff.SingleRingZeroBridge

open PositiveConeGram.AxiomAudit in
#assert_std_axioms
  Spliff.SingleRingZeroBridge.Replay.signed_planes
  Spliff.SingleRingZeroBridge.Replay.signed_mask
  Spliff.SingleRingZeroBridge.Replay.fold_i32
  Spliff.SingleRingZeroBridge.p60_prime
  Spliff.SingleRingZeroBridge.zeta16_order
  Spliff.SingleRingZeroBridge.pm60_word_reduction
  Spliff.SingleRingZeroBridge.pm60_signed_dot
  Spliff.SingleRingZeroBridge.pm60_tree_reduction
  Spliff.SingleRingZeroBridge.pm60_wide_reduction
  Spliff.SingleRingZeroBridge.pm60_spectrum_order
  Spliff.SingleRingZeroBridge.p60_eight_slot_splitting
  Spliff.SingleRingZeroBridge.p60_lyubashevsky_seiler
  Spliff.SingleRingZeroBridge.shared_block_theorem3_prime_knowledge_soundness
  Spliff.SingleRingZeroBridge.shared_block_theorem3_prime_wald_linear_soundness
  Spliff.SingleRingZeroBridge.Shared.cone_knowledge
  Spliff.SingleRingZeroBridge.Shared.cone_knowledge_wald_linear
  Spliff.SingleRingZeroBridge.Shared.homomorphic_block_fold
  Spliff.SingleRingZeroBridge.pm60_zero_bridge_succinct_composed_soundness
  Spliff.SingleRingZeroBridge.PM.pm60_honest_complete
  Spliff.SingleRingZeroBridge.PM.HV.pm60_hvzk_reduction
  Spliff.SingleRingZeroBridge.PM.HV.pm60_hvzk
  Spliff.SingleRingZeroBridge.PM.HV.accepted_hvzk_and_completeness

