import Spliff.UnifiedProtocol

/-!
# `Spliff.PcsSoundness` — Executable Delegated Digit-Splitting Recursive PCS & Bottom-Up AoK Soundness

Closes the pre-publication recursive PCS formalization gap (`F1`, `P0-1`, `P0-2`, `lean-a.md` `#3`):

1. **`Slot.E4` Field & Cubic/Quadratic Sumcheck Engine**:
   Establishes `Domain Slot.E4` and constructive field inversion `invE4` over
   `F_{P60}[T]/(T^4 - ZETA16)`, multilinear equality basis `eqE4`, Schwartz–Zippel MLE zero-counting
   (`mle_zero_count_le`), and `Degree 3` cubic zerocheck soundness (`cubicSumcheck_sound_count_le`)
   alongside `LeafSumcheck.quadSumcheck_sound_count_le`.
2. **Executable Delegated Recursive PCS Verifier (`verifyDelegatedPcs`)**:
   Models `SPLF60` folded recursive PCS (`columns = 3..6` and hardened 1-column `columns ∈ {3, 5}`)
   over `P60 = 2^{60} - 399`, `R_60`, and `Slot.E4`:
   - Top and intermediate `Power2Round` commitments `u_h` (`2^{28} u_hi + d_0 + 2^{15} d_1`),
   - Base-`2^{15}` witness digit planes (`wDigits ∈ {1, 2}`),
   - **Explicit per-layer signed-digit range certificates** (`|d| ≤ 2^{14}`, `|d_1| ≤ 2^{12}`)
     verified before linear batching challenges via 15-bit binary plane cubic zerochecks and
     `Power2Round` root bounds,
   - Batched `Slot.E4` linear evaluation sumchecks for `(Eq-Tree)`, `(Eq-Commit)`, `(Eq-Fold)`,
     and `(Eq-Eval)`,
   - Terminal `use_hint` (`riceK + 2` nonce drop) opening with explicit verifier norm gates
     `‖z_1‖_∞ ≤ 12 · 2^k` and `l2Sq z_1 z_2 ≤ 2 (width + rank) · 64 · 2^{2k}`.
3. **Bottom-Up Witness-Extended Knowledge Soundness (`pcs_bottom_up_aok_extraction`)**:
   Starting **solely** from executable verifier acceptance (`verifyDelegatedPcs` /
   `verifyPcsLayer` / `verifyTerminalUseHint`) across an adversarial rewound transcript tree of
   depth `L` (**zero `Short W_h` preconditions at intermediate layers**), extracts by backward
   induction `L → L - 1 → ⋯ → 0` either:
   - an extracted integer witness `W_0` opening `u_0` with **exact bounded digits (`|W_0| ≤ 2^{14}`)**
     whose multilinear evaluation equals `val_0`, or
   - an explicit **non-zero short Module-SIS collision `(layer, col)`** with
     `A_key · v ≡ 0 (mod P60)` and **`2 * ‖v‖_∞ < P60`** bounded by concrete hardness threshold
     `β_msis ≤ β_hard` (`BKZ ≥ 493 ≥ 484` at `PCS_RANK_V03 = 20`, `wDigits ≤ 2`).
4. **Constructive Falsifiability Teeth (`unbounded_pcs_layer4_forgery_witness`,
   `two_col_hop_three_fork_nowrap_blowup`)**:
   - Proves that omitting per-layer digit-range checks (`wDigits = 2`, leaf bound `B_leaf ≥ 2^{28}`)
     causes the bottom-up extracted bound at depth `L ≥ 4` to satisfy
     `2 * (2^{15 * 3} * B_leaf) > P60`, violating the MSIS non-wrap guard and admitting
     constructive non-zero `𝔽_{P60}`-linear kernel shifts `A_inner · v = 0` whenever `cols > rank`
     (proved by constructive Gaussian elimination over `F = Fin P60`).
   - Proves that stacking a 2-column ring hop (`cOp = 160`, `k ∈ {29, 30}`) above a 2-fork ring
     Schnorr opening causes the 3-fork cross-cleared norm `32 * Δγ_op * cOp^2 * √B > P60`,
     motivating 1-column terminal closure (`columns ∈ {1, 3, 5}`, `k ∈ {24, 25, 26}`).
-/

namespace Spliff.PcsSoundness

open PositiveConeGram.Gates
open PositiveConeGram.SchwartzZippel
open Spliff.PaperProofs
open Spliff.SingleRingZeroBridge
open Spliff.UnifiedProtocol
open Lean.Grind

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1600000

local macro:max "paper% " n:ident : term =>
  pure (Lean.mkIdentFrom n (Lean.mkPrivateNameCore `Spliff.PaperProofs
    (`Spliff.PaperProofs ++ n.getId)))

local macro:max "uprot% " n:ident : term =>
  pure (Lean.mkIdentFrom n (Lean.mkPrivateNameCore `Spliff.UnifiedProtocol
    (`Spliff.UnifiedProtocol ++ n.getId)))

/-! ## Section 1: `Slot.E4` Field Structure & `E4[Y]/(Y^{64} + 1)` Algebra -/

abbrev E4 := Slot.E4

/-- Unpack a 2-level tower tuple back into `E4 = F_{P60}[T]/(T^4 - ZETA16)`. -/
def unpack4 (u : Tower2 P60 2) : E4 :=
  ⟨⟨u.1.1, u.1.2⟩, ⟨u.2.1, u.2.2⟩⟩

theorem pack4_unpack4 (u : Tower2 P60 2) : Slot.pack4 (unpack4 u) = u := rfl

theorem unpack4_pack4 (x : E4) : unpack4 (Slot.pack4 x) = x := rfl

theorem pack4_inj {x y : E4} (h : Slot.pack4 x = Slot.pack4 y) : x = y :=
  congrArg unpack4 h

theorem pack4_mul (x y : E4) :
    Slot.pack4 (x * y) = towerMul P60 Slot.z 2 (Slot.pack4 x) (Slot.pack4 y) := by
  have h2 (a b : Slot.E2) : Slot.pack2 (a * b) = towerMul P60 Slot.z 1 (Slot.pack2 a) (Slot.pack2 b) := rfl
  have a2 (a b : Slot.E2) : Slot.pack2 (a + b) = towerAdd P60 1 (Slot.pack2 a) (Slot.pack2 b) := rfl
  have y2 (a : Slot.E2) : Slot.pack2 (Slot.Double.gen Slot.z * a) = towerMulY P60 Slot.z 1 (Slot.pack2 a) := by
    rw [Slot.Double.gen_mul]; rfl
  rw [Slot.Double.mul]
  unfold Slot.pack4
  dsimp only
  rw [a2, a2, y2, h2, h2, h2, h2]
  rfl

/-- Constructive field inverse in `E4 = F_{P60}[T]/(T^4 - ZETA16)` (`0⁻¹ = 0`). -/
def invE4 (x : E4) : E4 :=
  if x = 0 then 0 else unpack4 (towerInv P60 Slot.z 2 (Slot.pack4 x))

theorem invE4_spec (x : E4) (hx : x ≠ 0) :
    invE4 x * x = 1 ∧ x * invE4 x = 1 := by
  have ns (u : F) (nz : u ≠ 0) (e : modPowGen u.val ((P60 - 1) / 2) P60 ≠ 1) :=
    nonSquare_of_euler_criterion P60 (by decide) (by decide) lucas60.2 u nz (by
      intro he; apply e; rw [modPowGen_spec (by decide) u _ (by decide), he]; rfl)
  have hinv := (tower2_field_inv_spec P60 (by decide) (by decide) (by decide)
    lucas60.2 Slot.z (ns Slot.z (by decide +kernel) (by decide +kernel))
    (ns (-Slot.z) (by decide +kernel) (by decide +kernel)) 2 (Slot.pack4 x)
    (fun e => hx (pack4_inj (y := 0) e))).2.2
  have hleft : invE4 x * x = 1 := by
    unfold invE4
    rw [ite_eq_right hx]
    exact pack4_inj (by rw [pack4_mul, pack4_unpack4, hinv]; rfl)
  exact ⟨hleft, (CommSemiring.mul_comm x (invE4 x)).trans hleft⟩

instance : Domain E4 where
  distinct := fun h => (by decide : (1 : F) ≠ 0) (congrArg (fun x : E4 => x.a.a) h)
  cancel {x y} hx h := by
    have hleft := (invE4_spec x hx).1
    have t := congrArg (invE4 x * ·) h
    change invE4 x * (x * y) = invE4 x * 0 at t
    rwa [← Semiring.mul_assoc, hleft, Semiring.one_mul, Semiring.mul_zero] at t

/-- Canonical base-field embedding `F = Fin P60 ↪ E4`. -/
def embedF4 (x : F) : E4 := ⟨⟨x, 0⟩, ⟨0, 0⟩⟩

/-- Extract the 4 `F`-limbs of an `E4` element. -/
def e4Limb (x : E4) : Fin 4 → F
  | ⟨0, _⟩ => x.a.a
  | ⟨1, _⟩ => x.a.b
  | ⟨2, _⟩ => x.b.a
  | ⟨_ + 3, _⟩ => x.b.b

theorem e4_ext_limbs {x y : E4} (h : ∀ c : Fin 4, e4Limb x c = e4Limb y c) : x = y := by
  have h0 := h ⟨0, by decide⟩; have h1 := h ⟨1, by decide⟩
  have h2 := h ⟨2, by decide⟩; have h3 := h ⟨3, by decide⟩
  apply Slot.Double.ext <;> apply Slot.Double.ext <;> assumption

theorem e4Limb_add (x y : E4) (c : Fin 4) : e4Limb (x + y) c = e4Limb x c + e4Limb y c := by
  rcases c with ⟨cVal, hlt⟩
  match cVal, hlt with
  | 0, _ => rfl
  | 1, _ => rfl
  | 2, _ => rfl
  | 3, _ => rfl
  | _ + 4, h => omega

theorem e4Limb_mul_embedF4 (w : E4) (s : F) (c : Fin 4) :
    e4Limb (w * embedF4 s) c = e4Limb w c * s := by
  have hmul : w * embedF4 s = ⟨⟨w.a.a * s, w.a.b * s⟩, ⟨w.b.a * s, w.b.b * s⟩⟩ := by
    apply Slot.Double.ext <;> apply Slot.Double.ext <;>
      simp only [embedF4, Slot.Double.mul, Slot.Double.add] <;> grind only
  rw [hmul]
  rcases c with ⟨cVal, hlt⟩
  match cVal, hlt with
  | 0, _ => rfl
  | 1, _ => rfl
  | 2, _ => rfl
  | 3, _ => rfl
  | _ + 4, h => omega

theorem embedF4_zero : embedF4 0 = (0 : E4) := rfl
theorem embedF4_one : embedF4 1 = (1 : E4) := rfl

theorem embedF4_inj {x y : F} : embedF4 x = embedF4 y ↔ x = y :=
  ⟨fun h => congrArg (fun u : E4 => u.a.a) h, fun h => h ▸ rfl⟩

theorem embedF4_add (x y : F) : embedF4 (x + y) = embedF4 x + embedF4 y := by
  have ha0 : (0 : F) + 0 = 0 := Semiring.add_zero 0
  change (⟨⟨x + y, 0⟩, ⟨0, 0⟩⟩ : E4) = ⟨⟨x + y, (0 : F) + 0⟩, ⟨(0 : F) + 0, (0 : F) + 0⟩⟩
  rw [ha0]

theorem embedF4_neg (x : F) : embedF4 (-x) = -embedF4 x := by
  have hn0 : -(0 : F) = 0 := by grind only
  change (⟨⟨-x, 0⟩, ⟨0, 0⟩⟩ : E4) = ⟨⟨-x, -(0 : F)⟩, ⟨-(0 : F), -(0 : F)⟩⟩
  rw [hn0]

theorem embedF4_sub (x y : F) : embedF4 (x - y) = embedF4 x - embedF4 y := by
  change embedF4 (x - y) = embedF4 x + -embedF4 y
  rw [← embedF4_neg, ← embedF4_add]
  apply congrArg embedF4
  grind only

theorem embedF4_mul (x y : F) : embedF4 (x * y) = embedF4 x * embedF4 y := by
  have hm0 (u : F) : u * 0 = 0 := Semiring.mul_zero u
  have h0m (u : F) : 0 * u = 0 := Semiring.zero_mul u
  have ha0 (u : F) : u + 0 = u := Semiring.add_zero u
  have h0a (u : F) : 0 + u = u := by rw [AddCommMagma.add_comm, Semiring.add_zero]
  change (⟨⟨x * y, 0⟩, ⟨0, 0⟩⟩ : E4) =
    ⟨⟨x * y + Slot.z * ((0 : F) * 0) + (Slot.Double.gen Slot.z * (⟨(0 : F) * 0 + Slot.z * ((0 : F) * 0), (0 : F) * 0 + (0 : F) * 0⟩ : Slot.E2)).a,
      x * 0 + 0 * y + (Slot.Double.gen Slot.z * (⟨(0 : F) * 0 + Slot.z * ((0 : F) * 0), (0 : F) * 0 + (0 : F) * 0⟩ : Slot.E2)).b⟩,
     ⟨(x * 0 + Slot.z * ((0 : F) * 0)) + ((0 : F) * y + Slot.z * ((0 : F) * 0)),
      (x * 0 + (0 : F) * 0) + ((0 : F) * 0 + 0 * y)⟩⟩
  dsimp only [Slot.Double.gen]
  change (⟨⟨x * y, 0⟩, ⟨0, 0⟩⟩ : E4) =
    ⟨⟨(x * y + Slot.z * ((0 : F) * 0)) + ((0 : F) * ((0 : F) * 0 + Slot.z * ((0 : F) * 0)) + Slot.z * ((1 : F) * ((0 : F) * 0 + (0 : F) * 0))),
      (x * 0 + 0 * y) + ((0 : F) * ((0 : F) * 0 + (0 : F) * 0) + (1 : F) * ((0 : F) * 0 + Slot.z * ((0 : F) * 0)))⟩,
     ⟨(x * 0 + Slot.z * ((0 : F) * 0)) + ((0 : F) * y + Slot.z * ((0 : F) * 0)),
      (x * 0 + (0 : F) * 0) + ((0 : F) * 0 + 0 * y)⟩⟩
  rw [hm0, hm0, h0m, hm0, hm0, h0m, hm0, ha0, ha0, ha0, ha0, hm0, ha0]

theorem embedF4_bit_iff (x : F) :
    embedF4 x * (embedF4 x - 1) = 0 ↔ (x = 0 ∨ x = 1) := by
  constructor
  · intro h
    by_cases hx0 : x = 0
    · exact .inl hx0
    · right
      have hne : embedF4 x ≠ 0 := fun e => hx0 (embedF4_inj.mp e)
      have hsub0 : embedF4 x - 1 = 0 := Domain.cancel hne h
      have heq1 : embedF4 x = embedF4 1 := by
        rw [embedF4_one]; grind only
      exact embedF4_inj.mp heq1
  · rintro (rfl | rfl)
    · rw [embedF4_zero]; grind only
    · rw [embedF4_one]; grind only

/-- Polynomial ring `E4[Y]/(Y^{64} + 1)` used by PCS partial evaluations `Z_j`. -/
abbrev E4Poly := Fin 64 → E4

def rqToE4Poly (r : R60) : E4Poly := fun k => embedF4 (r k)

def mulE4Poly (a b : E4Poly) (k : Fin 64) : E4 :=
  Spliff.total 64 (fun i =>
    let j := if i ≤ k.val then k.val - i else k.val + 64 - i
    let term := a ⟨i % 64, Nat.mod_lt _ (by decide)⟩ * b ⟨j % 64, Nat.mod_lt _ (by decide)⟩
    if i ≤ k.val then term else -term)

private theorem sumFq_embedF4 (n : Nat) (f : Nat → F) :
    embedF4 (sumFq P60 n f) = Spliff.total n (fun i => embedF4 (f i)) := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [sumFq, Spliff.total, embedF4_add, ih]

theorem rqToE4Poly_add (a b : R60) :
    rqToE4Poly (fun k => a k + b k) = fun k => rqToE4Poly a k + rqToE4Poly b k := by
  funext k; exact embedF4_add (a k) (b k)

theorem rqToE4Poly_sub (a b : R60) :
    rqToE4Poly (fun k => a k - b k) = fun k => rqToE4Poly a k - rqToE4Poly b k := by
  funext k; exact embedF4_sub (a k) (b k)

theorem rqToE4Poly_mul (a b : R60) :
    rqToE4Poly (mulRq P60 64 a b) = mulE4Poly (rqToE4Poly a) (rqToE4Poly b) := by
  funext k
  unfold rqToE4Poly mulRq mulE4Poly
  rw [sumFq_embedF4]
  have aux : ∀ n, Spliff.total n (fun i =>
      embedF4 (let j := if i ≤ k.val then k.val - i else k.val + 64 - i
               let term := a ⟨i % 64, Nat.mod_lt _ (by decide)⟩ * b ⟨j % 64, Nat.mod_lt _ (by decide)⟩
               if i ≤ k.val then term else -term)) =
    Spliff.total n (fun i =>
      let j := if i ≤ k.val then k.val - i else k.val + 64 - i
      let term := embedF4 (a ⟨i % 64, Nat.mod_lt _ (by decide)⟩) *
                  embedF4 (b ⟨j % 64, Nat.mod_lt _ (by decide)⟩)
      if i ≤ k.val then term else -term) := by
    intro n; induction n with
    | zero => rfl
    | succ n ih =>
      rw [Spliff.total, Spliff.total, ih]
      congr 1; dsimp only; split
      · exact embedF4_mul _ _
      · rw [embedF4_neg, embedF4_mul]
  exact aux 64

theorem mulE4Poly_sub_left (a b z : E4Poly) (k : Fin 64) :
    mulE4Poly (fun i => a i - b i) z k = mulE4Poly a z k - mulE4Poly b z k := by
  unfold mulE4Poly
  have aux : ∀ n,
      Spliff.total n (fun i =>
        let j := if i ≤ k.val then k.val - i else k.val + 64 - i
        let term := (a ⟨i % 64, Nat.mod_lt _ (by decide)⟩ - b ⟨i % 64, Nat.mod_lt _ (by decide)⟩) *
          z ⟨j % 64, Nat.mod_lt _ (by decide)⟩
        if i ≤ k.val then term else -term) =
      Spliff.total n (fun i =>
        let j := if i ≤ k.val then k.val - i else k.val + 64 - i
        let term := a ⟨i % 64, Nat.mod_lt _ (by decide)⟩ * z ⟨j % 64, Nat.mod_lt _ (by decide)⟩
        if i ≤ k.val then term else -term) -
      Spliff.total n (fun i =>
        let j := if i ≤ k.val then k.val - i else k.val + 64 - i
        let term := b ⟨i % 64, Nat.mod_lt _ (by decide)⟩ * z ⟨j % 64, Nat.mod_lt _ (by decide)⟩
        if i ≤ k.val then term else -term) := by
    intro n; induction n with
    | zero => simp [Spliff.total]; grind only
    | succ n ih =>
      rw [Spliff.total, Spliff.total, Spliff.total, ih]
      dsimp only; split <;> grind only
  exact aux 64

theorem mulE4Poly_one_left (z : E4Poly) :
    mulE4Poly (rqToE4Poly (oneRq P60 64)) z = z := by
  funext k
  unfold mulE4Poly rqToE4Poly oneRq
  have h0 : Spliff.total 1 (fun i =>
      let j := if i ≤ k.val then k.val - i else k.val + 64 - i
      let term := embedF4 (if i % 64 = 0 then (1 : F) else 0) * z ⟨j % 64, Nat.mod_lt _ (by decide)⟩
      if i ≤ k.val then term else -term) = z k := by
    simp only [Spliff.total, Nat.zero_le, ↓reduceIte, Nat.zero_mod, Nat.sub_zero,
      embedF4_one, Semiring.one_mul, Nat.mod_eq_of_lt k.isLt]
    grind only
  have hrest : ∀ n : Nat, 1 ≤ n → n ≤ 64 →
      Spliff.total n (fun i =>
        let j := if i ≤ k.val then k.val - i else k.val + 64 - i
        let term := embedF4 (if i % 64 = 0 then (1 : F) else 0) * z ⟨j % 64, Nat.mod_lt _ (by decide)⟩
        if i ≤ k.val then term else -term) = z k := by
    intro n h1 h64
    induction n with
    | zero => omega
    | succ m ihm =>
      by_cases hm0 : m = 0
      · subst hm0; exact h0
      · rw [Spliff.total, ihm (by omega) (by omega)]
        have hnz : m % 64 ≠ 0 := by rw [Nat.mod_eq_of_lt (by omega)]; exact hm0
        dsimp only
        simp only [hnz, ↓reduceIte, embedF4_zero, Semiring.zero_mul]
        split <;> grind only
  exact hrest 64 (by decide) (by decide)

theorem mulE4Poly_zero_left (z : E4Poly) (k : Fin 64) :
    mulE4Poly (rqToE4Poly (zeroRq P60 64)) z k = 0 := by
  unfold mulE4Poly rqToE4Poly zeroRq
  have aux : ∀ n, Spliff.total n (fun i =>
      let j := if i ≤ k.val then k.val - i else k.val + 64 - i
      let term := embedF4 0 * z ⟨j % 64, Nat.mod_lt _ (by decide)⟩
      if i ≤ k.val then term else -term) = 0 := by
    intro n; induction n with
    | zero => rfl
    | succ n ih =>
      rw [Spliff.total, ih, embedF4_zero]
      dsimp only
      rw [Semiring.zero_mul]
      split <;> grind only
  exact aux 64

/-! ## Section 2: Multilinear `eqE4`, MLE Zero-Counting & Cubic (`Degree 3`) Zerocheck -/

/-- Little-endian multilinear Lagrange basis `eq(rs, idx)` over any commutative ring `K`. -/
def eqBasis {K : Type} [CommRing K] : List K → Nat → K
  | [], idx => if idx = 0 then 1 else 0
  | r :: rs, idx =>
    (if idx % 2 = 0 then 1 - r else r) * eqBasis rs (idx / 2)

abbrev eqE4 := @eqBasis E4 _

theorem mle_eq_total_eqBasis {K : Type} [CommRing K] (rs : List K) (f : Nat → K) :
    Spliff.mle f rs = Spliff.total (2 ^ rs.length) (fun idx => eqBasis rs idx * f idx) := by
  induction rs generalizing f with
  | nil =>
    simp only [Spliff.mle, List.length_nil, Nat.pow_zero, Spliff.total, eqBasis, ↓reduceIte]
    grind only
  | cons r rs ih =>
    rw [Spliff.mle, ih (Spliff.restrictBit r f), List.length_cons, Nat.pow_succ]
    have pairSum : ∀ n : Nat,
        Spliff.total n (fun j => eqBasis rs j * Spliff.restrictBit r f j) =
        Spliff.total (n * 2) (fun idx => eqBasis (r :: rs) idx * f idx) := by
      intro n; induction n with
      | zero => rfl
      | succ n ihn =>
        have hmul : (n + 1) * 2 = n * 2 + 1 + 1 := by omega
        rw [Spliff.total, ihn, hmul, Spliff.total, Spliff.total]
        have heven : (n * 2) % 2 = 0 ∧ (n * 2) / 2 = n := by omega
        have hodd : (n * 2 + 1) % 2 = 1 ∧ (n * 2 + 1) / 2 = n := by omega
        simp only [eqBasis, heven.1, heven.2, hodd.1, hodd.2, ↓reduceIte,
          show ¬(1 = 0) by decide, Spliff.restrictBit]
        grind only
    exact pairSum (2 ^ rs.length)

theorem eqBasis_append {K : Type} [CommRing K] (rLo rHi : List K) (j ρ : Nat)
    (hρ : ρ < 2 ^ rLo.length) :
    eqBasis (rLo ++ rHi) (j * 2 ^ rLo.length + ρ) = eqBasis rLo ρ * eqBasis rHi j := by
  induction rLo generalizing ρ with
  | nil =>
    have hρ0 : ρ = 0 := by simpa using hρ
    subst hρ0
    simp only [List.nil_append, List.length_nil, Nat.pow_zero, Nat.mul_one, Nat.add_zero,
      eqBasis, ↓reduceIte]
    grind only
  | cons r rs ih =>
    simp only [List.length_cons, Nat.pow_succ] at hρ ⊢
    have hmul2 : j * (2 ^ rs.length * 2) = 2 * (j * 2 ^ rs.length) := by ac_rfl
    have hmod : (j * (2 ^ rs.length * 2) + ρ) % 2 = ρ % 2 := by rw [hmul2]; omega
    have hdiv : (j * (2 ^ rs.length * 2) + ρ) / 2 = j * 2 ^ rs.length + ρ / 2 := by rw [hmul2]; omega
    simp only [List.cons_append, eqBasis, hmod, hdiv]
    rw [ih (ρ / 2) (by omega)]
    grind only

theorem mle_sub_const {K : Type} [CommRing K] (f : Nat → K) (c : K) (rs : List K) :
    Spliff.mle (fun i => f i - c) rs = Spliff.mle f rs - c := by
  induction rs generalizing f with
  | nil => rfl
  | cons r rs ih =>
    have hrb : Spliff.restrictBit r (fun i => f i - c) = fun i => Spliff.restrictBit r f i - c := by
      funext i; unfold Spliff.restrictBit; grind only
    rw [Spliff.mle, hrb, ih]; rfl

private theorem degree_affine {K : Type} [CommRing K] (a b : K) :
    Spliff.Degree 1 (fun x => a + x * b) := by
  intro r
  exact ⟨fun _ => b, Spliff.degree_const 0 b, fun x => by grind only⟩

/-- **Schwartz–Zippel Multilinear Zero-Count Bound**:
Over any integral domain `K`, a multilinear polynomial `mle f` that is nonzero at some
Boolean hypercube vertex `i0 < 2^m` vanishes on at most `m * |S|^{m - 1}` points of `S^m`. -/
theorem mle_zero_count_le {K : Type} [CommRing K] [DecidableEq K] [Domain K]
    (S : List K) (nd : S.Nodup) (m : Nat) (f : Nat → K)
    (hnz : ∃ i, i < 2 ^ m ∧ f i ≠ 0) :
    ((Spliff.tuples S m).filter (fun rs => decide (Spliff.mle f rs = 0))).length ≤
      m * S.length ^ (m - 1) := by
  induction m generalizing f with
  | zero =>
    obtain ⟨i, hi, hfi⟩ := hnz
    have hi0 : i = 0 := by simpa using hi
    subst hi0
    simp [Spliff.tuples, Spliff.mle, hfi]
  | succ m ih =>
    obtain ⟨i0, hi0, hfi0⟩ := hnz
    let q : Nat := i0 / 2
    have hqLt : q < 2 ^ m := by rw [Nat.pow_succ] at hi0; omega
    let bad (r : K) : Bool := decide (∀ j < 2 ^ m, Spliff.restrictBit r f j = 0)
    have hbadRoots : (S.filter bad).length ≤ 1 := by
      let lin (r : K) : K := f (2 * q) + r * (f (2 * q + 1) - f (2 * q))
      have hdeg : Spliff.Degree 1 lin := degree_affine (f (2 * q)) (f (2 * q + 1) - f (2 * q))
      apply Spliff.roots_le hdeg _ (nd.filter _)
      · intro r hr
        have hall := _root_.of_decide_eq_true (List.mem_filter.mp hr).2
        exact hall q hqLt
      · by_cases heven : i0 % 2 = 0
        · refine ⟨0, ?_⟩
          have h2q : 2 * q = i0 := by omega
          dsimp only [lin]; rw [h2q]; intro hz; apply hfi0; grind only
        · refine ⟨1, ?_⟩
          have h2q1 : 2 * q + 1 = i0 := by omega
          dsimp only [lin]; rw [h2q1]; intro hz; apply hfi0; grind only
    let cost (r : K) : Nat :=
      ((Spliff.tuples S m).filter (fun rs => decide (Spliff.mle (Spliff.restrictBit r f) rs = 0))).length
    have hexpand :
        ((Spliff.tuples S (m + 1)).filter (fun rs => decide (Spliff.mle f rs = 0))).length =
        (S.map cost).sum := by
      simp only [Spliff.tuples, List.filter_flatMap, List.length_flatMap, List.filter_map,
        List.length_map, Function.comp_def, Spliff.mle, cost]
      rfl
    rw [hexpand]
    have hcap : ∀ r, cost r ≤ if bad r then S.length ^ m else m * S.length ^ (m - 1) := by
      intro r
      split
      · rw [← Spliff.tuples_size S m]; exact List.length_filter_le ..
      · next hnb =>
        have hex : ∃ j, j < 2 ^ m ∧ Spliff.restrictBit r f j ≠ 0 := by
          apply Classical.byContradiction
          intro hno; apply hnb
          exact decide_eq_true (fun j hj => Classical.byContradiction fun ne => hno ⟨j, hj, ne⟩)
        exact ih (Spliff.restrictBit r f) hex
    apply Nat.le_trans (Spliff.sum_cap S cost bad _ _ hcap)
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

/-- Explicit degree-3 polynomial `c0 + r * (c1 + r * (c2 + r * c3))` for cubic zerocheck rounds. -/
structure Cubic (K : Type) where
  c0 : K
  c1 : K
  c2 : K
  c3 : K
  deriving Repr, DecidableEq

def Cubic.eval {K : Type} [CommRing K] (q : Cubic K) (r : K) : K :=
  q.c0 + r * (q.c1 + r * (q.c2 + r * q.c3))

theorem Cubic.degree {K : Type} [CommRing K] (q : Cubic K) : Spliff.Degree 3 q.eval := by
  intro r
  refine ⟨fun x => q.c1 + (x + r) * q.c2 + (x * x + x * r + r * r) * q.c3, ?_, fun x => ?_⟩
  · intro s
    refine ⟨fun x => q.c2 + (x + s + r) * q.c3, ?_, fun x => by grind only⟩
    intro t
    exact ⟨fun _ => q.c3, Spliff.degree_const 0 q.c3, fun x => by grind only⟩
  · unfold Cubic.eval; grind only

def Cubic.zero {K : Type} [CommRing K] : Cubic K := ⟨0, 0, 0, 0⟩

def Cubic.add {K : Type} [CommRing K] (p q : Cubic K) : Cubic K :=
  ⟨p.c0 + q.c0, p.c1 + q.c1, p.c2 + q.c2, p.c3 + q.c3⟩

def Cubic.ofLinearTriple {K : Type} [CommRing K] (a0 a1 b0 b1 d0 d1 : K) : Cubic K :=
  ⟨a0 * (b0 * d0),
   a1 * (b0 * d0) + a0 * (b1 * d0 + b0 * d1),
   a1 * (b1 * d0 + b0 * d1) + a0 * (b1 * d1),
   a1 * (b1 * d1)⟩

private theorem cubic_add_eval {K : Type} [CommRing K] (p q : Cubic K) (x : K) :
    (p.add q).eval x = p.eval x + q.eval x := by
  unfold Cubic.add Cubic.eval; grind only

private theorem cubic_triple_eval {K : Type} [CommRing K] (a0 a1 b0 b1 d0 d1 x : K) :
    (Cubic.ofLinearTriple a0 a1 b0 b1 d0 d1).eval x =
      (a0 + x * a1) * ((b0 + x * b1) * (d0 + x * d1)) := by
  unfold Cubic.ofLinearTriple Cubic.eval; grind only

def inner3 {K : Type} [CommRing K] (m : Nat) (e f g : Nat → K) : K :=
  Spliff.total (2 ^ m) (fun i => e i * (f i * g i))

def roundTrue3 {K : Type} [CommRing K] (m : Nat) (e f g : Nat → K) (x : K) : K :=
  inner3 m (Spliff.restrictBit x e) (Spliff.restrictBit x f) (Spliff.restrictBit x g)

theorem round3_sum {K : Type} [CommRing K] (m : Nat) (e f g : Nat → K) :
    roundTrue3 m e f g 0 + roundTrue3 m e f g 1 = inner3 (m + 1) e f g := by
  unfold roundTrue3 inner3
  rw [Nat.pow_succ, Nat.mul_comm _ 2]
  generalize 2 ^ m = n
  induction n with
  | zero => simp only [Spliff.total]; grind only
  | succ n ih =>
    have hmul : 2 * (n + 1) = 2 * n + 1 + 1 := by omega
    rw [hmul, Spliff.total, Spliff.total, Spliff.total, Spliff.total]
    unfold Spliff.restrictBit at *
    grind only

theorem degree_round3 {K : Type} [CommRing K] (m : Nat) (e f g : Nat → K) :
    Spliff.Degree 3 (roundTrue3 m e f g) := by
  unfold roundTrue3 inner3
  generalize 2 ^ m = n
  have hex : ∀ k : Nat, ∃ q : Cubic K, ∀ x,
      Spliff.total k (fun i =>
        Spliff.restrictBit x e i * (Spliff.restrictBit x f i * Spliff.restrictBit x g i)) =
      q.eval x := by
    intro k; induction k with
    | zero => exact ⟨Cubic.zero, fun x => by simp [Spliff.total, Cubic.zero, Cubic.eval]; grind only⟩
    | succ k ih =>
      obtain ⟨qk, hqk⟩ := ih
      let term := Cubic.ofLinearTriple
        (e (2 * k)) (e (2 * k + 1) - e (2 * k))
        (f (2 * k)) (f (2 * k + 1) - f (2 * k))
        (g (2 * k)) (g (2 * k + 1) - g (2 * k))
      refine ⟨qk.add term, fun x => ?_⟩
      rw [Spliff.total, cubic_add_eval, hqk x, cubic_triple_eval]; rfl
  obtain ⟨q, hq⟩ := hex n
  have heq : (fun x => Spliff.total n (fun i =>
      Spliff.restrictBit x e i * (Spliff.restrictBit x f i * Spliff.restrictBit x g i))) = q.eval :=
    funext hq
  rw [heq]; exact q.degree

abbrev CubicStrategy (K : Type) := List K → Cubic K

def afterCubicRound {K : Type} (P : CubicStrategy K) (r : K) : CubicStrategy K :=
  fun rs => P (r :: rs)

def verifyCubicSumcheck {K : Type} [CommRing K] [DecidableEq K]
    (claim : K) (P : CubicStrategy K) (et ft gt : K) : List K → Bool
  | [] => decide (claim = et * (ft * gt))
  | r :: rs =>
    let q := P []
    decide (q.eval 0 + q.eval 1 = claim) &&
      verifyCubicSumcheck (q.eval r) (afterCubicRound P r) et ft gt rs

def passesCubic {K : Type} [CommRing K] [DecidableEq K]
    (c : K) (P : CubicStrategy K) (e f g : Nat → K) (rs : List K) : Bool :=
  verifyCubicSumcheck c P (Spliff.mle e rs) (Spliff.mle f rs) (Spliff.mle g rs) rs

def acceptedCubic {K : Type} [CommRing K] [DecidableEq K]
    (S : List K) (m : Nat) (c : K) (P : CubicStrategy K) (e f g : Nat → K) : Nat :=
  ((Spliff.tuples S m).filter (passesCubic c P e f g)).length

/-- **Cubic (`Degree 3`) Sumcheck Soundness**:
Over any integral domain `K`, if `c ≠ ∑_{i < 2^m} e(i) * (f(i) * g(i))`, any adaptive prover
strategy `P` is accepted on at most `3 * m * |S|^{m - 1}` challenge tuples in `S^m`. -/
theorem cubicSumcheck_sound_count_le {K : Type} [CommRing K] [DecidableEq K] [Domain K]
    (S : List K) (nd : S.Nodup) (m : Nat) (c : K) (P : CubicStrategy K) (e f g : Nat → K)
    (hc : c ≠ inner3 m e f g) :
    acceptedCubic S m c P e f g ≤ 3 * m * S.length ^ (m - 1) := by
  induction m generalizing c P e f g with
  | zero =>
    simp only [inner3, Nat.pow_zero, Spliff.total, show ∀ x : K, 0 + x = x by intro x; grind only] at hc
    simp [acceptedCubic, Spliff.tuples, passesCubic, verifyCubicSumcheck, Spliff.mle, hc]
  | succ m ih =>
    let q := P []
    by_cases check : q.eval 0 + q.eval 1 = c
    · let bad := fun r => decide (q.eval r = roundTrue3 m e f g r)
      have roots : (S.filter bad).length ≤ 3 := by
        apply Spliff.roots_le (Spliff.degree_sub q.degree (degree_round3 m e f g)) _ (nd.filter _)
        · intro x hx
          have heq := _root_.of_decide_eq_true (List.mem_filter.mp hx).2
          grind only
        · apply Classical.byContradiction
          intro hn
          have eq : ∀ x, q.eval x - roundTrue3 m e f g x = 0 :=
            fun x => Classical.byContradiction fun h => hn ⟨x, h⟩
          have := eq 0; have := eq 1; have := round3_sum m e f g
          grind only
      let cost := fun r => acceptedCubic S m (q.eval r) (afterCubicRound P r)
        (Spliff.restrictBit r e) (Spliff.restrictBit r f) (Spliff.restrictBit r g)
      have hexp : acceptedCubic S (m + 1) c P e f g = (S.map cost).sum := by
        simp only [acceptedCubic, Spliff.tuples, List.filter_flatMap, List.length_flatMap,
          List.filter_map, List.length_map, cost, Function.comp_def, passesCubic, Spliff.mle,
          verifyCubicSumcheck, ← show q = P [] from rfl, check, decide_true, Bool.true_and]
        rfl
      rw [hexp]
      have cap : ∀ r, cost r ≤ if bad r then S.length ^ m else 3 * m * S.length ^ (m - 1) := by
        intro r
        split
        · rw [← Spliff.tuples_size S m]; exact List.length_filter_le ..
        · next hn => exact ih _ _ _ _ _ (fun h => hn (decide_eq_true h))
      apply Nat.le_trans (Spliff.sum_cap S cost bad _ _ cap)
      rw [Nat.add_sub_cancel]
      cases m with
      | zero =>
        simp only [Nat.pow_zero, Nat.mul_zero, Nat.zero_mul, Nat.add_zero, Nat.mul_one]
        exact roots
      | succ k =>
        have hpow : S.length * (3 * (k + 1) * S.length ^ k) = 3 * (k + 1) * S.length ^ (k + 1) := by
          rw [Nat.pow_succ]; ac_rfl
        simp only [Nat.add_sub_cancel]
        rw [hpow, show 3 * (k + 1 + 1) * S.length ^ (k + 1) =
            3 * S.length ^ (k + 1) + 3 * (k + 1) * S.length ^ (k + 1) by
          rw [Nat.mul_succ 3 (k + 1), Nat.add_comm (3 * (k + 1)) 3, Nat.add_mul]]
        exact Nat.add_le_add_right (Nat.mul_le_mul_right (S.length ^ (k + 1)) roots) _
    · change ¬ ((P []).eval 0 + (P []).eval 1 = c) at check
      have hz : ∀ r ∈ S,
          ((List.map (r :: ·) (Spliff.tuples S m)).filter (passesCubic c P e f g)).length = 0 := by
        intro r _
        rw [List.filter_map]
        have hfalse : (fun rs => passesCubic c P e f g (r :: rs)) = (fun _ => false) := by
          funext rs; simp [passesCubic, verifyCubicSumcheck, check]
        simp [Function.comp_def, hfalse]
      have hsum0 : ∀ l : List K, (∀ r ∈ l,
          ((List.map (r :: ·) (Spliff.tuples S m)).filter (passesCubic c P e f g)).length = 0) →
          (l.map fun r =>
            ((List.map (r :: ·) (Spliff.tuples S m)).filter (passesCubic c P e f g)).length).sum = 0 := by
        intro l hl; induction l with
        | nil => rfl
        | cons x xs ihx =>
          simp only [List.map_cons, List.sum_cons, hl x (.head _),
            ihx (fun y hy => hl y (.tail _ hy))]
      unfold acceptedCubic Spliff.tuples
      rw [List.filter_flatMap, List.length_flatMap, hsum0 S hz]
      exact Nat.zero_le _

/-! ## Section 3: `SPLF60` Delegated PCS Constants, `Power2Round` & Signed 15-Bit Digit Planes -/

/-- Hardened v0.3.0 universal PCS inner commitment rank (`20` `R_60` rings = `1,280` coords, `BKZ ≥ 493`). -/
def PCS_RANK_V03 : Nat := 20
/-- Legacy pre-audit PCS inner commitment rank (`12` `R_60` rings = `768` coords). -/
def PCS_RANK_LEGACY : Nat := 12
/-- Hardened block width (`1,024` rings = `65,536` coords) keeping 4-witness differences at `BKZ ≥ 493`. -/
def PCS_HARD_BLOCK : Nat := 1024
/-- Maximum legacy block width in rings (`pcs.rs::PCS_BLOCK = 2048`). -/
def PCS_BLOCK : Nat := 2048
/-- Dropped low bits in 32-bit `Power2Round` root compression (`pcs.rs::PCS_ULO_BITS = 28`). -/
def PCS_ULO_BITS : Nat := 28
/-- Signed 15-bit digit bound `2^{14} = 16,384` (`d ∈ [-16384, 16383]`, `|d| ≤ 2^{14}`). -/
def DIGIT_BOUND : Nat := 16384
/-- Signed high low-root digit bound `2^{12} = 4,096` (`d_1 ∈ [-4096, 4095]`, `|d_1| ≤ 2^{12}`). -/
def ULO_D1_BOUND : Nat := 4096
/-- Base-`2^{15}` digit radix (`32,768`). -/
def DIGIT_RADIX : Int := 32768
/-- Maximum folded 2-digit magnitude `2^{14} * (1 + 2^{15}) = 536,887,296`. -/
def B_FOLD_2DIGIT : Nat := 16384 * 32769
/-- Maximum unit-step extracted 2-digit block norm `2 * 536,887,296 = 1,073,774,592`. -/
def B_UNIT_STEP_2DIGIT : Nat := 2 * B_FOLD_2DIGIT
/-- Maximum 4-witness difference norm `4 * 536,887,296 = 2,147,549,184 < 2^{31.01}`. -/
def BETA_PCS_INF : Nat := 4 * B_FOLD_2DIGIT
/-- Concrete squared-L2 MSIS hardness threshold for `PCS_RANK_V03 = 20` (`BKZ = 493 ≥ 484`). -/
def BETA_PCS_HARD_SQ : Nat := PCS_HARD_BLOCK * 64 * (BETA_PCS_INF * BETA_PCS_INF)

theorem beta_pcs_nowrap_and_hard :
    2 * BETA_PCS_INF < P60 ∧ 4 * BETA_PCS_HARD_SQ < P60 * P60 := by
  decide

/-- Folded PCS column tag check (`columns ∈ {3, 4, 5, 6}`) and hardened 1-col subset (`{3, 5}`). -/
def checkFoldedColumnMode (columns : Nat) : Bool :=
  columns == 3 || columns == 4 || columns == 5 || columns == 6

def checkHardened1ColFolded (columns : Nat) : Bool :=
  columns == 3 || columns == 5

def checkWDigits (wDigits : Nat) : Bool :=
  wDigits == 1 || wDigits == 2

/-- `Power2Round` layer commitment `(u_hi, d_0, d_1)` representing `2^{28} u_hi + d_0 + 2^{15} d_1`. -/
structure Power2RoundRoot (pcsRank : Nat) where
  uHi : Fin pcsRank → Fin 64 → Nat
  d0  : Fin pcsRank → Fin 64 → Int
  d1  : Fin pcsRank → Fin 64 → Int

/-- Pre-challenge executable `Power2Round` range check (`u_hi < 2^{32}`, `|d_0| ≤ 2^{14}`, `|d_1| ≤ 2^{12}`). -/
def checkPower2RoundRoot {pcsRank : Nat} (u : Power2RoundRoot pcsRank) : Bool :=
  (List.finRange pcsRank).all fun r =>
    (List.finRange 64).all fun k =>
      decide (u.uHi r k < 2 ^ 32) &&
      decide ((u.d0 r k).natAbs ≤ DIGIT_BOUND) &&
      decide ((u.d1 r k).natAbs ≤ ULO_D1_BOUND)

/-- Full `R_60` commitment vector `2^{28} u_hi + d_0 + 2^{15} d_1 (mod P60)`. -/
def Power2RoundRoot.toR60 {pcsRank : Nat} (u : Power2RoundRoot pcsRank) (r : Fin pcsRank) : R60 :=
  intToRq P60 64 (fun k =>
    (2 ^ 28 : Int) * (u.uHi r k : Int) + u.d0 r k + DIGIT_RADIX * u.d1 r k)

theorem checkPower2RoundRoot_iff {pcsRank : Nat} (u : Power2RoundRoot pcsRank) :
    checkPower2RoundRoot u = true ↔
      ∀ (r : Fin pcsRank) (k : Fin 64),
        u.uHi r k < 2 ^ 32 ∧
        (u.d0 r k).natAbs ≤ DIGIT_BOUND ∧
        (u.d1 r k).natAbs ≤ ULO_D1_BOUND := by
  unfold checkPower2RoundRoot
  simp only [List.all_eq_true, Bool.and_eq_true, decide_eq_true_eq]
  constructor
  · intro h r k
    have h1 := h r (List.mem_finRange r) k (List.mem_finRange k)
    exact ⟨h1.1.1, h1.1.2, h1.2⟩
  · intro h r _ k _
    have h1 := h r k
    exact ⟨⟨h1.1, h1.2.1⟩, h1.2.2⟩

/-- Signed 15-bit integer digit `-2^{14} + ∑_{b < 15} 2^b · bit_b` (`∈ [-16384, 16383]`). -/
def digit15OfBitsInt (bits : Fin 15 → Int) : Int :=
  -(16384 : Int) + ((List.finRange 15).map fun b => ((2 ^ b.val : Nat) : Int) * bits b).sum

theorem digit15OfBitsInt_bound (bits : Fin 15 → Int)
    (hbits : ∀ b : Fin 15, bits b = 0 ∨ bits b = 1) :
    -16384 ≤ digit15OfBitsInt bits ∧ digit15OfBitsInt bits ≤ 16383 ∧
    (digit15OfBitsInt bits).natAbs ≤ DIGIT_BOUND := by
  have hb (i : Nat) (hi : i < 15) : 0 ≤ bits ⟨i, hi⟩ ∧ bits ⟨i, hi⟩ ≤ 1 := by
    rcases hbits ⟨i, hi⟩ with h0 | h1 <;> omega
  have h0 := hb 0 (by decide); have h1 := hb 1 (by decide); have h2 := hb 2 (by decide)
  have h3 := hb 3 (by decide); have h4 := hb 4 (by decide); have h5 := hb 5 (by decide)
  have h6 := hb 6 (by decide); have h7 := hb 7 (by decide); have h8 := hb 8 (by decide)
  have h9 := hb 9 (by decide); have h10 := hb 10 (by decide); have h11 := hb 11 (by decide)
  have h12 := hb 12 (by decide); have h13 := hb 13 (by decide); have h14 := hb 14 (by decide)
  have hexp : digit15OfBitsInt bits =
      -16384 + (1 * bits ⟨0, by decide⟩ + 2 * bits ⟨1, by decide⟩ + 4 * bits ⟨2, by decide⟩ +
        8 * bits ⟨3, by decide⟩ + 16 * bits ⟨4, by decide⟩ + 32 * bits ⟨5, by decide⟩ +
        64 * bits ⟨6, by decide⟩ + 128 * bits ⟨7, by decide⟩ + 256 * bits ⟨8, by decide⟩ +
        512 * bits ⟨9, by decide⟩ + 1024 * bits ⟨10, by decide⟩ + 2048 * bits ⟨11, by decide⟩ +
        4096 * bits ⟨12, by decide⟩ + 8192 * bits ⟨13, by decide⟩ + 16384 * bits ⟨14, by decide⟩) := by
    unfold digit15OfBitsInt
    have hfr : List.finRange 15 =
        [⟨0, by decide⟩, ⟨1, by decide⟩, ⟨2, by decide⟩, ⟨3, by decide⟩, ⟨4, by decide⟩,
         ⟨5, by decide⟩, ⟨6, by decide⟩, ⟨7, by decide⟩, ⟨8, by decide⟩, ⟨9, by decide⟩,
         ⟨10, by decide⟩, ⟨11, by decide⟩, ⟨12, by decide⟩, ⟨13, by decide⟩, ⟨14, by decide⟩] := rfl
    rw [hfr]
    simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil]
    grind only
  rw [hexp]
  unfold DIGIT_BOUND
  omega

/-- Recompose 1 or 2 base-`2^{15}` signed digit planes (`w = d_0` or `w = d_0 + 2^{15} d_1`). -/
def recomposeWDigits (wDigits : Nat) (d0 d1 : Int) : Int :=
  if wDigits == 1 then d0 else d0 + DIGIT_RADIX * d1

theorem recomposeWDigits_bound (wDigits : Nat) (d0 d1 : Int)
    (hw : checkWDigits wDigits = true)
    (h0 : d0.natAbs ≤ DIGIT_BOUND) (h1 : d1.natAbs ≤ DIGIT_BOUND) :
    (recomposeWDigits wDigits d0 d1).natAbs ≤ B_FOLD_2DIGIT := by
  unfold checkWDigits at hw
  unfold recomposeWDigits DIGIT_RADIX DIGIT_BOUND B_FOLD_2DIGIT at *
  rcases (Bool.or_eq_true _ _).mp hw with h | h
  · simp only [h, ↓reduceIte]; omega
  · have h2 : wDigits = 2 := beq_iff_eq.mp h
    subst h2
    simp only [show (2 == 1) = false by decide, Bool.false_eq_true, ↓reduceIte]
    have htri := Int.natAbs_add_le d0 (32768 * d1)
    rw [Int.natAbs_mul] at htri
    omega

/-! ## Section 4: Executable Recursive PCS Verifier (`verifyDelegatedPcs`) -/

/-- Public verifier key for the delegated digit-splitting `PM60` recursive PCS + terminal opening. -/
structure PcsVk where
  pcsRank   : Nat
  maxBlock  : Nat
  termRank  : Nat
  termWidth : Nat
  riceK     : Nat
  cOp       : Nat
  A_inner   : Fin pcsRank → Fin maxBlock → R60
  A_term    : Fin termRank → Fin termWidth → R60

/-- Prefix action `∑_{i < s} A_inner[r, i] · W[i]` in `R_60` (`s ≤ maxBlock`). -/
def commitInnerR60 (vk : PcsVk) {s : Nat} (hs : s ≤ vk.maxBlock)
    (W : Fin s → R60) (r : Fin vk.pcsRank) : R60 :=
  dotR60 (fun i : Fin s => vk.A_inner r ⟨i.val, Nat.lt_of_lt_of_le i.isLt hs⟩) W

/-- Integer digit table of `s` rings (`s * 64` signed coefficients). -/
abbrev RingDigits (s : Nat) := Fin s → Fin 64 → Int

def digitsToR60 {s : Nat} (W : RingDigits s) : Fin s → R60 :=
  fun i => intToRq P60 64 (W i)

/-- Flatten an `s`-ring `R_60` table into a hypercube function `Nat → E4`
(coeff `k < 64` in low 6 bits, ring `i < s` above bit 6, zero-padded outside `< s`). -/
def ringTableToCubeE4 {s : Nat} (W : Fin s → R60) (idx : Nat) : E4 :=
  if h : idx / 64 < s then
    embedF4 (W ⟨idx / 64, h⟩ ⟨idx % 64, Nat.mod_lt _ (by decide)⟩)
  else 0

/-- Multilinear evaluation of an `s`-ring table `W` at point `rPt : List E4` (`6 + logS` vars). -/
def evalDigitsMleE4 {s : Nat} (W : Fin s → R60) (rPt : List E4) : E4 :=
  Spliff.mle (ringTableToCubeE4 W) rPt

/-- `E4` contraction of a ring commitment `C : Fin pcsRank → R60` against `(η, u)`:
`∑_{r < pcsRank, k < 64} η[r] * u[k] * C[r, k]`. -/
def evalRootDotE4 {pcsRank : Nat} (C : Fin pcsRank → R60)
    (eta : Fin pcsRank → E4) (u : Fin 64 → E4) : E4 :=
  ((List.finRange pcsRank).map fun r =>
    ((List.finRange 64).map fun k =>
      (eta r * u k) * embedF4 (C r k)).sum).sum

/-- Reconstruct an `s`-ring signed digit table from a `15`-bit-per-coefficient field table `B : Nat → F`. -/
def digitsOfBitTable (s : Nat) (B : Nat → F) : RingDigits s :=
  fun i k =>
    digit15OfBitsInt (fun b => centeredF60 (B ((i.val * 64 + k.val) * 15 + b.val)))

theorem digitsOfBitTable_bounded {s nVars : Nat} (B : Nat → F)
    (hfit : s * 64 * 15 ≤ 2 ^ nVars)
    (hbits : ∀ idx, idx < 2 ^ nVars → B idx = 0 ∨ B idx = 1) :
    ∀ (i : Fin s) (k : Fin 64), (digitsOfBitTable s B i k).natAbs ≤ DIGIT_BOUND := by
  intro i k
  unfold digitsOfBitTable
  apply (digit15OfBitsInt_bound _ _).2.2
  intro b
  have hidxLt : (i.val * 64 + k.val) * 15 + b.val < 2 ^ nVars := by
    have hi := i.isLt; have hk := k.isLt; have hb := b.isLt
    have h1 : (i.val * 64 + k.val + 1) * 15 ≤ s * 64 * 15 := by
      apply Nat.mul_le_mul_right 15
      have : (i.val + 1) * 64 ≤ s * 64 := Nat.mul_le_mul_right 64 hi
      omega
    omega
  rcases hbits _ hidxLt with h0 | h1
  · rw [h0]; left; decide
  · rw [h1]; right; decide

/-- Reconstruct `w[ρ]` over `ℤ` from `wDigits ∈ {1, 2}` signed digit planes at prefix `0 .. wDigits * rBlk`
of an `sNext`-ring witness `W_next`. -/
def recomposeFoldedBlockInt {rBlk sNext : Nat} (wDigits : Nat)
    (W_next : RingDigits sNext) (ρ : Fin rBlk) (k : Fin 64) : Int :=
  let d0 : Int := if h0 : ρ.val < sNext then W_next ⟨ρ.val, h0⟩ k else 0
  let d1 : Int := if h1 : rBlk + ρ.val < sNext then W_next ⟨rBlk + ρ.val, h1⟩ k else 0
  recomposeWDigits wDigits d0 d1

theorem recomposeFoldedBlockInt_bound {rBlk sNext : Nat} (wDigits : Nat)
    (W_next : RingDigits sNext) (hw : checkWDigits wDigits = true)
    (hb : ∀ i k, (W_next i k).natAbs ≤ DIGIT_BOUND)
    (ρ : Fin rBlk) (k : Fin 64) :
    (recomposeFoldedBlockInt wDigits W_next ρ k).natAbs ≤ B_FOLD_2DIGIT := by
  unfold recomposeFoldedBlockInt
  apply recomposeWDigits_bound wDigits _ _ hw
  · split
    · exact hb _ k
    · exact Nat.zero_le _
  · split
    · exact hb _ k
    · exact Nat.zero_le _

/-- Executable `(Eq-Eval)` partial check `∑_{j < m} eq(rCol, j) · ⟨eq(rCoeff), Z_j⟩ == valCur`. -/
def evalBlockPartialsE4 {m : Nat} (rCol rCoeff : List E4) (Z_part : Fin m → E4Poly) : E4 :=
  ((List.finRange m).map fun j =>
    eqE4 rCol j.val *
      ((List.finRange 64).map fun k => eqE4 rCoeff k.val * Z_part j k).sum).sum

/-- Public hypercube linear weights on `W_next` (`idx < 2^nVars`) for a ring-coefficient weight table
`weights : Fin sNext → Fin 64 → E4`. -/
def cubeWeightsOfRing {sNext : Nat} (weights : Fin sNext → Fin 64 → E4) (idx : Nat) : E4 :=
  if h : idx / 64 < sNext then
    weights ⟨idx / 64, h⟩ ⟨idx % 64, Nat.mod_lt _ (by decide)⟩
  else 0

private theorem total_succ_shift (n : Nat) (f : Nat → E4) :
    Spliff.total (n + 1) f = f 0 + Spliff.total n (fun i => f (i + 1)) := by
  induction n with
  | zero => simp [Spliff.total]; grind only
  | succ m ih => rw [Spliff.total, ih, Spliff.total]; grind only

private theorem sumFq_succ_shift (n : Nat) (f : Nat → F) :
    sumFq P60 (n + 1) f = f 0 + sumFq P60 n (fun i => f (i + 1)) := by
  induction n with
  | zero => rw [sumFq, sumFq]; grind only
  | succ m ih => rw [sumFq, ih, sumFq]; grind only

private theorem finRange_map_sum_eq_total :
    ∀ (n : Nat) (g : Fin n → E4),
      ((List.finRange n).map g).sum =
      Spliff.total n (fun i => if h : i < n then g ⟨i, h⟩ else 0)
  | 0, _ => rfl
  | n + 1, g => by
    rw [List.finRange_succ, List.map_cons, List.sum_cons, List.map_map,
        finRange_map_sum_eq_total n (g ∘ Fin.succ), total_succ_shift]
    simp only [Nat.zero_lt_succ, ↓reduceDIte]
    congr 1
    have hshift : ∀ k : Nat,
        Spliff.total k (fun i => if h : i < n then (g ∘ Fin.succ) ⟨i, h⟩ else 0) =
        Spliff.total k (fun i => if h : i + 1 < n + 1 then g ⟨i + 1, h⟩ else 0) := by
      intro k; induction k with
      | zero => rfl
      | succ k ih =>
        rw [Spliff.total, Spliff.total, ih]
        congr 1
        by_cases hlt : k < n
        · have hlt1 : k + 1 < n + 1 := Nat.succ_lt_succ hlt
          simp only [hlt, hlt1, ↓reduceDIte]; rfl
        · have hnlt1 : ¬ (k + 1 < n + 1) := by omega
          simp only [hlt, hnlt1, ↓reduceDIte]
    exact hshift n

private theorem finRange_foldr_add_eq_sumFq :
    ∀ (n : Nat) (g : Fin n → F),
      (List.finRange n).foldr (fun i acc => g i + acc) (0 : F) =
      sumFq P60 n (fun i => if h : i < n then g ⟨i, h⟩ else 0)
  | 0, _ => rfl
  | n + 1, g => by
    rw [List.finRange_succ, List.foldr_cons, List.foldr_map,
        finRange_foldr_add_eq_sumFq n (g ∘ Fin.succ), sumFq_succ_shift]
    simp only [Nat.zero_lt_succ, ↓reduceDIte]
    congr 1
    have hshift : ∀ k : Nat,
        sumFq P60 k (fun i => if h : i < n then (g ∘ Fin.succ) ⟨i, h⟩ else 0) =
        sumFq P60 k (fun i => if h : i + 1 < n + 1 then g ⟨i + 1, h⟩ else 0) := by
      intro k; induction k with
      | zero => rfl
      | succ k ih =>
        rw [sumFq, sumFq, ih]
        congr 1
        by_cases hlt : k < n
        · have hlt1 : k + 1 < n + 1 := Nat.succ_lt_succ hlt
          simp only [hlt, hlt1, ↓reduceDIte]; rfl
        · have hnlt1 : ¬ (k + 1 < n + 1) := by omega
          simp only [hlt, hnlt1, ↓reduceDIte]
    exact hshift n

private theorem total_mul_chunk (M B : Nat) (f : Nat → E4) :
    Spliff.total (M * B) f =
    Spliff.total M (fun i => Spliff.total B (fun j => f (i * B + j))) := by
  induction M with
  | zero => simp [Spliff.total]
  | succ M ihM =>
    have hadd : ∀ c : Nat,
        Spliff.total (M * B + c) f =
        Spliff.total (M * B) f + Spliff.total c (fun j => f (M * B + j)) := by
      intro c; induction c with
      | zero => simp [Spliff.total]; grind only
      | succ c ihc =>
        rw [show M * B + (c + 1) = (M * B + c) + 1 by omega,
            Spliff.total, Spliff.total, ihc]
        grind only
    rw [Nat.succ_mul, hadd B, Spliff.total, ihM]

private theorem sumFq_mul_chunk (M B : Nat) (f : Nat → F) :
    sumFq P60 (M * B) f =
    sumFq P60 M (fun i => sumFq P60 B (fun j => f (i * B + j))) := by
  induction M with
  | zero => simp [sumFq]
  | succ M ihM =>
    have hadd : ∀ c : Nat,
        sumFq P60 (M * B + c) f =
        sumFq P60 (M * B) f + sumFq P60 c (fun j => f (M * B + j)) := by
      intro c; induction c with
      | zero => rw [Nat.add_zero, sumFq, Semiring.add_zero]
      | succ c ihc =>
        rw [show M * B + (c + 1) = (M * B + c) + 1 by omega,
            sumFq, sumFq, ihc]
        grind only
    rw [Nat.succ_mul, hadd B, sumFq, ihM]

theorem inner_cubeWeightsOfRing {sNext nVars : Nat} (weights : Fin sNext → Fin 64 → E4)
    (W : Fin sNext → R60) (hfit : sNext * 64 ≤ 2 ^ nVars) :
    Spliff.inner nVars (cubeWeightsOfRing weights) (ringTableToCubeE4 W) =
      ((List.finRange sNext).map fun i =>
        ((List.finRange 64).map fun k => weights i k * embedF4 (W i k)).sum).sum := by
  unfold Spliff.inner
  have hpad : ∀ N : Nat, sNext * 64 ≤ N →
      Spliff.total N (fun idx => cubeWeightsOfRing weights idx * ringTableToCubeE4 W idx) =
      Spliff.total (sNext * 64) (fun idx => cubeWeightsOfRing weights idx * ringTableToCubeE4 W idx) := by
    intro N hle; induction N with
    | zero =>
      have hs0 : sNext * 64 = 0 := by omega
      rw [hs0]
    | succ N ih =>
      by_cases hEq : sNext * 64 = N + 1
      · rw [hEq]
      · have hleN : sNext * 64 ≤ N := by omega
        have hge : ¬ (N / 64 < sNext) := by omega
        rw [Spliff.total, ih hleN]
        unfold cubeWeightsOfRing ringTableToCubeE4
        simp only [hge, ↓reduceDIte, Semiring.zero_mul]
        grind only
  rw [hpad (2 ^ nVars) hfit, total_mul_chunk sNext 64, finRange_map_sum_eq_total sNext]
  have hcongr : ∀ M : Nat, M ≤ sNext →
      Spliff.total M (fun i => Spliff.total 64 (fun k =>
        cubeWeightsOfRing weights (i * 64 + k) * ringTableToCubeE4 W (i * 64 + k))) =
      Spliff.total M (fun i =>
        if hi : i < sNext then
          ((List.finRange 64).map fun k => weights ⟨i, hi⟩ k * embedF4 (W ⟨i, hi⟩ k)).sum
        else 0) := by
    intro M hM; induction M with
    | zero => rfl
    | succ M ihM =>
      rw [Spliff.total, Spliff.total, ihM (by omega)]
      congr 1
      have hMlt : M < sNext := hM
      simp only [hMlt, ↓reduceDIte]
      rw [finRange_map_sum_eq_total 64]
      have hkCongr : ∀ c : Nat, c ≤ 64 →
          Spliff.total c (fun k =>
            cubeWeightsOfRing weights (M * 64 + k) * ringTableToCubeE4 W (M * 64 + k)) =
          Spliff.total c (fun k =>
            if hk : k < 64 then weights ⟨M, hMlt⟩ ⟨k, hk⟩ * embedF4 (W ⟨M, hMlt⟩ ⟨k, hk⟩) else 0) := by
        intro c hc; induction c with
        | zero => rfl
        | succ c ihc =>
          rw [Spliff.total, Spliff.total, ihc (by omega)]
          congr 1
          have hdiv : (M * 64 + c) / 64 = M := by omega
          have hmod : (M * 64 + c) % 64 = c := by omega
          have hcLt : c < 64 := hc
          unfold cubeWeightsOfRing ringTableToCubeE4
          simp only [hdiv, hmod, hMlt, hcLt, ↓reduceDIte]
      exact hkCongr 64 (Nat.le_refl 64)
  exact hcongr sNext (Nat.le_refl sNext)

/-- Lift a block-width weight table `Fw : Fin rBlk → Fin 64 → E4` across `wDigits ∈ {1, 2}`
base-`2^{15}` planes in `W_next`. -/
def liftFoldWeights {rBlk sNext : Nat} (wDigits : Nat)
    (Fw : Fin rBlk → Fin 64 → E4) (i : Fin sNext) (k : Fin 64) : E4 :=
  if h0 : i.val < rBlk then
    Fw ⟨i.val, h0⟩ k
  else if wDigits == 2 then
    if h1 : i.val - rBlk < rBlk then
      (32768 : E4) * Fw ⟨i.val - rBlk, h1⟩ k
    else 0
  else 0

/-- Adjoint contraction weights for `commitInnerR60 vk hs W` against `(η, u)` in `E4`. -/
def commitInnerWeightsE4 (vk : PcsVk) {s : Nat} (hs : s ≤ vk.maxBlock)
    (eta : Fin vk.pcsRank → E4) (u : Fin 64 → E4) (i : Fin s) (k : Fin 64) : E4 :=
  let col : Fin vk.maxBlock := ⟨i.val, Nat.lt_of_lt_of_le i.isLt hs⟩
  ((List.finRange vk.pcsRank).map fun r =>
    eta r * ((List.finRange 64).map fun m =>
      let term := embedF4 (vk.A_inner r col ⟨(m.val + 64 - k.val) % 64, Nat.mod_lt _ (by decide)⟩) * u m
      if k.val ≤ m.val then term else -term).sum).sum

/-- Single PCS delegation layer transcript (`W_cur` of `sData` digit rings + `15 * sData` bit rings
-> `W_next` of `sNext` rings). Zero witness coefficients appear in the proof! -/
structure PcsLayerTranscript (pcsRank : Nat) where
  m          : Nat
  rBlk       : Nat
  sData      : Nat
  wDigits    : Nat
  sNext      : Nat
  nVarsCur   : Nat
  nVarsNext  : Nat
  -- Pre-batching signed-digit range zerocheck & bit-recomposition linear check on `W_cur`
  rRangeCur  : List E4
  rangeCur   : CubicStrategy E4
  rBitCur    : List E4
  bitValCur  : E4
  rRecomp    : List E4
  recompStrat : Spliff.Strategy E4
  curEvalAtRecomp : E4
  -- Pre-fold block commitments `T_blk` (`j < m`) and partials `Z_part` (`j < m`)
  T_blk      : Fin m → Fin pcsRank → R60
  Z_part     : Fin m → E4Poly
  -- Quinary fold challenges `c_j` (`|c_j[k]| ≤ 2`)
  cFold      : Fin m → PM.Poly
  -- Next-layer `Power2Round` commitment `u_{h+1}` (`2^{28} u_hi + d_0 + 2^{15} d_1`)
  uNext      : Power2RoundRoot pcsRank
  -- Post-batching challenges (`η_cm`, `u_fold`, `γ`) & `E4` linear evaluation sumcheck
  etaCm      : Fin pcsRank → E4
  uFold      : Fin 64 → E4
  gamma      : E4
  linStrat   : Spliff.Strategy E4
  rNext      : List E4
  valNext    : E4

/-- Leaf `use_hint` (`riceK + 2` nonce-drop) terminal transcript (`terminal.rs:442-536`). -/
structure PcsTerminalTranscript (vk : PcsVk) (sLeaf : Nat) where
  nVarsLeaf  : Nat
  T1_term    : Fin vk.termRank → R60
  c          : PM.Poly
  z1Int      : Fin vk.termWidth → Fin 64 → Int
  hintDelta  : Fin vk.termRank → Fin 64 → Int
  -- Pre-tie leaf bit-range cubic zerocheck
  rRangeLeaf : List E4
  rangeStrat : CubicStrategy E4
  rBitPt     : List E4
  bitVal     : E4
  -- Leaf linear sumcheck welding `A_inner · W_leaf = uLeaf.toR60` and `MLE(W_leaf)(rLeaf) = valLeaf`
  etaLeaf    : Fin vk.pcsRank → E4
  uLeafVec   : Fin 64 → E4
  gammaLeaf  : E4
  linStrat   : Spliff.Strategy E4
  -- 4 base-field constant-term tie checks binding `bitVal`'s 4 `F`-limbs directly to `z1Int`
  bitTieRing : Fin 4 → R60
  wBitTie    : Fin 4 → R60
  -- 3-ring masked constant-term ties (`terminal.rs:239, 513`)
  tieCoeff   : Fin 3 → Fin vk.termWidth → Fin 64 → F
  tieRing    : Fin 3 → R60
  wTie       : Fin 3 → R60
  tieMask    : Fin 3 → Spliff.ZK.LinearTail
  rhs        : Fin 3 → F

/-- Top-to-leaf delegated PCS proof for `s0` initial witness rings down to `sLeaf` leaf rings. -/
structure DelegatedPcsProof (vk : PcsVk) (s0 sLeaf : Nat) where
  layers : List (PcsLayerTranscript vk.pcsRank)
  leaf   : PcsTerminalTranscript vk sLeaf

/-- Compile an `sLeaf`-ring linear form `totW : Fin sLeaf → Fin 64 → E4` into an offset `cOff`
and a hypercube bit-weight function `bitW : Nat → E4` on `sLeaf * 64 * 15` leaf bits. -/
def compileDigitLinearForm {sLeaf : Nat} (totW : Fin sLeaf → Fin 64 → E4) : E4 × (Nat → E4) :=
  let sumW : E4 := ((List.finRange sLeaf).map fun i => ((List.finRange 64).map fun k => totW i k).sum).sum
  let cOff : E4 := -(16384 : E4) * sumW
  let bitW (idx : Nat) : E4 :=
    let b := idx % 15
    let rem := idx / 15
    let k := rem % 64
    let i := rem / 64
    if hi : i < sLeaf then ((2 : E4) ^ b) * totW ⟨i, hi⟩ ⟨k, Nat.mod_lt _ (by decide)⟩ else 0
  (cOff, bitW)

theorem compileDigitLinearForm_eval {sLeaf nVars : Nat}
    (totW : Fin sLeaf → Fin 64 → E4) (B_leaf : Nat → F)
    (hfit15 : sLeaf * 64 * 15 ≤ 2 ^ nVars)
    (hBits : ∀ idx, idx < 2 ^ nVars → B_leaf idx = 0 ∨ B_leaf idx = 1) :
    let (cOff, bitW) := compileDigitLinearForm totW
    Spliff.inner nVars bitW (fun idx => embedF4 (B_leaf idx)) =
      ((List.finRange sLeaf).map fun i =>
        ((List.finRange 64).map fun k =>
          totW i k * embedF4 (digitsToR60 (digitsOfBitTable sLeaf B_leaf) i k)).sum).sum - cOff := by
  dsimp only [compileDigitLinearForm]
  let bitW (idx : Nat) : E4 :=
    let b := idx % 15
    let rem := idx / 15
    let k := rem % 64
    let i := rem / 64
    if hi : i < sLeaf then ((2 : E4) ^ b) * totW ⟨i, hi⟩ ⟨k, Nat.mod_lt _ (by decide)⟩ else 0
  change Spliff.inner nVars bitW (fun idx => embedF4 (B_leaf idx)) = _
  unfold Spliff.inner
  have hpad : ∀ N : Nat, sLeaf * 64 * 15 ≤ N →
      Spliff.total N (fun idx => bitW idx * embedF4 (B_leaf idx)) =
      Spliff.total (sLeaf * 64 * 15) (fun idx => bitW idx * embedF4 (B_leaf idx)) := by
    intro N hle; induction N with
    | zero =>
      have hs0 : sLeaf * 64 * 15 = 0 := by omega
      rw [hs0]
    | succ N ih =>
      by_cases hEq : sLeaf * 64 * 15 = N + 1
      · rw [hEq]
      · have hleN : sLeaf * 64 * 15 ≤ N := by omega
        have hge : ¬ ((N / 15) / 64 < sLeaf) := by omega
        rw [Spliff.total, ih hleN]
        dsimp only [bitW]
        simp only [hge, ↓reduceDIte, Semiring.zero_mul]
        grind only
  rw [hpad (2 ^ nVars) hfit15, total_mul_chunk (sLeaf * 64) 15, total_mul_chunk sLeaf 64]
  let sumW : E4 := ((List.finRange sLeaf).map fun i => ((List.finRange 64).map fun k => totW i k).sum).sum
  -- Combine `((List.finRange sLeaf).map ...).sum - (-(16384 : E4) * sumW)` into a single `(i, k)` sum!
  have hcomb2 : ∀ {α : Type} (l : List α) (f g : α → E4),
      (l.map f).sum - (-(16384 : E4) * (l.map g).sum) =
      (l.map fun x => f x - (-(16384 : E4) * g x)).sum := by
    intro α l f g; induction l with
    | nil => simp [Semiring.mul_zero]; grind only
    | cons y ys ihy =>
      simp only [List.map_cons, List.sum_cons]
      have := ihy
      grind only
  change _ = ((List.finRange sLeaf).map _).sum - (-(16384 : E4) * sumW)
  dsimp only [sumW]
  rw [hcomb2]
  have hinnerComb :
      ((List.finRange sLeaf).map fun i =>
        ((List.finRange 64).map fun k =>
          totW i k * embedF4 (digitsToR60 (digitsOfBitTable sLeaf B_leaf) i k)).sum -
        (-(16384 : E4) * ((List.finRange 64).map fun k => totW i k).sum)) =
      ((List.finRange sLeaf).map fun i =>
        ((List.finRange 64).map fun k =>
          totW i k * embedF4 (digitsToR60 (digitsOfBitTable sLeaf B_leaf) i k) -
          (-(16384 : E4) * totW i k)).sum) :=
    List.map_congr_left fun i _ => hcomb2 _ _ _
  rw [hinnerComb, finRange_map_sum_eq_total sLeaf]
  obtain ⟨_, hAdd, hNeg, hMul⟩ := paper% intToFq_hom P60
  have hiCongr : ∀ M : Nat, M ≤ sLeaf →
      Spliff.total M (fun i => Spliff.total 64 (fun k =>
        Spliff.total 15 (fun b =>
          bitW ((i * 64 + k) * 15 + b) * embedF4 (B_leaf ((i * 64 + k) * 15 + b))))) =
      Spliff.total M (fun i =>
        if hi : i < sLeaf then
          ((List.finRange 64).map fun k =>
            totW ⟨i, hi⟩ k * embedF4 (digitsToR60 (digitsOfBitTable sLeaf B_leaf) ⟨i, hi⟩ k) -
            (-(16384 : E4) * totW ⟨i, hi⟩ k)).sum
        else 0) := by
    intro M hM; induction M with
    | zero => rfl
    | succ M ihM =>
      rw [Spliff.total, Spliff.total, ihM (by omega)]
      congr 1
      have hMlt : M < sLeaf := hM
      simp only [hMlt, ↓reduceDIte]
      rw [finRange_map_sum_eq_total 64]
      have hkCongr : ∀ c : Nat, c ≤ 64 →
          Spliff.total c (fun k =>
            Spliff.total 15 (fun b =>
              bitW ((M * 64 + k) * 15 + b) * embedF4 (B_leaf ((M * 64 + k) * 15 + b)))) =
          Spliff.total c (fun k =>
            if hk : k < 64 then
              totW ⟨M, hMlt⟩ ⟨k, hk⟩ *
                embedF4 (digitsToR60 (digitsOfBitTable sLeaf B_leaf) ⟨M, hMlt⟩ ⟨k, hk⟩) -
              (-(16384 : E4) * totW ⟨M, hMlt⟩ ⟨k, hk⟩)
            else 0) := by
        intro c hc; induction c with
        | zero => rfl
        | succ c ihc =>
          rw [Spliff.total, Spliff.total, ihc (by omega)]
          congr 1
          have hcLt : c < 64 := hc
          simp only [hcLt, ↓reduceDIte]
          -- Show the 15-bit sum equals `totW * embedF4 digit - (-16384 * totW)`
          unfold digitsToR60 digitsOfBitTable digit15OfBitsInt intToRq
          change Spliff.total 15 _ =
            totW ⟨M, hMlt⟩ ⟨c, hcLt⟩ *
              embedF4 (paper% intToFq P60 (-(16384 : Int) +
                ((List.finRange 15).map fun b =>
                  ((2 ^ b.val : Nat) : Int) * centeredF60 (B_leaf ((M * 64 + c) * 15 + b.val))).sum)) -
            (-(16384 : E4) * totW ⟨M, hMlt⟩ ⟨c, hcLt⟩)
          rw [hAdd, hNeg, embedF4_add, embedF4_neg]
          have h16384 : embedF4 (paper% intToFq P60 (16384 : Int)) = (16384 : E4) := by decide +kernel
          rw [h16384]
          have hdist : ∀ a b : E4, a * (-16384 + b) - (-16384 * a) = a * b := by intros; grind only
          rw [hdist]
          -- Convert `(List.finRange 15).map` inside `intToFq` into `Spliff.total 15`
          have hsum15 :
              totW ⟨M, hMlt⟩ ⟨c, hcLt⟩ *
                embedF4 (paper% intToFq P60 (((List.finRange 15).map fun b =>
                  ((2 ^ b.val : Nat) : Int) * centeredF60 (B_leaf ((M * 64 + c) * 15 + b.val))).sum)) =
              ((List.finRange 15).map fun b =>
                (((2 : E4) ^ b.val) * totW ⟨M, hMlt⟩ ⟨c, hcLt⟩) *
                  embedF4 (B_leaf ((M * 64 + c) * 15 + b.val))).sum := by
            have aux : ∀ l : List (Fin 15),
                totW ⟨M, hMlt⟩ ⟨c, hcLt⟩ *
                  embedF4 (paper% intToFq P60 ((l.map fun b =>
                    ((2 ^ b.val : Nat) : Int) * centeredF60 (B_leaf ((M * 64 + c) * 15 + b.val))).sum)) =
                (l.map fun b =>
                  (((2 : E4) ^ b.val) * totW ⟨M, hMlt⟩ ⟨c, hcLt⟩) *
                    embedF4 (B_leaf ((M * 64 + c) * 15 + b.val))).sum := by
              intro l; induction l with
              | nil =>
                simp only [List.map_nil, List.sum_nil]
                have hz0 : embedF4 (paper% intToFq P60 0) = (0 : E4) := by decide +kernel
                rw [hz0, Semiring.mul_zero]
              | cons b bs ihb =>
                simp only [List.map_cons, List.sum_cons, hAdd, hMul, embedF4_add, embedF4_mul]
                rw [Semiring.left_distrib, ihb]
                congr 1
                have hbitIdx : (M * 64 + c) * 15 + b.val < 2 ^ nVars := by
                  have hbLt := b.isLt
                  have h1 : (M * 64 + c + 1) * 15 ≤ sLeaf * 64 * 15 := by
                    apply Nat.mul_le_mul_right 15
                    have : (M + 1) * 64 ≤ sLeaf * 64 := Nat.mul_le_mul_right 64 hMlt
                    omega
                  omega
                have hB_eq : paper% intToFq P60 (centeredF60 (B_leaf ((M * 64 + c) * 15 + b.val))) =
                    B_leaf ((M * 64 + c) * 15 + b.val) := by
                  rcases hBits _ hbitIdx with h0 | h1
                  · rw [h0]; decide +kernel
                  · rw [h1]; decide +kernel
                have hpow2 : ∀ n : Nat,
                    embedF4 (paper% intToFq P60 ((2 ^ n : Nat) : Int)) = (2 : E4) ^ n := by
                  intro n; induction n with
                  | zero => rw [Semiring.pow_zero]; decide +kernel
                  | succ n ihn =>
                    rw [Nat.pow_succ, Int.natCast_mul, hMul, embedF4_mul, ihn, Semiring.pow_succ]
                    have h2Eq : embedF4 (paper% intToFq P60 2) = (2 : E4) := by decide +kernel
                    rw [h2Eq]
                rw [hB_eq, hpow2 b.val]
                grind only
            exact aux (List.finRange 15)
          rw [hsum15, finRange_map_sum_eq_total 15]
          have hbCongr : ∀ d : Nat, d ≤ 15 →
              Spliff.total d (fun b =>
                bitW ((M * 64 + c) * 15 + b) * embedF4 (B_leaf ((M * 64 + c) * 15 + b))) =
              Spliff.total d (fun b =>
                if hb : b < 15 then
                  (((2 : E4) ^ (⟨b, hb⟩ : Fin 15).val) * totW ⟨M, hMlt⟩ ⟨c, hcLt⟩) *
                    embedF4 (B_leaf ((M * 64 + c) * 15 + (⟨b, hb⟩ : Fin 15).val))
                else 0) := by
            intro d hd; induction d with
            | zero => rfl
            | succ d ihd =>
              rw [Spliff.total, Spliff.total, ihd (by omega)]
              congr 1
              have hdLt : d < 15 := hd
              have h15Mod : ((M * 64 + c) * 15 + d) % 15 = d := by omega
              have h15Div : ((M * 64 + c) * 15 + d) / 15 = M * 64 + c := by omega
              have h64Mod : (M * 64 + c) % 64 = c := by omega
              have h64Div : (M * 64 + c) / 64 = M := by omega
              dsimp only [bitW]
              simp only [hdLt, h15Mod, h15Div, h64Mod, h64Div, hMlt, ↓reduceDIte]
          exact hbCongr 15 (Nat.le_refl 15)
      exact hkCongr 64 (Nat.le_refl 64)
  exact hiCongr sLeaf (Nat.le_refl sLeaf)

/-- Coefficients of the 4 `F`-limb constant-term ties reading `Spliff.mle B_leaf rBitPt : E4`
directly out of the terminal witness `xExt : Fin termWidth → R60`. -/
def bitMleLimbTieCoeff (termWidth : Nat) (rBitPt : List E4)
    (limb : Fin 4) (col : Fin termWidth) (k : Fin 64) : F :=
  let idx := col.val * 64 + k.val
  if idx < 2 ^ rBitPt.length then
    e4Limb (eqE4 rBitPt idx) limb
  else 0

theorem dotR60_bitMleLimbTie_const {termWidth nVars : Nat}
    (xExt : Fin termWidth → R60) (rBitPt : List E4)
    (hlen : rBitPt.length = nVars) (hfit : 2 ^ nVars ≤ termWidth * 64) :
    let B_leaf (idx : Nat) : F :=
      if h : idx / 64 < termWidth then xExt ⟨idx / 64, h⟩ ⟨idx % 64, Nat.mod_lt _ (by decide)⟩ else 0
    ∀ limb : Fin 4,
      (List.finRange termWidth).foldr
        (fun col acc => finDotF (bitMleLimbTieCoeff termWidth rBitPt limb col) (xExt col) + acc) (0 : F) =
      e4Limb (Spliff.mle (fun idx => embedF4 (B_leaf idx)) rBitPt) limb := by
  intro B_leaf limb
  rw [mle_eq_total_eqBasis, hlen]
  have hlimbTotal : ∀ N : Nat,
      e4Limb (Spliff.total N (fun idx => eqE4 rBitPt idx * embedF4 (B_leaf idx))) limb =
      sumFq P60 N (fun idx => e4Limb (eqE4 rBitPt idx) limb * B_leaf idx) := by
    intro N; induction N with
    | zero =>
      rcases limb with ⟨cVal, hlt⟩
      match cVal, hlt with
      | 0, _ => rfl | 1, _ => rfl | 2, _ => rfl | 3, _ => rfl | _ + 4, h => omega
    | succ N ih =>
      rw [Spliff.total, sumFq, e4Limb_add, ih, e4Limb_mul_embedF4]
  rw [hlimbTotal (2 ^ nVars)]
  have hpad : ∀ N : Nat, 2 ^ nVars ≤ N →
      sumFq P60 N (fun idx =>
        (if idx < 2 ^ nVars then e4Limb (eqE4 rBitPt idx) limb else 0) * B_leaf idx) =
      sumFq P60 (2 ^ nVars) (fun idx => e4Limb (eqE4 rBitPt idx) limb * B_leaf idx) := by
    intro N hle; induction N with
    | zero =>
      have hpos : 0 < 2 ^ nVars := Nat.pow_pos (by decide)
      omega
    | succ N ih =>
      by_cases hEq : 2 ^ nVars = N + 1
      · rw [← hEq]
        have hcongr : ∀ M : Nat, M ≤ 2 ^ nVars →
            sumFq P60 M (fun idx =>
              (if idx < 2 ^ nVars then e4Limb (eqE4 rBitPt idx) limb else 0) * B_leaf idx) =
            sumFq P60 M (fun idx => e4Limb (eqE4 rBitPt idx) limb * B_leaf idx) := by
          intro M hM; induction M with
          | zero => rfl
          | succ M ihM =>
            rw [sumFq, sumFq, ihM (by omega), ite_eq_left (by omega)]
        exact hcongr (2 ^ nVars) (Nat.le_refl _)
      · have hleN : 2 ^ nVars ≤ N := by omega
        have hge : ¬ (N < 2 ^ nVars) := by omega
        rw [sumFq, ih hleN]
        simp only [hge, ↓reduceIte, Semiring.zero_mul]
        grind only
  rw [← hpad (termWidth * 64) hfit, sumFq_mul_chunk termWidth 64,
      finRange_foldr_add_eq_sumFq termWidth]
  have hcolCongr : ∀ m : Nat, m ≤ termWidth →
      sumFq P60 m (fun col =>
        if hc : col < termWidth then
          finDotF (bitMleLimbTieCoeff termWidth rBitPt limb ⟨col, hc⟩) (xExt ⟨col, hc⟩)
        else 0) =
      sumFq P60 m (fun col => sumFq P60 64 (fun k =>
        (if col * 64 + k < 2 ^ nVars then e4Limb (eqE4 rBitPt (col * 64 + k)) limb else 0) *
          B_leaf (col * 64 + k))) := by
    intro m hm; induction m with
    | zero => rfl
    | succ m ihm =>
      rw [sumFq, sumFq, ihm (by omega)]
      congr 1
      have hmlt : m < termWidth := hm
      simp only [hmlt, ↓reduceDIte]
      unfold finDotF
      rw [finRange_foldr_add_eq_sumFq 64]
      have hkCongr : ∀ c : Nat, c ≤ 64 →
          sumFq P60 c (fun k =>
            if hk : k < 64 then
              bitMleLimbTieCoeff termWidth rBitPt limb ⟨m, hmlt⟩ ⟨k, hk⟩ * xExt ⟨m, hmlt⟩ ⟨k, hk⟩
            else 0) =
          sumFq P60 c (fun k =>
            (if m * 64 + k < 2 ^ nVars then e4Limb (eqE4 rBitPt (m * 64 + k)) limb else 0) *
              B_leaf (m * 64 + k)) := by
        intro c hc; induction c with
        | zero => rfl
        | succ c ihc =>
          rw [sumFq, sumFq, ihc (by omega)]
          congr 1
          have hcLt : c < 64 := hc
          have hdiv : (m * 64 + c) / 64 = m := by omega
          have hmod : (m * 64 + c) % 64 = c := by omega
          dsimp only [B_leaf]
          unfold bitMleLimbTieCoeff
          simp only [hcLt, hlen, hdiv, hmod, hmlt, ↓reduceDIte]
      exact hkCongr 64 (Nat.le_refl 64)
  exact hcolCongr termWidth (Nat.le_refl termWidth)

/-- Executable terminal `use_hint` (`riceK + 2` nonce-drop) leaf verifier with explicit
Rice `ℓ_∞` and `ℓ_2` response norm gates (`terminal.rs:468-479`). -/
def verifyTerminalUseHint (vk : PcsVk) (sLeaf : Nat)
    (uLeaf : Power2RoundRoot vk.pcsRank) (rLeafPt : List E4) (valLeaf : E4)
    (tr : PcsTerminalTranscript vk sLeaf) : Bool :=
  checkPower2RoundRoot uLeaf &&
  decide (sLeaf ≤ vk.maxBlock ∧ sLeaf * 64 * 15 ≤ 2 ^ tr.nVarsLeaf) &&
  decide (2 ^ tr.nVarsLeaf ≤ vk.termWidth * 64) &&
  decide (tr.rRangeLeaf.length = tr.nVarsLeaf ∧ tr.rBitPt.length = tr.nVarsLeaf) &&
  -- Mod-4 challenge lift bound `|c_i| ≤ 31` (`codec.rs:94`)
  ((List.finRange 64).all fun i => decide ((tr.c i).natAbs ≤ 31)) &&
  -- Hint delta bound `|d| ≤ 16` (`codec.rs:146`)
  ((List.finRange vk.termRank).all fun r =>
    (List.finRange 64).all fun k => decide ((tr.hintDelta r k).natAbs ≤ 16)) &&
  -- Rice infinity norm gate `|z_1| ≤ 12 · 2^{riceK}` (`terminal.rs:472`)
  ((List.finRange vk.termWidth).all fun col =>
    (List.finRange 64).all fun k => decide ((tr.z1Int col k).natAbs ≤ 12 * 2 ^ vk.riceK)) &&
  (let z1Rq : Fin vk.termWidth → R60 := fun col => intToRq P60 64 (tr.z1Int col)
   let hintBase : Fin vk.termRank → R60 := fun r k =>
     dotR60 (vk.A_term r) z1Rq k -
       mulRq P60 64 (intToRq P60 64 tr.c) (fun j => (262144 : F) * tr.T1_term r j) k
   let z2Int : Fin vk.termRank → Fin 64 → Int := fun r k =>
     useHintResidual (vk.riceK + 2) (hintBase r k) (tr.hintDelta r k)
   let boundSq : Nat := 2 * (vk.termWidth + vk.termRank) * 64 * 2 ^ (2 * vk.riceK)
   -- Explicit `use_hint` (`riceK + 2`) L2 response gate (`terminal.rs:469,477`)
   decide (l2Sq tr.z1Int z2Int ≤ boundSq) &&
   -- Pre-tie leaf bit-range cubic zerocheck (`b * (b - 1) = 0`)
   verifyCubicSumcheck 0 tr.rangeStrat
     (Spliff.mle (eqE4 tr.rRangeLeaf) tr.rBitPt) tr.bitVal (tr.bitVal - 1) tr.rBitPt &&
   -- 4 `F`-limb constant-term ties binding `tr.bitVal` directly to `z1Rq`
   ((List.finRange 4).all fun limb =>
     decide ((tr.bitTieRing limb) 0 = e4Limb tr.bitVal limb) &&
     (List.finRange 64).all fun k =>
       decide (dotR60 (fun col => adjointRq (bitMleLimbTieCoeff vk.termWidth tr.rBitPt limb col)) z1Rq k =
         tr.wBitTie limb k + mulRq P60 64 (intToRq P60 64 tr.c) (tr.bitTieRing limb) k)) &&
   -- 3-ring masked constant-term ties (`terminal.rs:360-369, 513-527`)
   ((List.finRange 3).all fun t =>
     decide (Spliff.ZK.maskedTie (tr.tieRing t) (tr.tieMask t) 0 = tr.rhs t) &&
     (List.finRange 64).all fun k =>
       decide (dotR60 (fun col => adjointRq (tr.tieCoeff t col)) z1Rq k =
         tr.wTie t k + mulRq P60 64 (intToRq P60 64 tr.c) (tr.tieRing t) k)) &&
   -- Leaf linear sumcheck welding `A_inner · W_leaf = uLeaf.toR60` and `MLE(W_leaf)(rLeafPt) = valLeaf`
   (if hs : sLeaf ≤ vk.maxBlock then
     (let cmW := commitInnerWeightsE4 vk hs tr.etaLeaf tr.uLeafVec
      let evW : Fin sLeaf → Fin 64 → E4 := fun i k => eqE4 rLeafPt (i.val * 64 + k.val)
      let totW : Fin sLeaf → Fin 64 → E4 := fun i k => cmW i k + tr.gammaLeaf * evW i k
      let cOff := (compileDigitLinearForm totW).1
      let bitW := (compileDigitLinearForm totW).2
      let rhsCm := evalRootDotE4 uLeaf.toR60 tr.etaLeaf tr.uLeafVec
      let targetLin := (rhsCm + tr.gammaLeaf * valLeaf) - cOff
      verifyQuadSumcheck targetLin tr.linStrat (Spliff.mle bitW tr.rBitPt) tr.bitVal tr.rBitPt)
    else false))

/-- Executable single-layer delegated PCS verifier (`pcs.rs::verify_layers_for_schedule` +
mandatory pre-batching signed-digit range zerocheck on `W_cur`'s bit-plane segment). -/
def verifyPcsLayer (vk : PcsVk) (sCur : Nat) (uCur : Power2RoundRoot vk.pcsRank)
    (rCurPt : List E4) (valCur : E4) (lay : PcsLayerTranscript vk.pcsRank) : Bool :=
  checkWDigits lay.wDigits &&
  decide (1 ≤ lay.m ∧ lay.m ≤ 1024 ∧ 1 ≤ lay.rBlk ∧ lay.rBlk ≤ PCS_HARD_BLOCK) &&
  decide (lay.m * lay.rBlk = sCur ∧ sCur ≤ vk.maxBlock) &&
  decide (16 * lay.sData = sCur ∧ sCur * 64 ≤ 2 ^ lay.nVarsCur) &&
  decide (lay.wDigits * lay.rBlk ≤ lay.sNext ∧ lay.sNext ≤ vk.maxBlock ∧ lay.sNext * 64 ≤ 2 ^ lay.nVarsNext) &&
  decide (lay.rRangeCur.length = lay.nVarsCur ∧ lay.rBitCur.length = lay.nVarsCur) &&
  decide (lay.rRecomp.length = lay.nVarsCur ∧ lay.rNext.length = lay.nVarsNext) &&
  decide (6 ≤ rCurPt.length) &&
  checkPower2RoundRoot uCur &&
  checkPower2RoundRoot lay.uNext &&
  ((List.finRange lay.m).all fun j =>
    (List.finRange 64).all fun k => decide ((lay.cFold j k).natAbs ≤ 2)) &&
  -- (1) Pre-batching cubic zerocheck on `W_cur`'s bit-plane segment (`rings sData .. 16 * sData - 1`)
  verifyCubicSumcheck 0 lay.rangeCur
    (Spliff.mle (fun idx =>
      if lay.sData * 64 ≤ idx ∧ idx < sCur * 64 then eqE4 lay.rRangeCur idx else 0) lay.rBitCur)
    lay.bitValCur (lay.bitValCur - 1) lay.rBitCur &&
  -- (2) Pre-batching linear bit-recomposition sumcheck (`digit_i = -16384 + ∑_{b<15} 2^b bit_{i,b}`)
  (let recompWeights (idx : Nat) : E4 :=
     let k := idx % 64
     let ring := idx / 64
     if ring < lay.sData then
       eqE4 lay.rRecomp (ring * 64 + k)
     else if ring < 16 * lay.sData then
       -(((2 : E4) ^ ((ring - lay.sData) % 15)) *
         eqE4 lay.rRecomp (((ring - lay.sData) / 15) * 64 + k))
     else 0
   let recompConst : E4 :=
     -(16384 : E4) * ((List.finRange lay.sData).map fun i =>
       ((List.finRange 64).map fun k => eqE4 lay.rRecomp (i.val * 64 + k.val)).sum).sum
   verifyQuadSumcheck recompConst lay.recompStrat
     (Spliff.mle recompWeights lay.rBitCur) lay.curEvalAtRecomp lay.rBitCur) &&
  -- (3) `(Eq-Eval)`: block partials `Z_part` evaluate to `valCur`
  (let rCoeff := rCurPt.take 6
   let logR := (rCurPt.length - 6) / 2
   let rRow := (rCurPt.drop 6).take logR
   let rCol := (rCurPt.drop 6).drop logR
   decide (2 ^ logR = lay.rBlk) &&
   decide (evalBlockPartialsE4 rCol rCoeff lay.Z_part = valCur) &&
   -- (4) Post-batching `E4` linear sumcheck on `W_next` for `(Eq-Commit) + γ (Eq-Fold)`
   (if hs : lay.rBlk ≤ vk.maxBlock ∧ lay.sNext ≤ vk.maxBlock then
     (let cmWeights := liftFoldWeights (sNext := lay.sNext) lay.wDigits
        (commitInnerWeightsE4 vk hs.1 lay.etaCm lay.uFold)
      let foldWeights := liftFoldWeights (rBlk := lay.rBlk) (sNext := lay.sNext) lay.wDigits
        (fun ρ k => eqE4 rRow ρ.val * lay.uFold k)
      let totWeights : Fin lay.sNext → Fin 64 → E4 :=
        fun i k => cmWeights i k + lay.gamma * foldWeights i k
      let rhsCommit : E4 :=
        evalRootDotE4
          (fun r k => ((List.finRange lay.m).map fun j =>
            mulRq P60 64 (intToRq P60 64 (lay.cFold j)) (lay.T_blk j r) k).sum)
          lay.etaCm lay.uFold
      let rhsFold : E4 :=
        ((List.finRange lay.m).map fun j =>
          ((List.finRange 64).map fun k =>
            lay.uFold k * mulE4Poly (rqToE4Poly (intToRq P60 64 (lay.cFold j))) (lay.Z_part j) k).sum).sum
      verifyQuadSumcheck (rhsCommit + lay.gamma * rhsFold) lay.linStrat
        (Spliff.mle (cubeWeightsOfRing totWeights) lay.rNext) lay.valNext lay.rNext)
    else false))

/-- Recursive multi-layer loop for `verifyDelegatedPcs`. -/
def verifyPcsLayersLoop (vk : PcsVk) :
    Nat → Power2RoundRoot vk.pcsRank → List E4 → E4 →
    List (PcsLayerTranscript vk.pcsRank) →
    Option (Nat × Power2RoundRoot vk.pcsRank × List E4 × E4)
  | sCur, uCur, rCurPt, valCur, [] =>
    some (sCur, uCur, rCurPt, valCur)
  | sCur, uCur, rCurPt, valCur, lay :: rest =>
    if verifyPcsLayer vk sCur uCur rCurPt valCur lay then
      verifyPcsLayersLoop vk lay.sNext lay.uNext lay.rNext lay.valNext rest
    else none

/-- **Full Executable Delegated Digit-Splitting Recursive PCS Verifier (`verifyDelegatedPcs`)**
for `SPLF60` `columns = 3..6` over `P60 = 2^{60} - 399`, `R_60`, and `Slot.E4`. -/
def verifyDelegatedPcs (vk : PcsVk) (columns : Nat) {s0 sLeaf : Nat}
    (u0 : Power2RoundRoot vk.pcsRank) (r0Pt : List E4) (val0 : E4)
    (proof : DelegatedPcsProof vk s0 sLeaf) : Bool :=
  checkFoldedColumnMode columns &&
  checkPower2RoundRoot u0 &&
  match verifyPcsLayersLoop vk s0 u0 r0Pt val0 proof.layers with
  | none => false
  | some (sEnd, uEnd, rEndPt, valEnd) =>
    decide (sEnd = sLeaf) &&
    verifyTerminalUseHint vk sLeaf uEnd rEndPt valEnd proof.leaf

/-! ## Section 5: Bottom-Up Witness-Extended Knowledge Soundness (`pcs_bottom_up_aok_extraction`) -/

/-- Explicit non-zero short Module-SIS collision on `vk.A_inner` (`A_inner · v ≡ 0 (mod P60)`)
with strict `< P60 / 2` non-wrap (`2 * ‖v‖_∞ < P60`) and concrete `ℓ_2^2` hardness bound
(`≤ BETA_PCS_HARD_SQ`, certified `BKZ ≥ 493 ≥ 484` at `PCS_RANK_V03 = 20` and `wDigits ≤ 2`). -/
structure InnerMsisCollision (vk : PcsVk) where
  width     : Nat
  hWidth    : width ≤ vk.maxBlock
  hHardBlk  : width ≤ PCS_HARD_BLOCK
  v         : Fin width → Fin 64 → Int
  nonZero   : ∃ (i : Fin width) (k : Fin 64), v i k % (P60 : Int) ≠ 0
  kernelEq  : ∀ r : Fin vk.pcsRank,
    commitInnerR60 vk hWidth (digitsToR60 v) r = zeroRq P60 64
  infBound  : ∀ (i : Fin width) (k : Fin 64), (v i k).natAbs ≤ BETA_PCS_INF
  noWrap    : ∀ (i : Fin width) (k : Fin 64), 2 * (v i k).natAbs < P60
  l2BoundSq : vecSq64 v ≤ BETA_PCS_HARD_SQ

/-- Explicit non-zero short Module-SIS collision on `[vk.A_term | I]` at the terminal leaf
(`A_term · v_1 + v_2 ≡ 0 (mod P60)`, `(v_1, v_2) ≢ 0 (mod P60)`, `2 * ‖v‖_∞ < P60`). -/
structure TerminalMsisCollision (vk : PcsVk) where
  v1       : Fin vk.termWidth → Fin 64 → Int
  v2       : Fin vk.termRank → Fin 64 → Int
  nonZero  : ∃ (col : Fin vk.termWidth) (k : Fin 64), v1 col k % (P60 : Int) ≠ 0
  kernelEq : ∀ r : Fin vk.termRank, ∀ k : Fin 64,
    dotR60 (vk.A_term r) (digitsToR60 v1) k + intToRq P60 64 (v2 r) k = 0
  noWrap1  : ∀ (col : Fin vk.termWidth) (k : Fin 64), 2 * (v1 col k).natAbs < P60
  noWrap2  : ∀ (r : Fin vk.termRank) (k : Fin 64), 2 * (v2 r k).natAbs < P60

/-- Unified short Module-SIS collision output by the bottom-up recursive PCS extractor. -/
inductive PcsShortMsisCollision (vk : PcsVk) : Type
  | inner (col : InnerMsisCollision vk)
  | terminal (col : TerminalMsisCollision vk)

/-- Deterministic Merkle-Ajtai tree shape for an `s`-ring PCS witness (`pcs.rs::aligned_tree_levels`). -/
inductive PcsTreeShape (vk : PcsVk) : Nat → Type
  | single (s : Nat) (hs : s ≤ vk.maxBlock) (hHard : s ≤ PCS_HARD_BLOCK) :
      PcsTreeShape vk s
  | blockTree (m rBlk tLen : Nat)
      (hrMax : rBlk ≤ vk.maxBlock) (hrHard : rBlk ≤ PCS_HARD_BLOCK)
      (planeIdx : Fin m → Fin vk.pcsRank → Fin 4 → Fin tLen)
      (parent : PcsTreeShape vk tLen) :
      PcsTreeShape vk (m * rBlk)

/-- Recompose 4 signed base-`2^{15}` digits into `R_60` (`pcs.rs::DIGIT_POWERS = [1, 2^{15}, 2^{30}, 2^{45}]`). -/
def recompose4PlanesR60 (d0 d1 d2 d3 : Fin 64 → Int) : R60 :=
  intToRq P60 64 (fun k =>
    d0 k + 32768 * d1 k + (32768 ^ 2 : Int) * d2 k + (32768 ^ 3 : Int) * d3 k)

/-- Exact `A_inner` commitment opening of `Power2Round` root `u` matching deterministic `PcsTreeShape`. -/
def OpensWithShape (vk : PcsVk) :
    {s : Nat} → PcsTreeShape vk s → Power2RoundRoot vk.pcsRank → RingDigits s → Prop
  | _, .single _ hs _, u, W =>
    (∀ i k, (W i k).natAbs ≤ DIGIT_BOUND) ∧
    (∀ r : Fin vk.pcsRank, commitInnerR60 vk hs (digitsToR60 W) r = u.toR60 r)
  | _, .blockTree m rBlk tLen hrMax _ planeIdx parent, u, W =>
    (∀ i k, (W i k).natAbs ≤ DIGIT_BOUND) ∧
    ∃ T_digits : RingDigits tLen,
      OpensWithShape vk parent u T_digits ∧
      ∀ (j : Fin m) (r : Fin vk.pcsRank),
        commitInnerR60 vk hrMax
          (fun ρ => intToRq P60 64 (W ⟨j.val * rBlk + ρ.val, by
            have hj := j.isLt; have hρ := ρ.isLt
            have : (j.val + 1) * rBlk ≤ m * rBlk := Nat.mul_le_mul_right rBlk hj
            rw [Nat.succ_mul] at this; omega⟩)) r =
        recompose4PlanesR60
          (T_digits (planeIdx j r ⟨0, by decide⟩))
          (T_digits (planeIdx j r ⟨1, by decide⟩))
          (T_digits (planeIdx j r ⟨2, by decide⟩))
          (T_digits (planeIdx j r ⟨3, by decide⟩))

/-- Extracted bounded-digit witness opening `(u, rPt, val)` at any layer `0 ≤ h ≤ L`:
every digit coordinate is strictly bounded by `DIGIT_BOUND = 2^{14}` (`16,384`), `W` opens `u`
under `OpensWithShape`, and `evalDigitsMleE4 (digitsToR60 W) rPt = val`! -/
structure ExtractedPcsOpening (vk : PcsVk) {s : Nat} (shape : PcsTreeShape vk s)
    (u : Power2RoundRoot vk.pcsRank) (rPt : List E4) (val : E4) where
  W       : RingDigits s
  bounded : ∀ (i : Fin s) (k : Fin 64), (W i k).natAbs ≤ DIGIT_BOUND
  opens   : OpensWithShape vk shape u W
  evalEq  : evalDigitsMleE4 (digitsToR60 W) rPt = val

/-- Constructive collision extractor whenever two distinct integer witnesses `W₁ ≠ W₂`
(each bounded by `B ≤ 2 * B_FOLD_2DIGIT`, so `|W₁ - W₂| ≤ 4 * B_FOLD_2DIGIT = BETA_PCS_INF`)
open the same target `C : Fin vk.pcsRank → R60` under `A_inner`! -/
private theorem sub_eq_zero_imp_eq_F {a b : F} (h : a - b = 0) : a = b := by
  grind only

private theorem intToRq_sub_64 (a b : Fin 64 → Int) :
    intToRq P60 64 (fun i => a i - b i) = fun k => intToRq P60 64 a k - intToRq P60 64 b k := by
  obtain ⟨_, hAdd, hNeg, _⟩ := paper% intToFq_hom P60
  funext k; change paper% intToFq P60 (a k - b k) = _
  rw [Int.sub_eq_add_neg, hAdd, hNeg]; grind only

private theorem unpack_verifyTerminalUseHint (vk : PcsVk) {sLeaf : Nat}
    (uLeaf : Power2RoundRoot vk.pcsRank) (rLeafPt : List E4) (valLeaf : E4)
    (tr : PcsTerminalTranscript vk sLeaf)
    (hv : verifyTerminalUseHint vk sLeaf uLeaf rLeafPt valLeaf tr = true) :
    (∀ i, (tr.c i).natAbs ≤ 31) ∧
    (∀ col k, (tr.z1Int col k).natAbs ≤ 12 * 2 ^ vk.riceK) ∧
    (let z1Rq := fun col => intToRq P60 64 (tr.z1Int col)
     let hb := fun r k => dotR60 (vk.A_term r) z1Rq k -
       mulRq P60 64 (intToRq P60 64 tr.c) (fun j => (262144 : F) * tr.T1_term r j) k
     let z2Int := fun r k => useHintResidual (vk.riceK + 2) (hb r k) (tr.hintDelta r k)
     l2Sq tr.z1Int z2Int ≤ 2 * (vk.termWidth + vk.termRank) * 2 ^ (2 * vk.riceK) * 64 → True) ∧
    (let z1Rq := fun col => intToRq P60 64 (tr.z1Int col)
     let hb := fun r k => dotR60 (vk.A_term r) z1Rq k -
       mulRq P60 64 (intToRq P60 64 tr.c) (fun j => (262144 : F) * tr.T1_term r j) k
     let z2Int := fun r k => useHintResidual (vk.riceK + 2) (hb r k) (tr.hintDelta r k)
     l2Sq tr.z1Int z2Int ≤ 2 * (vk.termWidth + vk.termRank) * 64 * 2 ^ (2 * vk.riceK)) ∧
    verifyCubicSumcheck 0 tr.rangeStrat
      (Spliff.mle (eqE4 tr.rRangeLeaf) tr.rBitPt) tr.bitVal (tr.bitVal - 1) tr.rBitPt = true ∧
    (∀ limb : Fin 4, (tr.bitTieRing limb) 0 = e4Limb tr.bitVal limb ∧
      ∀ k : Fin 64,
        dotR60 (fun col => adjointRq (bitMleLimbTieCoeff vk.termWidth tr.rBitPt limb col))
          (fun col => intToRq P60 64 (tr.z1Int col)) k =
        tr.wBitTie limb k + mulRq P60 64 (intToRq P60 64 tr.c) (tr.bitTieRing limb) k) ∧
    ((if hs : sLeaf ≤ vk.maxBlock then
      (let cmW := commitInnerWeightsE4 vk hs tr.etaLeaf tr.uLeafVec
       let evW : Fin sLeaf → Fin 64 → E4 := fun i k => eqE4 rLeafPt (i.val * 64 + k.val)
       let totW : Fin sLeaf → Fin 64 → E4 := fun i k => cmW i k + tr.gammaLeaf * evW i k
       let cOff := (compileDigitLinearForm totW).1
       let bitW := (compileDigitLinearForm totW).2
       let rhsCm := evalRootDotE4 uLeaf.toR60 tr.etaLeaf tr.uLeafVec
       let targetLin := (rhsCm + tr.gammaLeaf * valLeaf) - cOff
       verifyQuadSumcheck targetLin tr.linStrat (Spliff.mle bitW tr.rBitPt) tr.bitVal tr.rBitPt)
     else false) = true) := by
  unfold verifyTerminalUseHint at hv
  -- `&&` is left-associative: `((((((A1 && A2) && A3) && A4) && A5_c) && A6_hint) && A7_z1) && ((((B1_l2 && B2_cub) && B3_limb) && B4_tie) && B5_lin)`
  obtain ⟨hLeft, hRight⟩ := Bool.and_eq_true_iff.mp hv
  obtain ⟨hL6, hZ1All⟩ := Bool.and_eq_true_iff.mp hLeft
  obtain ⟨hL5, _⟩ := Bool.and_eq_true_iff.mp hL6
  obtain ⟨_, hCAll⟩ := Bool.and_eq_true_iff.mp hL5
  obtain ⟨hR4, hLin⟩ := Bool.and_eq_true_iff.mp hRight
  obtain ⟨hR3, _⟩ := Bool.and_eq_true_iff.mp hR4
  obtain ⟨hR2, hLimbAll⟩ := Bool.and_eq_true_iff.mp hR3
  obtain ⟨hL2Dec, hCub⟩ := Bool.and_eq_true_iff.mp hR2
  refine ⟨?_, ?_, fun _ => trivial, of_decide_eq_true hL2Dec, hCub, ?_, hLin⟩
  · intro i
    exact of_decide_eq_true ((List.all_eq_true.mp hCAll) i (List.mem_finRange i))
  · intro col k
    have hc := (List.all_eq_true.mp hZ1All) col (List.mem_finRange col)
    exact of_decide_eq_true ((List.all_eq_true.mp hc) k (List.mem_finRange k))
  · intro limb
    have hl := (List.all_eq_true.mp hLimbAll) limb (List.mem_finRange limb)
    obtain ⟨hl0, hlK⟩ := Bool.and_eq_true_iff.mp hl
    exact ⟨of_decide_eq_true hl0,
      fun k => of_decide_eq_true ((List.all_eq_true.mp hlK) k (List.mem_finRange k))⟩

theorem collisionOfDistinctInnerOpenings (vk : PcsVk) {s B : Nat}
    (hs : s ≤ vk.maxBlock) (hHard : s ≤ PCS_HARD_BLOCK) (hB : 2 * B ≤ BETA_PCS_INF)
    (C : Fin vk.pcsRank → R60) (W₁ W₂ : RingDigits s)
    (hb₁ : ∀ i k, (W₁ i k).natAbs ≤ B)
    (hb₂ : ∀ i k, (W₂ i k).natAbs ≤ B)
    (hop₁ : ∀ r, commitInnerR60 vk hs (digitsToR60 W₁) r = C r)
    (hop₂ : ∀ r, commitInnerR60 vk hs (digitsToR60 W₂) r = C r)
    (hdiff : ∃ i k, W₁ i k ≠ W₂ i k) : Nonempty (InnerMsisCollision vk) := by
  let v : RingDigits s := fun i k => W₁ i k - W₂ i k
  have hbeta : ∀ i k, (v i k).natAbs ≤ BETA_PCS_INF := by
    intro i k
    have htri := Int.natAbs_sub_le (W₁ i k) (W₂ i k)
    have h1 := hb₁ i k; have h2 := hb₂ i k
    dsimp only [v]; omega
  have hnw : ∀ i k, 2 * (v i k).natAbs < P60 := by
    intro i k
    have hb := hbeta i k
    have hcap := beta_pcs_nowrap_and_hard.1
    omega
  have hnz : ∃ i k, v i k % (P60 : Int) ≠ 0 := by
    obtain ⟨i, k, hne⟩ := hdiff
    refine ⟨i, k, fun hmod => hne ?_⟩
    have hdvd : (P60 : Int) ∣ (W₁ i k - W₂ i k) := Int.dvd_of_emod_eq_zero hmod
    have hlt : (W₁ i k - W₂ i k).natAbs < P60 := by
      have h1 := hnw i k; dsimp only [v] at h1; omega
    have hz := Int.eq_zero_of_dvd_of_natAbs_lt_natAbs hdvd hlt
    omega
  have hker : ∀ r : Fin vk.pcsRank,
      commitInnerR60 vk hs (digitsToR60 v) r = zeroRq P60 64 := by
    intro r
    unfold commitInnerR60
    have hsubRq : digitsToR60 v = fun i k => digitsToR60 W₁ i k - digitsToR60 W₂ i k := by
      funext i k
      obtain ⟨_, hAdd, hNeg, _⟩ := paper% intToFq_hom P60
      change paper% intToFq P60 (W₁ i k - W₂ i k) =
        paper% intToFq P60 (W₁ i k) - paper% intToFq P60 (W₂ i k)
      rw [Int.sub_eq_add_neg, hAdd, hNeg]
      grind only
    rw [hsubRq]
    have hdotSub : ∀ {w : Nat} (row x y : Fin w → R60),
        dotR60 row (fun c j => x c j - y c j) = fun j => dotR60 row x j - dotR60 row y j := by
      intro w row x y; funext j; unfold dotR60
      have aux : ∀ l : List (Fin w),
          l.foldr (fun col acc => mulRq P60 64 (row col) (fun t => x col t - y col t) j + acc) (0 : F) =
          l.foldr (fun col acc => mulRq P60 64 (row col) (x col) j + acc) (0 : F) -
          l.foldr (fun col acc => mulRq P60 64 (row col) (y col) j + acc) (0 : F) := by
        intro l; induction l with
        | nil => simp only [List.foldr_nil]; decide
        | cons col ls ih =>
          have hadd : mulRq P60 64 (row col) (fun t => x col t - y col t) j +
              mulRq P60 64 (row col) (y col) j = mulRq P60 64 (row col) (x col) j := by
            unfold mulRq; rw [← sumFq_add]; apply congrArg (sumFq P60 64)
            funext idx; dsimp only; split <;> grind only
          rw [List.foldr_cons, List.foldr_cons, List.foldr_cons, ih]
          grind only
      exact aux (List.finRange w)
    rw [hdotSub]
    have h1 := hop₁ r; have h2 := hop₂ r
    unfold commitInnerR60 at h1 h2
    rw [h1, h2]
    funext k; unfold zeroRq; grind only
  have hl2 : vecSq64 v ≤ BETA_PCS_HARD_SQ := by
    have hlist : ∀ {α : Type} (l : List α) (f : α → Nat) (C : Nat),
        (∀ x ∈ l, f x ≤ C) → (l.map f).sum ≤ l.length * C := by
      intro α l f C hC; induction l with
      | nil => simp
      | cons x xs ih =>
        have hx := hC x (.head _); have hxs := ih (fun y hy => hC y (.tail _ hy))
        simp only [List.map_cons, List.sum_cons, List.length_cons, Nat.succ_mul]; omega
    have h1 : vecSq64 v ≤ s * (64 * (BETA_PCS_INF * BETA_PCS_INF)) := by
      unfold vecSq64 ringSq64
      have hr := hlist (List.finRange s) _ (64 * (BETA_PCS_INF * BETA_PCS_INF)) (fun i _ => by
        have hk := hlist (List.finRange 64) _ (BETA_PCS_INF * BETA_PCS_INF)
          (fun k _ => Nat.mul_le_mul (hbeta i k) (hbeta i k))
        simpa [List.length_finRange] using hk)
      simpa [List.length_finRange] using hr
    have h2 : s * (64 * (BETA_PCS_INF * BETA_PCS_INF)) ≤
        PCS_HARD_BLOCK * (64 * (BETA_PCS_INF * BETA_PCS_INF)) :=
      Nat.mul_le_mul_right _ hHard
    have hassoc : PCS_HARD_BLOCK * (64 * (BETA_PCS_INF * BETA_PCS_INF)) = BETA_PCS_HARD_SQ := by
      unfold BETA_PCS_HARD_SQ; ac_rfl
    exact hassoc ▸ Nat.le_trans h1 h2
  exact ⟨⟨s, hs, hHard, v, hnz, hker, hbeta, hnw, hl2⟩⟩

/-- Constructive unit-cleared terminal witness readout `xExt = (c_1 - c_2)^{-1} (z1_1 - z1_2)`
from two accepting terminal `use_hint` transcripts. -/
def extractLeafTerminalRq {vk : PcsVk} {sLeaf : Nat}
    (p1 p2 : PcsTerminalTranscript vk sLeaf) : Fin vk.termWidth → R60 :=
  let fDiff := intToRq P60 64 (fun i => p1.c i - p2.c i)
  let uInv := invRq P60 3 ZETA16 fDiff
  fun col => mulRq P60 64 uInv
    (fun k => intToRq P60 64 (p1.z1Int col) k - intToRq P60 64 (p2.z1Int col) k)

/-- Cross-clearing two distinct 2-fork terminal openings `(p1, p2)` and `(q1, q2)` of the same
compressed commitment `T1_term` (`riceK ≤ 26`, `termWidth + termRank ≤ 410`) yields an explicit
non-zero short `[A_term | I]` Module-SIS collision with strict `< P60 / 2` non-wrap! -/
theorem collisionOfDistinctTerminalOpenings (vk : PcsVk) {sLeaf : Nat}
    (uLeaf : Power2RoundRoot vk.pcsRank) (rPt₁ rPt₂ : List E4) (val₁ val₂ : E4)
    (p1 p2 q1 q2 : PcsTerminalTranscript vk sLeaf)
    (hk : vk.riceK ≤ 26) (hdim : vk.termWidth + vk.termRank ≤ 410)
    (hp1 : verifyTerminalUseHint vk sLeaf uLeaf rPt₁ val₁ p1 = true)
    (hp2 : verifyTerminalUseHint vk sLeaf uLeaf rPt₁ val₁ p2 = true)
    (hq1 : verifyTerminalUseHint vk sLeaf uLeaf rPt₂ val₂ q1 = true)
    (hq2 : verifyTerminalUseHint vk sLeaf uLeaf rPt₂ val₂ q2 = true)
    (hT_p : p1.T1_term = p2.T1_term) (hT_q : q1.T1_term = q2.T1_term)
    (hT_pq : p1.T1_term = q1.T1_term)
    (hmod_p : ∃ i, p1.c i % 4 ≠ p2.c i % 4)
    (hmod_q : ∃ i, q1.c i % 4 ≠ q2.c i % 4)
    (hhigh_p : ∀ r k,
      useHintHigh (vk.riceK + 2)
        (dotR60 (vk.A_term r) (fun col => intToRq P60 64 (p1.z1Int col)) k -
          mulRq P60 64 (intToRq P60 64 p1.c) (fun j => (262144 : F) * p1.T1_term r j) k)
        (p1.hintDelta r k) =
      useHintHigh (vk.riceK + 2)
        (dotR60 (vk.A_term r) (fun col => intToRq P60 64 (p2.z1Int col)) k -
          mulRq P60 64 (intToRq P60 64 p2.c) (fun j => (262144 : F) * p2.T1_term r j) k)
        (p2.hintDelta r k))
    (hhigh_q : ∀ r k,
      useHintHigh (vk.riceK + 2)
        (dotR60 (vk.A_term r) (fun col => intToRq P60 64 (q1.z1Int col)) k -
          mulRq P60 64 (intToRq P60 64 q1.c) (fun j => (262144 : F) * q1.T1_term r j) k)
        (q1.hintDelta r k) =
      useHintHigh (vk.riceK + 2)
        (dotR60 (vk.A_term r) (fun col => intToRq P60 64 (q2.z1Int col)) k -
          mulRq P60 64 (intToRq P60 64 q2.c) (fun j => (262144 : F) * q2.T1_term r j) k)
        (q2.hintDelta r k))
    (hdiff : ∃ col k, extractLeafTerminalRq p1 p2 col k ≠ extractLeafTerminalRq q1 q2 col k) :
    Nonempty (TerminalMsisCollision vk) := by
  obtain ⟨hc_p1, hz1_p1, _, hl2_p1, _, _, _⟩ := unpack_verifyTerminalUseHint vk uLeaf rPt₁ val₁ p1 hp1
  obtain ⟨hc_p2, hz1_p2, _, hl2_p2, _, _, _⟩ := unpack_verifyTerminalUseHint vk uLeaf rPt₁ val₁ p2 hp2
  obtain ⟨hc_q1, hz1_q1, _, hl2_q1, _, _, _⟩ := unpack_verifyTerminalUseHint vk uLeaf rPt₂ val₂ q1 hq1
  obtain ⟨hc_q2, hz1_q2, _, hl2_q2, _, _, _⟩ := unpack_verifyTerminalUseHint vk uLeaf rPt₂ val₂ q2 hq2
  let δp : Fin 64 → Int := fun i => p1.c i - p2.c i
  let δq : Fin 64 → Int := fun i => q1.c i - q2.c i
  obtain ⟨hδp_bd, hfp_u, hup_f⟩ := mod4_lift_unit_diff p1.c p2.c hc_p1 hc_p2 hmod_p
  obtain ⟨hδq_bd, hfq_u, huq_f⟩ := mod4_lift_unit_diff q1.c q2.c hc_q1 hc_q2 hmod_q
  let Δz1_p : Fin vk.termWidth → Fin 64 → Int := fun col k => p1.z1Int col k - p2.z1Int col k
  let Δz1_q : Fin vk.termWidth → Fin 64 → Int := fun col k => q1.z1Int col k - q2.z1Int col k
  let z2_p1 : Fin vk.termRank → Fin 64 → Int := fun r k =>
    useHintResidual (vk.riceK + 2)
      (dotR60 (vk.A_term r) (fun col => intToRq P60 64 (p1.z1Int col)) k -
        mulRq P60 64 (intToRq P60 64 p1.c) (fun j => (262144 : F) * p1.T1_term r j) k)
      (p1.hintDelta r k)
  let z2_p2 : Fin vk.termRank → Fin 64 → Int := fun r k =>
    useHintResidual (vk.riceK + 2)
      (dotR60 (vk.A_term r) (fun col => intToRq P60 64 (p2.z1Int col)) k -
        mulRq P60 64 (intToRq P60 64 p2.c) (fun j => (262144 : F) * p2.T1_term r j) k)
      (p2.hintDelta r k)
  let z2_q1 : Fin vk.termRank → Fin 64 → Int := fun r k =>
    useHintResidual (vk.riceK + 2)
      (dotR60 (vk.A_term r) (fun col => intToRq P60 64 (q1.z1Int col)) k -
        mulRq P60 64 (intToRq P60 64 q1.c) (fun j => (262144 : F) * q1.T1_term r j) k)
      (q1.hintDelta r k)
  let z2_q2 : Fin vk.termRank → Fin 64 → Int := fun r k =>
    useHintResidual (vk.riceK + 2)
      (dotR60 (vk.A_term r) (fun col => intToRq P60 64 (q2.z1Int col)) k -
        mulRq P60 64 (intToRq P60 64 q2.c) (fun j => (262144 : F) * q2.T1_term r j) k)
      (q2.hintDelta r k)
  let Δz2_p : Fin vk.termRank → Fin 64 → Int := fun r k => z2_p1 r k - z2_p2 r k
  let Δz2_q : Fin vk.termRank → Fin 64 → Int := fun r k => z2_q1 r k - z2_q2 r k
  -- Cross-multiplied integer collision vectors `v1 = δq * Δz1_p - δp * Δz1_q`, `v2 = δq * Δz2_p - δp * Δz2_q`
  let v1 : Fin vk.termWidth → Fin 64 → Int :=
    fun col k => mulPoly64Int δq (Δz1_p col) k - mulPoly64Int δp (Δz1_q col) k
  let v2 : Fin vk.termRank → Fin 64 → Int :=
    fun r k => mulPoly64Int δq (Δz2_p r) k - mulPoly64Int δp (Δz2_q r) k
  -- Prove coordinate bounds on `v1` and `v2`
  have hpowK : 2 ^ vk.riceK ≤ 2 ^ 26 := Nat.pow_le_pow_right (by decide) hk
  have hmulBnd (a b : Fin 64 → Int) (Ba Bb : Nat)
      (ha : ∀ i, (a i).natAbs ≤ Ba) (hb : ∀ i, (b i).natAbs ≤ Bb) (k : Fin 64) :
      (mulPoly64Int a b k).natAbs ≤ 64 * (Ba * Bb) := by
    unfold mulPoly64Int
    have aux : ∀ n, (sumR n fun i =>
        let j := if i ≤ k.val then k.val - i else k.val + 64 - i
        let term := a ⟨i % 64, Nat.mod_lt _ (by decide)⟩ * b ⟨j % 64, Nat.mod_lt _ (by decide)⟩
        if i ≤ k.val then term else -term).natAbs ≤ n * (Ba * Bb) := by
      intro n; induction n with
      | zero => simp [sumR]
      | succ n ih =>
        rw [sumR, Nat.succ_mul]
        apply Nat.le_trans (Int.natAbs_add_le ..)
        apply Nat.add_le_add ih
        dsimp only; split
        · rw [Int.natAbs_mul]; exact Nat.mul_le_mul (ha _) (hb _)
        · rw [Int.natAbs_neg, Int.natAbs_mul]; exact Nat.mul_le_mul (ha _) (hb _)
    exact aux 64
  have hnw1 : ∀ col k, 2 * (v1 col k).natAbs < P60 := by
    intro col k
    have hdp : ∀ j, (Δz1_p col j).natAbs ≤ 24 * 2 ^ vk.riceK := fun j =>
      Nat.le_trans (Int.natAbs_sub_le ..) (by have := hz1_p1 col j; have := hz1_p2 col j; omega)
    have hdq : ∀ j, (Δz1_q col j).natAbs ≤ 24 * 2 ^ vk.riceK := fun j =>
      Nat.le_trans (Int.natAbs_sub_le ..) (by have := hz1_q1 col j; have := hz1_q2 col j; omega)
    have hm1 := hmulBnd δq (Δz1_p col) 62 (24 * 2 ^ vk.riceK) hδq_bd hdp k
    have hm2 := hmulBnd δp (Δz1_q col) 62 (24 * 2 ^ vk.riceK) hδp_bd hdq k
    have htri := Int.natAbs_sub_le (mulPoly64Int δq (Δz1_p col) k) (mulPoly64Int δp (Δz1_q col) k)
    dsimp only [v1]; unfold P60; omega
  have hz2Bnd (z1 : Fin vk.termWidth → Fin 64 → Int) (z2 : Fin vk.termRank → Fin 64 → Int)
      (hl2 : l2Sq z1 z2 ≤ 2 * (vk.termWidth + vk.termRank) * 64 * 2 ^ (2 * vk.riceK))
      (r : Fin vk.termRank) (k : Fin 64) :
      (z2 r k).natAbs ≤ 230 * 2 ^ vk.riceK := by
    have hmem : ∀ (l : List Nat) {x : Nat}, x ∈ l → x ≤ l.sum := by
      intro l; induction l with
      | nil => intro _ h; nomatch h
      | cons hd tl ih =>
        intro x hx
        rcases List.mem_cons.mp hx with rfl | htl
        · simp
        · exact Nat.le_trans (ih htl) (by simp)
    have hcsq : (z2 r k).natAbs * (z2 r k).natAbs ≤ vecSq64 z2 :=
      Nat.le_trans (hmem _ (List.mem_map.mpr ⟨k, List.mem_finRange k, rfl⟩))
        (hmem _ (List.mem_map.mpr ⟨r, List.mem_finRange r, rfl⟩))
    have hleTot : vecSq64 z2 ≤ 52480 * (2 ^ vk.riceK * 2 ^ vk.riceK) := by
      unfold l2Sq at hl2
      rw [Nat.two_mul vk.riceK, Nat.pow_add] at hl2
      have h1 : 2 * (vk.termWidth + vk.termRank) * 64 ≤ 52480 := by omega
      exact Nat.le_trans (by omega) (Nat.mul_le_mul_right _ h1)
    have hpos : 0 < 2 ^ vk.riceK := Nat.pow_pos (by decide)
    have h529 : 52480 * (2 ^ vk.riceK * 2 ^ vk.riceK) <
        (230 * 2 ^ vk.riceK + 1) * (230 * 2 ^ vk.riceK + 1) := by
      let pk := 2 ^ vk.riceK
      have hexp : (230 * pk + 1) * (230 * pk + 1) = 52900 * (pk * pk) + 460 * pk + 1 := by
        rw [Nat.add_mul, Nat.mul_add, Nat.mul_add]
        have h1 : (230 * pk) * (230 * pk) = 52900 * (pk * pk) := by ac_rfl
        rw [h1]; omega
      dsimp only [pk] at hexp; rw [hexp]; omega
    have hlt := Nat.lt_of_le_of_lt (Nat.le_trans hcsq hleTot) h529
    apply Classical.byContradiction
    intro hgt
    have hge : 230 * 2 ^ vk.riceK + 1 ≤ (z2 r k).natAbs := by omega
    have := Nat.mul_le_mul hge hge; omega
  have hnw2 : ∀ r k, 2 * (v2 r k).natAbs < P60 := by
    intro r k
    have hdp : ∀ j, (Δz2_p r j).natAbs ≤ 460 * 2 ^ vk.riceK := fun j => by
      have h1 := hz2Bnd p1.z1Int z2_p1 hl2_p1 r j
      have h2 := hz2Bnd p2.z1Int z2_p2 hl2_p2 r j
      have ht := Int.natAbs_sub_le (z2_p1 r j) (z2_p2 r j)
      dsimp only [Δz2_p]; omega
    have hdq : ∀ j, (Δz2_q r j).natAbs ≤ 460 * 2 ^ vk.riceK := fun j => by
      have h1 := hz2Bnd q1.z1Int z2_q1 hl2_q1 r j
      have h2 := hz2Bnd q2.z1Int z2_q2 hl2_q2 r j
      have ht := Int.natAbs_sub_le (z2_q1 r j) (z2_q2 r j)
      dsimp only [Δz2_q]; omega
    have hm1 := hmulBnd δq (Δz2_p r) 62 (460 * 2 ^ vk.riceK) hδq_bd hdp k
    have hm2 := hmulBnd δp (Δz2_q r) 62 (460 * 2 ^ vk.riceK) hδp_bd hdq k
    have htri := Int.natAbs_sub_le (mulPoly64Int δq (Δz2_p r) k) (mulPoly64Int δp (Δz2_q r) k)
    dsimp only [v2]; unfold P60; omega
  -- Homomorphism & ring algebra via `Spliff.UnifiedProtocol` (`uprot%`)
  have hSubRq := intToRq_sub_64
  let fp := intToRq P60 64 δp
  let fq := intToRq P60 64 δq
  let up := invRq P60 3 ZETA16 fp
  let uq := invRq P60 3 ZETA16 fq
  have hv1Rq (col : Fin vk.termWidth) :
      digitsToR60 v1 col =
        fun k => mulRq P60 64 fq (intToRq P60 64 (Δz1_p col)) k -
                 mulRq P60 64 fp (intToRq P60 64 (Δz1_q col)) k := by
    unfold digitsToR60
    change intToRq P60 64 (fun k => mulPoly64Int δq (Δz1_p col) k - mulPoly64Int δp (Δz1_q col) k) = _
    rw [hSubRq, uprot% intToRq_mulPoly64Int, uprot% intToRq_mulPoly64Int]
  have hv2Rq (r : Fin vk.termRank) :
      intToRq P60 64 (v2 r) =
        fun k => mulRq P60 64 fq (intToRq P60 64 (Δz2_p r)) k -
                 mulRq P60 64 fp (intToRq P60 64 (Δz2_q r)) k := by
    change intToRq P60 64 (fun k => mulPoly64Int δq (Δz2_p r) k - mulPoly64Int δp (Δz2_q r) k) = _
    rw [hSubRq, uprot% intToRq_mulPoly64Int, uprot% intToRq_mulPoly64Int]
  -- Non-zeroness of `v1` mod `P60` from `extractLeafTerminalRq p1 p2 ≠ extractLeafTerminalRq q1 q2`
  have hnz : ∃ (col : Fin vk.termWidth) (k : Fin 64), v1 col k % (P60 : Int) ≠ 0 := by
    obtain ⟨col, k, hne⟩ := hdiff
    by_cases hmod0 : ∃ j : Fin 64, v1 col j % (P60 : Int) ≠ 0
    · obtain ⟨j, hj⟩ := hmod0; exact ⟨col, j, hj⟩
    · exfalso; apply hne
      have hv1Zero : digitsToR60 v1 col = zeroRq P60 64 := by
        funext j
        have h0 : v1 col j % (P60 : Int) = 0 :=
          Classical.byContradiction fun ne => hmod0 ⟨j, ne⟩
        have hdvd : (P60 : Int) ∣ v1 col j := Int.dvd_of_emod_eq_zero h0
        have hlt : (v1 col j).natAbs < P60 := by have := hnw1 col j; omega
        have heq0 := Int.eq_zero_of_dvd_of_natAbs_lt_natAbs hdvd hlt
        unfold digitsToR60 zeroRq
        change paper% intToFq P60 (v1 col j) = 0
        rw [heq0]; decide +kernel
      have heqCross : mulRq P60 64 fq (intToRq P60 64 (Δz1_p col)) =
          mulRq P60 64 fp (intToRq P60 64 (Δz1_q col)) := by
        rw [hv1Rq col] at hv1Zero
        funext j
        have hj := congrFun hv1Zero j
        dsimp only [zeroRq] at hj
        exact sub_eq_zero_imp_eq_F hj
      -- Multiply both sides by `up` and `uq` to obtain `extractLeafTerminalRq p1 p2 col = extractLeafTerminalRq q1 q2 col`
      have h1 := congrArg (fun z => mulRq P60 64 up (mulRq P60 64 uq z)) heqCross
      dsimp only at h1
      rw [← uprot% mulRq_assoc uq fq, huq_f, uprot% mulRq_one_left] at h1
      rw [uprot% mulRq_comm uq (mulRq P60 64 fp _), ← uprot% mulRq_assoc up,
          ← uprot% mulRq_assoc up fp, hup_f, uprot% mulRq_one_left, uprot% mulRq_comm] at h1
      unfold extractLeafTerminalRq
      have hpSub : (fun j => intToRq P60 64 (p1.z1Int col) j - intToRq P60 64 (p2.z1Int col) j) =
          intToRq P60 64 (Δz1_p col) := (hSubRq (p1.z1Int col) (p2.z1Int col)).symm
      have hqSub : (fun j => intToRq P60 64 (q1.z1Int col) j - intToRq P60 64 (q2.z1Int col) j) =
          intToRq P60 64 (Δz1_q col) := (hSubRq (q1.z1Int col) (q2.z1Int col)).symm
      dsimp only
      rw [hpSub, hqSub]
      exact congrFun h1 k
  -- `[A_term | I] · (v1, v2) = 0` in `R_60` (`T1_term` cancels identically!)
  have hforkDiff {rPt : List E4} {val : E4}
      (a1 a2 : PcsTerminalTranscript vk sLeaf)
      (hT : a1.T1_term = a2.T1_term)
      (hhigh : ∀ r k,
        useHintHigh (vk.riceK + 2)
          (dotR60 (vk.A_term r) (fun col => intToRq P60 64 (a1.z1Int col)) k -
            mulRq P60 64 (intToRq P60 64 a1.c) (fun j => (262144 : F) * a1.T1_term r j) k)
          (a1.hintDelta r k) =
        useHintHigh (vk.riceK + 2)
          (dotR60 (vk.A_term r) (fun col => intToRq P60 64 (a2.z1Int col)) k -
            mulRq P60 64 (intToRq P60 64 a2.c) (fun j => (262144 : F) * a2.T1_term r j) k)
          (a2.hintDelta r k))
      (r : Fin vk.termRank) :
      let dz1 : Fin vk.termWidth → R60 := fun col =>
        intToRq P60 64 (fun k => a1.z1Int col k - a2.z1Int col k)
      let dz2 : R60 := intToRq P60 64 (fun k =>
        useHintResidual (vk.riceK + 2)
          (dotR60 (vk.A_term r) (fun col => intToRq P60 64 (a1.z1Int col)) k -
            mulRq P60 64 (intToRq P60 64 a1.c) (fun j => (262144 : F) * a1.T1_term r j) k)
          (a1.hintDelta r k) -
        useHintResidual (vk.riceK + 2)
          (dotR60 (vk.A_term r) (fun col => intToRq P60 64 (a2.z1Int col)) k -
            mulRq P60 64 (intToRq P60 64 a2.c) (fun j => (262144 : F) * a2.T1_term r j) k)
          (a2.hintDelta r k))
      (fun k => dotR60 (vk.A_term r) dz1 k + dz2 k) =
        mulRq P60 64 (intToRq P60 64 fun i => a1.c i - a2.c i)
          (fun j => (262144 : F) * a1.T1_term r j) := by
    intro dz1 dz2
    funext k
    let hb1 := dotR60 (vk.A_term r) (fun col => intToRq P60 64 (a1.z1Int col)) k -
      mulRq P60 64 (intToRq P60 64 a1.c) (fun j => (262144 : F) * a1.T1_term r j) k
    let hb2 := dotR60 (vk.A_term r) (fun col => intToRq P60 64 (a2.z1Int col)) k -
      mulRq P60 64 (intToRq P60 64 a2.c) (fun j => (262144 : F) * a2.T1_term r j) k
    have hu1 := (useHintResidual_spec (vk.riceK + 2) hb1 (a1.hintDelta r k)).2
    have hu2 := (useHintResidual_spec (vk.riceK + 2) hb2 (a2.hintDelta r k)).2
    have hhEq : useHintHigh (vk.riceK + 2) hb1 (a1.hintDelta r k) =
        useHintHigh (vk.riceK + 2) hb2 (a2.hintDelta r k) := hhigh r k
    rw [← hhEq] at hu2
    have hdz1Eq : dz1 = fun col j =>
        intToRq P60 64 (a1.z1Int col) j - intToRq P60 64 (a2.z1Int col) j :=
      funext fun col => hSubRq (a1.z1Int col) (a2.z1Int col)
    have hdz2Eq : dz2 k =
        intToRq P60 64 (fun j => useHintResidual (vk.riceK + 2)
          (dotR60 (vk.A_term r) (fun col => intToRq P60 64 (a1.z1Int col)) j -
            mulRq P60 64 (intToRq P60 64 a1.c) (fun i => (262144 : F) * a1.T1_term r i) j)
          (a1.hintDelta r j)) k -
        intToRq P60 64 (fun j => useHintResidual (vk.riceK + 2)
          (dotR60 (vk.A_term r) (fun col => intToRq P60 64 (a2.z1Int col)) j -
            mulRq P60 64 (intToRq P60 64 a2.c) (fun i => (262144 : F) * a2.T1_term r i) j)
          (a2.hintDelta r j)) k := congrFun (hSubRq _ _) k
    have hdot := congrFun (uprot% dotR60_sub (vk.A_term r)
      (fun col => intToRq P60 64 (a1.z1Int col))
      (fun col => intToRq P60 64 (a2.z1Int col))) k
    have hmd := uprot% mulDiff a1.c a2.c (fun j => (262144 : F) * a1.T1_term r j) k
    rw [hdz1Eq, hdot, hdz2Eq]
    change (dotR60 (vk.A_term r) (fun col => intToRq P60 64 (a1.z1Int col)) k -
        dotR60 (vk.A_term r) (fun col => intToRq P60 64 (a2.z1Int col)) k) +
      (paper% intToFq P60 (useHintResidual (vk.riceK + 2) hb1 (a1.hintDelta r k)) -
        paper% intToFq P60 (useHintResidual (vk.riceK + 2) hb2 (a2.hintDelta r k))) = _
    dsimp only [hb1, hb2] at hu1 hu2
    rw [← hT] at hu2
    grind only
  have hker : ∀ r : Fin vk.termRank, ∀ k : Fin 64,
      dotR60 (vk.A_term r) (digitsToR60 v1) k + intToRq P60 64 (v2 r) k = 0 := by
    intro r k
    have hp := hforkDiff (rPt := rPt₁) (val := val₁) p1 p2 hT_p hhigh_p r
    have hq := hforkDiff (rPt := rPt₂) (val := val₂) q1 q2 hT_q hhigh_q r
    rw [← hT_pq] at hq
    have hv1Fun : digitsToR60 v1 =
        fun col j => mulRq P60 64 fq (intToRq P60 64 (Δz1_p col)) j -
                     mulRq P60 64 fp (intToRq P60 64 (Δz1_q col)) j :=
      funext hv1Rq
    rw [hv1Fun]
    have hdot1 := congrFun (uprot% dotR60_sub (vk.A_term r)
      (fun col => mulRq P60 64 fq (intToRq P60 64 (Δz1_p col)))
      (fun col => mulRq P60 64 fp (intToRq P60 64 (Δz1_q col)))) k
    rw [hdot1, uprot% dotR60_scale, uprot% dotR60_scale, hv2Rq r]
    have hmulP := congrArg (mulRq P60 64 fq) hp
    have hmulQ := congrArg (mulRq P60 64 fp) hq
    rw [uprot% mulRq_add_right, ← uprot% mulRq_assoc] at hmulP hmulQ
    rw [uprot% mulRq_comm fq fp] at hmulP
    have hkp := congrFun hmulP k
    have hkq := congrFun hmulQ k
    grind only
  exact ⟨⟨v1, v2, hnz, hker, hnw1, hnw2⟩⟩

/-- Unit-step coordinate increment `cBase + e_j` (`+1` at constant coefficient `k = 0` of block `j`). -/
def unitStepChallenge {m : Nat} (cBase : Fin m → PM.Poly) (j : Fin m) : Fin m → PM.Poly :=
  fun i k => if i = j ∧ k.val = 0 then cBase i k + 1 else cBase i k

/-- Adjoint identity for `commitInnerWeightsE4`:
`∑_{i < s, k < 64} commitInnerWeightsE4[i, k] * W[i, k] = evalRootDotE4 (commitInnerR60 W) η u`. -/
theorem commitInnerWeightsE4_spec (vk : PcsVk) {s : Nat} (hs : s ≤ vk.maxBlock)
    (W : Fin s → R60) (eta : Fin vk.pcsRank → E4) (u : Fin 64 → E4) :
    ((List.finRange s).map fun i =>
      ((List.finRange 64).map fun k =>
        commitInnerWeightsE4 vk hs eta u i k * embedF4 (W i k)).sum).sum =
    evalRootDotE4 (commitInnerR60 vk hs W) eta u := by
  -- Bilinear finite sum swap over `(i < s, k < 64)` and `(r < pcsRank, m < 64)`
  have hsingle (a x : R60) :
      ((List.finRange 64).map fun k =>
        ((List.finRange 64).map fun m =>
          let term := embedF4 (a ⟨(m.val + 64 - k.val) % 64, Nat.mod_lt _ (by decide)⟩) * u m
          if k.val ≤ m.val then term else -term).sum * embedF4 (x k)).sum =
      ((List.finRange 64).map fun m => u m * embedF4 (mulRq P60 64 a x m)).sum := by
    have hdistL : ∀ (l : List (Fin 64)) (f : Fin 64 → E4) (c : E4),
        (l.map f).sum * c = (l.map fun m => f m * c).sum := by
      intro l f c; induction l with
      | nil => simp [Semiring.zero_mul]
      | cons y ys ih => simp only [List.map_cons, List.sum_cons]; rw [← ih]; grind only
    have hswap : ∀ (l1 l2 : List (Fin 64)) (g : Fin 64 → Fin 64 → E4),
        (l1.map fun k => (l2.map fun m => g k m).sum).sum =
        (l2.map fun m => (l1.map fun k => g k m).sum).sum := by
      intro l1 l2 g; induction l1 with
      | nil =>
        have hz : ∀ l : List (Fin 64), (l.map fun _ => (0 : E4)).sum = 0 := by
          intro l; induction l with
          | nil => rfl
          | cons _ _ ih2 => simp only [List.map_cons, List.sum_cons, ih2]; grind only
        simp [hz l2]
      | cons k ks ih =>
        have haddMap : ∀ l : List (Fin 64),
            (l.map fun m => g k m + (ks.map fun k' => g k' m).sum).sum =
            (l.map fun m => g k m).sum + (l.map fun m => (ks.map fun k' => g k' m).sum).sum := by
          intro l; induction l with
          | nil => simp [Semiring.add_zero]
          | cons y ys ihy => simp only [List.map_cons, List.sum_cons, ihy]; grind only
        simp only [List.map_cons, List.sum_cons, ih, ← haddMap]
    conv =>
      lhs
      arg 1
      rw [show (List.map (fun k : Fin 64 =>
            ((List.finRange 64).map fun m : Fin 64 =>
              let term := embedF4 (a ⟨(m.val + 64 - k.val) % 64, Nat.mod_lt _ (by decide)⟩) * u m
              if k.val ≤ m.val then term else -term).sum * embedF4 (x k)) (List.finRange 64)) =
          (List.finRange 64).map (fun k : Fin 64 =>
            ((List.finRange 64).map fun m : Fin 64 =>
              (let term := embedF4 (a ⟨(m.val + 64 - k.val) % 64, Nat.mod_lt _ (by decide)⟩) * u m
               if k.val ≤ m.val then term else -term) * embedF4 (x k)).sum) from
            List.map_congr_left fun k _ => hdistL _ _ _]
    rw [hswap]
    apply congrArg List.sum
    apply List.map_congr_left
    intro m _
    -- Match negacyclic convolution index `i = (m + 64 - k) % 64` for fixed `m : Fin 64`
    unfold mulRq
    rw [sumFq_embedF4]
    have hpullU : ((List.finRange 64).map fun k : Fin 64 =>
        (let term := embedF4 (a ⟨(m.val + 64 - k.val) % 64, Nat.mod_lt _ (by decide)⟩) * u m
         if k.val ≤ m.val then term else -term) * embedF4 (x k)).sum =
      u m * ((List.finRange 64).map fun k : Fin 64 =>
        let term := embedF4 (a ⟨(m.val + 64 - k.val) % 64, Nat.mod_lt _ (by decide)⟩) * embedF4 (x k)
        if k.val ≤ m.val then term else -term).sum := by
      have hpullPoly : ∀ {α : Type} (l : List α) (um : E4) (fa fb : α → E4) (p : α → Bool),
          (l.map fun k => (if p k = true then fa k * um else -(fa k * um)) * fb k).sum =
          um * (l.map fun k => if p k = true then fa k * fb k else -(fa k * fb k)).sum := by
        intro α l um fa fb p; induction l with
        | nil => simp [Semiring.mul_zero]
        | cons k ks ihk =>
          simp only [List.map_cons, List.sum_cons, ihk]
          cases p k <;> simp only [↓reduceIte, Bool.false_eq_true] <;> grind only
      have hLmap : ((List.finRange 64).map fun k : Fin 64 =>
          (let term := embedF4 (a ⟨(m.val + 64 - k.val) % 64, Nat.mod_lt _ (by decide)⟩) * u m
           if k.val ≤ m.val then term else -term) * embedF4 (x k)) =
        ((List.finRange 64).map fun k : Fin 64 =>
          (if decide (k.val ≤ m.val) = true then
            embedF4 (a ⟨(m.val + 64 - k.val) % 64, Nat.mod_lt _ (by decide)⟩) * u m
           else -(embedF4 (a ⟨(m.val + 64 - k.val) % 64, Nat.mod_lt _ (by decide)⟩) * u m)) * embedF4 (x k)) := by
        apply List.map_congr_left; intro k _
        by_cases hle : k.val ≤ m.val <;> simp [hle]
      have hRmap : ((List.finRange 64).map fun k : Fin 64 =>
          let term := embedF4 (a ⟨(m.val + 64 - k.val) % 64, Nat.mod_lt _ (by decide)⟩) * embedF4 (x k)
          if k.val ≤ m.val then term else -term) =
        ((List.finRange 64).map fun k : Fin 64 =>
          if decide (k.val ≤ m.val) = true then
            embedF4 (a ⟨(m.val + 64 - k.val) % 64, Nat.mod_lt _ (by decide)⟩) * embedF4 (x k)
          else -(embedF4 (a ⟨(m.val + 64 - k.val) % 64, Nat.mod_lt _ (by decide)⟩) * embedF4 (x k))) := by
        apply List.map_congr_left; intro k _
        by_cases hle : k.val ≤ m.val <;> simp [hle]
      rw [hLmap, hRmap]
      exact hpullPoly (List.finRange 64) (u m) _ _ _
    rw [hpullU]
    congr 1
    -- Permute `k ∈ 0..63` to `i = (m + 64 - k) % 64 ∈ 0..63`
    have htotEq : Spliff.total 64 (fun i =>
        embedF4 (let j := if i ≤ m.val then m.val - i else m.val + 64 - i
                 let term := a ⟨i % 64, Nat.mod_lt _ (by decide)⟩ * x ⟨j % 64, Nat.mod_lt _ (by decide)⟩
                 if i ≤ m.val then term else -term)) =
      ((List.finRange 64).map fun i : Fin 64 =>
        let j : Fin 64 := ⟨(m.val + 64 - i.val) % 64, Nat.mod_lt _ (by decide)⟩
        let term := embedF4 (a i) * embedF4 (x j)
        if i.val ≤ m.val then term else -term).sum := by
      rw [finRange_map_sum_eq_total 64]
      have hcongr64 : ∀ c : Nat, c ≤ 64 →
          Spliff.total c (fun i =>
            embedF4 (let j := if i ≤ m.val then m.val - i else m.val + 64 - i
                     let term := a ⟨i % 64, Nat.mod_lt _ (by decide)⟩ * x ⟨j % 64, Nat.mod_lt _ (by decide)⟩
                     if i ≤ m.val then term else -term)) =
          Spliff.total c (fun i =>
            if hi : i < 64 then
              let ii : Fin 64 := ⟨i, hi⟩
              let j : Fin 64 := ⟨(m.val + 64 - ii.val) % 64, Nat.mod_lt _ (by decide)⟩
              let term := embedF4 (a ii) * embedF4 (x j)
              if ii.val ≤ m.val then term else -term
            else 0) := by
        intro c hc; induction c with
        | zero => rfl
        | succ c ihc =>
          rw [Spliff.total, Spliff.total, ihc (by omega)]
          congr 1
          have hcLt : c < 64 := hc
          have hiMod : c % 64 = c := Nat.mod_eq_of_lt hcLt
          simp only [hcLt, ↓reduceDIte]
          by_cases hle : c ≤ m.val
          · have hjMod : (m.val - c) % 64 = (m.val + 64 - c) % 64 := by
              have hmLt := m.isLt; omega
            dsimp only
            simp only [hle, ↓reduceIte, embedF4_mul]
            congr 2
            · apply Fin.ext; exact hiMod
            · apply Fin.ext; exact hjMod
          · dsimp only
            simp only [hle, ↓reduceIte, embedF4_neg, embedF4_mul]
            congr 3; apply Fin.ext; exact hiMod
      exact hcongr64 64 (Nat.le_refl 64)
    rw [htotEq]
    let perm (k : Fin 64) : Fin 64 := ⟨(m.val + 64 - k.val) % 64, Nat.mod_lt _ (by decide)⟩
    have hinv (k : Fin 64) : perm (perm k) = k := by
      apply Fin.ext; dsimp only [perm]
      have hk := k.isLt; have hm := m.isLt; omega
    have hpermList : ((List.finRange 64).map perm).Perm (List.finRange 64) := by
      have hinj : ∀ k1 k2 : Fin 64, perm k1 = perm k2 → k1 = k2 :=
        fun k1 k2 h => (hinv k1).symm.trans ((congrArg perm h).trans (hinv k2))
      have hnd : ((List.finRange 64).map perm).Nodup :=
        (List.nodup_finRange 64).map hinj
      have hsub : List.finRange 64 ⊆ (List.finRange 64).map perm := fun y _ =>
        List.mem_map.mpr ⟨perm y, List.mem_finRange _, hinv y⟩
      have hpermAux : ∀ {l1 l2 : List (Fin 64)}, l1.Nodup → l1 ⊆ l2 → l2.Nodup →
          l1.length = l2.length → l2.Perm l1 := by
        intro l1; induction l1 with
        | nil =>
          intro l2 _ _ _ hlen
          have : l2 = [] := List.eq_nil_of_length_eq_zero hlen.symm
          subst l2; exact .nil
        | cons a as iha =>
          intro l2 hnd1 hsub1 hnd2 hlen
          have haMem : a ∈ l2 := hsub1 (.head _)
          obtain ⟨hna, hndAs⟩ := List.nodup_cons.mp hnd1
          apply (List.perm_cons_erase haMem).trans
          apply List.Perm.cons
          apply iha hndAs _ (hnd2.erase a)
          · rw [List.length_erase_of_mem haMem, ← hlen, List.length_cons, Nat.add_sub_cancel]
          · intro b hb
            have hne : b ≠ a := fun e => hna (e ▸ hb)
            exact (List.mem_erase_of_ne hne).mpr (hsub1 (.tail _ hb))
      exact hpermAux (List.nodup_finRange 64) hsub hnd
        (by rw [List.length_finRange, List.length_map, List.length_finRange])
    have hsumPerm : ∀ {l1 l2 : List (Fin 64)} (hp : l1.Perm l2) (g : Fin 64 → E4),
        (l1.map g).sum = (l2.map g).sum := by
      intro l1 l2 hp g; induction hp with
      | nil => rfl
      | cons _ _ ih => simp only [List.map_cons, List.sum_cons, ih]
      | swap _ _ _ => simp only [List.map_cons, List.sum_cons]; grind only
      | trans _ _ ih1 ih2 => exact ih1.trans ih2
    rw [← hsumPerm hpermList, List.map_map]
    apply congrArg List.sum
    apply List.map_congr_left
    intro k _
    dsimp only [Function.comp_def]
    rw [hinv k]
    have hk := k.isLt; have hm := m.isLt
    by_cases hkm : k.val ≤ m.val
    · have hpm : (perm k).val ≤ m.val := by dsimp only [perm]; omega
      simp only [hkm, hpm, ↓reduceIte]
    · have hnpm : ¬ ((perm k).val ≤ m.val) := by dsimp only [perm]; omega
      simp only [hkm, hnpm, ↓reduceIte]
  -- Sum `hsingle` across `i : Fin s` and `r : Fin vk.pcsRank`
  have hswapSR : ∀ (g : Fin s → Fin vk.pcsRank → E4),
      ((List.finRange s).map fun i => ((List.finRange vk.pcsRank).map fun r => g i r).sum).sum =
      ((List.finRange vk.pcsRank).map fun r => ((List.finRange s).map fun i => g i r).sum).sum := by
    intro g
    have aux : ∀ (l1 : List (Fin s)) (l2 : List (Fin vk.pcsRank)),
        (l1.map fun i => (l2.map fun r => g i r).sum).sum =
        (l2.map fun r => (l1.map fun i => g i r).sum).sum := by
      intro l1 l2; induction l1 with
      | nil =>
        have hz : ∀ l : List (Fin vk.pcsRank), (l.map fun _ => (0 : E4)).sum = 0 := by
          intro l; induction l with
          | nil => rfl
          | cons _ _ ih2 => simp only [List.map_cons, List.sum_cons, ih2]; grind only
        simp [hz l2]
      | cons i is ih =>
        have hadd : ∀ l : List (Fin vk.pcsRank),
            (l.map fun r => g i r + (is.map fun i' => g i' r).sum).sum =
            (l.map fun r => g i r).sum + (l.map fun r => (is.map fun i' => g i' r).sum).sum := by
          intro l; induction l with
          | nil => simp [Semiring.add_zero]
          | cons y ys ihy => simp only [List.map_cons, List.sum_cons, ihy]; grind only
        simp only [List.map_cons, List.sum_cons, ih, ← hadd]
    exact aux (List.finRange s) (List.finRange vk.pcsRank)
  unfold commitInnerWeightsE4 evalRootDotE4 commitInnerR60
  have hdistR : ∀ (i : Fin s) (k : Fin 64),
      ((List.finRange vk.pcsRank).map fun r =>
        eta r * ((List.finRange 64).map fun m =>
          let term := embedF4 (vk.A_inner r ⟨i.val, Nat.lt_of_lt_of_le i.isLt hs⟩
            ⟨(m.val + 64 - k.val) % 64, Nat.mod_lt _ (by decide)⟩) * u m
          if k.val ≤ m.val then term else -term).sum).sum * embedF4 (W i k) =
      ((List.finRange vk.pcsRank).map fun r =>
        eta r * (((List.finRange 64).map fun m =>
          let term := embedF4 (vk.A_inner r ⟨i.val, Nat.lt_of_lt_of_le i.isLt hs⟩
            ⟨(m.val + 64 - k.val) % 64, Nat.mod_lt _ (by decide)⟩) * u m
          if k.val ≤ m.val then term else -term).sum * embedF4 (W i k))).sum := by
    intro i k
    have aux : ∀ l : List (Fin vk.pcsRank),
        (l.map fun r =>
          eta r * ((List.finRange 64).map fun m =>
            let term := embedF4 (vk.A_inner r ⟨i.val, Nat.lt_of_lt_of_le i.isLt hs⟩
              ⟨(m.val + 64 - k.val) % 64, Nat.mod_lt _ (by decide)⟩) * u m
            if k.val ≤ m.val then term else -term).sum).sum * embedF4 (W i k) =
        (l.map fun r =>
          eta r * (((List.finRange 64).map fun m =>
            let term := embedF4 (vk.A_inner r ⟨i.val, Nat.lt_of_lt_of_le i.isLt hs⟩
              ⟨(m.val + 64 - k.val) % 64, Nat.mod_lt _ (by decide)⟩) * u m
            if k.val ≤ m.val then term else -term).sum * embedF4 (W i k))).sum := by
      intro l; induction l with
      | nil => simp [Semiring.zero_mul]
      | cons r rs ihr => simp only [List.map_cons, List.sum_cons]; rw [← ihr]; grind only
    exact aux (List.finRange vk.pcsRank)
  have hstep1 :
      ((List.finRange s).map fun i =>
        ((List.finRange 64).map fun k =>
          ((List.finRange vk.pcsRank).map fun r =>
            eta r * ((List.finRange 64).map fun m =>
              let term := embedF4 (vk.A_inner r ⟨i.val, Nat.lt_of_lt_of_le i.isLt hs⟩
                ⟨(m.val + 64 - k.val) % 64, Nat.mod_lt _ (by decide)⟩) * u m
              if k.val ≤ m.val then term else -term).sum).sum * embedF4 (W i k)).sum).sum =
      ((List.finRange vk.pcsRank).map fun r =>
        eta r * ((List.finRange s).map fun i =>
          ((List.finRange 64).map fun m =>
            u m * embedF4 (mulRq P60 64 (vk.A_inner r ⟨i.val, Nat.lt_of_lt_of_le i.isLt hs⟩) (W i) m)).sum).sum).sum := by
    have hswapKR (i : Fin s) :
        ((List.finRange 64).map fun k =>
          ((List.finRange vk.pcsRank).map fun r =>
            eta r * (((List.finRange 64).map fun m =>
              let term := embedF4 (vk.A_inner r ⟨i.val, Nat.lt_of_lt_of_le i.isLt hs⟩
                ⟨(m.val + 64 - k.val) % 64, Nat.mod_lt _ (by decide)⟩) * u m
              if k.val ≤ m.val then term else -term).sum * embedF4 (W i k))).sum).sum =
        ((List.finRange vk.pcsRank).map fun r =>
          eta r * ((List.finRange 64).map fun m =>
            u m * embedF4 (mulRq P60 64 (vk.A_inner r ⟨i.val, Nat.lt_of_lt_of_le i.isLt hs⟩) (W i) m)).sum).sum := by
      have hsw : ∀ (l1 : List (Fin 64)) (l2 : List (Fin vk.pcsRank))
          (g : Fin 64 → Fin vk.pcsRank → E4),
          (l1.map fun k => (l2.map fun r => g k r).sum).sum =
          (l2.map fun r => (l1.map fun k => g k r).sum).sum := by
        intro l1 l2 g; induction l1 with
        | nil =>
          have hz : ∀ l : List (Fin vk.pcsRank), (l.map fun _ => (0 : E4)).sum = 0 := by
            intro l; induction l with
            | nil => rfl
            | cons _ _ ih2 => simp only [List.map_cons, List.sum_cons, ih2]; grind only
          simp [hz l2]
        | cons k ks ih =>
          have hadd : ∀ l : List (Fin vk.pcsRank),
              (l.map fun r => g k r + (ks.map fun k' => g k' r).sum).sum =
              (l.map fun r => g k r).sum + (l.map fun r => (ks.map fun k' => g k' r).sum).sum := by
            intro l; induction l with
            | nil => simp [Semiring.add_zero]
            | cons y ys ihy => simp only [List.map_cons, List.sum_cons, ihy]; grind only
          simp only [List.map_cons, List.sum_cons, ih, ← hadd]
      rw [hsw]
      apply congrArg List.sum
      apply List.map_congr_left
      intro r _
      have hpullEta : ∀ (l : List (Fin 64)) (f : Fin 64 → E4),
          (l.map fun k => eta r * f k).sum = eta r * (l.map f).sum := by
        intro l f; induction l with
        | nil => simp [Semiring.mul_zero]
        | cons y ys ihy => simp only [List.map_cons, List.sum_cons, ihy]; grind only
      rw [hpullEta, hsingle (vk.A_inner r ⟨i.val, Nat.lt_of_lt_of_le i.isLt hs⟩) (W i)]
    conv =>
      lhs
      arg 1
      rw [show (List.map (fun i : Fin s =>
            ((List.finRange 64).map fun k : Fin 64 =>
              ((List.finRange vk.pcsRank).map fun r =>
                eta r * ((List.finRange 64).map fun m =>
                  let term := embedF4 (vk.A_inner r ⟨i.val, Nat.lt_of_lt_of_le i.isLt hs⟩
                    ⟨(m.val + 64 - k.val) % 64, Nat.mod_lt _ (by decide)⟩) * u m
                  if k.val ≤ m.val then term else -term).sum).sum * embedF4 (W i k)).sum) (List.finRange s)) =
          (List.finRange s).map (fun i : Fin s =>
            ((List.finRange vk.pcsRank).map fun r =>
              eta r * ((List.finRange 64).map fun m =>
                u m * embedF4 (mulRq P60 64 (vk.A_inner r ⟨i.val, Nat.lt_of_lt_of_le i.isLt hs⟩) (W i) m)).sum).sum) from
            List.map_congr_left fun i _ => by
              rw [show (List.map _ (List.finRange 64)) = _ from
                List.map_congr_left fun k _ => hdistR i k]
              exact hswapKR i]
    rw [hswapSR]
    apply congrArg List.sum
    apply List.map_congr_left
    intro r _
    have hpullEtaS : ∀ (l : List (Fin s)) (f : Fin s → E4),
        (l.map fun i => eta r * f i).sum = eta r * (l.map f).sum := by
      intro l f; induction l with
      | nil => simp [Semiring.mul_zero]
      | cons y ys ihy => simp only [List.map_cons, List.sum_cons, ihy]; grind only
    exact hpullEtaS _ _
  rw [hstep1]
  apply congrArg List.sum
  apply List.map_congr_left
  intro r _
  -- Fold `dotR60` across `i : Fin s` for each `m : Fin 64`
  unfold dotR60
  have hfoldDot : ∀ l : List (Fin s),
      eta r * (l.map fun i =>
        ((List.finRange 64).map fun m =>
          u m * embedF4 (mulRq P60 64 (vk.A_inner r ⟨i.val, Nat.lt_of_lt_of_le i.isLt hs⟩) (W i) m)).sum).sum =
      ((List.finRange 64).map fun m =>
        (eta r * u m) * embedF4 (l.foldr (fun col acc =>
          mulRq P60 64 (vk.A_inner r ⟨col.val, Nat.lt_of_lt_of_le col.isLt hs⟩) (W col) m + acc) 0)).sum := by
    intro l; induction l with
    | nil =>
      simp only [List.map_nil, List.sum_nil, Semiring.mul_zero, List.foldr_nil, embedF4_zero]
      have hz : ∀ ls : List (Fin 64), (ls.map fun m => (eta r * u m) * (0 : E4)).sum = 0 := by
        intro ls; induction ls with
        | nil => rfl
        | cons _ _ ih2 => simp only [List.map_cons, List.sum_cons, Semiring.mul_zero, ih2]; grind only
      exact (hz _).symm
    | cons i is ih =>
      simp only [List.map_cons, List.sum_cons, List.foldr_cons]
      rw [Semiring.left_distrib, ih]
      have hpull : ∀ ls : List (Fin 64),
          eta r * (ls.map fun m =>
            u m * embedF4 (mulRq P60 64 (vk.A_inner r ⟨i.val, Nat.lt_of_lt_of_le i.isLt hs⟩) (W i) m)).sum +
          (ls.map fun m =>
            (eta r * u m) * embedF4 (is.foldr (fun col acc =>
              mulRq P60 64 (vk.A_inner r ⟨col.val, Nat.lt_of_lt_of_le col.isLt hs⟩) (W col) m + acc) 0)).sum =
          (ls.map fun m =>
            (eta r * u m) * embedF4 (mulRq P60 64 (vk.A_inner r ⟨i.val, Nat.lt_of_lt_of_le i.isLt hs⟩) (W i) m +
              is.foldr (fun col acc =>
                mulRq P60 64 (vk.A_inner r ⟨col.val, Nat.lt_of_lt_of_le col.isLt hs⟩) (W col) m + acc) 0)).sum := by
        intro ls; induction ls with
        | nil => simp [Semiring.mul_zero, Semiring.add_zero]
        | cons m ms ihm =>
          simp only [List.map_cons, List.sum_cons, embedF4_add]
          rw [← ihm]
          grind only
      exact hpull (List.finRange 64)
  exact hfoldDot (List.finRange s)

/-- Basis indicator `e_i` on `Fin n → E4` (`1` at `i`, `0` elsewhere). -/
def basisE4 {n : Nat} (i : Fin n) : Fin n → E4 :=
  fun j => if j = i then 1 else 0

private theorem basisE4_dot {n : Nat} (f : Fin n → E4) (i : Fin n) :
    ((List.finRange n).map fun j => basisE4 i j * f j).sum = f i := by
  have aux : ∀ l : List (Fin n), l.Nodup →
      (l.map fun j => basisE4 i j * f j).sum = if i ∈ l then f i else 0 := by
    intro l; induction l with
    | nil => intro _; simp
    | cons x xs ih =>
      intro hnd
      obtain ⟨hnx, hndXs⟩ := List.nodup_cons.mp hnd
      simp only [List.map_cons, List.sum_cons, List.mem_cons, ih hndXs]
      unfold basisE4
      by_cases hEq : x = i
      · subst hEq
        simp only [↓reduceIte, true_or, hnx, Semiring.one_mul, Semiring.add_zero]
      · have hne : ¬ (i = x) := fun e => hEq e.symm
        simp only [hEq, hne, ↓reduceIte, false_or, Semiring.zero_mul]
        grind only
  simpa [List.mem_finRange] using aux (List.finRange n) (List.nodup_finRange n)

private theorem evalRootDotE4_basis {pcsRank : Nat} (C : Fin pcsRank → R60)
    (r : Fin pcsRank) (k : Fin 64) :
    evalRootDotE4 C (basisE4 r) (basisE4 k) = embedF4 (C r k) := by
  unfold evalRootDotE4
  have hinner (r' : Fin pcsRank) :
      ((List.finRange 64).map fun m => (basisE4 r r' * basisE4 k m) * embedF4 (C r' m)).sum =
      basisE4 r r' * embedF4 (C r' k) := by
    have heq : (fun m : Fin 64 => (basisE4 r r' * basisE4 k m) * embedF4 (C r' m)) =
        (fun m : Fin 64 => basisE4 r r' * (basisE4 k m * embedF4 (C r' m))) :=
      funext fun _ => Semiring.mul_assoc ..
    rw [heq]
    have hpull : ∀ l : List (Fin 64),
        (l.map fun m => basisE4 r r' * (basisE4 k m * embedF4 (C r' m))).sum =
        basisE4 r r' * (l.map fun m => basisE4 k m * embedF4 (C r' m)).sum := by
      intro l; induction l with
      | nil => simp [Semiring.mul_zero]
      | cons y ys ihy => simp only [List.map_cons, List.sum_cons, ihy]; grind only
    rw [hpull, basisE4_dot]
  have hmap : ((List.finRange pcsRank).map fun r' =>
      ((List.finRange 64).map fun m => (basisE4 r r' * basisE4 k m) * embedF4 (C r' m)).sum) =
    ((List.finRange pcsRank).map fun r' => basisE4 r r' * embedF4 (C r' k)) :=
    List.map_congr_left fun r' _ => hinner r'
  rw [hmap, basisE4_dot]

private theorem tuples_nonempty {K : Type} [OfNat K 0] {S : List K} (h0 : (0 : K) ∈ S) (n : Nat) :
    List.replicate n (0 : K) ∈ Spliff.tuples S n := by
  induction n with
  | zero => simp [Spliff.tuples]
  | succ n ih =>
    simp only [List.replicate_succ, Spliff.tuples]
    exact List.mem_flatMap.mpr ⟨0, h0, List.mem_map.mpr ⟨List.replicate n 0, ih, rfl⟩⟩

private theorem tuples_len_eq {K : Type} {S : List K} :
    ∀ {n : Nat} {xs : List K}, xs ∈ Spliff.tuples S n → xs.length = n
  | 0, xs, h => by simp [Spliff.tuples] at h; simp [h]
  | n + 1, xs, h => by
    obtain ⟨a, _, hm⟩ := List.mem_flatMap.mp h
    obtain ⟨ys, hys, rfl⟩ := List.mem_map.mp hm
    simp [tuples_len_eq hys]

private theorem cubic_zerocheck_forces_bits
    (S : List E4) (nd : S.Nodup) (nVars : Nat) (hS : 3 * nVars < S.length)
    (B : Nat → F) (rangeStrat : List E4 → CubicStrategy E4)
    (hpass : ∀ rRange ∈ Spliff.tuples S nVars, ∀ rBit ∈ Spliff.tuples S nVars,
      verifyCubicSumcheck 0 (rangeStrat rRange)
        (Spliff.mle (eqE4 rRange) rBit)
        (Spliff.mle (fun idx => embedF4 (B idx)) rBit)
        (Spliff.mle (fun idx => embedF4 (B idx)) rBit - 1) rBit = true) :
    ∀ idx, idx < 2 ^ nVars → B idx = 0 ∨ B idx = 1 := by
  have hSpos : 0 < S.length := by omega
  let fB (idx : Nat) : E4 := embedF4 (B idx)
  let fBm1 (idx : Nat) : E4 := embedF4 (B idx) - 1
  let defect (idx : Nat) : E4 := fB idx * fBm1 idx
  have hdefect0 : ∀ idx, idx < 2 ^ nVars → defect idx = 0 := by
    apply Classical.byContradiction
    intro hnot
    have hex : ∃ idx, idx < 2 ^ nVars ∧ defect idx ≠ 0 := by
      apply Classical.byContradiction
      intro hno; apply hnot; intro idx hidx
      exact Classical.byContradiction fun ne => hno ⟨idx, hidx, ne⟩
    have hzeroCnt := mle_zero_count_le S nd nVars defect hex
    have hstrictLt : nVars * S.length ^ (nVars - 1) < S.length ^ nVars := by
      cases nVars with
      | zero => simp [Nat.pow_zero]
      | succ k =>
        simp only [Nat.add_sub_cancel, Nat.pow_succ]
        rw [Nat.mul_comm (S.length ^ k) S.length]
        exact Nat.mul_lt_mul_of_pos_right (by omega) (Nat.pow_pos hSpos)
    have hexRange : ∃ rRange ∈ Spliff.tuples S nVars, Spliff.mle defect rRange ≠ 0 := by
      apply Classical.byContradiction
      intro hno
      have hall0 : (Spliff.tuples S nVars).filter (fun rs => decide (Spliff.mle defect rs = 0)) =
          Spliff.tuples S nVars :=
        List.filter_eq_self.mpr fun rs hrs =>
          decide_eq_true (Classical.byContradiction fun ne => hno ⟨rs, hrs, ne⟩)
      rw [hall0, Spliff.tuples_size S nVars] at hzeroCnt
      omega
    obtain ⟨rRange, hrMem, hrNz⟩ := hexRange
    have hinnerEq : inner3 nVars (eqE4 rRange) fB fBm1 = Spliff.mle defect rRange := by
      rw [mle_eq_total_eqBasis, tuples_len_eq hrMem]; rfl
    have hne0 : (0 : E4) ≠ inner3 nVars (eqE4 rRange) fB fBm1 := by
      rw [hinnerEq]; exact fun h => hrNz h.symm
    have hcnt := cubicSumcheck_sound_count_le S nd nVars 0 (rangeStrat rRange) (eqE4 rRange) fB fBm1 hne0
    have hallAcc : acceptedCubic S nVars 0 (rangeStrat rRange) (eqE4 rRange) fB fBm1 =
        S.length ^ nVars := by
      unfold acceptedCubic
      have hf : (Spliff.tuples S nVars).filter
          (passesCubic 0 (rangeStrat rRange) (eqE4 rRange) fB fBm1) = Spliff.tuples S nVars := by
        apply List.filter_eq_self.mpr
        intro rBit hrB
        unfold passesCubic
        have hm1 : Spliff.mle fBm1 rBit = Spliff.mle fB rBit - 1 := mle_sub_const fB 1 rBit
        rw [hm1]
        exact hpass rRange hrMem rBit hrB
      rw [hf, Spliff.tuples_size]
    have h3Lt : 3 * nVars * S.length ^ (nVars - 1) < S.length ^ nVars := by
      cases nVars with
      | zero => simp [Nat.pow_zero]
      | succ k =>
        simp only [Nat.add_sub_cancel, Nat.pow_succ]
        rw [Nat.mul_comm (S.length ^ k) S.length]
        exact Nat.mul_lt_mul_of_pos_right (by omega) (Nat.pow_pos hSpos)
    omega
  intro idx hidx
  exact (embedF4_bit_iff (B idx)).mp (hdefect0 idx hidx)

private theorem quad_sumcheck_forces_inner
    (S : List E4) (nd : S.Nodup) (nVars : Nat) (hS : 2 * nVars < S.length)
    (claim : E4) (P : Spliff.Strategy E4) (f g : Nat → E4)
    (hpass : ∀ rs ∈ Spliff.tuples S nVars,
      Spliff.verifyQuadSumcheck claim P (Spliff.mle f rs) (Spliff.mle g rs) rs = true) :
    claim = Spliff.inner nVars f g := by
  have hSpos : 0 < S.length := by omega
  apply Classical.byContradiction
  intro hne
  have hcnt := Spliff.quadSumcheck_sound_count_le S nd hSpos nVars claim P f g hne
  have hall : Spliff.accepted S nVars claim P f g = S.length ^ nVars := by
    unfold Spliff.accepted
    have hf : (Spliff.tuples S nVars).filter (Spliff.passes claim P f g) = Spliff.tuples S nVars :=
      List.filter_eq_self.mpr fun rs hrs => hpass rs hrs
    rw [hf, Spliff.tuples_size]
  have h2Lt : 2 * nVars * S.length ^ (nVars - 1) < S.length ^ nVars := by
    cases nVars with
    | zero => simp [Nat.pow_zero]
    | succ k =>
      simp only [Nat.add_sub_cancel, Nat.pow_succ]
      rw [Nat.mul_comm (S.length ^ k) S.length]
      exact Nat.mul_lt_mul_of_pos_right (by omega) (Nat.pow_pos hSpos)
  omega

/-- Pure-verifier acceptance predicate for **Leaf (`L = 0`)**: every `(tr1, tr2)` pair passes
`verifyTerminalUseHint = true` with zero assumed witness! -/
def LeafTreeVerified (vk : PcsVk) {sLeaf : Nat}
    (uLeaf : Power2RoundRoot vk.pcsRank) (rLeafPt : List E4) (valLeaf : E4)
    (S : List E4) (nVars : Nat) (T1_anchor : Fin vk.termRank → R60)
    (rangeStrat : List E4 → CubicStrategy E4)
    (linStrat : (Fin vk.pcsRank → E4) → (Fin 64 → E4) → E4 → Spliff.Strategy E4)
    (tr1 tr2 : List E4 → (Fin vk.pcsRank → E4) → (Fin 64 → E4) → E4 → List E4 →
      PcsTerminalTranscript vk sLeaf) : Prop :=
  S.Nodup ∧ 3 * nVars < S.length ∧ (0 : E4) ∈ S ∧ (1 : E4) ∈ S ∧
  sLeaf ≤ vk.maxBlock ∧ sLeaf ≤ PCS_HARD_BLOCK ∧
  sLeaf * 64 * 15 ≤ 2 ^ nVars ∧ 2 ^ nVars ≤ vk.termWidth * 64 ∧
  vk.riceK ≤ 26 ∧ vk.termWidth + vk.termRank ≤ 410 ∧
  sLeaf * 64 ≤ 2 ^ rLeafPt.length ∧
  ∀ (rRange : List E4), rRange ∈ Spliff.tuples S nVars →
  ∀ (eta : Fin vk.pcsRank → E4), (∀ r, eta r ∈ S) →
  ∀ (u : Fin 64 → E4), (∀ k, u k ∈ S) →
  ∀ (γ : E4), γ ∈ S →
  ∀ (rBit : List E4), rBit ∈ Spliff.tuples S nVars →
    let p1 := tr1 rRange eta u γ rBit
    let p2 := tr2 rRange eta u γ rBit
    p1.nVarsLeaf = nVars ∧ p1.rRangeLeaf = rRange ∧
    p1.rBitPt = rBit ∧ p2.rBitPt = rBit ∧
    p1.etaLeaf = eta ∧ p1.uLeafVec = u ∧ p1.gammaLeaf = γ ∧
    p1.rangeStrat = rangeStrat rRange ∧ p1.linStrat = linStrat eta u γ ∧
    p1.T1_term = T1_anchor ∧ p2.T1_term = T1_anchor ∧
    p1.bitTieRing = p2.bitTieRing ∧ p1.wBitTie = p2.wBitTie ∧
    verifyTerminalUseHint vk sLeaf uLeaf rLeafPt valLeaf p1 = true ∧
    verifyTerminalUseHint vk sLeaf uLeaf rLeafPt valLeaf p2 = true ∧
    (∃ i : Fin 64, p1.c i % 4 ≠ p2.c i % 4) ∧
    (∀ r k,
      useHintHigh (vk.riceK + 2)
        (dotR60 (vk.A_term r) (fun col => intToRq P60 64 (p1.z1Int col)) k -
          mulRq P60 64 (intToRq P60 64 p1.c) (fun j => (262144 : F) * p1.T1_term r j) k)
        (p1.hintDelta r k) =
      useHintHigh (vk.riceK + 2)
        (dotR60 (vk.A_term r) (fun col => intToRq P60 64 (p2.z1Int col)) k -
          mulRq P60 64 (intToRq P60 64 p2.c) (fun j => (262144 : F) * p2.T1_term r j) k)
        (p2.hintDelta r k))

/-- **Tree Binding Uniqueness or Short `A_inner` Collision (`opensWithShape_unique_or_collision`)**:
For any deterministic `PcsTreeShape` (of arbitrary witness size `s`, up to millions of rings!),
any two bounded-digit witnesses `W₁, W₂` opening the same `Power2Round` commitment `u` are
either identical (`W₁ = W₂`) or yield an explicit non-zero short `InnerMsisCollision vk`! -/
theorem opensWithShape_unique_or_collision (vk : PcsVk) :
    ∀ {s : Nat} (shape : PcsTreeShape vk s) (u : Power2RoundRoot vk.pcsRank)
      (W₁ W₂ : RingDigits s),
      OpensWithShape vk shape u W₁ → OpensWithShape vk shape u W₂ →
      W₁ = W₂ ∨ Nonempty (InnerMsisCollision vk)
  | _, .single s hs hHard, u, W₁, W₂, ⟨hb₁, hop₁⟩, ⟨hb₂, hop₂⟩ => by
    by_cases hdiff : ∃ i k, W₁ i k ≠ W₂ i k
    · exact .inr (collisionOfDistinctInnerOpenings vk hs hHard (by decide) u.toR60 W₁ W₂ hb₁ hb₂ hop₁ hop₂ hdiff)
    · left; funext i k
      exact Classical.byContradiction fun ne => hdiff ⟨i, k, ne⟩
  | _, .blockTree m rBlk tLen hrMax hrHard planeIdx parent, u, W₁, W₂,
    ⟨hb₁, T₁, hOpT₁, hBlk₁⟩, ⟨hb₂, T₂, hOpT₂, hBlk₂⟩ => by
    rcases opensWithShape_unique_or_collision vk parent u T₁ T₂ hOpT₁ hOpT₂ with hTeq | hCol
    · subst hTeq
      by_cases hdiff : ∃ idx k, W₁ idx k ≠ W₂ idx k
      · right
        obtain ⟨idx, k, hne⟩ := hdiff
        have hrPos : 0 < rBlk := by
          apply Classical.byContradiction; intro h0
          have hrz : rBlk = 0 := by omega
          have hidx : idx.val < m * rBlk := idx.isLt
          have h0mul : m * rBlk = 0 := by rw [hrz, Nat.mul_zero]
          omega
        let j : Fin m := ⟨idx.val / rBlk,
          Nat.div_lt_of_lt_mul (Nat.lt_of_lt_of_eq idx.isLt (Nat.mul_comm _ _))⟩
        let ρ : Fin rBlk := ⟨idx.val % rBlk, Nat.mod_lt _ hrPos⟩
        let slice (W : RingDigits (m * rBlk)) : RingDigits rBlk := fun ρ' k' =>
          W ⟨j.val * rBlk + ρ'.val, by
            have hj := j.isLt; have hρ := ρ'.isLt
            have : (j.val + 1) * rBlk ≤ m * rBlk := Nat.mul_le_mul_right rBlk hj
            rw [Nat.succ_mul] at this; omega⟩ k'
        have hidxEq : (⟨j.val * rBlk + ρ.val, by
            have hj := j.isLt; have hρ := ρ.isLt
            have : (j.val + 1) * rBlk ≤ m * rBlk := Nat.mul_le_mul_right rBlk hj
            rw [Nat.succ_mul] at this; omega⟩ : Fin (m * rBlk)) = idx := by
          apply Fin.ext; dsimp only [j, ρ]; rw [Nat.mul_comm, Nat.div_add_mod]
        have hneSlice : slice W₁ ρ k ≠ slice W₂ ρ k := by
          dsimp only [slice]; rwa [hidxEq]
        exact collisionOfDistinctInnerOpenings vk hrMax hrHard (by decide)
          (fun r => recompose4PlanesR60
            (T₁ (planeIdx j r ⟨0, by decide⟩))
            (T₁ (planeIdx j r ⟨1, by decide⟩))
            (T₁ (planeIdx j r ⟨2, by decide⟩))
            (T₁ (planeIdx j r ⟨3, by decide⟩)))
          (slice W₁) (slice W₂)
          (fun ρ' k' => hb₁ _ k') (fun ρ' k' => hb₂ _ k')
          (fun r => hBlk₁ j r) (fun r => hBlk₂ j r)
          ⟨ρ, k, hneSlice⟩
      · left; funext idx k
        exact Classical.byContradiction fun ne => hdiff ⟨idx, k, ne⟩
    · exact .inr hCol

/-- **Leaf Base Case of Bottom-Up Extraction (`pcs_leaf_use_hint_aok_extraction`)**:
From `LeafTreeVerified` alone (every terminal transcript passes `verifyTerminalUseHint = true`
with **zero** assumed `W_leaf`), constructively extracts EITHER an `ExtractedPcsOpening` with
exact bounded signed digits `|W_leaf| ≤ 2^{14}`, OR a non-zero short `PcsShortMsisCollision`! -/
theorem pcs_leaf_use_hint_aok_extraction (vk : PcsVk) {sLeaf : Nat}
    (hsMax : sLeaf ≤ vk.maxBlock) (hsHard : sLeaf ≤ PCS_HARD_BLOCK)
    (uLeaf : Power2RoundRoot vk.pcsRank) (rLeafPt : List E4) (valLeaf : E4)
    (S : List E4) (nVars : Nat) (T1_anchor : Fin vk.termRank → R60)
    (rangeStrat : List E4 → CubicStrategy E4)
    (linStrat : (Fin vk.pcsRank → E4) → (Fin 64 → E4) → E4 → Spliff.Strategy E4)
    (tr1 tr2 : List E4 → (Fin vk.pcsRank → E4) → (Fin 64 → E4) → E4 → List E4 →
      PcsTerminalTranscript vk sLeaf)
    (hv : LeafTreeVerified vk uLeaf rLeafPt valLeaf S nVars T1_anchor rangeStrat linStrat tr1 tr2) :
    Nonempty (ExtractedPcsOpening vk (.single sLeaf hsMax hsHard) uLeaf rLeafPt valLeaf) ∨
    Nonempty (PcsShortMsisCollision vk) := by
  obtain ⟨hnd, hSlen, h0S, h1S, _, _, hfit15, hfitW, hrice, hdim, hsCube, hall⟩ := hv
  let r0 : List E4 := List.replicate nVars 0
  have hr0Mem : r0 ∈ Spliff.tuples S nVars := tuples_nonempty h0S nVars
  let eta0 : Fin vk.pcsRank → E4 := fun _ => 0
  let u0 : Fin 64 → E4 := fun _ => 0
  have heta0 : ∀ r, eta0 r ∈ S := fun _ => h0S
  have hu0 : ∀ k, u0 k ∈ S := fun _ => h0S
  let anchor1 := tr1 r0 eta0 u0 0 r0
  let anchor2 := tr2 r0 eta0 u0 0 r0
  let xExt := extractLeafTerminalRq anchor1 anchor2
  by_cases hMismatch :
      ∃ rRange ∈ Spliff.tuples S nVars,
      ∃ (eta : Fin vk.pcsRank → E4), (∀ r, eta r ∈ S) ∧
      ∃ (u : Fin 64 → E4), (∀ k, u k ∈ S) ∧
      ∃ γ ∈ S,
      ∃ rBit ∈ Spliff.tuples S nVars,
      ∃ col k, extractLeafTerminalRq (tr1 rRange eta u γ rBit) (tr2 rRange eta u γ rBit) col k ≠
        xExt col k
  · right
    obtain ⟨rR, hrR, eta, heta, u, hu, γ, hγ, rB, hrB, col, k, hne⟩ := hMismatch
    obtain ⟨_, _, _, _, _, _, _, _, _, hTp1, hTp2, _, _, hvA1, hvA2, hmodA, hhighA⟩ :=
      hall r0 hr0Mem eta0 heta0 u0 hu0 0 h0S r0 hr0Mem
    obtain ⟨_, _, _, _, _, _, _, _, _, hTq1, hTq2, _, _, hvQ1, hvQ2, hmodQ, hhighQ⟩ :=
      hall rR hrR eta heta u hu γ hγ rB hrB
    obtain ⟨tcol⟩ := collisionOfDistinctTerminalOpenings vk uLeaf rLeafPt rLeafPt valLeaf valLeaf
      anchor1 anchor2 (tr1 rR eta u γ rB) (tr2 rR eta u γ rB) hrice hdim
      hvA1 hvA2 hvQ1 hvQ2
      (hTp1.trans hTp2.symm) (hTq1.trans hTq2.symm) (hTp1.trans hTq1.symm)
      hmodA hmodQ hhighA hhighQ ⟨col, k, Ne.symm hne⟩
    exact ⟨.terminal tcol⟩
  · left
    -- Every query agrees on `xExt`! Construct `B_leaf` and `W_leaf := digitsOfBitTable sLeaf B_leaf`
    let B_leaf (idx : Nat) : F :=
      if h : idx / 64 < vk.termWidth then xExt ⟨idx / 64, h⟩ ⟨idx % 64, Nat.mod_lt _ (by decide)⟩ else 0
    let W_leaf : RingDigits sLeaf := digitsOfBitTable sLeaf B_leaf
    -- Step 1: Prove `Spliff.mle (embedF4 ∘ B_leaf) rBit = (tr1 rRange eta u γ rBit).bitVal` via the 4 `F`-limb ties!
    have hBitValEq : ∀ rRange ∈ Spliff.tuples S nVars,
        ∀ (eta : Fin vk.pcsRank → E4), (∀ r, eta r ∈ S) →
        ∀ (u : Fin 64 → E4), (∀ k, u k ∈ S) →
        ∀ γ ∈ S, ∀ rBit ∈ Spliff.tuples S nVars,
          Spliff.mle (fun idx => embedF4 (B_leaf idx)) rBit = (tr1 rRange eta u γ rBit).bitVal := by
      intro rRange hrR eta heta u hu γ hγ rBit hrB
      let p1 := tr1 rRange eta u γ rBit
      let p2 := tr2 rRange eta u γ rBit
      obtain ⟨_, _, hp1rB, hp2rB, _, _, _, _, _, _, _, htieSame, hwSame, hv1, hv2, hmod, _⟩ :=
        hall rRange hrR eta heta u hu γ hγ rBit hrB
      have hxSame : extractLeafTerminalRq p1 p2 = xExt := by
        funext col k
        exact Classical.byContradiction fun ne =>
          hMismatch ⟨rRange, hrR, eta, heta, u, hu, γ, hγ, rBit, hrB, col, k, ne⟩
      obtain ⟨hc1, _, _, _, _, hLimb1, _⟩ := unpack_verifyTerminalUseHint vk uLeaf rLeafPt valLeaf p1 hv1
      obtain ⟨hc2, _, _, _, _, hLimb2, _⟩ := unpack_verifyTerminalUseHint vk uLeaf rLeafPt valLeaf p2 hv2
      obtain ⟨_, _, huf⟩ := mod4_lift_unit_diff p1.c p2.c hc1 hc2 hmod
      apply e4_ext_limbs
      intro limb
      have hlimb1 := hLimb1 limb
      have hlimb2 := hLimb2 limb
      rw [hp1rB] at hlimb1
      rw [hp2rB, ← htieSame, ← hwSame] at hlimb2
      let rowAdj := fun col => adjointRq (bitMleLimbTieCoeff vk.termWidth rBit limb col)
      have hsub : dotR60 rowAdj (fun col k => intToRq P60 64 (p1.z1Int col) k - intToRq P60 64 (p2.z1Int col) k) =
          mulRq P60 64 (intToRq P60 64 fun i => p1.c i - p2.c i) (p1.bitTieRing limb) := by
        rw [uprot% dotR60_sub]
        funext k
        rw [hlimb1.2 k, hlimb2.2 k, uprot% mulDiff p1.c p2.c (p1.bitTieRing limb) k]
        grind only
      have htieExt : dotR60 rowAdj xExt = p1.bitTieRing limb := by
        rw [← hxSame]
        unfold extractLeafTerminalRq; dsimp only
        rw [uprot% dotR60_scale, hsub, ← uprot% mulRq_assoc, huf, uprot% mulRq_one_left]
      have hconst0 := congrFun htieExt 0
      rw [uprot% dotR60_adjoint_const_term, hlimb1.1] at hconst0
      have hdot := dotR60_bitMleLimbTie_const xExt rBit (tuples_len_eq hrB) hfitW limb
      exact hdot.symm.trans hconst0
    -- Step 2: Cubic zerocheck proves `B_leaf idx ∈ {0, 1}` for all `idx < 2^nVars`, so `|W_leaf| ≤ 2^14`!
    have hBits : ∀ idx, idx < 2 ^ nVars → B_leaf idx = 0 ∨ B_leaf idx = 1 := by
      apply cubic_zerocheck_forces_bits S hnd nVars hSlen B_leaf rangeStrat
      intro rRange hrR rBit hrB
      obtain ⟨_, hrR_eq, hrB_eq, _, _, _, _, hrS_eq, _, _, _, _, _, hv1, _, _, _⟩ :=
        hall rRange hrR eta0 heta0 u0 hu0 0 h0S rBit hrB
      obtain ⟨_, _, _, _, hcub, _, _⟩ := unpack_verifyTerminalUseHint vk uLeaf rLeafPt valLeaf _ hv1
      rw [hrR_eq, hrB_eq, hrS_eq,
          ← hBitValEq rRange hrR eta0 heta0 u0 hu0 0 h0S rBit hrB] at hcub
      exact hcub
    have hWbounded : ∀ i k, (W_leaf i k).natAbs ≤ DIGIT_BOUND :=
      digitsOfBitTable_bounded B_leaf hfit15 hBits
    -- Step 3: Quadratic linear sumcheck proves `A_inner W_leaf = uLeaf.toR60` AND `evalDigitsMleE4 W_leaf rLeafPt = valLeaf`!
    have hLinId : ∀ (eta : Fin vk.pcsRank → E4), (∀ r, eta r ∈ S) →
        ∀ (u : Fin 64 → E4), (∀ k, u k ∈ S) → ∀ γ ∈ S,
          evalRootDotE4 (commitInnerR60 vk hsMax (digitsToR60 W_leaf)) eta u +
            γ * ((List.finRange sLeaf).map fun i =>
              ((List.finRange 64).map fun k =>
                eqE4 rLeafPt (i.val * 64 + k.val) * embedF4 (digitsToR60 W_leaf i k)).sum).sum =
          evalRootDotE4 uLeaf.toR60 eta u + γ * valLeaf := by
      intro eta heta u hu γ hγ
      let cmW := commitInnerWeightsE4 vk hsMax eta u
      let evW : Fin sLeaf → Fin 64 → E4 := fun i k => eqE4 rLeafPt (i.val * 64 + k.val)
      let totW : Fin sLeaf → Fin 64 → E4 := fun i k => cmW i k + γ * evW i k
      let cOff := (compileDigitLinearForm totW).1
      let bitW := (compileDigitLinearForm totW).2
      let rhsCm := evalRootDotE4 uLeaf.toR60 eta u
      let targetLin := (rhsCm + γ * valLeaf) - cOff
      have hquad : targetLin = Spliff.inner nVars bitW (fun idx => embedF4 (B_leaf idx)) := by
        apply quad_sumcheck_forces_inner S hnd nVars (by omega) targetLin (linStrat eta u γ)
          bitW (fun idx => embedF4 (B_leaf idx))
        intro rBit hrB
        obtain ⟨_, _, hrB_eq, _, heta_eq, hu_eq, hγ_eq, _, hlS_eq, _, _, _, _, hv1, _, _, _⟩ :=
          hall r0 hr0Mem eta heta u hu γ hγ rBit hrB
        obtain ⟨_, _, _, _, _, _, hlinIf⟩ := unpack_verifyTerminalUseHint vk uLeaf rLeafPt valLeaf _ hv1
        rw [dif_pos hsMax] at hlinIf
        rw [hrB_eq, heta_eq, hu_eq, hγ_eq, hlS_eq,
            ← hBitValEq r0 hr0Mem eta heta u hu γ hγ rBit hrB] at hlinIf
        exact hlinIf
      have hcomp := compileDigitLinearForm_eval totW B_leaf hfit15 hBits
      change Spliff.inner nVars bitW (fun idx => embedF4 (B_leaf idx)) =
        ((List.finRange sLeaf).map fun i =>
          ((List.finRange 64).map fun k =>
            totW i k * embedF4 (digitsToR60 W_leaf i k)).sum).sum - cOff at hcomp
      rw [← hquad] at hcomp
      have hsplitTot :
          ((List.finRange sLeaf).map fun i =>
            ((List.finRange 64).map fun k => totW i k * embedF4 (digitsToR60 W_leaf i k)).sum).sum =
          ((List.finRange sLeaf).map fun i =>
            ((List.finRange 64).map fun k => cmW i k * embedF4 (digitsToR60 W_leaf i k)).sum).sum +
          γ * ((List.finRange sLeaf).map fun i =>
            ((List.finRange 64).map fun k => evW i k * embedF4 (digitsToR60 W_leaf i k)).sum).sum := by
        have haddL : ∀ {α : Type} (l : List α) (f g : α → E4),
            (l.map fun x => f x + γ * g x).sum = (l.map f).sum + γ * (l.map g).sum := by
          intro α l f g; induction l with
          | nil => simp [Semiring.mul_zero, Semiring.add_zero]
          | cons y ys ihy => simp only [List.map_cons, List.sum_cons, ihy]; grind only
        have hring (i : Fin sLeaf) :
            ((List.finRange 64).map fun k => totW i k * embedF4 (digitsToR60 W_leaf i k)).sum =
            ((List.finRange 64).map fun k => cmW i k * embedF4 (digitsToR60 W_leaf i k)).sum +
            γ * ((List.finRange 64).map fun k => evW i k * embedF4 (digitsToR60 W_leaf i k)).sum := by
          have heq : (fun k : Fin 64 => totW i k * embedF4 (digitsToR60 W_leaf i k)) =
              (fun k : Fin 64 => cmW i k * embedF4 (digitsToR60 W_leaf i k) +
                γ * (evW i k * embedF4 (digitsToR60 W_leaf i k))) :=
            funext fun k => by dsimp only [totW]; grind only
          rw [heq, haddL]
        have hmap : ((List.finRange sLeaf).map fun i =>
            ((List.finRange 64).map fun k => totW i k * embedF4 (digitsToR60 W_leaf i k)).sum) =
          ((List.finRange sLeaf).map fun i =>
            ((List.finRange 64).map fun k => cmW i k * embedF4 (digitsToR60 W_leaf i k)).sum +
            γ * ((List.finRange 64).map fun k => evW i k * embedF4 (digitsToR60 W_leaf i k)).sum) :=
          List.map_congr_left fun i _ => hring i
        rw [hmap, haddL]
      rw [hsplitTot, commitInnerWeightsE4_spec vk hsMax (digitsToR60 W_leaf) eta u] at hcomp
      dsimp only [targetLin, rhsCm, evW] at hcomp
      grind only
    -- Unmix `γ = 0` (`A_inner W_leaf = uLeaf.toR60`) and `γ = 1` (`evalDigitsMleE4 W_leaf = valLeaf`)!
    have hOpens : ∀ r : Fin vk.pcsRank, commitInnerR60 vk hsMax (digitsToR60 W_leaf) r = uLeaf.toR60 r := by
      intro r; funext k
      have hbasR : ∀ r', basisE4 r r' ∈ S := fun r' => by
        by_cases hEq : r' = r <;> simp [basisE4, hEq, h1S, h0S]
      have hbasK : ∀ k', basisE4 k k' ∈ S := fun k' => by
        by_cases hEq : k' = k <;> simp [basisE4, hEq, h1S, h0S]
      have h0 := hLinId (basisE4 r) hbasR (basisE4 k) hbasK 0 h0S
      simp only [Semiring.zero_mul, Semiring.add_zero, evalRootDotE4_basis] at h0
      exact embedF4_inj.mp h0
    have hEval : evalDigitsMleE4 (digitsToR60 W_leaf) rLeafPt = valLeaf := by
      have h0 := hLinId eta0 heta0 u0 hu0 0 h0S
      have h1 := hLinId eta0 heta0 u0 hu0 1 h1S
      simp only [Semiring.zero_mul, Semiring.one_mul, Semiring.add_zero] at h0 h1
      have hsumEq : ((List.finRange sLeaf).map fun i =>
          ((List.finRange 64).map fun k =>
            eqE4 rLeafPt (i.val * 64 + k.val) * embedF4 (digitsToR60 W_leaf i k)).sum).sum = valLeaf := by
        grind only
      unfold evalDigitsMleE4
      rw [mle_eq_total_eqBasis]
      have hcube : Spliff.total (2 ^ rLeafPt.length)
          (fun idx => eqE4 rLeafPt idx * ringTableToCubeE4 (digitsToR60 W_leaf) idx) =
        Spliff.inner rLeafPt.length
          (cubeWeightsOfRing (sNext := sLeaf) (fun i k => eqE4 rLeafPt (i.val * 64 + k.val)))
          (ringTableToCubeE4 (digitsToR60 W_leaf)) := by
        unfold Spliff.inner
        have aux : ∀ N, Spliff.total N (fun idx => eqE4 rLeafPt idx * ringTableToCubeE4 (digitsToR60 W_leaf) idx) =
            Spliff.total N (fun idx =>
              cubeWeightsOfRing (sNext := sLeaf) (fun i k => eqE4 rLeafPt (i.val * 64 + k.val)) idx *
                ringTableToCubeE4 (digitsToR60 W_leaf) idx) := by
          intro N; induction N with
          | zero => rfl
          | succ N ih =>
            rw [Spliff.total, Spliff.total, ih]
            unfold cubeWeightsOfRing ringTableToCubeE4
            by_cases hlt : N / 64 < sLeaf
            · simp only [hlt, ↓reduceDIte]
              have hidx : (N / 64) * 64 + N % 64 = N := by omega
              rw [hidx]
            · simp only [hlt, ↓reduceDIte, Semiring.mul_zero]
        exact aux (2 ^ rLeafPt.length)
      rw [hcube, inner_cubeWeightsOfRing _ _ hsCube]
      exact hsumEq
    exact ⟨⟨W_leaf, hWbounded, ⟨hWbounded, hOpens⟩, hEval⟩⟩

/-- Inductive depth-`L` pure-verifier rewound PCS tree indexed by `PcsTreeShape`:
`leaf` wraps `LeafTreeVerified`; `hop` wraps one delegation layer of `verifyPcsLayer = true`
(anchor `cBase` + `m` unit-step coordinate forks `cBase + e_j`, causal pre-batching signed-digit
range & bit-recomposition sumchecks on `W_cur`, and `T_digits` tree opening of `uCur` inside
`W_next`) above recursive depth-`L` child trees — **ZERO** assumed `Short W_h` witnesses! -/
inductive VerifiedDelegatedPcsTree (vk : PcsVk) :
    Nat → {s : Nat} → PcsTreeShape vk s → Power2RoundRoot vk.pcsRank → List E4 → E4 → Type
  | leaf {sLeaf : Nat} (hsMax : sLeaf ≤ vk.maxBlock) (hsHard : sLeaf ≤ PCS_HARD_BLOCK)
      (uLeaf : Power2RoundRoot vk.pcsRank) (rLeafPt : List E4) (valLeaf : E4)
      (S : List E4) (nVars : Nat) (T1_anchor : Fin vk.termRank → R60)
      (rangeStrat : List E4 → CubicStrategy E4)
      (linStrat : (Fin vk.pcsRank → E4) → (Fin 64 → E4) → E4 → Spliff.Strategy E4)
      (tr1 tr2 : List E4 → (Fin vk.pcsRank → E4) → (Fin 64 → E4) → E4 → List E4 →
        PcsTerminalTranscript vk sLeaf)
      (hLeaf : LeafTreeVerified vk uLeaf rLeafPt valLeaf S nVars T1_anchor rangeStrat linStrat tr1 tr2) :
      VerifiedDelegatedPcsTree vk 0 (.single sLeaf hsMax hsHard) uLeaf rLeafPt valLeaf
  | hop {L m rBlk sData tLen wDigits sNext nVarsCur nVarsNext : Nat}
      (hrMax : rBlk ≤ vk.maxBlock) (hrHard : rBlk ≤ PCS_HARD_BLOCK)
      (planeIdx : Fin m → Fin vk.pcsRank → Fin 4 → Fin tLen)
      (tShape : PcsTreeShape vk tLen)
      (nextShape : PcsTreeShape vk sNext)
      (uCur : Power2RoundRoot vk.pcsRank) (rCurPt : List E4) (valCur : E4)
      (S : List E4)
      (hnd : S.Nodup) (hS : 3 * Nat.max nVarsCur nVarsNext < S.length)
      (h0S : (0 : E4) ∈ S) (h1S : (1 : E4) ∈ S)
      (hwDig : checkWDigits wDigits = true)
      (hm : 1 ≤ m ∧ m ≤ 1024)
      (hLayout : 16 * sData = m * rBlk ∧ (m * rBlk) * 64 ≤ 2 ^ nVarsCur)
      (hNextFit : wDigits * rBlk + tLen ≤ sNext ∧ sNext ≤ vk.maxBlock ∧ sNext * 64 ≤ 2 ^ nVarsNext)
      (hrCurShape : 6 ≤ rCurPt.length ∧
        let logR := (rCurPt.length - 6) / 2
        2 ^ logR = rBlk ∧ m ≤ 2 ^ ((rCurPt.length - 6) - logR))
      (T_anchor : Fin m → Fin vk.pcsRank → R60)
      (Z_anchor : Fin m → E4Poly)
      (cBase : Fin m → PM.Poly)
      (uNextBase : Power2RoundRoot vk.pcsRank)
      (uNextStep : Fin m → Power2RoundRoot vk.pcsRank)
      -- Causal linear sumcheck strategies & executable `verifyPcsLayer = true` transcripts at `rCurPt`
      (linBase : (Fin vk.pcsRank → E4) → (Fin 64 → E4) → E4 → Spliff.Strategy E4)
      (layBase : (Fin vk.pcsRank → E4) → (Fin 64 → E4) → E4 → List E4 → PcsLayerTranscript vk.pcsRank)
      (childBase : (eta : Fin vk.pcsRank → E4) → (u : Fin 64 → E4) → (γ : E4) → (rNext : List E4) →
        VerifiedDelegatedPcsTree vk L nextShape uNextBase rNext (layBase eta u γ rNext).valNext)
      (linStep : Fin m → (Fin vk.pcsRank → E4) → (Fin 64 → E4) → E4 → Spliff.Strategy E4)
      (layStep : Fin m → (Fin vk.pcsRank → E4) → (Fin 64 → E4) → E4 → List E4 → PcsLayerTranscript vk.pcsRank)
      (childStep : (j : Fin m) → (eta : Fin vk.pcsRank → E4) → (u : Fin 64 → E4) → (γ : E4) → (rNext : List E4) →
        VerifiedDelegatedPcsTree vk L nextShape (uNextStep j) rNext (layStep j eta u γ rNext).valNext)
      (hVerBase : ∀ (eta : Fin vk.pcsRank → E4), (∀ r, eta r ∈ S) →
        ∀ (u : Fin 64 → E4), (∀ k, u k ∈ S) → ∀ γ ∈ S, ∀ rNext ∈ Spliff.tuples S nVarsNext,
          let lb := layBase eta u γ rNext
          lb.m = m ∧ lb.rBlk = rBlk ∧ lb.sData = sData ∧ lb.wDigits = wDigits ∧
          lb.sNext = sNext ∧ lb.nVarsNext = nVarsNext ∧
          HEq lb.T_blk T_anchor ∧ HEq lb.Z_part Z_anchor ∧ HEq lb.cFold cBase ∧
          lb.uNext = uNextBase ∧ lb.etaCm = eta ∧ lb.uFold = u ∧ lb.gamma = γ ∧
          lb.linStrat = linBase eta u γ ∧ lb.rNext = rNext ∧
          verifyPcsLayer vk (m * rBlk) uCur rCurPt valCur lb = true)
      (hVerStep : ∀ (j : Fin m) (eta : Fin vk.pcsRank → E4), (∀ r, eta r ∈ S) →
        ∀ (u : Fin 64 → E4), (∀ k, u k ∈ S) → ∀ γ ∈ S, ∀ rNext ∈ Spliff.tuples S nVarsNext,
          let ls := layStep j eta u γ rNext
          ls.m = m ∧ ls.rBlk = rBlk ∧ ls.sData = sData ∧ ls.wDigits = wDigits ∧
          ls.sNext = sNext ∧ ls.nVarsNext = nVarsNext ∧
          HEq ls.T_blk T_anchor ∧ HEq ls.Z_part Z_anchor ∧ HEq ls.cFold (unitStepChallenge cBase j) ∧
          ls.uNext = uNextStep j ∧ ls.etaCm = eta ∧ ls.uFold = u ∧ ls.gamma = γ ∧
          ls.linStrat = linStep j eta u γ ∧ ls.rNext = rNext ∧
          verifyPcsLayer vk (m * rBlk) uCur rCurPt valCur ls = true)
      -- Causal pre-batching signed-digit range & bit-recomposition sumcheck strategies on `W_cur`,
      -- plus `T_digits` tree opening of `uCur` inside `W_next`
      (rangeCur : List E4 → CubicStrategy E4)
      (recompCur : List E4 → Spliff.Strategy E4)
      (hPreRangeAndTree :
        ∀ (W_base : RingDigits sNext) (xBlk : Fin m → RingDigits rBlk),
          (∀ i k, (W_base i k).natAbs ≤ DIGIT_BOUND) →
          (∀ j ρ k, (xBlk j ρ k).natAbs ≤ B_UNIT_STEP_2DIGIT) →
          (∀ j r, commitInnerR60 vk hrMax (digitsToR60 (xBlk j)) r = T_anchor j r) →
          let T_digits : RingDigits tLen := fun idx k =>
            W_base ⟨wDigits * rBlk + idx.val, by have := idx.isLt; omega⟩ k
          let W_cur : RingDigits (m * rBlk) := fun idx k =>
            xBlk ⟨idx.val / rBlk,
                Nat.div_lt_of_lt_mul (Nat.lt_of_lt_of_eq idx.isLt (Nat.mul_comm _ _))⟩
              ⟨idx.val % rBlk, Nat.mod_lt _ (by
                apply Classical.byContradiction; intro h0
                have hrz : rBlk = 0 := by omega
                have hidx : idx.val < m * rBlk := idx.isLt
                have h0mul : m * rBlk = 0 := by rw [hrz, Nat.mul_zero]
                omega)⟩ k
          (OpensWithShape vk tShape uCur T_digits ∧
           (∀ j r, T_anchor j r = recompose4PlanesR60
             (T_digits (planeIdx j r ⟨0, by decide⟩))
             (T_digits (planeIdx j r ⟨1, by decide⟩))
             (T_digits (planeIdx j r ⟨2, by decide⟩))
             (T_digits (planeIdx j r ⟨3, by decide⟩))) ∧
           -- Pre-batching cubic zerocheck on bit-planes `sData .. 16 * sData - 1` of `W_cur`
           (∀ rRange ∈ Spliff.tuples S nVarsCur, ∀ rBit ∈ Spliff.tuples S nVarsCur,
             verifyCubicSumcheck 0 (rangeCur rRange)
               (Spliff.mle (fun idx =>
                 if sData * 64 ≤ idx ∧ idx < (m * rBlk) * 64 then eqE4 rRange idx else 0) rBit)
               (evalDigitsMleE4 (digitsToR60 W_cur) rBit)
               (evalDigitsMleE4 (digitsToR60 W_cur) rBit - 1) rBit = true) ∧
           -- Pre-batching linear bit-recomposition sumcheck (`digit = -16384 + ∑_{b<15} 2^b bit_b`) on `W_cur`
           (∀ rRec ∈ Spliff.tuples S nVarsCur, ∀ rBit ∈ Spliff.tuples S nVarsCur,
             let recompWeights (idx : Nat) : E4 :=
               let k := idx % 64
               let ring := idx / 64
               if ring < sData then eqE4 rRec (ring * 64 + k)
               else if ring < 16 * sData then
                 -(((2 : E4) ^ ((ring - sData) % 15)) * eqE4 rRec (((ring - sData) / 15) * 64 + k))
               else 0
             let recompConst : E4 :=
               -(16384 : E4) * ((List.finRange sData).map fun i =>
                 ((List.finRange 64).map fun k => eqE4 rRec (i.val * 64 + k.val)).sum).sum
             Spliff.verifyQuadSumcheck recompConst (recompCur rRec)
               (Spliff.mle recompWeights rBit)
               (evalDigitsMleE4 (digitsToR60 W_cur) rBit) rBit = true)) ∨
          Nonempty (InnerMsisCollision vk)) :
      VerifiedDelegatedPcsTree vk (L + 1)
        (.blockTree m rBlk tLen hrMax hrHard planeIdx tShape) uCur rCurPt valCur

private theorem liftFoldWeights_sum {rBlk sNext : Nat} (wDigits : Nat)
    (hw : checkWDigits wDigits = true) (hfit : wDigits * rBlk ≤ sNext)
    (Fw : Fin rBlk → Fin 64 → E4) (W_next : RingDigits sNext) :
    ((List.finRange sNext).map fun i =>
      ((List.finRange 64).map fun k =>
        liftFoldWeights wDigits Fw i k * embedF4 (digitsToR60 W_next i k)).sum).sum =
    ((List.finRange rBlk).map fun ρ =>
      ((List.finRange 64).map fun k =>
        Fw ρ k * embedF4 (digitsToR60 (recomposeFoldedBlockInt wDigits W_next) ρ k)).sum).sum := by
  let lhsCell (u : Nat) : E4 :=
    if h : u < sNext then
      ((List.finRange 64).map fun k =>
        liftFoldWeights wDigits Fw ⟨u, h⟩ k * embedF4 (digitsToR60 W_next ⟨u, h⟩ k)).sum
    else 0
  let rhsCell (ρ : Nat) : E4 :=
    if hρ : ρ < rBlk then
      ((List.finRange 64).map fun k =>
        Fw ⟨ρ, hρ⟩ k * embedF4 (digitsToR60 (recomposeFoldedBlockInt wDigits W_next) ⟨ρ, hρ⟩ k)).sum
    else 0
  rw [finRange_map_sum_eq_total sNext, finRange_map_sum_eq_total rBlk]
  change Spliff.total sNext lhsCell = Spliff.total rBlk rhsCell
  unfold checkWDigits at hw
  by_cases hw1 : wDigits == 1
  · have hwEq1 : wDigits = 1 := beq_iff_eq.mp hw1
    subst hwEq1
    simp only [Nat.one_mul] at hfit
    have htrim : ∀ N : Nat, rBlk ≤ N →
        Spliff.total N lhsCell = Spliff.total rBlk lhsCell := by
      intro N hge; induction N with
      | zero =>
        cases rBlk with
        | zero => rfl
        | succ _ => omega
      | succ N ihN =>
        by_cases hEq : rBlk = N + 1
        · rw [hEq]
        · rw [Spliff.total, ihN (by omega)]
          have hnot : ¬ (N < rBlk) := by omega
          dsimp only [lhsCell]
          split
          · next hNs =>
            unfold liftFoldWeights
            simp only [hnot, ↓reduceDIte, show (1 == 2) = false by decide, Bool.false_eq_true,
              ↓reduceIte, Semiring.zero_mul]
            have hz : ∀ l : List (Fin 64), (l.map fun _ => (0 : E4)).sum = 0 := by
              intro l; induction l with
              | nil => rfl
              | cons _ _ ih2 => simp only [List.map_cons, List.sum_cons, ih2]; grind only
            rw [hz]; grind only
          · grind only
    rw [htrim sNext hfit]
    have hcongr1 : ∀ M : Nat, M ≤ rBlk →
        Spliff.total M lhsCell = Spliff.total M rhsCell := by
      intro M hM; induction M with
      | zero => rfl
      | succ M ihM =>
        rw [Spliff.total, Spliff.total, ihM (by omega)]
        congr 1
        have hMlt : M < rBlk := hM
        have hMs : M < sNext := Nat.lt_of_lt_of_le hMlt hfit
        dsimp only [lhsCell, rhsCell]
        simp only [hMlt, hMs, ↓reduceDIte]
        apply congrArg List.sum; apply List.map_congr_left
        intro k _
        unfold liftFoldWeights recomposeFoldedBlockInt recomposeWDigits digitsToR60
        simp only [hMlt, hMs, ↓reduceDIte, show (1 == 1) = true by decide, ↓reduceIte]
    exact hcongr1 rBlk (Nat.le_refl rBlk)
  · have hwEq2 : wDigits = 2 := by
      simp only [hw1, Bool.false_or, beq_iff_eq] at hw
      exact hw
    subst hwEq2
    have htrim2 : ∀ N : Nat, 2 * rBlk ≤ N →
        Spliff.total N lhsCell = Spliff.total (2 * rBlk) lhsCell := by
      intro N hge; induction N with
      | zero =>
        cases rBlk with
        | zero => rfl
        | succ _ => omega
      | succ N ihN =>
        by_cases hEq : 2 * rBlk = N + 1
        · rw [hEq]
        · rw [Spliff.total, ihN (by omega)]
          have hn0 : ¬ (N < rBlk) := by omega
          have hn1 : ¬ (N - rBlk < rBlk) := by omega
          dsimp only [lhsCell]
          split
          · next hNs =>
            unfold liftFoldWeights
            simp only [hn0, hn1, ↓reduceDIte, show (2 == 2) = true by decide, ↓reduceIte,
              Semiring.zero_mul]
            have hz : ∀ l : List (Fin 64), (l.map fun _ => (0 : E4)).sum = 0 := by
              intro l; induction l with
              | nil => rfl
              | cons _ _ ih2 => simp only [List.map_cons, List.sum_cons, ih2]; grind only
            rw [hz]; grind only
          · grind only
    have htotAdd : ∀ A B : Nat,
        Spliff.total (A + B) lhsCell =
        Spliff.total A lhsCell + Spliff.total B (fun u => lhsCell (A + u)) := by
      intro A B; induction B with
      | zero => simp [Spliff.total]; grind only
      | succ B ihB => rw [Nat.add_succ, Spliff.total, Spliff.total, ihB]; grind only
    rw [htrim2 sNext hfit, Nat.two_mul, htotAdd rBlk rBlk]
    obtain ⟨_, hAdd, _, hMul⟩ := paper% intToFq_hom P60
    have h32 : embedF4 (paper% intToFq P60 32768) = (32768 : E4) := by decide +kernel
    have htwo : ∀ M : Nat, M ≤ rBlk →
        Spliff.total M lhsCell + Spliff.total M (fun u => lhsCell (rBlk + u)) =
        Spliff.total M rhsCell := by
      intro M hM; induction M with
      | zero => simp [Spliff.total]; grind only
      | succ M ihM =>
        rw [Spliff.total, Spliff.total, Spliff.total]
        have hprev := ihM (by omega)
        have hMlt : M < rBlk := hM
        have hM0 : M < sNext := by omega
        have hM1 : rBlk + M < sNext := by omega
        have hn0 : ¬ (rBlk + M < rBlk) := by omega
        have hsubM : (rBlk + M) - rBlk = M := by omega
        have htermEq : lhsCell M + lhsCell (rBlk + M) = rhsCell M := by
          dsimp only [lhsCell, rhsCell]
          simp only [hMlt, hM0, hM1, ↓reduceDIte]
          have hadd64 : ∀ (f g : Fin 64 → E4),
              ((List.finRange 64).map f).sum + ((List.finRange 64).map g).sum =
              ((List.finRange 64).map fun k => f k + g k).sum := by
            intro f g
            have aux : ∀ l : List (Fin 64), (l.map f).sum + (l.map g).sum = (l.map fun k => f k + g k).sum := by
              intro l; induction l with
              | nil => simp; grind only
              | cons y ys ihy => simp only [List.map_cons, List.sum_cons, ← ihy]; grind only
            exact aux _
          rw [hadd64]
          apply congrArg List.sum; apply List.map_congr_left
          intro k _
          unfold liftFoldWeights recomposeFoldedBlockInt recomposeWDigits digitsToR60 DIGIT_RADIX
          simp only [hMlt, hM0, hM1, hn0, hsubM, ↓reduceDIte, show (2 == 2) = true by decide,
            show (2 == 1) = false by decide, Bool.false_eq_true, ↓reduceIte]
          change Fw ⟨M, hMlt⟩ k * embedF4 (paper% intToFq P60 (W_next ⟨M, hM0⟩ k)) +
              (32768 : E4) * Fw ⟨M, hMlt⟩ k * embedF4 (paper% intToFq P60 (W_next ⟨rBlk + M, hM1⟩ k)) =
            Fw ⟨M, hMlt⟩ k * embedF4 (paper% intToFq P60 (W_next ⟨M, hM0⟩ k + 32768 * W_next ⟨rBlk + M, hM1⟩ k))
          rw [hAdd, hMul, embedF4_add, embedF4_mul, h32]
          grind only
        rw [← htermEq]
        grind only
    exact htwo rBlk (Nat.le_refl rBlk)

private theorem masked_cubic_zerocheck_forces_bit_rings
    {sTot : Nat} (sData nVarsCur : Nat)
    (S : List E4) (hnd : S.Nodup) (hScur : 3 * nVarsCur < S.length)
    (hFit : sTot * 64 ≤ 2 ^ nVarsCur)
    (W_cur : RingDigits sTot)
    (hWcurPreBnd : ∀ idx k, (W_cur idx k).natAbs ≤ B_UNIT_STEP_2DIGIT)
    (rangeCur : List E4 → CubicStrategy E4)
    (hCubCur : ∀ rRange ∈ Spliff.tuples S nVarsCur, ∀ rBit ∈ Spliff.tuples S nVarsCur,
      verifyCubicSumcheck 0 (rangeCur rRange)
        (Spliff.mle (fun idx =>
          if sData * 64 ≤ idx ∧ idx < sTot * 64 then eqE4 rRange idx else 0) rBit)
        (evalDigitsMleE4 (digitsToR60 W_cur) rBit)
        (evalDigitsMleE4 (digitsToR60 W_cur) rBit - 1) rBit = true) :
    ∀ (ring : Nat) (_ : sData ≤ ring) (hr2 : ring < sTot) (k : Fin 64),
      W_cur ⟨ring, hr2⟩ k = 0 ∨ W_cur ⟨ring, hr2⟩ k = 1 := by
  have hSpos : 0 < S.length := by omega
  let fW := ringTableToCubeE4 (digitsToR60 W_cur)
  let fWm1 (idx : Nat) : E4 := fW idx - 1
  let mask (rRange : List E4) (idx : Nat) : E4 :=
    if sData * 64 ≤ idx ∧ idx < sTot * 64 then eqE4 rRange idx else 0
  let defect (idx : Nat) : E4 :=
    if sData * 64 ≤ idx ∧ idx < sTot * 64 then fW idx * fWm1 idx else 0
  have hdef0 : ∀ idx, idx < 2 ^ nVarsCur → defect idx = 0 := by
    apply Classical.byContradiction
    intro hnot
    have hex : ∃ idx, idx < 2 ^ nVarsCur ∧ defect idx ≠ 0 := by
      apply Classical.byContradiction
      intro hno; apply hnot; intro idx hidx
      exact Classical.byContradiction fun ne => hno ⟨idx, hidx, ne⟩
    have hzeroCnt := mle_zero_count_le S hnd nVarsCur defect hex
    have h1Lt : nVarsCur * S.length ^ (nVarsCur - 1) < S.length ^ nVarsCur := by
      cases nVarsCur with
      | zero => simp [Nat.pow_zero]
      | succ k' =>
        simp only [Nat.add_sub_cancel, Nat.pow_succ]
        rw [Nat.mul_comm (S.length ^ k') S.length]
        exact Nat.mul_lt_mul_of_pos_right (by omega) (Nat.pow_pos hSpos)
    have hexRange : ∃ rRange ∈ Spliff.tuples S nVarsCur, Spliff.mle defect rRange ≠ 0 := by
      apply Classical.byContradiction
      intro hno
      have hall0 : (Spliff.tuples S nVarsCur).filter (fun rs => decide (Spliff.mle defect rs = 0)) =
          Spliff.tuples S nVarsCur :=
        List.filter_eq_self.mpr fun rs hrs =>
          decide_eq_true (Classical.byContradiction fun ne => hno ⟨rs, hrs, ne⟩)
      rw [hall0, Spliff.tuples_size] at hzeroCnt; omega
    obtain ⟨rRange, hrR, hrNz⟩ := hexRange
    have hinnerEq : inner3 nVarsCur (mask rRange) fW fWm1 = Spliff.mle defect rRange := by
      rw [mle_eq_total_eqBasis, tuples_len_eq hrR]; unfold inner3
      have aux : ∀ N, Spliff.total N (fun i => mask rRange i * (fW i * fWm1 i)) =
          Spliff.total N (fun i => eqE4 rRange i * defect i) := by
        intro N; induction N with
        | zero => rfl
        | succ N ih =>
          rw [Spliff.total, Spliff.total, ih]
          dsimp only [mask, defect]; split <;> grind only
      exact aux (2 ^ nVarsCur)
    have hne0 : (0 : E4) ≠ inner3 nVarsCur (mask rRange) fW fWm1 := by
      rw [hinnerEq]; exact fun h => hrNz h.symm
    have hcnt := cubicSumcheck_sound_count_le S hnd nVarsCur 0 (rangeCur rRange)
      (mask rRange) fW fWm1 hne0
    have hallAcc : acceptedCubic S nVarsCur 0 (rangeCur rRange) (mask rRange) fW fWm1 =
        S.length ^ nVarsCur := by
      unfold acceptedCubic
      have hf : (Spliff.tuples S nVarsCur).filter
          (passesCubic 0 (rangeCur rRange) (mask rRange) fW fWm1) = Spliff.tuples S nVarsCur := by
        apply List.filter_eq_self.mpr
        intro rBit hrB
        unfold passesCubic
        have hm1 : Spliff.mle fWm1 rBit = Spliff.mle fW rBit - 1 := mle_sub_const fW 1 rBit
        rw [hm1]
        exact hCubCur rRange hrR rBit hrB
      rw [hf, Spliff.tuples_size]
    have h3Lt : 3 * nVarsCur * S.length ^ (nVarsCur - 1) < S.length ^ nVarsCur := by
      cases nVarsCur with
      | zero => simp [Nat.pow_zero]
      | succ k' =>
        simp only [Nat.add_sub_cancel, Nat.pow_succ]
        rw [Nat.mul_comm (S.length ^ k') S.length]
        exact Nat.mul_lt_mul_of_pos_right (by omega) (Nat.pow_pos hSpos)
    omega
  intro ring hr1 hr2 k
  let idx := ring * 64 + k.val
  have hidxRange : sData * 64 ≤ idx ∧ idx < sTot * 64 := by
    have hk := k.isLt
    refine ⟨by dsimp only [idx]; omega, ?_⟩
    have : (ring + 1) * 64 ≤ sTot * 64 := Nat.mul_le_mul_right 64 hr2
    dsimp only [idx]; omega
  have hidxPow : idx < 2 ^ nVarsCur := Nat.lt_of_lt_of_le hidxRange.2 hFit
  have hd0 := hdef0 idx hidxPow
  dsimp only [defect] at hd0
  rw [ite_eq_left hidxRange] at hd0
  have hdiv : idx / 64 = ring := by dsimp only [idx]; have := k.isLt; omega
  have hmod : idx % 64 = k.val := by dsimp only [idx]; have := k.isLt; omega
  have hfwEq : fW idx = embedF4 (digitsToR60 W_cur ⟨ring, hr2⟩ k) := by
    dsimp only [fW, ringTableToCubeE4]
    have hlt : idx / 64 < sTot := by rw [hdiv]; exact hr2
    simp only [hlt, ↓reduceDIte]
    congr 2
    · exact Fin.ext hdiv
    · exact Fin.ext hmod
  dsimp only [fWm1] at hd0
  rw [hfwEq] at hd0
  have hFbit := (embedF4_bit_iff _).mp hd0
  have hsmall : (W_cur ⟨ring, hr2⟩ k).natAbs ≤ P60 / 2 :=
    Nat.le_trans (hWcurPreBnd _ k) (by decide)
  have hctr := centeredF60_intToFq (W_cur ⟨ring, hr2⟩ k) hsmall
  change centeredF60 (digitsToR60 W_cur ⟨ring, hr2⟩ k) = W_cur ⟨ring, hr2⟩ k at hctr
  rcases hFbit with h0 | h1
  · left; rw [← hctr, h0]; decide
  · right; rw [← hctr, h1]; decide

/-- **Single-Hop Bottom-Up Delegation Extraction (`pcs_single_hop_aok_extraction`)**:
Given extracted (or collision-producing) child outcomes on `uNextBase` (`cBase`) and
`uNextStep j` (`cBase + e_j`) together with executable `verifyPcsLayer = true` acceptance and
pre-batching signed-digit range / recomposition sumchecks, extracts EITHER an
`ExtractedPcsOpening` of `(uCur, rCurPt, valCur)` with exact bounded digits `|W_cur| ≤ 2^{14}`,
OR a short Module-SIS collision `Col`! -/
theorem pcs_single_hop_aok_extraction (vk : PcsVk) {Col : Type}
    (ofInner : InnerMsisCollision vk → Col)
    {m rBlk sData tLen wDigits sNext nVarsCur nVarsNext : Nat}
    (hrMax : rBlk ≤ vk.maxBlock) (hrHard : rBlk ≤ PCS_HARD_BLOCK)
    (planeIdx : Fin m → Fin vk.pcsRank → Fin 4 → Fin tLen)
    (tShape : PcsTreeShape vk tLen)
    (nextShape : PcsTreeShape vk sNext)
    (uCur : Power2RoundRoot vk.pcsRank) (rCurPt : List E4) (valCur : E4)
    (S : List E4) (hnd : S.Nodup)
    (hScur : 3 * nVarsCur < S.length) (hSnext : 2 * nVarsNext < S.length)
    (h0S : (0 : E4) ∈ S) (h1S : (1 : E4) ∈ S)
    (hwDig : checkWDigits wDigits = true)
    (_hm : 1 ≤ m ∧ m ≤ 1024)
    (hLayout : 16 * sData = m * rBlk ∧ (m * rBlk) * 64 ≤ 2 ^ nVarsCur)
    (hNextFit : wDigits * rBlk + tLen ≤ sNext ∧ sNext ≤ vk.maxBlock ∧ sNext * 64 ≤ 2 ^ nVarsNext)
    (hrCurShape : 6 ≤ rCurPt.length ∧
      let logR := (rCurPt.length - 6) / 2
      2 ^ logR = rBlk ∧ m ≤ 2 ^ ((rCurPt.length - 6) - logR))
    (T_anchor : Fin m → Fin vk.pcsRank → R60)
    (Z_anchor : Fin m → E4Poly)
    (cBase : Fin m → PM.Poly)
    (uNextBase : Power2RoundRoot vk.pcsRank)
    (uNextStep : Fin m → Power2RoundRoot vk.pcsRank)
    (linBase : (Fin vk.pcsRank → E4) → (Fin 64 → E4) → E4 → Spliff.Strategy E4)
    (layBase : (Fin vk.pcsRank → E4) → (Fin 64 → E4) → E4 → List E4 → PcsLayerTranscript vk.pcsRank)
    (childBaseOut : (eta : Fin vk.pcsRank → E4) → (∀ r, eta r ∈ S) →
      (u : Fin 64 → E4) → (∀ k, u k ∈ S) → (γ : E4) → γ ∈ S →
      (rNext : List E4) → rNext ∈ Spliff.tuples S nVarsNext →
      Nonempty (ExtractedPcsOpening vk nextShape uNextBase rNext (layBase eta u γ rNext).valNext) ∨
      Nonempty Col)
    (linStep : Fin m → (Fin vk.pcsRank → E4) → (Fin 64 → E4) → E4 → Spliff.Strategy E4)
    (layStep : Fin m → (Fin vk.pcsRank → E4) → (Fin 64 → E4) → E4 → List E4 → PcsLayerTranscript vk.pcsRank)
    (childStepOut : (j : Fin m) → (eta : Fin vk.pcsRank → E4) → (∀ r, eta r ∈ S) →
      (u : Fin 64 → E4) → (∀ k, u k ∈ S) → (γ : E4) → γ ∈ S →
      (rNext : List E4) → rNext ∈ Spliff.tuples S nVarsNext →
      Nonempty (ExtractedPcsOpening vk nextShape (uNextStep j) rNext (layStep j eta u γ rNext).valNext) ∨
      Nonempty Col)
    (hVerBase : ∀ (eta : Fin vk.pcsRank → E4), (∀ r, eta r ∈ S) →
      ∀ (u : Fin 64 → E4), (∀ k, u k ∈ S) → ∀ γ ∈ S, ∀ rNext ∈ Spliff.tuples S nVarsNext,
        let lb := layBase eta u γ rNext
        lb.m = m ∧ lb.rBlk = rBlk ∧ lb.sData = sData ∧ lb.wDigits = wDigits ∧
        lb.sNext = sNext ∧ lb.nVarsNext = nVarsNext ∧
        HEq lb.T_blk T_anchor ∧ HEq lb.Z_part Z_anchor ∧ HEq lb.cFold cBase ∧
        lb.uNext = uNextBase ∧ lb.etaCm = eta ∧ lb.uFold = u ∧ lb.gamma = γ ∧
        lb.linStrat = linBase eta u γ ∧ lb.rNext = rNext ∧
        verifyPcsLayer vk (m * rBlk) uCur rCurPt valCur lb = true)
    (hVerStep : ∀ (j : Fin m) (eta : Fin vk.pcsRank → E4), (∀ r, eta r ∈ S) →
      ∀ (u : Fin 64 → E4), (∀ k, u k ∈ S) → ∀ γ ∈ S, ∀ rNext ∈ Spliff.tuples S nVarsNext,
        let ls := layStep j eta u γ rNext
        ls.m = m ∧ ls.rBlk = rBlk ∧ ls.sData = sData ∧ ls.wDigits = wDigits ∧
        ls.sNext = sNext ∧ ls.nVarsNext = nVarsNext ∧
        HEq ls.T_blk T_anchor ∧ HEq ls.Z_part Z_anchor ∧ HEq ls.cFold (unitStepChallenge cBase j) ∧
        ls.uNext = uNextStep j ∧ ls.etaCm = eta ∧ ls.uFold = u ∧ ls.gamma = γ ∧
        ls.linStrat = linStep j eta u γ ∧ ls.rNext = rNext ∧
        verifyPcsLayer vk (m * rBlk) uCur rCurPt valCur ls = true)
    (rangeCur : List E4 → CubicStrategy E4)
    (recompCur : List E4 → Spliff.Strategy E4)
    (hPreRangeAndTree :
      ∀ (W_base : RingDigits sNext) (xBlk : Fin m → RingDigits rBlk),
        (∀ i k, (W_base i k).natAbs ≤ DIGIT_BOUND) →
        (∀ j ρ k, (xBlk j ρ k).natAbs ≤ B_UNIT_STEP_2DIGIT) →
        (∀ j r, commitInnerR60 vk hrMax (digitsToR60 (xBlk j)) r = T_anchor j r) →
        let T_digits : RingDigits tLen := fun idx k =>
          W_base ⟨wDigits * rBlk + idx.val, by have := idx.isLt; omega⟩ k
        let W_cur : RingDigits (m * rBlk) := fun idx k =>
          xBlk ⟨idx.val / rBlk,
              Nat.div_lt_of_lt_mul (Nat.lt_of_lt_of_eq idx.isLt (Nat.mul_comm _ _))⟩
            ⟨idx.val % rBlk, Nat.mod_lt _ (by
              apply Classical.byContradiction; intro h0
              have hrz : rBlk = 0 := by omega
              have hidx : idx.val < m * rBlk := idx.isLt
              have h0mul : m * rBlk = 0 := by rw [hrz, Nat.mul_zero]
              omega)⟩ k
        (OpensWithShape vk tShape uCur T_digits ∧
         (∀ j r, T_anchor j r = recompose4PlanesR60
           (T_digits (planeIdx j r ⟨0, by decide⟩))
           (T_digits (planeIdx j r ⟨1, by decide⟩))
           (T_digits (planeIdx j r ⟨2, by decide⟩))
           (T_digits (planeIdx j r ⟨3, by decide⟩))) ∧
         (∀ rRange ∈ Spliff.tuples S nVarsCur, ∀ rBit ∈ Spliff.tuples S nVarsCur,
           verifyCubicSumcheck 0 (rangeCur rRange)
             (Spliff.mle (fun idx =>
               if sData * 64 ≤ idx ∧ idx < (m * rBlk) * 64 then eqE4 rRange idx else 0) rBit)
             (evalDigitsMleE4 (digitsToR60 W_cur) rBit)
             (evalDigitsMleE4 (digitsToR60 W_cur) rBit - 1) rBit = true) ∧
         (∀ rRec ∈ Spliff.tuples S nVarsCur, ∀ rBit ∈ Spliff.tuples S nVarsCur,
           let recompWeights (idx : Nat) : E4 :=
             let k := idx % 64
             let ring := idx / 64
             if ring < sData then eqE4 rRec (ring * 64 + k)
             else if ring < 16 * sData then
               -(((2 : E4) ^ ((ring - sData) % 15)) * eqE4 rRec (((ring - sData) / 15) * 64 + k))
             else 0
           let recompConst : E4 :=
             -(16384 : E4) * ((List.finRange sData).map fun i =>
               ((List.finRange 64).map fun k => eqE4 rRec (i.val * 64 + k.val)).sum).sum
           Spliff.verifyQuadSumcheck recompConst (recompCur rRec)
             (Spliff.mle recompWeights rBit)
             (evalDigitsMleE4 (digitsToR60 W_cur) rBit) rBit = true)) ∨
        Nonempty (InnerMsisCollision vk)) :
    Nonempty (ExtractedPcsOpening vk (.blockTree m rBlk tLen hrMax hrHard planeIdx tShape) uCur rCurPt valCur) ∨
    Nonempty Col := by
    let eta0 : Fin vk.pcsRank → E4 := fun _ => 0
    let u0 : Fin 64 → E4 := fun _ => 0
    have heta0 : ∀ r, eta0 r ∈ S := fun _ => h0S
    have hu0 : ∀ k, u0 k ∈ S := fun _ => h0S
    let rNext0 : List E4 := List.replicate nVarsNext 0
    have hrNext0 : rNext0 ∈ Spliff.tuples S nVarsNext := tuples_nonempty h0S nVarsNext
    have extractUniqueChild
        (uN : Power2RoundRoot vk.pcsRank)
        (layF : (Fin vk.pcsRank → E4) → (Fin 64 → E4) → E4 → List E4 → PcsLayerTranscript vk.pcsRank)
        (childOut : (eta : Fin vk.pcsRank → E4) → (∀ r, eta r ∈ S) →
          (u : Fin 64 → E4) → (∀ k, u k ∈ S) → (γ : E4) → γ ∈ S →
          (rNext : List E4) → rNext ∈ Spliff.tuples S nVarsNext →
          Nonempty (ExtractedPcsOpening vk nextShape uN rNext (layF eta u γ rNext).valNext) ∨
          Nonempty Col) :
        (∃ W_n : RingDigits sNext,
          (∀ i k, (W_n i k).natAbs ≤ DIGIT_BOUND) ∧
          (∀ (eta : Fin vk.pcsRank → E4), (∀ r, eta r ∈ S) →
           ∀ (u : Fin 64 → E4), (∀ k, u k ∈ S) →
           ∀ γ ∈ S, ∀ rNext ∈ Spliff.tuples S nVarsNext,
             evalDigitsMleE4 (digitsToR60 W_n) rNext = (layF eta u γ rNext).valNext)) ∨
        Nonempty Col := by
      by_cases hChildCol :
          ∃ (eta : Fin vk.pcsRank → E4), (∀ r, eta r ∈ S) ∧
          ∃ (u : Fin 64 → E4), (∀ k, u k ∈ S) ∧
          ∃ γ ∈ S, ∃ rNext ∈ Spliff.tuples S nVarsNext,
          Nonempty Col ∧
          ¬ Nonempty (ExtractedPcsOpening vk nextShape uN rNext (layF eta u γ rNext).valNext)
      · obtain ⟨_, _, _, _, _, _, _, _, hcol, _⟩ := hChildCol
        exact .inr hcol
      · have hallOpen : ∀ (eta : Fin vk.pcsRank → E4), (∀ r, eta r ∈ S) →
            ∀ (u : Fin 64 → E4), (∀ k, u k ∈ S) →
            ∀ γ ∈ S, ∀ rNext ∈ Spliff.tuples S nVarsNext,
              Nonempty (ExtractedPcsOpening vk nextShape uN rNext (layF eta u γ rNext).valNext) := by
          intro eta heta u hu γ hγ rNext hrN
          rcases childOut eta heta u hu γ hγ rNext hrN with hok | hcol
          · exact hok
          · exact Classical.byContradiction fun hno =>
              hChildCol ⟨eta, heta, u, hu, γ, hγ, rNext, hrN, hcol, hno⟩
        let opAnchor := Classical.choice (hallOpen eta0 heta0 u0 hu0 0 h0S rNext0 hrNext0)
        by_cases hDiffW :
            ∃ (eta : Fin vk.pcsRank → E4), (∀ r, eta r ∈ S) ∧
            ∃ (u : Fin 64 → E4), (∀ k, u k ∈ S) ∧
            ∃ γ ∈ S, ∃ rNext ∈ Spliff.tuples S nVarsNext,
            ∃ op : ExtractedPcsOpening vk nextShape uN rNext (layF eta u γ rNext).valNext,
            op.W ≠ opAnchor.W
        · obtain ⟨eta, heta, u, hu, γ, hγ, rNext, hrN, op, hneW⟩ := hDiffW
          rcases opensWithShape_unique_or_collision vk nextShape uN op.W opAnchor.W op.opens opAnchor.opens with heq | hcol
          · exact False.elim (hneW heq)
          · obtain ⟨col⟩ := hcol
            exact .inr ⟨ofInner col⟩
        · left
          refine ⟨opAnchor.W, opAnchor.bounded, ?_⟩
          intro eta heta u hu γ hγ rNext hrN
          let op := Classical.choice (hallOpen eta heta u hu γ hγ rNext hrN)
          have hEqW : op.W = opAnchor.W :=
            Classical.byContradiction fun hne => hDiffW ⟨eta, heta, u, hu, γ, hγ, rNext, hrN, op, hne⟩
          rw [← hEqW]
          exact op.evalEq
    -- Step 1: Extract unique child witnesses `W_base` and `W_step j` (`j : Fin m`)
    rcases extractUniqueChild uNextBase layBase childBaseOut with ⟨W_base, hWbBnd, hWbEval⟩ | hColBase
    · by_cases hStepCol :
        ∃ j : Fin m, ¬ ∃ W_s : RingDigits sNext,
          (∀ i k, (W_s i k).natAbs ≤ DIGIT_BOUND) ∧
          (∀ (eta : Fin vk.pcsRank → E4), (∀ r, eta r ∈ S) →
           ∀ (u : Fin 64 → E4), (∀ k, u k ∈ S) →
           ∀ γ ∈ S, ∀ rNext ∈ Spliff.tuples S nVarsNext,
             evalDigitsMleE4 (digitsToR60 W_s) rNext = (layStep j eta u γ rNext).valNext)
      · obtain ⟨j, hjNot⟩ := hStepCol
        rcases extractUniqueChild (uNextStep j) (layStep j) (childStepOut j) with hok | hcol
        · exact False.elim (hjNot hok)
        · exact .inr hcol
      · have hallSteps : ∀ j : Fin m, ∃ W_s : RingDigits sNext,
            (∀ i k, (W_s i k).natAbs ≤ DIGIT_BOUND) ∧
            (∀ (eta : Fin vk.pcsRank → E4), (∀ r, eta r ∈ S) →
             ∀ (u : Fin 64 → E4), (∀ k, u k ∈ S) →
             ∀ γ ∈ S, ∀ rNext ∈ Spliff.tuples S nVarsNext,
               evalDigitsMleE4 (digitsToR60 W_s) rNext = (layStep j eta u γ rNext).valNext) :=
          fun j => Classical.byContradiction fun hno => hStepCol ⟨j, hno⟩
        let W_step : Fin m → RingDigits sNext := fun j => Classical.choose (hallSteps j)
        have hWsBnd : ∀ j i k, (W_step j i k).natAbs ≤ DIGIT_BOUND :=
          fun j => (Classical.choose_spec (hallSteps j)).1
        have hWsEval : ∀ (j : Fin m) (eta : Fin vk.pcsRank → E4), (∀ r, eta r ∈ S) →
            ∀ (u : Fin 64 → E4), (∀ k, u k ∈ S) →
            ∀ γ ∈ S, ∀ rNext ∈ Spliff.tuples S nVarsNext,
              evalDigitsMleE4 (digitsToR60 (W_step j)) rNext = (layStep j eta u γ rNext).valNext :=
          fun j => (Classical.choose_spec (hallSteps j)).2
        -- Step 2: Derive `(Eq-Commit)` and `(Eq-Fold)` on `W_base` and `W_step j` from `verifyPcsLayer = true`
        have deriveLayerEqs
            (cF : Fin m → PM.Poly)
            (uN : Power2RoundRoot vk.pcsRank)
            (linF : (Fin vk.pcsRank → E4) → (Fin 64 → E4) → E4 → Spliff.Strategy E4)
            (layF : (Fin vk.pcsRank → E4) → (Fin 64 → E4) → E4 → List E4 → PcsLayerTranscript vk.pcsRank)
            (W_n : RingDigits sNext)
            (hVerF : ∀ (eta : Fin vk.pcsRank → E4), (∀ r, eta r ∈ S) →
              ∀ (u : Fin 64 → E4), (∀ k, u k ∈ S) → ∀ γ ∈ S, ∀ rNext ∈ Spliff.tuples S nVarsNext,
                let lf := layF eta u γ rNext
                lf.m = m ∧ lf.rBlk = rBlk ∧ lf.sData = sData ∧ lf.wDigits = wDigits ∧
                lf.sNext = sNext ∧ lf.nVarsNext = nVarsNext ∧
                HEq lf.T_blk T_anchor ∧ HEq lf.Z_part Z_anchor ∧ HEq lf.cFold cF ∧
                lf.uNext = uN ∧ lf.etaCm = eta ∧ lf.uFold = u ∧ lf.gamma = γ ∧
                lf.linStrat = linF eta u γ ∧ lf.rNext = rNext ∧
                verifyPcsLayer vk (m * rBlk) uCur rCurPt valCur lf = true)
            (hWnEval : ∀ (eta : Fin vk.pcsRank → E4), (∀ r, eta r ∈ S) →
              ∀ (u : Fin 64 → E4), (∀ k, u k ∈ S) →
              ∀ γ ∈ S, ∀ rNext ∈ Spliff.tuples S nVarsNext,
                evalDigitsMleE4 (digitsToR60 W_n) rNext = (layF eta u γ rNext).valNext) :
            let wN := recomposeFoldedBlockInt (rBlk := rBlk) wDigits W_n
            let logR := (rCurPt.length - 6) / 2
            let rRow := (rCurPt.drop 6).take logR
            (∀ r : Fin vk.pcsRank,
              commitInnerR60 vk hrMax (digitsToR60 wN) r =
                fun k => ((List.finRange m).map fun j =>
                  mulRq P60 64 (intToRq P60 64 (cF j)) (T_anchor j r) k).sum) ∧
            (∀ k : Fin 64,
              ((List.finRange rBlk).map fun ρ => eqE4 rRow ρ.val * embedF4 (digitsToR60 wN ρ k)).sum =
              ((List.finRange m).map fun j =>
                mulE4Poly (rqToE4Poly (intToRq P60 64 (cF j))) (Z_anchor j) k).sum) := by
          intro wN logR rRow
          have hBatchId : ∀ (eta : Fin vk.pcsRank → E4), (∀ r, eta r ∈ S) →
              ∀ (u : Fin 64 → E4), (∀ k, u k ∈ S) → ∀ γ ∈ S,
                evalRootDotE4 (commitInnerR60 vk hrMax (digitsToR60 wN)) eta u +
                γ * ((List.finRange rBlk).map fun ρ =>
                  ((List.finRange 64).map fun k =>
                    (eqE4 rRow ρ.val * u k) * embedF4 (digitsToR60 wN ρ k)).sum).sum =
                evalRootDotE4
                  (fun r k => ((List.finRange m).map fun j =>
                    mulRq P60 64 (intToRq P60 64 (cF j)) (T_anchor j r) k).sum) eta u +
                γ * ((List.finRange m).map fun j =>
                  ((List.finRange 64).map fun k =>
                    u k * mulE4Poly (rqToE4Poly (intToRq P60 64 (cF j))) (Z_anchor j) k).sum).sum := by
            intro eta heta u hu γ hγ
            let cmWeights := liftFoldWeights (sNext := sNext) wDigits
              (commitInnerWeightsE4 vk hrMax eta u)
            let foldWeights := liftFoldWeights (sNext := sNext) wDigits
              (fun ρ k => eqE4 rRow ρ.val * u k)
            let totWeights : Fin sNext → Fin 64 → E4 :=
              fun i k => cmWeights i k + γ * foldWeights i k
            let rhsCommit : E4 :=
              evalRootDotE4
                (fun r k => ((List.finRange m).map fun j =>
                  mulRq P60 64 (intToRq P60 64 (cF j)) (T_anchor j r) k).sum) eta u
            let rhsFold : E4 :=
              ((List.finRange m).map fun j =>
                ((List.finRange 64).map fun k =>
                  u k * mulE4Poly (rqToE4Poly (intToRq P60 64 (cF j))) (Z_anchor j) k).sum).sum
            have hquad : rhsCommit + γ * rhsFold =
                Spliff.inner nVarsNext (cubeWeightsOfRing totWeights)
                  (ringTableToCubeE4 (digitsToR60 W_n)) := by
              apply quad_sumcheck_forces_inner S hnd nVarsNext hSnext
                (rhsCommit + γ * rhsFold) (linF eta u γ)
                (cubeWeightsOfRing totWeights) (ringTableToCubeE4 (digitsToR60 W_n))
              intro rNext hrN
              obtain ⟨hmE, hrE, hsDE, hwE, hsNE, hnVE, hTE, hZE, hcE, huNE, hetaE, huE, hγE, hlinE, hrNE, hvL⟩ :=
                hVerF eta heta u hu γ hγ rNext hrN
              unfold verifyPcsLayer at hvL
              simp only [Bool.and_eq_true] at hvL
              have hq := hvL.2.2
              cases layF eta u γ rNext with
              | mk m' rBlk' sData' wDigits' sNext' nVarsCur' nVarsNext'
                   rRC' rgC' rBC' bVC' rRec' recS' curEv' Tb' Zp' cFd' uNx'
                   eta' uF' gam' linS' rNx' valNx' =>
                dsimp only at hmE hrE hsDE hwE hsNE hnVE hTE hZE hcE huNE hetaE huE hγE hlinE hrNE hq
                subst hmE; subst hrE; subst hsDE; subst hwE; subst hsNE; subst hnVE
                have hTE' : Tb' = T_anchor := eq_of_heq hTE
                have hZE' : Zp' = Z_anchor := eq_of_heq hZE
                have hcE' : cFd' = cF := eq_of_heq hcE
                subst hTE'; subst hZE'; subst hcE'
                subst huNE; subst hetaE; subst huE; subst hγE; subst hlinE; subst hrNE
                simp only [dite_eq_left ⟨hrMax, hNextFit.2.1⟩] at hq
                have hev := hWnEval eta heta u hu γ hγ rNext hrN
                dsimp only [evalDigitsMleE4] at hev
                rw [← hev] at hq
                exact hq
            rw [inner_cubeWeightsOfRing totWeights (digitsToR60 W_n) hNextFit.2.2] at hquad
            have hsplit :
                ((List.finRange sNext).map fun i =>
                  ((List.finRange 64).map fun k => totWeights i k * embedF4 (digitsToR60 W_n i k)).sum).sum =
                ((List.finRange sNext).map fun i =>
                  ((List.finRange 64).map fun k => cmWeights i k * embedF4 (digitsToR60 W_n i k)).sum).sum +
                γ * ((List.finRange sNext).map fun i =>
                  ((List.finRange 64).map fun k => foldWeights i k * embedF4 (digitsToR60 W_n i k)).sum).sum := by
              have haddL : ∀ {α : Type} (l : List α) (f g : α → E4),
                  (l.map fun x => f x + γ * g x).sum = (l.map f).sum + γ * (l.map g).sum := by
                intro α l f g; induction l with
                | nil => simp [Semiring.mul_zero, Semiring.add_zero]
                | cons y ys ihy => simp only [List.map_cons, List.sum_cons, ihy]; grind only
              have hring (i : Fin sNext) :
                  ((List.finRange 64).map fun k => totWeights i k * embedF4 (digitsToR60 W_n i k)).sum =
                  ((List.finRange 64).map fun k => cmWeights i k * embedF4 (digitsToR60 W_n i k)).sum +
                  γ * ((List.finRange 64).map fun k => foldWeights i k * embedF4 (digitsToR60 W_n i k)).sum := by
                have heq : (fun k : Fin 64 => totWeights i k * embedF4 (digitsToR60 W_n i k)) =
                    (fun k : Fin 64 => cmWeights i k * embedF4 (digitsToR60 W_n i k) +
                      γ * (foldWeights i k * embedF4 (digitsToR60 W_n i k))) :=
                  funext fun k => by dsimp only [totWeights]; grind only
                rw [heq, haddL]
              rw [show ((List.finRange sNext).map _) = _ from List.map_congr_left fun i _ => hring i, haddL]
            have hwFit : wDigits * rBlk ≤ sNext := by omega
            rw [hsplit, liftFoldWeights_sum wDigits hwDig hwFit _ W_n,
                liftFoldWeights_sum wDigits hwDig hwFit _ W_n,
                commitInnerWeightsE4_spec vk hrMax (digitsToR60 wN) eta u] at hquad
            exact hquad.symm
          refine ⟨fun r => ?_, fun k => ?_⟩
          · funext k
            have hbasR : ∀ r', basisE4 r r' ∈ S := fun r' => by
              by_cases hEq : r' = r <;> simp [basisE4, hEq, h1S, h0S]
            have hbasK : ∀ k', basisE4 k k' ∈ S := fun k' => by
              by_cases hEq : k' = k <;> simp [basisE4, hEq, h1S, h0S]
            have h0 := hBatchId (basisE4 r) hbasR (basisE4 k) hbasK 0 h0S
            simp only [Semiring.zero_mul, Semiring.add_zero, evalRootDotE4_basis] at h0
            exact embedF4_inj.mp h0
          · have hbasK : ∀ k', basisE4 k k' ∈ S := fun k' => by
              by_cases hEq : k' = k <;> simp [basisE4, hEq, h1S, h0S]
            have h0 := hBatchId eta0 heta0 (basisE4 k) hbasK 0 h0S
            have h1 := hBatchId eta0 heta0 (basisE4 k) hbasK 1 h1S
            simp only [Semiring.zero_mul, Semiring.one_mul, Semiring.add_zero] at h0 h1
            have hdiff1 :
                ((List.finRange rBlk).map fun ρ =>
                  ((List.finRange 64).map fun m' =>
                    (eqE4 rRow ρ.val * basisE4 k m') * embedF4 (digitsToR60 wN ρ m')).sum).sum =
                ((List.finRange m).map fun j =>
                  ((List.finRange 64).map fun m' =>
                    basisE4 k m' * mulE4Poly (rqToE4Poly (intToRq P60 64 (cF j))) (Z_anchor j) m').sum).sum := by
              grind only
            have hL (ρ : Fin rBlk) :
                ((List.finRange 64).map fun m' =>
                  (eqE4 rRow ρ.val * basisE4 k m') * embedF4 (digitsToR60 wN ρ m')).sum =
                eqE4 rRow ρ.val * embedF4 (digitsToR60 wN ρ k) := by
              have hpull : ∀ l : List (Fin 64),
                  (l.map fun m' => (eqE4 rRow ρ.val * basisE4 k m') * embedF4 (digitsToR60 wN ρ m')).sum =
                  eqE4 rRow ρ.val * (l.map fun m' => basisE4 k m' * embedF4 (digitsToR60 wN ρ m')).sum := by
                intro l; induction l with
                | nil => simp [Semiring.mul_zero]
                | cons y ys ihy => simp only [List.map_cons, List.sum_cons, ihy]; grind only
              rw [hpull, basisE4_dot]
            have hR (j : Fin m) :
                ((List.finRange 64).map fun m' =>
                  basisE4 k m' * mulE4Poly (rqToE4Poly (intToRq P60 64 (cF j))) (Z_anchor j) m').sum =
                mulE4Poly (rqToE4Poly (intToRq P60 64 (cF j))) (Z_anchor j) k :=
              basisE4_dot _ k
            rw [show ((List.finRange rBlk).map _) = _ from List.map_congr_left fun ρ _ => hL ρ,
                show ((List.finRange m).map _) = _ from List.map_congr_left fun j _ => hR j] at hdiff1
            exact hdiff1
        obtain ⟨hBaseCm, hBaseFold⟩ := deriveLayerEqs cBase uNextBase linBase layBase W_base hVerBase hWbEval
        have hStepEqs : ∀ j : Fin m,
            let wSj := recomposeFoldedBlockInt (rBlk := rBlk) wDigits (W_step j)
            let logR := (rCurPt.length - 6) / 2
            let rRow := (rCurPt.drop 6).take logR
            (∀ r : Fin vk.pcsRank,
              commitInnerR60 vk hrMax (digitsToR60 wSj) r =
                fun k => ((List.finRange m).map fun j' =>
                  mulRq P60 64 (intToRq P60 64 (unitStepChallenge cBase j j')) (T_anchor j' r) k).sum) ∧
            (∀ k : Fin 64,
              ((List.finRange rBlk).map fun ρ => eqE4 rRow ρ.val * embedF4 (digitsToR60 wSj ρ k)).sum =
              ((List.finRange m).map fun j' =>
                mulE4Poly (rqToE4Poly (intToRq P60 64 (unitStepChallenge cBase j j'))) (Z_anchor j') k).sum) :=
          fun j => deriveLayerEqs (unitStepChallenge cBase j) (uNextStep j) (linStep j) (layStep j)
            (W_step j) (hVerStep j) (hWsEval j)
        -- Step 3: Unit-step unmixing `xBlk j := wStep j - wBase` (`unitStepChallenge cBase j - cBase = e_j`)!
        let wBase := recomposeFoldedBlockInt (rBlk := rBlk) wDigits W_base
        let wStep := fun j => recomposeFoldedBlockInt (rBlk := rBlk) wDigits (W_step j)
        let xBlk : Fin m → RingDigits rBlk := fun j ρ k => wStep j ρ k - wBase ρ k
        have hxBlkBnd : ∀ j ρ k, (xBlk j ρ k).natAbs ≤ B_UNIT_STEP_2DIGIT := by
          intro j ρ k
          have h1 := recomposeFoldedBlockInt_bound wDigits (W_step j) hwDig (hWsBnd j) ρ k
          have h2 := recomposeFoldedBlockInt_bound wDigits W_base hwDig hWbBnd ρ k
          have htri := Int.natAbs_sub_le (wStep j ρ k) (wBase ρ k)
          dsimp only [xBlk, wStep, wBase]; unfold B_UNIT_STEP_2DIGIT; omega
        have hSubRq := intToRq_sub_64
        have hUnitDiffRq (j j' : Fin m) :
            intToRq P60 64 (fun k => unitStepChallenge cBase j j' k - cBase j' k) =
            if j' = j then oneRq P60 64 else zeroRq P60 64 := by
          funext k
          have hpt : (if j' = j ∧ k.val = 0 then cBase j' k + 1 else cBase j' k) - cBase j' k =
              if j' = j ∧ k.val = 0 then (1 : Int) else 0 := by
            by_cases hcond : j' = j ∧ k.val = 0
            · rw [ite_eq_left hcond, ite_eq_left hcond]; omega
            · rw [ite_eq_right hcond, ite_eq_right hcond]; omega
          have hfn : (fun i : Fin 64 => unitStepChallenge cBase j j' i - cBase j' i) =
              (fun i : Fin 64 => if j' = j ∧ i.val = 0 then (1 : Int) else 0) := by
            funext i; unfold unitStepChallenge
            by_cases hc : j' = j ∧ i.val = 0
            · rw [ite_eq_left hc, ite_eq_left hc]; omega
            · rw [ite_eq_right hc, ite_eq_right hc]; omega
          rw [hfn]
          by_cases hjj : j' = j
          · subst hjj
            by_cases hk0 : k.val = 0
            · have hkMod0 : k.val % 64 = 0 := by rw [hk0]
              simp only [intToRq, oneRq, hk0, hkMod0, and_self, ↓reduceIte]; decide +kernel
            · have hkModNe : k.val % 64 ≠ 0 := by rw [Nat.mod_eq_of_lt k.isLt]; exact hk0
              simp only [intToRq, oneRq, hk0, hkModNe, and_false, ↓reduceIte]; decide +kernel
          · simp only [intToRq, zeroRq, hjj, false_and, ↓reduceIte]; decide +kernel
        have hxBlkCommit : ∀ (j : Fin m) (r : Fin vk.pcsRank),
            commitInnerR60 vk hrMax (digitsToR60 (xBlk j)) r = T_anchor j r := by
          intro j r
          have h1 := (hStepEqs j).1 r
          have h0 := hBaseCm r
          unfold commitInnerR60 at h1 h0 ⊢
          have hxRq : digitsToR60 (xBlk j) =
              fun ρ k => digitsToR60 (wStep j) ρ k - digitsToR60 wBase ρ k :=
            funext fun ρ => hSubRq (wStep j ρ) (wBase ρ)
          rw [hxRq, uprot% dotR60_sub, h1, h0]
          funext k
          have hlistSub : ∀ (l : List (Fin m)) (f g : Fin m → F),
              (l.map f).sum - (l.map g).sum = (l.map fun j' => f j' - g j').sum := by
            intro l f g; induction l with
            | nil => simp only [List.map_nil, List.sum_nil]; decide +kernel
            | cons y ys ihy => simp only [List.map_cons, List.sum_cons, ← ihy]; grind only
          rw [hlistSub]
          have hterm (j' : Fin m) :
              mulRq P60 64 (intToRq P60 64 (unitStepChallenge cBase j j')) (T_anchor j' r) k -
              mulRq P60 64 (intToRq P60 64 (cBase j')) (T_anchor j' r) k =
              if j' = j then T_anchor j r k else 0 := by
            rw [← uprot% mulDiff (unitStepChallenge cBase j j') (cBase j') (T_anchor j' r) k,
                hUnitDiffRq j j']
            by_cases hjj : j' = j
            · subst hjj; simp [uprot% mulRq_one_left]
            · simp only [hjj, ↓reduceIte, uprot% mulRq_comm (zeroRq P60 64), uprot% mulRq_zero_right]
              rfl
          rw [show ((List.finRange m).map _) = _ from List.map_congr_left fun j' _ => hterm j']
          have hpick : ∀ l : List (Fin m), l.Nodup →
              (l.map fun j' => if j' = j then T_anchor j r k else (0 : F)).sum =
              if j ∈ l then T_anchor j r k else 0 := by
            intro l; induction l with
            | nil => intro _; rfl
            | cons y ys ihy =>
              intro hndL
              obtain ⟨hny, hndYs⟩ := List.nodup_cons.mp hndL
              simp only [List.map_cons, List.sum_cons, List.mem_cons, ihy hndYs]
              by_cases hy : y = j
              · subst hy
                rw [ite_eq_left rfl, ite_eq_right hny, ite_eq_left (.inl rfl)]
                exact Semiring.add_zero _
              · have hne : ¬ (j = y) := fun e => hy e.symm
                simp only [hy, hne, ↓reduceIte, false_or]; grind only
          have hp := hpick (List.finRange m) (List.nodup_finRange m)
          rwa [ite_eq_left (List.mem_finRange j)] at hp
        -- Unmix `(Eq-Fold)`: `∑_{ρ < rBlk} eq(rRow, ρ) · xBlk[j, ρ, k] = Z_anchor[j, k]`
        let logR := (rCurPt.length - 6) / 2
        let rRow := (rCurPt.drop 6).take logR
        let rCol := (rCurPt.drop 6).drop logR
        let rCoeff := rCurPt.take 6
        have hxBlkFold : ∀ (j : Fin m) (k : Fin 64),
            ((List.finRange rBlk).map fun ρ =>
              eqE4 rRow ρ.val * embedF4 (digitsToR60 (xBlk j) ρ k)).sum =
            Z_anchor j k := by
          intro j k
          have h1 := (hStepEqs j).2 k
          have h0 := hBaseFold k
          have hlistSubE4 : ∀ {α : Type} (l : List α) (f g : α → E4),
              (l.map f).sum - (l.map g).sum = (l.map fun x => f x - g x).sum := by
            intro α l f g; induction l with
            | nil => simp; grind only
            | cons y ys ihy => simp only [List.map_cons, List.sum_cons, ← ihy]; grind only
          have hL : ((List.finRange rBlk).map fun ρ =>
              eqE4 rRow ρ.val * embedF4 (digitsToR60 (xBlk j) ρ k)).sum =
            ((List.finRange rBlk).map fun ρ =>
              eqE4 rRow ρ.val * embedF4 (digitsToR60 (wStep j) ρ k)).sum -
            ((List.finRange rBlk).map fun ρ =>
              eqE4 rRow ρ.val * embedF4 (digitsToR60 wBase ρ k)).sum := by
            rw [hlistSubE4]
            apply congrArg List.sum
            apply List.map_congr_left
            intro ρ _
            have hxRq : digitsToR60 (xBlk j) ρ k = digitsToR60 (wStep j) ρ k - digitsToR60 wBase ρ k :=
              congrFun (hSubRq (wStep j ρ) (wBase ρ)) k
            rw [hxRq, embedF4_sub]
            grind only
          rw [hL, h1, h0, hlistSubE4]
          have hterm (j' : Fin m) :
              mulE4Poly (rqToE4Poly (intToRq P60 64 (unitStepChallenge cBase j j'))) (Z_anchor j') k -
              mulE4Poly (rqToE4Poly (intToRq P60 64 (cBase j'))) (Z_anchor j') k =
              if j' = j then Z_anchor j k else 0 := by
            rw [← mulE4Poly_sub_left,
                show (fun i => rqToE4Poly (intToRq P60 64 (unitStepChallenge cBase j j')) i -
                               rqToE4Poly (intToRq P60 64 (cBase j')) i) =
                     rqToE4Poly (intToRq P60 64 fun i => unitStepChallenge cBase j j' i - cBase j' i) from by
                  rw [hSubRq, rqToE4Poly_sub],
                hUnitDiffRq j j']
            by_cases hjj : j' = j
            · subst hjj; simp [mulE4Poly_one_left]
            · simp [hjj, mulE4Poly_zero_left]
          rw [show ((List.finRange m).map _) = _ from List.map_congr_left fun j' _ => hterm j']
          have hpick : ∀ l : List (Fin m), l.Nodup →
              (l.map fun j' => if j' = j then Z_anchor j k else (0 : E4)).sum =
              if j ∈ l then Z_anchor j k else 0 := by
            intro l; induction l with
            | nil => intro _; rfl
            | cons y ys ihy =>
              intro hndL
              obtain ⟨hny, hndYs⟩ := List.nodup_cons.mp hndL
              simp only [List.map_cons, List.sum_cons, List.mem_cons, ihy hndYs]
              by_cases hy : y = j
              · subst hy
                rw [ite_eq_left rfl, ite_eq_right hny, ite_eq_left (.inl rfl)]
                exact Semiring.add_zero _
              · have hne : ¬ (j = y) := fun e => hy e.symm
                simp only [hy, hne, ↓reduceIte, false_or]; grind only
          have hp := hpick (List.finRange m) (List.nodup_finRange m)
          rwa [ite_eq_left (List.mem_finRange j)] at hp
        -- Step 4: Tighten `|W_cur| ≤ DIGIT_BOUND = 2^{14}` via pre-batching cubic zerocheck & bit-recomposition!
        have hrPos : 0 < rBlk := by rw [← hrCurShape.2.1]; exact Nat.pow_pos (by decide)
        let W_cur : RingDigits (m * rBlk) := fun idx k =>
          xBlk ⟨idx.val / rBlk,
              Nat.div_lt_of_lt_mul (Nat.lt_of_lt_of_eq idx.isLt (Nat.mul_comm _ _))⟩
            ⟨idx.val % rBlk, Nat.mod_lt _ hrPos⟩ k
        have hWcurPreBnd : ∀ idx k, (W_cur idx k).natAbs ≤ B_UNIT_STEP_2DIGIT :=
          fun idx k => hxBlkBnd _ _ k
        rcases hPreRangeAndTree W_base xBlk hWbBnd hxBlkBnd hxBlkCommit with
          ⟨hOpenT, hTanchorDecomp, hCubCur, hRecCur⟩ | hcolInner
        · have hBitRings := masked_cubic_zerocheck_forces_bit_rings sData nVarsCur
            S hnd hScur hLayout.2 W_cur hWcurPreBnd rangeCur hCubCur
          -- Prove `W_cur` data rings (`0 .. sData - 1`) equal `digit15OfBitsInt` of their bit-planes, so `|W_cur| ≤ 2^{14}`!
          have hDataRings : ∀ (dIdx : Nat) (hd : dIdx < sData) (k : Fin 64),
              W_cur ⟨dIdx, by omega⟩ k =
                digit15OfBitsInt (fun b => W_cur ⟨sData + 15 * dIdx + b.val, by have := b.isLt; omega⟩ k) := by
            -- The linear bit-recomposition polynomial `mle recDefect rRec` vanishes for all `rRec ∈ tuples S nVarsCur`!
            let recDefect (u : Nat) : E4 :=
              let k' := u % 64
              let dIdx' := u / 64
              if hd' : dIdx' < sData then
                let kk : Fin 64 := ⟨k', Nat.mod_lt _ (by decide)⟩
                embedF4 (digitsToR60 W_cur ⟨dIdx', by omega⟩ kk) -
                (-(16384 : E4) + ((List.finRange 15).map fun b =>
                  ((2 : E4) ^ b.val) *
                    embedF4 (digitsToR60 W_cur ⟨sData + 15 * dIdx' + b.val, by have := b.isLt; omega⟩ kk)).sum)
              else 0
            have hrecAll0 : ∀ u, u < 2 ^ nVarsCur → recDefect u = 0 := by
              apply Classical.byContradiction
              intro hnot
              have hex : ∃ u, u < 2 ^ nVarsCur ∧ recDefect u ≠ 0 := by
                apply Classical.byContradiction
                intro hno; apply hnot; intro u hu
                exact Classical.byContradiction fun ne => hno ⟨u, hu, ne⟩
              have hSpos : 0 < S.length := by omega
              have hzeroCnt := mle_zero_count_le S hnd nVarsCur recDefect hex
              have hexRec : ∃ rRec ∈ Spliff.tuples S nVarsCur, Spliff.mle recDefect rRec ≠ 0 := by
                apply Classical.byContradiction
                intro hno
                have hall0 : (Spliff.tuples S nVarsCur).filter (fun rs => decide (Spliff.mle recDefect rs = 0)) =
                    Spliff.tuples S nVarsCur :=
                  List.filter_eq_self.mpr fun rs hrs =>
                    decide_eq_true (Classical.byContradiction fun ne => hno ⟨rs, hrs, ne⟩)
                rw [hall0, Spliff.tuples_size] at hzeroCnt
                have h1Lt : nVarsCur * S.length ^ (nVarsCur - 1) < S.length ^ nVarsCur := by
                  cases nVarsCur with
                  | zero => simp [Nat.pow_zero]
                  | succ k' =>
                    simp only [Nat.add_sub_cancel, Nat.pow_succ]
                    rw [Nat.mul_comm (S.length ^ k') S.length]
                    exact Nat.mul_lt_mul_of_pos_right (by omega) (Nat.pow_pos hSpos)
                omega
              obtain ⟨rRec, hrRec, hnzRec⟩ := hexRec
              let recompWeights (idx : Nat) : E4 :=
                let k' := idx % 64
                let ring := idx / 64
                if ring < sData then eqE4 rRec (ring * 64 + k')
                else if ring < 16 * sData then
                  -(((2 : E4) ^ ((ring - sData) % 15)) * eqE4 rRec (((ring - sData) / 15) * 64 + k'))
                else 0
              let recompConst : E4 :=
                -(16384 : E4) * ((List.finRange sData).map fun i =>
                  ((List.finRange 64).map fun k' => eqE4 rRec (i.val * 64 + k'.val)).sum).sum
              have hquad := quad_sumcheck_forces_inner S hnd nVarsCur (by omega)
                recompConst (recompCur rRec) recompWeights (ringTableToCubeE4 (digitsToR60 W_cur))
                (fun rBit hrB => hRecCur rRec hrRec rBit hrB)
              -- Relate `Spliff.inner nVarsCur recompWeights (ringTableToCubeE4 W_cur) - recompConst` to `Spliff.mle recDefect rRec`
              let rwRing : Fin (m * rBlk) → Fin 64 → E4 := fun i k' => recompWeights (i.val * 64 + k'.val)
              have hrwEq : Spliff.inner nVarsCur recompWeights (ringTableToCubeE4 (digitsToR60 W_cur)) =
                  Spliff.inner nVarsCur (cubeWeightsOfRing rwRing) (ringTableToCubeE4 (digitsToR60 W_cur)) := by
                unfold Spliff.inner
                have aux : ∀ N, Spliff.total N (fun idx => recompWeights idx * ringTableToCubeE4 (digitsToR60 W_cur) idx) =
                    Spliff.total N (fun idx => cubeWeightsOfRing rwRing idx * ringTableToCubeE4 (digitsToR60 W_cur) idx) := by
                  intro N; induction N with
                  | zero => rfl
                  | succ N ih =>
                    rw [Spliff.total, Spliff.total, ih]
                    unfold cubeWeightsOfRing ringTableToCubeE4
                    by_cases hlt : N / 64 < m * rBlk
                    · simp only [hlt, ↓reduceDIte]
                      dsimp only [rwRing]
                      rw [show (N / 64) * 64 + N % 64 = N by omega]
                    · simp only [hlt, ↓reduceDIte, Semiring.mul_zero]
                exact aux (2 ^ nVarsCur)
              rw [hrwEq, inner_cubeWeightsOfRing rwRing (digitsToR60 W_cur) hLayout.2] at hquad
              -- Regroup `sData` data rings + `15 * sData` bit rings into `Spliff.mle recDefect rRec`
              have hmleSplit :
                  ((List.finRange (m * rBlk)).map fun i =>
                    ((List.finRange 64).map fun k' => rwRing i k' * embedF4 (digitsToR60 W_cur i k')).sum).sum -
                  recompConst = Spliff.mle recDefect rRec := by
                rw [mle_eq_total_eqBasis, tuples_len_eq hrRec]
                -- Group `(m * rBlk) = 16 * sData` into `dIdx < sData` (`1` data ring + `15` bit rings per `dIdx`)
                have htrimRec : ∀ N : Nat, sData * 64 ≤ N →
                    Spliff.total N (fun u => eqE4 rRec u * recDefect u) =
                    Spliff.total (sData * 64) (fun u => eqE4 rRec u * recDefect u) := by
                  intro N hle; induction N with
                  | zero => have h0 : sData * 64 = 0 := by omega; rw [h0]
                  | succ N ih =>
                    by_cases hEq : sData * 64 = N + 1
                    · rw [hEq]
                    · have hleN : sData * 64 ≤ N := by omega
                      have hge : ¬ (N / 64 < sData) := by omega
                      rw [Spliff.total, ih hleN]; dsimp only [recDefect]
                      simp only [hge, ↓reduceDIte, Semiring.mul_zero]; grind only
                rw [htrimRec (2 ^ nVarsCur) (by omega)]
                -- Convert both sides to sums over `(dIdx : Fin sData, k' : Fin 64)`!
                have hrecSum :
                    Spliff.total (sData * 64) (fun u => eqE4 rRec u * recDefect u) =
                    ((List.finRange sData).map fun d =>
                      ((List.finRange 64).map fun k' =>
                        eqE4 rRec (d.val * 64 + k'.val) * embedF4 (digitsToR60 W_cur ⟨d.val, by omega⟩ k') -
                        (-(16384 : E4) * eqE4 rRec (d.val * 64 + k'.val) +
                         ((List.finRange 15).map fun b =>
                           (((2 : E4) ^ b.val) * eqE4 rRec (d.val * 64 + k'.val)) *
                             embedF4 (digitsToR60 W_cur ⟨sData + 15 * d.val + b.val, by have := b.isLt; omega⟩ k')).sum)).sum).sum := by
                  rw [total_mul_chunk sData 64, finRange_map_sum_eq_total sData]
                  have hdCongr : ∀ M : Nat, M ≤ sData →
                      Spliff.total M (fun d => Spliff.total 64 (fun k' =>
                        eqE4 rRec (d * 64 + k') * recDefect (d * 64 + k'))) =
                      Spliff.total M (fun d =>
                        if hd : d < sData then
                          ((List.finRange 64).map fun k' =>
                            eqE4 rRec ((⟨d, hd⟩ : Fin sData).val * 64 + k'.val) *
                              embedF4 (digitsToR60 W_cur ⟨(⟨d, hd⟩ : Fin sData).val, by omega⟩ k') -
                            (-(16384 : E4) * eqE4 rRec ((⟨d, hd⟩ : Fin sData).val * 64 + k'.val) +
                             ((List.finRange 15).map fun b =>
                               (((2 : E4) ^ b.val) * eqE4 rRec ((⟨d, hd⟩ : Fin sData).val * 64 + k'.val)) *
                                 embedF4 (digitsToR60 W_cur ⟨sData + 15 * (⟨d, hd⟩ : Fin sData).val + b.val,
                                   by have := b.isLt; omega⟩ k')).sum)).sum
                        else 0) := by
                    intro M hM; induction M with
                    | zero => rfl
                    | succ M ihM =>
                      rw [Spliff.total, Spliff.total, ihM (by omega)]
                      congr 1
                      have hd : M < sData := hM
                      simp only [hd, ↓reduceDIte]
                      rw [finRange_map_sum_eq_total 64]
                      have hkCongr : ∀ c : Nat, c ≤ 64 →
                          Spliff.total c (fun k' =>
                            eqE4 rRec (M * 64 + k') * recDefect (M * 64 + k')) =
                          Spliff.total c (fun k' =>
                            if hk : k' < 64 then
                              let kk : Fin 64 := ⟨k', hk⟩
                              eqE4 rRec (M * 64 + kk.val) * embedF4 (digitsToR60 W_cur ⟨M, by omega⟩ kk) -
                              (-(16384 : E4) * eqE4 rRec (M * 64 + kk.val) +
                               ((List.finRange 15).map fun b =>
                                 (((2 : E4) ^ b.val) * eqE4 rRec (M * 64 + kk.val)) *
                                   embedF4 (digitsToR60 W_cur ⟨sData + 15 * M + b.val,
                                     by have := b.isLt; omega⟩ kk)).sum)
                            else 0) := by
                        intro c hc; induction c with
                        | zero => rfl
                        | succ c ihc =>
                          rw [Spliff.total, Spliff.total, ihc (by omega)]
                          congr 1
                          have hcLt : c < 64 := hc
                          have hdiv : (M * 64 + c) / 64 = M := by omega
                          have hmod : (M * 64 + c) % 64 = c := by omega
                          have hkFin : (⟨(M * 64 + c) % 64, Nat.mod_lt _ (by decide)⟩ : Fin 64) = ⟨c, hcLt⟩ :=
                            Fin.ext hmod
                          dsimp only [recDefect]
                          simp only [hcLt, hdiv, hd, ↓reduceDIte, hkFin]
                          have hdist : ∀ (e : E4) (l : List (Fin 15)),
                              e * (l.map fun b => ((2 : E4) ^ b.val) *
                                embedF4 (digitsToR60 W_cur ⟨sData + 15 * M + b.val, by have := b.isLt; omega⟩ ⟨c, hcLt⟩)).sum =
                              (l.map fun b => (((2 : E4) ^ b.val) * e) *
                                embedF4 (digitsToR60 W_cur ⟨sData + 15 * M + b.val, by have := b.isLt; omega⟩ ⟨c, hcLt⟩)).sum := by
                            intro e l; induction l with
                            | nil => simp [Semiring.mul_zero]
                            | cons b bs ihb => simp only [List.map_cons, List.sum_cons, ihb]; grind only
                          have hsubDist : ∀ a b c' : E4, a * (b - (c' + (List.map _ _).sum)) =
                              a * b - (c' * a + a * (List.map _ _).sum) := by intros; grind only
                          rw [hsubDist, hdist]
                      exact hkCongr 64 (Nat.le_refl 64)
                  exact hdCongr sData (Nat.le_refl sData)
                -- Now split `(List.finRange (m * rBlk))` into `[0, sData)` and `[sData, 16 * sData)` (`= 15 * sData`)
                rw [hrecSum]
                have hfinSplit : ∀ (N1 N2 : Nat) (hEq : N1 + N2 = m * rBlk) (g : Fin (m * rBlk) → E4),
                    ((List.finRange (m * rBlk)).map g).sum =
                    ((List.finRange N1).map fun i => g ⟨i.val, by omega⟩).sum +
                    ((List.finRange N2).map fun i => g ⟨N1 + i.val, by omega⟩).sum := by
                  intro N1 N2 hEq g
                  let gNat (u : Nat) : E4 := if h : u < m * rBlk then g ⟨u, h⟩ else 0
                  rw [finRange_map_sum_eq_total (m * rBlk),
                      finRange_map_sum_eq_total N1,
                      finRange_map_sum_eq_total N2]
                  change Spliff.total (m * rBlk) gNat = _
                  have h1Eq : ∀ k : Nat, k ≤ N1 →
                      Spliff.total k (fun i => if h : i < N1 then g ⟨i, by omega⟩ else 0) =
                      Spliff.total k gNat := by
                    intro k hk; induction k with
                    | zero => rfl
                    | succ k ihk =>
                      rw [Spliff.total, Spliff.total, ihk (by omega)]
                      have hk1 : k < N1 := hk
                      have hkM : k < m * rBlk := by omega
                      dsimp only [gNat]; simp only [hk1, hkM, ↓reduceDIte]
                  have h2Eq : ∀ k : Nat, k ≤ N2 →
                      Spliff.total k (fun i => if h : i < N2 then g ⟨N1 + i, by omega⟩ else 0) =
                      Spliff.total k (fun u => gNat (N1 + u)) := by
                    intro k hk; induction k with
                    | zero => rfl
                    | succ k ihk =>
                      rw [Spliff.total, Spliff.total, ihk (by omega)]
                      have hk2 : k < N2 := hk
                      have hkM : N1 + k < m * rBlk := by omega
                      dsimp only [gNat]; simp only [hk2, hkM, ↓reduceDIte]
                  rw [h1Eq N1 (Nat.le_refl N1), h2Eq N2 (Nat.le_refl N2), ← hEq]
                  have htotAdd : ∀ k : Nat, Spliff.total (N1 + k) gNat =
                      Spliff.total N1 gNat + Spliff.total k (fun u => gNat (N1 + u)) := by
                    intro k; induction k with
                    | zero => simp [Spliff.total]; grind only
                    | succ k ihk => rw [Nat.add_succ, Spliff.total, Spliff.total, ihk]; grind only
                  exact htotAdd N2
                rw [hfinSplit sData (15 * sData) (by omega)]
                -- Group `15 * sData` into `d : Fin sData` × `b : Fin 15`
                have h15Group :
                    ((List.finRange (15 * sData)).map fun rel =>
                      ((List.finRange 64).map fun k' =>
                        rwRing ⟨sData + rel.val, by omega⟩ k' *
                          embedF4 (digitsToR60 W_cur ⟨sData + rel.val, by omega⟩ k')).sum).sum =
                    ((List.finRange sData).map fun d =>
                      ((List.finRange 64).map fun k' =>
                        -((List.finRange 15).map fun b =>
                          (((2 : E4) ^ b.val) * eqE4 rRec (d.val * 64 + k'.val)) *
                            embedF4 (digitsToR60 W_cur ⟨sData + 15 * d.val + b.val, by have := b.isLt; omega⟩ k')).sum).sum).sum := by
                  let cell (rel : Nat) : E4 :=
                    if h : rel < 15 * sData then
                      ((List.finRange 64).map fun k' =>
                        rwRing ⟨sData + rel, by omega⟩ k' *
                          embedF4 (digitsToR60 W_cur ⟨sData + rel, by omega⟩ k')).sum
                    else 0
                  let rowD (d : Nat) : E4 :=
                    if hd : d < sData then
                      ((List.finRange 64).map fun k' =>
                        -((List.finRange 15).map fun b =>
                          (((2 : E4) ^ b.val) * eqE4 rRec (d * 64 + k'.val)) *
                            embedF4 (digitsToR60 W_cur ⟨sData + 15 * d + b.val, by have := b.isLt; omega⟩ k')).sum).sum
                    else 0
                  rw [finRange_map_sum_eq_total (15 * sData), finRange_map_sum_eq_total sData]
                  change Spliff.total (15 * sData) cell = Spliff.total sData rowD
                  rw [Nat.mul_comm 15 sData]
                  have hdInd : ∀ M : Nat, M ≤ sData →
                      Spliff.total (M * 15) cell = Spliff.total M rowD := by
                    intro M hM; induction M with
                    | zero => rfl
                    | succ M ihM =>
                      rw [Nat.succ_mul, Spliff.total, ← ihM (by omega)]
                      have h15Step : Spliff.total (M * 15 + 15) cell =
                          Spliff.total (M * 15) cell + rowD M := by
                        have hMlt : M < sData := hM
                        dsimp only [rowD]; simp only [hMlt, ↓reduceDIte]
                        have hfr15 : List.finRange 15 =
                            [⟨0, by decide⟩, ⟨1, by decide⟩, ⟨2, by decide⟩, ⟨3, by decide⟩, ⟨4, by decide⟩,
                             ⟨5, by decide⟩, ⟨6, by decide⟩, ⟨7, by decide⟩, ⟨8, by decide⟩, ⟨9, by decide⟩,
                             ⟨10, by decide⟩, ⟨11, by decide⟩, ⟨12, by decide⟩, ⟨13, by decide⟩, ⟨14, by decide⟩] := rfl
                        -- Swap `b < 15` and `k' < 64`
                        have hbCell (b : Fin 15) :
                            cell (M * 15 + b.val) =
                            ((List.finRange 64).map fun k' =>
                              -((((2 : E4) ^ b.val) * eqE4 rRec (M * 64 + k'.val)) *
                                embedF4 (digitsToR60 W_cur ⟨sData + 15 * M + b.val, by have := b.isLt; omega⟩ k'))).sum := by
                          have hrelLt : M * 15 + b.val < 15 * sData := by have := b.isLt; omega
                          dsimp only [cell]; simp only [hrelLt, ↓reduceDIte]
                          apply congrArg List.sum; apply List.map_congr_left
                          intro k' _
                          have hringDiv : ((sData + (M * 15 + b.val)) * 64 + k'.val) / 64 = sData + (M * 15 + b.val) := by
                            have := k'.isLt; omega
                          have hringMod : ((sData + (M * 15 + b.val)) * 64 + k'.val) % 64 = k'.val := by
                            have := k'.isLt; omega
                          have hgeS : ¬ (sData + (M * 15 + b.val) < sData) := by omega
                          have hlt16 : sData + (M * 15 + b.val) < 16 * sData := by have := b.isLt; omega
                          have hsubS : (sData + (M * 15 + b.val)) - sData = M * 15 + b.val := by omega
                          have hbDiv : (M * 15 + b.val) / 15 = M := by have := b.isLt; omega
                          have hbMod : (M * 15 + b.val) % 15 = b.val := by have := b.isLt; omega
                          have hidxEq : (⟨sData + (M * 15 + b.val), by omega⟩ : Fin (m * rBlk)) =
                              ⟨sData + 15 * M + b.val, by have := b.isLt; omega⟩ := by
                            apply Fin.ext; dsimp only; omega
                          dsimp only [rwRing, recompWeights]
                          simp only [hringDiv, hringMod, hgeS, hlt16, hsubS, hbDiv, hbMod, ↓reduceIte, hidxEq]
                          grind only
                        have hsum64Add : ∀ (f g : Fin 64 → E4),
                            ((List.finRange 64).map f).sum + ((List.finRange 64).map g).sum =
                            ((List.finRange 64).map fun k' => f k' + g k').sum := by
                          intro f g
                          have aux : ∀ l : List (Fin 64), (l.map f).sum + (l.map g).sum = (l.map fun k' => f k' + g k').sum := by
                            intro l; induction l with
                            | nil => simp [Semiring.add_zero]
                            | cons y ys ihy => simp only [List.map_cons, List.sum_cons, ← ihy]; grind only
                          exact aux _
                        simp only [Spliff.total,
                          hbCell ⟨0, by decide⟩, hbCell ⟨1, by decide⟩, hbCell ⟨2, by decide⟩,
                          hbCell ⟨3, by decide⟩, hbCell ⟨4, by decide⟩, hbCell ⟨5, by decide⟩,
                          hbCell ⟨6, by decide⟩, hbCell ⟨7, by decide⟩, hbCell ⟨8, by decide⟩,
                          hbCell ⟨9, by decide⟩, hbCell ⟨10, by decide⟩, hbCell ⟨11, by decide⟩,
                          hbCell ⟨12, by decide⟩, hbCell ⟨13, by decide⟩, hbCell ⟨14, by decide⟩,
                          hfr15, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil]
                        rw [Nat.add_assoc (Spliff.total (M * 15) cell)]
                        congr 1
                        repeat rw [← Nat.add_assoc]
                        repeat rw [hsum64Add]
                        apply congrArg List.sum; apply List.map_congr_left
                        intro k' _; grind only
                      exact h15Step
                  exact hdInd sData (Nat.le_refl sData)
                rw [h15Group]
                -- Combine the three `List.finRange sData` sums (`data + bit_part - recompConst`)
                have hdataEq :
                    ((List.finRange sData).map fun d =>
                      ((List.finRange 64).map fun k' =>
                        rwRing ⟨d.val, by omega⟩ k' * embedF4 (digitsToR60 W_cur ⟨d.val, by omega⟩ k')).sum).sum =
                    ((List.finRange sData).map fun d =>
                      ((List.finRange 64).map fun k' =>
                        eqE4 rRec (d.val * 64 + k'.val) * embedF4 (digitsToR60 W_cur ⟨d.val, by omega⟩ k')).sum).sum := by
                  apply congrArg List.sum; apply List.map_congr_left; intro d _
                  apply congrArg List.sum; apply List.map_congr_left; intro k' _
                  have hdiv : (d.val * 64 + k'.val) / 64 = d.val := by have := k'.isLt; omega
                  have hmod : (d.val * 64 + k'.val) % 64 = k'.val := by have := k'.isLt; omega
                  dsimp only [rwRing, recompWeights]
                  simp [hdiv, hmod, d.isLt]
                rw [hdataEq]
                dsimp only [recompConst]
                have hcomb3 : ∀ {α : Type} (l : List α) (a b c : α → E4),
                    (l.map a).sum + (l.map b).sum - (-(16384 : E4) * (l.map c).sum) =
                    (l.map fun x => a x + b x - (-(16384 : E4) * c x)).sum := by
                  intro α l a b c; induction l with
                  | nil => simp [Semiring.mul_zero]; grind only
                  | cons y ys ihy =>
                    simp only [List.map_cons, List.sum_cons]
                    have := ihy
                    grind only
                rw [hcomb3]
                apply congrArg List.sum; apply List.map_congr_left; intro d _
                rw [hcomb3]
                apply congrArg List.sum; apply List.map_congr_left; intro k' _
                grind only
              have hmle0 : Spliff.mle recDefect rRec = 0 := by
                rw [← hmleSplit, ← hquad]; grind only
              exact hnzRec hmle0
            intro dIdx hd k
            let u := dIdx * 64 + k.val
            have huPow : u < 2 ^ nVarsCur := by
              have : (dIdx + 1) * 64 ≤ (m * rBlk) * 64 := Nat.mul_le_mul_right 64 (by omega)
              have hk := k.isLt
              exact Nat.lt_of_lt_of_le (by dsimp only [u]; omega) hLayout.2
            have hu0 := hrecAll0 u huPow
            have hdiv : u / 64 = dIdx := by dsimp only [u]; have := k.isLt; omega
            have hmod : u % 64 = k.val := by dsimp only [u]; have := k.isLt; omega
            have hkFin : (⟨u % 64, Nat.mod_lt _ (by decide)⟩ : Fin 64) = k := Fin.ext hmod
            dsimp only [recDefect] at hu0
            simp only [hdiv, hd, ↓reduceDIte, hkFin] at hu0
            -- Convert `E4` equality into `F` equality, then lift via `centeredF60_intToFq`!
            obtain ⟨_, hAdd, hNeg, hMul⟩ := paper% intToFq_hom P60
            have hrhsF :
                -(16384 : E4) + ((List.finRange 15).map fun b =>
                  ((2 : E4) ^ b.val) *
                    embedF4 (digitsToR60 W_cur ⟨sData + 15 * dIdx + b.val, by have := b.isLt; omega⟩ k)).sum =
                embedF4 (paper% intToFq P60 (digit15OfBitsInt fun b =>
                  W_cur ⟨sData + 15 * dIdx + b.val, by have := b.isLt; omega⟩ k)) := by
              unfold digit15OfBitsInt
              rw [hAdd, hNeg, embedF4_add, embedF4_neg]
              congr 1
              · decide +kernel
              · have aux : ∀ l : List (Fin 15),
                    (l.map fun b => ((2 : E4) ^ b.val) *
                      embedF4 (digitsToR60 W_cur ⟨sData + 15 * dIdx + b.val, by have := b.isLt; omega⟩ k)).sum =
                    embedF4 (paper% intToFq P60 ((l.map fun b =>
                      ((2 ^ b.val : Nat) : Int) * W_cur ⟨sData + 15 * dIdx + b.val, by have := b.isLt; omega⟩ k).sum)) := by
                  intro l; induction l with
                  | nil => simp only [List.map_nil, List.sum_nil]; decide +kernel
                  | cons b bs ihb =>
                    simp only [List.map_cons, List.sum_cons, ihb, hAdd, hMul, embedF4_add, embedF4_mul]
                    congr 2
                    have hpow : ∀ n : Nat, (2 : E4) ^ n = embedF4 (paper% intToFq P60 ((2 ^ n : Nat) : Int)) := by
                      intro n; induction n with
                      | zero => decide +kernel
                      | succ n ihn =>
                        rw [Nat.pow_succ, Int.natCast_mul, hMul, embedF4_mul, ← ihn, Semiring.pow_succ]
                        congr 1; decide +kernel
                    exact hpow b.val
                exact aux (List.finRange 15)
            rw [hrhsF] at hu0
            have heqE4 : embedF4 (digitsToR60 W_cur ⟨dIdx, by omega⟩ k) =
                embedF4 (paper% intToFq P60 (digit15OfBitsInt fun b =>
                  W_cur ⟨sData + 15 * dIdx + b.val, by have := b.isLt; omega⟩ k)) := by
              grind only
            have heqF := embedF4_inj.mp heqE4
            have hLsmall : (W_cur ⟨dIdx, by omega⟩ k).natAbs ≤ P60 / 2 :=
              Nat.le_trans (hWcurPreBnd _ k) (by decide)
            have hRsmall : (digit15OfBitsInt fun b =>
                W_cur ⟨sData + 15 * dIdx + b.val, by have := b.isLt; omega⟩ k).natAbs ≤ P60 / 2 := by
              have hdb := (digit15OfBitsInt_bound _ (fun b =>
                hBitRings (sData + 15 * dIdx + b.val) (by omega) (by have := b.isLt; omega) k)).2.2
              exact Nat.le_trans hdb (by decide)
            have hc1 := centeredF60_intToFq (W_cur ⟨dIdx, by omega⟩ k) hLsmall
            have hc2 := centeredF60_intToFq (digit15OfBitsInt fun b =>
              W_cur ⟨sData + 15 * dIdx + b.val, by have := b.isLt; omega⟩ k) hRsmall
            change centeredF60 (digitsToR60 W_cur ⟨dIdx, by omega⟩ k) = _ at hc1
            rw [← hc1, heqF, hc2]
          -- Assemble `∀ idx k, (W_cur idx k).natAbs ≤ DIGIT_BOUND` (`16,384`)!
          have hWcurTight : ∀ (idx : Fin (m * rBlk)) (k : Fin 64),
              (W_cur idx k).natAbs ≤ DIGIT_BOUND := by
            intro idx k
            by_cases hd : idx.val < sData
            · have heq := hDataRings idx.val hd k
              have hfinEq : (⟨idx.val, by omega⟩ : Fin (m * rBlk)) = idx := Fin.ext rfl
              rw [hfinEq] at heq
              rw [heq]
              exact (digit15OfBitsInt_bound _ (fun b =>
                hBitRings (sData + 15 * idx.val + b.val) (by omega) (by have := b.isLt; omega) k)).2.2
            · rcases hBitRings idx.val (by omega) idx.isLt k with h0 | h1
              · have hfinEq : (⟨idx.val, idx.isLt⟩ : Fin (m * rBlk)) = idx := Fin.ext rfl
                rw [hfinEq] at h0; rw [h0]; decide
              · have hfinEq : (⟨idx.val, idx.isLt⟩ : Fin (m * rBlk)) = idx := Fin.ext rfl
                rw [hfinEq] at h1; rw [h1]; decide
          -- Step 5: Assemble `OpensWithShape` and `evalDigitsMleE4 W_cur rCurPt = valCur`!
          let T_digits : RingDigits tLen := fun idx k =>
            W_base ⟨wDigits * rBlk + idx.val, by have := idx.isLt; omega⟩ k
          have hWcurOpen : OpensWithShape vk (.blockTree m rBlk tLen hrMax hrHard planeIdx tShape) uCur W_cur := by
            refine ⟨hWcurTight, T_digits, hOpenT, ?_⟩
            intro j r
            have hsliceEq : (fun ρ : Fin rBlk => intToRq P60 64 (W_cur ⟨j.val * rBlk + ρ.val, by
                have hj := j.isLt; have hρ := ρ.isLt
                have : (j.val + 1) * rBlk ≤ m * rBlk := Nat.mul_le_mul_right rBlk hj
                rw [Nat.succ_mul] at this; omega⟩)) = digitsToR60 (xBlk j) := by
              funext ρ
              have hdiv : (j.val * rBlk + ρ.val) / rBlk = j.val := by
                rw [Nat.add_comm, Nat.add_mul_div_right _ _ hrPos, Nat.div_eq_of_lt ρ.isLt, Nat.zero_add]
              have hmod : (j.val * rBlk + ρ.val) % rBlk = ρ.val := by
                rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt ρ.isLt]
              dsimp only [W_cur, digitsToR60]
              have hjF : (⟨(j.val * rBlk + ρ.val) / rBlk, _⟩ : Fin m) = j := Fin.ext hdiv
              have hρF : (⟨(j.val * rBlk + ρ.val) % rBlk, _⟩ : Fin rBlk) = ρ := Fin.ext hmod
              rw [hjF, hρF]
            rw [hsliceEq, hxBlkCommit j r, hTanchorDecomp j r]
          have hWcurEval : evalDigitsMleE4 (digitsToR60 W_cur) rCurPt = valCur := by
            -- Extract `(Eq-Eval): evalBlockPartialsE4 rCol rCoeff Z_anchor = valCur` from `verifyPcsLayer = true`
            have hv0 := (hVerBase eta0 heta0 u0 hu0 0 h0S rNext0 hrNext0)
            obtain ⟨hmE, hrE, hsDE, hwE, hsNE, hnVE, hTE, hZE, _, _, _, _, _, _, _, hvL⟩ := hv0
            unfold verifyPcsLayer at hvL
            simp only [Bool.and_eq_true, decide_eq_true_eq] at hvL
            have hEvalPart : evalBlockPartialsE4 rCol rCoeff Z_anchor = valCur := by
              have h1 := hvL.2.1.2
              rw [hZE] at h1
              exact h1
            rw [← hEvalPart]
            -- Factor `rCurPt = rCoeff ++ rRow ++ rCol` via `eqBasis_append`!
            have hrSplit1 : rCoeff ++ (rRow ++ rCol) = rCurPt := by
              dsimp only [rCoeff, rRow, rCol]
              rw [List.take_append_drop, List.take_append_drop]
            have hlenC : rCoeff.length = 6 := by
              dsimp only [rCoeff]; rw [List.length_take_of_le hrCurShape.1]
            have hlenR : rRow.length = logR := by
              dsimp only [rRow, logR]
              rw [List.length_take_of_le (by rw [List.length_drop]; omega)]
            have hlenCol : rCol.length = (rCurPt.length - 6) - logR := by
              dsimp only [rCol, logR]; rw [List.length_drop, List.length_drop]
            have hCurCube : (m * rBlk) * 64 ≤ 2 ^ rCurPt.length := by
              have hmPow : m ≤ 2 ^ rCol.length := by rw [hlenCol]; exact hrCurShape.2.2
              have hrEq : rBlk = 2 ^ rRow.length := by rw [hlenR, hrCurShape.2.1]
              have h64Eq : 64 = 2 ^ rCoeff.length := by rw [hlenC]; decide
              have hlenSum : rCurPt.length = rCol.length + rRow.length + rCoeff.length := by
                rw [← hrSplit1, List.length_append, List.length_append]; omega
              rw [hrEq, h64Eq, hlenSum, Nat.pow_add, Nat.pow_add]
              exact Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _ hmPow)
            unfold evalDigitsMleE4
            rw [mle_eq_total_eqBasis]
            have hcube : Spliff.total (2 ^ rCurPt.length)
                (fun idx => eqE4 rCurPt idx * ringTableToCubeE4 (digitsToR60 W_cur) idx) =
              Spliff.inner rCurPt.length
                (cubeWeightsOfRing (sNext := m * rBlk) (fun i k => eqE4 rCurPt (i.val * 64 + k.val)))
                (ringTableToCubeE4 (digitsToR60 W_cur)) := by
              unfold Spliff.inner
              have aux : ∀ N, Spliff.total N (fun idx => eqE4 rCurPt idx * ringTableToCubeE4 (digitsToR60 W_cur) idx) =
                  Spliff.total N (fun idx =>
                    cubeWeightsOfRing (sNext := m * rBlk) (fun i k => eqE4 rCurPt (i.val * 64 + k.val)) idx *
                      ringTableToCubeE4 (digitsToR60 W_cur) idx) := by
                intro N; induction N with
                | zero => rfl
                | succ N ih =>
                  rw [Spliff.total, Spliff.total, ih]
                  unfold cubeWeightsOfRing ringTableToCubeE4
                  by_cases hlt : N / 64 < m * rBlk
                  · simp only [hlt, ↓reduceDIte]
                    rw [show (N / 64) * 64 + N % 64 = N by omega]
                  · simp only [hlt, ↓reduceDIte, Semiring.mul_zero]
              exact aux (2 ^ rCurPt.length)
            rw [hcube, inner_cubeWeightsOfRing _ _ hCurCube]
            -- Factor `i < m * rBlk` into `j : Fin m` and `ρ : Fin rBlk`
            unfold evalBlockPartialsE4
            have hblockFactor :
                ((List.finRange (m * rBlk)).map fun i =>
                  ((List.finRange 64).map fun k =>
                    eqE4 rCurPt (i.val * 64 + k.val) * embedF4 (digitsToR60 W_cur i k)).sum).sum =
                ((List.finRange m).map fun j =>
                  eqE4 rCol j.val *
                    ((List.finRange 64).map fun k =>
                      eqE4 rCoeff k.val *
                        ((List.finRange rBlk).map fun ρ =>
                          eqE4 rRow ρ.val * embedF4 (digitsToR60 (xBlk j) ρ k)).sum).sum).sum := by
              let fFlat (u : Nat) : E4 :=
                if h : u < m * rBlk then
                  ((List.finRange 64).map fun k =>
                    eqE4 rCurPt (u * 64 + k.val) * embedF4 (digitsToR60 W_cur ⟨u, h⟩ k)).sum
                else 0
              let fBlock (jNat : Nat) : E4 :=
                if hj : jNat < m then
                  eqE4 rCol jNat *
                    ((List.finRange 64).map fun k =>
                      eqE4 rCoeff k.val *
                        ((List.finRange rBlk).map fun ρ =>
                          eqE4 rRow ρ.val * embedF4 (digitsToR60 (xBlk ⟨jNat, hj⟩) ρ k)).sum).sum
                else 0
              rw [finRange_map_sum_eq_total (m * rBlk), finRange_map_sum_eq_total m]
              change Spliff.total (m * rBlk) fFlat = Spliff.total m fBlock
              have hmInd : ∀ J : Nat, J ≤ m →
                  Spliff.total (J * rBlk) fFlat = Spliff.total J fBlock := by
                intro J hJ; induction J with
                | zero => rfl
                | succ J ihJ =>
                  rw [Nat.succ_mul, Spliff.total, ← ihJ (by omega)]
                  have hJlt : J < m := hJ
                  have hchunk : ∀ c : Nat, (hc : c ≤ rBlk) →
                      Spliff.total (J * rBlk + c) fFlat =
                      Spliff.total (J * rBlk) fFlat +
                      Spliff.total c (fun ρ =>
                        if hρ : ρ < rBlk then
                          ((List.finRange 64).map fun k =>
                            (eqE4 rCol J * eqE4 rCoeff k.val * eqE4 rRow ρ) *
                              embedF4 (digitsToR60 (xBlk ⟨J, hJlt⟩) ⟨ρ, hρ⟩ k)).sum
                        else 0) := by
                    intro c hc; induction c with
                    | zero => simp [Spliff.total]; grind only
                    | succ c ihc =>
                      have hcLt : c < rBlk := hc
                      rw [show J * rBlk + (c + 1) = (J * rBlk + c) + 1 by omega,
                          Spliff.total, Spliff.total, ihc (by omega)]
                      have huLt : J * rBlk + c < m * rBlk := by
                        have : (J + 1) * rBlk ≤ m * rBlk := Nat.mul_le_mul_right rBlk hJlt
                        rw [Nat.succ_mul] at this; omega
                      dsimp only [fFlat]
                      simp only [huLt, hcLt, ↓reduceDIte]
                      have hcellEq :
                          ((List.finRange 64).map fun k =>
                            eqE4 rCurPt ((J * rBlk + c) * 64 + k.val) *
                              embedF4 (digitsToR60 W_cur ⟨J * rBlk + c, huLt⟩ k)).sum =
                          ((List.finRange 64).map fun k =>
                            (eqE4 rCol J * eqE4 rCoeff k.val * eqE4 rRow c) *
                              embedF4 (digitsToR60 (xBlk ⟨J, hJlt⟩) ⟨c, hcLt⟩ k)).sum := by
                        apply congrArg List.sum; apply List.map_congr_left
                        intro k _
                        have heqFac : eqE4 rCurPt ((J * rBlk + c) * 64 + k.val) =
                            eqE4 rCol J * eqE4 rCoeff k.val * eqE4 rRow c := by
                          rw [← hrSplit1]
                          have h2c : 2 ^ rCoeff.length = 64 := by rw [hlenC]; decide
                          have h2r : 2 ^ rRow.length = rBlk := by rw [hlenR, hrCurShape.2.1]
                          have hkPow : k.val < 2 ^ rCoeff.length := by rw [h2c]; exact k.isLt
                          have hcPow : c < 2 ^ rRow.length := by rw [h2r]; exact hcLt
                          have h1 := eqBasis_append rCoeff (rRow ++ rCol) (J * rBlk + c) k.val hkPow
                          rw [h2c] at h1
                          have h2 := eqBasis_append rRow rCol J c hcPow
                          rw [h2r] at h2
                          change eqBasis (rCoeff ++ (rRow ++ rCol)) ((J * rBlk + c) * 64 + k.val) =
                            eqBasis rCol J * eqBasis rCoeff k.val * eqBasis rRow c
                          rw [h1, h2]
                          grind only
                        have hdivJ : (J * rBlk + c) / rBlk = J := by
                          rw [Nat.add_comm, Nat.add_mul_div_right _ _ hrPos, Nat.div_eq_of_lt hcLt, Nat.zero_add]
                        have hmodC : (J * rBlk + c) % rBlk = c := by
                          rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hcLt]
                        have hwEq : digitsToR60 W_cur ⟨J * rBlk + c, huLt⟩ k =
                            digitsToR60 (xBlk ⟨J, hJlt⟩) ⟨c, hcLt⟩ k := by
                          dsimp only [W_cur, digitsToR60]
                          have hjF : (⟨(J * rBlk + c) / rBlk, _⟩ : Fin m) = ⟨J, hJlt⟩ := Fin.ext hdivJ
                          have hcF : (⟨(J * rBlk + c) % rBlk, _⟩ : Fin rBlk) = ⟨c, hcLt⟩ := Fin.ext hmodC
                          rw [hjF, hcF]
                        rw [heqFac, hwEq]
                      rw [hcellEq]; grind only
                  rw [hchunk rBlk (Nat.le_refl rBlk)]
                  congr 1
                  dsimp only [fBlock]; simp only [hJlt, ↓reduceDIte]
                  have hfinR :
                      Spliff.total rBlk (fun ρ =>
                        if hρ : ρ < rBlk then
                          ((List.finRange 64).map fun k =>
                            (eqE4 rCol J * eqE4 rCoeff k.val * eqE4 rRow ρ) *
                              embedF4 (digitsToR60 (xBlk ⟨J, hJlt⟩) ⟨ρ, hρ⟩ k)).sum
                        else 0) =
                      ((List.finRange rBlk).map fun ρ =>
                        ((List.finRange 64).map fun k =>
                          (eqE4 rCol J * eqE4 rCoeff k.val * eqE4 rRow ρ.val) *
                            embedF4 (digitsToR60 (xBlk ⟨J, hJlt⟩) ρ k)).sum).sum := by
                    rw [finRange_map_sum_eq_total rBlk]
                    rfl
                  rw [hfinR]
                  -- Swap `ρ : Fin rBlk` and `k : Fin 64` and factor `eqE4 rCol J * eqE4 rCoeff k`
                  have hsw : ∀ (l1 : List (Fin rBlk)) (l2 : List (Fin 64)) (g : Fin rBlk → Fin 64 → E4),
                      (l1.map fun ρ => (l2.map fun k => g ρ k).sum).sum =
                      (l2.map fun k => (l1.map fun ρ => g ρ k).sum).sum := by
                    intro l1 l2 g; induction l1 with
                    | nil =>
                      have hz : ∀ l : List (Fin 64), (l.map fun _ => (0 : E4)).sum = 0 := by
                        intro l; induction l with
                        | nil => rfl
                        | cons _ _ ih2 => simp only [List.map_cons, List.sum_cons, ih2]; grind only
                      simp [hz l2]
                    | cons x xs ihx =>
                      have hadd : ∀ l : List (Fin 64),
                          (l.map fun k => g x k + (xs.map fun x' => g x' k).sum).sum =
                          (l.map fun k => g x k).sum + (l.map fun k => (xs.map fun x' => g x' k).sum).sum := by
                        intro l; induction l with
                        | nil => simp [Semiring.add_zero]
                        | cons y ys ihy => simp only [List.map_cons, List.sum_cons, ihy]; grind only
                      simp only [List.map_cons, List.sum_cons, ihx, ← hadd]
                  rw [hsw]
                  have hpull : ∀ {α : Type} (c : E4) (l : List α) (f : α → E4),
                      c * (l.map f).sum = (l.map fun x => c * f x).sum := by
                    intro α c l f; induction l with
                    | nil => simp [Semiring.mul_zero]
                    | cons y ys ihy => simp only [List.map_cons, List.sum_cons, ihy]; grind only
                  rw [hpull (eqE4 rCol J)]
                  apply congrArg List.sum; apply List.map_congr_left
                  intro k _
                  rw [hpull (eqE4 rCoeff k.val), hpull (eqE4 rCol J)]
                  apply congrArg List.sum; apply List.map_congr_left
                  intro ρ _; grind only
              exact hmInd m (Nat.le_refl m)
            rw [hblockFactor]
            apply congrArg List.sum; apply List.map_congr_left
            intro j _
            congr 1
            apply congrArg List.sum; apply List.map_congr_left
            intro k _
            rw [hxBlkFold j k]
          exact .inl ⟨⟨W_cur, hWcurTight, hWcurOpen, hWcurEval⟩⟩
        · obtain ⟨col⟩ := hcolInner
          exact .inr ⟨ofInner col⟩
    · exact .inr hColBase

/-- **Bottom-Up Witness-Extended Knowledge Soundness (`pcs_bottom_up_aok_extraction`)**:
Starting **solely** from `VerifiedDelegatedPcsTree` (`verifyPcsLayer = true` at internal hops and
`verifyTerminalUseHint = true` at leaves, with **ZERO** `Short W_h` assumptions at intermediate
layers!), proves by constructive backward induction from leaf `L` up to root `0` that EITHER:
(a) there exists an extracted witness `W_0` opening `u_0` (`OpensWithShape vk shape u0 W_0`) with
    **exact bounded signed digits (`∀ i k, (W_0 i k).natAbs ≤ 2^{14}`)** whose multilinear
    evaluation at `r0Pt` equals `val0`, OR
(b) the extractor outputs an explicit **non-zero short Module-SIS collision** with
    `A_key · v ≡ 0 (mod P60)` and **`2 * ‖v‖_∞ < P60`** bounded by `BETA_PCS_HARD_SQ`
    (`BKZ ≥ 493 ≥ 484` at `PCS_RANK_V03 = 20` and `wDigits ≤ 2`)! -/
theorem pcs_bottom_up_aok_extraction (vk : PcsVk) :
    ∀ {L s0 : Nat} {shape : PcsTreeShape vk s0}
      {u0 : Power2RoundRoot vk.pcsRank} {r0Pt : List E4} {val0 : E4},
      VerifiedDelegatedPcsTree vk L shape u0 r0Pt val0 →
      Nonempty (ExtractedPcsOpening vk shape u0 r0Pt val0) ∨
      Nonempty (PcsShortMsisCollision vk)
  | 0, _, _, uLeaf, rLeafPt, valLeaf,
    .leaf hsMax hsHard _ _ _ S nVars T1_anchor rangeStrat linStrat tr1 tr2 hLeaf =>
    pcs_leaf_use_hint_aok_extraction vk hsMax hsHard uLeaf rLeafPt valLeaf S nVars T1_anchor
      rangeStrat linStrat tr1 tr2 hLeaf
  | L + 1, _, _, uCur, rCurPt, valCur,
    .hop (m := m) (rBlk := rBlk) (sData := sData) (tLen := tLen) (wDigits := wDigits)
      (sNext := sNext) (nVarsCur := nVarsCur) (nVarsNext := nVarsNext)
      hrMax hrHard planeIdx tShape nextShape _ _ _ S hnd hS h0S h1S hwDig hm hLayout hNextFit hrCurShape
      T_anchor Z_anchor cBase uNextBase uNextStep
      linBase layBase childBase linStep layStep childStep hVerBase hVerStep
      rangeCur recompCur hPreRangeAndTree =>
    pcs_single_hop_aok_extraction vk PcsShortMsisCollision.inner
      hrMax hrHard planeIdx tShape nextShape uCur rCurPt valCur S hnd
      (Nat.lt_of_le_of_lt (Nat.mul_le_mul_left 3 (Nat.le_max_left _ _)) hS)
      (Nat.lt_of_le_of_lt (Nat.le_trans (Nat.mul_le_mul_right _ (by decide : 2 ≤ 3))
        (Nat.mul_le_mul_left 3 (Nat.le_max_right _ _))) hS)
      h0S h1S hwDig hm hLayout hNextFit hrCurShape
      T_anchor Z_anchor cBase uNextBase uNextStep
      linBase layBase
      (fun eta _ u _ γ _ rNext _ => pcs_bottom_up_aok_extraction vk (childBase eta u γ rNext))
      linStep layStep
      (fun j eta _ u _ γ _ rNext _ => pcs_bottom_up_aok_extraction vk (childStep j eta u γ rNext))
      hVerBase hVerStep rangeCur recompCur hPreRangeAndTree

/-! ## Section 6: Constructive Falsifiability Teeth (`unbounded_pcs_layer4_forgery_witness` & Tooth 14) -/

/-- Standard basis vector `e_j` over `F = Fin P60`. -/
def basisVecF {N : Nat} (j : Fin N) : Fin N → F :=
  fun i => if i = j then 1 else 0

/-- Linear combination `∑_{j < N} x_j • B_j` in `Fin M → F`. -/
def linCombF {N M : Nat} (x : Fin N → F) (B : Fin N → Fin M → F) : Fin M → F :=
  fun m => (List.finRange N).foldr (fun j acc => x j * B j m + acc) 0

private theorem linCombF_add {N M : Nat} (x y : Fin N → F) (B : Fin N → Fin M → F) :
    linCombF (fun j => x j + y j) B = fun m => linCombF x B m + linCombF y B m := by
  funext m; unfold linCombF
  have aux : ∀ l : List (Fin N),
      l.foldr (fun j acc => (x j + y j) * B j m + acc) (0 : F) =
      l.foldr (fun j acc => x j * B j m + acc) (0 : F) +
      l.foldr (fun j acc => y j * B j m + acc) (0 : F) := by
    intro l; induction l with
    | nil => simp
    | cons j js ih => simp only [List.foldr_cons, ih]; grind only
  exact aux (List.finRange N)

private theorem linCombF_smul {N M : Nat} (c : F) (x : Fin N → F) (B : Fin N → Fin M → F) :
    linCombF (fun j => c * x j) B = fun m => c * linCombF x B m := by
  funext m; unfold linCombF
  have aux : ∀ l : List (Fin N),
      l.foldr (fun j acc => (c * x j) * B j m + acc) (0 : F) =
      c * l.foldr (fun j acc => x j * B j m + acc) (0 : F) := by
    intro l; induction l with
    | nil => simp [Semiring.mul_zero]
    | cons j js ih => simp only [List.foldr_cons, ih]; grind only
  exact aux (List.finRange N)

private theorem map_linCombF {N M K : Nat} (L : (Fin M → F) → (Fin K → F))
    (hadd : ∀ u w, L (fun i => u i + w i) = fun r => L u r + L w r)
    (hsmul : ∀ c u, L (fun i => c * u i) = fun r => c * L u r)
    (x : Fin N → F) (B : Fin N → Fin M → F) :
    L (linCombF x B) = linCombF x (fun j => L (B j)) := by
  have h0 : L (fun _ => 0) = fun _ => 0 := by
    have hs := hsmul 0 (fun _ => 0)
    have hz1 : (fun _ : Fin M => (0 : F) * 0) = (fun _ => 0) := funext fun _ => Semiring.zero_mul 0
    have hz2 : (fun r : Fin K => (0 : F) * L (fun _ => 0) r) = (fun _ => 0) :=
      funext fun _ => Semiring.zero_mul _
    rw [hz1, hz2] at hs; exact hs
  unfold linCombF
  have aux : ∀ l : List (Fin N),
      L (fun m => l.foldr (fun j acc => x j * B j m + acc) 0) =
      fun r => l.foldr (fun j acc => x j * L (B j) r + acc) 0 := by
    intro l; induction l with
    | nil => exact h0
    | cons j js ih =>
      simp only [List.foldr_cons]
      rw [hadd, hsmul, ih]
  exact aux (List.finRange N)

/-- **Constructive Gaussian Elimination over `𝔽_{P60}` (`exists_nonzero_kernel_linear`)**:
Every `F`-linear map `L : (Fin N → F) → (Fin K → F)` with more unknowns than equations (`K < N`)
admits an explicit non-zero kernel vector `v ≠ 0` satisfying `L v = 0`! -/
theorem exists_nonzero_kernel_linear :
    ∀ (K N : Nat), K < N →
      ∀ (L : (Fin N → F) → (Fin K → F)),
        (∀ u w, L (fun i => u i + w i) = fun r => L u r + L w r) →
        (∀ c u, L (fun i => c * u i) = fun r => c * L u r) →
        ∃ v : Fin N → F, (∃ i : Fin N, v i ≠ 0) ∧ L v = fun _ => 0
  | 0, N, hKN, L, _, _ =>
    ⟨basisVecF ⟨0, hKN⟩, ⟨⟨0, hKN⟩, by unfold basisVecF; rw [ite_eq_left rfl]; decide⟩,
      funext fun r => Fin.elim0 r⟩
  | K + 1, 0, hKN, _, _, _ => by omega
  | K + 1, N' + 1, hKN, L, hadd, hsmul => by
    have hlt : K < N' := by omega
    let lastK : Fin (K + 1) := ⟨K, Nat.lt_succ_self K⟩
    by_cases hpiv : ∃ p : Fin (N' + 1), L (basisVecF p) lastK ≠ 0
    · -- Pivot elimination on `p`: construct `N'` linearly independent vectors killing row `lastK`
      obtain ⟨p, hp⟩ := hpiv
      let invP : F := invFq P60 (L (basisVecF p) lastK)
      have hinvP : invP * L (basisVecF p) lastK = 1 :=
        (invFq_spec P60 (by decide) (by decide) lucas60.2 _ hp).1
      let skipP (j : Fin N') : Fin (N' + 1) :=
        if j.val < p.val then ⟨j.val, Nat.lt_succ_of_lt j.isLt⟩
        else ⟨j.val + 1, Nat.succ_lt_succ j.isLt⟩
      have hskipNe (j : Fin N') : skipP j ≠ p := by
        intro h
        have hv : (skipP j).val = p.val := congrArg Fin.val h
        dsimp only [skipP] at hv
        by_cases hltP : j.val < p.val
        · simp only [hltP, ↓reduceIte] at hv; omega
        · simp only [hltP, ↓reduceIte] at hv; omega
      have hskipInj (j1 j2 : Fin N') (h : skipP j1 = skipP j2) : j1 = j2 := by
        apply Fin.ext
        have hv : (skipP j1).val = (skipP j2).val := congrArg Fin.val h
        dsimp only [skipP] at hv
        by_cases h1 : j1.val < p.val <;> by_cases h2 : j2.val < p.val <;>
          simp only [h1, h2, ↓reduceIte] at hv <;> omega
      let B (j : Fin N') : Fin (N' + 1) → F :=
        fun i => basisVecF (skipP j) i + (-(L (basisVecF (skipP j)) lastK * invP)) * basisVecF p i
      have hBLast (j : Fin N') : L (B j) lastK = 0 := by
        have h1 := congrFun (hadd (basisVecF (skipP j))
          (fun i => (-(L (basisVecF (skipP j)) lastK * invP)) * basisVecF p i)) lastK
        have h2 := congrFun (hsmul (-(L (basisVecF (skipP j)) lastK * invP)) (basisVecF p)) lastK
        dsimp only [B]
        rw [h1, h2]
        have hmul : (-(L (basisVecF (skipP j)) lastK * invP)) * L (basisVecF p) lastK =
            -(L (basisVecF (skipP j)) lastK * (invP * L (basisVecF p) lastK)) := by grind only
        rw [hmul, hinvP]; grind only
      let L' (x : Fin N' → F) (r : Fin K) : F :=
        L (linCombF x B) ⟨r.val, Nat.lt_succ_of_lt r.isLt⟩
      have hL'add (x y : Fin N' → F) : L' (fun j => x j + y j) = fun r => L' x r + L' y r := by
        funext r; dsimp only [L']; rw [linCombF_add, hadd]
      have hL'smul (c : F) (x : Fin N' → F) : L' (fun j => c * x j) = fun r => c * L' x r := by
        funext r; dsimp only [L']; rw [linCombF_smul, hsmul]
      obtain ⟨x, ⟨i0, hxi0⟩, hL'0⟩ := exists_nonzero_kernel_linear K N' hlt L' hL'add hL'smul
      refine ⟨linCombF x B, ⟨skipP i0, ?_⟩, ?_⟩
      · -- Evaluate `(linCombF x B) (skipP i0) = x i0 ≠ 0`
        unfold linCombF
        have hBi (j : Fin N') : B j (skipP i0) = if j = i0 then 1 else 0 := by
          dsimp only [B, basisVecF]
          have hneP : skipP i0 ≠ p := hskipNe i0
          rw [ite_eq_right hneP, Semiring.mul_zero, Semiring.add_zero]
          by_cases hji : j = i0
          · subst hji; rw [ite_eq_left rfl, ite_eq_left rfl]
          · have hneS : skipP i0 ≠ skipP j := fun e => hji (hskipInj j i0 e.symm)
            rw [ite_eq_right hneS, ite_eq_right hji]
        have hpick : ∀ l : List (Fin N'), l.Nodup →
            l.foldr (fun j acc => x j * B j (skipP i0) + acc) (0 : F) =
            if i0 ∈ l then x i0 else 0 := by
          intro l; induction l with
          | nil => intro _; rfl
          | cons y ys ihy =>
            intro hndL
            obtain ⟨hny, hndYs⟩ := List.nodup_cons.mp hndL
            simp only [List.foldr_cons, List.mem_cons, ihy hndYs, hBi y]
            by_cases hy : y = i0
            · subst hy
              rw [ite_eq_left rfl, ite_eq_right hny, ite_eq_left (.inl rfl)]
              grind only
            · have hne : ¬ (i0 = y) := fun e => hy e.symm
              simp only [hy, hne, ↓reduceIte, false_or, Semiring.mul_zero]; grind only
        have hval : (List.finRange N').foldr (fun j acc => x j * B j (skipP i0) + acc) (0 : F) = x i0 := by
          have hp := hpick (List.finRange N') (List.nodup_finRange N')
          rwa [ite_eq_left (List.mem_finRange i0)] at hp
        rw [hval]; exact hxi0
      · funext r
        by_cases hrK : r.val < K
        · exact congrFun hL'0 ⟨r.val, hrK⟩
        · have hrLt : r.val < K + 1 := r.isLt
          have hrEq : r = lastK := Fin.ext (by dsimp only [lastK]; omega)
          subst hrEq
          rw [map_linCombF L hadd hsmul x B]
          unfold linCombF
          have hz : ∀ l : List (Fin N'), l.foldr (fun j acc => x j * L (B j) lastK + acc) (0 : F) = 0 := by
            intro l; induction l with
            | nil => rfl
            | cons y ys ihy =>
              simp only [List.foldr_cons, hBLast y, Semiring.mul_zero, ihy]; grind only
          exact hz _
    · -- All basis images vanish on `lastK`: restrict directly to the first `N'` coordinates!
      have hall0 : ∀ p : Fin (N' + 1), L (basisVecF p) lastK = 0 :=
        fun p => Classical.byContradiction fun ne => hpiv ⟨p, ne⟩
      let B (j : Fin N') : Fin (N' + 1) → F := basisVecF ⟨j.val, Nat.lt_succ_of_lt j.isLt⟩
      let L' (x : Fin N' → F) (r : Fin K) : F :=
        L (linCombF x B) ⟨r.val, Nat.lt_succ_of_lt r.isLt⟩
      have hL'add (x y : Fin N' → F) : L' (fun j => x j + y j) = fun r => L' x r + L' y r := by
        funext r; dsimp only [L']; rw [linCombF_add, hadd]
      have hL'smul (c : F) (x : Fin N' → F) : L' (fun j => c * x j) = fun r => c * L' x r := by
        funext r; dsimp only [L']; rw [linCombF_smul, hsmul]
      obtain ⟨x, ⟨i0, hxi0⟩, hL'0⟩ := exists_nonzero_kernel_linear K N' hlt L' hL'add hL'smul
      let idx0 : Fin (N' + 1) := ⟨i0.val, Nat.lt_succ_of_lt i0.isLt⟩
      refine ⟨linCombF x B, ⟨idx0, ?_⟩, ?_⟩
      · unfold linCombF
        have hBi (j : Fin N') : B j idx0 = if j = i0 then 1 else 0 := by
          dsimp only [B, basisVecF, idx0]
          by_cases hji : j = i0
          · subst hji; rw [ite_eq_left rfl, ite_eq_left rfl]
          · have hne : ¬ ((⟨i0.val, Nat.lt_succ_of_lt i0.isLt⟩ : Fin (N' + 1)) =
                ⟨j.val, Nat.lt_succ_of_lt j.isLt⟩) :=
              fun e => hji (Fin.ext (congrArg Fin.val e).symm)
            rw [ite_eq_right hne, ite_eq_right hji]
        have hpick : ∀ l : List (Fin N'), l.Nodup →
            l.foldr (fun j acc => x j * B j idx0 + acc) (0 : F) =
            if i0 ∈ l then x i0 else 0 := by
          intro l; induction l with
          | nil => intro _; rfl
          | cons y ys ihy =>
            intro hndL
            obtain ⟨hny, hndYs⟩ := List.nodup_cons.mp hndL
            simp only [List.foldr_cons, List.mem_cons, ihy hndYs, hBi y]
            by_cases hy : y = i0
            · subst hy
              rw [ite_eq_left rfl, ite_eq_right hny, ite_eq_left (.inl rfl)]
              grind only
            · have hne : ¬ (i0 = y) := fun e => hy e.symm
              simp only [hy, hne, ↓reduceIte, false_or, Semiring.mul_zero]; grind only
        have hval : (List.finRange N').foldr (fun j acc => x j * B j idx0 + acc) (0 : F) = x i0 := by
          have hp := hpick (List.finRange N') (List.nodup_finRange N')
          rwa [ite_eq_left (List.mem_finRange i0)] at hp
        rw [hval]; exact hxi0
      · funext r
        by_cases hrK : r.val < K
        · exact congrFun hL'0 ⟨r.val, hrK⟩
        · have hrLt : r.val < K + 1 := r.isLt
          have hrEq : r = lastK := Fin.ext (by dsimp only [lastK]; omega)
          subst hrEq
          rw [map_linCombF L hadd hsmul x B]
          unfold linCombF
          have hz : ∀ l : List (Fin N'), l.foldr (fun j acc => x j * L (B j) lastK + acc) (0 : F) = 0 := by
            intro l; induction l with
            | nil => rfl
            | cons y ys ihy =>
              simp only [List.foldr_cons, ihy]
              have hBy0 : L (B y) lastK = 0 := hall0 ⟨y.val, Nat.lt_succ_of_lt y.isLt⟩
              rw [hBy0, Semiring.mul_zero]; grind only
          exact hz _

/-- Bottom-up extracted norm bound at recursion depth `L` when per-layer digit-range checks
are omitted (`wDigits = 2` base-`2^{15}` weight multiplication per hop above leaf bound `B_leaf`). -/
def unboundedPcsExtractedNorm (L B_leaf : Nat) : Nat :=
  2 ^ (15 * (L - 1)) * B_leaf

/-- **Constructive Falsifiability Tooth (`unbounded_pcs_layer4_forgery_witness`, `P0-1` / `F1`)**:
Proves constructively why per-layer signed-digit range certificates (`|d| ≤ 2^{14}`) are
**cryptographically mandatory** in the delegated digit-splitting recursive PCS:
1. **Bottom-Up Norm Blowup Past `P60` at Depth `L ≥ 4`**:
   If per-layer digit-range checks are omitted (`wDigits = 2`, only terminal leaf norm
   `B_leaf ≥ 2^{28}` checked), then for EVERY recursion depth `L ≥ 4`:
   - `2^{15 * 3} * B_leaf ≤ unboundedPcsExtractedNorm L B_leaf`,
   - `P60 / 2 < unboundedPcsExtractedNorm L B_leaf`, and
   - **`P60 < 2 * unboundedPcsExtractedNorm L B_leaf`** (violating the Module-SIS `< P60`
     non-wrap guard by a factor `≥ 2^{14}` already at `L = 4`!).
2. **Constructive `𝔽_{P60}`-Linear Gaussian-Elimination Kernel Shift (`cols > rank`)**:
   For ANY `rank × cols` ring commitment matrix `A_inner` over `R_60` whenever `rank < cols`
   (including `cols = 14 > 12 = PCS_RANK_LEGACY` and `cols = 21 > 20 = PCS_RANK_V03`),
   there exists an **explicit non-zero kernel shift `v : Fin cols → R_60`** (`∃ c k, v c k ≠ 0`)
   satisfying **`∀ r : Fin rank, dotR60 (A_inner r) v = zeroRq P60 64`** AND leaving every
   block image `dotR60 (A_inner r) (W_0 + v) = dotR60 (A_inner r) W_0` invariant modulo `P60`! -/
theorem unbounded_pcs_layer4_forgery_witness
    {rank cols : Nat} (hColsGtRank : rank < cols)
    (A_inner : Fin rank → Fin cols → R60) :
    -- (1) Bottom-up norm wrap failure at every depth `L ≥ 4` and leaf bound `B_leaf ≥ 2^{28}`
    (∀ (L B_leaf : Nat), 4 ≤ L → 2 ^ 28 ≤ B_leaf →
      2 ^ (15 * 3) * B_leaf ≤ unboundedPcsExtractedNorm L B_leaf ∧
      P60 / 2 < unboundedPcsExtractedNorm L B_leaf ∧
      P60 < 2 * unboundedPcsExtractedNorm L B_leaf) ∧
    -- (2) Constructive non-zero `R_60` kernel vector `v ≠ 0` with `A_inner · v = 0` and commitment invariance
    (∃ v : Fin cols → R60,
      (∃ (c : Fin cols) (k : Fin 64), v c k ≠ 0) ∧
      (∀ r : Fin rank, dotR60 (A_inner r) v = zeroRq P60 64) ∧
      (∀ (W_0 : Fin cols → R60) (r : Fin rank),
        dotR60 (A_inner r) (fun c k => W_0 c k + v c k) = dotR60 (A_inner r) W_0)) := by
  refine ⟨?_, ?_⟩
  · intro L B_leaf hL hB
    unfold unboundedPcsExtractedNorm
    have hpow : 2 ^ (15 * 3) ≤ 2 ^ (15 * (L - 1)) :=
      Nat.pow_le_pow_right (by decide) (by omega)
    have h1 : 2 ^ (15 * 3) * B_leaf ≤ 2 ^ (15 * (L - 1)) * B_leaf :=
      Nat.mul_le_mul_right B_leaf hpow
    have h2 : 2 ^ (15 * 3) * 2 ^ 28 ≤ 2 ^ (15 * 3) * B_leaf :=
      Nat.mul_le_mul_left _ hB
    have hle : 2 ^ 73 ≤ 2 ^ (15 * (L - 1)) * B_leaf :=
      Nat.le_trans (by decide : 2 ^ 73 ≤ 2 ^ (15 * 3) * 2 ^ 28) (Nat.le_trans h2 h1)
    unfold P60
    exact ⟨h1, by omega, by omega⟩
  · -- Flatten `Fin cols → R60` to `Fin (cols * 64) → F` and invoke `exists_nonzero_kernel_linear`!
    have hDimLt : rank * 64 < cols * 64 := Nat.mul_lt_mul_of_pos_right hColsGtRank (by decide)
    let unflat (x : Fin (cols * 64) → F) : Fin cols → R60 :=
      fun c k => x ⟨c.val * 64 + k.val, by
        have hc := c.isLt; have hk := k.isLt
        have : (c.val + 1) * 64 ≤ cols * 64 := Nat.mul_le_mul_right 64 hc
        rw [Nat.succ_mul] at this; omega⟩
    let L (x : Fin (cols * 64) → F) (idx : Fin (rank * 64)) : F :=
      dotR60 (A_inner ⟨idx.val / 64,
          Nat.div_lt_of_lt_mul (Nat.lt_of_lt_of_eq idx.isLt (Nat.mul_comm _ _))⟩)
        (unflat x) ⟨idx.val % 64, Nat.mod_lt _ (by decide)⟩
    have hLadd (x y : Fin (cols * 64) → F) :
        L (fun i => x i + y i) = fun idx => L x idx + L y idx := by
      funext idx; dsimp only [L]
      have hunf : unflat (fun i => x i + y i) = fun c k => unflat x c k + unflat y c k := rfl
      rw [hunf, uprot% dotR60_add]
    have hLsmul (s : F) (x : Fin (cols * 64) → F) :
        L (fun i => s * x i) = fun idx => s * L x idx := by
      funext idx; dsimp only [L]
      let r : Fin rank := ⟨idx.val / 64,
        Nat.div_lt_of_lt_mul (Nat.lt_of_lt_of_eq idx.isLt (Nat.mul_comm _ _))⟩
      let k : Fin 64 := ⟨idx.val % 64, Nat.mod_lt _ (by decide)⟩
      change dotR60 (A_inner r) (fun c j => s * unflat x c j) k = s * dotR60 (A_inner r) (unflat x) k
      have hmulS : ∀ (a u : R60) (m : Fin 64),
          mulRq P60 64 a (fun j => s * u j) m = s * mulRq P60 64 a u m := by
        intro a u m; unfold mulRq
        have hsumS : ∀ n (g : Nat → F), sumFq P60 n (fun i => s * g i) = s * sumFq P60 n g := by
          intro n g; induction n with
          | zero => simp [sumFq, Semiring.mul_zero]
          | succ n ihn => rw [sumFq, sumFq, ihn]; grind only
        rw [← hsumS]
        apply congrArg (sumFq P60 64); funext i; dsimp only; split <;> grind only
      unfold dotR60
      have aux : ∀ l : List (Fin cols),
          l.foldr (fun col acc => mulRq P60 64 (A_inner r col) (fun j => s * unflat x col j) k + acc) 0 =
          s * l.foldr (fun col acc => mulRq P60 64 (A_inner r col) (unflat x col) k + acc) 0 := by
        intro l; induction l with
        | nil => simp [Semiring.mul_zero]
        | cons col ls ih =>
          rw [List.foldr_cons, List.foldr_cons, hmulS, ih]
          grind only
      exact aux (List.finRange cols)
    obtain ⟨x, ⟨idx0, hnz0⟩, hker0⟩ :=
      exists_nonzero_kernel_linear (rank * 64) (cols * 64) hDimLt L hLadd hLsmul
    let v : Fin cols → R60 := unflat x
    refine ⟨v, ?_, ?_, ?_⟩
    · let c0 : Fin cols := ⟨idx0.val / 64,
        Nat.div_lt_of_lt_mul (Nat.lt_of_lt_of_eq idx0.isLt (Nat.mul_comm _ _))⟩
      let k0 : Fin 64 := ⟨idx0.val % 64, Nat.mod_lt _ (by decide)⟩
      refine ⟨c0, k0, ?_⟩
      dsimp only [v, unflat, c0, k0]
      have heqIdx : (⟨(idx0.val / 64) * 64 + idx0.val % 64,
          by rw [Nat.mul_comm, Nat.div_add_mod]; exact idx0.isLt⟩ : Fin (cols * 64)) = idx0 := by
        apply Fin.ext; dsimp only; rw [Nat.mul_comm, Nat.div_add_mod]
      rwa [heqIdx]
    · intro r; funext k
      let idx : Fin (rank * 64) := ⟨r.val * 64 + k.val, by
        have hr := r.isLt; have hk := k.isLt
        have : (r.val + 1) * 64 ≤ rank * 64 := Nat.mul_le_mul_right 64 hr
        rw [Nat.succ_mul] at this; omega⟩
      have h0 := congrFun hker0 idx
      dsimp only [L, idx] at h0
      have hdiv : (r.val * 64 + k.val) / 64 = r.val := by have := k.isLt; omega
      have hmod : (r.val * 64 + k.val) % 64 = k.val := by have := k.isLt; omega
      have hrF : (⟨(r.val * 64 + k.val) / 64, _⟩ : Fin rank) = r := Fin.ext hdiv
      have hkF : (⟨(r.val * 64 + k.val) % 64, _⟩ : Fin 64) = k := Fin.ext hmod
      rw [hrF, hkF] at h0
      exact h0
    · intro W_0 r
      have hkerR : dotR60 (A_inner r) v = zeroRq P60 64 := by
        funext k
        let idx : Fin (rank * 64) := ⟨r.val * 64 + k.val, by
          have hr := r.isLt; have hk := k.isLt
          have : (r.val + 1) * 64 ≤ rank * 64 := Nat.mul_le_mul_right 64 hr
          rw [Nat.succ_mul] at this; omega⟩
        have h0 := congrFun hker0 idx
        dsimp only [L, idx] at h0
        have hdiv : (r.val * 64 + k.val) / 64 = r.val := by have := k.isLt; omega
        have hmod : (r.val * 64 + k.val) % 64 = k.val := by have := k.isLt; omega
        have hrF : (⟨(r.val * 64 + k.val) / 64, _⟩ : Fin rank) = r := Fin.ext hdiv
        have hkF : (⟨(r.val * 64 + k.val) % 64, _⟩ : Fin 64) = k := Fin.ext hmod
        rw [hrF, hkF] at h0
        exact h0
      rw [uprot% dotR60_add, hkerR]
      funext k; unfold zeroRq; grind only

/-- **Constructive Falsifiability Tooth 14 (`two_col_hop_three_fork_nowrap_blowup`)**:
Proves constructively why stacking a 2-column ring hop (`hop.rs`, `columns ∈ {2, 4, 6}`,
`cOp = 160`, `+4` Rice bump `k ∈ {29, 30}`) above a 2-fork ring Schnorr opening overflows `P60`,
motivating 1-column terminal closure (`columns ∈ {1, 3, 5}`, `k ∈ {24, 25, 26}`):
1. **3-Fork `cOp^2` Blowup Over `P60`**:
   Cross-multiplying two terminal challenge differences (`‖δ‖_op ≤ 2 · 160 = 320`) across 3 hop
   forks (`Δγ_op ≥ 16`) at `k ∈ {29, 30}` (`width = 328, rank = 24`) yields squared norm bound
   `(32 * Δγ_op * 160^2)^2 * B > P60^2` (exceeding `P60` at both `k = 29` and `k = 30`!).
2. **1-Column Terminal Non-Wrap (`columns ∈ {1, 3, 5}`)**:
   For all three hardened 1-column terminal profiles (`CompactZk` `rank=22, lSec=24, k=24, cOp=80`;
   `ZeroAbortZk` `rank=24, lSec=26, k=25, cOp=160`; `StatisticalLhlZk` `rank=26, lSec=72, k=26, cOp=160`)
   and EVERY data payload `dataRings ≤ 256` (`16,384` data coordinates!), the 2-fork cross-cleared
   squared norm `(8 * cOp)^2 * B` is strictly below `(P60 / 2)^2`! -/
theorem two_col_hop_three_fork_nowrap_blowup :
    -- (1) 2-column hop + 2-fork terminal 3-fork `cOp^2` norm blowup exceeds `P60` at `k = 29, 30`
    (∀ (k Δγ_op : Nat), (k = 29 ∨ k = 30) → 16 ≤ Δγ_op →
      let cOp := 160
      let B := 2 * (328 + 24) * 64 * 2 ^ (2 * k)
      let scale := 32 * Δγ_op * (cOp * cOp)
      P60 * P60 < (scale * scale) * B) ∧
    -- (2) Hardened 1-column terminal (`columns ∈ {1, 3, 5}`) up to `256` data rings stays strictly `< (P60 / 2)^2`
    (∀ (dataRings : Nat), dataRings ≤ 256 →
      (let cOp := 80; let B := 2 * (dataRings + 24 + 22) * 64 * 2 ^ (2 * 24)
       (8 * cOp) * (8 * cOp) * B < (P60 / 2) * (P60 / 2)) ∧
      (let cOp := 160; let B := 2 * (dataRings + 26 + 24) * 64 * 2 ^ (2 * 25)
       (8 * cOp) * (8 * cOp) * B < (P60 / 2) * (P60 / 2)) ∧
      (let cOp := 160; let B := 2 * (dataRings + 72 + 26) * 64 * 2 ^ (2 * 26)
       (8 * cOp) * (8 * cOp) * B < (P60 / 2) * (P60 / 2))) := by
  refine ⟨?_, ?_⟩
  · intro k Δγ_op hk hdg
    dsimp only
    have hscale : 32 * 16 * (160 * 160) ≤ 32 * Δγ_op * (160 * 160) :=
      Nat.mul_le_mul_right _ (Nat.mul_le_mul_left 32 hdg)
    have hsq : (32 * 16 * (160 * 160)) * (32 * 16 * (160 * 160)) ≤
        (32 * Δγ_op * (160 * 160)) * (32 * Δγ_op * (160 * 160)) :=
      Nat.mul_le_mul hscale hscale
    rcases hk with rfl | rfl
    · have hbase : P60 * P60 <
          ((32 * 16 * (160 * 160)) * (32 * 16 * (160 * 160))) * (2 * (328 + 24) * 64 * 2 ^ (2 * 29)) := by
        decide
      exact Nat.lt_of_lt_of_le hbase (Nat.mul_le_mul_right _ hsq)
    · have hbase : P60 * P60 <
          ((32 * 16 * (160 * 160)) * (32 * 16 * (160 * 160))) * (2 * (328 + 24) * 64 * 2 ^ (2 * 30)) := by
        decide
      exact Nat.lt_of_lt_of_le hbase (Nat.mul_le_mul_right _ hsq)
  · intro dataRings hd
    dsimp only
    refine ⟨?_, ?_, ?_⟩
    · have hle : (8 * 80) * (8 * 80) * (2 * (dataRings + 24 + 22) * 64 * 2 ^ (2 * 24)) ≤
          (8 * 80) * (8 * 80) * (2 * (256 + 24 + 22) * 64 * 2 ^ (2 * 24)) :=
        Nat.mul_le_mul_left _ (Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _ (by omega)))
      exact Nat.lt_of_le_of_lt hle (by decide)
    · have hle : (8 * 160) * (8 * 160) * (2 * (dataRings + 26 + 24) * 64 * 2 ^ (2 * 25)) ≤
          (8 * 160) * (8 * 160) * (2 * (256 + 26 + 24) * 64 * 2 ^ (2 * 25)) :=
        Nat.mul_le_mul_left _ (Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _ (by omega)))
      exact Nat.lt_of_le_of_lt hle (by decide)
    · have hle : (8 * 160) * (8 * 160) * (2 * (dataRings + 72 + 26) * 64 * 2 ^ (2 * 26)) ≤
          (8 * 160) * (8 * 160) * (2 * (256 + 72 + 26) * 64 * 2 ^ (2 * 26)) :=
        Nat.mul_le_mul_left _ (Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _ (by omega)))
      exact Nat.lt_of_le_of_lt hle (by decide)

end Spliff.PcsSoundness

open PositiveConeGram.AxiomAudit in
#assert_std_axioms
  Spliff.PcsSoundness.invE4_spec
  Spliff.PcsSoundness.embedF4_bit_iff
  Spliff.PcsSoundness.mle_eq_total_eqBasis
  Spliff.PcsSoundness.mle_zero_count_le
  Spliff.PcsSoundness.cubicSumcheck_sound_count_le
  Spliff.PcsSoundness.beta_pcs_nowrap_and_hard
  Spliff.PcsSoundness.checkPower2RoundRoot_iff
  Spliff.PcsSoundness.digit15OfBitsInt_bound
  Spliff.PcsSoundness.recomposeWDigits_bound
  Spliff.PcsSoundness.digitsOfBitTable_bounded
  Spliff.PcsSoundness.commitInnerWeightsE4_spec
  Spliff.PcsSoundness.opensWithShape_unique_or_collision
  Spliff.PcsSoundness.pcs_leaf_use_hint_aok_extraction
  Spliff.PcsSoundness.pcs_bottom_up_aok_extraction
  Spliff.PcsSoundness.exists_nonzero_kernel_linear
  Spliff.PcsSoundness.unbounded_pcs_layer4_forgery_witness
  Spliff.PcsSoundness.two_col_hop_three_fork_nowrap_blowup


