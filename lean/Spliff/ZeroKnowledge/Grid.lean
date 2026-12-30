import Spliff.FastHidingPcs

/-! Mask recovery for the grids in `range.rs` and `links/protocol/mask.rs`.
The degree-nine first round of a non-leaf quaternary check has a
quadratic endpoint pad. Its nine transmitted evaluations omit 1.
The remaining rounds use degree five. The link protocol also sends 1
and masks the initial sum separately. -/
namespace Spliff.ZK.Grid

open Lean.Grind Spliff.FastHidingPcs PositiveConeGram.Gadgets
set_option autoImplicit false

/-- Horner evaluation in increasing coefficient order. -/
def poly : List E4 → E4 → E4
  | [], _ => 0
  | b :: bs, x => b + x * poly bs x

/-- Coefficients of c + (X-a) p(X). -/
private def expand (a c : E4) : List E4 → List E4
  | [] => [c]
  | b :: bs => (c - a*b) :: expand a b bs

private theorem expand_spec (a c : E4) (bs : List E4) :
    (expand a c bs).length = bs.length + 1 ∧
    ∀ x, poly (expand a c bs) x = c + (x-a) * poly bs x := by
  induction bs generalizing c with
  | nil => simp [expand, poly, Semiring.mul_zero, Semiring.add_zero]
  | cons b bs ih =>
    refine ⟨by simp [expand, (ih b).1], ?_⟩
    intro x
    rw [expand, poly, (ih b).2, poly]
    grind only

private theorem factor (a : E4) (bs : List E4) (h : bs ≠ []) :
    ∃ c qs, bs = expand a c qs := by
  induction bs with
  | nil => contradiction
  | cons b bs ih =>
    cases bs with
    | nil => exact ⟨b, [], rfl⟩
    | cons d ds =>
      obtain ⟨e, qs, he⟩ := ih (by simp)
      refine ⟨b + a*e, e :: qs, ?_⟩
      rw [expand, he]
      rw [show b + a*e - a*e = b by grind only]

private theorem mul_solve (a b x : E4) (ha : a ≠ 0) :
    a * x = b ↔ x = invE4 a * b := by
  obtain ⟨hl, hr⟩ := invE4_spec a ha
  constructor
  · rintro rfl
    rw [← Semiring.mul_assoc, hl, Semiring.one_mul]
  · rintro rfl
    rw [← Semiring.mul_assoc, hr, Semiring.one_mul]

private def Fits (nodes : List E4) (y : E4 → E4) (bs : List E4) : Prop :=
  bs.length = nodes.length ∧ ∀ x ∈ nodes, poly bs x = y x

/-- Removing one node and dividing by X-a gives a smaller interpolation
problem. This works even for the empty list of remaining nodes. -/
private theorem interpolate (nodes : List E4) (nd : nodes.Nodup) (y : E4 → E4) :
    ∃ bs, Fits nodes y bs ∧ ∀ ds, Fits nodes y ds → ds = bs := by
  induction nodes generalizing y with
  | nil => exact ⟨[], ⟨rfl, by simp⟩, fun ds h => List.eq_nil_of_length_eq_zero h.1⟩
  | cons a xs ih =>
    obtain ⟨fresh, rest⟩ := List.nodup_cons.mp nd
    let next := fun x => invE4 (x-a) * (y x - y a)
    obtain ⟨qs, hq, unique⟩ := ih rest next
    have step (x) (hx : x ∈ xs) (v : E4) :
        y a + (x-a) * v = y x ↔ v = next x := by
      have ne : x ≠ a := fun eq => fresh (eq ▸ hx)
      unfold next
      rw [← mul_solve _ _ _ (by grind only)]
      constructor <;> intro h <;> grind only
    refine ⟨expand a (y a) qs, ⟨by rw [(expand_spec ..).1, hq.1, List.length_cons], ?_⟩, ?_⟩
    · intro x hx
      rw [(expand_spec ..).2]
      rcases List.mem_cons.mp hx with rfl | h
      · grind only
      · exact (step x h _).mpr (hq.2 x h)
    · rintro ds ⟨len, val⟩
      obtain ⟨c, ps, rfl⟩ := factor a ds (by intro he; simp [he] at len)
      have ec := val a (by simp)
      rw [(expand_spec ..).2] at ec
      have : c = y a := by grind only
      subst c
      have eq : ps = qs := by
        apply unique
        rw [(expand_spec ..).1, List.length_cons] at len
        refine ⟨by omega, fun x hx => (step x hx _).mp ?_⟩
        rw [← (expand_spec ..).2]
        exact val x (List.mem_cons_of_mem _ hx)
      rw [eq]

/-- The fresh pad coefficients for evaluations at 0 and at `nodes`.
For degree d the latter grid is 2 through d. -/
def Sends (nodes : List E4) (clear wire : E4 → E4) (scale : E4)
    (p : E4 × List E4) : Prop :=
  p.2.length = nodes.length ∧ clear 0 + scale*p.1 = wire 0 ∧
  ∀ x ∈ nodes, clear x + scale * (p.1 * (1 - 2*x) + x*(x-1)*poly p.2 x) = wire x

def Valid (nodes : List E4) : Prop :=
  nodes.Nodup ∧ ∀ x ∈ nodes, x ≠ 0 ∧ x ≠ 1

/-- The previous shift may already be included in `clear`. Given each
prefix, the new pads are uniquely determined by the next wire values. -/
theorem recover (nodes : List E4) (valid : Valid nodes)
    (clear wire : E4 → E4) (scale : E4) (hs : scale ≠ 0) :
    ∃ p, Sends nodes clear wire scale p ∧ ∀ q, Sends nodes clear wire scale q → q = p := by
  let u := invE4 scale * (wire 0 - clear 0)
  let y := fun x => invE4 (x*(x-1)) * (invE4 scale * (wire x - clear x) - u*(1-2*x))
  have row (x v : E4) : clear x + scale * v = wire x ↔ v = invE4 scale * (wire x - clear x) := by
    rw [← mul_solve _ _ _ hs]
    constructor <;> intro h <;> grind only
  have step (x) (hx : x ∈ nodes) (v : E4) :
      clear x + scale * (u * (1 - 2*x) + x*(x-1)*v) = wire x ↔ v = y x := by
    obtain ⟨h0, h1⟩ := valid.2 x hx
    have hn : x*(x-1) ≠ 0 := by
      intro eq
      have := Domain.cancel h0 eq
      grind only
    unfold y
    rw [row, ← mul_solve _ _ _ hn]
    constructor <;> intro h <;> grind only
  obtain ⟨bs, fit, unique⟩ := interpolate nodes valid.1 y
  refine ⟨(u,bs), ⟨fit.1, (row 0 u).mpr rfl, fun x hx => (step x hx _).mpr (fit.2 x hx)⟩, ?_⟩
  rintro ⟨v,cs⟩ ⟨len,hv,hcs⟩
  have he : v = u := (row 0 v).mp hv
  subst v
  exact Prod.ext rfl (unique cs ⟨len, fun x hx => (step x hx _).mp (hcs x hx)⟩)

/-- Link claims use coefficient 1. Link endpoints and the partials at the
PCS leaf use the nonzero final challenge as their coefficient. -/
theorem affine (w a : E4) (ha : a ≠ 0) : OnePreimage (fun q => w + a*q) := by
  intro y
  have eq (q : E4) : w + a*q = y ↔ q = invE4 a * (y - w) := by
    rw [← mul_solve _ _ _ ha]
    constructor <;> intro h <;> grind only
  exact ⟨_, (eq _).mpr rfl, fun q h => (eq q).mp h⟩

/-- The first link round also sends the value at 1. Its sum with the
value at 0 determines the constant pad independently of the other pads. -/
theorem link_first (nodes : List E4) (valid : Valid nodes) (clear wire : E4 → E4)
    (n : Nat) :
    let fits := fun p : E4 × E4 × List E4 =>
      clear 0 + clear 1 + pow2E4 n * p.1 = wire 0 + wire 1 ∧
      Sends nodes (fun x => clear x + pow2E4 (n-1)*p.1) wire 1 p.2
    ∃ p, fits p ∧ ∀ q, fits q → q = p := by
  intro fits
  have nz : pow2E4 n ≠ 0 := by
    intro eq
    have h := pow2E4_mul_powInv2E4 n
    rw [eq, Semiring.zero_mul] at h
    exact (by decide +kernel : (0 : E4) ≠ 1) h
  obtain ⟨c,hc,uc⟩ := affine (clear 0 + clear 1) _ nz (wire 0 + wire 1)
  obtain ⟨p,hp,up⟩ := recover nodes valid (fun x => clear x + pow2E4 (n-1)*c) wire 1
    (by decide +kernel)
  refine ⟨(c,p), ⟨hc, hp⟩, ?_⟩
  rintro ⟨b,q⟩ ⟨hb,hq⟩
  have eq : b = c := uc b hb
  subst b
  exact Prod.ext rfl (up q hq)

theorem deployed_grids :
    Valid [2,3,4,5] ∧ Valid [2,3,4,5,6,7,8,9] := by
  unfold Valid
  decide +kernel

end Spliff.ZK.Grid

open PositiveConeGram.AxiomAudit in
#assert_std_axioms
  Spliff.ZK.Grid.recover
  Spliff.ZK.Grid.affine
  Spliff.ZK.Grid.link_first
  Spliff.ZK.Grid.deployed_grids
