import Spliff.PaperProofs

/-! PM60 arithmetic shared by the bridge and the statistical simulator. -/

namespace Spliff.SingleRingZeroBridge

open Spliff.PaperProofs Lean.Grind

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1600000

local macro:max "paper% " n:ident : term =>
  pure (Lean.mkIdentFrom n (Lean.mkPrivateNameCore `Spliff.PaperProofs
    (`Spliff.PaperProofs ++ n.getId)))

/-! ## Arithmetic in the single modulus -/

def P60 : Nat := 1152921504606846577
def ZETA16 : Nat := 155081206635847819
instance : NeZero P60 := ⟨by decide⟩
abbrev F := Fin P60
abbrev R60 := Rq P60 64
abbrev root := slotRoot P60 ZETA16

private def factors60 : List (Nat × Nat) :=
  [(2,1),(2,1),(2,1),(2,1),(3,1),(7,2),(23,4),(71,8),(555767,745),(3780781,1944)]

theorem lucas60 :
    (∀ d, d ∣ P60 → d = 1 ∨ d = P60) ∧ (∀ x : F, x ≠ 0 → x ^ (P60 - 1) = 1) :=
  lucas_fermat_and_prime P60 15 factors60 (by decide) (by decide)
    (by decide) (by decide +kernel) (by decide +kernel)

theorem p60_prime : ∀ d : Nat, d ∣ P60 → d = 1 ∨ d = P60 := lucas60.1

theorem zeta16_order :
    P60 = 2^60 - 399 ∧ P60 - 1 = 16 * (2^56 - 25) ∧ ((P60-1)/16)%2 = 1 ∧
    (Fin.ofNat P60 ZETA16 : F)^8 = -1 ∧ (Fin.ofNat P60 ZETA16 : F)^16 = 1 ∧
    ∀ i : Fin 16, i.val ≠ 0 → (Fin.ofNat P60 ZETA16 : F)^i.val ≠ 1 := by
  decide +kernel

private theorem slots60 : checkEightSlotCert P60 ZETA16 = true := by decide +kernel

theorem odd_roots : ∀ j : Fin 8, root j = (Fin.ofNat P60 ZETA16 : F)^(2*j.val+1) ∧
    root j ^ 8 = -1 := by decide +kernel

/-- A constant Bézout combination of each pair of monic binomials. -/
theorem binomial_coprime (i j : Fin 8) (hne : i ≠ j) :
    ∃ c : F, ∀ x : F, c * (x - root i) - c * (x - root j) = 1 := by
  have nz : root j - root i ≠ 0 :=
    (show ∀ a b : Fin 8, a ≠ b → root b - root a ≠ 0 by decide +kernel) i j hne
  refine ⟨invFq P60 (root j - root i), fun x => ?_⟩
  have inv := (invFq_spec P60 (by decide) (by decide) lucas60.2 _ nz).1
  rw [← inv]
  grind only

/-- The forward map reduces modulo X^(2^t) - ζ^(2j+1). The two
round trips establish the splitting, including surjectivity. The last
clause gives irreducibility in quotient form by inverting every nonzero
remainder. Use t = 3 and t = 4 for degrees 64 and 128 respectively. -/
theorem p60_eight_slot_splitting (t : Nat) :
    let m := 2^t
    let _ : NeZero m := ⟨Nat.ne_of_gt (Nat.pow_pos (by decide))⟩
    let _ : NeZero (8*m) := ⟨Nat.ne_of_gt (Nat.mul_pos (by decide) (Nat.pow_pos (by decide)))⟩
    let toSlots := rqToSlots P60 m ZETA16
    let join := slotsToRq P60 m ZETA16
    (∀ f, join (toSlots f) = f) ∧ (∀ u, toSlots (join u) = u) ∧
    (∀ f g j, toSlots (mulRq P60 (8*m) f g) j = mulSlot P60 m (root j) (toSlots f j) (toSlots g j)) ∧
    ∀ j : Fin 8, ∀ f : SlotRing P60 m, f ≠ zeroSlot P60 m →
      ∃ u, mulSlot P60 m (root j) f u = oneSlot P60 m ∧
           mulSlot P60 m (root j) u f = oneSlot P60 m := by
  dsimp only
  obtain ⟨l,r,mul,inv⟩ := eight_slot_crt_ring_iso_and_inv P60 t ZETA16
    (by decide) (by decide) (by decide) lucas60.2 slots60
  refine ⟨l,r,mul,fun j f nf => ?_⟩
  let g := slotsToRq P60 (2^t) ZETA16 (fun _ => f)
  have eg := r (fun _ => f)
  obtain ⟨a,b⟩ := inv g (fun i => by unfold g; rw [eg]; exact nf)
  have one : rqToSlots P60 (2^t) ZETA16 (oneRq P60 (8*2^t)) j = oneSlot P60 (2^t) := by
    funext k
    have nz (s : Nat) (hs : 0 < s) : s * 2^t + k.val ≠ 0 :=
      Nat.ne_of_gt (Nat.add_pos_left (Nat.mul_pos hs (Nat.pow_pos (by decide))) _)
    simp only [rqToSlots, sumFq, oneRq, oneSlot]
    simp only [Nat.reduceMod, nz 2 (by decide), nz 3 (by decide),
      nz 4 (by decide), nz 5 (by decide), nz 6 (by decide), nz 7 (by decide),
      ↓reduceIte, Semiring.mul_zero, Semiring.add_zero, Semiring.pow_zero, Semiring.one_mul]
    simp [Semiring.mul_zero, Semiring.add_zero]
  refine ⟨rqToSlots P60 (2^t) ZETA16 (invRq P60 t ZETA16 g) j, ?_, ?_⟩
  · have h := (mul g (invRq P60 t ZETA16 g) j).symm.trans ((congrArg
      (fun z => rqToSlots P60 (2^t) ZETA16 z j) a).trans one)
    rw [show rqToSlots P60 (2^t) ZETA16 g = _ from eg] at h
    exact h
  · have h := (mul (invRq P60 t ZETA16 g) g j).symm.trans ((congrArg
      (fun z => rqToSlots P60 (2^t) ZETA16 z j) b).trans one)
    rw [show rqToSlots P60 (2^t) ZETA16 g = _ from eg] at h
    exact h

/-- A nonzero *reduced* integer representative has a two-sided inverse.
There is no restriction on which coefficient is nonzero. -/
theorem p60_lyubashevsky_seiler (t : Nat) (g : Fin (8 * 2^t) → Int)
    (nz : ∃ i, g i ≠ 0) (bd : ∀ i, (g i).natAbs ≤ 63) :
    let _ : NeZero (8*2^t) := ⟨Nat.ne_of_gt (Nat.mul_pos (by decide) (Nat.pow_pos (by decide)))⟩
    let f := intToRq P60 (8*2^t) g
    let u := invRq P60 t ZETA16 f
    (∀ j, rqToSlots P60 (2^t) ZETA16 f j ≠ zeroSlot P60 (2^t)) ∧
    mulRq P60 (8*2^t) f u = oneRq P60 (8*2^t) ∧ mulRq P60 (8*2^t) u f = oneRq P60 (8*2^t) := by
  dsimp only
  obtain ⟨i,hi⟩ := nz
  let m := 2^t
  have hm : 0 < m := Nat.pow_pos (by decide)
  let r : Fin m := ⟨i.val % m, Nat.mod_lt _ hm⟩
  let s : Fin 8 := ⟨i.val / m, Nat.div_lt_of_lt_mul (by
    have h : i.val < 8 * m := i.isLt
    exact Nat.lt_of_lt_of_eq h (Nat.mul_comm 8 m))⟩
  let a : Poly8Int := fun k => g ⟨k.val*m + r.val, paper% slot_idx_lt k.isLt r.isLt⟩
  have ha : a s ≠ 0 := by
    have e : s.val*m + r.val = i.val := by
      dsimp only [s,r]; rw [Nat.mul_comm,Nat.div_add_mod]
    intro h
    have ix : (⟨s.val*m+r.val, paper% slot_idx_lt s.isLt r.isLt⟩ : Fin (8*2^t)) = i := Fin.ext e
    exact hi ((congrArg g ix).symm.trans h)
  obtain ⟨_,_,upper,pos⟩ := norm8Int_pos_and_upper_bound a 63 (fun _ => bd _)
  have hp := pos ⟨s,ha⟩
  have limit : 4096 * ((63 : Nat) : Int)^8 < (P60 : Int) := by decide
  have nonzero : ∀ j, rqToSlots P60 m ZETA16 (intToRq P60 (8*m) g) j ≠ zeroSlot P60 m := by
    intro j h
    have dv := paper% evalPoly8_norm8Chain_mod_q P60 ZETA16 slots60 a j (congrFun h r)
    have le := Int.le_of_dvd hp dv
    omega
  exact ⟨nonzero,(eight_slot_crt_ring_iso_and_inv P60 t ZETA16
    (by decide) (by decide) (by decide) lucas60.2 slots60).2.2.2 _ nonzero⟩

/-! ## Concrete `SPLF60` extension fields (`E2`, `E4`, and degree-8 `Slot8 = E`) over `P60` -/

namespace Slot
open PositiveConeGram.SchwartzZippel PositiveConeGram.Extraction
attribute [local instance] Semiring.natCast Ring.intCast

@[ext] structure Double {K : Type} (z : K) where
  a : K
  b : K
  deriving DecidableEq

namespace Double
variable {K : Type} [CommRing K] {z : K}
def base (z x : K) : Double z := ⟨x,0⟩
def gen (z : K) : Double z := ⟨0,1⟩

instance : Add (Double z) := ⟨fun x y => ⟨x.a+y.a,x.b+y.b⟩⟩
instance : Mul (Double z) := ⟨fun x y => ⟨x.a*y.a+z*(x.b*y.b),x.a*y.b+x.b*y.a⟩⟩
instance : Neg (Double z) := ⟨fun x => ⟨-x.a,-x.b⟩⟩
instance : Sub (Double z) := ⟨fun x y => x + -y⟩
instance (n : Nat) : OfNat (Double z) n := ⟨base z (OfNat.ofNat n)⟩
instance : NatCast (Double z) := ⟨fun n => base z (Nat.cast n)⟩
instance : IntCast (Double z) := ⟨fun n => base z (Int.cast n)⟩
instance : SMul Nat (Double z) := ⟨fun n x => Nat.cast n * x⟩
instance : SMul Int (Double z) := ⟨fun n x => Int.cast n * x⟩

def pow (x : Double z) (n : Nat) : Double z :=
  (List.range n).foldl (fun a _ => a*x) 1
instance : HPow (Double z) Nat (Double z) := ⟨pow⟩

theorem add (x y : Double z) : x+y = ⟨x.a+y.a,x.b+y.b⟩ := rfl
theorem mul (x y : Double z) : x*y = ⟨x.a*y.a+z*(x.b*y.b),x.a*y.b+x.b*y.a⟩ := rfl
theorem neg (x : Double z) : -x = ⟨-x.a,-x.b⟩ := rfl
theorem zero : (0 : Double z) = ⟨0,0⟩ := rfl
theorem one : (1 : Double z) = ⟨1,0⟩ := rfl

local macro "double_coords" : tactic =>
  `(tactic| (apply Double.ext <;>
    simp only [add,mul,neg,zero,one,base,Semiring.zero_mul,Semiring.mul_zero,Semiring.add_zero] <;>
    grind only))

set_option maxHeartbeats 500000 in
instance : CommRing (Double z) where
  add_assoc _ _ _ := by double_coords
  add_comm _ _ := by double_coords
  add_zero _ := by double_coords
  neg_add_cancel _ := by double_coords
  mul_assoc _ _ _ := by double_coords
  mul_comm _ _ := by double_coords
  mul_one _ := by double_coords
  one_mul _ := by double_coords
  right_distrib _ _ _ := by double_coords
  mul_zero _ := by double_coords
  left_distrib _ _ _ := by double_coords
  zero_mul _ := by double_coords
  pow_zero _ := rfl
  pow_succ x n := by
    change pow x (n+1) = pow x n * x
    simp [pow,List.range_succ]
  sub_eq_add_neg _ _ := rfl
  ofNat_eq_natCast n := congrArg (base z) (Semiring.ofNat_eq_natCast n)
  intCast_ofNat n := congrArg (base z) (Ring.intCast_ofNat n)
  zsmul_natCast_eq_nsmul n x := by
    change base z (Int.cast (OfNat.ofNat (α := Int) n)) * x = base z (Nat.cast n) * x
    rw [Ring.intCast_ofNat,Semiring.ofNat_eq_natCast]
  ofNat_succ n := by
    change base z (OfNat.ofNat (α := K) (n+1)) = base z (OfNat.ofNat n) + 1
    rw [Semiring.ofNat_succ]; double_coords
  neg_zsmul i x := by
    change base z (Int.cast (-i)) * x = -(base z (Int.cast i) * x)
    rw [Ring.intCast_neg]; double_coords
  intCast_neg i := by
    change base z (Int.cast (-i)) = -base z (Int.cast i)
    rw [Ring.intCast_neg]; double_coords

theorem gen_mul (x : Double z) : gen z * x = ⟨z*x.b,x.a⟩ := by
  unfold gen
  double_coords

theorem mul_base (x : Double z) (y : K) : x * base z y = ⟨x.a * y, x.b * y⟩ := by
  double_coords

end Double

open Double
abbrev z := root 0
abbrev E2 := Double z
abbrev E4 := Double (gen z)
abbrev Slot8 := Double (gen (gen z))
abbrev E := Slot8

def pack2 (x : E2) : Tower2 P60 1 := (x.a,x.b)
def pack4 (x : E4) : Tower2 P60 2 := (pack2 x.a,pack2 x.b)
def pack (x : E) : Tower2 P60 3 := (pack4 x.a,pack4 x.b)

/-- Unpack a 2-level tower tuple back into `E4 = F_{P60}[T]/(T^4 - ZETA16)`. -/
def unpack4 (u : Tower2 P60 2) : E4 :=
  ⟨⟨u.1.1, u.1.2⟩, ⟨u.2.1, u.2.2⟩⟩

theorem pack4_unpack4 (u : Tower2 P60 2) : pack4 (unpack4 u) = u := rfl

theorem unpack4_pack4 (x : E4) : unpack4 (pack4 x) = x := rfl

theorem pack4_inj {x y : E4} (h : pack4 x = pack4 y) : x = y :=
  congrArg unpack4 h

theorem pack_inj {x y : E} (h : pack x = pack y) : x = y := by
  let unpack : Tower2 P60 3 → E := fun ⟨⟨⟨a,b⟩,⟨c,d⟩⟩,⟨⟨e,f⟩,⟨i,j⟩⟩⟩ =>
    ⟨⟨⟨a,b⟩,⟨c,d⟩⟩,⟨⟨e,f⟩,⟨i,j⟩⟩⟩
  exact congrArg unpack h

theorem pack4_mul (x y : E4) :
    pack4 (x*y) = towerMul P60 z 2 (pack4 x) (pack4 y) := by
  have h2 (a b : E2) : pack2 (a*b) = towerMul P60 z 1 (pack2 a) (pack2 b) := rfl
  have a2 (a b : E2) : pack2 (a+b) = towerAdd P60 1 (pack2 a) (pack2 b) := rfl
  have y2 (a : E2) : pack2 (gen z * a) = towerMulY P60 z 1 (pack2 a) := by
    rw [gen_mul]; rfl
  rw [Double.mul]
  unfold pack4
  dsimp only
  rw [a2,a2,y2,h2,h2,h2,h2]
  rfl

theorem pack_mul (x y : E) :
    pack (x*y) = towerMul P60 z 3 (pack x) (pack y) := by
  have a4 (a b : E4) : pack4 (a+b) = towerAdd P60 2 (pack4 a) (pack4 b) := rfl
  have y2 (a : E2) : pack2 (gen z * a) = towerMulY P60 z 1 (pack2 a) := by
    rw [gen_mul]; rfl
  have y4 (a : E4) : pack4 (gen (gen z) * a) = towerMulY P60 z 2 (pack4 a) := by
    rw [gen_mul]; unfold pack4; dsimp only; rw [y2]; rfl
  rw [Double.mul]
  unfold pack
  dsimp only
  rw [a4,a4,y4,pack4_mul,pack4_mul,pack4_mul,pack4_mul]
  rfl

/-- Constructive multiplicative inverse in `E4 = F_{P60}[T]/(T^4 - ZETA16)` (`0⁻¹ = 0`). -/
def invE4 (x : E4) : E4 :=
  if x = 0 then 0 else unpack4 (towerInv P60 z 2 (pack4 x))

theorem invE4_spec (x : E4) (hx : x ≠ 0) :
    invE4 x * x = 1 ∧ x * invE4 x = 1 := by
  have ns (u : F) (nz : u ≠ 0) (e : modPowGen u.val ((P60 - 1) / 2) P60 ≠ 1) :=
    nonSquare_of_euler_criterion P60 (by decide) (by decide) lucas60.2 u nz (by
      intro he; apply e; rw [modPowGen_spec (by decide) u _ (by decide), he]; rfl)
  have hinv := (tower2_field_inv_spec P60 (by decide) (by decide) (by decide)
    lucas60.2 z (ns z (by decide +kernel) (by decide +kernel))
    (ns (-z) (by decide +kernel) (by decide +kernel)) 2 (pack4 x)
    (fun e => hx (pack4_inj (y := 0) e))).2.2
  have hleft : invE4 x * x = 1 := by
    unfold invE4
    rw [ite_eq_right hx]
    exact pack4_inj (by rw [pack4_mul]; exact hinv)
  exact ⟨hleft, (CommSemiring.mul_comm x (invE4 x)).trans hleft⟩

instance : Domain E4 where
  distinct := fun h => (by decide : (1 : F) ≠ 0) (congrArg (fun x : E4 => x.a.a) h)
  cancel {x y} hx h := by
    have t := congrArg (invE4 x * ·) h
    change invE4 x * (x*y) = invE4 x * 0 at t
    rwa [← Semiring.mul_assoc, (invE4_spec x hx).1, Semiring.one_mul, Semiring.mul_zero] at t

instance : Domain E where
  distinct := fun h => (by decide : (1 : F) ≠ 0) (congrArg (fun x : E => x.a.a.a) h)
  cancel {x y} hx h := by
    have ns (u : F) (nz : u ≠ 0) (e : modPowGen u.val ((P60-1)/2) P60 ≠ 1) :=
      nonSquare_of_euler_criterion P60 (by decide) (by decide) lucas60.2 u nz (by
        intro he; apply e; rw [modPowGen_spec (by decide) u _ (by decide),he]; rfl)
    have inv := (tower2_field_inv_spec P60 (by decide) (by decide) (by decide)
      lucas60.2 z (ns z (by decide +kernel) (by decide +kernel))
      (ns (-z) (by decide +kernel) (by decide +kernel)) 3 (pack x)
      (fun e => hx (pack_inj (y := 0) e))).2.2
    have surj : ∀ u : Tower2 P60 3, ∃ r : E, pack r = u := by
      rintro ⟨⟨⟨a,b⟩,⟨c,d⟩⟩,⟨⟨e,f⟩,⟨i,j⟩⟩⟩
      exact ⟨⟨⟨⟨a,b⟩,⟨c,d⟩⟩,⟨⟨e,f⟩,⟨i,j⟩⟩⟩,rfl⟩
    obtain ⟨u,hu⟩ := surj (towerInv P60 z 3 (pack x))
    have e : u*x = 1 := pack_inj (by rw [pack_mul,hu,inv]; rfl)
    have t := congrArg (u * ·) h
    change u*(x*y) = u*0 at t
    rwa [← Semiring.mul_assoc,e,Semiring.one_mul,Semiring.mul_zero] at t

def embed (a : Int) : E := Int.cast a
def embedE4 (a : Int) : E4 := Int.cast a

/-- Canonical base-field embedding `F = Fin P60 ↪ E4`. -/
def embedF4 (x : F) : E4 := ⟨⟨x, 0⟩, ⟨0, 0⟩⟩

theorem embedF4_zero : embedF4 0 = (0 : E4) := rfl
theorem embedF4_one : embedF4 1 = (1 : E4) := rfl

theorem embedF4_inj {x y : F} : embedF4 x = embedF4 y ↔ x = y :=
  ⟨fun h => congrArg (fun u : E4 => u.a.a) h, fun h => h ▸ rfl⟩

theorem embedF4_add (x y : F) : embedF4 (x + y) = embedF4 x + embedF4 y := by
  apply Double.ext <;> apply Double.ext <;>
    simp only [embedF4, Double.add, Semiring.add_zero]

theorem embedF4_neg (x : F) : embedF4 (-x) = -embedF4 x := by
  apply Double.ext <;> apply Double.ext <;>
    simp only [embedF4, Double.neg]
  · decide
  · decide
  · decide

theorem embedF4_sub (x y : F) : embedF4 (x - y) = embedF4 x - embedF4 y := by
  change embedF4 (x - y) = embedF4 x + -embedF4 y
  rw [← embedF4_neg, ← embedF4_add]
  exact congrArg embedF4 (by grind only)

theorem embedF4_mul (x y : F) : embedF4 (x * y) = embedF4 x * embedF4 y := by
  apply Double.ext <;> apply Double.ext <;>
    simp only [embedF4, Double.mul, Double.add,
      Semiring.mul_zero, Semiring.zero_mul, Semiring.add_zero]

theorem embedF4_intCast (v : Int) : embedF4 (Int.cast v) = embedE4 v := rfl

private theorem finP60_cast_zero (x : Int) (eq : Int.cast (R := F) x = 0) :
    x % (P60 : Int) = 0 := by
  have t := congrArg (Int.cast (R:=F)) (Int.emod_add_mul_ediv x P60)
  rw [Ring.intCast_add,Ring.intCast_mul,show Int.cast (R:=F) (P60:Int) = 0 by decide +kernel,
    Semiring.zero_mul,Semiring.add_zero,eq] at t
  have hp : (0:Int) < P60 := by decide
  have pos := Int.emod_nonneg x (Int.ne_of_gt hp)
  have lt := Int.emod_lt_of_pos x hp
  change Fin.intCast _ = (0 : F) at t
  rw [Fin.intCast,ite_eq_left pos] at t
  have v := congrArg Fin.val t
  rw [Fin.val_ofNat,Nat.mod_eq_of_lt (by omega)] at v
  change (x % (P60:Int)).natAbs = 0 at v
  omega

theorem residue (x : Int) (e : embed x = 0) : x % (P60:Int) = 0 :=
  finP60_cast_zero x (congrArg (fun y : E => y.a.a.a) e)

theorem residueE4 (x : Int) (e : embedE4 x = 0) : x % (P60:Int) = 0 :=
  finP60_cast_zero x (congrArg (fun y : E4 => y.a.a) e)

theorem inner_cast (n : Nat) (f g : Vec) :
    Spliff.total n (fun i => embed (f i) * embed (g i)) = embed (ip n f g) := by
  unfold embed ip
  induction n with
  | zero => exact Ring.intCast_zero.symm
  | succ n ih => rw [Spliff.total,ih,sumR,Ring.intCast_add,Ring.intCast_mul]

/-- Rust stores E4 in increasing powers of T. The outer pair holds the
even and odd powers respectively, since the inner generator is T². -/
def componentE4 (x : E4) : Vec
  | 0 => x.a.a.val
  | 1 => x.b.a.val
  | 2 => x.a.b.val
  | _ => x.b.b.val

def packVecE4 (v : Vec) : E4 :=
  ⟨⟨Int.cast (v 0), Int.cast (v 2)⟩, ⟨Int.cast (v 1), Int.cast (v 3)⟩⟩

theorem component_packE4 (x : E4) : packVecE4 (componentE4 x) = x := by
  apply Double.ext <;> apply Double.ext <;>
    exact Fin.ext (Nat.mod_eq_of_lt (Fin.isLt _))

theorem packVecE4_add (u v : Vec) :
    packVecE4 (fun k => u k + v k) = packVecE4 u + packVecE4 v := by
  apply Double.ext <;> apply Double.ext <;>
    simp only [packVecE4, Double.add, Ring.intCast_add]

theorem packVecE4_scale (u : Vec) (y : Int) :
    packVecE4 (fun k => u k * y) = packVecE4 u * embedE4 y := by
  change packVecE4 (fun k => u k * y) =
    packVecE4 u * Double.base (gen z) (Double.base z (Int.cast y))
  rw [Double.mul_base]
  apply Double.ext <;>
    simp only [packVecE4, Double.mul_base, Ring.intCast_mul]

theorem packVecE4_congr (u v : Vec) (h : ∀ k, k < 4 → u k = v k) :
    packVecE4 u = packVecE4 v := by
  simp only [packVecE4, h 0 (by decide), h 1 (by decide), h 2 (by decide), h 3 (by decide)]

/-- Slot8 coefficients in increasing powers of X. The tower generators
from outermost to innermost are X, X² and X⁴. -/
def componentSlot8 (x : E) : Vec
  | 0 => x.a.a.a.val
  | 1 => x.b.a.a.val
  | 2 => x.a.b.a.val
  | 3 => x.b.b.a.val
  | 4 => x.a.a.b.val
  | 5 => x.b.a.b.val
  | 6 => x.a.b.b.val
  | _ => x.b.b.b.val

def packVecSlot8 (v : Vec) : E :=
  ⟨⟨⟨Int.cast (v 0), Int.cast (v 4)⟩, ⟨Int.cast (v 2), Int.cast (v 6)⟩⟩,
   ⟨⟨Int.cast (v 1), Int.cast (v 5)⟩, ⟨Int.cast (v 3), Int.cast (v 7)⟩⟩⟩

theorem component_packSlot8 (x : E) : packVecSlot8 (componentSlot8 x) = x := by
  apply Double.ext <;> apply Double.ext <;> apply Double.ext <;>
    exact Fin.ext (Nat.mod_eq_of_lt (Fin.isLt _))

theorem packVecSlot8_add (u v : Vec) :
    packVecSlot8 (fun k => u k + v k) = packVecSlot8 u + packVecSlot8 v := by
  apply Double.ext <;> apply Double.ext <;> apply Double.ext <;>
    simp only [packVecSlot8, Double.add, Ring.intCast_add]

theorem packVecSlot8_scale (u : Vec) (y : Int) :
    packVecSlot8 (fun k => u k * y) = packVecSlot8 u * embed y := by
  change packVecSlot8 (fun k => u k * y) =
    packVecSlot8 u * Double.base (gen (gen z)) (Double.base (gen z) (Double.base z (Int.cast y)))
  rw [Double.mul_base]
  apply Double.ext <;>
    (simp only [packVecSlot8, Double.mul_base]; apply Double.ext <;>
      simp only [Ring.intCast_mul])

theorem packVecSlot8_congr (u v : Vec) (h : ∀ k, k < 8 → u k = v k) :
    packVecSlot8 u = packVecSlot8 v := by
  simp only [packVecSlot8, h 0 (by decide), h 1 (by decide), h 2 (by decide), h 3 (by decide),
    h 4 (by decide), h 5 (by decide), h 6 (by decide), h 7 (by decide)]

end Slot

end Spliff.SingleRingZeroBridge
