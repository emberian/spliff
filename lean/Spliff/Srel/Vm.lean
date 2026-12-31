import Spliff.Srel.VmSsa

/-! The RV64IM bundle fixes the SHA-256 guest's first 7,000 retirements.
    This prefix uses RAM, direct logic and immediate shifts. Register
    shifts in the general VM use bounded products of one-hot powers. -/
namespace Spliff.Srel.Vm
open Build
set_option autoImplicit false

namespace Mul

/-- Integer interpretation of a Product binding after the link check.
    Both ranges are needed, including the full output range. -/
theorem product_exact (a b z m n : Nat) (ha : a < 2^m) (hb : b < 2^n)
    (hz : z < 2^(m+n)) (h : m+n ≤ 59)
    (link : a*b % (2^60-399) = z % (2^60-399)) : a*b = z := by
  have bound : (2 : Nat)^(m+n) < 2^60-399 :=
    Nat.lt_of_le_of_lt (Nat.pow_le_pow_right (by decide) h) (by decide)
  have ab : a*b < 2^(m+n) := by
    rw [Nat.pow_add]
    exact Nat.mul_lt_mul_of_lt_of_lt ha hb
  rwa [Nat.mod_eq_of_lt (Nat.lt_trans ab bound), Nat.mod_eq_of_lt (Nat.lt_trans hz bound)] at link

/-- A 32-bit window of all shifted partial products. -/
def window (xs : List Nat) (j : Nat) :=
  (xs.map fun x => x / 2^(32*j) % 2^32).sum

/-- The incoming carry bound is preserved at every 32-bit boundary. -/
theorem carry_bound (a b c d e f j carry : Nat) (h : carry ≤ 5) :
    (window [a,b,c,d,e,f] j + carry) / 2^32 ≤ 5 := by
  simp only [window, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil]
  omega

private theorem reassemble (xs : List Nat) (h : ∀ x ∈ xs, x < 2^128) :
    window xs 0 + 2^32 * window xs 1 + 2^64 * window xs 2 + 2^96 * window xs 3 = xs.sum := by
  induction xs with
  | nil => simp [window]
  | cons x xs ih =>
    have hx := h x (by simp)
    have ht := ih (fun y hy => h y (List.mem_cons_of_mem _ hy))
    simp only [window, List.map_cons, List.sum_cons] at ht ⊢
    omega

private theorem window_sum (a₀ a₁ b₀ b₁ b₂ : Nat)
    (ha₀ : a₀ < 2^32) (ha₁ : a₁ < 2^32)
    (hb₀ : b₀ < 2^24) (hb₁ : b₁ < 2^24) (hb₂ : b₂ < 2^16) :
    let xs := [a₀*b₀, 2^24*(a₀*b₁), 2^48*(a₀*b₂),
               2^32*(a₁*b₀), 2^56*(a₁*b₁), 2^80*(a₁*b₂)]
    window xs 0 + 2^32 * window xs 1 + 2^64 * window xs 2 + 2^96 * window xs 3 =
      (a₀ + 2^32*a₁) * (b₀ + 2^24*b₁ + 2^48*b₂) := by
  intro xs
  have hs := reassemble xs (by
    have := Nat.mul_lt_mul_of_lt_of_lt ha₀ hb₀
    have := Nat.mul_lt_mul_of_lt_of_lt ha₀ hb₁
    have := Nat.mul_lt_mul_of_lt_of_lt ha₀ hb₂
    have := Nat.mul_lt_mul_of_lt_of_lt ha₁ hb₀
    have := Nat.mul_lt_mul_of_lt_of_lt ha₁ hb₁
    have := Nat.mul_lt_mul_of_lt_of_lt ha₁ hb₂
    simp [xs]
    omega)
  rw [hs]
  simp only [xs, List.sum_cons, List.sum_nil]
  grind only

/-- The four integer equations used in rv64im/multiply.rs. The last
    window has no outgoing carry, so the equality includes the high half. -/
theorem six_products (a₀ a₁ b₀ b₁ b₂ p₀ p₁ p₂ p₃ c₀ c₁ c₂ : Nat)
    (ha₀ : a₀ < 2^32) (ha₁ : a₁ < 2^32)
    (hb₀ : b₀ < 2^24) (hb₁ : b₁ < 2^24) (hb₂ : b₂ < 2^16) :
    let xs := [a₀*b₀, 2^24*(a₀*b₁), 2^48*(a₀*b₂),
               2^32*(a₁*b₀), 2^56*(a₁*b₁), 2^80*(a₁*b₂)]
    window xs 0 = p₀ + 2^32*c₀ →
    window xs 1 + c₀ = p₁ + 2^32*c₁ →
    window xs 2 + c₁ = p₂ + 2^32*c₂ →
    window xs 3 + c₂ = p₃ →
    p₀ + 2^32*p₁ + 2^64*p₂ + 2^96*p₃ =
      (a₀ + 2^32*a₁) * (b₀ + 2^24*b₁ + 2^48*b₂) := by
  intro xs h₀ h₁ h₂ h₃
  have hs : window xs 0 + 2^32*window xs 1 + 2^64*window xs 2 + 2^96*window xs 3 = _ :=
    window_sum _ _ _ _ _ ha₀ ha₁ hb₀ hb₁ hb₂
  omega

/-- A Product link and the width of its output slice. The two narrow
tiles at offsets 48 and 80 have 48 rather than 56 output bits. -/
def Tile (n a b z : Nat) : Prop :=
  z < 2^(32+n) ∧ a*b % (2^60-399) = z % (2^60-399)

private theorem tile_iff {n a b : Nat} (ha : a < 2^32) (hb : b < 2^n)
    (hn : 32+n ≤ 59) (z : Nat) : Tile n a b z ↔ z = a*b := by
  constructor
  · exact fun h => (product_exact _ _ _ _ _ ha hb h.1 hn h.2).symm
  · rintro rfl
    exact ⟨by rw [Nat.pow_add]; exact Nat.mul_lt_mul_of_lt_of_lt ha hb,rfl⟩

/-- Three 3-bit carries. No carry may leave the most significant window. -/
def Windows (xs : List Nat) (lo hi : UInt64) : Prop :=
  ∃ c₀ c₁ c₂ : Fin 8,
    window xs 0 = lo.toNat % 2^32 + 2^32*c₀.val ∧
    window xs 1 + c₀.val = lo.toNat / 2^32 + 2^32*c₁.val ∧
    window xs 2 + c₁.val = hi.toNat % 2^32 + 2^32*c₂.val ∧
    window xs 3 + c₂.val = hi.toNat / 2^32

private theorem windows_iff (a b c d e f : Nat) (lo hi : UInt64) :
    let xs := [a,b,c,d,e,f]
    Windows xs lo hi ↔ lo.toNat + 2^64 * hi.toNat =
      window xs 0 + 2^32*window xs 1 + 2^64*window xs 2 + 2^96*window xs 3 := by
  intro xs
  have := lo.toNat_lt
  have := hi.toNat_lt
  constructor
  · rintro ⟨c₀,c₁,c₂,h₀,h₁,h₂,h₃⟩
    omega
  · intro h
    let c₀ := (window xs 0 + 0) / 2^32
    let c₁ := (window xs 1 + c₀) / 2^32
    let c₂ := (window xs 2 + c₁) / 2^32
    have h₀ : c₀ ≤ 5 := carry_bound a b c d e f 0 0 (by decide)
    have h₁ : c₁ ≤ 5 := carry_bound a b c d e f 1 c₀ h₀
    have h₂ : c₂ ≤ 5 := carry_bound a b c d e f 2 c₁ h₁
    refine ⟨⟨c₀,by omega⟩,⟨c₁,by omega⟩,⟨c₂,by omega⟩,?_⟩
    dsimp only [c₂,c₁,c₀]
    omega

/-- The general RV64IM multiplier in multiply.rs. Split the first
operand at 32 and the second at 24 and 48 before the six field links. -/
def ProductRows (x y lo hi : UInt64) : Prop :=
  let a₀ := x.toNat % 2^32
  let a₁ := x.toNat / 2^32
  let b₀ := y.toNat % 2^24
  let b₁ := y.toNat / 2^24 % 2^24
  let b₂ := y.toNat / 2^48
  ∃ p q r s t u,
    Tile 24 a₀ b₀ p ∧ Tile 24 a₀ b₁ q ∧ Tile 16 a₀ b₂ r ∧
    Tile 24 a₁ b₀ s ∧ Tile 24 a₁ b₁ t ∧ Tile 16 a₁ b₂ u ∧
    Windows [p,2^24*q,2^48*r,2^32*s,2^56*t,2^80*u] lo hi

theorem productRows_iff (x y lo hi : UInt64) :
    ProductRows x y lo hi ↔ lo = x*y ∧ hi.toNat = x.toNat*y.toNat / 2^64 := by
  have := x.toNat_lt
  have := y.toNat_lt
  have ha₀ : x.toNat % 2^32 < 2^32 := by omega
  have ha₁ : x.toNat / 2^32 < 2^32 := by omega
  have hb₀ : y.toNat % 2^24 < 2^24 := by omega
  have hb₁ : y.toNat / 2^24 % 2^24 < 2^24 := by omega
  have hb₂ : y.toNat / 2^48 < 2^16 := by omega
  simp only [ProductRows,tile_iff ha₀ hb₀ (by decide),tile_iff ha₀ hb₁ (by decide),
    tile_iff ha₀ hb₂ (by decide),tile_iff ha₁ hb₀ (by decide),tile_iff ha₁ hb₁ (by decide),
    tile_iff ha₁ hb₂ (by decide),exists_and_left,exists_eq_left]
  simp only [windows_iff,window_sum _ _ _ _ _ ha₀ ha₁ hb₀ hb₁ hb₂]
  rw [show x.toNat % 2^32 + 2^32*(x.toNat / 2^32) = x.toNat by omega,
    show y.toNat % 2^24 + 2^24*(y.toNat / 2^24 % 2^24) + 2^48*(y.toNat / 2^48) = y.toNat by omega,
    ← UInt64.toNat_inj,UInt64.toNat_mul]
  have := lo.toNat_lt
  omega

theorem mul_iff (x y lo : UInt64) :
    (∃ hi, ProductRows x y lo hi) ↔ lo = x*y := by
  have h := Nat.mul_lt_mul_of_lt_of_lt x.toNat_lt y.toNat_lt
  have lt : x.toNat*y.toNat / 2^64 < 2^64 := (Nat.div_lt_iff_lt_mul (by decide)).mpr h
  constructor
  · rintro ⟨hi,ok⟩
    exact ((productRows_iff ..).mp ok).1
  · intro eq
    exact ⟨UInt64.ofNatLT _ lt,(productRows_iff ..).mpr ⟨eq,rfl⟩⟩

/-- A bounded link whose two inputs may both be narrower than 32 bits. -/
def BoundedTile (m n a b z : Nat) : Prop :=
  z < 2^(m+n) ∧ a*b % (2^60-399) = z % (2^60-399)

private theorem boundedTile_iff {m n a b : Nat} (ha : a < 2^m) (hb : b < 2^n)
    (hn : m+n ≤ 59) (z : Nat) : BoundedTile m n a b z ↔ z = a*b := by
  constructor
  · exact fun h => (product_exact _ _ _ _ _ ha hb h.1 hn h.2).symm
  · rintro rfl
    exact ⟨by rw [Nat.pow_add]; exact Nat.mul_lt_mul_of_lt_of_lt ha hb,rfl⟩

/-- Two 32-bit windows, each with an explicit three-bit outgoing carry.
    The second carry is discarded after checking the second equality. -/
def LowWindows (xs : List Nat) (lo : UInt64) : Prop :=
  ∃ c₀ c₁ : Fin 8,
    window xs 0 = lo.toNat % 2^32 + 2^32*c₀.val ∧
    window xs 1 + c₀.val = lo.toNat / 2^32 + 2^32*c₁.val

private theorem lowWindows_iff (a b c d e : Nat) (lo : UInt64) :
    let xs := [a,b,c,d,e]
    LowWindows xs lo ↔ lo.toNat = xs.sum % 2^64 := by
  intro xs
  have := lo.toNat_lt
  have hsum : (window xs 0 + 2^32*window xs 1) % 2^64 = xs.sum % 2^64 := by
    simp only [xs,window,List.map_cons,List.map_nil,List.sum_cons,List.sum_nil]
    omega
  rw [← hsum]
  constructor
  · rintro ⟨c₀,c₁,h₀,h₁⟩
    omega
  · intro h
    let c₀ := window xs 0 / 2^32
    let c₁ := (window xs 1 + c₀) / 2^32
    have bound (j carry : Nat) (hc : carry ≤ 4) : (window xs j + carry) / 2^32 ≤ 4 := by
      simp only [xs,window,List.map_cons,List.map_nil,List.sum_cons,List.sum_nil]
      omega
    have h₀ : c₀ ≤ 4 := bound 0 0 (by decide)
    have h₁ : c₁ ≤ 4 := bound 1 c₀ h₀
    refine ⟨⟨c₀,by omega⟩,⟨c₁,by omega⟩,?_⟩
    dsimp only [c₁,c₀]
    omega

private theorem truncate_tiles (a b u v w : Nat) :
    (a*u + 2^24*(a*v) + 2^48*(a%2^16*w) + 2^32*(b*u) +
      2^56*(b%2^8*(v%2^8))) % 2^64 =
    ((a + 2^32*b) * (u + 2^24*v + 2^48*w)) % 2^64 := by
  have hw : a*w = a%2^16*w + 2^16*(a/2^16*w) := by
    rw [← Nat.mul_assoc, ← Nat.add_mul, Nat.mod_add_div]
  have hv : b*v = b%2^8*(v%2^8) + 2^8*(b/2^8*v + b%2^8*(v/2^8)) := by
    have h₁ := Nat.mod_add_div b (2^8)
    have h₂ := Nat.mod_add_div v (2^8)
    grind only
  have h : (a + 2^32*b) * (u + 2^24*v + 2^48*w) =
      a*u + 2^24*(a*v) + 2^48*(a*w) + 2^32*(b*u) + 2^56*(b*v) + 2^80*(b*w) := by
    grind only
  rw [h,hw,hv]
  omega

/-- The five Product links and six carry wires of RV64 MUL. No high
    product is existentially assumed. Each full link output is bounded
    even where the window only consumes its least significant bits. -/
def LowMulRows (x y lo : UInt64) : Prop :=
  let a := x.toNat % 2^32
  let b := x.toNat / 2^32
  let u := y.toNat % 2^24
  let v := y.toNat / 2^24 % 2^24
  let w := y.toNat / 2^48
  ∃ p q r s t,
    Tile 24 a u p ∧ Tile 24 a v q ∧ BoundedTile 16 16 (a%2^16) w r ∧
    Tile 24 b u s ∧ BoundedTile 8 8 (b%2^8) (v%2^8) t ∧
    LowWindows [p,2^24*q,2^48*r,2^32*s,2^56*t] lo

theorem lowMulRows_iff (x y lo : UInt64) : LowMulRows x y lo ↔ lo = x*y := by
  have := x.toNat_lt
  have := y.toNat_lt
  have ha : x.toNat % 2^32 < 2^32 := by omega
  have hb : x.toNat / 2^32 < 2^32 := by omega
  have hu : y.toNat % 2^24 < 2^24 := by omega
  have hv : y.toNat / 2^24 % 2^24 < 2^24 := by omega
  have hw : y.toNat / 2^48 < 2^16 := by omega
  have ha' : x.toNat % 2^32 % 2^16 < 2^16 := by omega
  have hb' : x.toNat / 2^32 % 2^8 < 2^8 := by omega
  have hv' : y.toNat / 2^24 % 2^24 % 2^8 < 2^8 := by omega
  simp only [LowMulRows,tile_iff ha hu (by decide),tile_iff ha hv (by decide),
    boundedTile_iff ha' hw (by decide),tile_iff hb hu (by decide),
    boundedTile_iff hb' hv' (by decide),exists_and_left,exists_eq_left,
    lowWindows_iff,List.sum_cons,List.sum_nil,Nat.add_zero,← Nat.add_assoc]
  rw [truncate_tiles,
    show x.toNat % 2^32 + 2^32*(x.toNat / 2^32) = x.toNat by omega,
    show y.toNat % 2^24 + 2^24*(y.toNat / 2^24 % 2^24) + 2^48*(y.toNat / 2^48) = y.toNat by omega,
    ← UInt64.toNat_inj,UInt64.toNat_mul]

/-- Factored specification of the dividend sum. The fused form
    includes the remainder directly in the product windows. -/
def ExactSum (lo r x : UInt64) : Prop :=
  ∃ mid : Bool,
    lo.toNat % 2^32 + r.toNat % 2^32 = x.toNat % 2^32 + 2^32 * mid.toNat ∧
    lo.toNat / 2^32 + r.toNat / 2^32 + mid.toNat = x.toNat / 2^32

theorem exactSum_iff (lo r x : UInt64) :
    ExactSum lo r x ↔ lo.toNat + r.toNat = x.toNat := by
  constructor
  · rintro ⟨mid, low, high⟩
    omega
  · intro h
    by_cases carry : lo.toNat % 2^32 + r.toNat % 2^32 < 2^32
    · exact ⟨false, by simp only [Bool.toNat_false]; omega⟩
    · exact ⟨true, by simp only [Bool.toNat_true]; omega⟩

/-- The unsigned magnitude check shared by DIV, DIVU, REM and REMU
    after operand extension and before sign correction. The top half of
    the six-link product is zero. A zero divisor forces all quotient bits. -/
def DivisionRows (x b q r : UInt64) : Prop :=
  (∃ lo, ProductRows q b lo 0 ∧ ExactSum lo r x) ∧
  (if b.toNat = 0 then q.toNat = 2^64 - 1 else r.toNat < b.toNat)

theorem divisionRows_iff (x b q r : UInt64) :
    DivisionRows x b q r ↔
      q.toNat = (if b.toNat = 0 then 2^64 - 1 else x.toNat / b.toNat) ∧
      r.toNat = x.toNat % b.toNat := by
  have hx := x.toNat_lt
  have sum : (∃ lo, ProductRows q b lo 0 ∧ ExactSum lo r x) ↔
      q.toNat * b.toNat + r.toNat = x.toNat := by
    simp only [productRows_iff, exactSum_iff, and_assoc, exists_eq_left,
      UInt64.toNat_mul, show (0 : UInt64).toNat = 0 by rfl]
    omega
  unfold DivisionRows
  rw [sum]
  by_cases hb : b.toNat = 0
  · simp [hb, eq_comm, and_comm]
  simp only [hb, ↓reduceIte]
  have pos := Nat.pos_of_ne_zero hb
  have decomp := Nat.mod_add_div x.toNat b.toNat
  constructor
  · rintro ⟨eq, lt⟩
    have hq : x.toNat / b.toNat = q.toNat := by
      rw [← eq, Nat.add_comm, Nat.mul_comm, Nat.add_mul_div_left _ _ pos,
        Nat.div_eq_of_lt lt, Nat.zero_add]
    rw [hq, Nat.mul_comm] at decomp
    exact ⟨hq.symm, by omega⟩
  · rintro ⟨hq, hr⟩
    rw [hq, hr, Nat.mul_comm, Nat.add_comm]
    exact ⟨decomp, Nat.mod_lt _ pos⟩

/-- Division combines the remainder and the six shifted products in
    the same windows. Even with seven summands, three bits suffice. -/
private theorem fusedCarry (a b c d e f r j carry : Nat) (h : carry ≤ 6) :
    (window [a,b,c,d,e,f,r] j + carry) / 2^32 ≤ 6 := by
  simp only [window, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil]
  omega

theorem fusedWindows_iff (a b c d e f : Nat) (r x : UInt64)
    (h : ∀ z ∈ [a,b,c,d,e,f], z < 2^128) :
    let xs := [a,b,c,d,e,f,r.toNat]
    Windows xs x 0 ↔ xs.sum = x.toNat := by
  intro xs
  have rb := r.toNat_lt
  have xb := x.toNat_lt
  have bound : ∀ z ∈ xs, z < 2^128 := by
    intro z hz
    simp [xs] at hz
    by_cases he : z = r.toNat
    · omega
    · exact h z (by simp; grind)
  have sum := reassemble xs bound
  simp only [Windows, show (0 : UInt64).toNat = 0 by rfl]
  constructor
  · rintro ⟨_,_,_,h₀,h₁,h₂,h₃⟩
    omega
  · intro hx
    let c₀ := (window xs 0 + 0) / 2^32
    let c₁ := (window xs 1 + c₀) / 2^32
    let c₂ := (window xs 2 + c₁) / 2^32
    have h₀ : c₀ ≤ 6 := fusedCarry a b c d e f _ 0 0 (by decide)
    have h₁ : c₁ ≤ 6 := fusedCarry a b c d e f _ 1 c₀ h₀
    have h₂ : c₂ ≤ 6 := fusedCarry a b c d e f _ 2 c₁ h₁
    refine ⟨⟨c₀,by omega⟩,⟨c₁,by omega⟩,⟨c₂,by omega⟩,?_⟩
    dsimp only [c₂,c₁,c₀]
    omega

/-- The quotient count equation forces all 64 bits exactly when
    the divisor is zero and imposes no other restriction. -/
theorem quotientCount_iff (count : Nat) (zero : Bool) (hc : count ≤ 64) :
    (∃ slack : Fin 128, count = 64 * zero.toNat + slack.val) ↔
      (zero = true → count = 64) := by
  cases zero
  · exact ⟨fun _ h => by contradiction, fun _ => ⟨⟨count,by omega⟩,by simp⟩⟩
  · simp only [Bool.toNat_true, Nat.mul_one, true_implies]
    exact ⟨fun ⟨_,h⟩ => by omega, fun h => ⟨0,by simp [h]⟩⟩

end Mul

def chunks (base bits : Nat) : Array OneHotChunkSpec :=
  (Array.range ((bits+1)/2)).map fun i => ⟨base + 4*i,(min 2 (bits-2*i)).toUInt8⟩

/-- Each pair of address bits occupies four planes. A trailing single
    bit occupies exactly two. The last chunk ends at the next field. -/
theorem chunks_layout (base bits i : Nat) (hi : i < (chunks base bits).size) :
    let c := (chunks base bits)[i]
    c.baseWire = base + 4*i ∧
      c.baseWire + 2^c.logWidth.toNat = base + 2 * min bits (2*i+2) := by
  have bound : i < (bits+1)/2 := by simpa [chunks] using hi
  simp only [chunks, Array.getElem_map, Array.getElem_range]
  by_cases h : 2 ≤ bits-2*i
  · rw [Nat.min_eq_left h, Nat.min_eq_right (show 2*i+2 ≤ bits by omega)]
    change True ∧ base + 4*i + 4 = _
    exact ⟨trivial, by omega⟩
  · rw [show min 2 (bits-2*i) = 1 by omega, Nat.min_eq_left (show bits ≤ 2*i+2 by omega)]
    change True ∧ base + 4*i + 2 = _
    exact ⟨trivial, by omega⟩

private def signed (x n : Nat) : Int64 :=
  if x.testBit (n-1) then (Int.ofNat x - 2^n).toInt64 else x.toInt64

/-- Tags keep the opcode, significant funct3, subtraction / arithmetic
    shift bit, and M selector. Zero is reserved for non-instructions. -/
private def tag (op f hi : Nat) : Nat := Id.run do
  let base := op + f*128
  if [0x37,0x17,0x6f].contains op then return op
  if op == 0x67 && f == 0 || op == 0x63 && f != 2 && f != 3 ||
     op == 3 && f < 7 || op == 0x23 && f < 4 then return base
  unless [0x13,0x1b,0x33,0x3b].contains op do return 0
  let reg := op.testBit 5
  let word := op.testBit 3
  if reg && hi == 1 then return if word && 0 < f && f < 4 then 0 else base + 2048
  if word && ![0,1,5].contains f then return 0
  if !reg && f != 1 && f != 5 then return base
  let top := if !reg && !word then hi/2*2 else hi
  if top == 0 then return base
  return if top == 32 && (f == 5 || reg && f == 0) then base + 1024 else 0

/-- Decode the tag, register numbers and immediate used to build the slots.
    Only the PC and direct successor are stored in the fetch ROM. -/
def decode (x : Nat) : Array Int64 :=
  let op := x%128
  let reg := fun i => (x >>> i)%32
  let hi := x >>> 25
  let imm :=
    if op == 0x37 || op == 0x17 then signed (x / 4096 * 4096) 32
    else if op == 0x23 then signed (hi*32 + reg 7) 12
    else if op == 0x63 then
      signed ((x >>> 31)*4096 + (x >>> 7)%2*2048 + hi%64*32 + (x >>> 8)%16*2) 13
    else if op == 0x6f then
      signed ((x >>> 31)*1048576 + (x >>> 12)%256*4096 +
        (x >>> 20)%2*2048 + (x >>> 21)%1024*2) 21
    else signed (x >>> 20) 12
  let rd := if op == 0x23 || op == 0x63 then 0 else reg 7
  #[(tag op ((x >>> 12)%8) hi).toInt64,rd.toInt64,(reg 15).toInt64,(reg 20).toInt64,
    imm.toUInt64.toUInt32.toNat.toInt64]

private def program (code : ByteArray) (width : Nat) : Array (Array Int64) := Id.run do
  let mut cols := Array.replicate 5 (Array.replicate (2^width) 0)
  for i in [:code.size/4] do
    let mut x := 0
    for j in [:4] do x := x + (code[4*i+j]!.toNat <<< (8*j))
    let values := decode x
    for k in [:5] do cols := cols.modify k (·.set! i values[k]!)
  return cols

private abbrev Word := Array Wire
private abbrev Terms := Array (Wire × Int8)

private def wires (base : Wire) (n := 64) : Word := (Array.range n).map (base+·)
private def lit (x : Nat) (n := 64) : Word := (Array.range n).map fun i => (x.testBit i).toNat
private def sext (x : Word) : Word := x ++ Array.replicate (64-x.size) x.back!
private def row (xs : Terms) (kind := RowKind.linear) : Gen Unit :=
  modify fun t => {t with constraints := t.constraints.push ⟨xs,kind⟩}
private def term (w : Wire) (k : Int8) (s := 0) := Weighted.packTerm w k s
private def op (o : BitSliceOp) : Gen Unit :=
  modify fun t => {t with forwardSchedule := t.forwardSchedule.push o}
private def alloc (n := 1) : Gen Wire := do
  let w := (← get).numWires
  modify fun t => {t with numWires := w+n}
  return w

private def same (x y : Word) : Gen Unit := do
  for k in [:((x.size+31)/32)] do
    let mut eq := #[]
    for i in [:min 32 (x.size-32*k)] do
      let j := 32*k+i
      if x[j]! != y[j]! then eq := eq ++ #[term x[j]! 1 i,term y[j]! (-1) i]
    unless eq.isEmpty do row eq .weighted

private def digit (cs : Array OneHotChunkSpec) (base : Wire) : Gen Unit := do
  let mut w := base
  for c in cs do
    for i in [:c.logWidth.toNat] do
      let mut eq : Terms := #[]
      for v in [:2^c.logWidth.toNat] do
        if v.testBit i then eq := eq.push (c.baseWire+v,1)
      row (eq.push (w,-1))
      w := w+1

-- When z is already a port, majority computes just the carry. A fresh
-- result uses SkipAdd. The limb equation is identical in both cases.
private def add (x y : Word) (cin := 0) (sub := false)
    (output : Option Word := none) (limbs := 2) : Gen (Word × Wire) := do
  let scratch := (← get).publicTies+2
  let mut carry := cin
  let mut z := output.getD (lit 0)
  for j in [:limbs] do
    let d ← alloc (if output.isSome then 1 else 33)
    let cout := if output.isSome then d else d+32
    let mut eq := #[term carry 1,term cout (-1) 32]
    if sub then eq := eq ++ #[term 1 1 32,term 1 (-1)]
    for i in [:32] do
      let k := 32*j+i
      let a := x[k]!
      let b := y[k]!
      let next := if i == 31 then cout else scratch
      if sub then op (.not (scratch+1) b)
      let rhs := if sub then scratch+1 else b
      if output.isSome then op (.maj3 next a rhs carry)
      else
        op (.skipAdd (d+i) next (fullInputs a rhs carry 0))
        z := z.set! k (d+i)
      eq := eq ++ #[term a 1 i,term b (if sub then -1 else 1) i,term z[k]! (-1) i]
      carry := next
    row eq .weighted
  return (z,carry)

/-- Two unsigned products with a shared output check a read without
    restricting the new value of a write. -/
theorem readMask_iff (read : Bool) (old new : Nat) :
    (∃ z, read.toNat * old = z ∧ read.toNat * new = z) ↔
      (read = true → old = new) := by
  cases read <;> simp [eq_comm]

/-- The low sixteen and negative high six slack bits exclude all bytes
    occupied by the image, including a partial last word. -/
theorem storeGap_iff (a gap : Nat) (ha : a < 2^22) (hg : gap ≤ 2^18) :
    (∃ lo hi : Nat, ∃ above : Bool, lo < 2^16 ∧ hi < 64 ∧
      a + 65536*hi = lo + above.toNat * (2^22 + gap)) ↔ a < 65536 ∨ 65536 + gap ≤ a := by
  constructor
  · rintro ⟨lo,hi,b,hl,hh,h⟩
    cases b <;> simp at h <;> omega
  · rintro (h|h)
    · exact ⟨a,0,false,h,by decide,by simp⟩
    · refine ⟨(a-gap)%65536,64-(a-gap)/65536,true,by omega,by omega,?_⟩
      simp
      omega

-- Each step commits a block ordinal, retirement prefix, leader,
-- length minus one and successor. The two counters use separate Twist lanes.
private def cycles := chunks 2 8
private def retire : TableSpec :=
  let t := {startTable "retire" 64 0 with onehotChunks := cycles}
  (digit cycles 18).run t |>.2

private def addressPairs : Array OneHotChunkSpec :=
  (Array.range 19).map fun i => ⟨2+2*i,1⟩

private def ram : TableSpec :=
  let t := {startTable "ram" 166 0 with onehotChunks := addressPairs}
  (do
    for c in addressPairs do
      row #[(c.baseWire,1),(c.baseWire+1,1),(1,-1)] : Gen Unit).run t |>.2

private def lanes : Array TwistMemSpec :=
  #[0,32].map fun j =>
    let delta := (Array.range 32).flatMap fun k =>
      let v := (2^k : Nat).toInt64
      #[(104+j+k,v),(40+j+k,-v)]
    ⟨if j == 0 then "ram" else "ram_hi",19,2,1,addressPairs,delta⟩

private def hints (n : Nat) : Gen Wire := do
  let w ← alloc n
  let h := (← get).numHints
  for i in [:n] do op (.hint (w+i) (h+i))
  modify fun t => {t with numHints := h+n}
  return w

private def exitTable : TableSpec :=
  (do
    let _ ← alloc 2
    let zeros ← alloc 64
    for i in [:64] do op (.xor (zeros+i) 0 0)
    same (wires zeros) (lit 0)
    let digest := #[0x241a51831a2ec40f,0x57af8dc2efbf8dab,0x8e249ad33d2032e6,0xd98250da66a4d7d9]
    for v in digest, i in [:4] do same (wires (2+64*i)) (lit v)
    let pc ← hints 9
    row (#[term 1 1 16] ++ ((Array.range 9).map fun i => term (pc+i) 1 (i+2)) ++
        ((Array.range 32).map fun i => term (258+i) (-1) i)) .weighted
    same (wires 290 32) (lit 0 32)
    same (wires 322) (lit 0)
    Ssa.finish 2626 : Gen Unit).run (startTable "exit" 0 2624) |>.2

private abbrev Columns := Array (Array Int64)
private def field (cols : Columns) (pc j : Nat) := cols[j]![pc]!.toInt.toNat

-- Sorted by (leader,length), as in the Rust column allocator.
-- The short final visit to PC 119 has its own sparse column.
private def blocks : Array (Nat × Nat × Nat) :=
  #[(0,3,3),(4,48,3),(48,81,3),(81,109,2),(109,119,3),
    (119,133,3),(119,172,2),(172,203,3)]

private def visits : Array Nat :=
  #[0,1,2] ++ Array.replicate 48 3 ++ #[4] ++ Array.replicate 64 6 ++
    #[7,2] ++ Array.replicate 48 3 ++ #[4] ++ Array.replicate 14 6 ++ #[5]

private structure Meta where
  addr : Nat := 0
  read : Array Nat := #[0,0]
  write : Nat := 0
  deriving Inhabited

private def imm64 (cols : Columns) (pc : Nat) : Nat :=
  (signed (field cols pc 4) 32).toUInt64.toNat

private def imageWord (image : ByteArray) (addr n : Nat) : Nat := Id.run do
  let mut x := 0
  for i in [:n] do x := x + (image[addr-65536+i]!.toNat <<< (8*i))
  return x

private def activeB (code : Nat) := [0x33,0x63,0x23].contains code

-- Compute address classes and live register prefixes independently from
-- the guest. The public path is fixed by the retirement schedule. Every
-- selected lane, image index and branch target is checked again below.
private def metadata (image : ByteArray) (cols : Columns) :
    Array Meta × Array (Array Nat) := Id.run do
  let mut starts := Array.replicate blocks.size #[]
  let mut pcs := #[]
  let mut info := #[]
  let mut regs := Array.replicate 32 0
  let mut ram : Std.HashMap Nat Nat := {}
  for block in visits do
    let (start,last,_) := blocks[block]!
    let cycle := pcs.size
    starts := starts.modify block (·.push cycle)
    for pc in [start:last] do
      pcs := pcs.push pc
      let tag := field cols pc 0
      let code := tag%128
      let rd := field cols pc 1
      let x := regs[field cols pc 2]!
      let y := regs[field cols pc 3]!
      let imm := imm64 cols pc
      let addr := (x+imm)%2^64
      info := info.push ({addr} : Meta)
      let mut z := 0
      if code == 0x37 then z := imm
      else if code == 0x17 then z := 65536+4*pc+imm
      else if code == 0x67 then z := 65536+4*pc+4
      else if code == 3 || code == 0x23 then
        let width := if tag.testBit 7 then 8 else 4
        if code == 0x23 then
          for i in [:width] do ram := ram.insert (addr+i) ((y >>> (8*i))%256)
        else if 65536 ≤ addr && addr+width ≤ 65536+image.size then z := imageWord image addr width
        else
          for i in [:width] do z := z + ((ram.getD (addr+i) 0) <<< (8*i))
      else if tag == 0x93 then z := x <<< (imm%64)
      else if tag == 0x29b then z := (x%2^32) >>> (imm%32)
      else if tag == 0x233 then z := x ^^^ y
      else if tag == 0x333 then z := x ||| y
      else if tag == 0x3b3 then z := x &&& y
      else z := x + if code == 0x33 then y else imm
      if [0x103,0x1b,0x29b].contains tag then z := (signed (z%2^32) 32).toUInt64.toNat
      if rd != 0 then regs := regs.set! rd (z%2^64)
  let mut need := Array.replicate 32 64
  for j in [:pcs.size] do
    let i := pcs.size-1-j
    let pc := pcs[i]!
    let tag := field cols pc 0
    let code := tag%128
    let rd := field cols pc 1
    let a := field cols pc 2
    let b := field cols pc 3
    let write := if rd == 0 then 0 else need[rd]!
    if rd != 0 then need := need.set! rd 0
    let n := if code == 0x1b then min write 32 else write
    let sh := field cols pc 4 % 64
    let x := if [3,0x23,0x63,0x67].contains code then 64
      else if tag == 0x93 then n-sh else if tag == 0x29b then min (n+sh) 32
      else if [0x13,0x1b,0x33].contains code then n else 0
    let y := if tag == 0x123 then 32 else if code == 0x33 then n else 64
    need := need.modify a (max x)
    if activeB code then need := need.modify b (max y)
    info := info.modify i fun m => {m with write,read := #[need[a]!,need[b]!]}
  return (info,starts)

private structure Slot where
  ports : Array Nat := #[0,0]
  widths : Array Nat := #[0,0]
  result : Word := #[]
  aux : Nat := 0
  load : Nat := 0
  base : Nat := 0
  digits : Nat := 0
  x : Word := #[]
  y : Word := #[]
  take : Nat := 0
  deriving Inhabited

private def branch (pc imm next take : Nat) : Gen Unit := do
  let mut eq := #[]
  for i in [:19] do
    if (pc+1).testBit i then eq := eq.push (term 1 1 (i+2))
    if i < 9 then eq := eq.push (term (next+i) (-1) (i+2))
  eq := eq.push (term take (-1) 2)
  for i in [:13] do
    if imm.testBit i then eq := eq.push (term take (if i == 12 then -1 else 1) i)
  row eq .weighted

private def blockSlots (image : ByteArray) (cols : Columns) (info : Array Meta)
    (starts : Array Nat) (start last table : Nat) (roms : Array ShoutRomSpec) :
    Gen (Array Slot × Array ShoutRomSpec × Array WireLink) := do
  let mut regs := (Array.replicate 32 #[]).set! 0 (lit 0)
  let mut defined := Array.replicate 32 last
  let mut slots : Array Slot := #[]
  let mut g : Ssa.Graph := {}
  let mut roots := #[]
  let mut rs := roms
  let mut links := #[]
  for pc in [start:last] do
    let tag := field cols pc 0
    let code := tag%128
    let rd := field cols pc 1
    let a := field cols pc 2
    let b := field cols pc 3
    let imm := imm64 cols pc
    let instances := starts.map fun i => info[i+(pc-start)]!
    let mut s : Slot := {}
    for r in [a,b], use in [![0x37,0x17].contains code,activeB code], j in [:2] do
      if use && regs[r]!.isEmpty then
        let n := instances.foldl (fun n m => max n m.read[j]!) 0
        if n > 0 then
          let w ← hints n
          s := {s with ports := s.ports.set! j w,widths := s.widths.set! j n}
          let (v,g') := (Ssa.external (wires w n ++ lit 0 (64-n))).run g
          regs := regs.set! r v
          g := g'
        else regs := regs.set! r (lit 0)
    let x := regs[a]!
    let y := regs[b]!
    let mut z := #[]
    if code == 0x37 then z := lit imm
    else if code == 0x17 then z := lit (65536+4*pc+imm)
    else if code == 0x63 || code == 0x67 then
      s := {s with aux := ← hints 9}
      if code == 0x63 then
        let (diff,g') := (Ssa.plus x y true).run g
        let (take,g'') := (diff.foldlM (Ssa.logic 6) 0).run g'
        g := g''
        s := {s with take}
        roots := roots.push take
      else
        s := {s with x}
        roots := roots ++ x
        z := lit (65536+4*pc+4)
    else if code == 3 || code == 0x23 then
      s := {s with x}
      roots := roots ++ x
      let n := if tag.testBit 7 then 64 else 32
      let lo := instances.foldl (fun v m => min v m.addr) (2^64)
      let hi := instances.foldl (fun v m => max v m.addr) 0
      if code == 3 && 65536 ≤ lo && hi+n/8 ≤ 65536+image.size then
        s := {s with base := lo}
        if lo == hi then z := sext (lit (imageWord image lo (n/8)) n)
        else
          let k := max 2 (((hi-lo)/(n/8)).log2+1)
          let load ← hints n
          let aux ← hints (2*k)
          let digits : Array OneHotChunkSpec := (Array.range k).map fun i => ⟨aux+2*i,1⟩
          modify fun t => {t with onehotChunks := t.onehotChunks ++ digits}
          let col := (Array.range (2^k)).map fun i => (imageWord image (lo+i*n/8) (n/8)).toInt64
          links := links.push (.rom rs.size 0 load n.toUInt8)
          rs := rs.push ⟨s!"image_rodata_{rs.size}",k.toUInt8,#[col],table,digits,rs.size⟩
          s := {s with load,aux,digits := k}
      else
        if code == 3 then s := {s with load := ← hints n}
        s := {s with aux := ← hints (if n == 64 then 19 else 20)}
      if code == 0x23 then
        s := {s with y := y.extract 0 n}
        roots := roots ++ s.y
      else if s.load != 0 then
        let (v,g') := (Ssa.external (sext (wires s.load n))).run g
        g := g'
        z := v
    else if tag == 0x93 || tag == 0x29b then
      let sh := imm%64
      z := (Array.range 64).map fun j =>
        if tag == 0x93 then (if j < sh then 0 else x[j-sh]!)
        else if j+sh < 32 then x[j+sh]! else 0
      if tag == 0x29b then z := sext (z.extract 0 32)
    else if [0x233,0x333,0x3b3].contains tag then
      let (v,g') := ((x.zip y).mapM fun (i,j) => Ssa.logic (tag/128) i j).run g
      g := g'
      z := v
    else
      let (v,g') := (Ssa.plus x (if code == 0x33 then y else lit imm)).run g
      g := g'
      z := if code == 0x1b then sext (v.extract 0 32) else v
    if rd != 0 then
      regs := regs.set! rd z
      defined := defined.set! rd pc
    slots := slots.push s
  for r in [:32] do
    let pc := defined[r]!
    if pc == last then continue
    let n := starts.foldl (fun v i => max v info[i+(pc-start)]!.write) 0
    if n != 0 then
      roots := roots ++ regs[r]!.extract 0 n
      slots := slots.modify (pc-start) fun s => {s with result := regs[r]!.extract 0 n ++ lit 0 (64-n)}
  let ws ← Ssa.lower g roots
  for pc in [start:last] do
    let s := slots[pc-start]!
    let imm := imm64 cols pc
    let tag := field cols pc 0
    let x := s.x.map (ws[·]!)
    if tag == 0xe3 then branch pc imm s.aux ws[s.take]!
    else if tag == 0x67 then
      let low ← alloc
      op (.xor low x[0]! (imm%2))
      let _ ← add x (lit imm) 0 false (some (#[low,0] ++ wires s.aux 9 ++ lit 32 53))
    else if !x.isEmpty then
      let mut target := lit 0
      if s.base != 0 then
        for k in [:s.digits] do target := target.set! (2+k) (s.aux+2*k+1)
      else
        if !tag.testBit 7 then target := target.set! 2 (s.aux+19)
        for k in [:19] do target := target.set! (3+k) (s.aux+k)
      let _ ← add x (lit (imm+2^64-s.base)) 0 false (some target)
    slots := slots.set! (pc-start) {s with result := s.result.map (ws[·]!), y := s.y.map (ws[·]!)}
  return (slots,rs,links)

private def alu (image : ByteArray) (cols : Columns) (info : Array Meta) (starts : Array (Array Nat)) :
    Array (Array Slot) × Array ShoutRomSpec × Array WireLink × Array TableSpec := Id.run do
  let mut tables := #[(alloc 2).run (startTable "alu_step" 0 0) |>.2,
    (alloc 2).run (startTable "alu_sparse" 0 0) |>.2]
  let mut slots := #[]
  let mut roms := #[]
  let mut links := #[]
  for (start,last,id) in blocks, visitsOfBlock in starts do
    let some prev := tables[id-2]? | unreachable!
    let ((ss,rs,ls),t) := (blockSlots image cols info visitsOfBlock start last id roms).run prev
    tables := tables.set! (id-2) t
    slots := slots.push ss
    roms := rs
    links := links ++ ls
  return (slots,roms,links,tables.map fun t => ((Ssa.finish 2).run t).2)

private abbrev Interval := Nat × Nat × Nat × Nat × Nat × UInt64

-- Strides always advance both physical row numbers. Keep the order in
-- which distinct runs first appear, even across interleaved columns.
private def extendRun : WireLink → WireLink → Option WireLink
  | .pin a n v, .pin b _ _ =>
    if b.row > a.row then some (.pinStride a n v 2 (b.row-a.row)) else none
  | .pinStride a n v k s, .pin b _ _ =>
    if k < 65535 && b.row == a.row+s*k then some (.pinStride a n v (k+1) s) else none
  | .copy a b n, .copy c d _ =>
    if c.row > a.row && d.row > b.row then
      some (.copyStride a b n 2 (c.row-a.row) (d.row-b.row)) else none
  | .copyStride a b n k s t, .copy c d _ =>
    if k < 65535 && c.row == a.row+s*k && d.row == b.row+t*k then
      some (.copyStride a b n (k+1) s t) else none
  | _,_ => none

private def coalesce (edges : Array (WireLink × Nat)) : Array WireLink := Id.run do
  let mut last : Std.HashMap Interval Nat := {}
  let mut runs : Array WireLink := #[]
  for (edge,pc) in edges do
    let key : Interval := match edge with
      | .pin a n v => (a.table,a.wire,0,0,n.toNat,v)
      | .copy a b n => (a.table,a.wire,b.table,b.wire,n,pc.toUInt64)
      | _ => unreachable!
    if let some j := last[key]? then
      if let some prev := runs[j]? then
        if let some new := extendRun prev edge then
          runs := runs.set! j new
          continue
    last := last.insert key runs.size
    runs := runs.push edge
  return runs

private abbrev Source := Nat × Nat × Word

-- Split an arbitrary wire vector into maximal contiguous copies.
private def copies (src : Source) (dst : Port) (n := 64) : Array WireLink := Id.run do
  let (id,j,x) := src
  let mut links := #[]
  let mut start := 0
  for i in [1:n+1] do
    if i == n || x[i]! != x[i-1]! + 1 then
      links := links.push (.copy ⟨id,j,x[start]!⟩ {dst with wire := dst.wire+start} (i-start))
      start := i
  return links

private def control (cols : Columns) : Option (Array WireLink) := do
  let mut edges : Array (WireLink × Nat) := #[]
  let mut retired := 0
  let mut lastStart := 0
  for index in visits, step in [:visits.size] do
    let (start,last,_) := blocks[index]!
    lastStart := retired
    retired := retired + (last-start)
    for i in [start:last] do
      let tag := field cols i 0
      guard ([0x13,0x17,0x1b,0x33,0x37,0x67,0x93,0xe3,0x103,0x123,0x183,0x1a3,
              0x233,0x29b,0x333,0x3b3].contains tag)
      if i+1 < last then guard (tag != 0xe3 && tag != 0x67)
    edges := edges.push (.pin ⟨0,step,39⟩ 18 (start+512*(last-start-1)).toUInt64,0)
    let tag := field cols (last-1) 0
    if tag != 0xe3 && tag != 0x67 then edges := edges.push (.pin ⟨0,step,57⟩ 9 last.toUInt64,0)
  guard (retired == 7000)
  return #[.memory 0 18 8,.memory 1 26 13,
    .pin ⟨0,visits.size-1,26⟩ 13 lastStart.toUInt64] ++ coalesce edges

private def wire (cols : Columns) (info : Array Meta) (slots : Array (Array Slot)) :
    Array WireLink × Array Source × Nat := Id.run do
  let mut edges : Array (WireLink × Nat) := #[]
  let mut regs : Array Source := Array.replicate 32 (4,0,wires 2628)
  let mut cnt := Array.replicate blocks.size 0
  let mut mem := 0
  let mut cycle := 0
  for index in visits, step in [:visits.size] do
    let (start,last,id) := blocks[index]!
    let j := cnt[index]!
    cnt := cnt.set! index (j+1)
    let port := fun w => Port.mk id j w
    for i in [start:last], s in slots[index]! do
      let opcode := field cols i 0
      let code := opcode%128
      if code == 0x63 || code == 0x67 then
        edges := edges.push (.copy (port s.aux) ⟨0,step,57⟩ 9,0)
      let m := info[cycle]!
      cycle := cycle+1
      for r in [field cols i 2,field cols i 3], w in s.ports, n in m.read, width in s.widths do
        if w != 0 then
          for link in copies regs[r]! (port w) n do edges := edges.push (link,0)
          if n < width then edges := edges.push (.pin (port (w+n)) (width-n).toUInt8 0,0)
          if n == 64 then regs := regs.set! r (id,j,wires w)
      if (code == 3 || code == 0x23) && s.base == 0 then
        let cell := fun off => Port.mk 1 mem (40+off)
        let width := if opcode.testBit 7 then 64 else 32
        let off := m.addr%8*8
        if width == 32 then edges := edges.push (.pin (port (s.aux+19)) 1 (off/32).toUInt64,0)
        edges := edges.push (.pin (port (s.aux+13)) 6 (m.addr/65536).toUInt64,0)
        for k in [:19] do
          edges := edges.push (.copy (port (s.aux+k)) ⟨1,mem,3+2*k⟩ 1,0)
        if code == 3 then
          edges := edges ++ #[(.copy (cell off) (port s.load) width,0),
            (.copy (cell 0) (cell 64) 64,i)]
        else
          for link in copies (id,j,s.y) (cell (64+off)) width do edges := edges.push (link,s.aux)
          if width == 32 then
            let other := 32-off
            edges := edges.push (.copy (cell other) (cell (64+other)) 32,i)
        mem := mem+1
      let rd := field cols i 1
      if rd != 0 && !s.result.isEmpty then regs := regs.set! rd (id,j,s.result)
  return (coalesce edges,regs,mem)

def rv64im (code : ByteArray) : Option SrelBundle := do
  guard (code.size == 1192)
  let cols := program code 9
  let mut bindings ← control cols
  let (info,starts) := metadata code cols
  let (slots,roms,reads,tables) := alu code cols info starts
  let (routes,regs,last) := wire cols info slots
  for i in [last:last+4] do
    let address := 0x300000/8+(i-last)
    let mut pairs := 0
    for k in [:19] do pairs := pairs + 2^(2*k+(address.testBit k).toNat)
    bindings := bindings ++ #[.pin ⟨1,i,2⟩ 38 pairs.toUInt64, .pin ⟨1,i,104⟩ 64 0]
  bindings := bindings ++ #[.memory 2 40 32,.memory 3 72 32] ++ reads ++ routes
  bindings := bindings.push (.copy ⟨0,visits.size-1,57⟩ ⟨4,0,2692⟩ 9)
  for reg in regs, i in [:32] do
    bindings := bindings ++ copies reg ⟨4,0,322+64*i⟩
  for i in [:4] do
    bindings := bindings.push (.copy ⟨1,last+i,40⟩ ⟨4,0,2370+64*i⟩ 64)
  let step : TwistMemSpec := ⟨"block_step",1,1,0,#[⟨0,1⟩],#[(1,1)]⟩
  let length := #[(1,1)] ++ ((Array.range 9).map fun i => (48+i,(2^i : Nat).toInt64))
  let clock : TwistMemSpec := ⟨"retirement_index",1,1,0,#[⟨0,1⟩],length⟩
  let region : Region := ⟨0,cycles,wires 39 9,wires 57 9⟩
  return {
    name := "rv64im/sha256", tables := #[retire,ram] ++ tables ++ #[exitTable]
    shoutRoms := roms, twistMemories := #[step,clock] ++ lanes
    hotwire := some ⟨#[region],#[],bindings⟩ }

/-- In a fused row, hints and computed wires can alternate. -/
def digitHint (t : TableSpec) (c : OneHotChunkSpec) : Nat :=
  (t.forwardSchedule.findSome? fun op => match op with
    | .hint w h => if w == c.baseWire then some h else none
    | _ => none).getD 0

/-- First packed rows of the two ALU tables for the SHA prefix.
    These are input examples only. Neither table synthesis nor the
    verifier key reads them. Omit zero limbs of the little-endian rows. -/
private def sampleWords (name : String) : Array (Nat × UInt64) :=
  if name == "alu_step" then #[
    (0,0x1ffed8),(1,0x380bffd300000000),(2,0x3ffd361626),(3,0xa00000000bffd700),
    (4,0x1fff983ffdb3ffd),(5,0x3ccce51000000000),(6,0xf5d0a00000000d41),(7,0xca4fe0000000176c),
    (8,0xad11800000000a21),(9,0x7b35600000001360),(10,0x19a32000000003f0),(11,0xde6e400000000b7c),
    (12,0x206d00000000078d),(13,0x45f3000000000000),(14,0x3ffd30aaa851),(15,0xa6c2c4c700000000),
    (16,0x14a9fea747ff),(17,0x208d0000),(18,0xee000)]
  else if name == "alu_sparse" then #[
    (0,0x40000004),(1,0x2001800),(2,0x7fffe00),(3,0x3fffe0000000),
    (4,0xfffe800000000000),(5,0x1),(6,0xffff0),(7,0x7fff600000),
    (8,0x3fffa0000000000),(9,0xc800000000000000),(10,0x1fff),(11,0xfffe0000),
    (12,0x7ffee00000000),(13,0xff60000000000000),(14,0x3f),(15,0x1fffa80),
    (16,0xfffd0000000),(17,0x7ffe600000000000),(18,0x9efff41ffe8bffd2),(19,0x82343ffce7ff),
    (20,0xfff3800000000),(21,0xfe99ffe980000000),(22,0xffeadffea1ffea5f),(23,0xdffeb1ffeb5ffea9),
    (24,0xc1ffec5ffeb9ffeb),(25,0xed5ffec9ffecdffe),(26,0xfff385ffed1ff),(27,0x81b400000000),
    (28,0x2df0668c80000000),(29,0xfc1ecd580000000),(30,0xcd82b80000000000),(31,0x2887293fffffffff),
    (32,0xd4e9ffe700000000),(33,0xff3ffffffffe953f),(34,0x78dde6e4f),(35,0xffbb67ae857ffa00),
    (36,0x4f333bffd1ffffff),(37,0x9ffe900000000350),(38,0x1380cce1364cbac5),(39,0x869dc55f61e44a64),
    (40,0x3c8f396a5d169237),(41,0x5209d4b84795e086),(42,0x37ced5d9e05bf5ba),(43,0x34e68859541b8c16),
    (44,0xc0000),(45,0x34935b3800018000),(46,0x6e178b3a5800041),(47,0x5c0017bd43c93800),
    (48,0x8000bfffffffe6c1),(49,0x38000bec484841),(50,0x6d8000000007e0f8),(51,0x16f83400252349),
    (52,0x2587d225000000),(53,0x38000d8000c00000),(54,0x400),(55,0xc)]
  else #[]

def smokeHints (t : TableSpec) : Array Bool := Id.run do
  let mut hs := Array.replicate t.numHints false
  let words := sampleWords t.name
  if words.isEmpty then
    for c in t.onehotChunks do hs := hs.set! (digitHint t c) true
  for (index,value) in words do
    for i in [:64] do
      if value.toNat.testBit i then hs := hs.set! (64*index+i) true
  return hs

private def flipDigit (t : TableSpec) (c : OneHotChunkSpec) : Array Bool :=
  let hs := smokeHints t
  let i := digitHint t c
  hs.set! i (!hs[i]!)

/-- Local smoke check for one VM table: schedule validity, non-empty matrix,
    and positive + negative one-hot satisfaction when chunks are present. -/
def checkTableSmoke (t : TableSpec) : Bool :=
  if !(checkSchedule t && !t.constraints.isEmpty) then false
  else
    match t.onehotChunks[0]? with
    | none => true
    | some c =>
      let hints := smokeHints t
      checkForwardSatisfiesMatrix t #[] hints &&
        !checkForwardSatisfiesMatrix t #[] (flipDigit t c)

/-- Local smoke rows for the VM tables. Full traces also check the
    register, memory, instruction and temporal links. -/
def checkTables (vm : SrelBundle) : Bool :=
  vm.tables.all checkTableSmoke

/-! ## Forward-Schedule-to-Matrix Satisfaction Equivalences for RV64IM VM Primitives -/

/-- Exact forward-to-matrix equivalence for `Vm.inv` (`op (.not d a)` vs `#[(d,1),(a,1),(1,-1)]`). -/
theorem vm_not_forward_iff_matrix (a d : Bool) :
    d = !a ↔ (d.toNat : Int) + (a.toNat : Int) - 1 = 0 := by
  cases a <;> cases d <;> decide

/-- Exact forward-to-matrix equivalence for `Vm.prod` (`op (.and d a b)` vs `product a b`). -/
theorem vm_and_forward_iff_matrix (a b d : Bool) :
    d = (a && b) ↔ (d.toNat : Int) = (a.toNat : Int) * (b.toNat : Int) := by
  cases a <;> cases b <;> cases d <;> decide

/-- Exact forward-to-matrix equivalence for `Vm.anyBit` (`op (.maj3 d a b 1)` vs
    `#[(a,1),(b,1),(d,-1)] (.product a b)`). -/
theorem vm_or_forward_iff_matrix (a b d : Bool) :
    d = majority a b true ↔
      d = (a || b) ∧ (a.toNat : Int) + (b.toNat : Int) - (d.toNat : Int) = (a.toNat : Int) * (b.toNat : Int) := by
  cases a <;> cases b <;> cases d <;> decide

/-- The shifted byte and its spill have disjoint support. -/
theorem vm_disjoint_xor_forward_iff_matrix (a b d : Bool) (hdisj : (a && b) = false) :
    d = (a ^^ b) ↔ (a.toNat : Int) + (b.toNat : Int) - (d.toNat : Int) = 0 := by
  cases a <;> cases b <;> cases d <;> simp_all

/-- Disjoint products express a conditional selection. -/
theorem vm_select_forward_iff_matrix (c a b d : Bool) :
    let nc := !c
    let p1 := c && a
    let p0 := nc && b
    (p1 && p0) = false ∧
    (d = (p1 ^^ p0) ↔
      d = (if c then a else b) ∧ (p1.toNat : Int) + (p0.toNat : Int) - (d.toNat : Int) = 0) := by
  cases c <;> cases a <;> cases b <;> cases d <;> decide

/-- The register shifter evaluates its selection with a temporary XOR
    and checks the second product directly against the result. -/
theorem vm_mux_iff (c a b d : Bool) :
    d = majority a b (c ^^ b) ↔
      d = (if c then a else b) ∧
      ((c && a).toNat : Int) + b.toNat - d.toNat = (c && b).toNat := by
  decide +revert +kernel

/-- The result and the single carry uniquely encode XOR. -/
theorem vm_xor_iff (a b r p : Bool) :
    (a.toNat : Int) + b.toNat - 2*p.toNat - r.toNat = 0 ↔
      r = (a ^^ b) ∧ p = (a && b) := by
  decide +revert +kernel

/-- Exact bit-sliced `skipAdd` ripple-carry forward schedule executed by `Vm.add` on `k` bits. -/
def rippleAdd (a b : Nat → Bool) : Nat → Bool → (Nat → Bool) × Bool
  | 0, cin => (fun _ => false, cin)
  | k + 1, cin =>
    let (zPrev, cPrev) := rippleAdd a b k cin
    let (sumBit, nextCarry) :=
      skip majority (fun p q r => p ^^ q ^^ r) (fullInputs (a k) (b k) cPrev false)
    (fun i => if i = k then sumBit else zPrev i, nextCarry)

/-- Unsigned integer value of the low `k` Boolean bits `∑_{i < k} 2^i * x(i)`. -/
def bitsVal (x : Nat → Bool) : Nat → Nat
  | 0 => 0
  | k + 1 => bitsVal x k + 2^k * (x k).toNat

private theorem bitsVal_lt (x : Nat → Bool) : ∀ k, bitsVal x k < 2^k
  | 0 => by simp [bitsVal]
  | k + 1 => by
    have ih := bitsVal_lt x k
    rw [bitsVal, Nat.pow_succ]
    cases x k <;> simp <;> omega

private theorem bitsVal_congr (f g : Nat → Bool) :
    ∀ k, (∀ i, i < k → f i = g i) → bitsVal f k = bitsVal g k
  | 0, _ => rfl
  | k + 1, h => by
    simp only [bitsVal, h k (Nat.lt_succ_self k)]
    rw [bitsVal_congr f g k (fun i hi => h i (Nat.lt_succ_of_lt hi))]

private theorem rippleAdd_sound (a b : Nat → Bool) :
    ∀ k cin,
      let (z, cout) := rippleAdd a b k cin
      bitsVal z k + 2^k * cout.toNat = cin.toNat + bitsVal a k + bitsVal b k
  | 0, cin => by simp [rippleAdd, bitsVal]
  | k + 1, cin => by
    have ih := rippleAdd_sound a b k cin
    dsimp only [rippleAdd]
    generalize hprev : rippleAdd a b k cin = prev at ih ⊢
    rcases prev with ⟨zPrev, cPrev⟩
    dsimp only at ih ⊢
    have hbv : ∀ s : Bool, bitsVal (fun i => if i = k then s else zPrev i) k = bitsVal zPrev k :=
      fun s => bitsVal_congr _ _ k (fun i hi => by simp [show i ≠ k by omega])
    simp only [bitsVal, ↓reduceIte, hbv]
    rw [Nat.pow_succ]
    have step := congrArg (2^k * ·) (skip_full (a k) (b k) cPrev)
    simp only [skip, Nat.mul_add, ← Nat.mul_assoc] at step ⊢
    omega

private theorem bitsVal_inj (f g : Nat → Bool) :
    ∀ k, bitsVal f k = bitsVal g k → ∀ i, i < k → f i = g i
  | 0, _, _, hi => by omega
  | k + 1, heq, i, hi => by
    simp only [bitsVal] at heq
    have hf := bitsVal_lt f k
    have hg := bitsVal_lt g k
    have htop_b : f k = g k := by
      cases hf_k : f k <;> cases hg_k : g k <;> simp [hf_k, hg_k] at heq ⊢ <;> omega
    have hlo : bitsVal f k = bitsVal g k := by
      rw [htop_b] at heq
      cases g k <;> simp at heq <;> omega
    by_cases hik : i = k
    · subst hik; exact htop_b
    · exact bitsVal_inj f g k hlo i (by omega)

/-- **Forward-Schedule-to-Weighted-Matrix Equivalence for `Vm.add` (`k`-bit `skipAdd` limb)**:
    Executing the `k`-bit `BitSliceOp.skipAdd` ripple-carry schedule produces `(z, cout)` **if and only if**
    the single weighted integer row `cin + ∑_{i<k} (a_i + b_i - z_i) * 2^i - 2^k * cout = 0` holds over `ℤ`. -/
theorem rippleAdd_forward_iff_weighted (k : Nat) (a b z : Nat → Bool) (cin cout : Bool) :
    ((∀ i, i < k → z i = (rippleAdd a b k cin).1 i) ∧ cout = (rippleAdd a b k cin).2) ↔
    ((cin.toNat : Int) + (bitsVal a k : Int) + (bitsVal b k : Int) -
      (bitsVal z k : Int) - ((2 : Int)^k) * (cout.toNat : Int) = 0) := by
  have hsound := rippleAdd_sound a b k cin
  have hz_lt := bitsVal_lt z k
  have hr_lt := bitsVal_lt (rippleAdd a b k cin).1 k
  have hpow : ((2 : Nat)^k : Int) = (2 : Int)^k := Int.natCast_pow 2 k
  constructor
  · rintro ⟨hz, hcout⟩
    have hbv : bitsVal z k = bitsVal (rippleAdd a b k cin).1 k := bitsVal_congr z _ k hz
    rw [hbv, hcout]
    cases hc : (rippleAdd a b k cin).2 <;> simp [hc] at hsound ⊢ <;> omega
  · intro heq
    have hnat : bitsVal z k + 2^k * cout.toNat =
        bitsVal (rippleAdd a b k cin).1 k + 2^k * (rippleAdd a b k cin).2.toNat := by
      cases hc : cout <;> simp [hc, ← hpow] at heq ⊢ <;> omega
    have hco : cout = (rippleAdd a b k cin).2 := by
      cases hc1 : cout <;> cases hc2 : (rippleAdd a b k cin).2 <;> simp [hc1, hc2] at hnat ⊢ <;> omega
    have hbv : bitsVal z k = bitsVal (rippleAdd a b k cin).1 k := by
      rw [hco] at hnat; omega
    exact ⟨bitsVal_inj z (rippleAdd a b k cin).1 k hbv, hco⟩

/-- Exact 32-bit limb forward-schedule-to-matrix equivalence for `Vm.add`. -/
theorem vm_add32_forward_iff_matrix (a b z : Nat → Bool) (cin cout : Bool) :
    ((∀ i, i < 32 → z i = (rippleAdd a b 32 cin).1 i) ∧ cout = (rippleAdd a b 32 cin).2) ↔
    ((cin.toNat : Int) + (bitsVal a 32 : Int) + (bitsVal b 32 : Int) -
      (bitsVal z 32 : Int) - ((2 : Int)^32) * (cout.toNat : Int) = 0) :=
  rippleAdd_forward_iff_weighted 32 a b z cin cout

/-- Exact 64-bit two-limb forward-schedule-to-matrix equivalence for `Vm.add`:
    chaining two 32-bit `skipAdd` limbs with intermediate carry `cmid` satisfies the two 32-bit
    weighted matrix rows iff it executes the forward 64-bit ripple-carry schedule, and implies
    exact 64-bit integer addition over `ℤ`. -/
theorem vm_add64_forward_iff_matrix (a b z : Nat → Bool) (cin cmid cout : Bool) :
    let aHi := fun i => a (32 + i)
    let bHi := fun i => b (32 + i)
    let zHi := fun i => z (32 + i)
    (((∀ i, i < 32 → z i = (rippleAdd a b 32 cin).1 i) ∧ cmid = (rippleAdd a b 32 cin).2) ∧
     ((∀ i, i < 32 → zHi i = (rippleAdd aHi bHi 32 cmid).1 i) ∧ cout = (rippleAdd aHi bHi 32 cmid).2)) ↔
    (((cin.toNat : Int) + (bitsVal a 32 : Int) + (bitsVal b 32 : Int) -
        (bitsVal z 32 : Int) - ((2 : Int)^32) * (cmid.toNat : Int) = 0) ∧
     ((cmid.toNat : Int) + (bitsVal aHi 32 : Int) + (bitsVal bHi 32 : Int) -
        (bitsVal zHi 32 : Int) - ((2 : Int)^32) * (cout.toNat : Int) = 0)) := by
  dsimp only
  rw [vm_add32_forward_iff_matrix a b z cin cmid,
    vm_add32_forward_iff_matrix (fun i => a (32 + i)) (fun i => b (32 + i))
      (fun i => z (32 + i)) cmid cout]

private theorem bitsVal_testBit (x k : Nat) :
    bitsVal x.testBit k = x % 2^k := by
  induction k with
  | zero => simp [bitsVal, Nat.mod_one]
  | succ k ih => rw [bitsVal, ih, Nat.toNat_testBit, Nat.mod_pow_succ]

/-- One of the serial adders used by the weighted hash schedule. -/
def ripple32 (x y : BitVec 32) : BitVec 32 × Bool :=
  let r := rippleAdd x.toNat.testBit y.toNat.testBit 32 false
  (BitVec.ofNat 32 (bitsVal r.1 32),r.2)

theorem ripple32_spec (x y : BitVec 32) :
    (ripple32 x y).1.toNat + 2^32*(ripple32 x y).2.toNat = x.toNat + y.toNat := by
  have h := rippleAdd_sound x.toNat.testBit y.toNat.testBit 32 false
  simp only [bitsVal_testBit,Nat.mod_eq_of_lt x.isLt,Nat.mod_eq_of_lt y.isLt,
    Bool.toNat_false,Nat.zero_add] at h
  simp only [ripple32,BitVec.toNat_ofNat,Nat.mod_eq_of_lt (bitsVal_lt _ _)]
  exact h

/-- Two weighted rows, one committed carry at bit 32 and one at bit 64.
The first carry is both the low limb output and the high limb input. -/
def AddRows (x y z : UInt64) (cin : Bool) : Prop :=
  ∃ mid top : Bool,
    (cin.toNat : Int) + ↑(x.toNat % 2^32 : Nat) + ↑(y.toNat % 2^32 : Nat) -
      ↑(z.toNat % 2^32 : Nat) - 2^32 * mid.toNat = 0 ∧
    (mid.toNat : Int) + ↑(x.toNat / 2^32 : Nat) + ↑(y.toNat / 2^32 : Nat) -
      ↑(z.toNat / 2^32 : Nat) - 2^32 * top.toNat = 0

/-- Includes carry-in, so the same result applies to complemented subtraction. -/
theorem addRows_iff (x y z : UInt64) (cin : Bool) :
    AddRows x y z cin ↔ z = x + y + cin.toNat.toUInt64 := by
  have hx := x.toNat_lt
  have hy := y.toNat_lt
  have hz := z.toNat_lt
  have hc := cin.toNat_le
  rw [← UInt64.toNat_inj, UInt64.toNat_add, UInt64.toNat_add,
    show cin.toNat.toUInt64.toNat = cin.toNat by cases cin <;> rfl, Nat.mod_add_mod]
  constructor
  · rintro ⟨mid,top,lo,hi⟩
    omega
  · intro h
    have bit (n : Nat) (hn : n ≤ 1) : ∃ b : Bool, b.toNat = n := by
      rcases (show n = 0 ∨ n = 1 by omega) with rfl|rfl
      · exact ⟨false,rfl⟩
      · exact ⟨true,rfl⟩
    obtain ⟨mid, hm⟩ := bit ((x.toNat % 2^32 + y.toNat % 2^32 + cin.toNat) / 2^32) (by omega)
    obtain ⟨top, ht⟩ := bit ((x.toNat + y.toNat + cin.toNat) / 2^64) (by omega)
    exact ⟨mid,top,by omega⟩

/-- The same two SkipAdd chains as the emitted kernel, including the
scratch carry at every intermediate bit. Only the output word is public. -/
def AddSchedule (x y z : UInt64) (cin : Bool) : Prop :=
  let limb := fun (v : UInt64) (j i : Nat) => v.toNat.testBit (j+i)
  ∃ mid top : Bool,
    ((∀ i, i < 32 → limb z 0 i = (rippleAdd (limb x 0) (limb y 0) 32 cin).1 i) ∧
      mid = (rippleAdd (limb x 0) (limb y 0) 32 cin).2) ∧
    ((∀ i, i < 32 → limb z 32 i = (rippleAdd (limb x 32) (limb y 32) 32 mid).1 i) ∧
      top = (rippleAdd (limb x 32) (limb y 32) 32 mid).2)

theorem addSchedule_iff (x y z : UInt64) (cin : Bool) :
    AddSchedule x y z cin ↔ AddRows x y z cin := by
  have high (v : UInt64) :
      bitsVal (fun i => v.toNat.testBit (32+i)) 32 = v.toNat / 2^32 := by
    simp only [← Nat.testBit_shiftRight, bitsVal_testBit, Nat.shiftRight_eq_div_pow]
    exact Nat.mod_eq_of_lt (by have := v.toNat_lt; omega)
  simp only [AddSchedule, AddRows, Nat.zero_add, vm_add32_forward_iff_matrix,
    bitsVal_testBit, high]

/-- The subtraction variant of arithmetic uses the constant 2^32-1 in
each row. The complemented input exists only in the forward scratch plane. -/
def SubRows (x y z : UInt64) : Prop :=
  ∃ mid top : Bool,
    (1 : Int) + 2^32 - 1 + ↑(x.toNat % 2^32 : Nat) - ↑(y.toNat % 2^32 : Nat) -
      ↑(z.toNat % 2^32 : Nat) - 2^32 * mid.toNat = 0 ∧
    (mid.toNat : Int) + 2^32 - 1 + ↑(x.toNat / 2^32 : Nat) - ↑(y.toNat / 2^32 : Nat) -
      ↑(z.toNat / 2^32 : Nat) - 2^32 * top.toNat = 0

theorem subRows_iff (x y z : UInt64) : SubRows x y z ↔ z = x - y := by
  rw [UInt64.sub_eq_add_neg, UInt64.neg_eq_not_add, ← UInt64.add_assoc]
  change SubRows x y z ↔ z = x + ~~~y + true.toNat.toUInt64
  rw [← addRows_iff]
  unfold SubRows AddRows
  refine exists_congr fun mid => exists_congr fun top => ?_
  rw [UInt64.toNat_not]
  have := y.toNat_lt
  rw [show UInt64.size = 2^64 by rfl, show true.toNat = 1 by rfl]
  omega

/-- The three equations of logicResult in the AND, OR and XOR kernels. -/
inductive Logic where
  | and | or | xor

def Logic.eval (op : Logic) (x y : UInt64) : UInt64 :=
  match op with
  | .and => x &&& y
  | .or => x ||| y
  | .xor => x ^^^ y

def Logic.row (op : Logic) (a b r : Bool) : Prop :=
  let x : Int := a.toNat
  let y : Int := b.toNat
  let z : Int := r.toNat
  match op with
  | .and => z = x*y
  | .or => x + y - z = x*y
  | .xor => ∃ p : Bool, x + y - 2*p.toNat - z = 0

def LogicRows (op : Logic) (x y z : UInt64) : Prop :=
  ∀ i, i < 64 → op.row (x.toBitVec.getLsbD i) (y.toBitVec.getLsbD i) (z.toBitVec.getLsbD i)

theorem logicRows_iff (op : Logic) (x y z : UInt64) :
    LogicRows op x y z ↔ z = op.eval x y := by
  have lane (a b r : Bool) : op.row a b r ↔ r =
      match op with
      | .and => a && b
      | .or => a || b
      | .xor => a ^^ b := by
    cases op <;> simp only [Logic.row] <;> decide +revert +kernel
  have ext (v : UInt64) : (∀ i, i < 64 → z.toBitVec.getLsbD i = v.toBitVec.getLsbD i) ↔
      z = v := ⟨fun h => UInt64.toBitVec_inj.mp (BitVec.eq_of_getLsbD_eq h), by rintro rfl i _; rfl⟩
  rw [← ext]
  simp only [LogicRows,lane]
  cases op <;> simp [Logic.eval]

/-- One MUL, one ADD and one XOR. MUL exposes only the low 64 bits. -/
def MulAddXorRows (x y z result : UInt64) : Prop :=
  ∃ p s, Mul.LowMulRows x y p ∧ AddRows p z s false ∧ LogicRows .xor s y result

theorem mulAddXorRows_iff (x y z result : UInt64) :
    MulAddXorRows x y z result ↔ result = ((x*y + z) ^^^ y) := by
  simp only [MulAddXorRows,Mul.lowMulRows_iff,addRows_iff,logicRows_iff,
    exists_and_left,exists_eq_left,Logic.eval,show false.toNat.toUInt64 = 0 by rfl,
    UInt64.add_zero]

/-- Sum of one-hot indicator bits with `v.testBit bitPos = true` over `[0, n)`. -/
def digitBitSum (w : Array Bool) (baseWire bitPos : Nat) : Nat → Int
  | 0 => 0
  | n + 1 =>
    digitBitSum w baseWire bitPos n +
      if n.testBit bitPos then (w[baseWire + n]!.toNat : Int) else 0

private theorem digitBitSum_eq_of_oneHot (w : Array Bool) (baseWire bitPos v : Nat) :
    ∀ n, (∀ j, j < n → j ≠ v → w[baseWire + j]! = false) →
      digitBitSum w baseWire bitPos n =
        if v < n ∧ v.testBit bitPos then (w[baseWire + v]!.toNat : Int) else 0
  | 0, _ => by simp [digitBitSum]
  | n + 1, hall => by
    simp only [digitBitSum]
    have ih := digitBitSum_eq_of_oneHot w baseWire bitPos v n (fun j hj => hall j (by omega))
    rw [ih]
    by_cases hvn : v = n
    · subst hvn
      have hnotlt : ¬ (v < v ∧ v.testBit bitPos) := by omega
      simp only [hnotlt, ↓reduceIte, Int.zero_add, Nat.lt_succ_self, true_and]
    · have hf : w[baseWire + n]! = false := hall n (Nat.lt_succ_self n) (Ne.symm hvn)
      simp only [hf, Bool.toNat_false]
      have hz : (if n.testBit bitPos = true then ((0 : Nat) : Int) else 0) = 0 := by
        cases n.testBit bitPos <;> rfl
      rw [hz, Int.add_zero]
      have hiff : (v < n ↔ v < n + 1) := by omega
      simp only [hiff]

/-- **One-Hot-to-Binary `Vm.digit` Equivalence**:
    When `OneHotAt w c` holds with active index `v < 2^c.logWidth`, the `Vm.digit` linear constraint
    `∑_{u.testBit bitPos} w[c.baseWire + u] - d = 0` holds **if and only if** `d = v.testBit bitPos`. -/
theorem vm_digit_onehot_iff_bits (w : Array Bool) (c : OneHotChunkSpec) (v bitPos : Nat) (d : Bool)
    (hv : v < 2 ^ c.logWidth.toNat) (hvt : w[c.baseWire + v]! = true)
    (hrest : ∀ j, j < 2 ^ c.logWidth.toNat → j ≠ v → w[c.baseWire + j]! = false) :
    digitBitSum w c.baseWire bitPos (2 ^ c.logWidth.toNat) - (d.toNat : Int) = 0 ↔
      d = v.testBit bitPos := by
  rw [digitBitSum_eq_of_oneHot w c.baseWire bitPos v (2 ^ c.logWidth.toNat) hrest, hvt]
  simp only [hv, true_and, Bool.toNat_true]
  cases v.testBit bitPos <;> cases d <;> decide

/-- **Semantic Soundness of `Vm.checkTables`**:
    If `checkTables vm = true`, then every table `t ∈ vm.tables` has a valid schedule and nonempty
    matrix, and whenever `t` carries a one-hot chunk `c`, forward execution on `smokeHints t`
    produces a witness `w` satisfying `w[0] = 0`, `w[1] = 1`, `OneHotAt w c'` for every chunk `c'`,
    and `RowSatisfied w r` over `ℤ` for every constraint row `r` (across all five row kinds),
    while toggling the first chunk bit refutes matrix satisfaction. -/
theorem checkTables_sound {vm : SrelBundle} (h : checkTables vm = true) :
    ∀ i (hi : i < vm.tables.size),
      let t := vm.tables[i]
      checkSchedule t = true ∧ 0 < t.constraints.size ∧
      ∀ c, t.onehotChunks[0]? = some c →
        (∃ w, runForward t #[] (smokeHints t) = some w ∧
          w.size = t.numWires ∧ w[0]! = false ∧ w[1]! = true ∧
          (∀ j (hj : j < t.onehotChunks.size), OneHotAt w t.onehotChunks[j]) ∧
          (∀ j (hj : j < t.constraints.size), RowSatisfied w t.constraints[j])) ∧
        checkForwardSatisfiesMatrix t #[] (flipDigit t c) = false := by
  unfold checkTables at h
  rw [Array.all_eq_true] at h
  intro i hi
  have ht := h i hi
  dsimp only
  unfold checkTableSmoke at ht
  split at ht
  · cases ht
  · rename_i hok
    simp only [Bool.not_eq_true', Bool.and_eq_false_iff, not_or, Bool.not_eq_false] at hok
    have hpos : 0 < vm.tables[i].constraints.size := by
      have hne : !vm.tables[i].constraints.isEmpty = true := by
        cases hc : vm.tables[i].constraints.isEmpty <;> simp_all
      have : vm.tables[i].constraints.size ≠ 0 := by
        intro hz
        have : vm.tables[i].constraints.isEmpty = true := by simp [Array.isEmpty, hz]
        rw [this] at hne; cases hne
      omega
    refine ⟨hok.1, hpos, fun c hc => ?_⟩
    rw [hc] at ht
    simp only [Bool.and_eq_true, Bool.not_eq_true'] at ht
    obtain ⟨w, hrun, hsz, hw0, hw1, _, hchunks, hrows⟩ :=
      (checkForwardSatisfiesMatrix_sem_iff vm.tables[i] #[] (smokeHints vm.tables[i])).mp ht.1
    exact ⟨⟨w, hrun, hsz, hw0, hw1, hchunks, hrows⟩, ht.2⟩

namespace Ssa.Block

inductive AluPort where
  | add | sub | mul | logic (op : Logic)

def AluPort.eval (x y : Word) : AluPort → Word
  | .add => x + y
  | .sub => x - y
  | .mul => x * y
  | .logic op => (op.eval ⟨x⟩ ⟨y⟩).toBitVec

def AluPort.rows (x y z : Word) : AluPort → Prop
  | .add => AddRows ⟨x⟩ ⟨y⟩ ⟨z⟩ false
  | .sub => SubRows ⟨x⟩ ⟨y⟩ ⟨z⟩
  | .mul => Mul.LowMulRows ⟨x⟩ ⟨y⟩ ⟨z⟩
  | .logic op => LogicRows op ⟨x⟩ ⟨y⟩ ⟨z⟩

theorem AluPort.correct (op : AluPort) (x y z : Word) (ok : op.rows x y z) :
    z = op.eval x y := by
  cases op <;> simp only [rows,addRows_iff,subRows_iff,Mul.lowMulRows_iff,logicRows_iff,
    Bool.toNat_false, show Nat.toUInt64 0 = 0 from rfl, UInt64.add_zero] at ok <;>
    exact congrArg UInt64.toBitVec ok

/-- An extracted block supplies one fresh ALU output per instruction.
Register reads and loads consult the most recent matching definition.
The base case exposes exactly the definitions live at the exit. -/
inductive BlockRows (s : State) : Definitions → List Instr → State → Prop where
  | done (p : Definitions) : BlockRows s p [] (retire s p)
  | alu {p : Definitions} {code stop} (d a b : Reg) (op : AluPort) (z : Word)
      (row : op.rows (read s.regs p.reg a) (read s.regs p.reg b) z)
      (tail : BlockRows s (if d = 0 then p else {p with reg := (d,z)::p.reg}) code stop) :
      BlockRows s p (.alu d a b (fun x y => op.eval x y) :: code) stop
  | load {p : Definitions} {code stop} (d a : Reg) (k : Word)
      (tail : BlockRows s (if d = 0 then p else {p with reg :=
        (d,read s.ram p.mem (read s.regs p.reg a + k)) :: p.reg}) code stop) :
      BlockRows s p (.load d a k :: code) stop
  | store {p : Definitions} {code stop} (a b : Reg) (k : Word)
      (tail : BlockRows s {p with mem :=
        (read s.regs p.reg a + k,read s.regs p.reg b) :: p.mem} code stop) :
      BlockRows s p (.store a b k :: code) stop

theorem BlockRows.sound {s stop : State} {p : Definitions} {code : List Instr}
    (ok : BlockRows s p code stop) : stop = code.foldl step (retire s p) := by
  rw [← leader_forwarding_eq_sequential]
  induction ok with
  | done => rfl
  | alu d a b op z row _ ih => rw [op.correct _ _ _ row] at ih; exact ih
  | load _ _ _ _ ih | store _ _ _ _ ih => exact ih

/-- Reset the pending definitions at each leader. The entry state is the
previous block's exit, including any writes to the same RAM cell. -/
inductive LeaderRows : State → List (List Instr) → State → Prop where
  | done (s : State) : LeaderRows s [] s
  | next {s mid stop code blocks}
      (block : BlockRows s {} code mid) (rest : LeaderRows mid blocks stop) :
      LeaderRows s (code :: blocks) stop

theorem leader_rows_sound {s stop : State} {blocks : List (List Instr)}
    (ok : LeaderRows s blocks stop) : stop = blocks.flatten.foldl step s := by
  induction ok with
  | done => rfl
  | next block _ ih =>
    rw [List.flatten_cons, List.foldl_append,ih,block.sound]
    rfl

end Ssa.Block

end Spliff.Srel.Vm
