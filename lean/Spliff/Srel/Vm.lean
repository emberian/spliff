import Spliff.Srel.Codec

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

/-- Decode into the five columns of the Rust program ROM. -/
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

private def inv (a : Wire) : Gen Wire := do
  if a < 2 then return 1-a
  let d ← alloc
  op (.not d a)
  row #[(d,1),(a,1),(1,-1)]
  return d

private def anyBit (x : Word) : Gen Wire := do
  let mut a := x[0]!
  for b in x.extract 1 x.size do
    let d ← alloc
    op (.maj3 d a b 1)
    row #[(a,1),(b,1),(d,-1)] (.product a b)
    a := d
  return a

private def countBitsOf (xs : Word) : Gen Word := do
  let n := popcountWidth xs.size
  let d ← alloc n
  op (.popCount d xs)
  row ((xs.map (·,1)) ++ ((Array.range n).map fun i => (d+i,-(2^i : Nat).toInt8)))
  return wires d n

private def nonzero64 (xs : Word) : Gen Wire := do
  let lo ← countBitsOf (xs.extract 0 31)
  let hi ← countBitsOf (xs.extract 31 62)
  anyBit (← countBitsOf (lo ++ hi ++ xs.extract 62 64))

-- When z is already a port, majority computes just the carry. A fresh
-- result uses SkipAdd. The limb equation is identical in both cases.
private def add (x y : Word) (cin := 0) (sub := false)
    (output : Option Word := none) (limbs := 2) : Gen (Word × Wire) := do
  let scratch := (← get).numHints+2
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

/-- The low thirteen and negative high six slack bits exclude all words
    occupied by the image at a fixed byte lane. -/
theorem storeGap_iff (a gap : Nat) (ha : a < 2^19) (hg : gap ≤ 2^15) :
    (∃ lo hi : Nat, ∃ above : Bool, lo < 2^13 ∧ hi < 64 ∧
      a + 8192*hi = lo + above.toNat * (2^19 + gap)) ↔ a < 8192 ∨ 8192 + gap ≤ a := by
  constructor
  · rintro ⟨lo,hi,b,hl,hh,h⟩
    cases b <;> simp at h <;> omega
  · rintro (h|h)
    · exact ⟨a,0,false,h,by decide,by simp⟩
    · refine ⟨(a-gap)%8192,64-(a-gap)/8192,true,by omega,by omega,?_⟩
      simp
      omega

-- In this image the PC has nine bits and the clock has thirteen.
-- The current PC, cycle and successor occupy 18 + 26 + 18 hints.
private def ip := chunks 2 9
private def cycles := chunks 20 13
private def successor := chunks 46 9
private def packet := 64
private def size := 279
private def write := packet + size

private def retire : TableSpec :=
  let t := {startTable "retire" (write+70-2) 0 with
    onehotChunks := ip ++ cycles ++ successor}
  (do
    digit ip (packet+248)
    digit cycles (packet+266)
    digit successor (packet+257)
    row #[(packet+44,1),(packet+114,1)]
    row #[(write,1),(1,-1)]
    let pad ← alloc
    op (.xor pad 0 0)
    let enabled ← anyBit (wires (write+1) 5)
    for i in [:6] do
      row #[(write+6+i,1)] (.product (packet+184+i) enabled) : Gen Unit).run t |>.2

private def registers : TableSpec :=
  let t := {startTable "registers" 144 0 with onehotChunks := chunks 136 5}
  (do
    digit t.onehotChunks 3
    let read ← inv 2
    for j in [0,32] do
      let d ← alloc 33
      for i in [:32] do op (.and (d+i) read (72+j+i))
      op (.xor (d+32) 0 0) : Gen Unit).run t |>.2

private def ram : TableSpec :=
  let t := {startTable "ram" 198 0 with onehotChunks := chunks 2 19}
  (digit t.onehotChunks 168).run t |>.2

private def lanes (name : String) (id width old new : Nat)
    (ptr : Array OneHotChunkSpec) : Array TwistMemSpec :=
  #[0,32].map fun j =>
    let delta := (Array.range 32).flatMap fun k =>
      let v := (2^k : Nat).toInt64
      #[(new+j+k,v),(old+j+k,-v)]
    ⟨if j == 0 then name else name ++ "_hi",width.toUInt8,2,id,ptr,delta⟩

-- This emitter is for the fixed SHA image. Only generate kernels for
-- instructions used by its 7,000-step prefix.
private def x := wires 52
private def y := wires 122
private def imm := sext (wires 14 32)
private def pc (w : Wire) : Word :=
  lit 0 2 ++ wires w 9 ++ lit 32 53
private def extra := 2+size

private def advance (opcode : Nat) : Gen Unit := do
  if opcode == 0x67 then
    let low ← alloc
    op (.xor low x[0]! imm[0]!)
    let _ ← add x imm 0 false (some ((pc 259).set! 0 low))
    return
  let mut take := 0
  if opcode == 0xe3 then
    let (diff,ge) ← add x y 1 true
    let _ ← inv ge
    take ← nonzero64 diff
  let mut eq := #[term 1 1 2,term take (-1) 2]
  for i in [:9] do
    eq := eq ++ #[term (250+i) 1 (i+2),term (259+i) (-1) (i+2)]
  if take != 0 then
    let d ← alloc 14
    for i in [:13] do
      op (.and (d+i) take imm[i]!)
      eq := eq.push (term (d+i) (if i == 12 then -1 else 1) i)
    op (.xor (d+13) 0 0)
  row eq .weighted

private def memoryResult (opcode offset : Nat) : Gen Word := do
  let old := wires extra
  let new := wires (extra+64)
  let addr := wires (extra+128) 19
  let width := if opcode.testBit 7 then 64 else 32
  let start := offset*8
  same (wires (extra+147) 13) (wires 268 13)
  let _ ← add x imm 0 false (some (lit offset 3 ++ addr ++ lit 0 42))
  if opcode%128 == 0x23 then
    let gap := (1192-offset+7)/8
    let z := extra+160
    let mut eq := #[term (z+19) (-1) 19]
    for i in [:19] do
      eq := eq ++ #[term addr[i]! 1 i,term (z+i) (if i < 13 then -1 else 1) i]
      if gap.testBit i then eq := eq.push (term (z+19) (-1) i)
    row eq .weighted
    same new (old.extract 0 start ++ y.extract 0 width ++ old.extract (start+width) 64)
  else same new old
  return sext (old.extract start (start+width))

def immediateShift (opcode : Nat) := opcode == 0x93 || opcode == 0x29b

private def shiftResult (opcode amount : Nat) : Gen Word := do
  same (wires 14 6) (lit amount 6)
  return (Array.range 64).map fun i =>
    if opcode == 0x93 then (if i < amount then 0 else x[i-amount]!)
    else if i+amount < 32 then x[i+amount]! else 0

private def logicResult (opcode : Nat) : Gen Word := do
  let out := wires 186
  for a in x, b in y, r in out do
    if opcode == 0x3b3 then row #[(r,1)] (.product a b)
    else if opcode == 0x333 then row #[(a,1),(b,1),(r,-1)] (.product a b)
    else
      let p ← alloc
      op (.and p a b)
      row #[(a,1),(b,1),(p,-2),(r,-1)]
  return out

-- Iterate in the same (tag, offset) order as the Rust BTreeMap.
def kernelKeys : Array (Nat × Nat) := Id.run do
  let mut keys := #[]
  for opcode in [0x13,0x17,0x1b,0x33,0x37,0x67,0x93,0xe3,0x103,0x123,0x183,0x1a3,
                 0x233,0x29b,0x333,0x3b3] do
    let offsets := if immediateShift opcode then Array.range (if opcode == 0x93 then 64 else 32)
      else if opcode == 0x103 || opcode == 0x123 then #[0,4] else #[0]
    for offset in offsets do keys := keys.push (opcode,offset)
  return keys

def kernelName (opcode offset : Nat) : String :=
  let hex := fun n => ("0123456789abcdef".toList[n%16]!).toString
  s!"isa_{hex (opcode/256)}{hex (opcode/16)}{hex opcode}_{offset}"

private def accesses (opcode : Nat) : Array Bool :=
  let code := opcode % 128
  #[![0x37,0x17,0x6f].contains code, [0x33,0x3b,0x63,0x23].contains code,
    ![0x63,0x23].contains code]

-- Coalesce adjacent copies with the same two strides. Every run in
-- this image fits in the 16-bit count field.
private def copies (links : Array WireLink) (src a dst b width : Nat)
    (rows : Array (Nat × Nat)) : Array WireLink := Id.run do
  let mut result := links
  let mut i := 0
  while i < rows.size do
    let (x,y) := rows[i]!
    let p : Port := ⟨src,x,a⟩
    let q : Port := ⟨dst,y,b⟩
    if i+1 == rows.size then
      result := result.push (.copy p q width)
      break
    let da := rows[i+1]!.1 - x
    let db := rows[i+1]!.2 - y
    let mut n := 2
    while i+n < rows.size && rows[i+n]! == (x+n*da,y+n*db) do n := n+1
    result := result.push (.copyStride p q width n da db)
    i := i+n
  return result

private def kernel (opcode offset : Nat) : TableSpec :=
  let mem := opcode%128 == 3 || opcode%128 == 0x23
  let len := if opcode%128 == 0x23 then 180 else if mem then 160 else 0
  let temps := if opcode == 0xe3 then 2 else if mem || [0x13,0x17,0x1b,0x33,0x67].contains opcode then 1 else 0
  (do
    let scratch ← alloc temps
    same (wires 2 12) (lit opcode 12)
    if !(accesses opcode)[0]! then same x (lit 0)
    if !(accesses opcode)[1]! then same y (lit 0)
    advance opcode
    let mut out := lit 0
    if mem then out ← memoryResult opcode offset
    else if immediateShift opcode then out ← shiftResult opcode offset
    else if [0x233,0x333,0x3b3].contains opcode then out ← logicResult opcode
    else if opcode == 0x37 then out := imm
    else if opcode == 0x17 || opcode == 0x67 then
      out := (← add (pc 250) (if opcode == 0x17 then imm else lit 4) 0 false (some (wires 186))).1
    else if opcode != 0xe3 then
      out := (← add x (if opcode == 0x33 then y else imm) 0 false (some (wires 186))
        (if opcode == 0x1b then 1 else 2)).1
    if opcode == 0x1b || opcode == 0x29b then out := sext (out.extract 0 32)
    same (wires 186) out
    for i in [:temps] do
      op (.xor (scratch+i) 0 0)
      row #[(scratch+i,1)] : Gen Unit).run (startTable (kernelName opcode offset) (size+len) 0) |>.2

-- The image digest is pinned independently of the witness.
private def exitTable : TableSpec :=
  (do
    let digest := #[0x241a51831a2ec40f,0x57af8dc2efbf8dab,0x8e249ad33d2032e6,0xd98250da66a4d7d9]
    for v in digest, i in [:4] do same (wires (2+64*i)) (lit v)
    row (#[term 1 1 16] ++ ((Array.range 9).map fun i => term (2626+i) 1 (i+2)) ++
        ((Array.range 32).map fun i => term (258+i) (-1) i)) .weighted
    same (wires 290 32) (lit 0 32)
    same (wires 322) (lit 0) : Gen Unit).run (startTable "exit" 9 2624) |>.2

-- Only the route (kernel, subword lane and auxiliary row) is fixed.
-- In both inner loops the address registers advance by four bytes.
-- The branch outcomes and every effective address are still checked.
private def route (cols : Array (Array Int64)) : Array (Nat × Nat × Nat × Nat) := Id.run do
  let mut path := #[]
  for i in [:48] do
    if i != 3 then path := path.push (i,0)
  for _ in [:2] do
    for i in [48:81] do path := path.push (i,0)
    for j in [:48] do
      for i in [81:109] do path := path.push (i,j%2*4)
    for i in [109:119] do path := path.push (i,0)
    for j in [:64] do
      for i in [119:172] do path := path.push (i,j%2*4)
    for i in [172:203] do path := path.push (i,0)
  let mut mem := 0
  let mut rows := #[]
  for (pcIdx,lo) in path, cycle in [:7000] do
    let opcode := cols[0]![pcIdx]!.toInt.toNat
    if opcode%128 == 3 || opcode%128 == 0x23 then
      let lane := (cols[4]![pcIdx]!.toInt.toNat+lo)%8
      rows := rows.push (opcode,lane,cycle,mem)
      mem := mem+1
    else
      let offset := if immediateShift opcode then cols[4]![pcIdx]!.toInt.toNat%64 else 0
      rows := rows.push (opcode,offset,cycle,0)
  return rows

def rv64im (code : ByteArray) : Option SrelBundle := do
  guard (code.size == 1192)
  let cols := program code 9
  let rows := route cols
  let count := rows.size
  let mut tables := #[retire,registers,ram]
  let mut bindings : Array WireLink := #[
    .pin ⟨0,0,packet+248⟩ 9 0,.product 0 417 (packet+190) (write+12) 1 58,
    .rom 0 0 packet 12,.rom 0 1 (write+1) 5,.rom 0 2 (packet+45) 5,
    .rom 0 3 (packet+115) 5,.rom 0 4 (packet+12) 32]
  for j in [:2] do
    for w in [72,8] do
      bindings := bindings.push (.product 1 146 (w+32*j) (147+33*j) 1 32)
  let mut ports : Array (Array (Nat × Nat)) := #[#[],#[],#[]]
  let mut lastReg := 0
  for (opcode,_,cycle,_) in rows do
    for active in accesses opcode, j in [:3] do
      if active then
        ports := ports.modify j (·.push (cycle,lastReg))
        lastReg := lastReg+1
  for port in ports, w in [packet+44,packet+114,write] do
    bindings := copies bindings 0 w 1 2 70 port
  for i in [:32] do bindings := bindings.push (.pin ⟨1,lastReg+i,2⟩ 6 (2*i).toUInt64)
  bindings := bindings ++ #[.memory 0 72 32,.memory 1 104 32,.memory 2 (packet+266) 13]
  let first := code.size/8
  let last := first + (rows.filter fun r => r.1%128 == 3 || r.1%128 == 0x23).size
  for i in [:last+4] do
    if i < first || i ≥ last then
      let address := if i < first then 0x10000/8+i else 0x300000/8+(i-last)
      let mut v := 0
      if i < first then
        for j in [:8] do v := v + (code[8*i+j]!.toNat <<< (8*j))
      bindings := bindings ++ #[.pin ⟨2,i,168⟩ 32 address.toUInt64,
        .pin ⟨2,i,104⟩ 64 v.toUInt64]
  bindings := bindings ++ #[.memory 3 40 32,.memory 4 72 32]
  let mut bound := 0
  for (opcode,lane) in kernelKeys do
    let id := tables.size
    let mut packets := #[]
    let mut memory := #[]
    for (tagId,k,cycle,aux) in rows do
      if tagId != opcode || k != lane then continue
      let rowIdx := packets.size
      packets := packets.push (cycle,rowIdx)
      if opcode%128 == 3 || opcode%128 == 0x23 then
        memory := memory.push (rowIdx,first+aux)
    if packets.isEmpty then continue
    if opcode == 0xe3 then bindings := bindings.push (.product id 366 14 367 1 13)
    bindings := copies bindings 0 packet id 2 size packets
    bindings := copies bindings id extra 2 40 160 memory
    tables := tables.push (kernel opcode lane)
    bound := bound + packets.size
  guard (bound == count && count == 7000)
  let out := tables.size
  bindings := bindings.push (.copy ⟨0,count-1,packet+257⟩ ⟨out,0,2626⟩ 9)
  for i in [:32] do
    bindings := bindings.push (.copy ⟨1,lastReg+i,72⟩ ⟨out,0,322+64*i⟩ 64)
  for i in [:4] do
    bindings := bindings.push (.copy ⟨2,last+i,40⟩ ⟨out,0,2370+64*i⟩ 64)
  let clock : TwistMemSpec := ⟨"retirement_index",1,1,0,#[⟨0,1⟩],#[(1,1)]⟩
  let region : Region := ⟨0,cycles,wires 2 18,wires 46 18⟩
  return {
    name := "rv64im/sha256", tables := tables.push exitTable
    shoutRoms := #[⟨"decoded_program",9,cols,0,ip,0⟩]
    twistMemories := lanes "registers" 1 5 72 8 (chunks 136 5) ++ #[clock] ++ lanes "ram" 2 19 40 104 (chunks 2 19)
    hotwire := some ⟨#[region],#[],bindings⟩ }

/-- Build the canonical local smoke hint vector for a VM table. -/
def smokeHints (t : TableSpec) : Array Bool :=
  let h0 := t.onehotChunks.foldl (fun hints c => hints.set! (c.baseWire - 2) true)
    (Array.replicate t.numHints false)
  if t.name == "retire" then h0.set! (write - 2) true else h0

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
        !checkForwardSatisfiesMatrix t #[] (hints.set! (c.baseWire - 2) false)

/-- Local smoke rows for each address port. The register write flag
    is always one, including a discarded write to x0. The ROM and
    temporal reads are tested on the full trace by the linked prover. -/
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

/-- One MUL, one ADD and one XOR. The high product is still constrained
by the multiplier even though only the low result is consumed. -/
def MulAddXorRows (x y z result : UInt64) : Prop :=
  ∃ p s, (∃ hi, Mul.ProductRows x y p hi) ∧ AddRows p z s false ∧ LogicRows .xor s y result

theorem mulAddXorRows_iff (x y z result : UInt64) :
    MulAddXorRows x y z result ↔ result = ((x*y + z) ^^^ y) := by
  simp only [MulAddXorRows,Mul.mul_iff,addRows_iff,logicRows_iff,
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
    while clearing the first chunk bit refutes matrix satisfaction. -/
theorem checkTables_sound {vm : SrelBundle} (h : checkTables vm = true) :
    ∀ i (hi : i < vm.tables.size),
      let t := vm.tables[i]
      checkSchedule t = true ∧ 0 < t.constraints.size ∧
      ∀ c, t.onehotChunks[0]? = some c →
        (∃ w, runForward t #[] (smokeHints t) = some w ∧
          w.size = t.numWires ∧ w[0]! = false ∧ w[1]! = true ∧
          (∀ j (hj : j < t.onehotChunks.size), OneHotAt w t.onehotChunks[j]) ∧
          (∀ j (hj : j < t.constraints.size), RowSatisfied w t.constraints[j])) ∧
        checkForwardSatisfiesMatrix t #[] ((smokeHints t).set! (c.baseWire - 2) false) = false := by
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

end Spliff.Srel.Vm
