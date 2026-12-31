import Spliff.FastHidingPcs

/-! Algebra for the column leaf in both implementations of `pcs/layers.rs`.
Inputs to the codec are the four accepted P60 residues from `PadCodec::draw`.
All ring indices below refer to the original, uncompressed layout. -/
namespace Spliff.ZK.Leaf

open Lean.Grind PositiveConeGram.SchwartzZippel PositiveConeGram.Gadgets
open Spliff.SingleRingZeroBridge Spliff.SingleRingZeroBridge.Slot Spliff.UnifiedProtocol
set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1200000
attribute [local instance] Semiring.natCast Ring.intCast

/-- Six low-first digits per limb, in Rust's increasing powers of T. -/
def digit (v : E4) (j : Nat) : Int :=
  componentE4 v (j / 6) / 1024^(j % 6) % 1024 - 512

def weight (j : Nat) : E4 :=
  packVecE4 fun l => if j / 6 = l then 1024^(j % 6) else 0

def dot (n : Nat) (a v : Nat → E4) := total n fun i => a i * v i

def value (d : Vec) := dot 24 weight fun j => embedE4 (d j)

def bias : E4 := packVecE4 fun _ => 512 * (1 + 1024 + 1024^2 + 1024^3 + 1024^4 + 1024^5)

/-- Two pads per temporary ring. Coefficients 48 through 63 are unused. -/
def packed (q : Nat → E4) (r k : Nat) : Int :=
  if k < 48 then digit (q (2*r + k/24)) (k%24) else 0

def transpose (bank : Nat → Vec) (j i : Nat) : Int := bank (i/2) (i%2*24+j)

private theorem value_eq (d : Vec) :
    value d = packVecE4 (fun l => sumR 6 fun t => 1024^t * d (6*l+t)) := by
  have expand (n : Nat) :
      dot n weight (fun j => embedE4 (d j)) =
        packVecE4 (fun l => sumR n fun j => (if j / 6 = l then 1024^(j % 6) else 0) * d j) := by
    induction n with
    | zero => rfl
    | succ n ih =>
      unfold dot at ih ⊢
      rw [total, ih]
      simp only [sumR, packVecE4_add, packVecE4_scale, weight]
  rw [value, expand]
  apply packVecE4_congr
  intro l hl
  have : l = 0 ∨ l = 1 ∨ l = 2 ∨ l = 3 := by omega
  rcases this with rfl | rfl | rfl | rfl <;> simp [sumR]

/-- The centering offset is applied once at each digit. In particular the
pad is a translation of the sampled E4, hence still exactly uniform. -/
theorem partial_codec :
    (∀ v j, -512 ≤ digit v j ∧ digit v j < 512) ∧
    (∀ v, value (digit v) = v - bias) ∧
    OnePreimage (fun v => value (digit v)) ∧
    ∀ (q : Nat → E4) i j, i < 64 → j < 24 →
      i/2 < 32 ∧ i%2*24+j < 48 ∧ transpose (packed q) j i = digit (q i) j := by
  have shifted (v : E4) : value (digit v) = v - bias := by
    have e : value (digit v) + bias = v := by
      rw [value_eq, bias, ← packVecE4_add]
      refine Eq.trans ?_ (component_packE4 v)
      apply packVecE4_congr
      intro l hl
      have bounds (u : F) : 0 ≤ (u.val : Int) ∧ (u.val : Int) < 2^60 := by
        have := u.isLt
        unfold P60 at this
        omega
      have limbs : l = 0 ∨ l = 1 ∨ l = 2 ∨ l = 3 := by omega
      have ha := bounds v.a.a
      have hb := bounds v.a.b
      have hc := bounds v.b.a
      have hd := bounds v.b.b
      rcases limbs with rfl | rfl | rfl | rfl <;>
        simp [sumR, digit, componentE4] <;>
        omega
    grind only
  refine ⟨fun v j => ?_, shifted, ?_, ?_⟩
  · unfold digit
    omega
  · intro y
    refine ⟨y+bias, by dsimp only; rw [shifted]; grind only, ?_⟩
    intro z hz
    dsimp only at hz
    rw [shifted] at hz
    grind only
  · intro q i j hi hj
    refine ⟨by omega, by omega, ?_⟩
    unfold transpose packed
    rw [ite_eq_left (by omega), show 2*(i/2) + (i%2*24+j)/24 = i by omega,
      show (i%2*24+j)%24 = j by omega]

abbrev Poly := Fin 64 → E4
abbrev Row := Fin 64 → Int

private theorem dot_linear (n : Nat) (a u v : Nat → E4) (x : E4) :
    dot n a (fun i => u i + x * v i) = dot n a u + x * dot n a v := by
  unfold dot
  induction n with
  | zero => simp only [total]; grind only
  | succ n ih => simp only [total, ih]; grind only

private theorem dot_zero (n : Nat) (a : Nat → E4) : dot n a (fun _ => 0) = 0 := by
  unfold dot
  induction n with
  | zero => rfl
  | succ n ih => rw [total, ih, Semiring.mul_zero, Semiring.add_zero]

private theorem dot_swap (n m : Nat) (a b : Nat → E4) (f : Nat → Nat → E4) :
    dot n a (fun i => dot m b (f i)) = dot m b (fun j => dot n a (fun i => f i j)) := by
  induction m with
  | zero => exact dot_zero n a
  | succ m ih =>
    change dot n a (fun i => dot m b (f i) + b m * f i m) =
      dot m b _ + b m * dot n a (fun i => f i m)
    rw [dot_linear, ih]

/-- Coefficient k of a negacyclic product. The sign of the wrap
belongs to the coin, so each output has one linear functional in common
across all 64 data rows and all 24 transposed pad rows. -/
def source (k : Fin 64) (i : Nat) : Fin 64 :=
  ⟨(if i ≤ k.val then k.val-i else k.val+64-i) % 64, Nat.mod_lt _ (by decide)⟩

def signedCoin (c : Row) (k : Fin 64) (i : Nat) : E4 :=
  let z := embedE4 (c ⟨i%64, Nat.mod_lt _ (by decide)⟩)
  if i ≤ k.val then z else -z

def fold (n : Nat) (c : Nat → Row) (z : Nat → Poly) (k : Fin 64) : E4 :=
  total n fun j => dot 64 (signedCoin (c j) k) fun i => z j (source k i)

def foldInt (n : Nat) (c v : Nat → Row) (k : Fin 64) : Int :=
  sumR n fun j => mulPoly64Int (c j) (v j) k

private theorem cast_sum (n : Nat) (f : Vec) :
    embedE4 (sumR n f) = total n (fun i => embedE4 (f i)) := by
  unfold embedE4
  induction n with
  | zero => exact Ring.intCast_zero
  | succ n ih => rw [total, sumR, Ring.intCast_add, ih]

private theorem fold_cast (n : Nat) (c v : Nat → Row) (k : Fin 64) :
    embedE4 (foldInt n c v k) = fold n c (fun j i => embedE4 (v j i)) k := by
  unfold foldInt fold
  rw [cast_sum]
  apply total_congr
  intro j _
  unfold mulPoly64Int dot
  rw [cast_sum]
  apply total_congr
  intro i _
  dsimp only [source, signedCoin, embedE4]
  split <;> simp only [Ring.intCast_mul, Ring.intCast_neg] <;> grind only

private theorem fold_linear (n : Nat) (c : Nat → Row) (u v : Nat → Poly)
    (x : E4) (k : Fin 64) :
    fold n c (fun j i => u j i + x*v j i) k = fold n c u k + x * fold n c v k := by
  unfold fold
  induction n with
  | zero => simp only [total]; grind only
  | succ n ih => rw [total, total, total, ih, dot_linear]; grind only

private theorem fold_dot (n m : Nat) (c : Nat → Row) (a : Nat → E4)
    (v : Nat → Nat → Row) (k : Fin 64) :
    fold n c (fun j i => dot m a fun r => embedE4 (v j r i)) k =
    dot m a (fun r => embedE4 (foldInt n c (fun j => v j r) k)) := by
  simp only [fold_cast, fold]
  induction n with
  | zero => exact (dot_zero m a).symm
  | succ n ih =>
    rw [total, ih, dot_swap 64 m]
    have add (u v : Nat → E4) :
        dot m a (fun i => u i + v i) = dot m a u + dot m a v := by
      simpa only [Semiring.one_mul] using dot_linear m a u v 1
    simp only [total, add]

def rowEval (rows : Nat → Row) (r : List E4) (i : Fin 64) :=
  dot 64 (eqBasis r) (fun t => embedE4 (rows t i))

def sent (rows pads : Nat → Row) (r : List E4) (x : E4) (i : Fin 64) :=
  rowEval rows r i + x * value (fun t => pads t i)

/-- `open_columns` folds the integer rows. `finish_leaf` folds the
already masked E4 partials. Reading the folded rows with the verifier's
weights gives the identical polynomial, even for nonconstant coins. -/
theorem fold_partials (n : Nat) (c : Nat → Row) (rows pads : Nat → Nat → Row)
    (r : List E4) (x : E4) :
    fold n c (fun j => sent (rows j) (pads j) r x) =
      sent (fun t => foldInt n c (fun j => rows j t))
        (fun t => foldInt n c (fun j => pads j t)) r x := by
  funext k
  unfold sent rowEval value
  rw [fold_linear, fold_dot, fold_dot]

/-- Contraction in the other two groups of variables, coefficient
bits 0..5 and column bits 12 and above. Ragged columns stop at n. -/
def endpoint (n : Nat) (coeff cols : List E4) (z : Nat → Poly) : E4 :=
  dot n (eqBasis cols) fun j =>
    dot 64 (eqBasis coeff) fun i => z j ⟨i%64, Nat.mod_lt _ (by decide)⟩

theorem endpoint_linear (n : Nat) (coeff cols : List E4)
    (w q : Nat → Poly) (x : E4) :
    endpoint n coeff cols (fun j i => w j i + x*q j i) =
      endpoint n coeff cols w + x * endpoint n coeff cols q := by
  unfold endpoint
  simp only [dot_linear]

/-- Prover transpose at offsets 64..87, one row per limb digit. -/
def padRows (q : Nat → E4) (t : Nat) (k : Fin 64) := transpose (packed q) t k.val

private theorem read_pad (q : Nat → E4) (i : Fin 64) :
    value (fun t => padRows q t i) = q i.val - bias := by
  rw [← partial_codec.2.1]
  apply total_congr
  intro t ht
  dsimp only [padRows]
  rw [(partial_codec.2.2.2 q i.val t i.isLt ht).2.2]

def readPoly (u : Nat → E4) (v : Poly) :=
  dot 64 u fun i => v ⟨i%64, Nat.mod_lt _ (by decide)⟩

/-- Weight matrix of the terminal key. The two contiguous slices start
at 0 and 64. Blinding coordinates 88..213 have zero functional weight. -/
def readRows (n : Nat) (u a : Nat → E4) (rows : Nat → Row) :=
  total n fun t => total 64 fun i => u i * a t *
    embedE4 (rows t ⟨i%64, Nat.mod_lt _ (by decide)⟩)

private theorem split_at (a b : Nat) (f : Nat → E4) :
    total (a+b) f = total a f + total b (fun i => f (a+i)) := by
  induction b with
  | zero => rw [Nat.add_zero, total, Semiring.add_zero]
  | succ b ih => rw [Nat.add_succ, total, ih, total, Semiring.add_assoc]

/-- The verifier's 244 functional rows. The last 12 rings in the
opening carry the low remainders and are outside this functional. -/
def terminalWeights (r : List E4) (x : E4) (u : Nat → E4) (wide : Nat → Nat → E4)
    (t i : Nat) : E4 :=
  if t < 64 then u i * eqBasis r t
  else if t < 88 then u i * (x * weight (t-64))
  else if t < 214 then 0
  else wide (t-214) i

def functional (n : Nat) (w : Nat → Nat → E4) (z : Nat → Row) :=
  total n fun t => total 64 fun i => w t i * embedE4 (z t ⟨i%64, Nat.mod_lt _ (by decide)⟩)

/-- No restriction on the 126 shared blind rows, including after
addition of the independent mask bank. The wide Libra bank starts at
214. Its weights already incorporate the batching challenge. -/
theorem terminal_layout (r : List E4) (x : E4) (u : Nat → E4)
    (wide : Nat → Nat → E4) (z : Nat → Row) :
    functional 244 (terminalWeights r x u wide) z =
      readRows 64 u (eqBasis r) z +
      readRows 24 u (fun t => x * weight t) (fun t => z (64+t)) +
      functional 30 wide (fun t => z (214+t)) := by
  let f := fun t => total 64 fun i => terminalWeights r x u wide t i *
    embedE4 (z t ⟨i%64, Nat.mod_lt _ (by decide)⟩)
  have data : total 64 f = readRows 64 u (eqBasis r) z := by
    apply total_congr
    intro t ht
    simp only [f, terminalWeights, ite_eq_left ht]
  have pads : total 24 (fun t => f (64+t)) =
      readRows 24 u (fun t => x * weight t) (fun t => z (64+t)) := by
    apply total_congr
    intro t ht
    simp only [f, terminalWeights, ite_eq_right (show ¬64+t < 64 by omega),
      ite_eq_left (show 64+t < 88 by omega), Nat.add_sub_cancel_left]
  have zeros (n : Nat) : total n (fun _ => (0:E4)) = 0 := by
    induction n with
    | zero => rfl
    | succ n ih => rw [total, ih, Semiring.add_zero]
  have blind : total 126 (fun t => f (88+t)) = 0 := by
    refine Eq.trans ?_ (zeros 126)
    apply total_congr
    intro t ht
    simp only [f, terminalWeights, ite_eq_right (show ¬88+t < 64 by omega),
      ite_eq_right (show ¬88+t < 88 by omega), ite_eq_left (show 88+t < 214 by omega),
      Semiring.zero_mul, zeros]
  have masks : total 30 (fun t => f (214+t)) = functional 30 wide (fun t => z (214+t)) := by
    apply total_congr
    intro t _
    simp only [f, terminalWeights, ite_eq_right (show ¬214+t < 64 by omega),
      ite_eq_right (show ¬214+t < 88 by omega), ite_eq_right (show ¬214+t < 214 by omega),
      Nat.add_sub_cancel_left]
  exact (split_at 214 30 f).trans (by
    rw [show total 214 f = _ from split_at 88 126 f, blind, Semiring.add_zero,
      show total 88 f = _ from split_at 64 24 f, data, pads, masks])

private theorem scale_total (x : E4) (n : Nat) (f : Nat → E4) :
    x * total n f = total n (fun i => x * f i) := by
  induction n with
  | zero => exact Semiring.mul_zero _
  | succ n ih => rw [total, total, Semiring.left_distrib, ih]

private theorem read_rows (n : Nat) (u a : Nat → E4) (rows : Nat → Row) (x : E4) :
    x * readPoly u (fun i => dot n a (fun t => embedE4 (rows t i))) =
      readRows n u (fun t => x * a t) rows := by
  unfold readPoly readRows
  rw [dot_swap]
  unfold dot
  rw [scale_total]
  apply total_congr
  intro t _
  dsimp only
  rw [← Semiring.mul_assoc, scale_total]
  apply total_congr
  intro i _
  grind only

private theorem read_sent (rows pads : Nat → Row) (r : List E4) (x : E4) (u : Nat → E4) :
    readPoly u (sent rows pads r x) =
      readRows 64 u (eqBasis r) rows + readRows 24 u (fun t => x * weight t) pads := by
  have lin (w q : Poly) : readPoly u (fun i => w i + x*q i) =
      readPoly u w + x * readPoly u q :=
    dot_linear 64 u (fun i => w ⟨i%64, Nat.mod_lt _ (by decide)⟩)
      (fun i => q ⟨i%64, Nat.mod_lt _ (by decide)⟩) x
  have data := read_rows 64 u (eqBasis r) rows 1
  simp only [Semiring.one_mul] at data
  unfold sent rowEval value
  rw [lin, data, read_rows]

open Spliff.FastHidingPcs in
/-- The exact `finish_leaf` target. The verifier recovers the endpoint
from the sent partials. Subtracting its nonlinear term leaves precisely
the Libra value. The two weighted banks read from the integer fold give
the verifier's quinary fold, with no constraint on the blinding rows. -/
theorem finish_leaf (n : Nat) (coins : Nat → Row) (rows : Nat → Nat → Row)
    (raw : Nat → Nat → E4) (coeff r cols : List E4) (u : Nat → E4)
    (L beta sign x mix libra : E4) :
    let pads := fun j => padRows (raw j)
    let z := fun j => sent (rows j) (pads j) r x
    let w := endpoint n coeff cols (fun j => rowEval (rows j) r)
    let q := endpoint n coeff cols (fun j i => raw j i.val - bias)
    let claim := leafRound L beta sign w q x + libra
    let y := endpoint n coeff cols z
    let residual := claim - (1-x) * (L*y + (beta*vanish2Bit y + sign*vanish1Bit y))
    y = w + x*q ∧ residual = libra ∧
    readPoly u (fold n coins z) + mix*residual =
      readRows 64 u (eqBasis r) (fun t => foldInt n coins (fun j => rows j t)) +
      readRows 24 u (fun t => x * weight t) (fun t => foldInt n coins (fun j => pads j t)) +
      mix*libra := by
  intro pads z w q claim y residual
  have agree : y = w + x*q := by
    unfold y z sent pads
    simp only [read_pad]
    exact endpoint_linear n coeff cols _ _ x
  have rest : residual = libra := by
    unfold residual claim leafRound
    rw [agree]
    grind only
  refine ⟨agree, rest, ?_⟩
  unfold z
  rw [fold_partials, read_sent, rest]

abbrev Blind := Fin 377 → Fin 64 → Fin 4
abbrev Bank := Fin 126 → Fin 64 → Int

abbrev Tape := Fin 377 → Fin 16 → Fin 256

/-- Low two bits first within each byte of a 16-byte ring. This order
is independent of the most-significant-ring-first accumulation below. -/
def readTape (b : Tape) (r : Fin 377) (k : Fin 64) : Fin 4 :=
  ⟨(b r ⟨k.val/4, by omega⟩).val / 4^(k.val%4) % 4, Nat.mod_lt _ (by decide)⟩

def writeTape (s : Blind) (r : Fin 377) (j : Fin 16) : Fin 256 :=
  let d := fun (i : Fin 4) => (s r ⟨4*j.val+i.val, by omega⟩).val
  ⟨d 0 + 4*d 1 + 16*d 2 + 64*d 3, by unfold d; omega⟩

theorem blind_bytes_exact :
    (∀ b, writeTape (readTape b) = b) ∧ (∀ s, readTape (writeTape s) = s) := by
  constructor
  · intro b
    funext r j
    apply Fin.ext
    have idx (i : Fin 4) : (⟨(4*j.val+i.val)/4, by omega⟩ : Fin 16) = j := by
      apply Fin.ext; simp; omega
    have pos (i : Fin 4) : (4*j.val+i.val)%4 = i.val := by omega
    simp only [writeTape, readTape, idx, pos]
    simp [show (3 : Fin 4).val = 3 by decide]
    omega
  · intro s
    funext r k
    apply Fin.ext
    have idx (i : Fin 4) (he : k.val%4 = i.val) :
        (⟨4*(k.val/4)+i.val, by omega⟩ : Fin 64) = k := by apply Fin.ext; simp; omega
    have h : k.val%4 = 0 ∨ k.val%4 = 1 ∨ k.val%4 = 2 ∨ k.val%4 = 3 := by omega
    simp only [readTape, writeTape]
    rcases h with h|h|h|h
    · rw [idx 0 h, h]; omega
    · rw [idx 1 h, h]; omega
    · rw [idx 2 h, h]; omega
    · rw [idx 3 h, h]; omega

/-- `blind` reads four two-bit draws per byte. In each output word
the first ring is the most significant digit. The last chunk consists
of rings 375 and 376, with midpoint 8 instead of 32. -/
def packBlind (s : Blind) (j : Fin 126) (k : Fin 64) : Int :=
  let i := 3*j.val
  let a := (s ⟨i, by omega⟩ k).val
  let b := (s ⟨i+1, by omega⟩ k).val
  if h : i+2 < 377 then
    (4 * (4 * a + b) + (s ⟨i+2,h⟩ k).val : Int) - 32
  else (4 * a + b : Int) - 8

def unpackBlind (b : Bank) (i : Fin 377) (k : Fin 64) : Fin 4 :=
  let z := b ⟨i.val/3, by omega⟩ k
  let div := if i.val < 375 then (if i.val%3 = 0 then 16 else if i.val%3 = 1 then 4 else 1)
             else if i.val = 375 then 4 else 1
  ⟨((z + (if i.val < 375 then 32 else 8)) / div % 4).toNat, by omega⟩

def InRange (b : Bank) : Prop := ∀ (j : Fin 126) k,
  let bound : Int := if j.val < 125 then 32 else 8
  (-bound ≤ b j k ∧ b j k < bound)

/-- Exact packing and decoding in the 126 shared key columns. Each
bank uses fresh draws. The two inverses concern each bank before addition. -/
theorem blind_bank_exact :
    (∀ s, InRange (packBlind s) ∧ unpackBlind (packBlind s) = s) ∧
    (∀ b, InRange b → packBlind (unpackBlind b) = b) := by
  constructor
  · intro s
    constructor
    · intro j k
      simp only [packBlind]
      split <;> split <;> omega
    · funext i k
      apply Fin.ext
      simp only [unpackBlind, packBlind]
      split
      · next h =>
        have eq (d : Nat) (hd : i.val % 3 = d) (hlt : 3*(i.val/3)+d < 377) :
            s ⟨3*(i.val/3)+d,hlt⟩ k = s i k := by
          rw [show (⟨3*(i.val/3)+d,hlt⟩ : Fin 377) = i by apply Fin.ext; simp; omega]
        have lo : i.val < 375 := by omega
        rw [ite_eq_left lo, ite_eq_left lo]
        split
        · next h0 => rw [show s ⟨3*(i.val/3),by omega⟩ k = s i k from eq 0 h0 _]; omega
        · split
          · next h1 => rw [eq 1 h1]; omega
          · rw [eq 2 (by omega)]; omega
      · next h =>
        have : i = 375 ∨ i = 376 := by
          have : i.val = 375 ∨ i.val = 376 := by omega
          exact this.imp (fun he => Fin.ext he) (fun he => Fin.ext he)
        rcases this with rfl | rfl <;> simp +decide
        · change (((4 * (s 375 k).val + (s 376 k).val : Int) / 4) % 4).toNat = (s 375 k).val
          omega
        · change (((s 376 k).val : Int) % 4).toNat = (s 376 k).val
          omega
  · intro b hb
    funext j k
    have h := hb j k
    by_cases hj : j.val < 125
    · have idx (r : Nat) (hr : r < 3) :
          (⟨(3*j.val+r)/3, by omega⟩ : Fin 126) = j := by apply Fin.ext; simp; omega
      simp only [packBlind, dite_eq_left (show 3*j.val+2 < 377 by omega), unpackBlind,
        ite_eq_left (show 3*j.val < 375 by omega), ite_eq_left (show 3*j.val+1 < 375 by omega),
        ite_eq_left (show 3*j.val+2 < 375 by omega), idx 1 (by decide), idx 2 (by decide),
        show 3*j.val%3 = 0 by omega, show (3*j.val+1)%3 = 1 by omega,
        show (3*j.val+2)%3 = 2 by omega]
      simp [hj] at h
      simp
      omega
    · have he : j = 125 := Fin.ext (by change j.val = 125; omega)
      subst j
      simp +decide [packBlind, unpackBlind] at h ⊢
      change 4 * max ((b 125 k + 8) / 4 % 4) 0 + max ((b 125 k + 8) % 4) 0 - 8 = b 125 k
      omega

local macro:max "uprot% " n:ident : term =>
  pure (Lean.mkIdentFrom n (Lean.mkPrivateNameCore `Spliff.UnifiedProtocol
    (`Spliff.UnifiedProtocol ++ n.getId)))

private theorem fold_limit (n : Nat) (c v : Nat → Row) (k : Fin 64) (b : Nat)
    (hc : ∀ j, j < n → ∀ i, (c j i).natAbs ≤ 2)
    (hv : ∀ j, j < n → ∀ i, (v j i).natAbs ≤ b) :
    (foldInt n c v k).natAbs ≤ n * (64 * (2 * b)) := by
  unfold foldInt
  induction n with
  | zero => simp [sumR]
  | succ n ih =>
    rw [sumR, Nat.succ_mul]
    apply Nat.le_trans (Int.natAbs_add_le ..)
    exact Nat.add_le_add (ih (fun j hj => hc j (by omega)) (fun j hj => hv j (by omega)))
      (uprot% mulPoly64Int_bound _ _ 2 b (hc n (by omega)) (hv n (by omega)) k)

/-- The integer-to-i32 cast in open_columns and the subsequent addition
of the independent mask blind are exact even with worst-case quinary
coins. A leaf of at most 131072 rings has at most 2048 columns. -/
theorem folded_rows_fit_i32 (n : Nat) (hn : n ≤ 2048) (c : Nat → Row)
    (hc : ∀ j, j < n → ∀ i, (c j i).natAbs ≤ 2)
    (raw : Nat → Nat → E4) (data : Nat → Blind) (mask : Blind)
    (r : Fin 24) (t : Fin 126) (k : Fin 64) :
    (foldInt n c (fun j => padRows (raw j) r.val) k).natAbs < 2^31 ∧
    (foldInt n c (fun j => packBlind (data j) t) k).natAbs < 2^31 ∧
    (foldInt n c (fun j => packBlind (data j) t) k + packBlind mask t k).natAbs < 2^31 := by
  have pad := fold_limit n c (fun j => padRows (raw j) r.val) k 512 hc (by
    intro j _ i
    unfold padRows
    rw [(partial_codec.2.2.2 _ _ _ i.isLt r.isLt).2.2]
    have := partial_codec.1 (raw j i.val) r.val
    omega)
  have small (s : Blind) (i : Fin 64) : (packBlind s t i).natAbs ≤ 32 := by
    have h := (blind_bank_exact.1 s).1 t i
    dsimp only at h
    split at h <;> omega
  have bank := fold_limit n c (fun j => packBlind (data j) t) k 32 hc (fun j _ => small (data j))
  have := small mask k
  omega

open Spliff.PaperProofs V4

/-- Actual CRT projection of the centered packed bank. -/
def project (s : Blind) (j : Fin 8) (r : Fin 126) :=
  rqToSlots P60 8 ZETA16 (intToRq P60 64 (packBlind s r)) j

private def highCode (S : Support) (s : Blind) (r : Fin 377)
    (i : Fin (64-8*slots S)) : Fin (2^2) := s r ⟨i.val+8*slots S, by omega⟩

private theorem recover (S : Support) (hn : ∃ i, S i) (a b : Blind)
    (slot : ∀ j, S j → project a j = project b j) (eq : highCode S a = highCode S b) :
    a = b := by
  have high (r : Fin 377) (i : Fin 64) (hi : 8*slots S ≤ i.val) : a r i = b r i := by
    have h := congrFun (congrFun eq r) ⟨i.val-8*slots S, by omega⟩
    simpa only [highCode, Nat.sub_add_cancel hi, Fin.eta] using h
  have same : packBlind a = packBlind b := by
    funext r i
    have e := projection_injective S hn (intToRq P60 64 (packBlind a r))
      (intToRq P60 64 (packBlind b r)) (fun k hk => by
        simp only [intToRq, packBlind, high _ k hk]) (fun j hj => congrFun (slot j hj) r)
    have v := congrArg Fin.val (congrFun e i)
    have small (s : Blind) : -32 ≤ packBlind s r i ∧ packBlind s r i < 32 := by
      have h := (blind_bank_exact.1 s).1 r i
      dsimp only at h
      split at h <;> omega
    have ha := small a
    have hb := small b
    change (packBlind a r i % (P60:Int) + P60).toNat % P60 =
      (packBlind b r i % (P60:Int) + P60).toNat % P60 at v
    unfold P60 at v
    omega
  exact (blind_bank_exact.1 a).2.symm.trans
    ((congrArg unpackBlind same).trans (blind_bank_exact.1 b).2)

/-- For the full uniform tape, the last ring contributes four bits
per coefficient. Agreement on s slots fixes 8s coefficients in each
packed ring after the high digits are fixed. Count the 377 original
two-bit rings, avoiding a fictitious 378th ring of entropy. -/
theorem packed_projection_entropy (salts : Sample Blind) (nd : salts.data.Nodup)
    (full : 2^(377*64*2) ≤ salts.data.length) (x : Blind) (S : Support) (hn : ∃ i, S i) :
    size (slots S * 8 * 377 * 2) * salts.E (fibre project x S) ≤ 1 := by
  refine fibre_entropy salts nd project x S (highCode S) (recover S hn) _ ?_
  have hi : slots S ≤ 8 := (stat_lhl_v4_all_255_slot_characters_bound S hn).2.2.2.1
  rw [show slots S * 8 * 377 * 2 + 2 * (64 - 8*slots S) * 377 = 377*64*2 by omega]
  exact full

end Spliff.ZK.Leaf
