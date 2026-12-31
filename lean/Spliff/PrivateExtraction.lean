import Spliff.PrivateBatch
import Spliff.PrivateReplay
import Spliff.PrivateGame
import Spliff.PrivateLinks
import Spliff.PrivateWitness
import Spliff.PrivateLayout

/-!
# Private linked products

Two different openings can give the same statement. Therefore the link
experiment needs a reference fixed by the images, not by the statement.
We use the clear extractor's checked output and compare only the actual
256 slots. Free choices in the infinite extension of a matrix are immaterial.
-/
namespace Spliff.WholeSystemSecurity.PrivateExtraction

open PositiveConeGram.SchwartzZippel PositiveConeGram.Extraction PositiveConeGram.Gates
open PositiveConeGram.SecurityReduction PositiveConeGram.GameExtractor
open Spliff.InteractiveRewinding Spliff.SingleRingZeroBridge
open PrivateFixture Folded Table RewindBridge
open PrivateGame

set_option autoImplicit false
set_option maxHeartbeats 900000
set_option maxRecDepth 4096

theorem two_bundles (key : Key) (seed : ByteArray) :
    dense (PrivateFixture.Witness.assignment false) ≠ dense (PrivateFixture.Witness.assignment true) ∧
    ∀ s : Bool, (grid PrivateFixture.Witness.stmt).BundleValid
      (compactPanels PrivateFixture.Witness.outputs) (dense (PrivateFixture.Witness.assignment s)) := by
  constructor
  · intro h
    have eq := congrFun (congrFun h 0) 8
    change PrivateFixture.Witness.assignment false 0 67 = PrivateFixture.Witness.assignment true 0 67 at eq
    rw [(PrivateFixture.Witness.copied false).1,(PrivateFixture.Witness.copied true).1] at eq
    contradiction
  · intro s
    have b := PrivateFixture.Witness.honest_basis key seed s
    exact linked_bundle _ PrivateFixture.Witness.framed b (PrivateFixture.Witness.copies s)

/-- A bit in an inactive row is also forced to be binary by the same cone. -/
theorem slot_bit {pub : Nat → Bool} {j : TensorBin1} {o : Openings 128}
    (basis : BasisChecks (panels pub) j o) (pad : RingPadding o.Z)
    (a : Fin 128) (i : Nat) (hi : i < 256) : Bit (o.Z a i) := by
  by_cases dead : 5 ≤ i%64
  · exact .inl (pad a i hi dead)
  let t := decide (128 ≤ i)
  let q := i / 64 % 2
  have addr : i = 64*(2*t.toNat + q) + i%64 := by
    unfold t q
    by_cases h : 128 ≤ i <;> simp [h] <;> omega
  have hm : panel pub t q ∈ panels pub :=
    List.mem_flatMap.mpr ⟨t,by cases t <;> simp,
      List.mem_map.mpr ⟨q,List.mem_range.mpr (Nat.mod_lt _ (by decide)),rfl⟩⟩
  let v := V (panels pub) (o.Z a)
  have self (l : List Int) : listDot l l = sqNorm l := by
    induction l <;> simp [listDot,sqNorm, *]
  have diag : sqNorm v = v.sum :=
    (self v).symm.trans ((basis.v7 a a).trans (basis.v6 a))
  have bits := (UnifiedProtocol.shared_gram_diagonal_iff [v]).mp (by simpa using diag) v (.head _)
  apply bits
  have hi5 : i%64 < (panel pub t q).table.numWires := by change i%64 < 5; omega
  rw [show o.Z a i = localWires (panel pub t q) (o.Z a) (i%64) from congrArg (o.Z a) addr]
  exact List.mem_flatMap.mpr ⟨_,hm,List.mem_append_left _
    (List.mem_flatMap.mpr ⟨_,List.mem_range.mpr hi5,by exact .head _⟩)⟩

def canonical (W : Mat) : Columns :=
  fun a i => if i < 256 then W a.val i else 0

/-- A checked result at a given C. The query, replies and resampling
coins may vary freely. -/
structure Run (pub : Nat → Bool) (key C : Mat) where
  prover : PrivateGame.Strategy
  coins : Coins
  W : Mat
  image : prover.C = C
  supported : coins ∈ (experiment pub prover (stack key)).support
  success : checked (game pub prover) (stack key) coins = some W

variable {pub : Nat → Bool} {key C : Mat}

theorem Run.bits (r : Run pub key C) (a : Fin 128) (i : Nat) (hi : i < 256) :
    Bit (r.W a.val i) := by
  obtain ⟨_,_,⟨_,_,basis⟩,_,_,pad⟩ := output r.supported r.success
  exact slot_bit basis pad a i hi

theorem Run.image_eq (r : Run pub key C) (a : Fin 128) (k : Nat) (hk : k < 1536) :
    ip 256 (stack key k) (r.W a.val) % (P60 : Int) = C a.val k % (P60 : Int) := by
  have eq := ((output r.supported r.success).1 a.val a.isLt).1 k hk
  change _ = r.prover.C a.val k % (P60 : Int) at eq
  rw [r.image] at eq
  exact eq

private theorem distance (u v : Vec) (n : Nat)
    (hu : ∀ i, i < n → Bit (u i)) (hv : ∀ i, i < n → Bit (v i)) :
    sq n (fun i => u i - v i) ≤ (n : Int) := by
  unfold sq
  induction n with
  | zero => exact Int.le_refl 0
  | succ n ih =>
    have bound := ih (fun i h => hu i (by omega)) (fun i h => hv i (by omega))
    have last : (u n - v n) * (u n - v n) ≤ 1 := by
      rcases hu n (by omega) with h|h <;> rcases hv n (by omega) with g|g <;> rw [h,g] <;> decide
    rw [sumR]
    dsimp only at bound ⊢
    omega

/-- The alternative must exhibit two conflicting checked runs at the
same images, not an unrelated short vector for the key. -/
def Conflict (pub : Nat → Bool) (key C : Mat) :=
  ∃ r s : Run pub key C, canonical r.W ≠ canonical s.W ∧
    ∃ (a : Fin 128) (t : Bool), MSISCollisionLe localParams key 16
      (slice t (fun i => r.W a.val i - s.W a.val i))

/-- A disagreement on any stored slot yields a single-key difference.
The two slices use the same public key. -/
theorem fixed_columns (r s : Run pub key C) :
    canonical r.W = canonical s.W ∨ Conflict pub key C := by
  by_cases eq : ∀ a : Fin 128, ∀ i, i < 256 → r.W a.val i = s.W a.val i
  · left
    funext a i
    unfold canonical
    split
    · exact eq a i (by assumption)
    · rfl
  right
  have ne : ∃ a : Fin 128, ∃ i, i < 256 ∧ r.W a.val i ≠ s.W a.val i := by
    apply Classical.byContradiction
    exact fun h => eq fun a i hi => Classical.byContradiction fun neq => h ⟨a,i,hi,neq⟩
  obtain ⟨a,i,hi,diff⟩ := ne
  let z := fun j => r.W a.val j - s.W a.val j
  have hit : MSISCollisionLe params (stack key) 16 z := by
    refine ⟨⟨i,hi,?_⟩,?_,distance _ _ 256 (r.bits a) (s.bits a)⟩
    · change ¬ (P60 : Int) ∣ r.W a.val i - s.W a.val i
      rcases r.bits a i hi with h|h <;> rcases s.bits a i hi with g|g <;>
        rw [h,g] <;> first | decide | omega
    · intro k hk
      change ip 256 (stack key k) z % (P60 : Int) = 0
      have same := (r.image_eq a k hk).trans (s.image_eq a k hk).symm
      unfold ip at same
      unfold ip z
      simp only [Int.mul_sub, sumR_sub_ext]
      rw [Int.sub_emod, same, Int.sub_self, Int.zero_emod]
  obtain ⟨t,win⟩ := stack_collision hit
  refine ⟨r,s,?_,a,t,win⟩
  intro same
  exact diff (by simpa only [canonical,hi,↓reduceIte] using congrFun (congrFun same a) i)

/-- The compact grid only consumes physical panel coordinates. -/
def Valid (stmt : ByteArray) (W : Mat) :=
  (grid stmt).BundleValid (compactPanels (readStmtBit stmt)) (dense fun a => W a.val)

open Spliff.SingleRingZeroBridge.Slot

theorem checked_link {stmt : ByteArray}
    (framed : verifyStatementTrailer bundle #[129,129] stmt)
    (r : Run (readStmtBit stmt) key C)
    {P : PrivateBatch.Prover} {d : PrivateBatch.Draw}
    (checkedLink : PrivateBatch.Check (canonical r.W) P d)
    (clean : PrivateBatch.bad (canonical r.W) P d ≠ true) : Valid stmt r.W := by
  have left : Bit (canonical r.W 0 67) := r.bits 0 67 (by decide)
  have right : Bit (canonical r.W 0 195) := r.bits 0 195 (by decide)
  have eq := PrivateBatch.sound left right checkedLink clean
  obtain ⟨_,_,⟨_,_,basis⟩,_⟩ := output r.supported r.success
  have result := linked_bundle stmt framed basis eq
  exact result

/-- At fixed public images and a fixed causal link prover, one exceptional
set covers every checked run, even a run chosen after the link coins.
The bound is on a uniform product experiment. Its application to the
hash transcript requires a separate sampling argument. -/
theorem uniform_link (stmt : ByteArray)
    (framed : verifyStatementTrailer bundle #[129,129] stmt)
    (key C : Mat) (P : PrivateBatch.Prover) :
    Conflict (readStmtBit stmt) key C ∨ ∃ bad : PrivateBatch.Draw → Bool,
      (∀ S : List E4, S.Nodup → 0 < S.length →
        ((PrivateBatch.draws S).filter bad).length ≤ 23 * S.length^14) ∧
      ∀ d, bad d ≠ true → ∀ r : Run (readStmtBit stmt) key C,
        PrivateBatch.Check (canonical r.W) P d → Valid stmt r.W := by
  by_cases col : Conflict (readStmtBit stmt) key C
  · exact .inl col
  right
  by_cases live : Nonempty (Run (readStmtBit stmt) key C)
  · obtain ⟨s⟩ := live
    refine ⟨PrivateBatch.bad (canonical s.W) P, PrivateBatch.bad_count _ _, ?_⟩
    intro d clean r h
    rw [← (fixed_columns r s).resolve_right col] at clean
    exact checked_link framed r h clean
  · refine ⟨PrivateBatch.bad (fun _ _ => 0) P, PrivateBatch.bad_count _ _, ?_⟩
    intro _ _ r; exact False.elim (live ⟨r⟩)

/-- The low seven coordinates choose a column and the final one a panel. -/
private theorem split_rows (xs : List E4) (h : xs.length = 8) :
    ∃ lo hi, lo.length = 7 ∧ xs = lo ++ [hi] := by
  have len : (xs.drop 7).length = 1 := by simp [h]
  obtain ⟨hi,one⟩ := List.length_eq_one_iff.mp len
  exact ⟨xs.take 7,hi,by simp [h],by rw [← one,List.take_append_drop]⟩

open PositiveConeGram.SchwartzZippel

/-- Opened pad values in Rust order. In particular, only the committed
partial pads are subtracted; the last variable has already been bound. -/
def unmaskPartial (d : LinkData) (pad : Nat → E4) (i : Nat) :=
  d.partials[i]?.getD 0 - pad (22+i)

/-- Inputs supplied by the opening layer, after checking its linear form.
The ledger equation uses the two sends decoded from the receipt and the
partial vector from that same receipt. The eight quadratic consistency
equations are deliberately omitted, since the reader establishes them. -/
def Authenticated (Z : Columns) (P : PrivateBatch.Prover) (d : LinkData)
    (pad : Nat → E4) : Prop :=
  let g := P d.fixedTie d.oblige1
  let r := d.rows.map MaskedRow.x
  let x := d.extra
  let L := g.last r
  d.Opened pad g.rounds L ∧ g.send r x = d.send ∧
  ∀ lo hi, lo.length = 7 → r = lo ++ [hi] →
    (∀ i, i < 128 → unmaskPartial d pad i = PrivateBatch.partials Z hi d.columns i) ∧
    (1-x) * (d.oblige1 * (-g.root) + d.oblige2 * g.extra d.fixedTie r x) +
      d.oblige3 * ((1-x) * mle (unmaskPartial d pad) lo -
        (d.columns.1 * (d.send.1-x*pad 17) + d.columns.2 * (d.send.2-x*pad 18))) = 0

theorem checked_partial {rel stmt raw : ByteArray} {v : PrivateView}
    (view : PrivateRead rel stmt raw v) {Z : Columns} {P : PrivateBatch.Prover}
    {pad : Nat → E4} (opened : Authenticated Z P v.linkData pad) :
    PrivateBatch.Check Z P v.linkData.draw := by
  obtain ⟨mask,sends,auth⟩ := opened
  obtain ⟨lo,hi,hlo,eq⟩ := split_rows (v.linkData.rows.map MaskedRow.x)
    (by rw [List.length_map,view.wire.count])
  obtain ⟨partials,ledger⟩ := auth lo hi hlo eq
  refine ⟨view.notOne, view.sumcheck mask, lo, hi, unmaskPartial v.linkData pad, hlo, eq, partials, ?_⟩
  simp only [LinkData.draw, sends, mask.left, mask.right]
  exact ledger

/-- For fixed images and a causal link strategy the same exceptional set
works for all wire inputs and all draws. The extractor supplies both
private factors and their product equation in each of the 258 live rows.
Transcript replay is used for the draws, independently of the recovered factors. -/
theorem from_receipts (stmt : ByteArray) (key C : Mat) (P : PrivateBatch.Prover) :
    Conflict (readStmtBit stmt) key C ∨ ∃ bad : PrivateBatch.Draw → Bool,
      (∀ S : List E4, S.Nodup → 0 < S.length →
        ((PrivateBatch.draws S).filter bad).length ≤ 23 * S.length^14) ∧
      ∀ (rel raw : ByteArray) (v : PrivateView), readPrivate rel stmt raw = some v →
        bad v.linkData.draw ≠ true → ∀ r : Run (readStmtBit stmt) key C,
        ∀ pad, Authenticated (canonical r.W) P v.linkData pad →
        Valid stmt r.W ∧
        ∀ t : Bool, ∀ row, row < 129 →
          let a := (grid stmt).col row
          let b := 64 * (2*t.toNat + row/128)
          let x := r.W a.val (b+3)
          let y := r.W a.val (b+4)
          Bit x ∧ Bit y ∧ x*y = (readStmtBit stmt (t.toNat*129+row)).toNat := by
  by_cases framed : verifyStatementTrailer bundle #[129,129] stmt = true
  · apply (uniform_link stmt framed key C P).imp_right
    rintro ⟨bad,count,good⟩
    refine ⟨bad,count,?_⟩
    intro rel raw v accepted clean r pad h
    have c := checked_partial (readPrivate_sound accepted) h
    have valid := good _ clean r c
    exact ⟨valid,private_product (Z := fun a => r.W a.val) valid⟩
  · right
    refine ⟨PrivateBatch.bad (fun _ _ => 0) P, PrivateBatch.bad_count _ _, ?_⟩
    intro rel raw v h
    exact False.elim (framed (readPrivate_sound h).framed)

open PrivateLayout Radix
open Spliff.UnifiedProtocol (BIN1_R foldedTau)
open Spliff.FastHidingPcs (IsDigit2Int)

/-- Wide pads are signed radix-2^15 sums, unlike the biased image digits.
All 150 link pads precede the fold challenge. -/
def linkPad (x : SplitBlocks) (i : Nat) : E4 :=
  let limb := fun l =>
    let d := fun j => splitLogical x (plan.c.size + i/4) (16*(i%4)+4*l+j)
    Fin.ofNat P60 ((d 0 + 32768 * (d 1 + 32768 * (d 2 + 32768 * d 3))) % (P60 : Int)).toNat
  ⟨⟨limb 0, limb 2⟩, ⟨limb 1, limb 3⟩⟩

theorem pad_addresses (i l j : Nat) (hi : i < 150) (hl : l < 4) (hj : j < 4) :
    14336 ≤ plan.c.size + i/4 ∧ plan.c.size + i/4 < 14374 ∧
    16*(i%4)+4*l+j < 64 := by
  change 14336 ≤ 14336 + i/4 ∧ 14336 + i/4 < 14374 ∧ _
  omega

/-- Identify the opening layer's packed data with the anchor of the
resampling experiment. The shifted response planes and image digits are
read from one physical opening of 49 blocks. -/
structure Anchor (v : PrivateView) (r : Run pub key C) (x : SplitBlocks) : Prop where
  digits : ∀ b i k, IsDigit2Int (x b i k)
  sign : SplitSign x
  projection : ∀ a : Fin BIN1_R, ∀ i, i < 256 → r.coins.J a.val i = v.projection.entry a i
  alpha : ∀ k : Fin foldedTau, ∀ a : Fin 128, r.coins.M k.val a.val = v.alpha k a
  images : ∀ t a i, i < 768 → C (Fin.val (a : Fin 128)) (rowIndex t i) =
    (segments t ⟨0,by decide⟩).image (pair x) a i
  projected : ∀ a : Fin 128, ∀ i : Fin BIN1_R, (r.prover.header r.coins.J).1 a.val i.val =
    (globalSegments ⟨0,by decide⟩).projection (pair x) a i
  gram : ∀ a b : Fin 128, (r.prover.header r.coins.J).2 a.val b.val =
    (globalSegments ⟨0,by decide⟩).gram (pair x) a b % (P60 : Int)
  replies : ∀ k : Fin foldedTau, ∀ i, i < 256 →
    r.prover.reply r.coins.J (matOfCols r.coins.M) k.val i = (globalSegments k).z (pair x) i

def Consistent (v : PrivateView) (x : SplitBlocks) (W : Mat) :=
  Ranged (pair x) ∧
  (∀ t (a : Fin 128) i, i < 768 →
    ip 32768 (key i) (slice t (W a.val)) % (P60 : Int) =
      (segments t ⟨0,by decide⟩).image (pair x) a i % (P60 : Int)) ∧
  (∀ (a : Fin 128) (i : Fin BIN1_R),
    (globalSegments ⟨0,by decide⟩).projection (pair x) a i =
      ip 256 (v.projection.entry i) (W a.val)) ∧
  (∀ a b : Fin 128, (globalSegments ⟨0,by decide⟩).gram (pair x) a b % (P60 : Int) =
    listDot (V (panels pub) (W a.val)) (V (panels pub) (W b.val))) ∧
  ∀ k : Fin foldedTau, ∀ i, i < 256 →
    (globalSegments k).z (pair x) i = mix (fun a => W a.val) (v.alpha k) i

theorem Anchor.consistent {v : PrivateView} {r : Run pub key C} {x : SplitBlocks}
    (h : Anchor v r x) : Consistent (pub := pub) (key := key) v x r.W := by
  have draw : TensorDraw params r.coins.J v.projection :=
    ⟨rfl, by decide, h.projection, by decide +kernel⟩
  obtain ⟨proj,gram,resp⟩ := actual_header r.supported draw r.success
  refine ⟨split_range x h.digits h.sign, ?_, ?_, ?_, ?_⟩
  · intro t a i hi
    have eq := opens_images r.supported r.success t a i hi
    rw [r.image, h.images t a i hi] at eq
    exact eq
  · intro a i
    exact (h.projected a i).symm.trans (proj a i)
  · intro a b
    exact (h.gram a b).symm.trans (gram a b)
  · intro k i hi
    have e : (fun a : Fin 128 => r.coins.M k.val a.val) = v.alpha k := funext (h.alpha k)
    exact ((h.replies k i hi).symm.trans (resp k i hi)).trans
      (congrArg (fun α => mix (fun a : Fin 128 => r.W a.val) α i) e)

/-- Conditional special soundness with one physical anchor. In particular
the pads and the header cannot be supplied by two independent openings. -/
theorem packed_receipt (stmt : ByteArray) (key C : Mat) (P : PrivateBatch.Prover) :
    Conflict (readStmtBit stmt) key C ∨ ∃ bad : PrivateBatch.Draw → Bool,
      (∀ S : List E4, S.Nodup → 0 < S.length →
        ((PrivateBatch.draws S).filter bad).length ≤ 23 * S.length^14) ∧
      ∀ rel raw v, readPrivate rel stmt raw = some v → bad v.linkData.draw ≠ true →
      ∀ (r : Run (readStmtBit stmt) key C) x, Anchor v r x →
        Authenticated (canonical r.W) P v.linkData (linkPad x) →
        Consistent (pub := readStmtBit stmt) (key := key) v x r.W ∧ Valid stmt r.W := by
  apply (from_receipts stmt key C P).imp_right
  rintro ⟨bad,count,success⟩
  refine ⟨bad,count,?_⟩
  intro rel raw v h clean r x anchor auth
  exact ⟨anchor.consistent,(success rel raw v h clean r _ auth).1⟩

end Spliff.WholeSystemSecurity.PrivateExtraction

open PositiveConeGram.AxiomAudit in
#assert_std_axioms
  Spliff.WholeSystemSecurity.PrivateExtraction.two_bundles
  Spliff.WholeSystemSecurity.PrivateExtraction.fixed_columns
  Spliff.WholeSystemSecurity.PrivateExtraction.uniform_link
  Spliff.WholeSystemSecurity.PrivateExtraction.from_receipts
  Spliff.WholeSystemSecurity.PrivateExtraction.packed_receipt
