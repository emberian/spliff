import Spliff.FoldedComposition

/-!
# A clear rewind game for the two-table PM60 layout

All live inputs in this fixture are public. The separated V8, V8-pad
and tensor gaps therefore specify one coordinate per row of the port
matrix. The cone matrix still has both the physical and complement rows.
The commitment matrix is a linear reindexing of six uses of one local
key. No distributional assumption about a new global key is made.

The clear strategy supplies decoded blocks at each message boundary.
Authenticating these blocks, binding earlier fields under rewinds and
deriving the separated integer tests from batched field checks remain
outside this game.
-/
namespace Spliff.WholeSystemSecurity.MixedRewind

open PositiveConeGram.SchwartzZippel PositiveConeGram.Extraction
open PositiveConeGram.SecurityReduction PositiveConeGram.GameExtractor
open PositiveConeGram.TopLevel PositiveConeGram.Gates
open Spliff.PaperProofs Spliff.InteractiveRewinding
open Spliff.SingleRingZeroBridge (P60)
open Spliff.UnifiedProtocol (BIN1_R foldedTau)
open ReceiptLayout LinkedLayout Folded Table RewindBridge

set_option autoImplicit false
set_option maxHeartbeats 1100000
set_option maxRecDepth 8192

/-- 725 is the ceiling of the square root of the padded tensor length.
V3 uses the triangle bound on K columns of that length. -/
def params : GramParams :=
  { ConfidenceTheorems.deployedPm60GramParams 1024 1024 with
    M := 2^19, kappa := 6*12, beta0 := 725 }

theorem strict : Strict params := by constructor <;> decide +kernel

theorem alphabet : ChallengeAlphabet params int8ChallengeAlphabet :=
  SingleRingZeroBridge.Shared.int8PM601024

def unit (i : Nat) : Vec := fun k => if k = i then 1 else 0

private theorem unit_ip (n i : Nat) (x : Vec) :
    ip n (unit i) x = if i < n then x i else 0 := by
  unfold ip unit
  induction n with
  | zero => simp [sumR]
  | succ n ih =>
    rw [sumR,ih]
    by_cases e : n = i
    · subst n; simp
    · simp [e,show i < n+1 ↔ i < n by omega]

private theorem at_wire {n i : Nat} (h : i < n) (x : Vec) :
    ip n (unit i) x = x i := (unit_ip n i x).trans (ite_eq_left h)

def pairRows (q : Panel 1024) (i : Nat) : List Vec :=
  [unit (q.base+i),fun k => unit (q.base+1) k - unit (q.base+i) k]

def coneRows (ps : List (Panel 1024)) : List Vec :=
  ps.flatMap fun q => (List.range q.table.numWires).flatMap (pairRows q)

def rowAt (rows : List Vec) (i : Nat) : Vec := rows[i]?.getD (fun _ => 0)

private theorem enumerate (l : List Vec) (f : Vec → Int) :
    (List.range l.length).map (fun i => f (rowAt l i)) = l.map f := by
  apply List.ext_getElem
  · simp
  intro i hi _
  have h : i < l.length := by simpa using hi
  simp [rowAt,h]

variable {pub : Nat → Bool} {q : Panel 1024}

private theorem shape (h : q ∈ panels pub) :
    q.base + q.table.numWires ≤ params.M ∧ q.complements = true ∧
    q.table.publicTies + 2 = q.table.numWires ∧ q.table.onehotChunks.toList = [] ∧
    q.table.constraints.toList = [] := by
  obtain ⟨t,_,hm⟩ := List.mem_flatMap.mp h
  obtain ⟨p,hp,rfl⟩ := List.mem_map.mp hm
  have hp := List.mem_range.mp hp
  cases t
  · change p < 3 at hp
    refine ⟨?_,rfl,rfl,rfl,rfl⟩
    change 64*(0*4096+p*1024+0)+8193 ≤ 524288
    omega
  · change p < 2 at hp
    refine ⟨?_,rfl,rfl,rfl,rfl⟩
    change 64*(1*4096+p*1024+0)+32769 ≤ 524288
    omega

private theorem pair_eval (h : q ∈ panels pub) (i : Nat) (hi : i < q.table.numWires) (x : Vec) :
    (pairRows q i).map (fun row => ip params.M row x) =
      physicalRows (localWires q x) q.complements i := by
  obtain ⟨inside,extra,size,_⟩ := shape h
  have wire := at_wire (show q.base + i < params.M by omega) x
  have one := at_wire (show q.base + 1 < params.M by omega) x
  simp only [pairRows,List.map_cons,List.map_nil,physicalRows,extra,↓reduceIte,localWires]
  unfold ip at *
  simp only [Int.sub_mul,sumR_sub_ext,wire,one]

private theorem map_flat {α β γ : Type} (l : List α) (f : α → List β)
    (k : β → γ) (v : α → List γ) (h : ∀ a ∈ l, (f a).map k = v a) :
    (l.flatMap f).map k = l.flatMap v := by
  induction l with
  | nil => rfl
  | cons a l ih =>
    rw [List.flatMap_cons,List.map_append,h a (.head _),List.flatMap_cons,
      ih (fun b hb => h b (.tail _ hb))]

theorem expansion (pub : Nat → Bool) (x : Vec) :
    (coneRows (panels pub)).map (fun row => ip params.M row x) = V (panels pub) x := by
  unfold coneRows V
  apply map_flat
  intro q hq
  simp only [cone,(shape hq).2.2.2.2,List.flatMap_nil,List.append_nil]
  exact map_flat _ _ _ _ fun i hi => pair_eval hq i (List.mem_range.mp hi) x

theorem count (pub : Nat → Bool) : (coneRows (panels pub)).length = 180234 := by
  have h := congrArg List.length (expansion pub (fun _ => 0))
  rw [List.length_map,expanded_rows] at h
  exact h

/-- Table zero has two packed groups. Table one has two groups,
each with a second image for the last ring. -/
def blockNumber (b : KeyBlock) :=
  if b.table then 2 + 2*b.group + b.subblock else b.group

def blockAt (n : Nat) : KeyBlock :=
  if n < 2 then ⟨false,n,0⟩ else ⟨true,(n-2)/2,(n-2)%2⟩

theorem numbered (b : KeyBlock) (live : b.Live) :
    blockNumber b < 6 ∧ blockAt (blockNumber b) = b := by
  obtain ⟨t,g,s⟩ := b
  cases t <;> simp only [KeyBlock.Live,dims,plan,Bool.false_eq_true,↓reduceIte] at live
  · change g < 2 ∧ s < 1 at live
    obtain rfl : s = 0 := by omega
    simp [blockNumber,blockAt,live.1]
    omega
  · change g < 2 ∧ s < 2 at live
    simp [blockNumber,blockAt]
    split <;> simp <;> omega

/-- The strategy is for a fixed key. Each message is read from the
corresponding stage of the decoded receipt. -/
structure Strategy where
  commitment : Radix.Blocks 897
  header : Mat → Radix.Blocks 897
  reply : Mat → Mat → Radix.Blocks 897

def global (r : Fin foldedTau) := globalSegments ⟨false,0,0⟩ r

def targets (pub : Nat → Bool) (a : Nat) : Vec :=
  if h : a < 1024 then LinkedLayout.honest pub ⟨a,h⟩ else fun _ => 0

local instance : NeZero BIN1_R := ⟨by decide⟩
local instance : NeZero foldedTau := ⟨by decide⟩

def game (pub : Nat → Bool) (P : Strategy) : InteractiveResamplingGame params where
  N := (coneRows (panels pub)).length
  nPub := params.M
  L := rowAt (coneRows (panels pub))
  c_col := fun _ _ => 0
  O := unit
  U := targets pub
  commit _ a k :=
    (segments (blockAt (k/768)) firstResponse).image P.commitment (Fin.ofNat 1024 a) (k%768)
  header _ J :=
    ((fun a r => (global firstResponse).projection (P.header J)
      (Fin.ofNat 1024 a) (Fin.ofNat BIN1_R r)),
     (fun a b => (global firstResponse).gram (P.header J)
      (Fin.ofNat 1024 a) (Fin.ofNat 1024 b) % (P60 : Int)))
  reply _ J α k := (global (Fin.ofNat foldedTau k)).z (P.reply J α)

variable {P : Strategy}

private theorem read (hq : q ∈ panels pub) (a : Fin 1024) (i : Nat)
    (hi : i < q.table.numWires) :
    Reads (game pub P) a (fun x => localWires q x i)
      (if a.val < q.active then expected (q.publicBits a) i else 0) := by
  have inside := (shape hq).1
  have good : q.base+i < params.M := by omega
  refine ⟨q.base+i,good,fun x => at_wire good x,?_⟩
  change targets pub a.val (q.base+i) = _
  simp only [targets,a.isLt,↓reduceDIte,Fin.eta]
  obtain ⟨t,_,hm⟩ := List.mem_flatMap.mp hq
  obtain ⟨p,hp,rfl⟩ := List.mem_map.mp hm
  exact honest_exact pub t p (List.mem_range.mp hp) a i hi

private theorem enumerate_affine (n : Nat) (l : List Vec) (x : Vec) (a : Nat) :
    (List.range l.length).map (perColAffineWire n (rowAt l) (fun _ _ => 0) a x) =
      l.map (fun row => ip n row x) := by
  unfold perColAffineWire
  simp only [Int.add_zero]
  exact enumerate l (fun row => ip n row x)

theorem compiles (pub : Nat → Bool) (P : Strategy) :
    Compiles (game pub P) (panels pub) := by
  constructor
  · exact fun _ h => (shape h).1
  · intro q hq x
    obtain ⟨_,_,size,chunks,gates⟩ := shape hq
    simp [Layout,size,chunks,gates]
  · intro a x
    dsimp only [game]
    rw [enumerate_affine]
    exact (expansion pub x).symm
  · intro q hq a
    have := (shape hq).2.2.1
    exact read hq a 1 (by omega)
  · intro q hq a ha
    have := (shape hq).2.2.1
    have h := read (P := P) hq a 0 (by omega)
    rw [ite_eq_left ha] at h
    exact h
  · intro q hq a ha i hi
    have := (shape hq).2.2.1
    have h := read (P := P) hq a (2+i) (by omega)
    rw [ite_eq_left ha,expected,ite_eq_right (by omega),ite_eq_right (by omega),
      show 2+i-2=i by omega] at h
    exact h
  · intro q hq a ha c hc
    simp [(shape hq).2.2.2.1] at hc
  intro q hq a ha row hr
  simp [(shape hq).2.2.2.2] at hr


/-- Inactive key slots use a sentinel outside the global tensor. -/
def addressOf (b : KeyBlock) (i : Nat) : Nat :=
  match unpack b (i/64) with
  | none => params.M
  | some (p,w) => 64 * tensorWord b.table p w + i%64

def reindex (m : Nat) (addr : Nat → Nat) (x : Vec) : Vec :=
  fun i => if addr i < m then x (addr i) else 0

def localColumn (b : KeyBlock) := reindex params.M (addressOf b)

theorem local_response (b : KeyBlock) (r : Fin foldedTau) (x : Radix.Blocks 897) :
    localColumn b ((global r).z x) = (segments b r).z x := by
  funext i
  unfold localColumn reindex addressOf
  cases e : unpack b (i/64) with
  | none =>
    simp only [Nat.lt_irrefl,↓reduceIte]
    exact ((zero_padding b r x i).1 e).symm
  | some pw =>
    obtain ⟨p,w⟩ := pw
    obtain ⟨live,hb,hq⟩ := ordering b _ p w e
    have bound := (coverage b.table p w live).2.2.2
    let c : Fin 64 := ⟨i%64,by omega⟩
    have hit := same_response b.table p w live r c x
    rw [hb,hq,show 64*(i/64)+c.val=i by dsimp [c]; omega] at hit
    rw [ite_eq_left (by change 64 * tensorWord b.table p w + i%64 < 524288; omega)]
    exact hit.2.trans hit.1.symm

/-- Precompose a local row with its coordinate map. -/
def liftRow (n : Nat) (addr : Nat → Nat) (row : Vec) : Vec :=
  fun i => sumR n fun k => row k * unit (addr k) i

theorem lift_ip (m n : Nat) (addr : Nat → Nat) (row x : Vec) :
    ip m (liftRow n addr row) x = ip n row (reindex m addr x) := by
  unfold liftRow ip
  simp only [← sumR_mul_right,Int.mul_assoc]
  rw [sumR_comm]
  apply sumR_congr_ext
  intro k _
  rw [sumR_mul_left]
  exact congrArg (row k * ·) (unit_ip m (addr k) x)

/-- Every one of the six images reuses the same PM60 key. -/
def stack (A : Mat) : Mat := fun k =>
  liftRow 32768 (addressOf (blockAt (k/768))) (A (k%768))

def rowIndex (b : KeyBlock) (k : Nat) := 768 * blockNumber b + k

theorem row_spec (b : KeyBlock) (live : b.Live) {k : Nat} (hk : k < 768) :
    rowIndex b k < nSis params ∧ blockAt (rowIndex b k/768) = b ∧
      rowIndex b k % 768 = k := by
  obtain ⟨bound,eq⟩ := numbered b live
  change 768*blockNumber b+k < 4608 ∧ _ ∧ _
  unfold rowIndex
  rw [show (768*blockNumber b + k) / 768 = blockNumber b by omega,eq]
  exact ⟨by omega,rfl,by omega⟩

theorem stack_ip (A : Mat) (b : KeyBlock) (live : b.Live) {k : Nat} (hk : k < 768) (x : Vec) :
    ip params.M (stack A (rowIndex b k)) x = ip 32768 (A k) (localColumn b x) := by
  obtain ⟨_,hb,hr⟩ := row_spec b live hk
  unfold stack
  rw [hb,hr]
  exact lift_ip _ _ _ _ _

theorem image_at (pub : Nat → Bool) (P : Strategy) (A : Mat) (b : KeyBlock)
    (live : b.Live) {k : Nat} (hk : k < 768) (a : Fin 1024) :
    (game pub P).commit (stack A) a.val (rowIndex b k) =
      (segments b firstResponse).image P.commitment a k := by
  obtain ⟨_,hb,hr⟩ := row_spec b live hk
  dsimp only [game]
  rw [hb,hr,show Fin.ofNat 1024 a.val = a by
    apply Fin.ext
    exact Nat.mod_eq_of_lt a.isLt]

def LocalImages (P : Strategy) (A W : Mat) :=
  ∀ b : KeyBlock, b.Live → ∀ a : Fin 1024, ∀ k, k < 768 →
    ip 32768 (A k) (localColumn b (W a.val)) % (P60 : Int) =
      (segments b firstResponse).image P.commitment a k % (P60 : Int)

theorem local_images {A W : Mat} (h : Witness (game pub P) (stack A) W) :
    LocalImages P A W := by
  intro b live a k hk
  rw [← stack_ip A b live hk, ← image_at pub P A b live hk]
  exact (h a.val a.isLt).1 _ (row_spec b live hk).1


private theorem all_blocks (n : Nat) (h : n < 6) :
    (blockAt n).Live ∧ blockNumber (blockAt n) = n := by
  have hn : n = 0 ∨ n = 1 ∨ n = 2 ∨ n = 3 ∨ n = 4 ∨ n = 5 := by omega
  rcases hn with rfl|rfl|rfl|rfl|rfl|rfl <;>
    exact ⟨⟨of_decide_eq_true rfl,of_decide_eq_true rfl⟩,rfl⟩

/-- All six unbatched key-image equations on one decoded reply.
The first-stage commitment remains fixed across challenges. -/
def BlockChecks (A : Mat) (C Z : Radix.Blocks 897) (α : Mat) :=
  ∀ b : KeyBlock, b.Live → ∀ k, k < 768 → ∀ r : Fin foldedTau,
    ip 32768 (A k) ((segments b r).z Z) % (P60 : Int) =
      sumR 1024 (fun a =>
        (segments b firstResponse).image C (Fin.ofNat 1024 a) k * α a r.val) % (P60 : Int)

theorem v4_iff (pub : Nat → Bool) (P : Strategy) (A J α : Mat) :
    AcceptV4 params (stack A) ((game pub P).commit (stack A)) α
      ((game pub P).reply (stack A) J α) ↔
    BlockChecks A P.commitment (P.reply J α) α := by
  have form (b : KeyBlock) (hb : b.Live) (k : Nat) (hk : k < 768) (r : Fin foldedTau) :
      ip params.M (stack A (rowIndex b k)) ((game pub P).reply (stack A) J α r.val) =
        ip 32768 (A k) ((segments b r).z (P.reply J α)) := by
    rw [stack_ip A b hb hk]
    dsimp only [game]
    rw [show Fin.ofNat foldedTau r.val = r by apply Fin.ext; exact Nat.mod_eq_of_lt r.isLt,
      local_response]
  have eq (b : KeyBlock) (hb : b.Live) (k : Nat) (hk : k < 768) (r : Fin foldedTau) :
      (ip params.M (stack A (rowIndex b k)) ((game pub P).reply (stack A) J α r.val) %
        (params.q : Int) =
       sumR params.K (fun a => (game pub P).commit (stack A) a (rowIndex b k) *
          α a r.val) % (params.q : Int)) ↔
      (ip 32768 (A k) ((segments b r).z (P.reply J α)) % (P60 : Int) =
       sumR 1024 (fun a => (segments b firstResponse).image P.commitment
          (Fin.ofNat 1024 a) k * α a r.val) % (P60 : Int)) := by
    rw [form b hb k hk r]
    obtain ⟨_,hb',hk'⟩ := row_spec b hb hk
    dsimp only [game]
    rw [hb',hk']
    rfl
  constructor
  · intro v4 b hb k hk r
    exact (eq b hb k hk r).mp (v4 _ (row_spec b hb hk).1 r.val r.isLt)
  intro h i hi j hj
  change i < 4608 at hi
  obtain ⟨hb,num⟩ := all_blocks (i/768) (by omega)
  have row : rowIndex (blockAt (i/768)) (i%768) = i := by
    rw [rowIndex,num]
    omega
  have result := (eq _ hb (i%768) (by omega) ⟨j,hj⟩).mpr (h _ hb _ (by omega) _)
  rwa [row] at result


/-- The circuit supplies every coordinate on the physical domain.
Outside the declared M, use the candidate decoder's zero extension. -/
def fixed (pub : Nat → Bool) : Mat := fun a i =>
  if i < params.M then targets pub a i else 0

/-- This fixture's V8 identifies the entire anchor and every accepted
resampling. This uses the full acceptance predicate of accFiber. -/
theorem port_response {A J M : Mat}
    (ok : gameAnchorAcceptBool params (game pub P) A J M)
    (k : Nat) (hk : k < params.tau) (i : Nat) (hi : i < params.M) :
    (game pub P).reply A J (matOfCols M) k i =
      sumR params.K (fun a => fixed pub a i * M k a) := by
  have h := ((checkPerColPublicIoGramBool_eq_true_iff ..).mp ok).2.2 i hi k hk
  rw [← at_wire hi ((game pub P).reply A J (matOfCols M) k)]
  simp only [fixed,hi,↓reduceIte]
  exact h

private theorem changed_sum (n a : Nat) (ha : a < n) (x u v : Vec)
    (e : ∀ b, b < n → b ≠ a → u b = v b) :
    sumR n (fun b => x b * u b) - sumR n (fun b => x b * v b) =
      (u a - v a) * x a := by
  rw [← sumR_sub_ext,sumR_extract_one n a ha]
  have zero : sumR n (fun i => if i = a then 0 else x i * u i - x i * v i) = 0 := by
    refine Eq.trans ?_ (sumR_zero_const n)
    apply sumR_congr_ext
    intro i hi
    split
    · rfl
    · rename_i ne; rw [e i hi ne,Int.sub_self]
  rw [zero,Int.add_zero,← Int.mul_sub,Int.mul_comm]

local instance draw : ProjectionLaw params := tensorBin1 params 128 64 64

abbrev experiment (pub : Nat → Bool) (P : Strategy) (A : Mat) :=
  attempts int8ChallengeAlphabet (game pub P) (stack A)

variable {A : Mat} {c : Coins}

theorem fixed_difference (hc : c ∈ (experiment pub P A).support)
    (ok : complete (game pub P) (stack A) c) :
    Cleared params (transcript (game pub P) (stack A) c) (fixed pub) := by
  let t := transcript (game pub P) (stack A) c
  have v := realized alphabet hc ok
  have h := (complete_attempt_rows hc ok).2
  intro a ha i hi
  have fork := (List.mem_filter.mp (h a ha)).2
  have r := port_response fork (t.j a) (v.index a ha) i hi
  have anchor : gameAnchorAcceptBool params (game pub P) (stack A) c.J c.M :=
    (Bool.and_eq_true_iff.mp ok).1
  unfold dz
  rw [show t.reply a (t.j a) i =
      sumR params.K (fun b => fixed pub b i * t.fork a (t.j a) b) from r,
    show t.Z (t.j a) i = sumR params.K (fun b => fixed pub b i * t.M (t.j a) b)
      from port_response anchor _ (v.index a ha) i hi]
  exact changed_sum _ _ ha (fun b => fixed pub b i) _ _ (v.same a ha)

private theorem recover {p : GramParams} {g : InteractiveResamplingGame p}
    {t : InteractiveRewinding.Transcript} {W : Mat}
    (s : Strict p) (v : Verified g A t) (cl : Cleared p t W)
    (outside : ∀ a i, p.K ≤ a ∨ p.M ≤ i → W a i = 0) :
    Integral p (candidates p t) ∧ integralCols (candidates p t) = W := by
  obtain ⟨ref,match'⟩ := candidate_spec s v
  let x := candidates p t
  have numerator (a : Nat) (ha : a < p.K) (i : Nat) (hi : i < p.M) :
      ((x a).1 : Int) * W a i = (x a).2 i := by
    have step := match' a ha i hi
    rw [cl a ha i hi,Int.mul_left_comm] at step
    exact Int.eq_of_mul_eq_mul_left (v.changed a ha) step
  have eq : integralCols x = W := by
    funext a i
    by_cases ha : a < p.K
    · by_cases hi : i < p.M
      · have pos := (ref a ha).pos
        have nz : ((x a).1 : Int) ≠ 0 := by unfold x; omega
        rw [integralCols,← numerator a ha i hi,Int.mul_ediv_cancel_left _ nz]
      rw [outside a i (by omega)]
      simp [integralCols,x,candidates,columns,ha,InteractiveRewinding.decode,candidate,encode,
        List.getElem?_eq_none (show (List.range p.M).length ≤ i by simp; omega)]
    rw [outside a i (by omega)]
    simp [integralCols,x,candidates,columns,ha]
  refine ⟨?_,eq⟩
  intro a ha i hi
  rw [eq]
  exact numerator a ha i hi


private theorem outside (pub : Nat → Bool) (a i : Nat)
    (h : params.K ≤ a ∨ params.M ≤ i) : fixed pub a i = 0 := by
  change 1024 ≤ a ∨ params.M ≤ i at h
  rcases h with ha|hi
  · simp [fixed,targets,Nat.not_lt.mpr ha]
  simp [fixed,Nat.not_lt.mpr hi]

/-- A fixed reference before sampling, even before the choice of key. -/
def reference (pub : Nat → Bool) (a : Nat) : RefPair := (1,fixed pub a)

private theorem integral_reference (pub : Nat → Bool) :
    integralCols (reference pub) = fixed pub := by
  funext a i
  simp [integralCols,reference]

-- Access the existing finite-experiment lemmas of the legacy import.
local macro:max "rewind% " n:ident : term =>
  pure (Lean.mkIdentFrom n (Lean.mkPrivateNameCore `Spliff.InteractiveRewinding
    (`Spliff.InteractiveRewinding ++ n.getId)))

/-- In this entirely public example, V8 on each accepting row fork
forces the integral candidate. No norm assumption on an extracted
selector or collision alternative for the stacked matrix is needed. -/
theorem attempt_cases (hc : c ∈ (experiment pub P A).support)
    (ok : accepts (game pub P) (stack A) c) :
    checked (game pub P) (stack A) c = some (fixed pub) ∨
    repeated (game pub P) (stack A) c ∨
    gramTest (game pub P) (reference pub) ((game pub P).header (stack A) c.J).2 c.M := by
  let g := game pub P
  let t := transcript g (stack A) c
  by_cases rep : anyRangeBool params.K (repeats params c)
  · exact .inr (.inl (Bool.and_eq_true_iff.mpr ⟨ok,rep⟩))
  have full : complete g (stack A) c := by simp only [complete,g,ok,rep]; rfl
  have verified := realized alphabet hc full
  have cl := fixed_difference hc full
  obtain ⟨integ,eq⟩ := recover strict verified cl (outside pub)
  obtain ⟨refs,pin⟩ := candidate_spec strict verified
  have rows := (clearRows strict verified refs pin integ).2
  rw [eq] at rows
  have same (k : Nat) (hk : k < params.tau) (i : Nat) (hi : i < params.M) :
      t.Z k i = sumR params.K (fun a => fixed pub a i * t.M k a) :=
    port_response ok k hk i hi
  let D := gramError g (fixed pub) (g.header (stack A) c.J).2
  by_cases nz : IsNonzeroMat params.K D
  · obtain ⟨sym,quad,_⟩ := foldedTests verified same
    refine .inr (.inr ((gram_iff ..).mpr ⟨?_,?_⟩))
    · intro a ha i hi
      rw [integral_reference]
      exact Int.one_mul _
    rw [integral_reference]
    exact ⟨sym,nz,quad⟩
  have zero (a : Nat) (ha : a < params.K) (b : Nat) (hb : b < params.K) :
      D a b = 0 := Classical.byContradiction fun ne => nz ⟨a,ha,b,hb,ne⟩
  have hw : Witness g (stack A) (fixed pub) := by
    intro a ha
    refine ⟨(rows a ha).1,(rows a ha).2.1,(ip_self_eq_sum_iff_bits _ _).mp ?_,?_⟩
    · exact (Int.sub_eq_zero.mp (zero a ha a ha)).trans (rows a ha).2.2.symm
    intro i hi
    change ip params.M (unit i) (fixed pub a) = targets pub a i
    exact (at_wire hi _).trans (ite_eq_left hi)
  left
  apply checked_iff.mpr
  constructor
  · unfold g at hw full
    simp only [extract,eq,full,(rewind% cleared_iff _ _ _).mpr cl,
      (rewind% check_iff _ _ _).mpr hw,Bool.and_self,↓reduceIte]
  apply Bool.and_eq_true_iff.mpr
  constructor
  · exact (allRangeBool_eq_true_iff ..).mpr fun a ha =>
      (allRangeBool_eq_true_iff ..).mpr fun b hb => decide_eq_true (zero a ha b hb)
  exact (allRangeBool_eq_true_iff ..).mpr fun k hk =>
    (allRangeBool_eq_true_iff ..).mpr fun i hi => decide_eq_true (Int.sub_eq_zero.mpr (same k hk i hi))


private abbrev value := rewind% val
private theorem fracLE {x y : Frac} : x ≤ y ↔ value x ≤ value y := rewind% valLE

private theorem three {a b d e : Bool} (h : a → b ∨ d ∨ e) :
    value (hit a) ≤ value (hit b + hit d + hit e) := by
  by_cases ok : a
  · rcases h ok with hb|hd|he
    · rw [ok,← hb]
      exact rewind% pushL (rewind% leL _ _)
    · rw [ok,← hd]
      exact rewind% pushL (rewind% leR _ _)
    rw [ok,← he]
    exact rewind% leR _ _
  rw [show hit a = 0 by simp [hit,ok]]
  unfold value
  rw [rewind% vZero]
  exact rewind% valNN _

private theorem bound {p : GramParams} [ProjectionLaw p] {S : List Int}
    (hs : ChallengeAlphabet p S) (ht : 1 ≤ p.tau)
    (g : InteractiveResamplingGame p) (B : Mat) (x : Nat → RefPair) (W : Mat)
    (part : ∀ c ∈ (attempts S g B).support, accepts g B c →
      checked g B c = some W ∨ repeated g B c ∨ gramTest g x (g.header B c.J).2 c.M) :
    acceptance S g B ≤ (attempts S g B).prob (fun c => (checked g B c).isSome) +
      Frac.ofDiv p.K (S.length^p.tau) + epsGramExact S.length p.tau := by
  let D := attempts S g B
  let success := fun c => (checked g B c).isSome
  let gram := fun J M => gramTest g x (g.header B J).2 M
  have law := rewind% attemptsLaw hs g B
  have acc : value (D.prob (accepts g B)) = value (acceptance S g B) :=
    rewind% anchorE hs g B (fun J M => hit (gameAnchorAcceptBool p g B J M))
  have gr : value (D.prob (fun c => gram c.J c.M)) ≤
      value (epsGramExact S.length p.tau) :=
    Rat.le_trans (rewind% leEq (rewind% anchorE hs g B
      (fun J M => hit (gram J M)))) (rewind% Experiment.Law.upper (rewind% projLaw p)
      fun J _ => rewind% gramBound hs ht g x (g.header B J).2)
  have bd := rewind% Experiment.Law.mono law (f := fun c => hit (accepts g B c))
    (k := fun c => hit (success c) + hit (repeated g B c) + hit (gram c.J c.M)) (by
      intro c hc
      apply three
      intro ok
      apply (part c hc ok).imp_left
      intro eq
      unfold success
      rw [eq]
      rfl)
  simp only [rewind% Experiment.Law.add law] at bd
  have result : acceptance S g B ≤ D.prob success +
      Frac.ofDiv p.K (S.length^p.tau) + epsGramExact S.length p.tau := by
    apply fracLE.mpr
    rw [← acc]
    unfold value
    simp only [rewind% vAdd]
    exact Rat.le_trans bd (rewind% plus
      (rewind% plus Rat.le_refl (fracLE.mp (rewind% repeatBound hs g B))) gr)
  exact result

/-- Key-by-key probability bound. The completely public port matrix
leaves only the repeated row and fixed-reference Gram events. -/
theorem acceptance_bound (pub : Nat → Bool) (P : Strategy) (A : Mat) :
    let g := game pub P
    acceptance int8ChallengeAlphabet g (stack A) ≤
      (experiment pub P A).prob (fun c => (checked g (stack A) c).isSome) +
      Frac.ofDiv 1024 (255^18) + epsGramExact 255 18 := by
  have result := bound alphabet (by decide) (game pub P) (stack A) (reference pub)
    (fixed pub) (fun _ => attempt_cases)
  rw [int8ChallengeAlphabet_length] at result
  exact result

/-- The two residual events in the clear experiment. This does not
account for batching or PCS events. -/
theorem statistical_error : Frac.ofDiv 1024 (255^18) + epsGramExact 255 18 <
    Frac.twoNeg 133 := by decide +kernel


local macro:max "bridge% " n:ident : term =>
  pure (Lean.mkIdentFrom n (Lean.mkPrivateNameCore `Spliff.RewindBridge
    (`Spliff.WholeSystemSecurity.RewindBridge ++ n.getId)))

variable {W : Mat}

/-- A successful extraction returns this exact zero-extended matrix.
This is specific to tables with only constants and public inputs. -/
theorem checked_fixed (hc : c ∈ (experiment pub P A).support)
    (ok : checked (game pub P) (stack A) c = some W) : W = fixed pub := by
  have out := (checked_iff.mp ok).1
  have complete := (extract_spec out).1
  have eq := (recover strict (realized alphabet hc complete)
    (fixed_difference hc complete) (outside pub)).2
  exact (bridge% extracted out).trans eq

theorem supported_tensor (hc : c ∈ (experiment pub P A).support) :
    ∃ j, TensorDraw params c.J j := by
  have mem := bridge% sample_mem hc
  exact tensor_draw (n := 19) (a := 128) (by decide) rfl (by decide)
    (by decide +kernel) c.J mem

/-- The copy condition is decidable from the two public bits. Its
equivalence to the separated ledger is asserted only on the actual
matrix of this two-table instance. -/
theorem copy_iff (pub : Nat → Bool) :
    LinkCheck (fun a => fixed pub a.val) ↔ pub 16775168 = pub 50336767 := by
  have left : fixed pub 0 131074 = (pub 16775168).toNat := by
    rw [fixed,ite_eq_left (by decide),targets,dite_eq_left (by decide)]
    have h := honest_exact pub false 2 (by decide) 0 2 (by decide)
    exact h
  have right : fixed pub 0 327682 = (pub 50336767).toNat := by
    rw [fixed,ite_eq_left (by decide),targets,dite_eq_left (by decide)]
    have h := honest_exact pub true 1 (by decide) 0 2 (by decide)
    exact h
  constructor
  · intro check
    have eq := projected check
    change SingleRingZeroBridge.Slot.embedE4 (fixed pub 0 131074) =
      SingleRingZeroBridge.Slot.embedE4 (fixed pub 0 327682) at eq
    rw [left,right] at eq
    revert eq
    cases pub 16775168 <;> cases pub 50336767 <;> decide +kernel
  intro h
  refine ⟨1,0,0,0,Domain.distinct,check_of_copy ?_ 0 0⟩
  exact left.trans ((congrArg (fun b : Bool => (b.toNat : Int)) h).trans right.symm)

theorem output (hc : c ∈ (experiment pub P A).support)
    (ok : checked (game pub P) (stack A) c = some W) :
    W = fixed pub ∧ LocalImages P A W ∧
    BlockChecks A P.commitment (P.reply c.J (matOfCols c.M)) (matOfCols c.M) ∧
    (∃ j, TensorDraw params c.J j ∧
      BasisChecks (panels pub) j (readout (game pub P) (stack A) c.J W)) ∧
    Responses params (transcript (game pub P) (stack A) c) W := by
  obtain ⟨j,hj⟩ := supported_tensor hc
  obtain ⟨hw,_,basis,same⟩ := checked_output (compiles pub P) strict alphabet hc hj ok
  have ver := realized alphabet hc (extract_spec (checked_iff.mp ok).1).1
  exact ⟨checked_fixed hc ok,local_images hw,
    (v4_iff pub P A c.J (matOfCols c.M)).mp ver.anchor.1.2.2.2.1,⟨j,hj,basis⟩,same⟩

/-- The framing and a direct public comparison are the remaining
application checks in this clear game. This does not assert a byte
verifier performs that comparison. -/
theorem linked_output (stmt : ByteArray)
    (framed : verifyStatementTrailer bundle #[2049,1025] stmt)
    (copy : readStmtBit stmt 16775168 = readStmtBit stmt 50336767)
    (hc : c ∈ (experiment (readStmtBit stmt) P A).support)
    (ok : checked (game (readStmtBit stmt) P) (stack A) c = some W) :
    (grid stmt).BundleValid (compactPanels (readStmtBit stmt)) (dense (fun a => W a.val)) ∧
    LocalImages P A W ∧ Responses params
      (transcript (game (readStmtBit stmt) P) (stack A) c) W := by
  obtain ⟨fixedEq,images,_,⟨_,_,basis⟩,same⟩ := output hc ok
  refine ⟨linked_bundle stmt framed basis ?_,images,same⟩
  rw [fixedEq]
  exact (copy_iff _).mpr copy

end Spliff.WholeSystemSecurity.MixedRewind
