import Spliff.Builder
import Spliff.SuccinctSplitFold

open PositiveConeGram.Extraction PositiveConeGram.SchwartzZippel
open PositiveConeGram.Gates PositiveConeGram.TopLevel
open Spliff.Circuits
namespace Spliff.HeterogeneousDag

def H_blk : Nat := 65536
abbrev Bytes := List UInt8
abbrev Digest := Bytes → Bytes

/-- One column holds a padded CONE1 witness. The row representation must
agree with the descriptor on every integer witness, including its offsets. -/
structure Node where
  cone : ConeDesc
  codec : WfConeCodec cone
  B : Nat
  K : Nat
  blocks : 0 < B
  columns : 0 < K
  capacity : cone.n ≤ B * H_blk
  L : Mat
  bias : (Nat → Bool) → Vec
  realizes : ∀ (pub : Nat → Bool) (w : Vec) (r : Fin cone.rows.length),
    ip (B * H_blk) (L r) w + bias pub r =
      cone.evalWire pub w (cone.rows.getD r 0)

def Node.M (c : Node) := c.B * H_blk
def Node.count (c : Node) := c.B * c.K

structure Edge (V : Nat) where
  src : Fin V
  dst : Fin V
  srcCol : Nat
  dstCol : Nat
  outBit : Nat
  inBit : Nat
  deriving DecidableEq

variable {V : Nat}
structure Graph (V : Nat) where
  seed : Bytes
  nodes : Fin V → Node
  edges : List (Edge V)
  ordered : ∀ e ∈ edges, e.src.val < e.dst.val
  ports : ∀ e ∈ edges,
    e.srcCol < (nodes e.src).K ∧ e.dstCol < (nodes e.dst).K ∧
    e.outBit < (nodes e.src).cone.outputs.length ∧ e.inBit < (nodes e.dst).cone.inputs

theorem layout_checks (g : Graph V) :
    g.edges.all (fun e => decide (e.src.val < e.dst.val)) = true ∧
    ∀ i, let c := g.nodes i
         0 < c.count ∧ c.cone.n ≤ c.M := by
  refine ⟨List.all_eq_true.mpr (fun e he => decide_eq_true (g.ordered e he)),?_⟩
  intro i
  exact ⟨Nat.mul_pos (g.nodes i).blocks (g.nodes i).columns,(g.nodes i).capacity⟩

abbrev Tables (V : Nat) := Fin V → Mat
abbrev Public (V : Nat) := Fin V → Nat → Nat → Bool

/-- The typed preimage retains list lengths, order and every edge field.
Digest and key expansion are parameters of the public scheme. -/
def vk_i (digest : Digest) (c : Node) :=
  (digest (encodeConeBytes c.cone), c.B, c.K)

def vk_dag (digest : Digest) (g : Graph V) :=
  (g.seed, List.ofFn fun i => vk_i digest (g.nodes i), g.edges)

def A_blk (expand : Bytes → Key) (g : Graph V) := expand g.seed

theorem vk_binding (digest : Digest) (expand : Bytes → Key) (g g' : Graph V)
    (eq : vk_dag digest g = vk_dag digest g') :
    g.seed = g'.seed ∧ A_blk expand g = A_blk expand g' ∧ g.edges = g'.edges ∧
    ∀ i, let c := g.nodes i; let d := g'.nodes i
         c.B = d.B ∧ c.K = d.K ∧
         (c.cone = d.cone ∨
           (encodeConeBytes c.cone ≠ encodeConeBytes d.cone ∧
            digest (encodeConeBytes c.cone) = digest (encodeConeBytes d.cone))) := by
  simp only [vk_dag, Prod.mk.injEq] at eq
  refine ⟨eq.1,congrArg expand eq.1,eq.2.2,?_⟩
  intro i
  have h := congrArg (fun xs => xs[i.val]?) eq.2.1
  simp only [List.getElem?_ofFn,i.isLt,↓reduceDIte,Fin.eta,Option.some.injEq,
    vk_i,Prod.mk.injEq] at h
  refine ⟨h.2.1,h.2.2,?_⟩
  by_cases he : encodeConeBytes (g.nodes i).cone = encodeConeBytes (g'.nodes i).cone
  · have hd := congrArg decodeConeBytes he
    rw [decodeConeBytes_encodeConeBytes _ (g.nodes i).codec,
      decodeConeBytes_encodeConeBytes _ (g'.nodes i).codec] at hd
    exact .inl (Option.some.inj hd)
  · exact .inr ⟨he,h.1⟩

/-- Physical index K*b+j stores block b of circuit column j. Truncation
makes the uncommitted tail of the total function irrelevant. -/
def column (c : Node) (W : Mat) (j : Nat) : Vec :=
  fun i => if i < c.M then Split.joinBlocks H_blk c.K W j i else 0

def rows (c : Node) (pub : Nat → Bool) (w : Vec) : Vec :=
  fun r => ip c.M (c.L r) w + c.bias pub r

private theorem ip_unit (m t : Nat) (v : Vec) :
    ip m (fun i => if i = t then 1 else 0) v = if t < m then v t else 0 := by
  induction m with
  | zero => simp [ip,sumR]
  | succ m ih =>
    unfold ip at *
    rw [sumR,ih]
    by_cases e : m = t
    · subst m; simp
    · simp [e,show t < m+1 ↔ t < m by omega]

private def LinearMem (m : Nat) (v base off : Vec) (C : Mat) :=
  ∀ t, ip m (fun i => C i t) v + off t = base t

private theorem linear_ops {m : Nat} {v base off : Vec} {C : Mat} (h : LinearMem m v base off C)
    (op : Op) : ip m (fun i => evalOpTerm (C i) op) v + evalOpTerm off op = evalOpTerm base op := by
  induction op with
  | nil =>
    simp only [evalOpTerm,ip,Int.zero_mul,Int.add_zero]
    clear h
    induction m <;> simp_all [sumR]
  | cons t ts ih =>
    rcases t with ⟨j,k⟩
    simp only [evalOpTerm,ip,Int.add_mul,Int.mul_assoc,sumR_add_ext,sumR_mul_left_ext]
    have hj := h j
    unfold ip at ih hj
    rw [← ih,← hj,Int.mul_add]
    ac_rfl

private theorem linear_steps {m : Nat} (v : Vec) (ops : List Op) (idx : Nat)
    (base off : Vec) (C : Mat) (h : LinearMem m v base off C) :
    LinearMem m v (evalOpsList idx base ops) (evalOpsList idx off ops)
      (fun i => evalOpsList idx (C i) ops) := by
  induction ops generalizing idx base off C with
  | nil => exact h
  | cons op ops ih =>
    apply ih _ _ _ (fun i => stepMem idx op (C i))
    intro j
    by_cases e : j = idx
    · simpa only [stepMem,e,↓reduceIte] using linear_ops h op
    · simpa only [stepMem,e,↓reduceIte] using h j

/-- Homogeneous basis evaluation uses zero for the constant wire as well
as the public inputs. The offset is the original program on zero slots. -/
def coefficients (d : ConeDesc) (i : Nat) : Vec :=
  evalOpsList (2+d.inputs+d.n) (fun id =>
    if 2+d.inputs ≤ id ∧ id < 2+d.inputs+d.n then
      if i = id-(2+d.inputs) then 1 else 0
    else 0) d.ops

private theorem linear_wire (d : ConeDesc) (m : Nat) (cap : d.n ≤ m)
    (x : Nat → Bool) (w : Vec) (id : Nat) :
    ip m (fun i => coefficients d i id) w + d.evalWire x (fun _ => 0) id = d.evalWire x w id := by
  apply linear_steps (m := m) w d.ops (2+d.inputs+d.n) (baseWireMem d.inputs d.n x w)
    (baseWireMem d.inputs d.n x (fun _ => 0)) (fun i t =>
      if 2+d.inputs ≤ t ∧ t < 2+d.inputs+d.n then
        if i = t-(2+d.inputs) then 1 else 0
      else 0)
  intro t
  by_cases h : 2+d.inputs ≤ t ∧ t < 2+d.inputs+d.n
  · simp only [h,true_and,↓reduceIte,ip_unit,baseWireMem,show t ≠ 0 by omega,show t ≠ 1 by omega,
      show ¬ t < 2+d.inputs by omega,show t-(2+d.inputs) < m by omega,Int.add_zero]
  · have zero : ip m (fun _ => 0) w = 0 := by
      clear cap
      induction m <;> simp_all [ip,sumR]
    simp only [h,↓reduceIte,zero,Int.zero_add,baseWireMem]
    repeat' first | rfl | split | omega

def Node.ofCone (d : ConeDesc) (wf : WfConeCodec d) (B K : Nat)
    (hb : 0 < B) (hk : 0 < K) (cap : d.n ≤ B*H_blk) : Node where
  cone := d
  codec := wf
  B := B
  K := K
  blocks := hb
  columns := hk
  capacity := cap
  L r i := coefficients d i (d.rows.getD r 0)
  bias x r := d.evalWire x (fun _ => 0) (d.rows.getD r 0)
  realizes x w r := linear_wire d _ cap x w (d.rows.getD r 0)

def canonical (g : Graph V) : Graph V where
  seed := g.seed
  nodes i := let c := g.nodes i
             Node.ofCone c.cone c.codec c.B c.K c.blocks c.columns c.capacity
  edges := g.edges
  ordered := g.ordered
  ports := g.ports

theorem canonical_key (digest : Digest) (expand : Bytes → Key) (g : Graph V) :
    vk_dag digest (canonical g) = vk_dag digest g ∧
    A_blk expand (canonical g) = A_blk expand g ∧
    (canonical g).edges = g.edges ∧
    ∀ i x w r, r < (g.nodes i).cone.rows.length →
      rows ((canonical g).nodes i) x w r = rows (g.nodes i) x w r := by
  have binding := vk_binding digest expand (canonical g) g rfl
  refine ⟨rfl,binding.2.1,binding.2.2.1,?_⟩
  intro i x w r hr
  exact (((canonical g).nodes i).realizes x w ⟨r,hr⟩).trans ((g.nodes i).realizes x w ⟨r,hr⟩).symm

theorem kronecker_rows (c : Node) (pub : Nat → Bool) (W : Mat) (j r : Nat) :
    rows c pub (column c W j) r =
      (sumR c.B fun b => ip H_blk (fun i => c.L r (H_blk*b+i)) (W (c.K*b+j))) + c.bias pub r := by
  unfold rows
  congr 1
  rw [Node.M,ip,Split.split_sum]
  apply sumR_congr_ext
  intro b hb
  apply sumR_congr_ext
  intro i hi
  have lt : H_blk*b+i < c.M := Split.block_index _ _ hb hi
  simp only [column,lt,↓reduceIte,Split.rejoin (show 0 < H_blk by decide) _ _ _ _ hi]

def gram (c : Node) (x : Nat → Nat → Bool) (W : Mat) : Mat :=
  fun j k => ip c.cone.rows.length (rows c (x j) (column c W j)) (rows c (x k) (column c W k))

def blockRows (c : Node) (x : Nat → Nat → Bool) (W : Mat) : Mat :=
  fun j r => (sumR c.B fun b =>
    ip H_blk (fun i => c.L r (H_blk*b+i)) (W (c.K*b+j))) + c.bias (x j) r

private theorem ip_swap (n : Nat) (u v : Vec) : ip n u v = ip n v u := by
  apply sumR_congr_ext
  intro i _
  exact Int.mul_comm _ _

/-- Folding the blockwise affine rows, including the per-column offsets,
contracts the full Gram by the two column directions. -/
theorem gram_contraction (c : Node) (x : Nat → Nat → Bool) (W α : Mat) (u v : Nat) :
    let Y := Split.fold c.K (blockRows c x W) α
    ip c.cone.rows.length (Y u) (Y v) =
      quadForm c.K (gram c x W) (fun j => α j u) (fun j => α j v) := by
  dsimp only
  rw [ip_swap,Split.ip_fold]
  apply sumR_congr_ext
  intro j _
  rw [ip_swap,Split.ip_fold,Int.mul_comm]
  unfold matVec
  apply congrArg (α j u * ·)
  apply sumR_congr_ext
  intro a _
  have e (k : Nat) : blockRows c x W k = rows c (x k) (column c W k) := by
    funext r
    exact (kronecker_rows c (x k) W k r).symm
  rw [e j,e a]
  rfl

def Boundary (c : Node) (x y : Nat → Bool) (w : Vec) :=
  (∀ j, j < c.cone.ties → w j = boolToInt (x j)) ∧
  (∀ j, j < c.cone.outputs.length →
    c.cone.evalWire x w (c.cone.outputs.getD j 0) = boolToInt (y j))

def Leaf (c : Node) (x y : Nat → Nat → Bool) (G W : Mat) :=
  (∀ j, j < c.K → ∀ k, k < c.K → G j k = gram c x W j k) ∧
  ∀ j, j < c.K →
    G j j = sumR c.cone.rows.length (rows c (x j) (column c W j)) ∧
    Boundary c (x j) (y j) (column c W j)

private theorem diagonal (n : Nat) (v : Vec) :
    ip n v v = sumR n v ↔ ∀ r, r < n → v r = 0 ∨ v r = 1 := by
  have pos (m : Nat) : sumR m v ≤ ip m v v := by
    induction m with
    | zero => exact Int.le_refl _
    | succ m ih =>
      have h := boolDefect_nonneg (v m)
      rw [boolDefect,Int.mul_sub,Int.mul_one] at h
      exact Int.add_le_add ih (show v m ≤ v m * v m by omega)
  induction n with
  | zero => simp [ip,sumR]
  | succ n ih =>
    change ip n v v + v n*v n = sumR n v + v n ↔ _
    have h := boolDefect_nonneg (v n)
    rw [boolDefect,Int.mul_sub,Int.mul_one] at h
    constructor
    · intro e r hr
      have le := pos n
      rcases Nat.lt_or_eq_of_le (Nat.le_of_lt_succ hr) with lt|rfl
      · exact ih.mp (by omega) r lt
      · apply (boolDefect_eq_zero_iff _).mp
        rw [boolDefect,Int.mul_sub,Int.mul_one]
        omega
    · intro hv
      rw [ih.mpr (fun r hr => hv r (by omega))]
      rcases hv n (by omega) with h|h <;> simp [h]

theorem leaf_iff (c : Node) (x y : Nat → Nat → Bool) (G W : Mat) :
    Leaf c x y G W ↔
    (∀ j, j < c.K → ∀ k, k < c.K → G j k = gram c x W j k) ∧
    ∀ j, j < c.K → evalCone c.cone (x j) (y j) (column c W j) = true := by
  unfold Leaf
  refine and_congr_right fun hg => forall_congr' fun j => forall_congr' fun hj => ?_
  rw [hg j hj j hj, gram, diagonal]
  have len := c.codec.2.2.2.2.2.2.1
  simp only [evalCone,Bool.and_eq_true,decide_eq_true_eq,List.all_eq_true,List.mem_range,len,
    true_and,Boundary,and_assoc]
  refine and_congr_left fun _ => ?_
  constructor
  · intro hv r hr
    obtain ⟨k,hk,rfl⟩ := List.mem_iff_getElem.mp hr
    have hv' := hv k (len ▸ hk)
    simp only [rows,Node.M,c.realizes _ _ ⟨k,hk⟩,List.getD_eq_getElem?_getD,
      List.getElem?_eq_getElem hk,Option.getD_some] at hv'
    exact hv'
  · intro hv r hr
    have lt : r < c.cone.rows.length := by rwa [len]
    simp only [rows,Node.M,c.realizes _ _ ⟨r,lt⟩,List.getD_eq_getElem?_getD,
      List.getElem?_eq_getElem lt,Option.getD_some]
    exact hv _ (List.getElem_mem lt)

def Edges (g : Graph V) (x y : Public V) :=
  ∀ e ∈ g.edges, boolToInt (y e.src e.srcCol e.outBit) - boolToInt (x e.dst e.dstCol e.inBit) = 0

def Satisfies (g : Graph V) (x y : Public V) (W : Tables V) :=
  ∀ i j, j < (g.nodes i).K →
    evalCone (g.nodes i).cone (x i j) (y i j) (column (g.nodes i) (W i) j) = true

def WireTies (g : Graph V) (x : Public V) (W : Tables V) :=
  ∀ e ∈ g.edges, let c := g.nodes e.src
    c.cone.evalWire (x e.src e.srcCol) (column c (W e.src) e.srcCol)
      (c.cone.outputs.getD e.outBit 0) = boolToInt (x e.dst e.dstCol e.inBit)

/-- On accepted columns, a tie between public ports is equivalent to
a tie from the evaluated source wire to the destination input. -/
theorem edges_iff_wireTies {g : Graph V} {x y : Public V} {W : Tables V}
    (h : Satisfies g x y W) : Edges g x y ↔ WireTies g x W := by
  unfold Edges WireTies
  refine forall_congr' fun e => forall_congr' fun he => ?_
  obtain ⟨hs,_,ho,_⟩ := g.ports e he
  dsimp only
  rw [evalCone_output (h _ _ hs) ho]
  omega

theorem wires_of_public {g : Graph V} {x y : Public V} {W : Tables V}
    (h : Satisfies g x y W) (he : Edges g x y) : WireTies g x W :=
  (edges_iff_wireTies h).mp he

def commit (k : Key) (W : Tables V) : Tables V :=
  fun i j => k.apply H_blk (W i j)

def Opens (g : Graph V) (k : Key) (b : Nat) (T W : Tables V) :=
  ∀ i j, j < (g.nodes i).count → Small H_blk b (W i j) ∧
    ∀ r, r < k.rows → k.apply H_blk (W i j) r = T i j r

/-- The same challenge weights combine every block of every node into
one response of height H_blk. The public side mixes the commitments. -/
def pool (g : Graph V) (α : Fin V → Vec) (W : Tables V) : Vec :=
  fun t => (List.finRange V).foldr
    (fun i z => sumR (g.nodes i).count (fun a => W i a t * α i a) + z) 0

theorem pool_hom (g : Graph V) (k : Key) (α : Fin V → Vec) (W : Tables V) (r : Nat) :
    k.apply H_blk (pool g α W) r = pool g α (commit k W) r % (k.q : Int) := by
  unfold Key.apply pool
  generalize List.finRange V = is
  induction is with
  | nil =>
    simp only [List.foldr_nil,ip,Int.mul_zero]
    generalize H_blk = h
    induction h <;> simp_all [sumR]
  | cons i is ih =>
    simp only [List.foldr_cons]
    change ip H_blk (k.A r) (fun t =>
      Split.fold (g.nodes i).count (W i) (fun a _ => α i a) 0 t + _) % _ = _
    simp only [ip,Int.mul_add,sumR_add_ext]
    unfold ip at ih
    rw [Int.add_emod,ih]
    have eq := Split.ip_fold H_blk (g.nodes i).count (k.A r) (W i) (fun a _ => α i a) 0
    unfold ip at eq
    rw [eq]
    conv => rhs; rw [Int.add_emod]
    apply congrArg (fun z : Int => (z + _) % (k.q : Int))
    apply Split.mod_sum
    intro a _
    unfold commit Key.apply ip
    conv => rhs; rw [Int.mul_emod,Int.emod_emod,← Int.mul_emod]

/-- The leaf openings are the responses to unit challenges. The pooled
anchor and its one-coordinate shifts can come from a separate extraction.
All checks use the same frozen T and G. -/
structure Fork (V : Nat) where
  base : Vec
  shift : Tables V
  leaf : Tables V

def extract (f : Fork V) : Tables V := fun i j t => f.shift i j t - f.base t

structure Accept (g : Graph V) (k : Key) (x y : Public V) (T G : Tables V)
    (α : Fin V → Vec) (b : Nat) (f : Fork V) : Prop where
  anchor : ∀ r, r < k.rows → k.apply H_blk f.base r = pool g α T r % (k.q : Int)
  shifts : ∀ i j, j < (g.nodes i).count → ∀ r, r < k.rows →
    k.apply H_blk (f.shift i j) r = (pool g α T r + T i j r) % (k.q : Int)
  short : ∀ i, Split.Short H_blk (g.nodes i).count b (extract f i)
  units : Opens g k b T f.leaf
  gramLeaves : ∀ i, Leaf (g.nodes i) (x i) (y i) (G i) (f.leaf i)
  edges : Edges g x y

def honest (g : Graph V) (α : Fin V → Vec) (W : Tables V) : Fork V :=
  ⟨pool g α W, fun i j t => pool g α W t + W i j t, W⟩

theorem completeness (g : Graph V) (k : Key) (x y : Public V) (W : Tables V)
    (α : Fin V → Vec) (b : Nat)
    (hs : ∀ i, Split.Short H_blk (g.nodes i).count b (W i))
    (hc : Satisfies g x y W) (he : Edges g x y) :
    Accept g k x y (commit k W) (fun i => gram (g.nodes i) (x i) (W i)) α b (honest g α W) := by
  refine ⟨fun r _ => pool_hom g k α W r,?_,?_,fun i j hj => ⟨hs i j hj,fun _ _ => rfl⟩,
    fun i => (leaf_iff ..).mpr ⟨fun _ _ _ _ => rfl,hc i⟩,he⟩
  · intro i j _ r _
    have eq := pool_hom g k α W r
    unfold Key.apply ip at eq
    change ip _ _ (fun t => pool g α W t + W i j t) % _ = _
    simp only [ip,Int.mul_add,sumR_add_ext]
    rw [Int.add_emod,eq,Int.emod_add_emod]
    rfl
  · intro i j hj t ht
    change (pool g α W t + W i j t - pool g α W t).natAbs ≤ b
    rw [Int.add_comm,Int.add_sub_cancel]
    exact hs i j hj t ht

theorem extract_opens {g : Graph V} {k : Key} {x y : Public V} {T G : Tables V}
    {α : Fin V → Vec} {b : Nat} {f : Fork V} (acc : Accept g k x y T G α b f) :
    Opens g k b T (extract f) := by
  intro i j hj
  refine ⟨acc.short i j hj,fun r hr => ?_⟩
  have h := acc.shifts i j hj r hr
  have h₀ := acc.anchor r hr
  have hc := (acc.units i j hj).2 r hr
  unfold Key.apply at h h₀ hc ⊢
  have canonical : T i j r % (k.q : Int) = T i j r := by
    rw [← hc,Int.emod_emod]
  unfold extract
  rw [ip_difference, Int.sub_emod,h,h₀,← Int.sub_emod,
    Int.add_comm, Int.add_sub_cancel,canonical]

def BlockCollision (g : Graph V) (k : Key) (b : Nat) (f : Fork V) :=
  ∃ i j, j < (g.nodes i).count ∧
    Collision k H_blk (2*b) (fun t => extract f i j t - f.leaf i j t)

/-- Deterministic special soundness for a common table, a pooled anchor,
its unit shifts, and the unit Gram openings. The collision vector always
identifies the two inconsistent block openings. -/
theorem knowledge_soundness {g : Graph V} {k : Key} {x y : Public V} {T G : Tables V}
    {α : Fin V → Vec} {b : Nat} {f : Fork V} (safe : 2*b < k.q)
    (acc : Accept g k x y T G α b f) :
    Opens g k b T (extract f) ∧
    ((Satisfies g x y (extract f) ∧ WireTies g x (extract f) ∧ Edges g x y) ∨
      BlockCollision g k b f) := by
  have op := extract_opens acc
  refine ⟨op,?_⟩
  by_cases bad : BlockCollision g k b f
  · exact .inr bad
  left
  have same (i : Fin V) (j : Nat) (hj : j < (g.nodes i).count) :
      ∀ t, t < H_blk → extract f i j t = f.leaf i j t := by
    have h := op i j hj
    have u := acc.units i j hj
    exact (opening_unique_or_msis (k := k) safe h.1 u.1
      (fun r hr => (h.2 r hr).trans (u.2 r hr).symm)).resolve_right
        (fun col => bad ⟨i,j,hj,col⟩)
  have sat : Satisfies g x y (extract f) := by
    intro i j hj
    have eq : column (g.nodes i) (extract f i) j = column (g.nodes i) (f.leaf i) j := by
      funext t
      unfold column
      split
      · next ht =>
        have lt : t / H_blk < (g.nodes i).B :=
          Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; exact ht)
        exact same i _ (Split.block_index _ _ lt hj) _ (Nat.mod_lt _ (by decide))
      · rfl
    rw [eq]
    exact ((leaf_iff ..).mp (acc.gramLeaves i)).2 j hj
  exact ⟨sat,wires_of_public sat acc.edges,acc.edges⟩

/-! The wide application in `zkml_and_contracts/dag.rs`. Here `x` and `y`
denote logical ports, including private hints. Only the 136 source bits
and the 1 and 64 sink bits enter the public statement per execution.
The fixture draws the source under `spliff/heterogeneous-dag/wide/v1`
and the constant operands under `spliff/heterogeneous-dag/constants/v1`.
The XOF and physical CONE1 lowering are outside this wiring model. -/
namespace Wide

structure Copy where
  src : Fin 7
  dst : Fin 7
  offset : Nat
  width : Nat

def copies : List Copy :=
  [⟨0,1,0,64⟩, ⟨1,2,0,64⟩, ⟨2,3,0,4⟩, ⟨3,4,0,129⟩,
   ⟨3,5,0,128⟩, ⟨5,6,0,128⟩, ⟨1,6,128,64⟩]

def inputs : List Nat := [136,73,196,257,384,128,192]
def outputs : List Nat := [64,64,4,129,1,128,64]

/-- Constant ranges (node, first input, width), split into pins of at most 64 bits.
The two 63-bit fee operands are tied locally to bits 1 through 63. -/
def pins : List (Fin 7 × Nat × Nat) :=
  [(1,64,9), (2,127,1), (2,191,5), (3,4,253), (4,129,255)]

theorem layout :
    copies.length = 7 ∧ (pins.map (fun p => (p.2.2 + 63) / 64)).sum = 11 ∧
    copies.all (fun c => decide (c.src.val < c.dst.val ∧
      c.width ≤ outputs.getD c.src.val 0 ∧
      c.offset + c.width ≤ inputs.getD c.dst.val 0)) = true ∧
    pins.all (fun p => decide (p.2.1 + p.2.2 ≤ inputs.getD p.1.val 0)) = true := by
  decide

/-- Unit row stride. A singleton uses Copy or Pin. The only allowed batch
exceeding the u16 count field uses two consecutive half batches. -/
def runs (n : Nat) : List (Nat × Nat) :=
  if n = 0 then [] else if n ≤ 65535 then [(0,n)] else [(0,32768), (32768,32768)]

theorem runs_iff {n r : Nat} (hn : n ≤ 65536) :
    (∃ p ∈ runs n, p.1 ≤ r ∧ r < p.1 + p.2) ↔ r < n := by
  unfold runs
  split
  · simp_all
  · split <;> simp <;> omega

/-- The constant XOF is read least significant bit first. Each draw starts
on a byte boundary, so the 1, 253 and 255 bit draws start at bits 0, 8
and 264. The input index is relative to the start of the node's bank. -/
def constantBit (coin : Nat → Bool) (i : Fin 7) (j : Nat) : Bool :=
  match i.val with
  | 1 => decide (j = 64 ∨ j = 70)
  | 2 => if j = 192 then coin 0 else decide (j = 193 ∨ j = 194)
  | 3 => if j = 63 ∨ j = 127 then false else coin (8 + (j - 4))
  | 4 => if j < 380 then coin (264 + (j - 129)) else false
  | _ => false

def Pinned (coin : Nat → Bool) (x : Public 7) (r : Nat) : Prop :=
  ∀ p ∈ pins, ∀ b < p.2.2,
    x p.1 r (p.2.1 + b) = constantBit coin p.1 (p.2.1 + b)

/-- Additional equalities in the three local tables, separate from Hotwire. -/
def LocalChecks (x y : Public 7) (r : Nat) : Prop :=
  (∀ b < 63, x 2 r (1+b) = x 2 r (64+b) ∧ x 2 r (1+b) = x 2 r (128+b)) ∧
  y 2 r 3 = true ∧ y 3 r 128 = true ∧ y 4 r 0 = true

def Copy.edge (c : Copy) (r b : Nat) : Edge 7 :=
  ⟨c.src,c.dst,r,r,b,c.offset + b⟩

/-- A compact description of the expanded graph. No cross-row state is carried. -/
def Expands (g : Graph 7) (n : Nat) : Prop :=
  ∀ e, e ∈ g.edges ↔ ∃ c ∈ copies, ∃ r < n, ∃ b < c.width, e = c.edge r b

def Wired (n : Nat) (x y : Public 7) : Prop :=
  ∀ c ∈ copies, ∀ p ∈ runs n, ∀ r, p.1 ≤ r → r < p.1 + p.2 → ∀ b < c.width,
    boolToInt (y c.src r b) - boolToInt (x c.dst r (c.offset + b)) = 0

theorem wired_iff_edges {g : Graph 7} {n : Nat} (hn : n ≤ 65536)
    (layout : Expands g n) (x y : Public 7) : Wired n x y ↔ Edges g x y := by
  constructor
  · intro h e he
    obtain ⟨c,hc,r,hr,b,hb,rfl⟩ := (layout e).mp he
    obtain ⟨p,hp,lo,hi⟩ := (runs_iff hn).mpr hr
    exact h c hc p hp r lo hi b hb
  · intro h c hc p hp r lo hi b hb
    have hr := (runs_iff hn).mp ⟨p,hp,lo,hi⟩
    exact h (c.edge r b) ((layout _).mpr ⟨c,hc,r,hr,b,hb,rfl⟩)

/-- Once the cone equations hold, expanding the strided copies and pins
checks the same wires and fixed operands on each independent row. -/
theorem wide_checks_iff {g : Graph 7} {n : Nat} {x y : Public 7} {W : Tables 7}
    (hn : n ≤ 65536) (layout : Expands g n) (sat : Satisfies g x y W)
    (coin : Nat → Bool) :
    (Wired n x y ∧ (∀ p ∈ runs n, ∀ r, p.1 ≤ r → r < p.1 + p.2 → Pinned coin x r) ∧
      ∀ r < n, LocalChecks x y r) ↔
    (WireTies g x W ∧ ∀ r < n, Pinned coin x r ∧ LocalChecks x y r) := by
  rw [wired_iff_edges hn layout, edges_iff_wireTies sat]
  constructor
  · rintro ⟨h, pinsOk, localOk⟩
    refine ⟨h, fun r hr => ?_⟩
    obtain ⟨p,hp,lo,hi⟩ := (runs_iff hn).mpr hr
    exact ⟨pinsOk p hp r lo hi, localOk r hr⟩
  · rintro ⟨h, ok⟩
    exact ⟨h, fun p hp r lo hi => (ok r ((runs_iff hn).mp ⟨p,hp,lo,hi⟩)).1,
      fun r hr => (ok r hr).2⟩

end Wide

/-! A nonempty two-node integration case. The second descriptor uses an
affine complement, two blocks and two columns. Its first input is wired
to the single output of the copy node. -/
namespace Example

def copyDesc : ConeDesc := ⟨"copy",1,1,1,[3],[3],[]⟩
def notDesc : ConeDesc := ⟨"not",1,1,1,[4],[4],[[(1,1),(3,-1)]]⟩

theorem codecs : WfConeCodec copyDesc ∧ WfConeCodec notDesc := by
  have hc : WfConeKey "copy" := by
    unfold WfConeKey
    rw [show "copy".toUTF8.data.toList = [99,111,112,121] by decide +kernel]
    simp only [List.mem_cons,List.not_mem_nil,or_false]
    refine ⟨by decide,?_,by decide +kernel⟩
    intro b h
    rcases h with rfl|rfl|rfl|rfl <;> decide
  have hn : WfConeKey "not" := by
    unfold WfConeKey
    rw [show "not".toUTF8.data.toList = [110,111,116] by decide +kernel]
    simp only [List.mem_cons,List.not_mem_nil,or_false]
    refine ⟨by decide,?_,by decide +kernel⟩
    intro b h
    rcases h with rfl|rfl|rfl <;> decide
  simp [copyDesc,notDesc,WfConeCodec,WfOp,WfOpTerm,hc,hn]
  intro i b h
  omega

def copy := Node.ofCone copyDesc codecs.1 1 1 (by decide) (by decide) (by decide)
def invert := Node.ofCone notDesc codecs.2 2 2 (by decide) (by decide) (by decide)

def graph : Graph 2 where
  seed := [7,4]
  nodes i := if i.val = 0 then copy else invert
  edges := [⟨0,1,0,0,0,0⟩]
  ordered := by simp
  ports := by simp; decide

def inputs : Public 2 := fun _ _ _ => true
def outputs : Public 2 := fun i _ _ => i.val == 0
def blocks : Tables 2 := fun _ _ _ => 1

theorem satisfies : Satisfies graph inputs outputs blocks := by
  intro i j _
  have h : i = 0 ∨ i = 1 := by omega
  rcases h with rfl|rfl <;> rfl

theorem tied : Edges graph inputs outputs := by
  intro e he
  have : e = ⟨0,1,0,0,0,0⟩ := List.mem_singleton.mp he
  subst e
  rfl

def key (A : Mat) : Key := ⟨qProfileB4,7*256,A⟩

theorem accepted (A : Mat) (α : Fin 2 → Vec) :
    Accept graph (key A) inputs outputs (commit (key A) blocks)
      (fun i => gram (graph.nodes i) (inputs i) (blocks i)) α 1 (honest graph α blocks) :=
  completeness graph (key A) inputs outputs blocks α 1
    (fun _ _ _ _ _ => Nat.le_refl 1) satisfies tied

theorem round_trip (A : Mat) (α : Fin 2 → Vec) :
    let f := honest graph α blocks
    let T := commit (key A) blocks
    let G := fun i => gram (graph.nodes i) (inputs i) (blocks i)
    Accept graph (key A) inputs outputs T G α 1 f ∧
    Opens graph (key A) 1 T (extract f) ∧ WireTies graph inputs blocks ∧
    ((Satisfies graph inputs outputs (extract f) ∧ WireTies graph inputs (extract f) ∧
      Edges graph inputs outputs) ∨ BlockCollision graph (key A) 1 f) :=
  ⟨accepted A α,extract_opens (accepted A α),wires_of_public satisfies tied,
    (knowledge_soundness (show 2*1 < qProfileB4 by decide) (accepted A α)).2⟩
end Example

/-! ## General `0 < |δ| ≤ 254` `Bin_1`-Cleared Succinct Multi-`vk` Heterogeneous DAG Soundness
    (Zero Unfolded `f.leaf` Block Witnesses on the Verifier Wire!) -/

/-- Shared-block `Split.Layer` of height `H_blk = 65,536` for node `c` under the universal block
    Ajtai key `k` and shared-block `Bin_1` projection `J_blk` (`R` rows). -/
def nodeLayer (k : Key) (R : Nat) (J_blk : Mat) (c : Node) : Split.Layer :=
  { height := H_blk, cols := c.count, width := 1, key := k, nJ := R, J := J_blk }

/-- Total number of `H_blk` blocks across all `V` heterogeneous DAG nodes `∑_{i < V} B_i · K_i`. -/
def totalDagBlocks (g : Graph V) : Nat :=
  (List.finRange V).foldr (fun i acc => (g.nodes i).count + acc) 0

/-- Norm bound of `pool g αPool W` when every block `W i a` has `ℓ_∞` bound `bW` and every
    pooling weight satisfies `|αPool i a| ≤ bPoolAlpha`. -/
def poolNormBound (g : Graph V) (bW bPoolAlpha : Nat) : Nat :=
  totalDagBlocks g * (bW * bPoolAlpha)

private theorem pool_small (g : Graph V) (αPool : Fin V → Vec) (W : Tables V)
    (bW bPoolAlpha : Nat)
    (hW : ∀ i, Split.Short H_blk (g.nodes i).count bW (W i))
    (hA : ∀ i a, a < (g.nodes i).count → (αPool i a).natAbs ≤ bPoolAlpha) :
    Small H_blk (poolNormBound g bW bPoolAlpha) (pool g αPool W) := by
  intro t ht
  unfold pool poolNormBound totalDagBlocks
  generalize List.finRange V = is
  induction is with
  | nil => simp
  | cons i is ih =>
    simp only [List.foldr_cons, Nat.add_mul]
    have hHead : (sumR (g.nodes i).count (fun a => W i a t * αPool i a)).natAbs ≤
        (g.nodes i).count * (bW * bPoolAlpha) := by
      apply Split.sum_abs
      intro a ha
      dsimp only
      rw [Int.natAbs_mul]
      exact Nat.mul_le_mul (hW i a ha t ht) (hA i a ha)
    have hAdd := Int.natAbs_add_le
      (sumR (g.nodes i).count (fun a => W i a t * αPool i a))
      (is.foldr (fun i' z => sumR (g.nodes i').count (fun a => W i' a t * αPool i' a) + z) 0)
    omega

/--Extracted block tables `W*` recovered directly from general-`δ` (`0 < |δ| ≤ 254`) succinct
    folded transcripts `F` — **zero `f.leaf` unfolded witness tables required!** -/
def extractClearedTables (g : Graph V) (k : Key) (R : Nat) (J_blk : Mat)
    {T α X : Fin V → Mat} {b : Nat}
    (F : ∀ i : Fin V, Split.GeneralRowFork (nodeLayer k R J_blk (g.nodes i)) (T i) (α i) (X i) b 254) :
    Tables V :=
  fun i => Split.recoverCentered (nodeLayer k R J_blk (g.nodes i)) (F i)

/-- Folded `(V6) + (V7) + (V8)` succinct Gram check for node `c` on extracted/folded witness `W_i`
    at `τ`-column folding matrix `αGram` (no raw unfolded `f.leaf` sent to the verifier!):
    - `(V2)` symmetry: `G_i` is symmetric on `K × K`,
    - `(V6)` linear tie: `∑_r (Y_fold u r) = ∑_{j < K} G_i j j * αGram j u` for `u < τ`,
    - `(V7)` Gram contraction: `⟨Y_fold u, Y_fold v⟩ = αGram_{:,u}^T G_i αGram_{:,v}` for `u, v < τ`,
    - `(V8)` per-column boundary ports: `Boundary c (x j) (y j) (column c W_i j)` for `j < K`. -/
def SuccinctNodeGramAccept (c : Node) (τ : Nat) (x y : Nat → Nat → Bool)
    (G αGram W_i : Mat) : Prop :=
  (∀ j, j < c.K → ∀ k, k < c.K → G j k = G k j) ∧
  (let Yf := Split.fold c.K (blockRows c x W_i) αGram
   (∀ u, u < τ → sumR c.cone.rows.length (Yf u) = sumR c.K (fun j => G j j * αGram j u)) ∧
   (∀ u, u < τ → ∀ v, v < τ →
     ip c.cone.rows.length (Yf u) (Yf v) =
       quadForm c.K G (fun j => αGram j u) (fun j => αGram j v))) ∧
  (∀ j, j < c.K → Boundary c (x j) (y j) (column c W_i j))

private theorem fold_linear_sum (c : Node) (x : Nat → Nat → Bool) (W_i αGram : Mat) (u : Nat) :
    sumR c.cone.rows.length (Split.fold c.K (blockRows c x W_i) αGram u) =
      sumR c.K (fun j => sumR c.cone.rows.length (rows c (x j) (column c W_i j)) * αGram j u) := by
  have heq : Split.fold c.K (blockRows c x W_i) αGram u =
      fun r => ip c.K (fun j => rows c (x j) (column c W_i j) r) (fun j => αGram j u) := by
    funext r
    unfold Split.fold ip
    apply sumR_congr_ext; intro j _
    have hbr : blockRows c x W_i j r = rows c (x j) (column c W_i j) r :=
      (kronecker_rows c (x j) W_i j r).symm
    rw [hbr]
  rw [heq]
  have hcomm : ∀ (n1 n2 : Nat) (f : Nat → Nat → Int),
      sumR n1 (fun r => sumR n2 (fun j => f r j)) =
      sumR n2 (fun j => sumR n1 (fun r => f r j)) := by
    intro n1 n2 f; induction n1 with
    | zero =>
      have hz : ∀ m, sumR m (fun _ => (0 : Int)) = 0 := by intro m; induction m <;> simp_all [sumR]
      simp [sumR, hz]
    | succ n1 ihn1 => simp only [sumR, ihn1, sumR_add_ext]
  unfold ip
  rw [hcomm]
  apply sumR_congr_ext; intro j _
  exact sumR_mul_right_ext c.cone.rows.length (αGram j u) _

private theorem pool_mod_eq_of_opens (g : Graph V) (k : Key) (αPool : Fin V → Vec)
    (T W : Tables V) (r : Nat) (hr : r < k.rows)
    (hOpens : Opens g k (2 * b) (fun i a r' => T i a r' % (k.q : Int)) W) :
    pool g αPool T r % (k.q : Int) = pool g αPool (commit k W) r % (k.q : Int) := by
  unfold pool
  generalize List.finRange V = is
  induction is with
  | nil => simp
  | cons i is ih =>
    simp only [List.foldr_cons]
    have hHead : sumR (g.nodes i).count (fun a => T i a r * αPool i a) % (k.q : Int) =
        sumR (g.nodes i).count (fun a => commit k W i a r * αPool i a) % (k.q : Int) := by
      apply Split.mod_sum
      intro a ha
      have ho : k.apply H_blk (W i a) r = T i a r % (k.q : Int) := (hOpens i a ha).2 r hr
      change (T i a r * αPool i a) % (k.q : Int) = (k.apply H_blk (W i a) r * αPool i a) % (k.q : Int)
      rw [ho, Int.mul_emod (T i a r % (k.q : Int)), Int.emod_emod, ← Int.mul_emod]
    rw [Int.add_emod, hHead, ih, ← Int.add_emod]

/-- **General `0 < |δ| ≤ 254` `Bin_1`-Cleared Succinct Multi-`vk` Heterogeneous DAG Knowledge Soundness
    (`heterogeneous_dag_probabilistic_knowledge_soundness`)**:
    Upgrades `knowledge_soundness` by removing `units : Opens g k b T f.leaf` (no unfolded block
    witnesses in the verifier hypothesis!), binding every node `i : Fin V` to its deterministic
    `CONE1` byte descriptor `decodeConeBytes (coneBytes i) = some (g.nodes i).cone` and `vk_dag`,
    clearing arbitrary `INT8` differences `0 < |δ| ≤ 254` via the shared-block `Bin_1` projection
    `J_blk`, checking consistency against a single pooled outer vector `zPool`, and closing each
    node's heterogeneous circuit via `SuccinctNodeGramAccept`:
    EITHER:
    1. **Explicit Pooled `A_blk` Module-SIS Collision** (`Collision k H_blk ... (fun t => zPool t - pool g αPool W*)` — zero `∃ z`!),
    2. **`Bin_1` Fractional-Survival Bad Event** (`∃ i a, 2 ≤ (F i).denom a ∧ sq R ... ≤ bProj^2`,
       whose probability across all `totalDagBlocks g` blocks is bounded by `totalDagBlocks g / 2^R`
       via `Split.shared_block_bin1_union_bound`!),
    3. **Gram Matrix Bad-Challenge Event** (`∃ i, gram ≠ G i ∧ ∀ u v < τ, αGram_i^T (gram - G_i) αGram_i = 0`,
       bounded by `≤ epsGram |S| τ` per node by Theorem 2.1!),
    4. **Linear `(V6)` Bad-Challenge Event** (`∃ i j, G_i j j ≠ 1^T rows ∧ ∀ u < τ, ∑_j (1^T rows - G_i j j) αGram_i j u = 0`,
       bounded by `≤ 1 / |S|^τ` per node!),
    OR:
    5. **Full Multi-Circuit DAG Extraction**:
       - `vk_dag` & `decodeConeBytes` bind every node `i`'s exact `ConeDesc`,
       - `Opens g k (2 * b) T W*` and `zPool` agrees with `pool g αPool W*` on `[0, H_blk)`,
       - `Satisfies g x y W*` (`evalCone (g.nodes i).cone (x i j) (y i j) (column (g.nodes i) (W* i) j) = true`
         for **every** heterogeneous node `i : Fin V` and instance `j < K_i`), AND
       - **`WireTies g x W*` and `Edges g x y` hold across every cross-node DAG edge `e ∈ g.edges`**! -/
theorem heterogeneous_dag_probabilistic_knowledge_soundness
    (digest : Digest) (expand : Bytes → Key) (g : Graph V)
    (coneBytes : Fin V → Bytes)
    (hDec : ∀ i : Fin V, decodeConeBytes (coneBytes i) = some (g.nodes i).cone)
    (R τ b bPool bPoolAlpha : Nat) (bProj : Int) (J_blk : Mat)
    (x y : Public V) (T G α αGram X : Fin V → Mat)
    (αPool : Fin V → Vec) (zPool : Vec)
    (F : ∀ i : Fin V, Split.GeneralRowFork (nodeLayer (A_blk expand g) R J_blk (g.nodes i))
          (T i) (α i) (X i) b 254)
    (hq3 : 3 ≤ (A_blk expand g).q)
    (hOdd : (A_blk expand g).q % 2 = 1)
    (hbProj : 0 ≤ bProj)
    (hProjMargin : 2 * (254 : Int) * bProj + 2 * (2 * (b : Int)) < ((A_blk expand g).q : Int))
    (hSafe : 2 * 254 * (2 * b) + 2 * b < (A_blk expand g).q)
    (hPoolSafe : bPool + poolNormBound g (2 * b) bPoolAlpha < (A_blk expand g).q)
    (hV1 : ∀ i : Fin V, ∀ a, a < (g.nodes i).count →
      sq R (fun r => T i a ((A_blk expand g).rows + r)) ≤ bProj * bProj)
    (hPoolShort : Small H_blk bPool zPool)
    (hPoolAlpha : ∀ i a, a < (g.nodes i).count → (αPool i a).natAbs ≤ bPoolAlpha)
    (hPoolOpen : ∀ r, r < (A_blk expand g).rows →
      (A_blk expand g).apply H_blk zPool r = pool g αPool T r % ((A_blk expand g).q : Int))
    (hNodeGram : ∀ i : Fin V,
      SuccinctNodeGramAccept (g.nodes i) τ (x i) (y i) (G i) (αGram i)
        (extractClearedTables g (A_blk expand g) R J_blk F i))
    (hEdges : Edges g x y) :
    let k := A_blk expand g
    let Wstar := extractClearedTables g k R J_blk F
    -- (1) Explicit pooled `A_blk` Module-SIS collision vector (`zPool - pool g αPool W*`):
    Collision k H_blk (bPool + poolNormBound g (2 * b) bPoolAlpha)
      (fun t => zPool t - pool g αPool Wstar t) ∨
    -- (2) `Bin_1` fractional-clearing bad event (`≤ totalDagBlocks g / 2^R`):
    (∃ (i : Fin V) (a : Nat), a < (g.nodes i).count ∧ 2 ≤ (F i).denom a ∧
      sq R (fun r => ctrMod k.q (ip H_blk (J_blk r) (Wstar i a))) ≤ bProj * bProj) ∨
    -- (3) Quadratic Gram contraction bad-`αGram` event (`≤ epsGram |S| τ` per node):
    (∃ (i : Fin V),
      (∃ j1, j1 < (g.nodes i).K ∧ ∃ j2, j2 < (g.nodes i).K ∧
        gram (g.nodes i) (x i) (Wstar i) j1 j2 ≠ G i j1 j2) ∧
      (∀ u, u < τ → ∀ v, v < τ →
        quadForm (g.nodes i).K
          (fun j1 j2 => gram (g.nodes i) (x i) (Wstar i) j1 j2 - G i j1 j2)
          (fun j1 => αGram i j1 u) (fun j2 => αGram i j2 v) = 0)) ∨
    -- (4) Linear `(V6)` bad-`αGram` event (`≤ 1 / |S|^τ` per node):
    (∃ (i : Fin V),
      (∃ j, j < (g.nodes i).K ∧
        sumR (g.nodes i).cone.rows.length (rows (g.nodes i) (x i j) (column (g.nodes i) (Wstar i) j)) ≠ G i j j) ∧
      (∀ u, u < τ →
        sumR (g.nodes i).K (fun j =>
          (sumR (g.nodes i).cone.rows.length (rows (g.nodes i) (x i j) (column (g.nodes i) (Wstar i) j)) -
           G i j j) * αGram i j u) = 0)) ∨
    -- (5) Full multi-circuit extraction across the entire heterogeneous DAG:
    ((∀ i : Fin V, decodeConeBytes (coneBytes i) = some (g.nodes i).cone ∧
       vk_i digest (g.nodes i) = (digest (encodeConeBytes (g.nodes i).cone), (g.nodes i).B, (g.nodes i).K)) ∧
     Opens g k (2 * b) (fun i a r => T i a r % (k.q : Int)) Wstar ∧
     (∀ t, t < H_blk → zPool t = pool g αPool Wstar t) ∧
     Satisfies g x y Wstar ∧
     WireTies g x Wstar ∧
     Edges g x y) := by
  intro k Wstar
  -- Step 1: Check whether ANY node hits the `Bin_1` fractional-survival bad event:
  by_cases hBadBin1 : ∃ (i : Fin V) (a : Nat), a < (g.nodes i).count ∧ 2 ≤ (F i).denom a ∧
      sq R (fun r => ctrMod k.q (ip H_blk (J_blk r) (Wstar i a))) ≤ bProj * bProj
  · exact .inr (.inl hBadBin1)
  · -- Every node `i : Fin V` clears denominators to `1` over `ℤ`:
    have hNodeCleared : ∀ i : Fin V,
        Split.Short H_blk (g.nodes i).count (2 * b) (Wstar i) ∧
        Split.Extracted (nodeLayer k R J_blk (g.nodes i)) (T i) (Wstar i) := by
      intro i
      rcases Split.layer_bin1_denom_reset (l := nodeLayer k R J_blk (g.nodes i))
          hq3 hOdd (by decide) (Nat.le_refl R) hbProj hProjMargin hSafe (hV1 i) (F i) with
        ⟨hSh, _, hExt⟩ | ⟨a, ha, hd2, hSq⟩
      · exact ⟨hSh, hExt⟩
      · exact False.elim (hBadBin1 ⟨i, a, ha, hd2, hSq⟩)
    have hOpens : Opens g k (2 * b) (fun i a r => T i a r % (k.q : Int)) Wstar := by
      intro i a ha
      obtain ⟨hSh, hExt⟩ := hNodeCleared i
      refine ⟨hSh a ha, fun r hr => ?_⟩
      have he := hExt a ha r (Nat.lt_of_lt_of_le hr (Nat.le_add_right _ _))
      simp only [Split.Layer.observe, Split.Layer.reduce, Split.Layer.form,
        nodeLayer, hr, ↓reduceIte] at he
      exact he
    -- Step 2: Check pooled `A_blk` consistency `zPool = pool g αPool Wstar` on `[0, H_blk)`:
    have hPoolWShort : Small H_blk (poolNormBound g (2 * b) bPoolAlpha) (pool g αPool Wstar) :=
      pool_small g αPool Wstar (2 * b) bPoolAlpha (fun i => (hNodeCleared i).1) hPoolAlpha
    have hPoolModEq : ∀ r, r < k.rows →
        k.apply H_blk zPool r = k.apply H_blk (pool g αPool Wstar) r := by
      intro r hr
      rw [hPoolOpen r hr, pool_hom g k αPool Wstar r]
      exact pool_mod_eq_of_opens g k αPool T Wstar r hr hOpens
    -- Use `opening_unique_or_msis`-style difference bound for asymmetric norms `bPool` and `poolNormBound`:
    by_cases hPoolEq : ∀ t, t < H_blk → zPool t = pool g αPool Wstar t
    · -- Step 3: Check quadratic Gram bad-`αGram` event:
      by_cases hBadGram : ∃ (i : Fin V),
          (∃ j1, j1 < (g.nodes i).K ∧ ∃ j2, j2 < (g.nodes i).K ∧
            gram (g.nodes i) (x i) (Wstar i) j1 j2 ≠ G i j1 j2) ∧
          (∀ u, u < τ → ∀ v, v < τ →
            quadForm (g.nodes i).K
              (fun j1 j2 => gram (g.nodes i) (x i) (Wstar i) j1 j2 - G i j1 j2)
              (fun j1 => αGram i j1 u) (fun j2 => αGram i j2 v) = 0)
      · exact .inr (.inr (.inl hBadGram))
      · -- Step 4: Check linear `(V6)` bad-`αGram` event:
        by_cases hBadV6 : ∃ (i : Fin V),
            (∃ j, j < (g.nodes i).K ∧
              sumR (g.nodes i).cone.rows.length
                (rows (g.nodes i) (x i j) (column (g.nodes i) (Wstar i) j)) ≠ G i j j) ∧
            (∀ u, u < τ →
              sumR (g.nodes i).K (fun j =>
                (sumR (g.nodes i).cone.rows.length
                  (rows (g.nodes i) (x i j) (column (g.nodes i) (Wstar i) j)) -
                 G i j j) * αGram i j u) = 0)
        · exact .inr (.inr (.inr (.inl hBadV6)))
        · -- Neither `Bin_1`, `Gram`, nor `V6` bad event occurred -> EVERY node satisfies `Leaf`!
          have hAllLeaves : ∀ i : Fin V, Leaf (g.nodes i) (x i) (y i) (G i) (Wstar i) := by
            intro i
            obtain ⟨_, ⟨hV6_i, hV7_i⟩, hBnd_i⟩ := hNodeGram i
            have hGramEq : ∀ j1, j1 < (g.nodes i).K → ∀ j2, j2 < (g.nodes i).K →
                G i j1 j2 = gram (g.nodes i) (x i) (Wstar i) j1 j2 := by
              intro j1 hj1 j2 hj2
              by_cases heq : gram (g.nodes i) (x i) (Wstar i) j1 j2 = G i j1 j2
              · exact heq.symm
              · exfalso
                apply hBadGram
                refine ⟨i, ⟨j1, hj1, j2, hj2, heq⟩, fun u hu v hv => ?_⟩
                have hgc := gram_contraction (g.nodes i) (x i) (Wstar i) (αGram i) u v
                dsimp only at hgc
                have hv7 := hV7_i u hu v hv
                rw [hgc] at hv7
                -- `quadForm K gram - quadForm K G = quadForm K (gram - G)`:
                unfold quadForm matVec at hv7 ⊢
                dsimp only [ip] at hv7 ⊢
                have hsub_qf :
                    sumR (g.nodes i).K (fun a => αGram i a u *
                      sumR (g.nodes i).K (fun b =>
                        (gram (g.nodes i) (x i) (Wstar i) a b - G i a b) * αGram i b v)) =
                    sumR (g.nodes i).K (fun a => αGram i a u *
                      sumR (g.nodes i).K (fun b => gram (g.nodes i) (x i) (Wstar i) a b * αGram i b v)) -
                    sumR (g.nodes i).K (fun a => αGram i a u *
                      sumR (g.nodes i).K (fun b => G i a b * αGram i b v)) := by
                  rw [← sumR_sub_ext]
                  apply sumR_congr_ext; intro a _
                  rw [← Int.mul_sub, ← sumR_sub_ext]
                  apply congrArg (αGram i a u * ·)
                  apply sumR_congr_ext; intro b _; exact Int.sub_mul _ _ _
                rw [hsub_qf, hv7, Int.sub_self]
            have hDiagEq : ∀ j, j < (g.nodes i).K →
                G i j j = sumR (g.nodes i).cone.rows.length
                  (rows (g.nodes i) (x i j) (column (g.nodes i) (Wstar i) j)) := by
              intro j hj
              by_cases heq : sumR (g.nodes i).cone.rows.length
                  (rows (g.nodes i) (x i j) (column (g.nodes i) (Wstar i) j)) = G i j j
              · exact heq.symm
              · exfalso
                apply hBadV6
                refine ⟨i, ⟨j, hj, heq⟩, fun u hu => ?_⟩
                have hv6 := hV6_i u hu
                rw [fold_linear_sum] at hv6
                have hdiff : sumR (g.nodes i).K (fun j' =>
                    (sumR (g.nodes i).cone.rows.length
                      (rows (g.nodes i) (x i j') (column (g.nodes i) (Wstar i) j')) -
                     G i j' j') * αGram i j' u) =
                    sumR (g.nodes i).K (fun j' =>
                      sumR (g.nodes i).cone.rows.length
                        (rows (g.nodes i) (x i j') (column (g.nodes i) (Wstar i) j')) * αGram i j' u) -
                    sumR (g.nodes i).K (fun j' => G i j' j' * αGram i j' u) := by
                  rw [← sumR_sub_ext]
                  apply sumR_congr_ext; intro j' _; exact Int.sub_mul _ _ _
                change sumR (g.nodes i).K (fun j' =>
                    sumR (g.nodes i).cone.rows.length
                      (rows (g.nodes i) (x i j') (column (g.nodes i) (Wstar i) j')) * αGram i j' u) =
                  sumR (g.nodes i).K (fun j' => G i j' j' * αGram i j' u) at hv6
                rw [hdiff, hv6, Int.sub_self]
            exact ⟨hGramEq, fun j hj => ⟨hDiagEq j hj, hBnd_i j hj⟩⟩
          have hSat : Satisfies g x y Wstar :=
            fun i j hj => ((leaf_iff ..).mp (hAllLeaves i)).2 j hj
          exact .inr (.inr (.inr (.inr
            ⟨fun i => ⟨hDec i, rfl⟩, hOpens, hPoolEq, hSat,
             wires_of_public hSat hEdges, hEdges⟩)))
    · -- Explicit pooled collision `zPool - pool g αPool Wstar`:
      left
      obtain ⟨t0, ht0_not⟩ := Classical.not_forall.mp hPoolEq
      obtain ⟨ht0, hne_t0⟩ := Classical.not_imp.mp ht0_not
      have hDiffShort : Small H_blk (bPool + poolNormBound g (2 * b) bPoolAlpha)
          (fun t => zPool t - pool g αPool Wstar t) := by
        intro t ht
        have h1 := hPoolShort t ht
        have h2 := hPoolWShort t ht
        have hsub := Int.natAbs_sub_le (zPool t) (pool g αPool Wstar t)
        dsimp only; omega
      refine ⟨⟨t0, ht0, ?_⟩, ?_, small_sq hDiffShort⟩
      · intro hdvd
        have hlt_q : (zPool t0 - pool g αPool Wstar t0).natAbs < (k.q : Int).natAbs := by
          have hb := hDiffShort t0 ht0
          dsimp only [k] at hb hPoolSafe ⊢
          rw [Int.natAbs_natCast]
          omega
        have hzero := Int.eq_zero_of_dvd_of_natAbs_lt_natAbs hdvd hlt_q
        exact hne_t0 (Int.eq_of_sub_eq_zero hzero)
      · intro r hr
        have hm := hPoolModEq r hr
        unfold Key.apply at hm ⊢
        rw [ip_difference, Int.sub_emod, hm, Int.sub_self, Int.zero_emod]

end Spliff.HeterogeneousDag
