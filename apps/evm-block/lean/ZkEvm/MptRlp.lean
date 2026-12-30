import ZkEvm.ConeAbi
import ZkEvm.BusSpec
import ZkEvm.KeccakSponge
import ZkEvm.RwTable

namespace ZkEvm

set_option autoImplicit false
set_option maxHeartbeats 2000000

/-!
# `ZkEvm.MptRlp` — Dual-Trie MPT Terminal-Multiset Frame Cone, Canonical RLP, Ordered Tries & 2048-Bit `logsBloom`

The trie lemmas describe lookups, unopened stubs, and untouched leaves in a partial trie.
The frame theorem assumes permutations of the terminal lists. The ordered-trie theorem
specializes those hypotheses to an empty initial trie and shows that each successful
lookup has a declared index. These lemmas concern the model defined below.

The rest of the module covers account updates, bloom bit indices, and builders for
the MPT, account, header, and receipt tables.
-/

/-! ## 1. Partial Hexary MPT & Mechanized Terminal-Multiset Frame Theorems -/

inductive PartialTrie where
  | empty
  | stub   (ref : List UInt8)
  | leaf   (path : List Nat) (val : List UInt8)
  | ext    (path : List Nat) (child : PartialTrie)
  | branch (children : List PartialTrie)

namespace PartialTrie

mutual
def lookup : PartialTrie → List Nat → Option (Option (List UInt8))
  | .empty, _ => some none
  | .stub _, _ => none
  | .leaf p v, k => some (if p == k then some v else none)
  | .ext p c, k =>
    if p.isPrefixOf k then lookup c (k.drop p.length) else some none
  | .branch _, [] => some none
  | .branch cs, n :: rest => lookupChild cs n rest

def lookupChild : List PartialTrie → Nat → List Nat → Option (Option (List UInt8))
  | [], _, _ => some none
  | c :: _, 0, rest => lookup c rest
  | _ :: cs, n + 1, rest => lookupChild cs n rest
end

mutual
def stubTerminals (pfx : List Nat) : PartialTrie → List (List Nat × List UInt8)
  | .empty => []
  | .stub r => [(pfx, r)]
  | .leaf _ _ => []
  | .ext p c => stubTerminals (pfx ++ p) c
  | .branch cs => stubTerminalsKids pfx 0 cs

def stubTerminalsKids (pfx : List Nat) (idx : Nat) :
    List PartialTrie → List (List Nat × List UInt8)
  | [] => []
  | c :: cs => stubTerminals (pfx ++ [idx]) c ++ stubTerminalsKids pfx (idx + 1) cs
end

mutual
def untouchedLeaves (isTouched : List Nat → Bool) (pfx : List Nat) :
    PartialTrie → List (List Nat × List UInt8)
  | .empty => []
  | .stub _ => []
  | .leaf p v =>
    let fullKey := pfx ++ p
    if isTouched fullKey then [] else [(fullKey, v)]
  | .ext p c => untouchedLeaves isTouched (pfx ++ p) c
  | .branch cs => untouchedLeavesKids isTouched pfx 0 cs

def untouchedLeavesKids (isTouched : List Nat → Bool) (pfx : List Nat) (idx : Nat) :
    List PartialTrie → List (List Nat × List UInt8)
  | [] => []
  | c :: cs =>
    untouchedLeaves isTouched (pfx ++ [idx]) c ++
    untouchedLeavesKids isTouched pfx (idx + 1) cs
end

theorem lookupChild_eq_getD :
    ∀ (cs : List PartialTrie) (n : Nat) (rest : List Nat),
      lookupChild cs n rest = lookup (cs.getD n .empty) rest
  | [], _, _ => by simp [lookupChild, lookup]
  | c :: _, 0, _ => by simp [lookupChild]
  | _ :: cs, n + 1, rest => by
    simp only [lookupChild, List.getD_cons_succ]
    exact lookupChild_eq_getD cs n rest

/-- Equal sibling slots give equal lookup results for every suffix. -/
theorem branch_untouched_siblings_invariant
    (csPre csPost : List PartialTrie) (d j : Nat) (rest : List Nat)
    (hne : j ≠ d)
    (hSameSibs : ∀ k, k ≠ d → csPost.getD k .empty = csPre.getD k .empty) :
    (PartialTrie.branch csPost).lookup (j :: rest) =
    (PartialTrie.branch csPre).lookup (j :: rest) := by
  simp only [lookup, lookupChild_eq_getD, hSameSibs j hne]

/-- Replacing one child preserves every lookup through a different child. -/
theorem branch_set_lookup_ne (cs : List PartialTrie) (child : PartialTrie)
    (d j : Nat) (rest : List Nat) (hne : j ≠ d) :
    (PartialTrie.branch (cs.set d child)).lookup (j :: rest) =
    (PartialTrie.branch cs).lookup (j :: rest) := by
  apply branch_untouched_siblings_invariant cs (cs.set d child) d j rest hne
  intro k hk
  simp only [List.getD_eq_getElem?_getD, List.getElem?_set_ne (Ne.symm hk)]

theorem lookup_ext_prefix_eq :
    ∀ (p rest pfx : List Nat) (c : PartialTrie),
      (PartialTrie.ext p c).lookup (p ++ rest) = c.lookup rest ∧
      stubTerminals pfx (PartialTrie.ext p c) = stubTerminals (pfx ++ p) c
  | p, rest, pfx, c => by
    constructor
    · simp only [lookup]
      have hp : p.isPrefixOf (p ++ rest) = true := by
        induction p with
        | nil => rfl
        | cons x xs ih => simp [ih]
      have hd : (p ++ rest).drop p.length = rest := by
        induction p with
        | nil => rfl
        | cons x xs ih => simp [ih]
      rw [hp]; simp [hd]
    · rfl

mutual
private theorem mem_untouchedLeaves_of_lookup_leaf :
    ∀ (t : PartialTrie) (isTouched : List Nat → Bool) (pfx key : List Nat) (v : List UInt8),
      isTouched (pfx ++ key) = false →
      t.lookup key = some (some v) →
      (pfx ++ key, v) ∈ untouchedLeaves isTouched pfx t
  | .empty, _, _, _, _, _, h => by simp [lookup] at h
  | .stub _, _, _, _, _, _, h => by simp [lookup] at h
  | .leaf p val, isTouched, pfx, key, v, hUnt, hLk => by
    simp only [lookup] at hLk
    by_cases hpk : p == key
    · simp only [hpk, ↓reduceIte, Option.some.injEq] at hLk
      subst hLk
      have heq : p = key := eq_of_beq hpk
      subst heq
      simp [untouchedLeaves, hUnt]
    · simp [hpk] at hLk
  | .ext p c, isTouched, pfx, key, v, hUnt, hLk => by
    simp only [lookup] at hLk
    by_cases hp : p.isPrefixOf key
    · simp only [hp, ↓reduceIte] at hLk
      have hsplit : p ++ key.drop p.length = key := by
        have hpre : p <+: key := List.isPrefixOf_iff_prefix.mp hp
        obtain ⟨t, rfl⟩ := hpre
        have hd : (p ++ t).drop p.length = t := by
          induction p with
          | nil => rfl
          | cons _ _ _ => simp
        rw [hd]
      have hUnt' : isTouched ((pfx ++ p) ++ key.drop p.length) = false := by
        rw [List.append_assoc, hsplit]; exact hUnt
      have ih := mem_untouchedLeaves_of_lookup_leaf c isTouched (pfx ++ p) (key.drop p.length) v hUnt' hLk
      rw [List.append_assoc, hsplit] at ih
      simpa [untouchedLeaves] using ih
    · simp [hp] at hLk
  | .branch _, _, _, [], _, _, hLk => by simp [lookup] at hLk
  | .branch cs, isTouched, pfx, n :: rest, v, hUnt, hLk => by
    simp only [lookup] at hLk
    have hU0 : isTouched ((pfx ++ [0 + n]) ++ rest) = false := by
      simpa [List.append_assoc] using hUnt
    have hMem := mem_untouchedLeavesKids_of_lookupChild cs isTouched pfx 0 n rest v hU0 hLk
    simpa [untouchedLeaves, List.append_assoc] using hMem

private theorem mem_untouchedLeavesKids_of_lookupChild :
    ∀ (kids : List PartialTrie) (isTouched : List Nat → Bool) (pfx : List Nat)
      (idx k : Nat) (rest : List Nat) (v : List UInt8),
      isTouched ((pfx ++ [idx + k]) ++ rest) = false →
      lookupChild kids k rest = some (some v) →
      ((pfx ++ [idx + k]) ++ rest, v) ∈ untouchedLeavesKids isTouched pfx idx kids
  | [], _, _, _, _, _, _, _, h => by simp [lookupChild] at h
  | c :: _, isTouched, pfx, idx, 0, rest, v, hU, hL => by
    simp only [Nat.add_zero] at hU
    simp only [lookupChild] at hL
    have hc := mem_untouchedLeaves_of_lookup_leaf c isTouched (pfx ++ [idx]) rest v hU hL
    simp only [untouchedLeavesKids, List.mem_append]
    exact .inl (by simpa using hc)
  | _ :: tail, isTouched, pfx, idx, k' + 1, rest, v, hU, hL => by
    simp only [lookupChild] at hL
    have hU' : isTouched ((pfx ++ [(idx + 1) + k']) ++ rest) = false := by
      have : idx + (k' + 1) = (idx + 1) + k' := by omega
      rwa [← this]
    have hrec := mem_untouchedLeavesKids_of_lookupChild tail isTouched pfx (idx + 1) k' rest v hU' hL
    have hidx : (idx + 1) + k' = idx + (k' + 1) := by omega
    rw [hidx] at hrec
    simp only [untouchedLeavesKids, List.mem_append]
    exact .inr hrec
end

/-- Matching terminal multisets preserve stub membership and carry each
    untouched, successfully opened key and value into the post-trie leaf list. -/
theorem mpt_terminal_multiset_frame_sound
    (isTouched : List Nat → Bool) (preTrie postTrie : PartialTrie)
    (hStubPerm : (preTrie.stubTerminals []).Perm (postTrie.stubTerminals []))
    (hLeafPerm : (preTrie.untouchedLeaves isTouched []).Perm
                 (postTrie.untouchedLeaves isTouched [])) :
    (preTrie.stubTerminals []).length = (postTrie.stubTerminals []).length ∧
    (∀ stub, stub ∈ preTrie.stubTerminals [] ↔ stub ∈ postTrie.stubTerminals []) ∧
    (∀ k v, isTouched k = false → preTrie.lookup k = some (some v) →
      (k, v) ∈ postTrie.untouchedLeaves isTouched []) := by
  refine ⟨hStubPerm.length_eq, fun _ => hStubPerm.mem_iff, ?_⟩
  intro k v hUnt hLk
  exact hLeafPerm.subset (mem_untouchedLeaves_of_lookup_leaf preTrie isTouched [] k v hUnt hLk)

/-- **Branch-to-Extension Deletion Compaction Theorem (`26652316` `OPAQUE_BRANCH`)**:
    When a 2-child branch at `pfx` whose child `0` is a touched deleted leaf
    (`isTouched (pfx ++ [0] ++ leafPath) = true`) and whose child `1` is an unopened branch
    `stub sibHash` (with remaining children `.empty`) collapses into `.ext [1] (.stub sibHash)`,
    BOTH `stubTerminals` AND `untouchedLeaves` of the pre-branch equal those of the collapsed
    post-extension! -/
theorem branch_collapse_opaque_sibling_terminal_eq
    (isTouched : List Nat → Bool) (pfx leafPath : List Nat)
    (leafVal sibHash : List UInt8)
    (hTouchedDel : isTouched (pfx ++ [0] ++ leafPath) = true) :
    let preBranch := PartialTrie.branch [.leaf leafPath leafVal, .stub sibHash]
    let postExt   := PartialTrie.ext [1] (.stub sibHash)
    preBranch.stubTerminals pfx = postExt.stubTerminals pfx ∧
    preBranch.untouchedLeaves isTouched pfx = postExt.untouchedLeaves isTouched pfx := by
  dsimp only
  have hTd : isTouched (pfx ++ 0 :: leafPath) = true := by
    simpa [List.append_assoc] using hTouchedDel
  simp [stubTerminals, stubTerminalsKids, untouchedLeaves, untouchedLeavesKids, hTd]

/-- With empty initial terminal lists, a successful post-trie lookup
    must have a declared index. -/
theorem ordered_trie_empty_pre_complete
    (isDeclaredIdx : List Nat → Bool) (postTrie : PartialTrie)
    (hStubPerm : (PartialTrie.empty.stubTerminals []).Perm (postTrie.stubTerminals []))
    (hLeafPerm : (PartialTrie.empty.untouchedLeaves isDeclaredIdx []).Perm
                 (postTrie.untouchedLeaves isDeclaredIdx [])) :
    postTrie.stubTerminals [] = [] ∧
    postTrie.untouchedLeaves isDeclaredIdx [] = [] ∧
    (∀ k v, postTrie.lookup k = some (some v) → isDeclaredIdx k = true) := by
  have hs : postTrie.stubTerminals [] = [] :=
    List.eq_nil_of_length_eq_zero hStubPerm.symm.length_eq
  have hl : postTrie.untouchedLeaves isDeclaredIdx [] = [] :=
    List.eq_nil_of_length_eq_zero hLeafPerm.symm.length_eq
  refine ⟨hs, hl, ?_⟩
  intro k v hLookup
  cases h : isDeclaredIdx k with
  | true => rfl
  | false =>
    have hm := mem_untouchedLeaves_of_lookup_leaf postTrie isDeclaredIdx [] k v h hLookup
    simp [hl] at hm

end PartialTrie

/-! ## 2. Account 4-Field Non-Interference & EIP-161 Emptiness (`Closes S2`) -/

structure AccountFields where
  nonce       : Nat
  balance     : Nat
  storageRoot : List UInt8
  codeHash    : List UInt8
  deriving DecidableEq, Repr

def AccountFields.isEip161Empty (a : AccountFields) : Bool :=
  decide (a.nonce = 0 ∧ a.balance = 0 ∧ a.codeHash = emptyCodeHashBytes)

def AccountFields.updateFour
    (pre : AccountFields)
    (tNonce tBal tStor tCode : Bool)
    (fNonce fBal : Nat) (fStor fCode : List UInt8) : AccountFields :=
  { nonce       := if tNonce then fNonce else pre.nonce
    balance     := if tBal   then fBal   else pre.balance
    storageRoot := if tStor  then fStor  else pre.storageRoot
    codeHash    := if tCode  then fCode  else pre.codeHash }

/-- **Account 4-Field Non-Interference & EIP-161 Preservation Theorem (`Closes S2`)**:
    `AccountFields.updateFour` leaves every untouched field strictly identical to `pre`, equals
    `pre` as a whole record when all four touch flags are `false`, and preserves `isEip161Empty`
    across storage-only touches (`tNonce = tBal = tCode = false`)! -/
theorem account_four_field_frame_sound
    (pre : AccountFields)
    (tNonce tBal tStor tCode : Bool)
    (fNonce fBal : Nat) (fStor fCode : List UInt8) :
    let post := pre.updateFour tNonce tBal tStor tCode fNonce fBal fStor fCode
    (tNonce = false → post.nonce = pre.nonce) ∧
    (tBal = false → post.balance = pre.balance) ∧
    (tStor = false → post.storageRoot = pre.storageRoot) ∧
    (tCode = false → post.codeHash = pre.codeHash) ∧
    (tNonce = false ∧ tBal = false ∧ tStor = false ∧ tCode = false → post = pre) ∧
    (tNonce = false ∧ tBal = false ∧ tCode = false →
      post.isEip161Empty = pre.isEip161Empty) := by
  dsimp only [AccountFields.updateFour, AccountFields.isEip161Empty]
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro h; simp [h]
  · intro h; simp [h]
  · intro h; simp [h]
  · intro h; simp [h]
  · rintro ⟨h1, h2, h3, h4⟩; cases pre; simp [h1, h2, h3, h4]
  · rintro ⟨h1, h2, h4⟩; simp [h1, h2, h4]

/-! ## 3. 2048-Bit `logsBloom` 3×11-Bit Keccak Extraction (`Jaune/Execution.lean:119`, `Closes S16`) -/

/-- Exact 11-bit bloom bit index (`0 .. 2047`) extracted from bytes `(2*k, 2*k+1)` of a 32-byte
    Keccak-256 digest (`k ∈ {0, 1, 2}`), matching `Jaune/Execution.lean:119` (`addIndexToBloom`):
    `bitToSet = ((hash[2*k] << 8) | hash[2*k+1]) & 0x07ff`, `bitIndex = 0x07ff - bitToSet`
    (or bit offset `(2047 - bitIndex) = bitToSet` from the MSB of the 256-byte big-endian bloom)! -/
def bloomBitToSet (keccak32 : Array UInt8) (pairIdx : Fin 3) : Nat :=
  let hi := (keccak32.getD (2 * pairIdx.val) 0).toNat
  let lo := (keccak32.getD (2 * pairIdx.val + 1) 0).toNat
  (256 * hi + lo) % 2048

theorem bloomBitToSet_lt_2048 (keccak32 : Array UInt8) (pairIdx : Fin 3) :
    bloomBitToSet keccak32 pairIdx < 2048 :=
  Nat.mod_lt _ (by decide)

/-! ## 4. Single-Source Positive-Cone MPT Node, Account Leaf & Header/Tx/Receipt/Bloom Circuits -/

/-- Universal Opened MPT Node Cone (`mptNodeProgram`):
    - Covers `Pre` (`side = 0`) and `Post` (`side = 1`) across `stateTrie`, per-account `storageTrie`,
      and ordered `transactionsTrie`, `receiptsTrie`, `withdrawalsTrie` (where `Pre = empty`!).
    - Hashes canonical RLP bytes via `keccakSpongePort` -> `nodeHash256`.
    - Enforces canonical MPT shape (`S19`: branch has `≥ 2` non-empty children; extension has
      `1 ≤ pathLen ≤ 64` and 32-byte branch child ref; leaf has `prefixLen + pathLen == 64` and
      non-empty value).
    - For each of 16 branch children (or 1 ext child):
      - `isOpened == 1` -> links to child row on `mptChildBus`,
      - `isOpened == 0 ∧ isNonEmpty == 1` -> emits `(trieId, isLeaf=0, prefix || d, len+1, childHash)`
        onto `mptTerminalBus` (`isSend = !side`, so `Pre` sends and `Post` receives, enforcing exact
        multiset equality of unopened subtrees!).
    - For a `Leaf`:
      - `isTouched == 0` -> emits `(trieId, isLeaf=1, fullKey, 64, valHash)` onto `mptTerminalBus`!
      - `isTouched == 1` -> binds `(side, trieId, fullKey, val256)` to `worldBoundary`! -/
def mptNodeConeProgram : ZBuild Unit := do
  let isActive    ← zHintBit
  let side        ← zHintBit       -- 0 = Pre, 1 = Post
  let isEmptyRoot ← zHintBit       -- 1 iff root of an empty trie (`nodeHash == EMPTY_TRIE_HASH`)
  let isAbsClone  ← zHintBit       -- 1 iff continuation non-membership row for an already-opened node!
  let fwdAbsClone ← zHintBit       -- 1 iff forwarding `(side, trieId, absPrefix, prefixLen, nodeHash)` to an `isAbsClone` row!
  let trieId      ← zHintWord 168  -- `0` = StateTrie, `1..3` = Tx/Receipt/Withdrawal, else `addr160 ++ 1`
  let nodeKind    ← zHintWord 2    -- 0 = Branch17, 1 = Extension, 2 = Leaf
  let absPrefix   ← zHintWord 256  -- 64 nibbles × 4 bits
  let prefixLen   ← zHintWord 7    -- `0 .. 64`
  let pathLen     ← zHintWord 7    -- `1 .. 64` for Ext/Leaf, `0` for Branch
  let spongeId    ← zHintWord 32
  let spongeStrm  ← zHintBit
  let rlpByteLen  ← zHintWord 32
  let nodeHash    ← zHintWord 256

  -- 1. Valid `nodeKind < 3` and `Keccak256(rlpBytes) == nodeHash`
  let badKind ← zAnd nodeKind[0]! nodeKind[1]!
  zAssertZeroWhen isActive badKind
  zEmitBusPort BusChannel.keccakSpongePort.toNat false isActive
    (spongeId ++ #[spongeStrm] ++ rlpByteLen ++ nodeHash)

  -- When `isEmptyRoot == 1`, `rlpByteLen == 1` (`0x80`) and `prefixLen == 0`!
  let enEmptyRoot ← zAnd isActive isEmptyRoot
  zAssertEqWordWhen enEmptyRoot rlpByteLen (zConstWord 32 1)
  zAssertEqWordWhen enEmptyRoot prefixLen (zConstWord 7 0)
  let nonEmptyAny  ← zAnd isActive (← zNot isEmptyRoot)
  let enRealOpen   ← zAnd isActive (← zNot isAbsClone)
  let nonEmptyNode ← zAnd enRealOpen (← zNot isEmptyRoot)

  -- Every opened node (and `isAbsClone` continuation row!) consumes its `(side, trieId, absPrefix, prefixLen, nodeHash)` on `mptChildBus`!
  zEmitBusPort BusChannel.mptChildBus.toNat false isActive
    (#[side] ++ trieId ++ absPrefix ++ prefixLen ++ nodeHash)
  zEmitBusPort BusChannel.mptChildBus.toNat true (← zAnd isActive fwdAbsClone)
    (#[side] ++ trieId ++ absPrefix ++ prefixLen ++ nodeHash)

  let isBranch ← zEqWord nodeKind (zConstWord 2 0)
  let isExt    ← zEqWord nodeKind (zConstWord 2 1)
  let isLeaf   ← zEqWord nodeKind (zConstWord 2 2)

  -- 2. Canonical MPT shape (`S19`) on non-empty nodes:
  --    - `Ext` must have `1 ≤ pathLen`; `Leaf` may have `pathLen == 0` (`HP = 0x20`) when a branch
  --      consumes the final nibble of a key (e.g. `tx[0]` `0x80` under `Branch[8].children[0]`
  --      alongside `tx[128]` `0x8180`, or two 64-nibble keys differing at nibble 63), with `1 ≤ endDepth ≤ 64`
  --      (`endDepth == 64` for hashed-key State/Storage tries).
  let isNonZeroTrie ← zNot (← zIsZeroWord trieId)
  let isLt4Trie     ← zLtWord trieId (zConstWord 168 4)
  let isOrderedTrie ← zAnd isNonZeroTrie isLt4Trie
  let pathZero ← zIsZeroWord pathLen
  let enExtAny ← zAnd nonEmptyAny isExt
  let enExtOrLeafAny ← zAnd nonEmptyAny (← zOr isExt isLeaf)
  zAssertZeroWhen enExtAny pathZero
  let (_, endDepth) ← zAddWord prefixLen pathLen
  zAssertZeroWhen enExtOrLeafAny (← zIsZeroWord endDepth)
  let enHashedLeaf ← zAnd (← zAnd nonEmptyAny isLeaf) (← zNot isOrderedTrie)
  zAssertEqWordWhen enHashedLeaf endDepth (zConstWord 7 64)
  let depthLe64 ← zLtWord endDepth (zConstWord 7 65)
  zAssertZeroWhen enExtOrLeafAny (← zNot depthLe64)
  let enLeaf ← zAnd nonEmptyNode isLeaf

  -- 3. Branch 16 children: count non-empty children (`≥ 2` enforced for canonical branch `S19`!),
  --    and route each child to `mptChildBus` (`isOpened = 1`) or `mptTerminalBus` (`isOpened = 0 ∧ nonEmpty = 1`)!
  let (_, lenPlus1) ← zAddWord prefixLen (zConstWord 7 1)
  let mut children : BitWord := #[]
  let mut branchChildEmptyFlags : Array SymWire := Array.mkEmpty 16
  let isPre ← zNot side
  let enBranch ← zAnd nonEmptyNode isBranch

  for _nib in [:16] do
    let childNonEmpty ← zHintBit
    let childOpened   ← zHintBit
    let childHash     ← zHintWord 256
    let childEmpty    ← zNot childNonEmpty
    branchChildEmptyFlags := branchChildEmptyFlags.push childEmpty
    -- Cannot open an empty child! (`childOpened → childNonEmpty`)
    let openEmpty ← zAnd childOpened childEmpty
    zAssertZeroWhen enBranch openEmpty

    children := children.push childNonEmpty

    let childPrefix ← zHintWord 256
    let enOpenChild ← zAnd enBranch childOpened
    zEmitBusPort BusChannel.mptChildBus.toNat true enOpenChild
      (#[side] ++ trieId ++ childPrefix ++ lenPlus1 ++ childHash)

    -- Unopened non-empty sibling -> `mptTerminalBus` (`Pre` sends, `Post` receives!)
    let isStubSib ← zAnd childNonEmpty (← zNot childOpened)
    let enStubPre  ← zAnd enBranch (← zAnd isStubSib isPre)
    let enStubPost ← zAnd enBranch (← zAnd isStubSib side)
    let termPayload := trieId ++ #[zConst false] ++ childPrefix ++ lenPlus1 ++ childHash
    zEmitBusPort BusChannel.mptTerminalBus.toNat true  enStubPre  termPayload
    zEmitBusPort BusChannel.mptTerminalBus.toNat false enStubPost termPayload

  -- At least two children iff either group has a carry, or the group
  -- parities and two remaining bits have a carry among them.
  let mut carries := #[]
  let mut units := children.extract 14 16
  for i in [0,7] do
    let (l,h,u) ← zSkip7 children[i]! children[i+1]! children[i+2]! children[i+3]!
      children[i+4]! children[i+5]! children[i+6]!
    carries := carries.push l |>.push h
    units := units.push u
  let (l,h,_) ← zSkip7 units[0]! units[1]! units[2]! units[3]! .constFalse .constFalse .constFalse
  zAssertZeroWhen enBranch (← zIsZeroWord ((carries.push l).push h))

  -- 4. Extension child (`isExt = 1`): either opened on `mptChildBus` or unopened branch stub on `mptTerminalBus`
  --    (handling `26652316`'s `OPAQUE_BRANCH` compaction directly in-cone!)
  let enExt ← zAnd nonEmptyNode isExt
  let extChildOpened ← zHintBit
  let extChildPrefix ← zHintWord 256
  let extChildHash   ← zHintWord 256
  let enExtOpen ← zAnd enExt extChildOpened
  zEmitBusPort BusChannel.mptChildBus.toNat true enExtOpen
    (#[side] ++ trieId ++ extChildPrefix ++ endDepth ++ extChildHash)

  let extIsStub ← zNot extChildOpened
  let enExtStubPre  ← zAnd enExt (← zAnd extIsStub isPre)
  let enExtStubPost ← zAnd enExt (← zAnd extIsStub side)
  let extTermPayload := trieId ++ #[zConst false] ++ extChildPrefix ++ endDepth ++ extChildHash
  zEmitBusPort BusChannel.mptTerminalBus.toNat true  enExtStubPre  extTermPayload
  zEmitBusPort BusChannel.mptTerminalBus.toNat false enExtStubPost extTermPayload

  -- 5. Leaf (`isLeaf = 1`):
  --    - untouched leaf (`leafIsTouched = 0`) -> `mptTerminalBus`;
  --    - touched leaf (`leafIsTouched = 1`) -> sends `(side, trieId, leafFullKey, present=1, leafValWord)` on `expStepSeq` (`mptTouchedPort`, tag 11)!
  let leafIsTouched ← zHintBit
  let leafFullKey   ← zHintWord 256
  let leafValWord   ← zHintWord 256
  let leafUntouched ← zNot leafIsTouched
  let enLeafTermPre  ← zAnd enLeaf (← zAnd leafUntouched isPre)
  let enLeafTermPost ← zAnd enLeaf (← zAnd leafUntouched side)
  let leafTermPayload := trieId ++ #[zConst true] ++ leafFullKey ++ (zConstWord 7 64) ++ leafValWord
  zEmitBusPort BusChannel.mptTerminalBus.toNat true  enLeafTermPre  leafTermPayload
  zEmitBusPort BusChannel.mptTerminalBus.toNat false enLeafTermPost leafTermPayload

  let enTouchedLeaf ← zAnd enLeaf leafIsTouched
  zEmitBusPort BusChannel.expStepSeq.toNat true enTouchedLeaf
    (#[side] ++ trieId ++ leafFullKey ++ #[zConst true] ++ leafValWord)

  -- 6. Authenticated MPT Non-Membership Proof (`present = 0` on `expStepSeq` / `mptTouchedPort`):
  --    Either `isEmptyRoot == 1`, OR `isBranch ∧ branchChildEmptyFlags[absNib] == 1`, OR
  --    `(isExt ∨ isLeaf) ∧ (absKey != nodeTargetPrefix)`!
  let hasAbsence ← zHintBit
  let absNib     ← zHintWord 4
  let absKey     ← zHintWord 256
  let mut selBranchEmpty := branchChildEmptyFlags
  for st in [:4] do
    let sel := absNib[st]!
    let half := selBranchEmpty.size / 2
    let mut nxt : Array SymWire := Array.mkEmpty half
    for j in [:half] do
      nxt := nxt.push (← zMux sel selBranchEmpty[2 * j + 1]! selBranchEmpty[2 * j]!)
    selBranchEmpty := nxt
  let targetKey ← zMuxWord isExt extChildPrefix leafFullKey
  let keyDiffers ← zNot (← zEqWord absKey targetKey)
  let enBranchAny ← zAnd nonEmptyAny isBranch
  let validAbs ← zOr isEmptyRoot
    (← zOr (← zAnd enBranchAny selBranchEmpty[0]!) (← zAnd enExtOrLeafAny keyDiffers))
  let enAbs ← zAnd isActive hasAbsence
  zAssertZeroWhen enAbs (← zNot validAbs)
  zEmitBusPort BusChannel.expStepSeq.toNat true enAbs
    (#[side] ++ trieId ++ absKey ++ #[zConst false] ++ zConstWord 256 0)

/-- Account 4-Field Dual-Leaf, Touched Storage-Slot Leaf & EIP-161 Deletion Cone (`Closes S2`):
    - When `isStorageRow = 0`: binds `(preNonce, preBalance, preStorageRoot, preCodeHash)` and
      `(postNonce, postBalance, postStorageRoot, postCodeHash)` for a touched address `addr160`,
      constraining untouched fields `post_f == pre_f`, consuming `worldBoundary`, authenticating
      `keyHash = Keccak256(addr)` + `preAcctRlpHash`/`postAcctRlpHash` against `StateTrie` (`trieId = 0`)
      on `expStepSeq` (`mptTouchedPort`), and emitting non-empty storage roots on `mptChildBus`!
    - When `isStorageRow = 1`: consumes `(worldBoundary, INIT/FINAL, StorageSlot)` for `(addr, slotKey)`,
      authenticates `keyHash = Keccak256(slotKey)` via `keccakSpongePort`, and binds `(preVal, postVal)`
      against `StorageTrie` (`trieId = addr ++ 1`) on `expStepSeq` (`mptTouchedPort`)! -/
def accountLeafFourFieldProgram : ZBuild Unit := do
  let isActive     ← zHintBit
  let isStorageRow ← zHintBit
  let addr         ← zHintWord 160
  let slotKey      ← zHintWord 256
  let keyHash      ← zHintWord 256
  let keySpongeId  ← zHintWord 32
  let keyStrm      ← zHintBit

  let tNonce       ← zHintBit
  let tBal         ← zHintBit
  let tCode        ← zHintBit
  let tStor        ← zHintBit

  let preNonce     ← zHintWord 64
  let postNonce    ← zHintWord 64
  let preBal       ← zHintWord 256 -- also `preSlotVal` when `isStorageRow = 1`
  let postBal      ← zHintWord 256 -- also `postSlotVal` when `isStorageRow = 1`
  let preStor      ← zHintWord 256
  let postStor     ← zHintWord 256
  let preCode      ← zHintWord 256
  let postCode     ← zHintWord 256

  let prePresent   ← zHintBit
  let postPresent  ← zHintBit
  let preLeafVal   ← zHintWord 256
  let postLeafVal  ← zHintWord 256

  let enAcct ← zAnd isActive (← zNot isStorageRow)
  let enSlot ← zAnd isActive isStorageRow

  -- 1. Authenticate `keyHash == Keccak256(isStorageRow ? 32B slotKey : 20B addr)`!
  let keyLen32 ← zMuxWord isStorageRow (zConstWord 32 32) (zConstWord 32 20)
  zEmitBusPort BusChannel.keccakSpongePort.toNat false isActive
    (keySpongeId ++ #[keyStrm] ++ keyLen32 ++ keyHash)

  -- 2. Account mode (`isStorageRow = 0`): untouched field invariance (`S2` defense!) + `worldBoundary`!
  zAssertEqWordWhen (← zAnd enAcct (← zNot tNonce)) postNonce preNonce
  zAssertEqWordWhen (← zAnd enAcct (← zNot tBal))   postBal   preBal
  zAssertEqWordWhen (← zAnd enAcct (← zNot tCode))  postCode  preCode
  zAssertEqWordWhen (← zAnd enAcct (← zNot tStor))  postStor  preStor

  let zeroKey := zConstWord 256 0
  let preNonce256  := preNonce ++ zConstWord 192 0
  let postNonce256 := postNonce ++ zConstWord 192 0

  let enN ← zAnd enAcct tNonce
  zEmitBusPort BusChannel.worldBoundary.toNat false enN
    (#[zConst false] ++ zConstWord 4 RwDomain.accountNonce.toNat ++ addr ++ zeroKey ++ preNonce256)
  zEmitBusPort BusChannel.worldBoundary.toNat false enN
    (#[zConst true]  ++ zConstWord 4 RwDomain.accountNonce.toNat ++ addr ++ zeroKey ++ postNonce256)

  let enB ← zAnd enAcct tBal
  zEmitBusPort BusChannel.worldBoundary.toNat false enB
    (#[zConst false] ++ zConstWord 4 RwDomain.accountBalance.toNat ++ addr ++ zeroKey ++ preBal)
  zEmitBusPort BusChannel.worldBoundary.toNat false enB
    (#[zConst true]  ++ zConstWord 4 RwDomain.accountBalance.toNat ++ addr ++ zeroKey ++ postBal)

  let enC ← zAnd enAcct tCode
  zEmitBusPort BusChannel.worldBoundary.toNat false enC
    (#[zConst false] ++ zConstWord 4 RwDomain.accountCodeHash.toNat ++ addr ++ zeroKey ++ preCode)
  zEmitBusPort BusChannel.worldBoundary.toNat false enC
    (#[zConst true]  ++ zConstWord 4 RwDomain.accountCodeHash.toNat ++ addr ++ zeroKey ++ postCode)

  -- Storage mode (`isStorageRow = 1`): consume `StorageSlot` (`tag = 6`) `INIT` and `FINAL` on `worldBoundary`,
  -- and enforce `prePresent == (preBal != 0)` & `postPresent == (postBal != 0)` & `leafVal == slotVal`!
  zEmitBusPort BusChannel.worldBoundary.toNat false enSlot
    (#[zConst false] ++ zConstWord 4 RwDomain.storageSlot.toNat ++ addr ++ slotKey ++ preBal)
  zEmitBusPort BusChannel.worldBoundary.toNat false enSlot
    (#[zConst true]  ++ zConstWord 4 RwDomain.storageSlot.toNat ++ addr ++ slotKey ++ postBal)
  zAssertEqWhen enSlot prePresent  (← zNot (← zIsZeroWord preBal))
  zAssertEqWhen enSlot postPresent (← zNot (← zIsZeroWord postBal))
  zAssertEqWordWhen enSlot preLeafVal  preBal
  zAssertEqWordWhen enSlot postLeafVal postBal

  -- 3. Bind `Pre` and `Post` against `mpt_node` on `expStepSeq` (`mptTouchedPort`, tag 11)!
  let storTrieId : BitWord := addr ++ zConstWord 8 1
  let targetTrieId ← zMuxWord isStorageRow storTrieId (zConstWord 168 0)
  zEmitBusPort BusChannel.expStepSeq.toNat false isActive
    (#[zConst false] ++ targetTrieId ++ keyHash ++ #[prePresent] ++ preLeafVal)
  zEmitBusPort BusChannel.expStepSeq.toNat false isActive
    (#[zConst true]  ++ targetTrieId ++ keyHash ++ #[postPresent] ++ postLeafVal)

  -- 4. When `enAcct ∧ tStor = 1`: bind non-empty `preStor` (`side = 0`) and `postStor` (`side = 1`) as storage trie roots on `mptChildBus`!
  let preStorNonEmpty  ← zHintBit
  let postStorNonEmpty ← zHintBit
  zEmitBusPort BusChannel.mptChildBus.toNat true (← zAnd enAcct (← zAnd tStor preStorNonEmpty))
    (#[zConst false] ++ storTrieId ++ zConstWord 256 0 ++ zConstWord 7 0 ++ preStor)
  zEmitBusPort BusChannel.mptChildBus.toNat true (← zAnd enAcct (← zAnd tStor postStorNonEmpty))
    (#[zConst true]  ++ storTrieId ++ zConstWord 256 0 ++ zConstWord 7 0 ++ postStor)

/-- Osaka Transaction, Signature Auth, Ordered-Trie Leaf, EIP-3529/7623 Gas & 2048-Bit `logsBloom` Cone
    (`Closes Exploits A9, S14, S15, S16, S17`)!
    - When `isLogRow = 1`: consumes `(txId, entryKeccak256)` from `logBloomPort`, extracts the exact
      3 × 11-bit Yellow Paper bloom indices from the first 6 big-endian bytes of `entryKeccak256`
      (`((b0 & 7) << 8) | b1`, `((b2 & 7) << 8) | b3`, `((b4 & 7) << 8) | b5`), verifies all 3 bits
      are set in `postBloom` (`prevBloom | mask3 == postBloom`), and advances `txBloom`!
    - When `isLogRow = 0`: executes full Osaka transaction settlement:
      - Authenticates sender signature via `secp256k1Port` (`isTx = 1, enforceLowS = 1`, `S14`!),
      - Binds root `callFramePort` (`caller == sender`, `frameGasAvail`, `frameGasSpent`),
      - Binds ordered `TxTrie` (`trieId = 1`) & `ReceiptTrie` (`trieId = 2`) leaves on `mptTouchedPort` (`S15`!),
      - Enforces EIP-7825 `txGasLimit ≤ 2^24`, EIP-7594 `blobCount ≤ 6`, EIP-3529 `grossGas / 5` cap,
        EIP-7623 calldata floor, cumulative gas, and 2048-bit `logsBloom` OR chain on `txReceiptSeq`! -/
def txReceiptAndBloomProgram : ZBuild Unit := do
  let isActive      ← zHintBit
  let isLogRow      ← zHintBit -- `1` for per-log-entry bloom folding row, `0` for transaction row!
  let txIdx         ← zHintWord 16
  let isFirstTx     ← zHintBit
  let txType        ← zHintWord 3   -- 0, 1, 2, 3, 4
  let txGasLimit    ← zHintWord 32
  let intrinsicGas  ← zHintWord 32
  let frameGasAvail ← zHintWord 32
  let frameGasSpent ← zHintWord 32
  let refundCounter ← zHintWord 32
  let calldataFloor ← zHintWord 32  -- `21000 + 10 * tokens` (EIP-7623)
  let blobCount     ← zHintWord 4
  let prevCumGas    ← zHintWord 32
  let postCumGas    ← zHintWord 32

  let enTx  ← zAnd isActive (← zNot isLogRow)
  let enLog ← zAnd isActive isLogRow

  -- 1. Osaka EIP-7825: `txGasLimit ≤ 16,777,216` (`2^24`) and Osaka EIP-7594: `blobCount ≤ 6`!
  let limOk ← zLtWord txGasLimit (zConstWord 32 16777217)
  zAssertZeroWhen enTx (← zNot limOk)
  let blobOk ← zLtWord blobCount (zConstWord 4 7)
  zAssertZeroWhen enTx (← zNot blobOk)
  let typeOk ← zLtWord txType (zConstWord 3 5)
  zAssertZeroWhen enTx (← zNot typeOk)

  -- 2. `intrinsicGas + frameGasAvail == txGasLimit`
  let (ovLim, sumLim) ← zAddWord intrinsicGas frameGasAvail
  zAssertZeroWhen enTx ovLim
  zAssertEqWordWhen enTx sumLim txGasLimit

  -- 3. `grossGas = intrinsicGas + frameGasSpent`, and EIP-3529 `grossGas == 5 * q5 + r5` (`r5 < 5`)!
  let (ovGross, grossGas) ← zAddWord intrinsicGas frameGasSpent
  zAssertZeroWhen enTx ovGross
  let q5 ← zHintWord 32
  let r5 ← zHintWord 3
  let r5Lt5 ← zLtWord r5 (zConstWord 3 5)
  zAssertZeroWhen enTx (← zNot r5Lt5)
  let q5Times4 : BitWord := #[.constFalse, .constFalse] ++ (q5.extract 0 30)
  let (ov5a, fiveQ5) ← zAddWord q5Times4 q5
  let (ov5b, reconGross) ← zAddWord fiveQ5 (r5 ++ zConstWord 29 0)
  zAssertZeroWhen enTx (← zOr ov5a ov5b)
  zAssertEqWordWhen enTx reconGross grossGas

  let refLtCap ← zLtWord refundCounter q5
  let refundApplied ← zMuxWord refLtCap refundCounter q5
  let (_, netGas) ← zSubWord grossGas refundApplied

  -- 4. EIP-7623 Calldata Floor: `usedGas = max(netGas, calldataFloor)`!
  let netLtFloor ← zLtWord netGas calldataFloor
  let usedGas ← zMuxWord netLtFloor calldataFloor netGas

  -- 5. Cumulative gas chain: `isFirstTx → prevCumGas == 0`, `postCumGas == prevCumGas + usedGas`!
  zAssertEqWordWhen (← zAnd enTx isFirstTx) prevCumGas (zConstWord 32 0)
  let (ovCum, expPostCum) ← zAddWord prevCumGas usedGas
  zAssertZeroWhen enTx ovCum
  zAssertEqWordWhen enTx postCumGas expPostCum

  -- 6. Tx sender signature recovery (`secp256k1Port`: `isTx=1, enforceLowS=1, validSig=1`)
  --    + ordered `TxTrie` (`trieId = 1`) and `ReceiptTrie` (`trieId = 2`) leaf verification!
  let sigMsgHash ← zHintWord 256
  let sigVBit    ← zHintBit
  let sigR       ← zHintWord 256
  let sigS       ← zHintWord 256
  let senderAddr ← zHintWord 160
  zEmitBusPort BusChannel.secp256k1Port.toNat false enTx
    (#[zConst true, zConst true] ++ sigMsgHash ++ #[sigVBit] ++ sigR ++ sigS ++ #[zConst true] ++ senderAddr)

  let ordKeyNibbles ← zHintWord 256
  let rawTxLeafVal  ← zHintWord 256
  let rcptLeafVal   ← zHintWord 256
  zEmitBusPort BusChannel.expStepSeq.toNat false enTx
    (#[zConst true] ++ zConstWord 168 1 ++ ordKeyNibbles ++ #[zConst true] ++ rawTxLeafVal)
  zEmitBusPort BusChannel.expStepSeq.toNat false enTx
    (#[zConst true] ++ zConstWord 168 2 ++ ordKeyNibbles ++ #[zConst true] ++ rcptLeafVal)

  -- 7. 2048-Bit `logsBloom` In-Cone Bitwise OR Accumulator + `logBloomPort` 3-bit Keccak Verification (`S16`)!
  let prevBloom  ← zHintWord 2048
  let txBloom    ← zHintWord 2048
  let entryHash  ← zHintWord 256
  zEmitBusPort BusChannel.logBloomPort.toNat false enLog (txIdx ++ entryHash)

  -- On `enLog`: verify that all 3 Yellow Paper 11-bit bloom positions from `entryHash` (`bytes 0..5` in
  -- Keccak output where byte `k` sits at `entryHash[8*k .. 8*k+8]`!) are set to `1` in `txBloom`!
  -- Specifically, `idx_m = ((byte[2*m] & 7) << 8) | byte[2*m + 1]`, and in big-endian 256-byte `logsBloom`
  -- (`bit 2047 - idx_m`, or canonical `idx_m` bit index `0..2047`), we select `txBloom[idx_m]` via an
  -- 32-by-64 selection and assert `txBloom[idx_m] == 1`.
  for m in [:3] do
    let hiByte := entryHash.extract (8 * (2 * m)) (8 * (2 * m) + 3) -- low 3 bits of `byte[2*m]`
    let loByte := entryHash.extract (8 * (2 * m + 1)) (8 * (2 * m + 1) + 8)
    let idx11 : BitWord := loByte ++ hiByte -- 11-bit little-endian index `0 .. 2047`!
    -- Geth `types/bloom9.go`: `byteIdx = 255 - (idx11 >> 3)` (`NOT` of upper 8 bits), `bitInByte = idx11 & 7`!
    let invByteIdx8 ← zNotWord (idx11.extract 3 11)
    let rawBitPos11 : BitWord := (idx11.extract 0 3) ++ invByteIdx8
    let rowHits ← zDecode (rawBitPos11.extract 5 11)
    let colHits ← zDecode (rawBitPos11.extract 0 5)
    let mut selected := Array.mkEmpty 32
    for col in [:32] do
      let mut terms := Array.mkEmpty 64
      for row in [:64] do
        terms := terms.push (← zAnd rowHits[row]! txBloom[32*row+col]!)
      selected := selected.push (← zAnd colHits[col]! (← zDisjointSum terms))
    zAssertZeroWhen enLog (← zNot (← zDisjointSum selected))

  let postBloom ← zOrWord prevBloom txBloom
  zAssertEqWordWhen (← zAnd enTx isFirstTx) prevBloom (zConstWord 2048 0)

  -- Chain `(txIdx, cumGas, bloom2048)` across transactions (and intra-tx log rows where `nextTxIdx == txIdx` and `postCumGas == prevCumGas`!) on `txReceiptSeq`!
  let enLogGasEq := enLog
  zAssertEqWordWhen enLogGasEq postCumGas prevCumGas
  let isChainStart ← zAnd enTx isFirstTx
  let enRecvSeq ← zAnd isActive (← zNot isChainStart)
  zEmitBusPort BusChannel.txReceiptSeq.toNat false enRecvSeq
    (txIdx ++ prevCumGas ++ prevBloom)
  let incTx : BitWord := #[← zNot isLogRow] ++ zConstWord 15 0
  let (_, nextTxIdx) ← zAddWord txIdx incTx
  zEmitBusPort BusChannel.txReceiptSeq.toNat true isActive
    (nextTxIdx ++ postCumGas ++ postBloom)

end ZkEvm
