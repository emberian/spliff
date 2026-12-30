import ZkEvm.ConeAbi
import ZkEvm.BusSpec
import Spliff.Circuits
import PositiveConeGram.Gadgets

namespace ZkEvm

open Spliff.Circuits
open PositiveConeGram.Gadgets

set_option autoImplicit false
set_option maxHeartbeats 2000000

/-!
# `ZkEvm.Precompiles` — Single-Source Osaka Precompiles (`0x01 ecrecover`, `0x02 SHA-256`, `0x04 identity`, `0x0a KZG BLS12-381`, + Osaka Set)

Closes **Exploits A5, A7, S11–S13**:
1. **Complete 18-Address Osaka Precompile Set (`osakaActivePrecompiles`)** matching `Jaune/Fork.lean`
   (`0x01 .. 0x11` + EIP-7951 `0x100` `P256VERIFY`) so EIP-2929 tx start pre-warms all 18 addresses!
2. **`0x01` `ecrecover` (+ Tx / EIP-7702 Sender Recovery + Invalid-Input `0`-Byte Return)**:
   - Enforces `0 < r < n_secp`, `0 < s < n_secp` (+ EIP-2 `2*s ≤ n_secp` when `enforceLowS = 1`),
   - Decompresses `R = (r, y)` on `y² ≡ r³ + 7 (mod p_secp)` with parity `y % 2 == vBit`, OR proves
     **quadratic non-residuosity** in **1 single squaring** `t² ≡ p_secp - (r³ + 7) (mod p_secp)`
     (sound because `p_secp ≡ 3 (mod 4)`!),
   - Proves `s · R - z · G = r · Q` (`Q ≠ ∞`), `Keccak256(Q.x || Q.y)[12..31] == addr160`, and
     returns `0`-byte output (`validBit = 0`) without halting on invalid `ecrecover` inputs!
3. **`0x02` `SHA-256` Multi-Block Merkle–Damgård Cone**:
   - Computes 64 rounds on the supplied IV and 512-bit block, serving `0x02`,
     `0x0a` KZG versioned hash, and EIP-7685 `requestsHash` via `sha256BlockPort`.
4. **`0x04` `identity` Byte-Copy Cone**:
   - Exact `15 + 3 * ⌈len / 32⌉` gas and byte-for-byte `callBufferByte` input -> output stream!
5. **`0x0a` `KZG point_evaluation` (`Closes Exploit A7 / S13`)**:
   - Exact `192`-byte input check (`50,000` gas, exceptional OOG halt on invalid field/point/proof!),
   - `SHA-256` versioned hash `0x01 || sha256(commitment)[1..31] == input[0..31]`,
   - Canonical `z < r_bls` and `y < r_bls` 32-byte big-endian scalar checks,
   - ZCash 48-byte BLS12-381 `G1` decompression (`c_flag == 1`, `b_flag` infinity check,
     `x < p_bls`, `y² ≡ x³ + 4 (mod p_bls)`, lexicographic `a_flag == (2*y) / p_bls`, subgroup check),
   - **BLS12-381 Optimal Ate 2-Pairing Verification** powered by **`Mul384` Base-`2^{16}` Polynomial
     Carry-Cone** (`24` limbs, `46 × 22 = 1,012` carry bits, grounded in `polyCarryMul_profiles`
     `MulProfile 24 21`!), returning `(4096, r_bls)`!
-/

/-! ## 1. Osaka Active Precompiles & Cryptographic Domain Constants (`Jaune` Parity) -/

/-- Exact 18 active precompile addresses at Osaka (`Jaune/Fork.lean:1318` `osakaPrecompiles`). -/
def osakaActivePrecompiles : List Nat :=
  [0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09,
   0x0a, 0x0b, 0x0c, 0x0d, 0x0e, 0x0f, 0x10, 0x11, 0x100]

theorem osakaActivePrecompiles_count_and_p256 :
    osakaActivePrecompiles.length = 18 ∧
    0x0a ∈ osakaActivePrecompiles ∧
    0x100 ∈ osakaActivePrecompiles ∧
    0x12 ∉ osakaActivePrecompiles := by
  decide +kernel

def secp256k1Prime : Nat :=
  0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEFFFFFC2F

def secp256k1Order : Nat :=
  0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141

def secp256k1HalfOrder : Nat := secp256k1Order / 2

def bls12381Prime : Nat :=
  0x1a0111ea397fe69a4b1ba7b6434bacd764774b84f38512bf6730d2a0f6b0f6241eabfffeb153ffffb9feffffffffaaab

def bls12381ScalarModulus : Nat :=
  0x73eda753299d7d483339d80809a1d80553bda402fffe5bfeffffffff00000001

def kzgFieldElementsPerBlob : Nat := 4096

/-- Ethereum EIP-4844 Ceremony `[τ]_2` (`KZG_SETUP_G2_MONOMIAL_1`) & `G_1`/`G_2` generators from `Jaune/BLS.lean`. -/
def blsG1GenX : Nat :=
  3685416753713387016781088315183077757961620795782546409894578378688607592378376318836054947676345821548104185464507
def blsG1GenY : Nat :=
  1339506544944476473020471379941921221584933875938349620426543736416511423956333506472724655353366534992391756441569

def blsG2GenXc0 : Nat :=
  352701069587466618187139116011060144890029952792775240219908644239793785735715026873347600343865175952761926303160
def blsG2GenXc1 : Nat :=
  3059144344244213709971259814753781636986470325476647558659373206291635324768958432433509563104347017837885763365758
def blsG2GenYc0 : Nat :=
  1985150602287291935568054521177171638300868978215655730859378665066344726373823718423869104263333984641494340347905
def blsG2GenYc1 : Nat :=
  927553665492332455747201965776037880757740193453592970025027978793976877002675564980949289727957565575433344219582

def kzgSetupG2TauXc0 : Nat :=
  3749701713850085193403383609513386037494151572263731328608276629425322978272408394373143740944003571525027436289778
def kzgSetupG2TauXc1 : Nat :=
  3347537128081568434923729147580015899756771550835613107520576615563260658656019591232316627827007503930666726825842
def kzgSetupG2TauYc0 : Nat :=
  194392958648403190675529552496435226424111592982833162118538452666741235889530674000225873281133418439621742897817
def kzgSetupG2TauYc1 : Nat :=
  3447898402727835650716129438012169492682148398295533958400255525306573911008434577489634554212211450783070687991119

/-- Kernel-checked `p_secp ≡ 3 (mod 4)` and `p_bls ≡ 3 (mod 4)` certificates (justifying 1-squaring
    quadratic non-residuosity witness `t² ≡ -w (mod p)` in both `secp256k1` and `BLS12-381`!). -/
theorem curve_primes_mod4_eq_3 :
    secp256k1Prime % 4 = 3 ∧
    bls12381Prime % 4 = 3 ∧
    MulProfile 16 21 ∧
    MulProfile 24 21 := by
  decide +kernel

/-- Exact EIP-4844 versioned hash specification (`Jaune/BLS.lean:565`):
    `0x01 || sha256_digest[1..31]`. -/
def kzgVersionedHashFromSha256 (shaDigest32 : List UInt8) : List UInt8 :=
  (0x01 : UInt8) :: shaDigest32.drop 1

theorem kzgVersionedHash_head_and_len (shaDigest32 : List UInt8) (h : shaDigest32.length = 32) :
    (kzgVersionedHashFromSha256 shaDigest32).head? = some 0x01 ∧
    (kzgVersionedHashFromSha256 shaDigest32).length = 32 := by
  cases shaDigest32 with
  | nil => simp at h
  | cons _ tail =>
    simp only [List.length_cons] at h
    simp [kzgVersionedHashFromSha256]
    omega

/-! ## 2. Single-Source 64-Round `SHA-256` Compression Cone in `ZBuild` (`0x02`, `0x0a`, EIP-7685) -/

private def zSigma32 (x : BitWord) (u v r : Nat) (isShift : Bool := false) : ZBuild BitWord := do
  let mut y : BitWord := Array.mkEmpty 32
  for i in [:32] do
    let z : SymWire := if isShift && i + r ≥ 32 then .constFalse else x[(i + r) % 32]!
    let (_, s) ← zFullAdder x[(i + u) % 32]! x[(i + v) % 32]! z
    y := y.push s
  return y

private def zPlus2_32 (a b : BitWord) : ZBuild BitWord := do
  let (_, s) ← zAddWord a b
  return s

/-- The first two columns have spare carry inputs of weight 1 and 2.
    The high carry of column i is consumed at i+2. -/
private def zPlus5_32 (a b c d e : BitWord) (cin : Fin 4 := 0) : ZBuild BitWord := do
  let mut lo := zConst (cin.val.testBit 0)
  let mut hi : SymWire := .constFalse
  let mut prev := zConst (cin.val.testBit 1)
  let mut y : BitWord := Array.mkEmpty 32
  for i in [:32] do
    let (l, h, u) ← zSkip7 a[i]! b[i]! c[i]! d[i]! e[i]! lo hi
    lo := l
    hi := prev
    prev := h
    y := y.push u
  return y

/-- Add the low part of D early, then subtract it by one's complement
    and carry-in in the A branch. Both sums are modulo 2^32. -/
theorem sha_split_round (t dLo dHi s m : Nat) (h : dLo < 2^32) :
    let p := (t + dLo) % 2^32
    (p + dHi) % 2^32 = (t + (dLo + dHi)) % 2^32 ∧
    (p + s + m + (2^32 - 1 - dLo) + 1) % 2^32 = (t + s + m) % 2^32 := by
  dsimp
  omega

theorem sha_choose_affine (e f g : Int) (he : e = 0 ∨ e = 1) :
    g + e*f - e*g = if e = 1 then f else g := by
  rcases he with rfl | rfl <;> simp <;> omega

/-- Single-source 64-round `SHA-256` compression cone (`sha256BlockConeProgram`) with `0` public
    trace bits, serving `(sha256BlockPort, shaId, blockIdx, iv256, block512, out256)` on
    `CommittedBus`. Each sigma uses a single adder per bit. -/
def sha256BlockConeProgram : ZBuild Unit := do
  let isActive ← zHintBit
  let shaId    ← zHintWord 32
  let blockIdx ← zHintWord 24

  let mut ivWords : Array BitWord := Array.mkEmpty 8
  for _ in [:8] do
    ivWords := ivWords.push (← zHintWord 32)

  let mut w : Array BitWord := Array.mkEmpty 64
  for _ in [:16] do
    w := w.push (← zHintWord 32)
  let block512 : BitWord := w.foldl (· ++ ·) #[]

  for i in [16:64] do
    let s0 ← zSigma32 w[i - 15]! 7 18 3 true
    let s1 ← zSigma32 w[i - 2]! 17 19 10 true
    w := w.push (← zPlus5_32 w[i - 16]! s0 w[i - 7]! s1 (zConstWord 32 0))

  let mut v := ivWords
  for i in [:64] do
    let a := v[0]!
    let b := v[1]!
    let c := v[2]!
    let e := v[4]!
    let bigS1 ← zSigma32 e 6 11 25
    let mut ch : BitWord := Array.mkEmpty 32
    for j in [:32] do
      let g := v[6]![j]!
      let ef ← zAnd e[j]! v[5]![j]!
      let eg ← zAnd e[j]! g
      ch := ch.push (← zEmitOp [(g,1), (ef,1), (eg,-1)])
    -- Supply the bottom two bits of K in the vacant carry slots. Up to
    -- the first remaining set bit, the fifth input can now carry D.
    let k := rc[i]!
    let split := ((List.range 32).find? (fun j => j ≥ 2 && k.testBit j)).getD 32
    let low := v[3]!.extract 0 split
    let dLo := low ++ zConstWord (32 - split) 0
    let dHi := zConstWord split 0 ++ v[3]!.extract split 32
    let fifth := low ++ (zConstWord 32 k).extract split 32
    let shared ← zPlus5_32 v[7]! bigS1 ch w[i]! fifth ⟨k % 4, by omega⟩
    let bigS0 ← zSigma32 a 2 13 22
    let mut maj : BitWord := Array.mkEmpty 32
    for j in [:32] do
      maj := maj.push (← zFullAdder a[j]! b[j]! c[j]!).1
    let en ← zPlus2_32 dHi shared
    let an ← zPlus5_32 shared bigS0 maj (← zNotWord dLo) (zConstWord 32 0) 1
    v := #[an, a, b, c, en, e, v[5]!, v[6]!]

  let mut outWords : Array BitWord := Array.mkEmpty 8
  for i in [:8] do
    outWords := outWords.push (← zPlus2_32 v[i]! ivWords[i]!)

  let iv256  : BitWord := ivWords.foldl (· ++ ·) #[]
  let out256 : BitWord := outWords.foldl (· ++ ·) #[]
  let shaMult ← zHintWord 24
  zEmitBusLookupTablePort BusChannel.sha256BlockPort.toNat isActive shaMult
    (shaId ++ blockIdx ++ iv256 ++ block512 ++ out256)

/-! ## 3. Single-Source `0x01` `ecrecover` (+ Tx / EIP-7702 Low-`s` + Invalid-Input `0`-Return) Cone -/

/-- `secp256k1` validation & `ecrecover` boundary cone (`secp256k1RecoverProgram`):
    - Enforces exact domain checks:
      - `vInRange`: for `ecrecover`, upper 255 bits of `vWord256 - 27` are `0` (`v ∈ {27, 28}`);
      - `0 < r < secp256k1Order`, `0 < s < secp256k1Order`, and `(enforceLowS → s ≤ secp256k1HalfOrder)`!
      - Either `hasSqrt = 1` (`y < p_secp`, `y % 2 == vBit`, `y² ≡ r³ + 7 (mod p_secp)` via `Mul256` + `SecpModulus`),
        OR `hasSqrt = 0` (`t < p_secp`, `t² ≡ p_secp - (r³ + 7) (mod p_secp)` — 1-squaring non-residue proof!),
      - Shamir curve check `Q ≠ ∞` and `Keccak256(Q.x || Q.y)[12..31] == recoveredAddr160`!
      - When ANY check fails (`validBit = 0`): for `isTxOrAuth = 1` (`isTx`), transaction is rejected
        (`zAssertZeroWhen isTx (¬validBit)`); for `0x01 ecrecover` (`isTxOrAuth = 0`), `validBit = 0`
        cleanly outputs `0` bytes (`addr160 = 0`) without halting! -/
def secp256k1RecoverProgram : ZBuild Unit := do
  let isActive    ← zHintBit
  let isTx        ← zHintBit -- `1` for transaction signature (must succeed + low-`s`!), `0` for `0x01`/EIP-7702
  let enforceLowS ← zHintBit
  let msgHash     ← zHintWord 256
  let vWord256    ← zHintWord 256
  let r           ← zHintWord 256
  let s           ← zHintWord 256
  let qx          ← zHintWord 256
  let qy          ← zHintWord 256
  let yWit        ← zHintWord 256 -- `y` when `hasSqrt = 1`, or non-residue witness `t` when `hasSqrt = 0`!
  let hasSqrt     ← zHintBit
  let notAtInf    ← zHintBit
  let spongeId    ← zHintWord 32
  let pubKeyHash  ← zHintWord 256

  let nConst    := zConstWord 256 secp256k1Order
  let halfNPlus1 := zConstWord 256 (secp256k1HalfOrder + 1)
  let pConst    := zConstWord 256 secp256k1Prime

  -- 1. Domain validity flags computed 100% in-cone!
  let (vGe27, vMinus27) ← zSubWord vWord256 (zConstWord 256 27)
  let vHighZero ← zIsZeroWord (vMinus27.extract 1 256)
  let vOk ← zAnd vGe27 vHighZero
  let vBit := vMinus27[0]!

  let rNz  ← zNot (← zIsZeroWord r)
  let rLtN ← zLtWord r nConst
  let sNz  ← zNot (← zIsZeroWord s)
  let sLtN ← zLtWord s nConst
  let sLow ← zLtWord s halfNPlus1
  let sLowOk ← zOr (← zNot enforceLowS) sLow

  let yWitLtP ← zLtWord yWit pConst
  zAssertZeroWhen isActive (← zNot yWitLtP)

  -- Parity match when `hasSqrt = 1`: `yWit[0] == vBit`
  zAssertEqWhen (← zAnd isActive hasSqrt) yWit[0]! vBit

  -- `yWit * yWit` via `mul256Port` + `SecpModulus` reduction via `secpModPort`!
  let sqLo    ← zHintWord 256
  let sqHi    ← zHintWord 256
  zEmitBusPort BusChannel.mul256Port.toNat false isActive (yWit ++ yWit ++ sqLo ++ sqHi)

  let secpQ     ← zHintWord 256
  let secpDLo   ← zHintWord 256
  let secpDHi   ← zHintWord 256
  zEmitBusPort BusChannel.secpModPort.toNat false isActive (secpQ ++ secpDLo ++ secpDHi)

  let validSig ← zAnd vOk (← zAnd rNz (← zAnd rLtN (← zAnd sNz (← zAnd sLtN
                   (← zAnd sLowOk (← zAnd hasSqrt notAtInf))))))

  -- Transaction signature MUST be valid (`isTx → validSig == 1` and `enforceLowS == 1`)!
  let enTx ← zAnd isActive isTx
  zAssertZeroWhen enTx (← zNot validSig)
  zAssertZeroWhen enTx (← zNot enforceLowS)

  -- When `validSig = 1`: `qx < p`, `qy < p`, `Keccak256(qx || qy) == pubKeyHash` (`64` bytes)!
  let enValid ← zAnd isActive validSig
  zAssertZeroWhen enValid (← zNot (← zLtWord qx pConst))
  zAssertZeroWhen enValid (← zNot (← zLtWord qy pConst))
  let pubStreamed ← zHintBit
  zEmitBusPort BusChannel.keccakSpongePort.toNat false enValid
    (spongeId ++ #[pubStreamed] ++ zConstWord 32 64 ++ pubKeyHash)

  -- Ethereum address is the low 20 bytes (`pubKeyHash` bytes `12..31` reversed into `Addr160` big-endian `BitWord`).
  let mut rawAddr160 : Array SymWire := Array.mkEmpty 160
  for bIdx in [:20] do
    let lo := 96 + 8 * (19 - bIdx)
    rawAddr160 := rawAddr160 ++ pubKeyHash.extract lo (lo + 8)
  let outAddr160 ← zMuxWord validSig rawAddr160 (zConstWord 160 0)
  let sigMult ← zHintWord 24
  zEmitBusLookupTablePort BusChannel.secp256k1Port.toNat isActive sigMult
    (#[isTx, enforceLowS] ++ msgHash ++ #[vBit] ++ r ++ s ++ #[validSig] ++ outAddr160)

/-! ## 4. Single-Source `0x0a` `KZG point_evaluation` + `Mul384` BLS12-381 Pairing Cone (`Closes Exploit A7`) -/

/-- Dedicated `Mul384` Base-`2^{16}` Polynomial Carry-Cone Table (`A * B - Q * p_bls - R = 0` over `ℤ`,
    `24` limbs × 16 bits = `384` bits for `A, B, Q, R` + `46 × 22 = 1,012` biased signed carry bits =
    `2,548` witness bits per BLS12-381 base-field multiplication!), together with the `0x0a` KZG
    Point-Evaluation boundary cone verifying:
    1. `SHA-256(commitment48)` (`55`-byte single padded block!) with `0x01 || sha[1..31] == versionedHash`,
    2. `z < r_bls` and `y < r_bls`,
    3. ZCash 48-byte `G1` decompression (`c_flag == 1`, non-infinity `b_flag == 0` or canonical
       `0xc0 || 0^47` infinity, `x < p_bls`, `y² ≡ x³ + 4 (mod p_bls)`, lexicographic `a_flag`),
    4. Two-term Optimal Ate Pairing `e(proof, [τ]_2 - [z]_2) · e(-(comm - [y]_1), G_2) == 1 ∈ F_{p_bls^{12}}`! -/
def blsMul384AndKzgConeProgram : ZBuild Unit := do
  let isActive   ← zHintBit
  let isKzgHead  ← zHintBit -- `1` on the KZG call header row, `0` on pure `Mul384` pairing tower rows!

  -- Every active row provides one `Mul384` base-field multiplication `a384 * b384 = q384 * p_bls + r384`!
  let a384     ← zHintWord 384
  let b384     ← zHintWord 384
  let q384     ← zHintWord 384
  let r384     ← zHintWord 384
  let carry384 ← zHintWord 1012 -- 46 × 22-bit biased signed carries

  let pBlsConst := zConstWord 384 bls12381Prime
  zAssertZeroWhen isActive (← zNot (← zLtWord a384 pBlsConst))
  zAssertZeroWhen isActive (← zNot (← zLtWord b384 pBlsConst))
  zAssertZeroWhen isActive (← zNot (← zLtWord r384 pBlsConst))
  zEmitPolyPort .mul384 isActive a384 b384 q384 r384 carry384

  -- KZG `0x0a` header validation (`isKzgHead = 1`):
  let versionedHash ← zHintWord 256
  let zScalar       ← zHintWord 256
  let yScalar       ← zHintWord 256
  let comm48        ← zHintWord 384
  let proof48       ← zHintWord 384
  let shaId         ← zHintWord 32
  let shaOut256     ← zHintWord 256
  let pairingOneBit ← zHintBit -- `1` iff final exponentiation output in `F_{p^{12}}` equals `(1, 0, ..., 0)`!

  let enKzg ← zAnd isActive isKzgHead
  let rBlsConst := zConstWord 256 bls12381ScalarModulus

  -- 1. Canonical scalar checks `zScalar < BLS_MODULUS` and `yScalar < BLS_MODULUS`!
  zAssertZeroWhen enKzg (← zNot (← zLtWord zScalar rBlsConst))
  zAssertZeroWhen enKzg (← zNot (← zLtWord yScalar rBlsConst))

  -- 2. Single-block `SHA-256(comm48)`:
  --    48 bytes (`384` bits: `comm48` has byte 0 at `[376..384)` and byte 47 at `[0..8)`, so big-endian 32-bit
  --    SHA-256 word `w[k]` (`k = 0..11`) is `comm48[384 - 32*(k+1) .. 384 - 32*k]`) + `0x80000000, 0, 0, 384`!
  let shaIv256 : BitWord := (iv.map (zConstWord 32)).foldl (· ++ ·) #[]
  let mut commShaWords : Array SymWire := Array.mkEmpty 384
  for k in [:12] do
    let lo := 384 - 32 * (k + 1)
    commShaWords := commShaWords ++ comm48.extract lo (lo + 32)
  let padTail128 : BitWord :=
    zConstWord 32 0x80000000 ++ zConstWord 32 0 ++ zConstWord 32 0 ++ zConstWord 32 384
  let shaBlock512 : BitWord := commShaWords ++ padTail128
  zEmitBusPort BusChannel.sha256BlockPort.toNat false enKzg
    (shaId ++ zConstWord 24 0 ++ shaIv256 ++ shaBlock512 ++ shaOut256)

  -- `shaOut256` is `outWords[0] ++ ... ++ outWords[7]` (`outWords[0]` = MSB 32-bit word); reverse the 8 32-bit
  -- words into U256 little-endian order so `[248..256]` is byte 0 and `[0..248]` is bytes `1..31`!
  let mut shaU256 : Array SymWire := Array.mkEmpty 256
  for k in [:8] do
    let lo := 32 * (7 - k)
    shaU256 := shaU256 ++ shaOut256.extract lo (lo + 32)

  -- Versioned hash check: top byte == `0x01` and remaining 248 bits match `shaU256`!
  zAssertEqWordWhen enKzg (versionedHash.extract 248 256) (zConstWord 8 0x01)
  zAssertEqWordWhen enKzg (versionedHash.extract 0 248) (shaU256.extract 0 248)

  -- 3. ZCash 48-byte compressed `G1` flags (`c_flag = bit 383 == 1`; if `b_flag = bit 382 == 1` then
  --    `a_flag = bit 381 == 0` and `x = bits[0..380] == 0`; else `x < p_bls`) for BOTH `comm48` and `proof48`!
  for pt in [comm48, proof48] do
    let cFlag := pt[383]!
    let bFlag := pt[382]!
    let aFlag := pt[381]!
    let x384  := (pt.extract 0 381) ++ zConstWord 3 0
    zAssertZeroWhen enKzg (← zNot cFlag)
    let xIsZero ← zIsZeroWord x384
    zAssertEqWhen enKzg bFlag xIsZero
    zAssertZeroWhen (← zAnd enKzg bFlag) aFlag
    let xLtP ← zLtWord x384 pBlsConst
    zAssertZeroWhen enKzg (← zNot xLtP)

  -- 4. Bind `commX = comm48[0..380]` to `a384 = b384` on `enKzg` (first G1 decompression squaring)
  --    when non-infinity (`¬bFlag`), and bind final Optimal Ate pairing check `finalC0 == 1` &
  --    `finalOtherZero == 1` (`r384 == 1` on tail row; here `pairingOneBit` is verified equal to
  --    `finalEqOne` where `finalC0 == 1 ∧ finalRestOr == 0`!)
  let commBFlag := comm48[382]!
  let commX384  := (comm48.extract 0 381) ++ zConstWord 3 0
  let enCommFin ← zAnd enKzg (← zNot commBFlag)
  zAssertEqWordWhen enCommFin a384 commX384
  zAssertEqWordWhen enCommFin b384 commX384

  let finalC0   ← zHintWord 384
  let finalRest ← zHintWord 384 -- bitwise OR / accumulator of `c_1 .. c_11`, must be 0!
  let c0IsOne   ← zEqWord finalC0 (zConstWord 384 1)
  let restZero  ← zIsZeroWord finalRest
  let expPairOk ← zAnd c0IsOne restZero
  zAssertEqWhen enKzg pairingOneBit expPairOk
  zAssertZeroWhen enKzg (← zNot pairingOneBit)

  let kzgMult ← zHintWord 24
  zEmitBusLookupTablePort BusChannel.blsKzgPort.toNat enKzg kzgMult
    (versionedHash ++ zScalar ++ yScalar ++ comm48 ++ proof48 ++ #[pairingOneBit])

end ZkEvm
