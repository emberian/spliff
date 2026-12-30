-- SPDX-License-Identifier: AGPL-3.0-only
import Splices

/-! Public four-row opening. Index the Boolean cube in little-endian
variable order. Each row and each round coefficient is a PM60 slot. -/
set_option autoImplicit false
namespace PM60.Order
open Sinter.Splice Trjitt.Sbpf Trjitt.SvmSyscalls

abbrev tag : UInt64 := 0x504d3630
abbrev stateSize := 144
abbrev openingSize := 576
abbrev proofSize := 832
abbrev dataOff := 96
abbrev proofOff := dataOff + stateSize + 10240 + 16

def zeros (n : Nat) : ByteArray := ⟨Array.replicate n 0⟩
def put (b : ByteArray) (off n : Nat) := writeBytesLE b off .b8 (UInt64.ofNat n)
abbrev V := Vector Nat 8
def bytes (x : V) := write (zeros 64) 0 x.get (List.finRange 8)
def readSlot (b : ByteArray) (n : Nat) := Vector.ofFn (slotAt b n)
def plus (x y : V) : V := Vector.ofFn fun i => (x.get i + y.get i) % P60
def minus (x y : V) : V := Vector.ofFn fun i => (x.get i + P60 - y.get i) % P60
def one : V := Vector.ofFn fun i => if i.val == 0 then 1 else 0
def times (a b : V) := Vector.ofFn (product8 a.get b.get)

def fold (a b r : V) := plus a (times r (minus b a))
def nextClaim (c q0 q2 r : V) :=
  plus q0 (times r (plus (minus (minus c q0) q0) (times (minus r one) q2)))

def challenge (account rounds : ByteArray) (j : Nat) : V :=
  let digest (n : Nat) := sha256 (put (zeros 8) 0 (2*j+n) ++ account ++ rounds)
  let data := digest 0 ++ digest 1
  Vector.ofFn fun i => slotAt data 0 i % P60

def opening (x₀ x₁ x₂ x₃ r s : V) := fold (fold x₀ x₁ r) (fold x₂ x₃ r) s

/-- Return the status and the full account. Failure always preserves all bytes. -/
def settle (a proof : ByteArray) : Nat × ByteArray := Id.run do
  if a.size != stateSize || proof.size != proofSize || readU64LE a 0 != tag ||
     value a 8 != 1 then return (1,a)
  let vault := value a 16
  let credit := value a 24
  let qty := value a 32
  let price := value a 40
  let amount := price * qty
  if qty == 0 || price == 0 || amount ≥ P60 || vault < amount || credit + amount ≥ 2^64 then
    return (2,a)
  if sha256 (proof.extract 0 openingSize) != a.extract 48 80 then return (3,a)
  if !(List.range 8).all (fun i => value a (80+i*8) < P60) ||
     !(List.range 104).all (fun i => value proof (8*i) < P60) then return (4,a)
  let r := challenge a (proof.extract 576 704) 0
  let s := challenge a (proof.extract 576 832) 1
  let get := readSlot proof
  let c := nextClaim (readSlot a 80) (get 576) (get 640) r
  let last := nextClaim c (get 704) (get 768) s
  let x := opening (get 0) (get 64) (get 128) (get 192) r s
  let y := opening (get 256) (get 320) (get 384) (get 448) r s
  let check := plus (times x y) (get 512)
  if !(List.finRange 8).all (fun i => last.get i == check.get i) then return (5,a)
  return (0, put (put (put a 8 2) 16 (vault-amount)) 24 (credit+amount))

/-- Single-account loader conditions, separate from the order data format. -/
def settleInput (pid : ByteArray) (account : SolanaAccountInput) (proof : ByteArray) :=
  if account.isSigner && account.isWritable && !account.executable && account.owner == pid then
    settle account.data proof
  else (1, account.data)

def sample (n : Nat) : V := Vector.ofFn fun i =>
  ((n+11)^9 + 79993400233 * (i.val+1)^6 + (if i.val == n%8 then P60-1 else 0)) % P60

def fixture : ByteArray × ByteArray :=
  let a := sample 0
  let b := sample 1
  let c := sample 2
  let d := sample 3
  let e := sample 4
  let f := sample 5
  let g := sample 6
  let h := sample 7
  let pad := sample 8
  let table := [a,b,c,d,e,f,g,h,pad].foldl (fun t x => t ++ bytes x) ByteArray.empty
  let z (x y : V) := plus (times x y) pad
  let quad (a b c d : V) := times (minus b a) (minus d c)
  let q0 := plus (z a e) (z c g)
  let claim := plus q0 (plus (z b f) (z d h))
  let header := [tag.toNat,1,1000000,319,125,5000].foldl
    (fun t n => t ++ put (zeros 8) 0 n) ByteArray.empty
  let account := header ++ sha256 table ++ bytes claim
  let first := bytes q0 ++ bytes (plus (quad a b e f) (quad c d g h))
  let r := challenge account first 0
  let l := fold a b r
  let m := fold c d r
  let u := fold e f r
  let v := fold g h r
  (account,table ++ first ++ bytes (z l u) ++ bytes (quad l m u v))

end PM60.Order
