import Spliff.Srel.Codec

/-! The v0.3 RV64IM bundle is guest-specific. Use the SHA-256 guest at
    7,000 retirements (the Rust answer test). Its trace uses RAM and
    byte operations. Auxiliary records share the retiring cycle and do
    not advance the architectural PC. -/
namespace Spliff.Srel.Vm
open Build
set_option autoImplicit false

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

def delta (base : Nat) : Array (Wire × Int64) :=
  (Array.range 64).map fun i => (base+i,(2^i : Nat).toInt64)

private def signed (x n : Nat) : Int64 :=
  if x.testBit (n-1) then (Int.ofNat x - 2^n).toInt64 else x.toInt64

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
  #[(op + (x >>> 12)%8*128 + hi*1024).toInt64,rd.toInt64,(reg 15).toInt64,(reg 20).toInt64,imm]

private def program (code : ByteArray) (width : Nat) : Array (Array Int64) := Id.run do
  let mut cols := Array.replicate 5 (Array.replicate (2^width) 0)
  for i in [:code.size/4] do
    let mut x := 0
    for j in [:4] do x := x + (code[4*i+j]!.toNat <<< (8*j))
    let values := decode x
    for k in [:5] do cols := cols.modify k (·.set! i values[k]!)
  return cols

def bytePair (j : Nat) : Array Int64 :=
  let x := j.toUInt8
  let y := (j >>> 8).toUInt8
  let s := y &&& 7
  #[x &&& y, x ^^^ y, x <<< s, x >>> s, (x.toInt8 >>> s.toInt8).toUInt8].map (·.toNat.toInt64)

private def byteColumns : Array (Array Int64) := Id.run do
  let mut cols := Array.replicate 5 #[]
  for i in [:65536] do
    let values := bytePair i
    for j in [:5] do cols := cols.modify j (·.push values[j]!)
  return cols

def rv64im (code : ByteArray) : Option SrelBundle := do
  guard (code.size ≥ 8 && code.size % 4 == 0)
  let pcBits := (code.size/4-1).log2+1
  let time := (7000-1 : Nat).log2+1
  let width := 2*pcBits
  let ip := chunks 2 pcBits
  let rd := chunks (2+width) 5
  let clock := 2+width+10+64
  let cycles := chunks clock time
  let next := clock+2*time
  let retire := { startTable "retire" (next+width-2) 0 with
    onehotChunks := ip ++ rd ++ cycles ++ chunks next pcBits }
  -- Only retirement uses a Hotwire pointer. The two auxiliary tables
  -- preserve a binary cycle reference after their data fields.
  let addr := chunks 2 19
  let bytes := chunks 2 16
  let ram := { startTable "ram" (38+64+time) 0 with onehotChunks := addr }
  -- Each group of eight bytes holds one little-endian retirement number.
  let ops := { startTable "byte_ops" (32+(time+7)/8) 0 with onehotChunks := bytes }
  let region : Region := ⟨0,cycles,(Array.range width).map (2+·),(Array.range width).map (next+·)⟩
  return {
    name := "rv64im/sha256", tables := #[retire,ram,ops]
    shoutRoms := #[⟨"decoded_program",pcBits.toUInt8,program code pcBits,0,ip,0⟩,
      ⟨"byte_pair",16,byteColumns,2,bytes,1⟩]
    twistMemories := #[⟨"registers",5,1,0,rd,delta (12+width)⟩,
      ⟨"ram",19,1,1,addr,delta 40⟩]
    hotwire := some ⟨#[region],#[⟨0,0,0⟩],#[]⟩ }

end Spliff.Srel.Vm
