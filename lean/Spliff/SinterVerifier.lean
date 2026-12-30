import Spliff.SingleRingZeroBridge

/-!
PM60V01 checks against an independently authenticated transcript pin.
The public-coin PM and Shared games in SingleRingZeroBridge have different
messages. In particular an opaque stage digest is not a Gram matrix.
-/

namespace Spliff.SinterVerifier

set_option autoImplicit false
set_option maxRecDepth 4096

def p : UInt64 := 1152921504606846577
def zeta : UInt64 := 155081206635847819

def canon (x : UInt64) := if x < p then x else x - p
def add (x y : UInt64) := canon (x + y)
def sub (x y : UInt64) := if x < y then x + p - y else x - y

/-- Split before multiplying the high half by 399. Even this second
product could otherwise need 69 bits. All intermediates fit in 62. -/
def mul (x y : UInt64) : UInt64 :=
  let a : UInt64 := x &&& (1073741823 : UInt64)
  let b : UInt64 := x >>> 30
  let c : UInt64 := y &&& (1073741823 : UInt64)
  let d : UInt64 := y >>> 30
  let cross : UInt64 := a*d + b*c
  let hi : UInt64 := b*d + (cross >>> 30)
  let k : UInt64 := (hi >>> 30) * 399
  let u : UInt64 := a*c + ((cross &&& (1073741823 : UInt64)) <<< (30 : UInt64)) + (hi &&& (1073741823 : UInt64))*(399 : UInt64) +
    ((k &&& (1073741823 : UInt64)) <<< (30 : UInt64)) + (k >>> 30)*(399 : UInt64)
  canon ((u &&& (1152921504606846975 : UInt64)) + (u >>> 60)*(399 : UInt64))

def read32 (b : ByteArray) (i : Nat) : UInt32 :=
  (b.get! i).toUInt32 ||| ((b.get! (i+1)).toUInt32 <<< 8) |||
    ((b.get! (i+2)).toUInt32 <<< 16) ||| ((b.get! (i+3)).toUInt32 <<< 24)

def read64 (b : ByteArray) (i : Nat) : UInt64 :=
  (read32 b i).toUInt64 ||| ((read32 b (i+4)).toUInt64 <<< 32)

def put32 (b : ByteArray) (x : UInt32) : ByteArray :=
  (((b.push x.toUInt8).push (x >>> 8).toUInt8).push (x >>> 16).toUInt8).push (x >>> 24).toUInt8

def put64 (b : ByteArray) (x : UInt64) : ByteArray :=
  put32 (put32 b x.toUInt32) (x >>> 32).toUInt32

namespace Blake3

abbrev W := Array UInt32
def get (v : W) (i : Nat) := Array.get!Internal v i
def iv : W := #[0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
  0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19]

def ror (x n : UInt32) := (x >>> n) ||| (x <<< (32-n))

def g (v : W) (a b c d : Nat) (x y : UInt32) : W :=
  let u := get v a + get v b + x
  let t := ror (get v d ^^^ u) 16
  let s := get v c + t
  let r := ror (get v b ^^^ s) 12
  let u := u + r + y
  let t := ror (t ^^^ u) 8
  let s := s + t
  let r := ror (r ^^^ s) 7
  (((v.set! a u).set! b r).set! c s).set! d t

def columns (v m : W) : W :=
  let v := g v 0 4 8 12 (get m 0) (get m 1)
  let v := g v 1 5 9 13 (get m 2) (get m 3)
  let v := g v 2 6 10 14 (get m 4) (get m 5)
  g v 3 7 11 15 (get m 6) (get m 7)

def diagonals (v m : W) : W :=
  let v := g v 0 5 10 15 (get m 8) (get m 9)
  let v := g v 1 6 11 12 (get m 10) (get m 11)
  let v := g v 2 7 8 13 (get m 12) (get m 13)
  g v 3 4 9 14 (get m 14) (get m 15)

def round (v m : W) : W := diagonals (columns v m) m

def permute (m : W) : W :=
  #[get m 2, get m 6, get m 3, get m 10, get m 7, get m 0, get m 4, get m 13,
    get m 1, get m 11, get m 12, get m 5, get m 9, get m 14, get m 15, get m 8]

def rounds : Nat → W → W → W
  | 0, v, m => round v m
  | n+1, v, m => rounds n (round v m) (permute m)

def finish (cv v : W) : Nat → W → W
  | 0, out => out
  | n+1, out =>
    let i := 16-n-1
    let y := if i < 8 then get v (i+8) else get cv (i-8)
    finish cv v n (out.push (get v i ^^^ y))

def start (cv : W) (counter len flags : Nat) : W :=
  #[get cv 0, get cv 1, get cv 2, get cv 3, get cv 4, get cv 5, get cv 6, get cv 7,
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, counter.toUInt32, (counter >>> 32).toUInt32,
    len.toUInt32, flags.toUInt32]

def compress (cv m : W) (counter len flags : Nat) : W :=
  let v := start cv counter len flags
  finish cv (rounds 6 v m) 16 (Array.emptyWithCapacity 16)

def blockWords (b : ByteArray) (off : Nat) : Nat → W → W
  | 0, m => m
  | n+1, m => blockWords b off n (m.push (read32 b (off + (15-n)*4)))

def block (b : ByteArray) (off : Nat) : W :=
  blockWords b off 16 (Array.emptyWithCapacity 16)

def pad : Nat → ByteArray → ByteArray
  | 0, b => b
  | n+1, b => pad n (b.push 0)

def chunk (b : ByteArray) (index last root counter : Nat) : Nat → Nat → W → W
  | 0, pos, cv =>
    let flags := if pos == index*1024 then 3 else 2
    compress cv (block b pos) (if root == 0 then index else counter) (last-pos) (flags+root)
  | n+1, pos, cv =>
    let flags := if pos == index*1024 then 1 else 0
    chunk b index last root counter n (pos+64) (compress cv (block b pos) index 64 flags)

def parent (l r : W) : W :=
  #[get l 0, get l 1, get l 2, get l 3, get l 4, get l 5, get l 6, get l 7,
    get r 0, get r 1, get r 2, get r 3, get r 4, get r 5, get r 6, get r 7]

def pow2 : Nat → Nat
  | 0 => 1
  | n+1 => 2 * pow2 n

/-- Split at the largest complete left subtree. -/
def tree (b : ByteArray) (counter : Nat) : Nat → Nat → Nat → Nat → W
  | 0, first, last, root =>
    let start := first*1024
    chunk b first last root counter ((last-start-1)/64) start iv
  | n+1, first, last, root =>
    let mid := first + pow2 n
    if last ≤ mid*1024 then tree b counter n first last root
    else
      let left := tree b 0 n first (mid*1024) 0
      let right := tree b 0 n mid last 0
      compress iv (parent left right) counter 64 (root+4)

def output (w : W) : Nat → ByteArray → ByteArray
  | 0, b => b
  | n+1, b => output w n (put32 b (get w (b.size / 4)))

-- Process strings and packed byte arrays have different Sinter ABIs.
-- Encode the ASCII protocol domains directly as packed bytes.
def domain (label : ByteArray) : ByteArray :=
  (ByteArray.append (ByteArray.mk #[83, 80, 76, 73, 70, 70, 45, 80, 77, 54, 48, 47, 118, 49, 47]) label).push 0

def leaf := domain (ByteArray.mk #[108, 101, 97, 102]) -- leaf
def unitTag := domain (ByteArray.mk #[117, 110, 105, 116]) -- unit
def implicitTag := domain (ByteArray.mk #[105, 109, 112, 108, 105, 99, 105, 116]) -- implicit
def keyTag := domain (ByteArray.mk #[116, 101, 114, 109, 105, 110, 97, 108, 45, 107, 101, 121]) -- terminal-key

/-- Unkeyed digest of all bytes, including relations and multi-chunk statements.
The tree depth is the bit length of the final 1024-byte chunk index. -/
def hash (b : ByteArray) : ByteArray :=
  let last := (b.size - 1) / 1024
  let depth := if last == 0 then 0 else last.log2 + 1
  output (tree (pad 64 b) 0 depth 0 b.size 8) 8 (ByteArray.emptyWithCapacity 32)

/-- Single-block XOF for the fixed terminal key and unit challenges. -/
def xof (b : ByteArray) (counter : Nat) : W :=
  compress iv (block (pad 64 b) 0) counter b.size 11

end Blake3

abbrev Words := Array UInt64
def atW (a : Words) (i : Nat) : UInt64 := Array.get!Internal a i

def loadWords (b : ByteArray) : Nat → Nat → Words → Words
  | 0, _, a => a
  | n+1, off, a => loadWords b n (off+8) (a.push (read64 b off))

def load (b : ByteArray) (off n : Nat) : Words :=
  loadWords b n off (Array.emptyWithCapacity n)

def valid (a : Words) : Nat → Bool
  | 0 => true
  | i+1 => if atW a i < p then valid a i else false

def writeWords (a : Words) : Nat → Nat → ByteArray → ByteArray
  | 0, _, b => b
  | n+1, i, b => writeWords a n (i+1) (put64 b (atW a i))

def twiddle (i : Nat) : UInt64 :=
  if i == 1 then 872261493031242214 else if i == 2 then 151337635773726158
  else if i == 3 then 582166539818422453 else if i == 4 then zeta
  else if i == 5 then 136539538064529846 else if i == 6 then 436103518399324564
  else 67384750828413190

def omegaSlot (s : Nat) : UInt64 :=
  let a := twiddle (4+s/2)
  if s%2 == 0 then a else p-a

def butterflies (w : UInt64) (half : Nat) : Nat → Nat → Words → Words
  | 0, _, a => a
  | n+1, i, a =>
    let u := atW a i
    let v := mul (atW a (i+half)) w
    butterflies w half n (i+1) ((a.set! i (add u v)).set! (i+half) (sub u v))

def transform (a : Words) (off : Nat) : Words :=
  let a := butterflies (twiddle 1) 32 32 off a
  let a := butterflies (twiddle 2) 16 16 off a
  let a := butterflies (twiddle 3) 16 16 (off+32) a
  let a := butterflies (twiddle 4) 8 8 off a
  let a := butterflies (twiddle 5) 8 8 (off+16) a
  let a := butterflies (twiddle 6) 8 8 (off+32) a
  butterflies (twiddle 7) 8 8 (off+48) a

def transformAll : Nat → Words → Words
  | 0, a => a
  | n+1, a => transformAll n (transform a (n*64))

/-- Accumulate one shifted product in the 15-term convolution buffer. -/
def mac (x : UInt64) (y : Words) (pos shift : Nat) : Nat → Words → Words
  | 0, a => a
  | j+1, a =>
    let t := add (atW a (shift+j)) (mul x (atW y (pos+j)))
    mac x y pos shift j (a.set! (shift+j) t)

def conv (x y : Words) (ix iy : Nat) : Nat → Words → Words
  | 0, a => a
  | i+1, a => conv x y ix iy i (mac (atW x (ix+i)) y iy i 8 a)

def reduceSlot (a : Words) (w : UInt64) : Nat → Words → Words
  | 0, v => v
  | n+1, v =>
    let i := 7-n
    let t := add (atW a i) (mul w (atW a (8+i)))
    reduceSlot a w n (v.push t)

def product (a b : Words) : Words :=
  reduceSlot (conv a b 0 0 8 (Array.replicate 16 0)) zeta 8 (Array.emptyWithCapacity 8)

def plusMinus (a b : Words) (minus : Bool) : Nat → Words → Words
  | 0, v => v
  | i+1, v =>
    let x := atW a i
    let y := atW b i
    let t := if minus then sub x y else add x y
    plusMinus a b minus i (v.set! i t)

def plus (a b : Words) := plusMinus a b false 8 (Array.replicate 8 0)
def minus (a b : Words) := plusMinus a b true 8 (Array.replicate 8 0)

def nextClaim (claim q0 q2 r : Words) : Words :=
  let d := minus (minus claim q0) q0
  let rm := r.set! 0 (sub (atW r 0) 1)
  plus q0 (product r (plus d (product rm q2)))

def candidate (w : Blake3.W) (i : Nat) : UInt64 :=
  let hi := Blake3.get w (2*i+1) &&& (268435455 : UInt32)
  (Blake3.get w (2*i)).toUInt64 ||| (hi.toUInt64 <<< 32)

/-- Suffix draws replace rejected coordinates in order, without
shifting the valid coordinates. Exhaustion is a rejection. -/
def samplePoint (b : ByteArray) (w : Blake3.W) :
    Nat → Nat → Nat → Words → Words
  | 0, _, _, _ => #[]
  | n+1, i, extra, a =>
    if i == 8 then a else
    let v := candidate w i
    if v < p then samplePoint b w n (i+1) extra (a.push v) else
    let r := candidate (Blake3.tree b (1+extra/8) 4 0 (b.size-64) 8) (extra%8)
    if r < p then samplePoint b w n (i+1) (extra+1) (a.push r)
    else samplePoint b w n i (extra+1) a

def roundPoint (b : ByteArray) : Words :=
  let padded := Blake3.pad 64 b
  samplePoint padded (Blake3.tree padded 0 4 0 b.size 8) 32 0 0 (Array.emptyWithCapacity 8)

def sameSlot (a b : Words) : Nat → Bool
  | 0 => true
  | i+1 => if atW a i == atW b i then sameSlot a b i else false

def sumcheck (proof : ByteArray) : Nat → Nat → Words → Bool
  | 0, pos, claim =>
    let f := load proof pos 8
    let g := load proof (pos+64) 8
    let mask := load proof (pos+128) 8
    valid f 8 && valid g 8 && valid mask 8 && sameSlot claim (plus (product f g) mask) 8
  | n+1, pos, claim =>
    let q0 := load proof pos 8
    let q2 := load proof (pos+64) 8
    if valid q0 8 && valid q2 8 then
      let r := roundPoint (ByteArray.append Blake3.leaf (proof.extract 0 (pos+128)))
      if r.size == 8 then sumcheck proof n (pos+128) (nextClaim claim q0 q2 r)
      else false
    else false

def keyBlock (w : Blake3.W) : Nat → Words → Words
  | 0, k => k
  | n+1, k => keyBlock w n (k.push (candidate w (7-n)))

/-- The terminal key hashes the same block at all output counters. -/
def keySchedule : Nat → Blake3.W → Array Blake3.W → Array Blake3.W
  | 0, m, a => a.push m
  | n+1, m, a => keySchedule n (Blake3.permute m) (a.push m)

def keyRounds (schedule : Array Blake3.W) : Nat → Blake3.W → Blake3.W
  | 0, v => v
  | n+1, v => keyRounds schedule n (Blake3.round v (Array.get!Internal schedule (6-n)))

def keyBlocks (cv : Blake3.W) (schedule : Array Blake3.W) (len : Nat) : Nat → Words → Words
  | 0, k => k
  | n+1, k =>
    let v := keyRounds schedule 7 (Blake3.start cv (7391-n) len 11)
    let w := Blake3.finish cv v 16 (Array.emptyWithCapacity 16)
    keyBlocks cv schedule len n (keyBlock w 8 k)

/-- All 21 × 44 × 64 fixed draws are canonical for the v1 key.
Check this property before using the key. -/
def terminalKey (b : ByteArray) : Words :=
  let schedule := keySchedule 6 (Blake3.block (Blake3.pad 64 b) 0) #[]
  let a := keyBlocks Blake3.iv schedule b.size 7392 (Array.emptyWithCapacity 59136)
  if valid a 59136 then a else #[]

def unitBytes (b : ByteArray) : Nat → Nat → Words → Words
  | 0, _, a => a
  | n+1, i, a =>
    if a.size == 64 then a else
    let x := (b.get! i).toUInt64
    if x == 255 then unitBytes b n (i+1) a
    else unitBytes b n (i+1) (a.push (sub (x%5) 2))

def unit (digest : ByteArray) (index : UInt32) : Words :=
  let b := put32 (ByteArray.append Blake3.unitTag digest) index
  let x := Blake3.output (Blake3.xof b 0) 16 (ByteArray.emptyWithCapacity 64)
  let y := Blake3.output (Blake3.xof b 1) 16 (ByteArray.emptyWithCapacity 64)
  unitBytes (ByteArray.append x y) 128 0 (Array.emptyWithCapacity 64)

/-- Keep each of the fifteen coefficients in a scalar accumulator
through all 44 columns. This avoids boxing 473,088 partial products. -/
def diagonal (k z : Words) (x y : Nat) : Nat → UInt64 → UInt64
  | 0, acc => acc
  | n+1, acc =>
    let v := mul (atW k x) (atW z y)
    diagonal k z (x+1) (y-1) n (add acc v)

def rowCoeff (k z : Words) (x y count : Nat) : Nat → UInt64 → UInt64
  | 0, acc => acc
  | j+1, acc =>
    let next := diagonal k z (x+64*j) (y+64*j) count acc
    rowCoeff k z x y count j next

def rowConv (k z : Words) (row slot : Nat) : Nat → Words → Words
  | 0, a => a.push 0
  | n+1, a =>
    let i := 14-n
    let first := i-7
    let count := if i < 8 then i+1 else 15-i
    let v := rowCoeff k z (row*2816+slot+first) (slot+i-first) count 44 0
    rowConv k z row slot n (a.push v)

def addError (z : Words) (off : Nat) : Nat → Words → Words
  | 0, v => v
  | i+1, v => addError z off i (v.set! i (add (atW v i) (atW z (off+i))))

def terminalSlot (k z image c : Words) (i : Nat) : Words :=
  let row := i/8
  let slot := (i%8)*8
  let w := omegaSlot (i%8)
  let base := rowConv k z row slot 15 (Array.emptyWithCapacity 16)
  let lhs := reduceSlot base w 8 (Array.emptyWithCapacity 8)
  let rhs := reduceSlot (conv image c (i*8) slot 8 (Array.replicate 16 0))
    w 8 (Array.emptyWithCapacity 8)
  let v := minus lhs rhs
  if row < 20 then addError z ((44+row)*64+slot) 8 v else v

def terminal (k z image c : Words) : Nat → ByteArray → ByteArray
  | 0, out => out
  | n+1, out =>
    let v := terminalSlot k z image c (167-n)
    terminal k z image c n (writeWords v 8 0 out)

def unary : Nat → UInt64 → Nat
  | 0, _ => 25
  | n+1, v => if (v &&& 1) == 0 then 24-n else unary n (v >>> 1)

/-- The response is a 4,096-vector of signed integers. The norm is
accumulated exactly in radix 2^60. A unary run is limited to 24 ones,
so the largest absolute value is 25 * 2^35. -/
def rice (b : ByteArray) (bits : Nat) :
    Nat → Nat → UInt64 → UInt64 → Words → Words
  | 0, pos, lo, hi, z =>
    if pos > bits || bits-pos ≥ 8 then #[] else
    let rest := (b.get! (pos/8)).toUInt64 >>> (pos%8).toUInt64
    if rest == 0 && (hi < 33554432 || (hi == 33554432 && lo == 0)) then z else #[]
  | n+1, pos, lo, hi, z =>
    if pos+37 > bits then #[] else
    let v := read64 b (pos/8) >>> (pos%8).toUInt64
    let q := unary 25 (read64 b ((pos+36)/8) >>> ((pos+36)%8).toUInt64)
    if q > 24 then #[] else
    let code := (v &&& (68719476735 : UInt64)) ||| (q.toUInt64 <<< 36)
    let sign := code &&& (1 : UInt64)
    let a := (code >>> 1) + sign
    let x := a &&& (1073741823 : UInt64)
    let y := a >>> 30
    let xy : UInt64 := (x*y)*2
    let s : UInt64 := lo + x*x + ((xy &&& (1073741823 : UInt64)) <<< (30 : UInt64))
    let t := hi + y*y + (xy >>> 30) + (s >>> 60)
    let coeff := if sign == 0 then a else p-a
    rice b bits n (pos+37+q) (s &&& 1152921504606846975) t (z.push coeff)

def response (b : ByteArray) : Words :=
  rice (Blake3.pad 8 b) (8*b.size) 4096 0 0 0 (Array.emptyWithCapacity 4096)

def shortCoeff (x : UInt64) : Bool :=
  x ≤ 2 || (p-2 ≤ x && x < p)

def shortVector (a : Words) : Nat → Bool
  | 0 => true
  | i+1 => shortCoeff (atW a i) && shortVector a i

def nonzero (a : Words) : Nat → Bool
  | 0 => false
  | i+1 => atW a i != 0 || nonzero a i

def opening (key image : Words) (pin digest wire : ByteArray) : Bool :=
  let z := response wire
  if z.size == 4096 && key.size == 59136 then
    let c := unit digest 0
    if c.size != 64 then false else
    if shortVector c 64 && nonzero c 64 then
      let start := ByteArray.append Blake3.implicitTag pin
      let msg := terminal key (transformAll 64 z) image (transform c 0) 168 start
      ByteArray.beq (Blake3.hash msg) digest
    else false
  else false

def rounds (proof : ByteArray) := (proof.get! 7).toNat
def lastOffset (proof : ByteArray) := 136 + 128*rounds proof
def digestOffset (proof : ByteArray) := lastOffset proof + 11008

def headerOK (proof : ByteArray) : Bool :=
  ByteArray.beq (proof.extract 0 7) (ByteArray.mk #[80, 77, 54, 48, 86, 48, 49]) &&
    16 ≤ rounds proof && rounds proof ≤ 23 && digestOffset proof + 32 ≤ proof.size

def leafOK (proof : ByteArray) : Bool :=
  let claim := load proof 72 8
  valid claim 8 && sumcheck proof (rounds proof) 136 claim

def pinOf (proof : ByteArray) : ByteArray :=
  Blake3.hash (ByteArray.append Blake3.leaf (proof.extract 0 (digestOffset proof)))

def imageOf (proof : ByteArray) := load proof (lastOffset proof+256) 1344

def terminalOK (key : Words) (pin proof : ByteArray) : Bool :=
  let off := digestOffset proof
  let image := imageOf proof
  valid image 1344 && opening key image pin (proof.extract off (off+32))
    (proof.extract (off+32) proof.size)

def verifyWithKey (key : Words) (pin proof : ByteArray) : Bool :=
  if pin.size != 32 || proof.size < 136 || proof.size > 65536 then false
  else if headerOK proof then
    if ByteArray.beq (pinOf proof) pin then
      if leafOK proof then terminalOK key pin proof else false
    else false
  else false

def sinterVerifyPm60 (pin proof : ByteArray) : Bool :=
  verifyWithKey (terminalKey Blake3.keyTag) pin proof

/-- Host ABI. The allocator constructs genuine packed ByteArrays, so
the caller only has to fill the payload starting at byte offset 24. -/
def buffer (n : Nat) : ByteArray :=
  if n > 65536 then ByteArray.empty else Blake3.pad n (ByteArray.emptyWithCapacity n)

def appendDigits : Nat → UInt64 → ByteArray → ByteArray
  | 0, _, b => b
  | n+1, w, b => appendDigits n (w >>> 8) (b.push w.toUInt8)

/-- Decimal argv adapter for Sinter's Linux process port. The first
word counts bytes, then each argument holds up to seven LE bytes. -/
def unpackArgs : List String → Nat → ByteArray → ByteArray
  | [], left, b => if left == 0 then b else ByteArray.empty
  | arg::args, left, b =>
    let w := arg.toNat!
    let n := if left < 7 then left else 7
    if n == 0 || w ≥ 72057594037927936 || (w.toUInt64 >>> (8*n).toUInt64) != 0 then
      ByteArray.empty
    else unpackArgs args (left-n) (appendDigits n w.toUInt64 b)

def run (args : List String) : IO UInt32 := do
  match args with
  | [] => return 2
  | len::ws =>
    let n := len.toNat!
    if n < 168 || n > 65568 then return 2
    let b := unpackArgs ws n (ByteArray.emptyWithCapacity n)
    if b.size != n then return 2
    if sinterVerifyPm60 (b.extract 0 32) (b.extract 32 n) then return 0
    return 3

/-- Reverse accumulation for the rows of PM.Statement.L followed by
the tied-input and output rows. The result includes the affine source
wires 0, 1 and all public inputs before the n witness coefficients.
This public computation needs an explicit cone and weights. -/
def evalConeAdjoint (raw : ByteArray) (weights : Words) : Option Words := do
  let d ← Circuits.decodeCone raw
  let base := 2+d.inputs+d.n
  let endWire := base+d.ops.length
  if d.n != d.rows.length || d.ties > d.n || d.ties > d.inputs ||
      weights.size != d.n+d.ties+d.outputs.length || endWire > 200000 ||
      !valid weights weights.size then return ← none
  let mut adj : Words := Array.replicate endWire 0
  let mut i := 0
  for r in d.rows do
    if r ≥ endWire then return ← none
    adj := adj.set! r (add (atW adj r) (atW weights i))
    i := i+1
  for j in [:d.ties] do
    let r := 2+d.inputs+j
    adj := adj.set! r (add (atW adj r) (atW weights i))
    i := i+1
  for r in d.outputs do
    if r ≥ endWire then return ← none
    adj := adj.set! r (add (atW adj r) (atW weights i))
    i := i+1
  let mut target := endWire
  for op in d.ops.reverse do
    target := target-1
    let v := atW adj target
    for (src, scale) in op do
      if src ≥ target then return ← none
      let term := mul v scale.natAbs.toUInt64
      let a := atW adj src
      adj := adj.set! src (if scale < 0 then sub a term else add a term)
  return adj.extract 0 base

section Arithmetic

open SingleRingZeroBridge

set_option maxHeartbeats 1600000

private theorem canon_spec (x : UInt64) (hx : x.toNat < 2*P60) :
    (canon x).toNat = x.toNat % P60 := by
  unfold canon
  split
  next h => exact (Nat.mod_eq_of_lt (UInt64.lt_iff_toNat_lt.mp h)).symm
  next h =>
    have ge : x.toNat ≥ P60 := UInt64.le_iff_toNat_le.mp (UInt64.not_lt.mp h)
    rw [UInt64.toNat_sub_of_le _ _ (UInt64.not_lt.mp h), Nat.mod_eq_sub_mod ge,
      Nat.mod_eq_of_lt (show x.toNat - P60 < P60 by omega)]
    rfl

theorem add_spec (x y : UInt64) (hx : x < p) (hy : y < p) :
    (add x y).toNat = (x.toNat + y.toNat) % P60 := by
  have h : x.toNat + y.toNat < 2*P60 := by
    have h₁ : x.toNat < P60 := UInt64.lt_iff_toNat_lt.mp hx
    have h₂ : y.toNat < P60 := UInt64.lt_iff_toNat_lt.mp hy
    omega
  have e := UInt64.toNat_add x y
  rw [Nat.mod_eq_of_lt (Nat.lt_trans h (show 2*P60 < 2^64 by decide))] at e
  exact (canon_spec _ (e.symm ▸ h)).trans (congrArg (· % P60) e)

theorem sub_spec (x y : UInt64) (hx : x < p) (hy : y < p) :
    (sub x y).toNat = (x.toNat + P60 - y.toNat) % P60 := by
  have h₁ : x.toNat < P60 := UInt64.lt_iff_toNat_lt.mp hx
  have h₂ : y.toNat < P60 := UInt64.lt_iff_toNat_lt.mp hy
  have h₃ : p.toNat = P60 := rfl
  unfold sub
  split
  next h =>
    have h₄ := UInt64.lt_iff_toNat_lt.mp h
    have e := UInt64.toNat_add x p
    rw [h₃, Nat.mod_eq_of_lt (show x.toNat + P60 < 2^64 by unfold P60 at *; omega)] at e
    rw [UInt64.toNat_sub_of_le _ _ (UInt64.le_iff_toNat_le.mpr (by omega)), e,
      Nat.mod_eq_of_lt (by omega)]
  next h =>
    have h₄ := UInt64.le_iff_toNat_le.mp (UInt64.not_lt.mp h)
    rw [UInt64.toNat_sub_of_le _ _ (UInt64.not_lt.mp h),
      Nat.mod_eq_sub_mod (show x.toNat + P60 - y.toNat ≥ P60 by omega),
      Nat.mod_eq_of_lt (by omega)]
    omega

private theorem lo30 (x : UInt64) :
    (x &&& 1073741823).toNat = x.toNat % 1073741824 := by
  rw [UInt64.toNat_and]
  exact Nat.and_two_pow_sub_one_eq_mod _ 30

private theorem lo60 (x : UInt64) :
    (x &&& 1152921504606846975).toNat = x.toNat % 1152921504606846976 := by
  rw [UInt64.toNat_and]
  exact Nat.and_two_pow_sub_one_eq_mod _ 60

private theorem hi30 (x : UInt64) : (x >>> 30).toNat = x.toNat / 1073741824 := by
  rw [UInt64.toNat_shiftRight, Nat.shiftRight_eq_div_pow]
  rfl

private theorem hi60 (x : UInt64) : (x >>> 60).toNat = x.toNat / 1152921504606846976 := by
  rw [UInt64.toNat_shiftRight, Nat.shiftRight_eq_div_pow]
  rfl

private theorem mid30 (x : UInt64) :
    ((x &&& (1073741823 : UInt64)) <<< (30 : UInt64)).toNat =
      x.toNat % 1073741824 * 1073741824 := by
  rw [UInt64.toNat_shiftLeft, Nat.shiftLeft_eq, lo30]
  apply Nat.mod_eq_of_lt
  change x.toNat % 1073741824 * 1073741824 < 2^64
  omega

/-- Exact multiplication, including all intermediate word bounds. -/
theorem mul_spec (x y : UInt64) (hx : x < p) (hy : y < p) :
    (mul x y).toNat = (x.toNat * y.toNat) % P60 := by
  have h₁ : x.toNat < 1152921504606846577 := UInt64.lt_iff_toNat_lt.mp hx
  have h₂ : y.toNat < 1152921504606846577 := UInt64.lt_iff_toNat_lt.mp hy
  let a := x &&& (1073741823 : UInt64)
  let b := x >>> 30
  let c := y &&& (1073741823 : UInt64)
  let d := y >>> 30
  let cross := a*d+b*c
  let hi := b*d+(cross >>> 30)
  let k := (hi >>> 30)*399
  let u := a*c + ((cross &&& (1073741823 : UInt64)) <<< (30 : UInt64)) +
    (hi &&& (1073741823 : UInt64))*(399 : UInt64) +
    ((k &&& (1073741823 : UInt64)) <<< (30 : UInt64)) + (k >>> 30)*(399 : UInt64)
  let out := (u &&& (1152921504606846975 : UInt64)) + (u >>> 60)*(399 : UInt64)
  have ha : a.toNat < 1073741824 := by unfold a; rw [lo30]; omega
  have hb : b.toNat < 1073741824 := by unfold b; rw [hi30]; omega
  have hc : c.toNat < 1073741824 := by unfold c; rw [lo30]; omega
  have hd : d.toNat < 1073741824 := by unfold d; rw [hi30]; omega
  have ac := Nat.mul_lt_mul_of_lt_of_lt ha hc
  have ad := Nat.mul_lt_mul_of_lt_of_lt ha hd
  have bc := Nat.mul_lt_mul_of_lt_of_lt hb hc
  have bd := Nat.mul_lt_mul_of_lt_of_lt hb hd
  have ec : cross.toNat = a.toNat*d.toNat + b.toNat*c.toNat := by
    unfold cross
    rw [UInt64.toNat_add, UInt64.toNat_mul, UInt64.toNat_mul]
    omega
  have eh : hi.toNat = b.toNat*d.toNat + cross.toNat/1073741824 := by
    unfold hi
    rw [UInt64.toNat_add, UInt64.toNat_mul, hi30 cross]
    omega
  have ek : k.toNat = hi.toNat/1073741824*399 := by
    unfold k
    rw [UInt64.toNat_mul, hi30, show (399 : UInt64).toNat = 399 from rfl]
    omega
  have eu : u.toNat = a.toNat*c.toNat + cross.toNat%1073741824*1073741824 +
      hi.toNat%1073741824*399 + k.toNat%1073741824*1073741824 + k.toNat/1073741824*399 := by
    unfold u
    simp only [UInt64.toNat_add, UInt64.toNat_mul, mid30, lo30, hi30,
      show (399 : UInt64).toNat = 399 from rfl]
    omega
  have eo : out.toNat = u.toNat%1152921504606846976 + u.toNat/1152921504606846976*399 := by
    unfold out
    rw [UInt64.toNat_add, lo60, UInt64.toNat_mul, hi60, show (399 : UInt64).toNat = 399 from rfl]
    omega
  have splitX : x.toNat = a.toNat + 1073741824*b.toNat := by
    unfold a b; rw [lo30, hi30]; omega
  have splitY : y.toNat = c.toNat + 1073741824*d.toNat := by
    unfold c d; rw [lo30, hi30]; omega
  have prod : x.toNat*y.toNat = a.toNat*c.toNat + cross.toNat*1073741824 +
      b.toNat*d.toNat*1152921504606846976 := by
    rw [splitX, splitY, ec]
    grind only
  have exactFold : x.toNat*y.toNat = out.toNat + P60 *
      (hi.toNat + k.toNat/1073741824 + u.toNat/1152921504606846976) := by
    unfold P60; omega
  change (canon out).toNat = _
  rw [canon_spec _ (by unfold P60; omega), exactFold, Nat.add_mul_mod_self_left]

end Arithmetic

/-! ## Explicit public transcripts

These checks consume the actual game messages. Neither the private
strategies nor the other branches of the cascade need to be enumerated.
The bounds below are checked on the supplied statement, not assumed.
-/
open SingleRingZeroBridge
open PositiveConeGram.SchwartzZippel PositiveConeGram.Extraction
open PositiveConeGram.TopLevel PositiveConeGram.GameExtractor

namespace PublicPath
open PM Slot

def safe (s : Statement) : Bool :=
  decide (s.d.rows.length = s.d.n) && decide (s.d.ties ≤ s.d.n) &&
  decide (s.d.n ≤ s.n) && decide (s.d.n + s.ports ≤ 2^s.m) &&
  decide (0 < H s.K) && decide (0 < H s.Q) &&
  allRangeBool (2^s.m) (fun i =>
    let cost := Statement.cost (s.L i) s.n
    decide (cost + (s.offset false i).natAbs ≤ s.bound) &&
    decide (cost + (s.offset true i).natAbs ≤ s.bound)) &&
  decide (2 * (2^s.m * s.bound^2 + s.amount) < P60) && decide (4*s.amount < P60)

theorem safe_sound {s : Statement} (h : safe s) : s.Safe := by
  simp only [safe, Bool.and_eq_true, decide_eq_true_eq, allRangeBool_eq_true_iff] at h
  obtain ⟨⟨⟨⟨⟨⟨⟨⟨a,b⟩,c⟩,d⟩,e⟩,f⟩,g⟩,j⟩,k⟩ := h
  refine ⟨a,b,c,d,e,f,?_,j,k⟩
  intro i hi bit
  cases bit
  · exact (g i hi).1
  · exact (g i hi).2

def checkPath {B n : Nat} (P : Probe n) (rows size : Nat) (t : Cascade B)
    (γ : Challenge B) (δ : Challenge 2) (c : Scalar) : Bool :=
  let x := fold rows t.src t.shifts γ
  let D := t.digits γ
  let y := fold rows D (t.digitShifts γ) δ
  let leaf := t.leaf γ δ
  let z := leaf.response c
  allRangeBool size (fun k => decide (x k = D 0 k + embed 257 * D 1 k)) &&
  allRangeBool n (fun i => decide ((z i).natAbs ≤ responseLimit δ c)) &&
  allRangeBool size (fun k => decide (P.run z k = leaf.t k + action c rows y leaf.shifts k))

theorem path_iff {B n : Nat} (P : Probe n) (rows size : Nat) (t : Cascade B)
    (γ : Challenge B) (δ : Challenge 2) (c : Scalar) :
    checkPath P rows size t γ δ c = true ↔ verifyPath P rows size t γ δ c := by
  simp only [checkPath, verifyPath, PM.terminal, Small, Bool.and_eq_true, and_assoc,
    allRangeBool_eq_true_iff, decide_eq_true_eq]

def check (s : Statement) (u : Header) (e : Int) (t : Reply s) (rs : List E)
    (γ : Challenge s.B) (δ : Challenge 2) (c : Scalar) : Bool :=
  let a := t.opening rs
  safe s && decide (e.natAbs ≤ 1) && decide (rs.length = s.m) &&
  allRangeBool (H s.Q) (fun i => decide ((t.amount i).natAbs ≤ s.amount)) &&
  allRangeBool s.Q.flat.rows (fun k => decide (commit s.Q t.amount k = combine u.Q0 u.Q1 e k)) &&
  verifyQuadSumcheck (embed (t.amount 0)) t.rounds (s.terminalValue e rs a false)
    (s.terminalValue e rs a true) rs &&
  (List.finRange s.B).all (fun b => allRangeBool s.K.flat.rows (fun k =>
    decide (a.src b k = combine (u.C0 b.val) (u.C1 b.val) e k))) &&
  checkPath (s.probe rs) s.K.flat.rows (s.K.flat.rows+s.B) a γ δ c

theorem sound {s : Statement} {u : Header} {e : Int} {t : Reply s} {rs : List E}
    {γ : Challenge s.B} {δ : Challenge 2} {c : Scalar}
    (ok : check s u e t rs γ δ c == true) : PM.verify s u e t rs γ δ c := by
  simp only [beq_iff_eq, check, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true,
    allRangeBool_eq_true_iff, path_iff] at ok
  obtain ⟨⟨⟨⟨⟨⟨⟨a,b⟩,d⟩,f⟩,g⟩,h⟩,i⟩,j⟩ := ok
  exact ⟨safe_sound a,b,d,f,g,h,fun x => i x (List.mem_finRange x),j⟩

theorem safe_complete {s : Statement} (h : s.Safe) : safe s := by
  simp only [safe, Bool.and_eq_true, decide_eq_true_eq, allRangeBool_eq_true_iff]
  exact ⟨⟨⟨⟨⟨⟨⟨⟨h.rows,h.ties⟩,h.width⟩,h.height⟩,h.positive⟩,h.qpositive⟩,
    fun i hi => ⟨h.linear i hi false,h.linear i hi true⟩⟩,h.lift⟩,h.scalar⟩

theorem check_iff {s : Statement} {u : Header} {e : Int} {t : Reply s} {rs : List E}
    {γ : Challenge s.B} {δ : Challenge 2} {c : Scalar} :
    check s u e t rs γ δ c = true ↔ PM.verify s u e t rs γ δ c := by
  refine ⟨fun h => sound (beq_iff_eq.mpr h),?_⟩
  intro h
  obtain ⟨a,b,d,f,g,h,i,j⟩ := h
  simp only [check, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true,
    allRangeBool_eq_true_iff, path_iff]
  exact ⟨⟨⟨⟨⟨⟨⟨safe_complete a,b⟩,d⟩,f⟩,g⟩,h⟩,fun x _ => i x⟩,j⟩

theorem oneBit_accepts (e : Int) (he : e.natAbs ≤ 1) (r : E)
    (γ : Challenge oneBit.B) (δ : Challenge 2) (c : Scalar) :
    check oneBit oneBitTree.header e (oneBitTree.reply e) [r] γ δ c = true :=
  check_iff.mpr (oneBit_all_challenges e he [r] rfl γ δ c)

end PublicPath

/-- Shared uses the diagonal row of the extended public map to check
the linear column sums. This is the actual V6/V8 map of the bridge. -/
theorem shared_sound {params : GramParams} (g : Shared.Game params) (A J M : Mat)
    (ok : Shared.verify g A J M == true) :
    let α := matOfCols M
    let G := g.G A J
    let Z := Shared.stack (p := params) (g.Z A J α)
    let u := Shared.globalGame g G
    (∀ b, b < g.B →
      AcceptV1 params (g.Y A J b) ∧ AcceptV3 params (g.Z A J α b) ∧
      AcceptV4 params A (g.C A b) α (g.Z A J α b) ∧
      AcceptV5 params J (g.Y A J b) α (g.Z A J α b)) ∧
    AcceptV2 params G ∧
    AcceptPerColV7 (Shared.wide g) g.N g.L g.offset G α Z ∧
    AcceptV8 (Shared.wide g) u.nPub u.O u.U α Z := by
  have h := beq_iff_eq.mp ok
  refine ⟨?_,?_⟩
  · intro b hb
    have t := (allRangeBool_eq_true_iff ..).mp (Bool.and_eq_true_iff.mp h).1 b hb
    obtain ⟨a,_,c,d,e,_⟩ := ((checkPerColPublicIoGramBool_eq_true_iff ..).mp t).1
    exact ⟨a,c,d,e⟩
  · have t := (Bool.and_eq_true_iff.mp h).2
    simp only [Shared.tests, Bool.and_eq_true, allRangeBool_eq_true_iff, decide_eq_true_eq] at t
    exact ⟨fun i j hi hj => t.1.1 i hi j hj, t.1.2, t.2⟩

private theorem sumIp (n m : Nat) (f : Mat) (v : Vec) :
    sumR n (fun i => ip m (f i) v) = ip m (fun j => sumR n (fun i => f i j)) v := by
  induction n with
  | zero =>
    simp only [sumR, ip, Int.zero_mul]
    induction m with
    | zero => rfl
    | succ m ih => rw [sumR, Int.add_zero, ← ih]
  | succ n ih =>
    rw [sumR, ih]
    simp only [ip, sumR, Int.add_mul, sumR_add_ext]

/-- Specialize the extra port to the diagonal of G and move the
offset sum to the left. This recovers the explicit V6 equation. -/
theorem shared_v6 {params : GramParams} (g : Shared.Game params) (A J M : Mat)
    (ok : Shared.verify g A J M == true) :
    let α := matOfCols M
    let G := g.G A J
    let Z := Shared.stack (p := params) (g.Z A J α)
    AcceptPerColV6 (Shared.wide g) g.N g.L g.offset G α Z := by
  intro α G Z j hj
  have port := (shared_sound g A J M ok).2.2.2 g.ports (Nat.lt_succ_self _) j hj
  change ip (Shared.wide g).M (if g.ports = g.ports then fun i => sumR g.N (fun r => g.L r i)
    else g.O g.ports) (Z j) = sumR params.K (fun a =>
      (if g.ports = g.ports then G a a - sumR g.N (g.offset a) else g.U a g.ports) * α a j) at port
  simp only [ite_true, Int.sub_mul, sumR_sub_ext] at port
  have off := sumIp g.N params.K (fun r a => g.offset a r) (fun a => α a j)
  unfold ip at off
  change sumR g.N (fun r => ip (Shared.wide g).M (g.L r) (Z j) +
    sumR params.K (fun a => g.offset a r * α a j)) = sumR params.K (fun a => G a a * α a j)
  rw [sumR_add_ext, sumIp, off, port]
  exact Int.sub_add_cancel _ _

/-! ## What follows from the serialized, pinned check -/

def Canonical (a : Words) (n : Nat) := ∀ i, i < n → atW a i < p

theorem valid_sound (a : Words) (n : Nat) (h : valid a n) : Canonical a n := by
  induction n with
  | zero => intro i hi; omega
  | succ n ih =>
    rw [valid] at h
    split at h <;> rename_i hn
    · intro i hi
      by_cases e : i = n
      · exact e.symm ▸ hn
      · exact ih h i (by omega)
    · contradiction

/-! ## Refinement of the serialized leaf in the tower field

The slots are serialized by increasing power of X. In the three
quadratic extensions the low bit of the power selects the outermost
pair, the high bit the innermost pair. -/

namespace Leaf
open Slot Lean.Grind

def coord (x : E) : Nat → F
  | 0 => x.a.a.a
  | 1 => x.b.a.a
  | 2 => x.a.b.a
  | 3 => x.b.b.a
  | 4 => x.a.a.b
  | 5 => x.b.a.b
  | 6 => x.a.b.b
  | 7 => x.b.b.b
  | _ => 0

def read (a : Words) : E :=
  let x := fun i => Fin.ofNat P60 (atW a i).toNat
  ⟨⟨⟨x 0,x 4⟩,⟨x 2,x 6⟩⟩,⟨⟨x 1,x 5⟩,⟨x 3,x 7⟩⟩⟩

def Rep (a : Words) (n : Nat) (f : Nat → F) : Prop :=
  a.size = n ∧ ∀ i, i < n → (atW a i).toNat = (f i).val

abbrev Has (a : Words) (x : E) := Rep a 8 (coord x)

private theorem slotCases (i : Nat) (h : i < 8) :
    i = 0 ∨ i = 1 ∨ i = 2 ∨ i = 3 ∨ i = 4 ∨ i = 5 ∨ i = 6 ∨ i = 7 := by omega

theorem coord_component (x : E) (i : Nat) (hi : i < 8) :
    componentSlot8 x i = ((coord x i).val : Int) := by
  rcases slotCases i hi with rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl <;> rfl

private theorem has_read {a : Words} (sz : a.size = 8) (c : Canonical a 8) : Has a (read a) := by
  refine ⟨sz,fun i hi => ?_⟩
  have h : (atW a i).toNat < P60 := UInt64.lt_iff_toNat_lt.mp (c i hi)
  have eq : coord (read a) i = Fin.ofNat P60 (atW a i).toNat := by
    rcases slotCases i hi with rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl <;> rfl
  rw [eq]
  exact (Nat.mod_eq_of_lt h).symm

private theorem addF {x y : UInt64} {a b : F} (hx : x.toNat = a.val) (hy : y.toNat = b.val) :
    (add x y).toNat = (a+b).val := by
  rw [add_spec x y (UInt64.lt_iff_toNat_lt.mpr (hx.symm ▸ a.isLt))
    (UInt64.lt_iff_toNat_lt.mpr (hy.symm ▸ b.isLt)), hx, hy, Fin.val_add]

private theorem subF {x y : UInt64} {a b : F} (hx : x.toNat = a.val) (hy : y.toNat = b.val) :
    (sub x y).toNat = (a-b).val := by
  rw [sub_spec x y (UInt64.lt_iff_toNat_lt.mpr (hx.symm ▸ a.isLt))
    (UInt64.lt_iff_toNat_lt.mpr (hy.symm ▸ b.isLt)), hx, hy, Fin.val_sub]
  congr 1
  omega

private theorem mulF {x y : UInt64} {a b : F} (hx : x.toNat = a.val) (hy : y.toNat = b.val) :
    (mul x y).toNat = (a*b).val := by
  rw [mul_spec x y (UInt64.lt_iff_toNat_lt.mpr (hx.symm ▸ a.isLt))
    (UInt64.lt_iff_toNat_lt.mpr (hy.symm ▸ b.isLt)), hx, hy, Fin.val_mul]

private theorem at_eq (a : Words) (i : Nat) (h : i < a.size) : atW a i = a[i] := by
  simp only [atW, Array.get!Internal, Array.getD,dite_eq_left h]
  rfl

private theorem setEq (a : Words) (i j : Nat) (v : UInt64) (h : j < a.size) :
    atW (a.set! i v) j = if i = j then v else atW a j := by
  rw [at_eq _ _ (by simpa [Array.set!] using h), at_eq a j h]
  exact Array.getElem_setIfInBounds h

private theorem constZero (n : Nat) : Rep (Array.replicate n 0) n (fun _ => 0) := by
  refine ⟨Array.size_replicate ..,fun i hi => ?_⟩
  rw [at_eq _ _ (by simpa using hi), Array.getElem_replicate]
  rfl

private theorem coordSub (x y : E) (i : Nat) (hi : i < 8) :
    coord (x-y) i = coord x i - coord y i := by
  simp only [Ring.sub_eq_add_neg]
  rcases slotCases i hi with rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl <;> rfl

private theorem coordAdd (x y : E) (i : Nat) (hi : i < 8) :
    coord (x+y) i = coord x i + coord y i := by
  rcases slotCases i hi with rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl <;> rfl

private theorem addSub {x y : E} {a b : Words} (ha : Has a x) (hb : Has b y) (m : Bool)
    (n : Nat) (hn : n ≤ 8) (v : Words) (sz : v.size = 8)
    (above : ∀ i, n ≤ i → i < 8 → (atW v i).toNat = (coord (if m then x-y else x+y) i).val) :
    Has (plusMinus a b m n v) (if m then x-y else x+y) := by
  induction n generalizing v with
  | zero => exact ⟨sz,fun i hi => above i (Nat.zero_le _) hi⟩
  | succ n ih =>
    rw [plusMinus]
    apply ih (by omega) _ (by simp [Array.set!, sz])
    intro i l hi
    rw [setEq _ _ _ _ (by omega)]
    split
    next eq =>
      subst i
      cases m
      · exact (addF (ha.2 n hi) (hb.2 n hi)).trans (congrArg Fin.val (coordAdd x y n hi).symm)
      · exact (subF (ha.2 n hi) (hb.2 n hi)).trans (congrArg Fin.val (coordSub x y n hi).symm)
    next => exact above i (by omega) hi

private theorem hasPlus {x y : E} {a b : Words} (ha : Has a x) (hb : Has b y) :
    Has (plus a b) (x+y) :=
  addSub ha hb false 8 (by decide) _ (Array.size_replicate ..) (fun _ _ _ => by omega)

private theorem hasMinus {x y : E} {a b : Words} (ha : Has a x) (hb : Has b y) :
    Has (minus a b) (x-y) :=
  addSub ha hb true 8 (by decide) _ (Array.size_replicate ..) (fun _ _ _ => by omega)

private theorem minusOne {x : E} {a : Words} (ha : Has a x) :
    Has (a.set! 0 (sub (atW a 0) 1)) (x-1) := by
  refine ⟨by simp [Array.set!,ha.1], ?_⟩
  intro i hi
  rw [setEq _ _ _ _ (ha.1.symm ▸ hi), coordSub _ _ _ hi]
  split
  next eq =>
    subst i
    exact subF (ha.2 0 hi) rfl
  next ne =>
    have h : coord 1 i = 0 := by
      rcases slotCases i hi with rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl <;> first | contradiction | rfl
    rw [h, show coord x i - 0 = coord x i by grind only]
    exact ha.2 i hi

private def term (x : F) (y : E) (s n i : Nat) : F :=
  if s ≤ i ∧ i < s+n then x * coord y (i-s) else 0

private theorem mac_ok {w : UInt64} {x : F} {y : E} {b a : Words} {f : Nat → F}
    (hw : w.toNat = x.val) (hb : Has b y) (s n : Nat) (hs : s < 8) (hn : n ≤ 8)
    (ha : Rep a 16 f) :
    Rep (mac w b 0 s n a) 16 (fun i => f i + term x y s n i) := by
  induction n generalizing a f with
  | zero =>
    refine ⟨ha.1,fun i hi => ?_⟩
    simp only [mac,term, ha.2 i hi]
    rw [ite_eq_right (by omega), Semiring.add_zero]
  | succ n ih =>
    rw [mac,Nat.zero_add]
    let g := fun i => if s+n = i then f i + x * coord y n else f i
    have h : Rep (a.set! (s+n) (add (atW a (s+n)) (mul w (atW b n)))) 16 g := by
      refine ⟨by simp [Array.set!,ha.1],fun i hi => ?_⟩
      rw [setEq _ _ _ _ (ha.1.symm ▸ hi)]
      unfold g
      split
      next e => subst i; exact addF (ha.2 _ hi) (mulF hw (hb.2 _ hn))
      next => exact ha.2 i hi
    have step := ih (by omega) h
    refine ⟨step.1,fun i hi => ?_⟩
    rw [step.2 i hi]
    simp only [g,term]
    split
    next e =>
      rw [ite_eq_right (by omega),ite_eq_left (by omega),show i-s = n by omega,Semiring.add_zero]
    next => simp only [show (s ≤ i ∧ i < s+n) = (s ≤ i ∧ i < s+(n+1)) by apply propext; omega]


private def convolution (x y : E) : Nat → Nat → F
  | 0, _ => 0
  | n+1, i => term (coord x n) y n 8 i + convolution x y n i

private theorem conv_ok {x y : E} {a b v : Words} {f : Nat → F} (ha : Has a x) (hb : Has b y)
    (n : Nat) (hn : n ≤ 8) (hv : Rep v 16 f) :
    Rep (conv a b 0 0 n v) 16 (fun i => f i + convolution x y n i) := by
  induction n generalizing v f with
  | zero =>
    refine ⟨hv.1,fun i hi => ?_⟩
    simp only [conv, convolution, Semiring.add_zero, hv.2 i hi]
  | succ n ih =>
    rw [conv,Nat.zero_add]
    have h := ih (by omega) (mac_ok (ha.2 n hn) hb n 8 hn (by decide) hv)
    refine ⟨h.1,fun i hi => ?_⟩
    simp only [h.2 i hi, convolution, Semiring.add_assoc]

private theorem product_coeff (x y : E) (i : Nat) (hi : i < 8) :
    convolution x y 8 i + Slot.z * convolution x y 8 (8+i) = coord (x*y) i := by
  let plus2 := fun (u v : E2) => (⟨u.a+v.a,u.b+v.b⟩ : E2)
  let times2 := fun (u v : E2) => (⟨u.a*v.a+z*(u.b*v.b), u.a*v.b+u.b*v.a⟩ : E2)
  let plus4 := fun (u v : E4) => (⟨plus2 u.a v.a,plus2 u.b v.b⟩ : E4)
  let times4 := fun (u v : E4) => (⟨plus2 (times2 u.a v.a) (times2 ⟨0,1⟩ (times2 u.b v.b)),
    plus2 (times2 u.a v.b) (times2 u.b v.a)⟩ : E4)
  have h : x*y = ⟨plus4 (times4 x.a y.a) (times4 ⟨⟨0,0⟩,⟨1,0⟩⟩ (times4 x.b y.b)),
      plus4 (times4 x.a y.b) (times4 x.b y.a)⟩ := rfl
  rw [h]
  rcases slotCases i hi with rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl <;>
    simp [convolution, term, coord, plus4, times4, plus2, times2] <;> grind only


private theorem reduce_ok {x y : E} {a : Words}
    (ha : Rep a 16 (convolution x y 8)) (n : Nat) (v : Words) (sz : v.size+n = 8)
    (prev : ∀ i, i < v.size → (atW v i).toNat = (coord (x*y) i).val) :
    Has (reduceSlot a zeta n v) (x*y) := by
  induction n generalizing v with
  | zero => exact ⟨sz,fun i hi => prev i (by omega)⟩
  | succ n ih =>
    rw [reduceSlot]
    apply ih _ (by rw [Array.size_push]; omega)
    intro i hi
    rw [at_eq _ _ hi, Array.getElem_push]
    split
    next h => rw [← at_eq _ _ h]; exact prev i h
    next h =>
      rw [Array.size_push] at hi
      have e : 7-n = i := by omega
      simp only [e, ← product_coeff _ _ _ (show i < 8 by omega)]
      exact addF (ha.2 i (by omega)) (mulF (show zeta.toNat = z.val by decide) (ha.2 _ (by omega)))

theorem product_ok {x y : E} {a b : Words} (ha : Has a x) (hb : Has b y) :
    Has (product a b) (x*y) := by
  have h := conv_ok ha hb 8 (by decide) (constZero 16)
  simp only [show ∀ t : F, 0+t=t from fun _ => by grind only] at h
  exact reduce_ok h 8 (Array.emptyWithCapacity 8) rfl (fun i hi => (Nat.not_lt_zero _ hi).elim)

def quad (c u v : E) : Quad E := ⟨u,c-u-u-v,v⟩

theorem consistent (c u v : E) : (quad c u v).eval 0 + (quad c u v).eval 1 = c := by
  unfold quad Quad.eval
  grind only

theorem next_ok {a b c r : Words} {x y u t : E}
    (ha : Has a x) (hb : Has b y) (hc : Has c u) (hr : Has r t) :
    Has (nextClaim a b c r) ((quad x y u).eval t) := by
  have h := hasPlus hb (product_ok hr
    (hasPlus (hasMinus (hasMinus ha hb) hb) (product_ok (minusOne hr) hc)))
  rw [show (quad x y u).eval t = y + t * (x-y-y+(t-1)*u) by unfold quad Quad.eval; grind only]
  exact h

private theorem load_size (b : ByteArray) (off n : Nat) (a : Words) :
    (loadWords b n off a).size = a.size + n := by
  induction n generalizing off a with
  | zero => rfl
  | succ n ih => rw [loadWords, ih, Array.size_push]; omega

private theorem loaded {b : ByteArray} {off : Nat} (h : valid (load b off 8) 8) :
    Has (load b off 8) (read (load b off 8)) :=
  has_read (load_size b off 8 _) (valid_sound _ _ h)

private theorem canonPush {a : Words} (h : Canonical a a.size) (x : UInt64) (hx : x < p) :
    Canonical (a.push x) (a.push x).size := by
    intro k hk
    rw [at_eq _ _ hk,Array.getElem_push]
    split
    next l => rw [← at_eq _ _ l]; exact h _ l
    next => exact hx

private theorem point_ok (b : ByteArray) (w : Blake3.W) (n i j : Nat) (a : Words)
    (h : Canonical a a.size) :
    Canonical (samplePoint b w n i j a) (samplePoint b w n i j a).size := by
  induction n generalizing i j a with
  | zero => intro k hk; exact (Nat.not_lt_zero _ hk).elim
  | succ n ih =>
    rw [samplePoint]
    split
    · exact h
    dsimp only
    split
    next hx => exact ih _ _ _ (canonPush h _ hx)
    split
    next hx => exact ih _ _ _ (canonPush h _ hx)
    next => exact ih _ _ _ h


private theorem point {b : ByteArray} (h : (roundPoint b).size = 8) :
    Has (roundPoint b) (read (roundPoint b)) := by
  refine has_read h ?_
  suffices c : Canonical (roundPoint b) (roundPoint b).size by rwa [h] at c
  exact point_ok _ _ _ _ _ _ (fun i hi => (Nat.not_lt_zero i hi).elim)

private theorem same {a b : Words} {x y : E} (ha : Has a x) (hb : Has b y)
    (h : sameSlot a b 8) : x = y := by
  have all (n : Nat) (ok : sameSlot a b n) (i : Nat) (hi : i < n) : atW a i = atW b i := by
    induction n with
    | zero => omega
    | succ n ih =>
      rw [sameSlot] at ok
      split at ok
      next eq =>
        by_cases e : i = n
        · subst i; exact beq_iff_eq.mp eq
        · exact ih ok (by omega)
      next => contradiction
  have eq (i : Nat) (hi : i < 8) : coord x i = coord y i := by
    apply Fin.ext
    rw [← ha.2 _ hi, ← hb.2 _ hi, all 8 h _ hi]
  apply Double.ext <;> apply Double.ext <;> apply Double.ext
  · exact eq 0 (by decide)
  · exact eq 4 (by decide)
  · exact eq 2 (by decide)
  · exact eq 6 (by decide)
  · exact eq 1 (by decide)
  · exact eq 5 (by decide)
  · exact eq 3 (by decide)
  · exact eq 7 (by decide)

/-- Degree-two check with an additive mask at the terminal product.
The polynomial and evaluation live in the bridge's degree-eight field. -/
def Accepts (b : ByteArray) : Nat → Nat → E → Prop
  | 0, pos, c =>
    c = read (load b pos 8) * read (load b (pos+64) 8) + read (load b (pos+128) 8)
  | n+1, pos, c =>
    let q := quad c (read (load b pos 8)) (read (load b (pos+64) 8))
    let r := read (roundPoint (ByteArray.append Blake3.leaf (b.extract 0 (pos+128))))
    q.eval 0 + q.eval 1 = c ∧ Accepts b n (pos+128) (q.eval r)

theorem sound (b : ByteArray) (n pos : Nat) {a : Words} {x : E} (ha : Has a x)
    (ok : sumcheck b n pos a) : Accepts b n pos x := by
  induction n generalizing pos a x with
  | zero =>
    simp only [sumcheck,Bool.and_eq_true] at ok
    obtain ⟨⟨⟨f,g⟩,m⟩,e⟩ := ok
    exact same ha (hasPlus (product_ok (loaded f) (loaded g)) (loaded m)) e
  | succ n ih =>
    simp only [sumcheck] at ok
    split at ok
    next both =>
      obtain ⟨q0,q2⟩ := Bool.and_eq_true_iff.mp both
      split at ok
      next sz =>
        rw [Accepts]
        refine ⟨consistent _ _ _,?_⟩
        exact ih _ (next_ok ha (loaded q0) (loaded q2) (point (beq_iff_eq.mp sz))) ok
      next => contradiction
    next => contradiction

/-! ## Bit-reversed CRT transform -/

open Spliff.PaperProofs

private def act (w : F) (h n start : Nat) (f : Nat → F) (i : Nat) : F :=
  if start ≤ i ∧ i < start+n then f i + f (i+h) * w
  else if start+h ≤ i ∧ i < start+h+n then f (i-h) - f i * w
  else f i

private def Segment (b : Words) (off : Nat) (f : Nat → F) :=
  off+64 ≤ b.size ∧ ∀ i, i < 64 → (atW b (off+i)).toNat = (f i).val

private theorem stage_ok {b : Words} {off : Nat} {f : Nat → F} (s : Segment b off f)
    {w : F} {v : UInt64} (hw : v.toNat = w.val) (h n start : Nat)
    (l : n ≤ h) (u : start+h+n ≤ 64) :
    Segment (butterflies v h n (off+start) b) off (act w h n start f) := by
  induction n generalizing start b f with
  | zero =>
    refine ⟨s.1,fun i hi => ?_⟩
    rw [butterflies,s.2 i hi,act,ite_eq_right (by omega),ite_eq_right (by omega)]
  | succ n ih =>
    let g := act w h 1 start f
    let x := atW b (off+start)
    let y := mul (atW b (off+start+h)) v
    let a := (b.set! (off+start) (add x y)).set! (off+start+h) (sub x y)
    have sg : Segment a off g := by
      have sz := s.1
      refine ⟨by simp [a,Array.set!,sz], fun i hi => ?_⟩
      have hx : x.toNat = (f start).val := s.2 _ (by omega)
      have hy : y.toNat = (f (start+h) * w).val := by
        unfold y
        rw [Nat.add_assoc]
        exact mulF (s.2 _ (by omega)) hw
      unfold a g act
      rw [setEq _ _ _ _ (by simp [Array.set!]; omega), setEq _ _ _ _ (by omega)]
      by_cases e : start = i
      · subst i
        rw [ite_eq_right (by omega),ite_eq_left rfl,ite_eq_left (by omega)]
        exact addF hx hy
      by_cases t : start+h = i
      · subst i
        rw [ite_eq_left (by omega), ite_eq_right (by omega), ite_eq_left (by omega), Nat.add_sub_cancel]
        exact subF hx hy
      rw [ite_eq_right (by omega),ite_eq_right (by omega),ite_eq_right (by omega),ite_eq_right (by omega)]
      exact s.2 _ hi
    have step := ih sg (start+1) (by omega) (by omega)
    rw [butterflies, Nat.add_assoc off start 1]
    refine ⟨step.1,fun i hi => ?_⟩
    rw [step.2 i hi]
    simp only [g,act]
    grind only



private def lane (f : Nat → F) (r : Fin 8) (i : Nat) := f (8*i+r.val)
private theorem lane_act (w : F) (h start : Nat) (f : Nat → F) (r : Fin 8) :
    lane (act w (8*h) (8*h) (8*start) f) r = act w h h start (lane f r) := by
  funext i
  simp only [lane,act]
  have hr := r.isLt
  have b : h ≤ i → 8*i+r.val-8*h = 8*(i-h)+r.val := by omega
  grind only

private def factor (j : Nat) := Fin.ofNat P60 (twiddle j).toNat

private def stages (stride : Nat) (a : Nat → F) : Nat → F :=
  let a := act (factor 1) (stride*4) (stride*4) (stride*0) a
  let a := act (factor 2) (stride*2) (stride*2) (stride*0) a
  let a := act (factor 3) (stride*2) (stride*2) (stride*4) a
  let a := act (factor 4) (stride*1) (stride*1) (stride*0) a
  let a := act (factor 5) (stride*1) (stride*1) (stride*2) a
  let a := act (factor 6) (stride*1) (stride*1) (stride*4) a
  act (factor 7) (stride*1) (stride*1) (stride*6) a

private theorem lanes (a : Nat → F) (r : Fin 8) :
    lane (stages 8 a) r = stages 1 (lane a r) := by
  simp only [stages,lane_act,Nat.one_mul]

private theorem stages_ok {a : Words} {off : Nat} {f : Nat → F} (s : Segment a off f) :
    Segment (transform a off) off (stages 8 f) := by
  have a1 := stage_ok s (show (twiddle 1).toNat = (factor 1).val by decide)
    32 32 0 (by decide) (by decide)
  have a2 := stage_ok a1 (show (twiddle 2).toNat = (factor 2).val by decide)
    16 16 0 (by decide) (by decide)
  have a3 := stage_ok a2 (show (twiddle 3).toNat = (factor 3).val by decide)
    16 16 32 (by decide) (by decide)
  have a4 := stage_ok a3 (show (twiddle 4).toNat = (factor 4).val by decide)
    8 8 0 (by decide) (by decide)
  have a5 := stage_ok a4 (show (twiddle 5).toNat = (factor 5).val by decide)
    8 8 16 (by decide) (by decide)
  have a6 := stage_ok a5 (show (twiddle 6).toNat = (factor 6).val by decide)
    8 8 32 (by decide) (by decide)
  exact stage_ok a6 (show (twiddle 7).toNat = (factor 7).val by decide)
    8 8 48 (by decide) (by decide)


def slotIndex (s : Fin 8) : Fin 8 :=
  ⟨(s.val%2)*4 + ((s.val/2)%2)*2 + s.val/4, by omega⟩

/-- The bit-reversed CRT factors used by Rust's `TWISTS`. -/
theorem omegaSlot_spec : ∀ s : Fin 8,
    (omegaSlot s.val).toNat = (root (slotIndex s)).val := by decide +kernel

private theorem eval_lane (a : Nat → F) (s : Fin 8) :
    stages 1 a s.val = sumFq P60 8 (fun k => root (slotIndex s)^k * a (k%8)) := by
  have h : (s = 0 ∨ s = 1 ∨ s = 2 ∨ s = 3 ∨ s = 4 ∨ s = 5 ∨ s = 6 ∨ s = 7) := by
    omega
  have nt : (3 : Fin 8).val = 3 ∧ (4 : Fin 8).val = 4 ∧ (5 : Fin 8).val = 5 ∧
      (6 : Fin 8).val = 6 ∧ (7 : Fin 8).val = 7 := by decide
  rcases h with rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl <;>
    simp [nt.1,nt.2.1,nt.2.2.1,nt.2.2.2.1,nt.2.2.2.2,stages,act,sumFq]
  · rw [show factor 1 = (root (slotIndex 0)^4) by decide,
        show factor 2 = (root (slotIndex 0)^2) by decide,
        show factor 4 = (root (slotIndex 0)^1) by decide]
    grind only
  · rw [show factor 1 = (root (slotIndex 1)^4) by decide,
        show factor 2 = (root (slotIndex 1)^2) by decide,
        show factor 4 = -(root (slotIndex 1)^1) by decide]
    grind only
  · rw [show factor 1 = (root (slotIndex 2)^4) by decide,
        show factor 2 = -(root (slotIndex 2)^2) by decide,
        show factor 5 = (root (slotIndex 2)^1) by decide]
    grind only
  · rw [show factor 1 = (root (slotIndex 3)^4) by decide,
        show factor 2 = -(root (slotIndex 3)^2) by decide,
        show factor 5 = -(root (slotIndex 3)^1) by decide]
    grind only
  · rw [show factor 1 = -(root (slotIndex 4)^4) by decide,
        show factor 3 = (root (slotIndex 4)^2) by decide,
        show factor 6 = (root (slotIndex 4)^1) by decide]
    grind only
  · rw [show factor 1 = -(root (slotIndex 5)^4) by decide,
        show factor 3 = (root (slotIndex 5)^2) by decide,
        show factor 6 = -(root (slotIndex 5)^1) by decide]
    grind only
  · rw [show factor 1 = -(root (slotIndex 6)^4) by decide,
        show factor 3 = -(root (slotIndex 6)^2) by decide,
        show factor 7 = (root (slotIndex 6)^1) by decide]
    grind only
  · rw [show factor 1 = -(root (slotIndex 7)^4) by decide,
        show factor 3 = -(root (slotIndex 7)^2) by decide,
        show factor 7 = -(root (slotIndex 7)^1) by decide]
    grind only


/-- The three radix-two stages compute the bridge's CRT map. The
degree-eight slots in memory are in bit-reversed order. -/
theorem transform_spec (a : Words) (off : Nat) (f : Rq P60 64)
    (len : off+64 ≤ a.size)
    (enc : ∀ i : Fin 64, (atW a (off+i.val)).toNat = (f i).val)
    (s r : Fin 8) :
    (atW (transform a off) (off+(8*s.val+r.val))).toNat =
      (rqToSlots P60 8 ZETA16 f (slotIndex s) r).val := by
  let g := fun i => f (Fin.ofNat 64 i)
  have seg : Segment a off g := by
    refine ⟨len, fun i hi => ?_⟩
    have e : Fin.ofNat 64 i = ⟨i,hi⟩ := Fin.ext (Nat.mod_eq_of_lt hi)
    unfold g
    rw [e]
    exact enc ⟨i,hi⟩
  have idx : 8*s.val+r.val < 64 := by omega
  rw [(stages_ok seg).2 _ idx]
  change (lane (stages 8 g) r s.val).val = _
  rw [lanes, eval_lane]
  unfold rqToSlots
  dsimp only
  congr 2
  funext k
  congr 1
  unfold lane g
  apply congrArg f
  apply Fin.ext
  change (8*(k%8) + r.val)%64 = (k%8)*8 + r.val
  omega

end Leaf

def centered (x : UInt64) : Int :=
  if x ≤ 2 then x.toNat else (x.toNat : Int) - P60

def challengePoly (c : Words) : PM.Poly := fun i => centered (atW c i.val)

open Spliff.PaperProofs

def IsUnitChallenge (c : Words) : Prop :=
  let f := intToRq P60 64 (challengePoly c)
  let u := invRq P60 3 ZETA16 f
  PM.short (challengePoly c) ∧
  mulRq P60 64 f u = oneRq P60 64 ∧ mulRq P60 64 u f = oneRq P60 64

private theorem shortCoeff_spec {x : UInt64} (h : shortCoeff x) :
    x < p ∧ (centered x).natAbs ≤ 2 := by
  simp only [shortCoeff, Bool.or_eq_true, Bool.and_eq_true, decide_eq_true_eq,
    UInt64.le_iff_toNat_le, UInt64.lt_iff_toNat_lt] at h
  rw [show (2 : UInt64).toNat = 2 from rfl, show (p-2).toNat = 1152921504606846575 from rfl,
    show p.toNat = 1152921504606846577 from rfl] at h
  constructor
  · rw [UInt64.lt_iff_toNat_lt, show p.toNat = 1152921504606846577 from rfl]
    omega
  unfold centered P60
  split <;> rename_i hx <;> simp only [UInt64.le_iff_toNat_le, show (2 : UInt64).toNat = 2 from rfl] at hx
  all_goals omega

private theorem shortVector_spec (a : Words) (n : Nat) (h : shortVector a n) :
    ∀ i, i < n → atW a i < p ∧ (centered (atW a i)).natAbs ≤ 2 := by
  induction n with
  | zero => intro i hi; omega
  | succ n ih =>
    obtain ⟨head,tail⟩ := Bool.and_eq_true_iff.mp h
    intro i hi
    by_cases e : i = n
    · exact e.symm ▸ shortCoeff_spec head
    · exact ih tail i (by omega)

private theorem nonzero_spec (a : Words) (n : Nat) (h : nonzero a n) :
    ∃ i, i < n ∧ atW a i ≠ 0 := by
  induction n with
  | zero => cases h
  | succ n ih =>
    rw [nonzero, Bool.or_eq_true, bne_iff_ne] at h
    rcases h with h | h
    · exact ⟨n,Nat.lt_succ_self _,h⟩
    · obtain ⟨i,hi,ne⟩ := ih h
      exact ⟨i,Nat.lt_succ_of_lt hi,ne⟩

theorem unit_sound (c : Words) (h : shortVector c 64 && nonzero c 64) : IsUnitChallenge c := by
  have sh : PM.short (challengePoly c) :=
    fun i => (shortVector_spec c 64 (Bool.and_eq_true_iff.mp h).1 i.val i.isLt).2
  obtain ⟨i,hi,ne⟩ := nonzero_spec c 64 (Bool.and_eq_true_iff.mp h).2
  have nz : ∃ j, challengePoly c j ≠ 0 := by
    refine ⟨⟨i,hi⟩,?_⟩
    have lt := (shortVector_spec c 64 (Bool.and_eq_true_iff.mp h).1 i hi).1
    change centered (atW c i) ≠ 0
    have l : (atW c i).toNat < P60 := UInt64.lt_iff_toNat_lt.mp lt
    have n : (atW c i).toNat ≠ 0 := fun e => ne (UInt64.toNat_inj.mp e)
    unfold centered
    split <;> omega
  exact ⟨sh,(p60_lyubashevsky_seiler 3 (challengePoly c) nz
    (fun i => Nat.le_trans (sh i) (by decide))).2⟩

/-! ## Rice response bounds in unbounded arithmetic -/

def magnitude (x : UInt64) : Nat := min x.toNat (P60-x.toNat)

def energy (z : Words) : Nat :=
  (z.toList.map fun x => magnitude x * magnitude x).sum

def BoundedCoefficients (z : Words) : Prop :=
  ∀ x ∈ z.toList, x < p ∧ magnitude x ≤ 25 * 2^35

set_option maxHeartbeats 1000000

private theorem riceCode (v : UInt64) (q : Nat) (hq : q ≤ 24) :
    let code := (v &&& (68719476735 : UInt64)) ||| (q.toUInt64 <<< 36)
    let sign := code &&& (1 : UInt64)
    let a := (code >>> 1) + sign
    let coeff := if sign == 0 then a else p-a
    a.toNat ≤ 25*2^35 ∧ coeff < p ∧ magnitude coeff = a.toNat := by
  intro code sign a coeff
  have e : code.toNat = q*2^36 + v.toNat%2^36 := by
    have t : q.toUInt64.toNat = q := by
      change q % 2^64 = q
      exact Nat.mod_eq_of_lt (by omega)
    have h : q <<< 36 < 2^64 := by rw [Nat.shiftLeft_eq]; omega
    unfold code
    rw [UInt64.toNat_or, UInt64.toNat_and, UInt64.toNat_shiftLeft,t]
    change v.toNat &&& (2^36-1) ||| ((q <<< 36) % 2^64) = _
    rw [Nat.and_two_pow_sub_one_eq_mod, Nat.mod_eq_of_lt h,Nat.or_comm,
      ← Nat.shiftLeft_add_eq_or_of_lt (Nat.mod_lt _ (by decide)),Nat.shiftLeft_eq]
  have es : sign.toNat = code.toNat % 2 := by
    unfold sign; rw [UInt64.toNat_and]; exact Nat.and_two_pow_sub_one_eq_mod _ 1
  have ea : a.toNat = code.toNat/2 + sign.toNat := by
    unfold a
    rw [UInt64.toNat_add, UInt64.toNat_shiftRight, Nat.shiftRight_eq_div_pow]
    change (code.toNat/2 + sign.toNat) % 2^64 = _
    omega
  have bound : a.toNat ≤ 25*2^35 := by omega
  have ep : p.toNat = 1152921504606846577 := rfl
  refine ⟨bound,?_⟩
  unfold coeff magnitude P60
  split
  · rw [UInt64.lt_iff_toNat_lt, Nat.min_eq_left (by omega)]
    exact ⟨by omega,rfl⟩
  · rename_i neg
    have ns : sign.toNat ≠ 0 := fun e => neg (beq_iff_eq.mpr (UInt64.toNat_inj.mp e))
    rw [UInt64.lt_iff_toNat_lt, UInt64.toNat_sub_of_le _ _ (UInt64.le_iff_toNat_le.mpr (by omega))]
    omega

private theorem accumulateSquare (lo hi a : UInt64) (hlo : lo.toNat < 2^60)
    (hhi : hi.toNat ≤ 4096*1000000) (ha : a.toNat ≤ 25*2^35) :
    let x := a &&& (1073741823 : UInt64)
    let y := a >>> 30
    let xy : UInt64 := (x*y)*2
    let s : UInt64 := lo + x*x + ((xy &&& (1073741823 : UInt64)) <<< (30 : UInt64))
    let t := hi + y*y + (xy >>> 30) + (s >>> 60)
    let l := s &&& (1152921504606846975 : UInt64)
    l.toNat < 2^60 ∧ t.toNat ≤ hi.toNat + 1000000 ∧
    l.toNat + 2^60*t.toNat = lo.toNat + 2^60*hi.toNat + a.toNat*a.toNat := by
  intro x y xy s t l
  have hx : x.toNat < 1073741824 := by unfold x; rw [lo30]; omega
  have hy : y.toNat < 801 := by unfold y; rw [hi30]; omega
  have xx := Nat.mul_lt_mul_of_lt_of_lt hx hx
  have yy := Nat.mul_lt_mul_of_lt_of_lt hy hy
  have yx := Nat.mul_lt_mul_of_lt_of_lt hx hy
  have exy : xy.toNat = x.toNat*y.toNat*2 := by
    unfold xy
    rw [UInt64.toNat_mul,UInt64.toNat_mul, show (2 : UInt64).toNat = 2 from rfl]
    omega
  have es : s.toNat = lo.toNat + x.toNat*x.toNat + xy.toNat%1073741824*1073741824 := by
    unfold s; rw [UInt64.toNat_add,UInt64.toNat_add,UInt64.toNat_mul,mid30]; omega
  have et : t.toNat = hi.toNat + y.toNat*y.toNat + xy.toNat/1073741824 + s.toNat/2^60 := by
    unfold t
    simp only [UInt64.toNat_add, UInt64.toNat_mul, hi30 xy, hi60 s]
    omega
  have ea : a.toNat = x.toNat + 1073741824*y.toNat := by
    unfold x y; rw [lo30,hi30]; omega
  have square : a.toNat*a.toNat = x.toNat*x.toNat + xy.toNat*1073741824 +
      1152921504606846976*(y.toNat*y.toNat) := by
    rw [ea,exy]; grind only
  unfold l
  rw [lo60]
  omega

private theorem rice_sound (b : ByteArray) (bits n pos : Nat) (lo hi : UInt64) (z : Words)
    (hz : BoundedCoefficients z) (he : energy z = lo.toNat + 2^60*hi.toNat)
    (hlo : lo.toNat < 2^60) (hhi : hi.toNat + n*1000000 ≤ 4096*1000000)
    (result : Words) (ok : rice b bits n pos lo hi z = result) (ne : result.size ≠ 0) :
    BoundedCoefficients result ∧ energy result ≤ 2^85 := by
  have bad (e : (#[] : Words) = result) : False := ne (e ▸ rfl)
  induction n generalizing pos lo hi z with
  | zero =>
    rw [rice] at ok
    split at ok
    · exact (bad ok).elim
    dsimp only at ok
    split at ok
    case isFalse => exact (bad ok).elim
    rename_i final
    have lim := (Bool.and_eq_true_iff.mp final).2
    rw [← ok, he]
    refine ⟨hz,?_⟩
    simp only [Bool.or_eq_true, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq,
      UInt64.lt_iff_toNat_lt, show (33554432 : UInt64).toNat = 33554432 from rfl] at lim
    rcases lim with h | ⟨rfl,rfl⟩
    · omega
    · decide
  | succ n ih =>
    rw [rice] at ok
    split at ok
    · exact (bad ok).elim
    dsimp only at ok
    split at ok
    · exact (bad ok).elim
    rename_i qok
    let v := read64 b (pos/8) >>> (pos%8).toUInt64
    let q := unary 25 (read64 b ((pos+36)/8) >>> ((pos+36)%8).toUInt64)
    have hq : q ≤ 24 := Nat.le_of_not_gt qok
    obtain ⟨ha, hc, hm⟩ := riceCode v q hq
    obtain ⟨low, high, exactStep⟩ := accumulateSquare lo hi _ hlo (by omega) ha
    unfold q v at high hm exactStep
    refine ih _ _ _ _ ?_ ?_ low (by omega) ok
    · intro x h
      rw [Array.toList_push, List.mem_append, List.mem_singleton] at h
      rcases h with h | rfl
      · exact hz x h
      · exact ⟨hc,hm.symm ▸ ha⟩
    · rw [energy, Array.toList_push,List.map_append,List.sum_append]
      simp only [List.map_cons,List.map_nil,List.sum_cons,List.sum_nil,Nat.add_zero,hm]
      rw [← energy,he,exactStep]

theorem response_norm (wire : ByteArray) (accepted : (response wire).size = 4096) :
    BoundedCoefficients (response wire) ∧ energy (response wire) ≤ 2^85 := by
  apply rice_sound (Blake3.pad 8 wire) (8*wire.size) 4096 0 0 0
    (Array.emptyWithCapacity 4096) _ rfl (by decide) (by decide) (response wire) rfl (by rw [accepted]; decide)
  intro x h
  cases h

/-! ## Pinned receipt acceptance -/

def PinnedAcceptance (key : Words) (pin proof : ByteArray) : Prop :=
  let off := digestOffset proof
  let z := response (proof.extract (off+32) proof.size)
  let digest := proof.extract off (off+32)
  let c := unit digest 0
  let msg := terminal key (transformAll 64 z) (imageOf proof) (transform c 0) 168
    (ByteArray.append Blake3.implicitTag pin)
  pin.size = 32 ∧ 136 ≤ proof.size ∧ proof.size ≤ 65536 ∧
  proof.extract 0 7 = ByteArray.mk #[80,77,54,48,86,48,49] ∧
  16 ≤ rounds proof ∧ rounds proof ≤ 23 ∧ off + 32 ≤ proof.size ∧
  pinOf proof = pin ∧ Canonical (load proof 72 8) 8 ∧
  Leaf.Accepts proof (rounds proof) 136 (Leaf.read (load proof 72 8)) ∧
  Canonical (imageOf proof) 1344 ∧ z.size = 4096 ∧ key.size = 59136 ∧ c.size = 64 ∧
  BoundedCoefficients z ∧ energy z ≤ 2^85 ∧ IsUnitChallenge c ∧ Blake3.hash msg = digest

private theorem guardPass {a b : Bool} (h : (if a then b else false) = true) :
    a = true ∧ b = true := by cases a <;> simp_all

private theorem guardReject {a b : Bool} (h : (if a then false else b) = true) :
    ¬ a = true ∧ b = true := by cases a <;> simp_all

private theorem eqBytes {a b : ByteArray} (h : ByteArray.beq a b) : a = b := beq_iff_eq.mp h

theorem verifyWithKey_sound {key : Words} {pin proof : ByteArray} (h : verifyWithKey key pin proof == true) :
    PinnedAcceptance key pin proof := by
  have ok := beq_iff_eq.mp h
  unfold verifyWithKey at ok
  obtain ⟨len,h₁⟩ := guardReject ok
  obtain ⟨hdr,h₂⟩ := guardPass h₁
  obtain ⟨digest,h₃⟩ := guardPass h₂
  obtain ⟨leaf,terminalCheck⟩ := guardPass h₃
  simp only [Bool.or_eq_true, bne_iff_ne, decide_eq_true_eq, not_or, Decidable.not_not, Nat.not_lt] at len
  simp only [headerOK, Bool.and_eq_true, decide_eq_true_eq] at hdr
  obtain ⟨⟨⟨magic,lo⟩,hi⟩,size⟩ := hdr
  obtain ⟨v,q⟩ := Bool.and_eq_true_iff.mp leaf
  unfold terminalOK at terminalCheck
  obtain ⟨image,openOK⟩ := Bool.and_eq_true_iff.mp terminalCheck
  unfold opening at openOK
  obtain ⟨sizes,finalCheck⟩ := guardPass openOK
  obtain ⟨c,challenge⟩ := guardReject finalCheck
  obtain ⟨u,hashOK⟩ := guardPass challenge
  obtain ⟨z,k⟩ := Bool.and_eq_true_iff.mp sizes
  obtain ⟨bounds,norm⟩ := response_norm _ (beq_iff_eq.mp z)
  exact ⟨len.1.1,len.1.2,len.2,eqBytes magic,lo,hi,size,eqBytes digest,
    valid_sound _ _ v,Leaf.sound _ _ _ (Leaf.loaded v) q,
    valid_sound _ _ image,beq_iff_eq.mp z,beq_iff_eq.mp k,
    Decidable.not_not.mp (fun ne => c (bne_iff_ne.mpr ne)),bounds,norm,unit_sound _ u,eqBytes hashOK⟩

theorem sinterVerifyPm60_sound {pin proof : ByteArray} (h : sinterVerifyPm60 pin proof == true) :
    PinnedAcceptance (terminalKey Blake3.keyTag) pin proof :=
  verifyWithKey_sound h

/-! ## `SPLF60\x02\x00` Direct 1-Column Byte-Receipt Verifier & Refinement Theorems

The executable checker handles ordinary unlinked direct receipts with supplied
terminal rows and targets. The caller binds the key and statement digests and
derives the rows, targets and round count from the relation. The parser allows
up to 30 rounds and the challenge sampler has fuel for 16 XOF blocks per draw.
The refinement theorems link the executable `UInt64` checker to the
tower field `Slot.E = F_{P60^8}`, CRT ring `R_60`, Lyubashevsky–Seiler challenge units,
and unbounded integer Rice + carry-hint norm bounds.
-/

namespace Splf60V2

open SingleRingZeroBridge Spliff.PaperProofs

def splf60Magic : ByteArray := ByteArray.mk #[83, 80, 76, 70, 54, 48, 2, 0]

/-- Replay uses zero. A direct or folded receipt stores the column count plus one. -/
def decodeColumns (mode : Nat) : Option Nat :=
  if mode == 0 then some 0
  else if mode == 2 || mode == 4 || mode == 6 then some (mode - 1)
  else none

theorem decodeColumns_spec (mode columns : Nat) :
    decodeColumns mode = some columns ↔
      (mode = 0 ∧ columns = 0) ∨
      (mode = columns + 1 ∧ (columns = 1 ∨ columns = 3 ∨ columns = 5)) := by
  unfold decodeColumns
  split
  · simp_all <;> omega
  · split <;> simp_all <;> omega

/-- Header classification used by `VerifierKey::masks_transcript`. Full verification
also checks the profile, statement, transcript domain and opening. -/
def masksTranscript (proof : ByteArray) : Bool :=
  proof.size ≥ 74 && ByteArray.beq (proof.extract 0 8) splf60Magic &&
    (decodeColumns (proof.get! 73).toNat).getD 0 != 0

def directSizeLimit (tables : Nat) : Nat :=
  if tables == 1 then 42000 else 52000

/-- Profile names accepted by `spliff verify --profile`. -/
def profileName : Nat → Option String
  | 1 => some "compact"
  | 2 => some "zero-abort"
  | 3 => some "stat-lhl"
  | 4 => some "stat-lhl-72"
  | 5 => some "co-spliff"
  | _ => none

/-- Tag 5 requires an explicit profile and a single direct table.
The mode byte for a B4 fold is 6, independent of the profile byte. -/
def matchesProfile (required : Option String) (tag mode tables bytes : Nat) : Bool :=
  match profileName tag with
  | none => false
  | some name =>
    if tag == 5 then required == some name && mode == 2 && tables == 1 && bytes < 112000
    else (required.isNone || required == some name) &&
      (mode != 2 || bytes < directSizeLimit tables)

#guard matchesProfile none 1 2 1 41999
#guard !(matchesProfile none 1 2 1 42000)
#guard matchesProfile (some "stat-lhl-72") 4 6 1 42000
#guard !(matchesProfile none 5 2 1 41999)
#guard matchesProfile (some "co-spliff") 5 2 1 111999
#guard !(matchesProfile (some "co-spliff") 5 2 1 112000)
#guard !(matchesProfile (some "co-spliff") 5 4 1 41999)

def inv2 : UInt64 := 576460752303423289
def inv8 : UInt64 := 1008806316530990755

def invTwiddle (i : Nat) : UInt64 :=
  if i == 1 then 280660011575604363 else if i == 2 then 570754964788424124
  else if i == 3 then 1001583868833120419 else if i == 4 then 1085536753778433387
  else if i == 5 then 716817986207522013 else if i == 6 then 1016381966542316731
  else 997840297970998758

def profileRank (tag : Nat) : Nat :=
  if tag == 1 then 22 else if tag == 2 then 24 else 26

def profileSecretRings (tag : Nat) : Nat :=
  if tag == 1 then 24 else if tag == 2 then 26 else if tag == 5 then 109 else 78

/-- The statistical profiles include the twelve tie masks in their salt.
The other profiles reserve them separately. Zero rounds consume no Libra pads. -/
def bankWidth (tag rounds : Nat) : Nat :=
  profileSecretRings tag + (if tag == 3 || tag == 4 then 0 else 12) +
    (if rounds == 0 then 0 else rounds + 1)

def profileRiceK (tag : Nat) : Nat :=
  if tag == 1 then 24 else if tag == 2 then 25 else if tag == 5 then 30 else 26

def receiptRiceK (tag columns : Nat) : Nat :=
  if columns == 3 || columns == 5 then 26 else profileRiceK tag

def profileMaxOp (tag : Nat) : Nat :=
  if tag == 1 then 80 else if tag == 5 then 24 else 160

def read16 (b : ByteArray) (i : Nat) : Nat :=
  (b.get! i).toNat ||| ((b.get! (i + 1)).toNat <<< 8)

def read48 (b : ByteArray) (i : Nat) : UInt64 :=
  (read32 b i).toUInt64 ||| ((read16 b (i + 4)).toUInt64 <<< 32)

/-! ### Keyed BLAKE3 & Framed `SPLIFF-PM60-V2` Transcript (`transcript.rs`) -/

def keyWords (k : ByteArray) : Blake3.W :=
  #[read32 k 0, read32 k 4, read32 k 8, read32 k 12,
    read32 k 16, read32 k 20, read32 k 24, read32 k 28]

def chunkKeyed (cv0 : Blake3.W) (b : ByteArray) (index last root counter : Nat) :
    Nat → Nat → Blake3.W → Blake3.W
  | 0, pos, cv =>
    let flags := (if pos == index * 1024 then 3 else 2) + 16
    Blake3.compress cv (Blake3.block b pos) (if root == 0 then index else counter) (last - pos)
      (flags + root)
  | n + 1, pos, cv =>
    let flags := (if pos == index * 1024 then 1 else 0) + 16
    chunkKeyed cv0 b index last root counter n (pos + 64)
      (Blake3.compress cv (Blake3.block b pos) index 64 flags)

def treeKeyed (cv0 : Blake3.W) (b : ByteArray) (counter : Nat) :
    Nat → Nat → Nat → Nat → Blake3.W
  | 0, first, last, root =>
    let start := first * 1024
    chunkKeyed cv0 b first last root counter ((last - start - 1) / 64) start cv0
  | n + 1, first, last, root =>
    let mid := first + Blake3.pow2 n
    if last ≤ mid * 1024 then treeKeyed cv0 b counter n first last root
    else
      let left := treeKeyed cv0 b 0 n first (mid * 1024) 0
      let right := treeKeyed cv0 b 0 n mid last 0
      Blake3.compress cv0 (Blake3.parent left right) counter 64 (root + 4 + 16)

/-- Keyed BLAKE3 digest (`blake3::Hasher::new_keyed(key).update(msg).finalize()`, up to 256 KiB). -/
def hashKeyed (key msg : ByteArray) : ByteArray :=
  Blake3.output (treeKeyed (keyWords key) (Blake3.pad 64 msg) 0 8 0 msg.size 8) 8
    (ByteArray.emptyWithCapacity 32)

/-- Single-block keyed BLAKE3 XOF on empty message (`blake3::Hasher::new_keyed(seed).finalize_xof()`). -/
def xofKeyedEmpty (seed : ByteArray) (counter : Nat) : Blake3.W :=
  Blake3.compress (keyWords seed) (Array.replicate 16 0) counter 0 27

def beginDomain : ByteArray := "spliff/pm60/begin/v2............".toUTF8
def nonceDomain : ByteArray := "spliff/pm60/nonce/v2............".toUTF8
def cascadeDomain : ByteArray := "spliff/pm60/cascade/v2..........".toUTF8
def transcriptHeader : ByteArray := "SPLIFF-PM60-V2".toUTF8

structure TranscriptV2 where
  key : ByteArray
  buf : ByteArray

def TranscriptV2.new (domain vkDigest : ByteArray) : TranscriptV2 :=
  ⟨domain, ByteArray.append transcriptHeader vkDigest⟩

def TranscriptV2.cascade : TranscriptV2 :=
  TranscriptV2.new cascadeDomain (ByteArray.mk (Array.replicate 32 0))

def TranscriptV2.frame (tr : TranscriptV2) (kind : UInt8) (label : ByteArray) (n : Nat) :
    TranscriptV2 :=
  let b := tr.buf.push kind
  let b := put64 b label.size.toUInt64
  let b := ByteArray.append b label
  let b := put64 b n.toUInt64
  ⟨tr.key, b⟩

def TranscriptV2.absorbBytes (tr : TranscriptV2) (label data : ByteArray) : TranscriptV2 :=
  let tr := tr.frame 1 label data.size
  ⟨tr.key, ByteArray.append tr.buf data⟩

def TranscriptV2.absorbU64 (tr : TranscriptV2) (v : UInt64) : TranscriptV2 :=
  let tr := tr.frame 2 ByteArray.empty 8
  ⟨tr.key, put64 tr.buf v⟩

def TranscriptV2.absorbSlot8 (tr : TranscriptV2) (s : Words) : TranscriptV2 :=
  let tr := tr.frame 3 ByteArray.empty 64
  ⟨tr.key, writeWords s 8 0 tr.buf⟩

def TranscriptV2.absorbE4 (tr : TranscriptV2) (e : Words) : TranscriptV2 :=
  let tr := tr.frame 7 ByteArray.empty 32
  ⟨tr.key, writeWords e 4 0 tr.buf⟩

def TranscriptV2.absorbRings (tr : TranscriptV2) (label : ByteArray) (rings : Words) :
    TranscriptV2 :=
  let tr := tr.frame 4 label (rings.size * 8)
  ⟨tr.key, writeWords rings rings.size 0 tr.buf⟩

def TranscriptV2.squeezeDigest (tr : TranscriptV2) (tag : ByteArray) : ByteArray × TranscriptV2 :=
  let tr1 := tr.frame 5 tag 32
  let d := hashKeyed tr1.key tr1.buf
  let tr2 := tr1.frame 6 ByteArray.empty 32
  (d, ⟨tr2.key, ByteArray.append tr2.buf d⟩)

def scanXofBlock (w : Blake3.W) : Nat → Words → Words
  | 0, acc => acc
  | k + 1, acc =>
    if acc.size == 8 then acc
    else
      let v := candidate w (7 - k)
      scanXofBlock w k (if v < p then acc.push v else acc)

def drawSlot8Aux (seed : ByteArray) : Nat → Nat → Words → Words
  | 0, _, acc => acc
  | fuel + 1, ctr, acc =>
    if acc.size == 8 then acc
    else drawSlot8Aux seed fuel (ctr + 1) (scanXofBlock (xofKeyedEmpty seed ctr) 8 acc)

def TranscriptV2.drawSlot8 (tr : TranscriptV2) (tag : ByteArray) : Words × TranscriptV2 :=
  let (seed, tr') := tr.squeezeDigest tag
  (drawSlot8Aux seed 16 0 (Array.emptyWithCapacity 8), tr')

/-! ### Wire Parsing (`crates/spliff-core/src/wire.rs`) -/

structure TableSummaryV2 where
  tableIdx : Nat
  activeRows : UInt64
  numPanels : UInt32
  packRows : Nat
  stage1Digest : ByteArray
  deriving Inhabited

structure ParsedSplf60V2 where
  vkDigest : ByteArray
  statementDigest : ByteArray
  profileTag : Nat
  columns : Nat
  tables : Array TableSummaryV2
  rootCommitment : Words
  sumcheckRounds : Array (Words × Words)
  cascadeCount : Nat
  linearTieRings : Words
  schnorrDigest : ByteArray
  riceResponse : ByteArray

def unpackFieldPairs (b : ByteArray) : Nat → Nat → Words → Option Words
  | 0, _, acc => some acc
  | n + 1, off, acc =>
    let x0 := read64 b off &&& (1152921504606846975 : UInt64)
    let x1 := read64 b (off + 7) >>> 4
    if x0 < p && x1 < p then unpackFieldPairs b n (off + 15) ((acc.push x0).push x1)
    else none

def unpackRootGroups (b : ByteArray) : Nat → Nat → Words → Words
  | 0, _, acc => acc
  | n + 1, off, acc =>
    let mask : UInt64 := (4398046511103 : UInt64) -- (1 << 42) - 1
    let v0 := read48 b off &&& mask
    let v1 := (read48 b (off + 5) >>> 2) &&& mask
    let v2 := (read48 b (off + 10) >>> 4) &&& mask
    let v3 := (read48 b (off + 15) >>> 6) &&& mask
    unpackRootGroups b n (off + 21) ((((acc.push v0).push v1).push v2).push v3)

def parseTablesV2 (b : ByteArray) : Nat → Nat → Nat → Array TableSummaryV2 →
    Option (Array TableSummaryV2)
  | 0, _, _, acc => some acc
  | n + 1, idx, off, acc =>
    let tidx := read16 b off
    let active := read64 b (off + 2)
    let panels := read32 b (off + 10)
    let pack := read16 b (off + 14)
    if tidx == idx && pack != 0 then
      let dig := b.extract (off + 16) (off + 48)
      parseTablesV2 b n (idx + 1) (off + 48) (acc.push ⟨tidx, active, panels, pack, dig⟩)
    else none

def parseSumcheckPairsV2 (b : ByteArray) : Nat → Nat → Array (Words × Words) →
    Option (Array (Words × Words))
  | 0, _, acc => some acc
  | n + 1, off, acc =>
    match unpackFieldPairs b 4 off (Array.emptyWithCapacity 8),
          unpackFieldPairs b 4 (off + 60) (Array.emptyWithCapacity 8) with
    | some a, some c => parseSumcheckPairsV2 b n (off + 120) (acc.push (a, c))
    | _, _ => none

/-- Ordinary direct wire framing with no link prefix and at most 30 matrix rounds.
The three-party profile has its own opt-in Rust parser. -/
def parseSplf60V2 (proof : ByteArray) : Option ParsedSplf60V2 := do
  guard (76 ≤ proof.size)
  guard (ByteArray.beq (proof.extract 0 8) splf60Magic)
  let vkDigest := proof.extract 8 40
  let statementDigest := proof.extract 40 72
  let profileTag := (proof.get! 72).toNat
  guard (1 ≤ profileTag && profileTag ≤ 4)
  let mode := (proof.get! 73).toNat
  guard (decodeColumns mode == some 1)
  let nTables := read16 proof 74
  guard (1 ≤ nTables && proof.size < directSizeLimit nTables && 76 + 48 * nTables ≤ proof.size)
  let tables ← parseTablesV2 proof nTables 0 76 (Array.emptyWithCapacity nTables)
  let rank := profileRank profileTag
  let off1 := 76 + 48 * nTables
  let rootBytes := rank * 336
  guard (off1 + rootBytes + 2 ≤ proof.size)
  let rootCommitment := unpackRootGroups proof (rank * 16) off1 (Array.emptyWithCapacity (rank * 64))
  let off2 := off1 + rootBytes
  let nPairs := read16 proof off2
  -- `nPairs = rounds + 1`, so `0 ≤ rounds ≤ 30` iff `1 ≤ nPairs ∧ nPairs ≤ 31`.
  guard (1 ≤ nPairs && nPairs ≤ 31 && off2 + 2 + 120 * nPairs + 2 ≤ proof.size)
  let sumcheckRounds ← parseSumcheckPairsV2 proof nPairs (off2 + 2) (Array.emptyWithCapacity nPairs)
  let off3 := off2 + 2 + 120 * nPairs
  let nCascade := read16 proof off3
  guard (nCascade == 0)
  let off4 := off3 + 2
  guard (off4 + 1440 + 36 ≤ proof.size)
  let linearTieRings ← unpackFieldPairs proof 96 off4 (Array.emptyWithCapacity 192)
  let off5 := off4 + 1440
  let schnorrDigest := proof.extract off5 (off5 + 32)
  let riceLen := (read32 proof (off5 + 32)).toNat
  guard (off5 + 36 + riceLen == proof.size)
  let riceResponse := proof.extract (off5 + 36) proof.size
  return ⟨vkDigest, statementDigest, profileTag, 1, tables, rootCommitment, sumcheckRounds,
    nCascade, linearTieRings, schnorrDigest, riceResponse⟩

/-! ### Evaluation-Form Quadratic Sumcheck (`sumcheck.rs`) & Tower-Field Refinement -/

def scaleSlotAux (a : Words) (k : UInt64) : Nat → Words → Words
  | 0, v => v
  | i + 1, v => scaleSlotAux a k i (v.set! i (mul (atW a i) k))

def scaleSlot (a : Words) (k : UInt64) : Words :=
  scaleSlotAux a k 8 (Array.replicate 8 0)

/-- Evaluation-form quadratic sumcheck fold matching `sumcheck.rs::next`. -/
def nextEval (claim zero two x : Words) : Words :=
  let one := minus claim zero
  let second := scaleSlot (plus (minus (minus two one) one) zero) inv2
  let xm := x.set! 0 (sub (atW x 0) 1)
  plus zero (product x (plus (minus one zero) (product xm second)))

def absorbTablesV2 (tr : TranscriptV2) (tables : Array TableSummaryV2) : Nat → TranscriptV2
  | 0 => tr
  | n + 1 =>
    let tr' := absorbTablesV2 tr tables n
    let t := tables[n]!
    let tr' := tr'.absorbU64 t.tableIdx.toUInt64
    let tr' := tr'.absorbU64 t.activeRows
    let tr' := tr'.absorbU64 t.numPanels.toUInt64
    let tr' := tr'.absorbU64 t.packRows.toUInt64
    tr'.absorbBytes "stage1".toUTF8 t.stage1Digest

/-- Exact replica of `terminal.rs::begin`. -/
def beginTranscriptV2 (p : ParsedSplf60V2) : TranscriptV2 :=
  let tr := TranscriptV2.new beginDomain p.vkDigest
  let tr := tr.absorbBytes "profile".toUTF8
    (ByteArray.mk #[p.profileTag.toUInt8, p.columns.toUInt8])
  let tr := tr.absorbBytes "statement".toUTF8 p.statementDigest
  let tr := tr.absorbU64 p.tables.size.toUInt64
  let tr := absorbTablesV2 tr p.tables p.tables.size
  tr.absorbRings "root".toUTF8 p.rootCommitment

def drawProjectMixes (tr : TranscriptV2) : Nat → Option TranscriptV2
  | 0 => some tr
  | n + 1 =>
    let (m, tr') := tr.drawSlot8 "project".toUTF8
    if m.size == 8 then drawProjectMixes tr' n else none

def runSumcheckV2 (rounds : Array (Words × Words)) :
    Nat → Nat → Words → TranscriptV2 → Option (Words × TranscriptV2)
  | 0, _, claim, tr => some (claim, tr)
  | n + 1, idx, claim, tr =>
    let pair := rounds[idx]!
    let tr1 := (tr.absorbSlot8 pair.1).absorbSlot8 pair.2
    let (x, tr2) := tr1.drawSlot8 "quadratic".toUTF8
    if x.size == 8 then runSumcheckV2 rounds n (idx + 1) (nextEval claim pair.1 pair.2 x) tr2
    else none

/-! ### `R_60` Inverse CRT, Root Expansion, Ties, Lift, Operator Bound, Hints, Rice -/

def invButterflies (w : UInt64) (half : Nat) : Nat → Nat → Words → Words
  | 0, _, a => a
  | n + 1, i, a =>
    let u := atW a i
    let v := atW a (i + half)
    invButterflies w half n (i + 1) ((a.set! i (add u v)).set! (i + half) (mul (sub u v) w))

def scaleRing (a : Words) (off : Nat) (k : UInt64) : Nat → Words → Words
  | 0, v => v
  | n + 1, v => scaleRing a off k n (v.set! (off + n) (mul (atW v (off + n)) k))

def invTransform (a : Words) (off : Nat) : Words :=
  let a := invButterflies (invTwiddle 4) 8 8 off a
  let a := invButterflies (invTwiddle 5) 8 8 (off + 16) a
  let a := invButterflies (invTwiddle 6) 8 8 (off + 32) a
  let a := invButterflies (invTwiddle 7) 8 8 (off + 48) a
  let a := invButterflies (invTwiddle 2) 16 16 off a
  let a := invButterflies (invTwiddle 3) 16 16 (off + 32) a
  let a := invButterflies (invTwiddle 1) 32 32 off a
  scaleRing a off inv8 64 a

def shiftLeftRing (src : Words) (off : Nat) : Nat → Words → Words
  | 0, acc => acc
  | n + 1, acc => shiftLeftRing src off n (acc.push (atW src (off + (63 - n)) <<< 18))

def expandRootRing (roots : Words) (r : Nat) : Words :=
  transform (shiftLeftRing roots (r * 64) 64 (Array.emptyWithCapacity 64)) 0

def expandRootsAll (roots : Words) : Nat → Nat → Words → Words
  | 0, _, acc => acc
  | n + 1, r, acc => expandRootsAll roots n (r + 1) (acc ++ expandRootRing roots r)

def tieSum8Aux (ties : Words) (off : Nat) : Nat → UInt64 → UInt64
  | 0, acc => acc
  | s + 1, acc => tieSum8Aux ties off s (add acc (atW ties (off + 8 * s)))

def checkConstantsV2 (ties rhs : Words) : Bool :=
  rhs.size == 3 &&
  valid rhs 3 &&
  tieSum8Aux ties 0 8 0 == mul 8 (atW rhs 0) &&
  tieSum8Aux ties 64 8 0 == mul 8 (atW rhs 1) &&
  tieSum8Aux ties 128 8 0 == mul 8 (atW rhs 2)

/-- Mod-4 residue label for coordinate `i < 64` from the 32-byte Schnorr digest (`codec.rs::mod4_label`). -/
def mod4Label (digest : ByteArray) (i : Nat) : Int :=
  (((digest.get! (i / 4)).toNat >>> (2 * (i % 4))) % 4 : Nat)

def unpackLiftAux (digest liftBytes : ByteArray) : Nat → Nat → Array Int → Option (Array Int)
  | 0, _, acc => some acc
  | n + 1, i, acc =>
    let lbl := mod4Label digest i
    let h := ((liftBytes.get! (i / 2)).toNat >>> (4 * (i % 2))) % 16
    let signedH : Int := if h ≥ 8 then (h : Int) - 16 else (h : Int)
    let v : Int := lbl + 4 * signedH
    if v == -32 then none
    else unpackLiftAux digest liftBytes n (i + 1) (acc.push v)

/-- Unpack 32-byte uniform 4-bit signed mod-4 lift (`codec.rs::unpack_lift`). -/
def unpackLiftV2 (digest bytes : ByteArray) : Option (Array Int × ByteArray) :=
  if bytes.size < 32 then none
  else
    let liftBytes := bytes.extract 0 32
    let rest := bytes.extract 32 bytes.size
    match unpackLiftAux digest liftBytes 64 0 (Array.emptyWithCapacity 64) with
    | none => none
    | some c => some (c, rest)

/-- Q30 quarter-cosine table matching `crates/spliff-verify/src/terminal/operator.rs`. -/
def quarterCos : Array Int := #[
  1073741824, 1072448455, 1068571464, 1062120190, 1053110176, 1041563127, 1027506862, 1010975242,
  992008094, 970651112, 946955747, 920979082, 892783698, 862437520, 830013654, 795590213,
  759250125, 721080937, 681174602, 639627258, 596538995, 552013618, 506158392, 459083786,
  410903207, 361732726, 311690799, 260897982, 209476638, 157550647, 105245103, 52686014, 0
]

def cosQ30 (idx : Nat) : Int :=
  let m := idx % 128
  let j := m % 64
  let v := if j > 32 then -quarterCos[64 - j]! else quarterCos[j]!
  if m ≥ 64 then -v else v

def dftFreqAux (c : Array Int) (k : Nat) : Nat → Int → Int → Int × Int
  | 0, re, im => (re, im)
  | n + 1, re, im =>
    let v := c[n]!
    dftFreqAux c k n (re + v * cosQ30 (k * n)) (im + v * cosQ30 (k * n + 32))

def checkOpFreqs (c : Array Int) (limit : Int) : Nat → Bool
  | 0 => true
  | n + 1 =>
    let k := 2 * n + 1
    let (re, im) := dftFreqAux c k 64 0 0
    if re * re + im * im > limit then false
    else checkOpFreqs c limit n

/-- Exact Q30 direct operator norm bound matching `terminal/operator.rs::direct`. -/
def operatorBoundDirectV2 (c : Array Int) (maxOp : Nat) : Bool :=
  if c.size != 64 then false
  else
    let margin : Int := (c.toList.map fun v => (v.natAbs : Int)).sum
    let adj : Int := (maxOp : Int) * (2 ^ 30 : Int) - margin
    if adj < 0 then false
    else checkOpFreqs c (adj * adj) 32

def splitHintV2 (bytes : ByteArray) (rank : Nat) : Option (ByteArray × ByteArray) :=
  let n := rank * 8
  if rank > 26 || n + 2 > bytes.size then none
  else
    let count := read16 bytes n
    if count > rank * 64 || n + 2 + count * 2 > bytes.size then none
    else
      let stop := n + 2 + count * 2
      some (bytes.extract 0 stop, bytes.extract stop bytes.size)

def highBitsV2 (x : UInt64) (drop : Nat) : UInt64 :=
  let half : UInt64 := (1 : UInt64) <<< (drop - 1).toUInt64
  let mask : UInt64 := ((1 : UInt64) <<< (60 - drop).toUInt64) - 1
  ((x + half) >>> drop.toUInt64) &&& mask

/-- Compress one canonical slot-domain ring to 64 coefficient-order 42-bit indices. -/
def compressRootRing (slots : Words) : Words :=
  (invTransform slots 0).map fun x => highBitsV2 x 18

def centered60 (x : UInt64) : Int :=
  if x.toNat > P60 / 2 then (x.toNat : Int) - P60 else (x.toNat : Int)

def adjacentV2 (x h : UInt64) (drop : Nat) : Int :=
  if centered60 (sub x (h <<< drop.toUInt64)) ≥ 0 then 1 else -1

def useHintLoop (base : Words) (hint : ByteArray) (rank drop excStart excEnd : Nat) :
    Nat → Nat → Nat → Words → Nat → Option (Words × Nat)
  | 0, _, excPos, out, norm =>
    if excPos == excEnd then some (out, norm) else none
  | n + 1, i, excPos, out, norm =>
    let x := atW base i
    let h := highBitsV2 x drop
    let bit := ((hint.get! (i / 8)).toNat >>> (i % 8)) % 2
    let adj := adjacentV2 x h drop
    let (d, nextExc, ok) :=
      if excPos < excEnd then
        let entry := read16 hint excPos
        if entry % 2048 == i then
          let rawD := entry >>> 11
          let signedD : Int := if rawD ≥ 16 then (rawD : Int) - 32 else (rawD : Int)
          (signedD, excPos + 2, bit == 0 && signedD != 0 && signedD != adj)
        else ((bit : Int) * adj, excPos, true)
      else ((bit : Int) * adj, excPos, true)
    let bins : Int := (2 ^ (60 - drop) : Nat)
    -- A signed five-bit delta must be the centered representative even for tiny bins.
    if !ok || x ≥ p || (bins < 32 && (d + bins / 2) % bins - bins / 2 != d) then none
    else
      let wNat : Nat := (((h.toNat : Int) + d) % bins + bins).toNat % (2 ^ (60 - drop))
      let w : UInt64 := wNat.toUInt64
      let z := centered60 (sub (canon (w <<< drop.toUInt64)) x)
      let norm' := norm + z.natAbs * z.natAbs
      if norm' ≥ 2^128 then none
      else useHintLoop base hint rank drop excStart excEnd n (i + 1) nextExc (out.push w) norm'

def useHintV2 (base : Words) (hint : ByteArray) (rank drop : Nat) : Option (Words × Nat) :=
  let n := rank * 8
  if rank > 26 || drop == 0 || drop > 60 || base.size != rank * 64 || n + 2 > hint.size then none
  else
    let count := read16 hint n
    if count > rank * 64 || n + 2 + count * 2 != hint.size then none
    else
      useHintLoop base hint rank drop (n + 2) hint.size (rank * 64) 0 (n + 2)
        (Array.emptyWithCapacity (rank * 64)) 0

/-- Exact ZigZag + `k`-bit remainder + bounded unary (`q ≤ 24`) Rice decoder matching
    `codec.rs::rice_unpack_with_norm`. -/
def riceLoopV2 (b : ByteArray) (bits k maxAbs maxNorm : Nat) :
    Nat → Nat → Array Int → Nat → Option (Array Int × Nat)
  | 0, pos, acc, norm =>
    if pos > bits || bits - pos ≥ 8 then none
    else
      let padded :=
        if pos % 8 == 0 then pos == bits
        else ((b.get! (pos / 8)).toNat >>> (pos % 8)) == 0
      if padded && norm ≤ maxNorm then some (acc, norm) else none
  | n + 1, pos, acc, norm =>
    if pos + k + 1 > bits then none
    else
      let lowMask : UInt64 := ((1 : UInt64) <<< k.toUInt64) - 1
      -- An unaligned 63-bit remainder can straddle nine bytes.
      let skip := pos % 8
      let word := read64 b (pos / 8) >>> skip.toUInt64
      let extra := if skip + k ≤ 64 then 0
        else (b.get! (pos / 8 + 8)).toUInt64 <<< (64 - skip).toUInt64
      let lo := (word ||| extra) &&& lowMask
      let qPos := pos + k
      let q := unary 25 (read64 b (qPos / 8) >>> (qPos % 8).toUInt64)
      if q > 24 || pos + k + q + 1 > bits || q * 2^k ≥ 2^64 then none
      else
        let zz : Nat := lo.toNat + q * (2 ^ k)
        let x : Int := if zz % 2 == 0 then (zz / 2 : Nat) else -(((zz / 2) + 1 : Nat) : Int)
        if x.natAbs > maxAbs then none
        else
          let norm' := norm + x.natAbs * x.natAbs
          if norm' > maxNorm then none
          else riceLoopV2 b bits k maxAbs maxNorm n (pos + k + q + 1) (acc.push x) norm'

def riceUnpackV2 (bytes : ByteArray) (count k maxAbs maxNorm : Nat) : Option (Array Int × Nat) :=
  if k ≥ 64 || maxAbs ≥ 2^63 || maxNorm ≥ 2^128 || count * (k + 1) > 8 * bytes.size then none
  else
    riceLoopV2 (Blake3.pad 12 bytes) (8 * bytes.size) k maxAbs maxNorm count 0
      (Array.emptyWithCapacity count) 0

def intToField60 (x : Int) : UInt64 :=
  if x < 0 then p - x.natAbs.toUInt64 else x.natAbs.toUInt64

def intsToSlotRingsAux (zs : Array Int) : Nat → Nat → Words → Words
  | 0, _, acc => acc
  | n + 1, off, acc =>
    let ring := (Array.range 64).map fun j => intToField60 zs[off + j]!
    intsToSlotRingsAux zs n (off + 64) (acc ++ transform ring 0)

def slotMul (a b : Words) (offA offB : Nat) (w : UInt64) : Words :=
  reduceSlot (conv a b offA offB 8 (Array.replicate 16 0)) w 8 (Array.emptyWithCapacity 8)

def ringMulSlots (a b : Words) (offA offB : Nat) : Words :=
  let rec go : Nat → Nat → Words → Words
    | 0, _, acc => acc
    | n + 1, s, acc =>
      go n (s + 1) (acc ++ slotMul a b (offA + 8 * s) (offB + 8 * s) (omegaSlot s))
  go 8 0 (Array.emptyWithCapacity 64)

def ringAdd (a b : Words) : Words :=
  (Array.range 64).map fun i => add (atW a i) (atW b i)

def ringSub (a b : Words) : Words :=
  (Array.range 64).map fun i => sub (atW a i) (atW b i)

def inner60Row (row zSlots : Words) (rowOff width : Nat) : Words :=
  let rec go : Nat → Nat → Words → Words
    | 0, _, acc => acc
    | n + 1, col, acc =>
      let prod := ringMulSlots row zSlots (rowOff + col * 64) (col * 64)
      go n (col + 1) (ringAdd acc prod)
  go width 0 (Array.replicate 64 0)

def recoverRowsV2 (key zSlots expRoots cSlots : Words) (stride rank width : Nat) : Words :=
  let rec go : Nat → Nat → Words → Words
    | 0, _, acc => acc
    | n + 1, r, acc =>
      let az := inner60Row key zSlots (r * stride * 64) width
      let ct := ringMulSlots expRoots cSlots (r * 64) 0
      let diff := ringSub az ct
      go n (r + 1) (acc ++ invTransform diff 0)
  go rank 0 (Array.emptyWithCapacity (rank * 64))

def tieNoncesV2 (linear : Array Words) (zSlots ties cSlots : Words) (width : Nat) : Words :=
  let rec go : Nat → Nat → Words → Words
    | 0, _, acc => acc
    | n + 1, j, acc =>
      let prod := inner60Row linear[j]! zSlots 0 width
      let ct := ringMulSlots ties cSlots (j * 64) 0
      go n (j + 1) (acc ++ ringSub prod ct)
  go 3 0 (Array.emptyWithCapacity 192)

/-- Exact replica of `terminal.rs::nonce`. -/
def nonceV2 (anchor : ByteArray) (high tieNonce : Words) : ByteArray :=
  let tr := TranscriptV2.new nonceDomain anchor
  let tr := tr.absorbRings "schnorr-high".toUTF8 high
  let tr := tr.absorbRings "schnorr-tie".toUTF8 tieNonce
  (tr.squeezeDigest "challenge".toUTF8).1

/-- Direct openings have a single unpacked panel and no stage-one commitment. -/
def invalidDirectSummary (t : TableSummaryV2) : Bool :=
  t.activeRows == 0 || t.numPanels != 1 || t.packRows != 1 ||
    !ByteArray.beq t.stage1Digest (ByteArray.mk (Array.replicate 32 0))

/-- Unlinked direct opening given the relation's three projected rows and targets.
Each nonempty table contributes at least two equations before the two endpoint pads. -/
def verifySplf60V2 (key : Words) (linear : Array Words) (rhs : Words) (proof : ByteArray) : Bool :=
  match parseSplf60V2 proof with
  | none => false
  | some p =>
    let rank := profileRank p.profileTag
    let bank := bankWidth p.profileTag (p.sumcheckRounds.size - 1)
    let k := profileRiceK p.profileTag
    let maxOp := profileMaxOp p.profileTag
    if linear.size != 3 || p.sumcheckRounds.size < 3 || p.tables.any invalidDirectSummary then false
    else
      let width := linear[0]!.size / 64
      if linear[0]!.size != width * 64 || linear[1]!.size != width * 64 ||
         linear[2]!.size != width * 64 || width ≤ bank || width > 208 + bank ||
         key.size % (26 * 64) != 0 then false
      else
        let stride := key.size / (26 * 64)
        if width > stride then false
        else if !checkConstantsV2 p.linearTieRings rhs then false
        else
          let tr0 := beginTranscriptV2 p
          let (gamma, tr1) := tr0.drawSlot8 "rows".toUTF8
          if gamma.size != 8 then false
          else
            let numRounds := p.sumcheckRounds.size - 1
            match runSumcheckV2 p.sumcheckRounds numRounds 0 (Array.replicate 8 0) tr1 with
            | none => false
            | some (_, tr2) =>
              let lastPair := p.sumcheckRounds[numRounds]!
              let tr3 := (tr2.absorbSlot8 lastPair.1).absorbSlot8 lastPair.2
              match drawProjectMixes tr3 9 with
              | none => false
              | some tr4 =>
                let tr5 := tr4.absorbRings "linear".toUTF8 p.linearTieRings
                let (anchor, _) := tr5.squeezeDigest "terminal".toUTF8
                match unpackLiftV2 p.schnorrDigest p.riceResponse with
                | none => false
                | some (lift, rest1) =>
                  if !operatorBoundDirectV2 lift maxOp then false
                  else
                    match splitHintV2 rest1 rank with
                    | none => false
                    | some (hint, riceBytes) =>
                      let count := width * 64
                      let maxAbs := 12 * (2 ^ k)
                      let bound := 2 * (width + rank) * 64 * (2 ^ (2 * k))
                      match riceUnpackV2 riceBytes count k maxAbs bound with
                      | none => false
                      | some (z, normZ) =>
                        let zSlots := intsToSlotRingsAux z width 0 (Array.emptyWithCapacity count)
                        let cSlots := intsToSlotRingsAux lift 1 0 (Array.emptyWithCapacity 64)
                        let expRoots := expandRootsAll p.rootCommitment rank 0
                          (Array.emptyWithCapacity (rank * 64))
                        let base := recoverRowsV2 key zSlots expRoots cSlots stride rank width
                        match useHintV2 base hint rank (k + 2) with
                        | none => false
                        | some (high, normHint) =>
                          if normZ + normHint > bound then false
                          else
                            let tieNonce := tieNoncesV2 linear zSlots p.linearTieRings cSlots width
                            ByteArray.beq (nonceV2 anchor high tieNonce) p.schnorrDigest

/-! ### Formal Refinement & Soundness Theorems for `SPLF60\x02\x00` -/

section Proofs

open Slot Lean.Grind

theorem inv2_spec : (mul 2 inv2).toNat = 1 := by decide
theorem inv8_spec : (mul 8 inv8).toNat = 1 := by decide

theorem invTwiddle_spec :
    (mul (twiddle 1) (invTwiddle 1)).toNat = 1 ∧
    (mul (twiddle 2) (invTwiddle 2)).toNat = 1 ∧
    (mul (twiddle 3) (invTwiddle 3)).toNat = 1 ∧
    (mul (twiddle 4) (invTwiddle 4)).toNat = 1 ∧
    (mul (twiddle 5) (invTwiddle 5)).toNat = 1 ∧
    (mul (twiddle 6) (invTwiddle 6)).toNat = 1 ∧
    (mul (twiddle 7) (invTwiddle 7)).toNat = 1 := by
  decide

/-- Every 42-bit wire root coefficient shifts left by `DROP_T = 18` strictly below `P60`. -/
theorem expandRoot_shift_lt_p (x : UInt64) (hx : x.toNat < 2 ^ 42) :
    (x <<< 18) < p := by
  rw [UInt64.lt_iff_toNat_lt, UInt64.toNat_shiftLeft, Nat.shiftLeft_eq]
  change (x.toNat * 2 ^ 18) % 2 ^ 64 < 1152921504606846577
  have h1 : x.toNat * 2 ^ 18 < 1152921504606846577 := by omega
  rw [Nat.mod_eq_of_lt (by omega)]
  exact h1

/-- Constant-term inverse-CRT tie check refines exact `F_{P60}` sum identity. -/
private theorem tieSum8Aux_spec (ties : Words) (off : Nat)
    (hc : ∀ s, s < 8 → atW ties (off + 8 * s) < p) :
    ∀ n, n ≤ 8 → ∀ (acc : UInt64), acc < p →
      (tieSum8Aux ties off n acc).toNat =
        (Fin.ofNat P60 acc.toNat +
          sumFq P60 n (fun s => Fin.ofNat P60 (atW ties (off + 8 * s)).toNat)).val
  | 0, _, acc, hacc => by
    simp only [tieSum8Aux, sumFq, Semiring.add_zero]
    have hlt : acc.toNat < P60 := UInt64.lt_iff_toNat_lt.mp hacc
    exact (Nat.mod_eq_of_lt hlt).symm
  | n + 1, hn, acc, hacc => by
    simp only [tieSum8Aux]
    have hcur : atW ties (off + 8 * n) < p := hc n (by omega)
    have hadd_lt : add acc (atW ties (off + 8 * n)) < p := by
      rw [UInt64.lt_iff_toNat_lt, add_spec acc _ hacc hcur]
      exact Nat.mod_lt _ (by decide)
    rw [tieSum8Aux_spec ties off hc n (by omega) _ hadd_lt]
    have hadd_val : Fin.ofNat P60 (add acc (atW ties (off + 8 * n))).toNat =
        Fin.ofNat P60 acc.toNat + Fin.ofNat P60 (atW ties (off + 8 * n)).toNat := by
      apply Fin.ext
      rw [add_spec acc _ hacc hcur]
      simp only [Fin.val_ofNat, Fin.val_add]
      rw [Nat.add_mod, Nat.mod_mod]
    rw [hadd_val]
    congr 1
    simp only [sumFq]
    apply Fin.ext
    simp only [Fin.val_add]
    rw [Nat.mod_add_mod, Nat.add_mod_mod]
    congr 1; omega

theorem checkConstantsV2_sound (ties rhs : Words) (ht : Canonical ties 192)
    (h : checkConstantsV2 ties rhs = true) :
    rhs.size = 3 ∧ Canonical rhs 3 ∧
    ∀ j, j < 3 →
      sumFq P60 8 (fun s => Fin.ofNat P60 (atW ties (j * 64 + 8 * s)).toNat) =
        (Fin.ofNat P60 8) * Fin.ofNat P60 (atW rhs j).toNat := by
  unfold checkConstantsV2 at h
  simp only [Bool.and_eq_true, beq_iff_eq] at h
  obtain ⟨⟨⟨⟨hsz, hvr⟩, h0⟩, h1⟩, h2⟩ := h
  have hcr := valid_sound rhs 3 hvr
  refine ⟨hsz, hcr, fun j hj => ?_⟩
  have hcase : j = 0 ∨ j = 1 ∨ j = 2 := by omega
  have checkOne : ∀ (k : Nat) (hk : k < 3),
      tieSum8Aux ties (k * 64) 8 0 = mul 8 (atW rhs k) →
      sumFq P60 8 (fun s => Fin.ofNat P60 (atW ties (k * 64 + 8 * s)).toNat) =
        Fin.ofNat P60 8 * Fin.ofNat P60 (atW rhs k).toNat := by
    intro k hk heq
    have hsum := tieSum8Aux_spec ties (k * 64) (fun s hs => ht (k * 64 + 8 * s) (by omega)) 8 (Nat.le_refl _) 0 (by decide)
    have hmul := mul_spec 8 (atW rhs k) (by decide) (hcr k hk)
    apply Fin.ext
    have hlhs : (Fin.ofNat P60 (0 : UInt64).toNat +
        sumFq P60 8 (fun s => Fin.ofNat P60 (atW ties (k * 64 + 8 * s)).toNat)).val =
        (sumFq P60 8 (fun s => Fin.ofNat P60 (atW ties (k * 64 + 8 * s)).toNat)).val := by
      congr 1
      apply Fin.ext
      simp only [Fin.val_add, UInt64.toNat_zero, Fin.val_ofNat, Nat.zero_mod, Nat.zero_add,
        Nat.mod_eq_of_lt (Fin.isLt _)]
    rw [hlhs] at hsum
    rw [← hsum, heq, hmul]
    simp [Fin.val_mul, Fin.val_ofNat]
  rcases hcase with rfl | rfl | rfl
  · exact checkOne 0 (by decide) h0
  · exact checkOne 1 (by decide) h1
  · exact checkOne 2 (by decide) h2

/-- Evaluation-form degree-2 polynomial in `Slot.E = F_{P60^8}` with
    `Q(0) = q0`, `Q(1) = c - q0`, and `Q(2) = q2`. -/
def inv2F : F := Fin.ofNat P60 inv2.toNat
def inv2E : E := ⟨⟨⟨inv2F, 0⟩, ⟨0, 0⟩⟩, ⟨⟨0, 0⟩, ⟨0, 0⟩⟩⟩

private theorem two_mul_inv2F : (2 : F) * inv2F = 1 := by decide

def quadEval (c q0 q2 : E) : Quad E :=
  let q1 := c - q0
  let a2 := (q2 - q1 - q1 + q0) * inv2E
  ⟨q0, q1 - q0 - a2, a2⟩

theorem quadEval_sum (c q0 q2 : E) :
    (quadEval c q0 q2).eval 0 = q0 ∧
    (quadEval c q0 q2).eval 1 = c - q0 ∧
    (quadEval c q0 q2).eval 0 + (quadEval c q0 q2).eval 1 = c := by
  unfold quadEval Quad.eval
  refine ⟨by grind only, by grind only, by grind only⟩

theorem quadEval_eval2 (c q0 q2 : E) :
    (quadEval c q0 q2).eval 2 = q2 := by
  have h2inv : (2 : E) * inv2E = 1 := by
    apply Double.ext <;> apply Double.ext <;> apply Double.ext
    · exact two_mul_inv2F
    all_goals rfl
  unfold quadEval Quad.eval
  have heq : q0 + 2 * (c - q0 - q0 - (q2 - (c - q0) - (c - q0) + q0) * inv2E +
      2 * ((q2 - (c - q0) - (c - q0) + q0) * inv2E)) =
      q0 + 2 * (c - q0 - q0) + (q2 - (c - q0) - (c - q0) + q0) * ((2 : E) * inv2E) := by
    grind only
  rw [heq, h2inv]
  grind only

private theorem coord_scale_inv2 (x : E) (i : Nat) (hi : i < 8) :
    Leaf.coord (x * inv2E) i = Leaf.coord x i * inv2F := by
  let plus2 := fun (u v : E2) => (⟨u.a + v.a, u.b + v.b⟩ : E2)
  let times2 := fun (u v : E2) => (⟨u.a * v.a + z * (u.b * v.b), u.a * v.b + u.b * v.a⟩ : E2)
  let plus4 := fun (u v : E4) => (⟨plus2 u.a v.a, plus2 u.b v.b⟩ : E4)
  let times4 := fun (u v : E4) => (⟨plus2 (times2 u.a v.a) (times2 ⟨0, 1⟩ (times2 u.b v.b)),
    plus2 (times2 u.a v.b) (times2 u.b v.a)⟩ : E4)
  have hmul : x * inv2E = ⟨plus4 (times4 x.a inv2E.a) (times4 ⟨⟨0, 0⟩, ⟨1, 0⟩⟩ (times4 x.b inv2E.b)),
      plus4 (times4 x.a inv2E.b) (times4 x.b inv2E.a)⟩ := rfl
  rw [hmul]
  rcases Leaf.slotCases i hi with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
    simp [Leaf.coord, inv2E, plus4, times4, plus2, times2] <;> grind only

private theorem scaleSlotAux_ok {x : E} {a : Words} (ha : Leaf.Has a x)
    (n : Nat) (hn : n ≤ 8) (v : Words) (sz : v.size = 8)
    (above : ∀ i, n ≤ i → i < 8 → (atW v i).toNat = (Leaf.coord (x * inv2E) i).val) :
    Leaf.Has (scaleSlotAux a inv2 n v) (x * inv2E) := by
  induction n generalizing v with
  | zero => exact ⟨sz, fun i hi => above i (Nat.zero_le _) hi⟩
  | succ n ih =>
    rw [scaleSlotAux]
    apply ih (by omega) _ (by simp [Array.set!, sz])
    intro i l hi
    rw [Leaf.setEq _ _ _ _ (by omega)]
    split
    next eq =>
      subst i
      exact (Leaf.mulF (ha.2 n hi) (show inv2.toNat = inv2F.val by decide)).trans
        (congrArg Fin.val (coord_scale_inv2 x n hi).symm)
    next => exact above i (by omega) hi

theorem nextEval_ok {ca a0 a2 ar : Words} {c q0 q2 r : E}
    (hc : Leaf.Has ca c) (h0 : Leaf.Has a0 q0) (h2 : Leaf.Has a2 q2) (hr : Leaf.Has ar r) :
    Leaf.Has (nextEval ca a0 a2 ar) ((quadEval c q0 q2).eval r) := by
  have hone := Leaf.hasMinus hc h0
  have hsec := scaleSlotAux_ok (Leaf.hasPlus (Leaf.hasMinus (Leaf.hasMinus h2 hone) hone) h0)
    8 (Nat.le_refl _) (Array.replicate 8 0) (Array.size_replicate ..) (fun _ _ _ => by omega)
  have hres := Leaf.hasPlus h0 (Leaf.product_ok hr
    (Leaf.hasPlus (Leaf.hasMinus hone h0) (Leaf.product_ok (Leaf.minusOne hr) hsec)))
  rw [show (quadEval c q0 q2).eval r =
      q0 + r * ((c - q0 - q0) + (r - 1) * ((q2 - (c - q0) - (c - q0) + q0) * inv2E)) by
    unfold quadEval Quad.eval; grind only]
  exact hres

private theorem scanXofBlock_canon (w : Blake3.W) :
    ∀ k (acc : Words), Canonical acc acc.size →
      Canonical (scanXofBlock w k acc) (scanXofBlock w k acc).size
  | 0, acc, h => h
  | k + 1, acc, h => by
    rw [scanXofBlock]
    split
    · exact h
    · dsimp only
      split
      next hx => exact scanXofBlock_canon w k _ (Leaf.canonPush h _ hx)
      next => exact scanXofBlock_canon w k acc h

private theorem drawSlot8Aux_canon (seed : ByteArray) :
    ∀ fuel ctr (acc : Words), Canonical acc acc.size →
      Canonical (drawSlot8Aux seed fuel ctr acc) (drawSlot8Aux seed fuel ctr acc).size
  | 0, _, acc, h => h
  | fuel + 1, ctr, acc, h => by
    rw [drawSlot8Aux]
    split
    · exact h
    · exact drawSlot8Aux_canon seed fuel (ctr + 1) _ (scanXofBlock_canon _ 8 acc h)

private theorem drawSlot8_has {tr tr' : TranscriptV2} {tag : ByteArray} {x : Words}
    (heq : tr.drawSlot8 tag = (x, tr')) (hsz : x.size = 8) :
    Leaf.Has x (Leaf.read x) := by
  unfold TranscriptV2.drawSlot8 at heq
  simp only [Prod.mk.injEq] at heq
  have hx := heq.1.symm
  refine Leaf.has_read hsz ?_
  have hc := drawSlot8Aux_canon (tr.squeezeDigest tag).1 16 0 (Array.emptyWithCapacity 8)
    (fun i hi => (Nat.not_lt_zero i hi).elim)
  rw [← hx, hsz] at hc
  exact hc

/-- Evaluation-form quadratic sumcheck acceptance in `Slot.E = F_{P60^8}` (`0 ≤ rounds ≤ 30`). -/
def SumcheckV2Accepts (rounds : Array (Words × Words)) :
    Nat → Nat → E → TranscriptV2 → E → TranscriptV2 → Prop
  | 0, _, claim, tr, finalClaim, finalTr => claim = finalClaim ∧ tr = finalTr
  | n + 1, idx, claim, tr, finalClaim, finalTr =>
    let pair := rounds[idx]!
    let q := quadEval claim (Leaf.read pair.1) (Leaf.read pair.2)
    let tr1 := (tr.absorbSlot8 pair.1).absorbSlot8 pair.2
    let (x, tr2) := tr1.drawSlot8 "quadratic".toUTF8
    q.eval 0 + q.eval 1 = claim ∧ q.eval 2 = Leaf.read pair.2 ∧ x.size = 8 ∧
    SumcheckV2Accepts rounds n (idx + 1) (q.eval (Leaf.read x)) tr2 finalClaim finalTr

theorem runSumcheckV2_sound (rounds : Array (Words × Words)) :
    ∀ n idx (claimW finalW : Words) (claimE : E) (tr finalTr : TranscriptV2),
      (∀ i, idx ≤ i → i < idx + n →
        Leaf.Has rounds[i]!.1 (Leaf.read rounds[i]!.1) ∧
        Leaf.Has rounds[i]!.2 (Leaf.read rounds[i]!.2)) →
      Leaf.Has claimW claimE →
      runSumcheckV2 rounds n idx claimW tr = some (finalW, finalTr) →
      Leaf.Has finalW (Leaf.read finalW) ∧
      SumcheckV2Accepts rounds n idx claimE tr (Leaf.read finalW) finalTr
  | 0, _, claimW, finalW, claimE, tr, finalTr, _, hclaim, hrun => by
    simp only [runSumcheckV2, Option.some.injEq, Prod.mk.injEq] at hrun
    rcases hrun with ⟨rfl, rfl⟩
    have hread : claimE = Leaf.read claimW := by
      have hcan : Canonical claimW 8 := fun i hi => by
        rw [UInt64.lt_iff_toNat_lt, hclaim.2 i hi]; exact (Leaf.coord claimE i).isLt
      have h2 := Leaf.has_read hclaim.1 hcan
      have heq : ∀ i, i < 8 → Leaf.coord claimE i = Leaf.coord (Leaf.read claimW) i := by
        intro i hi; apply Fin.ext; rw [← hclaim.2 i hi, ← h2.2 i hi]
      apply Double.ext <;> apply Double.ext <;> apply Double.ext
      · exact heq 0 (by decide)
      · exact heq 4 (by decide)
      · exact heq 2 (by decide)
      · exact heq 6 (by decide)
      · exact heq 1 (by decide)
      · exact heq 5 (by decide)
      · exact heq 3 (by decide)
      · exact heq 7 (by decide)
    exact ⟨hread ▸ hclaim, hread, rfl⟩
  | n + 1, idx, claimW, finalW, claimE, tr, finalTr, hpairs, hclaim, hrun => by
    unfold runSumcheckV2 at hrun
    dsimp only at hrun
    generalize hx : ((tr.absorbSlot8 rounds[idx]!.1).absorbSlot8 rounds[idx]!.2).drawSlot8 "quadratic".toUTF8 = res at hrun
    rcases res with ⟨x, tr2⟩
    dsimp only at hrun
    by_cases hsz : x.size = 8
    · simp only [hsz, beq_self_eq_true, ↓reduceIte] at hrun
      have hp0 := hpairs idx (Nat.le_refl _) (by omega)
      have hxr := drawSlot8_has hx hsz
      have hnext := nextEval_ok hclaim hp0.1 hp0.2 hxr
      have ih := runSumcheckV2_sound rounds n (idx + 1) _ finalW _ tr2 finalTr
        (fun i h1 h2 => hpairs i (by omega) (by omega)) hnext hrun
      refine ⟨ih.1, ?_⟩
      unfold SumcheckV2Accepts
      dsimp only
      rw [hx]
      exact ⟨(quadEval_sum claimE _ _).2.2, quadEval_eval2 claimE _ _, hsz, ih.2⟩
    · have hszf : (x.size == 8) = false := beq_false_of_ne hsz
      simp [hszf] at hrun

/-- Unpack field pairs produces canonical `< p` words of length `2 * n`. -/
private theorem unpackFieldPairs_sound (b : ByteArray) :
    ∀ n off acc out,
      Canonical acc acc.size →
      unpackFieldPairs b n off acc = some out →
      out.size = acc.size + 2 * n ∧ Canonical out out.size
  | 0, _, acc, out, hcan, h => by
    simp only [unpackFieldPairs, Option.some.injEq] at h; subst h
    exact ⟨by omega, hcan⟩
  | n + 1, off, acc, out, hcan, h => by
    simp only [unpackFieldPairs] at h
    split at h
    · rename_i hlt
      simp only [Bool.and_eq_true, decide_eq_true_eq] at hlt
      have hc1 := Leaf.canonPush hcan _ hlt.1
      have hc2 := Leaf.canonPush hc1 _ hlt.2
      have ih := unpackFieldPairs_sound b n (off + 15) _ out hc2 h
      exact ⟨by simp [Array.size_push] at ih; omega, ih.2⟩
    · cases h

private theorem parseSumcheckPairsV2_sound (b : ByteArray) :
    ∀ n off acc out,
      (∀ i, i < acc.size → Leaf.Has acc[i]!.1 (Leaf.read acc[i]!.1) ∧ Leaf.Has acc[i]!.2 (Leaf.read acc[i]!.2)) →
      parseSumcheckPairsV2 b n off acc = some out →
      out.size = acc.size + n ∧
      ∀ i, i < out.size → Leaf.Has out[i]!.1 (Leaf.read out[i]!.1) ∧ Leaf.Has out[i]!.2 (Leaf.read out[i]!.2)
  | 0, _, acc, out, hacc, h => by
    simp only [parseSumcheckPairsV2, Option.some.injEq] at h; subst h
    exact ⟨by omega, hacc⟩
  | n + 1, off, acc, out, hacc, h => by
    simp only [parseSumcheckPairsV2] at h
    cases ha : unpackFieldPairs b 4 off (Array.emptyWithCapacity 8) with
    | none => rw [ha] at h; cases h
    | some a =>
      cases hc : unpackFieldPairs b 4 (off + 60) (Array.emptyWithCapacity 8) with
      | none => rw [ha, hc] at h; cases h
      | some c =>
        rw [ha, hc] at h
        obtain ⟨hsa, hca⟩ := unpackFieldPairs_sound b 4 off (Array.emptyWithCapacity 8) a (fun i hi => by simp at hi) ha
        obtain ⟨hsc, hcc⟩ := unpackFieldPairs_sound b 4 (off + 60) (Array.emptyWithCapacity 8) c (fun i hi => by simp at hi) hc
        have hsa8 : a.size = 8 := by simpa using hsa
        have hsc8 : c.size = 8 := by simpa using hsc
        have hpush : ∀ i, i < (acc.push (a, c)).size →
            Leaf.Has (acc.push (a, c))[i]!.1 (Leaf.read (acc.push (a, c))[i]!.1) ∧
            Leaf.Has (acc.push (a, c))[i]!.2 (Leaf.read (acc.push (a, c))[i]!.2) := by
          intro i hi
          rw [getElem!_pos _ i hi, Array.getElem_push]
          split
          · rename_i hlt; rw [← getElem!_pos acc i hlt]; exact hacc i hlt
          · exact ⟨Leaf.has_read hsa8 (hsa8 ▸ hca), Leaf.has_read hsc8 (hsc8 ▸ hcc)⟩
        have ih := parseSumcheckPairsV2_sound b n (off + 120) (acc.push (a, c)) out hpush h
        exact ⟨by simp [Array.size_push] at ih; omega, ih.2⟩

private theorem unpackRootGroups_bounds (b : ByteArray) :
    ∀ n off acc,
      (∀ i, i < acc.size → (atW acc i).toNat < 2 ^ 42) →
      (unpackRootGroups b n off acc).size = acc.size + 4 * n ∧
      ∀ i, i < (unpackRootGroups b n off acc).size → (atW (unpackRootGroups b n off acc) i).toNat < 2 ^ 42
  | 0, _, acc, h => ⟨by simp [unpackRootGroups], by simpa [unpackRootGroups] using h⟩
  | n + 1, off, acc, h => by
    have hmask : ∀ v : UInt64, (v &&& (4398046511103 : UInt64)).toNat < 2 ^ 42 := by
      intro v
      rw [UInt64.toNat_and]
      change v.toNat &&& (2 ^ 42 - 1) < 2 ^ 42
      rw [Nat.and_two_pow_sub_one_eq_mod]
      exact Nat.mod_lt _ (by decide)
    have push4 : ∀ (a : Words) (x : UInt64),
        (∀ i, i < a.size → (atW a i).toNat < 2 ^ 42) → x.toNat < 2 ^ 42 →
        ∀ i, i < (a.push x).size → (atW (a.push x) i).toNat < 2 ^ 42 := by
      intro a x ha hx i hi
      rw [Leaf.at_eq _ _ hi, Array.getElem_push]
      split
      · rename_i hlt; rw [← Leaf.at_eq a i hlt]; exact ha i hlt
      · exact hx
    simp only [unpackRootGroups]
    let mask : UInt64 := 4398046511103
    let v0 := read48 b off &&& mask
    let v1 := (read48 b (off + 5) >>> 2) &&& mask
    let v2 := (read48 b (off + 10) >>> 4) &&& mask
    let v3 := (read48 b (off + 15) >>> 6) &&& mask
    have h1 := push4 acc v0 h (hmask _)
    have h2 := push4 (acc.push v0) v1 h1 (hmask _)
    have h3 := push4 ((acc.push v0).push v1) v2 h2 (hmask _)
    have h4 := push4 (((acc.push v0).push v1).push v2) v3 h3 (hmask _)
    have ih := unpackRootGroups_bounds b n (off + 21) ((((acc.push v0).push v1).push v2).push v3) h4
    have hsz : (unpackRootGroups b n (off + 21) ((((acc.push v0).push v1).push v2).push v3)).size =
        acc.size + 4 + 4 * n := by
      have h' := ih.1; simp only [Array.size_push] at h'; omega
    refine ⟨?_, ih.2⟩
    dsimp only [v0, v1, v2, v3, mask] at hsz
    omega

private theorem parseTablesV2_sound (b : ByteArray) :
    ∀ n idx off acc out,
      (∀ i, i < acc.size → acc[i]!.tableIdx = i ∧ acc[i]!.packRows ≠ 0) →
      acc.size = idx →
      parseTablesV2 b n idx off acc = some out →
      out.size = idx + n ∧ ∀ i, i < out.size → out[i]!.tableIdx = i ∧ out[i]!.packRows ≠ 0
  | 0, idx, _, acc, out, hacc, hsz, h => by
    simp only [parseTablesV2, Option.some.injEq] at h; subst h
    exact ⟨by omega, hacc⟩
  | n + 1, idx, off, acc, out, hacc, hsz, h => by
    simp only [parseTablesV2] at h
    split at h
    · rename_i hok
      simp only [Bool.and_eq_true, beq_iff_eq, bne_iff_ne] at hok
      let entry : TableSummaryV2 := ⟨read16 b off, read64 b (off + 2), read32 b (off + 10),
        read16 b (off + 14), b.extract (off + 16) (off + 48)⟩
      have hpush : ∀ i, i < (acc.push entry).size →
          (acc.push entry)[i]!.tableIdx = i ∧ (acc.push entry)[i]!.packRows ≠ 0 := by
        intro i hi
        rw [getElem!_pos _ i hi, Array.getElem_push]
        split
        · rename_i hlt; rw [← getElem!_pos acc i hlt]; exact hacc i hlt
        · rename_i hge
          simp only [Array.size_push] at hi
          have hieq : i = idx := by omega
          exact ⟨hieq.symm ▸ hok.1, hok.2⟩
      have ih := parseTablesV2_sound b n (idx + 1) (off + 48) (acc.push entry) out hpush
        (by simp [Array.size_push, hsz]) h
      exact ⟨by omega, ih.2⟩
    · cases h

/-- Mod-4 signed lift unit challenge predicate in `R_60 = Z_{P60}[X]/(X^64 + 1)`. -/
def liftPoly (c : Array Int) : PM.Poly := fun i => c[i.val]!

def IsUnitChallengeV2 (c : Array Int) : Prop :=
  let f := intToRq P60 64 (liftPoly c)
  let u := invRq P60 3 ZETA16 f
  (∀ i : Fin 64, (liftPoly c i).natAbs ≤ 31) ∧
  mulRq P60 64 f u = oneRq P60 64 ∧ mulRq P60 64 u f = oneRq P60 64

private theorem unpackLiftAux_sound (digest liftBytes : ByteArray) :
    ∀ n idx (acc out : Array Int),
      acc.size = idx →
      (∀ i, i < acc.size → -31 ≤ acc[i]! ∧ acc[i]! ≤ 31 ∧ acc[i]! % 4 = mod4Label digest i) →
      unpackLiftAux digest liftBytes n idx acc = some out →
      out.size = idx + n ∧
      ∀ i, i < out.size → -31 ≤ out[i]! ∧ out[i]! ≤ 31 ∧ out[i]! % 4 = mod4Label digest i
  | 0, idx, acc, out, hsz, hacc, h => by
    simp only [unpackLiftAux, Option.some.injEq] at h; subst h
    exact ⟨by omega, hacc⟩
  | n + 1, idx, acc, out, hsz, hacc, h => by
    unfold unpackLiftAux at h
    dsimp only at h
    let nib : Nat := ((liftBytes.get! (idx / 2)).toNat >>> (4 * (idx % 2))) % 16
    let signedH : Int := if nib ≥ 8 then (nib : Int) - 16 else (nib : Int)
    let v : Int := mod4Label digest idx + 4 * signedH
    change (if (v == -32) = true then none else unpackLiftAux digest liftBytes n (idx + 1) (acc.push v)) = some out at h
    by_cases hneg : v = -32
    · simp [hneg] at h
    · have hnegb : (v == -32) = false := beq_false_of_ne hneg
      simp only [hnegb, Bool.false_eq_true, ↓reduceIte] at h
      have hlbl_range : 0 ≤ mod4Label digest idx ∧ mod4Label digest idx < 4 := by
        unfold mod4Label; omega
      have hnib_lt : nib < 16 := Nat.mod_lt _ (by decide)
      have hval_ok : -31 ≤ v ∧ v ≤ 31 ∧ v % 4 = mod4Label digest idx := by
        have hvdef : v = mod4Label digest idx + 4 * signedH := rfl
        have hsdef : signedH = if nib ≥ 8 then (nib : Int) - 16 else (nib : Int) := rfl
        by_cases h8 : nib ≥ 8
        · simp only [h8, ↓reduceIte] at hsdef; omega
        · simp only [h8, ↓reduceIte] at hsdef; omega
      have hpush : ∀ i, i < (acc.push v).size →
          -31 ≤ (acc.push v)[i]! ∧ (acc.push v)[i]! ≤ 31 ∧ (acc.push v)[i]! % 4 = mod4Label digest i := by
        intro i hi
        rw [getElem!_pos _ i hi, Array.getElem_push]
        split
        · rename_i hlt; rw [← getElem!_pos acc i hlt]; exact hacc i hlt
        · rename_i hge
          simp only [Array.size_push] at hi
          have hieq : i = idx := by omega
          subst hieq; exact hval_ok
      have ih := unpackLiftAux_sound digest liftBytes n (idx + 1) (acc.push v) out
        (by simp [Array.size_push, hsz]) hpush h
      exact ⟨by omega, ih.2⟩

/-- Refinement of `unpackLiftV2`: every accepted mod-4 challenge lift has `|c_i| ≤ 31`,
    preserves `c_i ≡ mod4Label(digest)_i (mod 4)`, and is a two-sided unit in `R_60` whenever
    nonzero (via `p60_lyubashevsky_seiler`). -/
theorem unpackLiftV2_sound {digest bytes rest : ByteArray} {c : Array Int}
    (h : unpackLiftV2 digest bytes = some (c, rest)) :
    c.size = 64 ∧
    (∀ i, i < 64 → (-31 : Int) ≤ c[i]! ∧ c[i]! ≤ 31 ∧ c[i]! % 4 = mod4Label digest i) ∧
    ((∃ i : Fin 64, liftPoly c i ≠ 0) → IsUnitChallengeV2 c) := by
  unfold unpackLiftV2 at h
  split at h
  · cases h
  · dsimp only at h
    cases hu : unpackLiftAux digest (bytes.extract 0 32) 64 0 (Array.emptyWithCapacity 64) with
    | none => rw [hu] at h; cases h
    | some c' =>
      rw [hu] at h
      simp only [Option.some.injEq, Prod.mk.injEq] at h
      rcases h with ⟨rfl, rfl⟩
      obtain ⟨hsz, hbd⟩ := unpackLiftAux_sound digest (bytes.extract 0 32) 64 0
        (Array.emptyWithCapacity 64) c' rfl (fun i hi => by simp at hi) hu
      have hbd64 : ∀ i, i < 64 → (-31 : Int) ≤ c'[i]! ∧ c'[i]! ≤ 31 ∧ c'[i]! % 4 = mod4Label digest i :=
        fun i hi => hbd i (by omega)
      refine ⟨hsz, hbd64, fun hnz => ?_⟩
      have h31 : ∀ i : Fin 64, (liftPoly c' i).natAbs ≤ 31 := by
        intro i; have := hbd64 i.val i.isLt; unfold liftPoly; omega
      exact ⟨h31, (p60_lyubashevsky_seiler 3 (liftPoly c') hnz
        (fun i => Nat.le_trans (h31 i) (by decide))).2⟩

/-- Any two distinct valid mod-4 lifts `c₁ ≠ c₂` have difference `‖c₁ - c₂‖_∞ ≤ 62 ≤ 63`,
    hence `c₁ - c₂` is unconditionally a two-sided unit in `R_60`! -/
theorem lift_diff_unit {c₁ c₂ : Array Int}
    (h₁ : ∀ i : Fin 64, (liftPoly c₁ i).natAbs ≤ 31)
    (h₂ : ∀ i : Fin 64, (liftPoly c₂ i).natAbs ≤ 31)
    (hne : ∃ i : Fin 64, liftPoly c₁ i ≠ liftPoly c₂ i) :
    let diff : PM.Poly := fun i => liftPoly c₁ i - liftPoly c₂ i
    let f := intToRq P60 64 diff
    let u := invRq P60 3 ZETA16 f
    mulRq P60 64 f u = oneRq P60 64 ∧ mulRq P60 64 u f = oneRq P60 64 := by
  dsimp only
  have hnz : ∃ i : Fin 64, liftPoly c₁ i - liftPoly c₂ i ≠ 0 := by
    obtain ⟨i, hi⟩ := hne; exact ⟨i, by omega⟩
  have hbd : ∀ i : Fin 64, (liftPoly c₁ i - liftPoly c₂ i).natAbs ≤ 63 := by
    intro i; have := h₁ i; have := h₂ i; omega
  exact (p60_lyubashevsky_seiler 3 (fun i => liftPoly c₁ i - liftPoly c₂ i) hnz hbd).2

/-- Unbounded integer `ℓ₂²` norm of a signed response vector. -/
def energyInt (z : Array Int) : Nat :=
  (z.toList.map fun x => x.natAbs * x.natAbs).sum

private theorem optIfReject {P : Prop} [Decidable P] {α : Type} {f : Option α} {x : α}
    (h : (if P then none else f) = some x) : ¬ P ∧ f = some x := by
  by_cases hp : P <;> simp_all

private theorem optIfKeep {P : Prop} [Decidable P] {α : Type} {a b : α}
    (h : (if P then some a else none) = some b) : P ∧ a = b := by
  by_cases hp : P <;> simp_all

private theorem riceLoopV2_sound (b : ByteArray) (bits k maxAbs maxNorm : Nat) :
    ∀ n pos acc norm out outNorm,
      (∀ x ∈ acc.toList, x.natAbs ≤ maxAbs) →
      norm = energyInt acc →
      riceLoopV2 b bits k maxAbs maxNorm n pos acc norm = some (out, outNorm) →
      out.size = acc.size + n ∧
      (∀ x ∈ out.toList, x.natAbs ≤ maxAbs) ∧
      outNorm = energyInt out ∧ outNorm ≤ maxNorm
  | 0, pos, acc, norm, out, outNorm, hacc, he, h => by
    unfold riceLoopV2 at h
    obtain ⟨_, h⟩ := optIfReject h
    obtain ⟨hok, heq⟩ := optIfKeep h
    rcases Prod.mk.inj heq with ⟨rfl, rfl⟩
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hok
    exact ⟨by omega, hacc, he, hok.2⟩
  | n + 1, pos, acc, norm, out, outNorm, hacc, he, h => by
    unfold riceLoopV2 at h
    obtain ⟨_, h⟩ := optIfReject h
    obtain ⟨_, h⟩ := optIfReject h
    obtain ⟨hmax, h⟩ := optIfReject h
    dsimp only at h
    obtain ⟨_, h⟩ := optIfReject h
    have hxle : _ ≤ maxAbs := Nat.le_of_not_gt hmax
    have hpush : ∀ y : Int, y.natAbs ≤ maxAbs → ∀ x ∈ (acc.push y).toList, x.natAbs ≤ maxAbs := by
      intro y hy x hx
      rw [Array.toList_push, List.mem_append, List.mem_singleton] at hx
      rcases hx with hm | rfl
      · exact hacc x hm
      · exact hy
    have he' : ∀ y : Int, norm + y.natAbs * y.natAbs = energyInt (acc.push y) := by
      intro y
      rw [energyInt, Array.toList_push, List.map_append, List.sum_append]
      simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, Nat.add_zero]
      rw [← energyInt, he]
    have ih := riceLoopV2_sound b bits k maxAbs maxNorm n _ _ _ out outNorm (hpush _ hxle) (he' _) h
    exact ⟨by have hs := ih.1; simp only [Array.size_push] at hs; omega, ih.2⟩

/-- Refinement of `riceUnpackV2`: exact coordinate count, `ℓ_∞` bound `≤ maxAbs`, and exact
    unbounded squared Euclidean norm `norm = energyInt z ≤ maxNorm`. -/
theorem riceUnpackV2_sound {bytes : ByteArray} {count k maxAbs maxNorm norm : Nat}
    {z : Array Int} (h : riceUnpackV2 bytes count k maxAbs maxNorm = some (z, norm)) :
    z.size = count ∧ (∀ x ∈ z.toList, x.natAbs ≤ maxAbs) ∧
    norm = energyInt z ∧ norm ≤ maxNorm := by
  unfold riceUnpackV2 at h
  split at h
  · cases h
  · have ih := riceLoopV2_sound (Blake3.pad 12 bytes) (8 * bytes.size) k maxAbs maxNorm count 0
      (Array.emptyWithCapacity count) 0 z norm (fun _ hx => nomatch hx) rfl h
    exact ⟨by simpa using ih.1, ih.2⟩

/-- Exact unbounded squared carry-hint error energy `∑_{i < n} |centered(sub(high[i] << drop, base[i]))|²`. -/
def hintEnergy (base high : Words) (drop : Nat) : Nat → Nat
  | 0 => 0
  | n + 1 =>
    let e := centered60 (sub (canon (atW high n <<< drop.toUInt64)) (atW base n))
    hintEnergy base high drop n + e.natAbs * e.natAbs

private theorem hintEnergy_push (base out : Words) (drop : Nat) (w : UInt64) :
    ∀ k, k ≤ out.size → hintEnergy base (out.push w) drop k = hintEnergy base out drop k
  | 0, _ => rfl
  | k + 1, hk => by
    simp only [hintEnergy, hintEnergy_push base out drop w k (by omega)]
    have hlt : k < out.size := by omega
    have hlt' : k < (out.push w).size := by simp [Array.size_push]; omega
    rw [Leaf.at_eq _ k hlt', Array.getElem_push, dite_eq_left hlt, ← Leaf.at_eq out k hlt]

private theorem useHintLoop_sound (base : Words) (hint : ByteArray) (rank drop excStart excEnd : Nat) :
    ∀ n idx excPos out norm res resNorm,
      out.size = idx →
      norm = hintEnergy base out drop idx →
      (∀ j, j < out.size → (atW out j).toNat < 2 ^ (60 - drop)) →
      drop ≤ 60 →
      useHintLoop base hint rank drop excStart excEnd n idx excPos out norm = some (res, resNorm) →
      res.size = idx + n ∧
      (∀ j, j < res.size → (atW res j).toNat < 2 ^ (60 - drop)) ∧
      resNorm = hintEnergy base res drop (idx + n)
  | 0, idx, excPos, out, norm, res, resNorm, hsz, he, hbd, _, h => by
    simp only [useHintLoop] at h
    split at h
    · simp only [Option.some.injEq, Prod.mk.injEq] at h
      rcases h with ⟨rfl, rfl⟩
      exact ⟨by omega, hbd, by simpa using he⟩
    · cases h
  | n + 1, idx, excPos, out, norm, res, resNorm, hsz, he, hbd, hdrop, h => by
    unfold useHintLoop at h
    dsimp only at h
    obtain ⟨_, h⟩ := optIfReject h
    obtain ⟨_, h⟩ := optIfReject h
    have hpow_lt : 2 ^ (60 - drop) ≤ 2 ^ 64 := Nat.pow_le_pow_right (by decide) (by omega)
    have hw_lt : ∀ m : Nat, (m % 2 ^ (60 - drop)).toUInt64.toNat < 2 ^ (60 - drop) := by
      intro m
      have hmod := Nat.mod_lt m (Nat.pow_pos (show 0 < 2 by decide) (n := 60 - drop))
      rw [Nat.toUInt64, UInt64.toNat_ofNat', Nat.mod_eq_of_lt (by omega)]
      exact hmod
    have hpush_bd : ∀ w : UInt64, w.toNat < 2 ^ (60 - drop) →
        ∀ j, j < (out.push w).size → (atW (out.push w) j).toNat < 2 ^ (60 - drop) := by
      intro w hw j hj
      rw [Leaf.at_eq _ j hj, Array.getElem_push]
      split
      · rename_i hlt; rw [← Leaf.at_eq out j hlt]; exact hbd j hlt
      · exact hw
    have hpush_en : ∀ w : UInt64,
        norm + (centered60 (sub (canon (w <<< drop.toUInt64)) (atW base idx))).natAbs *
          (centered60 (sub (canon (w <<< drop.toUInt64)) (atW base idx))).natAbs =
        hintEnergy base (out.push w) drop (idx + 1) := by
      intro w
      simp only [hintEnergy, hintEnergy_push base out drop w idx (by omega), ← he]
      have hlt' : idx < (out.push w).size := by simp [Array.size_push, hsz]
      rw [Leaf.at_eq _ idx hlt', Array.getElem_push, dite_eq_right (by omega)]
    have ih := useHintLoop_sound base hint rank drop excStart excEnd n (idx + 1) _ _ _ res resNorm
      (by simp [Array.size_push, hsz]) (hpush_en _) (hpush_bd _ (hw_lt _)) hdrop h
    exact ⟨by omega, ih.2.1, by simpa [Nat.add_assoc, Nat.add_comm 1 n] using ih.2.2⟩

theorem useHintV2_sound {base high : Words} {hint : ByteArray} {rank drop norm : Nat}
    (hdrop : drop ≤ 60)
    (h : useHintV2 base hint rank drop = some (high, norm)) :
    high.size = rank * 64 ∧
    (∀ j, j < rank * 64 → (atW high j).toNat < 2 ^ (60 - drop)) ∧
    norm = hintEnergy base high drop (rank * 64) := by
  unfold useHintV2 at h
  obtain ⟨_, h⟩ := optIfReject h
  dsimp only at h
  obtain ⟨_, h⟩ := optIfReject h
  have ih := useHintLoop_sound base hint rank drop (rank * 8 + 2) hint.size (rank * 64) 0
    (rank * 8 + 2) (Array.emptyWithCapacity (rank * 64)) 0 high norm rfl rfl
    (fun j hj => by simp at hj) hdrop h
  exact ⟨by simpa using ih.1, by simpa [ih.1] using ih.2.1, by simpa using ih.2.2⟩

/-- Full formal acceptance specification for a verified `SPLF60\x02\x00` direct 1-column receipt. -/
def Splf60V2Acceptance (key : Words) (linear : Array Words) (rhs : Words)
    (proof : ByteArray) : Prop :=
  ∃ p : ParsedSplf60V2,
    parseSplf60V2 proof = some p ∧
    -- 1. Wire header, magic `SPLF60\x02\x00`, direct 1-column mode, size cap, and `2 ≤ rounds ≤ 30`
    proof.extract 0 8 = splf60Magic ∧
    1 ≤ p.profileTag ∧ p.profileTag ≤ 4 ∧
    p.columns = 1 ∧
    1 ≤ p.tables.size ∧ proof.size < directSizeLimit p.tables.size ∧
    (∀ i, i < p.tables.size → p.tables[i]!.tableIdx = i ∧ p.tables[i]!.packRows ≠ 0) ∧
    p.cascadeCount = 0 ∧
    p.tables.any invalidDirectSummary ≠ true ∧
    3 ≤ p.sumcheckRounds.size ∧ p.sumcheckRounds.size ≤ 31 ∧
    -- Three projected rows, nonempty data after the mask bank, and a full key stride.
    linear.size = 3 ∧
    (let width := linear[0]!.size / 64
     let bank := bankWidth p.profileTag (p.sumcheckRounds.size - 1)
     linear[0]!.size = width * 64 ∧ linear[1]!.size = width * 64 ∧
     linear[2]!.size = width * 64 ∧ key.size % (26 * 64) = 0 ∧
     bank < width ∧ width ≤ 208 + bank ∧ width ≤ key.size / (26 * 64)) ∧
    -- 2. Canonical field & 42-bit root encodings
    p.rootCommitment.size = profileRank p.profileTag * 64 ∧
    (∀ i, i < p.rootCommitment.size → (atW p.rootCommitment i).toNat < 2 ^ 42) ∧
    p.linearTieRings.size = 192 ∧ Canonical p.linearTieRings 192 ∧
    -- 3. Constant-term tie equation in `F_{P60}` for all 3 ties
    rhs.size = 3 ∧ Canonical rhs 3 ∧
    (∀ j, j < 3 →
      sumFq P60 8 (fun s => Fin.ofNat P60 (atW p.linearTieRings (j * 64 + 8 * s)).toNat) =
        Fin.ofNat P60 8 * Fin.ofNat P60 (atW rhs j).toNat) ∧
    -- 4. Evaluation-form quadratic sumcheck acceptance in `Slot.E = F_{P60^8}` (`2 ≤ rounds ≤ 30`)
    (let numRounds := p.sumcheckRounds.size - 1
     let tr0 := beginTranscriptV2 p
     let (gamma, tr1) := tr0.drawSlot8 "rows".toUTF8
     let width := linear[0]!.size / 64
     let rank := profileRank p.profileTag
     let k := profileRiceK p.profileTag
     let bound := 2 * (width + rank) * 64 * (2 ^ (2 * k))
     gamma.size = 8 ∧
     ∃ finalW tr2 tr4 lift rest1 hint riceBytes z normZ high normHint,
       runSumcheckV2 p.sumcheckRounds numRounds 0 (Array.replicate 8 0) tr1 = some (finalW, tr2) ∧
       SumcheckV2Accepts p.sumcheckRounds numRounds 0 0 tr1 (Leaf.read finalW) tr2 ∧
       drawProjectMixes ((tr2.absorbSlot8 p.sumcheckRounds[numRounds]!.1).absorbSlot8
         p.sumcheckRounds[numRounds]!.2) 9 = some tr4 ∧
       -- 5. Signed mod-4 lift (`|c_i| ≤ 31`, Lyubashevsky–Seiler unit when nonzero) & Q30 operator bound
       unpackLiftV2 p.schnorrDigest p.riceResponse = some (lift, rest1) ∧
       lift.size = 64 ∧
       (∀ i, i < 64 → (-31 : Int) ≤ lift[i]! ∧ lift[i]! ≤ 31 ∧ lift[i]! % 4 = mod4Label p.schnorrDigest i) ∧
       ((∃ i : Fin 64, liftPoly lift i ≠ 0) → IsUnitChallengeV2 lift) ∧
       operatorBoundDirectV2 lift (profileMaxOp p.profileTag) = true ∧
       -- 6. Unbounded Rice response & carry-hint norm bounds
       splitHintV2 rest1 rank = some (hint, riceBytes) ∧
       riceUnpackV2 riceBytes (width * 64) k (12 * (2 ^ k)) bound = some (z, normZ) ∧
       z.size = width * 64 ∧
       (∀ x ∈ z.toList, x.natAbs ≤ 12 * (2 ^ k)) ∧
       normZ = energyInt z ∧
       (let zSlots := intsToSlotRingsAux z width 0 (Array.emptyWithCapacity (width * 64))
        let cSlots := intsToSlotRingsAux lift 1 0 (Array.emptyWithCapacity 64)
        let expRoots := expandRootsAll p.rootCommitment rank 0 (Array.emptyWithCapacity (rank * 64))
        let stride := key.size / (26 * 64)
        let base := recoverRowsV2 key zSlots expRoots cSlots stride rank width
        let anchor := (tr4.absorbRings "linear".toUTF8 p.linearTieRings |>.squeezeDigest "terminal".toUTF8).1
        let tieNonce := tieNoncesV2 linear zSlots p.linearTieRings cSlots width
        useHintV2 base hint rank (k + 2) = some (high, normHint) ∧
        high.size = rank * 64 ∧
        normHint = hintEnergy base high (k + 2) (rank * 64) ∧
        energyInt z + hintEnergy base high (k + 2) (rank * 64) ≤ bound ∧
        -- 7. Keyed-BLAKE3 Schnorr nonce digest binding
        nonceV2 anchor high tieNonce = p.schnorrDigest))

private theorem parseSplf60V2_sound {proof : ByteArray} {p : ParsedSplf60V2}
    (h : parseSplf60V2 proof = some p) :
    proof.extract 0 8 = splf60Magic ∧
    1 ≤ p.profileTag ∧ p.profileTag ≤ 4 ∧
    p.columns = 1 ∧
    1 ≤ p.tables.size ∧ proof.size < directSizeLimit p.tables.size ∧
    (∀ i, i < p.tables.size → p.tables[i]!.tableIdx = i ∧ p.tables[i]!.packRows ≠ 0) ∧
    p.cascadeCount = 0 ∧
    1 ≤ p.sumcheckRounds.size ∧ p.sumcheckRounds.size ≤ 31 ∧
    p.rootCommitment.size = profileRank p.profileTag * 64 ∧
    (∀ i, i < p.rootCommitment.size → (atW p.rootCommitment i).toNat < 2 ^ 42) ∧
    p.linearTieRings.size = 192 ∧ Canonical p.linearTieRings 192 ∧
    ∀ i, i < p.sumcheckRounds.size →
      Leaf.Has p.sumcheckRounds[i]!.1 (Leaf.read p.sumcheckRounds[i]!.1) ∧
      Leaf.Has p.sumcheckRounds[i]!.2 (Leaf.read p.sumcheckRounds[i]!.2) := by
  unfold parseSplf60V2 at h
  have opt_guard : ∀ {α : Type} {P : Prop} [Decidable P] {f : Unit → Option α} {x : α},
      (guard P >>= f) = some x → P ∧ f () = some x := by
    intro α P _ f x hg
    by_cases hp : P
    · simp [guard, hp, bind, pure] at hg; exact ⟨hp, hg⟩
    · simp [guard, hp, bind, failure] at hg
  obtain ⟨_, h⟩ := opt_guard h
  obtain ⟨hmag, h⟩ := opt_guard h
  obtain ⟨hprof, h⟩ := opt_guard h
  obtain ⟨_, h⟩ := opt_guard h
  obtain ⟨htabg, h⟩ := opt_guard h
  cases htabs : parseTablesV2 proof (read16 proof 74) 0 76 (Array.emptyWithCapacity (read16 proof 74)) with
  | none => rw [htabs] at h; cases h
  | some tables =>
    rw [htabs] at h; dsimp only [Bind.bind, Option.bind] at h
    obtain ⟨_, h⟩ := opt_guard h
    obtain ⟨hpairg, h⟩ := opt_guard h
    cases hsc : parseSumcheckPairsV2 proof (read16 proof (76 + 48 * read16 proof 74 + profileRank (proof.get! 72).toNat * 336))
        (76 + 48 * read16 proof 74 + profileRank (proof.get! 72).toNat * 336 + 2)
        (Array.emptyWithCapacity (read16 proof (76 + 48 * read16 proof 74 + profileRank (proof.get! 72).toNat * 336))) with
    | none => rw [hsc] at h; cases h
    | some sc =>
      rw [hsc] at h; dsimp only [Bind.bind, Option.bind] at h
      obtain ⟨hcasc, h⟩ := opt_guard h
      obtain ⟨_, h⟩ := opt_guard h
      cases hties : unpackFieldPairs proof 96
          (76 + 48 * read16 proof 74 + profileRank (proof.get! 72).toNat * 336 + 2 +
            120 * read16 proof (76 + 48 * read16 proof 74 + profileRank (proof.get! 72).toNat * 336) + 2)
          (Array.emptyWithCapacity 192) with
      | none => rw [hties] at h; cases h
      | some ties =>
        rw [hties] at h; dsimp only [Bind.bind, Option.bind] at h
        obtain ⟨_, h⟩ := opt_guard h
        dsimp only [Pure.pure] at h
        injection h with h
        subst h
        obtain ⟨htsz, htb⟩ := parseTablesV2_sound proof (read16 proof 74) 0 76
          (Array.emptyWithCapacity (read16 proof 74)) tables (fun i hi => by simp at hi) rfl htabs
        obtain ⟨hscsz, hscb⟩ := parseSumcheckPairsV2_sound proof _ _
          (Array.emptyWithCapacity (read16 proof (76 + 48 * read16 proof 74 + profileRank (proof.get! 72).toNat * 336)))
          sc (fun i hi => by simp at hi) hsc
        obtain ⟨hrootsz, hrootb⟩ := unpackRootGroups_bounds proof (profileRank (proof.get! 72).toNat * 16)
          (76 + 48 * read16 proof 74) (Array.emptyWithCapacity (profileRank (proof.get! 72).toNat * 64))
          (fun i hi => by simp at hi)
        obtain ⟨htiesz, htiec⟩ := unpackFieldPairs_sound proof 96 _ (Array.emptyWithCapacity 192) ties
          (fun i hi => by simp at hi) hties
        simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at hprof htabg hpairg hcasc
        have htsz' : tables.size = read16 proof 74 := by simpa using htsz
        have hscsz' : sc.size = read16 proof (76 + 48 * read16 proof 74 + profileRank (proof.get! 72).toNat * 336) := by
          simpa using hscsz
        have hrootsz' : (unpackRootGroups proof (profileRank (proof.get! 72).toNat * 16) (76 + 48 * read16 proof 74)
            (Array.emptyWithCapacity (profileRank (proof.get! 72).toNat * 64))).size =
            profileRank (proof.get! 72).toNat * 64 := by
          have : (Array.emptyWithCapacity (α := UInt64) (profileRank (proof.get! 72).toNat * 64)).size = 0 := rfl
          omega
        have htiesz' : ties.size = 192 := by simpa using htiesz
        exact ⟨eqBytes hmag, hprof.1, hprof.2, rfl, htsz'.symm ▸ htabg.1.1, htsz'.symm ▸ htabg.1.2,
          htb, hcasc, hscsz'.symm ▸ hpairg.1.1, hscsz'.symm ▸ hpairg.1.2,
          hrootsz', hrootb, htiesz', htiesz' ▸ htiec, hscb⟩

private theorem propReject {P : Prop} [Decidable P] {b : Bool}
    (h : (if P then false else b) = true) : ¬ P ∧ b = true := by
  by_cases hp : P <;> simp_all

/-- **Main Refinement & Soundness Theorem for `SPLF60\x02\x00`**:
    If the executable `UInt64` verifier `verifySplf60V2` accepts a byte receipt, then the receipt
    carries the `SPLF60\x02\x00` magic, direct 1-column framing (`2 ≤ rounds ≤ 30`, zero trailing
    bytes), canonical `< P60` field and 42-bit root encodings, exact `F_{P60}` constant-term tie
    checks, exact tower-field `Slot.E = F_{P60^8}` evaluation-form quadratic sumcheck acceptance,
    signed mod-4 challenge lift (`|c_i| ≤ 31`, Lyubashevsky–Seiler unit in `R_60` when nonzero,
    Q30 operator bound), exact unbounded integer Rice + carry-hint `ℓ₂²` norm bound, and
    keyed-BLAKE3 Schnorr nonce binding. -/
theorem verifySplf60V2_sound {key : Words} {linear : Array Words} {rhs : Words}
    {proof : ByteArray} (h : verifySplf60V2 key linear rhs proof == true) :
    Splf60V2Acceptance key linear rhs proof := by
  have ok := beq_iff_eq.mp h
  unfold verifySplf60V2 at ok
  cases hp : parseSplf60V2 proof with
  | none => rw [hp] at ok; cases ok
  | some p =>
    rw [hp] at ok
    dsimp only at ok
    obtain ⟨hmag, hp1, hp4, hcol, htab1, hszlim, htabok, hcasc, _, hsc31,
      hrootsz, hrootb, htiesz, htiec, hscb⟩ := parseSplf60V2_sound hp
    obtain ⟨shape, ok⟩ := guardReject ok
    obtain ⟨widths, ok⟩ := guardReject ok
    obtain ⟨stride, ok⟩ := propReject ok
    simp only [Bool.or_eq_true, bne_iff_ne, decide_eq_true_eq, _root_.not_or, not_not] at shape widths
    obtain ⟨⟨rows, rounds⟩, summaries⟩ := shape
    obtain ⟨⟨⟨⟨⟨row₀, row₁⟩, row₂⟩, bank⟩, data⟩, full⟩ := widths
    obtain ⟨hconst, ok⟩ := guardReject ok
    have hconst_t : checkConstantsV2 p.linearTieRings rhs = true := by
      cases hc : checkConstantsV2 p.linearTieRings rhs
      · rw [hc] at hconst; exact absurd rfl hconst
      · rfl
    obtain ⟨hrhs_sz, hrhs_c, hties_eq⟩ := checkConstantsV2_sound p.linearTieRings rhs htiec hconst_t
    cases hgam : (beginTranscriptV2 p).drawSlot8 "rows".toUTF8 with
    | mk gamma tr1 =>
      rw [hgam] at ok
      dsimp only at ok
      obtain ⟨hgnne, ok⟩ := guardReject ok
      have hg8 : gamma.size = 8 := by
        by_cases h8 : gamma.size = 8
        · exact h8
        · exact absurd (bne_iff_ne.mpr h8) hgnne
      cases hrun : runSumcheckV2 p.sumcheckRounds (p.sumcheckRounds.size - 1) 0 (Array.replicate 8 0) tr1 with
      | none => rw [hrun] at ok; cases ok
      | some scRes =>
        rcases scRes with ⟨finalW, tr2⟩
        rw [hrun] at ok
        dsimp only at ok
        cases hmix : drawProjectMixes ((tr2.absorbSlot8 p.sumcheckRounds[p.sumcheckRounds.size - 1]!.1).absorbSlot8
            p.sumcheckRounds[p.sumcheckRounds.size - 1]!.2) 9 with
        | none => rw [hmix] at ok; cases ok
        | some tr4 =>
          rw [hmix] at ok
          dsimp only at ok
          cases hlift : unpackLiftV2 p.schnorrDigest p.riceResponse with
          | none => rw [hlift] at ok; cases ok
          | some liftRes =>
            rcases liftRes with ⟨lift, rest1⟩
            rw [hlift] at ok
            dsimp only at ok
            obtain ⟨hop_nb, ok⟩ := guardReject ok
            have hop : operatorBoundDirectV2 lift (profileMaxOp p.profileTag) = true := by
              cases hc : operatorBoundDirectV2 lift (profileMaxOp p.profileTag)
              · rw [hc] at hop_nb; exact absurd rfl hop_nb
              · rfl
            cases hsp : splitHintV2 rest1 (profileRank p.profileTag) with
            | none => rw [hsp] at ok; cases ok
            | some spRes =>
              rcases spRes with ⟨hint, riceBytes⟩
              rw [hsp] at ok
              dsimp only at ok
              cases hrice : riceUnpackV2 riceBytes (linear[0]!.size / 64 * 64)
                  (profileRiceK p.profileTag) (12 * 2 ^ profileRiceK p.profileTag)
                  (2 * (linear[0]!.size / 64 + profileRank p.profileTag) * 64 *
                    2 ^ (2 * profileRiceK p.profileTag)) with
              | none => rw [hrice] at ok; cases ok
              | some riceRes =>
                rcases riceRes with ⟨z, normZ⟩
                rw [hrice] at ok
                dsimp only at ok
                cases hhint : useHintV2
                    (recoverRowsV2 key
                      (intsToSlotRingsAux z (linear[0]!.size / 64) 0 (Array.emptyWithCapacity (linear[0]!.size / 64 * 64)))
                      (expandRootsAll p.rootCommitment (profileRank p.profileTag) 0 (Array.emptyWithCapacity (profileRank p.profileTag * 64)))
                      (intsToSlotRingsAux lift 1 0 (Array.emptyWithCapacity 64))
                      (key.size / (26 * 64)) (profileRank p.profileTag) (linear[0]!.size / 64))
                    hint (profileRank p.profileTag) (profileRiceK p.profileTag + 2) with
                | none => rw [hhint] at ok; cases ok
                | some hintRes =>
                  rcases hintRes with ⟨high, normHint⟩
                  rw [hhint] at ok
                  dsimp only at ok
                  obtain ⟨hnbnd, hnonce⟩ := propReject ok
                  have hle_bnd : normZ + normHint ≤
                      2 * (linear[0]!.size / 64 + profileRank p.profileTag) * 64 *
                        2 ^ (2 * profileRiceK p.profileTag) := Nat.le_of_not_lt hnbnd
                  have hzero_has : Leaf.Has (Array.replicate 8 0) 0 := by
                    refine ⟨Array.size_replicate .., fun i hi => ?_⟩
                    rw [Leaf.at_eq _ i (by simpa using hi), Array.getElem_replicate]
                    rcases Leaf.slotCases i hi with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> rfl
                  have hsc_acc := (runSumcheckV2_sound p.sumcheckRounds (p.sumcheckRounds.size - 1) 0
                    (Array.replicate 8 0) finalW 0 tr1 tr2
                    (fun i _ hi => hscb i (by omega)) hzero_has hrun).2
                  obtain ⟨hlift_sz, hlift_bd, hlift_unit⟩ := unpackLiftV2_sound hlift
                  obtain ⟨hz_sz, hz_bd, hnz_eq, _⟩ := riceUnpackV2_sound hrice
                  have hdrop_le : profileRiceK p.profileTag + 2 ≤ 60 := by
                    unfold profileRiceK
                    repeat' split
                    all_goals decide
                  obtain ⟨hhi_sz, _, hnh_eq⟩ := useHintV2_sound hdrop_le hhint
                  refine ⟨p, hp, hmag, hp1, hp4, hcol, htab1, hszlim, htabok, hcasc, summaries,
                    Nat.le_of_not_lt rounds, hsc31, rows, ⟨row₀, row₁, row₂, full, Nat.lt_of_not_ge bank,
                    Nat.le_of_not_lt data, Nat.le_of_not_lt stride⟩, hrootsz, hrootb, htiesz, htiec,
                    hrhs_sz, hrhs_c, hties_eq, ?_⟩
                  dsimp only
                  rw [hgam]
                  refine ⟨hg8, finalW, tr2, tr4, lift, rest1, hint, riceBytes, z, normZ, high, normHint,
                    hrun, hsc_acc, hmix, hlift, hlift_sz, hlift_bd, hlift_unit, hop, hsp, hrice,
                    hz_sz, hz_bd, hnz_eq, hhint, hhi_sz, hnh_eq, ?_, eqBytes hnonce⟩
                  rw [← hnz_eq, ← hnh_eq]
                  exact hle_bnd

end Proofs

end Splf60V2

/-- Exported executable `SPLF60\x02\x00` direct 1-column verifier entrypoint. -/
abbrev sinterVerifySplf60V2 := Splf60V2.verifySplf60V2

/-- Exported refinement & soundness theorem for `SPLF60\x02\x00` direct 1-column receipts. -/
theorem sinterVerifySplf60V2_sound {key : Words} {linear : Array Words} {rhs : Words}
    {proof : ByteArray} (h : sinterVerifySplf60V2 key linear rhs proof == true) :
    Splf60V2.Splf60V2Acceptance key linear rhs proof :=
  Splf60V2.verifySplf60V2_sound h

end Spliff.SinterVerifier
