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
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, counter.toUInt32, 0,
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

/-- Split at the largest complete left subtree. The bound of 16 chunks
covers the entire transcript through the terminal image, including domain. -/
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

def hash (b : ByteArray) : ByteArray :=
  output (tree (pad 64 b) 0 4 0 b.size 8) 8 (ByteArray.emptyWithCapacity 32)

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

end Spliff.SinterVerifier
