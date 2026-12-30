-- SPDX-License-Identifier: AGPL-3.0-only
import Order

/-! One signed, writable, program-owned order account. The aligned loader
input is read through r8. The heap base stays in r9. All failures precede
the first account store. Local calls reuse the same certified slot body. -/
set_option autoImplicit false
namespace PM60.Order
open Sinter.Splice Trjitt.Sbpf Trjitt.SvmSyscalls

abbrev Text := List Insn
def ld (r p : Reg) (k : Nat) : Insn := .ldx .b8 r p (.ofNat k)
def st (p r : Reg) (k : Nat) : Insn := .stx .b8 p r (.ofNat k)
def ptr (r : Reg) (k : Nat) : Text := [.alu64Reg .mov r 9, .alu64Imm .add r (.ofNat k)]
def require (jump : Insn) (err : Int32) : Text := [jump, .alu64Imm .mov 0 err, .exit]
def checkI (r : Reg) (n : Nat) : Text := require (.jcc64Imm .eq r 2 (.ofNat n)) 1
def each (n : Nat) (f : Nat → Text) := (List.range n).flatMap fun i => f (8*i)
def copy (n dst src : Nat) (p : Reg := 9) :=
  each n fun i => [ld 0 p (src+i), st 9 0 (dst+i)]

def setP : Text := [.alu64Imm .mov 6 1073741824, .alu64Imm .lsh 6 30, .alu64Imm .add 6 (-399)]
def checkCanon (n base : Nat) :=
  each n fun i => [ld 0 9 (base+i)] ++ require (.jcc64Reg .lt 0 6 2) 4

def equal (n x y : Nat) (err : Int32) (p : Reg := 9) : Text :=
  each n fun i => [ld 0 p (x+i), ld 1 p (y+i)] ++ require (.jcc64Reg .eq 0 1 2) err

def shaSplice (n : Nat) : SbpfSplice where
  name := "sol_sha256"
  sliceParams := [
    { name := "descriptor", mode := .mutDisjoint, byteLen := 16, align := 8, ptrPin := .fixed 1 },
    { name := "message", mode := .refSlice, byteLen := n, align := 8, ptrPin := .fixed 4 },
    { name := "digest", mode := .mutDisjoint, byteLen := 32, align := 8, ptrPin := .fixed 3 }]
  fixedClobbers := [0,1,2,3,4,5]
  bodyCuBound := 89 + max 10 (n/2)
  allowsSyscall := true
  pureSpec _ m os := match os with
    | [d,x,y] =>
      let b := writeBytesLE (put m (d+8) n) d .b8 (VADDR_HEAP_V3 + UInt64.ofNat x)
      some ([],blitBytesSlice b y (sha256 (m.extract x (x+n))) 0 32)
    | _ => none
  emitBody _ := [st 1 4 0, .stImm .b8 1 8 (.ofNat n), .alu64Imm .mov 2 1,
    .callSyscall SYS_SOL_SHA256]

def heapLayout : ArenaLayout :=
  (ArenaLayout.allocAll 0 1672 [⟨"order workspace",1672,8⟩]).getD default

/-- The addresses used by each emitted load/store setup are also the
addresses checked by Sinter. An invalid placement compiles to refusal. -/
def weave (sp : SbpfSplice) (regs : SpliceRegBinding) (live : List Reg)
    (offsets : List Nat) (localCall := false) : Text :=
  let refs := (offsets.zip sp.sliceParams).map fun (k,p) => (⟨0,k,p.byteLen⟩ : SliceRef)
  if checkSliceCallSite heapLayout sp.sliceParams refs &&
     checkSpliceWeave sp refs regs live && offsets.length == refs.length then
    (regs.sliceRegs.zip offsets).flatMap (fun (d,k) => ptr d k) ++
      (if localCall then [.callImm 0] else sp.emitBody regs)
  else [.alu64Imm .mov 0 6,.exit]

def shaRegs : SpliceRegBinding := {sliceRegs := [1,4,3]}
def hashCall (src n dst : Nat) : Text :=
  weave (shaSplice n) shaRegs [6,7,8] [984,src,dst]

abbrev orderOff := 584
abbrev roundsOff := 728
abbrev r := 1088
abbrev s := 1152
abbrev claim := 1216
abbrev t := 1280
abbrev u := 1344
abbrev v := 1408
abbrev w := 1472
abbrev aux := 1536
abbrev tmp := 1600
abbrev amount := 1664

def prologue : Text :=
  [.alu64Reg .mov 8 1, .alu64Imm .mov 9 3, .alu64Imm .lsh 9 32, ld 0 8 0] ++ checkI 0 1 ++
  [.ldx .b1 0 8 8] ++ checkI 0 255 ++ [.ldx .b1 0 8 9] ++ checkI 0 1 ++
  [.ldx .b1 0 8 10] ++ checkI 0 1 ++ [.ldx .b1 0 8 11] ++ checkI 0 0 ++
  [ld 0 8 88] ++ checkI 0 stateSize ++ [ld 0 8 (proofOff-8)] ++ checkI 0 proofSize ++
  equal 4 48 (proofOff+proofSize) 1 8 ++
  [ld 0 8 dataOff] ++ checkI 0 tag.toNat ++ [ld 0 8 (dataOff+8)] ++ checkI 0 1 ++
  copy 18 orderOff dataOff 8 ++ copy 72 0 proofOff 8 ++ copy 32 roundsOff (proofOff+576) 8

def accounting : Text :=
  setP ++ [ld 1 9 (orderOff+32),ld 2 9 (orderOff+40)] ++
  require (.jcc64Imm .ne 1 2 0) 2 ++ require (.jcc64Imm .ne 2 2 0) 2 ++
  [.alu64Imm .add 6 (-1), .alu64Reg .div 6 1] ++ require (.jcc64Reg .le 2 6 2) 2 ++
  weave pm60MulSplice scalarRegs [8] [amount,orderOff+32,orderOff+40] ++ setP ++
  [ld 0 9 amount, ld 1 9 (orderOff+16), ld 2 9 (orderOff+24)] ++
  require (.jcc64Reg .ge 1 0 2) 2 ++ [.alu64Reg .add 2 0] ++ require (.jcc64Reg .ge 2 0 2) 2

def derive (j dst : Nat) : Text :=
  let n := 8 + stateSize + (j+1)*128
  ([0,1] : List Nat).flatMap (fun l =>
    [.stImm .b8 9 576 (.ofNat (2*j+l))] ++ hashCall 576 n (dst+32*l)) ++
  each 8 fun i => [ld 0 9 (dst+i), .alu64Reg .mod 0 6, st 9 0 (dst+i)]

def addSub (dst a b : Nat) (sub : Bool := false) : Text :=
  each 8 fun i =>
    [ld 0 9 (a+i), ld 1 9 (b+i)] ++
    (if sub then [.alu64Reg .add 0 6,.alu64Reg .sub 0 1] else [.alu64Reg .add 0 1]) ++
    [.alu64Reg .mod 0 6, st 9 0 (dst+i)]

def mul (dst a b : Nat) : Text :=
  weave pm60Slot8MulSplice slotRegs [] [dst,a,b,tmp] true

def roundCode (q point : Nat) : Text :=
  copy 8 t point ++ [ld 0 9 t,.alu64Reg .add 0 6,.alu64Imm .add 0 (-1),
    .alu64Reg .mod 0 6,st 9 0 t] ++
  mul t t (q+64) ++ addSub u claim q true ++ addSub u u q true ++
  addSub t t u ++ mul t t point ++ addSub claim t q

def interpolate (dst a b point : Nat) : Text :=
  addSub aux b a true ++ mul aux aux point ++ addSub dst a aux

def openTable (dst start : Nat) : Text :=
  interpolate t start (start+64) r ++ interpolate u (start+128) (start+192) r ++
  interpolate dst t u s

def body : Text :=
  prologue ++ accounting ++
  hashCall 0 openingSize 1000 ++ equal 4 1000 (orderOff+48) 3 ++
  checkCanon 8 (orderOff+80) ++ checkCanon 72 0 ++ checkCanon 32 roundsOff ++
  derive 0 r ++ derive 1 s ++ copy 8 claim (orderOff+80) ++
  roundCode roundsOff r ++ roundCode (roundsOff+128) s ++
  openTable v 0 ++ openTable w 256 ++ mul v v w ++ addSub v v 512 ++ equal 8 claim v 5 ++
  [ld 0 9 amount,ld 1 9 (orderOff+16),ld 2 9 (orderOff+24),
   .alu64Reg .sub 1 0,.alu64Reg .add 2 0,
   st 8 1 (dataOff+16),st 8 2 (dataOff+24),.stImm .b8 8 (.ofNat (dataOff+8)) 2,
   .alu64Imm .mov 0 0,.exit]

def slotBody := pm60Slot8MulSplice.emitBody slotRegs

def linkedText : Text :=
  let entry := body.length
  (body.map fun i => match i with | .callImm _ => .callImm entry | _ => i) ++ slotBody ++ [.exit]

/-- Calls need the actual PC in the encoder. No instruction here uses a second slot. -/
def encode (text : Text) : ByteArray := text.foldl (fun bytes insn =>
  pushRawWord bytes (encodeInsnRaw .v3 (bytes.size / 8) insn).1) ByteArray.empty

/-- Each guard skips two instructions on success. The last EXIT is the
return from the entry point. Calls add the slot body and one return. -/
def dynamicInsns := body.length - 2 * (body.filter (· == .exit)).length + 2 +
  (body.filter fun i => match i with | .callImm _ => true | _ => false).length * (slotBody.length + 1)

def syscallUnits := ([576,280,280,408,408] : List Nat).foldl (fun n size => n+85+size/2) 0
def units := dynamicInsns + syscallUnits

end PM60.Order
