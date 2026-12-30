-- SPDX-License-Identifier: AGPL-3.0-only
import Slot
import Trjitt.ElfRelocProofs
set_option autoImplicit false
set_option maxHeartbeats 1500000

namespace PM60
open Sinter.Splice Trjitt.Sbpf

attribute [local irreducible] row product dot writeBytesLE

def Apart (p q : Nat) := p + 64 ≤ q ∨ q + 64 ≤ p

def store (b : ByteArray) (p : Nat) (z : Poly) (k : I) :=
  writeBytesLE b (p + 8*k.val) .b8 (.ofNat (z k))

def write (b : ByteArray) (p : Nat) (z : Poly) (ks : List I) :=
  ks.foldl (fun a k => store a p z k) b

@[simp] theorem store_size (b : ByteArray) (p : Nat) (z : Poly) (k : I) :
    (store b p z k).size = b.size := writeBytesLE_size ..

@[simp] theorem write_size (b : ByteArray) (p : Nat) (z : Poly) (ks : List I) :
    (write b p z ks).size = b.size := by
  induction ks generalizing b with
  | nil => rfl
  | cons k ks ih => exact (ih (store b p z k)).trans (store_size b p z k)

theorem read_out (b : ByteArray) (p q : Nat) (v : UInt64) (h : p + 8 ≤ q ∨ q + 8 ≤ p) :
    readU64LE (writeBytesLE b p .b8 v) q = readU64LE b q :=
  Trjitt.ElfReloc.readU64LE_congr fun j hj =>
    writeBytesLE_get!_outside b p .b8 v (idx := q+j)
      (by change q + j < p ∨ p + 8 ≤ q + j; omega)

theorem store_away {p q : Nat} (b : ByteArray) (z : Poly) (k : I) (h : Apart p q) :
    slotAt (store b p z k) q = slotAt b q := by
  funext i
  unfold slotAt value store
  unfold Apart at h
  rw [read_out _ _ _ _ (by omega)]

theorem write_read (b : ByteArray) (p : Nat) (z : Poly) (ks : List I)
    (cap : p + 64 ≤ b.size) (canon : Canon z) (k : I) :
    slotAt (write b p z ks) p k = if k ∈ ks then z k else slotAt b p k := by
  induction ks generalizing b with
  | nil => simp [write]
  | cons i ks ih =>
    change slotAt (write (store b p z i) p z ks) p k = _
    rw [ih (store b p z i) (by simpa using cap)]
    by_cases h : k ∈ ks
    · simp [h]
    simp only [h, List.mem_cons, or_false, ↓reduceIte]
    split
    · subst i
      unfold slotAt value store
      change (Trjitt.ElfReloc.readU64LE _ _).toNat = _
      rw [Trjitt.DiscreteExtRegions.writeBytesLE_b8_eq_writeU64LE,
        Trjitt.ElfReloc.readU64LE_writeU64LE_self _ _ _ (by omega),
        UInt64.toNat_ofNat', Nat.mod_eq_of_lt (by have := canon k; unfold P60 at *; omega)]
    · rename_i ne
      have diff : k.val ≠ i.val := fun e => ne (Fin.ext e)
      unfold slotAt value store
      rw [read_out b (p + 8*i.val) (p + 8*k.val) _ (by omega)]

theorem write_full {p : Nat} {b : ByteArray} {z : Poly} (cap : p + 64 ≤ b.size) (canon : Canon z) :
    slotAt (write b p z (List.finRange 8)) p = z := by
  funext k
  rw [write_read _ _ _ _ cap canon]
  simp

def stage : List I → Code
  | [] => []
  | k::ks => row k ++ (.st 3 (8*k.val) 0 :: stage ks)

def copyBack : List I → Code
  | [] => []
  | k::ks => .ld 0 3 (8*k.val) :: .st 0 (8*k.val) 0 :: copyBack ks

variable {o : Off} {f : File} {x y : Poly}

theorem stage_run (ks : List I) (h : Slots o f x y)
    (a : Apart (o 3) (o 1)) (b : Apart (o 3) (o 2)) :
    Runs o f (stage ks) (fun t => t.mem = write f.mem (o 3) (product8 x y) ks) := by
  induction ks generalizing f with
  | nil => exact ⟨True.intro,rfl⟩
  | cons k ks ih =>
    rw [stage]
    refine seq (row_run k h) ?_
    rintro t ⟨m,v⟩
    let u := tick o t (.st 3 (8*k.val) 0)
    have hu : u.mem = store f.mem (o 3) (product8 x y) k := by
      change writeBytesLE t.mem _ _ (t.r 0) = _
      rw [m,asWord v]; rfl
    have input : Slots o u x y := by
      unfold Slots
      rw [hu, store_size, store_away _ _ _ a, store_away _ _ _ b]
      exact h
    obtain ⟨safe,eq⟩ := ih input
    have cap := h.1 3
    refine ⟨⟨⟨by omega,by rw [m]; omega⟩,safe⟩,?_⟩
    change (exec o u (stage ks)).mem = _
    rw [eq,hu]; rfl

theorem copy_run (ks : List I) (z : Poly) (cap : ∀ i, o i + 64 ≤ f.mem.size)
    (h : slotAt f.mem (o 3) = z) (sep : Apart (o 0) (o 3)) :
    Runs o f (copyBack ks) (fun t => t.mem = write f.mem (o 0) z ks) := by
  induction ks generalizing f with
  | nil => exact ⟨True.intro,rfl⟩
  | cons k ks ih =>
    let t := tick o f (.ld 0 3 (8*k.val))
    let u := tick o t (.st 0 (8*k.val) 0)
    have hu : u.mem = store f.mem (o 0) z k := by
      change writeBytesLE f.mem _ _ (readU64LE f.mem (o 3 + 8*k.val)) = _
      rw [asWord (congrFun h k : (readU64LE f.mem (o 3 + 8*k.val)).toNat = z k)]; rfl
    have cap' : ∀ i, o i + 64 ≤ u.mem.size := by rw [hu, store_size]; exact cap
    have h' : slotAt u.mem (o 3) = z := by rw [hu,store_away _ _ _ sep,h]
    obtain ⟨safe,eq⟩ := ih cap' h'
    have c3 := cap 3
    have c0 := cap 0
    rw [copyBack]
    refine ⟨⟨⟨by omega,by omega⟩,⟨by omega,?_⟩,safe⟩,?_⟩
    · change o 0 + 8*k.val + 8 ≤ f.mem.size; omega
    change (exec o u (copyBack ks)).mem = _
    rw [eq,hu]; rfl

def slotCode := stage (List.finRange 8) ++ copyBack (List.finRange 8)
def slotSpec (o : Off) (b : ByteArray) :=
  let z := product8 (slotAt b (o 1)) (slotAt b (o 2))
  write (write b (o 3) z (List.finRange 8)) (o 0) z (List.finRange 8)

theorem canonical8 (x y : Poly) : Canon (product8 x y) :=
  fun _ => Nat.mod_lt _ (by decide)

theorem slot_correct (h : Slots o f x y)
    (a : Apart (o 3) (o 1)) (b : Apart (o 3) (o 2)) (d : Apart (o 0) (o 3)) :
    Runs o f slotCode (fun t => t.mem = slotSpec o f.mem) := by
  unfold slotCode slotSpec
  rw [h.2.1,h.2.2.1]
  refine seq (stage_run _ h a b) ?_
  intro t ht
  have cap : ∀ i, o i + 64 ≤ t.mem.size := by rw [ht,write_size]; exact h.1
  have z : slotAt t.mem (o 3) = product8 x y := by
    rw [ht]; exact write_full (h.1 3) (canonical8 _ _)
  obtain ⟨safe,e⟩ := copy_run (List.finRange 8) _ cap z d
  exact ⟨safe,by dsimp only; rw [e,ht]⟩

theorem slot_result (o : Off) (b : ByteArray) (cap : o 0 + 64 ≤ b.size) :
    slotAt (slotSpec o b) (o 0) = product8 (slotAt b (o 1)) (slotAt b (o 2)) :=
  write_full (by rw [write_size]; exact cap) (canonical8 _ _)

#trjitt_verify_axioms slot_correct
#trjitt_verify_axioms slot_result
end PM60
