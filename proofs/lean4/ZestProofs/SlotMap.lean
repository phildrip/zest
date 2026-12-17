/-!
# Formal Verification of `lib/std/zest/slot_map.zest`

Why: `SlotMap(T)` is Zest's generational arena backing handles across the
standard library. Its memory safety and ABA immunity depend on four core
invariants:
1. 32-bit packed `Handle` encoding `(index : u20, gen : u12)` is a lossless bijection.
2. `remove(h)` advances or retires (`0xFFF -> 0`) the slot's generation so the
   stale handle `h` can NEVER resolve again — even after the slot is reused.
3. `insert(v)` returns a valid handle whose `get` yields `some v` and increases `len` by 1.
4. Every `get` / `remove` access stays strictly within `[0, capacity)` and rejects
   the invalid sentinel `gen = 0`.

How: Models `Handle`, `SlotMeta` + payload (`SlotEntry`), and `SlotMap` directly
matching `lib/std/zest/slot_map.zest` using Lean 4's core `BitVec` and `List`,
with all proofs checked strictly by Lean's kernel (zero `sorry`s).
-/

namespace ZestProofs.SlotMap

/-- Maximum valid 12-bit generation (`2^12 - 1 = 4095`), matching `slot_map.zest`. -/
def maxGen : BitVec 12 := 0xFFF#12

/--
Typed 32-bit generational handle (`index : u20`, `gen : u12`), matching
`Handle(T)` in `lib/std/zest/slot_map.zest`.
-/
structure Handle where
  index : BitVec 20
  gen   : BitVec 12
  deriving DecidableEq, Repr

/--
Packs `(index : BitVec 20, gen : BitVec 12)` into a 32-bit word with `index` in
bits `[0..19]` and `gen` in bits `[20..31]`, matching Zig's `packed struct(u32)`.
-/
def packHandle (h : Handle) : BitVec 32 :=
  (BitVec.zeroExtend 32 h.gen <<< 20) ||| BitVec.zeroExtend 32 h.index

/--
Unpacks a 32-bit word into `(index : BitVec 20, gen : BitVec 12)`.
-/
def unpackHandle (w : BitVec 32) : Handle where
  index := BitVec.truncate 20 w
  gen   := BitVec.truncate 12 (w >>> 20)

/--
**Theorem 1a (`handle_roundtrip_unpack_pack`) — `unpack (pack h) = h`.**

Why: Guarantees storing a `Handle` as a `u32` (e.g., in atomic slots, queues,
or FFI boundaries) loses zero index or generation bits.
How: Proves `index` and `gen` components equal bit-by-bit via `BitVec.eq_of_getLsbD_eq`.
-/
theorem handle_roundtrip_unpack_pack (h : Handle) :
    unpackHandle (packHandle h) = h := by
  cases h with
  | mk idx g =>
    unfold unpackHandle packHandle
    congr 1
    · apply BitVec.eq_of_getLsbD_eq
      intro i hi
      simp only [BitVec.getLsbD_setWidth, BitVec.getLsbD_or, BitVec.getLsbD_shiftLeft,
        decide_eq_true hi, decide_eq_true (by omega : i < 32),
        Bool.true_and, Bool.not_true, Bool.false_and, Bool.false_or]
    · apply BitVec.eq_of_getLsbD_eq
      intro i hi
      have hidx : idx.getLsbD (20 + i) = false := BitVec.getLsbD_of_ge idx _ (by omega)
      simp only [BitVec.getLsbD_setWidth, BitVec.getLsbD_ushiftRight, BitVec.getLsbD_or,
        BitVec.getLsbD_shiftLeft, decide_eq_true hi, decide_eq_true (by omega : i < 32),
        decide_eq_true (by omega : 20 + i < 32),
        decide_eq_false (by omega : ¬(20 + i < 20)), (by omega : 20 + i - 20 = i),
        hidx, Bool.true_and, Bool.not_false, Bool.and_false, Bool.or_false]

/--
**Theorem 1b (`handle_roundtrip_pack_unpack`) — `pack (unpack w) = w`.**

Why: Completes the bijection proof between `BitVec 32` and `Handle`, showing
no padding or reserved bits are lost or corrupted on round-trip.
How: Splits bit index `i < 32` into the low 20-bit index lane (`i < 20`) and
high 12-bit generation lane (`20 ≤ i < 32`).
-/
theorem handle_roundtrip_pack_unpack (w : BitVec 32) :
    packHandle (unpackHandle w) = w := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  unfold packHandle unpackHandle
  simp only [BitVec.getLsbD_or, BitVec.getLsbD_shiftLeft, BitVec.getLsbD_setWidth,
    BitVec.getLsbD_ushiftRight]
  by_cases hlt : i < 20
  · simp only [decide_eq_true hlt, decide_eq_true hi,
      Bool.not_true, Bool.false_and, Bool.false_or, Bool.true_and]
  · simp only [decide_eq_false hlt, decide_eq_true hi,
      decide_eq_true (by omega : i - 20 < 32), decide_eq_true (by omega : i - 20 < 12),
      (by omega : 20 + (i - 20) = i),
      Bool.not_false, Bool.true_and, Bool.false_and, Bool.or_false]

/--
Per-slot state combining `SlotMeta` (`gen`, `occupied = value.isSome`) with
the optional payload `α`.
-/
structure SlotEntry (α : Type) where
  gen   : BitVec 12
  value : Option α
  deriving DecidableEq, Repr

/--
Generation transition matching `releaseOccupiedSlot` in `slot_map.zest`:
- If `g == maxGen` (`0xFFF`), retires the slot permanently (`gen = 0`).
- Otherwise increments `g + 1` (strictly without wrapping to `0`).
-/
def nextGenOrRetire (g : BitVec 12) : BitVec 12 :=
  if g == maxGen then 0#12 else g + 1#12

/--
Helper: `nextGenOrRetire g` is NEVER equal to `g` for any valid `g ≠ 0#12`.

Why: Core arithmetic lemma underpinning generational ABA immunity.
How: Splits on `g == maxGen`; if `maxGen`, `0 ≠ 0xFFF`; otherwise `g.toNat < 4095`,
so `(g + 1).toNat = g.toNat + 1 ≠ g.toNat`.
-/
theorem nextGenOrRetire_ne_self (g : BitVec 12) :
    nextGenOrRetire g ≠ g := by
  unfold nextGenOrRetire
  split
  · next heq =>
    have hg : g = maxGen := eq_of_beq heq
    rw [hg]
    decide
  · next hne =>
    intro hsame
    have h1 : (g + 1#12).toNat = g.toNat := congrArg BitVec.toNat hsame
    have hlt : g.toNat < 4095 := by
      have hbound := g.isLt
      have hnotmax : g ≠ maxGen := by
        intro heq
        exact hne (by simp [heq])
      have hne_nat : g.toNat ≠ 4095 := by
        intro hnat
        apply hnotmax
        apply BitVec.eq_of_toNat_eq
        exact hnat
      omega
    rw [BitVec.toNat_add] at h1
    simp only [BitVec.toNat_ofNat, Nat.reducePow, Nat.reduceMod] at h1
    rw [Nat.mod_eq_of_lt (by omega)] at h1
    omega

/--
Functional model of `std.zest.SlotMap(α)` storing flat slot entries and live count.
-/
structure SlotMap (α : Type) where
  slots : List (SlotEntry α)
  len   : Nat
  deriving Repr

/--
O(1) generational lookup matching `isValidSlot` + payload fetch in `slot_map.zest`.
Rejects `gen == 0`, out-of-bounds indices, unoccupied slots, and generation mismatches.
-/
def SlotMap.get {α : Type} (m : SlotMap α) (h : Handle) : Option α :=
  if h.gen == 0#12 then
    none
  else
    match m.slots[h.index.toNat]? with
    | none => none
    | some entry =>
      if entry.gen == h.gen then entry.value else none

/--
Removes the element addressed by `h` if live and matching generation, transitioning
the slot via `nextGenOrRetire` (retiring at `maxGen`, otherwise incrementing `gen`)
and decrementing `len`.
-/
def SlotMap.remove {α : Type} (m : SlotMap α) (h : Handle) : SlotMap α × Option α :=
  if h.gen == 0#12 then
    (m, none)
  else
    match m.slots[h.index.toNat]? with
    | none => (m, none)
    | some entry =>
      if entry.gen == h.gen then
        match entry.value with
        | none => (m, none)
        | some v =>
          let updated : SlotEntry α := { gen := nextGenOrRetire entry.gen, value := none }
          ({ slots := m.slots.set h.index.toNat updated, len := m.len - 1 }, some v)
      else
        (m, none)

/--
Inserts a new value `v` by appending a fresh slot at index `m.slots.length` with
initial generation `1`, matching `SlotMap.insert` on the fresh-slot path.
-/
def SlotMap.insertNew {α : Type} (m : SlotMap α) (v : α) : SlotMap α × Handle :=
  let idx : BitVec 20 := BitVec.ofNat 20 m.slots.length
  let entry : SlotEntry α := { gen := 1#12, value := some v }
  let m' : SlotMap α := { slots := m.slots ++ [entry], len := m.len + 1 }
  (m', { index := idx, gen := 1#12 })

/--
Inserts a value `v` into an existing unoccupied, non-retired slot `idx`
(`entry.gen ≠ 0`, `entry.value = none`), matching `occupyFreeSlot` in `slot_map.zest`.
-/
def SlotMap.insertReuse {α : Type} (m : SlotMap α) (idx : Nat) (v : α) :
    Option (SlotMap α × Handle) :=
  match m.slots[idx]? with
  | none => none
  | some entry =>
    if entry.gen == 0#12 || entry.value.isSome then
      none
    else
      let updated : SlotEntry α := { gen := entry.gen, value := some v }
      let h : Handle := { index := BitVec.ofNat 20 idx, gen := entry.gen }
      some ({ slots := m.slots.set idx updated, len := m.len + 1 }, h)

/--
**Theorem 2 (`stale_handle_rejected`) — Generational ABA Safety.**

Why: Guarantees that once `remove(h)` succeeds on handle `h`, any subsequent
`get(h)` on the returned map ALWAYS returns `none`. Even if the slot is later
reused via `insertReuse`, its generation has already changed (`nextGenOrRetire g ≠ g`),
so the stale handle `h` can NEVER read the new occupant.
How: Unfolds `remove` and `get`, uses `List.getElem?_set_self` to inspect the
updated slot, and closes via `nextGenOrRetire_ne_self`.
-/
theorem stale_handle_rejected {α : Type} (m : SlotMap α) (h : Handle)
    (m' : SlotMap α) (v : α)
    (hrem : m.remove h = (m', some v)) :
    m'.get h = none := by
  unfold SlotMap.remove at hrem
  split at hrem
  · simp at hrem
  · next hgen_nz =>
    cases hslot : m.slots[h.index.toNat]? with
    | none => simp [hslot] at hrem
    | some entry =>
      simp only [hslot] at hrem
      split at hrem
      · next hgeq =>
        cases hval : entry.value with
        | none => simp [hval] at hrem
        | some val =>
          simp only [hval, Prod.mk.injEq, Option.some.injEq] at hrem
          rcases hrem with ⟨rfl, rfl⟩
          have hlt : h.index.toNat < m.slots.length :=
            Nat.lt_of_not_le fun hge => by
              rw [List.getElem?_eq_none hge] at hslot
              cases hslot
          unfold SlotMap.get
          simp only [hgen_nz, Bool.false_eq_true, ↓reduceIte,
            List.getElem?_set_self hlt]
          have hne : nextGenOrRetire entry.gen ≠ h.gen := by
            have heq : entry.gen = h.gen := eq_of_beq hgeq
            rw [← heq]
            exact nextGenOrRetire_ne_self entry.gen
          have hbeq_false : (nextGenOrRetire entry.gen == h.gen) = false := beq_false_of_ne hne
          simp [hbeq_false]
      · simp at hrem

/--
**Theorem 2b (`stale_handle_rejected_after_reuse`) — ABA Immunity Across Slot Reuse.**

Why: Proves the stronger ABA property: after `remove(h)` succeeds AND the freed
slot is immediately re-occupied with a new value `v2` via `insertReuse`, the old
stale handle `h` STILL returns `none`!
How: The reused slot inherits `nextGenOrRetire entry.gen ≠ h.gen`, so `get h`
fails the generation equality check.
-/
theorem stale_handle_rejected_after_reuse {α : Type} (m : SlotMap α) (h : Handle)
    (m1 m2 : SlotMap α) (v1 v2 : α) (h2 : Handle)
    (hrem : m.remove h = (m1, some v1))
    (hreuse : m1.insertReuse h.index.toNat v2 = some (m2, h2)) :
    m2.get h = none := by
  unfold SlotMap.remove at hrem
  split at hrem
  · simp at hrem
  · next hgen_nz =>
    cases hslot : m.slots[h.index.toNat]? with
    | none => simp [hslot] at hrem
    | some entry =>
      simp only [hslot] at hrem
      split at hrem
      · next hgeq =>
        cases hval : entry.value with
        | none => simp [hval] at hrem
        | some val =>
          simp only [hval, Prod.mk.injEq, Option.some.injEq] at hrem
          rcases hrem with ⟨rfl, rfl⟩
          have hlt : h.index.toNat < m.slots.length :=
            Nat.lt_of_not_le fun hge => by
              rw [List.getElem?_eq_none hge] at hslot
              cases hslot
          unfold SlotMap.insertReuse at hreuse
          simp only [List.getElem?_set_self hlt] at hreuse
          split at hreuse
          · cases hreuse
          · simp only [Option.some.injEq, Prod.mk.injEq] at hreuse
            rcases hreuse with ⟨rfl, rfl⟩
            have hlt1 : h.index.toNat < (m.slots.set h.index.toNat { gen := nextGenOrRetire entry.gen, value := none }).length := by
              simp [hlt]
            unfold SlotMap.get
            simp only [hgen_nz, Bool.false_eq_true, ↓reduceIte,
              List.getElem?_set_self hlt1]
            have hne : nextGenOrRetire entry.gen ≠ h.gen := by
              have heq : entry.gen = h.gen := eq_of_beq hgeq
              rw [← heq]
              exact nextGenOrRetire_ne_self entry.gen
            have hbeq_false : (nextGenOrRetire entry.gen == h.gen) = false := beq_false_of_ne hne
            simp [hbeq_false]
      · simp at hrem

/--
**Theorem 3 (`live_handle_returns_value`) — `insertNew` Functional Correctness.**

Why: Proves that inserting `v` into a map within 20-bit capacity (`slots.length < 2^20`)
produces a valid handle `h` such that `m'.get h = some v` and `m'.len = m.len + 1`.
How: Evaluates `BitVec.ofNat 20 m.slots.length` without wraparound using `hcap`,
then resolves `(m.slots ++ [entry])[m.slots.length]? = some entry`.
-/
theorem live_handle_returns_value {α : Type} (m : SlotMap α) (v : α)
    (hcap : m.slots.length < 2 ^ 20) :
    let res := m.insertNew v
    res.1.get res.2 = some v ∧ res.1.len = m.len + 1 := by
  simp only [SlotMap.insertNew, SlotMap.get]
  constructor
  · have hidx : (BitVec.ofNat 20 m.slots.length).toNat = m.slots.length := by
      simp [BitVec.toNat_ofNat, Nat.mod_eq_of_lt hcap]
    simp [hidx]
  · trivial

/--
**Theorem 4 (`slot_bounds_safe`) — Strict Capacity Bounds & Invalid-Sentinel Rejection.**

Why: Proves that `get` and `remove` NEVER succeed for an out-of-bounds handle
(`h.index.toNat ≥ m.slots.length`) or an invalid-sentinel handle (`h.gen = 0`).
How: Directly discharges both cases from `List.getElem?_eq_none` and the `gen == 0` guard.
-/
theorem slot_bounds_safe {α : Type} (m : SlotMap α) (h : Handle)
    (hbad : h.gen = 0#12 ∨ m.slots.length ≤ h.index.toNat) :
    m.get h = none ∧ (m.remove h).2 = none := by
  rcases hbad with hz | hoob
  · simp [SlotMap.get, SlotMap.remove, hz]
  · have hnone : m.slots[h.index.toNat]? = none := List.getElem?_eq_none hoob
    unfold SlotMap.get SlotMap.remove
    split <;> simp [hnone]

end ZestProofs.SlotMap
