/-!
# Formal Verification of `lib/std/zest/uring_sched.zest`

Why: `uring_sched.zest` is the Core Zest scheduler engine for `std.zest.Uring`.
Its concurrency and memory-safety guarantees hinge on:
1. `FiberId` generational packing (`index : u20`, `gen : u12`) and `nextGen`
   ABA safety (never wrapping to the `0` invalid sentinel, never repeating the
   previous generation).
2. `StackClass` monotonicity (`small_4k < medium_8k < large_16k < xl_64k`) and
   budget soundness (`forBudget` selects a class large enough for `budget + 4 KiB`).
3. `PBUF_RING` buffer-ownership & lease invariants:
   - An in-flight ring buffer ID (`bid < 64`) cannot be double-leased; releasing
     returns it cleanly to the available pool.
   - `ProvidedPacketHandle` single-release discipline (`.live -> .released`,
     double-release rejected).
   - `PbufLeaseWord` (`active_leases` in bits `0..15`, `sealed` in bit `16`):
     a buffer is replenished iff `sealed == 1` AND `active_leases` drops to `0`,
     guaranteeing zero premature replenishment under Linux 6.12+ incremental mode.

How: Directly models the types and transition functions from
`lib/std/zest/uring_sched.zest` using Lean 4 core types (zero `sorry`s, zero
extra axioms).
-/

namespace ZestProofs.UringSched

/-! ## 1. `StackClass` Monotonicity & Budget Coverage -/

/--
Discrete page-backed fiber stack size classes from `lib/std/zest/uring_sched.zest`.
-/
inductive StackClass where
  | small_4k  -- 8 KiB virtual slab (4 KiB proven budget + 4 KiB margin)
  | medium_8k -- 16 KiB virtual slab (12 KiB budget + 4 KiB margin)
  | large_16k -- 32 KiB virtual slab (28 KiB budget + 4 KiB margin)
  | xl_64k    -- 64 KiB virtual slab (unbounded fallback)
  deriving DecidableEq, Repr

/-- Ordinal rank `0..3` matching `StackClass.asIndex` (`enum(u2)`). -/
def StackClass.rank : StackClass → Nat
  | .small_4k  => 0
  | .medium_8k => 1
  | .large_16k => 2
  | .xl_64k    => 3

/-- Total usable virtual stack bytes per slot (`StackClass.slabBytes`). -/
def StackClass.slabBytes : StackClass → Nat
  | .small_4k  => 8 * 1024
  | .medium_8k => 16 * 1024
  | .large_16k => 32 * 1024
  | .xl_64k    => 64 * 1024

/-- Conservative call-graph budget ceiling before 4 KiB safety margin (`maxBudgetBytes`). -/
def StackClass.maxBudgetBytes : StackClass → Nat
  | .small_4k  => 4 * 1024
  | .medium_8k => 12 * 1024
  | .large_16k => 28 * 1024
  | .xl_64k    => 64 * 1024

/-- Safety margin (`stack_budget_safety_margin_bytes = 4 KiB`). -/
def safetyMarginBytes : Nat := 4 * 1024

/-- Selects the tightest `StackClass` for a recommended stack size (`forRecommendedStack`). -/
def StackClass.forRecommendedStack (recStackBytes : Nat) : StackClass :=
  if recStackBytes ≤ 8 * 1024 then .small_4k
  else if recStackBytes ≤ 16 * 1024 then .medium_8k
  else if recStackBytes ≤ 32 * 1024 then .large_16k
  else .xl_64k

/-- Selects the tightest `StackClass` for a static call-graph budget (`forBudget`). -/
def StackClass.forBudget (budgetBytes : Nat) : StackClass :=
  StackClass.forRecommendedStack (budgetBytes + safetyMarginBytes)

/--
**Theorem 1 (`stackClass_slabBytes_strict_mono`) — `StackClass.slabBytes` Strict Monotonicity.**

Why: Scheduler slab promotion and budget selection rely on strictly increasing
slab sizes (`8 KiB < 16 KiB < 32 KiB < 64 KiB`) across the 4 enum ranks.
How: Exhaustive case split over `StackClass` discharged by `omega`.
-/
theorem stackClass_slabBytes_strict_mono (a b : StackClass) (h : a.rank < b.rank) :
    a.slabBytes < b.slabBytes := by
  cases a <;> cases b <;> simp [StackClass.rank, StackClass.slabBytes] at h ⊢

/--
**Theorem 2 (`stackClass_maxBudget_strict_mono`) — `StackClass.maxBudgetBytes` Strict Monotonicity.**

Why: Ensures higher stack classes strictly cover larger call-graph budgets
(`4 KiB < 12 KiB < 28 KiB < 64 KiB`).
How: Exhaustive case split over `StackClass`.
-/
theorem stackClass_maxBudget_strict_mono (a b : StackClass) (h : a.rank < b.rank) :
    a.maxBudgetBytes < b.maxBudgetBytes := by
  cases a <;> cases b <;> simp [StackClass.rank, StackClass.maxBudgetBytes] at h ⊢

/--
**Theorem 3 (`stackClass_forBudget_covers`) — Budget + Safety Margin Soundness.**

Why: Guarantees `StackClass.forBudget(b)` ALWAYS picks a slab whose `slabBytes`
is at least `b + 4 KiB` whenever `b + 4 KiB ≤ 64 KiB` (so Page 0 is never overrun).
How: Splits the `if-then-else` chain in `forRecommendedStack` and closes via `omega`.
-/
theorem stackClass_forBudget_covers (budgetBytes : Nat)
    (hfit : budgetBytes + safetyMarginBytes ≤ 64 * 1024) :
    budgetBytes + safetyMarginBytes ≤ (StackClass.forBudget budgetBytes).slabBytes := by
  unfold StackClass.forBudget StackClass.forRecommendedStack
  split
  · next h1 => simpa [StackClass.slabBytes] using h1
  · split
    · next h2 => simpa [StackClass.slabBytes] using h2
    · split
      · next h3 => simpa [StackClass.slabBytes] using h3
      · simpa [StackClass.slabBytes] using hfit

/-! ## 2. `FiberId` Generational Packing & ABA Safety -/

/--
Compact 32-bit generational fiber handle (`index : u20`, `gen : u12`) from
`lib/std/zest/uring_sched.zest`.
-/
structure FiberId where
  raw : BitVec 32
  deriving DecidableEq, Repr

/-- Constructs a `FiberId` from its 20-bit slot index and 12-bit generation. -/
def FiberId.fromParts (idx : BitVec 20) (generation : BitVec 12) : FiberId where
  raw := (BitVec.zeroExtend 32 generation <<< 20) ||| BitVec.zeroExtend 32 idx

/-- Extracts the 20-bit slot index (`FiberId.index`). -/
def FiberId.index (self : FiberId) : BitVec 20 :=
  BitVec.truncate 20 self.raw

/-- Extracts the 12-bit generation counter (`FiberId.gen`). -/
def FiberId.gen (self : FiberId) : BitVec 12 :=
  BitVec.truncate 12 (self.raw >>> 20)

/--
Advances a 12-bit slot generation counter, skipping `0` (`FiberId.nextGen`).
Valid generations cycle strictly through `1..4095`.
-/
def FiberId.nextGen (current : BitVec 12) : BitVec 12 :=
  if current == 0#12 || current == 0xFFF#12 then 1#12 else current + 1#12

/--
**Theorem 4 (`fiberId_nextGen_nonzero`) — `FiberId.nextGen` Never Produces Invalid `0`.**

Why: `gen = 0` is permanently reserved for `FiberId.invalid`. Guaranteeing
`nextGen c ≠ 0` ensures a recycled fiber slot never mints an invalid handle.
How: Splits on `c == 0 || c == 0xFFF`; in the `else` branch, `1 ≤ c.toNat ≤ 4094`,
so `(c + 1).toNat = c.toNat + 1 ∈ [2, 4095]`, strictly non-zero.
-/
theorem fiberId_nextGen_nonzero (c : BitVec 12) :
    FiberId.nextGen c ≠ 0#12 := by
  unfold FiberId.nextGen
  split
  · decide
  · next hne =>
    intro hzero
    have hc_lt : c.toNat < 4095 := by
      have hb := c.isLt
      have hnotmax : c ≠ 0xFFF#12 := by
        intro heq
        exact hne (by simp [heq])
      have hne_nat : c.toNat ≠ 4095 := by
        intro hnat
        exact hnotmax (BitVec.eq_of_toNat_eq hnat)
      omega
    have h1 : (c + 1#12).toNat = 0 := congrArg BitVec.toNat hzero
    rw [BitVec.toNat_add] at h1
    simp only [BitVec.toNat_ofNat, Nat.reducePow, Nat.reduceMod] at h1
    rw [Nat.mod_eq_of_lt (by omega)] at h1
    omega

/--
**Theorem 5 (`fiberId_nextGen_aba_safe`) — `FiberId.nextGen` Strictly Changes Generation.**

Why: Every fiber slot reuse advances `gen := FiberId.nextGen old_gen`. Proving
`nextGen c ≠ c` for all `c : BitVec 12` guarantees stale cross-thread
cancellations or delayed CQE completions carrying an old `FiberId` are rejected
by generation mismatch.
How: Splits on `c == 0 || c == 0xFFF` (both `0 ≠ 1` and `0xFFF ≠ 1`), and in the
increment branch `c.toNat + 1 ≠ c.toNat` without wraparound.
-/
theorem fiberId_nextGen_aba_safe (c : BitVec 12) :
    FiberId.nextGen c ≠ c := by
  unfold FiberId.nextGen
  split
  · next hor =>
    rcases Bool.or_eq_true_iff.mp hor with h0 | hmax
    · have hc : c = 0#12 := eq_of_beq h0
      rw [hc]; decide
    · have hc : c = 0xFFF#12 := eq_of_beq hmax
      rw [hc]; decide
  · next hne =>
    intro hsame
    have hc_lt : c.toNat < 4095 := by
      have hb := c.isLt
      have hnotmax : c ≠ 0xFFF#12 := by
        intro heq
        exact hne (by simp [heq])
      have hne_nat : c.toNat ≠ 4095 := by
        intro hnat
        exact hnotmax (BitVec.eq_of_toNat_eq hnat)
      omega
    have h1 : (c + 1#12).toNat = c.toNat := congrArg BitVec.toNat hsame
    rw [BitVec.toNat_add] at h1
    simp only [BitVec.toNat_ofNat, Nat.reducePow, Nat.reduceMod] at h1
    rw [Nat.mod_eq_of_lt (by omega)] at h1
    omega

/--
**Theorem 6 (`fiberId_parts_roundtrip`) — `FiberId.fromParts` Preserves `index` & `gen`.**

Why: Guarantees packing `(idx, gen)` into `FiberId.raw` and unpacking via
`index()` / `gen()` is exact.
How: Delegates to bit-level `BitVec.eq_of_getLsbD_eq` across the 20/12 split.
-/
theorem fiberId_parts_roundtrip (idx : BitVec 20) (g : BitVec 12) :
    (FiberId.fromParts idx g).index = idx ∧ (FiberId.fromParts idx g).gen = g := by
  unfold FiberId.fromParts FiberId.index FiberId.gen
  constructor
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

/-! ## 3. `ProvidedPacketHandle` Single-Release State Machine (`uring_sched.zest:338-446`) -/

/-- Operating mode negotiated with the Linux kernel for per-worker `PBUF_RING`. -/
inductive PbufMode where
  | incremental
  | non_incremental
  | fallback_recv
  deriving DecidableEq, Repr

/-- Lifecycle state of a `ProvidedPacketHandle`. -/
inductive PacketState where
  | empty
  | live
  | released
  deriving DecidableEq, Repr

/-- Action returned by `ProvidedPacketHandle.consumeRelease`. -/
inductive PacketReleaseAction where
  | none
  | return_ring_buf
  | free_fallback_buf
  deriving DecidableEq, Repr

/-- Number of buffers in a worker's `PBUF_RING` (`pbuf_ring_entries = 64`). -/
def pbufRingEntries : Nat := 64

/-- Byte size of each provided buffer (`pbuf_buf_size = 4096`). -/
def pbufBufSize : Nat := 4096

/--
Exact Lean 4 model of `ProvidedPacketHandle` (`lib/std/zest/uring_sched.zest:374-446`).
-/
structure ProvidedPacketHandle where
  ownerWorker : Nat
  bid         : Nat
  offset      : Nat
  len         : Nat
  mode        : PbufMode
  hasMore     : Bool
  state       : PacketState
  deriving DecidableEq, Repr

/-- Creates an empty (EOF) packet handle holding no leased buffer (`initEmpty`). -/
def ProvidedPacketHandle.initEmpty (mode : PbufMode) : ProvidedPacketHandle where
  ownerWorker := 0
  bid := 0
  offset := 0
  len := 0
  mode := mode
  hasMore := false
  state := .empty

/--
Creates a live packet handle (`initLive`), returning `none` if any `uring_sched.zest`
bounds precondition fails (`len > 0`, and for ring modes `bid < 64 ∧ offset + len ≤ 4096`).
-/
def ProvidedPacketHandle.initLive
    (ownerWorker bid offset len : Nat) (mode : PbufMode) (hasMore : Bool) :
    Option ProvidedPacketHandle :=
  if len == 0 then
    none
  else if mode != .fallback_recv && !(bid < pbufRingEntries && offset + len ≤ pbufBufSize) then
    none
  else
    some {
      ownerWorker := ownerWorker
      bid := bid
      offset := offset
      len := len
      mode := mode
      hasMore := hasMore
      state := .live
    }

/--
Models `ProvidedPacketHandle.consumeRelease` (`uring_sched.zest:436-445`):
rejects double-release (`state == .released` -> `none`), transitions `.live`/`.empty`
to `.released`, and returns the exact `PacketReleaseAction`.
-/
def ProvidedPacketHandle.consumeRelease (h : ProvidedPacketHandle) :
    Option (ProvidedPacketHandle × PacketReleaseAction) :=
  match h.state with
  | .released => none
  | .empty => some ({ h with state := .released }, .none)
  | .live =>
    let action : PacketReleaseAction := match h.mode with
      | .incremental | .non_incremental => .return_ring_buf
      | .fallback_recv => .free_fallback_buf
    some ({ h with state := .released }, action)

/--
**Theorem 7 (`packet_single_release`) — `ProvidedPacketHandle` Double-Release Impossibility.**

Why: Proves that once `consumeRelease` succeeds on any packet handle `h`, the
resulting handle `h'` is in `.released` state and any second `consumeRelease`
call ALWAYS fails (`none`).
How: Case analysis on `h.state` and `h.mode`.
-/
theorem packet_single_release (h h' : ProvidedPacketHandle) (act : PacketReleaseAction)
    (hrel : h.consumeRelease = some (h', act)) :
    h'.state = .released ∧ h'.consumeRelease = none := by
  unfold ProvidedPacketHandle.consumeRelease at hrel
  cases hs : h.state with
  | released => simp [hs] at hrel
  | empty =>
    simp only [hs, Option.some.injEq, Prod.mk.injEq] at hrel
    rcases hrel with ⟨rfl, rfl⟩
    simp [ProvidedPacketHandle.consumeRelease]
  | live =>
    simp only [hs, Option.some.injEq, Prod.mk.injEq] at hrel
    rcases hrel with ⟨rfl, rfl⟩
    simp [ProvidedPacketHandle.consumeRelease]

/--
**Theorem 8 (`packet_empty_release_noop`) — Empty/EOF Packet Releases Without Ring Action.**

Why: Guarantees an EOF packet (`initEmpty`) never returns an unleased ring buffer
or frees a fallback buffer, and transitions cleanly to `.released`.
-/
theorem packet_empty_release_noop (mode : PbufMode) :
    (ProvidedPacketHandle.initEmpty mode).consumeRelease =
      some ({ ProvidedPacketHandle.initEmpty mode with state := .released }, .none) := by
  rfl

/--
**Theorem 9 (`packet_live_release_action`) — Exact Release Action by `PbufMode`.**

Why: Proves that releasing any live `ProvidedPacketHandle` returns `.return_ring_buf`
in ring modes (`incremental` / `non_incremental`) and `.free_fallback_buf` in
`fallback_recv` mode, and strictly respects `bid < 64 ∧ offset + len ≤ 4096` in ring modes.
-/
theorem packet_live_release_action
    (ownerWorker bid offset len : Nat) (mode : PbufMode) (hasMore : Bool)
    (h : ProvidedPacketHandle)
    (hinit : ProvidedPacketHandle.initLive ownerWorker bid offset len mode hasMore = some h) :
    (mode ≠ .fallback_recv → bid < pbufRingEntries ∧ offset + len ≤ pbufBufSize) ∧
    (∃ h', h.consumeRelease = some (h',
      match mode with
      | .incremental | .non_incremental => .return_ring_buf
      | .fallback_recv => .free_fallback_buf)) := by
  unfold ProvidedPacketHandle.initLive at hinit
  split at hinit
  · cases hinit
  · split at hinit
    · cases hinit
    · next hnotbad =>
      simp only [Option.some.injEq] at hinit
      subst hinit
      constructor
      · intro hring
        have hne : (mode != .fallback_recv) = true := bne_iff_ne.mpr hring
        simp only [hne, Bool.true_and, Bool.not_eq_true', Bool.and_eq_false_iff,
          decide_eq_false_iff_not, not_or] at hnotbad
        exact ⟨Decidable.of_not_not hnotbad.1, Decidable.of_not_not hnotbad.2⟩
      · refine ⟨{ ownerWorker, bid, offset, len, mode, hasMore, state := .released }, ?_⟩
        cases mode <;> rfl

/-! ## 4. Abstract Exclusive-Lease `PBUF_RING` Pool Model -/

/--
Abstract exclusive-lease ownership bitmask model for non-incremental `PBUF_RING`
buffers (bit `bid` = `1` iff buffer `bid` is currently leased in-flight by a
fiber and withheld from the kernel ring).
-/
structure PbufRingPool where
  leasedMask : BitVec 64
  deriving DecidableEq, Repr

/-- Returns `true` iff buffer `bid` is currently leased (in-flight). -/
def PbufRingPool.isLeased (pool : PbufRingPool) (bid : Nat) : Bool :=
  pool.leasedMask.getLsbD bid

/--
Attempts to lease buffer `bid` (`bid < 64`). Rejects (`none`) if `bid ≥ 64` or
if `bid` is ALREADY leased in-flight, preventing double-lease aliasing!
-/
def PbufRingPool.lease (pool : PbufRingPool) (bid : Nat) : Option PbufRingPool :=
  if bid < pbufRingEntries && !pool.isLeased bid then
    some { leasedMask := pool.leasedMask ||| (1#64 <<< bid) }
  else
    none

/--
Releases an in-flight buffer `bid` back to the ring, clearing its bit in
`leasedMask`. Rejects (`none`) if `bid ≥ 64` or if `bid` is not currently leased
(preventing double-release!).
-/
def PbufRingPool.release (pool : PbufRingPool) (bid : Nat) : Option PbufRingPool :=
  if bid < pbufRingEntries && pool.isLeased bid then
    some { leasedMask := pool.leasedMask &&& ~~~(1#64 <<< bid) }
  else
    none

/--
Helper: `(1#64 <<< bid).getLsbD bid = true` whenever `bid < 64`.
-/
private theorem one_shl_getLsbD_self (bid : Nat) (h : bid < 64) :
    (1#64 <<< bid).getLsbD bid = true := by
  simp only [BitVec.getLsbD_shiftLeft, decide_eq_true h, decide_eq_false (by omega : ¬(bid < bid)),
    Nat.sub_self, Bool.true_and, Bool.not_false]
  decide

/--
Helper: `(1#64 <<< bid).getLsbD i = false` whenever `i ≠ bid`.
-/
private theorem one_shl_getLsbD_ne (bid i : Nat) (hne : i ≠ bid) :
    (1#64 <<< bid).getLsbD i = false := by
  simp only [BitVec.getLsbD_shiftLeft]
  by_cases hlt : i < bid
  · simp [hlt]
  · have hpos : 0 < i - bid := by omega
    have hbit : (1#64).getLsbD (i - bid) = false := by
      cases hk : i - bid with
      | zero => omega
      | succ k =>
        simp only [BitVec.getLsbD, BitVec.toNat_ofNat, Nat.reducePow, Nat.reduceMod,
          Nat.testBit, Nat.shiftRight_eq_div_pow]
        have hdiv : 1 / 2 ^ (k + 1) = 0 :=
          Nat.div_eq_of_lt (Nat.lt_of_lt_of_le (by decide : 1 < 2 ^ 1)
            (Nat.pow_le_pow_right (by decide) (Nat.succ_le_succ (Nat.zero_le k))))
        simp [hdiv]
    simp [hbit]

/--
**Theorem 7 (`pbuf_no_double_lease`) — In-Flight Buffer Cannot Be Double-Leased.**

Why: If buffer `bid` is leased by a fiber (`lease pool bid = some pool'`), any
second attempt to lease the same `bid` before it is released MUST fail (`none`),
guaranteeing exclusive buffer ownership without data-race aliasing.
How: Shows `pool'.isLeased bid = true` via `one_shl_getLsbD_self`, which trips
the `!pool'.isLeased bid` guard in `PbufRingPool.lease`.
-/
theorem pbuf_no_double_lease (pool pool' : PbufRingPool) (bid : Nat)
    (hlease : pool.lease bid = some pool') :
    pool'.isLeased bid = true ∧ pool'.lease bid = none := by
  unfold PbufRingPool.lease at hlease
  split at hlease
  · next hcond =>
    simp only [Option.some.injEq] at hlease
    subst hlease
    have hlt : bid < 64 := by
      have := (Bool.and_eq_true_iff.mp hcond).1
      exact of_decide_eq_true this
    have hleased : ({ leasedMask := pool.leasedMask ||| 1#64 <<< bid } : PbufRingPool).isLeased bid = true := by
      unfold PbufRingPool.isLeased
      simp [BitVec.getLsbD_or, one_shl_getLsbD_self bid hlt]
    refine ⟨hleased, ?_⟩
    unfold PbufRingPool.lease
    simp [hleased]
  · cases hlease

/--
**Theorem 8 (`pbuf_lease_release_roundtrip`) — Releasing a Leased Buffer Restores Pool Cleanly.**

Why: Proves that leasing `bid` and then releasing `bid` restores the exact
original `PbufRingPool` ownership mask (leaving all other 63 buffers untouched
and making `bid` cleanly available for future leases).
How: Proves `pool''.leasedMask = pool.leasedMask` bit-by-bit (`i = bid` vs `i ≠ bid`).
-/
theorem pbuf_lease_release_roundtrip (pool pool' : PbufRingPool) (bid : Nat)
    (hlease : pool.lease bid = some pool') :
    pool'.release bid = some pool := by
  have ⟨hleased, _⟩ := pbuf_no_double_lease pool pool' bid hlease
  unfold PbufRingPool.lease at hlease
  split at hlease
  · next hcond =>
    simp only [Option.some.injEq] at hlease
    subst hlease
    have hlt : bid < 64 := of_decide_eq_true (Bool.and_eq_true_iff.mp hcond).1
    have hnot : pool.isLeased bid = false := by
      have := (Bool.and_eq_true_iff.mp hcond).2
      simpa using this
    unfold PbufRingPool.release
    have htrue : (decide (bid < pbufRingEntries) &&
        ({ leasedMask := pool.leasedMask ||| 1#64 <<< bid } : PbufRingPool).isLeased bid) = true := by
      simp [pbufRingEntries, hlt, hleased]
    simp only [htrue, ↓reduceIte]
    congr 1
    cases pool with
    | mk mask =>
      congr 1
      apply BitVec.eq_of_getLsbD_eq
      intro i hi
      simp only [BitVec.getLsbD_and, BitVec.getLsbD_or, BitVec.getLsbD_not,
        decide_eq_true hi, Bool.true_and]
      by_cases heq : i = bid
      · subst heq
        have hm : mask.getLsbD i = false := hnot
        simp [one_shl_getLsbD_self i hlt, hm]
      · simp [one_shl_getLsbD_ne bid i heq]
  · cases hlease

/-! ## 5. `PbufLeaseWord` Atomic Incremental Lease Accounting (`uring_sched.zest:459-486`) -/

/-- Sealed bit (`1 << 16`) in `PbufLeaseWord` (`uring_sched.zest`). -/
def sealedBit : BitVec 32 := 1#32 <<< 16

/-- Active lease count mask (`0xFFFF`) in `PbufLeaseWord`. -/
def leaseMask : BitVec 32 := 0xFFFF#32

/--
Models `PbufLeaseWord.releaseShouldReplenish` from `lib/std/zest/uring_sched.zest`:
after a `fetchSub(1)` from `prevWord`, returns `true` iff `prevWord - 1 == sealedBit`.
-/
def releaseShouldReplenish (prevWord : BitVec 32) : Bool :=
  (prevWord - 1#32) == sealedBit

/--
Models `PbufLeaseWord.sealOnlyShouldReplenish` from `lib/std/zest/uring_sched.zest:482-485`:
given `prevWord` from `fetchAdd(sealed_bit)` on a zero-byte sealed CQE (where
`(prevWord &&& sealedBit) = 0`), returns `true` iff `(prevWord &&& leaseMask) == 0`.
-/
def sealOnlyShouldReplenish (prevWord : BitVec 32) : Bool :=
  (prevWord &&& leaseMask) == 0#32

/--
**Theorem 12 (`pbuf_replenish_iff_sealed_and_last_lease`) — Exact Replenishment Condition.**

Why: Under Linux 6.12+ incremental `PBUF_RING` mode (`{ .inc = true }`),
multiple fibers concurrently hold slices of the same 4 KiB buffer across cores.
Proving `releaseShouldReplenish w = true ↔ w = sealedBit + 1` guarantees a
buffer is replenished back to the kernel IF AND ONLY IF it is already sealed
(`IORING_CQE_F_BUF_MORE == 0`) AND this caller just released the final (`1 -> 0`)
active lease — eliminating premature kernel reuse races!
How: Uses modular cancellation `(w - 1 = s) ↔ (w = s + 1)` over `BitVec 32`.
-/
theorem pbuf_replenish_iff_sealed_and_last_lease (prevWord : BitVec 32) :
    releaseShouldReplenish prevWord = true ↔ prevWord = sealedBit + 1#32 := by
  unfold releaseShouldReplenish
  constructor
  · intro h
    have heq : prevWord - 1#32 = sealedBit := eq_of_beq h
    have hadd : (prevWord - 1#32) + 1#32 = sealedBit + 1#32 := congrArg (· + 1#32) heq
    rw [BitVec.sub_add_cancel] at hadd
    exact hadd
  · intro h
    rw [h, BitVec.add_sub_cancel]
    rfl

/--
**Theorem 13 (`pbuf_sealOnly_replenish_iff_zero_leases`) — Zero-Byte Sealed CQE Replenishment.**

Why: Matches `PbufLeaseWord.sealOnlyShouldReplenish` (`uring_sched.zest:482-485`):
for any well-formed unsealed lease word (`prevWord ≤ 0xFFFF#32`, i.e., `sealed == 0`
and upper reserved bits clear), `sealOnlyShouldReplenish prevWord = true` holds
IF AND ONLY IF `prevWord = 0#32`, in which case applying `prevWord + sealedBit`
yields `sealedBit` (sealed with zero active leases — immediately replenishable).
How: Proves `prevWord &&& 0xFFFF#32 = prevWord` when `prevWord ≤ 0xFFFF#32` bit-by-bit.
-/
theorem pbuf_sealOnly_replenish_iff_zero_leases (prevWord : BitVec 32)
    (hunsealed : prevWord ≤ leaseMask) :
    sealOnlyShouldReplenish prevWord = true ↔ prevWord = 0#32 := by
  have hmask : (prevWord &&& leaseMask) = prevWord := by
    have hlt : prevWord.toNat < 2 ^ 16 := by
      have h1 : prevWord.toNat ≤ leaseMask.toNat := BitVec.le_def.mp hunsealed
      have h2 : leaseMask.toNat = 65535 := by decide
      omega
    apply BitVec.eq_of_getLsbD_eq
    intro i hi
    simp only [BitVec.getLsbD_and]
    by_cases h16 : i < 16
    · have hm : leaseMask.getLsbD i = true := by revert i h16; decide
      simp [hm]
    · have hp0 : prevWord.getLsbD i = false := by
        simp only [BitVec.getLsbD, Nat.testBit, Nat.shiftRight_eq_div_pow]
        have hpow : 2 ^ 16 ≤ 2 ^ i := Nat.pow_le_pow_right (by decide) (by omega)
        have hdiv : prevWord.toNat / 2 ^ i = 0 := Nat.div_eq_of_lt (Nat.lt_of_lt_of_le hlt hpow)
        simp [hdiv]
      simp [hp0]
  unfold sealOnlyShouldReplenish
  rw [hmask]
  exact beq_iff_eq

end ZestProofs.UringSched
