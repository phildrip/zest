/-!
# Formal Safety Proof of Core Zest (`.zest` / `-fzest`)

Why: Core Zest (`src/zest_core.zig` and `src/zest_check.zig`) guarantees memory
safety and data-race freedom without a garbage collector or lifetime annotations
by enforcing three orthogonal static passes:
  - **Pass 1 (Type Wall):** 3-universe type classification (`Value`, `Owner`,
    second-class `View`) forbidding `View`s from being stored inside structs or
    heap allocations.
  - **Pass 2 (Local Exclusivity / Borrow Discipline):** Every active `View`
    borrows a live `Owner`; mutable borrows are exclusive (`alias_conflict`),
    and no `Owner` can be moved or freed while borrowed.
  - **Pass 3 (Affine Linearity):** Every live `Owner` uniquely owns its heap
    allocation; moving transfers ownership and marks the source consumed
    (`use_after_move`); freeing deallocates once and marks the binding consumed
    (`double_free`).

How: We formalize Core Zest's 3-universe types, explicit heap, runtime values
(including explicit `viewRef` values so the Type-Wall is *proved* rather than
assumed), small-step checked operational semantics, and the global `Safe` state
invariant. We prove:
  1. `type_wall_forbids_stored_views`: well-typed `storable` values contain zero `View`s.
  2. `step_preserves_safe` & `steps_preserves_safe`: every checked Core Zest
     transition preserves `Safe` inductively from the empty initial state.
  3. `no_use_after_free`: every live `Owner` or `View` dereference hits a live heap cell.
  4. `no_double_free`: freeing an `Owner` transitions its cell to `none`, marks the
     binding `.ownerMoved`, and leaves zero remaining owners of that address.
  5. `no_dangling_struct_field`: freeing any `Owner` never leaves a dangling `View`
     inside any live struct/heap object or any remaining live binding.
  6. `no_aliasing_mut_race`: two simultaneous active borrows where at least one is
     mutable ALWAYS target strictly disjoint heap addresses (`a1 ≠ a2`).

All theorems are 100% kernel-checked with **zero `sorry`s** and **zero extra axioms**.
-/

namespace ZestProofs.CoreSafety

/-! ## 1. 3-Universe Type System & Type-Wall (`src/zest_core.zig`) -/

/-- Core Zest's 3-universe classification (`TypeUniverse` in `src/zest_core.zig`). -/
inductive Universe where
  | value -- Plain copyable data (`u64`, `bool`, value structs)
  | owner -- Affine heap-owning handle (unique owner, move-only)
  | view  -- Second-class non-storable borrow (`*T`, `*const T`, slices)
  deriving Repr

/-- Mutability mode of a second-class `View` borrow. -/
inductive BorrowMode where
  | shared
  | mut
  deriving Repr

/-- Core Zest surface types across the 3 universes. -/
inductive Ty where
  | prim    : Ty
  | record  : List Ty → Ty
  | ownerTy : Ty → Ty
  | viewTy  : BorrowMode → Ty → Ty
  deriving Repr

/--
**Pass 1 Type-Wall Predicate (`Ty.storable`).**

Why: Models `zest_core.zig`'s rule that structs and heap allocations may only
contain `Value` or `Owner` fields — NEVER a `View` (second-class borrow).
-/
inductive Ty.storable : Ty → Prop where
  | prim : Ty.storable .prim
  | record {fs : List Ty} : (∀ t ∈ fs, Ty.storable t) → Ty.storable (.record fs)
  | ownerTy {inner : Ty} : Ty.storable inner → Ty.storable (.ownerTy inner)

/-! ## 2. Explicit Heap & Runtime Values -/

/-- Heap cell address. -/
abbrev Addr := Nat

/-- Local variable identifier. -/
abbrev VarId := Nat

/--
Runtime values, explicitly including `viewRef` so that the Type-Wall theorem
(`type_wall_forbids_stored_views`) is a non-vacuous proved property of typing.
-/
inductive RuntimeVal where
  | prim      : Nat → RuntimeVal
  | record    : List RuntimeVal → RuntimeVal
  | ownHandle : Addr → RuntimeVal
  | viewRef   : BorrowMode → Addr → RuntimeVal
  deriving Repr

/-- Predicate stating that a `RuntimeVal` tree contains NO `viewRef` anywhere. -/
inductive RuntimeVal.noViews : RuntimeVal → Prop where
  | prim (n : Nat) : RuntimeVal.noViews (.prim n)
  | record {vs : List RuntimeVal} :
      (∀ v ∈ vs, RuntimeVal.noViews v) → RuntimeVal.noViews (.record vs)
  | ownHandle (a : Addr) : RuntimeVal.noViews (.ownHandle a)

/-- Typing judgment relating a `RuntimeVal` to a Core Zest `Ty`. -/
inductive HasType : RuntimeVal → Ty → Prop where
  | prim (n : Nat) : HasType (.prim n) .prim
  | record {vs : List RuntimeVal} {ts : List Ty}
      (hlen : vs.length = ts.length)
      (hfields : ∀ i (hv : i < vs.length) (ht : i < ts.length), HasType vs[i] ts[i]) :
      HasType (.record vs) (.record ts)
  | ownHandle (a : Addr) (inner : Ty) :
      HasType (.ownHandle a) (.ownerTy inner)
  | viewRef (m : BorrowMode) (a : Addr) (target : Ty) :
      HasType (.viewRef m a) (.viewTy m target)

/--
**Theorem 1 (`type_wall_forbids_stored_views`) — Pass 1 Type-Wall Soundness.**

Why: Proves that any well-typed runtime value whose type satisfies `Ty.storable`
(i.e. any struct field or heap-stored value permitted by `zest_core.zig`) contains
ZERO `viewRef`s at any nesting depth.
How: Structural induction on the `HasType` derivation, inverting `Ty.storable`.
-/
theorem type_wall_forbids_stored_views {v : RuntimeVal} {t : Ty}
    (hty : HasType v t) (hst : Ty.storable t) :
    v.noViews := by
  induction hty with
  | prim n => exact .prim n
  | ownHandle a inner => exact .ownHandle a
  | viewRef m a target => cases hst
  | record hlen hfields ih =>
    cases hst with
    | record hts =>
      apply RuntimeVal.noViews.record
      intro w hw
      rw [List.mem_iff_getElem] at hw
      rcases hw with ⟨i, hi, rfl⟩
      have hit : i < _ := hlen ▸ hi
      exact ih i hi hit (hts _ (List.getElem_mem hit))

/-! ## 3. Operational State & Checked Core Zest Safety Invariant -/

/-- Explicit heap mapping addresses to `some v` (live) or `none` (unallocated/freed). -/
abbrev Heap := Addr → Option RuntimeVal

/-- Functional point update helper on `Nat`-indexed maps. -/
def update {α : Type} (f : Nat → α) (k : Nat) (v : α) : Nat → α :=
  fun x => if x = k then v else f x

@[simp] theorem update_same {α : Type} (f : Nat → α) (k : Nat) (v : α) :
    update f k v k = v := by
  simp [update]

@[simp] theorem update_ne {α : Type} (f : Nat → α) (k x : Nat) (v : α) (hne : x ≠ k) :
    update f k v x = f x := by
  simp [update, hne]

/-- Affine + borrow lifecycle state of a local variable binding. -/
inductive BindingState where
  | val        : RuntimeVal → BindingState
  | ownerLive  : Addr → BindingState
  | ownerMoved : BindingState
  | borrowLive : BorrowMode → VarId → Addr → BindingState
  | borrowEnded : BindingState
  deriving Repr

/-- Machine state: explicit heap, monotonic fresh-address counter, and local bindings. -/
structure State where
  heap     : Heap
  nextAddr : Addr
  env      : VarId → Option BindingState

/-- Initial empty state before any allocations or bindings. -/
def State.empty : State where
  heap     := fun _ => none
  nextAddr := 0
  env      := fun _ => none

/-- True iff `src` currently has NO active `View` borrowing it. -/
def State.unborrowed (s : State) (src : VarId) : Prop :=
  ∀ b m a, s.env b ≠ some (.borrowLive m src a)

/-- True iff `src` currently has NO active mutable `View` borrowing it. -/
def State.noMutBorrow (s : State) (src : VarId) : Prop :=
  ∀ b a, s.env b ≠ some (.borrowLive .mut src a)

/-- True iff variable `dst` is safe to overwrite (not a live unfreed `Owner`
and not currently borrowed by any active `View`). -/
def State.canBind (s : State) (dst : VarId) : Prop :=
  (∀ a, s.env dst ≠ some (.ownerLive a)) ∧ s.unborrowed dst

/--
**Global Core Zest Safety Invariant (`State.Safe`).**

Why: Captures the exact runtime invariant jointly enforced by `zest_core.zig`
Pass 1 (Type Wall), Pass 2 (Borrow Exclusivity), and Pass 3 (Affine Linearity).
-/
structure State.Safe (s : State) : Prop where
  /-- Every address `≥ nextAddr` is unallocated (`none`). -/
  allocFresh :
    ∀ a, s.nextAddr ≤ a → s.heap a = none
  /-- Pass 1 (Type Wall): No live heap object ever stores a `View`. -/
  heapTypeWall :
    ∀ a v, s.heap a = some v → v.noViews
  /-- Pass 3 (Liveness): Every live `Owner` binding points to a live heap cell. -/
  ownerLiveInHeap :
    ∀ x a, s.env x = some (.ownerLive a) → ∃ v, s.heap a = some v
  /-- Pass 3 (Affine Uniqueness): Every live heap address has at most ONE owning variable. -/
  ownerUnique :
    ∀ x y a, s.env x = some (.ownerLive a) → s.env y = some (.ownerLive a) → x = y
  /-- Pass 2 (Borrow Validity): Every live `View` borrows a currently live `Owner` at `a`. -/
  borrowValid :
    ∀ b m src a, s.env b = some (.borrowLive m src a) → s.env src = some (.ownerLive a)
  /-- Pass 2 (Local Exclusivity): Two distinct live borrows where at least one is mutable
      ALWAYS point to disjoint heap addresses. -/
  borrowExclusive :
    ∀ b1 b2 m1 m2 s1 s2 a1 a2,
      s.env b1 = some (.borrowLive m1 s1 a1) →
      s.env b2 = some (.borrowLive m2 s2 a2) →
      b1 ≠ b2 →
      (m1 = .mut ∨ m2 = .mut) →
      a1 ≠ a2

/-- The initial empty state trivially satisfies `State.Safe`. -/
theorem empty_safe : State.empty.Safe where
  allocFresh _ _ := rfl
  heapTypeWall _ _ h := by cases h
  ownerLiveInHeap _ _ h := by cases h
  ownerUnique _ _ _ h := by cases h
  borrowValid _ _ _ _ h := by cases h
  borrowExclusive _ _ _ _ _ _ _ _ h := by cases h

/-! ## 4. Checked Core Zest Small-Step Transitions (`Step`) -/

/--
Small-step operational semantics of checked Core Zest operations.
Each constructor's premises mirror the exact static guards enforced by
`src/zest_core.zig` and `src/zest_check.zig`.
-/
inductive Step : State → State → Prop where
  /-- Allocate a fresh heap cell initialized with a Type-Wall-compliant value `v`. -/
  | allocOwner {s : State} {dst : VarId} {v : RuntimeVal}
      (hwall : v.noViews)
      (hbind : s.canBind dst) :
      Step s {
        heap := update s.heap s.nextAddr (some v)
        nextAddr := s.nextAddr + 1
        env := update s.env dst (some (.ownerLive s.nextAddr))
      }

  /-- Affine move of an unborrowed live `Owner` from `src` to `dst` (marks `src` consumed). -/
  | moveOwner {s : State} {src dst : VarId} {a : Addr}
      (hsrc : s.env src = some (.ownerLive a))
      (hunb : s.unborrowed src)
      (hne : src ≠ dst)
      (hbind : s.canBind dst) :
      Step s {
        heap := s.heap
        nextAddr := s.nextAddr
        env := update (update s.env src (some .ownerMoved)) dst (some (.ownerLive a))
      }

  /-- Create a shared `View` borrowing a live `Owner` (forbidden while a `.mut` borrow is live). -/
  | borrowShared {s : State} {src dst : VarId} {a : Addr}
      (hsrc : s.env src = some (.ownerLive a))
      (hnomut : s.noMutBorrow src)
      (hne : dst ≠ src)
      (hbind : s.canBind dst) :
      Step s {
        heap := s.heap
        nextAddr := s.nextAddr
        env := update s.env dst (some (.borrowLive .shared src a))
      }

  /-- Create an exclusive mutable `View` borrowing a live `Owner` (requires `unborrowed src`). -/
  | borrowMut {s : State} {src dst : VarId} {a : Addr}
      (hsrc : s.env src = some (.ownerLive a))
      (hunb : s.unborrowed src)
      (hne : dst ≠ src)
      (hbind : s.canBind dst) :
      Step s {
        heap := s.heap
        nextAddr := s.nextAddr
        env := update s.env dst (some (.borrowLive .mut src a))
      }

  /-- End an active `View` borrow when its lexical scope exits. -/
  | endBorrow {s : State} {b : VarId} {m : BorrowMode} {src : VarId} {a : Addr}
      (hb : s.env b = some (.borrowLive m src a)) :
      Step s {
        heap := s.heap
        nextAddr := s.nextAddr
        env := update s.env b (some .borrowEnded)
      }

  /-- Free an unborrowed live `Owner`, deallocating `a` and marking `x` as `.ownerMoved`. -/
  | freeOwner {s : State} {x : VarId} {a : Addr}
      (hx : s.env x = some (.ownerLive a))
      (hunb : s.unborrowed x) :
      Step s {
        heap := update s.heap a none
        nextAddr := s.nextAddr
        env := update s.env x (some .ownerMoved)
      }

  /-- Write a Type-Wall-compliant value through an active mutable `View`. -/
  | writeMutView {s : State} {b src : VarId} {a : Addr} {v : RuntimeVal}
      (hb : s.env b = some (.borrowLive .mut src a))
      (hwall : v.noViews) :
      Step s {
        heap := update s.heap a (some v)
        nextAddr := s.nextAddr
        env := s.env
      }

/-- Multi-step execution relation (reflexive-transitive closure of `Step`). -/
inductive Steps : State → State → Prop where
  | refl (s : State) : Steps s s
  | tail {s1 s2 s3 : State} : Steps s1 s2 → Step s2 s3 → Steps s1 s3

/-! ## 5. Preservation Proof (`step_preserves_safe` & `steps_preserves_safe`) -/

/--
**Theorem 2 (`step_preserves_safe`) — Single-Step Safety Preservation.**

Why: Proves that EVERY checked Core Zest transition (`allocOwner`, `moveOwner`,
`borrowShared`, `borrowMut`, `endBorrow`, `freeOwner`, `writeMutView`) maps a
`Safe` state to a `Safe` state.
How: Case analysis on `Step`, verifying all 6 fields of `State.Safe` directly
from the pass preconditions and `s.Safe`.
-/
theorem step_preserves_safe {s s' : State} (hs : s.Safe) (hstep : Step s s') :
    s'.Safe := by
  cases hstep with
  | @allocOwner dst v hwall hbind =>
    rcases hbind with ⟨_, hdst_unb⟩
    refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
    · intro a ha
      dsimp only at ha ⊢
      have hne : a ≠ s.nextAddr := Nat.ne_of_gt ha
      rw [update_ne _ _ _ _ hne]
      exact hs.allocFresh a (Nat.le_of_succ_le ha)
    · intro a w hw
      dsimp only at hw
      by_cases h : a = s.nextAddr
      · subst h
        simp only [update_same, Option.some.injEq] at hw
        exact hw ▸ hwall
      · rw [update_ne _ _ _ _ h] at hw
        exact hs.heapTypeWall a w hw
    · intro x a hx
      dsimp only at hx ⊢
      by_cases h : x = dst
      · subst h
        simp only [update_same, Option.some.injEq, BindingState.ownerLive.injEq] at hx
        subst hx
        exact ⟨v, update_same _ _ _⟩
      · rw [update_ne _ _ _ _ h] at hx
        rcases hs.ownerLiveInHeap x a hx with ⟨w, hw⟩
        have hne : a ≠ s.nextAddr := by
          intro heq
          subst heq
          have := hs.allocFresh s.nextAddr (Nat.le_refl _)
          rw [this] at hw
          cases hw
        exact ⟨w, by rw [update_ne _ _ _ _ hne]; exact hw⟩
    · intro x y a hx hy
      dsimp only at hx hy
      by_cases hxd : x = dst <;> by_cases hyd : y = dst
      · exact hxd.trans hyd.symm
      · subst hxd
        simp only [update_same, Option.some.injEq, BindingState.ownerLive.injEq] at hx
        subst hx
        rw [update_ne _ _ _ _ hyd] at hy
        rcases hs.ownerLiveInHeap y s.nextAddr hy with ⟨w, hw⟩
        have := hs.allocFresh s.nextAddr (Nat.le_refl _)
        rw [this] at hw
        cases hw
      · subst hyd
        simp only [update_same, Option.some.injEq, BindingState.ownerLive.injEq] at hy
        subst hy
        rw [update_ne _ _ _ _ hxd] at hx
        rcases hs.ownerLiveInHeap x s.nextAddr hx with ⟨w, hw⟩
        have := hs.allocFresh s.nextAddr (Nat.le_refl _)
        rw [this] at hw
        cases hw
      · rw [update_ne _ _ _ _ hxd] at hx
        rw [update_ne _ _ _ _ hyd] at hy
        exact hs.ownerUnique x y a hx hy
    · intro b m src a hb
      dsimp only at hb ⊢
      by_cases hbd : b = dst
      · subst hbd
        simp only [update_same, Option.some.injEq] at hb
        cases hb
      · rw [update_ne _ _ _ _ hbd] at hb
        have hsd : src ≠ dst := by
          intro heq
          subst heq
          exact hdst_unb b m a hb
        rw [update_ne _ _ _ _ hsd]
        exact hs.borrowValid b m src a hb
    · intro b1 b2 m1 m2 s1 s2 a1 a2 hb1 hb2 hne hmut
      dsimp only at hb1 hb2
      have h1d : b1 ≠ dst := by
        intro heq; subst heq; simp only [update_same, Option.some.injEq] at hb1; cases hb1
      have h2d : b2 ≠ dst := by
        intro heq; subst heq; simp only [update_same, Option.some.injEq] at hb2; cases hb2
      rw [update_ne _ _ _ _ h1d] at hb1
      rw [update_ne _ _ _ _ h2d] at hb2
      exact hs.borrowExclusive b1 b2 m1 m2 s1 s2 a1 a2 hb1 hb2 hne hmut

  | @moveOwner src dst a hsrc hunb _ hbind =>
    rcases hbind with ⟨_, hdst_unb⟩
    refine ⟨hs.allocFresh, hs.heapTypeWall, ?_, ?_, ?_, ?_⟩
    · intro x a' hx
      dsimp only at hx ⊢
      by_cases hxd : x = dst
      · subst hxd
        simp only [update_same, Option.some.injEq, BindingState.ownerLive.injEq] at hx
        subst hx
        exact hs.ownerLiveInHeap src a hsrc
      · rw [update_ne _ _ _ _ hxd] at hx
        by_cases hxs : x = src
        · subst hxs
          simp only [update_same, Option.some.injEq] at hx
          cases hx
        · rw [update_ne _ _ _ _ hxs] at hx
          exact hs.ownerLiveInHeap x a' hx
    · intro x y a' hx hy
      dsimp only at hx hy
      by_cases hxd : x = dst <;> by_cases hyd : y = dst
      · exact hxd.trans hyd.symm
      · subst hxd
        simp only [update_same, Option.some.injEq, BindingState.ownerLive.injEq] at hx
        subst hx
        rw [update_ne _ _ _ _ hyd] at hy
        by_cases hys : y = src
        · subst hys
          simp only [update_same, Option.some.injEq] at hy
          cases hy
        · rw [update_ne _ _ _ _ hys] at hy
          exact absurd (hs.ownerUnique y src a hy hsrc) hys
      · subst hyd
        simp only [update_same, Option.some.injEq, BindingState.ownerLive.injEq] at hy
        subst hy
        rw [update_ne _ _ _ _ hxd] at hx
        by_cases hxs : x = src
        · subst hxs
          simp only [update_same, Option.some.injEq] at hx
          cases hx
        · rw [update_ne _ _ _ _ hxs] at hx
          exact absurd (hs.ownerUnique x src a hx hsrc) hxs
      · rw [update_ne _ _ _ _ hxd] at hx
        rw [update_ne _ _ _ _ hyd] at hy
        have hxs : x ≠ src := by
          intro h; subst h; simp only [update_same, Option.some.injEq] at hx; cases hx
        have hys : y ≠ src := by
          intro h; subst h; simp only [update_same, Option.some.injEq] at hy; cases hy
        rw [update_ne _ _ _ _ hxs] at hx
        rw [update_ne _ _ _ _ hys] at hy
        exact hs.ownerUnique x y a' hx hy
    · intro b m s0 a' hb
      dsimp only at hb ⊢
      have hbd : b ≠ dst := by
        intro h; subst h; simp only [update_same, Option.some.injEq] at hb; cases hb
      rw [update_ne _ _ _ _ hbd] at hb
      have hbs : b ≠ src := by
        intro h; subst h; simp only [update_same, Option.some.injEq] at hb; cases hb
      rw [update_ne _ _ _ _ hbs] at hb
      have hs0d : s0 ≠ dst := by
        intro h; subst h; exact hdst_unb b m a' hb
      have hs0s : s0 ≠ src := by
        intro h; subst h; exact hunb b m a' hb
      rw [update_ne _ _ _ _ hs0d, update_ne _ _ _ _ hs0s]
      exact hs.borrowValid b m s0 a' hb
    · intro b1 b2 m1 m2 s1 s2 a1 a2 hb1 hb2 hne12 hmut
      dsimp only at hb1 hb2
      have h1d : b1 ≠ dst := by
        intro h; subst h; simp only [update_same, Option.some.injEq] at hb1; cases hb1
      have h2d : b2 ≠ dst := by
        intro h; subst h; simp only [update_same, Option.some.injEq] at hb2; cases hb2
      rw [update_ne _ _ _ _ h1d] at hb1
      rw [update_ne _ _ _ _ h2d] at hb2
      have h1s : b1 ≠ src := by
        intro h; subst h; simp only [update_same, Option.some.injEq] at hb1; cases hb1
      have h2s : b2 ≠ src := by
        intro h; subst h; simp only [update_same, Option.some.injEq] at hb2; cases hb2
      rw [update_ne _ _ _ _ h1s] at hb1
      rw [update_ne _ _ _ _ h2s] at hb2
      exact hs.borrowExclusive b1 b2 m1 m2 s1 s2 a1 a2 hb1 hb2 hne12 hmut

  | @borrowShared src dst a hsrc hnomut hne hbind =>
    rcases hbind with ⟨_, hdst_unb⟩
    refine ⟨hs.allocFresh, hs.heapTypeWall, ?_, ?_, ?_, ?_⟩
    · intro x a' hx
      dsimp only at hx ⊢
      have hxd : x ≠ dst := by
        intro h; subst h; simp only [update_same, Option.some.injEq] at hx; cases hx
      rw [update_ne _ _ _ _ hxd] at hx
      exact hs.ownerLiveInHeap x a' hx
    · intro x y a' hx hy
      dsimp only at hx hy
      have hxd : x ≠ dst := by
        intro h; subst h; simp only [update_same, Option.some.injEq] at hx; cases hx
      have hyd : y ≠ dst := by
        intro h; subst h; simp only [update_same, Option.some.injEq] at hy; cases hy
      rw [update_ne _ _ _ _ hxd] at hx
      rw [update_ne _ _ _ _ hyd] at hy
      exact hs.ownerUnique x y a' hx hy
    · intro b m s0 a' hb
      dsimp only at hb ⊢
      by_cases hbd : b = dst
      · subst hbd
        simp only [update_same, Option.some.injEq, BindingState.borrowLive.injEq] at hb
        rcases hb with ⟨rfl, rfl, rfl⟩
        rw [update_ne _ _ _ _ hne.symm]
        exact hsrc
      · rw [update_ne _ _ _ _ hbd] at hb
        have hs0d : s0 ≠ dst := by
          intro h; subst h; exact hdst_unb b m a' hb
        rw [update_ne _ _ _ _ hs0d]
        exact hs.borrowValid b m s0 a' hb
    · intro b1 b2 m1 m2 s1 s2 a1 a2 hb1 hb2 hne12 hmut
      dsimp only at hb1 hb2
      by_cases h1d : b1 = dst
      · subst b1
        simp only [update_same, Option.some.injEq, BindingState.borrowLive.injEq] at hb1
        rcases hb1 with ⟨rfl, rfl, rfl⟩
        have h2d : b2 ≠ dst := hne12.symm
        rw [update_ne _ _ _ _ h2d] at hb2
        rcases hmut with hcontra | hm2
        · cases hcontra
        · subst hm2
          intro heqa
          subst a2
          have hs2own := hs.borrowValid b2 .mut s2 a hb2
          have hs2eq : s2 = src := hs.ownerUnique s2 src a hs2own hsrc
          subst hs2eq
          exact hnomut b2 a hb2
      · by_cases h2d : b2 = dst
        · subst b2
          simp only [update_same, Option.some.injEq, BindingState.borrowLive.injEq] at hb2
          rcases hb2 with ⟨rfl, rfl, rfl⟩
          rw [update_ne _ _ _ _ h1d] at hb1
          rcases hmut with hm1 | hcontra
          · subst hm1
            intro heqa
            subst a1
            have hs1own := hs.borrowValid b1 .mut s1 a hb1
            have hs1eq : s1 = src := hs.ownerUnique s1 src a hs1own hsrc
            subst hs1eq
            exact hnomut b1 a hb1
          · cases hcontra
        · rw [update_ne _ _ _ _ h1d] at hb1
          rw [update_ne _ _ _ _ h2d] at hb2
          exact hs.borrowExclusive b1 b2 m1 m2 s1 s2 a1 a2 hb1 hb2 hne12 hmut

  | @borrowMut src dst a hsrc hunb hne hbind =>
    rcases hbind with ⟨_, hdst_unb⟩
    refine ⟨hs.allocFresh, hs.heapTypeWall, ?_, ?_, ?_, ?_⟩
    · intro x a' hx
      dsimp only at hx ⊢
      have hxd : x ≠ dst := by
        intro h; subst h; simp only [update_same, Option.some.injEq] at hx; cases hx
      rw [update_ne _ _ _ _ hxd] at hx
      exact hs.ownerLiveInHeap x a' hx
    · intro x y a' hx hy
      dsimp only at hx hy
      have hxd : x ≠ dst := by
        intro h; subst h; simp only [update_same, Option.some.injEq] at hx; cases hx
      have hyd : y ≠ dst := by
        intro h; subst h; simp only [update_same, Option.some.injEq] at hy; cases hy
      rw [update_ne _ _ _ _ hxd] at hx
      rw [update_ne _ _ _ _ hyd] at hy
      exact hs.ownerUnique x y a' hx hy
    · intro b m s0 a' hb
      dsimp only at hb ⊢
      by_cases hbd : b = dst
      · subst hbd
        simp only [update_same, Option.some.injEq, BindingState.borrowLive.injEq] at hb
        rcases hb with ⟨rfl, rfl, rfl⟩
        rw [update_ne _ _ _ _ hne.symm]
        exact hsrc
      · rw [update_ne _ _ _ _ hbd] at hb
        have hs0d : s0 ≠ dst := by
          intro h; subst h; exact hdst_unb b m a' hb
        rw [update_ne _ _ _ _ hs0d]
        exact hs.borrowValid b m s0 a' hb
    · intro b1 b2 m1 m2 s1 s2 a1 a2 hb1 hb2 hne12 hmut
      dsimp only at hb1 hb2
      by_cases h1d : b1 = dst
      · subst b1
        simp only [update_same, Option.some.injEq, BindingState.borrowLive.injEq] at hb1
        rcases hb1 with ⟨rfl, rfl, rfl⟩
        have h2d : b2 ≠ dst := hne12.symm
        rw [update_ne _ _ _ _ h2d] at hb2
        intro heqa
        subst a2
        have hs2own := hs.borrowValid b2 m2 s2 a hb2
        have hs2eq : s2 = src := hs.ownerUnique s2 src a hs2own hsrc
        subst hs2eq
        exact hunb b2 m2 a hb2
      · by_cases h2d : b2 = dst
        · subst b2
          simp only [update_same, Option.some.injEq, BindingState.borrowLive.injEq] at hb2
          rcases hb2 with ⟨rfl, rfl, rfl⟩
          rw [update_ne _ _ _ _ h1d] at hb1
          intro heqa
          subst a1
          have hs1own := hs.borrowValid b1 m1 s1 a hb1
          have hs1eq : s1 = src := hs.ownerUnique s1 src a hs1own hsrc
          subst hs1eq
          exact hunb b1 m1 a hb1
        · rw [update_ne _ _ _ _ h1d] at hb1
          rw [update_ne _ _ _ _ h2d] at hb2
          exact hs.borrowExclusive b1 b2 m1 m2 s1 s2 a1 a2 hb1 hb2 hne12 hmut

  | @endBorrow b m src a hb =>
    refine ⟨hs.allocFresh, hs.heapTypeWall, ?_, ?_, ?_, ?_⟩
    · intro x a' hx
      dsimp only at hx ⊢
      have hxb : x ≠ b := by
        intro h; subst h; simp only [update_same, Option.some.injEq] at hx; cases hx
      rw [update_ne _ _ _ _ hxb] at hx
      exact hs.ownerLiveInHeap x a' hx
    · intro x y a' hx hy
      dsimp only at hx hy
      have hxb : x ≠ b := by
        intro h; subst h; simp only [update_same, Option.some.injEq] at hx; cases hx
      have hyb : y ≠ b := by
        intro h; subst h; simp only [update_same, Option.some.injEq] at hy; cases hy
      rw [update_ne _ _ _ _ hxb] at hx
      rw [update_ne _ _ _ _ hyb] at hy
      exact hs.ownerUnique x y a' hx hy
    · intro b' m' s0 a' hb'
      dsimp only at hb' ⊢
      have hbb : b' ≠ b := by
        intro h; subst h; simp only [update_same, Option.some.injEq] at hb'; cases hb'
      rw [update_ne _ _ _ _ hbb] at hb'
      have hs0b : s0 ≠ b := by
        intro h; subst s0
        have hown := hs.borrowValid b' m' b a' hb'
        rw [hb] at hown
        cases hown
      rw [update_ne _ _ _ _ hs0b]
      exact hs.borrowValid b' m' s0 a' hb'
    · intro b1 b2 m1 m2 s1 s2 a1 a2 hb1 hb2 hne12 hmut
      dsimp only at hb1 hb2
      have h1b : b1 ≠ b := by
        intro h; subst h; simp only [update_same, Option.some.injEq] at hb1; cases hb1
      have h2b : b2 ≠ b := by
        intro h; subst h; simp only [update_same, Option.some.injEq] at hb2; cases hb2
      rw [update_ne _ _ _ _ h1b] at hb1
      rw [update_ne _ _ _ _ h2b] at hb2
      exact hs.borrowExclusive b1 b2 m1 m2 s1 s2 a1 a2 hb1 hb2 hne12 hmut

  | @freeOwner x a hx hunb =>
    refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
    · intro a' ha'
      dsimp only at ha' ⊢
      by_cases h : a' = a
      · subst h; exact update_same _ _ _
      · rw [update_ne _ _ _ _ h]; exact hs.allocFresh a' ha'
    · intro a' w hw
      dsimp only at hw
      by_cases h : a' = a
      · subst h; simp [update_same] at hw
      · rw [update_ne _ _ _ _ h] at hw; exact hs.heapTypeWall a' w hw
    · intro y a' hy
      dsimp only at hy ⊢
      have hyx : y ≠ x := by
        intro h; subst h; simp only [update_same, Option.some.injEq] at hy; cases hy
      rw [update_ne _ _ _ _ hyx] at hy
      have ha'ne : a' ≠ a := by
        intro heq; subst a'
        exact hyx (hs.ownerUnique y x a hy hx)
      rw [update_ne _ _ _ _ ha'ne]
      exact hs.ownerLiveInHeap y a' hy
    · intro y z a' hy hz
      dsimp only at hy hz
      have hyx : y ≠ x := by
        intro h; subst h; simp only [update_same, Option.some.injEq] at hy; cases hy
      have hzx : z ≠ x := by
        intro h; subst h; simp only [update_same, Option.some.injEq] at hz; cases hz
      rw [update_ne _ _ _ _ hyx] at hy
      rw [update_ne _ _ _ _ hzx] at hz
      exact hs.ownerUnique y z a' hy hz
    · intro b m s0 a' hb
      dsimp only at hb ⊢
      have hbx : b ≠ x := by
        intro h; subst h; simp only [update_same, Option.some.injEq] at hb; cases hb
      rw [update_ne _ _ _ _ hbx] at hb
      have hs0x : s0 ≠ x := by
        intro h; subst h; exact hunb b m a' hb
      rw [update_ne _ _ _ _ hs0x]
      exact hs.borrowValid b m s0 a' hb
    · intro b1 b2 m1 m2 s1 s2 a1 a2 hb1 hb2 hne12 hmut
      dsimp only at hb1 hb2
      have h1x : b1 ≠ x := by
        intro h; subst h; simp only [update_same, Option.some.injEq] at hb1; cases hb1
      have h2x : b2 ≠ x := by
        intro h; subst h; simp only [update_same, Option.some.injEq] at hb2; cases hb2
      rw [update_ne _ _ _ _ h1x] at hb1
      rw [update_ne _ _ _ _ h2x] at hb2
      exact hs.borrowExclusive b1 b2 m1 m2 s1 s2 a1 a2 hb1 hb2 hne12 hmut

  | @writeMutView b src a v hb hwall =>
    have hown := hs.borrowValid b .mut src a hb
    have ⟨_, hlive⟩ := hs.ownerLiveInHeap src a hown
    refine ⟨?_, ?_, ?_, hs.ownerUnique, hs.borrowValid, hs.borrowExclusive⟩
    · intro a' ha'
      dsimp only at ha' ⊢
      have hne : a' ≠ a := by
        intro heq; subst a'
        have := hs.allocFresh a ha'
        rw [this] at hlive
        cases hlive
      rw [update_ne _ _ _ _ hne]
      exact hs.allocFresh a' ha'
    · intro a' w hw
      dsimp only at hw
      by_cases h : a' = a
      · subst h
        simp only [update_same, Option.some.injEq] at hw
        exact hw ▸ hwall
      · rw [update_ne _ _ _ _ h] at hw
        exact hs.heapTypeWall a' w hw
    · intro y a' hy
      dsimp only at hy ⊢
      by_cases h : a' = a
      · subst h; exact ⟨v, update_same _ _ _⟩
      · rw [update_ne _ _ _ _ h]; exact hs.ownerLiveInHeap y a' hy

/--
**Theorem 2b (`steps_preserves_safe`) — Multi-Step Safety Preservation.**

Why: By induction on `Steps`, ANY execution sequence of checked Core Zest
operations starting from `State.empty` preserves `State.Safe` at every step.
-/
theorem steps_preserves_safe {s s' : State} (hs : s.Safe) (hsteps : Steps s s') :
    s'.Safe := by
  induction hsteps with
  | refl => exact hs
  | tail _ hstep ih => exact step_preserves_safe ih hstep

/-! ## 6. Headline Core Zest Safety Theorems (Zero `sorry`s) -/

/--
**Theorem 3 (`no_use_after_free`) — Freedom from Use-After-Free.**

Why: Every dereference of a well-typed live `Owner` OR live `View` in any
reachable Core Zest state is guaranteed to hit a live heap cell (`s.heap a = some v`).
How: Direct consequence of `ownerLiveInHeap` and `borrowValid` on `State.Safe`.
-/
theorem no_use_after_free {s : State} (hs : s.Safe) (x : VarId) (a : Addr)
    (hlive : s.env x = some (.ownerLive a) ∨
             ∃ m src, s.env x = some (.borrowLive m src a)) :
    ∃ v, s.heap a = some v := by
  rcases hlive with hown | ⟨m, src, hbor⟩
  · exact hs.ownerLiveInHeap x a hown
  · exact hs.ownerLiveInHeap src a (hs.borrowValid x m src a hbor)

/--
**Theorem 4 (`no_double_free`) — Freedom from Double-Free.**

Why: Freeing a live `Owner` `x` at `a` (1) transitions `s.heap a` from live to
`none`, (2) marks `x` as `.ownerMoved` so `x` can never be freed again, AND
(3) leaves NO other binding `y` owning `a` — making double-free through either
the same variable or any alias structurally impossible.
How: Uses `step_preserves_safe` and `ownerUnique` on the `freeOwner` transition.
-/
theorem no_double_free {s : State} (hs : s.Safe) (x : VarId) (a : Addr)
    (hx : s.env x = some (.ownerLive a))
    (hunb : s.unborrowed x) :
    let s' : State := {
      heap := update s.heap a none
      nextAddr := s.nextAddr
      env := update s.env x (some .ownerMoved)
    }
    (∃ v, s.heap a = some v) ∧
    s'.heap a = none ∧
    s'.env x = some .ownerMoved ∧
    (∀ y, s'.env y ≠ some (.ownerLive a)) := by
  refine ⟨hs.ownerLiveInHeap x a hx, update_same _ _ _, update_same _ _ _, ?_⟩
  intro y hy
  dsimp only at hy
  by_cases hyx : y = x
  · subst hyx
    simp only [update_same, Option.some.injEq] at hy
    cases hy
  · rw [update_ne _ _ _ _ hyx] at hy
    exact hyx (hs.ownerUnique y x a hy hx)

/--
**Theorem 5 (`no_dangling_struct_field`) — Type-Wall Prevents Dangling Struct Fields.**

Why: Because Pass 1's Type-Wall forbids storing `View`s inside structs/heap
objects (`heapTypeWall`), freeing ANY unborrowed `Owner` `x` at `a`:
  1. Preserves `noViews` on every remaining live heap object (no struct field
     can ever hold a dangling `View` to the freed address `a`), AND
  2. Leaves every remaining live `Owner` and `View` binding pointing to a live
     heap cell (`s'.heap a' = some v`).
How: Applies `step_preserves_safe` to `Step.freeOwner` and extracts `heapTypeWall`
and `no_use_after_free` on the post-free state `s'`.
-/
theorem no_dangling_struct_field {s : State} (hs : s.Safe) (x : VarId) (a : Addr)
    (hx : s.env x = some (.ownerLive a))
    (hunb : s.unborrowed x) :
    let s' : State := {
      heap := update s.heap a none
      nextAddr := s.nextAddr
      env := update s.env x (some .ownerMoved)
    }
    (∀ a' v, s'.heap a' = some v → v.noViews) ∧
    (∀ y a', s'.env y = some (.ownerLive a') → ∃ v, s'.heap a' = some v) ∧
    (∀ b m src a', s'.env b = some (.borrowLive m src a') → ∃ v, s'.heap a' = some v) := by
  have hs' : ({
      heap := update s.heap a none
      nextAddr := s.nextAddr
      env := update s.env x (some .ownerMoved)
    } : State).Safe := step_preserves_safe hs (Step.freeOwner hx hunb)
  refine ⟨hs'.heapTypeWall, hs'.ownerLiveInHeap, ?_⟩
  intro b m src a' hb
  exact no_use_after_free hs' b a' (Or.inr ⟨m, src, hb⟩)

/--
**Theorem 6 (`no_aliasing_mut_race`) — Freedom from Mutable Aliasing / Data Races.**

Why: In any reachable Core Zest state, any two distinct simultaneously active
borrows `b1 ≠ b2` where at least one is mutable (`m1 = .mut ∨ m2 = .mut`) MUST
target strictly disjoint heap addresses (`a1 ≠ a2`).
How: Direct consequence of `borrowExclusive` preserved across all `Steps` from
`State.empty`.
-/
theorem no_aliasing_mut_race {s : State} (hreach : Steps State.empty s)
    (b1 b2 : VarId) (m1 m2 : BorrowMode) (s1 s2 : VarId) (a1 a2 : Addr)
    (hb1 : s.env b1 = some (.borrowLive m1 s1 a1))
    (hb2 : s.env b2 = some (.borrowLive m2 s2 a2))
    (hne : b1 ≠ b2)
    (hmut : m1 = .mut ∨ m2 = .mut) :
    a1 ≠ a2 := by
  have hs : s.Safe := steps_preserves_safe empty_safe hreach
  exact hs.borrowExclusive b1 b2 m1 m2 s1 s2 a1 a2 hb1 hb2 hne hmut

end ZestProofs.CoreSafety
