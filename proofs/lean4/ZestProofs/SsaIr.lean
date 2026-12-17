/-!
# Executable Formal Semantics of `ZestSSA` IR (`src/zest_ssa/ir.zig`)

Why: Shrinks the Trusted Computing Base (TCB) of Zest's compiler verification
from hand-transcribed algebraic lemmas down to the actual SSA-CFG IR data
structures emitted and transformed by ZestSSA (`gvn`, `simplify_cfg`, `range`,
and `isel`). Every exported `ZestSSA.Func` executes directly under `evalFunc`,
enabling both:
1. Differential testing against Zest's own Zig interpreter (`src/zest_ssa/eval.zig`),
2. Machine-checked translation validation theorems (`evalFunc before = evalFunc after`)
   directly over real compiler-emitted IR.

How:
- Scalar integer types (`i1`, `i8`, `i16`, `i32`, `i64`) share a flat `BitVec 64`
  value representation masked to `ty.bits` after every operation (`maskBits`),
  matching `src/zest_ssa/eval.zig` bit-for-bit.
- Shift amounts follow Zest's x86_64 backend (`isel.zig`/`emit_mir.zig`):
  masked modulo 64 (`&&& 63#64`) for `i64`, modulo 32 (`&&& 31#64`) for
  `i8`/`i16`/`i32`, and trapping (rejected by `export_lean.zig`) for `i1`.
- `Term.brIfBt` directly models x86_64 `bt` bitmask membership (`d.toNat % 64`).
- Control-flow edges snapshot argument values before binding target block
  parameters (`bindParams`), giving exact parallel-assignment semantics.
- Execution is bounded by `fuel : Nat` (basic-block steps) so `evalFunc` is
  total, executable in Lean's kernel, and provably fuel-monotone.
-/

namespace ZestProofs.SsaIr

/-- Scalar integer types modeled by `SsaIr` (1-to-1 with `ir.ScalarType` integer subset). -/
inductive Ty where
  | i1
  | i8
  | i16
  | i32
  | i64
  deriving Repr, DecidableEq, BEq

/-- Bit width of a scalar integer type. -/
def Ty.bits : Ty → Nat
  | .i1  => 1
  | .i8  => 8
  | .i16 => 16
  | .i32 => 32
  | .i64 => 64

/-- Integer comparison predicates (1-to-1 with `ir.ICmpCond`). -/
inductive Cond where
  | eq
  | ne
  | slt
  | sle
  | sgt
  | sge
  | ult
  | ule
  | ugt
  | uge
  deriving Repr, DecidableEq, BEq

/-- Pure and trapping scalar SSA instruction operations (1-to-1 with modeled `ir.Opcode` subset). -/
inductive InstOp where
  | iconst (imm : BitVec 64)
  | add (a b : Nat)
  | sub (a b : Nat)
  | mul (a b : Nat)
  | mulHiU (a b : Nat)
  | divU (a b : Nat)
  | divS (a b : Nat)
  | remU (a b : Nat)
  | remS (a b : Nat)
  | bitAnd (a b : Nat)
  | bitOr (a b : Nat)
  | bitXor (a b : Nat)
  | shl (a b : Nat)
  | shrU (a b : Nat)
  | shrS (a b : Nat)
  | neg (a : Nat)
  | bitNot (a : Nat)
  | clz (a : Nat)
  | ctz (a : Nat)
  | popcnt (a : Nat)
  | bswap (a : Nat)
  | rotl (a b : Nat)
  | rotr (a b : Nat)
  | zext (srcTy : Ty) (a : Nat)
  | sext (srcTy : Ty) (a : Nat)
  | trunc (a : Nat)
  | icmp (cond : Cond) (opTy : Ty) (a b : Nat)
  | select (cond t f : Nat)
  deriving Repr, DecidableEq, BEq

/-- A non-terminator SSA instruction binding result `id` of type `ty`. -/
structure Inst where
  id : Nat
  ty : Ty
  op : InstOp
  deriving Repr, DecidableEq, BEq

/-- One inclusive unsigned range case `[lo, hi]` of a `br_table` terminator. -/
structure SwitchCase where
  lo : BitVec 64
  hi : BitVec 64
  target : Nat
  args : List Nat
  deriving Repr, DecidableEq, BEq

/-- Basic-block terminator (1-to-1 with `ir.Opcode` terminators plus fused `brIfBt`). -/
inductive Term where
  | jmp (target : Nat) (args : List Nat)
  | brIf (cond : Nat) (thenBb : Nat) (thenArgs : List Nat) (elseBb : Nat) (elseArgs : List Nat)
  /-- Fused x86_64 `br_if_bt`: branches to `thenBb` iff `d ≤u span ∧ mask.getLsbD (d.toNat % 64)`. -/
  | brIfBt (dVal spanVal maskVal : Nat) (thenBb : Nat) (thenArgs : List Nat) (elseBb : Nat) (elseArgs : List Nat)
  | brTable (val : Nat) (defaultBb : Nat) (defaultArgs : List Nat) (cases : List SwitchCase)
  | ret (vals : List Nat)
  | trap
  | unreach
  deriving Repr, DecidableEq, BEq

/-- A block parameter binding SSA value `id` of type `ty`. -/
structure BlockParam where
  id : Nat
  ty : Ty
  deriving Repr, DecidableEq, BEq

/-- A single basic block in SSA-CFG form with block parameters and a terminator. -/
structure Block where
  params : List BlockParam
  insts : List Inst
  term : Term
  deriving Repr, DecidableEq, BEq

/-- A complete `ZestSSA` function (`blocks[0]` is the entry block). -/
structure Func where
  name : String
  blocks : List Block
  deriving Repr, DecidableEq, BEq

/-- Execution outcome of `evalFunc`. -/
inductive EvalResult where
  | ok (val : BitVec 64)
  | trapped
  | outOfFuel
  deriving Repr, DecidableEq, BEq

/-- Register file mapping each SSA `InstId` (`Nat`) to its masked 64-bit value. -/
abbrev Env := Nat → BitVec 64

/-- Empty register file mapping every `InstId` to `0#64`. -/
def emptyEnv : Env := fun _ => 0#64

/-- Functional update of a single SSA register `id` to `v`. -/
def updateEnv (env : Env) (id : Nat) (v : BitVec 64) : Env :=
  fun k => if k == id then v else env k

/-- Masks `v` to the low `ty.bits` bits (exact match with `eval.zig:maskBits`). -/
def maskBits (v : BitVec 64) : Ty → BitVec 64
  | .i1  => v &&& 0x1#64
  | .i8  => v &&& 0xFF#64
  | .i16 => v &&& 0xFFFF#64
  | .i32 => v &&& 0xFFFFFFFF#64
  | .i64 => v

/-- Sign-extends the low `ty.bits` bits of `v` into 64 bits (exact match with `eval.zig:sextBits`). -/
def sextBits (v : BitVec 64) : Ty → BitVec 64
  | .i1  => BitVec.sshiftRight (v <<< 63) 63
  | .i8  => BitVec.sshiftRight (v <<< 56) 56
  | .i16 => BitVec.sshiftRight (v <<< 48) 48
  | .i32 => BitVec.sshiftRight (v <<< 32) 32
  | .i64 => v

/-- Signed minimum value (`-2^(w-1)`) represented as a sign-extended 64-bit two's-complement word. -/
def minSignedBits : Ty → BitVec 64
  | .i1  => 0xFFFFFFFFFFFFFFFF#64
  | .i8  => 0xFFFFFFFFFFFFFF80#64
  | .i16 => 0xFFFFFFFFFFFF8000#64
  | .i32 => 0xFFFFFFFF80000000#64
  | .i64 => 0x8000000000000000#64

/-- Evaluates an integer comparison at width `opTy` (exact match with `eval.zig` `.icmp`). -/
def evalCond (c : Cond) (opTy : Ty) (a b : BitVec 64) : Bool :=
  let ua := maskBits a opTy
  let ub := maskBits b opTy
  let sa := sextBits ua opTy
  let sb := sextBits ub opTy
  match c with
  | .eq  => ua == ub
  | .ne  => ua != ub
  | .ult => BitVec.ult ua ub
  | .ule => BitVec.ule ua ub
  | .ugt => BitVec.ult ub ua
  | .uge => BitVec.ule ub ua
  | .slt => BitVec.slt sa sb
  | .sle => BitVec.sle sa sb
  | .sgt => BitVec.slt sb sa
  | .sge => BitVec.sle sb sa

/-- Counts leading zero bits in the low `w` bits of `v`. -/
def clzAux (v : BitVec 64) : Nat → Nat
  | 0 => 0
  | n + 1 => if v.getLsbD n then 0 else 1 + clzAux v n

/-- Width-aware count-leading-zeros (`@clz`). -/
def clzBits (v : BitVec 64) (ty : Ty) : BitVec 64 :=
  BitVec.ofNat 64 (clzAux (maskBits v ty) ty.bits)

/-- Counts trailing zero bits in the low `w` bits of `v` starting at bit index `idx`. -/
def ctzAux (v : BitVec 64) (idx : Nat) : Nat → Nat
  | 0 => 0
  | rem + 1 => if v.getLsbD idx then 0 else 1 + ctzAux v (idx + 1) rem

/-- Width-aware count-trailing-zeros (`@ctz`). -/
def ctzBits (v : BitVec 64) (ty : Ty) : BitVec 64 :=
  BitVec.ofNat 64 (ctzAux (maskBits v ty) 0 ty.bits)

/-- Counts set bits in the low `w` bits of `v`. -/
def popcntAux (v : BitVec 64) : Nat → Nat
  | 0 => 0
  | n + 1 => (if v.getLsbD n then 1 else 0) + popcntAux v n

/-- Width-aware population count (`@popCount`). -/
def popcntBits (v : BitVec 64) (ty : Ty) : BitVec 64 :=
  BitVec.ofNat 64 (popcntAux (maskBits v ty) ty.bits)

/-- Width-aware byte swap (`@byteSwap`). -/
def bswapBits (v : BitVec 64) : Ty → BitVec 64
  | .i1  => v &&& 0x1#64
  | .i8  => v &&& 0xFF#64
  | .i16 =>
    let b0 := (v &&& 0x00FF#64) <<< 8
    let b1 := (v &&& 0xFF00#64) >>> 8
    b0 ||| b1
  | .i32 =>
    let b0 := (v &&& 0x000000FF#64) <<< 24
    let b1 := (v &&& 0x0000FF00#64) <<< 8
    let b2 := (v &&& 0x00FF0000#64) >>> 8
    let b3 := (v &&& 0xFF000000#64) >>> 24
    b0 ||| b1 ||| b2 ||| b3
  | .i64 =>
    let b0 := (v &&& 0x00000000000000FF#64) <<< 56
    let b1 := (v &&& 0x000000000000FF00#64) <<< 40
    let b2 := (v &&& 0x0000000000FF0000#64) <<< 24
    let b3 := (v &&& 0x00000000FF000000#64) <<< 8
    let b4 := (v &&& 0x000000FF00000000#64) >>> 8
    let b5 := (v &&& 0x0000FF0000000000#64) >>> 24
    let b6 := (v &&& 0x00FF000000000000#64) >>> 40
    let b7 := (v &&& 0xFF00000000000000#64) >>> 56
    b0 ||| b1 ||| b2 ||| b3 ||| b4 ||| b5 ||| b6 ||| b7

/-- Width-aware rotate-left (`std.math.rotl`). -/
def rotlBits (a b : BitVec 64) (ty : Ty) : BitVec 64 :=
  let w := ty.bits
  let ua := maskBits a ty
  let s := b.toNat % w
  if s == 0 then ua
  else maskBits ((ua <<< s) ||| (ua >>> (w - s))) ty

/-- Width-aware rotate-right (`std.math.rotr`). -/
def rotrBits (a b : BitVec 64) (ty : Ty) : BitVec 64 :=
  let w := ty.bits
  let ua := maskBits a ty
  let s := b.toNat % w
  if s == 0 then ua
  else maskBits ((ua >>> s) ||| (ua <<< (w - s))) ty

/-- Shift-count bitmask matching Zest's x86_64 lowering (`& 63` for `i64`, `& 31` for `i8`/`i16`/`i32`). -/
def shiftMask : Ty → BitVec 64
  | .i64 => 63#64
  | _    => 31#64

/-- Evaluates a single non-terminator instruction, returning `none` on trap (div/rem by 0, signed overflow, or unsupported `i1` shift/rotate). -/
def evalInstOp (env : Env) (ty : Ty) : InstOp → Option (BitVec 64)
  | .iconst imm => some (maskBits imm ty)
  | .add a b => some (maskBits (env a + env b) ty)
  | .sub a b => some (maskBits (env a - env b) ty)
  | .mul a b => some (maskBits (env a * env b) ty)
  | .mulHiU a b =>
    let ua := maskBits (env a) ty
    let ub := maskBits (env b) ty
    let p : BitVec 128 := BitVec.zeroExtend 128 ua * BitVec.zeroExtend 128 ub
    some (maskBits (BitVec.truncate 64 (p >>> ty.bits)) ty)
  | .divU a b =>
    let ua := maskBits (env a) ty
    let ub := maskBits (env b) ty
    if ub == 0#64 then none
    else some (maskBits (ua / ub) ty)
  | .remU a b =>
    let ua := maskBits (env a) ty
    let ub := maskBits (env b) ty
    if ub == 0#64 then none
    else some (maskBits (ua % ub) ty)
  | .divS a b =>
    let sa := sextBits (env a) ty
    let sb := sextBits (env b) ty
    if sb == 0#64 || (sa == minSignedBits ty && sb == 0xFFFFFFFFFFFFFFFF#64) then none
    else some (maskBits (BitVec.sdiv sa sb) ty)
  | .remS a b =>
    let sa := sextBits (env a) ty
    let sb := sextBits (env b) ty
    if sb == 0#64 || (sa == minSignedBits ty && sb == 0xFFFFFFFFFFFFFFFF#64) then none
    else some (maskBits (BitVec.srem sa sb) ty)
  | .bitAnd a b => some (maskBits (env a &&& env b) ty)
  | .bitOr a b => some (maskBits (env a ||| env b) ty)
  | .bitXor a b => some (maskBits (env a ^^^ env b) ty)
  | .shl a b =>
    if ty == .i1 then none
    else
      let sh := (env b &&& shiftMask ty).toNat
      some (maskBits (maskBits (env a) ty <<< sh) ty)
  | .shrU a b =>
    if ty == .i1 then none
    else
      let sh := (env b &&& shiftMask ty).toNat
      some (maskBits (maskBits (env a) ty >>> sh) ty)
  | .shrS a b =>
    if ty == .i1 then none
    else
      let sh := (env b &&& shiftMask ty).toNat
      some (maskBits (BitVec.sshiftRight (sextBits (env a) ty) sh) ty)
  | .neg a => some (maskBits (0#64 - env a) ty)
  | .bitNot a => some (maskBits (~~~(env a)) ty)
  | .clz a => some (clzBits (env a) ty)
  | .ctz a => some (ctzBits (env a) ty)
  | .popcnt a => some (popcntBits (env a) ty)
  | .bswap a => some (bswapBits (env a) ty)
  | .rotl a b =>
    if ty == .i1 then none
    else some (rotlBits (env a) (env b) ty)
  | .rotr a b =>
    if ty == .i1 then none
    else some (rotrBits (env a) (env b) ty)
  | .zext srcTy a => some (maskBits (maskBits (env a) srcTy) ty)
  | .sext srcTy a => some (maskBits (sextBits (env a) srcTy) ty)
  | .trunc a => some (maskBits (env a) ty)
  | .icmp cond opTy a b =>
    some (if evalCond cond opTy (env a) (env b) then 1#64 else 0#64)
  | .select cond t f =>
    let chosen := if (env cond &&& 1#64) != 0#64 then env t else env f
    some (maskBits chosen ty)

/-- Executes a list of non-terminator instructions in order, stopping on the first trap. -/
def evalInsts (env : Env) : List Inst → Option Env
  | [] => some env
  | i :: rest =>
    match evalInstOp env i.ty i.op with
    | none => none
    | some v => evalInsts (updateEnv env i.id v) rest

/-- Binds pre-evaluated argument values to target block parameters (parallel assignment). -/
def bindParams (env : Env) : List BlockParam → List (BitVec 64) → Env
  | [], _ => env
  | _, [] => env
  | p :: ps, v :: vs => bindParams (updateEnv env p.id (maskBits v p.ty)) ps vs

/-- Resolves the first matching `[lo, hi]` case of a `br_table` terminator. -/
def findSwitchCase (v : BitVec 64) (defaultBb : Nat) (defaultArgs : List Nat) :
    List SwitchCase → Nat × List Nat
  | [] => (defaultBb, defaultArgs)
  | c :: rest =>
    if BitVec.ule c.lo v && BitVec.ule v c.hi then (c.target, c.args)
    else findSwitchCase v defaultBb defaultArgs rest

/-- Single-block transition outcome returned by `evalTerm`. -/
inductive TermStep where
  | jump (target : Nat) (argVals : List (BitVec 64))
  | ret (val : BitVec 64)
  | trap
  deriving Repr, DecidableEq, BEq

/-- Evaluates a block terminator in register file `env`, snapshotting edge argument values. -/
def evalTerm (env : Env) : Term → TermStep
  | .jmp target args => .jump target (args.map env)
  | .brIf cond thenBb thenArgs elseBb elseArgs =>
    if (env cond &&& 1#64) != 0#64 then
      .jump thenBb (thenArgs.map env)
    else
      .jump elseBb (elseArgs.map env)
  | .brIfBt dVal spanVal maskVal thenBb thenArgs elseBb elseArgs =>
    let d := env dVal
    let span := env spanVal
    let mask := env maskVal
    if BitVec.ule d span && mask.getLsbD (d.toNat % 64) then
      .jump thenBb (thenArgs.map env)
    else
      .jump elseBb (elseArgs.map env)
  | .brTable val defaultBb defaultArgs cases =>
    let (tgt, args) := findSwitchCase (env val) defaultBb defaultArgs cases
    .jump tgt (args.map env)
  | .ret vals =>
    match vals with
    | [] => .ret 0#64
    | v :: _ => .ret (env v)
  | .trap => .trap
  | .unreach => .trap

/-- Fuel-bounded CFG execution loop starting at block index `bbIdx` in state `env`. -/
def evalBlocks (blocks : List Block) (bbIdx : Nat) (env : Env) : Nat → EvalResult
  | 0 => .outOfFuel
  | fuel + 1 =>
    match blocks[bbIdx]? with
    | none => .trapped
    | some blk =>
      match evalInsts env blk.insts with
      | none => .trapped
      | some env' =>
        match evalTerm env' blk.term with
        | .ret v => .ok v
        | .trap => .trapped
        | .jump target argVals =>
          match blocks[target]? with
          | none => .trapped
          | some tblk =>
            evalBlocks blocks target (bindParams env' tblk.params argVals) fuel

/--
Top-level executable semantics of a `ZestSSA.Func`.

Why: Binds `args` to entry block (`blocks[0]`) parameters with width masking
and runs `evalBlocks` for at most `fuel` basic-block transitions.
-/
def evalFunc (f : Func) (args : List (BitVec 64)) (fuel : Nat) : EvalResult :=
  match f.blocks[0]? with
  | none => .trapped
  | some entry =>
    let env0 := bindParams emptyEnv entry.params args
    evalBlocks f.blocks 0 env0 fuel

/-! ## Structural Properties of `evalFunc` -/

/--
**Theorem 1 (`evalFunc_deterministic`) — Execution Determinism.**

Why: Guarantees `evalFunc` is a pure mathematical function of `(f, args, fuel)`,
so translation validation (`evalFunc before = evalFunc after`) is well-defined
without nondeterminism or hidden state.
-/
theorem evalFunc_deterministic (f : Func) (args : List (BitVec 64)) (fuel : Nat)
    (r1 r2 : EvalResult)
    (h1 : evalFunc f args fuel = r1) (h2 : evalFunc f args fuel = r2) :
    r1 = r2 :=
  h1.symm.trans h2

/--
Internal fuel-monotonicity lemma for `evalBlocks`: once a run returns `.ok v`
or `.trapped`, increasing `fuel` preserves the exact same result.

How: Induction on `fuel`, decomposing `fuel' = k + 1` whenever `fuel ≤ fuel'`
and `fuel = n + 1`, then applying the inductive hypothesis on the successor
block state.
-/
theorem evalBlocks_fuel_mono (blocks : List Block) (bbIdx : Nat) (env : Env)
    (fuel fuel' : Nat) (r : EvalResult)
    (hle : fuel ≤ fuel') (hne : r ≠ .outOfFuel)
    (heval : evalBlocks blocks bbIdx env fuel = r) :
    evalBlocks blocks bbIdx env fuel' = r := by
  induction fuel generalizing bbIdx env fuel' with
  | zero =>
    simp [evalBlocks] at heval
    exact absurd heval.symm hne
  | succ n ih =>
    cases fuel' with
    | zero => omega
    | succ m =>
      have hnm : n ≤ m := Nat.le_of_succ_le_succ hle
      simp only [evalBlocks] at heval ⊢
      cases hblk : blocks[bbIdx]? with
      | none =>
        simp only [hblk] at heval ⊢
        exact heval
      | some blk =>
        simp only [hblk] at heval ⊢
        cases hinsts : evalInsts env blk.insts with
        | none =>
          simp only [hinsts] at heval ⊢
          exact heval
        | some env' =>
          simp only [hinsts] at heval ⊢
          cases hterm : evalTerm env' blk.term with
          | ret v =>
            simp only [hterm] at heval ⊢
            exact heval
          | trap =>
            simp only [hterm] at heval ⊢
            exact heval
          | jump target argVals =>
            simp only [hterm] at heval ⊢
            cases htblk : blocks[target]? with
            | none =>
              simp only [htblk] at heval ⊢
              exact heval
            | some tblk =>
              simp only [htblk] at heval ⊢
              exact ih target (bindParams env' tblk.params argVals) m hnm heval

/--
**Theorem 2 (`evalFunc_fuel_mono_ok`) — Fuel Monotonicity for Returning Runs.**

Why: A proof that `evalFunc f args fuel = .ok v` for some concrete fuel bound
automatically lifts to every larger fuel budget `fuel' ≥ fuel`.
-/
theorem evalFunc_fuel_mono_ok (f : Func) (args : List (BitVec 64))
    (fuel fuel' : Nat) (v : BitVec 64)
    (hle : fuel ≤ fuel') (heval : evalFunc f args fuel = .ok v) :
    evalFunc f args fuel' = .ok v := by
  unfold evalFunc at heval ⊢
  cases h0 : f.blocks[0]? with
  | none =>
    rw [h0] at heval
    cases heval
  | some entry =>
    simp only [h0] at heval ⊢
    exact evalBlocks_fuel_mono f.blocks 0 (bindParams emptyEnv entry.params args)
      fuel fuel' (.ok v) hle (by intro h; cases h) heval

/--
**Theorem 3 (`evalFunc_fuel_mono_trapped`) — Fuel Monotonicity for Trapping Runs.**

Why: Ensures trapping behavior (e.g. `div_u` by 0 or `trap`) is invariant under
increasing fuel.
-/
theorem evalFunc_fuel_mono_trapped (f : Func) (args : List (BitVec 64))
    (fuel fuel' : Nat)
    (hle : fuel ≤ fuel') (heval : evalFunc f args fuel = .trapped) :
    evalFunc f args fuel' = .trapped := by
  unfold evalFunc at heval ⊢
  cases h0 : f.blocks[0]? with
  | none => rfl
  | some entry =>
    simp only [h0] at heval ⊢
    exact evalBlocks_fuel_mono f.blocks 0 (bindParams emptyEnv entry.params args)
      fuel fuel' .trapped hle (by intro h; cases h) heval

/--
Helper: under `d ≤ 63`, `(d &&& 63#64) = d` and `((mask >>> d.toNat) &&& 1#64 != 0#64)`
equals `mask.getLsbD (d.toNat % 64)`.

Why: Bridges ZestSSA's `shr_u` + `bit_and 1` IR sequence with x86_64 `bt` (`% 64`)
in `evalTerm_brIf_bitmask_eq_brIfBt`.
-/
theorem bitmask_shr_eq_getLsbD_mod64 (d span mask : BitVec 64)
    (hspan : BitVec.ule span 63#64 = true) :
    (BitVec.ule d span && (((mask >>> (d &&& 63#64).toNat) &&& 1#64) != 0#64)) =
    (BitVec.ule d span && mask.getLsbD (d.toNat % 64)) := by
  cases hle : BitVec.ule d span
  · simp
  · simp only [Bool.true_and]
    have hd_lt : d.toNat < 64 := by
      have h1 : d.toNat ≤ span.toNat := by simpa [BitVec.ule] using hle
      have h2 : span.toNat ≤ 63 := by simpa [BitVec.ule] using hspan
      omega
    have hmod : d.toNat % 64 = d.toNat := Nat.mod_eq_of_lt hd_lt
    rw [hmod]
    have hmask_eq : (d &&& 63#64) = d := by
      apply BitVec.eq_of_getLsbD_eq
      intro i hi
      simp only [BitVec.getLsbD_and]
      by_cases h6 : i < 6
      · have h63 : (63#64).getLsbD i = true := by revert i h6; decide
        simp [h63]
      · have hd0 : d.getLsbD i = false := by
          simp only [BitVec.getLsbD, Nat.testBit, Nat.shiftRight_eq_div_pow]
          have hpow : 64 ≤ 2 ^ i := by
            have : 2 ^ 6 ≤ 2 ^ i := Nat.pow_le_pow_right (by decide) (by omega)
            simpa using this
          have hdiv : d.toNat / 2 ^ i = 0 := Nat.div_eq_of_lt (Nat.lt_of_lt_of_le hd_lt hpow)
          simp [hdiv]
        simp [hd0]
    rw [hmask_eq]
    cases hget : mask.getLsbD d.toNat
    · have heq : ((mask >>> d.toNat) &&& 1#64) = 0#64 := by
        apply BitVec.eq_of_getLsbD_eq
        intro i hi
        simp only [BitVec.getLsbD_and, BitVec.getLsbD_zero]
        cases i with
        | zero => simp [hget]
        | succ k =>
          have h1 : (1#64).getLsbD (k + 1) = false := by
            simp only [BitVec.getLsbD, BitVec.toNat_ofNat, Nat.reducePow, Nat.reduceMod,
              Nat.testBit, Nat.shiftRight_eq_div_pow]
            have : 1 / 2 ^ (k + 1) = 0 :=
              Nat.div_eq_of_lt (Nat.lt_of_lt_of_le (by decide : 1 < 2 ^ 1)
                (Nat.pow_le_pow_right (by decide) (Nat.succ_le_succ (Nat.zero_le k))))
            simp [this]
          simp [h1]
      simp [heq]
    · have hne : ((mask >>> d.toNat) &&& 1#64) ≠ 0#64 := by
        intro hzero
        have h0 := congrArg (fun v => v.getLsbD 0) hzero
        simp [hget] at h0
      simp [hne]

/--
**Theorem 4 (`evalTerm_brIf_bitmask_eq_brIfBt`) — Soundness of `br_if_bt` Fusion.**

Why: `src/zest_ssa/arch/x86_64/isel.zig` fuses `br_if` over a 64-bit bitmask
membership condition `(d ≤u span) & (((mask >>> (d & 63)) & 1) != 0)` into a
single x86_64 `br_if_bt` terminator. This theorem proves that whenever
`span ≤ 63`, `evalTerm` on the fused `Term.brIfBt` produces the exact same
`TermStep` (target block and parallel argument snapshot) as `Term.brIf` on the
unfused SSA condition.
-/
theorem evalTerm_brIf_bitmask_eq_brIfBt
    (env : Env) (condId dId spanId maskId thenBb elseBb : Nat)
    (thenArgs elseArgs : List Nat)
    (hspan : BitVec.ule (env spanId) 63#64 = true)
    (hcond : env condId =
      if (BitVec.ule (env dId) (env spanId) &&
          (((env maskId >>> ((env dId &&& 63#64).toNat)) &&& 1#64) != 0#64))
      then 1#64 else 0#64) :
    evalTerm env (.brIf condId thenBb thenArgs elseBb elseArgs) =
    evalTerm env (.brIfBt dId spanId maskId thenBb thenArgs elseBb elseArgs) := by
  simp only [evalTerm, hcond]
  rw [bitmask_shr_eq_getLsbD_mod64 (env dId) (env spanId) (env maskId) hspan]
  cases h : (BitVec.ule (env dId) (env spanId) && (env maskId).getLsbD ((env dId).toNat % 64)) <;>
    simp

end ZestProofs.SsaIr
