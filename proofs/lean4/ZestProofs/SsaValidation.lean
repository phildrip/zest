import ZestProofs.SsaIr

/-!
# Translation Validation Proofs for Real `ZestSSA` Compiler Passes

Why: Mechanically validates concrete `(before, after)` `ZestSSA.Func` pairs
exported directly by `src/zest_ssa/export_lean.zig` from real `gvn.run` and
`simplify_cfg.run` executions (`src/zest_ssa/diff_lean.zig --dump-validation`).
Rather than proving abstract algebraic identities in isolation, each theorem
proves full IR-level semantic equivalence directly over `SsaIr.evalFunc` for
every 64-bit input bitvector.

How:
- Every `*_before` and `*_after` definition below is verbatim output from
  `export_lean.exportTranslationValidationPair` after running `gvn.run` or
  `simplify_cfg.run` on real `ir.Func` objects.
- Proofs unfold `evalFunc` symbolically over `BitVec 64` and close using only
  Lean's kernel (zero `sorry`s, zero external axioms).
-/

namespace ZestProofs.SsaValidation

open ZestProofs.SsaIr

/-! ## Pair 1: `gvn.run` Algebraic Cancellation `(a + b) - a` → `b` -/

def gvnAddSubCancel_before : ZestProofs.SsaIr.Func := {
  name := "tv_gvn_add_sub_cancel",
  blocks := [
    { params := [{ id := 0, ty := .i64 }, { id := 1, ty := .i64 }],
      insts := [
        { id := 2, ty := .i64, op := .add 0 1 },
        { id := 3, ty := .i64, op := .sub 2 0 }
      ],
      term := .ret [3] }
  ]
}

def gvnAddSubCancel_after : ZestProofs.SsaIr.Func := {
  name := "tv_gvn_add_sub_cancel",
  blocks := [
    { params := [{ id := 0, ty := .i64 }, { id := 1, ty := .i64 }],
      insts := [
      ],
      term := .ret [1] }
  ]
}

/--
**Translation Validation 1 (`gvnAddSubCancel_valid`) — `gvn.run` `(a + b) - a = b`.**

Why: Proves that ZestSSA's real `gvn.run` pass preserves exact 64-bit modular
semantics for every `(a, b : BitVec 64)` and every `fuel ≥ 1`.
-/
theorem gvnAddSubCancel_valid (a b : BitVec 64) (fuel : Nat) (hf : fuel ≥ 1) :
    evalFunc gvnAddSubCancel_before [a, b] fuel =
    evalFunc gvnAddSubCancel_after [a, b] fuel := by
  cases fuel with
  | zero => omega
  | succ k =>
    simp [gvnAddSubCancel_before, gvnAddSubCancel_after, evalFunc, evalBlocks,
      evalInsts, evalInstOp, evalTerm, bindParams, updateEnv, maskBits]
    rw [BitVec.add_comm, BitVec.add_sub_cancel]

/-! ## Pair 2: `gvn.run` Constant Folding & Bitwise Identity `(x ^ x) + (6 * 7)` → `42` -/

def gvnConstFold_before : ZestProofs.SsaIr.Func := {
  name := "tv_gvn_const_fold",
  blocks := [
    { params := [{ id := 0, ty := .i64 }],
      insts := [
        { id := 1, ty := .i64, op := .iconst 0x6#64 },
        { id := 2, ty := .i64, op := .iconst 0x7#64 },
        { id := 3, ty := .i64, op := .bitXor 0 0 },
        { id := 4, ty := .i64, op := .mul 1 2 },
        { id := 5, ty := .i64, op := .add 3 4 }
      ],
      term := .ret [5] }
  ]
}

def gvnConstFold_after : ZestProofs.SsaIr.Func := {
  name := "tv_gvn_const_fold",
  blocks := [
    { params := [{ id := 0, ty := .i64 }],
      insts := [
        { id := 4, ty := .i64, op := .iconst 0x2a#64 }
      ],
      term := .ret [4] }
  ]
}

/--
**Translation Validation 2 (`gvnConstFold_valid`) — `gvn.run` Constant & Identity Folding.**

Why: Proves that folding `x ^^^ x` to `0` and `6 * 7` to `0x2a` preserves exact
evaluation across all 64-bit inputs `x`.
-/
theorem gvnConstFold_valid (x : BitVec 64) (fuel : Nat) (hf : fuel ≥ 1) :
    evalFunc gvnConstFold_before [x] fuel =
    evalFunc gvnConstFold_after [x] fuel := by
  cases fuel with
  | zero => omega
  | succ k =>
    simp [gvnConstFold_before, gvnConstFold_after, evalFunc, evalBlocks,
      evalInsts, evalInstOp, evalTerm, bindParams, updateEnv, maskBits]

/-! ## Pair 3: `simplify_cfg.run` Constant-Branch Folding & Dead-Block Elimination -/

def simplifyCfgConstBranch_before : ZestProofs.SsaIr.Func := {
  name := "tv_simplify_cfg_const_br",
  blocks := [
    { params := [{ id := 0, ty := .i64 }],
      insts := [
        { id := 1, ty := .i1, op := .iconst 0x1#64 },
        { id := 2, ty := .i64, op := .iconst 0x1#64 },
        { id := 3, ty := .i64, op := .iconst 0x63#64 }
      ],
      term := .brIf 1 1 [] 2 [] },
    { params := [],
      insts := [
        { id := 5, ty := .i64, op := .add 0 2 }
      ],
      term := .jmp 3 [5] },
    { params := [],
      insts := [
        { id := 7, ty := .i64, op := .add 0 3 }
      ],
      term := .jmp 3 [7] },
    { params := [{ id := 9, ty := .i64 }],
      insts := [
      ],
      term := .ret [9] }
  ]
}

def simplifyCfgConstBranch_after : ZestProofs.SsaIr.Func := {
  name := "tv_simplify_cfg_const_br",
  blocks := [
    { params := [{ id := 0, ty := .i64 }],
      insts := [
        { id := 1, ty := .i1, op := .iconst 0x1#64 },
        { id := 2, ty := .i64, op := .iconst 0x1#64 },
        { id := 3, ty := .i64, op := .iconst 0x63#64 },
        { id := 5, ty := .i64, op := .add 0 2 }
      ],
      term := .ret [5] }
  ]
}

/--
**Translation Validation 3 (`simplifyCfgConstBranch_valid`) — `simplify_cfg.run` CFG Collapse.**

Why: Proves that collapsing a 4-block diamond CFG with a constant `br_if` and
block-parameter merge into a single straight-line block preserves exact output
for every `x : BitVec 64` (with `fuel ≥ 3` so the unoptimized 3-block path
completes).
-/
theorem simplifyCfgConstBranch_valid (x : BitVec 64) (fuel : Nat) (hf : fuel ≥ 3) :
    evalFunc simplifyCfgConstBranch_before [x] fuel =
    evalFunc simplifyCfgConstBranch_after [x] fuel := by
  rcases fuel with _ | _ | _ | k
  · omega
  · omega
  · omega
  · simp [simplifyCfgConstBranch_before, simplifyCfgConstBranch_after, evalFunc,
      evalBlocks, evalInsts, evalInstOp, evalTerm, bindParams, updateEnv, maskBits]

/-! ## Pair 4: `simplify_cfg.run` Value-Level Range Fold `(x ≥ 0x41) ∧ (x ≤ 0x5A)` → `(x - 0x41) ≤u 25` -/

def simplifyCfgRangeFold_before : ZestProofs.SsaIr.Func := {
  name := "tv_simplify_cfg_range_fold",
  blocks := [
    { params := [{ id := 0, ty := .i8 }],
      insts := [
        { id := 1, ty := .i8, op := .iconst 0x41#64 },
        { id := 2, ty := .i8, op := .iconst 0x5a#64 },
        { id := 3, ty := .i1, op := .icmp .uge .i8 0 1 },
        { id := 4, ty := .i1, op := .icmp .ule .i8 0 2 },
        { id := 5, ty := .i1, op := .bitAnd 3 4 }
      ],
      term := .ret [5] }
  ]
}

def simplifyCfgRangeFold_after : ZestProofs.SsaIr.Func := {
  name := "tv_simplify_cfg_range_fold",
  blocks := [
    { params := [{ id := 0, ty := .i8 }],
      insts := [
        { id := 1, ty := .i8, op := .iconst 0x41#64 },
        { id := 2, ty := .i8, op := .iconst 0x5a#64 },
        { id := 3, ty := .i1, op := .icmp .uge .i8 0 1 },
        { id := 4, ty := .i1, op := .icmp .ule .i8 0 2 },
        { id := 7, ty := .i8, op := .iconst 0x41#64 },
        { id := 8, ty := .i8, op := .sub 0 7 },
        { id := 9, ty := .i8, op := .iconst 0x19#64 },
        { id := 10, ty := .i1, op := .icmp .ule .i8 8 9 },
        { id := 5, ty := .i1, op := .bitAnd 3 4 }
      ],
      term := .ret [10] }
  ]
}

/-- Helper: 8-bit ASCII uppercase interval check equivalence in `BitVec 64` masked form. -/
private theorem range_fold_i8_eq (b : BitVec 8) :
    let v : BitVec 64 := BitVec.zeroExtend 64 b
    ((if BitVec.ule 0x41#64 v then 1#64 else 0#64) &&&
     (if BitVec.ule v 0x5a#64 then 1#64 else 0#64) &&& 1#64) =
    (if BitVec.ule ((v - 0x41#64) &&& 0xFF#64) 0x19#64 then 1#64 else 0#64) := by
  revert b
  decide

/--
**Translation Validation 4 (`simplifyCfgRangeFold_valid`) — `simplify_cfg.run` Range Fold.**

Why: Proves that `simplify_cfg`'s value-level range check rewrite
`(x >=u 0x41) & (x <=u 0x5a)` → `(x - 0x41) <=u 0x19` over `.i8` inputs
preserves exact `evalFunc` output for every 64-bit input `x` and `fuel ≥ 1`.
How: Reduces `x &&& 0xFF#64` to `BitVec.zeroExtend 64 (BitVec.truncate 8 x)`
and discharges all 256 byte values via kernel reduction (`range_fold_i8_eq`).
-/
theorem simplifyCfgRangeFold_valid (x : BitVec 64) (fuel : Nat) (hf : fuel ≥ 1) :
    evalFunc simplifyCfgRangeFold_before [x] fuel =
    evalFunc simplifyCfgRangeFold_after [x] fuel := by
  cases fuel with
  | zero => omega
  | succ k =>
    have hmask : (x &&& 0xFF#64) = BitVec.zeroExtend 64 (BitVec.truncate 8 x) := by
      apply BitVec.eq_of_getLsbD_eq
      intro i hi
      simp only [BitVec.getLsbD_and, BitVec.getLsbD_setWidth]
      by_cases h8 : i < 8
      · have hff : (0xFF#64).getLsbD i = true := by revert i h8; decide
        simp [h8, hff, hi]
      · have hff : (0xFF#64).getLsbD i = false := by revert i h8 hi; decide
        simp [h8, hff]
    simp only [simplifyCfgRangeFold_before, simplifyCfgRangeFold_after, evalFunc, evalBlocks,
      evalInsts, evalInstOp, evalTerm, evalCond, bindParams, updateEnv, maskBits,
      List.getElem?_cons_zero, beq_self_eq_true, reduceIte, Nat.reduceBEq, Bool.false_eq_true]
    have h41 : (0x41#64 &&& 0xFF#64) = 0x41#64 := by decide
    have h5a : (0x5a#64 &&& 0xFF#64) = 0x5a#64 := by decide
    have h19 : (0x19#64 &&& 0xFF#64) = 0x19#64 := by decide
    have hff2 : (0xFF#64 &&& 0xFF#64) = 0xFF#64 := by decide
    have hre : ∀ y : BitVec 64, ((y &&& 0xFF#64) &&& 0xFF#64) = (y &&& 0xFF#64) := fun y => by
      rw [BitVec.and_assoc, hff2]
    simp only [h41, h5a, h19, hre]
    simp only [hmask]
    congr 1
    exact range_fold_i8_eq (BitVec.truncate 8 x)

end ZestProofs.SsaValidation
