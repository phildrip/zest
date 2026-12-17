/-!
# ZestSSA Rewrite Soundness Proofs (Waves P1–P4)

Why: ZestSSA (`src/zest_ssa/gvn.zig`, `src/zest_ssa/simplify_cfg.zig`, and
`src/zest_ssa/arch/x86_64/emit_mir.zig`) applies algebraic, bitwise, and control-flow
peephole rewrites over fixed-width two's-complement machine integers. A subtle
wrap-around or bit-width bug in any rewrite silently miscompiles user code.

How: Each rewrite is formalized over Lean 4's core `BitVec` type (exact
modulo-`2^n` semantics) and proved inside Lean's kernel using only standard
core axioms (zero `sorry`s, zero `bv_decide` / `ofReduceBool` trust escapes).
-/

namespace ZestProofs.ZestSSA

/--
Pack four little-endian bytes `(b0, b1, b2, b3)` into a 32-bit word where `b0`
occupies bits `[0..7]` and `b3` occupies bits `[24..31]`.

Why: Models a little-endian `u32` memory load on x86_64 before `bswap32`.
How: Zero-extends each byte to 32 bits, shifts to its byte lane, and ORs them.
-/
def packLe32 (b0 b1 b2 b3 : BitVec 8) : BitVec 32 :=
  (BitVec.zeroExtend 32 b3 <<< 24) |||
  (BitVec.zeroExtend 32 b2 <<< 16) |||
  (BitVec.zeroExtend 32 b1 <<< 8)  |||
  (BitVec.zeroExtend 32 b0)

/--
Byte-swap a 32-bit word (`x86_64` `bswap r32` instruction semantics).

Why: Models the target instruction emitted by Wave P3 `tryFoldBeLoad32`.
How: Extracts each byte via shift-and-mask and reassembles in reverse order.
-/
def bswap32 (w : BitVec 32) : BitVec 32 :=
  ((w &&& 0x000000FF#32) <<< 24) |||
  ((w &&& 0x0000FF00#32) <<< 8)  |||
  ((w &&& 0x00FF0000#32) >>> 8)  |||
  ((w &&& 0xFF000000#32) >>> 24)

/--
**Theorem 1 (`add_sub_cancel`) — GVN additive cancellation (`gvn.zig`).**

Why: Eliminating `(x + y) - x` removes redundant arithmetic instructions across
all integer widths without requiring overflow assumptions.
How: Reduces to modular arithmetic via `BitVec.add_comm` and `BitVec.add_sub_cancel`.
-/
theorem add_sub_cancel {n : Nat} (x y : BitVec n) :
    (x + y) - x = y := by
  rw [BitVec.add_comm, BitVec.add_sub_cancel]

/--
**Theorem 2 (`and_xor_distrib`) — SHA-256 `maj` bitwise factoring (`gvn.zig`).**

Why: Factoring `(a &&& b) ^^^ (a &&& c)` into `a &&& (b ^^^ c)` saves an AND
instruction on the hot SHA-256 `maj` compression round for arbitrary bit widths.
How: Proved bit-by-bit via `BitVec.eq_of_getLsbD_eq` and boolean case analysis.
-/
theorem and_xor_distrib {n : Nat} (a b c : BitVec n) :
    (a &&& b) ^^^ (a &&& c) = a &&& (b ^^^ c) := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  simp only [BitVec.getLsbD_xor, BitVec.getLsbD_and]
  cases a.getLsbD i <;> cases b.getLsbD i <;> cases c.getLsbD i <;> rfl

/--
**Theorem 3 (`ascii_case_pair_fold`) — Wave P4 `br_table` ASCII letter fold (`simplify_cfg.zig`).**

Why: Folding `(0x41 <= c <= 0x5A) || (0x61 <= c <= 0x7A)` into a single
unsigned range check `((c ||| 0x20) - 0x61) <= 25` collapses two branch
intervals into one `or` + `sub` + `cmp` sequence on hot lexer/JSON/HTTP paths.
How: Exhaustively kernel-checked over all 256 values of `c : BitVec 8` via
`decide` (kernel reduction, zero external solver axioms).
-/
theorem ascii_case_pair_fold (c : BitVec 8) :
    (((c ||| 0x20#8) - 0x61#8) ≤ 25#8) =
    ((0x41#8 ≤ c && c ≤ 0x5A#8) || (0x61#8 ≤ c && c ≤ 0x7A#8)) := by
  revert c
  decide

/--
**Theorem 4 (`bitmask_membership_bt`) — Wave P2/P3 `br_if_bt` bitmask test (`emit_mir.zig`).**

Why: `simplify_cfg` lowers sparse small-span `br_table` switches into a 64-bit
bitmask membership test, which `src/zest_ssa/arch/x86_64/emit_mir.zig` lowers to
`sub` + `cmp` + `bt`. Because x86_64 `shr`/`bt` on a 64-bit register masks the
shift/bit-index operand modulo 64 (`&&& 63#64` / `% 64`), the guard `span ≤ 63`
is load-bearing: it guarantees `(x - lo).toNat < 64`, so `(x - lo) &&& 63#64 = x - lo`
and `bt` never aliases bit `d` with bit `d % 64`.
How: Uses `hspan : span ≤ 63#64` to prove `d.toNat < 64`, collapses
`(d &&& 63#64).toNat = d.toNat % 64 = d.toNat`, and proves bit 0 of
`(mask >>> (d &&& 63#64)) &&& 1#64` equals `mask.getLsbD d.toNat`.
-/
theorem bitmask_membership_bt (x lo span mask : BitVec 64) (hspan : span ≤ 63#64) :
    ((x - lo ≤ span) && (((mask >>> ((x - lo) &&& 63#64)) &&& 1#64) != 0#64)) =
    ((x - lo ≤ span) && mask.getLsbD (x - lo).toNat) := by
  generalize x - lo = d
  by_cases hle : d ≤ span
  · simp only [hle, decide_true, Bool.true_and]
    have hd_lt : d.toNat < 64 := by
      have h1 : d.toNat ≤ span.toNat := BitVec.le_def.mp hle
      have h2 : span.toNat ≤ 63 := BitVec.le_def.mp hspan
      omega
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
        | zero =>
          simp [hget]
        | succ k =>
          have h1 : (1#64).getLsbD (k + 1) = false := by
            simp only [BitVec.getLsbD, BitVec.toNat_ofNat, Nat.reducePow, Nat.reduceMod,
              Nat.testBit, Nat.shiftRight_eq_div_pow]
            have : 1 / 2 ^ (k + 1) = 0 := Nat.div_eq_of_lt (Nat.lt_of_lt_of_le (by decide : 1 < 2 ^ 1) (Nat.pow_le_pow_right (by decide) (Nat.succ_le_succ (Nat.zero_le k))))
            simp [this]
          simp [h1]
      simp [heq]
    · have hne : ((mask >>> d.toNat) &&& 1#64) ≠ 0#64 := by
        intro hzero
        have h0 := congrArg (fun v => v.getLsbD 0) hzero
        simp [hget] at h0
      simp [hne]
  · simp [hle]

/--
**Theorem 4b (`bitmask_membership_bt_mod64`) — x86_64 `bt r64, r64` Modulo-64 Exactness.**

Why: Directly models the x86_64 `bt` instruction's `bit_idx % 64` wraparound,
proving that under the `span ≤ 63` guard, `bt` never aliases out-of-range bits.
-/
theorem bitmask_membership_bt_mod64 (x lo span mask : BitVec 64) (hspan : span ≤ 63#64) :
    ((x - lo ≤ span) && mask.getLsbD ((x - lo).toNat % 64)) =
    ((x - lo ≤ span) && mask.getLsbD (x - lo).toNat) := by
  generalize x - lo = d
  by_cases hle : d ≤ span
  · have hd_lt : d.toNat < 64 := by
      have h1 : d.toNat ≤ span.toNat := BitVec.le_def.mp hle
      have h2 : span.toNat ≤ 63 := BitVec.le_def.mp hspan
      omega
    simp [hle, Nat.mod_eq_of_lt hd_lt]
  · simp [hle]

/--
**Theorem 5 (`bswap32_be_load`) — Wave P3 big-endian 32-bit load fold (`emit_mir.zig`).**

Why: `tryFoldBeLoad32` folds four consecutive byte loads shifted and ORed in
big-endian order into a single 32-bit little-endian load followed by `bswap32`.
How: Proved bit-by-bit (`i < 32`) by splitting `i` into its four byte lanes
(`0..7`, `8..15`, `16..23`, `24..31`), where each lane isolates exactly one byte.
-/
theorem bswap32_be_load (b0 b1 b2 b3 : BitVec 8) :
    ((BitVec.zeroExtend 32 b0 <<< 24) |||
     (BitVec.zeroExtend 32 b1 <<< 16) |||
     (BitVec.zeroExtend 32 b2 <<< 8)  |||
     (BitVec.zeroExtend 32 b3)) =
    bswap32 (packLe32 b0 b1 b2 b3) := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  unfold bswap32 packLe32
  have hcases : i < 8 ∨ (8 ≤ i ∧ i < 16) ∨ (16 ≤ i ∧ i < 24) ∨ (24 ≤ i ∧ i < 32) := by omega
  rcases hcases with h0 | ⟨h8, h16⟩ | ⟨h16, h24⟩ | ⟨h24, h32⟩
  · -- Lane 0: bits 0..7 => b3
    have hm2 : (0x00FF0000#32).getLsbD (8 + i) = false := by revert i h0; decide
    have hm3 : (0xFF000000#32).getLsbD (24 + i) = true := by revert i h0; decide
    have hb2 : b2.getLsbD (24 + i - 16) = false := BitVec.getLsbD_of_ge b2 _ (by omega)
    have hb1 : b1.getLsbD (24 + i - 8) = false := BitVec.getLsbD_of_ge b1 _ (by omega)
    have hb0 : b0.getLsbD (24 + i) = false := BitVec.getLsbD_of_ge b0 _ (by omega)
    simp only [BitVec.getLsbD_or, BitVec.getLsbD_and, BitVec.getLsbD_shiftLeft,
      BitVec.getLsbD_ushiftRight, BitVec.getLsbD_setWidth,
      decide_eq_true (by omega : i < 24), decide_eq_true (by omega : i < 16),
      decide_eq_true (by omega : i < 8), decide_eq_true (by omega : i < 32),
      decide_eq_true (by omega : 24 + i < 32), decide_eq_false (by omega : ¬(24 + i < 24)),
      (by omega : 24 + i - 24 = i), hm2, hm3, hb2, hb1, hb0,
      Bool.not_true, Bool.not_false, Bool.true_and, Bool.false_and, Bool.and_true, Bool.and_false,
      Bool.false_or, Bool.or_false]
  · -- Lane 1: bits 8..15 => b2
    have hm1 : (0x0000FF00#32).getLsbD (i - 8) = false := by revert i h8 h16; decide
    have hm2 : (0x00FF0000#32).getLsbD (8 + i) = true := by revert i h8 h16; decide
    have hm3 : (0xFF000000#32).getLsbD (24 + i) = false := BitVec.getLsbD_of_ge _ _ (by omega)
    have hb1 : b1.getLsbD (8 + i - 8) = false := BitVec.getLsbD_of_ge b1 _ (by omega)
    have hb0 : b0.getLsbD (8 + i) = false := BitVec.getLsbD_of_ge b0 _ (by omega)
    have hb3 : b3.getLsbD i = false := BitVec.getLsbD_of_ge b3 _ (by omega)
    simp only [BitVec.getLsbD_or, BitVec.getLsbD_and, BitVec.getLsbD_shiftLeft,
      BitVec.getLsbD_ushiftRight, BitVec.getLsbD_setWidth,
      decide_eq_true (by omega : i < 24), decide_eq_true (by omega : i < 16),
      decide_eq_false (by omega : ¬(i < 8)), decide_eq_true (by omega : i < 32),
      decide_eq_true (by omega : 8 + i < 32), decide_eq_true (by omega : 8 + i < 24),
      decide_eq_false (by omega : ¬(8 + i < 16)), (by omega : 8 + i - 16 = i - 8),
      hm1, hm2, hm3, hb1, hb0, hb3,
      Bool.not_true, Bool.not_false, Bool.true_and, Bool.false_and, Bool.and_true, Bool.and_false,
      Bool.false_or, Bool.or_false]
  · -- Lane 2: bits 16..23 => b1
    have hm1 : (0x0000FF00#32).getLsbD (i - 8) = true := by revert i h16 h24; decide
    have hm2 : (0x00FF0000#32).getLsbD (8 + i) = false := by revert i h16 h24; decide
    have hm3 : (0xFF000000#32).getLsbD (24 + i) = false := BitVec.getLsbD_of_ge _ _ (by omega)
    have hb0 : b0.getLsbD (i - 8) = false := BitVec.getLsbD_of_ge b0 _ (by omega)
    have hb2 : b2.getLsbD (i - 8) = false := BitVec.getLsbD_of_ge b2 _ (by omega)
    have hb3 : b3.getLsbD i = false := BitVec.getLsbD_of_ge b3 _ (by omega)
    simp only [BitVec.getLsbD_or, BitVec.getLsbD_and, BitVec.getLsbD_shiftLeft,
      BitVec.getLsbD_ushiftRight, BitVec.getLsbD_setWidth,
      decide_eq_true (by omega : i < 24), decide_eq_false (by omega : ¬(i < 16)),
      decide_eq_false (by omega : ¬(i < 8)), decide_eq_true (by omega : i < 32),
      decide_eq_true (by omega : i - 8 < 32), decide_eq_true (by omega : i - 8 < 24),
      decide_eq_true (by omega : i - 8 < 16), decide_eq_false (by omega : ¬(i - 8 < 8)),
      (by omega : i - 8 - 8 = i - 16), hm1, hm2, hm3, hb0, hb2, hb3,
      Bool.not_true, Bool.not_false, Bool.true_and, Bool.false_and, Bool.and_true, Bool.and_false,
      Bool.false_or, Bool.or_false]
  · -- Lane 3: bits 24..31 => b0
    have hm0 : (0x000000FF#32).getLsbD (i - 24) = true := by revert i h24 h32; decide
    have hm1 : (0x0000FF00#32).getLsbD (i - 8) = false := by revert i h24 h32; decide
    have hm2 : (0x00FF0000#32).getLsbD (8 + i) = false := BitVec.getLsbD_of_ge _ _ (by omega)
    have hm3 : (0xFF000000#32).getLsbD (24 + i) = false := BitVec.getLsbD_of_ge _ _ (by omega)
    have hb1 : b1.getLsbD (i - 16) = false := BitVec.getLsbD_of_ge b1 _ (by omega)
    have hb2 : b2.getLsbD (i - 8) = false := BitVec.getLsbD_of_ge b2 _ (by omega)
    have hb3 : b3.getLsbD i = false := BitVec.getLsbD_of_ge b3 _ (by omega)
    simp only [BitVec.getLsbD_or, BitVec.getLsbD_and, BitVec.getLsbD_shiftLeft,
      BitVec.getLsbD_ushiftRight, BitVec.getLsbD_setWidth,
      decide_eq_true (by omega : i < 32), decide_eq_true (by omega : i - 24 < 32),
      decide_eq_true (by omega : i - 24 < 24), decide_eq_true (by omega : i - 24 < 16),
      decide_eq_true (by omega : i - 24 < 8), hm0, hm1, hm2, hm3, hb1, hb2, hb3,
      Bool.not_true, Bool.true_and, Bool.false_and, Bool.and_true, Bool.and_false,
      Bool.false_or, Bool.or_false]

/--
**Theorem 6 (`range_check_fold`) — Wave P2 unsigned interval check fold (`simplify_cfg.zig`).**

Why: Lowering `(lo ≤ x) && (x ≤ hi)` into a single unsigned comparison
`(x - lo) ≤ (hi - lo)` (valid whenever `lo ≤ hi`) halves branch count for
range checks across all bit widths `n`.
How: Unfolds `BitVec.le_def` and `BitVec.toNat_sub` into natural-number
modular arithmetic and discharges both directions with `omega`.
-/
theorem range_check_fold {n : Nat} (x lo hi : BitVec n) (h : lo ≤ hi) :
    (lo ≤ x ∧ x ≤ hi) ↔ (x - lo ≤ hi - lo) := by
  rw [BitVec.le_def, BitVec.le_def, BitVec.le_def] at *
  rw [BitVec.toNat_sub, BitVec.toNat_sub]
  have hx := x.isLt
  have hlo := lo.isLt
  have hhi := hi.isLt
  have hsub_hi : (2 ^ n - lo.toNat + hi.toNat) % 2 ^ n = hi.toNat - lo.toNat := by
    have : 2 ^ n - lo.toNat + hi.toNat = 2 ^ n + (hi.toNat - lo.toNat) := by omega
    rw [this, Nat.add_mod_left]
    exact Nat.mod_eq_of_lt (by omega)
  rw [hsub_hi]
  constructor
  · intro ⟨h1, h2⟩
    have : 2 ^ n - lo.toNat + x.toNat = 2 ^ n + (x.toNat - lo.toNat) := by omega
    rw [this, Nat.add_mod_left, Nat.mod_eq_of_lt (by omega)]
    omega
  · intro hle
    by_cases hxlo : lo.toNat ≤ x.toNat
    · have : 2 ^ n - lo.toNat + x.toNat = 2 ^ n + (x.toNat - lo.toNat) := by omega
      rw [this, Nat.add_mod_left, Nat.mod_eq_of_lt (by omega)] at hle
      omega
    · have : (2 ^ n - lo.toNat + x.toNat) % 2 ^ n = 2 ^ n - lo.toNat + x.toNat :=
        Nat.mod_eq_of_lt (by omega)
      rw [this] at hle
      omega

end ZestProofs.ZestSSA
