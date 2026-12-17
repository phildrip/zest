import ZestProofs.Generated

/-!
# Machine-Checked Proofs Over Auto-Exported `lib/std/zest/arena_math.zest`

Why: Demonstrates the end-to-end Tier 2 Core `.zest` -> Lean 4 verification
pipeline: `tools/zest2lean.zig` automatically translates `lib/std/zest/arena_math.zest`
into `ZestProofs/Generated.lean`, and this module proves functional & memory-safety
properties directly against the generated Lean 4 definitions (zero `sorry`s).
-/

namespace ZestProofs.GeneratedProofs

open ZestProofs.Generated

/--
**Theorem 1 (`tryBump_in_bounds`) — Bump Allocation Never Overruns `chunk_len`.**

Why: Guarantees `arena_math.tryBump` NEVER hands out a slice extending past
`chunk_len` and NEVER wraps around `aligned_offset + size` in 64-bit arithmetic.
How: Unfolds the auto-exported `tryBump` definition and splits on each guard.
-/
theorem tryBump_in_bounds (offset chunk_len size alignment : UInt64) (res : BumpResult)
    (h : tryBump offset chunk_len size alignment = some res) :
    res.new_offset ≤ chunk_len ∧ res.aligned_offset ≤ res.new_offset := by
  unfold tryBump at h
  cases halign : alignForwardChecked offset alignment with
  | none => simp [halign] at h
  | some aligned =>
    simp only [halign] at h
    by_cases hovf : aligned + size < aligned
    · simp [hovf] at h
    · have hge : aligned ≤ aligned + size := UInt64.not_lt.mp hovf
      simp only [hovf, ↓reduceIte, bne_self_eq_false, Bool.false_eq_true] at h
      by_cases hgt : aligned + size > chunk_len
      · simp [hgt] at h
      · have hle : aligned + size ≤ chunk_len := UInt64.not_lt.mp hgt
        simp only [hgt, ↓reduceIte, Option.some.injEq] at h
        subst h
        exact ⟨hle, hge⟩

/--
**Theorem 2 (`nextChunkSize_satisfies_min_needed`) — Geometric Growth Floor & Coverage.**

Why: Guarantees `arena_math.nextChunkSize(current_cap, min_needed)` ALWAYS
succeeds and returns a chunk capacity that is at least BOTH `min_needed` AND
`default_chunk_size` (`4096`), preventing under-sized arena allocations.
How: Unfolds the auto-exported `nextChunkSize` and splits on the two `if` clamps.
-/
theorem nextChunkSize_satisfies_min_needed (current_cap min_needed : UInt64) :
    ∃ cap, nextChunkSize current_cap min_needed = some cap ∧
           min_needed ≤ cap ∧ default_chunk_size ≤ cap := by
  unfold nextChunkSize
  refine ⟨_, rfl, ?_, ?_⟩
  · generalize (if (if (current_cap == 0) = true then default_chunk_size else _) < default_chunk_size then default_chunk_size else _) = base
    by_cases hgt : min_needed > base
    · simp [hgt]
    · simp only [hgt, ↓reduceIte]
      exact UInt64.not_lt.mp hgt
  · generalize (if (current_cap == 0) = true then default_chunk_size else _) = grown
    have hbase : default_chunk_size ≤ (if grown < default_chunk_size then default_chunk_size else grown) := by
      by_cases hlt : grown < default_chunk_size
      · simp [hlt]
      · simp only [hlt, ↓reduceIte]
        exact UInt64.not_lt.mp hlt
    by_cases hgt : min_needed > (if grown < default_chunk_size then default_chunk_size else grown)
    · simp only [hgt, ↓reduceIte]
      exact UInt64.le_trans hbase (UInt64.le_of_lt hgt)
    · simp only [hgt, ↓reduceIte]
      exact hbase

/--
**Theorem 3 (`checkedTotalBytes_zero`) — Zero Count Never Overflows.**

Why: Ensures empty slice allocations (`count = 0`) always succeed with `some 0`
regardless of `elem_size`.
How: Direct reduction of the auto-exported `checkedTotalBytes`.
-/
theorem checkedTotalBytes_zero (elem_size : UInt64) :
    checkedTotalBytes 0 elem_size = some 0 := by
  simp [checkedTotalBytes]

end ZestProofs.GeneratedProofs
