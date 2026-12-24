import ZestProofs.Http1Generated

/-!
# Machine-Checked HTTP/1.1 Anti-Smuggling & Completeness Proofs

Why: Verifies RFC 9110 / RFC 9112 security invariants directly against the
auto-exported Core `.zest` definitions in `ZestProofs.Http1Generated` (generated
by `tools/zest2lean.zig` from `examples/verified_http1/http1_rules.zest`).
Zero `sorry`s, zero `native_decide`, zero custom axioms.

Contents:
1. Spec completeness, `103 Early Hints` ambiguity, HTTP/1.0 `Transfer-Encoding`
   rejection, strict `204`, and RFC 9110 §15.4.5 `304` handling.
2. Exhaustive all-256-byte anti-smuggling FSM proofs over `stepLineByte`,
   `stepHeaderNameByte`, `isTchar`, `isFieldValueByte`, `isRequestTargetByte`,
   and the RFC 9110 §7.2 `Host` FSM (`stepHostByte`, `finalizeHost`, `port ≤ 65535`).
3. Unbounded structural-induction proofs over arbitrary `List HeaderEvent`
   modeling multi-header `Content-Length` and `Transfer-Encoding` folding
   (including `te_headers_without_chunked_always_rejected` and constructive soundness).
4. Overflow-safety & exact-value proofs over `accumDecimalLen` and `accumChunkHex`.
-/

namespace ZestProofs.Http1Proofs

open ZestProofs.Http1Generated

-- ============================================================================
-- Section 1: Spec Completeness, 103 Early Hints, HTTP/1.0+TE & 304
-- ============================================================================

/-- An intentionally incomplete HTTP/1.1 response framing specification that
omits an explicit exclusion for `1xx` interim responses from the default
`eof_delimited` fallback, making `103 Early Hints` ambiguous. -/
inductive IncompleteResponseSpec : UInt16 → Bool → FramingState → ResponseFramingKind → Prop where
  | invalid_status {s h st} : s < 100 ∨ s > 599 → IncompleteResponseSpec s h st .reject
  | interim {s h st} : 100 ≤ s → s ≤ 199 →
      st.invalid = false → st.te_header_open = false →
      st.has_cl = false → st.has_te = false →
      IncompleteResponseSpec s h st .interim_no_body
  | fallthrough_eof {s h st} : 100 ≤ s → s ≤ 599 →
      st.invalid = false → st.te_header_open = false →
      s ≠ 204 → s ≠ 304 → h = false →
      st.has_cl = false → st.has_te = false →
      IncompleteResponseSpec s h st .eof_delimited

/-- **Theorem (`incomplete_spec_103_ambiguous`)**:
Without an explicit `1xx` exclusion on the fallback rule, `103 Early Hints`
permits two distinct, incompatible framing interpretations (`.interim_no_body`
and `.eof_delimited`) — a classic HTTP response desynchronization bug. -/
theorem incomplete_spec_103_ambiguous :
    ∃ k₁ k₂, k₁ ≠ k₂ ∧
      IncompleteResponseSpec 103 false initFraming k₁ ∧
      IncompleteResponseSpec 103 false initFraming k₂ := by
  refine ⟨.interim_no_body, .eof_delimited, by decide, ?_, ?_⟩
  · exact IncompleteResponseSpec.interim (by decide) (by decide) rfl rfl rfl rfl
  · exact IncompleteResponseSpec.fallthrough_eof (by decide) (by decide) rfl rfl
      (by decide) (by decide) rfl rfl rfl

/-- Complete, mutually-exclusive HTTP/1.x response framing specification
(RFC 9112 §6.3 + HTTP/1.0 TE rejection + strict `1xx`/`204` + RFC 9110 §15.4.5
`304` allowing a single valid `Content-Length`). -/
inductive CompleteResponseSpec : Bool → UInt16 → Bool → FramingState → ResponseFramingKind → Prop where
  | bad_status {v10 s h st} :
      (s < 100 ∨ s > 599) →
      CompleteResponseSpec v10 s h st .reject
  | invalid_state {v10 s h st} :
      100 ≤ s → s ≤ 599 →
      (st.invalid = true ∨ st.te_header_open = true ∨ (v10 = true ∧ st.has_te = true) ∨
       (st.has_te = true ∧ st.has_cl = true)) →
      CompleteResponseSpec v10 s h st .reject
  | interim_reject {v10 s h st} :
      100 ≤ s → s ≤ 199 →
      st.invalid = false → st.te_header_open = false →
      ¬(v10 = true ∧ st.has_te = true) → ¬(st.has_te = true ∧ st.has_cl = true) →
      (st.has_cl = true ∨ st.has_te = true) →
      CompleteResponseSpec v10 s h st .reject
  | interim_ok {v10 s h st} :
      100 ≤ s → s ≤ 199 →
      st.invalid = false → st.te_header_open = false →
      st.has_cl = false → st.has_te = false →
      CompleteResponseSpec v10 s h st .interim_no_body
  | s204_reject {v10 h st} :
      st.invalid = false → st.te_header_open = false →
      ¬(v10 = true ∧ st.has_te = true) → ¬(st.has_te = true ∧ st.has_cl = true) →
      (st.has_cl = true ∨ st.has_te = true) →
      CompleteResponseSpec v10 204 h st .reject
  | s204_ok {v10 h st} :
      st.invalid = false → st.te_header_open = false →
      st.has_cl = false → st.has_te = false →
      CompleteResponseSpec v10 204 h st .no_body
  | s304_reject_te {v10 h st} :
      st.invalid = false → st.te_header_open = false →
      v10 = false → st.has_te = true → st.has_cl = false →
      CompleteResponseSpec v10 304 h st .reject
  | s304_ok {v10 h st} :
      st.invalid = false → st.te_header_open = false →
      st.has_te = false →
      CompleteResponseSpec v10 304 h st .no_body
  | head_bad_te {s st} :
      200 ≤ s → s ≤ 599 → s ≠ 204 → s ≠ 304 →
      st.invalid = false → st.te_header_open = false →
      st.has_te = true → st.has_cl = false →
      (st.te_saw_chunked = false ∨ st.te_chunked_final = false) →
      CompleteResponseSpec false s true st .reject
  | head_ok {v10 s st} :
      200 ≤ s → s ≤ 599 → s ≠ 204 → s ≠ 304 →
      st.invalid = false → st.te_header_open = false →
      ¬(v10 = true ∧ st.has_te = true) → ¬(st.has_te = true ∧ st.has_cl = true) →
      (st.has_te = false ∨ (st.te_saw_chunked = true ∧ st.te_chunked_final = true)) →
      CompleteResponseSpec v10 s true st .no_body
  | body_bad_te {s st} :
      200 ≤ s → s ≤ 599 → s ≠ 204 → s ≠ 304 →
      st.invalid = false → st.te_header_open = false →
      st.has_te = true → st.has_cl = false →
      (st.te_saw_chunked = false ∨ st.te_chunked_final = false) →
      CompleteResponseSpec false s false st .reject
  | body_chunked {s st} :
      200 ≤ s → s ≤ 599 → s ≠ 204 → s ≠ 304 →
      st.invalid = false → st.te_header_open = false →
      st.has_te = true → st.has_cl = false →
      st.te_saw_chunked = true → st.te_chunked_final = true →
      CompleteResponseSpec false s false st .chunked
  | body_cl {v10 s st} :
      200 ≤ s → s ≤ 599 → s ≠ 204 → s ≠ 304 →
      st.invalid = false → st.te_header_open = false →
      st.has_te = false → st.has_cl = true →
      CompleteResponseSpec v10 s false st .content_length
  | body_eof {v10 s st} :
      200 ≤ s → s ≤ 599 → s ≠ 204 → s ≠ 304 →
      st.invalid = false → st.te_header_open = false →
      st.has_te = false → st.has_cl = false →
      CompleteResponseSpec v10 s false st .eof_delimited

/-- **Theorem (`complete_spec_deterministic`)**: Every `(is_http_1_0, status, is_head_req, st)`
has at most one valid `CompleteResponseSpec` outcome. -/
theorem complete_spec_deterministic (v10 : Bool) (s : UInt16) (h : Bool) (st : FramingState)
    (k₁ k₂ : ResponseFramingKind)
    (h₁ : CompleteResponseSpec v10 s h st k₁)
    (h₂ : CompleteResponseSpec v10 s h st k₂) :
    k₁ = k₂ := by
  have h100n : (100 : UInt16).toNat = 100 := rfl
  have h199n : (199 : UInt16).toNat = 199 := rfl
  have h200n : (200 : UInt16).toNat = 200 := rfl
  have h599n : (599 : UInt16).toNat = 599 := rfl
  cases h₁ <;> cases h₂ <;> first
    | rfl
    | (exfalso
       simp_all only [UInt16.lt_iff_toNat_lt, UInt16.le_iff_toNat_le,
         Bool.false_eq_true, Bool.true_eq_false, not_false_eq_true,
         and_true, and_false, or_true, true_or, or_false, false_or,
         and_self, or_self]
       all_goals (try contradiction)
       all_goals (try (simp_all only [h100n, h199n, h200n, h599n]; omega))
       all_goals omega)

/-- **Theorem (`zest_classifyResponseFraming_satisfies_complete_spec`)**:
The auto-exported `Http1Generated.classifyResponseFraming` satisfies
`CompleteResponseSpec` on every possible `(is_http_1_0, status, is_head_req, FramingState)`. -/
theorem zest_classifyResponseFraming_satisfies_complete_spec
    (v10 : Bool) (s : UInt16) (h : Bool) (st : FramingState) :
    CompleteResponseSpec v10 s h st (classifyResponseFraming v10 s h st) := by
  unfold classifyResponseFraming
  by_cases hbad : s < 100 ∨ s > 599
  · have : (decide (s < 100) || decide (s > 599)) = true := by
      cases hbad with
      | inl hl => simp [hl]
      | inr hr => simp [hr]
    simp only [this, ↓reduceIte]
    exact CompleteResponseSpec.bad_status hbad
  · have hge100 : 100 ≤ s := UInt16.not_lt.mp (fun hl => hbad (Or.inl hl))
    have hle599 : s ≤ 599 := UInt16.not_lt.mp (fun hr => hbad (Or.inr hr))
    have hnotbad : (decide (s < 100) || decide (s > 599)) = false := by
      simp [UInt16.not_lt.mpr hge100, UInt16.not_lt.mpr hle599]
    simp only [hnotbad, Bool.false_eq_true, ↓reduceIte]
    cases hinv : st.invalid <;> cases hopen : st.te_header_open
    · simp only [Bool.false_or, Bool.false_eq_true, ↓reduceIte]
      cases hte : st.has_te <;> cases hcl : st.has_cl
      · -- !has_te, !has_cl
        simp only [Bool.and_false, Bool.false_eq_true, ↓reduceIte]
        by_cases h1xx : 100 ≤ s ∧ s ≤ 199
        · have h1b : (decide (s >= 100) && decide (s <= 199)) = true := by simp [h1xx.1, h1xx.2]
          simp only [h1b, Bool.or_false, Bool.and_false, Bool.false_eq_true, ↓reduceIte]
          exact CompleteResponseSpec.interim_ok h1xx.1 h1xx.2 hinv hopen hcl hte
        · have h1b : (decide (s >= 100) && decide (s <= 199)) = false := by
            simp only [Bool.and_eq_false_iff, decide_eq_false_iff_not]
            by_cases h1 : s ≥ 100
            · right; intro h2; exact h1xx ⟨h1, h2⟩
            · left; exact h1
          have hge200 : 200 ≤ s := by
            have : 100 ≤ s.toNat := hge100
            have : ¬(100 ≤ s.toNat ∧ s.toNat ≤ 199) := fun hc => h1xx ⟨hc.1, hc.2⟩
            change 200 ≤ s.toNat; omega
          simp only [h1b, Bool.false_and, Bool.false_eq_true, ↓reduceIte]
          by_cases h204 : s = 204
          · subst h204; simp; exact CompleteResponseSpec.s204_ok hinv hopen hcl hte
          · simp only [beq_eq_false_iff_ne.mpr h204, Bool.false_and, Bool.false_eq_true, ↓reduceIte]
            by_cases h304 : s = 304
            · subst h304; simp; exact CompleteResponseSpec.s304_ok hinv hopen hte
            · simp only [beq_eq_false_iff_ne.mpr h304, Bool.false_eq_true, ↓reduceIte]
              cases h
              · simp; exact CompleteResponseSpec.body_eof hge200 hle599 h204 h304 hinv hopen hte hcl
              · simp; exact CompleteResponseSpec.head_ok hge200 hle599 h204 h304 hinv hopen
                  (by simp [hte]) (by simp [hte]) (Or.inl hte)
      · -- !has_te, has_cl
        simp only [Bool.and_false, Bool.false_and, Bool.false_eq_true, ↓reduceIte]
        by_cases h1xx : 100 ≤ s ∧ s ≤ 199
        · have h1b : (decide (s >= 100) && decide (s <= 199)) = true := by simp [h1xx.1, h1xx.2]
          simp only [h1b, Bool.true_or, Bool.and_true, ↓reduceIte]
          exact CompleteResponseSpec.interim_reject h1xx.1 h1xx.2 hinv hopen (by simp [hte]) (by simp [hte]) (Or.inl hcl)
        · have h1b : (decide (s >= 100) && decide (s <= 199)) = false := by
            simp only [Bool.and_eq_false_iff, decide_eq_false_iff_not]
            by_cases h1 : s ≥ 100
            · right; intro h2; exact h1xx ⟨h1, h2⟩
            · left; exact h1
          have hge200 : 200 ≤ s := by
            have : 100 ≤ s.toNat := hge100
            have : ¬(100 ≤ s.toNat ∧ s.toNat ≤ 199) := fun hc => h1xx ⟨hc.1, hc.2⟩
            change 200 ≤ s.toNat; omega
          simp only [h1b, Bool.false_and, Bool.false_eq_true, ↓reduceIte]
          by_cases h204 : s = 204
          · subst h204; simp
            exact CompleteResponseSpec.s204_reject hinv hopen (by simp [hte]) (by simp [hte]) (Or.inl hcl)
          · simp only [beq_eq_false_iff_ne.mpr h204, Bool.false_and, Bool.false_eq_true, ↓reduceIte]
            by_cases h304 : s = 304
            · subst h304; simp; exact CompleteResponseSpec.s304_ok hinv hopen hte
            · simp only [beq_eq_false_iff_ne.mpr h304, Bool.false_eq_true, ↓reduceIte]
              cases h
              · simp; exact CompleteResponseSpec.body_cl hge200 hle599 h204 h304 hinv hopen hte hcl
              · simp; exact CompleteResponseSpec.head_ok hge200 hle599 h204 h304 hinv hopen
                  (by simp [hte]) (by simp [hte]) (Or.inl hte)
      · -- has_te, !has_cl
        cases v10
        · simp only [Bool.false_and, Bool.and_false, Bool.false_eq_true, ↓reduceIte]
          by_cases h1xx : 100 ≤ s ∧ s ≤ 199
          · have h1b : (decide (s >= 100) && decide (s <= 199)) = true := by simp [h1xx.1, h1xx.2]
            simp only [h1b, Bool.or_true, Bool.and_true, ↓reduceIte]
            exact CompleteResponseSpec.interim_reject h1xx.1 h1xx.2 hinv hopen (by simp) (by simp [hcl]) (Or.inr hte)
          · have h1b : (decide (s >= 100) && decide (s <= 199)) = false := by
              simp only [Bool.and_eq_false_iff, decide_eq_false_iff_not]
              by_cases h1 : s ≥ 100
              · right; intro h2; exact h1xx ⟨h1, h2⟩
              · left; exact h1
            have hge200 : 200 ≤ s := by
              have : 100 ≤ s.toNat := hge100
              have : ¬(100 ≤ s.toNat ∧ s.toNat ≤ 199) := fun hc => h1xx ⟨hc.1, hc.2⟩
              change 200 ≤ s.toNat; omega
            simp only [h1b, Bool.false_and, Bool.false_eq_true, ↓reduceIte]
            by_cases h204 : s = 204
            · subst h204; simp
              exact CompleteResponseSpec.s204_reject hinv hopen (by simp) (by simp [hcl]) (Or.inr hte)
            · simp only [beq_eq_false_iff_ne.mpr h204, Bool.false_and, Bool.false_eq_true, ↓reduceIte]
              by_cases h304 : s = 304
              · subst h304; simp; exact CompleteResponseSpec.s304_reject_te hinv hopen rfl hte hcl
              · simp only [beq_eq_false_iff_ne.mpr h304, Bool.false_and, Bool.false_eq_true, ↓reduceIte]
                cases h <;> cases hs : st.te_saw_chunked <;> cases hf : st.te_chunked_final
                · simp; exact CompleteResponseSpec.body_bad_te hge200 hle599 h204 h304 hinv hopen hte hcl (Or.inl hs)
                · simp; exact CompleteResponseSpec.body_bad_te hge200 hle599 h204 h304 hinv hopen hte hcl (Or.inl hs)
                · simp; exact CompleteResponseSpec.body_bad_te hge200 hle599 h204 h304 hinv hopen hte hcl (Or.inr hf)
                · simp; exact CompleteResponseSpec.body_chunked hge200 hle599 h204 h304 hinv hopen hte hcl hs hf
                · simp; exact CompleteResponseSpec.head_bad_te hge200 hle599 h204 h304 hinv hopen hte hcl (Or.inl hs)
                · simp; exact CompleteResponseSpec.head_bad_te hge200 hle599 h204 h304 hinv hopen hte hcl (Or.inl hs)
                · simp; exact CompleteResponseSpec.head_bad_te hge200 hle599 h204 h304 hinv hopen hte hcl (Or.inr hf)
                · simp; exact CompleteResponseSpec.head_ok hge200 hle599 h204 h304 hinv hopen (by simp) (by simp [hcl]) (Or.inr ⟨hs, hf⟩)
        · simp only [Bool.true_and, ↓reduceIte]
          exact CompleteResponseSpec.invalid_state hge100 hle599 (Or.inr (Or.inr (Or.inl ⟨rfl, hte⟩)))
      · -- has_te, has_cl
        cases v10
        · simp only [Bool.and_true, Bool.false_eq_true, ↓reduceIte]
          exact CompleteResponseSpec.invalid_state hge100 hle599 (Or.inr (Or.inr (Or.inr ⟨hte, hcl⟩)))
        · simp only [Bool.true_and, ↓reduceIte]
          exact CompleteResponseSpec.invalid_state hge100 hle599 (Or.inr (Or.inr (Or.inl ⟨rfl, hte⟩)))
    · simp only [Bool.or_true, ↓reduceIte]
      exact CompleteResponseSpec.invalid_state hge100 hle599 (Or.inr (Or.inl hopen))
    · simp only [Bool.true_or, ↓reduceIte]
      exact CompleteResponseSpec.invalid_state hge100 hle599 (Or.inl hinv)
    · simp only [Bool.true_or, ↓reduceIte]
      exact CompleteResponseSpec.invalid_state hge100 hle599 (Or.inl hinv)

/-- **Theorem (`complete_spec_total`)**: Every `(is_http_1_0, status, is_head_req, st)` has a
valid `CompleteResponseSpec` outcome. -/
theorem complete_spec_total (v10 : Bool) (s : UInt16) (h : Bool) (st : FramingState) :
    ∃ k, CompleteResponseSpec v10 s h st k :=
  ⟨classifyResponseFraming v10 s h st, zest_classifyResponseFraming_satisfies_complete_spec v10 s h st⟩

/-- **Theorem (`early_hints_103_rejects_framing_headers`)**:
`103 Early Hints` carrying `Content-Length` or `Transfer-Encoding` is always rejected. -/
theorem early_hints_103_rejects_framing_headers (v10 : Bool) (h : Bool) (st : FramingState)
    (hf : st.has_cl = true ∨ st.has_te = true) :
    classifyResponseFraming v10 103 h st = .reject := by
  unfold classifyResponseFraming
  cases hcl : st.has_cl <;> cases hte : st.has_te <;> simp_all
  all_goals (cases v10 <;> cases st.invalid <;> cases st.te_header_open <;> simp)

/-- **Theorem (`http10_request_te_always_rejected`)**:
Any HTTP/1.0 request carrying `Transfer-Encoding` is always rejected. -/
theorem http10_request_te_always_rejected (st : FramingState) (hte : st.has_te = true) :
    finalizeRequestFraming true st = .reject := by
  unfold finalizeRequestFraming
  cases st.invalid <;> cases st.te_header_open <;> simp [hte]

/-- **Theorem (`http10_response_te_always_rejected`)**:
Any HTTP/1.0 response carrying `Transfer-Encoding` is always rejected. -/
theorem http10_response_te_always_rejected (s : UInt16) (h : Bool) (st : FramingState)
    (hte : st.has_te = true) :
    classifyResponseFraming true s h st = .reject := by
  unfold classifyResponseFraming
  by_cases hbad : s < 100 ∨ s > 599
  · have : (decide (s < 100) || decide (s > 599)) = true := by
      cases hbad with | inl hl => simp [hl] | inr hr => simp [hr]
    simp [this]
  · cases st.invalid <;> cases st.te_header_open <;> simp [hte]

/-- **Theorem (`status_304_with_valid_cl_no_body`)**:
RFC 9110 §15.4.5: `304 Not Modified` with valid state and no `Transfer-Encoding`
(including a single valid `Content-Length`) returns `.no_body`. -/
theorem status_304_with_valid_cl_no_body (v10 h : Bool) (st : FramingState)
    (hinv : st.invalid = false) (hopen : st.te_header_open = false) (hte : st.has_te = false) :
    classifyResponseFraming v10 304 h st = .no_body := by
  simp [classifyResponseFraming, hinv, hopen, hte]

/-- **Theorem (`status_304_with_te_rejected`)**:
`304 Not Modified` carrying `Transfer-Encoding` is always rejected. -/
theorem status_304_with_te_rejected (v10 h : Bool) (st : FramingState) (hte : st.has_te = true) :
    classifyResponseFraming v10 304 h st = .reject := by
  unfold classifyResponseFraming
  cases v10 <;> cases st.invalid <;> cases st.te_header_open <;> cases st.has_cl <;> simp [hte]

-- ============================================================================
-- Section 2: Exhaustive All-256-Byte Anti-Smuggling & Host FSM Proofs
-- ============================================================================

/-- Helper: `isFieldValueByte` rejects NUL, CR, LF, all CTLs, and DEL. -/
theorem field_value_rejects_nul_cr_lf_ctl_del (b : UInt8)
    (h : b.toNat ≤ 0x08 ∨ (0x0A ≤ b.toNat ∧ b.toNat ≤ 0x1F) ∨ b.toNat = 0x7F) :
    isFieldValueByte b = false := by
  unfold isFieldValueByte
  simp only [Bool.or_eq_false_iff, Bool.and_eq_false_iff, beq_eq_false_iff_ne,
    decide_eq_false_iff_not]
  have h1 : b ≠ 0x09 := by
    intro e
    have hn : b.toNat = 9 := by rw [e]; rfl
    omega
  have h2 : ¬(b ≥ 0x20) ∨ ¬(b ≤ 0x7E) := by
    by_cases hlt : b.toNat < 0x20
    · left; change ¬(0x20 ≤ b.toNat); omega
    · right; change ¬(b.toNat ≤ 0x7E); omega
  have h3 : ¬(b ≥ 0x80) := by change ¬(0x80 ≤ b.toNat); omega
  exact ⟨⟨h1, h2⟩, h3⟩

/-- **Theorem (`bare_lf_rejected_all_non_cr_states`)**:
Bare LF (`0x0A`) transitions strictly to `.err` from every state except `.saw_cr`. -/
theorem bare_lf_rejected_all_non_cr_states (s : LineState) (hs : s ≠ .saw_cr) :
    stepLineByte s 0x0A = .err := by
  cases s with
  | in_line =>
    have hf : isFieldValueByte 0x0A = false :=
      field_value_rejects_nul_cr_lf_ctl_del 0x0A (Or.inr (Or.inl ⟨by decide, by decide⟩))
    simp [stepLineByte, hf]
  | saw_cr => exact absurd rfl hs
  | done => rfl
  | err => rfl

/-- **Theorem (`bare_cr_non_lf_rejected`)**:
After seeing CR (`0x0D`), ALL 255 bytes other than LF (`0x0A`) transition to `.err`. -/
theorem bare_cr_non_lf_rejected (b : UInt8) (hb : b ≠ 0x0A) :
    stepLineByte .saw_cr b = .err := by
  simp [stepLineByte, hb]

/-- **Theorem (`line_done_iff_crlf`)**:
Across all states and all 256 byte values, `.done` is reached iff `s = .saw_cr ∧ b = 0x0A`. -/
theorem line_done_iff_crlf (s : LineState) (b : UInt8) :
    stepLineByte s b = .done ↔ s = .saw_cr ∧ b = 0x0A := by
  cases s with
  | in_line =>
    simp only [stepLineByte]
    split <;> (try simp)
    split <;> simp
  | saw_cr =>
    simp only [stepLineByte, true_and]
    constructor
    · intro h; split at h
      · rename_i heq; exact beq_iff_eq.mp heq
      · cases h
    · intro hb; subst hb; simp
  | done => simp [stepLineByte]
  | err => simp [stepLineByte]

/-- **Theorem (`line_done_and_err_absorbing`)**: `.done` and `.err` always transition to `.err`. -/
theorem line_done_and_err_absorbing (b : UInt8) :
    stepLineByte .done b = .err ∧ stepLineByte .err b = .err := ⟨rfl, rfl⟩

/-- **Theorem (`line_rejects_nul_and_ctls`)**:
NUL, all CTLs (except `0x09` HTAB and `0x0D` transitioning to `.saw_cr`), and DEL
always transition to `.err`. -/
theorem line_rejects_nul_and_ctls (s : LineState) (b : UInt8)
    (hctl : b.toNat ≤ 0x08 ∨ (0x0A ≤ b.toNat ∧ b.toNat ≤ 0x1F ∧ b.toNat ≠ 0x0D) ∨ b.toNat = 0x7F) :
    s ≠ .saw_cr → stepLineByte s b = .err := by
  intro hs
  cases s with
  | in_line =>
    have hnotcr : b ≠ 0x0D := by
      intro e; have hn : b.toNat = 0x0D := by rw [e]; rfl
      rcases hctl with h1 | ⟨_, _, h3⟩ | h4 <;> omega
    have hfv : isFieldValueByte b = false := by
      apply field_value_rejects_nul_cr_lf_ctl_del
      rcases hctl with h1 | ⟨h2a, h2b, _⟩ | h4
      · exact Or.inl h1
      · exact Or.inr (Or.inl ⟨h2a, h2b⟩)
      · exact Or.inr (Or.inr h4)
    simp [stepLineByte, hnotcr, hfv]
  | saw_cr => exact absurd rfl hs
  | done => rfl
  | err => rfl

/-- **Theorem (`tchar_excludes_ctl_space_colon_high`)**:
All CTLs, SP, `:`, DEL, and non-ASCII bytes (`>= 0x7F`) are rejected by `isTchar`. -/
theorem tchar_excludes_ctl_space_colon_high (b : UInt8)
    (h : b.toNat ≤ 0x20 ∨ b = 0x3A ∨ b.toNat ≥ 0x7F) :
    isTchar b = false := by
  unfold isTchar
  have hndig : (decide (b ≥ 0x30) && decide (b ≤ 0x39)) = false := by
    simp only [Bool.and_eq_false_iff, decide_eq_false_iff_not]
    rcases h with h1 | h2 | h3
    · left; change ¬(0x30 ≤ b.toNat); omega
    · subst h2; right; decide
    · right; change ¬(b.toNat ≤ 0x39); omega
  have hnup : (decide (b ≥ 0x41) && decide (b ≤ 0x5A)) = false := by
    simp only [Bool.and_eq_false_iff, decide_eq_false_iff_not]
    rcases h with h1 | h2 | h3
    · left; change ¬(0x41 ≤ b.toNat); omega
    · subst h2; left; decide
    · right; change ¬(b.toNat ≤ 0x5A); omega
  have hnlo : (decide (b ≥ 0x61) && decide (b ≤ 0x7A)) = false := by
    simp only [Bool.and_eq_false_iff, decide_eq_false_iff_not]
    rcases h with h1 | h2 | h3
    · left; change ¬(0x61 ≤ b.toNat); omega
    · subst h2; left; decide
    · right; change ¬(b.toNat ≤ 0x7A); omega
  simp only [hndig, hnup, hnlo, Bool.false_eq_true, ↓reduceIte]
  split <;> try rfl
  all_goals
    have hne : False := by rcases h with h1 | h2 | h3 <;> simp_all <;> (first | omega | decide)
    exact hne.elim

/-- **Theorem (`header_name_rejects_obs_fold`)**:
Leading SP (`0x20`) or HTAB (`0x09`) at `.start` always transitions to `.err`. -/
theorem header_name_rejects_obs_fold (b : UInt8) (h : b = 0x20 ∨ b = 0x09) :
    stepHeaderNameByte .start b = .err := by
  have ht : isTchar b = false := by
    apply tchar_excludes_ctl_space_colon_high; left; rcases h with rfl | rfl <;> decide
  simp [stepHeaderNameByte, ht]

/-- **Theorem (`header_name_rejects_space_before_colon`)**:
SP (`0x20`) or HTAB (`0x09`) during header name scanning transitions to `.err`. -/
theorem header_name_rejects_space_before_colon (b : UInt8) (h : b = 0x20 ∨ b = 0x09) :
    stepHeaderNameByte .in_name b = .err := by
  have ht : isTchar b = false := by
    apply tchar_excludes_ctl_space_colon_high; left; rcases h with rfl | rfl <;> decide
  have hnc : b ≠ 0x3A := by rcases h with rfl | rfl <;> decide
  simp [stepHeaderNameByte, ht, hnc]

/-- **Theorem (`header_name_err_absorbing`)**: `.err` is absorbing in `stepHeaderNameByte`. -/
theorem header_name_err_absorbing (b : UInt8) :
    stepHeaderNameByte .err b = .err := rfl

/-- **Theorem (`request_target_excludes_ctl_space_hash_high`)**:
All CTLs, SP, fragment `#` (`0x23`), DEL, and non-ASCII bytes (`>= 0x7F`) are
rejected by `isRequestTargetByte`. -/
theorem request_target_excludes_ctl_space_hash_high (b : UInt8)
    (h : b.toNat ≤ 0x20 ∨ b = 0x23 ∨ b.toNat ≥ 0x7F) :
    isRequestTargetByte b = false := by
  unfold isRequestTargetByte
  simp only [Bool.and_eq_false_iff, decide_eq_false_iff_not, bne_eq_false_iff_eq]
  rcases h with h1 | h2 | h3
  · left; left; change ¬(0x21 ≤ b.toNat); omega
  · right; exact h2
  · left; right; change ¬(b.toNat ≤ 0x7E); omega

/-- **Theorem (`reg_name_rejects_smuggling_bytes`)**:
RFC 9110 §7.2 `isRegNameByte` rejects CTLs, SP, `@`, `/`, `?`, `#`, `\`,
`[`, `]`, `:`, DEL, and non-ASCII bytes across all 256 byte values. -/
theorem reg_name_rejects_smuggling_bytes (b : UInt8)
    (h : b.toNat ≤ 0x20 ∨ b = 0x40 ∨ b = 0x2F ∨ b = 0x3F ∨ b = 0x23 ∨
         b = 0x5C ∨ b = 0x5B ∨ b = 0x5D ∨ b = 0x3A ∨ b.toNat ≥ 0x7F) :
    isRegNameByte b = false := by
  unfold isRegNameByte
  have hndig : (decide (b ≥ 0x30) && decide (b ≤ 0x39)) = false := by
    simp only [Bool.and_eq_false_iff, decide_eq_false_iff_not]
    rcases h with h1 | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | h10
    · left; change ¬(0x30 ≤ b.toNat); omega
    all_goals (first | (right; decide) | (left; decide) | (right; change ¬(b.toNat ≤ 0x39); omega))
  have hnup : (decide (b ≥ 0x41) && decide (b ≤ 0x5A)) = false := by
    simp only [Bool.and_eq_false_iff, decide_eq_false_iff_not]
    rcases h with h1 | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | h10
    · left; change ¬(0x41 ≤ b.toNat); omega
    all_goals (first | (right; decide) | (left; decide) | (right; change ¬(b.toNat ≤ 0x5A); omega))
  have hnlo : (decide (b ≥ 0x61) && decide (b ≤ 0x7A)) = false := by
    simp only [Bool.and_eq_false_iff, decide_eq_false_iff_not]
    rcases h with h1 | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | h10
    · left; change ¬(0x61 ≤ b.toNat); omega
    all_goals (first | (right; decide) | (left; decide) | (right; change ¬(b.toNat ≤ 0x7A); omega))
  simp only [hndig, hnup, hnlo, Bool.false_eq_true, ↓reduceIte]
  split <;> try rfl
  all_goals
    rcases h with h1 | h2 | h3 | h4 | h5 | h6 | h7 | h8 | h9 | h10 <;>
      first | (exfalso; simp_all; omega) | (exfalso; decide) | (exfalso; simp_all)

/-- **Theorem (`ipv6_rejects_smuggling_bytes`)**:
`isIpv6Byte` rejects CTLs, SP, `@`, `/`, `?`, `#`, `\`, `[`, `]`, DEL, and non-ASCII bytes. -/
theorem ipv6_rejects_smuggling_bytes (b : UInt8)
    (h : b.toNat ≤ 0x20 ∨ b = 0x40 ∨ b = 0x2F ∨ b = 0x3F ∨ b = 0x23 ∨
         b = 0x5C ∨ b = 0x5B ∨ b = 0x5D ∨ b.toNat ≥ 0x7F) :
    isIpv6Byte b = false := by
  unfold isIpv6Byte
  have hndig : (decide (b ≥ 0x30) && decide (b ≤ 0x39)) = false := by
    simp only [Bool.and_eq_false_iff, decide_eq_false_iff_not]
    rcases h with h1 | rfl | rfl | rfl | rfl | rfl | rfl | rfl | h9
    · left; change ¬(0x30 ≤ b.toNat); omega
    all_goals (first | (right; decide) | (left; decide) | (right; change ¬(b.toNat ≤ 0x39); omega))
  have hnup : (decide (b ≥ 0x41) && decide (b ≤ 0x46)) = false := by
    simp only [Bool.and_eq_false_iff, decide_eq_false_iff_not]
    rcases h with h1 | rfl | rfl | rfl | rfl | rfl | rfl | rfl | h9
    · left; change ¬(0x41 ≤ b.toNat); omega
    all_goals (first | (right; decide) | (left; decide) | (right; change ¬(b.toNat ≤ 0x46); omega))
  have hnlo : (decide (b ≥ 0x61) && decide (b ≤ 0x66)) = false := by
    simp only [Bool.and_eq_false_iff, decide_eq_false_iff_not]
    rcases h with h1 | rfl | rfl | rfl | rfl | rfl | rfl | rfl | h9
    · left; change ¬(0x61 ≤ b.toNat); omega
    all_goals (first | (right; decide) | (left; decide) | (right; change ¬(b.toNat ≤ 0x66); omega))
  have hncol : (b == 0x3A || b == 0x2E) = false := by
    rcases h with h1 | rfl | rfl | rfl | rfl | rfl | rfl | rfl | h9
    · simp only [Bool.or_eq_false_iff, beq_eq_false_iff_ne]
      constructor
      · intro e; have hn : b.toNat = 0x3A := by rw [e]; rfl
        omega
      · intro e; have hn : b.toNat = 0x2E := by rw [e]; rfl
        omega
    · decide
    · decide
    · decide
    · decide
    · decide
    · decide
    · decide
    · simp only [Bool.or_eq_false_iff, beq_eq_false_iff_ne]
      constructor
      · intro e; have hn : b.toNat = 0x3A := by rw [e]; rfl
        omega
      · intro e; have hn : b.toNat = 0x2E := by rw [e]; rfl
        omega
  simp [hndig, hnup, hnlo, hncol]

/-- **Theorem (`host_err_absorbing`)**: `.err` is absorbing in `stepHostByte`. -/
theorem host_err_absorbing (st : HostState) (b : UInt8) (h : st.phase = .err) :
    (stepHostByte st b).phase = .err := by
  simp [stepHostByte, h, invalidHost]

/-- **Theorem (`host_in_host_rejects_smuggling_bytes`)**:
In `.in_host`, `@`, `/`, `?`, `#`, `\`, `[`, `]`, whitespace, CTLs, and non-ASCII
bytes all transition strictly to `.err`. -/
theorem host_in_host_rejects_smuggling_bytes (st : HostState) (b : UInt8)
    (hp : st.phase = .in_host)
    (h : b.toNat ≤ 0x20 ∨ b = 0x40 ∨ b = 0x2F ∨ b = 0x3F ∨ b = 0x23 ∨
         b = 0x5C ∨ b = 0x5B ∨ b = 0x5D ∨ b.toNat ≥ 0x7F) :
    (stepHostByte st b).phase = .err := by
  have hr : isRegNameByte b = false := by
    apply reg_name_rejects_smuggling_bytes
    rcases h with h1 | h2 | h3 | h4 | h5 | h6 | h7 | h8 | h9
    · exact Or.inl h1
    · exact Or.inr (Or.inl h2)
    · exact Or.inr (Or.inr (Or.inl h3))
    · exact Or.inr (Or.inr (Or.inr (Or.inl h4)))
    · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inl h5))))
    · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl h6)))))
    · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl h7))))))
    · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl h8)))))))
    · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr h9))))))))
  have hnc : b ≠ 0x3A := by
    intro e
    have hn : b.toNat = 0x3A := by rw [e]; rfl
    rcases h with h1 | rfl | rfl | rfl | rfl | rfl | rfl | rfl | h9 <;>
      first | omega | (simp at e)
  simp [stepHostByte, hp, hr, hnc, invalidHost]

/-- **Theorem (`host_in_ipv6_rejects_smuggling_bytes`)**:
In `.in_ipv6`, `@`, `/`, `?`, `#`, `\`, nested `[`, whitespace, CTLs, and non-ASCII
bytes all transition strictly to `.err`. -/
theorem host_in_ipv6_rejects_smuggling_bytes (st : HostState) (b : UInt8)
    (hp : st.phase = .in_ipv6)
    (h : b.toNat ≤ 0x20 ∨ b = 0x40 ∨ b = 0x2F ∨ b = 0x3F ∨ b = 0x23 ∨
         b = 0x5C ∨ b = 0x5B ∨ b.toNat ≥ 0x7F) :
    (stepHostByte st b).phase = .err := by
  have hi : isIpv6Byte b = false := by
    apply ipv6_rejects_smuggling_bytes
    rcases h with h1 | h2 | h3 | h4 | h5 | h6 | h7 | h8
    · exact Or.inl h1
    · exact Or.inr (Or.inl h2)
    · exact Or.inr (Or.inr (Or.inl h3))
    · exact Or.inr (Or.inr (Or.inr (Or.inl h4)))
    · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inl h5))))
    · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl h6)))))
    · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl h7))))))
    · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr h8)))))))
  have hnb : b ≠ 0x5D := by
    intro e
    have hn : b.toNat = 0x5D := by rw [e]; rfl
    rcases h with h1 | rfl | rfl | rfl | rfl | rfl | rfl | h8 <;>
      first | omega | (simp at e)
  simp [stepHostByte, hp, hi, hnb, invalidHost]

/-- **Theorem (`host_port_rejects_non_digit`)**:
In `.port_start` or `.in_port`, every non-digit byte transitions strictly to `.err`. -/
theorem host_port_rejects_non_digit (st : HostState) (b : UInt8)
    (hp : st.phase = .port_start ∨ st.phase = .in_port)
    (hd : isDigit b = false) :
    (stepHostByte st b).phase = .err := by
  rcases hp with hp | hp <;> simp [stepHostByte, hp, hd, invalidHost]

/-- **Theorem (`host_port_bounded`)**:
Every accepted port transition keeps `port ≤ 65535` with zero 32-bit wraparound. -/
theorem host_port_bounded (st : HostState) (b : UInt8)
    (hp : st.phase = .port_start ∨ st.phase = .in_port)
    (hres : (stepHostByte st b).phase = .in_port) :
    (stepHostByte st b).port.toNat ≤ 65535 := by
  have hstep : (isDigit b && (st.port <= (max_port - (b - 0x30).toUInt32) / 10)) = true ∧
               (stepHostByte st b).port = st.port * 10 + (b - 0x30).toUInt32 := by
    rcases hp with hp | hp <;>
    · simp only [stepHostByte, hp] at hres ⊢
      by_cases hc : (isDigit b && (st.port <= (max_port - (b - 0x30).toUInt32) / 10)) = true
      · exact ⟨hc, by simp only [hc, ↓reduceIte]⟩
      · simp only [hc, Bool.false_eq_true, ↓reduceIte, invalidHost] at hres; cases hres
  have hd : isDigit b = true := (Bool.and_eq_true _ _ |>.mp hstep.1).1
  have hle : st.port ≤ (max_port - (b - 0x30).toUInt32) / 10 :=
    decide_eq_true_eq.mp (Bool.and_eq_true _ _ |>.mp hstep.1).2
  unfold isDigit at hd
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hd
  have hge : 0x30 ≤ b.toNat := hd.1
  have hble : b.toNat ≤ 0x39 := hd.2
  have hsub_nat : (b - 0x30).toNat = b.toNat - 48 := by
    rw [UInt8.toNat_sub_of_le _ _ hd.1]; rfl
  have hdig_nat : (b - 0x30).toUInt32.toNat = b.toNat - 48 := by
    change (b - 0x30).toNat = b.toNat - 48; exact hsub_nat
  have hmax : max_port.toNat = 65535 := rfl
  have h10 : (10 : UInt32).toNat = 10 := rfl
  have hbound : st.port.toNat ≤ (65535 - (b.toNat - 48)) / 10 := by
    change st.port.toNat ≤ ((max_port - (b - 0x30).toUInt32) / 10).toNat at hle
    rw [UInt32.toNat_div, UInt32.toNat_sub_of_le] at hle
    · simpa only [hdig_nat, hmax, h10] using hle
    · change (b - 0x30).toUInt32.toNat ≤ max_port.toNat; omega
  rw [hstep.2, UInt32.toNat_add, UInt32.toNat_mul, h10, hdig_nat]
  have hmul : (st.port.toNat * 10) % 2^32 = st.port.toNat * 10 := Nat.mod_eq_of_lt (by omega)
  rw [hmul, Nat.mod_eq_of_lt (by omega)]
  omega

/-- **Theorem (`host_finalize_rejects_incomplete`)**:
`finalizeHost` rejects empty host, unclosed IPv6, empty trailing port, and `.err`. -/
theorem host_finalize_rejects_incomplete (st : HostState)
    (hp : st.phase = .start ∨ st.phase = .in_ipv6 ∨ st.phase = .port_start ∨ st.phase = .err) :
    finalizeHost st = false := by
  rcases hp with h | h | h | h <;> simp [finalizeHost, h]

-- ============================================================================
-- Section 3: Inductive Multi-Header Transfer-Encoding & Content-Length Proofs
-- ============================================================================

/-- Abstract stream of HTTP/1.x header events for unbounded inductive proofs. -/
inductive HeaderEvent where
  | cl (val : UInt64)
  | te (codings : List TeCoding)
  | other
  deriving DecidableEq, Repr

/-- Folds transfer codings inside one open `Transfer-Encoding` header. -/
def foldTeCodings (st : FramingState) : List TeCoding → FramingState
  | [] => st
  | c :: cs => foldTeCodings (stepTeCoding st c) cs

/-- Applies one header event using the auto-exported `Http1Generated` FSM functions. -/
def applyHeaderEvent (st : FramingState) : HeaderEvent → FramingState
  | .cl val => stepContentLength st val
  | .te codings => stepTeHeaderEnd (foldTeCodings (stepTeHeaderStart st) codings)
  | .other => st

/-- Folds an arbitrarily long sequence of header events over `FramingState`. -/
def foldHeaders (st : FramingState) : List HeaderEvent → FramingState
  | [] => st
  | e :: es => foldHeaders (applyHeaderEvent st e) es

theorem stepContentLength_invalid (st : FramingState) (v : UInt64) (h : st.invalid = true) :
    (stepContentLength st v).invalid = true := by
  simp [stepContentLength, h, invalidFraming]

theorem stepTeHeaderStart_invalid (st : FramingState) (h : st.invalid = true) :
    (stepTeHeaderStart st).invalid = true := by
  simp [stepTeHeaderStart, h, invalidFraming]

theorem stepTeCoding_invalid (st : FramingState) (c : TeCoding) (h : st.invalid = true) :
    (stepTeCoding st c).invalid = true := by
  simp [stepTeCoding, h, invalidFraming]

theorem stepTeHeaderEnd_invalid (st : FramingState) (h : st.invalid = true) :
    (stepTeHeaderEnd st).invalid = true := by
  simp [stepTeHeaderEnd, h, invalidFraming]

theorem foldTeCodings_invalid (cs : List TeCoding) (st : FramingState) (h : st.invalid = true) :
    (foldTeCodings st cs).invalid = true := by
  induction cs generalizing st with
  | nil => exact h
  | cons c cs ih => exact ih _ (stepTeCoding_invalid st c h)

theorem applyHeaderEvent_invalid (st : FramingState) (e : HeaderEvent) (h : st.invalid = true) :
    (applyHeaderEvent st e).invalid = true := by
  cases e with
  | cl v => exact stepContentLength_invalid st v h
  | te cs => exact stepTeHeaderEnd_invalid _ (foldTeCodings_invalid cs _ (stepTeHeaderStart_invalid st h))
  | other => exact h

/-- **Theorem (`framing_err_absorbing`)**:
Once `FramingState.invalid = true`, NO sequence of subsequent headers can ever recover. -/
theorem framing_err_absorbing (events : List HeaderEvent) (st : FramingState)
    (h : st.invalid = true) :
    (foldHeaders st events).invalid = true := by
  induction events generalizing st with
  | nil => exact h
  | cons e es ih => exact ih _ (applyHeaderEvent_invalid st e h)

theorem foldHeaders_append (st : FramingState) (xs ys : List HeaderEvent) :
    foldHeaders st (xs ++ ys) = foldHeaders (foldHeaders st xs) ys := by
  induction xs generalizing st with
  | nil => rfl
  | cons x xs ih => exact ih (applyHeaderEvent st x)

theorem foldTeCodings_append (st : FramingState) (xs ys : List TeCoding) :
    foldTeCodings st (xs ++ ys) = foldTeCodings (foldTeCodings st xs) ys := by
  induction xs generalizing st with
  | nil => rfl
  | cons x xs ih => exact ih (stepTeCoding st x)

theorem finalize_invalid (v10 : Bool) (st : FramingState) (h : st.invalid = true) :
    finalizeRequestFraming v10 st = .reject := by
  simp [finalizeRequestFraming, h]

theorem has_cl_mono_step (st : FramingState) (e : HeaderEvent)
    (h : st.invalid = true ∨ st.has_cl = true) :
    (applyHeaderEvent st e).invalid = true ∨ (applyHeaderEvent st e).has_cl = true := by
  rcases h with hinv | hcl
  · exact Or.inl (applyHeaderEvent_invalid st e hinv)
  · cases e with
    | cl v => exact Or.inl (by simp [applyHeaderEvent, stepContentLength, hcl, invalidFraming])
    | te cs =>
      exact Or.inl (stepTeHeaderEnd_invalid _ (foldTeCodings_invalid cs _
        (by simp [stepTeHeaderStart, hcl, invalidFraming])))
    | other => exact Or.inr hcl

theorem has_cl_mono (events : List HeaderEvent) (st : FramingState)
    (h : st.invalid = true ∨ st.has_cl = true) :
    (foldHeaders st events).invalid = true ∨ (foldHeaders st events).has_cl = true := by
  induction events generalizing st with
  | nil => exact h
  | cons e es ih => exact ih _ (has_cl_mono_step st e h)

theorem has_te_mono_coding (cs : List TeCoding) (st : FramingState)
    (h : st.invalid = true ∨ st.has_te = true) :
    (foldTeCodings st cs).invalid = true ∨ (foldTeCodings st cs).has_te = true := by
  induction cs generalizing st with
  | nil => exact h
  | cons c cs ih =>
    apply ih
    rcases h with hinv | hte
    · exact Or.inl (stepTeCoding_invalid st c hinv)
    · unfold stepTeCoding
      split
      · exact Or.inl rfl
      · cases c <;> simp [invalidFraming]

theorem has_te_mono_step (st : FramingState) (e : HeaderEvent)
    (h : st.invalid = true ∨ st.has_te = true) :
    (applyHeaderEvent st e).invalid = true ∨ (applyHeaderEvent st e).has_te = true := by
  rcases h with hinv | hte
  · exact Or.inl (applyHeaderEvent_invalid st e hinv)
  · cases e with
    | cl v => exact Or.inl (by simp [applyHeaderEvent, stepContentLength, hte, invalidFraming])
    | te cs =>
      have hstart : (stepTeHeaderStart st).invalid = true ∨ (stepTeHeaderStart st).has_te = true := by
        unfold stepTeHeaderStart
        split
        · exact Or.inl rfl
        · exact Or.inr rfl
      rcases has_te_mono_coding cs (stepTeHeaderStart st) hstart with hi | ht
      · exact Or.inl (stepTeHeaderEnd_invalid _ hi)
      · dsimp only [applyHeaderEvent]; unfold stepTeHeaderEnd
        split
        · exact Or.inl rfl
        · exact Or.inr ht
    | other => exact Or.inr hte

theorem has_te_mono (events : List HeaderEvent) (st : FramingState)
    (h : st.invalid = true ∨ st.has_te = true) :
    (foldHeaders st events).invalid = true ∨ (foldHeaders st events).has_te = true := by
  induction events generalizing st with
  | nil => exact h
  | cons e es ih => exact ih _ (has_te_mono_step st e h)

theorem stepTeHeaderStart_sets_te (st : FramingState) :
    (stepTeHeaderStart st).invalid = true ∨ (stepTeHeaderStart st).has_te = true := by
  unfold stepTeHeaderStart
  split
  · exact Or.inl rfl
  · exact Or.inr rfl

theorem applyTe_sets_te_or_invalid (st : FramingState) (cs : List TeCoding) :
    (applyHeaderEvent st (.te cs)).invalid = true ∨ (applyHeaderEvent st (.te cs)).has_te = true := by
  rcases has_te_mono_coding cs (stepTeHeaderStart st) (stepTeHeaderStart_sets_te st) with hi | ht
  · exact Or.inl (stepTeHeaderEnd_invalid _ hi)
  · dsimp only [applyHeaderEvent]; unfold stepTeHeaderEnd
    split
    · exact Or.inl rfl
    · exact Or.inr ht

theorem applyCl_sets_cl_or_invalid (st : FramingState) (v : UInt64) :
    (applyHeaderEvent st (.cl v)).invalid = true ∨ (applyHeaderEvent st (.cl v)).has_cl = true := by
  dsimp only [applyHeaderEvent]; unfold stepContentLength
  split
  · exact Or.inl rfl
  · exact Or.inr rfl

theorem saw_chunked_mono_coding (cs : List TeCoding) (st : FramingState)
    (h : st.invalid = true ∨ st.te_saw_chunked = true) :
    (foldTeCodings st cs).invalid = true ∨ (foldTeCodings st cs).te_saw_chunked = true := by
  induction cs generalizing st with
  | nil => exact h
  | cons c cs ih =>
    apply ih
    rcases h with hinv | hsc
    · exact Or.inl (stepTeCoding_invalid st c hinv)
    · exact Or.inl (by simp [stepTeCoding, hsc, invalidFraming])

theorem saw_chunked_mono_step (st : FramingState) (e : HeaderEvent)
    (h : st.invalid = true ∨ st.te_saw_chunked = true) :
    (applyHeaderEvent st e).invalid = true ∨ (applyHeaderEvent st e).te_saw_chunked = true := by
  rcases h with hinv | hsc
  · exact Or.inl (applyHeaderEvent_invalid st e hinv)
  · cases e with
    | cl v =>
      dsimp only [applyHeaderEvent]; unfold stepContentLength
      split
      · exact Or.inl rfl
      · exact Or.inr hsc
    | te cs =>
      have hs : (stepTeHeaderStart st).invalid = true ∨ (stepTeHeaderStart st).te_saw_chunked = true := by
        unfold stepTeHeaderStart
        split
        · exact Or.inl rfl
        · exact Or.inr hsc
      rcases saw_chunked_mono_coding cs (stepTeHeaderStart st) hs with hi | hsc'
      · exact Or.inl (stepTeHeaderEnd_invalid _ hi)
      · dsimp only [applyHeaderEvent]; unfold stepTeHeaderEnd
        split
        · exact Or.inl rfl
        · exact Or.inr hsc'
    | other => exact Or.inr hsc

theorem saw_chunked_mono (events : List HeaderEvent) (st : FramingState)
    (h : st.invalid = true ∨ st.te_saw_chunked = true) :
    (foldHeaders st events).invalid = true ∨ (foldHeaders st events).te_saw_chunked = true := by
  induction events generalizing st with
  | nil => exact h
  | cons e es ih => exact ih _ (saw_chunked_mono_step st e h)

/-- **Theorem (`cl_and_te_always_rejected`)**:
Any header list containing both a `Content-Length` header and a `Transfer-Encoding`
header — in ANY order, with arbitrarily many surrounding headers — is rejected. -/
theorem cl_and_te_always_rejected (v10 : Bool) (events : List HeaderEvent) (v : UInt64)
    (codings : List TeCoding)
    (hcl : HeaderEvent.cl v ∈ events)
    (hte : HeaderEvent.te codings ∈ events) :
    finalizeRequestFraming v10 (foldHeaders initFraming events) = .reject := by
  have hinv_of_both : ∀ (st : FramingState) (es : List HeaderEvent),
      ((st.invalid = true ∨ st.has_cl = true) → HeaderEvent.te codings ∈ es → (foldHeaders st es).invalid = true) ∧
      ((st.invalid = true ∨ st.has_te = true) → HeaderEvent.cl v ∈ es → (foldHeaders st es).invalid = true) := by
    intro st es
    induction es generalizing st with
    | nil => constructor <;> (intro _ hmem; cases hmem)
    | cons e es ih =>
      constructor
      · intro hst hmem
        rcases List.mem_cons.mp hmem with heq | htail
        · subst heq; dsimp only [foldHeaders]; apply framing_err_absorbing
          rcases hst with hi | hcl'
          · exact applyHeaderEvent_invalid st _ hi
          · exact stepTeHeaderEnd_invalid _ (foldTeCodings_invalid codings _
              (by simp [stepTeHeaderStart, hcl', invalidFraming]))
        · exact (ih (applyHeaderEvent st e)).1 (has_cl_mono_step st e hst) htail
      · intro hst hmem
        rcases List.mem_cons.mp hmem with heq | htail
        · subst heq; dsimp only [foldHeaders]; apply framing_err_absorbing
          rcases hst with hi | hte'
          · exact applyHeaderEvent_invalid st _ hi
          · simp [applyHeaderEvent, stepContentLength, hte', invalidFraming]
        · exact (ih (applyHeaderEvent st e)).2 (has_te_mono_step st e hst) htail
  have hgo : ∀ (st : FramingState) (es : List HeaderEvent),
      HeaderEvent.cl v ∈ es → HeaderEvent.te codings ∈ es → (foldHeaders st es).invalid = true := by
    intro st es h1 h2
    induction es generalizing st with
    | nil => cases h1
    | cons e es ih =>
      rcases List.mem_cons.mp h1 with e1 | t1 <;> rcases List.mem_cons.mp h2 with e2 | t2
      · rw [← e1] at e2; cases e2
      · subst e1; exact (hinv_of_both (applyHeaderEvent st (.cl v)) es).1 (applyCl_sets_cl_or_invalid st v) t2
      · subst e2; exact (hinv_of_both (applyHeaderEvent st (.te codings)) es).2 (applyTe_sets_te_or_invalid st codings) t1
      · exact ih (applyHeaderEvent st e) t1 t2
  exact finalize_invalid v10 _ (hgo initFraming events hcl hte)

/-- **Theorem (`duplicate_cl_always_rejected`)**:
Two or more `Content-Length` headers anywhere in an arbitrary header stream are always rejected. -/
theorem duplicate_cl_always_rejected (v10 : Bool) (pre mid post : List HeaderEvent) (v1 v2 : UInt64) :
    finalizeRequestFraming v10
      (foldHeaders initFraming (pre ++ [HeaderEvent.cl v1] ++ mid ++ [HeaderEvent.cl v2] ++ post)) = .reject := by
  rw [foldHeaders_append, foldHeaders_append, foldHeaders_append, foldHeaders_append]
  let st1 := foldHeaders initFraming pre
  let st2 := foldHeaders st1 [HeaderEvent.cl v1]
  have hcl2 : st2.invalid = true ∨ st2.has_cl = true := applyCl_sets_cl_or_invalid st1 v1
  let st3 := foldHeaders st2 mid
  have hcl3 : st3.invalid = true ∨ st3.has_cl = true := has_cl_mono mid st2 hcl2
  have hinv4 : (foldHeaders st3 [HeaderEvent.cl v2]).invalid = true := by
    rcases hcl3 with hi | hcl'
    · exact applyHeaderEvent_invalid st3 _ hi
    · simp [foldHeaders, applyHeaderEvent, stepContentLength, hcl', invalidFraming]
  exact finalize_invalid v10 _ (framing_err_absorbing post _ hinv4)

/-- **Theorem (`te_empty_header_always_rejected`)**:
An empty `Transfer-Encoding` header anywhere in an arbitrary header stream is always rejected. -/
theorem te_empty_header_always_rejected (v10 : Bool) (events : List HeaderEvent)
    (h : HeaderEvent.te [] ∈ events) :
    finalizeRequestFraming v10 (foldHeaders initFraming events) = .reject := by
  have hgo : ∀ (st : FramingState) (es : List HeaderEvent),
      HeaderEvent.te [] ∈ es → (foldHeaders st es).invalid = true := by
    intro st es hmem
    induction es generalizing st with
    | nil => cases hmem
    | cons e es ih =>
      rcases List.mem_cons.mp hmem with heq | htail
      · subst heq; dsimp only [foldHeaders]; apply framing_err_absorbing
        simp only [applyHeaderEvent, foldTeCodings]
        unfold stepTeHeaderStart
        split <;> simp [stepTeHeaderEnd, invalidFraming]
      · exact ih (applyHeaderEvent st e) htail
  exact finalize_invalid v10 _ (hgo initFraming events h)

/-- **Theorem (`te_invalid_coding_always_rejected`)**:
Any unrecognized transfer coding (`.invalid`, e.g. `xchunked`) anywhere inside
any `Transfer-Encoding` header causes rejection. -/
theorem te_invalid_coding_always_rejected (v10 : Bool) (events : List HeaderEvent)
    (cs : List TeCoding) (hte : HeaderEvent.te cs ∈ events) (hinv : TeCoding.invalid ∈ cs) :
    finalizeRequestFraming v10 (foldHeaders initFraming events) = .reject := by
  have hfold_inv : ∀ (st : FramingState) (xs : List TeCoding),
      TeCoding.invalid ∈ xs → (foldTeCodings st xs).invalid = true := by
    intro st xs hm
    induction xs generalizing st with
    | nil => cases hm
    | cons x xs ih =>
      rcases List.mem_cons.mp hm with hx | hxs
      · subst hx; dsimp only [foldTeCodings]; apply foldTeCodings_invalid; simp [stepTeCoding, invalidFraming]
      · exact ih (stepTeCoding st x) hxs
  have hgo : ∀ (st : FramingState) (es : List HeaderEvent),
      HeaderEvent.te cs ∈ es → (foldHeaders st es).invalid = true := by
    intro st es hm
    induction es generalizing st with
    | nil => cases hm
    | cons e es ih =>
      rcases List.mem_cons.mp hm with heq | htail
      · subst heq; dsimp only [foldHeaders]; apply framing_err_absorbing
        exact stepTeHeaderEnd_invalid _ (hfold_inv (stepTeHeaderStart st) cs hinv)
      · exact ih (applyHeaderEvent st e) htail
  exact finalize_invalid v10 _ (hgo initFraming events hte)

/-- **Theorem (`te_duplicate_chunked_or_trailing_coding_same_header_rejected`)**:
Any coding appearing immediately after `chunked` (including duplicate `chunked`)
within the same `Transfer-Encoding` header is always rejected. -/
theorem te_duplicate_chunked_or_trailing_coding_same_header_rejected
    (v10 : Bool) (pre_e post_e : List HeaderEvent) (cs1 cs2 : List TeCoding) (extra : TeCoding) :
    finalizeRequestFraming v10
      (foldHeaders initFraming (pre_e ++ [HeaderEvent.te (cs1 ++ [.chunked, extra] ++ cs2)] ++ post_e))
      = .reject := by
  rw [foldHeaders_append, foldHeaders_append]
  let st := foldHeaders initFraming pre_e
  have hstep : (applyHeaderEvent st (HeaderEvent.te (cs1 ++ [.chunked, extra] ++ cs2))).invalid = true := by
    simp only [applyHeaderEvent, foldTeCodings_append, foldTeCodings]
    let s1 := foldTeCodings (stepTeHeaderStart st) cs1
    have hinv2 : (stepTeCoding (stepTeCoding s1 .chunked) extra).invalid = true := by
      unfold stepTeCoding; split <;> simp [invalidFraming]
    exact stepTeHeaderEnd_invalid _ (foldTeCodings_invalid cs2 _ hinv2)
  exact finalize_invalid v10 _ (framing_err_absorbing post_e _ hstep)

theorem foldTeCodings_mem_chunked (cs : List TeCoding) (st : FramingState)
    (h : TeCoding.chunked ∈ cs) :
    (foldTeCodings st cs).invalid = true ∨ (foldTeCodings st cs).te_saw_chunked = true := by
  induction cs generalizing st with
  | nil => cases h
  | cons c cs ih =>
    rcases List.mem_cons.mp h with heq | htail
    · subst heq; apply saw_chunked_mono_coding cs
      unfold stepTeCoding
      split
      · exact Or.inl rfl
      · exact Or.inr rfl
    · exact ih (stepTeCoding st c) htail

/-- **Theorem (`te_trailing_coding_after_chunked_any_header_rejected`)**:
If `chunked` appears in an earlier `Transfer-Encoding` header and ANY coding
appears in a later `Transfer-Encoding` header (across arbitrarily many intervening
headers), the message is ALWAYS rejected. -/
theorem te_trailing_coding_after_chunked_any_header_rejected
    (v10 : Bool) (pre mid post : List HeaderEvent) (cs1 cs2 : List TeCoding)
    (c : TeCoding) (hc : c ∈ cs2) (h1 : TeCoding.chunked ∈ cs1) :
    finalizeRequestFraming v10
      (foldHeaders initFraming (pre ++ [HeaderEvent.te cs1] ++ mid ++ [HeaderEvent.te cs2] ++ post))
      = .reject := by
  rw [foldHeaders_append, foldHeaders_append, foldHeaders_append, foldHeaders_append]
  let st1 := foldHeaders initFraming pre
  have hsc1 : (applyHeaderEvent st1 (.te cs1)).invalid = true ∨ (applyHeaderEvent st1 (.te cs1)).te_saw_chunked = true := by
    rcases foldTeCodings_mem_chunked cs1 (stepTeHeaderStart st1) h1 with hi | hsc
    · exact Or.inl (stepTeHeaderEnd_invalid _ hi)
    · dsimp only [applyHeaderEvent]; unfold stepTeHeaderEnd
      split
      · exact Or.inl rfl
      · exact Or.inr hsc
  let st2 := foldHeaders (foldHeaders st1 [.te cs1]) mid
  have hsc2 : st2.invalid = true ∨ st2.te_saw_chunked = true := saw_chunked_mono mid _ hsc1
  have hinv_cs2 : ∀ (s : FramingState) (xs : List TeCoding),
      (s.invalid = true ∨ s.te_saw_chunked = true) → c ∈ xs → (foldTeCodings s xs).invalid = true := by
    intro s xs hs hm
    induction xs generalizing s with
    | nil => cases hm
    | cons x xs ih =>
      rcases List.mem_cons.mp hm with rfl | htail
      · dsimp only [foldTeCodings]; apply foldTeCodings_invalid
        rcases hs with hi | hsc
        · exact stepTeCoding_invalid s c hi
        · simp [stepTeCoding, hsc, invalidFraming]
      · apply ih (stepTeCoding s x)
        · rcases hs with hi | hsc
          · exact Or.inl (stepTeCoding_invalid s x hi)
          · exact Or.inl (by simp [stepTeCoding, hsc, invalidFraming])
        · exact htail
  have hstep : (applyHeaderEvent st2 (.te cs2)).invalid = true := by
    apply stepTeHeaderEnd_invalid
    apply hinv_cs2 _ cs2 _ hc
    rcases hsc2 with hi | hsc
    · exact Or.inl (stepTeHeaderStart_invalid st2 hi)
    · unfold stepTeHeaderStart
      split
      · exact Or.inl rfl
      · exact Or.inr hsc
  exact finalize_invalid v10 _ (framing_err_absorbing post _ hstep)

/-- **Theorem (`te_without_final_chunked_rejected`)**:
If `Transfer-Encoding` was seen without a final `chunked` coding,
`finalizeRequestFraming` always returns `.reject`. -/
theorem te_without_final_chunked_rejected (v10 : Bool) (st : FramingState)
    (hte : st.has_te = true) (hnot : st.te_chunked_final = false) :
    finalizeRequestFraming v10 st = .reject := by
  unfold finalizeRequestFraming
  cases v10 <;> cases st.invalid <;> cases st.te_header_open <;>
    cases st.has_cl <;> cases st.te_saw_chunked <;> simp [hte, hnot]

/-- **Theorem (`te_headers_without_chunked_always_rejected`)**:
End-to-end structural-induction theorem over arbitrary `events : List HeaderEvent`:
if ANY `Transfer-Encoding` header appears and NO `Transfer-Encoding` header
contains `chunked`, then `finalizeRequestFraming v10 (foldHeaders initFraming events) = .reject`. -/
theorem te_headers_without_chunked_always_rejected (v10 : Bool) (events : List HeaderEvent)
    (hhas : ∃ cs, HeaderEvent.te cs ∈ events)
    (hno : ∀ ds, HeaderEvent.te ds ∈ events → TeCoding.chunked ∉ ds) :
    finalizeRequestFraming v10 (foldHeaders initFraming events) = .reject := by
  have hnc_coding : ∀ (cs : List TeCoding) (st : FramingState),
      TeCoding.chunked ∉ cs →
      (st.invalid = true ∨ st.te_chunked_final = false) →
      (foldTeCodings st cs).invalid = true ∨ (foldTeCodings st cs).te_chunked_final = false := by
    intro cs
    induction cs with
    | nil => intro st _ h; exact h
    | cons c cs ih =>
      intro st hnot hst
      apply ih _ (fun hm => hnot (List.mem_cons_of_mem _ hm))
      have hne : c ≠ .chunked := fun e => hnot (e ▸ List.mem_cons_self ..)
      rcases hst with hi | hf
      · exact Or.inl (stepTeCoding_invalid st c hi)
      · unfold stepTeCoding
        split
        · exact Or.inl rfl
        · cases c <;> first | (exact absurd rfl hne) | (exact Or.inl rfl) | (exact Or.inr rfl)
  have hnc_events : ∀ (es : List HeaderEvent) (st : FramingState),
      (∀ ds, HeaderEvent.te ds ∈ es → TeCoding.chunked ∉ ds) →
      (st.invalid = true ∨ st.te_chunked_final = false) →
      (foldHeaders st es).invalid = true ∨ (foldHeaders st es).te_chunked_final = false := by
    intro es
    induction es with
    | nil => intro st _ h; exact h
    | cons e es ih =>
      intro st hno' hst
      apply ih _ (fun ds hd => hno' ds (List.mem_cons_of_mem _ hd))
      cases e with
      | cl v =>
        rcases hst with hi | hf
        · exact Or.inl (applyHeaderEvent_invalid st _ hi)
        · dsimp only [applyHeaderEvent]; unfold stepContentLength
          split
          · exact Or.inl rfl
          · exact Or.inr hf
      | te cs =>
        have hcs : TeCoding.chunked ∉ cs := hno' cs (List.mem_cons_self ..)
        have hstart : (stepTeHeaderStart st).invalid = true ∨ (stepTeHeaderStart st).te_chunked_final = false := by
          rcases hst with hi | hf
          · exact Or.inl (stepTeHeaderStart_invalid st hi)
          · unfold stepTeHeaderStart
            split
            · exact Or.inl rfl
            · exact Or.inr hf
        rcases hnc_coding cs (stepTeHeaderStart st) hcs hstart with hi | hf
        · exact Or.inl (stepTeHeaderEnd_invalid _ hi)
        · dsimp only [applyHeaderEvent]; unfold stepTeHeaderEnd
          split
          · exact Or.inl rfl
          · exact Or.inr hf
      | other => exact hst
  have hhas_te : ∀ (es : List HeaderEvent) (st : FramingState),
      (∃ cs, HeaderEvent.te cs ∈ es) →
      (foldHeaders st es).invalid = true ∨ (foldHeaders st es).has_te = true := by
    intro es
    induction es with
    | nil => intro _ ⟨_, hm⟩; cases hm
    | cons e es ih =>
      intro st ⟨cs, hmem⟩
      rcases List.mem_cons.mp hmem with heq | htail
      · subst heq; exact has_te_mono es _ (applyTe_sets_te_or_invalid st cs)
      · exact ih (applyHeaderEvent st e) ⟨cs, htail⟩
  have h1 := hnc_events events initFraming hno (Or.inr rfl)
  have h2 := hhas_te events initFraming hhas
  rcases h1 with hi | hnf
  · exact finalize_invalid v10 _ hi
  · rcases h2 with hi | hte
    · exact finalize_invalid v10 _ hi
    · exact te_without_final_chunked_rejected v10 _ hte hnf

/-- Helper predicate: non-chunked valid transfer coding (`compress`/`deflate`/`gzip`). -/
def isNonChunkedValidCoding : TeCoding → Bool
  | .compress | .deflate | .gzip => true
  | .chunked | .invalid => false

theorem foldNonChunkedCodings_ok (cs : List TeCoding) (st : FramingState)
    (hinv : st.invalid = false) (hcl : st.has_cl = false)
    (hopen : st.te_header_open = true) (hsc : st.te_saw_chunked = false)
    (hcf : st.te_chunked_final = false) (hte : st.has_te = true)
    (hall : ∀ c ∈ cs, isNonChunkedValidCoding c = true) :
    let st' := foldTeCodings st cs
    st'.invalid = false ∧ st'.has_cl = false ∧ st'.has_te = true ∧
    st'.te_saw_chunked = false ∧ st'.te_chunked_final = false ∧
    st'.te_header_open = true ∧
    (cs ≠ [] → st'.te_header_had_item = true) := by
  induction cs generalizing st with
  | nil => exact ⟨hinv, hcl, hte, hsc, hcf, hopen, fun hne => absurd rfl hne⟩
  | cons c cs ih =>
    have hc : isNonChunkedValidCoding c = true := hall c (List.mem_cons_self ..)
    have hrest : ∀ x ∈ cs, isNonChunkedValidCoding x = true :=
      fun x hx => hall x (List.mem_cons_of_mem _ hx)
    have hstep : stepTeCoding st c = {
        invalid := false, has_cl := st.has_cl, content_length := st.content_length,
        has_te := true, te_saw_chunked := false, te_chunked_final := false,
        te_header_open := true, te_header_had_item := true } := by
      cases c <;> simp [isNonChunkedValidCoding] at hc
      all_goals simp [stepTeCoding, hinv, hopen, hcl, hsc]
    dsimp [foldTeCodings]
    rw [hstep]
    have hih := ih {
        invalid := false, has_cl := st.has_cl, content_length := st.content_length,
        has_te := true, te_saw_chunked := false, te_chunked_final := false,
        te_header_open := true, te_header_had_item := true } rfl hcl rfl rfl rfl rfl hrest
    refine ⟨hih.1, hih.2.1, hih.2.2.1, hih.2.2.2.1, hih.2.2.2.2.1, hih.2.2.2.2.2.1, ?_⟩
    intro _
    cases cs with
    | nil => rfl
    | cons _ _ => exact hih.2.2.2.2.2.2 (by simp)

/-- **Theorem (`te_valid_multi_header_accepted`)** (Constructive Soundness for HTTP/1.1):
Arbitrarily many non-empty valid non-chunked `Transfer-Encoding` headers followed
by a final `Transfer-Encoding` header ending in a single `chunked` coding (with
no `Content-Length`) ALWAYS finalize to `.chunked` on HTTP/1.1. -/
theorem te_valid_multi_header_accepted
    (pre_headers : List (List TeCoding)) (final_prefix : List TeCoding)
    (hpre_ne : ∀ cs ∈ pre_headers, cs ≠ [])
    (hpre_ok : ∀ cs ∈ pre_headers, ∀ c ∈ cs, isNonChunkedValidCoding c = true)
    (hfin_ok : ∀ c ∈ final_prefix, isNonChunkedValidCoding c = true) :
    finalizeRequestFraming false
      (foldHeaders initFraming
        (pre_headers.map HeaderEvent.te ++ [HeaderEvent.te (final_prefix ++ [.chunked])]))
      = .chunked := by
  have hpre : ∀ (hs : List (List TeCoding)) (st : FramingState),
      st.invalid = false → st.has_cl = false → st.te_header_open = false →
      st.te_saw_chunked = false → st.te_chunked_final = false →
      (∀ cs ∈ hs, cs ≠ []) →
      (∀ cs ∈ hs, ∀ c ∈ cs, isNonChunkedValidCoding c = true) →
      let st' := foldHeaders st (hs.map HeaderEvent.te)
      st'.invalid = false ∧ st'.has_cl = false ∧ st'.te_header_open = false ∧
      st'.te_saw_chunked = false ∧ st'.te_chunked_final = false := by
    intro hs
    induction hs with
    | nil => intro st h1 h2 h3 h4 h5 _ _; exact ⟨h1, h2, h3, h4, h5⟩
    | cons cs rest ih =>
      intro st h1 h2 h3 h4 h5 hne hok
      let st0 : FramingState := {
          invalid := false, has_cl := st.has_cl, content_length := st.content_length,
          has_te := true, te_saw_chunked := st.te_saw_chunked, te_chunked_final := st.te_chunked_final,
          te_header_open := true, te_header_had_item := false }
      have hstart : stepTeHeaderStart st = st0 := by simp [stepTeHeaderStart, st0, h1, h2, h3]
      dsimp [List.map, foldHeaders, applyHeaderEvent]; rw [hstart]
      have hmid := foldNonChunkedCodings_ok cs st0 rfl h2 rfl h4 h5 rfl (hok cs (List.mem_cons_self ..))
      have hhad : (foldTeCodings st0 cs).te_header_had_item = true :=
        hmid.2.2.2.2.2.2 (hne cs (List.mem_cons_self ..))
      let st1 : FramingState :=
          { invalid := false, has_cl := false,
            content_length := (foldTeCodings st0 cs).content_length,
            has_te := true, te_saw_chunked := false, te_chunked_final := false,
            te_header_open := false, te_header_had_item := true }
      have hend : stepTeHeaderEnd (foldTeCodings st0 cs) = st1 := by
        simp [stepTeHeaderEnd, st1, hmid.1, hmid.2.1, hmid.2.2.1, hmid.2.2.2.1, hmid.2.2.2.2.1, hmid.2.2.2.2.2.1, hhad]
      rw [hend]
      exact ih st1 rfl rfl rfl rfl rfl
        (fun x hx => hne x (List.mem_cons_of_mem _ hx))
        (fun x hx => hok x (List.mem_cons_of_mem _ hx))
  rw [foldHeaders_append]
  have hp := hpre pre_headers initFraming rfl rfl rfl rfl rfl hpre_ne hpre_ok
  dsimp only at hp
  let stp := foldHeaders initFraming (pre_headers.map HeaderEvent.te)
  let st0 : FramingState := {
      invalid := false, has_cl := stp.has_cl, content_length := stp.content_length,
      has_te := true, te_saw_chunked := stp.te_saw_chunked, te_chunked_final := stp.te_chunked_final,
      te_header_open := true, te_header_had_item := false }
  have hstart : stepTeHeaderStart stp = st0 := by
    have hp1 : stp.invalid = false := hp.1
    have hp2 : stp.has_cl = false := hp.2.1
    have hp3 : stp.te_header_open = false := hp.2.2.1
    simp [stepTeHeaderStart, st0, hp1, hp2, hp3]
  simp only [foldHeaders, applyHeaderEvent, foldTeCodings_append, foldTeCodings]; rw [hstart]
  have hmid := foldNonChunkedCodings_ok final_prefix st0 rfl hp.2.1 rfl hp.2.2.2.1 hp.2.2.2.2 rfl hfin_ok
  have hchk : stepTeCoding (foldTeCodings st0 final_prefix) .chunked =
      { invalid := false, has_cl := false,
        content_length := (foldTeCodings st0 final_prefix).content_length,
        has_te := true, te_saw_chunked := true, te_chunked_final := true,
        te_header_open := true, te_header_had_item := true } := by
    simp [stepTeCoding, hmid.1, hmid.2.1, hmid.2.2.2.1, hmid.2.2.2.2.2.1]
  rw [hchk]
  simp [stepTeHeaderEnd, finalizeRequestFraming]

-- ============================================================================
-- Section 4: Overflow-Safety & Exact-Value Proofs
-- ============================================================================

/-- **Theorem (`accumDecimalLen_rejects_non_digit`)**: Any non-digit byte returns `none`. -/
theorem accumDecimalLen_rejects_non_digit (acc : UInt64) (b : UInt8)
    (h : isDigit b = false) :
    accumDecimalLen acc b = none := by
  simp [accumDecimalLen, h]

/-- **Theorem (`accumDecimalLen_bounded`)**:
Every accepted decimal accumulation step computes `acc * 10 + (b - '0')` without
64-bit wraparound and never exceeds `max_body_len` (`2^63 - 1`). -/
theorem accumDecimalLen_bounded (acc : UInt64) (b : UInt8) (res : UInt64)
    (h : accumDecimalLen acc b = some res) :
    res.toNat ≤ max_body_len.toNat ∧ res.toNat = acc.toNat * 10 + (b.toNat - 48) := by
  unfold accumDecimalLen at h
  cases hd : isDigit b
  · simp [hd] at h
  · simp only [hd, Bool.not_true, Bool.false_eq_true, ↓reduceIte] at h
    unfold isDigit at hd
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hd
    have hge : 0x30 ≤ b.toNat := hd.1
    have hle : b.toNat ≤ 0x39 := hd.2
    have hsub_nat : (b - 0x30).toNat = b.toNat - 0x30 := by
      rw [UInt8.toNat_sub_of_le _ _ hd.1]; rfl
    have hdig_nat : (b - 0x30).toUInt64.toNat = b.toNat - 48 := by
      change (b - 0x30).toNat = b.toNat - 48; exact hsub_nat
    have hmax : max_body_len.toNat = 0x7FFFFFFFFFFFFFFF := by decide
    have h10 : (10 : UInt64).toNat = 10 := rfl
    split at h
    · cases h
    · rename_i hnotgt
      simp only [Option.some.injEq] at h; subst h
      have hbound : acc.toNat ≤ (max_body_len.toNat - (b.toNat - 48)) / 10 := by
        have hle' : acc ≤ (max_body_len - (b - 0x30).toUInt64) / 10 := UInt64.not_lt.mp hnotgt
        change acc.toNat ≤ ((max_body_len - (b - 0x30).toUInt64) / 10).toNat at hle'
        rw [UInt64.toNat_div, UInt64.toNat_sub_of_le] at hle'
        · simpa only [hdig_nat, h10] using hle'
        · change (b - 0x30).toUInt64.toNat ≤ max_body_len.toNat; omega
      have hmul : (acc * 10).toNat = acc.toNat * 10 := by
        rw [UInt64.toNat_mul, h10]; exact Nat.mod_eq_of_lt (by omega)
      have hadd : (acc * 10 + (b - 0x30).toUInt64).toNat = acc.toNat * 10 + (b.toNat - 48) := by
        rw [UInt64.toNat_add, hmul, hdig_nat]; exact Nat.mod_eq_of_lt (by omega)
      exact ⟨by omega, hadd⟩

/-- **Theorem (`accumChunkHex_rejects_non_hex`)**: Any non-hex byte returns `none`. -/
theorem accumChunkHex_rejects_non_hex (acc : UInt64) (b : UInt8)
    (h : hexDigitVal b = none) :
    accumChunkHex acc b = none := by
  simp [accumChunkHex, h]

theorem hexDigitVal_lt_16 (b d : UInt8) (h : hexDigitVal b = some d) : d.toNat < 16 := by
  unfold hexDigitVal at h
  by_cases h1 : b ≥ 0x30 ∧ b ≤ 0x39
  · have hb : (decide (b ≥ 0x30) && decide (b ≤ 0x39)) = true := by simp [h1.1, h1.2]
    simp only [hb, ↓reduceIte, Option.some.injEq] at h; subst h
    have : 0x30 ≤ b.toNat := h1.1
    have : b.toNat ≤ 0x39 := h1.2
    rw [UInt8.toNat_sub_of_le _ _ h1.1]; change b.toNat - 48 < 16; omega
  · have hb1 : (decide (b ≥ 0x30) && decide (b ≤ 0x39)) = false := by
      simp only [Bool.and_eq_false_iff, decide_eq_false_iff_not]
      by_cases ha : b ≥ 0x30
      · right; intro hle; exact h1 ⟨ha, hle⟩
      · left; exact ha
    simp only [hb1, Bool.false_eq_true, ↓reduceIte] at h
    by_cases h2 : b ≥ 0x61 ∧ b ≤ 0x66
    · have hb2 : (decide (b ≥ 0x61) && decide (b ≤ 0x66)) = true := by simp [h2.1, h2.2]
      simp only [hb2, ↓reduceIte, Option.some.injEq] at h; subst h
      have : 0x61 ≤ b.toNat := h2.1
      have : b.toNat ≤ 0x66 := h2.2
      rw [UInt8.toNat_add, UInt8.toNat_sub_of_le _ _ h2.1]
      change ((b.toNat - 97) + 10) % 256 < 16; omega
    · have hb2 : (decide (b ≥ 0x61) && decide (b ≤ 0x66)) = false := by
        simp only [Bool.and_eq_false_iff, decide_eq_false_iff_not]
        by_cases ha : b ≥ 0x61
        · right; intro hle; exact h2 ⟨ha, hle⟩
        · left; exact ha
      simp only [hb2, Bool.false_eq_true, ↓reduceIte] at h
      by_cases h3 : b ≥ 0x41 ∧ b ≤ 0x46
      · have hb3 : (decide (b ≥ 0x41) && decide (b ≤ 0x46)) = true := by simp [h3.1, h3.2]
        simp only [hb3, ↓reduceIte, Option.some.injEq] at h; subst h
        have : 0x41 ≤ b.toNat := h3.1
        have : b.toNat ≤ 0x46 := h3.2
        rw [UInt8.toNat_add, UInt8.toNat_sub_of_le _ _ h3.1]
        change ((b.toNat - 65) + 10) % 256 < 16; omega
      · have hb3 : (decide (b ≥ 0x41) && decide (b ≤ 0x46)) = false := by
          simp only [Bool.and_eq_false_iff, decide_eq_false_iff_not]
          by_cases ha : b ≥ 0x41
          · right; intro hle; exact h3 ⟨ha, hle⟩
          · left; exact ha
        simp only [hb3, Bool.false_eq_true, ↓reduceIte] at h
        cases h

/-- **Theorem (`accumChunkHex_bounded`)**:
Every accepted chunk-size hex accumulation step computes the exact value
`acc * 16 + d` (where `hexDigitVal b = some d`) without 64-bit wraparound and
never exceeds `max_body_len` (`2^63 - 1`). -/
theorem accumChunkHex_bounded (acc : UInt64) (b : UInt8) (res : UInt64)
    (h : accumChunkHex acc b = some res) :
    res.toNat ≤ max_body_len.toNat ∧
    ∃ d, hexDigitVal b = some d ∧ res.toNat = acc.toNat * 16 + d.toNat := by
  unfold accumChunkHex at h
  cases hd : hexDigitVal b with
  | none => simp [hd] at h
  | some d =>
    simp only [hd] at h
    have hdlt : d.toNat < 16 := hexDigitVal_lt_16 b d hd
    have hdig_nat : d.toUInt64.toNat = d.toNat := by simp [UInt8.toNat_toUInt64]
    have hmax : max_body_len.toNat = 0x7FFFFFFFFFFFFFFF := by decide
    have h16 : (16 : UInt64).toNat = 16 := rfl
    split at h
    · cases h
    · rename_i hnotgt
      simp only [Option.some.injEq] at h; subst h
      have hbound : acc.toNat ≤ (max_body_len.toNat - d.toNat) / 16 := by
        have hle' : acc ≤ (max_body_len - d.toUInt64) / 16 := UInt64.not_lt.mp hnotgt
        change acc.toNat ≤ ((max_body_len - d.toUInt64) / 16).toNat at hle'
        rw [UInt64.toNat_div, UInt64.toNat_sub_of_le] at hle'
        · simpa only [hdig_nat, h16] using hle'
        · change d.toUInt64.toNat ≤ max_body_len.toNat; omega
      have hmul : (acc * 16).toNat = acc.toNat * 16 := by
        rw [UInt64.toNat_mul, h16]; exact Nat.mod_eq_of_lt (by omega)
      have hadd : (acc * 16 + d.toUInt64).toNat = acc.toNat * 16 + d.toNat := by
        rw [UInt64.toNat_add, hmul, hdig_nat]; exact Nat.mod_eq_of_lt (by omega)
      exact ⟨by omega, d, rfl, hadd⟩

end ZestProofs.Http1Proofs
