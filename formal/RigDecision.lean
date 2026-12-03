/-
  Machine-checked properties of the rig-calibration decision (ds_msp/rig/decision.py) and of
  the observability audit's disconnected-camera rule (ds_msp/rig/audit.py).

  Core Lean 4 only (no Mathlib). Check with:  lean formal/RigDecision.lean
-/

namespace RigDecision

/-! ## 1. The decision is the worst reason level -/

/-- Reason levels, ordered info < caution < block. -/
inductive Level where
  | info | caution | block
  deriving DecidableEq, Repr

def Level.rank : Level → Nat
  | .info => 0
  | .caution => 1
  | .block => 2

/-- The worse of two levels. -/
def worse (a b : Level) : Level := if a.rank ≥ b.rank then a else b

/-- `decide_level`: the worst level of a list of reasons (no reason: info). -/
def decideLevel : List Level → Level
  | [] => .info
  | l :: ls => worse l (decideLevel ls)

inductive Decision where
  | proceed | proceedWithCaution | doNotUse
  deriving DecidableEq, Repr

def toDecision : Level → Decision
  | .info => .proceed
  | .caution => .proceedWithCaution
  | .block => .doNotUse

/-- Process exit codes; 1 is reserved for errors. -/
def exitCode : Decision → Nat
  | .proceed => 0
  | .proceedWithCaution => 2
  | .doNotUse => 3

theorem rank_worse (a b : Level) : (worse a b).rank = max a.rank b.rank := by
  unfold worse
  cases a <;> cases b <;> decide

theorem rank_decideLevel_ge (l : Level) (ls : List Level) (h : l ∈ ls) :
    l.rank ≤ (decideLevel ls).rank := by
  induction ls with
  | nil => cases h
  | cons x xs ih =>
    simp only [decideLevel, rank_worse]
    cases h with
    | head => exact Nat.le_max_left _ _
    | tail _ h' => exact Nat.le_trans (ih h') (Nat.le_max_right _ _)

/-- Monotone: adding a reason never improves the decision. -/
theorem monotone (ls : List Level) (l : Level) :
    (decideLevel ls).rank ≤ (decideLevel (l :: ls)).rank := by
  simp only [decideLevel, rank_worse]
  exact Nat.le_max_right _ _

/-- Monotone under appending any list of reasons. -/
theorem monotone_append (ls ms : List Level) :
    (decideLevel ls).rank ≤ (decideLevel (ms ++ ls)).rank := by
  induction ms with
  | nil => exact Nat.le_refl _
  | cons m ms ih =>
    simp only [List.cons_append]
    exact Nat.le_trans ih (monotone _ m)

/-- One blocking reason forces DO NOT USE (exit 3), whatever else is present. -/
theorem block_forces_doNotUse (ls : List Level) (h : Level.block ∈ ls) :
    toDecision (decideLevel ls) = .doNotUse ∧ exitCode (toDecision (decideLevel ls)) = 3 := by
  have hr := rank_decideLevel_ge _ _ h
  have : decideLevel ls = .block := by
    cases hd : decideLevel ls <;> simp_all [Level.rank]
  simp [this, toDecision, exitCode]

/-- The decision is one of the reason levels (or info with none): it is attained. -/
theorem decideLevel_mem (ls : List Level) :
    decideLevel ls = .info ∨ decideLevel ls ∈ ls := by
  induction ls with
  | nil => exact Or.inl rfl
  | cons x xs ih =>
    simp only [decideLevel, worse]
    split
    · exact Or.inr (List.Mem.head _)
    · cases ih with
      | inl h => exact Or.inl h
      | inr h => exact Or.inr (List.Mem.tail _ h)

/-- PROCEED (exit 0) exactly when no reason is a caution or a block. -/
theorem proceed_iff (ls : List Level) :
    exitCode (toDecision (decideLevel ls)) = 0 ↔ ∀ l ∈ ls, l = .info := by
  constructor
  · intro h l hl
    have hr := rank_decideLevel_ge _ _ hl
    cases hd : decideLevel ls <;> simp_all [toDecision, exitCode, Level.rank]
    all_goals (cases l <;> simp_all)
  · intro h
    cases decideLevel_mem ls with
    | inl hi => simp [hi, toDecision, exitCode]
    | inr hm => simp [h _ hm, toDecision, exitCode]

/-- Exit codes separate the three decisions and never use 1 (errors). -/
theorem exitCode_injective (a b : Decision) (h : exitCode a = exitCode b) : a = b := by
  cases a <;> cases b <;> simp_all [exitCode]

theorem exitCode_ne_one (d : Decision) : exitCode d ≠ 1 := by
  cases d <;> simp [exitCode]

/-- Grouping reasons (group_reasons) keeps the set of levels, so it keeps the decision:
    any two reason lists with the same levels present give the same decision. -/
theorem same_levels_same_decision (ls ms : List Level)
    (h1 : ∀ l ∈ ls, l ∈ ms) (h2 : ∀ l ∈ ms, l ∈ ls) :
    decideLevel ls = decideLevel ms := by
  have a : (decideLevel ls).rank ≤ (decideLevel ms).rank := by
    cases decideLevel_mem ls with
    | inl hi => rw [hi]; exact Nat.zero_le _
    | inr hm => exact rank_decideLevel_ge _ _ (h1 _ hm)
  have b : (decideLevel ms).rank ≤ (decideLevel ls).rank := by
    cases decideLevel_mem ms with
    | inl hi => rw [hi]; exact Nat.zero_le _
    | inr hm => exact rank_decideLevel_ge _ _ (h2 _ hm)
  have : (decideLevel ls).rank = (decideLevel ms).rank := Nat.le_antisymm a b
  cases hl : decideLevel ls <;> cases hm : decideLevel ms <;> simp_all [Level.rank]

/-! ## 2. A camera group without the reference is a gauge freedom

  Residuals of the bundle adjustment depend on a camera pose `T_c` and an object pose `T_k`
  only through the composition `T_c * T_k`. For every camera `c` and object pose `k` of a
  component that does not contain the reference camera, replace `T_c ↦ T_c * S⁻¹` and
  `T_k ↦ S * T_k`: every residual is unchanged, for any `S`. Since `S` ranges over SE(3)
  (6 parameters), each such component adds a 6-dimensional family of equally good solutions —
  the null directions the audit names `disconnected_component` from the view graph.
  Stated here for any group (associative, identity, inverses). -/

class GroupLike (G : Type) extends Mul G, Inv G, One G where
  mul_assoc : ∀ a b c : G, a * b * c = a * (b * c)
  one_mul : ∀ a : G, 1 * a = a
  mul_one : ∀ a : G, a * 1 = a
  inv_mul : ∀ a : G, a⁻¹ * a = 1

variable {G : Type} [GroupLike G]

/-- The gauge move of one component by `S`. -/
def moveCam (S T : G) : G := T * S⁻¹
def moveObj (S T : G) : G := S * T

theorem composition_invariant (S Tc Tk : G) : moveCam S Tc * moveObj S Tk = Tc * Tk := by
  unfold moveCam moveObj
  rw [GroupLike.mul_assoc, ← GroupLike.mul_assoc S⁻¹ S Tk, GroupLike.inv_mul,
      GroupLike.one_mul]

/-- Every residual `r (T_c * T_k)` of an observation inside the component is unchanged. -/
theorem residual_invariant {R : Type} (r : G → R) (S Tc Tk : G) :
    r (moveCam S Tc * moveObj S Tk) = r (Tc * Tk) := by
  rw [composition_invariant]

/-- An observation joining the component to the reference camera (pose fixed, not moved)
    breaks the invariance in general: with the reference pose `1` and a moved object pose,
    the composition becomes `S * T_k`, which differs from `T_k` unless `S = 1`
    (left cancellation). So the freedom exists exactly when no such observation exists. -/
theorem reference_link_pins (S Tk : G) (h : (1 : G) * moveObj S Tk = 1 * Tk) : S = 1 := by
  unfold moveObj at h
  rw [GroupLike.one_mul, GroupLike.one_mul] at h
  -- S * Tk = Tk  →  S = 1
  have : S * Tk * Tk⁻¹ = Tk * Tk⁻¹ := by rw [h]
  -- right inverse from left inverse
  have rinv : ∀ a : G, a * a⁻¹ = 1 := by
    intro a
    have e1 : a * a⁻¹ = (a⁻¹)⁻¹ * a⁻¹ * (a * a⁻¹) := by
      rw [GroupLike.inv_mul, GroupLike.one_mul]
    rw [e1, GroupLike.mul_assoc, ← GroupLike.mul_assoc a⁻¹ a a⁻¹, GroupLike.inv_mul,
        GroupLike.one_mul, GroupLike.inv_mul]
  rw [GroupLike.mul_assoc, rinv, GroupLike.mul_one] at this
  exact this


/-! ## 3. How reasons are assembled (decision.decide / add_missing_cameras / add_validation)

  A reason is modelled by its key (code and cameras, abstracted as `Nat`) and its level. -/

abbrev Reason := Nat × Level

def levels (rs : List Reason) : List Level := rs.map Prod.snd

def decideR (rs : List Reason) : Level := decideLevel (levels rs)

theorem block_reason_forces (rs : List Reason) (k : Nat) (h : (k, Level.block) ∈ rs) :
    decideR rs = .block := by
  have hm : Level.block ∈ levels rs := List.mem_map.mpr ⟨_, h, rfl⟩
  have := (block_forces_doNotUse _ hm).1
  unfold decideR
  cases hd : decideLevel (levels rs) <;> simp_all [toDecision]

/-- Refusing gates (`gate_refusals`): when a fired refusal is not already explained by a
    blocking reason, each refusal is appended as a `gate_refused` block. -/
def withRefusals (rs : List Reason) (refusals : List Nat) : List Reason :=
  if refusals ≠ [] ∧ ¬ (Level.block ∈ levels rs) then rs ++ refusals.map (fun k => (k, .block))
  else rs

/-- Any fired refusing gate gives DO NOT USE. -/
theorem refusal_forces_doNotUse (rs : List Reason) (refusals : List Nat) (h : refusals ≠ []) :
    decideR (withRefusals rs refusals) = .block := by
  unfold withRefusals
  by_cases hb : Level.block ∈ levels rs
  · simp only [hb, not_true_eq_false, and_false, ite_false]
    obtain ⟨⟨k, l⟩, hm, hl⟩ := List.mem_map.mp hb
    simp only at hl
    subst hl
    exact block_reason_forces _ _ hm
  · simp only [h, hb, not_false_eq_true, and_self, ite_true, ne_eq]
    obtain ⟨k, ks, rfl⟩ := List.exists_cons_of_ne_nil h
    apply block_reason_forces _ k
    exact List.mem_append_right _ (List.mem_cons_self ..)

/-- A camera with no link to the reference (`camera_not_linked`, a block) lets the decision
    drop the reasons that are its consequences (`keep` filters them). The result never improves
    on the unfiltered decision. -/
def withUnlinked (rs : List Reason) (unlinked : List Nat) (keep : Reason → Bool) :
    List Reason :=
  if unlinked = [] then rs else unlinked.map (fun c => (c, .block)) ++ rs.filter keep

theorem unlinked_forces_doNotUse (rs : List Reason) (u : List Nat) (keep : Reason → Bool)
    (h : u ≠ []) : decideR (withUnlinked rs u keep) = .block := by
  unfold withUnlinked
  simp only [h, ite_false]
  obtain ⟨c, cs, rfl⟩ := List.exists_cons_of_ne_nil h
  apply block_reason_forces _ c
  exact List.mem_append_left _ (List.mem_cons_self ..)

theorem suppression_never_improves (rs : List Reason) (u : List Nat) (keep : Reason → Bool) :
    (decideR rs).rank ≤ (decideR (withUnlinked rs u keep)).rank := by
  by_cases h : u = []
  · simp [withUnlinked, h]
  · rw [unlinked_forces_doNotUse rs u keep h]
    cases hd : decideR rs <;> simp [Level.rank]

/-- Grouping (`group_reasons`): reasons of a grouped code with the same code and level become
    one. Modelled as removing duplicate keys among the grouped reasons. -/
def dedup : List Reason → List Reason
  | [] => []
  | x :: xs => if x ∈ dedup xs then dedup xs else x :: dedup xs

theorem mem_dedup (x : Reason) (l : List Reason) : x ∈ dedup l ↔ x ∈ l := by
  induction l with
  | nil => simp [dedup]
  | cons y ys ih =>
    unfold dedup
    split
    · rename_i hy
      constructor
      · intro hx; exact List.mem_cons_of_mem _ (ih.mp hx)
      · intro hx
        cases hx with
        | head => exact hy
        | tail _ h => exact ih.mpr h
    · constructor
      · intro hx
        cases hx with
        | head => exact List.mem_cons_self ..
        | tail _ h => exact List.mem_cons_of_mem _ (ih.mp h)
      · intro hx
        cases hx with
        | head => exact List.mem_cons_self ..
        | tail _ h => exact List.mem_cons_of_mem _ (ih.mpr h)

def group (rs : List Reason) (grouped : Reason → Bool) : List Reason :=
  rs.filter (fun r => !grouped r) ++ dedup (rs.filter grouped)

theorem group_keeps_decision (rs : List Reason) (grouped : Reason → Bool) :
    decideR (group rs grouped) = decideR rs := by
  unfold decideR
  apply same_levels_same_decision
  · intro l hl
    obtain ⟨r, hr, rfl⟩ := List.mem_map.mp hl
    apply List.mem_map.mpr
    refine ⟨r, ?_, rfl⟩
    rcases List.mem_append.mp hr with h | h
    · exact (List.mem_filter.mp h).1
    · exact (List.mem_filter.mp ((mem_dedup _ _).mp h)).1
  · intro l hl
    obtain ⟨r, hr, rfl⟩ := List.mem_map.mp hl
    apply List.mem_map.mpr
    refine ⟨r, ?_, rfl⟩
    by_cases hg : grouped r = true
    · exact List.mem_append_right _ ((mem_dedup _ _).mpr (List.mem_filter.mpr ⟨hr, hg⟩))
    · exact List.mem_append_left _ (List.mem_filter.mpr ⟨hr, by simpa using hg⟩)

/-- `add_missing_cameras`: a configured camera without data blocks. -/
theorem missing_camera_forces_doNotUse (rs : List Reason) (missing : List Nat)
    (h : missing ≠ []) : decideR (rs ++ missing.map (fun c => (c, .block))) = .block := by
  obtain ⟨c, cs, rfl⟩ := List.exists_cons_of_ne_nil h
  apply block_reason_forces _ c
  exact List.mem_append_right _ (List.mem_cons_self ..)

/-- `add_validation`: earlier validation reasons (`isVal`) are replaced by new ones. A failed
    camera (a block among the new reasons) forces DO NOT USE, and the replacement can never
    improve on what the non-validation reasons already decide. -/
def withValidation (rs : List Reason) (isVal : Reason → Bool) (vs : List Reason) :
    List Reason :=
  rs.filter (fun r => !isVal r) ++ vs

theorem validation_failure_forces_doNotUse (rs vs : List Reason) (isVal : Reason → Bool)
    (k : Nat) (h : (k, Level.block) ∈ vs) :
    decideR (withValidation rs isVal vs) = .block :=
  block_reason_forces _ k (List.mem_append_right _ h)

theorem validation_keeps_other_reasons (rs vs : List Reason) (isVal : Reason → Bool) :
    (decideR (rs.filter (fun r => !isVal r))).rank ≤
      (decideR (withValidation rs isVal vs)).rank := by
  unfold decideR withValidation levels
  rw [List.map_append, show ∀ (a b : List Level), a ++ b = a ++ b from fun _ _ => rfl]
  cases decideLevel_mem ((rs.filter fun r => !isVal r).map Prod.snd) with
  | inl hi => rw [hi]; exact Nat.zero_le _
  | inr hm => exact rank_decideLevel_ge _ _ (List.mem_append_left _ hm)

/-! Axiom audit: every theorem above must depend on no axiom beyond Lean's standard ones. -/
#print axioms RigDecision.block_forces_doNotUse
#print axioms RigDecision.monotone_append
#print axioms RigDecision.proceed_iff
#print axioms RigDecision.same_levels_same_decision
#print axioms RigDecision.exitCode_injective
#print axioms RigDecision.residual_invariant
#print axioms RigDecision.reference_link_pins
#print axioms RigDecision.refusal_forces_doNotUse
#print axioms RigDecision.unlinked_forces_doNotUse
#print axioms RigDecision.suppression_never_improves
#print axioms RigDecision.group_keeps_decision
#print axioms RigDecision.missing_camera_forces_doNotUse
#print axioms RigDecision.validation_failure_forces_doNotUse
#print axioms RigDecision.validation_keeps_other_reasons

end RigDecision
