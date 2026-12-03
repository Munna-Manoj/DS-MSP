# Formal proofs

`RigDecision.lean` machine-checks two abstract models behind rig calibration. It does not
verify the Python code itself.

- **The decision combinator** (`decision.decide_level`): the decision is the worst reason
  level, so adding a reason never improves it; one blocking reason forces DO NOT USE (exit 3);
  exit 0 holds exactly when every reason is informational; exit codes are distinct and never 1;
  and two reason lists with the same set of levels decide the same.
- **How reasons are assembled** (reasons modelled by key and level): a fired refusing gate
  always gives DO NOT USE (`refusal_forces_doNotUse`); a camera with no link to the reference
  gives DO NOT USE, and dropping the reasons that are its consequences never improves the
  decision (`unlinked_forces_doNotUse`, `suppression_never_improves`); grouping reasons of the
  same code and level never changes the decision (`group_keeps_decision`); a configured camera
  without data gives DO NOT USE (`missing_camera_forces_doNotUse`); a failed validation gives
  DO NOT USE and replacing validation reasons never improves on the other reasons
  (`validation_failure_forces_doNotUse`, `validation_keeps_other_reasons`).
  The thresholds that decide each reason's level (fit, coverage, uncertainty, statistical
  tests) are outside the model; they are covered by `tests/rig/test_decision.py` and
  `tests/rig/test_validation_size.py`.
- **The disconnected-camera rule** (`audit.camera_components`): moving every camera pose of a
  camera group by `S⁻¹` and every object pose it sees by `S` leaves every residual unchanged (a
  6-parameter freedom per group, for `S` in SE(3)), and one observation shared with the
  reference camera pins `S` to the identity. Stated for any group; the count of 6 directions
  per component is not formalised.

It uses Lean 4 core only (no Mathlib). Check it with:

```bash
lean formal/RigDecision.lean
```

Lean 4.32.0 reports no errors and no `sorry`. `#print axioms` lists only Lean's standard
axioms (`propext`, `Quot.sound`) and none for the invariance theorems.
