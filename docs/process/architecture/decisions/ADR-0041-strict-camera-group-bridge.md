# ADR-0041 — Opt-in strict bridge between non-overlapping camera groups

- **Status:** Accepted (recorded 2026-11-29)
- **Relates to:** ADR-0011, ADR-0016, FR-RIG-017, FR-RIG-021, FR-RIG-037, NFR-NUM-012

## Context

A rig whose cameras never see the same board in one frame splits into camera groups. The
groups are joined by hand-eye linking of the target trajectories (`rig/handeye.py`,
`link_groups`), and rigidly linked boards are fused (`rig/merge.py`, ADR-0011). The joint
bundle adjustment then starts from that seed.

The tests in `tests/rig/test_bridge_graph_audit.py` show three ways the default linking returns
a seed that the data do not support, on known-truth synthetic data:
- groups are linked only to the base group, so a group reachable only through another
  non-reference group stays at the identity (more than 0.5 m from the truth), with a warning;
- motions that share one rotation axis leave the hand-eye translation along that axis free,
  and the link is still reported as `linked`;
- when two rigidly fixed boards are seen in the same frames, the seed depends on the order of
  the observations.

The bundle adjustment can also drop observations (robust weights, pruning) until the retained
data no longer connect a camera to the reference, while the export still happens.

## Decision

1. **An opt-in mode, `bridge_graph="strict"`** on `calibrate_rig`, `calibrate_scenario`,
   `calibrate_from_config` and `ds-msp-calibrate-rig --bridge-graph strict`. The default,
   `legacy`, is unchanged.
2. **Validated edges only** (`rig/bridge_graph.py`). Between two groups:
   - the same target seen by both gives a direct link;
   - different targets give a link only if the relative motions excite two rotation axes and
     the translation (the smallest singular values must reach 0.035), and if one fixed
     target-pair transform explains both the fitting frames and every third shared frame held
     out of the fit, within 0.035 rad and 0.5% of the typical target range;
   - at least six shared frames are needed;
   - alternative target pairs that give conflicting links make the edge ambiguous and refused.
3. **Transitive paths.** Groups are joined along the cheapest validated path from the
   reference (same-target edges first, then the larger held-out support), and every edge is
   re-checked against the joined result, so a disagreeing loop is refused.
4. **Board merges only from validated fixed pairs** (`strict_target_transforms`): pairs that
   move independently stay separate objects.
5. **Refusals explain themselves** (`rig/bridge_refusal.py`). `StrictBridgeRefusal`, a
   `ValueError`, carries a JSON diagnostic (`ds_msp.strict_bridge_refusal.v1`): the groups on
   the cut, the board IDs, the reason codes, the worst frame per metric and split, and capture
   actions. It contains no candidate transform.
6. **After the bundle adjustment** (`rig/pipeline.py`): the retained observations with at
   least four valid corners must still connect every camera to the reference, the final solve
   must have converged, and the observability audit (ADR-0016) must report no weak direction;
   otherwise the run is refused and nothing is exported. Strict runs need a new output
   directory, so a refusal never overwrites earlier results.

## Consequences

- A user who wants a refusal instead of a weak seed can ask for it; existing runs and outputs
  are unchanged.
- **Measured limit.** On the real two-camera non-overlapping rig of FR-RIG-017 (each camera sees
  a different face of a double-sided ChArUco target, 33 shared frames), the default mode
  calibrates to the reference (baseline 1.193 m, rotation 178.59°, measured 2026-11-29). The
  strict mode refuses it: excitation passes (0.30), rotation residuals pass (max 1.63° against
  2.0°), but the translation residuals (median 2.5 mm, 90th percentile 4.5 mm, max 8.2 mm) exceed
  the fixed 3.2 mm limit on a third of the frames. The limits are fixed policy, not derived
  from the pose noise of the capture. Making the translation limit follow the measured
  per-frame pose uncertainty, validated on real accepted and deliberately broken bridges, is
  the open follow-up. `tests/realdata/test_rig_two_camera.py` records the current refusal.
- The checks assume synchronized frames and one length unit across targets; a shared frame
  number is not evidence of synchronization.
- The checks are rejection rules. Passing them is not an accuracy certificate, and a residual
  in a board pose is not an error in a camera extrinsic.
