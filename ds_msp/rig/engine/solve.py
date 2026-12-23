"""Solve stages: the steps of :func:`ds_msp.rig.calibrate.calibrate_rig`, one stage each.

Every BA pass is its own stage and is exactly one ``bundle.refine`` (or ``refine_groups``)
call, so a different solver replaces one pass without touching the others. The free target
refinement alternates structure and polish inside one stage.
"""

from __future__ import annotations

from .. import calibrate as _c
from .stage import register

#: Default solve order (the structure stage is chosen by ``structure_mode``; see `default`).
SOLVE_ORDER = (
    "index_observations",          # obs_by_cam, cam_ids, objects_by_id
    "front_end",                   # 1. per-camera lenses + per-view poses
    "extrinsic_init",              # 2. covisibility groups + hand-eye links
    "merge_objects",               # 2b. fuse never co-observed targets
    "pose_init",                   # 3. averaged object poses -> RigState
    "ba_object_poses",             # 4a. poses only
    "ba_group_extrinsics",         # 4b. per-group extrinsics
    "ba_global_joint",             # 4c. joint BA (+ unheld lenses)
    "pose_recovery",               # 4c4. resect unsupported frames
    "ba_after_pose_recovery",      # 4c4. joint BA when a frame was repaired
    "outlier_rejection",           # 4c5. drop observations past reproj_gate_px
    "ba_after_outlier_rejection",  # 4c5. joint BA without them
    # 4d. "structure_boards" (rigid, bend) or "structure_free" (free); none for "off"
    "final_pose_recovery",         # 4e. resect unsupported frames again
    "ba_final",                    # 4e. final joint BA when needed
    "solver_report",               # rig.solver_report (keep last)
)

register("index_observations")(_c._prepare_solve)
register("front_end")(_c._step_front_end)
register("extrinsic_init")(_c._step_extrinsic_init)
register("merge_objects")(_c._step_merge_objects)
register("pose_init")(_c._step_pose_init)
register("ba_object_poses")(_c._step_ba_object_poses)
register("ba_group_extrinsics")(_c._step_ba_group_extrinsics)
register("ba_global_joint")(_c._step_ba_global_joint)
register("pose_recovery")(_c._step_pose_recovery)
register("ba_after_pose_recovery")(_c._step_ba_after_pose_recovery)
register("outlier_rejection")(_c._step_outlier_rejection)
register("ba_after_outlier_rejection")(_c._step_ba_after_outlier_rejection)
register("structure_boards")(_c._step_structure_boards)
register("structure_free")(_c._step_structure_free)
register("final_pose_recovery")(_c._step_final_pose_recovery)
register("ba_final")(_c._step_ba_final)
register("solver_report")(_c._step_solver_report)
