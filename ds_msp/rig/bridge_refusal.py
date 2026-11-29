"""Read-only diagnosis of an already refused strict camera-group bridge."""
from __future__ import annotations

from math import isfinite


# These actions are conditional acquisition advice, not an inferred root cause.
_ACTION = {
    "insufficient_excitation": "Keep the two boards rigidly fixed relative to each other. Rotate the pair (or the whole rigid camera rig) about two well-separated axes, not just yaw, while both groups see their targets. Reserve new poses for validation.",
    "inconsistent_target_motion": "Inspect the flagged frames and board IDs. Verify the board-to-board mount independently; check lens parameters, board geometry, pose estimates and frame pairing. Capture additional independent static poses on the rigid fixture. This residual alone does not diagnose timing or camera pose error.",
    "no_shared_frames": "Record both groups observing their respective rigid targets at the same indexed poses; inspect frame associations before making a timing claim.",
    "insufficient_shared_frames": "Collect at least six usable common frame IDs for this gate, with diverse poses and independently held-out capture for evaluation. Six alone does not guarantee accuracy.",
    "ambiguous_target_pair_transforms": "Inspect target identities and rigid attachments: alternative target pairs give conflicting camera links. Verify the common fixture or add an independently measured shared reference.",
    "cycle_disagrees": "Inspect independently estimated links on this loop; confirm target IDs, frame conventions and rigid attachments. Reacquire a cross-link rather than dropping an inconvenient edge.",
    "invalid_range": "Check finite target poses, positive typical target distance and consistent length units before retrying.",
    "numerical_fit_failed": "Inspect the fitted poses and conditioning; acquire varied motion or add a surveyed reference. Do not use the failed numerical candidate.",
    "nonfinite_motion_error": "One or more pose residuals are nonfinite. Inspect pose matrices and units before retrying.",
    "no_supported_target_pair": "No usable bridge evidence was identified. Verify detections, target IDs, valid pose estimates and common frame IDs across groups.",
}


class StrictBridgeRefusal(ValueError):
    """Backward-compatible failure; diagnostic is JSON-ready, never a seed."""
    def __init__(self, message, diagnostic):
        self.diagnostic = diagnostic
        examples = []
        for edge in diagnostic["edges"]:
            for pair in edge["refused_pairs"]:
                for item in pair.get("violations", []):
                    examples.append(f"groups {edge['camera_groups']}, boards {pair['target_ids']}, "
                                    f"{item['split']} frame {item['worst_frame']}: "
                                    f"{item['metric']} {item['observed']:.4g} > {item['limit']:.4g}")
        # Keep a large multi-group CLI refusal readable; API exposes every violation.
        details = "; ".join(examples[:4])
        if len(examples) > 4:
            details += f"; and {len(examples) - 4} more"
        super().__init__(message + ". No strict bridge seed returned. " +
                         (details + ". " if details else "") + " ".join(diagnostic["actions"]))


def _ints(xs):
    return [int(x) for x in xs]


def _pair(record):
    code = record["reason"]
    out = {"code": code, "target_ids": [int(record["target_a"]), int(record["target_b"])],
           "common_frames": int(record["common_frames"])}
    if "fit_frames" in record:
        out["fit_frames"] = _ints(record["fit_frames"])
        out["validation_frames"] = _ints(record["validation_frames"])
    if code == "insufficient_excitation":
        out["gate_metrics"] = {k: record[k] for k in ("rotation_secondary_per_motion",
                                "translation_min_singular_per_motion", "excitation_threshold")}
    if code == "inconsistent_target_motion":
        limits = [record["rotation_limit_rad"], record["translation_limit"]]
        out["limits"] = {"rotation_rad": limits[0], "translation_capture_units": limits[1]}
        out["violations"] = []
        for split in ("fit", "validation"):
            for i, (name, observed, limit) in enumerate(zip(
                    ("rotation_rad", "translation_capture_units"),
                    record[split + "_max_error"], limits)):
                if isfinite(observed) and observed > limit:
                    out["violations"].append({"split": split, "metric": name,
                       "worst_frame": int(record[split + "_worst_frames"][i]),
                       "observed": observed, "limit": limit})
    return out


def refusal(message, group_ids, crossing, cycle=False):
    """Describe only edges across the disconnected cut (or the failed loop)."""
    edges = []
    codes = set()
    for record in crossing:
        reason = record["reason"]
        pairs = [_pair(q) for q in record["pairs"] if not q["accepted"]]
        if reason == "no_supported_target_pair" and pairs:
            codes.update(q["code"] for q in pairs)
        else:
            codes.add(reason)
        edges.append({"camera_groups": [_ints(g) for g in record["groups"]],
                      "code": reason, "refused_pairs": pairs})
    if cycle:
        codes.add("cycle_disagrees")
    codes = sorted(codes or {"no_supported_target_pair"})
    diagnostic = {"schema": "ds_msp.strict_bridge_refusal.v1", "status": "refused",
                  "stage": "strict_camera_group_initializer", "codes": codes,
                  "camera_groups_of_concern": [_ints(g) for g in group_ids],
                  "edges": edges, "actions": [_ACTION.get(k, _ACTION["no_supported_target_pair"])
                                              for k in codes],
                  "extrinsic_error_measured": False}
    return StrictBridgeRefusal(message, diagnostic)
