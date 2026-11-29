import json
import numpy as np
import pytest
from ds_msp.rig.bridge_refusal import StrictBridgeRefusal
from ds_msp.rig.handeye import link_groups
from .test_bridge_graph_audit import T, poses, row

pytestmark = pytest.mark.req("FR-RIG-037")


def check(A, B, same=False):
    rows = [
        row(c, i, 0 if same else c, p) for c, seq in enumerate((A, B)) for i, p in enumerate(seq)
    ]
    with pytest.raises(StrictBridgeRefusal) as err:
        link_groups([[0], [1]], {0: np.eye(4), 1: np.eye(4)}, rows, bridge_graph="strict")
    d = err.value.diagnostic
    assert json.loads(json.dumps(d, allow_nan=False)) == d
    assert d["status"] == "refused" and d["extrinsic_error_measured"] is False
    return d, str(err.value)


def test_unobservable_axis_action_is_specific_but_not_a_clock_diagnosis():
    A = [T([0, 0, a], [0, 0, 2]) for a in np.linspace(-0.7, 0.7, 18)]
    X = T([0.1, 0.2, -0.3], [0.1, 0.2, -0.3])
    d, msg = check(A, [X @ p for p in A])
    assert d["codes"] == ["insufficient_excitation"] and "two well-separated axes" in msg
    ev = d["edges"][0]["refused_pairs"][0]
    assert ev["gate_metrics"]["excitation_threshold"] == 0.035
    assert ev["gate_metrics"]["translation_min_singular_per_motion"] < 1e-12


@pytest.mark.parametrize("bad, splits", [([2], {"validation"}), ([0, 2], {"fit", "validation"})])
def test_split_violations_have_measured_worst_frame_and_units(bad, splits):
    A = poses()
    X = T([0.1, 0.2, -0.3], [0.1, 0.2, -0.3])
    B = [X @ p for p in A]
    for i in bad:
        B[i] = B[i] @ T([0.16, 0.1, -0.21], [0.22, -0.13, 0.1])
    d, _ = check(A, B)
    assert d["codes"] == ["inconsistent_target_motion"]
    ev = d["edges"][0]["refused_pairs"][0]
    errors = ev["violations"]
    assert {e["split"] for e in errors} == splits
    assert all(e["worst_frame"] in ev[e["split"] + "_frames"] for e in errors)
    assert all(e["observed"] > e["limit"] > 0 for e in errors)
    assert {e["metric"] for e in errors} == {"rotation_rad", "translation_capture_units"}
    assert any(e["worst_frame"] == 2 for e in errors if e["split"] == "validation")
    assert ev["target_ids"] == [0, 1]


def test_insufficient_samples_not_confused_with_motion_or_sync_failure():
    A = poses()[:5]
    d, _ = check(A, A)
    assert d["codes"] == ["insufficient_shared_frames"]
    assert d["edges"][0]["refused_pairs"][0]["common_frames"] == 5


def test_include_only_cut_edges_in_disconnected_graph_report():
    A = poses()
    rows = [
        row(c, i, c, p)
        for c, r in enumerate((range(10), range(10), range(10, 20)))
        for i in r
        for p in [A[i]]
    ]
    with pytest.raises(StrictBridgeRefusal) as err:
        link_groups([[0], [1], [2]], {c: np.eye(4) for c in range(3)}, rows, bridge_graph="strict")
    d = err.value.diagnostic
    assert d["camera_groups_of_concern"] == [[2]] and len(d["edges"]) == 2
    assert all([2] in e["camera_groups"] for e in d["edges"])
    assert d["codes"] == ["no_shared_frames"]


def test_missing_trajectory_not_labeled_motion_or_timing():
    d, _ = check(poses(), [])
    assert d["codes"] == ["no_supported_target_pair"]
    assert not d["edges"][0]["refused_pairs"]


def test_cli_refusal_is_nonzero_without_traceback_or_outputs(capsys, monkeypatch):
    from ds_msp.rig import cli

    A = poses()[:5]

    def run():
        rows = [row(c, i, c, p) for c in (0, 1) for i, p in enumerate(A)]
        link_groups([[0], [1]], {0: np.eye(4), 1: np.eye(4)}, rows, bridge_graph="strict")

    monkeypatch.setattr(cli, "_main", run)
    with pytest.raises(SystemExit) as stop:
        cli.main()
    assert stop.value.code == 1
    stderr = capsys.readouterr().err
    assert "insufficient_shared_frames" in stderr and "six usable" in stderr


def test_nonfinite_residual_cannot_slip_through_comparison(monkeypatch):
    from ds_msp.rig import bridge_graph

    monkeypatch.setattr(bridge_graph, "_errors", lambda _a, _b: (float("nan"), 0.0))
    d, _ = check(poses(), poses())
    assert d["codes"] == ["nonfinite_motion_error"]
