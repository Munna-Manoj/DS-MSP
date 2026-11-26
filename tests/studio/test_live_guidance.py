"""Live-capture guidance math on synthetic views with a known lens (ADR-0038): image coverage,
the provisional lens, board tilt and distance, angle coverage, the audit-based stop criterion
and the next-pose hint."""
import numpy as np
import pytest

from ds_msp.detect.charuco import board_object_points
from ds_msp.studio.live import guidance as G
from tests.studio import _live_synth as syn

pytestmark = pytest.mark.req("FR-UI-031")
W, H = syn.SIZE
X = board_object_points(syn.SPEC)


def _views(poses=syn.POSES):
    return [G.View(f"{k:04d}.png", ids, uv) for k, (_T, ids, uv) in enumerate(syn.views(poses=poses))]


def test_grid_counts_corners_per_cell():
    rows, cols = G.grid_shape(W, H)
    assert (rows, cols) == (6, 8)
    uv = np.array([[1.0, 1.0], [2.0, 3.0], [639.0, 479.0]])
    c = G.cell_counts([uv], W, H)
    assert c[0, 0] == 2 and c[-1, -1] == 1 and c.sum() == 3
    assert G.new_cells(c, np.array([[1.0, 1.0], [639.0, 479.0], [638.0, 478.0]]), W, H) == 1


def test_motion_and_sharpness():
    ids = np.arange(10)
    uv = np.c_[np.arange(10) * 10.0, np.arange(10) * 5.0]
    assert G.motion(ids, uv, ids, uv + [3.0, 4.0]) == pytest.approx(5.0)
    assert G.motion(ids[:3], uv[:3], ids[:3], uv[:3]) is None
    rng = np.random.default_rng(0)
    sharp = (rng.random((100, 100)) > 0.5).astype(np.uint8) * 255
    import cv2
    blurred = cv2.GaussianBlur(sharp, (9, 9), 3)
    box = np.array([[5.0, 5.0], [95.0, 95.0], [5.0, 95.0], [95.0, 5.0]])
    assert G.sharpness(sharp, box) > 10 * G.sharpness(blurred, box)


@pytest.mark.parametrize("pose,nearer", [((0, 0, 0.45, 0, 35), "right"), ((0, 0, 0.45, 0, -35), "left"),
                                         ((0, 0, 0.45, 35, 0), "top"), ((0, 0, 0.45, -35, 0), "bottom"),
                                         ((0, 0, 0.45, 0, 5), None)])
def test_view_geometry_names_the_nearer_edge(pose, nearer):
    T = syn.board_pose(*pose)
    g = G.view_geometry(T, X)
    assert g["nearer"] == nearer
    assert g["tilt_deg"] == pytest.approx(abs(pose[3]) + abs(pose[4]), abs=0.5)
    assert g["distance"] == pytest.approx(0.45, rel=1e-6)
    # the nearer edge really is nearer: its corners have the smaller depth
    if nearer:
        Xc = X @ T[:3, :3].T + T[:3, 3]
        side = {"left": Xc[:, 0] < 0, "right": Xc[:, 0] > 0, "top": Xc[:, 1] < 0,
                "bottom": Xc[:, 1] > 0}[nearer]
        assert Xc[side, 2].mean() < Xc[~side, 2].mean()


@pytest.fixture(scope="module")
def full():
    views = _views()
    prov = G.fit_provisional(views, X, W, H, "kb")
    return views, prov


def test_provisional_lens_recovers_the_camera(full):
    views, prov = full
    assert prov is not None and prov.views >= len(views) - 1
    true = syn.camera()
    assert prov.model.fx == pytest.approx(true.fx, rel=0.02)
    assert prov.model.cx == pytest.approx(true.cx, abs=3.0)
    assert prov.median_px < 0.3
    # the provisional poses give back each view's true tilt direction
    for (T, _ids, _uv), v in zip(syn.views(), views):
        if v.name in prov.poses:
            assert G.view_geometry(prov.poses[v.name], X)["nearer"] == G.view_geometry(T, X)["nearer"]


def test_too_few_views_give_no_lens():
    assert G.fit_provisional(_views()[:3], X, W, H) is None


def test_full_capture_is_complete_by_the_audit_and_coverage(full):
    views, prov = full
    geo = {v.name: G.view_geometry(prov.poses[v.name], X) for v in views if v.name in prov.poses}
    audit = G.audit_views(prov, views, syn.SPEC, W, H)
    assert audit is not None and audit["n_weak"] == 0
    doc = G.summarize(views, W, H, prov, geo, audit)
    assert doc["ready"] is True, doc["checks"]
    assert doc["next"]["target"]["kind"] == "done"
    assert all(n > 0 for n in doc["poses"]["nearer"].values())
    assert doc["angle"]["periphery_frac"] >= G.PERIPHERY_MIN
    assert doc["angle"]["max_deg"] > 60
    assert doc["poses"]["distance_ratio"] > 2.0


def test_a_missing_tilt_direction_is_asked_for_and_blocks_completion():
    """Without any view whose left edge is nearer (relative to the line of sight), the hint asks
    for exactly that and capture is not complete."""
    keep = [p for p in syn.POSES if G.view_geometry(syn.board_pose(*p), X)["nearer"] != "left"]
    assert len(keep) < len(syn.POSES)
    views = _views(keep)
    prov = G.fit_provisional(views, X, W, H, "kb")
    assert prov is not None
    geo = {v.name: G.view_geometry(prov.poses[v.name], X) for v in views if v.name in prov.poses}
    doc = G.summarize(views, W, H, prov, geo, G.audit_views(prov, views, syn.SPEC, W, H))
    assert doc["ready"] is False
    assert doc["next"]["target"] == {"kind": "tilt", "nearer": "left"}
    assert "left edge is nearer" in doc["next"]["text"]
    assert {c["id"]: c["ok"] for c in doc["checks"]}["directions"] is False


def test_hints_before_a_lens_point_to_the_emptiest_region():
    doc = G.summarize([], W, H, None, {}, None)
    assert doc["next"]["target"] == {"kind": "region", "region": "middle"} and doc["ready"] is False
    centre = [v for v in _views() if v.name == "0000.png"]
    doc = G.summarize(centre, W, H, None, {}, None)
    assert doc["next"]["target"]["kind"] == "region" and doc["next"]["target"]["region"] != "middle"


def test_central_views_ask_for_the_image_edge():
    near_axis = [p for p in syn.POSES if abs(p[0]) <= 10 and abs(p[1]) <= 10]
    views = _views(near_axis)
    prov = G.fit_provisional(views, X, W, H, "kb")
    assert prov is not None
    geo = {v.name: G.view_geometry(prov.poses[v.name], X) for v in views if v.name in prov.poses}
    angle = G.angle_coverage(prov.model, [v.uv for v in views], W, H)
    full_angle = G.angle_coverage(prov.model, [v.uv for v in _views()], W, H)
    assert angle["periphery_frac"] < full_angle["periphery_frac"]
    doc = G.summarize(views, W, H, prov, geo, None)
    if angle["periphery_frac"] < G.PERIPHERY_MIN:
        assert doc["next"]["target"]["kind"] == "edge"
    else:
        assert doc["next"]["target"]["kind"] in ("tilt", "distance", "region")


def test_adds_coverage_and_duplicates(full):
    views, prov = full
    geo = {v.name: G.view_geometry(prov.poses[v.name], X) for v in views if v.name in prov.poses}
    assert G.adds_coverage(views[0].uv, None, [], {}, W, H, None) == ["first view"]
    again = G.adds_coverage(views[0].uv, geo[views[0].name], views, geo, W, H, prov)
    assert again == []
    assert G.near_duplicate(views[0].ids, views[0].uv + 0.5, views, W, H) == views[0].name
    first_two = views[:2]
    sub = {k: geo[k] for k in (v.name for v in first_two)}
    tilted = next(v for v in views if geo[v.name]["nearer"] == "left")
    why = G.adds_coverage(tilted.uv, geo[tilted.name], first_two, sub, W, H, prov)
    assert any("left edge" in r for r in why)
