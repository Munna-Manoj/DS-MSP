"""Check the exercises against their recorded measurements."""

import json
import re
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
FIELD = ROOT / "docs/assets/field"


@pytest.mark.req("NFR-DOCS-001")
def test_navigation_exercises():
    nav = (ROOT / "mkdocs.yml").read_text().split("\nnav:\n")[-1]
    pages = re.findall(r"^\s*- .+?: (\S+\.md)$", nav, re.M)
    assert pages
    for page in pages:
        text = (ROOT / "docs" / page).read_text()
        lead = re.split(r"^# .+?$", text, maxsplit=1, flags=re.M)[1].strip().split("\n\n")[0]
        opening = lead.lstrip("*_ ")
        assert not re.match(
            r"(this|that|these|those|it|use this page|use this reference)\b", opening, re.I
        ), page
        assert not re.search(r"[`$]|\\\(|\\\[", lead), page
        assert text.count('class="field-guide"') == text.count('data-field="'), page
        for guide in re.findall(r'<details class="field-guide".*?</details>', text, re.S):
            assert re.search(r"<summary>[^<]+</summary>\s+[^<\s]", guide), page
            assert guide.count('data-field="') == 1, page
        assert ".gif)" not in text, page


@pytest.mark.req("NFR-DOCS-002")
def test_fisheye_comparison():
    """Distances in the two enlarged views are radial gaps in original image pixels."""
    view = json.loads((FIELD.parent / "fisheye/view.json").read_text())
    pixels = np.asarray(view["uv"])
    for index, expected in [(1, [5.5, 4.8]), (2, [-14.5, -15.0]), (3, [-12.1, -12.6])]:
        model = view["models"][index]
        matrix = np.asarray(model["K"])
        assert matrix[0, 1] == 0
        delta = pixels - matrix[:2, 2]
        radius = np.linalg.norm(delta / matrix.diagonal()[:2], axis=1)
        gap = np.linalg.norm(delta, axis=1) * (1 - model["peak"] / radius)
        np.testing.assert_allclose(gap[[27, 43]].round(1), expected)
        assert np.flatnonzero(gap > 0).tolist() == model["bad"]
    chapter = (ROOT / "docs/learn/opencv_fisheye_calibration.md").read_text()
    assert all(label in chapter for label in ("5.5 pixels outside", "14.5 pixels inside", "12.1 pixels inside"))


@pytest.mark.req("NFR-DOCS-001")
def test_grid_observations_and_pose():
    grid = json.loads((FIELD / "grid.json").read_text())
    expected = {316: (2, 25, 1.53736), 158: (12, 36, 0.91621), 276: (0, 36, 0.86947)}
    assert {f["frame"] for f in grid["frames"]} == set(expected)
    for frame in grid["frames"]:
        native, combined, gap = expected[frame["frame"]]
        left, right = frame["views"]
        assert len(set(left["native"]).intersection(right["native"])) == native
        assert len(set(left["ids"]).intersection(right["ids"])) == combined
        for index, view in enumerate(frame["views"]):
            assert (FIELD / f"{frame['frame']}-cam{index}.png").is_file()
            assert len(view["uv"]) == len(view["predicted"]) == 4 * len(view["ids"])
            assert np.linalg.det(np.array(view["pose"])[:, :3]) == pytest.approx(1)
        origin = np.append(np.array(left["pose"])[:, 3], 1)
        delta = (grid["transform"] @ origin)[:3] - np.array(right["pose"])[:, 3]
        assert 1000 * np.linalg.norm(delta) == pytest.approx(gap, abs=1e-5)


@pytest.mark.req("NFR-DOCS-001")
def test_motion_reference_and_matches():
    frames = json.loads((FIELD / "room.json").read_text())
    np.testing.assert_allclose(frames[0]["pose"], np.eye(4))
    assert len(frames) == 32
    assert np.all(np.diff([int(f["stamp"]) for f in frames]) > 0)
    for i, frame in enumerate(frames):
        assert (FIELD / f"room-{i}.jpg").is_file()
        matches = np.asarray(frame["matches"])
        assert np.all(np.diff(matches[:, 4]) >= 0)
        assert np.all((matches[:, :4] >= 0) & (matches[:, :4] < 512))


@pytest.mark.req("NFR-DOCS-001")
def test_unmodified_corner_medians():
    photo = json.loads((FIELD.parent / "optics.json").read_text())["photos"][0]
    trials = json.loads((FIELD / "loss.json").read_text())
    trial = next(row for row in trials if row["offset"] == 20)
    observed = np.array(photo["keypoints_2d"])[1:]
    for loss, expected in (("linear", 0.955), ("huber", 0.322), ("cauchy", 0.285)):
        errors = np.linalg.norm(trial[loss][1:] - observed, axis=1)
        assert np.median(errors) == pytest.approx(expected, abs=0.0005)


@pytest.mark.req("NFR-DOCS-001")
@pytest.mark.parametrize(
    ("start", "distance", "offset", "survivors"), [(160, 3.96, 0.15, 6), (380, 3.09, 1.25, 0)]
)
def test_vo_clips(start, distance, offset, survivors):
    clip = json.loads((FIELD / f"clip-{start}.json").read_text())
    frames = clip["frames"]
    assert len(frames) == 81
    assert 0 < (FIELD / f"clip-{start}.jpg").stat().st_size <= 1024**2
    stamps = np.array([int(f["stamp"]) for f in frames])
    np.testing.assert_allclose(np.diff(stamps) * 1e-9, 0.05, atol=0.002)
    basis = np.asarray(clip["basis"])
    np.testing.assert_allclose(basis.T @ basis, np.eye(3), atol=1e-6)
    poses = np.array([f["pose"] for f in frames])
    np.testing.assert_allclose(poses[0], np.eye(4))
    np.testing.assert_allclose(np.linalg.det(poses[:, :3, :3]), 1, atol=1e-6)
    centers = poses[:, :3, 3] @ basis.T
    steps = np.linalg.norm(np.diff(centers, axis=0), axis=1)
    assert steps.sum() == pytest.approx(distance, abs=0.005)
    assert np.linalg.norm(centers[-1]) == pytest.approx(offset, abs=0.005)
    for a, b in zip(frames, frames[1:]):
        assert b["tracks"].keys() <= a["tracks"].keys()
        assert all(0 <= x < 512 for pt in a["tracks"].values() for x in pt)
    assert len(frames[-1]["tracks"]) == survivors


@pytest.mark.req("NFR-DOCS-001")
def test_opencv_lens_update_replay():
    """The recorded update has no forward inverse for exactly two view-21 points."""
    import runpy

    pytest.importorskip("cv2")
    folder = FIELD.parent / "fisheye"
    exercise = runpy.run_path(str(folder / "replay.py"))
    size, K, D, points, pixels = exercise["read"]()
    assert len(points) == 55 and sum(u.shape[1] for u in pixels) == 7304
    view = json.loads((folder / "view.json").read_text())
    np.testing.assert_allclose(view["uv"], pixels[21][0])
    np.testing.assert_allclose(view["points"], points[21][0])
    for j, model in enumerate(view["models"]):
        r, t, peak, _ = exercise["curve"](np.array(model["K"]), np.array(model["D"]), pixels[21][0])
        np.testing.assert_allclose(r, model["radius"])
        assert peak == pytest.approx(model["peak"])
        assert np.flatnonzero(r > peak).tolist() == model["bad"] == ([27, 43] if j == 1 else [])
        if j == 1:
            assert np.degrees(t) == pytest.approx(79.66, abs=0.005)
    rms, _, _, rv, tv = exercise["solve"](size, points, pixels, 100, K, D)
    assert rms == pytest.approx(view["rms"], abs=1e-5)
    pose = np.column_stack([exercise["cv"].Rodrigues(rv[21])[0], tv[21]])
    np.testing.assert_allclose(pose, view["pose"], atol=1e-5)


@pytest.mark.req("NFR-DOCS-001")
def test_opencv_only_staged_validation():
    """Withhold whole photographs from calibration and whole tags from validation poses."""
    import runpy

    pytest.importorskip("cv2")
    folder = FIELD.parent / "fisheye"
    example = runpy.run_path(str(folder / "staged.py"))
    size, train, validation = example["load"]()
    assert len(validation[0]) == 54
    assert sum(v.shape[1] for v in validation[0]) == 7160
    fit = example["fit"]
    first = fit(size, train, order=1)
    np.testing.assert_allclose(first[2].ravel()[1:], 0)
    view = json.loads((folder / "view.json").read_text())
    for free, index, train_rms, test_rms in (
        (False, 3, 0.5928645, 0.567904),
        (True, 4, 0.5923576, 0.567401),
    ):
        final = fit(size, train, initial=first[1:], free_skew=free)
        assert final[0] == pytest.approx(train_rms, abs=1e-5)
        np.testing.assert_allclose(final[1], view["models"][index]["K"], atol=1e-4)
        count, rms, *_ = example["score"](final, validation)
        assert count == 3548
        assert rms == pytest.approx(test_rms, abs=1e-4)

@pytest.mark.req("NFR-DOCS-001")
def test_fisheye_restart(capsys):
    """An eliminated pose failure does not imply a successful full restart."""
    import runpy

    cv = pytest.importorskip("cv2")
    if not cv.__version__.startswith("4.11."):
        pytest.skip("The failed trial lens is specific to OpenCV 4.11")
    replay = runpy.run_path(str(FIELD.parent / "fisheye/replay.py"))
    replay["main"]()
    result = capsys.readouterr().out
    assert "valid only single-view pose RMS 1.865" in result
    assert "drop last two CALIB_CHECK_COND" in result
    assert "new failures in original numbering [15 24 26]" in result
    assert "full restart CALIB_CHECK_COND - Ill-conditioned matrix for input array 21" in result
