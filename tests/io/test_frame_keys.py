"""Tests for ds_msp.io.frame_keys: exact frame matching across cameras from file names alone."""

from __future__ import annotations

import json
import random

import pytest

from ds_msp.detect.charuco import _frame_id_from_name
from ds_msp.io.frame_keys import match_frames, photo_problem, plan_photos

pytestmark = pytest.mark.req("FR-IO-007")

NS = [4100 + i * 7 for i in range(5)]
HEX = ["aa01", "bb02", "cc03", "dd04", "ee05"]
SERIES_A = [f"shot_{n}_{h}.png" for n, h in zip(NS, HEX)]
SERIES_B = [f"shot_{n}_{h}_rgb.png" for n, h in zip(NS, HEX)]
SERIES_RAW = [f"shot_{n}_{h}_rgb_float.tiff" for n, h in zip(NS, HEX)]


def _check_regex(res, files_by_camera):
    """The regex, fed to the library's own frame reader, gives the key integer for every file."""
    assert res.regex is not None
    for cam, files in files_by_camera.items():
        ids = {}
        for f in files:
            ids[f] = _frame_id_from_name(f, res.regex)
        # raw integers keep the same order as the 0..N-1 ids
        order = sorted(files, key=lambda f: ids[f])
        assert [res.frame_of[cam][f] for f in order] == sorted(res.frame_of[cam].values())


def test_mixed_structure_refused_then_ok():
    res = match_frames({"cam_left": SERIES_A, "cam_right": SERIES_B + SERIES_RAW})
    assert not res.ok
    assert "cam_right" in res.reason and "2 kinds" in res.reason
    assert "5 like 'shot_4100_aa01_rgb.png'" in res.reason
    assert "_rgb_float.tiff" in res.reason and "'*.png'" in res.reason
    assert res.frame_of == {}

    files = {"cam_left": SERIES_A, "cam_right": SERIES_B}
    res = match_frames(files)
    assert res.ok, res.reason
    assert res.n_frames == 5 and res.shared_by_all == 5 and res.shared_by_2plus == 5
    assert "4100" in res.key
    for cam, names in files.items():
        assert [res.frame_of[cam][f] for f in names] == [0, 1, 2, 3, 4]
    assert res.unmatched == {}
    _check_regex(res, files)
    for cam, names in files.items():
        assert [_frame_id_from_name(f, res.regex) for f in names] == NS
    json.dumps(res.to_dict())


def test_mccalib_padding_differs_between_cameras():
    files = {"Cam_001": [f"{i:04d}.png" for i in range(1, 11)],
             "Cam_002": [f"{i}.png" for i in range(1, 11)]}
    res = match_frames(files)
    assert res.ok and res.n_frames == 10 and res.shared_by_all == 10
    assert res.frame_of["Cam_001"]["0003.png"] == res.frame_of["Cam_002"]["3.png"] == 2
    _check_regex(res, files)


def test_camera_prefix_in_name():
    files = {"left": [f"cam0_{i:06d}.png" for i in (123, 124, 130)],
             "right": [f"cam1_{i:06d}.png" for i in (123, 124, 130)]}
    res = match_frames(files)
    assert res.ok and res.n_frames == 3 and res.shared_by_all == 3
    assert res.frame_of["right"]["cam1_000130.png"] == 2
    _check_regex(res, files)
    assert _frame_id_from_name("cam1_000130.png", res.regex) == 130


def test_kalibr_nanosecond_names_identical():
    stamps = [1403636579763555584 + 50_000_000 * i for i in range(4)]
    files = {"cam0": [f"{t}.png" for t in stamps], "cam1": [f"{t}.png" for t in stamps]}
    res = match_frames(files)
    assert res.ok and res.n_frames == 4 and res.shared_by_all == 4
    _check_regex(res, files)
    assert _frame_id_from_name(f"{stamps[2]}.png", res.regex) == stamps[2]


def _clocked(offset):
    return [f"frame_{i:04d}_t{1700000000000 + i * 100 + offset}.png" for i in range(6)]


def test_per_camera_clock_ignored_when_index_shared():
    files = {"a": _clocked(3), "b": _clocked(7), "c": _clocked(11)}
    res = match_frames(files)
    assert res.ok and res.n_frames == 6 and res.shared_by_all == 6
    assert "'0000'" in res.key
    by_name = {c["name"]: c for c in res.candidates}
    assert by_name["varying[0]"]["matched"] == 18 and by_name["varying[1]"]["matched"] == 0
    _check_regex(res, files)


def test_coinciding_clocks_on_different_indices_refused():
    a, b = _clocked(3), _clocked(7)
    b[4] = f"frame_0004_t{1700000000000 + 2 * 100 + 3}.png"  # same clock as a's frame 2
    res = match_frames({"a": a, "b": b})
    assert not res.ok and res.frame_of == {}
    assert res.reason.startswith("The 1st and 2nd changing parts of the names pair different")
    assert "frame_0002_t1700000000203.png" in res.reason
    assert "frame_0004_t1700000000203.png" in res.reason
    conflict = [c for c in res.candidates if c.get("conflicts")]
    assert [c["name"] for c in conflict] == ["varying[1]"]


def test_duplicate_key_in_a_camera_invalidates_candidate():
    a = ["shot_1_x.png", "shot_2_x.png", "shot_2_y.png"]
    res = match_frames({"a": a, "b": ["shot_1_x.png", "shot_2_x.png", "shot_3_x.png"]})
    first = next(c for c in res.candidates if c["name"] == "varying[0]")
    assert not first["valid"]
    assert "'shot_2_x.png' and 'shot_2_y.png'" in first["why_invalid"]
    assert not res.ok


def test_no_separator_letters_digits():
    files = {"a": [f"img{i}.jpg" for i in (7, 8, 10)], "b": [f"img{i}.jpg" for i in (7, 8, 10)]}
    res = match_frames(files)
    assert res.ok and res.n_frames == 3
    assert res.frame_of["a"]["img10.jpg"] == 2
    _check_regex(res, files)


def test_hex_word_is_not_split():
    files = {"a": ["x_ab12_1.png", "x_9f00_2.png"], "b": ["x_cd34_1.png", "x_ef56_2.png"]}
    res = match_frames(files)
    assert res.ok and res.n_frames == 2 and "the 2nd changing part" in res.key
    # the hex stays one changing part (no letter/digit split), and it pairs nothing
    by_name = {c["name"]: c for c in res.candidates}
    assert by_name["varying[0]"]["matched"] == 0 and by_name["varying[1]"]["matched"] == 4
    assert "varying[2]" not in by_name


def test_camera_with_one_file_reported_not_fatal():
    files = {"a": ["1.png", "2.png", "3.png"], "b": ["1.png", "2.png", "3.png"], "c": ["2.png"]}
    res = match_frames(files)
    assert res.ok
    assert res.unmatched == {"c": ["2.png"]}
    assert "c" not in res.frame_of and "fewer than 2 photos" in res.reason
    assert res.shared_by_all == 3


def test_only_one_usable_camera_refused():
    res = match_frames({"a": ["1.png", "2.png"], "b": ["1.png"]})
    assert not res.ok and "nothing to match" in res.reason


def test_no_shared_key_refused():
    res = match_frames({"a": ["a_1.png", "a_2.png"], "b": ["b_101.png", "b_102.png"]})
    assert not res.ok and "No part of the names is shared" in res.reason
    assert res.frame_of == {}


def test_partial_overlap():
    files = {"a": [f"{i:03d}.png" for i in range(10)],
             "b": [f"{i:03d}.png" for i in range(10)],
             "c": [f"{i:03d}.png" for i in range(3, 8)],
             "d": [f"{i:03d}.png" for i in (8, 9, 20)]}
    res = match_frames(files)
    assert res.ok and res.n_frames == 11
    assert res.shared_by_all == 0
    assert res.shared_by_2plus == 10
    assert res.unmatched == {"d": ["020.png"]}
    assert res.frame_of["d"]["020.png"] == 10
    assert "1 photo(s) have no partner" in res.reason
    files.pop("d")
    res = match_frames(files)
    assert res.shared_by_all == 5 and res.shared_by_2plus == 10 and res.unmatched == {}


def test_deterministic_under_shuffle():
    a, b = _clocked(3), _clocked(7)
    b[4] = f"frame_0004_t{1700000000000 + 2 * 100 + 3}.png"
    for files in ({"left": SERIES_A, "right": SERIES_B + ["shot_1_ff99_rgb.png"]},
                  {"a": a, "b": b}):
        ref = json.dumps(match_frames(files).to_dict(), sort_keys=False)
        ref_frames = match_frames(files).frame_of
        rng = random.Random(0)
        for _ in range(5):
            items = list(files.items())
            rng.shuffle(items)
            shuffled = {k: rng.sample(v, len(v)) for k, v in items}
            res = match_frames(shuffled)
            assert json.dumps(res.to_dict(), sort_keys=False) == ref
            assert res.frame_of == ref_frames
            assert list(res.frame_of) == list(ref_frames)


def test_paths_with_directories():
    files = {"front": [f"/data/rig/front/{i:04d}.png" for i in range(3)],
             "rear": [f"rig/rear/{i}.png" for i in range(3)]}
    res = match_frames(files)
    assert res.ok and res.frame_of["rear"]["rig/rear/2.png"] == 2
    _check_regex(res, files)


def test_regex_matches_library_reader_across_prefixes():
    files = {"a": [f"left_{i:04d}.png" for i in range(4)],
             "b": [f"{i}.png" for i in range(4)],
             "c": [f"rightcam_{i:02d}_x.png" for i in range(4)]}
    res = match_frames(files)
    assert res.ok and res.regex is not None
    for cam, names in files.items():
        for f in names:
            assert _frame_id_from_name(f, res.regex) == int(f.split("/")[-1].strip(
                "abcdefghijklmnopqrstuvwxyz_.").split("_")[0])


def test_to_dict_caps_unmatched_list():
    files = {"a": [f"{i}.png" for i in range(30)], "b": ["0.png", "1.png"]}
    out = match_frames(files).to_dict()
    assert out["unmatched"]["a"]["count"] == 28 and len(out["unmatched"]["a"]["files"]) == 10
    assert out["frames_per_camera"] == {"a": 30, "b": 2}


def test_text_key_gets_ids_but_no_regex():
    files = {"a": ["shot_alpha.png", "shot_Beta.png"], "b": ["take_ALPHA.png", "take_beta.png"]}
    res = match_frames(files)
    assert res.ok and res.n_frames == 2 and res.regex is None
    assert res.frame_of == {"a": {"shot_Beta.png": 1, "shot_alpha.png": 0},
                            "b": {"take_ALPHA.png": 0, "take_beta.png": 1}}


# --- names with several numbers (the old trailing-number rule misreads these) ----------------

def test_constant_exposure_number_is_not_the_key():
    files = {"a": [f"frame{i}_exp30.png" for i in (11, 12, 13)],
             "b": [f"frame{i}_exp45.png" for i in (11, 12, 13)]}
    res = match_frames(files)
    assert res.ok and res.n_frames == 3
    assert res.frame_of["a"]["frame12_exp30.png"] == res.frame_of["b"]["frame12_exp45.png"] == 1
    _check_regex(res, files)
    assert _frame_id_from_name("frame12_exp30.png", res.regex) == 12


def _dated(stamps):
    return [f"IMG_{d}_{t}.jpg" for d, t in stamps]


def test_date_and_time_both_changing_use_both():
    stamps = [("20240101", "120000"), ("20240101", "120500"), ("20240102", "090000")]
    res = match_frames({"a": _dated(stamps), "b": _dated(stamps)})
    assert res.ok and res.n_frames == 3
    assert res.key.startswith("all changing parts together")
    assert res.regex is None


def test_same_time_on_different_days_is_refused():
    a = _dated([("20240101", "120000"), ("20240101", "120500"), ("20240102", "090000")])
    b = _dated([("20240102", "120000"), ("20240101", "120500"), ("20240102", "090000")])
    res = match_frames({"a": a, "b": b})
    assert not res.ok and res.frame_of == {}
    assert "IMG_20240101_120000.jpg" in res.reason and "IMG_20240102_120000.jpg" in res.reason
    assert "differ in" in res.reason


# --- plan_photos: choosing the photos in a mixed folder ---------------------------------------

def _rig(raw=True):
    """Two plain cameras and two depth cameras whose folders also hold raw float TIFFs."""
    files = {"color_1": SERIES_A, "color_2": SERIES_A,
             "depth_a": SERIES_B + (SERIES_RAW if raw else []),
             "depth_b": SERIES_B + (SERIES_RAW if raw else [])}
    return {c: [f"/cap/{c}/{f}" for f in v] for c, v in files.items()}


def _fake_readable(path):
    return "32-bit float image (depth or raw data), not a camera photo" \
        if path.endswith(".tiff") else None


def test_plan_sets_aside_unreadable_kind():
    plan = plan_photos(_rig(), readable=_fake_readable)
    assert plan.ok and plan.question is None
    assert {c: len(f) for c, f in plan.chosen.items()} == {c: 5 for c in _rig()}
    assert all(f.endswith("_rgb.png") for f in plan.chosen["depth_a"])
    (entry,) = plan.set_aside["depth_a"]
    assert entry["kind"] == "shot_*_*_rgb_float.tiff" and entry["count"] == 5
    assert entry["why"].startswith("32-bit float") and len(entry["examples"]) == 3
    assert "depth_a: using 5 'shot_*_*_rgb.png' photos; set aside 5 " in plan.reason
    assert plan.match is not None and plan.match.ok and plan.match.shared_by_all == 5
    json.dumps(plan.to_dict())


def test_plan_asks_when_two_kinds_pair_then_choice_resolves():
    plan = plan_photos(_rig())
    assert not plan.ok and plan.match is None
    asked = plan.question["cameras"]
    assert [q["camera"] for q in asked] == ["depth_a", "depth_b"]
    opts = asked[0]["options"]
    assert [(o["kind"], o["count"], o["pairs_with"]) for o in opts] == [
        ("shot_*_*_rgb.png", 5, 5), ("shot_*_*_rgb_float.tiff", 5, 5)]
    assert opts[0]["example"] == SERIES_B[0]
    assert "choose=" in plan.reason
    plan = plan_photos(_rig(), choose={"depth_a": "shot_*_*_rgb.png",
                                       "depth_b": SERIES_B[2]})
    assert plan.ok and plan.match.ok
    assert plan.set_aside["depth_b"][0]["why"].startswith("not chosen")
    with pytest.raises(ValueError, match="matches none of its kinds"):
        plan_photos(_rig(), choose={"depth_a": "*.jpg"})
    with pytest.raises(ValueError, match="unknown camera"):
        plan_photos(_rig(), choose={"nope": "x"})


def test_plan_sets_aside_other_file_types():
    files = _rig(raw=False)
    files["color_1"] = files["color_1"] + ["/cap/color_1/notes.txt", "/cap/color_1/meta.json",
                                           "/cap/color_1/README"]
    plan = plan_photos(files)
    assert plan.ok and plan.match.ok
    kinds = {e["kind"]: e["why"] for e in plan.set_aside["color_1"]}
    assert kinds == {"*.json": "not a photo type the calibration reads (.json)",
                     "*.txt": "not a photo type the calibration reads (.txt)",
                     "(no extension)": "not a photo type the calibration reads (no extension)"}


def test_plan_camera_with_only_unreadable_files_left_out():
    files = _rig(raw=False)
    files["depth_only"] = [f"/cap/depth_only/{f}" for f in SERIES_RAW]
    plan = plan_photos(files, readable=_fake_readable)
    assert plan.ok and plan.chosen["depth_only"] == []
    assert "depth_only: no usable photos, so it is left out" in plan.reason
    assert plan.match.ok and "depth_only" not in plan.match.frame_of
    assert plan.match.shared_by_all == 5


def test_plan_resolves_by_pairing_in_rounds():
    files = {"a": [f"cam_{i}.png" for i in range(5)],
             "b": [f"cam_{i}.png" for i in range(10)] + [f"dbg_{i}.png" for i in range(50, 55)],
             "c": [f"cam_{i}.png" for i in range(5, 10)] + [f"dbg_{i}.png" for i in range(60, 65)]}
    plan = plan_photos(files)
    assert plan.ok, plan.reason
    assert plan.chosen["c"] == sorted(f"cam_{i}.png" for i in range(5, 10))
    assert plan.set_aside["b"][0]["kind"] == "dbg_*.png"
    assert "shares no frame with the other cameras" in plan.set_aside["c"][0]["why"]
    assert plan.match.n_frames == 10 and plan.match.shared_by_2plus == 10


def test_plan_deterministic_under_shuffle():
    files = _rig()
    files["color_1"] = files["color_1"] + ["/cap/color_1/notes.txt"]
    for readable in (None, _fake_readable):
        ref = json.dumps(plan_photos(files, readable=readable).to_dict())
        rng = random.Random(1)
        for _ in range(5):
            items = list(files.items())
            rng.shuffle(items)
            shuffled = {k: rng.sample(v, len(v)) for k, v in items}
            assert json.dumps(plan_photos(shuffled, readable=readable).to_dict()) == ref


def test_photo_problem_reads_real_files(tmp_path):
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    png, tif8, tif32, junk = (tmp_path / n for n in ("a.png", "b.tiff", "c.tiff", "d.png"))
    cv2.imwrite(str(png), np.zeros((4, 6, 3), np.uint8))
    cv2.imwrite(str(tif8), np.zeros((4, 6), np.uint8))
    cv2.imwrite(str(tif32), np.zeros((4, 6), np.float32))
    junk.write_bytes(b"not an image")
    assert photo_problem(str(png)) is None
    assert photo_problem(str(tif8)) is None
    assert photo_problem(str(tif32)) == \
        "32-bit float image (depth or raw data), not a camera photo"
    assert "could not be read" in photo_problem(str(junk))
    assert "could not be read" in photo_problem(str(tmp_path / "missing.tiff"))


def test_choose_by_extension_only_when_it_names_one_kind():
    files = {"a": ["0001.png", "0002.png", "0001.jpg", "0002.jpg"],
             "b": ["0001.png", "0002.png", "0001.jpg", "0002.jpg"]}
    plan = plan_photos(files, readable=lambda p: None, choose={"a": "png", "b": ".png"})
    assert plan.ok and all(p.endswith(".png") for c in plan.chosen.values() for p in c)
    two = {"a": ["0001.png", "0002.png", "d_0001.png", "d_0002.png"], "b": ["0001.png", "0002.png"]}
    plain = plan_photos(two, readable=lambda p: None)
    if not plain.ok:                               # two png kinds: an extension cannot choose
        with pytest.raises(ValueError):
            plan_photos(two, readable=lambda p: None, choose={"a": "png"})
