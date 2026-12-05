"""Real-data check that a partly mis-identified board reaches the rig decision (FR-RIG-018).

One camera of the MC-Calib sample (``calibration_images_0``: 58 images, 2592x1800 fisheye, 7x7
ChArUco, 0.1 m squares, Kannala-Brandt), calibrated as a one-camera rig the way Studio runs it.
Frame 44 decodes correctly with both detector settings, so the clean run proceeds. Swapping the
ids of 8 of its corners (what a mis-read marker does) leaves 8 gross corners, 0.4% of the
camera's corners: below the 2% share, and down-weighted by the robust solve, so the median does
not move. The decision must still name frame 44 instead of reporting that every check passed.

Dataset-gated: skipped when the sample is absent (``DSMSP_MCCALIB_DIR``, expecting
``calibration_images_0/*.png``).
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import pytest

from ds_msp.rig.calib_param import calibrate_from_config

pytestmark = [pytest.mark.realdata, pytest.mark.req("FR-CALIB-001", "FR-RIG-001", "FR-RIG-018")]

FRAME = 44


def _images() -> Path | None:
    env = os.environ.get("DSMSP_MCCALIB_DIR")
    root = Path(env) if env else Path(__file__).resolve().parents[2] / "2026_06_26_MC-Calib"
    d = root / "calibration_images_0"
    return d if d.is_dir() and any(d.glob("*.png")) else None


def _config(tmp: Path, images: Path, out: Path, keypoints: Path | None = None) -> str:
    lineup = tmp / "lineup"
    if not lineup.exists():
        lineup.mkdir()
        (lineup / "Cam_001").symlink_to(images, target_is_directory=True)
    lines = ["%YAML:1.0", "number_x_square: 7", "number_y_square: 7", "square_size: 0.1",
             "number_camera: 1", 'camera_models: [ "kb" ]', f'root_path: "{lineup}"',
             f'save_path: "{out}/"']
    if keypoints is not None:
        lines.append(f'keypoints_path: "{keypoints}"')
    path = out.with_suffix(".yml")
    path.write_text("\n".join(lines) + "\n")
    return str(path)


def _swap_ids(src: Path, dst: Path, frame: int, n: int) -> None:
    """Copy a ``detected_keypoints_data.yml`` with the last ``n`` corner ids of ``frame``
    reversed: the same pixels, labelled as other corners of the same board."""
    lines = src.read_text().split("\n")
    start = next(i for i, ln in enumerate(lines) if ln.strip() == "charuco_idxs:")
    entries = [i for i in range(start + 1, len(lines)) if lines[i].lstrip().startswith("- [")]
    assert frame + 1 < len(entries), "the swapped frame must not be the last entry"
    i0, i1 = entries[frame], entries[frame + 1]
    ids = [int(t) for t in re.findall(r"-?\d+", " ".join(lines[i0:i1]))]
    ids[-n:] = ids[-n:][::-1]
    indent = lines[i0][:len(lines[i0]) - len(lines[i0].lstrip())]
    lines[i0:i1] = [f"{indent}- [ " + ", ".join(map(str, ids)) + " ]"]
    dst.write_text("\n".join(lines))


@pytest.fixture(scope="module")
def clean(tmp_path_factory):
    images = _images()
    if images is None:
        pytest.skip("MC-Calib imagery not present (set DSMSP_MCCALIB_DIR)")
    tmp = tmp_path_factory.mktemp("gross_frames")
    out = tmp / "clean"
    out.mkdir()
    res = calibrate_from_config(_config(tmp, images, out), {"webviewer": False})
    return tmp, images, out, res


def _frame_record(res, frame):
    support = res["rig"].solver_report["frame_support"]
    return next(r for r in support if r["frame_id"] == frame)


def test_frame_44_decodes_and_fits_so_the_clean_run_proceeds(clean):
    _, _, _, res = clean
    rec = _frame_record(res, FRAME)
    assert rec["supported"] and rec["n_observed"] == 36
    assert rec["n_gross"] == 0 and rec["gross_by_cam"] == {}
    d = res["decision"]
    assert d["exit_code"] == 0, d["headline"]
    assert d["headline"] == "every check passed"


def test_a_partly_misidentified_frame_is_named_in_the_decision(clean):
    tmp, images, out_clean, _ = clean
    kp = tmp / "swapped_keypoints.yml"
    _swap_ids(out_clean / "detected_keypoints_data.yml", kp, FRAME, 8)
    out = tmp / "swapped"
    out.mkdir()
    res = calibrate_from_config(_config(tmp, images, out, kp), {"webviewer": False})
    rec = _frame_record(res, FRAME)
    assert rec["supported"]                    # 28 of 36 corners still fit: not a lost pose
    assert rec["n_gross"] >= 6
    d = res["decision"]
    assert d["exit_code"] == 2 and d["headline"] != "every check passed"
    named = [r for r in d["reasons"] if f"frame {FRAME} (" in r["what"]]
    assert named and named[0]["code"] == "camera_gross_corners" and named[0]["cams"] == [0]
    assert f"frame {FRAME}" in named[0]["fix"]
