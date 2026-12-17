"""Capture-derived IDs survive export and diagnostics without narrowing or rounding."""
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from ds_msp.data.observations import ObjectObs
from ds_msp.detect.charuco import BoardSpec, single_board_object
from ds_msp.io.mccalib import (
    _load_detections, _write_int_seq, save_mccalib_detected_keypoints,
    save_mccalib_reprojection_error,
)
from ds_msp.models.radtan import RadTanModel
from ds_msp.rig.diagnostics import corner_residuals

pytestmark = pytest.mark.req("FR-IO-004", "FR-RIG-031")
FRAMES = [0, 1, 2**31 - 1, 2**31, 2**40 + 123, 2**40 + 124, 2**53]


def make_observations(tmp_path, frames):
    obj = single_board_object(BoardSpec(5, 5, .12, .09, .12))
    camera = RadTanModel(fx=900, fy=900, cx=840, cy=600)
    pose = np.eye(4)
    pose[2, 3] = 3.
    pixels, _ = camera.project(obj.pts_3d + [0, 0, 3])
    obs = [ObjectObs(cam_id=0, frame_id=fr, object_id=0,
                     point_rows=np.arange(len(pixels)), pts_2d=pixels.copy(),
                     image_path=str(tmp_path / f"capture_{fr}.png")) for fr in frames]
    rig = SimpleNamespace(cameras={0: camera}, objects={0: obj}, T_c_g={0: np.eye(4)},
                          object_poses={(0, fr): pose for fr in frames})
    return rig, obj, obs


@pytest.mark.parametrize("frames,dtype", [(FRAMES, np.float64), (FRAMES[:3], np.int32)])
def test_reprojection_export_preserves_ids_and_small_id_schema(tmp_path, frames, dtype):
    rig, _, obs = make_observations(tmp_path, frames)
    path = tmp_path / "reprojection.yml"
    save_mccalib_reprojection_error(rig, obs, str(path))
    fs = cv2.FileStorage(str(path), cv2.FILE_STORAGE_READ)
    try:
        group = fs.getNode("camera_group_0")
        restored = group.getNode("frame_list").mat().ravel()
        assert restored.dtype == dtype
        assert [int(x) for x in restored] == frames
        for fr in frames:
            error = group.getNode(f"frame_{fr}").getNode("camera_0").getNode("error_list").mat()
            np.testing.assert_allclose(error, 0, atol=1e-10)
    finally:
        fs.release()


def test_keypoint_roundtrip_preserves_large_ids_and_filename_strings(tmp_path):
    _, obj, obs = make_observations(tmp_path, FRAMES)
    path = tmp_path / "keypoints.yml"
    save_mccalib_detected_keypoints(obs, obj, {0: (1680, 1200)}, str(path))
    restored, sizes = _load_detections(str(path), obj)
    assert sorted(restored[0]) == FRAMES and sizes[0] == (1680, 1200)
    fs = cv2.FileStorage(str(path), cv2.FILE_STORAGE_READ)
    try:
        paths = fs.getNode("camera_0").getNode("frame_paths")
        assert [paths.at(i).string() for i in range(paths.size())] == [o.image_path for o in obs]
    finally:
        fs.release()


def test_corner_residual_provenance_keeps_int64_frame_ids(tmp_path):
    rig, _, obs = make_observations(tmp_path, FRAMES)
    residuals = corner_residuals(rig, obs, band_px=1.)
    assert residuals["frame"].dtype == np.int64
    assert np.unique(residuals["frame"]).tolist() == FRAMES
    np.testing.assert_allclose(residuals["dx"], 0, atol=1e-10)


@pytest.mark.parametrize("frame", [2**53 + 1, -(2**53 + 1)])
def test_reprojection_rejects_inexact_ids_before_creating_file(tmp_path, frame):
    rig, _, obs = make_observations(tmp_path, [frame])
    path = tmp_path / "unsafe.yml"
    with pytest.raises(ValueError, match="exact OpenCV numeric storage"):
        save_mccalib_reprojection_error(rig, obs, str(path))
    assert not path.exists()


@pytest.mark.parametrize("frame", [2**53 + 1, -(2**53 + 1)])
def test_numeric_sequence_rejects_inexact_ids(tmp_path, frame):
    fs = cv2.FileStorage(str(tmp_path / "unsafe.yml"), cv2.FILE_STORAGE_WRITE)
    try:
        with pytest.raises(ValueError, match="exact OpenCV numeric storage"):
            _write_int_seq(fs, "frames", [frame])
    finally:
        fs.release()
