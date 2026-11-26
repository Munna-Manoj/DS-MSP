"""Live-capture frame sources (ADR-0038): packed 4:2:2 decoding and byte-order detection,
device-path validation, local capture profiles, mode parsing and the replay source."""
import json

import cv2
import numpy as np
import pytest

from ds_msp.studio.live import sources as S
from tests.studio import _live_synth as syn

pytestmark = pytest.mark.req("FR-UI-029")


def _scene(w=320, h=240, seed=0):
    """A textured scene: a rendered board on a grey background, plus colour for the chroma."""
    rng = np.random.default_rng(seed)
    y = np.full((h, w), 120.0)
    yy, xx = np.mgrid[0:h, 0:w]
    y += 60 * ((xx // 16 + yy // 16) % 2) + rng.normal(0, 2, (h, w))
    y = np.clip(y, 16, 235).astype(np.uint8)
    u = np.clip(128 + 20 * np.sin(xx[:, ::2] / 40.0), 16, 240).astype(np.uint8)
    v = np.clip(128 - 15 * np.cos(yy[:, ::2] / 30.0), 16, 240).astype(np.uint8)
    return y, u, v


def _pack(y, u, v, order, stride=None):
    h, w = y.shape
    row = np.empty((h, 2 * w), np.uint8)
    if order == "YUYV":
        row[:, 0::4], row[:, 1::4], row[:, 2::4], row[:, 3::4] = y[:, 0::2], u, y[:, 1::2], v
    else:
        row[:, 0::4], row[:, 1::4], row[:, 2::4], row[:, 3::4] = u, y[:, 0::2], v, y[:, 1::2]
    if stride and stride > 2 * w:
        row = np.concatenate([row, np.zeros((h, stride - 2 * w), np.uint8)], axis=1)
    return row


@pytest.mark.parametrize("order", ["YUYV", "UYVY"])
@pytest.mark.parametrize("stride", [None, 704])
def test_decode_takes_luma_from_the_chosen_byte_order(order, stride):
    y, u, v = _scene()
    raw = _pack(y, u, v, order, stride).reshape(1, -1)          # OpenCV hands one row of bytes
    gray, bgr = S.decode_packed(raw, 320, 240, order, stride=stride, color=True)
    assert np.array_equal(gray, y)
    assert bgr.shape == (240, 320, 3)
    wrong, _ = S.decode_packed(raw, 320, 240, "UYVY" if order == "YUYV" else "YUYV", stride=stride)
    assert not np.array_equal(wrong, y)


def test_decode_refuses_a_buffer_of_the_wrong_size():
    with pytest.raises(S.SourceError):
        S.decode_packed(np.zeros(1000, np.uint8), 320, 240, "YUYV")
    with pytest.raises(ValueError):
        S.decode_packed(np.zeros(320 * 240 * 2, np.uint8), 320, 240, "RGB3")


@pytest.mark.parametrize("order", ["YUYV", "UYVY"])
def test_byte_order_is_detected_from_the_frame_content(order):
    y, u, v = _scene(seed=1)
    got = S.detect_packed_order(_pack(y, u, v, order), 320, 240)
    assert got["order"] == order and got["confidence"] >= S.ORDER_MARGIN


@pytest.mark.parametrize("order", ["YUYV", "UYVY"])
def test_byte_order_on_a_rendered_board(order, tmp_path):
    """A rendered ChArUco view (grey: chroma flat at 128) packed both ways."""
    syn.render_frames(tmp_path, poses=[syn.POSES[0]])
    y = cv2.imread(str(tmp_path / "0000.png"), cv2.IMREAD_GRAYSCALE)
    h, w = y.shape
    flat = np.full((h, w // 2), 128, np.uint8)
    got = S.detect_packed_order(_pack(y, flat, flat, order), w, h)
    assert got["order"] == order
    assert got["confidence"] > 10                       # flat chroma: a wide margin


def test_a_flat_frame_gives_no_order_and_the_vote_needs_agreement():
    flat = np.full((240, 640), 128, np.uint8)
    assert S.detect_packed_order(flat, 320, 240)["order"] is None
    a = {"order": "UYVY", "confidence": 4.0}
    b = {"order": "UYVY", "confidence": 2.5}
    assert S.vote_packed_order([a, b, {"order": None, "confidence": 1.0}]) == {
        "order": "UYVY", "confidence": 2.5, "frames": 3, "agree": 2}
    assert S.vote_packed_order([a, {"order": "YUYV", "confidence": 3.0}])["order"] is None
    assert S.vote_packed_order([{"order": None, "confidence": 1.0}])["order"] is None


def test_wrong_order_luma_is_flagged_as_suspect():
    y, u, v = _scene(seed=2)
    raw = _pack(y, u, v, "UYVY")
    good, _ = S.decode_packed(raw, 320, 240, "UYVY")
    bad, _ = S.decode_packed(raw, 320, 240, "YUYV")
    assert S.packed_order_suspect(good)["suspect"] is False
    assert S.packed_order_suspect(bad)["suspect"] is True


@pytest.mark.parametrize("path", ["/dev/video", "/dev/video0/../sda", "/dev/sda", "/etc/passwd",
                                  "dev/video0", "/dev/video0 ", "/dev/video12345", "replay:0", "",
                                  None, "/dev/video-1"])
def test_device_paths_other_than_dev_video_n_are_refused(path):
    assert S.valid_device_path(path) is False
    with pytest.raises(S.SourceError):
        S.V4L2Source(path)


def test_profiles_match_by_name_path_fourcc_and_size(tmp_path, monkeypatch):
    f = tmp_path / "profiles.json"
    f.write_text(json.dumps({"schema": S.PROFILE_SCHEMA, "profiles": [
        {"match": {"name": "example-card*", "size": [1280, 720]}, "pixel_order": "UYVY"},
        {"match": {"path": "/dev/video3"}, "pixel_order": "YUYV", "color": True}]}))
    profs = S.load_profiles(str(f))
    mode = S.Mode("YUYV", 1280, 720)
    assert S.profile_for(profs, {"name": "example-card 2", "path": "/dev/video9"}, mode)["pixel_order"] == "UYVY"
    assert S.profile_for(profs, {"name": "example-card 2", "path": "/dev/video9"}, S.Mode("YUYV", 640, 480)) is None
    assert S.profile_for(profs, {"name": "other", "path": "/dev/video3"}, None)["color"] is True
    monkeypatch.setenv(S.PROFILE_ENV, str(f))
    assert S.profiles_path() == f and len(S.load_profiles()) == 2
    assert S.load_profiles(str(tmp_path / "none.json")) == []
    f.write_text(json.dumps({"schema": "other"}))
    with pytest.raises(ValueError):
        S.load_profiles(str(f))
    f.write_text(json.dumps({"schema": S.PROFILE_SCHEMA, "profiles": [{"pixel_order": "RGB"}]}))
    with pytest.raises(ValueError):
        S.load_profiles(str(f))


def test_mode_lists_are_parsed_from_v4l2_ctl_output():
    listed = """ioctl: VIDIOC_ENUM_FMT
	Type: Video Capture

	[0]: 'YUYV' (YUYV 4:2:2)
		Size: Discrete 1024x768
			Interval: Discrete 0.033s (30.000 fps)
			Interval: Discrete 0.067s (15.000 fps)
		Size: Discrete 640x480
			Interval: Discrete 0.033s (30.000 fps)
	[1]: 'MJPG' (Motion-JPEG, compressed)
		Size: Discrete 640x480
"""
    modes = S.parse_formats(listed)
    assert [(m.fourcc, m.width, m.height, m.fps) for m in modes] == [
        ("YUYV", 1024, 768, 30.0), ("YUYV", 1024, 768, 15.0), ("YUYV", 640, 480, 30.0),
        ("MJPG", 640, 480, None)]
    cur = S.parse_current("Format Video Capture:\n\tWidth/Height      : 1024/768\n"
                          "\tPixel Format      : 'YUYV' (YUYV 4:2:2)\n\tBytes per Line    : 2048\n")
    assert cur == S.Mode("YUYV", 1024, 768, None, 2048)
    assert S.parse_current("nothing") is None


def test_replay_holds_each_image_then_moves_on(tmp_path):
    n = syn.render_frames(tmp_path, poses=syn.POSES[:3])
    src = S.ReplaySource(tmp_path, fps=10.0, hold_s=0.3, loop=False, realtime=False)
    src.open()
    assert src.mode.width == 640 and src.mode.height == 480 and src.mode.fourcc == "FILE"
    frames = []
    while (f := src.read()) is not None:
        frames.append(f)
    src.close()
    assert len(frames) == 3 * n                              # 0.3 s at 10 fps per image
    first = cv2.imread(str(tmp_path / "0000.png"), cv2.IMREAD_GRAYSCALE)
    assert np.array_equal(frames[0].gray, first) and np.array_equal(frames[2].gray, first)
    assert not np.array_equal(frames[3].gray, first)
    assert src.read() is None


def test_replay_of_an_empty_folder_fails_clearly(tmp_path):
    with pytest.raises(S.SourceError):
        S.ReplaySource(tmp_path).open()


def test_v4l2_is_absent_off_linux(monkeypatch):
    monkeypatch.setattr(S.sys, "platform", "darwin")
    assert S.v4l2_available() is False
    assert S.list_devices() == []
