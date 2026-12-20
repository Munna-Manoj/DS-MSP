"""Which files are photos and which belong to one moment: the same answer for Studio's checks and
for the rig's detection (FR-RIG-025, FR-UI-019)."""
import os

import cv2
import numpy as np
import pytest

from ds_msp.detect.charuco import BoardSpec, _make_board, detect_rig, single_board_object
from ds_msp.detect.photo_set import (count_photos, left_out_note, number_frames, read_capture, sample,
                                     split_folder, unreadable)
from ds_msp.rig.reconstruct import detect_board_obs_images

pytestmark = pytest.mark.req("FR-RIG-025", "FR-UI-019", "FR-IO-007")

SPEC = BoardSpec(n_x=5, n_y=4, length_square=0.04, length_marker=0.03, square_size=0.04)
#: Invented capture keys: a shot number and a random tag. The tags end in digits on purpose: the
#: trailing number (1, 1, 22, 40) is not a frame number, and two of them collide.
KEYS = [f"{4100 + 7 * i}_{h}"
        for i, h in enumerate(["aa01", "bb01", "cc22", "4040", "e5f6", "ab9c"])]


#: Modules that still name photo extensions, and what for. None of them chooses the photos of a
#: rig calibration; do not add one that does.
KNOWN_EXTENSION_LISTS = {
    "detect/photo_set.py",          # the one place that chooses photos
    "rig/provenance.py",            # checksums of input files
    "studio/capture.py",            # whether an earlier run's photos changed
    "studio/live/sources.py",       # replay of a folder as a live camera
}


def _board(shift=0):
    """A photo of the board, moved ``shift`` pixels to the right."""
    board = _make_board(SPEC, cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_1000), 0, True)
    page = np.full((300, 440), 255, np.uint8)
    page[30:270, 40 + shift:340 + shift] = board.generateImage((300, 240))
    return page


def _write(folder, names, image=None):
    folder.mkdir(parents=True, exist_ok=True)
    for n in names:
        assert cv2.imwrite(str(folder / n), np.zeros((60, 80), np.uint8) if image is None else image)


def _raw(folder, names):
    _write(folder, names, np.ones((60, 80), np.float32))


def _frames(photos, cam):
    return [photos.frame_of[f] for f in photos.files[cam]]


def _dirs(root, n):
    return {k: str(root / f"Cam_{k + 1:03d}") for k in range(n)}


def _damage(path):
    """Zero the pixels inside the file; its header and its end stay."""
    data = bytearray(path.read_bytes())
    data[45:-16] = bytes(len(data) - 61)
    path.write_bytes(bytes(data))


# -- which files are photos ------------------------------------------------------------------
def test_files_are_judged_by_content_and_every_exclusion_is_stated(tmp_path):
    grey16 = np.full((60, 80), 40000, np.uint16)
    _write(tmp_path, ["a8.tiff", "c.png", "d.jpg", "h.bmp"])
    _write(tmp_path, ["b16.tif"], grey16)
    (tmp_path / "i.png").write_bytes((tmp_path / "d.jpg").read_bytes())        # a JPEG named .png
    (tmp_path / "j.jpg").write_bytes((tmp_path / "d.jpg").read_bytes() + b"appended by the camera")
    _raw(tmp_path, ["e_raw.tiff"])
    (tmp_path / "f.png").write_text("not an image")
    (tmp_path / "empty.png").write_bytes(b"")
    (tmp_path / "g.tiff").write_bytes(b"II*\0broken")
    (tmp_path / "notes.txt").write_text("board moved after photo 12")
    (tmp_path / "settings.json").write_text("{}")
    (tmp_path / "._c.png").write_text("a hidden companion file")
    for name in ("c.png", "d.jpg"):
        half = (tmp_path / name).read_bytes()
        (tmp_path / f"cut_{name}").write_bytes(half[:len(half) // 2])
    (tmp_path / "folder.png").mkdir()
    photos, left_out = split_folder(str(tmp_path))
    assert [os.path.basename(p) for p in photos] == ["a8.tiff", "b16.tif", "c.png", "d.jpg", "h.bmp", "i.png", "j.jpg"]
    assert {why: [os.path.basename(f) for f in fs] for why, fs in left_out.items()} == {
        "not an image": ["empty.png", "f.png", "notes.txt", "settings.json"],
        "cut off before its end": ["cut_c.png", "cut_d.jpg"],
        "not readable as a photo, such as raw or depth data": ["e_raw.tiff", "g.tiff"]}


def test_a_camera_gets_one_note_however_many_kinds_of_files_are_left_out(tmp_path):
    _write(tmp_path / "Cam_001", ["0001.png", "0002.png"])
    _raw(tmp_path / "Cam_001", ["0001_raw.tiff", "0002_raw.tiff"])
    (tmp_path / "Cam_001" / "readme.txt").write_text("notes")
    _write(tmp_path / "Cam_002", ["0001.png", "0002.png"])
    assert read_capture(_dirs(tmp_path, 2)).notes == [
        "Cam_001: 3 files left out: 2 not readable as a photo, such as raw or depth data "
        "(e.g. 0001_raw.tiff); 1 not an image (e.g. readme.txt)."]
    assert left_out_note("x", {}) == []


def test_files_left_out_are_not_also_announced_by_opencv(tmp_path, capfd):
    """OpenCV wrote one line per raw file, which hid the rest of the run's log. Its log level is
    back afterwards, also when several threads judge files at once."""
    from concurrent.futures import ThreadPoolExecutor

    before = cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_WARNING)
    try:
        _raw(tmp_path, [f"{i:04d}.tiff" for i in range(40)])
        with ThreadPoolExecutor(8) as pool:
            assert all(pool.map(unreadable, [str(tmp_path / f"{i:04d}.tiff") for i in range(40)]))
        assert capfd.readouterr().err == ""
        assert cv2.utils.logging.getLogLevel() == cv2.utils.logging.LOG_LEVEL_WARNING
    finally:
        cv2.utils.logging.setLogLevel(before)


def test_the_folder_chooser_counts_photos_not_raw_files(tmp_path):
    _write(tmp_path, [f"shot_{k}_rgb.png" for k in KEYS])
    _raw(tmp_path, [f"shot_{k}_rgb_float.tiff" for k in KEYS])
    (tmp_path / "fake.png").write_text("not an image")
    (tmp_path / "._x.png").write_text("a hidden companion file")
    assert count_photos(str(tmp_path)) == len(split_folder(str(tmp_path))[0]) == 6
    _write(tmp_path / "tiff", ["1.tiff", "2.tiff"])
    assert count_photos(str(tmp_path / "tiff")) == 2
    (tmp_path / "empty").mkdir()
    assert count_photos(str(tmp_path / "empty")) == 0


def test_images_without_a_usual_extension_count_when_there_are_no_others(tmp_path):
    _write(tmp_path / "x", ["1.png", "2.png"])
    for n in ("1", "2"):
        (tmp_path / "bare").mkdir(exist_ok=True)
        (tmp_path / "bare" / n).write_bytes((tmp_path / "x" / f"{n}.png").read_bytes())
    assert [os.path.basename(p) for p in split_folder(str(tmp_path / "bare"))[0]] == ["1", "2"]
    _write(tmp_path / "x", ["1.pgm", "2.pgm"])
    photos, left_out = split_folder(str(tmp_path / "x"))
    assert [os.path.basename(p) for p in photos] == ["1.png", "2.png"]
    assert [len(f) for f in left_out.values()] == [2]


def test_a_replaced_file_is_judged_again(tmp_path):
    _raw(tmp_path, ["a.tiff"])
    assert unreadable(str(tmp_path / "a.tiff"))
    _write(tmp_path, ["a.tiff"], np.zeros((61, 80), np.uint8))
    assert unreadable(str(tmp_path / "a.tiff")) is None


def test_samples_are_spread_and_a_damaged_photo_gives_its_place_to_the_next(tmp_path):
    names = [f"{i:04d}.png" for i in range(12)]
    _write(tmp_path, names)
    files = split_folder(str(tmp_path))[0]
    picked = [os.path.basename(p) for p, _ in sample(files, 4)]
    assert picked == ["0001.png", "0004.png", "0007.png", "0010.png"]
    for n in ("0001.png", "0007.png", "0008.png", "0009.png"):
        _damage(tmp_path / n)
    got = [os.path.basename(p) for p, _ in sample(split_folder(str(tmp_path))[0], 4)]
    assert got == ["0002.png", "0004.png", "0010.png", "0000.png"]
    assert len(list(sample(files, 50))) == 8 and list(sample([], 4)) == []


# -- which photos belong together ------------------------------------------------------------
def test_photos_pair_by_the_shared_key_next_to_raw_files(tmp_path):
    _write(tmp_path / "Cam_001", [f"shot_{k}.png" for k in KEYS])
    _write(tmp_path / "Cam_002", [f"shot_{k}_rgb.png" for k in KEYS])
    _raw(tmp_path / "Cam_002", [f"shot_{k}_rgb_float.tiff" for k in KEYS])
    got = read_capture(_dirs(tmp_path, 2))
    assert got.problem is None
    assert _frames(got, 0) == _frames(got, 1) == list(range(6))
    assert len(got.notes) == 1 and "Cam_002: 6 files left out" in got.notes[0]


def test_unequal_cameras_pair_by_key_and_never_by_position(tmp_path):
    _write(tmp_path / "Cam_001", [f"shot_{k}.png" for k in KEYS])
    _write(tmp_path / "Cam_002", [f"shot_{k}_rgb.png" for k in KEYS[2:]])       # first two missing
    _write(tmp_path / "Cam_003", [f"shot_{k}.png" for k in KEYS if k != KEYS[3]])
    got = read_capture(_dirs(tmp_path, 3))
    assert got.problem is None
    for cam in range(3):
        for f in got.files[cam]:
            assert KEYS[got.frame_of[f]] in f
    assert got.frames(0) & got.frames(1) & got.frames(2) == {2, 4, 5}


def test_tiff_photos_pair_with_png_photos(tmp_path):
    _write(tmp_path / "Cam_001", [f"shot_{k}.png" for k in KEYS])
    _write(tmp_path / "Cam_002", [f"shot_{k}.tiff" for k in KEYS])
    got = read_capture(_dirs(tmp_path, 2))
    assert got.problem is None and got.notes == [] and _frames(got, 1) == list(range(6))


@pytest.mark.parametrize("names", [[f"shot_{k}" for k in KEYS], [f"{i:04d}" for i in range(6)]])
def test_two_readable_photos_of_one_moment_are_refused_not_chosen(tmp_path, names):
    _write(tmp_path / "Cam_001", [f"{n}.png" for n in names])
    _write(tmp_path / "Cam_002", [f"{n}.png" for n in names] + [f"{n}.tiff" for n in names])
    got = read_capture(_dirs(tmp_path, 2))
    assert "Cam_002 holds 6 like" in got.problem and ".tiff" in got.problem and got.frame_of == {}


def test_a_depth_image_beside_each_photo_is_told_apart_by_the_board(tmp_path):
    """Both kinds decode and both pair; only one shows the board. Also when every camera has both."""
    for cam in (1, 2):
        for i, k in enumerate(KEYS):
            _write(tmp_path / f"Cam_{cam:03d}", [f"shot_{k}_rgb.png"], _board(10 * i))
            _write(tmp_path / f"Cam_{cam:03d}", [f"shot_{k}_depth.png"], np.full((300, 440), 900 + i, np.uint16))
    got = read_capture(_dirs(tmp_path, 2))
    assert got.problem is None and _frames(got, 0) == _frames(got, 1) == list(range(6))
    assert all(f.endswith("_rgb.png") for fs in got.files.values() for f in fs)
    assert len(got.notes) == 2 and all("the board shows only in the other photos" in n for n in got.notes)


@pytest.mark.parametrize("first", [("",), ("_ir", "_rgb")])
def test_two_kinds_that_both_show_the_board_are_left_to_the_user(tmp_path, first):
    _write(tmp_path / "Cam_001", [f"shot_{k}{t}.png" for k in KEYS for t in first], _board())
    _write(tmp_path / "Cam_002", [f"shot_{k}_{t}.png" for k in KEYS for t in ("ir", "rgb")], _board())
    got = read_capture(_dirs(tmp_path, 2))
    assert got.frame_of == {} and "the board does not show which kind" in got.problem


@pytest.mark.parametrize("other,why", [
    ([f"shot_{9100 + i}_{h}.png" for i, h in enumerate("pq rs tu".split())], "shared between cameras"),
    ([f"shot_{KEYS[0]}.png"], "Fewer than 2 cameras"),
    ([f"shot_{KEYS[i].split('_')[0]}_{KEYS[i + 1].split('_')[1]}.png" for i in range(5)], "pair different photos")])
def test_names_that_do_not_settle_the_pairing_are_refused(tmp_path, other, why):
    _write(tmp_path / "Cam_001", [f"shot_{k}.png" for k in KEYS])
    _write(tmp_path / "Cam_002", other)
    got = read_capture(_dirs(tmp_path, 2))
    assert got.frame_of == {} and "cannot be matched" in got.problem and why in got.problem


def test_a_camera_that_shares_no_moment_is_refused_not_dropped(tmp_path):
    for cam in (1, 2):
        _write(tmp_path / f"Cam_{cam:03d}", [f"shot_{k}.png" for k in KEYS])
    _write(tmp_path / "Cam_003", [f"shot_{9100 + i}_zz{i}x.png" for i in range(3)])
    assert "Cam_003 shares no moment" in read_capture(_dirs(tmp_path, 3)).problem


def test_a_camera_with_only_raw_files_is_a_problem(tmp_path):
    _write(tmp_path / "Cam_001", ["0001.png", "0002.png"])
    _raw(tmp_path / "Cam_002", ["0001.tiff", "0002.tiff"])
    assert "Cam_002: none of its 2 files" in read_capture(_dirs(tmp_path, 2)).problem


def test_numbered_names_keep_their_numbers():
    files = {0: ["a/cam1_frame0007.png", "a/cam1_frame0009.png"], 1: ["b/7.png", "b/8.png"]}
    used, frame_of, notes = number_frames(files)
    assert used == files and notes == []
    assert frame_of == {"a/cam1_frame0007.png": 7, "a/cam1_frame0009.png": 9, "b/7.png": 7, "b/8.png": 8}

def _scatter(folder, rng):
    """Files people and programs leave beside photos, under random names. Returns how many of them
    a note has to state; hidden files and folders are not listed."""
    import io

    def npy():
        buf = io.BytesIO()
        np.save(buf, rng.integers(0, 255, (6, 8), dtype=np.uint8))
        return buf.getvalue()

    blend = b"BLENDER-v402" + bytes(rng.integers(0, 256, 500, dtype=np.uint8))
    photo = next(iter(sorted(folder.glob("*.png")))).read_bytes()
    taken, new = KEYS[int(rng.integers(len(KEYS)))], f"{rng.integers(10**18, 2 * 10**18)}_{rng.integers(10**6):06x}"
    stray = {f"points_{rng.integers(99)}.npy": npy(), f"shot_{taken}.npy": npy(), f"shot_{taken}.txt": b"exposure 1.0",
             f"scene{rng.integers(99)}.blend": blend, f"shot_{taken}.blend": blend, "notes.txt": b"notes",
             f"log_{rng.integers(99)}.csv": b"a,b", f"shot_{new}.png": npy(), "render.jpg": blend,
             "empty.png": b"", "half.png": photo[:len(photo) // 2]}
    for name, data in stray.items():
        (folder / name).write_bytes(data)
    (folder / "._hidden.png").write_bytes(b"\0\5\x16\7")
    (folder / "backup").mkdir()
    (folder / "backup" / "copy.png").write_bytes(photo)
    return len(stray)


@pytest.mark.parametrize("seed", range(5))
def test_stray_files_do_not_change_the_photos_or_their_frames(tmp_path, seed):
    """NumPy, Blender and text files, also under a real capture's name or a photo's extension,
    leave the result of a clean folder as it is."""
    for cam in (1, 2, 3):
        _write(tmp_path / f"Cam_{cam:03d}", [f"shot_{k}.png" for k in KEYS])
    clean = read_capture(_dirs(tmp_path, 3))
    rng = np.random.default_rng(seed)
    stated = {cam: _scatter(tmp_path / f"Cam_{cam:03d}", rng) for cam in (1, 3)}
    got = read_capture(_dirs(tmp_path, 3))
    assert got.problem is None
    assert (got.files, got.frame_of) == (clean.files, clean.frame_of)
    for cam, n in stated.items():
        notes = [note for note in got.notes if note.startswith(f"Cam_{cam:03d}:")]
        assert sum(int(note.split(": ")[1].split()[0]) for note in notes) == n


def test_studio_and_the_rig_list_photos_in_one_place_only():
    """A second list of photos by file extension is how Studio and the rig came to disagree about
    raw files (ADR-0047). A new one belongs in ``ds_msp.detect.photo_set``."""
    from pathlib import Path

    import ds_msp

    root = Path(ds_msp.__file__).parent
    found = {path.relative_to(root).as_posix() for part in ("detect", "rig", "studio")
             for path in (root / part).rglob("*.py") if '".tiff"' in path.read_text(encoding="utf-8")}
    assert found == KNOWN_EXTENSION_LISTS



# -- the detection of a rig run --------------------------------------------------------------
def test_both_rig_detectors_give_one_frame_per_moment(tmp_path, capsys):
    """Each moment shows the board at its own place, the same in both cameras, so a wrong pairing
    shows up in the corners."""
    for i, k in enumerate(KEYS):
        _write(tmp_path / "Cam_001", [f"shot_{k}.png"], _board(10 * i))
        if i != 1:
            _write(tmp_path / "Cam_002", [f"shot_{k}_rgb.png"], _board(10 * i))
        _raw(tmp_path / "Cam_002", [f"shot_{k}_rgb_float.tiff"])
    boards, size = detect_board_obs_images(str(tmp_path), [0, 1], [SPEC], workers=1)
    rig, size2 = detect_rig(str(tmp_path), [0, 1], [SPEC], single_board_object(SPEC), workers=1)
    assert size == size2 == {0: (440, 300), 1: (440, 300)}
    for obs in (boards, rig):
        at = {(o.cam_id, o.frame_id): o.pts_2d for o in obs}
        assert {f for c, f in at if c == 0} == set(range(6))
        assert {f for c, f in at if c == 1} == {0, 2, 3, 4, 5}
        for f in (0, 2, 3, 4, 5):
            np.testing.assert_allclose(at[0, f], at[1, f])
            np.testing.assert_allclose(at[0, f][:, 0] - at[0, 0][:, 0], 10 * f, atol=0.2)
    assert "6 files left out" in capsys.readouterr().err


def test_a_run_states_stray_and_damaged_files_and_uses_the_rest(tmp_path, capsys):
    for cam in (1, 2):
        _write(tmp_path / f"Cam_{cam:03d}", [f"{i:04d}.png" for i in range(4)], _board())
        (tmp_path / f"Cam_{cam:03d}" / "readme.txt").write_text("notes")
    _damage(tmp_path / "Cam_002" / "0001.png")
    obs, _size = detect_board_obs_images(str(tmp_path), [0, 1], [SPEC], workers=1)
    assert {(o.cam_id, o.frame_id) for o in obs} == {(c, f) for c in (0, 1) for f in range(4)} - {(1, 1)}
    err = capsys.readouterr().err
    assert "Cam_001: 1 file left out, not an image (e.g. readme.txt)" in err
    assert "1 damaged photo left out" in err and "0001.png" in err
