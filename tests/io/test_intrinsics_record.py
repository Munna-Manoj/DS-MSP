"""The ``intrinsics.json`` lens record (FR-CALIB-011): round trip for every model, strict
rejection of malformed records, and reading through the calibration-file reader."""
import json

import numpy as np
import pytest

from ds_msp.io import camera_file
from ds_msp.io.intrinsics_record import (SCHEMA, IntrinsicsRecord, read_intrinsics_record,
                                         sha256_file, write_intrinsics_record)
from ds_msp.models.registry import _BY_NAME, model_class, seed_from_K

pytestmark = pytest.mark.req("FR-CALIB-011")

W, H = 1280, 960
STATS = {"mean_px": 0.31, "median_px": 0.27, "p95_px": 0.7, "rms_px": 0.36,
         "n_frames": 40, "n_corners": 1500}


def _model(name):
    K = np.array([[600.0, 0, 640], [0, 610, 480], [0, 0, 1]])
    m = seed_from_K(model_class(name), K)
    p = m.params.copy()
    names = type(m).param_names
    for i, n in enumerate(names):                       # non-trivial, in-bounds shape values
        if n in ("k1", "k2", "k3", "k4", "p1", "p2"):
            p[i] = 0.001 * (i + 1)
        elif n == "xi":
            p[i] = 0.1
    return type(m).from_params(p)


def _record(tmp_path, name="kb", **kw):
    img = tmp_path / "frame_0001.png"
    img.write_bytes(b"not really an image")
    return IntrinsicsRecord.from_model(_model(name), W, H, stats=STATS,
                                       board={"type": "charuco", "rows": 6, "cols": 6},
                                       detector={"tuned": True}, images=[img], **kw)


@pytest.mark.parametrize("name", sorted(_BY_NAME))
def test_round_trip_every_model(tmp_path, name):
    rec = _record(tmp_path, name)
    path = write_intrinsics_record(rec, tmp_path / "intrinsics.json")
    back = read_intrinsics_record(path)
    assert back == rec
    assert back.schema == SCHEMA and back.status == "provisional"
    m = back.to_model()
    assert type(m) is model_class(name)
    np.testing.assert_array_equal(m.params, _model(name).params)
    assert back.parameter_names == list(model_class(name).param_names)


def test_provenance_hashes_each_image_and_names_no_directory(tmp_path):
    rec = _record(tmp_path)
    (img,) = rec.provenance["images"]
    assert img == {"file": "frame_0001.png", "sha256": sha256_file(tmp_path / "frame_0001.png")}
    assert rec.provenance["ds_msp_version"]
    assert rec.provenance["created_utc"].endswith("+00:00")
    assert str(tmp_path) not in json.dumps(rec.to_dict())


def test_validated_only_after_a_passed_heldout_check(tmp_path):
    assert _record(tmp_path, heldout={"passed": True, "median_px": 0.4}).status == "validated"
    assert _record(tmp_path, heldout={"passed": False}).status == "provisional"


def _bad(tmp_path, mutate):
    data = _record(tmp_path).to_dict()
    mutate(data)
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(data))
    return path


@pytest.mark.parametrize("mutate,message", [
    (lambda d: d.update(schema="ds_msp.intrinsics.v2"), "schema"),
    (lambda d: d.update(parameter_names=list(reversed(d["parameter_names"]))), "parameter_names"),
    (lambda d: d.update(model="ds"), "parameter_names"),
    (lambda d: d.update(model="nope"), "unknown model"),
    (lambda d: d["parameters"].pop(), "parameters"),
    (lambda d: d["parameters"].__setitem__(4, float("nan")), "finite"),
    (lambda d: d["parameters"].__setitem__(0, -5.0), "focal"),
    (lambda d: d.update(width=0), "width"),
    (lambda d: d.update(height=12.5), "height"),
    (lambda d: d["stats"].pop("median_px"), "stats.median_px"),
    (lambda d: d.update(status="final"), "status"),
    (lambda d: d.update(status="validated"), "held-out"),
    (lambda d: d.update(extra=1), "unknown field"),
    (lambda d: d.pop("stats"), "missing field"),
    (lambda d: d["provenance"]["images"][0].update(sha256="xyz"), "sha256"),
])
def test_malformed_records_are_refused_with_a_clear_message(tmp_path, mutate, message):
    with pytest.raises(ValueError, match=message):
        read_intrinsics_record(_bad(tmp_path, mutate))


def test_invalid_json_is_a_value_error(tmp_path):
    path = tmp_path / "intrinsics.json"
    path.write_text("{not json")
    with pytest.raises(ValueError, match="not valid JSON"):
        read_intrinsics_record(path)


def test_calibration_file_reader_lists_and_loads_a_record(tmp_path):
    rec = _record(tmp_path, "ds")
    path = write_intrinsics_record(rec, tmp_path / "intrinsics.json")
    loaded = camera_file.load_calibration(path)
    assert loaded.source_format == "ds-msp-intrinsics"
    assert loaded.resolution == (W, H)
    np.testing.assert_array_equal(loaded.model.params, rec.to_model().params)
    (cam,) = camera_file.list_cameras(path)
    assert cam.problem is None and cam.loaded.model.name == "ds"
    with pytest.raises(ValueError):
        camera_file.load_calibration(path, model_name="kb")


def test_calibration_file_reader_reports_a_broken_record(tmp_path):
    path = _bad(tmp_path, lambda d: d.update(width=-1))
    (cam,) = camera_file.list_cameras(path)
    assert cam.loaded is None and "width" in cam.problem
