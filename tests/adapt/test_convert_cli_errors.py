"""``ds-msp convert`` reports bad input as one ``error:`` line, not a traceback."""

import numpy as np
import pytest

from ds_msp.cli import run

pytestmark = pytest.mark.req("FR-ADAPT-003")


def _picture_without_qr(path):
    import cv2

    assert cv2.imwrite(str(path), np.full((120, 160, 3), 128, np.uint8))
    return path


def _assert_clean_error(capsys, code, needle):
    out = capsys.readouterr()
    assert code != 0
    lines = out.err.strip().splitlines()
    assert len(lines) == 1, out.err
    assert lines[0].startswith("error: ")
    assert needle in lines[0]
    assert "Traceback" not in out.err + out.out


def test_a_picture_without_qr_codes_is_a_clean_error(tmp_path, capsys):
    src = _picture_without_qr(tmp_path / "photo.png")
    code = run(["convert", "--lensinfo", str(src), "--to", "ds"])
    _assert_clean_error(capsys, code, "no valid lensinfo payload")


def test_a_missing_file_is_a_clean_error(tmp_path, capsys):
    code = run(["convert", "--lensinfo", str(tmp_path / "missing.dsl"), "--to", "ds"])
    _assert_clean_error(capsys, code, "missing.dsl")


def test_a_file_that_is_not_lensinfo_is_a_clean_error(tmp_path, capsys):
    src = tmp_path / "notes.txt"
    src.write_text("hello\n")
    code = run(["convert", "--lensinfo", str(src), "--png", str(tmp_path / "out.png")])
    _assert_clean_error(capsys, code, "not a DS-MSP lensinfo payload")


def test_an_unknown_target_model_is_a_clean_error(tmp_path, capsys):
    src = _picture_without_qr(tmp_path / "photo.png")
    code = run(["convert", "--lensinfo", str(src), "--to", "nosuchmodel"])
    _assert_clean_error(capsys, code, "unknown camera model 'nosuchmodel'")


def test_an_unexpected_error_is_not_hidden(tmp_path, monkeypatch):
    import ds_msp.io.lensinfo as lensinfo

    def broken(_path):
        raise RuntimeError("a real bug")

    monkeypatch.setattr(lensinfo, "read_lensinfo", broken)
    with pytest.raises(RuntimeError, match="a real bug"):
        run(["convert", "--lensinfo", str(tmp_path / "any.dsl"), "--to", "ds"])
