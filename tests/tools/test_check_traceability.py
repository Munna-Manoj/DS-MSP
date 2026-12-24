from __future__ import annotations

import csv
import importlib.util
from pathlib import Path

import pytest

pytestmark = pytest.mark.req("NFR-DOCS-005")

ROOT = Path(__file__).resolve().parents[2]


def _module():
    path = ROOT / "tools" / "check_traceability.py"
    spec = importlib.util.spec_from_file_location("check_traceability", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _write(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    mod = _module()
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields or mod.REQ_FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def _row(rid: str, area: str) -> dict:
    return {"id": rid, "type": rid.split("-")[0], "area": area, "title": "t",
            "arc_ref": "ARC-CORE", "code_module": "ds_msp/core", "verify_method": "tests/x.py",
            "status": "planned", "release_gated": "no"}


def test_the_repository_registry_passes():
    errors, reqs, _ = _module().validate(release=False)
    assert errors == []
    assert len(reqs) > 100


def test_area_files_are_read_together(tmp_path):
    _write(tmp_path / "RIG.csv", [_row("FR-RIG-001", "RIG")])
    _write(tmp_path / "UI.csv", [_row("FR-UI-001", "UI"), _row("NFR-UI-002", "UI")])
    rows, errors = _module().load_requirements(tmp_path)
    assert errors == []
    assert [r["id"] for r in rows] == ["FR-RIG-001", "FR-UI-001", "NFR-UI-002"]


def test_a_row_in_the_wrong_area_file_is_refused(tmp_path):
    _write(tmp_path / "RIG.csv", [_row("FR-UI-007", "UI")])
    _, errors = _module().load_requirements(tmp_path)
    assert errors == ["FR-UI-007: belongs in UI.csv, found in RIG.csv (area column 'UI')"]


def test_an_area_column_that_disagrees_with_the_id_is_refused(tmp_path):
    _write(tmp_path / "RIG.csv", [_row("FR-RIG-003", "UI")])
    _, errors = _module().load_requirements(tmp_path)
    assert len(errors) == 1 and "FR-RIG-003" in errors[0]


def test_a_file_with_a_different_header_is_refused(tmp_path):
    fields = _module().REQ_FIELDS[:-1]
    row = {k: v for k, v in _row("FR-RIG-001", "RIG").items() if k in fields}
    _write(tmp_path / "RIG.csv", [row], fields)
    _, errors = _module().load_requirements(tmp_path)
    assert len(errors) == 1 and errors[0].startswith("RIG.csv: header must be")


def test_matrix_is_written_where_asked_and_not_checked_in_sync(tmp_path, monkeypatch, capsys):
    mod = _module()
    out = tmp_path / "matrix.md"
    monkeypatch.setattr("sys.argv", ["check_traceability.py", "--write", "--out", str(out)])
    assert mod.main() == 0
    text = out.read_text(encoding="utf-8")
    assert text.startswith("# Traceability matrix") and "| NFR-DOCS-005 |" in text
    # --check no longer compares against a committed copy, so a missing or stale matrix
    # cannot fail a pull request.
    monkeypatch.setattr(mod, "MATRIX", tmp_path / "missing.md")
    monkeypatch.setattr("sys.argv", ["check_traceability.py", "--check"])
    assert mod.main() == 0
    assert "TRACEABILITY: OK" in capsys.readouterr().out


def test_adr_numbers_may_have_gaps_but_not_duplicates(tmp_path, monkeypatch):
    mod = _module()
    adr = tmp_path / "decisions"
    adr.mkdir()
    for name in ("ADR-0001-a.md", "ADR-0003-c.md"):
        (adr / name).write_text("x", encoding="utf-8")
    (adr / "INDEX.md").write_text("ADR-0001-a ADR-0003-c ADR-0003-d", encoding="utf-8")
    monkeypatch.setattr(mod, "ADR_DIR", adr)
    monkeypatch.setattr(mod, "ADR_INDEX", adr / "INDEX.md")
    errors, _, _ = mod.validate(release=False)
    assert errors == []
    (adr / "ADR-0003-d.md").write_text("x", encoding="utf-8")
    errors, _, _ = mod.validate(release=False)
    assert errors == ["ADR number 0003 is used by more than one file"]
