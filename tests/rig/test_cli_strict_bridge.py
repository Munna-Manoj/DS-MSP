import sys
from types import SimpleNamespace as NS

import pytest

from ds_msp.rig import calib_param, cli

pytestmark = pytest.mark.req("FR-RIG-037")


@pytest.mark.parametrize("flag", [[], ["--bridge-graph", "strict"]])
def test_strict_config_flag_routing(monkeypatch, flag):
    monkeypatch.setattr(sys, "argv", ["ds-msp-calibrate-rig", "--config", "x.yml", *flag])

    def run(*args, **kw):
        assert kw.get("bridge_graph") == ("strict" if flag else None)
        return {"exit_code": 1}

    monkeypatch.setattr(cli, "_run_config", run)
    with pytest.raises(SystemExit) as error:
        cli.main()
    assert error.value.code == 1


def test_strict_rig_config_preserves_previous_outputs(tmp_path, monkeypatch):
    (tmp_path / "existing.yml").write_text("unchanged")
    monkeypatch.setattr(calib_param, "load_config", lambda *a: NS(save_path=str(tmp_path)))
    with pytest.raises(ValueError, match="new save_path"):
        calib_param.calibrate_from_config("x.yml", bridge_graph="strict")
    assert (tmp_path / "existing.yml").read_text() == "unchanged"


@pytest.mark.parametrize("flag", [[], ["--bridge-graph", "strict"]])
def test_scenario_routes_strict_and_creates_only_fresh_dir(monkeypatch, tmp_path, flag):
    from ds_msp.rig import web3d

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "ds-msp-calibrate-rig",
            str(tmp_path),
            "--quiet",
            "--save-dir",
            str(tmp_path / "new"),
            *flag,
        ],
    )
    scn = NS(object=None, object_obs=[], name="stub", cam_ids=[0])
    monkeypatch.setattr(cli, "load_scenario", lambda *a: scn)
    monkeypatch.setattr(web3d, "WebLive3DAnimator", lambda *a, **kw: NS(bind_scene=lambda *a: None))

    class Stop(Exception):
        pass

    def calibrate(*args, **kw):
        assert kw.get("bridge_graph") == ("strict" if flag else None)
        assert (tmp_path / "new").is_dir() == bool(flag)
        if flag:
            assert not list((tmp_path / "new").iterdir())
        raise Stop

    monkeypatch.setattr(cli, "calibrate_scenario", calibrate)
    with pytest.raises(Stop):
        cli.main()
