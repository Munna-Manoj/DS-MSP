"""The assistant interface (ds_msp.agent): MCP over stdio, the tools' contracts, the photo
lineup, background jobs and the generated installs."""
import io
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from ds_msp.agent import SKILLS_DIR, install, jobs, lookup, results, skill_names, tools
from ds_msp.agent.protocol import Server, Tool, ToolError, serve

pytestmark = pytest.mark.req("FR-AGENT-001")


def _rpc(server, method, params=None, mid=1):
    return server.handle({"jsonrpc": "2.0", "id": mid, "method": method, "params": params or {}})


# -- protocol ----------------------------------------------------------------------------------
def _echo_server():
    s = Server("t", "0", instructions="hello")
    s.add_tool(Tool("echo", "echo text", {"type": "object", "properties": {"text": {"type": "string"}},
                                          "required": ["text"]}, lambda text: {"said": text}))
    s.add_tool(Tool("fail", "fails", {"type": "object", "properties": {}},
                    lambda: (_ for _ in ()).throw(ToolError("no good"))))
    return s


def test_initialize_and_list():
    s = _echo_server()
    init = _rpc(s, "initialize", {"protocolVersion": "2025-06-18"})["result"]
    assert init["serverInfo"]["name"] == "t" and init["instructions"] == "hello"
    assert "tools" in init["capabilities"]
    names = [t["name"] for t in _rpc(s, "tools/list")["result"]["tools"]]
    assert names == ["echo", "fail"]
    assert _rpc(s, "ping")["result"] == {}


def test_tool_errors_are_results_not_crashes():
    s = _echo_server()
    ok = _rpc(s, "tools/call", {"name": "echo", "arguments": {"text": "hi"}})["result"]
    assert not ok["isError"] and json.loads(ok["content"][0]["text"]) == {"said": "hi"}
    for args, words in (({"text": "a", "bogus": 1}, "unknown argument"), ({}, "missing required"),
                        (None, "missing required")):
        r = _rpc(s, "tools/call", {"name": "echo", "arguments": args})["result"]
        assert r["isError"] and words in r["content"][0]["text"]
    r = _rpc(s, "tools/call", {"name": "fail"})["result"]
    assert r["isError"] and "no good" in r["content"][0]["text"]
    assert "error" in _rpc(s, "tools/call", {"name": "missing"})
    assert _rpc(s, "no/such")["error"]["code"] == -32601


def test_notifications_batches_and_bad_json_over_stdio():
    s = _echo_server()
    lines = [json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
             "{not json",
             json.dumps([{"jsonrpc": "2.0", "id": 7, "method": "ping"},
                         {"jsonrpc": "2.0", "method": "notifications/x"}]),
             "", json.dumps({"jsonrpc": "2.0", "id": 8, "method": "tools/list"})]
    out = io.StringIO()
    assert serve(s, stdin=io.StringIO("\n".join(lines) + "\n"), stdout=out) == 0
    replies = [json.loads(x) for x in out.getvalue().splitlines()]
    assert len(replies) == 3
    assert replies[0]["error"]["code"] == -32700
    assert replies[1] == [{"jsonrpc": "2.0", "id": 7, "result": {}}]
    assert replies[2]["id"] == 8


# -- the DS-MSP server ---------------------------------------------------------------------------
def test_server_tools_and_schemas():
    s = tools.build_server()
    assert set(s.tools) == {"inspect_photos", "calibrate_rig", "calibrate_camera", "job_status",
                            "read_result", "convert_lens", "export", "lookup"}
    for t in s.tools.values():
        d = t.describe()
        assert d["inputSchema"]["type"] == "object" and d["description"]
        assert set(d["inputSchema"].get("required") or []) <= set(d["inputSchema"]["properties"])
    assert {p.name for p in s.prompts.values()} == {"calibrate", "learn", "diagnose"}
    # the instructions and tool list stay small: an assistant reads them every session
    listed = json.dumps(_rpc(s, "tools/list")["result"]) + s.instructions
    assert len(listed) < 24000


def test_lookup_topics():
    assert lookup.lookup("api", "CameraModel")["kind"] == "class"
    assert "square_size" in lookup.lookup("config", "square_size")["keys"]
    assert "ds" in lookup.lookup("models")["models"]
    assert lookup.lookup("reasons")["reasons"]
    assert set(lookup.lookup("skills")["skills"]) >= {"ds-msp-rig", "ds-msp-learn"}
    with pytest.raises(ToolError):
        lookup.lookup("nope")


def test_skills_ship_with_front_matter():
    names = skill_names()
    assert "ds-msp-rig" in names and len(names) >= 10
    for name in names:
        text = (SKILLS_DIR / name / "SKILL.md").read_text(encoding="utf-8")
        assert text.startswith("---\n") and f"name: {name}\n" in text and "description:" in text


# -- the photo lineup ----------------------------------------------------------------------------
def _photo(path: Path, value: int = 128):
    cv2.imwrite(str(path), np.full((8, 8), value, np.uint8))


@pytest.fixture
def mixed(tmp_path):
    """Two cameras with their own names; frame numbers inside differing names; a notes file and
    a float32 TIFF next to the photos."""
    root = tmp_path / "capture"
    for cam, tag in (("front_left", "FL"), ("rear", "RR")):
        d = root / cam
        d.mkdir(parents=True)
        for k in (3, 4, 10):
            _photo(d / f"{tag}_{1000 + k}.png")
        (d / "notes.txt").write_text("x")
        cv2.imwrite(str(d / f"{tag}_depth_1003.tiff"), np.zeros((4, 4), np.float32))
    return root


def _tree(path):
    return {str(p.relative_to(path)): p.stat().st_mtime_ns for p in path.rglob("*")}


def test_stage_matches_frames_and_leaves_photos_alone(mixed, tmp_path):
    before = _tree(mixed)
    dest, info = tools._stage(mixed, ["front_left", "rear"], tmp_path / "out")
    assert _tree(mixed) == before
    lineup = json.loads((dest / "camera_lineup.json").read_text())
    assert [c["folder"] for c in lineup["cameras"]] == ["front_left", "rear"]
    assert [c["files"] for c in lineup["cameras"]] == [3, 3]
    a = sorted(p.name for p in (dest / "Cam_001").iterdir())
    b = sorted(p.name for p in (dest / "Cam_002").iterdir())
    assert a == b and len(a) == 3 and all(n.endswith(".png") for n in a)
    for link in (dest / "Cam_002").iterdir():
        assert link.is_symlink() and link.resolve().parent == mixed / "rear"
    # the same moment in both cameras has the same frame number
    first = {p.name: p.resolve().name for p in (dest / "Cam_001").iterdir()}
    second = {p.name: p.resolve().name for p in (dest / "Cam_002").iterdir()}
    for n in a:
        assert first[n][3:] == second[n][3:]
    assert info.get("set_aside") and set(info["set_aside"]) == {"front_left", "rear"}
    assert lineup["frame_labels"]


def test_two_usable_kinds_ask_the_user(tmp_path):
    root = tmp_path / "capture"
    for cam in ("a", "b"):
        d = root / cam
        d.mkdir(parents=True)
        for k in range(3):
            _photo(d / f"{k:04d}.png")
            cv2.imwrite(str(d / f"{k:04d}.jpg"), np.full((8, 8), 90, np.uint8))
    with pytest.raises(tools.NeedsChoice) as asked:
        tools._stage(root, ["a", "b"], tmp_path / "out")
    assert asked.value.plan["question"]
    dest, _ = tools._stage(root, ["a", "b"], tmp_path / "out", choose={"a": "png", "b": "png"})
    assert sorted(p.suffix for p in (dest / "Cam_001").iterdir()) == [".png"] * 3


def test_frames_that_do_not_pair_are_refused(tmp_path):
    root = tmp_path / "capture"
    for cam, stems in (("a", ["x_1_7", "x_2_8"]), ("b", ["x_1_8", "x_2_7"])):
        (root / cam).mkdir(parents=True)
        for s in stems:
            _photo(root / cam / f"{s}.png")
    with pytest.raises(ToolError) as refused:
        tools._stage(root, ["a", "b"], tmp_path / "out")
    assert "frame_pattern" in str(refused.value)


# -- results by camera name ----------------------------------------------------------------------
def test_camera_by_name_or_number():
    report = {"camera_names": {"0": "front_left", "1": "rear"}}
    assert results._camera_number(report, "rear") == 1
    assert results._camera_number(report, 0) == 0
    with pytest.raises(ToolError) as bad:
        results._camera_number(report, "roof")
    assert "front_left" in str(bad.value)
    shown = results._reason({"level": "warn", "code": "x", "what": "w", "cams": [1]},
                            results._names(report))
    assert shown["cameras"] == ["rear"]


# -- background jobs -----------------------------------------------------------------------------
def test_job_runs_detached_and_records_its_exit(tmp_path):
    out = tmp_path / "job"
    out.mkdir()
    jobs.start([sys.executable, "-c", "print('working'); raise SystemExit(2)"], out, kind="test")
    st = jobs.wait(out, 60)
    assert st["state"] == "finished" and st["exit_code"] == 2
    assert "CAUTION" in st["meaning"].upper()
    assert any("working" in line for line in jobs.log_tail(out))
    with pytest.raises(FileNotFoundError):
        jobs.status(tmp_path)


def test_a_folder_takes_one_job(tmp_path):
    jobs.start([sys.executable, "-c", "print('first')"], tmp_path, kind="test")
    with pytest.raises(FileExistsError):
        jobs.start([sys.executable, "-c", "print('second')"], tmp_path, kind="test")
    assert jobs.wait(tmp_path, 60)["exit_code"] == 0
    assert jobs.log_tail(tmp_path) == ["first"]


BOARD = {"squares_x": 5, "squares_y": 5, "square_size": 4, "unit": "cm"}


def _writers(out, mixed):
    """Every tool that writes, aimed at ``out``."""
    lens = mixed / "lens.dsl"
    lens.write_text("x")
    return [lambda: tools.calibrate_rig(str(out), photos=str(mixed), cameras=["front_left", "rear"],
                                        board=BOARD),
            lambda: tools.calibrate_camera(str(mixed / "rear"), str(out), "charuco", 4, 4, 0.04),
            lambda: tools.convert_lens(str(lens), "ds", str(out)),
            lambda: tools.export(str(lens), str(out), ldc=True)]


@pytest.mark.parametrize("name", ["calib_param.yml", "calibration_report.json", "notes.txt"])
def test_no_tool_writes_into_a_folder_that_holds_files(mixed, tmp_path, monkeypatch, name):
    monkeypatch.setattr(tools.jobs, "start", lambda *a, **k: pytest.fail("a job was started"))
    out = tmp_path / "mine"
    out.mkdir()
    (out / name).write_text("{}")
    for call in _writers(out, mixed):
        with pytest.raises(ToolError, match="never overwritten"):
            call()
    assert [p.name for p in out.iterdir()] == [name] and (out / name).read_text() == "{}"


def test_no_tool_starts_a_second_run_in_a_folder(mixed, tmp_path):
    out = tmp_path / "busy"
    out.mkdir()
    stop = tmp_path / "stop"
    jobs.start([sys.executable, "-c", "import pathlib, sys, time\n"
                "while not pathlib.Path(sys.argv[1]).exists(): time.sleep(0.05)", str(stop)], out)
    try:
        for call in _writers(out, mixed):
            with pytest.raises(ToolError, match="still running"):
                call()
    finally:
        stop.touch()
    assert jobs.wait(out, 60)["exit_code"] == 0
    for call in _writers(out, mixed):                       # finished: still not reused
        with pytest.raises(ToolError, match="never overwritten"):
            call()


def test_no_tool_offers_to_overwrite():
    for tool in tools.build_server().tools.values():
        assert "overwrite" not in tool.input_schema["properties"], tool.name


def test_a_refused_call_leaves_the_folder_usable(mixed, tmp_path, monkeypatch):
    from ds_msp.studio import configio

    monkeypatch.setattr(tools.jobs, "start", lambda *a, **k: None)
    monkeypatch.setattr(tools, "_wait_or_background", lambda out, wait: {"state": "running"})
    out, real = tmp_path / "rig", configio.load_check
    call = _writers(out, mixed)[0]
    monkeypatch.setattr(configio, "load_check", lambda p: {"ok": False, "error": "no"})
    with pytest.raises(ToolError, match="refused"):
        call()
    monkeypatch.setattr(configio, "load_check", real)
    assert call()["state"] == "running"


def test_rig_run_is_named_after_its_result_folder(mixed, tmp_path, monkeypatch):
    started = {}
    monkeypatch.setattr(tools.jobs, "start", lambda cmd, out, **kw: started.update(cmd=cmd))
    monkeypatch.setattr(tools, "_wait_or_background", lambda out, wait: {"state": "running"})
    out = tmp_path / "rig_0412"
    st = tools.calibrate_rig(str(out), photos=str(mixed), cameras=["front_left", "rear"],
                             board={"squares_x": 5, "squares_y": 5, "square_size": 4, "unit": "cm"})
    cfg = out / "calib_param.yml"
    assert st["config"] == str(cfg) and cfg.is_file()
    assert started["cmd"][started["cmd"].index("--config") + 1] == str(cfg)
    from ds_msp.rig.calib_param import load_config
    cfg_read = load_config(str(cfg))                  # the run is named after the config's folder
    assert cfg.parent.name == "rig_0412" and Path(cfg_read.save_path) == out


# -- installs ------------------------------------------------------------------------------------
@pytest.fixture
def agent_home(tmp_path, monkeypatch):
    monkeypatch.setenv("DS_MSP_AGENT_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))         # no assistant on PATH
    return tmp_path


def test_dry_run_writes_nothing(agent_home):
    for target in install.TARGETS:
        out = install.install(target, dry_run=True, home=agent_home / "home")
        assert out["steps"] and out["ok"] is None
    assert not (agent_home / "data").exists() and not (agent_home / "home").exists()


def test_install_and_uninstall_keep_other_skills(agent_home):
    home = agent_home / "home"
    mine = home / ".agents" / "skills" / "someone-elses"
    mine.mkdir(parents=True)
    (mine / "SKILL.md").write_text("---\nname: someone-elses\n---\n")
    out = install.install("codex", home=home)
    assert out["ok"] is False                                    # codex is not on PATH
    assert sorted(out["skills"]) == sorted(skill_names())
    for name in skill_names():
        assert (home / ".agents" / "skills" / name / install.MARKER).is_file()
    gem = install.install("gemini", home=home)
    assert (Path(gem["extension_dir"]) / "gemini-extension.json").is_file()
    claude = install.install("claude", home=home)
    plugin = Path(claude["plugin_dir"])
    assert (plugin / ".claude-plugin" / "plugin.json").is_file()
    assert install.status()["installed"].keys() == {"codex", "gemini", "claude"}

    install.uninstall("codex", home=home)                        # gemini still uses the skills
    assert (home / ".agents" / "skills" / "ds-msp-rig").is_dir()
    install.uninstall("gemini", home=home)
    assert not (home / ".agents" / "skills" / "ds-msp-rig").exists()
    assert (mine / "SKILL.md").is_file()                         # not ours: kept
    install.uninstall("claude", home=home)
    assert not plugin.exists() and install.status()["installed"] == {}


def _fake_gemini(agent_home, link_help: str, link_exit: int = 0) -> Path:
    """A ``gemini`` on PATH that logs its arguments and prints ``link_help`` for --help."""
    bin_dir = agent_home / "empty"
    bin_dir.mkdir(exist_ok=True)
    log = agent_home / "gemini.log"
    exe = bin_dir / "gemini"
    exe.write_text(f"""#!/bin/sh
echo "$@" >> "{log}"
case "$*" in *--help*) echo "{link_help}"; exit 0;; esac
case "$1 $2" in "extensions link") exit {link_exit};; esac
exit 0
""")
    exe.chmod(0o755)
    return log


@pytest.mark.skipif(os.name == "nt", reason="the fake gemini is a shell script")
def test_gemini_link_gives_consent_only_where_supported(agent_home):
    log = _fake_gemini(agent_home, "--consent  Acknowledge the security risks")
    out = install.install("gemini", home=agent_home / "home")
    link = [s for s in out["steps"] if "extensions link" in s["command"]][0]
    assert out["ok"] and link["command"].endswith("--consent") and "third-party" in link["note"]
    log.unlink()
    _fake_gemini(agent_home, "--debug  Run in debug mode")       # Gemini CLI 0.31 has no --consent
    out = install.install("gemini", home=agent_home / "home")
    link = [s for s in out["steps"] if "extensions link" in s["command"]][0]
    assert "--consent" not in link["command"] and "note" not in link


@pytest.mark.skipif(os.name == "nt", reason="the fake gemini is a shell script")
def test_failed_install_does_not_say_restart(agent_home, capsys, monkeypatch):
    monkeypatch.setenv("HOME", str(agent_home / "home"))        # the skills go under this home
    _fake_gemini(agent_home, "", link_exit=1)
    assert install.run(["install", "gemini"]) == 1
    text = capsys.readouterr().out
    assert "FAILED" in text and "Restart the assistant" not in text and "Not installed" in text


def test_board_numbers_set_the_printed_board():
    v = tools._board_values({"squares_x": 5, "squares_y": 5, "square_size": 9.15, "unit": "cm",
                             "board_numbers": [12]})
    assert v["boards_index"] == [12] and v["number_board"] == 1
    for bad in ({"board_numbers": ["x"]}, {"board_numbers": [1, 2], "boards": 1}):
        with pytest.raises(ToolError):
            tools._board_values({"squares_x": 5, "squares_y": 5, "square_size": 1.0, **bad})


def _board_photo(path: Path, seed: int):
    board = cv2.aruco.CharucoBoard((6, 5), 0.04, 0.03,
                                   cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_1000))
    flat = board.generateImage((600, 500), marginSize=30)
    rng = np.random.default_rng(seed)
    src = np.float32([[0, 0], [600, 0], [600, 500], [0, 500]])
    dst = src * 0.8 + 60 + rng.uniform(-30, 30, (4, 2)).astype(np.float32)
    img = cv2.warpPerspective(flat, cv2.getPerspectiveTransform(src, dst), (720, 620),
                              borderValue=255)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img)


def test_inspect_photos_fills_the_store_from_the_photos_themselves(tmp_path, monkeypatch):
    """inspect_photos links the photos into a folder it removes when it returns; the board
    detection it starts in the background reads the photos themselves, so it never reads a
    removed link, and the calibration that follows finds every photo detected."""
    import threading

    from ds_msp.detect import store

    monkeypatch.setenv(store.ENV, str(tmp_path / "store"))
    returned, real, gone = threading.Event(), store.prefetch, []

    def late_prefetch(paths, *a, **kw):          # the detection runs after the tool returned
        if threading.current_thread().name == "ds-msp-warm-detections":
            assert returned.wait(30)
            gone.extend(p for p in paths if not Path(p).is_file())
        return real(paths, *a, **kw)

    monkeypatch.setattr(store, "prefetch", late_prefetch)
    for c, name in enumerate(("front", "rear")):
        for k in range(6):                       # more than the board check looks at
            _board_photo(tmp_path / "cap" / name / f"shot_{k:02d}.png", 10 * c + k)
    out = tools.inspect_photos(str(tmp_path / "cap"),
                               board={"squares_x": 6, "squares_y": 5, "square_size": 0.04})
    returned.set()
    assert out["board_check"]["found_in"].startswith(("2/", "3/", "4/", "5/", "6/"))
    for t in threading.enumerate():
        if t.name == "ds-msp-warm-detections":
            t.join(60)
    assert gone == []                            # every photo it detects is still there
    assert len([p for p in (tmp_path / "store").rglob("*") if p.is_file()]) == 12


@pytest.mark.req("FR-AGENT-001", "FR-RIG-044")
def test_photos_already_calibrated_return_that_result_and_run_nothing(tmp_path, monkeypatch):
    """The second call on the same photos and settings runs nothing, leaves no folder behind
    and names the first result; ``again`` starts a calibration."""
    from ds_msp.io import results_ledger

    monkeypatch.setenv(results_ledger.ENV, str(tmp_path / "ledger"))
    for c, name in enumerate(("front", "rear")):
        for k in range(8):
            _board_photo(tmp_path / "cap" / name / f"shot_{k:02d}.png", 10 * c + k)
    args = dict(photos=str(tmp_path / "cap"), cameras=["front", "rear"], models=["radtan"],
                board={"squares_x": 6, "squares_y": 5, "square_size": 0.04, "marker_size": 0.03})
    first = tools.calibrate_rig(str(tmp_path / "one"), wait_seconds=0, **args)
    while first["state"] == "running":
        first = tools.job_status(str(tmp_path / "one"), wait_seconds=45)
    assert first["state"] == "finished", first
    st = tools.calibrate_rig(str(tmp_path / "two"), **args)
    assert st["state"] == "already_calibrated" and st["result"] == str(tmp_path / "one")
    assert st["exit_code"] == first["exit_code"] and not (tmp_path / "two").exists()
    (tmp_path / "mine").mkdir()                        # a folder of the user's stays
    assert tools.calibrate_rig(str(tmp_path / "mine"), **args)["state"] == "already_calibrated"
    assert (tmp_path / "mine").is_dir() and not any((tmp_path / "mine").iterdir())
    started = {}
    monkeypatch.setattr(tools.jobs, "start", lambda cmd, out, **kw: started.update(cmd=cmd, **kw))
    monkeypatch.setattr(tools, "_wait_or_background", lambda out, wait: {"state": "running"})
    assert tools.calibrate_rig(str(tmp_path / "two"), again=True, **args)["state"] == "running"
    assert "--again" in started["cmd"] and started["display"].endswith(" --again")
