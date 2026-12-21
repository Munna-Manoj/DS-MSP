"""Words and numbers the Studio pages build, checked by running the pages' own TypeScript
helpers in Node (which reads TypeScript without a build) and, where a page only wires a helper
in, by reading the page's source."""
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

WEB = Path(__file__).resolve().parents[2] / "web" / "src"
NODE = shutil.which("node")


def ts(module: str, expr: str):
    """``expr`` evaluated in Node with ``web/src/<module>`` imported as ``m``, read back as JSON."""
    if NODE is None:
        pytest.skip("node is not installed")
    code = f"import * as m from {json.dumps((WEB / module).as_uri())}; console.log(JSON.stringify({expr}));"
    r = subprocess.run([NODE, "--input-type=module", "-e", code], capture_output=True, text=True,
                       timeout=60)
    if r.returncode and "ERR_UNKNOWN_FILE_EXTENSION" in r.stderr:
        pytest.skip("this Node cannot read TypeScript")
    if r.returncode and "Cannot find package" in r.stderr:
        pytest.skip("the web dependencies are not installed (npm ci in web/)")
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def page(name: str) -> str:
    return (WEB / "studio" / name).read_text(encoding="utf-8")


@pytest.mark.req("FR-UI-008")
def test_the_job_page_and_the_result_page_give_the_same_error():
    """Both pages lead with the median and the 95th percentile of the result's errors; the job
    page no longer calls the last bundle-adjustment RMS the worst camera's typical error."""
    assert ts("studio/format.ts", "m.typicalError({median: 0.3106, p95: 0.9322})") == \
        "typical error 0.31 px, 95% under 0.93 px"
    assert ts("studio/format.ts", "m.typicalError(null)") == "typical error —, 95% under —"
    job, run = page("JobPage.tsx"), page("RunPage.tsx")
    assert "typicalError(job.errors_px)" in job and "final_rms" not in job
    assert "typicalError(doc.report.overall_errors_px)" in run


@pytest.mark.req("FR-UI-001", "FR-UI-009")
def test_pair_uncertainty_is_in_one_unit_on_the_whole_result_page():
    """The 3D panel and the pair table show the same position 1-sigma in the same unit: the
    unit chosen once for the square size is shared by every view of the page."""
    got = ts("studio/stage/units.ts",
             "[m.currentUnit(), (m.chooseUnit('m'), m.currentUnit()), m.length(0.000883, m.currentUnit()),"
             " m.length(0.000883, '?'), m.unitNote('m'), m.unitNote('?')]")
    assert got[:4] == ["?", "m", "0.88 mm", "0.0009 units"]
    assert got[4] is None and "square size" in got[5]
    table = page("LinksTable.tsx")
    assert "useUnit()" in table and "length(p.pos, unit)" in table
    # the same (Student-t widened) 1-sigma the 3D panel and the decision use
    assert "centre_sigma_t ?? " in table and "rotation_sigma_deg_t ?? " in table


@pytest.mark.req("FR-UI-025")
def test_a_count_of_one_camera_is_singular():
    """The Export result picker said "1 cameras · kb"."""
    assert ts("studio/format.ts", "[m.count(1, 'camera'), m.count(2, 'camera'), m.count(null, 'camera')]") == \
        ["1 camera", "2 cameras", "? cameras"]
    for name in ("ExportPage.tsx", "NewRunPage.tsx", "JobPage.tsx"):
        assert not re.search(r"n_cameras[^}]*\} cameras|scene\.cameras\} cameras", page(name)), name


@pytest.mark.req("FR-UI-025")
def test_an_export_job_page_is_under_the_export_tab():
    """The top bar highlighted New calibration on an export's job page."""
    got = ts("studio/nav.ts", "[m.tabOf('job', 'export'), m.tabOf('job', 'rig'), m.tabOf('job', null),"
             " m.tabOf('live'), m.tabOf('repeat'), m.tabOf('export'), m.tabOf('convert')]")
    assert got == ["export", "new", None, "new", "runs", "export", "convert"]
    got = ts("studio/nav.ts", "(m.showJobKind('0:a', 'export'), [m.shownJobKind('0:a'), m.shownJobKind('0:b')])")
    assert got == ["export", None]
    app = (WEB / "App.tsx").read_text(encoding="utf-8")
    assert "tabOf(" in app and 'route.page === "job" || route.page === "live"' not in app
    assert "showJobKind(" in page("JobPage.tsx")


@pytest.mark.req("FR-UI-038")
def test_the_terminal_conversion_is_whole_and_copyable():
    """The Convert panel's command was one unwrapped line cut at the box edge
    ("--output ds.js"), with nothing to copy it by."""
    assert ts("studio/format.ts", "[m.convertCommand('radtan', null), m.convertCommand('ds', 185)]") == [
        "ds-msp convert --lensinfo lensinfo.dsl --to radtan --output radtan.json",
        "ds-msp convert --lensinfo lensinfo.dsl --to ds --max-fov 185 --output ds.json"]
    lens = page("LensPrint.tsx")
    at = lens.index("The same conversion from a terminal")
    box = lens[at:lens.index("</div>\n    </div>", at)]
    assert "<CopyLine text={convertCommand(" in box and "whitespace-nowrap" not in box
    ui = page("ui.tsx")
    copy = ui[ui.index("export function CopyLine"):]
    assert "whitespace-pre-wrap" in copy and "<Breakable text={text} />" in copy
    assert "overflow-x-auto" not in copy[:copy.index("</pre>")]


@pytest.mark.req("FR-UI-001", "FR-UI-004")
def test_technical_details_give_a_check_s_outcome_not_its_setting():
    """A stereo result said "Nothing to fix" while Technical details listed "Lens check: warn":
    ``lens_gate`` is the setting (off, warn or refuse), and the check had passed
    (``lens.failed`` empty)."""
    got = ts("studio/format.ts", "[m.checkLine('warn', []), m.checkLine('refuse', []),"
             " m.checkLine('warn', ['1']), m.checkLine('refuse', ['0', '2']), m.checkLine('off', null),"
             " m.checkLine('warn', undefined), m.checkLine(undefined, undefined)]")
    assert got == ["passed (a failure would warn)", "passed (a failure would refuse the result)",
                   "failed for cam01 (warned)", "failed for cam00, cam02 (result refused)", "off",
                   "not recorded (set to warn)", None]
    details = page("TechDetails.tsx")
    assert '["Lens check", acc?.lens_gate]' not in details
    assert "checkLine(acc?.lens_gate, acc?.lens" in details and "checkLine(acc?.crossval_gate, acc?.crossval" in details


@pytest.mark.req("FR-UI-022")
def test_the_pair_table_counts_one_pair_in_the_singular():
    """A stereo result read "1 pairs, weakest first" above its pair table."""
    assert ts("studio/format.ts", "[m.count(1, \"pair\"), m.count(3, \"pair\")]") == ["1 pair", "3 pairs"]
    table = page("LinksTable.tsx")
    assert "pairs.length} pairs, weakest" not in table
    assert "count(pairs.length, \"pair\")}, weakest first" in table


@pytest.mark.req("FR-UI-014")
def test_prose_wraps_at_spaces_and_paths_only_after_a_slash_or_hyphen():
    """The live Calibrate card read "an existing one is ne / ver replaced" and the export name
    hint "calib-guide-f / ix": both sat in elements set to break anywhere."""
    assert ts("studio/format.ts", "[m.pathPieces('/tmp/calib-guide-fix'), m.pathPieces('Cam_000.dsl'),"
              " m.pathPieces('a//b--c/'), m.pathPieces('')]") == [
        ["/", "tmp/", "calib-", "guide-", "fix"], ["Cam_000.dsl"], ["a//", "b--", "c/"], [""]]
    studio = WEB / "studio"
    for path in sorted(studio.rglob("*.tsx")):
        text = path.read_text(encoding="utf-8")
        assert "break-all" not in text, path.name
        assert "overflow-wrap:anywhere" not in text, path.name
    ui = page("ui.tsx")
    assert "<wbr />" in ui[ui.index("export function Breakable"):]
    kit = page("setup/kit.tsx")
    assert "<Breakable text={children} />" in kit[kit.index("export function Mono"):]
    live = page("LivePage.tsx")
    assert '<div className="text-[14px]">Result folder: <Mono>' in live
    for name in ("NewRunPage.tsx", "ExportPage.tsx"):
        assert "<Breakable text={roots[0].path} />" in page(name)


@pytest.mark.req("FR-UI-011")
def test_the_measure_button_shows_it_runs_until_every_lens_is_measured():
    """The button read "Measure again" as soon as the first of two lenses was measured, while
    the second was still being measured."""
    assert ts("studio/format.ts", "[m.measureLabel(false, 0), m.measureLabel(true, 0),"
              " m.measureLabel(true, 1), m.measureLabel(false, 2)]") == [
        "Measure my lenses", "Measuring the lenses…", "Measuring the lenses…", "Measure again"]
    step = page("setup/CameraStep.tsx")
    assert "busy={measuring}>{measureLabel(measuring, measured.length)}</Button>" in step


@pytest.mark.req("FR-ADAPT-003", "FR-UI-038")
def test_the_terminal_conversion_names_the_file_that_was_opened():
    """The command always said --lensinfo lensinfo.dsl, whatever file the lens came from."""
    got = ts("studio/format.ts", "[m.convertCommand(\"ds\", null, \"Cam_000.dsl\"),"
             " m.convertCommand(\"kb\", null, \"lens_share_small.jpg\"),"
             " m.convertCommand(\"ds\", null, \"my lens (2).png\"), m.convertCommand(\"ds\", null, \"it's.dsl\"),"
             " m.convertCommand(\"ds\", null)]")
    assert got == [
        "ds-msp convert --lensinfo Cam_000.dsl --to ds --output ds.json",
        "ds-msp convert --lensinfo lens_share_small.jpg --to kb --output kb.json",
        "ds-msp convert --lensinfo 'my lens (2).png' --to ds --output ds.json",
        "ds-msp convert --lensinfo 'it'\\''s.dsl' --to ds --output ds.json",
        "ds-msp convert --lensinfo lensinfo.dsl --to ds --output ds.json"]
    lens = page("LensPrint.tsx")
    assert "convertCommand(target, maxFov, fileName ?? undefined)" in lens
    assert "fileName={fileName}" in page("ConvertPage.tsx")
    assert "fileName={shown.dsl.split(\"/\").pop()}" in page("LensPrints.tsx")


@pytest.mark.req("FR-UI-004", "FR-RIG-024")
def test_physical_accuracy_states_whether_it_was_measured():
    """A result with no reference poses read "Physical accuracy: not accepted" next to "Every
    check passed": accuracy_status is NOT_ACCEPTED whenever nothing was evaluated."""
    got = ts("studio/format.ts", "[m.accuracyLine({accuracy_status: \"NOT_ACCEPTED\", accuracy_evaluation_status: \"NOT_EVALUATED\"}),"
             " m.accuracyLine({accuracy_status: \"PASS\", accuracy_evaluation_status: \"EVALUATED\", limit_checks: {all_pass: true}}),"
             " m.accuracyLine({accuracy_status: \"NOT_ACCEPTED\", accuracy_evaluation_status: \"EVALUATED\", limit_checks: {all_pass: false}}),"
             " m.accuracyLine({accuracy_status: \"NOT_ACCEPTED\", accuracy_evaluation_status: \"EVALUATED\", limit_checks: {status: \"NOT_CONFIGURED\", all_pass: null}}),"
             " m.accuracyLine({accuracy_status: \"NOT_ACCEPTED\"}), m.accuracyLine(undefined)]")
    assert got == ["not measured (no reference poses given)",
                   "passed (within the limits, against reference poses)",
                   "not accepted (outside the limits, against reference poses)",
                   "measured against reference poses (no limits given)",
                   "not accepted", None]
    details = page("TechDetails.tsx")
    assert "[\"Physical accuracy\", accuracyLine(acc) ?? undefined]" in details


@pytest.mark.req("FR-UI-009")
def test_the_rig_player_counts_moments_the_shown_camera_saw():
    """A rig result header said "Moments used 95" while its player said "Photo 1 of 35": the
    player steps through the moments the selected camera saw the board (35 of 95 for cam00
    of the rig sample)."""
    assert ts("studio/format.ts", "[m.playerWords(\"0\"), m.playerWords(null)]") == [
        {"noun": "Moment", "where": " where cam00 sees the board"}, {"noun": "Photo", "where": ""}]
    timeline = page("stage/Timeline.tsx")
    assert "{words.noun} <b className=\"text-white\">{index + 1}</b> of {frames.length}{words.where}" in timeline
    assert "Go to the worst {words.noun.toLowerCase()} (" in timeline
    assert "rigCam={single ? null : cam}" in page("stage/Stage.tsx")


@pytest.mark.req("FR-UI-001", "FR-UI-009")
def test_a_result_shows_lengths_in_the_unit_it_records():
    """A stereo result read "0.7001 units" in a fresh browser although metres were chosen at
    setup: setup now sends that unit as the config's length_unit, and the result page shows
    lengths in the unit the result records, without saving it as this browser's choice."""
    got = ts("studio/stage/units.ts",
             "[m.recordedUnit({report: {length_unit: 'm'}, manifest: null}),"
             " m.recordedUnit({report: {}, manifest: {configuration: {resolved: {length_unit: 'mm'}}}}),"
             " m.recordedUnit({report: {}, manifest: {configuration: {resolved: {length_unit: ''}}}}),"
             " m.recordedUnit({report: {length_unit: 'scene_unit'}, manifest: null}),"
             " m.currentUnit(),"
             " (m.showRecordedUnit('m'), [m.currentUnit(), m.length(0.7001, m.currentUnit())]),"
             " (m.showRecordedUnit(null), m.currentUnit())]")
    assert got == ["m", "mm", None, None, "?", ["m", "700 mm"], "?"]
    run = page("RunPage.tsx")
    assert "showRecordedUnit(recordedUnit(doc))" in run
    setup = page("NewRunPage.tsx")
    assert 'if (unit !== "?") out.length_unit = unit;' in setup
    assert "showRecordedUnit(null)" in setup


@pytest.mark.req("FR-UI-009")
def test_the_3d_caption_names_a_moment_on_a_rig_and_a_photo_for_one_camera():
    """The rig player steps through moments, but the 3D caption still said "the target was in
    the selected photo". A rig caption now says "moment"; one camera keeps "photo"."""
    got = ts("studio/format.ts", "[m.boardCaption(true, true), m.boardCaption(false, true),"
             " m.boardCaption(true, false), m.boardCaption(false, false)]")
    assert got == [
        "The boards are where the target was in the selected moment, each outlined in its colour.",
        "The boards are where the target was in the selected photo, each outlined in its colour.",
        "No board position is recorded for this moment.",
        "No board position is recorded for this photo."]
    stage = page("stage/RigStage.tsx")
    assert "boardCaption(rig, !!board)" in stage and "in the selected photo" not in stage
    assert "rig={!single}" in page("stage/Stage.tsx")


@pytest.mark.req("FR-RIG-043")
def test_the_result_page_names_cameras_as_the_user_does():
    """The result page labelled every camera cam00, cam01... although the report carries the
    user's names (report.camera_names): while a result is open its labels read those names, a
    camera with no name keeps its number, and after the page closes the numbers come back."""
    got = ts("studio/format.ts", "[m.camName('0'), (m.showCameraNames({'0': 'front_left', '2': 'rear'}),"
             " [m.camName('0'), m.camName(1), m.camName('2'), m.checkLine('warn', ['0', '2'])]),"
             " (m.showCameraNames(null), m.camName('0'))]")
    assert got == ["cam00", ["front_left", "cam01", "rear", "failed for front_left, rear (warned)"],
                   "cam00"]
    run = page("RunPage.tsx")
    assert "showCameraNames(doc?.report.camera_names)" in run
    assert "useEffect(() => () => showCameraNames(null), [])" in run
