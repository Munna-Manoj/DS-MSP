"""Two mistakes in the setup page's source that no server test can see."""
import re
from pathlib import Path

import pytest

WEB = Path(__file__).resolve().parents[2] / "web" / "src"


@pytest.mark.req("FR-UI-023")
def test_no_border_colour_also_reads_as_the_left_edge():
    """Tailwind reads ``border-s-<colour>`` as the inline-start border too, so a Studio colour
    whose name after ``s-`` is also a theme colour paints the left edge of a box differently."""
    theme = {n for n in re.findall(r"--color-([a-z0-9-]+):", (WEB / "index.css").read_text(encoding="utf-8"))
             if not n.startswith("s-")}
    used = set()
    for path in WEB.rglob("*.tsx"):
        used |= set(re.findall(r"\bborder-s-([a-z0-9-]+)", path.read_text(encoding="utf-8")))
    assert used, "the pattern no longer finds Studio borders"
    assert not used & theme


@pytest.mark.req("FR-UI-023")
def test_steps_are_numbered_without_a_gap_and_none_is_always_done():
    page = (WEB / "studio" / "NewRunPage.tsx").read_text(encoding="utf-8")
    shown = sorted({int(n) for n in re.findall(r"<Step n=\{(\d+)\}", page)})
    tracked = [int(n) for n in re.findall(r'\{ id: "[a-z]+", n: (\d+),', page)]
    assert shown == tracked == list(range(1, len(tracked) + 1))
    assert not re.search(r'<Step [^>]*state="done"', page)


@pytest.mark.req("FR-UI-024")
def test_a_single_board_can_be_given_its_printed_number():
    """MC-Calib's single-board sequences use board 12 or 13 of a printed set; without a place to
    say so, no board is found."""
    step = (WEB / "studio" / "setup" / "BoardStep.tsx").read_text(encoding="utf-8")
    at = step.index('<KeyTag name="boards_index" />')
    start = step.rindex('id="board-printed"', 0, at)
    assert "nb > 1 &&" not in step[start:at]


@pytest.mark.req("FR-UI-024")
def test_a_view_that_fails_to_draw_does_not_blank_the_page():
    stage = (WEB / "studio" / "stage" / "Stage.tsx").read_text(encoding="utf-8")
    assert stage.index("<Guard") < stage.index("<RigStage") < stage.index("</Guard>")
    app = (WEB / "App.tsx").read_text(encoding="utf-8")
    assert app.index("<Guard") < app.index("<NewRunPage") < app.index("</Guard>")



@pytest.mark.req("FR-UI-014")
def test_board_check_thumbnail_is_a_photo_that_was_checked():
    step = (WEB / "studio" / "setup" / "BoardStep.tsx").read_text(encoding="utf-8")
    assert "c.sample?.photo ?? c.shown ?? 0" in step



@pytest.mark.req("FR-UI-014")
def test_measured_lenses_summary_names_the_cameras_it_could_not_measure():
    """'Measured 1 of 5 lenses' sat in a green box saying every camera now had the type that
    fits it, while four cards said 'Could not measure this lens'."""
    step = (WEB / "studio" / "setup" / "CameraStep.tsx").read_text(encoding="utf-8")
    at = step.index("title={`Measured ${measured.length} of ${n} lenses`}")
    box = step[step.rindex("<Callout", 0, at):step.index("</Callout>", at)]
    assert "unmeasured.length" in box and "Could not measure ${unmeasured" in box
    assert 'tone={unmeasured.length ?' in box
    assert "Each camera below now has the type" not in box.split("unmeasured.length ?")[0]



@pytest.mark.req("FR-UI-001")
def test_result_header_names_what_its_frame_count_counts():
    """capture.n_frames is the number of moments with a board pose (95 of the 99 moments of the
    5-camera sample rig), not the number of photos."""
    page = (WEB / "studio" / "RunPage.tsx").read_text(encoding="utf-8")
    assert "cap?.n_frames)} frames" not in page
    assert '"Moments used "' in page and '"Photos used "' in page


@pytest.mark.req("FR-UI-011")
def test_measure_my_lenses_sets_the_type_the_measurement_picks():
    """The page decided the type from the width alone (Fisheye at 100 degrees or wider), so a
    wide standard lens got Fisheye whatever the fit said. The measurement's pick is used."""
    step = (WEB / "studio" / "setup" / "CameraStep.tsx").read_text(encoding="utf-8")
    body = step[step.index("export function chosenFor"):step.index("function AdviceLine")]
    assert "return a.pick ?? null;" in body and "100" not in body.split("{", 1)[1]


@pytest.mark.req("FR-UI-011")
def test_measure_my_lenses_asks_for_the_pick_whatever_the_current_type():
    """With a camera already set to Fisheye, the first measurement judged Fisheye only and the
    pick could not become Standard."""
    page = (WEB / "studio" / "NewRunPage.tsx").read_text(encoding="utf-8")
    assert "camera_models: picked }, source), k, choose);" in page
    api = (WEB / "studio" / "api.ts").read_text(encoding="utf-8")
    assert '"api/photos/lens-advice", { values, cam, choose }' in api
