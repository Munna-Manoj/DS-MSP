"""Words and numbers the Studio pages build, checked by running the pages' own TypeScript
helpers in Node (which reads TypeScript without a build) and, where a page only wires a helper
in, by reading the page's source."""
import json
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
