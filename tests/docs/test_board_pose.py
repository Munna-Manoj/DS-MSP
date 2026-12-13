"""Check the interactive board transforms against the photographic observations."""
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from ds_msp.models.ds_math import ds_project, ds_unproject

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.req("NFR-DOCS-001")
@pytest.mark.skipif(not shutil.which("node"), reason="Browser geometry requires Node")
def test_board_pose_trials():
    result = subprocess.run(["node", "--input-type=module"], cwd=ROOT, check=True,
                            capture_output=True, text=True, input="""
import fs from "node:fs";
const js=fs.readFileSync("docs/javascripts/board-lab.js","utf8");
const {poseTrial,sourcePixel}=await import("data:text/javascript,"+encodeURIComponent(js));
const {photos,board,lens}=JSON.parse(fs.readFileSync("docs/assets/optics.json"));
console.log(JSON.stringify(photos.map(photo=>["offset","seed","fit"].map(stage=>{
  const {points}=poseTrial(photo,board,stage);
  return [points,points.map(p=>sourcePixel(lens,p))];
}))));
""")
    data = json.loads((ROOT / "docs/assets/optics.json").read_text())
    params = [data["lens"][k] for k in ("fx", "fy", "cx", "cy", "xi", "alpha")]
    for photo, trials in zip(data["photos"], json.loads(result.stdout), strict=True):
        observed = np.asarray(photo["keypoints_2d"])
        rays, valid = ds_unproject(observed, *params)
        assert valid.all()
        np.testing.assert_allclose(rays, photo["rays"])
        rms = []
        for xyz, pixels in trials:
            grid = np.asarray(xyz).reshape(5, 6, 3)
            for axis in (0, 1):
                np.testing.assert_allclose(np.linalg.norm(np.diff(grid, axis=axis), axis=2), .2)
            u, v, valid = ds_project(np.asarray(xyz), *params)
            assert valid.all()
            np.testing.assert_allclose(np.column_stack((u, v)), pixels)
            rms.append(np.sqrt(np.mean(np.sum((observed-pixels)**2, axis=1))))
        np.testing.assert_allclose(np.asarray(trials[0][0]), np.asarray(trials[1][0])+[.15, 0, 0])
        np.testing.assert_allclose(trials[2][0], photo["points"])
        assert rms[0] > rms[1] > rms[2]


@pytest.mark.req("NFR-DOCS-001")
@pytest.mark.skipif(not shutil.which("node"), reason="Browser geometry requires Node")
def test_axes_follow_perspective_at_each_camera_origin():
    result = subprocess.run(["node", "--input-type=module"], cwd=ROOT, check=True,
                            capture_output=True, text=True, input="""
import fs from "node:fs";
const js=fs.readFileSync("docs/javascripts/coordinate-axes.js","utf8");
const {projectedDirection}=await import("data:text/javascript,"+encodeURIComponent(js));
const a={x:.2,y:-.3,z:-.7};
console.log(JSON.stringify([null,{x:-.05,y:.02,z:-.19},{x:.05,y:.02,z:-.19}]
  .map(p=>projectedDirection(a,p))));
""")
    orthographic, *perspective = json.loads(result.stdout)
    np.testing.assert_allclose(orthographic, [.2, .3])
    for x, direction in zip([-.05, .05], perspective, strict=True):
        origin = np.array([x, .02, -.19])
        end = origin + .01*np.array([.2, -.3, -.7])
        delta = (end[:2]/-end[2] - origin[:2]/-origin[2])*[1, -1]
        np.testing.assert_allclose(delta/np.linalg.norm(delta),
                                   direction/np.linalg.norm(direction))
