"""Cross-check the stereo browser math against the saved TUM-VI solution."""
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from ds_msp.models import KannalaBrandtModel

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "docs/assets/stereo"


@pytest.mark.req("NFR-DOCS-001")
def test_stereo_pose_and_landmarks():
    data = json.loads((ASSETS / "tracks.json").read_text())
    tracks = np.asarray(data["points"])
    cloud = np.fromfile(ASSETS / "room.bin", dtype="<f4").reshape(-1, 4)
    assert len(cloud) == data["dense"] and np.isfinite(cloud).all()
    left, right = [KannalaBrandtModel(*params) for params in data["cameras"]]
    xyz = tracks[:, 4:7]
    source = (xyz - data["center"]) @ np.array(data["rotation"]).T
    for camera, points, obs in [(left, xyz, tracks[:, :2]), (right, source, tracks[:, 2:4])]:
        uv, valid = camera.project(points)
        assert valid.all()
        assert np.linalg.norm(uv - obs, axis=1).max() < .601
    assert tracks.shape == (516, 7)


@pytest.mark.req("NFR-DOCS-001")
@pytest.mark.skipif(not shutil.which("node"), reason="JS numerical checks require Node")
def test_browser_stereo_geometry():
    result = subprocess.run(["node", "--input-type=module"], cwd=ROOT, check=True,
                            capture_output=True, text=True, input="""
import fs from "node:fs";
const js=fs.readFileSync("docs/javascripts/stereo-space.js","utf8");
const {project,bearing,sensitivity,intersect}=await import("data:text/javascript,"+encodeURIComponent(js));
const data=JSON.parse(fs.readFileSync("docs/assets/stereo/tracks.json"));
let px=0, metric=0;
for (const row of data.points) {
  const {points,rejected}=sensitivity(data,row,0,0,0);
  if(rejected || points.length!==81) throw Error("missing nominal match");
  metric=Math.max(metric,Math.hypot(...points[0].map((x,i)=>x-row[4+i])));
  data.cameras.forEach((k,j)=>{
    const uv=row.slice(2*j,2*j+2);
    const p=project(k,bearing(k,uv));
    px=Math.max(px,Math.hypot(p[0]-uv[0],p[1]-uv[1]));
  });
}
if(intersect([0,0,1],[0,0,1],[1,0,0])) throw Error("parallel rays");
const row=data.points[4];
row[2]+=1;
const shifted=Math.hypot(...sensitivity(data,row,0,0,0).points[0]);
console.log(JSON.stringify({px,metric,shifted}));
""")
    errors = json.loads(result.stdout)
    assert errors["px"] < 1e-7
    assert errors["metric"] < 1e-5
    assert errors["shifted"] == pytest.approx(1.670, abs=.0005)


@pytest.mark.req("NFR-DOCS-001")
def test_dense_surface_native_support_and_range_agreement():
    data = json.loads((ASSETS / "tracks.json").read_text())
    depth = np.fromfile(ASSETS / "range-mm.bin", dtype="<u2").reshape(512, 512) / 1000
    row, col = np.nonzero(depth)
    assert len(row) == 247221
    left, right = [KannalaBrandtModel(*params) for params in data["cameras"]]
    rays, valid = left.unproject(np.column_stack((col, row)))
    assert valid.all()
    xyz = rays * depth[row, col, None]
    uv, ok = right.project((xyz - data["center"]) @ np.asarray(data["rotation"]).T)
    assert ok.all()
    assert np.all((uv >= -.1) & (uv <= 511.1))
    tracks = np.asarray(data["points"])
    measured = depth[tracks[:, 1].astype(int), tracks[:, 0].astype(int)]
    keep = measured > 0
    assert keep.sum() == 502
    difference = np.abs(measured[keep] - np.linalg.norm(tracks[keep, 4:7], axis=1))
    assert np.median(difference) == pytest.approx(.068, abs=.0005)


@pytest.mark.req("NFR-DOCS-001")
def test_sweep_replay_uses_native_track_costs():
    from ds_msp.stereo import inverse_depth_samples

    data = json.loads((ASSETS / "tracks.json").read_text())
    scores = np.fromfile(ASSETS / "track-scores.bin", dtype="<f4").reshape(len(data["points"]), 96)
    assert (scores >= 0).all() and np.isfinite(scores).any(axis=1).all()
    first = 4
    distances = inverse_depth_samples(.4, 8, 96)
    assert distances[scores[first].argmin()] == pytest.approx(1.481, abs=.0005)
    x, y = data["points"][first][:2]
    depth = np.fromfile(ASSETS / "range-mm.bin", dtype="<u2").reshape(512, 512)
    assert depth[int(y), int(x)] == 1507
