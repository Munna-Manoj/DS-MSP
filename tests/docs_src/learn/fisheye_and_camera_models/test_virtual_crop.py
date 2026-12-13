"""Compare browser crops with the DS-MSP source model and NumPy example."""
import json
import shutil
import subprocess

import cv2
import numpy as np
import pytest

from docs_src.learn.fisheye_and_camera_models.virtual_crop import ROOT, crop_camera, main, render
from ds_msp.models import DoubleSphereModel

pytestmark = pytest.mark.req("NFR-DOCS-002")


def test_virtual_image(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    main()
    assert capsys.readouterr().out.splitlines() == [
        "Focal length 556.89 px", "Fitted pixel 43.91, 73.62", "Depth as range error 159.58 mm"]
    image = cv2.imread("board-crop.png", cv2.IMREAD_UNCHANGED)
    assert image.shape == (512, 512, 4)
    assert image[..., 3].mean() > 240 and image[..., 0].std() > 10


@pytest.mark.skipif(not shutil.which("node"), reason="Browser math requires Node")
def test_box_only_and_depth_conventions():
    result = subprocess.run(["node", "--input-type=module"], cwd=ROOT, check=True,
                            capture_output=True, text=True, input="""
import fs from "node:fs";
const js=fs.readFileSync("docs/javascripts/board-lab.js","utf8");
const {representation,lift}=await import("data:text/javascript,"+encodeURIComponent(js));
const {photos,lens}=JSON.parse(fs.readFileSync("docs/assets/optics.json"));
const rows=[];
for(const [frame,photo] of photos.entries()) for(const [i,p] of photo.points.entries()){
  for(const [policy,margin] of [["edges",.02],["edges",.15],["edges",.45],["angular",.15],["span",.15]])
  for(const box of [-1,i]){
    const v=representation("crop",lens,{keypoints_2d:photo.keypoints_2d},0,margin,box,policy);
    const z=v.R[2].reduce((s,x,j)=>s+x*p[j],0), uv=v.pixel(p);
    rows.push([frame,i,v.box,policy,margin,v.f,v.R,uv,lift(v,uv,z,"depth"),
      lift(v,uv,Math.hypot(...p),"range"),lift(v,uv,z,"range")]);
  }
}
console.log(JSON.stringify(rows));
""")
    data = json.loads((ROOT/"docs/assets/optics.json").read_text())
    cam = DoubleSphereModel(**{k: data["lens"][k] for k in ("fx", "fy", "cx", "cy", "xi", "alpha")})
    rows = json.loads(result.stdout)
    assert len(rows) == 600
    for frame, i, box, policy, margin, focal, axes, pixel, depth, distance, wrong in rows:
        K, R = crop_camera(cam, box, margin, policy)
        point = data["photos"][frame]["points"][i]
        np.testing.assert_allclose(R, axes, atol=1e-13)
        np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-13)
        assert np.linalg.det(R) == pytest.approx(1)
        assert focal == pytest.approx(K[0, 0], abs=1e-9)
        projected = K @ R @ point
        np.testing.assert_allclose(projected[:2]/projected[2], pixel, atol=1e-9)
        np.testing.assert_allclose([depth, distance], [point, point], rtol=0, atol=1e-12)
        assert np.linalg.norm(np.subtract(wrong, point)) == pytest.approx(
            np.linalg.norm(point) - projected[2], abs=1e-12)


def test_invalid_corner_does_not_block_angular_crop():
    data = json.loads((ROOT/"docs/assets/optics.json").read_text())
    cam = DoubleSphereModel(**{k: data["lens"][k] for k in ("fx", "fy", "cx", "cy", "xi", "alpha")})
    box = [100, 120, 500, 520]
    rays, valid = cam.unproject(np.array([[100., 120], [300, 320], [100, 320],
                                         [300, 120], [500, 320], [300, 520]]))
    assert valid.tolist() == [False, True, True, True, True, True]
    assert rays[2, 2] < 0
    K, rotation = crop_camera(cam, box, policy="angular")
    assert (rays[1:] @ rotation.T)[:, 2].min() > 0
    theta = np.max(np.arccos(rays[2:] @ rays[1]))
    assert K[0, 0] == pytest.approx(256/(1.2*np.tan(theta/1.1)))
    image = cv2.imread(str(ROOT / data["photos"][0]["file"]))
    crop = render(image, cam, K, rotation)
    assert np.count_nonzero(crop[:, :, 3]) == 245729
    with pytest.raises(ValueError):
        crop_camera(cam, box, policy="edges")


@pytest.mark.parametrize("frame", [0, 1])
def test_angular_crop_preserves_observations_but_can_clip_box(frame):
    data = json.loads((ROOT / "docs/assets/optics.json").read_text())
    camera = DoubleSphereModel(**{k: data["lens"][k] for k in ("fx", "fy", "cx", "cy", "xi", "alpha")})
    pixels = np.array(data["photos"][frame]["keypoints_2d"])
    left, top = pixels.min(axis=0)
    right, bottom = pixels.max(axis=0)
    K, R = crop_camera(camera, [left, top, right, bottom])
    rays, valid = camera.unproject(np.vstack([pixels, [left, top], [left, bottom], [(left+right)/2, (top+bottom)/2]]))
    assert valid.all()
    h = rays @ R.T @ K.T
    assert (h[:, 2] > 0).all()
    uv = h[:, :2] / h[:, 2:]
    np.testing.assert_allclose(uv[-1], [255.5, 255.5], atol=1e-10)
    assert ((uv[:30] >= 0) & (uv[:30] <= 511)).all()
    assert (uv[30:32, 0] < 0).all()
