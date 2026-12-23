"""Simulate a five-camera fisheye rig and calibrate it twice with ds-msp-calibrate-rig.

Capture A is the healthy rig. Capture B is the same rig after camera 3 was knocked
(2 degrees, 15 mm). The verdicts, errors and poses shown in the README hero are whatever
the calibrator reports for these inputs; nothing is typed in by hand.
"""

import json
import subprocess
import sys
import shutil
from pathlib import Path
import cv2
import numpy as np
from ds_msp.models import KannalaBrandtModel

OUT = Path(sys.argv[1])
W, H = 1280, 960
NX, NY, SQ = 9, 7, 0.12  # squares, metres
NOISE, KNOCKED = 0.15, 3  # px, camera index
rng = np.random.default_rng(7)


def rot(axis, deg):
    return cv2.Rodrigues(np.asarray(axis, float) * np.deg2rad(deg))[0]


def rig():
    cams = {}
    for i, (x, yaw) in enumerate([(0, 0), (0.32, 24), (0.60, 48), (-0.32, -24), (-0.60, -48)]):
        T = np.eye(4)
        T[:3, :3] = rot([0, 1, 0], yaw)
        T[:3, 3] = [x, 0, -abs(x) * 0.42]
        cams[i] = T
    return cams  # camera -> rig


models = {
    i: KannalaBrandtModel(405 + 2 * i, 405 + 2 * i, 640 + i, 480 - i, -0.012, 0.004, -0.002, 0.0003)
    for i in range(5)
}
gx, gy = np.meshgrid(np.arange(1, NX) * SQ, np.arange(1, NY) * SQ)
corners = np.c_[gx.ravel(), gy.ravel(), np.zeros(gx.size)]
centre = np.array([NX * SQ / 2, NY * SQ / 2, 0])


def boards(n, phase):
    out = []
    for k in range(n):
        t = 2 * np.pi * k / n + phase
        az = np.deg2rad(62) * np.sin(t)
        d = 1.12 + 0.22 * np.sin(3 * t)
        c = np.array([d * np.sin(az), 0.34 * np.sin(2 * t + 0.5), d * np.cos(az) - 0.15])
        R = (
            rot([0, 1, 0], np.rad2deg(az))
            @ rot([1, 0, 0], 28 * np.sin(5 * t))
            @ rot([0, 1, 0], 28 * np.cos(4 * t))
            @ rot([0, 0, 1], 18 * np.sin(2 * t))
        )
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = c - R @ centre
        out.append(T)
    return out


def capture(name, cams, poses):
    d = OUT / name
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    seen = []
    fs = cv2.FileStorage(str(d / "keypoints.yml"), cv2.FILE_STORAGE_WRITE)
    fs.write("pixel_convention", "pixel_center")
    fs.write("nb_camera", 5)
    for i in range(5):
        fr, pts, ids = [], [], []
        for f, B in enumerate(poses):
            P = (np.linalg.inv(cams[i]) @ B @ np.c_[corners, np.ones(len(corners))].T).T[:, :3]
            uv, ok = models[i].project(P)
            uv = uv + rng.normal(0, NOISE, uv.shape)
            theta = np.arctan2(np.hypot(P[:, 0], P[:, 1]), P[:, 2])
            ok = (
                ok
                & (theta < np.deg2rad(78))
                & (uv > 8).all(1)
                & (uv[:, 0] < W - 8)
                & (uv[:, 1] < H - 8)
            )
            if ok.sum() >= 12:
                fr.append(f)
                pts.append(uv[ok])
                ids.append(np.flatnonzero(ok))
        fs.startWriteStruct(f"camera_{i}", cv2.FileNode_MAP)
        fs.write("img_width", W)
        fs.write("img_height", H)
        for key, vals in (("frame_idxs", fr), ("board_idxs", [0] * len(fr))):
            fs.startWriteStruct(key, cv2.FileNode_SEQ + cv2.FileNode_FLOW)
            [fs.write("", int(v)) for v in vals]
            fs.endWriteStruct()
        for key, arrs in (("pts_2d", pts), ("charuco_idxs", ids)):
            fs.startWriteStruct(key, cv2.FileNode_SEQ)
            for a in arrs:
                fs.startWriteStruct("", cv2.FileNode_SEQ + cv2.FileNode_FLOW)
                [fs.write("", float(v) if key == "pts_2d" else int(v)) for v in np.ravel(a)]
                fs.endWriteStruct()
            fs.endWriteStruct()
        fs.endWriteStruct()
        seen.append(
            dict(
                frames=[int(x) for x in fr],
                ids=[a.tolist() for a in ids],
                uv=[np.round(a, 2).tolist() for a in pts],
            )
        )
    fs.release()
    subprocess.run(
        ["ds-msp-calibrate-rig", "--init-config", str(d / "calib.yml")],
        check=True,
        capture_output=True,
    )
    t = (d / "calib.yml").read_text().splitlines()
    vals = dict(
        number_x_square=NX,
        number_y_square=NY,
        square_size=SQ * 1000,
        distortion_model=1,
        number_camera=5,
        root_path='"None"',
        keypoints_path=f'"{(d / "keypoints.yml").resolve()}"',
        save_path=f'"{(d / "out").resolve()}"',
    )
    t = [next((f"{k}: {v}" for k, v in vals.items() if ln.startswith(k + ":")), ln) for ln in t]
    # The template's MC-Calib-only keys are ignored by ds-msp and each one raises a caution.
    ignored = (
        "resolution_x",
        "resolution_y",
        "refine_corner",
        "min_perc_pts",
        "quaternion_averaging",
        "boards_index",
        "he_approach",
    )
    t = [ln for ln in t if not ln.startswith(ignored)]
    (d / "calib.yml").write_text("\n".join(t) + "\n")
    return seen


def run(name, *extra):
    r = subprocess.run(
        ["ds-msp-calibrate-rig", "--config", str(OUT / name / "calib.yml"), "--quiet", *extra],
        capture_output=True,
        text=True,
    )
    print(name, "exit", r.returncode, r.stderr[-600:])
    return r.returncode


good = rig()
bad = {k: v.copy() for k, v in good.items()}
bad[KNOCKED][:3, :3] = bad[KNOCKED][:3, :3] @ rot([0, 1, 0], -2.0)
bad[KNOCKED][:3, 3] += [-0.009, 0.012, 0]
A, A2, B = boards(72, 0), boards(72, 0.04), boards(72, 0.04)
seen = capture("a", good, A)
capture("a2", good, A2)
capture("b", bad, B)
truth = dict(
    cams={k: v.tolist() for k, v in good.items()},
    knocked=bad[KNOCKED].tolist(),
    boards=[p.tolist() for p in A],
    seen=seen,
    nx=NX,
    ny=NY,
    sq=SQ,
    size=[W, H],
    kb=[models[i].params.tolist() for i in range(5)],
)
(OUT / "truth.json").write_text(json.dumps(truth))
print(run("a", "--set", f"validate_config={(OUT / 'a2/calib.yml').resolve()}"))
shutil.copytree(OUT / "a/out", OUT / "healthy", dirs_exist_ok=True)
print(
    run(
        "a",
        "--set",
        f"validate_config={(OUT / 'b/calib.yml').resolve()}",
        "--set",
        f"save_path={(OUT / 'knocked').resolve()}",
    )
)
