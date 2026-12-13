"""Build the measured examples for the visual guides (NFR-DOCS-001).

Run python -m tools.build_field_examples datasets/tumvi with the calibration
and room1 512 sequences. See the example files page for data attribution.
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml
from aprilgrid import Detector
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from ds_msp.calib.targets import AprilGridTarget
from ds_msp.detect.detect import _detect_union, _load_gray_u8
from ds_msp.models import DoubleSphereModel, KannalaBrandtModel

OUT = Path(__file__).resolve().parents[1] / "docs/assets/field"


def save(name, data):
    (OUT / name).write_text(json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n")


def save_image(name, image, quality=95):
    if not cv2.imwrite(str(OUT / name), image, [cv2.IMWRITE_JPEG_QUALITY, quality]):
        raise OSError(name)


def unit(x):
    return x / np.linalg.norm(x)


def pose(camera, points, pixels):
    """Aim at the board for initialization, then minimize raw KB pixel residuals."""
    rays, valid = camera.unproject(pixels)
    z = unit(rays.mean(axis=0))
    x = unit(np.cross([0, 1, 0], z))
    R = np.array([x, np.cross(z, x), z])
    q = rays @ R.T
    if not valid.all() or q[:, 2].min() <= 0:
        raise ValueError("Cannot initialize on one tangent plane")
    ok, r, t = cv2.solvePnP(points, q[:, :2] / q[:, 2:], np.eye(3), None)
    if not ok:
        raise ValueError("Pose seed failed")
    seed = np.r_[Rotation.from_matrix(R.T @ cv2.Rodrigues(r)[0]).as_rotvec(), R.T @ t.ravel()]

    def residual(p):
        xy, good = camera.project(Rotation.from_rotvec(p[:3]).apply(points) + p[3:])
        if not good.all():
            raise ValueError("Invalid projection")
        return (xy - pixels).ravel()

    fit = least_squares(residual, seed, loss="cauchy", f_scale=0.8)
    if not fit.success:
        raise ValueError(fit.message)
    return np.column_stack([Rotation.from_rotvec(fit.x[:3]).as_matrix(), fit.x[3:]])


def grids(sequence):
    chain = yaml.safe_load((sequence / "dso/camchain.yaml").read_text())
    target = AprilGridTarget()
    detector = Detector("t36h11")
    paths = sorted((sequence / "mav0/cam0/data").glob("*.png"))
    rows = []
    for index in (316, 158, 276):
        views = []
        for name in ("cam0", "cam1"):
            image = _load_gray_u8(str(sequence / "mav0" / name / "data" / paths[index].name))
            save_image(f"{index}-{name}.png", image)
            single = _detect_union(detector, image, (1,))
            multi = _detect_union(detector, image, (1, 2, 3))
            row = chain[name]
            camera = KannalaBrandtModel(*row["intrinsics"], *row["distortion_coeffs"])
            ids = sorted(multi)
            xy = np.concatenate([multi[i] for i in ids]).astype(float)
            points = np.concatenate([target.object_points(i) for i in ids])
            P = pose(camera, points, xy)
            pred, valid = camera.project(points @ P[:, :3].T + P[:, 3])
            if not valid.all():
                raise ValueError("Projection outside model")
            views.append(
                dict(
                    native=sorted(single),
                    ids=ids,
                    uv=xy.round(3).tolist(),
                    predicted=pred.round(3).tolist(),
                    pose=P.tolist(),
                )
            )
            print(index, name, len(single), len(ids), np.median(np.linalg.norm(pred - xy, axis=1)))
        rows.append(dict(frame=index, stamp=paths[index].stem, views=views))
    save(
        "grid.json",
        dict(
            frames=rows,
            transform=chain["cam1"]["T_cn_cnm1"],
            corners=target.all_object_points().reshape(36, 4, 3).tolist(),
        ),
    )


def losses():
    data = json.loads((OUT.parent / "optics.json").read_text())
    camera = DoubleSphereModel(
        **{k: data["lens"][k] for k in ("fx", "fy", "cx", "cy", "xi", "alpha")}
    )
    photo = data["photos"][0]
    uv = np.array(photo["keypoints_2d"])
    xyz = np.array(photo["points"])
    rows = []
    for offset in (0, 2, 5, 10, 20, 40):
        changed = uv.copy()
        changed[0, 0] += offset

        def residual(p, observed=changed):
            projected, valid = camera.project(Rotation.from_rotvec(p[:3]).apply(xyz) + p[3:])
            if not valid.all():
                raise ValueError("Invalid projection")
            return (projected - observed).ravel()

        row = dict(offset=offset)
        for loss in ("linear", "huber", "cauchy"):
            fit = least_squares(residual, np.zeros(6), loss=loss, f_scale=1.0)
            if not fit.success:
                raise ValueError(fit.message)
            row[loss] = (changed + fit.fun.reshape(-1, 2)).round(5).tolist()
        rows.append(row)
    save("loss.json", rows)


def motion(sequence):
    paths = sorted((sequence / "mav0/cam0/data").glob("*.png"))
    gt = np.loadtxt(sequence / "dso/gt_imu.csv", delimiter=",")
    chain = yaml.safe_load((sequence / "dso/camchain.yaml").read_text())
    imu_from_camera = np.linalg.inv(chain["cam0"]["T_cam_imu"])
    poses = []
    for path in paths:
        k = np.argmin(np.abs(gt[:, 0] - int(path.stem)))
        if abs(gt[k, 0] - int(path.stem)) > 6000000:
            continue
        T = np.eye(4)
        T[:3, 3] = gt[k, 1:4]
        T[:3, :3] = Rotation.from_quat(gt[k, [5, 6, 7, 4]]).as_matrix()
        poses.append((path, T @ imu_from_camera))
    ref = np.linalg.inv(poses[0][1])
    indices = np.linspace(0, len(poses) - 1, 32).round().astype(int)
    frames = []
    orb = cv2.ORB_create(nfeatures=900)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    for n, index in enumerate(indices):
        path, T = poses[index]
        gray = cv2.imread(str(path), 0)
        save_image(f"room-{n}.jpg", gray)
        keypoints, descriptors = orb.detectAndCompute(gray, None)
        if n == 0:
            first, features = keypoints, descriptors
        matches = sorted(matcher.match(features, descriptors), key=lambda x: x.distance)[:50]
        pairs = [[*first[m.queryIdx].pt, *keypoints[m.trainIdx].pt, m.distance] for m in matches]
        frames.append(
            dict(
                stamp=path.stem,
                pose=(ref @ T).round(7).tolist(),
                matches=np.round(pairs, 2).tolist(),
            )
        )
    save("room.json", frames)
    tracked_clips(poses)


def tracked_clips(poses):
    """Follow individual image features independently of the reference poses."""
    # Retain the reference world orientation (Z up), shifting only the origin.
    for start in (160, 380):
        clip = poses[start : start + 81]
        if len(clip) != 81 or any(
            int(b[0].stem) - int(a[0].stem) > 60000000 for a, b in zip(clip, clip[1:])
        ):
            raise ValueError("Incomplete Room 1 clip")
        ref = np.linalg.inv(clip[0][1])
        sheet = np.empty((2880, 2880), np.uint8)
        samples = []
        previous = None
        for i, (path, T) in enumerate(clip):
            gray = cv2.imread(str(path), 0)
            y, x = divmod(i, 9)
            sheet[320 * y : 320 * y + 320, 320 * x : 320 * x + 320] = cv2.resize(
                gray, (320, 320), interpolation=cv2.INTER_AREA
            )
            if i == 0:
                xy = cv2.goodFeaturesToTrack(gray, 150, 0.003, 18, blockSize=7)
                ids = np.arange(len(xy))
            elif len(xy):
                options = dict(winSize=(21, 21), maxLevel=3)
                moved, ok, _ = cv2.calcOpticalFlowPyrLK(previous, gray, xy, None, **options)
                back, valid, _ = cv2.calcOpticalFlowPyrLK(gray, previous, moved, None, **options)
                inside = ((moved >= 0) & (moved < 512)).all(axis=2)
                keep = (
                    ok.astype(bool)
                    & valid.astype(bool)
                    & inside
                    & (np.linalg.norm(back - xy, axis=2) < 1)
                ).ravel()
                xy, ids = moved[keep], ids[keep]
            previous = gray
            tracks = {int(k): pt.astype(float).round(2).tolist() for k, pt in zip(ids, xy[:, 0])}
            samples.append(dict(stamp=path.stem, pose=(ref @ T).round(7).tolist(), tracks=tracks))
        save(f"clip-{start}.json", dict(frames=samples, basis=clip[0][1][:3, :3].tolist()))
        save_image(f"clip-{start}.jpg", sheet, quality=85)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    OUT.mkdir(exist_ok=True)
    grids(root / "dataset-calib-cam1_512_16")
    motion(root / "dataset-room1_512_16")
    losses()
