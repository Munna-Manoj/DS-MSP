"""Collect the simulated capture and the two calibration reports into scene.json."""

import json
import sys
from pathlib import Path
import cv2
import numpy as np

root = Path(sys.argv[1])
t = json.loads((root / "truth.json").read_text())
fs = cv2.FileStorage(str(root / "healthy/calibrated_cameras_data.yml"), cv2.FILE_STORAGE_READ)
est = {}
for i in range(5):
    P = fs.getNode(f"camera_{i}").getNode("camera_pose_matrix").mat()
    P = P.copy()
    P[:3, 3] /= 1000
    if np.linalg.norm(P[:3, 3] - np.array(t["cams"][str(i)])[:3, 3]) > 0.01:
        P = np.linalg.inv(P)
    assert np.linalg.norm(P[:3, 3] - np.array(t["cams"][str(i)])[:3, 3]) < 0.001
    est[i] = P.tolist()
rep = {
    k: json.loads((root / k / "calibration_report.json").read_text())
    for k in ("healthy", "knocked")
}


def line(k, start):
    return next(
        line.strip()
        for line in (root / k / "evaluation.txt").read_text().splitlines()
        if line.strip().startswith(start)
    )


t.update(
    cams=est,
    text={
        k: dict(
            result=line(k, "RESULT:"),
            fit=line(k, "fit to the images"),
            rep=line(k, "repeatability (2nd"),
        )
        for k in rep
    },
)
# the report names the knocked camera: "camera 3 moved ..." or, with camera names, "camera Cam_004 moved ..."
ev = (root / "knocked" / "evaluation.txt").read_text().splitlines()
t["text"]["knocked"]["moved"] = next(
    line.strip() for line in ev if line.strip().startswith("camera ") and " moved " in line
)
t.pop("seen")
print(json.dumps(t["text"], indent=1))
Path("scene.json").write_text(json.dumps(t))
d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
b = cv2.aruco.CharucoBoard((9, 7), 1.0, 0.72, d)
cv2.imwrite("board.png", b.generateImage((1440, 1120), marginSize=0))
