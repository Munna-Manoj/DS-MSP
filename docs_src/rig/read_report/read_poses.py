"""Read every camera pose from the report and check it against the YAML file."""
import json
import sys

import cv2
import numpy as np


def main(results: str) -> None:
    report = json.load(open(f"{results}/calibration_report.json"))
    names = report.get("camera_names") or {}  # camera number -> your name for it (the folder)
    yml = cv2.FileStorage(f"{results}/calibrated_cameras_data.yml", cv2.FILE_STORAGE_READ)
    for e in report["extrinsics"]:
        cam = e["cam_id"]
        T_ref_c = np.array(e["T_ref_c"])  # (4, 4) camera -> reference
        T_yaml = yml.getNode(f"camera_{cam}").getNode("camera_pose_matrix").mat()  # keyed by number
        centre = " ".join(f"{v:+.4f}" for v in T_ref_c[:3, 3])  # camera centre in the reference frame
        same = np.allclose(T_ref_c, T_yaml)
        name = names.get(str(cam), f"cam {cam}")
        print(f"{name}: centre [{centre}]  rot {e['rot_deg']:.2f} deg  same as YAML: {same}")


if __name__ == "__main__":
    main(sys.argv[1])
