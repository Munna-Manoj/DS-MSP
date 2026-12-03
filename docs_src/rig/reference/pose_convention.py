"""Check the report's extrinsics against the pose written to `calibrated_cameras_data.yml`."""
import os
import tempfile

import cv2
import numpy as np

from ds_msp.core.lie import so3_exp
from ds_msp.data.observations import RigState
from ds_msp.io.mccalib import save_mccalib_cameras
from ds_msp.models import KannalaBrandtModel
from ds_msp.rig.report import _extrinsics_data


def main() -> None:
    T_c_ref = np.eye(4)                                       # camera 1, reference -> camera
    T_c_ref[:3, :3], T_c_ref[:3, 3] = so3_exp([0.0, 0.6, 0.1]), [-0.3, 0.0, 0.05]
    cams = {0: KannalaBrandtModel.sample(), 1: KannalaBrandtModel.sample()}
    rig = RigState(cameras=cams, T_c_g={0: np.eye(4), 1: T_c_ref}, ref_cam_id=0,
                   object_poses={}, objects={}, img_size={0: (640, 480), 1: (640, 480)})
    row = {r["cam_id"]: r for r in _extrinsics_data(rig, None)}[1]    # what the report prints
    path = os.path.join(tempfile.mkdtemp(), "calibrated_cameras_data.yml")
    save_mccalib_cameras(rig, path)
    fs = cv2.FileStorage(path, cv2.FILE_STORAGE_READ)
    yaml_pose = fs.getNode("camera_1").getNode("camera_pose_matrix").mat()   # camera_pose_matrix
    print("T_ref_c == YAML camera_pose_matrix:", np.allclose(row["T_ref_c"], yaml_pose))
    print("T_ref_c == inv(T_c_ref):", np.allclose(row["T_ref_c"], np.linalg.inv(T_c_ref)))
    print("centre_in_ref == YAML translation:", np.allclose(row["center_in_ref"], yaml_pose[:3, 3]))
    print("centre_in_ref =", np.round(row["center_in_ref"], 4).tolist())


if __name__ == "__main__":
    main()
