"""Fit a camera model and board poses from calibration observations.

`calibrate` takes a camera-model seed, board points, detected image positions,
and visibility masks. `AprilGridTarget` supplies the geometry of an AprilGrid board.
Install `ds-msp[calib]` to use the board-detection dependencies.

`load_camera` loads a Kalibr-format camera file, including the output of
`ds-msp-calibrate`, into a camera-model instance. It is an alias for
`ds_msp.io.kalibr.load_kalibr`.
"""

from .bundle import calibrate
from .stereo import estimate_relative_pose, relative_pose_error
from .targets import AprilGridTarget

__all__ = ["calibrate", "AprilGridTarget", "detect_aprilgrid", "load_camera",
           "estimate_relative_pose", "relative_pose_error"]


def __getattr__(name: str):
    # Lazy: only pull in the OpenCV+aprilgrid detection adapter on demand.
    if name == "detect_aprilgrid":
        from .detect import detect_aprilgrid
        return detect_aprilgrid
    if name == "load_camera":
        from ..io.kalibr import load_kalibr
        return load_kalibr
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
