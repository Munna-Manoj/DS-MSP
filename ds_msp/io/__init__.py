"""Camera I/O: Kalibr camchain YAML, COLMAP & nerfstudio interop."""

from .colmap import (
    colmap_to_model,
    export_colmap,
    model_to_colmap,
    read_colmap,
)
from .kalibr import (
    from_kalibr_cam,
    load_kalibr,
    load_kalibr_extrinsics,
    load_kalibr_with_resolution,
    save_kalibr,
    to_kalibr_cam,
)
from .lensinfo import LensInfo, build_lensinfo, decode as decode_lensinfo, encode as encode_lensinfo, read_lensinfo, write_lensinfo
from .nerfstudio import export_nerfstudio, read_nerfstudio

__all__ = [
    # lensinfo (conversion-ready calibration export)
    "LensInfo", "build_lensinfo", "encode_lensinfo", "decode_lensinfo", "read_lensinfo", "write_lensinfo",
    # Kalibr
    "save_kalibr",
    "load_kalibr",
    "load_kalibr_with_resolution",
    "load_kalibr_extrinsics",
    "to_kalibr_cam",
    "from_kalibr_cam",
    # COLMAP
    "export_colmap",
    "read_colmap",
    "model_to_colmap",
    "colmap_to_model",
    # nerfstudio
    "export_nerfstudio",
    "read_nerfstudio",
]
