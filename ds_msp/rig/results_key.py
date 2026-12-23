"""The ledger key of a rig run (:mod:`ds_msp.io.results_ledger`): its photos and its settings.

The photos are the ones the run reads (:func:`ds_msp.detect.photo_set.read_capture`), per
camera, by file name and content; with ``validate_config``, the second capture's photos too.
The settings are the resolved configuration with every input file (keypoints, the target file
found next to them, initial lenses, accuracy profile, second-capture settings) replaced by its
content hash, and with what only says where to write or what to print left out.
"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Mapping, Optional

from ..io import results_ledger as ledger

#: Settings that change neither the result nor what is written into it.
DROP = ("root_path", "save_path", "verbose", "webviewer", "raw", "config_warnings")


def _photos(cfg) -> Dict[int, List[str]]:
    if not cfg.root_path or not os.path.isdir(cfg.root_path):
        return {}
    from ..detect.photo_set import capture_folders, read_capture

    got = read_capture(capture_folders(cfg.root_path, cfg.cam_prefix, cfg.number_camera),
                       cfg.frame_pattern)
    return {cam: [os.path.abspath(p) for p in files] for cam, files in got.files.items()}


def rig_key(cfg, extra: Optional[Mapping[str, Any]] = None) -> str:
    """Key of a run of the loaded config ``cfg`` (:class:`ds_msp.rig.calib_param.RigConfig`);
    ``extra`` holds the command's own settings (verdict bars, bridge mode)."""
    photos: Dict[str, List[str]] = {str(c): p for c, p in _photos(cfg).items()}
    from .calib_param import config_record

    settings: Dict[str, Any] = {"config": config_record(cfg), "extra": dict(extra or {})}
    if cfg.keypoints_path:
        beside = os.path.join(os.path.dirname(cfg.keypoints_path), "calibrated_objects_data.yml")
        settings["target_beside_keypoints"] = beside if os.path.isfile(beside) else None
    if cfg.validate_config:
        from .calib_param import load_config

        second = load_config(cfg.validate_config)
        photos.update({f"validate:{c}": p for c, p in _photos(second).items()})
        settings["validate"] = config_record(second)
    return ledger.capture_key("rig", photos, settings, drop=DROP)
