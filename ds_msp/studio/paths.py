"""Filesystem boundaries for data supplied by calibration result folders."""
from pathlib import Path


def result_path(folder: Path, name) -> Path:
    """Resolve a result-owned file beneath its folder, including every symlink.

    A result may refer to external capture files through separately checked APIs, but
    its reports, diagnostics, configuration and export artifacts must remain inside it.
    This is a request boundary, not isolation from another process changing the filesystem.
    """
    root = Path(folder).resolve()
    try:
        target = (root / name).resolve()
    except (OSError, RuntimeError) as exc:
        raise PermissionError('invalid result file path') from exc
    if root not in target.parents:
        raise PermissionError('result file is outside its result folder')
    return target
