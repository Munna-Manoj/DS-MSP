"""Publish repository figures beside the pages that explain them (NFR-DOCS-001)."""
import zipfile
from io import BytesIO
from pathlib import Path

from mkdocs.structure.files import File


def on_files(files, config):
    """Keep one source for figures used by both examples and the documentation."""
    root = Path(config.config_file_path).parent
    for source in sorted((root / "assets").rglob("*")):
        if source.is_file() and source.suffix.lower() in {".gif", ".png", ".jpg", ".jpeg", ".svg", ".webp"}:
            path = source.relative_to(root).as_posix()
            if files.get_file_from_path(path) is None:
                files.append(File(path, str(root), config.site_dir, config.use_directory_urls))
    target = BytesIO()
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in ("two_pass.py", "omnidir.py"):
            archive.write(root / "docs_src/learn/opencv_fisheye_calibration" / name, name)
        for name in (
            "staged.py", "compare.py", "replay.py", "compare.cpp",
            "observations.txt", "validation.txt", "run.txt", "slopes.txt", "mei.txt",
        ):
            archive.write(root / "docs/assets/fisheye" / name, name)
        archive.writestr(
            "README.txt",
            "Use NumPy and opencv-contrib-python-headless 4.11.0.86. Run python two_pass.py, "
            "python compare.py and python omnidir.py in the extracted folder.\n"
            "Observations derived from Schubert et al., TUM VI Benchmark (2018), "
            "https://cvg.cit.tum.de/data/datasets/visual-inertial-dataset (CC BY 4.0, "
            "https://creativecommons.org/licenses/by/4.0/).\n",
        )
    files.append(File.generated(config, "assets/fisheye/calibration-demo.zip", content=target.getvalue()))
    return files
