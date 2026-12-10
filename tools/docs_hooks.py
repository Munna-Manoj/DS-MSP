"""Publish repository figures beside the pages that explain them (NFR-DOCS-001)."""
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
    return files
