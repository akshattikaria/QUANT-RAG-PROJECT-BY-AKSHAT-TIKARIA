"""Remove generated development artifacts without touching application state."""

from __future__ import annotations

import os
import shutil
from pathlib import Path


def clean(root: Path) -> None:
    """Clean a project tree while preserving environments, data, and caches."""
    protected = {
        ".git",
        ".venv",
        ".cache",
        ".workspace",
        "data",
        "vector_store",
        "work",
        "node_modules",
    }
    generated = {"__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".next"}
    root_artifacts = {"build", "dist", "htmlcov"}
    for current, directories, files in os.walk(root, followlinks=False):
        directory = Path(current)
        for name in directories[:]:
            path = directory / name
            if name in protected or path.is_symlink():
                directories.remove(name)
                continue
            if name in generated or (
                directory == root and (name in root_artifacts or name.endswith(".egg-info"))
            ):
                shutil.rmtree(path)
                directories.remove(name)
        for name in files:
            if name.endswith((".pyc", ".pyo", ".tsbuildinfo")) or (
                directory == root
                and (name == "coverage.xml" or name == ".coverage" or name.startswith(".coverage."))
            ):
                path = directory / name
                if not path.is_symlink():
                    path.unlink()


if __name__ == "__main__":
    clean(Path(__file__).resolve().parent.parent)
