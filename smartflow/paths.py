"""Application and bundled resource path resolution for dev and frozen builds."""

from __future__ import annotations

import sys
from pathlib import Path


def get_app_dir() -> Path:
    """Return the directory holding the executable (frozen) or project root (dev)."""
    if getattr(sys, "frozen", False) is True:
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def get_resource_path(rel_path: str | Path) -> Path:
    """Resolve a relative resource path for both PyInstaller frozen and dev modes."""
    path = Path(rel_path)
    if path.is_absolute():
        return path

    app_dir_candidate = get_app_dir() / path
    if getattr(sys, "frozen", False) and getattr(sys, "_MEIPASS", None):
        meipass_candidate = Path(sys._MEIPASS) / path  # type: ignore[attr-defined]
        if meipass_candidate.exists() or not app_dir_candidate.exists():
            return meipass_candidate
    return app_dir_candidate
