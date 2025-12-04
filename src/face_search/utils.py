"""Utility helpers for the face-search package."""

from typing import Iterable
from pathlib import Path


def list_image_files(root: str | Path, exts: Iterable[str] | None = None):
    """
    Recursively list image files under `root` filtering by suffix.
    """
    if exts is None:
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}
    root = Path(root)
    return [p for p in root.rglob("*") if p.suffix.lower() in exts]
