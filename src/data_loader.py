"""Dataset loading utilities supporting both MMM zip archives and extracted directories."""

from __future__ import annotations

import io
import os
import zipfile
from pathlib import Path
from typing import Iterable

import pandas as pd
from PIL import Image

from .config import DEFAULT_CONFIG, ProjectConfig


def assign_bucket(count: int, cfg: ProjectConfig = DEFAULT_CONFIG) -> str:
    """Assign a class to Head, Medium, Tail, or Excluded based on sample count."""
    if count < cfg.min_class_count:
        return "excluded"
    if count <= cfg.tail_max_count:
        return "tail"
    if count <= cfg.medium_max_count:
        return "medium"
    return "head"


def build_manifest(
    data_path: str | Path,
    cfg: ProjectConfig = DEFAULT_CONFIG,
    filter_min_count: bool = True,
) -> pd.DataFrame:
    """Scan an MMM zip archive or folder and return a clean image manifest DataFrame.

    Columns:
        source_type: 'zip' or 'dir'
        source_path: path to zip or root dir
        member_path: internal zip path or relative file path
        style: 3-letter style folder (e.g. ABD, GLH, UNC)
        label: Gardiner sign code (e.g. X1, N35, D40)
        class_count: total image count of this label in the dataset
        bucket: 'head', 'medium', 'tail', or 'excluded'
    """
    path = Path(data_path)
    records: list[dict[str, str]] = []

    if path.is_file() and path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path, "r") as zf:
            for info in sorted(zf.infolist(), key=lambda x: x.filename):
                if info.is_dir() or not info.filename.lower().endswith(".png"):
                    continue
                parts = info.filename.split("/")
                style = parts[-2]
                stem = os.path.splitext(parts[-1])[0]
                label = stem.split("_")[-1]
                records.append(
                    {
                        "source_type": "zip",
                        "source_path": str(path),
                        "member_path": info.filename,
                        "style": style,
                        "label": label,
                    }
                )
    elif path.is_dir():
        # Handle both .../MMM and .../MMM/MMM layouts
        root = path / "MMM" if (path / "MMM").is_dir() else path
        for folder in sorted(root.iterdir()):
            if not folder.is_dir():
                continue
            for img_path in sorted(folder.glob("*.png")):
                label = img_path.stem.split("_")[-1]
                records.append(
                    {
                        "source_type": "dir",
                        "source_path": str(root),
                        "member_path": str(img_path.relative_to(root)),
                        "style": folder.name,
                        "label": label,
                    }
                )
    else:
        raise FileNotFoundError(f"Dataset path not found or unsupported: {path}")

    df = pd.DataFrame(records)
    counts = df["label"].value_counts()
    df["class_count"] = df["label"].map(counts)
    df["bucket"] = df["class_count"].map(lambda c: assign_bucket(int(c), cfg))

    if filter_min_count:
        df = df[df["class_count"] >= cfg.min_class_count].reset_index(drop=True)

    return df


class ImageReader:
    """Context manager for fast repeated image reads from a zip archive or directory."""

    def __init__(self, data_path: str | Path):
        self.data_path = Path(data_path)
        self._zf: zipfile.ZipFile | None = None
        self._is_zip = self.data_path.is_file() and self.data_path.suffix.lower() == ".zip"
        self._root = (
            self.data_path / "MMM"
            if (not self._is_zip and (self.data_path / "MMM").is_dir())
            else self.data_path
        )

    def __enter__(self) -> "ImageReader":
        if self._is_zip:
            self._zf = zipfile.ZipFile(self.data_path, "r")
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._zf is not None:
            self._zf.close()
            self._zf = None

    def open_image(self, member_path: str) -> Image.Image:
        if self._is_zip:
            assert self._zf is not None
            raw = self._zf.read(member_path)
            with Image.open(io.BytesIO(raw)) as im:
                return im.copy()
        with Image.open(self._root / member_path) as im:
            return im.copy()


def load_pil_images(data_path: str | Path, member_paths: Iterable[str]) -> list[Image.Image]:
    """Load a list of PIL images from zip or directory."""
    with ImageReader(data_path) as reader:
        return [reader.open_image(p) for p in member_paths]
