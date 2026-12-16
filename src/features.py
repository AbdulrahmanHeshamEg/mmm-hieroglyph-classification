"""Feature extraction pipelines: HOG, Raw Grayscale, and optional Frozen Pretrained Embeddings."""

from __future__ import annotations

from typing import Iterable

import numpy as np
from PIL import Image, ImageOps

from .config import DEFAULT_CONFIG, ProjectConfig

try:
    from skimage.feature import hog as _skimage_hog
except ImportError:
    _skimage_hog = None


def preprocess_gray_array(
    img: Image.Image,
    size: tuple[int, int] = (64, 64),
    autocontrast: bool = True,
) -> np.ndarray:
    """Convert any PIL image (L or RGB) to a normalized float32 grayscale array in [0, 1]."""
    gray = ImageOps.grayscale(img)
    if autocontrast:
        gray = ImageOps.autocontrast(gray)
    gray = gray.resize(size, resample=Image.Resampling.BILINEAR)
    return np.asarray(gray, dtype=np.float32) / 255.0


def _numpy_hog(
    image: np.ndarray,
    orientations: int = 9,
    pixels_per_cell: tuple[int, int] = (8, 8),
    cells_per_block: tuple[int, int] = (2, 2),
) -> np.ndarray:
    """Vectorized pure-NumPy HOG fallback with L2-Hys block normalization."""
    h, w = image.shape
    cy, cx = pixels_per_cell
    by, bx = cells_per_block

    gx = np.zeros_like(image, dtype=np.float32)
    gy = np.zeros_like(image, dtype=np.float32)
    gx[:, 1:-1] = image[:, 2:] - image[:, :-2]
    gy[1:-1, :] = image[2:, :] - image[:-2, :]

    mag = np.hypot(gx, gy)
    ang = (np.degrees(np.arctan2(gy, gx)) % 180.0).astype(np.float32)

    n_cells_y = h // cy
    n_cells_x = w // cx
    mag_c = mag[: n_cells_y * cy, : n_cells_x * cx].reshape(n_cells_y, cy, n_cells_x, cx)
    bin_c = (
        np.floor(ang[: n_cells_y * cy, : n_cells_x * cx] * (orientations / 180.0)).astype(np.int32)
        % orientations
    ).reshape(n_cells_y, cy, n_cells_x, cx)

    # Transpose to (n_cells_y * n_cells_x, cy * cx) for vectorized histogram accumulation
    n_cells = n_cells_y * n_cells_x
    mag_flat = mag_c.transpose(0, 2, 1, 3).reshape(n_cells, -1)
    bin_flat = bin_c.transpose(0, 2, 1, 3).reshape(n_cells, -1)

    hist = np.zeros((n_cells, orientations), dtype=np.float32)
    cell_ids = np.repeat(np.arange(n_cells, dtype=np.int32), cy * cx)
    np.add.at(hist, (cell_ids, bin_flat.ravel()), mag_flat.ravel())
    hist = hist.reshape(n_cells_y, n_cells_x, orientations)

    # Vectorized 2x2 (or by x bx) block extraction via sliding window
    n_blocks_y = n_cells_y - by + 1
    n_blocks_x = n_cells_x - bx + 1
    blocks = np.lib.stride_tricks.sliding_window_view(hist, (by, bx), axis=(0, 1))
    # shape: (n_blocks_y, n_blocks_x, orientations, by, bx) -> flatten last 3 dims
    blocks = blocks.transpose(0, 1, 3, 4, 2).reshape(n_blocks_y * n_blocks_x, -1).copy()

    eps = 1e-5
    norm1 = np.sqrt(np.sum(blocks * blocks, axis=1, keepdims=True) + eps * eps)
    blocks = np.minimum(blocks / norm1, 0.2)
    norm2 = np.sqrt(np.sum(blocks * blocks, axis=1, keepdims=True) + eps * eps)
    return (blocks / norm2).ravel()


def extract_hog_single(img: Image.Image, cfg: ProjectConfig = DEFAULT_CONFIG) -> np.ndarray:
    """Extract a 1D HOG feature vector from a single PIL image."""
    arr = preprocess_gray_array(img, size=cfg.image_size, autocontrast=cfg.use_autocontrast)
    if _skimage_hog is not None:
        return _skimage_hog(
            arr,
            orientations=cfg.hog_orientations,
            pixels_per_cell=cfg.hog_pixels_per_cell,
            cells_per_block=cfg.hog_cells_per_block,
            visualize=False,
        ).astype(np.float32)
    return _numpy_hog(
        arr,
        orientations=cfg.hog_orientations,
        pixels_per_cell=cfg.hog_pixels_per_cell,
        cells_per_block=cfg.hog_cells_per_block,
    )


def extract_hog_batch(
    images: Iterable[Image.Image], cfg: ProjectConfig = DEFAULT_CONFIG
) -> np.ndarray:
    """Extract HOG features for an iterable of PIL images."""
    feats = [extract_hog_single(img, cfg) for img in images]
    return np.asarray(feats, dtype=np.float32)


def extract_raw_gray_batch(
    images: Iterable[Image.Image], cfg: ProjectConfig = DEFAULT_CONFIG
) -> np.ndarray:
    """Extract flattened normalized grayscale pixels (e.g. 64*64 = 4096 dims) for PCA baselines."""
    feats = [
        preprocess_gray_array(img, size=cfg.image_size, autocontrast=cfg.use_autocontrast).ravel()
        for img in images
    ]
    return np.asarray(feats, dtype=np.float32)


def extract_pretrained_embeddings(
    images: list[Image.Image],
    model_name: str = "convnext_base.fb_in22k_ft_in1k",
    batch_size: int = 128,
    device: str | None = None,
) -> np.ndarray:
    """Optional Track 2 helper: extract frozen embeddings using a timm backbone (no DL training).

    Requires `torch` and `timm` (e.g. on Google Colab Pro GPU).
    """
    try:
        import timm
        import torch
    except ImportError as exc:
        raise ImportError(
            "Pretrained embedding extraction requires `torch` and `timm`. "
            "Install them in Colab or use HOG/raw features for pure classical ML."
        ) from exc

    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = timm.create_model(model_name, pretrained=True, num_classes=0).to(dev)
    model.eval()
    data_cfg = timm.data.resolve_model_data_config(model)
    transform = timm.data.create_transform(**data_cfg, is_training=False)

    all_embs: list[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, len(images), batch_size):
            batch_imgs = [transform(img.convert("RGB")) for img in images[i : i + batch_size]]
            tensor = torch.stack(batch_imgs).to(dev)
            emb = model(tensor).cpu().numpy().astype(np.float32)
            all_embs.append(emb)

    return np.vstack(all_embs)
