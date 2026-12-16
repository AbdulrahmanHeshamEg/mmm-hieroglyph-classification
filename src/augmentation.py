"""Hieroglyph-safe image augmentation for rare classes (applied strictly to training data).

Allowed transforms preserve Gardiner sign identity:
- Small rotation (-10 to +10 degrees)
- Slight translation / zoom (90% to 110%)
- Brightness & contrast jitter (simulating lighting/stone variation)
- Light Gaussian noise or slight blur (simulating stone erosion / scan noise)

Disallowed transforms:
- Vertical flips (invert sign semantics)
- 90/180-degree rotations (destroy orientation)
- Horizontal flips (disabled by default to avoid reading-direction ambiguity)
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps


def augment_hieroglyph(
    img: Image.Image,
    rng: np.random.Generator,
    max_rotation_deg: float = 10.0,
    max_shift_frac: float = 0.08,
    scale_range: tuple[float, float] = (0.90, 1.10),
    brightness_range: tuple[float, float] = (0.80, 1.20),
    contrast_range: tuple[float, float] = (0.80, 1.25),
    noise_std: float = 8.0,
    blur_prob: float = 0.20,
) -> Image.Image:
    """Return one safely augmented grayscale copy of a hieroglyph image."""
    gray = ImageOps.grayscale(img)
    w, h = gray.size

    # Estimate border fill value from image corners so rotations don't create harsh black boxes
    arr_orig = np.asarray(gray, dtype=np.float32)
    border_pixels = np.concatenate(
        [arr_orig[0, :], arr_orig[-1, :], arr_orig[:, 0], arr_orig[:, -1]]
    )
    fill_val = int(np.clip(np.median(border_pixels), 0, 255))

    # 1. Small rotation
    angle = float(rng.uniform(-max_rotation_deg, max_rotation_deg))
    out = gray.rotate(angle, resample=Image.Resampling.BILINEAR, fillcolor=fill_val)

    # 2. Slight zoom & translation via affine transform
    scale = float(rng.uniform(*scale_range))
    inv_scale = 1.0 / scale
    tx = float(rng.uniform(-max_shift_frac, max_shift_frac) * w)
    ty = float(rng.uniform(-max_shift_frac, max_shift_frac) * h)
    cx, cy = w / 2.0, h / 2.0
    # Affine maps output (x, y) -> input (a*x + b*y + c, d*x + e*y + f)
    c = cx - inv_scale * cx - tx
    f = cy - inv_scale * cy - ty
    out = out.transform(
        (w, h),
        Image.Transform.AFFINE,
        (inv_scale, 0.0, c, 0.0, inv_scale, f),
        resample=Image.Resampling.BILINEAR,
        fillcolor=fill_val,
    )

    # 3. Brightness & contrast jitter
    b_factor = float(rng.uniform(*brightness_range))
    c_factor = float(rng.uniform(*contrast_range))
    out = ImageEnhance.Brightness(out).enhance(b_factor)
    out = ImageEnhance.Contrast(out).enhance(c_factor)

    # 4. Optional light Gaussian blur
    if rng.random() < blur_prob:
        out = out.filter(ImageFilter.GaussianBlur(radius=float(rng.uniform(0.3, 0.8))))

    # 5. Light Gaussian sensor/stone noise
    if noise_std > 0:
        arr = np.asarray(out, dtype=np.float32)
        noise = rng.normal(0.0, noise_std, size=arr.shape).astype(np.float32)
        arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
        out = Image.fromarray(arr, mode="L")

    return out
