"""Reading and writing stills."""
from __future__ import annotations

from pathlib import Path

import numpy as np


def read_image(path: str | Path) -> np.ndarray:
    """Read an image as float32, (H, W) or (H, W, C), in its native units
    (no rescaling). TIFF goes through ``tifffile``; other formats through
    Pillow. An alpha channel is dropped."""
    path = Path(path)
    if path.suffix.lower() in (".tif", ".tiff"):
        import tifffile
        a = tifffile.imread(path)
        if a.ndim == 3 and a.shape[0] in (3, 4) and a.shape[2] not in (3, 4):
            a = np.moveaxis(a, 0, -1)          # planar -> interleaved
    else:
        from PIL import Image
        with Image.open(path) as im:
            if im.mode in ("P", "LA", "PA"):
                im = im.convert("RGBA" if "A" in im.mode else "L")
            a = np.asarray(im)
    a = np.asarray(a)
    if a.ndim == 3 and a.shape[2] in (2, 4):
        a = a[..., :-1]
    if a.ndim == 3 and a.shape[2] == 1:
        a = a[..., 0]
    if a.ndim not in (2, 3):
        raise ValueError(f"{path}: unsupported image shape {a.shape}")
    return a.astype(np.float32)


def write_tiff(path: str | Path, img: np.ndarray) -> None:
    """Write a float32 TIFF (keeps full precision and sub-unit values)."""
    import tifffile
    tifffile.imwrite(Path(path), np.asarray(img, np.float32))


def write_preview(path: str | Path, img: np.ndarray, lo: float = 0.5,
                  hi: float = 99.5) -> None:
    """Write an 8-bit preview (PNG/JPEG) with a percentile stretch."""
    from PIL import Image
    a = np.asarray(img, float)
    p0, p1 = np.nanpercentile(a, [lo, hi])
    a = np.clip((a - p0) / max(p1 - p0, 1e-12), 0, 1)
    Image.fromarray((a * 255 + 0.5).astype(np.uint8)).save(Path(path))
