"""Quality measures for super-resolved images against a known reference."""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from . import transforms as tf


def rmse(img: np.ndarray, ref: np.ndarray, mask: np.ndarray | None = None) -> float:
    d = np.asarray(img, float) - np.asarray(ref, float)
    if mask is not None:
        d = d[mask]
    return float(np.sqrt(np.mean(d ** 2)))


def interior_mask(shape: tuple[int, int], border: int) -> np.ndarray:
    m = np.zeros(shape, bool)
    m[border:-border, border:-border] = True
    return m


def bar_contrast(img: np.ndarray, bars, oversample: int, scale: float) -> dict:
    """Modulation of each bar target in ``img`` (an image on a grid ``scale``
    times finer than the detector): amplitude / mean of the best-fit
    sinusoid at the bar's known period. Keys are periods in detector px."""
    q = oversample / scale                      # fine px per output px
    out = {}
    for b in bars:
        x0 = int(np.ceil(b.x0 / q)) + 1
        x1 = int((b.x0 + b.w) / q) - 1
        y0 = int(np.ceil(b.y0 / q)) + 2
        y1 = int((b.y0 + b.h) / q) - 2
        prof = np.asarray(img, float)[y0:y1, x0:x1].mean(axis=0)
        xs = np.arange(x0, x1) * q + (q - 1) / 2 - b.x0 + 0.5
        w = 2 * np.pi / b.period
        A = np.column_stack([np.ones_like(xs), np.cos(w * xs), np.sin(w * xs)])
        c, *_ = np.linalg.lstsq(A, prof, rcond=None)
        out[round(b.period / oversample, 3)] = float(np.hypot(c[1], c[2]) / c[0])
    return out


def registration_error(est: np.ndarray, true: np.ndarray,
                       shape: tuple[int, int]) -> float:
    """RMS distance (pixels) between where ``est`` and ``true`` send the
    pixel centres of a frame of ``shape``."""
    xs, ys = tf.pixel_grid(shape)
    xe, ye = tf.apply(est, xs, ys)
    xt, yt = tf.apply(true, xs, ys)
    return float(np.sqrt(np.mean((xe - xt) ** 2 + (ye - yt) ** 2)))


def upsample(img: np.ndarray, scale: float, order: int = 3) -> np.ndarray:
    """Spline upsampling onto the same output grid drizzle uses (pixel
    edges aligned). The usual single-frame baseline."""
    n0, n1 = int(round(img.shape[0] * scale)), int(round(img.shape[1] * scale))
    inv = np.linalg.inv(tf.upsample_matrix(scale))
    yy, xx = np.mgrid[0:n0, 0:n1].astype(float)
    x, y = tf.apply(inv, xx, yy)
    return ndimage.map_coordinates(np.asarray(img, float), [y, x], order=order,
                                   mode="nearest")
