"""Drizzle a registered stack of frames onto a finer output grid.

Wraps the STScI ``drizzle`` package (Fruchter & Hook 2002). Each input pixel
is shrunk to a "drop" of side ``pixfrac`` (in input pixels), mapped onto the
output grid through its frame's transform, and added to the output pixels it
overlaps, weighted by overlap area and the pixel's weight.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from drizzle.resample import Drizzle

from . import transforms as tf


@dataclass
class DrizzleResult:
    image: np.ndarray         # drizzled image (same units as the inputs)
    weight: np.ndarray        # total weight per output pixel (0 = no data)
    scale: float              # output pixels per reference pixel (linear)
    pixfrac: float


def estimate_noise(img: np.ndarray) -> float:
    """Robust noise sigma from the median absolute deviation of a
    second-difference (Laplacian-like) image; insensitive to smooth signal."""
    img = np.asarray(img, float)
    d = img[1:-1, 1:-1] * 4 - img[:-2, 1:-1] - img[2:, 1:-1] - img[1:-1, :-2] - img[1:-1, 2:]
    # For white noise, var(d) = 20 sigma^2.
    return float(1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(20.0))


def output_shape(ref_shape: tuple[int, int], scale: float) -> tuple[int, int]:
    return (int(round(ref_shape[0] * scale)), int(round(ref_shape[1] * scale)))


def pixmap_for(frame_shape: tuple[int, int], m: np.ndarray, scale: float
               ) -> np.ndarray:
    """``(ny, nx, 2)`` array of output (x, y) coordinates for every pixel of a
    frame, given its frame->reference transform ``m``."""
    xs, ys = tf.pixel_grid(frame_shape)
    xo, yo = tf.apply(tf.upsample_matrix(scale) @ m, xs, ys)
    return np.dstack([xo, yo])


def drizzle_stack(frames: list[np.ndarray], transforms: list[np.ndarray],
                  scale: float = 2.0, pixfrac: float = 0.6,
                  ref_shape: tuple[int, int] | None = None,
                  weights: list[np.ndarray | float] | str | None = "noise",
                  masks: list[np.ndarray] | None = None,
                  kernel: str = "square", fillval: float = 0.0
                  ) -> DrizzleResult:
    """Drizzle ``frames`` onto a grid ``scale`` times finer than the
    reference frame.

    Parameters
    ----------
    frames : list of 2D arrays (all in the same intensity units).
    transforms : list of 3x3 frame->reference matrices, e.g. from
        :func:`super_res.registration.register_stack`.
    scale : output pixels per reference pixel along each axis (2 = 2x finer).
    pixfrac : drop size as a fraction of an input pixel (0 < pixfrac <= 1).
        Smaller is sharper but needs more, better-spread frames; watch for
        output pixels with zero weight.
    ref_shape : shape of the reference grid; defaults to ``frames[0].shape``.
    weights : ``"noise"`` (inverse variance from a robust per-frame noise
        estimate), ``None`` (equal weights), or one scalar or 2D array per
        frame.
    masks : optional list of boolean arrays, True where a pixel is bad
        (saturated, hot, moving object...). Bad pixels get zero weight.
    """
    if len(frames) != len(transforms):
        raise ValueError("need one transform per frame")
    if not 0 < pixfrac <= 1:
        raise ValueError("pixfrac must be in (0, 1]")
    ref_shape = tuple(ref_shape or np.shape(frames[0]))
    out_shape = output_shape(ref_shape, scale)
    d = Drizzle(kernel=kernel, out_shape=out_shape, fillval=fillval)
    for k, (f, m) in enumerate(zip(frames, transforms)):
        f = np.asarray(f, dtype=np.float32)
        if isinstance(weights, str):
            if weights != "noise":
                raise ValueError(f"unknown weights {weights!r}")
            sigma = estimate_noise(f)
            w = np.full(f.shape, 1.0 / sigma ** 2 if sigma > 0 else 1.0, np.float32)
        elif weights is None:
            w = np.ones(f.shape, np.float32)
        else:
            w = np.broadcast_to(np.asarray(weights[k], np.float32), f.shape).copy()
        if masks is not None and masks[k] is not None:
            w[np.asarray(masks[k], bool)] = 0.0
        bad = ~np.isfinite(f)
        if bad.any():
            f = f.copy()
            f[bad] = 0.0
            w[bad] = 0.0
        d.add_image(f, exptime=1.0, pixmap=pixmap_for(f.shape, m, scale),
                    weight_map=w, pixfrac=pixfrac,
                    pixel_scale_ratio=1.0 / (scale * tf.linear_scale(
                        m, ((f.shape[1] - 1) / 2, (f.shape[0] - 1) / 2))),
                    in_units="cps")
    return DrizzleResult(d.out_img.copy(), d.out_wht.copy(), scale, pixfrac)


def match_radiometry(ref: np.ndarray, img: np.ndarray, m: np.ndarray,
                     border: int = 4, smooth: float = 1.5) -> tuple[float, float]:
    """Gain and offset ``(g, o)`` such that ``g * img + o`` best matches the
    reference over the overlap, fitted after resampling the reference onto
    the frame through ``m``. Use when exposure or illumination varies.

    Both images are smoothed (Gaussian, sigma ``smooth`` px) first, so noise
    in the frame doesn't bias the gain low."""
    from scipy import ndimage
    ref_s = ndimage.gaussian_filter(np.asarray(ref, float), smooth)
    img_s = ndimage.gaussian_filter(np.asarray(img, float), smooth)
    xs, ys = tf.pixel_grid(img.shape)
    xr, yr = tf.apply(m, xs, ys)
    v = ((xr >= border) & (xr <= ref.shape[1] - 1 - border)
         & (yr >= border) & (yr <= ref.shape[0] - 1 - border))
    v[:border, :] = v[-border:, :] = False
    v[:, :border] = v[:, -border:] = False
    r = ndimage.map_coordinates(ref_s, [yr[v], xr[v]], order=3)
    i = img_s[v]
    A = np.column_stack([i, np.ones_like(i)])
    (g, o), *_ = np.linalg.lstsq(A, r, rcond=None)
    return float(g), float(o)
