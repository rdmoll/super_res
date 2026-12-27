"""Sub-pixel registration of still frames to a reference frame.

Two models are offered:

* ``"translation"``: FFT cross-correlation, refined with an upsampled DFT
  around the peak (Guizar-Sicairos et al., 2008). Fast and robust; right for
  a fixed camera with small jitter.
* ``"affine"``: the translation estimate refined by Gauss-Newton
  (forward-additive Lucas-Kanade) over the 6 affine parameters, coarse to
  fine. Handles small rotation, scale and shear, as from a hand-held camera
  or a platform that drifts between exposures.

Both return a 3x3 matrix mapping frame pixel coordinates to reference pixel
coordinates (see :mod:`super_res.transforms`).

Limits: the affine refinement starts from the translation estimate, so it
expects rotations of a few degrees at most and scale changes of a few
percent. Larger motion needs a feature-based initial guess.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from . import transforms as tf


def _normalise(img: np.ndarray) -> np.ndarray:
    img = np.asarray(img, dtype=float)
    s = img.std()
    return (img - img.mean()) / (s if s > 0 else 1.0)


def _window(shape):
    wy = np.hanning(shape[0])[:, None]
    wx = np.hanning(shape[1])[None, :]
    return wy * wx


def estimate_translation(ref: np.ndarray, img: np.ndarray,
                         upsample: int = 50, window: bool = True
                         ) -> np.ndarray:
    """Return the 3x3 transform mapping ``img`` pixels onto ``ref`` pixels
    for a pure shift, to about ``1/upsample`` pixel."""
    a, b = _normalise(ref), _normalise(img)
    if window:
        w = _window(a.shape)
        a, b = a * w, b * w
    F1, F2 = np.fft.fft2(a), np.fft.fft2(b)
    R = F2 * np.conj(F1)
    cc = np.fft.ifft2(R).real
    n = np.array(cc.shape)
    peak = np.array(np.unravel_index(np.argmax(cc), cc.shape), float)
    peak[peak > n / 2] -= n[peak > n / 2]
    # Upsampled DFT over a 3x3 pixel neighbourhood of the coarse peak.
    grid = np.arange(-1.5, 1.5 + 1e-9, 1.0 / upsample)
    ky = np.fft.fftfreq(n[0])
    kx = np.fft.fftfreq(n[1])
    ey = np.exp(2j * np.pi * np.outer(peak[0] + grid, ky))
    ex = np.exp(2j * np.pi * np.outer(kx, peak[1] + grid))
    local = (ey @ R @ ex).real
    iy, ix = np.unravel_index(np.argmax(local), local.shape)
    dy, dx = peak[0] + grid[iy], peak[1] + grid[ix]
    # img(x) ~ ref(x - d): an img pixel at x shows the ref content at x - d.
    return tf.translation(-dx, -dy)


def refine_affine(ref: np.ndarray, img: np.ndarray, init: np.ndarray,
                  levels: tuple[float, ...] = (2.0, 1.0),
                  iters: int = 50, tol: float = 1e-5, border: int = 4
                  ) -> np.ndarray:
    """Gauss-Newton refinement of an affine transform (img -> ref).

    Minimises ``sum_x (ref(M x) - img(x))^2`` after normalising both images
    to zero mean and unit variance, smoothing with each Gaussian sigma in
    ``levels`` in turn (coarse to fine). Returns the refined 3x3 matrix.

    The last level is deliberately not 0: on undersampled frames the raw
    pixels are aliased, and fitting them directly biases the result (about
    0.1 px in tests). Ending at sigma 1 px kept errors near 0.02-0.03 px on
    the simulated frames in ``tests/``.
    """
    ref_n, img_n = _normalise(ref), _normalise(img)
    xs, ys = tf.pixel_grid(img.shape)
    inner = np.zeros(img.shape, bool)
    inner[border:-border, border:-border] = True
    p = tf.to_params(init)
    for sigma in levels:
        r_s = ndimage.gaussian_filter(ref_n, sigma) if sigma > 0 else ref_n
        i_s = ndimage.gaussian_filter(img_n, sigma) if sigma > 0 else img_n
        gy, gx = np.gradient(r_s)
        for _ in range(iters):
            m = tf.from_params(p)
            xr, yr = tf.apply(m, xs, ys)
            valid = (inner & (xr >= border) & (xr <= ref.shape[1] - 1 - border)
                     & (yr >= border) & (yr <= ref.shape[0] - 1 - border))
            if valid.sum() < 100:
                break
            coords = [yr[valid], xr[valid]]
            warped = ndimage.map_coordinates(r_s, coords, order=3)
            gxw = ndimage.map_coordinates(gx, coords, order=1)
            gyw = ndimage.map_coordinates(gy, coords, order=1)
            x, y = xs[valid], ys[valid]
            J = np.column_stack([gxw * x, gxw * y, gxw, gyw * x, gyw * y, gyw])
            r = warped - i_s[valid]
            H = J.T @ J
            g = J.T @ r
            try:
                dp = -np.linalg.solve(H + 1e-9 * np.eye(6), g)
            except np.linalg.LinAlgError:
                break
            p = p + dp
            if np.abs(dp[[2, 5]]).max() < tol and np.abs(dp[[0, 1, 3, 4]]).max() < tol / 100:
                break
    return tf.from_params(p)


@dataclass
class Registration:
    """Result of registering a stack: one transform per frame (frame ->
    reference) and the normalised residual RMS after alignment."""
    transforms: list[np.ndarray]
    residual_rms: list[float]
    reference_index: int


def residual_rms(ref: np.ndarray, img: np.ndarray, m: np.ndarray,
                 border: int = 4) -> float:
    xs, ys = tf.pixel_grid(img.shape)
    xr, yr = tf.apply(m, xs, ys)
    v = ((xr >= border) & (xr <= ref.shape[1] - 1 - border)
         & (yr >= border) & (yr <= ref.shape[0] - 1 - border))
    if v.sum() == 0:
        return float("nan")
    w = ndimage.map_coordinates(_normalise(ref), [yr[v], xr[v]], order=3)
    return float(np.sqrt(np.mean((w - _normalise(img)[v]) ** 2)))


def register_stack(frames: list[np.ndarray], reference_index: int = 0,
                   model: str = "affine") -> Registration:
    """Register every frame to ``frames[reference_index]``.

    ``model`` is ``"translation"`` or ``"affine"``.
    """
    if model not in ("translation", "affine"):
        raise ValueError(f"unknown model {model!r}")
    ref = np.asarray(frames[reference_index], float)
    mats, res = [], []
    for k, f in enumerate(frames):
        f = np.asarray(f, float)
        if k == reference_index:
            m = tf.identity()
        else:
            m = estimate_translation(ref, f)
            if model == "affine":
                m = refine_affine(ref, f, m)
        mats.append(m)
        res.append(residual_rms(ref, f, m))
    return Registration(mats, res, reference_index)
