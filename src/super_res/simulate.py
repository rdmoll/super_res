"""Synthetic test data: a known scene seen through an undersampled camera.

The scene lives on a fine grid ``oversample`` times finer than the detector.
Each frame is the PSF-blurred scene viewed through its own transform
(sub-pixel shift, rotation, scale change and optionally a perspective tilt),
integrated over each detector pixel's area, with Gaussian noise and an
optional gain change. Frame 0 is the reference (identity transform).
:func:`simulate_handheld_stack` gives the larger motion of a hand-held
burst.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

from . import transforms as tf

BAR_PERIODS_DET_PX = (4.0, 3.0, 2.5, 2.0, 1.75, 1.5, 1.25)


@dataclass
class Bar:
    period: float      # fine px
    x0: int
    y0: int
    w: int
    h: int


@dataclass
class SimulatedStack:
    frames: list[np.ndarray]
    transforms: list[np.ndarray]          # true frame -> reference
    optical: np.ndarray                   # PSF-blurred scene, fine grid
    oversample: int
    bars: list[Bar] = field(default_factory=list)
    gains: list[float] = field(default_factory=list)

    @property
    def shape(self) -> tuple[int, int]:
        return self.frames[0].shape

    def reference(self, scale: float) -> np.ndarray:
        """What an ideal, noise-free detector with pixels ``1/scale`` the
        reference pixel size would record. ``oversample`` must be a multiple
        of ``scale``."""
        q = self.oversample / scale
        if abs(q - round(q)) > 1e-9:
            raise ValueError("oversample must be a multiple of scale")
        return block_mean(self.optical, int(round(q)))


def block_mean(a: np.ndarray, k: int) -> np.ndarray:
    n0, n1 = a.shape[0] // k, a.shape[1] // k
    return a[:n0 * k, :n1 * k].reshape(n0, k, n1, k).mean(axis=(1, 3))


def make_scene(n_fine: int, oversample: int = 4) -> tuple[np.ndarray, list[Bar]]:
    """Bar targets (periods in :data:`BAR_PERIODS_DET_PX` detector px), a
    Siemens star and point sources on a smooth background. Values ~[0, 1]."""
    if n_fine < 128 * oversample:
        raise ValueError("scene needs at least 128 detector pixels a side")
    y, x = np.mgrid[0:n_fine, 0:n_fine].astype(float)
    img = 0.15 + 0.05 * np.sin(2 * np.pi * x / n_fine) * np.cos(2 * np.pi * y / n_fine)
    o = oversample
    bars = []
    x0, y0, h = 6 * o, 6 * o, 14 * o
    for pd in BAR_PERIODS_DET_PX:
        p = pd * o
        w = int(round(4 * p))
        xx = np.arange(w)
        prof = 0.5 * (1 + np.sign(np.cos(2 * np.pi * (xx + 0.5) / p)))
        img[y0:y0 + h, x0:x0 + w] = 0.15 + 0.7 * prof[None, :]
        bars.append(Bar(p, x0, y0, w, h))
        x0 += w + 3 * o
    cy, cx, r = 82 * o, 35 * o, 25 * o
    th = np.arctan2(y - cy, x - cx)
    rr = np.hypot(y - cy, x - cx)
    img[rr < r] = 0.15
    img[(np.cos(36 * th) > 0) & (rr < r)] = 0.85
    for py in (75, 95, 115):
        for px in (82, 100, 118):
            img += 3.0 * np.exp(-((y - py * o - 0.3 * o) ** 2 + (x - px * o - 0.6 * o) ** 2)
                                / (2 * (0.15 * o) ** 2))
    return img, bars


def render_frame(optical: np.ndarray, m: np.ndarray, shape: tuple[int, int],
                 oversample: int) -> np.ndarray:
    """Integrate ``optical`` (fine grid) over each pixel of a frame whose
    pixels map to the reference grid through ``m``."""
    o = oversample
    xs, ys = tf.pixel_grid(shape)
    acc = np.zeros(shape)
    offs = (np.arange(o) + 0.5) / o - 0.5
    for v in offs:
        for u in offs:
            xr, yr = tf.apply(m, xs + u, ys + v)
            xf, yf = o * xr + (o - 1) / 2, o * yr + (o - 1) / 2
            acc += ndimage.map_coordinates(optical, [yf, xf], order=3, mode="reflect")
    return acc / o ** 2


def simulate_stack(n_frames: int = 16, n_det: int = 128, oversample: int = 4,
                   psf_sigma_det: float = 0.2, noise: float = 0.02,
                   max_shift: float = 2.0, max_rotation_deg: float = 1.0,
                   max_scale_change: float = 0.005, gain_jitter: float = 0.0,
                   max_tilt: float = 0.0, seed: int | None = 0) -> SimulatedStack:
    """Simulate ``n_frames`` undersampled frames of the test scene.

    ``psf_sigma_det`` is the optical PSF sigma in detector pixels; below
    about 0.4 the detector is undersampled, which is when drizzle helps.
    ``max_tilt`` bounds the perspective coefficients of
    :func:`super_res.transforms.homography_from_tilt` (0 = affine frames).
    """
    rng = np.random.default_rng(seed)
    n_fine = n_det * oversample
    scene, bars = make_scene(n_fine, oversample)
    optical = ndimage.gaussian_filter(scene, psf_sigma_det * oversample)
    shape = (n_det, n_det)
    c = ((n_det - 1) / 2, (n_det - 1) / 2)
    frames, mats, gains = [], [], []
    for k in range(n_frames):
        if k == 0:
            m = tf.identity()
        else:
            m = tf.similarity(*rng.uniform(-max_shift, max_shift, 2),
                              angle_deg=rng.uniform(-max_rotation_deg, max_rotation_deg),
                              scale=1 + rng.uniform(-max_scale_change, max_scale_change),
                              center=c)
            if max_tilt > 0:
                m = m @ tf.homography_from_tilt(*rng.uniform(-max_tilt, max_tilt, 2), shape)
        g = 1.0 if k == 0 else 1.0 + rng.uniform(-gain_jitter, gain_jitter)
        f = g * render_frame(optical, m, shape, oversample)
        f = f + rng.normal(0, noise, shape)
        frames.append(f.astype(np.float32))
        mats.append(m)
        gains.append(g)
    return SimulatedStack(frames, mats, optical, oversample, bars, gains)


def simulate_handheld_stack(n_frames: int = 16, max_shift: float = 15.0,
                            max_rotation_deg: float = 10.0,
                            max_scale_change: float = 0.05,
                            max_tilt: float = 0.01, **kw) -> SimulatedStack:
    """Like :func:`simulate_stack`, with the motion of a hand-held burst:
    shifts of up to +/-15 px, rotations of up to +/-10 degrees, scale changes
    of up to +/-5% and a perspective tilt (up to about 1.5% scale change
    from the centre to an edge). Parts of each frame fall outside the
    reference view."""
    return simulate_stack(n_frames=n_frames, max_shift=max_shift,
                          max_rotation_deg=max_rotation_deg,
                          max_scale_change=max_scale_change, max_tilt=max_tilt, **kw)
