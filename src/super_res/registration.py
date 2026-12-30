"""Sub-pixel registration of still frames to a reference frame.

Three motion models are offered:

* ``"translation"``: FFT cross-correlation, refined with an upsampled DFT
  around the peak (Guizar-Sicairos et al., 2008). Fast and robust; right for
  a fixed camera with small jitter.
* ``"affine"``: an initial guess refined by Gauss-Newton (forward-additive
  Lucas-Kanade) over the 6 affine parameters, coarse to fine. Handles
  rotation, scale and shear.
* ``"homography"``: the same refinement over 8 projective parameters, for a
  hand-held camera that also tilts between shots (keystone).

The initial guess for ``"affine"`` and ``"homography"`` comes from one of:

* ``"translation"``: the FFT shift alone. Enough for rotations up to a
  couple of degrees and scale changes of a percent or so.
* ``"similarity"``: Fourier-Mellin. Rotation and scale are read from the
  log-polar resampled FFT magnitudes (which a shift does not change), then
  the shift is found on the de-rotated frame. Handles any rotation and
  scale changes of tens of percent, as in hand-held bursts.
* ``"auto"`` (default): both, keeping the one that fits better before
  refinement.

All return a 3x3 matrix mapping frame pixel coordinates to reference pixel
coordinates (see :mod:`super_res.transforms`).

Limits: the models are global, so parallax (a near object moving against a
far background) is not modelled; mask such regions. Frames that still fit
badly after refinement are flagged in :attr:`Registration.ok`.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

from . import transforms as tf

MODELS = ("translation", "affine", "homography")
INITS = ("auto", "translation", "similarity")


def _normalise(img: np.ndarray) -> np.ndarray:
    img = np.asarray(img, dtype=float)
    s = img.std()
    return (img - img.mean()) / (s if s > 0 else 1.0)


def _window(shape):
    wy = np.hanning(shape[0])[:, None]
    wx = np.hanning(shape[1])[None, :]
    return wy * wx


def _peak_shift(a: np.ndarray, b: np.ndarray, upsample: int = 50,
                phase: bool = False) -> tuple[float, float]:
    """Sub-pixel shift ``(dy, dx)`` with ``b(x) ~ a(x - d)``, from the
    (optionally phase-normalised) cross-correlation of two equal-size
    arrays."""
    F1, F2 = np.fft.fft2(a), np.fft.fft2(b)
    R = F2 * np.conj(F1)
    if phase:
        R = R / np.maximum(np.abs(R), 1e-12 * np.abs(R).max())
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
    return peak[0] + grid[iy], peak[1] + grid[ix]


def estimate_translation(ref: np.ndarray, img: np.ndarray,
                         upsample: int = 50, window: bool = True
                         ) -> np.ndarray:
    """Return the 3x3 transform mapping ``img`` pixels onto ``ref`` pixels
    for a pure shift, to about ``1/upsample`` pixel."""
    a, b = _normalise(ref), _normalise(img)
    if window:
        w = _window(a.shape)
        a, b = a * w, b * w
    dy, dx = _peak_shift(a, b, upsample)
    # img(x) ~ ref(x - d): an img pixel at x shows the ref content at x - d.
    return tf.translation(-dx, -dy)


# ------------------------------------------------------------ Fourier-Mellin
def _central_square(img: np.ndarray) -> np.ndarray:
    n = min(img.shape)
    y0 = (img.shape[0] - n) // 2
    x0 = (img.shape[1] - n) // 2
    return img[y0:y0 + n, x0:x0 + n]


def _round_window(n: int) -> np.ndarray:
    """Radially symmetric Hann window. A separable window leaves a fixed
    cross in the spectrum that doesn't rotate with the scene and pulls the
    rotation estimate towards zero."""
    c = (n - 1) / 2
    yy, xx = np.mgrid[0:n, 0:n]
    r = np.hypot(yy - c, xx - c) / (n / 2)
    return np.where(r < 1, 0.5 * (1 + np.cos(np.pi * np.minimum(r, 1))), 0.0)


def _log_polar_spectrum(img: np.ndarray, n_angle: int, n_radius: int,
                        r_min: float, r_max: float) -> np.ndarray:
    """Log-polar resampling (rows: angle over [0, pi), columns: log radius)
    of the log FFT magnitude of a round-windowed square image."""
    n = img.shape[0]
    a = _normalise(img)
    a = (a - a.mean()) * _round_window(n)
    mag = np.abs(np.fft.fftshift(np.fft.fft2(a)))
    c = n // 2
    theta = np.arange(n_angle) * np.pi / n_angle
    rad = np.exp(np.linspace(np.log(r_min), np.log(r_max), n_radius))
    kx = c + rad[None, :] * np.cos(theta)[:, None]
    ky = c + rad[None, :] * np.sin(theta)[:, None]
    lp = ndimage.map_coordinates(np.log1p(mag), [ky, kx], order=1)
    lp = lp - lp.mean(axis=0, keepdims=True)
    return lp * np.hanning(n_radius)[None, :]


def _rotation_scale(sq_r: np.ndarray, sq_i: np.ndarray, n_angle: int = 360
                    ) -> tuple[float, float]:
    """Rotation (degrees, mod 180) and scale of ``sq_i`` relative to
    ``sq_r`` from the peak of their log-polar spectra's correlation."""
    n = sq_r.shape[0]
    n_radius = n_angle
    r_min, r_max = max(2.0, n / 64), 0.4 * n
    lp_r = _log_polar_spectrum(sq_r, n_angle, n_radius, r_min, r_max)
    lp_i = _log_polar_spectrum(sq_i, n_angle, n_radius, r_min, r_max)
    d_ang, d_lr = _peak_shift(lp_r, lp_i, upsample=20)
    step_lr = np.log(r_max / r_min) / (n_radius - 1)
    # |F_img|(rho, phi) = |F_ref|(rho / s, phi + theta) for img(x) = ref(s R x),
    # so the log-polar image moves by (-theta, +log s).
    return -d_ang * 180.0 / n_angle, float(np.exp(d_lr * step_lr))


def _block_mean(a: np.ndarray, k: int) -> np.ndarray:
    if k == 1:
        return a
    n0, n1 = (a.shape[0] // k) * k, (a.shape[1] // k) * k
    return a[:n0, :n1].reshape(n0 // k, k, n1 // k, k).mean(axis=(1, 3))


def _coarse_matrix(k: int) -> np.ndarray:
    """Map full-size pixel coordinates to those of a copy block-averaged by
    ``k`` (coarse pixel u covers full pixels k*u .. k*u + k - 1)."""
    return np.array([[1 / k, 0, 0.5 / k - 0.5], [0, 1 / k, 0.5 / k - 0.5], [0, 0, 1.0]])


def _warp_to_ref(img: np.ndarray, m: np.ndarray) -> np.ndarray:
    """Resample ``img`` onto the reference grid through ``m`` (img -> ref)."""
    xs, ys = tf.pixel_grid(img.shape)
    xf, yf = tf.apply(np.linalg.inv(m), xs, ys)
    return ndimage.map_coordinates(img, [yf, xf], order=1, mode="constant",
                                   cval=float(img.mean()))


def _coarse_shift_peaks(ref: np.ndarray, img: np.ndarray, n_peaks: int = 4,
                        smooth: float = 2.0, separation: int = 3
                        ) -> list[tuple[float, float]]:
    """Whole-pixel shifts (dx, dy), img -> ref, at the ``n_peaks`` highest
    separate peaks of the windowed cross-correlation of smoothed images."""
    w = _window(ref.shape)
    a = _normalise(ndimage.gaussian_filter(np.asarray(ref, float), smooth)) * w
    b = _normalise(ndimage.gaussian_filter(np.asarray(img, float), smooth)) * w
    cc = np.fft.ifft2(np.fft.fft2(b) * np.conj(np.fft.fft2(a))).real
    is_max = cc == ndimage.maximum_filter(cc, size=2 * separation + 1, mode="wrap")
    idx = np.argsort(np.where(is_max, cc, -np.inf), axis=None)[::-1][:n_peaks]
    n = np.array(cc.shape)
    out = []
    for i in idx:
        p = np.array(np.unravel_index(i, cc.shape), float)
        p[p > n / 2] -= n[p > n / 2]
        out.append((-p[1], -p[0]))
    return out


def estimate_similarity(ref: np.ndarray, img: np.ndarray,
                        search_deg: float = 20.0, search_step: float = 2.0,
                        coarse_size: int = 256, max_size: int = 512,
                        smooth: float = 1.0, return_score: bool = False):
    """Estimate rotation, isotropic scale and shift (img -> ref).

    Returns the 3x3 transform mapping ``img`` pixels onto ``ref`` pixels
    (and, with ``return_score``, its residual on smoothed images). Good to
    a few tenths of a degree, under 1% in scale and under a pixel on the
    test scenes: a starting point for :func:`refine`, not a final answer.

    Steps:

    1. On copies block-averaged to at most ``coarse_size`` px, collect
       candidate rotations: Fourier-Mellin (log-polar FFT magnitudes, which
       a shift does not change) on the raw frame and on the frame pre-shifted
       by the strongest cross-correlation peaks, each also turned by 180
       degrees, plus a grid every ``search_step`` degrees within
       ``+/-search_deg`` at the Fourier-Mellin scale. The grid catches
       scenes whose repeating structure (a spoked target, a grid of windows)
       makes the spectrum ambiguous. Each candidate gets its shift from
       cross-correlation of the de-rotated frame and is scored by residual.
    2. The best candidate is redone at full size, and further Fourier-Mellin
       passes on the aligned frame (central square, at most ``max_size`` px)
       remove most of the remaining rotation and scale error.

    Images are smoothed by ``smooth`` px for the spectra, because aliased
    detail in undersampled frames does not rotate with the scene.
    """
    ref = np.asarray(ref, float)
    img = np.asarray(img, float)
    if ref.shape != img.shape:
        raise ValueError("frames must have the same shape")

    def spectra_input(a, k):
        a = _block_mean(_central_square(a), k)
        return ndimage.gaussian_filter(a, smooth) if smooth > 0 else a

    def finisher(r, i):
        r_s = ndimage.gaussian_filter(_normalise(r), 1.0)
        i_s = ndimage.gaussian_filter(_normalise(i), 1.0)

        def finish(m0):
            m = estimate_translation(r, _warp_to_ref(i, m0)) @ m0
            return m, _residual(r_s, i_s, m)
        return finish

    # 1. Coarse candidates.
    kc = max(1, int(np.ceil(min(ref.shape) / coarse_size)))
    ref_c, img_c = _block_mean(ref, kc), _block_mean(img, kc)
    centre_c = ((ref_c.shape[1] - 1) / 2, (ref_c.shape[0] - 1) / 2)
    sq_rc = spectra_input(ref_c, 1)
    cands, scales = [], []
    for dx, dy in [(0.0, 0.0)] + _coarse_shift_peaks(ref_c, img_c, n_peaks=3):
        pre = tf.translation(dx, dy)
        angle, scale = _rotation_scale(sq_rc, spectra_input(_warp_to_ref(img_c, pre), 1))
        scales.append(scale)
        cands += [(angle, scale, pre), (angle + 180.0, scale, pre)]
    s_med = float(np.median(scales))
    for angle in np.arange(-search_deg, search_deg + 1e-9, search_step):
        cands.append((float(angle), s_med, tf.identity()))
    finish = finisher(ref_c, img_c)
    best = None
    for angle, scale, pre in cands:
        m0 = tf.similarity(0.0, 0.0, angle_deg=angle, scale=scale, center=centre_c) @ pre
        cand = finish(m0)
        if best is None or cand[1] < best[1]:
            best = cand

    # 2. Full size.
    D = _coarse_matrix(kc)
    m_full = np.linalg.inv(D) @ best[0] @ D
    finish = finisher(ref, img)
    best = finish(m_full)
    km = max(1, int(np.ceil(min(ref.shape) / max_size)))
    sq_r = spectra_input(ref, km)
    centre = ((ref.shape[1] - 1) / 2, (ref.shape[0] - 1) / 2)
    for _ in range(2):
        da, ds = _rotation_scale(sq_r, spectra_input(_warp_to_ref(img, best[0]), km))
        da = (da + 90.0) % 180.0 - 90.0
        cand = finish(tf.similarity(0.0, 0.0, angle_deg=da, scale=ds,
                                    center=centre) @ best[0])
        if cand[1] >= best[1]:
            break
        best = cand
    return (best[0], best[1]) if return_score else best[0]


# ------------------------------------------------------------ Lucas-Kanade
def refine(ref: np.ndarray, img: np.ndarray, init: np.ndarray,
           model: str = "affine", levels: tuple[float, ...] = (2.0, 1.0),
           iters: int = 50, tol: float = 1e-4, border: int = 4,
           max_size: int | None = 1024, max_points: int = 400_000) -> np.ndarray:
    """Gauss-Newton refinement of an affine or projective transform
    (img -> ref).

    Minimises ``sum_x (ref(W(x)) - g img(x) - o)^2`` over the warp and a
    gain ``g`` and offset ``o``, after normalising both images and smoothing
    them with each Gaussian sigma in ``levels`` in turn (coarse to fine).
    Fitting the gain and offset on the overlap matters when frames are far
    apart: the parts of a frame that fall outside the reference change its
    mean and contrast, and an uncorrected brightness mismatch biases the
    warp. The parameters are solved in
    coordinates centred on the frame and scaled to about [-1, 1], which keeps
    the 8-parameter problem well conditioned. At most ``max_points`` pixels
    on a regular sub-grid are used per step. Each level stops when an update
    moves the frame's corners by less than ``tol`` pixels. Returns the refined
    3x3 matrix.

    The last level is deliberately not 0: on undersampled frames the raw
    pixels are aliased, and fitting them directly biases the result (about
    0.1 px in tests). Ending at sigma 1 px kept errors near 0.02-0.03 px on
    the simulated frames in ``tests/``.

    Frames larger than ``max_size`` px on their short side are first
    refined on block-averaged copies, then given a last pass at full size
    at the finest level only, which needs only a few iterations.
    """
    if model not in ("affine", "homography"):
        raise ValueError(f"refine supports 'affine' or 'homography', not {model!r}")
    if max_size and min(img.shape) > max_size:
        k = int(np.ceil(min(img.shape) / max_size))
        D = _coarse_matrix(k)
        mc = refine(_block_mean(np.asarray(ref, float), k),
                    _block_mean(np.asarray(img, float), k),
                    D @ init @ np.linalg.inv(D), model, levels, iters, tol, border, None,
                    max_points)
        init = np.linalg.inv(D) @ mc @ D
        levels = levels[-1:]
    npar = 6 if model == "affine" else 8
    ref_n, img_n = _normalise(ref), _normalise(img)
    # Sample points: the frame's interior, thinned to a regular sub-grid of
    # at most ``max_points`` pixels on big frames.
    step = max(1, int(np.ceil(np.sqrt((img.shape[0] - 2 * border)
                                      * (img.shape[1] - 2 * border) / max_points))))
    yy, xx = np.mgrid[border:img.shape[0] - border:step,
                      border:img.shape[1] - border:step]
    xs, ys = xx.ravel().astype(float), yy.ravel().astype(float)
    iy, ix = yy.ravel(), xx.ravel()
    # Normalised coordinates u = (x - c) / s, the same map for both grids.
    cx, cy = (img.shape[1] - 1) / 2, (img.shape[0] - 1) / 2
    s = max(cx, cy, 1.0)
    N = np.array([[1 / s, 0, -cx / s], [0, 1 / s, -cy / s], [0, 0, 1.0]])
    Ninv = np.linalg.inv(N)
    xn, yn = (xs - cx) / s, (ys - cy) / s
    corners = np.array([[-cx, -cy], [cx, -cy], [-cx, cy], [cx, cy]]) / s
    hn = N @ np.asarray(init, float) @ Ninv
    hn = hn / hn[2, 2]
    if model == "affine":
        hn[2] = [0.0, 0.0, 1.0]
    gain, off = 1.0, 0.0

    def warp_n(h, u, v):
        w = h[2, 0] * u + h[2, 1] * v + 1.0
        return ((h[0, 0] * u + h[0, 1] * v + h[0, 2]) / w,
                (h[1, 0] * u + h[1, 1] * v + h[1, 2]) / w, w)

    for sigma in levels:
        r_s = ndimage.gaussian_filter(ref_n, sigma) if sigma > 0 else ref_n
        i_s = ndimage.gaussian_filter(img_n, sigma) if sigma > 0 else img_n
        gy, gx = np.gradient(r_s)
        for _ in range(iters):
            un, vn, w = warp_n(hn, xn, yn)
            xr, yr = s * un + cx, s * vn + cy
            valid = ((w > 0) & (xr >= border) & (xr <= ref.shape[1] - 1 - border)
                     & (yr >= border) & (yr <= ref.shape[0] - 1 - border))
            if valid.sum() < 100:
                break
            coords = [yr[valid], xr[valid]]
            warped = ndimage.map_coordinates(r_s, coords, order=3)
            gxw = s * ndimage.map_coordinates(gx, coords, order=1)
            gyw = s * ndimage.map_coordinates(gy, coords, order=1)
            u, v, wv = xn[valid], yn[valid], w[valid]
            cols = [gxw * u / wv, gxw * v / wv, gxw / wv,
                    gyw * u / wv, gyw * v / wv, gyw / wv]
            if npar == 8:
                gproj = gxw * un[valid] + gyw * vn[valid]
                cols += [-gproj * u / wv, -gproj * v / wv]
            iv = i_s[iy[valid], ix[valid]]
            cols += [-iv, -np.ones_like(iv)]
            J = np.column_stack(cols)
            r = warped - gain * iv - off
            H = J.T @ J
            g = J.T @ r
            k = npar + 2
            try:
                dp = -np.linalg.solve(H + 1e-9 * np.trace(H) / k * np.eye(k), g)
            except np.linalg.LinAlgError:
                break
            gain, off = gain + dp[npar], off + dp[npar + 1]
            new = hn.copy()
            new[0] += dp[0:3]
            new[1] += dp[3:6]
            if npar == 8:
                new[2, :2] += dp[6:8]
            c_old = np.column_stack(warp_n(hn, corners[:, 0], corners[:, 1])[:2])
            c_new = np.column_stack(warp_n(new, corners[:, 0], corners[:, 1])[:2])
            hn = new
            if s * np.abs(c_new - c_old).max() < tol:
                break
    m = Ninv @ hn @ N
    m = m / m[2, 2]
    if model == "affine":
        m[2] = [0.0, 0.0, 1.0]
    return m


def refine_affine(ref: np.ndarray, img: np.ndarray, init: np.ndarray,
                  levels: tuple[float, ...] = (2.0, 1.0),
                  iters: int = 50, tol: float = 1e-4, border: int = 4
                  ) -> np.ndarray:
    """Affine Gauss-Newton refinement; see :func:`refine`."""
    return refine(ref, img, init, "affine", levels, iters, tol, border)


# ------------------------------------------------------------------ stacks
@dataclass
class Registration:
    """Result of registering a stack: one transform per frame (frame ->
    reference), the normalised residual RMS after alignment, the fraction of
    each frame that lands on the reference, whether each frame passed the
    quality check (see :func:`register_stack`), and which initial guess was
    used."""
    transforms: list[np.ndarray]
    residual_rms: list[float]
    reference_index: int
    overlap: list[float] = field(default_factory=list)
    ok: list[bool] = field(default_factory=list)
    init: list[str] = field(default_factory=list)


def _overlap_mask(ref_shape, shape, m, border: int = 4) -> np.ndarray:
    xs, ys = tf.pixel_grid(shape)
    xr, yr = tf.apply(m, xs, ys)
    return ((xr >= border) & (xr <= ref_shape[1] - 1 - border)
            & (yr >= border) & (yr <= ref_shape[0] - 1 - border))


def _residual(r: np.ndarray, i: np.ndarray, m: np.ndarray, border: int = 4,
              order: int = 1) -> float:
    v = _overlap_mask(r.shape, i.shape, m, border)
    if v.sum() == 0:
        return float("nan")
    xs, ys = tf.pixel_grid(i.shape)
    xr, yr = tf.apply(m, xs[v], ys[v])
    w = ndimage.map_coordinates(r, [yr, xr], order=order)
    return float(np.sqrt(np.mean((w - i[v]) ** 2)))


def residual_rms(ref: np.ndarray, img: np.ndarray, m: np.ndarray,
                 border: int = 4, smooth: float = 0.0) -> float:
    """RMS difference of the normalised images over their overlap, after
    mapping ``ref`` onto ``img``'s grid through ``m`` (both optionally
    smoothed by ``smooth`` px). About 1.4 for unrelated images."""
    r, i = _normalise(ref), _normalise(img)
    if smooth > 0:
        r, i = ndimage.gaussian_filter(r, smooth), ndimage.gaussian_filter(i, smooth)
    return _residual(r, i, m, border, order=3)


def initial_guess(ref: np.ndarray, img: np.ndarray, init: str = "auto"
                  ) -> tuple[np.ndarray, str]:
    """Starting transform for :func:`refine`, and the method that gave it."""
    if init not in INITS:
        raise ValueError(f"unknown init {init!r}")
    if init == "translation":
        return estimate_translation(ref, img), "translation"
    if init == "similarity":
        return estimate_similarity(ref, img), "similarity"
    mt = estimate_translation(ref, img)
    st = residual_rms(ref, img, mt, smooth=1.0)
    ms, ss = estimate_similarity(ref, img, return_score=True)
    return (ms, "similarity") if ss < st else (mt, "translation")


def register_stack(frames: list[np.ndarray], reference_index: int = 0,
                   model: str = "affine", init: str = "auto",
                   min_overlap: float = 0.3, max_residual_ratio: float = 2.0
                   ) -> Registration:
    """Register every frame to ``frames[reference_index]``.

    ``model`` is ``"translation"``, ``"affine"`` or ``"homography"``;
    ``init`` picks the starting guess for the last two (see the module
    docstring).

    A frame is flagged as not ``ok`` when less than ``min_overlap`` of it
    lands on the reference, or (with at least 3 other frames) when its
    residual is more than ``max_residual_ratio`` times the median residual
    of the others, which usually means the alignment failed or the frame is
    blurred.
    """
    if model not in MODELS:
        raise ValueError(f"unknown model {model!r}")
    if init not in INITS:
        raise ValueError(f"unknown init {init!r}")
    ref = np.asarray(frames[reference_index], float)
    mats, res, ovl, how = [], [], [], []
    for k, f in enumerate(frames):
        f = np.asarray(f, float)
        if k == reference_index:
            m, h = tf.identity(), "reference"
        elif model == "translation":
            m, h = estimate_translation(ref, f), "translation"
        else:
            m, h = initial_guess(ref, f, init)
            m = refine(ref, f, m, model)
        mats.append(m)
        how.append(h)
        res.append(residual_rms(ref, f, m))
        ovl.append(float(_overlap_mask(ref.shape, f.shape, m).mean()))
    others = [r for k, r in enumerate(res) if k != reference_index and np.isfinite(r)]
    med = float(np.median(others)) if others else 0.0
    ok = []
    for k, (r, o) in enumerate(zip(res, ovl)):
        if k == reference_index:
            ok.append(True)
            continue
        good = bool(np.isfinite(r) and o >= min_overlap)
        if good and len(others) >= 3:
            good = r <= max(max_residual_ratio * med, med + 0.05)
        ok.append(bool(good))
    return Registration(mats, res, reference_index, ovl, ok, how)
