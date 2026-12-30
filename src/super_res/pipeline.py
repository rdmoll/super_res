"""End-to-end super-resolution of a stack of stills: register, (optionally)
match brightness, drizzle, and report diagnostics."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import transforms as tf
from .drizzle import DrizzleResult, drizzle_stack, match_radiometry
from .registration import Registration, register_stack


@dataclass
class SuperResResult:
    image: np.ndarray                 # (H, W) or (H, W, C)
    weight: np.ndarray                # (H, W)
    registration: Registration
    gains: list[float]
    offsets: list[float]
    diagnostics: dict = field(default_factory=dict)


def to_luminance(img: np.ndarray) -> np.ndarray:
    img = np.asarray(img, float)
    if img.ndim == 2:
        return img
    if img.shape[2] >= 3:
        return img[..., 0] * 0.2126 + img[..., 1] * 0.7152 + img[..., 2] * 0.0722
    return img.mean(axis=2)


def phase_coverage(transforms: list[np.ndarray], shape: tuple[int, int],
                   bins: int = 4) -> float:
    """Fraction of a ``bins x bins`` grid of sub-pixel phases that the
    frames' pixel centres land on (sampled at the image centre). Near 1 means
    the dithers cover the pixel well; low values mean clustered dithers and a
    risk of holes or little resolution gain."""
    cy, cx = (shape[0] - 1) / 2, (shape[1] - 1) / 2
    hit = np.zeros((bins, bins), bool)
    for m in transforms:
        x, y = tf.apply(m, np.array([cx]), np.array([cy]))
        fx = (x[0] + 0.5) % 1.0
        fy = (y[0] + 0.5) % 1.0
        hit[min(int(fy * bins), bins - 1), min(int(fx * bins), bins - 1)] = True
    return float(hit.mean())


def super_resolve(frames: list[np.ndarray], scale: float = 2.0,
                  pixfrac: float = 0.6, model: str = "affine",
                  reference_index: int = 0, radiometry: bool = True,
                  weights: str | None = "noise",
                  masks: list[np.ndarray] | None = None,
                  init: str = "auto", reject_bad_frames: bool = True
                  ) -> SuperResResult:
    """Register ``frames`` (2D grayscale or 3D colour, all the same shape) to
    ``frames[reference_index]`` and drizzle them onto a ``scale``x finer grid.

    Registration runs on luminance; colour channels are drizzled separately
    with the shared transforms. ``model`` is ``"translation"``,
    ``"affine"`` or ``"homography"`` (hand-held with tilt), and ``init``
    the starting guess (see :func:`super_res.registration.register_stack`).
    With ``radiometry`` each frame gets a gain and offset fitted against the
    reference (on luminance) before drizzling, to absorb exposure or
    illumination changes. With ``reject_bad_frames``, frames that failed the
    registration check are left out of the drizzle and listed in
    ``diagnostics["rejected_frames"]``.
    """
    frames = [np.asarray(f, np.float32) for f in frames]
    if len({f.shape for f in frames}) != 1:
        raise ValueError("all frames must have the same shape")
    lum = [to_luminance(f) for f in frames]
    reg = register_stack(lum, reference_index, model, init=init)
    use = [ok or not reject_bad_frames for ok in reg.ok]
    ref = lum[reference_index]
    gains, offsets = [], []
    for k, (l, m) in enumerate(zip(lum, reg.transforms)):
        if radiometry and k != reference_index:
            g, o = match_radiometry(ref, l, m)
        else:
            g, o = 1.0, 0.0
        gains.append(g)
        offsets.append(o)
    adj = [g * f + o for f, g, o, u in zip(frames, gains, offsets, use) if u]
    mats = [m for m, u in zip(reg.transforms, use) if u]
    if masks is not None:
        masks = [mk for mk, u in zip(masks, use) if u]

    shape2d = frames[0].shape[:2]
    if frames[0].ndim == 2:
        r: DrizzleResult = drizzle_stack(adj, mats, scale, pixfrac,
                                         ref_shape=shape2d, weights=weights, masks=masks)
        image, weight = r.image, r.weight
    else:
        chans, weight = [], None
        for c in range(frames[0].shape[2]):
            r = drizzle_stack([a[..., c] for a in adj], mats, scale,
                              pixfrac, ref_shape=shape2d, weights=weights, masks=masks)
            chans.append(r.image)
            weight = r.weight
        image = np.dstack(chans)

    c = ((shape2d[1] - 1) / 2, (shape2d[0] - 1) / 2)
    shift = [np.array(tf.apply(m, np.array(c[0]), np.array(c[1]))) - c
             for m in reg.transforms]
    diag = dict(
        n_frames=len(frames), n_used=int(sum(use)), scale=scale, pixfrac=pixfrac,
        model=model, init=init, reference_index=reference_index,
        rejected_frames=[k for k, u in enumerate(use) if not u],
        registration_ok=list(reg.ok),
        empty_output_pixels=int((weight == 0).sum()),
        empty_output_fraction=float((weight == 0).mean()),
        phase_coverage_4x4=phase_coverage(mats, shape2d),
        residual_rms=[round(v, 4) for v in reg.residual_rms],
        overlap=[round(v, 4) for v in reg.overlap],
        init_used=list(reg.init),
        rotation_deg=[round(tf.rotation_deg(m, c), 4) for m in reg.transforms],
        scale_change=[round(tf.linear_scale(m, c) - 1, 6) for m in reg.transforms],
        tilt=[round(tf.perspective_strength(m, shape2d), 6) for m in reg.transforms],
        shift_px=[[round(float(d[0]), 4), round(float(d[1]), 4)] for d in shift],
        gains=[round(g, 4) for g in gains], offsets=[round(o, 4) for o in offsets],
    )
    return SuperResResult(image, weight, reg, gains, offsets, diag)
