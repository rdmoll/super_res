"""Simulated benchmark: drizzle vs single-frame and mean-stack baselines on
a known scene. Used by ``super-res demo`` and ``examples/benchmark.py``."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import ndimage

from . import metrics as M
from . import transforms as tf
from .pipeline import super_resolve
from .simulate import simulate_handheld_stack, simulate_stack


def mean_stack(frames, transforms):
    """Align every frame onto the reference grid (cubic resampling) and
    average: noise drops, resolution doesn't improve."""
    shape = frames[0].shape
    xs, ys = tf.pixel_grid(shape)
    acc = np.zeros(shape)
    for f, m in zip(frames, transforms):
        inv = np.linalg.inv(m)
        xf, yf = tf.apply(inv, xs, ys)
        acc += ndimage.map_coordinates(np.asarray(f, float), [yf, xf], order=3, mode="nearest")
    return acc / len(frames)


def run_benchmark(n_frames: int = 16, pixfrac: float = 0.6, noise: float = 0.02,
                  seed: int = 1, model: str = "affine", scale: float = 2.0,
                  gain_jitter: float = 0.0, out_dir: str | None = None,
                  handheld: bool = False) -> dict:
    sim = simulate_handheld_stack if handheld else simulate_stack
    st = sim(n_frames=n_frames, noise=noise, seed=seed, gain_jitter=gain_jitter)
    res = super_resolve(st.frames, scale=scale, pixfrac=pixfrac, model=model)
    ref = st.reference(scale)
    border = int(8 * scale)
    mask = M.interior_mask(ref.shape, border) & (res.weight > 0)
    images = {
        "reference": ref,
        "single_frame_cubic": M.upsample(st.frames[0], scale),
        "mean_stack_cubic": M.upsample(mean_stack(st.frames, res.registration.transforms), scale),
        "drizzle": res.image,
    }
    reg_err = [M.registration_error(e, t, st.shape)
               for e, t in zip(res.registration.transforms, st.transforms)]
    summary = {
        "frames": n_frames, "pixfrac": pixfrac, "noise": noise, "seed": seed,
        "model": model, "scale": scale, "handheld": handheld,
        "frames_used": res.diagnostics["n_used"],
        "registration_error_px": {"mean": round(float(np.mean(reg_err[1:])), 4),
                                  "max": round(float(np.max(reg_err)), 4)},
        "phase_coverage_4x4": res.diagnostics["phase_coverage_4x4"],
        "empty_output_pixels": res.diagnostics["empty_output_pixels"],
        "methods": {},
    }
    for k, im in images.items():
        entry = {"bar_contrast": {str(p): round(v, 3) for p, v in
                                  M.bar_contrast(im, st.bars, st.oversample, scale).items()}}
        if k != "reference":
            entry["rmse"] = round(M.rmse(im, ref, mask), 5)
        summary["methods"][k] = entry
    out = {"summary": summary, "images": images, "weight": res.weight}
    if out_dir:
        d = Path(out_dir)
        d.mkdir(parents=True, exist_ok=True)
        (d / "benchmark.json").write_text(json.dumps(summary, indent=1))
        np.savez_compressed(d / "benchmark_images.npz", weight=res.weight, **images)
        try:
            _figure(images, st, scale, d / "bars.png")
        except ImportError:
            pass
    return out


def _figure(images, st, scale, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    q = st.oversample / scale
    b0, b1 = st.bars[0], st.bars[-1]
    sl = (slice(int((b0.y0 - 4 * q) / q), int((b0.y0 + b0.h + 4 * q) / q)),
          slice(int((b0.x0 - 4 * q) / q), int((b1.x0 + b1.w + 4 * q) / q)))
    titles = {"reference": "Reference (ideal detector, pixels 1/scale the size)",
              "single_frame_cubic": "One frame, cubic upsample",
              "mean_stack_cubic": "Mean of aligned frames, cubic upsample",
              "drizzle": "Drizzle"}
    fig, ax = plt.subplots(4, 1, figsize=(11, 9))
    for a, (k, im) in zip(ax, images.items()):
        a.imshow(im[sl], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        a.set_title(titles[k], fontsize=10)
        a.axis("off")
    periods = ", ".join(f"{b.period / st.oversample:g}" for b in st.bars)
    fig.text(0.5, 0.01, f"Bar periods left to right: {periods} detector px",
             ha="center", fontsize=9)
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    fig.savefig(path, dpi=110)
    plt.close(fig)
