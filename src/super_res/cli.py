"""Command line: ``super-res drizzle`` for real stills, ``super-res demo``
for the simulated benchmark."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def _cmd_drizzle(a: argparse.Namespace) -> int:
    from .io import read_image, write_preview, write_tiff
    from .pipeline import super_resolve

    paths = sorted(Path(p) for p in a.frames) if a.sort else [Path(p) for p in a.frames]
    if len(paths) < 2:
        print("need at least 2 frames", file=sys.stderr)
        return 2
    frames = [read_image(p) for p in paths]
    res = super_resolve(frames, scale=a.scale, pixfrac=a.pixfrac, model=a.model,
                        reference_index=a.reference, radiometry=not a.no_radiometry,
                        weights=None if a.weights == "equal" else "noise",
                        init=a.init, reject_bad_frames=not a.keep_bad_frames)
    write_tiff(a.output, res.image)
    if a.weight_out:
        write_tiff(a.weight_out, res.weight)
    if a.preview:
        img = res.image
        if img.ndim == 3 and a.preview_gray:
            img = img.mean(axis=2)
        write_preview(a.preview, img)
    d = dict(res.diagnostics, inputs=[str(p) for p in paths], output=str(a.output))
    if a.report:
        Path(a.report).write_text(json.dumps(d, indent=1))
    print(f"{len(frames)} frames -> {a.output}  ({res.image.shape[1]}x{res.image.shape[0]}, "
          f"scale {a.scale}, pixfrac {a.pixfrac})")
    print(f"phase coverage {d['phase_coverage_4x4']:.2f}, empty output pixels "
          f"{d['empty_output_pixels']} ({100 * d['empty_output_fraction']:.2f}%)")
    if d["rejected_frames"]:
        names = ", ".join(paths[k].name for k in d["rejected_frames"])
        print(f"warning: left out {len(d['rejected_frames'])} frame(s) that didn't "
              f"align well: {names}. Use --keep-bad-frames to keep them.",
              file=sys.stderr)
    worst = int(np.nanargmax(res.registration.residual_rms))
    print(f"largest registration residual: frame {worst} "
          f"({res.registration.residual_rms[worst]:.3f}, normalised units)")
    if d["phase_coverage_4x4"] < 0.5:
        print("warning: sub-pixel dithers are clustered; expect little gain. "
              "Try more frames or larger pixfrac.", file=sys.stderr)
    if d["empty_output_fraction"] > 0.001:
        print("warning: some output pixels got no data; raise pixfrac or add frames.",
              file=sys.stderr)
    return 0


def _cmd_demo(a: argparse.Namespace) -> int:
    from .benchmark import run_benchmark
    out = run_benchmark(n_frames=a.frames, pixfrac=a.pixfrac, noise=a.noise,
                        seed=a.seed, model=a.model, out_dir=a.out_dir,
                        handheld=a.handheld)
    print(json.dumps(out["summary"], indent=1))
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="super-res", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("drizzle", help="super-resolve a stack of stills")
    d.add_argument("frames", nargs="+", help="input images (TIFF, PNG, JPEG, ...)")
    d.add_argument("-o", "--output", required=True, help="output float32 TIFF")
    d.add_argument("--scale", type=float, default=2.0, help="output pixels per input pixel (default 2)")
    d.add_argument("--pixfrac", type=float, default=0.6, help="drop size, 0-1 (default 0.6)")
    d.add_argument("--model", choices=["affine", "homography", "translation"],
                   default="affine",
                   help="motion model: affine (shift, rotation, scale), homography "
                        "(also camera tilt; best for hand-held), translation (fixed camera)")
    d.add_argument("--init", choices=["auto", "similarity", "translation"], default="auto",
                   help="starting guess for affine/homography: auto tries both a shift-only "
                        "guess and a rotation+scale search and keeps the better")
    d.add_argument("--keep-bad-frames", action="store_true",
                   help="drizzle frames that failed the alignment check too")
    d.add_argument("--reference", type=int, default=0, help="index of the reference frame")
    d.add_argument("--weights", choices=["noise", "equal"], default="noise")
    d.add_argument("--no-radiometry", action="store_true",
                   help="skip per-frame gain/offset matching")
    d.add_argument("--no-sort", dest="sort", action="store_false",
                   help="keep frames in the given order (default sorts by path)")
    d.add_argument("--weight-out", help="also write the weight map (TIFF)")
    d.add_argument("--preview", help="also write an 8-bit PNG/JPEG preview")
    d.add_argument("--preview-gray", action="store_true", help="grayscale preview for colour input")
    d.add_argument("--report", help="write registration and coverage diagnostics (JSON)")
    d.set_defaults(func=_cmd_drizzle)

    m = sub.add_parser("demo", help="run the simulated benchmark")
    m.add_argument("--frames", type=int, default=16)
    m.add_argument("--pixfrac", type=float, default=0.6)
    m.add_argument("--noise", type=float, default=0.02)
    m.add_argument("--seed", type=int, default=1)
    m.add_argument("--model", choices=["affine", "homography", "translation"],
                   default="affine")
    m.add_argument("--handheld", action="store_true",
                   help="simulate hand-held motion (shifts to 15 px, rotation to 10 deg, "
                        "scale to 5%%, tilt)")
    m.add_argument("--out-dir", help="write images, figure and results here")
    m.set_defaults(func=_cmd_demo)

    a = p.parse_args(argv)
    return a.func(a)


if __name__ == "__main__":
    raise SystemExit(main())
