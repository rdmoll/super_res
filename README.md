# super_res

Implementation of super resolution algorithms for optical stills.

The first algorithm is **Drizzle** (Fruchter & Hook 2002, via the STScI
[`drizzle`](https://github.com/spacetelescope/drizzle) package): register a
stack of slightly offset, undersampled stills, then "rain" each input pixel,
shrunk to a drop of side `pixfrac`, onto a finer output grid. With 8 or more
well-dithered frames it recovers detail above the detector's Nyquist limit.
It needs no PSF model.

## Install

```bash
pip install -e ".[plot,test]"     # plot = matplotlib for the benchmark figure
```

## Use

Command line, on a folder of stills:

```bash
super-res drizzle frames/*.tif -o sr.tif --scale 2 --pixfrac 0.6 \
    --report sr.json --preview sr.png
```

- Frames are registered to the first one (`--reference` to change), with an
  affine model by default (shift, rotation, scale, shear),
  `--model homography` for hand-held shots where the camera also tilts, or
  `--model translation` for a fixed camera. Large rotations, scale changes
  and shifts are handled (see [Hand-held stills](#hand-held-stills)).
- Frames that don't align well (blurred, a different scene, failed
  registration) are left out with a warning, unless `--keep-bad-frames`.
- Each frame's gain and offset are matched to the reference unless
  `--no-radiometry`.
- Frames are weighted by inverse noise variance (estimated per frame).
- Colour input is registered on luminance and drizzled per channel.
- Output is a float32 TIFF; `--weight-out` saves the weight map.
- The report lists per-frame shift and rotation (of the image centre),
  scale, tilt, gain, registration residual, overlap with the reference and
  which frames were left out, plus sub-pixel phase coverage and empty output
  pixels. It warns when dithers are clustered or output pixels got no data.

Python:

```python
import super_res as sr
from super_res.pipeline import super_resolve

res = super_resolve(frames, scale=2.0, pixfrac=0.6, model="homography")
res.image, res.weight, res.diagnostics
```

Lower-level pieces: `sr.register_stack`, `sr.estimate_similarity`,
`sr.refine`, `sr.drizzle_stack` (takes masks and weight maps),
`sr.match_radiometry`, `sr.simulate_stack`, `sr.simulate_handheld_stack`,
`sr.metrics`.

## Benchmark

`super-res demo` or `python examples/benchmark.py` simulates 16 frames of a
known scene (bar targets, Siemens star, point sources). The optical PSF is
narrower than a pixel, so the detector is undersampled. Each frame has a
random shift of up to ±2 px, a rotation of up to ±1° and a scale change of
up to ±0.5%, plus noise. The result is compared with an ideal detector with
2x finer pixels.

| method (16 frames, pixfrac 0.6) | RMSE | bar contrast at 2 px | 1.75 px | 1.5 px |
|---|---|---|---|---|
| ideal 2x-finer detector | 0 | 0.72 | 0.57 | 0.49 |
| one frame, cubic upsample | 0.058 | 0.00 | 0.14 | 0.05 |
| mean of aligned frames, cubic | 0.058 | 0.07 | 0.10 | 0.04 |
| **drizzle** | **0.045** | **0.32** | **0.27** | **0.15** |

The affine registration error is 0.029 px on average. 2 px is the detector's
Nyquist period, where a single frame aliases or loses the bars depending on
its sampling phase.

![bar targets](docs/benchmark_bars.png)

RMSE / contrast at 2 px against frame count and `pixfrac`:

| frames | 1.0 | 0.8 | 0.6 | 0.4 |
|---|---|---|---|---|
| 4 | 0.055 / 0.40 | 0.052 / 0.46 | 0.051 / 0.50 | 0.049 / 0.49 |
| 8 | 0.055 / 0.27 | 0.051 / 0.31 | 0.047 / 0.34 | 0.046 / 0.35 |
| 16 | 0.054 / 0.24 | 0.049 / 0.28 | 0.045 / 0.32 | 0.042 / 0.34 |
| 32 | 0.054 / 0.33 | 0.049 / 0.38 | 0.045 / 0.42 | 0.042 / 0.45 |

RMSE falls steadily with more frames and smaller `pixfrac`. Contrast at a
single period depends on how the random dithers happen to land, so it
varies more.

## Hand-held stills

Registration runs in two stages:

1. **Starting guess** (`--init auto`, the default): a shift-only FFT
   estimate and a rotation and scale search, keeping whichever fits better.
   The search reads rotation and scale from the log-polar FFT magnitude
   (Fourier-Mellin), which a shift doesn't change, and also tries a grid of
   rotations within ±20°, because repeating structure (a grid of windows, a
   spoked target) can make the spectrum ambiguous. It works on copies at
   most 256 px across, so it stays quick on big photos.
2. **Refinement**: Gauss-Newton (Lucas-Kanade) over 6 affine or 8
   projective parameters, coarse to fine, with a gain and offset fitted at
   the same time. That matters for large shifts: the part of a frame
   outside the reference changes its overall brightness, and an uncorrected
   mismatch biased the fit by about 0.1 px. Big frames are refined on
   reduced copies first and finished at full size on up to 400,000 sampled
   pixels.

A frame is left out if under 30% of it lands on the reference or its
residual is more than twice the median of the others.

`super-res demo --handheld --model homography` simulates 16 frames with
shifts of up to ±15 px (12% of the 128 px frame), rotations of up to ±10°,
scale changes of up to ±5% and a camera tilt of up to about 1.5% scale
change from centre to edge:

| registration (16 hand-held frames) | mean error | worst frame | frames lost | drizzle RMSE | contrast at 2 px |
|---|---|---|---|---|---|
| before this change (affine, shift-only start) | 1.33 px | 7.9 px | 0 (2 misaligned, drizzled anyway) | 0.056 | 0.27 |
| affine, auto start | 0.33 px | 0.50 px | 0 | 0.047 | 0.33 |
| **homography, auto start** | **0.043 px** | **0.079 px** | **0** | **0.046** | **0.34** |
| (fixed camera, for comparison) | 0.029 px | 0.055 px | 0 | 0.045 | 0.32 |

The affine model can't represent the tilt, which leaves about 0.3 px of
error near the corners; use `--model homography` for hand-held shots.

Speed, on a 4-core cloud machine: about 0.5 s a frame at 128x128 and about
10 s a frame at 2100x1400 (3 MP), with the starting guess and refinement
roughly half each. The auto start makes registration 3 to 4 times slower on
small frames; `--init translation` skips it for a fixed camera.

## Notes for real stills

- **Motion**: `--model homography` covers a hand-held camera that turns
  and tilts. It does not cover parallax (near objects moving against the
  background when the camera moves sideways) or moving subjects: mask them,
  or let the bad-frame check drop frames where they dominate.
- **Motion blur**: a blurred frame registers but adds little detail; the
  residual check catches only bad cases, so look at `residual_rms` in the
  report.
- **Undersampling is the point**: drizzle helps when the optics resolve
  finer than the pixel pitch. A well-sampled camera gains mainly noise
  averaging.
- **Moving objects, saturation, hot pixels**: pass boolean `masks` to
  `drizzle_stack`.
- **pixfrac**: smaller is sharper, but needs more frames that cover the
  pixel's sub-pixel phases. Check `empty_output_pixels` and the weight map.

## Tests

```bash
pytest
```
