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
  affine model by default (shift, small rotation, scale, shear) or
  `--model translation` for a fixed camera.
- Each frame's gain and offset are matched to the reference unless
  `--no-radiometry`.
- Frames are weighted by inverse noise variance (estimated per frame).
- Colour input is registered on luminance and drizzled per channel.
- Output is a float32 TIFF; `--weight-out` saves the weight map.
- The report lists per-frame shift, rotation, scale, gain, registration
  residual, sub-pixel phase coverage, and empty output pixels. It warns
  when dithers are clustered or output pixels got no data.

Python:

```python
import super_res as sr
from super_res.pipeline import super_resolve

res = super_resolve(frames, scale=2.0, pixfrac=0.6, model="affine")
res.image, res.weight, res.diagnostics
```

Lower-level pieces: `sr.register_stack`, `sr.drizzle_stack` (takes masks and
weight maps), `sr.match_radiometry`, `sr.simulate_stack`, `sr.metrics`.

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

## Notes for real stills

- **Motion**: the affine refinement starts from an FFT translation estimate.
  It expects rotation of a few degrees at most and scale changes of a few
  percent. Hand-held bursts with larger motion, or scenes with parallax,
  need a feature-based initial guess or a homography (not yet implemented).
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
