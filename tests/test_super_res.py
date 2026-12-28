import json

import numpy as np
import pytest

import super_res as sr
from super_res import metrics as M
from super_res import transforms as tf
from super_res.cli import main
from super_res.io import read_image, write_tiff
from super_res.pipeline import phase_coverage, super_resolve


@pytest.fixture(scope="module")
def stack():
    return sr.simulate_stack(n_frames=12, seed=7)


@pytest.fixture(scope="module")
def handheld():
    # Seed 13 includes a frame (8.6 deg, 0.96x, ~12 px) that a plain
    # Fourier-Mellin start gets wrong; the rotation grid search fixes it.
    return sr.simulate_handheld_stack(n_frames=10, seed=13)


@pytest.fixture(scope="module")
def shift_only():
    return sr.simulate_stack(n_frames=6, seed=3, max_rotation_deg=0.0,
                             max_scale_change=0.0)


# ------------------------------------------------------------- transforms
def test_similarity_round_trip():
    m = tf.similarity(1.5, -0.25, angle_deg=0.7, scale=1.002, center=(10, 20))
    assert np.allclose(tf.from_params(tf.to_params(m)), m)
    assert tf.rotation_deg(m) == pytest.approx(0.7, abs=1e-9)
    assert tf.linear_scale(m) == pytest.approx(1.002, abs=1e-9)


def test_homography_helpers():
    shape = (100, 140)
    h = tf.homography_from_tilt(0.01, -0.02, shape) @ tf.similarity(3, -2, 5, 1.02)
    assert not tf.is_affine(h)
    x, y = np.array([0.0, 70.0, 139.0]), np.array([0.0, 50.0, 99.0])
    xr, yr = tf.apply(h, x, y)
    xb, yb = tf.apply(np.linalg.inv(h), xr, yr)
    assert np.allclose([xb, yb], [x, y])
    # Numerical Jacobian matches the analytic one.
    e = 1e-5
    j = tf.jacobian(h, 30.0, 40.0)
    for col, (dx, dy) in enumerate([(e, 0), (0, e)]):
        p1 = np.array(tf.apply(h, np.array(30.0 + dx), np.array(40.0 + dy)))
        p0 = np.array(tf.apply(h, np.array(30.0 - dx), np.array(40.0 - dy)))
        assert np.allclose((p1 - p0) / (2 * e), j[:, col], atol=1e-6)
    assert tf.perspective_strength(h, shape) > 0.01
    assert tf.perspective_strength(tf.similarity(1, 2, 3, 1.1), shape) == 0.0


def test_upsample_matrix_aligns_pixel_edges():
    u = tf.upsample_matrix(2.0)
    x, _ = tf.apply(u, np.array([-0.5, 0.0, 0.5]), np.zeros(3))
    assert np.allclose(x, [-0.5, 0.5, 1.5])


# ----------------------------------------------------------- registration
def test_translation_registration_subpixel(shift_only):
    ref = shift_only.frames[0]
    errs = [M.registration_error(sr.estimate_translation(ref, f), t, shift_only.shape)
            for f, t in zip(shift_only.frames[1:], shift_only.transforms[1:])]
    assert max(errs) < 0.08


def test_affine_registration_recovers_rotation_and_shift(stack):
    reg = sr.register_stack(stack.frames, model="affine")
    errs = [M.registration_error(e, t, stack.shape)
            for e, t in zip(reg.transforms, stack.transforms)]
    assert np.mean(errs) < 0.05
    assert max(errs) < 0.1
    for e, t in zip(reg.transforms, stack.transforms):
        assert tf.rotation_deg(e) == pytest.approx(tf.rotation_deg(t), abs=0.03)


def test_similarity_estimate_handles_large_motion(handheld):
    ref = handheld.frames[0]
    for f, t in zip(handheld.frames[1:], handheld.transforms[1:]):
        assert M.registration_error(sr.estimate_similarity(ref, f), t, handheld.shape) < 1.0


def test_similarity_estimate_any_rotation(stack):
    c = ((stack.shape[1] - 1) / 2, (stack.shape[0] - 1) / 2)
    rot = np.rot90(stack.frames[0])          # a 90 degree turn
    m = sr.estimate_similarity(stack.frames[0], rot)
    assert abs(abs(tf.rotation_deg(m, c)) - 90) < 0.5


def test_homography_registration_handheld(handheld):
    reg = sr.register_stack(handheld.frames, model="homography")
    errs = [M.registration_error(e, t, handheld.shape)
            for e, t in zip(reg.transforms, handheld.transforms)]
    assert np.mean(errs[1:]) < 0.08
    assert max(errs) < 0.15
    assert all(reg.ok)


def test_translation_start_fails_where_auto_succeeds(handheld):
    # The old behaviour (shift-only start) loses some hand-held frames;
    # those are flagged rather than silently drizzled.
    old = sr.register_stack(handheld.frames, model="affine", init="translation")
    errs = np.array([M.registration_error(e, t, handheld.shape)
                     for e, t in zip(old.transforms, handheld.transforms)])
    assert (errs > 2).any()
    assert not all(old.ok[k] for k in np.flatnonzero(errs > 2))


def test_bad_frame_is_rejected(shift_only):
    rng = np.random.default_rng(2)
    frames = list(shift_only.frames) + [rng.normal(0.5, 0.2, shift_only.shape).astype(np.float32)]
    res = super_resolve(frames, model="affine")
    assert res.diagnostics["rejected_frames"] == [len(frames) - 1]
    assert res.diagnostics["n_used"] == len(frames) - 1
    keep = super_resolve(frames, model="affine", reject_bad_frames=False)
    assert keep.diagnostics["rejected_frames"] == []


# ---------------------------------------------------------------- drizzle
def test_single_frame_identity_scale1_reproduces_input():
    rng = np.random.default_rng(0)
    img = rng.random((40, 50)).astype(np.float32)
    r = sr.drizzle_stack([img], [tf.identity()], scale=1.0, pixfrac=1.0, weights=None)
    assert np.allclose(r.image, img, atol=1e-5)
    assert np.all(r.weight > 0)


def test_masked_pixels_are_ignored():
    img = np.ones((30, 30), np.float32)
    bad = img.copy()
    bad[10, 10] = 1e6
    mask = np.zeros_like(img, bool)
    mask[10, 10] = True
    r = sr.drizzle_stack([img, bad], [tf.identity(), tf.identity()], scale=1.0,
                         pixfrac=1.0, weights=None, masks=[None, mask])
    assert np.allclose(r.image, 1.0, atol=1e-5)


def test_noise_estimate():
    rng = np.random.default_rng(1)
    x = np.linspace(0, 1, 200)
    img = np.add.outer(x, x) + rng.normal(0, 0.05, (200, 200))
    assert sr.estimate_noise(img) == pytest.approx(0.05, rel=0.1)


def test_drizzle_beats_single_frame(stack):
    res = super_resolve(stack.frames, scale=2.0, pixfrac=0.6)
    ref = stack.reference(2.0)
    mask = M.interior_mask(ref.shape, 16) & (res.weight > 0)
    single = M.upsample(stack.frames[0], 2.0)
    assert res.diagnostics["empty_output_pixels"] == 0
    assert M.rmse(res.image, ref, mask) < 0.9 * M.rmse(single, ref, mask)
    c_drz = M.bar_contrast(res.image, stack.bars, stack.oversample, 2.0)
    c_one = M.bar_contrast(single, stack.bars, stack.oversample, 2.0)
    # Bars at the detector's Nyquist period (2 px) and finer.
    for p in (2.0, 1.75, 1.5):
        assert c_drz[p] > c_one[p] + 0.05


def test_handheld_drizzle_beats_single_frame(handheld):
    res = super_resolve(handheld.frames, scale=2.0, pixfrac=0.6, model="homography")
    ref = handheld.reference(2.0)
    mask = M.interior_mask(ref.shape, 16) & (res.weight > 0)
    single = M.upsample(handheld.frames[0], 2.0)
    assert res.diagnostics["rejected_frames"] == []
    assert M.rmse(res.image, ref, mask) < 0.9 * M.rmse(single, ref, mask)
    c_drz = M.bar_contrast(res.image, handheld.bars, handheld.oversample, 2.0)
    c_one = M.bar_contrast(single, handheld.bars, handheld.oversample, 2.0)
    for p in (2.0, 1.75, 1.5):
        assert c_drz[p] > c_one[p] + 0.05
    d = res.diagnostics
    assert max(d["tilt"]) > 0
    assert max(abs(r) for r in d["rotation_deg"]) > 5


def test_radiometry_recovers_gain():
    st = sr.simulate_stack(n_frames=4, seed=5, gain_jitter=0.1)
    res = super_resolve(st.frames)
    for g_true, g_fit in zip(st.gains, res.gains):
        assert g_fit * g_true == pytest.approx(1.0, abs=0.01)


def test_colour_stack(stack):
    frames = [np.dstack([f, 0.5 * f, 0.25 * f]) for f in stack.frames[:6]]
    res = super_resolve(frames, scale=2.0)
    assert res.image.shape == (256, 256, 3)
    inner = (slice(20, -20), slice(20, -20))
    assert np.allclose(res.image[inner][..., 1], 0.5 * res.image[inner][..., 0], atol=1e-3)


def test_phase_coverage():
    grid = [tf.translation(i / 4, j / 4) for i in range(4) for j in range(4)]
    assert phase_coverage(grid, (64, 64)) == 1.0
    assert phase_coverage([tf.identity()] * 5, (64, 64)) == 1 / 16


# ------------------------------------------------------------------ io / cli
def test_io_and_cli(tmp_path, shift_only):
    paths = []
    for k, f in enumerate(shift_only.frames):
        p = tmp_path / f"frame_{k:02d}.tif"
        write_tiff(p, f)
        paths.append(str(p))
    assert np.allclose(read_image(paths[0]), shift_only.frames[0])
    out = tmp_path / "out.tif"
    rep = tmp_path / "report.json"
    prev = tmp_path / "prev.png"
    assert main(["drizzle", *paths, "-o", str(out), "--report", str(rep),
                 "--preview", str(prev), "--model", "translation"]) == 0
    img = read_image(out)
    assert img.shape == (256, 256)
    d = json.loads(rep.read_text())
    assert d["n_frames"] == len(paths)
    assert prev.exists()


def test_read_png_rgba(tmp_path):
    from PIL import Image
    a = (np.random.default_rng(0).random((20, 30, 4)) * 255).astype(np.uint8)
    Image.fromarray(a, "RGBA").save(tmp_path / "x.png")
    img = read_image(tmp_path / "x.png")
    assert img.shape == (20, 30, 3)
    assert img.dtype == np.float32
