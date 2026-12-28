"""2D affine and projective transforms between image pixel grids.

Convention used throughout the package
--------------------------------------
* Pixel coordinates are 0-based and sit at pixel centres: pixel ``[row, col]``
  covers ``x in [col - 0.5, col + 0.5)``, ``y in [row - 0.5, row + 0.5)``.
* Points are ``(x, y)`` = ``(col, row)``.
* A transform is a 3x3 homogeneous matrix ``M`` that maps a point in a
  *frame's* pixel grid to the *reference* pixel grid::

      [x_ref, y_ref, 1]^T ~ M @ [x_frame, y_frame, 1]^T

  The bottom row is ``[0, 0, 1]`` for an affine transform. A projective
  transform (homography, for camera tilt) has a non-zero ``M[2, :2]``, and
  points are divided by the third coordinate.
"""
from __future__ import annotations

import numpy as np


def identity() -> np.ndarray:
    return np.eye(3)


def translation(dx: float, dy: float) -> np.ndarray:
    m = np.eye(3)
    m[0, 2], m[1, 2] = dx, dy
    return m


def similarity(dx: float = 0.0, dy: float = 0.0, angle_deg: float = 0.0,
               scale: float = 1.0, center: tuple[float, float] = (0.0, 0.0)
               ) -> np.ndarray:
    """Rotation by ``angle_deg`` and isotropic ``scale`` about ``center``
    (x, y), followed by a shift of (dx, dy)."""
    a = np.deg2rad(angle_deg)
    c, s = scale * np.cos(a), scale * np.sin(a)
    r = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    cx, cy = center
    return translation(dx + cx, dy + cy) @ r @ translation(-cx, -cy)


def from_params(p: np.ndarray) -> np.ndarray:
    """Affine matrix from 6 parameters ``[a, b, tx, c, d, ty]`` where
    ``x' = (1 + a) x + b y + tx`` and ``y' = c x + (1 + d) y + ty``."""
    a, b, tx, c, d, ty = p
    return np.array([[1 + a, b, tx], [c, 1 + d, ty], [0.0, 0.0, 1.0]])


def to_params(m: np.ndarray) -> np.ndarray:
    return np.array([m[0, 0] - 1, m[0, 1], m[0, 2],
                     m[1, 0], m[1, 1] - 1, m[1, 2]])


def is_affine(m: np.ndarray) -> bool:
    return bool(m[2, 0] == 0 and m[2, 1] == 0 and m[2, 2] == 1)


def apply(m: np.ndarray, x: np.ndarray, y: np.ndarray
          ) -> tuple[np.ndarray, np.ndarray]:
    """Map arrays of points (x, y) through ``m`` (affine or projective)."""
    xo = m[0, 0] * x + m[0, 1] * y + m[0, 2]
    yo = m[1, 0] * x + m[1, 1] * y + m[1, 2]
    if is_affine(m):
        return xo, yo
    w = m[2, 0] * x + m[2, 1] * y + m[2, 2]
    return xo / w, yo / w


def homography_from_tilt(tx: float, ty: float, shape: tuple[int, int]
                         ) -> np.ndarray:
    """A pure perspective change, as from tilting the camera, that leaves the
    image centre fixed. ``tx`` and ``ty`` are the perspective coefficients
    times the half-width and half-height: with ``tx = 0.01`` the local scale
    is about 1.5% larger at the right edge than at the centre, and about 1.5%
    smaller at the left edge."""
    cy, cx = (shape[0] - 1) / 2, (shape[1] - 1) / 2
    hx, hy = max(cx, 1.0), max(cy, 1.0)
    p = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-tx / hx, -ty / hy, 1.0]])
    return translation(cx, cy) @ p @ translation(-cx, -cy)


def jacobian(m: np.ndarray, x: float = 0.0, y: float = 0.0) -> np.ndarray:
    """2x2 Jacobian of the map at point (x, y). Constant for an affine map."""
    if is_affine(m):
        return m[:2, :2].copy()
    w = m[2, 0] * x + m[2, 1] * y + m[2, 2]
    xo, yo = apply(m, np.array(x, float), np.array(y, float))
    return np.array([[m[0, 0] - xo * m[2, 0], m[0, 1] - xo * m[2, 1]],
                     [m[1, 0] - yo * m[2, 0], m[1, 1] - yo * m[2, 1]]]) / w


def perspective_strength(m: np.ndarray, shape: tuple[int, int]) -> float:
    """How much the map's local scale varies across a frame of ``shape``:
    the largest fractional difference from the centre's scale at the four
    corners. 0 for an affine map."""
    if is_affine(m):
        return 0.0
    cy, cx = (shape[0] - 1) / 2, (shape[1] - 1) / 2
    s0 = linear_scale(m, (cx, cy))
    corners = [(0, 0), (shape[1] - 1, 0), (0, shape[0] - 1),
               (shape[1] - 1, shape[0] - 1)]
    return float(max(abs(linear_scale(m, c) / s0 - 1) for c in corners))


def pixel_grid(shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """(x, y) coordinate arrays of the pixel centres of an image."""
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]].astype(float)
    return xx, yy


def upsample_matrix(scale: float) -> np.ndarray:
    """Map reference pixel coordinates to an output grid whose pixels are
    ``1/scale`` the size, keeping pixel *edges* aligned (reference pixel 0
    spans output pixels 0..scale-1)."""
    return np.array([[scale, 0.0, 0.5 * (scale - 1)],
                     [0.0, scale, 0.5 * (scale - 1)],
                     [0.0, 0.0, 1.0]])


def linear_scale(m: np.ndarray, at: tuple[float, float] = (0.0, 0.0)) -> float:
    """Mean linear scale factor of a transform (sqrt of |det| of its 2x2
    Jacobian), at point ``at`` = (x, y) for a projective map."""
    return float(np.sqrt(abs(np.linalg.det(jacobian(m, *at)))))


def rotation_deg(m: np.ndarray, at: tuple[float, float] = (0.0, 0.0)) -> float:
    """Rotation angle of a transform, at point ``at`` for a projective map."""
    j = jacobian(m, *at)
    return float(np.rad2deg(np.arctan2(j[1, 0] - j[0, 1], j[0, 0] + j[1, 1])))
