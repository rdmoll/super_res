"""2D affine transforms between image pixel grids.

Convention used throughout the package
--------------------------------------
* Pixel coordinates are 0-based and sit at pixel centres: pixel ``[row, col]``
  covers ``x in [col - 0.5, col + 0.5)``, ``y in [row - 0.5, row + 0.5)``.
* Points are ``(x, y)`` = ``(col, row)``.
* A transform is a 3x3 homogeneous matrix ``M`` that maps a point in a
  *frame's* pixel grid to the *reference* pixel grid::

      [x_ref, y_ref, 1]^T = M @ [x_frame, y_frame, 1]^T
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


def apply(m: np.ndarray, x: np.ndarray, y: np.ndarray
          ) -> tuple[np.ndarray, np.ndarray]:
    """Map arrays of points (x, y) through ``m``."""
    xo = m[0, 0] * x + m[0, 1] * y + m[0, 2]
    yo = m[1, 0] * x + m[1, 1] * y + m[1, 2]
    return xo, yo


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


def linear_scale(m: np.ndarray) -> float:
    """Mean linear scale factor of a transform (sqrt of |det| of its 2x2)."""
    return float(np.sqrt(abs(np.linalg.det(m[:2, :2]))))


def rotation_deg(m: np.ndarray) -> float:
    return float(np.rad2deg(np.arctan2(m[1, 0] - m[0, 1], m[0, 0] + m[1, 1])))
