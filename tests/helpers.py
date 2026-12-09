"""Synthetic scenes shared by the tests."""

from __future__ import annotations

import cv2
import numpy as np

from voind.demo import add_noise, make_texture, view

TEXTURE = make_texture(1400, 700, seed=3)
K = np.array([[500.0, 0, 320.0], [0, 500.0, 180.0], [0, 0, 1]])


def textured(x: float = 100.0, y: float = 100.0, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return cv2.cvtColor(add_noise(view(TEXTURE, x, y), rng), cv2.COLOR_GRAY2BGR)


def blank(level: int = 128, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = add_noise(np.full((360, 640), level, np.uint8), rng, sigma=1.0)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def scene_points(n: int = 300, seed: int = 0) -> np.ndarray:
    """Random 3D points 4-12 m in front of the reference camera, filling the view."""
    rng = np.random.default_rng(seed)
    z = rng.uniform(4, 12, n)
    x = rng.uniform(-0.6, 0.6, n) * z
    y = rng.uniform(-0.35, 0.35, n) * z
    return np.stack([x, y, z], axis=1)


def project(pts3d: np.ndarray, r: np.ndarray, t: np.ndarray, k=K, dist=None) -> np.ndarray:
    rvec, _ = cv2.Rodrigues(r)
    img, _ = cv2.projectPoints(pts3d, rvec, t.reshape(3, 1).astype(float), k,
                               np.zeros(5) if dist is None else dist)
    return img.reshape(-1, 2)


def rot(axis, degrees: float) -> np.ndarray:
    axis = np.asarray(axis, float)
    r, _ = cv2.Rodrigues(axis / np.linalg.norm(axis) * np.radians(degrees))
    return r
