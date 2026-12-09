"""Geometric consistency check for matched points.

Descriptor matching only says two patches look alike. The geometric check asks
a stronger question: can a single camera-motion model explain these
correspondences together? RANSAC fits the model to random minimal subsets and
keeps the one most correspondences agree with. Points that disagree are the
rejected matches drawn in the overlay.

Two models are available:

* ``fundamental`` (default) — the epipolar constraint for a rigid, static scene
  seen by a moving camera. It does not assume a planar scene, so genuine
  parallax is not mistaken for failure. It is a point-to-line test: a wrong
  match that happens to slide along its epipolar line still passes. When the
  camera is still or only rotates, the matrix itself is not unique, but the
  inlier test remains a useful consistency check.
* ``homography`` — a point-to-point mapping that is exact only for a planar
  scene or a purely rotating camera. Stricter against outliers, but near objects
  under camera translation are rejected even when they were matched correctly.

Neither model is a 3D motion estimate. They tell you whether the matches are
mutually consistent, not where the camera went.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

MIN_POINTS = {"fundamental": 8, "homography": 4}


@dataclass
class GeometryResult:
    model: str
    ok: bool
    inlier_mask: np.ndarray  # bool, one entry per correspondence
    reason: str = ""
    matrix: np.ndarray | None = None

    @property
    def n_inliers(self) -> int:
        return int(self.inlier_mask.sum())


def check_consistency(
    ref_pts: np.ndarray,
    cur_pts: np.ndarray,
    model: str,
    threshold_px: float,
    confidence: float = 0.999,
    max_iters: int = 2000,
) -> GeometryResult:
    if model not in MIN_POINTS:
        raise ValueError(f"unknown geometry model: {model!r}")
    n = int(ref_pts.shape[0])
    no_inliers = np.zeros(n, bool)
    if n < MIN_POINTS[model]:
        return GeometryResult(model, False, no_inliers, "too few correspondences")

    ref = np.ascontiguousarray(ref_pts, np.float32).reshape(-1, 1, 2)
    cur = np.ascontiguousarray(cur_pts, np.float32).reshape(-1, 1, 2)
    try:
        if model == "fundamental":
            matrix, mask = cv2.findFundamentalMat(
                ref, cur, cv2.FM_RANSAC, threshold_px, confidence, max_iters
            )
        else:
            matrix, mask = cv2.findHomography(
                ref, cur, cv2.RANSAC, threshold_px,
                maxIters=max_iters, confidence=confidence,
            )
    except cv2.error:
        return GeometryResult(model, False, no_inliers, "estimation error")

    if matrix is None or mask is None or matrix.shape[0] != 3:
        return GeometryResult(model, False, no_inliers, "no model found")
    inliers = mask.ravel().astype(bool)
    if inliers.sum() < MIN_POINTS[model]:
        return GeometryResult(model, False, inliers, "too few inliers", matrix)
    return GeometryResult(model, True, inliers, "", matrix)
