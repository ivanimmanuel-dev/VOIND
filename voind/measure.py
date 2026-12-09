"""Image measurements recorded alongside tracking results.

These are measurements, not diagnoses. A dark frame with good tracking is fine;
a sharp frame with no texture still fails. They help explain a failure when
read together with the feature and inlier counts.
"""

from __future__ import annotations

import cv2
import numpy as np


def brightness_contrast(gray: np.ndarray) -> tuple[float, float]:
    """Mean and standard deviation of 8-bit grey levels (0-255).

    The mean is overall exposure; the standard deviation is global contrast.
    A covered lens reads dark and flat; a blank wall reads mid-grey and flat.
    """
    mean, std = cv2.meanStdDev(gray)
    return float(mean[0, 0]), float(std[0, 0])


def sharpness(gray: np.ndarray) -> float:
    """Variance of the 3x3 Laplacian.

    High values mean strong fine detail. Motion blur and defocus lower it, but so
    does a featureless scene, and the value depends on resolution and content.
    Compare it within a session rather than against a universal cut-off.
    """
    return float(cv2.Laplacian(gray, cv2.CV_64F, ksize=3).var())


def median_displacement(ref_pts: np.ndarray, cur_pts: np.ndarray) -> float | None:
    if ref_pts.shape[0] == 0:
        return None
    return float(np.median(np.linalg.norm(cur_pts - ref_pts, axis=1)))
