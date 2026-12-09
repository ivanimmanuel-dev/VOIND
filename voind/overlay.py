"""Overlay drawing shared by live view and replay."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

# BGR. Match colours stay clear of the green/amber/red used for tracking state.
ACCEPTED = (255, 210, 100)   # #64d2ff cyan
REJECTED = (242, 90, 191)    # #bf5af2 purple
FEATURE = (147, 142, 142)    # #8e8e93 grey


@dataclass
class OverlayFlags:
    enabled: bool = True
    features: bool = True
    accepted: bool = True
    rejected: bool = True


def _ipt(p) -> tuple[int, int]:
    return int(round(float(p[0]))), int(round(float(p[1])))


def draw(image: np.ndarray, flags: OverlayFlags, features: np.ndarray, ref_pts: np.ndarray,
         cur_pts: np.ndarray, inliers: np.ndarray) -> np.ndarray:
    """Return a copy of ``image`` with features and correspondences drawn.

    Each correspondence is a short line from where the point was in the
    reference frame to where it is now, ending in a dot.
    """
    if not flags.enabled:
        return image
    out = image.copy() if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if flags.features:
        for p in features:
            cv2.circle(out, _ipt(p), 1, FEATURE, -1, cv2.LINE_AA)
    n = min(len(ref_pts), len(cur_pts), len(inliers))
    for i in range(n):
        accepted = bool(inliers[i])
        if (accepted and not flags.accepted) or (not accepted and not flags.rejected):
            continue
        colour = ACCEPTED if accepted else REJECTED
        a, b = _ipt(ref_pts[i]), _ipt(cur_pts[i])
        cv2.line(out, a, b, colour, 1, cv2.LINE_AA)
        cv2.circle(out, b, 2, colour, -1, cv2.LINE_AA)
    return out
