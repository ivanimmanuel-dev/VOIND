"""Calibrated relative camera motion between the reference and current frame.

Runs only when a calibration is loaded, and reports two things: a rotation
angle and, when the geometry supports it, a translation *direction*.
The essential matrix fixes translation only up to scale, so there is no
distance here, and per-frame directions are never summed into a path.

The procedure:

1. Undistort both point sets into normalised camera coordinates.
2. Fit the best pure rotation to the bearing vectors (Kabsch / SVD). The
   rotation-compensated residual, in pixels, is the *parallax*.
3. Low parallax means the views differ by rotation alone, or the scene is too
   far away to tell. Translation is then unobservable, so only the rotation is
   reported (``rotation-only``).
4. Otherwise fit an essential matrix with RANSAC and decompose it with
   ``recoverPose``. The pose is accepted only if enough inliers triangulate in
   front of both cameras (``essential``).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .calibration import Calibration
from .config import TrackerParams


@dataclass
class MotionEstimate:
    model: str                       # 'none' | 'rotation-only' | 'essential'
    rotation_deg: float | None = None
    translation_dir: np.ndarray | None = None  # unit vector, reference-camera frame (x right, y down, z forward)
    parallax_px: float | None = None
    n_inliers: int = 0
    note: str = ""


def _bearings(normalised: np.ndarray) -> np.ndarray:
    b = np.hstack([normalised, np.ones((normalised.shape[0], 1))])
    return b / np.linalg.norm(b, axis=1, keepdims=True)


def best_rotation(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Rotation R minimising sum |dst_i - R src_i|^2 for unit vectors."""
    u, _, vt = np.linalg.svd(src.T @ dst)
    d = np.sign(np.linalg.det(vt.T @ u.T)) or 1.0
    return vt.T @ np.diag([1.0, 1.0, d]) @ u.T


def rotation_angle_deg(r: np.ndarray) -> float:
    rvec, _ = cv2.Rodrigues(r)
    return float(np.degrees(np.linalg.norm(rvec)))


def estimate_motion(
    ref_pts: np.ndarray, cur_pts: np.ndarray, calib: Calibration, params: TrackerParams
) -> MotionEstimate:
    n = int(ref_pts.shape[0])
    if n < params.min_pose_inliers:
        return MotionEstimate("none", n_inliers=n, note="too few verified matches for pose")

    k, dist, f = calib.camera_matrix, calib.dist_coeffs, calib.focal_px
    nr = cv2.undistortPoints(ref_pts.reshape(-1, 1, 2).astype(np.float64), k, dist).reshape(-1, 2)
    nc = cv2.undistortPoints(cur_pts.reshape(-1, 1, 2).astype(np.float64), k, dist).reshape(-1, 2)

    r_rot = best_rotation(_bearings(nr), _bearings(nc))
    pred = (r_rot @ np.hstack([nr, np.ones((n, 1))]).T).T
    pred = pred[:, :2] / pred[:, 2:3]
    parallax = float(np.median(np.linalg.norm(nc - pred, axis=1)) * f)

    if parallax < params.min_parallax_px:
        return MotionEstimate(
            "rotation-only", rotation_angle_deg(r_rot), None, parallax, n,
            "translation unobservable: insufficient parallax",
        )

    eye = np.eye(3)
    try:
        e, mask = cv2.findEssentialMat(
            nr, nc, cameraMatrix=eye, method=cv2.RANSAC, prob=0.999,
            threshold=params.fundamental_threshold_px / f,
        )
    except cv2.error:
        return MotionEstimate("none", parallax_px=parallax, note="essential matrix estimation failed")
    if e is None or mask is None or e.shape[0] < 3:
        return MotionEstimate("none", parallax_px=parallax, note="no essential matrix found")
    e = e[:3]
    n_e = int(mask.sum())
    if n_e < params.min_pose_inliers:
        return MotionEstimate("none", parallax_px=parallax, n_inliers=n_e,
                              note="essential matrix poorly supported")

    n_front, r, t, _ = cv2.recoverPose(e, nr, nc, cameraMatrix=eye, mask=mask.copy())
    if n_front < params.min_cheirality_fraction * n_e:
        return MotionEstimate("none", parallax_px=parallax, n_inliers=int(n_front),
                              note="pose rejected: points do not triangulate in front of both views")

    # recoverPose maps reference-camera points into the current camera:
    # X_cur = R X_ref + t. The current camera centre, seen from the reference
    # camera, is -R^T t: that is the direction the camera moved.
    direction = (-r.T @ t).ravel()
    norm = np.linalg.norm(direction)
    if not np.isfinite(norm) or norm < 1e-9:
        return MotionEstimate("none", parallax_px=parallax, note="degenerate translation")
    return MotionEstimate(
        "essential", rotation_angle_deg(r), direction / norm, parallax, int(n_front),
        "direction only; magnitude unknown",
    )


def describe_direction(v: np.ndarray | None) -> str:
    """Plain-language label for the dominant axis of a unit direction."""
    if v is None:
        return "unavailable"
    names = (("right", "left"), ("down", "up"), ("forward", "backward"))
    axis = int(np.argmax(np.abs(v)))
    label = names[axis][0 if v[axis] >= 0 else 1]
    return f"mostly {label}" if abs(v[axis]) >= 0.7 else f"mixed, leaning {label}"
