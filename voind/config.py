"""Tuning parameters.

Every threshold the tracker uses lives here, so a session can store exactly the
settings it ran with. The defaults are engineering starting points chosen for a
640-pixel-wide processing frame at roughly 30 fps. They are sensible, not
sacred: frame-count thresholds scale with frame rate, and pixel thresholds scale
with processing resolution.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class TrackerParams:
    # --- ORB detection -----------------------------------------------------
    orb_features: int = 1000
    """Maximum keypoints ORB keeps per frame."""
    orb_scale_factor: float = 1.2
    orb_levels: int = 8
    orb_fast_threshold: int = 20
    """FAST corner threshold. Lower finds more corners in low-contrast scenes."""

    # --- Matching ------------------------------------------------------------
    ratio_test: float = 0.8
    """Lowe ratio: best Hamming distance must be below this fraction of the
    second best, otherwise the match is ambiguous and dropped."""
    max_hamming: int = 64
    """Absolute ceiling on descriptor distance (out of 256 bits)."""

    # --- Geometric consistency -----------------------------------------------
    geometry_model: str = "fundamental"
    """'fundamental' (epipolar constraint, any rigid static scene) or
    'homography' (plane or pure rotation)."""
    fundamental_threshold_px: float = 1.5
    """Max point-to-epipolar-line distance for a RANSAC inlier."""
    homography_threshold_px: float = 3.0
    """Max reprojection error for a RANSAC inlier under a homography."""
    ransac_confidence: float = 0.999
    ransac_max_iters: int = 2000

    # --- Per-frame quality ----------------------------------------------------
    min_reference_features: int = 60
    """A frame needs at least this many keypoints to become a reference."""
    good_min_inliers: int = 40
    good_min_inlier_ratio: float = 0.5
    weak_min_inliers: int = 15
    weak_min_inlier_ratio: float = 0.25

    # --- State hysteresis (consecutive frames) --------------------------------
    degrade_after: int = 3
    """Non-good frames in a row before TRACKING becomes DEGRADED."""
    restore_after: int = 5
    """Good frames in a row before DEGRADED returns to TRACKING."""
    lost_after: int = 10
    """Failed frames in a row before tracking is declared LOST."""
    confirm_after: int = 5
    """Good frames in a row before a fresh reference is trusted (TRACKING)."""
    acquire_fail_limit: int = 3
    """Failed frames in a row that abandon a fresh, unconfirmed reference."""

    # --- Motion evidence ------------------------------------------------------
    static_displacement_px: float = 0.5
    """Median inlier displacement below this means no measurable image motion."""

    # --- Calibrated motion (only used with a calibration file) ---------------
    min_pose_inliers: int = 30
    min_parallax_px: float = 1.0
    """Rotation-compensated median flow needed before translation direction is
    considered observable."""
    min_cheirality_fraction: float = 0.6
    """Share of essential-matrix inliers that must triangulate in front of both
    views for a pose to be accepted."""

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "TrackerParams":
        known = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**known)


@dataclass
class ProcessingSettings:
    max_width: int = 640
    """Frames wider than this are downscaled (aspect ratio preserved) before any
    processing. Narrower frames are left as they are."""
    realtime_files: bool = True
    """Pace video files at their source frame rate instead of as fast as possible."""
    store_overlay_points: bool = True
    """Record keypoints and correspondences so replay can redraw the original overlays."""
    tracker: TrackerParams = field(default_factory=TrackerParams)

    def to_dict(self) -> dict:
        return asdict(self)
