"""Per-frame tracking pipeline.

The tracker owns a *reference frame* and compares every new frame against it:

    detect ORB -> match against reference -> geometric check -> grade -> state

After a good or weak frame the reference advances to that frame, so matching is
effectively frame to frame. After a failed frame the reference is held, which
lets a single blurred frame pass without breaking the chain: the next frame is
verified directly against the last trustworthy one.

When tracking is declared LOST the reference is discarded. The next frame with
enough texture becomes a fresh reference and opens a new *segment*. Segments
never share a reference, so nothing is carried across a gap.

This module has no threads, windows or cameras, so it runs the same way in the
app, in the command-line tool and in tests.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from .calibration import Calibration
from .config import TrackerParams
from .features import FeatureSet, detect, make_detector, match_features
from .geometry import check_consistency
from .measure import brightness_contrast, median_displacement, sharpness
from .motion import MotionEstimate, estimate_motion
from .state import Quality, State, StateMachine

_EMPTY_PTS = np.zeros((0, 2), np.float32)


@dataclass
class Event:
    kind: str                  # tracking_lost | recovered | state_change | reference_set | reference_reset
    segment_id: int | None
    from_state: str | None = None
    to_state: str | None = None
    detail: dict = field(default_factory=dict)


@dataclass
class FrameResult:
    index: int                       # processing index within this stream
    t_capture: float                 # monotonic clock, seconds
    width: int
    height: int
    valid: bool
    state: str
    quality: str
    segment_id: int | None
    ref_index: int | None            # processing index of the reference this frame was compared to
    n_features: int
    n_candidates: int | None = None
    n_filtered: int | None = None
    n_inliers: int | None = None
    inlier_ratio: float | None = None
    median_disp_px: float | None = None
    geom_model: str = "none"
    geom_ok: bool | None = None
    geom_reason: str = ""
    brightness: float | None = None
    contrast: float | None = None
    sharpness: float | None = None
    motion_evidence: str = "unavailable"   # measurable | insufficient | unavailable
    pose_model: str = "none"
    rotation_deg: float | None = None
    translation_dir: tuple[float, float, float] | None = None
    parallax_px: float | None = None
    pose_note: str = ""
    proc_ms: float = 0.0
    proc_fps: float | None = None
    source_frame_index: int | None = None
    source_pos_ms: float | None = None
    features: np.ndarray = field(default_factory=lambda: _EMPTY_PTS)
    ref_pts: np.ndarray = field(default_factory=lambda: _EMPTY_PTS)
    cur_pts: np.ndarray = field(default_factory=lambda: _EMPTY_PTS)
    inlier_mask: np.ndarray = field(default_factory=lambda: np.zeros(0, bool))
    events: list[Event] = field(default_factory=list)

    @property
    def ref_gap(self) -> int | None:
        return None if self.ref_index is None else self.index - self.ref_index


def to_gray(frame: np.ndarray | None) -> np.ndarray | None:
    if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
        return None
    if frame.dtype != np.uint8:
        return None
    if frame.ndim == 2:
        return frame
    if frame.ndim == 3 and frame.shape[2] == 3:
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if frame.ndim == 3 and frame.shape[2] == 4:
        return cv2.cvtColor(frame, cv2.COLOR_BGRA2GRAY)
    return None


class Tracker:
    def __init__(self, params: TrackerParams | None = None, calibration: Calibration | None = None):
        self.p = params or TrackerParams()
        self.calibration = calibration  # must already be scaled to the processing resolution
        self.detector = make_detector(self.p)
        self.sm = StateMachine(self.p)
        self._ref: tuple[FeatureSet, int] | None = None
        self._segment: int | None = None
        self._segments_opened = 0
        self._index = 0
        self._reset_requested = False

    @property
    def state(self) -> State:
        return self.sm.state

    @property
    def segment_id(self) -> int | None:
        return self._segment

    def request_reset(self) -> None:
        """Discard the reference on the next frame and start from scratch."""
        self._reset_requested = True

    # ------------------------------------------------------------------
    def _grade(self, n_inliers: int, ratio: float | None) -> Quality:
        p = self.p
        if ratio is None:
            return Quality.FAIL
        if n_inliers >= p.good_min_inliers and ratio >= p.good_min_inlier_ratio:
            return Quality.GOOD
        if n_inliers >= p.weak_min_inliers and ratio >= p.weak_min_inlier_ratio:
            return Quality.WEAK
        return Quality.FAIL

    def _drop_reference(self, reason: str, events: list[Event]) -> None:
        events.append(Event("reference_reset", self._segment, detail={"reason": reason}))
        self._ref = None
        self._segment = None

    def process(
        self,
        frame: np.ndarray | None,
        t_capture: float | None = None,
        source_frame_index: int | None = None,
        source_pos_ms: float | None = None,
    ) -> FrameResult:
        t0 = time.perf_counter()
        p = self.p
        idx = self._index
        self._index += 1
        events: list[Event] = []

        if self._reset_requested:
            self._reset_requested = False
            if self._ref is not None:
                self._drop_reference("manual", events)
            if self.sm.state is not State.INITIALIZING:
                events.append(Event("state_change", None, self.sm.state.value,
                                    State.INITIALIZING.value, {"reason": "manual_reset"}))
            self.sm.reset()

        gray = to_gray(frame)
        h, w = (gray.shape if gray is not None else (0, 0))
        res = FrameResult(
            index=idx,
            t_capture=time.monotonic() if t_capture is None else t_capture,
            width=w, height=h, valid=gray is not None,
            state=self.sm.state.value, quality=Quality.NO_REFERENCE.value,
            segment_id=self._segment, ref_index=None, n_features=0,
            geom_model=p.geometry_model,
            source_frame_index=source_frame_index, source_pos_ms=source_pos_ms,
        )

        feats = FeatureSet.empty()
        if gray is not None:
            feats = detect(self.detector, gray)
            res.brightness, res.contrast = brightness_contrast(gray)
            res.sharpness = sharpness(gray)
        res.n_features = len(feats)
        res.features = feats.points

        if self._ref is None:
            if self.sm.wants_reference and len(feats) >= p.min_reference_features:
                reason = ("recovery" if self.sm.state is State.LOST
                          else "initial" if self._segments_opened == 0 else "restart")
                self._segments_opened += 1
                self._segment = self._segments_opened
                self._ref = (feats, idx)
                quality = Quality.NEW_REFERENCE
                events.append(Event("reference_set", self._segment,
                                    detail={"reason": reason, "features": len(feats)}))
            else:
                quality = Quality.NO_REFERENCE
        else:
            ref_feats, ref_idx = self._ref
            res.ref_index = ref_idx
            m = match_features(ref_feats.descriptors, feats.descriptors, p.ratio_test, p.max_hamming)
            res.n_candidates, res.n_filtered = m.n_candidates, m.n_filtered
            ref_pts = ref_feats.points[m.ref_idx]
            cur_pts = feats.points[m.cur_idx]
            res.ref_pts, res.cur_pts = ref_pts, cur_pts

            threshold = (p.fundamental_threshold_px if p.geometry_model == "fundamental"
                         else p.homography_threshold_px)
            g = check_consistency(ref_pts, cur_pts, p.geometry_model, threshold,
                                  p.ransac_confidence, p.ransac_max_iters)
            res.geom_ok, res.geom_reason = g.ok, g.reason
            res.inlier_mask = g.inlier_mask if g.ok else np.zeros(m.n_filtered, bool)
            res.n_inliers = g.n_inliers if g.ok else 0
            res.inlier_ratio = (res.n_inliers / m.n_filtered) if (g.ok and m.n_filtered) else None
            quality = self._grade(res.n_inliers, res.inlier_ratio)

            if quality in (Quality.GOOD, Quality.WEAK):
                in_ref, in_cur = ref_pts[res.inlier_mask], cur_pts[res.inlier_mask]
                res.median_disp_px = median_displacement(in_ref, in_cur)
                moving = res.median_disp_px is not None and res.median_disp_px >= p.static_displacement_px
                res.motion_evidence = "measurable" if moving else "insufficient"
                if self.calibration is not None:
                    if moving:
                        self._apply_motion(res, estimate_motion(in_ref, in_cur, self.calibration, p))
                    else:
                        res.pose_note = "no measurable image motion"
                self._ref = (feats, idx)

        res.quality = quality.value
        step = self.sm.update(quality)
        if step.changed:
            kind = ("tracking_lost" if step.state is State.LOST
                    else "recovered" if step.reason == "recovered" else "state_change")
            events.append(Event(kind, self._segment, step.previous.value, step.state.value, {
                "reason": step.reason,
                "features": res.n_features, "filtered": res.n_filtered,
                "inliers": res.n_inliers, "inlier_ratio": res.inlier_ratio,
                "brightness": res.brightness, "contrast": res.contrast,
                "sharpness": res.sharpness,
            }))
        if step.drop_reference:
            self._drop_reference(step.reason, events)

        res.state = self.sm.state.value
        res.segment_id = self._segment
        if self.sm.state is State.LOST:
            # Nothing measured against a discarded reference is presented as current.
            res.median_disp_px = None
            res.motion_evidence = "unavailable"
            self._apply_motion(res, MotionEstimate("none"))
        res.events = events
        res.proc_ms = (time.perf_counter() - t0) * 1000.0
        return res

    @staticmethod
    def _apply_motion(res: FrameResult, est: MotionEstimate) -> None:
        res.pose_model = est.model
        res.rotation_deg = est.rotation_deg
        res.translation_dir = (None if est.translation_dir is None
                               else tuple(float(x) for x in est.translation_dir))
        res.parallax_px = est.parallax_px
        res.pose_note = est.note
