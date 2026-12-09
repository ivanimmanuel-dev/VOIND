"""ORB detection and Hamming-distance matching."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .config import TrackerParams


@dataclass
class FeatureSet:
    points: np.ndarray            # (N, 2) float32, processing-pixel coordinates
    descriptors: np.ndarray | None  # (N, 32) uint8, or None when nothing was found

    def __len__(self) -> int:
        return int(self.points.shape[0])

    @classmethod
    def empty(cls) -> "FeatureSet":
        return cls(np.zeros((0, 2), np.float32), None)


@dataclass
class MatchResult:
    ref_idx: np.ndarray   # indices into the reference FeatureSet
    cur_idx: np.ndarray   # indices into the current FeatureSet
    distances: np.ndarray
    n_candidates: int     # current features that found any nearest neighbour
    n_rejected_distance: int = 0
    n_rejected_ratio: int = 0
    n_rejected_duplicate: int = 0

    @property
    def n_filtered(self) -> int:
        return int(self.ref_idx.shape[0])

    @classmethod
    def empty(cls, n_candidates: int = 0) -> "MatchResult":
        z = np.zeros(0, np.int32)
        return cls(z, z.copy(), np.zeros(0, np.float32), n_candidates)


def make_detector(params: TrackerParams) -> cv2.ORB:
    return cv2.ORB_create(
        nfeatures=params.orb_features,
        scaleFactor=params.orb_scale_factor,
        nlevels=params.orb_levels,
        fastThreshold=params.orb_fast_threshold,
    )


def detect(detector: cv2.ORB, gray: np.ndarray | None) -> FeatureSet:
    if gray is None or gray.size == 0 or gray.ndim != 2:
        return FeatureSet.empty()
    keypoints, descriptors = detector.detectAndCompute(gray, None)
    if descriptors is None or not keypoints:
        return FeatureSet.empty()
    points = np.array([kp.pt for kp in keypoints], dtype=np.float32).reshape(-1, 2)
    return FeatureSet(points, descriptors)


_MATCHER = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)


def match_features(
    ref_desc: np.ndarray | None,
    cur_desc: np.ndarray | None,
    ratio: float,
    max_hamming: float,
) -> MatchResult:
    """Match current descriptors against the reference.

    Three filters run in order: an absolute Hamming ceiling, Lowe's ratio test
    against the second-nearest neighbour, and a one-to-one constraint so no
    reference feature is claimed twice (the closest claimant wins).
    """
    if ref_desc is None or cur_desc is None or len(ref_desc) < 2 or len(cur_desc) == 0:
        return MatchResult.empty()

    knn = _MATCHER.knnMatch(cur_desc, ref_desc, k=2)

    n_candidates = 0
    rej_dist = rej_ratio = 0
    best_for_ref: dict[int, tuple[float, int]] = {}
    for pair in knn:
        if not pair:
            continue
        n_candidates += 1
        best = pair[0]
        if best.distance > max_hamming:
            rej_dist += 1
            continue
        if len(pair) < 2 or best.distance >= ratio * pair[1].distance:
            rej_ratio += 1
            continue
        prev = best_for_ref.get(best.trainIdx)
        if prev is None or best.distance < prev[0]:
            best_for_ref[best.trainIdx] = (best.distance, best.queryIdx)

    kept = n_candidates - rej_dist - rej_ratio
    if not best_for_ref:
        result = MatchResult.empty(n_candidates)
        result.n_rejected_distance = rej_dist
        result.n_rejected_ratio = rej_ratio
        return result

    ref_idx = np.fromiter(best_for_ref.keys(), np.int32, len(best_for_ref))
    vals = list(best_for_ref.values())
    cur_idx = np.array([v[1] for v in vals], np.int32)
    dists = np.array([v[0] for v in vals], np.float32)
    return MatchResult(
        ref_idx, cur_idx, dists, n_candidates,
        rej_dist, rej_ratio, kept - len(best_for_ref),
    )
