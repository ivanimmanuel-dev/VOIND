"""Planar surface tracking: find a selected flat surface in every frame.

The user marks four corners of a flat, detailed surface on one frame. That
frame becomes the **reference**, and every later frame is matched against it
directly, so the estimate cannot drift away from the surface that was chosen.

Per frame:

1. ORB features are detected near where the surface was last seen (or across
   the whole frame while searching for it).
2. Each reference feature is matched to a current feature with a ratio test,
   and while tracking only candidates near the predicted position are allowed.
3. A homography from reference to current frame is fitted with robust
   outlier rejection, then refined on its inliers.
4. The result has to earn its place: enough inliers, spread across the
   surface rather than clumped in one corner, a projected outline that is
   finite, convex, the right way round, a plausible size and mostly in view,
   and no implausible jump from the previous frame.

If a frame fails, the last inliers are followed with optical flow for a short
grace period so a blurred frame or two does not drop the surface. Past that,
the surface is **lost**: the overlay fades out and the full frame is searched.
It comes back only after several consecutive frames agree on one unambiguous
placement.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

# --- states shown to the user ---------------------------------------------------
NO_SURFACE = "NO_SURFACE"
LOCKING = "LOCKING"
TRACKING = "TRACKING"
LOST = "LOST"
REACQUIRING = "REACQUIRING"

STATE_LABEL = {NO_SURFACE: "Select a surface", LOCKING: "Locking on", TRACKING: "Tracking",
               LOST: "Surface lost", REACQUIRING: "Reacquiring"}


@dataclass
class SurfaceParams:
    """Thresholds, in pixels of a 640-pixel-wide processing frame unless noted."""

    ref_features: int = 1000       # ORB budget inside the selected surface
    frame_features: int = 1800     # ORB budget per frame
    min_ref_features: int = 60     # fewer means the surface lacks detail
    min_ref_cells: int = 7         # of 16 surface cells that must hold reference features
    ratio: float = 0.82            # ratio test while tracking (spatially guided)
    search_ratio: float = 0.75     # stricter ratio test while searching the whole frame
    max_hamming: int = 64
    guide_radius: float = 0.09     # search radius around the predicted position, × frame diagonal
    ransac_px: float = 4.0
    min_inliers: int = 18
    min_inlier_ratio: float = 0.30
    min_cells: int = 4             # of 16 surface cells holding inliers
    min_hull: float = 0.10         # inliers must span this fraction of the visible surface
    search_min_inliers: int = 28
    search_min_cells: int = 6
    confirm_frames: int = 4        # consecutive agreeing detections before reacquiring
    lock_frames: int = 2           # same, right after a surface is selected
    agree_tol: float = 0.12        # max corner movement between agreeing detections, × outline diagonal
    grace_frames: int = 5          # failed frames bridged by optical flow before the surface counts as lost
    flow_min_points: int = 14
    max_jump: float = 0.45         # max corner movement per frame while tracking, × outline diagonal
    max_scale_step: float = 1.6
    min_angle: float = 12.0        # degrees, interior angles of the projected outline
    min_side: float = 8.0
    scale_range: float = 40.0      # outline area may grow or shrink by this factor at most
    min_visible: float = 0.15      # fraction of the outline that must lie in the frame
    smooth_static: float = 0.55    # corner blend weight when nearly still (1 = no smoothing)
    smooth_px: float = 3.0         # corner motion (px/frame) at which smoothing switches off
    ambiguity: float = 0.5         # a second placement with this share of the inliers makes a search ambiguous

    def scaled(self, width: int) -> "SurfaceParams":
        """Pixel thresholds for a processing frame of a different width."""
        k = width / 640.0
        p = SurfaceParams(**self.__dict__)
        p.ransac_px = self.ransac_px * max(k, 0.5)
        p.min_side = self.min_side * k
        p.smooth_px = self.smooth_px * k
        return p


# --- corner selection --------------------------------------------------------------

@dataclass
class CornerCheck:
    ok: bool
    reason: str = ""
    quad: np.ndarray | None = None   # 4×2 float32, clockwise from top-left


def signed_area(quad: np.ndarray) -> float:
    x, y = quad[:, 0], quad[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def order_corners(points) -> np.ndarray | None:
    """Four points as a convex outline, clockwise on screen from the top-left corner.

    Any click order works as long as the four points form a convex shape; the
    order is recovered from the convex hull. Returns None when one point lies
    inside the triangle of the other three.
    """
    pts = np.asarray(points, np.float32).reshape(-1, 2)
    if len(pts) != 4 or not np.all(np.isfinite(pts)):
        return None
    hull = cv2.convexHull(pts, clockwise=False, returnPoints=False)
    if hull is None or len(hull) != 4:
        return None
    quad = pts[hull.ravel()]
    if signed_area(quad) < 0:          # y points down, so positive area is clockwise on screen
        quad = quad[::-1]
    start = int(np.argmin(quad[:, 0] + quad[:, 1]))
    return np.roll(quad, -start, axis=0).astype(np.float32)


def interior_angles(quad: np.ndarray) -> np.ndarray:
    out = []
    for i in range(4):
        a, b, c = quad[i - 1], quad[i], quad[(i + 1) % 4]
        u, v = a - b, c - b
        cosang = np.dot(u, v) / max(np.linalg.norm(u) * np.linalg.norm(v), 1e-9)
        out.append(math.degrees(math.acos(float(np.clip(cosang, -1, 1)))))
    return np.array(out)


def check_corners(points, image_size: tuple[int, int], min_area_frac: float = 0.004,
                  min_side: float = 12.0, min_angle: float = 15.0) -> CornerCheck:
    """Validate a user's four clicks, in processing-image coordinates."""
    pts = np.asarray(points, np.float32).reshape(-1, 2)
    if len(pts) != 4:
        return CornerCheck(False, f"{len(pts)} of 4 corners placed")
    if not np.all(np.isfinite(pts)):
        return CornerCheck(False, "a corner has no valid position")
    w, h = image_size
    if np.any(pts[:, 0] < 0) or np.any(pts[:, 1] < 0) or np.any(pts[:, 0] > w - 1) or np.any(pts[:, 1] > h - 1):
        return CornerCheck(False, "every corner must be inside the picture")
    quad = order_corners(pts)
    if quad is None:
        return CornerCheck(False, "the corners must form a four-sided outline; one sits inside the others")
    sides = np.linalg.norm(quad - np.roll(quad, -1, axis=0), axis=1)
    if sides.min() < min_side:
        return CornerCheck(False, "two corners are almost on top of each other")
    area = abs(signed_area(quad))
    if area < min_area_frac * w * h:
        return CornerCheck(False, "the outline is too small to track; pick a larger area")
    if area < 0.03 * sides.max() ** 2:
        return CornerCheck(False, "the outline is too thin to track; place the corners on the surface's real corners")
    if interior_angles(quad).min() < min_angle:
        return CornerCheck(False, "one corner is too pointed; place the corners on the surface's real corners")
    return CornerCheck(True, "", quad)


class CornerSelection:
    """Clicks, undo and dragging for picking four corners. Coordinates are image pixels."""

    def __init__(self):
        self.points: list[tuple[float, float]] = []

    def add(self, x: float, y: float) -> bool:
        if len(self.points) >= 4:
            return False
        self.points.append((float(x), float(y)))
        return True

    def undo(self) -> None:
        if self.points:
            self.points.pop()

    def clear(self) -> None:
        self.points.clear()

    def handle_at(self, x: float, y: float, radius: float) -> int | None:
        best, best_d = None, radius
        for i, (px, py) in enumerate(self.points):
            d = math.hypot(px - x, py - y)
            if d <= best_d:
                best, best_d = i, d
        return best

    def move(self, i: int, x: float, y: float) -> None:
        self.points[i] = (float(x), float(y))

    @property
    def complete(self) -> bool:
        return len(self.points) == 4


# --- display mapping -----------------------------------------------------------------

def fit_rect(image_size: tuple[int, int], view_size: tuple[int, int]) -> tuple[float, int, int, int, int]:
    """Where an image is drawn when fitted inside a view with its aspect ratio kept.

    Returns (scale, x offset, y offset, drawn width, drawn height). Matches the
    drawing code exactly, so clicks map back to the pixel that was shown.
    """
    iw, ih = image_size
    vw, vh = view_size
    scale = min(vw / iw, vh / ih)
    dw, dh = max(2, int(iw * scale)), max(2, int(ih * scale))
    return scale, (vw - dw) // 2, (vh - dh) // 2, dw, dh


def display_to_image(x: float, y: float, image_size, view_size, clamp: bool = False):
    """View pixel → image pixel, or None if the point is outside the drawn image."""
    scale, ox, oy, dw, dh = fit_rect(image_size, view_size)
    sx, sy = dw / image_size[0], dh / image_size[1]
    u, v = (x - ox) / sx, (y - oy) / sy
    if clamp:
        return float(np.clip(u, 0, image_size[0] - 1)), float(np.clip(v, 0, image_size[1] - 1))
    if u < 0 or v < 0 or u > image_size[0] or v > image_size[1]:
        return None
    return float(min(u, image_size[0] - 1)), float(min(v, image_size[1] - 1))


def image_to_display(u: float, v: float, image_size, view_size) -> tuple[float, float]:
    scale, ox, oy, dw, dh = fit_rect(image_size, view_size)
    return ox + u * dw / image_size[0], oy + v * dh / image_size[1]


def scale_homography(H: np.ndarray, sx: float, sy: float | None = None) -> np.ndarray:
    """The same mapping between images that are both resized by (sx, sy)."""
    sy = sx if sy is None else sy
    S = np.diag([sx, sy, 1.0])
    return S @ H @ np.linalg.inv(S)


# --- geometry checks --------------------------------------------------------------------

def project(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    return cv2.perspectiveTransform(np.asarray(pts, np.float64).reshape(-1, 1, 2), H).reshape(-1, 2)


def check_homography(H: np.ndarray | None, ref_quad: np.ndarray) -> str:
    """Empty string if H can be trusted geometrically, else a reason."""
    if H is None or H.shape != (3, 3) or not np.all(np.isfinite(H)) or abs(H[2, 2]) < 1e-12:
        return "no valid transform"
    Hn = H / H[2, 2]
    if np.linalg.det(Hn[:2, :2]) <= 0:
        return "the transform mirrors the surface"
    w = (np.c_[ref_quad, np.ones(4)] @ Hn[2]).ravel()
    if np.any(w <= 1e-6):
        return "the transform folds the surface behind the camera"
    if np.linalg.cond(Hn) > 1e7:
        return "the transform is degenerate"
    return ""


def check_quad(quad: np.ndarray, image_size, ref_area: float, p: SurfaceParams,
               prev: np.ndarray | None = None) -> str:
    """Empty string if the projected outline is plausible, else a reason."""
    if quad is None or quad.shape != (4, 2) or not np.all(np.isfinite(quad)):
        return "outline has no valid position"
    w, h = image_size
    if np.any(np.abs(quad[:, 0]) > 4 * w) or np.any(np.abs(quad[:, 1]) > 4 * h):
        return "outline far outside the frame"
    area = signed_area(quad)
    if area <= 0:
        return "outline is flipped"
    if not cv2.isContourConvex(quad.astype(np.float32).reshape(-1, 1, 2)):
        return "outline is not convex"
    if not (ref_area / p.scale_range <= area <= ref_area * p.scale_range):
        return "outline size is implausible"
    sides = np.linalg.norm(quad - np.roll(quad, -1, axis=0), axis=1)
    if sides.min() < p.min_side:
        return "outline collapsed"
    if interior_angles(quad).min() < p.min_angle:
        return "outline is too skewed"
    frame = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
    inter, _ = cv2.intersectConvexConvex(quad.astype(np.float32), frame)
    if inter < p.min_visible * area:
        return "surface is mostly out of frame"
    if prev is not None:
        diag = max(np.linalg.norm(prev[2] - prev[0]), np.linalg.norm(prev[3] - prev[1]), 1.0)
        if np.max(np.linalg.norm(quad - prev, axis=1)) > p.max_jump * diag:
            return "implausible jump"
        r = area / max(signed_area(prev), 1e-6)
        if not (1 / p.max_scale_step <= r <= p.max_scale_step):
            return "implausible change of size"
    return ""


def coverage(surface_pts: np.ndarray, grid: int = 4) -> tuple[int, float]:
    """(occupied cells of a grid×grid split, convex-hull area) for points in unit surface coordinates."""
    pts = surface_pts[np.all((surface_pts >= 0) & (surface_pts <= 1), axis=1)]
    if len(pts) == 0:
        return 0, 0.0
    cells = np.unique(np.minimum((pts * grid).astype(int), grid - 1), axis=0)
    hull = cv2.convexHull(pts.astype(np.float32)) if len(pts) >= 3 else None
    return len(cells), float(cv2.contourArea(hull)) if hull is not None else 0.0


# --- target and tracker -------------------------------------------------------------------

def _orb(n: int) -> cv2.ORB:
    return cv2.ORB_create(nfeatures=n, scaleFactor=1.2, nlevels=8, edgeThreshold=15,
                          patchSize=31, fastThreshold=10)


@dataclass
class SurfaceTarget:
    gray: np.ndarray                 # reference frame, processing resolution
    quad: np.ndarray                 # 4×2, clockwise from top-left, reference-frame pixels
    keypoints: np.ndarray            # N×2 reference positions
    descriptors: np.ndarray          # N×32
    surface_size: tuple[int, int]    # nominal width and height of the flattened surface
    to_ref: np.ndarray               # 3×3, surface → reference frame
    to_unit: np.ndarray              # 3×3, reference frame → unit square
    cells: int

    @property
    def area(self) -> float:
        return signed_area(self.quad)


class TargetError(ValueError):
    pass


def surface_size_of(quad: np.ndarray) -> tuple[int, int]:
    """A flat width and height for the selected outline, from its average side lengths."""
    sides = np.linalg.norm(quad - np.roll(quad, -1, axis=0), axis=1)
    w = (sides[0] + sides[2]) / 2
    h = (sides[1] + sides[3]) / 2
    return max(2, int(round(w))), max(2, int(round(h)))


def build_target(gray: np.ndarray, quad: np.ndarray, params: SurfaceParams | None = None) -> SurfaceTarget:
    """Reference features restricted to the selected outline.

    Raises TargetError with a plain explanation when the surface lacks the
    detail tracking needs.
    """
    p = params or SurfaceParams()
    quad = np.asarray(quad, np.float32).reshape(4, 2)
    mask = np.zeros(gray.shape[:2], np.uint8)
    cv2.fillConvexPoly(mask, np.round(quad).astype(np.int32), 255)
    mask = cv2.erode(mask, np.ones((5, 5), np.uint8))
    kps, desc = _orb(p.ref_features).detectAndCompute(gray, mask)
    n = 0 if desc is None else len(kps)
    sw, sh = surface_size_of(quad)
    rect = np.array([[0, 0], [sw, 0], [sw, sh], [0, sh]], np.float32)
    to_ref = cv2.getPerspectiveTransform(rect, quad)
    unit = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32)
    to_unit = cv2.getPerspectiveTransform(quad, unit)
    if n < p.min_ref_features:
        raise TargetError(f"Only {n} distinct details found inside the outline. Pick a printed picture, poster or "
                          "book cover with plenty of pattern; plain walls, screens and shiny surfaces don't work.")
    pts = np.array([k.pt for k in kps], np.float32)
    cells, _ = coverage(project(to_unit, pts))
    if cells < p.min_ref_cells:
        raise TargetError("The detail is bunched into one part of the outline, so the rest could not be followed. "
                          "Pick a surface that is patterned all over, or tighten the corners around the detailed part.")
    return SurfaceTarget(gray.copy(), quad, pts, desc, (sw, sh), to_ref, to_unit, cells)


def texture_check(gray: np.ndarray, quad: np.ndarray, params: SurfaceParams | None = None) -> str:
    """Empty if the outline has enough well-spread detail to track, else the reason."""
    try:
        build_target(gray, quad, params)
        return ""
    except TargetError as exc:
        return str(exc)


@dataclass
class SurfaceResult:
    state: str
    visible: bool                       # whether the overlay should be shown
    H: np.ndarray | None = None         # reference frame → current frame (smoothed)
    quad: np.ndarray | None = None      # current outline (smoothed)
    method: str = ""                    # 'match', 'flow' or ''
    n_features: int = 0
    n_matches: int = 0
    n_inliers: int = 0
    cells: int = 0
    reason: str = ""
    confirm: int = 0
    inliers: np.ndarray | None = None   # current positions of inliers, for diagnostics

    @property
    def label(self) -> str:
        return STATE_LABEL[self.state]


@dataclass
class _Fit:
    H: np.ndarray
    quad: np.ndarray
    ref_pts: np.ndarray
    cur_pts: np.ndarray
    n_matches: int
    cells: int
    hull: float


class SurfaceTracker:
    """State machine around per-frame planar matching. One instance per selected surface."""

    def __init__(self, target: SurfaceTarget | None = None, params: SurfaceParams | None = None,
                 image_size: tuple[int, int] | None = None):
        base = params or SurfaceParams()
        self.p = base.scaled(image_size[0]) if image_size else base
        self.image_size = image_size
        self.target = target
        self._orb = _orb(self.p.frame_features)
        self._bf = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.reset_state()

    def reset_state(self) -> None:
        self.state = NO_SURFACE if self.target is None else LOCKING
        self._quad = None            # last accepted raw outline
        self._shown = None           # last smoothed outline
        self._H = None
        self._misses = 0
        self._candidate = None
        self._confirm = 0
        self._flow_gray = None       # the last frame whose placement was adopted
        self._flow_pts = None        # inlier positions in that frame
        self._flow_ref = None        # their reference positions

    def set_target(self, target: SurfaceTarget | None) -> None:
        self.target = target
        self.reset_state()

    # -- main entry -----------------------------------------------------------------
    def process(self, gray: np.ndarray) -> SurfaceResult:
        if self.image_size is None:
            self.image_size = (gray.shape[1], gray.shape[0])
            self.p = self.p.scaled(self.image_size[0])
        if self.target is None:
            return SurfaceResult(NO_SURFACE, False)
        if self.state == TRACKING:
            return self._track(gray)
        return self._search(gray)

    # -- tracking ---------------------------------------------------------------------
    def _track(self, gray: np.ndarray) -> SurfaceResult:
        fit, info = self._match(gray, guided=True)
        if fit is not None:
            reason = self._accept_reason(fit, strict=False, prev=self._quad)
            if not reason:
                self._misses = 0
                self._adopt(fit, gray)
                return self._result(TRACKING, True, "match", info, fit)
            info["reason"] = reason
        # Bridge a short gap with optical flow, never for longer than the grace period.
        self._misses += 1
        if self._misses <= self.p.grace_frames:
            flow = self._flow(gray)
            if flow is not None:
                self._adopt(flow, gray)
                return self._result(TRACKING, True, "flow", info, flow)
            return self._result(TRACKING, False, "", info, None)
        self._lose()
        return self._result(LOST, False, "", info, None)

    def _lose(self) -> None:
        self.state = LOST
        self._quad = self._shown = self._H = None
        self._flow_pts = self._flow_ref = self._flow_gray = None
        self._candidate, self._confirm = None, 0

    # -- searching -----------------------------------------------------------------------
    def _search(self, gray: np.ndarray) -> SurfaceResult:
        fit, info = self._match(gray, guided=False)
        need = self.p.lock_frames if self.state == LOCKING else self.p.confirm_frames
        reason = "no placement found" if fit is None else self._accept_reason(fit, strict=True, prev=None)
        if not reason and self._ambiguous(fit, info):
            reason = "two places match about equally well"
        if reason:
            info["reason"] = info.get("reason") or reason
            self._candidate, self._confirm = None, 0
            if self.state == REACQUIRING:
                self.state = LOST
            return self._result(self.state, False, "", info, None)
        if self._candidate is not None and self._agrees(fit.quad, self._candidate):
            self._confirm += 1
        else:
            self._confirm = 1
        self._candidate = fit.quad
        if self._confirm >= need:
            self.state = TRACKING
            self._misses = 0
            self._shown = None
            self._adopt(fit, gray)
            return self._result(TRACKING, True, "match", info, fit)
        if self.state == LOST:
            self.state = REACQUIRING
        return self._result(self.state, False, "", info, fit)

    def _agrees(self, a: np.ndarray, b: np.ndarray) -> bool:
        diag = max(np.linalg.norm(b[2] - b[0]), np.linalg.norm(b[3] - b[1]), 1.0)
        return float(np.max(np.linalg.norm(a - b, axis=1))) <= self.p.agree_tol * diag

    def _ambiguous(self, fit: _Fit, info: dict) -> bool:
        """True when the leftover matches support a second, different placement."""
        rest = info.get("_rest")
        if rest is None or len(rest[0]) < self.p.search_min_inliers:
            return False
        H2, m2 = cv2.findHomography(rest[0], rest[1], cv2.RANSAC, self.p.ransac_px)
        if H2 is None:
            return False
        n2 = int(m2.sum())
        if n2 < max(self.p.search_min_inliers, self.p.ambiguity * len(fit.ref_pts)):
            return False
        quad2 = project(H2, self.target.quad)
        if check_quad(quad2, self.image_size, self.target.area, self.p):
            return False
        return not self._agrees(quad2, fit.quad)

    # -- matching ----------------------------------------------------------------------------
    def _match(self, gray: np.ndarray, guided: bool) -> tuple[_Fit | None, dict]:
        t = self.target
        h, w = gray.shape[:2]
        mask = None
        if guided and self._quad is not None:
            x0, y0 = self._quad.min(0)
            x1, y1 = self._quad.max(0)
            mx, my = 0.35 * (x1 - x0) + 24, 0.35 * (y1 - y0) + 24
            mask = np.zeros((h, w), np.uint8)
            mask[max(0, int(y0 - my)):min(h, int(y1 + my)), max(0, int(x0 - mx)):min(w, int(x1 + mx))] = 255
        kps, desc = self._orb.detectAndCompute(gray, mask)
        info = {"n_features": 0 if desc is None else len(kps), "n_matches": 0}
        if desc is None or len(kps) < 8:
            info["reason"] = "too few features in view"
            return None, info
        cur = np.array([k.pt for k in kps], np.float32)
        knn = self._bf.knnMatch(t.descriptors, desc, k=3 if guided else 2)

        ref_idx, cur_idx = [], []
        if guided and self._H is not None:
            # Accept the best candidate near where the surface predicts it, if it clearly beats the others.
            K = 3
            n = len(knn)
            tidx = np.full((n, K), -1, np.int64)
            dist = np.full((n, K), np.inf)
            for qi, cands in enumerate(knn):
                for j, c in enumerate(cands[:K]):
                    tidx[qi, j], dist[qi, j] = c.trainIdx, c.distance
            pred = project(self._H, t.keypoints)
            radius = self.p.guide_radius * math.hypot(w, h)
            valid = tidx >= 0
            gap = np.linalg.norm(cur[np.where(valid, tidx, 0)] - pred[:, None, :], axis=2)
            near = valid & (gap <= radius)
            rows = np.arange(n)
            first = near.argmax(axis=1)
            best_d = dist[rows, first]
            rivals = np.where(valid, dist, np.inf)
            rivals[rows, first] = np.inf
            rival = rivals.min(axis=1)
            ok = near.any(axis=1) & (best_d <= self.p.max_hamming) & ~(best_d >= self.p.ratio * rival)
            ref_idx = list(np.nonzero(ok)[0])
            cur_idx = list(tidx[ok, first[ok]])
        else:
            for cands in knn:
                if len(cands) < 2:
                    continue
                a, b = cands[0], cands[1]
                if a.distance <= self.p.max_hamming and a.distance < self.p.search_ratio * b.distance:
                    ref_idx.append(a.queryIdx)
                    cur_idx.append(a.trainIdx)
        # One current feature may serve only one reference feature.
        seen: dict[int, int] = {}
        for k, (qi, ti) in enumerate(zip(ref_idx, cur_idx)):
            if ti not in seen:
                seen[ti] = k
        keep = sorted(seen.values())
        src = t.keypoints[[ref_idx[k] for k in keep]] if keep else np.empty((0, 2), np.float32)
        dst = cur[[cur_idx[k] for k in keep]] if keep else np.empty((0, 2), np.float32)
        info["n_matches"] = len(src)
        if len(src) < max(8, self.p.min_inliers // 2):
            info["reason"] = "too few matches"
            return None, info
        method = getattr(cv2, "USAC_MAGSAC", cv2.RANSAC)
        H, m = cv2.findHomography(src, dst, method, self.p.ransac_px, maxIters=2000, confidence=0.999)
        if H is None or m is None:
            info["reason"] = "no consistent placement"
            return None, info
        inl = m.ravel().astype(bool)
        if inl.sum() >= 8:
            H_ref, _ = cv2.findHomography(src[inl], dst[inl], 0)  # least-squares refinement on inliers
            if H_ref is not None and np.all(np.isfinite(H_ref)):
                H = H_ref
        info["_rest"] = (src[~inl], dst[~inl])
        return self._fit_from(H, src[inl], dst[inl], len(src)), info

    def _fit_from(self, H, ref_pts, cur_pts, n_matches) -> _Fit:
        quad = project(H, self.target.quad).astype(np.float32)
        unit = project(self.target.to_unit, ref_pts) if len(ref_pts) else np.empty((0, 2))
        cells, hull = coverage(unit)
        return _Fit(H, quad, ref_pts, cur_pts, n_matches, cells, hull)

    def _visible_unit_area(self, fit: _Fit) -> float:
        """Share of the surface (unit square) that is inside the frame."""
        w, h = self.image_size
        frame = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
        inter, poly = cv2.intersectConvexConvex(fit.quad.astype(np.float32), frame)
        if inter <= 0 or poly is None:
            return 0.0
        try:
            back = project(np.linalg.inv(fit.H), poly.reshape(-1, 2))
        except np.linalg.LinAlgError:
            return 0.0
        unit = project(self.target.to_unit, back)
        return float(abs(cv2.contourArea(unit.astype(np.float32))))

    def _accept_reason(self, fit: _Fit, strict: bool, prev) -> str:
        p = self.p
        n = len(fit.ref_pts)
        if n < (p.search_min_inliers if strict else p.min_inliers):
            return f"only {n} consistent matches"
        if n < p.min_inlier_ratio * fit.n_matches:
            return "most matches disagree"
        reason = check_homography(fit.H, self.target.quad)
        if reason:
            return reason
        reason = check_quad(fit.quad, self.image_size, self.target.area, p, prev)
        if reason:
            return reason
        visible = max(self._visible_unit_area(fit), 1e-3)
        if fit.cells < (p.search_min_cells if strict else p.min_cells) * min(1.0, visible + 0.25):
            return "matches cover too little of the surface"
        if fit.hull < p.min_hull * visible:
            return "matches are clustered in one spot"
        return ""

    # -- optical-flow bridge ---------------------------------------------------------------------
    def _flow(self, gray: np.ndarray) -> _Fit | None:
        if self._flow_gray is None or self._flow_pts is None or len(self._flow_pts) < self.p.flow_min_points:
            return None
        p0 = self._flow_pts.reshape(-1, 1, 2).astype(np.float32)
        lk = dict(winSize=(21, 21), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03))
        p1, st, _ = cv2.calcOpticalFlowPyrLK(self._flow_gray, gray, p0, None, **lk)
        if p1 is None:
            return None
        back, st2, _ = cv2.calcOpticalFlowPyrLK(gray, self._flow_gray, p1, None, **lk)
        fb = np.linalg.norm((back - p0).reshape(-1, 2), axis=1)
        good = (st.ravel() == 1) & (st2.ravel() == 1) & (fb < 1.0)
        if good.sum() < self.p.flow_min_points:
            return None
        ref, cur = self._flow_ref[good], p1.reshape(-1, 2)[good]
        H, m = cv2.findHomography(ref, cur, cv2.RANSAC, self.p.ransac_px)
        if H is None:
            return None
        inl = m.ravel().astype(bool)
        fit = self._fit_from(H, ref[inl], cur[inl], len(ref))
        if len(fit.ref_pts) < self.p.flow_min_points or check_homography(H, self.target.quad):
            return None
        if check_quad(fit.quad, self.image_size, self.target.area, self.p, self._quad):
            return None
        return fit

    # -- adopting a pose ------------------------------------------------------------------------
    def _adopt(self, fit: _Fit, gray: np.ndarray) -> None:
        self._quad = fit.quad
        self._flow_pts, self._flow_ref = fit.cur_pts.astype(np.float32), fit.ref_pts.astype(np.float32)
        self._flow_gray = gray
        # Modest smoothing: blends only small, jitter-sized movements; real motion passes straight through.
        if self._shown is None:
            shown = fit.quad.astype(np.float64)
        else:
            move = np.linalg.norm(fit.quad - self._shown, axis=1)
            wgt = np.clip(self.p.smooth_static + (1 - self.p.smooth_static) * move / self.p.smooth_px, 0, 1)
            shown = self._shown + wgt[:, None] * (fit.quad - self._shown)
        self._shown = shown
        self._H = cv2.getPerspectiveTransform(self.target.quad.astype(np.float32), shown.astype(np.float32))

    def _result(self, state, visible, method, info, fit) -> SurfaceResult:
        self.state = state
        show = visible and self._shown is not None
        return SurfaceResult(
            state, show, self._H.copy() if show else None, self._shown.astype(np.float32) if show else None,
            method, info.get("n_features", 0), info.get("n_matches", 0),
            0 if fit is None else len(fit.ref_pts), 0 if fit is None else fit.cells,
            info.get("reason", ""), self._confirm, None if fit is None else fit.cur_pts)
