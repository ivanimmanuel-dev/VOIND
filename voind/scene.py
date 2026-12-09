"""A synthetic room for trying surface tracking without a camera.

A virtual pinhole camera films a wall holding two printed posters: the target,
and a second poster in the same style that the tracker must *not* mistake for
it. Because the camera is simulated, the true outline of the target is known
exactly in every frame, which is what the tests measure against.

The camera script covers the situations that matter: holding still, panning
sideways, tilting, moving closer and farther, a hand covering the poster,
turning away to the other poster, and coming back.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

WALL_W, WALL_H = 2600, 1500
POSTER = np.array([[420, 380], [1000, 380], [1000, 1120], [420, 1120]], np.float32)       # target
DECOY = np.array([[1700, 420], [2240, 420], [2240, 1080], [1700, 1080]], np.float32)       # look-alike

# (seconds, camera x, camera y, distance, look-at x, look-at y, phase)
SCRIPT = [
    (0.0, 710, 750, 1750, 710, 750, "still"),
    (2.0, 725, 745, 1750, 710, 750, "still"),
    (4.0, 1400, 690, 1550, 710, 760, "pan and turn"),
    (5.5, 480, 250, 1500, 700, 760, "tilt"),
    (7.0, 700, 760, 1050, 710, 750, "closer"),
    (8.5, 700, 760, 2300, 710, 750, "farther"),
    (9.5, 710, 750, 1700, 710, 750, "covered"),
    (10.5, 710, 750, 1700, 710, 750, "covered"),
    (11.5, 1300, 760, 1600, 1500, 750, "turning away"),
    (13.0, 1950, 760, 1600, 1970, 750, "other poster"),
    (14.5, 1960, 750, 1600, 1970, 750, "other poster"),
    (16.0, 760, 740, 1700, 710, 750, "coming back"),
    (18.0, 720, 750, 1700, 710, 750, "back"),
]
COVER = (9.2, 10.8)   # seconds during which a hand covers the target


def _print(seed: int, w: int, h: int, hue: float) -> np.ndarray:
    """A busy printed picture: shapes, lines and text-like strokes."""
    rng = np.random.default_rng(seed)
    img = np.full((h, w, 3), 235, np.uint8)
    base = np.array(cv2.cvtColor(np.uint8([[[hue, 90, 230]]]), cv2.COLOR_HSV2BGR)[0, 0], np.int32)
    img[:] = np.clip(base, 0, 255)
    for _ in range(90):
        c = tuple(int(x) for x in rng.integers(0, 255, 3))
        kind = rng.integers(0, 3)
        x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
        if kind == 0:
            cv2.circle(img, (x, y), int(rng.integers(8, 70)), c, -1, cv2.LINE_AA)
        elif kind == 1:
            cv2.rectangle(img, (x, y), (x + int(rng.integers(10, 120)), y + int(rng.integers(10, 120))), c, -1)
        else:
            cv2.line(img, (x, y), (int(rng.integers(0, w)), int(rng.integers(0, h))), c, int(rng.integers(2, 7)), cv2.LINE_AA)
    for row in range(14):
        y = 30 + row * (h - 60) // 14
        x = 30
        while x < w - 60:
            n = int(rng.integers(3, 9))
            for k in range(n):
                cv2.line(img, (x + k * 9, y), (x + k * 9 + 5, y - int(rng.integers(4, 16))), (20, 20, 20), 2)
            x += n * 9 + 18
    cv2.rectangle(img, (0, 0), (w - 1, h - 1), (30, 30, 30), 6)
    return img


def make_wall(seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, 1, (WALL_H // 8, WALL_W // 8)).astype(np.float32)
    noise = cv2.resize(cv2.GaussianBlur(noise, (0, 0), 2), (WALL_W, WALL_H), interpolation=cv2.INTER_CUBIC)
    plaster = (190 + 9 * noise).clip(0, 255).astype(np.uint8)
    wall = cv2.merge([plaster - 12, plaster - 4, plaster])
    for poster, s, hue in ((POSTER, 11, 15), (DECOY, 23, 100)):
        x0, y0 = poster[0].astype(int)
        x1, y1 = poster[2].astype(int)
        wall[y0:y1, x0:x1] = _print(s, x1 - x0, y1 - y0, hue)
    return wall


def _look_at(cam: np.ndarray, target: np.ndarray) -> np.ndarray:
    z = target - cam
    z /= np.linalg.norm(z)
    x = np.cross(np.array([0.0, 1.0, 0.0]), z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.stack([x, y, z])


def _smooth(a: float) -> float:
    return a * a * (3 - 2 * a)


@dataclass
class SceneFrame:
    image: np.ndarray       # BGR
    quad: np.ndarray        # true target outline, 4×2, clockwise from top-left
    H: np.ndarray           # wall → image
    phase: str
    covered: bool
    t: float


class SurfaceScene:
    def __init__(self, width: int = 640, height: int = 360, fps: float = 30.0, seed: int = 7):
        self.width, self.height, self.fps = width, height, fps
        self.wall = make_wall(seed)
        self.K = np.array([[1.05 * width, 0, width / 2], [0, 1.05 * width, height / 2], [0, 0, 1]])
        self.duration = SCRIPT[-1][0]
        self.n_frames = int(self.duration * fps)
        self._rng = np.random.default_rng(seed + 1)

    def pose(self, t: float):
        for a, b in zip(SCRIPT, SCRIPT[1:]):
            if a[0] <= t <= b[0]:
                k = _smooth((t - a[0]) / (b[0] - a[0]))
                v = [a[i] + (b[i] - a[i]) * k for i in range(1, 6)]
                return v, (a[6] if k < 0.5 else b[6])
        last = SCRIPT[-1]
        return list(last[1:6]), last[6]

    def homography(self, t: float) -> tuple[np.ndarray, str]:
        (cx, cy, d, tx, ty), phase = self.pose(t)
        cam = np.array([cx, cy, -d], float)
        R = _look_at(cam, np.array([tx, ty, 0.0]))
        tvec = -R @ cam
        H = self.K @ np.column_stack([R[:, 0], R[:, 1], tvec])
        return H / H[2, 2], phase

    def frame(self, i: int) -> SceneFrame:
        t = i / self.fps
        H, phase = self.homography(t)
        img = cv2.warpPerspective(self.wall, H, (self.width, self.height), flags=cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=(40, 44, 48))
        quad = cv2.perspectiveTransform(POSTER.reshape(-1, 1, 2).astype(np.float64), H).reshape(4, 2).astype(np.float32)
        covered = COVER[0] <= t <= COVER[1]
        if covered:
            centre = quad.mean(0)
            span = np.ptp(quad, axis=0)
            axes = (int(span[0] * 0.75), int(span[1] * 0.7))
            cv2.ellipse(img, tuple(int(v) for v in centre), axes, 20, 0, 360, (120, 150, 205), -1, cv2.LINE_AA)
        img = cv2.GaussianBlur(img, (0, 0), 0.7)
        noise = self._rng.normal(0, 2.5, img.shape)
        img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        return SceneFrame(img, quad, H, "covered" if covered else phase, covered, t)

    def frames(self, start: int = 0, stop: int | None = None, step: int = 1):
        for i in range(start, self.n_frames if stop is None else stop, step):
            yield self.frame(i)

    def write(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), self.fps, (self.width, self.height))
        if not vw.isOpened():
            raise OSError(f"Could not create {path}")
        try:
            for f in self.frames():
                vw.write(f.image)
        finally:
            vw.release()
        return path
