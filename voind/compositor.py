"""Drawing an animation onto a tracked surface.

The animation is laid out in **surface coordinates**: a flat rectangle the
size of the selected surface. Each frame, one homography carries that
rectangle into the camera image, and the colour and alpha are warped by it
together. Colours are kept premultiplied by alpha throughout, so resampling at
the edges blends towards transparent rather than towards black, and no dark or
coloured fringe appears around the silhouette.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .cutout import Animation


@dataclass
class Sprite:
    """Premultiplied BGRA frames ready to warp, with the animation's timing."""

    frames: np.ndarray        # N×H×W×4 uint8, premultiplied BGR + alpha
    animation: Animation
    name: str

    @property
    def size(self) -> tuple[int, int]:
        return self.frames.shape[2], self.frames.shape[1]

    def frame_at(self, t_seconds: float) -> np.ndarray:
        return self.frames[self.animation.index_at(t_seconds)]

    @classmethod
    def from_animation(cls, anim: Animation, name: str = "", shadow: float = 0.35) -> "Sprite":
        """Premultiply once, and bake a soft contact shadow in surface space."""
        rgba = anim.frames.astype(np.float32)
        n, h, w, _ = rgba.shape
        pad = max(6, int(0.05 * max(w, h))) if shadow > 0 else 0   # room for the shadow to fall
        off = (int(0.012 * w) + 1, int(0.02 * h) + 1)
        out = np.zeros((n, h + 2 * pad, w + 2 * pad, 4), np.uint8)
        blur = max(1.5, 0.018 * max(w, h))
        for i in range(n):
            a = rgba[i, ..., 3] / 255.0
            bgr = rgba[i, ..., 2::-1] * a[..., None]
            canvas_a = np.zeros((h + 2 * pad, w + 2 * pad), np.float32)
            canvas_a[pad:pad + h, pad:pad + w] = a
            sh = np.zeros_like(canvas_a)
            if shadow > 0:
                sh[pad + off[1]:pad + off[1] + h, pad + off[0]:pad + off[0] + w] = a
                sh = cv2.GaussianBlur(sh, (0, 0), blur) * shadow
            total_a = canvas_a + (1 - canvas_a) * sh
            colour = np.zeros((h + 2 * pad, w + 2 * pad, 3), np.float32)
            colour[pad:pad + h, pad:pad + w] = bgr  # the shadow is black, so it adds no colour
            out[i, ..., :3] = np.clip(colour, 0, 255).round()
            out[i, ..., 3] = np.clip(total_a * 255, 0, 255).round()
        return cls(out, anim, name or anim.meta.get("source", ""))


def alignment_grid(size: int = 256, frames: int = 48, duration_ms: int = 40) -> Animation:
    """A procedural alignment graphic: a grid, corner marks and a turning ring.

    Used when no animation has been prepared, and for checking alignment: the
    grid makes any slip between overlay and surface obvious.
    """
    out = np.zeros((frames, size, size, 4), np.uint8)
    for i in range(frames):
        img = np.zeros((size * 2, size * 2, 4), np.uint8)
        s = size * 2
        step = s // 8
        for k in range(1, 8):
            cv2.line(img, (k * step, 0), (k * step, s), (255, 255, 255, 90), 2, cv2.LINE_AA)
            cv2.line(img, (0, k * step), (s, k * step), (255, 255, 255, 90), 2, cv2.LINE_AA)
        cv2.rectangle(img, (3, 3), (s - 4, s - 4), (100, 210, 255, 255), 6, cv2.LINE_AA)
        for (x, y) in ((0, 0), (s, 0), (s, s), (0, s)):
            cv2.circle(img, (x, y), s // 14, (100, 210, 255, 255), -1, cv2.LINE_AA)
        c = s // 2
        ang = 360.0 * i / frames
        cv2.ellipse(img, (c, c), (s // 4, s // 4), ang, 0, 270, (255, 132, 10, 255), 14, cv2.LINE_AA)
        cv2.circle(img, (c, c), s // 22, (255, 255, 255, 255), -1, cv2.LINE_AA)
        cv2.arrowedLine(img, (c, int(s * 0.62)), (c, int(s * 0.38)), (255, 255, 255, 230), 10, cv2.LINE_AA,
                        tipLength=0.35)  # points to the top edge chosen at selection
        small = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
        out[i] = small[..., [2, 1, 0, 3]]  # drawn as BGRA, stored as RGBA
    return Animation(out, [duration_ms] * frames, 0, {"source": "alignment grid"})


def placement(sprite_size: tuple[int, int], surface_size: tuple[int, int], margin: float = 0.06,
              fill: bool = False) -> np.ndarray:
    """3×3 transform from sprite pixels into the surface rectangle.

    The sprite keeps its proportions, is centred, and sits inside a margin. The
    transform is fixed for a given surface, so the subject never shifts or
    changes size as the animation loops.
    """
    sw, sh = sprite_size
    W, H = surface_size
    if fill:
        return np.array([[W / sw, 0, 0], [0, H / sh, 0], [0, 0, 1]], np.float64)
    s = min(W * (1 - 2 * margin) / sw, H * (1 - 2 * margin) / sh)
    return np.array([[s, 0, (W - s * sw) / 2], [0, s, (H - s * sh) / 2], [0, 0, 1]], np.float64)


def composite_premultiplied(dst: np.ndarray, src_premul: np.ndarray, alpha: np.ndarray, strength: float = 1.0) -> None:
    """In place: dst = src + dst × (1 − α), with both scaled by ``strength``."""
    k = float(np.clip(strength, 0.0, 1.0))
    a = alpha.astype(np.float32)[..., None] * (k / 255.0)
    out = src_premul.astype(np.float32) * k + dst.astype(np.float32) * (1.0 - a)
    dst[:] = np.clip(out + 0.5, 0, 255).astype(np.uint8)


def quad_mask(shape: tuple[int, int], quad: np.ndarray, feather: float = 1.2) -> np.ndarray:
    """Alpha mask of the outline (0–1), softened by about a pixel so the clip edge is not jagged."""
    m = np.zeros(shape, np.float32)
    cv2.fillConvexPoly(m, np.round(quad * 8).astype(np.int32), 1.0, cv2.LINE_AA, shift=3)
    if feather > 0:
        m = cv2.GaussianBlur(m, (0, 0), feather)
    return m


def render(frame: np.ndarray, sprite_frame: np.ndarray, to_image: np.ndarray, quad: np.ndarray,
           strength: float = 1.0) -> np.ndarray:
    """Warp one premultiplied sprite frame into ``frame`` (in place) and return it.

    ``to_image`` maps sprite pixels to image pixels; ``quad`` is the surface
    outline in the image, used to clip. Only the outline's bounding box is
    touched.
    """
    if strength <= 0:
        return frame
    h, w = frame.shape[:2]
    x0, y0 = np.floor(quad.min(0)).astype(int) - 2
    x1, y1 = np.ceil(quad.max(0)).astype(int) + 3
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    if x1 <= x0 or y1 <= y0:
        return frame
    shift = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], np.float64)
    M = shift @ to_image
    warped = cv2.warpPerspective(sprite_frame, M, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
    clip = quad_mask((y1 - y0, x1 - x0), quad - [x0, y0])
    alpha = warped[..., 3].astype(np.float32) * clip
    premul = warped[..., :3].astype(np.float32) * clip[..., None]
    composite_premultiplied(frame[y0:y1, x0:x1], premul, alpha, strength)
    return frame


@dataclass
class Fader:
    """Overlay opacity that eases towards shown or hidden over a fixed time."""

    fade_in: float = 0.25
    fade_out: float = 0.18
    value: float = 0.0

    def update(self, visible: bool, dt: float) -> float:
        if visible:
            self.value = min(1.0, self.value + max(dt, 0.0) / self.fade_in)
        else:
            self.value = max(0.0, self.value - max(dt, 0.0) / self.fade_out)
        return self.value

    def reset(self) -> None:
        self.value = 0.0
