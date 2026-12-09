"""Synthetic footage for demos and tests.

The demo clip is rendered, not filmed: a virtual camera slides over a
procedurally textured plane, and walks through every tracking state.

Clip timeline at 30 fps (12 s):

    0.0 - 2.0 s   camera still            healthy tracking, no measurable motion
    2.0 - 5.0 s   slow pan, 1.5 px/frame  healthy tracking, measurable motion
    5.0 - 6.0 s   fast diagonal pan with heavy motion blur
    6.0 - 8.0 s   lens covered (dark, flat frame)
    8.0 - 12.0 s  slow pan over a new area   recovery into a new segment
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

FPS = 30.0
SIZE = (640, 360)

SCHEDULE = (
    # (first frame, last frame exclusive, phase label)
    (0, 60, "still"),
    (60, 150, "slow pan"),
    (150, 180, "blurred fast pan"),
    (180, 240, "covered lens"),
    (240, 360, "slow pan, new area"),
)


def make_texture(width: int, height: int, seed: int = 7) -> np.ndarray:
    """Grey-level texture with blobs, edges and corners for ORB to latch onto."""
    rng = np.random.default_rng(seed)
    base = rng.integers(40, 216, (height // 16 + 1, width // 16 + 1), dtype=np.uint8)
    img = cv2.resize(base, (width, height), interpolation=cv2.INTER_CUBIC)
    for _ in range(width * height // 2500):
        x, y = int(rng.integers(0, width)), int(rng.integers(0, height))
        g = int(rng.integers(0, 256))
        shape = rng.integers(0, 3)
        if shape == 0:
            cv2.rectangle(img, (x, y), (x + int(rng.integers(6, 40)), y + int(rng.integers(6, 40))), g, -1)
        elif shape == 1:
            cv2.circle(img, (x, y), int(rng.integers(3, 18)), g, -1)
        else:
            cv2.line(img, (x, y), (x + int(rng.integers(-40, 40)), y + int(rng.integers(-40, 40))), g, 2)
    return img


def view(texture: np.ndarray, x: float, y: float, size=SIZE) -> np.ndarray:
    """Crop a window at a sub-pixel offset."""
    m = np.float32([[1, 0, -x], [0, 1, -y]])
    return cv2.warpAffine(texture, m, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def add_noise(img: np.ndarray, rng: np.random.Generator, sigma: float = 2.0) -> np.ndarray:
    noisy = img.astype(np.float32) + rng.normal(0, sigma, img.shape)
    return np.clip(noisy, 0, 255).astype(np.uint8)


def motion_blur(img: np.ndarray, length: int) -> np.ndarray:
    """Diagonal box blur, like a fast diagonal camera sweep."""
    k = np.zeros((length, length), np.float32)
    np.fill_diagonal(k, 1.0 / length)
    return cv2.filter2D(img, -1, k)


def phase_at(frame_index: int) -> str:
    for start, stop, label in SCHEDULE:
        if start <= frame_index < stop:
            return label
    return "end"


def demo_frames(seed: int = 7) -> Iterator[tuple[np.ndarray, str]]:
    """Yield (BGR frame, phase label) for the 12-second demo clip."""
    rng = np.random.default_rng(seed)
    tex = make_texture(2200, 640, seed)
    x, y = 40.0, 120.0
    for i in range(SCHEDULE[-1][1]):
        label = phase_at(i)
        if label == "still":
            frame = view(tex, x, y)
        elif label == "slow pan":
            x += 1.5
            frame = view(tex, x, y)
        elif label == "blurred fast pan":
            x, y = x + 14.0, y + 2.8
            frame = motion_blur(view(tex, x, y), 25)
        elif label == "covered lens":
            frame = np.full((SIZE[1], SIZE[0]), 14, np.uint8)
        else:
            if label != phase_at(i - 1):
                x = 1300.0
            x += 1.5
            frame = view(tex, x, 200)
        frame = add_noise(frame, rng)
        yield cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR), label


def write_demo_video(path: str | Path, seed: int = 7) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), FPS, SIZE)
    if not writer.isOpened():
        raise RuntimeError(f"could not open a video writer for {path}")
    try:
        for frame, _ in demo_frames(seed):
            writer.write(frame)
    finally:
        writer.release()
    return path
