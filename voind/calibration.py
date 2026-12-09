"""Camera calibration loading and validation.

A calibration file is JSON::

    {
      "image_width": 1280,
      "image_height": 720,
      "camera_matrix": [[fx, 0, cx], [0, fy, cy], [0, 0, 1]],
      "dist_coeffs": [k1, k2, p1, p2, k3]
    }

Intrinsics are tied to the image size they were measured at. VOIND scales them
to the processing resolution only when the aspect ratio matches; a different
aspect ratio means the camera mode crops or pads the sensor, and no scaling
can recover that, so the file is rejected for that source.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

VALID_DIST_LENGTHS = (4, 5, 8, 12, 14)


class CalibrationError(ValueError):
    pass


@dataclass(frozen=True)
class Calibration:
    camera_matrix: np.ndarray
    dist_coeffs: np.ndarray
    image_size: tuple[int, int]  # (width, height) the intrinsics refer to
    source: str = ""

    @property
    def focal_px(self) -> float:
        return float((self.camera_matrix[0, 0] + self.camera_matrix[1, 1]) / 2)

    @classmethod
    def from_dict(cls, data: dict, source: str = "") -> "Calibration":
        try:
            w = int(data["image_width"])
            h = int(data["image_height"])
            k = np.asarray(data["camera_matrix"], dtype=np.float64)
            d = np.asarray(data.get("dist_coeffs", [0, 0, 0, 0, 0]), dtype=np.float64).ravel()
        except (KeyError, TypeError, ValueError) as exc:
            raise CalibrationError(f"malformed calibration: {exc}") from exc

        if w <= 0 or h <= 0:
            raise CalibrationError("image_width and image_height must be positive")
        if k.shape != (3, 3) or not np.all(np.isfinite(k)):
            raise CalibrationError("camera_matrix must be a finite 3x3 matrix")
        if not np.allclose(k[2], [0, 0, 1]) or k[1, 0] != 0:
            raise CalibrationError("camera_matrix must have the form [[fx,s,cx],[0,fy,cy],[0,0,1]]")
        fx, fy, cx, cy = k[0, 0], k[1, 1], k[0, 2], k[1, 2]
        if fx <= 0 or fy <= 0:
            raise CalibrationError("focal lengths must be positive")
        if not (0 < cx < w and 0 < cy < h):
            raise CalibrationError("principal point lies outside the calibration image")
        if d.size not in VALID_DIST_LENGTHS or not np.all(np.isfinite(d)):
            raise CalibrationError(
                f"dist_coeffs must hold {', '.join(map(str, VALID_DIST_LENGTHS))} finite values"
            )
        return cls(k, d, (w, h), source)

    @classmethod
    def load(cls, path: str | Path) -> "Calibration":
        path = Path(path)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except OSError as exc:
            raise CalibrationError(f"cannot read {path}: {exc}") from exc
        except json.JSONDecodeError as exc:
            raise CalibrationError(f"{path.name} is not valid JSON: {exc}") from exc
        return cls.from_dict(data, str(path))

    def to_dict(self) -> dict:
        return {
            "image_width": self.image_size[0],
            "image_height": self.image_size[1],
            "camera_matrix": self.camera_matrix.tolist(),
            "dist_coeffs": self.dist_coeffs.tolist(),
            "source": self.source,
        }

    def for_resolution(self, width: int, height: int, tolerance: float = 0.01) -> "Calibration":
        """Return intrinsics scaled to ``width x height``.

        Distortion coefficients act on normalised coordinates, so they carry
        over unchanged once the camera matrix is scaled.
        """
        cw, ch = self.image_size
        sx, sy = width / cw, height / ch
        if abs(sx - sy) / max(sx, sy) > tolerance:
            raise CalibrationError(
                f"calibration is for {cw}x{ch} but frames are {width}x{height}: "
                "different aspect ratios, so the intrinsics do not apply"
            )
        scale = np.diag([sx, sy, 1.0])
        return Calibration(scale @ self.camera_matrix, self.dist_coeffs.copy(), (width, height), self.source)
