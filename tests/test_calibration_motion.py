import json

import numpy as np
import pytest

from voind.calibration import Calibration, CalibrationError
from voind.config import TrackerParams
from voind.motion import estimate_motion

from helpers import K, project, rot, scene_points

P = TrackerParams()
GOOD = {"image_width": 1280, "image_height": 720,
        "camera_matrix": [[1000, 0, 640], [0, 1000, 360], [0, 0, 1]],
        "dist_coeffs": [0.1, -0.05, 0, 0, 0]}


def variant(**changes):
    d = json.loads(json.dumps(GOOD))
    d.update(changes)
    return d


@pytest.mark.parametrize("data", [
    variant(camera_matrix=[[-1000, 0, 640], [0, 1000, 360], [0, 0, 1]]),
    variant(camera_matrix=[[1000, 0, 640], [0, 1000, 360]]),
    variant(camera_matrix=[[1000, 0, 2000], [0, 1000, 360], [0, 0, 1]]),
    variant(camera_matrix=[[1000, 0, 640], [0, 1000, 360], [0, 0, 2]]),
    variant(dist_coeffs=[0.1, 0.2, 0.3]),
    variant(dist_coeffs=[0.1, float("nan"), 0, 0, 0]),
    variant(image_width=0),
    {k: v for k, v in GOOD.items() if k != "camera_matrix"},
])
def test_invalid_calibrations_are_rejected(data):
    with pytest.raises(CalibrationError):
        Calibration.from_dict(data)


def test_load_reports_bad_files(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    with pytest.raises(CalibrationError):
        Calibration.load(bad)
    with pytest.raises(CalibrationError):
        Calibration.load(tmp_path / "missing.json")


def test_scaling_to_processing_resolution():
    c = Calibration.from_dict(GOOD).for_resolution(640, 360)
    assert c.camera_matrix[0, 0] == pytest.approx(500)
    assert c.camera_matrix[0, 2] == pytest.approx(320)
    assert c.camera_matrix[1, 2] == pytest.approx(180)
    assert np.allclose(c.dist_coeffs, GOOD["dist_coeffs"])  # dimensionless, unchanged


def test_aspect_ratio_mismatch_is_rejected():
    with pytest.raises(CalibrationError):
        Calibration.from_dict(GOOD).for_resolution(640, 480)


def calib(dist=(0, 0, 0, 0, 0)):
    return Calibration.from_dict({"image_width": 640, "image_height": 360,
                                  "camera_matrix": K.tolist(), "dist_coeffs": list(dist)})


def angle_deg(a, b):
    return np.degrees(np.arccos(np.clip(np.dot(a, b) / np.linalg.norm(a) / np.linalg.norm(b), -1, 1)))


def test_translation_direction_recovered_with_parallax():
    pts = scene_points(300)
    r = rot([0, 1, 0], 1.5)
    centre = np.array([0.4, 0.0, 0.3])          # camera moves right and forward
    t = -r @ centre                              # world -> camera translation
    ref, cur = project(pts, np.eye(3), np.zeros(3)), project(pts, r, t)

    exact = estimate_motion(ref, cur, calib(), P)
    assert exact.model == "essential"
    assert angle_deg(exact.translation_dir, centre) < 0.5
    assert exact.rotation_deg == pytest.approx(1.5, abs=0.05)
    assert np.linalg.norm(exact.translation_dir) == pytest.approx(1.0)  # direction only, no scale

    # With pixel noise, a small yaw and a sideways move explain the flow almost
    # equally well, so the split between them is softer than either alone.
    noisy = estimate_motion(ref, cur + np.random.default_rng(0).normal(0, 0.3, cur.shape), calib(), P)
    assert noisy.model == "essential"
    assert angle_deg(noisy.translation_dir, centre) < 8
    assert noisy.rotation_deg == pytest.approx(1.5, abs=0.6)


def test_distortion_is_removed_before_pose():
    dist = np.array([-0.2, 0.05, 0, 0, 0])
    pts = scene_points(300, seed=2)
    centre = np.array([0.0, 0.0, 0.5])
    ref = project(pts, np.eye(3), np.zeros(3), dist=dist)
    cur = project(pts, np.eye(3), -centre, dist=dist)
    est = estimate_motion(ref, cur, calib(dist), P)
    assert est.model == "essential"
    assert angle_deg(est.translation_dir, centre) < 5


def test_pure_rotation_reports_rotation_only():
    pts = scene_points(300, seed=3)
    ref = project(pts, np.eye(3), np.zeros(3))
    cur = project(pts, rot([1, 0.3, 0], 2.0), np.zeros(3))
    est = estimate_motion(ref, cur, calib(), P)
    assert est.model == "rotation-only"
    assert est.translation_dir is None
    assert est.rotation_deg == pytest.approx(2.0, abs=0.1)


def test_identical_views_make_no_translation_claim():
    pts = project(scene_points(200, seed=5), np.eye(3), np.zeros(3))
    est = estimate_motion(pts, pts.copy(), calib(), P)
    assert est.translation_dir is None
    assert est.rotation_deg == pytest.approx(0.0, abs=1e-6)


def test_too_few_points_give_no_estimate():
    pts = np.random.default_rng(0).uniform(0, 300, (10, 2))
    est = estimate_motion(pts, pts + 5, calib(), P)
    assert est.model == "none" and est.translation_dir is None
