import cv2
import numpy as np
import pytest

from voind.geometry import check_consistency

from helpers import project, rot, scene_points


def with_outliers(ref, cur, fraction, seed=0):
    rng = np.random.default_rng(seed)
    n = len(ref)
    bad = rng.random(n) < fraction
    cur = cur.copy()
    cur[bad] = rng.uniform([0, 0], [640, 360], (bad.sum(), 2))
    return cur, ~bad


def test_homography_separates_inliers_from_outliers():
    rng = np.random.default_rng(0)
    ref = rng.uniform([0, 0], [640, 360], (200, 2)).astype(np.float32)
    h = np.array([[1.01, 0.02, 4.0], [-0.01, 0.99, -3.0], [1e-5, 0, 1]])
    cur = cv2.perspectiveTransform(ref.reshape(-1, 1, 2), h).reshape(-1, 2)
    cur, truth = with_outliers(ref, cur + rng.normal(0, 0.3, cur.shape), 0.3)
    g = check_consistency(ref, cur.astype(np.float32), "homography", 3.0)
    assert g.ok
    assert (g.inlier_mask & truth).sum() >= 0.97 * truth.sum()
    assert (g.inlier_mask & ~truth).sum() <= 0.05 * (~truth).sum()


def test_fundamental_accepts_parallax_and_rejects_outliers():
    pts = scene_points(250)
    ref = project(pts, np.eye(3), np.zeros(3))
    cur = project(pts, rot([0, 1, 0], 2.0), np.array([-0.3, 0.0, 0.05]))
    cur, truth = with_outliers(ref, cur + np.random.default_rng(1).normal(0, 0.3, cur.shape), 0.25)
    g = check_consistency(ref.astype(np.float32), cur.astype(np.float32), "fundamental", 1.5)
    assert g.ok
    assert (g.inlier_mask & truth).sum() >= 0.95 * truth.sum()
    # Point-to-line test: an outlier that lands near its epipolar line can survive.
    assert (g.inlier_mask & ~truth).sum() <= 0.15 * (~truth).sum()


def test_homography_rejects_genuine_parallax_that_fundamental_keeps():
    pts = scene_points(250, seed=4)
    ref = project(pts, np.eye(3), np.zeros(3))
    cur = project(pts, np.eye(3), np.array([-0.5, 0, 0]))  # sideways move, deep scene
    f = check_consistency(ref, cur, "fundamental", 1.5)
    h = check_consistency(ref, cur, "homography", 3.0)
    assert f.n_inliers > 0.95 * len(ref)
    assert h.n_inliers < 0.6 * len(ref)


@pytest.mark.parametrize("model,n", [("fundamental", 7), ("homography", 3), ("fundamental", 0)])
def test_too_few_correspondences_fail_cleanly(model, n):
    pts = np.random.default_rng(0).uniform(0, 300, (n, 2)).astype(np.float32)
    g = check_consistency(pts, pts + 1, model, 1.5)
    assert not g.ok and g.n_inliers == 0 and g.reason


def test_degenerate_points_do_not_crash():
    pts = np.full((30, 2), 50.0, np.float32)
    g = check_consistency(pts, pts, "homography", 3.0)
    assert isinstance(g.ok, bool)
    g = check_consistency(pts, pts, "fundamental", 1.5)
    assert isinstance(g.ok, bool)


def test_unknown_model_is_an_error():
    with pytest.raises(ValueError):
        check_consistency(np.zeros((10, 2)), np.zeros((10, 2)), "affine", 1.0)
