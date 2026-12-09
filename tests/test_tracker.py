import numpy as np
import pytest

from voind.calibration import Calibration
from voind.config import TrackerParams
from voind.state import State
from voind.tracker import Tracker

from helpers import K, blank, textured

P = TrackerParams()


def feed(tracker, frames):
    return [tracker.process(f) for f in frames]


def still(n, seed0=0):
    return [textured(100, 100, seed=seed0 + i) for i in range(n)]


def pan(n, step, x0=100.0, seed0=0):
    return [textured(x0 + step * i, 100, seed=seed0 + i) for i in range(n)]


def calibration():
    return Calibration.from_dict({"image_width": 640, "image_height": 360,
                                  "camera_matrix": K.tolist(), "dist_coeffs": [0, 0, 0, 0, 0]})


def test_still_scene_tracks_well_but_reports_no_motion():
    t = Tracker(P, calibration())
    results = feed(t, still(20))
    assert t.state is State.TRACKING
    tail = results[P.confirm_after + 1:]
    assert all(r.motion_evidence == "insufficient" for r in tail)
    assert all(r.median_disp_px < P.static_displacement_px for r in tail)
    # No translation claim, and nothing that could be read as distance travelled.
    assert all(r.translation_dir is None and r.pose_model == "none" for r in results)


def test_slow_pan_measures_displacement():
    results = feed(Tracker(P), pan(20, 3.0))
    tracked = [r for r in results if r.state == "TRACKING"]
    assert tracked
    for r in tracked:
        assert r.motion_evidence == "measurable"
        assert abs(r.median_disp_px - 3.0) < 0.75
        assert r.inlier_ratio > 0.7


@pytest.mark.parametrize("bad", [None, np.zeros((0, 0, 3), np.uint8), np.zeros((360, 640), np.float32),
                                 np.zeros((360, 640, 2), np.uint8), "not an image"])
def test_invalid_frames_are_handled(bad):
    t = Tracker(P)
    feed(t, still(8))
    r = t.process(bad)
    assert not r.valid and r.n_features == 0
    assert r.median_disp_px is None and r.translation_dir is None


def test_blank_frames_lose_tracking_without_fake_motion():
    t = Tracker(P, calibration())
    feed(t, still(10))
    results = feed(t, [blank(seed=i) for i in range(30)])
    assert t.state is State.LOST
    for r in results:
        assert r.median_disp_px is None
        assert r.translation_dir is None and r.rotation_deg is None
        assert r.motion_evidence == "unavailable"
    lost = [r for r in results if r.state == "LOST"]
    assert lost and all(r.segment_id is None for r in lost)
    kinds = [e.kind for r in results for e in r.events]
    assert "tracking_lost" in kinds and "reference_reset" in kinds


def test_recovery_starts_a_new_segment_without_continuity():
    t = Tracker(P)
    before = feed(t, still(10))
    first_segment = before[-1].segment_id
    feed(t, [blank(seed=i) for i in range(P.lost_after + 2)])
    assert t.state is State.LOST
    loss_index = t._index

    after = [t.process(f) for f in pan(15, 2.0, x0=400)]
    first = after[0]
    assert first.state == "RECOVERING"
    assert first.ref_index is None and first.ref_gap is None
    assert first.segment_id is not None and first.segment_id > first_segment
    assert any(e.kind == "reference_set" and e.detail["reason"] == "recovery" for e in first.events)
    # Every comparison after recovery is against a frame captured after the loss.
    assert all(r.ref_index is None or r.ref_index >= loss_index for r in after)
    assert after[-1].state == "TRACKING"
    assert any(e.kind == "recovered" for r in after for e in r.events)


def test_reference_is_held_across_a_single_bad_frame():
    t = Tracker(P)
    good = feed(t, still(8))
    t.process(blank())
    r = t.process(textured(100, 100, seed=99))
    assert r.quality == "good"
    assert r.ref_index == good[-1].index and r.ref_gap == 2


def test_manual_reset_opens_a_new_segment():
    t = Tracker(P)
    feed(t, still(8))
    old = t.segment_id
    t.request_reset()
    r = t.process(textured(100, 100, seed=50))
    kinds = [(e.kind, e.detail.get("reason")) for e in r.events]
    assert ("reference_reset", "manual") in kinds
    assert ("reference_set", "restart") in kinds
    assert r.segment_id == old + 1 and r.state == "INITIALIZING"


def test_lost_state_never_reports_stale_measurements():
    t = Tracker(P)
    feed(t, pan(10, 2.0))
    results = feed(t, [blank(seed=i) for i in range(P.lost_after)])
    final = results[-1]
    assert final.state == "LOST"
    assert final.median_disp_px is None and final.motion_evidence == "unavailable"
