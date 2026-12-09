from voind.diagnosis import LiveDiagnoser, baseline_from, explain, explain_interval

HEALTHY = {"state": "TRACKING", "quality": "good", "n_features": 900, "n_filtered": 600,
           "n_inliers": 560, "inlier_ratio": 0.93, "sharpness": 3000.0, "brightness": 120.0,
           "contrast": 45.0, "motion_evidence": "measurable", "median_disp_px": 1.5}
BASE = baseline_from([HEALTHY] * 20)


def row(**kw):
    out = dict(HEALTHY)
    out.update(kw)
    return out


def keys(d):
    return [f.key for f in d.findings]


def test_healthy_frames_need_no_explanation():
    d = explain(HEALTHY, BASE)
    assert d.level == "ok" and not d.findings
    assert "560 matches" in d.detail


def test_still_camera_is_reported_as_no_motion_not_a_problem():
    d = explain(row(motion_evidence="insufficient", median_disp_px=0.1), BASE)
    assert d.level == "ok" and "still" in d.detail


def test_covered_lens_reads_as_dark():
    d = explain(row(state="LOST", quality="no_reference", brightness=12.0, contrast=1.0,
                    sharpness=20.0, n_features=0, n_filtered=None, inlier_ratio=None), BASE)
    assert d.level == "bad" and keys(d)[0] == "dark"
    assert "covered lens" in d.detail
    assert "blur" not in keys(d)  # darkness, not blur, explains the low sharpness


def test_blank_wall_reads_as_flat():
    d = explain(row(state="DEGRADED", quality="fail", contrast=8.0, n_features=30,
                    n_filtered=5, inlier_ratio=None, sharpness=400.0), BASE)
    assert keys(d)[0] == "flat"


def test_blur_needs_a_relative_drop():
    blurred = row(state="DEGRADED", quality="fail", sharpness=900.0, n_filtered=40, inlier_ratio=0.3)
    assert "blur" in keys(explain(blurred, BASE))
    assert "blur" not in keys(explain(blurred, None))  # no baseline, no claim
    mild = row(state="DEGRADED", quality="weak", sharpness=2200.0)
    assert "blur" not in keys(explain(mild, BASE))


def test_features_without_matches():
    d = explain(row(state="DEGRADED", quality="fail", n_features=850, n_filtered=60, inlier_ratio=0.9), BASE)
    assert keys(d)[0] == "mismatch"


def test_disagreeing_matches():
    d = explain(row(state="DEGRADED", quality="fail", n_filtered=300, inlier_ratio=0.3), BASE)
    assert "inconsistent" in keys(d)


def test_interval_summary_uses_the_onset():
    before = [HEALTHY] * 5 + [row(state="DEGRADED", quality="fail", sharpness=500.0,
                                  n_filtered=20, inlier_ratio=0.2)] * 4
    lost = [row(state="LOST", quality="no_reference", n_features=40, n_filtered=None,
                inlier_ratio=None, sharpness=600.0)] * 3
    d = explain_interval(before, lost, BASE)
    assert d.level == "bad" and d.primary.key == "blur"


def test_live_diagnoser_builds_its_own_baseline():
    live = LiveDiagnoser()
    blurred = row(state="DEGRADED", quality="fail", sharpness=900.0, n_filtered=40, inlier_ratio=0.3)
    assert "blur" not in keys(live.update(blurred))
    for _ in range(20):
        live.update(HEALTHY)
    assert "blur" in keys(live.update(blurred))
