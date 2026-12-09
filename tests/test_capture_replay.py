import pytest

from voind import cli
from voind.capture import SourceError, VideoSource, processing_size
from voind.demo import write_demo_video
from voind.replay import state_intervals
from voind.storage import SessionStore


@pytest.mark.parametrize("src,max_w,expected", [
    ((1920, 1080), 640, (640, 360)),
    ((1280, 720), 640, (640, 360)),
    ((640, 480), 640, (640, 480)),
    ((320, 240), 640, (320, 240)),     # never upscaled
    ((1080, 1920), 640, (640, 1138)),  # portrait keeps its aspect
    ((1366, 768), 640, (640, 360)),
])
def test_processing_size_preserves_aspect(src, max_w, expected):
    w, h = processing_size(*src, max_w)
    assert (w, h) == expected
    assert w % 2 == 0 and h % 2 == 0
    assert abs(w / h - src[0] / src[1]) < 0.01


def test_unsupported_sources_raise_clear_errors(tmp_path):
    with pytest.raises(SourceError, match="not found"):
        VideoSource.open_file(tmp_path / "missing.mp4")
    junk = tmp_path / "notes.mp4"
    junk.write_text("this is not a video")
    with pytest.raises(SourceError):
        VideoSource.open_file(junk)


def test_state_intervals_group_runs():
    states = ["TRACKING"] * 3 + ["DEGRADED"] * 2 + ["LOST"] * 4 + ["RECOVERING"] + ["TRACKING"] * 2 + ["LOST"]
    frames = [{"state": s, "frame_index": i, "t": i / 10} for i, s in enumerate(states)]
    iv = state_intervals(frames)
    assert [(i.state, i.start_frame, i.end_frame) for i in iv] == [
        ("DEGRADED", 3, 4), ("LOST", 5, 8), ("RECOVERING", 9, 9), ("LOST", 12, 12)]
    assert iv[1].duration == pytest.approx(0.3)


def test_demo_clip_end_to_end(tmp_path, capsys):
    """Process the synthetic clip headlessly and check the recorded story."""
    clip = write_demo_video(tmp_path / "demo.avi")
    src = VideoSource.open_file(clip)
    assert (src.info.width, src.info.height, src.info.fps) == (640, 360, 30.0)
    src.release()

    db = tmp_path / "sessions.db"
    assert cli.main(["process", str(clip), "--db", str(db)]) == 0
    store = SessionStore(db)
    (session,) = store.list_sessions()
    data = store.load(session["id"])
    frames = data.frames
    assert len(frames) == 360 and data.meta["status"] == "complete"

    still = frames[10:60]
    assert all(f["state"] == "TRACKING" for f in still)
    assert all(f["motion_evidence"] == "insufficient" for f in still)
    assert all(f["tdir_x"] is None for f in frames)  # no calibration: no translation claims at all

    covered = frames[200:240]
    assert all(f["state"] == "LOST" and f["median_disp_px"] is None for f in covered)

    lost = [iv for iv in state_intervals(frames) if iv.state == "LOST"]
    assert any(iv.start_frame <= 200 and iv.end_frame >= 239 for iv in lost)
    assert frames[-1]["state"] == "TRACKING"
    assert frames[-1]["segment_id"] > frames[100]["segment_id"]
    assert data.segments[-1]["start_reason"] == "recovery"
    store.close()


def test_incidents_merge_contiguous_trouble():
    from voind.replay import incidents
    states = ["TRACKING"] * 3 + ["DEGRADED"] * 2 + ["LOST"] * 3 + ["RECOVERING"] * 2 + ["TRACKING"] * 4 + ["DEGRADED"]
    frames = [{"state": s, "frame_index": i, "t": i / 10} for i, s in enumerate(states)]
    inc = incidents(frames)
    assert [(i.worst, i.start_frame, i.end_frame, i.lost_frames, i.onset) for i in inc] == [
        ("LOST", 3, 9, 3, 5), ("DEGRADED", 14, 14, 0, 14)]


def test_report_tells_the_story_of_the_demo(tmp_path):
    from voind.report import build_report
    clip = write_demo_video(tmp_path / "demo.avi")
    db = tmp_path / "s.db"
    assert cli.main(["process", str(clip), "--db", str(db)]) == 0
    path = build_report(db)
    text = path.read_text(encoding="utf-8")
    assert path.parent == tmp_path and text.startswith("<!DOCTYPE html>")
    assert text.count('class="card incident"') == 2
    assert "Image is blurred" in text and "Very dark and flat" in text
    assert text.count("data:image/jpeg;base64,") == 6
    assert "Tracking lost" in text
