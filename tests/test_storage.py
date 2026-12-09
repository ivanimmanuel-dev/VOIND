import sqlite3
import time

import numpy as np
import pytest

from voind.config import ProcessingSettings
from voind.replay import SidecarVideo
from voind.storage import (SessionInfo, SessionRecorder, SessionStore, connect, init_db,
                           pack_points, unpack_points)
from voind.tracker import Tracker

from helpers import blank, textured

SIZE = (640, 360)


def info():
    return SessionInfo({"kind": "file", "name": "synthetic.avi", "width": 640, "height": 360,
                        "fps": 30.0, "frame_count": None}, SIZE, ProcessingSettings().to_dict())


def coded(i: int) -> np.ndarray:
    """A frame whose grey level identifies its index, robust to MJPG compression."""
    return np.full((SIZE[1], SIZE[0], 3), 20 + (i * 37) % 210, np.uint8)


def level(i: int) -> int:
    return 20 + (i * 37) % 210


def record(tmp_path, frames, **kw):
    rec = SessionRecorder(tmp_path / "s.db", info(), 30.0, **kw)
    rec.start()
    t = Tracker()
    results = []
    for i, (frame, shown) in enumerate(frames):
        r = t.process(frame, t_capture=100.0 + i / 30.0, source_frame_index=i)
        results.append(r)
        rec.submit(r, shown)
    stats = rec.stop()
    return rec, stats, results


def scenario():
    """Healthy tracking, a covered lens long enough to lose tracking, then recovery."""
    frames = [textured(100 + 1.5 * i, 100, seed=i) for i in range(15)]
    frames += [blank(15, seed=i) for i in range(20)]
    frames += [textured(500 + 1.5 * i, 100, seed=100 + i) for i in range(15)]
    return frames


def test_round_trip_with_events_and_segments(tmp_path):
    frames = scenario()
    rec, stats, results = record(tmp_path, [(f, f) for f in frames])
    assert stats.error is None and stats.video_dropped == 0 and stats.rows_dropped == 0

    store = SessionStore(tmp_path / "s.db")
    data = store.load(rec.session_id)
    assert data.meta["status"] == "complete" and not data.warnings
    assert [f["frame_index"] for f in data.frames] == list(range(len(frames)))
    assert data.frames[0]["t"] == pytest.approx(0.0)
    assert all(b["t"] > a["t"] for a, b in zip(data.frames, data.frames[1:]))
    assert [f["state"] for f in data.frames] == [r.state for r in results]

    kinds = [e["kind"] for e in data.events]
    assert "tracking_lost" in kinds and "recovered" in kinds
    frame_ids = {f["frame_index"] for f in data.frames}
    assert all(e["frame_index"] in frame_ids for e in data.events)

    segs = data.segments
    assert [s["segment_id"] for s in segs] == [1, 2]
    assert segs[0]["start_reason"] == "initial" and segs[0]["end_reason"] == "tracking_lost"
    assert segs[1]["start_reason"] == "recovery" and segs[1]["end_reason"] == "recording_stopped"
    assert segs[0]["end_frame"] < segs[1]["start_frame"]
    assert all(s["confirmed"] for s in segs)
    lost_rows = [f for f in data.frames if f["state"] == "LOST"]
    assert lost_rows and all(f["segment_id"] is None for f in lost_rows)

    # Overlay points survive the round trip at 1/8-pixel precision.
    r = results[10]
    feats, ref_pts, cur_pts, inl = store.load_points(rec.session_id, 10)
    assert len(feats) == r.n_features and len(ref_pts) == r.n_filtered
    assert np.abs(cur_pts - r.cur_pts).max() <= 1 / 16 + 1e-6
    assert inl.tolist() == r.inlier_mask.tolist()

    # Foreign keys hold: deleting the session removes its rows.
    store.close()
    conn = connect(tmp_path / "s.db")
    conn.execute("DELETE FROM sessions WHERE id=?", (rec.session_id,))
    conn.commit()
    for table in ("frames", "events", "segments", "frame_points"):
        assert conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 0
    conn.close()


def test_video_frames_align_with_rows(tmp_path):
    n = 24
    tex = [textured(100 + i, 100, seed=i) for i in range(n)]
    rec, stats, _ = record(tmp_path, [(tex[i], coded(i)) for i in range(n)])
    data = SessionStore(tmp_path / "s.db").load(rec.session_id)
    video = SidecarVideo(data.video_path)
    assert video.frame_count == n
    order = [5, 6, 7, 0, 23, 12, 11, 12]  # random access, sequential runs and repeats
    for i in order:
        row = data.frames[i]
        img = video.read(row["video_frame_index"])
        assert abs(float(img.mean()) - level(row["frame_index"])) < 4
    video.release()


class SlowWriter:
    """Stands in for a disk that cannot keep up."""

    def __init__(self, inner):
        self.inner = inner

    def write(self, img):
        time.sleep(0.01)
        self.inner.write(img)

    def release(self):
        self.inner.release()


def test_dropped_video_frames_are_explicit(tmp_path):
    n = 120
    t = Tracker()
    tex = textured()
    results = [t.process(tex, t_capture=i / 30.0) for i in range(n)]
    rec = SessionRecorder(tmp_path / "s.db", info(), 30.0, video_queue=2)
    rec.start()
    rec._writer = SlowWriter(rec._writer)
    for i, r in enumerate(results):
        rec.submit(r, coded(i))
    stats = rec.stop()
    assert stats.video_dropped > 0
    data = SessionStore(tmp_path / "s.db").load(rec.session_id)
    assert len(data.frames) == n  # every measurement row kept
    with_video = [f for f in data.frames if f["video_frame_index"] is not None]
    assert len(with_video) == n - stats.video_dropped == stats.video_written
    assert [f["video_frame_index"] for f in with_video] == list(range(len(with_video)))
    assert any("no video image" in w for w in data.warnings)
    video = SidecarVideo(data.video_path)
    for f in with_video[::17]:
        assert abs(float(video.read(f["video_frame_index"]).mean()) - level(f["frame_index"])) < 4
    video.release()


def test_incomplete_and_missing_video_are_reported(tmp_path):
    db = tmp_path / "s.db"
    conn = connect(db)
    init_db(conn)
    conn.execute("INSERT INTO sessions (id, created_utc, status, app_version, source_kind, source_name, "
                 "proc_width, proc_height, video_file, settings_json) "
                 "VALUES ('abc', '2026-01-01T00:00:00+00:00', 'recording', '0', 'camera', '0', 640, 360, "
                 "'abc.avi', '{}')")
    conn.commit()
    conn.close()
    data = SessionStore(db).load("abc")
    assert data.video_path is None
    text = " ".join(data.warnings)
    assert "did not close cleanly" in text and "missing" in text and "No frames" in text


def test_unknown_session_and_missing_database(tmp_path):
    with pytest.raises(FileNotFoundError):
        SessionStore(tmp_path / "nope.db")
    conn = connect(tmp_path / "s.db")
    init_db(conn)
    conn.close()
    with pytest.raises(KeyError):
        SessionStore(tmp_path / "s.db").load("missing")


def test_point_packing_precision():
    pts = np.array([[0.0, 0.0], [639.9, 359.4], [12.3456, 7.0625]], np.float32)
    back = unpack_points(pack_points(pts), 2)
    assert np.abs(back - pts).max() <= 1 / 16 + 1e-6
    assert unpack_points(None, 4).shape == (0, 4)


def test_schema_uses_indexes():
    conn = sqlite3.connect(":memory:")
    init_db(conn)
    names = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='index'")}
    assert {"frames_by_video", "frames_by_state", "events_by_frame"} <= names
