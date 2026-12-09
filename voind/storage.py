"""Session recording: SQLite for measurements, an MJPG sidecar for video.

Layout on disk::

    sessions/
        voind.db                  all sessions, one database
        <session_id>.avi          one video sidecar per session

How rows map to video
---------------------
``frames.frame_index`` counts processed frames from 0 within a session.
``frames.video_frame_index`` is the position of that frame in the sidecar, or
NULL if the frame was measured but its image was dropped because the video
queue was full. Replay always seeks by ``video_frame_index``; the two indices
only diverge after a drop. If the database itself falls behind, whole rows are
dropped and show up as gaps in ``frame_index``. Both counts are stored on the
session row.

``frames.t`` is seconds since recording started, from the monotonic clock at
capture time, and drives replay timing. The sidecar's nominal frame rate is
only a container field: camera frames rarely arrive at a perfectly steady rate.

MJPG is used because every frame is a keyframe, which makes seeking exact.

Threads
-------
``submit`` never blocks. Images go to a small bounded queue served by a video
thread; measurement rows go to a larger bounded queue served by a database
thread that writes in batched transactions. The SQLite connection lives on the
database thread only.
"""

from __future__ import annotations

import json
import queue
import sqlite3
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from . import __version__

SCHEMA_VERSION = 1
POINT_SCALE = 8.0  # points are stored as int16 in 1/8-pixel units

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);

CREATE TABLE IF NOT EXISTS sessions (
    id               TEXT PRIMARY KEY,
    created_utc      TEXT NOT NULL,
    ended_utc        TEXT,
    status           TEXT NOT NULL,          -- recording | complete | failed
    status_detail    TEXT,
    app_version      TEXT NOT NULL,
    source_kind      TEXT NOT NULL,
    source_name      TEXT NOT NULL,
    source_width     INTEGER,
    source_height    INTEGER,
    source_fps       REAL,
    proc_width       INTEGER NOT NULL,
    proc_height      INTEGER NOT NULL,
    video_file       TEXT,                   -- relative to the database folder
    video_fps        REAL,
    settings_json    TEXT NOT NULL,
    calibration_json TEXT,
    frame_count      INTEGER,
    video_frames     INTEGER,
    video_dropped    INTEGER,
    rows_dropped     INTEGER
);

CREATE TABLE IF NOT EXISTS frames (
    session_id         TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    frame_index        INTEGER NOT NULL,
    video_frame_index  INTEGER,
    source_frame_index INTEGER,
    source_pos_ms      REAL,
    t                  REAL NOT NULL,
    valid              INTEGER NOT NULL,
    state              TEXT NOT NULL,
    quality            TEXT NOT NULL,
    segment_id         INTEGER,
    ref_gap            INTEGER,
    n_features         INTEGER NOT NULL,
    n_candidates       INTEGER,
    n_filtered         INTEGER,
    n_inliers          INTEGER,
    inlier_ratio       REAL,
    median_disp_px     REAL,
    geom_model         TEXT,
    geom_ok            INTEGER,
    geom_reason        TEXT,
    brightness         REAL,
    contrast           REAL,
    sharpness          REAL,
    motion_evidence    TEXT NOT NULL,
    pose_model         TEXT,
    rotation_deg       REAL,
    tdir_x             REAL,
    tdir_y             REAL,
    tdir_z             REAL,
    parallax_px        REAL,
    pose_note          TEXT,
    proc_ms            REAL,
    proc_fps           REAL,
    PRIMARY KEY (session_id, frame_index)
);
CREATE INDEX IF NOT EXISTS frames_by_video ON frames(session_id, video_frame_index);
CREATE INDEX IF NOT EXISTS frames_by_state ON frames(session_id, state);

CREATE TABLE IF NOT EXISTS frame_points (
    session_id   TEXT NOT NULL,
    frame_index  INTEGER NOT NULL,
    features     BLOB,     -- int16 (N, 2)
    matches      BLOB,     -- int16 (M, 4): ref x, ref y, cur x, cur y
    inliers      BLOB,     -- uint8 (M,)
    PRIMARY KEY (session_id, frame_index),
    FOREIGN KEY (session_id, frame_index) REFERENCES frames(session_id, frame_index) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS events (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id   TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    frame_index  INTEGER NOT NULL,
    t            REAL NOT NULL,
    kind         TEXT NOT NULL,
    segment_id   INTEGER,
    from_state   TEXT,
    to_state     TEXT,
    detail_json  TEXT
);
CREATE INDEX IF NOT EXISTS events_by_frame ON events(session_id, frame_index);

CREATE TABLE IF NOT EXISTS segments (
    session_id   TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    segment_id   INTEGER NOT NULL,
    start_frame  INTEGER NOT NULL,
    start_reason TEXT NOT NULL,
    end_frame    INTEGER,
    end_reason   TEXT,
    PRIMARY KEY (session_id, segment_id)
);
"""


def connect(db_path: str | Path, readonly: bool = False) -> sqlite3.Connection:
    if readonly:
        conn = sqlite3.connect(f"file:{Path(db_path).as_posix()}?mode=ro", uri=True)
    else:
        conn = sqlite3.connect(str(db_path))
        conn.execute("PRAGMA journal_mode=WAL")
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def init_db(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA)
    conn.execute("INSERT OR IGNORE INTO meta(key, value) VALUES ('schema_version', ?)", (str(SCHEMA_VERSION),))
    conn.commit()


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def pack_points(pts: np.ndarray) -> bytes:
    return np.round(np.asarray(pts, np.float32) * POINT_SCALE).clip(-32768, 32767).astype("<i2").tobytes()


def unpack_points(blob: bytes | None, cols: int) -> np.ndarray:
    if not blob:
        return np.zeros((0, cols), np.float32)
    return np.frombuffer(blob, "<i2").reshape(-1, cols).astype(np.float32) / POINT_SCALE


class RecordingError(RuntimeError):
    pass


@dataclass
class SessionInfo:
    source: dict                  # SourceInfo.to_dict()
    proc_size: tuple[int, int]
    settings: dict
    calibration: dict | None = None


@dataclass
class RecorderStats:
    submitted: int = 0
    video_written: int = 0
    video_dropped: int = 0
    rows_dropped: int = 0
    error: str | None = None


_STOP = object()

FRAME_COLUMNS = (
    "session_id", "frame_index", "video_frame_index", "source_frame_index", "source_pos_ms",
    "t", "valid", "state", "quality", "segment_id", "ref_gap", "n_features", "n_candidates",
    "n_filtered", "n_inliers", "inlier_ratio", "median_disp_px", "geom_model", "geom_ok",
    "geom_reason", "brightness", "contrast", "sharpness", "motion_evidence", "pose_model",
    "rotation_deg", "tdir_x", "tdir_y", "tdir_z", "parallax_px", "pose_note", "proc_ms", "proc_fps",
)
_INSERT_FRAME = (f"INSERT INTO frames ({', '.join(FRAME_COLUMNS)}) "
                 f"VALUES ({', '.join('?' * len(FRAME_COLUMNS))})")


@dataclass
class _Row:
    frame_index: int
    video_frame_index: int | None
    t: float
    result: object                 # tracker.FrameResult
    store_points: bool
    events: list = field(default_factory=list)


class SessionRecorder:
    def __init__(self, db_path: str | Path, info: SessionInfo, video_fps: float | None,
                 store_points: bool = True, video_queue: int = 90, row_queue: int = 5000):
        self.db_path = Path(db_path)
        self.info = info
        self.video_fps = float(video_fps or 30.0)
        self.store_points = store_points
        self.session_id = uuid.uuid4().hex[:12]
        self.video_path = self.db_path.parent / f"{self.session_id}.avi"
        self.stats = RecorderStats()
        self._video_q: queue.Queue = queue.Queue(maxsize=video_queue)
        self._row_q: queue.Queue = queue.Queue(maxsize=row_queue)
        self._writer: cv2.VideoWriter | None = None
        self._t0: float | None = None
        self._next_frame = 0
        self._next_video = 0
        self._ready = threading.Event()
        self._db_thread: threading.Thread | None = None
        self._video_thread: threading.Thread | None = None
        self._started = False

    # -- lifecycle ---------------------------------------------------------
    def start(self) -> str:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        w, h = self.info.proc_size
        self._writer = cv2.VideoWriter(str(self.video_path), cv2.VideoWriter_fourcc(*"MJPG"),
                                       self.video_fps, (w, h))
        if not self._writer.isOpened():
            self._writer.release()
            raise RecordingError(f"Could not create the video file {self.video_path}.")

        self._db_thread = threading.Thread(target=self._db_loop, name="voind-db", daemon=True)
        self._db_thread.start()
        if not self._ready.wait(10.0) or self.stats.error:
            self._writer.release()
            raise RecordingError(self.stats.error or "Database writer did not start.")
        self._video_thread = threading.Thread(target=self._video_loop, name="voind-video", daemon=True)
        self._video_thread.start()
        self._started = True
        return self.session_id

    def submit(self, result, image: np.ndarray | None) -> None:
        """Queue one processed frame. Never blocks; drops are counted."""
        if not self._started:
            return
        if self._t0 is None:
            self._t0 = result.t_capture
        frame_index = self._next_frame
        self._next_frame += 1
        self.stats.submitted += 1

        video_index = None
        if image is not None:
            try:
                self._video_q.put_nowait((self._next_video, image))
                video_index = self._next_video
                self._next_video += 1
            except queue.Full:
                self.stats.video_dropped += 1

        row = _Row(frame_index, video_index, result.t_capture - self._t0, result,
                   self.store_points, list(result.events))
        try:
            self._row_q.put_nowait(row)
        except queue.Full:
            self.stats.rows_dropped += 1

    def stop(self) -> RecorderStats:
        if not self._started:
            return self.stats
        self._started = False
        self._video_q.put(_STOP)
        self._video_thread.join()
        self._writer.release()
        self._row_q.put(_STOP)
        self._db_thread.join()
        return self.stats

    # -- workers -----------------------------------------------------------
    def _video_loop(self) -> None:
        w, h = self.info.proc_size
        while True:
            item = self._video_q.get()
            if item is _STOP:
                return
            _, img = item
            if img.shape[1] != w or img.shape[0] != h:
                img = cv2.resize(img, (w, h))
            if img.ndim == 2:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            self._writer.write(img)
            self.stats.video_written += 1

    def _db_loop(self) -> None:
        try:
            conn = connect(self.db_path)
            init_db(conn)
            self._create_session(conn)
        except Exception as exc:  # report through start()
            self.stats.error = f"Could not open the session database: {exc}"
            self._ready.set()
            return
        self._ready.set()

        open_segments: dict[int, int] = {}
        last_frame = -1
        status, detail = "complete", None
        try:
            done = False
            while not done:
                batch = [self._row_q.get()]
                deadline = time.monotonic() + 0.25
                while len(batch) < 256 and time.monotonic() < deadline:
                    try:
                        batch.append(self._row_q.get(timeout=0.02))
                    except queue.Empty:
                        break
                if batch[-1] is _STOP:
                    batch.pop()
                    done = True
                if batch:
                    last_frame = self._write_batch(conn, batch, open_segments)
            # close whatever segment was still running when recording ended
            for seg in open_segments:
                conn.execute(
                    "UPDATE segments SET end_frame=?, end_reason='recording_stopped' "
                    "WHERE session_id=? AND segment_id=?", (last_frame, self.session_id, seg))
        except Exception as exc:
            status, detail = "failed", f"database write failed: {exc}"
            self.stats.error = detail
        finally:
            try:
                s = self.stats
                conn.execute(
                    "UPDATE sessions SET ended_utc=?, status=?, status_detail=?, frame_count=?, "
                    "video_frames=?, video_dropped=?, rows_dropped=? WHERE id=?",
                    (_utc_now(), status, detail, s.submitted, s.video_written, s.video_dropped,
                     s.rows_dropped, self.session_id))
                conn.commit()
            finally:
                conn.close()

    def _create_session(self, conn: sqlite3.Connection) -> None:
        src = self.info.source
        conn.execute(
            "INSERT INTO sessions (id, created_utc, status, app_version, source_kind, source_name, "
            "source_width, source_height, source_fps, proc_width, proc_height, video_file, video_fps, "
            "settings_json, calibration_json) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (self.session_id, _utc_now(), "recording", __version__, src.get("kind"), src.get("name"),
             src.get("width"), src.get("height"), src.get("fps"), self.info.proc_size[0],
             self.info.proc_size[1], self.video_path.name, self.video_fps,
             json.dumps(self.info.settings),
             json.dumps(self.info.calibration) if self.info.calibration else None))
        conn.commit()

    def _write_batch(self, conn: sqlite3.Connection, batch: list[_Row], open_segments: dict) -> int:
        sid = self.session_id
        frames, points, events = [], [], []
        for row in batch:
            r = row.result
            td = r.translation_dir or (None, None, None)
            frames.append((
                sid, row.frame_index, row.video_frame_index, r.source_frame_index, r.source_pos_ms,
                row.t, int(r.valid), r.state, r.quality, r.segment_id, r.ref_gap, r.n_features,
                r.n_candidates, r.n_filtered, r.n_inliers, r.inlier_ratio, r.median_disp_px,
                r.geom_model, None if r.geom_ok is None else int(r.geom_ok), r.geom_reason,
                r.brightness, r.contrast, r.sharpness, r.motion_evidence, r.pose_model,
                r.rotation_deg, td[0], td[1], td[2], r.parallax_px, r.pose_note, r.proc_ms, r.proc_fps,
            ))
            if row.store_points:
                matches = np.hstack([r.ref_pts, r.cur_pts]) if len(r.ref_pts) else np.zeros((0, 4))
                points.append((sid, row.frame_index, pack_points(r.features), pack_points(matches),
                               np.asarray(r.inlier_mask, np.uint8).tobytes()))

            # A segment already running when recording starts is opened at frame 0.
            if r.segment_id is not None and r.segment_id not in open_segments and not any(
                    e.kind == "reference_set" and e.segment_id == r.segment_id for e in row.events):
                conn.execute("INSERT OR IGNORE INTO segments VALUES (?,?,?,?,NULL,NULL)",
                             (sid, r.segment_id, row.frame_index, "before_recording"))
                open_segments[r.segment_id] = row.frame_index

            for e in row.events:
                events.append((sid, row.frame_index, row.t, e.kind, e.segment_id, e.from_state,
                               e.to_state, json.dumps(e.detail)))
                if e.kind == "reference_set":
                    conn.execute("INSERT OR IGNORE INTO segments VALUES (?,?,?,?,NULL,NULL)",
                                 (sid, e.segment_id, row.frame_index, e.detail.get("reason", "")))
                    open_segments[e.segment_id] = row.frame_index
                elif e.kind == "reference_reset" and e.segment_id is not None:
                    if e.segment_id not in open_segments:
                        conn.execute("INSERT OR IGNORE INTO segments VALUES (?,?,?,?,NULL,NULL)",
                                     (sid, e.segment_id, row.frame_index, "before_recording"))
                    conn.execute("UPDATE segments SET end_frame=?, end_reason=? "
                                 "WHERE session_id=? AND segment_id=?",
                                 (row.frame_index, e.detail.get("reason", ""), sid, e.segment_id))
                    open_segments.pop(e.segment_id, None)

        conn.executemany(_INSERT_FRAME, frames)
        if points:
            conn.executemany("INSERT INTO frame_points VALUES (?,?,?,?,?)", points)
        if events:
            conn.executemany(
                "INSERT INTO events (session_id, frame_index, t, kind, segment_id, from_state, "
                "to_state, detail_json) VALUES (?,?,?,?,?,?,?,?)", events)
        conn.commit()
        return batch[-1].frame_index


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------

@dataclass
class SessionData:
    meta: dict
    frames: list[dict]
    events: list[dict]
    segments: list[dict]
    video_path: Path | None
    warnings: list[str]

    def frame_position(self, frame_index: int) -> int | None:
        """Position in ``frames`` of a given frame_index (rows may have gaps)."""
        lo, hi = 0, len(self.frames) - 1
        while lo <= hi:
            mid = (lo + hi) // 2
            fi = self.frames[mid]["frame_index"]
            if fi == frame_index:
                return mid
            if fi < frame_index:
                lo = mid + 1
            else:
                hi = mid - 1
        return None


class SessionStore:
    """Read-only access to a sessions database."""

    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        if not self.db_path.is_file():
            raise FileNotFoundError(f"No session database at {self.db_path}")
        self.conn = connect(self.db_path, readonly=True)

    def close(self) -> None:
        self.conn.close()

    def list_sessions(self) -> list[dict]:
        rows = self.conn.execute(
            "SELECT s.*, (SELECT COUNT(*) FROM frames f WHERE f.session_id = s.id) AS rows_stored "
            "FROM sessions s ORDER BY created_utc DESC").fetchall()
        return [dict(r) for r in rows]

    def load(self, session_id: str) -> SessionData:
        meta = self.conn.execute("SELECT * FROM sessions WHERE id=?", (session_id,)).fetchone()
        if meta is None:
            raise KeyError(f"Session {session_id} is not in {self.db_path.name}")
        meta = dict(meta)
        frames = [dict(r) for r in self.conn.execute(
            "SELECT * FROM frames WHERE session_id=? ORDER BY frame_index", (session_id,))]
        events = [dict(r) for r in self.conn.execute(
            "SELECT * FROM events WHERE session_id=? ORDER BY frame_index, id", (session_id,))]
        for e in events:
            e["detail"] = json.loads(e.pop("detail_json") or "{}")
        segments = [dict(r) for r in self.conn.execute(
            "SELECT * FROM segments WHERE session_id=? ORDER BY segment_id", (session_id,))]
        confirmed = {r[0] for r in self.conn.execute(
            "SELECT DISTINCT segment_id FROM frames WHERE session_id=? AND state='TRACKING'",
            (session_id,))}
        for s in segments:
            s["confirmed"] = s["segment_id"] in confirmed

        warnings = []
        if meta["status"] == "recording":
            warnings.append("Session is still marked as recording: either it is in progress or it did not close cleanly, in which case it ends at the last saved batch.")
        elif meta["status"] == "failed":
            warnings.append(f"Recording failed: {meta.get('status_detail') or 'unknown error'}.")
        if meta.get("video_dropped"):
            warnings.append(f"{meta['video_dropped']} frames have measurements but no video image.")
        if meta.get("rows_dropped"):
            warnings.append(f"{meta['rows_dropped']} frames were not stored (database fell behind).")
        if not frames:
            warnings.append("No frames were stored for this session.")

        video_path = None
        if meta.get("video_file"):
            candidate = self.db_path.parent / meta["video_file"]
            if candidate.is_file():
                video_path = candidate
            else:
                warnings.append(f"Video file {meta['video_file']} is missing; measurements only.")
        return SessionData(meta, frames, events, segments, video_path, warnings)

    def load_points(self, session_id: str, frame_index: int):
        row = self.conn.execute(
            "SELECT features, matches, inliers FROM frame_points WHERE session_id=? AND frame_index=?",
            (session_id, frame_index)).fetchone()
        if row is None:
            return None
        matches = unpack_points(row["matches"], 4)
        inliers = np.frombuffer(row["inliers"] or b"", np.uint8).astype(bool)
        return unpack_points(row["features"], 2), matches[:, :2], matches[:, 2:], inliers
