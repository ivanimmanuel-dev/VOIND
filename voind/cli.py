"""Command-line entry points.

    python -m voind                       launch the desktop app
    python -m voind prepare-gif GIF       cut an animated GIF out of its background for the effect
    python -m voind surface-demo [OUT]    write a synthetic clip of a poster on a wall to practise on
    python -m voind track VIDEO           pin the effect to a surface in a video file, headlessly
    python -m voind demo [OUT]            write the synthetic clip for the diagnostics view
    python -m voind process VIDEO         process a file headlessly and record a session
    python -m voind sessions              list recorded sessions
    python -m voind report [SESSION]      write an HTML report (latest session by default)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

DEFAULT_DB = Path("sessions") / "voind.db"
ASSETS = Path("assets") / "local"


def _slug(name: str) -> str:
    import re
    words = [w for w in re.findall(r"[a-z0-9]+", name.lower()) if w != "gif"]
    return "_".join(words) or "animation"


def cmd_prepare_gif(args) -> int:
    from .cutout import prepare
    gif = Path(args.gif)
    if not gif.is_file():
        print(f"GIF not found: {gif}", file=sys.stderr)
        return 2
    out = Path(args.out) if args.out else ASSETS / _slug(gif.stem)

    def progress(i, n):
        if i == n or i % 20 == 0:
            print(f"\r  cutting frame {i}/{n}", end="", flush=True)

    anim, report, paths = prepare(gif, out, progress=progress)
    print()
    for line in report.lines():
        print(f"  {line}")
    print(f"\nAnimation     {paths['animation']}")
    print(f"Preview       {paths['preview']}")
    print(f"Contact sheet {paths['sheet']}")
    print(f"Report        {paths['report']}")
    print("\nThe source GIF was only read. Open the app and choose a surface to see it in place.")
    return 0


def cmd_surface_demo(args) -> int:
    import json
    from .scene import SurfaceScene
    scene = SurfaceScene(args.width, args.height)
    path = scene.write(args.out)
    corners = scene.frame(args.select_frame).quad.round(1).tolist()
    side = Path(path).with_suffix(".json")
    side.write_text(json.dumps({"select_frame": args.select_frame, "corners": corners}, indent=2), encoding="utf-8")
    print(f"Wrote {path} ({scene.n_frames} frames, {scene.duration:.0f} s)")
    print(f"Poster corners at frame {args.select_frame}: {side}")
    return 0


def cmd_track(args) -> int:
    import json
    import cv2
    import numpy as np
    from .capture import SourceError, VideoSource, processing_size
    from .clip import ClipRecorder
    from .compositor import Fader, Sprite, placement, render, alignment_grid
    from .cutout import Animation
    from .surface import SurfaceTracker, TargetError, build_target, check_corners
    from .surface_worker import OUTPUT_MAX_WIDTH, PROC_MAX_WIDTH, proc_gray

    try:
        src = VideoSource.open_file(args.video)
    except SourceError as exc:
        print(exc, file=sys.stderr)
        return 2
    info = src.info
    fps = info.fps or 30.0
    out_size = processing_size(info.width, info.height, OUTPUT_MAX_WIDTH)
    proc_size = processing_size(*out_size, PROC_MAX_WIDTH)
    if args.corners:
        vals = [float(v) for v in args.corners.replace(";", ",").split(",")]
        corners, frame_no = np.array(vals, np.float32).reshape(-1, 2), args.frame
    else:
        side = Path(args.video).with_suffix(".json")
        if not side.is_file():
            print("Give the surface corners with --corners x1,y1,x2,y2,x3,y3,x4,y4 (source pixels).", file=sys.stderr)
            return 2
        meta = json.loads(side.read_text(encoding="utf-8"))
        corners, frame_no = np.array(meta["corners"], np.float32), meta["select_frame"]
    k = proc_size[0] / info.width
    check = check_corners(corners * k, proc_size)
    if not check.ok:
        print(f"Those corners won't work: {check.reason}.", file=sys.stderr)
        return 2

    if args.effect == "grid":
        sprite = Sprite.from_animation(alignment_grid(), shadow=0)
    else:
        path = Path(args.animation) if args.animation else _first_animation()
        if path is None:
            print("No prepared animation found; using the alignment grid. Run prepare-gif first for the real thing.")
            sprite = Sprite.from_animation(alignment_grid(), shadow=0)
        else:
            sprite = Sprite.from_animation(Animation.load(path))
    grid = sprite.name == "alignment grid"

    out_path = Path(args.out) if args.out else Path("recordings") / f"{Path(args.video).stem}-with-effect.mp4"
    rec = ClipRecorder(out_path, fps, out_size, max_queue=4096)
    rec.start()
    tracker, target, fader = None, None, Fader()
    counts: dict[str, int] = {}
    last_t = None
    pose = None
    try:
        while True:
            frame, idx, pos_ms = src.read()
            if frame is None:
                break
            out = frame if frame.shape[1::-1] == out_size else cv2.resize(frame, out_size, interpolation=cv2.INTER_AREA)
            gray = proc_gray(out, proc_size)
            t = idx / fps
            dt = 0.0 if last_t is None else t - last_t
            last_t = t
            if idx == frame_no:
                try:
                    target = build_target(gray, check.quad)
                except TargetError as exc:
                    print(exc, file=sys.stderr)
                    return 2
                tracker = SurfaceTracker(target, image_size=proc_size)
                t0 = t
            composed = out
            if tracker is not None:
                res = tracker.process(gray)
                counts[res.label] = counts.get(res.label, 0) + 1
                if res.visible:
                    S = np.diag([out_size[0] / proc_size[0]] * 2 + [1.0])
                    pose = (S @ res.H, res.quad * out_size[0] / proc_size[0])
                a = fader.update(res.visible or (res.state == "TRACKING" and pose is not None), dt)
                if a > 0 and pose is not None:
                    A = placement(sprite.size, target.surface_size, fill=grid)
                    composed = out.copy()
                    render(composed, sprite.frame_at(t - t0), pose[0] @ target.to_ref @ A, pose[1], a)
                elif a <= 0:
                    pose = None
            rec.submit(composed, t)
    finally:
        src.release()
        stats = rec.stop()
    print(f"Wrote {stats.path} ({stats.written} frames, {stats.seconds:.1f} s)")
    for label, n in counts.items():
        print(f"  {label:18s} {n} frames")
    return 0


def _first_animation():
    found = sorted(ASSETS.glob("*/animation.npz"))
    return found[0] if found else None


def cmd_demo(args) -> int:
    from .demo import write_demo_video
    path = write_demo_video(args.out)
    print(f"Wrote synthetic demo clip: {path}")
    return 0


def cmd_process(args) -> int:
    from .calibration import Calibration, CalibrationError
    from .capture import SourceError, VideoSource, processing_size, resize_for_processing
    from .config import ProcessingSettings
    from .storage import RecordingError, SessionInfo, SessionRecorder
    from .tracker import Tracker

    settings = ProcessingSettings(max_width=args.max_width, realtime_files=False)
    settings.tracker.geometry_model = args.model
    try:
        src = VideoSource.open_file(args.video)
    except SourceError as exc:
        print(exc, file=sys.stderr)
        return 2
    info = src.info
    size = processing_size(info.width, info.height, settings.max_width)

    calib = None
    if args.calibration:
        try:
            calib = Calibration.load(args.calibration).for_resolution(*size)
        except CalibrationError as exc:
            print(f"Calibration not applied: {exc}", file=sys.stderr)
            return 2

    tracker = Tracker(settings.tracker, calib)
    rec = None
    if not args.no_record:
        rec = SessionRecorder(Path(args.db), SessionInfo(
            info.to_dict(), size, settings.to_dict(), calib.to_dict() if calib else None),
            info.fps, store_points=settings.store_overlay_points,
            video_queue=100000, row_queue=100000)  # offline: never drop, memory is the limit
        try:
            rec.start()
        except RecordingError as exc:
            print(exc, file=sys.stderr)
            return 2

    fps = info.fps or 30.0
    counts: dict[str, int] = {}
    try:
        while True:
            frame, idx, pos = src.read()
            if frame is None:
                break
            small = resize_for_processing(frame, size)
            res = tracker.process(small, t_capture=idx / fps, source_frame_index=idx, source_pos_ms=pos)
            counts[res.state] = counts.get(res.state, 0) + 1
            for e in res.events:
                if e.kind in ("tracking_lost", "recovered", "reference_set", "reference_reset"):
                    print(f"  frame {idx:5d}  {e.kind:<16} segment {e.segment_id}  {e.detail.get('reason', '')}")
            if rec:
                rec.submit(res, small)
    finally:
        src.release()
        stats = rec.stop() if rec else None

    total = sum(counts.values())
    print(f"Processed {total} frames from {Path(args.video).name} at {size[0]}x{size[1]}")
    for state, n in sorted(counts.items(), key=lambda kv: -kv[1]):
        print(f"  {state:<13} {n:5d}  ({100.0 * n / max(total, 1):.0f}%)")
    if rec:
        print(f"Session {rec.session_id} -> {Path(args.db).resolve()}")
        if stats.error:
            print(f"Recording error: {stats.error}", file=sys.stderr)
            return 1
    return 0


def cmd_sessions(args) -> int:
    from .storage import SessionStore
    try:
        store = SessionStore(args.db)
    except FileNotFoundError as exc:
        print(exc, file=sys.stderr)
        return 1
    for s in store.list_sessions():
        print(f"{s['id']}  {s['created_utc']}  {s['status']:<9}  {s['rows_stored']:6d} frames  "
              f"{s['source_kind']}: {Path(s['source_name']).name}")
    store.close()
    return 0


def cmd_report(args) -> int:
    from .report import build_report
    try:
        path = build_report(args.db, args.session, args.out)
    except (FileNotFoundError, KeyError) as exc:
        print(exc, file=sys.stderr)
        return 1
    print(f"Report written to {path}")
    if args.open:
        import webbrowser
        webbrowser.open(path.resolve().as_uri())
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="voind", description="Pin animations to real-world surfaces, and diagnose tracking")
    sub = parser.add_subparsers(dest="command")

    p = sub.add_parser("prepare-gif", help="cut an animated GIF out of its background for the effect")
    p.add_argument("gif")
    p.add_argument("--out", help="output folder (default: assets/local/<gif name>)")
    p.set_defaults(func=cmd_prepare_gif)

    p = sub.add_parser("surface-demo", help="write a synthetic clip of a poster on a wall")
    p.add_argument("out", nargs="?", default="samples/voind_surface_demo.avi")
    p.add_argument("--width", type=int, default=960)
    p.add_argument("--height", type=int, default=540)
    p.add_argument("--select-frame", type=int, default=30)
    p.set_defaults(func=cmd_surface_demo)

    p = sub.add_parser("track", help="pin the effect to a surface in a video file and save the result")
    p.add_argument("video")
    p.add_argument("--corners", help="x1,y1,...,x4,y4 in source pixels (default: read VIDEO.json)")
    p.add_argument("--frame", type=int, default=0, help="frame the corners refer to")
    p.add_argument("--effect", choices=("animation", "grid"), default="animation")
    p.add_argument("--animation", help="animation.npz to use (default: the first one in assets/local)")
    p.add_argument("--out")
    p.set_defaults(func=cmd_track)

    p = sub.add_parser("demo", help="write the synthetic clip for the diagnostics view")
    p.add_argument("out", nargs="?", default="samples/voind_demo.avi")
    p.set_defaults(func=cmd_demo)

    p = sub.add_parser("process", help="process a video file and record a session")
    p.add_argument("video")
    p.add_argument("--db", default=str(DEFAULT_DB))
    p.add_argument("--max-width", type=int, default=640)
    p.add_argument("--model", choices=("fundamental", "homography"), default="fundamental")
    p.add_argument("--calibration")
    p.add_argument("--no-record", action="store_true")
    p.set_defaults(func=cmd_process)

    p = sub.add_parser("sessions", help="list recorded sessions")
    p.add_argument("--db", default=str(DEFAULT_DB))
    p.set_defaults(func=cmd_sessions)

    p = sub.add_parser("report", help="write an HTML report for a session")
    p.add_argument("session", nargs="?", help="session id (default: most recent)")
    p.add_argument("--db", default=str(DEFAULT_DB))
    p.add_argument("--out")
    p.add_argument("--open", action="store_true", help="open the report in the browser")
    p.set_defaults(func=cmd_report)

    args = parser.parse_args(argv)
    if args.command is None:
        from .ui import run_app
        run_app()
        return 0
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
