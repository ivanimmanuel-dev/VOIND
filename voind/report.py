"""Single-file HTML report for a recorded session.

The report is self-contained: thumbnails are embedded as JPEG data, so the
file can be opened anywhere or attached to an issue. Everything in it comes
from the recorded session; explanations are interpretations of those
recordings, labelled as such.
"""

from __future__ import annotations

import base64
import html
import json
from pathlib import Path
from statistics import median

import cv2

from . import __version__
from .diagnosis import baseline_from, explain_interval
from .overlay import OverlayFlags, draw
from .replay import SidecarVideo, incidents, state_intervals
from .storage import SessionStore

STATE_COLOUR = {"TRACKING": "#30d158", "DEGRADED": "#ff9f0a", "RECOVERING": "#ff9f0a",
                "LOST": "#ff453a", "INITIALIZING": "#636366"}
MAX_INCIDENTS = 30


def _esc(x) -> str:
    return html.escape(str(x))


def _thumb(store: SessionStore, video: SidecarVideo | None, meta: dict, row: dict, width: int = 360) -> str | None:
    if video is None or row.get("video_frame_index") is None:
        return None
    img = video.read(row["video_frame_index"])
    if img is None:
        return None
    pts = store.load_points(meta["id"], row["frame_index"])
    if pts is not None:
        img = draw(img, OverlayFlags(features=False), *pts)
    h = int(img.shape[0] * width / img.shape[1])
    img = cv2.resize(img, (width, h), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 82])
    return base64.b64encode(buf.tobytes()).decode("ascii") if ok else None


def _timeline_svg(frames: list[dict], incs, width: int = 1000, height: int = 96) -> str:
    n = len(frames)
    if n == 0:
        return ""
    band_y, band_h, top, plot_h = 70, 14, 8, 52
    x = lambda i: i / n * width  # noqa: E731
    parts = [f'<svg viewBox="0 0 {width} {height}" preserveAspectRatio="none" class="tl">']
    i = 0
    while i < n:
        j = i
        while j + 1 < n and frames[j + 1]["state"] == frames[i]["state"]:
            j += 1
        parts.append(f'<rect x="{x(i):.2f}" y="{band_y}" width="{max(x(j + 1) - x(i), 0.6):.2f}" '
                     f'height="{band_h}" fill="{STATE_COLOUR.get(frames[i]["state"], "#636366")}"/>')
        i = j + 1
    pts, paths = [], []
    for k, f in enumerate(frames):
        r = f["inlier_ratio"]
        if r is None:
            if len(pts) > 1:
                paths.append(pts)
            pts = []
            continue
        pts.append(f"{x(k + 0.5):.1f},{top + (1 - r) * plot_h:.1f}")
    if len(pts) > 1:
        paths.append(pts)
    for p in paths:
        parts.append(f'<polyline points="{" ".join(p)}" fill="none" stroke="#64d2ff" stroke-width="1.4" '
                     f'vector-effect="non-scaling-stroke"/>')
    for k, inc in enumerate(incs, 1):
        cx = x(inc.onset)
        parts.append(f'<line x1="{cx:.1f}" x2="{cx:.1f}" y1="{top}" y2="{band_y + band_h}" '
                     f'stroke="rgba(255,255,255,.35)" stroke-dasharray="2 3" vector-effect="non-scaling-stroke"/>')
    parts.append("</svg>")
    labels = "".join(
        f'<span class="tag" style="left:{inc.onset / n * 100:.2f}%">{k}</span>' for k, inc in enumerate(incs, 1))
    return f'<div class="tlwrap">{"".join(parts)}<div class="tags">{labels}</div></div>'


def build_report(db_path: str | Path, session_id: str | None = None, out_path: str | Path | None = None) -> Path:
    store = SessionStore(db_path)
    try:
        if session_id is None:
            sessions = store.list_sessions()
            if not sessions:
                raise KeyError("The database holds no sessions.")
            session_id = sessions[0]["id"]
        data = store.load(session_id)
        video = None
        if data.video_path is not None:
            try:
                video = SidecarVideo(data.video_path)
            except OSError:
                video = None
        out = Path(out_path) if out_path else Path(db_path).parent / f"{session_id}-report.html"
        out.write_text(_render(store, video, data), encoding="utf-8")
        if video:
            video.release()
        return out
    finally:
        store.close()


def _render(store, video, data) -> str:
    meta, frames = data.meta, data.frames
    n = len(frames)
    base = baseline_from(frames)
    incs = incidents(frames)
    duration = (frames[-1]["t"] - frames[0]["t"]) if n > 1 else 0.0
    share = {s: sum(f["state"] == s for f in frames) / n if n else 0
             for s in ("TRACKING", "DEGRADED", "RECOVERING", "LOST", "INITIALIZING")}
    losses = [i for i in incs if i.worst == "LOST"]
    tracking = [f for f in frames if f["state"] == "TRACKING"]
    med = lambda k, rows=tracking: median([r[k] for r in rows if r[k] is not None]) if any(  # noqa: E731
        r[k] is not None for r in rows) else None
    fps_vals = [f["proc_fps"] for f in frames if f["proc_fps"]]
    lost_runs = state_intervals(frames, ("LOST",))
    longest_loss = max((frames[min(r.end + 1, n - 1)]["t"] - r.t_start for r in lost_runs), default=0.0)

    def tile(label, value, sub="", colour=None):
        style = f' style="color:{colour}"' if colour else ""
        return (f'<div class="tile"><div class="tl-label">{_esc(label)}</div>'
                f'<div class="tl-value"{style}>{value}</div><div class="tl-sub">{_esc(sub)}</div></div>')

    tiles = "".join([
        tile("Tracked", f"{share['TRACKING'] * 100:.0f}%", f"of {n} frames", "#30d158"),
        tile("Struggling", f"{(share['DEGRADED'] + share['RECOVERING']) * 100:.0f}%", "degraded or recovering",
             "#ff9f0a"),
        tile("Lost", f"{share['LOST'] * 100:.0f}%", f"{len(losses)} time{'s' if len(losses) != 1 else ''}",
             "#ff453a"),
        tile("Longest loss", f"{longest_loss:.2f} s", "in the lost state"),
        tile("Typical inliers", f"{med('n_inliers') or 0:.0f}", "median while tracking"),
        tile("Pipeline", f"{med('proc_ms', frames) or 0:.1f} ms",
             f"{median(fps_vals):.1f} fps processed" if fps_vals else "per frame"),
    ])

    cards = []
    for k, inc in enumerate(incs[:MAX_INCIDENTS], 1):
        d = explain_interval(frames[max(0, inc.start - 10):inc.start], frames[inc.start:inc.end + 1], base)
        before = frames[max(0, inc.start - 5)]
        worst = frames[inc.onset]
        after = frames[min(n - 1, inc.end + 1)]
        shots = []
        for label, row in (("Before", before), (inc.worst.title(), worst), ("After", after)):
            b64 = _thumb(store, video, meta, row)
            img = (f'<img src="data:image/jpeg;base64,{b64}" alt="">' if b64
                   else '<div class="noimg">no image</div>')
            shots.append(f'<figure>{img}<figcaption><b>{_esc(label)}</b> · {row["t"]:.2f} s · '
                         f'<span style="color:{STATE_COLOUR.get(row["state"])}">{_esc(row["state"].title())}</span>'
                         f'</figcaption></figure>')
        evidence = "".join(f"<li><b>{_esc(f.title)}</b> — {_esc(f.evidence)}</li>" for f in d.findings[:3])
        rows = [("Features", worst["n_features"], before["n_features"]),
                ("Matches", worst["n_filtered"], before["n_filtered"]),
                ("Inliers", worst["n_inliers"], before["n_inliers"]),
                ("Sharpness", worst["sharpness"], before["sharpness"]),
                ("Brightness", worst["brightness"], before["brightness"])]
        fmt = lambda v: "—" if v is None else (f"{v:.0f}" if isinstance(v, (int, float)) else _esc(v))  # noqa: E731
        table = "".join(f"<tr><td>{a}</td><td>{fmt(c)}</td><td>{fmt(b)}</td></tr>" for a, b, c in rows)
        colour = STATE_COLOUR[inc.worst]
        cards.append(f'''
<section class="card incident">
  <header>
    <span class="num" style="background:{colour}">{k}</span>
    <div><h3>{_esc(d.headline)} <span class="muted">at {inc.t_start:.2f} s</span></h3>
    <p class="why">{_esc(d.detail)}</p></div>
    <span class="pill" style="color:{colour};border-color:{colour}">{inc.duration:.2f} s · {inc.end - inc.start + 1} frames</span>
  </header>
  <div class="shots">{"".join(shots)}</div>
  <div class="facts">
    <ul class="evidence">{evidence or "<li>No single measurement stood out.</li>"}</ul>
    <table><tr><th></th><th>Before</th><th>{_esc(inc.worst.title())}</th></tr>{table}</table>
  </div>
</section>''')
    if len(incs) > MAX_INCIDENTS:
        cards.append(f'<p class="muted">{len(incs) - MAX_INCIDENTS} more incidents are in the session but '
                     f'not shown here.</p>')
    if not incs:
        cards.append('<section class="card"><h3>No incidents</h3><p class="why">Tracking never degraded '
                     'during this recording.</p></section>')

    warnings = "".join(f'<div class="warn">{_esc(w)}</div>' for w in data.warnings)
    settings = json.dumps(json.loads(meta["settings_json"]), indent=2)
    source = Path(meta["source_name"]).name if meta["source_kind"] == "file" else f"camera {meta['source_name']}"
    return TEMPLATE.format(
        title=_esc(f"VOIND session {meta['id']}"),
        sid=_esc(meta["id"]),
        source=_esc(source),
        when=_esc(meta["created_utc"][:16].replace("T", " ") + " UTC"),
        size=f"{meta['proc_width']}×{meta['proc_height']}",
        duration=f"{duration:.1f} s",
        tiles=tiles,
        timeline=_timeline_svg(frames, incs[:MAX_INCIDENTS]),
        incidents="".join(cards),
        warnings=warnings,
        settings=_esc(settings),
        version=__version__,
        calib="calibrated" if meta.get("calibration_json") else "uncalibrated",
    )


TEMPLATE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
:root {{ color-scheme: dark; --bg:#0f1012; --card:#1c1c1f; --line:#2c2c30; --text:#f2f2f7; --muted:#8e8e93; }}
* {{ box-sizing: border-box; }}
body {{ margin:0; background:var(--bg); color:var(--text);
  font: 15px/1.5 "Segoe UI Variable Text", "Segoe UI", -apple-system, system-ui, sans-serif; }}
main {{ max-width: 1120px; margin: 0 auto; padding: 48px 28px 80px; }}
.eyebrow {{ color: var(--muted); font-size: 12px; letter-spacing: .12em; text-transform: uppercase; }}
h1 {{ font: 600 34px/1.15 "Segoe UI Variable Display", "Segoe UI", system-ui; margin: 6px 0 8px; letter-spacing: -.01em; }}
h2 {{ font: 600 20px/1.3 "Segoe UI Variable Display", "Segoe UI", system-ui; margin: 40px 0 14px; }}
h3 {{ font: 600 17px/1.3 "Segoe UI Variable Display", "Segoe UI", system-ui; margin: 0; }}
.meta {{ color: var(--muted); display:flex; flex-wrap:wrap; gap: 6px 18px; }}
.muted {{ color: var(--muted); font-weight: 400; }}
.tiles {{ display:grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 12px; margin-top: 28px; }}
.tile, .card {{ background: var(--card); border: 1px solid var(--line); border-radius: 16px; }}
.tile {{ padding: 16px 18px; }}
.tl-label {{ color: var(--muted); font-size: 12px; }}
.tl-value {{ font: 600 28px/1.2 "Segoe UI Variable Display", "Segoe UI", system-ui; margin-top: 4px; }}
.tl-sub {{ color: var(--muted); font-size: 12px; }}
.card {{ padding: 20px 22px; margin-bottom: 14px; }}
.tlwrap {{ position: relative; background: var(--card); border:1px solid var(--line); border-radius: 16px; padding: 18px 18px 30px; }}
.tl {{ width: 100%; height: 96px; display:block; }}
.tags {{ position:absolute; left:18px; right:18px; bottom:8px; height:18px; }}
.tag {{ position:absolute; transform: translateX(-50%); font-size: 11px; color: var(--muted); }}
.legend {{ display:flex; gap: 16px; color: var(--muted); font-size: 12px; margin-top: 10px; flex-wrap: wrap; }}
.legend i {{ display:inline-block; width:9px; height:9px; border-radius: 3px; margin-right: 6px; vertical-align: 0; }}
.incident header {{ display:flex; gap: 14px; align-items:flex-start; }}
.incident header > div {{ flex: 1; }}
.num {{ flex: none; width: 28px; height: 28px; border-radius: 9px; display:grid; place-items:center;
  color:#000; font-weight:700; font-size: 13px; }}
.why {{ margin: 4px 0 0; color: #d1d1d6; }}
.pill {{ flex:none; border:1px solid; border-radius: 999px; padding: 3px 11px; font-size: 12px; white-space:nowrap; }}
.shots {{ display:grid; grid-template-columns: repeat(3, 1fr); gap: 10px; margin: 18px 0 14px; }}
figure {{ margin:0; }}
figure img, .noimg {{ width:100%; border-radius: 10px; display:block; background:#000; aspect-ratio: 16/9; object-fit: cover; }}
.noimg {{ display:grid; place-items:center; color: var(--muted); font-size: 12px; }}
figcaption {{ font-size: 12px; color: var(--muted); margin-top: 6px; }}
figcaption b {{ color: var(--text); font-weight: 600; }}
.facts {{ display:grid; grid-template-columns: 1.4fr 1fr; gap: 18px; align-items:start; }}
.evidence {{ margin:0; padding-left: 18px; color:#d1d1d6; }}
.evidence li {{ margin: 2px 0; }}
table {{ border-collapse: collapse; width: 100%; font-size: 13px; }}
td, th {{ padding: 5px 8px; text-align: right; border-bottom: 1px solid var(--line); font-variant-numeric: tabular-nums; }}
td:first-child, th:first-child {{ text-align:left; color: var(--muted); }}
th {{ color: var(--muted); font-weight: 500; }}
.warn {{ background: rgba(255,159,10,.12); border: 1px solid rgba(255,159,10,.4); color: #ffd60a;
  border-radius: 12px; padding: 10px 14px; margin-top: 16px; font-size: 14px; }}
details {{ margin-top: 40px; color: var(--muted); }}
pre {{ background: var(--card); border:1px solid var(--line); border-radius: 12px; padding: 14px; overflow:auto; font-size: 12px; }}
footer {{ margin-top: 40px; color: var(--muted); font-size: 12px; }}
@media (max-width: 760px) {{ .shots {{ grid-template-columns: 1fr; }} .facts {{ grid-template-columns: 1fr; }} }}
</style></head>
<body><main>
<div class="eyebrow">VOIND session report</div>
<h1>{source}</h1>
<div class="meta"><span>{when}</span><span>{duration}</span><span>{size}</span><span>{calib}</span><span>session {sid}</span></div>
{warnings}
<div class="tiles">{tiles}</div>

<h2>Timeline</h2>
{timeline}
<div class="legend"><span><i style="background:#30d158"></i>tracking</span><span><i style="background:#ff9f0a"></i>struggling / recovering</span><span><i style="background:#ff453a"></i>lost</span><span><i style="background:#636366"></i>starting</span><span><i style="background:#64d2ff;height:2px;border-radius:0"></i>inlier ratio</span></div>

<h2>Incidents</h2>
{incidents}

<p class="muted">Explanations read the recorded measurements together and compare them with this session's healthy frames. They point at the most likely cause; the numbers beside them are the evidence.</p>

<details><summary>Settings used for this session</summary><pre>{settings}</pre></details>
<footer>Generated by VOIND {version}</footer>
</main></body></html>
"""
