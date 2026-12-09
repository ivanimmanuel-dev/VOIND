"""Plain-language explanations of tracking trouble.

The tracker reports numbers; this module reads them together and says what
they most plausibly mean. Each explanation names its evidence, so you can check
the reasoning against the panel, and none relies on a single reading: blur is
called blur only when sharpness has fallen *relative to this session's own
healthy frames*, because absolute sharpness depends on the scene.

The same rules serve the live view, replay and the session report. In replay
and reports they interpret recorded measurements; they never alter them.
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
from statistics import median

MIN_BASELINE = 10  # healthy frames needed before relative comparisons are made


@dataclass
class Finding:
    key: str
    title: str      # short, e.g. "Image is blurred"
    cause: str      # what usually produces it
    evidence: str   # the numbers behind it


@dataclass
class Diagnosis:
    level: str                      # ok | info | warn | bad
    headline: str
    detail: str
    findings: list[Finding] = field(default_factory=list)

    @property
    def primary(self) -> Finding | None:
        return self.findings[0] if self.findings else None


def _get(row, key):
    return row.get(key) if isinstance(row, dict) else getattr(row, key, None)


def _pct_drop(now: float, normal: float) -> int:
    return int(round(100 * (1 - now / normal))) if normal else 0


def baseline_from(rows) -> dict | None:
    """Typical values from healthy frames: tracking state, good quality."""
    healthy = [r for r in rows if _get(r, "state") == "TRACKING" and _get(r, "quality") == "good"]
    if len(healthy) < MIN_BASELINE:
        return None
    out = {}
    for key in ("n_features", "n_filtered", "n_inliers", "sharpness", "brightness", "contrast"):
        vals = [_get(r, key) for r in healthy if _get(r, key) is not None]
        out[key] = median(vals) if vals else None
    return out


def find_causes(row, base: dict | None) -> list[Finding]:
    b, c, s = _get(row, "brightness"), _get(row, "contrast"), _get(row, "sharpness")
    f = _get(row, "n_features") or 0
    m, r = _get(row, "n_filtered"), _get(row, "inlier_ratio")
    out: list[Finding] = []

    if b is None:
        return [Finding("no_image", "No usable image", "the source delivered an empty or unreadable frame",
                        "frame could not be read")]

    dark = b < 40 and c is not None and c < 15
    washed = b > 220 and c is not None and c < 20
    if dark:
        out.append(Finding("dark", "Very dark and flat", "usually a covered lens or very low light",
                           f"brightness {b:.0f}/255, contrast {c:.0f}"))
    elif washed:
        out.append(Finding("washed", "Washed out", "usually overexposure or a bright light in view",
                           f"brightness {b:.0f}/255, contrast {c:.0f}"))
    elif c is not None and c < 18:
        out.append(Finding("flat", "Very little texture", "usually a blank wall or plain surface",
                           f"contrast {c:.0f}, {f} features"))

    bs = base.get("sharpness") if base else None
    if s is not None and bs and s < 0.45 * bs and not dark and not washed:
        out.append(Finding("blur", "Image is blurred", "usually fast motion or lost focus",
                           f"sharpness down {_pct_drop(s, bs)}% from this session's normal"))

    bf, bm = (base.get("n_features"), base.get("n_filtered")) if base else (None, None)
    plenty = f >= (0.5 * bf if bf else 100)
    if m is not None and plenty and bm and m < 0.35 * bm and not any(x.key == "blur" for x in out):
        out.append(Finding("mismatch", "Features found but not matching",
                           "usually very fast movement or a big change of view",
                           f"{f} features, only {m} matched (normally about {bm:.0f})"))

    if m is not None and m >= 30 and r is not None and r < 0.5:
        out.append(Finding("inconsistent", "Matches disagree on the motion",
                           "usually moving objects in view or a repeating pattern",
                           f"only {r:.0%} of {m} matches fit one camera motion"))

    if not out and f < 60:
        out.append(Finding("few", "Too few features", "the view lacks distinct detail",
                           f"{f} features detected"))
    return out


def explain(row, base: dict | None = None) -> Diagnosis:
    state = _get(row, "state")
    quality = _get(row, "quality")
    causes = find_causes(row, base) if (state != "TRACKING" or quality != "good") else []
    lead = causes[0] if causes else None
    because = f"{lead.title}: {lead.cause}." if lead else ""

    if state == "TRACKING" and quality == "good":
        if _get(row, "motion_evidence") == "insufficient":
            return Diagnosis("ok", "Tracking well", "The camera is still, so there is no motion to measure yet.")
        disp = _get(row, "median_disp_px")
        n = _get(row, "n_inliers")
        moved = f" Points moved {disp:.1f} px." if disp is not None else ""
        return Diagnosis("ok", "Tracking well", f"{n} matches agree on a single camera motion.{moved}")
    if state == "TRACKING":
        return Diagnosis("info", "Tracking, one shaky frame",
                         because or "This frame had thin support; the state holds until it persists.", causes)
    if state == "INITIALIZING":
        if (_get(row, "n_features") or 0) < 60:
            return Diagnosis("info", "Getting started",
                             because or "Point the camera at something with more detail.", causes)
        return Diagnosis("info", "Getting started", "Confirming a reference over the next few frames.")
    if state == "DEGRADED":
        return Diagnosis("warn", "Tracking is struggling",
                         because or "Fewer matches are holding up than usual.", causes)
    if state == "RECOVERING":
        return Diagnosis("warn", "Recovering",
                         "Found a fresh reference after losing track. Confirming it over the next few frames.",
                         causes)
    if state == "LOST":
        return Diagnosis("bad", "Tracking lost",
                         because or "The reference was discarded. Waiting for a frame with enough detail.",
                         causes)
    return Diagnosis("info", str(state).title(), because, causes)


def explain_interval(rows_before, rows_in, base: dict | None) -> Diagnosis:
    """Summarise why a problem interval happened.

    The onset matters most: lost frames have no matches to compare, so the
    frames just before and at the start of the interval carry the evidence.
    """
    window = list(rows_before)[-10:] + list(rows_in)
    tally: Counter = Counter()
    examples: dict[str, Finding] = {}
    for row in window:
        for finding in find_causes(row, base)[:1]:
            tally[finding.key] += 1
            examples.setdefault(finding.key, finding)
    order = {"RECOVERING": 1, "DEGRADED": 2, "LOST": 3}
    state = max((_get(r, "state") for r in rows_in), key=lambda s: order.get(s, 0)) if rows_in else "?"
    level = "bad" if state == "LOST" else "warn"
    headline = {"LOST": "Tracking lost", "DEGRADED": "Tracking struggled",
                "RECOVERING": "Recovering"}.get(state, str(state).title())
    if not tally:
        return Diagnosis(level, headline, "No single measurement stands out; support thinned gradually.")
    ranked = [examples[k] for k, _ in tally.most_common()]
    lead = ranked[0]
    return Diagnosis(level, headline, f"{lead.title}: {lead.cause}.", ranked)


class LiveDiagnoser:
    """Keeps a rolling baseline of healthy frames for live explanations."""

    def __init__(self, window: int = 150):
        self._rows: deque = deque(maxlen=window)
        self._base: dict | None = None
        self._since = 0

    def reset(self) -> None:
        self._rows.clear()
        self._base = None

    def update(self, row) -> Diagnosis:
        if _get(row, "state") == "TRACKING" and _get(row, "quality") == "good":
            self._rows.append({k: _get(row, k) for k in (
                "state", "quality", "n_features", "n_filtered", "n_inliers",
                "sharpness", "brightness", "contrast")})
            self._since += 1
            if self._since >= 15 or self._base is None:
                self._base = baseline_from(self._rows)
                self._since = 0
        return explain(row, self._base)
