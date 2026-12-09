# Diagnostics, Replay and session reports

The Diagnostics page is VOIND's developer view. Where the Surface page follows one selected surface, Diagnostics follows the whole scene: it tracks ORB features from frame to frame, shows every measurement as it happens, and tells you in plain words when tracking breaks and why. *Image is blurred: sharpness down 96% from this session's normal.* *Very dark and flat: usually a covered lens.* Sessions can be recorded, replayed against the original footage and exported as a one-page report.

![Diagnostics: tracking lost during a blurred sweep, with the cause written on the frame](images/diagnostics.png)

It measures how well image features can be followed and whether their motion is geometrically consistent. With a calibration file it also reports the rotation between consecutive views and, when there is enough parallax, the *direction* of camera translation. It does not estimate distance, build a map or produce a trajectory: a monocular essential matrix fixes translation only up to scale, so per-frame directions are never summed into a path.

## Practice clip and command line

```powershell
.\.venv\Scripts\python -m voind demo samplesoind_demo.avi
```

A 12-second synthetic clip that walks through every state: a still camera, a slow pan, a heavily blurred diagonal sweep, a covered lens, and recovery over new ground. Open it from the Diagnostics page with **Open video**, press **Record**, let it play out, then open the session from **Replay**.

```powershell
.\.venv\Scripts\python -m voind process path	oideo.mp4
.\.venv\Scripts\python -m voind sessions
.\.venv\Scripts\python -m voind report --open
```

- `process` runs the same pipeline without a window, records a session (unless `--no-record`), and prints loss and recovery events as they happen. Options: `--db`, `--max-width`, `--model fundamental|homography`, `--calibration file.json`.
- `sessions` lists what has been recorded.
- `report [session]` writes the HTML report for a session (the most recent by default) next to the database; `--out` picks another path and `--open` shows it in your browser.

## The Diagnostics page

| Control | What it does |
|---|---|
| Camera **0 1 2 3** + **Open camera** | Opens that device. Indices are not probed in advance, so no camera turns on until you ask. |
| **Open video** | Processes a file, paced to its frame rate unless you turn that off in Settings. |
| Pause | Files only. `Space` |
| Stop | Releases the source and finishes any recording. |
| Reset | Drops the reference and starts a new segment, as if tracking had been lost. `R` |
| **Record** | Starts or stops a session recording. A red REC timer sits in the header while it runs. |

Only one page holds a camera or video at a time, so opening a source here closes the one on the Surface page, and the other way round.

The frame is outlined in the state colour. Whenever tracking is not healthy, a label at the top of the frame names the state and a card at the bottom says what is most likely wrong, with the reading that shows it. The inspector on the right carries the same explanation in full, then the numbers: matching, motion and image statistics as tiles with a short history line, and the View card, whose switches double as the colour legend (`O` toggles all overlays). The **Tracking quality** strip below the image plots the inlier ratio over the last 600 frames above a band of state colours.

## Replay

![Replay: the second problem of the demo session, explained and outlined on the timeline](images/replay.png)

Replay opens on your session library. Each row shows when it was recorded, how much of it tracked, and a bar of its states from start to finish, so the troubled sessions stand out before you open anything. **Open database** reads sessions from another file.

![Session library](images/library.png)

Inside a session:

- **Problems** lists every stretch where tracking struggled or was lost, each with its cause. Selecting one starts playback 15 frames before it, so you see the lead-up, and outlines it on the timeline. `[` and `]` (or the outer transport buttons) walk between problems.
- **Play** (`Space`), step frame by frame (`←` `→`), pick a speed from ¼× to 4×, and click or drag the timeline to seek.
- The inspector shows exactly what was recorded for the current frame, including any state change or reference reset that happened on it. Overlays are redrawn from the stored keypoints and correspondences, never recomputed. Rerunning the pipeline on the same footage makes a new session.
- **Export report** writes the session report and opens it in your browser.

## Settings

The **Diagnostics view** card holds the processing width, ORB feature budget, consistency model and real-time file playback; **Camera calibration** loads a calibration file. Changes apply the next time a source opens on the Diagnostics page, and each session stores the exact settings it ran with.

## Colour key

| Colour | Meaning |
|---|---|
| Cyan line + dot | Accepted match: passed the geometric check. The line runs from the point's position in the reference frame to its current position. |
| Violet line + dot | Rejected match: failed the geometric check, or the check could not run. |
| Grey dot | Detected ORB feature. |
| Green | Tracking healthy; motion measurable. |
| Orange | Degraded or recovering; or tracking fine but the camera is static. |
| Red | Tracking lost. |
| Grey | Starting up, or measurement unavailable. |

## Explanations

Numbers say *what* happened; the explanation says what it most plausibly means. The rules read several measurements together, and wherever a reading depends on the scene they compare it with **this session's own healthy frames** (the median of frames that were tracking with a good grade) instead of a fixed cut-off. A textured room and a plain desk have very different normal sharpness, so blur is called blur only when sharpness has fallen well below that session's normal.

| Explanation | When it is given |
|---|---|
| Very dark and flat | brightness below 40 and contrast below 15 |
| Washed out | brightness above 220 and contrast below 20 |
| Very little texture | contrast below 18 |
| Image is blurred | sharpness below 45 % of the session's normal |
| Features found but not matching | at least half the usual features, but under 35 % of the usual matches |
| Matches disagree on the motion | 30+ matches, fewer than half fit one camera motion |
| Too few features | under 60 features, with nothing else to blame |

Each explanation carries the reading behind it, so you can check the reasoning against the inspector. When several apply, the first in the table leads. During live processing, explanations keep a rolling baseline from the last 150 healthy frames, ready once ten have been seen; until then the comparisons that need one stay quiet. For a problem in replay or a report, VOIND looks at the ten frames before it and the frames inside it and names the cause seen most often, because once tracking is lost there are no matches left to examine and the lead-up holds the evidence.

## Session reports

![Session report](images/report.png)

One self-contained HTML file per session, with images embedded so it can be attached to an email or a ticket. At the top: how much of the session tracked, struggled and was lost, the longest loss, typical inlier count and pipeline speed. Then the timeline, and one card per problem with its explanation, frames from just before, at the worst point and just after (with overlays), and the key measurements before and during the failure side by side. The settings the session ran with are at the bottom.

## How whole-scene tracking works

```
frame ─▶ resize ─▶ grey ─▶ ORB ─▶ match vs reference ─▶ geometric check ─▶ grade ─▶ state machine
                     │                                                          │
                     └─ brightness, contrast, sharpness                         └─ reference & segment bookkeeping
```

The code follows that path: `capture.py` → `features.py` → `geometry.py` → `tracker.py` / `state.py`, with `measure.py` for image statistics, `motion.py` for calibrated pose, `storage.py` and `replay.py` for sessions, `diagnosis.py` for explanations, `report.py` for reports and `worker.py` for the processing thread. The tracker has no threads or windows, which is what makes it straightforward to test.

### 1. Detection and matching

Frames wider than the processing width (640 px by default) are downscaled with their aspect ratio intact; smaller frames are never upscaled. ORB finds up to 1000 keypoints. Each current descriptor is matched to the reference by Hamming distance, and three filters run in turn:

1. **Distance ceiling** — the best match must be within 64 of 256 bits.
2. **Ratio test** — the best distance must be below 0.8 × the second best. Repeated texture produces near-ties, and near-ties are dropped rather than guessed.
3. **One-to-one** — if several current features claim the same reference feature, only the closest keeps it.

*Candidate matches* counts current features that found any neighbour; *filtered matches* counts what survives all three.

### 2. Geometric consistency

RANSAC asks whether one camera-motion model can explain the filtered matches together. Matches it cannot explain are drawn as rejected.

- **Fundamental matrix** (default): the epipolar constraint for a rigid, static scene, with no assumption that the scene is flat. Genuine parallax is therefore not mistaken for failure. It is a point-to-line test, so a wrong match that slides along its epipolar line can pass. When the camera is still or only rotating the matrix itself is not unique, but the inlier test remains a useful consistency check.
- **Homography**: a point-to-point mapping, exact only for a plane or a purely rotating camera. It rejects outliers more strictly but also rejects correctly matched near objects when the camera translates. Useful for flat targets and rotation-only tests.

Neither model is a 3D motion estimate. They tell you whether the matches agree with each other, not where the camera went.

### 3. Frame grade

| Grade | Rule (defaults) |
|---|---|
| good | ≥ 40 inliers and inlier ratio ≥ 0.5 |
| weak | ≥ 15 inliers and ratio ≥ 0.25 |
| fail | anything less, including a failed geometric fit |
| new reference | this frame became the reference; nothing to compare against yet |
| no reference | no reference, and this frame has fewer than 60 features to become one |

### 4. Tracking states

| From | Condition (consecutive frames) | To |
|---|---|---|
| Initializing | 5 good | Tracking |
| Initializing | 3 fail | Initializing, reference dropped |
| Tracking | 3 not good (weak or fail) | Degraded |
| Degraded | 5 good | Tracking |
| Tracking / Degraded | 10 fail | **Lost**, reference dropped |
| Lost | a frame with ≥ 60 features | Recovering, new reference, new segment |
| Recovering | 5 good | Tracking |
| Recovering | 3 fail | Lost, reference dropped |

A weak frame interrupts a run of good frames without counting towards loss, so a marginal scene settles in Degraded rather than oscillating. All counts are frames, so their duration depends on frame rate.

### 5. References and segments

After a good or weak frame the reference advances to that frame, so matching is effectively frame to frame. After a failed frame the reference is held: one blurred frame does not break the chain, because the next frame is checked directly against the last trustworthy one. The displacement shown is then over the reference gap, and its unit says so (for example *px / 3 fr*).

When tracking is lost the reference is discarded and the segment ends. The next textured frame starts a new segment with a fresh reference. No frame is ever compared with a reference from before a loss, Lost frames have no segment, and motion fields read as unavailable while Lost. Every reference set and reset is recorded with its reason: `initial`, `tracking_lost`, `acquisition_failed`, `recovery`, `manual`, `restart`.

### 6. Motion evidence

Tracking health and motion observability are reported separately. A tripod-mounted camera can track flawlessly while revealing nothing about camera motion.

| Evidence | Meaning |
|---|---|
| moving | median inlier displacement ≥ 0.5 px |
| static | the frame tracked, but points barely moved |
| no data | no verified matches on this frame |

The database stores these as `measurable`, `insufficient` and `unavailable`.

### 7. Calibrated rotation and translation direction

With a calibration loaded, frames with measurable motion go through `motion.py`:

1. Points are undistorted into normalised camera coordinates.
2. The best pure rotation between the two bearing sets is fitted (SVD). The rotation-compensated residual, in pixels, is the **parallax**.
3. Below 1 px of parallax, translation is unobservable: the view change is a rotation, or the scene is too distant to tell. Only the rotation is reported (`rotation-only`).
4. Otherwise an essential matrix is fitted with RANSAC and decomposed with `recoverPose`. The pose is kept only if at least 30 inliers support it and 60 % of them triangulate in front of both cameras (`essential`).

The translation is shown as a unit vector in the reference camera's frame (x right, y down, z forward) with a plain description such as *mostly forward*. It is a direction for one frame pair. With small baselines and pixel noise, a slight yaw and a sideways move explain the image flow almost equally well, so expect the split between rotation and translation to soften in that case.

## Measurements

All measurements are taken on the processing-resolution grey image.

| Field | Definition |
|---|---|
| Features | ORB keypoints detected in the current frame |
| Candidate / filtered matches | See *Detection and matching* |
| Geometric inliers | Filtered matches consistent with the RANSAC model (0 if the fit failed) |
| Inlier ratio | inliers ÷ filtered matches; unavailable when the fit could not run |
| Median displacement | Median distance in pixels between each inlier's reference and current position |
| Brightness | Mean grey level, 0–255 |
| Contrast | Standard deviation of grey levels. A covered lens reads dark and flat; a blank wall reads mid-grey and flat |
| Sharpness | Variance of the 3×3 Laplacian. Falls with motion blur and defocus, but also with plain featureless scenes, and scales with resolution and content. Compare it within a session rather than against a fixed cut-off |
| Pipeline time | Wall time to process one frame through the tracker |
| Processing FPS | Frames completed per second, averaged over the last 30. With real-time playback this tracks the file's rate |
| Source FPS | What the camera or container reports; shown as *not reported* when it is missing or implausible |

Brightness, contrast and sharpness are context for the tracking numbers, not verdicts. A dark frame can track well; a sharp frame of a white wall cannot.

## Sessions

```
sessions/
  voind.db             all sessions (SQLite, WAL mode)
  <session_id>.avi     video sidecar per session (MJPG)
```

| Table | Contents |
|---|---|
| `sessions` | id, UTC start/end, status (`recording`, `complete`, `failed`), source kind/name/size/fps, processing size, settings JSON, calibration JSON, frame and drop counts |
| `frames` | one row per processed frame: indices, timing, state, grade, segment, every measurement above. Primary key `(session_id, frame_index)` |
| `frame_points` | keypoints and correspondences per frame as int16 at 1/8-pixel precision, plus the inlier mask, for replaying overlays |
| `events` | state changes, `tracking_lost`, `recovered`, `reference_set`, `reference_reset`, with the measurements at that moment as JSON |
| `segments` | one row per segment with start/end frame and reasons |

Foreign keys tie every row to its session (deleting a session cascades), and indexes cover lookups by state, by video frame and by event frame. Writes are batched into transactions on a dedicated thread.

**How rows map to video.** `frame_index` counts processed frames from 0 within the session. `video_frame_index` is that frame's position in the sidecar, or NULL when the image was dropped because the video queue was full; measurements are kept either way. Replay always seeks by `video_frame_index`. If the database itself falls behind, the row is dropped and appears as a gap in `frame_index`. Both kinds of drop are counted on the session and reported when you open it.

**Timing.** `t` is seconds since recording started, taken from the monotonic clock at capture (for headless processing, from the file's frame rate) and it drives replay speed. `source_frame_index` and `source_pos_ms` locate the frame in the original file. The sidecar's container frame rate is nominal; camera frames rarely arrive perfectly evenly.

**Why MJPG.** Every frame is a keyframe, so seeking lands on exactly the requested frame. The cost is size: at 640×360 and 30 fps, expect roughly 45 MB of video and 17 MB of database per minute.

**Incomplete sessions.** A session that never closed (crash, power loss) stays in `recording` status; replay opens it with a notice and shows everything up to the last committed batch. A missing or unreadable sidecar leaves the measurements and timeline fully usable, with the image area marked accordingly.

## Calibration file

```json
{
  "image_width": 1280,
  "image_height": 720,
  "camera_matrix": [[fx, 0, cx], [0, fy, cy], [0, 0, 1]],
  "dist_coeffs": [k1, k2, p1, p2, k3]
}
```

`camera_matrix` and `dist_coeffs` are what `cv2.calibrateCamera` returns, and the image size is the resolution you calibrated at. VOIND validates the structure, positive focal lengths, a principal point inside the image and a standard distortion length (4, 5, 8, 12 or 14). When a source opens, the intrinsics are scaled to the processing resolution if the aspect ratio matches. A different aspect ratio means the camera mode crops the sensor, so the calibration is not applied and a notice says why. VOIND never guesses a focal length: without a file, rotation and translation simply read *needs calibration*.

## Tuning

Every threshold lives in [voind/config.py](../voind/config.py) with a short explanation, and each session stores the full set it ran with. The defaults are engineering starting points for 640-pixel-wide frames at about 30 fps. Pixel thresholds scale with processing width; frame-count thresholds scale with frame rate.


## Limitations

- Thresholds are frame-count based, so loss and recovery take longer in wall time at lower frame rates.
- ORB is not scale-invariant beyond its pyramid and struggles with strong blur, low light and repetitive texture; those cases show up as failures rather than being worked around.
- Matching is against a single reference frame. An occlusion longer than the loss threshold always starts a new segment, even if the camera returns to the same view.
- The fundamental-matrix check cannot reject outliers that lie along their epipolar line, and it is uninformative about motion when the camera is still.
- Rotation and translation direction are relative to the previous reference only, with no smoothing.
- On camera sources, frames the driver produced while the pipeline was busy are never seen. Gaps are visible in the recorded timestamps but cannot be counted exactly.
- Sidecar files are large, and recording stops being lossless if the disk is slower than the video queue can absorb.
