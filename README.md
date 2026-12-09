# VOIND

Point a camera at a poster, a book cover or a magazine page, click its four corners, and an animation moves in. It sits on the surface in proper perspective, tilts when you tilt, grows as you lean in, and stays put as you walk around. Cover the surface or turn away and it fades out; bring the camera back and it returns, but only to the surface you chose, never to some other patterned thing that happens to be in view.

Everything runs locally with OpenCV: planar feature tracking against the surface you selected, a perspective warp of the animation, and alpha compositing onto the live picture. You can record the result straight to a video file.

![Surface page: an alignment grid riding on a tilted poster](docs/images/surface.png)

## Install and launch

You need Python 3.10 or newer with Tkinter (part of the standard Windows installer). The interface uses Segoe UI Variable and Segoe Fluent Icons, which ship with Windows 11.

```powershell
cd VOIND
py -3.11 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m voind
```

The window opens on the **Surface** page with the camera off. It turns on when you press **Open camera**, and closing the window releases it.

## Your animation

VOIND animates whatever GIF you give it. Most GIFs bake a background into every frame, so the first step cuts the subject out once, ahead of time:

```powershell
.\.venv\Scripts\python -m voind prepare-gif path\to\animation.gif
```

This reads the GIF (the file itself is never modified) and writes four files to a folder named after it, such as `assets\local\animation\`:

| File | What it is |
|---|---|
| `animation.npz` | Every frame as RGBA on one shared canvas, with the GIF's own frame durations and loop setting |
| `preview.gif` | The cut-out animation over a checkerboard at the original speed: the quickest way to judge the result |
| `preview_sheet.png` | Thirty-two frames spread across the loop, each shown as original above cut-out |
| `report.txt` | Frame count, timing, canvas size, how much the silhouette changes from frame to frame, and any frames that look suspicious |

The app picks the animation up automatically the next time it starts. With several prepared, choose one under **Settings → Surface → Effect**. With none prepared, an alignment grid stands in. The grid is also the clearest way to see how tightly the overlay holds the surface, so it stays available as an effect.

`assets/local/` is ignored by Git, so prepared artwork never ends up in the repository.

### How the cut-out works

Many animated GIFs sit on a smooth gradient that changes colour every frame, sometimes to near-white behind a white subject, so a colour key or a brightness threshold fails. `voind/cutout.py` works frame by frame instead:

1. **Model the background.** A smooth cubic surface is fitted to the frame's border, then refitted to everything that turns out to be background. It follows gradients a single key colour cannot.
2. **Find the silhouette.** The dark outline, plus anything clearly different from the modelled background, forms a barrier. Background is whatever the image edge can reach without crossing it, so the interior survives even when it matches the background colour. Enclosed gaps that look like background (the space under a raised arm) are opened up again.
3. **Soften the edge.** Within a few pixels of the silhouette, opacity comes from how much each pixel darkens or recolours the background. That keeps the anti-aliasing and the art's coloured fringes without a hard cut.
4. **Unmix the colours.** Background that bled into edge pixels is solved out. Artwork drawn semi-transparently over its background has its opacity measured and rescaled to full, so a white body comes out white, not tinted by whatever colour sat behind it.

All frames share one crop, so the subject never jumps or rescales between frames.


## Using it

**1. Open a source.** **Open camera** uses the camera chosen in Settings (0 is usually the built-in one). **Open video** plays a file at its own frame rate.

**2. Select the surface.** Press **Select surface** (or `S`). The picture freezes, and you click the surface's four corners in any order. Each corner gets a handle and the outline draws as you go. Drag a handle to fine-tune, **Undo** (`Backspace`) takes back the last corner, and **Cancel** (`Esc`) leaves without changing anything. As soon as all four are down, VOIND checks the patch: if it has too little detail, or the detail is bunched in one spot, the outline turns orange and the bar says why. **Use this surface** (`Enter`) locks it in.

![Selecting a poster: four handles and a green outline once the patch has enough detail](docs/images/select.png)

**3. Watch it ride.** The status pill in the corner reads **Locking on**, then **Tracking**. Move the camera however you like.

| Control | What it does |
|---|---|
| Play / pause | Freezes the animation on its current frame while tracking carries on. `Space` |
| Intensity | Overall opacity of the effect, from invisible to full. |
| Reselect | Picks a new surface. The old one is dropped completely. |
| **Record** | Saves what you see, effect included. A red timer runs in the header. |
| Diagnostics | Shows the tracking under the hood: the outline as tracked, the matched points and live numbers. `D` |

### Choosing a good surface

Tracking follows the printed detail inside the outline, so the surface makes all the difference.

- **Great:** posters, book and album covers, magazine pages, printed photos, cereal boxes, patterned rugs. Flat, matte, and busy all over.
- **Hard:** plain walls and desks (nothing to follow), screens (they change and reflect), glossy prints under bright lights (the glare moves as you do), and repeating patterns like tiles or checkerboards (every square looks like every other).
- **Bigger is better.** A surface that fills a third of the picture tracks far more steadily than one the size of a coin.

### What the status means

| Status | Meaning |
|---|---|
| Select a surface | The camera is running; nothing chosen yet. |
| Locking on | The surface was just chosen and is being found in the live picture. |
| Tracking | The surface is located and the effect is drawn on it. |
| Surface lost | The surface can't be located. The effect fades out, and after a moment a card suggests pointing the camera back. |
| Reacquiring | A likely match has turned up, and VOIND is waiting for a few consistent frames before bringing the effect back. |
| Camera not responding | Frames stopped arriving. This is about the camera, not the surface: another app may have grabbed it. |

![Turned away to a look-alike poster: the effect stays off](docs/images/lost.png)

### Recording

**Record** writes `recordings\voind-<date>-<time>-with-effect.mp4` (or `.avi` if the local OpenCV build can't write MP4). Turn on **Settings → Surface → Also keep the original** to save the untouched camera footage alongside it as `…-original.mp4`, so the two are never confused. Recordings run at a constant frame rate locked to real time: if the camera delivers frames unevenly, frames are repeated or skipped so that the video, and the animation inside it, plays back at the speed it happened. The `recordings\` folder is ignored by Git.

### Diagnostics

![The Diagnostics overlay: tracked outline, matched points and live numbers](docs/images/surface_diagnostics.png)

The Diagnostics toggle draws the tracked outline (green when matched in this frame, orange while bridging a short gap) and every point that agreed on the placement. A panel lists the processing rate, the time spent tracking and drawing, feature and match counts, how many of the surface's 16 cells hold agreeing points, and the reason the last frame was rejected, if it was.

For deeper digging there is the **Diagnostics** page in the rail: the full whole-scene tracker with a live inspector, session recording, **Replay** and HTML reports. It is documented in [docs/DIAGNOSTICS.md](docs/DIAGNOSTICS.md).

## Try it without a camera

```powershell
.\.venv\Scripts\python -m voind surface-demo
```

This renders an 18-second clip of a virtual camera in a room with two posters on a wall. The camera holds still, pans and turns, tilts, moves in close and backs off; a hand covers the poster; the camera turns to a second poster in the same style, and finally comes back. Open `samples\voind_surface_demo.avi` with **Open video**, select the left-hand poster, and watch each situation play out. The poster's exact corners at frame 30 are saved next to the clip in `voind_surface_demo.json`.

To put the effect on a video without the window, give `track` the video and the surface's corners (in source pixels, on the frame you name):

```powershell
.\.venv\Scripts\python -m voind track samples\voind_surface_demo.avi
.\.venv\Scripts\python -m voind track clip.mp4 --frame 0 --corners 412,180,880,195,870,640,405,620
```

Without `--corners`, `track` reads them from the JSON file next to the video, which is how the demo works. Add `--effect grid` for the alignment grid. The result goes to `recordings\` unless you pass `--out`.

## How it works

```
camera frame ──▶ output size (≤ 1280 wide) ───────────────────────────────▶ composite ──▶ screen, recording
                      │                                                        ▲
                      └─▶ processing size (≤ 640 wide, grey) ─▶ planar tracker ─┘ homography
```

Tracking always reads the plain camera image. The effect is drawn on a copy, so it can never feed back into the tracker.

### The reference

When you confirm a selection, the frozen frame becomes the **reference**. Up to 1000 ORB features are detected inside the outline (shrunk slightly so the surface's border doesn't count), and the patch must offer at least 60 of them spread over at least 7 of its 16 cells. Every later frame is matched against this one reference and only this one. The placement is always measured against the surface you chose, so small errors never build up into drift, and a newer view of something else can never take its place.

### Each frame

1. **Detect.** Up to 1800 ORB features, only in a window around where the surface was last seen.
2. **Match.** Each reference feature is compared with its closest current descriptors, but only those within a short radius of where the last placement predicts it should be. The best candidate has to clearly beat the alternatives (ratio 0.82), and each current feature can serve only one reference feature.
3. **Fit.** A homography from reference to current frame is fitted with MAGSAC++, which rejects outliers, then refined by least squares on the inliers.
4. **Validate.** The placement is accepted only if all of these hold:
   - at least 18 agreeing matches, and at least 30 % of all matches;
   - agreeing matches in at least 4 of the 16 cells, spanning at least 10 % of the visible surface (fewer cells are needed when much of the surface is out of frame);
   - a homography that is finite, not mirrored, not folding any corner behind the camera, and not degenerate;
   - an outline that is convex and the right way round, with interior angles of at least 12°, sides of at least 8 px, an area between 1/40 and 40 times the selection, and at least 15 % inside the frame;
   - no corner moving more than 45 % of the outline's diagonal since the last frame, and no change in area of more than 1.6× in one frame.
5. **Smooth.** Corners that move less than about 3 px are blended slightly towards their previous position, which removes jitter on a still camera. Anything faster passes straight through, so real motion never lags.

### Loss and reacquisition

A frame that fails validation doesn't drop the surface right away. For up to **5 frames** (about 170 ms at 30 fps), the last agreeing points are followed with optical flow, checked forwards and backwards, and put through the same outline checks. If even that fails, the effect holds where it was. After 5 failed frames the surface is **lost**: the effect fades out over 0.18 s and VOIND searches the whole frame.

Coming back is deliberately harder than staying. A placement found while searching needs a stricter ratio test (0.75), at least 28 agreeing matches in at least 6 cells, and **4 consecutive frames** that agree with each other to within 12 % of the outline's size. It must also be unambiguous: once the best placement is found, the leftover matches are searched for a second one, and if a different placement has half as much support, nothing is shown. Two copies of the same poster side by side never get the effect. Once confirmed, it fades back in over 0.25 s.

Opening a new source or confirming a new selection clears all of this state, so nothing of an old surface leaks into a new one.

### Drawing the effect

The animation is laid out on a flat rectangle the size of the selected surface, centred with a 6 % margin and its proportions kept, so it never stretches and never changes size as it loops. A soft contact shadow is baked in, offset slightly down and to the right. One homography takes that rectangle into the camera picture, and colour and alpha are warped by it together. Colours are premultiplied by alpha from the start, so resampling at the edges blends towards transparent instead of towards black, and no dark fringe appears. The result is clipped to the tracked outline, softened by about a pixel, and composited over the frame.

Which frame of the animation shows is decided by elapsed time and the GIF's own durations, never by how many camera frames have been processed. For a video file, time comes from the file's own clock, so the animation keeps the same pace whether the video is played, paused or recorded.

### Occlusion

The effect is drawn on top of everything. A hand passing in front of the surface hides the surface from the camera, but the effect is still drawn over the hand until tracking lets go, which happens quickly when the hand covers most of the surface. Proper occlusion would need to know what is in front of the surface, and planar tracking alone can't tell.

### Performance

Tracking works on a grey frame at most 640 pixels wide, and compositing touches only the surface's bounding box, so a 30 fps camera keeps its full rate with recording on. The Diagnostics overlay shows the live numbers. Frames move between threads through queues that hold at most two frames, so a slow moment drops a frame rather than building a backlog, and the screen always shows the newest one.

## Testing

```powershell
.\.venv\Scripts\python -m pytest -q
```

The suite needs no camera: everything runs on synthetic images and a synthetic room.

- **Selection:** any click order gives the same clockwise outline. Outlines with too few corners, a corner inside the others, a corner off the picture, corners on top of each other, or an outline that is too small, too thin or too pointed are refused with a reason. Undo, drag and handle hit-testing.
- **Display mapping:** clicks map to image pixels and back exactly in letterboxed, pillarboxed and odd-scaled views; clicks in the bars are ignored or clamped; homographies scale correctly between resolutions.
- **Tracking with known geometry:** in the synthetic room the poster's true corners are known in every frame. Through pans, tilts and distance changes, the tracked outline stays within 1 px of the truth at the median and within 3 px at worst.
- **Rejection:** degenerate, mirrored, behind-camera and NaN homographies; flipped, bow-tied, non-convex, collapsed, skewed, far-off and off-screen outlines; sudden jumps and size changes; a blank patch, and a patch with its detail bunched in a corner.
- **Loss and reacquisition:** covering the poster hides the effect within the grace period; the look-alike poster never receives it; returning to the original takes the full run of consistent frames; the effect never flickers; two identical copies in one view are refused as ambiguous; a new or cleared selection resets everything.
- **Compositing:** premultiplied blending, white on white without a dark fringe, clipping to the outline, proportions kept, fade timing, and animation timing from elapsed time.
- **Recording:** uneven frame timing still produces a real-time video, with repeats and skips accounted for.
- **Pipeline:** the worker thread, on a video file, selects, tracks, draws only on the output copy, records both files under the right names, reports the end of the video and releases the source. A missing file and an untrackable selection are reported cleanly.
- **Cut-out:** a synthetic outlined GIF on five changing backgrounds, including white on near-white, is read with its exact timing and cut out with a close silhouette match on every frame. The body comes out white and fully opaque, the result saves and reloads losslessly, and the source file stays byte-for-byte unchanged.
- **Interface:** the app builds and every page opens. On the Surface page, a video opens, four clicked corners pass the check, undo works, the selection is confirmed and tracking starts.

To check it on a real camera, follow [docs/MANUAL_TEST_PLAN.md](docs/MANUAL_TEST_PLAN.md).

## Limitations

- The effect is always drawn in front, so hands and objects passing over the surface are covered by it (see *Occlusion*).
- Only flat surfaces work. A curved book spine or a crumpled page won't follow a single homography.
- Plain, glossy, screen-like and repetitive surfaces are hard or impossible to track, as described above.
- Fast motion blurs the image and can drop tracking for a moment. The grace period covers a few frames, not a long whip-pan.
- Very steep viewing angles squash the detail ORB relies on, and tracking gives out before the surface is edge-on.
- Camera indices are not enumerated; choose the index in Settings. On Windows, cameras open through DirectShow.

## Project layout

```
voind/
  surface.py         corner selection, display mapping, the planar tracker, loss and reacquisition
  compositor.py      sprites, placement, premultiplied warping and compositing, the alignment grid
  cutout.py          GIF cut-out: background model, silhouette, soft edge, unmixing, previews
  clip.py            constant-rate video recording on a background thread
  surface_worker.py  the Surface page's processing thread
  scene.py           the synthetic room for testing and practice
  capture.py         camera and video sources
  ui/                the desktop interface: Surface, Diagnostics, Replay and Settings pages
  cli.py             command line
  ...                the whole-scene tracker, sessions and reports (see docs/DIAGNOSTICS.md)
tests/               pytest suite
docs/                Diagnostics reference, manual test plan and screenshots
assets/local/        your prepared animations (not in Git)
recordings/          your recordings (not in Git)
```
