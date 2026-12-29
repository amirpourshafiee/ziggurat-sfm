# Ziggurat SFM

Ziggurat SFM (SFM is short for structure from motion) turns drone photos or video into a 3D model: camera poses, a dense point cloud, a surface mesh,
a Digital Surface Model (DSM), an orthophoto, and a single page 3D viewer. CPU only, built on
COLMAP (through pycolmap) with a custom dense stage written in C.

**[Live viewer demo](https://amirpourshafiee.github.io/ziggurat-sfm/)** (runs in the browser; press V for first person walk mode).

[![The Ziggurat SFM viewer: AMtown01 reconstruction, orthophoto on the surface mesh, cameras and flight path](docs/demo/preview.jpg)](https://amirpourshafiee.github.io/ziggurat-sfm/)

[![First person walk mode with the minimap](docs/demo/preview_walk.jpg)](https://amirpourshafiee.github.io/ziggurat-sfm/demo/)

SfM means structure from motion, GPS Global Positioning System, MVS multi-view stereo.
Status: working research prototype.

## Quick start

You need Python 3.10 or newer and a C and C++ compiler. On a Mac run `xcode-select --install`, and
`brew install gcc` if you want the faster multi-thread build.

```bash
git clone https://github.com/amirpourshafiee/ziggurat-sfm && cd ziggurat-sfm
python3 -m venv .venv && source .venv/bin/activate
pip install -e .

ziggurat-sfm-run photos/                # folder of aerial photos in, viewer opens when done
ziggurat-sfm-run photos/ --quick        # sparse model only, a few minutes
ziggurat-sfm-run photos/ --features sift   # SIFT instead of DASH: slower, safer over flat towns
```

Results go next to the folder as `photos_ziggurat_sfm/`. Open `photos_ziggurat_sfm/viewer.html` any time;
it is one file and needs no server. Photos with GPS in their EXIF data get real scale and north.
A full run takes tens of minutes for 80 photos on 2 cores. No drone photos handy:
`python examples/flight_demo.py --out demo/` renders a synthetic flight and runs everything.

On a Mac, a run on a video prints two `objc` lines saying that a class such as `AVFFrameReceiver` is
implemented in both `cv2` and `av`. Both packages bring their own copy of the FFmpeg libraries. The
classes are for recording from a camera, which Ziggurat SFM does not do.

## A solid surface for buildings, statues and rooms

The normal surface is a height map: right for ground seen from above, wrong for walls. For things seen from the
side, make a closed 3D mesh instead:

```bash
ziggurat-sfm photos/ --out result/ --view upright --mesh     # with a new model
ziggurat-sfm-view result/ --mesh                             # from the dense points of a finished one
```

The mesh is shown in the viewer and written to `result/map/mesh.ply`, which Blender and MeshLab open. Gaps mean
that nothing was seen there; they are left open instead of being filled with a guess. Thin, shiny and plain
things come out rough or not at all, and Walk mode needs the height map.

## From a phone

```bash
ziggurat-sfm-phone
```

This shows a QR code. Scan it with a phone in the same Wi-Fi, and a page opens in the phone's browser: choose
a video or pick photos, send them, and open the 3D model when the computer has built it. Nothing needs to be
installed on the phone, and nothing leaves your network. Add the page to the Home Screen to use it like an app.

Film with the phone's Camera app in 1080p or 4K and choose the video afterwards: a video recorded inside a web page
can arrive as small as 480 x 360. iPhone photos also tell which way is down (their accelerometer reading), which stands the
model upright and rules out matches with an impossible tilt. Videos do not carry it. On 80 photos of a
tower from five directions, with the measured camera tilt in its place plus 3 degrees of noise, the model stood 0.4 degrees off upright
instead of 6.3.

- The computer does the work, so it has to stay on. Models are kept in `~/Ziggurat`.
- The link holds a secret key. Whoever has it can see and delete your models. The page is not encrypted, so
  use it on a network you trust.
- Choose "Something I walk around" for statues, rooms and building fronts, and "A drone flight" for ground seen
  from above. "Solid surface" joins the points of the first kind into a 3D mesh. A finished model without one
  has an "Add surface" button, which uses the points it already has.
- HEIC photos are converted on a Mac. On other systems, send JPEG.

## Choose DASH or SIFT

| | `--features dash` (default) | `--features sift` |
|---|---|---|
| Time, 80 photos on 2 cores (sparse model) | about 3 minutes | about 8.5 minutes |
| Mean pose AUC@5, seven held-out flights | 89.7 | 90.0 |
| Pick it for | islands, valleys, quick results | flat towns, or the last bit of pose accuracy |

The option works in `ziggurat-sfm-run` and `ziggurat-sfm`, and each run prints which one it used. `--fast-sift` and
`--learned` always use SIFT. DASH comes from the [dashcv](https://github.com/amirpourshafiee/dashcv) package, installed with
Ziggurat SFM (it needs a C++17 compiler); `--features sift` works without it. Background and full numbers: [results](docs/results.md#dash-instead-of-sift-default).

## What you get

| Output | Where |
|---|---|
| Camera poses and sparse model (COLMAP format) | `sfm/sparse/` |
| Solved camera, timings, warnings | `sfm/camera.json`, `sfm/report.json` |
| Dense point cloud, DSM, orthophoto | `map/` (with `--dense`, the default in `ziggurat-sfm-run`) |
| Interactive 3D viewer | `viewer.html` |

## The 3D viewer

A surface mesh with photo texture, a north-up map view like a web map, the sparse 3D points
with per-photo keypoints, camera frustums, and a measure
tool. Details, options and limits: [docs/viewer.md](docs/viewer.md).

## How it works

Frames or photos are paired by time and GPS neighbours (without GPS: by time and by image
retrieval, 32 pairs per image), matched with
[DASH](https://github.com/amirpourshafiee/dashcv) features (`--features sift` for SIFT), and mapped with an incremental SfM that also
solves the optical centre when the data can observe it. Without GPS the global mapper is used
instead, because the incremental one can drift on a long forward flight, and its points are
rebuilt from the final poses. `--second-pass 20` adds pairs that the solved model says overlap. A focal-length
guard warns when it cannot. The model is georeferenced to GPS, then dense PatchMatch MVS in C
builds depth maps that are cross-checked, filtered and fused. Step by step: [docs/usage.md](docs/usage.md#how-it-works).

## Results at a glance

Real drone data (UAVScenes, 80 photos per scene, 2 CPU cores, no GPU). Every number is one run.

**The default feature is DASH instead of SIFT.** Over seven flights not used to set it up, it is 3 times faster (170 against 512 s
per flight) and scores slightly lower: mean AUC@5 89.7 against 90.0, AUC@1 55.2 against 57.0. It ties on islands and valleys and
loses 0.9 to 1.3 AUC@5 on flat towns. By the laser, its depth scale is worse on one town (3.7 against 1.8 percent) and better on
the other two. **Use `--features sift` for flat towns when the last bit of accuracy matters.**
[Full table](docs/results.md#dash-instead-of-sift-default). The points below were measured with SIFT.

- **Stock COLMAP settings go badly wrong** for a camera whose optical centre is off the image
  middle: mean pose AUC@5 (area under the accuracy curve up to 5 degrees) is 57.9 on two
  scenes never used for tuning, against 89.7 for Ziggurat SFM.
- **COLMAP can get there too** once tuned (also 89.7). Ziggurat SFM is **tied in accuracy, not
  better**. It takes 36 to 38 percent less time, has those options on by default, guards against a
  degenerate flight, and produces the map products.
- **The drone's laser scanner agrees**: stock COLMAP's ground is 9 to 26 percent too far
  away; Ziggurat SFM is within 1.7 percent on the worst scene and 0.4 percent on the others.
- **Weak point: focal length over flat ground.** The three flat-town flights come out 1.7 to
  1.9 percent too deep. The pipeline warns, and reusing a calibration from a hilly flight fixes it.
- **Without GPS** (the command line default; video, side-on and oblique footage work too), on the
  nine flights above: AUC@5 is within 0.2 points of tuned COLMAP on six of nine, 0.8 ahead on
  AMtown03, and behind on the two low altitude town flights AMtown01 (0.4) and AMtown02 (1.4).
  `--second-pass 20` closes both (93.5 and 94.0 against 93.4 and 93.6), at up to 75 percent more
  time and with a 1.9 point AUC@1 loss on AMtown03. Details and the runs that did not help:
  [docs/results.md](docs/results.md#without-gps-the-command-line-default). There is no ground
  truth for video or oblique views in this dataset, so those are untested.
- The reference poses are not independent ground truth, so small score differences mean little.
- This is **not** a claim against large GPU models such as LoopMap, GluMap or VidMap
  ([why](docs/design.md)).
- The viewer, surface, shape prior and orthophoto were checked by eye and with synthetic tests
  on one flight, not benchmarked against the laser.

All tables, tests that did not help (learned features, ORB, depth prior, subpixel) and caveats:
[docs/results.md](docs/results.md).

## Limitations

- Needs overlapping photos of a textured, static scene. Water, fog and uniform roofs leave holes.
- Heights follow the GPS: a half metre GPS height error moves the model half a metre. Use RTK
  (Real Time Kinematic) GPS or ground control points for survey work.
- No rolling shutter model (COLMAP has none), and drone video has rolling shutter: expect residual
  error on fast flights. Fly slowly, or use stills with a mechanical or global shutter. One camera
  per run.
- A single straight-down flight can have its focal length, and so its heights, off by about
  2 percent without a warning, so any height from one needs that caveat. The run now says so in
  its warnings. Calibrate the lens once (below) and pass it with `--camera` for survey use.
- The default lens model, `RADIAL`, has no tangential terms and one focal length. A run switches to
  `OPENCV` at the end only when its photos fix the lens firmly (tilted cameras facing several ways).
  Wide angle or action camera footage may need `--camera-model OPENCV` throughout, but over flat ground
  it can bend the model by metres while the reprojection error improves, so check it against
  something measured.
- Without GPS, a building or roof with parts that look alike can be joined wrongly, tens of metres out.
  Ziggurat warns when it sees signs of this, but the check has only been tested on five wrong
  models, of one building and one solar park, so no warning is not proof. On that building, photos
  with ordinary GPS did not have this problem.
- Dense stereo runs on the CPU. Bright, textureless roofs come out with holes.
- The surface is a height map (no walls or overhangs), the shape prior is a heuristic, and the
  orthophoto's occlusion test works on the height grid (overhangs count as solid).
- Tested on 80 image subsets of three-plus flights from one drone and camera. Nothing has been
  tried on thousands of images, and the viewer only in headless Chrome.

## Calibrating a lens once

Print a checkerboard on a flat, rigid surface and count its inner corners (a board of 10 by 7
squares has 9 by 6 inner corners). Photograph it, or film it, at the resolution you will fly at,
from 15 or more angles with the corners reaching the frame edges. Then:

```
ziggurat-sfm-calibrate board_photos/ --board 9x6 --model OPENCV --out mavic.json
ziggurat-sfm flight.mp4 --camera mavic.json
```

It uses Zhang's method (OpenCV `calibrateCamera`), prints the reprojection error and field of
view, and writes the same JSON as `sfm/camera.json`. Add `--compare runs/x/sfm/camera.json` to see
how far a self-calibrated focal length is from the measured one. The calibration is only valid at
the resolution it was shot at. `--camera` needs the incremental mapper.

## Documentation

| Page | Contents |
|---|---|
| [docs/usage.md](docs/usage.md) | `ziggurat-sfm-run`, the full `ziggurat-sfm` option table, outputs, how it works |
| [docs/viewer.md](docs/viewer.md) | Viewer features, `ziggurat-sfm-view` options, orthophoto and shape prior |
| [docs/results.md](docs/results.md) | Every benchmark, check and negative result |
| [docs/benchmarks.md](docs/benchmarks.md) | Reproducing the benchmark; what each script in `benchmarks/` does |
| [docs/design.md](docs/design.md) | What was borrowed and why |
| [docs/report.md](docs/report.md) | Project report: what was built, caveats, next steps |

## Development

```bash
pip install -e ".[test]"       # extras: [learned] ALIKED + LightGlue, [depth] Depth Anything V2, [bench]
pytest -m "not slow"           # a few minutes
pytest                         # includes end to end reconstructions, 15 to 25 minutes on 2 cores
```

The tests render small scenes with exact camera and surface ground truth, so accuracy is
asserted, not eyeballed. Layout: `Ziggurat SFM/` the package (`viewer/` the 3D viewer, its three.js
source in `viewer/src`, rebuilt with `viewer/build.sh`, built files committed), `benchmarks/`
evaluation scripts, `examples/` a no-drone demo, `tests/`, `docs/`.

## Licenses

COLMAP (BSD), LightGlue (Apache 2.0), ALIKED (BSD 3 Clause), Depth Anything V2 Small (Apache
2.0; larger variants are non commercial), three.js (MIT). SuperPoint weights are non commercial.
UAVScenes benchmark data is CC BY-NC-SA 4.0: evaluation only, and it is not in this repository.
The one exception is the reduced AMtown01 demo reconstruction in `docs/demo/`, which is derived from
that data and stays under CC BY-NC-SA 4.0 with attribution to UAVScenes. The code is MIT licensed
(see `LICENSE`).
