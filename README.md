# PitchVision

Computer vision for football match analysis — detect players, track the ball, assign kits, and estimate speed on a real pitch.

<p align="center">
  <img src="assets/demo.gif" alt="PitchVision demo — player tracking, possession, and speed overlays" width="720">
</p>

<p align="center">
  <em>Annotated broadcast clip: kit-coloured footprints, ball highlight, possession bar, camera pan, and live speed / distance tags.</em>
</p>

---

## What it does

| Stage | Result |
| --- | --- |
| **Detect & track** | YOLO finds players, referees, and the ball; ByteTrack keeps IDs stable across frames |
| **Team colour** | K-means on shirt crops splits the two kits from the opening frame |
| **Possession** | The ball is given to the nearest player; reach scales with how large that player appears |
| **Camera motion** | Optical flow on the stands estimates pan / tilt so movement is measured on the grass, not the broadcast |
| **Pitch mapping** | Homography calibrated on this footage converts pixels → metres |
| **Speed & distance** | Short windows of pitch coordinates produce km/h and metres covered |

---

## Pipeline

```text
video frame
    │
    ▼
 YOLO detection ──► ByteTrack IDs
    │
    ├── shirt clustering ──► team colours
    ├── ball filter + interpolate ──► possession
    ├── camera pan / tilt ──► stabilized anchors
    └── pitch homography ──► speed & distance
    │
    ▼
 annotated video  (output_videos/output_video.avi)
```

---

## Project layout

```text
Footbal/
├── main.py                      # end-to-end run
├── models/best.pt               # trained detector
├── video/video_sample.mp4       # input clip
├── assets/demo.gif              # README preview
├── trackers/                    # detection, tracking, overlays
├── team_assigner/               # kit clustering
├── player_ball_assigner/        # possession
├── camera_motion/               # pan / tilt compensation
├── pitch_mapper/                # pixel → pitch metres
├── player_metrics/              # speed & distance
└── utils/                       # video I/O and geometry helpers
```

---

## Setup

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

The repo includes the pieces you need to try it immediately:

| Path | Purpose |
| --- | --- |
| `models/best.pt` | Trained detector |
| `video/video_sample.mp4` | Sample match clip |
| `stubs/` | Cached tracks / camera shift (skips a full re-detect) |
| `output_videos/output_video.avi` | Pre-rendered annotated result |
| `assets/demo.gif` | Short preview used in this README |

To run on your own footage, swap the video path in `main.py` and set `read_from_stub=False` (or delete `stubs/`).

---

## Run

```bash
python main.py
```

The first pass can cache detections under `stubs/` so later runs skip the heavy YOLO step. Output lands at:

```text
output_videos/output_video.avi
```

Quick detector smoke test:

```bash
python yolo_inference.py
```

---

## Overlay legend

- **Foot ellipses** — player track; colour matches the assigned kit  
- **White ring** — player currently marked as in possession  
- **Green circle** — ball  
- **Cyan ellipses** — referees  
- **Bottom bar** — running possession share for each team  
- **Top-left tags** — accumulated camera pan / tilt  
- **Side tags** — estimated speed (km/h) and distance covered (m)

---

## Notes

- Ball boxes that sit on advertising boards or the corner logo are filtered out; only pitch detections are kept.  
- Pitch landmarks are calibrated for the included sample broadcast (`1920×1080`). Other camera angles need a fresh set of points in `pitch_mapper/mapper.py`.  
- Speed uses a short frame window and a soft cap so a single bad track ID does not explode the km/h reading.

---

## Stack

`Python` · `Ultralytics YOLO` · `Supervision` · `OpenCV` · `NumPy` · `Pandas` · `scikit-learn`

---

<p align="center">
  Built for match intelligence — detect, track, map, measure.
</p>
