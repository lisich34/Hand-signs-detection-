<div align="center">

# 🖐️ GestureCam

**Real-time hand-gesture recognition in Python — OpenCV + MediaPipe**

[![Python](https://img.shields.io/badge/Python-3.10--3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org/)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10.35-0097A7)](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

*Seven hand signs. One webcam. A neon skeleton overlay. Zero model training.*

</div>

![GestureCam preview](docs/preview.png)

> **Branch note** — `main` holds the single-hand demo (v1). The experimental
> [two-hand v2](#v2--two-hand-seals-with-mmpose) lives on
> `feat/two-hand-mmpose` and uses MMPose InterNet for joint 3D hands.

---

## ✨ What it does

GestureCam opens your webcam, tracks both hands with MediaPipe's
**HandLandmarker**, and recognizes seven hand signs in real time — including
four solo Naruto seals:

| Sign | Looks like | Extended | Folded | Extra check |
| :--- | :--- | :--- | :--- | :--- |
| **👋 Hello** | open palm facing the camera | index, middle, ring, pinky | — | thumb out, fingers spread |
| **👌 OK** | thumb + index form a circle | middle, ring, pinky | — | thumb–index pinch |
| **🐍 Serpent** | two fingers pressed together, pointing up | index, middle | ring, pinky | fingertips together |
| **🐦 Bird** | index + pinky up like wings | index, pinky | middle, ring | — |
| **🐴 Horse** | index alone, pointing up | index | middle, ring, pinky | — |
| **🐭 Rat** | three fingers up, pinky folded | index, middle, ring | pinky | — |
| **🖕 Middle finger** | middle up, everything else folded | middle | index, ring, pinky | — |

> The four Naruto rows are **solo, one-hand interpretations** — the canon seals
> are performed with two interlocked hands, which a single-hand landmark model
> cannot see through. See [Adding your own sign](#adding-your-own-sign).

Every detection is:

- **drawn live** — glowing per-finger skeleton, bounding brackets, fingertip
  rings, big gesture badge, finger-extension bars and a session scoreboard;
- **smoothed** over several frames (majority vote) so the label does not
  flicker;
- **logged** to the console with a timestamp, hand and confidence, and appended
  to a CSV file for later analysis.

There is no training step: recognition is pure geometry on the 21 landmarks,
which keeps the demo fast, explainable and easy to extend.

---

## 🚀 Quickstart

### Requirements

- Python **3.10 – 3.12** (3.11 recommended)
- A webcam
- Linux, macOS or Windows

### Install

```bash
git clone https://github.com/lisich34/Hand-signs-detection-.git
cd Hand-signs-detection-

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

> On the first run GestureCam downloads the MediaPipe hand-landmark model
> (~8 MB) into `models/`. To use a local copy instead, set
> `GESTURECAM_MODEL=/path/to/hand_landmarker.task`.

### Run

```bash
python main.py
```

That's it — no model files to hunt down, no API keys, no cloud calls.

---

## 🎮 Controls

| Key | Action |
| :--- | :--- |
| `Q` / `Esc` | quit |
| `M` | toggle mirror (selfie view) |
| `L` | pause / resume logging |
| `S` | save an annotated screenshot to `captures/` |
| `F` | toggle fullscreen |

### CLI options

```bash
python main.py --help
```

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--camera` | `0` | webcam index (`/dev/videoN` on Linux) |
| `--width` / `--height` | `1280` / `720` | requested capture resolution |
| `--max-hands` | `2` | track one or two hands |
| `--no-mirror` | off | disable the selfie flip |
| `--log-file` | `logs/gesture_events.csv` | CSV output path |
| `--no-log` | off | don't write the CSV or print events |
| `--min-detection-confidence` | `0.5` | MediaPipe detection threshold |
| `--min-tracking-confidence` | `0.5` | MediaPipe tracking threshold |

Example — external camera at 1080p and a custom log:

```bash
python main.py --camera 1 --width 1920 --height 1080 --log-file logs/demo.csv
```

---

## 🧠 How it works

```mermaid
flowchart LR
    A["Webcam frame<br/>(BGR, mirrored)"] --> B["MediaPipe<br/>HandLandmarker"]
    B --> C["21 landmarks / hand<br/>(pixel coordinates)"]
    C --> D["Geometry<br/>finger extension scores"]
    D --> E["Declarative sign registry<br/>7 signatures"]
    E --> F["Majority-vote smoother<br/>7 frames, 4 votes"]
    F --> G["Neon HUD overlay"]
    F --> H["Debounced logger<br/>toast + CSV"]
```

### 1. Landmark tracking

MediaPipe returns 21 normalized landmarks per hand: the wrist, plus four joints
for each of the five fingers. `gesturecam/hand_tracker.py` converts them to
pixels and keeps the handedness label.

### 2. Finger extension score

Each finger gets a score in `[0, 1]` (0 = folded into the palm, 1 = extended)
that blends two rotation-invariant cues:

- **Straightness** — the cosine of the angles at the finger's middle joints.
  A straight finger has joint angles near 180°, so the cue is `-mean(cosine)`.
- **Reach** — `distance(tip, knuckle) / palm_size`. An extended finger reaches
  roughly one palm-length from its knuckle; a curled one collapses to a stub.

```text
score = 0.35 · straightness + 0.65 · reach
```

Reach is weighted higher because a finger curled towards the camera can still
look straight in 2-D.

### 3. Declarative sign rules

Every sign is one `Sign` entry in `gesturecam/gestures.py`. It lists which
fingers must be **extended** (score ≥ `0.60`) or **folded** (≤ `0.50`), whether
the thumb must be out, and optional windows over derived features — all
expressed in palm units:

- `pinch` — thumb tip ↔ index tip distance;
- `spread` — mean gap between adjacent fingertips;
- `index_middle_gap` — index tip ↔ middle tip distance.

The recognizer walks the registry in order and returns the first match; a hand
that matches nothing is `unknown`. `OK` is checked before `HELLO` because an OK
sign also has four extended fingers — the pinch window is what separates them.

#### Adding your own sign

Append one entry to `SIGNS` (or pass `signs=[...]` to `GestureRecognizer`) —
no if/else chains, no new model, no training:

```python
from gesturecam.gestures import FeatureRange, Sign

PEACE = Sign(
    key="peace",
    label="PEACE",
    icon="✌",
    description="index + middle up and spread, ring + pinky folded",
    up=("index", "middle"),
    down=("ring", "pinky"),
    ranges=(FeatureRange("index_middle_gap", 0.35, 1.20),),  # the V shape
)
```

Then add a colour in `overlay.GESTURE_COLORS` and, optionally, a synthetic
preset in `synthetic.py` so the new sign is covered by the tests (see
`test_custom_sign_can_be_added`).

> **Naruto disclaimer** — canon hand seals use *two interlocked hands*, which a
> 21-landmark single-hand model cannot track through the occlusion. Serpent,
> bird, horse and rat here are distinct **solo** one-handed interpretations
> chosen to be easy to hold in front of a webcam.

![Solo serpent seal](docs/preview_serpent.png)

### 4. Smoothing and logging

`GestureSmoother` keeps a 7-frame sliding window per hand and reports a gesture
as *stable* once at least 4 frames agree. Only stable gestures reach the logger,
which then:

- requires the gesture to be held for **0.25 s**;
- suppresses repeats for **4 s** (holding a gesture doesn't spam the CSV);
- prints a formatted event and appends a row to the CSV.

---

## 🥷 v2 — two-hand seals with MMPose

`main2.py` is a second pipeline for **real two-handed seals**. It uses
[MMPose](https://github.com/open-mmlab/mmpose)'s **InterNet** model (trained on
the InterHand2.6M *interacting hands* dataset), which regresses **42 joints in
3D** — both hands together — from one RGB crop. That is exactly the regime of
interlocked Naruto seals, where MediaPipe loses the occluded fingers.

### Hardware

| Device | Speed |
| :--- | :--- |
| Laptop RTX 4060 (tested) | ~35–60 ms/frame (~17–30 FPS) |
| CPU fallback (`--device cpu`) | ~0.2–0.5 s/frame |

The 190 MB checkpoint downloads automatically on first run into `models/`.

### Setup

```bash
bash scripts/setup_v2.sh          # creates .venv-mmpose
source .venv-mmpose/bin/activate  # or call .venv-mmpose/bin/python directly
```

Why a script: MMPose 1.3 needs `mmcv`, and **no prebuilt `mmcv` wheel exists for
torch ≥ 2.6 / CUDA 13**. We install `mmcv-lite` (pure Python) and shim the few
operators MMPose imports at load time (`twohand/compat.py`). Nothing is
compiled, and if you do not have CUDA torch the script installs it first.

### Record your own seals

```bash
python main2.py --record serpent
python main2.py --record bird
python main2.py --record horse
python main2.py --record rat
```

Hold the seal with **both hands inside the green zone** for ~9 seconds. Repeat
2–3 times per seal for a cleaner template. Everything is stored in
`seal_templates/seals.npz`; recording a name again appends to that seal.

### Live recognition

```bash
python main2.py
```

| Flag | Meaning |
| :--- | :--- |
| `--threshold-scale 0.8` | stricter matching (fewer false positives) |
| `--threshold-scale 1.2` | looser matching (fewer misses) |
| `--roi-size 0.6` | tighter gesture zone: hands fill the crop, better accuracy |
| `--roi-mode auto` | default — MediaPipe finds the hands and crops to them |
| `--roi-mode center` | fixed central square (no MediaPipe) |
| `--min-hand-score 0.1` | confidence gate that rejects hallucinated poses |
| `--list` | show recorded seals, sample counts and thresholds |

### How matching works

1. **Detection** — MediaPipe finds the hand(s) in the frame and the crop is
   tightened to that region, so faces/backgrounds never reach the model and the
   hands fill more of the input (much less jitter). If no hand is visible the
   frame is skipped entirely.
2. InterNet returns 42 joints + relative depth; they are remapped to the
   MediaPipe joint order used by v1 (`20` = wrist, `0-4` thumb, …).
3. **Smoothing** — each joint coordinate is filtered with a One-Euro filter
   (adaptive low-pass), which removes the per-frame jitter InterNet produces
   while still tracking fast movement without lag.
4. `pose_vector()` centres the pose on the wrist midpoint and divides by the
   palm length → a **126-D descriptor** invariant to position and distance.
5. Recording stores samples per seal; live frames use nearest-neighbour
   distance against those samples.
6. Each seal gets an automatic threshold from how consistent its samples were.
7. A 7-frame majority vote + hold time debounce the events, logged to
   `logs/seal_events.csv` with a toast on screen.

### Notes and limits

- Templates are **personal**: they learn your hands, camera and room. Re-record
  if you change any of those.
- In `auto` mode the crop follows your hands via MediaPipe, and keeps the last
  known hand region for ~30 frames when an interlocked seal briefly hides them —
  while still never feeding the model a handless/face frame.
- InterNet was trained on hand-centric crops — keep both hands large inside the
  zone. If recognition feels noisy, tighten `--roi-size` or switch to
  `--roi-mode center`.
- Occluded joints are inferred, not seen. A seal held *exactly* like the canon
  two-hand version is best-effort; recording your own version of the seal is the
  intended workflow.
- v1 and v2 coexist: `main.py` (MediaPipe) and `main2.py` (MMPose) are separate
  entry points with separate environments.

---

## 📁 Project layout

```text
gesturecam/
├── main.py                  # v1 CLI: single-hand gestures (MediaPipe)
├── main2.py                 # v2 CLI: two-hand seals (MMPose InterNet)
├── gesturecam/
│   ├── hand_tracker.py      # MediaPipe HandLandmarker wrapper (+ model download)
│   ├── gestures.py          # geometry, classifier, temporal smoother
│   ├── overlay.py           # skeleton, HUD, badges, toasts
│   ├── event_log.py         # debounced console + CSV logging
│   └── synthetic.py         # generated hands for tests / previews
├── twohand/
│   ├── backend.py           # InterNet 3D backend + checkpoint download
│   ├── compat.py            # torch/mmcv-lite/mmdet shims
│   ├── features.py          # 126-D pose vectors + seal templates (kNN)
│   ├── events.py            # debounced seal logging
│   ├── overlay.py           # two-hand HUD + gesture-zone guide
│   ├── capture.py           # camera/screenshot helpers
│   ├── pose.py              # TwoHandPose dataclass
│   └── configs/             # vendored MMPose InterNet config (Apache-2.0)
├── tests/
│   ├── test_gestures.py     # 19 v1 rule tests
│   └── test_twohand.py      # 17 v2 feature/template/logger tests
├── scripts/
│   ├── render_preview.py    # regenerates docs/preview.png
│   └── setup_v2.sh          # creates .venv-mmpose (mmcv-lite + MMPose)
├── docs/                    # preview.png + preview_serpent.png
├── models/                  # hand_landmarker.task / InterNet .pth (auto-download)
├── requirements.txt         # v1
├── requirements-v2.txt      # v2
└── README.md
```

---

## 📝 Log format

`logs/gesture_events.csv`:

```csv
timestamp_iso,gesture,key,hand,confidence,held_seconds,session_count
2026-12-06T20:41:03+01:00,HELLO,hello,Right,0.973,0.31,1
2026-12-06T20:41:17+01:00,OK SIGN,ok,Left,0.938,0.28,1
2026-12-06T20:41:29+01:00,SERPENT,serpent,Right,0.982,0.35,2
```

Console output looks like:

```text
[20:41:03] 👋  HELLO          Right   97.3%  held  0.3s  total 1
```

---

## 🧪 Tests

The geometry is fully decoupled from the camera, so the whole decision pipeline
is unit-tested with **synthetic hands** — including rotation and scale
invariance, smoothing and log debouncing:

```bash
python -m unittest discover -s tests -v
```

```text
Ran 44 tests in 0.03s

OK
```

19 tests cover the v1 landmark rules; 25 cover v2 pose vectors, ROI geometry,
temporal filtering, template matching and seal logging (no torch, camera or
model needed).

Regenerate the README preview without a webcam:

```bash
python scripts/render_preview.py
```

---

## 🩺 Troubleshooting

| Problem | Fix |
| :--- | :--- |
| `could not open camera 0` | close other apps using the webcam, try `--camera 1`, check `/dev/video*` |
| Low FPS | lower `--width/--height` (e.g. `640x480`), close heavy apps |
| Gestures rarely detected | improve lighting, keep the whole hand in frame, lower `--min-detection-confidence` to `0.4` |
| Window does not appear (Linux/Wayland) | try `QT_QPA_PLATFORM=xcb python main.py`, or run under XWayland |
| Model download blocked | download `hand_landmarker.task` manually and set `GESTURECAM_MODEL` |
| `mp.solutions` missing | this project uses the modern Tasks API (`mediapipe==0.10.35`) — don't downgrade MediaPipe |

---

## 🗺️ Roadmap

- [x] Two-hand seal pipeline with joint 3D hands (MMPose InterNet, v2)
- [x] Record-your-own-seal templates with automatic thresholds
- [ ] Learned classifier on top of recorded samples (small MLP/GRU)
- [ ] More signs: thumbs up/down, peace, rock-on, heart
- [ ] YAML/JSON file for custom `Sign` rules (no code edits)
- [ ] Optional gesture-triggered actions (media keys, OBS, HTTP webhook)
- [ ] Web dashboard reading the CSV log

---

## 📄 License

MIT — see [LICENSE](LICENSE). Have fun, and be nice with the middle finger. 🖕
