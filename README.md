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

## 📁 Project layout

```text
gesturecam/
├── main.py                  # CLI entry point + camera loop
├── gesturecam/
│   ├── hand_tracker.py      # MediaPipe HandLandmarker wrapper (+ model download)
│   ├── gestures.py          # geometry, classifier, temporal smoother
│   ├── overlay.py           # skeleton, HUD, badges, toasts
│   ├── event_log.py         # debounced console + CSV logging
│   └── synthetic.py         # generated hands for tests / previews
├── tests/
│   └── test_gestures.py     # 19 unit tests, no camera required
├── scripts/
│   └── render_preview.py    # regenerates docs/preview.png
├── docs/                    # preview.png + preview_serpent.png
├── models/                  # hand_landmarker.task (downloaded on first run)
├── requirements.txt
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
Ran 19 tests in 0.01s

OK
```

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

- [ ] True two-hand seals (interlocked serpent / bird / horse / rat)
- [ ] More signs: thumbs up/down, peace, rock-on, heart
- [ ] YAML/JSON file for custom `Sign` rules (no code edits)
- [ ] Optional gesture-triggered actions (media keys, OBS, HTTP webhook)
- [ ] Web dashboard reading the CSV log

---

## 📄 License

MIT — see [LICENSE](LICENSE). Have fun, and be nice with the middle finger. 🖕
