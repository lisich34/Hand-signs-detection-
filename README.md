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
> bird, horse and rat in `main.py` are distinct **solo** one-handed
> interpretations chosen to be easy to hold in front of a webcam. For the real
> two-handed seals, use [`main3.py`](#-real-two-hand-seals--regular-signs-v3).

![Solo serpent seal](docs/preview_serpent.png)

### 4. Smoothing and logging

`GestureSmoother` keeps a 7-frame sliding window per hand and reports a gesture
as *stable* once at least 4 frames agree. Only stable gestures reach the logger,
which then:

- requires the gesture to be held for **0.25 s**;
- suppresses repeats for **4 s** (holding a gesture doesn't spam the CSV);
- prints a formatted event and appends a row to the CSV.

---

## 🌀 Real two-hand seals + regular signs (v3)

```bash
python main3.py                # seals and regular signs together
python main3.py --mode seals   # only two-hand seals
python main3.py --mode signs   # only hello, OK and middle finger
python main3.py --list         # show everything it knows
```

Press `T` while it runs to switch mode, `K` to turn [key presses](#press-keys-with-your-hands) off and on. A 4 MB model is downloaded on first run.

`main3.py` recognizes the canon, two-handed seals: **rat, ox, tiger, hare,
dragon, serpent, horse, ram, monkey, bird, dog, boar**, plus the clap and
mizunoe. There is nothing to record or train, and it needs no GPU.

**How it works.** When hands interlock, most finger joints are hidden, so finger
tracking fails: on 1,200 webcam photos of real seals, MediaPipe found both hands
in only 14 %. v3 does not track fingers. A small object detector (YOLOX-Nano)
treats the two clasped hands as *one object* and names it. Because the detector
misreads hands that are very close to the camera, each frame is first searched
for a seal and then looked at again with the seal rescaled to a size the
detector handles well.

**How well it works.** Measured per photo, without smoothing, on
[a webcam set](https://github.com/lucasfernandoprojects/hand-sign-detection)
that is not among the model's listed training sources:

| | Correct | No answer | Wrong seal |
| :--- | ---: | ---: | ---: |
| All 12 seals (1,200 photos) | 89 % | 11 % | 0.2 % |
| The ten seals other than rat and serpent | 98 % | 1 % | 0.3 % |
| Serpent | 48 % | 52 % | 0 % |
| Rat | 35 % | 65 % | 0 % |

That set shows one person in one room, and the zoom level was tuned on it, so
expect different numbers for your hands and lighting. If a seal is not picked
up, keep both hands fully in frame, move back a little, or lower the threshold
with `--confidence 0.35`. Seals are logged to
`logs/seal3_events.csv`.

**Seals and signs together.** Regular signs use the same finger rules as
`main.py`. Those rules often mistake interlocked hands for "hello" or "OK", so a
seal always wins: a hand that touches a possible seal is not read as a sign. The
one-hand serpent, bird, horse and rat from `main.py` are left out here, because
v3 reads the real ones. Signs are logged to `logs/gesture_events.csv`.

### Press keys with your hands

Every seal and sign in v3 can press a key or mouse button, on Windows and Linux.
The first run creates `keys.ini` in the folder you start the app from. Open it in
any text editor and fill in the signs you want:

```ini
[keys]
ok = space
hello = playpause
tiger = ctrl+shift+m
dragon = hold w
```

`ok = space` presses once each time you make the sign; `hold` keeps the key down
until you stop. The file lists every key name and has two timing settings: raise
`delay` if keys go off by accident.

**No restart needed:** save `keys.ini` while GestureCam runs and the new keys and
macros apply within half a second. The window shows *keys.ini reloaded*, or how
many mistakes it found (the console says which lines). Only the camera number
needs a restart.

#### Macros

A sign can also play a keyboard macro: several keys with pauses in between.
Name it in a `[macros]` section, or write it straight into `[keys]`:

```ini
[macros]
greet = enter, wait 0.1, type "gg wp", enter
combo = q, wait 0.15, w, wait 0.15, e
dash =
    down shift
    hold w 0.8
    up shift

[keys]
ok = macro greet
tiger = macro combo
dragon = repeat dash
hello = f, wait 1, f
```

`macro greet` plays once each time you make the sign, `repeat dash` plays again
and again while you hold it, and `hello` shows a short macro written right in
`[keys]`. Comments must be on their own line, starting with `#`.

| Step | What it does |
| :--- | :--- |
| `q`, `ctrl+s` | press and let go, like a normal binding |
| `wait 0.5` / `wait 200ms` | pause (up to 60 s) |
| `hold w 1.5` | keep `w` down for 1.5 s |
| `down shift` … `up shift` | keep a key down across several steps |
| `type "gg wp"` | type text (plain US-keyboard characters) |

Steps are separated by commas or written on indented lines; put text with commas
in `"quotes"`, and use `comma` for the comma key. A macro plays on its own
thread, so the camera never stutters, and finishes even if you drop the sign.
`repeat` stops as soon as the sign goes away. Anything a macro still holds at
the end is let go. `K` stops every running macro at once.

`type` sends key *positions* like everything else, so on a Slovak, German or
other non-US layout some characters come out differently (`y`/`z`, symbols).
Switch the system to the US layout while typing, or use plain keys instead.

- Keys go to whichever window is active, so click your game or player after
  starting GestureCam. `K` in the GestureCam window turns key presses off and on,
  `E` opens `keys.ini`.
- Letters mean the key in that *place* on a US keyboard, which is what games read.
- **Windows:** a program running as administrator only accepts keys if GestureCam
  runs as administrator too. Some anti-cheat systems block or penalize simulated
  keys, so check the rules before using this in online games.
- **Linux:** works on Wayland and X11 through `/dev/uinput`. If your user may not
  use it, the app prints the one-time fix. Installing Steam usually sets it up.

### Windows app

`GestureCam-Setup.exe` installs v3 as a normal Windows 10/11 app (64-bit), without
Python or an administrator password. Settings (`keys.ini`), logs and screenshots
are kept in `C:\Users\<you>\GestureCam`; press `E` in the app to edit your keys.
The installer is not signed, so Windows may warn about an unknown publisher:
choose **More info > Run anyway**.

To build it on Windows, run `main3.py` once so the models are downloaded, install
[Inno Setup](https://jrsoftware.org/isinfo.php), then:

```bat
pip install pyinstaller msvc-runtime
pyinstaller packaging/gesturecam.spec
ISCC packaging\installer.iss
```

The result is `dist\GestureCam-Setup.exe`.

The detector was trained by Kazuhito Takahashi for
[NARUTO-HandSignDetection](https://github.com/Kazuhito00/NARUTO-HandSignDetection)
(MIT licence).

An earlier experiment with 3-D hand-pose estimation (MMPose InterNet) lives on
the `feat/two-hand-mmpose` branch.

---

## 📁 Project layout

```text
gesturecam/
├── main.py                  # one-hand signs: CLI entry point + camera loop
├── main3.py                 # seals + signs: CLI entry point + camera loop
├── gesturecam/
│   ├── hand_tracker.py      # MediaPipe HandLandmarker wrapper (+ model download)
│   ├── gestures.py          # geometry, classifier, temporal smoother
│   ├── overlay.py           # skeleton, HUD, badges, toasts
│   ├── event_log.py         # debounced console + CSV logging
│   └── synthetic.py         # generated hands for tests / previews
├── paircam/
│   ├── detector.py          # whole-seal detector (+ model download)
│   ├── seals.py             # the seals the detector knows
│   ├── signs.py             # regular one-hand signs, blocked by seals
│   ├── bindings.py          # keys.ini: which sign presses which key, and when
│   ├── macros.py            # macro steps: parsing and playing them in the background
│   ├── keyboard.py          # sends the key presses on Windows and Linux
│   ├── hud.py               # seal box, ranking, badge
│   └── events.py            # debounced console + CSV logging
├── tests/
│   ├── test_gestures.py     # one-hand pipeline, no camera required
│   ├── test_keys.py         # key presses, nothing is really pressed
│   ├── test_macros.py       # macros, nothing is really pressed
│   └── test_paircam.py      # two-hand pipeline, no camera or model required
├── packaging/               # Windows app: PyInstaller + Inno Setup recipes, icon
├── scripts/
│   └── render_preview.py    # regenerates docs/preview.png
├── docs/                    # preview.png + preview_serpent.png
├── models/                  # downloaded on first run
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
Ran 67 tests in 1.92s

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

- [x] True two-hand seals (`main3.py`)
- [ ] Better rat and serpent detection
- [ ] More signs: thumbs up/down, peace, rock-on, heart
- [ ] YAML/JSON file for custom `Sign` rules (no code edits)
- [x] Signs press keys of your choice (`keys.ini`)
- [x] Keyboard macros with pauses, live-reloaded from `keys.ini`
- [ ] More gesture-triggered actions (OBS, HTTP webhook)
- [ ] Web dashboard reading the CSV log

---

## 📄 License

MIT — see [LICENSE](LICENSE). Have fun, and be nice with the middle finger. 🖕
