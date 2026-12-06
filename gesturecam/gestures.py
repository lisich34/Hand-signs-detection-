"""Geometric hand-gesture classification from MediaPipe's 21 hand landmarks.

The module is deliberately free of OpenCV / MediaPipe imports: every rule is
pure NumPy on an ``(21, 2)`` array of pixel coordinates, so the classifiers can
be unit-tested with synthetic hands (see ``gesturecam.synthetic``).

How a finger is scored
----------------------
Each finger gets a continuous "extension score" in ``[0, 1]`` (0 = fully
curled into the palm, 1 = fully extended).  The score blends two independent
cues so it survives rotation and works with a single RGB camera:

* **Straightness** — the two middle joints of an extended finger form a
  nearly straight line, i.e. the angle at each joint is ~180 degrees and its
  cosine is ~-1.  Bending the finger makes the cosine climb towards +1, so the
  cue is ``-mean_cosine``.
* **Reach** — distance between the fingertip and the finger's knuckle divided
  by the palm size.  An extended finger reaches roughly one palm-length away
  from its knuckle; a curled one collapses to a few centimetres.

Classification rules
--------------------
``OK``      thumb tip pinches the index tip and the other three fingers are up.
``MIDDLE``  middle finger up while index / ring / pinky are folded.
``FLAT``    all four fingers up (thumb is optional).
anything else -> ``unknown``.

Landmark layout (MediaPipe hand model)::

    0  wrist
    1-4    thumb  (CMC, MCP, IP, TIP)
    5-8    index  (MCP, PIP, DIP, TIP)
    9-12   middle (MCP, PIP, DIP, TIP)
    13-16  ring   (MCP, PIP, DIP, TIP)
    17-20  pinky  (MCP, PIP, DIP, TIP)
"""

from __future__ import annotations

from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field, replace
from typing import Deque, Dict, Mapping, Optional

import numpy as np

# --------------------------------------------------------------------------- #
# Landmark indices
# --------------------------------------------------------------------------- #
WRIST = 0

THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20

FINGERS = ("thumb", "index", "middle", "ring", "pinky")

# --------------------------------------------------------------------------- #
# Gesture keys / presentation strings
# --------------------------------------------------------------------------- #
FLAT = "flat"
OK = "ok"
MIDDLE = "middle"
UNKNOWN = "unknown"

GESTURE_KEYS = (FLAT, OK, MIDDLE)

GESTURE_LABELS = {
    FLAT: "FLAT HAND",
    OK: "OK SIGN",
    MIDDLE: "MIDDLE FINGER",
    UNKNOWN: "NO GESTURE",
}

# Emoji are only used for the console / README — OpenCV's Hershey fonts are
# ASCII-only, so the on-screen HUD sticks to ``GESTURE_LABELS``.
GESTURE_ICONS = {FLAT: "✋", OK: "👌", MIDDLE: "🖕", UNKNOWN: "·"}

# (mcp, pip, dip, tip) for the four non-thumb fingers.
FINGER_JOINTS = {
    "index": (INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP),
    "middle": (MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP),
    "ring": (RING_MCP, RING_PIP, RING_DIP, RING_TIP),
    "pinky": (PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP),
}


# --------------------------------------------------------------------------- #
# Small geometry helpers
# --------------------------------------------------------------------------- #
def _clamp01(value: float) -> float:
    if value < 0.0:
        return 0.0
    if value > 1.0:
        return 1.0
    return float(value)


def _as_points(landmarks) -> np.ndarray:
    """Validate and convert landmarks to a ``(21, 2)`` float32 array."""
    points = np.asarray(landmarks, dtype=np.float32)
    if points.shape != (21, 2):
        raise ValueError(f"expected landmarks with shape (21, 2), got {points.shape}")
    return points


def distance(a, b) -> float:
    """Euclidean distance between two 2-D points."""
    return float(np.linalg.norm(np.asarray(a, dtype=np.float32) - np.asarray(b, dtype=np.float32)))


def angle_cosine(a, b, c) -> float:
    """Cosine of the angle at ``b`` between ``ba`` and ``bc`` (+1 = straight)."""
    first = np.asarray(a, dtype=np.float32) - np.asarray(b, dtype=np.float32)
    second = np.asarray(c, dtype=np.float32) - np.asarray(b, dtype=np.float32)
    norm = float(np.linalg.norm(first) * np.linalg.norm(second))
    if norm < 1e-6:
        return 0.0
    return float(np.dot(first, second) / norm)


def palm_size(landmarks) -> float:
    """Reference length of the hand (wrist -> middle knuckle), in pixels."""
    points = _as_points(landmarks)
    size = distance(points[WRIST], points[MIDDLE_MCP])
    if size < 1e-6:  # degenerate detection — fall back to knuckle spread
        size = 0.5 * (
            distance(points[INDEX_MCP], points[PINKY_MCP])
            + distance(points[THUMB_CMC], points[PINKY_MCP])
        )
    return max(size, 1e-6)


def _finger_score(points: np.ndarray, mcp: int, pip: int, dip: int, tip: int, palm: float) -> float:
    # angle_cosine is +1 for a folded joint and -1 for a straight one.
    bend = 0.5 * (
        angle_cosine(points[mcp], points[pip], points[dip])
        + angle_cosine(points[pip], points[dip], points[tip])
    )
    straight = -bend
    reach = distance(points[tip], points[mcp]) / palm

    straight_score = _clamp01((straight - 0.15) / 0.75)
    reach_score = _clamp01((reach - 0.45) / 0.45)

    # Reach is weighted higher: from a front-facing camera a curled finger can
    # still look "straight" in 2-D, but it never reaches far from its knuckle.
    return _clamp01(0.35 * straight_score + 0.65 * reach_score)


def _thumb_score(points: np.ndarray, palm: float) -> float:
    straight = -angle_cosine(points[THUMB_MCP], points[THUMB_IP], points[THUMB_TIP])
    spread = distance(points[THUMB_TIP], points[INDEX_MCP]) / palm

    straight_score = _clamp01((straight - 0.20) / 0.60)
    spread_score = _clamp01((spread - 0.25) / 0.30)

    return _clamp01(0.55 * spread_score + 0.45 * straight_score)


# --------------------------------------------------------------------------- #
# Results
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class HandAnalysis:
    """Raw geometric measurements for one hand."""

    fingers: Dict[str, float]  # extension score 0..1 per finger
    palm: float
    pinch: float  # thumb-tip <-> index-tip distance, in palm units


@dataclass(frozen=True)
class GestureResult:
    """Classification output for one hand in one frame."""

    key: str
    confidence: float
    fingers: Dict[str, float] = field(default_factory=dict)
    stable: bool = True  # set by GestureSmoother once enough votes agree

    @property
    def label(self) -> str:
        return GESTURE_LABELS.get(self.key, GESTURE_LABELS[UNKNOWN])

    @property
    def detected(self) -> bool:
        return self.key != UNKNOWN

    def with_stability(self, stable: bool) -> "GestureResult":
        return replace(self, stable=stable)


def unknown_result(fingers: Optional[Mapping[str, float]] = None) -> GestureResult:
    """Convenience constructor for the ``unknown`` gesture."""
    return GestureResult(UNKNOWN, 0.0, dict(fingers or {}))


# --------------------------------------------------------------------------- #
# Classifier
# --------------------------------------------------------------------------- #
class GestureRecognizer:
    """Rule-based classifier for flat hand, OK sign and middle finger."""

    def __init__(
        self,
        *,
        pinch_threshold: float = 0.42,
        extended_threshold: float = 0.60,
        folded_threshold: float = 0.50,
    ) -> None:
        self.pinch_threshold = pinch_threshold
        self.extended_threshold = extended_threshold
        self.folded_threshold = folded_threshold

    # -- measurements ------------------------------------------------------ #
    def analyze(self, landmarks) -> HandAnalysis:
        points = _as_points(landmarks)
        palm = palm_size(points)

        fingers = {
            name: _finger_score(points, *joints, palm)
            for name, joints in FINGER_JOINTS.items()
        }
        fingers["thumb"] = _thumb_score(points, palm)
        pinch = distance(points[THUMB_TIP], points[INDEX_TIP]) / palm

        return HandAnalysis(fingers=fingers, palm=palm, pinch=pinch)

    # -- classification ---------------------------------------------------- #
    def classify(self, landmarks) -> GestureResult:
        analysis = self.analyze(landmarks)
        scores = analysis.fingers
        extended = self.extended_threshold
        folded = self.folded_threshold

        # 1) OK sign — thumb and index pinch, other three fingers extended.
        other_three = min(scores["middle"], scores["ring"], scores["pinky"])
        if analysis.pinch <= self.pinch_threshold and other_three >= extended:
            closeness = 1.0 - analysis.pinch / self.pinch_threshold
            confidence = 0.45 + 0.35 * closeness + 0.20 * other_three
            return GestureResult(OK, _clamp01(confidence), scores)

        # 2) Middle finger — middle extended, the rest folded.
        folded_others = max(scores["index"], scores["ring"], scores["pinky"])
        if scores["middle"] >= extended and folded_others <= folded:
            confidence = 0.55 * scores["middle"] + 0.45 * (1.0 - folded_others)
            return GestureResult(MIDDLE, _clamp01(confidence), scores)

        # 3) Flat / open hand — all four fingers extended.
        four = (scores["index"], scores["middle"], scores["ring"], scores["pinky"])
        if min(four) >= extended:
            confidence = 0.80 * (sum(four) / 4.0) + 0.20 * scores["thumb"]
            return GestureResult(FLAT, _clamp01(confidence), scores)

        return unknown_result(scores)


# --------------------------------------------------------------------------- #
# Temporal smoothing
# --------------------------------------------------------------------------- #
class GestureSmoother:
    """Majority vote over the last N frames, tracked per hand.

    Raw per-frame classification flickers.  A gesture is only reported as
    ``stable`` once at least ``min_votes`` of the last ``window`` frames agree,
    which also feeds the debounced logger so it never spams the CSV.
    """

    def __init__(self, window: int = 7, min_votes: int = 4) -> None:
        if window < 1:
            raise ValueError("window must be >= 1")
        if not 1 <= min_votes <= window:
            raise ValueError("min_votes must be between 1 and window")

        self.window = window
        self.min_votes = min_votes
        self._buffers: Dict[str, Deque[GestureResult]] = defaultdict(
            lambda: deque(maxlen=self.window)
        )

    def update(self, track_key: str, result: GestureResult) -> GestureResult:
        buffer = self._buffers[track_key]
        buffer.append(result)

        counts = Counter(item.key for item in buffer)
        best_votes = max(counts.values())
        if best_votes >= self.min_votes:
            tied = [key for key, votes in counts.items() if votes == best_votes]
            # Break ties in favour of the newest frame.
            key = result.key if result.key in tied else tied[0]
        else:
            key = result.key

        chosen = result
        if chosen.key != key:
            for item in reversed(buffer):
                if item.key == key:
                    chosen = item
                    break

        return chosen.with_stability(counts.get(key, 0) >= self.min_votes)

    def forget(self, track_key: str) -> None:
        self._buffers.pop(track_key, None)

    def reset(self) -> None:
        self._buffers.clear()
