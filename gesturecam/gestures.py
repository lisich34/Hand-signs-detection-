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

Signs are declarative
---------------------
Every gesture is a :class:`Sign` entry in the ``SIGNS`` registry: which fingers
must be extended / folded, whether the thumb must be out, and optional windows
on derived features (``pinch``, ``spread``, ``index_middle_gap``).  Adding a
new hand sign means appending one ``Sign(...)`` — there are no if/else chains
to edit and no model to retrain.  The built-in set is a *hello* wave, the OK
sign, the middle finger and four solo Naruto seals (serpent, bird, horse, rat).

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
from typing import Deque, Dict, List, Mapping, Optional, Sequence, Tuple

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
# Gesture registry — add a new sign by appending one ``Sign`` entry.
# --------------------------------------------------------------------------- #
UNKNOWN = "unknown"

# Built-in keys, handy for imports/tests.
HELLO = "hello"
OK = "ok"
SERPENT = "serpent"
BIRD = "bird"
HORSE = "horse"
RAT = "rat"
MIDDLE = "middle"


@dataclass(frozen=True)
class FeatureRange:
    """Allowed window for a derived feature, expressed in palm units."""

    name: str
    low: float
    high: float


@dataclass(frozen=True)
class Sign:
    """Declarative description of one recognizable hand sign.

    ``up`` / ``down`` list the fingers that must be extended / folded,
    ``thumb`` optionally pins the thumb (``None`` = ignore it), and ``ranges``
    constrain derived features such as ``pinch``, ``spread`` or
    ``index_middle_gap``.  The first sign whose conditions all hold wins.
    """

    key: str
    label: str
    icon: str
    description: str
    up: Tuple[str, ...] = ()
    down: Tuple[str, ...] = ()
    thumb: Optional[bool] = None
    ranges: Tuple[FeatureRange, ...] = ()

    def match(
        self,
        analysis: "HandAnalysis",
        extended: float,
        folded: float,
    ) -> Optional[float]:
        """Return a confidence in [0, 1] when every condition holds, else None."""
        quality: List[float] = []

        for name in self.up:
            score = analysis.fingers[name]
            if score < extended:
                return None
            quality.append(_clamp01((score - extended) / (1.0 - extended)))

        for name in self.down:
            score = analysis.fingers[name]
            if score > folded:
                return None
            quality.append(_clamp01((folded - score) / folded))

        if self.thumb is not None:
            score = analysis.fingers["thumb"]
            if self.thumb:
                if score < extended:
                    return None
                quality.append(_clamp01((score - extended) / (1.0 - extended)))
            else:
                if score > folded:
                    return None
                quality.append(_clamp01((folded - score) / folded))

        for window in self.ranges:
            value = analysis.feature(window.name)
            if not window.low <= value <= window.high:
                return None
            centre = 0.5 * (window.low + window.high)
            half = max(0.5 * (window.high - window.low), 1e-6)
            quality.append(_clamp01(1.0 - 0.4 * abs(value - centre) / half))

        if not quality:
            return 0.5
        # A clear match lands around 0.95-1.0; a borderline one around 0.55.
        return 0.55 + 0.45 * (sum(quality) / len(quality))


# Naruto note: the canon seals are performed with TWO interlocked hands.  A
# single 21-landmark hand model cannot see through that occlusion, so each seal
# below is a distinct "solo" one-hand interpretation that keeps the spirit and
# is reliably trackable from a webcam.
SIGNS: Tuple[Sign, ...] = (
    # OK must be checked before HELLO: an OK sign also has four extended
    # fingers, the pinch window is what makes it distinct.
    Sign(
        key=OK,
        label="OK SIGN",
        icon="👌",
        description="thumb tip pinches the index tip, other three fingers up",
        up=("middle", "ring", "pinky"),
        ranges=(FeatureRange("pinch", 0.0, 0.42),),
    ),
    Sign(
        key=HELLO,
        label="HELLO",
        icon="👋",
        description="open palm facing the camera: all five fingers up and spread",
        up=("index", "middle", "ring", "pinky"),
        thumb=True,
        ranges=(
            FeatureRange("spread", 0.10, 0.70),
            FeatureRange("pinch", 0.45, 2.00),
        ),
    ),
    Sign(
        key=SERPENT,
        label="SERPENT",
        icon="🐍",
        description="index + middle together pointing up, ring + pinky folded",
        up=("index", "middle"),
        down=("ring", "pinky"),
        ranges=(FeatureRange("index_middle_gap", 0.0, 0.28),),
    ),
    Sign(
        key=BIRD,
        label="BIRD",
        icon="🐦",
        description="index + pinky pointing up, middle + ring folded",
        up=("index", "pinky"),
        down=("middle", "ring"),
    ),
    Sign(
        key=HORSE,
        label="HORSE",
        icon="🐴",
        description="index finger alone, pointing up",
        up=("index",),
        down=("middle", "ring", "pinky"),
    ),
    Sign(
        key=RAT,
        label="RAT",
        icon="🐭",
        description="index + middle + ring up, pinky folded",
        up=("index", "middle", "ring"),
        down=("pinky",),
    ),
    Sign(
        key=MIDDLE,
        label="MIDDLE FINGER",
        icon="🖕",
        description="middle finger up, index + ring + pinky folded",
        up=("middle",),
        down=("index", "ring", "pinky"),
    ),
)

GESTURE_KEYS: Tuple[str, ...] = tuple(sign.key for sign in SIGNS)

GESTURE_LABELS: Dict[str, str] = {sign.key: sign.label for sign in SIGNS}
GESTURE_LABELS[UNKNOWN] = "NO GESTURE"

# Emoji are only used for the console / README — OpenCV's Hershey fonts are
# ASCII-only, so the on-screen HUD sticks to ``GESTURE_LABELS``.
GESTURE_ICONS: Dict[str, str] = {sign.key: sign.icon for sign in SIGNS}
GESTURE_ICONS[UNKNOWN] = "·"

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
    """Cosine of the angle at ``b`` between ``ba`` and ``bc`` (-1 = straight)."""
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
    spread: float  # mean gap between adjacent fingertips, in palm units
    index_middle_gap: float  # index-tip <-> middle-tip distance, in palm units

    def feature(self, name: str) -> float:
        """Look up a finger score or a derived feature by name."""
        if name in self.fingers:
            return self.fingers[name]
        try:
            return float(getattr(self, name))
        except AttributeError as exc:  # pragma: no cover - developer error
            raise ValueError(f"unknown feature {name!r}") from exc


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
    """Matches hand geometry against a list of declarative :class:`Sign` rules.

    Pass ``signs=...`` to run a custom set (e.g. your own sign) without
    touching the built-in registry.
    """

    def __init__(
        self,
        *,
        extended_threshold: float = 0.60,
        folded_threshold: float = 0.50,
        signs: Sequence[Sign] = SIGNS,
    ) -> None:
        self.extended_threshold = extended_threshold
        self.folded_threshold = folded_threshold
        self.signs = tuple(signs)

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
        index_middle_gap = distance(points[INDEX_TIP], points[MIDDLE_TIP]) / palm
        spread = (
            index_middle_gap
            + distance(points[MIDDLE_TIP], points[RING_TIP]) / palm
            + distance(points[RING_TIP], points[PINKY_TIP]) / palm
        ) / 3.0

        return HandAnalysis(
            fingers=fingers,
            palm=palm,
            pinch=pinch,
            spread=spread,
            index_middle_gap=index_middle_gap,
        )

    # -- classification ---------------------------------------------------- #
    def classify(self, landmarks) -> GestureResult:
        analysis = self.analyze(landmarks)
        for sign in self.signs:
            confidence = sign.match(
                analysis, self.extended_threshold, self.folded_threshold
            )
            if confidence is not None:
                return GestureResult(sign.key, _clamp01(confidence), analysis.fingers)

        return unknown_result(analysis.fingers)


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
