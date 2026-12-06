"""MediaPipe HandLandmarker wrapper (Tasks API).

The Tasks API replaced the old ``mp.solutions.hands`` API in MediaPipe 0.10.30+.
It needs a small model file (``hand_landmarker.task``), which is downloaded once
into ``models/`` on first run — or point ``GESTURECAM_MODEL`` at your own copy.
"""

from __future__ import annotations

import os
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np

# Keep the TFLite C++ logs quiet; must happen before mediapipe is imported.
os.environ.setdefault("GLOG_minloglevel", "2")

import mediapipe as mp  # noqa: E402  (env var above must be set first)
from mediapipe.tasks.python import vision  # noqa: E402

MODEL_FILENAME = "hand_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)


def default_model_path() -> Path:
    """Where the model lives: ``$GESTURECAM_MODEL`` or ``<repo>/models/``."""
    override = os.environ.get("GESTURECAM_MODEL")
    if override:
        return Path(override).expanduser()
    return Path(__file__).resolve().parents[1] / "models" / MODEL_FILENAME


def ensure_model(path: Optional[Path] = None, *, url: str = MODEL_URL) -> Path:
    """Return the model path, downloading it first if necessary."""
    target = Path(path) if path is not None else default_model_path()
    if target.is_file() and target.stat().st_size > 0:
        return target

    target.parent.mkdir(parents=True, exist_ok=True)
    print(f"[gesturecam] downloading hand landmark model -> {target} (~8 MB, once)")
    partial = target.with_suffix(target.suffix + ".part")
    try:
        with urllib.request.urlopen(url, timeout=60) as response, open(partial, "wb") as handle:
            while True:
                chunk = response.read(1 << 16)
                if not chunk:
                    break
                handle.write(chunk)
        partial.replace(target)
    except Exception as exc:  # noqa: BLE001 — re-raise with actionable advice
        partial.unlink(missing_ok=True)
        raise RuntimeError(
            "could not download the MediaPipe hand landmark model.\n"
            f"  url:    {url}\n"
            f"  target: {target}\n"
            "Download it manually to that path, or set GESTURECAM_MODEL to its location."
        ) from exc

    return target


@dataclass(frozen=True)
class Hand:
    """One detected hand, landmarks already converted to pixel coordinates."""

    landmarks_px: np.ndarray  # (21, 2) float32, x/y in frame pixels
    handedness: str  # "Left" / "Right" / "Unknown"
    score: float  # handedness confidence


class HandTracker:
    """Thin, stateful wrapper around ``mediapipe.tasks.vision.HandLandmarker``."""

    def __init__(
        self,
        model_path: Optional[Path] = None,
        *,
        max_hands: int = 2,
        min_detection_confidence: float = 0.5,
        min_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        if not 1 <= max_hands <= 2:
            raise ValueError("MediaPipe's hand landmarker supports 1 or 2 hands")

        self.model_path = ensure_model(Path(model_path) if model_path else None)
        options = vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(self.model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=max_hands,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._last_timestamp_ms = -1

    # ------------------------------------------------------------------ #
    def process(self, frame_bgr: np.ndarray) -> List[Hand]:
        """Detect hands in a BGR frame and return them with pixel landmarks."""
        height, width = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=np.ascontiguousarray(rgb),
        )

        timestamp_ms = max(self._last_timestamp_ms + 1, int(time.monotonic() * 1000))
        self._last_timestamp_ms = timestamp_ms
        result = self._landmarker.detect_for_video(mp_image, timestamp_ms)

        hands: List[Hand] = []
        for index, landmarks in enumerate(result.hand_landmarks):
            points = np.array(
                [(landmark.x * width, landmark.y * height) for landmark in landmarks],
                dtype=np.float32,
            )
            label, score = "Unknown", 0.0
            if index < len(result.handedness) and result.handedness[index]:
                category = result.handedness[index][0]
                label = category.category_name or "Unknown"
                score = float(category.score)
            hands.append(Hand(landmarks_px=points, handedness=label, score=score))

        return hands

    # ------------------------------------------------------------------ #
    def close(self) -> None:
        landmarker = getattr(self, "_landmarker", None)
        if landmarker is not None:
            landmarker.close()
            self._landmarker = None

    def __enter__(self) -> "HandTracker":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()
