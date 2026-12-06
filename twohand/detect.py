"""MediaPipe hand detector that localizes the crop for InterNet.

InterNet was trained on hand-centric crops.  Running it on a big region of the
webcam frame has two bad effects: faces/background can be misread as hands, and
the real hands occupy only a few pixels of the 256x256 input, which makes every
frame jitter.  MediaPipe (already used by v1) is fast and robust, so we use it
as a *detector* and feed InterNet only the region that actually contains hands.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np

from gesturecam.hand_tracker import ensure_model
from .roi import Box


class HandDetector:
    """Wraps MediaPipe's HandLandmarker as a lightweight hand detector."""

    def __init__(
        self,
        model_path: Optional[Path] = None,
        *,
        min_detection_confidence: float = 0.5,
        min_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        import mediapipe as mp
        from mediapipe.tasks.python import vision

        model = ensure_model(Path(model_path) if model_path else None)
        options = vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._last_timestamp_ms = -1

    # ------------------------------------------------------------------ #
    def boxes(self, frame_bgr: np.ndarray) -> List[Box]:
        """Return pixel bounding boxes (x, y, w, h) for every detected hand."""
        import mediapipe as mp

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        timestamp_ms = max(self._last_timestamp_ms + 1, int(time.monotonic() * 1000))
        self._last_timestamp_ms = timestamp_ms
        result = self._landmarker.detect_for_video(mp_image, timestamp_ms)

        height, width = frame_bgr.shape[:2]
        boxes: List[Box] = []
        for landmarks in result.hand_landmarks:
            xs = [landmark.x for landmark in landmarks]
            ys = [landmark.y for landmark in landmarks]
            x1 = int(min(xs) * width)
            y1 = int(min(ys) * height)
            x2 = int(max(xs) * width)
            y2 = int(max(ys) * height)
            boxes.append((x1, y1, max(1, x2 - x1), max(1, y2 - y1)))
        return boxes

    # ------------------------------------------------------------------ #
    def close(self) -> None:
        landmarker = getattr(self, "_landmarker", None)
        if landmarker is not None:
            landmarker.close()
            self._landmarker = None

    def __enter__(self) -> "HandDetector":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()
