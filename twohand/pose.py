"""Torch-free data types shared by the v2 pipeline and its tests."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass(frozen=True)
class TwoHandPose:
    """InterNet output for one frame.

    ``keypoints`` is ``(42, 3)`` in frame pixel coordinates: rows 0-20 are the
    left hand (wrist first, MediaPipe layout), rows 21-41 the right hand.  The
    third column is the model's relative depth, on the same scale as pixels.
    """

    keypoints: np.ndarray
    scores: np.ndarray  # (42,) in [0, 1]
    present: Tuple[bool, bool]  # (left, right)
    inference_ms: float = 0.0

    def hand(self, index: int) -> np.ndarray:
        """Return the 21 joints of hand ``0`` (left) or ``1`` (right)."""
        if index not in (0, 1):
            raise ValueError("hand index must be 0 (left) or 1 (right)")
        return self.keypoints[index * 21 : (index + 1) * 21]

    @property
    def both_hands(self) -> bool:
        return self.present[0] and self.present[1]
