"""Temporal smoothing for the InterNet output.

v1 looked stable because MediaPipe's HandLandmarker runs in VIDEO mode with an
internal motion model.  InterNet is a single-image model — every frame is an
independent guess, so holding still still jitters.  A **One-Euro filter** is the
standard fix: a low-pass filter with an adaptive cutoff that is low when the
signal is slow (jitter gets removed) and high when it moves fast (no lag).
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Dict, Tuple

import numpy as np

from .pose import TwoHandPose


def _alpha(dt: float, cutoff: float) -> float:
    radius = 2.0 * math.pi * cutoff * dt
    return radius / (radius + 1.0)


class OneEuroFilter:
    """Adaptive exponential smoothing (Casiez et al., 2012)."""

    def __init__(self, min_cutoff: float = 1.2, beta: float = 0.05, d_cutoff: float = 1.0) -> None:
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._value: float = 0.0
        self._dvalue: float = 0.0
        self._prev_t: float | None = None

    def __call__(self, value: float, t: float) -> float:
        if self._prev_t is None:
            self._prev_t = t
            self._value = value
            self._dvalue = 0.0
            return value

        dt = t - self._prev_t
        self._prev_t = t
        if dt <= 0.0:
            return self._value

        derivative = (value - self._value) / dt
        alpha_d = _alpha(dt, self.d_cutoff)
        self._dvalue = alpha_d * derivative + (1.0 - alpha_d) * self._dvalue

        cutoff = self.min_cutoff + self.beta * abs(self._dvalue)
        alpha = _alpha(dt, cutoff)
        self._value = alpha * value + (1.0 - alpha) * self._value
        return self._value


class PoseSmoother:
    """Applies one One-Euro filter per joint coordinate (42 joints x 3 dims)."""

    def __init__(self, min_cutoff: float = 1.2, beta: float = 0.05, d_cutoff: float = 1.0) -> None:
        self._params = dict(min_cutoff=min_cutoff, beta=beta, d_cutoff=d_cutoff)
        self._filters: Dict[Tuple[int, int, int], OneEuroFilter] = {}
        self._present = (False, False)

    def smooth(self, pose: TwoHandPose, t: float) -> TwoHandPose:
        """Return a temporally smoothed copy of ``pose``."""
        if pose is None:
            return None  # type: ignore[return-value]

        keypoints = np.asarray(pose.keypoints, dtype=np.float32).copy()
        for hand in (0, 1):
            if not pose.present[hand]:
                if self._present[hand]:
                    self._clear(hand)
                continue
            for joint in range(21):
                for dim in range(3):
                    key = (hand, joint, dim)
                    filt = self._filters.get(key)
                    if filt is None:
                        filt = self._filters[key] = OneEuroFilter(**self._params)
                    keypoints[hand * 21 + joint, dim] = filt(
                        float(pose.keypoints[hand * 21 + joint, dim]), t
                    )

        self._present = pose.present
        return replace(pose, keypoints=keypoints)

    def _clear(self, hand: int) -> None:
        for key in [key for key in self._filters if key[0] == hand]:
            self._filters.pop(key, None)

    def reset(self) -> None:
        self._filters.clear()
        self._present = (False, False)
