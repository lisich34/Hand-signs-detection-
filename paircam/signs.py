"""Regular one-hand signs inside v3, reusing the v1 tracker and rules.

Interlocked hands confuse finger tracking: on photos of real seals the v1 rules
report "hello" or "ok" more than 40 % of the time.  So a seal always wins - hands
that touch a possible seal are not read as signs at all.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np

from gesturecam.gestures import (
    HELLO,
    MIDDLE,
    OK,
    SIGNS,
    GestureRecognizer,
    GestureResult,
    GestureSmoother,
)

# v1 also has one-hand stand-ins called serpent, bird, horse and rat.  v3 reads
# the real seals, so those would only give two meanings to the same name.
REGULAR_SIGNS = tuple(sign for sign in SIGNS if sign.key in (OK, HELLO, MIDDLE))

Box = Tuple[int, int, int, int]


def touches(points: np.ndarray, box: Box) -> bool:
    """Whether the bounding box of ``points`` overlaps ``box``."""
    low, high = points.min(axis=0), points.max(axis=0)
    return bool(low[0] <= box[2] and high[0] >= box[0] and low[1] <= box[3] and high[1] >= box[1])


class SignReader:
    """Turns tracked hands into smoothed signs, one track per hand."""

    def __init__(self) -> None:
        self._recognizer = GestureRecognizer(signs=REGULAR_SIGNS)
        self._smoother = GestureSmoother()
        self._tracks: set[str] = set()

    def update(
        self,
        hands: Sequence,
        *,
        seal_box: Optional[Box] = None,
        seal_active: bool = False,
    ) -> Tuple[List[Tuple[object, str, GestureResult]], List[str]]:
        """Return ``(readings, lost)``.

        ``readings`` holds ``(hand, track, result)`` for every hand that is free
        of a seal; ``lost`` names the tracks that just ended.
        """
        readings = []
        for hand in hands:
            if seal_active or (seal_box is not None and touches(hand.landmarks_px, seal_box)):
                continue
            track = hand.handedness if hand.handedness != "Unknown" else "Hand"
            result = self._smoother.update(track, self._recognizer.classify(hand.landmarks_px))
            readings.append((hand, track, result))

        current = {track for _, track, _ in readings}
        lost = sorted(self._tracks - current)
        for track in lost:
            self._smoother.forget(track)
        self._tracks = current
        return readings, lost
