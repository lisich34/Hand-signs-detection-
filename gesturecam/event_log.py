"""Debounced gesture event logging to the console and a CSV file.

A gesture is only recorded when it has been *held* for ``min_hold`` seconds,
and the same gesture is not repeated until ``repeat_after`` seconds have
passed — so holding a middle finger for a minute does not flood the log.
"""

from __future__ import annotations

import csv
import sys
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional, TextIO

from .gestures import GESTURE_ICONS, UNKNOWN, GestureResult

CSV_FIELDS = (
    "timestamp_iso",
    "gesture",
    "key",
    "hand",
    "confidence",
    "held_seconds",
    "session_count",
)


@dataclass(frozen=True)
class GestureEvent:
    """A single logged occurrence of a gesture."""

    key: str
    gesture: str
    hand: str
    confidence: float
    held_seconds: float
    session_count: int
    timestamp_iso: str
    timestamp: float


class GestureEventLogger:
    """Tracks stable gestures per hand and logs debounced events."""

    def __init__(
        self,
        path: Optional[Path] = None,
        *,
        min_hold: float = 0.25,
        repeat_after: float = 4.0,
        console: bool = True,
    ) -> None:
        self.path = Path(path).expanduser() if path is not None else None
        self.min_hold = float(min_hold)
        self.repeat_after = float(repeat_after)
        self.console = bool(console)

        self.counts: Counter[str] = Counter()
        self._tracked: Dict[str, tuple[str, float]] = {}  # hand -> (key, start time)
        self._last_logged: Dict[str, tuple[str, float]] = {}  # hand -> (key, time)
        self._muted = False

        self._handle: Optional[TextIO] = None
        self._writer: Optional[csv.DictWriter] = None
        if self.path is not None:
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                is_new = not self.path.exists() or self.path.stat().st_size == 0
                self._handle = self.path.open("a", newline="", encoding="utf-8")
                self._writer = csv.DictWriter(self._handle, fieldnames=CSV_FIELDS)
                if is_new:
                    self._writer.writeheader()
                    self._handle.flush()
            except OSError as exc:
                print(f"[gesturecam] warning: cannot open log file {self.path}: {exc}", file=sys.stderr)
                self.path = None
                self._handle = None
                self._writer = None

    # ------------------------------------------------------------------ #
    @property
    def enabled(self) -> bool:
        """Whether recording is currently active (toggled with the L key)."""
        return not self._muted

    def toggle(self) -> bool:
        """Pause / resume recording and return the new state."""
        self._muted = not self._muted
        if self._muted:
            self._tracked.clear()
        return not self._muted

    # ------------------------------------------------------------------ #
    def update(
        self,
        hand_key: str,
        result: GestureResult,
        now: Optional[float] = None,
    ) -> Optional[GestureEvent]:
        """Feed one smoothed result; returns an event if one was just logged."""
        if self._muted:
            return None

        if result.key == UNKNOWN or not result.stable:
            self._tracked.pop(hand_key, None)
            return None

        now = time.monotonic() if now is None else now

        tracked = self._tracked.get(hand_key)
        if tracked is None or tracked[0] != result.key:
            tracked = (result.key, now)
            self._tracked[hand_key] = tracked

        held = now - tracked[1]
        if held < self.min_hold:
            return None

        previous = self._last_logged.get(hand_key)
        if previous is not None:
            previous_key, previous_time = previous
            if previous_key == result.key and now - previous_time < self.repeat_after:
                return None

        return self._record(hand_key, result, held, now)

    # ------------------------------------------------------------------ #
    def _record(self, hand_key: str, result: GestureResult, held: float, now: float) -> GestureEvent:
        self.counts[result.key] += 1
        wall = datetime.now()
        event = GestureEvent(
            key=result.key,
            gesture=result.label,
            hand=hand_key,
            confidence=result.confidence,
            held_seconds=held,
            session_count=self.counts[result.key],
            timestamp_iso=wall.astimezone().isoformat(timespec="seconds"),
            timestamp=wall.timestamp(),
        )
        self._last_logged[hand_key] = (result.key, now)

        if self._writer is not None and self._handle is not None:
            self._writer.writerow(
                {
                    "timestamp_iso": event.timestamp_iso,
                    "gesture": event.gesture,
                    "key": event.key,
                    "hand": event.hand,
                    "confidence": f"{event.confidence:.3f}",
                    "held_seconds": f"{event.held_seconds:.2f}",
                    "session_count": event.session_count,
                }
            )
            self._handle.flush()

        if self.console:
            icon = GESTURE_ICONS.get(result.key, "·")
            stamp = wall.strftime("%H:%M:%S")
            print(
                f"[{stamp}] {icon}  {result.label:<14} {hand_key:<6} "
                f"{result.confidence:5.1%}  held {held:4.1f}s  "
                f"total {self.counts[result.key]}",
                flush=True,
            )

        return event

    # ------------------------------------------------------------------ #
    def close(self) -> None:
        if self._handle is not None:
            self._handle.close()
            self._handle = None
            self._writer = None

    def __enter__(self) -> "GestureEventLogger":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()
