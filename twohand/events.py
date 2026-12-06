"""Debounced logging of recognized two-hand seals (console + CSV)."""

from __future__ import annotations

import csv
import sys
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional, TextIO

CSV_FIELDS = ("timestamp_iso", "seal", "confidence", "held_seconds", "session_count")


@dataclass(frozen=True)
class SealEvent:
    seal: str
    confidence: float
    held_seconds: float
    session_count: int
    timestamp_iso: str


class SealEventLogger:
    """Logs a seal once it has been held for ``min_hold`` seconds."""

    def __init__(
        self,
        path: Optional[Path] = None,
        *,
        min_hold: float = 0.30,
        repeat_after: float = 4.0,
        console: bool = True,
    ) -> None:
        self.path = Path(path).expanduser() if path is not None else None
        self.min_hold = float(min_hold)
        self.repeat_after = float(repeat_after)
        self.console = bool(console)

        self.counts: Counter[str] = Counter()
        self._current: Optional[str] = None
        self._since = 0.0
        self._last_logged: Dict[str, float] = {}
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
                print(f"[twohand] warning: cannot open log file {self.path}: {exc}", file=sys.stderr)
                self.path = None
                self._handle = None
                self._writer = None

    # ------------------------------------------------------------------ #
    @property
    def enabled(self) -> bool:
        return not self._muted

    def toggle(self) -> bool:
        self._muted = not self._muted
        if self._muted:
            self._current = None
        return not self._muted

    # ------------------------------------------------------------------ #
    def update(self, seal: Optional[str], confidence: float, now: Optional[float] = None) -> Optional[SealEvent]:
        """Feed the (smoothed) seal for this frame; returns a new event if logged."""
        if self._muted:
            return None

        now = time.monotonic() if now is None else now

        if seal is None:
            self._current = None
            return None

        if seal != self._current:
            self._current = seal
            self._since = now
            return None

        held = now - self._since
        if held < self.min_hold:
            return None

        last = self._last_logged.get(seal)
        if last is not None and now - last < self.repeat_after:
            return None

        self._last_logged[seal] = now
        self.counts[seal] += 1
        wall = datetime.now()
        event = SealEvent(
            seal=seal,
            confidence=float(confidence),
            held_seconds=held,
            session_count=self.counts[seal],
            timestamp_iso=wall.astimezone().isoformat(timespec="seconds"),
        )

        if self._writer is not None and self._handle is not None:
            self._writer.writerow(
                {
                    "timestamp_iso": event.timestamp_iso,
                    "seal": event.seal,
                    "confidence": f"{event.confidence:.3f}",
                    "held_seconds": f"{event.held_seconds:.2f}",
                    "session_count": event.session_count,
                }
            )
            self._handle.flush()

        if self.console:
            print(
                f"[{wall.strftime('%H:%M:%S')}] 🌀 {event.seal:<12} "
                f"{event.confidence:5.1%}  held {held:4.1f}s  total {event.session_count}",
                flush=True,
            )

        return event

    # ------------------------------------------------------------------ #
    def close(self) -> None:
        if self._handle is not None:
            self._handle.close()
            self._handle = None
            self._writer = None

    def __enter__(self) -> "SealEventLogger":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()
