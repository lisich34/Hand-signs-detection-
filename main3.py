#!/usr/bin/env python3
"""GestureCam v3 - real two-hand Naruto seals plus regular one-hand signs.

    python main3.py                 # both
    python main3.py --mode seals    # only two-hand seals
    python main3.py --mode signs    # only regular signs

Each sign can press a key or play a keyboard macro: edit ``keys.ini`` (created on
first run).  Changes apply as soon as the file is saved.

No recording and no training: a pretrained detector knows the twelve zodiac seals
(plus the clap and mizunoe), and the v1 rules read hello, OK and middle finger.
See ``paircam/detector.py`` and ``paircam/signs.py`` for how it works.
"""

from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import List, Optional, Sequence

import cv2

from gesturecam.event_log import GestureEventLogger
from gesturecam.gestures import GESTURE_LABELS, GestureResult, GestureSmoother, unknown_result
from gesturecam.hand_tracker import HandTracker
from gesturecam.overlay import GESTURE_COLORS, Toast, draw_hand
from main import make_console_safe, open_camera, save_screenshot
from paircam import __version__, hud
from paircam.bindings import KeyPresser
from paircam.detector import SealDetector
from paircam.events import SealEventLogger
from paircam.keyboard import open_keyboard
from paircam.seals import JAPANESE, SEALS
from paircam.signs import REGULAR_SIGNS, SignReader

MODES = ("both", "seals", "signs")
NOTICE_COLOR = (255, 220, 120)  # BGR, light blue: the keys file was reloaded


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="gesturecam3",
        description="Two-hand Naruto seals and regular one-hand signs.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--mode", choices=MODES, default="both", help="what to look for (T switches while running)")
    parser.add_argument("--camera", type=int, default=None, help="webcam number (default: the one in the keys file)")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--no-mirror", action="store_true")
    parser.add_argument("--model", type=Path, default=None, help="custom detector .onnx (default: auto-download)")
    parser.add_argument("--confidence", type=float, default=0.5, help="minimum score to accept a seal")
    parser.add_argument("--log-file", type=Path, default=Path("logs/seal3_events.csv"), help="CSV log for seals")
    parser.add_argument("--sign-log-file", type=Path, default=Path("logs/gesture_events.csv"), help="CSV log for signs")
    parser.add_argument("--no-log", action="store_true", help="do not write the CSV logs")
    parser.add_argument("--keys-file", type=Path, default=Path("keys.ini"), help="which sign presses which key")
    parser.add_argument("--no-keys", action="store_true", help="never press any keys")
    parser.add_argument("--list", action="store_true", help="show the known seals and signs and exit")
    parser.add_argument("--window-name", default="GestureCam v3")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return parser.parse_args(argv)


def print_banner(args: argparse.Namespace) -> None:
    print("-" * 66)
    print(f" GestureCam v3 {__version__}  ·  two-hand seals + regular signs")
    print(" keys: Q quit · T mode · K key presses · E edit keys · M mirror · L logging · S screenshot · F fullscreen")
    print(f" seals: {', '.join(SEALS)}")
    print(f" signs: {', '.join(sign.label.lower() for sign in REGULAR_SIGNS)}")
    print(f" mode: {args.mode}")
    print(f" accepting seals scoring >= {args.confidence:.0%}")
    print("-" * 66)


def _tick(state: SimpleNamespace) -> None:
    now = time.perf_counter()
    instant = 1.0 / max(now - state.last, 1e-6)
    state.last = now
    state.fps = instant if state.fps == 0.0 else 0.9 * state.fps + 0.1 * instant


class Pipeline:
    """Everything that happens to a frame between the camera and the window."""

    def __init__(
        self,
        detector,
        tracker,
        seal_log,
        sign_log,
        *,
        mode: str = "both",
        min_confidence: float = 0.5,
        keys: Optional[KeyPresser] = None,
    ) -> None:
        self.detector = detector
        self.tracker = tracker
        self.seal_log = seal_log
        self.sign_log = sign_log
        self.mode = mode
        self.min_confidence = min_confidence
        self.keys = keys
        self.toast: Optional[Toast] = None
        self._worker = ThreadPoolExecutor(max_workers=1)
        self._reset()

    def _reset(self) -> None:
        self._seal_smoother = GestureSmoother()
        self._signs = SignReader()

    def next_mode(self) -> str:
        self.mode = MODES[(MODES.index(self.mode) + 1) % len(MODES)]
        self._reset()
        if self.keys is not None:
            self.keys.release_all()
        self.seal_log.update(None, 0.0)
        for track in ("Left", "Right", "Hand"):
            self.sign_log.update(track, unknown_result())
        return self.mode

    def toggle_logging(self) -> bool:
        self.sign_log.toggle()
        return self.seal_log.toggle()

    def close(self) -> None:
        if self.keys is not None:
            self.keys.close()
        self._worker.shutdown()
        self.tracker.close()
        self.seal_log.close()
        self.sign_log.close()

    def process(self, frame, fps: float = 0.0) -> List[str]:
        """Detect, smooth, log and draw; returns the stable seal or signs."""
        # Both networks release the GIL, so running them side by side is faster.
        # They must finish before anything is drawn on the frame they read.
        tracking = self._worker.submit(self.tracker.process, frame) if self.mode != "seals" else None
        detection = self.detector.detect(frame) if self.mode != "signs" else None
        hands = tracking.result() if tracking is not None else []

        accepted = detection is not None and detection.confidence >= self.min_confidence
        raw = GestureResult(detection.seal, detection.confidence) if accepted else unknown_result()
        seal = self._seal_smoother.update("seal", raw)
        seal_active = seal.detected and seal.stable

        event = self.seal_log.update(seal.key if seal_active else None, seal.confidence)
        if event is not None:
            self._announce(event.seal.upper(), hud.seal_color(event.seal), self.seal_log)

        readings, lost = self._signs.update(
            hands,
            seal_box=detection.box if detection is not None else None,
            seal_active=seal_active,
        )
        for track in lost:
            self.sign_log.update(track, unknown_result())
        for hand, track, result in readings:
            event = self.sign_log.update(track, result)
            if event is not None:
                self._announce(event.gesture, GESTURE_COLORS[event.key], self.sign_log)
            draw_hand(frame, hand, result)

        if detection is not None:
            hud.draw_detection(frame, detection, accepted=accepted)

        found = [(seal.key, seal.key.upper(), seal.confidence, hud.seal_color(seal.key))] if seal_active else []
        found += [
            (result.key, GESTURE_LABELS[result.key], result.confidence, GESTURE_COLORS[result.key])
            for _, _, result in readings
            if result.detected and result.stable
        ]
        best = max(found, key=lambda item: item[2], default=None)

        binding = None
        if self.keys is not None:
            for name, pressed in self.keys.update(key for key, *_ in found):
                print(f"{name} pressed {pressed}", flush=True)
            if self.keys.notice:
                self.toast = Toast(self.keys.notice, NOTICE_COLOR, time.monotonic() + 2.5)
                self.keys.notice = None
            if best is not None and self.keys.enabled:
                binding = self.keys.config.bindings.get(best[0])
        hud.draw_hud(
            frame,
            fps=fps,
            mode=self.mode,
            badge=best[1:] if best is not None else None,
            badge_note=f"key: {binding}" if binding is not None else "",
            keys_status=self.keys.status() if self.keys is not None else "",
            ranking=detection.ranking if detection is not None else (),
            toast=self.toast,
            log_path=self.seal_log.path.parent if self.seal_log.path else None,
            log_enabled=self.seal_log.enabled,
        )
        return [label for _, label, _, _ in found]

    def _announce(self, label: str, color, logger) -> None:
        suffix = "logged" if logger.path else "detected"
        self.toast = Toast(f"{label}   |   {suffix}", color, time.monotonic() + 1.6)


def _handle_keys(window, frame, state, pipeline) -> bool:
    """Process one key press; returns True when the user wants to quit."""
    key = cv2.waitKey(1) & 0xFF
    if pipeline.keys is not None and pipeline.keys.echoing():
        key = 0xFF  # our own window has the focus and is receiving the keys we send
    if key in (27, ord("q")) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
        return True
    if key == ord("k") and pipeline.keys is not None:
        print(f"key presses {'on' if pipeline.keys.toggle() else 'off'}")
    elif key == ord("e") and pipeline.keys is not None:
        pipeline.keys.open_settings()
    elif key == ord("t"):
        print(f"mode: {pipeline.next_mode()}")
    elif key == ord("m"):
        state.mirror = not state.mirror
    elif key == ord("l"):
        print(f"logging {'resumed' if pipeline.toggle_logging() else 'paused'}")
    elif key == ord("s"):
        save_screenshot(frame)
    elif key == ord("f"):
        state.fullscreen = not state.fullscreen
        cv2.setWindowProperty(
            window,
            cv2.WND_PROP_FULLSCREEN,
            cv2.WINDOW_FULLSCREEN if state.fullscreen else cv2.WINDOW_NORMAL,
        )
    return False


def run_live(capture, pipeline, window, state) -> int:
    while True:
        ok, frame = capture.read()
        if not ok or frame is None:
            print("error: camera stream ended", file=sys.stderr)
            return 1
        if state.mirror:
            frame = cv2.flip(frame, 1)

        pipeline.process(frame, state.fps)
        cv2.imshow(window, frame)
        if _handle_keys(window, frame, state, pipeline):
            return 0
        _tick(state)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    make_console_safe()

    if args.list:
        print("two-hand seals:")
        for name in SEALS:
            print(f"  {name:<14} {JAPANESE[name]}")
        print("regular signs:")
        for sign in REGULAR_SIGNS:
            print(f"  {sign.key:<14} {sign.description}")
        return 0

    print_banner(args)
    keys = None
    if not args.no_keys:
        try:
            keys = KeyPresser(open_keyboard(), path=args.keys_file)
        except (RuntimeError, OSError) as exc:
            print(f"warning: signs will not press keys: {exc}", file=sys.stderr)
    if args.camera is None:
        args.camera = keys.config.camera if keys is not None else 0

    cv2.namedWindow(args.window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(args.window_name, args.width, args.height)
    cv2.imshow(args.window_name, hud.starting_screen(args.width, args.height))
    cv2.waitKey(50)

    capture = None
    try:
        detector = SealDetector(args.model)
        capture = open_camera(args.camera, args.width, args.height)
        tracker = HandTracker()
    except RuntimeError as exc:
        if capture is not None:
            capture.release()
        if keys is not None:
            keys.close()
        cv2.destroyAllWindows()
        print(f"error: {exc}", file=sys.stderr)
        return 1

    pipeline = Pipeline(
        detector,
        tracker,
        SealEventLogger(None if args.no_log else args.log_file),
        GestureEventLogger(None if args.no_log else args.sign_log_file),
        mode=args.mode,
        min_confidence=args.confidence,
        keys=keys,
    )
    state = SimpleNamespace(mirror=not args.no_mirror, fullscreen=False, fps=0.0, last=time.perf_counter())

    try:
        return run_live(capture, pipeline, args.window_name, state)
    except KeyboardInterrupt:
        return 0
    finally:
        capture.release()
        pipeline.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    raise SystemExit(main())
