#!/usr/bin/env python3
"""GestureCam — real-time hand-gesture recognition with OpenCV + MediaPipe.

Run ``python main.py`` for the live webcam demo. Press Q to quit.
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Optional, Sequence

import cv2

from gesturecam import __version__, overlay
from gesturecam.event_log import GestureEventLogger
from gesturecam.gestures import GestureRecognizer, GestureResult, GestureSmoother, UNKNOWN
from gesturecam.hand_tracker import HandTracker

CAPTURES_DIR = Path("captures")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="gesturecam",
        description="Real-time hand-gesture recognition (hello, OK, Naruto seals, middle finger).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--camera", type=int, default=0, help="webcam index (/dev/videoN on Linux)")
    parser.add_argument("--width", type=int, default=1280, help="requested capture width")
    parser.add_argument("--height", type=int, default=720, help="requested capture height")
    parser.add_argument("--max-hands", type=int, default=2, choices=(1, 2), help="hands to track")
    parser.add_argument("--no-mirror", action="store_true", help="do not flip the frame (selfie view)")
    parser.add_argument("--log-file", type=Path, default=Path("logs/gesture_events.csv"), help="CSV output path")
    parser.add_argument("--no-log", action="store_true", help="do not write CSV or print events")
    parser.add_argument("--min-detection-confidence", type=float, default=0.5)
    parser.add_argument("--min-tracking-confidence", type=float, default=0.5)
    parser.add_argument("--window-name", default="GestureCam")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return parser.parse_args(argv)


# --------------------------------------------------------------------------- #
# Camera / helpers
# --------------------------------------------------------------------------- #
def open_camera(index: int, width: int, height: int) -> cv2.VideoCapture:
    if sys.platform.startswith("linux"):
        backends = [cv2.CAP_V4L2, cv2.CAP_ANY]
    elif sys.platform == "win32":
        backends = [cv2.CAP_DSHOW, cv2.CAP_ANY]  # the default one can take half a minute to open
    else:
        backends = [cv2.CAP_ANY]
    for backend in backends:
        capture = cv2.VideoCapture(index, backend)
        if capture.isOpened():
            # Uncompressed 720p does not fit through USB 2 at 30 FPS; MJPG does.
            # Cameras without MJPG ignore this and keep their default format.
            capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            capture.set(cv2.CAP_PROP_FPS, 30)
            # One buffer makes the driver skip every frame that arrives while we process.
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 2)
            ok, frame = capture.read()
            if ok and frame is not None:
                return capture
            capture.release()
    raise RuntimeError(
        f"could not open camera {index}. Is it plugged in and not used by another app? "
        + (
            "Also check Windows Settings > Privacy > Camera: desktop apps must be allowed to use it."
            if sys.platform == "win32"
            else "On Linux try --camera 1 and check /dev/video*."
        )
    )


def make_console_safe() -> None:
    """Windows may use a code page without emoji; print "?" instead of crashing."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")


def save_screenshot(frame) -> Path:
    CAPTURES_DIR.mkdir(parents=True, exist_ok=True)
    path = CAPTURES_DIR / f"gesturecam_{datetime.now():%Y%m%d_%H%M%S}.png"
    cv2.imwrite(str(path), frame)
    print(f"saved screenshot -> {path}")
    return path


def print_banner(args: argparse.Namespace) -> None:
    print("-" * 64)
    print(f" GestureCam {__version__}  ·  OpenCV + MediaPipe")
    print(" gestures: 👋 hello · 👌 OK · 🐍 serpent · 🐦 bird · 🐴 horse · 🐭 rat · 🖕 middle")
    print(" keys: Q quit · M mirror · L logging · S screenshot · F fullscreen")
    if args.no_log:
        print(" logging: disabled (--no-log)")
    else:
        print(f" logging: {args.log_file}")
    print("-" * 64)


# --------------------------------------------------------------------------- #
# Main loop
# --------------------------------------------------------------------------- #
def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    make_console_safe()
    print_banner(args)

    try:
        capture = open_camera(args.camera, args.width, args.height)
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    logger = GestureEventLogger(
        None if args.no_log else args.log_file,
        console=not args.no_log,
    )

    try:
        tracker = HandTracker(
            max_hands=args.max_hands,
            min_detection_confidence=args.min_detection_confidence,
            min_presence_confidence=args.min_detection_confidence,
            min_tracking_confidence=args.min_tracking_confidence,
        )
    except RuntimeError as exc:
        capture.release()
        logger.close()
        print(f"error: {exc}", file=sys.stderr)
        return 1

    recognizer = GestureRecognizer()
    smoother = GestureSmoother()

    window = args.window_name
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.setWindowTitle(window, "GestureCam — OpenCV + MediaPipe")

    mirror = not args.no_mirror
    fullscreen = False
    fps = 0.0
    last_tick = time.perf_counter()
    toast: Optional[overlay.Toast] = None
    failures = 0

    try:
        while True:
            ok, frame = capture.read()
            if not ok or frame is None:
                failures += 1
                if failures > 60:
                    print("error: lost the camera stream.", file=sys.stderr)
                    return 1
                continue
            failures = 0

            if mirror:
                frame = cv2.flip(frame, 1)

            hands = tracker.process(frame)

            now = time.perf_counter()
            delta = max(now - last_tick, 1e-6)
            last_tick = now
            instant = 1.0 / delta
            fps = instant if fps == 0.0 else 0.9 * fps + 0.1 * instant

            primary: Optional[GestureResult] = None
            for hand in hands:
                track_key = hand.handedness if hand.handedness != "Unknown" else "Hand"
                result = smoother.update(track_key, recognizer.classify(hand.landmarks_px))
                overlay.draw_hand(frame, hand, result)

                event = logger.update(track_key, result)
                if event is not None:
                    toast = overlay.Toast(
                        f"{event.gesture}   |   {event.hand.lower()}",
                        overlay.GESTURE_COLORS.get(event.key, overlay.TEXT),
                        time.monotonic() + 1.6,
                    )

                if result.detected and result.stable:
                    if primary is None or result.confidence > primary.confidence:
                        primary = result

            if primary is None:
                primary = GestureResult(UNKNOWN, 0.0, {})

            overlay.draw_hud(
                frame,
                fps=fps,
                hand_count=len(hands),
                mirror=mirror,
                logging=logger.enabled,
                counts=logger.counts,
                primary=primary,
                toast=toast,
                log_path=logger.path,
            )

            cv2.imshow(window, frame)
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break

            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            if key == ord("m"):
                mirror = not mirror
            elif key == ord("l"):
                print(f"logging {'resumed' if logger.toggle() else 'paused'}")
            elif key == ord("s"):
                save_screenshot(frame)
            elif key == ord("f"):
                fullscreen = not fullscreen
                cv2.setWindowProperty(
                    window,
                    cv2.WND_PROP_FULLSCREEN,
                    cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL,
                )
    except KeyboardInterrupt:
        pass
    finally:
        capture.release()
        tracker.close()
        logger.close()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
