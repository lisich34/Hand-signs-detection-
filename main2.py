#!/usr/bin/env python3
"""GestureCam v2 — two-hand Naruto seal recognition with MMPose InterNet.

Workflow
--------
1. Record each seal once (about 9 seconds per seal)::

       python main2.py --record serpent
       python main2.py --record bird
       python main2.py --record horse
       python main2.py --record rat

2. Run live recognition::

       python main2.py

Press Q to quit. The model predicts both hands jointly in 3D, including the
interlocked, occluded poses that single-hand landmark models cannot resolve.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np

from gesturecam.gestures import UNKNOWN, GestureResult, GestureSmoother
from gesturecam.overlay import Toast
from twohand import __version__, overlay
from twohand.backend import DEFAULT_CHECKPOINT, InterNetBackend, default_roi, normalize_roi
from twohand.capture import open_camera, save_screenshot
from twohand.detect import HandDetector
from twohand.events import SealEventLogger
from twohand.features import SealLibrary, pose_vector
from twohand.roi import grow_box, union_box
from twohand.tracking import PoseSmoother


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="gesturecam2",
        description="Two-hand Naruto seal recognition (MMPose InterNet, 3D).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--no-mirror", action="store_true")
    parser.add_argument("--device", default="auto", help="auto, cpu or cuda:0")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--config", type=Path, default=None, help="override the vendored MMPose config")
    parser.add_argument("--templates", type=Path, default=Path("seal_templates/seals.npz"))
    parser.add_argument("--record", metavar="SEAL", default=None, help="record a seal, e.g. serpent")
    parser.add_argument("--samples", type=int, default=90, help="frames captured per seal")
    parser.add_argument("--threshold-scale", type=float, default=1.0, help="<1 stricter, >1 looser matching")
    parser.add_argument("--roi", type=_parse_roi, default=None, help="gesture zone as x,y,w,h (default: centred square)")
    parser.add_argument("--roi-size", type=float, default=0.70, help="centred gesture-zone side as a fraction of min(H, W)")
    parser.add_argument("--roi-mode", choices=("auto", "center", "fixed"), default="auto",
                        help="auto: MediaPipe finds the hands and crops to them; "
                             "center: fixed central square; fixed: --roi")
    parser.add_argument("--hand-detect-confidence", type=float, default=0.5, help="MediaPipe detection threshold")
    parser.add_argument("--min-hand-score", type=float, default=0.10, help="minimum mean joint confidence to trust a hand")
    parser.add_argument("--log-file", type=Path, default=Path("logs/seal_events.csv"))
    parser.add_argument("--no-log", action="store_true")
    parser.add_argument("--list", action="store_true", help="print recorded seals and exit")
    parser.add_argument("--window-name", default="GestureCam v2")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return parser.parse_args(argv)


def _parse_roi(value: str) -> Tuple[int, int, int, int]:
    parts = [part.strip() for part in value.split(",")]
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("expected x,y,w,h")
    try:
        x, y, w, h = (int(float(part)) for part in parts)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected four numbers: x,y,w,h") from exc
    return x, y, w, h


def print_banner(args: argparse.Namespace, library: SealLibrary) -> None:
    print("-" * 66)
    print(f" GestureCam v2 {__version__}  ·  MMPose InterNet · two-hand 3D")
    print(" pose: 42 joints · relative depth · left + right hand jointly")
    print(" keys: Q quit · M mirror · L logging · S screenshot · F fullscreen")
    known = ", ".join(library.names()) or "none — record one with --record <seal>"
    print(f" seals: {known}")
    print("-" * 66)


def _tick(state: SimpleNamespace) -> None:
    now = time.perf_counter()
    delta = max(now - state.last, 1e-6)
    state.last = now
    instant = 1.0 / delta
    state.fps = instant if state.fps == 0.0 else 0.9 * state.fps + 0.1 * instant


def _grab(capture, args, backend, detector, pose_smoother, state):
    """Read, mirror, detect hands, crop and run InterNet on one frame."""
    ok, frame = capture.read()
    if not ok or frame is None:
        return None
    if state.mirror:
        frame = cv2.flip(frame, 1)

    mode = args.roi_mode
    boxes = detector.boxes(frame) if (mode == "auto" and detector is not None) else []
    run_model = True

    if mode == "auto":
        if boxes:
            roi = normalize_roi(union_box(boxes, frame.shape, margin=0.45), frame.shape)
            # Smooth the crop itself a little so its edges don't jitter either.
            if state.last_roi is not None:
                roi = tuple(int(0.5 * new + 0.5 * old) for new, old in zip(roi, state.last_roi))
            state.last_roi = roi
            state.no_hand_frames = 0
        elif state.last_roi is not None and state.no_hand_frames < 30:
            # MediaPipe often loses interlocked hands for a few frames; keep
            # tracking the last known hand region instead of giving up.
            state.no_hand_frames += 1
            roi = normalize_roi(grow_box(state.last_roi, 1.03), frame.shape)
        else:
            # No hands have been seen for a while: skip the heavy model so
            # faces/backgrounds can never be mistaken for a seal.
            roi = normalize_roi(default_roi(frame, args.roi_size), frame.shape)
            state.last_roi = None
            run_model = False
    elif mode == "fixed" and args.roi is not None:
        roi = normalize_roi(args.roi, frame.shape)
    else:  # center
        roi = normalize_roi(default_roi(frame, args.roi_size), frame.shape)

    if not run_model:
        _tick(state)
        return frame, roi, None, None, boxes

    pose = backend.detect(frame, roi)
    if pose is not None:
        pose = pose_smoother.smooth(pose, time.monotonic())
    vector = pose_vector(pose) if pose is not None else None
    _tick(state)
    return frame, roi, pose, vector, boxes


def _handle_keys(window, frame, state, logger) -> Optional[bool]:
    """Process keyboard input. Returns True when the app should quit."""
    if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
        return True
    key = cv2.waitKey(1) & 0xFF
    if key in (27, ord("q")):
        return True
    if key == ord("m"):
        state.mirror = not state.mirror
    elif key == ord("l"):
        print(f"logging {'resumed' if logger.toggle() else 'paused'}")
    elif key == ord("s"):
        save_screenshot(frame)
    elif key == ord("f"):
        state.fullscreen = not state.fullscreen
        cv2.setWindowProperty(
            window,
            cv2.WND_PROP_FULLSCREEN,
            cv2.WINDOW_FULLSCREEN if state.fullscreen else cv2.WINDOW_NORMAL,
        )
    return None


def record_seal(capture, backend, detector, pose_smoother, library, logger, args, window, state) -> bool:
    """Capture ``--samples`` frames of one seal and store its template."""
    name = str(args.record).strip()
    if not name:
        print("error: --record needs a seal name", file=sys.stderr)
        return False

    print(f"recording '{name}' — hold the seal with BOTH hands inside the zone")
    countdown_end = time.monotonic() + 3.0
    collected: list[np.ndarray] = []
    toast = Toast("HOLD THE SEAL", overlay.seal_color(name), time.monotonic() + 30.0)
    scale = 1.0

    while True:
        grabbed = _grab(capture, args, backend, detector, pose_smoother, state)
        if grabbed is None:
            print("error: camera stream ended", file=sys.stderr)
            return False
        frame, roi, pose, vector, _boxes = grabbed
        scale = frame.shape[0] / 720.0

        remaining = countdown_end - time.monotonic()
        if remaining > 0:
            recording = dict(name=name, done=0, total=args.samples, countdown=remaining)
        else:
            if vector is not None:
                collected.append(vector)
            recording = dict(name=name, done=len(collected), total=args.samples, countdown=0)

        both = pose is not None and pose.both_hands
        overlay.draw_roi(frame, roi, scale, (150, 255, 190) if both else (90, 90, 255))
        if pose is not None:
            overlay.draw_pose(frame, pose, scale)
        overlay.draw_hud(
            frame,
            fps=state.fps,
            hand_count=(int(pose.present[0]) + int(pose.present[1])) if pose is not None else 0,
            inference_ms=pose.inference_ms if pose is not None else 0.0,
            template_count=len(library.names()),
            recording=recording,
            toast=toast,
        )
        if not both:
            overlay.text(
                frame,
                "SHOW BOTH HANDS",
                (frame.shape[1] // 2, int(frame.shape[0] * 0.86)),
                0.62 * scale,
                (90, 90, 255),
                thickness=2,
                align="center",
            )

        cv2.imshow(window, frame)
        if _handle_keys(window, frame, state, logger) is True:
            print("recording cancelled — nothing saved")
            return False

        if remaining <= 0 and len(collected) >= args.samples:
            break

    library.add(name, collected)
    path = library.save()
    threshold = library.thresholds[name]
    print(
        f"saved {len(collected)} samples for '{name}' -> {path}\n"
        f"  match threshold: {threshold:.2f}  (tune with --threshold-scale)"
    )
    return True


def run_live(capture, backend, detector, pose_smoother, library, logger, label_smoother, args, window, state) -> bool:
    toast = None

    while True:
        grabbed = _grab(capture, args, backend, detector, pose_smoother, state)
        if grabbed is None:
            print("error: camera stream ended", file=sys.stderr)
            return False
        frame, roi, pose, vector, _boxes = grabbed
        scale = frame.shape[0] / 720.0

        both = pose is not None and pose.both_hands
        hand_count = (int(pose.present[0]) + int(pose.present[1])) if pose is not None else 0

        has_templates = bool(library.names())
        match = library.match(vector, args.threshold_scale) if (vector is not None and has_templates) else None
        ranking = library.rank(vector, args.threshold_scale) if (vector is not None and has_templates) else []

        result = GestureResult(match.name if match else UNKNOWN, match.confidence if match else 0.0)
        smoothed = label_smoother.update("hands", result)
        stable = smoothed.detected and smoothed.stable

        event = logger.update(smoothed.key if stable else None, smoothed.confidence)
        if event is not None:
            toast = Toast(
                f"{event.seal.upper()}   |   logged",
                overlay.seal_color(event.seal),
                time.monotonic() + 1.6,
            )

        overlay.draw_roi(frame, roi, scale, (150, 255, 190) if both else (150, 150, 168))
        if pose is not None:
            overlay.draw_pose(frame, pose, scale)
        overlay.draw_hud(
            frame,
            fps=state.fps,
            hand_count=hand_count,
            inference_ms=pose.inference_ms if pose is not None else 0.0,
            raw_match=match,
            stable_seal=smoothed.key if stable else None,
            stable_confidence=smoothed.confidence if stable else 0.0,
            ranking=ranking,
            template_count=len(library.names()),
            toast=toast,
            log_path=logger.path,
        )

        cv2.imshow(window, frame)
        if _handle_keys(window, frame, state, logger) is True:
            return True


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    library = SealLibrary(args.templates)

    if args.list:
        if not library.names():
            print(f"no seals recorded yet in {args.templates}")
            print("record one with: python main2.py --record serpent")
            return 0
        print(f"seals in {args.templates}:")
        for name in library.names():
            print(f"  {name:<12} {library.sample_count(name):4d} samples   threshold {library.thresholds[name]:.2f}")
        return 0

    print_banner(args, library)

    try:
        backend = InterNetBackend(
            checkpoint=args.checkpoint,
            config=args.config,
            device=args.device,
            min_hand_score=args.min_hand_score,
        )
    except Exception as exc:  # noqa: BLE001 - setup issues get a friendly hint
        print(f"error: could not initialise MMPose InterNet: {exc}", file=sys.stderr)
        print("  see the 'v2 — two-hand seals' section of the README for setup", file=sys.stderr)
        return 1

    try:
        capture = open_camera(args.camera, args.width, args.height)
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    logger = SealEventLogger(None if args.no_log else args.log_file, console=not args.no_log)
    label_smoother = GestureSmoother()
    pose_smoother = PoseSmoother()

    detector = None
    if args.roi_mode == "auto":
        try:
            detector = HandDetector(min_detection_confidence=args.hand_detect_confidence)
        except Exception as exc:  # noqa: BLE001 - degrade to the centre zone
            print(f"warning: MediaPipe hand detector unavailable ({exc}); using centre ROI", file=sys.stderr)
            detector = None
            args.roi_mode = "center"

    state = SimpleNamespace(
        mirror=not args.no_mirror,
        fullscreen=False,
        fps=0.0,
        last=time.perf_counter(),
        last_roi=None,
        no_hand_frames=0,
    )

    window = args.window_name
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.setWindowTitle(window, "GestureCam v2 — two-hand seals (InterNet 3D)")

    try:
        if args.record:
            record_seal(capture, backend, detector, pose_smoother, library, logger, args, window, state)
        else:
            run_live(capture, backend, detector, pose_smoother, library, logger, label_smoother, args, window, state)
    except KeyboardInterrupt:
        pass
    finally:
        capture.release()
        backend.close()
        if detector is not None:
            detector.close()
        logger.close()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
