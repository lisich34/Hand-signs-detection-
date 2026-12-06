"""Render ``docs/preview.png`` — a demo image without a webcam.

Run from the repo root::

    python scripts/render_preview.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gesturecam import overlay, synthetic  # noqa: E402
from gesturecam.gestures import GestureRecognizer  # noqa: E402
from gesturecam.hand_tracker import Hand  # noqa: E402

WIDTH, HEIGHT = 1280, 720


def make_background() -> np.ndarray:
    """Dark, purple-ish "webcam" frame with a soft vignette and bokeh dots."""
    rng = np.random.default_rng(7)

    ys = np.linspace(0.0, 1.0, HEIGHT, dtype=np.float32)[:, None, None]
    xs = np.linspace(0.0, 1.0, WIDTH, dtype=np.float32)[None, :, None]
    top = np.array([56, 30, 44], dtype=np.float32)  # BGR
    bottom = np.array([22, 18, 34], dtype=np.float32)
    frame = top * (1.0 - ys) + bottom * ys
    frame = np.broadcast_to(frame, (HEIGHT, WIDTH, 3)).copy()

    # Subtle diagonal room light.
    frame += (xs * 14.0).astype(np.float32)

    # Vignette.
    cy, cx = HEIGHT / 2.0, WIDTH / 2.0
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
    radius = np.sqrt(((xx - cx) / cx) ** 2 + ((yy - cy) / cy) ** 2) / 1.41
    frame *= (1.0 - 0.55 * np.clip(radius, 0.0, 1.0)[..., None])

    # Bokeh.
    for _ in range(28):
        centre = (int(rng.integers(0, WIDTH)), int(rng.integers(0, HEIGHT)))
        colour = tuple(int(v) for v in rng.integers(60, 130, size=3))
        cv2.circle(frame, centre, int(rng.integers(6, 34)), colour, -1, cv2.LINE_AA)

    frame = cv2.GaussianBlur(frame, (0, 0), 9)
    noise = rng.normal(0.0, 2.5, size=frame.shape).astype(np.float32)
    frame = np.clip(frame + noise, 0, 255)

    # A hinted silhouette so it reads as a person in front of a camera.
    silhouette = np.zeros_like(frame)
    cv2.ellipse(silhouette, (WIDTH // 2, HEIGHT + 250), (420, 380), 0, 180, 360, (34, 26, 38), -1)
    cv2.ellipse(silhouette, (WIDTH // 2, 690), (300, 260), 0, 0, 360, (34, 26, 38), -1)
    frame += silhouette * 0.2

    return np.clip(frame, 0, 255).astype(np.uint8)


def render(filename: str, hand_array, handedness: str = "Right") -> None:
    """Draw one synthetic pose on a fake camera frame and save it to docs/."""
    recognizer = GestureRecognizer()
    result = recognizer.classify(hand_array)

    frame = make_background()
    hand = Hand(landmarks_px=hand_array, handedness=handedness, score=0.98)
    overlay.draw_hand(frame, hand, result)

    overlay.draw_hud(
        frame,
        fps=29.7,
        hand_count=1,
        mirror=True,
        logging=True,
        counts={"hello": 3, "ok": 1, "serpent": 2},
        primary=result,
        toast=overlay.Toast(
            f"{result.label}   |   {handedness.lower()}",
            overlay.GESTURE_COLORS.get(result.key, overlay.TEXT),
            time.monotonic() + 30.0,
        ),
        log_path="logs/gesture_events.csv",
    )

    out_dir = REPO_ROOT / "docs"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / filename
    cv2.imwrite(str(out_path), frame)
    print(f"wrote {out_path}  (gesture: {result.key}, confidence: {result.confidence:.0%})")


def main() -> int:
    render(
        "preview.png",
        synthetic.hello_hand(rotation=10.0, scale=158.0, center=(690.0, 500.0)),
    )
    render(
        "preview_serpent.png",
        synthetic.serpent_hand(rotation=4.0, scale=162.0, center=(700.0, 540.0)),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
