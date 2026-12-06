"""OpenCV drawing helpers: neon skeleton, HUD panels, gesture badges, toasts.

Everything is sized relative to ``frame_height / 720`` so the UI stays readable
from 480p laptop webcams up to 4K.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np

from .gestures import FINGERS, GESTURE_KEYS, GESTURE_LABELS, UNKNOWN, GestureResult

# --------------------------------------------------------------------------- #
# Palette (BGR — OpenCV order)
# --------------------------------------------------------------------------- #
TEXT = (240, 240, 248)
TEXT_DIM = (150, 150, 168)
WHITE_WARM = (235, 235, 245)
DARK = (24, 18, 30)
PANEL = (38, 28, 48)

FINGER_COLORS = {
    "thumb": (60, 170, 255),
    "index": (120, 255, 170),
    "middle": (255, 200, 80),
    "ring": (255, 120, 210),
    "pinky": (140, 140, 255),
}
PALM_COLOR = (200, 190, 255)

GESTURE_COLORS = {
    "hello": (150, 255, 190),
    "ok": (90, 205, 255),
    "serpent": (110, 230, 120),
    "bird": (255, 200, 120),
    "horse": (120, 160, 255),
    "rat": (255, 140, 220),
    "middle": (80, 90, 255),
    UNKNOWN: (160, 160, 172),
}

# Skeleton topology: (start, end) landmark indices.
FINGER_CHAINS = {
    "thumb": ((0, 1), (1, 2), (2, 3), (3, 4)),
    "index": ((0, 5), (5, 6), (6, 7), (7, 8)),
    "middle": ((0, 9), (9, 10), (10, 11), (11, 12)),
    "ring": ((0, 13), (13, 14), (14, 15), (15, 16)),
    "pinky": ((0, 17), (17, 18), (18, 19), (19, 20)),
}
PALM_LINKS = ((5, 9), (9, 13), (13, 17))

FINGERTIPS = (
    ("thumb", 4),
    ("index", 8),
    ("middle", 12),
    ("ring", 16),
    ("pinky", 20),
)


# --------------------------------------------------------------------------- #
# Primitives
# --------------------------------------------------------------------------- #
def _text_size(value: str, scale: float, thickness: int = 1, font: int = cv2.FONT_HERSHEY_DUPLEX):
    return cv2.getTextSize(value, font, scale, thickness)[0]


def text(
    frame: np.ndarray,
    value: str,
    org: Tuple[int, int],
    scale: float,
    color: Tuple[int, int, int],
    *,
    thickness: int = 1,
    align: str = "left",
    font: int = cv2.FONT_HERSHEY_DUPLEX,
    shadow: bool = True,
) -> None:
    """Draw Hershey text with optional alignment and a cheap drop shadow."""
    width, _ = _text_size(value, scale, thickness, font)
    x, y = int(org[0]), int(org[1])
    if align == "center":
        x -= width // 2
    elif align == "right":
        x -= width
    if shadow:
        cv2.putText(frame, value, (x + 2, y + 2), font, scale, (12, 8, 16), thickness + 1, cv2.LINE_AA)
    cv2.putText(frame, value, (x, y), font, scale, color, thickness, cv2.LINE_AA)


def _rounded_rect(img, p1, p2, color, radius: int, thickness: int = -1) -> None:
    """Filled (thickness < 0) or outlined rounded rectangle."""
    x1, y1 = int(p1[0]), int(p1[1])
    x2, y2 = int(p2[0]), int(p2[1])
    r = max(0, min(int(radius), (x2 - x1) // 2, (y2 - y1) // 2))

    if thickness < 0:
        if r == 0:
            cv2.rectangle(img, (x1, y1), (x2, y2), color, -1, cv2.LINE_AA)
            return
        cv2.rectangle(img, (x1 + r, y1), (x2 - r, y2), color, -1)
        cv2.rectangle(img, (x1, y1 + r), (x2, y2 - r), color, -1)
        for center in ((x1 + r, y1 + r), (x2 - r, y1 + r), (x1 + r, y2 - r), (x2 - r, y2 - r)):
            cv2.circle(img, center, r, color, -1, cv2.LINE_AA)
        return

    t = int(thickness)
    if r == 0:
        cv2.rectangle(img, (x1, y1), (x2, y2), color, t, cv2.LINE_AA)
        return
    cv2.line(img, (x1 + r, y1), (x2 - r, y1), color, t, cv2.LINE_AA)
    cv2.line(img, (x1 + r, y2), (x2 - r, y2), color, t, cv2.LINE_AA)
    cv2.line(img, (x1, y1 + r), (x1, y2 - r), color, t, cv2.LINE_AA)
    cv2.line(img, (x2, y1 + r), (x2, y2 - r), color, t, cv2.LINE_AA)
    cv2.ellipse(img, (x1 + r, y1 + r), (r, r), 180, 0, 90, color, t, cv2.LINE_AA)
    cv2.ellipse(img, (x2 - r, y1 + r), (r, r), 270, 0, 90, color, t, cv2.LINE_AA)
    cv2.ellipse(img, (x2 - r, y2 - r), (r, r), 0, 0, 90, color, t, cv2.LINE_AA)
    cv2.ellipse(img, (x1 + r, y2 - r), (r, r), 90, 0, 90, color, t, cv2.LINE_AA)


def panel(
    frame: np.ndarray,
    p1: Tuple[int, int],
    p2: Tuple[int, int],
    *,
    color: Tuple[int, int, int] = PANEL,
    alpha: float = 0.68,
    radius: int = 14,
) -> None:
    """Translucent rounded panel, blended in place."""
    height, width = frame.shape[:2]
    x1 = max(0, min(int(p1[0]), width - 1))
    y1 = max(0, min(int(p1[1]), height - 1))
    x2 = max(0, min(int(p2[0]), width - 1))
    y2 = max(0, min(int(p2[1]), height - 1))
    if x2 - x1 < 4 or y2 - y1 < 4:
        return

    roi = frame[y1:y2, x1:x2]
    overlay = roi.copy()
    _rounded_rect(overlay, (0, 0), (roi.shape[1] - 1, roi.shape[0] - 1), color, radius)
    cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0, roi)


# --------------------------------------------------------------------------- #
# Hand skeleton
# --------------------------------------------------------------------------- #
def _corner_brackets(frame: np.ndarray, box: Sequence[int], color, scale: float) -> None:
    x1, y1, x2, y2 = box
    height, width = frame.shape[:2]
    x1, y1 = max(x1, 0), max(y1, 0)
    x2, y2 = min(x2, width - 1), min(y2, height - 1)
    arm = max(10, int(24 * scale))
    thickness = max(2, int(3 * scale))

    for cx, cy, dx, dy in (
        (x1, y1, 1, 1),
        (x2, y1, -1, 1),
        (x1, y2, 1, -1),
        (x2, y2, -1, -1),
    ):
        cv2.line(frame, (cx, cy), (cx + dx * arm, cy), color, thickness, cv2.LINE_AA)
        cv2.line(frame, (cx, cy), (cx, cy + dy * arm), color, thickness, cv2.LINE_AA)


def draw_hand(frame: np.ndarray, hand, result: GestureResult) -> None:
    """Draw the glow skeleton, joints, fingertip rings and a label chip."""
    scale = frame.shape[0] / 720.0
    points_array = np.asarray(hand.landmarks_px, dtype=np.float32)
    points = [(int(round(float(x))), int(round(float(y)))) for x, y in points_array]

    recognized = result.detected and result.stable
    accent = GESTURE_COLORS.get(result.key, GESTURE_COLORS[UNKNOWN]) if recognized else TEXT_DIM

    links = []
    for finger, chain in FINGER_CHAINS.items():
        links.extend((start, end, FINGER_COLORS[finger]) for start, end in chain)
    links.extend((start, end, PALM_COLOR) for start, end in PALM_LINKS)

    shadow = (14, 10, 20)
    shadow_thickness = max(4, int(9 * scale))
    line_thickness = max(2, int(3 * scale))

    for start, end, _ in links:
        cv2.line(frame, points[start], points[end], shadow, shadow_thickness, cv2.LINE_AA)
    for start, end, color in links:
        cv2.line(frame, points[start], points[end], color, line_thickness, cv2.LINE_AA)

    for point in points:
        cv2.circle(frame, point, max(3, int(5 * scale)), shadow, -1, cv2.LINE_AA)
        cv2.circle(frame, point, max(2, int(2.2 * scale)), WHITE_WARM, -1, cv2.LINE_AA)

    for finger, tip_index in FINGERTIPS:
        cv2.circle(
            frame,
            points[tip_index],
            max(4, int(10 * scale)),
            FINGER_COLORS[finger],
            max(2, int(2 * scale)),
            cv2.LINE_AA,
        )

    bounding = int(24 * scale)
    x1 = min(x for x, _ in points) - bounding
    y1 = min(y for _, y in points) - bounding
    x2 = max(x for x, _ in points) + bounding
    y2 = max(y for _, y in points) + bounding
    _corner_brackets(frame, (x1, y1, x2, y2), accent, scale)

    # Label chip — handedness, and the gesture once it is stable.
    # NOTE: keep it ASCII, Hershey fonts render "·" as question marks.
    label = hand.handedness.upper()
    if recognized:
        label = f"{label}  |  {result.label}  {result.confidence:.0%}"
    label_scale = 0.42 * scale
    text_width, text_height = _text_size(label, label_scale, 1)
    chip_width = text_width + int(24 * scale)
    chip_height = text_height + int(16 * scale)
    chip_x = max(int(6 * scale), min(x1, frame.shape[1] - chip_width - int(6 * scale)))
    chip_y = y1 - chip_height - int(8 * scale)
    if chip_y < int(6 * scale):
        chip_y = min(y2 + int(8 * scale), frame.shape[0] - chip_height - int(6 * scale))

    panel(
        frame,
        (chip_x, chip_y),
        (chip_x + chip_width, chip_y + chip_height),
        color=accent if recognized else (46, 40, 56),
        alpha=0.92,
        radius=int(10 * scale),
    )
    text(
        frame,
        label,
        (chip_x + int(12 * scale), chip_y + chip_height // 2 + text_height // 2),
        label_scale,
        DARK if recognized else TEXT_DIM,
        shadow=False,
    )


# --------------------------------------------------------------------------- #
# Toast
# --------------------------------------------------------------------------- #
@dataclass
class Toast:
    """Short-lived confirmation shown when an event is logged."""

    value: str
    color: Tuple[int, int, int]
    expires: float

    def alive(self, now: Optional[float] = None) -> bool:
        return (time.monotonic() if now is None else now) < self.expires


def draw_toast(frame: np.ndarray, toast: Optional[Toast], now: Optional[float] = None) -> None:
    now = time.monotonic() if now is None else now
    if toast is None or not toast.alive(now):
        return

    scale = frame.shape[0] / 720.0
    fade = min(1.0, (toast.expires - now) / 0.35)
    text_width, text_height = _text_size(toast.value, 0.62 * scale, 2)
    width = text_width + int(56 * scale)
    height = text_height + int(28 * scale)
    x1 = (frame.shape[1] - width) // 2
    y1 = int(64 * scale)

    overlay = frame.copy()
    panel(
        overlay,
        (x1, y1),
        (x1 + width, y1 + height),
        color=toast.color,
        alpha=1.0,
        radius=height // 2,
    )
    cv2.addWeighted(overlay, fade, frame, 1.0 - fade, 0, frame)
    text(
        frame,
        toast.value,
        (frame.shape[1] // 2, y1 + height // 2 + text_height // 2),
        0.62 * scale,
        DARK,
        thickness=2,
        align="center",
        shadow=False,
    )


# --------------------------------------------------------------------------- #
# HUD
# --------------------------------------------------------------------------- #
def _finger_bars(frame, origin: Tuple[int, int], width: int, scores: Mapping[str, float], scale: float) -> None:
    step = width / float(len(FINGERS))
    bar_width = int(step * 0.62)
    for index, name in enumerate(FINGERS):
        x = int(origin[0] + index * step)
        y = int(origin[1])
        text(frame, name[0].upper(), (x, y), 0.36 * scale, TEXT_DIM, shadow=False)

        top = y + int(7 * scale)
        bottom = top + max(3, int(5 * scale))
        cv2.rectangle(frame, (x, top), (x + bar_width, bottom), (58, 50, 68), -1, cv2.LINE_AA)

        value = min(max(float(scores.get(name, 0.0)), 0.0), 1.0)
        filled = int(bar_width * value)
        if filled > 1:
            cv2.rectangle(frame, (x, top), (x + filled, bottom), FINGER_COLORS[name], -1, cv2.LINE_AA)


def draw_hud(
    frame: np.ndarray,
    *,
    fps: float,
    hand_count: int,
    mirror: bool,
    logging: bool,
    counts: Mapping[str, int],
    primary: GestureResult,
    toast: Optional[Toast] = None,
    log_path=None,
) -> None:
    """Draw the brand panel, session counters, gesture badge and key hints."""
    height, width = frame.shape[:2]
    scale = height / 720.0
    pad = int(16 * scale)

    # -- brand panel ------------------------------------------------------
    x1, y1 = pad, pad
    x2, y2 = x1 + int(300 * scale), y1 + int(100 * scale)
    panel(frame, (x1, y1), (x2, y2), alpha=0.66, radius=int(16 * scale))

    text(frame, "GESTURECAM", (x1 + int(18 * scale), y1 + int(36 * scale)), 0.68 * scale, TEXT, thickness=2)
    cv2.rectangle(
        frame,
        (x1 + int(18 * scale), y1 + int(46 * scale)),
        (x1 + int(104 * scale), y1 + int(49 * scale)),
        (150, 255, 190),
        -1,
        cv2.LINE_AA,
    )
    text(
        frame,
        "OpenCV + MediaPipe HandLandmarker",
        (x1 + int(18 * scale), y1 + int(82 * scale)),
        0.34 * scale,
        TEXT_DIM,
    )

    if fps >= 24:
        fps_color = (140, 255, 150)
    elif fps >= 15:
        fps_color = (90, 215, 255)
    else:
        fps_color = (90, 90, 255)
    text(frame, f"{fps:.1f}", (x2 - int(18 * scale), y1 + int(42 * scale)), 0.95 * scale, fps_color, thickness=2, align="right")
    text(frame, "FPS", (x2 - int(18 * scale), y1 + int(64 * scale)), 0.32 * scale, TEXT_DIM, align="right")

    # -- status chips ------------------------------------------------------
    chip_x, chip_y = x1, y2 + int(10 * scale)
    chips = (
        (f"MIRROR {'ON' if mirror else 'OFF'}", (150, 255, 190) if mirror else TEXT_DIM),
        (f"LOG {'ON' if logging else 'OFF'}", (150, 255, 190) if logging else TEXT_DIM),
        (f"HANDS {hand_count}", TEXT),
    )
    for value, color in chips:
        text_width, text_height = _text_size(value, 0.38 * scale, 1)
        chip_width = text_width + int(22 * scale)
        chip_height = text_height + int(14 * scale)
        panel(
            frame,
            (chip_x, chip_y),
            (chip_x + chip_width, chip_y + chip_height),
            alpha=0.55,
            radius=chip_height // 2,
        )
        text(
            frame,
            value,
            (chip_x + int(11 * scale), chip_y + chip_height // 2 + text_height // 2),
            0.38 * scale,
            color,
            shadow=False,
        )
        chip_x += chip_width + int(8 * scale)

    # -- session counters (top right) ---------------------------------------
    counters_width = int(228 * scale)
    counters_height = int(50 * scale) + len(GESTURE_KEYS) * int(26 * scale)
    cx2 = width - pad
    cx1 = cx2 - counters_width
    cy1 = pad
    cy2 = cy1 + counters_height
    panel(frame, (cx1, cy1), (cx2, cy2), alpha=0.66, radius=int(16 * scale))
    text(frame, "SESSION", (cx1 + int(16 * scale), cy1 + int(24 * scale)), 0.42 * scale, TEXT_DIM)
    row_y = cy1 + int(46 * scale)
    for key in GESTURE_KEYS:
        color = GESTURE_COLORS[key]
        cv2.circle(frame, (cx1 + int(20 * scale), row_y), max(2, int(4 * scale)), color, -1, cv2.LINE_AA)
        text(frame, GESTURE_LABELS[key], (cx1 + int(34 * scale), row_y + int(5 * scale)), 0.40 * scale, TEXT)
        text(
            frame,
            str(int(counts.get(key, 0))),
            (cx2 - int(16 * scale), row_y + int(5 * scale)),
            0.44 * scale,
            color,
            align="right",
        )
        row_y += int(26 * scale)

    # -- primary gesture badge (bottom left) --------------------------------
    hint_height = int(30 * scale)
    badge_x2 = pad + int(368 * scale)
    badge_y2 = height - pad - hint_height - int(10 * scale)
    badge_y1 = badge_y2 - int(122 * scale)
    badge_x1 = pad

    if primary.detected and primary.stable:
        badge_label = primary.label
        badge_color = GESTURE_COLORS.get(primary.key, TEXT)
    elif primary.detected:
        badge_label = "HOLD STEADY"
        badge_color = GESTURE_COLORS.get(primary.key, TEXT)
    elif hand_count == 0:
        badge_label = "SHOW YOUR HAND"
        badge_color = TEXT_DIM
    else:
        badge_label = "NO GESTURE"
        badge_color = TEXT_DIM

    panel(frame, (badge_x1, badge_y1), (badge_x2, badge_y2), alpha=0.74, radius=int(16 * scale))
    cv2.rectangle(
        frame,
        (badge_x1 + int(8 * scale), badge_y1 + int(10 * scale)),
        (badge_x1 + int(14 * scale), badge_y2 - int(10 * scale)),
        badge_color,
        -1,
        cv2.LINE_AA,
    )
    text(frame, badge_label, (badge_x1 + int(28 * scale), badge_y1 + int(50 * scale)), 0.92 * scale, badge_color, thickness=2)
    if primary.detected:
        text(
            frame,
            f"{primary.confidence:.0%}",
            (badge_x2 - int(18 * scale), badge_y1 + int(50 * scale)),
            0.78 * scale,
            TEXT,
            thickness=2,
            align="right",
        )
    _finger_bars(
        frame,
        (badge_x1 + int(28 * scale), badge_y1 + int(76 * scale)),
        badge_x2 - badge_x1 - int(56 * scale),
        primary.fingers,
        scale,
    )

    # -- key hints (bottom bar) ---------------------------------------------
    panel(
        frame,
        (pad, height - pad - hint_height),
        (width - pad, height - pad),
        alpha=0.55,
        radius=hint_height // 2,
    )
    hint = "Q quit    M mirror    L logging    S screenshot    F fullscreen"
    text(
        frame,
        hint,
        (width // 2, height - pad - hint_height // 2 + int(5 * scale)),
        0.40 * scale,
        TEXT_DIM,
        align="center",
        shadow=False,
    )

    if log_path is not None:
        text(
            frame,
            f"log: {log_path}",
            (width - pad - int(10 * scale), height - pad - hint_height - int(10 * scale)),
            0.36 * scale,
            TEXT_DIM,
            align="right",
        )

    # -- confirmation toast (drawn last so it sits on top) ------------------
    draw_toast(frame, toast)
