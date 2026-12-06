"""v3 HUD: seal box and scoreboard, reusing v1 primitives."""

from __future__ import annotations

import zlib
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np

from gesturecam.overlay import (
    TEXT,
    TEXT_DIM,
    Toast,
    _corner_brackets,
    draw_toast,
    panel,
    text,
)

MODE_TITLES = {"both": "seals + signs", "seals": "two-hand seals", "signs": "regular signs"}

_COLOR_CACHE: dict[str, Tuple[int, int, int]] = {}


def seal_color(name: str) -> Tuple[int, int, int]:
    cached = _COLOR_CACHE.get(name)
    if cached is not None:
        return cached
    hue = zlib.crc32(name.encode("utf-8")) % 180
    b, g, r = cv2.cvtColor(np.uint8([[[hue, 200, 255]]]), cv2.COLOR_HSV2BGR)[0, 0]
    colour = (int(b), int(g), int(r))
    _COLOR_CACHE[name] = colour
    return colour


def starting_screen(width: int, height: int) -> np.ndarray:
    frame = np.full((height, width, 3), (34, 22, 30), dtype=np.uint8)
    scale = height / 720.0
    text(frame, "GESTURECAM", (width // 2, height // 2), 1.4 * scale, TEXT, thickness=2, align="center")
    text(frame, "starting the camera...", (width // 2, height // 2 + int(44 * scale)), 0.6 * scale, TEXT_DIM, align="center")
    return frame


def draw_detection(frame: np.ndarray, detection, *, accepted: bool) -> None:
    """Frame the seal; grey while the score is still below the threshold."""
    scale = frame.shape[0] / 720.0
    color = seal_color(detection.seal) if accepted else TEXT_DIM
    _corner_brackets(frame, detection.box, color, scale)
    x1, y1 = detection.box[:2]
    label = f"{detection.seal.upper()} {detection.confidence:.0%}" if accepted else "?"
    text(frame, label, (x1, max(int(20 * scale), y1 - int(10 * scale))), 0.56 * scale, color, thickness=2)


def _bar(frame, x: int, y: int, width: int, value: float, color, scale: float) -> None:
    track = max(3, int(6 * scale))
    cv2.rectangle(frame, (x, y), (x + width, y + track), (58, 50, 68), -1, cv2.LINE_AA)
    filled = int(width * float(np.clip(value, 0.0, 1.0)))
    if filled > 1:
        cv2.rectangle(frame, (x, y), (x + filled, y + track), color, -1, cv2.LINE_AA)


def draw_hud(
    frame: np.ndarray,
    *,
    fps: float,
    mode: str = "both",
    badge: Optional[Tuple[str, float, Tuple[int, int, int]]] = None,
    badge_note: str = "",
    keys_status: str = "",
    ranking: Sequence[Tuple[str, float]] = (),
    toast: Optional[Toast] = None,
    log_path=None,
    log_enabled: bool = True,
) -> None:
    height, width = frame.shape[:2]
    scale = height / 720.0
    pad = int(16 * scale)

    # -- brand panel ------------------------------------------------------
    x1, y1 = pad, pad
    x2, y2 = x1 + int(300 * scale), y1 + int(96 * scale)
    panel(frame, (x1, y1), (x2, y2), alpha=0.66, radius=int(16 * scale))
    text(frame, "GESTURECAM", (x1 + int(18 * scale), y1 + int(34 * scale)), 0.68 * scale, TEXT, thickness=2)
    cv2.rectangle(
        frame,
        (x1 + int(18 * scale), y1 + int(44 * scale)),
        (x1 + int(104 * scale), y1 + int(47 * scale)),
        (255, 200, 120),
        -1,
        cv2.LINE_AA,
    )
    text(frame, f"V3 | {MODE_TITLES[mode]}", (x1 + int(18 * scale), y1 + int(78 * scale)), 0.34 * scale, TEXT_DIM)

    fps_color = (140, 255, 150) if fps >= 24 else (90, 215, 255) if fps >= 12 else (90, 90, 255)
    text(frame, f"{fps:.1f}", (x2 - int(18 * scale), y1 + int(40 * scale)), 0.95 * scale, fps_color, thickness=2, align="right")
    text(frame, "FPS", (x2 - int(18 * scale), y1 + int(62 * scale)), 0.32 * scale, TEXT_DIM, align="right")

    # -- ranking (top right) ----------------------------------------------
    rows = list(ranking)[:4]
    panel_w = int(236 * scale)
    panel_h = int(46 * scale) + max(1, len(rows)) * int(28 * scale)
    px2, py1 = width - pad, pad
    px1, py2 = px2 - panel_w, py1 + panel_h
    panel(frame, (px1, py1), (px2, py2), alpha=0.66, radius=int(16 * scale))
    text(frame, "CLOSEST SEALS", (px1 + int(16 * scale), py1 + int(24 * scale)), 0.42 * scale, TEXT_DIM)

    row_y = py1 + int(44 * scale)
    if not rows:
        text(frame, "seals are off" if mode == "signs" else "no seal in view", (px1 + int(16 * scale), row_y + int(6 * scale)), 0.34 * scale, TEXT_DIM)
    for name, prob in rows:
        colour = seal_color(name)
        text(frame, name.upper(), (px1 + int(16 * scale), row_y + int(5 * scale)), 0.38 * scale, colour)
        _bar(frame, px1 + int(16 * scale), row_y + int(10 * scale), int(140 * scale), prob, colour, scale)
        text(frame, f"{prob:.0%}", (px2 - int(16 * scale), row_y + int(5 * scale)), 0.36 * scale, colour, align="right")
        row_y += int(28 * scale)

    # -- badge (bottom left): the recognized seal or sign -------------------
    hint_height = int(30 * scale)
    badge_x1 = pad
    badge_x2 = pad + int(360 * scale)
    badge_y2 = height - pad - hint_height - int(10 * scale)
    badge_y1 = badge_y2 - int(100 * scale)

    badge_label, confidence, badge_color = badge or ("NOTHING YET", 0.0, TEXT_DIM)

    panel(frame, (badge_x1, badge_y1), (badge_x2, badge_y2), alpha=0.74, radius=int(16 * scale))
    cv2.rectangle(
        frame,
        (badge_x1 + int(8 * scale), badge_y1 + int(10 * scale)),
        (badge_x1 + int(14 * scale), badge_y2 - int(10 * scale)),
        badge_color,
        -1,
        cv2.LINE_AA,
    )
    text(frame, badge_label, (badge_x1 + int(28 * scale), badge_y1 + int(48 * scale)), 0.84 * scale, badge_color, thickness=2)
    if badge:
        text(
            frame,
            f"{confidence:.0%}",
            (badge_x2 - int(18 * scale), badge_y1 + int(48 * scale)),
            0.76 * scale,
            TEXT,
            thickness=2,
            align="right",
        )
    if badge_note:
        text(frame, badge_note, (badge_x1 + int(28 * scale), badge_y1 + int(80 * scale)), 0.48 * scale, TEXT)

    # -- hint bar -----------------------------------------------------------
    panel(frame, (pad, height - pad - hint_height), (width - pad, height - pad), alpha=0.55, radius=hint_height // 2)
    hint = "Q quit    T mode    K keys    E edit keys    M mirror    L logging    S screenshot    F fullscreen"
    text(
        frame,
        hint,
        (width // 2, height - pad - hint_height // 2 + int(5 * scale)),
        0.40 * scale,
        TEXT_DIM,
        align="center",
        shadow=False,
    )

    if keys_status:
        text(
            frame,
            keys_status,
            (width - pad - int(10 * scale), height - pad - hint_height - int(32 * scale)),
            0.44 * scale,
            TEXT,
            align="right",
        )

    if log_path is not None:
        text(
            frame,
            f"log: {log_path}" if log_enabled else "log: paused",
            (width - pad - int(10 * scale), height - pad - hint_height - int(10 * scale)),
            0.36 * scale,
            TEXT_DIM,
            align="right",
        )

    draw_toast(frame, toast)
