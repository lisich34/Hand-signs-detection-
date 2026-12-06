"""Two-hand HUD: gesture-zone guide, 42-joint skeleton and seal scoreboard.

Reuses the drawing primitives from v1 (``gesturecam.overlay``) so both demo
versions share the same visual language.
"""

from __future__ import annotations

import zlib
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np

from gesturecam.overlay import (
    FINGER_CHAINS,
    FINGERTIPS,
    PALM_LINKS,
    TEXT,
    TEXT_DIM,
    Toast,
    draw_toast,
    panel,
    text,
)

# BGR; left hand cool blue, right hand mint.
HAND_COLORS = ((255, 180, 90), (140, 255, 170))
HAND_LABELS = ("LEFT", "RIGHT")

_COLOR_CACHE: dict[str, Tuple[int, int, int]] = {}


def seal_color(name: str) -> Tuple[int, int, int]:
    """Stable pseudo-random but pleasant colour per seal name."""
    cached = _COLOR_CACHE.get(name)
    if cached is not None:
        return cached

    hue = zlib.crc32(name.encode("utf-8")) % 180  # OpenCV hue is 0..179
    patch = np.uint8([[[hue, 200, 255]]])
    b, g, r = cv2.cvtColor(patch, cv2.COLOR_HSV2BGR)[0, 0]
    colour = (int(b), int(g), int(r))
    _COLOR_CACHE[name] = colour
    return colour


def _brackets(frame, box: Tuple[int, int, int, int], color, scale: float) -> None:
    x, y, w, h = box
    height, width = frame.shape[:2]
    x1, y1 = max(x, 0), max(y, 0)
    x2, y2 = min(x + w, width - 1), min(y + h, height - 1)
    arm = max(12, int(28 * scale))
    thickness = max(2, int(3 * scale))
    for cx, cy, dx, dy in (
        (x1, y1, 1, 1),
        (x2, y1, -1, 1),
        (x1, y2, 1, -1),
        (x2, y2, -1, -1),
    ):
        cv2.line(frame, (cx, cy), (cx + dx * arm, cy), color, thickness, cv2.LINE_AA)
        cv2.line(frame, (cx, cy), (cx, cy + dy * arm), color, thickness, cv2.LINE_AA)


def draw_roi(frame, box: Tuple[int, int, int, int], scale: float, color=None) -> None:
    """Draw the gesture-zone corner brackets."""
    color = color or (150, 255, 190)
    _brackets(frame, box, color, scale)


def draw_pose(frame, pose, scale: float) -> None:
    """Draw both 21-joint hands (2D projection of the 3D prediction)."""
    height, width = frame.shape[:2]
    for hand_index in (0, 1):
        # Skip unreliable hands entirely: on empty crops the model hallucinates
        # a full 42-joint pose, and drawing it just looks like spaghetti.
        if not pose.present[hand_index]:
            continue

        points = np.asarray(pose.hand(hand_index), dtype=np.float32)
        pts = [(int(round(float(x))), int(round(float(y)))) for x, y, _ in points]
        color = HAND_COLORS[hand_index]
        shadow = (14, 10, 20)

        links = []
        for finger, chain in FINGER_CHAINS.items():
            links.extend((a, b) for a, b in chain)
        links.extend(PALM_LINKS)

        for a, b in links:
            cv2.line(frame, pts[a], pts[b], shadow, max(4, int(9 * scale)), cv2.LINE_AA)
        for a, b in links:
            cv2.line(frame, pts[a], pts[b], color, max(2, int(3 * scale)), cv2.LINE_AA)

        for point in pts:
            cv2.circle(frame, point, max(3, int(4 * scale)), shadow, -1, cv2.LINE_AA)
            cv2.circle(frame, point, max(2, int(2 * scale)), (240, 240, 248), -1, cv2.LINE_AA)

        for _, tip_index in FINGERTIPS:
            cv2.circle(
                frame,
                pts[tip_index],
                max(3, int(7 * scale)),
                color,
                max(2, int(2 * scale)),
                cv2.LINE_AA,
            )

        wrist = pts[0]
        text(
            frame,
            HAND_LABELS[hand_index],
            (wrist[0] + int(10 * scale), min(height - int(4 * scale), wrist[1] + int(18 * scale))),
            0.40 * scale,
            color,
        )


def _finger_zones(frame, x: int, y: int, width: int, ratio: float, color, scale: float) -> None:
    track = max(3, int(6 * scale))
    cv2.rectangle(frame, (x, y), (x + width, y + track), (58, 50, 68), -1, cv2.LINE_AA)
    filled = int(width * float(np.clip(1.0 - ratio / 1.5, 0.0, 1.0)))
    if filled > 1:
        cv2.rectangle(frame, (x, y), (x + filled, y + track), color, -1, cv2.LINE_AA)


def draw_hud(
    frame: np.ndarray,
    *,
    fps: float,
    pose,
    raw_match=None,
    stable_seal: Optional[str] = None,
    stable_confidence: float = 0.0,
    ranking: Sequence[Tuple[str, float]] = (),
    template_count: int = 0,
    recording=None,
    toast: Optional[Toast] = None,
    log_path=None,
) -> None:
    height, width = frame.shape[:2]
    scale = height / 720.0
    pad = int(16 * scale)

    # -- brand panel ------------------------------------------------------
    x1, y1 = pad, pad
    x2, y2 = x1 + int(310 * scale), y1 + int(100 * scale)
    panel(frame, (x1, y1), (x2, y2), alpha=0.66, radius=int(16 * scale))
    text(frame, "GESTURECAM", (x1 + int(18 * scale), y1 + int(36 * scale)), 0.68 * scale, TEXT, thickness=2)
    cv2.rectangle(
        frame,
        (x1 + int(18 * scale), y1 + int(46 * scale)),
        (x1 + int(104 * scale), y1 + int(49 * scale)),
        (255, 190, 120),
        -1,
        cv2.LINE_AA,
    )
    text(frame, "V2 | MMPose InterNet | 42 joints", (x1 + int(18 * scale), y1 + int(82 * scale)), 0.34 * scale, TEXT_DIM)

    fps_color = (140, 255, 150) if fps >= 24 else (90, 215, 255) if fps >= 12 else (90, 90, 255)
    text(frame, f"{fps:.1f}", (x2 - int(18 * scale), y1 + int(42 * scale)), 0.95 * scale, fps_color, thickness=2, align="right")
    text(frame, "FPS", (x2 - int(18 * scale), y1 + int(64 * scale)), 0.32 * scale, TEXT_DIM, align="right")

    # -- chips ------------------------------------------------------------
    chip_x, chip_y = x1, y2 + int(10 * scale)
    hand_count = int(pose.present[0]) + int(pose.present[1])
    chips = (
        (f"HANDS {hand_count}/2", (150, 255, 190) if hand_count == 2 else TEXT_DIM),
        (f"SEALS {template_count}", TEXT),
        (f"{pose.inference_ms:.0f} ms", TEXT_DIM),
    )
    for value, colour in chips:
        tw, th = cv2.getTextSize(value, cv2.FONT_HERSHEY_DUPLEX, 0.38 * scale, 1)[0]
        cw, ch = tw + int(22 * scale), th + int(14 * scale)
        panel(frame, (chip_x, chip_y), (chip_x + cw, chip_y + ch), alpha=0.55, radius=ch // 2)
        text(frame, value, (chip_x + int(11 * scale), chip_y + ch // 2 + th // 2), 0.38 * scale, colour, shadow=False)
        chip_x += cw + int(8 * scale)

    # -- ranking (top right) ----------------------------------------------
    rows = list(ranking)[:4]
    panel_w = int(236 * scale)
    panel_h = int(46 * scale) + max(1, len(rows)) * int(28 * scale)
    px2, py1 = width - pad, pad
    px1, py2 = px2 - panel_w, py1 + panel_h
    panel(frame, (px1, py1), (px2, py2), alpha=0.66, radius=int(16 * scale))
    text(frame, "SEAL MATCHES", (px1 + int(16 * scale), py1 + int(24 * scale)), 0.42 * scale, TEXT_DIM)

    row_y = py1 + int(44 * scale)
    if not rows:
        text(
            frame,
            "record one: --record serpent",
            (px1 + int(16 * scale), row_y + int(6 * scale)),
            0.34 * scale,
            TEXT_DIM,
        )
    for name, ratio in rows:
        colour = seal_color(name) if ratio <= 1.0 else TEXT_DIM
        text(frame, name.upper(), (px1 + int(16 * scale), row_y + int(5 * scale)), 0.38 * scale, colour)
        _finger_zones(
            frame,
            px1 + int(16 * scale),
            row_y + int(10 * scale),
            int(140 * scale),
            float(ratio),
            colour,
            scale,
        )
        text(
            frame,
            f"{max(0.0, 1.0 - ratio):.0%}",
            (px2 - int(16 * scale), row_y + int(5 * scale)),
            0.36 * scale,
            colour,
            align="right",
        )
        row_y += int(28 * scale)

    # -- seal badge (bottom left) ------------------------------------------
    hint_height = int(30 * scale)
    badge_x1 = pad
    badge_x2 = pad + int(392 * scale)
    badge_y2 = height - pad - hint_height - int(10 * scale)
    badge_y1 = badge_y2 - int(112 * scale)

    if stable_seal:
        badge_label = stable_seal.upper()
        badge_color = seal_color(stable_seal)
        badge_conf = stable_confidence
    elif raw_match is not None:
        badge_label = "HOLD STEADY"
        badge_color = seal_color(raw_match.name)
        badge_conf = raw_match.confidence
    else:
        badge_label = "NO SEAL"
        badge_color = TEXT_DIM
        badge_conf = 0.0

    panel(frame, (badge_x1, badge_y1), (badge_x2, badge_y2), alpha=0.74, radius=int(16 * scale))
    cv2.rectangle(
        frame,
        (badge_x1 + int(8 * scale), badge_y1 + int(10 * scale)),
        (badge_x1 + int(14 * scale), badge_y2 - int(10 * scale)),
        badge_color,
        -1,
        cv2.LINE_AA,
    )
    text(frame, badge_label, (badge_x1 + int(28 * scale), badge_y1 + int(48 * scale)), 0.88 * scale, badge_color, thickness=2)
    if badge_conf > 0:
        text(
            frame,
            f"{badge_conf:.0%}",
            (badge_x2 - int(18 * scale), badge_y1 + int(48 * scale)),
            0.78 * scale,
            TEXT,
            thickness=2,
            align="right",
        )
    if raw_match is not None:
        text(
            frame,
            f"distance {raw_match.distance:.2f} / threshold {raw_match.threshold:.2f}",
            (badge_x1 + int(28 * scale), badge_y1 + int(82 * scale)),
            0.36 * scale,
            TEXT_DIM,
        )

    # -- recording banner ---------------------------------------------------
    if recording is not None:
        rw, rh = int(460 * scale), int(118 * scale)
        rx = (width - rw) // 2
        ry = int(height * 0.60)
        panel(frame, (rx, ry), (rx + rw, ry + rh), alpha=0.8, radius=int(16 * scale))
        colour = seal_color(recording["name"])
        if recording.get("countdown", 0) > 0:
            title = f"GET READY  {int(np.ceil(recording['countdown']))}"
        else:
            title = f"RECORDING  {recording['name'].upper()}"
        text(frame, title, (width // 2, ry + int(38 * scale)), 0.7 * scale, colour, thickness=2, align="center")
        total = max(1, int(recording["total"]))
        done = min(int(recording["done"]), total)
        bar_x, bar_y = rx + int(28 * scale), ry + int(58 * scale)
        bar_w, bar_h = rw - int(56 * scale), max(4, int(8 * scale))
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (58, 50, 68), -1, cv2.LINE_AA)
        if done > 0:
            cv2.rectangle(
                frame,
                (bar_x, bar_y),
                (bar_x + int(bar_w * done / total), bar_y + bar_h),
                colour,
                -1,
                cv2.LINE_AA,
            )
        text(
            frame,
            f"{done} / {total} frames - keep the seal inside the zone",
            (width // 2, ry + int(92 * scale)),
            0.4 * scale,
            TEXT_DIM,
            align="center",
        )

    # -- hint bar -----------------------------------------------------------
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

    draw_toast(frame, toast)
