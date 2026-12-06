"""Synthetic 21-landmark hands — no camera and no MediaPipe required.

Used by the unit tests and by ``scripts/render_preview.py`` to draw a realistic
hand for the README screenshot.  Landmarks follow MediaPipe's indexing:

    0 wrist, 1-4 thumb, 5-8 index, 9-12 middle, 13-16 ring, 17-20 pinky.

The canonical hand is built in "palm units" (wrist -> middle knuckle = 1.0),
then scaled, rotated and translated into pixel space.
"""

from __future__ import annotations

import math
from typing import Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

# Knuckle (MCP) positions of the canonical, palm-up hand.
MCP_POSITIONS = {
    5: (-0.30, -0.92),  # index
    9: (0.00, -1.00),  # middle
    13: (0.30, -0.90),  # ring
    17: (0.55, -0.78),  # pinky
}

# Per-finger direction (degrees, y-down image space) and joint lengths.
FINGER_LAYOUT = {
    "index": {"mcp": 5, "angle": -97.0, "lengths": (0.50, 0.30, 0.22)},
    "middle": {"mcp": 9, "angle": -90.0, "lengths": (0.55, 0.33, 0.24)},
    "ring": {"mcp": 13, "angle": -82.0, "lengths": (0.50, 0.30, 0.22)},
    "pinky": {"mcp": 17, "angle": -72.0, "lengths": (0.40, 0.25, 0.19)},
}


def _chain(base: Sequence[float], angle_deg: float, lengths: Sequence[float], curl: float):
    """Return (pip, dip, tip) for one finger.

    ``curl`` goes from 0 (straight) to 1 (fully folded into the palm): joints
    shrink towards the knuckle and each joint bends by up to 140 degrees.
    """
    points = [np.array(base, dtype=float)]
    angle = math.radians(angle_deg)
    shrink = 1.0 - 0.72 * curl
    bend = math.radians(140.0) * curl

    for length in lengths:
        angle += bend
        direction = np.array([math.cos(angle), math.sin(angle)])
        points.append(points[-1] + length * shrink * direction)

    return points[1], points[2], points[3]


def _thumb_points(mode: str, index_tip: np.ndarray) -> Dict[int, np.ndarray]:
    cmc = np.array([-0.34, -0.28])

    if mode == "extended":
        mcp = np.array([-0.62, -0.46])
        ip = np.array([-0.82, -0.62])
        tip = np.array([-0.98, -0.78])
    elif mode == "ok":
        # Curl the thumb across so its tip meets the index fingertip.
        tip = index_tip + np.array([-0.02, 0.01])
        ip = cmc + (tip - cmc) * 0.72
        mcp = cmc + (tip - cmc) * 0.36
    elif mode == "folded":
        mcp = np.array([-0.55, -0.55])
        ip = np.array([-0.35, -0.70])
        tip = np.array([-0.18, -0.86])
    else:
        raise ValueError(f"unknown thumb mode: {mode!r}")

    return {1: cmc, 2: mcp, 3: ip, 4: tip}


def make_hand(
    fingers: Optional[Mapping[str, float]] = None,
    *,
    thumb: str = "extended",
    angles: Optional[Mapping[str, float]] = None,
    rotation: float = 0.0,
    scale: float = 200.0,
    center: Tuple[float, float] = (640.0, 520.0),
) -> np.ndarray:
    """Build one synthetic hand as an ``(21, 2)`` float32 landmark array.

    Args:
        fingers: curl amount per finger name (``index``/``middle``/``ring``/
            ``pinky``), 0 = extended, 1 = folded. Missing fingers are straight.
        thumb: ``"extended"``, ``"ok"`` (tip on the index tip) or ``"folded"``.
        angles: optional per-finger direction override in degrees (-90 = up),
            e.g. ``{"index": -75}`` to tuck the index next to the middle one.
        rotation: rotation in degrees around the wrist.
        scale: pixels per palm unit.
        center: pixel position of the wrist.
    """
    curls = {name: 0.0 for name in FINGER_LAYOUT}
    curls.update(dict(fingers or {}))
    overrides = dict(angles or {})

    points = np.zeros((21, 2), dtype=np.float32)
    points[0] = (0.0, 0.0)

    for name, layout in FINGER_LAYOUT.items():
        mcp_index = layout["mcp"]
        base = np.array(MCP_POSITIONS[mcp_index], dtype=float)
        points[mcp_index] = base
        angle = overrides.get(name, layout["angle"])
        pip, dip, tip = _chain(base, angle, layout["lengths"], curls[name])
        points[mcp_index + 1] = pip
        points[mcp_index + 2] = dip
        points[mcp_index + 3] = tip

    for index, value in _thumb_points(thumb, points[8]).items():
        points[index] = value

    theta = math.radians(rotation)
    rotation_matrix = np.array(
        [[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]]
    )
    return (points @ rotation_matrix.T * scale + np.array(center, dtype=float)).astype(np.float32)


def hello_hand(**kwargs) -> np.ndarray:
    """Open palm — all five fingers extended and spread."""
    return make_hand(thumb="extended", **kwargs)


def ok_hand(**kwargs) -> np.ndarray:
    """Thumb and index pinch, other three fingers up."""
    return make_hand(thumb="ok", **kwargs)


def serpent_hand(**kwargs) -> np.ndarray:
    """Index + middle together pointing up, ring + pinky folded (solo serpent)."""
    angles = {"index": -75.0, **kwargs.pop("angles", {})}
    return make_hand(
        {"ring": 1.0, "pinky": 1.0},
        thumb="folded",
        angles=angles,
        **kwargs,
    )


def bird_hand(**kwargs) -> np.ndarray:
    """Index + pinky up, middle + ring folded (solo bird)."""
    return make_hand({"middle": 1.0, "ring": 1.0}, thumb="extended", **kwargs)


def horse_hand(**kwargs) -> np.ndarray:
    """Index finger alone, pointing up (solo horse)."""
    return make_hand(
        {"middle": 1.0, "ring": 1.0, "pinky": 1.0},
        thumb="folded",
        **kwargs,
    )


def rat_hand(**kwargs) -> np.ndarray:
    """Index + middle + ring up, pinky folded (solo rat)."""
    return make_hand({"pinky": 1.0}, thumb="extended", **kwargs)


def middle_finger_hand(**kwargs) -> np.ndarray:
    """Middle finger up, index / ring / pinky folded, thumb folded."""
    return make_hand(
        {"index": 1.0, "middle": 0.0, "ring": 1.0, "pinky": 1.0},
        thumb="folded",
        **kwargs,
    )


def fist_hand(**kwargs) -> np.ndarray:
    """Everything folded."""
    return make_hand(
        {"index": 1.0, "middle": 1.0, "ring": 1.0, "pinky": 1.0},
        thumb="folded",
        **kwargs,
    )
