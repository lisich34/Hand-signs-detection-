"""Pure-geometry region helpers (no torch, no mediapipe — unit-testable)."""

from __future__ import annotations

from typing import Sequence, Tuple

Box = Tuple[int, int, int, int]  # x, y, w, h


def union_box(
    boxes: Sequence[Box],
    frame_shape: Sequence[int],
    margin: float = 0.30,
    min_side: int = 96,
) -> Box:
    """Square, padded region containing all boxes, clamped to the frame."""
    height, width = int(frame_shape[0]), int(frame_shape[1])
    if not boxes:
        return (0, 0, width, height)

    x1 = min(box[0] for box in boxes)
    y1 = min(box[1] for box in boxes)
    x2 = max(box[0] + box[2] for box in boxes)
    y2 = max(box[1] + box[3] for box in boxes)

    pad_x = int((x2 - x1) * margin)
    pad_y = int((y2 - y1) * margin)
    x1 = max(0, x1 - pad_x)
    y1 = max(0, y1 - pad_y)
    x2 = min(width, x2 + pad_x)
    y2 = min(height, y2 + pad_y)

    side = max(x2 - x1, y2 - y1, min_side)
    side = min(side, width, height)

    cx = (x1 + x2) // 2
    cy = (y1 + y2) // 2
    x1 = max(0, min(cx - side // 2, width - side))
    y1 = max(0, min(cy - side // 2, height - side))
    return (x1, y1, side, side)


def grow_box(box: Box, factor: float = 1.05) -> Box:
    """Grow a square box around its centre (used to keep tracking when the
    detector briefly loses the hands mid-seal)."""
    x, y, w, h = box
    side = int(max(w, h) * factor)
    cx = x + w // 2
    cy = y + h // 2
    return (cx - side // 2, cy - side // 2, side, side)
