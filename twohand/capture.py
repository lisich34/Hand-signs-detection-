"""Camera + screenshot helpers for v2 (kept separate from the v1 pipeline)."""

from __future__ import annotations

import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2

CAPTURES_DIR = Path("captures")


def open_camera(index: int, width: int, height: int) -> cv2.VideoCapture:
    """Open a webcam, trying the V4L2 backend first on Linux."""
    backends = [cv2.CAP_V4L2, cv2.CAP_ANY] if sys.platform.startswith("linux") else [cv2.CAP_ANY]
    for backend in backends:
        capture = cv2.VideoCapture(index, backend)
        if capture.isOpened():
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            capture.set(cv2.CAP_PROP_FPS, 30)
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            ok, frame = capture.read()
            if ok and frame is not None:
                return capture
            capture.release()
    raise RuntimeError(
        f"could not open camera {index}. Is it plugged in and not used by another app? "
        "On Linux try --camera 1 and check /dev/video*."
    )


def save_screenshot(frame, folder: Optional[Path] = None) -> Path:
    """Write the annotated frame to ``captures/`` and return its path."""
    target_dir = Path(folder) if folder is not None else CAPTURES_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    path = target_dir / f"sealcam_{datetime.now():%Y%m%d_%H%M%S}.png"
    cv2.imwrite(str(path), frame)
    print(f"saved screenshot -> {path}")
    return path
