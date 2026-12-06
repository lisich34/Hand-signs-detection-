"""MMPose InterNet backend: 3D pose for both hands from a single RGB frame.

The published model takes a hand-centric image (it was trained on the
InterHand2.6M dataset) and regresses 42 joints — 21 per hand — with relative
depth.  We feed it a square region of the webcam frame ("gesture zone") and map
the joints back into full-frame pixel coordinates.
"""

from __future__ import annotations

import time
import urllib.request
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

from .compat import install as install_compat
from .pose import TwoHandPose

CHECKPOINT_URL = (
    "https://download.openmmlab.com/mmpose/v1/hand_3d_keypoint/internet/"
    "interhand3d/internet_res50_interhand3d-d6ff20d6_20230913.pth"
)
CHECKPOINT_FILENAME = "internet_res50_interhand3d.pth"

PACKAGE_ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = PACKAGE_ROOT / "configs" / "internet_interhand3d.py"
DEFAULT_CHECKPOINT = PACKAGE_ROOT.parent / "models" / CHECKPOINT_FILENAME

Roi = Tuple[int, int, int, int]  # x, y, w, h

# InterHand2.6M / InterNet joint order per hand is fingertip-first with the
# wrist LAST:  thumb 3,2,1,0 / index 7,6,5,4 / middle 11,10,9,8 /
# ring 15,14,13,12 / pinky 19,18,17,16 / wrist 20.
# We remap to the MediaPipe order used everywhere else in this repo:
# wrist, thumb (CMC/MCP/IP/tip), index (MCP/PIP/DIP/tip), ...
_INTERHAND_TO_MEDIAPIPE = np.array(
    [20, 3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12, 19, 18, 17, 16],
    dtype=np.int64,
)


def ensure_checkpoint(path: Optional[Path] = None, *, url: str = CHECKPOINT_URL) -> Path:
    """Return the checkpoint path, downloading the official weights once."""
    target = Path(path) if path is not None else DEFAULT_CHECKPOINT
    if target.is_file() and target.stat().st_size > 0:
        return target

    target.parent.mkdir(parents=True, exist_ok=True)
    print(f"[twohand] downloading InterNet checkpoint -> {target} (~190 MB, once)")
    partial = target.with_suffix(target.suffix + ".part")
    try:
        with urllib.request.urlopen(url, timeout=120) as response, open(partial, "wb") as handle:
            while True:
                chunk = response.read(1 << 20)
                if not chunk:
                    break
                handle.write(chunk)
        partial.replace(target)
    except Exception as exc:  # noqa: BLE001 - re-raise with guidance
        partial.unlink(missing_ok=True)
        raise RuntimeError(
            "could not download the InterNet checkpoint.\n"
            f"  url:    {url}\n"
            f"  target: {target}\n"
            "Download it manually to that path, or pass --checkpoint."
        ) from exc

    return target


def default_roi(frame: np.ndarray, fraction: float = 0.8) -> Roi:
    """Square 'gesture zone' in the middle of the frame."""
    height, width = frame.shape[:2]
    side = max(64, int(min(height, width) * float(fraction)))
    side = min(side, width, height)
    return ((width - side) // 2, (height - side) // 2, side, side)


def normalize_roi(roi: Roi, frame_shape) -> Roi:
    """Clamp a ROI to the frame and guarantee a usable size."""
    height, width = frame_shape[:2]
    x, y, w, h = (int(round(float(v))) for v in roi)
    x = max(0, min(x, width - 2))
    y = max(0, min(y, height - 2))
    w = max(32, min(w, width - x))
    h = max(32, min(h, height - y))
    return x, y, w, h


def resolve_device(device: str) -> str:
    if device and device != "auto":
        return device
    import torch

    return "cuda:0" if torch.cuda.is_available() else "cpu"


class InterNetBackend:
    """Thin wrapper around ``mmpose.apis`` for joint two-hand 3D pose."""

    def __init__(
        self,
        checkpoint: Optional[Path] = None,
        config: Optional[Path] = None,
        device: str = "auto",
        min_hand_score: float = 0.10,
    ) -> None:
        install_compat()
        from mmpose.apis import init_model

        self.checkpoint = ensure_checkpoint(Path(checkpoint) if checkpoint else None)
        self.config = Path(config) if config else DEFAULT_CONFIG
        self.device = resolve_device(device)
        # On empty / out-of-distribution crops InterNet still emits a pose (and
        # hand_type says "present"), but the joint confidence is ~0.01. Real
        # hands score ~0.6-0.9, so the mean score is a reliable usability gate.
        self.min_hand_score = float(min_hand_score)
        self.model = init_model(str(self.config), str(self.checkpoint), device=self.device)

    # ------------------------------------------------------------------ #
    def detect(self, frame_bgr: np.ndarray, roi: Optional[Roi] = None) -> TwoHandPose:
        """Run InterNet on ``roi`` of the frame and return joints in frame space."""
        from mmpose.apis import inference_topdown

        x, y, w, h = normalize_roi(roi or default_roi(frame_bgr), frame_bgr.shape)
        crop = np.ascontiguousarray(frame_bgr[y : y + h, x : x + w])
        if crop.size == 0:
            raise ValueError("empty ROI")

        start = time.perf_counter()
        results = inference_topdown(self.model, crop)
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        instances = results[0].pred_instances
        raw_keypoints = np.asarray(instances.keypoints, dtype=np.float32).reshape(42, 3).copy()
        raw_scores = np.asarray(instances.keypoint_scores, dtype=np.float32).reshape(42).copy()
        if float(raw_scores.max(initial=0.0)) > 1.0:
            raw_scores /= 255.0

        # The model predicts root-relative depth per hand; the demo adds the
        # relative root depth to the left hand so both hands share a frame.
        root_depth = np.asarray(instances.rel_root_depth, dtype=np.float32).reshape(-1)
        if root_depth.size:
            raw_keypoints[21:, 2] += float(root_depth[0])

        # InterNet emits (right hand, left hand); reorder to (left, right) and
        # remap each hand from InterHand's fingertip-first order to MediaPipe's
        # wrist-first joint order.
        keypoints = np.vstack(
            (
                raw_keypoints[21:42][_INTERHAND_TO_MEDIAPIPE],
                raw_keypoints[0:21][_INTERHAND_TO_MEDIAPIPE],
            )
        )
        scores = np.concatenate(
            (
                raw_scores[21:42][_INTERHAND_TO_MEDIAPIPE],
                raw_scores[0:21][_INTERHAND_TO_MEDIAPIPE],
            )
        )

        keypoints[:, 0] += x
        keypoints[:, 1] += y

        # hand_type is a one-hot [is_right, is_left] vector.
        hand_type = np.asarray(instances.hand_type, dtype=np.float32).reshape(-1)
        left_score = float(scores[:21].mean())
        right_score = float(scores[21:].mean())
        present = (
            bool(hand_type.size > 1 and hand_type[1] >= 0.5 and left_score >= self.min_hand_score),
            bool(hand_type.size > 0 and hand_type[0] >= 0.5 and right_score >= self.min_hand_score),
        )

        return TwoHandPose(
            keypoints=keypoints,
            scores=scores,
            present=present,
            inference_ms=elapsed_ms,
        )

    # ------------------------------------------------------------------ #
    def close(self) -> None:
        self.model = None

    def __enter__(self) -> "InterNetBackend":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()
