"""Whole-seal detector (YOLOX-Nano on ONNX Runtime).

v1 and v2 look for *fingers* and then reason about them.  That breaks on real
seals: the hands interlock, most joints are hidden, and the landmark model sees
one hand or none.  v3 never looks for fingers.  The two clasped hands are treated
as a single object, and the detector answers "where is a seal, and which one".

The network is the pretrained YOLOX-Nano from Kazuhito Takahashi's
NARUTO-HandSignDetection (MIT licence).  It is only reliable when the seal has
roughly the size it was trained on: hands close to the webcam get confidently
misread.  So every frame is handled in two steps:

1. *locate* - a normal look and a zoomed-out look find the seal at any distance;
2. *identify* - a second look, rescaled so the seal has the size the network
   likes, averaged over the picture and its mirror image, decides which seal it is.
"""

from __future__ import annotations

import hashlib
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
import onnxruntime as ort

from .seals import MODEL_CLASSES

# Pinned to a commit and a checksum, so the download can never change silently.
MODEL_URL = (
    "https://raw.githubusercontent.com/Kazuhito00/NARUTO-HandSignDetection/"
    "07f4d3231f43f97cbd37653c793825f1dbc94d0e/model/yolox/yolox_nano.onnx"
)
MODEL_SHA256 = "8a12da84bdf35fa68f11a53aca1e775f49c8545995a21e54b5a32be2d19d9901"
DEFAULT_MODEL = Path(__file__).resolve().parents[1] / "models" / "naruto_yolox_nano.onnx"

INPUT_SIZE = 416
STRIDES = (8, 16, 32)
PAD_VALUE = 114  # grey border used in YOLOX training

ZOOMED_OUT = 0.6  # scale of the second "locate" look
TARGET_SIZE = 130.0  # longest side of the seal, in network pixels, when identifying
LOCATE_FLOOR = 0.10  # below this there is nothing worth a second look

_SEAL_INDICES = np.array([i for i, name in enumerate(MODEL_CLASSES) if name is not None])


def ensure_model(path: Optional[Path] = None) -> Path:
    """Return the detector path, downloading the default model if it is missing."""
    if path is not None:
        target = Path(path).expanduser()
        if not target.is_file():
            raise RuntimeError(f"model file not found: {target}")
        return target

    target = DEFAULT_MODEL
    if target.is_file():
        return target

    print(f"[paircam] downloading seal detector -> {target} (~4 MB, once)")
    try:
        with urllib.request.urlopen(MODEL_URL, timeout=60) as response:
            payload = response.read()
    except OSError as exc:
        raise RuntimeError(
            f"could not download the seal detector: {exc}\n"
            f"  url:    {MODEL_URL}\n"
            f"  target: {target}\n"
            "Download it manually to that path, or pass --model."
        ) from exc

    if hashlib.sha256(payload).hexdigest() != MODEL_SHA256:
        raise RuntimeError("downloaded seal detector has an unexpected checksum; not using it")

    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".part")
    partial.write_bytes(payload)
    partial.replace(target)
    return target


@dataclass(frozen=True)
class Detection:
    """The best seal candidate in one frame."""

    seal: str
    confidence: float
    box: Tuple[int, int, int, int]  # x1, y1, x2, y2 in frame pixels
    ranking: List[Tuple[str, float]]  # every seal with its score, best first


@dataclass(frozen=True)
class _Look:
    scores: np.ndarray  # (classes,) best score of each class anywhere in the view
    center: np.ndarray  # (2,) frame pixels
    size: np.ndarray  # (2,) frame pixels

    @property
    def best(self) -> float:
        return float(self.scores[_SEAL_INDICES].max())


def _anchor_grid() -> Tuple[np.ndarray, np.ndarray]:
    cells, strides = [], []
    for stride in STRIDES:
        count = INPUT_SIZE // stride
        ys, xs = np.mgrid[:count, :count]
        cells.append(np.stack([xs, ys], axis=-1).reshape(-1, 2))
        strides.append(np.full((count * count, 1), stride))
    return np.concatenate(cells).astype(np.float32), np.concatenate(strides).astype(np.float32)


def render_view(frame: np.ndarray, scale: float, center: np.ndarray) -> np.ndarray:
    """Resample ``frame`` so ``center`` lands mid-canvas at ``scale``."""
    # warpAffine does not antialias, so shrink by a whole factor first.
    shrink = max(1, int(1.0 / scale))
    source = frame
    if shrink > 1:
        source = cv2.resize(frame, None, fx=1.0 / shrink, fy=1.0 / shrink, interpolation=cv2.INTER_AREA)
    half = INPUT_SIZE / 2.0
    matrix = np.array(
        [
            [scale * shrink, 0.0, half - scale * float(center[0])],
            [0.0, scale * shrink, half - scale * float(center[1])],
        ],
        dtype=np.float32,
    )
    return cv2.warpAffine(
        source,
        matrix,
        (INPUT_SIZE, INPUT_SIZE),
        flags=cv2.INTER_LINEAR,
        borderValue=(PAD_VALUE,) * 3,
    )


class SealDetector:
    """Finds the most likely two-hand seal in a BGR frame."""

    def __init__(self, model_path: Optional[Path] = None, *, session=None) -> None:
        if session is None:
            session = ort.InferenceSession(
                str(ensure_model(model_path)),
                providers=["CPUExecutionProvider"],
            )
        self._session = session
        self._input = session.get_inputs()[0].name
        self._cells, self._strides = _anchor_grid()

    def _look(self, frame: np.ndarray, scale: float, center: np.ndarray, *, flip: bool = False) -> _Look:
        view = render_view(frame, scale, center)
        if flip:
            view = view[:, ::-1]
        blob = np.ascontiguousarray(view.transpose(2, 0, 1)[None], dtype=np.float32)
        output = self._session.run(None, {self._input: blob})[0][0]

        scores = output[:, 4:5] * output[:, 5:]
        anchor = int(scores[:, _SEAL_INDICES].max(axis=1).argmax())
        middle = (output[anchor, :2] + self._cells[anchor]) * self._strides[anchor]
        size = np.exp(output[anchor, 2:4]) * self._strides[anchor]
        if flip:
            middle = np.array([INPUT_SIZE - middle[0], middle[1]])
        return _Look(
            scores=scores.max(axis=0),
            center=(middle - INPUT_SIZE / 2.0) / scale + center,
            size=size / scale,
        )

    def detect(self, frame: np.ndarray) -> Optional[Detection]:
        height, width = frame.shape[:2]
        fit = INPUT_SIZE / max(height, width)
        middle = np.array([width / 2.0, height / 2.0])

        located = max(
            self._look(frame, fit, middle),
            self._look(frame, fit * ZOOMED_OUT, middle),
            key=lambda look: look.best,
        )
        if located.best < LOCATE_FLOOR:
            return None

        scale = float(np.clip(TARGET_SIZE / max(float(located.size.max()), 1.0), fit * 0.3, fit * 4.0))
        plain = self._look(frame, scale, located.center)
        mirrored = self._look(frame, scale, located.center, flip=True)
        scores = 0.5 * (plain.scores + mirrored.scores)

        # An "unknown sign" that beats every seal means: hands, but no seal.
        top = int(scores.argmax())
        if MODEL_CLASSES[top] is None:
            return None

        order = _SEAL_INDICES[np.argsort(scores[_SEAL_INDICES])[::-1]]
        ranking = [(str(MODEL_CLASSES[i]), float(scores[i])) for i in order]

        sharper = max(plain, mirrored, key=lambda look: look.best)
        low = np.clip(sharper.center - sharper.size / 2.0, 0, [width - 1, height - 1])
        high = np.clip(sharper.center + sharper.size / 2.0, 0, [width - 1, height - 1])
        box = (int(low[0]), int(low[1]), int(high[0]), int(high[1]))
        return Detection(seal=ranking[0][0], confidence=ranking[0][1], box=box, ranking=ranking)
