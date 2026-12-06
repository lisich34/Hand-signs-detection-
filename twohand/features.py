"""Normalized two-hand pose features and a record-your-own-seal classifier.

Canonical Naruto seals are performed with two interlocked hands.  Hand-crafted
angle rules break down exactly there, so v2 uses a *template* approach:

1. The user records a few seconds of each seal in front of their own camera.
2. Every frame becomes a 126-D vector (42 joints x 3) that is invariant to
   where the hands are in the frame and how far away they are: the pose is
   centered on the wrist midpoint and divided by the palm length.
3. Live frames are matched against all recorded samples (nearest neighbour).
   Each seal gets an automatic distance threshold derived from how consistent
   the recorded samples were.

This adapts to hand size, camera and lighting automatically, and adding a new
seal is just "record it".
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .pose import TwoHandPose

FEATURE_DIM = 42 * 3


@dataclass(frozen=True)
class SealMatch:
    """Best matching recorded seal."""

    name: str
    confidence: float
    distance: float
    threshold: float

    @property
    def ratio(self) -> float:
        return self.distance / max(self.threshold, 1e-6)


def pose_vector(pose: TwoHandPose) -> Optional[np.ndarray]:
    """Return a translation/scale-invariant 126-D descriptor, or ``None``.

    Seals need both hands, so single-hand frames are rejected rather than
    producing a feature vector with half the joints unreliable.
    """
    if not pose.both_hands:
        return None

    keypoints = np.asarray(pose.keypoints, dtype=np.float32)
    if keypoints.shape != (42, 3) or not np.isfinite(keypoints).all():
        return None

    left = keypoints[:21]
    right = keypoints[21:]

    # Palm length (wrist -> middle knuckle) is a stable per-hand scale.
    palms = [
        float(np.linalg.norm(left[9] - left[0])),
        float(np.linalg.norm(right[9] - right[0])),
    ]
    valid = [value for value in palms if value > 1e-4]
    if not valid:
        return None
    scale = float(np.mean(valid))

    center = 0.5 * (left[0] + right[0])
    vector = (keypoints - center) / scale

    if not np.isfinite(vector).all():
        return None

    return np.clip(vector, -8.0, 8.0).reshape(-1).astype(np.float32)


def _pairwise_nn_distances(samples: np.ndarray) -> np.ndarray:
    diff = samples[:, None, :] - samples[None, :, :]
    distances = np.linalg.norm(diff, axis=2)
    np.fill_diagonal(distances, np.inf)
    return distances.min(axis=1)


def auto_threshold(samples: np.ndarray) -> float:
    """Distance under which a live pose counts as this seal."""
    if samples.shape[0] < 2:
        return 0.80

    nearest = _pairwise_nn_distances(samples)
    spread = float(np.percentile(nearest, 75))
    return float(np.clip(spread * 2.2, 0.25, 2.50))


def _safe_key(name: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in name)


class SealLibrary:
    """Recorded seal templates persisted as a compressed ``.npz`` file."""

    def __init__(self, path: Optional[Path] = None) -> None:
        self.path = Path(path).expanduser() if path is not None else None
        self.samples: Dict[str, np.ndarray] = {}
        self.thresholds: Dict[str, float] = {}
        if self.path is not None and self.path.is_file():
            self._load()

    # ------------------------------------------------------------------ #
    def names(self) -> List[str]:
        return sorted(self.samples)

    def sample_count(self, name: str) -> int:
        return int(self.samples.get(name, np.zeros((0, FEATURE_DIM))).shape[0])

    def add(self, name: str, vectors: Sequence[np.ndarray]) -> None:
        """Append recorded vectors for ``name`` and re-export its threshold."""
        name = str(name).strip()
        if not name:
            raise ValueError("seal name must not be empty")

        new = np.asarray(list(vectors), dtype=np.float32)
        if new.ndim != 2 or new.shape[1] != FEATURE_DIM:
            raise ValueError(f"expected vectors with shape (N, {FEATURE_DIM}), got {new.shape}")

        existing = self.samples.get(name)
        merged = new if existing is None else np.vstack([existing, new])
        self.samples[name] = merged
        self.thresholds[name] = auto_threshold(merged)

    def clear(self, name: Optional[str] = None) -> None:
        if name is None:
            self.samples.clear()
            self.thresholds.clear()
        else:
            self.samples.pop(name, None)
            self.thresholds.pop(name, None)

    # ------------------------------------------------------------------ #
    def rank(self, vector: np.ndarray, threshold_scale: float = 1.0) -> List[Tuple[str, float]]:
        """Return ``(name, distance/threshold)`` sorted best-first."""
        ranked: List[Tuple[str, float]] = []
        for name, samples in self.samples.items():
            distance = float(np.min(np.linalg.norm(samples - vector, axis=1)))
            threshold = self.thresholds.get(name, 0.80) * max(threshold_scale, 1e-6)
            ranked.append((name, distance / max(threshold, 1e-6)))
        ranked.sort(key=lambda item: item[1])
        return ranked

    def match(self, vector: np.ndarray, threshold_scale: float = 1.0) -> Optional[SealMatch]:
        """Return the closest seal if it is within its threshold."""
        if not self.samples:
            return None

        best_name, best_ratio = self.rank(vector, threshold_scale)[0]
        if best_ratio > 1.0:
            return None

        samples = self.samples[best_name]
        distance = float(np.min(np.linalg.norm(samples - vector, axis=1)))
        threshold = self.thresholds[best_name] * max(threshold_scale, 1e-6)
        confidence = float(np.clip(1.0 - 0.5 * best_ratio, 0.0, 1.0))
        return SealMatch(
            name=best_name,
            confidence=confidence,
            distance=distance,
            threshold=threshold,
        )

    # ------------------------------------------------------------------ #
    def save(self, path: Optional[Path] = None) -> Path:
        target = Path(path).expanduser() if path is not None else self.path
        if target is None:
            raise ValueError("no template path configured")

        target.parent.mkdir(parents=True, exist_ok=True)
        payload: Dict[str, np.ndarray] = {"names": np.array(self.names())}
        for name in self.names():
            key = _safe_key(name)
            payload[f"samples__{key}"] = self.samples[name]
            payload[f"threshold__{key}"] = np.array([self.thresholds[name]], dtype=np.float32)

        np.savez_compressed(target, **payload)
        return target

    def _load(self) -> None:
        assert self.path is not None
        with np.load(self.path, allow_pickle=False) as data:
            names = [str(value) for value in data["names"]] if "names" in data else []
            for name in names:
                key = _safe_key(name)
                samples = np.asarray(data[f"samples__{key}"], dtype=np.float32)
                self.samples[name] = samples
                threshold = np.asarray(data[f"threshold__{key}"], dtype=np.float32).reshape(-1)
                self.thresholds[name] = float(threshold[0]) if threshold.size else auto_threshold(samples)
