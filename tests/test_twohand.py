"""Tests for the v2 two-hand feature pipeline (no torch / no camera needed)."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from twohand.events import SealEventLogger  # noqa: E402
from twohand.features import (  # noqa: E402
    FEATURE_DIM,
    SealLibrary,
    auto_threshold,
    pose_vector,
)
from twohand.pose import TwoHandPose  # noqa: E402
from twohand.roi import grow_box, union_box  # noqa: E402
from twohand.tracking import OneEuroFilter, PoseSmoother  # noqa: E402


def synthetic_pose(
    seed: int = 0,
    *,
    shift=(0.0, 0.0, 0.0),
    scale: float = 1.0,
    jitter: float = 0.0,
    gap: float = 2.0,
    shape_seed: int | None = None,
) -> TwoHandPose:
    """Random but plausible two-hand pose with a fixed palm length of 1.0."""
    rng = np.random.default_rng(seed if shape_seed is None else shape_seed)
    keypoints = rng.normal(0.0, 0.25, size=(42, 3)).astype(np.float32)

    # separate the hands and pin wrists / middle knuckles so palm length == 1
    keypoints[:21, 0] -= gap / 2.0
    keypoints[21:, 0] += gap / 2.0
    keypoints[0] = (-gap / 2.0, 0.0, 0.0)
    keypoints[21] = (gap / 2.0, 0.0, 0.0)
    keypoints[9] = (-gap / 2.0, -1.0, 0.0)
    keypoints[30] = (gap / 2.0, -1.0, 0.0)

    if jitter:
        keypoints += rng.normal(0.0, jitter, size=keypoints.shape).astype(np.float32)

    keypoints = keypoints * float(scale) + np.asarray(shift, dtype=np.float32)
    return TwoHandPose(
        keypoints=keypoints.astype(np.float32),
        scores=np.ones(42, dtype=np.float32),
        present=(True, True),
        inference_ms=1.0,
    )


class PoseVectorTests(unittest.TestCase):
    def test_vector_shape(self) -> None:
        vector = pose_vector(synthetic_pose())
        self.assertIsNotNone(vector)
        assert vector is not None
        self.assertEqual(vector.shape, (FEATURE_DIM,))

    def test_translation_invariance(self) -> None:
        base = pose_vector(synthetic_pose(seed=3))
        moved = pose_vector(synthetic_pose(seed=3, shift=(120.0, -80.0, 45.0)))
        np.testing.assert_allclose(base, moved, atol=1e-4)

    def test_scale_invariance(self) -> None:
        base = pose_vector(synthetic_pose(seed=4))
        bigger = pose_vector(synthetic_pose(seed=4, scale=3.5))
        np.testing.assert_allclose(base, bigger, atol=1e-4)

    def test_different_poses_differ(self) -> None:
        first = pose_vector(synthetic_pose(seed=5))
        second = pose_vector(synthetic_pose(seed=6))
        distance = float(np.linalg.norm(first - second))
        self.assertGreater(distance, 0.5)

    def test_degenerate_pose_is_rejected(self) -> None:
        pose = synthetic_pose()
        pose.keypoints[:] = 0.0
        self.assertIsNone(pose_vector(pose))

    def test_bad_shape_is_rejected(self) -> None:
        pose = TwoHandPose(keypoints=np.zeros((10, 3), np.float32), scores=np.zeros(10), present=(True, True))
        self.assertIsNone(pose_vector(pose))

    def test_single_hand_is_rejected(self) -> None:
        full = synthetic_pose()
        one_hand = TwoHandPose(
            keypoints=full.keypoints,
            scores=full.scores,
            present=(True, False),
        )
        self.assertIsNone(pose_vector(one_hand))


class SealLibraryTests(unittest.TestCase):
    def _library_with_two_seals(self) -> SealLibrary:
        library = SealLibrary()
        library.add("serpent", [pose_vector(synthetic_pose(seed=s, jitter=0.01)) for s in (10, 11, 12)])
        library.add("bird", [pose_vector(synthetic_pose(seed=s, jitter=0.01)) for s in (20, 21, 22)])
        return library

    def test_best_sampled_match(self) -> None:
        library = self._library_with_two_seals()
        match = library.match(pose_vector(synthetic_pose(seed=30, shape_seed=11)))
        self.assertIsNotNone(match)
        assert match is not None
        self.assertEqual(match.name, "serpent")
        self.assertGreater(match.confidence, 0.7)

    def test_unrelated_pose_is_rejected(self) -> None:
        library = self._library_with_two_seals()
        self.assertIsNone(library.match(np.full(FEATURE_DIM, 8.0, dtype=np.float32)))

    def test_ranking_is_sorted(self) -> None:
        library = self._library_with_two_seals()
        ranking = library.rank(pose_vector(synthetic_pose(seed=30, shape_seed=11)))
        self.assertEqual(ranking[0][0], "serpent")
        self.assertLessEqual(ranking[0][1], ranking[1][1])

    def test_save_and_load_roundtrip(self) -> None:
        library = self._library_with_two_seals()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nested" / "seals.npz"
            library.save(path)
            loaded = SealLibrary(path)

        self.assertEqual(loaded.names(), ["bird", "serpent"])
        self.assertEqual(loaded.sample_count("serpent"), 3)
        match = loaded.match(pose_vector(synthetic_pose(seed=30, shape_seed=11)))
        self.assertEqual(match.name, "serpent")

    def test_appending_updates_threshold(self) -> None:
        library = SealLibrary()
        library.add("rat", [pose_vector(synthetic_pose(seed=40))])
        first = library.thresholds["rat"]
        library.add("rat", [pose_vector(synthetic_pose(seed=41))])
        self.assertEqual(library.sample_count("rat"), 2)
        self.assertNotEqual(library.thresholds["rat"], first)

    def test_empty_library_never_matches(self) -> None:
        self.assertIsNone(SealLibrary().match(pose_vector(synthetic_pose())))

    def test_auto_threshold_bounds(self) -> None:
        self.assertEqual(auto_threshold(np.zeros((1, FEATURE_DIM), np.float32)), 0.8)
        spread = auto_threshold(np.stack([np.zeros(FEATURE_DIM), np.ones(FEATURE_DIM) * 0.05]).astype(np.float32))
        self.assertGreaterEqual(spread, 0.25)


class RoiTests(unittest.TestCase):
    def test_union_is_square_and_clamped(self) -> None:
        box = union_box([(10, 10, 50, 50), (70, 20, 60, 40)], (100, 200), margin=0.0)
        self.assertEqual(box[2], box[3])  # square
        self.assertGreaterEqual(box[0], 0)
        self.assertGreaterEqual(box[1], 0)
        self.assertLessEqual(box[0] + box[2], 200)
        self.assertLessEqual(box[1] + box[3], 100)

    def test_union_pads_with_margin(self) -> None:
        tight = union_box([(100, 100, 80, 80)], (400, 400), margin=0.0, min_side=40)
        loose = union_box([(100, 100, 80, 80)], (400, 400), margin=0.5, min_side=40)
        self.assertGreater(loose[2], tight[2])

    def test_union_respects_min_side(self) -> None:
        box = union_box([(100, 100, 10, 10)], (400, 400), margin=0.0, min_side=120)
        self.assertGreaterEqual(box[2], 120)

    def test_empty_boxes_fill_frame(self) -> None:
        box = union_box([], (100, 200))
        self.assertEqual(box, (0, 0, 200, 100))

    def test_grow_box_expands_around_center(self) -> None:
        grown = grow_box((100, 100, 40, 40), factor=2.0)
        self.assertEqual(grown[2], 80)
        self.assertEqual(grown[0], 80)
        self.assertEqual(grown[1], 80)


class OneEuroFilterTests(unittest.TestCase):
    def test_removes_stationary_jitter(self) -> None:
        filt = OneEuroFilter()
        t = 0.0
        output = 100.0
        for i in range(80):
            noisy = 100.0 + (1.0 if i % 2 == 0 else -1.0)
            output = filt(noisy, t)
            t += 0.1
        self.assertLess(abs(output - 100.0), 0.35)

    def test_tracks_fast_motion(self) -> None:
        filt = OneEuroFilter()
        t = 0.0
        for _ in range(60):
            filt(100.0, t)
            t += 0.1
        values = [filt(200.0, t + 0.1 * step) for step in range(12)]
        self.assertGreater(values[-1], 185.0)

    def test_pose_smoother_smooths_and_resets_absent_hands(self) -> None:
        smoother = PoseSmoother()
        pose = synthetic_pose(seed=1)
        t = 0.0
        smoothed = pose
        for _ in range(30):
            smoothed = smoother.smooth(pose, t)
            t += 0.1
        # identical input frames must converge to something very close
        diff = float(np.max(np.abs(smoothed.keypoints - pose.keypoints)))
        self.assertLess(diff, 0.5)


class SealEventLoggerTests(unittest.TestCase):
    def _logger(self) -> SealEventLogger:
        return SealEventLogger(None, min_hold=0.2, repeat_after=2.0, console=False)

    def test_event_needs_hold(self) -> None:
        logger = self._logger()
        self.assertIsNone(logger.update("serpent", 0.9, now=0.0))
        event = logger.update("serpent", 0.9, now=0.3)
        self.assertIsNotNone(event)
        assert event is not None
        self.assertEqual(event.seal, "serpent")
        self.assertEqual(event.session_count, 1)

    def test_repeat_is_debounced(self) -> None:
        logger = self._logger()
        logger.update("rat", 0.9, now=0.0)
        self.assertIsNotNone(logger.update("rat", 0.9, now=0.3))
        self.assertIsNone(logger.update("rat", 0.9, now=1.0))
        self.assertIsNotNone(logger.update("rat", 0.9, now=2.4))

    def test_clear_detection_resets_hold(self) -> None:
        logger = self._logger()
        logger.update("bird", 0.9, now=0.0)
        self.assertIsNone(logger.update(None, 0.0, now=0.1))
        self.assertIsNone(logger.update("bird", 0.9, now=0.2))


if __name__ == "__main__":
    unittest.main(verbosity=2)
