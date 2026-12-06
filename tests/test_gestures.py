"""Unit tests for gesture geometry, smoothing and event logging.

Run with::

    python -m unittest discover -s tests -v

No camera and no MediaPipe model needed — hands are synthesized.
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gesturecam import synthetic  # noqa: E402
from gesturecam.event_log import GestureEventLogger  # noqa: E402
from gesturecam.gestures import (  # noqa: E402
    BIRD,
    HELLO,
    HORSE,
    MIDDLE,
    OK,
    RAT,
    SERPENT,
    UNKNOWN,
    FeatureRange,
    GestureRecognizer,
    GestureResult,
    GestureSmoother,
    Sign,
)

ROTATIONS = (0.0, 25.0, 90.0, 165.0)

SIGN_FACTORIES = {
    HELLO: synthetic.hello_hand,
    OK: synthetic.ok_hand,
    SERPENT: synthetic.serpent_hand,
    BIRD: synthetic.bird_hand,
    HORSE: synthetic.horse_hand,
    RAT: synthetic.rat_hand,
    MIDDLE: synthetic.middle_finger_hand,
}


class GestureClassificationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.recognizer = GestureRecognizer()

    def test_every_sign_in_any_rotation(self) -> None:
        for expected, factory in SIGN_FACTORIES.items():
            for rotation in ROTATIONS:
                with self.subTest(sign=expected, rotation=rotation):
                    hand = factory(rotation=rotation, scale=300.0, center=(640.0, 500.0))
                    result = self.recognizer.classify(hand)
                    self.assertEqual(result.key, expected)
                    self.assertGreater(result.confidence, 0.75)
                    self.assertTrue(result.detected)

    def test_fist_is_unknown(self) -> None:
        hand = synthetic.fist_hand(scale=300.0, center=(640.0, 500.0))
        result = self.recognizer.classify(hand)
        self.assertEqual(result.key, UNKNOWN)
        self.assertFalse(result.detected)
        self.assertEqual(result.confidence, 0.0)

    def test_scale_invariance(self) -> None:
        small = self.recognizer.classify(synthetic.hello_hand(scale=80.0, center=(200.0, 200.0)))
        large = self.recognizer.classify(synthetic.hello_hand(scale=900.0, center=(960.0, 540.0)))
        self.assertEqual(small.key, large.key)
        self.assertAlmostEqual(small.confidence, large.confidence, places=2)

    def test_serpent_requires_fingers_together(self) -> None:
        # Two fingers up but spread apart is not the serpent seal.
        spread = synthetic.make_hand(
            {"ring": 1.0, "pinky": 1.0},
            angles={"index": -120.0},
            scale=300.0,
            center=(640.0, 500.0),
        )
        self.assertEqual(self.recognizer.classify(spread).key, UNKNOWN)

    def test_hello_is_not_confused_with_partial_signs(self) -> None:
        # All four fingers up must pick the open palm, never bird/rat/OK.
        result = self.recognizer.classify(synthetic.hello_hand(scale=300.0, center=(640.0, 500.0)))
        self.assertEqual(result.key, HELLO)

    def test_finger_scores_cover_all_fingers(self) -> None:
        analysis = self.recognizer.analyze(synthetic.hello_hand(scale=250.0, center=(480.0, 360.0)))
        self.assertEqual(set(analysis.fingers), {"thumb", "index", "middle", "ring", "pinky"})
        for name, score in analysis.fingers.items():
            self.assertGreaterEqual(score, 0.0, name)
            self.assertLessEqual(score, 1.0, name)
        for name in ("index", "middle", "ring", "pinky"):
            self.assertGreater(analysis.fingers[name], 0.85, name)

    def test_derived_features_are_in_palm_units(self) -> None:
        analysis = self.recognizer.analyze(synthetic.ok_hand(scale=250.0, center=(480.0, 360.0)))
        self.assertLess(analysis.pinch, 0.1)
        self.assertGreater(analysis.spread, 0.2)
        self.assertGreater(analysis.index_middle_gap, 0.0)

    def test_invalid_landmark_shape_raises(self) -> None:
        with self.assertRaises(ValueError):
            self.recognizer.classify([[0.0, 0.0], [1.0, 1.0]])

    def test_custom_sign_can_be_added(self) -> None:
        peace = Sign(
            key="peace",
            label="PEACE",
            icon="✌",
            description="index + middle up and spread, ring + pinky folded",
            up=("index", "middle"),
            down=("ring", "pinky"),
            ranges=(FeatureRange("index_middle_gap", 0.35, 1.20),),
        )
        recognizer = GestureRecognizer(signs=(peace,))
        hand = synthetic.make_hand(
            {"ring": 1.0, "pinky": 1.0},
            angles={"index": -120.0},
            scale=300.0,
            center=(640.0, 500.0),
        )
        result = recognizer.classify(hand)
        self.assertEqual(result.key, "peace")
        self.assertGreater(result.confidence, 0.75)


class GestureSmootherTests(unittest.TestCase):
    def test_requires_enough_agreeing_frames(self) -> None:
        smoother = GestureSmoother(window=5, min_votes=3)
        hello = GestureResult(HELLO, 0.9)

        self.assertFalse(smoother.update("Right", hello).stable)
        self.assertFalse(smoother.update("Right", hello).stable)
        self.assertTrue(smoother.update("Right", hello).stable)

    def test_majority_beats_single_outlier(self) -> None:
        smoother = GestureSmoother(window=5, min_votes=3)
        for _ in range(3):
            smoother.update("Right", GestureResult(HELLO, 0.9))

        outlier = smoother.update("Right", GestureResult(MIDDLE, 0.9))
        self.assertEqual(outlier.key, HELLO)
        self.assertTrue(outlier.stable)

    def test_hands_are_tracked_independently(self) -> None:
        smoother = GestureSmoother(window=5, min_votes=2)
        for _ in range(2):
            smoother.update("Left", GestureResult(OK, 0.8))
            smoother.update("Right", GestureResult(HELLO, 0.8))

        self.assertEqual(smoother.update("Left", GestureResult(OK, 0.8)).key, OK)
        self.assertEqual(smoother.update("Right", GestureResult(HELLO, 0.8)).key, HELLO)

    def test_invalid_configuration_raises(self) -> None:
        with self.assertRaises(ValueError):
            GestureSmoother(window=3, min_votes=5)


class EventLoggerTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.csv_path = Path(self._tmp.name) / "events.csv"
        self.logger = GestureEventLogger(
            self.csv_path,
            min_hold=0.1,
            repeat_after=2.0,
            console=False,
        )
        self.addCleanup(self.logger.close)

    def test_event_requires_hold_time(self) -> None:
        result = GestureResult(HELLO, 0.9)
        self.assertIsNone(self.logger.update("Right", result, now=0.0))
        event = self.logger.update("Right", result, now=0.5)
        self.assertIsNotNone(event)
        assert event is not None
        self.assertEqual(event.key, HELLO)
        self.assertEqual(event.gesture, "HELLO")
        self.assertEqual(event.session_count, 1)

    def test_repeat_is_debounced_until_repeat_after(self) -> None:
        result = GestureResult(HELLO, 0.9)
        self.logger.update("Right", result, now=0.0)
        self.assertIsNotNone(self.logger.update("Right", result, now=0.5))
        self.assertIsNone(self.logger.update("Right", result, now=1.0))
        self.assertIsNone(self.logger.update("Right", result, now=2.4))
        self.assertIsNotNone(self.logger.update("Right", result, now=2.6))

    def test_switch_gesture_logs_after_min_hold(self) -> None:
        self.logger.update("Right", GestureResult(HELLO, 0.9), now=0.0)
        self.assertIsNotNone(self.logger.update("Right", GestureResult(HELLO, 0.9), now=0.5))

        # Changing gesture restarts the hold timer so flickers are not logged.
        self.assertIsNone(self.logger.update("Right", GestureResult(OK, 0.8), now=0.6))

        event = self.logger.update("Right", GestureResult(OK, 0.8), now=0.75)
        self.assertIsNotNone(event)
        assert event is not None
        self.assertEqual(event.key, OK)

    def test_unstable_and_unknown_are_ignored(self) -> None:
        unstable = GestureResult(HELLO, 0.9, stable=False)
        self.assertIsNone(self.logger.update("Right", unstable, now=0.0))
        self.assertIsNone(self.logger.update("Right", unstable, now=5.0))
        self.assertIsNone(self.logger.update("Right", GestureResult(UNKNOWN, 0.0), now=5.0))

    def test_csv_contents(self) -> None:
        self.logger.update("Right", GestureResult(HELLO, 0.9), now=0.0)
        self.logger.update("Right", GestureResult(HELLO, 0.9), now=0.5)

        lines = self.csv_path.read_text(encoding="utf-8").strip().splitlines()
        self.assertEqual(len(lines), 2)  # header + one event
        self.assertTrue(lines[0].startswith("timestamp_iso,gesture,key,hand"))
        self.assertIn("HELLO", lines[1])
        self.assertIn("Right", lines[1])

    def test_muted_logger_records_nothing(self) -> None:
        self.assertFalse(self.logger.toggle())  # mute
        self.assertIsNone(self.logger.update("Right", GestureResult(HELLO, 0.9), now=0.0))
        self.assertIsNone(self.logger.update("Right", GestureResult(HELLO, 0.9), now=1.0))
        self.assertTrue(self.logger.toggle())  # resume
        self.assertEqual(self.logger.counts[HELLO], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
