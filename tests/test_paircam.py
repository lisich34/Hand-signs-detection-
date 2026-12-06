"""Tests for the v3 whole-seal pipeline. No camera or model download needed."""

from __future__ import annotations

import contextlib
import csv
import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from gesturecam.event_log import GestureEventLogger
from gesturecam.synthetic import bird_hand, hello_hand, middle_finger_hand, ok_hand
from main3 import Pipeline
from paircam import detector as det
from paircam.bindings import KeyPresser, parse_config
from paircam.events import SealEventLogger
from paircam.keyboard import KEYS
from paircam.seals import JAPANESE, MODEL_CLASSES, SEALS

GREY = det.PAD_VALUE


class FakeSession:
    """Stands in for the network: "detects" any bright blob in its input.

    The box it reports is the blob's true extent, so the detector's coordinate
    maths is checked end to end.  ``classify(longest_side)`` picks the class.
    """

    def __init__(self, classify, score=0.9):
        self.classify = classify
        self.score = score
        self.sizes = []

    def get_inputs(self):
        return [SimpleNamespace(name="images")]

    def run(self, _outputs, feeds):
        image = feeds["images"][0]
        cells, strides = det._anchor_grid()
        output = np.zeros((1, len(cells), 5 + len(MODEL_CLASSES)), dtype=np.float32)
        ys, xs = np.where(image[0] > 200)
        if len(xs):
            size = np.array([np.ptp(xs) + 1, np.ptp(ys) + 1], dtype=np.float32)
            middle = np.array([xs.min(), ys.min()]) + size / 2
            self.sizes.append(float(size.max()))
            output[0, 0, :2] = middle / strides[0] - cells[0]
            output[0, 0, 2:4] = np.log(size / strides[0])
            output[0, 0, 4] = 1.0
            output[0, 0, 5 + self.classify(float(size.max()))] = self.score
        return [output]


def frame_with_blob(x1, y1, x2, y2, shape=(720, 1280)):
    frame = np.full((*shape, 3), GREY, dtype=np.uint8)
    frame[y1:y2, x1:x2] = 255
    return frame


RAT, HORSE = MODEL_CLASSES.index("rat"), MODEL_CLASSES.index("horse")


class SealTableTests(unittest.TestCase):
    def test_every_seal_is_unique_and_named(self):
        self.assertEqual(len(MODEL_CLASSES), 16)  # must match the network output
        self.assertEqual(len(set(SEALS)), 14)
        self.assertEqual(set(SEALS), set(JAPANESE))


class DetectorTests(unittest.TestCase):
    def test_box_maps_back_to_frame_pixels(self):
        for box in ((100, 80, 300, 330), (900, 400, 1200, 700), (300, 60, 900, 660)):
            with self.subTest(box=box):
                found = det.SealDetector(session=FakeSession(lambda _: RAT)).detect(frame_with_blob(*box))
                self.assertEqual(found.seal, "rat")
                np.testing.assert_allclose(found.box, box, atol=8)

    def test_identify_look_normalizes_seal_size(self):
        for box in ((600, 300, 700, 400), (340, 60, 940, 660)):  # far away / very close
            with self.subTest(box=box):
                session = FakeSession(lambda _: RAT)
                det.SealDetector(session=session).detect(frame_with_blob(*box))
                self.assertEqual(len(session.sizes), 4)
                for size in session.sizes[2:]:
                    self.assertAlmostEqual(size, det.TARGET_SIZE, delta=6)

    def test_close_up_misreading_is_corrected(self):
        # A network that misreads big seals, like the real one does.
        session = FakeSession(lambda size: HORSE if size > 160 else RAT)
        self.assertEqual(det.SealDetector(session=session).detect(frame_with_blob(340, 60, 940, 660)).seal, "rat")

    def test_empty_frame_has_no_detection(self):
        empty = np.full((720, 1280, 3), GREY, dtype=np.uint8)
        self.assertIsNone(det.SealDetector(session=FakeSession(lambda _: RAT)).detect(empty))

    def test_custom_model_path_must_exist(self):
        with self.assertRaises(RuntimeError):
            det.ensure_model(Path("/nonexistent/model.onnx"))


class FakeTracker:
    def __init__(self, *hands):
        self.hands = [
            SimpleNamespace(landmarks_px=points, handedness=side, score=1.0)
            for points, side in zip(hands, ("Left", "Right"))
        ]

    def process(self, _frame):
        return self.hands

    def close(self):
        pass


SEAL_AREA = (500, 200, 700, 420)
EMPTY = (0, 0, 0, 0)


class PipelineTests(unittest.TestCase):
    def run_frames(self, *, blob=EMPTY, hands=(), score=0.9, mode="both", frames=15):
        """Returns (labels found in the last frame, logged seals, logged signs)."""
        with tempfile.TemporaryDirectory() as folder:
            pipeline = Pipeline(
                det.SealDetector(session=FakeSession(lambda _: RAT, score=score)),
                FakeTracker(*hands),
                SealEventLogger(Path(folder) / "seals.csv", min_hold=0.0, console=False),
                GestureEventLogger(Path(folder) / "signs.csv", min_hold=0.0, console=False),
                mode=mode,
            )
            for _ in range(frames):
                found = pipeline.process(frame_with_blob(*blob))
            pipeline.close()
            with open(Path(folder) / "seals.csv", newline="", encoding="utf-8") as handle:
                seals = [row["seal"] for row in csv.DictReader(handle)]
            with open(Path(folder) / "signs.csv", newline="", encoding="utf-8") as handle:
                signs = [row["key"] for row in csv.DictReader(handle)]
            return found, seals, signs

    def test_held_seal_is_logged_once(self):
        self.assertEqual(self.run_frames(blob=SEAL_AREA), (["RAT"], ["rat"], []))

    def test_low_score_is_never_logged(self):
        self.assertEqual(self.run_frames(blob=SEAL_AREA, score=0.4), ([], [], []))

    def test_regular_signs_are_found_without_a_seal(self):
        for make, label, key in (
            (hello_hand, "HELLO", "hello"),
            (ok_hand, "OK SIGN", "ok"),
            (middle_finger_hand, "MIDDLE FINGER", "middle"),
        ):
            with self.subTest(sign=key):
                self.assertEqual(self.run_frames(hands=[make()]), ([label], [], [key]))

    def test_one_hand_stand_ins_are_not_reported_as_seals(self):
        self.assertEqual(self.run_frames(hands=[bird_hand()]), ([], [], []))

    def test_seal_wins_over_signs(self):
        hand = hello_hand(center=(600.0, 420.0), scale=100.0)
        self.assertEqual(self.run_frames(blob=SEAL_AREA, hands=[hand]), (["RAT"], ["rat"], []))

    def test_possible_seal_blocks_only_the_hands_it_touches(self):
        inside = hello_hand(center=(600.0, 420.0), scale=100.0)
        outside = ok_hand(center=(1100.0, 600.0), scale=100.0)
        found, seals, signs = self.run_frames(blob=SEAL_AREA, score=0.4, hands=[inside, outside])
        self.assertEqual((found, seals, signs), (["OK SIGN"], [], ["ok"]))

    def test_visible_seal_and_sign_press_their_keys(self):
        for blob, hands, key in ((SEAL_AREA, (), "f13"), (EMPTY, [ok_hand()], "f14")):
            with self.subTest(key=key):
                sent = []
                keyboard = SimpleNamespace(send=lambda code, down: sent.append((code, down)), close=lambda: None)
                config = parse_config("[keys]\nrat = f13\nok = f14\n[timing]\ndelay = 0\n")
                pipeline = Pipeline(
                    det.SealDetector(session=FakeSession(lambda _: RAT)),
                    FakeTracker(*hands),
                    SealEventLogger(console=False),
                    GestureEventLogger(console=False),
                    keys=KeyPresser(keyboard, config),
                )
                with contextlib.redirect_stdout(io.StringIO()):
                    for _ in range(15):
                        pipeline.process(frame_with_blob(*blob))
                    pipeline.close()
                self.assertEqual(sent, [(KEYS[key], True), (KEYS[key], False)])

    def test_modes_switch_each_recognizer_off(self):
        outside = ok_hand(center=(1100.0, 600.0), scale=100.0)
        self.assertEqual(self.run_frames(blob=SEAL_AREA, hands=[outside], mode="signs"), (["OK SIGN"], [], ["ok"]))
        self.assertEqual(self.run_frames(hands=[outside], mode="seals"), ([], [], []))


if __name__ == "__main__":
    unittest.main()
