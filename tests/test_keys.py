"""Tests for sign-triggered key presses. No key is ever really pressed."""

from __future__ import annotations

import contextlib
import ctypes
import io
import os
import tempfile
import unittest
from pathlib import Path

from paircam.bindings import SIGN_NAMES, TEMPLATE, Binding, KeyPresser, parse_binding, parse_config
from paircam.keyboard import KEYS, windows_input

NAMES = {code: name for name, code in KEYS.items()}


class FakeKeyboard:
    def __init__(self):
        self.events = []

    def send(self, code, down):
        self.events.append(("+" if down else "-") + NAMES[code])

    def close(self):
        self.events.append("closed")

    def take(self):
        events, self.events = self.events, []
        return events


def presser(content, **kwargs):
    keyboard = FakeKeyboard()
    return KeyPresser(keyboard, parse_config("[keys]\n" + content), **kwargs), keyboard


class ConfigTests(unittest.TestCase):
    def test_bindings(self):
        self.assertIsNone(parse_binding("  "))
        self.assertEqual(parse_binding("Space"), Binding(("space",)))
        self.assertEqual(parse_binding("ctrl + Shift+m"), Binding(("ctrl", "shift", "m")))
        self.assertEqual(parse_binding("hold w"), Binding(("w",), hold=True))
        for wrong in ("banana", "ctrl+", "hold", "a+a"):
            with self.subTest(wrong), self.assertRaises(ValueError):
                parse_binding(wrong)

    def test_punctuation_keys_survive_the_file_format(self):
        for key in "-=[];'`\\,./":
            with self.subTest(key):
                self.assertEqual(parse_config(f"[keys]\nok = {key}\n").bindings, {"ok": Binding((key,))})

    def test_template_is_valid_and_presses_nothing(self):
        config = parse_config(TEMPLATE)
        self.assertEqual((config.bindings, config.problems), ({}, []))
        for name in SIGN_NAMES:
            self.assertIn(f"\n{name} =\n", TEMPLATE)

    def test_one_mistake_does_not_disable_the_rest(self):
        config = parse_config("[keys]\nok = banana\ntigr = a\ntiger = b\n[timing]\ndelay = soon\nrelease = 1\n")
        self.assertEqual(config.bindings, {"tiger": Binding(("b",))})
        self.assertEqual((config.delay, config.release, len(config.problems)), (0.15, 1.0, 3))

    def test_camera_number(self):
        self.assertEqual(parse_config(TEMPLATE).camera, 0)
        self.assertEqual(parse_config("[camera]\nnumber = 2\n").camera, 2)
        self.assertEqual(len(parse_config("[camera]\nnumber = front\n").problems), 1)

    def test_broken_file_is_reported(self):
        for content in ("ok = a", "[keys]\nok = a\nok = b\n"):
            with self.subTest(content):
                config = parse_config(content)
                self.assertEqual((config.bindings, len(config.problems)), ({}, 1))


class PresserTests(unittest.TestCase):
    def test_tap_is_pressed_once_per_sign(self):
        keys, keyboard = presser("ok = ctrl+m")
        keys.update({"ok"}, 0.0)
        self.assertEqual(keyboard.take(), [])  # not seen for long enough yet
        keys.update({"ok"}, 0.2)
        self.assertEqual(keyboard.take(), ["+ctrl", "+m"])
        for step in range(50):
            keys.update({"ok"}, 0.3 + step * 0.1)
        self.assertEqual(keyboard.take(), ["-m", "-ctrl"])
        keys.update((), 6.0)
        keys.update({"ok"}, 6.1)
        keys.update({"ok"}, 6.3)
        self.assertEqual(keyboard.take(), ["+ctrl", "+m"])

    def test_glimpse_presses_nothing(self):
        keys, keyboard = presser("ok = a")
        keys.update({"ok"}, 0.0)
        for step in range(1, 20):
            keys.update((), step * 0.1)
        self.assertEqual(keyboard.take(), [])

    def test_hold_survives_dropouts_and_ends_with_the_sign(self):
        keys, keyboard = presser("tiger = hold w")
        for now, seen in ((0.0, 1), (0.2, 1), (0.3, 0), (0.4, 1), (0.5, 0), (0.6, 0)):
            keys.update({"tiger"} if seen else (), now)
        self.assertEqual(keyboard.take(), ["+w"])
        keys.update((), 0.7)
        self.assertEqual(keyboard.take(), ["-w"])

    def test_key_shared_by_two_signs_stays_down_until_both_end(self):
        keys, keyboard = presser("ok = hold shift\nhello = hold shift+w")
        keys.update({"ok", "hello"}, 0.0)
        keys.update({"ok", "hello"}, 0.2)
        self.assertEqual(sorted(keyboard.take()), ["+shift", "+w"])
        keys.update({"ok"}, 0.6)
        self.assertEqual(keyboard.take(), ["-w"])
        keys.update((), 1.0)
        self.assertEqual(keyboard.take(), ["-shift"])

    def test_nothing_stays_down_after_toggle_or_close(self):
        for stop in (KeyPresser.toggle, KeyPresser.close):
            with self.subTest(stop.__name__):
                keys, keyboard = presser("ok = hold w")
                keys.update({"ok"}, 0.0)
                keys.update({"ok"}, 0.2)
                stop(keys)
                self.assertEqual(keyboard.take()[:2], ["+w", "-w"])
                self.assertFalse(keys.enabled and stop is KeyPresser.toggle)

    def test_switched_off_presses_nothing(self):
        keys, keyboard = presser("ok = a")
        keys.toggle()
        keys.update({"ok"}, 0.0)
        keys.update({"ok"}, 1.0)
        self.assertEqual(keyboard.take(), [])

    def test_own_window_ignores_keys_while_they_echo(self):
        keys, _ = presser("ok = q")
        self.assertFalse(keys.echoing(0.0))
        keys.update({"ok"}, 0.0)
        keys.update({"ok"}, 0.2)
        self.assertTrue(keys.echoing(0.2))
        keys.update({"ok"}, 0.3)
        self.assertTrue(keys.echoing(0.5))
        self.assertFalse(keys.echoing(0.7))

    def test_refused_key_does_not_crash(self):
        keys, keyboard = presser("ok = a")

        def refuse(_code, _down):
            raise OSError("no")

        keyboard.send = refuse
        with contextlib.redirect_stderr(io.StringIO()) as errors:
            keys.update({"ok"}, 0.0)
            keys.update({"ok"}, 0.2)
        self.assertIn("could not press a", errors.getvalue())

    def test_file_is_created_and_reloaded(self):
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            path = Path(folder) / "keys.ini"
            keyboard = FakeKeyboard()
            keys = KeyPresser(keyboard, path=path)
            self.assertIn("none chosen", keys.status())
            path.write_text(TEMPLATE.replace("\nok =\n", "\nok = hold w\n"), encoding="utf-8-sig")
            for now in (1.0, 1.2):
                keys.update({"ok"}, now)
            self.assertEqual(keyboard.take(), ["+w"])
            path.write_text(TEMPLATE, encoding="utf-8")
            os.utime(path, (1, 1))
            keys.update({"ok"}, 2.0)
            self.assertEqual(keyboard.take(), ["-w"])  # changing the file lets go first


class WindowsRecordTests(unittest.TestCase):
    def test_size_matches_what_windows_expects(self):
        self.assertEqual(ctypes.sizeof(windows_input(KEYS["a"], True)), 40 if ctypes.sizeof(ctypes.c_void_p) == 8 else 28)

    def test_known_codes(self):
        for name, scan, flags in (("w", 0x11, 8), ("space", 0x39, 8), ("f12", 0x58, 8), ("up", 0x48, 9), ("rctrl", 0x1D, 9)):
            with self.subTest(name):
                key = windows_input(KEYS[name], True).value.key
                self.assertEqual((key.virtual, key.scan, key.flags), (0, scan, flags))
                self.assertEqual(windows_input(KEYS[name], False).value.key.flags, flags | 2)
        num8 = windows_input(KEYS["num8"], True).value.key
        self.assertEqual((num8.virtual, num8.scan, num8.flags), (0x68, 0x48, 0))
        self.assertEqual(windows_input(KEYS["volumeup"], True).value.key.virtual, 0xAF)
        self.assertEqual(windows_input(KEYS["f13"], True).value.key.virtual, 0x7C)
        self.assertEqual(windows_input(KEYS["mouseright"], False).value.mouse.flags, 0x10)


if __name__ == "__main__":
    unittest.main()
