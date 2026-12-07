"""Tests for keyboard macros. No key is ever really pressed."""

from __future__ import annotations

import contextlib
import io
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path

from paircam.bindings import TEMPLATE, Binding, KeyPresser, parse_binding, parse_config
from paircam.macros import TAP_SECONDS, MacroPlayer, parse_macro, play, split_steps

from test_keys import FakeKeyboard


def record(text):
    """Play a macro instantly and return what happened, waits included."""
    events = []
    play(
        parse_macro(text).actions,
        lambda name: events.append("+" + name),
        lambda name: events.append("-" + name),
        lambda seconds: events.append(f"wait {seconds:g}") or True,
    )
    return [event for event in events if event != f"wait {TAP_SECONDS:g}"]


def wait_until(condition, timeout=2.0):
    end = time.monotonic() + timeout
    while not condition() and time.monotonic() < end:
        time.sleep(0.005)
    return condition()


class ParseTests(unittest.TestCase):
    def test_steps(self):
        self.assertEqual(
            record("q, wait 0.2, ctrl+s, wait 300ms"),
            ["+q", "-q", "wait 0.2", "+ctrl", "+s", "-s", "-ctrl", "wait 0.3"],
        )
        self.assertEqual(record("hold w 1.5"), ["+w", "wait 1.5", "-w"])
        self.assertEqual(record("down shift, a, up shift"), ["+shift", "+a", "-a", "-shift"])

    def test_new_lines_work_like_commas(self):
        self.assertEqual(record("\n  q\n  wait 1\n\n  e\n"), ["+q", "-q", "wait 1", "+e", "-e"])

    def test_typing(self):
        self.assertEqual(record('type "Hi!"'), ["+shift", "+h", "-h", "-shift", "+i", "-i", "+shift", "+1", "-1", "-shift"])
        self.assertEqual(record("type a b"), ["+a", "-a", "+space", "-space", "+b", "-b"])
        self.assertEqual(record(r'type "a, \"b\"\n"')[2:4], ["+,", "-,"])
        self.assertEqual(record(r'type "\n"'), ["+enter", "-enter"])

    def test_comma_key(self):
        self.assertEqual(split_steps(","), [","])
        self.assertEqual(split_steps("ctrl+,"), ["ctrl+,"])
        self.assertEqual(record("q, comma"), ["+q", "-q", "+,", "-,"])

    def test_mistakes_name_the_step(self):
        for text, message in (
            ("q, wiat 1", "step 2 'wiat 1'"),
            ("wait forever", "not a number"),
            ("wait 90", "between 0 and 60"),
            ("hold w", "how long to hold"),
            ('type "ž"', "cannot type"),
            ('type "open', "not closed"),
            ("down banana", "unknown key 'banana'"),
        ):
            with self.subTest(text), self.assertRaisesRegex(ValueError, message):
                parse_macro(text)

    def test_nothing_stays_down(self):
        self.assertEqual(record("down shift, down w, a"), ["+shift", "+w", "+a", "-a", "-w", "-shift"])
        self.assertEqual(record("up shift, q"), ["+q", "-q"])  # up of a key it never pressed does nothing


class BindingTests(unittest.TestCase):
    def test_plain_keys_are_not_macros(self):
        self.assertEqual(parse_binding("up"), Binding(("up",)))
        self.assertEqual(parse_binding("hold w"), Binding(("w",), hold=True))
        self.assertEqual(parse_binding(","), Binding((",",)))

    def test_macro_kinds(self):
        config = parse_config(
            "[macros]\ngreet = type \"gg\", enter\nempty =\n"
            "[keys]\nok = macro greet\nhello = repeat greet\nmiddle = q, wait 0.1, e\ntiger = repeat space\n"
            "dog = type hi\nox = hold w 2\n"
        )
        self.assertEqual(config.problems, [])
        self.assertEqual(list(config.macros), ["greet"])
        b = config.bindings
        self.assertEqual((str(b["ok"]), str(b["hello"]), str(b["middle"])), ("macro greet", "repeat greet", "macro 3 steps"))
        self.assertTrue(b["tiger"].repeat and b["tiger"].macro is not None)
        self.assertIsNotNone(b["dog"].macro)
        self.assertIsNotNone(b["ox"].macro)  # hold with a time is a macro, not a held key

    def test_mistakes_are_reported_and_the_rest_works(self):
        config = parse_config("[macros]\nbad = wait soon\n[keys]\nok = macro bad\nhello = macro nope\ntiger = a\n")
        self.assertEqual(list(config.bindings), ["tiger"])
        self.assertEqual(len(config.problems), 3)
        self.assertIn("macro bad", config.problems[0])

    def test_template_examples_are_valid(self):
        examples = "\n".join(
            line[2:] for line in TEMPLATE.split("\n[macros]\n")[1].split("\n[timing]\n")[0].splitlines()
            if line.startswith("# ") and ("=" in line or line.startswith("#     "))
        )
        config = parse_config("[macros]\n" + examples)
        self.assertEqual(config.problems, [])
        self.assertEqual(sorted(config.macros), ["combo", "dash", "greet"])


class PlayerTests(unittest.TestCase):
    def presser(self, content):
        keyboard = FakeKeyboard()
        keys = KeyPresser(keyboard, parse_config(content))
        self.addCleanup(keys.release_all)
        return keys, keyboard

    def test_macro_plays_once_per_sign_in_the_background(self):
        keys, keyboard = self.presser("[keys]\nok = a, wait 0.05, b\n")
        keys.update({"ok"}, 0.0)
        pressed = keys.update({"ok"}, 0.2)
        self.assertEqual([name for name, _ in pressed], ["ok"])
        self.assertTrue(keys.echoing())
        self.assertTrue(wait_until(lambda: len(keyboard.events) == 4))
        self.assertEqual(keyboard.take(), ["+a", "-a", "+b", "-b"])
        keys.update({"ok"}, 0.5)  # still the same sign: not again
        keys.update((), 1.0)
        keys.update({"ok"}, 1.1)
        keys.update({"ok"}, 1.3)
        self.assertTrue(wait_until(lambda: len(keyboard.events) == 4))

    def test_macro_finishes_after_the_sign_is_gone(self):
        keys, keyboard = self.presser("[keys]\nok = a, wait 0.15, b\n")
        keys.update({"ok"}, 0.0)
        keys.update({"ok"}, 0.2)
        keys.update((), 1.0)
        self.assertTrue(wait_until(lambda: "-b" in keyboard.events))

    def test_repeat_stops_with_the_sign_and_lets_go(self):
        keys, keyboard = self.presser("[keys]\nok = repeat down shift, wait 0.02, q\n")
        keys.update({"ok"}, 0.0)
        keys.update({"ok"}, 0.2)
        self.assertTrue(wait_until(lambda: keyboard.events.count("+q") >= 3))
        keys.update((), 1.0)
        self.assertTrue(wait_until(lambda: not keys._macros.busy()))
        events = keyboard.take()
        self.assertEqual(events.count("+shift"), events.count("-shift"))
        self.assertEqual(events.count("+q"), events.count("-q"))

    def test_shared_key_is_not_cut_short_by_a_macro(self):
        keys, keyboard = self.presser("[keys]\nok = hold shift\nhello = down shift, a, up shift\n")
        keys.update({"ok", "hello"}, 0.0)
        keys.update({"ok", "hello"}, 0.2)
        self.assertTrue(wait_until(lambda: not keys._macros.busy()))
        self.assertEqual(keyboard.take(), ["+shift", "+a", "-a"])  # shift stays down for ok

    def test_switching_off_stops_a_long_macro_at_once(self):
        keys, keyboard = self.presser("[keys]\nok = down w, wait 30, e\n")
        keys.update({"ok"}, 0.0)
        keys.update({"ok"}, 0.2)
        self.assertTrue(wait_until(lambda: "+w" in keyboard.events))
        started = time.monotonic()
        keys.toggle()
        self.assertLess(time.monotonic() - started, 1.0)
        self.assertFalse(keys._macros.busy())
        self.assertEqual(keyboard.take(), ["+w", "-w"])

    def test_player_runs_one_macro_per_sign(self):
        gate = threading.Event()
        player = MacroPlayer(lambda name: gate.wait(1), lambda name: None)
        macro = parse_macro("a")
        self.assertTrue(player.start("ok", macro))
        self.assertFalse(player.start("ok", macro))
        self.assertTrue(player.start("hello", macro))
        gate.set()
        self.assertTrue(wait_until(lambda: not player.busy()))

    def test_reloading_the_file_sets_a_notice(self):
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            path = Path(folder) / "keys.ini"
            keys = KeyPresser(FakeKeyboard(), path=path)
            self.assertIsNone(keys.notice)
            path.write_text(TEMPLATE.replace("\nok =\n", "\nok = macro nope\n"), encoding="utf-8")
            os.utime(path, (5, 5))
            keys.update((), 1.0)
            self.assertIn("1 mistake", keys.notice)
            path.write_text(TEMPLATE.replace("\nok =\n", "\nok = q, e\n"), encoding="utf-8")
            os.utime(path, (9, 9))
            keys.update((), 2.0)
            self.assertIn("1 sign(s) set", keys.notice)


if __name__ == "__main__":
    unittest.main()
