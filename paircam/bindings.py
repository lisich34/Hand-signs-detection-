"""Which sign presses which key or plays which macro: reads keys.ini and decides when."""

from __future__ import annotations

import configparser
import subprocess
import sys
import threading
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from .keyboard import KEYS
from .macros import TAP_SECONDS, Macro, MacroPlayer, is_step, parse_keys, parse_macro, split_steps
from .seals import SEALS
from .signs import REGULAR_SIGNS

SIGN_NAMES: Tuple[str, ...] = tuple(sign.key for sign in REGULAR_SIGNS) + SEALS

OWN_KEY_ECHO = 0.3  # how long our own window may still receive a key we sent

TEMPLATE = """\
# GestureCam: which key each hand sign presses.
# Save this file while the app is running and the change applies right away.
#
#   ok = space           press space once each time you make the sign
#   ok = ctrl+shift+m    several keys together
#   ok = hold w          keep w down for as long as you hold the sign
#   ok = macro greet     play the macro called greet, from [macros] below
#   ok = repeat spam     play a macro again and again while you hold the sign
#   ok = q, wait 0.2, e  a short macro written right here
#   ok =                 do nothing
#
# Keys:   a-z  0-9  f1-f24  space enter esc tab backspace capslock
#         up down left right  home end pageup pagedown insert delete printscreen
#         ctrl shift alt win  rctrl rshift ralt   - = [ ] ; ' ` \\ , . /  (or comma)
# Numpad: num0-num9 numplus numminus numstar numslash numdot numenter
# Media:  playpause nexttrack prevtrack stoptrack mute volumeup volumedown
# Mouse:  mouseleft mouseright mousemiddle
#
# Letters mean the key in that place on a US keyboard.

[keys]
{keys}

[macros]
# A macro is a list of steps, separated by commas or written on separate lines
# (indent the following lines). Steps:
#   q                 press and let go of q
#   ctrl+s            press keys together
#   wait 0.5          pause for half a second (also: wait 200ms)
#   hold w 1.5        keep w down for 1.5 seconds
#   down shift        press shift and keep it down ...
#   up shift          ... until here; whatever is still down at the end is let go
#   type "gg wp"      type text: plain US-keyboard characters, as on a US layout
#
# A macro keeps playing to the end even if you drop the sign; "repeat" stops
# when the sign goes away. K (key presses off) stops every macro at once.
#
# Examples - remove the # in front to use them:
# greet = enter, wait 0.1, type "gg wp", enter
# combo = q, wait 0.15, w, wait 0.15, e
# dash =
#     down shift
#     hold w 0.8
#     up shift

[timing]
# Seconds a sign must be seen before its key is pressed. Raise it if keys go off
# by accident, lower it for faster reactions.
delay = 0.15
# Seconds a sign must be gone before it counts as released.
release = 0.25

[camera]
# 0 is the first webcam. Try 1 or 2 if the wrong one opens, then restart the app.
number = 0
""".format(keys="\n".join(f"{name} =" for name in SIGN_NAMES))


@dataclass(frozen=True)
class Binding:
    keys: Tuple[str, ...] = ()
    hold: bool = False
    macro: Optional[Macro] = None
    repeat: bool = False  # play the macro again and again while the sign is held

    def __str__(self) -> str:
        if self.macro is not None:
            return ("repeat " if self.repeat else "macro ") + str(self.macro)
        return ("hold " if self.hold else "") + "+".join(self.keys)


def parse_binding(value: str, macros: Optional[Dict[str, Macro]] = None) -> Optional[Binding]:
    """``"hold ctrl+w"`` / ``"macro greet"`` / ``"q, wait 1, e"`` -> Binding.

    Empty -> None; raises ``ValueError`` on typos.
    """
    macros = macros or {}
    value = value.strip()
    if not value:
        return None
    first, _, rest = value.partition(" ")
    first, rest = first.lower(), rest.strip()
    if first == "macro":
        if rest.lower() not in macros:
            raise ValueError(f"there is no macro called '{rest}' in [macros]")
        return Binding(macro=macros[rest.lower()])
    if first == "repeat" and rest:
        macro = macros.get(rest.lower()) or parse_macro(rest)
        return Binding(macro=macro, repeat=True)
    steps = split_steps(value)
    if len(steps) == 1 and not is_step(steps[0]):
        return Binding(parse_keys(steps[0]))
    if len(steps) == 1 and first == "hold" and len(rest.split()) == 1:
        return Binding(parse_keys(rest), hold=True)
    return Binding(macro=parse_macro(value))


@dataclass
class KeyConfig:
    bindings: Dict[str, Binding] = field(default_factory=dict)
    macros: Dict[str, Macro] = field(default_factory=dict)
    delay: float = 0.15
    release: float = 0.25
    camera: int = 0
    problems: List[str] = field(default_factory=list)


def parse_config(content: str) -> KeyConfig:
    """Read what is valid and list the rest in ``problems``."""
    config = KeyConfig()
    parser = configparser.ConfigParser(interpolation=None, delimiters=("=",))
    try:
        parser.read_string(content)
    except configparser.Error as exc:
        config.problems.append(" ".join(str(exc).split()))
        return config

    for name, value in parser["macros"].items() if parser.has_section("macros") else ():
        try:
            macro = parse_macro(value, name)
        except ValueError as exc:
            config.problems.append(f"macro {name}: {exc}")
            continue
        if macro is not None:
            config.macros[name] = macro

    for name, value in parser["keys"].items() if parser.has_section("keys") else ():
        if name not in SIGN_NAMES:
            config.problems.append(f"unknown sign '{name}'")
            continue
        try:
            binding = parse_binding(value, config.macros)
        except ValueError as exc:
            config.problems.append(f"{name}: {exc}")
            continue
        if binding is not None:
            config.bindings[name] = binding

    for name in ("delay", "release"):
        value = parser.get("timing", name, fallback=None)
        if value is None:
            continue
        try:
            seconds = float(value)
            if not 0 <= seconds <= 10:
                raise ValueError
            setattr(config, name, seconds)
        except ValueError:
            config.problems.append(f"{name}: expected seconds between 0 and 10, got '{value}'")

    camera = parser.get("camera", "number", fallback="0").strip()
    if camera.isdecimal():
        config.camera = int(camera)
    else:
        config.problems.append(f"camera: expected a number like 0 or 1, got '{camera}'")
    return config


class KeyPresser:
    """Presses the bound keys while signs come and go.

    Call :meth:`update` once per frame with the signs that are visible.  Short
    recognition drop-outs neither release a held key nor press a key twice.
    """

    def __init__(self, keyboard, config: Optional[KeyConfig] = None, *, path: Optional[Path] = None) -> None:
        self.config = config or KeyConfig()
        self.enabled = True
        self._keyboard = keyboard
        self._lock = threading.RLock()  # macros press keys from their own threads
        self._macros = MacroPlayer(self._key_down, self._key_up)
        self.path = path
        self.notice: Optional[str] = None  # set when the file was reloaded, for the window
        self._stamp: Optional[Tuple[int, int]] = None
        self._next_check = 0.0
        self._down: Counter[str] = Counter()  # how many bindings want each key down
        self._first_seen: Dict[str, float] = {}
        self._last_seen: Dict[str, float] = {}
        self._fired: Dict[str, Binding] = {}
        self._taps: List[Tuple[float, Binding]] = []
        self._last_sent = float("-inf")
        if path is not None:
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(TEMPLATE, encoding="utf-8")
                print(f"created {path}: open it in a text editor to choose your keys")
            self._reload()

    # -- settings file ----------------------------------------------------- #
    def _reload(self) -> bool:
        try:
            info = self.path.stat()
            stamp = (info.st_mtime_ns, info.st_size)
            if stamp == self._stamp:
                return False
            content = self.path.read_text(encoding="utf-8-sig", errors="replace")  # Notepad may add a BOM
        except OSError:
            return False  # editors briefly remove the file while saving
        first = self._stamp is None
        self._stamp = stamp
        self.release_all()
        self.config = parse_config(content)
        chosen = ", ".join(f"{name} -> {binding}" for name, binding in self.config.bindings.items())
        print(f"{self.path}: {chosen or 'no keys chosen yet'}")
        for problem in self.config.problems:
            print(f"{self.path}: ignored, {problem}")
        if not first:
            problems = len(self.config.problems)
            self.notice = (
                f"{self.path.name} reloaded: {problems} mistake{'s' if problems != 1 else ''}, see console"
                if problems
                else f"{self.path.name} reloaded: {len(self.config.bindings)} sign(s) set"
            )
        return True

    def open_settings(self) -> None:
        """Show the settings file in the system's text editor."""
        if self.path is None:
            return
        command = "notepad" if sys.platform == "win32" else "xdg-open"
        try:
            subprocess.Popen([command, str(self.path.resolve())], stderr=subprocess.DEVNULL)
        except OSError as exc:
            print(f"could not open {self.path}: {exc}", file=sys.stderr)

    # -- pressing ---------------------------------------------------------- #
    def _send(self, name: str, down: bool) -> None:
        try:
            self._keyboard.send(KEYS[name], down)
        except OSError as exc:  # e.g. the Windows lock screen or an admin prompt
            print(f"could not {'press' if down else 'release'} {name}: {exc}", file=sys.stderr)

    # A key goes down when the first sign or macro wants it and up when the last
    # one lets go, so two of them sharing shift never cut each other short.
    def _key_down(self, name: str, now: Optional[float] = None) -> None:
        with self._lock:
            self._down[name] += 1
            if self._down[name] == 1:
                self._send(name, True)
            self._last_sent = time.monotonic() if now is None else now

    def _key_up(self, name: str, now: Optional[float] = None) -> None:
        with self._lock:
            if self._down[name] <= 0:
                return  # already let go by release_all
            self._down[name] -= 1
            if self._down[name] == 0:
                self._send(name, False)
            self._last_sent = time.monotonic() if now is None else now

    def _press(self, binding: Binding, now: float) -> None:
        for name in binding.keys:
            self._key_down(name, now)

    def _release(self, binding: Binding, now: float) -> None:
        for name in reversed(binding.keys):
            self._key_up(name, now)

    def update(self, visible: Iterable[str], now: Optional[float] = None) -> List[Tuple[str, Binding]]:
        """Returns the ``(sign, binding)`` pairs pressed in this frame."""
        now = time.monotonic() if now is None else now
        if self.path is not None and now >= self._next_check:
            self._next_check = now + 0.5
            self._reload()

        for due, binding in [tap for tap in self._taps if tap[0] <= now]:
            self._taps.remove((due, binding))
            self._release(binding, now)
        if not self.enabled:
            return []

        visible = set(visible)
        for name in visible:
            self._first_seen.setdefault(name, now)
            self._last_seen[name] = now
        for name in [name for name in self._first_seen if now - self._last_seen[name] > self.config.release]:
            del self._first_seen[name]
            binding = self._fired.pop(name, None)
            if binding is not None and binding.hold:
                self._release(binding, now)
            elif binding is not None and binding.repeat:
                self._macros.stop(name)

        pressed = []
        for name in sorted(visible & self.config.bindings.keys() - self._fired.keys()):
            if now - self._first_seen[name] < self.config.delay:
                continue
            binding = self.config.bindings[name]
            self._fired[name] = binding
            if binding.macro is not None:
                if not self._macros.start(name, binding.macro, binding.repeat):
                    continue  # the last round of this macro is still playing
            else:
                self._press(binding, now)
                if not binding.hold:
                    self._taps.append((now + TAP_SECONDS, binding))
            pressed.append((name, binding))
        return pressed

    def release_all(self) -> None:
        """Stop all macros and let go of everything; a sign still on screen has to be seen anew."""
        self._macros.stop_all()  # before taking the lock: their threads need it to finish
        with self._lock:
            for name, count in self._down.items():
                if count > 0:
                    self._send(name, False)
            self._down.clear()
        self._taps.clear()
        self._fired.clear()
        self._first_seen.clear()
        self._last_seen.clear()

    def toggle(self) -> bool:
        self.enabled = not self.enabled
        self.release_all()
        return self.enabled

    def echoing(self, now: Optional[float] = None) -> bool:
        """Whether a key arriving at our own window may be one we sent."""
        now = time.monotonic() if now is None else now
        with self._lock:
            down = any(count > 0 for count in self._down.values())
        return down or self._macros.busy() or now - self._last_sent < OWN_KEY_ECHO

    def status(self) -> str:
        if not self.enabled:
            return "keys: off"
        if self.config.problems:
            return f"keys: {len(self.config.problems)} mistake(s), press E"
        count = len(self.config.bindings)
        return f"keys: on, {count} chosen" if count else "keys: none chosen, press E"

    def close(self) -> None:
        try:
            self.release_all()
        finally:
            self._keyboard.close()
