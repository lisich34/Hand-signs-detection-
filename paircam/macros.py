"""Keyboard macros: a list of key presses and pauses that one sign plays.

A macro is written as steps separated by commas or new lines::

    q, wait 0.15, ctrl+s, hold w 1.5, down shift, e, up shift, type "gg wp"

Parsing turns every step into three basic actions - press keys, let go of keys
and wait - so the player only has to know those.  Playing happens on its own
thread, so a long macro never stalls the camera.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

from .keyboard import KEYS

TAP_SECONDS = 0.05  # games that poll the keyboard miss shorter presses
MAX_WAIT = 60.0
REPEAT_GAP = 0.05  # pause between two rounds of a repeating macro

STEP_WORDS = ("wait", "type", "down", "up", "hold")

# Action = ("down", keys) | ("up", keys) | ("wait", seconds)
Action = Tuple[str, object]

# What each printable character is on a US keyboard: (key, needs shift).
_SHIFTED = dict(zip('!@#$%^&*()_+{}|:"~<>?', "1234567890-=[]\\;'`,./"))
CHARACTERS: Dict[str, Tuple[str, bool]] = {" ": ("space", False), "\n": ("enter", False), "\t": ("tab", False)}
CHARACTERS.update({char: (char, False) for char in KEYS if len(char) == 1})
CHARACTERS.update({char.upper(): (char, True) for char in "abcdefghijklmnopqrstuvwxyz"})
CHARACTERS.update({char: (base, True) for char, base in _SHIFTED.items()})


@dataclass(frozen=True)
class Macro:
    name: Optional[str]  # None for a macro written directly in [keys]
    actions: Tuple[Action, ...]
    steps: int

    def __str__(self) -> str:
        return self.name or f"{self.steps} step{'s' if self.steps != 1 else ''}"


ALIASES = {"comma": ","}


def parse_keys(text: str) -> Tuple[str, ...]:
    """``"ctrl + Shift+m"`` -> ``("ctrl", "shift", "m")``; raises ``ValueError``."""
    names = tuple(ALIASES.get(name, name) for name in (part.strip().lower() for part in text.split("+")))
    for name in names:
        if name not in KEYS:
            raise ValueError(f"unknown key '{name}'")
    if len(set(names)) != len(names):
        raise ValueError("the same key is listed twice")
    return names


def split_steps(text: str) -> List[str]:
    """Split on commas and new lines, except inside "double quotes".

    A comma that cannot be a separator - alone, or after ``+`` - is the comma key,
    so ``ok = ,`` and ``ok = ctrl+,`` still work.  ``comma`` is the same key.
    """
    steps, current, quoted, escaped = [], [], False, False
    for char in text:
        if escaped:
            current.append(char)
            escaped = False
        elif quoted and char == "\\":
            current.append(char)
            escaped = True
        elif char == '"':
            current.append(char)
            quoted = not quoted
        elif char == "," and not quoted and (not "".join(current).strip() or "".join(current).rstrip().endswith("+")):
            current.append(char)
        elif not quoted and char in ",\n":
            steps.append("".join(current))
            current = []
        else:
            current.append(char)
    if quoted:
        raise ValueError('a "quote" is not closed')
    steps.append("".join(current))
    return [step.strip() for step in steps if step.strip()]


def parse_seconds(text: str) -> float:
    """``"0.5"``, ``"0.5s"`` or ``"500ms"`` -> seconds."""
    text = text.strip().lower()
    try:
        if text.endswith("ms"):
            seconds = float(text[:-2]) / 1000
        else:
            seconds = float(text[:-1] if text.endswith("s") else text)
    except ValueError:
        raise ValueError(f"'{text}' is not a number of seconds") from None
    if not 0 <= seconds <= MAX_WAIT:
        raise ValueError(f"waits must be between 0 and {MAX_WAIT:g} seconds")
    return seconds


def _unquote(text: str) -> str:
    text = text.strip()
    if len(text) >= 2 and text[0] == text[-1] == '"':
        out, chars = [], iter(text[1:-1])
        for char in chars:
            if char == "\\":
                char = next(chars, "\\")
                char = {"n": "\n", "t": "\t"}.get(char, char)
            out.append(char)
        return "".join(out)
    return text


def tap(keys: Tuple[str, ...]) -> Tuple[Action, ...]:
    return (("down", keys), ("wait", TAP_SECONDS), ("up", keys))


def type_text(text: str) -> Tuple[Action, ...]:
    actions: List[Action] = []
    for char in text:
        if char not in CHARACTERS:
            raise ValueError(f"cannot type '{char}' (only plain US-keyboard characters)")
        key, shift = CHARACTERS[char]
        actions += tap(("shift", key) if shift else (key,))
    return tuple(actions)


def is_step(text: str) -> bool:
    """Whether ``text`` is a macro step rather than a key combination."""
    first, _, rest = text.strip().partition(" ")
    return first.lower() in STEP_WORDS and bool(rest.strip())


def parse_step(text: str) -> Tuple[Action, ...]:
    first, _, rest = text.strip().partition(" ")
    word = first.lower()
    if not rest.strip() or word not in STEP_WORDS:
        return tap(parse_keys(text))
    if word == "wait":
        return (("wait", parse_seconds(rest)),)
    if word == "type":
        text = _unquote(rest)
        if not text:
            raise ValueError("nothing to type")
        return type_text(text)
    if word in ("down", "up"):
        return ((word, parse_keys(rest)),)
    keys, _, seconds = rest.strip().rpartition(" ")  # hold w 1.5
    if not keys:
        raise ValueError("write how long to hold, e.g. 'hold w 1.5'")
    keys = parse_keys(keys)
    return (("down", keys), ("wait", parse_seconds(seconds)), ("up", keys))


def parse_macro(text: str, name: Optional[str] = None) -> Optional[Macro]:
    """Steps -> Macro; ``None`` when empty; raises ``ValueError`` naming the bad step."""
    steps = split_steps(text)
    if not steps:
        return None
    actions: List[Action] = []
    for number, step in enumerate(steps, 1):
        try:
            actions += parse_step(step)
        except ValueError as exc:
            raise ValueError(f"step {number} '{step}': {exc}") from None
    return Macro(name, tuple(actions), len(steps))


# --------------------------------------------------------------------------- #
# Playing
# --------------------------------------------------------------------------- #
def play(
    actions: Tuple[Action, ...],
    key_down: Callable[[str], None],
    key_up: Callable[[str], None],
    wait: Callable[[float], bool],
) -> bool:
    """Play once; ``wait`` returns False to stop early.  Nothing stays down afterwards.

    ``up`` only lets go of keys this macro pressed, so it never releases a key
    that another sign is holding.
    """
    held: List[str] = []
    try:
        for kind, value in actions:
            if kind == "wait":
                if not wait(value):
                    return False
            elif kind == "down":
                for name in value:
                    if name not in held:
                        key_down(name)
                        held.append(name)
            else:
                for name in reversed(value):
                    if name in held:
                        held.remove(name)
                        key_up(name)
        return True
    finally:
        for name in reversed(held):
            key_up(name)


class MacroPlayer:
    """Plays macros on background threads, at most one per sign at a time."""

    def __init__(self, key_down: Callable[[str], None], key_up: Callable[[str], None]) -> None:
        self._key_down = key_down
        self._key_up = key_up
        self._lock = threading.Lock()
        self._runs: Dict[str, Tuple[threading.Thread, threading.Event]] = {}

    def start(self, sign: str, macro: Macro, repeat: bool = False) -> bool:
        """Start playing; False if this sign's macro is still running."""
        with self._lock:
            run = self._runs.get(sign)
            if run is not None and run[0].is_alive():
                return False
            stop = threading.Event()
            thread = threading.Thread(target=self._run, args=(sign, macro, repeat, stop), daemon=True)
            self._runs[sign] = (thread, stop)
            thread.start()
            return True

    def _run(self, sign: str, macro: Macro, repeat: bool, stop: threading.Event) -> None:
        def wait(seconds: float) -> bool:
            return not stop.wait(seconds)

        try:
            while play(macro.actions, self._key_down, self._key_up, wait) and repeat and wait(REPEAT_GAP):
                pass
        finally:
            with self._lock:
                if self._runs.get(sign, (None,))[0] is threading.current_thread():
                    del self._runs[sign]

    def stop(self, sign: str) -> None:
        with self._lock:
            run = self._runs.get(sign)
        if run is not None:
            run[1].set()

    def stop_all(self, timeout: float = 1.0) -> None:
        """Stop every macro and wait until their keys are let go."""
        with self._lock:
            runs = list(self._runs.values())
        for _, stop in runs:
            stop.set()
        for thread, _ in runs:
            if thread is not threading.current_thread():
                thread.join(timeout)

    def busy(self) -> bool:
        with self._lock:
            return any(thread.is_alive() for thread, _ in self._runs.values())
