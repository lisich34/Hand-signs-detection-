"""Entry point of the packaged app: no terminal, so files and errors need a place.

Settings, logs and screenshots go to a ``GestureCam`` folder in the user's home.
"""

from __future__ import annotations

import os
import sys
import traceback
from pathlib import Path

HOME = Path.home() / "GestureCam"


class Output:
    """Writes to the log file and remembers the last error for the message box."""

    def __init__(self, log) -> None:
        self._log = log
        self.text = ""

    def write(self, text: str) -> int:
        self.text = (self.text + text)[-1500:]
        return self._log.write(text)

    def flush(self) -> None:
        self._log.flush()


def show_error(message: str) -> None:
    if sys.platform == "win32":
        import ctypes

        ctypes.windll.user32.MessageBoxW(None, message, "GestureCam", 0x10)


def main() -> int:
    HOME.mkdir(exist_ok=True)
    os.chdir(HOME)
    with open("gesturecam.log", "w", encoding="utf-8", buffering=1) as log:
        sys.stdout = log
        sys.stderr = errors = Output(log)
        try:
            from main3 import main as run

            code = run()
        except Exception:
            traceback.print_exc()
            code = 1
        if code:
            show_error(f"{errors.text.strip()}\n\nDetails: {HOME / 'gesturecam.log'}")
        sys.stdout = sys.stderr = None
    return code


if __name__ == "__main__":
    raise SystemExit(main())
