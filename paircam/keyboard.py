"""Pressing real keys and mouse buttons on Windows and Linux, without extra packages.

Windows uses ``SendInput``.  Linux creates a virtual keyboard through
``/dev/uinput``, which works on Wayland and X11 alike.  Both send key *positions*
(as on a US keyboard) rather than characters, because that is what games read.
"""

from __future__ import annotations

import ctypes
import os
import struct
import sys
from typing import Dict

# Names usable in keys.ini -> Linux key code.
KEYS: Dict[str, int] = {"esc": 1, "backspace": 14, "tab": 15, "enter": 28, "space": 57, "capslock": 58}
for _first, _row in ((2, "1234567890-="), (16, "qwertyuiop[]"), (30, "asdfghjkl;'`"), (43, "\\zxcvbnm,./")):
    KEYS.update({_char: _first + _i for _i, _char in enumerate(_row)})
KEYS.update({f"f{_i}": 58 + _i for _i in range(1, 11)})
KEYS.update({"f11": 87, "f12": 88})
KEYS.update({f"f{_i}": 170 + _i for _i in range(13, 25)})
KEYS.update(ctrl=29, shift=42, alt=56, win=125, rctrl=97, rshift=54, ralt=100)
KEYS.update(up=103, left=105, right=106, down=108, home=102, end=107, pageup=104, pagedown=109)
KEYS.update(insert=110, delete=111, printscreen=99)
KEYS.update(num7=71, num8=72, num9=73, num4=75, num5=76, num6=77, num1=79, num2=80, num3=81, num0=82)
KEYS.update(numstar=55, numminus=74, numplus=78, numdot=83, numenter=96, numslash=98)
KEYS.update(mute=113, volumedown=114, volumeup=115, nexttrack=163, playpause=164, prevtrack=165, stoptrack=166)
KEYS.update(mouseleft=0x110, mouseright=0x111, mousemiddle=0x112)


# --------------------------------------------------------------------------- #
# Windows
# --------------------------------------------------------------------------- #
# Linux codes up to F12 equal the PC scan codes Windows uses; the navigation keys
# have "extended" ones.  Keys whose meaning does not depend on the keyboard layout
# are also named by virtual key, so NumLock cannot turn num8 into an arrow.
_EXTENDED = {
    96: 0x1C, 97: 0x1D, 98: 0x35, 99: 0x37, 100: 0x38, 102: 0x47, 103: 0x48, 104: 0x49, 105: 0x4B,
    106: 0x4D, 107: 0x4F, 108: 0x50, 109: 0x51, 110: 0x52, 111: 0x53, 125: 0x5B, 54: 0x36,
}  # fmt: skip
_VIRTUAL = {113: 0xAD, 114: 0xAE, 115: 0xAF, 163: 0xB0, 164: 0xB3, 165: 0xB1, 166: 0xB2}
_VIRTUAL.update({170 + _i: 0x6F + _i for _i in range(13, 25)})
_VIRTUAL.update({KEYS[f"num{_i}"]: 0x60 + _i for _i in range(10)})
_VIRTUAL.update({55: 0x6A, 78: 0x6B, 74: 0x6D, 83: 0x6E, 98: 0x6F, 54: 0xA1, 125: 0x5B})
_MOUSE = {0x110: (0x0002, 0x0004), 0x111: (0x0008, 0x0010), 0x112: (0x0020, 0x0040)}  # flags for (down, up)

_KEYEVENTF_EXTENDED, _KEYEVENTF_UP, _KEYEVENTF_SCANCODE = 0x1, 0x2, 0x8


class _MouseInput(ctypes.Structure):
    _fields_ = [
        ("dx", ctypes.c_int32),
        ("dy", ctypes.c_int32),
        ("data", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("time", ctypes.c_uint32),
        ("extra", ctypes.c_size_t),
    ]


class _KeyInput(ctypes.Structure):
    _fields_ = [
        ("virtual", ctypes.c_uint16),
        ("scan", ctypes.c_uint16),
        ("flags", ctypes.c_uint32),
        ("time", ctypes.c_uint32),
        ("extra", ctypes.c_size_t),
    ]


class _InputUnion(ctypes.Union):
    _fields_ = [("mouse", _MouseInput), ("key", _KeyInput)]


class _Input(ctypes.Structure):
    _fields_ = [("type", ctypes.c_uint32), ("value", _InputUnion)]


def windows_input(code: int, down: bool) -> _Input:
    """Build the ``INPUT`` record for one key or mouse button."""
    if code in _MOUSE:
        flags = _MOUSE[code][0 if down else 1]
        return _Input(0, _InputUnion(mouse=_MouseInput(flags=flags)))
    flags = 0 if down else _KEYEVENTF_UP
    virtual = _VIRTUAL.get(code, 0)
    if not virtual:
        flags |= _KEYEVENTF_SCANCODE
    if code in _EXTENDED:
        flags |= _KEYEVENTF_EXTENDED
    scan = _EXTENDED.get(code, code if code <= 88 else 0)
    return _Input(1, _InputUnion(key=_KeyInput(virtual=virtual, scan=scan, flags=flags)))


class WindowsKeyboard:
    def __init__(self) -> None:
        self._user32 = ctypes.WinDLL("user32", use_last_error=True)

    def send(self, code: int, down: bool) -> None:
        event = windows_input(code, down)
        if self._user32.SendInput(1, ctypes.byref(event), ctypes.sizeof(event)) != 1:
            raise OSError(f"Windows refused the key press (error {ctypes.get_last_error()})")

    def close(self) -> None:
        pass


# --------------------------------------------------------------------------- #
# Linux
# --------------------------------------------------------------------------- #
_EV_SYN, _EV_KEY, _EV_REL = 0, 1, 2
_UI_DEV_CREATE, _UI_DEV_DESTROY, _UI_DEV_SETUP = 0x5501, 0x5502, 0x405C5503
_UI_SET_EVBIT, _UI_SET_KEYBIT, _UI_SET_RELBIT = 0x40045564, 0x40045565, 0x40045566

UINPUT_HELP = """no permission to create a virtual keyboard (/dev/uinput). Run this once, then reboot:
  echo 'KERNEL=="uinput", SUBSYSTEM=="misc", TAG+="uaccess", OPTIONS+="static_node=uinput"' | \\
    sudo tee /etc/udev/rules.d/60-gesturecam.rules
  echo uinput | sudo tee /etc/modules-load.d/uinput.conf"""


class LinuxKeyboard:
    def __init__(self) -> None:
        from fcntl import ioctl

        self._ioctl = ioctl
        try:
            self._device = os.open("/dev/uinput", os.O_WRONLY | os.O_NONBLOCK)
        except OSError as exc:
            raise RuntimeError(UINPUT_HELP) from exc
        try:
            for kind in (_EV_KEY, _EV_REL):
                ioctl(self._device, _UI_SET_EVBIT, kind)
            for code in KEYS.values():
                ioctl(self._device, _UI_SET_KEYBIT, code)
            for axis in (0, 1):  # mouse buttons are ignored on a device that cannot move
                ioctl(self._device, _UI_SET_RELBIT, axis)
            ioctl(self._device, _UI_DEV_SETUP, struct.pack("HHHH80sI", 3, 0x1209, 0x6763, 1, b"GestureCam keys", 0))
            ioctl(self._device, _UI_DEV_CREATE)
        except OSError as exc:
            os.close(self._device)
            raise RuntimeError(f"could not create a virtual keyboard: {exc}") from exc

    def send(self, code: int, down: bool) -> None:
        events = ((_EV_KEY, code, int(down)), (_EV_SYN, 0, 0))
        os.write(self._device, b"".join(struct.pack("llHHi", 0, 0, *event) for event in events))

    def close(self) -> None:
        self._ioctl(self._device, _UI_DEV_DESTROY)
        os.close(self._device)


def open_keyboard():
    """The keyboard for this system; raises ``RuntimeError`` if there is none."""
    if sys.platform == "win32":
        return WindowsKeyboard()
    if sys.platform.startswith("linux"):
        return LinuxKeyboard()
    raise RuntimeError(f"pressing keys is not supported on {sys.platform}")
