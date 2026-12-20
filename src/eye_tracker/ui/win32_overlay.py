"""Windows Win32 helpers for click-through topmost overlays and global hotkeys."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import sys
from typing import Callable

from PyQt6.QtCore import QAbstractNativeEventFilter

GWL_EXSTYLE = -20
WS_EX_TOPMOST = 0x00000008
WS_EX_TRANSPARENT = 0x00000020
WS_EX_TOOLWINDOW = 0x00000080
WS_EX_LAYERED = 0x00080000
WS_EX_NOACTIVATE = 0x08000000

HWND_TOPMOST = ctypes.c_void_p(-1)
SWP_NOSIZE = 0x0001
SWP_NOMOVE = 0x0002
SWP_NOACTIVATE = 0x0010
SWP_FRAMECHANGED = 0x0020
SWP_SHOWWINDOW = 0x0040

WM_HOTKEY = 0x0312
MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_SHIFT = 0x0004
MOD_NOREPEAT = 0x4000

VK_C = 0x43
VK_E = 0x45
VK_P = 0x50
VK_R = 0x52


def _is_windows() -> bool:
    return sys.platform == "win32"


def _setup_user32():
    user32 = ctypes.windll.user32
    user32.SetWindowPos.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        wintypes.UINT,
    ]
    user32.SetWindowPos.restype = wintypes.BOOL
    user32.RegisterHotKey.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        wintypes.UINT,
        wintypes.UINT,
    ]
    user32.RegisterHotKey.restype = wintypes.BOOL
    user32.UnregisterHotKey.argtypes = [ctypes.c_void_p, ctypes.c_int]
    user32.UnregisterHotKey.restype = wintypes.BOOL
    return user32


def apply_click_through_topmost(hwnd: int) -> bool:
    """Apply WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOPMOST | WS_EX_NOACTIVATE on Windows."""
    if not _is_windows() or not hwnd:
        return False
    try:
        user32 = _setup_user32()
        get_wl = getattr(user32, "GetWindowLongPtrW", user32.GetWindowLongW)
        set_wl = getattr(user32, "SetWindowLongPtrW", user32.SetWindowLongW)
        get_wl.argtypes = [ctypes.c_void_p, ctypes.c_int]
        get_wl.restype = ctypes.c_ssize_t
        set_wl.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_ssize_t]
        set_wl.restype = ctypes.c_ssize_t

        hwnd_ptr = ctypes.c_void_p(hwnd)
        ex_style = int(get_wl(hwnd_ptr, GWL_EXSTYLE))
        ex_style |= (
            WS_EX_LAYERED
            | WS_EX_TRANSPARENT
            | WS_EX_TOPMOST
            | WS_EX_NOACTIVATE
            | WS_EX_TOOLWINDOW
        )
        set_wl(hwnd_ptr, GWL_EXSTYLE, ex_style)
        user32.SetWindowPos(
            hwnd_ptr,
            HWND_TOPMOST,
            0,
            0,
            0,
            0,
            SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE | SWP_FRAMECHANGED | SWP_SHOWWINDOW,
        )
        return True
    except Exception:
        return False


def reinforce_topmost(hwnd: int) -> None:
    """Keep overlay floating above newly fullscreened apps without stealing focus."""
    if not _is_windows() or not hwnd:
        return
    try:
        user32 = _setup_user32()
        user32.SetWindowPos(
            ctypes.c_void_p(hwnd),
            HWND_TOPMOST,
            0,
            0,
            0,
            0,
            SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE,
        )
    except Exception:
        pass


class GlobalHotkeyManager(QAbstractNativeEventFilter):
    """Registers system-wide Windows hotkeys usable even over fullscreen videos."""

    HOTKEY_TOGGLE_OVERLAY = 101  # Ctrl+Shift+E
    HOTKEY_CALIBRATE = 102       # Ctrl+Shift+C
    HOTKEY_PAUSE = 103           # Ctrl+Shift+P
    HOTKEY_RECENTER = 104        # Ctrl+Shift+R

    def __init__(self) -> None:
        super().__init__()
        self._callbacks: dict[int, Callable[[], None]] = {}
        self._registered_ids: list[int] = []

    def register(
        self,
        hotkey_id: int,
        modifiers: int,
        vk: int,
        callback: Callable[[], None],
    ) -> bool:
        if not _is_windows():
            return False
        user32 = _setup_user32()
        ok = bool(user32.RegisterHotKey(None, hotkey_id, modifiers | MOD_NOREPEAT, vk))
        if ok:
            self._callbacks[hotkey_id] = callback
            self._registered_ids.append(hotkey_id)
        return ok

    def unregister_all(self) -> None:
        if not _is_windows():
            return
        user32 = _setup_user32()
        for hk_id in list(self._registered_ids):
            try:
                user32.UnregisterHotKey(None, hk_id)
            except Exception:
                pass
        self._registered_ids.clear()
        self._callbacks.clear()

    def nativeEventFilter(self, event_type: bytes, message: object) -> tuple[bool, int]:
        if not _is_windows() or event_type != b"windows_generic_MSG":
            return False, 0
        try:
            msg = wintypes.MSG.from_address(int(message))  # type: ignore[arg-type]
            if msg.message == WM_HOTKEY:
                hk_id = int(msg.wParam)
                cb = self._callbacks.get(hk_id)
                if cb is not None:
                    cb()
                    return True, 0
        except Exception:
            pass
        return False, 0
