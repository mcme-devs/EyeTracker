"""Linux global hotkeys through the xdg-desktop-portal GlobalShortcuts interface.

Works on Wayland (KDE, GNOME 48+) where applications cannot grab keys themselves: the
desktop asks the user once to approve the shortcuts, then reports activations over D-Bus.
D-Bus runs on a worker thread; activations reach the callbacks on the Qt main thread.
"""

from __future__ import annotations

import os
from pathlib import Path
import secrets
import sys
import threading
from typing import Any, Callable, Optional

from PyQt6.QtCore import QObject, pyqtSignal, pyqtSlot

APP_ID = "io.github.eyetracker.Overlay"
_PORTAL_BUS = "org.freedesktop.portal.Desktop"
_PORTAL_PATH = "/org/freedesktop/portal/desktop"
_SHORTCUTS_IFACE = "org.freedesktop.portal.GlobalShortcuts"
_REGISTRY_IFACE = "org.freedesktop.host.portal.Registry"
_REQUEST_IFACE = "org.freedesktop.portal.Request"
_SESSION_IFACE = "org.freedesktop.portal.Session"

# (portal shortcut id, description shown by the desktop, preferred trigger)
SHORTCUTS: tuple[tuple[str, str, str], ...] = (
    ("toggle-overlay", "Overlay goster/gizle", "CTRL+SHIFT+e"),
    ("calibrate", "Kalibrasyon baslat", "CTRL+SHIFT+c"),
    ("pause", "Takibi duraklat/devam et", "CTRL+SHIFT+p"),
    ("recenter", "Bakisi ortaya hizala", "CTRL+SHIFT+r"),
)
# Approval waits on the user answering the desktop's dialog.
_APPROVAL_TIMEOUT_S = 300.0
_CALL_TIMEOUT_S = 10.0


class PortalError(RuntimeError):
    pass


def desktop_entry_path() -> Path:
    data_home = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return Path(data_home) / "applications" / f"{APP_ID}.desktop"


def ensure_desktop_entry(path: Optional[Path] = None) -> Path:
    """Write the app's .desktop file so the portal can identify the app by APP_ID.

    Without it the portal files the shortcuts under whichever app launched the process
    (the terminal, an IDE). The file also puts the app in the desktop's app menu.
    """
    from ..config import PROJECT_ROOT

    target = path or desktop_entry_path()
    if getattr(sys, "frozen", False):
        exec_line = f'"{sys.executable}"'
    else:
        exec_line = f'"{PROJECT_ROOT / "baslat.sh"}"'
    content = (
        "[Desktop Entry]\n"
        "Type=Application\n"
        "Name=EyeTracker Overlay\n"
        "Comment=Webcam gaze overlay for streaming\n"
        f"Exec={exec_line}\n"
        "Icon=camera-web\n"
        "Terminal=false\n"
        "Categories=Utility;Video;\n"
    )
    if not target.exists() or target.read_text(encoding="utf-8") != content:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    return target


class PortalHotkeyManager(QObject):
    """Binds the app's shortcuts through the portal and runs callbacks when they fire.

    `status_changed` carries a user-facing message: bound, declined, or unavailable.
    """

    status_changed = pyqtSignal(str)
    _activated = pyqtSignal(str)

    def __init__(self, connect: Optional[Callable[[], Any]] = None) -> None:
        super().__init__()
        self._connect = connect or _open_session_bus
        self._callbacks: dict[str, Callable[[], None]] = {}
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._activated.connect(self._dispatch)

    def register_all(self, callbacks: dict[str, Callable[[], None]]) -> None:
        """Start binding; `callbacks` maps the ids in SHORTCUTS to actions."""
        self._callbacks = dict(callbacks)
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="portal-hotkeys", daemon=True)
        self._thread.start()

    def unregister_all(self, timeout: float = 2.0) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout)
            self._thread = None
        self._callbacks.clear()

    def wait_started(self, timeout: float) -> None:
        """Test helper: wait until the worker finished binding or gave up."""
        if self._thread is not None:
            self._thread.join(timeout)

    @pyqtSlot(str)
    def _dispatch(self, shortcut_id: str) -> None:
        callback = self._callbacks.get(shortcut_id)
        if callback is not None:
            callback()

    def _run(self) -> None:
        try:
            conn = self._connect()
        except Exception as exc:
            self.status_changed.emit(f"Global kisayollar kullanilamiyor (D-Bus yok: {exc}).")
            return
        try:
            session = self._bind(conn)
            if session is None:
                return
            self.status_changed.emit("Global kisayollar etkin (Ctrl+Shift+E/C/P/R).")
            self._listen(conn, session)
            self._close_session(conn, session)
        except Exception as exc:
            self.status_changed.emit(f"Global kisayollar kullanilamiyor: {exc}")
        finally:
            try:
                conn.close()
            except Exception:
                pass

    def _bind(self, conn: Any) -> Optional[str]:
        from jeepney import DBusAddress

        try:
            ensure_desktop_entry()
            registry = DBusAddress(_PORTAL_PATH, bus_name=_PORTAL_BUS, interface=_REGISTRY_IFACE)
            _call(conn, registry, "Register", "sa{sv}", (APP_ID, {}))
        except Exception:
            pass  # Older portals have no registry; they identify the app another way.

        portal = DBusAddress(_PORTAL_PATH, bus_name=_PORTAL_BUS, interface=_SHORTCUTS_IFACE)
        code, results = _request(
            conn,
            portal,
            "CreateSession",
            "a{sv}",
            lambda token: (
                {
                    "handle_token": ("s", token),
                    "session_handle_token": ("s", "eyetracker" + secrets.token_hex(4)),
                },
            ),
            _CALL_TIMEOUT_S,
        )
        if code != 0 or "session_handle" not in results:
            raise PortalError("oturum acilamadi")
        session = str(results["session_handle"][1])

        shortcuts = [
            (sid, {"description": ("s", desc), "preferred_trigger": ("s", trigger)})
            for sid, desc, trigger in SHORTCUTS
        ]
        code, _ = _request(
            conn,
            portal,
            "BindShortcuts",
            "oa(sa{sv})sa{sv}",
            lambda token: (session, shortcuts, "", {"handle_token": ("s", token)}),
            _APPROVAL_TIMEOUT_S,
        )
        if code != 0:
            self.status_changed.emit(
                "Global kisayollar reddedildi; ana penceredeki dugmeleri kullanin."
            )
            self._close_session(conn, session)
            return None
        return session

    def _listen(self, conn: Any, session: str) -> None:
        from jeepney import MatchRule

        rule = MatchRule(
            type="signal", interface=_SHORTCUTS_IFACE, member="Activated", path=_PORTAL_PATH
        )
        _add_match(conn, rule)
        with conn.filter(rule, bufsize=16) as queue:
            while not self._stop.is_set():
                try:
                    msg = conn.recv_until_filtered(queue, timeout=0.5)
                except TimeoutError:
                    continue
                activated_session, shortcut_id = msg.body[0], msg.body[1]
                if str(activated_session) == session:
                    self._activated.emit(str(shortcut_id))

    @staticmethod
    def _close_session(conn: Any, session: str) -> None:
        from jeepney import DBusAddress

        try:
            _call(conn, DBusAddress(session, bus_name=_PORTAL_BUS, interface=_SESSION_IFACE), "Close", "", ())
        except Exception:
            pass


def _open_session_bus() -> Any:
    from jeepney.io.blocking import open_dbus_connection

    return open_dbus_connection(bus="SESSION")


def _call(conn: Any, address: Any, method: str, signature: str, body: tuple[Any, ...]) -> Any:
    from jeepney import new_method_call
    from jeepney.wrappers import unwrap_msg

    reply = conn.send_and_get_reply(
        new_method_call(address, method, signature, body), timeout=_CALL_TIMEOUT_S
    )
    return unwrap_msg(reply)


def _add_match(conn: Any, rule: Any) -> None:
    from jeepney.bus_messages import message_bus

    _call(conn, message_bus, "AddMatch", "s", (rule.serialise(),))


def _request(
    conn: Any,
    address: Any,
    method: str,
    signature: str,
    make_body: Callable[[str], tuple[Any, ...]],
    timeout: float,
) -> tuple[int, dict[str, Any]]:
    """Call a portal method that answers through a Request object's Response signal."""
    from jeepney import MatchRule

    token = "eyetracker" + secrets.token_hex(6)
    sender = conn.unique_name.lstrip(":").replace(".", "_")
    request_path = f"{_PORTAL_PATH}/request/{sender}/{token}"
    rule = MatchRule(type="signal", interface=_REQUEST_IFACE, member="Response", path=request_path)
    # Subscribe before calling so a fast Response is not missed.
    _add_match(conn, rule)
    with conn.filter(rule) as queue:
        _call(conn, address, method, signature, make_body(token))
        response = conn.recv_until_filtered(queue, timeout=timeout)
    code, results = response.body
    return int(code), dict(results)
