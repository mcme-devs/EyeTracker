"""Application entry point."""

from __future__ import annotations

import os
import sys
from typing import MutableMapping

from PyQt6.QtWidgets import QApplication

from .ui.main_window import MainWindow


def configure_qt_platform(
    environ: MutableMapping[str, str] = os.environ,
    platform: str = sys.platform,
) -> None:
    """On Linux, run under XWayland unless the user picked a Qt platform.

    Qt cannot keep a window above others on Wayland, which the overlay needs; the xcb
    platform gets keep-above and click-through from the compositor.
    """
    if platform.startswith("linux"):
        environ.setdefault("QT_QPA_PLATFORM", "xcb")


def main() -> int:
    configure_qt_platform()
    app = QApplication(sys.argv)
    app.setApplicationName("EyeTracker Overlay")
    app.setQuitOnLastWindowClosed(False)

    window = MainWindow(app)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
