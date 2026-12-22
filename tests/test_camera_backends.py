"""Platform-specific camera backend selection."""

from __future__ import annotations

import sys

import cv2
import pytest

from eye_tracker import tracker_thread
from eye_tracker.tracker_thread import _camera_attempts


def test_windows_attempts_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "win32")
    assert _camera_attempts(1920) == [
        (cv2.CAP_DSHOW, True),
        (cv2.CAP_DSHOW, False),
        (cv2.CAP_MSMF, False),
        (cv2.CAP_ANY, False),
    ]
    assert _camera_attempts(640)[0] == (cv2.CAP_DSHOW, False)


def test_linux_attempts_use_v4l2(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    assert _camera_attempts(1920) == [
        (cv2.CAP_V4L2, True),
        (cv2.CAP_V4L2, False),
        (cv2.CAP_ANY, False),
    ]
    assert _camera_attempts(640)[0] == (cv2.CAP_V4L2, False)


def test_linux_enumeration_probes_v4l2(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    backends: list[int] = []

    class _FakeCapture:
        def __init__(self, idx: int, backend: int) -> None:
            backends.append(backend)
            self._ok = idx == 0

        def isOpened(self) -> bool:
            return self._ok

        def read(self):
            import numpy as np

            return True, np.zeros((4, 4, 3), dtype=np.uint8)

        def release(self) -> None:
            pass

    monkeypatch.setattr(tracker_thread.cv2, "VideoCapture", _FakeCapture)
    assert tracker_thread.enumerate_cameras(max_index=2) == [(0, "Kamera 0")]
    assert set(backends) == {cv2.CAP_V4L2}
