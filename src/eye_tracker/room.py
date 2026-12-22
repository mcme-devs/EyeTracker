"""Shared room rules without any networking: invite code, packets, colors, screen mapping.

One person shares their screen and hosts the room. Everybody else watches that stream in
full screen and sends where they look on it, as fractions of the shared picture.
"""

from __future__ import annotations

import base64
import binascii
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import secrets
import struct
from typing import Any, Iterable, Optional
import unicodedata

CODE_PREFIX = "EYE1."
KEY_BYTES = 32
SECRET_BYTES = 12
MAX_NAME = 20
MAX_GUESTS = 12

# Marker colors handed out when several people picked the same one.
ROOM_COLORS = (
    "#F43F5E", "#22D3EE", "#F59E0B", "#A3E635", "#F8FAFC",
    "#C084FC", "#60A5FA", "#F472B6", "#34D399", "#FB923C",
)  # fmt: skip

# How far into the black bars a look still counts as the edge of the picture.
_EDGE_TOLERANCE = 0.05

_GAZE = struct.Struct("!IBHH")  # sequence, visible, x, y


class InviteError(ValueError):
    """The text is not a usable room code; the message is shown to the user."""


@dataclass(frozen=True)
class Invite:
    host: bytes  # the host's public key, which is also its address
    secret: bytes

    def encode(self) -> str:
        return CODE_PREFIX + base64.urlsafe_b64encode(self.host + self.secret).decode().rstrip("=")

    @classmethod
    def decode(cls, text: str) -> "Invite":
        code = "".join(text.split()).strip("`'\"")
        if not code:
            raise InviteError("Oda kodunu yapıştır.")
        if not code.startswith(CODE_PREFIX):
            raise InviteError("Bu bir oda kodu değil. Kod EYE1. ile başlar.")
        body = code[len(CODE_PREFIX) :]
        try:
            raw = base64.b64decode(body + "=" * (-len(body) % 4), altchars=b"-_", validate=True)
        except (binascii.Error, ValueError):
            raw = b""
        if len(raw) != KEY_BYTES + SECRET_BYTES:
            raise InviteError("Oda kodu eksik ya da bozuk. Tamamını kopyala.")
        return cls(raw[:KEY_BYTES], raw[KEY_BYTES:])


@dataclass
class RoomIdentity:
    """The host's key and room secret. Kept between runs, so a code that was sent stays valid."""

    key: Optional[bytes] = None
    secret: bytes = field(default_factory=lambda: secrets.token_bytes(SECRET_BYTES))

    @classmethod
    def load(cls, path: Path) -> "RoomIdentity":
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            key, secret = bytes.fromhex(raw["key"]), bytes.fromhex(raw["secret"])
        except (OSError, ValueError, KeyError, TypeError):
            return cls()
        return cls(key, secret) if len(key) == KEY_BYTES and len(secret) == SECRET_BYTES else cls()

    def save(self, path: Path) -> None:
        if self.key is None:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(".tmp")
        temp.unlink(missing_ok=True)
        # Owner-only from the start: whoever reads this file can pose as the host.
        fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as file:
            json.dump({"key": self.key.hex(), "secret": self.secret.hex()}, file)
        os.replace(temp, path)

    def renew_secret(self) -> None:
        self.secret = secrets.token_bytes(SECRET_BYTES)


@dataclass(frozen=True)
class Peer:
    """Someone in the room, as the host sees them."""

    id: str
    name: str
    color: str
    direct: Optional[bool] = None  # False while a relay forwards the traffic
    rtt_ms: Optional[int] = None


@dataclass(frozen=True)
class RoomState:
    """Everything the panel shows about the room; replaced as a whole on each change."""

    role: str = ""  # "", "host" or "guest"
    phase: str = "idle"  # idle, connecting, open, reconnecting
    error: str = ""
    code: str = ""
    peers: tuple[Peer, ...] = ()  # host only
    host_name: str = ""  # guest only, like the fields below
    color: str = ""
    screen: tuple[int, int] = (0, 0)
    direct: Optional[bool] = None
    rtt_ms: Optional[int] = None


def clean_name(value: Any) -> str:
    """A name that is safe to draw over the screen: one short line without control characters."""
    text = value if isinstance(value, str) else ""
    text = "".join(" " if c.isspace() else c for c in text if c.isspace() or unicodedata.category(c)[0] != "C")
    return " ".join(text.split())[:MAX_NAME].strip()


def clean_color(value: Any) -> str:
    text = value.upper() if isinstance(value, str) else ""
    return text if text in ROOM_COLORS else ROOM_COLORS[1]


def clean_screen(value: Any) -> tuple[int, int]:
    """Screen size from the other side, or (0, 0) when it makes no sense."""
    if isinstance(value, (list, tuple)) and len(value) == 2 and all(type(v) is int and 0 < v < 100_000 for v in value):
        return value[0], value[1]
    return 0, 0


def assign_colors(taken: str, wanted: Iterable[str]) -> list[str]:
    """Give everyone their own color if it is free, else the first free one. Join order wins."""
    used = {taken.upper()}
    result = []
    for color in wanted:
        if color in used:
            color = next((c for c in ROOM_COLORS if c not in used), color)
        used.add(color)
        result.append(color)
    return result


def to_shared(
    x: float, y: float, viewer: tuple[float, float], shared: tuple[float, float]
) -> Optional[tuple[float, float]]:
    """Map a point on the viewer's screen to the shared picture shown on it in full screen.

    The picture keeps its shape, so a different aspect ratio leaves black bars. Returns None
    for a look at the bars.
    """
    if min(*viewer, *shared) <= 0:
        return None
    scale = min(viewer[0] / shared[0], viewer[1] / shared[1])
    result = []
    for value, view, size in ((x, viewer[0], shared[0]), (y, viewer[1], shared[1])):
        fraction = size * scale / view
        mapped = (value - (1.0 - fraction) / 2.0) / fraction
        if not -_EDGE_TOLERANCE <= mapped <= 1.0 + _EDGE_TOLERANCE:
            return None
        result.append(max(0.0, min(1.0, mapped)))
    return result[0], result[1]


def pack_gaze(sequence: int, x: float, y: float, visible: bool) -> bytes:
    def fraction(value: float) -> int:
        return round(max(0.0, min(1.0, value)) * 65535)

    return _GAZE.pack(sequence & 0xFFFFFFFF, int(visible), fraction(x), fraction(y))


def unpack_gaze(data: bytes) -> Optional[tuple[int, float, float, bool]]:
    if len(data) != _GAZE.size:
        return None
    sequence, visible, x, y = _GAZE.unpack(data)
    return sequence, x / 65535, y / 65535, bool(visible)
