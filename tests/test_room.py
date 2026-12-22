"""Room rules: invite code, packets, colors, mapping to the shared picture."""

from __future__ import annotations

from pathlib import Path
import stat
import sys

import pytest

from eye_tracker.config import COLOR_PRESETS
from eye_tracker.room import (
    ROOM_COLORS,
    Invite,
    InviteError,
    RoomIdentity,
    assign_colors,
    clean_name,
    clean_screen,
    pack_gaze,
    to_shared,
    unpack_gaze,
)

INVITE = Invite(bytes(range(32)), bytes(range(12)))


@pytest.mark.parametrize("wrap", ["{}", "  {}\n", "`{}`"])
def test_invite_survives_chat_formatting(wrap: str) -> None:
    assert Invite.decode(wrap.format(INVITE.encode())) == INVITE


@pytest.mark.parametrize("text", ["", "merhaba", INVITE.encode()[:-6], INVITE.encode() + "AAAA", "EYE1.çöp", "EYE2.x"])
def test_bad_invites_are_refused(text: str) -> None:
    with pytest.raises(InviteError):
        Invite.decode(text)


def test_identity_is_private_and_survives_a_restart(tmp_path: Path) -> None:
    path = tmp_path / "data" / "room.json"
    identity = RoomIdentity(key=bytes(32))
    identity.save(path)
    assert RoomIdentity.load(path) == identity
    if sys.platform != "win32":
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
    path.write_text("{}")
    assert RoomIdentity.load(path).key is None


def test_gaze_packet_round_trip() -> None:
    sequence, x, y, visible = unpack_gaze(pack_gaze(7, 0.25, 1.4, True))  # type: ignore[misc]
    assert (sequence, y, visible) == (7, 1.0, True)
    assert x == pytest.approx(0.25, abs=1e-4)
    assert unpack_gaze(b"short") is None


def test_names_cannot_break_the_overlay() -> None:
    assert clean_name("  Eyo\n\u202eKurt\x00 ") == "Eyo Kurt"
    assert len(clean_name("a" * 500)) == 20
    assert clean_name(None) == ""


def test_screen_from_the_network_is_validated() -> None:
    assert clean_screen([2560, 1440]) == (2560, 1440)
    for bad in (None, [0, 5], [1, 2, 3], ["a", "b"], [True, 4], [1e9, 4]):
        assert clean_screen(bad) == (0, 0)


def test_everyone_gets_a_different_color() -> None:
    assert {c.upper() for _n, c in COLOR_PRESETS.values()} <= set(ROOM_COLORS)
    cyan = "#22D3EE"
    colors = assign_colors(cyan, [cyan, "#A3E635", cyan])
    assert colors[1] == "#A3E635"
    assert len({cyan, *colors}) == 4


def test_same_shape_maps_straight_through() -> None:
    assert to_shared(0.2, 0.9, (1920, 1080), (2560, 1440)) == pytest.approx((0.2, 0.9))


def test_black_bars_are_removed() -> None:
    # 16:9 picture on a 21:9 screen: the picture covers the middle 75 % of the width.
    wide, picture = (2560, 1080), (1920, 1080)
    assert to_shared(0.5, 0.5, wide, picture) == pytest.approx((0.5, 0.5))
    assert to_shared(0.125, 0.5, wide, picture) == pytest.approx((0.0, 0.5))
    assert to_shared(0.10, 0.5, wide, picture) == pytest.approx((0.0, 0.5))  # just past the edge
    assert to_shared(0.02, 0.5, wide, picture) is None
    # 16:10 screen: bars above and below.
    assert to_shared(0.5, 0.05, (1920, 1200), picture) == pytest.approx((0.5, 0.0), abs=1e-6)
    assert to_shared(0.5, 0.5, (1920, 1080), (0, 0)) is None
