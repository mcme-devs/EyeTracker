"""Rooms over real iroh connections that stay on this computer (no relay, no lookup)."""

from __future__ import annotations

import asyncio
from pathlib import Path
import threading
import time
from typing import Any, Callable

from PyQt6.QtCore import QCoreApplication
from PyQt6.QtWidgets import QApplication
import pytest

iroh = pytest.importorskip("iroh")

from eye_tracker import room_link  # noqa: E402
from eye_tracker.room import Invite  # noqa: E402
from eye_tracker.room_link import Network, RoomLink  # noqa: E402

CYAN, LIME = "#22D3EE", "#A3E635"


class LocalNetwork(Network):
    def __init__(self) -> None:
        self.host_address: Any = None

    def options(self, **kwargs: Any) -> Any:
        return iroh.EndpointOptions(
            preset=iroh.preset_minimal(), relay_mode=iroh.RelayMode.disabled(), bind_addr="127.0.0.1:0", **kwargs
        )

    async def online(self, endpoint: Any) -> None:
        self.host_address = iroh.EndpointAddr(endpoint.id(), None, endpoint.bound_sockets())

    def address(self, host: bytes) -> Any:
        return self.host_address


def wait(condition: Callable[[], Any], seconds: float = 8.0) -> None:
    end = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < end, "timed out"
        QCoreApplication.processEvents()
        time.sleep(0.005)


@pytest.fixture
def rooms(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    app = QApplication.instance() or QApplication([])  # noqa: F841  # signals need it alive
    monkeypatch.setattr(room_link, "_PATH_INTERVAL", 0.05)
    monkeypatch.setattr(room_link, "_CONNECT_TIMEOUT", 1.0)
    network = LocalNetwork()
    links: list[RoomLink] = []

    def start(name: str, color: str = CYAN, code: str = "") -> RoomLink:
        link = RoomLink(
            name=name,
            color=color,
            screen=(2560, 1440),
            invite=Invite.decode(code) if code else None,
            identity_path=None if code else tmp_path / "room.json",
            network=network,
        )
        links.append(link)
        link.start()
        return link

    yield start
    for link in links:
        link.stop()
    for link in links:
        assert link.wait(5000)


def open_room(rooms: Any) -> RoomLink:
    host = rooms("Eyo")
    wait(lambda: host.state.phase == "open")
    return host


def join(rooms: Any, host: RoomLink, name: str, color: str = CYAN) -> RoomLink:
    count = len(host.state.peers)
    guest = rooms(name, color, host.state.code)
    wait(lambda: guest.state.phase == "open" and len(host.state.peers) == count + 1)
    return guest


def test_gaze_reaches_the_host(rooms: Any) -> None:
    host = open_room(rooms)
    received: list[tuple] = []
    host.peer_gaze.connect(lambda *args: received.append(args))
    guest = join(rooms, host, "Mert")
    assert guest.state.host_name == "Eyo" and guest.state.screen == (2560, 1440)
    peer = host.state.peers[0]
    assert peer.name == "Mert" and peer.color == guest.state.color != CYAN  # the host has cyan

    wait(lambda: (guest.send_gaze(0.25, 0.75, True), received)[1])
    assert received[0][0] == peer.id
    assert received[0][1:] == pytest.approx((0.25, 0.75, True), abs=1e-3)
    wait(lambda: host.state.peers[0].direct is True and guest.state.direct is True)


def test_changes_reach_the_guest(rooms: Any) -> None:
    host = open_room(rooms)
    guest = join(rooms, host, "Mert", LIME)
    assert guest.state.color == LIME
    host.set_color(LIME)
    wait(lambda: guest.state.color != LIME)
    host.set_screen((3440, 1440))
    wait(lambda: guest.state.screen == (3440, 1440))
    guest.set_color("#F59E0B")
    wait(lambda: guest.state.color == host.state.peers[0].color == "#F59E0B")


def test_closing_the_room_tells_the_guests(rooms: Any) -> None:
    host = open_room(rooms)
    guest = join(rooms, host, "Mert")
    host.stop()
    wait(lambda: guest.isFinished())
    assert guest.state.error == "Oda kapatıldı." and guest.state.phase == "idle"


def test_leaving_removes_the_guest(rooms: Any) -> None:
    host = open_room(rooms)
    guest = join(rooms, host, "Mert")
    guest.stop()
    wait(lambda: not host.state.peers)
    assert guest.wait(5000) and guest.state.error == ""


def test_kicked_guest_cannot_return_but_the_others_can(rooms: Any) -> None:
    host = open_room(rooms)
    old_code = host.state.code
    kicked = join(rooms, host, "Troll")
    friend = join(rooms, host, "Mert")
    host.kick(host.state.peers[0].id)
    wait(lambda: kicked.isFinished())
    assert "çıkardı" in kicked.state.error
    assert host.state.code != old_code and [p.name for p in host.state.peers] == ["Mert"]

    again = rooms("Troll", CYAN, old_code)
    wait(lambda: again.isFinished())
    assert "geçerli değil" in again.state.error
    wait(lambda: friend._invite.secret == Invite.decode(host.state.code).secret)


def test_guest_reconnects_after_a_lost_connection(rooms: Any) -> None:
    host = open_room(rooms)
    guest = join(rooms, host, "Mert")
    guest._call(lambda: guest._connection.close(99, b"lost"))
    wait(lambda: guest.state.phase == "reconnecting")
    wait(lambda: guest.state.phase == "open" and [p.name for p in host.state.peers] == ["Mert"])


def test_code_stays_valid_after_a_restart(rooms: Any) -> None:
    host = open_room(rooms)
    code = host.state.code
    host.stop()
    assert host.wait(5000)
    assert open_room(rooms).state.code == code


def test_unreachable_room_is_reported(rooms: Any) -> None:
    host = open_room(rooms)
    code = host.state.code
    host.stop()
    assert host.wait(5000)
    guest = rooms("Mert", CYAN, code)
    wait(lambda: guest.isFinished())
    assert "ulaşılamadı" in guest.state.error


def test_leaving_while_connecting_is_quick(rooms: Any) -> None:
    host = open_room(rooms)
    code = host.state.code
    host.stop()
    assert host.wait(5000)
    guest = rooms("Mert", CYAN, code)
    guest.stop()
    assert guest.wait(2000) and guest.state.error == ""


def test_full_room_refuses_more_guests(rooms: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(room_link, "MAX_GUESTS", 1)
    host = open_room(rooms)
    join(rooms, host, "Mert")
    late = rooms("Ada", CYAN, host.state.code)
    wait(lambda: late.isFinished())
    assert late.state.error == "Oda dolu."


def raw_guest(host: RoomLink, network: Any, script: Callable[[Any], Any]) -> Any:
    """Run `script(connection)` as a client that does not follow the rules."""

    async def run() -> Any:
        endpoint = await iroh.Endpoint.bind(network.options())
        connection = await endpoint.connect(network.address(b""), room_link.ALPN)
        try:
            return await script(connection)
        finally:
            await endpoint.close()

    return asyncio.run(run())


def test_silent_connections_do_not_lock_the_room(rooms: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(room_link, "_MAX_HANDSHAKES", 2)
    host = open_room(rooms)

    async def hold() -> None:
        endpoints = [await iroh.Endpoint.bind(host._network.options()) for _ in range(4)]
        held = [await e.connect(host._network.address(b""), room_link.ALPN) for e in endpoints]
        ready.set()
        await asyncio.to_thread(release.wait, 10)
        del held
        for endpoint in endpoints:
            await endpoint.close()

    ready, release = threading.Event(), threading.Event()
    holder = threading.Thread(target=lambda: asyncio.run(hold()))
    holder.start()
    try:
        assert ready.wait(5)
        started = time.monotonic()
        join(rooms, host, "Mert")
        assert time.monotonic() - started < 2.0  # before the silent ones time out
    finally:
        release.set()
        holder.join()


def test_change_flood_is_slowed_down(rooms: Any) -> None:
    host = open_room(rooms)
    states: list[Any] = []
    host.changed.connect(states.append)

    async def flood(connection: Any) -> None:
        stream = await connection.open_bi()
        send = stream.send()
        await room_link._write(send, {"secret": host._identity.secret.hex(), "name": "Troll", "color": CYAN})
        for i in range(400):
            await room_link._write(send, {"color": LIME if i % 2 else "#F59E0B"})
        await asyncio.sleep(1.0)

    worker = threading.Thread(target=lambda: raw_guest(host, host._network, flood))
    worker.start()
    wait(lambda: not worker.is_alive())
    worker.join()
    QCoreApplication.processEvents()
    assert 1 <= len({id(s) for s in states}) < 40


def test_kick_never_leaves_the_old_code_on_disk(rooms: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*_args: Any, **_kwargs: Any) -> None:
        raise OSError("disk full")

    host = open_room(rooms)
    for name in ("Ada", "Eda"):
        join(rooms, host, name)
    path = tmp_path / "room.json"
    monkeypatch.setattr(room_link.RoomIdentity, "save", fail)
    code = host.state.code
    host.kick(host.state.peers[0].id)
    wait(lambda: host.state.code != code)
    assert not path.exists() and host.state.error == ""

    path.write_text("{}")
    monkeypatch.setattr(Path, "unlink", fail)
    host.kick(host.state.peers[0].id)
    wait(lambda: "kaydedilemedi" in host.state.error)
    monkeypatch.undo()


def test_cut_off_handshake_does_not_blame_the_code(rooms: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(room_link, "_HELLO_TIMEOUT", 0.2)
    host = open_room(rooms)

    async def silent(connection: Any) -> Any:
        await connection.closed()
        return room_link._close_code(connection)

    code = raw_guest(host, host._network, silent)
    assert code == room_link.UNFINISHED and code not in room_link._END_MESSAGES


def test_admitted_guest_is_never_dropped_to_make_room(rooms: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    host = open_room(rooms)
    pending: list[int] = []
    write = room_link._write

    async def spy(stream: Any, message: dict[str, Any]) -> None:
        if "host" in message:
            pending.append(len(host._handshakes))
        await write(stream, message)

    monkeypatch.setattr(room_link, "_write", spy)
    join(rooms, host, "Mert")
    assert pending == [0]
