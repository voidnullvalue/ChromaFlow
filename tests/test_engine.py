from __future__ import annotations

import asyncio
import select
import socket
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pytest

from chromaflow import effects as fx
from chromaflow.engine import Engine, EngineError
from chromaflow.models import ValidationError
from chromaflow.protocols import ddp, sacn
from chromaflow.storage import Conflict, Store


class UdpReceiver:
    def __init__(self):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("127.0.0.1", 0))
        self.sock.setblocking(False)
        self.port = self.sock.getsockname()[1]

    def drain(self, timeout: float = 0.15) -> list[bytes]:
        out: list[bytes] = []
        while True:
            r, _, _ = select.select([self.sock], [], [], timeout if not out else 0.02)
            if not r:
                break
            try:
                data, _ = self.sock.recvfrom(65535)
                out.append(data)
            except BlockingIOError:
                break
        return out

    def close(self):
        self.sock.close()


class Clock:
    def __init__(self, t=100.0):
        self.t = t

    def __call__(self):
        return self.t


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "test.db")
    yield s
    s.close()


@pytest.fixture
def receivers():
    rs: list[UdpReceiver] = []

    def make() -> UdpReceiver:
        r = UdpReceiver()
        rs.append(r)
        return r

    yield make
    for r in rs:
        r.close()


def solid(store, eid, color):
    store.put("effects", {"id": eid, "name": eid, "loop_duration": 10, "coordinate_mode": "group",
                          "layers": [{"type": "solid", "params": {"color": color}}]})


def add_scene(store, sid, group_id, effect_id, *, transition=None, master=1.0):
    store.put("scenes", {
        "id": sid, "name": sid,
        "assignments": [{"group_id": group_id, "effect_id": effect_id, "priority": 0,
                         "brightness": 1.0}],
        "master_brightness": master,
        "transition": transition or {"type": "none", "duration": 0.0},
    })


def simple_setup(store, dev_kwargs, *, pixel_count=2, fixture_id="f", group_id="g", color="#ff0000"):
    dev = {"id": "d", "name": "d", "protocol": "ddp", "host": "127.0.0.1", "pixel_count": pixel_count}
    dev.update(dev_kwargs)
    store.put("devices", dev)
    profile = "pixel-rgbw" if dev.get("channels") == "RGBW" else "pixel-rgb"
    store.put("fixtures", {"id": fixture_id, "name": "f", "device_id": "d", "profile": profile,
                           "pixel_count": pixel_count})
    store.put("spaces", {"id": "room", "name": "Room", "width": 5, "height": 3, "depth": 4})
    store.put("placements", {"id": "p", "fixture_id": fixture_id, "space_id": "room",
                             "position": [2.5, 1.5, 2.0],
                             "geometry": {"type": "matrix", "rows": 1, "cols": pixel_count,
                                          "width": 1.0, "height": 0.5}})
    store.put("groups", {"id": group_id, "name": group_id,
                         "members": [{"fixture_id": fixture_id}]})
    solid(store, "red", color)
    add_scene(store, "sA", group_id, "red")


# --------------------------------------------------------------------------- DDP UDP


def test_ddp_udp_frame_sequence_and_no_traffic_before_activation(store, receivers):
    r = receivers()
    simple_setup(store, {"port": r.port})
    clk = Clock(100.0)
    eng = Engine(store, clock=clk)
    eng.tick()
    assert r.drain() == []  # idle engine never transmits
    eng.activate_scene("sA")
    eng.tick()
    pkts = r.drain()
    assert len(pkts) == 1
    d = ddp.decode_ddp_packet(pkts[0])
    assert d["offset"] == 0 and d["length"] == 6 and d["push"] is True
    assert d["sequence"] == 1
    assert d["data"] == bytes([255, 0, 0, 255, 0, 0])
    clk.t += 0.05
    eng.tick()
    pkts = r.drain()
    assert len(pkts) == 1
    d = ddp.decode_ddp_packet(pkts[0])
    assert d["sequence"] == 2
    assert d["data"] == bytes([255, 0, 0, 255, 0, 0])
    # master brightness affects output
    store.set_settings({"master_brightness": 0.5})
    clk.t += 0.05
    eng.tick()
    d = ddp.decode_ddp_packet(r.drain()[0])
    assert d["data"] == bytes([188, 0, 0] * 2)


def test_ddp_fragmentation_over_udp(store, receivers):
    r = receivers()
    simple_setup(store, {"port": r.port}, pixel_count=1000, color="#00ff00")
    clk = Clock()
    eng = Engine(store, clock=clk)
    eng.activate_scene("sA")
    eng.tick()
    pkts = [ddp.decode_ddp_packet(p) for p in r.drain()]
    assert len(pkts) == 3
    assert [d["offset"] for d in pkts] == [0, 1440, 2880]
    assert [d["length"] for d in pkts] == [1440, 1440, 120]
    assert [d["push"] for d in pkts] == [False, False, True]
    assert [d["sequence"] for d in pkts] == [1, 2, 3]
    data = b"".join(d["data"] for d in pkts)
    assert len(data) == 3000
    assert data == bytes([0, 255, 0]) * 1000


def test_device_offset_and_destination_id(store, receivers):
    r = receivers()
    simple_setup(store, {"port": r.port, "offset_pixels": 10, "destination_id": 5,
                         "payload_pixels": 1})  # force one packet per pixel
    eng = Engine(store, clock=Clock())
    eng.activate_scene("sA")
    eng.tick()
    pkts = [ddp.decode_ddp_packet(p) for p in r.drain()]
    assert len(pkts) == 2
    assert [d["offset"] for d in pkts] == [30, 33]
    assert all(d["destination_id"] == 5 for d in pkts)
    assert [d["push"] for d in pkts] == [False, True]


def test_rgbw_ddp_device_encodes_four_channels(store, receivers):
    r = receivers()
    simple_setup(store, {"port": r.port, "channels": "RGBW"}, pixel_count=1, color="#ffffff")
    eng = Engine(store, clock=Clock())
    eng.activate_scene("sA")
    eng.tick()
    d = ddp.decode_ddp_packet(r.drain()[0])
    assert d["data_type"] == ddp.DDP_DATA_TYPE_RGBW
    assert d["length"] == 4
    assert d["data"] == bytes([0, 0, 0, 255])  # white extracted to W


# --------------------------------------------------------------------------- sACN UDP


def test_sacn_udp_multiverse_unicast_and_termination(store, receivers):
    r = receivers()
    simple_setup(store, {"protocol": "sacn", "port": r.port, "pixel_count": 200,
                         "universe": 10, "universe_size": 510, "multicast": False,
                         "priority": 120, "source_name": "TestSrc", "release_mode": "terminate"},
                 pixel_count=200, color="#0000ff")
    clk = Clock()
    eng = Engine(store, clock=clk)
    eng.activate_scene("sA")
    eng.tick()
    raw = r.drain()
    assert len(raw) == 2
    dec = [sacn.decode_sacn_packet(p) for p in raw]
    assert sorted(d["universe"] for d in dec) == [10, 11]
    d10 = next(d for d in dec if d["universe"] == 10)
    d11 = next(d for d in dec if d["universe"] == 11)
    assert d10["sequence"] == 0 and d11["sequence"] == 0
    assert d10["priority"] == 120 and d10["source_name"] == "TestSrc"
    assert d10["dmx"][:510] == bytes([0, 0, 255]) * 170
    assert d10["dmx"][510:] == b"\x00\x00"
    assert d11["dmx"][:90] == bytes([0, 0, 255]) * 30
    assert d11["dmx"][90:] == bytes(422)
    clk.t += 0.05
    eng.tick()
    dec2 = [sacn.decode_sacn_packet(p) for p in r.drain()]
    assert all(d["sequence"] == 1 for d in dec2)
    # Stop: 3 stream-terminated packets per universe, then silence.
    eng.stop_scene()
    term = [sacn.decode_sacn_packet(p) for p in r.drain()]
    assert len(term) == 6
    assert sum(1 for d in term if d["universe"] == 10) == 3
    assert sum(1 for d in term if d["universe"] == 11) == 3
    assert all(d["options"] & sacn.SACN_OPT_STREAM_TERMINATED for d in term)
    clk.t += 0.1
    eng.tick()
    assert r.drain() == []


def test_sacn_multicast_destination_group(store):
    simple_setup(store, {"protocol": "sacn", "host": "192.0.2.50", "port": 5568, "pixel_count": 2,
                         "universe": 300, "multicast": True})
    eng = Engine(store, send_enabled=False)
    eng.transport.sync()
    link = eng.transport.links["d"]
    # 300 = 0x012C -> 239.255.1.44
    assert link.destination_for(300) == ("239.255.1.44", 5568)
    link2 = eng.transport.links["d"]
    assert link2.destination_for(299) == ("239.255.1.43", 5568)


def test_release_modes(store, receivers):
    # release: no packet on stop
    r = receivers()
    simple_setup(store, {"port": r.port, "release_mode": "release"})
    eng = Engine(store, clock=Clock())
    eng.activate_scene("sA")
    eng.tick()
    r.drain()
    eng.stop_scene()
    assert r.drain() == []
    # black: one zero buffer on stop
    store.put("devices", {**store.get("devices", "d"), "port": r.port, "release_mode": "black"})
    eng2 = Engine(store, clock=Clock())
    eng2.activate_scene("sA")
    eng2.tick()
    r.drain()
    eng2.stop_scene()
    pkts = r.drain()
    assert len(pkts) == 1
    assert ddp.decode_ddp_packet(pkts[0])["data"] == bytes(6)
    # ddp terminate falls back to a black frame
    store.put("devices", {**store.get("devices", "d"), "release_mode": "terminate"})
    eng3 = Engine(store, clock=Clock())
    eng3.activate_scene("sA")
    eng3.tick()
    r.drain()
    eng3.stop_scene()
    pkts = r.drain()
    assert len(pkts) == 1 and ddp.decode_ddp_packet(pkts[0])["data"] == bytes(6)


# --------------------------------------------------------------------------- engine semantics


def test_blackout_toggles_frames(store, receivers):
    r = receivers()
    simple_setup(store, {"port": r.port})
    clk = Clock()
    eng = Engine(store, clock=clk)
    eng.activate_scene("sA")
    eng.tick()
    assert ddp.decode_ddp_packet(r.drain()[0])["data"] == bytes([255, 0, 0] * 2)
    eng.set_blackout(True)
    clk.t += 0.05
    eng.tick()
    assert ddp.decode_ddp_packet(r.drain()[0])["data"] == bytes(6)
    assert eng.state()["blackout"] is True
    eng.set_blackout(False)
    clk.t += 0.05
    eng.tick()
    assert ddp.decode_ddp_packet(r.drain()[0])["data"] == bytes([255, 0, 0] * 2)
    # scene time keeps advancing during blackout
    assert eng.state()["scene_time"] > 0


def test_pause_holds_scene_time_and_keepalive(store, receivers):
    r = receivers()
    simple_setup(store, {"port": r.port})
    clk = Clock(100.0)
    eng = Engine(store, clock=clk)
    eng.activate_scene("sA")
    eng.tick()
    r.drain()
    clk.t = 101.0
    eng.tick()
    assert eng.state()["scene_time"] == pytest.approx(1.0)
    r.drain()
    eng.pause()
    assert eng.state()["paused"] is True
    assert eng.state()["scene_time"] == pytest.approx(1.0)
    clk.t = 102.0
    eng.tick()  # keepalive (hz 1): sends the held frame
    pkts = r.drain()
    assert len(pkts) == 1
    assert ddp.decode_ddp_packet(pkts[0])["data"] == bytes([255, 0, 0] * 2)
    assert eng.state()["scene_time"] == pytest.approx(1.0)
    clk.t = 102.5
    eng.tick()
    assert r.drain() == []  # no keepalive at 2 Hz
    clk.t = 103.0
    eng.tick()
    pkts = r.drain()
    assert len(pkts) == 1
    eng.resume()
    clk.t = 104.0
    eng.tick()
    assert eng.state()["scene_time"] == pytest.approx(2.0)
    pkts = r.drain()
    assert len(pkts) == 1 and ddp.decode_ddp_packet(pkts[0])["data"] == bytes([255, 0, 0] * 2)


def test_keepalive_disabled_sends_nothing_while_paused(store, receivers):
    r = receivers()
    simple_setup(store, {"port": r.port})
    store.set_settings({"keepalive_hz": 0.0})
    clk = Clock()
    eng = Engine(store, clock=clk)
    eng.activate_scene("sA")
    eng.tick()
    r.drain()
    eng.pause()
    for _ in range(5):
        clk.t += 1.0
        eng.tick()
    assert r.drain() == []


def test_per_device_rate_limit_skips_stale_frames(store, receivers):
    r = receivers()
    simple_setup(store, {"port": r.port, "max_fps": 5.0})
    clk = Clock(100.0)
    eng = Engine(store, clock=clk)
    eng.activate_scene("sA")
    for dt in (0.0, 0.01, 0.1, 0.2):
        clk.t = 100.0 + dt
        eng.tick()
    pkts = r.drain()
    assert len(pkts) == 2  # t=0 and t=0.2 only
    assert eng.stale_frames_skipped >= 1


def test_device_failure_is_isolated(store, receivers, monkeypatch):
    r1, r2 = receivers(), receivers()
    # device 1 (will be made to fail), device 2 healthy
    store.put("devices", {"id": "d1", "name": "d1", "protocol": "ddp", "host": "127.0.0.1",
                          "port": r1.port, "pixel_count": 1})
    store.put("devices", {"id": "d2", "name": "d2", "protocol": "ddp", "host": "127.0.0.1",
                          "port": r2.port, "pixel_count": 1})
    for did in ("d1", "d2"):
        store.put("fixtures", {"id": f"fx{did}", "name": did, "device_id": did,
                               "profile": "pixel-rgb", "pixel_count": 1})
    store.put("groups", {"id": "g", "name": "g", "members": [{"fixture_id": "fxd1"},
                                                             {"fixture_id": "fxd2"}]})
    solid(store, "red", "#ff0000")
    add_scene(store, "sA", "g", "red")
    eng = Engine(store, clock=Clock())
    real_send = eng.transport.send

    def flaky(device, buf):
        if device["id"] == "d1":
            raise OSError("network unreachable (simulated)")
        return real_send(device, buf)

    monkeypatch.setattr(eng.transport, "send", flaky)
    eng.activate_scene("sA")
    eng.tick()  # must not raise
    assert len(r2.drain()) == 1
    assert r1.drain() == []
    assert "d1" in (eng.last_loop_error or "")
    # next frame succeeds for d2 again
    eng.tick(eng.clock() + 0.05)
    assert len(r2.drain()) == 1


def test_deactivated_unrelated_devices_are_untouched(store, receivers):
    r_used, r_other = receivers(), receivers()
    store.put("devices", {"id": "used", "name": "used", "protocol": "ddp", "host": "127.0.0.1",
                          "port": r_used.port, "pixel_count": 1})
    store.put("devices", {"id": "other", "name": "other", "protocol": "ddp", "host": "127.0.0.1",
                          "port": r_other.port, "pixel_count": 1})
    for did in ("used", "other"):
        store.put("fixtures", {"id": f"fx{did}", "name": did, "device_id": did,
                               "profile": "pixel-rgb", "pixel_count": 1})
    store.put("groups", {"id": "g", "name": "g", "members": [{"fixture_id": "fxused"}]})
    solid(store, "red", "#ff0000")
    add_scene(store, "sA", "g", "red")
    eng = Engine(store, clock=Clock())
    eng.activate_scene("sA")
    eng.tick()
    assert len(r_used.drain()) == 1
    assert r_other.drain() == []
    eng.stop_scene()
    eng.tick()
    assert r_used.drain() == [] and r_other.drain() == []


def test_scene_deleted_while_active_stops_cleanly(store, receivers):
    r = receivers()
    simple_setup(store, {"port": r.port})
    eng = Engine(store, clock=Clock())
    eng.activate_scene("sA")
    eng.tick()
    r.drain()
    store.delete("scenes", "sA")
    eng.tick(eng.clock() + 0.05)  # should not raise
    assert eng.state()["active_scene_id"] is None
    assert eng.state()["playing"] is False


def test_playlist_loops_and_stops(store, receivers):
    r = receivers()
    simple_setup(store, {"port": r.port}, color="#ff0000")
    store.put("devices", {**store.get("devices", "d"), "pixel_count": 4})
    store.put("fixtures", {"id": "f2", "name": "f2", "device_id": "d", "profile": "pixel-rgb",
                           "pixel_count": 2, "start_pixel": 2})
    store.put("groups", {"id": "g2", "name": "g2", "members": [{"fixture_id": "f2"}]})
    solid(store, "blue", "#0000ff")
    add_scene(store, "sB", "g2", "blue")
    store.put("playlists", {"id": "pl", "name": "pl", "loop": True, "items": [
        {"scene_id": "sA", "duration_s": 5.0}, {"scene_id": "sB", "duration_s": 3.0}]})
    clk = Clock(100.0)
    eng = Engine(store, clock=clk)
    eng.play_playlist("pl")
    assert eng.state()["active_scene_id"] == "sA"
    assert eng.state()["playlist_id"] == "pl"
    eng.tick()
    r.drain()
    clk.t = 105.1
    eng.tick()
    st = eng.state()
    assert st["active_scene_id"] == "sB" and st["playlist_index"] == 1
    pkts = [ddp.decode_ddp_packet(p) for p in r.drain()]
    assert pkts[0]["data"] == bytes([0, 0, 0] * 2 + [0, 0, 255] * 2)
    clk.t = 108.2
    eng.tick()
    st = eng.state()
    assert st["active_scene_id"] == "sA" and st["playlist_index"] == 0
    # non-looping playlist stops after the last item
    store.put("devices", {**store.get("devices", "d")})
    store.put("playlists", {"id": "pl", "name": "pl", "loop": False, "items": [
        {"scene_id": "sA", "duration_s": 5.0}, {"scene_id": "sB", "duration_s": 3.0}]})
    clk2 = Clock(200.0)
    eng2 = Engine(store, clock=clk2)
    eng2.play_playlist("pl")
    eng2.tick()
    clk2.t = 205.1
    eng2.tick()
    assert eng2.state()["active_scene_id"] == "sB"
    clk2.t = 208.2
    eng2.tick()
    st = eng2.state()
    assert st["active_scene_id"] is None and st["playing"] is False and st["playlist_id"] is None


def test_play_playlist_rejects_missing_and_empty(store):
    eng = Engine(store, send_enabled=False)
    with pytest.raises(Exception):
        eng.play_playlist("nope")
    with pytest.raises(ValidationError):
        store.put("playlists", {"id": "empty", "name": "empty", "items": []})
        eng2 = Engine(store, send_enabled=False)
        eng2.play_playlist("empty")


def test_schedules_match_timezone_day_and_no_missed_replay(store):
    solid(store, "red", "#ff0000")
    store.put("groups", {"id": "g", "name": "g", "members": []})
    add_scene(store, "sA", "g", "red")
    add_scene(store, "sB", "g", "red")
    store.put("schedules", {"id": "sch", "name": "Morning", "enabled": True, "scene_id": "sA",
                            "times": ["07:30"], "days": [0], "timezone": "UTC"})  # Monday
    eng = Engine(store, send_enabled=False)
    # Monday 2026-12-21 07:30 UTC triggers
    dt = datetime(2026, 12, 21, 7, 30, tzinfo=timezone.utc)
    assert eng.check_schedules(dt) == ["sA"]
    assert eng.state()["active_scene_id"] == "sA"
    # same minute again does not re-trigger
    eng.stop_scene()
    assert eng.check_schedules(dt) == []
    assert eng.state()["active_scene_id"] is None
    # another time does not trigger
    assert eng.check_schedules(datetime(2026, 12, 21, 7, 31, tzinfo=timezone.utc)) == []
    # wrong weekday doesn't trigger
    assert eng.check_schedules(datetime(2026, 12, 22, 7, 30, tzinfo=timezone.utc)) == []
    # timezone conversion: schedule in America/Chicago at 07:30 (CST = UTC-6) => 13:30 UTC
    store.put("schedules", {"id": "sch2", "name": "Chicago", "enabled": True, "scene_id": "sB",
                            "times": ["07:30"], "days": [], "timezone": "America/Chicago"})
    eng2 = Engine(store, send_enabled=False)
    assert eng2.check_schedules(datetime(2026, 12, 21, 13, 30, tzinfo=timezone.utc)) == ["sB"]
    # disabled schedule ignored
    store.put("schedules", {"id": "sch2", "name": "Chicago", "enabled": False, "scene_id": "sB",
                            "times": ["07:30"], "days": [], "timezone": "America/Chicago"})
    eng3 = Engine(store, send_enabled=False)
    assert eng3.check_schedules(datetime(2026, 12, 21, 13, 30, tzinfo=timezone.utc)) == []
    # naive datetime rejected
    with pytest.raises(ValidationError):
        eng3.check_schedules(datetime(2026, 12, 21, 7, 30))


def test_transitions_crossfade_fade_dissolve_wipe(store, receivers):
    r = receivers()
    simple_setup(store, {"port": r.port}, pixel_count=4, color="#ff0000")
    store.put("fixtures", {"id": "f", "name": "f", "device_id": "d", "profile": "pixel-rgb",
                           "pixel_count": 4})
    solid(store, "blue", "#0000ff")
    add_scene(store, "sC", "g", "blue")  # plain blue scene; override transition per activation
    clk = Clock(100.0)
    eng = Engine(store, clock=clk)
    eng.activate_scene("sA")
    eng.tick()
    r.drain()

    def frame_bytes():
        pkts = [ddp.decode_ddp_packet(p) for p in r.drain()]
        return b"".join(p["data"] for p in pkts)

    # crossfade 1s red -> blue; at 0.5 linear blend -> sRGB 188 on R and B
    eng.activate_scene("sC", transition={"type": "crossfade", "duration": 1.0})
    clk.t = 100.5
    eng.tick()
    data = frame_bytes()
    assert data == bytes([188, 0, 188] * 4)
    assert eng.state()["transition"]["type"] == "crossfade"
    clk.t = 101.6
    eng.tick()
    assert frame_bytes() == bytes([0, 0, 255] * 4)
    assert eng.state()["transition"] is None

    # fade from black
    eng.activate_scene("sA")
    clk.t += 0.1
    eng.tick()
    frame_bytes()
    eng.activate_scene("sC", transition={"type": "fade", "duration": 1.0})
    clk.t += 0.5
    eng.tick()
    assert frame_bytes() == bytes([0, 0, 188] * 4)

    # wipe left->right: at 50% wire indices 0,1 are new, 2,3 still old
    clk.t += 2.0
    eng.activate_scene("sA")
    clk.t += 0.1
    eng.tick()
    frame_bytes()
    eng.activate_scene("sC", transition={"type": "wipe", "duration": 1.0})
    clk.t += 0.5
    eng.tick()
    data = frame_bytes()
    # at p=0.5, frac = i/3 <= 0.5 -> i=0,1 new (blue); i=2,3 old (red)
    assert data == bytes([0, 0, 255, 0, 0, 255, 255, 0, 0, 255, 0, 0])

    # dissolve: at p=0 everything old, at p=1 everything new, at 0.5 a deterministic mix
    clk.t += 2.0
    eng.activate_scene("sA")
    clk.t += 0.1
    eng.tick()
    frame_bytes()
    eng.activate_scene("sC", transition={"type": "dissolve", "duration": 1.0})
    clk.t += 0.5
    eng.tick()
    d_half = frame_bytes()
    pixels = [d_half[i:i + 3] for i in range(0, len(d_half), 3)]
    assert all(p in (bytes([255, 0, 0]), bytes([0, 0, 255])) for p in pixels)
    assert 0 < sum(1 for p in pixels if p == bytes([0, 0, 255])) < 4
    # deterministic: re-run produces the same mask
    clk.t += 2.0
    eng.activate_scene("sA")
    clk.t += 0.1
    eng.tick()
    frame_bytes()
    eng.activate_scene("sC", transition={"type": "dissolve", "duration": 1.0})
    clk.t += 0.5
    eng.tick()
    assert frame_bytes() == d_half


def test_master_and_scene_brightness(store, receivers):
    r = receivers()
    simple_setup(store, {"port": r.port}, pixel_count=1, color="#ffffff")
    store.put("scenes", {"id": "sA", "name": "sA", "master_brightness": 0.5,
                         "assignments": [{"group_id": "g", "effect_id": "red",
                                          "priority": 0, "brightness": 0.5}],
                         "transition": {"type": "none", "duration": 0}})
    store.set_settings({"master_brightness": 0.5})
    eng = Engine(store, clock=Clock())
    eng.activate_scene("sA")
    eng.tick()
    d = ddp.decode_ddp_packet(r.drain()[0])
    # linear: white * .5 (assignment) * .5 (scene) * .5 (master) = 0.125 -> sRGB ~99
    assert 97 <= d["data"][0] <= 101


def test_identify_test_playback_bounded_and_exclusive(store, receivers):
    r = receivers()
    simple_setup(store, {"port": r.port}, pixel_count=4, color="#ff0000")
    clk = Clock(100.0)
    eng = Engine(store, clock=clk)
    # fill red for 1s
    eng.start_test("d", mode="fill", color="#00ff00", duration_s=1.0)
    eng.tick()
    d = ddp.decode_ddp_packet(r.drain()[0])
    assert d["data"] == bytes([0, 255, 0] * 4)
    clk.t = 100.05
    eng.tick()
    assert r.drain() == []  # 10 Hz bounded rate
    clk.t = 100.2
    eng.tick()
    assert len(r.drain()) == 1
    # pixel mode: only selected pixel lit
    eng.stop_test()
    eng.start_test("d", mode="pixel", color=[255, 0, 0], pixel_index=2, duration_s=1.0)
    clk.t = 101.0
    eng.tick()
    d = ddp.decode_ddp_packet(r.drain()[0])
    assert d["data"] == bytes([0, 0, 0] * 2 + [255, 0, 0] + [0, 0, 0])
    # expires automatically, no more frames
    clk.t = 102.1
    eng.tick()
    assert r.drain() == []
    assert "d" not in eng.state()["test_overrides"]
    # validation
    with pytest.raises(ValidationError):
        eng.start_test("d", mode="fill", color="#ff0000", duration_s=30)
    with pytest.raises(ValidationError):
        eng.start_test("d", mode="nope")
    with pytest.raises(ValidationError):
        eng.start_test("d", color="red")
    with pytest.raises(ValidationError):
        eng.start_test("d", mode="pixel", pixel_index=99)
    # conflicts with an active scene on that device
    eng.activate_scene("sA")
    with pytest.raises(Conflict):
        eng.start_test("d")
    eng.stop_scene()
    # disabled output refuses test playback
    store.put("devices", {**store.get("devices", "d"), "output_enabled": False})
    eng2 = Engine(store, clock=clk)
    with pytest.raises(EngineError):
        eng2.start_test("d")


def test_render_is_deterministic_across_engines(store, receivers):
    r1, r2 = receivers(), receivers()
    simple_setup(store, {"port": r1.port}, color="#ff8800")
    eng1 = Engine(store, clock=Clock(100.0))
    eng1.activate_scene("sA")
    eng1.tick()
    a = r1.drain()
    store.put("devices", {**store.get("devices", "d"), "port": r2.port})
    eng2 = Engine(store, clock=Clock(100.0))
    eng2.activate_scene("sA")
    eng2.tick()
    b = r2.drain()
    assert [ddp.decode_ddp_packet(p)["data"] for p in a] == [ddp.decode_ddp_packet(p)["data"] for p in b]


def test_diagnostics_structure(store, receivers):
    r = receivers()
    simple_setup(store, {"port": r.port})
    eng = Engine(store, clock=Clock())
    eng.activate_scene("sA")
    eng.tick()
    diag = eng.diagnostics()
    assert set(diag["engine"]) >= {"target_fps", "measured_fps", "overruns", "stale_frames_skipped",
                                   "frames_rendered", "active_devices", "schedules"}
    assert diag["devices"][0]["id"] == "d"
    assert diag["devices"][0]["state"] == "active"
    assert diag["devices"][0]["transport"]["packets_sent"] == 1
    assert diag["state"]["active_scene_id"] == "sA"


def test_opt_in_autoplay_startup_behavior(store):
    solid(store, "red", "#ff0000")
    store.put("groups", {"id": "g", "name": "g", "members": []})
    add_scene(store, "sA", "g", "red")

    async def run(autoplay):
        store.set_settings({"autoplay_scene_id": autoplay})
        eng = Engine(store, send_enabled=False)
        eng.start_loop()
        await asyncio.sleep(0.08)
        state = eng.state()
        await eng.stop_loop()
        return state

    s1 = asyncio.run(run(None))
    assert s1["active_scene_id"] is None and s1["playing"] is False
    s2 = asyncio.run(run("sA"))
    assert s2["active_scene_id"] == "sA" and s2["playing"] is True
    # after stopping the loop outputs are released and state cleared
    assert store.get_settings()["autoplay_scene_id"] == "sA"
    store.set_settings({"autoplay_scene_id": None})


def test_engine_loop_runs_frames(store, receivers):
    r = receivers()
    simple_setup(store, {"port": r.port})

    async def run():
        store.set_settings({"target_fps": 50.0})
        eng = Engine(store, clock=Clock(100.0))
        # fake clock is static: loop still calls tick repeatedly; use real clock for loop test
    # use real clock for loop timing
    store.set_settings({"target_fps": 40.0})
    eng = Engine(store)

    async def runner():
        eng.activate_scene("sA")
        eng.start_loop()
        await asyncio.sleep(0.25)
        st = eng.state()
        await eng.stop_loop()
        return st

    st = asyncio.run(runner())
    assert st["active_scene_id"] == "sA"
    assert eng.tick_count >= 5
    pkts = r.drain(0.1)
    assert len(pkts) >= 3
